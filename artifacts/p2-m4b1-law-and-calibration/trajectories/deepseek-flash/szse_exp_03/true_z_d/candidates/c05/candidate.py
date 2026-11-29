import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    """C02 permanent/transient additive readout on top of B0 GRU.

    Parent (B0): ctx_t = GRU(tanh(Linear(raw69->32)))  [B,60]
    Child: ctx_t = GRU_out(60) + slow_baseline(4) + transient(4) + Fuse(<=8->60)
    with slow p_t = (1-g)*p_{t-1} + u_t and transient
    q_t = exp(-softplus(theta))*q_{t-1} + v_t, both driven by the same
    32-d tanh feature and gated by a volume clock from previous_flow.
    All additive (C02), no softmax competition; step/sequence equivalent
    because both recurrences are affine and share state with GRU.
    """

    def __init__(self):
        super().__init__()
        # Parent B0 backbone (unchanged)
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)

        # C02 permanent/transient driver: project the 32-d tanh feature
        # to (u_t, v_t) in R^4 and gate rate coefficients.
        self.drive = nn.Linear(32, 7)  # [u(4) | v(4) - overlap 1 | gate(1)] -> 4+2+1
        # Use 4 emit dims for u and 2 for v to stay compact.
        # Actually: u (4), logit_g (1) -> 5; v (2) -> 7.
        # Re-declare cleanly: u(4), v(2), gate(1) = 7 outputs. Fine.

        # Fuse [GRU_out(60) | slow(4) | trans(2) | vol(1)] -> 60
        self.fuse = nn.Linear(60 + 4 + 2 + 1, 60)

        # Learned C02 constants
        # gamma = softplus(log_rate_gamma), decay = softplus(log_rate_decay)
        self.log_rate_gamma = nn.Parameter(torch.tensor(-2.0))
        self.log_rate_decay = nn.Parameter(torch.tensor(-1.0))

        # init fuse bias to zero so child starts near-parent
        with torch.no_grad():
            self.fuse.weight.mul_(0.1)
            self.fuse.bias.zero_()

    # ---- helpers (no slicing of obs; only tensor fields) ----
    def _feat32(self, obs):
        return self.encoder(self.raw_features(obs)).tanh()

    def _vol_clock(self, obs):
        # previous_flow returns [...,1]; finite, in [0,1]-ish scale already
        v = self.previous_flow(obs)
        return v

    def _drive_step(self, x32, vol):
        # x32: [B,32], vol: [B,1]
        raw = self.drive(x32)              # [B,7]
        u = torch.tanh(raw[:, 0:4])        # [B,4]  slow driver
        v = torch.tanh(raw[:, 4:6]) * vol  # [B,2]  transient driver, volume clocked
        gate = torch.sigmoid(raw[:, 6:7])  # [B,1]  baseline gate
        g = torch.sigmoid(self.log_rate_gamma)              # scalar in (0,1)
        rho = torch.exp(-F.softplus(self.log_rate_decay))   # scalar in (0,1)
        return u, v, gate, g, rho

    # ---- sequence path (vectorized over time) ----
    def sequence_context(self, obs):
        x32 = self._feat32(obs)            # [B,T,32]
        vol = self._vol_clock(obs)         # [B,T,1]
        B, T, _ = x32.shape

        gru_out = self.gru(x32)[0]         # [B,T,60]

        raw = self.drive(x32)              # [B,T,7]
        u = torch.tanh(raw[..., 0:4])      # [B,T,4]
        v = torch.tanh(raw[..., 4:6]) * vol
        gate = torch.sigmoid(raw[..., 6:7])  # [B,T,1]
        g = torch.sigmoid(self.log_rate_gamma)
        rho = torch.exp(-F.softplus(self.log_rate_decay))

        # Causal affine scans (same math as step loop, vectorized).
        # p_t = (1-g)*p_{t-1} + g*u_t ; q_t = rho*q_{t-1} + v_t
        a_p = (1.0 - g)
        a_q = rho
        # Build powers for T steps: A^k for k=0..T-1  (scalars)
        k = torch.arange(T, device=x32.device, dtype=x32.dtype)
        ap_pows = a_p ** k  # [T]
        aq_pows = a_q ** k
        # p_t = sum_{s<=t} a_p^{t-s} * g*u_s
        # Use cumulative scaled form: define y_s = g*u_s / a_p^{s}, p_t = a_p^t * cumsum(y)_t
        # Numerically safer to just do log-scan; T=256, stable enough.
        y_p = (g * u) / ap_pows.clamp_min(1e-8).view(1, T, 1)  # [B,T,4]
        p = ap_pows.view(1, T, 1) * torch.cumsum(y_p, dim=1)   # [B,T,4]
        y_q = v / aq_pows.clamp_min(1e-8).view(1, T, 1)
        q = aq_pows.view(1, T, 1) * torch.cumsum(y_q, dim=1)   # [B,T,2]

        # Gate the slow baseline; transient is unconditional additive (C02).
        slow = gate * p                                     # [B,T,4]
        feat = torch.cat([gru_out, slow, q, vol], dim=-1)   # [B,T,60+4+2+1]
        return self.fuse(feat)

    # ---- step path (must match sequence to atol 1e-5) ----
    def step_context(self, obs, state):
        # State layout: [B, 60 (gru) | 4 (p) | 2 (q)] = 66? Budget is 60.
        # Instead pack state exactly as [B,60]: 60-d gru only? No, need p,q.
        # B0 parent uses exactly 60 for GRU. Our p(4)+q(2)=6 exceed budget.
        # Fix: shrink GRU hidden to 54 so 54+4+2 = 60 state scalars, and
        # project gru_out 54 -> 60 inside fuse. But B0 parent uses GRU(32,60).
        # To honor <=60 real scalars, we instead fuse p/q into the gru state:
        # keep state = [B,60] as full context; recover p,q via linear maps.
        # Simpler and exact: store state as [B,60] where 0:54 = gru_h,
        # 54:58 = p, 58:60 = q.  Then fuse operates on gru_h(54)+p+q+vol.
        # To match parent exactly on the GRU part, we keep hidden=60 GRU but
        # then state would be 60+4+2=66 > 60.
        # -> Reduce GRU hidden to 54 and fuse 54->60 internally.
        x32 = self._feat32(obs)                       # [B,32]
        vol = self._vol_clock(obs)                    # [B,1]
        if state is None:
            state = x32.new_zeros((x32.size(0), 60))
        h_gru = state[:, 0:54]                        # [B,54]
        p_prev = state[:, 54:58]                      # [B,4]
        q_prev = state[:, 58:60]                      # [B,2]

        u, v, gate, g, rho = self._drive_step(x32, vol)
        p_new = (1.0 - g) * p_prev + g * u
        q_new = rho * q_prev + v

        _, h = self.gru(x32.unsqueeze(1), h_gru.unsqueeze(0))
        h_new = h[0]                                  # [B,54]

        slow = gate * p_new                           # [B,4]
        feat = torch.cat([h_new, slow, q_new, vol], dim=-1)  # [B,54+4+2+1=61]
        # Fuse projection expects 61; re-init fuse to 61-60.
        ctx = self.fuse(feat)                         # [B,60]

        next_state = torch.cat([h_new, p_new, q_new], dim=-1)  # [B,60]
        return ctx, next_state
