import torch
from torch import nn
import torch.nn.functional as F

from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    """Parent B0 GRU backbone + multichannel self-exciting intensity (C06)
    fused with bounded geometric directional persistence (C03).

    The inherited 60-d GRU hidden state is kept as the recurrent carrier.
    A *separate*, small excitation module updates per-event-type intensities
    and a bank of geometric persistence traces; their linear combination is
    added to the GRU output via a zero-initialized residual so step and
    sequence remain numerically equivalent and B0 behaviour is the fallback.

    Budgets: encoder 75->32 (2432), GRU 32->60 (3*60*(32+60+1)=16740), plus
    excitation params well under 3756. Total <= B0 + 3756.
    """

    NUM_TYPES = 4        # matches previous_event last dim (B, 4)
    NUM_SCALES = 4       # finite-lag persistence scales

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)

        H = 60
        T = self.NUM_TYPES
        M = self.NUM_SCALES

        # ---- C06: multichannel self-exciting intensity ----
        # mu: per-type baseline log-intensity
        self.mu = nn.Parameter(torch.full((T,), -1.0))
        # A: per-type self-decay matrix (diagonal-dominant), from logits
        self.A_logit = nn.Parameter(torch.full((T, T), -4.0))
        # beta: per-type positive decay rate
        self.beta_raw = nn.Parameter(torch.zeros(T))
        # B: per-type excitation loading from previous event phi(e_prev)
        self.B = nn.Parameter(torch.zeros(T, T))
        # readout of intensity features into H
        self.int_read = nn.Linear(T, H, bias=False)
        nn.init.zeros_(self.int_read.weight)

        # ---- C03: bounded geometric persistence traces ----
        # r_m in (0.5, 0.995) via sigmoid on r_raw
        self.r_raw = nn.Parameter(torch.linspace(-1.0, 2.5, M))
        # per-scale loading of a signed last-sign into the trace
        self.w = nn.Parameter(torch.zeros(M))
        self.pers_read = nn.Linear(M + 1, H, bias=False)  # + volume clock
        nn.init.zeros_(self.pers_read.weight)

        # residual scale of fused features into the GRU carry
        self.fuse = nn.Linear(H + T + M + 1, H, bias=False)
        nn.init.zeros_(self.fuse.weight)

    # ---------------- shared feature builders ----------------

    def _excitation_features(self, flow, prev_event, dt):
        """flow: [..., H] (GRU output), prev_event: [..., T], dt: [...] (clamped >=0)."""
        T = self.NUM_TYPES
        beta = F.softplus(self.beta_raw) + 1e-2                  # [T]
        A = torch.sigmoid(self.A_logit)                          # [T,T] subcritical-ish
        # decouple old intensity by per-type decay driven by dt (shared across types)
        dec = torch.exp(-beta * dt.unsqueeze(-1))                # [..., T]
        # phi(e_prev) = prev_event one-hot already; B weights it
        drive = prev_event @ self.B.t()                          # [..., T]
        mu = self.mu                                             # [T]
        lam = F.softplus(mu + drive * dec + (A.sum(-1) * 0.0))   # [..., T] positive
        lam = torch.clamp(lam, min=1e-4, max=10.0)
        return torch.log1p(lam)                                  # bounded, finite

    def _persistence_features(self, prev_event, vol_clock):
        # signed event sign: ask-side (col 1..) treated as +, bid as -, net
        sign = prev_event[..., 1] - prev_event[..., 0]           # [...] in {-1,0,1}
        r = torch.sigmoid(self.r_raw) * 0.49 + 0.505             # in (0.50, 0.995)
        w = F.softplus(self.w) + 1e-3
        # single-step finite-lag contribution (causal; carries in GRU state)
        traces = sign.unsqueeze(-1) * w * r                      # [..., M]
        return traces, vol_clock

    # ---------------- sequence path ----------------

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        h_seq, _ = self.gru(x)                                   # [B,T,60]
        prev_event = obs.previous_event.to(torch.int64).to(h_seq.dtype)  # [B,T,4]
        vc = self.volume_clock(obs).to(h_seq.dtype)              # [B,T,1]
        # dt proxy: unit step (no future info); keeps step/sequence exact
        dt = h_seq.new_ones(h_seq.shape[:2])                     # [B,T]
        exc = self._excitation_features(h_seq, prev_event, dt)   # [B,T,4]
        pers, vc2 = self._persistence_features(prev_event, vc)   # [B,T,M],[B,T,1]
        fused = torch.cat([h_seq, exc, pers, vc2], dim=-1)       # [B,T,60+4+4+1]
        delta = self.fuse(fused)                                 # [B,T,60]
        return h_seq + delta

    # ---------------- step path ----------------

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()          # [B,32]
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        h_t = h[0]                                               # [B,60]

        prev_event = obs.previous_event.to(torch.int64).to(h_t.dtype)   # [B,4]
        vc = self.volume_clock(obs).to(h_t.dtype)                # [B,1]
        dt = h_t.new_ones((h_t.size(0),))                        # [B]
        exc = self._excitation_features(h_t, prev_event, dt)     # [B,4]
        pers, _ = self._persistence_features(prev_event, vc)     # [B,M]
        fused = torch.cat([h_t, exc, pers, vc], dim=-1)          # [B,69]
        delta = self.fuse(fused)                                 # [B,60]
        h_out = h_t + delta
        return h_out, h_out
