import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    """B0 GRU (60) + leaky multiscale sign-persistence bank (2x4) folded into the
    GRU input, with a subcritical self-exciting timing channel.

    State budget: GRU hidden 50 + persistence 8 + intensity 2 = 60 scalars.
    Params kept modest by shrinking GRU to 50 and adding a small bank.
    """

    N_PERSIST = 4  # per sign (positive/negative) trackers
    GAMMA_MIN = 0.5
    GAMMA_MAX = 0.995

    def __init__(self):
        super().__init__()
        # Reuse input_projection(75->d) so we don't pay a separate 75->D matrix twice.
        hidden = 50
        self.encoder = input_projection(hidden)
        # extra projection on persistence bank (8 dims) -> 6, concat to encoder output
        self.persist_proj = nn.Linear(2 * self.N_PERSIST, 6)
        # input to GRU: hidden + 6 = 56
        self.gru = nn.GRU(hidden + 6, hidden, batch_first=True)

        # persistence bank rates (kept as parameters, squashed to (0.5,0.995))
        init = torch.linspace(0.55, 0.97, self.N_PERSIST)
        logit = torch.log((init - 0.5) / (0.995 - init))
        self.persist_logit = nn.Parameter(logit.clone())

        # subcritical self-exciting intensity: lambda <- mu + A*lambda*exp(-beta*dt) + B*sign
        self.exc_mu = nn.Parameter(torch.tensor(0.3))
        self.exc_A = nn.Parameter(torch.tensor(0.4))
        self.exc_B = nn.Parameter(torch.tensor(0.05))
        self.exc_beta = nn.Parameter(torch.tensor(0.5))
        # intensity summary -> 2 scalars fold into state
        self.exc_to_gru = nn.Linear(2, hidden + 6)

    # ---------- helpers ----------
    def _persist_rates(self):
        r = self.GAMMA_MIN + (self.GAMMA_MAX - self.GAMMA_MIN) * torch.sigmoid(self.persist_logit)
        return r  # [P]

    def _flow_sign(self, obs, dtype):
        # previous_event [...,4]: index 3 = signed trade direction proxy; clamp to {-1,0,1}
        pe = obs.previous_event.to(dtype)
        s = torch.sign(pe[..., 3]).clamp(-1.0, 1.0)
        return s  # [...]

    def _raw_signed_flow(self, obs, dtype):
        # volume_clock for burstiness, previous_flow for signed size
        v = self.volume_clock(obs).to(dtype)          # [...,1]
        f = self.previous_flow(obs).to(dtype)          # [...,1]
        return (v * f).squeeze(-1)                     # [...]

    def _apply_bank(self, signed_flow, r):
        # signed_flow: [B,T] or [B]; produces trackers [...,P] for pos and neg parts
        sp = F.softplus(signed_flow)   # captures positive persistence
        sn = F.softplus(-signed_flow)  # captures negative persistence
        # leaky integrator over time using scan-able closed form is unpleasant; use explicit
        return sp, sn

    def _decay_scan(self, x, alpha_const):
        # x: [B,T], alpha_const: python float in (0,1)
        B, T = x.shape
        out = x.new_zeros((B, T))
        h = x.new_zeros((B,))
        for t in range(T):
            h = alpha_const * h + x[:, t]
            out[:, t] = h
        return out

    def _bank_seq(self, obs, dtype):
        s = self._flow_sign(obs, dtype)                # [B,T]
        flow = self._raw_signed_flow(obs, dtype)       # [B,T]
        sp = F.softplus(flow)
        sn = F.softplus(-flow)
        r = self._persist_rates().to(dtype)            # [P]
        # bound alpha per channel to avoid very long memory dominating; still causal
        outs_p = []
        outs_n = []
        for k in range(self.N_PERSIST):
            a = float(r[k].clamp(self.GAMMA_MIN, self.GAMMA_MAX - 1e-4).item())
            outs_p.append(self._decay_scan(sp, a))
            outs_n.append(self._decay_scan(sn, a))
        bp = torch.stack(outs_p, dim=-1)               # [B,T,P]
        bn = torch.stack(outs_n, dim=-1)
        # normalize by log1p for numeric range
        bank = torch.cat([torch.log1p(bp), torch.log1p(bn)], dim=-1)  # [B,T,2P]
        return s, bank

    def _exc_seq(self, obs, dtype, bank_last=None):
        # self-exciting intensity over time; dt from interarrival info if available else 1.0
        # Use previous_event dt proxy via volume_clock differences is fragile; use unit dt.
        mu = F.softplus(self.exc_mu) + 1e-3
        A = torch.sigmoid(self.exc_A) * 0.9  # subcritical
        Bcoef = F.softplus(self.exc_B) * 0.1
        beta = F.softplus(self.exc_beta) + 1e-3
        s = self._flow_sign(obs, dtype)      # [B,T]
        T = s.shape[1]
        lam = s.new_zeros((s.shape[0], T))
        h = s.new_zeros((s.shape[0],))
        decay = torch.exp(-beta)
        for t in range(T):
            h = mu + A * h * decay + Bcoef * s[:, t]
            lam[:, t] = h
        lam_summary = torch.stack([torch.log1p(lam), lam], dim=-1)  # [B,T,2]
        return lam_summary

    def _build_inputs(self, obs):
        dtype = self.encoder.weight.dtype
        base = self.encoder(self.raw_features(obs)).tanh()   # [...,hidden]
        return base, dtype

    # ---------- required API ----------
    def sequence_context(self, obs):
        base, dtype = self._build_inputs(obs)                # [B,T,H]
        s, bank = self._bank_seq(obs, dtype)                  # [B,T], [B,T,2P]
        pproj = self.persist_proj(bank).tanh()                # [B,T,6]
        lam = self._exc_seq(obs, dtype)                      # [B,T,2]
        exg = self.exc_to_gru(lam).tanh()                    # [B,T,H+6]
        base = base + 0.1 * exg[..., :base.shape[-1]]
        x = torch.cat([base, pproj], dim=-1)
        out, _ = self.gru(x)
        return out

    def step_context(self, obs, state):
        base, dtype = self._build_inputs(obs)                 # [B,H] (raw_features on [B,...])
        # bank update needs history; fold causal snapshot: use single-step recursion from state bank
        if state is None:
            bstate = base.new_zeros((base.size(0), 2 * self.N_PERSIST))
            gru_h = base.new_zeros((base.size(0), base.size(1)))
            exc_h = base.new_zeros((base.size(0),))
        else:
            gru_h = state[:, : base.size(1)]
            bstate = state[:, base.size(1): base.size(1) + 2 * self.N_PERSIST]
            exc_h = state[:, -1]
        s = self._flow_sign(obs, dtype)                       # [B]
        flow = self._raw_signed_flow(obs, dtype)
        sp = F.softplus(flow)
        sn = F.softplus(-flow)
        r = self._persist_rates().to(dtype)                   # [P]
        # split bstate into pos/neg banks of size P
        bp = bstate[:, : self.N_PERSIST]
        bn = bstate[:, self.N_PERSIST:]
        bp = r * bp + sp.unsqueeze(-1)
        bn = r * bn + sn.unsqueeze(-1)
        bank = torch.cat([torch.log1p(bp), torch.log1p(bn)], dim=-1)  # [B,2P]
        pproj = self.persist_proj(bank).tanh()                # [B,6]

        # excitation single step
        mu = F.softplus(self.exc_mu) + 1e-3
        A = torch.sigmoid(self.exc_A) * 0.9
        Bc = F.softplus(self.exc_B) * 0.1
        beta = F.softplus(self.exc_beta) + 1e-3
        exc_h = mu + A * exc_h * torch.exp(-beta) + Bc * s
        lam = torch.stack([torch.log1p(exc_h), exc_h], dim=-1)  # [B,2]
        exg = self.exc_to_gru(lam).tanh()
        base = base + 0.1 * exg[..., : base.shape[-1]]

        x = torch.cat([base, pproj], dim=-1).unsqueeze(1)     # [B,1,H+6]
        _, h = self.gru(x, gru_h.unsqueeze(0))
        ctx = h[0]
        new_bstate = torch.cat([bp, bn], dim=-1)
        next_state = torch.cat([ctx, new_bstate, exc_h.unsqueeze(-1)], dim=-1)
        return ctx, next_state
