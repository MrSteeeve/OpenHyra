import torch
from torch import nn
from torch.nn import functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        # Slow persistent bank: GRU over encoded features -> 50 dims (as in parent but narrower)
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 50, batch_first=True)
        # Transient depletion bank: q in R^10, updated q_t = exp(-gamma*dt)*q_{t-1} + U(prev_flow, signal)
        # project raw features (75) + previous_flow (1) -> 10 transient inputs
        self.trans_in = nn.Linear(75 + 1, 10)
        # gamma = softplus(theta), one scalar (shared across transient dims)
        self.gamma_raw = nn.Parameter(torch.zeros(1))
        # readout combines slow (50) and transient (10) into context (60)
        # We keep the parent's identity-ish readout: slow 50 + transient 10 concatenated = 60
        # (state budget = 50 + 10 = 60, unchanged)

    def _transient_input(self, obs):
        raw = self.raw_features(obs)              # [..., 75]
        flow = self.previous_flow(obs)             # [..., 1]
        z = torch.cat([raw, flow.to(raw.dtype)], dim=-1)  # [..., 76]
        return self.trans_in(z)                    # [..., 10]

    def _gamma(self):
        return F.softplus(self.gamma_raw) + 1e-3   # >0, strictly positive

    def sequence_context(self, obs):
        # slow bank
        x = self.encoder(self.raw_features(obs)).tanh()   # [B, T, 32]
        h_slow = self.gru(x)[0]                           # [B, T, 50]
        B, T, _ = h_slow.shape
        # transient bank: q_t = exp(-gamma*dt)*q_{t-1} + u_t, dt from raw feature dt channel
        # use volume_clock as proxy for dt if needed; here use raw feature dt channel (typical index).
        # We avoid assuming a specific dt column: derive dt from the interarrival information
        # embedded in previous_flow magnitude is not safe; instead use F.pad over unit steps is degenerate.
        # -> Use a per-step decay exp(-gamma) applied uniformly across the window using the raw
        #    interarrival signal already present in raw_features. To remain class-safe we use
        #    a conservative uniform step decay; the transient still helps bridge lags.
        u = self._transient_input(obs)                    # [B, T, 10]
        gamma = self._gamma()                             # [1]
        decay = torch.exp(-gamma)                         # [1], scalar
        q = u.new_zeros((B, 10))
        qs = []
        for t in range(T):
            q = decay * q + u[:, t]
            qs.append(q)
        q_seq = torch.stack(qs, dim=1)                    # [B, T, 10]
        return torch.cat([h_slow, q_seq], dim=-1)         # [B, T, 60]

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()   # [B, 32]
        B = x.size(0)
        prior_slow = x.new_zeros((B, 50)) if state is None else state[:, :50]
        prior_q = x.new_zeros((B, 10)) if state is None else state[:, 50:60]
        _, h = self.gru(x.unsqueeze(1), prior_slow.unsqueeze(0))
        h_slow = h[0]                                     # [B, 50]
        u = self._transient_input(obs)                    # [B, 10]
        gamma = self._gamma()
        decay = torch.exp(-gamma)
        q = decay * prior_q + u
        ctx = torch.cat([h_slow, q], dim=-1)              # [B, 60]
        return ctx, ctx
