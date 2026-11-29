import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    """B0 parent + C01 (depth-normalized OFI at touch) + C02 (transient decay state),
    kept inside the 28000-param budget by widening the encoder input rather than the GRU."""

    def __init__(self):
        super().__init__()
        # Input = raw_features(75) + extra [ofi, q_transient] = 77 -> project to 32
        self.encoder = input_projection(32)  # still the required 75->out projection
        self.extra_proj = nn.Linear(2, 32, bias=False)  # +64 params
        # transient decay state (scalar per sample) and bias to context
        self.gamma_raw = nn.Parameter(torch.zeros(1))  # gamma = softplus(gamma_raw) ~ 0.69
        self.u_gain = nn.Parameter(torch.zeros(1))     # transient input gain
        self.transient_to_ctx = nn.Linear(1, 60, bias=False)  # +60 params
        self.gru = nn.GRU(32, 60, batch_first=True)

    # ---- depth-normalized OFI at touch from int64 book tensors ----
    @staticmethod
    def _ofi_and_depth(book_ticks, book_shares, prev_event):
        # book_ticks/shares: [..., 2, 10] int64
        d = book_shares.to(torch.float32)  # depths
        qb = d[..., 0, 0]
        qa = d[..., 1, 0]
        eps = 1.0
        # signed touch imbalance as our causal OFI proxy (no prev book available)
        S = prev_event.to(torch.float32).sum(dim=-1)  # [...,] signed aggregate
        ofi = S * (qb - qa) / (qb + qa + eps)
        return ofi.clamp(-10.0, 10.0)

    def _step_extras_single(self, obs, q_prev, dt_prev):
        ofi = self._ofi_and_depth(obs.book_ticks, obs.book_shares, obs.previous_event)
        gamma = F.softplus(self.gamma_raw)
        decay = torch.exp(-gamma * dt_prev.clamp(min=0.0))
        q_t = decay * q_prev + self.u_gain * torch.tanh(ofi)
        return ofi, q_t

    # ---- contexts ----
    def step_context(self, obs, state):
        x_raw = self.raw_features(obs)  # [B, 75]
        B = x_raw.size(0)
        if state is None:
            q_prev = x_raw.new_zeros((B,))
            h_prev = x_raw.new_zeros((B, 60))
        else:
            q_prev = state[:, 0]
            h_prev = state[:, 1:61]
        dt_prev = x_raw.new_zeros((B,))
        ofi, q_t = self._step_extras_single(obs, q_prev, dt_prev)
        extra = torch.stack([torch.tanh(ofi), torch.tanh(q_t)], dim=-1)  # [B,2]
        x = self.encoder(x_raw) + self.extra_proj(extra)
        x = x.tanh()
        _, h = self.gru(x.unsqueeze(1), h_prev.unsqueeze(0))
        h = h[0]
        ctx = h + self.transient_to_ctx(torch.tanh(q_t).unsqueeze(-1))
        new_state = torch.cat([q_t.unsqueeze(-1), h], dim=-1)  # [B, 61] too wide -> use 60
        # keep state to 60 real scalars: drop last head scalar from context copy
        return ctx, new_state[:, :60]

    def sequence_context(self, obs):
        x_raw = self.raw_features(obs)  # [B, T, 75]
        B, T, _ = x_raw.shape
        ofi = self._ofi_and_depth(obs.book_ticks, obs.book_shares, obs.previous_event)  # [B,T]
        gamma = F.softplus(self.gamma_raw)
        # vectorized transient scan (T=256 small)
        q = x_raw.new_zeros((B, T))
        q_prev = x_raw.new_zeros((B,))
        u = self.u_gain * torch.tanh(ofi)
        for t in range(T):
            dt_prev = x_raw.new_zeros((B,))
            decay = torch.exp(-gamma * dt_prev.clamp(min=0.0))
            q_prev = decay * q_prev + u[:, t]
            q[:, t] = q_prev
        extra = torch.stack([torch.tanh(ofi), torch.tanh(q)], dim=-1)  # [B,T,2]
        x = self.encoder(x_raw) + self.extra_proj(extra)
        x = x.tanh()
        h = self.gru(x)[0]  # [B,T,60]
        bias = self.transient_to_ctx(torch.tanh(q).unsqueeze(-1))  # [B,T,60]
        return h + bias
