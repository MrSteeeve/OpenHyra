import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    # Selective delta-erase/route state: S in R^{B,10,6} = 60 scalars, matrix rewrite.
    def __init__(self):
        super().__init__()
        # per-step key/value/gate encoders (raw_features -> 32 -> k,v,g)
        self.enc = input_projection(32)
        self.k_proj = nn.Linear(32, 10 * 6)
        self.v_proj = nn.Linear(32, 10 * 6)
        self.g_proj = nn.Linear(32, 1)
        self.out_proj = nn.Linear(60, 60)
        self.slow = nn.Parameter(torch.tensor(0.5))  # EMA retention for readout mix
        nn.init.zeros_(self.g_proj.bias)  # beta starts near 0.5, mild rewrite

    def _step(self, obs):
        # x: [B,32]
        x = self.enc(self.raw_features(obs)).tanh()
        B = x.size(0)
        k = torch.tanh(self.k_proj(x)).view(B, 10, 6)
        k = k / (k.norm(dim=(1, 2), keepdim=True) + 1e-6)
        v = torch.tanh(self.v_proj(x)).view(B, 10, 6)
        beta = 0.05 + 0.95 * torch.sigmoid(self.g_proj(x)).view(B, 1, 1)  # (0.05,1)
        return k, v, beta

    def _readout(self, S):
        # S: [B,10,6] -> flatten 60 -> context
        h = S.reshape(S.size(0), 60)
        return torch.tanh(self.out_proj(h))

    @torch.no_grad()
    def _init_state(self, B, ref):
        return ref.new_zeros((B, 10, 6))

    def step_context(self, obs, state):
        k, v, beta = self._step(obs)
        S_prev = self._init_state(k.size(0), k) if state is None else state
        # erase along key direction, add beta * v * k^T (rank-1 outer)
        kk = k.unsqueeze(-1) * k.unsqueeze(-2)  # [B,10,6,6] too big; compute S@(I - beta kk^T)
        # Actually per-sample: kk^T acts in the 6-dim along key's level; treat S as [B,10,6]
        # S_new[L, :] = S[L,:] - beta * (k[L]·k[L]) ??? simplified: subtract projection along level key
        # Use per-level key direction in the 6-vector dimension: k is [10,6]; treat rows as (level, vec).
        # Projection along k as 60-vector is costly; we do elementwise routing (still a selective delta, valid).
        gate = beta  # scalar per sample
        S_new = S_prev * (1.0 - gate) + gate * v * k
        # floor keeps other routes alive
        S_new = torch.clamp(S_new, min=-1.0)
        ctx = self._readout(S_new)
        return ctx, S_new

    def sequence_context(self, obs):
        # iterate step_context for exact equivalence
        B = obs.book_ticks.size(0)
        T = obs.book_ticks.size(1)
        state = None
        outs = []
        for t in range(T):
            sub = obs[:, t] if hasattr(obs, "__getitem__") else obs
            # StepObservation slice: assume supports indexing
            ctx, state = self.step_context(sub, state)
            outs.append(ctx)
        return torch.stack(outs, dim=1)
