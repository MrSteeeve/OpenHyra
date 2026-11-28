import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 36, batch_first=True)
        # two geometric-leak flow-memory scales -> 12+12=24 extra state
        self.mem_proj = nn.Linear(32, 24)
        r = torch.tensor([0.95]*12 + [0.995]*12)
        self.register_buffer("r", r)
        self.gate = nn.Linear(32, 24)

    def _scale(self, x):  # x [...,32] -> memory increment [...,24]
        return torch.tanh(self.mem_proj(x))

    def sequence_context(self, obs):
        f = self.raw_features(obs)
        x = self.encoder(f).tanh()                # [B,T,32]
        hgru = self.gru(x)[0]                     # [B,T,36]
        u = self._scale(x)                        # [B,T,24]
        # closed-form geometric leak over time
        mem = []
        m = x.new_zeros((x.size(0), 24))
        alpha = (1 - self.r)
        for t in range(x.size(1)):
            m = self.r * m + alpha * u[:, t]
            mem.append(m)
        mem = torch.stack(mem, dim=1)             # [B,T,24]
        return torch.cat([hgru, mem], dim=-1)     # [B,T,60]

    def step_context(self, obs, state):
        f = self.raw_features(obs)
        x = self.encoder(f).tanh()                # [B,32]
        if state is None:
            h = x.new_zeros((x.size(0), 36))
            m = x.new_zeros((x.size(0), 24))
        else:
            h = state[:, :36]
            m = state[:, 36:]
        _, hn = self.gru(x.unsqueeze(1), h.unsqueeze(0))
        h = hn[0]
        u = self._scale(x)
        m = self.r * m + (1 - self.r) * u
        ctx = torch.cat([h, m], dim=-1)           # [B,60]
        return ctx, ctx
