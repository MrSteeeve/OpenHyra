import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 44, batch_first=True)
        self.scales = nn.Parameter(torch.tensor([-1.4,-0.4,0.4,1.4,2.4]))
        self.mem_proj = nn.Linear(5, 16)
        self.mix = nn.Linear(32 + 16, 60)

    def _mem(self, x, prev_e, is_own, m):
        # bounded signed flow proxy from last event (coarse sign/dir)
        g = torch.tanh(prev_e[..., 0] + 0.5*prev_e[..., 1]) * (1.0 - is_own.float())
        r = torch.sigmoid(self.scales)  # (5,) in (0,1)
        g = g.unsqueeze(-1)             # [...,1]
        m = r * m + (1.0 - r) * g       # [...,5]
        return m

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        B, T, _ = x.shape
        m = x.new_zeros((B, 5))
        mems = []
        pe = obs.previous_event
        io = obs.is_own
        for t in range(T):
            m = self._mem(x, pe[:, t], io[:, t], m)
            mems.append(m)
        mem = torch.stack(mems, dim=1)  # [B,T,5]
        g = self.gru(x)[0]              # [B,T,44]
        z = torch.cat([self.mem_proj(mem), g], dim=-1)
        return torch.tanh(self.mix(z))

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        if state is None:
            h = x.new_zeros((x.size(0), 44))
            m = x.new_zeros((x.size(0), 5))
        else:
            h, m = state
        m = self._mem(x, obs.previous_event, obs.is_own, m)
        _, hn = self.gru(x.unsqueeze(1), h.unsqueeze(0))
        h = hn[0]
        z = torch.cat([self.mem_proj(m), h], dim=-1)
        return torch.tanh(self.mix(z)), (h, m)
