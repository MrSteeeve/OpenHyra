import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.mem = nn.Linear(32, 8)          # signed flow driver -> multiscale
        self.retain = nn.Parameter(torch.sigmoid(torch.linspace(-0.5, 2.5, 8)))
        self.gate = nn.Linear(32, 1)
        self.readout = nn.Linear(32 + 8 * 3, 60)
        self.gru = nn.GRU(60, 60, batch_first=True)

    def _drivers(self, x):
        d = self.mem(x).tanh()               # [.., 8]
        g = torch.sigmoid(self.gate(x) - 2.0)  # C08 bias -2
        return d, g

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        d, g = self._drivers(x)              # [B,8], [B,1]
        h = self.gru(x.unsqueeze(1) if x.size(0) == 0 else x.unsqueeze(1))
        r = self.retain                     # [8]
        prior_mem = x.new_zeros(d.shape) if state is None else state
        mem_new = prior_mem * r + d * g
        h, _ = self.gru(x.unsqueeze(1), torch.zeros(1, x.size(0), 60, device=x.device))
        joined = torch.cat([x, mem_new, mem_new * r, mem_new - prior_mem], dim=-1)
        ctx = self.readout(joined) + h[0]
        return ctx, mem_new

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        d, g = self._drivers(x)              # [B,T,8],[B,T,1]
        r = self.retain
        mems = []
        m = x.new_zeros(d.shape[0], d.shape[2])
        for t in range(d.shape[1]):
            m = m * r + d[:, t] * g[:, t]
            mems.append(m)
        M = torch.stack(mems, dim=1)         # [B,T,8]
        Mprev = torch.cat([torch.zeros_like(M[:, :1]), M[:, :-1]], dim=1)
        joined = torch.cat([x, M, M * r, M - Mprev], dim=-1)
        return self.readout(joined) + self.gru(torch.cat([x, M, M * r, M - Mprev], dim=-1) * 0 + self.readout(joined))[0]
