import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection, previous_flow

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 44, batch_first=True)
        # C03 multiscale order-flow memory: 6 geometric retention filters over signed event
        r = torch.tensor([0.62, 0.74, 0.84, 0.91, 0.955, 0.982])
        self.register_buffer("r", r)
        self.w = nn.Parameter(torch.zeros(6))  # add to 44 GRU feats + 6 mem + 6 innov + 4 ev = 60
        self.k = nn.Parameter(torch.full((6,), -2.0))  # innovation gains (C08)
        self.ev = nn.Linear(4, 4)  # previous_event residual

    def _slow(self, s, u):
        # s: [B,6], u: [B] signed event in [-1,1]; geometric retention + innovation filter
        pred = (s * self.r).sum(-1)  # expected continuation from slow state
        nu = (u - pred).unsqueeze(-1)  # C08 innovation
        s = s * self.r + torch.sigmoid(self.k) * nu * (1 - self.r)
        return s

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()  # [B,T,32]
        h = self.gru(x)[0]  # [B,T,44]
        u = previous_flow(obs).clamp(-1, 1)  # [B,T]
        B, T, _ = x.shape
        s = x.new_zeros((B, 6))
        mem = []
        for t in range(T):
            s = self._slow(s, u[:, t])
            mem.append(s)
        mem = torch.stack(mem, 1)  # [B,T,6]
        ev = self.ev(obs.previous_event.reshape(B * T, 4)).reshape(B, T, 4).tanh()
        ctx = torch.cat([h, mem * self.w.tanh(), ev], -1)  # [B,T,60]
        return ctx

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        prior = x.new_zeros((x.size(0), 44)) if state is None else state[0]
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        h = h[0]
        s0 = x.new_zeros((x.size(0), 6)) if state is None else state[1]
        u = previous_flow(obs).clamp(-1, 1)
        s = self._slow(s0, u)
        ev = self.ev(obs.previous_event).tanh()
        ctx = torch.cat([h, s * self.w.tanh(), ev], -1)
        return ctx, (h, s)
