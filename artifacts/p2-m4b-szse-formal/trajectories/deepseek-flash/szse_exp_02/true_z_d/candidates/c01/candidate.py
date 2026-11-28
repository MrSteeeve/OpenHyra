from torch import nn
import torch
from stochopia.neural.probe_features import ProbeBase, input_projection, previous_flow

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 44, batch_first=True)
        # multiscale retention kernels for signed-flow memory (C03)
        self.flow_proj = nn.Linear(4, 8)   # per-sample 8 signed-flow scalars
        self.register_buffer("rates", torch.tensor([0.6, 0.75, 0.85, 0.92, 0.97, 0.99, 0.7, 0.95]))
        self.register_buffer("weights", torch.linspace(0.3, 1.0, 8))
        self.out = nn.Linear(44 + 8, 60)

    def _flow(self, obs):
        # previous_event [...,4] -> bounded signed-flow scalars [...,8]
        e = obs.previous_event
        s = e[..., 0] * e[..., 2].abs()  # sign * size proxy
        q = e[..., 1] * e[..., 3].abs()  # cancel side proxy
        base = torch.stack([s, q, e[..., 0], e[..., 2].abs(), e[..., 3].abs(), s + q, s * q, e[..., 0].abs()], dim=-1)
        return torch.tanh(self.flow_proj(base))

    def _combine(self, gru_h, mem):
        return self.out(torch.cat([gru_h, mem], dim=-1)).tanh()

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        h = self.gru(x)[0]
        f = self._flow(obs)                       # [B,T,8]
        r = self.rates                           # [8]
        mem = torch.zeros_like(f)
        acc = torch.zeros_like(f[..., 0, :])     # [B,8]
        outs = []
        for t in range(f.size(1)):
            acc = acc * r + self.weights * f[:, t]
            outs.append(self._combine(h[:, t], acc))
        return torch.stack(outs, dim=1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        prior = x.new_zeros((x.size(0), 44)) if state is None else state[0]
        mem_prev = x.new_zeros((x.size(0), 8)) if state is None else state[1]
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        mem = mem_prev * self.rates + self.weights * self._flow(obs)
        ctx = self._combine(h[0], mem)
        return ctx, (h[0], mem)
