import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32 + 6, 60, batch_first=True)
        # geometric retention rates for multi-scale memory; 6 slow modes
        self.register_buffer("rates", torch.tensor([0.55, 0.7, 0.8, 0.88, 0.93, 0.97]))
        self.to_mem = nn.Linear(60, 6)
        self.gate = nn.Linear(32, 6)

    def _mem_update(self, mem, feat, sign):
        # feat [B,32] encoded features; sign [B] previous sign proxy from event
        v = torch.sigmoid(self.gate(feat)) * sign.unsqueeze(-1)  # [B,6]
        return self.rates.unsqueeze(0) * mem + (1.0 - self.rates).unsqueeze(0) * v

    def _prep(self, obs):
        feat = self.raw_features(obs)
        x = self.encoder(feat).tanh()
        # previous_event[:,0] encodes signed event type; treat as sign proxy in [-1,1]
        ev = obs.previous_event
        sign = torch.tanh(ev[..., 0])
        return x, sign

    def _apply(self, x, sign, mem):
        mem_list = []
        for t in range(x.size(1)):
            mem = self._mem_update(mem, x[:, t], sign[:, t])
            mem_list.append(mem)
        mem_seq = torch.stack(mem_list, dim=1)
        return torch.cat([x, mem_seq], dim=-1)

    def _init_mem(self, x):
        return x.new_zeros((x.size(0), 6))

    def sequence_context(self, obs):
        x, sign = self._prep(obs)
        mem = self._init_mem(x)
        inp = self._apply(x, sign, mem)
        return self.gru(inp)[0]

    def step_context(self, obs, state):
        x, sign = self._prep(obs)
        if state is None:
            mem = self._init_mem(x)
            h = x.new_zeros((x.size(0), 60))
        else:
            mem, h = state[:, :6], state[:, 6:]
        mem = self._mem_update(mem, x, sign)
        inp = torch.cat([x, mem], dim=-1).unsqueeze(1)
        _, hn = self.gru(inp, h.unsqueeze(0))
        hn = hn[0]
        return hn, torch.cat([mem, hn], dim=-1)
