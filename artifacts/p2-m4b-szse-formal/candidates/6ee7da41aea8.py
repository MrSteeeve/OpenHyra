import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        self.queue_gate = nn.Linear(20, 32)
        nn.init.zeros_(self.queue_gate.weight)
        nn.init.zeros_(self.queue_gate.bias)

    def _encode(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        q = obs.book_shares.to(dtype=x.dtype).clamp_min(0)
        depth = torch.log1p(q)
        bid, ask = depth.unbind(dim=-2)
        contrast = (bid - ask).tanh()
        liquidity = (bid + ask) / (1 + bid + ask)
        paired = torch.cat((contrast, liquidity), dim=-1)
        return x * (1 + 0.5 * self.queue_gate(paired).tanh())

    def sequence_context(self, obs):
        return self.gru(self._encode(obs))[0]

    def step_context(self, obs, state):
        x = self._encode(obs)
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        return h[0], h[0]
