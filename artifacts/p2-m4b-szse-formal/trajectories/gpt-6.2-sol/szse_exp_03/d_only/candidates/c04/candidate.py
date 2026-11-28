import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        self.local = nn.Linear(2, 8)
        self.level_weights = nn.Parameter(torch.zeros(10, 8))
        self.touch_threshold = nn.Parameter(torch.full((8,), 6.0))
        self.readout = nn.Linear(16, 60, bias=False)
        nn.init.zeros_(self.readout.weight)

    def _context(self, shares, hidden):
        depth = shares.to(dtype=hidden.dtype).clamp(0, 1e9).log1p()
        touch = depth[..., :1]
        features = torch.stack((depth / 8, (depth - touch) / 8), dim=-1)
        local = self.local(features).tanh()
        weights = self.level_weights.softmax(dim=0)
        support = (local * weights).sum(dim=-2)
        gate = (self.touch_threshold - touch).sigmoid()
        routed = (gate * support).flatten(start_dim=-2)
        return hidden + 0.25 * self.readout(routed).tanh()

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        hidden, _ = self.gru(x)
        return self._context(obs.book_shares, hidden)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        hidden = h[0]
        return self._context(obs.book_shares, hidden), hidden
