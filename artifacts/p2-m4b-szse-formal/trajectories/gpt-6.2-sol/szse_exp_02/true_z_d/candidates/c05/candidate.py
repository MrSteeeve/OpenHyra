from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        self.pressure = nn.Linear(10, 12, bias=False)
        self.history = nn.Linear(60, 12)
        self.mix = nn.Linear(12, 60, bias=False)
        nn.init.zeros_(self.mix.weight)

    def _readout(self, h, obs):
        depth = obs.book_shares.to(dtype=h.dtype).clamp_min(0)
        bid, ask = depth.unbind(dim=-2)
        scale = bid.maximum(ask).clamp_min(1)
        bid, ask = bid / scale, ask / scale
        imbalance = (bid - ask) / (bid + ask + scale.reciprocal())
        interaction = self.pressure(imbalance).tanh() * self.history(h).tanh()
        return h + self.mix(interaction).tanh()

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        h, _ = self.gru(x)
        return self._readout(h, obs)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        h = h[0]
        return self._readout(h, obs), h
