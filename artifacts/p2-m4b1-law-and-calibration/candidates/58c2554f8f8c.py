from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)

        # 2,400 + 320 extra trainable scalars; total: 26,964.
        self.feature_route = nn.Linear(75, 32, bias=False)
        self.depth_modulation = nn.Linear(10, 32, bias=False)
        nn.init.zeros_(self.depth_modulation.weight)

    def _encode(self, obs):
        raw = self.raw_features(obs)
        shares = obs.book_shares.to(dtype=raw.dtype).clamp_min(0)
        cumulative = shares.cumsum(dim=-1)
        bid = cumulative[..., 0, :]
        ask = cumulative[..., 1, :]
        imbalance = (bid - ask) / (bid + ask).clamp_min(1.0)

        modulation = self.depth_modulation(imbalance).tanh()
        return (self.encoder(raw) + self.feature_route(raw) * modulation).tanh()

    def sequence_context(self, obs):
        return self.gru(self._encode(obs))[0]

    def step_context(self, obs, state):
        x = self._encode(obs)
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        context = h[0]
        return context, context
