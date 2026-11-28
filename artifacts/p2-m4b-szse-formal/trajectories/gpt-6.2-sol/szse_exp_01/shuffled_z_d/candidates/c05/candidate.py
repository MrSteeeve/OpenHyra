from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        self.pressure = nn.Linear(3, 60, bias=False)
        nn.init.zeros_(self.pressure.weight)

    def _readout(self, obs, hidden):
        depth = obs.book_shares[..., :3].to(hidden.dtype).clamp_min(0)
        depth = depth.cumsum(dim=-1)
        bid, ask = depth.unbind(dim=-2)
        imbalance = (bid - ask) / (1.0 + bid + ask)
        ticks = obs.book_ticks
        spread = (ticks[..., 1, 0] - ticks[..., 0, 0]).abs()
        spread = spread.to(hidden.dtype).clamp_min(1).unsqueeze(-1)
        signal = imbalance * imbalance.abs() / spread
        return hidden + self.pressure(signal)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        hidden, _ = self.gru(x)
        return self._readout(obs, hidden)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        return self._readout(obs, h[0]), h[0]
