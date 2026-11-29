import torch
from torch import nn

from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        self.pressure_projection = nn.Linear(6, 32, bias=False)
        nn.init.normal_(self.pressure_projection.weight, mean=0.0, std=0.01)

        # Columns pool the touch, the first three levels, and all ten levels.
        weights = torch.zeros(10, 3)
        weights[0, 0] = 1.0
        weights[:3, 1] = 1.0 / 3.0
        weights[:, 2] = 1.0 / 10.0
        self.register_buffer("depth_weights", weights)

    def _encode(self, obs):
        base = self.encoder(self.raw_features(obs))
        depth = obs.book_shares.to(dtype=base.dtype).clamp_min(0)
        pooled = depth @ self.depth_weights.to(dtype=base.dtype)
        bid, ask = pooled.unbind(dim=-2)
        imbalance = (bid - ask) / (bid + ask + 1.0)

        # Subtract in tick coordinates before converting the spread to float.
        spread = (obs.book_ticks[..., 1, 0] - obs.book_ticks[..., 0, 0]).to(
            dtype=base.dtype
        )
        spread_gate = spread.clamp_min(1.0).reciprocal().unsqueeze(-1)
        pressure = spread_gate * torch.cat(
            (imbalance, imbalance.pow(3)), dim=-1
        )
        return (base + self.pressure_projection(pressure)).tanh()

    def sequence_context(self, obs):
        return self.gru(self._encode(obs))[0]

    def step_context(self, obs, state):
        x = self._encode(obs)
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        return h[0], h[0]
