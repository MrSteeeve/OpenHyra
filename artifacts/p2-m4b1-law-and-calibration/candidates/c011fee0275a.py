import torch
from torch import nn

from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        # Adds 120 trainable parameters: 24,364 total; 60 state scalars.
        self.pressure_readout = nn.Linear(2, 60, bias=False)
        nn.init.zeros_(self.pressure_readout.weight)

    def _pressure_context(self, obs, dtype):
        touch = obs.book_shares[..., :, 0].to(dtype).clamp_min(0)
        bid, ask = touch.unbind(dim=-1)
        imbalance = (bid - ask) / (bid + ask).clamp_min(1)

        ticks = obs.book_ticks
        spread = (ticks[..., 1, 0] - ticks[..., 0, 0]).to(dtype)
        inv_spread = spread.clamp_min(1).reciprocal()
        linear = imbalance * inv_spread
        basis = torch.stack((linear, linear * imbalance.square()), dim=-1)
        return self.pressure_readout(basis)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        context, _ = self.gru(x)
        return context + self._pressure_context(obs, context.dtype)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        next_state = h[0]
        context = next_state + self._pressure_context(obs, next_state.dtype)
        return context, next_state
