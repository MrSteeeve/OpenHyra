import torch
from torch import nn

from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)

        # 15 + 3,660 additional parameters: 27,919 total.
        self.queue_encoder = nn.Linear(4, 3)
        self.queue_readout = nn.Linear(60, 60)
        nn.init.zeros_(self.queue_readout.weight)
        nn.init.zeros_(self.queue_readout.bias)

    def _queue_context(self, obs, dtype):
        depth = obs.book_shares.to(dtype=dtype).clamp_min(0)
        log_depth = depth.log1p()
        scarcity = (1.0 + log_depth).reciprocal()
        side_fraction = depth / depth.sum(dim=-1, keepdim=True).clamp_min(1.0)

        ticks = obs.book_ticks
        distance = (ticks - ticks[..., :1]).to(dtype=dtype).abs()
        distance = distance / (1.0 + distance)

        local = torch.stack(
            (log_depth / (1.0 + log_depth), scarcity, side_fraction, distance),
            dim=-1,
        )
        gated = self.queue_encoder(local).tanh() * scarcity.unsqueeze(-1)
        return self.queue_readout(gated.flatten(start_dim=-3)).tanh()

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        hidden, _ = self.gru(x)
        return hidden + self._queue_context(obs, hidden.dtype)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, hidden = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        next_state = hidden[0]
        context = next_state + self._queue_context(obs, next_state.dtype)
        return context, next_state
