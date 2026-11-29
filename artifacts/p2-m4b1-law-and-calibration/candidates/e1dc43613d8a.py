import torch
from torch import nn
from torch.nn import functional as F

from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)

        # 40 + 2 + 2592 additional parameters: 26,878 total.
        self.queue_encoder = nn.Linear(4, 8)
        self.thin_bias = nn.Parameter(torch.zeros(()))
        self.thin_slope = nn.Parameter(torch.zeros(()))
        self.queue_projection = nn.Linear(2 * 10 * 4, 32)
        self.register_buffer(
            "side_code", torch.tensor([-1.0, 1.0]).reshape(2, 1)
        )
        with torch.no_grad():
            self.queue_projection.weight.mul_(0.1)
            self.queue_projection.bias.zero_()

    def _gru_input(self, obs):
        raw = self.raw_features(obs)
        depth = obs.book_shares.to(dtype=raw.dtype).clamp_min(0).log1p()
        relative_depth = depth - depth.mean(dim=-1, keepdim=True)

        # Subtract in tick coordinates before casting to preserve small gaps.
        ticks = obs.book_ticks
        distance = (
            (ticks - ticks[..., :1])
            .to(dtype=raw.dtype)
            .abs()
            .clamp_max(100)
            .log1p()
        )
        side = self.side_code.to(dtype=raw.dtype).expand_as(depth)
        features = torch.stack(
            (0.25 * depth, relative_depth, 0.25 * distance, side), dim=-1
        )
        signal, local_gate = self.queue_encoder(features).chunk(2, dim=-1)
        thin_gate = (
            self.thin_bias - F.softplus(self.thin_slope) * relative_depth
        ).sigmoid()
        queues = signal.tanh() * local_gate.sigmoid() * thin_gate.unsqueeze(-1)
        queue_residual = self.queue_projection(queues.flatten(start_dim=-3))
        return (self.encoder(raw) + queue_residual).tanh()

    def sequence_context(self, obs):
        return self.gru(self._gru_input(obs))[0]

    def step_context(self, obs, state):
        x = self._gru_input(obs)
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        _, h = self.gru(x.unsqueeze(1), state.unsqueeze(0))
        return h[0], h[0]
