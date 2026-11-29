import torch
from torch import nn

from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.queue_map = nn.Linear(5, 4)
        self.queue_projection = nn.Linear(80, 32, bias=False)
        self.gru = nn.GRU(32, 60, batch_first=True)
        self.register_buffer(
            "level_rank", torch.arange(10, dtype=torch.int64), persistent=False
        )
        # 24,244 parent params + 24 local-map params + 2,560 projection params.
        with torch.no_grad():
            self.queue_projection.weight.mul_(0.1)

    def _encode(self, obs):
        raw = self.raw_features(obs)
        dtype = raw.dtype

        log_depth = obs.book_shares.to(dtype=dtype).clamp_min(0).log1p()
        relative_depth = log_depth - log_depth.mean(dim=-1, keepdim=True)
        opposite_depth_gap = log_depth - log_depth.flip(dims=(-2,))

        offsets = (obs.book_ticks - obs.book_ticks[..., :1]).to(dtype=dtype)
        log_distance = offsets.abs().log1p()
        rank = self.level_rank.to(dtype=dtype).expand_as(log_depth) / 9.0

        local = torch.stack(
            (
                (log_depth / 8.0).tanh(),
                (relative_depth / 2.0).tanh(),
                (opposite_depth_gap / 2.0).tanh(),
                (log_distance / 3.0).tanh(),
                rank,
            ),
            dim=-1,
        )
        gate = torch.sigmoid(-relative_depth - 2.0 * rank)
        queues = self.queue_map(local).tanh() * gate.unsqueeze(-1)
        # Flatten side, level and channel; retain all 20 queues in order.
        residual = self.queue_projection(queues.flatten(start_dim=-3))
        return (self.encoder(raw) + residual).tanh()

    def sequence_context(self, obs):
        return self.gru(self._encode(obs))[0]

    def step_context(self, obs, state):
        x = self._encode(obs)
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        context = h[0]
        return context, context
