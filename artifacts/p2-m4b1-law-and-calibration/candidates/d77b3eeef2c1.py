import torch
from torch import nn

from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)

        self.queue_encoder = nn.Linear(3, 4)
        self.queue_gate = nn.Linear(3, 1)
        self.queue_mix = nn.Linear(80, 32, bias=False)
        self.register_buffer(
            "queue_rank", torch.linspace(0.0, 1.0, 10), persistent=False
        )

        # 16 additional trainable parameters: 26,840 total, state unchanged.
        self.neighbor_gate = nn.Linear(3, 4)

        nn.init.normal_(self.queue_mix.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.queue_gate.weight)
        nn.init.constant_(self.queue_gate.bias, -1.0)
        nn.init.zeros_(self.neighbor_gate.weight)
        nn.init.constant_(self.neighbor_gate.bias, -2.0)

    def _encode(self, obs):
        base = self.encoder(self.raw_features(obs))
        depth = obs.book_shares.to(dtype=base.dtype).clamp_min(0.0)
        log_depth = depth.log1p()
        scaled_depth = log_depth / 8.0
        deeper = torch.cat(
            (log_depth[..., 1:], log_depth[..., -1:]), dim=-1
        )
        contrast = (deeper - log_depth).tanh()
        rank = self.queue_rank.to(dtype=base.dtype).expand_as(log_depth)
        local = torch.stack((scaled_depth, contrast, rank), dim=-1)

        stress = contrast - scaled_depth
        gate = (self.queue_gate(local) + stress.unsqueeze(-1)).sigmoid()
        queue = self.queue_encoder(local).tanh() * gate

        # Edges run from level l+1 to level l independently on each side.
        ticks = obs.book_ticks.to(dtype=base.dtype)
        gap = (ticks[..., 1:] - ticks[..., :-1]).abs()
        edge_features = torch.stack(
            (
                scaled_depth[..., :-1],
                scaled_depth[..., 1:],
                gap.log1p() / 8.0,
            ),
            dim=-1,
        )
        edge_gate = self.neighbor_gate(edge_features).sigmoid()
        attenuation = gap.clamp_min(1.0).reciprocal().unsqueeze(-1)
        source_present = (depth[..., 1:] > 0).unsqueeze(-1)
        message = queue[..., 1:, :] * edge_gate * attenuation * source_present
        queue = torch.cat(
            (queue[..., :-1, :] + message, queue[..., -1:, :]), dim=-2
        )

        residual = self.queue_mix(queue.flatten(start_dim=-3))
        return (base + residual).tanh()

    def sequence_context(self, obs):
        return self.gru(self._encode(obs))[0]

    def step_context(self, obs, state):
        x = self._encode(obs)
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        context = h[0]
        return context, context
