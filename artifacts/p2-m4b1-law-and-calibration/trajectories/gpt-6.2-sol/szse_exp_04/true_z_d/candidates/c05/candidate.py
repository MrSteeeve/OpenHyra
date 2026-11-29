import torch
from torch import nn

from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 56, batch_first=True)

        self.queue_encoder = nn.Linear(3, 4)
        self.queue_gate = nn.Linear(3, 1)
        self.queue_mix = nn.Linear(80, 32, bias=False)
        self.flow_mix = nn.Linear(4, 32, bias=False)
        self.register_buffer(
            "queue_rank", torch.linspace(0.0, 1.0, 10), persistent=False
        )

        nn.init.normal_(self.queue_mix.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.queue_gate.weight)
        nn.init.constant_(self.queue_gate.bias, -1.0)
        nn.init.normal_(self.flow_mix.weight, mean=0.0, std=0.01)

    @staticmethod
    def _touch_flow(ticks, depth, prev_ticks, prev_depth):
        # A higher bid or lower ask improves that side's quote.
        improves = torch.stack(
            (
                ticks[..., 0] > prev_ticks[..., 0],
                ticks[..., 1] < prev_ticks[..., 1],
            ),
            dim=-1,
        )
        unchanged = ticks == prev_ticks
        delta = torch.where(
            unchanged,
            depth - prev_depth,
            torch.where(improves, depth, -prev_depth),
        )
        denom = (depth + prev_depth).sum(dim=-1, keepdim=True).clamp_min(1.0)
        normalized = delta / denom
        bid, ask = normalized.unbind(dim=-1)
        return torch.stack((bid, ask, bid - ask, bid + ask), dim=-1)

    def _encode(self, base, depth, flow):
        log_depth = depth.log1p()
        deeper = torch.cat(
            (log_depth[..., 1:], log_depth[..., -1:]), dim=-1
        )
        contrast = (deeper - log_depth).tanh()
        rank = self.queue_rank.to(dtype=base.dtype).expand_as(log_depth)
        local = torch.stack((log_depth / 8.0, contrast, rank), dim=-1)

        stress = contrast - log_depth / 8.0
        gate = (self.queue_gate(local) + stress.unsqueeze(-1)).sigmoid()
        queue = self.queue_encoder(local).tanh() * gate
        residual = self.queue_mix(queue.flatten(start_dim=-3))
        return (base + residual + self.flow_mix(flow)).tanh()

    def sequence_context(self, obs):
        base = self.encoder(self.raw_features(obs))
        depth = obs.book_shares.to(dtype=base.dtype).clamp_min(0.0)
        ticks = obs.book_ticks[..., 0]
        touch = depth[..., 0]

        # Self-pair the first observation to obtain zero initial flow.
        prev_ticks = torch.cat((ticks[:, :1], ticks[:, :-1]), dim=1)
        prev_touch = torch.cat((touch[:, :1], touch[:, :-1]), dim=1)
        flow = self._touch_flow(ticks, touch, prev_ticks, prev_touch)
        hidden, _ = self.gru(self._encode(base, depth, flow))
        return torch.cat((hidden, flow), dim=-1)

    def step_context(self, obs, state):
        base = self.encoder(self.raw_features(obs))
        depth = obs.book_shares.to(dtype=base.dtype).clamp_min(0.0)
        ticks = obs.book_ticks[..., 0]
        touch = depth[..., 0]

        if state is None:
            hidden = base.new_zeros((base.size(0), 56))
            prev_ticks, prev_touch = ticks, touch
        else:
            hidden, prev_ticks, prev_touch = state

        flow = self._touch_flow(ticks, touch, prev_ticks, prev_touch)
        x = self._encode(base, depth, flow)
        _, next_hidden = self.gru(x.unsqueeze(1), hidden.unsqueeze(0))
        hidden = next_hidden[0]
        context = torch.cat((hidden, flow), dim=-1)
        # Clone the two-element views so state does not retain full book storage.
        return context, (hidden, ticks.clone(), touch.clone())
