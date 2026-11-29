import torch
from torch import nn

from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    """c04 with a bounded recorded-tie context gate; 27,922 params, 60 state scalars."""

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)

        self.queue_encoder = nn.Sequential(
            nn.Linear(3, 8),
            nn.Tanh(),
            nn.Linear(8, 2),
            nn.Tanh(),
        )
        self.queue_readout = nn.Linear(40, 60)
        nn.init.zeros_(self.queue_readout.weight)
        nn.init.zeros_(self.queue_readout.bias)

        # (75 + 1) * 8 + 8 * 60 = 1,088 additional parameters.
        self.tie_features = nn.Linear(75, 8)
        self.tie_gain = nn.Linear(8, 60, bias=False)
        nn.init.zeros_(self.tie_gain.weight)

    def _queue_context(self, obs, hidden):
        dtype = hidden.dtype
        depth = obs.book_shares.to(dtype=dtype).clamp_min(0)
        side_mean = depth.mean(dim=-1, keepdim=True)
        relative = depth / (1.0 + side_mean)
        thin_gate = 1.0 / (1.0 + relative)

        ticks = obs.book_ticks.to(dtype=dtype)
        touch_distance = (ticks - ticks[..., :1]).abs()
        touch_distance = touch_distance.masked_fill(
            (depth <= 0) | (depth[..., :1] <= 0), 0.0
        )
        local_features = torch.stack(
            (
                depth.log1p() / 16.0,
                relative.log1p(),
                touch_distance.log1p() / 8.0,
            ),
            dim=-1,
        )
        local = self.queue_encoder(local_features) * thin_gate.unsqueeze(-1)
        correction = self.queue_readout(local.flatten(start_dim=-3))
        return hidden + 0.5 * correction.tanh()

    def _context(self, obs, raw, hidden):
        context = self._queue_context(obs, hidden)
        # Previous-event fields are in head order: event, level, size, wait.
        event = obs.previous_event
        tie = ((event[..., 3:4] == 0) & (event >= 0).all(
            dim=-1, keepdim=True
        )).to(dtype=context.dtype)
        gain = self.tie_gain(self.tie_features(raw).tanh()).tanh()
        return context * (1.0 + 0.25 * tie * gain)

    def sequence_context(self, obs):
        raw = self.raw_features(obs)
        x = self.encoder(raw).tanh()
        hidden, _ = self.gru(x)
        return self._context(obs, raw, hidden)

    def step_context(self, obs, state):
        raw = self.raw_features(obs)
        x = self.encoder(raw).tanh()
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        next_state = h[0]
        return self._context(obs, raw, next_state), next_state
