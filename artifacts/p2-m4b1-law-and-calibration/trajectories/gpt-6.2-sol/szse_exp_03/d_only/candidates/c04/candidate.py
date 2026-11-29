import torch
from torch import nn

from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)

        # Added parameters: (3 * 3 + 3) + (60 * 60) = 3612.
        # Total: 27856. Persistent state: 60 scalars per sample.
        self.queue_local = nn.Linear(3, 3)
        self.queue_project = nn.Linear(60, 60, bias=False)
        nn.init.normal_(self.queue_project.weight, mean=0.0, std=0.01)

        self.register_buffer(
            "touch_indicator",
            torch.arange(10, dtype=torch.int64).eq(0),
            persistent=False,
        )

    def _encode(self, obs):
        return self.encoder(self.raw_features(obs)).tanh()

    def _readout(self, obs, hidden):
        depth = obs.book_shares.to(dtype=hidden.dtype).clamp_min(0.0)
        log_depth = torch.log1p(depth) / 8.0
        inverse_depth = (1.0 + depth).reciprocal()
        at_touch = self.touch_indicator.to(dtype=hidden.dtype).expand_as(depth)

        # [..., 2, 10, 3]; preserve all 20 queues and their coordinates.
        local = torch.stack((log_depth, inverse_depth, at_touch), dim=-1)
        queue_features = self.queue_local(local).tanh().flatten(start_dim=-3)
        correction = 0.25 * self.queue_project(queue_features).tanh()
        return hidden + correction

    def sequence_context(self, obs):
        hidden, _ = self.gru(self._encode(obs))
        return self._readout(obs, hidden)

    def step_context(self, obs, state):
        x = self._encode(obs)
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, next_hidden = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        next_state = next_hidden[0]
        return self._readout(obs, next_state), next_state
