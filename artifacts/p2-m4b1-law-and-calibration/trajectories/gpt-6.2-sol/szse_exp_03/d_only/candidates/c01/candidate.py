import torch
from torch import nn

from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)

        # 16 + 2,560 additional parameters: 26,820 total.
        self.queue_features = nn.Linear(1, 8)
        self.queue_readout = nn.Linear(2 * 10 * 8, 32, bias=False)
        nn.init.zeros_(self.queue_readout.weight)

    def _encode(self, obs):
        base = self.encoder(self.raw_features(obs))
        depth = obs.book_shares.to(dtype=base.dtype).clamp_min(0)
        log_depth = torch.log1p(depth).unsqueeze(-1)
        # Use a bounded nonzero floor so deep queues remain visible.
        gate = 0.25 + 0.75 * torch.reciprocal(1.0 + log_depth)
        local = gate * self.queue_features(log_depth).tanh()
        # Preserve all 20 queues in side-major, level-minor order.
        residual = self.queue_readout(local.flatten(start_dim=-3))
        return (base + residual).tanh()

    def sequence_context(self, obs):
        return self.gru(self._encode(obs))[0]

    def step_context(self, obs, state):
        x = self._encode(obs)
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        next_state = h[0]
        return next_state, next_state
