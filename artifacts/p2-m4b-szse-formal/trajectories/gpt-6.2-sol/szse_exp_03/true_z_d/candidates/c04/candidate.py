import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        self.queue_value = nn.Linear(3, 4)
        self.queue_gate = nn.Linear(3, 1)
        self.queue_readout = nn.Linear(80, 32, bias=False)
        nn.init.zeros_(self.queue_readout.weight)

    def _encode(self, obs):
        z = self.encoder(self.raw_features(obs))
        depth = obs.book_shares.to(dtype=z.dtype).clamp_min(0)
        log_depth = depth.log1p()
        log_mean = depth.mean(dim=-1, keepdim=True).log1p()
        ticks = obs.book_ticks.to(torch.int64)
        distance = (ticks - ticks[..., :1]).abs().clamp_max(128)
        local = torch.stack(
            (
                log_depth / 8,
                (log_depth - log_mean).tanh(),
                distance.to(dtype=z.dtype).log1p() / 5,
            ),
            dim=-1,
        )
        # [B, (T), 2, 10, 4]: gate each queue before mixing slots.
        routed = self.queue_gate(local).sigmoid() * self.queue_value(local).tanh()
        return (z + self.queue_readout(routed.flatten(-3))).tanh()

    def sequence_context(self, obs):
        return self.gru(self._encode(obs))[0]

    def step_context(self, obs, state):
        x = self._encode(obs)
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        return h[0], h[0]
