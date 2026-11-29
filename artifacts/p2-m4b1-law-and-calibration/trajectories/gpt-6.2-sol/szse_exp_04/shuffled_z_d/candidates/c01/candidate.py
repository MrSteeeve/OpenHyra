import torch
from torch import nn

from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)

        # Shared across sides; the projection preserves bid/ask identity.
        self.queue_local = nn.Linear(3, 12)
        self.queue_readout = nn.Linear(24, 32, bias=False)
        nn.init.normal_(self.queue_readout.weight, mean=0.0, std=0.01)
        # Added parameters: 48 + 768 = 816. Total: 25,060.

    def _encode(self, obs):
        base = self.encoder(self.raw_features(obs))
        shares = obs.book_shares.to(dtype=base.dtype).clamp_min(0)
        touch = shares[..., 0]
        behind = shares[..., 1:].mean(dim=-1)
        total = shares.sum(dim=-1)

        log_ratio = torch.log1p(touch) - torch.log1p(behind)
        touch_fraction = touch / (1.0 + total)
        features = torch.stack(
            (
                (0.5 * log_ratio).tanh(),
                touch_fraction,
                (0.1 * torch.log1p(total)).tanh(),
            ),
            dim=-1,
        )
        thin_gate = (-log_ratio).sigmoid()
        local = self.queue_local(features).tanh() * thin_gate.unsqueeze(-1)
        residual = self.queue_readout(local.flatten(start_dim=-2))
        return (base + residual).tanh()

    def sequence_context(self, obs):
        return self.gru(self._encode(obs))[0]

    def step_context(self, obs, state):
        x = self._encode(obs)
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        context = h[0]
        return context, context
