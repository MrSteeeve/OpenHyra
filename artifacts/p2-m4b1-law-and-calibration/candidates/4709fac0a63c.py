import torch
from torch import nn

from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    # Parent: 24,244 parameters. Added: (6*16 + 16) + (32*32)
    # = 1,136 parameters, for a total of 25,380. State: 60 scalars.
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        self.queue_encoder = nn.Linear(6, 16)
        self.queue_to_input = nn.Linear(32, 32, bias=False)
        nn.init.zeros_(self.queue_to_input.weight)

    def _encode(self, obs):
        base = self.encoder(self.raw_features(obs))

        # Keep the two sides distinct; select levels 0, 1, and 2 on each.
        shares = obs.book_shares[..., :3].to(dtype=base.dtype).clamp_min(0)
        total = shares.sum(dim=-1, keepdim=True)
        touch_fraction = shares[..., :1] / total.clamp_min(1.0)

        # Compute relative gaps in ticks before converting to float.
        ticks = obs.book_ticks[..., :3]
        gaps = (ticks[..., 1:] - ticks[..., :1]).abs().to(dtype=base.dtype)
        # An empty queue contributes no price-gap feature.
        gaps = torch.where(
            (shares[..., :1] > 0) & (shares[..., 1:] > 0),
            gaps,
            torch.zeros_like(gaps),
        )

        local = torch.cat(
            (shares.log1p(), touch_fraction, gaps.log1p()), dim=-1
        )
        # Suppress the branch on a side with no displayed depth.
        gate = (1.0 - touch_fraction) * (total > 0).to(dtype=base.dtype)
        reactive = gate * self.queue_encoder(local).tanh()
        bid_ask = torch.cat((reactive[..., 0, :], reactive[..., 1, :]), dim=-1)
        return (base + self.queue_to_input(bid_ask)).tanh()

    def sequence_context(self, obs):
        return self.gru(self._encode(obs))[0]

    def step_context(self, obs, state):
        x = self._encode(obs)
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        context = h[0]
        return context, context
