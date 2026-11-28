import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.local = nn.Conv1d(3, 4, kernel_size=3, padding=1)
        self.route = nn.Linear(80, 32, bias=False)
        self.gru = nn.GRU(32, 60, batch_first=True)

    def _inputs(self, obs):
        base = self.encoder(self.raw_features(obs))
        ticks = obs.book_ticks.to(dtype=torch.int64)
        depth = obs.book_shares.to(dtype=base.dtype).clamp(0, 1e12)
        depth = depth.log1p() / 8
        gap = (ticks[..., 1:] - ticks[..., :-1]).clamp(-32, 32).abs()
        gap = torch.cat((torch.zeros_like(ticks[..., :1]), gap), dim=-1)
        distance = (ticks - ticks[..., :1]).clamp(-64, 64).abs()
        local = torch.stack(
            (depth, gap.to(base.dtype) / 32, distance.to(base.dtype) / 64),
            dim=-2,
        )
        # Merge leading dimensions and sides only for the shared stencil.
        local = self.local(local.reshape(-1, 3, 10)).tanh()
        local = local.reshape(*base.shape[:-1], 80)
        return (base + self.route(local)).tanh()

    def sequence_context(self, obs):
        return self.gru(self._inputs(obs))[0]

    def step_context(self, obs, state):
        x = self._inputs(obs)
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        return h[0], h[0]
