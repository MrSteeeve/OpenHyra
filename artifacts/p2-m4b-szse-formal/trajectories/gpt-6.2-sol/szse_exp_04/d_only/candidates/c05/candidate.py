import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 48, batch_first=True)
        self.force = nn.Linear(4, 12, bias=False)
        self.decay = nn.Parameter(torch.linspace(-2., 2., 12).reshape(2, 6))
        self.depth_gain = nn.Parameter(torch.full((2, 6), -2.))

    def _terms(self, obs, x):
        ticks = obs.book_ticks[..., :6].to(torch.int64)
        depth = obs.book_shares[..., :6].to(x.dtype).clamp_min(0).log1p()
        e = obs.previous_event.to(x.dtype)
        e = e.sign() * e.abs().log1p()
        r = 0.55 + 0.43 * self.decay.sigmoid()
        carry = r * (1. - self.depth_gain.sigmoid() * depth / (1. + depth))
        force = self.force(e).unflatten(-1, (2, 6)).tanh()
        inject = (1. - r) * force / (1. + depth)
        return ticks, carry, inject

    def _advance(self, q, ticks, prev_ticks, carry, inject):
        # Reindex each side independently by exact resting price.
        if prev_ticks is not None:
            match = ticks.unsqueeze(-1) == prev_ticks.unsqueeze(-2)
            source = match.to(torch.int64).argmax(dim=-1)
            q = q.gather(-1, source) * match.any(dim=-1).to(q.dtype)
        return carry * q + inject

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        if x.size(1) == 0:
            return x.new_zeros((x.size(0), 0, 60))
        baseline, _ = self.gru(x)
        ticks, carry, inject = self._terms(obs, x)
        q = x.new_zeros((x.size(0), 2, 6))
        prev_ticks = None
        path = []
        for p, a, u in zip(ticks.unbind(1), carry.unbind(1), inject.unbind(1)):
            q = self._advance(q, p, prev_ticks, a, u)
            path.append(q.flatten(-2))
            prev_ticks = p
        return torch.cat((baseline, torch.stack(path, dim=1)), dim=-1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        if state is None:
            baseline = x.new_zeros((x.size(0), 48))
            q = x.new_zeros((x.size(0), 2, 6))
            prev_ticks = None
        else:
            baseline, q, prev_ticks = state
        _, h = self.gru(x.unsqueeze(1), baseline.contiguous().unsqueeze(0))
        ticks, carry, inject = self._terms(obs, x)
        q = self._advance(q, ticks, prev_ticks, carry, inject)
        return torch.cat((h[0], q.flatten(-2)), dim=-1), (h[0], q, ticks)
