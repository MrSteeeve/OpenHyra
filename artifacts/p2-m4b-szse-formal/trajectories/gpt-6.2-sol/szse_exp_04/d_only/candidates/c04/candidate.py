import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 48, batch_first=True)
        self.force = nn.Linear(4, 12, bias=False)
        self.decay = nn.Parameter(torch.linspace(-2.0, 2.0, 12))
        self.side_mix = nn.Parameter(torch.zeros(2, 12))
        self.depth_gain = nn.Parameter(torch.full((12,), -2.0))

    def _terms(self, obs, x):
        e = obs.previous_event.to(x.dtype)
        e = e.sign() * e.abs().log1p()
        depth = obs.book_shares[..., :, 0].to(x.dtype).clamp_min(0).log1p()
        weight = (1.0 + depth.mean(dim=-1, keepdim=True)).reciprocal()
        r = 0.55 + 0.43 * self.decay.sigmoid()
        local = (depth / (1.0 + depth)) @ self.side_mix.softmax(dim=0)
        carry = r * (1.0 - self.depth_gain.sigmoid() * local)
        inject = (1.0 - r) * weight * self.force(e).tanh()
        return carry, inject

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        if x.size(1) == 0:
            return x.new_zeros((x.size(0), 0, 60))
        baseline, _ = self.gru(x)
        carry, inject = self._terms(obs, x)
        q = x.new_zeros((x.size(0), 12))
        path = []
        for a, u in zip(carry.unbind(1), inject.unbind(1)):
            q = a * q + u
            path.append(q)
        return torch.cat((baseline, torch.stack(path, dim=1)), dim=-1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        baseline, q = state.split((48, 12), dim=-1)
        _, h = self.gru(x.unsqueeze(1), baseline.contiguous().unsqueeze(0))
        carry, inject = self._terms(obs, x)
        context = torch.cat((h[0], carry * q + inject), dim=-1)
        return context, context
