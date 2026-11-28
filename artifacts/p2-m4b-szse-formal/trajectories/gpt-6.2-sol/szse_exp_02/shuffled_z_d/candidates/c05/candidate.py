import torch
from torch import nn
from torch.nn import functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        self.erase_keys = nn.Parameter(torch.randn(2, 60) / 60**0.5)
        self.erase_strength = nn.Parameter(torch.full((2,), -2.0))

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        q = obs.book_shares.to(dtype=x.dtype).clamp_min(0)
        touch = q[..., 0]
        near = 0.5 * q[..., 1] + 0.5 * q[..., 2]
        thin = near / (1.0 + touch + near)
        beta = 0.7 * self.erase_strength.sigmoid() * thin
        return x, beta

    def _advance(self, x, beta, state, keys):
        # Erase only the projection onto each side's learned direction.
        for side in range(2):
            k = keys[side]
            component = (state * k).sum(dim=-1, keepdim=True)
            state = state - beta[:, side:side + 1] * component * k
        _, h = self.gru(x.unsqueeze(1), state.unsqueeze(0))
        return h[0]

    def step_context(self, obs, state):
        x, beta = self._inputs(obs)
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        keys = F.normalize(self.erase_keys, dim=-1, eps=1e-6)
        h = self._advance(x, beta, state, keys)
        return h, h

    def sequence_context(self, obs):
        x, beta = self._inputs(obs)
        state = x.new_zeros((x.size(0), 60))
        keys = F.normalize(self.erase_keys, dim=-1, eps=1e-6)
        outputs = []
        for t in range(x.size(1)):
            state = self._advance(x[:, t], beta[:, t], state, keys)
            outputs.append(state)
        return torch.stack(outputs, dim=1) if outputs else state.unsqueeze(1)[:, :0]
