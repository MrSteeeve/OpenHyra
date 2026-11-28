import torch
from torch import nn
from torch.nn import functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        self.route = nn.Linear(32, 17)
        with torch.no_grad():
            self.route.bias[-1].fill_(-2.0)

    def _advance(self, x, state):
        if state is None:
            state = x.new_zeros(x.size(0), 60)
        _, h = self.gru(x.unsqueeze(1), state.unsqueeze(0))
        s = h[0].reshape(x.size(0), 10, 6)
        key, value, strength = self.route(x).split((6, 10, 1), dim=-1)
        k = F.normalize(key, dim=-1, eps=1e-4).unsqueeze(-1)
        beta = 0.95 * strength.sigmoid().unsqueeze(-1)
        error = value.tanh().unsqueeze(-1) - s @ k
        return (s + beta * (error @ k.transpose(-1, -2))).flatten(1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        state = self._advance(x, state)
        return state, state

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        if x.size(1) == 0:
            return x.new_empty(x.size(0), 0, 60)
        outputs = []
        state = None
        for xt in x.unbind(dim=1):
            state = self._advance(xt, state)
            outputs.append(state)
        return torch.stack(outputs, dim=1)
