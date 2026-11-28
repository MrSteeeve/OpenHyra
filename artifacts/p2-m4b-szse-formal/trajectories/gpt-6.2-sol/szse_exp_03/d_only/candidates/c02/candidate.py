import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.baseline = nn.GRUCell(32, 44)
        self.innovation = nn.Linear(32, 16)
        self.decay = nn.Parameter(torch.linspace(-1.0, 1.0, 16))
        self.readout = nn.Linear(16, 60, bias=False)

    def _advance(self, x, own, state):
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        h, q = state.split((44, 16), dim=-1)
        h = self.baseline(x, h)
        r = 0.55 + 0.43 * self.decay.sigmoid()
        u = self.innovation(x).tanh() * own.to(x.dtype).unsqueeze(-1)
        q = r * q + (1.0 - r) * u
        state = torch.cat((h, q), dim=-1)
        return state + self.readout(q), state

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        return self._advance(x, obs.is_own, state)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        state = None
        contexts = []
        for t in range(x.size(1)):
            context, state = self._advance(x[:, t], obs.is_own[:, t], state)
            contexts.append(context)
        if not contexts:
            return x.new_empty((x.size(0), 0, 60))
        return torch.stack(contexts, dim=1)
