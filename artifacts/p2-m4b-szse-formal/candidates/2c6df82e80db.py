import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.drive = nn.Linear(32, 4)
        self.gru = nn.GRUCell(44, 48)
        self.register_buffer(
            "retention", torch.tensor([0.72, 0.93, 0.985]).reshape(1, 3, 1)
        )

    def _advance(self, x, state):
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        fast, slow = state.split((48, 12), dim=-1)
        fast = self.gru(torch.cat((x, slow), dim=-1), fast)
        r = self.retention.to(dtype=x.dtype)
        u = self.drive(x).tanh().unsqueeze(1)
        slow = r * slow.reshape(x.size(0), 3, 4) + (1.0 - r) * u
        return torch.cat((fast, slow.flatten(1)), dim=-1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        state = self._advance(x, state)
        return state, state

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        if x.size(1) == 0:
            return x.new_empty((x.size(0), 0, 60))
        state = None
        contexts = []
        for xt in x.unbind(dim=1):
            state = self._advance(xt, state)
            contexts.append(state)
        return torch.stack(contexts, dim=1)
