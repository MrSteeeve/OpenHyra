import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.trace_input = nn.Linear(32, 4)
        self.register_buffer("retention", torch.tensor([0.70, 0.94, 0.985]))
        self.gru = nn.GRUCell(44, 48)

    def _advance(self, x, state):
        if state is None:
            state = x.new_zeros((x.shape[0], 60))
        h = state[:, :48]
        m = state[:, 48:].reshape(x.shape[0], 3, 4)
        u = self.trace_input(x).tanh().unsqueeze(1)
        r = self.retention.to(dtype=u.dtype).reshape(1, 3, 1)
        m = r * m + (1 - r) * u
        fast, medium, slow = m.unbind(dim=1)
        bands = torch.cat((fast - medium, medium - slow, slow), dim=-1)
        h = self.gru(torch.cat((x, bands), dim=-1), h)
        context = torch.cat((h, bands), dim=-1)
        state = torch.cat((h, m.flatten(1)), dim=-1)
        return context, state

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        return self._advance(x, state)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        state = None
        contexts = []
        for xt in x.unbind(dim=1):
            context, state = self._advance(xt, state)
            contexts.append(context)
        if not contexts:
            return x.new_empty((x.shape[0], 0, 60))
        return torch.stack(contexts, dim=1)
