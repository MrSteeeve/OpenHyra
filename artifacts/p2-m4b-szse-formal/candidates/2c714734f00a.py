import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.continuation = nn.GRUCell(32, 16)
        self.response = nn.GRUCell(32, 44)
        self.forecast = nn.Linear(16, 32, bias=False)
        self.erase_logit = nn.Parameter(torch.full((32,), -2.0))

    def _advance(self, x, state):
        if state is None:
            state = x.new_zeros(x.size(0), 60)
        slow, fast = state.split((16, 44), dim=-1)
        predicted = self.forecast(slow).tanh()
        innovation = x - self.erase_logit.sigmoid() * predicted
        fast = self.response(innovation, fast)
        slow = self.continuation(x, slow)
        return torch.cat((slow, fast), dim=-1)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        state = None
        contexts = []
        for current in x.unbind(dim=1):
            state = self._advance(current, state)
            contexts.append(state)
        if not contexts:
            return x.new_empty(x.size(0), 0, 60)
        return torch.stack(contexts, dim=1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        state = self._advance(x, state)
        return state, state
