import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.signal = nn.Linear(32, 12)
        self.forecast = nn.Linear(12, 12, bias=False)
        nn.init.zeros_(self.forecast.weight)
        self.innovation_gate = nn.Parameter(torch.full((12,), -2.0))
        self.register_buffer(
            "retention", 1.0 - torch.logspace(-1.0, -2.2, 12)
        )
        self.fast = nn.GRUCell(44, 48)

    def _transition(self, x, state):
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        fast, slow = state.split((48, 12), dim=-1)
        predicted = self.forecast(slow).tanh()
        observed = self.signal(x).tanh()
        innovation = self.innovation_gate.sigmoid() * (observed - predicted)
        fast = self.fast(torch.cat((x, innovation), dim=-1), fast)
        retain = self.retention.to(dtype=observed.dtype)
        slow = retain * slow + (1.0 - retain) * observed
        return torch.cat((fast, slow), dim=-1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        context = self._transition(x, state)
        return context, context

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        if x.size(1) == 0:
            return x.new_empty((x.size(0), 0, 60))
        state = None
        contexts = []
        for current in x.unbind(dim=1):
            state = self._transition(current, state)
            contexts.append(state)
        return torch.stack(contexts, dim=1)
