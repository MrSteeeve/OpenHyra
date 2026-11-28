import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.baseline = nn.GRUCell(32, 30)
        self.innovation = nn.Linear(62, 30)
        self.log_rate = nn.Parameter(torch.zeros(30))

    def _advance(self, x, state):
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        slow, fast = state.split(30, dim=-1)
        drive = self.innovation(torch.cat((x, slow), dim=-1)).tanh()
        rate = 0.05 + torch.nn.functional.softplus(self.log_rate)
        retain = torch.exp(-rate)
        fast = retain * fast + (1.0 - retain) * drive
        proposal = self.baseline(x, slow)
        slow = slow + 0.1 * (proposal - slow)
        context = torch.cat((slow + fast, slow), dim=-1)
        return context, torch.cat((slow, fast), dim=-1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        return self._advance(x, state)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        if x.size(1) == 0:
            return x.new_empty((x.size(0), 0, 60))
        state = None
        contexts = []
        for xt in x.unbind(dim=1):
            context, state = self._advance(xt, state)
            contexts.append(context)
        return torch.stack(contexts, dim=1)
