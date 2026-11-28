import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.baseline = nn.GRUCell(32, 30)
        self.innovation = nn.Linear(62, 30)
        self.predict_drive = nn.Linear(30, 30, bias=False)
        nn.init.zeros_(self.predict_drive.weight)
        self.subtract_logit = nn.Parameter(torch.full((30,), -2.0))
        self.log_rate = nn.Parameter(torch.zeros(30))

    def _advance(self, x, state):
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        slow, fast = state.split(30, dim=-1)
        expected = self.predict_drive(slow).tanh()
        observed = self.innovation(torch.cat((x, slow), dim=-1)).tanh()
        drive = observed - self.subtract_logit.sigmoid() * expected
        retain = torch.exp(-0.05 - nn.functional.softplus(self.log_rate))
        fast = retain * fast + (1.0 - retain) * drive
        slow = slow + 0.1 * (self.baseline(x, slow) - slow)
        return torch.cat((slow + fast, slow), dim=-1), torch.cat(
            (slow, fast), dim=-1
        )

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
