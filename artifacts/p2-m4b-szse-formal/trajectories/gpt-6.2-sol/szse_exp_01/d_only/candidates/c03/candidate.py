import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.baseline = nn.GRUCell(32, 30)
        self.drive = nn.Linear(62, 6)
        self.readout = nn.Linear(30, 30, bias=False)
        self.register_buffer(
            "retention",
            torch.exp(-torch.log(torch.tensor(2.0)) /
                      torch.tensor([1.25, 4., 12., 36., 100.])),
        )

    def _advance(self, x, state):
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        slow, bank = state.split(30, dim=-1)
        drive = self.drive(torch.cat((x, slow), dim=-1)).tanh()
        r = self.retention.to(dtype=x.dtype)[None, :, None]
        bank = r * bank.reshape(x.size(0), 5, 6)
        bank = (bank + (1.0 - r) * drive[:, None, :]).flatten(1)
        slow = slow + 0.1 * (self.baseline(x, slow) - slow)
        context = torch.cat((slow + self.readout(bank).tanh(), slow), dim=-1)
        return context, torch.cat((slow, bank), dim=-1)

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
