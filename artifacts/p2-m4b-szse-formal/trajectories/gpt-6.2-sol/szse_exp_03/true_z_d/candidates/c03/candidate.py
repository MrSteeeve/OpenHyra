import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.event_drive = nn.Linear(4, 6, bias=False)
        self.cell = nn.GRUCell(38, 54)
        self.register_buffer(
            "retain",
            torch.exp(-1.0 / torch.tensor([2., 4., 8., 16., 32., 64.])),
        )

    def _advance(self, x, event, state):
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        h, memory = state.split((54, 6), dim=-1)
        drive = self.event_drive(event.to(dtype=x.dtype)).tanh()
        r = self.retain.to(dtype=drive.dtype)
        memory = r * memory + (1.0 - r) * drive
        h = self.cell(torch.cat((x, memory), dim=-1), h)
        return torch.cat((h, memory), dim=-1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        context = self._advance(x, obs.previous_event, state)
        return context, context

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        state = None
        contexts = []
        for t in range(x.size(1)):
            state = self._advance(x[:, t], obs.previous_event[:, t], state)
            contexts.append(state)
        if not contexts:
            return x.new_empty((x.size(0), 0, 60))
        return torch.stack(contexts, dim=1)
