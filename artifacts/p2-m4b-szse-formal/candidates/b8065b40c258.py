import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.event_drive = nn.Linear(4, 2, bias=False)
        self.gru = nn.GRUCell(40, 54)
        self.register_buffer("retention", torch.tensor([0.75, 0.95, 0.99]))

    def _advance(self, x, event, state):
        if state is None:
            state = x.new_zeros(x.size(0), 60)
        h, memory = state.split((54, 6), dim=-1)
        memory = memory.reshape(x.size(0), 3, 2)
        r = self.retention.to(dtype=x.dtype).reshape(1, 3, 1)
        drive = self.event_drive(event.to(dtype=x.dtype)).tanh()
        surprise = drive - memory[:, 1, :]
        memory = (r * memory + (1 - r) * drive.unsqueeze(1)).flatten(1)
        h = self.gru(torch.cat((x, memory, surprise), dim=-1), h)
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
            return x.new_empty(x.size(0), 0, 60)
        return torch.stack(contexts, dim=1)
