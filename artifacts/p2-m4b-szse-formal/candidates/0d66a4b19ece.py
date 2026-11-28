import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.event_drive = nn.Linear(4, 3)
        self.gru = nn.GRUCell(44, 48)
        self.register_buffer(
            "retention", torch.tensor([0.65, 0.85, 0.95, 0.985]).view(1, 4, 1)
        )

    def _encode(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        event = obs.previous_event.to(dtype=x.dtype)
        drive = self.event_drive(event.sign() * event.abs().log1p()).tanh()
        return x, drive

    def _update(self, x, drive, state):
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        r = self.retention.to(dtype=x.dtype)
        memory = state[:, 48:].reshape(x.size(0), 4, 3)
        memory = (r * memory + (1 - r) * drive.unsqueeze(1)).flatten(1)
        h = self.gru(torch.cat((x, memory), dim=-1), state[:, :48])
        return torch.cat((h, memory), dim=-1)

    def step_context(self, obs, state):
        x, drive = self._encode(obs)
        context = self._update(x, drive, state)
        return context, context

    def sequence_context(self, obs):
        x, drive = self._encode(obs)
        state = None
        contexts = []
        for t in range(x.size(1)):
            state = self._update(x[:, t], drive[:, t], state)
            contexts.append(state)
        if not contexts:
            return x.new_empty((x.size(0), 0, 60))
        return torch.stack(contexts, dim=1)
