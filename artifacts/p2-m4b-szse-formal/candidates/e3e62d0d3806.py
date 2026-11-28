import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.drive = nn.Linear(32, 3)
        self.gru = nn.GRU(44, 48, batch_first=True)
        self.register_buffer(
            "retention", torch.tensor([0.65, 0.85, 0.95, 0.985]).reshape(1, 4, 1)
        )

    def _advance(self, x, state):
        if state is None:
            state = x.new_zeros(x.size(0), 60)
        prior = state[:, :48]
        traces = state[:, 48:].reshape(x.size(0), 4, 3)
        drive = self.drive(x).tanh().unsqueeze(1)
        rate = self.retention.to(dtype=x.dtype)
        traces = (rate * traces + (1 - rate) * drive).flatten(1)
        gru_input = torch.cat((x, traces), dim=-1).unsqueeze(1)
        _, hidden = self.gru(gru_input, prior.unsqueeze(0).contiguous())
        return torch.cat((hidden[0], traces), dim=-1)

    def step_context(self, obs, state):
        context = self._advance(self.encoder(self.raw_features(obs)).tanh(), state)
        return context, context

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        state = None
        contexts = []
        for frame in x.unbind(dim=1):
            state = self._advance(frame, state)
            contexts.append(state)
        return torch.stack(contexts, dim=1) if contexts else x.new_empty(x.size(0), 0, 60)
