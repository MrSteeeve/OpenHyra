import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.event_code = nn.Linear(4, 1)
        self.mix = nn.Parameter(torch.zeros(4))
        self.register_buffer("retention", torch.tensor([0.70, 0.88, 0.96, 0.99]))
        self.gru = nn.GRUCell(34, 56)

    def _update(self, x, code, own, state):
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        h, traces = state.split((56, 4), dim=-1)
        forecast = (traces * self.mix.softmax(dim=0).to(x)).sum(-1, keepdim=True)
        own = own.unsqueeze(-1)
        # Own events reach the response path without being background-demeaned.
        innovation = code - (1 - own) * forecast
        h = self.gru(torch.cat((x, innovation, own), dim=-1), h)
        traces = traces + (1 - own) * (1 - self.retention.to(x)) * (code - traces)
        return torch.cat((h, traces), dim=-1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        code = self.event_code(obs.previous_event.to(x)).tanh()
        context = self._update(x, code, obs.is_own.to(x), state)
        return context, context

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        codes = self.event_code(obs.previous_event.to(x)).tanh()
        own = obs.is_own.to(x)
        state = None
        contexts = []
        for t in range(x.size(1)):
            state = self._update(x[:, t], codes[:, t], own[:, t], state)
            contexts.append(state)
        return torch.stack(contexts, dim=1) if contexts else x.new_empty(
            (x.size(0), 0, 60)
        )
