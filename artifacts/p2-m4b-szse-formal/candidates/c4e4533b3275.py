import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.flow = nn.Linear(4, 2, bias=False)
        self.gru = nn.GRU(38, 54, batch_first=True)
        self.register_buffer("retention", torch.tensor([0.75, 0.95, 0.985]))

    def _advance(self, x, u, state):
        if state is None:
            h = x.new_zeros(x.size(0), 54)
            m = u.new_zeros(u.size(0), 3, 2)
        else:
            h, m = state
        r = self.retention.to(dtype=u.dtype).view(1, 3, 1)
        m = r * m + (1 - r) * u.unsqueeze(1)
        traces = m.flatten(1)
        z = torch.cat((x, traces), dim=-1)
        _, h_next = self.gru(z.unsqueeze(1), h.unsqueeze(0))
        h = h_next[0]
        return torch.cat((h, traces), dim=-1), (h, m)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        u = self.flow(obs.previous_event.to(dtype=x.dtype)).tanh()
        return self._advance(x, u, state)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        u = self.flow(obs.previous_event.to(dtype=x.dtype)).tanh()
        state = None
        contexts = []
        for t in range(x.size(1)):
            context, state = self._advance(x[:, t], u[:, t], state)
            contexts.append(context)
        if not contexts:
            return x.new_empty(x.size(0), 0, 60)
        return torch.stack(contexts, dim=1)
