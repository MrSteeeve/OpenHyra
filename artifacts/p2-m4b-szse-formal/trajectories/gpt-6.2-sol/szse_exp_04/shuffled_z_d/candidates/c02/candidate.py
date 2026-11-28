import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.event_embed = nn.Linear(4, 4)
        self.gru = nn.GRUCell(44, 48)
        self.register_buffer("retention", torch.tensor([0.80, 0.95, 0.99]))

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        e = obs.previous_event.to(dtype=x.dtype)
        e = torch.sign(e) * torch.log1p(e.abs())
        return x, self.event_embed(e).tanh()

    def _update(self, x, flow, state):
        if state is None:
            state = x.new_zeros(x.size(0), 60)
        h = state[:, :48]
        traces = state[:, 48:].reshape(x.size(0), 3, 4)
        r = self.retention.to(dtype=x.dtype)[None, :, None]
        traces = r * traces + (1.0 - r) * flow[:, None, :]
        memory = traces.flatten(1)
        h = self.gru(torch.cat((x, memory), dim=-1), h)
        return torch.cat((h, memory), dim=-1)

    def step_context(self, obs, state):
        x, flow = self._inputs(obs)
        state = self._update(x, flow, state)
        return state, state

    def sequence_context(self, obs):
        x, flow = self._inputs(obs)
        state = None
        contexts = []
        for t in range(x.size(1)):
            state = self._update(x[:, t], flow[:, t], state)
            contexts.append(state)
        if not contexts:
            return x.new_empty(x.size(0), 0, 60)
        return torch.stack(contexts, dim=1)
