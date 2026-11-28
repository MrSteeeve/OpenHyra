import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.event_embed = nn.Linear(4, 4)
        self.gru = nn.GRUCell(44, 48)
        self.band_gate = nn.Linear(32, 8)
        self.register_buffer("retention", torch.tensor([0.80, 0.95, 0.99]))

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        e = obs.previous_event.to(dtype=x.dtype)
        e = torch.sign(e) * torch.log1p(e.abs())
        return x, self.event_embed(e).tanh()

    def _update(self, x, flow, state):
        b = x.size(0)
        if state is None:
            state = x.new_zeros(b, 60)
        h = state[:, :48]
        traces = state[:, 48:].reshape(b, 3, 4)
        r = self.retention.to(dtype=x.dtype)[None, :, None]
        traces = r * traces + (1.0 - r) * flow[:, None, :]

        bands = traces[:, :2, :] - traces[:, 1:, :]
        gates = 0.1 + 0.9 * self.band_gate(x).sigmoid().reshape(b, 2, 4)
        memory = torch.cat((gates * bands, traces[:, 2:]), dim=1).flatten(1)
        h = self.gru(torch.cat((x, memory), dim=-1), h)
        context = torch.cat((h, memory), dim=-1)
        next_state = torch.cat((h, traces.flatten(1)), dim=-1)
        return context, next_state

    def step_context(self, obs, state):
        x, flow = self._inputs(obs)
        return self._update(x, flow, state)

    def sequence_context(self, obs):
        x, flow = self._inputs(obs)
        state = None
        contexts = []
        for t in range(x.size(1)):
            context, state = self._update(x[:, t], flow[:, t], state)
            contexts.append(context)
        if not contexts:
            return x.new_empty(x.size(0), 0, 60)
        return torch.stack(contexts, dim=1)
