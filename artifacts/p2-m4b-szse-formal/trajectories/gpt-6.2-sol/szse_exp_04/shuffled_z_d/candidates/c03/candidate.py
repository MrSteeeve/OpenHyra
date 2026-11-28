import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.event_embed = nn.Linear(4, 4)
        self.forecast = nn.Linear(12, 4, bias=False)
        nn.init.zeros_(self.forecast.weight)
        self.gate = nn.Linear(32, 12)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)
        self.route = nn.Linear(4, 12, bias=False)
        self.gru = nn.GRUCell(44, 48)
        self.register_buffer("retention", torch.tensor([0.80, 0.95, 0.99]))

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        e = obs.previous_event.to(dtype=x.dtype)
        flow = self.event_embed(e.sign() * torch.log1p(e.abs())).tanh()
        return x, flow

    def _update(self, x, flow, state):
        if state is None:
            state = x.new_zeros(x.size(0), 60)
        old = state[:, 48:]
        predicted = self.forecast(old).tanh()
        innovation = flow - predicted
        routed = self.gate(x).sigmoid() * self.route(innovation).tanh()
        h = self.gru(torch.cat((x, routed), dim=-1), state[:, :48])
        r = self.retention.to(dtype=x.dtype)[None, :, None]
        traces = r * old.reshape(x.size(0), 3, 4)
        traces = traces + (1.0 - r) * flow[:, None, :]
        return torch.cat((h, traces.flatten(1)), dim=-1)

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
