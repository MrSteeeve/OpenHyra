import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.event_signal = nn.Linear(4, 1, bias=False)
        self.mix = nn.Parameter(torch.zeros(4))
        self.fast = nn.GRUCell(33, 56)
        self.register_buffer("retention", torch.tensor([0.65, 0.85, 0.95, 0.985]))

    def _transition(self, x, event, state):
        if state is None:
            state = x.new_zeros(x.size(0), 60)
        fast, trace = state.split((56, 4), dim=-1)
        forecast = (trace * self.mix.softmax(dim=0)).sum(-1, keepdim=True)
        fast = self.fast(torch.cat((x, event - forecast), dim=-1), fast)
        r = self.retention.to(dtype=trace.dtype)
        trace = r * trace + (1 - r) * event
        return torch.cat((fast, trace), dim=-1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        event = self.event_signal(obs.previous_event.to(dtype=x.dtype)).tanh()
        state = self._transition(x, event, state)
        return state, state

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        event = self.event_signal(obs.previous_event.to(dtype=x.dtype)).tanh()
        if x.size(1) == 0:
            return x.new_empty(x.size(0), 0, 60)
        state = None
        contexts = []
        for t in range(x.size(1)):
            state = self._transition(x[:, t], event[:, t], state)
            contexts.append(state)
        return torch.stack(contexts, dim=1)
