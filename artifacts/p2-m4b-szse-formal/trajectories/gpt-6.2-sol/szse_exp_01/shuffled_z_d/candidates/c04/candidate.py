import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        self.baseline = nn.Linear(60, 4)
        self.route = nn.Linear(4, 32, bias=False)
        self.gate = nn.Parameter(torch.full((32,), -2.0))

    def _advance(self, x, event, state):
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        innovation = event.to(dtype=x.dtype).tanh() - self.baseline(state).tanh()
        routed = self.route(innovation).tanh() * self.gate.sigmoid()
        _, h = self.gru((x + routed).unsqueeze(1), state.unsqueeze(0))
        return h[0]

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        h = self._advance(x, obs.previous_event, state)
        return h, h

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
