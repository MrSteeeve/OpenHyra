import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.event_embed = nn.Linear(4, 4, bias=False)
        self.innovation = nn.Linear(4, 32, bias=False)
        self.mix = nn.Parameter(torch.zeros(4))
        self.gru = nn.GRUCell(32, 52)

    def _update(self, x, event, state):
        if state is None:
            state = x.new_zeros(x.shape[0], 60)
        h, fast, slow = state.split((52, 4, 4), dim=-1)
        u = self.event_embed(event.to(dtype=x.dtype)).tanh()
        w = self.mix.sigmoid()
        predicted = w * fast + (1.0 - w) * slow
        h = self.gru(x + self.innovation(u - predicted), h)
        fast = fast + 0.15 * (u - fast)
        slow = slow + 0.02 * (u - slow)
        return torch.cat((h, fast, slow), dim=-1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        context = self._update(x, obs.previous_event, state)
        return context, context

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        state = None
        contexts = []
        for t in range(x.shape[1]):
            state = self._update(x[:, t], obs.previous_event[:, t], state)
            contexts.append(state)
        if not contexts:
            return x.new_empty(x.shape[0], 0, 60)
        return torch.stack(contexts, dim=1)
