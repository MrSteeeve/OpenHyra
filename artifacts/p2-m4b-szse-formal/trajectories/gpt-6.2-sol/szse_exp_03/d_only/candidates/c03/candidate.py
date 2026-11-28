import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.event_embedding = nn.Linear(4, 4)
        self.forecast = nn.Linear(60, 4)
        self.innovation_gate = nn.Parameter(torch.full((4,), -2.0))
        self.gru = nn.GRU(36, 60, batch_first=True)

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        event = obs.previous_event.to(dtype=x.dtype)
        event = event.sign() * event.abs().log1p()
        return x, self.event_embedding(event).tanh()

    def _advance(self, x, event, state):
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        prediction = self.forecast(state).tanh()
        innovation = self.innovation_gate.sigmoid() * (event - prediction)
        u = torch.cat((x, innovation), dim=-1)
        _, h = self.gru(u.unsqueeze(1), state.unsqueeze(0))
        return h[0]

    def step_context(self, obs, state):
        x, event = self._inputs(obs)
        h = self._advance(x, event, state)
        return h, h

    def sequence_context(self, obs):
        x, event = self._inputs(obs)
        state = None
        contexts = []
        for t in range(x.size(1)):
            state = self._advance(x[:, t], event[:, t], state)
            contexts.append(state)
        return torch.stack(contexts, dim=1) if contexts else x.new_empty(
            (x.size(0), 0, 60)
        )
