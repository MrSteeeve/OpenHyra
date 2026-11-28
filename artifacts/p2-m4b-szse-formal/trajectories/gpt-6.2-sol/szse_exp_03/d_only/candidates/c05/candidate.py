import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        self.predict_event = nn.Linear(60, 4)
        self.route = nn.Linear(4, 32, bias=False)
        self.gate = nn.Linear(60, 4)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)

    def _advance(self, x, event, prior):
        if prior is None:
            prior = x.new_zeros((x.size(0), 60))
        observed = event.to(dtype=x.dtype).tanh()
        predicted = self.predict_event(prior).tanh()
        innovation = self.gate(prior).sigmoid() * (observed - predicted)
        drive = x + self.route(innovation)
        _, hidden = self.gru(drive.unsqueeze(1), prior.unsqueeze(0))
        return hidden[0]

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        hidden = self._advance(x, obs.previous_event, state)
        return hidden, hidden

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        prior = None
        contexts = []
        for t in range(x.size(1)):
            prior = self._advance(x[:, t], obs.previous_event[:, t], prior)
            contexts.append(prior)
        if not contexts:
            return x.new_empty((x.size(0), 0, 60))
        return torch.stack(contexts, dim=1)
