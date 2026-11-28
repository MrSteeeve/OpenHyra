import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.event_drive = nn.Linear(4, 1)
        self.gru = nn.GRUCell(44, 54)
        self.register_buffer("retention", torch.tensor([0.70, 0.95, 0.99]))

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        q = obs.book_shares[..., :, 0].to(x.dtype).clamp_min(0)
        bid, ask = q.unbind(-1)
        imbalance = (bid - ask) / (bid + ask + 1)
        event = self.event_drive(obs.previous_event.to(x.dtype)).squeeze(-1).tanh()
        return x, torch.stack((imbalance, event), dim=-1)

    def _advance(self, x, drive, state):
        if state is None:
            state = x.new_zeros(x.size(0), 60)
        h = state[:, :54]
        prior = state[:, 54:].reshape(x.size(0), 3, 2)
        innovation = drive.unsqueeze(1) - prior
        rate = 1 - self.retention.to(x.dtype).view(1, 3, 1)
        trace = (prior + rate * innovation).flatten(1)
        h = self.gru(torch.cat((x, trace, innovation.flatten(1)), dim=-1), h)
        return torch.cat((h, trace), dim=-1)

    def step_context(self, obs, state):
        x, drive = self._inputs(obs)
        state = self._advance(x, drive, state)
        return state, state

    def sequence_context(self, obs):
        x, drive = self._inputs(obs)
        state = None
        contexts = []
        for t in range(x.size(1)):
            state = self._advance(x[:, t], drive[:, t], state)
            contexts.append(state)
        return torch.stack(contexts, dim=1) if contexts else x.new_empty(x.size(0), 0, 60)
