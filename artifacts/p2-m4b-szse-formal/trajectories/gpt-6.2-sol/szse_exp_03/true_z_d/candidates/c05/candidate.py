import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRUCell(32, 40)
        self.readout = nn.Linear(40, 60)

    def _advance(self, x, ticks, state):
        ticks = ticks.to(torch.int64)
        if state is None:
            prior = x.new_zeros((x.size(0), 40))
        else:
            h, old_ticks = state
            # [B, side, current level, previous level]
            match = ticks.unsqueeze(-1) == old_ticks.unsqueeze(-2)
            weights = match.to(h.dtype)
            # Normalize duplicate matches and zero-fill entering prices.
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1)
            local = h[:, :20].reshape(-1, 2, 10, 1)
            aligned = (weights @ local).flatten(1)
            prior = torch.cat((aligned, h[:, 20:]), dim=-1)
        h = self.gru(x, prior)
        return self.readout(h).tanh(), (h, ticks)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        return self._advance(x, obs.book_ticks, state)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        state = None
        contexts = []
        for t in range(x.size(1)):
            context, state = self._advance(x[:, t], obs.book_ticks[:, t], state)
            contexts.append(context)
        if not contexts:
            return x.new_empty((x.size(0), 0, 60))
        return torch.stack(contexts, dim=1)
