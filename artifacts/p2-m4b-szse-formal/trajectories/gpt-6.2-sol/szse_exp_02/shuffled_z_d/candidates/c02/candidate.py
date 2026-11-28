from dataclasses import replace

import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRUCell(52, 20)
        self.local = nn.Linear(52, 40)

    def _transition(self, x, ticks, shares, state):
        depth = shares.to(dtype=x.dtype).clamp_min(0).log1p()
        if state is None:
            hidden = x.new_zeros(x.shape[0], 20)
            change = torch.zeros_like(depth)
        else:
            hidden, old_ticks, old_depth = state
            match = (
                (ticks.unsqueeze(-1) == old_ticks.unsqueeze(-2))
                & (old_depth.unsqueeze(-2) > 0)
                & (depth.unsqueeze(-1) > 0)
            )
            count = match.sum(dim=-1)
            baseline = (match * old_depth.unsqueeze(-2)).sum(dim=-1)
            baseline = baseline / count.clamp_min(1)
            change = torch.where(
                count > 0, (depth - baseline).tanh(), torch.zeros_like(depth)
            )
        features = torch.cat((x, change.flatten(1)), dim=-1)
        hidden = self.gru(features, hidden)
        context = torch.cat((hidden, self.local(features).tanh()), dim=-1)
        return context, (hidden, ticks, depth)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        return self._transition(x, obs.book_ticks, obs.book_shares, state)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        state = None
        contexts = []
        for t in range(x.size(1)):
            context, state = self._transition(
                x[:, t], obs.book_ticks[:, t], obs.book_shares[:, t], state
            )
            contexts.append(context)
        return torch.stack(contexts, dim=1) if contexts else x.new_empty(
            (x.size(0), 0, 60)
        )
