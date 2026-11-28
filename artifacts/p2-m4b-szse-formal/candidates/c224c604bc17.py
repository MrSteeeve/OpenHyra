import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRUCell(33, 59)

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        touch = obs.book_shares[..., :, 0].to(dtype=x.dtype).clamp_min(0)
        bid, ask = touch.unbind(dim=-1)
        imbalance = ((bid - ask) / (bid + ask + 1)).unsqueeze(-1)
        return x, imbalance

    def _update(self, x, imbalance, state):
        if state is None:
            h = x.new_zeros((x.size(0), 59))
            baseline = imbalance
        else:
            h, baseline = state

        innovation = imbalance - baseline
        h = self.gru(torch.cat((x, innovation), dim=-1), h)
        baseline = baseline + innovation / 64
        context = torch.cat((h, innovation), dim=-1)
        return context, (h, baseline)

    def step_context(self, obs, state):
        x, imbalance = self._inputs(obs)
        return self._update(x, imbalance, state)

    def sequence_context(self, obs):
        x, imbalance = self._inputs(obs)
        state = None
        contexts = []
        for t in range(x.size(1)):
            context, state = self._update(x[:, t], imbalance[:, t], state)
            contexts.append(context)
        if not contexts:
            return x.new_empty((x.size(0), 0, 60))
        return torch.stack(contexts, dim=1)
