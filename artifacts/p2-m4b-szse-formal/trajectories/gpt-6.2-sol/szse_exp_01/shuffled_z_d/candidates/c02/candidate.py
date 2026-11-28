import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(34, 56, batch_first=True)
        self.readout = nn.Linear(58, 60)

    def _advance(self, x, p, q, state):
        if state is None:
            h = x.new_zeros(x.size(0), 56)
            flow = torch.zeros_like(q)
        else:
            h, old_p, old_q = state
            better = torch.stack(
                (p[:, 0] > old_p[:, 0], p[:, 1] < old_p[:, 1]), dim=-1
            )
            worse = (p != old_p) & ~better
            added = torch.where(worse, 0.0, q)
            removed = torch.where(better, 0.0, old_q)
            flow = (added - removed) / (1.0 + q + old_q)
        inp = torch.cat((x, flow), dim=-1)
        _, hn = self.gru(inp.unsqueeze(1), h.unsqueeze(0))
        h = hn[0]
        context = self.readout(torch.cat((h, flow), dim=-1)).tanh()
        return context, (h, p, q)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        p = obs.book_ticks[..., 0]
        q = obs.book_shares[..., 0].to(x.dtype).clamp_min(0)
        return self._advance(x, p, q, state)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        p = obs.book_ticks[..., 0]
        q = obs.book_shares[..., 0].to(x.dtype).clamp_min(0)
        state = None
        contexts = []
        for t in range(x.size(1)):
            context, state = self._advance(x[:, t], p[:, t], q[:, t], state)
            contexts.append(context)
        if not contexts:
            return x.new_empty(x.size(0), 0, 60)
        return torch.stack(contexts, dim=1)
