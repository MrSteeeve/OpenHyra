import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(34, 56, batch_first=True)

    def _depth(self, shares, x):
        return torch.log1p(shares[..., :3].to(x.dtype).clamp_min(0)).mean(-1) / 8

    def _update(self, x, depth, state):
        if state is None:
            h = x.new_zeros(x.size(0), 56)
            fast = slow = depth
        else:
            h, fast, slow = state
            fast = fast + 0.40 * (depth - fast)
            slow = slow + 0.035 * (depth - slow)
        gap = fast - slow
        inp = torch.cat((x, gap), dim=-1)
        _, h = self.gru(inp.unsqueeze(1), h.unsqueeze(0))
        h = h[0]
        return torch.cat((h, slow, gap), dim=-1), (h, fast, slow)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        return self._update(x, self._depth(obs.book_shares, x), state)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        depth = self._depth(obs.book_shares, x)
        state = None
        contexts = []
        for t in range(x.size(1)):
            context, state = self._update(x[:, t], depth[:, t], state)
            contexts.append(context)
        return torch.stack(contexts, dim=1) if contexts else x.new_empty(
            x.size(0), 0, 60
        )
