import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 38, batch_first=True)
        self.queue = nn.Linear(4, 2)
        self.fill = nn.Parameter(torch.zeros(1, 2, 1))
        self.read = nn.Linear(40, 22)

    def _run(self, x, ticks, shares, state):
        b = x.size(0)
        ticks = ticks.to(torch.int64)
        touch = ticks[:, :, 0]
        if state is None:
            h = x.new_zeros(b, 38)
            q = self.fill.tanh().expand(b, 2, 10)
            old = touch
        else:
            h, q, old = state
        direction = ticks.new_tensor([-1, 1]).view(1, 2, 1)
        levels = torch.arange(10, device=x.device, dtype=torch.int64)
        shift = (touch - old).clamp(-10, 10)
        src = levels + direction * shift.unsqueeze(-1)
        moved = q.gather(2, src.clamp(0, 9))
        moved = torch.where((src >= 0) & (src < 10), moved, self.fill.tanh())
        depth = shares.to(x.dtype).clamp(0, 1e9).log1p()
        relative = depth - depth.mean(dim=-1, keepdim=True)
        distance = (ticks - touch.unsqueeze(-1)).abs().clamp(max=100)
        side = direction.to(x.dtype).expand_as(depth)
        local = torch.stack((depth / 8, relative / 4,
                             distance.to(x.dtype) / 20, side), dim=-1)
        value, gate = self.queue(local).unbind(-1)
        q = torch.lerp(moved, value.tanh(), gate.sigmoid())
        _, hn = self.gru(x.unsqueeze(1), h.unsqueeze(0))
        h = hn[0]
        queue_context = self.read(torch.cat(
            (moved.flatten(1), q.flatten(1)), dim=-1)).tanh()
        return torch.cat((h, queue_context), dim=-1), (h, q, touch)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        return self._run(x, obs.book_ticks, obs.book_shares, state)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        state = None
        contexts = []
        for t in range(x.size(1)):
            context, state = self._run(
                x[:, t], obs.book_ticks[:, t], obs.book_shares[:, t], state)
            contexts.append(context)
        return torch.stack(contexts, dim=1) if contexts else x.new_empty(
            (x.size(0), 0, 60))
