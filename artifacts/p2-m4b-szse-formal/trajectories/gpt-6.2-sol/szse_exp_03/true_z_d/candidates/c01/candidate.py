import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRUCell(32, 54)
        self.poles = nn.Parameter(torch.tensor([-1.0, 2.0]))
        self.readout = nn.Linear(56, 60)

    def _step(self, x, ticks, depth, state):
        if state is None:
            h = x.new_zeros((x.size(0), 54))
            traces = x.new_zeros((x.size(0), 2))
            prev_ticks, prev_depth = ticks, depth
        else:
            h, traces, prev_ticks, prev_depth = state

        # Positive on either side means that displayed liquidity improved.
        same = ticks == prev_ticks
        higher = (ticks > prev_ticks).to(x.dtype)
        lower = (ticks < prev_ticks).to(x.dtype)
        move = higher - lower
        improvement = torch.stack((move[:, 0], -move[:, 1]), dim=-1)
        change = torch.where(
            same, (depth - prev_depth).tanh(), improvement
        )
        pressure = (change[:, :1] - change[:, 1:2]) * 0.5

        retain = 0.05 + 0.945 * self.poles.sigmoid()
        traces = retain * traces + (1.0 - retain) * pressure
        h = self.gru(x, h)
        context = self.readout(torch.cat((h, traces), dim=-1))
        return context, (h, traces, ticks, depth)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        ticks = obs.book_ticks[..., 0].to(torch.int64)
        depth = obs.book_shares[..., 0].to(x.dtype).clamp_min(0).log1p()
        return self._step(x, ticks, depth, state)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        ticks = obs.book_ticks[..., 0].to(torch.int64)
        depth = obs.book_shares[..., 0].to(x.dtype).clamp_min(0).log1p()
        state = None
        outputs = []
        for t in range(x.size(1)):
            context, state = self._step(x[:, t], ticks[:, t], depth[:, t], state)
            outputs.append(context)
        if not outputs:
            return x.new_empty((x.size(0), 0, 60))
        return torch.stack(outputs, dim=1)
