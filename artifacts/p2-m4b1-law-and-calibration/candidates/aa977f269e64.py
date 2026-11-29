import torch
from torch import nn
from torch.nn import functional as F

from stochopia.neural.probe_features import (
    ProbeBase,
    input_projection,
    previous_flow,
)


class CandidateLOBWorldModel(ProbeBase):
    # State: 41 GRU + 15 flow history + 2 touch prices + 2 touch depths.
    lag_count = 15
    hidden_size = 41

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.touch_projection = nn.Linear(2, 32, bias=False)
        self.gru = nn.GRU(36, self.hidden_size, batch_first=True)
        self.flow_readout = nn.Linear(4, 19)

        # Match the parent's 17-tap filter mass by folding the oldest tap
        # into the adjacent tap, freeing one history slot.
        lag = torch.arange(16, -1, -1, dtype=torch.float32)
        retention = torch.tensor([0.55, 0.75, 0.90, 0.97])
        kernels = retention[:, None].pow(lag[None, :])
        kernels = kernels / kernels.sum(dim=-1, keepdim=True)
        kernels = torch.cat(
            (kernels[:, :2].sum(dim=-1, keepdim=True), kernels[:, 2:]),
            dim=-1,
        )
        self.register_buffer("flow_kernels", kernels)

    @staticmethod
    def _touch_features(ticks, depth, prev_ticks, prev_depth):
        same = ticks == prev_ticks
        improves = torch.stack(
            (
                ticks[..., 0] > prev_ticks[..., 0],
                ticks[..., 1] < prev_ticks[..., 1],
            ),
            dim=-1,
        )
        change = torch.where(
            same,
            depth - prev_depth,
            torch.where(improves, depth, -prev_depth),
        )
        total = (depth + prev_depth).sum(dim=-1, keepdim=True)
        normalized = change / total.clamp_min(1.0)
        bid, ask = normalized.unbind(dim=-1)
        return torch.stack((bid - ask, bid + ask), dim=-1)

    def _inputs(self, obs):
        encoded = self.encoder(self.raw_features(obs))
        flow = previous_flow(obs).to(dtype=encoded.dtype).squeeze(-1)
        ticks = obs.book_ticks[..., :, 0].contiguous()
        depth = (
            obs.book_shares[..., :, 0]
            .to(dtype=encoded.dtype)
            .clamp_min(0)
            .contiguous()
        )
        return encoded, flow, ticks, depth

    def _summaries(self, windows):
        return F.linear(windows, self.flow_kernels.to(dtype=windows.dtype))

    def _context(self, hidden, summaries):
        return torch.cat((hidden, self.flow_readout(summaries).tanh()), dim=-1)

    def sequence_context(self, obs):
        encoded, flow, ticks, depth = self._inputs(obs)
        if encoded.size(1) == 0:
            return encoded.new_empty((encoded.size(0), 0, 60))

        # Pairing the first touch with itself gives a zero transition.
        prev_ticks = torch.cat((ticks[:, :1], ticks[:, :-1]), dim=1)
        prev_depth = torch.cat((depth[:, :1], depth[:, :-1]), dim=1)
        touch = self._touch_features(ticks, depth, prev_ticks, prev_depth)
        x = (encoded + self.touch_projection(touch)).tanh()

        windows = F.pad(flow, (self.lag_count, 0)).unfold(
            -1, self.lag_count + 1, 1
        )
        summaries = self._summaries(windows)
        hidden, _ = self.gru(torch.cat((x, summaries), dim=-1))
        return self._context(hidden, summaries)

    def step_context(self, obs, state):
        encoded, flow, ticks, depth = self._inputs(obs)
        if state is None:
            batch = encoded.size(0)
            hidden = encoded.new_zeros((batch, self.hidden_size))
            history = encoded.new_zeros((batch, self.lag_count))
            prev_ticks, prev_depth = ticks, depth
        else:
            hidden, history, prev_ticks, prev_depth = state

        touch = self._touch_features(ticks, depth, prev_ticks, prev_depth)
        x = (encoded + self.touch_projection(touch)).tanh()
        window = torch.cat((history, flow.unsqueeze(-1)), dim=-1)
        summaries = self._summaries(window)
        gru_input = torch.cat((x, summaries), dim=-1).unsqueeze(1)
        _, next_hidden = self.gru(gru_input, hidden.unsqueeze(0))
        next_hidden = next_hidden.squeeze(0)
        next_history = window[:, 1:].contiguous()
        return self._context(next_hidden, summaries), (
            next_hidden,
            next_history,
            ticks,
            depth,
        )
