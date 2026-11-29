import torch
from torch import nn

from stochopia.neural.probe_features import (
    ProbeBase,
    input_projection,
    previous_flow,
)


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(36, 56, batch_first=True)
        self.register_buffer("retention", torch.tensor([0.70, 0.90, 0.97, 0.99]))
        # State and context: 56 GRU channels + 4 traces.
        # Trainable parameters: 24,244 - 16,920 + 15,792 = 23,116.

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        r = self.retention.to(dtype=x.dtype)
        flow = previous_flow(obs).to(dtype=x.dtype).tanh()
        return x, (1.0 - r) * flow, r

    def sequence_context(self, obs):
        x, traces, r = self._inputs(obs)
        # Inclusive affine scan with zero initial state. At stride s,
        # each entry summarizes up to s inputs ending at that entry.
        stride = 1
        power = r
        length = x.size(1)
        while stride < length:
            traces = torch.cat(
                (traces[:, :stride], traces[:, stride:] + power * traces[:, :-stride]),
                dim=1,
            )
            power = power.square()
            stride *= 2
        h, _ = self.gru(torch.cat((x, traces), dim=-1))
        return torch.cat((h, traces), dim=-1)

    def step_context(self, obs, state):
        x, innovation, r = self._inputs(obs)
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        h_prev, traces_prev = state.split((56, 4), dim=-1)
        traces = r * traces_prev + innovation
        gru_input = torch.cat((x, traces), dim=-1).unsqueeze(1)
        _, h = self.gru(gru_input, h_prev.unsqueeze(0).contiguous())
        context = torch.cat((h[0], traces), dim=-1)
        return context, context
