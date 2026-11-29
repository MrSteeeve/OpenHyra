import math

import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.drive = nn.Linear(32, 4)
        self.gru = nn.GRU(44, 48, batch_first=True)

        # Three half-lives in units of one log-wait exposure.
        self.register_buffer(
            "decay",
            torch.tensor([math.log(2.0) / h for h in (1.0, 4.0, 16.0)]),
        )

    def _terms(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        drive = self.drive(x).sigmoid().unsqueeze(-1)
        # previous_event is (event, level, size, wait).
        wait = obs.previous_event[..., 3].to(dtype=x.dtype).clamp_min(0)
        exposure = 1.0 + wait.log1p().clamp_max(12.0)
        rate = self.decay.to(dtype=x.dtype)
        retention = (-exposure[..., None, None] * rate).exp()
        retention = retention.expand_as(drive * rate)
        increment = (1.0 - retention) * drive
        return x, retention.flatten(-2), increment.flatten(-2)

    @staticmethod
    def _scan(retention, increment):
        # Inclusive affine prefix scan; the initial trace is zero.
        a, b = retention, increment
        stride = 1
        while stride < b.size(1):
            tail_a = a[:, stride:]
            b = torch.cat(
                (b[:, :stride], b[:, stride:] + tail_a * b[:, :-stride]),
                dim=1,
            )
            a = torch.cat((a[:, :stride], tail_a * a[:, :-stride]), dim=1)
            stride *= 2
        return b

    def sequence_context(self, obs):
        x, retention, increment = self._terms(obs)
        trace = self._scan(retention, increment)
        hidden, _ = self.gru(torch.cat((x, trace), dim=-1))
        return torch.cat((hidden, trace), dim=-1)

    def step_context(self, obs, state):
        x, retention, increment = self._terms(obs)
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        hidden_prev, trace_prev = state.split((48, 12), dim=-1)
        trace = retention * trace_prev + increment
        gru_input = torch.cat((x, trace), dim=-1).unsqueeze(1)
        _, hidden = self.gru(gru_input, hidden_prev.unsqueeze(0))
        context = torch.cat((hidden[0], trace), dim=-1)
        return context, context
