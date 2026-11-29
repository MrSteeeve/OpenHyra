import torch
from torch import nn
from torch.nn import functional as F

from stochopia.neural.probe_features import (
    ProbeBase,
    input_projection,
    previous_flow,
    volume_clock,
)


class CandidateLOBWorldModel(ProbeBase):
    lag_count = 12
    hidden_size = 44
    intensity_size = 4

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(40, self.hidden_size, batch_first=True)
        self.flow_readout = nn.Linear(8, 16)
        self.impulse = nn.Linear(37, self.intensity_size)
        nn.init.constant_(self.impulse.bias, -2.0)

        lag = torch.arange(self.lag_count, -1, -1, dtype=torch.float32)
        retention = torch.tensor([0.55, 0.75, 0.90, 0.97])
        kernels = retention[:, None].pow(lag[None, :])
        self.register_buffer(
            "flow_kernels", kernels / kernels.sum(dim=-1, keepdim=True)
        )
        self.register_buffer(
            "retention", torch.tensor([0.55, 0.72, 0.85, 0.94])
        )
        self.register_buffer(
            "wait_decay", torch.tensor([0.60, 0.30, 0.15, 0.075])
        )

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        flow = previous_flow(obs).to(dtype=x.dtype).squeeze(-1)
        marks = obs.previous_event.to(dtype=x.dtype)

        # Use the elapsed wait attached to the already observed event.
        wait = marks[..., 3:4].clamp_min(0).log1p()
        signed_marks = marks[..., :3].sign() * marks[..., :3].abs().log1p()
        volume = volume_clock(obs).to(dtype=x.dtype).clamp(0, 8)
        own = obs.is_own.to(dtype=x.dtype).unsqueeze(-1)
        impulse_input = torch.cat(
            (x, signed_marks, volume, own), dim=-1
        )
        impulse = 0.10 * self.impulse(impulse_input).sigmoid()
        r = self.retention.to(dtype=x.dtype) * torch.exp(
            -self.wait_decay.to(dtype=x.dtype) * wait
        )

        # Track the excess above a fixed positive floor of 0.05.
        # The excess is bounded by 0.10 / (1 - 0.94).
        return x, flow, r, impulse

    def _summaries(self, windows):
        return F.linear(windows, self.flow_kernels.to(dtype=windows.dtype))

    @staticmethod
    def _scan(r, impulse):
        # Inclusive associative scan of affine maps z -> r*z + impulse.
        # Zero initial excess makes the composed intercept the trace.
        a, b = r, impulse
        offset = 1
        while offset < b.size(1):
            right_a = a[:, offset:]
            b = torch.cat(
                (b[:, :offset], b[:, offset:] + right_a * b[:, :-offset]),
                dim=1,
            )
            a = torch.cat(
                (a[:, :offset], right_a * a[:, :-offset]), dim=1
            )
            offset *= 2
        return b

    @staticmethod
    def _readout_inputs(summaries, excess):
        return torch.cat((summaries, torch.log1p(0.05 + excess)), dim=-1)

    def _context(self, hidden, features):
        return torch.cat((hidden, self.flow_readout(features).tanh()), dim=-1)

    def sequence_context(self, obs):
        x, flow, r, impulse = self._inputs(obs)
        if x.size(1) == 0:
            return x.new_empty((x.size(0), 0, 60))
        windows = F.pad(flow, (self.lag_count, 0)).unfold(
            -1, self.lag_count + 1, 1
        )
        features = self._readout_inputs(
            self._summaries(windows), self._scan(r, impulse)
        )
        hidden, _ = self.gru(torch.cat((x, features), dim=-1))
        return self._context(hidden, features)

    def step_context(self, obs, state):
        x, flow, r, impulse = self._inputs(obs)
        if state is None:
            hidden = x.new_zeros((x.size(0), self.hidden_size))
            history = x.new_zeros((x.size(0), self.lag_count))
            excess = x.new_zeros((x.size(0), self.intensity_size))
        else:
            hidden, history, excess = state

        window = torch.cat((history, flow.unsqueeze(-1)), dim=-1)
        next_excess = r * excess + impulse
        features = self._readout_inputs(self._summaries(window), next_excess)
        gru_input = torch.cat((x, features), dim=-1).unsqueeze(1)
        _, next_hidden = self.gru(gru_input, hidden.unsqueeze(0))
        next_hidden = next_hidden.squeeze(0)
        next_state = (
            next_hidden,
            window[:, 1:].contiguous(),
            next_excess,
        )
        return self._context(next_hidden, features), next_state
