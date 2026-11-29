import torch
from torch import nn

from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.arrival_drive = nn.Linear(4, 6)
        self.gru = nn.GRU(38, 54, batch_first=True)
        self.register_buffer(
            "retention", torch.tensor([0.25, 0.50, 0.70, 0.85, 0.93, 0.97])
        )

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        event = obs.previous_event.to(dtype=x.dtype)
        # Compress large fields without assuming a particular column layout.
        event = event.sign() * event.abs().log1p()
        drive = self.arrival_drive(event).sigmoid()
        r = self.retention.to(dtype=drive.dtype)
        return x, (1.0 - r) * drive, r

    def sequence_context(self, obs):
        x, trace, r = self._inputs(obs)
        length = x.size(1)
        if length == 0:
            return x.new_empty((x.size(0), 0, 60))

        # Parallel causal scan: each round doubles the history span.
        stride = 1
        decay = r
        while stride < length:
            trace = torch.cat(
                (
                    trace[:, :stride],
                    trace[:, stride:] + decay * trace[:, :-stride],
                ),
                dim=1,
            )
            decay = decay.square()
            stride *= 2

        hidden, _ = self.gru(torch.cat((x, trace), dim=-1))
        return torch.cat((hidden, trace), dim=-1)

    def step_context(self, obs, state):
        x, increment, r = self._inputs(obs)
        if state is None:
            state = x.new_zeros((x.size(0), 60))

        hidden_prev = state[:, :54]
        trace = r * state[:, 54:] + increment
        gru_input = torch.cat((x, trace), dim=-1).unsqueeze(1)
        _, hidden = self.gru(gru_input, hidden_prev.unsqueeze(0).contiguous())
        context = torch.cat((hidden.squeeze(0), trace), dim=-1)
        return context, context
