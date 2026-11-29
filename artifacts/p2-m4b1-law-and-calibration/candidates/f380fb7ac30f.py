import torch
from torch import nn

from stochopia.neural.probe_features import (
    ProbeBase,
    input_projection,
    previous_flow,
)


class CandidateLOBWorldModel(ProbeBase):
    GRU_WIDTH = 48
    TRACE_WIDTH = 4
    RETENTION_MIN = 0.5001
    RETENTION_MAX = 0.9949

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(
            32 + self.TRACE_WIDTH, self.GRU_WIDTH, batch_first=True
        )
        self.trace_readout = nn.Linear(self.TRACE_WIDTH, 12)

        initial = torch.tensor([0.55, 0.72, 0.88, 0.97])
        unit = (initial - self.RETENTION_MIN) / (
            self.RETENTION_MAX - self.RETENTION_MIN
        )
        self.retention_logits = nn.Parameter(torch.logit(unit))

    def _retention(self, x):
        r = self.RETENTION_MIN + (
            self.RETENTION_MAX - self.RETENTION_MIN
        ) * self.retention_logits.sigmoid()
        return r.to(dtype=x.dtype)

    def _flow(self, obs, x):
        return previous_flow(obs).to(dtype=x.dtype).tanh()

    def _context(self, hidden, traces):
        return torch.cat((hidden, self.trace_readout(traces).tanh()), dim=-1)

    @staticmethod
    def _scan_traces(drive, retention):
        # Each pass joins adjacent blocks of length `stride`.
        # `decay` is retention ** stride. No inverse powers are needed.
        traces = drive
        stride = 1
        decay = retention
        while stride < drive.size(1):
            tail = traces[:, stride:] + decay * traces[:, :-stride]
            traces = torch.cat((traces[:, :stride], tail), dim=1)
            stride *= 2
            decay = decay.square()
        return traces

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        retention = self._retention(x)
        drive = (1.0 - retention) * self._flow(obs, x)
        traces = self._scan_traces(drive, retention)
        hidden, _ = self.gru(torch.cat((x, traces), dim=-1))
        return self._context(hidden, traces)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        retention = self._retention(x)
        drive = (1.0 - retention) * self._flow(obs, x)
        if state is None:
            hidden = x.new_zeros((x.size(0), self.GRU_WIDTH))
            traces = drive
        else:
            hidden, previous_traces = state
            traces = retention * previous_traces + drive

        gru_input = torch.cat((x, traces), dim=-1).unsqueeze(1)
        _, next_hidden = self.gru(gru_input, hidden.unsqueeze(0))
        hidden = next_hidden[0]
        # 52 recurrent scalars; four trainable scalars added to the parent.
        # ProbeBase supplies the unchanged four heads.
        return self._context(hidden, traces), (hidden, traces)
