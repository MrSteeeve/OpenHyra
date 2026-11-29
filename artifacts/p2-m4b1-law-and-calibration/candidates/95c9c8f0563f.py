import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 54, batch_first=True)
        self.event_marks = nn.Linear(4, 6)
        self.register_buffer(
            "retention", torch.tensor([0.25, 0.50, 0.70, 0.85, 0.93, 0.97])
        )
        # B0's GRU shrinks by 2,664 parameters; event_marks adds 30.
        # Total: 21,610 trainable parameters. State: 54 + 6 scalars.

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        event = obs.previous_event.to(dtype=x.dtype)
        event = event.sign() * event.abs().log1p()
        marks = self.event_marks(event).sigmoid()
        retention = self.retention.to(dtype=marks.dtype)
        return x, (1.0 - retention) * marks, retention

    def sequence_context(self, obs):
        x, traces, retention = self._inputs(obs)
        hidden, _ = self.gru(x)

        # Inclusive affine prefix scan, initialized from zero.
        # At stride s, merge each prefix block with the preceding s-block.
        # Only log2(T) stages; no loop over individual events.
        stride = 1
        decay = retention
        length = traces.size(1)
        while stride < length:
            traces = torch.cat(
                (traces[:, :stride],
                 traces[:, stride:] + decay * traces[:, :-stride]),
                dim=1,
            )
            decay = decay.square()
            stride *= 2
        return torch.cat((hidden, traces), dim=-1)

    def step_context(self, obs, state):
        x, update, retention = self._inputs(obs)
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        _, hidden = self.gru(x.unsqueeze(1), state[:, :54].unsqueeze(0).contiguous())
        traces = retention * state[:, 54:] + update
        context = torch.cat((hidden[0], traces), dim=-1)
        return context, context
