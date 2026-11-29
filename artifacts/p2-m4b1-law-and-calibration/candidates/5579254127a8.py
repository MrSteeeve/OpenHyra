import torch
from torch import nn

from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    """56 GRU coordinates and four bounded activity traces."""

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.trace_controls = nn.Linear(32, 8)
        self.gru = nn.GRU(36, 56, batch_first=True)

        # Start with distinct event-clock retentions, then learn modulation.
        with torch.no_grad():
            self.trace_controls.weight[4:].zero_()
            self.trace_controls.bias[4:].copy_(
                self.trace_controls.bias.new_tensor([-2.0, -0.5, 0.8, 2.0])
            )

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        drive_logits, retain_logits = self.trace_controls(x).chunk(2, dim=-1)
        retention = 0.10 + 0.85 * retain_logits.sigmoid()
        injection = (1.0 - retention) * drive_logits.sigmoid()
        return x, retention, injection

    @staticmethod
    def _scan(retention, injection):
        # Inclusive prefix composition of affine maps s -> a*s + b.
        # With a zero initial state, each composed map's b is the trace.
        a, b = retention, injection
        stride = 1
        length = b.size(1)
        while stride < length:
            a_right = a[:, stride:]
            b_next = torch.cat(
                (b[:, :stride], b[:, stride:] + a_right * b[:, :-stride]),
                dim=1,
            )
            a = torch.cat(
                (a[:, :stride], a_right * a[:, :-stride]), dim=1
            )
            b = b_next
            stride *= 2
        return b

    def sequence_context(self, obs):
        x, retention, injection = self._inputs(obs)
        if x.size(1) == 0:
            return x.new_zeros((x.size(0), 0, 60))
        traces = self._scan(retention, injection)
        hidden, _ = self.gru(torch.cat((x, traces), dim=-1))
        return torch.cat((hidden, traces), dim=-1)

    def step_context(self, obs, state):
        x, retention, injection = self._inputs(obs)
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        hidden_prev, traces_prev = state.split((56, 4), dim=-1)
        traces = retention * traces_prev + injection
        gru_input = torch.cat((x, traces), dim=-1).unsqueeze(1)
        _, hidden = self.gru(gru_input, hidden_prev.unsqueeze(0).contiguous())
        context = torch.cat((hidden[0], traces), dim=-1)
        return context, context
