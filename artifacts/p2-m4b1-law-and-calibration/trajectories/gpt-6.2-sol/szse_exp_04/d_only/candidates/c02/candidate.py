import torch
from torch import nn
from torch.nn import functional as F

from stochopia.neural.probe_features import (
    ProbeBase,
    input_projection,
    previous_flow,
)


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(40, 52, batch_first=True)

        self.retention_logits = nn.Parameter(
            torch.tensor([0.0, 0.85, 1.65, 2.5])
        )
        self.cross_logits = nn.Parameter(2.0 * torch.eye(4))
        self.cross_gain_logits = nn.Parameter(torch.zeros(4))

        initial_retention = torch.tensor([0.55, 0.75, 0.90, 0.975])
        self.flow_retention_logits = nn.Parameter(
            torch.logit((initial_retention - 0.501) / 0.493)
        )

    def _features(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()

        event_type = obs.previous_event[..., 0]
        labels = torch.arange(4, device=event_type.device, dtype=torch.int64)
        impulse = (event_type.unsqueeze(-1) == labels).to(dtype=x.dtype)
        event_retention = (
            0.50 + 0.44 * self.retention_logits.sigmoid()
        ).to(dtype=x.dtype)
        flow_retention = (
            0.501 + 0.493 * self.flow_retention_logits.sigmoid()
        ).to(dtype=x.dtype)

        flow = previous_flow(obs).to(dtype=x.dtype).tanh()
        injection = torch.cat(
            (
                impulse * (1.0 - event_retention),
                flow * (1.0 - flow_retention),
            ),
            dim=-1,
        )
        retention = torch.cat((event_retention, flow_retention), dim=-1)
        return x, injection, retention

    def _trace_features(self, trace):
        event_trace, flow_trace = trace.split((4, 4), dim=-1)
        weights = F.softmax(self.cross_logits, dim=-1)
        gain = 0.5 * self.cross_gain_logits.sigmoid().unsqueeze(-1)
        excitation = F.linear(event_trace, (gain * weights).to(trace.dtype))
        return torch.cat((excitation, flow_trace), dim=-1)

    @staticmethod
    def _scan(injection, retention):
        # Inclusive causal scan for s[t] = retention * s[t-1] + injection[t].
        trace = injection
        stride = 1
        decay = retention
        while stride < injection.size(1):
            trace = torch.cat(
                (
                    trace[:, :stride],
                    trace[:, stride:] + decay * trace[:, :-stride],
                ),
                dim=1,
            )
            stride *= 2
            decay = decay.square()
        return trace

    def sequence_context(self, obs):
        x, injection, retention = self._features(obs)
        trace = self._scan(injection, retention)
        trace_features = self._trace_features(trace)
        hidden, _ = self.gru(torch.cat((x, trace_features), dim=-1))
        return torch.cat((hidden, trace_features), dim=-1)

    def step_context(self, obs, state):
        x, injection, retention = self._features(obs)
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        hidden_prev, trace_prev = state.split((52, 8), dim=-1)
        trace = retention * trace_prev + injection
        trace_features = self._trace_features(trace)
        gru_input = torch.cat((x, trace_features), dim=-1).unsqueeze(1)
        _, hidden_next = self.gru(gru_input, hidden_prev.unsqueeze(0))
        hidden = hidden_next.squeeze(0)
        context = torch.cat((hidden, trace_features), dim=-1)
        next_state = torch.cat((hidden, trace), dim=-1)
        return context, next_state
