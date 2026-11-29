import torch
from torch import nn
from torch.nn import functional as F

from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(36, 56, batch_first=True)

        self.retention_logits = nn.Parameter(
            torch.tensor([0.0, 0.85, 1.65, 2.5])
        )
        self.cross_logits = nn.Parameter(2.0 * torch.eye(4))
        self.cross_gain_logits = nn.Parameter(torch.zeros(4))

        # 2,618 extra parameters: 25,758 total; state remains 56 + 4.
        self.queue_local = nn.Linear(3, 4)
        self.queue_projection = nn.Linear(2 * 10 * 4, 32, bias=False)
        self.thin_center = nn.Parameter(torch.tensor(2.0))
        self.thin_slope = nn.Parameter(torch.tensor(0.0))
        nn.init.normal_(self.queue_projection.weight, std=0.01)

    def _queue_residual(self, obs, dtype):
        shares = obs.book_shares.to(dtype=dtype).clamp_min(0)
        log_depth = torch.log1p(shares)

        # Subtract in integer ticks before converting to floating point.
        ticks = obs.book_ticks
        distance = (ticks - ticks[..., :1]).abs().to(dtype=dtype)
        log_distance = torch.log1p(distance)
        near_touch = (1.0 + distance).reciprocal()

        local_input = torch.stack(
            (log_depth / 8.0, log_distance / 4.0, near_touch), dim=-1
        )
        local = self.queue_local(local_input).tanh()
        slope = F.softplus(self.thin_slope).to(dtype=dtype)
        center = self.thin_center.to(dtype=dtype)
        thin = torch.sigmoid(slope * (center - log_depth))

        routed = local * (0.25 + near_touch * thin).unsqueeze(-1)
        # Flatten side, level, and local channels, preserving batch/time.
        return self.queue_projection(routed.flatten(start_dim=-3))

    def _features(self, obs):
        encoded = self.encoder(self.raw_features(obs))
        x = (encoded + self._queue_residual(obs, encoded.dtype)).tanh()

        event_type = obs.previous_event[..., 0]
        labels = torch.arange(4, device=event_type.device, dtype=torch.int64)
        impulse = (event_type.unsqueeze(-1) == labels).to(dtype=x.dtype)
        retention = (0.50 + 0.44 * self.retention_logits.sigmoid()).to(x.dtype)
        return x, impulse * (1.0 - retention), retention

    def _excitation(self, trace):
        weights = F.softmax(self.cross_logits, dim=-1)
        gain = 0.5 * self.cross_gain_logits.sigmoid().unsqueeze(-1)
        return F.linear(trace, (gain * weights).to(trace.dtype))

    @staticmethod
    def _scan(injection, retention):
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
        excitation = self._excitation(trace)
        hidden, _ = self.gru(torch.cat((x, excitation), dim=-1))
        return torch.cat((hidden, excitation), dim=-1)

    def step_context(self, obs, state):
        x, injection, retention = self._features(obs)
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        hidden_prev, trace_prev = state.split((56, 4), dim=-1)
        trace = retention * trace_prev + injection
        excitation = self._excitation(trace)
        gru_input = torch.cat((x, excitation), dim=-1).unsqueeze(1)
        _, hidden_next = self.gru(gru_input, hidden_prev.unsqueeze(0))
        hidden = hidden_next.squeeze(0)
        context = torch.cat((hidden, excitation), dim=-1)
        next_state = torch.cat((hidden, trace), dim=-1)
        return context, next_state
