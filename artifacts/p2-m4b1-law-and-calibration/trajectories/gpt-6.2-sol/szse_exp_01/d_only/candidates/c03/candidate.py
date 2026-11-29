import torch
from torch import nn

from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    """Short causal excitation traces alongside a 44-wide GRU."""

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.event_channels = nn.Linear(4, 4)
        self.gru = nn.GRU(44, 44, batch_first=True)
        self.context_projection = nn.Linear(56, 60)

        # Rows are decay scales; columns are lags 0 through 4.
        retention = torch.tensor([0.20, 0.55, 0.85], dtype=torch.float32)
        lag = torch.arange(5)
        weights = retention[:, None].pow(lag[None, :])
        self.register_buffer(
            "trace_weights", weights / weights.sum(dim=-1, keepdim=True)
        )

    def _encode(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        event = obs.previous_event.to(dtype=x.dtype)
        event = event.sign() * torch.log1p(event.abs())
        return x, self.event_channels(event).sigmoid()

    def _traces(self, window):
        # [..., 5, 4] -> [..., 3, 4] -> [..., 12].
        weights = self.trace_weights.to(dtype=window.dtype)
        return torch.matmul(weights, window).flatten(-2)

    def sequence_context(self, obs):
        x, event = self._encode(obs)
        batch, length, _ = event.shape
        if length == 0:
            return x.new_empty((batch, 0, 60))

        padded = torch.cat((event.new_zeros((batch, 4, 4)), event), dim=1)
        # unfold appends the window axis; reverse it to put lag zero first.
        window = padded.unfold(1, 5, 1).transpose(-1, -2).flip((-2,))
        traces = self._traces(window)
        hidden, _ = self.gru(torch.cat((x, traces), dim=-1))
        return self.context_projection(torch.cat((hidden, traces), dim=-1))

    def step_context(self, obs, state):
        x, event = self._encode(obs)
        batch = x.size(0)
        if state is None:
            prior = x.new_zeros((batch, 44))
            history = event.new_zeros((batch, 4, 4))
        else:
            prior = state[:, :44]
            history = state[:, 44:].reshape(batch, 4, 4)

        window = torch.cat((event.unsqueeze(1), history), dim=1)
        traces = self._traces(window)
        gru_input = torch.cat((x, traces), dim=-1).unsqueeze(1)
        _, hidden = self.gru(gru_input, prior.unsqueeze(0))
        hidden = hidden[0]
        context = self.context_projection(torch.cat((hidden, traces), dim=-1))
        next_state = torch.cat((hidden, window[:, :4].reshape(batch, 16)), dim=-1)
        return context, next_state
