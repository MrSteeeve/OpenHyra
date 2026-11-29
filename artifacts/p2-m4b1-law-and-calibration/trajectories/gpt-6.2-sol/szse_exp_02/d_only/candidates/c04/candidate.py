import torch
from torch import nn
import torch.nn.functional as F

from stochopia.neural.probe_features import (
    ProbeBase,
    input_projection,
    previous_flow,
)


class CandidateLOBWorldModel(ProbeBase):
    HISTORY = 12
    MARK_HISTORY = 4
    MARK_CHANNELS = 2
    GRU_WIDTH = 40

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.mark_encoder = nn.Sequential(
            nn.Linear(4, 12),
            nn.Tanh(),
            nn.Linear(12, self.MARK_CHANNELS),
            nn.Sigmoid(),
        )
        self.gru = nn.GRU(38, self.GRU_WIDTH, batch_first=True)
        self.trace_readout = nn.Linear(6, 60 - self.GRU_WIDTH)

        retention = torch.tensor([0.55, 0.72, 0.88, 0.97])
        ages = torch.arange(self.HISTORY - 1, -1, -1)
        kernel = retention[:, None].pow(ages[None, :])
        self.register_buffer(
            "flow_kernel", kernel / kernel.sum(dim=-1, keepdim=True)
        )
        self.register_buffer(
            "mark_ages", torch.arange(self.MARK_HISTORY - 1, -1, -1)
        )
        self.mark_retention_logits = nn.Parameter(torch.tensor([-1.0, 1.0]))
        self.mix_logits = nn.Parameter(torch.eye(self.MARK_CHANNELS))
        self.mix_gain_logits = nn.Parameter(torch.zeros(self.MARK_CHANNELS))

    def _flow(self, obs, x):
        return previous_flow(obs).to(dtype=x.dtype).tanh().squeeze(-1)

    def _marks(self, obs, x):
        event = obs.previous_event.to(dtype=x.dtype)
        event = (event.sign() * event.abs().log1p()).clamp(-16.0, 16.0)
        return self.mark_encoder(event)

    def _traces(self, flow_history, mark_history):
        # The final two mark-history axes are [channel, oldest-to-newest age].
        flow = F.linear(
            flow_history, self.flow_kernel.to(dtype=flow_history.dtype)
        )
        retention = 0.2 + 0.75 * self.mark_retention_logits.sigmoid()
        weights = retention[:, None].pow(self.mark_ages[None, :])
        weights = weights / weights.sum(dim=-1, keepdim=True)
        intensity = (mark_history * weights.to(mark_history.dtype)).sum(dim=-1)
        mixer = self.mix_logits.softmax(dim=-1)
        mixer = mixer * (0.8 * self.mix_gain_logits.sigmoid())[:, None]
        excitation = F.linear(intensity, mixer.to(dtype=intensity.dtype))
        return torch.cat((flow, excitation), dim=-1)

    def _context(self, hidden, traces):
        return torch.cat((hidden, self.trace_readout(traces).tanh()), dim=-1)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        flow = self._flow(obs, x)
        marks = self._marks(obs, x)

        flow_history = F.pad(flow, (self.HISTORY - 1, 0)).unfold(
            -1, self.HISTORY, 1
        )
        mark_history = F.pad(marks, (0, 0, self.MARK_HISTORY - 1, 0)).unfold(
            1, self.MARK_HISTORY, 1
        )
        traces = self._traces(flow_history, mark_history)
        hidden, _ = self.gru(torch.cat((x, traces), dim=-1))
        return self._context(hidden, traces)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        flow = self._flow(obs, x)
        marks = self._marks(obs, x)
        if state is None:
            batch = x.size(0)
            hidden = x.new_zeros((batch, self.GRU_WIDTH))
            flow_history = x.new_zeros((batch, self.HISTORY))
            mark_history = x.new_zeros(
                (batch, self.MARK_CHANNELS, self.MARK_HISTORY)
            )
        else:
            hidden, flow_history, mark_history = state

        flow_history = torch.cat(
            (flow_history[:, 1:], flow.unsqueeze(-1)), dim=-1
        )
        mark_history = torch.cat(
            (mark_history[..., 1:], marks.unsqueeze(-1)), dim=-1
        )
        traces = self._traces(flow_history, mark_history)
        gru_input = torch.cat((x, traces), dim=-1).unsqueeze(1)
        _, next_hidden = self.gru(gru_input, hidden.unsqueeze(0))
        hidden = next_hidden[0]
        # 40 GRU + 12 flow + 2*4 mark scalars; all four heads inherited.
        return self._context(hidden, traces), (hidden, flow_history, mark_history)
