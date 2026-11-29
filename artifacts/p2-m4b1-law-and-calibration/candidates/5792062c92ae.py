import torch
from torch import nn
from torch.nn import functional as F

from stochopia.neural.probe_features import (
    ProbeBase,
    input_projection,
    previous_flow,
)


class CandidateLOBWorldModel(ProbeBase):
    lag_count = 16
    hidden_size = 36
    scan_block = 16

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.mark_projection = nn.Linear(75, 4)
        self.gru = nn.GRU(44, self.hidden_size, batch_first=True)
        self.flow_readout = nn.Linear(4, 24)

        lag = torch.arange(self.lag_count, -1, -1, dtype=torch.float32)
        retention = torch.tensor([0.55, 0.75, 0.90, 0.97])
        kernels = retention[:, None].pow(lag[None, :])
        self.register_buffer(
            "flow_kernels", kernels / kernels.sum(dim=-1, keepdim=True)
        )

        self.register_buffer("trace_retention", torch.tensor([0.70, 0.94]))
        self.register_buffer("wait_sensitivity", torch.tensor([0.75, 0.25]))

    def _inputs(self, obs):
        raw = self.raw_features(obs)
        x = self.encoder(raw).tanh()
        flow = previous_flow(obs).to(dtype=x.dtype).squeeze(-1)

        # Use the causal feature vector as the mark source. Its last-event
        # information is available before predicting the next event.
        mark = self.mark_projection(raw).sigmoid()
        retention = self.trace_retention.to(dtype=x.dtype)

        # Infer a bounded clock increment from the causal features rather
        # than assume a column layout or a unit for previous_event.
        clock = mark[..., :1]
        sensitivity = self.wait_sensitivity.to(dtype=x.dtype)
        decay = retention * torch.exp(-clock * sensitivity)
        drive = (1.0 - retention[..., None]) * mark.unsqueeze(-2)
        return x, flow, decay.unsqueeze(-1), drive

    def _summaries(self, windows):
        return F.linear(windows, self.flow_kernels.to(dtype=windows.dtype))

    def _context(self, hidden, summaries):
        return torch.cat((hidden, self.flow_readout(summaries).tanh()), dim=-1)

    def _scan(self, decay, drive):
        # Inclusive associative scan of affine maps z -> decay*z + drive.
        # Log-depth parallel scan, with no division by retention products.
        offset = 1
        length = drive.size(1)
        while offset < length:
            drive = torch.cat(
                (
                    drive[:, :offset],
                    drive[:, offset:] + decay[:, offset:] * drive[:, :-offset],
                ),
                dim=1,
            )
            decay = torch.cat(
                (decay[:, :offset], decay[:, offset:] * decay[:, :-offset]),
                dim=1,
            )
            offset *= 2
        return drive

    def sequence_context(self, obs):
        x, flow, decay, drive = self._inputs(obs)
        if x.size(1) == 0:
            return x.new_empty((x.size(0), 0, 60))

        windows = F.pad(flow, (self.lag_count, 0)).unfold(
            -1, self.lag_count + 1, 1
        )
        summaries = self._summaries(windows)
        traces = self._scan(decay, drive).flatten(-2)
        hidden, _ = self.gru(torch.cat((x, summaries, traces), dim=-1))
        return self._context(hidden, summaries)

    def step_context(self, obs, state):
        x, flow, decay, drive = self._inputs(obs)
        if state is None:
            batch = x.size(0)
            hidden = x.new_zeros((batch, self.hidden_size))
            history = x.new_zeros((batch, self.lag_count))
            traces = x.new_zeros((batch, 2, 4))
        else:
            hidden, history, traces = state

        window = torch.cat((history, flow.unsqueeze(-1)), dim=-1)
        summaries = self._summaries(window)
        next_traces = decay * traces + drive
        gru_input = torch.cat(
            (x, summaries, next_traces.flatten(-2)), dim=-1
        ).unsqueeze(1)
        _, next_hidden = self.gru(gru_input, hidden.unsqueeze(0))
        next_hidden = next_hidden.squeeze(0)
        next_history = window[:, 1:].contiguous()
        context = self._context(next_hidden, summaries)
        return context, (next_hidden, next_history, next_traces)
