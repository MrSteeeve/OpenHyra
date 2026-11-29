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
        self.gru = nn.GRU(36, 56, batch_first=True)
        self.register_buffer(
            "log_retention",
            -torch.tensor([4.0, 16.0, 48.0, 96.0]).reciprocal(),
        )
        # Relative to B0: unchanged encoder and heads, and 1,176 fewer
        # GRU parameters. Total: 23,068 trainable parameters.

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        flow = previous_flow(obs).to(dtype=x.dtype).tanh()
        log_r = self.log_retention.to(dtype=x.dtype)
        r = log_r.exp()
        return x, flow, r

    def sequence_context(self, obs):
        x, flow, r = self._inputs(obs)
        t = x.size(1)
        if t == 0:
            return x.new_empty((x.size(0), 0, 60))

        # conv1d is cross-correlation: reverse the lags and pad only
        # on the left so each output uses flow through its own index.
        lags = torch.arange(t - 1, -1, -1, device=x.device)
        kernel = (1.0 - r[:, None]) * r[:, None].pow(lags[None, :])
        traces = F.conv1d(
            F.pad(flow.transpose(1, 2), (t - 1, 0)),
            kernel.unsqueeze(1),
        ).transpose(1, 2)
        h, _ = self.gru(torch.cat((x, traces), dim=-1))
        return torch.cat((h, traces), dim=-1)

    def step_context(self, obs, state):
        x, flow, r = self._inputs(obs)
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        prior_h, prior_traces = state.split((56, 4), dim=-1)
        traces = r * prior_traces + (1.0 - r) * flow
        gru_input = torch.cat((x, traces), dim=-1).unsqueeze(1)
        _, h = self.gru(gru_input, prior_h.unsqueeze(0).contiguous())
        context = torch.cat((h[0], traces), dim=-1)
        return context, context
