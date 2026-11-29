import torch
from torch import nn

from stochopia.neural.probe_features import (
    ProbeBase,
    input_projection,
    previous_flow,
)


class CandidateLOBWorldModel(ProbeBase):
    # 23,116 trainable parameters; 56 GRU + 4 trace scalars per sample.
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(36, 56, batch_first=True)
        self.register_buffer(
            "retention", torch.tensor([0.80, 0.90, 0.96, 0.985])
        )

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        flow = previous_flow(obs).to(x).tanh()
        return x, flow, self.retention.to(x)

    def sequence_context(self, obs):
        x, flow, r = self._inputs(obs)
        t = torch.arange(x.size(1), device=x.device)
        lag = t[:, None] - t[None, :]
        # weights[j, t, s] is the contribution of flow at s to trace j at t.
        # Clamp before exponentiation, then remove all future contributions.
        weights = r[:, None, None].pow(lag.clamp_min(0)[None, :, :])
        weights = weights.masked_fill(lag[None, :, :] < 0, 0)
        weights = weights * (1 - r)[:, None, None]
        traces = torch.einsum("jts,bs->btj", weights, flow.squeeze(-1))
        h, _ = self.gru(torch.cat((x, traces), dim=-1))
        return torch.cat((h, traces), dim=-1)

    def step_context(self, obs, state):
        x, flow, r = self._inputs(obs)
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        h_prev, traces_prev = state.split((56, 4), dim=-1)
        traces = r * traces_prev + (1 - r) * flow
        gru_input = torch.cat((x, traces), dim=-1).unsqueeze(1)
        _, h = self.gru(gru_input, h_prev.unsqueeze(0).contiguous())
        context = torch.cat((h[0], traces), dim=-1)
        return context, context
