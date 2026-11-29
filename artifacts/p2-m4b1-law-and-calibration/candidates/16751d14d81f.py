import torch
from torch import nn

from stochopia.neural.probe_features import (
    ProbeBase,
    input_projection,
    previous_flow,
)


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 54, batch_first=True)

        self.queue_local = nn.Linear(3, 12)
        self.queue_readout = nn.Linear(24, 32, bias=False)
        nn.init.normal_(self.queue_readout.weight, mean=0.0, std=0.01)

        # 480 additional parameters; 22,876 total using the supplied
        # parent count. Recurrent state remains 54 + 6 scalars per sample.
        self.level_local = nn.Linear(3, 6)
        self.level_weights = nn.Parameter(torch.empty(10, 6))
        self.level_readout = nn.Linear(12, 32, bias=False)
        nn.init.normal_(self.level_weights, mean=0.0, std=0.1)
        nn.init.normal_(self.level_readout.weight, mean=0.0, std=0.01)

        self.register_buffer(
            "retentions", torch.tensor([0.55, 0.68, 0.79, 0.87, 0.94, 0.98])
        )

    def _encode(self, obs):
        base = self.encoder(self.raw_features(obs))
        shares = obs.book_shares.to(dtype=base.dtype).clamp_min(0)
        touch = shares[..., 0]
        behind = shares[..., 1:].mean(dim=-1)
        total = shares.sum(dim=-1)

        log_ratio = torch.log1p(touch) - torch.log1p(behind)
        gate = (-log_ratio).sigmoid().unsqueeze(-1)
        features = torch.stack(
            (
                (0.5 * log_ratio).tanh(),
                touch / (1.0 + total),
                (0.1 * torch.log1p(total)).tanh(),
            ),
            dim=-1,
        )
        local = self.queue_local(features).tanh() * gate
        residual = self.queue_readout(local.flatten(start_dim=-2))

        # Subtract in tick coordinates before casting so small gaps are
        # preserved even when the absolute tick coordinates are large.
        ticks = obs.book_ticks
        gap = (ticks - ticks[..., :1]).abs().clamp_max(128).to(base.dtype)
        log_depth = torch.log1p(shares)
        level_features = torch.stack(
            (
                shares / (1.0 + total.unsqueeze(-1)),
                (0.5 * (log_depth - log_depth[..., :1])).tanh(),
                gap / (4.0 + gap),
            ),
            dim=-1,
        )
        # [..., 2, 10, 6] -> [..., 2, 6]; no reduction over the side axis.
        level_local = self.level_local(level_features).tanh()
        side_summary = (
            level_local * self.level_weights.tanh()
        ).sum(dim=-2)
        level_residual = self.level_readout(
            (side_summary * gate).flatten(start_dim=-2)
        )
        return (base + residual + level_residual).tanh()

    def _trace_coefficients(self, obs, dtype):
        flow = previous_flow(obs).to(dtype=dtype)
        r = self.retentions.to(dtype=dtype)
        a = torch.where(flow != 0, r, torch.ones_like(r))
        b = (1.0 - a) * flow.sign()
        return a, b

    @staticmethod
    def _trace_scan(a, b):
        # Inclusive prefix composition of affine maps, from zero state.
        offset = 1
        length = b.size(1)
        while offset < length:
            right_a = a[:, offset:]
            b_next = torch.cat(
                (b[:, :offset], b[:, offset:] + right_a * b[:, :-offset]),
                dim=1,
            )
            a = torch.cat((a[:, :offset], right_a * a[:, :-offset]), dim=1)
            b = b_next
            offset *= 2
        return b

    def sequence_context(self, obs):
        x = self._encode(obs)
        h, _ = self.gru(x)
        a, b = self._trace_coefficients(obs, x.dtype)
        traces = self._trace_scan(a, b)
        return torch.cat((h, traces), dim=-1)

    def step_context(self, obs, state):
        x = self._encode(obs)
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        prior_h, prior_traces = state.split((54, 6), dim=-1)
        _, h = self.gru(x.unsqueeze(1), prior_h.contiguous().unsqueeze(0))
        a, b = self._trace_coefficients(obs, x.dtype)
        traces = a * prior_traces + b
        context = torch.cat((h[0], traces), dim=-1)
        return context, context
