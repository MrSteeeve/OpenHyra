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
        self.gru = nn.GRU(32, 54, batch_first=True)

        self.queue_local = nn.Linear(3, 12)
        self.queue_readout = nn.Linear(24, 32, bias=False)
        nn.init.normal_(self.queue_readout.weight, mean=0.0, std=0.01)

        self.register_buffer(
            "retentions", torch.tensor([0.55, 0.68, 0.79, 0.87, 0.94, 0.98])
        )

        # 541 additional trainable parameters; no additional recurrent state.
        self.replacement_value = nn.Linear(4, 8)
        self.replacement_score = nn.Linear(8, 1, bias=False)
        self.replacement_gap_cost = nn.Parameter(torch.tensor(0.0))
        self.replacement_readout = nn.Linear(16, 32, bias=False)
        nn.init.normal_(self.replacement_readout.weight, mean=0.0, std=0.01)

    def _replacement(self, obs, shares, touch, log_ratio):
        depth = shares[..., 1:]
        # Subtract in integer tick coordinates before converting the gap.
        ticks = obs.book_ticks
        gap_ticks = (ticks[..., 1:] - ticks[..., :1]).abs()
        occupied = depth > 0
        gap = torch.where(
            occupied, gap_ticks.to(dtype=shares.dtype), 0.0
        ).clamp_max(1024.0)
        log_gap = torch.log1p(gap)
        log_depth = torch.log1p(depth)
        features = torch.stack(
            (
                (0.15 * log_depth).tanh(),
                (0.5 * (log_depth - torch.log1p(touch).unsqueeze(-1))).tanh(),
                (0.5 * log_gap).tanh(),
                1.0 / (1.0 + gap),
            ),
            dim=-1,
        )
        value = self.replacement_value(features).tanh()
        score = self.replacement_score(value).squeeze(-1)
        score = score - F.softplus(self.replacement_gap_cost) * log_gap

        # A finite null slot lets the readout distinguish no nearby
        # replacement from a confident match. Empty slots contribute zero.
        score = score.masked_fill(~occupied, torch.finfo(score.dtype).min)
        logits = torch.cat((score, torch.zeros_like(score[..., :1])), dim=-1)
        weight = logits.softmax(dim=-1)[..., :-1]
        pooled = (weight.unsqueeze(-1) * value).sum(dim=-2)

        gate = (-log_ratio).sigmoid().unsqueeze(-1)
        return self.replacement_readout((gate * pooled).flatten(start_dim=-2))

    def _encode(self, obs):
        base = self.encoder(self.raw_features(obs))
        shares = obs.book_shares.to(dtype=base.dtype).clamp_min(0)
        touch = shares[..., 0]
        behind = shares[..., 1:].mean(dim=-1)
        total = shares.sum(dim=-1)

        log_ratio = torch.log1p(touch) - torch.log1p(behind)
        features = torch.stack(
            (
                (0.5 * log_ratio).tanh(),
                touch / (1.0 + total),
                (0.1 * torch.log1p(total)).tanh(),
            ),
            dim=-1,
        )
        local = self.queue_local(features).tanh()
        local = local * (-log_ratio).sigmoid().unsqueeze(-1)
        residual = self.queue_readout(local.flatten(start_dim=-2))
        replacement = self._replacement(obs, shares, touch, log_ratio)
        return (base + residual + replacement).tanh()

    def _trace_coefficients(self, obs, dtype):
        flow = previous_flow(obs).to(dtype=dtype)
        r = self.retentions.to(dtype=dtype)
        a = torch.where(flow != 0, r, torch.ones_like(r))
        b = (1.0 - a) * flow.sign()
        return a, b

    @staticmethod
    def _trace_scan(a, b):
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
