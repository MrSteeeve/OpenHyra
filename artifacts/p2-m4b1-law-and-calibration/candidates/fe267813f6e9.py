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
        self.queue_even = nn.Linear(12, 16, bias=False)
        self.queue_odd = nn.Linear(12, 16, bias=False)
        self.even_gate = nn.Linear(12, 16)
        self.odd_gate = nn.Linear(12, 16)

        for readout in (self.queue_even, self.queue_odd):
            nn.init.normal_(readout.weight, mean=0.0, std=0.01)
        for gate in (self.even_gate, self.odd_gate):
            nn.init.zeros_(gate.weight)
            nn.init.zeros_(gate.bias)

        # Net change from c02: +32 trainable parameters; state remains 60.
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
        bid, ask = local.unbind(dim=-2)

        symmetric = 0.5 * (bid + ask)
        antisymmetric = 0.5 * (bid - ask)
        even = self.queue_even(symmetric)
        odd = self.queue_odd(antisymmetric)
        even = even * (2.0 * self.even_gate(antisymmetric.abs()).sigmoid())
        odd = odd * (2.0 * self.odd_gate(symmetric).sigmoid())
        residual = torch.cat((even, odd), dim=-1)
        return (base + residual).tanh()

    def _trace_coefficients(self, obs, dtype):
        flow = previous_flow(obs).to(dtype=dtype)
        r = self.retentions.to(dtype=dtype)
        a = torch.where(flow != 0, r, torch.ones_like(r))
        b = (1.0 - a) * flow.sign()
        return a, b

    @staticmethod
    def _trace_scan(a, b):
        # Inclusive prefix composition of m -> a*m + b, starting from zero.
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
