import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        # innovation filter: EWMA expected signed flow, gated residual into context
        self.ewma_logit = nn.Parameter(torch.tensor(-1.0))     # smooth expected flow
        self.gate_bias = nn.Parameter(torch.tensor(-2.0))      # start nearly closed
        self.nu_proj = nn.Linear(60, 60, bias=False)           # gated innovation -> context
        nn.init.zeros_(self.nu_proj.weight)

    def _flow_stats(self, book_ticks, book_shares):
        # signed depth-normalized queue change at the touch, per side
        # book_*: [*, 2, 10]; side 0=bid,1=ask; level 0 = best
        bq = book_shares[..., 0, 0]
        aq = book_shares[..., 1, 0]
        bp = book_ticks[..., 0, 0]
        ap = book_ticks[..., 1, 0]
        denom = torch.log1p(bq.abs() + aq.abs()) + 1e-3
        # positive = buy-side pressure (bid queue grows, ask shrinks)
        prev_b = torch.zeros_like(bq)
        prev_a = torch.zeros_like(aq)
        prev_b[..., 1:] = bq[..., :-1]
        prev_a[..., 1:] = aq[..., :-1]
        dbq = bq - prev_b
        daq = aq - prev_a
        flow = (dbq - daq) / denom
        mid = 0.5 * (bp + ap)
        delta_mid = mid - torch.cat([mid[..., :1], mid[..., :-1]], dim=-1)
        return flow, delta_mid

    def _filter(self, flow, delta_mid):
        # causal EWMA of flow = expected continuation; innovation = flow - expected
        alpha = torch.sigmoid(self.ewma_logit)  # (0,1)
        T = flow.size(-1)
        phi = torch.zeros_like(flow)
        h = torch.zeros_like(flow[..., 0])
        for t in range(T):
            phi[..., t] = h * delta_mid[..., t].new_ones(())
            h = (1.0 - alpha) * h + alpha * flow[..., t]
        nu = flow - phi
        # normalise innovation to unit-ish scale for stability
        nu = nu / (nu.abs().mean(dim=-1, keepdim=True) + 1e-3)
        return nu

    def _inject(self, ctx, nu, delta_mid):
        # gate: sigmoid(gate_bias + |nu|) so strong innovations open the gate
        g = torch.sigmoid(self.gate_bias + nu.abs())
        # shape context contribution as odd in nu (C07 oddness), scaled by |delta mid|
        bump = self.nu_proj(nu) * delta_mid.unsqueeze(-1)
        return ctx + g * bump

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        ctx = self.gru(x)[0]
        flow, dmid = self._flow_stats(obs.book_ticks, obs.book_shares)
        nu = self._filter(flow, dmid)
        return self._inject(ctx, nu, dmid)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        ctx = h[0]
        flow, dmid = self._flow_stats(obs.book_ticks, obs.book_shares)
        # step: filter of length 1 -> innovation = flow - 0; carrier depends only on t-1 book, causal
        nu = flow
        nu = nu / (nu.abs().mean(dim=-1, keepdim=True) + 1e-3)
        dmid = dmid
        return self._inject(ctx, nu, dmid), ctx
