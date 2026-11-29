import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRUCell(32, 40)
        self.fill = nn.Parameter(torch.zeros(2, 10))
        self.readout = nn.Linear(72, 60)
        self.thin_bias = nn.Parameter(torch.zeros(2, 10))
        self.queue_readout = nn.Linear(40, 60, bias=False)

    def _queue_residual(self, ticks, shares, context):
        q = shares.to(context.dtype).clamp_min(0).log1p()
        thin = (self.thin_bias - q).sigmoid()
        ticks_i64 = ticks.to(torch.int64)
        offset = (ticks_i64 - ticks_i64[..., :1]).to(context.dtype)
        local = torch.cat(
            (thin.flatten(-2), (thin * (offset / 10).tanh()).flatten(-2)),
            dim=-1,
        )
        return context + self.queue_readout(local).tanh()

    def _update(self, x, ticks, shares, state):
        live = shares > 0
        ticks_i64 = ticks.to(torch.int64)
        missing = torch.iinfo(torch.int64).min
        prices = torch.where(live, ticks_i64, missing)
        fill = self.fill.tanh().unsqueeze(0)
        if state is None:
            local = fill.expand(x.size(0), -1, -1)
            global_prior = x.new_zeros(x.size(0), 20)
        else:
            hidden, old_prices = state
            match = (
                (prices.unsqueeze(-1) == old_prices.unsqueeze(-2))
                & live.unsqueeze(-1)
                & (old_prices != missing).unsqueeze(-2)
            )
            weight = match.to(x.dtype)
            count = weight.sum(-1)
            old_local = hidden[:, :20].reshape(-1, 2, 10)
            routed = (weight * old_local.unsqueeze(-2)).sum(-1)
            local = torch.where(count > 0, routed / count.clamp_min(1), fill)
            global_prior = hidden[:, 20:]
        prior = torch.cat((local.flatten(1), global_prior), dim=-1)
        hidden = self.gru(x, prior)
        base_ctx = self.readout(torch.cat((hidden, x), dim=-1)).tanh()
        return self._queue_residual(ticks, shares, base_ctx), (hidden, prices)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        return self._update(x, obs.book_ticks, obs.book_shares, state)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        state = None
        contexts = []
        for t in range(x.size(1)):
            context, state = self._update(
                x[:, t], obs.book_ticks[:, t], obs.book_shares[:, t], state
            )
            contexts.append(context)
        if not contexts:
            return x.new_empty(x.size(0), 0, 60)
        return torch.stack(contexts, dim=1)
