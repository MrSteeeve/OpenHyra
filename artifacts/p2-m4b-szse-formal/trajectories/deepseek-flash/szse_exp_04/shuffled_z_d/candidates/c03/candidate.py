import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 40, batch_first=True)
        # permanent slow baseline (state 0:40) + transient channel (state 40:60)
        self.slow_gain = nn.Parameter(torch.zeros(20))
        self.rho_raw = nn.Parameter(torch.tensor(2.0))   # sigmoid -> ~0.88
        self.gamma_raw = nn.Parameter(torch.tensor(0.5)) # softplus -> ~1.0

    def _encode(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        return x

    def _rec(self, x, obs, prior):
        B, T = x.shape[0], x.shape[1] if x.dim() == 3 else 1
        xx = x.unsqueeze(1) if x.dim() == 2 else x
        feats = self.raw_features(obs)
        if feats.dim() == 2:
            feats = feats.unsqueeze(1)
        ev = obs.previous_event
        if ev.dim() == 2:
            ev = ev.unsqueeze(1)
        own = obs.is_own
        if own.dim() == 1:
            own = own.unsqueeze(1)
        bk = torch.stack([obs.book_shares[:, :, 0, 0], obs.book_shares[:, :, 1, 0]], -1) if obs.book_shares.dim() == 4 else obs.book_shares
        if bk.dim() == 3 and bk.size(-1) == 2:
            pass
        else:
            bk = obs.book_shares[:, :, :2].sum(-1) if obs.book_shares.dim() >= 3 else obs.book_shares
        if bk.dim() == 2:
            bk = bk.unsqueeze(1)
        depth = bk.sum(-1) + 1e-3
        signed = ev[:, :, 0]  # signed event coordinate available in previous_event
        u = (signed * torch.sigmoid(self.slow_gain[:20]) ).unsqueeze(-1)  # [B,T,20]
        gamma = torch.nn.functional.softplus(self.gamma_raw)
        rho = torch.sigmoid(self.rho_raw)
        if prior is None:
            p = x.new_zeros((B, 40))
            q = x.new_zeros((B, 20))
        else:
            prior = torch.as_tensor(prior) if not torch.is_tensor(prior) else prior
            p = prior[:, :40]
            q = prior[:, 40:60]
        ctx_list = []
        for t in range(T):
            z = xx[:, t]
            h = self.gru(z.unsqueeze(1), torch.cat([p, x.new_zeros((B, 20))], -1).unsqueeze(0))[0][:, 0]
            p = rho * p + 0.1 * h
            q = torch.exp(-gamma) * q + u[:, t]
            ctx_list.append(torch.cat([h, q], -1))
        ctx = torch.stack(ctx_list, 1)
        state = torch.cat([p, q], -1)
        return ctx, state

    def sequence_context(self, obs):
        x = self._encode(obs)
        ctx, _ = self._rec(x, obs, None)
        return ctx

    def step_context(self, obs, state):
        x = self._encode(obs)
        ctx, st = self._rec(x, obs, state)
        return ctx[:, 0], st
