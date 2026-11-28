from torch import nn
import torch
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 36, batch_first=True)
        # C06 self-exciting intensity, 3 event channels (add/cancel/trade)
        self.log_beta = nn.Parameter(torch.zeros(3))
        self.exc_a = nn.Parameter(torch.zeros(3))
        self.exc_b = nn.Parameter(torch.zeros(3))
        self.int_mu = nn.Parameter(torch.full((3,), -1.0))
        self.head = nn.Linear(36 + 6, 60)

    def _intensity(self, lam_prev, dt_prev, ev_prev):
        beta = torch.nn.functional.softplus(self.log_beta) + 1e-3
        decay = torch.exp(-beta * dt_prev.clamp(min=0.0, max=50.0))
        phi = torch.sigmoid(self.exc_b) * ev_prev
        lam = torch.nn.functional.softplus(self.int_mu).unsqueeze(0) \
              + torch.sigmoid(self.exc_a) * lam_prev * decay + phi
        return lam.clamp(0.0, 50.0)

    def _feat(self, lam):
        return torch.cat([lam, torch.log1p(lam)], dim=-1)

    def _advance(self, f, dt, ev, h, lam):
        lam = self._intensity(lam, dt, ev)
        h = self.gru(f.unsqueeze(1), h.unsqueeze(0))[1][0]
        ctx = torch.tanh(self.head(torch.cat([h, self._feat(lam)], dim=-1)))
        return ctx, h, lam

    def sequence_context(self, obs):
        raw = self.raw_features(obs)
        x = self.encoder(raw).tanh()
        B, T, _ = x.shape
        dt = torch.zeros(B, T, 3, device=x.device)
        ev = torch.zeros(B, T, 3, device=x.device)
        dt[:, 1:] = (obs.previous_event[:, 1:, :] ** 2).sum(-1, keepdim=True).unsqueeze(-1).expand(B, T - 1, 3).clamp(0, 50)
        ev[:, :] = x[:, :, :3].abs()
        h = x.new_zeros(B, 36)
        lam = x.new_zeros(B, 3)
        outs = []
        for t in range(T):
            ctx, h, lam = self._advance(x[:, t], dt[:, t], ev[:, t], h, lam)
            outs.append(ctx)
        return torch.stack(outs, dim=1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        if state is None:
            h = x.new_zeros(x.size(0), 36)
            lam = x.new_zeros(x.size(0), 3)
        else:
            h, lam = state
        dt = torch.zeros(x.size(0), 3, device=x.device)
        ev = x[:, :3].abs()
        ctx, h, lam = self._advance(x, dt, ev, h, lam)
        return ctx, (h, lam)
