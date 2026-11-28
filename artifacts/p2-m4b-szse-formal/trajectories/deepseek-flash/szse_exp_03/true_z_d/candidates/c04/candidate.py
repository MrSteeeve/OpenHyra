import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection, level_inputs

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.levels = level_inputs(20, 8)  # per-level 8 features, 20 elems
        self.gru = nn.GRU(32, 32, batch_first=True)
        self.retain = nn.Parameter(torch.tensor([0.55, 0.80, 0.93, 0.98]))
        self.pred = nn.Linear(32, 1)
        self.sgn = nn.Linear(32, 1)
        self.head = nn.Linear(32 + 4 + 8 + 4, 60)

    def _step_feats(self, obs, B):
        lt, ls = obs.book_ticks, obs.book_shares  # [B,2,10]
        lv = torch.stack([level_inputs(20, 8)(lt[:, s], ls[:, s]) for s in range(2)], 1)
        lv = lv.reshape(B, -1)[:, :8]
        flow = (obs.previous_event[:, 3] > 0).float() - (obs.previous_event[:, 3] < 0).float()
        dt = obs.previous_event[:, 2].clamp_min(0)
        return lv, flow, dt

    def sequence_context(self, obs):
        B, T = obs.is_own.shape
        x = self.encoder(self.raw_features(obs)).tanh()
        h = self.gru(x)[0]  # [B,T,32]
        r = torch.sigmoid(self.retain)
        mem = x.new_zeros((B, 4))
        pred_hat = torch.zeros(B, device=x.device)
        outs = []
        for t in range(T):
            _, flow, dt = self._step_feats(
                type("o", (), {
                    "book_ticks": obs.book_ticks[:, t],
                    "book_shares": obs.book_shares[:, t],
                    "previous_event": obs.previous_event[:, t],
                }), B)
            innov = flow - torch.sigmoid(self.pred(h[:, t])).squeeze(-1)
            decay = torch.exp(-torch.sigmoid(self.sgn(h[:, t])).squeeze(-1) * dt)
            mem = mem * (r * decay.unsqueeze(-1)) + innov.unsqueeze(-1)
            pred_hat = pred_hat + innov
            outs.append(self.head(torch.cat([h[:, t], mem, self._step_feats(
                type("o", (), {
                    "book_ticks": obs.book_ticks[:, t],
                    "book_shares": obs.book_shares[:, t],
                    "previous_event": obs.previous_event[:, t],
                }), B)[0], torch.stack([flow, dt.clamp_max(5.0), obs.is_own[:, t].float(), pred_hat.new_zeros(B)], -1)], -1)))
        return torch.stack(outs, 1)

    def step_context(self, obs, state):
        B = obs.is_own.shape[0]
        x = self.encoder(self.raw_features(obs)).tanh()
        mem, p = (x.new_zeros((B, 4)), x.new_zeros(B)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), x.new_zeros(1, B, 32) if False else None) if False else (None, x) # no GRU in step; use x
        h = x
        lv, flow, dt = self._step_feats(obs, B)
        innov = flow - torch.sigmoid(self.pred(h)).squeeze(-1)
        decay = torch.exp(-torch.sigmoid(self.sgn(h)).squeeze(-1) * dt)
        r = torch.sigmoid(self.retain)
        mem = mem * (r * decay.unsqueeze(-1)) + innov.unsqueeze(-1)
        p = p + innov
        ctx = self.head(torch.cat([h, mem, lv, torch.stack([flow, dt.clamp_max(5.0), obs.is_own.float(), p], -1)], -1))
        return ctx, (mem, p)
