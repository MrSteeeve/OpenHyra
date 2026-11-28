import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 32, batch_first=True)
        self.retain = nn.Parameter(torch.tensor([0.55, 0.75, 0.90, 0.97]))
        self.innov = nn.Linear(32, 4)
        self.k_gate = nn.Parameter(torch.full((4,), -2.0))
        self.merge = nn.Linear(32 + 8 + 2, 60)

    @staticmethod
    def _flow(obs):
        bt, bs = obs.book_ticks, obs.book_shares
        qb = bs[:, 0].sum(-1).clamp_min(1.0)
        qa = bs[:, 1].sum(-1).clamp_min(1.0)
        ev = obs.previous_event
        sign = torch.sign(ev[..., 0].sum(-1)).unsqueeze(-1)
        depth = (qb + qa).unsqueeze(-1)
        return sign * ev[..., :4].abs().sum(-1, keepdim=True) / (depth + 1.0)

    def _upd(self, f, bank, pred, raw):
        if bank is None:
            bank = f.new_zeros(f.shape[:-1] + (4,))
            pred = f.new_zeros(f.shape[:-1] + (4,))
        nu = f - pred
        k = torch.sigmoid(self.k_gate)
        r = torch.sigmoid(self.retain).clamp(0.5, 0.995)
        bank = r * bank + (1 - r) * f
        bank = bank + k * nu
        pred = self.innov(raw)
        return bank, pred

    def _ctx(self, raw, f, bank, h, pred):
        bank, pred = self._upd(f, bank, pred, raw)
        side = raw[..., :20].sum(-1, keepdim=True)
        tot = side.abs() + 1.0
        qb = raw[..., 0:10].sum(-1, keepdim=True)
        qa = raw[..., 10:20].sum(-1, keepdim=True)
        imb = (qb - qa) / (qb + qa + 1.0)
        return torch.cat([h, bank, f, imb.unsqueeze(-1), side / tot], -1), bank, pred

    def sequence_context(self, obs):
        raw = self.raw_features(obs)
        x = self.encoder(raw).tanh()
        h, _ = self.gru(x)
        f = self._flow(obs)
        outs, bank, pred = [], None, None
        B, T = x.shape[:2]
        for t in range(T):
            c, bank, pred = self._ctx(raw[:, t], f[:, t], bank, h[:, t], pred)
            outs.append(c)
        return self.merge(torch.stack(outs, 1))

    def step_context(self, obs, state):
        raw = self.raw_features(obs)
        x = self.encoder(raw).tanh()
        h, _, bank, pred = (raw.new_zeros((raw.size(0), 32)), None, None, None) if state is None else state
        _, hn = self.gru(x.unsqueeze(1), h.unsqueeze(1).unsqueeze(0))
        h = hn[0]
        f = self._flow(obs)
        c, bank, pred = self._ctx(raw, f, bank, h, pred)
        c = self.merge(c)
        return c, (h, None, bank, pred)
