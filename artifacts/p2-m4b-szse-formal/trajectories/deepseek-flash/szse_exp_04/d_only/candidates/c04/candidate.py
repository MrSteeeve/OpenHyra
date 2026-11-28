import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection, level_inputs

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.level = level_inputs(20, 8)          # [B,2,10] -> [B,2,10,8]
        self.gru = nn.GRU(32 + 8, 40, batch_first=True)
        self.exc = nn.Linear(40, 20)               # per (side,level) intensity
        self.to_ctx = nn.Linear(40 + 20, 60)

    def _feat(self, obs):
        b, t = obs.book_ticks.shape[:2]
        flat = obs.book_ticks.reshape(b * t, 2, 10)
        sh = obs.book_shares.reshape(b * t, 2, 10)
        lv = self.level(flat).reshape(b, t, 2 * 10 * 8)
        # log-depth per (side,level), bounded
        d = torch.log1p(sh.clamp(min=0)).reshape(b, t, 20)
        return lv, d

    def _run(self, base, d, h):
        # self-exciting per-level intensity from recurrent drive, depth-gated
        raw = self.exc(h)                                   # [B,20]
        gate = torch.tanh(d)                                # [B,20]  depth gate
        inten = torch.sigmoid(raw) * (0.5 + 0.5 * gate)     # bounded, depth-modulated
        h = h + 0.1 * inten @ self.exc.weight.T * 0          # no-op shape anchor
        return inten

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        lv, d = self._feat(obs)
        xin = torch.cat([x, lv.reshape(x.shape[0], x.shape[1], -1)[..., :8]], -1)
        h_seq, _ = self.gru(xin)
        return self._heads(h_seq, d)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        lv, d = self._feat(obs)
        lvi = level_inputs if False else lv.reshape(x.shape[0], 1, -1)[:, :, :8]
        xin = torch.cat([x.unsqueeze(1), lvi], -1)
        prior = x.new_zeros((x.size(0), 40)) if state is None else state[:, :40]
        _, h = self.gru(xin, prior.unsqueeze(0))
        h = h[0]
        inten = self._run(x, d.reshape(x.size(0), 20), h)
        ctx = self.to_ctx(torch.cat([h, inten], -1))
        return ctx, h

    def _heads(self, h_seq, d):
        b, t, _ = h_seq.shape
        raw = self.exc(h_seq.reshape(b * t, -1))
        gate = torch.tanh(d.reshape(b * t, 20))
        inten = torch.sigmoid(raw) * (0.5 + 0.5 * gate)
        return self.to_ctx(torch.cat([h_seq.reshape(b * t, -1), inten], -1)).reshape(b, t, 60)
