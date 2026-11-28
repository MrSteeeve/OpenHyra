from torch import nn
import torch
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 32, batch_first=True)
        # multiscale retention filters over signed depth-normalized flow + OFI
        self.nfilt = 4
        rates = torch.tensor([0.55, 0.75, 0.90, 0.975])
        self.register_buffer("rates", rates)
        self.filt_proj = nn.Linear(4, self.nfilt, bias=True)
        nn.init.zeros_(self.filt_proj.bias)
        # queue-reactive gate from log-depth at best level
        self.gate = nn.Linear(3, 2)
        nn.init.constant_(self.gate.bias, -1.0)
        # fuse gru (32) + filters (4) + gate-out (2) -> 60 context
        self.fuse = nn.Linear(32 + self.nfilt + 2, 60)

    def _derive(self, bt, bs, ev):
        # bt, bs: [..., 2, 10]; ev: [..., 4]
        eps = 1e-3
        b = bs[..., 0, :]
        a = bs[..., 1, :]
        tot = b.sum(-1) + a.sum(-1) + eps
        imb = (b.sum(-1) - a.sum(-1)) / tot
        ofi = (ev[..., 2] - ev[..., 3]) / tot  # signed net queue change proxy
        flow = 0.5 * (imb + ofi)
        logb = torch.log1p(b[..., 0])
        loga = torch.log1p(a[..., 0])
        gfeat = torch.stack([logb, loga, tot.clamp_max(50.0)], -1)
        return flow, gfeat

    def _cell(self, x32, h32, fstate, bt, bs, ev):
        # one GRU step
        _, hn = self.gru(x32.unsqueeze(1), h32.unsqueeze(0))
        h32 = hn[0]
        flow, gfeat = self._derive(bt, bs, ev)
        r = self.rates
        fstate = r.view(1, -1) * fstate + (1.0 - r.view(1, -1)) * flow.unsqueeze(-1).expand(-1, self.nfilt)
        g = torch.sigmoid(self.gate(gfeat))  # [B,2]
        z = self.fuse(torch.cat([h32, fstate, g], -1))
        return z, h32, fstate

    def _encode(self, obs):
        feat = self.raw_features(obs)
        return self.encoder(feat).tanh()

    def sequence_context(self, obs):
        B, T = obs.previous_event.shape[0], obs.previous_event.shape[1]
        x = self._encode(obs)
        h32 = x.new_zeros((B, 32))
        fs = x.new_zeros((B, self.nfilt))
        outs = []
        bt, bs = obs.book_ticks, obs.book_shares
        ev, own = obs.previous_event, obs.is_own
        for t in range(T):
            btt = bt[:, t]
            bss = bs[:, t]
            btt = torch.where(own[:, t].unsqueeze(-1).unsqueeze(-1) > 0.5, btt * (bss > 0).to(btt.dtype), btt)
            z, h32, fs = self._cell(x[:, t], h32, fs, btt, bss, ev[:, t])
            outs.append(z)
        return torch.stack(outs, 1)

    def step_context(self, obs, state):
        x = self._encode(obs)
        if state is None:
            h32 = x.new_zeros((x.size(0), 32))
            fs = x.new_zeros((x.size(0), self.nfilt))
        else:
            h32, fs = state
        z, h32, fs = self._cell(x, h32, fs, obs.book_ticks, obs.book_shares, obs.previous_event)
        return z, (h32, fs)
