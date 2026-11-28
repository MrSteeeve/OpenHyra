import torch, torch.nn as nn, torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self, K=6, H=60):
        super().__init__()
        self.K, self.H = K, H
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, H, batch_first=True)
        # slow geometric retention scales over signed flow
        rs = torch.linspace(0.55, 0.985, K)
        self.register_buffer("rs", rs)
        self.mix = nn.Linear(H + K + 2, H)
        self.gate = nn.Linear(H, 1)
        # innovation filter on a 2-d flow summary
        self.phi = nn.Linear(2, 2)
        self.A = nn.Parameter(torch.tensor([[0.9, 0.0], [0.0, 0.9]]))
        self.Kf = nn.Linear(H, 2)
        with torch.no_grad():
            self.Kf.weight.mul_(0.1); self.Kf.bias.fill_(-2.0)

    def _flow_summary(self, bts, bsh, ev, own):
        # bts/bsh [*, 2, 10]; ev [*,4]
        sign = torch.sign(ev[..., 0]).clamp(-1, 1)  # signed event proxy
        vol = bsh.sum(dim=(-1, -2)).clamp_min(1e-3)
        vc = (1.0 + vol).log()
        s = sign * vc
        return torch.stack([s, sign], -1)  # [*,2]

    def _advance_m(self, m, s):
        # m [...,K], s [...]
        return m * self.rs + (1 - self.rs) * s.unsqueeze(-1)

    def sequence_context(self, obs):
        f = self.raw_features(obs)
        x = self.encoder(f).tanh()  # [B,T,32]
        h, _ = self.gru(x)  # [B,T,60]
        s = self._flow_summary(obs.book_ticks, obs.book_shares, obs.previous_event, obs.is_own)
        B, T, _ = s.shape
        m = s.new_zeros((B, self.K))
        outs = []
        for t in range(T):
            m = self._advance_m(m, s[:, t, 0])
            outs.append((m, s[:, t]))
        ms = torch.stack([o[0] for o in outs], 1)  # [B,T,K]
        ss = torch.stack([o[1] for o in outs], 1)  # [B,T,2]
        feat = torch.cat([h, ms, ss], -1)
        y = torch.tanh(self.mix(feat))
        ctx = torch.tanh(y + h)
        return ctx

    def step_context(self, obs, state):
        m_prev = None if state is None else state["m"]
        h_prev = None if state is None else state["h"]
        f = self.raw_features(obs)
        x = self.encoder(f).tanh()
        if h_prev is None:
            h_prev = x.new_zeros((x.size(0), self.H))
        _, hh = self.gru(x.unsqueeze(1), h_prev.unsqueeze(0))
        h = hh[0]
        s = self._flow_summary(obs.book_ticks, obs.book_shares, obs.previous_event, obs.is_own)
        if m_prev is None:
            m_prev = s.new_zeros((s.size(0), self.K))
        m = self._advance_m(m_prev, s[:, 0])
        feat = torch.cat([h, m, s], -1)
        y = torch.tanh(self.mix(feat))
        ctx = torch.tanh(y + h)
        return ctx, {"m": m, "h": h}

    def head_logits(self, ctx):
        return {"event": self._ev(ctx), "level": self._lv(ctx),
                "size": self._sz(ctx), "wait": self._wt(ctx)}
