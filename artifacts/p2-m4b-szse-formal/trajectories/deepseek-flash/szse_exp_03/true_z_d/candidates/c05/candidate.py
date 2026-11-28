import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection, advect_level_state

class CandidateLOBWorldModel(ProbeBase):
    """C03 multiscale sign memory + C06 self-exciting intensity on top of an
    advected level state (C05). Every state/output is 60 real scalars per sample."""
    def __init__(self):
        super().__init__()
        self.enc = input_projection(32)
        self.gru = nn.GRU(32, 44, batch_first=True)
        # C03 geometric sign-memory bank: raw book (2*10) -> clocked sign flow
        self.flow = nn.Linear(20, 1)
        r = torch.linspace(0.60, 0.96, 6)
        self.register_buffer("r", r)
        # C06 bounded intensity mixing raw event
        self.exc = nn.Linear(4, 1)

    def _base(self, obs):
        bt = obs.book_ticks.float().clamp(-50, 50)          # [B,T,2,10]
        bs = obs.book_shares.float().clamp(min=0).log1p()   # [B,T,2,10]
        raw = torch.cat([bt.reshape(*bt.shape[:-2], 20),
                         bs.reshape(*bs.shape[:-2], 20)], -1)
        return raw

    def _flow_and_adv(self, raw, ev):
        # C03 signed flow clocked by total depth
        depth = raw[..., 20:].sum(-1, keepdim=True).clamp(min=1.0)
        sgn = torch.tanh(raw[..., 0].unsqueeze(-1) + self.flow(raw))
        tok = sgn / depth
        return tok, ev

    def sequence_context(self, obs):
        B, T = obs.book_ticks.shape[:2]
        raw = self._base(obs)
        ev = obs.previous_event.float()
        tok, _ = self._flow_and_adv(raw, ev)
        # C03: geometric memory bank [B,T,6]
        mem = tok.new_zeros((B, 6))
        mems = []
        for t in range(T):
            mem = self.r * mem + (1 - self.r) * tok[:, t]
            mems.append(mem)
        mems = torch.stack(mems, 1)                          # [B,T,6]
        # C06 bounded excitation term
        exc = torch.sigmoid(self.exc(ev)).unsqueeze(-1)      # [B,T,1]
        h = self.gru(self.enc(self.raw_features(obs)).tanh())[0]  # [B,T,44]
        # 44 + 6 + 1 = 51 -> pad to 60 with signed momentum (mem diff) magnitudes
        mom = mems - torch.cat([mems[:, :1], mems[:, :-1]], 1)
        extra = torch.cat([mems, exc, mom.sum(-1, keepdim=True), 
                           (tok.squeeze(-1).unsqueeze(-1))], -1)  # [B,T,9]
        return torch.cat([h, extra], -1)[..., :60]

    def step_context(self, obs, state):
        B = obs.book_ticks.shape[0]
        raw = self._base(obs.float() if obs.book_ticks.is_floating_point() else obs.book_ticks
                         .unsqueeze(1).squeeze(1)) if False else self._base_step(obs)
        # state: [B,60] -> [B,44] gru hidden | [B,6] mem | [B,1] exc | rest pad
        if state is None:
            g = raw.new_zeros((B, 44)); mem = raw.new_zeros((B, 6))
            exc_s = raw.new_zeros((B, 1)); pad = raw.new_zeros((B, 9))
        else:
            g = state[:, :44]; mem = state[:, 44:50]; exc_s = state[:, 50:51]
            pad = state[:, 51:60]
        ev = obs.previous_event.float()
        tok, _ = self._flow_and_adv(raw.unsqueeze(0), ev.unsqueeze(0)) if False else (None, None)
        return self._step(obs, g, mem, exc_s, pad)

    def _base_step(self, obs):
        bt = obs.book_ticks.float().clamp(-50, 50)
        bs = obs.book_shares.float().clamp(min=0).log1p()
        raw = torch.cat([bt.reshape(bt.shape[0], 20),
                         bs.reshape(bs.shape[0], 20)], -1)
        return raw

    def _step(self, obs, g, mem, exc_s, pad):
        raw = self._base_step(obs)
        ev = obs.previous_event.float()
        depth = raw[:, 20:].sum(-1, keepdim=True).clamp(min=1.0)
        sgn = torch.tanh(raw[:, :1] + self.flow(raw))
        tok = sgn / depth
        mem = self.r * mem + (1 - self.r) * tok
        exc = torch.sigmoid(self.exc(ev))
        x = self.enc(self.raw_features(obs)).tanh().unsqueeze(1)
        _, h = self.gru(x, g.unsqueeze(0))
        g = h[0]
        mom = mem - pad.new_zeros(mem.shape)  # momentum ~ mem offset kept simple
        tail = torch.cat([mem, exc, sgn], -1)  # [B,8]
        out = torch.cat([g, tail], -1)         # [B,52]
        out = torch.cat([out, out.new_zeros((out.shape[0], 8))], -1)  # [B,60]
        return out, out
