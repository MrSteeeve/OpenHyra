import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 44, batch_first=True)
        # multiscale signed-flow memory: 8 slow routes + 8 keyed slots (state budget 44+16=60)
        self.mem_proj = nn.Linear(8, 8)      # decrypt previous signed memory
        self.key_proj = nn.Linear(16, 8)     # rank-1 key from signed book summary
        self.erase = nn.Parameter(torch.tensor(-2.0))
        self.mix = nn.Linear(44 + 16, 60)    # read-out back to 60 context dims

    def _signed(self, bt, bs):
        # bt,bs: [B,2,10]; signed net imbalance and touch depth -> 16 feats
        imb = (bs[:,0].sum(-1) - bs[:,1].sum(-1)) / (bs.sum((1,2)) + 1.0)
        touch = (bs[:,0,0] - bs[:,1,0]) / (bs[:,0,0] + bs[:,1,0] + 1.0)
        feats = torch.cat([bt.reshape(bt.size(0), -1)[:, :14],
                           imb.unsqueeze(-1), touch.unsqueeze(-1)], dim=-1)
        return feats  # [B,16]

    def _mem_math(self, feats, mem):
        u = self.mem_proj(mem).tanh()                    # [B,8] write candidate
        k = self.key_proj(feats)                         # [B,8]
        k = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
        beta = torch.sigmoid(self.erase).clamp(0.05, 0.95)  # floor on routes is implicit (floor=0.05)
        kk = k.unsqueeze(-1) * k.unsqueeze(1)            # [B,8,8]
        I = torch.eye(8, device=mem.device).unsqueeze(0)
        mem_new = torch.bmm(mem.unsqueeze(1), I - beta * kk).squeeze(1)
        mem_new = mem_new + torch.sigmoid(beta) * (u.unsqueeze(-1) * k.unsqueeze(1)).sum(1)
        return mem_new

    def _pack(self, h, mem):
        return torch.cat([h, mem], dim=-1)               # [B,60]

    def _one(self, bt, bs, event, mem, hidden):
        x = self.encoder(self.raw_features(_Hack(bt, bs, event))).tanh()
        _, h = self.gru(x.unsqueeze(1), hidden.unsqueeze(0))
        h = h[0]
        feats = self._signed(bt, bs)
        mem = self._mem_math(feats, mem)
        return self.mix(torch.cat([h, feats], dim=-1)), h, mem

    def sequence_context(self, obs):
        B, T = obs.book_ticks.shape[0], obs.book_ticks.shape[1]
        hidden = obs.book_ticks.new_zeros((B, 44))
        mem = obs.book_ticks.new_zeros((B, 8, 8))
        reg = torch.zeros(1, 8, 8, device=obs.book_ticks.device)
        outs = []
        for t in range(T):
            bt = obs.book_ticks[:, t]
            bs = obs.book_shares[:, t]
            ev = obs.previous_event[:, t]
            x = self.encoder(self.raw_features(_Hack(bt, bs, ev))).tanh()
            _, h = self.gru(x.unsqueeze(1), hidden.unsqueeze(0))
            hidden = h[0]
            feats = self._signed(bt, bs)
            u = self.mem_proj(hidden).tanh()
            k = self.key_proj(feats)
            k = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
            beta = torch.sigmoid(self.erase).clamp(0.05, 0.95)
            kk = k.unsqueeze(-1) * k.unsqueeze(1)
            I = torch.eye(8, device=mem.device).unsqueeze(0)
            mem = torch.bmm(mem, I - beta * kk) + torch.sigmoid(beta) * (u.unsqueeze(-1) * k.unsqueeze(1)).sum(1, keepdim=False).unsqueeze(1)
            outs.append(self.mix(torch.cat([hidden, feats], dim=-1)))
        return torch.stack(outs, dim=1)

    def step_context(self, obs, state):
        bt, bs, ev = obs.book_ticks, obs.book_shares, obs.previous_event
        if state is None:
            hidden = bt.new_zeros((bt.size(0), 44))
            mem = bt.new_zeros((bt.size(0), 8, 8))
        else:
            hidden = state[:, :44]
            mem = state[:, 44:].reshape(-1, 8, 8)
        x = self.encoder(self.raw_features(_Hack(bt, bs, ev))).tanh()
        _, h = self.gru(x.unsqueeze(1), hidden.unsqueeze(0))
        hidden = h[0]
        feats = self._signed(bt, bs)
        u = self.mem_proj(hidden).tanh()
        k = self.key_proj(feats)
        k = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
        beta = torch.sigmoid(self.erase).clamp(0.05, 0.95)
        kk = k.unsqueeze(-1) * k.unsqueeze(1)
        I = torch.eye(8, device=mem.device).unsqueeze(0)
        mem = torch.bmm(mem, I - beta * kk) + torch.sigmoid(beta) * (u.unsqueeze(-1) * k.unsqueeze(1)).sum(1, keepdim=False).unsqueeze(1)
        ctx = self.mix(torch.cat([hidden, feats], dim=-1))
        return ctx, torch.cat([hidden, mem.reshape(mem.size(0), -1)], dim=-1)

class _Hack:
    """Shim so step_context can reuse raw_features (expects StepObservation-shaped fields)."""
    def __init__(self, bt, bs, ev):
        self.book_ticks = bt
        self.book_shares = bs
        self.previous_event = ev
        self.is_own = bt.new_zeros(bt.size(0))
