import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 40, batch_first=True)
        self.mem_proj = nn.Linear(5, 20)
        # slow-mode retention rates, fast -> slow
        self.register_buffer("rates", torch.tensor([0.55, 0.80, 0.92, 0.97, 0.99]))
        # bounded volume clock nominal scale
        self.register_buffer("vscale", torch.tensor(1.0))

    def _mem_update(self, mem, obs):
        # mem: [B, M]; signed trade sign from previous_event col 0 (buy +1 / sell -1)
        pe = obs.previous_event
        sgn = torch.sign(pe[..., 0]).clamp(-1.0, 1.0)          # [B]
        # bounded volume clock from top 1 bid+ask depth
        vol = (obs.book_shares[:, 0, 0] + obs.book_shares[:, 1, 0]).clamp_min(0.0)
        clock = (vol / (vol + self.vscale)).clamp(0.0, 1.0)      # [B]
        r = self.rates.unsqueeze(0)                              # [1, M]
        keep = r ** clock.unsqueeze(1)                           # [B, M]
        new = keep * mem + (1.0 - keep) * sgn.unsqueeze(1)
        return new

    def _core(self, obs, mem, h_prev):
        # obs may be [B,...] single step or [B,T,...]
        pe = obs.previous_event
        single = pe.dim() == 2
        if single:
            mem = self._mem_update(mem, obs)
            # also advance a canonical final mem from the batch final obs
            x = self.encoder(self.raw_features(obs)).tanh()
            grp = h_prev.new_zeros((x.size(0), 40)) if h_prev is None else h_prev
            _, h = self.gru(x.unsqueeze(1), grp.unsqueeze(0))
            ctx = torch.cat([h[0], self.mem_proj(mem).tanh()], dim=-1)
            return ctx, mem, h[0]
        # sequence: unroll mem over T, run GRU on all steps at once
        B, T = pe.shape
        mems = []
        cur = mem
        for t in range(T):
            sub = obs.__class__(
                book_ticks=obs.book_ticks[:, t],
                book_shares=obs.book_shares[:, t],
                previous_event=obs.previous_event[:, t],
                is_own=obs.is_own[:, t],
            ) if hasattr(obs, "__class__") else None
            cur = self._mem_update_slice(cur, obs.previous_event[:, t], obs.book_shares[:, t])
            mems.append(cur)
        mem_seq = torch.stack(mems, dim=1)                        # [B, T, M]
        return mem_seq, cur

    def _mem_update_slice(self, mem, pe, shares):
        sgn = torch.sign(pe[..., 0]).clamp(-1.0, 1.0)
        vol = (shares[:, 0, 0] + shares[:, 1, 0]).clamp_min(0.0)
        clock = (vol / (vol + self.vscale)).clamp(0.0, 1.0)
        r = self.rates.unsqueeze(0)
        keep = r ** clock.unsqueeze(1)
        return keep * mem + (1.0 - keep) * sgn.unsqueeze(1)

    def sequence_context(self, obs):
        B, T = obs.previous_event.shape
        mem = obs.previous_event.new_zeros((B, 5), dtype=torch.float32)
        cur = mem
        mems = []
        for t in range(T):
            cur = self._mem_update_slice(cur, obs.previous_event[:, t], obs.book_shares[:, t])
            mems.append(cur)
        mem_seq = torch.stack(mems, dim=1)                        # [B, T, 5]
        x = self.encoder(self.raw_features(obs)).tanh()           # [B, T, 32]
        g = self.gru(x)[0]                                        # [B, T, 40]
        m = self.mem_proj(mem_seq).tanh()                         # [B, T, 20]
        return torch.cat([g, m], dim=-1)

    def step_context(self, obs, state):
        if state is None:
            mem = obs.previous_event.new_zeros((obs.previous_event.size(0), 5), dtype=torch.float32)
            h_prev = None
        else:
            mem, h_prev = state
        mem = self._mem_update_slice(mem, obs.previous_event, obs.book_shares)
        x = self.encoder(self.raw_features(obs)).tanh()
        grp = x.new_zeros((x.size(0), 40)) if h_prev is None else h_prev
        _, h = self.gru(x.unsqueeze(1), grp.unsqueeze(0))
        ctx = torch.cat([h[0], self.mem_proj(mem).tanh()], dim=-1)
        return ctx, (mem, h[0])
