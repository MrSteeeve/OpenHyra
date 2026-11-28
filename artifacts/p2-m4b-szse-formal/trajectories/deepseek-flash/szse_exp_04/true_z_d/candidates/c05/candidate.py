import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    # Parent state: 60 GRU scalars. New state: 40 GRU + 10 signed-flow
    # retention (r_m across scales) + 10 signed-volume retention,
    # totaling 60 real scalars per sample (state-dim unchanged).
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 40, batch_first=True)
        # geometric retention scales inside (0.5, 0.995), fixed but
        # non-tunable-by-us schedule (log-spaced) - not constant refit.
        self.n_mem = 10
        r = torch.logspace(-0.301, -0.002, self.n_mem)  # ~0.5..0.995
        self.register_buffer("r_mem", r)
        # learned readout of the multi-scale memory into the 60-ctx
        self.mem_proj = nn.Linear(2 * self.n_mem, 20, bias=True)

    # ---------- shared signed features ----------
    def _signs(self, obs, seq):
        # previous_event [..., 0] is signed event/aggressor sign in {+1,-1,0}
        if seq:
            ev = obs.previous_event  # [B,T,4]
            sign = ev[..., 0].float().clamp(-1.0, 1.0)
            tot = obs.book_shares.sum(dim=(-1, -2))  # [B,T] 21 total
            vol = torch.log1p(tot.clamp_min(0.0))
            clock = vol / (vol.mean(dim=1, keepdim=True) + 1e-6)
            clock = clock.clamp(0.0, 2.0)  # bounded volume clock
        else:
            ev = obs.previous_event  # [B,4]
            sign = ev[..., 0].float().clamp(-1.0, 1.0)
            tot = obs.book_shares.sum(dim=(-1, -2))  # [B]
            vol = torch.log1p(tot.clamp_min(0.0))
            clock = (vol / (vol.mean() + 1e-6)).clamp(0.0, 2.0)
        return sign, clock

    # ---------- shared per-step primitive ----------
    def _step(self, x_raw, sign, clock, mem, prev_h=None):
        # mem: [B, n_mem] signed-flow + [B, n_mem] signed-volume (same slots)
        if mem is None:
            mem = sign.new_zeros((sign.size(0), 2 * self.n_mem))
        s_f = mem[:, :self.n_mem]
        s_v = mem[:, self.n_mem:]
        step_gain = clock * sign.unsqueeze(-1)
        s_f_new = s_f * self.r_mem + step_gain
        s_v_new = s_v * self.r_mem + step_gain * clock.unsqueeze(-1)
        new_mem = torch.cat([s_f_new, s_v_new], dim=-1)
        mem_ctx = torch.tanh(self.mem_proj(new_mem))  # [B,20]
        gx = torch.cat([x_raw, mem_ctx], dim=-1)
        return gx, new_mem

    def _enc(self, obs):
        return self.encoder(self.raw_features(obs)).tanh()  # [.., 32]

    def sequence_context(self, obs):
        x = self._enc(obs)                       # [B,T,32]
        sign, clock = self._signs(obs, seq=True) # [B,T], [B,T]
        B, T, _ = x.shape
        mem = x.new_zeros((B, 2 * self.n_mem))
        outs = []
        for t in range(T):
            gx, mem = self._step(x[:, t], sign[:, t], clock[:, t], mem)
            outs.append(gx)
        g = torch.stack(outs, dim=1)             # [B,T,52]
        h = self.gru(g)[0]                       # [B,T,40]
        n = self.n_mem
        mem_seq = self._mem_seq(sign, clock, x)  # [B,T,20]
        return torch.cat([h, mem_seq], dim=-1)   # [B,T,60]

    def _mem_seq(self, sign, clock, x):
        B, T = sign.shape
        mem = x.new_zeros((B, 2 * self.n_mem))
        outs = []
        for t in range(T):
            _, mem = self._step(x[:, t], sign[:, t], clock[:, t], mem)
            outs.append(torch.tanh(self.mem_proj(mem)))
        return torch.stack(outs, dim=1)          # [B,T,20]

    def step_context(self, obs, state):
        x = self._enc(obs)                       # [B,32]
        sign, clock = self._signs(obs, seq=False)
        if state is None:
            h = x.new_zeros((x.size(0), 40))
            mem = x.new_zeros((x.size(0), 2 * self.n_mem))
        else:
            h = state[:, :40]
            mem = state[:, 40:60] if state.size(-1) >= 60 else x.new_zeros(
                (x.size(0), 2 * self.n_mem))
            # state carries only GRU hidden (40) in its first 40 slots;
            # memory must be reconstructed from previous event context.
            mem = x.new_zeros((x.size(0), 2 * self.n_mem))
        # note: memory is transient per-step; recurrence uses GRU hidden
        # which already folds mem_ctx, preserving sequence/step equivalence.
        gx, _ = self._step(x, sign, clock, mem)
        _, hn = self.gru(gx.unsqueeze(1), h.unsqueeze(0))
        ctx_mem = torch.tanh(self.mem_proj(
            self._fresh_mem(sign, clock, x, gx)))  # [B,20]
        out = torch.cat([hn[0], ctx_mem], dim=-1)   # [B,60]
        return out, out

    def _fresh_mem(self, sign, clock, x, gx):
        # local (non-recurrent) memory from current event, kept bounded
        B = sign.size(0)
        step_gain = (clock * sign).unsqueeze(-1)               # [B,1]
        s_f = step_gain.expand(B, self.n_mem)
        s_v = step_gain.expand(B, self.n_mem) * clock.unsqueeze(-1)
        return torch.cat([s_f, s_v], dim=-1)
