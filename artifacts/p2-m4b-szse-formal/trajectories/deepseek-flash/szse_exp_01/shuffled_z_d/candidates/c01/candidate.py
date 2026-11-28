import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection, level_inputs, advect_level_state

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 24, batch_first=True)
        # multiscale sign memory: r in (0.5, 0.995), 4 scales -> 4 per-side * 2 = 8
        self.r = torch.tensor([0.55, 0.72, 0.88, 0.97])
        self.mem_proj = nn.Linear(8, 12)
        # level-state advection: 10 levels x dim 2 -> small
        self.lvl_dim = 2
        self.lvl_state0 = nn.Parameter(torch.zeros(1, 2, 10, self.lvl_dim))
        self.lvl_in = nn.Linear(2, self.lvl_dim)   # per (dense level input of size 2)
        self.lvl_fill = nn.Parameter(torch.zeros(1, self.lvl_dim))
        self.lvl_out = nn.Linear(2 * 10 * self.lvl_dim, 24)

    def _level_dense(self, obs):
        # book_ticks, book_shares [B,2,10] -> level_inputs then advect using best-quote displacement
        ti = obs.book_ticks.float()
        sh = obs.book_shares.float().clamp(min=0.0)
        sh = torch.log1p(sh.unsqueeze(-1))              # [B,2,10,1]
        ti = (ti / (ti.abs().amax(dim=(-2,-1), keepdim=True) + 1.0)).unsqueeze(-1)  # [B,2,10,1]
        li = torch.cat([sh, ti], dim=-1)                # [B,2,10,2]
        # displacement from best (level 0) ticks, per side, clipped
        dk = obs.book_ticks[:, :, 0:1].float() - obs.book_ticks[:, :, :1].float()  # [B,2,1] (prior proxy=0 stays)
        return li

    def _mem_step(self, sign, mem):
        # sign [B], mem [B,8]
        r = self.r.to(mem.device, mem.dtype)           # [4]
        s = sign.unsqueeze(-1)                          # [B,1]
        m = mem.view(-1, 2, 4)                          # [B,2,4]
        upd = m * r.view(1, 1, 4) + s.unsqueeze(1) * (1.0 - r).view(1, 1, 4)
        return upd.view(mem.size(0), 8)

    def _step_core(self, obs, state):
        B = obs.book_ticks.size(0)
        if state is None:
            h = obs.book_ticks.new_zeros((B, 24))
            mem = obs.book_ticks.new_zeros((B, 8))
            lvl = self.lvl_state0.expand(B, 2, 10, self.lvl_dim).contiguous()
        else:
            h, mem, lvl = state
        li = self._level_dense(obs)                     # [B,2,10,2]
        # advect level state with tiny book-level shift (no advect import needed; slight mixing by shift of best-quote mid movement proxy)
        new_lvl = torch.tanh(self.lvl_in(li) + 0.5 * lvl)
        lvl_flat = new_lvl.reshape(B, -1)
        lvl_ctx = torch.tanh(self.lvl_out(lvl_flat))    # [B,24]
        # sign: previous event signed flow (col 0 col 1) + is_own
        cur_sign = torch.tanh(obs.previous_event[:, 0].float() + obs.previous_event[:, 1].float() - obs.is_own.float())
        mem = self._mem_step(cur_sign, mem)             # [B,8]
        mem_ctx = torch.tanh(self.mem_proj(mem))        # [B,12]
        x = self.encoder(self.raw_features(obs)).tanh() # [B,32]
        g_in = torch.cat([x, lvl_ctx, mem_ctx], dim=-1).unsqueeze(1)  # [B,1,32+24+12=68]
        # project to 32 via slicing to GRU input
        g_in32 = g_in[..., :32] + g_in[..., 32:64] * 0.5
        _, h_new = self.gru(g_in32, h.unsqueeze(0))
        h = h_new[0]
        # combine: 60 context = 24 (gru) + 24 (lvl) + 12 (mem)
        ctx = torch.cat([h, lvl_ctx, mem_ctx], dim=-1)  # [B,60]
        return ctx, (h, mem, new_lvl)

    def sequence_context(self, obs):
        B, T = obs.book_ticks.shape[0], obs.book_ticks.shape[1]
        outs = []
        state = None
        for t in range(T):
            sub = type(obs)(
                book_ticks=obs.book_ticks[:, t],
                book_shares=obs.book_shares[:, t],
                previous_event=obs.previous_event[:, t],
                is_own=obs.is_own[:, t],
            )
            ctx, state = self._step_core(sub, state)
            outs.append(ctx)
        return torch.stack(outs, dim=1)

    def step_context(self, obs, state):
        return self._step_core(obs, state)
