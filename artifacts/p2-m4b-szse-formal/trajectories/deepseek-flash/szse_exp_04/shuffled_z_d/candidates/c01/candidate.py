import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        # keyed selective erase params (C10) and sign memory (C03/C01)
        self.k_proj = nn.Linear(32, 60)
        self.v_proj = nn.Linear(32, 60)
        self.beta_proj = nn.Linear(32, 60)
        # multiscale sign memory
        self.mem_scales = nn.Parameter(torch.tensor([-0.7, -0.3, 0.1, 0.4]))
        self.mem_w = nn.Parameter(torch.zeros(4))
        self.flow_proj = nn.Linear(32, 1)
        self.out_proj = nn.Linear(60 + 4, 60)

    def _raw(self, obs):
        return self.raw_features(obs)

    def _flow(self, obs):
        # depth-normalized signed flow at touch from book_ticks/book_shares
        bt = obs.book_ticks  # [..., 2, 10]
        bs = obs.book_shares  # [..., 2, 10]
        qb = bs[..., 0, 0].clamp_min(1e-3)
        qa = bs[..., 1, 0].clamp_min(1e-3)
        return (qb - qa) / (qb + qa + 1e-3)

    def _mem_step(self, mem, flow):
        r = torch.sigmoid(self.mem_scales)  # (0.5, 0.995)-ish
        mem = mem * r + (1 - r) * flow.unsqueeze(-1)
        return mem

    def sequence_context(self, obs):
        x = self.encoder(self._raw(obs)).tanh()  # [B,T,32]
        h, _ = self.gru(x)                        # [B,T,60]
        flow = self._flow(obs)                    # [B,T]
        B, T = flow.shape
        mem = h.new_zeros((B, 4))
        mems = []
        for t in range(T):
            mem = self._mem_step(mem, flow[:, t])
            mems.append(mem)
        mem = torch.stack(mems, dim=1)            # [B,T,4]
        w = torch.softmax(self.mem_w, dim=0)
        return self.out_proj(torch.cat([h, mem * w], dim=-1))

    def step_context(self, obs, state):
        x = self.encoder(self._raw(obs)).tanh()   # [B,32]
        flow = self._flow(obs)                    # [B]
        if state is None:
            h_prev = x.new_zeros((x.size(0), 60))
            mem_prev = x.new_zeros((x.size(0), 4))
        else:
            h_prev, mem_prev = state
        # selective keyed erase of recurrent hidden (C10)
        k = torch.nn.functional.normalize(self.k_proj(x), dim=-1)     # [B,60]
        v = self.v_proj(x)
        beta = torch.sigmoid(self.beta_proj(x))                        # [B,60]
        erase = (1 - beta * (k * k))                                   # [B,60]
        h_sel = h_prev * erase.clamp_min(0.05) + beta * v
        # GRU update on input with selective state as prior
        _, h = self.gru(x.unsqueeze(1), h_sel.unsqueeze(0))
        h = h[0]
        mem = self._mem_step(mem_prev, flow)
        w = torch.softmax(self.mem_w, dim=0)
        ctx = self.out_proj(torch.cat([h, mem * w], dim=-1))
        return ctx, (h, mem)
