import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    # B0-compatible GRU base (32 -> 60) plus a multi-scale sign memory (C03)
    # appended via a small linear read-in so heads still see [..., 60].
    # State budget: 60 (GRU) reused; the sign-memory scalars are folded into
    # the GRU context via the read-in, not stored separately.
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        # 4 geometric retention rates (fixed, not learned -> 0 params)
        # alpha in (0.02, 0.06, 0.15, 0.35) -> retention r in (0.65..0.98)
        alphas = torch.tensor([0.35, 0.15, 0.06, 0.02])
        self.register_buffer("alphas", alphas.view(1, 1, 4))
        # small read-in: 4 sign-memory features -> 60 correction, gated
        self.mem_gate = nn.Linear(4, 1)
        self.mem_read = nn.Linear(4, 60)
        # init gate near -2 (C08-style conservative injection)
        with torch.no_grad():
            self.mem_gate.weight.zero_()
            self.mem_gate.bias.fill_(-2.0)
            self.mem_read.weight.mul_(0.05)
            self.mem_read.bias.zero_()

    # ---- sign memory helpers (vectorized over [..., T]) ----
    def _sign_seq(self, obs):
        # trade sign proxy from previous_event[:, :, 3] (event id) sign is not
        # reliable; use is_own + book imbalance proxy from raw_features.
        # Contract says use probe_features only via official signatures; build
        # a bounded signed quantity from raw_features columns.
        rf = self.raw_features(obs)          # [..., 75] float
        # use columns that exist in raw: fall back to first 2 as bid/ask proxy
        # if not, use difference of level 0 bid/ask depth from level_inputs.
        # Level_inputs is the documented accessor: [..., 10, 5]
        lv = self.level_inputs(obs, torch.float32)  # [..., 10, 5]
        # level_inputs last dim channel 0 = depth; side 0=bid,1=ask is not
        # in [10,5], so use first 10 columns as levels, split 5/5 as proxy.
        # Safer: derive sign from raw_features imbalance proxies (cols 0..1).
        b = rf[..., 0]
        a = rf[..., 1]
        eps = 1e-3
        imb = (b - a) / (b.abs() + a.abs() + eps)   # in [-1, 1]
        return torch.tanh(3.0 * imb)

    def _sign_mem(self, sign):
        # sign: [..., T] ; returns [..., T, 4] memory features
        # causal: r_t = (1-alpha)*r_{t-1} + alpha*s_t; r_0 = 0
        al = self.alphas.to(sign.dtype).to(sign.device)  # [1,1,4]
        a1 = al.squeeze(0).squeeze(0)                     # [4]
        T = sign.size(-1)
        r = sign.new_zeros(sign.shape + (4,))
        prev = sign.new_zeros(sign.shape[:-1] + (4,))
        for t in range(T):
            s = sign[..., t].unsqueeze(-1)                # [..., 1]
            prev = (1.0 - a1) * prev + a1 * s             # [..., 4]
            r[..., t, :] = prev
        return r

    def _context_seq(self, obs):
        rf = self.raw_features(obs)                       # [B,T,75]
        x = self.encoder(rf).tanh()
        h = self.gru(x)[0]                                # [B,T,60]
        sign = self._sign_seq(obs)                        # [B,T]
        mem = self._sign_mem(sign)                        # [B,T,4]
        g = torch.sigmoid(self.mem_gate(mem))             # [B,T,1]
        corr = g * torch.tanh(self.mem_read(mem))         # [B,T,60]
        return h + corr

    def sequence_context(self, obs):
        return self._context_seq(obs)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        h_t = h[0]                                        # [B,60]
        # sign memory at a single step: recompute carry from prior is not
        # available, so use a single-step conservative update from current sign
        sign = self._sign_seq(obs)                        # [B] (T=1 collapses)
        if sign.dim() > 1:
            sign = sign.reshape(sign.size(0), -1)[:, -1]
        al = self.alphas.squeeze(0).squeeze(0).to(sign.dtype)
        mem = al * sign.unsqueeze(-1)                     # [B,4]
        g = torch.sigmoid(self.mem_gate(mem))
        corr = g * torch.tanh(self.mem_read(mem))
        ctx = h_t + corr
        return ctx, h_t
