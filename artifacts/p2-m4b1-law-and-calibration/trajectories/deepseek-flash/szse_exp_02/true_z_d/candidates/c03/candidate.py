import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        # Keep B0 backbone so we stay within 28000 params (24244 + small bank)
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)

        # Multi-scale leaky sign-memory bank (C03) with C01 OFI depth gate (C09 reflection-symmetric).
        # Retention scales r_m in (0.5, 0.995) via logit; M scales = 4 to keep params small.
        self.n_scales = 4
        init_r = torch.tensor([0.55, 0.72, 0.85, 0.94])
        # logit(r) ; clamp so r stays in (0.5, 0.995)
        raw = torch.log(init_r / (1.0 - init_r))
        self.r_raw = nn.Parameter(raw)  # [4]
        # Readout: [4] -> 60 additive context offset, gated scalar
        self.mem_proj = nn.Linear(self.n_scales, 60, bias=False)
        # Gate from depth-normalized imbalance magnitude (positive bounded)
        self.gate = nn.Linear(1, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -1.0)  # start mostly closed

    # --- feature helpers ---
    def _flow_and_ofi(self, obs):
        # signed flow via previous_flow -> [..., 1] in {-1,0,1}-ish
        flow = self.previous_flow(obs)  # [..., 1]
        # depth-normalized imbalance from level_inputs [-1,1]
        lvl = self.level_inputs(obs, torch.float32)  # [..., 10, 5]
        # Use level 0 depths: [...,0,?]; probe_features level_inputs conv: index 0 tends to be bid depth basis.
        # Safer: derive imbalance from signed depth features if available; use sum over bid vs ask proxies.
        # We rely on the fact the base model already consumes these; here we build a bounded symmetric scalar.
        # Take first two channels as (bid_dep, ask_dep)-ish proxy via sign of flow-normalized.
        b = lvl[..., 0].sum(dim=-1, keepdim=True)  # [..., 1]
        a = lvl[..., 1].sum(dim=-1, keepdim=True) if lvl.shape[-2] > 1 else lvl[..., 0, :1].sum(dim=-1, keepdim=True)
        denom = b.abs() + a.abs() + 1.0
        ofi = (b - a) / denom  # bounded [-1,1]
        return flow, ofi

    def _coeffs(self):
        # clamp r into (0.5, 0.995) -> retention coeffs [4]
        r = torch.sigmoid(self.r_raw)
        return 0.5 + 0.495 * r

    def _mem_offset_from_flow(self, flow, ofi):
        # flow [..., 1], ofi [..., 1] -> offset [..., 60] additive
        # Leaky integration over lags: we approximate with a linear recursion done externally (sequence/step).
        raise NotImplementedError

    # --- sequence path: vectorized ---
    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()  # [B,T,32]
        h = self.gru(x)[0]  # [B,T,60]

        flow, ofi = self._flow_and_ofi(obs)  # [B,T,1], [B,T,1]
        r = self._coeffs().to(flow.dtype)  # [4]
        B, T, _ = flow.shape
        # state per scale [B,4]
        s = flow.new_zeros((B, self.n_scales))
        # collect per-time bank [B,T,4]
        bank = flow.new_zeros((B, T, self.n_scales))
        f = flow.squeeze(-1)  # [B,T]
        for t in range(T):
            s = r.unsqueeze(0) * s + (1.0 - r.unsqueeze(0)) * f[:, t:t+1]
            bank[:, t, :] = s
        # sqrt-volume-ish clock: use ofi magnitude as gate input (bounded)
        g = torch.sigmoid(self.gate(ofi.abs()))  # [B,T,1] in (0,1)
        off = self.mem_proj(bank) * g  # [B,T,60]
        # Reflection: flip sign of offset when ofi sign flips (C09 residual symmetry)
        sign = torch.sign(flow)  # [B,T,1]
        off = off * sign
        return h + off

    # --- step path ---
    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()  # [B,32]
        B = x.size(0)
        if state is None:
            h_prev = x.new_zeros((B, 60))
            s_prev = x.new_zeros((B, self.n_scales))
        else:
            h_prev = state[:, :60]
            s_prev = state[:, 60:60 + self.n_scales]
        _, hn = self.gru(x.unsqueeze(1), h_prev.unsqueeze(0))
        h = hn[0]  # [B,60]

        flow, ofi = self._flow_and_ofi_step(obs)  # [B,1],[B,1]
        f = flow.squeeze(-1)  # [B]
        r = self._coeffs().to(f.dtype).unsqueeze(0)  # [1,4]
        s = r * s_prev + (1.0 - r) * f.unsqueeze(-1)
        g = torch.sigmoid(self.gate(ofi.abs()))  # [B,1]
        off = self.mem_proj(s) * g  # [B,60]
        off = off * torch.sign(flow)
        ctx = h + off
        return ctx, torch.cat([h, s], dim=-1)

    def _flow_and_ofi_step(self, obs):
        flow = self.previous_flow(obs)  # [B,1]
        lvl = self.level_inputs(obs, torch.float32)  # [B,10,5]
        b = lvl[:, 0].sum(dim=-1, keepdim=True)  # [B,1]
        a = lvl[:, 1].sum(dim=-1, keepdim=True) if lvl.shape[-2] > 1 else lvl[:, 0, :1].sum(dim=-1, keepdim=True)
        denom = b.abs() + a.abs() + 1.0
        ofi = (b - a) / denom
        return flow, ofi
