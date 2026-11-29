import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        # 4-scalar multi-scale directional persistence state (C03)
        # retention rates r_m in (0.5, 0.995), 4 scales
        r_init = torch.tensor([0.55, 0.75, 0.90, 0.97])
        # logit parameterization so softplus keeps r in (0.5, 0.995)
        r_logit = torch.log((r_init - 0.5) / (0.995 - r_init))
        self.register_buffer("r_logit0", r_logit)
        self.r_logit = nn.Parameter(r_logit.clone())
        # learned softmax weights over scales
        self.scale_w = nn.Parameter(torch.zeros(4))
        # volume clock normalizer (log-mean learned scalar, bounded)
        self.vol_log_mu = nn.Parameter(torch.tensor(0.0))
        # small projection of the 4-d memory to influence GRU input, 32 -> 32
        self.mem_proj = nn.Linear(4, 32, bias=False)
        # scale down initial mem influence to avoid disturbing pretrained-like behavior
        with torch.no_grad():
            self.mem_proj.weight.mul_(0.05)

    # ---- helpers ----
    def _sign_flow(self, obs):
        # raw_features returns [..., 75]; previous_flow gives [..., 1] signed (buy/sell)
        pf = self.previous_flow(obs)  # [..., 1]
        sign = torch.sign(pf).squeeze(-1)  # [...]
        return sign

    def _vol_clock(self, obs):
        vc = self.volume_clock(obs).squeeze(-1)  # [...]
        # normalize and bound
        return torch.tanh(vc - self.vol_log_mu)

    def _retention(self):
        r = 0.5 + (0.995 - 0.5) * torch.sigmoid(self.r_logit)
        return r  # (4,)

    def _aggregate(self, mem):
        # mem: [..., 4]  weighted by softmax, mapped through tanh to bounded magnitude
        w = F.softmax(self.scale_w, dim=0)
        agg = (mem * w).sum(-1)  # [...]
        return torch.tanh(agg)

    # ---- sequence context ----
    def sequence_context(self, obs):
        feats = self.raw_features(obs)            # [B, T, 75]
        xb = self.encoder(feats).tanh()           # [B, T, 32]
        sign = self._sign_flow(obs)               # [B, T]
        vc = self._vol_clock(obs)                 # [B, T]
        r = self._retention()                     # (4,)
        B, T = sign.shape
        mem = sign.new_zeros((B, 4))
        mem_list = []
        for t in range(T):
            s = sign[:, t]
            v = vc[:, t]
            # volume-clocked retention: r_t = r * (1 + 0.1*v) clipped to (0.5, 0.995)
            r_t = torch.clamp(r.unsqueeze(0) * (1.0 + 0.1 * v.unsqueeze(-1)),
                              min=0.5, max=0.995)
            mem = mem * r_t + (1.0 - r_t) * s.unsqueeze(-1)
            mem_list.append(mem)
        mem_seq = torch.stack(mem_list, dim=1)    # [B, T, 4]
        agg = self._aggregate(mem_seq)            # [B, T]
        mem_in = self.mem_proj(mem_seq)           # [B, T, 32]
        xb = xb + mem_in * agg.unsqueeze(-1)
        return self.gru(xb)[0]

    # ---- step context ----
    def step_context(self, obs, state):
        feats = self.raw_features(obs)            # [B, 75]
        xb = self.encoder(feats).tanh()           # [B, 32]
        sign = self._sign_flow(obs)               # [B]
        vc = self._vol_clock(obs)                 # [B]
        r = self._retention()                     # (4,)
        B = sign.shape[0]
        if state is None:
            h_prev = xb.new_zeros((B, 60))
            mem_prev = sign.new_zeros((B, 4))
        else:
            # state carries (h_gru [B,60], mem [B,4]) concatenated is over budget,
            # so keep mem in first 4 slots of a separate 4-d tensor wrapped in tuple.
            h_prev, mem_prev = state
        r_t = torch.clamp(r.unsqueeze(0) * (1.0 + 0.1 * vc.unsqueeze(-1)),
                          min=0.5, max=0.995)
        mem = mem_prev * r_t + (1.0 - r_t) * sign.unsqueeze(-1)
        agg = self._aggregate(mem)                # [B]
        mem_in = self.mem_proj(mem)               # [B, 32]
        xb = xb + mem_in * agg.unsqueeze(-1)
        _, h = self.gru(xb.unsqueeze(1), h_prev.unsqueeze(0))
        h_new = h[0]
        return h_new, (h_new, mem)
