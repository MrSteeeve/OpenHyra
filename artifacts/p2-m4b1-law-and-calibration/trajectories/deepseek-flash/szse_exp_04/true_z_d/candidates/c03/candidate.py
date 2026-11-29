import torch
import torch.nn.functional as F
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        # multi-scale persistence bank: 4 retention channels over signed flow
        self.register_buffer("retention", torch.tensor([0.95, 0.85, 0.65, 0.4]))
        # signed flow projection from [.., 75] -> scalar proxy
        self.flow_sign = nn.Linear(75, 1, bias=False)
        # mix persistence features into the GRU input (32 + 4 = 36)
        self.gru = nn.GRU(36, 60, batch_first=True)
        # small gate so retention is learned per-window
        self.ret_gate = nn.Linear(32, 4)

    def _persistence_init(self):
        return self.encoder.weight.new_zeros((self.gru.input_size - 32,))

    def _signed_flow(self, feats):
        # feats [..., 75] -> [..., 1] bounded in [-1,1]
        return torch.tanh(self.flow_sign(feats))

    def sequence_context(self, obs):
        feats = self.raw_features(obs)          # [B, T, 75]
        x = self.encoder(feats).tanh()          # [B, T, 32]
        s = self._signed_flow(feats)[..., 0]    # [B, T]
        B, T = s.shape
        K = 4
        r = self.retention.to(s.dtype)          # [K]
        # vectorized geometric retention via power-weighted causal accumulation
        # p_k[t] = sum_{j<=t} r_k^(t-j) * s[j]  (bounded horizon, compute with python-free trick)
        # use scan via cumulative products: simple stable recursion in log then recombine
        # practical: use torch.cumsum on exponentially discounted input via chunked retained memory
        # equivalent: p_k[t] = r_k * p_k[t-1] + s[t]; implement with linear recurrence over T using
        # a lightweight loop with vectorized batch (T=256, K=4 -> 1024 small steps is fast)
        p = s.new_zeros((B, K))
        outs = s.new_zeros((B, T, K))
        for t in range(T):
            p = p * r.unsqueeze(0) + s[:, t].unsqueeze(-1)
            outs[:, t, :] = p
        gate = torch.sigmoid(self.ret_gate(x))  # [B, T, K]
        pers = torch.tanh(outs) * gate          # [B, T, K], bounded
        xin = torch.cat([x, pers], dim=-1)      # [B, T, 36]
        return self.gru(xin)[0]

    def step_context(self, obs, state):
        feats = self.raw_features(obs)          # [B, 75]
        x = self.encoder(feats).tanh()          # [B, 32]
        s = self._signed_flow(feats)[..., 0]    # [B]
        B = s.size(0)
        if state is None:
            prior = x.new_zeros((B, 60))
            p = x.new_zeros((B, 4))
        else:
            prior = state.narrow(-1, 0, 60)
            p = state.narrow(-1, 60, 4)
        r = self.retention.to(s.dtype)
        p = p * r.unsqueeze(0) + s.unsqueeze(-1)
        gate = torch.sigmoid(self.ret_gate(x))
        pers = torch.tanh(p) * gate
        xin = torch.cat([x, pers], dim=-1).unsqueeze(1)   # [B,1,36]
        _, h = self.gru(xin, prior.unsqueeze(0))
        new_state = torch.cat([h[0], p], dim=-1)          # [B, 64]
        return h[0], new_state
