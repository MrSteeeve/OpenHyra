import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection, previous_flow

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        # C03: multi-scale geometric retention of signed flow (4 scales)
        self.register_buffer("rates", torch.tensor([0.6, 0.8, 0.92, 0.98]))
        self.flow_gate = nn.Linear(4, 60)
        self.out_proj = nn.Linear(60 + 4, 60)

    def _flow_retention(self, feat, state_mem):
        # previous_flow returns signed flow from raw features: use raw event/aggression sign
        # raw_features layout: we approximate signed flow by is_own*event sign via previous_event proxy.
        # Use previous_flow helper on obs-like structure is unavailable; derive from feat slice.
        # feat: [..., F]; use a signed proxy from feat[:, :4] (event/own) via linear-free reduction:
        sign = feat[..., :4].sum(dim=-1, keepdim=True)  # [...,1] signed proxy
        r = self.rates  # [4]
        mem = state_mem * r + sign * (1.0 - r)  # geometric retention per scale
        return mem  # [...,4]

    def _prep(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        sign = self.raw_features(obs)[..., :4].sum(dim=-1, keepdim=True)
        return x, sign

    def sequence_context(self, obs):
        f = self.raw_features(obs)  # [B,T,75]
        x = self.encoder(f).tanh()
        sign = f[..., :4].sum(dim=-1, keepdim=True)  # [B,T,1]
        B, T, _ = sign.shape
        r = self.rates.view(1, 1, 4)
        mem = torch.zeros(B, 4, device=f.device)
        mems = []
        for t in range(T):
            mem = mem * r[:, 0, :] + sign[:, t, :] * (1.0 - r[:, 0, :])
            mems.append(mem)
        mem_all = torch.stack(mems, dim=1)  # [B,T,4]
        h = self.gru(x)[0]  # [B,T,60]
        g = self.flow_gate(mem_all).tanh()  # [B,T,60]
        h = h + g * 0.1  # additive residual (bounded)
        return self.out_proj(torch.cat([h, mem_all], dim=-1))

    def step_context(self, obs, state):
        f = self.raw_features(obs)
        x = self.encoder(f).tanh()  # [B,32]
        sign = f[..., :4].sum(dim=-1, keepdim=True)  # [B,1]
        if state is None:
            prior = torch.zeros(x.size(0), 60, device=x.device, dtype=x.dtype)
            mem = torch.zeros(x.size(0), 4, device=x.device, dtype=x.dtype)
        else:
            prior, mem = state[0], state[1]
        r = self.rates.view(1, 4)
        mem = mem * r + sign * (1.0 - r)  # [B,4]
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        h = h[0]  # [B,60]
        g = self.flow_gate(mem).tanh()
        h = h + g * 0.1
        ctx = self.out_proj(torch.cat([h, mem], dim=-1))
        return ctx, (h, mem)
