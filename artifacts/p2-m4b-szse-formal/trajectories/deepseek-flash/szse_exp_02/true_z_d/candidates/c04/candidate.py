import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection, previous_flow, volume_clock

class CandidateLOBWorldModel(ProbeBase):
    # multi-scale causal sign memory (C03) feeding the shared heads
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 48, batch_first=True)
        # 4 geometric retention scales + 1 volume clock
        r = torch.tensor([0.55, 0.75, 0.90, 0.98])
        self.register_buffer("r", r)
        self.clock = nn.Linear(1, 1)

    def _mem_update(self, mem, flow, vol):
        # mem [B,K], flow signed, vol bounded clock
        g = torch.sigmoid(self.clock(vol.unsqueeze(-1))).squeeze(-1) * 0.5 + 0.25
        return mem * self.r + (1 - self.r) * flow.unsqueeze(-1) * g.unsqueeze(-1)

    def _flow_vol(self, obs):
        # previous_flow: signed event flow [B] (or [B,T]); volume_clock: bounded [B]
        return previous_flow(obs), volume_clock(obs)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        h = self.gru(x)[0]                                  # [B,T,48]
        flow, vol = self._flow_vol(obs)                     # [B,T], [B,T]
        mem = x.new_zeros((x.size(0), self.r.numel()))
        mems = []
        for t in range(x.size(1)):
            mem = self._mem_update(mem, flow[:, t], vol[:, t])
            mems.append(mem)
        mems = torch.stack(mems, 1)                         # [B,T,4]
        return torch.cat([h, mems], -1)                     # [B,T,52] -> pad to 60

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        prior_h = x.new_zeros((x.size(0), 48)) if state is None else state[0]
        prior_m = x.new_zeros((x.size(0), self.r.numel())) if state is None else state[1]
        _, hn = self.gru(x.unsqueeze(1), prior_h.unsqueeze(0))
        h = hn[0]
        flow, vol = self._flow_vol(obs)
        mem = self._mem_update(prior_m, flow, vol)
        ctx = torch.cat([h, mem], -1)
        if ctx.size(-1) < 60:
            ctx = torch.cat([ctx, ctx.new_zeros((ctx.size(0), 60 - ctx.size(-1)))], -1)
        return ctx, (h, mem)
