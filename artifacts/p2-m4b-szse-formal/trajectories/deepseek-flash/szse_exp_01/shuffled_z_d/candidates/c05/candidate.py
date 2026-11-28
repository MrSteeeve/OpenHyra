from torch import nn
import torch
from stochopia.neural.probe_features import ProbeBase, input_projection, previous_flow

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        # multiscale sign memory (C03): 8 geometric retention scales
        self.register_buffer("rates", torch.tensor([0.55,0.65,0.75,0.83,0.89,0.93,0.96,0.98]))
        self.mem_proj = nn.Linear(8, 16)
        self.gru = nn.GRU(32 + 16 + 4, 60, batch_first=True)
        # advection readout into level head via a small side/level feature
        # (kept compact; advects the level attention feature only)

    def _mem_step(self, mem, sign, weight):
        # mem: [B, 8]; sign: [B]; weight: [B] clock
        r = self.rates.view(1, -1)
        return mem * r + (sign * weight).unsqueeze(-1) * (1 - r)

    def raw_memory(self, obs):
        return previous_flow(obs)  # sign-like [B] from previous_event is_own/trade sign if available

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()  # [B,T,32]
        B, T, _ = x.shape
        tick = obs.book_ticks  # [B,T,2,10]
        # best-quote displacement per side as a cheap advection signal
        k = obs.previous_event[:, :, :4]
        sign = torch.tanh(k[:, :, 0]).float()
        # volume-clock weight bounded in (0,1)
        v = (tick[:, :, 0, 0] + tick[:, :, 1, 0]).clamp(min=1.0)
        weight = (1.0 / v).clamp(max=1.0)
        mem = x.new_zeros((B, 8))
        mems = []
        for t in range(T):
            mem = self._mem_step(mem, sign[:, t], weight[:, t])
            mems.append(mem)
        mem = torch.stack(mems, dim=1)  # [B,T,8]
        mh = self.mem_proj(mem)  # [B,T,16]
        feat = torch.cat([x, mh, k], dim=-1)  # [B,T,32+16+4=52]
        return self.gru(feat)[0]

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()  # [B,32]
        if state is None:
            prior = x.new_zeros((x.size(0), 60))
            mem = x.new_zeros((x.size(0), 8))
        else:
            prior, mem = state
        k = obs.previous_event  # [B,4]
        sign = torch.tanh(k[:, 0]).float()
        v = (obs.book_ticks[:, 0, 0] + obs.book_ticks[:, 1, 0]).clamp(min=1.0)
        weight = (1.0 / v).clamp(max=1.0)
        mem = self._mem_step(mem, sign, weight)
        mh = self.mem_proj(mem)
        feat = torch.cat([x, mh, k], dim=-1)  # [B,52]
        _, h = self.gru(feat.unsqueeze(1), prior.unsqueeze(0))
        h = h[0]
        return h, (h, mem)
