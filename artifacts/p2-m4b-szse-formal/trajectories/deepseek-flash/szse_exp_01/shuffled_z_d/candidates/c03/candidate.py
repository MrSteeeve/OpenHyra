import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection, previous_flow, volume_clock

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(28)
        self.gru = nn.GRU(28, 44, batch_first=True)
        # multiscale flow memory (C03): 5 geometric retention modes, volume clocked
        rates = torch.tensor([0.90, 0.94, 0.97, 0.985, 0.993]).logit()
        self.retain = nn.Parameter(rates)
        self.mix = nn.Linear(44 + 5, 16)
        self.out = nn.Linear(16, 60)

    def _flow(self, obs):
        # signed trade direction from previous_event[...,3] (signed size) or last col
        s = obs.previous_event[..., 3].sign()
        v = obs.previous_event[..., 2].abs() + 1.0
        clock = volume_clock(v)  # [B,T]
        return s, clock

    def _mem_update(self, mem, s_t, c_t):
        r = torch.sigmoid(self.retain)  # per-mode retention in (0.5,0.995)
        mem = mem * r + (1.0 - r) * (s_t.unsqueeze(-1) * c_t.unsqueeze(-1))
        return mem

    def sequence_context(self, obs):
        f = self.raw_features(obs)
        x = self.encoder(f).tanh()
        h = self.gru(x)[0]  # [B,T,44]
        s, c = self._flow(obs)
        B, T = s.shape
        mem = x.new_zeros((B, 5))
        mems = []
        for t in range(T):
            mem = self._mem_update(mem, s[:, t], c[:, t])
            mems.append(mem)
        M = torch.stack(mems, dim=1)  # [B,T,5]
        z = torch.cat([h, M], dim=-1)
        return self.out(torch.tanh(self.mix(z)))

    def step_context(self, obs, state):
        f = self.raw_features(obs)
        x = self.encoder(f).tanh()
        if state is None:
            h0 = x.new_zeros((x.size(0), 44))
            mem = x.new_zeros((x.size(0), 5))
        else:
            h0, mem = state
        _, hn = self.gru(x.unsqueeze(1), h0.unsqueeze(0))
        h = hn[0]
        s, c = self._flow(obs.unsqueeze(1) if obs.previous_event.dim() == 1 else obs)
        s_t = obs.previous_event[:, 3].sign() if obs.previous_event.dim() == 2 else obs.previous_event[..., 3].sign()
        v_t = (obs.previous_event[:, 2].abs() + 1.0) if obs.previous_event.dim() == 2 else (obs.previous_event[..., 2].abs() + 1.0)
        c_t = volume_clock(v_t)
        mem = self._mem_update(mem, s_t, c_t)
        z = torch.cat([h, mem], dim=-1)
        ctx = self.out(torch.tanh(self.mix(z)))
        return ctx, (h, mem)
