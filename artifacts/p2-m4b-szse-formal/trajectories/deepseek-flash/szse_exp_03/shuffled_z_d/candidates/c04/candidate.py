import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        # state layout: [B, 60] = [flow_mem(16) | transient(4) | context_out(40)]
        self.flow_gain = nn.Linear(32, 16)
        self.gamma = nn.Parameter(torch.zeros(4))
        self.out = nn.Linear(16 + 4 + 32, 40)

    def _raw(self, obs, T=None):
        return self.encoder(self.raw_features(obs)).tanh()

    def step_context(self, obs, state):
        x = self._raw(obs)  # [B,32]
        B = x.size(0)
        if state is None:
            mem = x.new_zeros((B, 16))
            tr = x.new_zeros((B, 4))
        else:
            mem = state[:, :16]
            tr = state[:, 16:20]
        dt = obs.previous_event[:, 0].abs().clamp_max(1.0)  # proxy normalized wait
        sign = torch.tanh(obs.previous_event[:, 3])
        g = torch.sigmoid(self.flow_gain(x))
        r = 0.95 * torch.ones_like(mem[:, :1])  # retention in (0.5,0.995)
        mem = r * mem + g * sign.unsqueeze(-1)
        gamma = torch.nn.functional.softplus(self.gamma) + 1e-3
        decay = torch.exp(-gamma * dt.unsqueeze(-1))
        tr = tr * decay + (x[:, :4]) * (1 - decay)
        y = self.out(torch.cat([mem, tr, x], dim=-1))
        ctx = torch.cat([y, mem, tr], dim=-1)[:, :60]
        ns = torch.cat([mem, tr, ctx[:, 24:60]], dim=-1)
        return ctx, ns

    def sequence_context(self, obs):
        x = self._raw(obs)  # [B,T,32]
        B, T, _ = x.shape
        mem = x.new_zeros((B, 16))
        tr = x.new_zeros((B, 4))
        outs = []
        dt = obs.previous_event[..., 0].abs().clamp_max(1.0)
        sign = torch.tanh(obs.previous_event[..., 3])
        g_all = torch.sigmoid(self.flow_gain(x))
        gamma = torch.nn.functional.softplus(self.gamma) + 1e-3
        for t in range(T):
            g = g_all[:, t]
            mem = 0.95 * mem + g * sign[:, t].unsqueeze(-1)
            d = torch.exp(-gamma * dt[:, t].unsqueeze(-1))
            tr = tr * d + x[:, t, :4] * (1 - d)
            y = self.out(torch.cat([mem, tr, x[:, t]], dim=-1))
            outs.append(torch.cat([y, mem, tr], dim=-1)[:, :60])
        return torch.stack(outs, dim=1)

    def head_logits(self, ctx):
        return self.heads(ctx)
