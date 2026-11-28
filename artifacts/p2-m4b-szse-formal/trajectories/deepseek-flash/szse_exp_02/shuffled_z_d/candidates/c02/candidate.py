import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    # state = [B, 60]: 50 recurrent (5 dims x 10 slots via flat), 3 retention, 4 innovation, 3 gate-free readout stats
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.vol_scale = nn.Parameter(torch.zeros(1))
        # per-scale hidden writers: r scales 0.55, 0.85, 0.97
        self.ret = nn.Parameter(torch.tensor([0.55, 0.85, 0.97]).logit())
        self.w_mem = nn.Linear(32, 10)
        self.w_gate = nn.Linear(32, 3)
        self.w_pred = nn.Linear(4, 3)
        self.gate_bias = nn.Parameter(torch.full((3,), -2.0))
        self.head = nn.Linear(60, 60)

    def _signed(self, f):
        # f: [..., 75] raw; last 4 are previous_event (sign in dim 0)
        ev = f[..., -4]
        return ev

    def _mem_update(self, x, mem, ret):
        # mem: [B, 10]; x: [B, 32]; ret: [3]
        inp = self.w_mem(x).tanh()
        gate = torch.sigmoid(self.w_gate(x) + self.gate_bias)  # [B,3]
        # broadcast per-scale retention on mem chunks: mem[B,10] -> 3 groups not aligned; use scalar combo
        rbar = (gate * ret).sum(-1, keepdim=True)  # [B,1]
        new_mem = rbar * mem + (1 - rbar) * inp
        return new_mem, gate

    def _innov(self, x, f, mem):
        nu = self._signed(f) - self.w_pred(torch.stack(
            [mem.mean(-1), mem.std(-1), x.mean(-1), x.std(-1)], dim=-1)).tanh()
        return nu

    def _step(self, f, state):
        x = self.encoder(f).tanh()
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        mem = state[:, :10]
        ret_r = torch.sigmoid(self.ret)
        vc = 1.0 + torch.sigmoid(self.vol_scale) * f[..., 2:3].abs()  # volume clock on size dim
        mem_new, gate = self._mem_update(x, mem, ret_r * vc.clamp(0.5, 2.0))
        nu = self._innov(x, f, mem_new)  # [B]
        ctx = torch.cat([x, mem_new, gate, state[:, 10:13], nu.unsqueeze(-1),
                         state[:, 13:] if state.size(1) > 13 else state.new_zeros((x.size(0), 47))], dim=-1)
        ctx = ctx[:, :60]
        out = self.head(ctx).tanh()
        next_state = torch.cat([mem_new, gate[:, :1], nu.unsqueeze(-1), state[:, :3],
                                out.new_zeros((x.size(0), 54))[:, :54 - 5]], dim=-1)
        next_state = torch.cat([mem_new, gate, nu.unsqueeze(-1), out[:, :47]], dim=-1)[:, :60]
        return out, next_state

    def step_context(self, obs, state):
        f = self.raw_features(obs)
        return self._step(f, state)

    def sequence_context(self, obs):
        f = self.raw_features(obs)  # [B,T,75]
        B, T, _ = f.shape
        state = None
        outs = []
        for t in range(T):
            o, state = self._step(f[:, t], state)
            outs.append(o)
        return torch.stack(outs, dim=1)
