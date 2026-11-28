import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 48, batch_first=True)
        # memory bank: geometric retention modes over normalized signed flow
        self.register_buffer("r", torch.tensor([0.60, 0.80, 0.93, 0.985]))
        self.mem_in = nn.Linear(4, 4)
        self.mem_out = nn.Linear(4, 6)
        self.gamma = nn.Parameter(torch.tensor(-1.0))  # softplus -> ~0.31
        self.u_e = nn.Linear(4, 1)
        self.q_out = nn.Linear(1, 6)

    def _flow(self, obs):
        ev = obs.previous_event.float()               # [B,T,4]
        sign = torch.sign(ev[..., 0:1])               # buy/sell direction proxy
        sz = torch.log1p(ev[..., 1:2].abs())
        depth = 1.0 + ev[..., 2:3].abs()
        return sign * sz / depth                      # [B,T,1]

    def _mem_update(self, flow, h, dt):
        # flow [B,T,1], h [B,4], dt [B,T,1]
        decay = self.r.view(1, 1, -1) ** dt.clamp(min=0.0, max=8.0)  # [B,T,4]
        drive = self.mem_in(flow.expand(-1, -1, 4))                    # [B,T,4]
        hs = []
        cur = h
        for t in range(flow.size(1)):
            cur = cur * decay[:, t] + drive[:, t] * (1.0 - decay[:, t])
            hs.append(cur)
        return torch.stack(hs, dim=1)                                  # [B,T,4]

    def _q_update(self, flow, q, dt):
        g = torch.nn.functional.softplus(self.gamma)
        d = torch.exp(-g * dt.clamp(min=0.0))                          # [B,T,1]
        u = self.u_e(flow.expand(-1, -1, 4))                           # [B,T,1]
        qs = []
        cur = q
        for t in range(flow.size(1)):
            cur = cur * d[:, t] + u[:, t]
            qs.append(cur)
        return torch.stack(qs, dim=1)                                  # [B,T,1]

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()                # [B,T,32]
        flow = self._flow(obs)
        dt = obs.dt.unsqueeze(-1).float() if hasattr(obs, "dt") else flow.new_ones(flow.shape[:-1] + (1,))
        B, T = flow.shape[:2]
        h = self._mem_update(flow, x.new_zeros((B, 4)), dt)            # [B,T,4]
        q = self._q_update(flow, x.new_zeros((B, 1)), dt)              # [B,T,1]
        mem = torch.cat([self.mem_out(h), self.q_out(q)], dim=-1)      # [B,T,12]
        g = self.gru(x)[0]                                             # [B,T,48]
        return torch.cat([g, mem], dim=-1)                             # [B,T,60]

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()                # [B,32]
        flow = self._flow(obs)                                         # [B,1,1]
        dt = obs.dt.view(-1, 1, 1).float() if hasattr(obs, "dt") else flow.new_ones(flow.shape[:-1] + (1,))
        if state is None:
            h = x.new_zeros((x.size(0), 4))
            q = x.new_zeros((x.size(0), 1))
            gstate = None
        else:
            h, q, gstate = state
        h = self._mem_update(flow, h, dt)[:, 0]
        q = self._q_update(flow, q, dt)[:, 0]
        prior = x.new_zeros((x.size(0), 48)) if gstate is None else gstate
        _, gh = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        gt = gh[0]
        mem = torch.cat([self.mem_out(h), self.q_out(q)], dim=-1)
        return torch.cat([gt, mem], dim=-1), (h, q, gt)
