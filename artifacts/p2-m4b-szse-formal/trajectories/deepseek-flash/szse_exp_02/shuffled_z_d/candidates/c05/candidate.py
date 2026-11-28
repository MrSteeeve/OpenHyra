import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        # multiscale signed-flow memory: 3 retention channels -> 60 context shift
        self.proj_mem = nn.Linear(3, 60)
        self.register_buffer("rates", torch.tensor([0.6, 0.85, 0.97]))

    def _sign_flow(self, obs):
        # previous_event [B,T,4]: assume col0 signed trade direction, col3 size
        sgn = torch.sign(obs.previous_event[..., 0])
        sz = obs.previous_event[..., 3].abs()
        own = (obs.is_own > 0.5).to(sgn.dtype)
        return sgn * sz * own  # own events carry no external directional signal for state

    def _mem_update(self, mem, u, dt=None):
        # mem [B,3], u [B] ; retention rates broadcast
        r = self.rates.view(1, -1)
        return mem * r + u.unsqueeze(-1)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        h, _ = self.gru(x)
        B, T, _ = h.shape
        u = self._sign_flow(obs)  # [B,T]
        r = self.rates.view(1, 1, -1)
        mem = torch.zeros(B, 3, device=h.device, dtype=h.dtype)
        mems = []
        for t in range(T):
            mem = mem * r + u[:, t].unsqueeze(-1)
            mems.append(mem)
        mem_seq = torch.stack(mems, dim=1)  # [B,T,3]
        return h + self.proj_mem(mem_seq)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        if state is None:
            prior = x.new_zeros((x.size(0), 60))
            mem = x.new_zeros((x.size(0), 3))
        else:
            prior, mem = state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        h = h[0]
        u = self._sign_flow_single(obs)
        mem = self._mem_update(mem, u)
        ctx = h + self.proj_mem(mem)
        return ctx, (h, mem)

    def _sign_flow_single(self, obs):
        sgn = torch.sign(obs.previous_event[:, 0])
        sz = obs.previous_event[:, 3].abs()
        own = (obs.is_own > 0.5).to(sgn.dtype)
        return sgn * sz * own
