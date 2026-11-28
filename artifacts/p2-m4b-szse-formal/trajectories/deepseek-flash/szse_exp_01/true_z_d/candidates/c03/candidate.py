import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        # multiscale geometric memory on signed event flow (state budget: 4)
        self.register_buffer("rates", torch.tensor([0.50, 0.80, 0.93, 0.98]))
        # innovation gate: residual correction from memory into GRU output
        self.mem_proj = nn.Linear(4, 60)
        self.gate = nn.Linear(60 + 4, 60)

    def _sign(self, obs):
        s = obs.previous_event[..., 0:1].float()  # [B,T,1]
        return torch.sign(s)

    def _mem_init(self, B, device):
        return torch.zeros((B, 4), device=device)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        h = self.gru(x)[0]                                # [B,T,60]
        sg = self._sign(obs)                               # [B,T,1]
        r = self.rates.view(1, 1, -1)                      # [1,1,4]
        # geometric EMAs: m_t = r*m_{t-1} + (1-r)*s_t
        mem = []
        m = self._mem_init(sg.size(0), sg.device)
        for t in range(sg.size(1)):
            m = r[:, 0, :] * m + (1.0 - r[:, 0, :]) * sg[:, t, :]
            mem.append(m)
        M = torch.stack(mem, dim=1)                        # [B,T,4]
        corr = torch.tanh(self.mem_proj(M))                # [B,T,60]
        g = torch.sigmoid(self.gate(torch.cat([h, M], dim=-1)))
        return h + g * corr

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        prior_h = x.new_zeros((x.size(0), 60)) if state is None else state[0]
        prior_m = torch.zeros((x.size(0), 4), device=x.device) if state is None else state[1]
        _, hh = self.gru(x.unsqueeze(1), prior_h.unsqueeze(0))
        h = hh[0]
        sg = torch.sign(obs.previous_event[:, 0:1].float())  # [B,1]
        r = self.rates.view(1, -1)
        m = r * prior_m + (1.0 - r) * sg                    # [B,4]
        corr = torch.tanh(self.mem_proj(m))
        g = torch.sigmoid(self.gate(torch.cat([h, m], dim=-1)))
        ctx = h + g * corr
        return ctx, (h, m)
