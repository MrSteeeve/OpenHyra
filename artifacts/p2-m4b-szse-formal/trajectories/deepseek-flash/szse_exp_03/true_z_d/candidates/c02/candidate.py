import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    # 60-scalar state: GRU hidden 48 + 6 slow flow memories + 6 retention logits
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 48, batch_first=True)
        self.K = 6
        # learned geometric retention (softplus->r in (0.5,0.995)) and readout weights
        self.logit_r = nn.Parameter(torch.linspace(0.0, 2.0, self.K))
        self.w_mix = nn.Parameter(torch.zeros(self.K))
        self.slow_proj = nn.Linear(self.K, 12)  # 12 extra context channels

    def _r(self):
        rr = 0.5 + 0.495 * torch.sigmoid(self.logit_r)  # in (0.5,0.995)
        return rr

    def _flow_bank_update(self, mem, prev_e, flow):
        # mem [B,K]; prev_e [B,4] -> signed flow phi; flow scalar volume clock in [0,1]
        r = self._r().view(1, -1)
        phi = torch.tanh(prev_e[:, 0])  # signed trade sign channel
        phi = (phi * (0.5 + flow)).unsqueeze(-1)  # volume-clocked bounded input
        return mem * r + phi

    def _ctx_from(self, h48, mem):
        slow = torch.cat([h48, mem * torch.tanh(self.w_mix).view(1, -1)], dim=-1)  # [B,54]
        extra = torch.tanh(self.slow_proj(mem))  # [B,12]
        return torch.cat([slow, extra], dim=-1)  # [B,66] -> truncate/pad not needed; handled below

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()  # [B,T,32]
        B, T, _ = x.shape
        hs = self.gru(x)[0]  # [B,T,48]
        r = self._r()
        e = obs.previous_event  # [B,T,4]
        phi = torch.tanh(e[..., 0])  # [B,T]
        # bounded volume clock from total shares at touch
        bs = obs.book_shares  # [B,T,2,10]
        vol = (bs[..., 0, 0] + bs[..., 1, 0])
        flow = (vol / (vol.mean(dim=1, keepdim=True) + 1e-6)).clamp(0, 1)  # [B,T]
        phi = phi * (0.5 + flow)
        mem = x.new_zeros((B, self.K))
        outp = []
        for t in range(T):
            mem = mem * r + phi[:, t:t+1]
            slow = mem * torch.tanh(self.w_mix).view(1, -1)
            extra = torch.tanh(self.slow_proj(mem))
            outp.append(torch.cat([hs[:, t], slow, extra], dim=-1))
        full = torch.stack(outp, dim=1)  # [B,T,66]
        ctx = torch.cat([full[..., :60]], dim=-1)
        return ctx

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()  # [B,32]
        B = x.size(0)
        if state is None:
            h48 = x.new_zeros((B, 48)); mem = x.new_zeros((B, self.K))
        else:
            h48, mem = state[..., :48], state[..., 48:48 + self.K]
        _, h = self.gru(x.unsqueeze(1), h48.unsqueeze(0))
        h48 = h[0]
        e = obs.previous_event
        bs = obs.book_shares
        vol = (bs[..., 0, 0] + bs[..., 1, 0])
        flow = (vol / (vol.mean(dim=-1, keepdim=True) + 1e-6)).clamp(0, 1)[:, 0]
        phi = torch.tanh(e[:, 0]) * (0.5 + flow)
        mem = mem * self._r().view(1, -1) + phi.unsqueeze(-1)
        slow = mem * torch.tanh(self.w_mix).view(1, -1)
        extra = torch.tanh(self.slow_proj(mem))
        ctx = torch.cat([h48, slow, extra], dim=-1)[..., :60]
        new_state = torch.cat([h48, mem], dim=-1)  # 48 + 6 = 54 <= 60
        return ctx, new_state
