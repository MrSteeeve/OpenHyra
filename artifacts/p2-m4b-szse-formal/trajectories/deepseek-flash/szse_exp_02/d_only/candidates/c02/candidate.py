import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        # fast self-excitation per side/level (2x10) + slow flow memory (1) + log-lambda (1)
        self.gru = nn.GRU(32 + 2 * 10 + 2, 60, batch_first=True)
        self.beta = nn.Parameter(torch.tensor(-2.0))       # softplus -> ~0.13 decay
        self.mu_f = nn.Parameter(torch.tensor(-1.0))
        self.b_f = nn.Parameter(torch.tensor(-1.0))
        self.r_slow = nn.Parameter(torch.tensor(1.5))      # sigmoid -> ~0.82
        self.w_slow = nn.Parameter(torch.tensor(1.0))

    def _extras(self, ticks, shares, ev, is_own):
        # ticks,shares: [B,T,2,10]; ev: [B,T,4]; is_own: [B,T]
        depth = shares.sum(dim=(2, 3)) + 1e-6                       # [B,T]
        qb = shares[:, :, 0].sum(-1)
        qa = shares[:, :, 1].sum(-1)
        flow = (2 * ev[..., 0] * depthsafe(qb) - 2 * ev[..., 1] * depthsafe(qa))
        flow = torch.where(is_own > 0.5, flow * 0.5, flow)
        flow = (flow / (depth + 1e-6)).tanh()
        beta = torch.nn.functional.softplus(self.beta)
        r = torch.sigmoid(self.r_slow)
        B, T = flow.shape
        lam = ticks.new_zeros((B, T, 2, 10))
        slow = ticks.new_zeros((B, T))
        s = ticks.new_zeros((B, T, 2, 10))
        m = ticks.new_zeros((B,))
        sl = ticks.new_zeros((B,))
        for t in range(T):
            dt = (ev[:, t, 2] - (ev[:, t - 1, 2] if t > 0 else ev[:, t, 2])).clamp(min=0)
            decay = torch.exp(-beta * dt).view(B, 1, 1)
            impulse = (flow[:, t] * self.b_f).view(B, 1, 1) * torch.ones_like(s)
            s = s * decay + impulse
            m = m * decay.expand(B) + torch.relu(flow[:, t])
            lam[:, t] = torch.relu(self.mu_f + s)
            slow = slow.clone()
            sl = sl * r + self.w_slow * flow[:, t]
            lam[:, t] = lam[:, t]
            slow[:, t] = sl
        loglam = torch.log1p(lam.reshape(B, T, 20)).sum(-1, keepdim=True)
        return torch.cat([lam.flatten(2), slow.unsqueeze(-1), loglam], dim=-1)  # [B,T,22]

    def _step(self, obs, state):
        ticks = obs.book_ticks; shares = obs.book_shares
        ev = obs.previous_event; own = obs.is_own
        feat = self.raw_features(obs)
        enc = self.encoder(feat).tanh()
        B = enc.size(0)
        if state is None:
            s = ticks.new_zeros((B, 2, 10)); m = ticks.new_zeros((B,)); sl = ticks.new_zeros((B,)); h = None
        else:
            s, m, sl, h = state
        beta = torch.nn.functional.softplus(self.beta)
        r = torch.sigmoid(self.r_slow)
        depth = shares.sum(dim=(1, 2)) + 1e-6
        qb = shares[:, 0].sum(-1); qa = shares[:, 1].sum(-1)
        flow = (2 * ev[:, 0] * (qb + 1e-6) - 2 * ev[:, 1] * (qa + 1e-6))
        flow = torch.where(own > 0.5, flow * 0.5, flow) / (depth + 1e-6)
        flow = flow.tanh()
        decay = torch.exp(-beta).view(B, 1, 1)
        s = s * decay + (flow * self.b_f).view(B, 1, 1) * torch.ones_like(s)
        m = torch.relu(m * decay.expand(B) + torch.relu(flow))
        lam = torch.relu(self.mu_f + s)
        sl = sl * r + self.w_slow * flow
        loglam = torch.log1p(lam.flatten(1)).sum(-1, keepdim=True)
        extra = torch.cat([lam.flatten(1), sl.unsqueeze(-1), loglam], dim=-1)
        x = torch.cat([enc, extra], dim=-1).unsqueeze(1)
        prior = x.new_zeros((1, B, 60)) if h is None else h.unsqueeze(0)
        out, hn = self.gru(x, prior)
        ctx = (enc + out[:, 0]).tanh()
        return ctx, (s, m, sl, hn[0])

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        extra = self._extras(obs.book_ticks, obs.book_shares, obs.previous_event, obs.is_own)
        full = torch.cat([x, extra], dim=-1)
        return self.gru(full)[0]

    def step_context(self, obs, state):
        return self._step(obs, state)


def depthsafe(x):
    return x + 1e-6
