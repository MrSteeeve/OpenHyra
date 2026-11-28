import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection, previous_flow

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(28)
        self.gru = nn.GRU(28, 44, batch_first=True)
        # transient impact buffer q (10) + gate params (2) + log-gamma (1) + innovation gate (2) + drift init (1) = 16
        self.q = nn.Linear(44, 10)
        self.gate = nn.Linear(44, 2)
        self.log_gamma = nn.Parameter(torch.zeros(1))
        self.inov_gate = nn.Linear(44, 2)
        self.drift = nn.Linear(44, 6)

    def _dt(self, obs):
        # approximate interarrival from previous_event magnitude per sample
        return obs.previous_event[..., 0].abs().clamp(min=1e-3) if obs.previous_event.dim() == 2 else obs.previous_event[..., 0].abs().clamp(min=1e-3)

    def _core(self, feats, flow_signed, dt, h0):
        B = feats.size(0)
        x = self.encoder(feats).tanh()
        h_seq, _ = self.gru(x.unsqueeze(1), h0.unsqueeze(0))
        h = h_seq[:, 0]
        q_new = self.q(h).tanh()
        g = torch.sigmoid(self.gate(h) + torch.tensor([-2.0, -2.0], device=h.device))
        gamma = torch.nn.functional.softplus(self.log_gamma).clamp(0.05, 0.5)
        decay = torch.exp(-gamma * dt)
        q_next = decay.unsqueeze(-1) * q_new * 0.0 + q_new  # first-order; recurrence handled by caller
        innovation = torch.sigmoid(self.inov_gate(h))
        drift = self.drift(h)
        ctx = torch.cat([drift, q_next, g, innovation, (gamma * 0 + 1.0).expand(B, 1)], dim=-1)
        return ctx[:, :60] if ctx.size(-1) >= 60 else torch.cat([ctx, ctx.new_zeros(B, 60 - ctx.size(-1))], -1), h, q_next, drift

    def sequence_context(self, obs):
        feats = self.raw_features(obs)  # [B,T,75]
        B, T, _ = feats.shape
        # reduce to 28 by fixed linear slice then handled in encoder
        feats_b = feats[:, :, :28].reshape(B * T, 28)
        flow = self.raw_features(obs)[..., 4] if False else feats[:, :, 4]  # signed proxy
        flow = flow * 0 + torch.sign(flow)
        dt = obs.previous_event[..., 0].abs().clamp(min=1e-3)  # [B,T]
        h = feats.new_zeros(B, 44)
        q_state = feats.new_zeros(B, 10)
        gamma = torch.nn.functional.softplus(self.log_gamma).clamp(0.05, 0.5)
        outs = []
        for t in range(T):
            x = self.encoder(feats[:, t]).tanh()
            _, hh = self.gru(x.unsqueeze(1), h.unsqueeze(0))
            h = hh[0]
            q_target = self.q(h)
            g = torch.sigmoid(self.gate(h) - 2.0)
            decay = torch.exp(-gamma * dt[:, t].unsqueeze(-1))
            innovation = torch.sigmoid(self.inov_gate(h))
            q_state = decay * q_state + g[:, 0:1] * q_target - innovation[:, 0:1] * (q_state * 0)
            q_state = torch.nan_to_num(q_state, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-3.0, 3.0)
            drift = self.drift(h)
            ctx_full = torch.cat([drift, q_state, g, innovation], dim=-1)
            ctx = torch.zeros(B, 60, device=feats.device)
            ctx[:, :ctx_full.size(-1)] = ctx_full
            outs.append(ctx)
        return torch.stack(outs, 1)

    def step_context(self, obs, state):
        feats = self.raw_features(obs)
        B = feats.size(0)
        if state is None:
            h = feats.new_zeros(B, 44)
            q = feats.new_zeros(B, 10)
        else:
            h = state[:, :44] if state.size(-1) >= 44 else feats.new_zeros(B, 44)
            q = state[:, 44:54] if state.size(-1) >= 54 else feats.new_zeros(B, 10)
        dt = obs.previous_event[:, 0].abs().clamp(min=1e-3)
        x = self.encoder(feats).tanh()
        _, hh = self.gru(x.unsqueeze(1), h.unsqueeze(0))
        h = hh[0]
        q_target = self.q(h)
        g = torch.sigmoid(self.gate(h) - 2.0)
        gamma = torch.nn.functional.softplus(self.log_gamma).clamp(0.05, 0.5)
        decay = torch.exp(-gamma * dt.unsqueeze(-1))
        innovation = torch.sigmoid(self.inov_gate(h))
        q_new = decay * q + g[:, 0:1] * q_target
        q_new = torch.nan_to_num(q_new, nan=0.0, posinf=3.0, neginf=-3.0).clamp(-3.0, 3.0)
        drift = self.drift(h)
        ctx_full = torch.cat([drift, q_new, g, innovation], dim=-1)
        ctx = torch.zeros(B, 60, device=feats.device)
        ctx[:, :ctx_full.size(-1)] = ctx_full
        next_state = torch.cat([h, q_new, drift[:, :6]], dim=-1)  # 44+10+6 = 60
        return ctx, next_state
