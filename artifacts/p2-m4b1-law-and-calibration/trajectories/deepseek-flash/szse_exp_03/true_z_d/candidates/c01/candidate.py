import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    # Multi-scale signed-flow retention bank + prediction-innovation filter,
    # replacing a single blended GRU memory. Addresses C03 (+C08 light).
    # State: [B, 10] fast, [B, 10] slow, [B, 40] GRU hidden = 60 scalars.
    # Bank r_m in (0.5, 0.995) via sigmoid-rescaled logits; innovation uses
    # previous-flow prediction residual so expected continuation is not
    # accumulated as permanent displacement.

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 40, batch_first=True)  # 40 hidden -> leaves 20 for bank
        # 10 retention scales per bank (fast and slow halves)
        logit = torch.linspace(-1.5, 2.5, 10)
        self.register_buffer("bank_rates_logit", logit)
        # innovation gate: K = sigmoid(g), bias -2 (small initial innovation)
        self.innov_w = nn.Linear(1, 10)
        nn.init.zeros_(self.innov_w.weight)
        nn.init.constant_(self.innov_w.bias, -2.0)

    def _rates(self):
        return 0.5 + 0.495 * torch.sigmoid(self.bank_rates_logit)  # in (0.5, 0.995)

    def _bank_update(self, flow_prev, flow_cur, fast, slow):
        # flow_cur, flow_prev: [B,1]; fast, slow: [B,10]
        r = self._rates().unsqueeze(0)  # [1,10]
        # prediction innovation: residual vs prior bank-implied continuation
        pred = (r * fast).sum(dim=-1, keepdim=True) / 10.0  # [B,1]
        innov = (flow_cur - pred).clamp(-2.0, 2.0) * 0.1
        gate = torch.sigmoid(self.innov_w(innov.detach() * 0.0 + (flow_cur - pred)))  # [B,10]
        fast_new = r * fast + gate * innov * flow_cur
        slow_new = (0.985 * slow + 0.015 * flow_cur).clamp(-2.0, 2.0)
        return fast_new.clamp(-4.0, 4.0), slow_new

    def sequence_context(self, obs):
        feat = self.raw_features(obs)
        x = self.encoder(feat).tanh()  # [B,T,32]
        h_gru = self.gru(x)[0]  # [B,T,40]
        flow = self.previous_flow(obs)  # [B,T,1] (last event's signed flow)
        B, T, _ = flow.shape
        r = self._rates().unsqueeze(0)  # [1,10]
        fast = torch.zeros((B, 10), dtype=flow.dtype, device=flow.device)
        slow = torch.zeros((B, 10), dtype=flow.dtype, device=flow.device)
        outs = []
        for t in range(T):
            fc = flow[:, t]  # [B,1]
            pred = (r * fast).sum(dim=-1, keepdim=True) / 10.0
            innov = (fc - pred).clamp(-2.0, 2.0) * 0.1
            gate = torch.sigmoid(self.innov_w(fc - pred))  # [B,10]
            fast = (r * fast + gate * innov * fc).clamp(-4.0, 4.0)
            slow = (0.985 * slow + 0.015 * fc).clamp(-2.0, 2.0)
            ctx = torch.cat([h_gru[:, t], fast, slow], dim=-1)  # [B, 60]
            outs.append(ctx)
        return torch.stack(outs, dim=1)

    def step_context(self, obs, state):
        feat = self.raw_features(obs)
        x = self.encoder(feat).tanh()  # [B,32]
        if state is None:
            h_gru = x.new_zeros((x.size(0), 40))
            fast = x.new_zeros((x.size(0), 10))
            slow = x.new_zeros((x.size(0), 10))
        else:
            h_gru = state[:, :40]
            fast = state[:, 40:50]
            slow = state[:, 50:60]
        # GRU step: sequence_context uses gru on [B,T,32] which equals
        # repeated step GRU on [B,1,32]; match it here.
        _, h = self.gru(x.unsqueeze(1), h_gru.unsqueeze(0))
        h_gru = h[0]
        fc = self.previous_flow(obs)  # [B,1]
        r = self._rates().unsqueeze(0)
        pred = (r * fast).sum(dim=-1, keepdim=True) / 10.0
        innov = (fc - pred).clamp(-2.0, 2.0) * 0.1
        gate = torch.sigmoid(self.innov_w(fc - pred))
        fast = (r * fast + gate * innov * fc).clamp(-4.0, 4.0)
        slow = (0.985 * slow + 0.015 * fc).clamp(-2.0, 2.0)
        ctx = torch.cat([h_gru, fast, slow], dim=-1)  # [B,60]
        next_state = torch.cat([h_gru, fast, slow], dim=-1)  # [B,60]
        return ctx, next_state
