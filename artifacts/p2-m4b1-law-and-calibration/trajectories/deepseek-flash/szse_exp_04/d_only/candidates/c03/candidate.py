import torch
import torch.nn.functional as F
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection, previous_flow, volume_clock


class CandidateLOBWorldModel(ProbeBase):
    """B0 GRU + multi-scale finite-lag sign persistence with transient decay (C03+C02).

    Augments the 32-d encoder input with a causal, bounded multi-scale sign-persistence
    summary of past flow, retained in a small side state of 4 scalars; the GRU hidden
    (56) plus the 4-d persistence state = 60 total scalars per sample.
    """

    N_SCALES = 4
    GRU_HIDDEN = 56
    RETENTIONS = (0.85, 0.90, 0.95, 0.98)  # strictly in (0.5, 0.995)

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        # extra input: scale features (4) + decay feature (1) = 5
        self.extra_in = nn.Linear(self.N_SCALES + 1, 32)
        self.gru = nn.GRU(32, self.GRU_HIDDEN, batch_first=True)
        # transient decay gate gamma = softplus(theta) > 0
        self.gamma_raw = nn.Parameter(torch.zeros(1))

    # ---- helpers ----
    def _scale_features(self, flow_signs):
        # flow_signs: [..., T] float; returns [..., T, N_SCALES] causal persistence sums
        scales = []
        for r in self.RETENTIONS:
            s = torch.zeros(flow_signs.shape[:-1], dtype=flow_signs.dtype, device=flow_signs.device)
            outs = []
            for t in range(flow_signs.shape[-1]):
                s = r * s + flow_signs[..., t]
                outs.append(s)
            scales.append(torch.stack(outs, dim=-1))
        return torch.stack(scales, dim=-1)  # [..., T, N_SCALES]

    def _decay_feature(self, prev_flow, cur_flow):
        # causal proxy for inter-arrival decay: exp(-gamma*|flow change|)
        gamma = F.softplus(self.gamma_raw)
        d = (cur_flow - prev_flow).abs()
        return torch.exp(-gamma * d)  # [..., 1]

    def _encode(self, raw, scales, decay):
        base = self.encoder(raw).tanh()  # [..., 32]
        extra = self.extra_in(torch.cat([scales, decay], dim=-1)).tanh()
        return base + extra

    def _seq_inputs(self, obs):
        # vectorized over [B, T]
        raw = self.raw_features(obs)  # [B, T, 75]
        pf = previous_flow(obs)       # [B, T, 1]
        # signed flow per step (tanh-bounded)
        sign = torch.tanh(pf.squeeze(-1))  # [B, T]
        scales = self._scale_features(sign)  # [B, T, N]
        prev = torch.cat([torch.zeros_like(sign[:, :1]), sign[:, :-1]], dim=1)
        decay = self._decay_feature(prev, sign)  # [B, T, 1]
        return self._encode(raw, scales, decay)

    def sequence_context(self, obs):
        x = self._seq_inputs(obs)
        gru_out = self.gru(x)[0]  # [B, T, H]
        pf = previous_flow(obs).squeeze(-1)
        sign = torch.tanh(pf)
        scales = self._scale_features(sign)
        # transient decay state = last scale * decay feature (4 scalars)
        decay = self._decay_feature(
            torch.cat([torch.zeros_like(sign[:, :1]), sign[:, :-1]], dim=1), sign
        )
        pers = torch.tanh(scales[:, -1]) * decay  # [B, 4]
        return torch.cat([gru_out, pers.unsqueeze(1).expand(-1, gru_out.size(1), -1)], dim=-1)

    def step_context(self, obs, state):
        x = self._seq_inputs(obs)  # [B,1,32]
        if state is None:
            h0 = x.new_zeros((x.size(0), self.GRU_HIDDEN))
            p0 = x.new_zeros((x.size(0), self.N_SCALES))
        else:
            h0 = state[:, : self.GRU_HIDDEN]
            p0 = state[:, self.GRU_HIDDEN :]
        _, h = self.gru(x, h0.unsqueeze(0))
        pf = previous_flow(obs).squeeze(-1)  # [B,1]
        sign = torch.tanh(pf[:, 0])
        # update scale state
        r = torch.tensor(self.RETENTIONS, dtype=x.dtype, device=x.device)
        p_new = r * p0 + sign.unsqueeze(-1)
        gamma = F.softplus(self.gamma_raw)
        # decay proxy using per-step |sign| (no prior flow in step mode available directly)
        decay = torch.exp(-gamma * sign.abs()).unsqueeze(-1)
        pers = torch.tanh(p_new) * decay
        ctx = torch.cat([h[0], pers], dim=-1)
        return ctx, ctx
