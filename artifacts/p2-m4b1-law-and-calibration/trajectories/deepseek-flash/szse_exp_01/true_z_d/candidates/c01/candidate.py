import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection, volume_clock


class CandidateLOBWorldModel(ProbeBase):
    # C03 multi-scale directional persistence + C08-lite innovation readout,
    # appended to a (slightly narrower) GRU so total params stay <=28000 and
    # state <=60 real scalars.
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(28)
        self.gru = nn.GRU(28, 52, batch_first=True)   # 52 GRU scalars
        # 4 geometric retention modes scaled by volume clock -> 4 extra dims,
        # plus 4 innovation dims = 8 new context dims; total 60.
        self.register_buffer(
            "retain", torch.tensor([0.70, 0.85, 0.94, 0.985])
        )
        self.mode_proj = nn.Linear(8, 8)  # small matcher, keeps gradient finite
        self.innov_gate = nn.Linear(4, 4)
        nn.init.zeros_(self.innov_gate.weight)
        nn.init.constant_(self.innov_gate.bias, -2.0)

    # ---- causal multi-scale retention over observed previous_event signs ----
    def _persistence(self, obs, dtype):
        # previous_event: [..., 4]; signed direction from observed fields only.
        pe = obs.previous_event.to(dtype)
        # signed +1 buy / -1 sell proxy from previous_event columns (causal).
        sign = torch.tanh(pe[..., 0] - pe[..., 1])  # [...,]
        vc = volume_clock(obs).squeeze(-1)          # [...,]
        vc = vc / (1.0 + vc)
        # Build retention bank over the *window* only when shapes are [B,T].
        # Sequence path is vectorized; step path uses the last sign as a scalar.
        r = self.retain.to(dtype)
        if sign.dim() == 2:
            # [B, T]: accumulate exponentially for each mode (vectorized).
            B, T = sign.shape
            x = sign * vc                              # [B, T]
            modes = []
            for m in range(4):
                acc = x.new_zeros(B)
                a = r[m]
                for t in range(T):
                    acc = acc * a + x[:, t]
                modes.append(acc)
            pers = torch.stack(modes, dim=-1)          # [B, 4]
        else:
            # [B]: single-step update proxy (uses just current sign*vc).
            pers = (sign * vc).unsqueeze(-1) * r.reshape(1, 4)
        return pers

    def _aux(self, obs, dtype):
        pers = self._persistence(obs, dtype)           # [..., 4]
        innov = torch.sigmoid(self.innov_gate(pers)) * pers   # [..., 4]
        aux = self.mode_proj(torch.cat([pers, innov], dim=-1))  # [..., 8]
        return torch.tanh(aux)

    def sequence_context(self, obs):
        feat = self.raw_features(obs)
        dt = feat.dtype
        x = self.encoder(feat).tanh()
        h = self.gru(x)[0]                              # [B, T, 52]
        aux = self._aux(obs, dt)                        # [B, T, 8]
        return torch.cat([h, aux], dim=-1)              # [B, T, 60]

    def step_context(self, obs, state):
        feat = self.raw_features(obs)
        dt = feat.dtype
        x = self.encoder(feat).tanh()
        prior = x.new_zeros((x.size(0), 52)) if state is None else state[..., :52]
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        h = h[0]                                        # [B, 52]
        aux = self._aux(obs, dt)                        # [B, 8]
        ctx = torch.cat([h, aux], dim=-1)               # [B, 60]
        return ctx, ctx
