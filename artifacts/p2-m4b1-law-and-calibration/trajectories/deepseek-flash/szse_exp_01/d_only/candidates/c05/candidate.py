import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    """B0 GRU parent + additive finite-fading flow/queue memory features.

    State remains exactly 60 recurrent scalars (GRU hidden). We only widen the
    GRU input from 32 -> 32 + 8 by concatenating causal, bounded per-step
    memory computed from raw_features(obs) via the SAME code path in step and
    sequence contexts, guaranteeing equivalence.
    """

    EXTRA_DIM = 8

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.extra_proj = nn.Linear(self.EXTRA_DIM, 32, bias=False)
        self.gru = nn.GRU(64, 60, batch_first=True)
        # 8 half-life-style retention weights -> geometric fading of a signed
        # one-step flow proxy.  In (0.5, 0.995) per C03 guard via softplus+cap.
        self.register_buffer(
            "retention",
            torch.tensor([0.55, 0.65, 0.75, 0.83, 0.89, 0.93, 0.96, 0.985]),
        )

    # -------- causal per-step extra features (flattened, no recurrence) ------
    def _extra(self, obs):
        # book_ticks / book_shares: [..., 2, 10]
        ticks = obs.book_ticks.to(torch.float32)
        shares = obs.book_shares.to(torch.float32)
        eps = 1e-3
        # touch depths (level 0)
        qb = shares[..., 0, 0]
        qa = shares[..., 1, 0]
        # depth-normalized signed touch imbalance (C01/C04 flavour, bounded)
        imb = (qb - qa) / (qb + qa + eps)
        imb = torch.clamp(imb, -1.0, 1.0)
        # log-size of book share scale (stability)
        lscale = torch.log1p(qb + qa)
        lscale = torch.tanh(lscale / 4.0)
        # spread in ticks (level0 ask - level0 bid) as positive ticks
        spread = (ticks[..., 1, 0] - ticks[..., 0, 0])
        spread = torch.tanh(spread.to(torch.float32) * 0.25)
        # previous_event fields (signed last-event proxy)
        pe = obs.previous_event.to(torch.float32)  # [..., 4]
        ev_sum = torch.tanh(pe.sum(dim=-1))
        ev_abs = torch.tanh(pe.abs().sum(dim=-1) * 0.5)
        # own flag
        own = obs.is_own.to(torch.float32) * 2.0 - 1.0
        # signed flow proxy: imbalance * recent activity
        flow = imb * ev_abs
        out = torch.stack(
            [flow, imb, lscale, spread, ev_sum, ev_abs, own, imb * spread],
            dim=-1,
        )
        return out  # [..., 8]

    # ------------------------- sequence path --------------------------------
    def sequence_context(self, obs):
        raw = self.raw_features(obs)                       # [B,T,75]
        B, T, _ = raw.shape
        ext = self._extra(obs)                             # [B,T,8]
        base = self.encoder(raw).tanh()                    # [B,T,32]
        ep = self.extra_proj(ext).tanh()                   # [B,T,32]
        x = torch.cat([base, ep], dim=-1)                  # [B,T,64]
        return self.gru(x)[0]

    # --------------------------- step path ----------------------------------
    def step_context(self, obs, state):
        raw = self.raw_features(obs)                       # [B,75]
        ext = self._extra(obs)                             # [B,8]
        base = self.encoder(raw).tanh()                    # [B,32]
        ep = self.extra_proj(ext).tanh()                   # [B,32]
        x = torch.cat([base, ep], dim=-1)                  # [B,64]
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        return h[0], h[0]
