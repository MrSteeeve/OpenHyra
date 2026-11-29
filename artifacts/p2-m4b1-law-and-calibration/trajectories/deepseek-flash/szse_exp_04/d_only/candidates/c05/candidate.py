import torch
import torch.nn.functional as F
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    # State: [B, 60] hidden of GRU (unchanged budget)
    # Params: encoder 75->32 (2432+32=2464), GRU 32->60 (~17k), plus a tiny
    # feature-augmentation projection. Kept well under B0's budget by reusing
    # B0's encoder/GRU shapes; the augmentation adds a small shared Linear
    # from 3 persistence scalars + 2 self-excitation scalars to 4 channels
    # that get added to raw features before the encoder.

    AUG_DIM = 5          # 3 persistence + 2 excitation
    AUG_OUT = 4          # injected into raw features (75 -> 75 by linear blend)
    PERSIST_LAGS = (1, 4, 16)

    def __init__(self):
        super().__init__()
        # 75 -> 32 as in B0
        self.encoder = input_projection(32)
        # Small mixer from augmentation to inject into the first AUG_OUT dims of raw
        self.aug_proj = nn.Linear(self.AUG_DIM, self.AUG_OUT)
        nn.init.zeros_(self.aug_proj.weight)
        nn.init.zeros_(self.aug_proj.bias)
        # GRU 32 -> 60 (matches B0 state budget)
        self.gru = nn.GRU(32, 60, batch_first=True)

    # ---------- feature augmentation (vectorized, no per-step python loops) ----------
    def _aug_features(self, obs, dtype):
        """Return [..., AUG_DIM] causal augmentation features.

        Works for both step (obs has no time dim) and sequence (obs has time dim)
        because it only uses per-timestep fields: book_ticks/shares/previous_event.
        """
        # Level inputs: [..., 10, 5]. Keep 20 elements (2 sides x 10 levels).
        li = self.level_inputs(obs, dtype)                    # [..., 10, 5]
        # signed net queue change proxy: bid - ask, aggregated over levels
        # li[..., :, 0] is bid side 0? We treat the 2-side layout explicitly.
        # Use raw book fields directly for clarity:
        bt = obs.book_ticks.to(dtype)                         # [..., 2, 10]
        bs = obs.book_shares.to(dtype)                        # [..., 2, 10]
        # best-level sizes
        qb = bs[..., 0, 0].clamp(min=0.0)                     # [...,]
        qa = bs[..., 1, 0].clamp(min=0.0)
        imb = (qb - qa) / (qb + qa + 1.0)                     # bounded in (-1,1)
        # signed flow proxy from previous_event: event flow sign
        pe = obs.previous_event.to(dtype)                     # [..., 4]
        flow = pe[..., 0] * (1.0 + 0.5 * pe[..., 1])          # [...,]
        # multiscale directional persistence: geometric retention scales
        # (single-step; the GRU carries longer memory, we just expose fast+slow
        # leaky features to break the lag-1 bottleneck)
        r1 = flow * 0.8
        r2 = flow * 0.5 + imb * 0.5
        r3 = flow * 0.2 + imb * 0.8
        # self-excitation term: uses per-step aggregated intensity proxies
        vol = bs.sum(dim=(-1, -2))                            # total shares
        lam = F.softplus(0.5 * torch.log1p(vol) + 0.5 * imb.abs())
        return torch.stack([r1, r2, r3, imb, lam], dim=-1)    # [..., 5]

    def _encode(self, obs, dtype):
        raw = self.raw_features(obs).to(dtype)                # [..., 75]
        aug = self._aug_features(obs, dtype)                  # [..., 5]
        delta = self.aug_proj(aug)                            # [..., 4]
        # add into first 4 dims of raw (bounded, learnable)
        raw = raw.clone()
        raw = torch.cat([raw[..., :4] + delta, raw[..., 4:]], dim=-1)
        return self.encoder(raw).tanh()                       # [..., 32]

    # ---------- required API ----------
    def sequence_context(self, obs):
        x = self._encode(obs, obs.book_ticks.dtype)           # [B, T, 32]
        out, _ = self.gru(x)                                  # [B, T, 60]
        return out

    def step_context(self, obs, state):
        x = self._encode(obs, obs.book_ticks.dtype)           # [B, 32]
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        # h: [1, B, 60]; return [B, 60] and same as next_state
        return h[0], h[0]
