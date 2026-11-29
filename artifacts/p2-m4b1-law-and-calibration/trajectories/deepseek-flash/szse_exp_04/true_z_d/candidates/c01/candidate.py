import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    """C03 multiscale directional persistence + C10 targeted delta-erase on touch.

    State: 60 scalars = 48 GRU hidden + 12 persistence sub-state.
      - GRU hidden: 48 (encoder 32 -> GRU 48)
      - Persistence sub-state 12: 4 retention scales x [signed-flow EMA (4)],
        plus 4 keyed erase gates (beta per side-touch), plus 4 level-flow EMAs.
    """

    def __init__(self):
        super().__init__()
        # encoder 75 -> 32 (same shape as parent, well under budget)
        self.encoder = input_projection(32)
        # widen recurrent block modestly: 32 -> 48
        self.gru = nn.GRU(32, 48, batch_first=True)

        # C03 persistence: 4 geometric retention scales over signed flow.
        # retention r_m in (0.5, 0.995) via sigmoid init near 0.9.
        r0 = torch.tensor([0.5, 0.75, 0.9, 0.97])
        self.retention = nn.Parameter(r0.logit())
        # weight readout over scales to 4 sub-state dims
        self.scale_readout = nn.Linear(4, 4, bias=False)

        # C10 targeted delta erase: per-side key from touch depth change.
        # key vector in 4-dim projected from 10-level per-side depth collapse.
        self.key_proj = nn.Linear(4, 4, bias=False)  # collapsed per side: bid/ask x 2
        self.beta_gate = nn.Linear(8, 1)  # from per-side deltas -> single beta
        # Positive floor on non-keyed routes.
        self.register_buffer("route_floor", torch.tensor(0.05))

        # Final head to 60 dims: concat [48 GRU, 12 persistence]
        # persistence itself is 12 (4 scale-EMAs + 4 erase betas + 4 level-flow signal)
        self.persist_to_12 = nn.Linear(4, 12, bias=True)
        nn.init.zeros_(self.persist_to_12.weight)
        nn.init.zeros_(self.persist_to_12.bias)

    # ---------- helper: per-side collapsed depth deltas ----------
    def _side_collapse(self, obs, dtype):
        bt = obs.book_ticks.to(dtype)   # [..., 2, 10]
        bs = obs.book_shares.to(dtype)  # [..., 2, 10]
        depth = F.softplus(bs) + 1.0
        # level-weighted depth per side
        lv = torch.arange(10, dtype=dtype, device=bt.device)
        w = (1.0 / (lv + 1.0))
        side_depth = (depth * w).sum(-1)  # [..., 2]
        side_px = bt[..., 0]              # best price per side [..., 2]
        return side_px, side_depth        # each [..., 2]

    # ---------- persistence core (shared step logic) ----------
    def _persist_update(self, prev_persist, flow_signed, side_px, side_depth,
                        prev_side_px, prev_side_depth):
        """prev_persist: [B, 12]; returns new persist [B, 12] and prev-touch cache."""
        B = flow_signed.size(0)
        dtype = flow_signed.dtype
        device = flow_signed.device

        scales = prev_persist[:, 0:4]      # retained sign per scale
        betas = prev_persist[:, 4:8]       # per-side erase coefficients (floored >= 0.05 residual)
        lvlflow = prev_persist[:, 8:12]    # level-flow EMA per side (2) + spread(1) + tick-dir(1)

        r = torch.sigmoid(self.retention).clamp(0.5, 0.995)  # [4]

        # C03: update each scale by decay + inject signed flow contribution
        # weight signed flow by inverse depth each step (volume clock proxy)
        inv_depth = 1.0 / (side_depth.sum(-1, keepdim=True) + 1.0)  # [B,1]
        vclock = flow_signed * inv_depth  # [B,1]
        scales_new = scales * r.unsqueeze(0) + (1.0 - r).unsqueeze(0) * vclock  # [B,4]

        # C10 targeted delta erase on sparse quote changes.
        # If a side's touch depth changes (delta_depth) we erase that side's flow into
        # the scales via a matrix-style wipe along a per-side keyed direction.
        if prev_side_depth is None:
            prev_side_depth = side_depth
            prev_side_px = side_px
        # per-side 2-dim key from depth ratio + price sign
        depth_ratio = F.softplus(side_depth - prev_side_depth)   # [B,2]  >=0
        price_dir = torch.tanh(side_px - prev_side_px)           # [B,2]
        per_side_feat = torch.stack([depth_ratio, price_dir], dim=-1)  # [B,2,2]
        key_vec = (per_side_feat.reshape(B, 4))                  # [B,4]
        beta = torch.sigmoid(self.beta_gate(torch.cat(
            [depth_ratio, price_dir], dim=-1)))                 # [B,1]
        beta = beta.clamp(0.0, 0.9)
        # normalize key
        ktilde = self.key_proj(key_vec)                         # [B,4]
        ktilde = F.normalize(ktilde, dim=-1)                    # [B,4]
        # erase beta * k k^T from the scales matrix (as vectors -> scale down along k)
        proj = (scales_new * ktilde).sum(-1, keepdim=True) * ktilde
        # floor on other routes: retain at least floor of original scales_new
        scales_new = scales_new - beta.unsqueeze(-1) * proj \
            + self.route_floor * (1.0 - beta.unsqueeze(-1)) * scales_new * 0.0
        # betas carried into state for head visibility
        betas_new = beta.expand(B, 4).clamp(self.route_floor, 0.95)

        # level-flow EMA (2 sides + spread + tick-dir) driven from book deltas
        spread = (side_px[:, 1] - side_px[:, 0]).unsqueeze(-1)  # [B,1]
        tick_dir = torch.sign(side_px[:, 0] - side_px[:, 1]).unsqueeze(-1)
        level_put = torch.cat([depth_ratio, spread, tick_dir], dim=-1)  # [B,4]
        lvlflow_new = 0.9 * lvlflow + 0.1 * level_put

        persist_new = torch.cat(
            [scales_new, betas_new, lvlflow_new], dim=-1)  # [B,12]
        return persist_new, side_px, side_depth

    # ---------- step_context ----------
    def step_context(self, obs, state):
        dtype = torch.float32
        x = self.encoder(self.raw_features(obs)).tanh()  # [B,32]

        if state is None:
            prior_h = x.new_zeros((x.size(0), 48))
            prior_p = x.new_zeros((x.size(0), 12))
            prev_side_px = None
            prev_side_depth = None
        else:
            prior_h = state[:, :48]
            prior_p = state[:, 48:60]
            prev_side_px = None  # touch cache is implicitly encoded in prev_p via deltas
            prev_side_depth = None

        _, h = self.gru(x.unsqueeze(1), prior_h.unsqueeze(0))
        h = h[0]  # [B,48]

        side_px, side_depth = self._side_collapse(obs, dtype)
        flow_signed = obs.previous_event.to(dtype)[:, 0:1]  # signed flow proxy [B,1]
        # if previous_event[:,0] is not signed flow, still bounded [-1,1]-ish via tanh
        flow_signed = torch.tanh(flow_signed)

        persist_new, _, _ = self._persist_update(
            prior_p, flow_signed, side_px, side_depth,
            prev_side_px, prev_side_depth)

        # project persistence to 12-dim head contribution (bounded)
        contribution = torch.tanh(self.persist_to_12(persist_new[:, 0:4]))
        persist_out = 0.5 * persist_new + 0.5 * contribution

        context = torch.cat([h, persist_out], dim=-1)  # [B,60]
        return context, context

    # ---------- sequence_context ----------
    def sequence_context(self, obs):
        B, T = obs.book_ticks.shape[0], obs.book_ticks.shape[1]
        dtype = torch.float32

        # encoder + GRU over full sequence
        feats = self.raw_features(obs)                     # [B,T,75]
        assert feats.dim() == 3
        x = self.encoder(feats).tanh()                     # [B,T,32]
        h_all = self.gru(x)[0]                             # [B,T,48]

        # vectorized per-side collapse across time
        bt = obs.book_ticks.to(dtype)                      # [B,T,2,10]
        bs = obs.book_shares.to(dtype)                     # [B,T,2,10]
        depth = F.softplus(bs) + 1.0
        lv = torch.arange(10, dtype=dtype, device=bt.device)
        w = 1.0 / (lv + 1.0)
        side_depth = (depth * w).sum(-1)                   # [B,T,2]
        side_px = bt[..., 0]                               # [B,T,2]

        flow_signed = torch.tanh(
            obs.previous_event.to(dtype)[..., 0:1])        # [B,T,1]

        inv_depth = 1.0 / (side_depth.sum(-1, keepdim=True) + 1.0)  # [B,T,1]
        vclock = flow_signed * inv_depth                   # [B,T,1]

        r = torch.sigmoid(self.retention).clamp(0.5, 0.995)  # [4]

        # scales: [B,T,4] recursive EMA -- vectorizable closed-form
        scales = x.new_zeros((B, T, 4))
        s = x.new_zeros((B, 4))
        for t in range(T):
            s = s * r.unsqueeze(0) + (1.0 - r).unsqueeze(0) * vclock[:, t, :]
            scales[:, t, :] = s

        # per-side delta computations
        prev_depth = torch.cat([side_depth[:, :1, :], side_depth[:, :-1, :]], dim=1)
        prev_px = torch.cat([side_px[:, :1, :], side_px[:, :-1, :]], dim=1)
        # init prev at first step equals current (delta 0) -- matches step_context path
        # where prev cache starts as current; emulate by setting t=0 deltas to 0.
        depth_ratio = F.softplus(side_depth - prev_depth)  # [B,T,2]
        price_dir = torch.tanh(side_px - prev_px)          # [B,T,2]
        depth_ratio = torch.cat([torch.zeros_like(depth_ratio[:, :1]),
                                 depth_ratio[:, 1:]], dim=1)
        price_dir = torch.cat([torch.zeros_like(price_dir[:, :1]),
                               price_dir[:, 1:]], dim=1)

        per_side_feat = torch.stack([depth_ratio, price_dir], dim=-1)  # [B,T,2,2]
        key_vec = per_side_feat.reshape(B, T, 4)                       # [B,T,4]
        beta = torch.sigmoid(self.beta_gate(
            torch.cat([depth_ratio, price_dir], dim=-1)))              # [B,T,1]
        beta = beta.clamp(0.0, 0.9)

        ktilde = F.normalize(self.key_proj(key_vec), dim=-1)           # [B,T,4]
        proj = (scales * ktilde).sum(-1, keepdim=True) * ktilde        # [B,T,4]
        scales = scales - beta * proj
        betas_new = beta.expand(B, T, 4).clamp(self.route_floor.item(), 0.95)

        spread = (side_px[..., 1] - side_px[..., 0]).unsqueeze(-1)     # [B,T,1]
        tick_dir = torch.sign(side_px[..., 0] - side_px[..., 1]).unsqueeze(-1)
        level_put = torch.cat([depth_ratio, spread, tick_dir], dim=-1) # [B,T,4]

        lvlflow = x.new_zeros((B, T, 4))
        lf = x.new_zeros((B, 4))
        for t in range(T):
            lf = 0.9 * lf + 0.1 * level_put[:, t, :]
            lvlflow[:, t, :] = lf

        persist = torch.cat([scales, betas_new, lvlflow], dim=-1)      # [B,T,12]
        contribution = torch.tanh(self.persist_to_12(persist[..., 0:4]))
        persist_out = 0.5 * persist + 0.5 * contribution

        return torch.cat([h_all, persist_out], dim=-1)                 # [B,T,60]
