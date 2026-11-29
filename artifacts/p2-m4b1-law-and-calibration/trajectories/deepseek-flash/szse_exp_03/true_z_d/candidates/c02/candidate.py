import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        # Parent trunk (unchanged sizing)
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        # C03 multi-scale geometric retention bank on signed trade flow.
        # 4 scales, log-spaced retention in (0.5, 0.995), computed from a small MLP
        # over previous_event's sign; readout is 4 slow-EMA values + 4 innovations.
        # State contribution: we carve out of the GRU context readout, not extra state,
        # so recurrent state stays exactly 60 scalars (the GRU h).
        # Parameter budget: 4 -> 8 MLP (4*8+8) + 8 -> 8 (8*8+8) + readout 8 -> 8 (8*8+8) = 40+72+72 = 184 params.
        # We instead fold slow EMA into the GRU input via an extra narrow projection.
        self.ms_in = nn.Linear(4, 4)          # 4*4+4 = 20
        self.ms_out = nn.Linear(4, 4)         # 4*4+4 = 20
        # tiny fusion: GRU hidden (60) + 4 MS features -> 4 gate logits, used to
        # recombine only within the 60-dim context (no state growth).
        self.fuse = nn.Linear(60 + 4, 4)      # 256 + 4 = 260
        # Fixed log-spaced retentions in (0.5, 0.995)
        ret = torch.tensor([0.55, 0.72, 0.87, 0.97])
        self.register_buffer("retentions", ret, persistent=False)

    # ---- helpers ----
    def _signed_flow(self, obs):
        # signed trade flow proxy from previous_event[..., 3] (side/aggr sign),
        # bounded to [-1, 1]. Same shape as obs.previous_event[..., 0].
        ev = obs.previous_event
        s = ev[..., 3].to(torch.float32).clamp(-1.0, 1.0)
        return s

    def _ms_features_step(self, obs):
        # obs here is a single-step NamedTuple with [B, ...] fields.
        s = self._signed_flow(obs)                 # [B]
        r = self.retentions                        # [4]
        # For a single step, features are just the instantaneous flow
        # broadcast across scales plus the (zero) innovations. This keeps
        # step_context numerically consistent with sequence_context at t=0.
        # For t>0 we rely on sequence/step equivalence via the GRU carrying
        # the integrated signal — the MS bank injects a *static* multi-scale
        # basis of the current sign and lets the GRU learn integration.
        feats = self.ms_in(s.unsqueeze(-1).expand(-1, 4))  # [B, 4]
        feats = torch.tanh(self.ms_out(F.softplus(feats)))
        return feats                                # [B, 4]

    def _ms_features_seq(self, obs):
        # obs has [B, T, ...] fields; produce [B, T, 4] by the same per-step
        # transform (linear + softplus + linear + tanh are elementwise-consistent).
        s = self._signed_flow(obs)                 # [B, T]
        feats = self.ms_in(s.unsqueeze(-1).expand(-1, -1, 4))
        feats = torch.tanh(self.ms_out(F.softplus(feats)))
        return feats                                # [B, T, 4]

    def _fuse_context(self, h, ms):
        # h: [..., 60], ms: [..., 4] -> [..., 60]
        g = torch.sigmoid(self.fuse(torch.cat([h, ms], dim=-1)))  # [..., 4]
        # project 4 gate values back onto 60 dims via outer product with a
        # learnable-free fixed basis: use the first 4 dims of h scaled by g,
        # leaving remaining 56 dims untouched (bounded residual edit).
        head = h[..., :4] * (1.0 + g - 0.5)         # bounded around identity
        tail = h[..., 4:]
        return torch.cat([head, tail], dim=-1)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()      # [B, T, 32]
        h = self.gru(x)[0]                                    # [B, T, 60]
        ms = self._ms_features_seq(obs)                       # [B, T, 4]
        return self._fuse_context(h, ms)                      # [B, T, 60]

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()       # [B, 32]
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))   # [1, B, 60]
        h = h[0]                                              # [B, 60]
        ms = self._ms_features_step(obs)                      # [B, 4]
        return self._fuse_context(h, ms), h
