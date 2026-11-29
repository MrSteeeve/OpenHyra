import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection, previous_flow, volume_clock


class CandidateLOBWorldModel(ProbeBase):
    """B0 + multiscale directional persistence (C03) fed into the GRU input.

    Parent: encoder(75->32), GRU(32->60). This variant only widens the GRU
    input by concatenating a small bank of geometric persistence features
    derived from previous_flow and volume_clock. No extra recurrent state is
    added; state stays [B, 60]/[B, 1, 60].
    """

    RETENTIONS = (0.55, 0.80, 0.93, 0.985)  # inside (0.5, 0.995)
    PERSIST_DIM = len(RETENTIONS)

    def __init__(self):
        super().__init__()
        # Parent-projection width kept identical to parent (32) so inherited heads align.
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32 + self.PERSIST_DIM, 60, batch_first=True)
        # Volume clock scaler: bounded scalar multiplier for feature clocking.
        # Learned per t in (0,1) via sigmoid; init 0.5 -> soft gain on vol clock.
        self.vol_gain = nn.Parameter(torch.full((self.PERSIST_DIM,), 0.0))

    @torch.no_grad()
    def _persistence_features(self, obs):
        # previous_flow: [..., 1]; volume_clock: [..., 1]
        s = previous_flow(obs).to(torch.float32)                     # [..., 1]
        v = volume_clock(obs).to(torch.float32)                      # [..., 1]
        # Bounded volume clock in (0, 1): soft normalization (no future stats).
        vc = torch.sigmoid(v)                                        # [..., 1]
        out_dims = []
        for r in self.RETENTIONS:
            # Emit s clipped to [-1,1] * clock. Effective retention = r * vc.
            out_dims.append(torch.clamp(s, -1.0, 1.0) * (r * vc))
        feats = torch.cat(out_dims, dim=-1)                          # [..., D]
        gain = torch.sigmoid(self.vol_gain)                          # [D]
        return feats * gain

    def _encode(self, obs):
        raw = self.raw_features(obs)                                 # [..., 75]
        base = self.encoder(raw).tanh()                              # [..., 32]
        pers = self._persistence_features(obs)                       # [..., D]
        return torch.cat([base, pers], dim=-1)                       # [..., 32+D]

    def sequence_context(self, obs):
        x = self._encode(obs)                                        # [B, T, 32+D]
        return self.gru(x)[0]                                        # [B, T, 60]

    def step_context(self, obs, state):
        x = self._encode(obs)                                        # [B, 32+D]
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        return h[0], h[0]
