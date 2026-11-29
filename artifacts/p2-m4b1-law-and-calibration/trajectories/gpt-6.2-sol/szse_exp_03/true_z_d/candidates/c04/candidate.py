import torch
from torch import nn
import torch.nn.functional as F

from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 54, batch_first=True)
        self.mark_projection = nn.Linear(32, 6)
        self.register_buffer(
            "retention",
            torch.tensor([0.50, 0.68, 0.80, 0.88, 0.94, 0.97]),
        )

    def _encode(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        marks = self.mark_projection(x).sigmoid()
        r = self.retention.to(dtype=marks.dtype)
        return x, marks * (1.0 - r), r

    def sequence_context(self, obs):
        x, drive, r = self._encode(obs)
        h = self.gru(x)[0]

        # Conv1d uses cross-correlation: the newest drive gets weight one.
        length = drive.size(1)
        lag = torch.arange(
            length - 1, -1, -1, device=drive.device, dtype=torch.int64
        )
        kernel = r[:, None].pow(lag[None, :]).unsqueeze(1)
        padded = F.pad(drive.transpose(1, 2), (length - 1, 0))
        excitation = F.conv1d(padded, kernel, groups=6).transpose(1, 2)
        return torch.cat((h, torch.log1p(excitation)), dim=-1)

    def step_context(self, obs, state):
        x, drive, r = self._encode(obs)
        if state is None:
            state = x.new_zeros((x.size(0), 60))

        h_prev = state[:, :54].contiguous().unsqueeze(0)
        _, h_next = self.gru(x.unsqueeze(1), h_prev)
        h = h_next[0]
        excitation = r * state[:, 54:] + drive
        context = torch.cat((h, torch.log1p(excitation)), dim=-1)
        next_state = torch.cat((h, excitation), dim=-1)
        return context, next_state
