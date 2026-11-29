import torch
from torch import nn

from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)

        # Two decay banks, each with a separate mark/book-conditioned response.
        self.excitation = nn.Linear(35, 32)
        self.excitation_readout = nn.Linear(32, 60, bias=False)
        nn.init.normal_(self.excitation_readout.weight, std=0.01)
        self.log_decay = nn.Parameter(torch.tensor([-2.0, 0.0]))

    def _encode(self, obs):
        return self.encoder(self.raw_features(obs)).tanh()

    def _readout(self, obs, x, h):
        event = obs.previous_event.to(dtype=x.dtype)
        # Last previous-event field is elapsed wait; the other fields are marks.
        wait = event[..., 3:4].clamp_min(0).log1p()
        marks = event[..., :3]
        marks = marks.sign() * marks.abs().log1p()
        marks = marks.tanh()

        rate = torch.nn.functional.softplus(self.log_decay).to(dtype=x.dtype)
        decay = torch.exp(-wait * rate)
        strength = self.excitation(torch.cat((x, marks), dim=-1)).sigmoid()
        strength = strength.unflatten(-1, (2, 16))
        excitation = (strength * decay.unsqueeze(-1)).flatten(-2)
        gain = 0.25 * self.excitation_readout(excitation).tanh()
        return h * (1.0 + gain)

    def sequence_context(self, obs):
        x = self._encode(obs)
        h, _ = self.gru(x)
        return self._readout(obs, x, h)

    def step_context(self, obs, state):
        x = self._encode(obs)
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        next_state = h[0]
        return self._readout(obs, x, next_state), next_state
