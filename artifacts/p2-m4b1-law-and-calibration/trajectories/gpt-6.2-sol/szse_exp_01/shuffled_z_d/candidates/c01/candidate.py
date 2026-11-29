import torch
from torch import nn
from torch.nn import functional as F

from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    """48 GRU scalars + 4 prior three-channel marks = 60 state scalars."""

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 48, batch_first=True)
        self.mark_encoder = nn.Linear(4, 3)
        self.decay_logit = nn.Parameter(torch.tensor([-1.0, 0.0, 1.0]))
        self.mix_logits = nn.Parameter(2.0 * torch.eye(3))
        self.history_projection = nn.Linear(3, 32, bias=False)
        self.readout = nn.Linear(51, 60)
        self.register_buffer("lags", torch.arange(5, dtype=torch.int64))

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs))
        event = obs.previous_event.to(dtype=x.dtype)
        event = event.sign() * event.abs().log1p()
        marks = self.mark_encoder(event).sigmoid()
        return x, marks

    def _excitation(self, windows):
        # windows: [..., 3, 5], ordered oldest to newest.
        retention = 0.05 + 0.90 * self.decay_logit.sigmoid()
        weights = retention[:, None].pow(self.lags.flip(0))
        weights = weights / weights.sum(dim=-1, keepdim=True)
        filtered = (windows * weights).sum(dim=-1)
        # Row-stochastic mixing keeps each feature bounded in [0, 1].
        return F.linear(filtered, self.mix_logits.softmax(dim=-1))

    def _gru_input(self, x, excitation):
        return (x + self.history_projection(excitation)).tanh()

    def sequence_context(self, obs):
        x, marks = self._inputs(obs)
        # Zero prehistory, matching step_context(..., None).
        windows = F.pad(marks, (0, 0, 4, 0)).unfold(1, 5, 1)
        excitation = self._excitation(windows)
        hidden, _ = self.gru(self._gru_input(x, excitation))
        return self.readout(torch.cat((hidden, excitation), dim=-1))

    def step_context(self, obs, state):
        x, marks = self._inputs(obs)
        if state is None:
            prior = x.new_zeros((x.size(0), 48))
            history = marks.new_zeros((marks.size(0), 4, 3))
        else:
            prior, history = state

        window = torch.cat((history, marks.unsqueeze(1)), dim=1)
        excitation = self._excitation(window.transpose(1, 2))
        _, hidden = self.gru(
            self._gru_input(x, excitation).unsqueeze(1), prior.unsqueeze(0)
        )
        hidden = hidden[0]
        context = self.readout(torch.cat((hidden, excitation), dim=-1))
        return context, (hidden, window[:, 1:, :].contiguous())
