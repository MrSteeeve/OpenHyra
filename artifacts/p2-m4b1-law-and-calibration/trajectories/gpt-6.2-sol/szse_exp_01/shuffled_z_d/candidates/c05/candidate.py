from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)

        # 1,800 + 96 + 768 = 2,664 added parameters; 26,908 total.
        # The only recurrent state remains the 60-scalar GRU hidden state.
        self.observation_factors = nn.Linear(75, 24, bias=False)
        self.event_factors = nn.Linear(4, 24, bias=False)
        self.interaction_readout = nn.Linear(24, 32, bias=False)
        nn.init.zeros_(self.interaction_readout.weight)

    def _encode(self, obs):
        raw = self.raw_features(obs)
        event = obs.previous_event.to(dtype=raw.dtype)
        event = event.sign() * event.abs().log1p()

        observation_factors = self.observation_factors(raw).tanh()
        event_factors = self.event_factors(event).tanh()
        interaction = self.interaction_readout(
            observation_factors * event_factors
        )
        return (self.encoder(raw) + interaction).tanh()

    def sequence_context(self, obs):
        return self.gru(self._encode(obs))[0]

    def step_context(self, obs, state):
        x = self._encode(obs)
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        context = h[0]
        return context, context
