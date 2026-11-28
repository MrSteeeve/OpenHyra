import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.baseline = nn.GRUCell(32, 30)
        self.innovation = nn.Linear(62, 30)
        self.log_rate = nn.Parameter(torch.zeros(30))
        self.depth_gain = nn.Parameter(torch.zeros(30))

    def _inputs(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        q = obs.book_shares.to(dtype=x.dtype).clamp(0, 1e8)
        near = q[..., 0] + 0.5 * q[..., 1]
        # Use the thinner side; map depth to a bounded scarcity signal.
        scarcity = 1.0 / (1.0 + near.amin(dim=-1).log1p())
        return x, scarcity

    def _advance(self, x, scarcity, state):
        if state is None:
            state = x.new_zeros((x.size(0), 60))
        slow, fast = state.split(30, dim=-1)
        drive = self.innovation(torch.cat((x, slow), dim=-1)).tanh()
        # A bounded, positive gain makes fast updates stronger at low depth.
        gain = 2.0 * self.depth_gain.sigmoid()
        rate = 0.05 + torch.nn.functional.softplus(
            self.log_rate + scarcity.unsqueeze(-1) * gain
        )
        weight = -torch.expm1(-rate)
        fast = fast + weight * (drive - fast)
        proposal = self.baseline(x, slow)
        slow = slow + 0.1 * (proposal - slow)
        return torch.cat((slow + fast, slow), dim=-1), torch.cat(
            (slow, fast), dim=-1
        )

    def step_context(self, obs, state):
        x, scarcity = self._inputs(obs)
        return self._advance(x, scarcity, state)

    def sequence_context(self, obs):
        x, scarcity = self._inputs(obs)
        if x.size(1) == 0:
            return x.new_empty((x.size(0), 0, 60))
        state = None
        contexts = []
        for xt, st in zip(x.unbind(dim=1), scarcity.unbind(dim=1)):
            context, state = self._advance(xt, st, state)
            contexts.append(context)
        return torch.stack(contexts, dim=1)
