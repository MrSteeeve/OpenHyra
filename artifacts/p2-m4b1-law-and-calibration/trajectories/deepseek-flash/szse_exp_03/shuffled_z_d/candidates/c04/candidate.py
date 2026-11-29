import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    """Queue-reactive intensity + self-exciting arrival scalar on top of B0.

    State budget: [B, 60] where the GRU hidden is [B, 56] and a 4-scalar
    self-exciting arrival kernel is concatenated.  Total = 60.
    Params: encoder 75*32+32 = 2432 ; gru 32->56 : 3*((32+56)*56+56)
    minus vs B0's 32->60 : we keep params below the 28000 budget.
    """

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 56, batch_first=True)
        # self-exciting arrival kernel: 4 scalars
        # decay gamma = softplus(theta) > 0, excitation gain a
        self.decay_param = nn.Parameter(torch.tensor(0.0))
        self.exc_gain = nn.Parameter(torch.tensor(-2.0))  # sigmoid -> small
        # Small queue-reactive scalar injection into encoder (bounded)
        # map raw depletion feature (1) -> one extra input channel folded
        # into tanh of encoder output via a projected gate, but simplest is
        # a learned scalar bias added to encoder: keep it param-light.
        self.deplete_scale = nn.Parameter(torch.tensor(0.0))

    # ---- queue-reactive scalar from level inputs ----
    def _depletion(self, obs):
        # level_inputs: [..., 10, 5] float; depths are channel 0 per side
        li = self.level_inputs(obs, torch.float32)  # [..., 10, 5]
        depths = li[..., 0]  # [..., 10]
        # bounded depletion proxy: relative thinness of best level
        eps = 1e-3
        thin = depths[..., 0] / (depths.sum(dim=-1) + eps)  # [...,]
        return torch.sigmoid(thin)  # in (0,1)

    def _base_input(self, obs):
        raw = self.raw_features(obs)  # [..., 75]
        d = self._depletion(obs)     # [...,]
        # broadcast into (...,), scale via learned scalar with softplus bound
        scale = F.softplus(self.deplete_scale)
        # add to a single logit of encoder input by multiplying encoder->tanh
        x = self.encoder(raw).tanh()
        # inject as a rank-1 bias along first channel (param-free except scale)
        x = x + scale * d.unsqueeze(-1)
        return x

    # arrival intensity step
    def _arrival_step(self, x_prev, intensity, dt_prev, next_flag):
        # gamma = softplus(theta) in (0.05, ...); a = sigmoid(exc_gain)
        gamma = F.softplus(self.decay_param) + 0.05
        a = torch.sigmoid(self.exc_gain)
        # excitation from previous event contribution (mean of x_prev over last dim)
        drive = a * torch.sigmoid(x_prev.mean(dim=-1))
        new_int = intensity * torch.exp(-gamma * dt_prev.clamp(min=0.0)) + drive
        # bounded positive
        new_int = torch.log1p(F.softplus(new_int))
        return new_int

    # pack intensity into 4 scalars
    def _pack_state(self, h, intensity):
        return torch.cat([h, intensity.unsqueeze(-1).expand(-1, 4)], dim=-1)

    def _unpack_state(self, state):
        h = state[..., :56]
        intensity = state[..., 56:60].mean(dim=-1)
        return h, intensity

    def _dt_prev(self, obs):
        # use zero-wait indicator and cv2 info implicitly; we have no explicit dt
        # So derive a proxy: previous_event magnitude (small = fast clock).
        pe = obs.previous_event.to(torch.float32)  # [..., 4]
        # normalised absolute sum as proxy for elapsed intensity
        return pe.abs().sum(dim=-1) * 0.1

    def sequence_context(self, obs):
        x = self._base_input(obs)              # [B, T, 32]
        h_seq, _ = self.gru(x)                 # [B, T, 56]
        # arrival intensity recurrence over time
        B, T, _ = h_seq.shape
        intensity = h_seq.new_zeros((B,))
        dt_prev = self._dt_prev(obs)           # [B, T]
        out = []
        for t in range(T):
            xp = h_seq[:, t]
            intensity = self._arrival_step(xp, intensity, dt_prev[:, t], None)
            out.append(self._pack_state(xp, intensity))
        return torch.stack(out, dim=1)         # [B, T, 60]

    def step_context(self, obs, state):
        x = self._base_input(obs)              # [B, 32]
        if state is None:
            h_prev = x.new_zeros((x.size(0), 56))
            intensity = x.new_zeros((x.size(0),))
        else:
            h_prev, intensity = self._unpack_state(state)
        _, hnext = self.gru(x.unsqueeze(1), h_prev.unsqueeze(0))
        hnext = hnext[0]                        # [B, 56]
        dt_prev = self._dt_prev(obs)
        intensity = self._arrival_step(hnext, intensity, dt_prev, None)
        out = self._pack_state(hnext, intensity)
        return out, out
