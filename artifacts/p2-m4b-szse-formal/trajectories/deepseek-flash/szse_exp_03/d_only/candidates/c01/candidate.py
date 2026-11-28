from torch import nn, sigmoid, softplus
import torch
from stochopia.neural.probe_features import ProbeBase, input_projection, previous_flow

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(52, 60, batch_first=True)
        # self-excitation decay rate (positive)
        self.decay = nn.Parameter(torch.tensor(0.5))
        self.exc_proj = nn.Linear(4, 20)
        self.exc_gain = nn.Parameter(torch.zeros(20))

    def _aux(self, obs, dt, prev_aux):
        # previous_event [B,4]: signed event coords; is_own [B]
        ev = obs.previous_event
        own = obs.is_own
        b = ev.size(0)
        # decay previous excitation (per-side, both sides)
        gamma = softplus(self.decay) * dt.reshape(b, 1).clamp(min=0.0)
        keep = torch.exp(-gamma)  # [B,1]
        # excitation input from previous event (signed flow proxy)
        flow = previous_flow(obs) if False else ev  # [B,4] use previous_event directly
        drive = self.exc_proj(flow).tanh() * (1.0 + 0.0*own.reshape(b,1))
        gate = sigmoid(self.exc_gain).reshape(1,-1)
        new_aux = prev_aux * keep + gate * drive
        return new_aux

    def sequence_context(self, obs):
        B, T = obs.is_own.shape
        feat = self.raw_features(obs)  # [B,T,75]
        x = self.encoder(feat).tanh()  # [B,T,32]
        dt = torch.zeros((B, T), dtype=feat.dtype)
        dt[:, 1:] = 1.0  # uniform unit clock (raw_features lack explicit dt stream)
        aux = x.new_zeros((B, 20))
        aux_seq = []
        for t in range(T):
            sub = type(obs)(
                book_ticks=obs.book_ticks[:, t],
                book_shares=obs.book_shares[:, t],
                previous_event=obs.previous_event[:, t],
                is_own=obs.is_own[:, t],
            ) if hasattr(obs, 'book_ticks') else obs
            # build per-step obs by slicing
            step_obs = _SliceObs(obs, t)
            aux = self._aux(step_obs, dt[:, t], aux)
            aux_seq.append(aux)
        aux_t = torch.stack(aux_seq, dim=1)  # [B,T,20]
        xin = torch.cat([x, aux_t], dim=-1)
        return self.gru(xin)[0]

    def step_context(self, obs, state):
        feat = self.raw_features(obs)
        x = self.encoder(feat).tanh()
        prior_aux = x.new_zeros((x.size(0), 20)) if state is None else state
        dt = torch.zeros((x.size(0),), dtype=feat.dtype)
        aux = self._aux(obs, dt, prior_aux)
        xin = torch.cat([x, aux], dim=-1).unsqueeze(1)
        prior_h = x.new_zeros((1, x.size(0), 60))
        _, h = self.gru(xin, prior_h)
        return h[0], aux


class _SliceObs:
    def __init__(self, obs, t):
        self._o = obs
        self._t = t
        self.book_ticks = obs.book_ticks[:, t]
        self.book_shares = obs.book_shares[:, t]
        self.previous_event = obs.previous_event[:, t]
        self.is_own = obs.is_own[:, t]
    def __getattr__(self, k):
        return getattr(self._o, k)
