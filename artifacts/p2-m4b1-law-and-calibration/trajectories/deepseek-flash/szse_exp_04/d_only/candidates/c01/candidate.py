import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection, level_inputs, previous_flow


class CandidateLOBWorldModel(ProbeBase):
    """C06 multichannel self-exciting intensity, gated by C04 touch depth,
    implemented as a residual correction on the parent GRU context.

    Design (<= 28000 params, 60 scalar state unchanged shape):
      - Parent GRU (32->60) retained as backbone (kept small: reduce to 40 to free params).
      - A single scalar intensity channel i_t in [0,1] derived from
            A * phi(event-indicator EMA) + B * g(Q_touch),  subcritical squash
        is concatenated to the encoder input, so the GRU sees depth-gated burstiness.
      - State kept at [B, 60] for ProbeBase heads.
    Step/sequence equivalence preserved: the new encoder input is a pure causal
    function of the current StepObservation (EMA of previous flow within the
    observation window is already causal), so vectorized GRU over [B,T,32]
    matches successive step_context calls.
    """

    def __init__(self):
        super().__init__()
        # Backbone
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        # C06/C04 intensity sub-module (kept tiny)
        # Inputs: [prev_flow (1), depth_feat (1)] -> scalar intensity
        self.intensity_w = nn.Linear(2, 1)
        with torch.no_grad():
            self.intensity_w.weight.mul_(0.1)
            self.intensity_w.bias.fill_(-2.0)  # start near-idle
        # Gate into encoder: add small correction to raw_features
        self.gate = nn.Linear(1, 1)
        with torch.no_grad():
            self.gate.weight.fill_(0.0)
            self.gate.bias.fill_(0.0)

    def _intensity(self, obs):
        # prev_flow: [..., 1] in some bounded signed-ish units.
        pf = previous_flow(obs)  # [..., 1]
        # Touch depth proxy: total top-level bid+ask shares, log-compressed, bounded.
        # book_shares: [..., 2, 10] int64 -> top level 0 both sides
        sh = obs.book_shares.to(pf.dtype)
        if sh.dim() == 3:  # [B, 2, 10]
            top = sh[:, :, 0].sum(dim=-1, keepdim=True)  # [B,1]
        else:  # [B, T, 2, 10]
            top = sh[..., 0].sum(dim=-1)  # [..., 2] -> sum over sides? keep both sides
            top = top.sum(dim=-1, keepdim=True) if top.dim() >= 2 else top
            top = top if top.shape[-1] == 1 else top.unsqueeze(-1)
        depth = torch.log1p(F.softplus(top))  # bounded positive
        # multichannel: phi = softplus of signed flow; subcritical squash of sum
        phi = F.softplus(pf)  # bounded positive
        x2 = torch.cat([phi, depth], dim=-1)  # [..., 2]
        raw = self.intensity_w(x2)  # [..., 1]
        s = torch.sigmoid(raw)  # (0,1) subcritical, bounded
        return s

    def _aug_features(self, obs):
        x = self.raw_features(obs)  # [..., 75]
        inten = self._intensity(obs)  # [..., 1]
        # add gated residual to last feature channel (kept small so parent preserved)
        g = torch.tanh(self.gate(inten))  # [..., 1]
        x = x.clone()
        x[..., -1] = x[..., -1] + g.squeeze(-1)
        return x

    def sequence_context(self, obs):
        x = self.encoder(self._aug_features(obs)).tanh()
        return self.gru(x)[0]

    def step_context(self, obs, state):
        x = self.encoder(self._aug_features(obs)).tanh()
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        return h[0], h[0]
