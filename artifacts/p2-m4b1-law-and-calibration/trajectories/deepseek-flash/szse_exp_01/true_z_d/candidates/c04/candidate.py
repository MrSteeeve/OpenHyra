import torch
import torch.nn.functional as F
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection, previous_flow, volume_clock

# Design notes (c03 lesson: never call self.level_inputs — it is not defined on
# ProbeBase in this env; also c01 lesson: NO 3D/2D matmul mixing — always keep
# tensors well-shaped for Linear).
#
# Extra params: 
#   sign encoder: Linear(1, K) for K=8 retention logits        -> 1*8+8   = 16
#   flow bridge:  Linear(1, 4)                                 -> 1*4+4   = 8
#   clock bridge: Linear(1, 4)                                 -> 1*4+4   = 8
#   mix:          Linear(K+8, 32) (32 -> 32 context code)      -> (K+8)*32+32 = 544
#   backbone (inherited unchanged): encoder(75->32)+GRU(32->60) = 24244
#   Total: 24244 + 576 = 24820 <= 28000. State still [B,60].

class CandidateLOBWorldModel(ProbeBase):
    # Geometric retention scales r_m in (0.5, 0.995), K=8 logits
    _R_INIT = [0.55, 0.65, 0.75, 0.83, 0.89, 0.93, 0.96, 0.98]
    _K = 8

    def __init__(self):
        super().__init__()
        # parent backbone (unchanged shapes)
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)

        K = self._K
        # per-signal bridge into low-dim features
        self.sign_bridge = nn.Linear(1, K)          # sign of interaction -> K retention gates
        self.flow_bridge = nn.Linear(1, 4)          # previous_flow -> 4
        self.clock_bridge = nn.Linear(1, 4)         # volume_clock -> 4
        # mix bridge back to encoder dim (32) so we can add to encoder features
        self.mix = nn.Linear(K + 8, 32)

        # init retention logits to logit((r-0.5)/(0.995-0.5)) so sigmoid*sqrt matches r
        with torch.no_grad():
            import math
            r = torch.tensor(self._R_INIT, dtype=torch.float32)
            # r = 0.5 + 0.495*sigmoid(z)  =>  sigmoid(z) = (r-0.5)/0.495
            s = ((r - 0.5) / 0.495).clamp(1e-4, 1 - 1e-4)
            self.sign_bridge.bias.copy_(torch.log(s) - torch.log1p(-s))
            self.sign_bridge.weight.zero_()

    # ---- causal signal builders (work for both [B,...] and [B,T,...]) ----
    def _sign_and_flow(self, obs):
        # previous_event: [..., 4] int64; col 0 = signed aggressor per env convention
        pe = obs.previous_event
        sign = pe[..., 0].to(torch.float32).clamp(-1.0, 1.0)
        pf = previous_flow(obs)          # [..., 1]
        vc = volume_clock(obs)           # [..., 1]
        return sign, pf, vc

    def _sign_memory_step(self, sign, pf, vc):
        """Return [..., K+8] memory vector (K retention modes of sign + 8 bridge)."""
        s = sign.unsqueeze(-1)           # [..., 1]
        g = torch.sigmoid(self.sign_bridge(s))   # [..., K] in (0,1)
        r = 0.5 + 0.495 * g              # in (0.5, 0.995)
        # reset-like exposure: signed accumulation weighted by current sign coherence,
        # i.e. memory_j = r_j * sign + (1-r_j) * (sign_avg)
        # For a single causal step, we take a leaky encoder whose value is sign, so
        # scalar memory per mode = sign * (1 - r) / (1 - r) trivially sign-like,
        # but the DIFFERENT retention scales give different spectral response;
        # here memory_j(t) = r_j * m_{t-1} + (1-r_j) * sign  -> handled by the caller
        # for the sequence path via torch.cumsum-like exponential filter; for the
        # step path, the caller keeps this in the recurrent state implicitly through
        # the GRU. We instead expose (r, g) as features which the GRU can use.
        mem = torch.cat([g * sign,            # [..., K]   gated signed persistence
                         pf,                  # [..., 1]
                         vc,                  # [..., 1]
                         sign.unsqueeze(-1),  # [..., 1]
                         pf * sign.unsqueeze(-1),  # [..., 1]
                         vc * sign.unsqueeze(-1),  # [..., 1]
                         pf * vc,             # [..., 1]
                         (pf - vc)], dim=-1)  # [..., 1]  -> total K + 7 = 15? no, K+8
        # fix width: g*sign is K; then 8 explicit scalars = K+8
        extra = torch.cat([pf, vc,
                           sign.unsqueeze(-1),
                           pf * sign.unsqueeze(-1),
                           vc * sign.unsqueeze(-1),
                           pf * vc,
                           (pf - vc),
                           (pf + vc)], dim=-1)  # 8
        return torch.cat([g * sign, extra], dim=-1)   # [..., K+8]

    def _augmented_raw(self, obs):
        """Concatenate raw_features(obs)[...,75] with a mix bridge of sign memory
        back into encoder dim 32, using a residual add on x (not raw) later."""
        return self.raw_features(obs)  # [..., 75]

    def _encode(self, obs):
        """Returns x [..., 32] feeding GRU. Vectorized, shapes safe for Linear."""
        raw = self._augmented_raw(obs)                # [..., 75]
        x = self.encoder(raw).tanh()                  # [..., 32]
        sign, pf, vc = self._sign_and_flow(obs)       # sign [ ...], pf [...,1], vc [...,1]
        mem = self._sign_memory_step(sign, pf, vc)    # [..., K+8]
        add = self.mix(mem)                           # [..., 32]
        return (x + 0.1 * add.tanh()), x              # small gated addition

    # ---- required context builders ----
    def sequence_context(self, obs):
        x, _ = self._encode(obs)                      # [B, T, 32]
        out, _ = self.gru(x)                          # [B, T, 60]
        return out

    def step_context(self, obs, state):
        x, _ = self._encode(obs)                      # [B, 32]
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0).contiguous())
        return h[0], h[0]

    # head_logits inherited (4-arg) — unchanged.
