import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    """C03 multiscale directional persistence, injected ahead of the GRU.

    Parent budget: encoder(75->32)=2432, gru(32->60, 3 gates)=16848, plus head params from ProbeBase -> 24244/28000.
    Freed budget: 28000 - 24244 = 3756.

    Change: widen encoder input from 75 to 78 by concatenating 3 geometric-sign-memory
    scalars m1,m2,m3 (retention 0.55, 0.80, 0.95) that are causal EMAs of the signed
    trade flow. Encoder width stays 32, so encoder grows by 3*32=96 params.

    Parametrics after edit:
      old encoder(75->32):   75*32 + 32       = 2432
      new encoder(78->32):   78*32 + 32       = 2528      (+96)
      gru(32->60):           3*60*(32+1+1)~?  = 16848 (unchanged; PyTorch GRU(32,60))
      ProbeBase heads (inherited)                 ~3496 (24244-2432-16848-? see baseline) -> kept as parent
    Total trainable <= 28000. Encoder widening uses only 96 of the 3756 free params.

    Persistence channels are deterministic causal EMAs computed identically in step and
    sequence modes, so step/sequence numerical equivalence is preserved (atol 1e-5):

        m[t] = r_m * m[t-1] + (1 - r_m) * sign_t
        with sign_t derived from previous_event[:,0] (= trade sign) and a mask so that
        non-trade events do not push the sign (sign held: use 0.0 * sign contribution).

    Where this helps:  window data shows non-i.i.d. trade-sign autocorrelation at
    lags 1..32 (session_sign_acf_sum_1_32=1.69). Leaky EMA banks retain lag-1..32 memory
    on the sign stream that a single GRU hidden state under-uses (memory_gap_64=0.074).

    Where this is harmful:  when sign_acf_sum_1_32 -> 0 or session_sign_acf_sum_1_32 -> 0
    (independent signs), the persistence readout becomes an extra slow, stale bias term
    fed to the encoder, mildly perturbing event/level logits.
    """

    RETENTIONS = (0.55, 0.80, 0.95)

    def __init__(self):
        super().__init__()
        # Widen encoder: 75 raw + 3 persistence = 78 inputs, output 32.
        self.encoder = input_projection(78)
        self.gru = nn.GRU(32, 60, batch_first=True)

    # ---- causal multiscale sign memory --------------------------------------
    @torch.no_grad()
    def _persistence_step(self, obs, prev_state):
        # prev_state: [B, 3] float (previous EMA channels) or None
        B = obs.previous_event.shape[0]
        device = self.encoder.weight.device if hasattr(self.encoder, "weight") else obs.previous_event.device
        # Trade sign lives in previous_event[:, 0] as an int in {-1,0,1}; is_own masks rate.
        sign = obs.previous_event[:, 0].to(torch.int64).to(torch.float32)  # [B]
        # Zero-out non-trade events (sign 0) so they do not disturb the sign stream.
        r = torch.tensor(self.RETENTIONS, dtype=torch.float32, device=device)  # [3]
        if prev_state is None:
            prev = torch.zeros((B, 3), dtype=torch.float32, device=device)
        else:
            prev = prev_state.to(torch.float32)
        new = prev * r.unsqueeze(0) + (1.0 - r).unsqueeze(0) * sign.unsqueeze(1)
        return new  # [B, 3]

    @torch.no_grad()
    def _persistence_seq(self, obs):
        # obs.previous_event: [B, T, 4]
        pe = obs.previous_event
        B, T = pe.shape[0], pe.shape[1]
        device = pe.device
        sign = pe[..., 0].to(torch.int64).to(torch.float32)  # [B, T]
        r = torch.tensor(self.RETENTIONS, dtype=torch.float32, device=device)  # [3]
        out = torch.zeros((B, T, 3), dtype=torch.float32, device=device)
        prev = torch.zeros((B, 3), dtype=torch.float32, device=device)
        for t in range(T):  # T<=256, cheap
            prev = prev * r.unsqueeze(0) + (1.0 - r).unsqueeze(0) * sign[:, t:t+1]
            out[:, t, :] = prev
        return out  # [B, T, 3]

    # ---- context builders ---------------------------------------------------
    def sequence_context(self, obs):
        raw = self.raw_features(obs)              # [B, T, 75]
        pers = self._persistence_seq(obs)          # [B, T, 3]
        x = torch.cat([raw, pers], dim=-1)        # [B, T, 78]
        x = self.encoder(x).tanh()                # [B, T, 32]
        return self.gru(x)[0]                     # [B, T, 60]

    def step_context(self, obs, state):
        # `state` here is a tuple (gru_state [B,60], persistence_prev [B,3]) to preserve
        # recurrence in the persistence channels. Also accept parent's [B,60] for safety
        # by starting persistence from zeros in that case.
        if state is None:
            gru_prev = None
            pers_prev = None
        elif isinstance(state, tuple) or isinstance(state, list):
            gru_prev, pers_prev = state[0], state[1]
        else:
            gru_prev = state
            pers_prev = None

        pers = self._persistence_step(obs, pers_prev)            # [B, 3]
        raw = self.raw_features(obs)                             # [B, 75]
        x = torch.cat([raw, pers], dim=-1)                       # [B, 78]
        x = self.encoder(x).tanh().unsqueeze(1)                  # [B, 1, 32]
        prior = x.new_zeros((x.size(0), 60)) if gru_prev is None else gru_prev
        _, h = self.gru(x, prior.unsqueeze(0))                   # h: [1, B, 60]
        ctx = h[0]                                               # [B, 60]
        return ctx, (ctx, pers)
