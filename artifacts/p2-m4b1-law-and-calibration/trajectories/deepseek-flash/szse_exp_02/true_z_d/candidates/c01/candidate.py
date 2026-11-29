from torch import nn
import torch.nn.functional as F


class CandidateLOBWorldModel(ProbeBase):
    """B0 + C03 bank of exponentially-retained signed-flow/event moments fed as extra
    input channels. The GRU width stays at 60 so state budget and vectorization match
    step_context exactly. Adds only a small amount of new params to the encoder.

    Changes:
      * encoder in_dim grows from 75 to 75 + K*memory channels.
      * The extra channels are causal decayed moments of previous_event (signed
        event type) and is_own, computed vectorized both in sequence (over T) and in
        step (single event) form so step/sequence are numerically equivalent.
    """

    K = 4  # number of retention scales
    RETENTIONS = (0.60, 0.80, 0.92, 0.98)

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(75 + 2 * self.K)  # signed + flow channels
        self.gru = nn.GRU(75 + 2 * self.K, 60, batch_first=True)

    # ---- causal decayed memory as extra input channels (not state) ----
    def _memory_features(self, prev_event, is_own, prev_mem=None):
        # prev_event: [..., 4] int64 ; is_own: [...] bool ; prev_mem: [..., 2K] or None
        # Signed event direction: previous_event[:,0] encodes event type <2 = add/cancel;
        # trades typically carry an aggressor sign in one of the event columns.
        pe = prev_event.to(dtype=is_own.dtype if is_own.dtype.is_floating_point else is_own.dtype)
        # Use columns 0 and 1 (event type + aggressor side) as a signed scalar.
        signed = pe[..., 0] * pe[..., 1] if pe.shape[-1] >= 2 else pe[..., 0]
        # Normalize magnitude to a bounded signal; keep sign.
        signed = signed.sign() * (signed.abs().clamp(max=3.0) / 3.0)
        own = is_own.to(signed.dtype) if is_own.dtype != signed.dtype else is_own.to(signed.dtype)
        return signed, own

    def sequence_context(self, obs):
        rf = self.raw_features(obs)                      # [B,T,75]
        prev_event = obs.previous_event                  # [B,T,4]
        is_own = obs.is_own                              # [B,T]
        signed, own = self._memory_features(prev_event, is_own)  # [B,T]

        B, T = signed.shape
        mem = signed.new_zeros((B, 2 * self.K))
        outs = []
        for t in range(T):
            # decayed moment per scale for signed and own channels
            s = signed[:, t]
            w = own[:, t]
            new_mem = mem.clone()
            for k, r in enumerate(self.RETENTIONS):
                new_mem[:, k] = r * mem[:, k] + (1.0 - r) * s
                new_mem[:, self.K + k] = r * mem[:, self.K + k] + (1.0 - r) * w
            mem = new_mem
            outs.append(mem)
        mem_seq = torch.stack(outs, dim=1)               # [B,T,2K]

        x = torch.cat([rf, mem_seq], dim=-1)             # [B,T,75+2K]
        h = self.encoder(x).tanh()
        return self.gru(h)[0]

    def step_context(self, obs, state):
        rf = self.raw_features(obs)                      # [B,75]
        prev_event = obs.previous_event                  # [B,4]
        is_own = obs.is_own                              # [B]
        signed, own = self._memory_features(prev_event, is_own)  # [B]

        if state is None:
            prior_h = rf.new_zeros((rf.size(0), 60))
            mem = rf.new_zeros((rf.size(0), 2 * self.K))
        else:
            prior_h, mem = state[0], state[1]

        new_mem = mem.clone()
        for k, r in enumerate(self.RETENTIONS):
            new_mem[:, k] = r * mem[:, k] + (1.0 - r) * signed
            new_mem[:, self.K + k] = r * mem[:, self.K + k] + (1.0 - r) * own

        x = torch.cat([rf, new_mem], dim=-1)             # [B,75+2K]
        h = self.encoder(x).tanh()
        _, hnew = self.gru(h.unsqueeze(1), prior_h.unsqueeze(0))
        h0 = hnew[0]
        return h0, (h0, new_mem)
