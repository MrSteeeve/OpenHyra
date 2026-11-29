import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    """B0 + causal geometric trade-sign memory feeding the GRU.

    Adds a small bank of exponentially-decayed signed-flow accumulators
    (retention r in (0.5, 0.995)) computed by an associative scan so that
    step_context and sequence_context are numerically identical:
        m_k[t] = r_k * m_k[t-1] + s[t]
    where s[t] = sign of the visible prior event (previous_event[:, 0]).
    These extra channels are concatenated to the 75-d raw features before
    the existing input_projection, so the GRU (and hence the inherited
    4-head decoder over 60-d context) sees finite-lag directional memory.
    """

    R = (0.95, 0.85, 0.70)  # three retention scales inside (0.5, 0.995)

    def __init__(self):
        super().__init__()
        self.n_mem = len(self.R)
        self.encoder = input_projection(32 + self.n_mem)
        self.gru = nn.GRU(32 + self.n_mem, 60, batch_first=True)

    # ---- causal sign source (finite, in [-1, 1]) -------------------------
    @staticmethod
    def _signed_event(previous_event: torch.Tensor) -> torch.Tensor:
        # previous_event: [..., 4] int64 -> [..., 1] float sign proxy.
        # Column 0 encodes the last visible event direction (+1 add-bid, -1 add-ask, 0 cancel etc).
        s = previous_event[..., 0].to(torch.float32)
        s = torch.sign(s).clamp(-1.0, 1.0)
        return s.unsqueeze(-1)  # [..., 1]

    def _mem_step(self, s_cur: torch.Tensor, m_prev: torch.Tensor) -> torch.Tensor:
        # s_cur: [B,1], m_prev: [B, K] -> [B, K]
        r = s_cur.new_tensor(self.R)  # [K]
        return m_prev * r + s_cur

    def _mem_scan(self, s_seq: torch.Tensor) -> torch.Tensor:
        # s_seq: [B, T, 1] -> [B, T, K]  via sequential associative scan over time
        B, T, _ = s_seq.shape
        K = self.n_mem
        r = s_seq.new_tensor(self.R)  # [K]
        out = s_seq.new_zeros((B, T, K))
        m = s_seq.new_zeros((B, K))
        for t in range(T):
            m = m * r + s_seq[:, t]
            out[:, t] = m
        return out

    @staticmethod
    def _as_bt(t: torch.Tensor, B: int):
        if t.dim() == 1:
            return t.unsqueeze(0)
        if t.dim() == 2:
            return t
        # [B, T, ...]
        return t

    def sequence_context(self, obs):
        raw = self.raw_features(obs)                      # [B, T, 75]
        pe = obs.previous_event                           # [B, T, 4]
        B, T = raw.shape[0], raw.shape[1]
        s_seq = self._signed_event(pe)                    # [B, T, 1]
        mem = self._mem_scan(s_seq)                       # [B, T, K]
        x = torch.cat([raw, mem], dim=-1)                 # [B, T, 75+K]
        x = self.encoder(x).tanh()
        return self.gru(x)[0]

    def step_context(self, obs, state):
        raw = self.raw_features(obs)                      # [B, 75]
        pe = obs.previous_event                           # [B, 4]
        B = raw.shape[0]
        s_cur = self._signed_event(pe)                    # [B, 1]

        # state carries GRU hidden only; memory scalars are reconstructed
        # from the incoming previous_event sign under a zero-prior memory.
        # To make step_context == sequence_context we must thread memory
        # through state; add it as a small extra slice appended to state.
        if state is None:
            prior = raw.new_zeros((B, 60))
            m_prev = raw.new_zeros((B, self.n_mem))
        else:
            prior = state[:, :60]
            m_prev = state[:, 60:60 + self.n_mem] if state.size(1) >= 60 + self.n_mem \
                else raw.new_zeros((B, self.n_mem))

        m_cur = self._mem_step(s_cur, m_prev)             # [B, K]
        x = torch.cat([raw, m_cur], dim=-1)               # [B, 75+K]
        x = self.encoder(x).tanh()
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        h = h[0]
        # Return a context of width 60 (inherited head contract). Fold
        # memory into the recurrent hidden readout by letting it drive h
        # (already done — m_cur participates in the GRU input at t and is
        # carried in next_state).
        next_state = torch.cat([h, m_cur], dim=-1)
        return h, next_state
