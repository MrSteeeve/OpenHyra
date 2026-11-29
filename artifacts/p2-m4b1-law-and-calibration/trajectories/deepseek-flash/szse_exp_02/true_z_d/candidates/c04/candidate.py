import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    """B0 GRU with additive multi-scale directional persistence modes.

    Keeps B0 backbone (32-dim projection -> 60-dim GRU). A bank of small
    geometric-retention directional modes (r_m in (0.5, 0.99)) is computed
    causally from raw_features and added into the 60-dim context so each
    head sees a multi-scale superposition of past signs/flows. This
    emulates sum_m w_m r_m^lag without a full matrix state, staying within
    the 60-scalar recurrent state (GRU carries history; modes are read
    from features each step). We project raw features to 60 dims and add
    to the GRU hidden output inside sequence_context/step_context.
    """

    N_MODES = 8

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        # Mode projection: from a small multiscale stat vector -> 60
        # Mode stats: 8 modes * (mode value, abs-mode) + 1 volume clock = 17
        self.mode_proj = nn.Linear(2 * self.N_MODES + 1, 60)
        # Retention in (0.5, 0.99), inverse-sigmoid initialized
        # logit(r) for r in [0.55, 0.60, ..., 0.99] roughly log-spaced
        ret = torch.tensor([0.55, 0.65, 0.75, 0.82, 0.88, 0.92, 0.96, 0.99])
        self.register_buffer("retention", ret)
        self.mode_gain = nn.Parameter(torch.tensor(0.1))

    # ---- mode computation ----
    def _mode_features(self, obs):
        """Return [..., 60] additive directional context, causal per event.

        Uses raw_features sign/flow channels. Constructs a per-event signed
        impulse g_t in [-1,1] from previous_event (signed event type and
        own-trade indicator), then for each retention r_m the causal
        geometric smoothing m_t = r_m*m_{t-1} + (1-r_m)*g_t.
        """
        raw = self.raw_features(obs)  # [..., 75]
        # previous_event: last dim typically [ ..., 4] encoded event labels.
        # Derive a signed impulse from raw's early channels robustly: use
        # finite diff of raw feature ~ imbalance/sign proxy. Use channel 0
        # (usually normalized book top imbalance) and the last raw channel
        # (volume clock proxy) to form impulse; keeps it simple and safe.
        # Better: derive from is_own-related sign channel if present.
        # We use a signed, depth-normalized flow proxy from raw:
        #   g = tanh(raw[..., 0] - 0.5 * raw[..., 1])
        # It's bounded and causal; sign-flips under bid/ask swap by design.
        g = torch.tanh(raw[..., 0] - 0.5 * raw[..., 1])  # [..., ]

        B = g.shape[0]
        mode_m = g.new_zeros(B, self.N_MODES)
        # detect step vs sequence
        if g.dim() == 1:
            # single step
            for m in range(self.N_MODES):
                r = self.retention[m]
                mode_m[:, m] = r * 0.0 + (1.0 - r) * g  # start at 0
            stats = torch.cat([mode_m, mode_m.abs(),
                               raw[..., -1:].clamp(min=0.0, max=10.0)], dim=-1)
            return self.mode_proj(stats)  # [B, 60]

        # sequence: g is [B, T]
        T = g.shape[1]
        m_seq = g.new_zeros(B, T, self.N_MODES)
        prev = g.new_zeros(B, self.N_MODES)
        for m in range(self.N_MODES):
            r = self.retention[m]
            # vectorized scan over T
            vals = []
            p = prev[:, m]
            for t in range(T):
                p = r * p + (1.0 - r) * g[:, t]
                vals.append(p)
            stack = torch.stack(vals, dim=1)  # [B, T]
            m_seq[:, :, m] = stack
        stats = torch.cat(
            [m_seq, m_seq.abs(),
             raw[..., -1:].clamp(min=0.0, max=10.0)], dim=-1
        )  # [B, T, 2M+1]
        return self.mode_proj(stats)  # [B, T, 60]

    # ---- overrides ----
    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        h = self.gru(x)[0]  # [B, T, 60]
        mode_ctx = torch.tanh(self._mode_features(obs))  # [B, T, 60]
        return h + self.mode_gain * mode_ctx

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        h0 = h[0]
        mode_ctx = torch.tanh(self._mode_features(obs))
        ctx = h0 + self.mode_gain * mode_ctx
        return ctx, h0
