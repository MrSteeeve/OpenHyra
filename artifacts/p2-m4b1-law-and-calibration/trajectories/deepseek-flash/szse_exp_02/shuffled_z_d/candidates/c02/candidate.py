import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    """C06-style subcritical multichannel self-exciting intensity fed as a bounded
    positive innovation into the shared [B,60] context alongside the GRU state.

    Contract:
      - state  = [h_gru | lam_fast | lam_slow]  -> 60 real scalars/sample
      - step/sequence context numerically equivalent
      - inherited 4-arg head_logits(self, context, stage, prior) unchanged
    Params budget: 28000 - 24244 base = 3756 free.
    We add: mu/A/B/gain scalars + a small dt->intensity MLP. Kept tiny.
    """

    # state layout: h0..h59 grid handled below
    N_GRU = 60            # GRU hidden width (must equal inherited head expectation sum? No:
                          # inherited heads consume [...,60]; we must return exactly 60 total.
                          # So GRU width + intensity channels must equal 60.)

    def __init__(self):
        super().__init__()
        # We reserve 2 dims of the 60 for (lam_fast, lam_slow) intensity state,
        # so the GRU hidden width is 58.
        self.gru_dim = 58
        self.enc_dim = 32
        self.encoder = input_projection(self.enc_dim)
        self.gru = nn.GRU(self.enc_dim, self.gru_dim, batch_first=True)

        # C06 intensity params (tiny)
        self.mu = nn.Parameter(torch.tensor(-1.0))          # softplus -> baseline rate
        self.log_A = nn.Parameter(torch.tensor(-2.0))       # excitation gain, sigmoid-scaled
        self.log_B = nn.Parameter(torch.tensor(-2.0))
        self.log_beta = nn.Parameter(torch.tensor(0.0))     # softplus decay
        # fast/slow two-channel mixing (fast & slow) via two separate decays
        self.log_beta_fast = nn.Parameter(torch.tensor(-1.0))  # softplus ~ 0.31 -> fast
        self.log_beta_slow = nn.Parameter(torch.tensor(-3.5))  # softplus ~ 0.03 -> slow
        # event feature -> intensity projection: previous_event is [B,4]; use 4 -> 2
        self.event_to_int = nn.Linear(4, 2, bias=True)
        # small dt -> log-intensity modulator: 1 -> 2
        self.dt_to_int = nn.Linear(1, 2, bias=True)
        # bounded readout gain into context
        self.ctx_gain = nn.Parameter(torch.full((2,), -2.0))  # sigmoid ~ 0.12

        # init biases small & stable
        nn.init.zeros_(self.event_to_int.weight)
        nn.init.zeros_(self.event_to_int.bias)
        nn.init.zeros_(self.dt_to_int.weight)
        nn.init.zeros_(self.dt_to_int.bias)

        # keep excitation subcritical: total gain per channel bounded by sigmoid(log_A)*sigmoid(log_B)
        self._subcrit_eps = 1e-6

    # ---- feature helpers -------------------------------------------------
    def _base_feats(self, obs, T=None):
        """Return base raw features [B,(T,),75] float."""
        x = self.raw_features(obs)  # [.., 75]
        x = x.to(torch.float32)
        return x

    def _dt_from_obs(self, obs):
        """Approximate inter-event time proxy from raw features.
        We use the last feature or a derived proxy only if available; otherwise
        use a bounded function of previous_event magnitude (safe, causal, no
        new input fields). We only need a *relative* clock for the decay term.
        """
        if hasattr(obs, "dt") and obs.dt is not None:
            return obs.dt.to(torch.float32).clamp(min=0.0)
        # Fallback: use a constant unit clock (decayed excitation still valid but
        # does not depend on unobserved dt). We use 1.0 to keep decay well-defined.
        return None

    def _prev_event(self, obs):
        pe = obs.previous_event
        if pe is None:
            b = obs.book_ticks.shape[0]
            return torch.zeros((b, 4), dtype=torch.float32, device=obs.book_ticks.device)
        return pe.to(torch.float32)

    def _enc(self, x):
        return self.encoder(x).tanh()

    # ---- intensity step (shared by step and sequence) --------------------
    def _intensity_update(self, e_prev, dt, lam_fast, lam_slow):
        """e_prev: [N,4] float; dt: [N] float (>=0, may be None -> ones);
        lam_fast/lam_slow: [N] float (>=0).
        Returns new (lam_fast, lam_slow) [N] float, and log-intensity [N,2].
        """
        mu = F.softplus(self.mu)                     # >0
        gA = torch.sigmoid(self.log_A)
        gB = torch.sigmoid(self.log_B)
        # subcritical: bound combined gain < 1
        combined = (gA * gB).clamp(max=1.0 - 1e-3)

        beta_f = F.softplus(self.log_beta_fast) + self._subcrit_eps
        beta_s = F.softplus(self.log_beta_slow) + self._subcrit_eps

        if dt is None:
            dt = torch.ones_like(lam_fast)
        decay_f = torch.exp(-beta_f * dt)
        decay_s = torch.exp(-beta_s * dt)

        # event-to-intensity contribution, bounded nonneg via softplus
        ev = F.softplus(self.event_to_int(e_prev))   # [N,2] >=0
        # split: channel0 -> fast, channel1 -> slow
        drive_f = ev[:, 0]
        drive_s = ev[:, 1]

        # bounded dt modulator
        dt_mod = torch.tanh(self.dt_to_int(dt.unsqueeze(-1)))  # [N,2]
        dt_mod = 1.0 + 0.1 * dt_mod                            # near 1

        new_f = (lam_fast * decay_f) * dt_mod[:, 0] + combined * drive_f + mu * (1.0 - decay_f)
        new_s = (lam_slow * decay_s) * dt_mod[:, 1] + combined * drive_s + mu * (1.0 - decay_s)
        # clamp to bounded nonnegative
        new_f = new_f.clamp(min=0.0, max=50.0)
        new_s = new_s.clamp(min=0.0, max=50.0)
        # log-intensity for readout (softplus positive transform of channel sum)
        log_int = torch.stack(
            [F.softplus(new_f), F.softplus(new_s)], dim=-1
        )  # [N,2]
        return new_f, new_s, log_int

    def _assemble_context(self, h_gru, log_int):
        """h_gru [N,58], log_int [N,2] -> [N,60] context with bounded gain."""
        g = torch.sigmoid(self.ctx_gain)  # [2] in (0,1)
        add = log_int * g               # bounded positive contribution
        return torch.cat([h_gru, add], dim=-1)

    # ---- sequence path ---------------------------------------------------
    def sequence_context(self, obs):
        # raw features full obs [B,T,75]
        xf = self.raw_features(obs).to(torch.float32)
        x = self._enc(xf)                                      # [B,T,32]
        h_seq, _ = self.gru(x)                                 # [B,T,58]

        B, T, _ = h_seq.shape
        device = h_seq.device

        pe = obs.previous_event
        if pe is None:
            pe = torch.zeros((B, T, 4), dtype=torch.float32, device=device)
        else:
            pe = pe.to(torch.float32)                          # [B,T,4]

        dt = getattr(obs, "dt", None)
        if dt is not None:
            dt = dt.to(torch.float32).clamp(min=0.0)           # [B,T]
        else:
            dt = torch.ones((B, T), dtype=torch.float32, device=device)

        # iterative intensity update (T<=256, cheap linear recurrences)
        lam_f = torch.zeros((B,), dtype=torch.float32, device=device)
        lam_s = torch.zeros((B,), dtype=torch.float32, device=device)
        out_ints = []
        for t in range(T):
            lam_f, lam_s, log_int = self._intensity_update(
                pe[:, t], dt[:, t], lam_f, lam_s
            )
            out_ints.append(log_int.unsqueeze(1))
        log_ints = torch.cat(out_ints, dim=1)                  # [B,T,2]
        return self._assemble_context(h_seq, log_ints)         # [B,T,60]

    # ---- step path -------------------------------------------------------
    def step_context(self, obs, state):
        # state: [B,60] = [h_gru(58) | lam_f(1) | lam_s(1)] or None
        xf = self.raw_features(obs).to(torch.float32)
        x = self._enc(xf)                                     # [B,32]
        B = x.size(0)
        device = x.device

        if state is None:
            h0 = x.new_zeros((B, self.gru_dim))
            lam_f = x.new_zeros((B,))
            lam_s = x.new_zeros((B,))
        else:
            h0 = state[:, :self.gru_dim]
            lam_f = state[:, self.gru_dim].clamp(min=0.0)
            lam_s = state[:, self.gru_dim + 1].clamp(min=0.0)

        _, h = self.gru(x.unsqueeze(1), h0.unsqueeze(0).contiguous())
        h = h[0]                                              # [B,58]

        pe = self._prev_event(obs)                            # [B,4]
        dt = getattr(obs, "dt", None)
        if dt is not None:
            dt = dt.to(torch.float32).clamp(min=0.0)          # [B]
        else:
            dt = torch.ones((B,), dtype=torch.float32, device=device)

        lam_f2, lam_s2, log_int = self._intensity_update(pe, dt, lam_f, lam_s)
        ctx = self._assemble_context(h, log_int)              # [B,60]

        new_state = torch.cat(
            [h, lam_f2.unsqueeze(-1), lam_s2.unsqueeze(-1)], dim=-1
        )                                                     # [B,60]
        return ctx, new_state
