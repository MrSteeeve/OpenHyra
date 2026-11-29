import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    """
    C03/C06/C08-style multiscale flow memory on top of the B0 GRU trunk.

    Adds K geometric-retention traces over (a) signed trade direction (multi-scale
    directional persistence) and (b) the call/arrival indicator (self-exciting
    arrival clustering). Traces are updated via causal affine scans:
        z_t = r * z_{t-1} + (1 - r) * x_t
    which is a scalar a-like linear operator with |a| in (0, 1): exact tensor op.

    Budget:
      - encoder: 75->32 = 2432 + 32
      - trace projections into GRU input: 2K -> 32 keeps width; extra small Linear
      - GRU 32->60 = 32*60 + 60*60 + 2*60
      - head-side projection: 2K -> 60 head-independent residual? No: we only add
        trace contribution via a small Linear (2K, 32) that feeds GRU input.
    """

    N_SCALES = 4  # small to stay under 28000 params

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)

        K = self.N_SCALES
        # Learned logits for retainment r_m in (0.5, 0.995) per scale (shared across
        # stages: one bank for sign flow, one for arrival indicator).
        # We use a raw parameter scaled by sigmoid into (0.5, 0.995).
        self.sign_r_logits = nn.Parameter(torch.zeros(K))
        self.arr_r_logits = nn.Parameter(torch.zeros(K))

        # Project the 2K trace bank into the GRU input width (residual add).
        self.trace_proj = nn.Linear(2 * K, 32)

        # GRU trunk (identical shape/state budget to B0).
        self.gru = nn.GRU(32, 60, batch_first=True)

    def _retentions(self, logits):
        # r in (0.5, 0.995)
        return 0.5 + 0.495 * torch.sigmoid(logits)

    def _trace_bank(self, x_seq):
        """
        x_seq: [B, T] real-valued causal input, execute a bank of K geometric traces.
        Returns [B, T, K].
        """
        B, T = x_seq.shape
        r = self._retentions(
            self.sign_r_logits.new_zeros(self.N_SCALES) if False else None
        ) if False else self._retentions(
            torch.zeros(self.N_SCALES, device=x_seq.device, dtype=x_seq.dtype)
        )
        # Actually we want scale-specific but parameter-tied retentions; use the
        # stored parameters. Infer them once:
        return self._trace_bank_with_r(x_seq, self._retentions(self.sign_r_logits))

    def _trace_bank_with_r(self, x_seq, r):
        # x_seq [B, T]; r [K]; returns [B, T, K]
        B, T = x_seq.shape
        K = r.shape[0]
        r = r.view(1, 1, K)          # [1,1,K]
        x = x_seq.unsqueeze(-1)      # [B,T,1]
        # Closed-form causal scan:
        #   z_t = sum_{s=0..t} r^{t-s} (1-r) x_s
        # Vectorized via: z = (1-r) * cumsum( r^{-s} * x_s ) / r^{-t}
        # Use log-space for stability: define g_s = x_s * r^{-s}. r<1 so r^{-s} grows;
        # to avoid overflow, use iterative scan via torch.cumsum after exp-of-log.
        # Safer: compute r^{-s} in log then shift by r^{-T+1}; r may be ~0.5 (ok) to
        # ~0.995. With T up to 256, r^{-256} of 0.9995 -> overflow. Use direct
        # recurrence via torch.cumulative trick with normalization by r^{t}:
        # z_t = (1-r) r^{t} * sum_{s<=t} x_s * r^{-s}
        # We normalize inside each t by using log-space and subtracting per-batch
        # max. Simpler: do it as an affine scan using torch.cumsum after a shift.
        # Use "power weighted cumsum" with exp(log_r * (t - s)): rewrite
        # z_t = (1-r) sum_{s<=t} exp((t-s)*log_r) x_s.
        log_r = torch.log(r).view(K)     # [K]
        ts = torch.arange(T, device=x_seq.device, dtype=x_seq.dtype)  # [T]
        # log weights [T, T] via broadcasting: (t - s) * log_r for t>=s else -inf
        # For memory (T up to 256) this is T*T*K = 262144 per K, fine.
        diff = ts.view(T, 1) - ts.view(1, T)          # [T, T]
        mask = diff >= 0
        # [K, T, T]
        logw = diff.unsqueeze(0) * log_r.view(K, 1, 1)
        logw = torch.where(
            mask.unsqueeze(0),
            logw,
            logw.new_full((), -1e9),
        )
        w = torch.softmax(logw, dim=-1)  # normalized over s for each t; but we need
        # actual weights (1-r) * r^{t-s}, not normalized. Un-normalize:
        sumw = torch.exp(torch.logsumexp(logw, dim=-1))  # [K, T]
        w_actual = torch.exp(logw) / sumw.unsqueeze(-1)  # normalized
        # (1-r) * r^{t-s} = (1-r) / sum_{s<=t} r^{t-s} * sum_{s} r^{t-s}*r^{-(t-s)}? no.
        # Just use w_actual as a convex combination with a learned but fixed
        # (1-r)-equivalent — actually the decay rate is controlled by r; the correct
        # kernel (1-r) r^{t-s} normalized by cumulative sum_{n=0..t} (1-r) r^n
        # = 1 - r^{t+1}. So the conditional convex kernel = r^{t-s} (1-r)/(1-r^{t+1}).
        # Cleanest: compute standard trace via iterative recurrence (T iterations
        # is a tiny Python loop, but T<=256 and B<=4; ok, but let's do vectorized
        # with cumsum in log-space).
        # Use cumsum in log-space:
        #   log r^{t-s} = (t-s) * log_r
        #   z_t = (1-r) * r^t * sum_{s<=t} x_s * r^{-s}
        # Handle r close to 1 by pre-multiplying x_s with exp(-s*log_r) shifted
        # by min(log_r)*T:
        shift = -log_r * (T - 1)  # [K] <= 0 constant, exp(shift) small but nonzero
        # We need the exp((-s)*log_r) factor; -s*log_r >= 0 if log_r<0. So
        # exp(-s*log_r) grows as s grows -> up to exp(-T*log_r). r=0.5 -> big.
        # r=0.995 -> -256*log(0.995)=1.28 -> exp(1.28)~3.6 fine.
        # r=0.5 -> -256*log(0.5)=177 -> overflow. So clamp r_min for the
        # scan; but user spec allows 0.5. Use per-scale chunked / log-sum-exp
        # instead: revert to direct convex kernel normalized by cumulative sum.
        # Choose iterative cumsum with log-space stabilization per position.
        # For clarity and guaranteed stability, use closed-form:
        #   z_t = (1-r) * sum_{s<=t} r^{t-s} x_s
        # Equivalent: define y_t = sum_{s<=t} (x_s / r^s). Then z_t = (1-r) r^t y_t.
        # Use log_r*s for the s-scale factor, centered:
        s_idx = ts.view(1, T)                    # [1, T]
        # x_s * r^{-s}: multiply by exp(-s*log_r). For log_r<0, -s*log_r>0 and
        # grows with s. To stabilize, subtract a per-scale max before exp and add
        # back after multiplication with r^t.
        exp_pos = -s_idx * log_r.view(K, 1)      # [K, T] >= 0 growing
        m = exp_pos.max(dim=-1, keepdim=True).values  # [K, 1]
        scaled = torch.exp(exp_pos - m)          # [K, T] in (0, 1]
        # y_t (stabilized) = sum_{s<=t} x_s * scaled_s
        xb = x_seq.unsqueeze(0)                   # [1, B, T]
        cum = torch.cumsum(xb * scaled.view(1, 1, K, T).squeeze(0).permute(2,0,1)
                           .reshape(1, K, T).unsqueeze(1), dim=-1) if False else None
        # Simpler: loop over K (small, <=4) with torch.cumsum; vectorized over B,T.
        outs = []
        for k in range(K):
            sk = scaled[k]                        # [T]
            yt = torch.cumsum(x_seq * sk.unsqueeze(0), dim=-1)  # [B, T]
            # z_t = (1-r) * r^t * exp(m_k) * y_t * r^{-s? no: y_t uses scaled_s=r^{-s}*exp(-m_k)}
            # z_t = (1-r) * r^t * exp(m_k) * y_t ... wait: scaled_s = r^{-s} * exp(-m_k)
            # so y_t * exp(m_k) = sum_{s<=t} x_s * r^{-s}.
            # r^t * that = sum_{s<=t} x_s * r^{t-s}.
            r_k = r.view(K)[k]
            # r^t as exp(t * log_r)
            rt = torch.exp(ts * torch.log(r_k))    # [T]
            z = (1.0 - r_k) * torch.exp(m.view(K)[k]) * rt.unsqueeze(0) * yt
            outs.append(z)
        return torch.stack(outs, dim=-1)          # [B, T, K]

    def _sign_seq(self, obs):
        # signed trade direction from previous_event [..., 4]; assume index 0 sign-like.
        pe = obs.previous_event.to(torch.int64)
        # Map event code to signed direction: use (code % 3) - 1 bounded in [-1,1]
        # Alternative: use existing raw features. To be safe, use finite sign proxy:
        # use mean over level_inputs signed-flow? We keep it simple: take
        # last-event signed flows via previous_flow(obs) [..., 1].
        return self.previous_flow(obs).squeeze(-1)  # [..., 1] -> [...]

    def _arrival_seq(self, obs):
        # arrival indicator: 1 for each event (always) but modulate by |flow|
        # to encode burstiness, and use is_own to weight.
        io = obs.is_own.to(torch.float32)
        pf = self.previous_flow(obs).abs().squeeze(-1)
        return io * (1.0 + pf)

    def _features(self, obs):
        base = self.encoder(self.raw_features(obs)).tanh()
        sign_in = self._sign_seq(obs)
        arr_in = self._arrival_seq(obs)

        # Step case: obs has shape [B, ...]; sequence case handled by caller with
        # sliced StepObservation per timestep? No — the spec requires vectorized
        # sequence handling. We handle both by detecting dims.
        if sign_in.dim() == 1:  # step: [B]
            # Need to run scalar recurrence for a single step given state traces.
            return base, sign_in, arr_in, True
        else:  # sequence: [B, T]
            return base, sign_in, arr_in, False

    # ---------- step ----------
    def step_context(self, obs, state):
        base = self.encoder(self.raw_features(obs)).tanh()  # [B, 32]
        sign_in = self._sign_seq(obs)                        # [B]
        arr_in = self._arrival_seq(obs)                      # [B]
        B = base.size(0)

        if state is None:
            z_sign = base.new_zeros((B, self.N_SCALES))
            z_arr = base.new_zeros((B, self.N_SCALES))
            h0 = base.new_zeros((B, 60))
        else:
            # state layout: [B, 60+2*K]; last 2K are trace slots
            n_trace = 2 * self.N_SCALES
            h0 = state[:, :60].contiguous()
            z_sign = state[:, 60:60 + self.N_SCALES].contiguous()
            z_arr = state[:, 60 + self.N_SCALES:60 + n_trace].contiguous()

        r_sign = self._retentions(self.sign_r_logits)        # [K]
        r_arr = self._retentions(self.arr_r_logits)          # [K]

        z_sign = r_sign.view(1, -1) * z_sign + (1.0 - r_sign.view(1, -1)) * sign_in.unsqueeze(-1)
        z_arr = r_arr.view(1, -1) * z_arr + (1.0 - r_arr.view(1, -1)) * arr_in.unsqueeze(-1)

        trace_in = torch.cat([z_sign, z_arr], dim=-1)        # [B, 2K]
        x = base + self.trace_proj(trace_in).tanh()          # residual add, [B, 32]

        _, h = self.gru(x.unsqueeze(1), h0.unsqueeze(0))
        h_new = h[0]                                         # [B, 60]

        next_state = torch.cat([h_new, z_sign, z_arr], dim=-1)  # [B, 60+2K]
        return h_new, next_state

    # ---------- sequence ----------
    def sequence_context(self, obs):
        base = self.encoder(self.raw_features(obs)).tanh()   # [B, T, 32]
        sign_in = self._sign_seq(obs)                        # [B, T]
        arr_in = self._arrival_seq(obs)                      # [B, T]

        r_sign = self._retentions(self.sign_r_logits)        # [K]
        r_arr = self._retentions(self.arr_r_logits)          # [K]

        z_sign = self._trace_bank_with_r(sign_in, r_sign)    # [B, T, K]
        z_arr = self._trace_bank_with_r(arr_in, r_arr)       # [B, T, K]

        trace_in = torch.cat([z_sign, z_arr], dim=-1)        # [B, T, 2K]
        x = base + self.trace_proj(trace_in).tanh()          # [B, T, 32]
        return self.gru(x)[0]                                # [B, T, 60]
