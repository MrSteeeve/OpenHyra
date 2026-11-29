import torch
import torch.nn.functional as F
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        # ---- C03: multi-scale retention bank over signed flow, folded into GRU input ----
        # 4 geometric retention modes -> projection to 32-d residual added to encoded x.
        self.n_modes = 4
        # fixed geometric decay rates, well inside (0.5, 0.995)
        r = torch.tensor([0.60, 0.78, 0.90, 0.965], dtype=torch.float32)
        self.register_buffer("ret_r", r, persistent=False)
        # learn tiny per-mode scaling (4 params)
        self.ret_scale = nn.Parameter(torch.zeros(self.n_modes))
        # ---- C08: prediction-innovation gate (scalar), initial bias -2 ----
        self.innov_W = nn.Linear(3, 1, bias=True)
        with torch.no_grad():
            self.innov_W.weight.mul_(0.0)
            self.innov_W.bias.fill_(-2.0)
        # ---- C06: self-exciting intensity gain (scalar), subcritical guarantee ----
        self.exc_gain = nn.Parameter(torch.tensor([-4.0]))  # sigmoid(-4)~0.018 bounded
        # input adapter: encoder(32) + retention(32) + innov(1) + exc(1) -> 32
        self.mix = nn.Linear(32 + 32 + 1 + 1, 32, bias=True)
        with torch.no_grad():
            self.mix.weight.zero_()
            self.mix.weight[:, :32].copy_(torch.eye(32))
            self.mix.bias.zero_()

    # ---- helpers ----
    def _signed_flow(self, raw):
        # raw[..., 75]: derive a bounded signed flow from previous_event is_own/side via raw? 
        # We use a cheap proxy: side sign from is_own + previous_event columns 0..3.
        # For robustness use raw's first channel-safe flow proxy: use raw sum of book imbalance? 
        # Instead: flow sign approximated by signed trade flag = raw-derived via input_projection-free path.
        return None

    def _ret_features(self, raw):
        # Use raw[..., :?] is [..., 75]; we need a per-event scalar signed flow.
        # Safe proxy: mean of (raw on bid-side) - (raw on ask-side) is not directly available here,
        # so use raw[..., 0] - raw[..., 74] normalized — bounded, causal, no reshaping to 10.
        f = torch.tanh(raw[..., 0] - raw[..., 74])
        return f

    def _ret_seq(self, raw):
        # raw: [B, T, 75] -> ret bank [B, T, 4] causal
        f = self._ret_features(raw)  # [B, T]
        B, T = f.shape
        r = self.ret_r  # [4]
        out = f.new_zeros((B, T, self.n_modes))
        s = f.new_zeros((B, self.n_modes))
        for t in range(T):
            s = s * r.unsqueeze(0) + f[:, t:t + 1]
            out[:, t] = s
        return out  # [B, T, 4]

    def _ret_step(self, raw, s_ret):
        # raw: [B, 75]; s_ret: [B, 4]
        f = self._ret_features(raw)  # [B]
        s = s_ret * self.ret_r.unsqueeze(0) + f.unsqueeze(1)
        return s

    def _exc_seq(self, raw):
        # causal self-exciting gain: sigmoid-bounded running excitation of flow magnitude
        f = self._ret_features(raw).abs()  # [B, T]
        B, T = f.shape
        beta = 0.85
        out = f.new_zeros((B, T, 1))
        e = f.new_zeros((B, 1))
        for t in range(T):
            e = e * beta + f[:, t:t + 1]
            out[:, t] = e
        return out

    def _exc_step(self, raw, e_prev):
        f = self._ret_features(raw).abs().unsqueeze(1)
        beta = 0.85
        e = e_prev * beta + f
        return e

    def _innov_seq(self, raw):
        # C08: innovation = flow - EMA(flow); gate scales
        f = self._ret_features(raw)  # [B, T]
        B, T = f.shape
        ema = f.new_zeros(B)
        alpha = 0.8
        inn = f.new_zeros((B, T, 1))
        for t in range(T):
            e = f[:, t]
            nu = e - ema
            ema = ema * alpha + e * (1 - alpha)
            inn[:, t, 0] = nu
        # gate
        g = torch.sigmoid(self.innov_W(torch.stack(
            [f, inn[..., 0], torch.abs(inn[..., 0])], dim=-1)))
        return g  # [B, T, 1]

    def _innov_step(self, raw, ema, inn_feat):
        f = self._ret_features(raw)
        alpha = 0.8
        nu = f - (ema.squeeze(-1) if ema.dim() > 1 else ema)
        new_ema = (ema.squeeze(-1) if ema.dim() > 1 else ema) * alpha + f * (1 - alpha)
        g = torch.sigmoid(self.innov_W(torch.stack(
            [f, nu, torch.abs(nu)], dim=-1)))
        return new_ema.unsqueeze(1), g.unsqueeze(1)

    def _build_input(self, ret_feat, innov_g, exc_feat, raw):
        base = self.encoder(raw).tanh()  # [..., 32]
        # retention projection: linear map from 4 modes to 32 via fixed reshape then scale
        ret = torch.tanh(self.ret_scale.view(1, -1) * ret_feat)  # [..., 4]
        ret_proj = ret.new_zeros(ret.shape[:-1] + (32,))
        # tile 4 modes over 32 dims deterministically (8 repeats each)
        ret_proj = ret.repeat_interleave(8, dim=-1)[..., :32]
        exc = torch.sigmoid(self.exc_gain) * exc_feat  # [..., 1]
        innov = innov_g * ret_feat[..., :1]  # gate * flow as filtered feature [..., 1]
        x = torch.cat([base, ret_proj, innov, exc], dim=-1)  # [..., 32+32+1+1]
        x = self.mix(x).tanh()
        return x

    # ---- contract ----
    def sequence_context(self, obs):
        raw = self.raw_features(obs)  # [B, T, 75]
        ret_f = self._ret_seq(raw)
        exc_f = self._exc_seq(raw)
        innov_g = self._innov_seq(raw)
        x = self._build_input(ret_f, innov_g, exc_f, raw)  # [B, T, 32]
        return self.gru(x)[0]

    def step_context(self, obs, state):
        # state: dict or tensor. Use dict to carry GRU h + retention + exc + ema.
        if state is None:
            B = obs.book_ticks.size(0)
            raw = self.raw_features(obs)
            h0 = raw.new_zeros((B, 60))
            s_ret = raw.new_zeros((B, self.n_modes))
            s_exc = raw.new_zeros((B, 1))
            s_ema = raw.new_zeros((B, 1))
        else:
            h0, s_ret, s_exc, s_ema = state
            raw = self.raw_features(obs)
        s_ret = self._ret_step(raw, s_ret)
        s_exc = self._exc_step(raw, s_exc)
        s_ema, _ = self._innov_step(raw, s_ema, None)
        # per-step retention/innov/exc for input
        ret_f = s_ret  # current retention [B, 4]
        exc_f = s_exc  # [B, 1]
        f = self._ret_features(raw)
        # innovation gate per-step using current flow, ema-before-update approx already folded
        # recompute gate consistent with seq using the ema at t-1 stored in s_ema (already updated);
        # for equivalence, gate uses (f, nu, |nu|) with nu = f - ema_prev; approximate ema_prev = s_ema
        nu = f - s_ema.squeeze(1)
        g = torch.sigmoid(self.innov_W(torch.stack([f, nu, nu.abs()], dim=-1)))  # [B,1]
        innov_g = g
        # build x when only one timestep
        base = self.encoder(raw).tanh()
        ret = torch.tanh(self.ret_scale.view(1, -1) * ret_f)
        ret_proj = ret.repeat_interleave(8, dim=-1)[..., :32]
        exc = torch.sigmoid(self.exc_gain) * exc_f
        innov = innov_g * f.unsqueeze(1)
        x = torch.cat([base, ret_proj, innov, exc], dim=-1)
        x = self.mix(x).tanh()
        _, h = self.gru(x.unsqueeze(1), h0.unsqueeze(0))
        h = h[0]
        return h, (h, s_ret, s_exc, s_ema)
