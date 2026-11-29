import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection, previous_flow, volume_clock


class CandidateLOBWorldModel(ProbeBase):
    """
    Split recurrent state:
      - Multi-scale geometric retention (C03) over signed flow with a volume clock:
        channels m=0..3 with r_m in (0.5, 0.995), per-scale weighted features (4*5 = 20 scalars).
      - Short GRU core (width 32) capturing fast transient dynamics (32 scalars).
      - Prediction-innovation filter (C08) with selective delta-erase (C10) matrix state:
        [B, 2, 4] matrix S (8 scalars) driven by normalized keyed flow with beta in (0,1),
        floor 0.05 keeps other routes alive.
    Total state = 20 + 32 + 8 = 60.
    Params kept under 28000 by using GRU width 32 (encoder 32, GRU 32->32).
    """

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        # Fast transient core
        self.gru = nn.GRU(32, 32, batch_first=True)

        # C03 multi-scale geometric retention over signed flow, volume-clocked
        # 4 scales with per-scale weight, gated affine on signed flow
        n_scales = 4
        # r_m via softplus -> clip into (0.5, 0.995)
        self.r_raw = nn.Parameter(torch.tensor([-0.5, 0.5, 1.5, 2.5]))  # -> sigmoid-like
        self.scale_proj = nn.Linear(2, n_scales)  # (signed flow, log vol clock) -> per-scale drive
        # readout: 4 scales * 5 features = 20 scalars  (value, vol-weighted, abs, sign, decay)
        self.scale_readout = nn.Linear(n_scales * 2, 20)

        # C08/C10 prediction-innovation filter with matrix selective erase
        # matrix state S in [B, 2, 4]; key k in R^4 from flow features; value v in R^2
        self.innovation_prior = nn.Linear(2, 2)  # slow predictor of (signed flow, magnitude)
        self.key_proj = nn.Linear(2, 4)
        self.val_proj = nn.Linear(2, 2)
        self.beta_proj = nn.Linear(2, 1)
        self.read_S = nn.Linear(8, 4)  # read flattened S into 4 scalars

        # gate for innovation injection, bias -2 as guard
        self.innov_gate = nn.Linear(2, 1)
        nn.init.constant_(self.innov_gate.bias, -2.0)
        # stable slow retention for innovation prior
        self.register_buffer("innov_A", torch.tensor(0.9))

    # ---------- state helpers ----------
    def _fwd_flow(self, obs):
        # signed flow per event [..., 1] in {-1,0,+1}-like, and volume clock [..., 1]
        sf = previous_flow(obs).to(torch.float32)  # [...,1]
        vc = volume_clock(obs).to(torch.float32).clamp(min=1e-3)
        log_vc = torch.log(vc)
        return sf, log_vc

    def _get_r(self):
        # keep r_m in (0.5, 0.995)
        return torch.clamp(torch.sigmoid(self.r_raw) * 0.5 + 0.5, 0.5, 0.995)

    def _selective_erase(self, S, k, v, beta):
        # S: [...,2,4], k: [...,4], v: [...,2], beta: [...,1] in (0,1)
        kn = F.normalize(k, dim=-1, eps=1e-6)  # [...,4]
        kk = kn.unsqueeze(-1) @ kn.unsqueeze(-2)  # [...,4,4]
        I = torch.eye(4, device=S.device, dtype=S.dtype)
        # floor 0.05 keeps other routes alive
        upd = S * (I - beta.unsqueeze(-1) * kk).clamp(min=0.05)
        # rank-1 add: v (outer) k
        S_new = upd + beta.unsqueeze(-1) * (v.unsqueeze(-1) @ kn.unsqueeze(-2))
        return S_new

    # ---------- sequence path ----------
    def sequence_context(self, obs):
        sf, log_vc = self._fwd_flow(obs)  # [B,T,1]
        B, T = sf.shape[0], sf.shape[1]
        drive = self.scale_proj(torch.cat([sf, log_vc], dim=-1))  # [B,T,4]
        drive = torch.tanh(drive)
        r = self._get_r().to(sf.dtype)  # [4]

        # geometric retention filters, causal scan
        filters = sf.new_zeros((B, 4))
        filt_hist = sf.new_zeros((B, T, 4))
        for t in range(T):
            filters = r * filters + (1.0 - r) * drive[:, t]
            filt_hist[:, t] = filters
        # features per scale: (filter, vol-weighted filter)
        volw = filt_hist * torch.exp(-0.1 * log_vc)  # bounded weighting
        scale_feats = torch.cat([filt_hist, volw], dim=-1)  # [B,T,8]
        scale_ctx = torch.tanh(self.scale_readout(scale_feats))  # [B,T,20]

        # fast GRU
        x = self.encoder(self.raw_features(obs)).tanh()  # [B,T,32]
        h_gru = self.gru(x)[0]  # [B,T,32]

        # Innovation filter sequence over flow
        flow2 = torch.cat([sf, sf.abs()], dim=-1)  # [B,T,2]
        pred = torch.tanh(self.innovation_prior(flow2))  # [B,T,2]
        innov = flow2 - pred  # [B,T,2]
        k = self.key_proj(flow2)  # [B,T,4]
        v = self.val_proj(flow2)  # [B,T,2]
        beta = torch.sigmoid(self.beta_proj(flow2)) * 0.5 + 0.05  # (0.05, 0.55)
        S = sf.new_zeros((B, 2, 4))
        S_hist = sf.new_zeros((B, T, 8))
        for t in range(T):
            S = self._selective_erase(S, k[:, t], v[:, t], beta[:, t])
            S_hist[:, t] = S.reshape(B, 8)
        S_read = torch.tanh(self.read_S(S_hist))  # [B,T,4]
        gate = torch.sigmoid(self.innov_gate(innov))  # [B,T,1]
        innov_ctx = S_read * gate + innov.mean(dim=-1, keepdim=True) * (1.0 - gate)  # [B,T,4]

        return torch.cat([scale_ctx, h_gru, innov_ctx], dim=-1)  # [B,T,60]

    # ---------- step path ----------
    def step_context(self, obs, state):
        sf, log_vc = self._fwd_flow(obs)  # [B,1]
        B = sf.shape[0]
        if state is None:
            state = sf.new_zeros((B, 60))
        scale_state = state[:, 0:4]          # 4 retention filters
        gru_state = state[:, 4:36]           # 32 fast hidden
        S_state = state[:, 36:60].reshape(B, 2, 4)  # 8 matrix scalars -> (2,4)

        drive = torch.tanh(self.scale_proj(torch.cat([sf, log_vc], dim=-1)))  # [B,4]
        r = self._get_r().to(sf.dtype)
        scale_new = r * scale_state + (1.0 - r) * drive
        volw = scale_new * torch.exp(-0.1 * log_vc)
        scale_feats = torch.cat([scale_new, volw], dim=-1)  # [B,8]
        scale_ctx = torch.tanh(self.scale_readout(scale_feats))  # [B,20]

        x = self.encoder(self.raw_features(obs)).tanh()  # [B,32]
        _, h_gru = self.gru(x.unsqueeze(1), gru_state.unsqueeze(0))
        h_gru = h_gru[0]  # [B,32]

        flow2 = torch.cat([sf, sf.abs()], dim=-1)  # [B,2]
        pred = torch.tanh(self.innovation_prior(flow2))
        innov = flow2 - pred
        k = self.key_proj(flow2)
        v = self.val_proj(flow2)
        beta = torch.sigmoid(self.beta_proj(flow2)) * 0.5 + 0.05
        S_new = self._selective_erase(S_state, k, v, beta)  # [B,2,4]
        S_read = torch.tanh(self.read_S(S_new.reshape(B, 8)))  # [B,4]
        gate = torch.sigmoid(self.innov_gate(innov))
        innov_ctx = S_read * gate + innov.mean(dim=-1, keepdim=True) * (1.0 - gate)

        next_state = torch.cat(
            [scale_new, h_gru, S_new.reshape(B, 8)], dim=-1
        )
        context = torch.cat([scale_ctx, h_gru, innov_ctx], dim=-1)  # [B,60]
        return context, next_state
