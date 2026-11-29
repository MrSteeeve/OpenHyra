import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        # Selective level-recursive matrix state: 10 levels x 6 routes = 60 scalars.
        # Key/value projections read per-level 5-dim inputs (75 features folded
        # already in raw_features); we reuse raw_features[..., 75] via a linear
        # that produces (2*10) level tokens of dim 6 keys and 6 values.
        self.key_proj = nn.Linear(75, 2 * 10 * 6)
        self.val_proj = nn.Linear(75, 2 * 10 * 6)
        self.beta_bias = nn.Parameter(torch.tensor(-2.0))
        self.floor = 0.05
        # Fuse matrix readout into GRU context (60 -> 60 mixer)
        self.fuse = nn.Linear(60, 60)

    # ---- shared math ----
    def _matrix_update_step(self, S_prev, x):
        # S_prev: [B, 2*10, 6]; x: [B, 75]
        B = x.size(0)
        k = self.key_proj(x).view(B, 2 * 10, 6)
        v = self.val_proj(x).view(B, 2 * 10, 6)
        k_norm = F.normalize(k, p=2, dim=-1)
        beta = torch.sigmoid(self.beta_bias)  # scalar in (0,1)
        # Selector per keyed direction: I - beta * k k^T applied elementwise
        kk = k_norm.unsqueeze(-1) * k_norm.unsqueeze(-2)  # [B, 20, 6, 6]
        eye = torch.eye(6, device=x.device, dtype=x.dtype).view(1, 1, 6, 6)
        proj = eye - beta * kk                            # [B, 20, 6, 6]
        erased = torch.einsum('bnij,bnj->bni', proj, S_prev)  # [B, 20, 6]
        write = beta * v                                  # [B, 20, 6]
        S_new = (erased + write).clamp_min(self.floor * S_prev.abs())
        # keep other routes alive: floor at nonneg small value relative to prior
        return S_new

    def _finalize(self, S):
        # S: [B, 20, 6] -> [B, 60]
        return S.reshape(S.size(0), 60)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()      # [B,T,32]
        raw = self.raw_features(obs)                          # [B,T,75]
        h_gru = self.gru(x)[0]                                # [B,T,60]
        B, T, _ = raw.shape
        S = raw.new_zeros((B, 2 * 10, 6))
        outs = []
        for t in range(T):
            S = self._matrix_update_step(S, raw[:, t])
            outs.append(self.fuse(h_gru[:, t] + self._finalize(S)))
        return torch.stack(outs, dim=1)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()       # [B,32]
        raw = self.raw_features(obs)                          # [B,75]
        if state is None:
            prior_gru = x.new_zeros((x.size(0), 60))
            S_prev = raw.new_zeros((x.size(0), 2 * 10, 6))
        else:
            prior_gru = state[:, :60]
            S_prev = state[:, 60:].reshape(-1, 2 * 10, 6)
        _, h = self.gru(x.unsqueeze(1), prior_gru.unsqueeze(0))
        h_gru = h[0]
        S_new = self._matrix_update_step(S_prev, raw)
        ctx = self.fuse(h_gru + self._finalize(S_new))
        new_state = torch.cat([h_gru, self._finalize(S_new)], dim=-1)  # [B,120]
        return ctx, new_state
