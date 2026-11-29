import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection, previous_flow


class CandidateLOBWorldModel(ProbeBase):
    """B0 + C10 selective delta-erase key + C08 innovation readout on GRU hidden state.

    Param budget: B0 uses 24244. We add:
      - key projection: 60 -> 16, 61 -> 60  (976)
      - beta gate: 60+1 -> 1  (61)
      - innovation gate: 60 -> 1  (61)
      - innovation tanh readout: 60 -> 60 (3660)?? too big -> low-rank:
        W_down: 60 -> 8 (488), W_up: 8 -> 60 (540)
      Total added: 976 + 61 + 61 + 488 + 540 = 2126 params.
    New total: 24244 + 2126 = 26370 <= 28000. Good.
    """

    RANK = 8
    KEY_DIM = 16

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)

        # C10: key direction k from current hidden + previous_flow scalar
        self.key_proj = nn.Linear(60 + 1, self.KEY_DIM, bias=False)
        self.beta_gate = nn.Linear(60 + 1, 1, bias=True)
        # init beta near small (i.e. reduce erasure at start)
        with torch.no_grad():
            self.beta_gate.bias.fill_(-2.0)

        # C08: innovation readout of prior hidden
        self.innov_down = nn.Linear(60, self.RANK, bias=False)
        self.innov_up = nn.Linear(self.RANK, 60, bias=True)
        with torch.no_grad():
            self.innov_up.weight.mul_(0.1)
            self.innov_up.bias.zero_()
            self.innov_down.weight.mul_(0.1)

    # ---------- core state update on a BATCH of steps [B, T, ...] ----------
    def _apply_gru_ops(self, h, prev_h):
        """h, prev_h: [B, T, 60]. Returns y: [B, T, 60] after erase + innovation."""
        B, T, H = h.shape
        pf = torch.zeros(B, T, 1, dtype=h.dtype, device=h.device)

        # C10: keyed selective erase
        key_in = torch.cat([h, pf], dim=-1)
        k = self.key_proj(key_in)
        k = F.normalize(k, dim=-1, eps=1e-6)            # [B,T,K]
        proj = torch.einsum('btk,btk->bt', k, k).unsqueeze(-1)  # unused, keep for clarity
        beta = torch.sigmoid(self.beta_gate(key_in))     # [B,T,1]
        # keyed erase along k direction (rank-K, projects out k-subspace partially)
        # project h onto k via key_proj^T is not possible cleanly; use K-dim scatter-back:
        # simpler and stable: subtract in K space then back via same linear weight
        W = self.key_proj.weight                          # [K, 60+1]
        Wk = W[:, :60]                                     # [K, 60]
        # h_proj_k = h @ Wk^T  (coordinates in K space)
        coords = torch.einsum('bth,kh->btk', h, Wk)       # [B,T,K]
        # subtract beta * coords along k direction (k is normalized in K space already)
        delta = torch.einsum('btk,kh->bth', beta * coords, Wk)  # [B,T,60]
        h_erased = h - delta

        # C08: innovation readout using prev_h
        if prev_h is None:
            y = h_erased
        else:
            pred = self.innov_up(torch.tanh(self.innov_down(prev_h)))
            y = h_erased - pred
        return y

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        h, _ = self.gru(x)                     # [B,T,60]
        pf = previous_flow(obs)                # [B,T,1]
        B, T, _ = h.shape
        prev = torch.cat([torch.zeros(B, 1, 60, dtype=h.dtype, device=h.device),
                          h[:, :-1, :]], dim=1)
        # augment pf into ops via key_in built inside _apply_gru_ops
        key_in_h = h
        key_in = torch.cat([key_in_h, pf], dim=-1)
        k = F.normalize(self.key_proj(key_in), dim=-1, eps=1e-6)
        beta = torch.sigmoid(self.beta_gate(key_in))
        Wk = self.key_proj.weight[:, :60]
        coords = torch.einsum('bth,kh->btk', h, Wk)
        delta = torch.einsum('btk,kh->bth', beta * coords, Wk)
        h_erased = h - delta
        pred = self.innov_up(torch.tanh(self.innov_down(prev)))
        return h_erased - pred

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        prev = prior
        _, h1 = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        h = h1[0]                              # [B,60]
        pf = previous_flow(obs)                # [B,1]
        key_in = torch.cat([h, pf], dim=-1)
        k = F.normalize(self.key_proj(key_in), dim=-1, eps=1e-6)
        beta = torch.sigmoid(self.beta_gate(key_in))
        Wk = self.key_proj.weight[:, :60]
        coords = h @ Wk.t()                    # [B,K]
        delta = (beta * coords) @ Wk           # [B,60]
        h_erased = h - delta
        pred = self.innov_up(torch.tanh(self.innov_down(prev)))
        y = h_erased - pred
        return y, h1[0]
