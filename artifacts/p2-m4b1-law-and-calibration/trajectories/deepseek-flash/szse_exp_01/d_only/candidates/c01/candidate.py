import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    # State = GRU hidden (48) + persistence block (12) = 60 scalars.
    # Persistence block: 6 = 3 scales x (signed OFI level, depth-normalized flow mag)
    #                   6 -> no, tighten to: 3 OFI persistence scalars + 3 transient
    #                   impact scalars + 6 depth-normalized side-level accumulators
    #                   (bid/ask x 3 scales) -> scalar totals 3+3+... keep to 12.
    # Final split: 3 multiscale signed OFI persistence (C03),
    #              3 transient impact coordinates (C02),
    #              6 signed side-normalized SOFI accumulators (C01) at 3 scales.
    GRU_HIDDEN = 48
    N_AUX = 12  # 3 + 3 + 6

    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, self.GRU_HIDDEN, batch_first=True)

        # Multiscale signed OFI persistence: 3 scales
        # retention gates r in (0.5, 0.995) via sigmoid, initialized near target
        self.persist_logit = nn.Parameter(torch.tensor([0.0, 1.1, 2.7]))  # sigmoid -> ~0.5,0.75,0.94
        # transient impact decay gamma = softplus(theta), theta init ~ log(e^0.3-1)
        self.gamma_theta = nn.Parameter(torch.tensor(-1.0))

        # Depth-normalized signed queue-change projection to 3 scale channels,
        # applied to per-side per-level depth diff (20-dim tail of features path,
        # but to stay cheap we project the raw 75 features directly to 6 SOFI channels).
        self.sofi_proj = nn.Linear(75, 6, bias=False)
        # gating for transient impact update from raw features
        self.impact_gate = nn.Linear(75, 3)

    # ---- helper: signed event indicator times size-tilted flow signal ----
    @staticmethod
    def _signed_flow_proxy(feats):
        # feats: [..., 75]; use first 3 as (event tokens) - we do NOT slice layout
        # explicitly (contract-safe); derive a smooth signed summary that is finite.
        # Mean of raw numeric block is fine; encoder still has full 75 too.
        return feats.mean(dim=-1)  # [...]

    def _aux_init(self, batch):
        return torch.zeros((batch, self.N_AUX), dtype=torch.float32)

    def _aux_step(self, feats, prev_aux):
        # feats: [B, 75]; prev_aux: [B, 12]
        B = feats.size(0)
        dev, dt = feats.device, feats.dtype

        flow = self._signed_flow_proxy(feats)              # [B]
        r = torch.sigmoid(self.persist_logit).to(dt)       # [3]
        # 3 multiscale signed OFI persistence
        pers_prev = prev_aux[:, 0:3]                       # [B,3]
        pers_new = pers_prev * r.unsqueeze(0) + flow.unsqueeze(1) * (1.0 - r).unsqueeze(0)

        # 3 transient impact coords, additive with positive decay gamma
        gamma = F.softplus(self.gamma_theta).to(dt)
        imp_prev = prev_aux[:, 3:6]                        # [B,3]
        gate = torch.tanh(self.impact_gate(feats))         # [B,3]
        imp_new = imp_prev * torch.exp(-gamma) + gate

        # 6 SOFI channels (C01): depth-normalized signed queue change at 3 scales
        # via learned linear of raw features, plus decayed carry.
        sofi_drive = torch.tanh(self.sofi_proj(feats))     # [B,6]
        sofi_prev = prev_aux[:, 6:12]                      # [B,6]
        # reuse the three retention rates across the 6 SOFI channels
        r6 = torch.cat([r, r], dim=0).unsqueeze(0)         # [1,6]
        sofi_new = sofi_prev * r6 + sofi_drive * (1.0 - r6)

        return torch.cat([pers_new, imp_new, sofi_new], dim=-1)  # [B,12]

    # ---------- required interface ----------
    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()   # [B,T,32]
        gru_out = self.gru(x)[0]                          # [B,T,48]
        feats = self.raw_features(obs)                    # [B,T,75]
        B, T, _ = feats.shape

        aux = self._aux_init(B).to(feats.dtype).to(feats.device)
        outs = []
        r = torch.sigmoid(self.persist_logit).to(feats.dtype)
        gamma = F.softplus(self.gamma_theta).to(feats.dtype)
        exp_g = torch.exp(-gamma)
        r6 = torch.cat([r, r], dim=0).unsqueeze(0)
        for t in range(T):
            ft = feats[:, t]                              # [B,75]
            flow = self._signed_flow_proxy(ft)
            pers_prev = aux[:, 0:3]
            pers_new = pers_prev * r.unsqueeze(0) + flow.unsqueeze(1) * (1.0 - r).unsqueeze(0)
            imp_prev = aux[:, 3:6]
            gate = torch.tanh(self.impact_gate(ft))
            imp_new = imp_prev * exp_g + gate
            sofi_drive = torch.tanh(self.sofi_proj(ft))
            sofi_prev = aux[:, 6:12]
            sofi_new = sofi_prev * r6 + sofi_drive * (1.0 - r6)
            aux = torch.cat([pers_new, imp_new, sofi_new], dim=-1)
            outs.append(torch.cat([gru_out[:, t], aux], dim=-1))
        return torch.stack(outs, dim=1)                   # [B,T,60]

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()   # [B,32]
        B = x.size(0)
        dev = x.device
        if state is None:
            h0 = x.new_zeros((B, self.GRU_HIDDEN))
            aux_prev = self._aux_init(B).to(x.dtype).to(dev)
        else:
            h0 = state[:, :self.GRU_HIDDEN]
            aux_prev = state[:, self.GRU_HIDDEN:]

        _, h = self.gru(x.unsqueeze(1), h0.unsqueeze(0))
        gru_h = h[0]                                      # [B,48]

        feats = self.raw_features(obs)                    # [B,75]
        dt = feats.dtype
        flow = self._signed_flow_proxy(feats)
        r = torch.sigmoid(self.persist_logit).to(dt)
        pers_prev = aux_prev[:, 0:3]
        pers_new = pers_prev * r.unsqueeze(0) + flow.unsqueeze(1) * (1.0 - r).unsqueeze(0)

        gamma = F.softplus(self.gamma_theta).to(dt)
        imp_prev = aux_prev[:, 3:6]
        gate = torch.tanh(self.impact_gate(feats))
        imp_new = imp_prev * torch.exp(-gamma) + gate

        sofi_drive = torch.tanh(self.sofi_proj(feats))
        sofi_prev = aux_prev[:, 6:12]
        r6 = torch.cat([r, r], dim=0).unsqueeze(0)
        sofi_new = sofi_prev * r6 + sofi_drive * (1.0 - r6)

        aux_new = torch.cat([pers_new, imp_new, sofi_new], dim=-1)  # [B,12]
        ctx = torch.cat([gru_h, aux_new], dim=-1)         # [B,60]
        return ctx, ctx
