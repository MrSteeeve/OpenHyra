import torch
import torch.nn.functional as F
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection, previous_flow, volume_clock

# Persistence metrics kept in dedicated recurrent state slice (3 scalars per sample).
# Rest of the 60-wide state stays GRU-like; we feed the 3 scaled EMAs into the encoder input.
_N_PERSIST = 3
_PERSIST_RETAIN = (0.75, 0.90, 0.97)  # in (0.5, 0.995)


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        # 75 raw features + 3 persistence scalars
        self.encoder = input_projection(78)
        # GRU consumes the 78-dim encoded input plus the 3-dim persistence; state is 60.
        self.gru = nn.GRU(78 + _N_PERSIST, 60, batch_first=True)
        # learnable scale on persistence channel (bounded via sigmoid)
        self.persist_scale = nn.Parameter(torch.zeros(_N_PERSIST))

    # --- persistence update (vectorized over batch, [B, 3]) ---
    def _persist_update(self, prev_p, sign, vc):
        # sign: [B,1] in {-1,0,1}; vc: [B,1] normalized volume clock (>0)
        retain = prev_p.new_tensor(_PERSIST_RETAIN)  # [3]
        obs_val = (sign * vc)  # [B,1]
        return prev_p * retain + (1.0 - retain) * obs_val

    def _persist_seq_update(self, t_flow, t_vc):
        # t_flow: [B, T, 1], t_vc: [B, T, 1]
        B, T, _ = t_flow.shape
        retain = t_flow.new_tensor(_PERSIST_RETAIN)  # [3]
        p = t_flow.new_zeros((B, _N_PERSIST))
        out = []
        for t in range(T):
            p = p * retain + (1.0 - retain) * (t_flow[:, t, :] * t_vc[:, t, :])
            out.append(p)
        return torch.stack(out, dim=1)  # [B, T, 3]

    def _build_input(self, obs, persist):
        # raw [B,75]
        raw = self.raw_features(obs)
        base = self.encoder(raw)  # [B, 78]
        scale = torch.sigmoid(self.persist_scale)  # [3]
        return torch.cat([base, persist * scale.unsqueeze(0)], dim=-1)  # [B, 81]

    def sequence_context(self, obs):
        flow = previous_flow(obs)  # [B, T, 1]
        vc = volume_clock(obs)     # [B, T, 1]
        persist_seq = self._persist_seq_update(flow, vc)  # [B, T, 3]
        B, T, _ = flow.shape
        # flatten to compute raw once, then reshape
        x = self.encoder(self.raw_features(obs))  # [B, T, 78]
        scale = torch.sigmoid(self.persist_scale)
        aug = torch.cat([x, persist_seq * scale.view(1, 1, -1)], dim=-1)  # [B,T,81]
        xh = aug.tanh()
        h = self.gru(xh)[0]  # [B, T, 60]
        return h

    def step_context(self, obs, state):
        # state: None or dict-like tuple (gru_h [B,60], persist [B,3])
        if state is None:
            gru_h = None
            persist = self.raw_features(obs).new_zeros((obs.book_ticks.size(0), _N_PERSIST))
        else:
            gru_h, persist = state
        flow = previous_flow(obs)  # [B,1]
        vc = volume_clock(obs)     # [B,1]
        persist = self._persist_update(persist, flow, vc)
        raw = self.raw_features(obs)  # [B,75]
        base = self.encoder(raw)      # [B,78]
        scale = torch.sigmoid(self.persist_scale)
        aug = torch.cat([base, persist * scale.unsqueeze(0)], dim=-1)  # [B,81]
        x = aug.tanh().unsqueeze(1)   # [B,1,81]
        h_in = None if gru_h is None else gru_h.unsqueeze(0)  # [1,B,60]
        out, h_new = self.gru(x, h_in)
        h0 = h_new[0]  # [B,60]
        return h0, (h0, persist)
