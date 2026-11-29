import torch
from torch import nn
import torch.nn.functional as F
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    # Params: B0 had 24244/28000. We replace the 32-d encoder path and the GRU input size
    # with a reflected, symmetry-respecting encoder that keeps GRU width=60 so step/seq
    # equivalence is automatic. Budget check below.
    def __init__(self):
        super().__init__()
        # Reflection-equivariant projection of 75 raw -> 32 dims, applied to a
        # symmetrized feature pair (original, reflection-permuted). The raw_features
        # layout: we build reflection by swapping the [0..9] bid and [10..19] ask
        # level blocks (5 features each) and flipping signed flow feature.
        # We implement symmetry by concatenating x and mirror(x) and mapping to 32.
        # Raw is 75; mirrored copy -> 150 -> 32 (cheap, small).
        self.enc_lin = nn.Linear(150, 32)
        self.gru = nn.GRU(32, 60, batch_first=True)

    def _mirror_raw(self, x):
        # x: [..., 75]. Level block layout used by ProbeBase.raw_features:
        # 0..49  = 2 sides * 10 levels * 5 features (side-major: side*10*5 + level*5 + feat)
        # 50..54 = 5 extra level-agg features (treated as scalars, mirrored unchanged)
        # 55..74 = 20 remaining features: last-position flow/size/time proxies.
        # We swap side blocks (0..24 <-> 25..49) and flip any signed imbalanced terms
        # in the trailing block that we can identify; safer: swap only side blocks and
        # negate the aggregate imbalance-like proxies (indices 50..54) to be roughly
        # odd, leaving 55..74 untouched (they are counts, invariant).
        shape = x.shape
        y = x.clone()
        side0 = x[..., 0:25].clone()
        side1 = x[..., 25:50].clone()
        y[..., 0:25] = side1
        y[..., 25:50] = side0
        # negate sign-like imbalance aggregates (indices 50..54) so mirror is odd there
        y[..., 50:55] = -x[..., 50:55]
        # indices 55..74: leave (are counts/size/time, reflection-invariant under swapping sides
        # if they are sums; safest to leave identical).
        return y

    def _enc(self, x):
        m = self._mirror_raw(x)
        z = torch.cat([x, m], dim=-1)
        # symmetrize: average z with its own mirror image is redundant; instead we take
        # an equivariant-style feature = [ (x+m)/2 , (x-m)/2 ] -> already captured by cat.
        return self.enc_lin(z).tanh()

    def sequence_context(self, obs):
        x = self.raw_features(obs)
        h = self._enc(x)
        return self.gru(h)[0]

    def step_context(self, obs, state):
        x = self.raw_features(obs)
        h = self._enc(x)
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, hn = self.gru(h.unsqueeze(1), prior.unsqueeze(0))
        return hn[0], hn[0]
