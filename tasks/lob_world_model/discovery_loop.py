"""One research loop with controlled information views and durable ex ante records."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isfinite, pi, sqrt
from pathlib import Path
from typing import Any, Literal

from stochopia.common import atomic_write_json
from .code_dedup import find_duplicate
from .folding_ledger import FoldingLedger, promotion_decision
from .prior_cards import PriorCard, shuffled_cards
from .proposal import Proposal, StructuredPrediction, parse_proposal
from .call_budget import BudgetExceededError, CallBudgetGuard
from .provider import ProviderAttemptError
from .contracts import Messages, Transport

Json = dict[str, Any]
Arm = Literal['no_llm', 'greedy_score_llm', 'residual_d_llm', 'full_zd_llm',
              'd_only', 'true_z_d', 'shuffled_z_d', 'true_z_only', 'shuffled_z_only']
PROMPT_CAP = 8000
# Exact estimator definitions and null benchmarks only; no empirical thresholds.
# Finite-window nulls matter: with n ~ 100 trades per session, independent signs
# give sign_acf_sum ~ -0.33 and flow_vr ~ 0.5, not the population values 0 and 1.
Z_PREAMBLE = 'Per 256-event training session (n ~ 100 aggressive trades), then median and IQR across sessions.'
Z_REFERENCE = {
    'sign_acf_sum_1_32': ('sum of trade-sign autocorrelations over event lags 1..32; 0 for independent signs, '
                          'finite-window null about -32/n; higher = multi-lag directional persistence'),
    'flow_vr_32_4': ('per-trade variance ratio of 32- vs 4-trade signed-flow sums; 1.0 for uncorrelated signs, '
                     'finite-window null about 0.5; higher = multi-step persistence, lower = mean reversion'),
    'trade_to_top1_depth': '>=0; median trade size over consumed best-quote depth (1 = a median trade clears the best queue)',
    'midprice_shift_rate': 'in [0, 1]; fraction of quoted events that move the midprice (0 = stationary best quotes; not spread width)',
    'cancel_to_limit_ratio': '>=0; volume canceled in the best three levels over all newly posted limit volume',
    'zero_wait_prob': 'in [0, 1]; fraction of events with zero recorded wait (depends on clock resolution and arrival rate)',
    'interarrival_cv2': 'var/mean^2 of waits; 1.0 for stationary Poisson arrivals; >1 clustering or rate nonstationarity',
    'book_imbalance_bias': ('in [0, 1]; |session mean| of ten-level (bid-ask)/(bid+ask) depth; 0 in expectation under '
                            'symmetric depth, >0 in finite windows'),
    'flow_sign_bias': ('in [0, 1]; |session mean| of buy(+1)/sell(-1) signs; 0 in expectation under balanced flow, '
                       'about sqrt(2/(pi*n)) for independent signs'),
}
Z_KEYS = tuple(Z_REFERENCE)
MARKET_SESSION_Z_REFERENCE = {
    'session_sign_acf_sum_1_32': (
        'full continuous half-day session (thousands of trades) sum of trade-sign autocorrelations over lags 1..32; '
        'large-sample null 0.0 for independent signs; >0 = multi-decade metaorder splitting persistence '
        '(free of 256-window demeaning attenuation)'
    ),
    'session_flow_vr_32_4': (
        'full continuous half-day session per-trade variance ratio of 32- vs 4-trade signed-flow sums; '
        'large-sample null 1.0 for uncorrelated signs; >1 = long-horizon order-flow persistence'
    ),
}
MARKET_SESSION_Z_KEYS = tuple(MARKET_SESSION_Z_REFERENCE)
D_GROUPS = (
    ('nll_overview', ('val_nll_total', 'event_nll', 'level_nll', 'size_nll')),
    ('timing_clustering', ('dt_nll', 'zero_wait_rate_error', 'interarrival_cv2_rel_error')),
    ('rollout_viability', ('exhausted_replicate_rate', 'available_quote_fraction')),
    ('flow_memory', ('sign_acf_abs_error', 'memory_gap_64')),
    ('impact_response', ('counterfactual_impact_mae', 'post_stop_relaxation_delta')),
    ('drift_stability', ('free_abs_drift_ticks', 'c2_bootstrap_pass_rate')),
)
D_GROUPS_MARKET = (
    ('nll_overview', ('val_nll_total', 'event_nll', 'level_nll', 'size_nll')),
    ('timing_clustering', ('dt_nll', 'zero_wait_rate_error', 'interarrival_cv2_rel_error')),
    ('rollout_viability', ('exhausted_replicate_rate', 'available_quote_fraction')),
    ('flow_memory', ('sign_acf_abs_error', 'memory_gap_64')),
    ('impact_response', ('stylized_impact_mae', 'post_stop_relaxation_delta', 'visible_minus_blind_auc')),
    ('drift_stability', ('free_abs_drift_ticks', 'c2_bootstrap_pass_rate')),
)
D_KEYS = tuple(key for _, keys in D_GROUPS for key in keys)
D_KEYS_MARKET = tuple(key for _, keys in D_GROUPS_MARKET for key in keys)
GREEDY_KEYS = ('val_nll_total', 'counterfactual_impact_mae')
CF = 'counterfactual_impact_mae'
CF_MARKET = 'stylized_impact_mae'
OMITTED = 'Regime statistics omitted in this control condition; rely on model residuals and structural boundaries.'
ZERO_RESIDUAL_D = (
    'Omitted in zero-residual prior generalization test: '
    'design architecture directly from Market Data Profile Z and structural principles.'
)

SEED_SOURCE = '''from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection

class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        return self.gru(x)[0]

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        return h[0], h[0]
'''

SYSTEM = '''You are studying a causal limit-order-book world model. Diagnose structure in the market data profile and model residuals, then propose one substantive tensor operator change to the current parent and register a falsifiable prediction BEFORE seeing results. The objective is accurate response to a fixed external order, retaining likelihood and valid quotes. Use only causal StepObservation, not future outcomes. CandidateLOBWorldModel must subclass LOBWorldModel, implement sequence_context, step_context and head_logits (or inherit ProbeBase); legal four heads, finite gradients, <=28000 trainable parameters.
Exact tensor contract:
- step_context(self, obs: StepObservation, state): obs.book_ticks and obs.book_shares each [B, 2, 10]; side axis 0=bid, 1=ask, level axis 0..9 (20 elements per sample, NEVER reshape/view to just 10). obs.previous_event [B, 4]; obs.is_own [B]. Return (context, next_state), context [B, 60].
- sequence_context(self, obs: StepObservation): obs.book_ticks and obs.book_shares each [B, T, 2, 10], obs.previous_event [B, T, 4], obs.is_own [B, T]. Return [B, T, 60], numerically equivalent to successive step_context calls.
- Recurrent state may be [B, 60] or tensors/tuples/dicts totaling <=60 real scalars per sample, e.g. [B, 10, 6] or ([B, 40], [B, 2, 10]). ProbeBase.raw_features returns 75 features; inherited heads consume 60 context features.
Available stochopia.neural.probe_features helpers: input_projection, level_inputs, advect_level_state, previous_flow, volume_clock; torch and standard mathematical primitives permitted. Use torch.int64 for integer dtype. No file/network operations. Do not merely tune constants or choose a prewritten probe. No extra retries.'''

SYSTEM_CALIBRATED = '''You are studying a causal limit-order-book world model. Diagnose structure in the market data profile and model residuals, then propose one substantive tensor operator change to the current parent and register a falsifiable prediction BEFORE seeing results. Use only causal StepObservation, not future outcomes. CandidateLOBWorldModel must subclass LOBWorldModel, implement sequence_context, step_context and head_logits (or inherit ProbeBase without changing head_logits(self, context, stage, prior) 4-arg signature); legal four heads, finite gradients, <=28000 trainable parameters (B0 baseline already uses 24244/28000 params, leaving 3756 free params unless encoder/GRU width is reduced).
Exact tensor & runtime contract:
- step_context(self, obs: StepObservation, state): obs.book_ticks and obs.book_shares are int64 [B, 2, 10] (cast .to(dtype) before float/Linear/mean ops; side 0=bid, 1=ask, level 0..9 = 20 elements per sample, NEVER reshape/view to just 10). obs.previous_event int64 [B, 4]; obs.is_own bool [B]. Return (context, next_state) with context [B, 60].
- sequence_context(self, obs: StepObservation): obs.book_ticks and obs.book_shares [B, T, 2, 10], obs.previous_event [B, T, 4], obs.is_own [B, T]. Return [B, T, 60], numerically equivalent (atol<=1e-5) to successive step_context calls. StepObservation is a NamedTuple (NEVER slice obs[:, t]; call self.raw_features(obs) / level_inputs(obs, dtype) / previous_flow(obs) on full obs first, or slice each tensor field obs.book_ticks[:, t] explicitly). Prefer vectorized sequence ops (e.g. nn.GRU over [B, T, D] matches step_context nn.GRU over [B, 1, D] automatically) to pass the B=4,T=256 <=2.5s wall-clock gate check; avoid slow nested Python loops.
- Recurrent state totaling <=60 real scalars per sample, e.g. [B, 60], [B, 10, 6], or ([B, 40], [B, 2, 10]). ProbeBase.raw_features(obs) returns float [..., 75]; inherited heads consume [..., 60].
Exact stochopia.neural.probe_features signatures: input_projection(out_dim: int) -> nn.Linear(75, out_dim); level_inputs(obs, dtype: torch.dtype) -> Tensor[..., 10, 5] (BOTH obs and dtype required); advect_level_state(latent_b_10_6, prev_touch_b_2, cur_touch_b_2) -> Tensor[B, 10, 6]; previous_flow(obs) -> Tensor[..., 1]; volume_clock(obs) -> Tensor[..., 1]. Use torch.nn.functional as F (e.g. F.softplus, never from torch import softplus) and torch.int64. No source-length token cap; capacity is governed strictly by params<=28000 and state<=60. No file/network operations. No extra retries.'''

OBJECTIVE = '''[5. Objective & Output Schema]
Deltas: candidate minus parent on paired days. Guardrails always: dNLL<=+0.005, dExhaust<=+0.05.
Response measured on >=6 common valid days: promote if dResponse<=-0.010 tick, or |dResponse|<0.010 with dExhaust<=-0.10 or dNLL<=-0.008 (objective_improvement).
With <6 common valid response days: promote only if dExhaust<=-0.10 and surviving point dResponse<=+0.50 tick when present (viability_recovery). NA means unavailable, never zero.
Reply with one JSON fenced block, then one complete Python fenced block. JSON keys:
data_regime_diagnosis: structure in the data profile or residuals worth exploiting, with evidence;
selected_card_ids: related catalog IDs (C01..C10), primary first, at most three; [] for an open structure outside the catalog;
regime_hypothesis: the mathematical mechanism, and the data conditions where it should be ineffective or harmful;
target_metric: val_nll_total | dt_nll | event_nll | level_nll | size_nll | zero_wait_rate_error | interarrival_cv2_rel_error | exhausted_replicate_rate | sign_acf_abs_error | counterfactual_impact_mae | free_abs_drift_ticks;
expected_direction: decrease | increase;
weaker_when_z_metric: sign_acf_sum_1_32 | flow_vr_32_4 | trade_to_top1_depth | midprice_shift_rate | cancel_to_limit_ratio | zero_wait_prob | interarrival_cv2 | book_imbalance_bias | flow_sign_bias;
weaker_when_z_direction: lower | higher (when weaker_when_z_metric is lower or higher, the expected improvement on target_metric should weaken toward zero or worsen);
unfold_ids: optional, up to two ledger IDs to expand.'''

OBJECTIVE_MARKET = '''[5. Objective & Output Schema]
Deltas: candidate minus parent on paired days. Guardrails always: dNLL<=+0.005, dExhaust<=+0.05.
Response measured on >=6 common valid days: promote if dResponse<=-0.010 tick, or |dResponse|<0.010 with dExhaust<=-0.10 or dNLL<=-0.008 (objective_improvement).
With <6 common valid response days: promote only if dExhaust<=-0.10 and surviving point dResponse<=+0.50 tick when present (viability_recovery). NA means unavailable, never zero.
Reply with one JSON fenced block, then one complete Python fenced block. JSON keys:
data_regime_diagnosis: structure in the data profile or residuals worth exploiting, with evidence;
selected_card_ids: related catalog IDs (C01..C10), primary first, at most three; [] for an open structure outside the catalog;
regime_hypothesis: the mathematical mechanism, and the data conditions where it should be ineffective or harmful;
target_metric: val_nll_total | dt_nll | event_nll | level_nll | size_nll | zero_wait_rate_error | interarrival_cv2_rel_error | exhausted_replicate_rate | sign_acf_abs_error | stylized_impact_mae | free_abs_drift_ticks;
expected_direction: decrease | increase;
weaker_when_z_metric: sign_acf_sum_1_32 | flow_vr_32_4 | trade_to_top1_depth | midprice_shift_rate | cancel_to_limit_ratio | zero_wait_prob | interarrival_cv2 | book_imbalance_bias | flow_sign_bias | session_sign_acf_sum_1_32 | session_flow_vr_32_4;
weaker_when_z_direction: lower | higher (when weaker_when_z_metric is lower or higher, the expected improvement on target_metric should weaken toward zero or worsen);
unfold_ids: optional, up to two ledger IDs to expand.'''

OBJECTIVE_MARKET_CALIBRATED = '''[5. Objective & Output Schema]
Deltas: candidate minus parent on paired days. Guardrails always: dNLL<=+0.005, dExhaust<=+0.05 (and surviving point dStylizedImpact<=+0.50 tick when present).
Two-tier real-market evaluation hierarchy:
- Tier 1 (Primary model-free generative & microstructural stability truth): promote if dNLL<=-0.008 or dExhaust<=-0.10 under guardrails (tier1_generative_stability / viability_recovery), without forcing overfitting to a fixed square-root propagator slope.
- Tier 2 (Secondary square-root propagator stylized plausibility proxy): with >=6 common valid days, promote if dStylizedImpact<=-0.010 tick under guardrails (tier2_stylized_response). NA means unavailable, never zero.
Reply with one JSON fenced block, then one complete Python fenced block. JSON keys:
data_regime_diagnosis: structure in the data profile or residuals worth exploiting, with evidence;
selected_card_ids: related catalog IDs (C01..C10), primary first, at most three; [] for an open structure outside the catalog;
regime_hypothesis: the mathematical mechanism, and the data conditions where it should be ineffective or harmful;
target_metric: val_nll_total | dt_nll | event_nll | level_nll | size_nll | zero_wait_rate_error | interarrival_cv2_rel_error | exhausted_replicate_rate | sign_acf_abs_error | stylized_impact_mae | free_abs_drift_ticks;
expected_direction: decrease | increase;
weaker_when_z_metric: sign_acf_sum_1_32 | flow_vr_32_4 | trade_to_top1_depth | midprice_shift_rate | cancel_to_limit_ratio | zero_wait_prob | interarrival_cv2 | book_imbalance_bias | flow_sign_bias | session_sign_acf_sum_1_32 | session_flow_vr_32_4;
weaker_when_z_direction: lower | higher (when weaker_when_z_metric is lower or higher, the expected improvement on target_metric should weaken toward zero or worsen);
unfold_ids: optional, up to two ledger IDs to expand.'''


@dataclass(frozen=True)
class View:
    arm: Arm
    env_id: str
    z: Mapping[str, Any] | None
    market: bool = False
    zero_residual: bool = False
    calibrated_market: bool = False

    @property
    def greedy(self) -> bool:
        return self.arm == 'greedy_score_llm'

    @property
    def use_cards(self) -> bool:
        return not self.greedy and self.arm != 'no_llm'

    @property
    def impact_metric(self) -> str:
        return CF_MARKET if self.market else CF


def source_hash(source: str) -> str:
    return sha256(source.encode()).hexdigest()


def _level_text(value: object) -> str:
    return format(value, '.6g') if type(value) in (int, float) else 'NA'


def finite_window_nulls(n_trades: float) -> dict[str, float]:
    """Pure-mathematical finite-sample expectations for i.i.d. symmetric signs of length n >= 33."""
    n = float(n_trades)
    if not isfinite(n) or n < 33.0:
        raise ValueError('finite_window_nulls requires n_trades >= 33')
    acf_exact = -(32.0 * n - 528.0) / (n * (n - 1.0))
    acf_approx = -32.0 / n
    n_int = max(33, int(round(n)))

    def _norm_var(length: int) -> float:
        m = n_int - length + 1
        cov_sum = m * length + 2 * sum((m - d) * (length - d) for d in range(1, min(length, m)))
        return 1.0 - cov_sum / (length * m * m)

    vr_analytical = _norm_var(32) / _norm_var(4)
    return {
        'sign_acf_sum_1_32': acf_exact,
        'sign_acf_sum_approx': acf_approx,
        'flow_vr_32_4': vr_analytical,
        'flow_sign_bias': sqrt(2.0 / (pi * n)),
    }


def _z_reference_for(n_trades: float | None) -> tuple[str, dict[str, str]]:
    if n_trades is None:
        return Z_PREAMBLE, dict(Z_REFERENCE)
    nulls = finite_window_nulls(n_trades)
    preamble = (f'Per 256-event training window (n ~ {n_trades:.1f} aggressive trades), '
                'then median and IQR across windows.')
    ref = dict(Z_REFERENCE)
    ref['sign_acf_sum_1_32'] = (
        'sum of trade-sign autocorrelations over event lags 1..32; 0 for independent signs, '
        f'finite-window null -(32n-528)/(n(n-1)) = {nulls["sign_acf_sum_1_32"]:.3f} '
        f'(~ -32/n = {nulls["sign_acf_sum_approx"]:.3f}) at n={n_trades:.1f}; '
        'higher = multi-lag directional persistence'
    )
    ref['flow_vr_32_4'] = (
        'per-trade variance ratio of 32- vs 4-trade signed-flow sums; 1.0 asymptotically for uncorrelated signs, '
        f'finite-window null about {nulls["flow_vr_32_4"]:.3f} at n={n_trades:.1f}; '
        'higher = multi-step persistence, lower = mean reversion'
    )
    ref['flow_sign_bias'] = (
        'in [0, 1]; |session mean| of buy(+1)/sell(-1) signs; 0 in expectation under balanced flow, '
        f'about sqrt(2/(pi*n)) = {nulls["flow_sign_bias"]:.3f} at n={n_trades:.1f} for independent signs'
    )
    return preamble, ref


def _z_text(z: Mapping[str, Any] | None, *, n_trades: float | None = None, calibrated_market: bool = False) -> str:
    if z is None:
        return OMITTED
    raw_n = n_trades if n_trades is not None else z.get('mean_window_trades')
    eff_n = float(raw_n) if type(raw_n) in (int, float) and isfinite(raw_n) and float(raw_n) >= 33.0 else None
    preamble, ref_map = _z_reference_for(eff_n)
    exp_ref = z.get('szse_exp_pool_ref') if isinstance(z.get('szse_exp_pool_ref'), Mapping) else None
    if calibrated_market and exp_ref is not None:
        ref_cal = dict(ref_map)
        for k in ('sign_acf_sum_1_32', 'flow_vr_32_4'):
            ref_cal[k] = (
                ref_cal[k]
                .replace('multi-lag directional persistence',
                         'finite-lag directional persistence & multi-scale autocorrelation (lags 1..32, not asymptotic non-integrable long memory)')
                .replace('multi-step persistence',
                         'finite-scale directional persistence & multi-scale autocorrelation')
            )
        sess_ref = {
            'session_sign_acf_sum_1_32': (
                'full continuous half-day session sum of trade-sign autocorrelations over finite lags 1..32; '
                'Theoretical i.i.d. Null = 0.0; >0 indicates directional persistence & multi-scale autocorrelation '
                'from order splitting (finite-lag empirical persistence, not asymptotic non-integrable long memory)'
            ),
            'session_flow_vr_32_4': (
                'full continuous half-day session per-trade variance ratio of 32- vs 4-trade signed-flow sums; '
                'Theoretical i.i.d. Null = 1.0; >1 indicates multi-scale directional persistence & autocorrelation'
            ),
        }
        lines = [
            preamble,
            'metric | median | IQR | SZSE Exp-Pool Median [Q25, Q75] | Theoretical i.i.d. Null & Interpretation',
        ]
        for key in Z_KEYS:
            summary = z[key]
            lines.append(
                f'{key} | {_level_text(summary["median"])} | {_level_text(summary["intraday_iqr"])} | '
                f'{exp_ref[key]} | {ref_cal[key]}'
            )
        for key, desc in sess_ref.items():
            if key in z and isinstance(z[key], Mapping):
                summary = z[key]
                lines.append(
                    f'{key} | {_level_text(summary["median"])} | {_level_text(summary["intraday_iqr"])} | '
                    f'{exp_ref[key]} | {desc}'
                )
        return '\n'.join(lines)

    lines = [preamble, 'metric | median | IQR | reference_and_interpretation']
    for key in Z_KEYS:
        summary = z[key]
        lines.append(f'{key} | {_level_text(summary["median"])} | {_level_text(summary["intraday_iqr"])} | {ref_map[key]}')
    for key, ref in MARKET_SESSION_Z_REFERENCE.items():
        if key in z and isinstance(z[key], Mapping):
            summary = z[key]
            lines.append(f'{key} | {_level_text(summary["median"])} | {_level_text(summary["intraday_iqr"])} | {ref}')
    return '\n'.join(lines)


def _d_text(view: View, result: Json) -> str:
    if view.zero_residual:
        return ZERO_RESIDUAL_D
    levels = result['aggregate']
    if view.greedy:
        greedy_keys = ('val_nll_total', view.impact_metric)
        return '\n'.join(f'{key}: {_level_text(levels.get(key))}' for key in greedy_keys)
    impact_key = view.impact_metric
    support = result.get('support', {}).get(impact_key, {})
    groups = D_GROUPS_MARKET if view.market else D_GROUPS
    lines = []
    for group, keys in groups:
        values = []
        for key in keys:
            value = f'{key}={_level_text(levels.get(key))}'
            if key == impact_key and 'paired_days' in support:
                value += f' ({support["paired_days"]}/{support["registered_days"]} valid days)'
            values.append(value)
        lines.append(f'{group}: ' + ', '.join(values))
    return '\n'.join(lines)


def _sections(view: View, parent_id: str, source: str, result: Json,
              cards: Sequence[PriorCard]) -> tuple[str, str]:
    """Data first; the three isomorphic arms differ only inside section 1."""
    cards_text = '\n\n'.join(card.render() for card in cards) or 'None.'
    objective = (
        OBJECTIVE_MARKET_CALIBRATED if view.calibrated_market
        else OBJECTIVE_MARKET if view.market else OBJECTIVE
    )
    z_block = _z_text(view.z, calibrated_market=view.calibrated_market)
    if view.calibrated_market:
        cap_header = (
            f'{parent_id} | params={result["params"]}/28000 state={result["state"]}/60 '
            '(B0 uses 24244/28000 params; vectorized nn.GRU(x)[0] matches step_context gru(x.unsqueeze(1), h0) '
            'without slow Python loops)'
        )
    else:
        cap_header = f'{parent_id} | params={result["params"]} state={result["state"]}'
    if view.zero_residual:
        head = (f'Anonymous environment: {view.env_id}\n'
                f'[1. Market Data Profile Z]\n{z_block}\n\n'
                f'[2. Prior Mechanism Catalog (C01-C10, Open Reference)]\n{cards_text}\n\n'
                f'[3. Core Parent Residuals D]\n{_d_text(view, result)}')
        tail = (f'\n\n[4. Base Template Source Code]\n{cap_header}\n'
                f'```python\n{source.rstrip()}\n```\n\n{objective}')
        return head, tail
    head = (f'Anonymous environment: {view.env_id}\n'
            f'[1. Market Data Profile Z]\n{z_block}\n\n'
            f'[2. Prior Mechanism Catalog (C01-C10, Open Reference)]\n{cards_text}\n\n'
            f'[3. Core Parent Residuals D & Trial Ledger]\n{_d_text(view, result)}\n')
    tail = (f'\n\n[4. Current Parent Source Code]\n{cap_header}\n'
            f'```python\n{source.rstrip()}\n```\n\n{objective}')
    return head, tail


def _greedy_history(ledger: FoldingLedger, impact_metric: str = CF) -> str:
    lines = []
    for row in ledger.records:
        delta = row.get('deltas', {})
        def estimate(key: str) -> object:
            item = delta.get(key)
            return item.get('estimate') if isinstance(item, dict) else item
        lines.append(f'{row["cand_id"]} {row["outcome"]}: '
                     f'dNLL={_level_text(estimate("val_nll_total"))}, '
                     f'dCF={_level_text(estimate(impact_metric))}')
    return '\n'.join(lines)


def build_messages(view: View, parent_id: str, source: str, result: Json,
                   cards: Sequence[PriorCard], ledger: FoldingLedger | None,
                   unfold_ids: Sequence[str], count: Callable[[Messages], int]) -> tuple[Messages, int]:
    """Show the complete parent, D, Z and catalog; fold only the optional ledger history."""
    head, tail = _sections(view, parent_id, source, result, cards)
    sys_prompt = SYSTEM_CALIBRATED if view.calibrated_market else SYSTEM
    if view.zero_residual:
        messages: Messages = [{'role': 'system', 'content': sys_prompt},
                              {'role': 'user', 'content': head + tail}]
        total = count(messages)
        if total > PROMPT_CAP:
            raise ValueError('zero-residual prompt exceeds prompt budget')
        return messages, total
    assert ledger is not None
    def packets(history: str) -> Messages:
        return [{'role': 'system', 'content': sys_prompt},
                {'role': 'user', 'content': head + '\nTrial ledger:\n' + history + tail}]
    minimum = count(packets(''))
    if minimum > PROMPT_CAP:
        raise ValueError('complete parent and required context exceed prompt budget')
    if view.greedy:
        history = _greedy_history(ledger, view.impact_metric)
        if count(packets(history)) > PROMPT_CAP:
            history = ''
    else:
        # The ledger only offers rows whose in-context token cost still fits.
        history = ledger.render(parent_id, tuple(unfold_ids), max_tokens=PROMPT_CAP - minimum,
                                token_count=lambda text: count(packets(text)) - minimum)
    messages = packets(history)
    return messages, count(messages)


def prediction_verdict(prediction: Json, paired: Json) -> str:
    """Directional confidence requires the complete 95% interval on one side of zero."""
    metric = paired.get(prediction['target_metric'], {})
    interval = metric.get('interval')
    if interval is None:
        return 'INCONCLUSIVE'
    lo, hi = interval
    if prediction['expected_direction'] == 'decrease':
        return 'SUPPORTED' if hi < 0 else 'REFUTED' if lo > 0 else 'INCONCLUSIVE'
    return 'SUPPORTED' if lo > 0 else 'REFUTED' if hi < 0 else 'INCONCLUSIVE'


def deterministic_proposal(round_number: int) -> Proposal:
    names = ('gru-multiscale', 'gru-surprise', 'matrix-noshift', 'matrix-advect',
             'flat-readoutgate', 'selective-ssm')
    name = names[(round_number - 1) % len(names)]
    # Explicit constructor keeps a deterministic, actual variant instead of a class alias.
    source = ('from stochopia.neural.probes import make_probe\n'
              'from stochopia.neural.lob_interface import LOBWorldModel\n'
              'class CandidateLOBWorldModel(LOBWorldModel):\n'
              '    def __new__(cls):\n'
              f'        return make_probe({name!r})\n')
    metric = 'exhausted_replicate_rate' if name.startswith('matrix') else 'counterfactual_impact_mae'
    z_metric = ('midprice_shift_rate' if name.startswith('matrix')
                else 'interarrival_cv2' if name == 'selective-ssm' else 'sign_acf_sum_1_32')
    pred = StructuredPrediction(data_regime_diagnosis='Fixed probe sequence.', selected_card_ids=(),
                                regime_hypothesis='Fixed probe sequence.', target_metric=metric,
                                expected_direction='decrease', weaker_when_z_metric=z_metric,
                                weaker_when_z_direction='lower')
    return Proposal(source=source, prediction=pred)


# --- Round execution; no evaluator receives prompt or Z ---

class DiscoveryLoop:
    def __init__(self, *, view: View, root: Path, seed_result: Json,
                 evaluator: Callable[[str], Json], pair: Callable[[Json, Json], Json],
                 count: Callable[[Messages], int], transport: Transport | None = None,
                 guard: CallBudgetGuard | None = None, rounds: int = 6,
                 should_stop: Callable[[], bool] = lambda: False, call_prefix: str | None = None,
                 replicate_id: str = 'rep_0') -> None:
        self.view, self.root, self.seed_result = view, root, seed_result
        self.evaluator, self.pair, self.count = evaluator, pair, count
        self.transport, self.guard, self.rounds = transport, guard, rounds
        self.should_stop, self.replicate_id = should_stop, replicate_id
        self.call_prefix = call_prefix if call_prefix is not None else f'{view.env_id}/{view.arm}'
        self.ledger = FoldingLedger(root, impact_metric=view.impact_metric)
        if not self.ledger.records:
            self.ledger.append({'cand_id': 'B0', 'parent_id': '', 'outcome': 'SEED',
                                'source': SEED_SOURCE, 'levels': seed_result['aggregate'],
                                'parameters': seed_result['params'], 'state_scalars': seed_result['state'],
                                'source_sha256': source_hash(SEED_SOURCE), 'evaluation': seed_result})

    def cards(self, round_number: int) -> list[PriorCard]:
        return shuffled_cards(self.view.env_id, self.replicate_id, round_number) if self.view.use_cards else []

    def run(self) -> Json:
        parent_id, parent_source, parent = 'B0', SEED_SOURCE, self.seed_result
        unfold: Sequence[str] = ()
        # Reconstruct only already completed rounds; no replayed requests.
        for row in self.ledger.records[1:]:
            unfold = tuple(row.get('unfold_ids', ()))
            if row['outcome'] == 'PROMOTED':
                parent_id, parent_source, parent = row['cand_id'], row['source'], row['evaluation']
        completed = len(self.ledger.records) - 1
        for number in range(completed + 1, self.rounds + 1):
            if self.should_stop():
                raise RuntimeError('study interrupted before another proposal')
            cid = f'c{number:02d}'
            cards = self.cards(number)
            messages, tokens = build_messages(self.view, parent_id, parent_source, parent,
                                               cards, self.ledger, unfold, self.count)
            order = [item.card_id for item in cards]
            record: Json = {'round': number, 'cand_id': cid, 'parent_id': parent_id,
                            'parent_source': parent_source, 'prompt': messages, 'prompt_tokens': tokens,
                            'card_order': order, 'outcome': 'INVALID_PROPOSAL', 'promotion_reason': None,
                            'source': '', 'raw_reply': '', 'prediction': {}, 'deltas': {}, 'levels': {},
                            'selected_card_ids': [], 'unfold_ids': [], 'parameters': None, 'state_scalars': None}
            directory = self.root / 'preregistered'
            directory.mkdir(parents=True, exist_ok=True)
            atomic_write_json(directory / f'{cid}-request.json', {'messages': messages, 'tokens': tokens,
                              'parent_id': parent_id, 'card_order': order, 'parent_sha256': source_hash(parent_source)})
            try:
                if self.view.arm == 'no_llm':
                    proposal = deterministic_proposal(number)
                else:
                    if self.transport is None or self.guard is None:
                        raise RuntimeError('language-model arm requires a metered transport')
                    call_id = f'{self.call_prefix}/{cid}'
                    reply = self.guard.result(call_id, messages=messages)
                    if reply is None:
                        reply = self.guard.call(self.transport, messages, call_id=call_id)
                    record['raw_reply'] = reply.text
                    record['usage'] = {'input_tokens': reply.input_tokens, 'output_tokens': reply.output_tokens}
                    if reply.error:
                        raise ValueError(reply.error)
                    proposal = parse_proposal(reply.text, market=self.view.market)
                record['source'] = proposal.source
                prediction = asdict(proposal.prediction)
                record['prediction'] = prediction
                record['selected_card_ids'] = list(prediction['selected_card_ids'])
                unfold_next = tuple(prediction.get('unfold_ids', ()))
                if any(key not in {row['cand_id'] for row in self.ledger.records} for key in unfold_next):
                    raise ValueError('unknown unfold node')
                record['unfold_ids'] = list(unfold_next)
                atomic_write_json(directory / f'{cid}-prediction.json', {'prediction': prediction,
                                  'source_sha256': source_hash(proposal.source)})
                duplicate = find_duplicate(proposal.source, self.ledger.evaluated_sources())
                if duplicate is not None:
                    record['outcome'] = 'DUPLICATE_REJECTED'
                    record['duplicate'] = asdict(duplicate)
                else:
                    candidate = self.evaluator(proposal.source)
                    record['evaluation'] = candidate
                    record['source_sha256'] = source_hash(proposal.source)
                    record['parameters'] = candidate.get('params')
                    record['state_scalars'] = candidate.get('state')
                    if candidate['status'] != 'VALID':
                        record['outcome'] = candidate['status']
                        record['error'] = candidate.get('error')
                    else:
                        paired = self.pair(candidate, parent)
                        record['levels'] = candidate['aggregate']
                        record['deltas'] = paired
                        record['prediction_verdict'] = prediction_verdict(prediction, paired)
                        record['outcome'], record['promotion_reason'] = promotion_decision(
                            parent['aggregate'], candidate['aggregate'], paired,
                            impact_metric=self.view.impact_metric,
                            market_calibrated=self.view.calibrated_market)
            except BudgetExceededError as exc:
                record['outcome'] = 'INTERRUPTED_CALL'
                record['error'] = str(exc)
            except ProviderAttemptError as exc:
                record['outcome'] = 'PROVIDER_ERROR'
                record['raw_reply'] = exc.raw_reply or ''
                record['error'] = str(exc)
                record['usage'] = {'input_tokens': exc.input_tokens, 'output_tokens': exc.output_tokens}
                if exc.status_code in (401, 403):
                    raise RuntimeError('provider authentication failed during the registered study') from exc
            except ValueError as exc:
                record['error'] = str(exc)
            finally:
                self.ledger.append(record)
            print(f'ROUND {self.call_prefix}/{cid} {record["outcome"]}', flush=True)
            if record['outcome'] == 'PROMOTED':
                parent_id, parent_source, parent = cid, record['source'], record['evaluation']
            unfold = tuple(record['unfold_ids'])
        return {'final_id': parent_id, 'final_sha256': source_hash(parent_source), 'rounds': self.rounds,
                'records': self.ledger.records}
