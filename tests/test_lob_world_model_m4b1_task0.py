"""Offline Task 0 unit tests for P2-M4b.1 harness de-friction, 5-column train-only Z reference, and 2-tier promotion."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import pytest

from stochopia.data import save_day_slice
from stochopia.sim.queue_reactive_world import generate_dataset, standard_worlds
from tasks.lob_world_model import discovery_loop
from tasks.lob_world_model.call_budget import CallBudgetGuard
from tasks.lob_world_model.contracts import ProviderReply
from tasks.lob_world_model.discovery_loop import (
    D_KEYS_MARKET, PROMPT_CAP, SEED_SOURCE, DiscoveryLoop, View, _z_text, build_messages,
)
from tasks.lob_world_model.folding_ledger import STYLIZED_CF, FoldingLedger, promotion_decision
from tasks.lob_world_model.gate import CandidateGate
from tasks.lob_world_model.prior_cards import load_cards, shuffled_cards
from tasks.lob_world_model.szse_discovery_eval import (
    ALL_ANONYMOUS_IDS, EXP_ANONYMOUS_IDS, UNSEEN_ANONYMOUS_IDS,
    assert_zero_identity_leak, build_calibrated_market_z, build_exp_pool_z_reference,
)


def _count(msgs: list[dict[str, str]]) -> int:
    return 96 + sum((len(m["content"]) + 2) // 3 for m in msgs)


def test_source_token_cap_removed_prompt_cap_8000_and_240_char_gate_error(tmp_path: Path) -> None:
    assert PROMPT_CAP == 8000
    assert not hasattr(discovery_loop, "SOURCE_TOKEN_CAP")

    # Verify a >1,200-token valid candidate source is accepted (not PROMPT_CAPACITY_REJECTED)
    long_comment = "# " + ("detailed mathematical derivation of queue-reactive intensity " * 80) + "\n"
    long_source = (
        long_comment
        + "import torch\nfrom torch import nn\nfrom stochopia.neural.probe_features import ProbeBase, input_projection\n\n"
        "class CandidateLOBWorldModel(ProbeBase):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.encoder = input_projection(28)\n"
        "        self.gate_proj = nn.Linear(28, 28)\n"
        "        self.gru = nn.GRU(28, 60, batch_first=True)\n\n"
        "    def sequence_context(self, obs):\n"
        "        raw = self.encoder(self.raw_features(obs)).tanh()\n"
        "        x = raw * self.gate_proj(raw).sigmoid()\n"
        "        return self.gru(x)[0]\n\n"
        "    def step_context(self, obs, state):\n"
        "        raw = self.encoder(self.raw_features(obs)).tanh()\n"
        "        x = raw * self.gate_proj(raw).sigmoid()\n"
        "        prior = x.new_zeros((x.size(0), 60)) if state is None else state\n"
        "        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))\n"
        "        return h[0], h[0]\n"
    )
    assert _count([{"role": "user", "content": long_source}]) > 1200

    seed_res = {
        "status": "VALID",
        "aggregate": {k: 0.20 for k in D_KEYS_MARKET} | {"val_nll_total": 7.80, "exhausted_replicate_rate": 0.10, "stylized_impact_mae": 1.20},
        "params": 24244, "state": 60,
    }
    cand_res = {
        **seed_res,
        "aggregate": {**seed_res["aggregate"], "val_nll_total": 7.78, "stylized_impact_mae": 1.25},
        "params": 21716, "state": 60,
    }
    deltas = {
        "val_nll_total": {"estimate": -0.02, "interval": [-0.03, -0.01], "paired_days": 12},
        "exhausted_replicate_rate": {"estimate": 0.0, "interval": [0.0, 0.0], "paired_days": 12},
        "stylized_impact_mae": {"estimate": 0.05, "interval": [-0.02, 0.12], "paired_days": 12},
    }
    raw_reply = (
        '```json\n'
        '{"data_regime_diagnosis": "Directional persistence across lags 1..32.", '
        '"selected_card_ids": ["C03"], '
        '"regime_hypothesis": "Compact recurrent width improves NLL.", '
        '"target_metric": "val_nll_total", "expected_direction": "decrease", '
        '"weaker_when_z_metric": "session_sign_acf_sum_1_32", "weaker_when_z_direction": "lower", '
        '"unfold_ids": []}\n```\n```python\n' + long_source + "```"
    )
    guard = CallBudgetGuard(tmp_path / "calls.jsonl", limit=1)
    loop = DiscoveryLoop(
        view=View("d_only", "szse_exp_01", None, market=True, calibrated_market=True),
        root=tmp_path / "track",
        seed_result=seed_res,
        evaluator=lambda src: cand_res,
        pair=lambda c, p: deltas,
        count=_count,
        transport=lambda m, response_json: ProviderReply(raw_reply, 500, 1400),
        guard=guard,
        rounds=1,
    )
    out = loop.run()
    row = out["records"][1]
    # Promoted via Tier-1 generative NLL gain (-0.02 <= -0.008) even though dStylizedCF=+0.05 != 0
    assert row["outcome"] == "PROMOTED"
    assert row["promotion_reason"] == "tier1_generative_stability"

    # Verify gate_error preserves up to 240 chars including exact param count
    ledger = FoldingLedger(tmp_path / "err_ledger", impact_metric=STYLIZED_CF)
    ledger.append({"cand_id": "B0", "parent_id": "", "source": SEED_SOURCE, "outcome": "SEED"})
    long_err = "ValueError: model exceeds max_params (31420 > 28000) " + ("detail " * 30)
    r_err = ledger.append({"cand_id": "c01", "parent_id": "B0", "source": SEED_SOURCE, "outcome": "GATE_REJECTED", "error": long_err})
    assert 120 < len(r_err["gate_error"]) <= 240
    assert "31420 > 28000" in r_err["gate_error"]


def test_five_column_exp_pool_z_uses_exclusively_4_exp_stocks_and_16_train_dates() -> None:
    root = Path(__file__).resolve().parents[1]
    locked = json.loads((root / "artifacts" / "p2-m4a-szse-stratification" / "locked_m4_manifest.json").read_text())
    ref_orig = build_exp_pool_z_reference(locked)

    # Mutate/wipe every unseen stock and every non-train field; reference MUST remain 100% identical
    mutated = copy.deepcopy(locked)
    for sym in UNSEEN_ANONYMOUS_IDS:
        mutated["stocks"].pop(sym, None)
    mutated["calendar"]["dev_dates"] = []
    mutated["calendar"]["planned_holdout_test_dates"] = []
    for sym in EXP_ANONYMOUS_IDS:
        mutated["stocks"][sym].pop("qrec_all48", None)
        mutated["stocks"][sym].pop("effective_holdout_test_dates", None)
    assert build_exp_pool_z_reference(mutated) == ref_orig

    # Check 5-column rendering, zero identity leak, and rigorous directional persistence terminology
    for sym, anon in ALL_ANONYMOUS_IDS.items():
        z_cal = build_calibrated_market_z(locked, sym)
        rendered = _z_text(z_cal, calibrated_market=True)
        header = rendered.splitlines()[1]
        assert header == "metric | median | IQR | SZSE Exp-Pool Median [Q25, Q75] | Theoretical i.i.d. Null & Interpretation"
        assert "directional persistence & multi-scale autocorrelation" in rendered
        assert "not asymptotic non-integrable long memory" in rendered
        msgs, tok = build_messages(
            View("true_z_only", anon, z_cal, market=True, zero_residual=True, calibrated_market=True),
            "B0", SEED_SOURCE, {"params": 24244, "state": 60, "aggregate": {}},
            shuffled_cards(anon, "prior_exam", 1), None, (), _count,
        )
        assert tok <= PROMPT_CAP
        assert "24244/28000" in msgs[1]["content"]
        assert_zero_identity_leak(msgs)

    c03 = next(c for c in load_cards() if c.card_id == "C03")
    assert "directional persistence & autocorrelation" in c03.title


def test_candidate_gate_real_slice_isfinite_and_wallclock_screen(tmp_path: Path) -> None:
    ds = generate_dataset(standard_worlds()["W3_thin_short"], seed=99, train_days=1, eval_days=0)
    slice_path = tmp_path / "sample_train.npz"
    save_day_slice(slice_path, ds.train[0])

    gate_fast = CandidateGate(max_state_dim=60, sample_slice_path=slice_path, max_batch_seconds=2.5)
    assert gate_fast(SEED_SOURCE) is None

    slow_loop = SEED_SOURCE.replace(
        "return self.gru(x)[0]",
        "import time; time.sleep(0.35); return self.gru(x)[0]",
    )
    gate_strict = CandidateGate(max_state_dim=60, sample_slice_path=slice_path, max_batch_seconds=0.20)
    err = gate_strict(slow_loop)
    assert err is not None and "single B=4,T=256 forward+backward took" in err
