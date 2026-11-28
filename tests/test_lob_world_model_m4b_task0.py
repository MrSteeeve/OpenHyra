"""Offline Task 0 unit tests for P2-M4b market evaluator, dual-scale Z, zero-residual prompts, and anonymization."""
from __future__ import annotations

import json
from pathlib import Path
import pytest

from tasks.lob_world_model import market_eval
from tasks.lob_world_model.discovery_loop import (
    D_KEYS_MARKET, SEED_SOURCE, ZERO_RESIDUAL_D, View, _z_text, build_messages,
)
from tasks.lob_world_model.folding_ledger import STYLIZED_CF, FoldingLedger, promotion_decision
from tasks.lob_world_model.prior_cards import shuffled_cards
from tasks.lob_world_model.proposal import ProposalFormatError, parse_proposal
from tasks.lob_world_model.synthetic_stats import paired_summary
from tasks.lob_world_model.szse_discovery_eval import (
    ALL_ANONYMOUS_IDS, EXP_ANONYMOUS_IDS, EXP_SHUFFLED_Z_SOURCE,
    UNSEEN_ANONYMOUS_IDS, UNSEEN_SHUFFLED_Z_SOURCE, assert_zero_identity_leak, build_market_z,
)


def _count(messages: list[dict[str, str]]) -> int:
    return 96 + sum((len(m["content"]) + 2) // 3 for m in messages)


def test_market_evaluator_accepts_m4a_11_stocks_and_16_12_20_calendar(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    locked_path = root / "artifacts" / "p2-m4a-szse-stratification" / "locked_m4_manifest.json"
    locked = json.loads(locked_path.read_text(encoding="utf-8"))
    cal = locked["calendar"]
    market = tmp_path / "m4-market"
    market.mkdir()
    (market / "manifest.json").write_text(json.dumps({
        "schema": "stochopia-p2-m4-v1",
        "train_dates": cal["train_dates"],
        "dev_dates": cal["dev_dates"],
        "test_dates": cal["planned_holdout_test_dates"],
        "replacement_test_dates": cal["replacement_test_dates"],
        "symbols": locked["pools"]["all_locked_symbols"],
    }), encoding="utf-8")

    # Supports non-legacy symbols (e.g. 000725.SZ, 002024.SZ with holdout replacement 20170808)
    ev_dev = market_eval.MarketEvaluator(market, "000725.SZ", locked_manifest_path=locked_path)
    assert len(ev_dev.train_dates) == 16 and len(ev_dev.dev_dates) == 12
    eff_002024 = tuple(locked["stocks"]["002024.SZ"]["effective_holdout_test_dates"])
    ev_test = market_eval.MarketEvaluator(
        market, "002024.SZ", locked_manifest_path=locked_path, authorized_test_dates=eff_002024,
    )
    assert ev_test.authorized_test_dates == eff_002024
    with pytest.raises(ValueError, match="effective_holdout_test_dates"):
        market_eval.MarketEvaluator(
            market, "002024.SZ", locked_manifest_path=locked_path,
            authorized_test_dates=tuple(cal["planned_holdout_test_dates"]),
        )


def test_dual_scale_z_and_zero_leakage_across_all_11_locked_stocks(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    locked = json.loads((root / "artifacts" / "p2-m4a-szse-stratification" / "locked_m4_manifest.json").read_text())
    parent_res = {
        "status": "VALID",
        "aggregate": {k: 0.25 for k in D_KEYS_MARKET},
        "support": {"stylized_impact_mae": {"paired_days": 12, "registered_days": 12}},
        "params": 22295,
        "state": 60,
    }
    # Exploration prompts: d_only, true_z_d, shuffled_z_d are isomorphic outside section 1 and leak zero identity
    for code, anon_id in EXP_ANONYMOUS_IDS.items():
        z_true = build_market_z(locked, code)
        z_shuf = build_market_z(locked, EXP_SHUFFLED_Z_SOURCE[code])
        assert "session_sign_acf_sum_1_32" in _z_text(z_true)
        assert "session_flow_vr_32_4" in _z_text(z_true)
        cards = shuffled_cards(anon_id, "m4b", 1)
        stripped = set()
        for arm, z_val in (("d_only", None), ("true_z_d", z_true), ("shuffled_z_d", z_shuf)):
            ledger = FoldingLedger(tmp_path / f"{anon_id}_{arm}", impact_metric=STYLIZED_CF)
            view = View(arm, anon_id, z_val, market=True)
            msgs, tok = build_messages(view, "B0", SEED_SOURCE, parent_res, cards, ledger, (), _count)
            assert tok <= 4500
            assert_zero_identity_leak(msgs)
            u = msgs[1]["content"]
            assert "stylized_impact_mae=" in u and "visible_minus_blind_auc=" in u
            assert "counterfactual_impact_mae" not in u
            head, rest = u.split("[1. Market Data Profile Z]\n", 1)
            _, tail = rest.split("\n\n[2. Prior Mechanism Catalog", 1)
            stripped.add(head + tail)
        assert len(stripped) == 1

    # Unseen zero-residual prompts: true_z_only vs shuffled_z_only isomorphic outside Z and omit residuals D
    template_res = {"params": 22295, "state": 60, "aggregate": {}}
    for code, anon_id in UNSEEN_ANONYMOUS_IDS.items():
        z_true = build_market_z(locked, code)
        z_shuf = build_market_z(locked, UNSEEN_SHUFFLED_Z_SOURCE[code])
        cards = shuffled_cards(anon_id, "prior_exam", 1)
        m_true, t1 = build_messages(
            View("true_z_only", anon_id, z_true, market=True, zero_residual=True),
            "B0", SEED_SOURCE, template_res, cards, None, (), _count,
        )
        m_shuf, t2 = build_messages(
            View("shuffled_z_only", anon_id, z_shuf, market=True, zero_residual=True),
            "B0", SEED_SOURCE, template_res, cards, None, (), _count,
        )
        assert t1 <= 4500 and t2 <= 4500
        assert_zero_identity_leak(m_true)
        assert_zero_identity_leak(m_shuf)
        assert ZERO_RESIDUAL_D in m_true[1]["content"]
        assert "Trial ledger:" not in m_true[1]["content"]
        h1, r1 = m_true[1]["content"].split("[1. Market Data Profile Z]\n", 1)
        h2, r2 = m_shuf[1]["content"].split("[1. Market Data Profile Z]\n", 1)
        assert h1 == h2 and r1.split("\n\n[2. Prior Mechanism Catalog", 1)[1] == r2.split("\n\n[2. Prior Mechanism Catalog", 1)[1]

    with pytest.raises(ValueError, match="identity leak"):
        assert_zero_identity_leak([{"role": "user", "content": "Stock 000725.SZ has locked touch"}])
    with pytest.raises(ValueError, match="identity leak"):
        assert_zero_identity_leak([{"role": "user", "content": "京东方 thick queue"}])
    with pytest.raises(ValueError, match="identity leak"):
        assert_zero_identity_leak([{"role": "user", "content": "Date 20170601"}])


def test_market_proposal_schema_promotion_and_8_child_paired_summary() -> None:
    valid_reply = (
        '```json\n'
        '{"data_regime_diagnosis": "Long session order-splitting persistence.", '
        '"selected_card_ids": ["C03"], '
        '"regime_hypothesis": "Multiscale decay helps when session_sign_acf_sum_1_32 is high.", '
        '"target_metric": "stylized_impact_mae", '
        '"expected_direction": "decrease", '
        '"weaker_when_z_metric": "session_sign_acf_sum_1_32", '
        '"weaker_when_z_direction": "lower", "unfold_ids": []}\n'
        '```\n```python\n' + SEED_SOURCE + '```'
    )
    parsed = parse_proposal(valid_reply, market=True)
    assert parsed.prediction.target_metric == "stylized_impact_mae"
    assert parsed.prediction.weaker_when_z_metric == "session_sign_acf_sum_1_32"
    with pytest.raises(ProposalFormatError):
        parse_proposal(valid_reply, market=False)
    with pytest.raises(ProposalFormatError):
        parse_proposal(valid_reply.replace("stylized_impact_mae", "counterfactual_impact_mae"), market=True)

    parent = {"val_nll_total": 4.2, "exhausted_replicate_rate": 0.2, "stylized_impact_mae": 1.5}
    cand = {"val_nll_total": 4.19, "exhausted_replicate_rate": 0.15, "stylized_impact_mae": 1.45}
    deltas = {
        "val_nll_total": {"estimate": -0.01, "interval": [-0.02, -0.005], "paired_days": 12},
        "exhausted_replicate_rate": {"estimate": -0.05, "interval": [-0.10, 0.0], "paired_days": 12},
        "stylized_impact_mae": {"estimate": -0.05, "interval": [-0.09, -0.01], "paired_days": 12},
    }
    assert promotion_decision(parent, cand, deltas, impact_metric=STYLIZED_CF) == ("PROMOTED", "objective_improvement")

    # 8-child SZSE C2 panel in paired_summary
    def make_panel(offset: float) -> dict:
        return {
            "split": "dev", "env_id": "szse_exp_01",
            "daily": [
                {
                    "trading_date": 20170623 + i, "val_nll_total": 4.0 + offset,
                    "stylized_impact_mae": 1.0 + offset, "exhausted_replicate_rate": 0.0,
                    "c2_child_ticks": [float(k) ** 0.5 + offset for k in range(1, 9)],
                }
                for i in range(12)
            ],
        }

    summary = paired_summary(make_panel(-0.05), make_panel(0.0))
    assert summary["stylized_impact_mae"]["estimate"] == pytest.approx(-0.05)
    assert summary["c2_bootstrap_pass_rate"]["paired_days"] == 12
