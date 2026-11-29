"""Offline unit tests for run_szse_m4b1_study: Task 0b gate lock, 148 quota, Tier-1 promotion, and trajectory alignment."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any
import pytest

from experiments.run_szse_m4b1_study import (
    ARTIFACT_NAME, MODEL_CALL_CAP, MODELS, TOTAL_FORMAL_CALL_CAP, run_study,
)
from stochopia.common import atomic_write_json
from tasks.lob_world_model.discovery_loop import SEED_SOURCE, source_hash
from tasks.lob_world_model.provider_client import BaseLLMClient, ModelConfig
from tasks.lob_world_model.synthetic_stats import summarize_levels
from tasks.lob_world_model.szse_discovery_eval import (
    ALL_ANONYMOUS_IDS, assert_zero_identity_leak, build_calibrated_market_z,
)


def _seed_task0b_gate(artifact: Path, *, unlocked: bool = True) -> None:
    artifact.mkdir(parents=True, exist_ok=True)
    gpt_block = {
        "total_gpt_seed103_timeouts": 15,
        "train_budget_seconds": 900.0,
        "concurrency": {"max_parallel_candidates": 2, "max_worker_procs": 4},
        "survived_valid_count": 10,
        "exceeded_900s_slow_loop_count": 4,
        "diverged_or_runtime_error_count": 1,
        "legacy_promoted_count": 2,
        "calibrated_promoted_count": 4,
        "calibrated_stepping_stone_count": 1,
        "candidates": [
            {
                "slot": f"szse_exp_01/d_only/c{i:02d}",
                "source_sha256": f"{i:064x}",
                "selected_card_ids": ["C03"],
                "b4_t256_gate_passed": i <= 10,
                "b4_t256_gate_note": "PASS (<=2.5s)" if i <= 10 else "single B=4,T=256 forward+backward took 4.8s",
                "replay_900s_status": "VALID" if i <= 10 else "EVALUATION_FAILED",
                "seed_fit_seconds": [85.0, 86.0, 84.0] if i <= 10 else [],
                "calibrated_promotion": "PROMOTED:tier1_generative_stability" if i <= 4 else ("REJECTED" if i <= 10 else None),
                "failure_reason": None if i <= 10 else "TimeoutError: seed 103 exceeded 900s training budget",
                "dev_deltas": {
                    "val_nll_total": {"estimate": -0.015, "interval": [-0.025, -0.005]},
                    "exhausted_replicate_rate": {"estimate": -0.02, "interval": [-0.05, 0.01]},
                    "stylized_impact_mae": {"estimate": 0.01, "interval": [-0.05, 0.08]},
                } if i <= 10 else {},
            }
            for i in range(1, 16)
        ],
    }
    atomic_write_json(artifact / "m4b_timeout_forensics.json", {
        "schema": "szse-m4b1-gpt-timeout-forensics-v1",
        "api_calls": 0,
        "m4b_source_bundle": "p2-m4b-szse-formal",
        **gpt_block,
    })
    atomic_write_json(artifact / "m4b_forensics.json", {
        "schema": "szse-m4b1-task0b-forensics-gate-v1",
        "api_calls": 0,
        "task2_gate_unlocked": unlocked,
        "deepseek_gate_and_capacity_audit": {
            "exploration_gate_rejected_total": 41,
            "exploration_gate_rejected_by_category": {"cat2_capacity_exceeded": 12, "cat3_step_sequence_mismatch": 8, "cat4a_tensor_shape_dtype_or_helper_signature": 21},
            "exploration_gate_rejected_under_calibrated_gate": {"cat2_capacity_exceeded": 12, "cat3_step_sequence_mismatch": 8, "cat4a_tensor_shape_dtype_or_helper_signature": 21},
            "exploration_prompt_capacity_rescued_by_removing_1050_cap": {"passed": 5, "cat2_capacity_exceeded": 6},
            "prior_exam_prompt_capacity_rescued_by_removing_1050_cap": {"passed": 4, "cat2_capacity_exceeded": 4},
            "prior_exam_gate_rejected_by_category": {"cat2_capacity_exceeded": 5},
        },
        "gpt_15_timeout_replay_900s": gpt_block,
    })
    pair_zero = {"estimate": 0.0, "interval": [-0.01, 0.01]}
    pair_neg = {"estimate": -0.18, "interval": [-0.25, -0.11]}
    models_meta = {
        k: {"params": 24000, "state": 60, "source_sha256": f"{idx:064x}"}
        for idx, k in enumerate(("M00_B0", "M10_OpA_cc41", "M01_OpB_ee83", "M11_OpAB", "Aux_C10_KeyedDelta_b182", "Aux_C10_Householder_3187"))
    }
    levels = {}
    for idx, lk in enumerate(("L0_thick", "L1_moderate", "L2_thin", "L3_ultra_thin")):
        p = pair_zero if idx == 0 else pair_neg
        levels[lk] = {
            "meta": {
                "spec": {"q_scale": 360 - idx * 90, "urgent_depth_threshold": 160 if idx == 0 else 0},
                "z_train": {
                    "midprice_shift_rate": {"median": 0.15 * idx},
                    "trade_to_top1_depth": {"median": 0.28 + 0.24 * idx},
                    "sign_acf_sum_1_32": {"median": 0.35},
                    "interarrival_cv2": {"median": 1.02},
                },
            },
            "b0_levels": {"exhausted_replicate_rate": 0.15 * idx, "val_nll_total": 4.2, "counterfactual_impact_mae": 0.8},
            "model_capacities": models_meta,
            "tau_vs_B0": {
                mk: {
                    "exhausted_replicate_rate": p,
                    "val_nll_total": p,
                    "counterfactual_impact_mae": p,
                    "post_stop_relaxation_delta": p,
                }
                for mk in models_meta if mk != "M00_B0"
            },
            "interaction_AB": {
                "exhausted_replicate_rate": {"estimate": -0.005 * idx, "interval": [-0.02, 0.01], "interaction_regime": "ADDITIVE"},
                "val_nll_total": {"estimate": -0.01 * (idx + 1), "interval": [-0.02, -0.002], "interaction_regime": "SUPER_ADDITIVE_SYNERGY"},
                "counterfactual_impact_mae": {"estimate": 0.0, "interval": [-0.01, 0.01], "interaction_regime": "ADDITIVE"},
                "post_stop_relaxation_delta": {"estimate": 0.0, "interval": [-0.01, 0.01], "interaction_regime": "ADDITIVE"},
            },
        }
    atomic_write_json(artifact / "thinness_dose_response.json", {
        "schema": "m4b1-task1-thinness-dose-response-v1",
        "api_calls": 0,
        "levels": levels,
    })


class _MockCalibratedClient(BaseLLMClient):
    """Deterministic fake provider asserting 5-column calibrated Z and emitting >1200-token valid candidates."""

    call_counter: dict[str, int] = {"gpt-6.2-sol": 0, "deepseek-flash": 0}

    def __init__(self, model_name: str, cfg: ModelConfig) -> None:
        super().__init__()
        self.model_name = model_name
        self.cfg = cfg

    async def chat(
        self, messages: list[dict], temperature: float | None = None,
        max_tokens: int | None = None, seed: int | None = None,
    ) -> str:
        self.total_usage["prompt_tokens"] += 1500
        self.total_usage["completion_tokens"] += 500
        self.total_usage["prompt_tokens_reported"] = True
        self.total_usage["completion_tokens_reported"] = True
        self.total_usage["calls"] += 1
        if self.cfg.response_json:
            return '{"ok": true}'
        assert_zero_identity_leak(messages)
        user_txt = messages[1]["content"]
        if "| Metric | Median |" in user_txt:
            assert "SZSE Exp-Pool Median [Q25, Q75]" in user_txt
        assert "params=" in user_txt and "/28000" in user_txt

        _MockCalibratedClient.call_counter[self.model_name] += 1
        idx = _MockCalibratedClient.call_counter[self.model_name]
        card = '["C03"]' if "session_sign_acf_sum_1_32 | 3.638" in user_txt else ('["C04"]' if idx % 3 else '["C01"]')
        z_key = "session_sign_acf_sum_1_32" if card == '["C03"]' else "midprice_shift_rate"
        hidden = 54 if self.model_name == "gpt-6.2-sol" else 50
        # Deliberately include verbose comments so source exceeds legacy 1,050 token limit
        verbose_doc = "\n".join(f"# Calibrated operator documentation line {k}: directional persistence & queue thinness." for k in range(85))
        tag = f"op_{self.model_name.replace('-', '_').replace('.', '_')}_{idx}"
        variant = (
            f"{verbose_doc}\n"
            "import torch\nfrom torch import nn\n"
            "from stochopia.neural.probe_features import ProbeBase, input_projection\n\n"
            "class CandidateLOBWorldModel(ProbeBase):\n"
            "    def __init__(self):\n"
            "        super().__init__()\n"
            f"        self.encoder = input_projection({hidden - idx % 5})\n"
            f"        self.{tag} = nn.Linear({hidden - idx % 5}, {hidden - idx % 5})\n"
            f"        self.gru = nn.GRU({hidden - idx % 5}, 60, batch_first=True)\n\n"
            "    def sequence_context(self, obs):\n"
            f"        x = self.{tag}(self.encoder(self.raw_features(obs)).tanh())\n"
            f"        x = x + {(idx % 5 + 1) * 0.01:.2f} * x.roll(1, dims=-1).tanh()\n"
            "        return self.gru(x)[0]\n\n"
            "    def step_context(self, obs, state):\n"
            f"        x = self.{tag}(self.encoder(self.raw_features(obs)).tanh())\n"
            f"        x = x + {(idx % 5 + 1) * 0.01:.2f} * x.roll(1, dims=-1).tanh()\n"
            "        prior = x.new_zeros((x.size(0), 60)) if state is None else state\n"
            "        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))\n"
            "        return h[0], h[0]\n"
        )
        return (
            "```json\n"
            + json.dumps({
                "data_regime_diagnosis": f"Calibrated diagnosis {self.model_name} #{idx}.",
                "selected_card_ids": json.loads(card),
                "regime_hypothesis": "Tier-1 generative likelihood & stability improvement.",
                "target_metric": "val_nll_total",
                "expected_direction": "decrease",
                "weaker_when_z_metric": z_key,
                "weaker_when_z_direction": "lower",
                "unfold_ids": [],
            })
            + f"\n```\n```python\n# {self.model_name}-{idx}\n{variant}```"
        )


class _FakeCalibratedEvaluator:
    """Instant offline SZSE evaluator using 5-column calibrated Z and testing Tier-1 NLL/exhausted promotion."""

    def __init__(self, work_root: Path, market_root: Path, locked_manifest_path: Path, symbol: str, **_: Any) -> None:
        locked = json.loads(locked_manifest_path.read_text(encoding="utf-8"))
        self.symbol = symbol
        self.env_id = ALL_ANONYMOUS_IDS[symbol]
        self.root = work_root / symbol
        self.z = build_calibrated_market_z(locked, symbol)
        self.dev_dates = tuple(locked["calendar"]["dev_dates"])
        self.holdout_dates = tuple(locked["stocks"][symbol]["effective_holdout_test_dates"])
        self.authorization = self.root / "holdout.authorization.json"
        self.gate = lambda src: None

    def authorize_holdout(self, freeze_path: Path) -> dict[str, Any]:
        payload = {
            "env_id": self.env_id,
            "symbol": self.symbol,
            "dates": list(self.holdout_dates),
            "freeze_sha256": sha256(freeze_path.read_bytes()).hexdigest(),
        }
        atomic_write_json(self.authorization, payload)
        return payload

    def evaluate(self, source: str, *, split: str = "dev") -> dict[str, Any]:
        if split == "holdout_test" and not self.authorization.exists():
            raise ValueError("holdout blocked before freeze")
        digest = sha256(source.encode("utf-8")).hexdigest()
        cache = self.root / "models" / digest
        cache.mkdir(parents=True, exist_ok=True)
        saved = cache / f"{split}.json"
        if saved.exists():
            return json.loads(saved.read_text(encoding="utf-8"))
        is_b0 = digest == source_hash(SEED_SOURCE)
        dates = self.dev_dates if split == "dev" else self.holdout_dates
        is_featured = ("# gpt-6.2-sol-1\n" in source) or ("# deepseek-flash-1\n" in source)
        # Featured candidate improves Tier-1 val_nll_total (-0.035) WITHOUT changing stylized_impact_mae (0.0)!
        d_nll = 0.0 if is_b0 else (-0.035 if is_featured else 0.002)
        daily = [
            {
                "trading_date": int(d),
                "val_nll_total": 4.10 + d_nll,
                "dt_nll": 1.20 + d_nll * 0.5,
                "event_nll": 0.90,
                "level_nll": 1.10 + d_nll * 0.5,
                "size_nll": 0.90,
                "stylized_impact_mae": 1.25,
                "post_stop_relaxation_delta": 0.30,
                "visible_minus_blind_auc": 0.40,
                "exhausted_replicate_rate": 0.04 if is_featured else 0.05,
                "memory_gap_64": 0.12,
                "free_abs_drift_ticks": 1.5,
                "sign_acf_abs_error": 0.04,
                "c2_child_ticks": [float(k) ** 0.5 for k in range(1, 9)],
            }
            for d in dates
        ]
        agg, sup = summarize_levels(daily)
        fit_hashes = {}
        for s in (103, 137, 211):
            pt = cache / f"{s}.pt"
            pt.write_bytes(f"{digest}:{s}".encode("utf-8"))
            fit_hashes[str(s)] = sha256(pt.read_bytes()).hexdigest()
        atomic_write_json(cache / "fit.json", {"params": 22100, "state": 60, "training_checkpoint_hashes": fit_hashes})
        res = {
            "env_id": self.env_id, "source_sha256": digest, "split": split, "status": "VALID",
            "params": 22100, "state": 60, "daily": daily, "aggregate": agg, "support": sup,
            "training_checkpoint_hashes": fit_hashes,
        }
        atomic_write_json(saved, res)
        return res


def test_m4b1_blocks_api_when_task0b_forensics_gate_missing_or_historical_path_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).resolve().parents[1]
    stochopia = Path("/Users/williamqian/GitHub/Stochopia-harness-v21")
    if not stochopia.exists():
        stochopia = root
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-deepseek")

    calls = 0

    def factory(name: str, reg: dict[str, ModelConfig]) -> BaseLLMClient:
        nonlocal calls
        calls += 1
        return _MockCalibratedClient(name, reg[name])

    # 1. Missing Task 0b forensics -> blocked before even preflight handshake!
    with pytest.raises(RuntimeError, match="mandatory Task 0b receipts"):
        run_study(
            artifact_root=tmp_path / ARTIFACT_NAME,
            work_root=tmp_path / "m4b1-work",
            market_data_root=tmp_path / "market",
            stochopia_root=stochopia,
            preflight_only=True,
            client_factory=factory,
        )
    assert calls == 0

    # 2. Historical p2-m4b-szse-formal path -> ValueError
    with pytest.raises(ValueError, match="isolated"):
        run_study(
            artifact_root=tmp_path / "p2-m4b-szse-formal" / ARTIFACT_NAME,
            work_root=tmp_path / "m4b1-work",
            market_data_root=tmp_path / "market",
            stochopia_root=stochopia,
            preflight_only=True,
            client_factory=factory,
        )
    assert calls == 0


def test_full_m4b1_calibrated_148_quota_tier1_promotion_and_trajectory_alignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).resolve().parents[1]
    stochopia = Path("/Users/williamqian/GitHub/Stochopia-harness-v21")
    if not stochopia.exists():
        stochopia = root
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-deepseek")
    _MockCalibratedClient.call_counter = {"gpt-6.2-sol": 0, "deepseek-flash": 0}

    def _offline_count(msgs: list[dict[str, str]]) -> int:
        return 96 + sum((len(m["content"]) + 2) // 3 for m in msgs)

    artifact = tmp_path / ARTIFACT_NAME
    _seed_task0b_gate(artifact, unlocked=True)
    work = tmp_path / "m4b1-work"

    summary = run_study(
        artifact_root=artifact,
        work_root=work,
        market_data_root=tmp_path / "market",
        stochopia_root=stochopia,
        token_counter=_offline_count,
        max_parallel_trajectories=2,
        max_worker_procs=4,
        client_factory=lambda name, reg: _MockCalibratedClient(name, reg[name]),
        evaluator_factory=_FakeCalibratedEvaluator,
        gate_fn=lambda src: None,
    )

    assert _MockCalibratedClient.call_counter == {"gpt-6.2-sol": MODEL_CALL_CAP, "deepseek-flash": MODEL_CALL_CAP}
    assert sum(_MockCalibratedClient.call_counter.values()) == TOTAL_FORMAL_CALL_CAP == 148
    for m in MODELS:
        comp = summary["compliance"][m]
        assert comp["formal_calls"] == 74
        assert comp["exp_prompt_capacity_rejected"] == 0
        assert comp["prior_prompt_capacity_rejected"] == 0
        assert comp["prior_all14_card_entropy"]["distinct_catalog_cards_used"] >= 2
        assert summary["exploration"]["trajectory_alignment"][m]["by_arm"]["true_z_d"]["n_trajectories"] == 4
        # Verify Tier-1 generative promotion fired despite dStylizedCF == 0.0
        total_t1 = sum(summary["exploration"]["by_model_arm"][m][a]["tier1_generative_stability"] for a in ("d_only", "true_z_d", "shuffled_z_d"))
        assert total_t1 >= 1

    transplant = json.loads((artifact / "transplants" / "transplant_summary.json").read_text(encoding="utf-8"))
    assert transplant["api_calls"] == 0
    assert transplant["total_claims"] >= 1

    from experiments import szse_m4b1_report
    import ast
    report_ast = ast.parse(Path(szse_m4b1_report.__file__).read_text(encoding="utf-8"))
    imported_names = {
        alias.name for node in ast.walk(report_ast)
        if isinstance(node, ast.Import) for alias in node.names
    } | {
        node.module for node in ast.walk(report_ast)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert "re" not in imported_names

    md = szse_m4b1_report.render(
        artifact,
        m4a_dir=root / "artifacts" / "p2-m4a-szse-stratification",
        m4b_dir=root / "artifacts" / "p2-m4b-szse-formal",
    )
    for idx in range(1, 9):
        assert f"## 表 {idx} ·" in md
    assert "148/148" in md
    assert "订单方向持续性与多尺度自相关" in md

    # Idempotent resume consumes 0 extra API calls
    summary_resume = run_study(
        artifact_root=artifact,
        work_root=work,
        market_data_root=tmp_path / "market",
        stochopia_root=stochopia,
        token_counter=_offline_count,
        max_parallel_trajectories=2,
        max_worker_procs=4,
        client_factory=lambda name, reg: _MockCalibratedClient(name, reg[name]),
        evaluator_factory=_FakeCalibratedEvaluator,
        gate_fn=lambda src: None,
    )
    assert _MockCalibratedClient.call_counter == {"gpt-6.2-sol": 74, "deepseek-flash": 74}
    assert summary_resume["compliance"] == summary["compliance"]
