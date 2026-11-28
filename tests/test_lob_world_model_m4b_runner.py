"""Offline end-to-end unit tests for run_szse_m4b_study: 74+74 quota, preflight halt, resume idempotency, and Loop 2."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any
import pytest

from experiments.run_szse_m4b_study import (
    ARTIFACT_NAME, MODEL_CALL_CAP, MODELS, TOTAL_FORMAL_CALL_CAP, run_study,
)
from stochopia.common import atomic_write_json
from tasks.lob_world_model.discovery_loop import SEED_SOURCE, source_hash
from tasks.lob_world_model.provider_client import BaseLLMClient, ModelConfig
from tasks.lob_world_model.synthetic_stats import summarize_levels
from tasks.lob_world_model.szse_discovery_eval import ALL_ANONYMOUS_IDS, assert_zero_identity_leak


class _MockDualClient(BaseLLMClient):
    """Deterministic fake provider that checks zero-leakage and emits valid market JSON + Python."""

    call_counter: dict[str, int] = {"gpt-6.2-sol": 0, "deepseek-flash": 0}

    def __init__(self, model_name: str, cfg: ModelConfig) -> None:
        super().__init__()
        self.model_name = model_name
        self.cfg = cfg

    async def chat(
        self, messages: list[dict], temperature: float | None = None,
        max_tokens: int | None = None, seed: int | None = None,
    ) -> str:
        self.total_usage["prompt_tokens"] += 1200
        self.total_usage["completion_tokens"] += 400
        self.total_usage["prompt_tokens_reported"] = True
        self.total_usage["completion_tokens_reported"] = True
        self.total_usage["calls"] += 1
        if self.cfg.response_json:
            return '{"ok": true}'
        assert_zero_identity_leak(messages)
        _MockDualClient.call_counter[self.model_name] += 1
        idx = _MockDualClient.call_counter[self.model_name]
        card = '["C03"]' if "session_sign_acf_sum_1_32 | 3.638" in messages[1]["content"] else ('[]' if idx % 7 == 0 else '["C04"]')
        z_key = "session_sign_acf_sum_1_32" if card == '["C03"]' else "midprice_shift_rate"
        hidden = 56 if self.model_name == "gpt-6.2-sol" else 52
        extra_ops = "\n        ".join(
            f"x = x + {0.01 * (k + 1):.2f} * x.roll({k + 1}, dims=-1).sin()"
            for k in range((idx % 5) + 2)
        )
        tag = f"op_{self.model_name.replace('-', '_').replace('.', '_')}_{idx}"
        variant = (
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
            f"        {extra_ops}\n"
            "        return self.gru(x)[0]\n\n"
            "    def step_context(self, obs, state):\n"
            f"        x = self.{tag}(self.encoder(self.raw_features(obs)).tanh())\n"
            f"        {extra_ops}\n"
            "        prior = x.new_zeros((x.size(0), 60)) if state is None else state\n"
            "        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))\n"
            "        return h[0], h[0]\n"
        )
        return (
            "```json\n"
            + json.dumps({
                "data_regime_diagnosis": f"Regime diagnosis {self.model_name} #{idx}.",
                "selected_card_ids": json.loads(card),
                "regime_hypothesis": "Multiscale/queue mechanism improves continuous response.",
                "target_metric": "stylized_impact_mae",
                "expected_direction": "decrease",
                "weaker_when_z_metric": z_key,
                "weaker_when_z_direction": "lower",
                "unfold_ids": [],
            })
            + f"\n```\n```python\n# {self.model_name}-{idx}\n{variant}```"
        )


class _FakeSZSEEvaluator:
    """Instant offline SZSE evaluator bound to real locked_m4_manifest.json dates and Z profiles."""

    def __init__(self, work_root: Path, market_root: Path, locked_manifest_path: Path, symbol: str, **_: Any) -> None:
        from tasks.lob_world_model.szse_discovery_eval import build_market_z
        locked = json.loads(locked_manifest_path.read_text(encoding="utf-8"))
        self.symbol = symbol
        self.env_id = ALL_ANONYMOUS_IDS[symbol]
        self.root = work_root / symbol
        self.z = build_market_z(locked, symbol)
        self.dev_dates = tuple(locked["calendar"]["dev_dates"])
        self.holdout_dates = tuple(locked["stocks"][symbol]["effective_holdout_test_dates"])
        self.slice_hashes = locked["stocks"][symbol]["slice_sha256_by_date"]
        self.authorization = self.root / "holdout.authorization.json"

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
        if is_b0:
            delta = 0.0
        elif is_featured:
            delta = -0.10 if self.symbol in ("000725.SZ", "000661.SZ") else -0.02
        else:
            delta = 0.002
        daily = [
            {
                "trading_date": int(d),
                "val_nll_total": 4.10 + delta * 0.1,
                "dt_nll": 1.20 + delta * 0.05,
                "event_nll": 0.90,
                "level_nll": 1.10,
                "size_nll": 0.90,
                "stylized_impact_mae": 1.25 + delta,
                "post_stop_relaxation_delta": 0.30 + delta * 0.5,
                "visible_minus_blind_auc": 0.40,
                "exhausted_replicate_rate": 0.05,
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
        atomic_write_json(cache / "fit.json", {"params": 22295, "state": 60, "training_checkpoint_hashes": fit_hashes})
        res = {
            "env_id": self.env_id, "source_sha256": digest, "split": split, "status": "VALID",
            "params": 22295, "state": 60, "daily": daily, "aggregate": agg, "support": sup,
            "training_checkpoint_hashes": fit_hashes,
        }
        atomic_write_json(saved, res)
        return res


def test_preflight_halts_at_zero_cost_when_either_key_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = Path(__file__).resolve().parents[1]
    stochopia = Path("/Users/williamqian/GitHub/Stochopia-harness-v21")
    if not stochopia.exists():
        stochopia = root
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    calls = 0

    def factory(name: str, reg: dict[str, ModelConfig]) -> BaseLLMClient:
        nonlocal calls
        calls += 1
        return _MockDualClient(name, reg[name])

    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        run_study(
            artifact_root=tmp_path / ARTIFACT_NAME,
            work_root=tmp_path / "m4b-work",
            market_data_root=tmp_path / "market",
            stochopia_root=stochopia,
            preflight_only=True,
            client_factory=factory,
        )
    assert calls == 0


def test_full_m4b_dual_model_74_plus_74_quota_and_idempotent_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = Path(__file__).resolve().parents[1]
    stochopia = Path("/Users/williamqian/GitHub/Stochopia-harness-v21")
    if not stochopia.exists():
        stochopia = root
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-deepseek")
    _MockDualClient.call_counter = {"gpt-6.2-sol": 0, "deepseek-flash": 0}

    def _offline_count(msgs: list[dict[str, str]]) -> int:
        return 96 + sum((len(m["content"]) + 2) // 3 for m in msgs)

    artifact = tmp_path / ARTIFACT_NAME
    work = tmp_path / "m4b-work"
    summary = run_study(
        artifact_root=artifact,
        work_root=work,
        market_data_root=tmp_path / "market",
        stochopia_root=stochopia,
        token_counter=_offline_count,
        max_parallel_trajectories=3,
        client_factory=lambda name, reg: _MockDualClient(name, reg[name]),
        evaluator_factory=_FakeSZSEEvaluator,
        gate_fn=lambda src: None,
    )

    assert _MockDualClient.call_counter == {"gpt-6.2-sol": MODEL_CALL_CAP, "deepseek-flash": MODEL_CALL_CAP}
    assert sum(_MockDualClient.call_counter.values()) == TOTAL_FORMAL_CALL_CAP == 148
    for m in MODELS:
        assert summary["compliance"][m]["formal_calls"] == 74
        assert summary["compliance"][m]["exploration_calls"] == 60
        assert summary["compliance"][m]["prior_exam_calls"] == 14

    transplant = json.loads((artifact / "transplants" / "transplant_summary.json").read_text(encoding="utf-8"))
    assert transplant["api_calls"] == 0
    assert transplant["total_claims"] >= 1

    from experiments.szse_m4b_report import render
    md = render(artifact, m4a_dir=root / "artifacts" / "p2-m4a-szse-stratification")
    for heading in (
        "## 表 1 · 深市实盘双模型实验合规、契约通过率与配额审计表",
        "## 表 2 · 探索池 `4` 股 · 双模型 `Z → X` 结构化机制选择与边界轴对齐对比表",
        "## 表 3 · 探索池 `4` 股 · `20` 日独立留出集配对表现与 Regret 汇总表",
        "## 表 4 · Loop 2 · 深市实盘跨股单因子反事实移植",
        "## 表 5 · 未见验证池 `6` 只干净股 · 零残差单步先验大考",
        "## 表 6 · 数据工程质量敏感性对照表",
    ):
        assert heading in md
    assert "148/148" in md

    # Re-running on completed artifact + work root must consume ZERO additional API calls
    summary_resume = run_study(
        artifact_root=artifact,
        work_root=work,
        market_data_root=tmp_path / "market",
        stochopia_root=stochopia,
        token_counter=_offline_count,
        max_parallel_trajectories=3,
        client_factory=lambda name, reg: _MockDualClient(name, reg[name]),
        evaluator_factory=_FakeSZSEEvaluator,
        gate_fn=lambda src: None,
    )
    assert _MockDualClient.call_counter == {"gpt-6.2-sol": 74, "deepseek-flash": 74}
    assert summary_resume["compliance"] == summary["compliance"]
