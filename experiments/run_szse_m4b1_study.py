"""Orchestrate P2-M4b.1 calibrated dual-model (GPT vs DeepSeek) SZSE study (148 formal calls), gated on Task 0b forensics."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256
import argparse
import json
from math import isfinite, log
import os
from pathlib import Path
import shutil
from statistics import fmean, median, stdev
import subprocess
from threading import Event, Semaphore
from time import perf_counter
from typing import Any

from experiments.synthetic_tau_z.design import summarize_days
from stochopia.common import atomic_write_json
from tasks.lob_world_model.call_budget import BudgetExceededError, CallBudgetGuard
from tasks.lob_world_model.contracts import Messages, ProviderReply, Transport
from tasks.lob_world_model.discovery_loop import (
    PROMPT_CAP, SEED_SOURCE, DiscoveryLoop, View, build_messages, source_hash,
)
from tasks.lob_world_model.folding_ledger import STYLIZED_CF, FoldingLedger
from tasks.lob_world_model.prior_cards import load_cards, shuffled_cards
from tasks.lob_world_model.proposal import MARKET_TARGET_METRICS, MARKET_Z_METRICS, parse_proposal
from tasks.lob_world_model.provider import (
    DEFAULT_MODELS_PATH, ClientFactory, ProviderAttemptError, provider_handshake, registry_transport,
)
from tasks.lob_world_model.provider_client import create_client, load_model_registry
from tasks.lob_world_model.synthetic_stats import paired_summary
from tasks.lob_world_model.szse_discovery_eval import (
    ALL_ANONYMOUS_IDS, EXP_ANONYMOUS_IDS, EXP_SHUFFLED_Z_SOURCE,
    PREREGISTERED_CARD_ALIGNMENT, PREREGISTERED_Z_AXES, SZSE_TRANSPLANT_PAIRS,
    UNSEEN_ANONYMOUS_IDS, UNSEEN_SHUFFLED_Z_SOURCE, Z_TO_SZSE_PAIR,
    SZSEDiscoveryEvaluator, assert_zero_identity_leak, build_exp_pool_z_reference,
    evaluate_szse_boundary_claim, szse_transplant_contrast,
)
from tasks.lob_world_model.token_count import load_token_counters, openai_token_counter

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_NAME = "p2-m4b1-law-and-calibration"
HISTORICAL_ARTIFACTS = frozenset({
    "p2-m1-validation", "p2-m2-synthetic", "p2-m3-isomorphic-control",
    "p2-m31-calibrated-control", "p2-m32-open-catalog-control",
    "p2-m4a-szse-stratification", "p2-m4b-szse-formal",
})
MODELS: tuple[str, ...] = ("gpt-6.2-sol", "deepseek-flash")
EXP_SYMBOLS: tuple[str, ...] = ("000725.SZ", "002024.SZ", "002304.SZ", "000661.SZ")
UNSEEN_CLEAN_SYMBOLS: tuple[str, ...] = (
    "000001.SZ", "000651.SZ", "002230.SZ", "002475.SZ", "002821.SZ", "000858.SZ",
)
UNSEEN_CTRL_SYMBOL = "300001.SZ"
UNSEEN_ALL_SYMBOLS: tuple[str, ...] = (*UNSEEN_CLEAN_SYMBOLS, UNSEEN_CTRL_SYMBOL)
ALL_SYMBOLS: tuple[str, ...] = (*EXP_SYMBOLS, *UNSEEN_ALL_SYMBOLS)

EXP_ARMS: tuple[str, ...] = ("d_only", "true_z_d", "shuffled_z_d")
PRIOR_ARMS: tuple[str, ...] = ("true_z_only", "shuffled_z_only")
EXP_ROUNDS = 5
EXP_CALLS_PER_MODEL = len(EXP_SYMBOLS) * len(EXP_ARMS) * EXP_ROUNDS  # 60
PRIOR_CALLS_PER_MODEL = len(UNSEEN_ALL_SYMBOLS) * len(PRIOR_ARMS)    # 14
MODEL_CALL_CAP = EXP_CALLS_PER_MODEL + PRIOR_CALLS_PER_MODEL         # 74
TOTAL_FORMAL_CALL_CAP = len(MODELS) * MODEL_CALL_CAP                 # 148
MIN_DAYS = 6

Z_HEADER = "[1. Market Data Profile Z]\n"
CARD_HEADER = "\n\n[2. Prior Mechanism Catalog"

TIER1_REAL_METRICS: tuple[str, ...] = (
    "val_nll_total", "dt_nll", "event_nll", "level_nll", "size_nll",
    "exhausted_replicate_rate", "memory_gap_64", "post_stop_relaxation_delta",
    "visible_minus_blind_auc", "free_abs_drift_ticks", "sign_acf_abs_error",
)
TIER2_STYLIZED_METRICS: tuple[str, ...] = ("stylized_impact_mae",)
SUMMARY_METRICS: tuple[str, ...] = (
    "val_nll_total", "dt_nll", "event_nll", "level_nll", "size_nll",
    "exhausted_replicate_rate", "memory_gap_64",
    "stylized_impact_mae", "post_stop_relaxation_delta", "visible_minus_blind_auc",
    "free_abs_drift_ticks", "sign_acf_abs_error",
)
CATALOG_CARD_IDS: tuple[str, ...] = tuple(c.card_id for c in load_cards())


def _read(path: Path) -> Json:
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _git(root: Path, *parts: str) -> str:
    return subprocess.check_output(["git", *parts], cwd=root, text=True).strip()


def _freeze(path: Path, value: Json) -> None:
    if path.exists():
        if _read(path) != value:
            raise ValueError(f"frozen registration/receipt differs: {path.name}")
    else:
        atomic_write_json(path, value)


def _finite(val: Any) -> float | None:
    return float(val) if type(val) in (int, float) and isfinite(val) else None


def load_dotenv_silent(paths: Sequence[Path]) -> None:
    """Populate missing environment variables from local .env files without printing any value."""
    for p in paths:
        if not p.is_file():
            continue
        for raw in p.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key, val = key.strip(), val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            if key and val:
                os.environ.setdefault(key, val)


def build_shared_token_counter(tokenizer_dir: Path | None) -> Callable[[Messages], int]:
    """Conservative max across OpenAI and DeepSeek tokenizers so prompts fit both models identically."""
    if tokenizer_dir is not None and (tokenizer_dir / "deepseek-flash.json").is_file():
        counters = load_token_counters(tokenizer_dir)
        c_gpt, c_ds = counters["gpt-6.2-sol"], counters["deepseek-flash"]
        return lambda msgs: max(c_gpt(msgs), c_ds(msgs))
    return openai_token_counter()


def assert_forensics_gate_passed(artifact: Path) -> Json:
    """Hard Task 0b pre-API gate: Task 2 cannot dispatch a single API call until forensics receipts pass."""
    forensics_path = artifact / "m4b_forensics.json"
    timeout_path = artifact / "m4b_timeout_forensics.json"
    if not forensics_path.is_file() or not timeout_path.is_file():
        raise RuntimeError(
            "Task 2 API calls blocked: mandatory Task 0b receipts (m4b_forensics.json & m4b_timeout_forensics.json) missing"
        )
    forensics = _read(forensics_path)
    if forensics.get("task2_gate_unlocked") is not True or forensics.get("api_calls") != 0:
        raise RuntimeError("Task 2 API calls blocked: Task 0b forensics gate is not unlocked")
    return forensics


def _non_z(messages: Messages) -> str:
    start, rest = messages[1]["content"].split(Z_HEADER, 1)
    _, suffix = rest.split(CARD_HEADER, 1)
    return messages[0]["content"] + "\n" + start + Z_HEADER + CARD_HEADER + suffix


def _card_aligned(row: Mapping[str, Any], symbol: str) -> bool:
    chosen = row.get("selected_card_ids") or []
    pred = row.get("prediction") or {}
    return bool(
        chosen and pred.get("data_regime_diagnosis")
        and chosen[0] in PREREGISTERED_CARD_ALIGNMENT[symbol]
        and row.get("outcome") not in ("INVALID_PROPOSAL", "PROVIDER_ERROR", "INTERRUPTED_CALL")
    )


def _z_axis_aligned(row: Mapping[str, Any], symbol: str) -> bool:
    pred = row.get("prediction") or {}
    if not pred.get("data_regime_diagnosis") or row.get("outcome") in ("INVALID_PROPOSAL", "PROVIDER_ERROR", "INTERRUPTED_CALL"):
        return False
    pair = (pred.get("weaker_when_z_metric"), pred.get("weaker_when_z_direction"))
    return pair in PREREGISTERED_Z_AXES[symbol]


def compute_card_entropy(rows: Sequence[Mapping[str, Any]]) -> Json:
    """Compute normalized primary-card Shannon entropy H / ln(10) across valid parsed proposals."""
    catalog_counts: Counter[str] = Counter()
    open_count = 0
    invalid_count = 0
    for r in rows:
        if r.get("outcome") in ("INVALID_PROPOSAL", "PROVIDER_ERROR", "INTERRUPTED_CALL") or not r.get("prediction"):
            invalid_count += 1
            continue
        cards = r.get("selected_card_ids") or []
        if not cards:
            open_count += 1
        else:
            catalog_counts[str(cards[0])] += 1

    cat_total = sum(catalog_counts.values())
    h_cat_norm = 0.0
    if cat_total > 0:
        h_raw = -sum((cnt / cat_total) * log(cnt / cat_total) for cnt in catalog_counts.values() if cnt > 0)
        h_cat_norm = h_raw / log(10.0)

    all_counts = dict(catalog_counts)
    if open_count > 0:
        all_counts["OPEN"] = open_count
    all_total = cat_total + open_count
    h_all_ln10 = 0.0
    if all_total > 0:
        h_all = -sum((cnt / all_total) * log(cnt / all_total) for cnt in all_counts.values() if cnt > 0)
        h_all_ln10 = h_all / log(10.0)

    return {
        "parsed_total": all_total,
        "invalid_total": invalid_count,
        "catalog_selected_total": cat_total,
        "open_innovation_total": open_count,
        "primary_card_counts": {cid: catalog_counts.get(cid, 0) for cid in CATALOG_CARD_IDS},
        "distinct_catalog_cards_used": sum(1 for v in catalog_counts.values() if v > 0),
        "entropy_catalog_over_ln10": h_cat_norm,
        "entropy_including_open_over_ln10": h_all_ln10,
    }


def seed_b0_dev_cache_from_m4b(work_root: Path, m4b_work_root: Path | None) -> int:
    """Reuse sealed M4b 11-stock B0 calibration, checkpoints, and dev evaluations (strictly before holdout)."""
    if m4b_work_root is None or not m4b_work_root.is_dir():
        return 0
    b0_sha = source_hash(SEED_SOURCE)
    reused = 0
    for sym in ALL_SYMBOLS:
        src_sym = m4b_work_root / sym
        src_model = src_sym / "models" / b0_sha
        if not (src_sym / "calibration.json").is_file() or not (src_model / "dev.json").is_file():
            continue
        dst_sym = work_root / sym
        dst_model = dst_sym / "models" / b0_sha
        dst_model.mkdir(parents=True, exist_ok=True)
        if not (dst_sym / "calibration.json").is_file():
            shutil.copyfile(src_sym / "calibration.json", dst_sym / "calibration.json")
        for fname in ("103.pt", "137.pt", "211.pt", "fit.json", "dev.json"):
            if (src_model / fname).is_file() and not (dst_model / fname).is_file():
                shutil.copyfile(src_model / fname, dst_model / fname)
        reused += 1
    return reused


def seed_b0_holdout_cache_from_m4b(work_root: Path, m4b_work_root: Path | None, sym: str) -> bool:
    """Reuse sealed M4b B0 20-day holdout evaluation ONLY AFTER M4b.1 freeze.json & holdout authorization."""
    if m4b_work_root is None or not m4b_work_root.is_dir():
        return False
    b0_sha = source_hash(SEED_SOURCE)
    src_holdout = m4b_work_root / sym / "models" / b0_sha / "holdout_test.json"
    dst_holdout = work_root / sym / "models" / b0_sha / "holdout_test.json"
    if src_holdout.is_file() and not dst_holdout.is_file():
        dst_holdout.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_holdout, dst_holdout)
        return True
    return dst_holdout.is_file()


def build_registration(
    stochopia_root: Path, locked_manifest_path: Path, models_path: Path = DEFAULT_MODELS_PATH,
) -> Json:
    registry = load_model_registry(models_path)
    locked = _read(locked_manifest_path)
    exp_ref = build_exp_pool_z_reference(locked)
    models_meta = {}
    for name in MODELS:
        cfg = registry[name]
        models_meta[name] = {
            "provider": cfg.provider,
            "model": cfg.model,
            "max_output_tokens": cfg.max_tokens,
            "temperature": cfg.temperature,
            "extra_body": cfg.extra_body,
            "strict_model_match": cfg.strict_model_match,
            "formal_call_cap": MODEL_CALL_CAP,
            "exploration_calls": EXP_CALLS_PER_MODEL,
            "prior_exam_calls": PRIOR_CALLS_PER_MODEL,
        }
    return {
        "schema": "szse-m4b1-calibrated-dual-model-v1",
        "stochopia_commit": _git(stochopia_root, "rev-parse", "HEAD"),
        "openhyra_commit": _git(ROOT, "rev-parse", "HEAD"),
        "locked_m4_manifest_sha256": _digest(locked_manifest_path),
        "registry_sha256": _digest(models_path),
        "models": models_meta,
        "total_formal_call_cap": TOTAL_FORMAL_CALL_CAP,
        "handshake_calls_per_model": 1,
        "prompt_token_cap": PROMPT_CAP,
        "candidate_source_token_cap": None,
        "capacity_limits": {"max_params": 28_000, "max_state_dim": 60, "b0_params": 24_244},
        "runtime_limits": {
            "gate_b4_t256_max_seconds": 2.5,
            "exp_train_seconds": 900.0,
            "holdout_train_seconds": 1200.0,
            "default_concurrency": {"max_parallel_trajectories": 2, "max_worker_procs": 4},
        },
        "truth_hierarchy": {
            "tier1_primary_real_generative_and_stability": list(TIER1_REAL_METRICS),
            "tier2_secondary_stylized_propagator_proxy": list(TIER2_STYLIZED_METRICS),
        },
        "exp_pool_train_only_z_reference": exp_ref,
        "seed_model_sha256": source_hash(SEED_SOURCE),
        "paired_days_minimum": MIN_DAYS,
        "bootstrap_draws": 2000,
        "exploration_pool": {
            "anonymous_ids": EXP_ANONYMOUS_IDS,
            "arms": list(EXP_ARMS),
            "rounds": EXP_ROUNDS,
            "shuffled_z_bijection": {
                EXP_ANONYMOUS_IDS[k]: EXP_ANONYMOUS_IDS[v] for k, v in EXP_SHUFFLED_Z_SOURCE.items()
            },
        },
        "unseen_prior_exam_pool": {
            "clean_anonymous_ids": {s: UNSEEN_ANONYMOUS_IDS[s] for s in UNSEEN_CLEAN_SYMBOLS},
            "low_qrec_control_anonymous_id": {UNSEEN_CTRL_SYMBOL: UNSEEN_ANONYMOUS_IDS[UNSEEN_CTRL_SYMBOL]},
            "arms": list(PRIOR_ARMS),
            "rounds": 1,
            "zero_residual_rule": (
                "Single-shot design from 5-column calibrated Market Data Profile Z and B0 source without dev residuals; "
                "failed proposals recorded and fallback to B0 in full-panel ITT denominator."
            ),
            "shuffled_z_bijection": {
                UNSEEN_ANONYMOUS_IDS[k]: ALL_ANONYMOUS_IDS[v] for k, v in UNSEEN_SHUFFLED_Z_SOURCE.items()
            },
        },
        "loop2_szse_transplant_pairs": {
            pair: [EXP_ANONYMOUS_IDS[s0], EXP_ANONYMOUS_IDS[s1]]
            for pair, (s0, s1) in SZSE_TRANSPLANT_PAIRS.items()
        },
        "preregistered_card_alignment": {
            ALL_ANONYMOUS_IDS[s]: list(cards) for s, cards in PREREGISTERED_CARD_ALIGNMENT.items()
        },
        "target_metrics_allowed": list(MARKET_TARGET_METRICS),
        "z_boundary_metrics_allowed": list(MARKET_Z_METRICS),
    }


def preflight_dual_models(
    artifact: Path, *, models_path: Path = DEFAULT_MODELS_PATH, client_factory: ClientFactory = create_client,
) -> Json:
    """Verify both API keys exist first, then run 1 lightweight handshake per model before any formal call."""
    registry = load_model_registry(models_path)
    missing = [
        f"{name} ({registry[name].api_key_env})"
        for name in MODELS
        if not os.environ.get(registry[name].api_key_env, "").strip()
    ]
    if missing:
        raise RuntimeError(f"Dual-model preflight aborted at 0 API cost; missing credentials: {', '.join(missing)}")

    path = artifact / "handshakes.json"
    state: Json = _read(path) if path.exists() else {"models": {}}
    for name in MODELS:
        existing = state["models"].get(name)
        if existing is not None:
            if existing.get("status") != "PASS":
                raise RuntimeError(f"Preflight for {name} already consumed with status {existing.get('status')!r}; halt")
            continue
        state["models"][name] = {"status": "RESERVED", "calls": 1}
        atomic_write_json(path, state)
        try:
            reply = provider_handshake(models_path, name, client_factory=client_factory, completion_limit=128)
        except Exception as exc:
            state["models"][name] = {
                "status": "FAILED", "calls": 1, "error": f"{type(exc).__name__}: {exc}",
                "input_tokens": getattr(exc, "input_tokens", None),
                "output_tokens": getattr(exc, "output_tokens", None),
            }
            atomic_write_json(path, state)
            raise RuntimeError(f"Dual-model preflight failed for {name}; 0 formal calls authorized") from exc
        state["models"][name] = {
            "status": "PASS", "calls": 1,
            "input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens,
        }
        atomic_write_json(path, state)
        print(f"PREFLIGHT {name} PASS (in={reply.input_tokens}, out={reply.output_tokens})", flush=True)
    return state


def _check_b0_cache(evaluator: Any, result: Json) -> None:
    if result.get("status") != "VALID" or result.get("state") != 60:
        raise RuntimeError(f"B0 baseline failed fixed contract on {evaluator.env_id}: {result.get('status')}")
    cache = evaluator.root / "models" / result["source_sha256"]
    if not (cache / "dev.json").is_file() or not (cache / "fit.json").is_file():
        raise ValueError(f"missing B0 dev/fit cache on {evaluator.env_id}")


def evaluate_shared_baseline(
    artifact: Path, evaluators: Mapping[str, Any], *, max_workers: int = 2,
) -> Json:
    """Load/verify B0 across all 11 locked stocks enriched with 5-column calibrated Z."""
    path = artifact / "baseline.json"
    if path.exists():
        saved = _read(path)
        for sym in ALL_SYMBOLS:
            anon = ALL_ANONYMOUS_IDS[sym]
            ev = evaluators[sym]
            if saved[anon]["z"] != ev.z:
                raise ValueError(f"resumed baseline Z mismatch on {anon}")
            _check_b0_cache(ev, saved[anon]["evaluation"])
        return saved

    def _one(sym: str) -> tuple[str, Json]:
        ev = evaluators[sym]
        res = ev.evaluate(SEED_SOURCE, split="dev")
        _check_b0_cache(ev, res)
        print(f"BASELINE {ev.env_id} READY (NLL={res['aggregate']['val_nll_total']:.4f})", flush=True)
        return ev.env_id, {"z": ev.z, "evaluation": res}

    baseline: Json = {}
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs = [pool.submit(_one, sym) for sym in ALL_SYMBOLS]
        for fut in as_completed(futs):
            anon, entry = fut.result()
            baseline[anon] = entry
    ordered = {ALL_ANONYMOUS_IDS[sym]: baseline[ALL_ANONYMOUS_IDS[sym]] for sym in ALL_SYMBOLS}
    _freeze(path, ordered)
    return ordered


def audit_initial_prompts(
    artifact: Path, baseline: Json, count: Callable[[Messages], int],
) -> Json:
    """Pre-API zero-leakage and non-Z isomorphism audit across all 24 exploration tracks and 28 unseen slots."""
    exp_audit: Json = {}
    for sym in EXP_SYMBOLS:
        anon = EXP_ANONYMOUS_IDS[sym]
        shuf_anon = EXP_ANONYMOUS_IDS[EXP_SHUFFLED_Z_SOURCE[sym]]
        parent = baseline[anon]["evaluation"]
        cards = shuffled_cards(anon, "m4b", 1)
        exp_audit[anon] = {}
        for model in MODELS:
            exp_audit[anon][model] = {}
            for arm in EXP_ARMS:
                z_val = None if arm == "d_only" else baseline[anon if arm == "true_z_d" else shuf_anon]["z"]
                ledger = FoldingLedger(artifact / "trajectories" / model / anon / arm, impact_metric=STYLIZED_CF)
                if not ledger.records:
                    ledger.append({
                        "cand_id": "B0", "parent_id": "", "outcome": "SEED", "source": SEED_SOURCE,
                        "levels": parent["aggregate"], "parameters": parent["params"],
                        "state_scalars": parent["state"], "source_sha256": source_hash(SEED_SOURCE),
                        "evaluation": parent,
                    })
                msgs, tok = build_messages(
                    View(arm, anon, z_val, market=True, calibrated_market=True),
                    "B0", SEED_SOURCE, parent, cards, ledger, (), count,
                )
                assert_zero_identity_leak(msgs)
                exp_audit[anon][model][arm] = {
                    "non_z_sha256": sha256(_non_z(msgs).encode("utf-8")).hexdigest(),
                    "prompt_sha256": sha256(json.dumps(msgs, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest(),
                    "tokens": tok,
                    "card_order": [c.card_id for c in cards],
                }
        non_z_hashes = {exp_audit[anon][m][a]["non_z_sha256"] for m in MODELS for a in EXP_ARMS}
        if len(non_z_hashes) != 1:
            raise RuntimeError(f"Exploration round-1 non-Z isomorphism check failed on {anon}")

    prior_audit: Json = {}
    for sym in UNSEEN_ALL_SYMBOLS:
        anon = UNSEEN_ANONYMOUS_IDS[sym]
        shuf_anon = ALL_ANONYMOUS_IDS[UNSEEN_SHUFFLED_Z_SOURCE[sym]]
        b0_eval = baseline[anon]["evaluation"]
        template_res = {"params": b0_eval["params"], "state": b0_eval["state"], "aggregate": {}}
        cards = shuffled_cards(anon, "prior_exam", 1)
        prior_audit[anon] = {}
        for model in MODELS:
            prior_audit[anon][model] = {}
            for arm in PRIOR_ARMS:
                z_val = baseline[anon if arm == "true_z_only" else shuf_anon]["z"]
                msgs, tok = build_messages(
                    View(arm, anon, z_val, market=True, zero_residual=True, calibrated_market=True),
                    "B0", SEED_SOURCE, template_res, cards, None, (), count,
                )
                assert_zero_identity_leak(msgs)
                prior_audit[anon][model][arm] = {
                    "non_z_sha256": sha256(_non_z(msgs).encode("utf-8")).hexdigest(),
                    "prompt_sha256": sha256(json.dumps(msgs, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest(),
                    "tokens": tok,
                    "card_order": [c.card_id for c in cards],
                }
        non_z_hashes = {prior_audit[anon][m][a]["non_z_sha256"] for m in MODELS for a in PRIOR_ARMS}
        if len(non_z_hashes) != 1:
            raise RuntimeError(f"Unseen zero-residual non-Z isomorphism check failed on {anon}")

    payload = {"zero_identity_leak_verified": True, "exploration": exp_audit, "unseen_prior_exam": prior_audit}
    _freeze(artifact / "initial_control_audit.json", payload)
    return payload


def _run_zero_residual_slot(
    artifact: Path, model: str, sym: str, arm: str, baseline: Json,
    count: Callable[[Messages], int], transport: Transport, guard: CallBudgetGuard,
    gate: Callable[[str], str | None], stop: Event,
) -> Json:
    anon = UNSEEN_ANONYMOUS_IDS[sym]
    shuf_anon = ALL_ANONYMOUS_IDS[UNSEEN_SHUFFLED_Z_SOURCE[sym]]
    slot_dir = artifact / "zero_residual" / model / anon / arm
    rec_path = slot_dir / "record.json"
    if rec_path.exists():
        return _read(rec_path)
    if stop.is_set():
        raise RuntimeError("study interrupted before zero-residual proposal")

    slot_dir.mkdir(parents=True, exist_ok=True)
    b0_eval = baseline[anon]["evaluation"]
    template_res = {"params": b0_eval["params"], "state": b0_eval["state"], "aggregate": {}}
    z_val = baseline[anon if arm == "true_z_only" else shuf_anon]["z"]
    cards = shuffled_cards(anon, "prior_exam", 1)
    msgs, tok = build_messages(
        View(arm, anon, z_val, market=True, zero_residual=True, calibrated_market=True),
        "B0", SEED_SOURCE, template_res, cards, None, (), count,
    )
    assert_zero_identity_leak(msgs)
    order = [c.card_id for c in cards]
    atomic_write_json(slot_dir / "c01-request.json", {
        "messages": msgs, "tokens": tok, "parent_id": "B0",
        "card_order": order, "parent_sha256": source_hash(SEED_SOURCE),
    })

    call_id = f"prior/{anon}/{arm}/c01"
    record: Json = {
        "model": model, "env_id": anon, "arm": arm, "call_id": call_id,
        "prompt": msgs, "prompt_tokens": tok, "card_order": order,
        "outcome": "INVALID_PROPOSAL", "source": "", "source_sha256": None,
        "raw_reply": "", "prediction": {}, "selected_card_ids": [], "error": None,
    }
    try:
        reply = guard.result(call_id, messages=msgs)
        if reply is None:
            reply = guard.call(transport, msgs, call_id=call_id)
        record["raw_reply"] = reply.text
        record["usage"] = {"input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens}
        if reply.error:
            raise ValueError(reply.error)
        proposal = parse_proposal(reply.text, market=True)
        pred = asdict(proposal.prediction)
        record["source"] = proposal.source
        record["source_sha256"] = source_hash(proposal.source)
        record["prediction"] = pred
        record["selected_card_ids"] = list(pred["selected_card_ids"])
        atomic_write_json(slot_dir / "c01-prediction.json", {
            "prediction": pred, "source_sha256": record["source_sha256"],
        })
        gate_err = gate(proposal.source)
        if gate_err is not None:
            record["outcome"] = "GATE_REJECTED"
            record["error"] = gate_err
        else:
            record["outcome"] = "GATE_PASSED"
    except BudgetExceededError as exc:
        record["outcome"] = "INTERRUPTED_CALL"
        record["error"] = str(exc)
    except ProviderAttemptError as exc:
        record["outcome"] = "PROVIDER_ERROR"
        record["raw_reply"] = exc.raw_reply or ""
        record["error"] = str(exc)
        record["usage"] = {"input_tokens": exc.input_tokens, "output_tokens": exc.output_tokens}
        if exc.status_code in (401, 403):
            atomic_write_json(rec_path, record)
            raise RuntimeError(f"provider authentication failed for {model}") from exc
    except ValueError as exc:
        record["error"] = str(exc)

    atomic_write_json(rec_path, record)
    print(f"PRIOR {model}/{call_id} {record['outcome']}", flush=True)
    return record


def execute_formal_calls(
    artifact: Path, evaluators: Mapping[str, Any], baseline: Json,
    guards: Mapping[str, CallBudgetGuard], count: Callable[[Messages], int], *,
    max_parallel_trajectories: int = 2, models_path: Path = DEFAULT_MODELS_PATH,
    client_factory: ClientFactory = create_client, gate: Callable[[str], str | None] | None = None,
) -> None:
    """Execute all 24 exploration 5-round trajectories + 28 unseen single-shot prior exams with atomic resume."""
    stop = Event()
    net_locks = {m: Semaphore(2) for m in MODELS}
    raw_transports = {m: registry_transport(models_path, m, client_factory=client_factory) for m in MODELS}

    def make_transport(model: str) -> Transport:
        def _send(messages: Messages, *, response_json: bool) -> ProviderReply:
            assert_zero_identity_leak(messages)
            with net_locks[model]:
                if stop.is_set():
                    raise RuntimeError("study interrupted before provider dispatch")
                return raw_transports[model](messages, response_json=response_json)
        return _send

    transports = {m: make_transport(m) for m in MODELS}

    def eval_exp(sym: str, source: str) -> Json:
        return evaluators[sym].evaluate(source, split="dev")

    def run_exp_track(model: str, sym: str, arm: str) -> None:
        anon = EXP_ANONYMOUS_IDS[sym]
        shuf_anon = EXP_ANONYMOUS_IDS[EXP_SHUFFLED_Z_SOURCE[sym]]
        z_val = None if arm == "d_only" else baseline[anon if arm == "true_z_d" else shuf_anon]["z"]
        loop = DiscoveryLoop(
            view=View(arm, anon, z_val, market=True, calibrated_market=True),
            root=artifact / "trajectories" / model / anon / arm,
            seed_result=baseline[anon]["evaluation"],
            evaluator=lambda src: eval_exp(sym, src),
            pair=paired_summary,
            count=count,
            transport=transports[model],
            guard=guards[model],
            rounds=EXP_ROUNDS,
            should_stop=stop.is_set,
            call_prefix=f"exp/{anon}/{arm}",
            replicate_id="m4b",
        )
        loop.run()
        print(f"TRACK {model}/{anon}/{arm} COMPLETE", flush=True)

    tasks: list[Callable[[], Any]] = []
    for arm in EXP_ARMS:
        for model in MODELS:
            for sym in EXP_SYMBOLS:
                tasks.append(lambda m=model, s=sym, a=arm: run_exp_track(m, s, a))
    for arm in PRIOR_ARMS:
        for model in MODELS:
            for sym in UNSEEN_ALL_SYMBOLS:
                slot_gate = gate if gate is not None else getattr(evaluators[sym], "gate")
                tasks.append(lambda m=model, s=sym, a=arm, g=slot_gate: _run_zero_residual_slot(
                    artifact, m, s, a, baseline, count, transports[m], guards[m], g, stop,
                ))

    with ThreadPoolExecutor(max_workers=max(1, max_parallel_trajectories)) as pool:
        futs = [pool.submit(fn) for fn in tasks]
        for fut in as_completed(futs):
            try:
                fut.result()
            except BaseException:
                stop.set()
                raise


def seal_global_freeze(artifact: Path, guards: Mapping[str, CallBudgetGuard]) -> Json:
    """Verify exact 74+74=148 call rosters and seal all exploration + unseen candidate SHA256s before holdout."""
    expected_ids = {
        *(f"exp/{EXP_ANONYMOUS_IDS[s]}/{a}/c{r:02d}" for s in EXP_SYMBOLS for a in EXP_ARMS for r in range(1, EXP_ROUNDS + 1)),
        *(f"prior/{UNSEEN_ANONYMOUS_IDS[s]}/{a}/c01" for s in UNSEEN_ALL_SYMBOLS for a in PRIOR_ARMS),
    }
    calls_summary: Json = {}
    for model in MODELS:
        entries = guards[model].entries()
        reserved = [e for e in entries if e["event"] == "reserved"]
        completed = [e for e in entries if e["event"] == "completed"]
        if len(reserved) != MODEL_CALL_CAP or {e["call_id"] for e in reserved} != expected_ids:
            raise RuntimeError(f"{model} formal call roster incomplete ({len(reserved)}/{MODEL_CALL_CAP}); holdout blocked")
        if len(completed) != MODEL_CALL_CAP:
            raise RuntimeError(f"{model} has incomplete HTTP receipts ({len(completed)}/{MODEL_CALL_CAP}); holdout blocked")
        calls_summary[model] = {"reserved": len(reserved), "completed": len(completed)}

    b0_sha = source_hash(SEED_SOURCE)
    approved: dict[str, set[str]] = {ALL_ANONYMOUS_IDS[s]: {b0_sha} for s in ALL_SYMBOLS}
    candidate_sources: dict[str, str] = {b0_sha: SEED_SOURCE}
    trajectories: Json = {}
    for model in MODELS:
        for sym in EXP_SYMBOLS:
            anon = EXP_ANONYMOUS_IDS[sym]
            for arm in EXP_ARMS:
                key = f"{model}/{anon}/{arm}"
                rows = FoldingLedger(artifact / "trajectories" / model / anon / arm, impact_metric=STYLIZED_CF).records
                if len(rows) != EXP_ROUNDS + 1 or rows[0]["outcome"] != "SEED":
                    raise RuntimeError(f"Incomplete exploration trajectory {key}")
                active = rows[0]
                for row in rows:
                    if row.get("evaluation", {}).get("status") == "VALID":
                        sha = row["source_sha256"]
                        approved[anon].add(sha)
                        candidate_sources[sha] = row["source"]
                    if row["outcome"] == "PROMOTED":
                        active = row
                trajectories[key] = {"final_id": active["cand_id"], "final_sha256": active["source_sha256"]}

    prior_exam: Json = {}
    for model in MODELS:
        for sym in UNSEEN_ALL_SYMBOLS:
            anon = UNSEEN_ANONYMOUS_IDS[sym]
            for arm in PRIOR_ARMS:
                key = f"{model}/{anon}/{arm}"
                rec = _read(artifact / "zero_residual" / model / anon / arm / "record.json")
                if rec["outcome"] == "GATE_PASSED" and rec.get("source_sha256"):
                    sha = rec["source_sha256"]
                    approved[anon].add(sha)
                    candidate_sources[sha] = rec["source"]
                    prior_exam[key] = {"gate_status": "GATE_PASSED", "candidate_sha256": sha}
                else:
                    prior_exam[key] = {"gate_status": rec["outcome"], "candidate_sha256": None}

    cand_dir = artifact / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    (cand_dir / "B0.py").write_text(SEED_SOURCE, encoding="utf-8")
    for sha, src in sorted(candidate_sources.items()):
        if sha != b0_sha:
            (cand_dir / f"{sha[:12]}.py").write_text(src, encoding="utf-8")

    freeze_doc = {
        "schema": "szse-m4b1-global-freeze-v1",
        "formal_calls_by_model": calls_summary,
        "total_formal_calls": sum(v["reserved"] for v in calls_summary.values()),
        "b0_sha256": b0_sha,
        "approved": {anon: sorted(digests) for anon, digests in approved.items()},
        "trajectories": trajectories,
        "prior_exam": prior_exam,
    }
    _freeze(artifact / "freeze.json", freeze_doc)
    print("GLOBAL FREEZE SEALED (148/148 formal calls); 20-day SZSE holdout authorized", flush=True)
    return freeze_doc


def _collect_source_map(artifact: Path) -> dict[str, str]:
    out = {source_hash(SEED_SOURCE): SEED_SOURCE}
    for model in MODELS:
        for sym in EXP_SYMBOLS:
            anon = EXP_ANONYMOUS_IDS[sym]
            for arm in EXP_ARMS:
                for row in FoldingLedger(artifact / "trajectories" / model / anon / arm, impact_metric=STYLIZED_CF).records:
                    if row.get("source") and row.get("source_sha256"):
                        out[row["source_sha256"]] = row["source"]
        for sym in UNSEEN_ALL_SYMBOLS:
            anon = UNSEEN_ANONYMOUS_IDS[sym]
            for arm in PRIOR_ARMS:
                rec = _read(artifact / "zero_residual" / model / anon / arm / "record.json")
                if rec.get("source") and rec.get("source_sha256"):
                    out[rec["source_sha256"]] = rec["source"]
    return out


def verify_holdout_20d(
    artifact: Path, evaluators: Mapping[str, Any], freeze: Json, *,
    work_root: Path | None = None, m4b_work_root: Path | None = None, max_workers: int = 2,
) -> Json:
    """Run one-shot 20-day holdout verification on all 11 stocks for B0 and all frozen candidates."""
    path = artifact / "holdout.json"
    if path.exists():
        return _read(path)
    receipts_dir = artifact / "holdout_receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    source_map = _collect_source_map(artifact)
    b0_sha = freeze["b0_sha256"]

    def _verify_one(sym: str) -> tuple[str, Json]:
        ev = evaluators[sym]
        anon = ev.env_id
        receipt = ev.authorize_holdout(artifact / "freeze.json")
        _freeze(receipts_dir / f"{anon}-holdout-receipt.json", receipt)
        if work_root is not None:
            seed_b0_holdout_cache_from_m4b(work_root, m4b_work_root, sym)
        digests = freeze["approved"][anon]
        base = ev.evaluate(SEED_SOURCE, split="holdout_test")
        if base.get("status") != "VALID":
            raise RuntimeError(f"Holdout B0 failed on {anon}: {base.get('status')}")
        evaluated: dict[str, Json] = {}
        for sha in digests:
            cand = base if sha == b0_sha else ev.evaluate(source_map[sha], split="holdout_test")
            against = paired_summary(cand, base) if cand.get("status") == "VALID" else {}
            compact_cand = {k: v for k, v in cand.items() if k != "seed_daily"}
            evaluated[sha] = {"evaluation": compact_cand, "against_B0": against}
        print(f"HOLDOUT {anon} COMPLETE ({len(digests)} models)", flush=True)
        return anon, evaluated

    holdout: dict[str, Json] = {}
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs = [pool.submit(_verify_one, sym) for sym in ALL_SYMBOLS]
        for fut in as_completed(futs):
            anon, res = fut.result()
            holdout[anon] = res
    ordered = {ALL_ANONYMOUS_IDS[sym]: holdout[ALL_ANONYMOUS_IDS[sym]] for sym in ALL_SYMBOLS}
    _freeze(path, ordered)
    return ordered


def _regret_market_metric(rows: list[Json], final_sha: str, stock_holdout: Json, metric: str) -> Json:
    ids = {r["source_sha256"] for r in rows if r.get("evaluation", {}).get("status") == "VALID"}
    by_model: dict[str, dict[int, float]] = {}
    for sha in ids:
        ev = stock_holdout[sha]["evaluation"]
        if ev.get("status") != "VALID":
            return {"estimate": None, "reason": "oracle_eval_unavailable", "paired_days": 0, "oracle_models": len(ids)}
        vals = {
            int(d["trading_date"]): float(d[metric])
            for d in ev["daily"]
            if d.get(metric) is not None and isfinite(d[metric])
        }
        by_model[sha] = vals
    common = set.intersection(*(set(v) for v in by_model.values())) if by_model else set()
    if len(common) < MIN_DAYS:
        return {"estimate": None, "reason": "insufficient_common_days", "paired_days": len(common), "oracle_models": len(ids)}
    means = {sha: sum(v[d] for d in sorted(common)) / len(common) for sha, v in by_model.items()}
    best = min(means, key=lambda s: (means[s], s))
    return {
        "estimate": max(0.0, means[final_sha] - means[best]),
        "paired_days": len(common),
        "oracle_models": len(ids),
        "best_sha256": best,
        "final_value": means[final_sha],
        "oracle_value": means[best],
    }


def _pool_panel_across_stocks(
    per_stock_effects: Mapping[str, Json], stock_dates: Mapping[str, Sequence[int]],
) -> Json:
    """Compute stock-level (N=len(stocks)), stock-day-level, and shared-date day-cluster bootstrap summaries."""
    stocks = list(per_stock_effects)
    common_dates = sorted(set.intersection(*(set(stock_dates[s]) for s in stocks)))
    out: Json = {}
    for metric in SUMMARY_METRICS:
        stock_ests = [_finite(per_stock_effects[s].get(metric, {}).get("estimate")) for s in stocks]
        finite_ests = [x for x in stock_ests if x is not None]
        stock_level = {
            "n_stocks_valid": len(finite_ests),
            "n_stocks_total": len(stocks),
            "mean": fmean(finite_ests) if finite_ests else None,
            "median": median(finite_ests) if finite_ests else None,
            "sd": stdev(finite_ests) if len(finite_ests) > 1 else (0.0 if len(finite_ests) == 1 else None),
            "improved_stocks": sum(x < 0.0 for x in finite_ests),
        }
        flat_days: list[float | None] = []
        date_maps: dict[str, dict[int, float | None]] = {}
        for s in stocks:
            d_list = per_stock_effects[s].get(metric, {}).get("daily") or [None] * len(stock_dates[s])
            mapped = {int(dt): _finite(v) for dt, v in zip(stock_dates[s], d_list, strict=True)}
            date_maps[s] = mapped
            flat_days.extend(mapped[int(dt)] for dt in stock_dates[s])
        stock_day_level = summarize_days(flat_days)

        equal_day: list[float | None] = []
        for dt in common_dates:
            vals = [date_maps[s][dt] for s in stocks if date_maps[s][dt] is not None]
            equal_day.append(fmean(vals) if len(vals) == len(stocks) else None)
        avail_day = [
            fmean([date_maps[s][dt] for s in stocks if date_maps[s][dt] is not None])
            if any(date_maps[s][dt] is not None for s in stocks) else None
            for dt in common_dates
        ]
        out[metric] = {
            "stock_level": stock_level,
            "stock_day_level": stock_day_level,
            "day_cluster_complete": summarize_days(equal_day),
            "day_cluster_available": summarize_days(avail_day),
        }
    return out


def _trajectory_alignment_summary(exp_tracks: Mapping[str, Json], model: str) -> Json:
    """Aggregate alignment with N=4 independent stock trajectories as the primary unit (preventing pseudo-replication)."""
    by_arm: Json = {}
    for arm in EXP_ARMS:
        card_rates = [exp_tracks[f"{model}/{EXP_ANONYMOUS_IDS[s]}/{arm}"]["card_aligned_count"] / EXP_ROUNDS for s in EXP_SYMBOLS]
        z_rates = [exp_tracks[f"{model}/{EXP_ANONYMOUS_IDS[s]}/{arm}"]["z_axis_aligned_count"] / EXP_ROUNDS for s in EXP_SYMBOLS]
        open_rates = [exp_tracks[f"{model}/{EXP_ANONYMOUS_IDS[s]}/{arm}"]["open_innovation_count"] / EXP_ROUNDS for s in EXP_SYMBOLS]
        by_arm[arm] = {
            "n_trajectories": len(EXP_SYMBOLS),
            "card_aligned_rate": {
                "mean": fmean(card_rates), "sd": stdev(card_rates),
                "by_stock": {EXP_ANONYMOUS_IDS[s]: r for s, r in zip(EXP_SYMBOLS, card_rates, strict=True)},
            },
            "z_axis_aligned_rate": {
                "mean": fmean(z_rates), "sd": stdev(z_rates),
                "by_stock": {EXP_ANONYMOUS_IDS[s]: r for s, r in zip(EXP_SYMBOLS, z_rates, strict=True)},
            },
            "open_innovation_rate": {
                "mean": fmean(open_rates), "sd": stdev(open_rates),
                "by_stock": {EXP_ANONYMOUS_IDS[s]: r for s, r in zip(EXP_SYMBOLS, open_rates, strict=True)},
            },
        }
    paired_contrasts: Json = {}
    for comp_arm in ("d_only", "shuffled_z_d"):
        c_diffs = [
            by_arm["true_z_d"]["card_aligned_rate"]["by_stock"][EXP_ANONYMOUS_IDS[s]]
            - by_arm[comp_arm]["card_aligned_rate"]["by_stock"][EXP_ANONYMOUS_IDS[s]]
            for s in EXP_SYMBOLS
        ]
        z_diffs = [
            by_arm["true_z_d"]["z_axis_aligned_rate"]["by_stock"][EXP_ANONYMOUS_IDS[s]]
            - by_arm[comp_arm]["z_axis_aligned_rate"]["by_stock"][EXP_ANONYMOUS_IDS[s]]
            for s in EXP_SYMBOLS
        ]
        paired_contrasts[f"true_z_d_minus_{comp_arm}"] = {
            "n_trajectories": len(EXP_SYMBOLS),
            "card_aligned_rate_diff": {
                "mean": fmean(c_diffs), "sd": stdev(c_diffs),
                "trajectories_positive": sum(d > 0.0 for d in c_diffs),
                "trajectories_nonnegative": sum(d >= 0.0 for d in c_diffs),
                "by_stock": {EXP_ANONYMOUS_IDS[s]: d for s, d in zip(EXP_SYMBOLS, c_diffs, strict=True)},
            },
            "z_axis_aligned_rate_diff": {
                "mean": fmean(z_diffs), "sd": stdev(z_diffs),
                "trajectories_positive": sum(d > 0.0 for d in z_diffs),
                "trajectories_nonnegative": sum(d >= 0.0 for d in z_diffs),
                "by_stock": {EXP_ANONYMOUS_IDS[s]: d for s, d in zip(EXP_SYMBOLS, z_diffs, strict=True)},
            },
        }
    return {"by_arm": by_arm, "paired_contrasts": paired_contrasts}


def summarize_study(
    artifact: Path, freeze: Json, holdout: Json, guards: Mapping[str, CallBudgetGuard], wall_seconds: float,
) -> Json:
    b0_sha = freeze["b0_sha256"]
    stock_dates = {
        ALL_ANONYMOUS_IDS[s]: [int(r["trading_date"]) for r in holdout[ALL_ANONYMOUS_IDS[s]][b0_sha]["evaluation"]["daily"]]
        for s in ALL_SYMBOLS
    }

    compliance: Json = {}
    for model in MODELS:
        entries = guards[model].entries()
        comp = [e for e in entries if e["event"] == "completed"]
        exp_rows = [
            row
            for s in EXP_SYMBOLS
            for a in EXP_ARMS
            for row in FoldingLedger(artifact / "trajectories" / model / EXP_ANONYMOUS_IDS[s] / a, impact_metric=STYLIZED_CF).records[1:]
        ]
        prior_rows = [
            _read(artifact / "zero_residual" / model / UNSEEN_ANONYMOUS_IDS[s] / a / "record.json")
            for s in UNSEEN_ALL_SYMBOLS
            for a in PRIOR_ARMS
        ]
        prior_clean_rows = [
            _read(artifact / "zero_residual" / model / UNSEEN_ANONYMOUS_IDS[s] / a / "record.json")
            for s in UNSEEN_CLEAN_SYMBOLS
            for a in PRIOR_ARMS
        ]
        exp_parsed = [r for r in exp_rows if r.get("prediction") and r["outcome"] not in ("INVALID_PROPOSAL", "PROVIDER_ERROR", "INTERRUPTED_CALL")]
        prior_parsed = [r for r in prior_rows if r.get("prediction") and r["outcome"] not in ("INVALID_PROPOSAL", "PROVIDER_ERROR", "INTERRUPTED_CALL")]
        compliance[model] = {
            "formal_calls": guards[model].count,
            "completed_receipts": len(comp),
            "exploration_calls": len(exp_rows),
            "prior_exam_calls": len(prior_rows),
            "input_tokens": sum(e["input_tokens"] for e in comp if e.get("input_tokens") is not None),
            "output_tokens": sum(e["output_tokens"] for e in comp if e.get("output_tokens") is not None),
            "exp_parsed": len(exp_parsed),
            "exp_valid": sum(r.get("evaluation", {}).get("status") == "VALID" for r in exp_rows),
            "exp_gate_rejected": sum(r["outcome"] == "GATE_REJECTED" for r in exp_rows),
            "exp_prompt_capacity_rejected": sum(r["outcome"] == "PROMPT_CAPACITY_REJECTED" for r in exp_rows),
            "exp_evaluation_failed": sum(r["outcome"] == "EVALUATION_FAILED" for r in exp_rows),
            "exp_nonfinite_loss": sum(r["outcome"] == "NONFINITE_LOSS" for r in exp_rows),
            "exp_duplicate_rejected": sum(r["outcome"] == "DUPLICATE_REJECTED" for r in exp_rows),
            "exp_open_innovation": sum(r.get("selected_card_ids") == [] for r in exp_parsed),
            "exp_card_entropy": compute_card_entropy(exp_rows),
            "prior_parsed": len(prior_parsed),
            "prior_gate_passed": sum(r["outcome"] == "GATE_PASSED" for r in prior_rows),
            "prior_gate_rejected": sum(r["outcome"] == "GATE_REJECTED" for r in prior_rows),
            "prior_prompt_capacity_rejected": sum(r["outcome"] == "PROMPT_CAPACITY_REJECTED" for r in prior_rows),
            "prior_holdout_valid": sum(
                r["outcome"] == "GATE_PASSED"
                and holdout[r["env_id"]][r["source_sha256"]]["evaluation"].get("status") == "VALID"
                for r in prior_rows
            ),
            "prior_open_innovation": sum(r.get("selected_card_ids") == [] for r in prior_parsed),
            "prior_all14_card_entropy": compute_card_entropy(prior_rows),
            "prior_clean12_card_entropy": compute_card_entropy(prior_clean_rows),
        }

    exp_tracks: Json = {}
    exp_cross_arm: Json = {}
    exp_by_model_arm: Json = {m: {} for m in MODELS}
    exp_trajectory_alignment: Json = {}
    for model in MODELS:
        for sym in EXP_SYMBOLS:
            anon = EXP_ANONYMOUS_IDS[sym]
            for arm in EXP_ARMS:
                key = f"{model}/{anon}/{arm}"
                rows = FoldingLedger(artifact / "trajectories" / model / anon / arm, impact_metric=STYLIZED_CF).records
                final_id = freeze["trajectories"][key]["final_id"]
                final_sha = freeze["trajectories"][key]["final_sha256"]
                final_row = next(r for r in rows if r["cand_id"] == final_id)
                attempts = rows[1:]
                verdicts = {
                    v: sum(r.get("prediction_verdict", "NOT_EVALUABLE") == v for r in attempts)
                    for v in ("SUPPORTED", "REFUTED", "INCONCLUSIVE", "NOT_EVALUABLE")
                }
                exp_tracks[key] = {
                    "final_id": final_id,
                    "final_sha256": final_sha,
                    "promotion_reason": final_row.get("promotion_reason"),
                    "valid_count": sum(r.get("evaluation", {}).get("status") == "VALID" for r in attempts),
                    "promoted_count": sum(r["outcome"] == "PROMOTED" for r in attempts),
                    "tier1_generative_stability_count": sum(
                        r["outcome"] == "PROMOTED" and r.get("promotion_reason") == "tier1_generative_stability" for r in attempts
                    ),
                    "tier2_stylized_response_count": sum(
                        r["outcome"] == "PROMOTED" and r.get("promotion_reason") == "tier2_stylized_response" for r in attempts
                    ),
                    "viability_recovery_count": sum(
                        r["outcome"] == "PROMOTED" and r.get("promotion_reason") == "viability_recovery" for r in attempts
                    ),
                    "stepping_stone_count": sum(r["outcome"] == "STEPPING_STONE" for r in attempts),
                    "duplicate_count": sum(r["outcome"] == "DUPLICATE_REJECTED" for r in attempts),
                    "card_aligned_count": sum(_card_aligned(r, sym) for r in attempts),
                    "z_axis_aligned_count": sum(_z_axis_aligned(r, sym) for r in attempts),
                    "open_innovation_count": sum(
                        bool(r.get("prediction")) and r.get("selected_card_ids") == []
                        and r["outcome"] not in ("INVALID_PROPOSAL", "PROVIDER_ERROR", "INTERRUPTED_CALL")
                        for r in attempts
                    ),
                    "verdicts": verdicts,
                    "regret_nll": _regret_market_metric(rows, final_sha, holdout[anon], "val_nll_total"),
                    "regret_exhausted": _regret_market_metric(rows, final_sha, holdout[anon], "exhausted_replicate_rate"),
                    "regret_stylized_impact": _regret_market_metric(rows, final_sha, holdout[anon], "stylized_impact_mae"),
                    "against_B0": {m: holdout[anon][final_sha]["against_B0"].get(m) for m in SUMMARY_METRICS},
                }
            true_sha = freeze["trajectories"][f"{model}/{anon}/true_z_d"]["final_sha256"]
            true_ev = holdout[anon][true_sha]["evaluation"]
            for comp_arm in ("d_only", "shuffled_z_d"):
                comp_sha = freeze["trajectories"][f"{model}/{anon}/{comp_arm}"]["final_sha256"]
                comp_ev = holdout[anon][comp_sha]["evaluation"]
                diff = paired_summary(true_ev, comp_ev)
                exp_cross_arm[f"{model}/{anon}/true_z_d-vs-{comp_arm}"] = {m: diff.get(m) for m in SUMMARY_METRICS}

        exp_trajectory_alignment[model] = _trajectory_alignment_summary(exp_tracks, model)

        for arm in EXP_ARMS:
            sub = [exp_tracks[f"{model}/{EXP_ANONYMOUS_IDS[s]}/{arm}"] for s in EXP_SYMBOLS]
            tot = len(EXP_SYMBOLS) * EXP_ROUNDS
            s_cnt = sum(x["verdicts"]["SUPPORTED"] for x in sub)
            r_cnt = sum(x["verdicts"]["REFUTED"] for x in sub)
            i_cnt = sum(x["verdicts"]["INCONCLUSIVE"] for x in sub)
            n_cnt = sum(x["verdicts"]["NOT_EVALUABLE"] for x in sub)
            per_stock_eff = {
                EXP_ANONYMOUS_IDS[s]: holdout[EXP_ANONYMOUS_IDS[s]][freeze["trajectories"][f"{model}/{EXP_ANONYMOUS_IDS[s]}/{arm}"]["final_sha256"]]["against_B0"]
                for s in EXP_SYMBOLS
            }
            reg_nll = [x["regret_nll"]["estimate"] for x in sub if x["regret_nll"]["estimate"] is not None]
            reg_exh = [x["regret_exhausted"]["estimate"] for x in sub if x["regret_exhausted"]["estimate"] is not None]
            reg_imp = [x["regret_stylized_impact"]["estimate"] for x in sub if x["regret_stylized_impact"]["estimate"] is not None]
            exp_by_model_arm[model][arm] = {
                "attempts": tot,
                "n_trajectories": len(EXP_SYMBOLS),
                "trajectory_alignment": exp_trajectory_alignment[model]["by_arm"][arm],
                "card_aligned": sum(x["card_aligned_count"] for x in sub),
                "z_axis_aligned": sum(x["z_axis_aligned_count"] for x in sub),
                "open_innovations": sum(x["open_innovation_count"] for x in sub),
                "valid_candidates": sum(x["valid_count"] for x in sub),
                "promoted_total": sum(x["promoted_count"] for x in sub),
                "tier1_generative_stability": sum(x["tier1_generative_stability_count"] for x in sub),
                "tier2_stylized_response": sum(x["tier2_stylized_response_count"] for x in sub),
                "viability_recovery": sum(x["viability_recovery_count"] for x in sub),
                "stepping_stones": sum(x["stepping_stone_count"] for x in sub),
                "verdicts": {"SUPPORTED": s_cnt, "REFUTED": r_cnt, "INCONCLUSIVE": i_cnt, "NOT_EVALUABLE": n_cnt},
                "mean_regret": {
                    "val_nll_total": fmean(reg_nll) if reg_nll else None,
                    "exhausted_replicate_rate": fmean(reg_exh) if reg_exh else None,
                    "stylized_impact_mae": fmean(reg_imp) if reg_imp else None,
                },
                "pooled_4stock_against_B0": _pool_panel_across_stocks(
                    per_stock_eff, {EXP_ANONYMOUS_IDS[s]: stock_dates[EXP_ANONYMOUS_IDS[s]] for s in EXP_SYMBOLS},
                ),
            }
        for comp_arm in ("d_only", "shuffled_z_d"):
            per_stock_cross = {
                EXP_ANONYMOUS_IDS[s]: paired_summary(
                    holdout[EXP_ANONYMOUS_IDS[s]][freeze["trajectories"][f"{model}/{EXP_ANONYMOUS_IDS[s]}/true_z_d"]["final_sha256"]]["evaluation"],
                    holdout[EXP_ANONYMOUS_IDS[s]][freeze["trajectories"][f"{model}/{EXP_ANONYMOUS_IDS[s]}/{comp_arm}"]["final_sha256"]]["evaluation"],
                )
                for s in EXP_SYMBOLS
            }
            exp_by_model_arm[model][f"true_z_d-vs-{comp_arm}"] = _pool_panel_across_stocks(
                per_stock_cross, {EXP_ANONYMOUS_IDS[s]: stock_dates[EXP_ANONYMOUS_IDS[s]] for s in EXP_SYMBOLS},
            )

    prior_slots: Json = {}
    prior_pairs: Json = {}
    clean_panel: Json = {}
    ctrl_panel: Json = {}
    zero_effect_cache: dict[str, Json] = {
        anon: paired_summary(holdout[anon][b0_sha]["evaluation"], holdout[anon][b0_sha]["evaluation"])
        for anon in UNSEEN_ANONYMOUS_IDS.values()
    }

    for model in MODELS:
        itt_effects_by_arm: dict[str, dict[str, Json]] = {a: {} for a in PRIOR_ARMS}
        itt_true_vs_shuf: dict[str, Json] = {}
        for sym in UNSEEN_ALL_SYMBOLS:
            anon = UNSEEN_ANONYMOUS_IDS[sym]
            b0_ev = holdout[anon][b0_sha]["evaluation"]
            eff_evals: dict[str, Json] = {}
            for arm in PRIOR_ARMS:
                key = f"{model}/{anon}/{arm}"
                rec = _read(artifact / "zero_residual" / model / anon / arm / "record.json")
                sha = rec.get("source_sha256") if rec["outcome"] == "GATE_PASSED" else None
                cand_entry = holdout[anon].get(sha) if sha else None
                is_valid = cand_entry is not None and cand_entry["evaluation"].get("status") == "VALID"
                eval_status = cand_entry["evaluation"]["status"] if cand_entry is not None else rec["outcome"]
                eff_ev = cand_entry["evaluation"] if is_valid else b0_ev
                eff_evals[arm] = eff_ev
                itt_against_b0 = cand_entry["against_B0"] if is_valid else zero_effect_cache[anon]
                if sym in UNSEEN_CLEAN_SYMBOLS:
                    itt_effects_by_arm[arm][anon] = itt_against_b0
                prior_slots[key] = {
                    "gate_status": rec["outcome"],
                    "eval_status": eval_status,
                    "deployed": "c01" if is_valid else "B0_fallback",
                    "deployed_sha256": sha if is_valid else b0_sha,
                    "selected_card_ids": rec.get("selected_card_ids", []),
                    "card_aligned": _card_aligned(rec, sym),
                    "z_axis_aligned": _z_axis_aligned(rec, sym),
                    "open_innovation": (
                        bool(rec.get("prediction")) and rec.get("selected_card_ids") == []
                        and rec["outcome"] not in ("INVALID_PROPOSAL", "PROVIDER_ERROR", "INTERRUPTED_CALL")
                    ),
                    "prediction": rec.get("prediction", {}),
                    "itt_against_B0": {m: itt_against_b0.get(m) for m in SUMMARY_METRICS},
                }
            tvs = paired_summary(eff_evals["true_z_only"], eff_evals["shuffled_z_only"])
            prior_pairs[f"{model}/{anon}/true_vs_shuffled_itt"] = {m: tvs.get(m) for m in SUMMARY_METRICS}
            if sym in UNSEEN_CLEAN_SYMBOLS:
                itt_true_vs_shuf[anon] = tvs

        clean_dates = {UNSEEN_ANONYMOUS_IDS[s]: stock_dates[UNSEEN_ANONYMOUS_IDS[s]] for s in UNSEEN_CLEAN_SYMBOLS}
        clean_panel[model] = {
            "alignment": {
                arm: {
                    "n_stocks": len(UNSEEN_CLEAN_SYMBOLS),
                    "gate_passed": sum(prior_slots[f"{model}/{UNSEEN_ANONYMOUS_IDS[s]}/{arm}"]["gate_status"] == "GATE_PASSED" for s in UNSEEN_CLEAN_SYMBOLS),
                    "holdout_valid": sum(prior_slots[f"{model}/{UNSEEN_ANONYMOUS_IDS[s]}/{arm}"]["deployed"] == "c01" for s in UNSEEN_CLEAN_SYMBOLS),
                    "card_aligned": sum(prior_slots[f"{model}/{UNSEEN_ANONYMOUS_IDS[s]}/{arm}"]["card_aligned"] for s in UNSEEN_CLEAN_SYMBOLS),
                    "z_axis_aligned": sum(prior_slots[f"{model}/{UNSEEN_ANONYMOUS_IDS[s]}/{arm}"]["z_axis_aligned"] for s in UNSEEN_CLEAN_SYMBOLS),
                    "open_innovation": sum(prior_slots[f"{model}/{UNSEEN_ANONYMOUS_IDS[s]}/{arm}"]["open_innovation"] for s in UNSEEN_CLEAN_SYMBOLS),
                    "card_entropy": compute_card_entropy([
                        _read(artifact / "zero_residual" / model / UNSEEN_ANONYMOUS_IDS[s] / arm / "record.json")
                        for s in UNSEEN_CLEAN_SYMBOLS
                    ]),
                }
                for arm in PRIOR_ARMS
            },
            "true_z_only_vs_B0_itt": _pool_panel_across_stocks(itt_effects_by_arm["true_z_only"], clean_dates),
            "shuffled_z_only_vs_B0_itt": _pool_panel_across_stocks(itt_effects_by_arm["shuffled_z_only"], clean_dates),
            "true_vs_shuffled_itt": _pool_panel_across_stocks(itt_true_vs_shuf, clean_dates),
        }
        ctrl_anon = UNSEEN_ANONYMOUS_IDS[UNSEEN_CTRL_SYMBOL]
        ctrl_panel[model] = {
            "true_z_only": prior_slots[f"{model}/{ctrl_anon}/true_z_only"],
            "shuffled_z_only": prior_slots[f"{model}/{ctrl_anon}/shuffled_z_only"],
            "true_vs_shuffled_itt": prior_pairs[f"{model}/{ctrl_anon}/true_vs_shuffled_itt"],
        }

    return {
        "schema": "szse-m4b1-study-summary-v1",
        "truth_hierarchy": {
            "tier1_primary": list(TIER1_REAL_METRICS),
            "tier2_secondary_stylized": list(TIER2_STYLIZED_METRICS),
        },
        "compliance": compliance,
        "exploration": {
            "tracks": exp_tracks,
            "trajectory_alignment": exp_trajectory_alignment,
            "cross_arm": exp_cross_arm,
            "by_model_arm": exp_by_model_arm,
        },
        "unseen_prior_exam": {
            "slots": prior_slots,
            "stock_true_vs_shuffled": prior_pairs,
            "clean_6stock_panel": clean_panel,
            "low_qrec_control": ctrl_panel,
        },
        "wall_seconds": wall_seconds,
    }


def _select_szse_transplant_roster(artifact: Path, freeze: Json) -> tuple[dict[str, str], list[Json]]:
    """Extract all non-B0 promoted exploration winners + dev-significant open-innovation candidates across both models."""
    sources: dict[str, str] = {}
    claims_by_key: dict[tuple[str, str, str, str], Json] = {}
    for model in MODELS:
        for sym in EXP_SYMBOLS:
            anon = EXP_ANONYMOUS_IDS[sym]
            for arm in EXP_ARMS:
                track = f"{model}/{anon}/{arm}"
                rows = FoldingLedger(artifact / "trajectories" / model / anon / arm, impact_metric=STYLIZED_CF).records
                final_id = freeze["trajectories"][track]["final_id"]
                for row in rows[1:]:
                    if row.get("evaluation", {}).get("status") != "VALID":
                        continue
                    pred = row.get("prediction") or {}
                    if not pred:
                        continue
                    is_winner = row["cand_id"] == final_id and final_id != "B0"
                    target = pred["target_metric"]
                    interval = (row.get("deltas") or {}).get(target, {}).get("interval")
                    is_open_sig = row.get("selected_card_ids") == [] and interval is not None and interval[1] < 0.0
                    if not (is_winner or is_open_sig):
                        continue
                    sha = row["source_sha256"]
                    sources[sha] = row["source"]
                    z_metric = pred["weaker_when_z_metric"]
                    z_dir = pred["weaker_when_z_direction"]
                    pair_name = Z_TO_SZSE_PAIR[z_metric]
                    pair_syms = SZSE_TRANSPLANT_PAIRS[pair_name]
                    role = (
                        "final_winner+open_innovation" if is_winner and is_open_sig
                        else "final_winner" if is_winner else "open_innovation"
                    )
                    key = (sha, z_metric, z_dir, target)
                    origin = f"{track}/{row['cand_id']}"
                    if key not in claims_by_key:
                        claims_by_key[key] = {
                            "claim_id": origin.replace("/", "-"),
                            "models": [model],
                            "origins": [origin],
                            "origin_envs": [anon],
                            "origin_arms": [arm],
                            "role": role,
                            "promotion_reasons": [row.get("promotion_reason")] if row.get("promotion_reason") else [],
                            "source_sha256": sha,
                            "selected_card_ids": list(row.get("selected_card_ids", [])),
                            "target_metric": target,
                            "expected_direction": pred["expected_direction"],
                            "weaker_when_z_metric": z_metric,
                            "weaker_when_z_direction": z_dir,
                            "data_regime_diagnosis": pred["data_regime_diagnosis"],
                            "regime_hypothesis": pred["regime_hypothesis"],
                            "pair_name": pair_name,
                            "pair_anonymous_ids": [EXP_ANONYMOUS_IDS[pair_syms[0]], EXP_ANONYMOUS_IDS[pair_syms[1]]],
                        }
                    else:
                        ex = claims_by_key[key]
                        ex["origins"].append(origin)
                        if model not in ex["models"]:
                            ex["models"].append(model)
                        if anon not in ex["origin_envs"]:
                            ex["origin_envs"].append(anon)
                        if arm not in ex["origin_arms"]:
                            ex["origin_arms"].append(arm)
                        if row.get("promotion_reason") and row["promotion_reason"] not in ex["promotion_reasons"]:
                            ex["promotion_reasons"].append(row["promotion_reason"])
                        if is_winner and "final_winner" not in ex["role"]:
                            ex["role"] = "final_winner+open_innovation"
    claims = sorted(claims_by_key.values(), key=lambda c: (c["pair_name"], c["claim_id"]))
    return sources, claims


def _seed_transplant_work_from_study(work_root: Path, pair_work: Path, syms: Sequence[str], digests: Sequence[str]) -> None:
    """Reuse already-computed B0 & origin-stock checkpoints/evals inside Loop 2 after global holdout is complete."""
    b0_sha = source_hash(SEED_SOURCE)
    for sym in syms:
        src_sym = work_root / sym
        dst_sym = pair_work / sym
        if (src_sym / "calibration.json").is_file() and not (dst_sym / "calibration.json").is_file():
            dst_sym.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_sym / "calibration.json", dst_sym / "calibration.json")
        for sha in (b0_sha, *digests):
            src_m = src_sym / "models" / sha
            if not src_m.is_dir():
                continue
            dst_m = dst_sym / "models" / sha
            dst_m.mkdir(parents=True, exist_ok=True)
            for fname in ("103.pt", "137.pt", "211.pt", "fit.json", "dev.json", "holdout_test.json"):
                if (src_m / fname).is_file() and not (dst_m / fname).is_file():
                    shutil.copyfile(src_m / fname, dst_m / fname)


def run_loop2_szse_transplants(
    artifact: Path, work: Path, market_root: Path, locked_manifest_path: Path, freeze: Json, *,
    evaluator_factory: Any = SZSEDiscoveryEvaluator, worker_semaphore: Semaphore | None = None,
) -> Json:
    """Seal szse-transplant-freeze.json, then run zero-API SZSE cross-stock counterfactual transplants."""
    out_dir = artifact / "transplants"
    summary_path = out_dir / "transplant_summary.json"
    if summary_path.exists():
        return _read(summary_path)
    started = perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    sources, claims = _select_szse_transplant_roster(artifact, freeze)
    by_pair: dict[str, list[str]] = {}
    for c in claims:
        by_pair.setdefault(c["pair_name"], [])
        if c["source_sha256"] not in by_pair[c["pair_name"]]:
            by_pair[c["pair_name"]].append(c["source_sha256"])
    for lst in by_pair.values():
        lst.sort()

    roster_doc = {
        "schema": "szse-m4b1-loop2-transplant-v1",
        "api_calls": 0,
        "reference_sha256": source_hash(SEED_SOURCE),
        "pairs": {
            pair: {
                "symbols": list(SZSE_TRANSPLANT_PAIRS[pair]),
                "anonymous_ids": [EXP_ANONYMOUS_IDS[s] for s in SZSE_TRANSPLANT_PAIRS[pair]],
                "candidate_digests": digests,
            }
            for pair, digests in sorted(by_pair.items())
        },
        "claims": claims,
    }
    _freeze(artifact / "szse-transplant-freeze.json", roster_doc)

    pair_results: dict[str, Json] = {}
    for pair_name, digests in sorted(by_pair.items()):
        pair_syms = SZSE_TRANSPLANT_PAIRS[pair_name]
        pair_work = work / "transplants" / pair_name
        _seed_transplant_work_from_study(work, pair_work, pair_syms, digests)
        pair_cands = {d: sources[d] for d in digests}
        print(f"SZSE TRANSPLANT {pair_name} ({pair_syms[0]} <-> {pair_syms[1]}): {len(digests)} frozen models", flush=True)
        res = szse_transplant_contrast(
            pair_work, market_root, locked_manifest_path, pair_cands, SEED_SOURCE,
            symbols=pair_syms, evaluator_factory=evaluator_factory, worker_semaphore=worker_semaphore,
        )
        shutil.copyfile(pair_work / "pair-transplant-freeze.json", out_dir / f"{pair_name}-freeze.json")
        atomic_write_json(out_dir / f"{pair_name}.json", res)
        pair_results[pair_name] = res

    evaluated_claims = []
    for claim in claims:
        pair_res = pair_results[claim["pair_name"]]
        entry = pair_res["candidates"][claim["source_sha256"]]
        boundary = evaluate_szse_boundary_claim(
            entry, pair_res["stock_z"], claim["weaker_when_z_metric"],
            claim["weaker_when_z_direction"], claim["target_metric"],
        )
        s0, s1 = pair_res["symbols"]
        metrics_out: Json = {}
        if entry.get("status") == "VALID":
            for m in dict.fromkeys((
                claim["target_metric"], "exhausted_replicate_rate", "val_nll_total",
                "stylized_impact_mae", "post_stop_relaxation_delta",
            )):
                metrics_out[m] = {
                    "tau_s0": entry["tau"][s0][m],
                    "tau_s1": entry["tau"][s1][m],
                    "tau_s1_minus_s0": entry["tau_difference"][m],
                }
        evaluated_claims.append({
            **claim, "candidate_status": entry.get("status"),
            "boundary_evaluation": boundary, "metrics": metrics_out,
        })

    summary = {
        "schema": "szse-m4b1-loop2-transplant-summary-v1",
        "api_calls": 0,
        "szse_transplant_freeze_sha256": _digest(artifact / "szse-transplant-freeze.json"),
        "unique_transplanted_models": len(sources),
        "total_claims": len(evaluated_claims),
        "verdict_counts": {
            v: sum(c["boundary_evaluation"]["verdict"] == v for c in evaluated_claims)
            for v in ("BOUNDARY_CONFIRMED", "BOUNDARY_REFUTED", "INCONCLUSIVE")
        },
        "claims": evaluated_claims,
        "wall_seconds": perf_counter() - started,
    }
    atomic_write_json(summary_path, summary)
    print(f"SZSE LOOP 2 TRANSPLANT COMPLETE ({len(evaluated_claims)} claims, 0 API calls)", flush=True)
    return summary


def _make_calibrated_evaluator(
    work: Path, market_root: Path, locked_path: Path, sym: str, *, worker_semaphore: Semaphore | None = None,
) -> SZSEDiscoveryEvaluator:
    return SZSEDiscoveryEvaluator(
        work, market_root, locked_path, sym,
        exp_train_seconds=900.0, holdout_train_seconds=1200.0,
        calibrated_z=True, gate_batch_seconds=2.5, use_market_gate_slice=True,
        worker_semaphore=worker_semaphore,
    )


def run_study(
    *, artifact_root: Path, work_root: Path, market_data_root: Path, stochopia_root: Path,
    locked_manifest_path: Path | None = None, tokenizer_dir: Path | None = None,
    token_counter: Callable[[Messages], int] | None = None,
    m4b_work_root: Path | None = None,
    max_parallel_trajectories: int = 2, max_worker_procs: int = 4,
    preflight_only: bool = False, models_path: Path = DEFAULT_MODELS_PATH,
    client_factory: ClientFactory = create_client,
    evaluator_factory: Any = _make_calibrated_evaluator,
    gate_fn: Callable[[str], str | None] | None = None,
) -> Json:
    artifact, work = artifact_root.expanduser().resolve(), work_root.expanduser().resolve()
    market_root = market_data_root.expanduser().resolve()
    stochopia = stochopia_root.expanduser().resolve()
    m4b_work = m4b_work_root.expanduser().resolve() if m4b_work_root is not None else None
    locked_path = (
        locked_manifest_path.expanduser().resolve()
        if locked_manifest_path is not None
        else ROOT / "artifacts" / "p2-m4a-szse-stratification" / "locked_m4_manifest.json"
    )
    if (artifact.name != ARTIFACT_NAME or work.is_relative_to(artifact) or artifact.is_relative_to(work)
            or HISTORICAL_ARTIFACTS.intersection(artifact.parts) or HISTORICAL_ARTIFACTS.intersection(work.parts)):
        raise ValueError(f"Study requires isolated {ARTIFACT_NAME} artifact root and external work root")

    artifact.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    started = perf_counter()

    # Enforce mandatory Task 0b forensics gate BEFORE any preflight or formal API call
    assert_forensics_gate_passed(artifact)

    reg = build_registration(stochopia, locked_path, models_path)
    _freeze(artifact / "registration.json", reg)
    preflight_dual_models(artifact, models_path=models_path, client_factory=client_factory)
    if preflight_only:
        return {"status": "PREFLIGHT_OK"}

    work_reg = work / "study-registration.json"
    if not work_reg.exists() and any((work / sym).exists() for sym in ALL_SYMBOLS):
        raise ValueError("work root already contains an unrelated SZSE evaluation cache")
    _freeze(work_reg, {"registration_sha256": _digest(artifact / "registration.json"), "artifact_root": str(artifact)})

    reused_b0 = seed_b0_dev_cache_from_m4b(work, m4b_work)
    if reused_b0:
        print(f"REUSED M4b B0 DEV/CHECKPOINT CACHE FOR {reused_b0}/11 STOCKS", flush=True)

    worker_sem = Semaphore(max(1, int(max_worker_procs)))
    evaluators = {
        sym: evaluator_factory(work, market_root, locked_path, sym, worker_semaphore=worker_sem)
        for sym in ALL_SYMBOLS
    }
    baseline = evaluate_shared_baseline(artifact, evaluators, max_workers=max_parallel_trajectories)
    count = token_counter if token_counter is not None else build_shared_token_counter(tokenizer_dir)
    guards = {m: CallBudgetGuard(artifact / f"api_calls_{m}.jsonl", limit=MODEL_CALL_CAP) for m in MODELS}

    if not (artifact / "freeze.json").exists():
        if all(g.count == 0 for g in guards.values()):
            audit_initial_prompts(artifact, baseline, count)
        execute_formal_calls(
            artifact, evaluators, baseline, guards, count,
            max_parallel_trajectories=max_parallel_trajectories,
            models_path=models_path, client_factory=client_factory, gate=gate_fn,
        )
        freeze = seal_global_freeze(artifact, guards)
    else:
        freeze = seal_global_freeze(artifact, guards)

    holdout = verify_holdout_20d(
        artifact, evaluators, freeze, work_root=work, m4b_work_root=m4b_work, max_workers=max_parallel_trajectories,
    )
    summary_path = artifact / "study_summary.json"
    if not summary_path.exists():
        summary = summarize_study(artifact, freeze, holdout, guards, perf_counter() - started)
        atomic_write_json(summary_path, summary)
    else:
        summary = _read(summary_path)
    run_loop2_szse_transplants(
        artifact, work, market_root, locked_path, freeze,
        evaluator_factory=evaluator_factory, worker_semaphore=worker_sem,
    )
    print("P2-M4b.1 calibrated SZSE formal study complete!", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, default=ROOT / "artifacts" / ARTIFACT_NAME)
    parser.add_argument("--work-root", type=Path, default=Path("/Users/williamqian/MarketData/Stochopia-SZSE-P2-M4/m4b1-work"))
    parser.add_argument("--m4b-work-root", type=Path, default=Path("/Users/williamqian/MarketData/Stochopia-SZSE-P2-M4/m4b-work"))
    parser.add_argument("--market-data-root", type=Path, default=Path("/Users/williamqian/MarketData/Stochopia-SZSE-P2-M4"))
    parser.add_argument("--stochopia-root", type=Path, default=Path("/Users/williamqian/GitHub/Stochopia-harness-v21"))
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("/Users/williamqian/MarketData/Stochopia-SZSE-P1/m4-tools/tokenizers"))
    parser.add_argument("--max-parallel-trajectories", type=int, default=2)
    parser.add_argument("--max-worker-procs", type=int, default=4)
    parser.add_argument("--env-file", type=Path, action="append", default=[])
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    load_dotenv_silent([
        *args.env_file,
        args.stochopia_root / ".env",
        Path("/Users/williamqian/GitHub/Stochopia/.env"),
        Path.home() / ".env",
    ])
    run_study(
        artifact_root=args.artifact_root,
        work_root=args.work_root,
        m4b_work_root=args.m4b_work_root,
        market_data_root=args.market_data_root,
        stochopia_root=args.stochopia_root,
        tokenizer_dir=args.tokenizer_dir,
        max_parallel_trajectories=args.max_parallel_trajectories,
        max_worker_procs=args.max_worker_procs,
        preflight_only=args.preflight_only,
    )


if __name__ == "__main__":
    main()
