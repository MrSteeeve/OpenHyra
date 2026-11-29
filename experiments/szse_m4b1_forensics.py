"""Task 0b mandatory gate: offline root-cause attribution of M4b DeepSeek gate rejections & 900s replay of 15 GPT timeouts."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from threading import Semaphore
from time import perf_counter
from typing import Any

from stochopia.common import atomic_write_json
from tasks.lob_world_model.folding_ledger import STYLIZED_CF, promotion_decision
from tasks.lob_world_model.gate import CandidateGate
from tasks.lob_world_model.synthetic_stats import paired_summary
from tasks.lob_world_model.szse_discovery_eval import EXP_ANONYMOUS_IDS, SZSEDiscoveryEvaluator

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[1]
ANON_TO_EXP_SYM = {v: k for k, v in EXP_ANONYMOUS_IDS.items()}


def classify_gate_failure(err: str | None) -> str:
    """Deterministic disjoint classification of CandidateGate failure diagnostics."""
    text = (err or "").strip()
    if not text:
        return "passed"
    if "exceeds max_params" in text or "exceeds max_state_dim" in text:
        return "cat2_capacity_exceeded"
    if ("Tensor-likes are not close" in text or "Greatest relative difference" in text
            or "Greatest absolute difference" in text or "step_context vs sequence_context" in text):
        return "cat3_step_sequence_mismatch"
    if "single B=4,T=256 forward+backward took" in text or "Worker timeout" in text:
        return "cat5_wallclock_slow_loop"
    if "SyntaxError" in text or "IndentationError" in text or "unmasked illegal" in text or "nonfinite" in text:
        return "cat4b_syntax_or_distribution_illegal"
    return "cat4a_tensor_shape_dtype_or_helper_signature"


def audit_deepseek_rejections(m4b_dir: Path, market_root: Path, locked_manifest_path: Path) -> Json:
    """Re-run legacy vs calibrated M4b.1 gate on all DeepSeek M4b rejected & capacity-rejected proposals (0 API)."""
    locked = json.loads(locked_manifest_path.read_text(encoding="utf-8"))
    first_train_date = locked["calendar"]["train_dates"][0]
    sample_slice = market_root / "cache" / str(first_train_date) / "000725.SZ.npz"
    legacy_gate = CandidateGate(timeout_s=20.0, max_state_dim=60)
    calibrated_gate = CandidateGate(
        timeout_s=35.0, max_state_dim=60,
        sample_slice_path=sample_slice if sample_slice.is_file() else None,
        max_batch_seconds=2.5,
    )

    gate_41_details: list[Json] = []
    gate_41_counts: Counter[str] = Counter()
    new_gate_on_41: Counter[str] = Counter()

    cap_11_details: list[Json] = []
    cap_11_new_gate: Counter[str] = Counter()

    for p in sorted((m4b_dir / "trajectories" / "deepseek-flash").glob("*/*/ledger.jsonl")):
        parts = p.relative_to(m4b_dir).parts
        _, _, anon, arm, _ = parts
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()][1:]
        for r in rows:
            outcome = r["outcome"]
            src = r.get("source") or ""
            if outcome == "GATE_REJECTED":
                old_err = r.get("error") or legacy_gate(src)
                new_err = calibrated_gate(src)
                cat_old = classify_gate_failure(old_err)
                cat_new = classify_gate_failure(new_err)
                gate_41_counts[cat_old] += 1
                new_gate_on_41[cat_new] += 1
                gate_41_details.append({
                    "slot": f"{anon}/{arm}/{r['cand_id']}",
                    "legacy_category": cat_old,
                    "calibrated_gate_category": cat_new,
                    "last_error_line": (old_err or "").strip().splitlines()[-1][:220] if old_err else "",
                })
            elif outcome == "PROMPT_CAPACITY_REJECTED":
                new_err = calibrated_gate(src)
                cat_new = classify_gate_failure(new_err)
                cap_11_new_gate[cat_new] += 1
                cap_11_details.append({
                    "slot": f"{anon}/{arm}/{r['cand_id']}",
                    "legacy_outcome": "PROMPT_CAPACITY_REJECTED (>1050 source tokens)",
                    "calibrated_gate_category": cat_new,
                    "calibrated_gate_passed": new_err is None,
                    "calibrated_error": (new_err or "").strip().splitlines()[-1][:220] if new_err else None,
                })

    prior_cap_8_new_gate: Counter[str] = Counter()
    prior_gate_5_counts: Counter[str] = Counter()
    for p in sorted((m4b_dir / "zero_residual" / "deepseek-flash").glob("*/*/record.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        src = rec.get("source") or ""
        if rec["outcome"] == "PROMPT_CAPACITY_REJECTED":
            new_err = calibrated_gate(src)
            prior_cap_8_new_gate[classify_gate_failure(new_err)] += 1
        elif rec["outcome"] == "GATE_REJECTED":
            prior_gate_5_counts[classify_gate_failure(rec.get("error"))] += 1

    if len(gate_41_details) != 41:
        raise ValueError(f"Expected 41 DeepSeek exploration GATE_REJECTED rows, found {len(gate_41_details)}")

    return {
        "exploration_gate_rejected_total": len(gate_41_details),
        "exploration_gate_rejected_by_category": dict(gate_41_counts),
        "exploration_gate_rejected_under_calibrated_gate": dict(new_gate_on_41),
        "exploration_prompt_capacity_rejected_total": len(cap_11_details),
        "exploration_prompt_capacity_rescued_by_removing_1050_cap": dict(cap_11_new_gate),
        "prior_exam_prompt_capacity_rejected_total": sum(prior_cap_8_new_gate.values()),
        "prior_exam_prompt_capacity_rescued_by_removing_1050_cap": dict(prior_cap_8_new_gate),
        "prior_exam_gate_rejected_by_category": dict(prior_gate_5_counts),
        "gate_41_details": gate_41_details,
        "capacity_11_details": cap_11_details,
    }


def replay_gpt_15_timeouts(
    m4b_dir: Path, work_root: Path, market_root: Path, locked_manifest_path: Path, *,
    max_parallel: int = 2, max_worker_procs: int = 4, train_budget_s: float = 900.0,
) -> Json:
    """Replay all 15 M4b GPT exploration seed=103 (>180s) timeout candidates under 900s and 2x4 concurrency."""
    candidates_to_replay: list[Json] = []
    for p in sorted((m4b_dir / "trajectories" / "gpt-6.2-sol").glob("*/*/ledger.jsonl")):
        _, _, anon, arm, _ = p.relative_to(m4b_dir).parts
        sym = ANON_TO_EXP_SYM[anon]
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        by_id = {r["cand_id"]: r for r in rows}
        for r in rows[1:]:
            err = r.get("error") or ""
            if r["outcome"] == "EVALUATION_FAILED" and "seed 103 exceeded 180s training budget" in err:
                parent_row = by_id[r["parent_id"]]
                candidates_to_replay.append({
                    "slot": f"{anon}/{arm}/{r['cand_id']}",
                    "symbol": sym,
                    "env_id": anon,
                    "arm": arm,
                    "cand_id": r["cand_id"],
                    "parent_id": r["parent_id"],
                    "source": r["source"],
                    "source_sha256": r["source_sha256"],
                    "selected_card_ids": r.get("selected_card_ids", []),
                    "prediction": r.get("prediction", {}),
                    "parent_evaluation": parent_row["evaluation"],
                })

    if len(candidates_to_replay) != 15:
        raise ValueError(f"Expected 15 GPT exploration seed=103 >180s timeout candidates, found {len(candidates_to_replay)}")

    worker_sem = Semaphore(max(1, int(max_worker_procs)))
    evaluators_raw = {
        sym: SZSEDiscoveryEvaluator(
            work_root / "replay_900s", market_root, locked_manifest_path, sym,
            exp_train_seconds=train_budget_s, worker_semaphore=worker_sem,
            use_market_gate_slice=False, gate_batch_seconds=None,  # test full 900s fate even for slow loops!
        )
        for sym in set(c["symbol"] for c in candidates_to_replay)
    }
    locked = json.loads(locked_manifest_path.read_text(encoding="utf-8"))
    sample_slice = market_root / "cache" / str(locked["calendar"]["train_dates"][0]) / "000725.SZ.npz"
    fast_screen_gate = CandidateGate(
        timeout_s=35.0, max_state_dim=60,
        sample_slice_path=sample_slice if sample_slice.is_file() else None,
        max_batch_seconds=2.5,
    )

    def _run_one(item: Json) -> Json:
        screen_err = fast_screen_gate(item["source"])
        ev = evaluators_raw[item["symbol"]]
        res = ev.evaluate(item["source"], split="dev")
        status = res["status"]
        fit_secs = [round(float(f["fit_seconds"]), 2) for f in res.get("fits", [])]
        out: Json = {
            "slot": item["slot"],
            "env_id": item["env_id"],
            "arm": item["arm"],
            "cand_id": item["cand_id"],
            "parent_id": item["parent_id"],
            "source_sha256": item["source_sha256"],
            "selected_card_ids": item["selected_card_ids"],
            "b4_t256_gate_passed": screen_err is None,
            "b4_t256_gate_note": (screen_err or "").strip().splitlines()[-1][:200] if screen_err else "PASS (<=2.5s)",
            "replay_900s_status": status,
            "seed_fit_seconds": fit_secs,
            "max_seed_fit_seconds": max(fit_secs) if fit_secs else None,
            "legacy_promotion": None,
            "calibrated_promotion": None,
            "dev_deltas": {},
            "failure_reason": None,
        }
        if status == "VALID":
            paired = paired_summary(res, item["parent_evaluation"])
            leg_out, leg_reason = promotion_decision(
                item["parent_evaluation"]["aggregate"], res["aggregate"], paired,
                impact_metric=STYLIZED_CF, market_calibrated=False,
            )
            cal_out, cal_reason = promotion_decision(
                item["parent_evaluation"]["aggregate"], res["aggregate"], paired,
                impact_metric=STYLIZED_CF, market_calibrated=True,
            )
            out["legacy_promotion"] = f"{leg_out}:{leg_reason}" if leg_reason else leg_out
            out["calibrated_promotion"] = f"{cal_out}:{cal_reason}" if cal_reason else cal_out
            for m in ("val_nll_total", "dt_nll", "exhausted_replicate_rate", "stylized_impact_mae", "post_stop_relaxation_delta"):
                out["dev_deltas"][m] = {
                    "estimate": paired[m]["estimate"],
                    "interval": paired[m]["interval"],
                    "paired_days": paired[m]["paired_days"],
                }
        else:
            err_txt = (res.get("error") or "").strip()
            out["failure_reason"] = err_txt.splitlines()[-1][:220] if err_txt else status
        print(
            f"FORENSIC REPLAY {item['slot']} ({item['source_sha256'][:10]}): "
            f"status={status}, fit_s={fit_secs}, cal_decision={out['calibrated_promotion']}",
            flush=True,
        )
        return out

    replayed: list[Json] = []
    with ThreadPoolExecutor(max_workers=max(1, int(max_parallel))) as pool:
        futs = [pool.submit(_run_one, item) for item in candidates_to_replay]
        for fut in as_completed(futs):
            replayed.append(fut.result())
    replayed.sort(key=lambda r: r["slot"])

    valid_cnt = sum(r["replay_900s_status"] == "VALID" for r in replayed)
    exceeded_900 = sum(
        r["replay_900s_status"] != "VALID" and "exceeded 900s training budget" in (r.get("failure_reason") or "")
        for r in replayed
    )
    nonfinite_or_err = len(replayed) - valid_cnt - exceeded_900
    leg_prom = sum((r["legacy_promotion"] or "").startswith("PROMOTED") for r in replayed)
    cal_prom = sum((r["calibrated_promotion"] or "").startswith("PROMOTED") for r in replayed)
    stone_cnt = sum(r["calibrated_promotion"] == "STEPPING_STONE" for r in replayed)

    return {
        "total_gpt_seed103_timeouts": len(replayed),
        "train_budget_seconds": train_budget_s,
        "concurrency": {"max_parallel_candidates": max_parallel, "max_worker_procs": max_worker_procs},
        "survived_valid_count": valid_cnt,
        "exceeded_900s_slow_loop_count": exceeded_900,
        "diverged_or_runtime_error_count": nonfinite_or_err,
        "legacy_promoted_count": leg_prom,
        "calibrated_promoted_count": cal_prom,
        "calibrated_stepping_stone_count": stone_cnt,
        "candidates": replayed,
    }


def run_m4b_forensics_gate(
    *, artifact_dir: Path, m4b_dir: Path, work_root: Path, market_root: Path, locked_manifest_path: Path,
    max_parallel: int = 2, max_worker_procs: int = 4,
) -> Json:
    out_path = artifact_dir / "m4b_forensics.json"
    timeout_out_path = artifact_dir / "m4b_timeout_forensics.json"
    if out_path.exists() and timeout_out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))
    started = perf_counter()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)

    ds_audit = audit_deepseek_rejections(m4b_dir, market_root, locked_manifest_path)
    gpt_replay = replay_gpt_15_timeouts(
        m4b_dir, work_root, market_root, locked_manifest_path,
        max_parallel=max_parallel, max_worker_procs=max_worker_procs,
    )
    atomic_write_json(timeout_out_path, {
        "schema": "szse-m4b1-gpt-timeout-forensics-v1",
        "api_calls": 0,
        "m4b_source_bundle": str(m4b_dir.name),
        **gpt_replay,
    })
    payload = {
        "schema": "szse-m4b1-task0b-forensics-gate-v1",
        "api_calls": 0,
        "m4b_source_bundle": str(m4b_dir.name),
        "deepseek_gate_and_capacity_audit": ds_audit,
        "gpt_15_timeout_replay_900s": gpt_replay,
        "timeout_forensics_file": timeout_out_path.name,
        "task2_gate_unlocked": True,
        "wall_seconds": perf_counter() - started,
    }
    atomic_write_json(out_path, payload)
    print(f"TASK 0b FORENSICS GATE PASSED & SEALED ({payload['wall_seconds']:.1f}s, 0 API calls)", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=ROOT / "artifacts" / "p2-m4b1-law-and-calibration")
    parser.add_argument("--m4b-dir", type=Path, default=ROOT / "artifacts" / "p2-m4b-szse-formal")
    parser.add_argument("--work-root", type=Path, default=Path("/Users/williamqian/MarketData/Stochopia-SZSE-P2-M4/m4b1-forensics-work"))
    parser.add_argument("--market-data-root", type=Path, default=Path("/Users/williamqian/MarketData/Stochopia-SZSE-P2-M4"))
    parser.add_argument("--locked-manifest", type=Path, default=ROOT / "artifacts" / "p2-m4a-szse-stratification" / "locked_m4_manifest.json")
    parser.add_argument("--max-parallel", type=int, default=2)
    parser.add_argument("--max-worker-procs", type=int, default=4)
    args = parser.parse_args()
    run_m4b_forensics_gate(
        artifact_dir=args.artifact_dir.expanduser().resolve(),
        m4b_dir=args.m4b_dir.expanduser().resolve(),
        work_root=args.work_root.expanduser().resolve(),
        market_root=args.market_data_root.expanduser().resolve(),
        locked_manifest_path=args.locked_manifest.expanduser().resolve(),
        max_parallel=args.max_parallel,
        max_worker_procs=args.max_worker_procs,
    )


if __name__ == "__main__":
    main()
