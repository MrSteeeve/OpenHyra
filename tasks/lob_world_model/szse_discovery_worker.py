"""Isolated child process for P2-M4b SZSE 16-day fitting and K=4 continuous-impact discovery scoring."""
from __future__ import annotations

import argparse
import json
from math import isfinite
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

Json = dict[str, Any]
ROLLOUT_SEED = 12_300
NUM_REPLICATES = 4
BATCH_WINDOWS = 8
LAGS = 32


def _mean_finite(values: list[float | None]) -> float | None:
    finite = [float(x) for x in values if x is not None and isfinite(x)]
    if not finite:
        return None
    import numpy as np
    return float(np.mean(finite))


def _mean_complete(values: list[float | None]) -> float | None:
    if not values or any(x is None or not isfinite(x) for x in values):
        return None
    import numpy as np
    return float(np.mean(values))


def _mean_marks(values: Any) -> Any:
    import numpy as np
    finite = np.isfinite(values)
    counts = finite.sum(axis=0)
    return np.divide(
        np.where(finite, values, 0.0).sum(axis=0),
        counts,
        out=np.full(values.shape[1:], np.nan),
        where=counts > 0,
    )


def _acf(actions: Any) -> Any:
    import numpy as np
    sides = actions[(actions == 2) | (actions == 3)]
    signs = 1 - 2 * (sides % 2)
    result = np.full(LAGS, np.nan)
    if len(signs) < 2:
        return result
    centered = signs.astype(float) - signs.mean()
    denom = float(np.dot(centered, centered))
    if denom <= 0:
        return result
    for lag in range(1, min(LAGS + 1, len(centered))):
        result[lag - 1] = float(np.dot(centered[:-lag], centered[lag:]) / denom)
    return result


def _clock(times: Any) -> tuple[float | None, float | None]:
    import numpy as np
    gaps = np.diff(times)
    if not len(gaps):
        return None, None
    mean = float(gaps.mean())
    return float((gaps == 0).mean()), float(gaps.var() / (mean + 1e-9) ** 2)


def _relative_clock_error(gen_cv2: float | None, hist_cv2: float | None) -> float | None:
    if gen_cv2 is None or hist_cv2 is None or not isfinite(gen_cv2) or not isfinite(hist_cv2):
        return None
    return abs(gen_cv2 - hist_cv2) / max(hist_cv2, 1.0)


def evaluate_szse_discovery_model(
    model: Any, eval_days: list[Any], cfg: Json,
    *, num_replicates: int = NUM_REPLICATES, batch_windows: int = BATCH_WINDOWS,
    rollout_seed: int = ROLLOUT_SEED,
) -> list[Json]:
    import numpy as np
    from stochopia.harness.lob_rollout import RolloutArm, RolloutWindow, rollout_paired_windows
    from stochopia.market.rollout_eval import exhausted_replicate_rate
    from stochopia.market.windows import CHILDREN, CONTEXT, select_windows
    from stochopia.measure.continuous_impact import continuous_impact_readouts
    from stochopia.neural.lob_interface import make_batch
    from stochopia.neural.lob_training import compute_memory_horizon_profile, evaluate_world_model_nll

    spacing = int(cfg["spacing_ms"])
    child_shares = int(cfg["child_shares"])
    scale_ticks = float(cfg["sigma_ticks"])
    daily_shares = float(cfg["daily_shares"])
    participation = float(child_shares * CHILDREN / daily_shares)
    child_times = np.arange(1, CHILDREN + 1, dtype=np.int64) * spacing
    grid = np.arange(2 * CHILDREN * 4 + 1, dtype=np.int64) * spacing // 4
    horizon = int(grid[-1])
    schedule = np.isin(grid, child_times)

    windows = select_windows(eval_days, horizon)
    if len(windows) != 2 * len(eval_days):
        raise ValueError("each SZSE evaluation day requires exactly two registered session windows")

    # 1. Per-day NLL & memory horizon profile on the two registered [start-CONTEXT : end] windows
    supervised = slice(CONTEXT, None)
    daily: list[Json] = []
    for day_idx, enc_day in enumerate(eval_days):
        day_wins = windows[2 * day_idx:2 * day_idx + 2]
        batches = []
        for w in day_wins:
            lo, hi = w.start - CONTEXT, w.end
            targets = w.data.tokens[None, lo:hi]
            batches.append(make_batch(w.data.ticks[None, lo:hi], w.data.shares[None, lo:hi], targets))
        nll = evaluate_world_model_nll(model, batches, supervised=supervised)
        mem = compute_memory_horizon_profile(model, batches, intervals=(1, 4, 16, 64), supervised=supervised)
        row: Json = {
            "trading_date": int(enc_day.day.trading_date),
            "val_nll_total": float(nll["total"]),
            "dt_nll": float(nll["dt"]),
            "event_nll": float(nll["action"]),
            "level_nll": float(nll["rel_ticks"]),
            "size_nll": float(nll["volume"]),
        }
        for length, val in mem.items():
            row[f"memory_gap_{length}"] = float(val)
        daily.append(row)

    # 2. Batched K=4 paired counterfactual-arm rollouts across windows
    requests = [RolloutWindow(w.data.day, w.start, w.session, w.max_events) for w in windows]
    by_day: list[list[Json]] = [[] for _ in daily]
    for first in range(0, len(requests), batch_windows):
        chunk = requests[first:first + batch_windows]
        rollouts = rollout_paired_windows(
            model, chunk, child_times_ms=child_times, child_shares=child_shares,
            grid_ms=grid, seed=rollout_seed, context_len=CONTEXT, num_replicates=num_replicates,
        )
        for idx, (req, replicas) in enumerate(zip(chunk, rollouts, strict=True), start=first):
            day_obj = req.day
            start = req.start_index
            sess_end = next(end for lo, end in day_obj.session_bounds if lo <= start < end)
            hist_times_full = day_obj.time_ms[start:sess_end] - day_obj.time_ms[start]
            hist_cutoff = int(np.searchsorted(hist_times_full, horizon, side="right"))
            hist_times = hist_times_full[:hist_cutoff]
            hist_actions = day_obj.action_type[start:start + hist_cutoff]
            hist_acf = _acf(hist_actions)
            hist_zw, hist_cv2 = _clock(hist_times)

            gen_acf = []
            gen_clock = []
            visible_curves = []
            diff_curves = []
            child_marks = []
            drifts = []
            for rep in replicas:
                free = rep[RolloutArm.NO_INJECTION]
                buy_v = rep[RolloutArm.BUY_VISIBLE]
                sell_v = rep[RolloutArm.SELL_VISIBLE]
                buy_b = rep[RolloutArm.BUY_BLIND]
                sell_b = rep[RolloutArm.SELL_BLIND]

                gen_acf.append(_acf(free.events[:, 1]))
                gen_clock.append(_clock(free.events[:, 0]))

                act_resp = 0.5 * ((buy_v.mid_ticks - free.mid_ticks) - (sell_v.mid_ticks - free.mid_ticks))
                bld_resp = 0.5 * ((buy_b.mid_ticks - free.mid_ticks) - (sell_b.mid_ticks - free.mid_ticks))
                visible_curves.append(act_resp)
                diff_curves.append(act_resp - bld_resp)
                child_marks.append(
                    0.5 * ((buy_v.after_child_mid_ticks - buy_v.mid_ticks[0])
                           - (sell_v.after_child_mid_ticks - sell_v.mid_ticks[0]))
                )
                drifts.append(abs(float(free.mid_ticks[-1] - free.mid_ticks[0])))

            vis_stack = np.stack(visible_curves)
            curve = _mean_marks(vis_stack)
            joint = _mean_marks(np.stack(diff_curves))
            child_mean = np.mean(child_marks, axis=0)
            readouts = continuous_impact_readouts(
                visible_curve_ticks=curve, blind_curve_ticks=None, grid_ms=grid,
                schedule=schedule, scale_ticks=scale_ticks, participation=participation,
                c2_pass=False, execution_peak_ticks=float(child_mean[-1]),
                visible_minus_blind_curve_ticks=joint,
            )

            acf_prof = _mean_marks(np.stack(gen_acf))
            common_lags = np.isfinite(acf_prof) & np.isfinite(hist_acf)
            acf_err = float(np.abs(acf_prof[common_lags] - hist_acf[common_lags]).mean()) if common_lags.any() else None
            gen_zw = _mean_finite([r[0] for r in gen_clock])
            gen_cv2 = _mean_finite([r[1] for r in gen_clock])

            win_metrics: Json = {
                "counterfactual_impact_mae": None,
                "stylized_impact_mae": readouts["stylized_impact_mae"],
                "post_stop_relaxation_delta": readouts["post_stop_relaxation_delta"],
                "visible_minus_blind_auc": readouts["visible_minus_blind_auc"],
                "free_abs_drift_ticks": _mean_finite(drifts),
                "c2_child_ticks": child_mean.tolist() if np.isfinite(child_mean).all() else None,
                "sign_acf_abs_error": acf_err,
                "acf_support_lags": int(common_lags.sum()),
                "zero_wait_rate_error": None if gen_zw is None or hist_zw is None else abs(gen_zw - hist_zw),
                "interarrival_cv2_error": None if gen_cv2 is None or hist_cv2 is None else abs(gen_cv2 - hist_cv2),
                "interarrival_cv2_rel_error": _relative_clock_error(gen_cv2, hist_cv2),
                "zero_wait_rate_generated": gen_zw,
                "zero_wait_rate_historical": hist_zw,
                "interarrival_cv2_generated": gen_cv2,
                "interarrival_cv2_historical": hist_cv2,
                "exhausted_replicate_rate": exhausted_replicate_rate(replicas),
                "available_quote_fraction": float(np.isfinite(vis_stack).mean()),
            }
            by_day[idx // 2].append(win_metrics)

    strict_keys = ("counterfactual_impact_mae", "stylized_impact_mae", "post_stop_relaxation_delta", "visible_minus_blind_auc")
    for row, win_pair in zip(daily, by_day, strict=True):
        if len(win_pair) != 2:
            raise ValueError("expected two session windows per SZSE day")
        for key in win_pair[0]:
            vals = [w[key] for w in win_pair]
            if key == "c2_child_ticks":
                row[key] = None if any(x is None for x in vals) else np.mean(vals, axis=0).tolist()
            elif key in strict_keys:
                row[key] = _mean_complete(vals)
            else:
                row[key] = _mean_finite(vals)
    return daily


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit_seed", "measure"))
    parser.add_argument("source", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-replicates", type=int, default=NUM_REPLICATES)
    parser.add_argument("--batch-windows", type=int, default=BATCH_WINDOWS)
    parser.add_argument("--max-train-seconds", type=float, default=900.0)
    args = parser.parse_args()

    import torch
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    from stochopia.common import atomic_write_json
    from stochopia.harness.lob_rollout_batch import NonfiniteRolloutProbability
    from stochopia.market.windows import load_market_days
    from stochopia.neural.lob_interface import verify_world_model_contract
    from stochopia.neural.lob_training import DEFAULT_FIT_PROTOCOL, DEFAULT_TRAIN_SEEDS, NonfiniteModelLoss, fit_lob_world_model
    from tasks.lob_world_model.gate_worker import load_candidate
    from tasks.lob_world_model.market_worker import MODEL_FAILURE_EXIT, NONFINITE_LOSS_EXIT
    from tasks.lob_world_model.synthetic_stats import pool_training_seeds, summarize_levels

    args.output.mkdir(parents=True, exist_ok=True)
    plan = json.loads((args.inputs / "plan.json").read_text(encoding="utf-8"))
    symbol = plan["symbol"]
    started = perf_counter()
    try:
        factory = load_candidate(args.source)
        if args.mode == "fit_seed":
            from dataclasses import replace
            if args.seed not in DEFAULT_TRAIN_SEEDS:
                raise ValueError(f"unexpected fit seed {args.seed}")
            days = load_market_days(args.inputs, symbol, plan["train_dates"])
            protocol = replace(DEFAULT_FIT_PROTOCOL, max_train_seconds=float(args.max_train_seconds))
            fitted = fit_lob_world_model(factory, days, int(args.seed), protocol=protocol)
            params, state = verify_world_model_contract(fitted.model, max_params=28_000, max_state_dim=60)
            torch.save(fitted.model.cpu().state_dict(), args.output / f"{args.seed}.pt")
            atomic_write_json(args.output / "fit_seed.json", {
                "seed": int(args.seed), "params": params, "state": state,
                "fit_seconds": fitted.seconds, "last_nll": fitted.last_nll,
            })
            return

        eval_days = load_market_days(args.inputs, symbol, plan["eval_dates"])
        cfg = plan["calibration"]
        if args.seed is not None:
            if args.seed not in DEFAULT_TRAIN_SEEDS:
                raise ValueError(f"unexpected measure seed {args.seed}")
            torch.manual_seed(int(args.seed))
            model = factory().eval()
            weights = torch.load(args.inputs / "weights" / f"{args.seed}.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(weights)
            params, state = verify_world_model_contract(model, max_params=28_000, max_state_dim=60)
            seed_panel = evaluate_szse_discovery_model(
                model, eval_days, cfg,
                num_replicates=args.num_replicates, batch_windows=args.batch_windows,
                rollout_seed=int(plan.get("rollout_seed", ROLLOUT_SEED)),
            )
            atomic_write_json(args.output / f"seed_{args.seed}.json", {
                "seed": int(args.seed), "params": params, "state": state,
                "daily": seed_panel, "evaluation_seconds": perf_counter() - started,
            })
            return

        per_seed = []
        sizes = set()
        for seed in DEFAULT_TRAIN_SEEDS:
            torch.manual_seed(seed)
            model = factory().eval()
            weights = torch.load(args.inputs / "weights" / f"{seed}.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(weights)
            sizes.add(verify_world_model_contract(model, max_params=28_000, max_state_dim=60))
            per_seed.append(evaluate_szse_discovery_model(
                model, eval_days, cfg,
                num_replicates=args.num_replicates, batch_windows=args.batch_windows,
                rollout_seed=int(plan.get("rollout_seed", ROLLOUT_SEED)),
            ))
        if len(sizes) != 1:
            raise ValueError("evaluated candidate capacities differ across registered seeds")
        params, state = next(iter(sizes))
        daily = pool_training_seeds(per_seed)
        aggregate, support = summarize_levels(daily)
        atomic_write_json(args.output / "result.json", {
            "params": params, "state": state, "daily": daily, "aggregate": aggregate, "support": support,
            "seed_daily": dict(zip(map(str, DEFAULT_TRAIN_SEEDS), per_seed, strict=True)),
            "evaluation_seconds": perf_counter() - started,
        })
    except (NonfiniteModelLoss, NonfiniteRolloutProbability) as exc:
        print(f"candidate has nonfinite loss/probabilities: {exc}", file=sys.stderr)
        raise SystemExit(NONFINITE_LOSS_EXIT) from exc
    except (ImportError, AttributeError, AssertionError, IndexError, KeyError, SyntaxError, TypeError, ValueError,
            RuntimeError, TimeoutError) as exc:
        print(f"candidate tensor/training/evaluation failure: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(MODEL_FAILURE_EXIT) from exc


if __name__ == "__main__":
    main()
