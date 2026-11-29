"""Task 1 (0 API): 4-level thinness dose-response surface dY = F(z_thin, X) & 2x2 direct-parent operator ablation."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import pickle
import shutil
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from experiments.synthetic_tau_z.design import CONTEXT, EVENTS_PER_SESSION, SEEDS, TRUTH_K, summarize_days
from experiments.synthetic_tau_z.discovery_metrics import MeasurementPanel, reference_calibration
from stochopia.common import atomic_write_json
from stochopia.measure.data_properties import measure_data_properties
from stochopia.sim.queue_reactive_data import counterfactual_truth, generate_dataset
from stochopia.sim.queue_reactive_world import thinness_dose_worlds
from tasks.lob_world_model.discovery_loop import SEED_SOURCE, source_hash
from tasks.lob_world_model.gate import CandidateGate, _runtime_pythonpath
from tasks.lob_world_model.synthetic_data import Z_KEYS
from tasks.lob_world_model.synthetic_stats import paired_summary
from worker_subprocess import run_worker_subprocess

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[1]
_SYNTH_WORKER = ROOT / "tasks" / "lob_world_model" / "synthetic_worker.py"

# Brand-new independent simulation seeds (strictly disjoint from M3/M3.1/M3.2 DATA_SEED & TRUTH_SEED)
DOSE_DATA_SEED = 2026_041
DOSE_TRUTH_SEED = 2026_042
DOSE_TRAIN_DAYS = 16
DOSE_TEST_DAYS = 16
SURFACE_METRICS = (
    "exhausted_replicate_rate", "val_nll_total", "dt_nll", "event_nll", "level_nll", "size_nll",
    "counterfactual_impact_mae", "post_stop_relaxation_delta", "memory_gap_64", "free_abs_drift_ticks",
)

# Exact M10 = B0 + Op_A (cc41b2b62892 verbatim from M3.2, parent=B0): post-GRU queue-scarcity offset readout
M10_OP_A_SOURCE = '''import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRU(32, 60, batch_first=True)
        self.thin_bias = nn.Parameter(torch.zeros(2, 10))
        self.queue_readout = nn.Linear(40, 60, bias=False)

    def _readout(self, obs, h):
        q = obs.book_shares.to(h.dtype).clamp_min(0).log1p()
        thin = (self.thin_bias - q).sigmoid()

        ticks = obs.book_ticks.to(torch.int64)
        offset = (ticks - ticks[..., :1]).to(h.dtype)
        local = torch.cat(
            (thin.flatten(-2), (thin * (offset / 10).tanh()).flatten(-2)),
            dim=-1,
        )
        return h + self.queue_readout(local).tanh()

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        h, _ = self.gru(x)
        return self._readout(obs, h)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        prior = x.new_zeros((x.size(0), 60)) if state is None else state
        _, h = self.gru(x.unsqueeze(1), prior.unsqueeze(0))
        return self._readout(obs, h[0]), h[0]
'''

# Exact M01 = B0 + Op_B (ee83f3ff22cb verbatim from M3.2, parent=B0): price-matched coordinate state routing
M01_OP_B_SOURCE = '''import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRUCell(32, 40)
        self.fill = nn.Parameter(torch.zeros(2, 10))
        self.readout = nn.Linear(72, 60)

    def _update(self, x, ticks, shares, state):
        live = shares > 0
        ticks = ticks.to(torch.int64)
        missing = torch.iinfo(torch.int64).min
        prices = torch.where(live, ticks, missing)
        fill = self.fill.tanh().unsqueeze(0)
        if state is None:
            local = fill.expand(x.size(0), -1, -1)
            global_prior = x.new_zeros(x.size(0), 20)
        else:
            hidden, old_prices = state
            match = (
                (prices.unsqueeze(-1) == old_prices.unsqueeze(-2))
                & live.unsqueeze(-1)
                & (old_prices != missing).unsqueeze(-2)
            )
            weight = match.to(x.dtype)
            count = weight.sum(-1)
            old_local = hidden[:, :20].reshape(-1, 2, 10)
            routed = (weight * old_local.unsqueeze(-2)).sum(-1)
            local = torch.where(count > 0, routed / count.clamp_min(1), fill)
            global_prior = hidden[:, 20:]
        prior = torch.cat((local.flatten(1), global_prior), dim=-1)
        hidden = self.gru(x, prior)
        context = self.readout(torch.cat((hidden, x), dim=-1)).tanh()
        return context, (hidden, prices)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        return self._update(x, obs.book_ticks, obs.book_shares, state)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        state = None
        contexts = []
        for t in range(x.size(1)):
            context, state = self._update(
                x[:, t], obs.book_ticks[:, t], obs.book_shares[:, t], state
            )
            contexts.append(context)
        if not contexts:
            return x.new_empty(x.size(0), 0, 60)
        return torch.stack(contexts, dim=1)
'''

# Orthogonal composition M11 = B0 + Op_A + Op_B (23,024 params <= 28,000, 60 state scalars)
M11_OP_AB_SOURCE = '''import torch
from torch import nn
from stochopia.neural.probe_features import ProbeBase, input_projection


class CandidateLOBWorldModel(ProbeBase):
    def __init__(self):
        super().__init__()
        self.encoder = input_projection(32)
        self.gru = nn.GRUCell(32, 40)
        self.fill = nn.Parameter(torch.zeros(2, 10))
        self.readout = nn.Linear(72, 60)
        self.thin_bias = nn.Parameter(torch.zeros(2, 10))
        self.queue_readout = nn.Linear(40, 60, bias=False)

    def _queue_residual(self, ticks, shares, context):
        q = shares.to(context.dtype).clamp_min(0).log1p()
        thin = (self.thin_bias - q).sigmoid()
        ticks_i64 = ticks.to(torch.int64)
        offset = (ticks_i64 - ticks_i64[..., :1]).to(context.dtype)
        local = torch.cat(
            (thin.flatten(-2), (thin * (offset / 10).tanh()).flatten(-2)),
            dim=-1,
        )
        return context + self.queue_readout(local).tanh()

    def _update(self, x, ticks, shares, state):
        live = shares > 0
        ticks_i64 = ticks.to(torch.int64)
        missing = torch.iinfo(torch.int64).min
        prices = torch.where(live, ticks_i64, missing)
        fill = self.fill.tanh().unsqueeze(0)
        if state is None:
            local = fill.expand(x.size(0), -1, -1)
            global_prior = x.new_zeros(x.size(0), 20)
        else:
            hidden, old_prices = state
            match = (
                (prices.unsqueeze(-1) == old_prices.unsqueeze(-2))
                & live.unsqueeze(-1)
                & (old_prices != missing).unsqueeze(-2)
            )
            weight = match.to(x.dtype)
            count = weight.sum(-1)
            old_local = hidden[:, :20].reshape(-1, 2, 10)
            routed = (weight * old_local.unsqueeze(-2)).sum(-1)
            local = torch.where(count > 0, routed / count.clamp_min(1), fill)
            global_prior = hidden[:, 20:]
        prior = torch.cat((local.flatten(1), global_prior), dim=-1)
        hidden = self.gru(x, prior)
        base_ctx = self.readout(torch.cat((hidden, x), dim=-1)).tanh()
        return self._queue_residual(ticks, shares, base_ctx), (hidden, prices)

    def step_context(self, obs, state):
        x = self.encoder(self.raw_features(obs)).tanh()
        return self._update(x, obs.book_ticks, obs.book_shares, state)

    def sequence_context(self, obs):
        x = self.encoder(self.raw_features(obs)).tanh()
        state = None
        contexts = []
        for t in range(x.size(1)):
            context, state = self._update(
                x[:, t], obs.book_ticks[:, t], obs.book_shares[:, t], state
            )
            contexts.append(context)
        if not contexts:
            return x.new_empty(x.size(0), 0, 60)
        return torch.stack(contexts, dim=1)
'''


def _write_pickle(path: Path, value: object) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        pickle.dump(value, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def _load_m32_aux_sources(m32_dir: Path) -> dict[str, Json]:
    """Load the remaining 2 M3.2 confirmed thinness candidates (b18226395513 & 3187201943a7) and their parent diffs."""
    out: dict[str, Json] = {}
    for label, path_rel, cid in (
        ("Aux_C10_KeyedDelta_b182", "trajectories/rep_0/env_alpha/shuffled_z_d/ledger.jsonl", "c05"),
        ("Aux_C10_Householder_3187", "trajectories/rep_1/env_alpha/d_only/ledger.jsonl", "c06"),
    ):
        rows = [json.loads(line) for line in (m32_dir / path_rel).read_text(encoding="utf-8").splitlines() if line.strip()]
        by_id = {r["cand_id"]: r for r in rows}
        row = by_id[cid]
        par = by_id[row["parent_id"]]
        out[label] = {
            "source": row["source"],
            "source_sha256": row["source_sha256"],
            "parent_id": row["parent_id"],
            "parent_sha256": par["source_sha256"],
            "structural_diff_vs_parent": row["structural_diff"],
            "selected_card_ids": row["selected_card_ids"],
        }
    return out


def _prepare_level_data(level_dir: Path, level_name: str, spec: Any) -> Json:
    meta_path = level_dir / "level_meta.json"
    if meta_path.exists() and (level_dir / "train.pkl").is_file() and (level_dir / "test_panel.pkl").is_file():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    level_dir.mkdir(parents=True, exist_ok=True)
    ds = generate_dataset(
        spec, seed=DOSE_DATA_SEED, train_days=DOSE_TRAIN_DAYS, eval_days=DOSE_TEST_DAYS,
        events_per_session=EVENTS_PER_SESSION, context_len=CONTEXT,
    )
    measured = measure_data_properties(ds.train)
    flat = {k: v for dim in measured.values() for k, v in dim.items()}
    z = {k: flat[k] for k in Z_KEYS}
    scale, participation = reference_calibration(ds.train)
    truth = counterfactual_truth(ds, num_replicates=TRUTH_K, seed=DOSE_TRUTH_SEED)
    panel = MeasurementPanel(ds.evaluation, ds.windows, truth, scale, participation)
    _write_pickle(level_dir / "train.pkl", ds.train)
    _write_pickle(level_dir / "test_panel.pkl", panel)
    meta = {
        "level_id": level_name,
        "spec": {
            "q_scale": spec.q_scale, "cancel_probability": spec.cancel_probability,
            "slow_persistence": spec.slow_persistence, "fast_persistence": spec.fast_persistence,
            "alpha_hawk": spec.alpha_hawk, "urgent_depth_threshold": spec.urgent_depth_threshold,
        },
        "data_seed": DOSE_DATA_SEED,
        "truth_seed": DOSE_TRUTH_SEED,
        "train_days": DOSE_TRAIN_DAYS,
        "test_days": DOSE_TEST_DAYS,
        "z_train": z,
        "reference": {"scale_ticks": scale, "participation": participation},
        "train_sha256": sha256((level_dir / "train.pkl").read_bytes()).hexdigest(),
        "test_panel_sha256": sha256((level_dir / "test_panel.pkl").read_bytes()).hexdigest(),
    }
    atomic_write_json(meta_path, meta)
    return meta


def _eval_synthetic_model(level_dir: Path, level_name: str, model_id: str, source: str, timeout_s: float = 480.0) -> Json:
    sha = source_hash(source)
    cache_dir = level_dir / "models" / sha
    res_path = cache_dir / "test_16d.json"
    if res_path.exists():
        return json.loads(res_path.read_text(encoding="utf-8"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    gate_err = CandidateGate(max_state_dim=60)(source)
    if gate_err is not None:
        raise RuntimeError(f"Dose-response model {model_id} failed CandidateGate: {gate_err}")

    with TemporaryDirectory(prefix=f"dose-{level_name}-{model_id}-") as tmp:
        work = Path(tmp)
        cand = work / "candidate.py"
        cand.write_text(source, encoding="utf-8")
        fit_in = work / "fit_in"
        fit_in.mkdir()
        shutil.copyfile(level_dir / "train.pkl", fit_in / "train.pkl")
        fit_out = work / "fit_out"
        r_fit = run_worker_subprocess(
            [sys.executable, "-s", "-B", str(_SYNTH_WORKER), "fit", str(cand), str(fit_in), str(fit_out)],
            work_dir=work, timeout_s=timeout_s, extra_env={"PYTHONPATH": _runtime_pythonpath()},
        )
        if r_fit["returncode"] != 0 or r_fit["timed_out"]:
            raise RuntimeError(f"Dose-response fit failed on {level_name}/{model_id}: {r_fit['stderr'][-800:]}")
        fit_meta = json.loads((fit_out / "fit.json").read_text(encoding="utf-8"))
        for s in SEEDS:
            shutil.copyfile(fit_out / f"{s}.pt", cache_dir / f"{s}.pt")

        m_in = work / "meas_in"
        m_in.mkdir()
        shutil.copyfile(level_dir / "test_panel.pkl", m_in / "panel.pkl")
        for s in SEEDS:
            shutil.copyfile(cache_dir / f"{s}.pt", m_in / f"{s}.pt")
        m_out = work / "meas_out"
        r_meas = run_worker_subprocess(
            [sys.executable, "-s", "-B", str(_SYNTH_WORKER), "measure", str(cand), str(m_in), str(m_out)],
            work_dir=work, timeout_s=timeout_s, extra_env={"PYTHONPATH": _runtime_pythonpath()},
        )
        if r_meas["returncode"] != 0 or r_meas["timed_out"]:
            raise RuntimeError(f"Dose-response measure failed on {level_name}/{model_id}: {r_meas['stderr'][-800:]}")
        measured = json.loads((m_out / "result.json").read_text(encoding="utf-8"))

    payload = {
        "env_id": level_name,
        "split": "dose_test_16d",
        "model_id": model_id,
        "source_sha256": sha,
        "status": "VALID",
        "params": measured["params"],
        "state": measured["state"],
        "fits": fit_meta["fits"],
        "daily": measured["daily"],
        "aggregate": measured["aggregate"],
        "support": measured["support"],
    }
    atomic_write_json(res_path, payload)
    print(
        f"DOSE EVAL {level_name} / {model_id} READY "
        f"(params={payload['params']}, exh={payload['aggregate']['exhausted_replicate_rate']:.4f}, "
        f"NLL={payload['aggregate']['val_nll_total']:.4f})",
        flush=True,
    )
    return payload


def _interaction_ab(m00: Json, m10: Json, m01: Json, m11: Json) -> Json:
    """Compute day-paired 2x2 interaction I_AB(z) = L(M11) - L(M10) - L(M01) + L(M00) over 16 independent days."""
    out: Json = {}
    for metric in SURFACE_METRICS:
        vals: list[float | None] = []
        for r00, r10, r01, r11 in zip(m00["daily"], m10["daily"], m01["daily"], m11["daily"], strict=True):
            v = (r00.get(metric), r10.get(metric), r01.get(metric), r11.get(metric))
            if any(x is None for x in v):
                vals.append(None)
            else:
                vals.append(float(v[3]) - float(v[1]) - float(v[2]) + float(v[0]))
        stats = summarize_days(vals)
        ci = stats["interval"]
        tau11 = paired_summary(m11, m00)[metric]["estimate"]
        if ci is None:
            regime = "INCONCLUSIVE"
        elif ci[1] < 0.0:
            regime = "SUPER_ADDITIVE_SYNERGY"
        elif ci[0] > 0.0 and tau11 is not None and tau11 < 0.0:
            regime = "SUB_ADDITIVE_SUBSTITUTION"
        elif ci[0] > 0.0:
            regime = "ANTAGONISTIC"
        else:
            regime = "ADDITIVE"
        out[metric] = {**stats, "interaction_regime": regime}
    return out


def run_thinness_dose_study(*, artifact_dir: Path, work_root: Path, m32_dir: Path, max_workers: int = 4) -> Json:
    out_path = artifact_dir / "thinness_dose_response.json"
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))
    started = perf_counter()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)

    # Verify exact SHA256 match with M3.2 sealed winners cc41b2b62892 & ee83f3ff22cb
    assert source_hash(M10_OP_A_SOURCE).startswith("cc41b2b62892"), "M10 source must match M3.2 cc41b2b62892 verbatim"
    assert source_hash(M01_OP_B_SOURCE).startswith("ee83f3ff22cb"), "M01 source must match M3.2 ee83f3ff22cb verbatim"

    aux = _load_m32_aux_sources(m32_dir)
    models: dict[str, str] = {
        "M00_B0": SEED_SOURCE,
        "M10_OpA_cc41": M10_OP_A_SOURCE,
        "M01_OpB_ee83": M01_OP_B_SOURCE,
        "M11_OpAB": M11_OP_AB_SOURCE,
        **{k: v["source"] for k, v in aux.items()},
    }

    src_dir = artifact_dir / "dose_response_models"
    src_dir.mkdir(parents=True, exist_ok=True)
    for m_id, src in models.items():
        (src_dir / f"{m_id}.py").write_text(src, encoding="utf-8")

    ladder = thinness_dose_worlds()
    level_metas: dict[str, Json] = {}
    for lvl_name, spec in ladder.items():
        level_metas[lvl_name] = _prepare_level_data(work_root / lvl_name, lvl_name, spec)

    eval_grid: dict[str, dict[str, Json]] = {lvl: {} for lvl in ladder}
    jobs = [(lvl, m_id, src) for lvl in ladder for m_id, src in models.items()]
    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        futs = {
            pool.submit(_eval_synthetic_model, work_root / lvl, lvl, m_id, src): (lvl, m_id)
            for lvl, m_id, src in jobs
        }
        for fut in as_completed(futs):
            lvl, m_id = futs[fut]
            eval_grid[lvl][m_id] = fut.result()

    levels_summary: dict[str, Json] = {}
    for lvl in ladder:
        m00 = eval_grid[lvl]["M00_B0"]
        taus: dict[str, Json] = {}
        for m_id in models:
            if m_id == "M00_B0":
                continue
            ps = paired_summary(eval_grid[lvl][m_id], m00)
            taus[m_id] = {k: {fk: fv for fk, fv in ps[k].items() if fk != "daily"} for k in SURFACE_METRICS}
        inter = _interaction_ab(
            m00, eval_grid[lvl]["M10_OpA_cc41"], eval_grid[lvl]["M01_OpB_ee83"], eval_grid[lvl]["M11_OpAB"],
        )
        levels_summary[lvl] = {
            "meta": level_metas[lvl],
            "b0_levels": {k: m00["aggregate"][k] for k in SURFACE_METRICS},
            "model_capacities": {
                m_id: {"params": eval_grid[lvl][m_id]["params"], "state": eval_grid[lvl][m_id]["state"],
                       "source_sha256": eval_grid[lvl][m_id]["source_sha256"]}
                for m_id in models
            },
            "tau_vs_B0": taus,
            "interaction_AB": inter,
        }

    # Check monotonicity of tau_X(z_thin) across L0 -> L1 -> L2 -> L3
    lvl_order = list(ladder)
    monotonicity: dict[str, Json] = {}
    for m_id in ("M10_OpA_cc41", "M01_OpB_ee83", "M11_OpAB", *aux):
        exh_curve = [levels_summary[l]["tau_vs_B0"][m_id]["exhausted_replicate_rate"]["estimate"] for l in lvl_order]
        nll_curve = [levels_summary[l]["tau_vs_B0"][m_id]["val_nll_total"]["estimate"] for l in lvl_order]
        cf_curve = [levels_summary[l]["tau_vs_B0"][m_id]["counterfactual_impact_mae"]["estimate"] for l in lvl_order]
        sig_exh_levels = [
            l for l in lvl_order
            if (levels_summary[l]["tau_vs_B0"][m_id]["exhausted_replicate_rate"]["interval"] or [0, 0])[1] < 0.0
        ]
        monotonicity[m_id] = {
            "exhaustion_tau_curve": exh_curve,
            "nll_tau_curve": nll_curve,
            "counterfactual_impact_tau_curve": cf_curve,
            "first_significant_exhaustion_level": sig_exh_levels[0] if sig_exh_levels else None,
            "strictly_monotone_nll_gain": all(
                nll_curve[i + 1] <= nll_curve[i] for i in range(len(nll_curve) - 1)
                if nll_curve[i] is not None and nll_curve[i + 1] is not None
            ),
            "nonincreasing_exhaustion_tau": all(
                exh_curve[i + 1] <= exh_curve[i] + 1e-9 for i in range(len(exh_curve) - 1)
                if exh_curve[i] is not None and exh_curve[i + 1] is not None
            ),
        }

    payload = {
        "schema": "m4b1-task1-thinness-dose-response-v1",
        "api_calls": 0,
        "seeds": {"data_seed": DOSE_DATA_SEED, "truth_seed": DOSE_TRUTH_SEED, "train_seeds": list(SEEDS)},
        "train_days": DOSE_TRAIN_DAYS,
        "test_days": DOSE_TEST_DAYS,
        "operator_decomposition": {
            "M00_B0": {"role": "Flat-GRU baseline", "source_sha256": source_hash(SEED_SOURCE)},
            "M10_OpA_cc41": {
                "role": "B0 + Op_A (post-GRU sigmoid queue-scarcity & tick-offset readout residual)",
                "origin": "M3.2 rep_0/env_alpha/d_only/c03 (parent=B0)",
                "source_sha256": source_hash(M10_OP_A_SOURCE),
            },
            "M01_OpB_ee83": {
                "role": "B0 + Op_B (20-slot exact integer price-matched coordinate routing + 20 global GRU slots)",
                "origin": "M3.2 rep_1/env_alpha/true_z_d/c03 (parent=B0)",
                "source_sha256": source_hash(M01_OP_B_SOURCE),
            },
            "M11_OpAB": {
                "role": "B0 + Op_A + Op_B (price-matched coordinate routing + post-GRU queue-scarcity readout)",
                "source_sha256": source_hash(M11_OP_AB_SOURCE),
            },
            **{k: {fk: fv for fk, fv in v.items() if fk != "source"} for k, v in aux.items()},
        },
        "levels": levels_summary,
        "dose_response_diagnostics": monotonicity,
        "wall_seconds": perf_counter() - started,
    }
    atomic_write_json(out_path, payload)
    print(f"TASK 1 THINNESS DOSE-RESPONSE COMPLETE ({payload['wall_seconds']:.1f}s, 0 API calls)", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=ROOT / "artifacts" / "p2-m4b1-law-and-calibration")
    parser.add_argument("--work-root", type=Path, default=Path("/Users/williamqian/MarketData/Stochopia-SZSE-P2-M4/m4b1-dose-work"))
    parser.add_argument("--m32-dir", type=Path, default=ROOT / "artifacts" / "p2-m32-open-catalog-control")
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()
    run_thinness_dose_study(
        artifact_dir=args.artifact_dir.expanduser().resolve(),
        work_root=args.work_root.expanduser().resolve(),
        m32_dir=args.m32_dir.expanduser().resolve(),
        max_workers=args.max_workers,
    )


if __name__ == "__main__":
    main()
