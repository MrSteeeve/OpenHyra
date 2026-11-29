"""Anonymous SZSE P2-M4b discovery bridge, dual-scale Z profile builder, and zero-leakage prompt audit."""
from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory
from threading import Semaphore
from time import perf_counter
from typing import Any

from experiments.synthetic_tau_z.design import summarize_days
from stochopia.common import atomic_write_json
from stochopia.market.windows import calibrate_market, load_market_days
from stochopia.neural.lob_training import DEFAULT_TRAIN_SEEDS
from worker_subprocess import run_worker_subprocess

from .contracts import Messages
from .discovery_loop import Z_KEYS
from .gate import CandidateGate, _runtime_pythonpath
from .market_eval import _exclusive
from .market_worker import MODEL_FAILURE_EXIT, NONFINITE_LOSS_EXIT
from .synthetic_stats import SCALAR_METRICS, paired_summary, pool_training_seeds, summarize_levels

Json = dict[str, Any]
_WORKER = Path(__file__).resolve().with_name("szse_discovery_worker.py")

# Preregistered anonymous environment IDs (strictly hiding stock codes, names, prices, and dates)
EXP_ANONYMOUS_IDS: dict[str, str] = {
    "000725.SZ": "szse_exp_01",
    "002024.SZ": "szse_exp_02",
    "002304.SZ": "szse_exp_03",
    "000661.SZ": "szse_exp_04",
}
UNSEEN_ANONYMOUS_IDS: dict[str, str] = {
    "000001.SZ": "szse_unseen_01",
    "000651.SZ": "szse_unseen_02",
    "002230.SZ": "szse_unseen_03",
    "002475.SZ": "szse_unseen_04",
    "002821.SZ": "szse_unseen_05",
    "000858.SZ": "szse_unseen_06",
    "300001.SZ": "szse_unseen_ctrl",
}
ALL_ANONYMOUS_IDS: dict[str, str] = {**EXP_ANONYMOUS_IDS, **UNSEEN_ANONYMOUS_IDS}

# Preregistered opposite-quadrant Z shuffles (Spec Section 2.2 & Section 3.1)
EXP_SHUFFLED_Z_SOURCE: dict[str, str] = {
    "000725.SZ": "002304.SZ",
    "002304.SZ": "000725.SZ",
    "002024.SZ": "000661.SZ",
    "000661.SZ": "002024.SZ",
}
UNSEEN_SHUFFLED_Z_SOURCE: dict[str, str] = {
    "000001.SZ": "002821.SZ",
    "002821.SZ": "000001.SZ",
    "000651.SZ": "002475.SZ",
    "002475.SZ": "000651.SZ",
    "002230.SZ": "000858.SZ",
    "000858.SZ": "002230.SZ",
    "300001.SZ": "000001.SZ",
}

# Preregistered disjoint primary prior-card sets by objective M4a quadrant (zero post-hoc regex):
# Opposite-quadrant shuffled pairs have 100% disjoint aligned sets (A_true ∩ A_shuffled = ∅).
PREREGISTERED_CARD_ALIGNMENT: dict[str, tuple[str, ...]] = {
    # Exploration pool (000725 <-> 002304, 002024 <-> 000661)
    "000725.SZ": ("C03", "C08", "C07"),          # locked touch + ultra-long session memory
    "002304.SZ": ("C04", "C05", "C06", "C01"),   # high-shift thin book + strong clustering
    "002024.SZ": ("C02", "C03", "C07", "C08", "C09"),  # low-shift thick near-Poisson benchmark
    "000661.SZ": ("C04", "C05", "C01", "C10"),   # ultra-thin highest-shift + persistent flow
    # Unseen validation pool (000001 <-> 002821, 000651 <-> 002475, 002230 <-> 000858)
    "000001.SZ": ("C03", "C08", "C07"),          # thick stationary touch + long session memory
    "002821.SZ": ("C04", "C05", "C01", "C10"),   # highest-shift ultra-thin + low memory
    "000651.SZ": ("C03", "C08", "C07"),          # thick low-shift + strong memory & zero-wait
    "002475.SZ": ("C04", "C05", "C06", "C01"),   # high-shift thin + high clustering low memory
    "002230.SZ": ("C01", "C02", "C04", "C05", "C09"),  # moderate-shift lowest-clustering Poisson baseline
    "000858.SZ": ("C03", "C08", "C06", "C10"),   # directional persistence + bursty zero-wait
    # Low-Q_rec control (300001.SZ true Z vs 000001.SZ thick-locked Z)
    "300001.SZ": ("C01", "C04", "C05", "C02", "C10"),
}

# Preregistered active Z boundary axes (metric, weaker_direction) per stock
PREREGISTERED_Z_AXES: dict[str, tuple[tuple[str, str], ...]] = {
    "000725.SZ": (
        ("session_sign_acf_sum_1_32", "lower"), ("session_flow_vr_32_4", "lower"),
        ("sign_acf_sum_1_32", "lower"), ("flow_vr_32_4", "lower"), ("flow_sign_bias", "lower"),
        ("zero_wait_prob", "lower"), ("book_imbalance_bias", "lower"),
        ("midprice_shift_rate", "higher"), ("trade_to_top1_depth", "higher"), ("interarrival_cv2", "higher"),
    ),
    "002024.SZ": (
        ("session_sign_acf_sum_1_32", "lower"), ("session_flow_vr_32_4", "lower"),
        ("midprice_shift_rate", "higher"), ("trade_to_top1_depth", "higher"), ("interarrival_cv2", "higher"),
        ("book_imbalance_bias", "higher"),
    ),
    "002304.SZ": (
        ("midprice_shift_rate", "lower"), ("trade_to_top1_depth", "lower"),
        ("cancel_to_limit_ratio", "lower"), ("interarrival_cv2", "lower"), ("zero_wait_prob", "lower"),
    ),
    "000661.SZ": (
        ("midprice_shift_rate", "lower"), ("trade_to_top1_depth", "lower"), ("interarrival_cv2", "lower"),
        ("session_sign_acf_sum_1_32", "lower"), ("session_flow_vr_32_4", "lower"),
        ("sign_acf_sum_1_32", "lower"), ("flow_vr_32_4", "lower"),
    ),
    "000001.SZ": (
        ("session_sign_acf_sum_1_32", "lower"), ("session_flow_vr_32_4", "lower"),
        ("sign_acf_sum_1_32", "lower"), ("flow_vr_32_4", "lower"), ("flow_sign_bias", "lower"),
        ("midprice_shift_rate", "higher"), ("trade_to_top1_depth", "higher"), ("interarrival_cv2", "higher"),
    ),
    "000651.SZ": (
        ("session_sign_acf_sum_1_32", "lower"), ("session_flow_vr_32_4", "lower"),
        ("sign_acf_sum_1_32", "lower"), ("flow_vr_32_4", "lower"), ("zero_wait_prob", "lower"),
        ("midprice_shift_rate", "higher"), ("trade_to_top1_depth", "higher"), ("interarrival_cv2", "higher"),
    ),
    "002230.SZ": (
        ("trade_to_top1_depth", "lower"), ("midprice_shift_rate", "lower"),
        ("interarrival_cv2", "higher"), ("session_sign_acf_sum_1_32", "higher"),
    ),
    "002475.SZ": (
        ("midprice_shift_rate", "lower"), ("trade_to_top1_depth", "lower"),
        ("cancel_to_limit_ratio", "lower"), ("interarrival_cv2", "lower"),
    ),
    "002821.SZ": (
        ("midprice_shift_rate", "lower"), ("trade_to_top1_depth", "lower"),
        ("cancel_to_limit_ratio", "lower"), ("interarrival_cv2", "lower"),
    ),
    "000858.SZ": (
        ("session_sign_acf_sum_1_32", "lower"), ("session_flow_vr_32_4", "lower"),
        ("sign_acf_sum_1_32", "lower"), ("flow_vr_32_4", "lower"),
        ("zero_wait_prob", "lower"), ("midprice_shift_rate", "lower"),
    ),
    "300001.SZ": (
        ("trade_to_top1_depth", "lower"), ("midprice_shift_rate", "lower"),
        ("cancel_to_limit_ratio", "lower"), ("session_sign_acf_sum_1_32", "lower"),
    ),
}
# Preregistered Loop 2 real-market single-factor counterfactual pairs (Spec Section 2.3)
SZSE_TRANSPLANT_PAIRS: dict[str, tuple[str, str]] = {
    "szse_memory": ("002024.SZ", "000725.SZ"),
    "szse_thinness": ("002024.SZ", "000661.SZ"),
}
Z_TO_SZSE_PAIR: dict[str, str] = {
    "sign_acf_sum_1_32": "szse_memory",
    "flow_vr_32_4": "szse_memory",
    "session_sign_acf_sum_1_32": "szse_memory",
    "session_flow_vr_32_4": "szse_memory",
    "flow_sign_bias": "szse_memory",
    "trade_to_top1_depth": "szse_thinness",
    "midprice_shift_rate": "szse_thinness",
    "cancel_to_limit_ratio": "szse_thinness",
    "book_imbalance_bias": "szse_thinness",
    "interarrival_cv2": "szse_thinness",
    "zero_wait_prob": "szse_memory",
}

# Forbidden identity tokens in any outbound LLM prompt (excluding fractional digits after '.')
_STOCK_CODE_RE = re.compile(r"(?<!\.)\b(?:000|002|300|600|601|603|688)\d{3}(?:\.(?:SZ|SH))?\b", re.IGNORECASE)
_EXCHANGE_SUFFIX_RE = re.compile(r"(?<!\.)\b\d{6}\.(?:SZ|SH)\b", re.IGNORECASE)
_CALENDAR_DATE_RE = re.compile(r"(?<!\.)\b2017[-/]?(?:0[1-9]|1[0-2])[-/]?(?:[0-2]\d|3[01])\b")
_FORBIDDEN_NAMES = (
    "平安银行", "京东方", "TCL", "美的", "格力", "五粮液", "茅台", "云南白药", "长春高新",
    "苏宁", "分众", "海康", "立讯", "科大讯飞", "讯飞", "比亚迪", "洋河", "凯莱英",
    "特锐德", "东方财富", "网宿", "爱尔", "汇川", "信维", "寒锐", "亿联", "RMB", "CNY", "元",
)


def assert_zero_identity_leak(messages: Messages) -> None:
    """Verify no stock ticker, company name, currency price, or 2017 calendar date appears in prompt."""
    for msg in messages:
        text = msg["content"]
        if _EXCHANGE_SUFFIX_RE.search(text) or _STOCK_CODE_RE.search(text):
            raise ValueError("identity leak detected: stock ticker code in outbound prompt")
        if _CALENDAR_DATE_RE.search(text):
            raise ValueError("identity leak detected: calendar date in outbound prompt")
        for token in _FORBIDDEN_NAMES:
            if token in text:
                raise ValueError(f"identity leak detected: forbidden entity/currency {token!r} in prompt")


def build_market_z(locked_manifest: Mapping[str, Any], symbol: str) -> Json:
    """Construct dual-scale anonymous Z (9 256-window metrics + n_trades + 2 full-session persistence metrics)."""
    stock = locked_manifest["stocks"][symbol]
    z256 = stock["z_train_256"]
    zsess = stock["z_train_session"]
    out: Json = {k: dict(z256[k]) for k in Z_KEYS}
    out["mean_window_trades"] = float(stock["mean_window_trades_256"])
    out["session_sign_acf_sum_1_32"] = dict(zsess["sign_acf_sum_1_32"])
    out["session_flow_vr_32_4"] = dict(zsess["flow_vr_32_4"])
    return out


def build_exp_pool_z_reference(locked_manifest: Mapping[str, Any]) -> dict[str, str]:
    """Compute SZSE Exp-Pool Median [Q25, Q75] strictly from the 4 exploration stocks' 16 train_dates."""
    import numpy as np

    exp_syms = tuple(locked_manifest["pools"]["exploration_pool"])
    if len(exp_syms) != 4 or set(exp_syms) != set(EXP_ANONYMOUS_IDS) or set(exp_syms).intersection(UNSEEN_ANONYMOUS_IDS):
        raise ValueError("exp_pool_z_reference must use exclusively the 4 preregistered exploration stocks")
    ref: dict[str, str] = {}
    for key in Z_KEYS:
        vals = [float(locked_manifest["stocks"][s]["z_train_256"][key]["median"]) for s in exp_syms]
        q25, med, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
        ref[key] = f"{med:.4g} [{q25:.4g}, {q75:.4g}]"
    for sess_key, raw_key in (("session_sign_acf_sum_1_32", "sign_acf_sum_1_32"), ("session_flow_vr_32_4", "flow_vr_32_4")):
        vals = [float(locked_manifest["stocks"][s]["z_train_session"][raw_key]["median"]) for s in exp_syms]
        q25, med, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
        ref[sess_key] = f"{med:.4g} [{q25:.4g}, {q75:.4g}]"
    return ref


def build_calibrated_market_z(locked_manifest: Mapping[str, Any], symbol: str) -> Json:
    """Construct dual-scale anonymous Z enriched with train-only 4-stock SZSE Exp-Pool Median [Q25, Q75]."""
    out = build_market_z(locked_manifest, symbol)
    out["szse_exp_pool_ref"] = build_exp_pool_z_reference(locked_manifest)
    return out


class _CandidateFailure(RuntimeError):
    def __init__(self, message: str, *, status: str = "EVALUATION_FAILED") -> None:
        super().__init__(message)
        self.status = status


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _json(path: Path) -> Json:
    return json.loads(path.read_text(encoding="utf-8"))


class SZSEDiscoveryEvaluator:
    """Isolated 3-seed fitting and K=4 SZSE continuous-impact evaluation bound to locked_m4_manifest.json."""

    def __init__(
        self, work_root: Path, market_root: Path, locked_manifest_path: Path, symbol: str,
        *, exp_train_seconds: float = 900.0, holdout_train_seconds: float = 1200.0,
        fit_timeout_s: float | None = None, eval_timeout_s: float = 2400.0,
        seed_workers: int = 3, num_replicates: int = 4, batch_windows: int = 8,
        worker_semaphore: Semaphore | None = None,
        calibrated_z: bool = False, gate_batch_seconds: float | None = None,
        use_market_gate_slice: bool = False,
    ) -> None:
        self.market_root = market_root.expanduser().resolve()
        self.locked_manifest_path = locked_manifest_path.expanduser().resolve()
        locked = _json(self.locked_manifest_path)
        if symbol not in locked["pools"]["all_locked_symbols"]:
            raise ValueError(f"unregistered SZSE symbol {symbol!r}")
        self.symbol = symbol
        self.env_id = ALL_ANONYMOUS_IDS[symbol]
        self.root = work_root.expanduser().resolve() / symbol
        self.exp_train_seconds = float(exp_train_seconds)
        self.holdout_train_seconds = float(holdout_train_seconds)
        self.fit_timeout_s = fit_timeout_s
        self.eval_timeout_s = eval_timeout_s
        self.seed_workers = max(1, min(3, int(seed_workers)))
        self.num_replicates = int(num_replicates)
        self.batch_windows = int(batch_windows)
        self.worker_semaphore = worker_semaphore

        cal = locked["calendar"]
        self.train_dates: tuple[int, ...] = tuple(cal["train_dates"])
        self.dev_dates: tuple[int, ...] = tuple(cal["dev_dates"])
        self.holdout_dates: tuple[int, ...] = tuple(locked["stocks"][symbol]["effective_holdout_test_dates"])
        self.slice_hashes: dict[str, Json] = locked["stocks"][symbol]["slice_sha256_by_date"]

        sample_slice = None
        if use_market_gate_slice:
            candidate_slice = self.market_root / "cache" / str(self.train_dates[0]) / f"{self.symbol}.npz"
            if candidate_slice.is_file():
                sample_slice = candidate_slice
        self.gate = CandidateGate(
            timeout_s=35.0, max_state_dim=60,
            sample_slice_path=sample_slice, max_batch_seconds=gate_batch_seconds,
        )
        self.authorization = self.root / "holdout.authorization.json"
        self._z = build_calibrated_market_z(locked, symbol) if calibrated_z else build_market_z(locked, symbol)
        self._calibration: Json | None = None

    def _slot(self) -> Any:
        return self.worker_semaphore if self.worker_semaphore is not None else nullcontext()

    def _verify_and_stage_slices(self, dst_root: Path, dates: tuple[int, ...]) -> None:
        for d in dates:
            src = self.market_root / "cache" / str(d) / f"{self.symbol}.npz"
            expected = self.slice_hashes[str(d)]["sha256"]
            if not src.is_file() or _digest(src) != expected:
                raise ValueError(f"sealed SZSE .npz slice missing or SHA256 mismatch: {self.symbol} {d}")
            dst = dst_root / "cache" / str(d) / f"{self.symbol}.npz"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)

    def calibration(self) -> Json:
        if self._calibration is not None:
            return self._calibration
        cal_path = self.root / "calibration.json"
        with _exclusive(self.root):
            if cal_path.exists():
                self._calibration = _json(cal_path)
                return self._calibration
            for d in self.train_dates:
                src = self.market_root / "cache" / str(d) / f"{self.symbol}.npz"
                if _digest(src) != self.slice_hashes[str(d)]["sha256"]:
                    raise ValueError(f"train .npz SHA256 mismatch: {self.symbol} {d}")
            train_days = load_market_days(self.market_root, self.symbol, list(self.train_dates))
            cfg = calibrate_market(self.market_root, train_days, self.symbol)
            atomic_write_json(cal_path, cfg)
            self._calibration = cfg
            return cfg

    @property
    def z(self) -> Json:
        return dict(self._z)

    def _run_seed_fit(self, work: Path, inputs: Path, cand: Path, seed: int, max_train_s: float) -> tuple[int, Path, Json]:
        seed_dir = work / f"fit_{seed}"
        seed_dir.mkdir(parents=True)
        out = seed_dir / "output"
        proc_timeout = self.fit_timeout_s if self.fit_timeout_s is not None else max_train_s + 60.0
        with self._slot():
            res = run_worker_subprocess(
                [sys.executable, "-s", "-B", str(_WORKER), "fit_seed", str(cand), str(inputs), str(out),
                 "--seed", str(seed), "--max-train-seconds", str(max_train_s)],
                work_dir=seed_dir, timeout_s=proc_timeout, extra_env={"PYTHONPATH": _runtime_pythonpath()},
            )
        if res["returncode"] != 0 or res["timed_out"] or res.get("cancelled"):
            if res.get("cancelled"):
                raise RuntimeError("SZSE fit worker cancelled")
            trace = (res["stdout"] + "\n" + res["stderr"]).replace(str(work), "<worker>")
            detail = f"fit_seed {seed} failed: {trace[-1800:]}"
            if res["returncode"] == NONFINITE_LOSS_EXIT and not res["timed_out"]:
                raise _CandidateFailure(detail, status="NONFINITE_LOSS")
            if res["timed_out"] or res["returncode"] == MODEL_FAILURE_EXIT:
                raise _CandidateFailure(detail)
            raise RuntimeError(f"unexpected SZSE fit worker failure ({res['returncode']}): {detail}")
        return seed, out / f"{seed}.pt", _json(out / "fit_seed.json")

    def _weights(self, cache: Path, work: Path, source: str, *, max_train_s: float) -> Json:
        receipt = cache / "fit.json"
        if not receipt.exists():
            cand = work / "fit_candidate.py"
            cand.write_text(source, encoding="utf-8")
            inputs = work / "train_inputs"
            self._verify_and_stage_slices(inputs, self.train_dates)
            atomic_write_json(inputs / "plan.json", {"symbol": self.symbol, "train_dates": list(self.train_dates)})
            with ThreadPoolExecutor(max_workers=self.seed_workers) as pool:
                futs = [pool.submit(self._run_seed_fit, work, inputs, cand, s, max_train_s) for s in DEFAULT_TRAIN_SEEDS]
                results = [f.result() for f in futs]
            cache.mkdir(parents=True, exist_ok=True)
            hashes: dict[str, str] = {}
            fits = []
            sizes = set()
            for seed, pt_path, rec in sorted(results, key=lambda x: x[0]):
                dst = cache / f"{seed}.pt"
                shutil.copyfile(pt_path, dst)
                hashes[str(seed)] = _digest(dst)
                sizes.add((rec["params"], rec["state"]))
                fits.append({"seed": seed, "fit_seconds": rec["fit_seconds"], "last_nll": rec["last_nll"]})
            if len(sizes) != 1:
                raise _CandidateFailure("trained candidate capacities differ across seeds")
            params, state = next(iter(sizes))
            atomic_write_json(receipt, {
                "params": params, "state": state, "fits": fits,
                "training_checkpoint_hashes": hashes,
            })
        fit = _json(receipt)
        for seed in DEFAULT_TRAIN_SEEDS:
            if _digest(cache / f"{seed}.pt") != fit["training_checkpoint_hashes"][str(seed)]:
                raise ValueError("registered SZSE training checkpoint fingerprint mismatch")
        return fit

    def _run_seed_measure(self, m_dir: Path, inputs: Path, cand: Path, seed: int) -> tuple[int, Json]:
        s_dir = m_dir / f"seed_{seed}"
        s_dir.mkdir(parents=True)
        out = s_dir / "output"
        with self._slot():
            res = run_worker_subprocess(
                [sys.executable, "-s", "-B", str(_WORKER), "measure", str(cand), str(inputs), str(out),
                 "--seed", str(seed), "--num-replicates", str(self.num_replicates),
                 "--batch-windows", str(self.batch_windows)],
                work_dir=s_dir, timeout_s=self.eval_timeout_s,
                extra_env={"PYTHONPATH": _runtime_pythonpath()},
            )
        if res["returncode"] != 0 or res["timed_out"] or res.get("cancelled"):
            if res.get("cancelled"):
                raise RuntimeError("SZSE measure worker cancelled")
            trace = (res["stdout"] + "\n" + res["stderr"]).replace(str(m_dir), "<worker>")
            detail = f"measure seed {seed} failed: {trace[-1800:]}"
            if res["returncode"] == NONFINITE_LOSS_EXIT and not res["timed_out"]:
                raise _CandidateFailure(detail, status="NONFINITE_LOSS")
            if res["timed_out"] or res["returncode"] == MODEL_FAILURE_EXIT:
                raise _CandidateFailure(detail)
            raise RuntimeError(f"unexpected SZSE measure worker failure ({res['returncode']}): {detail}")
        return seed, _json(out / f"seed_{seed}.json")

    def authorize_holdout(self, freeze_path: Path) -> Json:
        if not freeze_path.is_file():
            raise ValueError("cannot open SZSE holdout before freeze receipt exists")
        freeze_sha = _digest(freeze_path)
        payload = {
            "env_id": self.env_id,
            "symbol": self.symbol,
            "dates": list(self.holdout_dates),
            "freeze_sha256": freeze_sha,
            "slice_sha256": {str(d): self.slice_hashes[str(d)]["sha256"] for d in self.holdout_dates},
        }
        with _exclusive(self.root):
            if self.authorization.exists():
                saved = _json(self.authorization)
                if saved != payload:
                    raise ValueError("SZSE holdout authorization differs from existing seal")
                return saved
            atomic_write_json(self.authorization, payload)
        return payload

    def evaluate(self, source: str, *, split: str = "dev") -> Json:
        digest = sha256(source.encode("utf-8")).hexdigest()
        cache = self.root / "models" / digest
        base: Json = {"env_id": self.env_id, "source_sha256": digest, "split": split}
        if split == "dev":
            if self.authorization.exists():
                # Permit read-only cache hit after freeze, never a new dev run
                with _exclusive(cache):
                    if (cache / "dev.json").exists():
                        return _json(cache / "dev.json")
                raise ValueError("SZSE development evaluation is closed after holdout authorization")
            eval_dates = self.dev_dates
        elif split == "holdout_test":
            if not self.authorization.exists():
                raise ValueError("SZSE holdout evaluation is blocked before freeze authorization")
            eval_dates = self.holdout_dates
        else:
            raise ValueError(f"unknown SZSE evaluation split {split!r}")

        cfg = self.calibration()
        with _exclusive(cache):
            saved_path = cache / f"{split}.json"
            if saved_path.exists():
                return _json(saved_path)
            gate_err = self.gate(source)
            if gate_err is not None:
                result = {**base, "status": "GATE_REJECTED", "error": gate_err}
                atomic_write_json(saved_path, result)
                return result
            try:
                train_budget = self.holdout_train_seconds if split == "holdout_test" else self.exp_train_seconds
                with TemporaryDirectory(prefix=f"szse-m4b-{self.env_id}-") as tmp:
                    work = Path(tmp)
                    fit = self._weights(cache, work, source, max_train_s=train_budget)
                    m_dir = work / "measure"
                    m_dir.mkdir()
                    cand = m_dir / "candidate.py"
                    cand.write_text(source, encoding="utf-8")
                    inputs = m_dir / "inputs"
                    self._verify_and_stage_slices(inputs, eval_dates)
                    w_dir = inputs / "weights"
                    w_dir.mkdir(parents=True)
                    for seed in DEFAULT_TRAIN_SEEDS:
                        shutil.copyfile(cache / f"{seed}.pt", w_dir / f"{seed}.pt")
                    atomic_write_json(inputs / "plan.json", {
                        "symbol": self.symbol, "eval_dates": list(eval_dates),
                        "calibration": cfg, "rollout_seed": 12_300,
                    })
                    eval_started = perf_counter()
                    with ThreadPoolExecutor(max_workers=self.seed_workers) as pool:
                        futs = [pool.submit(self._run_seed_measure, m_dir, inputs, cand, s) for s in DEFAULT_TRAIN_SEEDS]
                        seed_res = sorted((f.result() for f in futs), key=lambda x: x[0])
                    sizes = {(r["params"], r["state"]) for _, r in seed_res}
                    if len(sizes) != 1:
                        raise _CandidateFailure("evaluated candidate capacities differ across seeds")
                    params, state = next(iter(sizes))
                    per_seed = [r["daily"] for _, r in seed_res]
                    daily = pool_training_seeds(per_seed)
                    aggregate, support = summarize_levels(daily)
                    measured = {
                        "params": params, "state": state, "daily": daily,
                        "aggregate": aggregate, "support": support,
                        "seed_daily": {str(s): r["daily"] for s, r in seed_res},
                        "evaluation_seconds": perf_counter() - eval_started,
                    }
            except _CandidateFailure as exc:
                result = {**base, "status": exc.status, "error": str(exc)}
            else:
                result = {
                    **base,
                    "status": "VALID",
                    **measured,
                    "fits": fit["fits"],
                    "training_checkpoint_hashes": fit["training_checkpoint_hashes"],
                }
            atomic_write_json(saved_path, result)
            return result


def evaluate_szse_boundary_claim(
    pair_entry: Json, stock_z: Mapping[str, Json],
    z_metric: str, weaker_direction: str, target_metric: str,
) -> Json:
    """Evaluate single-factor SZSE transplant claim on aligned common holdout dates."""
    s0, s1 = pair_entry["symbols"]
    if pair_entry.get("status") != "VALID":
        return {"verdict": "INCONCLUSIVE", "reason": f"candidate_not_valid:{pair_entry.get('status')}"}
    # For memory pair (002024.SZ <-> 000725.SZ), use session_sign_acf_sum_1_32 when sign_acf_sum_1_32 is cited
    # because 256-window demeaning attenuates 000725.SZ's n=56.5 raw sign_acf_sum_1_32 while its true memory is +3.638.
    compare_key = z_metric
    if set((s0, s1)) == {"002024.SZ", "000725.SZ"} and z_metric in ("sign_acf_sum_1_32", "flow_vr_32_4"):
        compare_key = f"session_{z_metric}"
    v0 = float(stock_z[s0][compare_key]["median"])
    v1 = float(stock_z[s1][compare_key]["median"])
    if v0 == v1:
        return {"verdict": "INCONCLUSIVE", "reason": "equal_z_medians"}
    if weaker_direction == "lower":
        weak_sym, strong_sym = (s0, s1) if v0 < v1 else (s1, s0)
    else:
        weak_sym, strong_sym = (s0, s1) if v0 > v1 else (s1, s0)

    tau_s = pair_entry["tau"][strong_sym].get(target_metric, {})
    tau_w = pair_entry["tau"][weak_sym].get(target_metric, {})
    diff_1_minus_0 = pair_entry["tau_difference"].get(target_metric, {})
    if diff_1_minus_0.get("interval") is None or tau_s.get("estimate") is None:
        return {
            "verdict": "INCONCLUSIVE", "reason": "insufficient_common_days_or_null_ci",
            "strong_symbol": strong_sym, "weak_symbol": weak_sym,
            "delta_strong_minus_weak": {"estimate": None, "interval": None, "paired_days": diff_1_minus_0.get("paired_days", 0)},
        }
    est_10 = float(diff_1_minus_0["estimate"])
    lo_10, hi_10 = map(float, diff_1_minus_0["interval"])
    if strong_sym == s1:
        d_est, d_lo, d_hi = est_10, lo_10, hi_10
    else:
        d_est, d_lo, d_hi = -est_10, -hi_10, -lo_10
    delta_sw = {
        "estimate": d_est, "interval": [d_lo, d_hi],
        "paired_days": diff_1_minus_0["paired_days"], "registered_days": diff_1_minus_0["registered_days"],
        "bootstrap_valid": diff_1_minus_0.get("bootstrap_valid"),
        "bootstrap_total": diff_1_minus_0.get("bootstrap_total"),
    }
    if d_hi < 0.0 and float(tau_s["estimate"]) < 0.0:
        verdict = "BOUNDARY_CONFIRMED"
    elif d_lo > 0.0:
        verdict = "BOUNDARY_REFUTED"
    else:
        verdict = "INCONCLUSIVE"
    return {
        "verdict": verdict, "compare_z_key": compare_key,
        "strong_symbol": strong_sym, "weak_symbol": weak_sym,
        "z_strong": float(stock_z[strong_sym][compare_key]["median"]),
        "z_weak": float(stock_z[weak_sym][compare_key]["median"]),
        "tau_strong": tau_s, "tau_weak": tau_w,
        "delta_strong_minus_weak": delta_sw,
    }


def szse_transplant_contrast(
    work_root: Path, market_root: Path, locked_manifest_path: Path,
    candidates: Mapping[str, str], reference: str, *,
    symbols: tuple[str, str], evaluator_factory: Any = SZSEDiscoveryEvaluator,
    worker_semaphore: Semaphore | None = None,
) -> Json:
    """Zero-API Loop 2 SZSE cross-stock counterfactual transplant on common calendar holdout dates."""
    if len(symbols) != 2 or symbols[0] == symbols[1]:
        raise ValueError("szse_transplant_contrast requires two distinct SZSE symbols")
    s0, s1 = symbols
    evaluators = {
        sym: evaluator_factory(work_root, market_root, locked_manifest_path, sym, worker_semaphore=worker_semaphore)
        for sym in symbols
    }
    stock_z = {sym: ev.z for sym, ev in evaluators.items()}
    digests = {name: sha256(src.encode("utf-8")).hexdigest() for name, src in candidates.items()}
    ref = sha256(reference.encode("utf-8")).hexdigest()
    sources = {ref: reference, **{digests[name]: src for name, src in candidates.items()}}

    freeze = work_root.resolve() / "pair-transplant-freeze.json"
    freeze.parent.mkdir(parents=True, exist_ok=True)
    if not freeze.exists():
        dev = {
            sym: {digest: ev.evaluate(src, split="dev")["status"] for digest, src in sources.items()}
            for sym, ev in evaluators.items()
        }
        valid = sorted(d for d in dev[s0] if dev[s0].get(d) == dev[s1].get(d) == "VALID")
        if ref not in valid:
            raise ValueError("reference B0 model is not valid in both SZSE transplant stocks")
        atomic_write_json(freeze, {"symbols": [s0, s1], "approved": {sym: valid for sym in symbols}, "dev_status": dev})
    sealed = _json(freeze)
    approved_map = sealed["approved"]
    dev_map = sealed["dev_status"]

    holdout: dict[str, dict[str, Json]] = {}
    for sym, ev in evaluators.items():
        ev.authorize_holdout(freeze)
        holdout[sym] = {digest: ev.evaluate(sources[digest], split="holdout_test") for digest in approved_map[sym]}

    dates = {sym: [int(r["trading_date"]) for r in holdout[sym][ref]["daily"]] for sym in symbols}
    set1 = set(dates[s1])
    common_dates = [d for d in dates[s0] if d in set1]
    if len(common_dates) < 6:
        raise ValueError("SZSE transplant pair shares fewer than 6 holdout trading dates")

    result: Json = {
        "symbols": [s0, s1],
        "anonymous_ids": [ALL_ANONYMOUS_IDS[s0], ALL_ANONYMOUS_IDS[s1]],
        "stock_z": stock_z,
        "reference_sha256": ref,
        "freeze_sha256": _digest(freeze),
        "common_trading_dates": common_dates,
        "estimand": f"tau_X({ALL_ANONYMOUS_IDS[s1]}) - tau_X({ALL_ANONYMOUS_IDS[s0]}) on {len(common_dates)} shared calendar holdout dates",
        "candidates": {},
    }
    for name, digest in digests.items():
        runs = {sym: holdout.get(sym, {}).get(digest) for sym in symbols}
        if any(run is None or run.get("status") != "VALID" for run in runs.values()):
            result["candidates"][name] = {
                "symbols": [s0, s1],
                "source_sha256": digest,
                "status": "UNAVAILABLE",
                "dev_status": {sym: dev_map[sym].get(digest, "MISSING") for sym in symbols},
            }
            continue
        tau = {sym: paired_summary(runs[sym], holdout[sym][ref]) for sym in symbols}
        difference: dict[str, Json] = {}
        for metric in SCALAR_METRICS:
            map0 = dict(zip(dates[s0], tau[s0][metric]["daily"], strict=True))
            map1 = dict(zip(dates[s1], tau[s1][metric]["daily"], strict=True))
            aligned = [None if map0[d] is None or map1[d] is None else map1[d] - map0[d] for d in common_dates]
            difference[metric] = {**summarize_days(aligned), "daily": aligned, "common_trading_dates": common_dates}
        result["candidates"][name] = {
            "symbols": [s0, s1],
            "source_sha256": digest,
            "status": "VALID",
            "tau": tau,
            "tau_difference": difference,
        }
    return result
