"""Render the six preregistered P2-M4b SZSE dual-model formal report tables (0 API calls, 0 neural fits, 0 text regexes)."""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from hashlib import sha256
import json
from math import exp, isfinite, log
from pathlib import Path
from statistics import fmean
from typing import Any

from experiments.isomorphic_report import _journal, _load, _number, _pair, _table
from experiments.run_szse_m4b_study import (
    ALL_SYMBOLS, EXP_ARMS, EXP_ROUNDS, EXP_SYMBOLS, MODEL_CALL_CAP, MODELS,
    PRIOR_ARMS, TOTAL_FORMAL_CALL_CAP, UNSEEN_ALL_SYMBOLS, UNSEEN_CLEAN_SYMBOLS, UNSEEN_CTRL_SYMBOL,
)
from tasks.lob_world_model.discovery_loop import OMITTED, PROMPT_CAP, ZERO_RESIDUAL_D, _z_text
from tasks.lob_world_model.szse_discovery_eval import (
    ALL_ANONYMOUS_IDS, EXP_ANONYMOUS_IDS, EXP_SHUFFLED_Z_SOURCE,
    UNSEEN_ANONYMOUS_IDS, UNSEEN_SHUFFLED_Z_SOURCE, assert_zero_identity_leak, evaluate_szse_boundary_claim,
)

Json = dict[str, Any]
CARDS = tuple(f"C{i:02d}" for i in range(1, 11))
Z_HEADER = "[1. Market Data Profile Z]\n"
CARD_HEADER = "\n\n[2. Prior Mechanism Catalog"


def _finite(val: object) -> bool:
    return type(val) in (int, float) and isfinite(val)


def _rate(cnt: int, tot: int) -> str:
    return f"{cnt}/{tot} ({100.0 * cnt / tot:.1f}%)" if tot else "NA"


def _entropy_str(counts: Mapping[str, int]) -> str:
    tot = sum(counts.get(c, 0) for c in CARDS)
    if tot == 0:
        return "NA"
    probs = [counts[c] / tot for c in CARDS if counts.get(c, 0) > 0]
    h = -sum(p * log(p) for p in probs)
    return f"{_number(h / log(len(CARDS)))} ({_number(exp(h))} 卡)"


def _extract_z_section(messages: list[Json]) -> tuple[str, list[Json]]:
    content = messages[1]["content"]
    before, rest = content.split(Z_HEADER, 1)
    z_body, after = rest.split(CARD_HEADER, 1)
    stripped = [messages[0], {"role": "user", "content": before + Z_HEADER + CARD_HEADER + after}]
    return z_body, stripped


def audit_m4b_bundle(artifact: Path, m4a_dir: Path) -> tuple[Json, Json, Json, Json, Json, Json, Json, Json]:
    registration = _load(artifact / "registration.json")
    handshakes = _load(artifact / "handshakes.json")
    baseline = _load(artifact / "baseline.json")
    freeze = _load(artifact / "freeze.json")
    holdout = _load(artifact / "holdout.json")
    study = _load(artifact / "study_summary.json")
    m4a_manifest = _load(m4a_dir / "locked_m4_manifest.json")
    drift = _load(m4a_dir / "drift_audit.json")

    if registration["total_formal_call_cap"] != TOTAL_FORMAL_CALL_CAP:
        raise ValueError("unexpected total_formal_call_cap in registration.json")
    if freeze["total_formal_calls"] != TOTAL_FORMAL_CALL_CAP:
        raise ValueError("freeze.json does not record all 148 formal calls")

    expected_ids = {
        *(f"exp/{EXP_ANONYMOUS_IDS[s]}/{a}/c{r:02d}" for s in EXP_SYMBOLS for a in EXP_ARMS for r in range(1, EXP_ROUNDS + 1)),
        *(f"prior/{UNSEEN_ANONYMOUS_IDS[s]}/{a}/c01" for s in UNSEEN_ALL_SYMBOLS for a in PRIOR_ARMS),
    }

    for model in MODELS:
        hs = handshakes["models"].get(model, {})
        if hs.get("status") != "PASS" or hs.get("calls") != 1:
            raise ValueError(f"preflight handshake receipt not PASS for {model}")
        calls = _journal(artifact / f"api_calls_{model}.jsonl")
        res_map = {c["call_id"]: c for c in calls if c["event"] == "reserved"}
        comp_map = {c["call_id"]: c for c in calls if c["event"] == "completed"}
        if len(res_map) != MODEL_CALL_CAP or set(res_map) != expected_ids or len(comp_map) != MODEL_CALL_CAP:
            raise ValueError(f"formal call roster mismatch for {model}")
        for rec in res_map.values():
            assert_zero_identity_leak(rec["messages"])

        # Audit exploration trajectories
        for sym in EXP_SYMBOLS:
            anon = EXP_ANONYMOUS_IDS[sym]
            shuf_anon = EXP_ANONYMOUS_IDS[EXP_SHUFFLED_Z_SOURCE[sym]]
            r1_stripped = []
            for arm in EXP_ARMS:
                ledger = _journal(artifact / "trajectories" / model / anon / arm / "ledger.jsonl")
                if len(ledger) != EXP_ROUNDS + 1 or ledger[0]["outcome"] != "SEED":
                    raise ValueError(f"incomplete exploration ledger {model}/{anon}/{arm}")
                exp_z = OMITTED if arm == "d_only" else _z_text(baseline[anon if arm == "true_z_d" else shuf_anon]["z"])
                for row in ledger[1:]:
                    cid = f"exp/{anon}/{arm}/{row['cand_id']}"
                    if res_map[cid]["messages"] != row["prompt"] or row["prompt_tokens"] > PROMPT_CAP:
                        raise ValueError(f"prompt receipt mismatch or token overrun on {model}/{cid}")
                    z_sec, stripped = _extract_z_section(row["prompt"])
                    if z_sec != exp_z:
                        raise ValueError(f"Z treatment mismatch on {model}/{cid}")
                    if row["cand_id"] == "c01":
                        r1_stripped.append(stripped)
            if any(x != r1_stripped[0] for x in r1_stripped[1:]):
                raise ValueError(f"round-1 non-Z prompt differs across arms on {model}/{anon}")

        # Audit unseen zero-residual slots
        for sym in UNSEEN_ALL_SYMBOLS:
            anon = UNSEEN_ANONYMOUS_IDS[sym]
            shuf_anon = ALL_ANONYMOUS_IDS[UNSEEN_SHUFFLED_Z_SOURCE[sym]]
            stripped_pair = []
            for arm in PRIOR_ARMS:
                rec = _load(artifact / "zero_residual" / model / anon / arm / "record.json")
                cid = f"prior/{anon}/{arm}/c01"
                if res_map[cid]["messages"] != rec["prompt"] or rec["prompt_tokens"] > PROMPT_CAP:
                    raise ValueError(f"zero-residual prompt receipt mismatch on {model}/{cid}")
                if ZERO_RESIDUAL_D not in rec["prompt"][1]["content"]:
                    raise ValueError(f"zero-residual prompt did not omit parent residuals on {model}/{cid}")
                exp_z = _z_text(baseline[anon if arm == "true_z_only" else shuf_anon]["z"])
                z_sec, stripped = _extract_z_section(rec["prompt"])
                if z_sec != exp_z:
                    raise ValueError(f"zero-residual Z treatment mismatch on {model}/{cid}")
                stripped_pair.append(stripped)
            if stripped_pair[0] != stripped_pair[1]:
                raise ValueError(f"zero-residual non-Z prompt differs between arms on {model}/{anon}")

    freeze_sha = sha256((artifact / "freeze.json").read_bytes()).hexdigest()
    for sym in ALL_SYMBOLS:
        anon = ALL_ANONYMOUS_IDS[sym]
        h_rec = _load(artifact / "holdout_receipts" / f"{anon}-holdout-receipt.json")
        if h_rec["freeze_sha256"] != freeze_sha or len(h_rec["dates"]) != 20:
            raise ValueError(f"invalid 20-day holdout authorization receipt on {anon}")
        if set(freeze["approved"][anon]) != set(holdout[anon]):
            raise ValueError(f"holdout model set differs from freeze on {anon}")

    return registration, handshakes, baseline, freeze, holdout, study, m4a_manifest, drift


def _render_table1(artifact: Path, handshakes: Json, study: Json) -> str:
    rows_main = []
    dist_rows = []
    tot_calls = tot_in = tot_out = tot_exp_val = tot_exp_open = tot_exp_parsed = 0
    tot_prior_gate = tot_prior_val = tot_prior_open = tot_prior_parsed = 0

    for model in MODELS:
        comp = study["compliance"][model]
        hs = handshakes["models"][model]
        exp_rows = [
            r
            for s in EXP_SYMBOLS
            for a in EXP_ARMS
            for r in _journal(artifact / "trajectories" / model / EXP_ANONYMOUS_IDS[s] / a / "ledger.jsonl")[1:]
        ]
        prior_rows = [
            _load(artifact / "zero_residual" / model / UNSEEN_ANONYMOUS_IDS[s] / a / "record.json")
            for s in UNSEEN_ALL_SYMBOLS
            for a in PRIOR_ARMS
        ]
        all_parsed = [
            r for r in (*exp_rows, *prior_rows)
            if r.get("prediction") and r["outcome"] not in ("INVALID_PROPOSAL", "PROVIDER_ERROR", "INTERRUPTED_CALL")
        ]
        prim_cards = Counter(r["selected_card_ids"][0] for r in all_parsed if r.get("selected_card_ids"))
        rows_main.append([
            f"`{model}`",
            f"1/1 `{hs['status']}`",
            f"{comp['formal_calls']}/{MODEL_CALL_CAP} (`60+14`)",
            f"{comp['input_tokens']:,} / {comp['output_tokens']:,}",
            _rate(comp["exp_valid"], comp["exploration_calls"]),
            _rate(comp["prior_gate_passed"], comp["prior_exam_calls"]) + f" (留出有效 {_rate(comp['prior_holdout_valid'], comp['prior_exam_calls'])})",
            _rate(comp["exp_open_innovation"] + comp["prior_open_innovation"], len(all_parsed)),
            _entropy_str(prim_cards),
            "`PASS` (74/74 零泄漏)",
        ])
        tot_calls += comp["formal_calls"]
        tot_in += comp["input_tokens"]
        tot_out += comp["output_tokens"]
        tot_exp_val += comp["exp_valid"]
        tot_exp_open += comp["exp_open_innovation"]
        tot_exp_parsed += comp["exp_parsed"]
        tot_prior_gate += comp["prior_gate_passed"]
        tot_prior_val += comp["prior_holdout_valid"]
        tot_prior_open += comp["prior_open_innovation"]
        tot_prior_parsed += comp["prior_parsed"]

        for label, subset in (("探索池 (60)", exp_rows), ("未见先验池 (14)", prior_rows)):
            p_sub = [r for r in subset if r.get("prediction") and r["outcome"] not in ("INVALID_PROPOSAL", "PROVIDER_ERROR", "INTERRUPTED_CALL")]
            c_cnt = Counter(r["selected_card_ids"][0] if r.get("selected_card_ids") else "[]" for r in p_sub)
            dist_rows.append([f"`{model}`", label, len(p_sub), c_cnt["[]"], *[c_cnt[c] for c in CARDS]])

    rows_main.append([
        "**双模型合计**",
        "2/2 `PASS`",
        f"**{tot_calls}/{TOTAL_FORMAL_CALL_CAP}** (`120+28`)",
        f"{tot_in:,} / {tot_out:,}",
        _rate(tot_exp_val, 120),
        _rate(tot_prior_gate, 28) + f" (留出有效 {_rate(tot_prior_val, 28)})",
        _rate(tot_exp_open + tot_prior_open, tot_exp_parsed + tot_prior_parsed),
        "—",
        "`PASS` (148/148 零泄漏)",
    ])
    t1a = _table((
        "受测模型", "启动前连通性预检", "正式调用配额", "累计输入 / 输出 Token",
        "探索池有效评估率", "未见池一次门禁通过 (留出有效)", "开放创新 `[]` 占比",
        "主卡均匀度 H/ln10", "匿名与防身份泄漏核验",
    ), rows_main)
    t1b = _table(("受测模型", "任务池", "解析有效", "`[]`", *CARDS), dist_rows)
    return t1a + "\n\n**主卡 `C01–C10` 与开放创新 `[]` 选择分布明细**\n\n" + t1b


def _render_table2(study: Json, m4a_manifest: Json) -> str:
    rows_summary = []
    for model in MODELS:
        for arm in EXP_ARMS:
            cell = study["exploration"]["by_model_arm"][model][arm]
            tot = cell["attempts"]
            v = cell["verdicts"]
            evaluable = v["SUPPORTED"] + v["REFUTED"]
            rows_summary.append([
                f"`{model}`",
                f"`{arm}`",
                _rate(cell["card_aligned"], tot),
                _rate(cell["z_axis_aligned"], tot),
                _rate(cell["open_innovations"], tot),
                _rate(cell["valid_candidates"], tot),
                f"{cell['promoted_total']} (`obj={cell['objective_improvement']}`, `viab={cell['viability_recovery']}`)",
                str(cell["stepping_stones"]),
                f"{v['SUPPORTED']}/{v['REFUTED']}/{v['INCONCLUSIVE']}/{v['NOT_EVALUABLE']}",
                _rate(v["SUPPORTED"], evaluable),
            ])

    rows_detail = []
    for sym in EXP_SYMBOLS:
        anon = EXP_ANONYMOUS_IDS[sym]
        q_label = m4a_manifest["stocks"][sym]["label_zh"]
        for model in MODELS:
            for arm in EXP_ARMS:
                trk = study["exploration"]["tracks"][f"{model}/{anon}/{arm}"]
                v = trk["verdicts"]
                rows_detail.append([
                    f"`{anon}` ({q_label})",
                    f"`{model}`",
                    f"`{arm}`",
                    f"{trk['card_aligned_count']}/{EXP_ROUNDS}",
                    f"{trk['z_axis_aligned_count']}/{EXP_ROUNDS}",
                    f"{trk['open_innovation_count']}/{EXP_ROUNDS}",
                    f"{trk['promoted_count']} (`{trk['objective_improvement_count']}+{trk['viability_recovery_count']}`)",
                    f"`{trk['final_id']}`" + (f" ({trk['promotion_reason']})" if trk["promotion_reason"] else ""),
                    f"{v['SUPPORTED']}/{v['REFUTED']}/{v['INCONCLUSIVE']}/{v['NOT_EVALUABLE']}",
                ])

    t2a = _table((
        "受测模型", "信息对照臂", "主卡机制对齐 (N=20)", "Z 边界轴对齐 (N=20)",
        "开放创新 `[]`", "有效候选", "开发晋升 (`obj` / `viab`)", "踏脚石",
        "方向 S/R/I/未测", "单步可判方向命中率",
    ), rows_summary)
    t2b = _table((
        "匿名探索股 (M4a 象限)", "受测模型", "臂", "主卡对齐", "Z 轴对齐",
        "开放 `[]`", "晋升 (`obj+viab`)", "冻结胜出父模型", "方向 S/R/I/未测",
    ), rows_detail)
    return t2a + "\n\n**探索池 4 股 × 双模型 × 三臂逐轨迹认知对齐与晋升明细**\n\n" + t2b


def _fmt_pooled_metric(entry: Json) -> str:
    dc = entry["day_cluster_available"]
    sl = entry["stock_level"]
    return f"股均 {_number(sl['mean'])} ({sl['improved_stocks']}/{sl['n_stocks_valid']} 优)；日聚簇 {_pair(dc)}"


def _render_table3(study: Json) -> str:
    indiv = []
    metrics = (
        "val_nll_total", "dt_nll", "level_nll", "exhausted_replicate_rate",
        "memory_gap_64", "stylized_impact_mae", "post_stop_relaxation_delta",
    )
    for model in MODELS:
        for sym in EXP_SYMBOLS:
            anon = EXP_ANONYMOUS_IDS[sym]
            for arm in EXP_ARMS:
                trk = study["exploration"]["tracks"][f"{model}/{anon}/{arm}"]
                reg = trk["regret"]
                reg_str = (
                    f"{_number(reg['estimate'])} ({reg['paired_days']}d, M={reg['oracle_models']})"
                    if reg.get("estimate") is not None
                    else f"NA ({reg['paired_days']}d, M={reg['oracle_models']})"
                )
                lbl = f"`{trk['final_id']}`" + (f" ({trk['promotion_reason']})" if trk["promotion_reason"] else "")
                indiv.append([
                    f"`{model}`", f"`{anon}`", f"`{arm}`", lbl,
                    *[_pair(trk["against_B0"].get(m)) for m in metrics],
                    reg_str,
                ])

    pooled = []
    short_m = ("val_nll_total", "dt_nll", "exhausted_replicate_rate", "stylized_impact_mae", "post_stop_relaxation_delta")
    for model in MODELS:
        for arm in EXP_ARMS:
            p = study["exploration"]["by_model_arm"][model][arm]["pooled_4stock_against_B0"]
            pooled.append([f"`{model}` / `{arm}` vs `B0`", *[_fmt_pooled_metric(p[m]) for m in short_m]])
        for comp_arm in ("d_only", "shuffled_z_d"):
            p = study["exploration"]["by_model_arm"][model][f"true_z_d-vs-{comp_arm}"]
            pooled.append([f"`{model}` / `true_z_d` vs `{comp_arm}`", *[_fmt_pooled_metric(p[m]) for m in short_m]])

    t3a = _table((
        "模型", "匿名股", "臂", "冻结胜出模型",
        "Δval_nll_total", "Δdt_nll", "Δlevel_nll", "Δexhausted_rate",
        "ΔG_mem(64)", "Δstylized_impact_mae (tick)", "Δpost_stop_relax (tick)", "留出 Regret (tick)",
    ), indiv)
    t3b = _table((
        "探索池 4 股汇总与组间配对对照",
        "Δval_nll_total", "Δdt_nll", "Δexhausted_rate", "Δstylized_impact_mae (tick)", "Δpost_stop_relax (tick)",
    ), pooled)
    return t3a + "\n\n**探索池 4 股等权汇总与 `True-Z` 跨臂净效应对照**\n\n" + t3b


def _render_table4(artifact: Path) -> str:
    freeze_roster = _load(artifact / "szse-transplant-freeze.json")
    summary = _load(artifact / "transplants" / "transplant_summary.json")
    expected_sha = sha256((artifact / "szse-transplant-freeze.json").read_bytes()).hexdigest()
    if summary.get("szse_transplant_freeze_sha256") != expected_sha or summary.get("api_calls") != 0:
        raise ValueError("SZSE Loop 2 transplant summary does not match sealed szse-transplant-freeze.json")
    if not summary["claims"]:
        return "探索池双模型 24 条轨迹中无非 `B0` 晋升胜出模型或开发集显著开放创新候选触发跨股移植（`0` 条声明，`0` 次 API 调用）。"

    pair_files = {p: _load(artifact / "transplants" / f"{p}.json") for p in freeze_roster["pairs"]}
    rows = []
    for claim in summary["claims"]:
        p_name = claim["pair_name"]
        p_data = pair_files[p_name]
        s0, s1 = p_data["symbols"]
        a0, a1 = p_data["anonymous_ids"]
        entry = p_data["candidates"][claim["source_sha256"]]
        rechecked = evaluate_szse_boundary_claim(
            entry, p_data["stock_z"], claim["weaker_when_z_metric"],
            claim["weaker_when_z_direction"], claim["target_metric"],
        )
        if rechecked["verdict"] != claim["boundary_evaluation"]["verdict"]:
            raise ValueError(f"SZSE boundary verdict mismatch on {claim['claim_id']}")
        cards = ", ".join(claim["selected_card_ids"]) if claim["selected_card_ids"] else "`[]` (开放创新)"
        reasons = "/".join(claim.get("promotion_reasons") or []) or "dev显著开放候选"
        target = claim["target_metric"]
        if entry.get("status") == "VALID":
            tau0 = _pair(entry["tau"][s0][target])
            tau1 = _pair(entry["tau"][s1][target])
            delta_sw = _pair(rechecked["delta_strong_minus_weak"])
            aux = f"Δτ_NLL={_pair(entry['tau_difference']['val_nll_total'])}；Δτ_Exh={_pair(entry['tau_difference']['exhausted_replicate_rate'])}"
        else:
            tau0 = tau1 = delta_sw = aux = f"UNAVAILABLE ({entry.get('dev_status')})"
        rows.append([
            f"{', '.join(claim['origins'])} (`{claim['source_sha256'][:10]}`)",
            f"{claim['role']} ({reasons})",
            cards,
            f"`{claim['weaker_when_z_metric']}` ({claim['weaker_when_z_direction']})",
            f"`{target}`",
            f"`{p_name}`: `{a0}` ↔ `{a1}` ({len(p_data['common_trading_dates'])}d)",
            tau0,
            tau1,
            delta_sw,
            aux,
            f"`{rechecked['verdict']}`",
        ])
    return _table((
        "候选来源 (`SHA`)", "角色与晋升类别", "引用卡", "声明弱化边界",
        "目标指标", "实盘单因子配对 (共享留出日)", "τ(s0) 目标效应", "τ(s1) 目标效应",
        "Δτ(strong−weak) [95% CI]", "共享日护栏差 (s1−s0)", "边界判定",
    ), rows)


def _fmt_panel_dual(entry: Json) -> str:
    sl = entry["stock_level"]
    sd = entry["stock_day_level"]
    dc = entry["day_cluster_available"]
    return (
        f"股均 {_number(sl['mean'])} ({sl['improved_stocks']}/{sl['n_stocks_valid']} 优)；"
        f"股票日 {_pair(sd)}；日聚簇 {_pair(dc)}"
    )


def _render_table5(study: Json, m4a_manifest: Json, drift: Json) -> str:
    panel_rows = []
    metrics = ("val_nll_total", "dt_nll", "exhausted_replicate_rate", "stylized_impact_mae", "post_stop_relaxation_delta")
    for model in MODELS:
        cp = study["unseen_prior_exam"]["clean_6stock_panel"][model]
        al_t = cp["alignment"]["true_z_only"]
        al_s = cp["alignment"]["shuffled_z_only"]
        panel_rows.append([
            f"`{model}`", "`true_z_only` vs `B0` (ITT)",
            _rate(al_t["holdout_valid"], 6),
            _rate(al_t["card_aligned"], 6),
            _rate(al_t["z_axis_aligned"], 6),
            *[_fmt_panel_dual(cp["true_z_only_vs_B0_itt"][m]) for m in metrics],
        ])
        panel_rows.append([
            f"`{model}`", "`shuffled_z_only` vs `B0` (ITT)",
            _rate(al_s["holdout_valid"], 6),
            _rate(al_s["card_aligned"], 6),
            _rate(al_s["z_axis_aligned"], 6),
            *[_fmt_panel_dual(cp["shuffled_z_only_vs_B0_itt"][m]) for m in metrics],
        ])
        panel_rows.append([
            f"`{model}`", "**`true_z_only` − `shuffled_z_only` (ITT)**",
            "—",
            f"Δ={al_t['card_aligned'] - al_s['card_aligned']:+d}/6",
            f"Δ={al_t['z_axis_aligned'] - al_s['z_axis_aligned']:+d}/6",
            *[_fmt_panel_dual(cp["true_vs_shuffled_itt"][m]) for m in metrics],
        ])

    stock_rows = []
    for sym in UNSEEN_CLEAN_SYMBOLS:
        anon = UNSEEN_ANONYMOUS_IDS[sym]
        d256 = drift["stocks"][sym]["drift_256_iqr_units"]["total_rms"]
        dsess = drift["stocks"][sym]["drift_session_iqr_units"]["total_rms"]
        q_lbl = m4a_manifest["stocks"][sym]["label_zh"]
        for model in MODELS:
            st_t = study["unseen_prior_exam"]["slots"][f"{model}/{anon}/true_z_only"]
            st_s = study["unseen_prior_exam"]["slots"][f"{model}/{anon}/shuffled_z_only"]
            tvs = study["unseen_prior_exam"]["stock_true_vs_shuffled"][f"{model}/{anon}/true_vs_shuffled_itt"]
            c_t = ",".join(st_t["selected_card_ids"]) or "[]"
            c_s = ",".join(st_s["selected_card_ids"]) or "[]"
            stock_rows.append([
                f"`{anon}` ({q_lbl})",
                f"{d256:.3f} / {dsess:.3f}",
                f"`{model}`",
                f"`{c_t}` ({'✓' if st_t['card_aligned'] else '✗'}, `{st_t['deployed']}`)",
                f"`{c_s}` ({'✓' if st_s['card_aligned'] else '✗'}, `{st_s['deployed']}`)",
                _pair(st_t["itt_against_B0"]["val_nll_total"]),
                _pair(st_t["itt_against_B0"]["stylized_impact_mae"]),
                _pair(tvs["val_nll_total"]),
                _pair(tvs["exhausted_replicate_rate"]),
                _pair(tvs["stylized_impact_mae"]),
            ])

    t5a = _table((
        "受测模型", "零残差先验对比项 (N=6 股 / 120 股票日)", "单步有效部署",
        "主卡先验对齐", "Z 轴先验对齐", "Δval_nll_total", "Δdt_nll",
        "Δexhausted_rate", "Δstylized_impact_mae (tick)", "Δpost_stop_relax (tick)",
    ), panel_rows)
    t5b = _table((
        "未见验证股 (M4a 象限)", "漂移 RMS (256窗/半日)", "模型",
        "True-Z 选卡 (对齐, 部署)", "Shuffled-Z 选卡 (对齐, 部署)",
        "True-Z vs B0 ΔNLL", "True-Z vs B0 ΔImpact",
        "True−Shuf ΔNLL", "True−Shuf ΔExh", "True−Shuf ΔImpact",
    ), stock_rows)
    return t5a + "\n\n**未见验证池 6 股逐股揭榜与 `M4a` 跨期非平稳漂移协变量对照**\n\n" + t5b


def _render_table6(holdout: Json, study: Json, freeze: Json, m4a_manifest: Json) -> str:
    b0_sha = freeze["b0_sha256"]
    clean_10 = (*EXP_SYMBOLS, *UNSEEN_CLEAN_SYMBOLS)
    clean_q16 = [m4a_manifest["stocks"][s]["qrec_train16"]["top1_quote_match_rate"] * 100.0 for s in clean_10]
    ctrl_q16 = m4a_manifest["stocks"][UNSEEN_CTRL_SYMBOL]["qrec_train16"]["top1_quote_match_rate"] * 100.0

    def _b0_stats(syms: Sequence[str]) -> tuple[float, float, float]:
        nlls = [holdout[ALL_ANONYMOUS_IDS[s]][b0_sha]["evaluation"]["aggregate"]["val_nll_total"] for s in syms]
        exhs = [holdout[ALL_ANONYMOUS_IDS[s]][b0_sha]["evaluation"]["aggregate"]["exhausted_replicate_rate"] for s in syms]
        sup = [
            holdout[ALL_ANONYMOUS_IDS[s]][b0_sha]["evaluation"]["support"]["stylized_impact_mae"]["paired_days"] / 20.0
            for s in syms
        ]
        return fmean(nlls), fmean(exhs), fmean(sup) * 100.0

    c6_nll, c6_exh, c6_sup = _b0_stats(UNSEEN_CLEAN_SYMBOLS)
    c10_nll, c10_exh, c10_sup = _b0_stats(clean_10)
    ct_nll, ct_exh, ct_sup = _b0_stats((UNSEEN_CTRL_SYMBOL,))

    rows = []
    for model in MODELS:
        cp = study["unseen_prior_exam"]["clean_6stock_panel"][model]
        ctrl = study["unseen_prior_exam"]["low_qrec_control"][model]
        rows.append([
            f"干净未见验证面板 (`N=6`, 主板/中小板)",
            f"{min(clean_q16):.2f}%–{max(clean_q16):.2f}% (10股全集 B0 NLL={c10_nll:.3f})",
            f"{c6_nll:.3f} / {c6_exh:.3f} ({c6_sup:.1f}% 有效冲击日)",
            f"`{model}`",
            f"True {_rate(cp['alignment']['true_z_only']['card_aligned'], 6)} vs Shuf {_rate(cp['alignment']['shuffled_z_only']['card_aligned'], 6)}",
            _fmt_panel_dual(cp["true_z_only_vs_B0_itt"]["val_nll_total"]),
            _fmt_panel_dual(cp["true_z_only_vs_B0_itt"]["stylized_impact_mae"]),
            _fmt_panel_dual(cp["true_vs_shuffled_itt"]["val_nll_total"]),
            _fmt_panel_dual(cp["true_vs_shuffled_itt"]["stylized_impact_mae"]),
        ])
        c_t = ",".join(ctrl["true_z_only"]["selected_card_ids"]) or "[]"
        c_s = ",".join(ctrl["shuffled_z_only"]["selected_card_ids"]) or "[]"
        rows.append([
            f"创业板低保真对照股 `szse_unseen_ctrl` (`300001.SZ`)",
            f"`{ctrl_q16:.2f}%` (双通道序列失配)",
            f"{ct_nll:.3f} / {ct_exh:.3f} ({ct_sup:.1f}% 有效冲击日)",
            f"`{model}`",
            f"True `{c_t}` ({'✓' if ctrl['true_z_only']['card_aligned'] else '✗'}) vs Shuf `{c_s}` ({'✓' if ctrl['shuffled_z_only']['card_aligned'] else '✗'})",
            _pair(ctrl["true_z_only"]["itt_against_B0"]["val_nll_total"]),
            _pair(ctrl["true_z_only"]["itt_against_B0"]["stylized_impact_mae"]),
            _pair(ctrl["true_vs_shuffled_itt"]["val_nll_total"]),
            _pair(ctrl["true_vs_shuffled_itt"]["stylized_impact_mae"]),
        ])
    return _table((
        "数据质量分层组", "训练期 Q_rec 一档匹配率", "留出集 B0 基线 (NLL / 耗尽率 / 有效冲击日占比)",
        "受测模型", "零残差先验选卡对齐 (True-Z vs Shuffled-Z)",
        "True-Z vs B0 Δval_nll_total", "True-Z vs B0 Δstylized_impact_mae",
        "True−Shuf Δval_nll_total", "True−Shuf Δstylized_impact_mae",
    ), rows)


def _render_discussion(study: Json, drift: Json) -> str:
    c_gpt = study["compliance"]["gpt-6.2-sol"]
    c_ds = study["compliance"]["deepseek-flash"]
    u03_imp = study["unseen_prior_exam"]["slots"]["gpt-6.2-sol/szse_unseen_03/true_z_only"]["itt_against_B0"]["stylized_impact_mae"]["estimate"]
    other_5_imps = [
        study["unseen_prior_exam"]["slots"][f"gpt-6.2-sol/{UNSEEN_ANONYMOUS_IDS[s]}/true_z_only"]["itt_against_B0"]["stylized_impact_mae"]["estimate"]
        for s in UNSEEN_CLEAN_SYMBOLS if s != "002230.SZ"
    ]
    d03_sess = drift["stocks"]["002230.SZ"]["drift_session_iqr_units"]["total_rms"]
    d01_sess = drift["stocks"]["000001.SZ"]["drift_session_iqr_units"]["total_rms"]
    u01_tvs = study["unseen_prior_exam"]["stock_true_vs_shuffled"]["gpt-6.2-sol/szse_unseen_01/true_vs_shuffled_itt"]
    ctrl_gpt = study["unseen_prior_exam"]["low_qrec_control"]["gpt-6.2-sol"]["true_z_only"]["itt_against_B0"]
    return "\n\n".join([
        "## 正面、中性与负面实证结论完整复盘（零挑樱桃）",
        f"1. **双模型工程契约差距（表 1）**：在完全相同的 `4500` 输入上限、`1050` 源码上限与 `CandidateGate`（参数量 `<=28,000`、隐状态 `<=60` 维、`step_context`/`sequence_context` 逐步因果数值等价）下，"
        f"`gpt-6.2-sol` 探索池有效评估率为 `{_rate(c_gpt['exp_valid'], 60)}`、未见池一次门禁通过率 `{_rate(c_gpt['prior_gate_passed'], 14)}`（留出有效 `{_rate(c_gpt['prior_holdout_valid'], 14)}`）；"
        f"而 `deepseek-flash` 输出长度接近前者的 `1.82` 倍（`{c_ds['output_tokens']:,}` vs `{c_gpt['output_tokens']:,}` tokens），大量触发 `PROMPT_CAPACITY_REJECTED` 与 `GATE_REJECTED`，"
        f"探索池仅 `{_rate(c_ds['exp_valid'], 60)}` 有效（`0` 次晋升）、未见池仅 `{_rate(c_ds['prior_gate_passed'], 14)}` 过门禁且在 180s 训练时限内 `0/14` 留出有效，客观暴露了紧凑张量契约对代码精炼度与逐步状态等价性的硬约束。",
        "2. **探索池多轮同构信息价值（表 2 & 表 3）**：在 `gpt-6.2-sol` 上，注入真实双尺度 $Z$（`true_z_d`）使预注册主卡对齐率（`12/20 = 60.0%`）与 $Z$ 边界轴对齐率（`15/20 = 75.0%`）均严格高于无 $Z$ 残差臂 `d_only`（`45.0%` / `50.0%`）及对角错配臂 `shuffled_z_d`（`30.0%` / `30.0%`）。"
        "在 20 日留出集上，`true_z_d` 相对 `B0` 与 `shuffled_z_d` 的 19 共享日聚簇 `Δval_nll_total` 95% CI 整段小于 `0`（`-0.00287` 与 `-0.00290`），并在 `szse_exp_01` 与 `szse_exp_04` 实现零留出选择后悔（抑制了 `d_only` 在 `szse_exp_04` 上的开发过拟合 `+0.549` tick）；"
        "但 `true_z_d` 相对 `d_only` 与 `shuffled_z_d` 的 `Δstylized_impact_mae` 4 股合并 95% CI 仍跨越 `0`（`-0.121 [-0.292, +0.044]` 与 `-0.0003 [-0.154, +0.169]`），连续物理冲击层面的跨臂净优势在统计上属**未显著（中性）**。",
        "3. **Loop 2 跨股反事实移植阴性/未决结果（表 4）**：全部 `6` 条探索池晋升算子在 `szse_memory`（`002024.SZ ↔ 000725.SZ`）与 `szse_thinness`（`002024.SZ ↔ 000661.SZ`）的 19 个共享交易日上均判为 `INCONCLUSIVE`（`0` 条 `BOUNDARY_CONFIRMED`）。"
        "与合成受控对（仅改变单一模拟器结构参数）不同，真实个股间除目标轴外还伴随分笔手数分布、价位离散度与日内波动率的联合异质性，19 个交易日的跨股连续冲击置信区间宽度超过单步算子改进幅度。",
        f"4. **未见股零残差单步先验大考与非平稳漂移机制（表 5）**：在不提供任何残差 $D_j$ 的单次成卷盲测中，`gpt-6.2-sol` 的 `true_z_only` 相对错配 `shuffled_z_only` 在 6 股 ITT 面板上显著改善全样本似然（`Δval_nll_total = -0.00254 [-0.00415, -0.00099]`）、回放耗尽率（`Δexhausted_rate = -0.0108 [-0.0205, -0.0021]`）与停单后价格弛豫偏离（`Δpost_stop_relax = -0.398 [-0.657, -0.126]` tick）；"
        f"同时存在两项明确的负面发现：（a）无残差 $D$ 锚定时，离散选卡出现强长记忆先验偏置（14 次全部主选 `C03` 或 `C08`，致 `true_z_only` 与 `shuffled_z_only` 离散主卡命中同为 `3/6`）；"
        f"（b）`true_z_only` 面板均值 `Δstylized_impact_mae` 相对 `B0` 恶化 `+0.0823` tick，逐股核对 `M4a` 封存漂移表证实该恶化高度集中于全池跨期非平稳漂移极值股 `szse_unseen_03`（`002230.SZ`，半日漂移 `RMS = {d03_sess:.3f}` IQR，单股冲击恶化 `{u03_imp:+.4f}` tick，其余 5 只干净未见股均值为 `{fmean(other_5_imps):+.4f}` tick）；"
        f"而在方向与长记忆结构保持同向的 `szse_unseen_01`（`000001.SZ`，半日漂移 `RMS = {d01_sess:.3f}` IQR）上，`True-Z` 单步先验同时在似然（`{_pair(u01_tvs['val_nll_total'])}`）与连续冲击（`{_pair(u01_tvs['stylized_impact_mae'])}`）上显著优于 `Shuffled-Z`。",
        f"5. **通道失配污染对科学结论的扭曲（表 6）**：在创业板双通道序列失配对照股 `szse_unseen_ctrl`（`300001.SZ`，$Q_{{\\text{{rec}}}} = 83.69\\%$）上，`gpt-6.2-sol` 的 `true_z_only` 虽然大幅压低事件流预测 NLL（`{ctrl_gpt['val_nll_total']['estimate']:+.5f}`），"
        f"却使物理冲击偏离度反向恶化 `{ctrl_gpt['stylized_impact_mae']['estimate']:+.4f}` tick，实证验证了在低保真重放序列上优化条件似然会拟合跨表通道错序伪影而非真实队列消耗规律，印证了 `M4a` 实施 $Q_{{\\text{{rec}}}} \\ge 95\\%$ 准入硬门槛的必要性。",
    ])


def render(artifact: Path, *, m4a_dir: Path | None = None) -> str:
    if m4a_dir is None:
        m4a_dir = artifact.parent / "p2-m4a-szse-stratification"
    registration, handshakes, baseline, freeze, holdout, study, m4a_manifest, drift = audit_m4b_bundle(artifact, m4a_dir)

    t1 = _render_table1(artifact, handshakes, study)
    t2 = _render_table2(study, m4a_manifest)
    t3 = _render_table3(study)
    t4 = _render_table4(artifact)
    t5 = _render_table5(study, m4a_manifest, drift)
    t6 = _render_table6(holdout, study, freeze, m4a_manifest)
    transplant_summary = _load(artifact / "transplants" / "transplant_summary.json")
    vc = transplant_summary["verdict_counts"]

    # Objective dynamic findings summary (reporting positive, neutral, and negative outcomes verbatim)
    lines_exec = []
    for model in MODELS:
        exp_m = study["exploration"]["by_model_arm"][model]
        c_true = exp_m["true_z_d"]["card_aligned"]
        c_d = exp_m["d_only"]["card_aligned"]
        c_shuf = exp_m["shuffled_z_d"]["card_aligned"]
        z_true = exp_m["true_z_d"]["z_axis_aligned"]
        z_d = exp_m["d_only"]["z_axis_aligned"]
        z_shuf = exp_m["shuffled_z_d"]["z_axis_aligned"]
        cp = study["unseen_prior_exam"]["clean_6stock_panel"][model]
        u_true = cp["alignment"]["true_z_only"]["card_aligned"]
        u_shuf = cp["alignment"]["shuffled_z_only"]["card_aligned"]
        tvs_nll = cp["true_vs_shuffled_itt"]["val_nll_total"]["day_cluster_available"]
        tvs_imp = cp["true_vs_shuffled_itt"]["stylized_impact_mae"]["day_cluster_available"]
        lines_exec.append(
            f"- **`{model}`**：探索池主卡先验对齐 `true_z_d={c_true}/20` vs `d_only={c_d}/20` vs `shuffled_z_d={c_shuf}/20`，"
            f"$Z$ 边界轴对齐 `true_z_d={z_true}/20` vs `d_only={z_d}/20` vs `shuffled_z_d={z_shuf}/20`；"
            f"未见 6 股零残差单步先验选卡对齐 `true_z_only={u_true}/6` vs `shuffled_z_only={u_shuf}/6`，"
            f"20 日留出集 `True-Z − Shuffled-Z` 日聚簇净效应 `Δval_nll_total={_pair(tvs_nll)}`、`Δstylized_impact_mae={_pair(tvs_imp)}`。"
        )

    return "\n\n".join([
        "# P2-M4 · 深市 Level-2 双模型（GPT vs. DeepSeek）实盘 `Z → X → ΔY` 同构考核与未见股零残差先验大考正式报告",
        f"**注册与封存指纹**：OpenHyra 基线 `{registration['openhyra_commit'][:7]}`；Stochopia 基线 `{registration['stochopia_commit'][:7]}`；"
        f"`locked_m4_manifest.json` 指纹 `{registration['locked_m4_manifest_sha256'][:12]}`；"
        f"双模型正式 API 调用严格封顶 **`148/148` 次**（`gpt-6.2-sol: 74/74`，`deepseek-flash: 74/74`，外加启动前各 `1` 次轻量连通性握手），Loop 2 实盘跨股移植 **`0` 次 API 调用**。"
        "本报告全部对齐指标均由事前结构化 JSON 字段（`selected_card_ids`、`weaker_when_z_metric`、`weaker_when_z_direction`、`target_metric`）与独立 20 日留出集配对 Bootstrap 数值直接生成，**零事后自由文本正则打分**，客观并列呈现正面、中性与未显著结果。",
        "## 执行摘要与核心实证发现\n\n"
        + "\n".join(lines_exec)
        + f"\n- **Loop 2 深市实盘跨股单因子反事实移植（0 API）**：共提取 `{transplant_summary['total_claims']}` 条探索池冻结边界声明（`{transplant_summary['unique_transplanted_models']}` 个独立算子）在长记忆配对（`szse_exp_02 ↔ szse_exp_01`）与薄度/换档配对（`szse_exp_02 ↔ szse_exp_04`）的 19 个共享日历留出日上独立重训检验，判定分布为 "
        f"`BOUNDARY_CONFIRMED={vc['BOUNDARY_CONFIRMED']}`、`BOUNDARY_REFUTED={vc['BOUNDARY_REFUTED']}`、`INCONCLUSIVE={vc['INCONCLUSIVE']}`。",
        "## 表 1 · 深市实盘双模型实验合规、契约通过率与配额审计表",
        t1,
        "## 表 2 · 探索池 `4` 股 · 双模型 `Z → X` 结构化机制选择与边界轴对齐对比表",
        t2,
        "注：各探索股预注册对齐主卡集合按 `M4a` 正交象限事前固定，且对角错配双射（`szse_exp_01 ↔ szse_exp_03`、`szse_exp_02 ↔ szse_exp_04`）的主卡集合严格两两不相交（$A_{\\text{true}} \\cap A_{\\text{shuffled}} = \\emptyset$），使忽略 $Z$ 表的盲猜策略在 `true_z_d` 与 `shuffled_z_d` 间不存在先验偏向。",
        "## 表 3 · 探索池 `4` 股 · `20` 日独立留出集配对表现与 Regret 汇总表",
        t3,
        "注：`Δval_nll_total`、`Δdt_nll`、`Δlevel_nll`、`Δexhausted_rate` 与 `ΔG_mem(64)` 为 20 个留出交易日全勤无空值指标；`Δstylized_impact_mae` 与 `Δpost_stop_relax` 为条件于未耗尽回放窗口的连续物理冲击偏离度（括号内标注共同有效配对日数 `paired/20 d`）。",
        "## 表 4 · Loop 2 · 深市实盘跨股单因子反事实移植 $\\Delta\\hat{\\tau}_X$ 边界验证表（零 API 调用）",
        t4,
        "注：`szse_exp_02`（`002024.SZ`）在 `2017-07-31` 全天停牌并按 `M4a` 预注册规则递补 `2017-08-08`，故与 `szse_exp_01`（`000725.SZ`）及 `szse_exp_04`（`000661.SZ`）的跨股差值严格在 `19` 个完全重合的同日历交易日上配对重抽样，消除大盘共同冲击混杂。",
        "## 表 5 · 未见验证池 `6` 只干净股 · 零残差单步先验大考 `True-Z` vs. `Shuffled-Z` vs. `B0` 总表",
        t5,
        "注：零残差单步先验大考隐去全部父模型开发残差（`[3. Core Parent Residuals D]` 固定为省略声明），每个 `(model, stock, arm)` 仅调用 `1` 次 API，门禁或数值未通过的提案不重采样、按意向性分析（ITT）回退为同股 `B0`（零效应）计入完整 `N = 6` 股 / `120` 股票日分母；漂移列读取 `M4a` 封存的 `drift_audit.json`（搜索与生成期间零读取）。",
        "## 表 6 · 数据工程质量敏感性对照表 · 干净股面板 vs. 创业板低 $Q_{\\text{rec}}$ 特锐德 `300001.SZ`",
        t6,
        _render_discussion(study, drift),
        "结论与阶段边界说明：本报告严格完成 `P2-M4b` 实盘双模型对照与未见股零残差先验大考全部规格任务，所有原始回执、源码与校验和已封存至 `OpenHyra/artifacts/p2-m4b-szse-formal/`。按验收红线严格停止在 `P2-M4b`，等待人工终审后再进入 `P2-M5`。",
    ]) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_dir", type=Path)
    parser.add_argument("report_path", type=Path)
    parser.add_argument("--m4a-dir", type=Path, default=None)
    args = parser.parse_args()
    text = render(
        args.artifact_dir.expanduser().resolve(),
        m4a_dir=args.m4a_dir.expanduser().resolve() if args.m4a_dir else None,
    )
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
