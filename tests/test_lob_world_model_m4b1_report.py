"""Verify sealed P2-M4b.1 bundle integrity and deterministic 8-table report rendering (0 API, 0 fits, 0 regexes)."""
from __future__ import annotations

import ast
from pathlib import Path

from experiments import szse_m4b1_report

ROOT = Path(__file__).resolve().parents[1]


def test_sealed_m4b1_bundle_renders_all_eight_tables_without_regexes() -> None:
    tree = ast.parse(Path(szse_m4b1_report.__file__).read_text(encoding="utf-8"))
    imported = {
        alias.name for node in ast.walk(tree)
        if isinstance(node, ast.Import) for alias in node.names
    } | {
        node.module for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert "re" not in imported

    artifact = ROOT / "artifacts" / "p2-m4b1-law-and-calibration"
    md = szse_m4b1_report.render(
        artifact,
        m4a_dir=ROOT / "artifacts" / "p2-m4a-szse-stratification",
        m4b_dir=ROOT / "artifacts" / "p2-m4b-szse-formal",
    )
    for idx in range(1, 9):
        assert f"## 表 {idx} ·" in md
    assert "148/148" in md
    assert "15/15 (100.0%)" in md
    assert "SUPER_ADDITIVE_SYNERGY" in md
    assert "BOUNDARY_CONFIRMED" in md
    assert "订单方向持续性与多尺度自相关" in md
