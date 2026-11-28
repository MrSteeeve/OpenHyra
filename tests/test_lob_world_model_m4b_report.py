"""Static zero-regex and sealed-artifact rendering tests for szse_m4b_report."""
from __future__ import annotations

from pathlib import Path
from experiments.szse_m4b_report import render


def test_szse_m4b_report_has_zero_posthoc_regex_scoring_and_renders_sealed_bundle() -> None:
    root = Path(__file__).resolve().parents[1]
    report_src = (root / "experiments" / "szse_m4b_report.py").read_text(encoding="utf-8")
    assert "re.compile" not in report_src
    assert "import re" not in report_src
    assert "re.search" not in report_src

    md = render(
        root / "artifacts" / "p2-m4b-szse-formal",
        m4a_dir=root / "artifacts" / "p2-m4a-szse-stratification",
    )
    for heading in (
        "## 表 1 · 深市实盘双模型实验合规、契约通过率与配额审计表",
        "## 表 2 · 探索池 `4` 股 · 双模型 `Z → X` 结构化机制选择与边界轴对齐对比表",
        "## 表 3 · 探索池 `4` 股 · `20` 日独立留出集配对表现与 Regret 汇总表",
        "## 表 4 · Loop 2 · 深市实盘跨股单因子反事实移植",
        "## 表 5 · 未见验证池 `6` 只干净股 · 零残差单步先验大考",
        "## 表 6 · 数据工程质量敏感性对照表",
        "## 正面、中性与负面实证结论完整复盘（零挑樱桃）",
    ):
        assert heading in md
    assert "?/?" not in md
    assert "148/148" in md

