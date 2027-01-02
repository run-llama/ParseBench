"""Regression tests for scoring edge cases in table and text-order metrics.

Covers the three artifacts reported in issue #374:
1. Split multi-column TRM banner rows causing a 100 -> 0 score cliff.
2. Unmatched extra predicted tables evading the grits_trm_composite average.
3. Single-letter initial periods / anchor length budget cliffs in TextOrderRule.
"""

from __future__ import annotations

import pytest

from parse_bench.evaluation.evaluators.parse import ParseEvaluator
from parse_bench.evaluation.metrics.parse.table_extraction import ExtractedTable
from parse_bench.evaluation.metrics.parse.table_parsing import parse_html_tables
from parse_bench.evaluation.metrics.parse.table_record_match_metric import (
    TableRecordMatchMetric,
)
from parse_bench.evaluation.metrics.parse.table_title_stripping import (
    strip_title_rows,
)
from parse_bench.evaluation.metrics.parse.test_rules import TextOrderRule
from parse_bench.schemas.evaluation import MetricValue

# ---------------------------------------------------------------------------
# 1. TRM: split super-header banner
# ---------------------------------------------------------------------------

_GT_BANNER = """<table>
<tr><th colspan="2">Weekdays to Downtown</th></tr>
<tr><th>Route</th><th>Monday</th></tr>
<tr><td>10 Main</td><td>7:00</td></tr>
<tr><td>20 Oak</td><td>8:00</td></tr>
<tr><td>30 Pine</td><td>9:00</td></tr>
</table>"""

_PRED_SPLIT_BANNER = """<table>
<tr><th>Weekdays</th><th>to Downtown</th></tr>
<tr><th>Route</th><th>Monday</th></tr>
<tr><td>10 Main</td><td>7:00</td></tr>
<tr><td>20 Oak</td><td>8:00</td></tr>
<tr><td>30 Pine</td><td>9:00</td></tr>
</table>"""


def _hints_for(html: str) -> tuple[object, object]:
    """Return the stripped table and its header hints for a single-table HTML doc."""
    parsed = parse_html_tables(html)[0]
    extracted = strip_title_rows(ExtractedTable(raw_html="", table_data=parsed))
    return extracted.table_data, extracted.header_hints  # type: ignore[attr-defined]


def test_trm_recovers_from_split_top_banner_row() -> None:
    metric = TableRecordMatchMetric()
    gt_table, gt_hints = _hints_for(_GT_BANNER)
    pred_table, pred_hints = _hints_for(_PRED_SPLIT_BANNER)

    # Baseline column matching cannot align the banner-prefixed keys.
    baseline_score, baseline_detail = metric._score_table_pair_once(
        gt_table,  # type: ignore[arg-type]
        pred_table,  # type: ignore[arg-type]
        0,
        gt_hints=gt_hints,  # type: ignore[arg-type]
        pred_hints=pred_hints,  # type: ignore[arg-type]
    )
    assert baseline_score == 0.0
    assert baseline_detail["reason"] == "no column matches"

    result = metric.compute(expected=_GT_BANNER, actual=_PRED_SPLIT_BANNER)
    detail = result[0].metadata["per_table_details"][0]
    assert result[0].value == pytest.approx(1.0)
    assert detail["split_banner_row_stripped"] is True
    assert detail["n_matched_columns"] == 2


def test_trm_banner_fallback_is_monotone() -> None:
    """A banner strip that does not improve TRM must be discarded."""
    pred_wrong_data = """<table>
<tr><th>Weekdays</th><th>to Downtown</th></tr>
<tr><th>Route</th><th>Monday</th></tr>
<tr><td>99 None</td><td>none</td></tr>
</table>"""
    metric = TableRecordMatchMetric()
    result = metric.compute(expected=_GT_BANNER, actual=pred_wrong_data)
    detail = result[0].metadata["per_table_details"][0]
    assert result[0].value == 0.0
    assert "split_banner_row_stripped" not in detail


# ---------------------------------------------------------------------------
# 2. grits_trm_composite: unmatched extra predicted tables
# ---------------------------------------------------------------------------


def test_composite_scales_down_for_extra_predicted_tables() -> None:
    metrics = [
        MetricValue(metric_name="grits_con", value=1.0),
        MetricValue(metric_name="table_record_match", value=1.0),
        MetricValue(metric_name="tables_expected", value=1.0),
        MetricValue(metric_name="tables_actual", value=2.0),
        MetricValue(metric_name="tables_unmatched_pred", value=1.0),
    ]
    result = ParseEvaluator._compute_grits_trm_composite(metrics, trm_unsupported=False)
    assert len(result) == 1
    assert result[0].value == pytest.approx(0.5)
    assert result[0].metadata["extra_pred_table_scale"] == pytest.approx(0.5)
    assert "extra-table factor" in result[0].details[0]


def test_composite_scales_via_grits_metadata_when_count_metrics_absent() -> None:
    metrics = [
        MetricValue(
            metric_name="grits_con", value=0.8, metadata={"tables_found_expected": 1, "tables_found_actual": 3}
        ),
        MetricValue(metric_name="table_record_match", value=0.9, metadata={"n_gt_tables": 1, "n_pred_tables": 3}),
    ]
    result = ParseEvaluator._compute_grits_trm_composite(metrics, trm_unsupported=False)
    assert result[0].value == pytest.approx((0.5 * 0.8 + 0.5 * 0.9) / 3.0)
    assert result[0].metadata["extra_pred_table_scale"] == pytest.approx(1.0 / 3.0)


def test_composite_fallback_also_scaled_and_no_penalty_when_counts_match() -> None:
    extra = [
        MetricValue(metric_name="grits_con", value=0.9),
        MetricValue(metric_name="tables_expected", value=2.0),
        MetricValue(metric_name="tables_actual", value=2.0),
    ]
    result = ParseEvaluator._compute_grits_trm_composite(extra, trm_unsupported=True)
    assert result[0].value == pytest.approx(0.9)
    assert result[0].metadata["extra_pred_table_scale"] == 1.0

    scaled = [
        MetricValue(metric_name="grits_con", value=0.9),
        MetricValue(metric_name="tables_expected", value=1.0),
        MetricValue(metric_name="tables_actual", value=3.0),
    ]
    result = ParseEvaluator._compute_grits_trm_composite(scaled, trm_unsupported=True)
    assert result[0].value == pytest.approx(0.3)
    assert result[0].metadata["fallback"] == "grits_only"


# ---------------------------------------------------------------------------
# 3. TextOrderRule: single-letter initials and length-budget boundary
# ---------------------------------------------------------------------------


def test_order_rule_normalizes_single_letter_initials() -> None:
    rule = TextOrderRule(
        {
            "type": "order",
            "before": "J. F. Walker signed the annual report",
            "after": "Appendix listing the expedited review process 108",
            "max_diffs": 0,
        }
    )
    passed, message = rule.run("J F Walker signed the annual report\nAppendix listing the expedited review process 108")
    assert passed, message

    # Symmetric: dotted content against undotted anchor.
    rule_rev = TextOrderRule(
        {
            "type": "order",
            "before": "J F Walker signed the annual report",
            "after": "Appendix listing the expedited review process 108",
            "max_diffs": 0,
        }
    )
    passed, message = rule_rev.run(
        "J. F. Walker signed the annual report\nAppendix listing the expedited review process 108"
    )
    assert passed, message


def test_order_rule_preserves_pre_normalization_diff_budget() -> None:
    """Dropping two initials periods moves 41 chars -> 39, crossing len // 20."""
    before = "J. F. Walker signed the annual report now"  # 41 chars -> budget 2
    after = "Appendix listing the expedited review process 108"
    rule = TextOrderRule({"type": "order", "before": before, "after": after, "max_diffs": 0})
    assert rule.before_max_dist == 2
    assert len(rule.before) == 39

    # Two small OCR typos ("annual" -> "annul", "now" -> "new") still fit budget 2.
    content = "J F Walker signed the annul report new\n" + after
    passed, message = rule.run(content)
    assert passed, message
