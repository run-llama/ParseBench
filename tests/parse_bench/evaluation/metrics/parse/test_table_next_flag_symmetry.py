"""table_next: symmetry for allow_splitting_ambiguous_merged_tables (adjacent unequal-width & multi-row headers)
and allow_merged_sub_rows (stacked reference vs. rowspan sub-rows in output)."""

from __future__ import annotations

import pytest

from parse_bench.evaluation.metrics.parse.table_next import score_table_next

LEFT_SINGLE = """<table>
<tr><th>Year</th><th>Premium Earned</th><th>Claims Incurred</th><th>Loss Ratio</th></tr>
<tr><td>2014</td><td>1,290</td><td>2,476</td><td>191.8%</td></tr>
<tr><td>2015</td><td>1,147</td><td>1,958</td><td>170.6%</td></tr>
<tr><td>2016</td><td>936</td><td>830</td><td>88.6%</td></tr>
<tr><td>2017</td><td>820</td><td>640</td><td>78.0%</td></tr>
</table>"""

LEFT_WRAPPED = """<table>
<tr><th></th><th>Premium</th><th>Claims</th><th>Loss</th></tr>
<tr><th>Year</th><th>Earned</th><th>Incurred</th><th>Ratio</th></tr>
<tr><td>2014</td><td>1,290</td><td>2,476</td><td>191.8%</td></tr>
<tr><td>2015</td><td>1,147</td><td>1,958</td><td>170.6%</td></tr>
<tr><td>2016</td><td>936</td><td>830</td><td>88.6%</td></tr>
<tr><td>2017</td><td>820</td><td>640</td><td>78.0%</td></tr>
</table>"""

RIGHT_MULTI = """<table>
<tr><th colspan="3">ASSUMPTIONS</th></tr>
<tr><th>Aging Trend</th><th>Lapse Rate</th><th>Medical Trend</th></tr>
<tr><td>2.6%</td><td>12.4%</td><td>5.2%</td></tr>
<tr><td>1.7%</td><td>18.0%</td><td>7.0%</td></tr>
</table>"""

WIDE_MULTI = """<table>
<tr><th></th><th></th><th></th><th></th><th colspan="3">ASSUMPTIONS</th></tr>
<tr>
  <th>Year</th><th>Premium Earned</th><th>Claims Incurred</th><th>Loss Ratio</th>
  <th>Aging Trend</th><th>Lapse Rate</th><th>Medical Trend</th>
</tr>
<tr><td>2014</td><td>1,290</td><td>2,476</td><td>191.8%</td><td>2.6%</td><td>12.4%</td><td>5.2%</td></tr>
<tr><td>2015</td><td>1,147</td><td>1,958</td><td>170.6%</td><td>1.7%</td><td>18.0%</td><td>7.0%</td></tr>
<tr><td>2016</td><td>936</td><td>830</td><td>88.6%</td><td></td><td></td><td></td></tr>
<tr><td>2017</td><td>820</td><td>640</td><td>78.0%</td><td></td><td></td><td></td></tr>
</table>"""


def test_adjacent_unequal_width_multi_row_headers_symmetric() -> None:
    split = LEFT_SINGLE + "\n\n" + RIGHT_MULTI
    # GT merged (1 wide table), output split into 2 unequal-width tables (4 + 3 cols, different heights)
    res_fwd_strict = score_table_next(WIDE_MULTI, split)
    assert res_fwd_strict.score <= 0.8 and res_fwd_strict.events.critical >= 2
    res_fwd = score_table_next(WIDE_MULTI, split, allow_splitting_ambiguous_merged_tables=True)
    assert res_fwd.score == pytest.approx(1.0)
    assert res_fwd.events.critical == 0 and res_fwd.events.major == 0

    # GT split (2 tables), output merged into 1 wide table
    res_rev_strict = score_table_next(split, WIDE_MULTI)
    assert res_rev_strict.score == pytest.approx(0.95)
    assert any(k == "side-by-side tables merged" for k, *_ in res_rev_strict.events.items)

    res_rev = score_table_next(split, WIDE_MULTI, allow_splitting_ambiguous_merged_tables=True)
    assert res_rev.score == pytest.approx(1.0)
    assert res_rev.events.critical == 0 and res_rev.events.major == 0


def test_adjacent_split_matches_wrapped_multi_row_header_paths() -> None:
    split_wrapped = LEFT_WRAPPED + "\n\n" + RIGHT_MULTI
    res = score_table_next(WIDE_MULTI, split_wrapped, allow_splitting_ambiguous_merged_tables=True)
    assert res.content == pytest.approx(1.0)
    assert res.events.critical == 0
    assert res.score >= 0.95


def test_adjacent_split_still_penalizes_wrong_value() -> None:
    split_bad = LEFT_SINGLE + "\n\n" + RIGHT_MULTI.replace("18.0%", "19.0%")
    res = score_table_next(WIDE_MULTI, split_bad, allow_splitting_ambiguous_merged_tables=True)
    assert res.score <= 0.9


def test_adjacent_split_does_not_cut_spanning_row() -> None:
    # A full-width colspan cell crossing the 4|3 boundary proves this is one unified table, not two side-by-side tables.
    unified = WIDE_MULTI.replace(
        "<tr><td>2017</td><td>820</td><td>640</td><td>78.0%</td><td></td><td></td><td></td></tr>",
        '<tr><td colspan="7">Total Summary Row</td></tr>',
    )
    split = LEFT_SINGLE + "\n\n" + RIGHT_MULTI
    res = score_table_next(unified, split, allow_splitting_ambiguous_merged_tables=True)
    assert res.score < 0.8


STACKED_REF = """<table>
<tr><th>Variable</th><th>Model 1</th><th>Model 2</th></tr>
<tr><td>Sex male</td><td>0.557***<br>(0.043)</td><td>0.570***<br>(0.057)</td></tr>
<tr><td>Scale (GEM)</td><td>0.142***<br>(0.037)</td><td>0.189***<br>(0.047)</td></tr>
<tr><td>Scale (GINI)</td><td>0.022<br>(0.026)</td><td>0.027<br>(0.029)</td></tr>
</table>"""

ROWSPAN_OUT = """<table>
<tr><th>Variable</th><th>Model 1</th><th>Model 2</th></tr>
<tr><td rowspan="2">Sex male</td><td>0.557***</td><td>0.570***</td></tr>
<tr><td>(0.043)</td><td>(0.057)</td></tr>
<tr><td rowspan="2">Scale (GEM)</td><td>0.142***</td><td>0.189***</td></tr>
<tr><td>(0.037)</td><td>(0.047)</td></tr>
<tr><td rowspan="2">Scale (GINI)</td><td>0.022</td><td>0.027</td></tr>
<tr><td>(0.026)</td><td>(0.029)</td></tr>
</table>"""


def test_allow_merged_sub_rows_accepts_output_rowspan_subrows_against_stacked_ref() -> None:
    assert score_table_next(STACKED_REF, ROWSPAN_OUT).score < 0.5
    res = score_table_next(STACKED_REF, ROWSPAN_OUT, allow_merged_sub_rows=True)
    assert res.score == pytest.approx(1.0)
    assert res.events.critical == 0 and res.events.major == 0


def test_allow_merged_sub_rows_reverse_still_penalizes_wrong_number() -> None:
    bad = ROWSPAN_OUT.replace("(0.043)", "(0.099)")
    res = score_table_next(STACKED_REF, bad, allow_merged_sub_rows=True)
    assert res.score <= 0.9
