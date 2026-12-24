"""Section and column headings identify unnumbered data rows."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_ordinal_rows_keep_blank_year_and_marks_under_distinct_thresholds() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"3. Member {row} — {title}", "value_type": kind, "value": value}
            for row in (1, 2)
            for title, kind, value in [
                ("Start year", "text", "2020" if row == 1 else ""),
                ("Credit: At least 10 but below 20", "checkbox", row == 2),
                ("Credit: At least 20", "checkbox", False),
            ]
        ]
    )
    assert ref
    md = (
        "## 3. Members\n<table>"
        '<tr><th rowspan="2">Start year (1)</th><th colspan="2">Credit</th></tr>'
        "<tr><th>At least 20</th><th>At least 10 but below 20</th></tr>"
        "<tr><td>2020</td><td>[ ]</td><td>[ ]</td></tr>"
        "<tr><td></td><td>[ ]</td><td>[x]</td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("<td></td>", "<td>2020</td>")).score < 1
    assert score_forms(ref, md.replace("[ ]</td><td>[x]", "[x]</td><td>[ ]")).score < 1
    assert score_forms(ref, md.replace("[ ]", "", 1)).score < 1
    assert score_forms(ref, md.replace("At least 20", "At least 30")).score < 1
    assert score_forms(ref, md.replace("3.", "4.")).score < 1
    assert score_forms(ref, md + "\n" + md).score < 1
