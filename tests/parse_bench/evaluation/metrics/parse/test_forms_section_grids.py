"""Printed row codes and ordinal records must retain their own amounts."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_sparse_record_rules_keep_the_table_row_when_a_middle_column_is_unscored() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"Part A — record {row} — {field}", "value_type": "text", "value": amount}
            for row, field, amount in [(1, "Net", "341"), (2, "Person", ""), (2, "Net", ""), (2, "Fee", "582")]
        ]
    )
    assert ref
    md = "## Part A\n\n| Person | Net | Fee |\n|---|---|---|\n| A | 341 | 918 |\n| | | 582 |"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("| | | 582 |", "| | 582 | |")).score < 1
    assert score_forms(ref, md.replace("| A | 341 | 918 |", "")).score < 1
    assert score_forms(ref, md + "\n\n" + md).score < 1
    assert score_forms(ref, md.replace("Part A", "Part B")).score < 1


def test_numbered_amount_headers_and_percentage_each_belong_to_their_coded_row() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": f"{code} col. {col} — Stock — {name} — {rate}%",
                "value_type": "text",
                "value": amount,
            }
            for code, col, name, rate, amount in [
                ("AA2", 1, "Net", "4", "920"),
                ("AA2", 2, "Fee", "4", "37"),
                ("AA3", 2, "Fee", "6,5", ""),
            ]
        ]
    )
    assert ref
    md = (
        "| | | 1 Net | % | 2 Fee |\n|---|---|---|---|---|\n"
        "| AA2 | Stock | 920 | 4 | 37 |\n| AA3 | Stock | [___] | 6,5 | [___] ,00 |"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("920 | 4 | 37", "37 | 4 | 920")).score < 1
    assert score_forms(ref, md.replace("[___] ,00", "0 ,00")).score < 1
    assert score_forms(ref, md.replace("6,5", "65")).score < 1
    assert score_forms(ref, md + "\n| AA2 | | 920 | 4 | 96 |").score < 1
    assert score_forms(ref, md.replace("2 Fee", "1 Fee")).score < 1
