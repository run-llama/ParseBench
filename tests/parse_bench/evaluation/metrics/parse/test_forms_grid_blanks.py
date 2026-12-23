"""Printed row codes and explicit placeholders in flattened amount columns."""

import pytest

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_reversed_header_and_reused_code_keep_distinct_blank_slots() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"{line}. Income 120 — {owner}", "value_type": "text", "value": val}
            for line, owner, val in [
                (1, "Local", None),
                (1, "Federal", "120"),
                (2, "Local", "200"),
                (2, "Federal", None),
            ]
        ]
    )
    assert ref
    output = "Federal USD | Local USD\n1. Income from line 2 120 120 [___]\n2. Income from line 1 120 [___] 200"
    assert score_forms(ref, output).score == 1
    wrong = score_forms(ref, output.replace("[___]", "998", 1))
    assert [(e.item, e.kind) for e in wrong.events] == [(0, "invented value")]
    assert score_forms(ref, output.replace("120 [___]", "[___] 120")).score < 1


@pytest.mark.parametrize(
    "line",
    [
        "Income 120 [___]",
        "Income 120 [___] [___]\nIncome 120 300 [___]",
        "Other 120 [___] [___]",
        "Income 121 [___] [___]",
    ],
)
def test_missing_or_ambiguous_column_does_not_count_as_an_explicit_blank(line: str) -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"120 Income — {owner}", "value_type": "text", "value": None}
            for owner in ("Local", "State")
        ]
    )
    assert ref
    header = "Local USD | State USD\n"
    assert score_forms(ref, header + "Income 120 – [___] – [___]").score == 1
    assert score_forms(ref, header + line).score < 1


def test_coded_columns_stop_at_new_header_and_reject_unrelated_prefixes() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"120 Income — {owner}", "value_type": "text", "value": value}
            for owner, value in [("Local", "123"), ("State", "456")]
        ]
    )
    assert ref
    header = "Local USD | State USD\n"
    row = "Income 120 123 456"
    assert score_forms(ref, header + row).score == 1
    assert score_forms(ref, header + "Other USD | Retired USD\n" + row).score < 1
    assert score_forms(ref, header + "Excluded " + row).score < 1
    assert score_forms(ref, header + "Income 900 120 123 456").score < 1
