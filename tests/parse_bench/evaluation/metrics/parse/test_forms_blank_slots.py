"""Printed row numbers and field codes in flattened forms."""

import pytest

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_reordered_codes_preserve_each_value_and_blank_within_a_row() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"5 Box {code} Income {owner}", "value_type": "text", "value": val}
            for code, owner, val in [("120", "local", None), ("121", "federal", "400")]
        ]
    )
    assert ref
    header = "**5** Income from wages\n"
    assert score_forms(ref, header + "121 USD: 400\n120 USD: [___] ,–").score == 1
    swapped = score_forms(ref, header + "121 USD: [___]\n120 USD: 400")
    assert {e.item for e in swapped.events if e.charged} == {0, 1}
    wrong = score_forms(ref, header + "121 USD: 400\n120 USD: 36")
    assert any(e.item == 0 and e.kind == "invented value" for e in wrong.events)


@pytest.mark.parametrize("line", ["120:", "120: [___]\n120: 40", "119: [___]", "6 Expenses\n120: [___]"])
def test_missing_duplicate_or_displaced_slot_cannot_supply_a_blank(line: str) -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"5 ID {code} Income", "value_type": "text", "value": None}
            for code in ("120", "121")
        ]
    )
    assert ref
    prefix = "5 Income\n121 [___] ,–\n"
    assert score_forms(ref, prefix + "120 [___] ,–").score == 1
    assert any(e.item == 0 and e.charged for e in score_forms(ref, prefix + line).events)


def test_numbered_owners_must_be_printed_before_their_coded_row() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"7 Box {code} {n}. Owner", "value_type": "text", "value": None}
            for n, code in enumerate(("302", "312"), 1)
        ]
    )
    assert ref
    row = "**7** First month\n302 Month: [___]\n312 Month: [___]"
    assert score_forms(ref, "1. Owner\n2. Owner\n" + row).score == 1
    assert score_forms(ref, "1. Owner\n" + row + "\n2. Owner").score < 1


def test_one_flattened_row_keeps_inline_caption_readings_on_other_rows() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "5 ID 120 Income", "value_type": "text", "value": "450"},
            {"type": "form_field", "label": "6 ID 130 Expense", "value_type": "text", "value": None},
        ]
    )
    assert ref
    output = "5 ID 120 Income: 450\n6 Expense\n130: [___]"
    assert score_forms(ref, output).score == 1
    assert score_forms(ref, output.replace("450", "570")).score < 1
