"""Printed total references separate row labels from entered amounts."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_total_letter_is_not_the_amount_and_requires_its_own_caption() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "3.4 Transport costs (Total T)", "value_type": "text", "value": "0.00"},
            {"type": "form_field", "label": "Office costs (Total N)", "value_type": "text", "value": "12.50"},
        ]
    )
    assert ref
    md = (
        "## 3.4 Expenses\n| Description | Reference | Value |\n"
        "| Office costs | N | 12.50 |\n| Transport costs | T | 0.00 |"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("costs | ", "costs ")).score == 1
    assert score_forms(ref, md.replace("costs | ", "costs | | ")).score == 1
    assert score_forms(ref, md.replace("0.00", "12.50")).score < 1
    assert score_forms(ref, md.replace("0.00", "[___]")).score < 1
    assert score_forms(ref, md.replace("12.50", "-12.50")).score < 1
    assert score_forms(ref, md.replace("Office costs", "Rental costs")).score < 1
    assert score_forms(ref, md.replace(" N ", " T ")).score < 1
    assert score_forms(ref, md.replace("3.4", "3.5")).score < 1
    assert score_forms(ref, md + "\n| Office costs | N | 1.50 |").score < 1


def test_collapsed_total_rows_keep_caption_and_reference_attached_to_their_own_amount() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "Rental income (Total R)", "value": "0.00"},
            {"type": "form_field", "label": "Other income (Total P)", "value": "500.00"},
        ]
    )
    assert ref
    table = "| Income | Ref | Amount | | --- | --- | --- | | Rental income | R | 0.00 | | Other income | P | 500.00 |"
    assert score_forms(ref, table).score == 1
    for wrong in ("1.00", "[___]", "0.00 10", "0.00 | | Rental income | R | 0.00"):
        assert [e.item for e in score_forms(ref, table.replace(" 0.00 ", f" {wrong} ")).events if e.charged] == [0]
    assert score_forms(ref, table.replace("| P |", "| R |")).score < 1
    assert score_forms(ref, table.replace(" | | ", " | extra | ", 1)).score < 1
