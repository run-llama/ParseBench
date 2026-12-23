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
