"""Printed field codes between a caption and its answer."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_repeated_caption_keeps_blank_and_amount_with_their_codes() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "2AL Income", "value_type": "text", "value": ""},
            {"type": "form_field", "label": "2AM Income", "value_type": "text", "value": "7 892"},
        ]
    )
    assert ref
    md = "Income **2AL** [___]\nIncome *after deductions* 2AM 7 892"
    assert score_forms(ref, md).score == 1
    swapped = "Income **2AL** 7 892\nIncome *after deductions* 2AM [___]"
    assert {e.item for e in score_forms(ref, swapped).events if e.charged} == {0, 1}
    assert score_forms(ref, md.replace("[___]", "")).score < 1
    assert score_forms(ref, md + "\nIncome 2AL: 435").score < 1


def test_year_and_shared_heading_must_match_the_printed_code() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "2AL — Annual income (2021)", "value_type": "text", "value": ""},
            {"type": "form_field", "label": ["2AM", "Annual income (2022)"], "value_type": "text", "value": "800"},
        ]
    )
    assert ref
    md = "Annual income:\n2021 **2AL** [___]\n2022 **2AM** 800"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("2022", "2023")).score < 1
    assert score_forms(ref, md.replace("2022", "Expenses:\n2022")).score < 1
    dated = "Annual income (2021):\n2023 **2AL** [___]\nAnnual income (2022):\n2022 **2AM** 800"
    assert score_forms(ref, dated).score < 1


def test_reporting_year_in_caption_can_differ_from_individual_source_years() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"{code} — Losses carried into 2026", "value_type": "text", "value": value}
            for code, value in (("2AL", ""), ("2AM", "800"))
        ]
    )
    assert ref
    md = "Losses carried into 2026, from year:\n2021 **2AL** [___]\n2022 **2AM** 800"
    assert score_forms(ref, md).score == 1
