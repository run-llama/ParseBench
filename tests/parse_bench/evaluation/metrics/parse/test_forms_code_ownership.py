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


def test_row_and_field_codes_do_not_need_an_unprinted_separator() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "5 123 Salary", "value": "57"},
            {"type": "form_field", "label": "6 124 Pension", "value": ""},
        ]
    )
    assert ref
    md = "**5** Salary\n123: 57\n**6** Pension\n124: [___]"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("124: [___]", "124: 57")).score < 1
    assert score_forms(ref, md.replace("123:", "124:")).score < 1
    assert score_forms(ref, md.replace("**5**", "**7**")).score < 1
    assert score_forms(ref, md.replace("123: 57", "123: 57\n123: 26")).score < 1


def test_numbered_context_preserves_lettered_answers_after_a_shared_subheading() -> None:
    part = "Part 7. Additional information"
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": [part, "3.A. Page"], "value": "4"},
            {"type": "form_field", "label": ["Additional information", "B. Section"], "value": "7"},
            {"type": "form_field", "label": [part, "3.C. Entry"], "value": "5"},
            {"type": "form_field", "label": [part, "4.A. Page"], "value": "2"},
            {"type": "form_field", "label": [part, "4.C. Entry"], "value": "1"},
        ]
    )
    assert ref
    md = f"## {part}\n**3.**\nA. Page: 4\nB. Section: 7\nC. Entry: 5\n**4.**\nA. Page: 2\nC. Entry: 1"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("C. Entry: 5", "C. Entry: 1")).score < 1
    assert score_forms(ref, md.replace("C. Entry: 5\n", "")).score < 1
    assert score_forms(ref, md.replace("**3.**", "**4.**")).score < 1


def test_leading_codes_keep_distinct_answers_after_their_captions() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": ["Business income", "3AX"], "value": ""},
            {"type": "form_field", "label": ["Business income", "3BY"], "value": "450"},
            {"type": "form_field", "label": ["Applicant details", "Occupation : J5"], "value": "Architect"},
        ]
    )
    assert ref
    text = "3AX Business income: ___\n3BY Business income: 450\n## 2 Applicant details\n\n**J5** Occupation: Architect"
    assert score_forms(ref, text).score == 1
    for wrong in (
        text.replace("450", "990"),
        text.replace("___", "450"),
        text.replace("Architect", "Teacher"),
        text.replace("Applicant details", "Partner details"),
        text + "\n3AX Business income: 250",
    ):
        assert score_forms(ref, wrong).score < 1


def test_printed_code_after_its_caption_does_not_consume_the_amount() -> None:
    caption = "Monthly rent including local utilities and service charges (excluding deposits)"
    ref = reference_from_rules([{"type": "form_field", "label": f"R40 {caption} :", "value": "756"}])
    assert ref
    ref.page_text = f"{caption} : R40 $"
    line = f"{caption} : R40 7 5 6"
    assert score_forms(ref, line).score == 1
    for wrong in (
        line.replace("7 5 6", "7 6 5"),
        line.replace("7 5 6", ""),
        line.replace("R40", "R41"),
        line + f"\n{caption} : R40 8 0 0",
        line + f"\nR40 {caption} : 800",
        line + f"\n{caption} : 800",
    ):
        assert score_forms(ref, wrong).score < 1, wrong


def test_two_codes_around_a_shared_caption_keep_separate_answers() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": ["Taxable awards", "4AQ"], "value": "3 762"},
            {"type": "form_field", "label": ["Taxable awards", "4BQ"], "value": ""},
        ]
    )
    assert ref
    text = "**4AQ** Taxable awards: 3 762 **4BQ** [___]"
    assert score_forms(ref, text).score == 1
    assert {e.item for e in score_forms(ref, text.replace("3 762", "7 623")).events} == {1}
    assert {e.item for e in score_forms(ref, text.replace("[___]", "5")).events} == {2}
    assert {e.item for e in score_forms(ref, text + "\n4BQ: 198").events} == {2}
    for wrong in (
        text.replace("3 762", "[___]").replace("4BQ** [___]", "4BQ** 3 762"),
        text.replace("4BQ", "4CQ"),
        text.replace("4BQ", "4AQ"),
        text + "\n4AQ Taxable awards: 198",
    ):
        assert score_forms(ref, wrong).score < 1
