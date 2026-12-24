"""A printed IBAN prefix is not an entered account number."""

import pytest

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms
from parse_bench.test_cases.parse_rule_schemas import ParseFormFieldRule


@pytest.mark.parametrize("written", ["", "DE", "D E", "DE123", "123", "FR", "DE DE"])
def test_blank_prefix_accepts_print_but_rejects_invented_account(written: str) -> None:
    rule = ParseFormFieldRule.model_validate(
        {"type": "form_field", "label": "30 IBAN", "value": "", "printed_value_prefix": "DE"}
    )
    ref = reference_from_rules([rule])
    assert ref is not None
    result = score_forms(ref, f"30 IBAN: {written}")
    assert (result.score == 1) == (written in {"", "DE", "D E"})


def test_unannotated_blank_still_rejects_printed_looking_value() -> None:
    ref = reference_from_rules([{"type": "form_field", "label": "IBAN", "value": ""}])
    assert ref is not None
    assert score_forms(ref, "IBAN: DE").score < 1


@pytest.mark.parametrize("expected,written,passes", [("", "U S", True), ("", "US42", False), ("42", "US", False)])
def test_prefix_is_generic_and_does_not_replace_a_filled_answer(expected: str, written: str, passes: bool) -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "Account", "value": expected, "printed_value_prefix": "US"}]
    )
    assert ref is not None
    assert (score_forms(ref, f"Account: {written}").score == 1) == passes


@pytest.mark.parametrize("output", ["30 IBAN: DE\n123", "|30 IBAN|DE<br>123|\n|---|---|"])
def test_printed_prefix_cannot_hide_invented_digits_on_next_line(output: str) -> None:
    ref = reference_from_rules([{"type": "form_field", "label": "30 IBAN", "value": "", "printed_value_prefix": "DE"}])
    assert ref is not None
    assert score_forms(ref, output).score < 1


def test_prefix_continuation_stops_at_another_fields_caption() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "30 IBAN", "value": "", "printed_value_prefix": "DE"},
            {"type": "form_field", "label": "31 Amount", "value": "123"},
        ]
    )
    assert ref is not None
    assert score_forms(ref, "30 IBAN: DE\n31 Amount: 123").score == 1


def test_printed_instruction_before_address_cannot_hide_extra_or_missing_text() -> None:
    hint = "Use the street address only."
    rule = {"type": "form_field", "label": "Address", "value": "3 Pine Lane", "printed_value_prefix": hint}
    ref = reference_from_rules([rule])
    assert ref is not None
    line = f"Address **{hint}** "
    assert score_forms(ref, line + "3 Pine Lane").score == 1
    assert score_forms(ref, "Address 3 Pine Lane").score == 1
    for bad in ("", "4 Pine Lane", "3 Pine Lane Apt 8", "Incorrect 3 Pine Lane"):
        assert score_forms(ref, line + bad).score < 1


def test_colspan_padding_cannot_hide_a_value_after_a_printed_example() -> None:
    hint = "For example: house number, street, city, region, postal code and country"
    ref = reference_from_rules([{"type": "form_field", "label": "Address", "value": "", "printed_value_prefix": hint}])
    assert ref is not None
    row = f'<table><tr><td colspan="3">Address: {hint}{{}}</td></tr></table>'
    assert score_forms(ref, row.format("")).score == 1
    assert score_forms(ref, row.format(" Marina")).score < 1
    assert score_forms(ref, row.format(" 23")).score < 1


def test_merged_caption_can_contain_an_unentered_instruction() -> None:
    ref = reference_from_rules([{"type": "form_field", "label": "Former address", "value": ""}])
    assert ref
    instructions = (
        "If you lived outside the country, please read the attached instructions before completing this section."
    )
    html = f'<table><tr><td colspan="3">Former address: {instructions}</td></tr></table>'
    assert score_forms(ref, html).score == 1


def test_typeset_quotes_in_an_instruction_cannot_hide_a_contradictory_entry() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": "18 Contact name",
                "value": "",
                "printed_value_prefix": "If it’s different from the ‘owner’",
            }
        ]
    )
    assert ref
    line = "18 Contact name If it's different from the 'owner' [___]"
    assert score_forms(ref, line).score == 1
    assert score_forms(ref, "18 Contact name: [___]").score == 1
    for extra in (" Kim", "\nKim", "\n18 Contact name: Kim"):
        assert score_forms(ref, line + extra).score < 1


def test_detached_question_number_and_note_cannot_absorb_the_answer_row() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": "18 Contact name",
                "value": "",
                "printed_value_prefix": "If different from box 7",
            }
        ]
    )
    assert ref
    output = "<table><tr><td>18</td><td>Contact name<br>If different from box 7</td></tr><tr><td></td></tr></table>"
    assert score_forms(ref, output).score == 1
    assert score_forms(ref, output.replace("<td></td>", "<td>Alex</td>")).score < 1


def test_detached_note_does_not_hide_entries_in_later_ruled_lines() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": "18 Contact name",
                "value": "",
                "printed_value_prefix": "If different from box 7",
            }
        ]
    )
    assert ref
    output = "18 Contact name\nIf different from box 7\n<empty>\n<empty>\n<empty>"
    assert score_forms(ref, output).score == 1
    assert score_forms(ref, output.replace("<empty>\n<empty>", "<empty>\nAlex")).score < 1
