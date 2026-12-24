"""Representation changes must preserve field ownership and reject wrong answers."""

from typing import Any

import pytest

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def field(label: str | list[str], value: str | bool, kind: str = "text") -> dict[str, Any]:
    return {"type": "form_field", "label": label, "value": value, "value_type": kind}


def test_flat_checkbox_labels_match_structured_labels_and_reject_flipped_ticks() -> None:
    question = "Part 9. 18. Have you EVER applied for any kind of relief or protection from removal?"
    output = (
        "18. Have you EVER applied for any kind of relief or protection from removal, exclusion, or deportation? "
        "[ ] Yes [x] No"
    )
    flat = [field(f"{question} — {option}", state, "checkbox") for option, state in [("Yes", False), ("No", True)]]
    structured = [field([question, option], state, "checkbox") for option, state in [("Yes", False), ("No", True)]]
    for rules in (flat, structured):
        ref = reference_from_rules(rules)
        assert ref is not None
        assert score_forms(ref, output).score == 1
        bad = score_forms(ref, output.replace("[ ] Yes [x] No", "[x] Yes [ ] No"))
        assert sum(e.charged and e.kind == "box state flipped" for e in bad.events) == 2


@pytest.mark.parametrize("reverse", [False, True])
def test_split_printed_id_matches_after_gt_reordering_without_losing_id(reverse: bool) -> None:
    rules = [field("14a HARTA PADA AKHIR TAHUN PAJAK", "1.155.250.000"), field("Signature name", "TRI YOLANDA")]
    if reverse:
        rules.reverse()
    ref = reference_from_rules(rules)
    assert ref is not None
    output = "14 a HARTA PADA AKHIR TAHUN PAJAK: 1.155.250.000\nSignature name: TRI YOLANDA"
    assert score_forms(ref, output).score == 1
    wrong = output.replace("1.155.250.000", "1.155.250.001")
    assert any(e.charged and e.cls in ("major", "critical") for e in score_forms(ref, wrong).events)


def table(plus: str, minus: str, row_id: str = "910") -> str:
    return (
        "<table><tr><th>Rubrique</th><th>Plus-value</th><th>Moins-value</th></tr>"
        f"<tr><td>{row_id} Expiration des reports d’imposition : <i>2074-I &gt; lignes 550 et 570</i></td>"
        f"<td>{plus}</td><td>{minus}</td></tr></table>"
    )


@pytest.mark.parametrize("structured", [False, True])
def test_rule_table_reads_empty_cell_not_printed_instructions(structured: bool) -> None:
    row = "910 Expiration des reports d'imposition (2074-I)"
    label = [row, "Plus-value"] if structured else f"{row} — Plus-value"
    ref = reference_from_rules([field(label, "")])
    assert ref is not None
    assert score_forms(ref, table("", "")).score == 1
    assert any(e.charged and e.kind == "invented value" for e in score_forms(ref, table("999", "")).events)


def test_rule_table_swapped_values_and_wrong_row_ids_remain_errors() -> None:
    row = "910 Expiration des reports d'imposition (2074-I)"
    ref = reference_from_rules([field([row, "Plus-value"], "7048"), field([row, "Moins-value"], "1963")])
    assert ref is not None
    assert score_forms(ref, table("7048", "1963")).score == 1
    swapped = score_forms(ref, table("1963", "7048"))
    assert sum(e.charged and e.cls in ("major", "critical") for e in swapped.events) >= 2
    assert score_forms(ref, table("7048", "1963", "911")).score < 1


def test_ambiguous_duplicate_tables_do_not_get_resolved_using_expected_values() -> None:
    ref = reference_from_rules([field(["910 Expiration des reports d'imposition (2074-I)", "Plus-value"], "7048")])
    assert ref is not None
    # The candidate with the correct value is deliberately second: it cannot identify the intended table.
    assert score_forms(ref, table("1963", "") + table("7048", "")).score < 1


def test_rule_table_separate_id_column_keeps_value_ownership() -> None:
    row = "910 Expiration des reports d'imposition (2074-I)"
    ref = reference_from_rules([field([row, "Plus-value"], "7048"), field([row, "Moins-value"], "1963")])
    assert ref is not None
    output = table("7048", "1963").replace("<th>Rubrique</th>", "<th>ID</th><th>Rubrique</th>")
    output = output.replace("<td>910 Expiration", "<td>910</td><td>Expiration")
    assert score_forms(ref, output).score == 1
    swapped = output.replace("7048", "TEMP").replace("1963", "7048").replace("TEMP", "1963")
    assert sum(e.charged and e.cls in ("major", "critical") for e in score_forms(ref, swapped).events) >= 2


def test_sparse_flat_option_does_not_borrow_an_adjacent_questions_tick() -> None:
    rules = [
        field("Family situation — No", False, "checkbox"),
        field("Do you agree? — Yes", True, "checkbox"),
        field("Do you agree? — No", False, "checkbox"),
    ]
    ref = reference_from_rules(rules)
    assert ref is not None
    result = score_forms(ref, "Do you agree? [x] Yes [ ] No")
    sparse = [e for e in result.events if e.label == "Family situation — No" and e.charged]
    assert sparse and all(e.kind != "box state flipped" for e in sparse)


@pytest.mark.parametrize("reverse", [False, True])
def test_unique_fuzzy_caption_keeps_its_slot_when_gt_order_changes(reverse: bool) -> None:
    rules = [field("Annual employee pension contribution", "1234"), field("Contact telephone number", "5678")]
    if reverse:
        rules.reverse()
    ref = reference_from_rules(rules)
    assert ref is not None
    output = "Annual employee pension contributlon: 1234\nContact telephone number: 5678"
    assert score_forms(ref, output).score == 1
    swapped = output.replace("1234", "TMP").replace("5678", "1234").replace("TMP", "5678")
    assert sum(e.charged and e.cls in ("major", "critical") for e in score_forms(ref, swapped).events) >= 2


@pytest.mark.parametrize("caption", ["18. Relief application", "Relief application"])
def test_section_prefix_can_be_context_for_unique_caption(caption: str) -> None:
    ref = reference_from_rules([field("Part 9. 18. Relief application", "Pending")])
    assert ref is not None
    assert score_forms(ref, f"{caption}: Pending").score == 1
    assert score_forms(ref, f"{caption}: Rejected").score < 1


def test_prefix_relaxation_does_not_erase_a_conflicting_printed_id() -> None:
    ref = reference_from_rules([field("Part 9. 18. Relief application", "Pending")])
    assert ref is not None
    assert score_forms(ref, "19. Relief application: Pending").score < 1


def test_repeated_caption_does_not_gain_unscoped_prefix_alias() -> None:
    ref = reference_from_rules([field("Part 1. 7. Name", "Alice"), field("Part 2. 7. Name", "Bob")])
    assert ref is not None
    assert score_forms(ref, "Name: Alice\nName: Bob").score < 1


def test_fuzzy_caption_cannot_steal_a_similar_fields_value() -> None:
    ref = reference_from_rules(
        [
            field("Annual employer pension contribution", "5678"),
            field("Annual employee pension contribution", "1234"),
        ]
    )
    assert ref is not None
    output = "Annual employee pension contribution: 1234"
    result = score_forms(ref, output)
    assert result.score < 1
    assert any(e.charged and e.label == "Annual employer pension contribution" for e in result.events)


def test_prefixed_question_in_table_does_not_block_neighbouring_checkbox_groups() -> None:
    labels = ["First supporting evidence", "Second supporting evidence", "J c Third supporting evidence"]
    rules = [
        field([question, option], state == (option == "No"), "checkbox")
        for question, state in zip(labels, [True, True, False], strict=True)
        for option in ["Yes", "No"]
    ]
    ref = reference_from_rules(rules)
    assert ref is not None
    output = (
        "<table>"
        + "".join(
            f"<tr><td>{code}</td><td>{question}</td><td>{no} No</td><td>{yes} Yes</td></tr>"
            for code, question, no, yes in [
                ("a", labels[0], "[x]", "[ ]"),
                ("b", labels[1], "[x]", "[ ]"),
                ("c", "Third supporting evidence", "[ ]", "[x]"),
            ]
        )
        + "</table>"
    )
    assert score_forms(ref, output).score == 1
    wrong = output.replace("[ ] No</td><td>[x] Yes", "[x] No</td><td>[ ] Yes")
    assert sum(e.charged and e.kind == "box state flipped" for e in score_forms(ref, wrong).events) == 2


def test_checkbox_column_headers_bind_each_tick_to_its_numbered_question_row() -> None:
    rules = [
        field([question, option], state == (option == "Yes"), "checkbox")
        for question, state in [
            ("Part 9. 18. Have you applied for relief?", False),
            ("Part 9. 19. Have you complied with the requirement?", True),
        ]
        for option in ["Yes", "No"]
    ]
    ref = reference_from_rules(rules)
    assert ref is not None
    output = (
        "<table><tr><th>Item</th><th>Question</th><th>Yes</th><th>No</th></tr>"
        "<tr><td>19.</td><td>Have you complied with the requirement?</td><td>[x]</td><td>[ ]</td></tr>"
        "<tr><td>18.</td><td>Have you applied for relief?</td><td>[ ]</td><td>[x]</td></tr></table>"
    )
    assert score_forms(ref, output).score == 1
    wrong = output.replace("<td>[ ]</td><td>[x]</td>", "<td>[x]</td><td>[ ]</td>")
    assert sum(e.charged and e.kind == "box state flipped" for e in score_forms(ref, wrong).events) == 2


def test_spanning_column_header_does_not_turn_printed_tax_code_into_answer() -> None:
    ref = reference_from_rules([field(["254 Maintenance payments", "State tax"], "")])
    assert ref is not None
    output = (
        '<table><tr><th>Deduction</th><th colspan="2">State tax</th></tr>'
        "<tr><td>13.1 Maintenance payments</td><td>254</td><td></td></tr></table>"
    )
    result = score_forms(ref, output)
    assert not any(e.charged and e.kind == "field row id mismatch" for e in result.events)


def test_lettered_subrow_does_not_conflict_with_parent_question_number() -> None:
    ref = reference_from_rules([field(["14 - (a) Current year loss claim", "Self"], "")])
    assert ref is not None
    output = (
        "14. Loss claims\n<table><tr><th>Claim</th><th>Self</th></tr>"
        "<tr><td>(a) Current year loss claim</td><td></td></tr></table>"
    )
    assert not any(e.charged and e.kind == "field row id mismatch" for e in score_forms(ref, output).events)


def test_repeated_inline_table_headers_keep_each_parent_name_with_its_row() -> None:
    rules = [
        field([f"{number} Parent name at birth", column], value)
        for number, given, family in [(4, "Alex", "Brown"), (5, "Maria", "Jones")]
        for column, value in [("Given names", given), ("Family name", family)]
    ]
    ref = reference_from_rules(rules)
    assert ref is not None
    output = (
        "<table>"
        + "".join(
            f"<tr><td>{number}</td><td>Parent name at birth</td><td>Given names</td><td>Family name</td></tr>"
            f"<tr><td></td><td></td><td>{given}</td><td>{family}</td></tr>"
            for number, given, family in [(4, "Alex", "Brown"), (5, "Maria", "Jones")]
        )
        + "</table>"
    )
    assert score_forms(ref, output).score == 1
    swapped = output.replace("Alex", "TEMP").replace("Maria", "Alex").replace("TEMP", "Maria")
    assert sum(e.charged and e.cls in ("major", "critical") for e in score_forms(ref, swapped).events) == 2


def test_recovered_caption_keeps_relocated_code_outside_bracketed_value() -> None:
    ref = reference_from_rules([field("F3 Name of landlord shown on receipt", "Cedar Homes")])
    assert ref is not None
    output = "Name of landlord shown on receipt: F3 [ Cedar Homes ]"
    assert score_forms(ref, output).score == 1
    wrong = output.replace("Cedar Homes", "Maple Homes")
    assert any(e.charged and e.cls in ("major", "critical") for e in score_forms(ref, wrong).events)


def test_prefix_alias_does_not_reinterpret_unmarked_printed_code_as_amount() -> None:
    ref = reference_from_rules([field("Signature name", "Alex"), field("1 Amount withheld by employer", "")])
    assert ref is not None
    result = score_forms(ref, "Amount withheld by employer: 1 <empty>,00\nSignature name: Alex")
    assert not any(e.charged and e.kind == "invented value" for e in result.events)


def test_side_by_side_parent_headers_do_not_borrow_the_other_family_name() -> None:
    rules = [
        field([f"{number} Parent name at birth", column], value)
        for number, given, family in [(4, "Alex", "Brown"), (5, "Maria", "Jones")]
        for column, value in [("Given names", given), ("Family name", family)]
    ]
    ref = reference_from_rules(rules)
    assert ref is not None
    output = (
        '<table><tr><td rowspan="2">4</td><td rowspan="2">Parent name at birth</td>'
        '<td>Given names</td><td colspan="2">Family name</td>'
        '<td rowspan="2">5</td><td rowspan="2">Parent name at birth</td>'
        "<td>Given names</td><td>Family name</td></tr>"
        '<tr><td>Alex</td><td colspan="2">Brown</td><td>Maria</td><td>Jones</td></tr></table>'
    )
    assert score_forms(ref, output).score == 1
    swapped = output.replace("Brown", "TEMP").replace("Jones", "Brown").replace("TEMP", "Jones")
    assert sum(e.charged and e.cls in ("major", "critical") for e in score_forms(ref, swapped).events) == 2


def test_unmarked_relocated_codes_do_not_make_intact_captions_garbled() -> None:
    ref = reference_from_rules(
        [
            field("17 Number of days near shore", ""),
            field("36 Number of days offshore", ""),
            field("76 Basis for gift tax reduction", "10 594"),
        ]
    )
    assert ref is not None
    output = "Number of days near shore: 17\nNumber of days offshore: 36\nBasis for gift tax reduction: 76 10 594"
    result = score_forms(ref, output)
    assert not any(e.charged and e.kind == "caption garbled" for e in result.events)
    wrong = score_forms(ref, output.replace("10 594", "99 999"))
    assert any(e.charged and e.cls in ("major", "critical") and e.expected == "10 594" for e in wrong.events)


def test_short_section_caption_does_not_turn_unidentified_box_codes_into_answer() -> None:
    ref = reference_from_rules([field("Signature name", "Alex"), field("02 Prefix", "")])
    assert ref is not None
    result = score_forms(ref, "Prefix: 3 | 4\nSignature name: Alex")
    assert not any(e.charged and e.kind == "invented value" for e in result.events)


def test_indexed_table_checkbox_rules_keep_shared_header_and_row_ownership() -> None:
    question = "Was a benefit received from that country?"
    rules = [
        field(f"B1 table row {row} — {question} — {option}", selected == option, "checkbox")
        for row, selected in [(1, "No"), (2, "Yes")]
        for option in ["Yes", "No"]
    ]
    ref = reference_from_rules(rules)
    assert ref is not None
    output = (
        '<table><tr><th rowspan="2">Country</th>'
        f'<th colspan="2">{question}</th></tr><tr><th>Yes</th><th>No</th></tr>'
        "<tr><td>2.</td><td>[x]</td><td>[ ]</td></tr>"
        "<tr><td>1.</td><td>[ ]</td><td>[x]</td></tr></table>"
    )
    assert score_forms(ref, output).score == 1
    swapped = output.replace("2.</td>", "TEMP</td>").replace("1.</td>", "2.</td>").replace("TEMP</td>", "1.</td>")
    assert sum(e.charged and e.kind == "box state flipped" for e in score_forms(ref, swapped).events) == 4
    duplicate = output + output
    assert score_forms(ref, duplicate).score < 1


def test_table_row_can_inherit_its_number_from_an_immediate_section_heading() -> None:
    ref = reference_from_rules(
        [
            field(["70 Dividends and fees", "Country"], "Germany"),
            field(["70 Capital gains", "Country"], "Canada"),
        ]
    )
    assert ref is not None
    output = (
        "### 70 Investment income\n<table><tr><th>Income</th><th>Country</th></tr>"
        "<tr><td>Dividends and fees</td><td>Germany</td></tr>"
        "<tr><td>Capital gains</td><td>Canada</td></tr></table>"
    )
    assert score_forms(ref, output).score == 1
    swapped = output.replace("Germany", "TEMP").replace("Canada", "Germany").replace("TEMP", "Canada")
    assert sum(e.charged and e.cls in ("major", "critical") for e in score_forms(ref, swapped).events) == 2
    wrong = output.replace("Canada", "France") + output.replace("### 70", "### 71")
    assert any(
        e.charged and e.cls in ("major", "critical") and e.expected == "Canada" for e in score_forms(ref, wrong).events
    )


def test_printed_code_before_empty_cents_does_not_hide_a_real_amount() -> None:
    ref = reference_from_rules([field("1 Amount withheld by employer", "")])
    assert ref is not None
    assert score_forms(ref, "Amount withheld by employer: 1 <empty>,00").score == 1
    for value in ["1,00", "999,00"]:
        assert any(
            e.charged and e.kind == "invented value"
            for e in score_forms(ref, f"Amount withheld by employer: {value}").events
        )


@pytest.mark.parametrize("value_lines", ["2: 694,00", "2\n694\n,00"])
def test_numbered_subfield_value_is_not_blocked_by_an_intervening_caption(value_lines: str) -> None:
    ref = reference_from_rules(
        [
            field("1 Of which deferred tax", ""),
            field("RN45 col. 2 — Tax due", "694"),
        ]
    )
    assert ref is not None
    output = f"RN45 Tax due\nOf which deferred tax: 1 <empty>,00\n{value_lines}\nRN46 Tax credit"
    assert score_forms(ref, output).score == 1
    wrong = output.replace("694", "695")
    assert any(
        e.charged and e.cls in ("major", "critical") and e.expected == "694" for e in score_forms(ref, wrong).events
    )


def test_empty_html_table_does_not_crash_rule_association() -> None:
    ref = reference_from_rules([field("Signature name", "Alex")])
    assert ref is not None
    assert score_forms(ref, "<table></table>\nSignature name: Alex").score == 1


@pytest.mark.parametrize("label,value", [("4 Name", "Alex"), ("10 Code", "25")])
def test_short_caption_with_one_answer_keeps_prefix_alias_credit(label: str, value: str) -> None:
    ref = reference_from_rules([field(label, value)])
    assert ref is not None
    assert score_forms(ref, f"{label.split(' ', 1)[1]}: {value}").score == 1


def test_repeated_row_in_another_section_does_not_create_a_row_id_conflict() -> None:
    ref = reference_from_rules([field(["51 Is the applicant a sportsperson?", "Self"], False, "checkbox")])
    assert ref is not None
    output = (
        "### 51 Retirement savings\n"
        "Long instructions about completing the retirement savings section before filling this grid.\n"
        "<table><tr><th>Question</th><th>Self</th></tr>"
        "<tr><td>Is the applicant a sportsperson?</td><td>[ ]</td></tr></table>\n"
        "### 52 Annuity contracts\n<table><tr><th>Question</th><th>Self</th></tr>"
        "<tr><td>Is the applicant a sportsperson?</td><td>[x]</td></tr></table>"
    )
    assert not any(e.charged and e.kind == "field row id mismatch" for e in score_forms(ref, output).events)


def test_missing_indexed_section_options_cannot_borrow_previous_sections_tick() -> None:
    rules = [
        field([f"44 Applicant {n} — Moving?", option], n == 2 and option == "No", "checkbox")
        for n in (2, 3)
        for option in ("No", "Yes")
    ]
    ref = reference_from_rules(rules)
    assert ref is not None
    result = score_forms(ref, "## Applicant 2\nMoving? No [x] Yes [ ]\n## Applicant 3\nMoving?")
    assert not any(e.charged and e.kind == "box state flipped" for e in result.events)
    assert sum(e.charged and e.kind == "unchecked option omitted" for e in result.events) == 2


def test_printed_row_code_in_blank_table_cell_is_not_an_entered_answer() -> None:
    ref = reference_from_rules([field("3a Rental income / Federal amount", "")])
    assert ref is not None
    output = (
        "<table><tr><th>Item</th><th>Federal amount</th></tr><tr><td>3 a Rental income</td><td>3a</td></tr></table>"
    )
    result = score_forms(ref, output)
    assert not any(e.charged and e.kind in {"invented value", "printed text in a blank field"} for e in result.events)


def test_printed_allowance_before_field_code_is_not_read_as_blank_input_value() -> None:
    ref = reference_from_rules([field("24.1 Child deduction 370 — State tax", "")])
    assert ref is not None
    output = (
        "<table><tr><th>Item</th><th>State tax</th><th>Code</th></tr>"
        "<tr><td>24.1 Child deduction</td><td>9,300</td><td>370</td></tr></table>"
    )
    result = score_forms(ref, output)
    assert not any(e.charged and e.kind == "invented value" and e.got == "9,300" for e in result.events)


def test_digit_boxes_before_cents_do_not_lose_first_digit_as_line_id() -> None:
    ref = reference_from_rules([field("Pay for USC", "88200")])
    assert ref is not None
    assert score_forms(ref, "Pay for USC: 8 8 2 0 0 .00").score == 1
    assert any(e.charged and e.kind == "wrong value" for e in score_forms(ref, "Pay for USC: 9 8 2 0 0 .00").events)


def test_relocated_complete_field_id_is_not_a_garbled_caption() -> None:
    ref = reference_from_rules([field("D15 End date", "")])
    assert ref is not None
    assert score_forms(ref, "End date: D15 [____]").score == 1


def test_prefix_recovery_preserves_explicit_spouse_context() -> None:
    ref = reference_from_rules([field(["Spouse", "20 Date of birth"], "")])
    assert ref is not None
    result = score_forms(ref, "Date of birth: 09.06.1965\nSpouse\nName: ___ Date of birth: ___")
    assert not any(e.charged and e.kind == "invented value" for e in result.events)


@pytest.mark.parametrize(
    "label,value,output,wrong",
    [
        (
            "23 Manufacturer's list price",
            "63,016.98",
            "Manufacturer's list price: 63,016.98 23",
            "Manufacturer's list price: 63,017.98 23",
        ),
        ("3 Comune", "NAPOLI", "Comune: 3 NAPOLI", "Comune: 3 ROMA"),
        ("8 Categoria", "C", "Categoria: 8 C", "Categoria: 8 D"),
        (
            "1 di cui exit-tax rateizzata (Quadro TR)",
            "",
            "di cui exit-tax rateizzata (Quadro TR): 1 <empty>,00",
            "di cui exit-tax rateizzata (Quadro TR): 1,00",
        ),
        (
            "25B Previous Employer, if applicable",
            "",
            "Previous Employer, if applicable: 25B",
            "Previous Employer, if applicable: 250.00",
        ),
        (
            "25B Previous Employer, if applicable",
            "0.00",
            "Previous Employer, if applicable: 25B 0.00",
            "Previous Employer, if applicable: 25B",
        ),
    ],
)
def test_relocated_printed_ids_do_not_become_answers(label: str, value: str, output: str, wrong: str) -> None:
    ref = reference_from_rules([field(label, value)])
    assert ref is not None
    assert score_forms(ref, output).score == 1
    assert score_forms(ref, wrong).score < 1


def test_reordered_possessive_parent_sections_keep_their_own_answers() -> None:
    ref = reference_from_rules(
        [
            field("Part 2. 24.a. Beneficiary's Parent 1 — Family Name (Last Name)", "Phùng"),
            field("Part 2. 29.a. Beneficiary's Parent 2 — Family Name (Last Name)", "Tran"),
        ]
    )
    assert ref is not None
    output = (
        "## Parent 2's Information\n29.a. Family Name (Last Name): Tran\n"
        "## Parent 1's Information\n24.a. Family Name (Last Name): Phùng"
    )
    assert score_forms(ref, output).score == 1
    wrong = output.replace("Tran", "TEMP").replace("Phùng", "Tran").replace("TEMP", "Phùng")
    assert sum(e.charged and e.cls == "critical" for e in score_forms(ref, wrong).events) == 2


@pytest.mark.parametrize("reverse", [False, True])
def test_question_on_only_one_checkbox_option_keeps_parent_ownership(reverse: bool) -> None:
    rules = [
        field("44 Parent 1 — Migrating with you? No", True, "checkbox"),
        field("44 Parent 1 — yes", False, "checkbox"),
        field("44 Parent 2 — Migrating with you? No", False, "checkbox"),
        field("44 Parent 2 — yes", True, "checkbox"),
    ]
    ref = reference_from_rules(rules[::-1] if reverse else rules)
    assert ref is not None
    output = "## Parent 1\nMigrating with you? No [x] Yes [ ]\n## Parent 2\nMigrating with you? No [ ] Yes [x]"
    assert score_forms(ref, output).score == 1
    wrong = output.replace("No [x] Yes [ ]", "No [ ] Yes [x]")
    assert any(e.charged and e.kind == "box state flipped" for e in score_forms(ref, wrong).events)


def test_numbered_amount_caption_is_not_a_section_boundary() -> None:
    ref = reference_from_rules([field("Amount 25:", "45,369.46"), field("amount 21:", "22,684.73")])
    assert ref is not None
    assert score_forms(ref, "Amount 25:\n45,369.46\namount 21:\n22,684.73").score == 1


@pytest.mark.parametrize("expected", ["08/07/1965", ""])
def test_date_header_format_hint_is_not_the_answer_and_blank_rows_are_not_skipped(expected: str) -> None:
    ref = reference_from_rules([field("Name", "Ada"), field("Date of birth", expected), field("City", "Paris")])
    assert ref is not None
    prefix = (
        '<table><tr><th rowspan="2">Name</th><th colspan="3">Date of birth<br>Day Month Year</th>'
        '<th rowspan="2">City</th></tr><tr></tr>'
    )
    suffix = '<tr><td>Other</td><td colspan="3">01/01/2000</td><td>Rome</td></tr></table>'
    output = prefix + f'<tr><td>Ada</td><td colspan="3">{expected}</td><td>Paris</td></tr>' + suffix
    assert not any(e.charged and e.label == "Date of birth" for e in score_forms(ref, output).events)
    wrong = prefix + '<tr><td>Ada</td><td colspan="3">02/02/2001</td><td>Paris</td></tr>' + suffix
    assert any(e.charged and e.label == "Date of birth" for e in score_forms(ref, wrong).events)


def test_parenthesized_caption_on_next_line_cannot_swallow_the_answer() -> None:
    ref = reference_from_rules(
        [field("Family Name (Last Name)", "MacGyver"), field("Given Name (First Name)", "Rahul")]
    )
    assert ref is not None
    output = "Family Name\n(Last Name)\n\nMacGyver\nGiven Name\n(First Name)\n\nRahul"
    assert score_forms(ref, output).score == 1
    assert score_forms(ref, output.replace("MacGyver", "Wrong")).score < 1


@pytest.mark.parametrize("checked,unchecked", [("√", "□"), (r"$\boxtimes$", r"$\square$")])
def test_ocr_glyph_and_latex_boxes_keep_yes_no_ownership(checked: str, unchecked: str) -> None:
    from parse_bench.evaluation.metrics.parse.forms_v2 import clean_text, tokenize

    ref = reference_from_rules(
        [field(["Eligible?", "Yes"], True, "checkbox"), field(["Eligible?", "No"], False, "checkbox")]
    )
    assert ref is not None
    assert score_forms(ref, f"Eligible? Yes {checked} No {unchecked}").score == 1
    assert score_forms(ref, f"Eligible? Yes {unchecked} No {checked}").score < 1
    assert not any(t.box for t in tokenize(clean_text("No √9; result √x")))


def test_adjacent_numbered_empty_slots_do_not_become_entered_numbers() -> None:
    ref = reference_from_rules([field("1 Codice", "")])
    assert ref is not None
    assert score_forms(ref, "Codice: 1 <empty> 2 <empty> ,00").score == 1
    assert score_forms(ref, "Codice: 1 [999] 2 <empty> ,00").score < 1


def test_printed_field_id_before_alphanumeric_answer_is_not_extra_text() -> None:
    ref = reference_from_rules([field("5 Codice Comune", "F839")])
    assert ref is not None
    assert score_forms(ref, "Codice Comune: 5 F839").score == 1
    assert score_forms(ref, "Codice Comune: 5 F838").score < 1


@pytest.mark.parametrize("empty", [False, True])
def test_second_header_tier_does_not_replace_first_data_row(empty: bool) -> None:
    value = "" if empty else "08/07/1965"
    ref = reference_from_rules([field("Name", "Ada"), field("Date of birth", value), field("City", "Paris")])
    assert ref is not None
    output = (
        '<table><tr><th>Name</th><th colspan="3">Date of birth</th><th>City</th></tr>'
        "<tr><td></td><td>Day</td><td>Month</td><td>Year</td><td></td></tr>"
    )
    date = "<td></td><td></td><td></td>" if empty else "<td>08</td><td>07</td><td>1965</td>"
    output += (
        "<tr><td>Ada</td>"
        + date
        + '<td>Paris</td></tr><tr><td>Other</td><td colspan="3">01/01/2000</td><td>Rome</td></tr></table>'
    )
    assert not any(e.charged and e.label == "Date of birth" for e in score_forms(ref, output).events)


def test_numbered_answer_block_after_another_parent_keeps_its_owner() -> None:
    ref = reference_from_rules(
        [
            field("Part 2. 26. Parent 1 Sex — Male", True, "checkbox"),
            field("Part 2. 26. Parent 1 Sex — Female", False, "checkbox"),
            field("Part 2. 32. Parent 2 Sex — Male", False, "checkbox"),
            field("Part 2. 32. Parent 2 Sex — Female", True, "checkbox"),
        ]
    )
    assert ref is not None
    output = (
        "Parent 1's Information\n26. Sex\nParent 2's Information\n"
        "32. Sex [ ] Male [x] Female\n26. Sex [x] Male [ ] Female"
    )
    assert not any(e.charged and e.cls in {"major", "critical"} for e in score_forms(ref, output).events)
    wrong = output.replace("26. Sex [x] Male [ ] Female", "26. Sex [ ] Male [x] Female")
    assert any(e.charged and e.kind == "box state flipped" for e in score_forms(ref, wrong).events)


def test_two_row_numbered_field_grid_uses_its_own_value() -> None:
    ref = reference_from_rules(
        [
            field(["Other Information", "26. Country of Birth"], "Canada"),
            field(["Parent 1's Information", "30. Country of Birth"], "Italy"),
        ]
    )
    assert ref is not None

    def grid(identifier: int, value: str) -> str:
        return (
            f"<table><tr><td>{identifier}.</td><td>Country of Birth</td></tr><tr><td></td><td>{value}</td></tr></table>"
        )

    assert score_forms(ref, grid(30, "Italy") + grid(26, "Canada")).score == 1
    assert score_forms(ref, grid(30, "Canada") + grid(26, "Italy")).score < 1


def test_vertical_field_labels_are_not_header_continuations() -> None:
    ref = reference_from_rules([field("Name", ""), field("Phone", ""), field("Address", ""), field("Code", "")])
    assert ref is not None
    output = (
        "<table><tr><td>Name</td><td></td><td>Code</td><td></td></tr>"
        "<tr><td>Phone</td><td></td><td>Address</td><td></td></tr>"
        '<tr><td colspan="4">Mail the form to the office</td></tr></table>'
    )
    assert score_forms(ref, output).score == 1
    wrong = output.replace("<td>Phone</td><td></td>", "<td>Phone</td><td>12345</td>")
    assert score_forms(ref, wrong).score < 1


def test_dotted_tax_row_id_preserves_year_and_income_columns() -> None:
    ref = reference_from_rules(
        [field(["16.a. Most Recent", "Tax Year"], "2025"), field("16.a. Most Recent — Total Income", "107,864")]
    )
    assert ref is not None
    output = (
        "<table><tr><th></th><th>Tax Year</th><th>Total Income</th></tr>"
        "<tr><td>16.a. Most Recent</td><td>2025</td><td>107,864</td></tr></table>"
    )
    assert score_forms(ref, output).score == 1
    assert score_forms(ref, output.replace("<td>2025</td><td>107,864</td>", "<td>107,864</td><td>2025</td>")).score < 1


def test_currency_slot_after_printed_instructions_does_not_borrow_later_amounts() -> None:
    ref = reference_from_rules([field("101 Nominated assets.", "0"), field("102 Total", "0")])
    assert ref is not None
    output = (
        "101 Nominated assets. Include details of the nominated assets\n"
        "in the additional information on page 19\n- go to the notes\n\n£\n\n0\n102 Total\n0"
    )
    assert score_forms(ref, output).score == 1
    assert score_forms(ref, output.replace("£\n\n0", "£\n\n123")).score < 1
    assert score_forms(ref, output.replace("£\n\n0\n", "")).score < 1


def test_ambiguous_root_tick_between_options_is_not_assigned_to_previous_option() -> None:
    from parse_bench.evaluation.metrics.parse.forms_v2 import clean_text, tokenize

    assert not any(t.box for t in tokenize(clean_text("No √ Yes")))
    assert "√" in clean_text("□ Yes √ NoIf yes, continue")


def test_empty_tag_before_printed_cents_is_not_an_invented_amount() -> None:
    ref = reference_from_rules([field("1 Fondi comuni", "")])
    assert ref is not None
    output = "<table><tr><td>Fondi comuni</td><td>1 <empty> ,00</td></tr></table>"
    assert not any(e.charged and e.kind == "invented value" for e in score_forms(ref, output).events)
    assert any(
        e.charged and e.kind == "invented value" for e in score_forms(ref, output.replace("<empty>", "999")).events
    )


def test_complete_date_in_first_spanned_cell_does_not_absorb_na_neighbor() -> None:
    ref = reference_from_rules([field("Name", "Ada"), field("Date of birth", "08/07/1965"), field("City", "Paris")])
    assert ref is not None
    output = (
        '<table><tr><th>Name</th><th colspan="3">Date of birth Day Month Year</th><th>City</th></tr>'
        "<tr><td>Ada</td><td>08/07/1965</td><td>N/A</td><td></td><td>Paris</td></tr></table>"
    )
    assert not any(e.charged and e.label == "Date of birth" for e in score_forms(ref, output).events)
    assert any(
        e.charged and e.label == "Date of birth"
        for e in score_forms(ref, output.replace("08/07/1965", "09/09/2000")).events
    )


def test_date_hint_below_horizontal_blank_does_not_read_instruction_row() -> None:
    ref = reference_from_rules([field("Date of birth", ""), field("Gender", ""), field("City", "")])
    assert ref is not None
    output = (
        "<table><tr><td>Date of birth</td><td>/___/___</td><td>Gender</td><td>City</td></tr>"
        '<tr><td colspan="4">MM/DD/YYYY</td></tr>'
        '<tr><td colspan="4">Submission of this information is required by law</td></tr></table>'
    )
    assert not any(e.charged and e.label == "Date of birth" for e in score_forms(ref, output).events)


def test_numbered_blank_slots_with_section_id_do_not_become_an_answer() -> None:
    ref = reference_from_rules([field("02 Prefixo", "")])
    assert ref is not None
    assert not any(
        e.charged and e.kind == "invented value" for e in score_forms(ref, "Prefixo: 3 <empty/> 4 <empty/>").events
    )
    assert any(e.charged and e.kind == "invented value" for e in score_forms(ref, "Prefixo: 3 999 4 <empty/>").events)


@pytest.mark.parametrize("scope_kind", ["context", "prefix", "reused_id"])
def test_two_row_grid_cannot_override_a_conflicting_section(scope_kind: str) -> None:
    first = ["Parent 1", "26. Country of Birth"] if scope_kind != "prefix" else "Part 1. 26. Country of Birth"
    rules = [field(first, "Italy")]
    if scope_kind == "reused_id":
        rules.append(field(["Parent 2", "26. Country of Birth"], "Italy"))
    ref = reference_from_rules(rules)
    assert ref is not None
    group = "Part" if scope_kind == "prefix" else "Parent"
    output = (
        f"{group} 1\nCountry of Birth: Canada\n{group} 2\n"
        "<table><tr><td>26.</td><td>Country of Birth</td></tr>"
        "<tr><td></td><td>Italy</td></tr></table>"
    )
    assert score_forms(ref, output).score < 1


def test_split_option_rules_cannot_swap_marks_between_abbreviated_questions() -> None:
    questions = ["Warehouse access (during the day)", "Building occupancy", "Loading area where available"]
    rules = [
        field([question, option], i != 0 and option == "Open", "checkbox")
        for i, question in enumerate(questions)
        for option in ("Open", "Closed")
    ]
    rules += [field([questions[i], "Not applicable"], i == 0, "checkbox") for i in (0, 2)]
    ref = reference_from_rules(rules)
    assert ref is not None
    text = (
        "14 Warehouse access Open [ ] Closed [ ] ▶ Not applicable [x]\n"
        "15 Building occupancy Open [x] Closed [ ]\n"
        "16 Loading area Open [x] Closed [ ] ▶ Not applicable [ ]"
    )
    assert score_forms(ref, text).score == 1
    swapped = text.replace("applicable [ ]", "applicable [x]").replace("applicable [x]", "applicable [ ]", 1)
    assert [e.kind for e in score_forms(ref, swapped).events if e.charged] == ["box state flipped"] * 2
    for missing in ("Not applicable", ""):
        result = score_forms(ref, text.replace("Not applicable [x]", missing))
        assert [ref.items[e.item].ctx for e in result.events if e.charged] == [questions[0]]
        assert not any(e.kind == "box state flipped" for e in result.events)


@pytest.mark.parametrize("layout", ["pipe", "plain"])
def test_rating_headers_bind_marks_by_unique_column_and_caption(layout: str) -> None:
    options = ["Excellent", "Very good", "Good", "Poor"]
    rules = [
        field([row, option], option == selected, "checkbox")
        for row, selected in [("1. Find a seat", "Very good"), ("2. Open the door", "Good")]
        for option in options
    ]
    ref = reference_from_rules(rules)
    assert ref is not None
    text = (
        "| Task | Exc. | V. good | Good | Poor |\n"
        "| Find a seat, such as a bench | [ ] | [x] | [ ] | [ ] |\n"
        "| Open the door | [ ] | [ ] | [x] | [ ] |"
    )
    if layout == "plain":
        text = text.replace("|", "")
    assert score_forms(ref, text).score == 1
    for wrong in (
        text.replace("V. good", "Good"),
        text.replace("Open the door", "1. Open the door"),
        text.replace("[x]", "", 1),
        text.replace("Find a seat, such as a bench", "Open the door"),
        text.replace("[x]", "[ ]", 1),
        text.replace("V. good", "TEMP").replace("Good", "V. good").replace("TEMP", "Good"),
    ):
        assert score_forms(ref, wrong).score < 1


def test_wrapped_prompt_tail_does_not_make_final_option_missing() -> None:
    rules = [
        field([q, opt], False, "checkbox")
        for q in ["Window locks (if installed)", "Door locks where available"]
        for opt in ["Open", "Closed"]
    ]
    rules += [
        field(["Window locks (if installed)", "Not fitted"], True, "checkbox"),
        field(["Door locks where available", "Not fitted"], False, "checkbox"),
    ]
    ref = reference_from_rules(rules)
    assert ref is not None
    text = (
        "Window locks Open [ ] Closed [ ]\n(if installed) Not fitted [x]\n"
        "Door locks where Open [ ] Closed [ ]\navailable Not fitted [ ]"
    )
    assert score_forms(ref, text).score == 1


def test_separate_rating_header_cannot_cross_an_intervening_heading() -> None:
    ref = reference_from_rules(
        [
            field([q, option], option == "High", "checkbox")
            for q in ("1. Transport costs", "2. Food costs")
            for option in ("Low", "Medium", "High")
        ]
    )
    assert ref is not None
    header = "<table><tr><th>Low</th><th>Medium</th><th>High</th></tr></table>\n"
    body = "| 1. Transport costs | ○ | ○ | ✓ |\n| 2. Food costs | ○ | ○ | ✓ |"
    assert score_forms(ref, header + body).score == 1
    assert score_forms(ref, header + body.replace("○", r"$\bigcirc$").replace("✓", "○ ✓")).score == 1
    assert score_forms(ref, header + body.replace("✓", "[x] [ ]")).score < 1
    assert score_forms(ref, header + "## Next form\n" + body).score < 1
    assert score_forms(ref, header + body.replace("✓", "○", 1)).score < 1


def test_scoped_dotted_fields_do_not_borrow_the_next_printed_number() -> None:
    section = "Part 2. Shipment"
    ref = reference_from_rules(
        [
            field([section, "3.c. Carton number"], "8"),
            field([section, "4.a. Tracking number"], ""),
            field([section, "4.d."], ""),
        ]
    )
    assert ref is not None
    text = (
        "## Part 2. Shipment\n3.c. Carton number 6.a. Tracking number\n4.d.\n5.a. Tracking number\n4.a. Tracking number"
    )
    result = score_forms(ref, text)
    assert [(e.label, e.kind) for e in result.events if e.charged] == [("3.c. Carton number", "value lost")]
    bad = score_forms(ref, text.replace("4.d.", "4.d. 55"))
    assert any(e.kind == "invented value" and e.label == "4.d." for e in bad.events)


def test_scoped_dotted_fields_keep_compact_ids_distinct() -> None:
    section = "Part 2. Shipment"
    ref = reference_from_rules(
        [
            field([section, "3.a. Carton number"], "8"),
            field([section, "4.a. Carton number"], ""),
            field([section, "4.d."], ""),
        ]
    )
    assert ref is not None
    text = "Part 2. Shipment\n- **[3a] Carton number**: 8\n- **[4a] Carton number**:\n- **[4d]**:\n- **[5a] Notes**:"
    assert score_forms(ref, text).score == 1
    assert score_forms(ref, text.replace("[3a]", "[3b]")).score < 1
    assert score_forms(ref, text.replace("[4d]**:", "[4d]**: 19")).score < 1


def test_shared_number_does_not_shift_leading_checks_to_the_previous_option() -> None:
    ref = reference_from_rules([field("8. Red", True, "checkbox"), field("8. Blue", False, "checkbox")])
    assert ref is not None
    good = "**8** [x] Red [ ] Blue"
    assert score_forms(ref, good).score == 1
    flipped = score_forms(ref, "8. [ ] Red [x] Blue")
    assert [e.kind for e in flipped.events] == ["box state flipped"] * 2
    assert score_forms(ref, "8. [ ] Blue [x] Red").score == 1
    assert score_forms(ref, "8. [x] Blue [ ] Red").score == flipped.score
    assert score_forms(ref, good + "\n8. [x] Blue [ ] Red").score < 1
    assert score_forms(ref, "8. Red [ ] Blue").score < 1
    assert score_forms(ref, "9. [x] Red [ ] Blue").score < 1


def test_numbered_headings_keep_repeated_trailing_checks_separate() -> None:
    ref = reference_from_rules(
        [
            field(f"{q} Choose transport: {mode}", mode == selected, "checkbox")
            for q, selected in [(2, "Bike"), (4, "Train")]
            for mode in ["Bike", "Bus", "Train"]
        ]
    )
    assert ref is not None
    first = "Bike [x] Bus [ ] Train [ ]"
    second = "Bike [ ] Bus [ ] Train [x]"
    output = f"### 2 Choose transport\n\n{first}\n### 4 Choose transport\n{second}"
    assert score_forms(ref, output).score == 1
    assert sum(e.kind == "box state flipped" for e in score_forms(ref, output.replace(second, first)).events) == 2


def test_lettered_columns_follow_headers_and_row_ids_even_with_a_merged_stub() -> None:
    ref = reference_from_rules(
        [field("2a (c) Net income", "30"), field("2a (b) Gross amount", "90"), field("2b (c) Net income", "")]
    )
    assert ref is not None
    header = '<tr><th colspan="2">Type</th><th>(b) Gross amount</th><th>(c) Net income<br>after fees</th></tr>'

    def table(gross: str, net: str, other: str = "") -> str:
        return (
            f'<table>{header}<tr><td colspan="2">2a Retail sales</td><td>{gross}</td><td>{net}</td></tr>'
            f'<tr><td colspan="2">2b Wholesale</td><td>30</td><td>{other}</td></tr></table>'
        )

    good = table("90", "30")
    assert score_forms(ref, good).score == 1
    assert {e.item for e in score_forms(ref, table("30", "90")).events} == {0, 1}
    assert {e.item for e in score_forms(ref, table("90", "", "30")).events} == {0, 2}
    assert score_forms(ref, good.replace("2a", "2c")).score < 1
    assert score_forms(ref, good.replace("(b) Gross amount", "(c) Net income")).score < 1


def test_dotted_id_in_amount_cell_requires_matching_row_and_header() -> None:
    ref = reference_from_rules(
        [field("4.20 Parts — Cost", "125"), field("4.21 Parts — Tax", ""), field("4.22 Labor — Cost", "125")]
    )
    assert ref is not None
    good = "| Item | Cost | Tax |\n| Parts | 4.20 £ 125 | 4.21 £ [___] |\n| Labor | 4.22 £ 125 | |"
    assert score_forms(ref, good).score == 1
    for replacement in ["4.20 £ 126", "4.20 £ [___]", "4.20 £ -125", "4.20 - 125", "4.99 £ 125", "4.20125"]:
        assert score_forms(ref, good.replace("4.20 £ 125", replacement)).score < 1
    assert score_forms(ref, good.replace("[___]", "125")).score < 1
    assert score_forms(ref, good.replace("Cost | Tax", "Tax | Cost")).score < 1
    assert score_forms(ref, good.replace("Parts", "Labor")).score < 1


@pytest.mark.parametrize(
    ("label", "value", "line", "changed"),
    [
        (
            "38 Amount carried over from prior period",
            "1,240.07",
            "Amount carried over from prior period 1,240.07 **38**",
            "Amount carried over from prior period 1,240.08 **38**",
        ),
        ("Start date", "15/02/2025", "Start date DAY MONTH YEAR 15/02/2025", "Start date DAY MONTH YEAR 16/02/2025"),
    ],
)
def test_printed_frame_preserves_digit_changes(label: str, value: str, line: str, changed: str) -> None:
    ref = reference_from_rules([field(label, value)])
    assert ref is not None
    assert score_forms(ref, line).score == 1
    assert any(e.cls == "critical" for e in score_forms(ref, changed).events)


def test_continued_amount_grid_requires_the_same_columns_and_explicit_ids() -> None:
    ref = reference_from_rules([field(["6.13 Local travel", "Cost"], "80"), field("6.23 Local travel — Tax", "12")])
    assert ref is not None
    start = "| Item | Cost | Tax |\n| Books | 6.12 £ 54 | 6.22 £ 8 |\n\nSubtotal\n\n"
    row = "| Local travel | 6.13 £ 80 | 6.23 £ 12 |"
    assert score_forms(ref, start + row).score == 1
    assert score_forms(ref, start + row.replace("80", "81")).score < 1
    assert score_forms(ref, start + "| Local travel | 6.23 £ 12 | 6.13 £ 80 |").score < 1
    assert score_forms(ref, start + "| Item | Tax | Cost |\n" + row).score < 1


def test_sparse_lettered_column_cannot_borrow_the_first_amount_under_a_matching_heading() -> None:
    ref = reference_from_rules([field("2a (c) Net income", "30")])
    assert ref is not None
    good = "| Type | (c) Net income |\n| 2a Retail sales | 30 |"
    assert score_forms(ref, good).score == 1
    assert score_forms(ref, good.replace("2a", "2b")).score < 1
    assert score_forms(ref, good.replace("(c)", "(d)")).score < 1
    assert score_forms(ref, good + "\n| 2a Wholesale | 40 |").score < 1


@pytest.mark.parametrize("mask", ["DAY MONTH YEAR", "Month Day Year"])
def test_leading_date_mask_does_not_make_swapped_day_and_month_equivalent(mask: str) -> None:
    ref = reference_from_rules([field("Visit date", "07/08/2026")])
    assert ref is not None
    assert score_forms(ref, f"Visit date {mask} 07/08/2026").score == 1
    assert any(e.kind == "wrong value" for e in score_forms(ref, f"Visit date {mask} 08/07/2026").events)
    assert score_forms(ref, "Visit date 08/07/2026").score == 1


@pytest.mark.parametrize(("line", "option"), [("Yes [ ] No [x]", "No"), ("No [ ] Yes [x]", "Yes")])
def test_single_annotated_option_does_not_read_its_neighbors_trailing_mark(line: str, option: str) -> None:
    question = "Are you registered?"
    ref = reference_from_rules([field([question, option], True, "checkbox")])
    assert ref is not None
    assert score_forms(ref, question + "\n" + line).score == 1
    flipped = line.replace("[x]", "___").replace("[ ]", "[x]").replace("___", "[ ]")
    assert [e.kind for e in score_forms(ref, question + "\n" + flipped).events] == ["box state flipped"]
    assert score_forms(ref, question + "\n" + line[:-3]).score < 1


def test_numbered_question_above_grid_keeps_dates_and_split_headers_with_their_rows() -> None:
    ref = reference_from_rules(
        [
            field("8. Plan 1 — Start at age (18 to 60)", "40"),
            field("8. Plan 1 — In (year month)", "2032-03"),
            field(["8. Plan 2", "In (year month)"], "2035-09"),
            field("8. Plan 3 — In (year month)", ""),
        ]
    )
    assert ref is not None
    md = (
        "**8.** Choose a plan\nList the three plans below.\n"
        "| Start | At age (18 to 60) | In (year month) |\n"
        "| Plan 2 | 43 | 2035-09 |\n| Plan 1 | 40 | 2032-03 |\n| Plan 3 | | |"
    )
    assert score_forms(ref, md).score == 1
    swapped = md.replace("2035-09", "@").replace("2032-03", "2035-09").replace("@", "2032-03")
    assert len([e for e in score_forms(ref, swapped).events if e.cls == "critical"]) == 2
    assert score_forms(ref, md.replace("Plan 3 | | |", "Plan 3 | | 2032-03 |")).score < 1
    assert score_forms(ref, md.replace("**8.**", "**9.**")).score < 1
    assert score_forms(ref, md.replace("Plan 2", "Plan 1")).score < 1


def test_dotted_total_excludes_printed_box_range_without_dropping_sign_or_digits() -> None:
    ref = reference_from_rules([field("7.10 Supply expenses", "1,240")])
    assert ref is not None
    line = "Supply expenses 7.10 £ boxes 7.02 to 7.09 "
    assert score_forms(ref, line + "1,240").score == 1
    for wrong in ("1,241", "-1,240", "[___]", "1,240 500", ""):
        assert score_forms(ref, line + wrong).score < 1
    assert score_forms(ref, line.replace("7.10", "7.11") + "1,240").score < 1
    assert score_forms(ref, line + "1,240\n" + line + "999").score < 1


def test_single_date_must_match_both_question_and_row_even_in_a_repeated_grid() -> None:
    ref = reference_from_rules([field("8. Plan 1 — In (year month)", "2032-03")])
    assert ref is not None
    heading = "**8.** Terms\n"
    grid = "| Type | In (year month) |\n| Plan 1 | 2032-03 |\n| Plan 2 | 2034-01 |\n"
    assert score_forms(ref, heading + grid + grid).score == 1
    assert score_forms(ref, heading + grid + grid.replace("2032-03", "2032-04")).score < 1
    assert score_forms(ref, heading.replace("8", "9") + grid).score < 1
    assert score_forms(ref, heading + grid.replace("Plan 1", "Plan 3")).score < 1


def test_rowspanning_instruction_does_not_move_age_to_an_adjacent_column() -> None:
    ref = reference_from_rules([field("6. Option 2 — Expected benefit at age (55 to 70)", "62")])
    assert ref is not None
    md = (
        "### 6 Forecast\n<table><tr><th>Plan</th><th>Age</th>"
        "<th>What is my expected monthly benefit</th><th>at age (55 to 70)?</th></tr>"
        '<tr><td>Option 1</td><td>45</td><td rowspan="2"></td><td>61</td></tr>'
        "<tr><td>Option 2</td><td>62</td><td>62</td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("62</td></tr>", "63</td></tr>")).score < 1


def test_stacked_numbered_headers_select_the_right_subrow_and_preserve_explicit_blanks() -> None:
    ref = reference_from_rules([field("AA2 col. 1 — Gross", ""), field("AA2 col. 3 — Net", "87")])
    assert ref is not None
    md = (
        '<table><tr><th rowspan="2"></th><th>1 Gross</th><th>2 Fee</th></tr>'
        '<tr><th colspan="2">3 Net</th></tr>'
        '<tr><td rowspan="2">AA1</td><td>12</td><td>13</td></tr><tr><td colspan="2">50</td></tr>'
        '<tr><td rowspan="2">AA2</td><td>[___] ,00</td><td>90</td></tr><tr><td colspan="2">87</td></tr></table>'
    )
    assert score_forms(ref, md).score == 1
    for wrong in (
        md.replace("[___]", "45"),
        md.replace("87", "78"),
        md.replace("AA1", "AA2"),
        md.replace("3 Net", "4 Net"),
        md.replace("AA2", "AA3"),
    ):
        assert score_forms(ref, wrong).score < 1


def test_repeated_caption_uses_printed_block_numbers_even_in_reverse_rule_order() -> None:
    ref = reference_from_rules(
        [
            field(["Part B", "3. Name of institution"], "River College"),
            field("Part B — 2. Name of institution", "Lake College"),
        ]
    )
    assert ref is not None
    a = "2. Highest qualification: Master\n[ ] Part time [x] Full time\nName of institution (City / Province): "
    b = "3. First degree: Bachelor\n[ ] Part time [x] Full time\nName of institution (City / Province): "
    md = "## Part B — Education\n" + a + "Lake College\n" + b + "River College"
    assert score_forms(ref, md).score == 1
    swapped = md.replace("Lake", "@@").replace("River", "Lake").replace("@@", "River")
    assert len([e for e in score_forms(ref, swapped).events if e.cls == "critical"]) == 2
    assert score_forms(ref, md.replace("3. First", "2. First")).score < 1
    assert score_forms(ref, md.replace("River College", "")).score < 1
    assert score_forms(ref, md.replace("Part B", "Part D")).score < 1


def test_flattened_column_names_own_their_signed_amount_after_printed_cents() -> None:
    ref = reference_from_rules(
        [field("6 - Taxable income — Member", "-1,200"), field(["6 - Taxable income", "Partner"], "2,900")]
    )
    assert ref is not None
    md = "**6 - Earnings**\nTaxable income .00 Partner: 2,900\nTaxable income .00 Member: -1,200"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("-1,200", "1,200")).score < 1
    assert score_forms(ref, md.replace("Partner", "@@").replace("Member", "Partner").replace("@@", "Member")).score < 1
    assert score_forms(ref, md + "\nTaxable income .00 Member: 680").score < 1


def test_signature_ordinal_belongs_to_the_rowspan_owner() -> None:
    ref = reference_from_rules(
        [field("Signer(2) Signature (1)", False, "signature"), field("Signer(2) Signature (2)", True, "signature")]
    )
    assert ref is not None
    md = (
        "<table><tr><th>Details</th><th>Signature</th></tr>"
        '<tr><td rowspan="2">Signer(1) Name: Blue</td><td>(1) [signature: Blue]</td></tr><tr><td>(2) [___]</td></tr>'
        '<tr><td rowspan="2">Signer(2) Name: Red</td><td>(1) [___]</td></tr><tr><td>(2) [signature: Red]</td></tr>'
        "</table>"
    )
    assert score_forms(ref, md).score == 1
    assert any(
        e.kind == "signature invented"
        for e in score_forms(ref, md.replace("(1) [___]", "(1) [signature: Blue]")).events
    )
    assert score_forms(ref, md.replace("signature: Red", "___")).score < 1


def test_grouped_checkbox_header_binds_only_its_numbered_row_and_parent_band() -> None:
    ref = reference_from_rules(
        [
            field("51 — Site 2 — Local — Solar", True, "checkbox"),
            field("51 — Site 1 — Local — Solar", False, "checkbox"),
        ]
    )
    assert ref is not None
    md = (
        '**51 Power**\n<table><tr><th rowspan="2"></th><th colspan="2">Local</th><th>Remote</th></tr>'
        "<tr><th>Solar</th><th>Wind</th><th>Solar</th></tr>"
        "<tr><td>Site 1</td><td>[ ]</td><td>[x]</td><td>[x]</td></tr>"
        "<tr><td>Site 2</td><td>[x]</td><td>[ ]</td><td>[ ]</td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("Site 2</td><td>[x]", "Site 2</td><td>[ ]")).score < 1
    assert score_forms(ref, md.replace("Site 2", "Site 1")).score < 1
    assert score_forms(ref, md.replace("51 Power", "52 Power")).score < 1


def test_parallel_numbered_slots_under_one_caption_do_not_share_a_blank() -> None:
    ref = reference_from_rules([field("412. Deduction for equipment", ""), field("411. Deduction for equipment", "12")])
    assert ref is not None
    md = "**Deduction for equipment**\n411. 12\n412. [___]"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("[___]", "15")).score < 1
    assert score_forms(ref, md.replace("412. [___]", "")).score < 1
    assert score_forms(ref, md.replace("412.", "411.")).score < 1


def test_numbered_subfields_consume_only_their_own_slot_in_a_coded_list() -> None:
    ref = reference_from_rules(
        [
            field(["C", "Year of entry child 2 (F)"], "2019"),
            field("C — Year of entry child 3 (F)", ""),
            field("C — Year of entry child 4 (F)", ""),
        ]
    )
    assert ref is not None
    md = "## C Details\nNumber of entries .... F 2\nYear of entry .... 2011 2019 [___] [___]"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("2019", "2018")).score < 1
    assert score_forms(ref, md.replace("F 2", "G 2")).score < 1
    assert score_forms(ref, md.replace(" [___] [___]", " [___]")).score < 1
    assert score_forms(ref, md.replace(" [___] [___]", " [___] 2020")).score < 1


def test_unlabelled_parallel_blanks_require_one_marker_per_column() -> None:
    ref = reference_from_rules([field("5 - Annual fee — Buyer", ""), field("5 - Annual fee — Seller", "")])
    assert ref is not None
    one = "**5 - Charges**\nAnnual fee .00 [___]"
    assert score_forms(ref, one + "\nAnnual fee .00 [___]").score == 1
    assert score_forms(ref, one).score < 1
    assert score_forms(ref, one + "\nAnnual fee .00 80").score < 1


def test_banded_text_header_uses_row_owner_for_reordered_rows() -> None:
    ref = reference_from_rules(
        [field("45 — Team 1 — Division name", "North"), field(["45", "Team 2", "Division name"], "South")]
    )
    assert ref is not None
    md = (
        '**45 Locations**\n<table><tr><th></th><th colspan="2">Location</th></tr>'
        "<tr><th></th><th>Division name</th><th>Office</th></tr>"
        "<tr><td>Team 2</td><td>South</td><td>North</td></tr>"
        "<tr><td>Team 1</td><td>North</td><td>South</td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("Team 2", "Team 3")).score < 1
    assert score_forms(ref, md.replace("Team 2</td><td>South", "Team 2</td><td>North")).score < 1


def test_ordinal_numbers_together_in_a_signature_cell_are_not_invented_signatures() -> None:
    ref = reference_from_rules(
        [field("Signer(2) Signature (1)", False, "signature"), field("Signer(2) Signature (2)", False, "signature")]
    )
    assert ref is not None
    md = "| Details | Signature |\n| Signer(2) Name: Blue | (1) (2) |"
    assert not any(e.kind == "signature invented" for e in score_forms(ref, md).events)


def test_separate_printed_number_strip_does_not_turn_repeated_ids_into_amounts() -> None:
    ref = reference_from_rules([field("AB2 col. 1 — Gross income", "")])
    assert ref is not None
    md = "| | Gross income | Fee |\n| | 1 | 2 |\n| AB1 | ,00 | ,00 |\n| AB2 | 1 ,00 | 2 ,00 |"
    assert not any(e.kind == "invented value" for e in score_forms(ref, md).events)


def test_percent_header_under_a_spanning_caption_is_distinct_from_a_bare_number() -> None:
    ref = reference_from_rules([field("AA1 col. 5 — Share %", "")])
    assert ref is not None
    md = (
        '<table><tr><th rowspan="2"></th><th colspan="2">Share</th></tr>'
        "<tr><th>4 Days</th><th>5 %</th></tr><tr><td>AA1</td><td>10</td><td>[___]</td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("[___]", "20")).score < 1
    assert score_forms(ref, md.replace("5 %", "5")).score < 1


def test_precise_subsection_heading_can_precede_the_owners_general_heading() -> None:
    ref = reference_from_rules(
        [
            field(["Full name of traveler 1", "4.a. Family name"], "Brown"),
            field(["Full name of traveler 1", "4.b. Given name"], "Robin"),
            field(["Traveler 1's Information", "5. Residence"], "Denver"),
        ]
    )
    assert ref
    output = (
        "Full name of traveler 1\n4.a. Family name: Brown\n4.b. Given name: Robin\n"
        "Traveler 1's Information\n5. Residence: Denver"
    )
    assert score_forms(ref, output).score == 1
    assert score_forms(ref, output.replace("Brown", "Robin")).score < 1


def test_reordered_bracketed_codes_preserve_letters_even_with_distinct_captions() -> None:
    ref = reference_from_rules(
        [
            field(["Traveler", "4.a. Family Name (Last Name)"], "Brown"),
            field(["Traveler", "4.b. Given Name (First Name)"], "Robin"),
        ]
    )
    assert ref
    output = "[4b] Given Name (First Name): Robin\n[4a] Family Name (Last Name): Brown"
    assert score_forms(ref, output).score == 1
    normal = "**4.a.** Family Name (Last Name): Brown\n4.b. Given Name (First Name): Robin"
    assert score_forms(ref, normal).score == 1
    assert score_forms(ref, normal.replace("4.a.", "4.c.")).score < 1
    assert score_forms(ref, output.replace("4a", "4b")).score < 1


def test_multiplication_cross_is_a_mark_only_in_a_list_with_explicit_siblings() -> None:
    from parse_bench.evaluation.metrics.parse.forms_v2 import clean_text, tokenize

    ref = reference_from_rules(
        [field(["Eligible?", name], name == "Yes", "checkbox") for name in ("Yes", "No", "Not sure")]
    )
    assert ref is not None
    for line in (
        "Eligible? ✕ Yes □ No □ Not sure",
        "<table><tr><td>Eligible?</td><td>✕ Yes □ No □ Not sure</td></tr></table>",
    ):
        assert score_forms(ref, line).score == 1
        swapped = line.replace("✕ Yes □ No", "□ Yes ✕ No")
        assert {e.item for e in score_forms(ref, swapped).events if e.charged} == {1, 2}
        assert score_forms(ref, line.replace("□ Not sure", "✕ Not sure")).score < 1

    for math in ("3 ✕ 4", "width ✕ height", "Area: 3 ✕ Length □ No", "✕ Sign here"):
        assert not any(t.box == 1 for t in tokenize(clean_text(math)))
