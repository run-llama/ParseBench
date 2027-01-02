"""Equivalent markup preserves field ownership and the consequences of changing one answer."""

import pytest

from parse_bench.evaluation.metrics.parse.forms_v2 import (
    FieldLocation,
    Item,
    Reference,
    reference_from_rules,
    score_forms,
)


@pytest.mark.parametrize("blank", ["[___]", "<empty>", "<empty/>", "<empty></empty>", '<input type="text" value=""/>'])
def test_mail_slots_keep_their_side_of_the_separator(blank: str) -> None:
    fields = [
        Item("text", label, location=FieldLocation(anchor="Mail", column=i, width=2, unit="@"))
        for i, label in enumerate(("Applicant — Mail (local)", "Mail (domain)"), 1)
    ]
    ref = Reference(fields, [], "rules")
    assert score_forms(ref, f"Mail: {blank} @ {blank}").score == 1
    for part in ("", "invented"):
        for i, line in enumerate((f"{part} @ {blank}", f"{blank} @ {part}")):
            result = score_forms(ref, "Mail: " + line)
            assert [e.item for e in result.events if e.charged] == [i]


def test_note_beside_an_unsigned_line_must_match_the_printed_prompt() -> None:
    note = "(Submit in person.)"
    ref = Reference(
        [Item("sig", "Supervisor signature", state=False)], [], "rules", page_text="Supervisor signature " + note
    )
    for line in (f"{note} [___]", f"<empty> {note}", f"[___] {note}"):
        assert score_forms(ref, "Supervisor signature: " + line).score == 1
    for answer in ("[___] (Alex Stone)", f"<empty> {note}\nAlex Stone"):
        assert score_forms(ref, "Supervisor signature: " + answer).score < 1


def test_escaped_box_and_checked_in_tooltip_have_distinct_states() -> None:
    ref = Reference([Item("box", "Approved", state=True), Item("box", "Deferred", state=False)], [], "rules")
    md = '&lt;input checked type="checkbox"> Approved\n<input type="checkbox" title="is checked here"> Deferred'
    assert score_forms(ref, md).score == 1
    assert {e.item for e in score_forms(ref, md.replace(" checked type", " type")).events if e.charged} == {0}
    assert {e.item for e in score_forms(ref, md.replace(" title", " checked title")).events if e.charged} == {1}


def test_amount_inside_a_sentence_keeps_the_sign_after_the_currency() -> None:
    ref = Reference(
        [Item("text", "to charge CAN$", "35.00")], [], "rules", page_text="Please agree to charge CAN$ to this account."
    )
    table = (
        "<table><tr><td>Please agree to charge "
        '<input type="text" value="CAN&dollar; 35.00"/> to this account.</td></tr></table>'
    )
    assert score_forms(ref, table).score == 1
    for wrong in ("-35.00", "−35.00", "45.00", ""):
        assert score_forms(ref, table.replace("35.00", wrong)).score < 1


@pytest.mark.parametrize("separator", [" / ", "\n"])
def test_a_malformed_year_or_an_entry_after_a_blank_still_counts(separator: str) -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "Renewal — " + k, "value": ""} for k in ("DD", "MM", "YYYY")]
    )
    assert ref
    line = "Renewal " + separator.join(["DD: [___]", "MM: <empty>", "YYYY: "])
    assert score_forms(ref, line + "[___]").score == 1
    for wrong in ("90138", "<empty> 2030"):
        assert [e.item for e in score_forms(ref, line + wrong).events if e.charged] == [2]


def test_numbered_controls_separate_column_ids_from_values() -> None:
    ref = Reference([Item("text", f"AB3 col. {col} — Storage fees") for col in (1, 2)], [], "rules")
    line = "| AB3 | Storage fees | 1 <empty> | 2 <empty> ,00 |"

    def charged(text: str) -> set[int]:
        return {ev.item for ev in score_forms(ref, text).events if ev.charged}

    assert not charged(line)
    for i in [1, 2]:
        assert i - 1 in charged(line.replace(f"{i} <empty>", f"{i} <empty> 48"))
        assert i - 1 in charged(line.replace(f"{i} <empty>", "78"))
    assert charged(line.replace(" <empty>", ""))
    assert charged(line + "\n" + line.replace("2 <empty>", "2 14"))


def test_lettered_column_keeps_the_amount_as_the_headers_move() -> None:
    ref = Reference(
        [Item("text", "4(a) Water bill — direct"), Item("text", "4(b) Water bill — indirect", value="3,270")],
        [],
        "rules",
    )
    head = "| Item | Cost | (a) Direct expenses | (b) Indirect expenses |"
    body = "| 4 | Water bill | <empty> | 3,270 |"
    md = head + "\n" + body

    def charged(text: str) -> set[int]:
        return {ev.item for ev in score_forms(ref, text).events if ev.charged}

    assert not charged(md)
    assert charged(md.replace("<empty> | 3,270", "3,270 | <empty>")) == {0, 1}
    assert charged(md.replace("(b)", "(a)"))
    assert charged(md.replace("3,270", "3,271")) == {1}
    assert charged(md.replace("Water bill", "Other bill"))
    assert charged(md + "\n" + body.replace("3,270", "4,010"))
    assert not charged(
        "| Item | Cost | (b) Indirect expenses | (a) Direct expenses |\n| 4 | Water bill | 3,270 | <empty> |"
    )


def test_table_title_before_a_coded_caption_cannot_shift_the_target_column() -> None:
    ref = Reference(
        [Item("text", "ZZ4 Office rental", value="73.50", location=FieldLocation(row="ZZ4", header="Total"))],
        [],
        "rules",
    )
    grid = "| | Entry | Tax | Total |\n| | ZZ4 Office rental | <empty> | 73.50 |"
    assert score_forms(ref, grid).score == 1
    for changed in (
        grid.replace("Tax | Total", "Total | Tax"),
        grid.replace("Tax", "Total"),
        grid.replace("73.50", "73.49"),
        grid + "\n| | ZZ4 Office rental | <empty> | 72.50 |",
    ):
        assert score_forms(ref, changed).score < 1


def test_period_list_requires_exact_owner_unit_and_single_answer_per_month() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": ["Part D", label], "value_type": "text", "value": v}
            for period, year, amount in [("MAR", "2021", "12.90"), ("OCT", "2022", "45.70")]
            for label, v in [(f"Details of rent: {period} (year)", year), (f"{period} rent £", amount)]
        ]
    )
    assert ref
    ref.page_text = "Part D - Payments"
    march = "    - **MAR 2021 £:** 12.90"
    october = "    - **OCT 2022 £:** 45.70"
    heading = "- **Part D - Payments:**\n  - **Details of rent (month and year):**\n"
    md = heading + march + "\n" + october

    def lost(text: str) -> set[int]:
        return {e.item for e in score_forms(ref, text).events if e.charged}

    assert not lost(md)
    # A second section cannot supply or contradict an earlier answer.
    assert not lost(md + "\n- **Part E:**\n" + march.replace("12.90", "99.70"))
    table = (
        "Part D\n<table><tr><th>Details of<br>rent (month and year)</th><td>OCT 2022</td><td>MAR 2021</td></tr>"
        "<tr><td></td><td>£ 45.70</td><td>£ 12.90</td></tr></table>"
    )
    assert not lost(table)
    assert lost(table.replace("12.90", "12.91")) == {2}
    assert not lost(heading + october + "\n" + march)
    assert not lost("Part D\nDetails of rent\nMAR 2021: £ 12.90\nOCT 2022: £ 45.70")
    assert lost(md.replace("2021", "2022")) == {1}
    assert lost(md.replace("12.90", "45.70")) == {2}
    assert lost(md.replace(march + "\n", "")) == {1, 2}
    for bad in (
        md.replace("MAR", "OCT"),
        md.replace("Part D", "Part C"),
        md.replace("Part D - Payments", "Part D - Part C - Payments"),
        md.replace("  - **Details", "- **Details"),
        md.replace(march, "  " + march),
        md.replace("12.90", "12.90\n      - **Amount:** 99.70"),
        md.replace("£", "$"),
        md.replace("£", ""),
        md.replace(march, march.lstrip()),
        md.replace("12.90", "12.90 £ 99"),
        md.replace("12.90", "12.90\n      - £ 99"),
    ):
        assert 2 in lost(bad)


def test_two_unit_list_entries_must_belong_to_their_checkbox() -> None:
    items = [Item("box", "Savings (SAV)", state=True), Item("box", "Bonds (BND)", state=False)]
    for code in ("SAV", "BND"):
        items.extend(
            [
                Item("text", f"{code} — Change to $"),
                Item("text", f"{code} — Change to %", value="15" if code == "SAV" else None),
            ]
        )
    ref = Reference(items, [], "rules")
    line = "\n  - **Change to $:** <empty>\n  - **or %:** "
    md = "- [x] Savings (SAV)" + line + "15\n- [ ] Bonds (BND)" + line + "<empty>"
    assert score_forms(ref, md).score == 1
    for altered in (
        md.replace("15", "25"),
        md.replace("15", "<empty>", 1) + "15",
        md.replace("15", "15\n  - or %: 10"),
        md.replace("15", "<empty>").replace("Bonds (BND)" + line + "<empty>", "Bonds (BND)" + line + "15"),
        md.replace("  - **or %:** 15", "- **or %:** 15"),
    ):
        assert score_forms(ref, altered).score < 1


def test_a_mixed_line_cannot_drop_the_second_value_when_the_first_is_blank() -> None:
    ref = Reference(
        [Item("text", "5.1 copies of the receipt."), Item("text", "5.2 visitors on the list.", value="3")], [], "rules"
    )
    line = (
        'I have <b>5.1</b> <input type="text"/> copies of the receipt. '
        'There were <b>5.2</b> <input type="text" value="3"/> visitors on the list.'
    )
    assert score_forms(ref, line).score == 1
    for i, changed in enumerate(
        (line.replace('type="text"/>', 'type="text" value="52"/>'), line.replace('"3"', '"6"'))
    ):
        assert {e.item for e in score_forms(ref, changed).events if e.charged} == {i}


@pytest.mark.parametrize("sep", [" ", "\n"])
def test_shared_number_owns_each_label_when_one_control_changes_to_a_value(sep: str) -> None:
    labels = ["Street", "District", "Town"]
    ref = Reference([Item("text", "26 " + x) for x in labels], [], "rules", page_text="  ".join(labels))
    line = sep.join(("26 Street: [___]", "District: <empty>", "Town: [___]"))
    assert score_forms(ref, line).score == 1
    for i, marker in enumerate(("[___]", "<empty>", "[___]")):
        edited = line.replace(labels[i] + ": " + marker, labels[i] + ": 87219")
        assert [(e.item, e.kind) for e in score_forms(ref, edited).events if e.charged] == [(i, "invented value")]


def test_a_later_prompt_quoting_the_last_column_cannot_absorb_its_numbered_answer() -> None:
    items = [Item("text", label) for label in ["22. Fees", "23. Dues", "24. Total"]]
    ref = Reference(items, [], "rules")
    line = "Fees\nDues\nTotal\n22. [___]\n23. [___]\n24. [___]\n25. All Total charges"
    assert score_forms(ref, line).score == 1
    for i, number in enumerate(("22.", "23.", "24.")):
        edit = line.replace(number + " [___]", number + " 13")
        assert [e.item for e in score_forms(ref, edit).events if e.charged] == [i]


def test_an_answer_next_to_a_rowspan_stays_with_its_own_caption() -> None:
    fields = [Item("text", label) for label in ("Fee", "Total", "Other", "Fee", "Name")]
    ref = Reference(fields, [], "tree")
    md = (
        '<table><tr><td>Fee</td><td rowspan="2">Total</td><td>Other</td></tr>'
        "<tr><td>Fee {}</td><td>Name</td></tr></table>"
    )
    assert score_forms(ref, md.format("")).score == 1
    assert [(e.item, e.kind) for e in score_forms(ref, md.format("770")).events] == [(3, "invented value")]


def test_html_metadata_keeps_the_same_two_answers_and_cannot_supply_a_missing_value() -> None:
    ref = Reference([Item("text", "Room", "B42"), Item("text", "Desk")], [], "rules")
    md = (
        'Room <input value="B42" type="text" size="4" id="r"/> '
        'Desk <input data-value="D77" style="width: 9em" type="text">'
    )
    assert score_forms(ref, md).field_accuracy == 1
    for wrong in (
        md.replace("B42", "D77"),
        md.replace('value="B42"', 'placeholder="B42"'),
        md.replace('value="B42"', 'value="B42" hidden'),
        md.replace('value="B42"', 'value="B42" value="D77"'),
        md.replace('data-value="D77"', 'name="B42" value="D77"'),
        md.replace('data-value="D77"', 'value="D77"').replace('value="B42"', 'name="B42"'),
    ):
        assert score_forms(ref, wrong).score < 1


def test_each_printed_column_retains_its_own_answer_under_a_numbered_prompt() -> None:
    labels = ["Origin locality", "District", "Station code"]
    heading = "Part 4. Transit\n3. Departure\n"
    ref = Reference(
        [Item("text", "Part 4. 3. " + name) for name in labels],
        [],
        "rules",
        page_text=heading + "  ".join(labels),
    )
    fields = [name + " [___]" for name in labels]
    md = heading + "  ".join(fields)
    assert score_forms(ref, md).field_accuracy == 1
    for i, label in enumerate(labels):
        for value in ("87219", '<input type="text" value="87219">'):
            changed = score_forms(ref, md.replace(fields[i], label + " " + value))
            assert [(e.item, e.kind) for e in changed.events] == [(i, "invented value")]
    removed = score_forms(ref, md.replace("  " + fields[-1], ""))
    assert [e.item for e in removed.events] == [2]


def test_conflicting_entries_inside_and_after_the_same_caption_fail_in_either_order() -> None:
    ref = Reference([Item("text", "3.a. Street Number and Name", "11 Square")], [], "rules")
    assert score_forms(ref, "3.a. Street Number 11 Square and Name").score == 1
    for first, second in [("11 Square", "22 Square"), ("22 Square", "11 Square")]:
        for first_value, last_value in [
            (first, second),
            (f'<input type="text" value="{first}">', f'<input type="text" value="{second}">'),
        ]:
            line = f"3.a. Street Number {first_value} and Name {last_value}"
            assert score_forms(ref, line).field_matches == {0: False}


def test_a_quantity_before_each_caption_cannot_be_borrowed_by_the_other_caption() -> None:
    ref = Reference([Item("text", "Facilities: Mirrors", "3"), Item("text", "Facilities: Doors", "8")], [], "rules")
    line = "Facilities: 3 Mirrors 8 Doors"
    assert score_forms(ref, line).field_accuracy == 1
    assert score_forms(ref, line.replace("3", "8")).field_matches == {0: False, 1: True}
    swapped = score_forms(ref, "Facilities: 8 Mirrors 3 Doors")
    assert swapped.field_matches == {0: False, 1: False}
    assert [s["reading"] for s in swapped.states] == ["8", "3"]


@pytest.mark.parametrize(("answer", "wrong"), [("1", "8"), ("North Bank", "South Bank")])
def test_repeated_values_do_not_hide_an_edit_to_a_later_inline_field(answer: str, wrong: str) -> None:
    captions = ["2.a. Origin", "2.b. Transit", "2.c. Destination"]
    ref = Reference([Item("text", name, answer) for name in captions], [], "rules")
    for template in ('<input type="text" value="{}">', "{}"):
        fields = [name + " " + template.format(answer) for name in captions]
        assert score_forms(ref, " ".join(fields)).field_accuracy == 1
        for i, name in enumerate(captions):
            edited = fields.copy()
            edited[i] = name + " " + template.format(wrong)
            result = score_forms(ref, " ".join(edited))
            assert [(e.item, e.kind) for e in result.events] == [(i, "wrong value")]
        fields[1] = captions[1] + " [___]"
        assert score_forms(ref, " ".join(fields)).field_matches == {0: True, 1: False, 2: True}


def test_a_parenthesized_field_number_cannot_supply_its_own_answer() -> None:
    ref = Reference([Item("text", "(1) Quantity", "1")], [], "rules")
    line = "(1) Quantity: "
    assert score_forms(ref, line + "1").score == 1
    for wrong in ("8", ""):
        assert [e.kind for e in score_forms(ref, line + wrong).events if e.charged] == [
            "wrong value" if wrong else "value lost"
        ]


def test_a_blank_date_cannot_clear_a_value_entered_on_the_line_above() -> None:
    ref = Reference([Item("text", k) for k in ("Middle name", "Month", "Day", "Year")], [], "rules")
    date = "\nMonth:\nDay:\nYear:"
    assert score_forms(ref, "Middle name:" + date).score == 1
    wrong = score_forms(ref, "Middle name: Camille" + date)
    assert [(e.item, e.kind) for e in wrong.events if e.charged] == [(0, "invented value")]


def test_two_signature_sections_keep_their_own_states_across_case_changes() -> None:
    ref = Reference(
        [Item("sig", "Signature", state=False, ctx="Parent"), Item("sig", "SIGNATURE", state=False, ctx="Student")],
        [],
        "rules",
    )
    result = score_forms(ref, "Parent\nSignature: [signed]\nStudent\nSIGNATURE: [___]")
    assert [(e.item, e.kind) for e in result.events if e.charged] == [(0, "signature invented")]


@pytest.mark.parametrize(
    "line",
    [
        "Shipment   Origin: {}   Destination: {}\nDispatch date: Monday",
        "<table><tr><td>Origin</td><td>{}</td><td>Destination</td><td>{}</td></tr></table>\nDispatch date: Monday",
        "<table><tr><td>Shipment   Origin: {}<br>Destination: {}<br>Dispatch date: Monday</td></tr></table>",
    ],
)
def test_a_swapped_answer_cannot_be_borrowed_from_the_previous_slot(line: str) -> None:
    for fields in (("Origin", "Destination"), ("Destination", "Origin")):
        values = {"Origin": "Sofia", "Destination": "Oslo", "Dispatch date": "Monday"}
        ref = Reference([Item("text", key, values[key]) for key in (*fields, "Dispatch date")], [], "rules")
        assert score_forms(ref, line.format("Sofia", "Oslo")).field_accuracy == 1
        for wrong in ("Sofia", "Brussels"):
            result = score_forms(ref, line.format("Oslo", wrong))
            assert result.field_matches == {0: False, 1: False, 2: True}
            assert {e.item for e in result.events if e.charged} == {0, 1}


def test_a_numbered_prompt_cannot_reuse_the_response_below_the_previous_instruction() -> None:
    ref = Reference(
        [Item("text", "1. File code", "AB123"), Item("text", "2. Desk code", "UV894")],
        [],
        "rules",
        page_text="1. File code (required) 2. Desk code",
    )
    row = "1. File code (required)\n{}\n2. Desk code\n{}"
    assert score_forms(ref, row.format("AB123", "UV894")).field_accuracy == 1
    assert score_forms(ref, row.format("UV894", "AB123")).field_accuracy == 0
    assert score_forms(ref, "AB123\n1. File code\nUV894\n2. Desk code").field_accuracy == 1


def test_zero_opacity_cannot_supply_a_missing_answer() -> None:
    ref = Reference([Item("text", "Room", "B42")], [], "rules")
    line = 'Room: <input type="text" style="opacity: {}; width: 3em" value="B42">'
    assert score_forms(ref, line.format("0.5 !important")).score == 1
    for hidden in ("0 !important", ".0", "0%"):
        assert score_forms(ref, line.format(hidden)).score < 1


def test_a_repeated_prompt_cannot_be_located_by_looking_up_the_expected_value() -> None:
    for towns in (("Leeds", "York"), ("York", "Leeds")):
        ref = Reference([Item("text", "Town", v) for v in (None, *towns)], [], "rules")
        result = score_forms(ref, "Town: Leeds")
        assert result.field_accuracy == 0
        assert result.field_matches[towns.index("Leeds") + 1] is None
        complete = score_forms(ref, f"Town: [___]\nTown: {towns[0]}\nTown: {towns[1]}")
        assert complete.field_accuracy == 1


def test_a_second_blank_label_cannot_erase_the_answer_before_it() -> None:
    for label, kind in (("Name", "text"), ("Signature", "sig")):
        ref = Reference([Item(kind, label)], [], "rules", page_text=f"{label} Date")
        assert score_forms(ref, f"{label}: [___] Date: [___]").score == 1
        for answer in ("Morgan", "[Signed]"):
            assert score_forms(ref, f"{label}: {answer} Date: [___]").score < 1


def test_repeated_signature_ties_follow_the_spelling_on_each_printed_line() -> None:
    ref = Reference(
        [
            Item("sig", "Approval", state=False, ctx="Parent"),
            Item("text", "Identification code", "4321"),
            Item("sig", "APPROVAL", state=False, ctx="Student"),
        ],
        [],
        "rules",
        page_text="Approval Identification code APPROVAL Date",
    )
    for owner in (0, 2):
        lines = [ref.items[i].label + (": [Signed]" if i == owner else ": [___]") for i in (0, 2)]
        for pair in (lines, lines[::-1]):
            result = score_forms(ref, "Identification code: 4321\n" + "\n".join(pair))
            assert [(e.item, e.kind) for e in result.events if e.charged] == [(owner, "signature invented")]
