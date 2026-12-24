"""Printed amount templates and neighbouring totals."""

from parse_bench.evaluation.metrics.parse.forms_v2 import (
    FieldLocation,
    Item,
    Reference,
    forms_reference,
    reference_from_rules,
    score_forms,
)


def test_total_needs_both_preceding_row_ids_and_a_stable_numeric_column() -> None:
    loc = {"header": "2 Tax", "row": "A53"}
    rule = {"type": "form_field", "label": "A53 Total (A51 + A52)", "id": "total", "value": "515"}
    ref = forms_reference({"field_locations": {"total": loc}}, [rule])
    assert ref
    md = (
        "|Line|Title|Base|Tax|\n|---|---|---|---|\n|A50|Car|75|15|\n\n"
        "|A51|Subtotal|2500|500|\n|---|---|---|---|\n|A52|Adjustment||15|\n|A53|Total (A51 + A52)||515|"
    )
    assert score_forms(ref, md).score == 1
    for wrong in (
        md.replace("515", "505"),
        md.replace("||515", "|515|"),
        md.replace("|A51|", "|A49|"),
        md.replace("A51 + A52", "A51 + A50"),
        md.replace("|Tax|", "|Base|"),
        md + "\n\n" + md,
    ):
        assert score_forms(ref, wrong).score < 1


def test_numbered_cents_masks_belong_to_their_own_cells_under_a_shared_row_code() -> None:
    loc = {str(n): {"anchor": "P12", "option": str(n)} for n in (4, 5)}
    rules = [
        {"id": "4", "type": "form_field", "label": "Fee before tax", "value": "450"},
        {"id": "5", "type": "form_field", "label": "Fee after tax", "value": ""},
    ]
    ref = forms_reference({"field_locations": loc}, rules)
    assert ref
    md = (
        '<table><tr><td rowspan="2">P12</td><td>Other fees</td><td>2 ,00</td><td>3 ,00</td></tr>'
        "<tr><td>Reporting duties under articles 4 and 5</td><td>4 450,00</td><td>5 ,00</td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    for wrong in (
        md.replace("450", "451"),
        md.replace(">5 ,00", ">5 0,00"),
        md.replace(">4 450,00</td><td>5 ,00", ">4 ,00</td><td>5 450,00"),
        md.replace(">5 ,00", ">4 ,00"),
        md.replace("P12", "P11"),
        md + md,
    ):
        assert score_forms(ref, wrong).score < 1


def test_leading_blank_cannot_shift_a_delimited_amount_row() -> None:
    rules = [
        {"type": "form_field", "label": "Taxable fees — A", "id": "a", "value": "16"},
        {"type": "form_field", "label": "Taxable fees — B", "id": "b", "value": "32"},
    ]
    row = {"row": "Taxable fees", "width": 2}
    ref = reference_from_rules(rules, locations={"a": dict(row, column=1), "b": dict(row, column=2)})
    assert ref
    output = "Taxable fees: 16 + 32"
    assert score_forms(ref, output).score == 1
    assert score_forms(ref, "Taxable fees: [___] + 16 + 32").score < 1


def test_repeated_caption_requires_adjacent_slot_for_each_printed_column() -> None:
    items = [
        Item("text", name, location=FieldLocation(anchor="5 Starting balance", width=2, column=j))
        for j, name in enumerate(["Balance status", "Balance amount"], 1)
    ]
    ref = Reference(items, [], "rules")
    line = "- **5 Starting balance:** [___]"
    form = line + "\n" + line
    assert score_forms(ref, form).score == 1
    for j in [0, 1]:
        lines = [line, line]
        lines[j] = line.replace("[___]", "12")
        assert {e.item for e in score_forms(ref, "\n".join(lines)).events if e.charged} == {j}
    for wrong in (line, form + "\n" + line, line + "\n6 Unrelated\n" + line):
        assert score_forms(ref, wrong).score < 1


def test_bare_list_amount_must_follow_all_options_in_order() -> None:
    loc = FieldLocation(anchor="Whole period/ Part period", after=True)
    ref = Reference([Item("text", "Reporting year", location=loc)], [], "rules")
    form = "- **Whole period/ Part period:**\n  - [ ] Whole period\n  - [ ] Part period\n  - : [___]"
    assert score_forms(ref, form).score == 1
    for wrong in (form.replace("[___]", "2032"), form.replace("[ ] Part period", "[ ] Other"), form + "\n  - : 100"):
        assert score_forms(ref, wrong).score < 1


def test_mark_or_separator_does_not_count_as_a_second_empty_text_slot() -> None:
    items = [
        Item("text", name, location=FieldLocation(anchor="Start - End", width=2, column=j))
        for j, name in enumerate(("Start year", "End year"), 1)
    ]
    ref = Reference(items, [], "rules")
    for row in ("Start - End: [___] - [___]", "Start - End: ___ ___"):
        assert score_forms(ref, row).score == 1
    for row, wrong in (
        ("Start - End: [x] [___]", {0}),
        ("Start - End: [___] -", {1}),
        ("Start - End: - -", {0, 1}),
        ("Start - End\n[___]\n[x]", {1}),
    ):
        assert {e.item for e in score_forms(ref, row).events if e.charged} == wrong


def test_full_caption_code_and_margin_own_one_amount_under_a_spanning_stub() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "41375 (125) Deductible fees (use worksheet A)", "value": "509.26"}]
    )
    assert ref
    output = (
        '<table><tr><td colspan="7">Previous row</td><td rowspan="2"></td></tr>'
        '<tr><td colspan="3">Deductible fees (use worksheet A)</td>'
        "<td>41375</td><td>+ 509.26</td><td></td><td>•125</td></tr></table>"
    )
    assert score_forms(ref, output).score == 1
    for old, new in (("509.26", "510.44"), ("509.26", ""), ("125", "153"), ("41375", "41376")):
        assert score_forms(ref, output.replace(old, new)).score < 1


def test_annotated_alternative_can_interrupt_its_question_without_stealing_a_mark() -> None:
    caption = "Enter the date you moved here. If you have lived here since opening, mark the box."
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": [caption, "Year Day"], "id": "date", "value": ""},
            {"type": "form_field", "label": "Since opening", "value_type": "checkbox", "value": True},
        ],
        locations={"date": {"anchor": caption + " Year Day", "until": "or"}},
    )
    assert ref
    ref.page_text = (
        "Enter the date you moved here. If you have or Since opening\nlived here since opening, mark the box. Year Day"
    )
    output = (
        "Enter the date you moved here. If you have or [x] Since opening "
        "lived here since opening, mark the box. Year Day"
    )
    assert not any(e.item == 2 and e.charged for e in score_forms(ref, output).events)
    for wrong in ("[ ]", "", "[ ] Since opening [x]"):
        assert any(e.item == 2 and e.charged for e in score_forms(ref, output.replace("[x]", wrong)).events)


def test_percentage_inputs_require_the_printed_expression_and_a_separate_row_number() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "Original price ²", "value": "710.50"},
            {"type": "form_field", "label": "19 (× 60%)", "value": "435.00"},
        ]
    )
    assert ref
    ref.page_text = "Original price 2 ► × 60% = 19"
    output = "Original price 2\n710.50 × 60% = 435.00\n19"
    assert score_forms(ref, output).score == 1
    for i, amount in enumerate(("710.50", "435.00")):
        assert {e.item for e in score_forms(ref, output.replace(amount, "100.00")).events if e.charged} == {i}
    for old, new in (("19", "18"), ("60%", "40%"), ("435.00", "")):
        changed = score_forms(ref, output.replace(old, new))
        assert {e.item for e in changed.events if e.charged} == {1}


def test_list_footnote_is_not_the_row_number_above_an_amount() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "42 [Initial price × amount 3] ÷ 50 ⁷", "value": "135.00"}]
    )
    assert ref
    ref.page_text = "[Initial price × amount 3] ÷ 50 7 = 42"
    output = "- **[7] [Initial price × amount 3] ÷ 50**:\n- : [42] = 135.00"
    assert score_forms(ref, output).score == 1
    for old, new in (("135.00", "171.00"), ("42", "41"), ("[7]", "[3]")):
        assert score_forms(ref, output.replace(old, new)).score < 1


def test_identically_named_date_above_the_section_is_not_an_invented_answer() -> None:
    ref = forms_reference(
        {"field_locations": {"d": {"anchor": "In kind", "until": "Other benefits"}}},
        [{"type": "form_field", "label": ["In kind benefits", "Since"], "id": "d", "value_type": "text", "value": ""}],
    )
    assert ref
    lines = "18 Cash benefits\nSince 07/03/2026\n19 In kind benefits\n{}\n23 Other benefits"
    omitted = score_forms(ref, lines.format(""))
    assert [e.kind for e in omitted.events if e.charged] == ["empty field omitted"]
    assert score_forms(ref, lines.format("Since [___]")).score == 1
    wrong = score_forms(ref, lines.format("Since 07/03/2026"))
    assert [e.kind for e in wrong.events if e.charged] == ["invented value"]


def test_unnumbered_caption_cannot_override_a_conflicting_numbered_answer() -> None:
    ref = forms_reference(
        {"field_locations": {"city": {"anchor": "City"}}},
        [{"type": "form_field", "label": "14 City", "id": "city", "value_type": "text", "value": "Munich"}],
    )
    assert ref
    assert score_forms(ref, "City Munich").score == 1
    assert score_forms(ref, "City Munich\n14 City Cologne").score < 1
    assert score_forms(ref, "15 City Munich").score < 1


def test_box_before_its_caption_cannot_borrow_the_next_balance() -> None:
    ref = forms_reference(
        {"printed_text": "box 1.7 minus box 1.8\nNet assets 1.9 £\nSecond section details"},
        [
            {
                "type": "form_field",
                "label": "Net assets 1.9",
                "printed_value_prefix": "box 1.7 minus box 1.8",
                "value": "210",
            }
        ],
    )
    assert ref
    md = "1.8 £ 77\n1.9 £ 210\nNet assets\n## Second section details\n1.10 £ 210"
    assert score_forms(ref, md).score == 1
    for wrong in ("1.9 £ 42", "1.9 £", "1.9 £ 210 £ 42", "£ 42\n1.9 £ 210", "1.9 £ 42\n1.9 £ 210", "1.8 £ 210"):
        assert score_forms(ref, md.replace("1.9 £ 210", wrong)).score < 1


def test_later_day_cannot_detach_an_email_from_its_exact_caption() -> None:
    ref = forms_reference(
        {"printed_text": "Day\nAddress\nEmail address (optional)\nFor office use only\nDay"},
        [
            {"type": "form_field", "label": "Day", "value": "18"},
            {"type": "form_field", "label": "Address", "value": "Main Street"},
            {"type": "form_field", "label": "Email address (optional)", "value": "foo@site.net"},
        ],
    )
    assert ref
    md = "Email address (optional)\nfoo@site.net\nFor office use only\nDay"

    def charged(text: str) -> set[int]:
        return {e.item for e in score_forms(ref, text).events if e.charged}

    assert charged(md) == {0, 1}
    for wrong in ("bar@site.net", "foo@site.net\nbar@site.net", "bar@site.net\nfoo@site.net", "foo@site.net\nother"):
        assert 2 in charged(md.replace("foo@site.net", wrong))
