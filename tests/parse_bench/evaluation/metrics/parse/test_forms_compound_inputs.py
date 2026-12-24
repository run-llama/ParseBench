"""Components of a shared field still require an unambiguous owner."""

from parse_bench.evaluation.metrics.parse.forms_v2 import (
    FieldLocation,
    Item,
    Reference,
    clean_text,
    reference_from_rules,
    score_forms,
)


def test_repeated_signing_place_ignores_address_and_requires_both_hints() -> None:
    rules = []
    locations = {}
    lines = []
    for owner, place in (("Main applicant", "Brampton, ON"), ("Witness", "Richmond, BC")):
        rules.append({"type": "form_field", "id": owner, "label": [owner, "Place signed"], "value": place})
        locations[owner] = {"prefix": owner, "anchor": "Place signed", "header": "City\nProvince"}
        lines.append(
            f"## {len(lines) + 1} {owner}\nAddress\nCity: Ottawa\nProvince: ON\n"
            f"Place signed\nCity: {place}\nProvince: [___]"
        )
    r = reference_from_rules(rules, locations=locations)
    assert r
    md = "\n".join(lines)
    assert score_forms(r, md).score == 1
    assert score_forms(r, "\n".join(reversed(lines))).score == 1
    assert score_forms(r, md.replace("Brampton, ON\nProvince: [___]", "Brampton,\nProvince: ON")).score == 1
    for changed in (
        md.replace("Brampton, ON", "Richmond, BC"),
        md.replace("Brampton, ON\nProvince: [___]", "[___]\nProvince: Brampton, ON"),
        md.replace("Province: [___]", "Province: QC", 1),
        md.replace("Province: [___]", "", 1),
        md.replace("City: Brampton, ON", "City: Brampton, ON\nCity: Ottawa"),
        md.replace("Province: [___]", "Province: [___]\nPlace signed: Montreal, QC", 1),
    ):
        assert {e.item for e in score_forms(r, changed).events if e.charged} == {1}


def test_account_parts_below_a_spanning_heading_keep_their_literal_separator() -> None:
    heading = "5. Account code"
    r = reference_from_rules(
        [{"type": "form_field", "id": "code", "label": heading, "value": "0197 CD 082"}],
        locations={"code": {"header": heading, "width": 9, "unit": "CD"}},
    )
    assert r
    table = (
        '<table><tr><th>Company</th><th colspan="2">5. Account code</th></tr>'
        "<tr><td>7101</td><td>0197</td><td>CD 082</td></tr></table>"
    )
    for md in (table, heading + "\n\n0197\n\nCD 082"):
        assert score_forms(r, md).score == 1
        for wrong in ("AB 082", "CD 802", "082", ""):
            assert score_forms(r, md.replace("CD 082", wrong)).score < 1
        assert score_forms(r, md.replace("0197", "7101")).score < 1


def test_complete_date_is_read_in_box_order_without_borrowing_an_adjacent_answer() -> None:
    heading = "8. Arrival date"
    r = reference_from_rules(
        [{"type": "form_field", "id": "arrival", "label": heading, "value": "22 08 2017"}],
        locations={"arrival": {"header": heading, "width": 8}},
    )
    assert r
    for md in (
        heading + "\n - : 22\n - : 08\n - : 2017\n9. Apartment: 2017",
        heading + " Day: 22 Month: 08 Year: 2017",
        "<table><tr><td>8.</td><td>Arrival date</td><td>2 2</td><td>0 8</td><td>2 0 1 7</td></tr></table>",
    ):
        assert score_forms(r, md).score == 1
        for year in ("2017", "2 0 1 7"):
            if year in md:
                for wrong in ("", "2018"):
                    assert score_forms(r, md.replace(year, wrong, 1)).score < 1


def test_bold_tex_caption_owns_only_complete_adjacent_date_parts() -> None:
    heading = "Deadline for receipt"
    ref = reference_from_rules(
        [{"type": "form_field", "id": "due", "label": heading, "value": "23/07/2018"}],
        locations={"due": {"header": heading, "width": 8}},
    )
    assert ref
    title = r"$ \textbf{Deadline for receipt:} $"
    date = "23\n\n/\n\n07\n\n/ 2018"
    md = title + "\n\n" + date
    assert score_forms(ref, md).score == 1
    for replacement in ("23 / 07", "23 / 07\nOther date: 2018", "23 / 07 / 2019", "2 / 307 / 2018"):
        assert score_forms(ref, md.replace(date, replacement)).score < 1
    assert score_forms(ref, md + "\n" + md.replace("2018", "2017")).score < 1


def test_numbered_captions_keep_explicit_html_blanks_after_margin_numbers_are_detached() -> None:
    ref = Reference([Item("text", "1 Company"), Item("text", "2 Branch")], [], "rules")
    line = '<p>1<br/>2<br/>3<br/>4</p>\n<p>Company <input type="text"/></p>\n<p>Branch <input type="text"/></p>'
    assert score_forms(ref, line).score == 1
    wrong = line.replace("Branch <input", 'Branch <input value="123"')
    assert {e.item for e in score_forms(ref, wrong).events if e.charged} == {1}


def test_labelled_html_slots_keep_independent_answers_and_superscript_units() -> None:
    ref = Reference([Item("text", "Lot", "188"), Item("text", "Section"), Item("text", "Area (m2)", "23")], [], "rules")
    row = (
        '<p>Lot: <input type="text" value="188"/> Section: <input type="text"/> '
        'Area (m<sup>2</sup>): <input type="text" value="23"/></p>'
    )
    assert score_forms(ref, row).score == 1
    for wrong, idx in (
        (row.replace("188", "88"), 0),
        (row.replace("Section: <input", 'Section: <input value="9"'), 1),
        (row.replace("23", "32"), 2),
    ):
        assert idx in {e.item for e in score_forms(ref, wrong).events if e.charged}


def test_separate_digit_boxes_accept_a_spare_final_cell_and_reject_internal_gaps() -> None:
    ref = Reference([Item("text", "Weight", "136")], [], "rules")
    digit = '<input type="text" value="{}"/>'

    def row(sequence: str) -> str:
        return "<p>Weight " + " ".join(digit.format(ch.strip()) for ch in sequence) + "</p>"

    assert score_forms(ref, row("136 ")).score == 1
    for bad in ("13 6", "1369", "163", "13", "1x6"):
        assert score_forms(ref, row(bad)).score < 1


def test_html_text_control_reads_its_own_answer_and_keeps_cell_boundaries() -> None:
    ref = Reference([Item("text", "Site", "Oak & Ash"), Item("text", "Code", "61")], [], "rules")
    line = """<p>Site <input type="text" value="Oak &amp; Ash"/></p>"""
    table = """<table><tr><td>Code</td><td><input value='61' type='text'></td></tr></table>"""
    assert score_forms(ref, line + "\n" + table).score == 1
    assert {e.item for e in score_forms(ref, line + "\n" + table.replace("61", "16")).events if e.charged} == {1}
    swapped = line.replace("Oak &amp; Ash", "61") + "\n" + table.replace("61", "Oak &amp; Ash")
    assert {e.item for e in score_forms(ref, swapped).events if e.charged} == {0, 1}


def test_html_text_controls_do_not_turn_literals_or_metadata_into_box_states_or_answers() -> None:
    literal = '<input type="text" value="&lt;x&gt; &amp;amp; [x] &quot;radio&quot;">'
    assert clean_text(literal).strip() == '<x> &amp; [x] "radio"'
    for field in (
        '<input type="hidden" value="123">',
        '<input type="text" hidden value="123">',
        '<input type="text" value="123" style="display:none">',
        '<input type="text" placeholder="123">',
        '<input type="text" name="123">',
        '<input type="text" value="123" value="321">',
        '<input type="text" value="123"/><input type="text" value="456"/>',
        '&lt;input type="text" value="123"&gt;',
    ):
        assert "123" not in clean_text(field)


def test_inline_controls_read_separately_and_preserve_explicit_empty_second_slot() -> None:
    ref = Reference([Item("text", "Primary", "Alice"), Item("text", "Alternate")], [], "rules")
    line = '<p>Primary <input type="text" value="Alice"/> Alternate <input type="text"/></p>'
    assert score_forms(ref, line).score == 1
    swapped = line.replace(' value="Alice"', "").replace(
        'Alternate <input type="text"', 'Alternate <input type="text" value="Alice"'
    )
    assert {e.item for e in score_forms(ref, swapped).events if e.charged} == {0, 1}
    single = Reference([Item("text", "Primary", "Alice")], [], "rules")
    adjacent = 'Primary <input type="text"/><input type="text" value="Alice"/>'
    assert score_forms(single, adjacent).score < 1


def test_inline_heading_keeps_each_digit_in_its_own_slot() -> None:
    fields = [
        Item(
            "text",
            f"Code ({i})",
            value,
            location=FieldLocation(anchor="5. Route", option="Code", column=i, width=3, after=True),
        )
        for i, value in enumerate("227", 1)
    ]
    ref = Reference(fields, [], "rules")
    line = "5. Route Code 2 2 7"
    assert score_forms(ref, line).score == 1
    assert {e.item for e in score_forms(ref, line.replace("2 7", "7 2")).events if e.charged} == {1, 2}
    for bad in (line[:-2], line + " 6", line + "\n" + line):
        assert score_forms(ref, bad).score < 1


def test_empty_underlined_comb_never_erases_embedded_or_following_digits() -> None:
    ref = reference_from_rules([{"type": "form_field", "label": "Start", "value_type": "text", "value": ""}])
    assert ref
    text = r"<table><tr><td>Start<br>$ \underline{| | | | |} $</td></tr></table>"
    assert score_forms(ref, text).score == 1
    assert score_forms(ref, text.replace("| |", "|2|", 1)).score < 1
    assert score_forms(ref, text.replace("} $", "} $ 2001")).score < 1


def test_em_space_between_inputs_does_not_invent_a_value() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": label, "value_type": "text", "value": ""}
            for label in ("Tax office", "Street name")
        ]
    )
    assert ref
    line = "Tax office _____ &emsp; Street name _____"
    assert score_forms(ref, line).score == 1
    assert score_forms(ref, line.replace("_____", "Elm", 1)).score < 1


def test_answers_above_two_captions_keep_their_own_slots() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "Contact 1 — Office — " + label, "value_type": "text", "value": ""}
            for label in ("Region", "Municipality")
        ]
    )
    assert ref
    md = (
        "<table><tr><th></th><th>Contact 1</th></tr>"
        "<tr><td>Office</td><td>______ &emsp; __________<br>Region &emsp; Municipality</td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    for where, edited in enumerate(("Paris &emsp; __________", "______ &emsp; Paris")):
        result = score_forms(ref, md.replace("______ &emsp; __________", edited))
        assert {e.item for e in result.events if e.charged} == {where}


def test_separate_blank_date_row_needs_its_complete_caption_and_all_eight_guide_cells() -> None:
    base = "1 When did your enrollment start? From"
    guide = "D D M M Y Y Y Y"
    ref = reference_from_rules([{"type": "form_field", "label": f"{base} {guide}", "value": ""}])
    assert ref
    line = base + "\n[blank date field]\n" + guide
    assert score_forms(ref, line).score == 1
    assert score_forms(ref, line.replace("[blank date field]", "□ □ . □ □ . □ □ □ □")).score == 1
    grid = base + "\n<table><tr>" + "<td></td>" * 8 + "</tr><tr>"
    grid += "".join(f"<td>{c}</td>" for c in guide.split()) + "</tr></table>"
    assert score_forms(ref, grid).score == 1
    for wrong in (
        line.replace("[blank date field]", "12.07.2030"),
        line.replace("[blank date field]", "[redacted]"),
        line.replace("[blank date field]", "□ □ □ ☒ □ □ □ □"),
        grid.replace("<td></td>", "<td>1</td>", 1),
        grid.replace("<td></td>", "", 1),
        grid.replace("<td>Y</td>", "<td>D</td>", 1),
    ):
        assert score_forms(ref, wrong).score < 1


def test_inline_controls_do_not_hide_competing_answers_after_a_conjunction() -> None:
    tax = Item("text", "Tax", "20")
    single = Reference([tax], [], "rules")
    line = 'Tax: <input type="text" value="20"> Balance: <input type="text" value="65">'
    both = Reference([tax, Item("text", "Balance", "65")], [], "rules")
    assert score_forms(both, line).score == 1
    assert score_forms(both, line.replace("65", "56")).score < 1
    for gap in ("or", "amended to", "correction:"):
        assert score_forms(single, line.replace("Balance:", gap)).score < 1


def test_unannotated_inline_column_must_be_printed_next_to_its_owner() -> None:
    ref = Reference([Item("text", "Tax", "20")], [], "rules", page_text="Tax  7.b.  Balance\nPaid  or")
    line = 'Tax: <input type="text" value="20"> 7.b. Balance: <input type="text" value="65">'
    assert score_forms(ref, line).score == 1
    assert score_forms(ref, line.replace("7.b. Balance:", "or")).score < 1
    assert score_forms(ref, line.replace("20", "65")).score < 1


def test_wrapped_single_caption_permits_only_a_spare_empty_control() -> None:
    ref = Reference([Item("text", "3.a. Street Number and Name", "11 Square")], [], "rules")
    line = '3.a. Street Number <input type="text" value="11 Square"/> and Name <input type="text"/>'
    assert score_forms(ref, line).score == 1
    assert score_forms(ref, line.replace('type="text"/>', 'type="text" value="22 Square"/>')).score < 1


def test_split_code_cells_stop_at_the_next_field_and_keep_empty_record_ownership() -> None:
    labels = ["Prefix", "Zone", "Plot"]
    rules = [
        {"type": "form_field", "label": f"2.3 Property {n} — {label}", "value": answer}
        for n, values in enumerate((("000", "BZ", "021"), ("", "", "")), 1)
        for label, answer in zip(labels, values, strict=True)
    ]
    ref = reference_from_rules(rules)
    assert ref
    output = (
        "| Prefix : | 0 | 0 | 0 | Zone : | B | Z | Plot : | 0 | 2 | 1 |\n"
        "| Prefix : |   |   |   | Zone : |   |   | Plot : |   |   |   |"
    )

    def errors(text: str) -> set[int]:
        return {e.item for e in score_forms(ref, text).events if e.charged}

    assert not errors(output)
    for wrong in ("Z | B", "B | X", "B |  ", "B | Z | Q", "B |   | Z"):
        assert errors(output.replace("B | Z", wrong)) == {1}
    assert errors(output.replace("0 | 0 | 0", "O | O | O")) == {0}
    assert errors(output.replace("0 | 2 | 1", "O | 2 | 1")) == {2}
    assert errors(output.replace("Zone : |   |   |", "Zone : |   | X |")) == {4}
    assert errors(output.replace("B | Z | Plot : | 0", "B |   | Plot : | Z")) == {1, 2}


def test_empty_first_control_preserves_an_independently_labelled_second_value() -> None:
    ref = Reference([Item("text", "Address line", "Central Avenue"), Item("text", "Region", "North")], [], "rules")
    line = 'Address line\n<input type="text" value=""/> <input type="text" value="Region North"/>'
    assert {e.item for e in score_forms(ref, line).events if e.charged} == {0}
    assert {e.item for e in score_forms(ref, line.replace("North", "East")).events if e.charged} == {0, 1}
