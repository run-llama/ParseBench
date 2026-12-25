"""Repeated sections and boundaries between related prompts."""

from parse_bench.evaluation.metrics.parse.forms_v2 import (
    FieldLocation,
    Item,
    Reference,
    forms_reference,
    reference_from_rules,
    score_forms,
)


def test_multiline_response_uses_entire_ruled_area_and_rejects_shifted_rows() -> None:
    def field(name: str, row: int, span: int) -> Item:
        return Item(
            "text",
            name,
            location=FieldLocation(
                anchor="Start", header="Comments", column=2, width=2, body_row=row, body_rows=4, body_span=span
            ),
        )

    ref = Reference([field("First activity", 1, 2), field("Second activity", 3, 2)], [], "rules")
    head = "<table><tr><th>Start</th><th>Comments</th></tr>"
    row = "<tr><td></td><td>{}</td></tr>"
    blank = row.format("")
    assert score_forms(ref, head + blank * 4 + "</table>").score == 1
    for i in range(4):
        md = head + blank * i + row.format("Unexpected") + blank * (3 - i) + "</table>"
        assert {e.item for e in score_forms(ref, md).events if e.charged} == {i // 2}
    for bad in [blank * 3, blank * 5, blank * 3 + row.format("[x]"), blank * 3 + '<tr><td colspan="2"></td></tr>']:
        assert score_forms(ref, head + bad + "</table>").score < 1
    overlap = Reference([field("First activity", 1, 3), field("Second activity", 3, 2)], [], "rules")
    assert score_forms(overlap, head + blank * 4 + "</table>").score < 1


def test_margin_note_beside_next_panel_does_not_extend_an_address() -> None:
    loc = FieldLocation(anchor="Service address", until="8 Next panel", body_span=3)
    ref = Reference([Item("text", "Address", value="22 Oak Road", location=loc)], [], "rules")
    md = (
        "<table><tr><td>First note</td><td>7 Service address: 22 Oak Road</td></tr>"
        "<tr><td>Instructions for the next panel only</td><td>8 Next panel</td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("22", "23")).score < 1
    assert score_forms(ref, md.replace("Road", "Road<br/>extra@example.com")).score < 1


def test_a_mark_on_the_option_below_a_coded_amount_belongs_to_that_option() -> None:
    owner, option = "(A2) Benefit amount", "No such income"
    ref = Reference([Item("box", option, ctx=owner, state=True)], [], "rules", page_text=f"{owner} (USD) {option}")
    md = "- [ ] [A2] Benefit amount\n- [x] No such income\n- (USD): [___]"
    assert score_forms(ref, md).score == 1
    for wrong in (md.replace("[x]", "[ ]"), md.replace("[ ]", "[x]"), md + "\n" + md.replace("[x]", "[ ]")):
        assert score_forms(ref, wrong).score < 1


def test_a_numbered_owner_record_can_wrap_or_lose_spaces_between_its_captions() -> None:
    fields = [
        Item("text", f"Client({n}) {caption}", value=answer if n == 1 else None)
        for n in (1, 2)
        for caption, answer in [("Name:", "Mina Lee"), ("ID number", None), ("Reference:", "721")]
    ]
    ref = Reference([*fields, Item("sig", "Client(2) Signature (1)", state=False)], [], "rules")
    header = "<table><tr><th></th><th>Signature</th></tr>"
    first = "<tr><td>Client(1)Name: Mina LeeID number Reference: 721</td><td>(1) Mina</td></tr>"
    empty = (
        "<tr><td>Client(2) Name:</td><td>(1)</td></tr>"
        "<tr><td>ID number</td><td></td></tr>"
        "<tr><td>Reference:</td><td>(2)</td></tr>"
    )
    md = header + first + empty + "</table>"

    def lost(text: str) -> set[int]:
        return {e.item for e in score_forms(ref, text).events if e.charged and 0 <= e.item < 6}

    assert not lost(md)
    assert lost(md.replace("LeeID", "LiuID")) == {0}
    assert lost(md.replace("ID number</td>", "ID number 321</td>")) == {4}
    assert {2, 5} <= lost(md.replace("721", "").replace("Reference:</td>", "Reference: 721</td>"))
    assert lost(md.replace("Client(2)", "Client(1)"))
    mixed = md.replace("Name: Mina LeeID number Reference: 721", "Name: Mina Lee ID number Reference:")
    mixed = mixed.replace("<th>Signature", "<th></th><th>Signature").replace("<td>(1) Mina", "<td>721</td><td>(1) Mina")
    assert {1, 2} <= lost(mixed)


def test_a_caption_leader_does_not_consume_either_owner_input() -> None:
    owners = ["Primary member", "Other member (if applicable)"]
    items = [
        Item("text", owner + " — Town", location=FieldLocation(anchor=owner, row="Town", column=j, width=3))
        for j, owner in enumerate(owners, 2)
    ]
    ref = Reference(items, [], source="rules")
    md = "**Primary member**\n\n**Other member (if applicable)**\n\nTown: [___] [___] [___]"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md[:-6]).score == 1
    for j, bad in enumerate(("[___] Paris [___]", "[___] [___] Paris")):
        result = score_forms(ref, md.replace("[___] [___] [___]", bad))
        assert [e.item for e in result.events if e.charged] == [j]
    for wrong in (md[:-12], md + " [___]", md + "\nTown: [___] Lyon [___]", md.replace("Other", "Primary")):
        assert score_forms(ref, wrong).score < 1


def test_omitted_unit_needs_a_complete_adjacent_sibling_with_the_same_columns() -> None:
    items = [
        Item(
            "text",
            owner + " — " + header,
            location=FieldLocation(anchor=owner, header=header, column=j, width=2, body_row=1, body_rows=1),
        )
        for owner in ("Primary", "Secondary")
        for j, header in enumerate((owner, "(%)"), 1)
    ]
    ref = Reference(items, [], source="rules")
    first = "|Primary|(%)|\n|---|---|\n| | |\n\n"
    second = "|Secondary| |\n|---|---|\n| | |"
    assert score_forms(ref, first + second).score == 1
    for wrong in (
        first.replace("(%)", "") + second,
        first + second.replace("Secondary| ", "Secondary|$"),
        first + second[:-2] + "8|",
        first + "Other charges\n" + second,
        first + first + second,
    ):
        assert any(e.charged and e.item == 3 for e in score_forms(ref, wrong).events)


def test_reordered_signers_own_their_own_names_and_dates() -> None:
    names = ["Name of first witness", "Name of second witness", "Name of third witness"]
    fields = []
    for j, name in enumerate(names):
        if j == 2:
            fields.append(Item("text", name))
        fields.append(Item("anchor", name, role="context"))
        if j == 2:
            fields.append(Item("sig", "Signature", state=False, ctx=name))
        fields.append(Item("text", "Date signed", value=("01022020", "05032021", None)[j], ctx=name))
    ref = Reference(fields, [], "rules")
    third = names[2] + ": [___]\nSignature: [___]\nDate signed: [___]"
    second = names[1] + ": Terry\nSignature: <signature>\nDate signed: 05 03 2021"
    md = names[0] + ": Sam\nSignature: <signature>\nDate signed: 01 02 2020\n" + third + "\n" + second
    assert score_forms(ref, md).score == 1
    for target, wrong in (
        (3, md.replace("05 03 2021", "01 02 2020")),
        (4, md.replace("[___]", "Casey", 1)),
        (7, md.replace("Date signed: [___]", "Date signed: 05 03 2021")),
        (3, md.replace(second, second.split("\nDate")[0])),
    ):
        assert any(e.charged and e.item == target for e in score_forms(ref, wrong).events)


def test_an_option_mark_inside_a_wrapped_caption_requires_the_full_coded_prompt() -> None:
    prompt = "(iv) Please select this category for new orders only. Include a signed copy."
    loc = FieldLocation(anchor="Include a signed copy.", option="iv", after=True)
    ref = Reference([Item("box", "(iv)", state=True, ctx=prompt, location=loc)], [], "rules")
    md = prompt.replace("for new", "for\n✓\nnew") + " (iv)"
    assert score_forms(ref, md).score == 1
    for wrong in (md.replace("✓", "☐"), md.replace("✓", ""), md[:-5], md + "\n" + md.replace("✓", "☐")):
        assert score_forms(ref, wrong).score < 1


def test_a_printed_amount_mask_belongs_only_to_its_inline_owner() -> None:
    title = "Cost of heating equipment"
    owners = ["Primary", "Partner or spouse"]
    fields = [
        Item("text", title + " — " + name, location=FieldLocation(number="9", anchor=title, option=name))
        for name in owners
    ]
    ref = Reference(fields, [], "rules")
    row = title + ": Primary `, .00` | Partner `, .00`"
    md = "9 - Deductions\n\n|" + row + "|\n|---|---|\n|Other | fees|"
    assert score_forms(ref, md).score == 1
    for target, name in enumerate(("Primary", "Partner")):
        wrong = md.replace(name + " `, .00`", name + " `1.00`")
        assert [e.item for e in score_forms(ref, wrong).events if e.charged] == [target]
    for wrong in (md.replace("Partner", "Primary"), md.replace("9 -", "8 -"), md + "\n|" + row + "|"):
        assert score_forms(ref, wrong).score < 1


def test_repeated_checklist_title_owns_the_explicit_amount_after_the_options() -> None:
    title = "Charge paid each (☒ the interval) €"
    ref = Reference([Item("text", "6. " + title)], [], "rules")
    md = f"- **6. Registration**\n- **{title}:**\n- [ ] day\n- [x] week\n- **{title}:** [___]"
    assert score_forms(ref, md).score == 1
    for wrong in (md.replace("[___]", "9900"), md.replace("6.", "8."), md + "\n- **" + title + ":** 50"):
        assert score_forms(ref, wrong).score < 1


def test_detached_columns_cannot_supply_a_missing_earlier_question() -> None:
    prompts = ["Did you file abroad?", "Are you an employee?", "Did you serve overseas?", "Has your address changed?"]
    items = []
    for prompt in prompts:
        items.append(Item("anchor", prompt, role="context"))
        items.extend(Item("box", label, state=bool(i), ctx=prompt) for i, label in enumerate(("Yes", "No")))
    ref = Reference(items, [], source="rules")
    body = prompts[0] + "\n\n" + "\n".join(f"({letter}) {p}" for letter, p in zip("abc", prompts[1:], strict=True))
    yes = "<table>" + "<tr><td>Yes</td><td></td></tr>" * 3 + "</table>"
    no = "<table>" + "<tr><td>No</td><td>✓</td></tr>" * 3 + "</table>"

    def charged(text: str) -> set[int]:
        return {e.item for e in score_forms(ref, text).events if e.charged}

    md = body + "\n" + yes + "\n" + no
    assert charged(md) == {1, 2, 4, 7, 10}
    # Breaking the uniform column removes row-level certainty. None
    # of its remaining ticks can answer the first, separate question.
    for replacement in ("☐", "", "☐ ✓"):
        assert charged(md.replace("✓", replacement, 1)) == {1, 2, 4, 5, 7, 8, 10, 11}
    for wrong in (
        md + "\n" + no.replace("✓", "☐"),
        md.replace("(b)", "(c)"),
    ):
        assert charged(wrong) & {5, 8, 11}


def test_repeated_heading_preserves_the_second_explicit_blank_only() -> None:
    loc = {"anchor": "Reporting period from", "option": "To", "until": "unless final"}
    rule = {"type": "form_field", "id": "p", "label": "To", "value_type": "text", "value": ""}
    ref = forms_reference({"field_locations": {"p": loc}}, [rule])
    assert ref
    heading = "Reporting period from:\n- Reporting period from: [___]\n"
    assert score_forms(ref, heading + "- To (unless final): [___]").score == 1
    assert score_forms(ref, heading + "- To (unless final): 2025").score < 1
    assert score_forms(ref, heading + "- Elsewhere: [___]").score < 1
    assert score_forms(ref, heading + "- To: [___]\n- To: 2025").score < 1


def test_repeated_period_after_instruction_keeps_both_endpoints() -> None:
    loc = {"anchor": "Reporting period from", "option": "To", "until": "unless final"}
    ref = forms_reference(
        {"field_locations": {"end": loc}},
        [
            {"type": "form_field", "id": "start", "label": "Reporting period from", "value": ""},
            {"type": "form_field", "id": "end", "label": "To", "value": ""},
        ],
    )
    assert ref
    section = "Reporting period from\n(unless final)\n"
    pair = "Reporting period from: ___ To: ___"
    assert score_forms(ref, section + pair).score == 1
    for wrong in (pair[:-3] + "2025", pair + "\nTo: 2025", pair + "\n" + pair):
        assert score_forms(ref, section + wrong).score < 1
    for first in ("2024", ""):
        output = section + pair.replace("___", first, 1)
        assert {e.item for e in score_forms(ref, output).events if e.charged} == {0}


def test_child_headings_retain_exact_inline_parent_inside_the_section() -> None:
    title = "2B Contact details"
    loc = {"anchor": title, "option": "Unit"}
    ref = forms_reference(
        {"field_locations": {"unit": loc}, "printed_text": "2B Contact details\nCompany\nAddress Unit City"},
        [
            {"type": "form_field", "id": "unit", "label": [title, "Address", "Unit"], "value": ""},
            {"type": "form_field", "id": "city", "label": [title, "Address", "City"], "value": "Paris"},
        ],
    )
    assert ref
    text = "## 2B Contact details\n### Company\nAddress: Unit: City: Paris"
    assert score_forms(ref, text).score == 1
    for wrong in (text.replace("Unit:", "Unit: 6"), text.replace("###", "##"), text.replace("Address:", "Office:")):
        assert score_forms(ref, wrong).score < 1


def test_repeated_short_title_preserves_all_words_after_the_colon() -> None:
    header = "8 Business activities (provide the specific services offered by this company)"
    rules = [{"type": "form_field", "label": [header], "value": "Cleaning and repair"}]
    ref = forms_reference({"printed_text": header}, rules)
    assert ref
    output = header + "\n\nBusiness activities: Cleaning and repair"
    assert score_forms(ref, output).score == 1
    for wrong in (
        output.replace("Cleaning", "Painting"),
        output + " or delivery",
        output.replace("activities:", "locations:"),
        output.replace("Cleaning and repair", ""),
    ):
        assert score_forms(ref, wrong).score < 1


def test_inline_fields_do_not_borrow_a_previous_address_or_the_next_caption() -> None:
    fields = [("Street", "Forest"), ("Box", ""), ("Zone", "West")]
    rules = [
        {"type": "form_field", "id": label, "label": ["Site", label], "value_type": "text", "value": v}
        for label, v in fields
    ]
    locs = {label: {"anchor": "Site", "option": label} for label, _ in fields}
    ref = forms_reference({"field_locations": locs}, rules)
    assert ref
    header = "## Owner\nStreet: Forest Box: 34\n## Site\n"
    body = "Number: 34 Street: Forest Box: Zone: West"
    assert score_forms(ref, header + body).score == 1
    assert score_forms(ref, header + body.replace("Forest", "Grove")).score < 1
    assert score_forms(ref, header + body.replace("Box:", "Box: 34")).score < 1
    assert score_forms(ref, header + body.replace("Box:", "")).score < 1
    assert score_forms(ref, header + body + "\nStreet: Oak").score < 1


def test_number_below_nested_caption_stays_with_its_parent_section() -> None:
    loc = {"anchor": "Site address", "option": "Number"}
    rule = {"type": "form_field", "id": "p", "label": ["Address", "Number"], "value_type": "text", "value": "37"}
    ref = forms_reference({"field_locations": {"p": loc}}, [rule])
    assert ref
    title = "## Site address\nAddress: Number:\n"
    assert score_forms(ref, title + "37\nStreet: Birch").score == 1
    assert score_forms(ref, title + "38\nStreet: Birch").score < 1
    assert score_forms(ref, title + "## Billing address\n37").score < 1


def test_empty_caption_between_two_alternatives_keeps_its_own_slot() -> None:
    loc = {"anchor": "Phone", "option": "Fax", "until": "or"}
    rule = {"type": "form_field", "id": "p", "label": "Fax:", "value_type": "text", "value": ""}
    ref = forms_reference({"field_locations": {"p": loc}}, [rule])
    assert ref
    for sep in (" ", "\n"):
        text = f"Phone:\n43121\nor{sep}Fax:\nor\nEmail: a@example.com"
        assert score_forms(ref, text).score == 1
        assert score_forms(ref, text.replace("Fax:", "Fax: 123")).score < 1
        assert score_forms(ref, text.replace("Fax:", "Fax:\n123")).score < 1
        assert score_forms(ref, text.replace("Fax:", "")).score < 1
        assert score_forms(ref, text.replace("Fax:", "Fax:\nFax: 123")).score < 1


def test_nested_digit_lists_stop_at_the_separator_and_the_next_caption() -> None:
    locs = {
        "phone": {"anchor": "Phone", "until": "or Fax"},
        "fax": {"anchor": "Phone", "option": "Fax", "until": "or"},
    }
    rules = [
        {"type": "form_field", "id": label.lower(), "label": label, "value_type": "text", "value": value}
        for label, value in (("Code", "029"), ("Phone", "427"), ("Fax", ""), ("Email", "a@example.com"))
    ]
    ref = forms_reference({"field_locations": locs}, rules)
    assert ref
    code = "- **Code:**\n  - : 0\n  - : 2\n  - : 9\n"
    phone = "- **Phone:**\n  - : 4\n  - : 2\n  - : 7\n"
    fax = "- **Fax:**\n  - : [___]\n  - : [___]\n"
    text = code + phone + "\n**or**\n\n" + fax + "- **Email:** a@example.com"
    assert score_forms(ref, text).score == 1
    for original, wrong, fields in (
        ("- : 9", "- : 6", {"Code"}),
        ("- : 4", "- : 3", {"Phone"}),
        ("- : [___]", "- : 7", {"Fax"}),
    ):
        result = score_forms(ref, text.replace(original, wrong, 1))
        assert {e.label for e in result.events if e.charged} == fields
    for mutated in (
        text + "\nFax 1398",
        text + "\nCode 991",
        text.replace(fax, ""),
        text.replace(fax, fax + "- **Fax:** 19\n"),
        text.replace(fax, fax + "  - : 5\n"),
        text.replace(fax, fax + "  - : 123\n"),
        text.replace(phone, phone + "  - : 5\n"),
        text.replace(phone, phone.replace("  - : 4\n", "")),
        text.replace("Phone", "Fax").replace("**or**\n\n- **Fax", "**or**\n\n- **Phone"),
    ):
        assert score_forms(ref, mutated).score < 1


def test_isolated_cross_at_end_of_scope_does_not_check_the_last_option() -> None:
    loc = {"anchor": "Participant", "option": "Adult", "after": True, "until": "Group"}
    rule = {"type": "form_field", "id": "p", "label": "Adult", "value_type": "checkbox", "value": True}
    ref = forms_reference({"field_locations": {"p": loc}}, [rule])
    assert ref
    assert score_forms(ref, "Participant\nAdult X\nGroup").score == 1
    assert score_forms(ref, "Participant\nAdult\nX\nGroup").score < 1


def test_a_second_printed_choice_does_not_hide_the_annotated_inline_box() -> None:
    prompt = "Are you liable to pay?"
    option = "No, continue to the next question"
    second = "Yes, use the fraction 1/ of your income"
    rule = {"type": "form_field", "label": [prompt, option], "value_type": "checkbox", "value": True}
    ref = forms_reference({"printed_text": f"{prompt} {option} {second}"}, [rule])
    assert ref
    md = f'<table><tr><td>b</td><td colspan="2">{prompt}<br>[x] {option}<br>[ ] {second}</td></tr></table>'
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("1/", "1/ [ ]")).score == 1
    assert score_forms(ref, md.replace("</tr>", "<td>[ ]</td></tr>")).score == 1
    for wrong in (
        md.replace("[x]", "[ ]"),
        md.replace("[x]", "").replace("[ ]", "[x]"),
        md.replace(">b<", ">[ ]<"),
        md + md.replace("[x]", "[ ]"),
    ):
        assert score_forms(ref, wrong).score < 1


def test_a_code_with_a_terminal_cross_needs_independent_instruction_evidence() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": label, "value_type": "checkbox", "value": label.startswith("7AD")}
            for label in ("7AB First person", "7AC Second person", "7AD Other dependent", "7AE Resident abroad")
        ]
    )
    assert ref
    md = "7AB tick [ ] 7AC tick [ ]\nOther dependent 7AD tick X\nResident abroad 7AE tick"
    score = score_forms(ref, md)
    assert score.coverage == 1
    assert [e.item for e in score.events if e.charged] == [3]
    for wrong in (
        md.replace("7AC tick", "7AC other"),
        md.replace("X", "[ ]"),
        md.replace("X", "X units"),
        md + "\n7AD tick [ ]",
    ):
        assert any(e.charged and e.item == 2 for e in score_forms(ref, wrong).events)


def test_separate_blank_line_cannot_hide_a_value_before_the_next_heading() -> None:
    for label, lead in (("Explanations", "## "), ("Give full details", "Yes [ ] ")):
        loc = FieldLocation(anchor=label, after=True, until="Supporting evidence")
        ref = Reference([Item("text", label, location=loc)], [], "rules")
        text = f"{lead}{label}\n\n[___]\n\n## Supporting evidence\nOther answer"
        assert score_forms(ref, text).score == 1
        for description in ("[Figure: Empty text box]", "[Blank explanation field]"):
            assert score_forms(ref, text.replace("[___]", description)).score == 1
        for entered in ("4217", "[___]\nM. Brown", "M. Brown\n[___]", "[Figure: Empty text box]\n4217"):
            assert score_forms(ref, text.replace("[___]", entered)).score < 1


def test_redaction_marker_in_empty_area_is_not_a_fabricated_answer() -> None:
    loc = FieldLocation(anchor="Comments", after=True, until="Footer")
    ref = Reference([Item("text", "Comments", location=loc)], [], "rules")
    text = "Comments\n[Redacted]\nFooter"
    assert score_forms(ref, text).score == score_forms(ref, text.replace("Redacted", "Illegible")).score < 1
    assert score_forms(ref, text.replace("Redacted", "Redacted 72")).score < score_forms(ref, text).score


def test_address_keeps_all_heading_lines_or_split_numbered_table_rows() -> None:
    loc = FieldLocation(anchor="14 Contact address", until="Zone", body_span=3)
    ref = Reference(
        [
            Item("text", "14 Contact address", "19 Cedar St\nYork", location=loc),
            Item("text", "Zone", "AB123"),
        ],
        [],
        "rules",
    )
    table = "<table><tr><td>14</td><td>Contact address</td></tr>{}</table>"
    layouts = [
        "## 14 Contact address\n# 19 Cedar St\n# York\n# Zone AB123",
        table.format(
            "<tr><td></td><td>19 Cedar St</td></tr><tr><td></td><td>York</td></tr><tr><td></td><td>Zone AB123</td></tr>"
        ),
        table.format('<tr><td colspan="2">19 Cedar St<br>York</td></tr><tr><td colspan="2">Zone AB123</td></tr>'),
    ]
    for md in layouts:
        assert score_forms(ref, md).score == 1
        for wrong in ("Leeds", "", "York, Glasgow"):
            assert 0 in {e.item for e in score_forms(ref, md.replace("York", wrong)).events if e.charged}
        assert 1 in {e.item for e in score_forms(ref, md.replace("AB123", "XY901")).events if e.charged}
    assert score_forms(ref, layouts[1].replace("<td></td><td>York", "<td>15</td><td>York")).score < 1


def test_a_caption_without_its_address_still_counts_as_located() -> None:
    loc = FieldLocation(anchor="14 Contact address", until="Zone", body_span=3)
    ref = Reference(
        [
            Item("text", "14 Contact address", "19 Cedar St", location=loc),
            Item("text", "16 Name of contact", "Jon Snow"),
        ],
        [],
        "rules",
    )
    result = score_forms(ref, "## 14 Contact address\n\n## 16 Name of contact")
    assert result.located == 2
    assert {e.item for e in result.events if e.charged} == {0, 1}


def test_swapped_postcode_and_next_question_cannot_extend_multiline_answer() -> None:
    address = "6 Postal address"
    next_question = "7 Relationship to the applicant"
    labels = [address, "Postcode", next_question]
    values = ["72 Park Lane\nYork", "YO11AA", "Friend"]
    ref = reference_from_rules(
        [
            {"id": name, "type": "form_field", "label": name, "value": value}
            for name, value in zip(labels, values, strict=True)
        ],
        locations={
            address: {"anchor": address, "until": "Postcode", "body_span": 3},
            next_question: {"anchor": next_question, "after": True},
        },
    )
    assert ref
    start = f"{address}\n72 Park Lane\nYork\n"
    right = f"Postcode YO11AA\n{next_question} Friend"
    assert score_forms(ref, start + right).score == 1
    swapped = f"{next_question} YO11AA\n\nPostcode Friend"
    assert {e.item for e in score_forms(ref, start + swapped).events if e.charged} == {1, 2}
    for extra in (
        "Annex",
        "7 Relationship",
        "7 Relationship to another person",
        "7 Relationship to the applicant extra",
    ):
        assert any(e.item == 0 and e.charged for e in score_forms(ref, start + extra + "\n" + right).events)


def test_outer_spans_keep_postcode_out_of_the_missing_or_filled_middle_line() -> None:
    rules = [
        {"type": "form_field", "label": f"Street (line {j})", "id": str(j), "value": part}
        for j, part in enumerate(["24 Hill Road", "", "00100 South"], 1)
    ]
    ref = reference_from_rules(
        rules, locations={str(j): {"anchor": "Street", "column": j, "width": 3} for j in (1, 2, 3)}
    )
    assert ref
    text = 'Street: <span class="entry">24 Hill Road</span> [___] <span class="entry">00100 South</span>'

    def errors(s: str) -> set[int]:
        return {e.item for e in score_forms(ref, s).events if e.charged}

    assert not errors(text)
    assert errors(text.replace("24 Hill Road", "")) == {0}
    assert errors(text.replace("00100 South", "")) == {2}
    for answer in ("", "Unit 9", "ZZ", "00", "[x]"):
        assert errors(text.replace("[___]", answer)) == {1}
    swapped = text.replace("00100 South", "24 Hill Road").replace("24 Hill Road", "00100 South", 1)
    assert errors(swapped) == {0, 2}


def test_a_mark_after_the_shared_details_blank_does_not_uncheck_the_last_option() -> None:
    loc = FieldLocation(anchor="7 Site access", choices="Pass Fail", until="Attach photos", body_span=5)
    paper = "7 Site access Pass Fail\nand signs\n8 Equipment Pass Fail\nAttach photos"
    ref = Reference(
        [
            Item("box", "Pass", ctx="Site access and signs", state=True),
            Item("box", "Fail", ctx="Site access and signs", state=False),
            Item("text", "7/8 Explanations", location=loc),
            Item("box", "Pass", ctx="Equipment", state=True),
            Item("box", "Fail", ctx="Equipment", state=False),
        ],
        [],
        "rules",
        page_text=paper,
    )
    text = "7 Site access and signs Pass [x] Fail [ ] ▶ [___][x]\n8 Equipment Pass [x] Fail [ ]\nAttach photos"

    def charged(output: str) -> set[tuple[int, str]]:
        return {(e.item, e.kind) for e in score_forms(ref, output).events if e.charged}

    assert charged(text) == {(2, "invented value")}
    assert not charged(text.replace("[___][x]", "[___]"))
    assert charged(text.replace("Fail [ ]", "Fail [x]", 1)) == {(1, "box state flipped"), (2, "invented value")}
    assert charged(text.replace("Fail [ ] ▶", "Fail ▶"))


def test_lost_frequency_mark_does_not_erase_the_separate_amount() -> None:
    title = "Charge paid each (☒ the interval) €"
    rules = [
        {"type": "form_field", "label": ["Charge paid each", u], "id": u, "value_type": "checkbox", "value": False}
        for u in ("day", "week")
    ]
    rules.append({"type": "form_field", "label": "6. " + title, "value": ""})
    locs = {
        u: {"anchor": "Charge paid each", "option": u, "choices": "day week", "after": True} for u in ("day", "week")
    }
    ref = reference_from_rules(rules, locations=locs)
    assert ref
    output = f"- **6. Registration**\n- **{title}:**\n- day\n- [ ] week\n- **{title}:** [___]"
    assert [e.label for e in score_forms(ref, output).events if e.charged] == ["day"]
    for bad in (output.replace("day", "day 40"), output.replace("[___]", "50")):
        assert any(e.label.endswith(title) and e.charged for e in score_forms(ref, bad).events)
