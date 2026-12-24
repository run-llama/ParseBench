"""Sparse question tables and exact superscript captions."""

from parse_bench.evaluation.metrics.parse.forms_v2 import Item, Reference, score_forms


def test_rowspanned_records_keep_both_subrows_and_the_shared_description() -> None:
    fields = [Item("text", "7 1. Notes", value="Roof")]
    fields += [Item("text", f"7 2. {k}") for k in ("Zone", "Start (day/year)", "End (day/year)", "Notes")]
    ref = Reference(fields, [], "rules")
    header = (
        '**7** Work locations\n\n<table><tr><th rowspan="2">Zone</th><th colspan="2">Duration</th>'
        '<th rowspan="2">Notes</th></tr><tr><th></th><th>Day Year</th></tr>'
    )
    pair = (
        '<tr><td rowspan="2">{}</td><td>Start</td><td>{}</td><td>{}</td></tr>'
        "<tr><td>End</td><td>{}</td><td>{}</td></tr>"
    )
    first = pair.format("West", "08/2021", "", "09/2021", "Roof")
    blank = pair.format("", "", "", "", "")
    assert score_forms(ref, header + first + blank + "</table>").score == 1
    for part, idx in enumerate([1, 2, 4, 3, 4]):
        wrong = [""] * 5
        wrong[part] = "91"
        res = score_forms(ref, header + first + pair.format(*wrong) + "</table>")
        assert {e.item for e in res.events if e.charged} == {idx}
    assert score_forms(ref, header + first + pair.format("[x]", "", "", "", "") + "</table>").score < 1
    for bad in [first, first + first, blank + first, first.replace("Roof", "Wall") + blank]:
        assert score_forms(ref, header + bad + "</table>").score < 1
    assert score_forms(ref, header + first + blank.replace("End", "Start") + "</table>").score < 1
    assert score_forms(ref, header + first.replace("<td></td>", "<td>Wall</td>") + blank + "</table>").score < 1


def test_html_unit_exponent_stays_in_caption_and_never_takes_the_answer() -> None:
    ref = Reference([Item("text", "Loading rate g/1.5m2", value="87")], [], "rules")
    text = "Loading rate g/1.5m<sup>2</sup> 87"
    assert score_forms(ref, text).score == 1
    for wrong in [text.replace("87", "78"), text[:-2], text.replace(">2<", ">3<")]:
        assert score_forms(ref, wrong).score < 1


def test_identical_option_text_binds_to_the_mark_and_its_own_section() -> None:
    items = []
    for owner in ("Primary holder", "Second holder"):
        items.extend(
            [
                Item("anchor", owner),
                Item("box", "Permanent resident", state=True, ctx=owner),
                Item("text", "Permanent resident ID", value="R2" if owner.startswith("Second") else None),
                Item("box", "Other details", state=False, ctx=owner),
                Item("text", "Other details"),
            ]
        )
    ref = Reference(items, [], "rules")
    line = "{}\n[x] Permanent resident ID {}\n[ ] Other details [___]"
    first = line.format("Primary holder", "[___]")
    second = line.format("Second holder", "R2")
    md = first + "\n\n" + second
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("R2", "Q4")).score < 1
    for bad, item in ((first.replace("ID [___]", "ID R2"), 2), (first.replace("details [___]", "details new"), 4)):
        assert item in {e.item for e in score_forms(ref, bad + "\n\n" + second).events if e.charged}


def test_followup_field_below_a_choice_cannot_ignore_an_invented_answer() -> None:
    title = "Is more information available?"
    ref = Reference(
        [
            Item("anchor", title),
            Item("box", "No", state=False, ctx=title),
            Item("box", "Yes", state=False, ctx=title),
            Item("text", "Explain below", ctx=title),
        ],
        [],
        "rules",
    )
    line = title + " [ ] No [ ] Yes - Explain below\n\n"
    assert score_forms(ref, line + "[___]").score == 1
    assert score_forms(ref, line + "Item 123").score < 1
    assert score_forms(ref, line + "[x]").score < 1


def test_numbered_owners_keep_their_own_caption_sequence_within_a_cell() -> None:
    ref = Reference(
        [
            Item("text", f"Client({n}) {caption}", value=answer)
            for n in (1, 2)
            for caption, answer in [
                ("Name", "Mina" if n == 1 else None),
                ("ID number", None),
                ("Reference", "721" if n == 1 else None),
            ]
        ],
        [],
        "rules",
    )
    line = "<tr><td>Client({})<br>Name: {}<br>ID number [___]<br>Reference: {}</td></tr>"
    filled = line.format(1, "Mina", "721")
    empty = line.format(2, "[___]", "[___]")
    md = "<table>" + filled + empty + "</table>"
    assert score_forms(ref, md).score == 1
    assert 1 in {e.item for e in score_forms(ref, md.replace("ID number [___]", "ID number 45", 1)).events if e.charged}
    assert score_forms(ref, md.replace("Mina", "[___]")).score < 1
    assert score_forms(ref, md.replace("721", "722")).score < 1
    assert score_forms(ref, md.replace("Client(2)", "Client(1)")).score < 1


def test_section_address_placeholders_cannot_spill_into_sibling_lines() -> None:
    items = []
    for owner in ("First owner", "Second owner"):
        items += [
            Item("anchor", owner),
            Item("text", "Mailing address (line 1)", ctx=owner),
            Item("text", "Mailing address (line 2)", ctx=owner),
        ]
    ref = Reference(items, [], "rules")
    line = "Mailing address: [___] [___]"
    first = "First owner\n" + line + "\n\n"
    second = "Second owner\n" + line
    assert score_forms(ref, first + second).score == 1
    bad = first + second.replace("[___] [___]", "[___] West")
    assert {e.item for e in score_forms(ref, bad).events if e.charged} == {5}
    assert score_forms(ref, first + second[:-6]).score < 1
    assert score_forms(ref, first + second.replace("[___]", "[x]", 1)).score < 1
    assert score_forms(ref, first + second.replace("Second", "First")).score < 1


def test_two_header_tiers_choose_single_row_by_numbered_owner() -> None:
    ref = Reference(
        [Item("text", f"7 Person {i} — Grade (A/B/C)", value="A" if i == 1 else None) for i in [1, 2]], [], "rules"
    )
    line = (
        '**Person {}**\n\n<table><tr><th rowspan="2">Name</th><th>Grade</th></tr>'
        "<tr><th>A/B/C</th></tr><tr><td></td><td>{}</td></tr></table>"
    )
    first, second = line.format(1, "A") + "\n\n", line.format(2, "")
    assert score_forms(ref, first + second).score == 1
    for bad in [
        first.replace(">A<", ">B<") + second,
        first + line.format(2, "A"),
        first + first,
        second,
        first + second.replace("<td></td><td></td>", '<td colspan="2"></td>'),
    ]:
        assert score_forms(ref, bad).score < 1
    ref = Reference([Item("text", "Active period: Start"), Item("text", "Active period: End")], [], "rules")
    md = (
        '<table><tr><th colspan="2">Active period</th></tr>'
        "<tr><th>Start</th><th>End</th></tr><tr><td></td><td></td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    assert {e.item for e in score_forms(ref, md.replace("<td></td>", "<td>2012</td>", 1)).events if e.charged} == {0}


def test_trailing_detail_belongs_to_the_mark_immediately_before_it() -> None:
    ref = Reference(
        [
            Item("anchor", "Payment"),
            Item("box", "Card", ctx="Payment", state=True),
            Item("box", "Other", ctx="Payment", state=False),
            Item("text", "Other", ctx="Payment"),
        ],
        [],
        "rules",
    )
    line = "**5** Payment Card [x] Other [ ] "
    assert score_forms(ref, line + "[___]").score == 1
    assert score_forms(ref, line + "Cash").score < 1
    assert score_forms(ref, line).score < 1


def test_numbered_components_and_totals_cannot_borrow_neighboring_numbers() -> None:
    ref = Reference(
        [
            Item("text", "3 Code (part 1)", value="015"),
            Item("text", "11 Tax (Item 9 plus 10) (From field 12)", value="45.00"),
        ],
        [],
        "rules",
    )
    line = "3 Code 015-024-711-00\n11 Tax *(Item 9 plus 10) (From field 12)* 45.00"
    assert score_forms(ref, line).score == 1
    assert score_forms(ref, line.replace("015-024", "024-015")).score < 1
    assert score_forms(ref, line.replace("45.00", "12.00")).score < 1
    assert score_forms(ref, line.replace("45.00", "-45.00")).score < 1


def test_identifier_inside_caption_cannot_be_a_nil_answer() -> None:
    ref = Reference([Item("text", "8C. Extra seats", value="Nil")], [], "rules")
    assert score_forms(ref, "8C. Extra seats Nil").score == 1
    assert score_forms(ref, "8C. Extra seats 13").score < 1


def test_parenthesized_caption_does_not_consume_branch_before_colon() -> None:
    ref = Reference([Item("text", "(Company name and address)", value="Blue Bank\nBranch: West")], [], "rules")
    line = "(Company name and address) Blue Bank Branch: West"
    assert score_forms(ref, line).score == 1
    assert score_forms(ref, line.replace("Blue", "Red")).score < 1


def test_long_printed_continuation_can_have_fused_spaces_in_source() -> None:
    ref = Reference(
        [Item("text", "My mailing address is", value="333 Main Road")],
        [],
        "rules",
        page_text="My mailing addressis if thisaddress is not listed on our records please update this statement",
    )
    line = (
        "My mailing address is 333 Main Road if this address is not listed on our records please update this statement"
    )
    assert score_forms(ref, line).score == 1
    assert score_forms(ref, line.replace("333", "334")).score < 1
    assert score_forms(ref, line.replace("Road", "Road East")).score < 1


def test_repeated_signature_date_needs_correct_numbered_signer() -> None:
    ref = Reference(
        [
            Item("sig", "Signature of witness", state=True),
            Item("sig", "Signature of owner", state=False),
            Item("text", "14 Date (owner)"),
        ],
        [],
        "rules",
    )
    text = (
        "## **14 Statement**\n**Signature of witness** [signature: Ada]\nDate Day Month Year: 03/07/2018\n"
        "**Signature of owner** [___]\nDate Day Month Year: [___]"
    )
    assert score_forms(ref, text).score == 1
    assert score_forms(ref, text[:-5] + "03/07/2018").score < 1
    assert score_forms(ref, text[:-5]).score < 1


def test_continuation_below_standalone_heading_requires_next_line_blank() -> None:
    ref = Reference(
        [Item("text", "B. Name (as registered)", value="Maya Cruz"), Item("text", "B. Name (as registered) (line 2)")],
        [],
        "rules",
    )
    text = "**B. Name** (as registered)\n\nMaya Cruz\n\n[___]\n\n**Other information**"
    assert score_forms(ref, text).score == 1
    assert score_forms(ref, text.replace("[___]", "Ada")).score < 1
    assert score_forms(ref, text.replace("[___]", "")).score < 1


def test_identical_printed_id_distinguishes_description_from_amount_only_with_both_labels() -> None:
    ref = Reference(
        [Item("text", "31A Miscellaneous (specify)"), Item("text", "31A Miscellaneous — amount", value="41.00")],
        [],
        "rules",
    )
    line = "31A Miscellaneous (specify):\n31A Miscellaneous — amount: 41.00"
    assert score_forms(ref, line).score == 1
    assert score_forms(ref, line.replace("41.00", "12.00")).score < 1
    assert score_forms(ref, line.replace("(specify):", "(specify): Chair")).score < 1
    assert score_forms(ref, line + "\n31A Miscellaneous — amount: 32.00").score < 1


def test_second_line_needs_trailing_placeholder_after_the_complete_first_line() -> None:
    ref = Reference([Item("text", "Recipient", value="Mae King"), Item("text", "Recipient (line 2)")], [], "rules")
    line = "Recipient: Mae King [___]"
    assert score_forms(ref, line).score == 1
    for bad in [line[:-5], line.replace("[___]", "Cain"), line.replace("King", "West"), line + " [___]"]:
        assert score_forms(ref, bad).score < 1


def test_signature_qualifier_in_printed_caption_cannot_supply_a_signature() -> None:
    name = "(Signature of legal guardian)"
    prompt = f"**{name} IN INK:** "
    ref = Reference([Item("sig", name, state=False)], [], "tree", page_text=name + "\nL IN INK")
    for marker in ("[signature: ___]", "[___]", ""):
        assert score_forms(ref, prompt + marker).score == 1
    for marker in ("[signature: Pat Green]", "Pat Green", "[signed]", "[signature: ___] Lee"):
        assert score_forms(ref, prompt + marker).score < 1
    assert score_forms(ref, prompt.replace("IN INK", "Pat Green") + "[signature: ___]").score < 1
    ref.items[0].state = True
    assert score_forms(ref, prompt + "[signature: ___]").score < 1
    assert score_forms(ref, prompt + "[signature: Pat Green]").score == 1
