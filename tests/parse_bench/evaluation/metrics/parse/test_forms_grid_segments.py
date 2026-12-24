"""Multi-row grids preserve their axes, subrows, and row ownership."""

from parse_bench.evaluation.metrics.parse.forms_v2 import (
    FieldLocation,
    Item,
    Reference,
    forms_reference,
    reference_from_rules,
    score_forms,
)


def test_spanning_mask_keeps_late_subcell_values_with_the_correct_amount() -> None:
    fields = {}
    rules = []
    for row in (1, 2):
        for col, title in enumerate(("Name", "Fee", "Name", "Fee"), 1):
            ident = f"{row}-{col}"
            fields[ident] = {
                "anchor": "Name",
                "header": title,
                "width": 4,
                "column": col,
                "body_rows": 2,
                "body_row": row,
            }
            rules.append({"type": "form_field", "id": ident, "label": f"Item {row} column {col}", "value": ""})
    ref = forms_reference({"field_locations": fields}, rules)
    assert ref
    header = '<th>Name</th><th colspan="2">Fee</th>'
    mask = "<td></td><td>·</td><td>,</td>"
    md = f"<table><tr>{header}{header}</tr><tr>{mask}{mask}</tr><tr>{mask}{mask}</tr></table>"
    assert score_forms(ref, md).score == 1
    repeated = md.replace("·", ". .").replace(">,<", ">11<")
    assert {e.item for e in score_forms(ref, repeated).events if e.charged} == {1, 3, 5, 7}
    for wrong in ("34", "[x]"):
        edited = md.replace(f"{mask}</tr>", f"<td></td><td>·</td><td>{wrong}</td></tr>", 1)
        assert {e.item for e in score_forms(ref, edited).events if e.charged} == {3}
    for ambiguous in (
        md.replace("Fee", "Duration", 1),
        md.replace("<td>,</td>", "", 1),
        md.replace("<td>·</td><td>,</td>", '<td colspan="2"></td>', 1),
        md.replace("<td>·</td><td>,</td>", "<td>54</td><td>35</td>", 1),
        md + md,
    ):
        assert score_forms(ref, ambiguous).score < 1


def test_repeated_header_spans_identify_a_single_body_cell_only_when_every_row_aligns() -> None:
    fields = {}
    rules = []
    for row in (1, 2):
        for col, title in enumerate(("Name", "Fee"), 1):
            ident = f"{row}-{col}"
            fields[ident] = {
                "anchor": "Name",
                "header": title,
                "width": 2,
                "column": col,
                "body_rows": 2,
                "body_row": row,
            }
            value = ("A", "100", "B", "200")[len(rules)]
            rules.append({"type": "form_field", "id": ident, "label": f"Item {row} column {col}", "value": value})
    ref = forms_reference({"field_locations": fields}, rules)
    assert ref
    md = (
        '<table><tr><th>Name</th><th colspan="2">Fee</th></tr>'
        '<tr><td>A</td><td colspan="2">100</td></tr>'
        '<tr><td>B</td><td colspan="2">200</td></tr></table>'
    )
    assert score_forms(ref, md).score == 1
    for wrong in (
        md.replace("200", "100"),
        md.replace('<td>B</td><td colspan="2">', '<td colspan="2">B</td><td>'),
        md.replace('<td colspan="2">200', "<td>200"),
        md.replace('colspan="2">100', 'colspan="2" rowspan="2">100'),
    ):
        assert score_forms(ref, wrong).score < 1


def test_repeated_caption_slots_keep_their_own_values_and_blanks() -> None:
    locs = {str(i): {"anchor": "Other members", "option": "Full name", "body_rows": 2, "body_row": i} for i in [1, 2]}
    rules = [
        {"type": "form_field", "id": str(i), "label": f"Member — Full name ({i})", "value_type": "text", "value": v}
        for i, v in enumerate(["", "Alice"], 1)
    ]
    ref = forms_reference({"field_locations": locs}, rules)
    assert ref
    section = "Full name: Alice\nOther members\n"
    row = "| Full name | | Full name | Alice |"
    assert score_forms(ref, section + row).score == 1
    assert score_forms(ref, section + "| Full name ... | Full name Alice |").score == 1
    assert score_forms(ref, section + "*Full name* [___]    *Full name* Alice").score == 1
    for wrong in (
        "Full name Alice Full name ___",
        "Full name Full name Alice",
        "Full name Bob Full name Alice",
        "Full name ___ Full name Alice Full name Bob",
        "| Full name | Alice | Full name | |",
        "| Full name | Bob | Full name | Alice |",
        "| Full name | [x] | Full name | Alice |",
        "| Full name | -- | Full name | Alice |",
        "| Full name | | Full name | |",
        "| Full name | Alice |",
        row + "\n" + row.replace("Alice", "Bob"),
    ):
        assert score_forms(ref, section + wrong).score < 1


def test_following_component_value_belongs_to_the_repeated_blank_it_follows() -> None:
    locs = {str(i): {"anchor": "Dependants", "option": "Surname, given", "body_rows": 2, "body_row": i} for i in [1, 2]}
    rules = [
        {"type": "form_field", "id": str(i), "label": f"Dependant — Surname, given ({i})", "value": ""} for i in [1, 2]
    ]
    ref = forms_reference({"field_locations": locs}, rules)
    assert ref
    lines = ["Dependants", "Surname, given [___]", "Surname, given [___]"]
    assert score_forms(ref, "\n".join(lines + ["Note: complete if applicable"])).score == 1
    for i in (0, 1):
        output = "\n".join(lines[: i + 2] + ["Given: Maria"] + lines[i + 2 :])
        assert {e.item for e in score_forms(ref, output).events if e.charged} == {i}
    for sep in ("\n", "   "):
        text = f"Dependants\nSurname, given ... <empty/>{sep}Surname, given ..."
        assert score_forms(ref, text).score == 1
        assert {e.item for e in score_forms(ref, text + "\nGiven: Maria").events if e.charged} == {1}


def test_an_incomplete_record_does_not_displace_its_complete_sibling() -> None:
    fields = {}
    rules = []
    for row in (1, 2):
        for caption in ("Full name", "Home city"):
            slot = f"{caption} {row}"
            fields[slot] = {"anchor": "Dependants", "option": caption, "body_rows": 2, "body_row": row}
            rules.append({"type": "form_field", "id": slot, "label": slot, "value": ""})
    ref = forms_reference({"field_locations": fields}, rules)
    assert ref
    record = ["Adult [ ] Child [ ]", "Full name ___", "Home city ___", ""]
    lines = ["Dependants", ""] + record * 2
    for i, index in enumerate((3, 4, 7, 8)):
        edited = lines.copy()
        edited[index] = ""
        assert {e.item for e in score_forms(ref, "\n".join(edited)).events if e.charged} == {i}
        edited[2] = ""
        assert {i % 2, i % 2 + 2} <= {e.item for e in score_forms(ref, "\n".join(edited)).events if e.charged}


def test_extra_empty_cells_between_repeated_owners_preserve_only_distinct_response_bands() -> None:
    locs = {str(i): {"anchor": "Other members", "option": "Full name", "body_rows": 2, "body_row": i} for i in [1, 2]}
    ref = forms_reference(
        {"field_locations": locs},
        [{"type": "form_field", "id": str(i), "label": f"Member — Full name ({i})", "value": ""} for i in [1, 2]],
    )
    assert ref
    table = "Other members\n| Full name | {} | {} | Full name | {} |"
    assert score_forms(ref, table.format("", "", "")).score == 1
    for j in range(3):
        slots = ["", "", ""]
        slots[j] = "Alice"
        charges = {e.item for e in score_forms(ref, table.format(*slots)).events if e.charged}
        assert charges == {int(j == 2)}


def test_repeated_description_for_adjacent_codes_cannot_take_a_different_owner() -> None:
    loc = {"anchor": "04 Work", "option": "Details", "body_rows": 3, "body_row": 2}
    rule = {"type": "form_field", "id": "p", "label": "04 Details Secondary", "value": "Advisory"}
    ref = forms_reference({"field_locations": {"p": loc}}, [rule])
    assert ref
    ref.page_text = "04 Work Job Primary A 1 B 2 Details Job Secondary A 3 A 4 Details B 5 Details"
    text = (
        "04 Work\nJob Primary\nA: 1 4\nB: 2\nDetails: Sales\n"
        "Job Secondary\nA: 3 2\nDetails: Advisory\nA: 4 1\nDetails:\nB: 5\nDetails:\n"
    )
    assert score_forms(ref, text).score == 1
    for wrong in (
        text.replace("Advisory", "Other"),
        text.replace("Advisory", "").replace("A: 4 1\nDetails:", "A: 4 1\nDetails: Advisory"),
        text.replace("A: 4 1\nDetails:", "A: 4 1\nDetails: Other"),
        text.replace("A: 4 1", "A: 3 1"),
        text.replace("Job Secondary", "Job Primary"),
        text.replace("Job Secondary", "Role Secondary"),
        text.replace("B: 5", "A: 5"),
        text.replace("A:", "C:"),
    ):
        assert score_forms(ref, wrong).score < 1


def test_flattened_dotted_fields_keep_their_own_response_between_repeated_labels() -> None:
    loc = {"anchor": "Children in school", "option": "Family name", "body_rows": 2}
    ref = forms_reference(
        {
            "printed_text": "Children in school\nFamily name ... Family name ...\nDate of birth ... Date of birth ...",
            "field_locations": {"a": dict(loc, body_row=1), "b": dict(loc, body_row=2)},
        },
        [{"type": "form_field", "id": k, "label": f"Child {k} — Family name", "value": ""} for k in ("a", "b")],
    )
    assert ref
    output = "Children in school\nMr Ms Mr Ms Family name . . .\nFamily name ... Date of birth ... Date of birth ..."
    assert score_forms(ref, output).score == 1
    for i, mask in enumerate((". . .", "...")):
        wrong = output.replace(mask, mask + " Smith", 1)
        assert {e.item for e in score_forms(ref, wrong).events if e.charged} == {i}
    later = output.replace("Date of birth ...", "Date of birth ... 2004", 1)
    assert score_forms(ref, later).score == 1
    ref.items[1].value = "Smith"
    assert score_forms(ref, output.replace("... Date", "... Smith Date", 1)).score == 1


def test_footer_colspan_can_merge_the_stub_but_not_the_amount() -> None:
    meta = {"field_locations": {"due": {"row": "Total", "header": "Due"}}}
    rule = {"type": "form_field", "id": "due", "label": "Balance", "value_type": "text", "value": "220"}
    ref = forms_reference(meta, [rule])
    assert ref
    table = (
        "<table><tr><th>Class</th><th>Cost</th><th>Due</th><th>Net</th></tr>"
        '<tr><td colspan="2">Total</td><td>220</td><td>92</td></tr></table>'
    )
    assert score_forms(ref, table).score == 1
    assert score_forms(ref, table.replace("220</td><td>92", "92</td><td>220")).score < 1
    assert score_forms(ref, table.replace('colspan="2"', 'colspan="3"')).score < 1
    assert score_forms(ref, table.replace("Cost", "Due")).score < 1


def test_two_lettered_options_in_a_cell_cannot_use_the_neighbor_column_or_mark() -> None:
    loc = {"header": "T2", "row": "3 Eligible", "number": "b", "option": "Platinum"}
    rule = {"type": "form_field", "id": "opt", "label": "3.b Choice", "value_type": "checkbox", "value": True}
    ref = forms_reference({"field_locations": {"opt": loc}}, [rule])
    assert ref
    md = "| Type | T1 | T2 |\n| 3 Eligible | (a) [ ] Gold (b) [x] Platinum | (a) [ ] Gold (b) [x] Platinum |"
    assert score_forms(ref, md).score == 1
    for other in ["(a) [x] Gold (b) [ ] Platinum", "(a) [x] Gold (b) Platinum", "(a) [ ] Gold (c) [x] Platinum"]:
        assert score_forms(ref, md[: md.rfind("(a)")] + other + " |").score < 1
    assert score_forms(ref, md.replace("T1", "T2")).score < 1
    assert score_forms(ref, md.replace("Platinum", "Platinum [ ]")).score < 1


def test_colspan_field_is_owned_by_the_matching_header_span() -> None:
    loc = {"header": "Team two", "row": "3 Passports"}
    rule = {"type": "form_field", "id": "p", "label": "Code", "value_type": "text", "value": ""}
    ref = forms_reference({"field_locations": {"p": loc}}, [rule])
    assert ref
    table = (
        '<table><tr><th></th><th colspan="2">Team one</th><th colspan="2">Team two</th></tr>'
        '<tr><td>3 Passports</td><td colspan="2">82</td><td colspan="2"></td></tr></table>'
    )
    assert score_forms(ref, table).score == 1
    assert score_forms(ref, table.replace('2"></td>', '2">82</td>')).score < 1
    assert score_forms(ref, table.replace('<td colspan="2"></td>', "<td></td><td>82</td>")).score < 1


def test_repeated_id_must_agree_on_both_sides_of_caption() -> None:
    loc = {"anchor": "Groups", "header": "Right", "row": "Rent", "number": "8"}
    rule = {"type": "form_field", "id": "p", "label": "Code", "value_type": "text", "value": "35"}
    ref = forms_reference({"field_locations": {"p": loc}}, [rule])
    assert ref
    table = (
        '<table><tr><th colspan="3"></th><th colspan="2">Groups</th></tr>'
        '<tr><th colspan="3"></th><th>Left</th><th>Right</th></tr>'
        "<tr><td>8</td><td>Rent</td><td>8</td><td>70</td><td>35</td></tr></table>"
    )
    assert score_forms(ref, table).score == 1
    assert score_forms(ref, table.replace("Rent</td><td>8", "Rent</td><td>9")).score < 1
    assert score_forms(ref, table.replace("Left", "Right")).score < 1
    assert score_forms(ref, table.replace("70</td><td>35", "35</td><td>70")).score < 1
    assert score_forms(ref, table + table).score < 1


def test_joined_row_code_preserves_full_width_and_unmarked_neighbor() -> None:
    items = [
        Item("text", name, location=FieldLocation(row="A01", header=name, column=j, width=5, body_row=1, body_rows=2))
        for j, name in [(2, "Primary"), (3, "Note")]
    ]
    ref = Reference(items, [], "rules")
    grid = "| Primary | Note | Other |\n|---|---|---|\n| A01 [___] |  | B01 [___] |\n| A02 [___] |  | B02 [___] |\n"
    assert score_forms(ref, grid).score == 1
    for wrong in (
        grid.replace("A01 [___]", "A01 57"),
        grid.replace("|  |", "| 57 |", 1),
        grid.replace("A02", "A01"),
        grid.replace("B02 [___]", "[___]"),
        grid.replace("Primary | Note", "Note | Primary"),
        grid + "\n" + grid,
    ):
        assert score_forms(ref, wrong).score < 1


def test_full_note_before_caption_stays_out_of_neighboring_input() -> None:
    ref = Reference([Item("text", "Activity type (use the current classification)")], [], "rules")
    form = (
        "Activity type\n(use the current classification)\n"
        '<table><tr><td>(use the current classification) Activity type</td><td colspan="3">___</td></tr></table>'
    )
    assert score_forms(ref, form).score == 1
    assert score_forms(ref, form.replace("___", "Services")).score < 1
    assert score_forms(ref, form + "\n" + form.replace("___", "Services")).score < 1


def test_flat_pair_cannot_override_a_conflicting_grid_answer() -> None:
    items = [
        Item("text", name, location=FieldLocation(row="A3", header=name, column=j, width=2))
        for j, name in [(1, "Details"), (2, "Amount")]
    ]
    ref = Reference(items, [], "rules")
    flat = "Details: Amount\nA3: [___] [___]"
    grid = "|Details|Amount|\n|---|---|\n|A3|270|"
    assert score_forms(ref, flat).score == 1
    for wrong in (flat + "\n\n" + grid, grid + "\n\n" + flat, flat.replace("[___] [___]", "[___] [x]")):
        assert {e.item for e in score_forms(ref, wrong).events if e.charged} == {1}


def test_repeated_caption_stays_with_its_numbered_row_and_column() -> None:
    ref = Reference(
        [
            Item("text", f"Supporting file (member {col})", value=value if col == 1 else None, ctx=f"Group {n}")
            for n, value in enumerate(("Passport", "Bill"), 1)
            for col in (1, 2)
        ],
        [],
        "rules",
    )
    line = "<tr><td>Group {}</td><td>Supporting file</td><td>Supporting file: {}</td><td>Supporting file: {}</td></tr>"
    first = line.format(1, "Passport", "[___]")
    second = line.format(2, "Bill", "[___]")
    md = "<table>" + first + second + "</table>"
    assert score_forms(ref, md).score == 1
    for wrong in (
        md.replace("Passport", "Bill"),
        md.replace(first, line.format(1, "[___]", "Passport")),
        md.replace("[___]", "Permit"),
        md.replace(second, ""),
        md.replace(first, first + line.format(1, "Receipt", "[___]")),
    ):
        assert score_forms(ref, wrong).score < 1
    flat = "Group 1\nSupporting file\nPassport\n/ X\nGroup 2\nSupporting file\nBill\n/"
    assert {e.item for e in score_forms(ref, flat).events if e.charged} == {1, 3}
    assert any(e.item == 2 and e.charged for e in score_forms(ref, flat.replace("Bill", "Invoice")).events)


def test_date_box_markup_does_not_change_or_supply_a_digit() -> None:
    loc = FieldLocation(anchor="When will you start?", header="Date (YYYYMMDD)")
    ref = Reference([Item("text", "Start date", value="20270415", location=loc)], [], "rules")
    text = (
        "When will you start?\nDate (YYYYMMDD) "
        r"$\left\lfloor {2}_{\parallel }{0}_{\parallel }{2}_{\parallel }{7}\right\rfloor "
        r"0_{\parallel }{4}_{\parallel }{1}_{\parallel }{5}$"
    )
    assert score_forms(ref, text).score == 1
    for wrong in (
        text.replace("{7}", "{6}"),
        text.replace("{7}", ""),
        text.replace("{7}", "{7}{1}"),
        text.replace("{7}", "{-7}"),
    ):
        assert score_forms(ref, wrong).score < 1


def test_ordinal_below_heading_owns_its_answer_only() -> None:
    ref = Reference([Item("text", "2. Identifying features (1)", value="Scar on left knee")], [], "rules")
    line = "2. Identifying features\n\n(1) Scar on left knee\n(2) Tattoo"
    assert score_forms(ref, line).score == 1
    assert score_forms(ref, line.replace("Scar", "Bruise")).score < 1
    assert score_forms(ref, line.replace("(1)", "(2)")).score < 1
    assert (
        score_forms(
            ref, line.replace("Scar on left knee", "Tattoo").replace("(2) Tattoo", "(2) Scar on left knee")
        ).score
        < 1
    )


def test_bracketed_blank_box_count_is_not_an_entered_amount() -> None:
    ref = reference_from_rules(
        [{"id": "q", "type": "form_field", "label": "Income due", "value_type": "text", "value": ""}],
        locations={"q": {"row": "Income", "header": "Amount"}},
    )
    assert ref
    table = "| Kind | Amount |\n|---|---|\n| Income | {} |"
    for blank in ["[6 empty boxes]", "[7 empty checkboxes]", "- [three blank entry boxes]"]:
        assert score_forms(ref, table.format(blank)).score == 1
    for wrong in ["6", "6 empty boxes", "[6 empty boxes] 145", "[6 filled boxes]"]:
        assert score_forms(ref, table.format(wrong)).score < 1


def test_letter_prefixed_id_requires_one_character_in_each_cell() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "Licence number", "value_type": "text", "value": "XY1234567890"}]
    )
    assert ref
    row = "| Licence number | X | Y | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 0 |"
    assert score_forms(ref, row).score == 1
    assert score_forms(ref, row.replace(" Y ", " Z ")).score < 1
    assert score_forms(ref, row.replace(" 5 |", "")).score < 1
    assert score_forms(ref, row + " 2 |").score < 1


def test_repeated_short_subheadings_are_not_data_and_do_not_create_absent_rows() -> None:
    labels = ["Trip", "Actual start date", "Actual end date", "Notes"]
    fields = {}
    rules = []
    for row, answers in enumerate((("Rome", "2005", "2006", "Fair"), ("Bonn", "2007", "2008", "Fine"), ("",) * 4), 1):
        for col, value in enumerate(answers, 1):
            ident = f"{row}-{col}"
            fields[ident] = {
                "anchor": labels[0],
                "header": labels[col - 1],
                "width": 4,
                "column": col,
                "body_row": row,
                "body_rows": 3,
            }
            rules.append(
                {
                    "type": "form_field",
                    "id": ident,
                    "label": f"Item {row} slot {col}",
                    "value_type": "text",
                    "value": value,
                }
            )
    ref = forms_reference({"field_locations": fields}, rules)
    assert ref
    start = "<table><tr><th>Trip</th><th>Actual start date</th><th>Actual end date</th><th>Notes</th></tr>"
    body = (
        "<tr><td>Rome</td><td>2005</td><td>2006</td><td>Fair</td></tr>"
        "<tr><td>Bonn</td><td>2007</td><td>2008</td><td>Fine</td></tr></table>"
    )
    stacked = (
        '<table><tr><th rowspan="2">Trip</th><th colspan="2">Actual start date</th>'
        '<th colspan="2">Actual end date</th><th rowspan="2">Notes</th></tr>'
        "<tr><th>Start date</th><th>End date</th></tr>"
    ) + body
    padded = start.replace("<th>Notes", '<th colspan="2">Notes') + body.replace(
        "Fair</td>", "Fair</td><td></td>"
    ).replace("Fine</td>", "</td><td>Fine</td>")
    merged = start + body.replace("<td>Fine", '<td rowspan="2">Fine').replace(
        "</table>", "<tr><td></td><td></td><td></td></tr></table>"
    )

    def failed(text: str) -> set[int]:
        return {e.item for e in score_forms(ref, text).events if e.item >= 0}

    for text in (stacked, padded):
        assert failed(text) == set(range(8, 12))
        assert failed(text.replace("2005", "2007")) == {1, 8, 9, 10, 11}
        assert 0 in failed(text + "\n# Copy\n" + text.replace("Rome", "Faro"))
    assert 0 in failed(stacked.replace("Start date", "End date"))
    assert 3 in failed(padded.replace("Fair</td><td>", "Fair</td><td>Stray"))
    assert failed(merged) == set(range(4, 12))
    assert 1 in failed(merged.replace("2005", "2009"))


def test_detached_multiword_component_does_not_hide_under_a_blank_in_either_record() -> None:
    locs = {
        str(i): {"anchor": "Dependants", "option": "Date and place of birth", "body_rows": 2, "body_row": i}
        for i in [1, 2]
    }
    rules = [
        {"type": "form_field", "id": str(i), "label": f"Dependant — Date and place of birth ({i})", "value": ""}
        for i in [1, 2]
    ]
    ref = forms_reference({"field_locations": locs}, rules)
    assert ref
    lines = ["Dependants", "Date and place of birth ... [___]", "Date and place of birth ... [___]"]
    assert score_forms(ref, "\n".join(lines + ["Place of work: Cardiff"])).score == 1
    for i in (0, 1):
        output = "\n".join(lines[: i + 2] + ["\nPlace of birth: Cardiff"] + lines[i + 2 :])
        assert {e.item for e in score_forms(ref, output).events if e.charged} == {i}


def test_named_grid_requires_the_same_empty_gutter_before_all_amounts() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": f"31 Partner 1 — Gross sales — Period {j}",
                "value_type": "text",
                "value": v,
            }
            for j, v in enumerate(("880", None), 1)
        ]
    )
    assert ref
    ref.page_text = "3 Partner 1\n30 Details\n31 Gross sales"
    md = "## Summary\n**3** Partner 1\n| | | Period 2 | Period 1 |\n|31 Gross sales| | |880|"
    assert score_forms(ref, md).score == 1
    split = md.replace("31 Gross sales|", "31|Gross sales")
    subheading = split.replace("Partner 1", "Partner 1\n## 30 Details")
    assert score_forms(ref, subheading).score == 1
    for wrong in (
        subheading.replace("30 Details", "40 Details"),
        split.replace("Gross sales", "Gross costs"),
        split.replace("Gross sales", "Gross sales [x]"),
        split.replace("Gross sales", "Gross sales 50"),
        split.replace("31|", "32|"),
        md.replace("Partner 1", "Partner 2"),
        md.replace("Partner 1", "Partner 1\n**4** Partner 2"),
        md.replace("**3**", "**4**"),
        md.replace("sales| |", "sales|97|"),
        md.replace("sales| |", "sales 97| |"),
        md.replace("sales| | |880", "sales| |880| "),
        md.replace("sales| | |880", "sales| |[x]|880"),
        md.replace("sales| | |880", "sales| |880"),
        md.replace("Period 2", "Period 1"),
        md + "\n|31 Gross sales| | |886|",
    ):
        assert score_forms(ref, wrong).score < 1
