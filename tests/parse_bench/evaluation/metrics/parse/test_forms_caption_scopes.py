"""Printed captions and unambiguous entry boundaries in sparse rules."""

from typing import Any

from parse_bench.evaluation.metrics.parse.forms_v2 import forms_reference, score_forms


def _rule(key: str, label: str | list[str], value: str | bool) -> dict[str, Any]:
    return {
        "id": key,
        "type": "form_field",
        "label": label,
        "value_type": "checkbox" if isinstance(value, bool) else "text",
        "value": value,
    }


def test_repeated_numeric_code_beside_caption_is_not_part_of_the_account_number() -> None:
    ref = forms_reference({}, [_rule("a", "1 Member number", "414424"), _rule("b", "2 Account code", "748833")])
    assert ref
    md = "Member number 1 414424\n2 Account code 2 748833"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("748833", "414424")).score < 1
    assert score_forms(ref, md.replace(" 1 414424", " 2 414424")).score < 1
    assert score_forms(ref, md + "\nMember number 1 900888").score < 1


def test_date_range_labels_ignore_unrelated_prose() -> None:
    ref = forms_reference({}, [_rule("a", "From", "2024 01 04"), _rule("b", "To", "2024 07 09")])
    assert ref
    md = "From date of printing\n1 From 2024/01/04 To 2024/07/09"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("01/04", "04/01")).score < 1
    assert score_forms(ref, md.replace("07/09", "01/04")).score < 1


def test_numbered_amount_requires_its_heading_and_column_code() -> None:
    ref = forms_reference({}, [_rule("due", "XY2 col. 5 — Taxable sales", "12.480")])
    assert ref
    md = "**XY2 Taxable sales**\n4 Exemptions [___] ,00\n5 12.480 ,00"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("12.480", "12.400")).score < 1
    assert score_forms(ref, md.replace("5 12", "4 12")).score < 1
    assert score_forms(ref, md + "\n5 14.500 ,00").score < 1


def test_numbered_subtotal_accepts_one_word_only_with_full_range() -> None:
    ref = forms_reference(
        {},
        [
            _rule("a", "351 Total (310 to 320)", "421"),
            _rule("b", "352 Final fees", "234"),
            _rule("c", "353 Other costs", "124"),
        ],
    )
    assert ref
    md = "|Total (310 to 320)|351|421|\n|Final fees|352|234|\n|Other costs|353|124|"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("421", "244")).score < 1


def test_example_inside_prompt_does_not_shift_answer_positions() -> None:
    loc = {"anchor": "qualify for insurance", "width": 2}
    ref = forms_reference(
        {"field_locations": {"a": dict(loc, column=1, option="Member"), "b": dict(loc, column=2, option="Partner")}},
        [_rule("a", "Insurance — Member", False), _rule("b", "Insurance — Partner", True)],
    )
    assert ref
    md = "Mark ☒ if you qualify for insurance [ ] [x]"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("[ ] [x]", "[x] [ ]")).score < 1
    assert score_forms(ref, md.replace("[ ] ", "")).score < 1


def test_checkbox_pairs_stay_with_labels_on_the_same_line() -> None:
    heading = "Applicant type"
    loc = {"anchor": heading, "choices": "A B", "after": True}
    ref = forms_reference(
        {"field_locations": {"a": dict(loc, option="A"), "b": dict(loc, option="B")}},
        [_rule("a", [heading, "A"], False), _rule("b", [heading, "B"], True)],
    )
    assert ref
    md = "Applicant type\n[ ] A\n[x] B\n[ ] Next"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("[x] B", "[ ] B")).score < 1


def test_choice_question_ends_with_a_separate_amount() -> None:
    heading = "Pay each"
    loc = {"anchor": heading, "choices": "day week", "after": True}
    ref = forms_reference(
        {"field_locations": {"a": dict(loc, option="day"), "b": dict(loc, option="week")}},
        [
            _rule("a", [heading, "day"], False),
            _rule("b", [heading, "week"], True),
            _rule("c", "3. Pay each (frequency) €", "570"),
        ],
    )
    assert ref
    md = "Pay each (frequency) day [ ] week [x] € 570"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("570", "571")).score < 1
    assert score_forms(ref, md.replace("week [x]", "week [ ]")).score < 1


def test_legend_code_in_blank_grid_cell_is_an_invented_entry() -> None:
    meta = {
        "printed_text": "Kind. N = New, R = Repeat",
        "field_locations": {
            "kind": {"anchor": "Kind", "header": "Kind", "width": 2, "column": 1, "body_rows": 1, "body_row": 1}
        },
    }
    ref = forms_reference(meta, [_rule("kind", "Kind row 1", "")])
    assert ref
    md = "|Kind|Value|\n|---|---|\n| |42|"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("| |42|", "|N|42|")).score < 1
    assert score_forms(ref, md.replace("| |42|", "|N/A|42|")).score == 1


def test_repeated_declaration_requires_same_printed_suffix_everywhere() -> None:
    clause = "I certify that the supplied information is correct"
    ref = forms_reference(
        {"printed_text": clause + " for employees. " + clause + " for delegates."},
        [_rule("name", "I certify", "Ada Lovelace")],
    )
    assert ref
    md = "I certify Ada Lovelace that the supplied information is correct"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("Ada", "Eve")).score < 1
    assert score_forms(ref, md.replace("correct", "unknown")).score < 1


def test_written_date_units_own_their_component_digits() -> None:
    rules = [
        _rule(u, ["Delegate", "Data di nascita", u], v) for u, v in [("giorno", "22"), ("mese", "07"), ("anno", "2012")]
    ]
    ref = forms_reference({}, rules)
    assert ref
    md = "Delegate\nData di nascita giorno mese anno: 22 07 2012"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("22 07", "07 22")).score < 1


def test_numbered_headers_locate_standalone_fields_beside_a_row_stub() -> None:
    fields = [
        {"type": "field", "field": "text", "label": f"AB9 col. {j} — Stock items — {name}", "value": amount}
        for j, name, amount in [(1, "Opening", "245"), (2, "Closing", "940")]
    ]
    ref = forms_reference({"forms": {"gt": {"pages": [{"items": fields}]}}}, [])
    assert ref
    output = "| | |1|2|\n|---|---|---|---|\n|AB9|Stock items|245|940|"
    assert score_forms(ref, output).score == 1
    assert score_forms(ref, output.replace("245|940", "940|245")).score < 1
    assert score_forms(ref, output.replace("1|2", "2|1")).score < 1
    assert score_forms(ref, output.replace("AB9", "AB8")).score < 1
    assert score_forms(ref, output + "\n|AB9|Stock items|999|940|").score < 1


def test_footnote_mark_separates_an_auxiliary_code_from_a_signature() -> None:
    rules = [
        dict(_rule("sig", "Delegation: Unit A", False), value_type="signature"),
        _rule("code", "Unit A *: region", ""),
    ]
    ref = forms_reference({}, rules)
    assert ref
    for md in ("Unit A [___]\n* [___]", "Unit A *: [___]\n[___]"):
        assert score_forms(ref, md).score == 1
        wrong = md.replace("* [___]", "* 4").replace("*: [___]", "*: 4")
        assert {e.item for e in score_forms(ref, wrong).events if e.charged} == {1}
        assert score_forms(ref, md.splitlines()[0]).score < 1
        assert score_forms(ref, md + "\n" + wrong).score < 1


def test_adjacent_section_code_stops_repeated_caption_lookup() -> None:
    loc = {"fee": {"anchor": "BA2 Annual fees", "option": "2"}, "date": {"anchor": "Agent 1", "option": "Date"}}
    ref = forms_reference(
        {"field_locations": loc},
        [_rule("fee", "Annual fees second amount", "746"), _rule("date", "First date", "2018")],
    )
    assert ref
    md = "BA2 Annual fees\n2: 746\nBA3 Charges\n2: 500\nAgent 1\nDate: 2018\nAgent 2\nDate: 2020"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("746", "500")).score < 1
    assert score_forms(ref, md.replace("Date: 2018\n", "")).score < 1


def test_caption_with_adjacent_printed_code_stays_with_its_own_number() -> None:
    ref = forms_reference(
        {"field_locations": {"id": {"anchor": "Prefix 3", "number": "4"}}},
        [_rule("id", "Foreign registration", "748122")],
    )
    assert ref
    md = "Prefix 3 [___]\n4 748122\nSection 9\n4 Other"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("4 748122", "5 748122")).score < 1


def test_paired_owner_coordinates_survive_abbreviated_labels() -> None:
    loc = {"anchor": "Amount paid excluding expenses", "number": "25"}
    ref = forms_reference(
        {"field_locations": {"a": dict(loc, option="Member"), "b": dict(loc, option="Partner")}},
        [_rule("a", "Eligible member costs", "52"), _rule("b", "Eligible partner costs", "71")],
    )
    assert ref
    md = "## 25 - Payments\nMember Partner\nAmount paid excluding expenses: 52 | 71"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("52 | 71", "71 | 52")).score < 1


def test_parenthesized_example_does_not_reverse_alternating_choices() -> None:
    loc = {"anchor": "Due every", "choices": "day week", "after": True}
    ref = forms_reference(
        {"field_locations": {"a": dict(loc, option="day"), "b": dict(loc, option="week")}},
        [_rule("a", "Day", False), _rule("b", "Week", True)],
    )
    assert ref
    md = "Due every [ ] day [x] week (☒ the frequency)"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("[x] week", "[ ] week")).score < 1


def test_flattened_owner_checkbox_accepts_only_unique_full_prompt() -> None:
    loc = {"anchor": "Business 1", "option": "First partner", "until": "Description"}
    title = "20 - First partner receives income — Business 1"
    ref = forms_reference({"field_locations": {"mark": loc}}, [_rule("mark", title, True)])
    assert ref
    md = "[x] " + title + "\nDescription of Business 1"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md + "\n[ ] " + title).score < 1
    assert score_forms(ref, md.replace("[x]", "[ ]")).score < 1


def test_bold_owner_list_after_grid_does_not_shift_into_next_question() -> None:
    ref = forms_reference(
        {},
        [_rule("a", "8 - (i) Rental income — Member", "73246"), _rule("b", "8 - (i) Rental income — Partner", "19723")],
    )
    assert ref
    md = (
        "## 8 - Details\n|Row|Type|\n|---|---|\n|A|B|\n\n**(i) Rental income**\n"
        "**Member:** [___] 7 3 , 2 4 6 .00\n**Partner:** [___] 1 9 , 7 2 3 .00\n"
        "**(ii) Percentage**\n**Member:** 30\n**Partner:** 70"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("2 4 6", "2 4 5")).score < 1
    assert score_forms(ref, md.replace("7 2 3 .00", "7 2 3 .40")).score < 1


def test_emphasized_captions_require_one_answer_per_numbered_section() -> None:
    loc = {
        "a": {"anchor": "2A.", "header": "City", "until": "2B."},
        "b": {"anchor": "2B.", "header": "City", "until": "3."},
    }
    ref = forms_reference(
        {"field_locations": loc},
        [
            {"id": key, "type": "form_field", "label": f"2{key.upper()}. City", "value_type": "text", "value": val}
            for key, val in [("a", "Bath"), ("b", "York")]
        ],
    )
    assert ref
    md = "**2A. Home address:**\n**City:** Bath\n**2B. Postal address:**\n**City:** York\n**3. Phone:**"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("Bath", "York")).score < 1
    assert score_forms(ref, md.replace("Bath", "Bath\nCity: Leeds")).score < 1
    assert score_forms(ref, md.replace("**City:** York", "")).score < 1


def test_parenthetical_note_split_before_the_digit_boxes_is_part_of_the_caption() -> None:
    ref = forms_reference({}, [_rule("id", "Code (if known)", "5627")])
    assert ref
    output = "Code\n(if known): 5 6 2 7"
    assert score_forms(ref, output).score == 1
    for wrong in (output[:-1] + "1", output + " 9", output + "\n8", output + "\n" + output[:-1] + "3"):
        assert score_forms(ref, wrong).score < 1
    assert score_forms(ref, output + "\nCode (if known): 1234").score < 1


def test_repeated_title_with_one_explicit_list_of_two_response_lines() -> None:
    loc = {"anchor": "Holder and ID:", "width": 2}
    ref = forms_reference(
        {"field_locations": {"a": dict(loc, column=1), "b": dict(loc, column=2)}},
        [
            {"type": "form_field", "value_type": "text", "id": k, "label": h, "value": None}
            for k, h in [("a", "Holder"), ("b", "Holder ID")]
        ],
    )
    assert ref
    md = "- **Holder and ID:**\n    - : [___]\n    - : [___]\n- **Amount:** 50\n\n* Holder and ID:\n* Attach evidence"
    assert score_forms(ref, md).score == 1
    for i, index in enumerate((md.index("[___]"), md.rindex("[___]"))):
        filled = md[:index] + "451" + md[index + 5 :]
        assert {e.item for e in score_forms(ref, filled).events if e.charged} == {i}
    assert score_forms(ref, md.replace("    - : [___]\n", "", 1)).score < 1
    assert score_forms(ref, md.replace("* Holder and ID:", "* Holder and ID: 456 123")).score < 1
    assert score_forms(ref, md.replace("* Holder and ID:", "* Holder and ID:\n    - : 125\n    - : 312")).score < 1


def test_response_line_between_full_width_instruction_and_next_table() -> None:
    title = "7 New address (street and city)."
    note = "For PO boxes, see instructions."
    ref = forms_reference(
        {},
        [
            {
                "type": "form_field",
                "value_type": "text",
                "id": "a",
                "label": title,
                "value": "18 Elm Street, York",
                "printed_value_prefix": note,
            },
            {"type": "form_field", "value_type": "text", "id": "b", "label": "Country", "value": "UK"},
        ],
    )
    assert ref
    md = (
        f'<table><tr><td colspan="2">{title} {note}</td></tr></table>\n\n'
        "18 Elm Street, York\n\n<table><tr><td>Country</td><td>UK</td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("18 Elm", "81 Elm")).score < 1
    assert score_forms(ref, md.replace("18 Elm", "22 Pine\n18 Elm")).score < 1
    assert score_forms(ref, md.replace("instructions.", "instructions. 22 Pine")).score < 1


def test_a_detached_measurement_requires_both_unique_unit_labels() -> None:
    loc = {"anchor": "2. Duration", "until": "3. Details", "option": "Minutes"}
    ref = forms_reference(
        {"field_locations": {"b": loc}},
        [
            {"type": "form_field", "value_type": "text", "id": k, "label": h, "value": v}
            for k, h, v in [("a", "Hours", "5"), ("b", "Minutes", "35")]
        ],
    )
    assert ref
    md = "2. Duration\n3. Details\n\nHours `5` Minutes `35`"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("35", "53")).score < 1
    assert score_forms(ref, md + "\nMinutes: 45").score < 1
    assert score_forms(ref, md.replace("3. Details", "Minutes: 45\n3. Details")).score < 1
    assert score_forms(ref, md.replace("Hours", "Days")).score < 1


def test_a_new_question_cannot_supply_the_missing_mark_of_a_yes_no_pair() -> None:
    loc = {"anchor": "Are you employed", "option": "No", "choices": "Yes No", "after": True}
    ref = forms_reference(
        {"field_locations": {"no": loc}},
        [{"type": "form_field", "label": "No", "id": "no", "value_type": "checkbox", "value": True}],
    )
    assert ref
    line = "Are you employed? Yes [ ] No"
    assert score_forms(ref, line + "\n[x] 43. Subscribe").score < 1
    assert score_forms(ref, line + "\n[x] File return").score < 1
    assert score_forms(ref, line + " [x]\nNo [ ]").score < 1
    assert score_forms(ref, line + " [x]\n[ ] No").score < 1
    assert score_forms(ref, line + "\n[x]").score == 1
    assert score_forms(ref, line + " [x]\n[ ] File return").score == 1


def test_a_leading_mark_cannot_rescue_conflicting_numbered_copies() -> None:
    heading = "2. If changes occurred insert ☒ in the box"
    loc = {"number": "2", "option": "If changes occurred"}
    ref = forms_reference(
        {"field_locations": {"change": loc}},
        [{"type": "form_field", "label": heading, "id": "change", "value_type": "checkbox", "value": False}],
    )
    assert ref
    leading = "[ ] " + heading
    assert score_forms(ref, leading).score == 1
    assert score_forms(ref, leading + "\n" + heading.replace("2.", "2. [x]")).score < 1
    assert score_forms(ref, leading + "\n" + heading + " [x]").score < 1
    assert score_forms(ref, leading + "\n" + heading).score == 1


def test_named_box_after_the_prompt_does_not_take_a_different_owners_state() -> None:
    loc = {"anchor": "Business 2", "option": "Shared partnership", "until": "Next question"}
    ref = forms_reference({"field_locations": {"mark": loc}}, [_rule("mark", "Shared partnership — Business 2", False)])
    assert ref
    md = "Business 2\nOther question\nShared partnership\nBusiness 1: [x]\nBusiness 2: [ ]\nNext question"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("[ ]", "[x]")).score < 1
    assert score_forms(ref, md.replace("Business 2: [ ]", "Business 1: [ ]")).score < 1
    assert score_forms(ref, md.replace("[ ]", "[ ]\nBusiness 2: [x]")).score < 1


def test_repeated_amount_caption_does_not_hide_the_preceding_frequency_list() -> None:
    loc = {"anchor": "Amount paid per", "choices": "week month", "after": True}
    ref = forms_reference(
        {"field_locations": {k: dict(loc, option=k) for k in ("week", "month")}},
        [_rule("week", "week", False), _rule("month", "month", True)],
    )
    assert ref
    title = "Amount paid per (☒ the frequency) €:"
    md = title + "\n- [ ] week\n- [x] month\n" + title + " [___]"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("[x]", "[ ]")).score < 1
    assert score_forms(ref, md.replace("[___]", "[ ] week [x] month")).score < 1


def test_leading_option_cannot_hide_a_conflicting_inline_copy() -> None:
    loc = {"anchor": "Contact method", "option": "Post", "until": "Phone"}
    ref = forms_reference({"field_locations": {"post": loc}}, [_rule("post", ["Contact method", "Post"], False)])
    assert ref
    md = "Contact method\n[ ] Post [x] Phone"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("[ ] Post", "[ ] Post [x] Post")).score < 1
    assert score_forms(ref, md.replace("[ ] Post", "[x] Post [ ] Post")).score < 1


def test_unique_caption_in_numbered_section_keeps_its_grid_cell_and_owner() -> None:
    heading = "02 Registered address"
    meta = {"field_locations": {"a": {"anchor": heading, "option": "Region"}}}
    ref = forms_reference(meta, [_rule("a", "Region", "North")])
    assert ref
    start = f"## {heading}\n"
    grid = "<table><tr><td>District</td><td>North</td><td>Region</td><td>North</td></tr></table>"
    assert score_forms(ref, start + grid).score == 1
    assert score_forms(ref, start + grid.replace("Region</td><td>North", "Region</td><td>West")).score < 1
    assert score_forms(ref, start + grid + "\nRegion: South").score < 1
    assert score_forms(ref, start + "## 03 Delivery address\nRegion: North").score < 1
    assert score_forms(ref, start + "North\nRegion").score == 1
    assert score_forms(ref, start + "North\nRegion: West").score < 1
    assert score_forms(ref, start + "District\nNorth\nRegion: [___]").score < 1
    assert score_forms(ref, start + "North\nRegion\n[___]").score < 1


def test_repeated_numbered_heading_conflicts_only_with_its_own_caption() -> None:
    heading = "02 Registered address"
    meta = {"field_locations": {"a": {"anchor": heading, "option": "Region"}}}
    ref = forms_reference(meta, [_rule("a", "Region", "North")])
    assert ref
    first = f"## {heading}\nRegion North\n"
    second = first.replace("North", "West")
    assert score_forms(ref, first + first).score == 1
    assert score_forms(ref, first + second).score < 1
    assert score_forms(ref, second + first).score < 1
    assert score_forms(ref, second.replace("02", "03") + first).score == 1
    assert score_forms(ref, first.replace("Registered", "Shipping") + second).score < 1
    assert score_forms(ref, first + first.replace("North", "[___]")).score < 1
    assert score_forms(ref, second.replace("address", "address of agent") + first).score == 1
    assert score_forms(ref, first.replace("02 ", "02\n")).score == 1
    assert score_forms(ref, first.replace("02 ", "03\n")).score < 1
    assert score_forms(ref, first.replace("02", "03")).score < 1
    assert score_forms(ref, first.replace("Registered", "Shipping")).score < 1


def test_paired_numbered_rows_require_explicit_entries_on_each_side_of_the_slash() -> None:
    ref = forms_reference(
        {"printed_text": "Record 1 Proof supplied /\nRecord 2 Proof supplied /"},
        [
            _rule("a", ["Record 1", "Proof supplied (member 1)"], "Photo ID"),
            _rule("b", "S2 Record 1 — Proof supplied (member 2)", ""),
            _rule("c", ["Record 2", "Proof supplied (member 1)"], "Permit"),
            _rule("d", "S2 Record 2 — Proof supplied (member 2)", ""),
        ],
    )
    assert ref
    md = "Record 1 Proof supplied Photo ID / [___] [x]\nRecord 2 Proof supplied Permit / ___ [ ]"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace(" / [___]", "")).score < 1
    assert score_forms(ref, md.replace("[___]", "Passport")).score < 1
    swap = score_forms(ref, md.replace("Photo ID / [___]", "[___] / Photo ID"))
    assert {e.item for e in swap.events} >= {1, 2}
    assert score_forms(ref, md.replace("[___]", "[___] / Passport")).score < 1
    bullets = (
        "- : [Record 1]\n- **Proof supplied**: Photo ID\n- [___]\n"
        "- : [Record 2]\n- **Proof supplied**: Permit\n- [___]\n"
    )
    assert not any(e.charged for e in score_forms(ref, bullets).events)
    second = bullets.replace("[___]", "Permit", 1)
    assert {e.item for e in score_forms(ref, second).events if e.charged} == {2}
    assert {e.item for e in score_forms(ref, bullets.replace("Photo ID", "Invoice")).events if e.charged} == {1}
    grid = (
        "<table><tr><td>Record 1</td><td>Proof supplied</td><td>Photo ID</td>"
        "<td>/</td><td>___</td><td>X</td></tr></table>"
    )
    assert score_forms(ref, grid + "\n" + md.splitlines()[1]).score == 1
    assert score_forms(ref, grid.replace("___", "Permit") + "\n" + md.splitlines()[1]).score < 1
    assert score_forms(ref, md + "\nS2 Record 1 — Proof supplied (member 2): Passport").score < 1


def test_repeated_table_copies_cannot_disagree_on_a_scoped_value() -> None:
    ref = forms_reference(
        {},
        [
            _rule("a", ["2 Highest qualification", "School name"], "City College"),
            _rule("b", ["3 First degree", "School name"], "West College"),
        ],
    )
    assert ref
    table = (
        "<table><tr><td>2 Highest qualification School name City College</td>"
        "<td>3 First degree School name West College</td></tr></table>"
    )
    assert score_forms(ref, table + "\n" + table).score == 1
    other = table.replace("City College", "Other College")
    for copies in (table + "\n" + other, other + "\n" + table):
        assert score_forms(ref, copies).score < 1


def test_isolated_answer_after_a_printed_example_needs_an_unambiguous_next_question() -> None:
    heading = "2. If changes occurred insert ☒ in the box"
    loc = {"number": "2", "option": "If changes occurred"}
    following = "3. Date of change"
    line = f"{heading}\n- [ ]\n{following}"

    def lost(md: str, next_value: bool | str = "") -> bool:
        ref = forms_reference(
            {"field_locations": {"change": loc}},
            [_rule("change", heading, False), _rule("next", following, next_value)],
        )
        assert ref
        return any(e.item == 0 and e.charged for e in score_forms(ref, md).events)

    assert not lost(line)
    assert lost(line, False)
    for wrong in (
        line.replace("[ ]", "[x]"),
        line.replace("- [ ]", ""),
        line.replace("- [ ]", "[ ]\n[x]"),
        line.replace("- [ ]\n", "[ ] "),
        line.replace("3.", "4."),
        line + "\n" + heading + " [x]",
    ):
        assert lost(wrong)
