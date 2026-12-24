"""Printed slot boundaries must survive compact comparison and Markdown styling."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_explicit_date_units_do_not_trade_digits() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "id": "date", "label": "Start date", "value": "21 03 2015"}],
        locations={"date": {"header": "Start date", "width": 8}},
    )
    assert ref
    output = "Start date Day: 21 Month: 03 Year: 2015"
    assert score_forms(ref, output).score == 1
    assert score_forms(ref, output.replace("21 Month: 03", "2 Month: 103")).score < 1


def test_single_blank_cannot_hide_a_formatted_id_on_the_next_line() -> None:
    rules = [{"type": "form_field", "id": str(i), "label": f"Member ID (part {i})", "value": ""} for i in range(1, 4)]
    locations = {str(i): {"part_of": "Member ID", "column": i, "width": 3} for i in range(1, 4)}
    ref = reference_from_rules(rules, locations=locations)
    assert ref
    assert score_forms(ref, "Member ID [___]").score == 1
    for extra in ("**812-33-7721**", ": 812-33-7721", "- **812-33-7721**", "AB 12345678", "A1234567X"):
        assert score_forms(ref, "Member ID [___]\n" + extra).score < 1
    assert score_forms(ref, "Member ID [___]\nForm 123456").score == 1
    assert score_forms(ref, "Member ID [___]\n23 Form 2025").score == 1
    ref.page_text = "Reference AB 12345678"
    assert score_forms(ref, "Member ID [___]\nAB 12345678").score == 1


def test_currency_unit_attached_to_a_word_does_not_drop_the_sign() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "id": "fee", "label": "Application fee", "value": "180.00"}],
        locations={"fee": {"anchor": "Please charge CAN", "unit": "$", "until": "to my card."}},
    )
    assert ref
    output = "Please charge CAN$ 180.00 to my card."
    assert score_forms(ref, output).score == 1
    for sign in ("−", "-", "- "):
        assert score_forms(ref, output.replace("180.00", sign + "180.00")).score < 1


def test_first_line_of_next_section_cannot_fill_a_blank_address() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "id": "location", "label": "Business location", "value": "19 Oak Street"}],
        locations={"location": {"anchor": "Business location", "until": "Postal code", "body_span": 2}},
    )
    assert ref
    assert score_forms(ref, "Business location\n19 Oak Street\nPostal code 12").score == 1
    assert score_forms(ref, "Business location [___]\n## 19 Oak Street\nPostal code 12").score < 1


def test_mask_caption_alone_or_wrong_control_cannot_pass_even_one_date_part() -> None:
    parts = ("year", "month", "day")
    rules = [{"type": "form_field", "id": part, "label": "From " + part, "value": ""} for part in parts]
    locations = {part: {"part_of": "From year month day", "column": i, "width": 3} for i, part in enumerate(parts, 1)}
    ref = reference_from_rules(rules, locations=locations)
    assert ref

    def misses(answer: str) -> set[int]:
        return {e.item for e in score_forms(ref, "From year month day: " + answer).events if e.item >= 0}

    for answer in ("[___]", "[___]/[___]/[___]", "[___]\n2. Other [___]"):
        assert not misses(answer)
    for answer in ("", "[x]", "[___]/[___]", "[___]\n: **812345**)", "[___]\nFrom year month day: 14"):
        assert misses(answer) == {0, 1, 2}
    for date in ("12. 03. 2026", "01 Jan 2025"):
        assert misses("[___]\n" + date) == {0, 1, 2}


def test_grouped_date_cell_requires_an_intact_row_and_its_own_column() -> None:
    parts = ("day", "month", "year")
    rules = [
        {"type": "form_field", "id": part, "label": "Arrived" if part == "day" else "Arrived " + part, "value": ""}
        for part in parts
    ]
    locations = {
        part: {"part_of": "Arrived DD/MM/YYYY", "header": "Applicant", "column": i, "width": 3}
        for i, part in enumerate(parts, 1)
    }
    ref = reference_from_rules(rules, locations=locations)
    assert ref

    def misses(cells: str, second: str = "Spouse") -> set[int]:
        header = f"<tr><th>Date</th><th>Applicant</th><th>{second}</th></tr>"
        row = "<tr><td>Arrived DD/MM/YYYY</td>" + cells + "</tr>"
        return {e.item for e in score_forms(ref, f"<table>{header}{row}</table>").events if e.item >= 0}

    assert not misses("<td></td><td>01/02/2023</td>")
    assert not misses("<td>[___]</td><td></td>")
    for cells in ("<td></td>", "<td>[x]</td><td></td>", "<td>01/02/2023</td><td></td>", "<td colspan='2'></td>"):
        assert misses(cells) == {0, 1, 2}
    assert misses("<td></td><td></td>", "Applicant") == {0, 1, 2}


def test_inline_name_owns_only_the_slot_between_the_printed_commas() -> None:
    loc = {"anchor": "I authorize the delegate,", "until": ", to file this request."}
    output = "[ ] I authorize the **delegate**, {}, to file this request."
    for name in ("", "Pat Hill"):
        ref = reference_from_rules(
            [{"type": "form_field", "id": "person", "label": "Delegate name", "value": name}],
            locations={"person": loc},
        )
        assert ref
        assert score_forms(ref, output.format(name or "[___]")).score == 1
        assert score_forms(ref, output.format("Eli Hill")).score < 1
        assert score_forms(ref, output.format(name or "[___]") + " [___]").score < 1
    empty = reference_from_rules(
        [{"type": "form_field", "id": "person", "label": "Delegate name", "value": ""}],
        locations={"person": loc},
    )
    assert empty
    assert score_forms(empty, output.format("") + " [___]").score == 1
    assert score_forms(empty, output.format("Eli Hill") + " [___]").score < 1


def test_signed_name_does_not_fill_company_details_or_hide_an_unsigned_block() -> None:
    title = "Owner signature (Companies only, seal and representative)"
    coord = {"anchor": title, "after": True, "body_rows": 2, "until": "Next owner"}
    rules = [
        {"type": "form_field", "id": "sign", "label": "Owner signature", "value_type": "signature", "value": True},
        {"type": "form_field", "id": "seal", "label": "Seal", "value": ""},
        {"type": "form_field", "id": "rep", "label": "Representative", "value": ""},
    ]
    ref = reference_from_rules(
        rules,
        locations={
            "sign": coord,
            "seal": dict(coord, body_row=1),
            "rep": dict(coord, body_row=2),
        },
    )
    assert ref

    def misses(value: str) -> set[int]:
        result = score_forms(ref, f"{title} {value}\nNext owner\n[signature: Pat]")
        return {e.item for e in result.events if e.item >= 0}

    assert not misses("[signature: Lee]")
    assert not misses("\n[___]\n[___]\n[signature: Lee]")
    assert misses("[___]") == {0}
    assert misses("") == {0}
    assert misses("\nAcme\n[___]\n[signature: Lee]") == {1}
    assert misses("\n[___]\nAlex\n[signature: Lee]") == {2}
    assert misses("[signature: Lee]\nAlex")


def test_detached_date_units_keep_values_above_their_own_columns() -> None:
    labels = ["DD", "MM", "YYYY"]
    ref = reference_from_rules(
        [
            {"type": "form_field", "id": unit, "label": ["First visit", unit], "value": digit}
            for unit, digit in zip(labels, ["17", "03", "2019"], strict=True)
        ]
    )
    assert ref
    lines = (
        "First visit: 17 03 DD MM 2019 YYYY",
        "|First visit|17|03|2019| |\n| |DD|MM|YYYY| |",
    )
    for out in lines:
        assert score_forms(ref, out).score == 1
        for i, (digit, wrong) in enumerate((("17", "18"), ("03", "02"), ("2019", "2018"))):
            flipped = score_forms(ref, out.replace(digit, wrong))
            assert {e.label for e in flipped.events if e.charged} == {labels[i]}
        for wrong in (
            out.replace("DD", "MM"),
            out.replace("First visit", "Second visit"),
            out + "\n" + out.replace("17", "18"),
        ):
            assert score_forms(ref, wrong).score < 1


def test_each_endpoint_in_an_explicit_date_range_keeps_its_day_and_month() -> None:
    rules = [
        {"type": "form_field", "id": k, "label": ["When are you travelling", k], "value": v}
        for k, v in [("From", "05/07/2027"), ("To", "06/10/2027")]
    ]
    ref = reference_from_rules(rules)
    assert ref
    line = "When are you travelling?\nDate from DAY 05 MONTH 07 YEAR 2027 to DAY 06 MONTH 10 YEAR 2027"
    assert score_forms(ref, line).score == 1
    for i, (before, after) in enumerate((("05 MONTH 07", "07 MONTH 05"), ("06 MONTH 10", "10 MONTH 06"))):
        assert {e.label for e in score_forms(ref, line.replace(before, after)).events if e.charged} == {
            ("From", "To")[i]
        }
    for wrong in (
        line.replace(" to ", " from "),
        line.replace("travelling", "leaving"),
        line + "\n" + line.replace("06", "08"),
    ):
        assert score_forms(ref, wrong).score < 1


def test_repeated_group_caption_or_child_list_requires_all_parts_in_order() -> None:
    rules = [
        {"type": "form_field", "id": str(i), "label": f"Member ID (part {i})", "value": v}
        for i, v in enumerate(("", "29", ""), 1)
    ]
    locs = {str(i): {"part_of": "Member ID", "column": i, "width": 3} for i in range(1, 4)}
    ref = reference_from_rules(rules, locations=locs)
    assert ref
    for template in (
        "- **Member ID:** {}\n- **Member ID:** {}\n- **Member ID:** {}",
        "Member ID:\n  - {}\n  - {}\n  - {}",
    ):
        ok = template.format("[___]", "29", "[___]")
        assert score_forms(ref, ok).score == 1
        for index in range(3):
            values = ["[___]", "29", "[___]"]
            values[index] = "28"
            assert {e.item for e in score_forms(ref, template.format(*values)).events if e.charged} == {index}
        assert score_forms(ref, ok + "\n" + ok.splitlines()[-1]).score < 1
        assert score_forms(ref, ok.replace("29", "[x]")).score < 1
        assert score_forms(ref, ok.replace("29", "")).score < 1


def test_grouped_date_children_must_keep_their_annotated_unit_and_order() -> None:
    rules = [
        {"type": "form_field", "id": str(i), "label": "Application date — " + unit, "value": ""}
        for i, unit in enumerate(("Day", "Month", "Year"), 1)
    ]
    locations = {str(i): {"part_of": "Application date", "column": i, "width": 3} for i in (1, 2, 3)}
    ref = reference_from_rules(rules, locations=locations)
    assert ref
    md = "Application date:\nDay: ___\nMonth: ___\nYear: ___"
    assert score_forms(ref, md).score == 1
    assert {e.item for e in score_forms(ref, md.replace("Month: ___", "Month: 03")).events if e.charged} == {1}
    for bad in (md.replace("Month: ___", ""), md.replace("Year:", "Day:"), md + "\nYear: 2020", md + "\n15"):
        assert score_forms(ref, bad).score < 1


def test_empty_list_keys_still_require_a_complete_ordered_sequence_of_answers() -> None:
    rules = [{"type": "form_field", "id": str(i), "label": f"Issue code ({i})", "value": ""} for i in range(1, 4)]
    locs = {str(i): {"part_of": "Issue code", "column": i, "width": 3} for i in (1, 2, 3)}
    ref = reference_from_rules(rules, locations=locs)
    assert ref
    md = "- **Issue code:**\n  - : [___]\n  - : [___]\n  - : [___]"
    assert score_forms(ref, md).score == 1
    assert {e.item for e in score_forms(ref, md.replace("[___]", "64", 1)).events if e.charged} == {0}
    assert score_forms(ref, md + "\n  - : 912").score < 1


def test_empty_tags_supply_a_composite_blank_but_cannot_hide_a_partial_id() -> None:
    rules = [{"type": "form_field", "id": str(i), "label": f"Member ID (part {i})", "value": ""} for i in range(1, 4)]
    locations = {str(i): {"part_of": "Member ID", "column": i, "width": 3} for i in range(1, 4)}
    ref = reference_from_rules(rules, locations=locations)
    assert ref
    assert score_forms(ref, "<b>Member</b> ID: <empty/> - <empty/> - <empty/>").score == 1
    assert score_forms(ref, "<b>Member</b> ID: <empty/> - 117 - <empty/>").score < 1
    for value in ("<empty>", "<empty>-<empty>-<empty>"):
        assert score_forms(ref, "Member ID: " + value).score == 1
    for value in ("", "<empty>-<empty>", "<empty>-123-<empty>", "<empty>\n812-33-7721"):
        assert score_forms(ref, "Member ID: " + value).score < 1


def test_editing_one_tagged_id_part_cannot_erase_or_charge_its_siblings() -> None:
    rules = [{"type": "form_field", "id": str(i), "label": f"Member ID (part {i})", "value": ""} for i in range(1, 4)]
    locations = {str(i): {"part_of": "Member ID", "column": i, "width": 3} for i in range(1, 4)}
    ref = reference_from_rules(rules, locations=locations)
    assert ref

    def missing(text: str) -> set[int]:
        return {e.item for e in score_forms(ref, text).events if e.item >= 0}

    for index in range(3):
        for value in ("", "123"):
            slots = ["<empty/>"] * 3
            slots[index] = value
            assert missing("<b>Member</b> ID: " + " - ".join(slots)) == {index}
    text = "Member ID: <empty>-123-<empty>"
    assert missing(text) == {1}
    for extra in ("-<empty>", "\n123", "\nMember ID: <empty>"):
        assert missing(text + extra) == {0, 1, 2}


def test_ordered_date_slots_reject_ambiguous_swaps_without_changing_other_fields() -> None:
    rules = [
        {"id": "in", "type": "form_field", "label": "Arrival date", "value": "03/06/2023"},
        {"id": "out", "type": "form_field", "label": "Departure date", "value": "04/07/2023"},
    ]
    text = "Arrival date: 03/06/2023\nDeparture date: 07/04/2023"
    for order, expected in (("dmy", "3 June 2023"), ("mdy", "6 March 2023")):
        ref = reference_from_rules(rules, locations={"in": {"header": "Arrival date", "width": 8, "date_order": order}})
        assert ref
        assert score_forms(ref, text).score == 1
        assert score_forms(ref, text.replace("03/06/2023", expected)).score == 1
        wrong = score_forms(ref, text.replace("03/06", "06/03"))
        assert [(e.item, e.cls) for e in wrong.events if e.charged] == [(0, "critical")]
