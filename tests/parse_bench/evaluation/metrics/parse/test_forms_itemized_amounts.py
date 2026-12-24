"""Printed field IDs distinguish a missing amount from a literal zero."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_repeated_code_in_prose_cannot_supply_a_missing_or_wrong_amount() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "12345 (12) Annual rebate", "value_type": "text", "value": "0.00"},
            {"type": "form_field", "label": "12346 (13) Closing balance", "value_type": "text", "value": "20.00"},
        ]
    )
    assert ref
    md = "**Annual rebate:**\nEnter 0 on line 12345. **12345** – •12: 0.00\nClosing balance 12346 = 13: 20.00"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("0.00\n", "[___]\n")).score < 1
    assert score_forms(ref, md.replace("•12", "•13")).score < 1
    assert score_forms(ref, md.replace("**12345**", "**12347**")).score < 1
    assert score_forms(ref, md.replace("20.00", "-20.00")).score < 1
    assert score_forms(ref, md + "\nClosing balance 12346 = 13: 10.00").score < 1


def test_itemized_description_blank_does_not_replace_a_zero_amount() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "14A Allowances (specify)", "value_type": "text", "value": None},
            {"type": "form_field", "label": "14A Allowances — amount", "value_type": "text", "value": "0.00"},
            {"type": "form_field", "label": "14B Allowances — amount", "value_type": "text", "value": "550.00"},
        ]
    )
    assert ref
    md = "14 Allowances *(specify)*\n14A [___] 0.00\n14B Travel 550.00"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("[___]", "Bonus")).score < 1
    assert score_forms(ref, md.replace("0.00\n", "[___]\n")).score < 1
    assert score_forms(ref, md.replace("14A", "14B")).score < 1
    assert score_forms(ref, md.replace("14 Allowances", "15 Allowances")).score < 1
    assert score_forms(ref, md.replace("550.00", "-550.00")).score < 1
    assert score_forms(ref, md + "\n14A [___] 50.00").score < 1


def test_amount_between_code_and_line_number_is_bound_to_one_row_only() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "12345 (12) Annual rebate", "value_type": "text", "value": "0.00"}]
    )
    assert ref
    heading = "## Annual rebate:\nEnter 0 on line 12345 if excluded.\n"
    row = "<tr><td>12345</td><td>–</td><td>0.00</td><td>•12</td></tr>"
    md = heading + "<table>" + row + "</table>"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, heading + "12345 − 0.00 • **12**").score == 1
    assert score_forms(ref, "Annual rebate: 12345 + 0.00 12").score == 1
    assert score_forms(ref, md.replace("0.00", "[___]")).score < 1
    assert score_forms(ref, md.replace("0.00", "1.00")).score < 1
    assert score_forms(ref, md.replace("•12", "•13")).score < 1
    assert score_forms(ref, md.replace("<td>0.00", "</tr><tr><td>0.00")).score < 1
    assert score_forms(ref, md + "\n12345 – 1.00").score < 1


def test_lettered_grid_requires_an_amount_in_the_same_row_under_its_own_heading() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "12A Rebates (specify)", "value_type": "text", "value": None},
            {"type": "form_field", "label": "12A Rebates — amount", "value_type": "text", "value": "0.00"},
            {"type": "form_field", "label": "12B Rebates — amount", "value_type": "text", "value": "56.00"},
        ]
    )
    assert ref
    md = "| 12 | Rebates (specify) | |\n| 12A | | 0.00 |\n| 12B | Travel | 56.00 |"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("0.00", "[___]")).score < 1
    assert score_forms(ref, md.replace("0.00", "").replace("Travel", "0.00")).score < 1
    assert score_forms(ref, md.replace("12A | |", "12A | Other |")).score < 1
    assert score_forms(ref, md.replace("12 | Rebates", "13 | Rebates")).score < 1
    assert score_forms(ref, md + "\n| 12A | | 20.00 |").score < 1


def test_standalone_lettered_code_does_not_borrow_zero_from_the_next_item() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "12A Rebates — amount", "value_type": "text", "value": "0.00"}]
    )
    assert ref
    md = "**12** Rebates (specify)\n**12A**\n0.00\n12B\n0.00"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("0.00\n12B", "12B")).score < 1
    assert score_forms(ref, md.replace("0.00\n12B", "[___]\n12B")).score < 1


def test_printed_instructions_do_not_supply_or_hide_a_trailing_code_amount() -> None:
    caption = "Balance carried forward: Amount 6A less amount 6B"
    note = '(enter "0" if negative)'
    ref = reference_from_rules(
        [{"type": "form_field", "label": "6C " + caption, "value_type": "text", "value": "0.00"}]
    )
    assert ref
    ref.page_text = f"{caption}\n{note} 6C"
    for md in [f"{caption}\n\n{note}\n\n0.00\n\n6C", f"| {caption} {note} | 0.00 | 6C |"]:
        assert score_forms(ref, md).score == 1
        assert score_forms(ref, md.replace("0.00", "0.01")).score < 1
        assert score_forms(ref, md.replace("0.00", "")).score < 1
        assert score_forms(ref, md.replace("6C", "6D")).score < 1
        assert score_forms(ref, md + "\n" + md.replace("0.00", "0.01")).score < 1


def test_numbered_amount_with_a_separate_caption_cell_keeps_a_literal_zero() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "14 Travel allowance", "value": "0.00"},
            {"type": "form_field", "label": "15 Mileage", "value": "35.00"},
        ]
    )
    assert ref
    output = "| 14 | Travel allowance | 0.00 |\n| 15 | Mileage | 35.00 |"
    assert score_forms(ref, output).score == 1
    for wrong in ("", "25.00", "[___]"):
        assert score_forms(ref, output.replace("0.00", wrong)).score < 1
    assert score_forms(ref, output + "\n| 14 | Travel allowance | 99.00 |").score < 1


def test_lettered_rows_keep_the_description_beside_an_inline_group_title() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "12A Rebates (specify)", "value": ""},
            {"type": "form_field", "label": "12A Rebates — amount", "value": "0.00"},
            {"type": "form_field", "label": "12B Rebates — amount", "value": "56.00"},
        ]
    )
    assert ref
    output = "| 12 Rebates (specify) | 12A | | 0.00 |\n| | 12B | Travel | 56.00 |"
    assert score_forms(ref, output).score == 1
    assert score_forms(ref, output.replace("12A | |", "12A | Other |")).score < 1
    assert score_forms(ref, output.replace("0.00", "1.00")).score < 1


def test_lettered_rows_keep_their_group_after_a_detached_decimal() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "12A Rebates — amount", "value": "44.00"},
            {"type": "form_field", "label": "12B Rebates — amount", "value": "0.00"},
        ]
    )
    assert ref
    for layout in ("12 Rebates (specify)\n12A\n44.00", "12 Rebates (specify) 12A 44.00"):
        output = layout + "\n12B\n0.00"
        assert score_forms(ref, output).score == 1
        for wrong in (
            output.replace("12A", "12B"),
            output.replace("44.00", "0.00"),
            output.replace("0.00", "44.00"),
            output.replace("12 Rebates", "13 Rebates"),
            output + "\n12B\n45.00",
        ):
            assert score_forms(ref, wrong).score < 1


def test_packed_amount_needs_both_its_own_code_and_the_next_subrow_boundary() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "12A Rebates (specify)", "value": ""},
            {"type": "form_field", "label": "12A Rebates — amount", "value": "0.00"},
            {"type": "form_field", "label": "12B Rebates — amount", "value": "56.00"},
        ]
    )
    assert ref

    def charged(cell: str) -> set[int]:
        output = "<table><tr><td>Statement</td><td>" + cell + "</td></tr></table>"
        return {e.item for e in score_forms(ref, output).events if e.charged}

    cell = "12 Rebates (specify)<br>12A 0.00<br>12B Travel 56.00"
    assert 1 not in charged(cell)
    assert 1 in charged(cell.replace("12B", "13B"))
    assert 1 in charged(cell.replace("12 Rebates", "13 Rebates"))
    for wrong in ("", "56.00", "0.00 2.00", "0.00 12A 5.00"):
        assert 1 in charged(cell.replace("0.00", wrong))


def test_deleting_a_zero_cannot_repair_the_neighboring_description() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "12A Rebates (specify)", "value": ""},
            {"type": "form_field", "label": "12A Rebates — amount", "value": "0.00"},
        ]
    )
    assert ref
    line = "12 Rebates (specify) 12A "
    assert score_forms(ref, line + "[___] 0.00").score == 1
    complete = score_forms(ref, line + "0.00")
    assert [(e.item, e.kind) for e in complete.events if e.charged] == [(0, "empty field omitted")]
    for amount in ("", "62.00"):
        changed = score_forms(ref, line + amount)
        assert changed.score < complete.score
        assert {e.item for e in changed.events if e.charged} == {0, 1}


def test_trailing_padding_cannot_move_a_decimal_into_a_description() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "12A Rebates (specify)", "value": ""},
            {"type": "form_field", "label": "12A Rebates — amount", "value": "0.00"},
            {"type": "form_field", "label": "12B Rebates (specify)", "value": ""},
            {"type": "form_field", "label": "12B Rebates — amount", "value": "56.00"},
        ]
    )
    assert ref
    for desc in (" | ", " <empty></empty>"):
        md = f"| 12 Rebates (specify) | | |\n| 12A{desc} | 0.00 | |\n| 12B{desc} | 56.00 | |"
        assert score_forms(ref, md).score == 1
        for wrong in (
            md.replace("0.00", "56.00"),
            md.replace("0.00", ""),
            md.replace("0.00 | |", "0.00 | 8.00 |"),
            md.replace(f"12A{desc}", "12A"),
        ):
            assert score_forms(ref, wrong).score < 1


def test_amount_header_cannot_supply_a_missing_lettered_subrow() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "12A Rebates (specify)", "value": ""},
            {"type": "form_field", "label": "12A Rebates — amount", "value": "0.00"},
        ]
    )
    assert ref
    output = "| Item | Notes | Amount |\n| 11 Travel | | 0.00 |\n| 12 Rebates (specify) | | |\n| 12A | | 0.00 |"
    assert score_forms(ref, output).score == 1
    assert 1 in {e.item for e in score_forms(ref, output.replace("12A", "13C")).events if e.charged}


def test_numbered_item_in_another_panel_cannot_steal_a_lettered_amount() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "12A Rebates (specify)", "value": ""},
            {"type": "form_field", "label": "12A Rebates — amount", "value": "0.00"},
            {"type": "form_field", "label": "4 Tax accrued", "value": "44.00"},
        ]
    )
    assert ref

    def missing(output: str) -> set[int]:
        return {e.item for e in score_forms(ref, output).events if e.charged}

    text = "12 Rebates (specify)\n4 Tax accrued\n44.00\n12A\n0.00"
    assert 1 not in missing(text)
    assert 1 in missing(text.replace("0.00", "44.00"))
    assert 1 in missing(text.replace("0.00", ""))
    assert 1 in missing(text.replace("12 Rebates", "13 Rebates"))
    assert 1 in missing(text.replace("12A", "13A"))


def test_itemized_amount_below_blank_description_needs_its_numbered_parent() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "17A Other costs (specify)", "value": ""},
            {"type": "form_field", "label": "17A Other costs — amount", "value": "0.00"},
        ]
    )
    assert ref
    lines = "- **[17] Other costs (specify)**:\n  - **[17A]**: [___]\n  - : 0.00"
    assert score_forms(ref, lines).score == 1
    for wrong in ("1.00", "0.00 1.00", "[___]", "0.00\n  - : 0.00"):
        assert score_forms(ref, lines.replace("0.00", wrong)).score < 1
    for wrong in ("[18]", "[17B]", "[___]"):
        assert score_forms(ref, lines.replace("[17]", wrong)).score < 1
    assert score_forms(ref, lines.replace("[17A]", "[17B]")).score < 1
    assert score_forms(ref, lines.replace("[___]", "Travel")).score < 1
