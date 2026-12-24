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


def test_spanning_numbered_captions_require_one_decimal_per_row() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "11 Regular pay", "value": "26.00"},
            {"type": "form_field", "label": "12 Extra hours", "value": "0.00"},
        ]
    )
    assert ref
    md = (
        '<table><tr><td rowspan="2">11 Regular pay 12 Extra hours</td><td>26.00</td></tr><tr><td>0.00</td></tr></table>'
    )
    assert score_forms(ref, md).score == 1
    for index, value in enumerate(("26.00", "0.00")):
        wrong = score_forms(ref, md.replace(value, "89.00"))
        assert {e.item for e in wrong.events if e.charged} == {index}
        omitted = score_forms(ref, md.replace(value, ""))
        assert {e.item for e in omitted.events if e.charged} == {index}
    assert score_forms(ref, md.replace("12 Extra", "13 Extra")).score < 1
    assert score_forms(ref, md.replace('rowspan="2"', "")).score < 1


def test_lettered_amounts_in_one_grid_column_keep_their_own_order() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "14A Extra credit (specify)", "value": ""},
            {"type": "form_field", "label": "14A Extra credit — amount", "value": "0.00"},
            {"type": "form_field", "label": "14B Extra credit — amount", "value": "34.00"},
        ]
    )
    assert ref
    packed = "<tr><td>14. Extra credit (specify)<br>14A. —<br>14B. Travel</td><td>0.00<br>34.00</td></tr>"
    span = (
        '<tr><td rowspan="2">14 Extra credit (specify) 14A</td><td></td></tr>'
        "<tr><td>0.00</td></tr><tr><td>14B Travel</td><td>34.00</td></tr>"
    )

    def charged(text: str) -> set[int]:
        return {e.item for e in score_forms(ref, "<table>" + text + "</table>").events if e.charged}

    for body in (packed, span):
        assert not charged(body) & {1, 2}
        assert 1 in charged(body.replace("0.00", "13.00"))
        assert 2 in charged(body.replace("34.00", "0.00"))
        assert 2 in charged(body.replace("14B", "14C"))
        assert 2 in charged(body.replace("34.00", ""))
    for broken in ("", "34.00", "12.00<br>0.00<br>34.00"):
        assert charged(packed.replace("0.00<br>34.00", broken)) >= {1, 2}


def test_missing_bracketed_amount_does_not_take_a_neighboring_total() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "14A Extra credit (specify)", "value": ""},
            {"type": "form_field", "label": "14A Extra credit — amount", "value": "0.00"},
            {"type": "form_field", "label": "14B Extra credit — amount", "value": "34.00"},
        ]
    )
    assert ref
    text = "- **[14] Extra credit (specify)**:\n  - **[14A]**:\n  - **[14B] Travel**: 34.00"
    errors = [e for e in score_forms(ref, text).events if e.charged]
    assert {e.item for e in errors} == {0, 1}
    assert [e.cls for e in errors if e.item == 1] == ["major"]
    assert 2 in {e.item for e in score_forms(ref, text.replace("34.00", "39.00")).events if e.charged}

    duplicate = text + "\n  - **[14B] Extra**: 28.00"
    assert 2 in {e.item for e in score_forms(ref, duplicate).events if e.charged}


def test_detached_number_keeps_the_amount_before_the_next_panel() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "15 Travel expenses", "value": "9.00"},
            {"type": "form_field", "label": "16 Other costs", "value": "32.00"},
            {"type": "form_field", "label": "55 Another line", "value": "9.00"},
        ]
    )
    assert ref
    lines = (
        '<table><tr><td>14</td><td rowspan="3">W Travel expenses Other costs</td><td>21.00</td><td></td><td></td></tr>'
        "<tr><td>15</td><td>9.00</td><td>55 Another line</td><td>9.00</td></tr>"
        "<tr><td>16</td><td>32.00</td><td></td><td></td></tr></table>"
    )

    def missing(text: str) -> bool:
        return any(e.item == 0 and e.charged for e in score_forms(ref, text).events)

    assert not missing(lines)
    assert missing(lines.replace("9.00", "12.00", 1))
    assert missing(lines.replace("9.00", "", 1))
    assert missing(lines.replace("Travel expenses", "Hotel expenses"))


def test_alternating_lettered_rows_keep_their_own_decimals() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "14A Extra credit (specify)", "value": ""},
            {"type": "form_field", "label": "14A Extra credit — amount", "value": "0.00"},
            {"type": "form_field", "label": "14B Extra credit — amount", "value": "32.00"},
            {"type": "form_field", "label": "7A Domestic costs", "value": "25.00"},
            {"type": "form_field", "label": "7B Foreign costs", "value": "0.00"},
        ]
    )
    assert ref
    ref.page_text = "7 Costs"
    lines = (
        "14 Extra credit (specify)\n125.00\n7 Costs\n14A\n0.00\n7A Domestic costs\n25.00"
        "\n14B\n32.00\n7B Foreign costs\n0.00"
    )

    def missing(text: str) -> set[int]:
        return {e.item for e in score_forms(ref, text).events if e.charged}

    assert not missing(lines) & {1, 2}
    assert 1 in missing(lines.replace("0.00", "12.00", 1))
    assert 2 in missing(lines.replace("32.00", "0.00"))
    assert 2 in missing(lines.replace("14B", "15B"))
    for amount in ("", "0.00 2.00"):
        assert missing(lines.replace("0.00", amount, 1)) & {1, 2} == {1}
        assert missing(lines.replace("32.00", amount)) & {1, 2} == {2}


def test_lettered_description_stays_with_its_decimal_across_line_or_cell_breaks() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "12A Rebates (specify)", "value": ""},
            {"type": "form_field", "label": "12A Rebates — amount", "value": "0.00"},
            {"type": "form_field", "label": "12B Rebates (specify)", "value": "Travel costs (excess)"},
            {"type": "form_field", "label": "12B Rebates — amount", "value": "56.00"},
        ]
    )
    assert ref

    def missing(output: str) -> set[int]:
        return {e.item for e in score_forms(ref, output).events if e.charged}

    for md in (
        "12 Rebates (specify)\n12A [___] 0.00\n12B Travel costs (excess)\n56.00",
        "| 12 Rebates (specify) | |\n| 12A [___] | 0.00 |\n| 12B Travel costs (excess) | 56.00 |",
    ):
        assert not missing(md)
        assert missing(md.replace("Travel", "Medical")) == {2}
        assert missing(md.replace("56.00", "55.00")) == {3}
        for wrong in (
            md.replace("12B", "12A"),
            md.replace("12 Rebates", "13 Rebates"),
            md.replace("56.00", ""),
            md + "\n12B Travel costs (excess) 1.00",
        ):
            assert missing(wrong)

    bullets = "- **[12] Rebates (specify)**:\n  - **[12A]**: [___]\n  - : \n- **[12B] Travel costs (excess)**: 56.00"
    assert missing(bullets) == {1}
    assert missing(bullets.replace("56.00", "0.00")) == {1, 3}
    ref.page_text = "12 Rebates (specify)\n12A\n12B\nADDITIONAL COSTS"
    missing_decimal = "12 Rebates (specify)\n12A [___] 0.00\n12B Travel costs (excess)\n## ADDITIONAL COSTS"
    assert missing(missing_decimal) == {3}
    assert missing(missing_decimal.replace("Travel", "Medical")) == {2, 3}
    assert missing(missing_decimal.replace("##", "Extra answer\n##")) == {2, 3}


def test_split_lettered_pair_cannot_take_a_caption_from_an_unrelated_group() -> None:
    from parse_bench.evaluation.metrics.parse.forms_v2 import forms_reference

    ref = forms_reference(
        {"printed_text": "8 Street  8A Postal code"},
        [
            {"type": "form_field", "label": "12A Rebates (specify)", "value": ""},
            {"type": "form_field", "label": "12A Rebates — amount", "value": "0.00"},
            {"type": "form_field", "label": "12B Rebates (specify)", "value": "Travel"},
            {"type": "form_field", "label": "12B Rebates — amount", "value": "56.00"},
        ],
    )
    assert ref

    def missing(output: str) -> set[int]:
        return {e.item for e in score_forms(ref, output).events if e.charged}

    text = "12 Rebates (specify)\n12A\n0.00\n8 Street\n8A Postal code\n12B\nTravel\n56.00"
    assert not missing(text) & {2, 3}
    orphan = "12 Rebates (specify)\n0.00\n12B\n56.00"
    assert 3 not in missing(orphan)
    assert 3 in missing(orphan.replace("56.00", "12.00"))
    assert 3 in missing(orphan + "\n57.00")
    assert missing(text + "\n57.00") & {2, 3}
    assert missing(text.replace("8 Street", "13 Costs")) & {2, 3}
    grid = "| Group | 12A | Rebates (specify) | 0.00 |\n| Group | 12B | Rebates — Travel | 56.00 |"
    assert not missing(grid) & {2, 3}
    assert 2 in missing(grid.replace("12A", "13A"))
    assert 2 in missing(grid.replace("Travel", "Unknown"))


def test_detached_lettered_pair_cannot_borrow_a_second_panels_caption_or_zero() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "8A Postal code", "value": ""},
            {"type": "form_field", "label": "12A Rebates (specify)", "value": ""},
            {"type": "form_field", "label": "12A Rebates — amount", "value": "0.00"},
            {"type": "form_field", "label": "12B Rebates (specify)", "value": "Travel"},
            {"type": "form_field", "label": "12B Rebates — amount", "value": "56.00"},
        ]
    )
    assert ref
    ref.page_text = "12 Rebates (specify)\n12A\n8 Street  8A Postal code\n12B"
    text = "| 8 Street | 8A Postal code | 12A | | |\n| 8 Street | 8A Postal code | 12B Travel | 56.00 | |"

    def missing(output: str) -> set[int]:
        return {e.item for e in score_forms(ref, output).events if e.charged}

    assert not missing(text) & {3, 4}
    assert 2 in missing(text)
    assert 3 in missing(text.replace("Travel", "Unknown"))
    assert 4 in missing(text.replace("56.00", "0.00"))
    for wrong in (
        text.replace("12A", "13A"),
        text.replace("12B", "12A"),
        text.replace("56.00 | |", "56.00 | 34.00 |"),
        text + "\n| 8 Street | 8A Postal code | 12B Travel | 50.00 | |",
    ):
        assert 4 in missing(wrong)

    assert missing(text.replace("Travel", "")) & {2, 3, 4} == {2, 3}
    assert missing(text.replace("56.00 | |", "56.00 | 34.00 | |")) & {2, 3, 4} == {2, 4}
    assert 4 in missing(text.replace("Travel", "").replace("56.00", "22.00"))
    # Where the printed heading survives, only the last row has
    # a postcode caption. Its primary reading must also stop at 12B.
    single = (
        "| | | 12 Rebates (specify) | 0.00 |\n| | | 12A | 0.00 |\n| 8 Street | 8A Postal code | 12B Travel | 56.00 |"
    )
    assert not missing(single) & {0, 3, 4}
    for broken in (
        single.replace("12B", "12A"),
        single.replace("12B", ""),
        single.replace("12A", "13A"),
        single.replace("12B", "13B"),
    ):
        assert 0 not in missing(broken)
    for broken in (text.replace("12B", "13B"), text.replace("12A", "12B").replace("12B Travel", "12A Travel")):
        assert {2, 3, 4} <= missing(broken)
    assert missing(single.replace("Travel", "Unknown")) - missing(single) == {3}
    assert 0 in missing(single.replace("Postal code", "Postal code 1234"))
    for grid in (single, text):
        for suffix in (" 9172", " [x]", " X"):
            changed = grid.replace("Postal code | 12B", "Postal code" + suffix + " | 12B")
            assert missing(changed) == missing(grid) | {0}
            assert any(e.item == 0 and e.kind == "invented value" for e in score_forms(ref, changed).events)
        changed = grid.replace("Postal code | 12B", "Postal code NEXT TOWN | 12B")
        assert missing(changed) == missing(grid) | {0}
        assert score_forms(ref, changed).score < score_forms(ref, grid).score
        assert missing(grid.replace("Postal code | 12B", "Postal code [ ] | 12B")) == missing(grid)
    span = (
        '<table><tr><td></td><td></td><td rowspan="2">12 Rebates (specify) 12A</td><td></td></tr>'
        "<tr><td></td><td></td><td>0.00</td></tr>"
        "<tr><td>8 Street</td><td>8A Postal code</td><td>12B Travel</td><td>56.00</td></tr></table>"
    )
    assert not missing(span) & {0, 4}
    omitted = span.replace("56.00", "")
    assert missing(omitted) - missing(span) == {4}
    for suffix in (" 9172", " [x]"):
        assert missing(omitted.replace("Postal code", "Postal code" + suffix)) - missing(span) == {0, 4}
    assert 0 in missing(single + "\n8A Postal code: 1234")
    assert score_forms(ref, single.replace("Travel", "")).score < score_forms(ref, single).score


def test_repeated_side_caption_owns_its_code_but_not_another_numbered_label() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "8 Street", "value": ""},
            {"type": "form_field", "label": "8A Zone", "value": "V4E 2D"},
            {"type": "form_field", "label": "12A Rebates (specify)", "value": ""},
            {"type": "form_field", "label": "12A Rebates — amount", "value": "0.00"},
            {"type": "form_field", "label": "12B Rebates (specify)", "value": "Travel"},
            {"type": "form_field", "label": "12B Rebates — amount", "value": "56.00"},
        ]
    )
    assert ref
    ref.page_text = "12 Rebates (specify)\n12A\n8 Street  8A Zone\n12B"

    def charged(a: str, b: str, extra: str = "") -> set[int]:
        text = f"| 8 Street | 8A Zone {a} | 12A | | |\n| 8 Street | 8A Zone {b} | 12B Travel | 56.00 | |"
        return {e.item for e in score_forms(ref, text + extra).events if e.charged}

    for a, b in (("V4E 2D", ""), ("", "V4E 2D"), ("V4E 2D", "V4E 2D")):
        assert charged(a, b) & {1, 3, 4, 5} == {3}
    assert 1 in charged("V4E 2D", "RED")
    assert 1 in charged("RED", "V4E 2D")
    assert 1 in charged("", "")
    assert 1 in charged("V4E 2D", "V4E 2D", "\n8A Zone: RED")
    ref.items[1].value = "8 Street"
    assert 1 in charged("", "8 Street")


def test_lone_subrow_decimal_is_not_an_invented_description() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "12A Rebates — amount", "value": "9.00"},
            {"type": "form_field", "label": "12B Rebates (specify)", "value": ""},
            {"type": "form_field", "label": "12B Rebates — amount", "value": "5.00"},
        ]
    )
    assert ref
    text = "| 12 Rebates (specify) | 9.00 |\n| 12B | 5.00 |"
    events = {e.item: e.kind for e in score_forms(ref, text).events if e.charged}
    assert events.get(1) == "empty field omitted"
    assert 2 not in events
    omitted = {e.item: e.kind for e in score_forms(ref, text.replace("5.00", "")).events if e.charged}
    assert omitted.get(1) == "empty field omitted" and 2 in omitted
    assert 2 in {e.item for e in score_forms(ref, text.replace("5.00", "4.00")).events if e.charged}


def test_interleaved_captions_keep_both_columns_in_order() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": name, "value": v}
            for name, v in [
                ("2 Office", "Central"),
                ("3 Address", "South Road"),
                ("3A Zone", "309"),
                ("10 Rental", "0.00"),
                ("11 Travel", "32.00"),
                ("20 Annual gross", "215.00"),
                ("21 Annual net", "150.00"),
                ("22 Bonus", "92.00"),
                ("23 Commission", "54.00"),
            ]
        ]
    )
    assert ref
    ref.page_text = (
        "2 Office 10 Rental\n3 Address 3A Zone 11 Travel\n20 Annual gross\n22 Bonus\n21 Annual net\n23 Commission"
    )
    text = (
        "2 Office\n10 Rental\nCentral\n0.00\n3 Address\n3A Zone\n11 Travel\nSouth Road\n309\n32.00\n"
        "20 Annual\n22 Bonus\ngross\n215.00\n92.00\n21 Annual\n23 Commission\nnet\n150.00\n54.00"
    )
    assert score_forms(ref, text).score == 1
    for answer, field, survivors in (
        ("Central", 0, {1, 2, 4}),
        ("309", 2, {0, 3}),
        ("215.00", 5, {6, 8}),
        ("54.00", 8, {5, 7}),
    ):
        changed = score_forms(ref, text.replace(answer, ""))
        lost = {e.item for e in changed.events if e.charged}
        assert field in lost and not lost & survivors
    for old, new, missing, keep in (
        ("10 Rental", "90 Other", 3, {1, 2, 4}),
        ("11 Travel", "21 Other", 4, {0, 3}),
        ("309\n32.00", "32.00\n309", 4, {0, 3}),
        ("23 Commission", "31 Other", 8, {5, 7}),
    ):
        changed = score_forms(ref, text.replace(old, new))
        lost = {e.item for e in changed.events if e.charged}
        assert missing in lost and not lost & keep
    for wrong in (
        text.replace("0.00\n3", "7.00\n3"),
        text.replace("309\n32.00", "32.00\n309"),
        text.replace("215.00\n92.00", "92.00\n215.00"),
        text.replace("150.00\n", ""),
        text.replace("11 Travel", "11 Transport"),
    ):
        assert score_forms(ref, wrong).score < 1
    conflicting = score_forms(ref, text + "\n23 Commission\n77.00")
    assert {e.item for e in conflicting.events if e.charged} == {8}
