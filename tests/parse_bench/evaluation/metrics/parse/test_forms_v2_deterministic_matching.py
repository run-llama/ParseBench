"""Deterministic rule-matching tests covering rating scales, 2D tables, and non-table slots."""

from typing import Any

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def field(label: str | list[str], value: str | bool, kind: str = "text") -> dict[str, Any]:
    return {"type": "form_field", "label": label, "value": value, "value_type": kind}


def test_rating_scale_with_shared_section_prefix_binds_each_row_and_rejects_flip() -> None:
    opts = ("Excellent", "Good", "Fair", "Poor")
    rows = [
        ("C8 C) 1. Understand spoken instructions", "Good"),
        ("C8 C) 2. Remember short sequences", "Fair"),
    ]
    rules = [field(f"{prompt} — {opt}", opt == picked, "checkbox") for prompt, picked in rows for opt in opts]
    ref = reference_from_rules(rules)
    assert ref is not None
    output = (
        "<table>"
        "<tr><th>Activity</th><th>Excellent</th><th>Good</th><th>Fair</th><th>Poor</th></tr>"
        "<tr><td>1. Understand spoken instructions</td><td>[ ]</td><td>[x]</td><td>[ ]</td><td>[ ]</td></tr>"
        "<tr><td>2. Remember short sequences</td><td>[ ]</td><td>[ ]</td><td>[x]</td><td>[ ]</td></tr>"
        "</table>"
    )
    assert score_forms(ref, output).score == 1
    flipped = output.replace(
        "<td>[ ]</td><td>[x]</td><td>[ ]</td><td>[ ]</td>", "<td>[x]</td><td>[ ]</td><td>[ ]</td><td>[ ]</td>", 1
    )
    assert sum(e.charged and e.kind == "box state flipped" for e in score_forms(ref, flipped).events) == 2


def test_shortened_singleton_option_merges_into_sibling_inline_scale() -> None:
    rules = [
        field("14 Developmental milestones (if less than 5 years of age) — Normal", False, "checkbox"),
        field("14 Developmental milestones (if less than 5 years of age) — Abnormal", False, "checkbox"),
        field("14 Developmental milestones — Not applicable", True, "checkbox"),
        field("16 Breast examination where indicated — Normal", True, "checkbox"),
        field("16 Breast examination where indicated — Abnormal", False, "checkbox"),
        field("16 Breast examination — Not applicable", False, "checkbox"),
    ]
    ref = reference_from_rules(rules)
    assert ref is not None
    output = (
        "**14** Developmental milestones (if less than 5 years of age)"
        " Normal [ ] Abnormal [ ] ▶ Not applicable [x] [___]\n"
        "**16** Breast examination where indicated Normal [x] Abnormal [ ] ▶ Not applicable [ ] [___]"
    )
    assert score_forms(ref, output).score == 1
    flipped = output.replace("Not applicable [x]", "Not applicable [ ]")
    assert any(e.charged and e.kind == "box state flipped" for e in score_forms(ref, flipped).events)


def test_numbered_inline_yes_no_with_intervening_instruction_rejects_flip() -> None:
    rules = [
        field("Did you claim foreign tax credits? 1 Yes", False, "checkbox"),
        field("Did you claim foreign tax credits? 2 No", True, "checkbox"),
    ]
    ref = reference_from_rules(rules)
    assert ref is not None
    output = "Did you claim foreign tax credits? (If yes, attach Schedule B) 1 [ ] Yes 2 [x] No"
    assert score_forms(ref, output).score == 1
    flipped = output.replace("1 [ ] Yes 2 [x] No", "1 [x] Yes 2 [ ] No")
    assert sum(e.charged and e.kind == "box state flipped" for e in score_forms(ref, flipped).events) == 2


def test_table_2d_resolves_footnote_formula_headers_and_rejects_wrong_value() -> None:
    rules = [
        field("Area A row 1 — col. 21 CCA for the year", "4,250.00"),
        field("Area A row 2 — col. 21 CCA for the year", ""),
    ]
    ref = reference_from_rules(rules)
    assert ref is not None
    output = (
        "## Area A - Calculation of capital cost allowance\n"
        "<table>"
        "<tr><th>Class</th><th>21 CCA for the year<sup>3</sup> = col 19 x col 20</th></tr>"
        "<tr><td>8</td><td>4,250.00</td></tr>"
        "<tr><td>10</td><td></td></tr>"
        "</table>"
    )
    assert score_forms(ref, output).score == 1
    wrong = output.replace("4,250.00", "9,999.00")
    assert any(e.charged and e.kind == "wrong value" for e in score_forms(ref, wrong).events)


def test_schedule_d_column_letter_table_resolves_and_rejects_wrong_value() -> None:
    rules = [
        field("1a (d) Proceeds (sales price)", "18,400"),
        field("1a (e) Cost or other basis", "12,100"),
    ]
    ref = reference_from_rules(rules)
    assert ref is not None
    output = (
        "<table>"
        "<tr><th>Line</th><th>(d) Proceeds (sales price)</th><th>(e) Cost (or other basis)</th></tr>"
        "<tr><td>1a Totals for all short-term transactions</td><td>18,400</td><td>12,100</td></tr>"
        "</table>"
    )
    assert score_forms(ref, output).score == 1
    wrong = output.replace("18,400", "18,499")
    assert any(e.charged and e.kind == "wrong value" for e in score_forms(ref, wrong).events)


def test_repeated_row_label_maps_left_to_right_on_data_rows_only() -> None:
    rules = [
        field("220 Prix total d'acquisition", "150,000"),
        field("220 Prix total d'acquisition", "200,000"),
    ]
    ref = reference_from_rules(rules)
    assert ref is not None
    output = (
        "<table>"
        "<tr><th>Rubrique</th><th>Cession 1</th><th>Cession 2</th></tr>"
        "<tr><td>220 Prix total d'acquisition</td><td>150,000</td><td>200,000</td></tr>"
        "</table>"
    )
    assert score_forms(ref, output).score == 1
    swapped = output.replace("<td>150,000</td><td>200,000</td>", "<td>200,000</td><td>150,000</td>")
    assert sum(e.charged and e.kind == "wrong value" for e in score_forms(ref, swapped).events) == 2


def test_summary_table_with_code_column_or_colspan_code_maps_value_cell() -> None:
    rules = [
        field("16 JUMLAH KREDIT PAJAK DALAM NEGERI", "70.337.500"),
        field("Total taxable income (Total A)", "84,500"),
    ]
    ref = reference_from_rules(rules)
    assert ref is not None
    output = (
        "<table>"
        '<tr><td colspan="5">JUMLAH KREDIT PAJAK DALAM NEGERI <b>16</b></td><td>70.337.500</td></tr>'
        "</table>\n"
        "<table>"
        "<tr><th>Description</th><th>Ref</th><th>Amount</th></tr>"
        "<tr><td>Total taxable income</td><td>A</td><td>84,500</td></tr>"
        "</table>"
    )
    assert score_forms(ref, output).score == 1
    wrong = output.replace("70.337.500", "70.337.999")
    assert any(e.charged and e.kind == "wrong value" for e in score_forms(ref, wrong).events)


def test_flattened_dual_column_nontable_line_splits_columns_and_rejects_swap() -> None:
    rules = [
        field("220 Erwerbseinkommen — Staatssteuer", "85,000"),
        field("220 Erwerbseinkommen — Bundessteuer", "82,500"),
        field("240 Nebenerwerb — Staatssteuer", ""),
        field("240 Nebenerwerb — Bundessteuer", ""),
    ]
    ref = reference_from_rules(rules)
    assert ref is not None
    output = "Staatssteuer Bundessteuer\n220 Erwerbseinkommen: 85,000 | 82,500\n240 Nebenerwerb: [___] [___]"
    assert score_forms(ref, output).score == 1
    swapped = output.replace("85,000 | 82,500", "82,500 | 85,000")
    assert sum(e.charged and e.kind == "wrong value" for e in score_forms(ref, swapped).events) == 2


def test_trailing_parenthesized_line_code_reads_amount_and_rejects_wrong_value() -> None:
    ref = reference_from_rules([field("(119) Net federal tax payable", "5,452.47")])
    assert ref is not None
    output = "Net federal tax payable (complete Schedule 1) = 5,452.47 **119**"
    assert score_forms(ref, output).score == 1
    wrong = output.replace("5,452.47", "5,452.99")
    assert any(e.charged and e.kind == "wrong value" for e in score_forms(ref, wrong).events)


def test_inline_range_connector_splits_start_and_end_values() -> None:
    ref = reference_from_rules([field("Période de location du", "01/01/2025"), field("Période de location au", "")])
    assert ref is not None
    output = "Période de location du 01/01/2025 au [___]"
    assert score_forms(ref, output).score == 1
    invented = output.replace("[___]", "31/12/2025")
    assert any(e.charged and e.kind == "invented value" for e in score_forms(ref, invented).events)


def test_standalone_printed_box_id_reads_blank_or_number_not_caption_prose() -> None:
    ref = reference_from_rules(
        [field("270. Foreign dividend income", ""), field("46. Date of Filing (mm/dd/yyyy)", "")]
    )
    assert ref is not None
    output = "**270.** [___]\n46. Date of Filing (mm/dd/yyyy): [___]"
    assert score_forms(ref, output).score == 1
    invented = output.replace("**270.** [___]", "**270.** 999")
    assert any(e.charged and e.kind == "invented value" for e in score_forms(ref, invented).events)


def test_explicit_blank_marker_after_instruction_prose_is_empty() -> None:
    ref = reference_from_rules([field("2 Excess advance premium tax credit repayment", "")])
    assert ref is not None
    output = "2 Excess advance premium tax credit repayment. Attach Form 8962 [___]"
    assert score_forms(ref, output).score == 1
    invented = output.replace("[___]", "450.00")
    assert any(e.charged and e.kind == "invented value" for e in score_forms(ref, invented).events)


def test_synthetic_prefix_fallback_locates_caption_without_truncating_parenthetical() -> None:
    ref = reference_from_rules(
        [
            field("Part 2. Taxpayer Identification Number", "123-45-6789"),
            field("19. Travel Document Number (if any)", ""),
        ]
    )
    assert ref is not None
    output = "Part 2\nTaxpayer Identification Number: 123-45-6789\n19. Travel Document Number (if any): [___]"
    assert score_forms(ref, output).score == 1
    wrong = output.replace("123-45-6789", "999-99-9999")
    assert any(e.charged and e.kind == "wrong value" for e in score_forms(ref, wrong).events)


def test_inline_scan_does_not_skip_leading_checkbox_to_flip_option_direction() -> None:
    rules = [
        field("Quebec Pension Plan? — Yes", False, "checkbox"),
        field("Quebec Pension Plan? — No", True, "checkbox"),
    ]
    ref = reference_from_rules(rules)
    assert ref is not None
    # Extra stray trailing box must not trick the scanner into pairing Yes with the middle [x].
    output = "Quebec Pension Plan? [ ] Yes [x] No [ ]"
    assert not any(e.charged and e.kind == "box state flipped" for e in score_forms(ref, output).events)


def test_numbered_prefix_fallback_does_not_borrow_another_items_caption() -> None:
    rules = [
        field("Part 6. 7. Current Spouse's Country of Birth", "Nigeria"),
        field("Part 6. 8. Country", ""),
    ]
    ref = reference_from_rules(rules)
    assert ref is not None
    output = "7. Current Spouse's Country of Birth: Nigeria"
    assert not any(e.charged and e.kind == "invented value" for e in score_forms(ref, output).events)
