from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_coded_row_binds_named_columns_and_rejects_shifted_answers() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"Line {code} — {label} — {column}", "value_type": "text", "value": value}
            for code, label, amount in [("8150", "Printing", "224.90"), ("8152", "Fees", "113.20")]
            for column, value in [("Amount", amount), ("Adjustment", None)]
        ]
    )
    assert ref
    header = "<tr><th></th><th></th><th>Amount</th><th>Adjustment</th></tr>"
    first = "<tr><td>Printing</td><td>8150</td><td>224.90</td><td></td></tr>"
    second = "<tr><td>Fees</td><td>8152</td><td>113.20</td><td></td></tr>"
    table = f"<table>{header}{first}{second}</table>"
    assert score_forms(ref, table).score == 1
    for wrong in (
        table.replace("224.90", "X").replace("113.20", "224.90").replace("X", "113.20"),
        table.replace("8150", "8152"),
        table.replace("Adjustment", "Amount"),
        table.replace(first, first + first.replace("224.90", "12.34")),
        table.replace("224.90</td><td>", "</td><td>224.90"),
        table.replace("224.90</td><td>", "224.90</td><td>120.00"),
    ):
        assert score_forms(ref, wrong).score < 1


def test_printed_id_before_colon_keeps_sign_and_owns_only_one_amount() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "7D Cost", "value_type": "text", "value": "500.00"},
            {"type": "form_field", "label": "8731 Pension contributions", "value_type": "text", "value": None},
        ]
    )
    assert ref
    md = "Cost 7D: 500.00\nPension contributions 8731: [___]"
    assert score_forms(ref, md).score == 1
    for wrong in ("Cost 7D: -500.00", "Cost 7D: 42.00 500.00", "Cost 7D: [___]", "Cost 7D: 500.00\nCost 7D: 41.00"):
        assert score_forms(ref, md.replace("Cost 7D: 500.00", wrong)).score < 1


def test_paired_coded_lines_require_their_own_title_and_printed_number() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "83411 Consulting — Gross", "value_type": "text", "value": None},
            {"type": "form_field", "label": "83412 (4) Consulting — Net", "value_type": "text", "value": "122.20"},
        ]
    )
    assert ref
    md = "Consulting\nGross 83411 [___]\n4 Net 83412 + 122.20"
    assert score_forms(ref, md).score == 1
    for wrong in (
        md.replace("4 Net", "5 Net"),
        md.replace("Consulting", "Sales"),
        md.replace("[___]", "900.00"),
        md.replace("83411", "83412"),
    ):
        assert score_forms(ref, wrong).score < 1


def test_repeated_total_can_omit_its_line_number_but_cannot_change_its_amount() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "45230 (51) Net earnings", "value_type": "text", "value": "203.55"}]
    )
    assert ref
    full = "Line 12 minus line 45 **Net earnings** 45230 = 203.55 51"
    repeat = "Net earnings 45230 = 203.55"
    assert score_forms(ref, full + "\n" + repeat).score == 1
    assert score_forms(ref, full + "\n" + repeat.replace("203.55", "321.22")).score < 1
    assert score_forms(ref, full + "\n" + repeat + " 52").score < 1


def test_side_note_cannot_supply_or_hide_a_box_amount() -> None:
    caption = "Interest received during the year"
    next_question = "Q4 Is your address correct?"
    note = "Carry the figure into box 17 for taxable income"
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"{caption} 3.2B Amount due", "value_type": "text", "value": ""},
            {"type": "form_field", "label": next_question, "value_type": "text", "value": "No"},
        ]
    )
    assert ref
    ref.page_text = (
        "Interest received  Amount due\n3.2B  Carry the figure into box 17\nduring the year  £  for taxable income"
    )
    table = f"<table><tr><th></th><th>Amount due</th></tr><tr><td>{caption}</td><td>3.2B £</td></tr></table>\n{note}"
    for block in (table, f"{caption}\n3.2B Amount due [___] {note}"):
        md = f"{block}\n{next_question}: No"
        assert score_forms(ref, md).score == 1
        for wrong in (
            md.replace("£", "£ 45").replace("[___]", "45"),
            md.replace("3.2B", "3.2B 90"),
            "3.2B: £ 123\n" + md,
            md + "\n3.2B £ 568",
            md.replace("3.2B", "3.2B [x]"),
            md.replace(note, f"{note} 500"),
            md.replace(note, f"10 {note}"),
            md.replace(next_question, f"£ 800\n{next_question}"),
            md.replace(next_question, f"3.2B £909\n{next_question}"),
        ):
            assert any(e.charged and e.item == 0 for e in score_forms(ref, wrong).events)


def test_shared_title_needs_the_printed_pair_of_codes_around_each_amount() -> None:
    title = "Yearly allowances"
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": [code, title], "value_type": "text", "value": amount}
            for code, amount in [("401", "1,23"), ("402", None), ("403", "0,00"), ("404", None)]
        ]
    )
    assert ref
    ref.page_text = f"{title}\nOffice 401 402\nTravel 403 404"
    first = "<tr><td>Office</td><td>401</td><td>1,23</td><td>402</td></tr>"
    second = "<tr><td>Travel</td><td>403</td><td>0 , 00</td><td>404</td></tr>"
    output = f"{title}\n<table>{first}{second}</table>"

    def charged(markdown: str) -> set[str]:
        return {ref.items[e.item].ctx for e in score_forms(ref, markdown).events if e.charged}

    assert not charged(output) & {"401", "403"}
    assert "403" not in charged(output.replace("0 , 00", "0,00 . . ,"))
    assert "403" not in charged(f"{title}\nTravel\n403\n0,00\n404")
    for wrong in (
        output.replace("0 , 00", "1,23"),
        output.replace("0 , 00", "1,23 . . ,"),
        output.replace("0 , 00", "0,00 . 1. ,"),
        output.replace("0 , 00", ""),
        output.replace("0 , 00", "</td><td>0,00"),
        output.replace("403", "405"),
        output.replace("404", "402"),
        output.replace(second, second + second.replace("0 , 00", "7,00")),
    ):
        assert "403" in charged(wrong)


def test_moved_margin_must_still_match_its_caption_code_and_answer() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "4521 Storage", "value_type": "text", "value": "35.80"},
            {"type": "form_field", "label": "4532 Rent", "value_type": "text", "value": None},
            {
                "type": "form_field",
                "label": ["Part 8", "Line 4890 Total costs"],
                "value_type": "text",
                "value": "420.00",
            },
        ]
    )
    assert ref
    ref.page_text = "4521 8A\nStorage\n4532 8B\nRent\nTotal costs: Amount 8C plus line 4880 4890"
    lines = "**8A** Storage 4521 35.80\n**8B** Rent 4532 [___]\nTotal costs: Amount 8C plus line 4880 4890 420.00"
    assert score_forms(ref, lines).score == 1
    assert score_forms(ref, lines.replace("**8A** Storage 4521", "- **Storage 4521 8A:**")).score == 1
    for bad in (
        lines.replace("8A", "8B"),
        lines.replace("4880", "4881"),
        lines.replace("4532 [___]", "4532 12.30"),
        lines + "\n**8A** Storage 4521 wrong",
    ):
        assert score_forms(ref, bad).score < 1
    grid = "| Storage | 4521 | 35.80 | 8A |\n| Rent | 4532 | | 8B |\n| Total costs | 4890 | 420.00 | |"
    assert score_forms(ref, grid).score == 1
    for bad in (
        grid.replace("35.80", ""),
        grid.replace("4521", "4532"),
        grid.replace("Storage", "Other Storage"),
        grid.replace("35.80 | 8A", "35.80 | 5.00"),
        grid + "\n| Storage | 4521 | 87.20 | 8A |",
    ):
        assert score_forms(ref, bad).score < 1
