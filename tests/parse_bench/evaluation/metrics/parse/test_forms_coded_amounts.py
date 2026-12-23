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
