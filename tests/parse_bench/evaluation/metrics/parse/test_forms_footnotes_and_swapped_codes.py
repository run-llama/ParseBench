import time

from parse_bench.evaluation.metrics.parse.forms_v2 import forms_reference, reference_from_rules, score_forms


def test_blank_slot_zero_cents_template_is_not_invented_and_real_zero_still_fails() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "PRSA contributions in 2025", "value_type": "text", "value": None},
            {"type": "form_field", "label": "Employer contributions", "value_type": "text", "value": None},
        ]
    )
    assert ref
    # Printed blank template with .00 cents across adjacent blank columns scores clean.
    md = "PRSA contributions in 2025 [___] .00 [___] .00\nEmployer contributions [___] .00 [___] .00"
    assert score_forms(ref, md).score == 1

    # Real entered numeric values (including 0.00 or 500.00 without blank markers) must still be penalized.
    assert score_forms(ref, "PRSA contributions in 2025 500.00\nEmployer contributions [___] .00").score < 1
    assert score_forms(ref, "PRSA contributions in 2025 0.00\nEmployer contributions [___] .00").score < 1

    # Linear-time guard against catastrophic regex backtracking on long underscore runs.
    t0 = time.monotonic()
    score_forms(ref, f"PRSA contributions in 2025 {'_' * 45} .00 X\nEmployer contributions [___] .00")
    assert time.monotonic() - t0 < 0.5


def test_printed_footnote_marker_before_blank_requires_page_text_and_rejects_entered_value() -> None:
    rules = [
        {"type": "form_field", "label": "T1. MONTO DEL IMPUESTO LOCAL", "value_type": "text", "value": None},
        {"type": "form_field", "label": "V1. IMPUESTO RETENIDO", "value_type": "text", "value": None},
    ]
    ref_with_pt = forms_reference(
        {"printed_text": "T1. MONTO DEL IMPUESTO LOCAL (4)\nV1. IMPUESTO RETENIDO (2)"},
        rules,
    )
    assert ref_with_pt
    md = "**T1.** MONTO DEL IMPUESTO LOCAL ( 4 ) [___]\n**V1.** IMPUESTO RETENIDO ( 2 ) [___]"
    assert score_forms(ref_with_pt, md).score == 1

    # Entered answer replacing [___] after the footnote must still be flagged as critical invented value.
    assert score_forms(ref_with_pt, md.replace("( 4 ) [___]", "( 4 ) 12345")).score < 1
    # Unprinted footnote number not in page_text must still be penalized.
    assert score_forms(ref_with_pt, md.replace("( 4 ) [___]", "( 9 ) [___]")).score < 1
    # Without page_text verifying the footnote, ( 4 ) must not be silently excused.
    ref_no_pt = reference_from_rules(rules)
    assert ref_no_pt
    assert score_forms(ref_no_pt, md).score < 1


def test_period_readings_accept_printed_year_and_amount_sublabels_and_rowspan_stub() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": ["Section C", "Details of assistance paid: JAN (year)"],
                "value_type": "text",
                "value": "2025",
            },
            {
                "type": "form_field",
                "label": "Section C — JAN assistance paid $",
                "value_type": "text",
                "value": "904.09",
            },
            {
                "type": "form_field",
                "label": "Section C — Details of assistance paid: JUL (year)",
                "value_type": "text",
                "value": "2025",
            },
            {
                "type": "form_field",
                "label": ["Section C", "JUL assistance paid $"],
                "value_type": "text",
                "value": "538.77",
            },
        ]
    )
    assert ref
    md = (
        "Section C - Confirmation of Social Assistance Paid\n\n"
        "<table>"
        '<tr><td rowspan="2">Details of assistance paid (month and year)<br />[___]</td>'
        "<td>JAN Year 2025<br />Amount $ 904.09</td></tr>"
        "<tr><td>JUL Year 2025<br />Amount $ 538.77</td></tr>"
        "</table>"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("JAN Year 2025", "JAN Year 1999")).score < 1
    assert score_forms(ref, md.replace("904.09", "111.11")).score < 1
    assert score_forms(ref, md.replace("538.77", "999.99")).score < 1


def test_inline_swapped_code_readings_for_lines_and_tables_and_formula_guard() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "8521 Advertising", "value_type": "text", "value": "1,457.29"},
            {"type": "form_field", "label": "8590 Bad debts", "value_type": "text", "value": None},
            {
                "type": "form_field",
                "label": ["Part 5", "Line 9946 Your net income (loss)"],
                "value_type": "text",
                "value": "10,817.53",
            },
        ]
    )
    assert ref
    md_lines = (
        "**4B** Advertising 8521 1,457.29\n"
        "**4D** Bad debts 8590 [___]\n"
        "Your net income (loss): Amount 5D minus line 9945 9946 10,817.53"
    )
    assert score_forms(ref, md_lines).score == 1
    assert score_forms(ref, md_lines.replace("1,457.29", "9,999.99")).score < 1
    assert score_forms(ref, md_lines.replace("8590 [___]", "8590 500.00")).score < 1
    assert score_forms(ref, md_lines.replace("10,817.53", "99,999.00")).score < 1

    md_table = (
        "<table>"
        "<tr><td>Advertising</td><td><strong>8521</strong></td><td>1,457.29</td><td>4B</td></tr>"
        "<tr><td>Bad debts</td><td><strong>8590</strong></td><td></td><td>4D</td></tr>"
        "<tr><td>Your net income (loss)</td><td><strong>9946</strong></td><td>10,817.53</td><td>5E</td></tr>"
        "</table>"
    )
    assert score_forms(ref, md_table).score == 1
    assert score_forms(ref, md_table.replace("1,457.29", "9,999.99")).score < 1
    assert (
        score_forms(
            ref,
            md_table.replace(
                "<td><strong>8590</strong></td><td></td>", "<td><strong>8590</strong></td><td>500.00</td>"
            ),
        ).score
        < 1
    )

    # Formula cell right after a 5-digit line code must NOT be misread as an invented value.
    ref_formula = reference_from_rules(
        [{"type": "form_field", "label": "46800 Supplies expenses", "value_type": "text", "value": None}]
    )
    assert ref_formula
    md_formula = "<table><tr><td>Supplies expenses</td><td>46800</td><td>× 25% = 46900</td></tr></table>"
    events = [e for e in score_forms(ref_formula, md_formula).events if e.charged]
    assert not any(e.kind == "invented value" for e in events)


def test_ordered_grid_handles_bold_owner_heading_and_empty_gutter_column() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": "211 Déclarant 1 — Date de la cession — Cession 1",
                "value_type": "text",
                "value": "20/07/2025",
            },
            {
                "type": "form_field",
                "label": "211 Déclarant 1 — Date de la cession — Cession 2",
                "value_type": "text",
                "value": "09/09/2025",
            },
            {
                "type": "form_field",
                "label": "211 Déclarant 1 — Date de la cession — Cession 3",
                "value_type": "text",
                "value": None,
            },
        ]
    )
    assert ref
    md = (
        "**2** ## Plus-values réalisées directement\n\n"
        "**21** Déclarant 1\n\n"
        "<table>"
        "<thead><tr><th></th><th></th><th>Cession 1</th><th>Cession 2</th><th>Cession 3</th></tr></thead>"
        "<tbody><tr><td><b>211</b> Date de la cession</td><td></td>"
        "<td>20/07/2025</td><td>09/09/2025</td><td></td></tr></tbody>"
        "</table>"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("20/07/2025", "01/01/1999")).score < 1
    assert (
        score_forms(ref, md.replace("<td>09/09/2025</td><td></td>", "<td>09/09/2025</td><td>01/01/2026</td>")).score < 1
    )
