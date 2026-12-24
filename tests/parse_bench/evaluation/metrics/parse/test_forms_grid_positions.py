"""Printed row and column coordinates in forms with merged headers."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_id_and_value_are_separate_slots_under_the_same_header_band() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "12. Interest — Gross", "value_type": "text", "value": "500"},
            {"type": "form_field", "label": "14. Interest — Tax", "value_type": "text", "value": None},
        ]
    )
    assert ref
    output = (
        '<table><tr><th>Kind</th><th colspan="2">Gross</th><th colspan="2">Tax</th></tr>'
        "<tr><td>Interest</td><td>12</td><td>500</td><td>14</td><td></td></tr></table>"
    )
    assert score_forms(ref, output).score == 1
    assert score_forms(ref, output.replace(">500<", ">600<")).score < 1
    assert score_forms(ref, output.replace(">14<", ">12<")).score < 1
    assert score_forms(ref, output.replace(">Gross<", ">Net<")).score < 1
    assert score_forms(ref, output + output.replace(">500<", ">125<")).score < 1


def test_numbered_headers_cannot_take_a_value_from_another_item() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "76. Assets — Item 1", "value_type": "text", "value": None},
            {"type": "form_field", "label": "76. Assets — Item 2", "value_type": "text", "value": "Trust"},
        ]
    )
    assert ref
    output = "| Item | 76. Assets |\n| 2 | Trust |\n| 1 | |"
    assert score_forms(ref, output).score == 1
    assert score_forms(ref, output.replace("| 2 |", "| 1 |")).score < 1
    assert score_forms(ref, output.replace("| 1 | |", "| 1 | Trust |")).score < 1


def test_numbered_table_columns_keep_first_body_row_and_footer_distinct() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": label, "value_type": "text", "value": value}
            for label, value in [
                ("B. Amounts row 1 — (2) Party details Name", None),
                ("B. Amounts row 1 — (2) Party details ID", "42"),
                ("B. Amounts row 1 — (3) Paid", "90"),
                ("Total table B — (3) Paid", "90"),
            ]
        ]
    )
    assert ref
    output = (
        "<table><tr><th>No</th><th>Party details</th><th>Paid</th></tr>"
        "<tr><th>(1)</th><th>(2)</th><th>(3)</th></tr>"
        "<tr><td>1</td><td>ID: 42<br>Name: [___]</td><td>90</td></tr>"
        '<tr><td colspan="2">Total table B B</td><td>90</td></tr></table>'
    )
    assert score_forms(ref, output).score == 1
    wrong = score_forms(ref, output.replace(">90<", ">80<", 1))
    assert [(e.item, e.kind) for e in wrong.events if e.charged] == [(2, "wrong value")]
    assert score_forms(ref, output.replace("ID: 42", "ID: 43")).score < 1
    assert score_forms(ref, output.replace("[___]", "42")).score < 1
    assert score_forms(ref, output.replace("(3)", "(2)")).score < 1
    assert score_forms(ref, output + output.replace(">90<", ">85<")).score < 1


def test_checked_amount_cell_cannot_supply_an_adjacent_option() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "Approved", "value_type": "checkbox", "value": True},
            {"type": "form_field", "id": "tax", "label": "Total due — Tax", "value": ""},
        ],
        locations={"tax": {"row": "Total due", "anchor": "Status", "header": "Tax", "column": 4, "width": 4}},
    )
    assert ref
    output = (
        '<table><tr><th></th><th colspan="2">Status</th><th>Tax</th></tr>'
        '<tr><td colspan="2">Total due</td><td>[x] Approved</td><td>[___]</td></tr></table>'
    )
    assert score_forms(ref, output).score == 1
    assert score_forms(ref, output.replace("[___]", "[ ]")).score == 1
    wrong = score_forms(ref, output.replace("[___]", "[x]"))
    assert [(e.item, e.kind) for e in wrong.events if e.charged] == [(1, "invented value")]
    moved = output.replace("[x] Approved", "Approved").replace("[___]", "☑")
    assert {e.item for e in score_forms(ref, moved).events if e.charged} == {0, 1}


def test_repeated_decimal_square_in_calculation_is_not_a_checked_response() -> None:
    ref = reference_from_rules([{"type": "form_field", "label": "5b Taxable benefits — Column 1", "value": ""}])
    assert ref
    ref.page_text = "Column 1  Column 2\n5b Taxable benefits  × 0.045 ="
    table = (
        "<table><tr><th></th><th>Column 1</th><th>Column 2</th></tr>"
        "<tr><td>5b Taxable benefits</td><td>■</td><td>× 0.045 = ■</td></tr></table>"
    )
    assert score_forms(ref, table).score == 1
    for wrong in ("[x]", "☑", "18", "■ [x]"):
        assert score_forms(ref, table.replace("■", wrong, 1)).score < 1
    assert score_forms(ref, table.replace("0.045", "0.046")).score < 1
