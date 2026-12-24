"""Ownership of numeric subfields in a single table cell."""

from parse_bench.evaluation.metrics.parse.forms_v2 import forms_reference, score_forms


def test_numbered_subfields_do_not_borrow_earlier_values_or_neighbor_units() -> None:
    meta = {
        "field_locations": {
            name: {"row": "2.7", "header": "Payments", "prefix": name, "unit": "USD"} for name in ("Rent", "Fuel")
        }
    }
    ref = forms_reference(
        meta,
        [
            {"type": "form_field", "id": name, "label": f"2.7 {name}", "value_type": "text", "value": amount}
            for name, amount in [("Rent", "100"), ("Fuel", "")]
        ],
    )
    assert ref
    table = "| Row | Payments |\n|---|---|\n| 2.7 | [x] Rent 100 USD [ ] Fuel [___] USD |\n| 2.8 | Fuel 25 USD |"
    assert score_forms(ref, table).score == 1
    assert score_forms(ref, table.replace("[___]", "_______")).score == 1
    for wrong in (
        table.replace("Fuel [___]", "Fuel 25"),
        table.replace("Rent 100", "Rent 200"),
        table.replace("Fuel [___] USD", "Fuel [___] USD Fuel 25 USD"),
        table.replace("Fuel [___] USD", "Fuel USD"),
        table.replace("Fuel [___] USD", "Fuel [___] USD 100"),
        table.replace("Fuel [___] USD", "Fuel [___] USD; 100 USD"),
        table.replace("2.8", "2.7"),
        table.replace("Rent 100 USD [ ] Fuel [___] USD", "Rent [___] USD [ ] Fuel 100 USD"),
    ):
        assert score_forms(ref, wrong).score < 1


def test_sibling_tables_share_row_numbers_but_not_multirow_headers() -> None:
    ref = forms_reference(
        {"field_locations": {"id": {"anchor": "No.", "row": "1", "header": "License"}}},
        [{"type": "form_field", "label": "1 License", "id": "id", "value_type": "text", "value": ""}],
    )
    assert ref
    table = (
        '<table><tr><th rowspan="2">No.</th><th colspan="2">Documents</th></tr>'
        "<tr><th>License</th><th>Country</th></tr><tr><td>1</td><td></td><td>UK</td></tr></table>"
    )
    other = table.replace("License", "Travel").replace("<td></td>", "<td>889</td>")
    assert score_forms(ref, other + table).score == 1
    for wrong in [table.replace("<td></td>", "<td>889</td>"), table + table, table.replace("Country", "License")]:
        assert score_forms(ref, other + wrong).score < 1


def test_inline_tax_codes_keep_the_single_amount_and_ordered_columns_separate() -> None:
    meta = {
        "field_locations": {
            "base": {"anchor": "2.1 Contract", "number": "567", "column": 1, "width": 1},
            "city": {"anchor": "2.1 Contract", "number": "Tax 345", "column": 1, "width": 2, "header": "City"},
            "state": {"anchor": "2.1 Contract", "number": "Tax 345", "column": 2, "width": 2, "header": "State"},
        }
    }
    ref = forms_reference(
        meta,
        [
            {"type": "form_field", "id": name, "label": label, "value_type": "text", "value": value}
            for name, label, value in [
                ("base", "567 Contract value", ""),
                ("city", "345 City tax", "140"),
                ("state", "345 State tax", ""),
            ]
        ],
    )
    assert ref
    md = "City | State\n\n2.1 Contract 567 [___] Tax 345 140 [___]"
    assert score_forms(ref, md).score == 1
    for wrong in [
        md.replace("140 [___]", "[___] 140"),
        md.replace("345", "350"),
        md.replace("[___] Tax", "20 Tax"),
        md.replace("City | State", "State | City"),
    ]:
        assert score_forms(ref, wrong).score < 1


def test_repeated_response_lines_require_distinct_blanks() -> None:
    ref = forms_reference(
        {"field_locations": {str(i): {"anchor": "Describe prior requests", "column": i, "width": 2} for i in [1, 2]}},
        [
            {
                "type": "form_field",
                "id": str(i),
                "label": f"Requests — Details ({i})",
                "value_type": "text",
                "value": "",
            }
            for i in [1, 2]
        ],
    )
    assert ref
    for text in ["Describe prior requests: [___] [___]", "Describe prior requests\n[___]\n[___]"]:
        assert score_forms(ref, text).score == 1
        assert score_forms(ref, text.replace("[___]", "BOGUS", 1)).score < 1
        assert score_forms(ref, text.replace("[___]", "", 1)).score < 1


def test_option_amount_stops_at_its_own_unit_before_a_printed_minimum() -> None:
    ref = forms_reference(
        {"field_locations": {"pct": {"anchor": "Reduced by", "unit": "%", "until": "(minimum 8 %)"}}},
        [{"type": "form_field", "id": "pct", "label": "2.2 Reduced by (%)", "value_type": "text", "value": ""}],
    )
    assert ref
    md = "[x] Full [ ] Reduced by [___] % (minimum 8 %)"
    assert score_forms(ref, md).score == 1
    for wrong in [md.replace("[___]", "8"), md.replace("[___]", ""), md.replace("[___] %", "[___] % 80")]:
        assert score_forms(ref, wrong).score < 1


def test_rowspan_preserves_the_original_column_span_and_explicit_empty_corner() -> None:
    ref = forms_reference(
        {"field_locations": {"permit": {"anchor": "No.", "row": "1", "header": "Permit"}}},
        [{"type": "form_field", "label": "1 Permit", "id": "permit", "value_type": "text", "value": "57"}],
    )
    assert ref
    table = (
        '<table><tr><th rowspan="2">No.</th><th colspan="2">Documents</th>'
        '<th colspan="2" rowspan="2">Residence</th></tr>'
        "<tr><th>License</th><th>Permit</th></tr><tr><td>1</td><td>86</td>"
        '<td>57</td><td colspan="2">UK</td></tr></table>'
    )
    corner = table.replace(' rowspan="2">No.', ">No.").replace("<th>License", "<th></th><th>License")
    for record in (table, corner):
        assert score_forms(ref, record).score == 1
        assert score_forms(ref, record.replace("86</td><td>57", "57</td><td>86")).score < 1
        assert score_forms(ref, record.replace('<td colspan="2">UK', "<td></td><td>UK")).score < 1


def test_changed_stub_ends_the_previous_table_even_when_columns_repeat() -> None:
    ref = forms_reference(
        {"field_locations": {"fee": {"anchor": "Domestic", "row": "A1", "header": "Fee"}}},
        [{"type": "form_field", "label": "Fee for A1", "id": "fee", "value": "57"}],
    )
    assert ref
    head = "| Domestic | Year | Fee |\n|---|---|---|\n"
    body = "| A1 | 2024 | 57 |\n"
    other = "| Overseas | Year | Fee |\n"
    assert score_forms(ref, head + body + other + body.replace("57", "98")).score == 1
    assert score_forms(ref, head + other + body).score < 1


def test_last_named_cell_survives_splitting_an_earlier_merged_column() -> None:
    meta = {"field_locations": {"dest": {"anchor": "Row", "row": "1", "header": "Destination"}}}
    ref = forms_reference(meta, [{"type": "form_field", "id": "dest", "label": "Destination row 1", "value": ""}])
    assert ref
    table = (
        '<table><tr><th>Row</th><th colspan="2">Trip details</th><th>Destination</th></tr>'
        "<tr><td>1</td><td>North</td><td>Train</td><td></td></tr></table>"
    )
    assert score_forms(ref, table).score == 1
    assert score_forms(ref, table.replace("<td></td>", "<td>Rome</td>")).score < 1
    assert score_forms(ref, table.replace("<td></td>", "")).score < 1
    assert score_forms(ref, table.replace("<td>Train</td><td></td>", '<td colspan="2"></td>')).score < 1


def test_row_options_reject_contradictory_marks_in_the_same_cell() -> None:
    loc = {"row": "2.7", "width": 2, "column": 1}
    options = {"Rent": True, "Fuel": False}
    ref = forms_reference(
        {"field_locations": {name: {**loc, "option": name} for name in options}},
        [
            {"type": "form_field", "id": name, "label": name, "value_type": "checkbox", "value": state}
            for name, state in options.items()
        ],
    )
    assert ref
    table = "| Row | Payments | Notes |\n|---|---|---|\n| 2.7 | [x] Rent 100 USD [ ] Fuel [___] USD | [x] Fuel |"
    assert score_forms(ref, table).score == 1
    assert score_forms(ref, table.replace("[x] Rent", "X ☒ Rent")).score == 1
    for wrong in ("[x] [ ] Fuel", "[ ] Fuel [x] Fuel", "Fuel", "[x] Fuel"):
        assert {e.item for e in score_forms(ref, table.replace("[ ] Fuel", wrong)).events if e.charged} == {1}
    swapped = table.replace("[x] Rent", "[ ] Rent").replace("[ ] Fuel", "[x] Fuel")
    assert {e.item for e in score_forms(ref, swapped).events if e.charged} == {0, 1}


def test_incomplete_choice_pair_rejects_an_extra_box_before_the_recognized_option() -> None:
    loc = {"row": "3.2", "width": 2, "column": 1, "choices": "Yes No", "option": "Yes"}
    ref = forms_reference(
        {"field_locations": {"y": loc}},
        [{"type": "form_field", "id": "y", "label": "Yes", "value_type": "checkbox", "value": True}],
    )
    assert ref
    table = "| Row | Covered | Details |\n|---|---|---|\n| 3.2 | {} | [ ] |"
    for answer in ("[x] Yes No", "Yes No [x] [ ]", "[x] Yes [ ] No"):
        assert score_forms(ref, table.format(answer)).score == 1
    assert score_forms(ref, table.format("[ ] [x] Yes No")).score < 1
