"""Form slots with a printed identifier or an example mark before the answer."""

import pytest

from parse_bench.evaluation.metrics.parse.forms_v2 import (
    FieldLocation,
    Item,
    Reference,
    forms_reference,
    reference_from_rules,
    score_forms,
)
from parse_bench.test_cases.parse_rule_schemas import ParseFormFieldRule


def text_errors(label: str, md: str, value: str) -> list[str]:
    ref = reference_from_rules([{"type": "form_field", "label": label, "value_type": "text", "value": value}])
    assert ref is not None
    return [e.kind for e in score_forms(ref, md).events if e.cls in ("major", "critical")]


@pytest.mark.parametrize(("amount", "errors"), [("3,450.00", []), ("3,540.00", ["wrong value"])])
def test_spacer_before_own_printed_id_preserves_wrong_amounts(amount: str, errors: list[str]) -> None:
    row = f"| Earnings from work | | | 10100 | {amount} | 1 |"
    assert text_errors("10100 (1) Earnings from work", row, "3,450.00") == errors


@pytest.mark.parametrize("slot", ["10101", "___ | 10100", "10100 | ___", "10100 | 900"])
def test_other_id_or_occupied_slot_cannot_borrow_later_amount(slot: str) -> None:
    assert text_errors("10100 Earnings from work", f"| Earnings from work | | {slot} | 3,450.00 |", "3,450.00")


def test_unrelated_label_id_cannot_turn_a_wrong_value_into_a_spacer() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "Reported headcount", "value_type": "text", "value": "750"},
            {"type": "form_field", "label": "2. Status", "value_type": "text", "value": "Active"},
        ]
    )
    assert ref is not None
    md = "| Field | Reported | Target |\n| Reported headcount | 2 | 750 |\n| 2. Status | Active | |"
    assert any(e.kind == "wrong value" and e.got == "2" for e in score_forms(ref, md).events)


@pytest.mark.parametrize(("answer", "flipped"), [("☐", False), ("☒", True)])
def test_instruction_mark_is_separate_from_answer(answer: str, flipped: bool) -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "Supply bags", "value_type": "checkbox", "value": False}]
    )
    assert ref is not None
    errors = score_forms(ref, f"Supply bags insert ☒ in the box {answer}").events
    assert [e.kind for e in errors] == (["box state flipped"] if flipped else [])


def test_wrapped_last_option_does_not_reverse_the_first_two_boxes() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": k, "value_type": "checkbox", "value": v}
            for k, v in [("Red", True), ("Blue", False), ("Green", True)]
        ]
    )
    assert ref is not None
    assert not any(
        e.kind == "box state flipped" for e in score_forms(ref, "Options [x] Red [ ] Blue [x]\nGreen").events
    )


@pytest.mark.parametrize(
    ("choices", "flips"), [("Books ✓ Music ☐ Both ☐", 0), ("Books ☐ Music ✓ Both ☐", 2), ("✓ Books ☐ Music ☐ Both", 0)]
)
def test_example_before_a_list_keeps_each_choice_with_its_own_mark(choices: str, flips: int) -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": ["the appropriate box", name],
                "value_type": "checkbox",
                "value": name == "Books",
            }
            for name in ("Books", "Music", "Both")
        ]
    )
    assert ref is not None
    events = score_forms(ref, f"(a) ☒ the appropriate box {choices}").events
    assert [e.kind for e in events] == ["box state flipped"] * flips


def test_indexed_cells_require_the_exact_unique_row_and_declared_width() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": ["(8) Property value", f"Column {col} of 3", f"Owner {col} property amount"],
                "value": value,
                "value_type": "text",
            }
            for col, value in enumerate(["1200", "4500"], 1)
        ]
    )
    assert ref
    row = "| (8) Property value | 1200 | 4500 | |"
    assert score_forms(ref, row).score == 1
    swapped = row.replace("1200 | 4500", "4500 | 1200")
    assert score_forms(ref, swapped).score < 1
    assert score_forms(ref, row.replace("(8)", "(9)")).score < 1
    assert score_forms(ref, row.removesuffix(" |")).score < 1
    assert score_forms(ref, row + "\n" + swapped).score < 1


@pytest.mark.parametrize(
    "layout",
    [
        "| (4) Account balance | 1200 | USD | 4500 | USD | | USD |",
        "| (4) Account balance 1200 USD | 4500 USD | USD |",
        "| Owner | (4) Account balance |\n| A | 1200 USD |\n| B | 4500 USD |",
        "(4) Account balance\n1200\nUSD\n4500\nUSD\nUSD\n(5) Tax",
    ],
)
def test_unit_columns_and_wrapped_amounts_cannot_hide_swapped_owners(layout: str) -> None:
    rules = [
        {
            "id": name,
            "type": "form_field",
            "value_type": "text",
            "value": value,
            "label": ["(4) Account balance", f"Column {col} of 3", f"{name} balance"],
        }
        for col, (name, value) in enumerate([("First", "1200"), ("Second", "4500")], 1)
    ]
    ref = forms_reference({"field_locations": {name: {"unit": "USD"} for name in ("First", "Second")}}, rules)
    assert ref
    correct = score_forms(ref, layout)
    assert correct.score == 1
    swapped = layout.replace("1200", "TEMP").replace("4500", "1200").replace("TEMP", "4500")
    assert score_forms(ref, swapped).score < correct.score
    assert score_forms(ref, layout.replace("4500", "")).score < correct.score


@pytest.mark.parametrize(
    ("location", "good", "wrong"),
    [
        (
            {"row": "Task 2", "header": "Applicant"},
            "| Task | Applicant | Agent |\n| Task 2 | X | |",
            "| Task | Applicant | Agent |\n| Task 2 | | X |",
        ),
        (
            {"anchor": "Eligible?", "until": "Resident?", "option": "No", "after": True},
            "Eligible? Yes ☐ No ☒ Resident? Yes ☒ No ☐",
            "Eligible? Yes ☒ No ☐ Resident? Yes ☐ No ☒",
        ),
        (
            {"row": "(5) Date", "column": 2, "width": 3, "option": "Late", "after": True},
            "| (5) Date | Early✓ | Late✓ | |",
            "| (5) Date | Late✓ | Early✓ | |",
        ),
        (
            {"anchor": "Mailing", "until": "Other address", "option": "Unit", "choices": "Unit Suite Floor"},
            "Mailing\nUnit Suite Floor ☒ ☐ ☐\nOther address\nUnit Suite Floor ☐ ☒ ☐",
            "Mailing\nUnit Suite Floor ☐ ☒ ☐\nOther address\nUnit Suite Floor ☒ ☐ ☐",
        ),
        ({"option": "Reduced", "number": "2"}, "☐ 1 Full ☒ 2 Reduced ☐ 3 Exempt", "☒ 1 Full ☐ 2 Reduced ☒ 3 Exempt"),
        ({"option": "Reduced", "number": "2"}, "1 Full ☐ 2 Reduced ☒ 3 Exempt ☐", "1 Full ☒ 2 Reduced ☐ 3 Exempt ☒"),
    ],
)
def test_scoped_checkbox_cannot_take_a_neighbor_mark(location: dict, good: str, wrong: str) -> None:
    rule = ParseFormFieldRule.model_validate(
        {"id": "choice", "type": "form_field", "page": 1, "value_type": "checkbox", "label": "Selection", "value": True}
    )
    ref = forms_reference({"field_locations": {"choice": location}}, [rule])
    assert ref
    assert score_forms(ref, good).score == 1
    assert score_forms(ref, wrong).score < 1


def test_absent_printed_scope_neither_locates_field_nor_borrows_identical_option() -> None:
    ref = forms_reference(
        {"field_locations": {"unit": {"anchor": "Mailing address", "option": "Suite"}}},
        [{"type": "form_field", "id": "unit", "label": "Suite", "value": True, "value_type": "checkbox"}],
    )
    assert ref
    assert score_forms(ref, "").located == 0
    assert score_forms(ref, "Other address\n☒ Suite").score < 1


def test_detached_numbered_mark_yields_to_an_explicit_trailing_mark() -> None:
    ref = forms_reference(
        {"field_locations": {"unit": {"number": "4", "option": "Suite"}}},
        [{"type": "form_field", "id": "unit", "label": "Unit type", "value": True, "value_type": "checkbox"}],
    )
    assert ref
    assert score_forms(ref, "| ☒ | 4 Suite |").score == 1
    assert score_forms(ref, "| ☐ | 4 Suite ☒ |").score == 1
    assert score_forms(ref, "| ☒ | 4 Suite ☐ |").score < 1


def test_sparse_table_coordinates_keep_an_empty_row_and_distinguish_sibling_tables() -> None:
    meta = {
        "field_locations": {
            "cost": {"anchor": "Service", "header": "Amount", "column": 2, "width": 2, "body_row": 2, "body_rows": 3}
        }
    }
    ref = forms_reference(
        meta,
        [{"type": "form_field", "id": "cost", "label": "Service row 2 — Amount", "value_type": "text", "value": "42"}],
    )
    assert ref
    table = "| Service | Amount |\n|---|---|\n| | |\n| Hire | 42 |\n| Care | 31 |"
    sibling = table.replace("Service", "Material")
    assert score_forms(ref, sibling + "\n\n" + table).score == 1
    for wrong in (
        table.replace("42", "31"),
        table.replace("| | |\n", ""),
        table.replace("Amount", "Tax"),
        table + "\n\n" + table,
    ):
        assert score_forms(ref, sibling + "\n\n" + wrong).score < 1


def test_named_row_and_header_own_empty_cell_even_after_row_reordering() -> None:
    meta = {"field_locations": {"cost": {"row": "2.5", "header": "Amount"}}}
    ref = forms_reference(
        meta, [{"type": "form_field", "id": "cost", "label": "64 2.5 Amount", "value_type": "text", "value": ""}]
    )
    assert ref
    table = "| No. | Amount |\n|---|---|\n| 2.5 | |\n| 2.4 | 42 |"
    assert score_forms(ref, table).score == 1
    assert score_forms(ref, table.replace("2.5 | |", "2.5 | 7 |")).score < 1
    assert score_forms(ref, table.replace("2.4", "2.5")).score < 1


def test_omitting_a_proven_blank_tail_only_loses_the_unreported_row() -> None:
    fields = {}
    rules = []
    for row, values in enumerate([("Hire", "42"), ("Care", "31"), ("", "")], 1):
        for col, (name, value) in enumerate(zip(("Service", "Amount"), values, strict=True), 1):
            key = f"r{row}c{col}"
            fields[key] = {
                "anchor": "Service",
                "header": name,
                "column": col,
                "width": 2,
                "body_row": row,
                "body_rows": 3,
            }
            rules.append(
                {"type": "form_field", "id": key, "label": f"Row {row} — {name}", "value_type": "text", "value": value}
            )
    ref = forms_reference({"field_locations": fields}, rules)
    assert ref
    table = "| Service | Amount |\n|---|---|\n| Hire | 42 |\n| Care | 31 |"
    assert score_forms(ref, table + "\n| | |").score == 1
    assert {e.item for e in score_forms(ref, table).events if e.charged} == {4, 5}
    for wrong in (
        table.replace("42", "31"),
        table.replace("Hire | 42", " | "),
        table.replace("Amount", "Price"),
        table + "\n\n" + table,
    ):
        assert score_forms(ref, wrong).score < score_forms(ref, table).score
    sparse = forms_reference({"field_locations": fields}, rules[:-1])
    assert sparse
    assert any(e.charged and e.item < 4 for e in score_forms(sparse, table).events)


def test_stacked_tables_keep_shared_columns_with_their_own_full_header() -> None:
    fields = {}
    rules = []
    for anchor, entry, amount in (("Travel", "Train", "34"), ("Meals", "Lunch", "12")):
        for col, (name, value) in enumerate(((anchor, entry), ("Amount", amount)), 1):
            key = f"{anchor}{col}"
            fields[key] = {"anchor": anchor, "header": name, "column": col, "width": 2, "body_row": 1, "body_rows": 1}
            rules.append({"type": "form_field", "id": key, "label": f"{anchor} row 1 — {name}", "value": value})
    ref = forms_reference({"field_locations": fields}, rules)
    assert ref
    table = "| Travel | Amount |\n|---|---|\n| Train | 34 |\n| Meals | Amount |\n| Lunch | 12 |"
    assert score_forms(ref, table).score == 1
    for wrong in (
        table.replace("Meals | Amount", "Meals | Notes"),
        table.replace("Lunch | 12", "Lunch | 34"),
        table + "\n| Meals | Amount |\n| Lunch | 42 |",
    ):
        assert score_forms(ref, wrong).score < 1


def test_stacked_checkbox_cell_requires_every_bullet_under_its_own_heading() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": ["Enclosures", "Proof of payment"],
                "value_type": "checkbox",
                "value": False,
            },
            {"type": "form_field", "label": ["Enclosures", "Signed form"], "value_type": "checkbox", "value": True},
        ]
    )
    assert ref
    row = "<tr><td>[ ]<br>[x]</td><td>Enclosures:<br>• Proof of payment<br>• Signed form</td></tr>"
    table = f"<table>{row}</table>"
    assert score_forms(ref, table).score == 1
    for wrong in (
        table.replace("[ ]", "[x]"),
        table.replace("[x]", "[ ]"),
        table.replace("[ ]<br>", ""),
        table.replace("Enclosures", "Optional"),
        table.replace("Signed form", "Unsigned form"),
        table.replace(row, row + row.replace("[x]", "[ ]")),
    ):
        assert score_forms(ref, wrong).score < 1


def test_inside_box_column_titles_count_once_without_accepting_short_or_dirty_grids() -> None:
    fields = {}
    rules = []
    for row in (1, 2, 3):
        for col, name in enumerate(("Name", "City"), 1):
            key = f"{name}{row}"
            fields[key] = {
                "anchor": "Name",
                "header": name,
                "column": col,
                "width": 2,
                "body_row": row,
                "body_rows": 3,
                "first_row_in_header": True,
            }
            rules.append({"type": "form_field", "id": key, "label": name, "value_type": "text", "value": ""})
    ref = forms_reference({"field_locations": fields}, rules)
    assert ref
    heads = "| Name | City |\n|---|---|"
    line = "\n| | |"
    assert score_forms(ref, heads + 2 * line).score == 1
    assert score_forms(ref, heads + 3 * line).score == 1
    for wrong in (heads + line, heads.replace("City", "City Oslo") + 2 * line, heads + line + "\n| Jo | |"):
        assert score_forms(ref, wrong).score < 1


def test_single_checkbox_can_own_a_bullet_before_a_printed_note() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": ["Supporting files", "Proof of payment"],
                "value_type": "checkbox",
                "value": True,
            }
        ]
    )
    assert ref
    ref.page_text = "Supporting files • Proof of payment • See instructions on page five"
    row = "<tr><td>[x]</td><td>Supporting files • Proof of payment • See instructions on page five</td></tr>"
    table = f"<table>{row}</table>"
    assert score_forms(ref, table).score == 1
    for wrong in (
        table.replace("[x]", "[ ]"),
        table.replace("Supporting files", "Other files"),
        table.replace("See instructions on page five", "Copy of passport"),
        table.replace(row, row + row.replace("[x]", "[ ]")),
    ):
        assert score_forms(ref, wrong).score < 1


def test_repeated_headers_keep_entries_with_their_own_subtotal() -> None:
    loc = {
        "anchor": "Item",
        "header": "Item",
        "column": 1,
        "width": 2,
        "body_row": 1,
        "body_rows": 1,
        "until": "Vehicle subtotal",
    }
    ref = forms_reference(
        {"field_locations": {"cost": loc}},
        [{"type": "form_field", "id": "cost", "label": "Transport row 1", "value": "Insurance"}],
    )
    assert ref
    table = "| Item | Amount |\n|---|---|\n| Insurance | 25 |\n"
    sibling = table.replace("Insurance", "Rent") + "| Home subtotal | 25 |"
    target = table + "| Vehicle subtotal | 25 |"
    assert score_forms(ref, sibling + "\n\n" + target).score == 1
    assert score_forms(ref, table + "\nVehicle subtotal: 25").score == 1
    for wrong in (target.replace("Insurance", "Fuel"), target + "\n\n" + target, target.replace("Vehicle", "Other")):
        assert score_forms(ref, sibling + "\n\n" + wrong).score < 1


def test_summary_preserves_rows_beside_an_empty_span_but_not_across_it() -> None:
    loc = {
        "anchor": "Holder",
        "header": "Holder",
        "column": 1,
        "width": 2,
        "body_row": 2,
        "body_rows": 2,
        "until": "Total holdings",
    }
    ref = forms_reference(
        {"field_locations": {"holder": loc}},
        [{"type": "form_field", "id": "holder", "label": "Second holder", "value": "Alex"}],
    )
    assert ref
    header = "<table><tr><th>Holder</th><th>Agent</th></tr>"
    tail = "</table>\n\nTotal holdings: 2"
    assert (
        score_forms(ref, header + '<tr><td>Kim</td><td rowspan="2"></td></tr><tr><td>Alex</td></tr>' + tail).score == 1
    )
    assert (
        score_forms(ref, header + '<tr><td rowspan="2">Alex</td><td>Kim</td></tr><tr><td></td></tr>' + tail).score < 1
    )


def test_blank_list_does_not_invent_a_missing_row_before_its_subtotal() -> None:
    fields = {}
    rules = []
    for row in (1, 2):
        for col, name in enumerate(("Item", "Amount"), 1):
            key = f"r{row}c{col}"
            fields[key] = {
                "anchor": "Item",
                "header": name,
                "column": col,
                "width": 2,
                "body_row": row,
                "body_rows": 2,
                "until": "Travel subtotal",
            }
            rules.append(
                {"type": "form_field", "id": key, "label": f"Travel {row} {name}", "value_type": "text", "value": ""}
            )
    ref = forms_reference({"field_locations": fields}, rules)
    assert ref
    table = "| Item | Amount |\n|---|---|\n| | |\n| Travel subtotal | [___] |"
    assert {e.item for e in score_forms(ref, table).events if e.charged} == {2, 3}
    assert any(e.item == 1 and e.charged for e in score_forms(ref, table.replace("| | |", "| | 92 |")).events)


def test_named_row_uses_the_second_header_below_a_spanning_title() -> None:
    loc = {"row": "25", "header": "Tax", "width": 4, "column": 4}
    ref = forms_reference(
        {"field_locations": {"due": loc}}, [{"type": "form_field", "id": "due", "label": "Tax due", "value": "910"}]
    )
    assert ref
    table = (
        '<table><tr><th colspan="4">Annual totals</th></tr>'
        '<tr><th colspan="2">Item</th><th>Cost</th><th>Tax</th></tr>'
        "<tr><td>25</td><td>Carryover</td><td>123</td><td>910</td></tr></table>"
    )
    assert score_forms(ref, table).score == 1
    for wrong in (
        table.replace("Cost", "Tax"),
        table.replace("910", "123"),
        table.replace("<td>123</td><td>910</td>", '<td colspan="2">910</td>'),
    ):
        assert score_forms(ref, wrong).score < 1


def test_missing_blank_tail_cannot_hide_a_shifted_interior_row() -> None:
    fields = {}
    rules = []
    for row, col, header, value in [(1, 1, "Service", "Hire"), (2, 1, "Service", ""), (2, 2, "Amount", "")]:
        key = f"r{row}c{col}"
        fields[key] = {
            "anchor": "Service",
            "header": header,
            "column": col,
            "width": 2,
            "body_row": row,
            "body_rows": 5,
            "blank_tail": 2,
        }
        rules.append(
            {"type": "form_field", "id": key, "label": f"Record {row} {header}", "value_type": "text", "value": value}
        )
    ref = forms_reference({"field_locations": fields}, rules)
    assert ref
    short = "| Service | Amount |\n|---|---|\n| Hire | 42 |\n| | |\n| Care | 31 |\n| | |"
    assert score_forms(ref, short).score == 1
    assert score_forms(ref, short + "\n| | |").score == 1
    for wrong in (
        short.replace("Hire", "Other"),
        short.replace("| | |\n", "") + "\n| | |",
        short.replace("| | |", "| | 9 |", 1),
        short.replace("| Care | 31 |\n", "") + "\n| | |",
        short.replace("Amount", "Price"),
        short.replace("\n| | |", ""),
    ):
        assert score_forms(ref, wrong).score < 1


def test_following_numbered_instruction_cannot_supply_a_missing_table_answer() -> None:
    loc = {"anchor": "14", "header": "Total", "body_row": 1, "body_rows": 1, "column": 3, "width": 3}
    rule = {"type": "form_field", "id": "v", "label": "Grand total", "value_type": "text", "value": "15"}
    ref = forms_reference({"field_locations": {"v": loc}}, [rule])
    assert ref
    head = "| 14 | Description | Total |\n"
    assert score_forms(ref, head + "| | Fee | 15 |").score == 1
    assert score_forms(ref, head + "| 15 | Combine both entries | 15 |").score < 1


def test_named_rows_can_lose_a_stub_only_with_all_ordered_headers() -> None:
    fields = {}
    rules = []
    for row, col, header, value in (("25", 3, "Tax", "910"), ("26", 4, "Paid", "560")):
        fields[row] = {"row": row, "header": header, "width": 4, "column": col}
        rules.append({"type": "form_field", "id": row, "label": row + " " + header, "value": value})
    ref = forms_reference({"field_locations": fields}, rules)
    assert ref
    table = "| Number | Tax | Paid |\n|---|---|---|\n| 25 | 910 | |\n| 26 | | 560 |"
    assert score_forms(ref, table).score == 1
    for wrong in (
        table.replace("Tax", "Price"),
        table.replace("Tax | Paid", "Paid | Tax"),
        table.replace("910 | |", "| 910 |"),
    ):
        assert score_forms(ref, wrong).score < 1


def test_extra_blank_before_subtotal_cannot_hide_a_duplicate_populated_row() -> None:
    loc = {"anchor": "Item", "header": "Item", "column": 1, "width": 2, "body_rows": 2, "until": "Travel subtotal"}
    refs = {
        "first": dict(loc, body_row=1),
        "name": dict(loc, body_row=2),
        "cost": dict(loc, body_row=2, column=2, header="Cost"),
    }
    rules = [
        {
            "type": "form_field",
            "id": key,
            "value_type": "text",
            "label": "Travel " + key,
            "value": "Taxi" if key == "first" else "",
        }
        for key in refs
    ]
    ref = forms_reference({"field_locations": refs}, rules)
    assert ref
    table = "| Item | Cost |\n|---|---|\n| Taxi | 12 |\n| | |\n| | |\n| Travel subtotal | 12 |"
    assert score_forms(ref, table).score == 1
    assert score_forms(ref, table.replace("| | |", "| Taxi | 12 |", 1)).score < 1


def test_named_row_extra_gutter_must_be_empty_and_part_of_the_header_stub() -> None:
    loc = {"row": "25", "header": "Tax", "width": 4, "column": 3}
    ref = forms_reference(
        {"field_locations": {"due": loc, "paid": dict(loc, row="26", header="Paid", column=4)}},
        [
            {"type": "form_field", "id": "due", "label": "Tax due", "value": "910"},
            {"type": "form_field", "id": "paid", "label": "Tax paid", "value": "130"},
        ],
    )
    assert ref
    table = (
        '<table><tr><th colspan="3">Account</th><th>Tax</th><th>Paid</th></tr>'
        "<tr><td>25</td><td>Charges</td><td></td><td>910</td><td></td></tr>"
        "<tr><td>26</td><td>Refunds</td><td></td><td></td><td>130</td></tr></table>"
    )
    assert score_forms(ref, table).score == 1
    assert score_forms(ref, table.replace("<td></td><td>910", "<td>100</td><td>910")).score < 1
    assert score_forms(ref, table.replace("<td></td><td>910", "<td>910</td><td>")).score < 1


def test_stacked_marks_cannot_contradict_each_inline_answer() -> None:
    labels = [("Receipt enclosed", True), ("Contract enclosed", False)]
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": ["Supporting files", k], "value_type": "checkbox", "value": v}
            for k, v in labels
        ]
    )
    assert ref
    for marks, inline in (
        ("[x] [ ]", "• [ ] Receipt enclosed • Contract enclosed"),
        ("[ ] [x]", "• [x] Receipt enclosed • [ ] Contract enclosed"),
    ):
        table = f"<table><tr><td>{marks}</td><td>Supporting files {inline}</td></tr></table>"
        assert score_forms(ref, table).score < 1


def test_printed_checklist_note_cannot_supply_a_mark_or_hide_an_opposite_copy() -> None:
    rule = {
        "type": "form_field",
        "label": ["Supporting files attached", "Proof of payment"],
        "value_type": "checkbox",
        "value": True,
    }
    note = "See instructions on page five"
    text = "Supporting files attached • Proof of payment • " + note
    ref = forms_reference({"printed_text": text}, [rule])
    assert ref
    table = "<table><tr><td>[x]</td><td>" + text + "</td></tr></table>"
    assert score_forms(ref, table).score == 1
    assert score_forms(ref, table + "\n\n[ ] " + text).score < 1
    assert score_forms(ref, table.replace("Proof of payment", "[ ] Proof of payment")).score < 1
    cell = "<table><tr><td>" + text + "</td></tr></table>"
    assert score_forms(ref, cell.replace(note, "[x] " + note)).score < 1
    assert score_forms(ref, cell.replace("Proof of payment", "[x] Proof of payment")).score == 1


def test_escaped_newline_before_bullet_preserves_note_and_mark_ownership() -> None:
    heading = "Proof of residence"
    option = "Attach your bill"
    note = "See list of accepted documents"
    rule = {"type": "form_field", "label": [heading, option], "value_type": "checkbox", "value": True}
    ref = forms_reference({"printed_text": f"{heading} • {option} • {note}"}, [rule])
    assert ref
    text = r"\n• ".join((heading, option, note))
    md = f"<table><tr><td>[x]</td><td>{text}</td></tr></table>"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("[x]", "[ ]")).score < 1
    assert score_forms(ref, md.replace(note, "[ ] " + note)).score < 1
    assert score_forms(ref, md.replace(heading, "Another question")).score < 1
    assert score_forms(ref, md + md.replace("[x]", "[ ]")).score < 1


def test_collapsed_money_columns_require_a_single_answer_and_the_own_caption() -> None:
    loc = {"row": "12", "header": "Due", "width": 4, "column": 3}
    ref = forms_reference(
        {
            "field_locations": {"due": loc, "paid": dict(loc, row="13", header="Paid", column=4)},
            "printed_text": "12 Total due. Enter zero if negative. 13 Amount paid",
        },
        [
            {"type": "form_field", "id": "due", "label": "12 Total due", "value": "51"},
            {"type": "form_field", "id": "paid", "label": "13 Amount paid", "value": "18"},
        ],
    )
    assert ref
    table = "| | Due | Paid |\n|---|---|---|\n|12|Total due. Enter zero if negative.|£ 51|\n|13|Amount paid|£ 18|"
    assert score_forms(ref, table).score == 1
    assert score_forms(ref, table.replace("£ 51", "£ 18")).score < 1
    assert score_forms(ref, table.replace("£ 51", "")).score < 1
    assert score_forms(ref, table.replace("Total due", "Amount paid")).score < 1
    assert score_forms(ref, table.replace("Amount paid", "Total due")).score < 1
    assert score_forms(ref, table.replace("Total due", "Total due 42")).score < 1
    assert score_forms(ref, table + "\n|12|Total due|£ 12|").score < 1


def test_letter_after_a_blank_option_note_must_start_the_next_printed_question() -> None:
    note = "(Date, case number, court)"
    text = "Prior claim Filed on " + note + " b) Previous claim accepted Approved on (Name of office)"
    rules = [
        {"type": "form_field", "label": ["Prior claim", "Filed on"], "value_type": "checkbox", "value": False},
        {"type": "form_field", "label": ["Filed on", note], "value": ""},
        {
            "type": "form_field",
            "label": ["Previous claim accepted", "Approved on"],
            "value_type": "checkbox",
            "value": False,
        },
        {"type": "form_field", "label": ["Approved on", "(Name of office)"], "value": ""},
    ]
    ref = forms_reference({"printed_text": text}, rules)
    assert ref
    output = text.replace(" b)", r"\nb)")

    def charged(md: str) -> bool:
        return any(e.charged and e.label == note for e in score_forms(ref, md).events)

    assert not charged(output)
    assert charged(output.replace(note, "1234 " + note))
    assert charged(output.replace(note, note + " 1234"))
    assert charged(output.replace("b)", "k)"))


def test_repeated_column_titles_on_a_flat_row_keep_their_own_trailing_boxes() -> None:
    ref = reference_from_rules(
        [
            {
                "id": "copy",
                "type": "form_field",
                "label": ["Task 2", "Applicant"],
                "value_type": "checkbox",
                "value": True,
            }
        ],
        locations={"copy": {"row": "Task 2", "header": "Applicant"}},
    )
    assert ref
    for good in ("Agent [ ] Applicant [x]", "Applicant [x] Agent [ ]"):
        assert score_forms(ref, "Task 2 " + good).score == 1
    for wrong in ("Agent [x] Applicant [ ]", "Applicant [x] Applicant [ ]", "Agent [x]", "[x]", "Applicant [x] [ ]"):
        assert score_forms(ref, "Task 2 " + wrong).score < 1


def test_positional_checkbox_location_keeps_its_row_and_header() -> None:
    loc = FieldLocation("", "", "", "", False, "", "Fire", "Approved")
    ref = Reference([Item("box", "Selection", state=True, location=loc)], [], "rules")
    table = "| Hazard | Approved |\n|---|---|\n| Fire | [x] |\n| Flood | [ ] |"
    assert score_forms(ref, table).score == 1
    assert score_forms(ref, table.replace("[x]", "[ ]")).score < 1


@pytest.mark.parametrize("bad", [{"width": 100_000}, {"column": -1}, {"body_span": 3}, {"blank_tail": 3}])
def test_bad_sparse_dimensions_are_ignored_before_allocating_the_grid(bad: dict[str, int]) -> None:
    location = {"anchor": "Service", "header": "Amount", "column": 2, "width": 2, "body_row": 1, "body_rows": 2}
    rule = {"type": "form_field", "id": "cost", "label": "Cost", "value": "42"}
    ref = forms_reference({"field_locations": {"cost": {**location, **bad}}}, [rule])
    assert ref and ref.items[0].location is None
    assert score_forms(ref, "Cost: 42").score == 1
