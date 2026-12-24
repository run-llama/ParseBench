"""Form slots with a printed identifier or an example mark before the answer."""

import pytest

from parse_bench.evaluation.metrics.parse.forms_v2 import forms_reference, reference_from_rules, score_forms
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
