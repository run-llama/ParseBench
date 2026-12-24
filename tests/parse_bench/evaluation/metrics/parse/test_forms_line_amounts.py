"""Printed field codes and line numbers flanking a single inline amount."""

import pytest

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


@pytest.mark.parametrize(
    ("label", "row"),
    [
        ("12345 (6) Tax due", "Tax due **12345** + 312.40 **•6**"),
        ("12345 (6) Tax due", "6 Tax due **12345** + 312.40"),
        ("12345 Tax due", "Tax due 12345 312.40"),
        ("6 Tax due", "Tax due = 312.40 6"),
    ],
)
def test_inline_amount_keeps_the_sign_and_rejects_conflicting_copies(label: str, row: str) -> None:
    ref = reference_from_rules([{"type": "form_field", "label": label, "value_type": "text", "value": "312.40"}])
    assert ref
    assert score_forms(ref, row).score == 1
    assert score_forms(ref, row.replace("312.40", "-312.40")).score < 1
    assert score_forms(ref, row.replace("312.40", "[___]")).score < 1
    assert score_forms(ref, row + "\n" + row.replace("312.40", "78")).score < 1
    assert score_forms(ref, row + f"\n{label}: 500.00").score < 1


def test_blank_requires_its_own_code_line_number_and_marker() -> None:
    rule = {"type": "form_field", "label": "12345 (6) Tax due", "value_type": "text", "value": None}
    ref = reference_from_rules([rule])
    assert ref
    assert score_forms(ref, "☐\nTax due 12345 + [___] 6").score == 1
    for wrong in ("12346 [___] 6", "12345 [___] 7", "12345 6", "12345 740.50 6", "12345 [___] 740.50 6"):
        assert score_forms(ref, f"Tax due {wrong}").score < 1


@pytest.mark.parametrize("amount", ["0.00", "0,00", "0.0", "0 , 00", "0. 00"])
def test_explicit_zero_cannot_trade_places_with_a_blank_cents_box(amount: str) -> None:
    zero = reference_from_rules([{"type": "form_field", "label": "Balance", "value_type": "text", "value": amount}])
    empty = reference_from_rules([{"type": "form_field", "label": "Balance", "value_type": "text", "value": None}])
    assert zero and empty
    assert score_forms(zero, "Balance: 0").score == 1
    assert score_forms(zero, f"Balance: {amount}").score == 1
    assert score_forms(empty, "Balance: [___] 00").score == 1
    assert score_forms(zero, "Balance: [___]").score < 1
    assert score_forms(empty, f"Balance: {amount}").score < 1


def test_zero_padded_prefix_cannot_be_omitted_as_printed_cents() -> None:
    ref = reference_from_rules([{"type": "form_field", "label": "Parcel prefix", "value_type": "text", "value": "000"}])
    assert ref
    assert score_forms(ref, "Parcel prefix: 000").score == 1
    assert score_forms(ref, "Parcel prefix: 0 0 0").score == 1
    assert score_forms(ref, "Parcel prefix: [___]").score < 1
    assert score_forms(ref, "Parcel prefix: 00").score < 1


def test_next_record_caption_bounds_a_digit_box_prefix_on_a_sparse_row() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": label, "value_type": "text", "value": value}
            for label, value in [("Parcel prefix", "000"), ("Parcel prefix", None), ("Section", None)]
        ]
    )
    assert ref
    boxes = r"$ \underline{0} $ $ \underline{0} $ $ \underline{0} $"
    for digits, valid in (
        ("0 0 0", True),
        (boxes, True),
        ("0 0", False),
        ("0 0 3", False),
        ("0 0 0 1", False),
        ("[___]", False),
    ):
        row = f"Parcel prefix: {digits} Section: L J\nParcel prefix: [___] Section: [___]"
        assert (score_forms(ref, row).score == 1) == valid
    assert score_forms(ref, "Parcel prefix: 000 Other: 34\nParcel prefix: [___] Section: [___]").score < 1


@pytest.mark.parametrize(
    "cells",
    [
        '<td colspan="2">Tax due</td><td>12345</td><td>=</td><td>312.40</td>',
        "<td>Tax due</td><td></td><td>12345 = 312.40</td>",
        "<td>Tax due 12345 = 312.40</td>",
    ],
)
def test_split_amount_row_requires_its_own_code_line_and_single_value(cells: str) -> None:
    label = "12345 (6) Add lines 3 to 5. Tax due"
    ref = reference_from_rules([{"type": "form_field", "label": label, "value_type": "text", "value": "312.40"}])
    assert ref
    row = f"<tr><td>Add lines 3 to 5.</td>{cells}<td>• 6</td></tr>"
    grid = f"<table>{row}</table>"
    assert score_forms(ref, grid).score == 1
    for wrong in (
        grid.replace("312.40", "-312.40"),
        grid.replace("312.40", "312.40 1.00"),
        grid.replace("312.40", ""),
        grid.replace("12345", "12346"),
        grid.replace("• 6", "• 7"),
        grid.replace("Tax due", "Tax paid"),
        grid.replace("</table>", row.replace("312.40", "58.50") + "</table>"),
        grid + "\nAdd lines 3 to 5. Tax due 12345 = 58.50 6",
    ):
        assert score_forms(ref, wrong).score < 1, wrong


def test_detached_calculation_needs_complete_title_code_and_line() -> None:
    label = "12345 (6) Add lines 3 to 5. Tax due"
    ref = reference_from_rules([{"type": "form_field", "label": label, "value_type": "text", "value": "312.40"}])
    assert ref
    for line in (
        "Tax due 12345 = 312.40 6",
        "<table><tr><td>Tax due</td><td>12345 = 312.40</td><td>6</td></tr></table>",
    ):
        assert score_forms(ref, line).score == 1
        for wrong in ("Tax paid", "Tax outstanding"):
            assert score_forms(ref, line.replace("Tax due", wrong)).score < 1
        assert score_forms(ref, line.replace("312.40", "312.41")).score < 1
        assert score_forms(ref, line.replace("12345", "12344")).score < 1
        assert score_forms(ref, line.replace("6", "7")).score < 1
        assert score_forms(ref, line + "\nAdd lines 3 to 5. Tax due 12345 = 100.00 6").score < 1
