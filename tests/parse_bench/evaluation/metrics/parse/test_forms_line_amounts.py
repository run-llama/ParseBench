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
