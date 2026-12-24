"""Regression cases for short monetary amounts just before the next field number."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_short_amount_before_cents_mask_is_not_id_for_adjacent_numeric_field() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": ["Estimated wages", code], "value_type": "text", "value": ""}
            for code in ("413", "414")
        ]
    )
    assert ref is not None
    direct = "<table><tr><td>413</td><td>{} —, 414</td></tr></table>"
    assert score_forms(ref, direct.format("")).score == 1.0
    f = score_forms(ref, direct.format("7"))
    assert [e.label for e in f.events if e.charged] == ["413"]


def test_repeated_numeric_caption_with_cents_rejects_conflicting_amount() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": ["Estimated wages", code], "value_type": "text", "value": ""}
            for code in ("413", "414")
        ]
    )
    assert ref is not None
    lines = "413 [___] ,–\n414 [___] ,–\n"
    assert score_forms(ref, lines + "413 7 total claims").score == 1.0
    f = score_forms(ref, lines + "413 7 ,–")
    assert [e.label for e in f.events if e.charged] == ["413"]
