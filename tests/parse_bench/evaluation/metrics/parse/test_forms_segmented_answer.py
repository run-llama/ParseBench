"""Captions with one answer split across physically separate slots."""

import pytest

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


@pytest.mark.parametrize(
    "layout",
    [
        "Contact email\n\ndesk\n\n@\n\nexample.org",
        "| Contact email | desk | @ | example.org |",
        "<table><tr><td colspan='2'>Contact email</td></tr><tr><td>desk</td><td>@ example.org</td></tr></table>",
    ],
)
def test_split_email_keeps_both_halves_with_its_caption(layout: str) -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "Contact email", "value_type": "text", "value": "desk@example.org"}]
    )
    assert ref
    assert score_forms(ref, layout).score == 1
    for wrong in ("", "elsewhere.org"):
        assert score_forms(ref, layout.replace("example.org", wrong)).score < 1
    assert score_forms(ref, layout.replace("desk", "unknown")).score < 1


def test_repeated_id_captions_keep_their_own_final_digit_groups() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": [owner, "Policy number"], "value_type": "text", "value": number}
            for owner, number in [("Payer", "1234567890"), ("Recipient", "2345678901")]
        ]
    )
    assert ref
    md = "## Payer\n| Policy number | 1 2 3 4 5 6 7 8 | 90 |\n## Recipient\n| Policy number | 2 3 4 5 6 7 8 9 | 0 1 |"
    assert score_forms(ref, md).score == 1
    swapped = md.replace("90", "01").replace("0 1", "9 0")
    assert len({e.item for e in score_forms(ref, swapped).events if e.charged}) == 2
    assert score_forms(ref, md.replace("90", "")).score < 1
    assert score_forms(ref, md.replace("90", "90 | 91")).score < 1
    assert score_forms(ref, md.replace("90", "[___] | 90")).score < 1


def test_one_digit_per_cell_requires_a_complete_row() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "Policy number", "value_type": "text", "value": "0234567891"}]
    )
    assert ref
    md = "| Policy number | 0 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 1 |"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace(" 5 ", " 7 ")).score < 1
    assert score_forms(ref, md.replace(" 5 ", " ")).score < 1
    assert score_forms(ref, md + " 2 |").score < 1
