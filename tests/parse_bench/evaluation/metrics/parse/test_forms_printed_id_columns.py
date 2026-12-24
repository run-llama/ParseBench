"""Printed amount codes on grid continuations and beside row-spanning cells."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_repeated_code_pairs_after_section_heading_keep_their_own_zero() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"{code} — Net income", "value_type": "text", "value": value}
            for code, value in [("381", "0,00"), ("382", None), ("385", "41,00"), ("386", None)]
        ]
    )
    assert ref
    sheet = "## 09 Net income\n\n| Local | 381 | 0,00 | 382 | |\n| Foreign | 385 | 41,00 | 386 | |"
    assert score_forms(ref, sheet).score == 1
    assert score_forms(ref, sheet.replace("0,00", "")).score < 1
    assert score_forms(ref, sheet.replace("0,00 | 382 | |", " | 382 | 0,00 |")).score < 1
    assert score_forms(ref, sheet + "\n| Copy | 381 | 44,00 | 382 | |").score < 1


def test_spanned_stub_does_not_displace_the_code_or_borrow_another_rows_zero() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": caption, "value_type": "text", "value": value}
            for caption, value in [
                ("771 Paid fees", "0,00"),
                ("772 Tax withheld", "0,00"),
                ("773 Paid interest", "24,00"),
            ]
        ]
    )
    assert ref
    sheet = (
        '<table><tr><td></td><td rowspan="2">Totals</td><td>Paid fees</td><td>771</td><td>0,00</td></tr>'
        "<tr><td>Tax withheld</td><td>772</td><td>0,00</td></tr>"
        "<tr><td>Paid interest</td><td>773</td><td>24,00</td></tr></table>"
    )
    assert score_forms(ref, sheet).score == 1
    assert score_forms(ref, sheet.replace("0,00", "46,00", 1)).score < 1
    assert score_forms(ref, sheet.replace("24,00", "0,00")).score < 1
