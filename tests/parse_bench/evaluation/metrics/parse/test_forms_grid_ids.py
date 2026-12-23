"""A named column and row code establish ownership, even with repeated captions."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_repeated_stub_caption_cannot_borrow_from_another_code_or_header() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"{code} col. {col} — Stock — {name}", "value_type": "text", "value": value}
            for code, col, name, value in [("AA2", 1, "Opening", ""), ("AA2", 2, "Closing", "483")]
        ]
    )
    assert ref
    md = "| | 1 Opening | 2 Closing |\n| AA1 Stock | 483 | 483 |\n| AA2 Stock | [___] ,00 | 483 |"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("[___] ,00 | 483", "483 | [___] ,00")).score < 1
    assert score_forms(ref, md + "\n| AA2 Stock | [___] | 120 |").score < 1
    assert score_forms(ref, md.replace("2 Closing", "3 Closing")).score < 1


def test_rowspan_category_and_printed_blank_id_cannot_hide_actual_number() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "AA2 col. 1 — Current Stock — Opening", "value_type": "text", "value": ""}]
    )
    assert ref
    md = (
        "<table><tr><th></th><th></th><th></th><th>Opening</th></tr>"
        '<tr><td>AA1</td><td rowspan="2">Current</td><td>Cash</td><td>[___]</td></tr>'
        "<tr><td>AA2</td><td>Stock</td><td>1 [___] ,00</td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("1 [___] ,00", "1,00")).score < 1


def test_single_named_blank_row_is_not_missing_but_a_number_after_cents_is_an_answer() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "AA2 col. 4 — Stock — Closing", "value_type": "text", "value": ""}]
    )
    assert ref
    assert score_forms(ref, "AA2 Stock ,00 [___]").score == 1
    assert score_forms(ref, "AA2 Stock ,00 472").score < 1


def test_rowspan_uses_the_printed_slot_number_within_each_header() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"AB4 col. {col} — Balance — Closing", "value_type": "text", "value": None}
            for col in (2, 4)
        ]
    )
    assert ref
    md = (
        "<table><tr><th></th><th></th><th>Opening</th><th>Closing</th></tr>"
        '<tr><td rowspan="2">AB4</td><td rowspan="2">Balance</td><td>1 [___]</td><td>2 [___]</td></tr>'
        "<tr><td>3 [___]</td><td>4 [___]</td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    assert [e.item for e in score_forms(ref, md.replace("4 [___]", "4 297")).events if e.charged] == [1]
    assert score_forms(ref, md.replace("4 [___]", "2 [___]")).score < 1
    assert score_forms(ref, md.replace("Closing", "Total")).score < 1


def test_header_over_separate_amount_and_cents_does_not_move_the_answer_to_cents() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "AA2 col. 1 — Stock — Opening", "value_type": "text", "value": "420"}]
    )
    assert ref
    md = "| | | 1 | Opening |\n| AA2 | Stock | 420 | ,00 |"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("420", "120")).score < 1
    assert score_forms(ref, md.replace(",00", ",35")).score < 1


def test_repeated_printed_cents_are_blank_but_decimal_amounts_are_not() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "AA2 col. 1 — Stock — Opening", "value_type": "text", "value": None}]
    )
    assert ref
    md = "| | | Opening | Closing |\n| AA2 | Stock | ,00 ,00 | |"
    assert score_forms(ref, md).score == 1
    for amount in ("1,00", ",00 1,00", "1,00 ,00", ",00 ,25"):
        assert score_forms(ref, md.replace(",00 ,00", amount)).score < 1
