"""Printed money suffixes and box IDs must stay outside the answer."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_numbered_amounts_need_their_caption_or_exact_column_heading() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "11 Travel cost", "value_type": "text", "value": "4500"},
            {"type": "form_field", "label": "12 Office cost", "value_type": "text", "value": "350"},
            {
                "type": "form_field",
                "label": "21 Taxable share — Travel cost (box 11)",
                "value_type": "text",
                "value": None,
            },
            {
                "type": "form_field",
                "label": "22 Taxable share — Office cost (box 12)",
                "value_type": "text",
                "value": "25",
            },
        ]
    )
    assert ref
    md = "11 Travel cost £ 4500 • 00\n12 Office cost £ 350 • 00\n### Taxable share\n21 £ • 00 [___]\n22 £ 25 • 00"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("4500", "-4500")).score < 1
    assert score_forms(ref, md.replace("• 00 [___]", "0 • 00")).score < 1
    assert score_forms(ref, md.replace("21 £ • 00 [___]\n22 £ 25", "21 £ 25 • 00\n22 £ [___]")).score < 1
    assert score_forms(ref, md.replace("Taxable", "Other")).score < 1
    assert score_forms(ref, md.replace("22 £ 25", "22 £ [___]")).score < 1
    assert score_forms(ref, md + "\n11 Travel cost £ 4501 • 00").score < 1


def test_trailing_box_number_cannot_hide_a_duplicate_or_wrong_contact() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "2.1 Telephone number", "value_type": "text", "value": "123 456"},
            {"type": "form_field", "label": "2.2 Other number", "value_type": "text", "value": None},
        ]
    )
    assert ref
    md = "Telephone number 2.1 123 456\nOther number 2.2 [___] [___]"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("123", "321")).score < 1
    assert score_forms(ref, md.replace("2.1", "2.2")).score < 1
    assert score_forms(ref, md.replace("[___] [___]", "[___] 1")).score < 1
    assert score_forms(ref, md + "\n2.1 Telephone number: 654 321").score < 1


def test_box_formula_requires_an_independent_answer() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "4.6 Net income", "value_type": "text", "value": "660"}]
    )
    assert ref
    md = "Net income 4.6 £ box 4.2 minus (boxes 4.3 + 4.4) 660"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("660", "661")).score < 1
    assert score_forms(ref, md.removesuffix(" 660")).score < 1
    assert score_forms(ref, md.replace("4.6", "4.7")).score < 1
