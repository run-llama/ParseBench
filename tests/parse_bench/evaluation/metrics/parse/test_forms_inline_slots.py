"""Printed field labels that delimit individual blanks."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_emphasized_trailing_id_must_match_and_preserve_the_amount() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "73 Loans at year end", "value_type": "text", "value": None}]
    )
    assert ref
    output = "**Loans at year end 73** [___]"
    assert score_forms(ref, output).score == 1
    assert score_forms(ref, output.replace("73", "72")).score < 1
    wrong = output.replace("[___]", "400")
    assert any(e.kind == "invented value" and e.got == "400" for e in score_forms(ref, wrong).events)
    assert score_forms(ref, output + "\n" + wrong).score < 1
    assert score_forms(ref, output + "\n73 Loans at year end: 400").score < 1


def test_inline_date_parts_need_individual_slots_and_follow_unit_labels() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"12. From: {unit}", "value_type": "text", "value": None}
            for unit in ["YYYY", "MM", "DD"]
        ]
    )
    assert ref
    line = "**12. From:** DD [___] MM [___] YYYY [___]"
    assert score_forms(ref, line).score == 1
    wrong = score_forms(ref, line.replace("DD [___]", "DD 26"))
    assert any(e.item == 2 and e.kind == "invented value" for e in wrong.events)
    assert score_forms(ref, line.replace("MM", "DD")).score < 1
    assert score_forms(ref, line.replace("DD [___] ", "")).score < 1
    assert score_forms(ref, "12. From: YYYY MM DD [___]").score < 1
