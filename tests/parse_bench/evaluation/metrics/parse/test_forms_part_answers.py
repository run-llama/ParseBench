"""Printed part and question IDs bind continuation lines to their owner."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_repeated_name_fields_keep_their_own_question_after_a_subheading() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"Part {owner}. 5. {label}", "value_type": "text", "value": value}
            for owner, name in [(1, "Jean"), (2, "Tina")]
            for label, value in [("Given Name (First Name)", name), ("Middle Name", None)]
        ]
    )
    assert ref
    md = "\n".join(
        f"## Part {owner}. Family\n**5.** Parent's Legal Name\nGiven Name (First Name): {name}\n"
        "Middle Name (if applicable): [___]"
        for owner, name in [(1, "Jean"), (2, "Tina")]
    )
    assert score_forms(ref, md).score == 1
    swapped = md.replace("Jean", "Tim").replace("Tina", "Jean").replace("Tim", "Tina")
    assert {e.item for e in score_forms(ref, swapped).events if e.charged} == {0, 2}
    assert score_forms(ref, md.replace("[___]", "Smith", 1)).score < 1
    assert score_forms(ref, md + "\nGiven Name (First Name): Anne").score < 1


def test_wrapped_status_options_keep_their_marks_when_reordered() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"Part 2. 1. {name}", "value_type": "checkbox", "value": i == 1}
            for i, name in enumerate(["Marital status — Single, Never Married", "Married", "Divorced", "Widowed"])
        ]
    )
    assert ref
    md = (
        "## Part 2. History\n**1.** What is your marital status?\n"
        "[ ] Divorced [ ] Widowed\n[x] Married [ ] Single, Never Married"
    )
    assert score_forms(ref, md).score == 1
    swapped = md.replace("[x] Married [ ]", "[ ] Married [x]")
    assert {e.item for e in score_forms(ref, swapped).events if e.charged} == {0, 1}
    assert score_forms(ref, md.replace("Widowed", "Married")).score < 1


def test_conditional_statement_uses_mark_after_dotted_question_id() -> None:
    caption = "My old card was issued but never received"
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": f"Part 3. 4.a. (Conditional) {caption}",
                "value_type": "checkbox",
                "value": False,
            }
        ]
    )
    assert ref
    md = f"## Part 3. Request\n**Section B.** Conditional residents\n**4.a.** [ ] {caption}."
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("[ ]", "[x]")).score < 1
    assert score_forms(ref, md.replace("4.a.", "4.b.")).score < 1
