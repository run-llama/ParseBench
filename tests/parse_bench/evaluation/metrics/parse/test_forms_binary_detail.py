from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_full_width_question_owns_one_detail_beside_the_two_options() -> None:
    rules = [
        {"type": "form_field", "label": ["Have you registered?", "No"], "value_type": "checkbox", "value": False},
        {"type": "form_field", "label": ["Have you registered?", "Yes"], "value_type": "checkbox", "value": True},
        {"type": "form_field", "label": "With which office?", "value": "Bay Street"},
    ]
    ref = reference_from_rules(rules)
    assert ref
    md = (
        '<table><tr><td colspan="3">5. Have you registered? With which office?</td></tr>'
        "<tr><td>[ ] No</td><td>[x] Yes</td><td>Bay Street</td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    for value in ("Other", "", "Bay Street 78", "Bay Street</td><td>Other"):
        assert score_forms(ref, md.replace("Bay Street", value)).score < 1
    assert score_forms(ref, md.replace("Bay Street", "Other") + md).score < 1
    # Removing a mark does not remove a separate office answer.
    missing = md.replace("[x] Yes", "Yes")
    assert {e.item for e in score_forms(ref, missing).events if e.charged} == {2}
    assert {e.item for e in score_forms(ref, missing.replace("Bay Street", "West")).events if e.charged} == {2, 3}
