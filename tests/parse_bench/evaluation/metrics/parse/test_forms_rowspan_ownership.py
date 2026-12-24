from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_identical_subrow_choices_use_person_header_even_when_the_stub_spans_rows() -> None:
    labels = ["Applicant — Unpaid work — Always", "Partner — Unpaid work — Always"]
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": label, "value_type": "checkbox", "value": i == 0}
            for i, label in enumerate(labels)
        ]
    )
    assert ref
    md = (
        "<table><tr><th></th><th>Applicant</th><th>Partner</th></tr>"
        '<tr><td rowspan="2">Unpaid work</td><td>[ ] Since</td><td>[ ] Since</td></tr>'
        "<tr><td>[x] Always</td><td>[ ] Always</td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    swapped = md.replace("Applicant</th><th>Partner", "Partner</th><th>Applicant")
    assert {e.item for e in score_forms(ref, swapped).events if e.charged} == {0, 1}
    missing = md.replace("[ ] Always", "Always")
    assert {e.item for e in score_forms(ref, missing).events if e.charged} == {1}
