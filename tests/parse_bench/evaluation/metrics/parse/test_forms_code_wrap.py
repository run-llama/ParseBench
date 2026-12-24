from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_wrapped_model_number_cannot_hide_a_departure_code_or_swallow_a_checkbox() -> None:
    rules = [
        {"type": "form_field", "label": ["Status", "Additional form 420"], "value_type": "checkbox", "value": False},
        {"type": "form_field", "label": ["Status", "Departure code"], "id": "code", "value": ""},
    ]
    ref = reference_from_rules(rules, locations={"code": {"code_entry": True}})
    assert ref
    md = "<table><tr><th>Status</th><th>Additional form [ ]</th><th>420 Departure code [ ]</th></tr></table>"

    def charged(text: str) -> set[str]:
        return {e.label for e in score_forms(ref, text).events if e.charged}

    assert not charged(md)
    assert charged(md.replace("form [ ]", "form [x]")) == {"Additional form 420"}
    for answer in (
        "1 Departure code [ ]",
        "420 Departure code [x]",
        "420 Departure code 3",
        "420 Departure code [ ] 7",
    ):
        assert charged(md.replace("420 Departure code [ ]", answer)) == {"Departure code"}
    assert "Departure code" in charged(md.replace("form [ ]", "form 420 [ ]"))
