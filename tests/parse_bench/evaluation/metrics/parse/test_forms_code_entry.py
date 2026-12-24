"""One-character code inputs can be rendered like checkboxes."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_a_mark_inside_a_blank_code_entry_cannot_fill_a_neighboring_option() -> None:
    rules = [
        {"type": "form_field", "label": "Active", "value_type": "checkbox", "value": True},
        {"type": "form_field", "label": "Reason code", "id": "reason", "value": ""},
        {"type": "form_field", "label": "Withdrawn", "value_type": "checkbox", "value": False},
    ]
    ref = reference_from_rules(rules, locations={"reason": {"code_entry": True}})
    assert ref

    def charged(text: str) -> set[str]:
        return {e.label for e in score_forms(ref, text).events if e.charged}

    for line in ("Reason code [___]", "[ ] Reason code", "Reason code [ ]"):
        assert not charged(f"[x] Active\n{line}\n[ ] Withdrawn")
        assert charged(f"[ ] Active\n{line}\n[x] Withdrawn") == {"Active", "Withdrawn"}
        assert charged(f"[x] Active\n{line}\nWithdrawn") == {"Withdrawn"}
    for mark in ("[x]", "☑", "X", "99", "00", "[ ] 9", "[ ] [x]", "[x] [x]", "[x] 99", "99 [x]"):
        assert charged(f"[x] Active\nReason code: {mark}\n[ ] Withdrawn") == {"Reason code"}
    assert charged("[x] Active\n[x] Reason code\n[ ] Withdrawn") == {"Reason code"}
    assert not charged("[x] Active Reason code: [___] [ ] Withdrawn")
    assert not charged("[x] Active\n1. Reason code [___]\n[ ] Withdrawn")
    assert charged("[x] Active\n\nReason code\n[ ]\n\nWithdrawn") == {"Withdrawn"}
    assert charged("[x] Active\nReason code [ ]\n[ ] Withdrawn\nReason code [x]") == {"Reason code"}


def test_marks_under_code_headings_stay_in_their_column_or_delimited_paragraph() -> None:
    rules = [
        {"type": "form_field", "label": "Reason code", "id": "reason", "value": ""},
        {"type": "form_field", "label": "Office code", "id": "office", "value": ""},
    ]
    ref = reference_from_rules(rules, locations={key: {"code_entry": True} for key in ("reason", "office")})
    assert ref
    for output in (
        "| Reason code | Office code |\n|---|---|\n| [ ] | [x] |",
        "| Reason code | [ ] | Office code | [x] |",
        "Reason code\n[ ]\n\nOffice code\n[x]",
    ):
        result = score_forms(ref, output)
        assert {e.label for e in result.events if e.charged} == {"Office code"}
        assert score_forms(ref, output.replace("[x]", "[ ]")).score == 1
        duplicate = score_forms(ref, output.replace("[x]", "[x] 99"))
        assert {e.label for e in duplicate.events if e.charged} == {"Office code"}
        flipped = output.replace("[ ]", "☑").replace("[x]", "[___]")
        assert {e.label for e in score_forms(ref, flipped).events if e.charged} == {"Reason code"}
