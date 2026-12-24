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
    assert not charged("[x] Active\n2 Reason code [___]\n[ ] Withdrawn")
    assert charged("[x] Active\n[___] 2 Reason code\n[ ] Withdrawn") == {"Reason code"}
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


def test_misspelled_next_column_is_a_caption_error_not_an_entered_code() -> None:
    rules = [
        {"type": "form_field", "label": "Reason code", "id": "reason", "value": ""},
        {"type": "form_field", "label": "Temporary work status", "value_type": "checkbox", "value": False},
    ]
    ref = reference_from_rules(rules, locations={"reason": {"code_entry": True}})
    assert ref

    def severity(t: str) -> set[str]:
        return {e.cls for e in score_forms(ref, t).events if e.item == 0 and e.charged}

    md = "<table><tr><th>Reason code</th><th>Temprry work status</th></tr></table>"
    assert severity(md) == {"minor"}
    for answer in ("3", "[x]", "99"):
        assert "critical" in severity(md.replace("Reason code", f"Reason code {answer}"))
    assert "critical" in severity("Reason code: Temprry")


def test_misread_citation_cannot_hide_a_changed_reference_or_extra_digit() -> None:
    rules = [
        {"type": "form_field", "label": "Correction status", "id": "reason", "value": ""},
        {
            "type": "form_field",
            "label": "Correction status (article 2, DPR 311/44)",
            "value_type": "checkbox",
            "value": False,
        },
    ]
    ref = reference_from_rules(rules, locations={"reason": {"code_entry": True}})
    assert ref

    def severity(t: str) -> set[str]:
        md = f"Correction status {t}"
        return {e.cls for e in score_forms(ref, md).events if e.item == 0 and e.charged}

    assert severity("DRK 311/44") == {"minor"}
    assert severity("DRK 711/44") == {"critical"}
    assert severity("DRK 311/44 9") == {"critical"}
