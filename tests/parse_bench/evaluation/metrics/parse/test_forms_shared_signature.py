"""Distinct responses sharing a signature or date caption."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_collective_signature_requires_the_mark_below_place_and_date() -> None:
    heading = "Signature of applicant or applicants"
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": [heading, "At"], "value_type": "text", "value": ""},
            {"type": "form_field", "label": [heading, "On"], "value_type": "text", "value": ""},
            {"type": "form_field", "label": heading, "value_type": "signature", "value": False},
        ]
    )
    assert ref
    md = f"## {heading}\nAt [___]\nOn [___]\n"
    assert score_forms(ref, md + "[___]").score == 1
    assert score_forms(ref, md).score < 1
    for sign in ["[signed]", "[signature: Pat Green]"]:
        for value in (sign, "[___]\n" + sign):
            result = score_forms(ref, md + value)
            assert any(e.charged and e.kind == "signature invented" for e in result.events)
    assert score_forms(ref, md + "[___]\nWitness\n[signed]").score == 1
    result = score_forms(ref, md.replace("At [___]", "At Berlin") + "[___]")
    assert {e.label for e in result.events if e.charged} == {"At"}


def test_separate_signature_line_is_not_a_second_date_but_conflicting_dates_still_count() -> None:
    label = "9 Date and signature of applicant"
    rules = [{"type": "form_field", "label": label, "id": "date", "value": "02.04.2025"}]
    ref = reference_from_rules(rules, locations={"date": {"shared_signature": True}})
    plain = reference_from_rules(rules)
    assert ref and plain
    first = f"{label}: 02.04.2025"
    second = f"{label}: [signature: Alex Doe]"
    md = first + "\n" + second
    assert score_forms(ref, md).score == 1
    assert score_forms(plain, md).score < 1
    assert score_forms(ref, label + "\n02.04.2025 [signature: Alex Doe]").score == 1
    for wrong in (
        second,
        md.replace("02.04.2025", "03.04.2025"),
        md.replace("[signature: Alex Doe]", "03.04.2025"),
        md.replace("Alex Doe", "03.04.2025"),
        md + " 03.04.2025",
    ):
        assert score_forms(ref, wrong).score < 1


def test_date_under_joint_caption_keeps_all_numbers_and_rejects_conflicting_copies() -> None:
    label = "9 Date, signature of applicant"
    rules = [{"type": "form_field", "label": label, "id": "date", "value": "02.04.2025"}]
    ref = reference_from_rules(rules, locations={"date": {"shared_signature": True}})
    plain = reference_from_rules(rules)
    assert ref and plain
    first = f"{label}\n02.04.2025 Alex Doe"
    assert score_forms(ref, first).score == 1
    assert score_forms(plain, first).score < 1
    assert score_forms(ref, f"{label}: 02.04.2025 — Alex Doe").score == 1
    for wrong in (
        first.replace("02.", "03."),
        first.replace("02.04.2025", ""),
        first + " 3",
        first + " 03.04.2025",
        first.replace("Alex Doe", "[signature: 03.04.2025]"),
        first + f"\n{label}: 03.04.2025 Alex Doe",
        first + "\nDate, signature of applicant: 03.04.2025 Alex Doe",
        first.removeprefix("9 ") + f"\n{label}: 03.04.2025",
    ):
        assert score_forms(ref, wrong).score < 1
