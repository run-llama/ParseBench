"""Printed owners must determine checkbox states before scoring them."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def errors(md: str, labels: list[str]) -> dict[int, str]:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": label, "value_type": "checkbox", "value": i == 1}
            for i, label in enumerate(labels)
        ]
    )
    assert ref is not None
    return {e.item: e.kind for e in score_forms(ref, md).events if e.charged}


def test_repeated_option_groups_follow_their_own_heading() -> None:
    labels = [f"{person} — Plan {code}" for person in ("First applicant", "Second applicant") for code in ("A", "B")]
    md = (
        "## Details of second applicant\nPlan (select one): A [ ] B [ ]\n"
        "## First applicant\nPlan (select one): B [x] A [ ]"
    )
    assert not errors(md, labels)
    assert errors(md.replace("B [x] A [ ]", "B [ ] A [x]"), labels) == {0: "box state flipped", 1: "box state flipped"}
    assert 1 in errors(md.replace("B [x] A [ ]", "A [ ]"), labels)
    assert 1 in errors(md + "\nPlan (select one): B [ ] A [x]", labels)
    assert 1 in errors(md.replace("## First applicant", "## Third applicant"), labels)


def test_printed_box_column_distinguishes_explicit_checks_from_generic_blanks() -> None:
    labels = ["701 — Rate option", "702 — Rate option", "703 — Rate option"]
    md = "| Description | Mark with X |\n| One | 703 [ ] |\n| Two | 701 [ ] |\n| Three | 702 [x] |"
    assert not errors(md, labels)
    assert errors(md.replace("701 [ ]", "701 [x]"), labels) == {0: "box state flipped"}
    assert 0 in errors(md.replace("701 [ ]", "701 [___]"), labels)
    assert 1 in errors(md.replace("702 [x]", "702"), labels)
    assert 1 in errors(md + "\n| Other | 702 [ ] |", labels)
