from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def _charged(md: str) -> set[str]:
    labels = [["Eligible for rebate", f"R{n} tick (Member {n})"] for n in range(1, 4)]
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": lab, "value_type": "checkbox", "value": n == 1}
            for n, lab in enumerate(labels)
        ]
    )
    assert ref is not None
    return {e.label.split(" (")[0] for e in score_forms(ref, md).events if e.charged}


def test_expanded_code_needs_its_own_row_column_and_mark() -> None:
    md = (
        "R3 Eligible for rebate (Member 3): [ ] tick\n"
        "R2 Eligible for rebate (Member 2): [x] tick\n"
        "R1 Eligible for rebate (Member 1): [ ] tick"
    )
    assert not _charged(md)
    assert not _charged(
        "R1 Eligible for rebate tick [ ]\nR2 Eligible for rebate tick [x]\nR3 Eligible for rebate tick [ ]"
    )
    assert _charged(md.replace("[x]", "[ ]")) == {"R2 tick"}
    assert "R2 tick" in _charged(md.replace("Member 2", "Member 3"))
    assert "R2 tick" in _charged(md.replace("R2", "R1"))
    assert "R2 tick" in _charged(md.replace("[x]", ""))
    assert "R2 tick" in _charged(md + "\nR2 Eligible for rebate (Member 2): [ ] tick")


def test_missing_final_tick_does_not_shift_previous_answers_right() -> None:
    md = "Eligible for rebate R1 tick [ ] R2 tick [x] R3 tick"
    assert _charged(md) == {"R3 tick"}
    assert not _charged(md + " [ ]")
    assert _charged(md + " [x]") == {"R3 tick"}
