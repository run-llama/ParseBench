"""Printed row IDs and labelled answer columns survive changes of presentation."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_lettered_owners_keep_zero_and_amount_separate() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"12({tag}) Expenses — {owner}", "value_type": "text", "value": value}
            for tag, owner, value in [("a", "Direct", "0"), ("b", "Indirect", "340")]
        ]
    )
    assert ref
    header = "(a) Direct costs (b) Indirect costs\n"
    row = "12 Expenses (a) 0 (b) 340"
    assert score_forms(ref, header + row).score == 1
    assert score_forms(ref, header + "12 Expenses (b) 340 (a) 0").score == 1
    for wrong in ("(a) 340 (b) 0", "(a) 0 (a) 340", "(b) 340", "(a) [___] (b) 340"):
        assert score_forms(ref, header + "12 Expenses " + wrong).score < 1
    assert score_forms(ref, header + row + "\n" + row.replace("340", "760")).score < 1
    assert score_forms(ref, header.replace("Direct", "Indirect") + row).score < 1


def test_legend_marks_stay_with_their_own_row_and_column() -> None:
    rows = [
        {"type": "form_field", "label": f"Family row {n} — {key}", "value_type": kind, "value": value}
        for n, key, kind, value in [
            (1, "B Buyer", "checkbox", True),
            (2, "B Buyer", "checkbox", False),
            (1, "5 Months", "text", "12"),
            (2, "5 Months", "text", None),
        ]
    ]
    ref = reference_from_rules(rows)
    assert ref
    md = "## Family\nB = Buyer\nS = Seller\n\n| | Type | Months |\n| 1 | [x] B | 5 12 |\n| 2 | [ ] B | |"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("[x]", "[ ]")).score < 1
    assert score_forms(ref, md.replace("5 12", "5 11")).score < 1
    assert score_forms(ref, md.replace("B | |", "B | 88 |")).score < 1
    assert score_forms(ref, md.replace("| 2 |", "| 1 |")).score < 1


def test_empty_checkbox_slot_must_have_a_mark_for_credit() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "AA2 col. 1 — Exempt", "value_type": "checkbox", "value": False}]
    )
    assert ref
    md = "| | 1 Exempt | 2 Paid |\n| AA1 | [ ] | [ ] |\n| AA2 | [ ] | [x] |"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("AA2 | [ ]", "AA2 | [x]")).score < 1
    assert score_forms(ref, md.replace("AA2 | [ ]", "AA2 | ")).score < 1


def test_legend_above_an_unrelated_grid_does_not_erase_a_later_caption() -> None:
    label = "Family row 1 — 5 Months"
    ref = reference_from_rules([{"type": "form_field", "label": label, "value_type": "text", "value": "12"}])
    assert ref
    md = f"## Family\nB = Buyer\nS = Seller\n\n| | Project |\n| 1 | Blue |\n\n{label}: 12"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace(": 12", ": 21")).score < 1
