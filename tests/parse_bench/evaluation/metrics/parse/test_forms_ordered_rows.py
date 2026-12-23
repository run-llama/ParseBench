"""Ordered form rows with a single caption and multiple answers."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_ordered_amounts_do_not_borrow_from_neighbors_or_the_total() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"125 Net income — {key}", "value_type": "text", "value": value}
            for key, value in [("column 1", "1 234"), ("column 2", "321"), ("column 3", None), ("total", "1 555")]
        ]
    )
    assert ref
    line = "125 Net income 1 234 + 321 + [___] = 1 555"
    assert score_forms(ref, line).score == 1
    assert score_forms(ref, line.replace("1 234 + 321", "321 + 1 234")).score < 1
    assert score_forms(ref, line.replace("1 555", "1 556")).score < 1
    assert score_forms(ref, line.replace(" + [___]", "")).score < 1
    assert score_forms(ref, line + "\n" + line).score < 1


def test_flat_amount_columns_reject_a_swap_or_missing_placeholder() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"321 Withholding — colonne {i}", "value_type": "text", "value": value}
            for i, value in enumerate(["137", "243", None], 1)
        ]
    )
    assert ref
    assert score_forms(ref, "321 Withholding 137 243 [___]").score == 1
    assert score_forms(ref, "**321 Withholding:** 137 | 243 | [___]").score == 1
    assert score_forms(ref, "**321 Withholding:** 243 | 137 | [___]").score < 1
    assert score_forms(ref, "321 Withholding 243 137 [___]").score < 1
    assert score_forms(ref, "321 Withholding 137 243").score < 1


def test_headerless_grid_requires_the_entire_repeated_column_sequence() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": label, "value_type": "text", "value": value}
            for first, second in [("300", "31"), ("121", None), (None, None)]
            for label, value in [("350 Paid", first), ("351 Refund", second)]
        ]
    )
    assert ref
    grid = "## 350 Paid wages\n| | | | |\n| 350 Paid | 300 | 121 | |\n| 351 Refund | 31 | | |"
    assert score_forms(ref, grid).score == 1
    assert score_forms(ref, grid.replace("300 | 121", "121 | 300")).score < 1
    assert score_forms(ref, grid.replace("31 | |", "31 |")).score < 1
    assert score_forms(ref, grid + "\n\n" + grid).score < 1


def test_named_grid_follows_column_header_and_numbered_section() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"352 Employer 2 — Amount — Pay {i}", "value_type": "text", "value": value}
            for i, value in enumerate(["71", "48"], 1)
        ]
    )
    assert ref
    grid = "## 35 Employer 2\n| | Pay 2 | Pay 1 |\n| 352 Amount | 48 | 71 |"
    assert score_forms(ref, grid).score == 1
    assert score_forms(ref, grid.replace("Employer 2", "Employer 1")).score < 1
    assert score_forms(ref, grid.replace("Pay 2", "Pay 1")).score < 1
    assert score_forms(ref, grid.replace("48 | 71", "71 | 48")).score < 1
