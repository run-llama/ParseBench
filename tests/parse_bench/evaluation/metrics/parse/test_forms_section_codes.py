"""Section labels can be printed once over several coded fields."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_repeated_code_columns_preserve_blanks_and_do_not_shift_on_deletion() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": ["312", "Income"], "value_type": "text", "value": "1 230,00"},
            {"type": "form_field", "label": "320 — Income", "value_type": "text", "value": None},
        ]
    )
    assert ref
    header = "## 02 Income\n| Code | Gross | Code | Net |\n"
    row = "| 312 | 1 230,00 | 320 | |"
    assert score_forms(ref, header + row).score == 1
    for wrong in (
        "| 312 | | 320 | 1 230,00 |",
        "| 312 | 320 | 1 230,00 |",
        "| 312 | 1 230,00 | 312 | |",
        row + "\n" + row,
    ):
        assert score_forms(ref, header + wrong).score < 1
    assert score_forms(ref, header.replace("Income", "Expenses") + row).score < 1


def test_amounts_and_subfields_follow_unique_codes_even_on_reordered_lines() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"{code} — {title}", "value_type": "text", "value": value}
            for code, title, value in [("323", "Income", "9,99"), ("349-A", "Income", None), ("323.2", "Year", "2005")]
        ]
    )
    assert ref
    md = "## Income\n*Local 349-A:* [___]\n323: 9,99\n323.2 Year: 2005"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("[___]", "6,53")).score < 1
    assert score_forms(ref, md.replace("[___]", "")).score < 1
    assert score_forms(ref, md.replace("2005", "2004")).score < 1
    assert score_forms(ref, md + "\n323: 2,10").score < 1
    assert score_forms(ref, md + "\n## Income\n323: 2,10").score < 1


def test_section_number_cannot_attach_a_different_persons_address() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "04 Name", "value_type": "text", "value": "June"},
            {"type": "form_field", "label": "04 Town", "value_type": "text", "value": "Rome"},
        ]
    )
    assert ref
    md = "## 04 Name and address\nName June\nTown Rome\n## 05 Other\nTown Lima"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("Rome", "Lima").replace("Other\nTown Lima", "Other\nTown Rome")).score < 1
    assert score_forms(ref, md.replace("## 05", "Town Lima\n## 05")).score < 1


def test_cross_reference_before_colon_cannot_steal_a_separately_coded_amount() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"{code} — Revenue", "value_type": "text", "value": value}
            for code, value in [("310", None), ("325", None), ("398", "284 511,00")]
        ]
    )
    assert ref
    md = "## 12 Revenue\nFees: 310 [___]\nCosts: 325 [___]\nTotal except field 325: 398 284 511,00"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("284", "248")).score < 1
    assert score_forms(ref, md.replace("325 [___]", "325 512,00")).score < 1
    assert score_forms(ref, md.replace("398 284", "325 284")).score < 1
