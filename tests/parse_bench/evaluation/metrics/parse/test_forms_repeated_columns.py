"""Printed row numbers and owner names disambiguate repeated slots."""

from typing import Any

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def _field(label: str, value: str = "") -> dict[str, Any]:
    return {"type": "form_field", "label": label, "value_type": "text", "value": value}


def test_letter_suffix_keeps_neighbouring_numbered_columns_separate() -> None:
    ref = reference_from_rules([_field("AA5 col. 8A — Option", "1"), _field("AA6 col. 8A — Option")])
    assert ref is not None
    md = "| | 8 Option | 8A Option |\n|---|---|---|\n| AA5 | 2 | 1 |\n| AA6 | 3 | |"
    assert score_forms(ref, md).score == 1.0
    assert score_forms(ref, md.replace("2 | 1", "1 | 2")).score < 1
    assert score_forms(ref, md.replace("3 | |", "3 | 1 |")).score < 1


def test_numbered_amounts_do_not_cross_repeated_captions() -> None:
    ref = reference_from_rules([_field("AA5 col. 2 — Costs — Amount", "743"), _field("AA6 col. 2 — Costs — Amount")])
    assert ref is not None
    md = "**AA5** Costs\nCode 1: 43\n2: 743 ,00\n\n**AA6** Costs\nCode 1: [___]\n2: [___] ,00"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("2: 743", "2: 813")).score < 1
    assert score_forms(ref, md.replace("2: 743", "AA7 Costs:\n2: 743")).score < 1
    assert score_forms(ref, md.replace("2: [___]", "2: 743")).score < 1
    assert score_forms(ref, md.replace("2: 743", "2: 321 ,00\n2: 743")).score < 1


def test_date_parts_follow_explicit_owner_even_when_reordered() -> None:
    ref = reference_from_rules(
        [
            _field(f"Start date — {owner} ({unit})", value)
            for owner, date in [("Member", "23/09/2011"), ("Other member", "15/02/2018")]
            for unit, value in zip(("DD", "MM", "YYYY"), date.split("/"), strict=True)
        ]
    )
    assert ref is not None
    md = "Enter Start date (DD/MM/YYYY)\nOther member: 15/02/2018\nMember: 23/09/2011"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("2018", "2011")).score < 1
    assert score_forms(ref, md.replace("Other member:", "Member:")).score < 1


def test_only_complete_continuation_lines_prove_blanks() -> None:
    title = "Enter current postal address"
    ref = reference_from_rules(
        [_field(title), _field("Current postal address (line 2)"), _field("Current postal address (line 3)")]
    )
    assert ref is not None
    md = title + ": [___]\n[___]\n[___]"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.rsplit("\n", 1)[0]).score < 1
    assert score_forms(ref, md.rsplit("\n", 1)[0] + "\nBerlin").score < 1
