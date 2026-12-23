"""Printed masks and labelled date components must not hide a changed answer."""

import pytest

from parse_bench.evaluation.metrics.parse.forms_v2 import Item, Reference, score_forms


@pytest.mark.parametrize(
    ("expected", "mask", "answer", "wrong"),
    [
        ("2023-08", "(YYYY-MM)", "2023-08", "2023-09"),
        ("2024-01-03", "YYYY-MM-DD", "2024-01-03", "2024-03-01"),
        ("03/06/2022", "DD/MM/YYYY", "03/06/2022", "06/03/2022"),
        ("04092021", "(D D M M Y Y Y Y)", "04092021", "09042021"),
        ("20020514", "Year Month Day", "2002 05 14", "2002 05 15"),
    ],
)
def test_leading_date_mask_preserves_the_answer_and_order(expected: str, mask: str, answer: str, wrong: str) -> None:
    ref = Reference(
        [Item("text", "When did you visit this care provider for the first time?", value=expected)], [], "rules"
    )
    line = f"When did you visit this care provider for the first time? {mask} "
    assert score_forms(ref, line + answer).score == 1
    assert score_forms(ref, line + wrong).score < 1
    assert score_forms(ref, line + answer + " 20").score < 1
    assert score_forms(ref, line + "[___]").score < 1


def test_compact_date_needs_all_three_correct_unit_lines() -> None:
    ref = Reference([Item("text", "Date of birth", value="12031990")], [], "rules")
    lines = "Date of birth\nDay: 12\nMonth: 03\nYear: 1990"
    assert score_forms(ref, lines).score == 1
    assert score_forms(ref, lines.replace("12", "03").replace("Month: 03", "Month: 12")).score < 1
    assert score_forms(ref, lines.replace("Month: 03\n", "")).score < 1


def test_separate_blank_dated_parts_belong_to_their_own_caption() -> None:
    ref = Reference(
        [
            Item("text", f"{owner} — {unit}")
            for owner in ("Registered", "Partner registered")
            for unit in ("MM", "DD", "YYYY")
        ],
        [],
        "rules",
    )
    line = " MM [___] / DD [___] / YYYY [___]"
    text = "Registered" + line + "\nPartner" + line
    assert score_forms(ref, text).score == 1
    assert {
        e.item for e in score_forms(ref, text.replace("Partner MM [___]", "Partner MM 12")).events if e.charged
    } == {3}
    assert score_forms(ref, text.replace("Partner", "Registered")).score < 1
    assert score_forms(ref, text.replace(" / DD [___]", "")).score < 1


def test_day_slot_does_not_grant_credit_for_a_full_date_with_a_wrong_year() -> None:
    parts = "Date of birth\n*D D* 16\n*M M* 11\n*Y Y Y Y* 2024"
    for value in ("16", "16112024"):
        ref = Reference([Item("text", "Date of birth", value=value)], [], "rules")
        assert score_forms(ref, parts).score == 1
        assert score_forms(ref, parts.replace("16", "15")).score < 1
        if len(value) == 8:
            assert score_forms(ref, parts.replace("2024", "2023")).score < 1


def test_interleaved_unit_labels_do_not_mask_wrong_month() -> None:
    ref = Reference([Item("text", "Date", value="29 04 2026")], [], "rules")
    line = "**Date** DD: 29 MM: 04 YYYY: 2026"
    assert score_forms(ref, line).score == 1
    assert score_forms(ref, line.replace("04", "05")).score < 1


def test_explicit_blank_date_cannot_be_charged_as_an_omission() -> None:
    ref = Reference([Item("text", "Date")], [], "rules")
    line = "Date: DD: [___] / MM: [___] / YYYY: [___]"
    assert score_forms(ref, line).score == 1
    assert score_forms(ref, line.replace("MM: [___]", "MM: 12")).score < 1


def test_repeated_flat_date_captions_keep_their_own_mask_and_digits() -> None:
    ref = Reference(
        [
            Item("text", owner + label, value=value)
            for owner, day in [("", "04"), ("Agent — ", "05")]
            for label, value in [
                ("Date (month / day / year) — month", "03"),
                ("Date — day", day),
                ("Date — year", "2024"),
            ]
        ],
        [],
        "rules",
    )
    md = "Date (month / day / year) 03/04/2024\nAgent\nDate (month / day / year) 03/05/2024"
    assert score_forms(ref, md).score == 1
    for wrong in ("05/03/2024", "03/04/2024", "03/05", "03/05/2024 9"):
        assert score_forms(ref, md.replace("03/05/2024", wrong)).score < 1
    assert score_forms(ref, md.splitlines()[0]).score < 1
    assert score_forms(ref, md.replace("Agent", "Other")).score < 1
    changed = score_forms(ref, md.replace("03/05", "03/06"))
    assert {e.item for e in changed.events if e.charged} == {4}
