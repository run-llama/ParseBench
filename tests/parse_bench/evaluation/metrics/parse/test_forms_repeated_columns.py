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


def test_trailing_blank_belongs_to_second_line_only_under_the_matching_prompt() -> None:
    from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms

    ref = reference_from_rules(
        [
            {"type": "form_field", "label": label, "value_type": "text", "value": value}
            for label, value in [("Address", "Oak Lane"), ("Office — Address (line 2)", ""), ("Town", "Bath")]
        ]
    )
    assert ref
    line = "Address: Oak Lane [___]\nTown: Bath"
    assert score_forms(ref, line).score == 1
    for wrong in ("Flat B", "", "[___] Flat C", "[___] [___]"):
        assert score_forms(ref, line.replace("[___]", wrong)).score < 1


def test_repeated_owner_captions_bind_their_own_children_even_when_records_are_reordered() -> None:
    rules = []
    for person, name, day in (("First holder", "Ana", "14"), ("Second holder", "Max", "18")):
        rules.append({"type": "form_field", "label": person, "value_type": "text", "value": name})
        rules.append({"type": "form_field", "label": [person, "Due date"], "value_type": "text", "value": day})
    ref = reference_from_rules(rules)
    assert ref
    for md in (
        "Second holder: Max\nDue date: 18\nFirst holder: Ana\nDue date: 14",
        "<table><tr><td>First holder: Ana</td><td>Second holder: Max</td></tr>"
        "<tr><td>Due date: 14</td><td>Due date: 18</td></tr></table>",
        "<table><tr><td>First holder</td><td>Second holder</td></tr>"
        "<tr><td>Ana</td><td>Max</td></tr>"
        "<tr><td>Due date 14</td><td>Due date 18</td></tr></table>",
        "<table><tr><td>First holder</td><td>Ana</td><td>Second holder</td><td>Max</td></tr>"
        "<tr><td>Due date</td><td>14</td><td>Due date</td><td>18</td></tr></table>",
    ):
        assert score_forms(ref, md).score == 1
        for wrong in (
            md.replace("14", "18"),
            md.replace("Max", "Ana"),
            md.replace("14", ""),
            md.replace("18", "18 12"),
        ):
            assert score_forms(ref, wrong).score < 1, wrong

    paired = "|First holder|Second holder|\n|---|---|\n|Ana|Max|\n|Due date 14|Due date 18|"
    assert score_forms(ref, paired).score == 1
    assert score_forms(ref, paired + "\n|Due date 19| |").score < 1
    assert score_forms(ref, paired + "\n| |Second holder: Pat|").score < 1
    assert score_forms(ref, paired.replace("holder|", "holder: [___]|")).score < 1
    lines = "First holder: Ana\nDue date: 14\nSecond holder: Max\nDue date: 18"
    assert score_forms(ref, lines + "\nDue date 21").score < 1


def test_repeated_dates_require_distinct_record_captions_and_complete_unit_legends() -> None:
    rules = []
    for n, (title, name, day) in enumerate((("Account holder", "Ana", "14"), ("Beneficiary", "Lee", "27")), 1):
        rules.append(_field(title, name))
        for unit, value in (("Day", day), ("Month", "03"), ("Year", "2017")):
            rules.append(
                {
                    "type": "form_field",
                    "label": [f"Person {n}", "Date of birth — " + unit],
                    "value_type": "text",
                    "value": value,
                }
            )
    ref = reference_from_rules(rules)
    assert ref
    md = (
        "| Account holder | Beneficiary |\n|---|---|\n| Ana | Lee |\n| Date of birth | Date of birth |\n"
        "| 1 4 0 3 2 0 1 7 | 27 03 2017 |\n| Day Month Year | Day Month Year |"
    )
    assert score_forms(ref, md).score == 1
    for wrong in (
        md.replace("27", "14"),
        md.replace("Ana", "Lee"),
        md.replace("27 03", "03 27"),
        md.replace("Day Month", "Month Day"),
        md.replace("2017", "2017 2"),
    ):
        assert score_forms(ref, wrong).score < 1, wrong


def test_written_first_line_keeps_explicit_continuation_blanks_only() -> None:
    prompt = "Enter current postal address"
    ref = reference_from_rules(
        [_field(prompt), _field("Current postal address (line 2)"), _field("Current postal address (line 3)")]
    )
    assert ref

    def charged(tail: str) -> set[int]:
        return {e.item for e in score_forms(ref, prompt + ": Main Street\n" + tail).events if e.charged}

    assert charged("[___]\n[___]") == {0}
    assert 2 in charged("[___]\nFloor 5")
    assert charged("[___]") != {0}
