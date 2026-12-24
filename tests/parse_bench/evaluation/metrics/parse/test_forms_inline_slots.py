"""Printed field labels that delimit individual blanks."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_emphasized_trailing_id_must_match_and_preserve_the_amount() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "73 Loans at year end", "value_type": "text", "value": None}]
    )
    assert ref
    output = "**Loans at year end 73** [___]"
    assert score_forms(ref, output).score == 1
    assert score_forms(ref, output.replace("73", "72")).score < 1
    wrong = output.replace("[___]", "400")
    assert any(e.kind == "invented value" and e.got == "400" for e in score_forms(ref, wrong).events)
    assert score_forms(ref, output + "\n" + wrong).score < 1
    assert score_forms(ref, output + "\n73 Loans at year end: 400").score < 1


def test_inline_date_parts_need_individual_slots_and_follow_unit_labels() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"12. From: {unit}", "value_type": "text", "value": None}
            for unit in ["YYYY", "MM", "DD"]
        ]
    )
    assert ref
    line = "**12. From:** DD [___] MM [___] YYYY [___]"
    assert score_forms(ref, line).score == 1
    wrong = score_forms(ref, line.replace("DD [___]", "DD 26"))
    assert any(e.item == 2 and e.kind == "invented value" for e in wrong.events)
    assert score_forms(ref, line.replace("MM", "DD")).score < 1
    assert score_forms(ref, line.replace("DD [___] ", "")).score < 1
    assert score_forms(ref, "12. From: YYYY MM DD [___]").score < 1


def test_partial_date_mask_charges_only_the_entered_unit_under_its_own_caption() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "Witness", "value": ""}]
        + [{"type": "form_field", "label": ["Date", unit], "value": ""} for unit in ("DD", "MM", "YYYY")]
    )
    assert ref
    start = "Witness: [___]\nDate: [___] ("
    end = ")\nOffice use only\nDate: [___] (__ __ / __ __ / __ __ __ __)"
    for date, label in (
        ("21 / __ __ / __ __ __ __", "DD"),
        ("__ __ / 08 / __ __ __ __", "MM"),
        ("__ __ / __ __ / 2019", "YYYY"),
    ):
        result = score_forms(ref, start + date + end)
        assert [(e.label, e.kind) for e in result.events if e.charged] == [(label, "invented value")]
    for invalid in (
        start + "08 / __ __" + end,
        start + "__ __ / 10 / __ __ / 2019" + end,
        start + "__ __ / 10 / __ __ __ __)\n21/10/2019" + end[1:],
        "Witness: [___]\nOffice use only\nDate: [___] (__ __ / 10 / __ __ __ __)",
    ):
        result = score_forms(ref, invalid)
        assert {e.label for e in result.events if e.charged} == {"DD", "MM", "YYYY"}


def test_wrong_date_part_cannot_hide_behind_another_blank_or_duplicate() -> None:
    labels = ["Day", "Month", "Year"]
    rules = [{"type": "form_field", "id": u, "label": "Transfer date " + u, "value": ""} for u in labels]
    locs = {u: {"part_of": "Transfer DD/MM/YYYY", "column": i, "width": 3} for i, u in enumerate(labels, 1)}
    ref = reference_from_rules(rules, locations=locs)
    assert ref
    line = "Transfer DD/MM/YYYY: [___]/07/[___]"
    assert [e.label for e in score_forms(ref, line).events if e.charged] == ["Transfer date Month"]
    for duplicate in ("21/10/2019", "Transfer DD/MM/YYYY: 21/10/2019"):
        assert len({e.label for e in score_forms(ref, line + "\n" + duplicate).events if e.item >= 0}) == 3


def test_partial_date_uses_the_printed_order_for_one_entered_day() -> None:
    for label, good, wrong in (
        ("Date", "10/__/____", "__/10/____"),
        ("Date (MM/DD/YYYY)", "__/10/____", "10/__/____"),
    ):
        ref = reference_from_rules(
            [
                {"type": "form_field", "label": [label, unit], "value": val}
                for unit, val in (("DD", "10"), ("MM", ""), ("YYYY", ""))
            ]
        )
        assert ref
        assert score_forms(ref, f"{label}: {good}").score == 1
        shifted = score_forms(ref, f"{label}: {wrong}")
        assert {e.label for e in shifted.events if e.charged} == {"DD", "MM"}


def test_numbered_year_first_date_keeps_partial_answers_under_the_printed_unit() -> None:
    units = ("AAAA", "MM", "DD")
    rules = [{"type": "form_field", "id": u, "label": "12. From: " + u, "value": ""} for u in units]
    locs = {u: {"part_of": "12. From: AAAA MM DD", "column": i, "width": 3} for i, u in enumerate(units, 1)}
    ref = reference_from_rules(rules, locations=locs)
    assert ref
    blank = "**12. From: AAAA MM DD** [___]"
    partial = "12. From: AAAA [___] MM 11 DD [___]"
    assert score_forms(ref, partial.replace("MM 11", "MM [___]")).score == 1
    for line, unit in ((partial, "MM"), (blank + " / [___] / 18", "DD")):
        result = score_forms(ref, line)
        assert [(e.label, e.kind) for e in result.events if e.charged] == [("12. From: " + unit, "invented value")]
    for invalid in (partial + "\n" + blank, blank + "\n" + partial, blank + "\nMM 11", blank + " 12"):
        assert score_forms(ref, invalid).score < 1


def test_named_date_units_keep_the_wrong_number_in_its_own_slot() -> None:
    units = ("giorno", "mese", "anno")
    title = "3 Data di nascita " + " ".join(units)
    rules = [{"type": "form_field", "id": u, "label": u, "value": ""} for u in units]
    locs = {u: {"part_of": title, "column": i, "width": 3} for i, u in enumerate(units, 1)}
    ref = reference_from_rules(rules, locations=locs)
    assert ref
    for value, wrong in (
        ("[___] 10 [___]", [("mese", "10")]),
        ("[___] [___] 1992", [("anno", "1992")]),
        ("17/10/1992", [("giorno", "17"), ("mese", "10"), ("anno", "1992")]),
    ):
        result = score_forms(ref, f"{title}: {value}")
        assert [(e.label, e.got) for e in result.events if e.charged] == wrong
    for extra in ("anno: 1992", "3 giorno: 13", "3: 17/10/1992", "17/10/1992", f"{title}: [___]"):
        result = score_forms(ref, f"{title}: [___] 10 [___]\n{extra}")
        assert {e.label for e in result.events if e.item >= 0} == set(units)
