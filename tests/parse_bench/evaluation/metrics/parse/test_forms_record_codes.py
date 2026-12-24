"""Regression cases for grouped numeric field captions and repeated date labels."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_repeated_record_dates_keep_their_ordinal_despite_sparse_rules() -> None:
    fields = [
        ("1", "From (DD MM YYYY)", "01042020"),
        ("1", "Course", "Law"),
        ("2", "From (DD MM YYYY)", "06052021"),
        ("2", "Until (DD MM YYYY)", "12122024"),
        ("2", "Course", "Medicine"),
    ]
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"3.2 ({i}) {label}", "value_type": "text", "value": value}
            for i, label, value in fields
        ]
    )
    assert ref
    first = "From DD: 01 MM: 04 YYYY: 2020\nUntil DD: 06 MM: 06 YYYY: 2021\nCourse: Law\n"
    last = "From DD: 06 MM: 05 YYYY: 2021\nUntil DD: 12 MM: 12 YYYY: 2024\nCourse: Medicine\n"
    md = "**3.2** Education\n" + first + last
    assert score_forms(ref, md).score == 1
    for wrong in (
        md.replace("Medicine", "Law"),
        md.replace("DD: 06 MM: 05", "DD: 05 MM: 06"),
        md.replace("3.2", "3.3"),
        md + last,
        md.replace(first + last, last + first),
        md.replace(first, ""),
    ):
        assert score_forms(ref, wrong).score < 1


def test_numbered_legend_does_not_supply_its_own_answer() -> None:
    legend = "1 = Bus 2 = Taxi"
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": [owner, field], "value_type": "text", "value": value}
            for owner, number, values in [("First", 21, ("1", "Paris")), ("Second", 42, ("", ""))]
            for field, value in zip([f"{number} {legend}", "Place"], values, strict=True)
        ]
    )
    assert ref
    md = f"**First**\n21\n{legend}: 1\nPlace: Paris\n\n**Second**\n42\n{legend}: [___]\nPlace: [___]"
    assert score_forms(ref, md).score == 1
    for wrong in [
        md.replace(": 1\n", ": 2\n"),
        md.replace("[___]", "1", 1),
        md.replace("Place: [___]", "Place: Rome"),
        md.replace("42", "21"),
    ]:
        assert score_forms(ref, wrong).score < 1


def test_printed_code_and_legend_cannot_swallow_wrong_value() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": "15 Permit",
                "value_type": "text",
                "value": "",
                "printed_value_prefix": "678 1 = Yes",
            }
        ]
    )
    assert ref
    md = "15\nPermit 678 (1 = Yes): [___]"
    assert score_forms(ref, md).score == 1
    for wrong in [
        md.replace("[___]", "1"),
        md.replace("678", "888"),
        md.replace("15", "25"),
        md + "\n" + md.replace("[___]", "1"),
    ]:
        assert score_forms(ref, wrong).score < 1


def test_printed_day_is_excluded_only_when_the_date_is_complete() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": "2.1 Beginning of term",
                "value_type": "text",
                "value": "052026",
                "printed_value_prefix": "01",
            }
        ]
    )
    assert ref
    md = "**2.1** Beginning of term\nDD: 01\nMM: 05\nYYYY: 2026"
    assert score_forms(ref, md).score == 1
    for wrong in [
        md.replace("DD: 01", "DD: 02"),
        md.replace("05", "06"),
        md.replace("MM: 05", ""),
        md.replace("YYYY", "MM"),
    ]:
        assert score_forms(ref, wrong).score < 1


def test_joint_date_caption_separates_inline_signature_without_dropping_extra_numbers() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "label": "15 Date and signature", "value_type": "text", "value": "11.07.2026"}]
    )
    assert ref
    md = "15 Date and signature\n\n11.07.2026 [signature: Alex Doe]"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("11.", "19.")).score < 1
    assert score_forms(ref, md.replace("[signature", "9 [signature")).score < 1


def test_omitted_followup_cannot_borrow_a_near_duplicate_question() -> None:
    rules = []
    for owner, code in [("Applied previously", "a"), ("Approved previously", "b")]:
        rules.extend(
            [
                {"type": "form_field", "label": owner, "value_type": "checkbox", "value": False},
                {
                    "type": "form_field",
                    "label": [owner, f"(Date, case no., court, part {code})"],
                    "value_type": "text",
                    "value": "",
                },
            ]
        )
    ref = reference_from_rules(rules)
    assert ref
    first = "[ ] Applied previously\n(Date, case no., court, part a): [___]\n"
    last = "[ ] Approved previously\n(Date, case no., court, part b): [___]\n"
    assert score_forms(ref, first + last).score == 1
    assert score_forms(ref, "[ ] Applied previously\n" + last).score < 1
    assert score_forms(ref, first + last.replace("[___]", "2017")).score < 1
    swapped = first.replace("part a", "part b") + last.replace("part b", "part a")
    assert score_forms(ref, swapped).score < 1


def test_separated_digits_require_complete_repeated_caption_order() -> None:
    fields = [
        {"type": "form_field", "label": f"Unit {i} — {key}", "value": val}
        for i, (prefix, code) in enumerate([("000", "AB"), ("309", "CD"), ("", "")], 1)
        for key, val in [("Prefix", prefix), ("Group", code), ("Location", "")]
    ]
    ref = reference_from_rules(fields)
    assert ref
    ref.page_text = "Prefix :  Group :  Location :\n" * 3
    first = "**Prefix**\n- : 0\n- : 0\n- : 0\nGroup:\nA\nB\nLocation: [___]\n"
    second = "Prefix:\n3\n0\n9\nGroup:\nC\nD\nLocation: [___]\n"
    third = "Prefix: [___]\nGroup: [___]\nLocation: [___]"
    out = first + second + third
    assert score_forms(ref, out).score == 1
    for wrong in (
        out.replace("- : 0\n", "", 1),
        out.replace("- : 0", "- : 1", 1),
        out.replace("3\n0\n9", "3\n0\n9\n1"),
        out.replace("C\nD", "A\nB"),
        second + first + third,
        "Unit 2\n" + first + "Unit 1\n" + second + third,
        out.replace("Prefix: [___]", "Prefix:\n0\n0\n0"),
        out.replace("Group:\nA", "A"),
    ):
        assert score_forms(ref, wrong).score < 1
