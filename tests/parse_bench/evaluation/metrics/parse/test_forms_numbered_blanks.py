"""A row number can precede several lines, including repeated labels on later rows."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_standalone_row_number_preserves_the_second_persons_empty_fields() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": [owner, f"{row} {title}"], "value_type": "text", "value": value}
            for owner, row, answers in [("First", 12, ("Mina", "62")), ("Second", 22, (None, None))]
            for title, value in zip(["Name", "Street number (home)"], answers, strict=True)
        ]
    )
    assert ref
    md = "## First\n12\nName Mina\nStreet number (home) 62\n\n## Second\n22\nName [___]\nStreet number (home) [___]"
    assert score_forms(ref, md).score == 1
    for wrong in [
        md.replace("Name [___]", "Name Mina"),
        md.replace("home) [___]", "home) 62"),
        md.replace("home) 62", "home) 63"),
        md.replace("22\n", "12\n"),
        md + "\nName Ben",
        md.replace("Name [___]\n", ""),
    ]:
        assert score_forms(ref, wrong).score < 1


def test_adjacent_date_pairs_do_not_borrow_the_next_question_or_its_answer() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"{number} {title}", "value_type": "text", "value": value}
            for number, dates in [("3.1", (None, None)), ("3.1.1", ("01042020", "05082024"))]
            for title, value in zip(["ja, vom", "bis"], dates, strict=True)
        ]
    )
    assert ref
    md = (
        "**3.1** Land?\n[ ] nein [ ] ja,\nvom (Tag Monat Jahr): [___]\nbis (Tag Monat Jahr): [___]\n"
        "**3.1.1** Stadt?\n[ ] nein [x] ja,\nvom Tag Monat Jahr: 01 04 2020\nbis Tag Monat Jahr: 05 08 2024"
    )
    assert score_forms(ref, md).score == 1
    for wrong in [
        md.replace("01 04", "01 05"),
        md.replace("05 08", "01 04"),
        md.replace("[___]", "01 04 2020", 1),
        md.replace("3.1.1", "3.1"),
        md.replace("bis (Tag Monat Jahr): [___]\n", ""),
        md.replace("bis Tag Monat Jahr: ", "# Ende\nbis Tag Monat Jahr: "),
        md + "\nbis Tag Monat Jahr: 05 08 2022",
    ]:
        assert score_forms(ref, wrong).score < 1
