"""Owners of split dates must end at the next question or caption."""

from parse_bench.evaluation.metrics.parse.forms_v2 import Item, Reference, score_forms

_TITLE = "2.4 If you amended the request, provide the new date"
_NEXT = "Do you need a duplicate?"
_OTHER = "Did you request a review?"


def _ref() -> Reference:
    return Reference(
        [
            Item("anchor", _TITLE, role="context"),
            *(Item("text", unit, ctx=_TITLE) for unit in ("Date", "Month", "Year")),
            Item("anchor", _NEXT, role="context"),
            Item("anchor", _OTHER, role="context"),
        ],
        [],
        "rules",
    )


def test_adjacent_question_numbers_cannot_fill_a_year_or_hide_an_actual_answer() -> None:
    ref = _ref()
    for title, boundary in (
        (_TITLE.replace("2.4 ", "2.4</td><td>"), "2.5</td><td>" + _NEXT),
        (_TITLE, "2.6 2.5 " + _NEXT + " " + _OTHER),
    ):
        md = f"<table><tr><td>{title}</td><td>Date</td><td>Month</td><td>Year</td><td>{boundary}</td></tr></table>"
        assert score_forms(ref, md).score == 1
        for idx, part in enumerate(("Date", "Month"), 1):
            partial = md.replace(f"<td>{part}</td>", f"<td>{part} 12</td>")
            assert {e.item for e in score_forms(ref, partial).events if e.charged} == {idx}
        for wrong in ("Year 2025", "Year</td><td>2025", "Year</td><td>[x]"):
            assert {e.item for e in score_forms(ref, md.replace("Year", wrong)).events if e.charged} == {3}


def test_repeated_date_prompt_owns_its_month_and_cannot_erase_the_day() -> None:
    ref = _ref()
    md = f"Month: 05\n{_TITLE} (Date): ___\n\n{_TITLE}:\nMonth: ___\nYear: ___\n2.5 {_NEXT}"
    assert score_forms(ref, md).score == 1
    for idx, part in enumerate(("(Date)", "Month", "Year"), 1):
        changed = md.replace(part + ": ___", part + ": 09")
        assert {e.item for e in score_forms(ref, changed).events if e.charged} == {idx}


def test_date_guide_with_a_missing_slash_does_not_invent_a_day() -> None:
    ref = Reference(
        [
            Item("sig", "Signature", state=False),
            Item("anchor", "Date", role="context"),
            *(Item("text", unit, ctx="Date") for unit in ("DD", "MM", "YYYY")),
            Item("text", "Capacity of signer"),
        ],
        [],
        "rules",
        page_text="Signature  Date  D D / M M / Y Y Y Y\nCapacity of signer",
    )
    md = "Signature\nDate\nDD/MMYYYY\nCapacity of signer"
    assert score_forms(ref, md).score == 1
    for idx, answer in enumerate(("12/MMYYYY", "DD/06YYYY", "DD/MM2025"), 2):
        result = score_forms(ref, md.replace("DD/MMYYYY", answer))
        assert {e.item for e in result.events if e.charged} == {idx}
    for answer in ("DD/MMY", "DD/MMYYYY\n2025"):
        assert score_forms(ref, md.replace("DD/MMYYYY", answer)).score < 1


def test_omitting_year_does_not_move_question_numbers_into_the_month() -> None:
    md = (
        f"<table><tr><td>{_TITLE}</td><td>Date</td><td>Month</td><td>2.6 2.5 {_NEXT} {_OTHER}</td></tr>"
        "<tr><td>Other</td><td></td><td></td><td></td></tr></table>"
    )
    assert {e.item for e in score_forms(_ref(), md).events if e.charged} == {3}
    entered = md.replace("<td></td><td></td></tr>", "<td>12</td><td></td></tr>")
    assert {e.item: e.got for e in score_forms(_ref(), entered).events if e.charged} == {2: "12", 3: ""}


def test_mark_in_date_mask_belongs_to_birth_date_and_leaves_age_and_signature_date_alone() -> None:
    title = "Applicant details"
    ref = Reference(
        [
            Item("text", "Date:"),
            Item("anchor", title, role="context"),
            Item("text", "Date of birth:", ctx=title),
            Item("text", "Age:", ctx=title),
        ],
        [],
        "rules",
    )
    mask = "[ ] [ ] / [ ] [ ] / [ ] [ ] [ ] [ ]"
    md = f"{title}\nDate of birth: {mask} Age: [ ] [ ] Years\nReadable Text: Date: ___"
    assert score_forms(ref, md).score == 1
    for value in (mask.replace("[ ]", "[x]", 1), "01/02/2003"):
        assert {e.item for e in score_forms(ref, md.replace(mask, value)).events if e.charged} == {2}


def test_repeated_date_stub_with_three_merged_units_owns_a_single_year() -> None:
    ref = _ref()
    ref.page_text = f"{_TITLE} Date Month Year 2.5 {_NEXT} 2.6 {_OTHER}"
    md = (
        f"<table><tr><td>2.4</td><td>{_TITLE[4:]}</td><td>Date</td><td>Month</td><td>Year</td><td>2.5</td><td>{_NEXT}</td></tr>"
        f'<tr><td>2.4</td><td>Date</td><td colspan="3"></td><td>2.6</td><td>{_OTHER}</td></tr></table>'
    )
    assert score_forms(ref, md).score == 1
    changed = md.replace('3"></td>', '3">2025</td>')
    assert {e.item for e in score_forms(ref, changed).events if e.charged} == {3}
    both = changed.replace("Date</td>", "Date 22</td>", 1)
    assert {e.item for e in score_forms(ref, both).events if e.charged} == {1, 3}
    duplicate = f"{changed}\n\n{_TITLE} Date Month 11 Year 2.5 {_NEXT}"
    assert {e.item for e in score_forms(ref, duplicate).events if e.charged} == {2, 3}


def test_empty_grid_cannot_hide_a_contradictory_date_in_the_prose_copy() -> None:
    ref = _ref()
    grid = f"<table><tr><td>{_TITLE}</td><td>Date</td><td>Month</td><td>Year</td><td>2.5 {_NEXT}</td></tr></table>"
    md = f"{grid}\n\n{_TITLE} Date Month Year 2.5 {_NEXT} 2025"
    assert score_forms(ref, md).score == 1
    for part, idx in (("Date 12 Month Year", 1), ("Date Month 11 Year", 2), ("Date Month Year 2025", 3)):
        duplicate = md.replace("Date Month Year", part)
        assert {e.item for e in score_forms(ref, duplicate).events if e.charged} == {idx}
