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
