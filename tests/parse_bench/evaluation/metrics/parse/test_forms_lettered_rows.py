"""Coordinates where the letter on the left identifies a row."""

from parse_bench.evaluation.metrics.parse.forms_v2 import Item, Reference, score_forms


def test_lettered_rows_keep_explicit_blanks_and_marks_under_a_numbered_prompt() -> None:
    ref = Reference(
        [Item("text", f"6 Amount — {row}", value=value) for row, value in (("A", "39"), ("B", None))]
        + [Item("box", f"6 Exempt — {row}", state=row == "B") for row in "AB"],
        [],
        "rules",
    )
    table = """6 Enter amount and indicate exemption.

| | Amount | Exempt |
|---|---|---|
| A | 39 | [ ] |
| B | | [x] |"""

    def charges(md: str) -> set[int]:
        return {e.item for e in score_forms(ref, md).events if e.charged}

    assert charges(table) == set()
    assert charges(table.replace("39", "").replace("B | |", "B | 39 |")) == {0, 1}
    assert charges(table.replace("[x]", "[ ]")) == {3}
    assert 1 in charges(table.replace("B | |", "B | [x] |"))
    assert charges(table.replace("B | | [x]", "B | |"))


def test_continuation_totals_and_details_are_distinct_even_with_equal_amounts() -> None:
    ref = Reference(
        [
            Item("text", f"8 ({column}) {title} — {row}", value=value)
            for column, title, first, second in (("c", "Net sales", "315", None), ("d", "Returns", None, "18"))
            for row, value in (("A", first), ("B", second))
        ]
        + [Item("text", "9a Totals — (c) Net sales", value="315"), Item("text", "9b Totals — (d) Returns", value="18")],
        [],
        "rules",
    )
    table = """| | (c) Net sales (see notes) | (d) Returns |
|---|---|---|
| A | 315 | |
| B | | 18 |
| 9a Totals | 315 | |
| b Totals | | 18 |"""

    def charges(md: str) -> set[int]:
        return {e.item for e in score_forms(ref, md).events if e.charged}

    assert not charges(table)
    assert charges(table.replace("315", "513", 1)) == {0}
    assert charges(table.replace("b Totals | | 18", "b Totals | | 81")) == {5}
    assert charges(table.replace("9a Totals", "4a Totals"))
    assert charges(table.replace("| B |", "| A |"))
    assert charges(table + "\n\n" + table)


def test_single_column_with_the_same_title_uses_its_printed_id_for_each_owner() -> None:
    ref = Reference(
        [
            Item("text", f"{section} Address — {row}", value=value)
            for section, first in (("4a", "North"), ("4b", "South"))
            for row, value in (("A", first), ("B", None))
        ],
        [],
        "rules",
    )
    table = """| | 4a Address (street and city) |
|---|---|
| A | North |
| B | |

| 4b | Address |
|---|---|
| A | South |
| B | |"""
    assert not any(e.charged for e in score_forms(ref, table).events)
    wrong = table.replace("4b", "4a")
    assert {2, 3} <= {e.item for e in score_forms(ref, wrong).events if e.charged}
