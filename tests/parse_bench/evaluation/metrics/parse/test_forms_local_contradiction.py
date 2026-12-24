"""Contradictory adjacent copies cannot hide in repeated fields."""

from parse_bench.evaluation.metrics.parse.forms_v2 import Item, Reference, score_forms


def test_repeated_signature_rejects_an_extra_blank_copy_but_keeps_distinct_owners() -> None:
    label = "Signature of the witness"
    ref = Reference(
        [
            Item("sig", label, state=True),
            Item("text", "First name", "Morgan"),
            Item("sig", label, state=True),
            Item("text", "Second name", "Julia"),
        ],
        [],
        "rules",
    )
    line = f"**{label}** [signature: Morgan Smith]"
    md = f"{line}\nFirst name: Morgan\n**{label}** [signature: Julia Park]\nSecond name: Julia"
    assert score_forms(ref, md).score == 1
    duplicate = f"**{label}** [___]"
    for extra in (line + "\n" + duplicate, duplicate + "\n" + line):
        result = score_forms(ref, md.replace(line, extra))
        assert {e.item for e in result.events if e.charged} == {0}
    adjacent = Reference([Item("sig", label, state=True), Item("sig", label, state=False)], [], "rules")
    assert score_forms(adjacent, line + "\n" + duplicate).score == 1


def test_repeated_range_rejects_contradictory_copy_under_one_heading() -> None:
    items = []
    for owner in ("Guest one", "Guest two"):
        items.extend(
            [
                Item("anchor", owner, role="context"),
                Item("text", "Start (Day Month Year)", ctx=owner),
                Item("text", "End (Day Month Year)", ctx=owner),
            ]
        )
    ref = Reference(items, [], "rules")
    pair = "Start (Day Month Year): [___]\nEnd (Day Month Year): [___]"
    md = f"Guest one\n{pair}\nGuest two\n{pair}"
    assert score_forms(ref, md).score == 1
    result = score_forms(ref, md + "\n" + pair.replace("[___]", "01/02/2025", 1))
    assert {e.item for e in result.events if e.charged} == {4}
