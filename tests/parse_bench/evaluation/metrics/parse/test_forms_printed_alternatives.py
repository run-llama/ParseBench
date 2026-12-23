"""Repeated alternatives and source-printed units must preserve their own answer slots."""

from parse_bench.evaluation.metrics.parse.forms_v2 import Item, Reference, score_forms


def test_repeated_amount_or_percent_lines_keep_owner_and_unit_separate() -> None:
    items = [Item("box", "Savings (SAV)", state=True), Item("box", "Bond (BND)", state=False)]
    for owner in ("SAV", "BND"):
        for caption in ("New deposit", "Change to"):
            items.extend(
                (
                    Item("text", f"{owner} — {caption} $"),
                    Item(
                        "text",
                        f"{owner} — {caption} %",
                        value="15" if owner == "SAV" and caption == "Change to" else None,
                    ),
                )
            )
    ref = Reference(items, [], "rules")
    line = "New deposit $ [___] or [___] %\nChange to $ [___] or "
    savings = "[x] **Savings (SAV)**\n" + line + "15 %"
    bond = "[ ] **Bond (BND)**\n" + line + "[___] %"
    md = savings + "\n\n" + bond
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, bond + "\n\n" + savings).score == 1
    for altered, wrong in (
        (md.replace("15 %", "25 %"), {5}),
        (md.replace("[___] or 15", "15 or [___]"), {4, 5}),
        (md.replace("[___] or 15", "0 or 15"), {4}),
        (md.replace("15 %", "[___] %"), {5}),
        (md.replace("15 %", "15 %\nChange to $ [___] or 12 %"), {4, 5}),
    ):
        assert {e.item for e in score_forms(ref, altered).events if e.charged} == wrong
    assert score_forms(ref, md.replace("Savings (SAV)", "Bond (BND)")).score < 1
    assert score_forms(ref, md.replace("Change to $ [___] or 15 %", "Change to $ 15 %")).score < 1


def test_printed_unit_before_explicit_blank_cannot_hide_entered_text() -> None:
    ref = Reference(
        [Item("text", "Age", ctx=person) for person in ("Applicant", "Partner")],
        [],
        "rules",
        page_text="Applicant\nAge: Years\nPartner\nAge: Years",
    )
    text = "Applicant\nAge: Years [___]\nPartner\nAge: Years [___]"
    assert score_forms(ref, text).score == 1
    for wrong in ("Years 23", "23 Years [___]", "Years 23 [___]", "Applicant [___]"):
        assert score_forms(ref, text.replace("Years [___]", wrong, 1)).score < 1
