"""Printed column numbers inside otherwise independent response cells."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_paired_superscripts_locate_blank_code_and_amount_without_hiding_entries() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "AA3 col. 2 — Travel costs", "value": ""},
            {"type": "form_field", "label": "AA3 col. 1 — Travel costs", "id": "code", "value": ""},
        ],
        locations={"code": {"code_entry": True}},
    )
    assert ref
    md = (
        '<table><tr><td>AA3</td><td colspan="3">Travel costs</td>'
        '<td><sup>1</sup></td><td colspan="2"><sup>2</sup> ,00</td></tr></table>'
    )

    def charged(text: str) -> set[int]:
        return {e.item for e in score_forms(ref, text).events if e.charged}

    assert not charged(md)
    for value in ("7", "[x]"):
        assert charged(md.replace("1</sup>", "1</sup> " + value)) == {1}
        assert charged(md.replace("2</sup>", "2</sup> " + value)) == {0}
    assert 1 in charged(md.replace("<sup>1</sup>", "1"))
    assert 1 in charged(md.replace("<td><sup>1</sup></td>", ""))


def test_paired_superscripts_do_not_mask_wrong_amounts_or_a_conflicting_copy() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"AB4 col. {col} — Balance due — {name}", "value": amount}
            for col, name, amount in [(1, "Opening", "119"), (2, "Closing", "318")]
        ]
    )
    assert ref
    md = "<table><tr><td>AB4</td><td>Balance due</td><td>¹ 119 ,00</td><td>² 318 ,00</td></tr></table>"
    assert score_forms(ref, md).score == 1
    for other in ("¹ -119 ,00", "¹ 318 ,00", "¹ ,00", "² 119 ,00"):
        assert score_forms(ref, md.replace("¹ 119 ,00", other)).score < 1
    assert score_forms(ref, md + md.replace("119", "318")).score < 1
