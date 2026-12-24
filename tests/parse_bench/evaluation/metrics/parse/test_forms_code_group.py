"""Printed section titles can be next to a standalone code in a table."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_code_owns_the_cell_below_its_heading_and_not_the_adjacent_group_title() -> None:
    ref = reference_from_rules(
        [{"type": "form_field", "id": "code", "label": "Travel reason code", "value": ""}],
        locations={"code": {"code_entry": True}},
    )
    assert ref
    ref.page_text = "Travel reason code Transport costs Paid by cash Paid by card"
    md = (
        '<table><tr><th>Travel reason code</th><th colspan="2">Transport costs</th></tr>'
        "<tr><td></td><th>Paid by cash</th><th>Paid by card</th></tr>"
        "<tr><td>March</td><td>250</td><td>850</td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("<td></td>", "<td>[ ]</td>")).score == 1
    for value in ("1", "[x]"):
        for changed in (md.replace("<td></td>", f"<td>{value}</td>"), md.replace("code", f"code {value}")):
            assert [e.cls for e in score_forms(ref, changed).events if e.charged] == ["critical"]
    assert score_forms(ref, md + md.replace("<td></td>", "<td>1</td>")).score < 1
