"""A free-text answer below a joint caption can invalidate an apparent blank."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, render_reference, score_forms


def test_joint_blank_needs_both_prompts_and_an_uninterrupted_boundary() -> None:
    title = "Location, date"
    until = "Signature of applicant"
    fields = [
        {"type": "form_field", "id": name, "label": f"{title} — {name}", "value": ""} for name in ("Location", "date")
    ]
    fields.append({"type": "form_field", "id": "sign", "label": until, "value_type": "signature", "value": False})
    locs = {
        name: {"part_of": title, "column": pos, "width": 2, "until": until}
        for pos, name in enumerate(("Location", "date"), 1)
    }
    ref = reference_from_rules(fields, locations=locs)
    assert ref
    output = f"{title}: [___]\n{until}: [___]"
    assert score_forms(ref, render_reference(ref)).score == 1
    assert score_forms(ref, output).score == 1
    assert score_forms(ref, output.replace("[___]", "[___], [___]", 1)).score == 1
    for extra in (
        "London",
        "Date: 11.12.2025",
        "[signature: Pat Green]",
        f"{title}: London",
        "London\nLocation: [___]\ndate: [___]",
    ):
        assert score_forms(ref, output.replace(until, extra + "\n" + until)).score < 1
    for prompt in ("date: [___]", "Location: [___]", ""):
        assert score_forms(ref, prompt + "\n" + until + ": [___]").score < 1
    for body, idx in (("London, [___]", 0), ("[___], 17.04.2026", 1)):
        f = score_forms(ref, output.replace("[___]", body, 1))
        assert [e.item for e in f.events if e.charged] == [idx]
        for gap in (" ", " | "):
            inline = output.replace("[___]\n", body + gap, 1)
            assert [e.item for e in score_forms(ref, inline).events if e.charged] == [idx]
    table = f"<table><tr><th>{title}</th><th>{until}</th></tr><tr><td></td><td></td></tr></table>"
    assert score_forms(ref, table).score == 1
    assert score_forms(ref, table.replace("<td></td>", "<td>London</td>", 1)).score < 1
    assert score_forms(ref, table.replace(until, "Other control")).score < 1
