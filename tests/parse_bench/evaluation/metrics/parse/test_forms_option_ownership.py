"""Checkboxes in a shared row must stay under their own column heading."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def charged(md: str, labels: list[str | list[str]]) -> set[int]:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": label, "value_type": "checkbox", "value": i == 0}
            for i, label in enumerate(labels)
        ]
    )
    assert ref is not None
    return {e.item for e in score_forms(ref, md).events if e.charged}


def test_reversed_person_columns_keep_leading_marks_with_each_person() -> None:
    labels: list[str | list[str]] = ["Sender — Student", "Recipient — Student"]
    md = "| Status | Recipient | Sender |\n| Student (full time) | [ ] since [___] | [x] since [___] |"
    assert not charged(md, labels)
    assert charged(md.replace("Recipient | Sender", "Sender | Recipient"), labels) == {0, 1}
    assert charged(md.replace("[ ]", ""), labels) == {1}
    assert charged(md + "\n| Student | [x] | [ ] |", labels) == {0, 1}
    swapped = md.replace("Recipient | Sender", "Sender | Recipient")
    assert charged(md + "\n" + swapped, labels)


def test_numbered_checkboxes_require_both_id_and_owner() -> None:
    labels: list[str | list[str]] = ["21. Owner: Fee exemption", "22. Agent: Fee exemption"]
    md = "| Owner | Agent | Reason |\n| 21. [x] | 22. [ ] | Fee exemption for training |"
    assert not charged(md, labels)
    assert charged(md.replace("[x]", "[ ]"), labels) == {0}
    assert charged(md.replace("21.", "23."), labels) == {0}
    assert charged(md.replace("21.", "22."), labels) == {0, 1}
    assert charged(md.replace("Owner | Agent", "Agent | Owner"), labels)
    assert charged(md.replace("Fee exemption", "Mileage"), labels)


def test_colspan_over_code_and_mark_requires_one_box() -> None:
    labels: list[str | list[str]] = [["Owner", "Updated address"], ["Agent", "Updated address"]]
    md = (
        '<table><tr><th></th><th colspan="2">Owner</th><th colspan="2">Agent</th></tr>'
        "<tr><td>Updated address</td><td>51</td><td>[x]</td><td>52</td><td>[ ]</td></tr></table>"
    )
    assert not charged(md, labels)
    assert charged(md.replace("51", "51 [ ]"), labels)
    assert charged(md.replace("[ ]", "[x]"), labels)


def test_repeated_routing_option_stays_with_its_question() -> None:
    skip = "No. Continue to the next question"
    first = "Did you receive a grant?"
    second = "Did you receive an allowance?"
    third = "Did you claim other deductions?"
    labels: list[str | list[str]] = [[third, skip], [second, skip]]
    outside = f"{first}\n[ ] {skip}\n[ ] Yes\n"
    owned = f"{second}\n[ ] {skip}\n[ ] Yes\n{third}\n[x] {skip}\n[ ] Yes"
    assert not charged(outside + owned, labels)
    assert charged(outside.replace("[ ]", "[x]", 1) + owned.replace("[x]", "[ ]"), labels) == {1}
    assert charged(outside + owned.replace("[x]", ""), labels) == {1}
    assert charged(outside + owned.replace("[x]", "[ ] [x]"), labels) == {1}
    assert charged(outside.replace("[ ]", "[x]", 1) + owned.replace(f"[x] {skip}\n", ""), labels) == {1}
    assert charged(outside + owned.replace(f"[x] {skip}", f"[x] {skip}\n[ ] {skip}"), labels) == {1}
    assert not charged(outside + owned.replace(f"[x] {skip}", f"{skip} [x]"), labels)
