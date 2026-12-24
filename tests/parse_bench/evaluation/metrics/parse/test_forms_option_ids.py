"""Printed IDs distinguish checkbox sections and repeated inline options."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def errors(md: str, labels: list[str]) -> set[int]:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": label, "value_type": "checkbox", "value": i == 1}
            for i, label in enumerate(labels)
        ]
    )
    assert ref is not None
    return {e.item for e in score_forms(ref, md).events if e.charged}


def test_numbered_questions_keep_yes_no_pairs_on_their_own_line() -> None:
    labels = ["08 Imports Yes", "08 Imports No", "08 Exports Yes", "08 Exports No"]
    md = "## 08 Sales\nAny exports? Yes [ ] 4 No [ ] 5\nAny imports? Yes [ ] 2 No [x] 3"
    assert not errors(md, labels)
    assert errors(md.replace("Yes [ ] 2 No [x] 3", "Yes [x] 2 No [ ] 3"), labels) == {0, 1}
    assert 1 in errors(md.replace("No [x] 3", ""), labels)
    assert 1 in errors(md.replace("imports?", "exports?"), labels)


def test_suffix_on_section_id_distinguishes_same_option_in_two_sections() -> None:
    labels = ["05-A Maple", "05-A Pine", "05-A Fir"]
    md = "## 05 Trees\nMaple [x] 1\nPine [ ] 2\n## 05-A Selected trees\nPine [x] 6\nMaple [ ] 9\nFir [ ] 2"
    assert not errors(md, labels)
    assert 1 in errors(md + "\nPine [ ] 3", labels)
    assert 1 in errors(md.replace("[x] 6", "[x] 9"), labels)
    assert 1 in errors(md.replace("Pine [x] 6", "Pine 6"), labels)


def test_section_code_list_follows_the_codes_after_reordering() -> None:
    labels = ["Attached forms — AA", "Attached forms — BB", "Attached forms — CC"]
    md = "### Attached forms and notes\nCC [ ] BB [x] AA [ ]"
    assert not errors(md, labels)
    assert errors(md.replace("BB [x] AA [ ]", "BB [ ] AA [x]"), labels) == {0, 1}
    assert 1 in errors(md.replace("BB [x]", "CC [x]"), labels)
    assert 1 in errors(md.replace("BB [x]", "BB"), labels)
    assert 1 in errors(md + "\n### Attached forms\nAA [ ] BB [ ] CC [ ]", labels)


def test_dotted_contraction_needs_its_neighbors_and_period() -> None:
    labels = ["14 Funding", "14 Local Department Orders"]
    md = "## 14 Selection\nFunding [ ] 2\nLocal Dept. Orders [x] 3"
    assert not errors(md, labels)
    assert 1 in errors(md.replace("Dept.", "Dept"), labels)
    assert 1 in errors(md.replace("Local", "General"), labels)


def test_complete_inline_caption_after_shorter_options_keeps_its_own_mark() -> None:
    labels = ["05-A Maple", "05-A White Pine", "05-A Fir"]
    md = "## 05-A Trees\nMaple [ ] 9 Fir [ ] 2 White Pine [x] 6"
    assert not errors(md, labels)
    assert errors(md.replace("White Pine [x]", "White Pine [ ]"), labels) == {1}


def test_named_subheading_keeps_section_until_peer_heading() -> None:
    labels = ["03 Main", "03 Other"]
    md = "## 03 Uses\n### Sales\nMain [ ] 1\n### Returns\nOther [x] 2\n## Notes\nOther [ ] 2"
    assert not errors(md, labels)
    assert 1 in errors(md.replace("### Returns", "## Returns"), labels)
