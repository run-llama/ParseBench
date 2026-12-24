"""Applicant and reviewer columns must stay distinct across repeated checklists."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_identical_attachment_rows_in_different_sections_keep_their_own_column() -> None:
    caption = "Proof of insurance"
    ref = reference_from_rules(
        [
            {"id": name, "label": [name, caption], "type": "form_field", "value_type": "checkbox", "value": value}
            for name, value in [("Prior policy", False), ("New policy", True)]
        ],
        locations={
            name: {"header": "Attached", "other_header": "Reviewed", "anchor": name, "row": caption, "until": end}
            for name, end in [("Prior policy", "New policy"), ("New policy", "")]
        },
    )
    assert ref
    table = (
        "| Document | Attached | Reviewed |\n| Prior policy | | |\n| Proof of insurance | [ ] | [x] |\n"
        "| New policy | | |\n| Proof of insurance | [x] | [ ] |"
    )
    assert score_forms(ref, table).score == 1
    assert score_forms(ref, table.replace("Attached | Reviewed", "Reviewed | Attached")).score < 1
    assert score_forms(ref, table.replace("New policy", "Prior policy")).score < 1
    assert score_forms(ref, table + "\n| Proof of insurance | [ ] | [x] |").score < 1
    lines = "Attached\nPrior policy\n[ ] Proof of insurance\nNew policy\n[x] Proof of insurance"
    assert score_forms(ref, lines).score == 1
    assert score_forms(ref, lines.replace("Attached", "Reviewed")).score < 1
    assert score_forms(ref, "Reviewed\n" + lines).score < 1
    assert (
        score_forms(
            ref, "Reviewed\n" + lines.replace("[x] Proof of insurance", "Proof of insurance Reviewed [x]")
        ).score
        < 1
    )
    owned = "Prior policy\nProof of insurance Attached [ ]\nNew policy\nProof of insurance Attached [x]"
    assert score_forms(ref, owned).score == 1


def test_packed_checklist_requires_each_caption_and_one_mark_per_row_in_the_named_column() -> None:
    rows = ["Proof of income", "Copies of receipts", "Signed declaration"]
    ref = reference_from_rules(
        [
            {"id": row, "label": row, "type": "form_field", "value_type": "checkbox", "value": j != 1}
            for j, row in enumerate(rows)
        ],
        locations={
            row: {"header": "Attached", "other_header": "Reviewed", "anchor": "Renewal", "row": row} for row in rows
        },
    )
    assert ref
    table = "| Document | Attached | Reviewed |\n| Renewal " + " ".join(rows) + " | [x] [ ] [x] | |"
    assert score_forms(ref, table).score == 1
    assert score_forms(ref, table.replace("[x] [ ] [x]", "[ ] [x] [x]")).score < 1
    assert score_forms(ref, table.replace("[x] [ ] [x]", "[x] [x]")).score < 1
    assert score_forms(ref, table.replace("Copies of receipts", "Signed declaration")).score < 1
    assert score_forms(ref, table.replace("[x] [ ] [x] | |", " | [x] [ ] [x] |")).score < 1


def test_owner_named_in_instructions_cannot_claim_a_reviewers_mark() -> None:
    title = "Applicant to tick"
    other = "Review office"
    caption = "Supporting document"
    rule = {"id": "doc", "label": caption, "type": "form_field", "value_type": "checkbox", "value": True}
    ref = reference_from_rules([rule], locations={"doc": {"row": caption, "header": title, "other_header": other}})
    assert ref
    note = f"See the {title} instruction below."
    assert score_forms(ref, f"{note}\nOffice\n[x] {caption}").score < 1
    assert score_forms(ref, f"{caption} {other} see {title} [x]").score < 1
    assert score_forms(ref, f"{caption} {other} [x] {title} [ ]").score < 1
    assert score_forms(ref, f"{caption} {other} [ ] {title} [x]").score == 1
