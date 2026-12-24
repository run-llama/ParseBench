"""forms_v2: a page that prints its form twice, a filled copy and a blank copy, with captions over two lines."""

from __future__ import annotations

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_tree, score_forms


def _charged(ref, md: str) -> list[tuple[str, str]]:
    return [(e.label, e.expected) for e in score_forms(ref, md).events if e.charged]


SLIP = reference_from_tree(
    [
        {
            "page_number": 1,
            "items": [
                {"type": "field", "field": "text", "label": "Employment income Revenus d'emploi", "value": "312,587"},
                {"type": "field", "field": "text", "label": "Union dues Cotisations syndicales", "value": "6,331"},
            ],
        }
    ]
)
# the filled copy lists the boxes in another order than the blank copy and the reference
SLIP_MD = (
    "44 Union dues\nCotisations syndicales\n{dues}\n\n14 Employment income\nRevenus d'emploi\n312,587\n\n"
    "14\nEmployment income\nRevenus d'emploi\n\n44\nUnion dues\nCotisations syndicales\n"
)


def test_a_two_line_caption_reads_its_filled_copy_when_a_blank_copy_follows():
    assert _charged(SLIP, SLIP_MD.format(dues="6,331")) == []


def test_a_wrong_value_in_the_filled_copy_is_still_charged():
    assert ("Union dues Cotisations syndicales", "6,331") in _charged(SLIP, SLIP_MD.format(dues="9,999"))


def test_a_caption_split_by_a_value_over_two_lines_is_no_copy():
    ref = reference_from_tree(
        [{"page_number": 1, "items": [{"type": "field", "field": "text", "label": "Full name", "value": "Alice"}]}]
    )
    assert _charged(ref, "Full name: Alice\n\nFull: Alice\nName: Smith\n") == []


def test_sparse_reference_does_not_take_a_duplicate_from_another_section() -> None:
    from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules

    ref = reference_from_rules(
        [
            {"type": "form_field", "label": ["Main contact", "Name"], "value_type": "text", "value": "Sam"},
            {"type": "form_field", "label": ["Other contact", "Reference"], "value_type": "text", "value": ""},
        ]
    )
    md = "Main contact\nName: Sam\nReference: 125\nOther contact\nReference: [___]"
    assert _charged(ref, md) == []
    assert _charged(ref, md.replace("[___]", "912"))
    assert _charged(ref, md + "\nReference: 443")


def test_unruled_repeat_below_a_new_heading_cannot_supply_or_contradict_the_first_field() -> None:
    from parse_bench.evaluation.metrics.parse.forms_v2 import forms_reference

    ref = forms_reference(
        {"printed_text": "Sender: Code:  Date:\nRecipient name\nCode:  Date:\nTown:"},
        [
            {"type": "form_field", "label": ["Sender:", "Code:"], "value_type": "text", "value": "121"},
            {"type": "form_field", "label": ["Recipient name", "Town:"], "value_type": "text", "value": "York"},
        ],
    )
    assert ref
    line = "Sender: Code: 121\nRecipient name\nCode: 222\nTown: York"
    assert not _charged(ref, line)
    assert not _charged(ref, line.replace("Sender: ", "Sender:\n"))
    for bad in (
        line.replace("121", "999").replace("222", "121"),
        line.replace("121", "").replace("222", "121"),
        line.replace("Sender: Code: 121\n", "").replace("222", "121"),
        line.replace("121", "121\nCode: 999"),
        line + "\nSender: Code: 999",
        line + "\nCode: 999",
    ):
        assert _charged(ref, bad)
