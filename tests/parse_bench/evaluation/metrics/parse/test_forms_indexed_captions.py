"""Printed section and column ownership for repeated form captions."""

from parse_bench.evaluation.metrics.parse.forms_v2 import forms_reference, score_forms


def errors(pairs: list[tuple[str, str | bool | None]], md: str) -> dict[int, str]:
    ref = forms_reference(
        {"printed_text": md},
        [
            {"type": "form_field", "label": k, "value_type": "checkbox" if isinstance(v, bool) else "text", "value": v}
            for k, v in pairs
        ],
    )
    assert ref
    return {e.item: e.kind for e in score_forms(ref, md).events if e.charged}


def test_grouped_digits_do_not_borrow_components_from_another_owner() -> None:
    fields = [("Agent — Phone (1/2)", "05"), ("Agent — Phone (2/2)", "79")]
    md = "## Client\nPhone: 05 48\n## Agent\nPhone: 05 79"
    assert not errors(fields, md)
    assert 1 in errors(fields, md.replace("79", "48"))
    assert 1 in errors(fields, md.replace("05 79", "05"))
    assert 0 in errors(fields, md + "\nPhone: 79 05")


def test_parallel_caption_columns_keep_numbered_entries_in_column_order() -> None:
    fields = [(f"History — Month of ({i})", value) for i, value in enumerate(["Jan", "Feb", "Mar", "Apr"], 1)]
    md = (
        "| History | Value | History | Value |\n"
        "| Month of Jan | 1 | Month of Mar | 3 |\n"
        "| Month of Feb | 2 | Month of Apr | 4 |"
    )
    assert not errors(fields, md)
    assert 2 in errors(fields, md.replace("Mar", "Feb"))
    assert errors(fields, md.replace("Month of Mar", ""))
    assert errors(fields, md + "\n\n" + md)


def test_printed_count_code_owns_only_the_explicit_year_slots_below_it() -> None:
    fields = [("Q Count of people", "2"), ("A — Birth year (Q) 1", "2008"), ("A — Birth year (Q) 2", None)]
    md = "Count of people ........ Q 2\nBirth year ........ 2008 [___]"
    assert not errors(fields, md)
    assert 0 in errors(fields, md.replace("Q 2", "Q 3"))
    assert 2 in errors(fields, md.replace("[___]", "2012"))
    assert 2 in errors(fields, md.replace("[___]", ""))
    assert errors(fields, md.replace("Q 2", "R 2"))


def test_wrapped_letter_options_must_keep_their_own_box_states() -> None:
    fields = [("Large family (L)", False), ("Single parent (S)", True)]
    md = "## Large family\nDo you meet these conditions? .... L [ ]\n## Single parent\nSelect if eligible .... S [x]"
    assert not errors(fields, md)
    assert errors(fields, md.replace("[x]", "[ ]")) == {1: "box state flipped"}
    assert 1 in errors(fields, md.replace("S [x]", "S [___]"))


def test_repeated_caption_cycles_require_distinct_block_headings() -> None:
    fields = [
        (f"{owner} — {caption} ({i})", value)
        for owner, values in [("First", ["Ray", "Tim"]), ("Second", ["Ann", "Liv"])]
        for i, name in enumerate(values, 1)
        for caption, value in [("Name", name), ("Town", "Paris")]
    ]
    first = "Name ... Ray\nTown ... Paris\nName ... Tim\nTown ... Paris"
    second = first.replace("Ray", "Ann").replace("Tim", "Liv")
    md = f"First\n{first}\nSecond\n{second}"
    assert not errors(fields, md)
    assert 4 in errors(fields, md.replace("Ann", "Ray"))
    assert errors(fields, md.replace("Second", "First"))
    assert errors(fields, md.replace("Name ... Tim\n", ""))
    fields[-1] = ("Second — Town (2)", "")
    output = md.removesuffix("Paris") + "[___]"
    assert not errors(fields, output + "\nOther town: Lyon")
    assert set(errors(fields, output + "\nTown: Lyon")) == {7}


def test_unqualified_first_date_part_precedes_month_and_year_in_one_owner() -> None:
    fields = [("Start date", "07"), ("Start date (mm)", "02"), ("Start date (yyyy)", "2024")]
    md = "Start date 07 02 2024"
    assert not errors(fields, md)
    assert 1 in errors(fields, md.replace("07 02", "02 07"))
    assert 2 in errors(fields, md.replace("2024", "2021"))


def test_decimal_subfields_preserve_both_parts_and_reject_wrong_cents() -> None:
    fields = [("Base pay (euros)", "3421"), ("Base pay (centimes)", "09")]
    assert not errors(fields, "Base pay (before tax) € 3421,09")
    assert 1 in errors(fields, "Base pay (before tax) € 3421,90")
    assert errors(fields, "Base pay € 342109")


def test_first_blank_does_not_cover_text_in_a_continuation_slot() -> None:
    fields = [("Other details", None), ("Other details (continued)", None)]
    assert not errors(fields, "Other details [___] [___]")
    assert 1 in errors(fields, "Other details [___] additional information")
    assert 1 in errors(fields, "Other details [___]")


def test_spaced_digits_belong_to_code_before_name() -> None:
    fields = [("Agreement — No. ID", "1234"), ("Agreement — name", "Example")]
    md = "Agreement (No. ID and name): 1 2 3 4 Example"
    assert not errors(fields, md)
    assert 0 in errors(fields, md.replace("1 2", "2 1"))
    assert 1 in errors(fields, md.replace("Example", "Another"))


def test_wrong_period_does_not_take_the_amount_from_the_neighboring_period() -> None:
    data = [("Jan", "90"), ("Feb", "27"), ("Mar", "36"), ("Apr", "45")]
    fields = [
        pair
        for j, (month, value) in enumerate(data, 1)
        for pair in ((f"Salary — Month of ({j})", month + " 2025"), (f"Salary gross — {month} 2025", value))
    ]
    text = (
        "| Salary gross history | | | |\n"
        "| Month of Jan 2025 | 90 | Month of Mar 2025 | 36 |\n"
        "| Month of Feb 2025 | 27 | Month of Apr 2025 | 45 |"
    )
    assert not errors(fields, text)
    assert set(errors(fields, text.replace("Jan", "May"))) == {0}
    assert set(errors(fields, text.replace("Feb", "Apr"))) == {2}
    assert set(errors(fields, text.replace("90", "36"))) == {1}
    swapped = text.replace("90", "36").replace("Mar 2025 | 36", "Mar 2025 | 90")
    assert set(errors(fields, swapped)) == {1, 5}
    assert errors(fields, text + "\n\n" + swapped)


def test_written_detail_keeps_only_its_explicit_continuation_blank() -> None:
    ref = forms_reference(
        {"printed_text": "Other postal details\nNext section"},
        [
            {"type": "form_field", "label": "Other postal details", "value": ""},
            {"type": "form_field", "label": "Other postal details (continued)", "value": ""},
        ],
    )
    assert ref

    def charged(text: str) -> set[int]:
        return {e.item for e in score_forms(ref, text).events if e.charged}

    for md in ("*Other postal details* 123 [___]", "*Other postal details* 123\n[___]\n\n## Next section"):
        assert charged(md) == {0}
        assert 1 in charged(md.replace("[___]", "Extra"))
        assert 1 in charged(md.replace("[___]", ""))


def test_character_boxes_above_their_captions_need_a_complete_printed_row() -> None:
    prefix = "Enter details for one parcel only."
    header = "District : Zone : Area :"
    after = "For additional parcels attach another page."
    fields = [("District", 1, "008"), ("Zone", 4, "FA"), ("Area", 6, "184")]
    coords = {label: {"prefix": prefix, "column": col} for label, col, _ in fields}
    rules = [
        {"id": label, "type": "form_field", "label": label, "value_type": "text", "value": v} for label, _, v in fields
    ]
    ref = forms_reference({"printed_text": f"{prefix}\n{header}\n{after}", "field_locations": coords}, rules)
    assert ref
    line = "0 0 8 F A 184"
    doc = f"{prefix}\n{line}\n{header}\n{after}"
    assert score_forms(ref, doc).score == 1
    swapped = doc.replace(line, "1 8 4 F A 008")
    assert {e.item for e in score_forms(ref, swapped).events if e.charged} == {0, 2}
    for bad in (
        doc.replace("0 0 8", "0 8"),
        doc.replace("F A", "F B A"),
        doc.replace("District : Zone", "Zone : District"),
        doc.replace(after, ""),
        doc + "\nDistrict: 102",
        doc + "\n" + line,
    ):
        assert score_forms(ref, bad).score < 1
