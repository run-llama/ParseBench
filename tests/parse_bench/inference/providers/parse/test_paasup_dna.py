"""Tests for the PAASUP DNA provider's pure conversion functions (API result dict -> ParseOutput, no network)."""

import pytest

from parse_bench.evaluation.layout_adapters.registry import create_layout_adapter_for_result
from parse_bench.inference.providers.base import ProviderPermanentError
from parse_bench.inference.providers.parse.paasup_dna import (
    build_layout_pages,
    build_markdown,
    chart_text,
    merged_chart_texts,
    normalize_result,
    public_raw_output,
)
from parse_bench.schemas.pipeline_io import InferenceRequest, InferenceResult


def _bb(left, top, right, bottom):
    return {"l": left, "t": top, "r": right, "b": bottom, "coord_origin": "BOTTOMLEFT"}


RESULT = {
    "format": 2,
    "repository_id": 8,
    "path": "_bench/abcd/1234.pdf",
    "blob_sha": "deadbeef",
    "markdown": "# Title\nBody line\n<table><tr><td>a</td></tr></table>\n\nTrailing text",
    "items": [
        {"text": "Title", "page_no": 1, "bbox": _bb(10, 800, 110, 780), "label": "section_header"},
        {"text": "Body line", "page_no": 1, "bbox": _bb(10, 760, 210, 740), "label": "text"},
        {"text": "| a |\n| --- |", "page_no": 1, "bbox": _bb(10, 700, 110, 690), "label": "table", "table_id": 0},
        {"text": "| b |", "page_no": 1, "bbox": _bb(10, 690, 110, 680), "label": "table", "table_id": 0},
        {"text": "Trailing text", "page_no": 1, "bbox": _bb(10, 600, 110, 590), "label": "text"},
    ],
    "charts": [
        {
            "kind": "chart",
            "text": "[차트] Count by year\n\n| Year | Count |\n| --- | --- |\n| 2021 | 13 |",
            "page_no": 1,
            "bbox_list": [{"l": 0, "t": 500, "r": 9, "b": 400, "src": "chart"}],
        },
        {"kind": "figure", "text": "Diagram description", "page_no": 1, "bbox_list": []},
    ],
    "pictures": [{"page_no": 1, "bbox": _bb(0, 500, 9, 400)}],
    "pages": [{"page_no": 1, "width": 600.0, "height": 800.0}],
    "page_count": 1,
    "item_count": 5,
    "indexed_at": "2026-12-09T00:00:00",
    "source": "draft",
}


def test_chart_text_drops_the_blank_line_between_title_and_table():
    assert chart_text(RESULT["charts"][0]) == "[차트] Count by year\n| Year | Count |\n| --- | --- |\n| 2021 | 13 |"


def test_markdown_appends_only_chart_blocks_at_the_end_without_blank_line():
    md = build_markdown(RESULT)
    assert md.startswith("# Title\nBody line\n")
    assert md.endswith("Trailing text\n[차트] Count by year\n| Year | Count |\n| --- | --- |\n| 2021 | 13 |")
    assert "Diagram description" not in md  # figure descriptions are not added


def test_layout_boxes_are_top_left_fractions_of_the_real_page_size():
    (lp,) = build_layout_pages(RESULT)
    assert (lp.page_number, lp.width, lp.height) == (1, 600.0, 800.0)
    title = lp.items[0]
    assert title.type == "text" and title.value == "Title"
    seg = title.layout_segments[0]
    # BOTTOMLEFT t=800 -> 0 from the top, b=780 -> height 20/800
    assert (round(seg.x, 4), round(seg.y, 4), round(seg.w, 4), round(seg.h, 4)) == (
        round(10 / 600, 4),
        0.0,
        round(100 / 600, 4),
        round(20 / 800, 4),
    )
    assert seg.label == "section_header" and (seg.start_index, seg.end_index) == (0, len("Title") - 1)


def test_table_rows_are_grouped_into_one_item_and_pictures_come_from_pictures_only():
    (lp,) = build_layout_pages(RESULT)
    tables = [i for i in lp.items if i.type == "table"]
    assert len(tables) == 1 and tables[0].value == "| a |\n| --- |\n| b |"
    seg = tables[0].bbox
    assert tables[0].layout_segments == [
        seg
    ]  # one merged box, not per-row segments (the scorer makes one prediction per segment)
    assert round(seg.y, 4) == round((800 - 700) / 800, 4) and round(seg.h, 4) == round(
        20 / 800, 4
    )  # union of the two row boxes
    images = [i for i in lp.items if i.type == "image"]
    assert len(images) == 1  # chart bbox_list boxes equal the pictures boxes, so they are not added


def test_normalize_builds_parse_output_with_zero_based_page_and_one_based_layout_page():
    out = normalize_result(RESULT, example_id="text/doc1", pipeline_name="paasup_dna")
    assert out.task_type == "parse" and [p.page_index for p in out.pages] == [0]
    assert [lp.page_number for lp in out.layout_pages] == [1]
    assert out.pages[0].markdown == out.markdown == out.layout_pages[0].md


def test_multi_page_result_is_an_error():
    two = {
        **RESULT,
        "pages": [{"page_no": 1, "width": 600.0, "height": 800.0}, {"page_no": 2, "width": 600.0, "height": 800.0}],
    }
    with pytest.raises(ProviderPermanentError):
        normalize_result(two, example_id="x", pipeline_name="paasup_dna")


def test_public_raw_output_leaves_out_paths_ids_and_hashes():
    raw = public_raw_output(RESULT)
    flat = str(raw)
    for secret in ("_bench", "deadbeef", "repository_id", "blob_sha", "indexed_at", "path"):
        assert secret not in flat
    assert raw["format"] == 2 and len(raw["items"]) == 5 and raw["pages"][0]["width"] == 600.0


def test_normalizing_the_public_raw_output_gives_the_same_markdown_as_the_full_result():
    """normalize() reads only the published raw_output, so the markdown must be in it or the output comes out empty."""
    raw = public_raw_output(RESULT)
    from_raw = normalize_result(raw, example_id="x", pipeline_name="paasup_dna")
    from_full = normalize_result(RESULT, example_id="x", pipeline_name="paasup_dna")
    assert from_raw.markdown == from_full.markdown and from_raw.markdown.startswith("# Title\nBody line")
    assert from_raw.pages[0].markdown == from_raw.markdown != ""


def test_layout_adapter_is_the_paasup_dna_one_not_llamaparse():
    """The adapter registered under the provider key is used (otherwise LlamaParse claims the result).

    Boxes come out in page units."""
    raw = public_raw_output(RESULT)
    out = normalize_result(raw, example_id="text/doc1", pipeline_name="paasup_dna")
    request = InferenceRequest(example_id="text/doc1", source_file_path="x.pdf", product_type="parse")
    result = InferenceResult(
        request=request,
        pipeline_name="paasup_dna",
        product_type="parse",
        raw_output=raw,
        output=out,
        started_at="2026-12-09T00:00:00Z",
        completed_at="2026-12-09T00:00:01Z",
        latency_in_ms=1,
    )
    adapter = create_layout_adapter_for_result(result)
    assert type(adapter).__name__ == "PaasupDnaLayoutAdapter"
    layout = adapter.to_layout_output(result)
    first = layout.predictions[0]
    assert first.label == "section_header" and first.page == 1
    assert [round(v) for v in first.bbox] == [10, 0, 110, 20]  # page units (points), top-left origin


def _chart(text):
    return {"kind": "chart", "page_no": 1, "text": text}


def test_chart_pieces_with_same_title_and_header_are_merged_into_one_table_without_duplicate_rows():
    head = "[차트] Values by year"
    hd = "| Year | A |\n|---|---|"
    pieces = [
        _chart(f"{head}\n\n{hd}\n| 1970 | 1 |\n| 1975 | 2 |"),
        _chart(f"{head}\n\n{hd}\n| 1975 | 2 |\n| 1980 | 3 |"),
        _chart(f"{head}\n\n{hd}\n| 1985 | 4 |"),
    ]
    assert merged_chart_texts(pieces) == [
        f"{head}\n| Year | A |\n|---|---|\n| 1970 | 1 |\n| 1975 | 2 |\n| 1980 | 3 |\n| 1985 | 4 |"
    ]


def test_charts_with_different_headers_or_not_adjacent_stay_separate():
    a = _chart("[차트] Same title\n\n| X | A |\n|---|---|\n| 1 | 1 |")
    b = _chart("[차트] Same title\n\n| X | B |\n|---|---|\n| 1 | 2 |")
    c = _chart("[차트] Other title\n\n| X | A |\n|---|---|\n| 2 | 2 |")
    assert len(merged_chart_texts([a, b, c])) == 3
    assert len(merged_chart_texts([a, c, a])) == 3


def test_chart_without_table_is_kept_and_does_not_break_merging():
    plain = _chart("[차트] Description without a table")
    t = _chart("[차트] Values\n\n| X |\n|---|\n| 1 |")
    assert merged_chart_texts([t, plain, t]) == [chart_text(t), "[차트] Description without a table", chart_text(t)]
