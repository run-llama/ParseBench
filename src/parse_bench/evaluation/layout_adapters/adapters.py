"""Concrete layout adapters and registry bindings."""

from __future__ import annotations

import html
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from parse_bench.evaluation.layout_adapters.base import LayoutAdapter, filter_layout_output
from parse_bench.evaluation.layout_adapters.registry import register_layout_adapter
from parse_bench.evaluation.metrics.attribution.core import (
    PredBlock,
    parse_pred_blocks,
)
from parse_bench.evaluation.metrics.attribution.text_utils import (
    extract_text_from_html,
    normalize_attribution_text,
    tokenize,
)
from parse_bench.geometry.rotated_bbox import polygon_to_literal_xywh_r
from parse_bench.inference.layout_extraction import (
    extract_all_layouts_from_llamaparse_output,
)
from parse_bench.inference.providers.layoutdet.adapters import ChunkrLayoutDetLabelAdapter
from parse_bench.layout_label_mapping import (
    UnknownRawLayoutLabelError,
)
from parse_bench.schemas.layout_detection_output import (
    QWEN3VL_STR_TO_LABEL,
    LayoutDetectionModel,
    LayoutOutput,
    LayoutPrediction,
    LayoutTableContent,
    LayoutTextContent,
)
from parse_bench.schemas.layout_ontology import CANONICAL_TO_CORE, CanonicalLabel
from parse_bench.schemas.parse_output import LayoutItemIR, LayoutSegmentIR, ParseLayoutPageIR, ParseOutput
from parse_bench.schemas.pipeline_io import InferenceResult
from parse_bench.test_cases.schema import TestCase


@dataclass(frozen=True)
class _GranularSegment:
    x: float
    y: float
    w: float
    h: float
    r: float | None = None


@dataclass(frozen=True)
class _GranularTextUnit:
    text: str
    bbox: _GranularSegment
    order_index: int


@dataclass(frozen=True)
class _GranularPage:
    page_number: int
    lines: list[_GranularTextUnit]
    words: list[_GranularTextUnit]
    cells: list[_GranularTextUnit] = field(default_factory=list)


def _raw_output_page_field_is_list(raw_output: Any, field: str) -> bool:
    """True when raw_output has a non-empty top-level "pages" list whose first
    entry carries `field` as a list.

    Several parse providers land on the identical ParseOutput.layout_pages
    representation, so once create_layout_adapter_for_result's shape-matcher
    fallback is running (registry.py), the type alone cannot tell them apart.
    The raw payload still can: kdl_frontier_nano (and its florin_parser_nano /
    rakedoc_nano / aeddix_alpine_ocr_kdl forks) emit `{"pages": [{"elements": [...]}]}`, distinct from
    LlamaParse's `{"pages": [{"items": [...]}]}`.
    """
    if not isinstance(raw_output, dict):
        return False
    pages = raw_output.get("pages")
    if not isinstance(pages, list) or not pages:
        return False
    first_page = pages[0]
    return isinstance(first_page, dict) and isinstance(first_page.get(field), list)


@register_layout_adapter("__default__", priority=-100)
class NormalizedLayoutOutputAdapter(LayoutAdapter):
    """Adapter for providers that already emit `LayoutOutput`."""

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        if not isinstance(inference_result.output, LayoutOutput):
            raise ValueError("Inference output is not LayoutOutput and no provider adapter matched.")

        return filter_layout_output(inference_result.output, page_filter)


@register_layout_adapter(
    "llamaparse",
    "llamaparse_local_cli2",
    "mock_llamacloud_parse",
    "llamaparse_dualpass_internal",
    priority=100,
)
class LlamaParseLayoutAdapter(LayoutAdapter):
    """Adapter for LlamaParse-family outputs with output-first + legacy fallback support."""

    def __init__(self) -> None:
        self._pages_payload: list[dict[str, Any]] | None = None
        self._attribution_pages_payload: list[dict[str, Any]] | None = None

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if isinstance(inference_result.output, ParseOutput):
            if (
                len(inference_result.output.layout_pages) > 0 or len(inference_result.output.grounded_pages) > 0
            ) and not _raw_output_page_field_is_list(inference_result.raw_output, "elements"):
                return True

        if (
            isinstance(inference_result.output, LayoutOutput)
            and inference_result.output.model == LayoutDetectionModel.LLAMAPARSE
        ):
            return True

        raw_output = inference_result.raw_output
        if not isinstance(raw_output, dict):
            return False
        pages = raw_output.get("pages")
        if not isinstance(pages, list) or not pages:
            return False
        first_page = pages[0]
        if not isinstance(first_page, dict):
            return False
        items = first_page.get("items")
        return isinstance(items, list)

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        pages = _resolve_llamaparse_pages(inference_result)
        self._attribution_pages_payload = _resolve_llamaparse_pages(
            inference_result,
            include_bbox_segment_fallback=False,
        )
        raw_output = inference_result.raw_output if isinstance(inference_result.raw_output, dict) else {}

        if pages:
            self._pages_payload = pages
            extraction_input: dict[str, Any] = {"pages": pages}
            raw_image_width = raw_output.get("image_width")
            raw_image_height = raw_output.get("image_height")
            if isinstance(raw_image_width, (int, float)) and isinstance(raw_image_height, (int, float)):
                extraction_input["image_width"] = raw_image_width
                extraction_input["image_height"] = raw_image_height

            layout_output = extract_all_layouts_from_llamaparse_output(
                raw_output=extraction_input,
                example_id=inference_result.request.example_id,
                pipeline_name=inference_result.pipeline_name,
            )
            return filter_layout_output(layout_output, page_filter)

        self._pages_payload = None
        if (
            isinstance(inference_result.output, LayoutOutput)
            and inference_result.output.model == LayoutDetectionModel.LLAMAPARSE
        ):
            return filter_layout_output(inference_result.output, page_filter)

        raise ValueError("LlamaParse adapter requires ParseOutput.layout_pages or raw_output.pages")

    def to_attribution_blocks(
        self,
        layout_output: LayoutOutput,
        *,
        page_number: int,
        test_case: TestCase | None = None,
    ) -> list[PredBlock]:
        del test_case
        if self._pages_payload is None:
            return super().to_attribution_blocks(
                layout_output,
                page_number=page_number,
                test_case=None,
            )

        attribution_pages = self._attribution_pages_payload or self._pages_payload
        raw_page = _find_page_payload(attribution_pages, page_number)
        if raw_page is None:
            return super().to_attribution_blocks(
                layout_output,
                page_number=page_number,
                test_case=None,
            )

        items = raw_page.get("items")
        if not isinstance(items, list):
            return super().to_attribution_blocks(
                layout_output,
                page_number=page_number,
                test_case=None,
            )

        page_md = raw_page.get("md", "") or raw_page.get("text", "") or ""
        page_width = float(raw_page.get("width", layout_output.image_width))
        page_height = float(raw_page.get("height", layout_output.image_height))
        return parse_pred_blocks(
            items,
            page_md,
            page_width,
            page_height,
            require_layout_aware_segments=True,
        )

    def to_granular_pages(self, inference_result: InferenceResult) -> list[_GranularPage]:
        if isinstance(inference_result.output, ParseOutput):
            normalized_pages = _build_normalized_granular_pages(
                layout_pages_in_page_units(inference_result.output.layout_pages)
            )
            if normalized_pages:
                return normalized_pages
            if inference_result.output.grounded_pages:
                return _build_llamaparse_granular_pages_from_payload(inference_result.output.grounded_pages)

        raw_output = inference_result.raw_output if isinstance(inference_result.raw_output, dict) else {}
        grounded_pages = raw_output.get("v2_grounded_items", raw_output.get("grounded_items"))
        return _build_llamaparse_granular_pages_from_payload(grounded_pages)


@register_layout_adapter("warp_ingest", priority=100)
class WarpIngestLayoutAdapter(LayoutAdapter):
    """Adapter for generic layout predictions emitted by Warp-Ingest."""

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        try:
            from parse_bench.inference.providers.parse.warp_ingest import ensure_nltk_corpora

            ensure_nltk_corpora()
            from warp_ingest.ingestor.markdown_exporter import render_layout_predictions
        except ImportError as exc:
            raise ValueError("warp-ingest>=2.0.1 is required for Warp-Ingest layout evaluation") from exc

        payload = inference_result.raw_output if isinstance(inference_result.raw_output, dict) else {}
        rendered = render_layout_predictions(payload, page_filter=page_filter)
        predictions = [
            self._build_prediction(prediction)
            for prediction in rendered.get("predictions", [])
            if isinstance(prediction, dict)
        ]

        return LayoutOutput(
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.UNSTRUCTURED_LAYOUT,
            image_width=self._positive_int(rendered.get("image_width"), 612),
            image_height=self._positive_int(rendered.get("image_height"), 792),
            predictions=predictions,
        )

    @staticmethod
    def _positive_int(value: Any, default: int) -> int:
        try:
            parsed = int(round(float(value)))
        except (TypeError, ValueError):
            return default
        return max(1, parsed)

    @staticmethod
    def _build_prediction(prediction: dict[str, Any]) -> LayoutPrediction:
        content_payload = prediction.get("content")
        content: LayoutTextContent | LayoutTableContent | None = None
        if isinstance(content_payload, dict) and content_payload.get("type") == "table":
            content = LayoutTableContent(html=str(content_payload.get("html") or ""))
        elif isinstance(content_payload, dict):
            content = LayoutTextContent(text=str(content_payload.get("text") or ""))

        provider_metadata = {"order_index": prediction.get("order_index")}
        return LayoutPrediction(
            bbox=[float(value) for value in prediction.get("bbox", [])],
            score=float(prediction.get("score", 1.0)),
            label=str(prediction.get("label", "")),
            page=prediction.get("page"),
            content=content,
            provider_metadata=provider_metadata,
        )


def _page_segments(page: Any) -> list[Any]:
    segments: list[Any] = []
    for item in page.items:
        if item.bbox is not None:
            segments.append(item.bbox)
        segments.extend(item.layout_segments)
        segments.extend(region.bbox for region in item.regions if region.bbox is not None)
    return segments


def _is_fractional_page(page: Any) -> bool:
    """True when a page's boxes are 0-1 fractions of the page rather than page units.

    ``LayoutSegmentIR`` allows either convention: boxes in the page's own units
    (``width`` x ``height``) or normalized to [0, 1]. A page that declares a real
    size but whose every box fits inside the unit square uses fractions.
    """
    if not page.width or not page.height or page.width <= 2 or page.height <= 2:
        return False
    segments = _page_segments(page)
    eps = 1e-6
    return bool(segments) and all(
        s.x >= -eps and s.y >= -eps and s.x + s.w <= 1 + eps and s.y + s.h <= 1 + eps for s in segments
    )


def layout_pages_in_page_units(layout_pages: list[Any]) -> list[Any]:
    """Return ``layout_pages`` with fractional boxes scaled to page units.

    Adapters below read boxes in page units, the convention most normalizers
    use. Pages that store fractions (several providers, and normalizers that
    canonicalize layout before publishing) would otherwise be read as boxes a
    few units wide in the page's corner and localize nothing. Item boxes,
    layout segments, regions and granular text units are scaled together so
    detection and attribution stay in one coordinate space.
    """
    converted = []
    for page in layout_pages:
        if not _is_fractional_page(page):
            converted.append(page)
            continue
        sx, sy = float(page.width), float(page.height)

        def scale(seg: Any, sx: float = sx, sy: float = sy) -> Any:
            if seg is None:
                return None
            return seg.model_copy(update={"x": seg.x * sx, "y": seg.y * sy, "w": seg.w * sx, "h": seg.h * sy})

        items = [
            item.model_copy(
                update={
                    "bbox": scale(item.bbox),
                    "layout_segments": [scale(s) for s in item.layout_segments],
                    "regions": [r.model_copy(update={"bbox": scale(r.bbox)}) for r in item.regions],
                }
            )
            for item in page.items
        ]
        layers = [
            layer.model_copy(update={"units": [u.model_copy(update={"bbox": scale(u.bbox)}) for u in layer.units]})
            for layer in page.granular_layers
        ]
        converted.append(page.model_copy(update={"items": items, "granular_layers": layers}))
    return converted


def _build_normalized_granular_pages(layout_pages: list[Any]) -> list[_GranularPage]:
    """Read provider-neutral granular layers retained on normalized Parse pages."""
    pages: list[_GranularPage] = []
    for page in layout_pages:
        units_by_granularity: dict[str, list[_GranularTextUnit]] = {
            "line": [],
            "word": [],
            "cell": [],
        }
        for layer in page.granular_layers:
            if layer.granularity not in units_by_granularity:
                continue
            for unit in layer.units:
                units_by_granularity[layer.granularity].append(
                    _GranularTextUnit(
                        text=unit.text,
                        bbox=_GranularSegment(
                            x=unit.bbox.x,
                            y=unit.bbox.y,
                            w=unit.bbox.w,
                            h=unit.bbox.h,
                            r=unit.bbox.r,
                        ),
                        order_index=unit.order_index,
                    )
                )
        if any(units_by_granularity.values()):
            pages.append(
                _GranularPage(
                    page_number=page.page_number,
                    lines=units_by_granularity["line"],
                    words=units_by_granularity["word"],
                    cells=units_by_granularity["cell"],
                )
            )
    return pages


def _build_llamaparse_granular_pages_from_payload(grounded_pages: Any) -> list[_GranularPage]:
    if not isinstance(grounded_pages, list):
        return []

    pages: list[_GranularPage] = []
    for page_payload in grounded_pages:
        if not isinstance(page_payload, dict):
            continue
        if page_payload.get("success") is False:
            continue

        page_number = page_payload.get("page_number")
        page_width = page_payload.get("page_width")
        page_height = page_payload.get("page_height")
        if not isinstance(page_number, int):
            continue
        if not isinstance(page_width, (int, float)) or page_width <= 0:
            continue
        if not isinstance(page_height, (int, float)) or page_height <= 0:
            continue

        raw_items = page_payload.get("items")
        if not isinstance(raw_items, list):
            continue

        line_units: list[_GranularTextUnit] = []
        word_units: list[_GranularTextUnit] = []
        for order_index, line_context in enumerate(_iter_llamaparse_line_contexts(raw_items)):
            line_text = line_context["text"]
            line_bbox = line_context["bbox"]
            if not line_text or line_bbox is None:
                continue

            normalized_line_bbox = _normalize_grounded_bbox(
                line_bbox,
                page_width=float(page_width),
                page_height=float(page_height),
            )
            if normalized_line_bbox is None:
                continue

            line_units.append(
                _GranularTextUnit(
                    text=line_text,
                    bbox=normalized_line_bbox,
                    order_index=order_index,
                )
            )
            word_units.extend(
                _build_llamaparse_word_units(
                    line_context,
                    page_width=float(page_width),
                    page_height=float(page_height),
                    order_index=order_index,
                )
            )

        deduped_lines = _dedupe_granular_units(line_units)
        deduped_words = _dedupe_granular_units(word_units)
        if not deduped_lines and not deduped_words:
            continue

        pages.append(
            _GranularPage(
                page_number=page_number,
                lines=deduped_lines,
                words=deduped_words,
            )
        )

    return pages


def _iter_llamaparse_line_contexts(raw_nodes: list[Any]) -> list[dict[str, Any]]:
    contexts: list[dict[str, Any]] = []
    for raw_node in raw_nodes:
        contexts.extend(_collect_llamaparse_line_contexts(raw_node))
    return contexts


def _collect_llamaparse_line_contexts(raw_node: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_node, dict):
        return []

    contexts: list[dict[str, Any]] = []
    grounding = raw_node.get("grounding")
    if isinstance(grounding, dict):
        source_text = _resolve_llamaparse_grounding_source_text(raw_node, grounding)
        raw_lines = grounding.get("lines")
        if isinstance(raw_lines, list):
            contexts.extend(_build_llamaparse_line_context_entries(source_text, raw_lines))

        raw_rows = grounding.get("rows")
        source_rows = raw_node.get("rows")
        if isinstance(raw_rows, list) and isinstance(source_rows, list):
            contexts.extend(_build_llamaparse_table_line_context_entries(source_rows, raw_rows))

    child_items = raw_node.get("items")
    if isinstance(child_items, list):
        for child in child_items:
            contexts.extend(_collect_llamaparse_line_contexts(child))

    return contexts


def _build_llamaparse_line_context_entries(source_text: str, raw_lines: list[Any]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for raw_line in raw_lines:
        if not isinstance(raw_line, dict):
            continue

        line_span = _coerce_span(raw_line.get("span"))
        line_bbox = raw_line.get("bbox")
        if line_span is None or not isinstance(line_bbox, dict):
            continue

        line_text = _normalize_llamaparse_grounded_text(_slice_span_text(source_text, line_span))
        if not line_text:
            continue

        entries.append(
            {
                "text": line_text,
                "bbox": line_bbox,
                "line_span": line_span,
                "raw_words": raw_line.get("words") if isinstance(raw_line.get("words"), list) else [],
                "source_text": source_text,
            }
        )

    return entries


def _build_llamaparse_table_line_context_entries(
    source_rows: list[Any],
    raw_rows: list[Any],
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for source_row, grounding_row in zip(source_rows, raw_rows, strict=False):
        if not isinstance(source_row, list) or not isinstance(grounding_row, list):
            continue
        for source_cell, grounding_cell in zip(source_row, grounding_row, strict=False):
            if not isinstance(grounding_cell, dict):
                continue

            cell_text = _coerce_llamaparse_cell_text(source_cell)
            if not cell_text:
                continue

            cell_lines = grounding_cell.get("lines")
            if isinstance(cell_lines, list):
                entries.extend(_build_llamaparse_line_context_entries(cell_text, cell_lines))

    return entries


def _resolve_llamaparse_grounding_source_text(raw_node: dict[str, Any], grounding: dict[str, Any]) -> str:
    source_name = grounding.get("source")
    if source_name == "caption":
        source_text = raw_node.get("caption")
    elif source_name == "value":
        source_text = raw_node.get("value")
    else:
        source_text = raw_node.get("md")

    if isinstance(source_text, str) and source_text:
        return source_text

    for candidate_key in ("value", "md", "caption", "html"):
        candidate = raw_node.get(candidate_key)
        if isinstance(candidate, str) and candidate:
            return candidate

    return ""


def _build_llamaparse_word_units(
    line_context: dict[str, Any],
    *,
    page_width: float,
    page_height: float,
    order_index: int,
) -> list[_GranularTextUnit]:
    source_text = str(line_context.get("source_text") or "")
    line_span = _coerce_span(line_context.get("line_span"))
    raw_words = line_context.get("raw_words")
    if not source_text or line_span is None or not isinstance(raw_words, list):
        return []

    units: list[_GranularTextUnit] = []
    for token_start, token_end in _iter_token_spans(source_text, line_span):
        matching_word_boxes: list[dict[str, Any]] = []
        for raw_word in raw_words:
            if not isinstance(raw_word, dict):
                continue
            word_span = _coerce_span(raw_word.get("span"))
            word_bbox = raw_word.get("bbox")
            if word_span is None or not isinstance(word_bbox, dict):
                continue
            if word_span[1] <= token_start or word_span[0] >= token_end:
                continue
            matching_word_boxes.append(word_bbox)

        if not matching_word_boxes:
            continue

        word_text = _normalize_llamaparse_grounded_text(_slice_span_text(source_text, (token_start, token_end)))
        if not word_text:
            continue

        merged_bbox = _merge_llamaparse_bboxes(matching_word_boxes)
        normalized_bbox = _normalize_grounded_bbox(
            merged_bbox,
            page_width=page_width,
            page_height=page_height,
        )
        if normalized_bbox is None:
            continue

        units.append(
            _GranularTextUnit(
                text=word_text,
                bbox=normalized_bbox,
                order_index=order_index,
            )
        )

    return units


def _coerce_span(raw_span: Any) -> tuple[int, int] | None:
    if not isinstance(raw_span, list | tuple) or len(raw_span) != 2:
        return None
    try:
        start = int(raw_span[0])
        end = int(raw_span[1])
    except (TypeError, ValueError):
        return None
    if end <= start:
        return None
    return (start, end)


def _slice_span_text(source_text: str, span: tuple[int, int]) -> str:
    start = max(span[0], 0)
    source_bytes = source_text.encode("utf-8")
    end = min(span[1], len(source_bytes))
    if end <= start:
        return ""
    return source_bytes[start:end].decode("utf-8", errors="ignore")


def _normalize_llamaparse_grounded_text(text: str) -> str:
    normalized = text.replace("<br/>", "\n").replace("<br />", "\n")
    if "<" in normalized and ">" in normalized:
        normalized = extract_text_from_html(normalized)
    return normalized.strip()


def _coerce_llamaparse_cell_text(source_cell: Any) -> str:
    if isinstance(source_cell, str):
        return source_cell
    if isinstance(source_cell, dict):
        for key in ("value", "md", "text", "html"):
            value = source_cell.get(key)
            if isinstance(value, str) and value:
                return value
    return ""


def _iter_token_spans(source_text: str, line_span: tuple[int, int]) -> list[tuple[int, int]]:
    line_text = _slice_span_text(source_text, line_span)
    return [
        (
            line_span[0] + len(line_text[: match.start()].encode("utf-8")),
            line_span[0] + len(line_text[: match.end()].encode("utf-8")),
        )
        for match in re.finditer(r"\S+", line_text, flags=re.UNICODE)
    ]


def _merge_llamaparse_bboxes(raw_bboxes: list[dict[str, Any]]) -> dict[str, float]:
    x1 = min(float(bbox.get("x", 0.0)) for bbox in raw_bboxes)
    y1 = min(float(bbox.get("y", 0.0)) for bbox in raw_bboxes)
    x2 = max(float(bbox.get("x", 0.0)) + float(bbox.get("w", 0.0)) for bbox in raw_bboxes)
    y2 = max(float(bbox.get("y", 0.0)) + float(bbox.get("h", 0.0)) for bbox in raw_bboxes)
    merged = {"x": x1, "y": y1, "w": max(0.0, x2 - x1), "h": max(0.0, y2 - y1)}
    r_values = [bbox.get("r") for bbox in raw_bboxes]
    if r_values and all(isinstance(value, int | float) for value in r_values):
        first = float(cast(int | float, r_values[0]))
        if all(abs(float(cast(int | float, value)) - first) <= 1e-6 for value in r_values):
            merged["r"] = first
    return merged


def _dedupe_granular_units(units: list[_GranularTextUnit]) -> list[_GranularTextUnit]:
    deduped: list[_GranularTextUnit] = []
    seen: set[tuple[str, float, float, float, float]] = set()
    for unit in units:
        key = (
            unit.text,
            round(unit.bbox.x, 6),
            round(unit.bbox.y, 6),
            round(unit.bbox.w, 6),
            round(unit.bbox.h, 6),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(unit)
    return deduped


def _normalize_grounded_bbox(
    bbox_payload: Any,
    *,
    page_width: float,
    page_height: float,
) -> _GranularSegment | None:
    if not isinstance(bbox_payload, dict):
        return None

    x = bbox_payload.get("x")
    y = bbox_payload.get("y")
    w = bbox_payload.get("w")
    h = bbox_payload.get("h")
    if not all(isinstance(value, (int, float)) for value in (x, y, w, h)):
        return None
    x_num = float(cast(int | float, x))
    y_num = float(cast(int | float, y))
    w_num = float(cast(int | float, w))
    h_num = float(cast(int | float, h))
    raw_r = bbox_payload.get("r")

    return _GranularSegment(
        x=x_num / page_width,
        y=y_num / page_height,
        w=w_num / page_width,
        h=h_num / page_height,
        r=float(raw_r) if isinstance(raw_r, int | float) else None,
    )


def _build_textract_granular_pages(textract_response: dict[str, Any]) -> list[_GranularPage]:
    blocks = textract_response.get("Blocks")
    if not isinstance(blocks, list):
        return []

    pages: dict[int, _GranularPage] = {}
    for block_index, block in enumerate(blocks):
        if not isinstance(block, dict):
            continue

        block_type = block.get("BlockType")
        if block_type not in {"LINE", "WORD"}:
            continue

        page_number = int(block.get("Page", 1))
        geometry = block.get("Geometry", {})
        bbox = geometry.get("BoundingBox", {}) if isinstance(geometry, dict) else {}
        left = float(bbox.get("Left", 0.0))
        top = float(bbox.get("Top", 0.0))
        width = float(bbox.get("Width", 0.0))
        height = float(bbox.get("Height", 0.0))
        text = str(block.get("Text", "") or "")
        if not text:
            continue

        unit = _GranularTextUnit(
            text=text,
            bbox=_GranularSegment(x=left, y=top, w=width, h=height),
            order_index=block_index,
        )

        page = pages.setdefault(page_number, _GranularPage(page_number=page_number, lines=[], words=[]))
        if block_type == "LINE":
            page.lines.append(unit)
        else:
            page.words.append(unit)

    return [pages[page_number] for page_number in sorted(pages)]


def _build_azure_di_granular_pages(raw_output: dict[str, Any]) -> list[_GranularPage]:
    raw_pages = raw_output.get("pages")
    if not isinstance(raw_pages, list):
        return []

    granular_pages: list[_GranularPage] = []
    for page_data in raw_pages:
        if not isinstance(page_data, dict):
            continue

        page_number = int(page_data.get("page_number", 1))
        page_width = float(page_data.get("width", 1.0))
        page_height = float(page_data.get("height", 1.0))

        line_units = _build_azure_di_granular_units(
            page_data.get("lines"),
            page_width=page_width,
            page_height=page_height,
            text_key="content",
        )
        word_units = _build_azure_di_granular_units(
            page_data.get("words"),
            page_width=page_width,
            page_height=page_height,
            text_key="content",
        )

        if not line_units and not word_units:
            continue

        granular_pages.append(
            _GranularPage(
                page_number=page_number,
                lines=line_units,
                words=word_units,
            )
        )

    return granular_pages


def _build_azure_di_granular_units(
    raw_units: Any,
    *,
    page_width: float,
    page_height: float,
    text_key: str,
) -> list[_GranularTextUnit]:
    if not isinstance(raw_units, list):
        return []

    units: list[_GranularTextUnit] = []
    for index, raw_unit in enumerate(raw_units):
        if not isinstance(raw_unit, dict):
            continue

        polygon = raw_unit.get("polygon")
        if not isinstance(polygon, list) or len(polygon) < 8:
            continue

        text = str(raw_unit.get(text_key, "") or "")
        if not text:
            continue

        box = polygon_to_literal_xywh_r(
            polygon,
            page_width=page_width,
            page_height=page_height,
        )
        if box is None:
            continue
        units.append(
            _GranularTextUnit(
                text=text,
                bbox=_GranularSegment(x=box.x, y=box.y, w=box.w, h=box.h, r=box.r),
                order_index=index,
            )
        )

    return units


@register_layout_adapter("chunkr", priority=90)
class ChunkrLayoutAdapter(LayoutAdapter):
    """Adapter for Chunkr raw parse output (`output.chunks[].segments[]`)."""

    _label_adapter = ChunkrLayoutDetLabelAdapter()

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        raw_output = inference_result.raw_output
        if not isinstance(raw_output, dict):
            return False
        output = raw_output.get("output")
        if not isinstance(output, dict):
            return False
        return isinstance(output.get("chunks"), list)

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        raw_output = inference_result.raw_output
        if not isinstance(raw_output, dict):
            raise ValueError("Chunkr adapter requires dict raw_output")

        chunks = raw_output.get("output", {}).get("chunks", [])
        if not isinstance(chunks, list):
            raise ValueError("Chunkr adapter requires raw_output.output.chunks")

        inferred_page_number = _infer_page_number_from_example_id(inference_result.request.example_id)
        predictions: list[LayoutPrediction] = []
        output_width = 0
        output_height = 0

        for chunk in chunks:
            if not isinstance(chunk, dict):
                continue
            segments = chunk.get("segments")
            if not isinstance(segments, list):
                continue

            for segment in segments:
                if not isinstance(segment, dict):
                    continue

                page_number = int(segment.get("page_number", 1))
                # Chunkr single-page inference artifacts frequently report page_number=1,
                # while benchmark example IDs keep original doc page (e.g., "..._page136_...").
                # Use inferred page for this case so cross-evaluation page filtering works.
                if inferred_page_number is not None and page_number == 1:
                    page_number = inferred_page_number
                if page_filter is not None and page_number != page_filter:
                    continue

                segment_label = segment.get("segment_type")
                if not isinstance(segment_label, str):
                    continue

                bbox_data = segment.get("bbox") or {}
                left = float(bbox_data.get("left", 0.0))
                top = float(bbox_data.get("top", 0.0))
                width = float(bbox_data.get("width", 0.0))
                height = float(bbox_data.get("height", 0.0))
                bbox_xyxy = [left, top, left + width, top + height]

                if self._label_adapter.to_canonical(segment_label) is None:
                    raise UnknownRawLayoutLabelError(f"Unknown Chunkr raw layout label '{segment_label}'")

                if output_width == 0:
                    output_width = int(segment.get("page_width", 0))
                    output_height = int(segment.get("page_height", 0))

                html = segment.get("html")
                text = segment.get("content") or segment.get("text")
                content = None
                is_table_segment = segment_label.strip().lower() == "table"
                if is_table_segment:
                    if isinstance(html, str) and html:
                        content = LayoutTableContent(html=html)
                    elif isinstance(text, str) and text:
                        content = LayoutTextContent(text=text)  # type: ignore[assignment]
                else:
                    if isinstance(text, str) and text:
                        content = LayoutTextContent(text=text)  # type: ignore[assignment]
                    elif isinstance(html, str) and html:
                        # Fallback when provider omits plain text but includes HTML.
                        content = LayoutTextContent(text=html)  # type: ignore[assignment]

                predictions.append(
                    LayoutPrediction(
                        bbox=bbox_xyxy,
                        score=float(segment.get("confidence", 1.0)),
                        label=segment_label,
                        page=page_number,
                        content=content,
                        provider_metadata={
                            "segment_id": segment.get("segment_id"),
                            "order_index": len(predictions),
                        },
                    )
                )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.CHUNKR,
            image_width=max(output_width, 1),
            image_height=max(output_height, 1),
            predictions=predictions,
        )


@register_layout_adapter("dots_ocr_parse", priority=90)
class DotsOcrLayoutAdapter(LayoutAdapter):
    """Adapter that extracts LayoutOutput from dots.ocr ParseOutput.layout_pages.

    This enables cross-evaluation: a single dots.ocr PARSE pipeline can be
    evaluated against both parse and layout detection datasets, following the
    same pattern as LlamaParse's ``ours_agentic`` pipeline.
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput):
            return False
        if not inference_result.output.layout_pages:
            return False
        # Distinguish from LlamaParse by checking raw_output for dots.ocr markers
        raw_output = inference_result.raw_output
        if isinstance(raw_output, dict):
            prompt_mode = raw_output.get("prompt_mode", "")
            return isinstance(prompt_mode, str) and prompt_mode.startswith("prompt_layout")
        return False

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        # Handle synthetic LayoutOutput results (e.g. from cross-eval runner)
        if isinstance(inference_result.output, LayoutOutput):
            return filter_layout_output(inference_result.output, page_filter)

        if not isinstance(inference_result.output, ParseOutput):
            raise ValueError("DotsOcrLayoutAdapter requires ParseOutput or LayoutOutput")

        layout_pages = inference_result.output.layout_pages
        if not layout_pages:
            raise ValueError("DotsOcrLayoutAdapter requires non-empty layout_pages")

        first_page = layout_pages[0]
        output_width = int(first_page.width or 1)
        output_height = int(first_page.height or 1)

        predictions: list[LayoutPrediction] = []

        for lp in layout_pages:
            page_number = lp.page_number
            if page_filter is not None and page_number != page_filter:
                continue

            page_w = float(lp.width or output_width)
            page_h = float(lp.height or output_height)

            for item in lp.items:
                for seg in item.layout_segments:
                    label = seg.label or item.type or "Text"

                    # Convert normalized [0,1] xywh → pixel xyxy
                    x1 = seg.x * page_w
                    y1 = seg.y * page_h
                    x2 = (seg.x + seg.w) * page_w
                    y2 = (seg.y + seg.h) * page_h

                    content = _build_dots_ocr_content(label, item.value)

                    predictions.append(
                        LayoutPrediction(
                            bbox=[x1, y1, x2, y2],
                            r=seg.r,
                            score=float(1.0 if seg.confidence is None else seg.confidence),
                            label=label,
                            page=page_number,
                            content=content,
                            provider_metadata={
                                "order_index": len(predictions),
                            },
                        )
                    )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.DOTS_OCR,
            image_width=max(output_width, 1),
            image_height=max(output_height, 1),
            predictions=predictions,
            layout_pages=[page.model_copy(update={"items": []}) for page in layout_pages],
        )


def _build_docling_parse_content(item_type: str, text: str) -> LayoutTextContent | LayoutTableContent | None:
    """Build content object for Docling parse-derived layout items."""
    if not text:
        return None
    if item_type == "table":
        return LayoutTableContent(html=text)
    return LayoutTextContent(text=text)


@register_layout_adapter("docling_parse", "docling_serve", priority=90)
class DoclingParseLayoutAdapter(LayoutAdapter):
    """Adapter that extracts LayoutOutput from Docling ParseOutput.layout_pages."""

    def __init__(self) -> None:
        self._current_layout_pages: list[Any] | None = None

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput):
            return False
        if not inference_result.output.layout_pages:
            return False
        raw_output = inference_result.raw_output
        return isinstance(raw_output, dict) and isinstance(raw_output.get("docling_document"), dict)

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        if isinstance(inference_result.output, LayoutOutput):
            return filter_layout_output(inference_result.output, page_filter)

        if not isinstance(inference_result.output, ParseOutput):
            raise ValueError("DoclingParseLayoutAdapter requires ParseOutput or LayoutOutput")

        layout_pages = inference_result.output.layout_pages
        if not layout_pages:
            raise ValueError("DoclingParseLayoutAdapter requires non-empty layout_pages")

        selected_pages = [lp for lp in layout_pages if page_filter is None or lp.page_number == page_filter]
        reference_page = selected_pages[0] if selected_pages else layout_pages[0]
        output_width = int(reference_page.width or 1)
        output_height = int(reference_page.height or 1)
        self._current_layout_pages = layout_pages

        predictions: list[LayoutPrediction] = []
        markdown_parts: list[str] = []

        for lp in layout_pages:
            page_number = lp.page_number
            if page_filter is not None and page_number != page_filter:
                continue

            page_w = float(lp.width or output_width)
            page_h = float(lp.height or output_height)
            if lp.md:
                markdown_parts.append(lp.md)

            for item_idx, item in enumerate(lp.items):
                segments = item.layout_segments or ([item.bbox] if item.bbox is not None else [])
                for segment_idx, seg in enumerate(segments):
                    label = seg.label or item.type or "text"
                    x1 = seg.x * page_w
                    y1 = seg.y * page_h
                    x2 = (seg.x + seg.w) * page_w
                    y2 = (seg.y + seg.h) * page_h

                    predictions.append(
                        LayoutPrediction(
                            bbox=[x1, y1, x2, y2],
                            r=seg.r,
                            score=float(1.0 if seg.confidence is None else seg.confidence),
                            label=label,
                            page=page_number,
                            content=_build_docling_parse_content(item.type, item.value),
                            provider_metadata={
                                "order_index": len(predictions),
                                "item_index": item_idx,
                                "segment_index": segment_idx,
                            },
                        )
                    )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.DOCLING_PARSE_LAYOUT,
            image_width=max(output_width, 1),
            image_height=max(output_height, 1),
            predictions=predictions,
            layout_pages=[page.model_copy(update={"items": []}) for page in layout_pages],
            markdown="\n\n".join(markdown_parts),
        )

    def to_attribution_blocks(
        self,
        layout_output: LayoutOutput,
        *,
        page_number: int,
        test_case: TestCase | None = None,
    ) -> list[PredBlock]:
        del test_case
        if self._current_layout_pages is None:
            return super().to_attribution_blocks(layout_output, page_number=page_number, test_case=None)

        layout_pages = self._current_layout_pages
        page = next((lp for lp in layout_pages if lp.page_number == page_number), None)
        if page is None:
            return []

        blocks: list[PredBlock] = []
        for item_index, item in enumerate(page.items):
            segments = item.layout_segments
            if not segments:
                continue

            for seg in segments:
                label = seg.label or item.type or "unknown"
                block_type = item.type or "text"
                if (item.type or "").strip().lower() == "table":
                    raw_text = extract_text_from_html(item.value)
                else:
                    raw_text = item.value or ""
                    if (
                        isinstance(seg.start_index, int)
                        and isinstance(seg.end_index, int)
                        and seg.end_index >= seg.start_index
                    ):
                        raw_text = raw_text[seg.start_index : seg.end_index + 1]

                normalized_text = normalize_attribution_text(raw_text)
                blocks.append(
                    PredBlock(
                        bbox_xyxy=[seg.x, seg.y, seg.x + seg.w, seg.y + seg.h],
                        r=seg.r,
                        page_width=page.width if page.width is not None else layout_output.image_width,
                        page_height=page.height if page.height is not None else layout_output.image_height,
                        block_type=block_type,
                        label=label,
                        text=raw_text,
                        normalized_text=normalized_text,
                        tokens=tokenize(normalized_text),
                        order_index=item_index,
                    )
                )

        return blocks


@register_layout_adapter("qwen3vl_layout", priority=90)
class Qwen3VLLayoutAdapter(LayoutAdapter):
    """Adapter that extracts LayoutOutput from Qwen3-VL ParseOutput.layout_pages.

    Enables cross-evaluation: the ``qwen3vl_layout`` PARSE pipeline can be
    evaluated against layout detection datasets using the bboxes from
    the structured JSON output.
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput):
            return False
        if not inference_result.output.layout_pages:
            return False
        raw_output = inference_result.raw_output
        if isinstance(raw_output, dict):
            return "items" in raw_output and "raw_content" in raw_output
        return False

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        return _parse_with_layout_to_layout_output(
            inference_result, model=LayoutDetectionModel.QWEN3_VL_8B, page_filter=page_filter
        )


def _canonical_to_core(label: str) -> CanonicalLabel | None:
    try:
        return CANONICAL_TO_CORE.get(CanonicalLabel(label))
    except ValueError:
        return None


def _parse_with_layout_to_layout_output(
    inference_result: InferenceResult,
    *,
    model: LayoutDetectionModel,
    page_filter: int | None = None,
) -> LayoutOutput:
    """Shared conversion for LLM parse_with_layout adapters (Google/OpenAI/Anthropic).

    Canonical17 labels outside Core11 (``Code``, ``Document Index``, ...) map to their Core11 class; passed
    through, the label mapper would reject the whole page.
    """
    # Handle LayoutOutput (e.g. from multi-task re-evaluation)
    if isinstance(inference_result.output, LayoutOutput):
        return filter_layout_output(inference_result.output, page_filter)

    if not isinstance(inference_result.output, ParseOutput):
        out_type = type(inference_result.output).__name__
        raise ValueError(f"parse_with_layout adapter requires ParseOutput or LayoutOutput, got {out_type}")

    layout_pages = inference_result.output.layout_pages
    if not layout_pages:
        raise ValueError("parse_with_layout adapter requires non-empty layout_pages")

    first_page = layout_pages[0]
    output_width = int(first_page.width or 1)
    output_height = int(first_page.height or 1)

    predictions: list[LayoutPrediction] = []

    for lp in layout_pages:
        page_number = lp.page_number
        if page_filter is not None and page_number != page_filter:
            continue

        page_w = float(lp.width or output_width)
        page_h = float(lp.height or output_height)

        for item in lp.items:
            for seg in item.layout_segments:
                str_label = seg.label or item.type or "Text"

                lookup_key = str_label.lower().replace("-", "_")
                qwen_enum = QWEN3VL_STR_TO_LABEL.get(lookup_key)
                if qwen_enum is None:
                    core = _canonical_to_core(str_label)
                    if core is not None:
                        qwen_enum = QWEN3VL_STR_TO_LABEL.get(core.value.lower().replace("-", "_"))
                int_label = str(int(qwen_enum)) if qwen_enum is not None else str_label

                # Convert normalized [0,1] xywh -> pixel xyxy
                x1 = seg.x * page_w
                y1 = seg.y * page_h
                x2 = (seg.x + seg.w) * page_w
                y2 = (seg.y + seg.h) * page_h

                content = _build_dots_ocr_content(str_label, item.value)

                predictions.append(
                    LayoutPrediction(
                        bbox=[x1, y1, x2, y2],
                        r=seg.r,
                        score=float(1.0 if seg.confidence is None else seg.confidence),
                        label=int_label,
                        page=page_number,
                        content=content,
                        provider_metadata={
                            "order_index": len(predictions),
                        },
                    )
                )

    return LayoutOutput(
        task_type="layout_detection",
        example_id=inference_result.request.example_id,
        pipeline_name=inference_result.pipeline_name,
        model=model,
        image_width=max(output_width, 1),
        image_height=max(output_height, 1),
        predictions=predictions,
        layout_pages=[page.model_copy(update={"items": []}) for page in layout_pages],
    )


@register_layout_adapter("google", priority=90)
class GoogleLayoutAdapter(LayoutAdapter):
    """Adapter that extracts LayoutOutput from Google Gemini ParseOutput.layout_pages.

    Enables cross-evaluation: the ``gemini_*_parse_with_layout`` PARSE pipelines
    can be evaluated against layout detection datasets using the bboxes from
    the div-wrapped output.
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput):
            return False
        if not inference_result.output.layout_pages:
            return False
        raw_output = inference_result.raw_output
        if isinstance(raw_output, dict):
            model = raw_output.get("model", "")
            return (
                raw_output.get("mode") == "parse_with_layout" and isinstance(model, str) and model.startswith("gemini")
            )
        return False

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        return _parse_with_layout_to_layout_output(
            inference_result,
            model=LayoutDetectionModel.GEMINI_LAYOUT,
            page_filter=page_filter,
        )


@register_layout_adapter("gemma4", priority=90)
class Gemma4LayoutAdapter(LayoutAdapter):
    """Adapter that extracts LayoutOutput from Gemma 4 ParseOutput.layout_pages.

    Enables cross-evaluation: the ``gemma4_*_vllm_with_layout`` PARSE pipelines
    can be evaluated against layout detection datasets using the bboxes from
    the structured layout output.
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput):
            return False
        if not inference_result.output.layout_pages:
            return False
        raw_output = inference_result.raw_output
        if isinstance(raw_output, dict):
            prompt_mode = raw_output.get("prompt_mode", "")
            config = raw_output.get("_config", {})
            model = config.get("model", "") if isinstance(config, dict) else ""
            return prompt_mode == "layout" and isinstance(model, str) and model.startswith("gemma")
        return False

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        return _parse_with_layout_to_layout_output(
            inference_result,
            model=LayoutDetectionModel.GEMMA4_LAYOUT,
            page_filter=page_filter,
        )


@register_layout_adapter("hunyuanocr", priority=90)
class HunyuanOcrLayoutAdapter(LayoutAdapter):
    """Project normalized segments into each page's physical coordinate frame."""

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput):
            return False
        if not inference_result.output.layout_pages:
            return False
        raw_output = inference_result.raw_output
        if not isinstance(raw_output, dict):
            return False
        config = raw_output.get("_config", {})
        if not isinstance(config, dict):
            return False
        return config.get("served_model_name") == "tencent/HunyuanOCR"

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        if isinstance(inference_result.output, LayoutOutput):
            return filter_layout_output(inference_result.output, page_filter)
        if not isinstance(inference_result.output, ParseOutput):
            raise ValueError("HunyuanOcrLayoutAdapter requires ParseOutput or LayoutOutput")
        if not inference_result.output.layout_pages:
            raise ValueError("HunyuanOcrLayoutAdapter requires non-empty layout_pages")

        layout_pages = inference_result.output.layout_pages
        output_width = layout_pages[0].width or 1
        output_height = layout_pages[0].height or 1
        predictions: list[LayoutPrediction] = []
        for page in inference_result.output.layout_pages:
            if page_filter is not None and page.page_number != page_filter:
                continue
            page_width = page.width or output_width
            page_height = page.height or output_height
            for item in page.items:
                segments = item.layout_segments or ([item.bbox] if item.bbox is not None else [])
                for segment in segments:
                    if segment is None:
                        continue
                    label = segment.label or item.type or "Text"
                    predictions.append(
                        LayoutPrediction(
                            bbox=[
                                segment.x * page_width,
                                segment.y * page_height,
                                (segment.x + segment.w) * page_width,
                                (segment.y + segment.h) * page_height,
                            ],
                            r=segment.r,
                            score=segment.confidence if segment.confidence is not None else 1.0,
                            label=label,
                            page=page.page_number,
                            content=_build_dots_ocr_content(label, item.value),
                            provider_metadata={"order_index": len(predictions)},
                        )
                    )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.HUNYUANOCR_LAYOUT,
            image_width=int(output_width),
            image_height=int(output_height),
            predictions=predictions,
            layout_pages=[page.model_copy(update={"items": []}) for page in layout_pages],
            markdown=inference_result.output.markdown,
        )


@register_layout_adapter("deepseek", priority=90)
class DeepSeekLayoutAdapter(LayoutAdapter):
    """Adapter that extracts LayoutOutput from DeepSeek ParseOutput.layout_pages.

    Enables cross-evaluation: the ``deepseek_*_parse_with_layout`` PARSE
    pipelines can be evaluated against layout detection datasets using the
    bboxes from the div-wrapped output. DeepSeek emits the same
    ``<div data-bbox data-label>`` shape as the other OpenAI-compatible VLM
    parse providers, so it reuses that layout model tag.
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput):
            return False
        if not inference_result.output.layout_pages:
            return False
        raw_output = inference_result.raw_output
        if not isinstance(raw_output, dict):
            return False
        model = raw_output.get("model", "")
        return isinstance(model, str) and model.startswith("deepseek-")

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        return _parse_with_layout_to_layout_output(
            inference_result,
            model=LayoutDetectionModel.OPENAI_COMPATIBLE_VLM_LAYOUT,
            page_filter=page_filter,
        )


@register_layout_adapter("tencent_hy", priority=90)
class TencentHYLayoutAdapter(DeepSeekLayoutAdapter):
    """Adapter for the Tencent Hy (TokenHub) ``parse_with_layout`` pipelines.

    The provider reuses the DeepSeek parse path, so its output has the same
    ``<div data-bbox data-label>`` layout but a ``hy*`` model id, which no
    other adapter matches.
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput):
            return False
        if not inference_result.output.layout_pages:
            return False
        raw_output = inference_result.raw_output
        if not isinstance(raw_output, dict):
            return False
        model = raw_output.get("model", "")
        return isinstance(model, str) and model.startswith("hy") and raw_output.get("mode") == "parse_with_layout"


@register_layout_adapter("nemotron_parse_3_5", priority=90)
class NemotronParse35LayoutAdapter(HunyuanOcrLayoutAdapter):
    """Project Nemotron 3.5 Parse ``layout_pages`` like HunyuanOCR: Canonical17 labels kept as strings.

    Resolved by provider key only. Without it, attribution falls back to the
    LlamaParse adapter, which rejects the model's labels.
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        return False

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        layout_output = super().to_layout_output(inference_result, page_filter=page_filter)
        return layout_output.model_copy(update={"model": LayoutDetectionModel.NEMOTRON_PARSE_LAYOUT})


@register_layout_adapter("unlimitedocr2", priority=90)
class UnlimitedOcr2LayoutAdapter(HunyuanOcrLayoutAdapter):
    """Project Unlimited-OCR 2 ``layout_pages`` like HunyuanOCR: Canonical17 labels kept as strings.

    Resolved by provider key only. Without it, attribution falls back to the
    LlamaParse adapter, which reads the normalized boxes as pixels.
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        return False

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        layout_output = super().to_layout_output(inference_result, page_filter=page_filter)
        return layout_output.model_copy(update={"model": LayoutDetectionModel.UNLIMITED_OCR_2_LAYOUT})


@register_layout_adapter("ovisocr3", priority=90)
class OvisOcr3LayoutAdapter(HunyuanOcrLayoutAdapter):
    """Project OvisOCR3 ``layout_pages`` like HunyuanOCR: Canonical17 labels kept as strings.

    Resolved by provider key only. Without it, attribution falls back to the
    LlamaParse adapter, which reads the normalized boxes as pixels.
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        return False

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        layout_output = super().to_layout_output(inference_result, page_filter=page_filter)
        return layout_output.model_copy(update={"model": LayoutDetectionModel.OVISOCR3_LAYOUT})


@register_layout_adapter("openai", priority=90)
class OpenAILayoutAdapter(LayoutAdapter):
    """Adapter that extracts LayoutOutput from OpenAI ParseOutput.layout_pages.

    Enables cross-evaluation: the ``openai_*_parse_with_layout`` PARSE pipelines
    can be evaluated against layout detection datasets using the bboxes from
    the div-wrapped output.
    """

    # OpenAI model prefixes (gpt-*, o3-*, o4-*, etc.)
    _OPENAI_PREFIXES = ("gpt", "o3", "o4")

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput):
            return False
        if not inference_result.output.layout_pages:
            return False
        raw_output = inference_result.raw_output
        if isinstance(raw_output, dict):
            model = raw_output.get("model", "")
            return (
                raw_output.get("mode") == "parse_with_layout"
                and isinstance(model, str)
                and any(model.startswith(p) for p in cls._OPENAI_PREFIXES)
            )
        return False

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        return _parse_with_layout_to_layout_output(
            inference_result,
            model=LayoutDetectionModel.OPENAI_LAYOUT,
            page_filter=page_filter,
        )


@register_layout_adapter("anthropic_haiku", "anthropic", priority=90)
class AnthropicLayoutAdapter(LayoutAdapter):
    """Adapter that extracts LayoutOutput from Anthropic ParseOutput.layout_pages.

    Enables cross-evaluation: Anthropic ``parse_with_layout`` PARSE pipelines
    can be evaluated against layout detection datasets using the bboxes from
    the div-wrapped output.
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput):
            return False
        if not inference_result.output.layout_pages:
            return False
        raw_output = inference_result.raw_output
        if isinstance(raw_output, dict):
            model = raw_output.get("model", "")
            return (
                raw_output.get("mode") == "parse_with_layout" and isinstance(model, str) and model.startswith("claude")
            )
        return False

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        return _parse_with_layout_to_layout_output(
            inference_result,
            model=LayoutDetectionModel.ANTHROPIC_LAYOUT,
            page_filter=page_filter,
        )


@register_layout_adapter("meta", priority=90)
class MetaLayoutAdapter(OpenAILayoutAdapter):
    """Extract LayoutOutput from the Meta Muse ``parse_with_layout*`` PARSE pipelines.

    The ``meta`` provider parses through the OpenAI provider's Responses layout path, so
    its ``layout_pages`` match OpenAI's. The key must stay registered: the matcher fallback
    resolves these results to ``LlamaParseLayoutAdapter``, which reads the empty item ``md``
    and scores every element's attribution as 0.
    """


@register_layout_adapter("reducto", priority=90)
class ReductoLayoutAdapter(LayoutAdapter):
    """Adapter that extracts LayoutOutput from Reducto ParseOutput.layout_pages.

    Enables cross-evaluation: the ``reducto`` PARSE pipeline can be evaluated
    against layout detection datasets using the block-level bboxes from the
    Reducto API response.
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput):
            return False
        if not inference_result.output.layout_pages:
            return False
        # Identify Reducto by checking raw_output for Reducto-specific markers
        raw_output = inference_result.raw_output
        if isinstance(raw_output, dict):
            config = raw_output.get("_config", {})
            return isinstance(config, dict) and "ocr_system" in config
        return False

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        # Handle synthetic LayoutOutput results (e.g. from cross-eval runner)
        if isinstance(inference_result.output, LayoutOutput):
            return filter_layout_output(inference_result.output, page_filter)

        if not isinstance(inference_result.output, ParseOutput):
            raise ValueError("ReductoLayoutAdapter requires ParseOutput or LayoutOutput")

        layout_pages = inference_result.output.layout_pages
        if not layout_pages:
            raise ValueError("ReductoLayoutAdapter requires non-empty layout_pages")

        first_page = layout_pages[0]
        output_width = int(first_page.width or 1)
        output_height = int(first_page.height or 1)

        predictions: list[LayoutPrediction] = []

        for lp in layout_pages:
            page_number = lp.page_number
            if page_filter is not None and page_number != page_filter:
                continue

            page_w = float(lp.width or output_width)
            page_h = float(lp.height or output_height)

            for item in lp.items:
                for seg in item.layout_segments:
                    label = seg.label or item.type or "Text"

                    # Convert normalized [0,1] xywh → pixel xyxy
                    x1 = seg.x * page_w
                    y1 = seg.y * page_h
                    x2 = (seg.x + seg.w) * page_w
                    y2 = (seg.y + seg.h) * page_h

                    content = _build_vendor_content(label, item.value)

                    predictions.append(
                        LayoutPrediction(
                            bbox=[x1, y1, x2, y2],
                            r=seg.r,
                            score=float(1.0 if seg.confidence is None else seg.confidence),
                            label=label,
                            page=page_number,
                            content=content,
                            provider_metadata={
                                "order_index": len(predictions),
                            },
                        )
                    )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.REDUCTO_LAYOUT,
            image_width=max(output_width, 1),
            image_height=max(output_height, 1),
            predictions=predictions,
            layout_pages=[page.model_copy(update={"items": []}) for page in layout_pages],
        )


@register_layout_adapter("oi_parser", priority=90)
class OIParserLayoutAdapter(LayoutAdapter):
    """Adapter that extracts LayoutOutput from oi-parser ParseOutput.layout_pages.

    Enables cross-evaluation: the ``oi_parser`` PARSE pipeline is scored against the
    layout-detection dataset using the block bboxes the API returns in
    ``output.layout_pages`` (absolute-pixel xywh + a raw label per item; label casing
    is canonicalized to Canonical17 by ``OIParserLabelMapper``).
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not (isinstance(inference_result.output, ParseOutput) and bool(inference_result.output.layout_pages)):
            return False
        # oi-parser's own raw response nests everything under "output" (see
        # normalize() below) and never carries a top-level "pages" list of
        # "elements", so this only ever excludes a genuinely kdl-shaped payload.
        return not _raw_output_page_field_is_list(inference_result.raw_output, "elements")

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        # Handle synthetic LayoutOutput results (e.g. from cross-eval re-runs).
        if isinstance(inference_result.output, LayoutOutput):
            return filter_layout_output(inference_result.output, page_filter)

        if not isinstance(inference_result.output, ParseOutput):
            raise ValueError("OIParserLayoutAdapter requires ParseOutput or LayoutOutput")

        layout_pages = inference_result.output.layout_pages
        if not layout_pages:
            # Doc produced markdown but no layout segments (e.g. a huge table whose
            # layout-detect response was truncated). Emit an EMPTY LayoutOutput so the
            # doc is still COUNTED (scores ~0 on layout) rather than erroring and being
            # dropped — dropping would inflate the average (anti-cheat concern).
            return LayoutOutput(
                task_type="layout_detection",
                example_id=inference_result.request.example_id,
                pipeline_name=inference_result.pipeline_name,
                model=LayoutDetectionModel.OI_PARSER_LAYOUT,
                image_width=1,
                image_height=1,
                predictions=[],
            )

        first_page = layout_pages[0]
        output_width = int(first_page.width or 1)
        output_height = int(first_page.height or 1)

        predictions: list[LayoutPrediction] = []

        for lp in layout_pages:
            page_number = lp.page_number
            if page_filter is not None and page_number != page_filter:
                continue

            for item in lp.items:
                for seg in item.layout_segments:
                    # Emit the raw API label; OIParserLabelMapper canonicalizes casing.
                    label = seg.label or item.type or "Text"

                    # oi-parser emits ABSOLUTE pixel xywh (in the page's width/height
                    # pixel space), so map straight to pixel xyxy — no [0,1] scaling.
                    x1 = seg.x
                    y1 = seg.y
                    x2 = seg.x + seg.w
                    y2 = seg.y + seg.h

                    content = _build_vendor_content(label, item.value)

                    predictions.append(
                        LayoutPrediction(
                            bbox=[x1, y1, x2, y2],
                            r=seg.r,
                            score=float(1.0 if seg.confidence is None else seg.confidence),
                            label=label,
                            page=page_number,
                            content=content,
                            provider_metadata={
                                "order_index": len(predictions),
                            },
                        )
                    )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.OI_PARSER_LAYOUT,
            image_width=max(output_width, 1),
            image_height=max(output_height, 1),
            predictions=predictions,
            layout_pages=[page.model_copy(update={"items": []}) for page in layout_pages],
        )


@register_layout_adapter("cohere_parse", priority=90)
class CohereParseLayoutAdapter(LayoutAdapter):
    """Adapter that extracts LayoutOutput from Cohere Parse ParseOutput.layout_pages.

    Enables cross-evaluation: the ``cohere_parse`` PARSE pipeline is scored against
    the layout-detection dataset using VE bounding boxes from the model output.

    Cohere Parse emits normalized [0,1] xywh coordinates and Canonical17 labels
    (Title, Table, Picture, etc.) in ``layout_pages``.
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not (isinstance(inference_result.output, ParseOutput) and bool(inference_result.output.layout_pages)):
            return False
        # KDL-family results also carry layout_pages, but their raw pages use
        # "elements" rather than Cohere's page-level markdown payload.
        return not _raw_output_page_field_is_list(inference_result.raw_output, "elements")

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        if isinstance(inference_result.output, LayoutOutput):
            if page_filter is None:
                return inference_result.output
            filtered = [p for p in inference_result.output.predictions if p.page == page_filter]
            return inference_result.output.model_copy(update={"predictions": filtered})

        if not isinstance(inference_result.output, ParseOutput):
            raise ValueError("CohereParseLayoutAdapter requires ParseOutput or LayoutOutput")

        layout_pages = inference_result.output.layout_pages
        if not layout_pages:
            return LayoutOutput(
                task_type="layout_detection",
                example_id=inference_result.request.example_id,
                pipeline_name=inference_result.pipeline_name,
                model=LayoutDetectionModel.COHERE_PARSE_LAYOUT,
                image_width=1,
                image_height=1,
                predictions=[],
            )

        first_page = layout_pages[0]
        output_width = int(first_page.width or 1)
        output_height = int(first_page.height or 1)

        predictions: list[LayoutPrediction] = []

        for lp in layout_pages:
            page_number = lp.page_number
            if page_filter is not None and page_number != page_filter:
                continue

            page_w = float(lp.width or output_width)
            page_h = float(lp.height or output_height)

            for item in lp.items:
                for seg in item.layout_segments:
                    label = seg.label or item.type or "Text"

                    # Cohere Parse VE coords are normalized to [0,1] (from a
                    # 0-1000 grid in the raw API output); convert to pixel xyxy
                    # using the page's pixel dimensions.
                    x1 = seg.x * page_w
                    y1 = seg.y * page_h
                    x2 = x1 + seg.w * page_w
                    y2 = y1 + seg.h * page_h

                    content = _build_vendor_content(label, item.value)

                    predictions.append(
                        LayoutPrediction(
                            bbox=[x1, y1, x2, y2],
                            score=float(seg.confidence or 1.0),
                            label=label,
                            page=page_number,
                            content=content,
                            provider_metadata={
                                "order_index": len(predictions),
                            },
                        )
                    )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.COHERE_PARSE_LAYOUT,
            image_width=max(output_width, 1),
            image_height=max(output_height, 1),
            predictions=predictions,
        )


@register_layout_adapter("databricks_ai_parse", priority=90)
class DatabricksAiParseLayoutAdapter(LayoutAdapter):
    """Adapter that extracts LayoutOutput from Databricks ai_parse_document
    ParseOutput.layout_pages (normalized [0,1] xywh + Canonical17 labels)."""

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        if isinstance(inference_result.output, LayoutOutput):
            return filter_layout_output(inference_result.output, page_filter)

        if not isinstance(inference_result.output, ParseOutput):
            raise ValueError("DatabricksAiParseLayoutAdapter requires ParseOutput or LayoutOutput")

        layout_pages = inference_result.output.layout_pages
        if not layout_pages:
            raise ValueError("DatabricksAiParseLayoutAdapter requires non-empty layout_pages")

        first_page = layout_pages[0]
        output_width = int(first_page.width or 1)
        output_height = int(first_page.height or 1)

        predictions: list[LayoutPrediction] = []
        for lp in layout_pages:
            page_number = lp.page_number
            if page_filter is not None and page_number != page_filter:
                continue

            page_w = float(lp.width or output_width)
            page_h = float(lp.height or output_height)

            for item in lp.items:
                for seg in item.layout_segments:
                    label = seg.label or item.type or "Text"

                    x1 = seg.x * page_w
                    y1 = seg.y * page_h
                    x2 = (seg.x + seg.w) * page_w
                    y2 = (seg.y + seg.h) * page_h

                    content = (
                        LayoutTableContent(html=item.html) if item.html else _build_vendor_content(label, item.value)
                    )

                    predictions.append(
                        LayoutPrediction(
                            bbox=[x1, y1, x2, y2],
                            r=seg.r,
                            score=float(seg.confidence) if seg.confidence is not None else 1.0,
                            label=label,
                            page=page_number,
                            content=content,
                            provider_metadata={
                                "order_index": len(predictions),
                            },
                        )
                    )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.DATABRICKS_LAYOUT,
            image_width=max(output_width, 1),
            image_height=max(output_height, 1),
            predictions=predictions,
            layout_pages=[page.model_copy(update={"items": []}) for page in layout_pages],
        )


@register_layout_adapter("anyformat", priority=90)
class AnyformatLayoutAdapter(LayoutAdapter):
    """Adapter that extracts LayoutOutput from anyformat ParseOutput.layout_pages
    (normalized [0,1] xywh + the API's block type as raw label; ``AnyformatLabelMapper``
    canonicalizes it)."""

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput) or not inference_result.output.layout_pages:
            return False
        raw_output = inference_result.raw_output
        return isinstance(raw_output, dict) and isinstance(raw_output.get("results"), dict)

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        if isinstance(inference_result.output, LayoutOutput):
            return filter_layout_output(inference_result.output, page_filter)

        if not isinstance(inference_result.output, ParseOutput):
            raise ValueError("AnyformatLayoutAdapter requires ParseOutput or LayoutOutput")

        layout_pages = inference_result.output.layout_pages
        if not layout_pages:
            return LayoutOutput(
                task_type="layout_detection",
                example_id=inference_result.request.example_id,
                pipeline_name=inference_result.pipeline_name,
                model=LayoutDetectionModel.ANYFORMAT_LAYOUT,
                image_width=1,
                image_height=1,
                predictions=[],
            )

        first_page = layout_pages[0]
        output_width = int(first_page.width or 1)
        output_height = int(first_page.height or 1)

        predictions: list[LayoutPrediction] = []
        for lp in layout_pages:
            if page_filter is not None and lp.page_number != page_filter:
                continue
            page_w = float(lp.width or output_width)
            page_h = float(lp.height or output_height)
            for item in lp.items:
                regions = getattr(item, "regions", None) or []
                region_texts = [r.text for r in regions if r.bbox is not None]
                segments = (
                    [r.bbox for r in regions if r.bbox is not None]
                    or item.layout_segments
                    or ([item.bbox] if item.bbox is not None else [])
                )
                for region_index, seg in enumerate(segments):
                    label = seg.label or item.type or "Text"
                    text = region_texts[region_index] if region_index < len(region_texts) else ""
                    if not text and len(segments) == 1:
                        text = item.value
                    predictions.append(
                        LayoutPrediction(
                            bbox=[seg.x * page_w, seg.y * page_h, (seg.x + seg.w) * page_w, (seg.y + seg.h) * page_h],
                            r=seg.r,
                            score=float(seg.confidence) if seg.confidence is not None else 1.0,
                            label=label,
                            page=lp.page_number,
                            content=_build_vendor_content(label, text) if text else None,
                            provider_metadata={"order_index": len(predictions)},
                        )
                    )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.ANYFORMAT_LAYOUT,
            image_width=max(output_width, 1),
            image_height=max(output_height, 1),
            predictions=predictions,
            layout_pages=[page.model_copy(update={"items": []}) for page in layout_pages],
        )


@register_layout_adapter("textract", priority=89)
class TextractLayoutAdapter(LayoutAdapter):
    """Adapter that extracts LayoutOutput from Textract ParseOutput.layout_pages.

    Enables cross-evaluation: the ``textract`` PARSE pipeline can be evaluated
    against layout detection datasets using the LAYOUT_* block bboxes from the
    Textract API response.
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput):
            return False
        if not inference_result.output.layout_pages:
            return False
        # Identify Textract by checking raw_output for textract_response key
        raw_output = inference_result.raw_output
        if isinstance(raw_output, dict):
            return "textract_response" in raw_output
        return False

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        if isinstance(inference_result.output, LayoutOutput):
            return filter_layout_output(inference_result.output, page_filter)

        if not isinstance(inference_result.output, ParseOutput):
            raise ValueError("TextractLayoutAdapter requires ParseOutput or LayoutOutput")

        layout_pages = inference_result.output.layout_pages
        if not layout_pages:
            raise ValueError("TextractLayoutAdapter requires non-empty layout_pages")

        first_page = layout_pages[0]
        output_width = int(first_page.width or 1)
        output_height = int(first_page.height or 1)

        predictions: list[LayoutPrediction] = []

        for lp in layout_pages:
            page_number = lp.page_number
            if page_filter is not None and page_number != page_filter:
                continue

            page_w = float(lp.width or output_width)
            page_h = float(lp.height or output_height)

            for item in lp.items:
                for seg in item.layout_segments:
                    label = seg.label or item.type or "Text"

                    # Convert normalized [0,1] xywh → pixel xyxy
                    x1 = seg.x * page_w
                    y1 = seg.y * page_h
                    x2 = (seg.x + seg.w) * page_w
                    y2 = (seg.y + seg.h) * page_h

                    content = _build_vendor_content(label, item.value)

                    predictions.append(
                        LayoutPrediction(
                            bbox=[x1, y1, x2, y2],
                            r=seg.r,
                            score=float(1.0 if seg.confidence is None else seg.confidence),
                            label=label,
                            page=page_number,
                            content=content,
                            provider_metadata={
                                "order_index": len(predictions),
                            },
                        )
                    )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.TEXTRACT_LAYOUT,
            image_width=max(output_width, 1),
            image_height=max(output_height, 1),
            predictions=predictions,
            layout_pages=[page.model_copy(update={"items": []}) for page in layout_pages],
        )

    def to_granular_pages(self, inference_result: InferenceResult) -> list[_GranularPage]:
        raw_output = inference_result.raw_output
        if not isinstance(raw_output, dict):
            return []
        textract_response = raw_output.get("textract_response")
        if not isinstance(textract_response, dict):
            return []
        return _build_textract_granular_pages(textract_response)


@register_layout_adapter("landingai", priority=89)
class LandingAILayoutAdapter(LayoutAdapter):
    """Adapter that extracts LayoutOutput from LandingAI ParseOutput.layout_pages.

    Enables cross-evaluation: the ``landingai`` PARSE pipeline can be evaluated
    against layout detection datasets using the chunk-level bboxes from the
    LandingAI ADE API response.
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput):
            return False
        if not inference_result.output.layout_pages:
            return False
        # Identify LandingAI by checking raw_output for grounding + chunks keys
        raw_output = inference_result.raw_output
        if isinstance(raw_output, dict):
            return "grounding" in raw_output and "chunks" in raw_output
        return False

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        if isinstance(inference_result.output, LayoutOutput):
            return filter_layout_output(inference_result.output, page_filter)

        if not isinstance(inference_result.output, ParseOutput):
            raise ValueError("LandingAILayoutAdapter requires ParseOutput or LayoutOutput")

        layout_pages = inference_result.output.layout_pages
        if not layout_pages:
            raise ValueError("LandingAILayoutAdapter requires non-empty layout_pages")

        first_page = layout_pages[0]
        output_width = int(first_page.width or 1)
        output_height = int(first_page.height or 1)

        predictions: list[LayoutPrediction] = []

        for lp in layout_pages:
            page_number = lp.page_number
            if page_filter is not None and page_number != page_filter:
                continue

            page_w = float(lp.width or output_width)
            page_h = float(lp.height or output_height)

            for item in lp.items:
                for seg in item.layout_segments:
                    label = seg.label or item.type or "Text"

                    # Convert normalized [0,1] xywh → pixel xyxy
                    x1 = seg.x * page_w
                    y1 = seg.y * page_h
                    x2 = (seg.x + seg.w) * page_w
                    y2 = (seg.y + seg.h) * page_h

                    content = _build_vendor_content(label, item.value)

                    predictions.append(
                        LayoutPrediction(
                            bbox=[x1, y1, x2, y2],
                            r=seg.r,
                            score=float(1.0 if seg.confidence is None else seg.confidence),
                            label=label,
                            page=page_number,
                            content=content,
                            provider_metadata={
                                "order_index": len(predictions),
                            },
                        )
                    )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.LANDINGAI_LAYOUT,
            image_width=max(output_width, 1),
            image_height=max(output_height, 1),
            predictions=predictions,
            layout_pages=[page.model_copy(update={"items": []}) for page in layout_pages],
        )


@register_layout_adapter("docai", priority=90)
class DocAILayoutAdapter(LandingAILayoutAdapter):
    """Adapter for DocAI ParseOutput.layout_pages: normalized [0,1] xywh boxes with canonical
    label strings, the same shape the LandingAI adapter reads."""

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput) or not inference_result.output.layout_pages:
            return False
        raw_output = inference_result.raw_output
        return isinstance(raw_output, dict) and raw_output.get("provider") == "docai"

    def to_layout_output(self, inference_result: InferenceResult, *, page_filter: int | None = None) -> LayoutOutput:
        out = super().to_layout_output(inference_result, page_filter=page_filter)
        return out.model_copy(update={"model": LayoutDetectionModel.DOCAI_LAYOUT})


@register_layout_adapter("extend_parse", priority=89)
class ExtendLayoutAdapter(LayoutAdapter):
    """Adapter that extracts LayoutOutput from Extend ParseOutput.layout_pages.

    Enables cross-evaluation: the ``extend_parse`` PARSE pipeline can be evaluated
    against layout detection datasets using the block-level bboxes from the
    Extend AI API response.
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput):
            return False
        if not inference_result.output.layout_pages:
            return False
        # Identify Extend by checking raw_output for _extend_metadata key
        raw_output = inference_result.raw_output
        if isinstance(raw_output, dict):
            return "_extend_metadata" in raw_output
        return False

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        if isinstance(inference_result.output, LayoutOutput):
            return filter_layout_output(inference_result.output, page_filter)

        if not isinstance(inference_result.output, ParseOutput):
            raise ValueError("ExtendLayoutAdapter requires ParseOutput or LayoutOutput")

        layout_pages = inference_result.output.layout_pages
        if not layout_pages:
            raise ValueError("ExtendLayoutAdapter requires non-empty layout_pages")

        first_page = layout_pages[0]
        output_width = int(first_page.width or 1)
        output_height = int(first_page.height or 1)

        predictions: list[LayoutPrediction] = []

        for lp in layout_pages:
            page_number = lp.page_number
            if page_filter is not None and page_number != page_filter:
                continue

            page_w = float(lp.width or output_width)
            page_h = float(lp.height or output_height)

            for item in lp.items:
                for seg in item.layout_segments:
                    label = seg.label or item.type or "Text"

                    # Convert normalized [0,1] xywh → pixel xyxy
                    x1 = seg.x * page_w
                    y1 = seg.y * page_h
                    x2 = (seg.x + seg.w) * page_w
                    y2 = (seg.y + seg.h) * page_h

                    content = _build_vendor_content(label, item.value)

                    predictions.append(
                        LayoutPrediction(
                            bbox=[x1, y1, x2, y2],
                            r=seg.r,
                            score=float(1.0 if seg.confidence is None else seg.confidence),
                            label=label,
                            page=page_number,
                            content=content,
                            provider_metadata={
                                "order_index": len(predictions),
                            },
                        )
                    )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.EXTEND_LAYOUT,
            image_width=max(output_width, 1),
            image_height=max(output_height, 1),
            predictions=predictions,
            layout_pages=[page.model_copy(update={"items": []}) for page in layout_pages],
        )


@register_layout_adapter("azure_document_intelligence", priority=89)
class AzureDILayoutAdapter(LayoutAdapter):
    """Adapter that extracts LayoutOutput from Azure DI ParseOutput.layout_pages.

    Enables cross-evaluation: the ``azure_document_intelligence`` PARSE pipeline
    can be evaluated against layout detection datasets using the paragraph/table/figure
    bboxes from the Azure Document Intelligence API response.
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput):
            return False
        if not inference_result.output.layout_pages:
            return False
        # Identify Azure DI by checking raw_output for _config with model_id key
        raw_output = inference_result.raw_output
        if isinstance(raw_output, dict):
            config = raw_output.get("_config", {})
            return isinstance(config, dict) and "model_id" in config
        return False

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        if isinstance(inference_result.output, LayoutOutput):
            return filter_layout_output(inference_result.output, page_filter)

        if not isinstance(inference_result.output, ParseOutput):
            raise ValueError("AzureDILayoutAdapter requires ParseOutput or LayoutOutput")

        layout_pages = inference_result.output.layout_pages
        if not layout_pages:
            raise ValueError("AzureDILayoutAdapter requires non-empty layout_pages")

        first_page = layout_pages[0]
        output_width = int(first_page.width or 1)
        output_height = int(first_page.height or 1)

        predictions: list[LayoutPrediction] = []

        for lp in layout_pages:
            page_number = lp.page_number
            if page_filter is not None and page_number != page_filter:
                continue

            page_w = float(lp.width or output_width)
            page_h = float(lp.height or output_height)

            for item in lp.items:
                for seg in item.layout_segments:
                    label = seg.label or item.type or "Text"

                    # Convert normalized [0,1] xywh → pixel xyxy
                    x1 = seg.x * page_w
                    y1 = seg.y * page_h
                    x2 = (seg.x + seg.w) * page_w
                    y2 = (seg.y + seg.h) * page_h

                    content = _build_vendor_content(label, item.value)
                    attributes = dict(item.attributes)
                    if label in {"Checkbox-Selected", "Checkbox-Unselected"}:
                        attributes["scope"] = "mark"

                    predictions.append(
                        LayoutPrediction(
                            bbox=[x1, y1, x2, y2],
                            r=seg.r,
                            score=float(1.0 if seg.confidence is None else seg.confidence),
                            label=label,
                            page=page_number,
                            content=content,
                            attributes=attributes,
                            provider_metadata={
                                "order_index": len(predictions),
                            },
                        )
                    )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.AZURE_DI_LAYOUT,
            image_width=max(output_width, 1),
            image_height=max(output_height, 1),
            predictions=predictions,
            layout_pages=[page.model_copy(update={"items": []}) for page in layout_pages],
        )

    def to_granular_pages(self, inference_result: InferenceResult) -> list[_GranularPage]:
        raw_output = inference_result.raw_output
        if not isinstance(raw_output, dict):
            return []
        return _build_azure_di_granular_pages(raw_output)


@register_layout_adapter("google_docai", priority=89)
class GoogleDocAILayoutAdapter(LayoutAdapter):
    """Adapter that extracts LayoutOutput from Google DocAI ParseOutput.layout_pages.

    Enables cross-evaluation: the ``google_docai`` PARSE pipeline can be evaluated
    against layout detection datasets using the paragraph/table bboxes from the
    Google Document AI API response.
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput):
            return False
        if not inference_result.output.layout_pages:
            return False
        # Identify Google DocAI by checking raw_output for mode key and _config
        raw_output = inference_result.raw_output
        if isinstance(raw_output, dict):
            config = raw_output.get("_config", {})
            return (
                isinstance(config, dict)
                and "processor_id" in config
                and raw_output.get("mode")
                in (
                    "ocr",
                    "layout_parser",
                )
            )
        return False

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        if isinstance(inference_result.output, LayoutOutput):
            return filter_layout_output(inference_result.output, page_filter)

        if not isinstance(inference_result.output, ParseOutput):
            raise ValueError("GoogleDocAILayoutAdapter requires ParseOutput or LayoutOutput")

        layout_pages = inference_result.output.layout_pages
        if not layout_pages:
            raise ValueError("GoogleDocAILayoutAdapter requires non-empty layout_pages")

        first_page = layout_pages[0]
        output_width = int(first_page.width or 1)
        output_height = int(first_page.height or 1)

        predictions: list[LayoutPrediction] = []

        for lp in layout_pages:
            page_number = lp.page_number
            if page_filter is not None and page_number != page_filter:
                continue

            page_w = float(lp.width or output_width)
            page_h = float(lp.height or output_height)

            for item in lp.items:
                for seg in item.layout_segments:
                    label = seg.label or item.type or "Text"

                    # Convert normalized [0,1] xywh → pixel xyxy
                    x1 = seg.x * page_w
                    y1 = seg.y * page_h
                    x2 = (seg.x + seg.w) * page_w
                    y2 = (seg.y + seg.h) * page_h

                    content = _build_vendor_content(label, item.value)

                    predictions.append(
                        LayoutPrediction(
                            bbox=[x1, y1, x2, y2],
                            r=seg.r,
                            score=float(1.0 if seg.confidence is None else seg.confidence),
                            label=label,
                            page=page_number,
                            content=content,
                            provider_metadata={
                                "order_index": len(predictions),
                            },
                        )
                    )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.GOOGLE_DOCAI_LAYOUT,
            image_width=max(output_width, 1),
            image_height=max(output_height, 1),
            predictions=predictions,
            layout_pages=[page.model_copy(update={"items": []}) for page in layout_pages],
        )


@register_layout_adapter("unstructured", priority=89)
class UnstructuredLayoutAdapter(LayoutAdapter):
    """Adapter that extracts LayoutOutput from Unstructured ParseOutput.layout_pages.

    Enables cross-evaluation: the ``unstructured`` PARSE pipeline (hi_res strategy)
    can be evaluated against layout detection datasets using the element-level bboxes
    from the Unstructured API response.
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput):
            return False
        if not inference_result.output.layout_pages:
            return False
        # Identify Unstructured by checking raw_output for _config with strategy key
        raw_output = inference_result.raw_output
        if isinstance(raw_output, dict):
            config = raw_output.get("_config", {})
            return isinstance(config, dict) and "strategy" in config
        return False

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        if isinstance(inference_result.output, LayoutOutput):
            return filter_layout_output(inference_result.output, page_filter)

        if not isinstance(inference_result.output, ParseOutput):
            raise ValueError("UnstructuredLayoutAdapter requires ParseOutput or LayoutOutput")

        layout_pages = inference_result.output.layout_pages
        if not layout_pages:
            raise ValueError("UnstructuredLayoutAdapter requires non-empty layout_pages")

        first_page = layout_pages[0]
        output_width = int(first_page.width or 1)
        output_height = int(first_page.height or 1)

        predictions: list[LayoutPrediction] = []

        for lp in layout_pages:
            page_number = lp.page_number
            if page_filter is not None and page_number != page_filter:
                continue

            page_w = float(lp.width or output_width)
            page_h = float(lp.height or output_height)

            for item in lp.items:
                for seg in item.layout_segments:
                    label = seg.label or item.type or "Text"

                    # Convert normalized [0,1] xywh → pixel xyxy
                    x1 = seg.x * page_w
                    y1 = seg.y * page_h
                    x2 = (seg.x + seg.w) * page_w
                    y2 = (seg.y + seg.h) * page_h

                    content = _build_vendor_content(label, item.value)

                    predictions.append(
                        LayoutPrediction(
                            bbox=[x1, y1, x2, y2],
                            r=seg.r,
                            score=float(1.0 if seg.confidence is None else seg.confidence),
                            label=label,
                            page=page_number,
                            content=content,
                            provider_metadata={
                                "order_index": len(predictions),
                            },
                        )
                    )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.UNSTRUCTURED_LAYOUT,
            image_width=max(output_width, 1),
            image_height=max(output_height, 1),
            predictions=predictions,
            layout_pages=[page.model_copy(update={"items": []}) for page in layout_pages],
        )


# Lowercase HTML tags only: document text has its own angle brackets (template placeholders like
# `<PL Number>`, XML samples like `<MARK Position=...>`), and vendor HTML is lowercase.
_BLOCK_TAGS = frozenset(
    {
        "p",
        "div",
        "br",
        "hr",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "ul",
        "ol",
        "li",
        "dl",
        "dt",
        "dd",
        "table",
        "thead",
        "tbody",
        "tfoot",
        "tr",
        "td",
        "th",
        "caption",
        "blockquote",
        "pre",
        "figure",
        "figcaption",
        "img",
        "section",
        "header",
        "footer",
        "article",
        "aside",
        "nav",
        "math",
        "content-ref",
    }
)
# Inline tags vanish without a space ("<b>Net</b>work" stays one word); block tags become a space.
# <sub> / <sup> stay: the layout metric reads them itself (`L<sub>1</sub>` -> `l1`).
_INLINE_TAGS = frozenset({"a", "abbr", "b", "code", "em", "font", "i", "mark", "s", "small", "span", "strong", "u"})
_HTML_TAG = re.compile(r"</?([a-z][a-z0-9-]*)\b[^>]*>")


def _block_html_to_text(text: str) -> str:
    def replace(m: re.Match[str]) -> str:
        tag = m.group(1)
        if tag in _INLINE_TAGS:
            return ""
        if tag in _BLOCK_TAGS:
            return " "
        return m.group(0)  # sub / sup, and anything that is not HTML markup

    return html.unescape(_HTML_TAG.sub(replace, text))


def _build_vendor_content(label: str, text: str) -> LayoutTextContent | LayoutTableContent | None:
    """Build content object from vendor layout element.

    Vendors that return block HTML (Datalab, Chandra) carry it as the element text; it is reduced
    to plain text here, since the layout metric tokenizes text as is and would count tags and
    attributes (``<p block-type="Text">``) as words.
    """
    if not text:
        return None
    normalized = label.strip().lower()
    if normalized == "table":
        return LayoutTableContent(html=text)
    if normalized == "picture":
        return None
    if any(m.group(1) in _BLOCK_TAGS or m.group(1) in _INLINE_TAGS for m in _HTML_TAG.finditer(text)):
        text = _block_html_to_text(text)
    return LayoutTextContent(text=text)


def _build_dots_ocr_content(label: str, text: str) -> LayoutTextContent | LayoutTableContent | None:
    """Build content object from dots.ocr layout element."""
    if not text:
        return None
    normalized = label.strip().lower()
    if normalized == "table":
        return LayoutTableContent(html=text)
    if normalized == "picture":
        return None
    return LayoutTextContent(text=text)


@register_layout_adapter("deepseekocr2", priority=90)
class DeepSeekOCR2LayoutAdapter(LayoutAdapter):
    """Adapter that extracts LayoutOutput from DeepSeek-OCR-2 ParseOutput.layout_pages.

    Enables cross-evaluation: the ``deepseekocr2_vllm`` PARSE pipeline can be
    evaluated against layout detection datasets using the grounding bboxes from
    the model output.
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput):
            return False
        if not inference_result.output.layout_pages:
            return False
        raw_output = inference_result.raw_output
        if isinstance(raw_output, dict):
            config = raw_output.get("_config", {})
            return isinstance(config, dict) and "deepseek" in str(config.get("server_url", "")).lower()
        return False

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        if isinstance(inference_result.output, LayoutOutput):
            return filter_layout_output(inference_result.output, page_filter)

        if not isinstance(inference_result.output, ParseOutput):
            raise ValueError("DeepSeekOCR2LayoutAdapter requires ParseOutput or LayoutOutput")

        layout_pages = inference_result.output.layout_pages
        if not layout_pages:
            raise ValueError("DeepSeekOCR2LayoutAdapter requires non-empty layout_pages")

        first_page = layout_pages[0]
        output_width = int(first_page.width or 1)
        output_height = int(first_page.height or 1)

        predictions: list[LayoutPrediction] = []

        for lp in layout_pages:
            page_number = lp.page_number
            if page_filter is not None and page_number != page_filter:
                continue

            page_w = float(lp.width or output_width)
            page_h = float(lp.height or output_height)

            for item in lp.items:
                for seg in item.layout_segments:
                    label = seg.label or item.type or "Text"

                    x1 = seg.x * page_w
                    y1 = seg.y * page_h
                    x2 = (seg.x + seg.w) * page_w
                    y2 = (seg.y + seg.h) * page_h

                    content = _build_vendor_content(label, item.value)

                    predictions.append(
                        LayoutPrediction(
                            bbox=[x1, y1, x2, y2],
                            r=seg.r,
                            score=float(1.0 if seg.confidence is None else seg.confidence),
                            label=label,
                            page=page_number,
                            content=content,
                            provider_metadata={
                                "order_index": len(predictions),
                            },
                        )
                    )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.DEEPSEEK_OCR2_LAYOUT,
            image_width=max(output_width, 1),
            image_height=max(output_height, 1),
            predictions=predictions,
            layout_pages=[page.model_copy(update={"items": []}) for page in layout_pages],
        )


@register_layout_adapter("chandra2", priority=90)
class Chandra2LayoutAdapter(LayoutAdapter):
    """Adapter that extracts LayoutOutput from Chandra OCR 2 ParseOutput.layout_pages.

    Enables cross-evaluation: the ``chandra2_vllm`` / ``chandra2_sdk`` PARSE pipelines
    can be evaluated against layout detection datasets using the native bboxes from
    the model output. Chandra OCR 2 has 19 fine-grained labels mapping to Canonical17.
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput):
            return False
        if not inference_result.output.layout_pages:
            return False
        raw_output = inference_result.raw_output
        if isinstance(raw_output, dict):
            config = raw_output.get("_config", {})
            return isinstance(config, dict) and "chandra2" in str(config.get("server_url", "")).lower()
        return False

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        if isinstance(inference_result.output, LayoutOutput):
            return filter_layout_output(inference_result.output, page_filter)

        if not isinstance(inference_result.output, ParseOutput):
            raise ValueError("Chandra2LayoutAdapter requires ParseOutput or LayoutOutput")

        layout_pages = inference_result.output.layout_pages
        if not layout_pages:
            raise ValueError("Chandra2LayoutAdapter requires non-empty layout_pages")

        first_page = layout_pages[0]
        output_width = int(first_page.width or 1)
        output_height = int(first_page.height or 1)

        predictions: list[LayoutPrediction] = []

        for lp in layout_pages:
            page_number = lp.page_number
            if page_filter is not None and page_number != page_filter:
                continue

            page_w = float(lp.width or output_width)
            page_h = float(lp.height or output_height)

            for item in lp.items:
                for seg in item.layout_segments:
                    label = seg.label or item.type or "Text"

                    x1 = seg.x * page_w
                    y1 = seg.y * page_h
                    x2 = (seg.x + seg.w) * page_w
                    y2 = (seg.y + seg.h) * page_h

                    content = _build_vendor_content(label, item.value)

                    predictions.append(
                        LayoutPrediction(
                            bbox=[x1, y1, x2, y2],
                            r=seg.r,
                            score=float(1.0 if seg.confidence is None else seg.confidence),
                            label=label,
                            page=page_number,
                            content=content,
                            provider_metadata={
                                "order_index": len(predictions),
                            },
                        )
                    )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.CHANDRA2_LAYOUT,
            image_width=max(output_width, 1),
            image_height=max(output_height, 1),
            predictions=predictions,
            layout_pages=[page.model_copy(update={"items": []}) for page in layout_pages],
        )


@register_layout_adapter("qfocr", priority=90)
class QfOcrLayoutAdapter(LayoutAdapter):
    """Adapter that extracts LayoutOutput from Qianfan-OCR ParseOutput.layout_pages.

    Enables cross-evaluation: the ``qfocr_vllm_thinking`` PARSE pipeline can be
    evaluated against layout detection datasets using the Layout-as-Thought bboxes
    parsed from the model's ``<think>`` block.
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput):
            return False
        if not inference_result.output.layout_pages:
            return False
        raw_output = inference_result.raw_output
        if isinstance(raw_output, dict):
            config = raw_output.get("_config", {})
            return isinstance(config, dict) and config.get("thinking") is True
        return False

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        if isinstance(inference_result.output, LayoutOutput):
            return filter_layout_output(inference_result.output, page_filter)

        if not isinstance(inference_result.output, ParseOutput):
            raise ValueError("QfOcrLayoutAdapter requires ParseOutput or LayoutOutput")

        layout_pages = inference_result.output.layout_pages
        if not layout_pages:
            raise ValueError("QfOcrLayoutAdapter requires non-empty layout_pages")

        first_page = layout_pages[0]
        output_width = int(first_page.width or 1)
        output_height = int(first_page.height or 1)

        predictions: list[LayoutPrediction] = []

        for lp in layout_pages:
            page_number = lp.page_number
            if page_filter is not None and page_number != page_filter:
                continue

            page_w = float(lp.width or output_width)
            page_h = float(lp.height or output_height)

            for item in lp.items:
                for seg in item.layout_segments:
                    label = seg.label or item.type or "Text"

                    x1 = seg.x * page_w
                    y1 = seg.y * page_h
                    x2 = (seg.x + seg.w) * page_w
                    y2 = (seg.y + seg.h) * page_h

                    content = _build_vendor_content(label, item.value)

                    predictions.append(
                        LayoutPrediction(
                            bbox=[x1, y1, x2, y2],
                            r=seg.r,
                            score=float(1.0 if seg.confidence is None else seg.confidence),
                            label=label,
                            page=page_number,
                            content=content,
                            provider_metadata={
                                "order_index": len(predictions),
                            },
                        )
                    )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.QFOCR_LAYOUT,
            image_width=max(output_width, 1),
            image_height=max(output_height, 1),
            predictions=predictions,
            layout_pages=[page.model_copy(update={"items": []}) for page in layout_pages],
        )


def _infer_page_number_from_example_id(example_id: str) -> int | None:
    match = re.search(r"_page(\d+)(?:_|$)", example_id)
    if not match:
        return None
    page_token = int(match.group(1))
    # Dataset IDs are mixed:
    # - most use 1-indexed page tokens (e.g. page136 -> page 136)
    # - some use page0 for first page.
    return page_token if page_token > 0 else 1


def _strip_bbox_fallback_segments(
    legacy_pages: list[dict[str, Any]],
    layout_pages: Sequence[ParseLayoutPageIR],
) -> list[dict[str, Any]]:
    """Drop ``layoutAwareBbox`` entries synthesized from a bare item ``bbox``.

    ``layout_pages_to_legacy_pages_payload`` emits items 1:1 and in order
    per page (pages sorted by ``page_number``), so a positional walk over the
    typed ``layout_pages`` tells us which legacy items had no real
    ``layout_segments`` and only received a bbox-derived segment.
    """
    typed_pages = sorted(layout_pages, key=lambda page: page.page_number)
    stripped: list[dict[str, Any]] = []
    for legacy_page, typed_page in zip(legacy_pages, typed_pages, strict=False):
        page_copy = dict(legacy_page)
        legacy_items = legacy_page.get("items")
        if not isinstance(legacy_items, list):
            stripped.append(page_copy)
            continue
        new_items: list[dict[str, Any]] = []
        for legacy_item, typed_item in zip(legacy_items, typed_page.items, strict=False):
            item_copy = dict(legacy_item)
            if not typed_item.layout_segments:
                item_copy.pop("layoutAwareBbox", None)
            new_items.append(item_copy)
        page_copy["items"] = new_items
        stripped.append(page_copy)
    return stripped


def _resolve_llamaparse_pages(
    inference_result: InferenceResult,
    *,
    include_bbox_segment_fallback: bool = True,
) -> list[dict[str, Any]]:
    from parse_bench.inference.providers.parse.llamaparse_v2_normalization import (
        build_pages_from_cli2_raw_payload,
        build_pages_from_sdk_response_payload,
        layout_pages_to_legacy_pages_payload,
    )

    raw_output = inference_result.raw_output
    if isinstance(raw_output, dict):
        raw_pages = raw_output.get("pages")
        # Only LlamaParse's legacy page payload (pages carrying ``items``). Other
        # providers also keep a native ``pages`` list in their raw output (Mistral
        # OCR, Nova, LightOnOCR); reading that as LlamaParse pages yields no boxes,
        # so those fall through to the normalized ``layout_pages`` below.
        if isinstance(raw_pages, list) and _looks_like_llamaparse_pages(raw_pages):
            return [page for page in raw_pages if isinstance(page, dict)]

        # CLI2 local provider stores items under v2_items instead of pages.
        # Normalize into the legacy page format so parse_pred_blocks can
        # access layoutAwareBbox segments for per-cell attribution.
        if "v2_items" in raw_output:
            try:
                return build_pages_from_cli2_raw_payload(
                    raw_payload=raw_output,
                    output_tables_as_markdown=False,
                )
            except (ValueError, TypeError):
                pass

        # V2 SDK API responses have items/text/metadata expansions but no
        # pre-normalized pages list.  Normalize them so parse_pred_blocks
        # can access layoutAwareBbox segments for per-cell attribution.
        if "items" in raw_output and "job" in raw_output:
            try:
                return build_pages_from_sdk_response_payload(
                    raw_payload=raw_output,
                    output_tables_as_markdown=False,
                )
            except (ValueError, TypeError):
                pass

    if isinstance(inference_result.output, ParseOutput):
        if len(inference_result.output.layout_pages) > 0:
            layout_pages = layout_pages_in_page_units(inference_result.output.layout_pages)
            legacy_pages = layout_pages_to_legacy_pages_payload(layout_pages)
            if include_bbox_segment_fallback:
                return legacy_pages
            # The normalizer always synthesizes a single layoutAwareBbox from
            # the item bBox when no layout segments exist. Strip those
            # synthesized segments when the caller opted out of the fallback.
            return _strip_bbox_fallback_segments(legacy_pages, layout_pages)

    return []


def _looks_like_llamaparse_pages(pages: list[Any]) -> bool:
    """True for LlamaParse's legacy page payload: pages whose items carry ``bBox``/``layoutAwareBbox``.

    Other providers keep native ``pages`` lists with their own item shape
    (e.g. ``{"bbox", "label", "text"}``). Pages with no items at all keep the
    historical behavior of being read as LlamaParse pages.
    """
    dict_pages = [page for page in pages if isinstance(page, dict)]
    items = [item for page in dict_pages for item in (page.get("items") or []) if isinstance(item, dict)]
    if not items:
        return bool(dict_pages) and all(isinstance(page.get("items"), list) for page in dict_pages)
    return any("bBox" in item or "layoutAwareBbox" in item for item in items)


def _find_page_payload(
    pages: list[dict[str, Any]],
    page_number: int,
) -> dict[str, Any] | None:
    for page_index, page in enumerate(pages):
        page_raw = page.get("page")
        page_value = page_raw if isinstance(page_raw, int) and page_raw > 0 else page_index + 1
        if page_value == page_number:
            return page

    return None


@register_layout_adapter("datalab", priority=90)
class DatalabLayoutAdapter(LayoutAdapter):
    """Adapter that extracts LayoutOutput from Datalab ParseOutput.layout_pages.

    Enables cross-evaluation: the ``datalab`` PARSE pipeline can be evaluated
    against layout detection datasets using block-level bboxes from the
    Datalab JSON output (powered by Marker/Surya).
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput):
            return False
        if not inference_result.output.layout_pages:
            return False
        # Identify Datalab by checking raw_output for Datalab-specific markers
        raw_output = inference_result.raw_output
        if isinstance(raw_output, dict):
            # Datalab v0.3.0 returns parse_quality_score in raw_output
            if "parse_quality_score" in raw_output:
                return True
            config = raw_output.get("_config", {})
            return isinstance(config, dict) and "mode" in config and "ocr_system" not in config
        return False

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        if isinstance(inference_result.output, LayoutOutput):
            return filter_layout_output(inference_result.output, page_filter)

        if not isinstance(inference_result.output, ParseOutput):
            raise ValueError("DatalabLayoutAdapter requires ParseOutput or LayoutOutput")

        layout_pages = inference_result.output.layout_pages
        if not layout_pages:
            raise ValueError("DatalabLayoutAdapter requires non-empty layout_pages")

        first_page = layout_pages[0]
        output_width = int(first_page.width or 1)
        output_height = int(first_page.height or 1)

        predictions: list[LayoutPrediction] = []

        for lp in layout_pages:
            page_number = lp.page_number
            if page_filter is not None and page_number != page_filter:
                continue

            page_w = float(lp.width or output_width)
            page_h = float(lp.height or output_height)

            for item in lp.items:
                for seg in item.layout_segments:
                    label = seg.label or item.type or "Text"

                    # Convert normalized [0,1] xywh -> pixel xyxy
                    x1 = seg.x * page_w
                    y1 = seg.y * page_h
                    x2 = (seg.x + seg.w) * page_w
                    y2 = (seg.y + seg.h) * page_h

                    content = _build_vendor_content(label, item.value)

                    predictions.append(
                        LayoutPrediction(
                            bbox=[x1, y1, x2, y2],
                            r=seg.r,
                            score=float(1.0 if seg.confidence is None else seg.confidence),
                            label=label,
                            page=page_number,
                            content=content,
                            provider_metadata={
                                "order_index": len(predictions),
                            },
                        )
                    )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.DATALAB_LAYOUT,
            image_width=max(output_width, 1),
            image_height=max(output_height, 1),
            predictions=predictions,
            layout_pages=[page.model_copy(update={"items": []}) for page in layout_pages],
        )


@register_layout_adapter("qwen3_5", "qwen3_8", "lightonocr-3", priority=90)
class QwenLayoutAdapter(LayoutAdapter):
    """Adapter that extracts LayoutOutput from Qwen ParseOutput.layout_pages.

    Enables cross-evaluation: the ``qwen3_5_4b_vllm`` PARSE pipeline can be
    evaluated against layout detection datasets using the bboxes from the
    merged layout+content JSON output.

    Bboxes use normalized 0-1000 coordinates (divided by 1000 to [0,1] in the
    provider, then multiplied by page pixel dimensions here).
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput):
            return False
        if not inference_result.output.layout_pages:
            return False
        raw_output = inference_result.raw_output
        if isinstance(raw_output, dict):
            config = raw_output.get("_config", {})
            if isinstance(config, dict):
                model = config.get("model", "")
                return isinstance(model, str) and model.startswith("qwen3.")
        return False

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        if isinstance(inference_result.output, LayoutOutput):
            return filter_layout_output(inference_result.output, page_filter)

        if not isinstance(inference_result.output, ParseOutput):
            raise ValueError("QwenLayoutAdapter requires ParseOutput or LayoutOutput")

        layout_pages = inference_result.output.layout_pages
        if not layout_pages:
            raise ValueError("QwenLayoutAdapter requires non-empty layout_pages")

        first_page = layout_pages[0]
        output_width = int(first_page.width or 1)
        output_height = int(first_page.height or 1)

        predictions: list[LayoutPrediction] = []

        for lp in layout_pages:
            page_number = lp.page_number
            if page_filter is not None and page_number != page_filter:
                continue

            page_w = float(lp.width or output_width)
            page_h = float(lp.height or output_height)

            for item in lp.items:
                for seg in item.layout_segments:
                    label = seg.label or item.type or "Text"

                    # Convert normalized [0,1] xywh -> pixel xyxy
                    x1 = seg.x * page_w
                    y1 = seg.y * page_h
                    x2 = (seg.x + seg.w) * page_w
                    y2 = (seg.y + seg.h) * page_h

                    content = _build_dots_ocr_content(label, item.value)

                    predictions.append(
                        LayoutPrediction(
                            bbox=[x1, y1, x2, y2],
                            r=seg.r,
                            score=float(1.0 if seg.confidence is None else seg.confidence),
                            label=label,
                            page=page_number,
                            content=content,
                            provider_metadata={
                                "order_index": len(predictions),
                            },
                        )
                    )

        raw_config = inference_result.raw_output.get("_config", {})
        model_name = raw_config.get("model", "") if isinstance(raw_config, dict) else ""
        layout_model = (
            LayoutDetectionModel.QWEN3_8_LAYOUT
            if isinstance(model_name, str) and model_name.startswith("qwen3.8")
            else LayoutDetectionModel.QWEN3_5_LAYOUT
        )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=layout_model,
            image_width=max(output_width, 1),
            image_height=max(output_height, 1),
            predictions=predictions,
            layout_pages=[page.model_copy(update={"items": []}) for page in layout_pages],
        )


@register_layout_adapter("lightonocr3", priority=90)
class LightOnOcr3LayoutAdapter(Gemma4LayoutAdapter):
    """Extract LayoutOutput from the ``lightonocr3`` (shared label map) PARSE pipelines.

    The provider fills ``layout_pages`` with Canonical17 labels and normalized boxes, so
    this reuses the shared parse_with_layout conversion (Qwen3-VL class indices) under the
    OpenAI-compatible VLM layout model, unlike ``lightonocr-3``, which keeps raw labels.
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput) or not inference_result.output.layout_pages:
            return False
        raw_output = inference_result.raw_output
        config = raw_output.get("_config", {}) if isinstance(raw_output, dict) else {}
        return isinstance(config, dict) and str(config.get("model", "")).startswith("lightonocr-3")

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        return _parse_with_layout_to_layout_output(
            inference_result,
            model=LayoutDetectionModel.OPENAI_COMPATIBLE_VLM_LAYOUT,
            page_filter=page_filter,
        )


@register_layout_adapter("mineru25", priority=90)
class MinerU25LayoutAdapter(LayoutAdapter):
    """Adapter that extracts LayoutOutput from MinerU 2.5 ParseOutput.layout_pages.

    Enables cross-evaluation: the ``mineru25_vllm`` PARSE pipeline can be
    evaluated against layout detection datasets using the native bboxes from
    the model's two-step extraction (already in normalized [0,1] coordinates).
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput):
            return False
        if not inference_result.output.layout_pages:
            return False
        raw_output = inference_result.raw_output
        if isinstance(raw_output, dict):
            config = raw_output.get("_config", {})
            return isinstance(config, dict) and "mineru25" in str(config.get("server_url", "")).lower()
        return False

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        if isinstance(inference_result.output, LayoutOutput):
            return filter_layout_output(inference_result.output, page_filter)

        if not isinstance(inference_result.output, ParseOutput):
            raise ValueError("MinerU25LayoutAdapter requires ParseOutput or LayoutOutput")

        layout_pages = inference_result.output.layout_pages
        if not layout_pages:
            raise ValueError("MinerU25LayoutAdapter requires non-empty layout_pages")

        first_page = layout_pages[0]
        output_width = int(first_page.width or 1)
        output_height = int(first_page.height or 1)

        predictions: list[LayoutPrediction] = []

        for lp in layout_pages:
            page_number = lp.page_number
            if page_filter is not None and page_number != page_filter:
                continue

            page_w = float(lp.width or output_width)
            page_h = float(lp.height or output_height)

            for item in lp.items:
                for seg in item.layout_segments:
                    label = seg.label or item.type or "Text"

                    x1 = seg.x * page_w
                    y1 = seg.y * page_h
                    x2 = (seg.x + seg.w) * page_w
                    y2 = (seg.y + seg.h) * page_h

                    content = _build_vendor_content(label, item.value)

                    predictions.append(
                        LayoutPrediction(
                            bbox=[x1, y1, x2, y2],
                            r=seg.r,
                            score=float(1.0 if seg.confidence is None else seg.confidence),
                            label=label,
                            page=page_number,
                            content=content,
                            provider_metadata={
                                "order_index": len(predictions),
                            },
                        )
                    )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.MINERU25_LAYOUT,
            image_width=max(output_width, 1),
            image_height=max(output_height, 1),
            predictions=predictions,
            layout_pages=[page.model_copy(update={"items": []}) for page in layout_pages],
        )


_NANO_LAYOUT_LABEL_TO_CANONICAL = {
    "Chart": "Picture",
    "Flowchart": "Picture",
}


@register_layout_adapter("mineru2605pro", priority=90)
class MinerU2605ProLayoutAdapter(MinerU25LayoutAdapter):
    """Extract LayoutOutput from MinerU2.5-Pro ``ParseOutput.layout_pages`` for cross-eval.

    The ``mineru2605pro`` PARSE provider writes the same layout_pages as MinerU 2.5: item
    boxes normalized to [0,1] on pages whose width and height are in pixels. Without this
    key the matcher fallback picks ``LlamaParseLayoutAdapter``, which divides those boxes by
    the pixel size again and reads every block at [0,0,0,0].
    """


@register_layout_adapter(
    "kdl_frontier_nano", "florin_parser_nano", "rakedoc_nano", "aeddix_alpine_ocr_kdl", priority=90
)
class KdlFrontierNanoLayoutAdapter(LayoutAdapter):
    """Extract LayoutOutput from the kdl_frontier_nano provider's
    ParseOutput.layout_pages.

    The provider emits per-region elements with normalized [0,1] bboxes (no
    page pixel dims in older outputs). Use each page's dimensions when supplied;
    otherwise retain the legacy SCALE frame for normalized coordinates.
    """

    _SCALE = 1000

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        out = inference_result.output
        if not (isinstance(out, ParseOutput) and bool(out.layout_pages)):
            return False
        raw_output = inference_result.raw_output
        if isinstance(raw_output, dict) and raw_output:
            # Real inference carries the provider's raw response, which is the
            # only place left to tell this provider apart from LlamaParse/
            # oi-parser once they all agree on ParseOutput.layout_pages.
            return _raw_output_page_field_is_list(raw_output, "elements")
        return True

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        if isinstance(inference_result.output, LayoutOutput):
            return filter_layout_output(inference_result.output, page_filter)
        if not isinstance(inference_result.output, ParseOutput):
            raise ValueError("KdlFrontierNanoLayoutAdapter requires ParseOutput or LayoutOutput")

        layout_pages = inference_result.output.layout_pages
        first_page = layout_pages[0] if layout_pages else None
        output_width = int(first_page.width or self._SCALE) if first_page else self._SCALE
        output_height = int(first_page.height or self._SCALE) if first_page else self._SCALE
        predictions: list[LayoutPrediction] = []
        for lp in layout_pages:
            if page_filter is not None and lp.page_number != page_filter:
                continue
            page_w = float(lp.width or output_width)
            page_h = float(lp.height or output_height)
            for item in lp.items:
                segs = item.layout_segments or ([item.bbox] if item.bbox else [])
                for seg in segs:
                    if seg is None:
                        continue
                    raw_label = seg.label or item.type or "Text"
                    label = _NANO_LAYOUT_LABEL_TO_CANONICAL.get(str(raw_label), str(raw_label))
                    x1, y1 = seg.x * page_w, seg.y * page_h
                    x2, y2 = (seg.x + seg.w) * page_w, (seg.y + seg.h) * page_h
                    text = item.md or item.value or ""
                    content = _build_docling_parse_content("table" if str(label).lower() == "table" else "text", text)
                    predictions.append(
                        LayoutPrediction(
                            bbox=[x1, y1, x2, y2],
                            r=seg.r,
                            score=float(1.0 if seg.confidence is None else seg.confidence),
                            label=str(label),
                            page=lp.page_number,
                            content=content,
                            provider_metadata={"order_index": len(predictions)},
                        )
                    )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.KDL_FRONTIER_NANO_LAYOUT,
            image_width=output_width,
            image_height=output_height,
            predictions=predictions,
            layout_pages=[page.model_copy(update={"items": []}) for page in layout_pages],
        )


@register_layout_adapter("pymupdf4llm", priority=90)
class PyMuPDF4LLMLayoutAdapter(LayoutAdapter):
    """Extract layout predictions from PyMuPDF4LLM parse output."""

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput) or not inference_result.output.layout_pages:
            return False
        pages = inference_result.raw_output.get("pages")
        if not isinstance(pages, list) or not pages or not isinstance(pages[0], dict):
            return False
        return isinstance(pages[0].get("page_boxes"), list)

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        if isinstance(inference_result.output, LayoutOutput):
            return filter_layout_output(inference_result.output, page_filter)
        if not isinstance(inference_result.output, ParseOutput):
            raise ValueError("PyMuPDF4LLMLayoutAdapter requires ParseOutput or LayoutOutput")

        layout_pages = inference_result.output.layout_pages
        selected_pages = [page for page in layout_pages if page_filter is None or page.page_number == page_filter]
        reference_page = selected_pages[0] if selected_pages else (layout_pages[0] if layout_pages else None)
        output_width = int(reference_page.width or 1) if reference_page is not None else 1
        output_height = int(reference_page.height or 1) if reference_page is not None else 1

        predictions: list[LayoutPrediction] = []
        for page in layout_pages:
            if page_filter is not None and page.page_number != page_filter:
                continue
            page_width = float(page.width or output_width)
            page_height = float(page.height or output_height)
            for item in page.items:
                segments = item.layout_segments or ([item.bbox] if item.bbox is not None else [])
                for segment in segments:
                    if segment is None:
                        continue
                    label = segment.label or item.type or "Text"
                    is_table = item.type == "table"
                    content_text = item.html if is_table and item.html else item.md or item.value
                    content = _build_docling_parse_content(
                        "table" if is_table else "text",
                        content_text,
                    )
                    predictions.append(
                        LayoutPrediction(
                            bbox=[
                                segment.x * page_width,
                                segment.y * page_height,
                                (segment.x + segment.w) * page_width,
                                (segment.y + segment.h) * page_height,
                            ],
                            r=segment.r,
                            # Preserve genuine zero confidence; only None uses the default.
                            score=segment.confidence if segment.confidence is not None else 1.0,
                            label=label,
                            page=page.page_number,
                            content=content,
                            provider_metadata={
                                "order_index": len(predictions),
                                "score_source": (
                                    "provider" if segment.confidence is not None else "unavailable_default"
                                ),
                            },
                        )
                    )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.PYMUPDF4LLM_LAYOUT,
            image_width=max(output_width, 1),
            image_height=max(output_height, 1),
            predictions=predictions,
            layout_pages=[page.model_copy(update={"items": []}) for page in layout_pages],
            markdown=inference_result.output.markdown,
        )


@register_layout_adapter("pulse", priority=90)
class PulseLayoutAdapter(LayoutAdapter):
    """Adapter that extracts LayoutOutput from Pulse ParseOutput.layout_pages.

    Enables cross-evaluation: the ``pulse`` PARSE pipeline can be evaluated
    against layout detection datasets using the bounding_boxes from the
    Pulse API response.
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput):
            return False
        if not inference_result.output.layout_pages:
            return False
        raw_output = inference_result.raw_output
        if isinstance(raw_output, dict):
            return "bounding_boxes" in raw_output and "extraction_id" in raw_output
        return False

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        if isinstance(inference_result.output, LayoutOutput):
            return filter_layout_output(inference_result.output, page_filter)

        if not isinstance(inference_result.output, ParseOutput):
            raise ValueError("PulseLayoutAdapter requires ParseOutput or LayoutOutput")

        layout_pages = inference_result.output.layout_pages
        if not layout_pages:
            raise ValueError("PulseLayoutAdapter requires non-empty layout_pages")

        first_page = layout_pages[0]
        output_width = int(first_page.width or 1)
        output_height = int(first_page.height or 1)

        predictions: list[LayoutPrediction] = []

        for lp in layout_pages:
            page_number = lp.page_number
            if page_filter is not None and page_number != page_filter:
                continue

            page_w = float(lp.width or output_width)
            page_h = float(lp.height or output_height)

            for item in lp.items:
                for seg in item.layout_segments:
                    label = seg.label or item.type or "Text"

                    # Convert normalized [0,1] xywh → pixel xyxy
                    x1 = seg.x * page_w
                    y1 = seg.y * page_h
                    x2 = (seg.x + seg.w) * page_w
                    y2 = (seg.y + seg.h) * page_h

                    content = _build_vendor_content(label, item.value)

                    predictions.append(
                        LayoutPrediction(
                            bbox=[x1, y1, x2, y2],
                            r=seg.r,
                            score=float(1.0 if seg.confidence is None else seg.confidence),
                            label=label,
                            page=page_number,
                            content=content,
                            provider_metadata={
                                "order_index": len(predictions),
                            },
                        )
                    )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.PULSE_LAYOUT,
            image_width=max(output_width, 1),
            image_height=max(output_height, 1),
            predictions=predictions,
            layout_pages=[page.model_copy(update={"items": []}) for page in layout_pages],
        )


@register_layout_adapter("infinity_parser2", priority=90)
class InfinityParser2LayoutAdapter(LayoutAdapter):
    """Adapter that extracts LayoutOutput from InfinityParser2 ParseOutput.layout_pages.

    Enables cross-evaluation: the ``infinity_parser2`` PARSE pipeline can be
    evaluated against layout detection datasets using the native bboxes from
    the model output.

    InfinityParser2 stores bboxes in pixel coordinates (page_width x page_height),
    unlike Chandra2 which stores them in normalized [0,1] space. The adapter
    converts pixel bboxes to absolute coordinates before building LayoutOutput.
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput):
            return False
        if not inference_result.output.layout_pages:
            return False
        raw_output = inference_result.raw_output
        if isinstance(raw_output, dict):
            config = raw_output.get("_config", {})
            if not isinstance(config, dict) or config.get("backend") != "vllm-server":
                return False
            model_name = config.get("model_name") or ""
            return isinstance(model_name, str) and model_name.startswith("infly/Infinity-Parser2")
        return False

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        if isinstance(inference_result.output, LayoutOutput):
            return filter_layout_output(inference_result.output, page_filter)

        if not isinstance(inference_result.output, ParseOutput):
            raise ValueError("InfinityParser2LayoutAdapter requires ParseOutput or LayoutOutput")

        layout_pages = inference_result.output.layout_pages
        if not layout_pages:
            raise ValueError("InfinityParser2LayoutAdapter requires non-empty layout_pages")

        first_page = layout_pages[0]
        output_width = int(first_page.width or 1)
        output_height = int(first_page.height or 1)

        predictions: list[LayoutPrediction] = []

        for lp in layout_pages:
            page_number = lp.page_number
            if page_filter is not None and page_number != page_filter:
                continue

            for item in lp.items:
                for seg in item.layout_segments:
                    label = seg.label or item.type or "Text"

                    # InfinityParser2 stores bboxes in pixel coordinates (x, y, w, h).
                    # seg.x, seg.y are already pixel values — no normalization needed.
                    x1 = float(seg.x)
                    y1 = float(seg.y)
                    x2 = float(seg.x + seg.w)
                    y2 = float(seg.y + seg.h)

                    content = _build_vendor_content(label, item.value)

                    predictions.append(
                        LayoutPrediction(
                            bbox=[x1, y1, x2, y2],
                            r=seg.r,
                            score=float(1.0 if seg.confidence is None else seg.confidence),
                            label=label,
                            page=page_number,
                            content=content,
                            provider_metadata={
                                "order_index": len(predictions),
                            },
                        )
                    )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.INFINITY_PARSER2_LAYOUT,
            image_width=max(output_width, 1),
            image_height=max(output_height, 1),
            predictions=predictions,
            layout_pages=[page.model_copy(update={"items": []}) for page in layout_pages],
        )


@register_layout_adapter("liteparse", "indra", "marker", priority=90)
class LiteParseLayoutAdapter(LayoutAdapter):
    """Extract layout predictions from LiteParse ``--extract-blocks`` output.

    The provider stores one ``LayoutItemIR`` per block on ``layout_pages`` with
    canonical labels and [0, 1] bboxes; this adapter scales them back to page
    points so they line up with the ground-truth frame.
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput) or not inference_result.output.layout_pages:
            return False
        pages = inference_result.raw_output.get("pages")
        if not isinstance(pages, list) or not pages or not isinstance(pages[0], dict):
            return False
        return "blocks" in pages[0] and inference_result.raw_output.get("output_format") is not None

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        if isinstance(inference_result.output, LayoutOutput):
            return filter_layout_output(inference_result.output, page_filter)
        if not isinstance(inference_result.output, ParseOutput):
            raise ValueError("LiteParseLayoutAdapter requires ParseOutput or LayoutOutput")

        layout_pages = inference_result.output.layout_pages
        selected_pages = [page for page in layout_pages if page_filter is None or page.page_number == page_filter]
        reference_page = selected_pages[0] if selected_pages else (layout_pages[0] if layout_pages else None)
        output_width = int(reference_page.width or 1) if reference_page is not None else 1
        output_height = int(reference_page.height or 1) if reference_page is not None else 1

        predictions: list[LayoutPrediction] = []
        for page in layout_pages:
            if page_filter is not None and page.page_number != page_filter:
                continue
            page_width = float(page.width or output_width)
            page_height = float(page.height or output_height)
            for item in page.items:
                segments = item.layout_segments or ([item.bbox] if item.bbox is not None else [])
                for segment in segments:
                    if segment is None:
                        continue
                    label = segment.label or item.type or "Text"
                    is_table = label == "Table"
                    content_text = item.html if is_table and item.html else item.md or item.value
                    content = _build_docling_parse_content("table" if is_table else "text", content_text)
                    predictions.append(
                        LayoutPrediction(
                            bbox=[
                                segment.x * page_width,
                                segment.y * page_height,
                                (segment.x + segment.w) * page_width,
                                (segment.y + segment.h) * page_height,
                            ],
                            r=segment.r,
                            score=segment.confidence if segment.confidence is not None else 1.0,
                            label=label,
                            page=page.page_number,
                            content=content,
                            provider_metadata={"order_index": len(predictions), "score_source": "unavailable_default"},
                        )
                    )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.LITEPARSE_LAYOUT,
            image_width=max(output_width, 1),
            image_height=max(output_height, 1),
            predictions=predictions,
            layout_pages=[page.model_copy(update={"items": []}) for page in layout_pages],
            markdown=inference_result.output.markdown,
        )


@register_layout_adapter("hpd_parsing", priority=90)
class HpdParsingLayoutAdapter(LiteParseLayoutAdapter):
    """Convert HPD-Parsing's normalized ``layout_pages`` to layout output."""

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput) or not inference_result.output.layout_pages:
            return False
        pages = inference_result.raw_output.get("pages")
        return (
            isinstance(pages, list)
            and bool(pages)
            and isinstance(pages[0], dict)
            and "raw_response" in pages[0]
            and inference_result.raw_output.get("prompt_mode") in {"fork", "plain"}
        )

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        layout_output = super().to_layout_output(inference_result, page_filter=page_filter)
        return layout_output.model_copy(update={"model": LayoutDetectionModel.HPD_PARSING_LAYOUT})


@register_layout_adapter("minicpm_ocr", priority=90)
class MiniCPMOCRLayoutAdapter(LiteParseLayoutAdapter):
    """Convert MiniCPM-OCR's normalized ``layout_pages`` (PP-DocLayoutV3 regions) to layout output."""

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        if not isinstance(inference_result.output, ParseOutput) or not inference_result.output.layout_pages:
            return False
        page_results = inference_result.raw_output.get("page_results")
        return (
            isinstance(page_results, list)
            and bool(page_results)
            and isinstance(page_results[0], dict)
            and "blocks" in page_results[0]
            and "page_index" in page_results[0]
        )

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        layout_output = super().to_layout_output(inference_result, page_filter=page_filter)
        return layout_output.model_copy(update={"model": LayoutDetectionModel.MINICPM_OCR_LAYOUT})


@register_layout_adapter("teleocr", priority=90)
class TeleOCRLayoutAdapter(LayoutAdapter):
    """Project normalized segments into each page's physical coordinate frame."""

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        if isinstance(inference_result.output, LayoutOutput):
            return filter_layout_output(inference_result.output, page_filter)
        if not isinstance(inference_result.output, ParseOutput):
            raise ValueError("TeleOCRLayoutAdapter requires ParseOutput or LayoutOutput")
        if not inference_result.output.layout_pages:
            raise ValueError("TeleOCRLayoutAdapter requires non-empty layout_pages")

        layout_pages = inference_result.output.layout_pages
        output_width = layout_pages[0].width or 1
        output_height = layout_pages[0].height or 1
        predictions: list[LayoutPrediction] = []
        for page in inference_result.output.layout_pages:
            if page_filter is not None and page.page_number != page_filter:
                continue
            page_width = page.width or output_width
            page_height = page.height or output_height
            for item in page.items:
                segments = item.layout_segments or ([item.bbox] if item.bbox is not None else [])
                for segment in segments:
                    if segment is None:
                        continue
                    label = segment.label or item.type or "Text"
                    is_table = label == "Table"
                    content_text = item.html if is_table and item.html else item.md or item.value
                    content = _build_docling_parse_content("table" if is_table else "text", content_text)
                    predictions.append(
                        LayoutPrediction(
                            bbox=[
                                segment.x * page_width,
                                segment.y * page_height,
                                (segment.x + segment.w) * page_width,
                                (segment.y + segment.h) * page_height,
                            ],
                            r=segment.r,
                            score=segment.confidence if segment.confidence is not None else 1.0,
                            label=label,
                            page=page.page_number,
                            content=content,
                            provider_metadata={"order_index": len(predictions), "score_source": "unavailable_default"},
                        )
                    )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.TELEOCR_LAYOUT,
            image_width=int(output_width),
            image_height=int(output_height),
            predictions=predictions,
            layout_pages=[page.model_copy(update={"items": []}) for page in layout_pages],
            markdown=inference_result.output.markdown,
        )


# Canonical label emitted by the Nutrient DWS provider -> LlamaParse-V3 raw label.
# Keep in sync with `_CANONICAL_LABEL` in the provider: a label missing here is
# downgraded to "text" and loses its attribution attrs.
_NUTRIENT_DWS_TO_LLAMAPARSE_V3_LABEL = {
    "Title": "title",
    "Section-header": "section-header",
    "Page-header": "page-header",
    "Page-footer": "page-footer",
    "Caption": "caption",
    "Footnote": "footnote",
    "Table": "table",
    "Picture": "picture",
    "Key-Value Region": "key-value-region",
    "List-item": "list-item",
    "Document Index": "document-index",
    "Formula": "formula",
    "Code": "code",
    "Text": "text",
}


@register_layout_adapter("nutrient_dws", priority=90)
class NutrientDwsLayoutAdapter(LayoutAdapter):
    """Extract LayoutOutput from Nutrient DWS ``ParseOutput.layout_pages``.

    DWS reports each element's ``bounds`` and its page's ``width``/``height`` in
    the same coordinate space, so boxes pass through unscaled as xyxy and the
    evaluator normalizes by ``image_width``/``image_height`` — unlike
    ``DoclingParseLayoutAdapter``, there is no multiply. Labels are LlamaParse-V3
    strings, so ``model`` is LLAMAPARSE to select that label map.
    """

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        out = inference_result.output
        return isinstance(out, ParseOutput) and bool(out.layout_pages)

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        out = inference_result.output
        if isinstance(out, LayoutOutput):
            if page_filter is None:
                return out
            preds = [p for p in out.predictions if p.page == page_filter]
            return out.model_copy(update={"predictions": preds})

        if not isinstance(out, ParseOutput):
            raise ValueError("NutrientDwsLayoutAdapter requires ParseOutput or LayoutOutput")

        layout_pages = layout_pages_in_page_units(out.layout_pages)
        if not layout_pages:
            raise ValueError("NutrientDwsLayoutAdapter requires non-empty layout_pages")

        selected = [lp for lp in layout_pages if page_filter is None or lp.page_number == page_filter]
        reference = selected[0] if selected else layout_pages[0]
        out_w = max(int(reference.width or 1), 1)
        out_h = max(int(reference.height or 1), 1)

        predictions: list[LayoutPrediction] = []
        markdown_parts: list[str] = []
        for lp in layout_pages:
            if page_filter is not None and lp.page_number != page_filter:
                continue
            if lp.md:
                markdown_parts.append(lp.md)
            for item_idx, item in enumerate(lp.items):
                segments = item.layout_segments or ([item.bbox] if item.bbox is not None else [])
                for seg_idx, seg in enumerate(segments):
                    raw_label = _NUTRIENT_DWS_TO_LLAMAPARSE_V3_LABEL.get(seg.label or item.type or "Text", "text")
                    if item.type == "Table" and item.html:
                        content: LayoutTextContent | LayoutTableContent | None = LayoutTableContent(html=item.html)
                    elif item.value:
                        content = LayoutTextContent(text=item.value)
                    else:
                        content = None
                    predictions.append(
                        LayoutPrediction(
                            bbox=[seg.x, seg.y, seg.x + seg.w, seg.y + seg.h],
                            score=float(seg.confidence or 1.0),
                            label=raw_label,
                            page=lp.page_number,
                            content=content,
                            provider_metadata={
                                "order_index": len(predictions),
                                "item_index": item_idx,
                                "segment_index": seg_idx,
                            },
                        )
                    )

        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.LLAMAPARSE,
            image_width=out_w,
            image_height=out_h,
            predictions=predictions,
            markdown="\n\n".join(markdown_parts),
        )


@register_layout_adapter("mistral_ocr", priority=90)
class MistralOcrLayoutAdapter(NutrientDwsLayoutAdapter):
    """Extract LayoutOutput from Mistral OCR ``ParseOutput.layout_pages`` for cross-eval.

    The ``mistral_ocr`` PARSE provider maps each page's ``blocks`` into
    ``layout_pages`` with normalized [0,1] xywh segments, canonical labels and the
    block text, which is the shape the Nutrient conversion reads. The key must
    stay registered: the matcher fallback resolves Mistral results to
    ``LlamaParseLayoutAdapter``, which reads no attribution blocks from them.
    """


@register_layout_adapter("upstage", priority=90)
class UpstageLayoutAdapter(LayoutAdapter):
    """Convert Upstage's normalized element coordinates to layout predictions."""

    @classmethod
    def matches(cls, inference_result: InferenceResult) -> bool:
        return isinstance(inference_result.output, ParseOutput) and inference_result.pipeline_name.startswith(
            "upstage_"
        )

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        if isinstance(inference_result.output, LayoutOutput):
            if page_filter is None:
                return inference_result.output
            predictions = [p for p in inference_result.output.predictions if p.page == page_filter]
            return inference_result.output.model_copy(update={"predictions": predictions})

        if not isinstance(inference_result.output, ParseOutput):
            raise ValueError("UpstageLayoutAdapter requires ParseOutput or LayoutOutput")

        predictions: list[LayoutPrediction] = []
        for page in inference_result.output.layout_pages:
            if page_filter is not None and page.page_number != page_filter:
                continue
            for item in page.items:
                for segment in item.layout_segments:
                    content = (
                        LayoutTableContent(html=item.html)
                        if item.type == "table"
                        else LayoutTextContent(text=item.value)
                    )
                    predictions.append(
                        LayoutPrediction(
                            bbox=[
                                segment.x * page.width,
                                segment.y * page.height,
                                (segment.x + segment.w) * page.width,
                                (segment.y + segment.h) * page.height,
                            ],
                            score=float(segment.confidence or 1.0),
                            label=segment.label or item.type,
                            page=page.page_number,
                            content=content,
                            provider_metadata={"order_index": len(predictions)},
                        )
                    )

        first_page = inference_result.output.layout_pages[0] if inference_result.output.layout_pages else None
        return LayoutOutput(
            task_type="layout_detection",
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.UPSTAGE_LAYOUT,
            image_width=max(int(first_page.width if first_page else 1), 1),
            image_height=max(int(first_page.height if first_page else 1), 1),
            predictions=predictions,
        )


_PROVIDUS_CANONICAL_LABELS = {
    "Caption",
    "Footnote",
    "Formula",
    "List-item",
    "Page-footer",
    "Page-header",
    "Picture",
    "Section-header",
    "Table",
    "Text",
    "Title",
}


def _providus_pixel_box(raw_box: Any, width: float, height: float) -> list[float] | None:
    """Scale a [x0, y0, x1, y1] box from 0-1 to page pixels. Return None if the box is not usable."""
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        return None
    try:
        x0, y0, x1, y1 = (min(max(float(v), 0.0), 1.0) for v in raw_box)
    except (TypeError, ValueError):
        return None
    if x1 <= x0 or y1 <= y0:
        return None
    return [x0 * width, y0 * height, x1 * width, y1 * height]


@register_layout_adapter("providus_vlm_mini", priority=100)
class ProvidusVlmMiniLayoutAdapter(LayoutAdapter):
    """Adapter for providus-vl-mini: turns the layout items kept in `raw_output["pages"]` into `LayoutOutput`.

    A "Chart" item becomes a Picture with the attribute picture_type=chart. An unknown category becomes Text.
    """

    def to_layout_output(
        self,
        inference_result: InferenceResult,
        *,
        page_filter: int | None = None,
    ) -> LayoutOutput:
        pages = [p for p in inference_result.raw_output.get("pages", []) if isinstance(p, dict)]
        sizes = [(p.get("image_width"), p.get("image_height")) for p in pages if p.get("image_width")]
        image_width, image_height = (int(sizes[0][0]), int(sizes[0][1])) if sizes else (1, 1)

        layout_pages: list[ParseLayoutPageIR] = []
        predictions: list[LayoutPrediction] = []
        for page in pages:
            number = int(page["page_number"])
            width = float(page.get("image_width") or image_width)
            height = float(page.get("image_height") or image_height)
            items: list[LayoutItemIR] = []
            for raw in page.get("items") or []:
                box = _providus_pixel_box(raw.get("bbox"), width, height) if isinstance(raw, dict) else None
                if box is None:
                    continue
                category = str(raw.get("category") or "")
                attributes = {"picture_type": "chart"} if category == "Chart" else {}
                label = "Picture" if category == "Chart" else category
                if label not in _PROVIDUS_CANONICAL_LABELS:
                    label = "Text"
                text = str(raw.get("text") or "")
                segment = LayoutSegmentIR(x=box[0], y=box[1], w=box[2] - box[0], h=box[3] - box[1], label=label)
                items.append(
                    LayoutItemIR(
                        type=label,
                        md=text,
                        html=text if label == "Table" else "",
                        bbox=segment,
                        score=1.0,
                        attributes=attributes,
                    )
                )
                predictions.append(
                    LayoutPrediction(
                        bbox=box,
                        score=1.0,
                        label=label,
                        page=number,
                        content=LayoutTableContent(html=text) if label == "Table" else LayoutTextContent(text=text),
                        attributes=attributes,
                        provider_metadata={"order_index": len(predictions)},
                    )
                )
            layout_pages.append(
                ParseLayoutPageIR(
                    page_number=number,
                    width=width,
                    height=height,
                    md=str(page.get("markdown") or ""),
                    items=items,
                )
            )

        output = LayoutOutput(
            example_id=inference_result.request.example_id,
            pipeline_name=inference_result.pipeline_name,
            model=LayoutDetectionModel.PROVIDUS_VLM_MINI_LAYOUT,
            image_width=image_width,
            image_height=image_height,
            layout_pages=layout_pages,
            predictions=predictions,
            markdown=getattr(inference_result.output, "markdown", ""),
        )
        return filter_layout_output(output, page_filter)
