# ruff: noqa: E501  # Verbatim model prompt.
"""Infinity-Parser3 doc2json inference over the vLLM chat completions API."""

import base64
import io
import json
import logging
import math
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from pdf2image import convert_from_path
from PIL import Image

from parse_bench.inference.providers.base import (
    Provider,
    ProviderConfigError,
    ProviderError,
    ProviderPermanentError,
    ProviderRateLimitError,
    ProviderTransientError,
)
from parse_bench.inference.providers.registry import register_provider
from parse_bench.schemas.parse_output import LayoutItemIR, LayoutSegmentIR, PageIR, ParseLayoutPageIR, ParseOutput
from parse_bench.schemas.pipeline import PipelineSpec
from parse_bench.schemas.pipeline_io import InferenceRequest, InferenceResult, RawInferenceResult
from parse_bench.schemas.product import ProductType

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "infly/Infinity-Parser3-Preview"
DEFAULT_API_URL = "http://localhost:8000/v1/chat/completions"

# Use the same whole-page prompt for every group.
PROMPT_DOC2JSON_WITH_FORMAT = r"""Please output the layout information from the PDF image, including each layout element's bbox, its category, and the corresponding text content within the bbox.
1. Bbox format: [x1, y1, x2, y2]
2. Layout Categories: The possible categories are ['header', 'title', 'text', 'figure', 'table', 'formula', 'figure_caption', 'table_caption', 'formula_caption', 'figure_footnote', 'table_footnote', 'page_footnote', 'footer'].
3. Text Extraction & Formatting Rules:
    - Figure: For the 'figure' category, the text field should be empty string.
    - Formula: Write inline math as $LaTeX$ and display math as $$LaTeX$$, including in lists and tables. Omit all formula renderer markup.
    - Table: Format its text as HTML, preserving the table structure. Keep rowspan and colspan on td and th only.
    - All Others (Text, Title, List, etc.): Format their text as HTML.
    - HTML Tags: Preserve the original tag names, nesting and whitespace of the current page fragment using only these HTML tags: b, br, caption, code, dd, del, dl, dt, em, h1, h2, h3, h4, h5, h6, i, ins, kbd, li, mark, ol, p, pre, s, span, strike, strong, sub, sup, table, tbody, td, tfoot, th, thead, tr, tt, u, ul. Keep the original <span> and <mark> wrappers for text color and highlights even when they have no attributes.
    - HTML Attributes: Omit style, class, id, color and all other attributes. Discard foreground and background color values.
4. Constraints:
    - The output text must be the original text from the image, with no translation.
    - All layout elements must be sorted according to human reading order.
5. Final Output: The entire output must be a single JSON object."""

PROMPT_DEEP_PARSING = "Extract and format the chart data as a HTML table."

_LABELS = {
    "header": "Page-header",
    "title": "Section-header",
    "text": "Text",
    "list": "List-item",
    "figure": "Picture",
    "table": "Table",
    "formula": "Formula",
    "figure_caption": "Caption",
    "table_caption": "Caption",
    "formula_caption": "Caption",
    "figure_footnote": "Footnote",
    "table_footnote": "Footnote",
    "page_footnote": "Footnote",
    "footer": "Page-footer",
}

_FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*?)(?:\r?\n[ \t]*```|\Z)", re.IGNORECASE | re.DOTALL)
_ESCAPE = re.compile(r'\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})|\\')
_HEADING = re.compile(r"<(h[1-6])(?:\s[^>]*)?>.*?</\1\s*>", re.IGNORECASE | re.DOTALL)


def _image_url(image: Image.Image) -> str:
    """Align the sent image to a 32-pixel grid, keeping the original for crops and coordinates."""
    width, height = image.size
    w, h = max(1, round(width / 32)), max(1, round(height / 32))
    if w * h > 16384 or w * h < 2:
        # Keep between 2,048 and 16,777,216 pixels, rounding toward the allowed range.
        limit, rounding = (16384, math.floor) if w * h > 16384 else (2, math.ceil)
        scale = math.sqrt(limit / (width * height))
        w, h = max(1, rounding(width * scale)), max(1, rounding(height * scale))
    size = (w * 32, h * 32)
    if size != image.size:
        image = image.resize(size)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def load_images(path: Path, *, use_cropbox: bool) -> list[Image.Image]:
    if path.suffix.lower() == ".pdf":
        pages = convert_from_path(str(path), dpi=300, use_cropbox=use_cropbox)
        if not pages:
            raise ProviderPermanentError(f"Failed to render PDF pages: {path}")
        return pages
    with Image.open(path) as image:
        return [image.convert("RGB")]


def _decode(value: Any, *, model_response: bool) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text.startswith(("{", "[")) and (fence := _FENCE.search(text)):
        text = fence.group(1).strip()
    # Only model arrays can be truncated. Never drop elements from an archive.
    if model_response and text.startswith("[") and not text.endswith("]") and "}" in text:
        text = text[: text.rindex("}") + 1] + "]"
    if "\\" in text:
        text = _ESCAPE.sub(lambda m: "\\\\" if m[0] == "\\" else m[0], text)
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProviderPermanentError(f"Invalid doc2json at character {exc.pos}: {exc.msg}") from exc


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def page_elements(value: Any, width: float, height: float, *, model_response: bool = False) -> list[dict[str, Any]]:
    """Return pixel-space elements without modifying saved raw data.

    Model responses and historical object-shaped archives use [0, 1000].
    Archived arrays, including Markdown layout sidecars, already contain pixels.
    """
    payload = _decode(value, model_response=model_response)
    scale = model_response or isinstance(payload, dict)
    if isinstance(payload, dict):
        payload = payload.get("elements", [payload])
    if not isinstance(payload, list):
        raise ProviderPermanentError("Expected a doc2json array, element, or object containing an elements array")
    if scale and payload and not all(_finite(d) and d > 0 for d in (width, height)):
        raise ProviderPermanentError("Missing positive page dimensions for doc2json")
    elements = []
    for index, item in enumerate(payload):
        bbox = item.get("bbox") if isinstance(item, dict) else None
        if not isinstance(bbox, list) or len(bbox) != 4 or not all(_finite(c) for c in bbox):
            raise ProviderPermanentError(f"Expected a four-number bbox at doc2json index {index}")
        if scale:
            pixels = [int(c / 1000 * size) for c, size in zip(bbox, (width, height, width, height), strict=True)]
            item = {**item, "bbox": pixels}
        elements.append(item)
    return elements


def _layout_item(element: dict[str, Any]) -> LayoutItemIR:
    label = _LABELS.get(str(element.get("category", "")).strip().lower(), "Text")
    text = str(element.get("text") or "")
    if text and label == "Section-header":
        fragment = text.strip()
        heading = _HEADING.match(fragment)
        if not heading or heading.end() != len(fragment):
            text = f"# {text.lstrip('# ')}"
    elif text and label == "Formula":
        text = "$$" + text.strip().strip("$").strip() + "$$"

    x1, y1, x2, y2 = element["bbox"]
    box = LayoutSegmentIR(x=x1, y=y1, w=x2 - x1, h=y2 - y1, label=label, confidence=1.0)
    return LayoutItemIR(
        type=label, md=text, value=text, html=text if label == "Table" else "", bbox=box, layout_segments=[box]
    )


def normalize_page(page: dict[str, Any], number: int, output_format: str) -> ParseLayoutPageIR:
    config = page.get("_config") or {}
    width, height = config.get("page_width", 0), config.get("page_height", 0)
    markdown = config.get("output_format", output_format) == "md"
    if markdown and "layout_elements" not in page:
        raise ProviderPermanentError("Archived Parser3 Markdown lacks layout elements, rerun inference to recover them")
    elements = page_elements(page.get("layout_elements" if markdown else "result"), width, height)
    items = [_layout_item(element) for element in elements]
    md = "\n\n".join(item.md for item in items if item.md)
    return ParseLayoutPageIR(
        page_number=number,
        width=width,
        height=height,
        md=md,
        text=md,
        page_header_markdown=" ".join(item.value for item in items if item.type == "Page-header"),
        page_footer_markdown=" ".join(item.value for item in items if item.type == "Page-footer"),
        original_orientation_angle=0,
        items=items,
    )


@register_provider("infinity_parser3")
class InfinityParser3Provider(Provider):
    """Parse each page independently and optionally extract HTML tables from figures."""

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None):
        super().__init__(provider_name, base_config)
        config = self.base_config
        if config.get("backend", "vllm-server") != "vllm-server":
            raise ProviderConfigError("Infinity-Parser3 requires backend='vllm-server'")
        if config.get("task_type", "doc2json") != "doc2json":
            raise ProviderConfigError("Infinity-Parser3 prompt requires task_type='doc2json'")
        self._output_format = config.get("output_format", "json")
        if self._output_format not in ("json", "md"):
            raise ProviderConfigError("Infinity-Parser3 output_format must be 'json' or 'md'")
        self._model_name = os.getenv("INFINITY_PARSER3_MODEL_NAME") or config.get("model_name", DEFAULT_MODEL_NAME)
        self._api_url = config.get("api_url") or os.getenv("INFINITY_PARSER3_API_URL") or DEFAULT_API_URL
        self._api_url = self._api_url.rstrip("/")
        if self._api_url.endswith("/v1"):
            self._api_url += "/chat/completions"
        self._api_key = (
            config.get("api_key") or os.getenv("INFINITY_PARSER3_API_KEY") or os.getenv("VLLM_API_KEY") or "EMPTY"
        )
        self._timeout = float(os.getenv("INFINITY_PARSER3_TIMEOUT") or config.get("timeout", 180))
        self._use_cropbox = config.get("use_cropbox", True)
        self._max_new_tokens = config.get("max_new_tokens") or 32768
        self._temperature = config.get("temperature", 0.0)
        groups = config.get("deep_parsing_groups", ("chart", "charts"))
        self._deep_groups = frozenset(groups) if config.get("deep_parsing_mode", True) else frozenset()

    def _complete(
        self, client: httpx.Client, image: Image.Image, prompt: str, *, max_tokens: int, temperature: float = 0.0
    ) -> str:
        content = [
            {"type": "image_url", "image_url": {"url": _image_url(image)}},
            {"type": "text", "text": prompt},
        ]
        try:
            response = client.post(
                self._api_url,
                json={
                    "model": self._model_name,
                    "messages": [{"role": "user", "content": content}],
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "top_p": 1.0,
                },
            )
        except httpx.TransportError as exc:
            raise ProviderTransientError(f"Infinity-Parser3 request failed: {exc}") from exc
        status = response.status_code
        if not response.is_success:
            error = f"Infinity-Parser3 HTTP {status}: {response.text[:300]}"
            if status in (401, 403):
                raise ProviderConfigError(error)
            if status == 429:
                raise ProviderRateLimitError(error)
            if status >= 500 or status == 408:
                raise ProviderTransientError(error)
            raise ProviderPermanentError(error)
        try:
            result = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise ProviderPermanentError("Invalid Infinity-Parser3 chat completion") from exc
        if not isinstance(result, str) or not result.strip():
            raise ProviderPermanentError("Empty Infinity-Parser3 chat completion")
        return result

    def _parse_figures(self, client: httpx.Client, image: Image.Image, elements: list[dict[str, Any]]) -> None:
        for element in elements:
            if str(element.get("category", "")).strip().lower() != "figure":
                continue
            x1, y1, x2, y2 = element["bbox"]
            left, top = max(x1, 0), max(y1, 0)
            right, bottom = min(x2, image.width), min(y2, image.height)
            if right <= left or bottom <= top:
                continue
            crop = image.crop((left, top, right, bottom))
            try:
                element["text"] = self._complete(client, crop, PROMPT_DEEP_PARSING, max_tokens=2048)
            except ProviderError:
                logger.warning("Figure parsing failed, keeping the original figure content", exc_info=True)

    def _parse_page(self, client: httpx.Client, image: Image.Image, group: str) -> dict[str, Any]:
        response = self._complete(
            client, image, PROMPT_DOC2JSON_WITH_FORMAT, max_tokens=self._max_new_tokens, temperature=self._temperature
        )
        elements = page_elements(response, image.width, image.height, model_response=True)
        if group in self._deep_groups or "*" in self._deep_groups:
            self._parse_figures(client, image, elements)

        page: dict[str, Any] = {
            "_config": {
                "provider": self.provider_name,
                "model_name": self._model_name,
                "backend": "vllm-server",
                "api_url": self._api_url,
                "task_type": "doc2json",
                "output_format": self._output_format,
                "page_width": image.width,
                "page_height": image.height,
            },
        }
        if self._output_format == "md":
            page["layout_elements"] = elements
            page["result"] = "\n\n".join(str(item["text"]) for item in elements if item.get("text"))
        else:
            page["result"] = json.dumps(elements, ensure_ascii=False)
        return page

    def run_inference(self, pipeline: PipelineSpec, request: InferenceRequest) -> RawInferenceResult:
        if request.product_type != ProductType.PARSE:
            raise ProviderPermanentError(f"Infinity-Parser3 only supports PARSE, got {request.product_type}")
        path = Path(request.source_file_path)
        if not path.is_file():
            raise ProviderPermanentError(f"Source file not found: {path}")

        started = datetime.now()
        try:
            images = load_images(path, use_cropbox=self._use_cropbox)
        except Exception as exc:
            raise ProviderPermanentError(f"Could not render {path}: {exc}") from exc

        # The runner shares a provider between threads. Keep group selection local to the document.
        group = request.example_id.partition("/")[0]
        pages = []
        with httpx.Client(timeout=self._timeout, headers={"Authorization": f"Bearer {self._api_key}"}) as client:
            for number, image in enumerate(images, 1):
                try:
                    pages.append(self._parse_page(client, image, group))
                except ProviderPermanentError as exc:
                    raise ProviderPermanentError(f"{request.example_id}, page {number}: {exc}") from exc
        raw = pages[0] if len(pages) == 1 else {**pages[0], "page_results": pages}
        completed = datetime.now()
        return RawInferenceResult(
            request=request,
            pipeline=pipeline,
            pipeline_name=pipeline.pipeline_name,
            product_type=request.product_type,
            raw_output=raw,
            started_at=started,
            completed_at=completed,
            latency_in_ms=int((completed - started).total_seconds() * 1000),
        )

    def normalize(self, raw_result: RawInferenceResult) -> InferenceResult:
        if raw_result.product_type != ProductType.PARSE:
            raise ProviderPermanentError(f"Infinity-Parser3 only supports PARSE, got {raw_result.product_type}")
        raw = raw_result.raw_output
        example_id = raw_result.request.example_id
        layout_pages: list[ParseLayoutPageIR] = []
        for number, page in enumerate(raw.get("page_results") or [raw], 1):
            try:
                layout_pages.append(normalize_page(page, number, self._output_format))
            except ProviderPermanentError as exc:
                raise ProviderPermanentError(f"{example_id}, page {number}: {exc}") from exc
        output = ParseOutput(
            example_id=example_id,
            pipeline_name=raw_result.pipeline_name,
            pages=[PageIR(page_index=i, markdown=p.md) for i, p in enumerate(layout_pages)],
            layout_pages=layout_pages,
            markdown="\n\n".join(p.md for p in layout_pages if p.md),
        )
        return InferenceResult(
            request=raw_result.request,
            pipeline_name=raw_result.pipeline_name,
            product_type=raw_result.product_type,
            raw_output=raw,
            output=output,
            started_at=raw_result.started_at,
            completed_at=raw_result.completed_at,
            latency_in_ms=raw_result.latency_in_ms,
        )
