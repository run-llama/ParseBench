"""Uzhi-OCR-Luma 3.2.3 (Uzhi-AI/Uzhi-OCR-Luma-3.2.3): open-weight 0.85B Apache-2.0 document parser served with vLLM.

Single standalone 0.85B BF16 checkpoint (852,985,920 params, 0 LoRA adapters) paired with the pure
Apache-2.0 `uzhi_ocr_luma.pb2_apache2` runtime (`pypdfium2` + `Pillow` + `numpy`, zero PyMuPDF/fitz,
zero subset routing, zero external GPU layout server):

1. Whole-page structured parse (`document_structured` prompt) returns reading-order regions
   with `[0, 1000)` bounding boxes.
2. Content-triggered refinement crops detected charts and dense tables with the exact same
   single weight using pure-pixel prompts (zero PDF text injected into VLM prompts by default).
3. Four explicit, transparent modes:
   - `pure_vision`: zero PDF inspection beyond raster rendering.
   - `open_weight_layout_only` (`uzhi_ocr_luma_3_2_3`, Open Weight — OCRia-1 layout parity):
     zero Markdown mutation (100% verbatim VLM Markdown), pure-CPU `pypdfium2` visual-ink
     bounding-box tightening ONLY for layout coordinates (zero external GPU layout server).
   - `open_weight_grounding`: adds pure-CPU `pypdfium2` typography/decoration alignment.
   - `document_parser_full` (`uzhi_ocr_luma_3_2_3_parser`, Document Parsers): adds universal
     ISO-32000 AcroForm/checkbox reconciliation, table verification, and vector chart calibration.

Serve the model (vLLM) and install the pure Apache-2.0 client::

    vllm serve Uzhi-AI/Uzhi-OCR-Luma-3.2.3 \
      --served-model-name uzhi-ocr-luma-3.2.3 \
      --dtype bfloat16 --max-model-len 32768 \
      --limit-mm-per-prompt '{"image": 1, "video": 0}' --port 8000

    pip install "git+https://github.com/Uzhi-AI/uzhi-ocr-luma.git@v3.2.3.3"

Then::

    UZHI_LUMA_ENDPOINT_URL=http://localhost:8000/v1 \
    uv run parse-bench run uzhi_ocr_luma_3_2_3 --dataset parsebench-2

Config (env, or the pipeline config):
  UZHI_LUMA_ENDPOINT_URL            vLLM OpenAI-compatible base URL ending in /v1 (required)
  UZHI_LUMA_MODEL                   served model name                             (default uzhi-ocr-luma-3.2.3)
  UZHI_LUMA_GROUNDING_MODE          open_weight_layout_only | pure_vision | open_weight_grounding | document_parser_full
                                                                                  (default open_weight_layout_only)
  UZHI_LUMA_DUALMODE_PDF_GROUNDING  1 | 0: optional PDF axis/grid prompt context  (default 0)
"""

from __future__ import annotations

import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from parse_bench.inference.providers.base import (
    Provider,
    ProviderConfigError,
    ProviderPermanentError,
    ProviderTransientError,
)
from parse_bench.inference.providers.registry import register_provider
from parse_bench.schemas.parse_output import (
    LayoutItemIR,
    LayoutSegmentIR,
    PageIR,
    ParseLayoutPageIR,
    ParseOutput,
)
from parse_bench.schemas.pipeline import PipelineSpec
from parse_bench.schemas.pipeline_io import InferenceRequest, InferenceResult, RawInferenceResult
from parse_bench.schemas.product import ProductType

MODEL_REPO = "Uzhi-AI/Uzhi-OCR-Luma-3.2.3"
DEFAULT_MODEL = "uzhi-ocr-luma-3.2.3"
PAGE_SEPARATOR = "\n\n"
_PDFIUM_LOCK = threading.Lock()

_LABEL_TO_TYPE: dict[str, tuple[str, str]] = {
    "doc_title": ("title", "Title"),
    "paragraph_title": ("heading", "Section-header"),
    "text": ("text", "Text"),
    "content": ("text", "Text"),
    "abstract": ("text", "Text"),
    "aside_text": ("text", "Text"),
    "vertical_text": ("text", "Text"),
    "reference_content": ("text", "Text"),
    "table": ("table", "Table"),
    "chart": ("picture", "Picture"),
    "image": ("picture", "Picture"),
    "seal": ("picture", "Picture"),
    "header_image": ("picture", "Picture"),
    "footer_image": ("picture", "Picture"),
    "figure_title": ("caption", "Caption"),
    "display_formula": ("formula", "Formula"),
    "inline_formula": ("formula", "Formula"),
    "formula_number": ("text", "Text"),
    "header": ("header", "Page-header"),
    "footer": ("footer", "Page-footer"),
    "footnote": ("footnote", "Footnote"),
    "vision_footnote": ("footnote", "Footnote"),
    "number": ("footer", "Page-footer"),
    "algorithm": ("text", "Text"),
}


def _parse_bool_flag(raw: Any, default: bool) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    s = str(raw).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    return default


def _count_document_pages(source_path: Path, max_pages: int) -> int:
    if source_path.suffix.lower() != ".pdf":
        return 1
    import pypdfium2 as pdfium

    with _PDFIUM_LOCK:
        pdf = pdfium.PdfDocument(str(source_path))
        try:
            n_pages = len(pdf)
        finally:
            pdf.close()
    if n_pages <= 0:
        raise ProviderPermanentError("Document rendered to zero pages.")
    if n_pages > max_pages:
        raise ProviderPermanentError(f"Document has {n_pages} pages > max_pages={max_pages}.")
    return n_pages


def _load_clean_apache2_runtime() -> tuple[Any, Any]:
    try:
        from uzhi_ocr_luma.pb2_apache2.apache2_grounding import apply_apache2_grounding
        from uzhi_ocr_luma.pb2_apache2.single_weight_client import SingleWeightVllmParser
    except ImportError as exc:
        raise ProviderConfigError(
            "Uzhi-OCR-Luma 3.2.3 provider requires `uzhi-ocr-luma>=3.2.3` "
            '(install via `pip install "git+https://github.com/Uzhi-AI/uzhi-ocr-luma.git@v3.2.3.3"`).'
        ) from exc
    return SingleWeightVllmParser, apply_apache2_grounding


@register_provider("uzhi_ocr_luma")
class UzhiOcrLumaProvider(Provider):
    """Uzhi-OCR-Luma 3.2.3 (0.85B, Apache-2.0) served via an OpenAI-compatible vLLM endpoint."""

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None):
        super().__init__(provider_name, base_config)
        cfg = self.base_config
        self._endpoint_url = (cfg.get("endpoint_url") or os.getenv("UZHI_LUMA_ENDPOINT_URL") or "").rstrip("/")
        if not self._endpoint_url:
            raise ProviderConfigError(
                "UZHI_LUMA_ENDPOINT_URL is required "
                f"(vLLM OpenAI-compatible base URL ending in /v1, serving {MODEL_REPO})."
            )
        self._model = str(cfg.get("model") or os.getenv("UZHI_LUMA_MODEL") or DEFAULT_MODEL)
        self._grounding_mode = str(
            cfg.get("grounding_mode") or os.getenv("UZHI_LUMA_GROUNDING_MODE") or "open_weight_layout_only"
        ).strip()
        if self._grounding_mode not in (
            "pure_vision",
            "open_weight_layout_only",
            "open_weight_grounding",
            "document_parser_full",
        ):
            raise ProviderConfigError(
                f"Unsupported grounding_mode {self._grounding_mode!r}; "
                "expected 'open_weight_layout_only', 'pure_vision', 'open_weight_grounding', or 'document_parser_full'."
            )
        is_pure_vision = self._grounding_mode == "pure_vision"
        env_dm = os.getenv("UZHI_LUMA_DUALMODE_PDF_GROUNDING")
        cfg_dm = cfg.get("enable_dualmode_pdf_grounding")
        self._enable_dualmode_pdf_grounding = (
            _parse_bool_flag(env_dm, default=_parse_bool_flag(cfg_dm, default=False)) and not is_pure_vision
        )
        self._enable_pdf_ir_inspection = (
            _parse_bool_flag(cfg.get("enable_pdf_ir_inspection"), default=True) and not is_pure_vision
        )
        self._enable_selective_vecview_charts = (
            _parse_bool_flag(
                cfg.get("enable_selective_vecview_charts"),
                default=(self._grounding_mode == "document_parser_full"),
            )
            and not is_pure_vision
        )
        self._dpi = float(cfg.get("dpi", 260.0))
        self._full_page_max_side = int(cfg.get("full_page_max_side", 2600))
        self._crop_dpi = float(cfg.get("crop_dpi", 350.0))
        self._chart_crop_dpi = float(cfg.get("chart_crop_dpi", 450.0))
        self._timeout = float(cfg.get("timeout", 600.0))
        self._max_pages = int(cfg.get("max_pages", 400))

    def run_inference(self, pipeline: PipelineSpec, request: InferenceRequest) -> RawInferenceResult:
        if request.product_type != ProductType.PARSE:
            raise ProviderPermanentError("UzhiOcrLumaProvider only supports PARSE.")
        source_path = Path(request.source_file_path)
        if not source_path.is_file():
            raise ProviderPermanentError(f"Source file not found: {source_path}")

        SingleWeightVllmParser, apply_apache2_grounding = _load_clean_apache2_runtime()
        n_pages = _count_document_pages(source_path, self._max_pages)

        client = SingleWeightVllmParser(
            endpoint_url=self._endpoint_url,
            model_name=self._model,
            full_page_dpi=self._dpi,
            full_page_max_side=self._full_page_max_side,
            crop_dpi=self._crop_dpi,
            chart_crop_dpi=self._chart_crop_dpi,
            timeout_sec=self._timeout,
            enable_dualmode_pdf_grounding=self._enable_dualmode_pdf_grounding,
            enable_pdf_ir_inspection=self._enable_pdf_ir_inspection,
            enable_selective_vecview_charts=self._enable_selective_vecview_charts,
        )

        started_at = datetime.now()
        page_records: list[dict[str, Any]] = []
        try:
            for page_index in range(n_pages):
                raw_res = client.parse_pdf_page(source_path, page_index=page_index)
                regions, markdown, _stats = apply_apache2_grounding(
                    raw_res.regions,
                    source_path,
                    page_index=page_index,
                    mode=self._grounding_mode,
                    auto_derotate_cw=int(getattr(raw_res, "auto_derotate_cw", 0)),
                )
                page_records.append(
                    {
                        "page_index": page_index,
                        "width_px": float(raw_res.page_width_px),
                        "height_px": float(raw_res.page_height_px),
                        "markdown": str(markdown or ""),
                        "regions": list(regions or []),
                    }
                )
        except (ProviderPermanentError, ProviderTransientError, ProviderConfigError):
            raise
        except Exception as exc:
            raise ProviderTransientError(f"Uzhi-OCR-Luma inference failed: {exc}") from exc

        completed_at = datetime.now()
        return RawInferenceResult(
            request=request,
            pipeline=pipeline,
            pipeline_name=pipeline.pipeline_name,
            product_type=request.product_type,
            raw_output={"num_pages": len(page_records), "pages": page_records},
            started_at=started_at,
            completed_at=completed_at,
            latency_in_ms=max(0, int((completed_at - started_at).total_seconds() * 1000)),
        )

    def normalize(self, raw_result: RawInferenceResult) -> InferenceResult:
        if raw_result.product_type != ProductType.PARSE:
            raise ProviderPermanentError("UzhiOcrLumaProvider only supports PARSE.")
        raw = raw_result.raw_output if isinstance(raw_result.raw_output, dict) else {}
        page_records = raw.get("pages") or []

        pages: list[PageIR] = []
        layout_pages: list[ParseLayoutPageIR] = []
        md_chunks: list[str] = []

        for idx, rec in enumerate(page_records):
            md = str(rec.get("markdown") or "")
            pages.append(PageIR(page_index=idx, markdown=md))
            if md:
                md_chunks.append(md)

            w_px = float(rec.get("width_px") or 1.0)
            h_px = float(rec.get("height_px") or 1.0)
            items: list[LayoutItemIR] = []
            for reg in rec.get("regions") or []:
                bbox = reg.get("bbox")
                if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                    continue
                x1, y1, x2, y2 = (float(v) for v in bbox)
                if x2 <= x1 or y2 <= y1:
                    continue
                cat = str(reg.get("category") or "text").strip().lower()
                item_type, label = _LABEL_TO_TYPE.get(cat, ("text", "Text"))
                seg = LayoutSegmentIR(
                    x=round(x1 / 1000.0, 4),
                    y=round(y1 / 1000.0, 4),
                    w=round((x2 - x1) / 1000.0, 4),
                    h=round((y2 - y1) / 1000.0, 4),
                    label=label,
                    confidence=1.0,
                )
                content = str(reg.get("content") or "").strip()
                items.append(
                    LayoutItemIR(
                        type=item_type,
                        value=content,
                        md=content,
                        html=content if item_type == "table" else "",
                        bbox=seg,
                        layout_segments=[seg],
                    )
                )

            layout_pages.append(
                ParseLayoutPageIR(
                    page_number=idx + 1,
                    width=w_px,
                    height=h_px,
                    md=md,
                    text=md,
                    items=items,
                )
            )

        output = ParseOutput(
            task_type="parse",
            example_id=raw_result.request.example_id,
            pipeline_name=raw_result.pipeline_name,
            pages=pages,
            layout_pages=layout_pages,
            markdown=PAGE_SEPARATOR.join(md_chunks),
        )
        return InferenceResult(
            request=raw_result.request,
            pipeline_name=raw_result.pipeline_name,
            product_type=raw_result.product_type,
            raw_output={"num_pages": len(pages)},
            output=output,
            started_at=raw_result.started_at,
            completed_at=raw_result.completed_at,
            latency_in_ms=raw_result.latency_in_ms,
        )
