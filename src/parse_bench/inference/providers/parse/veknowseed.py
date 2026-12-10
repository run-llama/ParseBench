"""Provider for VeKnow-Parser PARSE.

VeKnow-Parser is an in-house pure-vision document parsing pipeline: a fine-tuned
layout-detection model (VeKnowLayoutV1) locates reading-order blocks, and an
orchestrated pure-vision VLM pipeline performs full-page transcription, cross-checking,
chart extraction and markdown-to-layout alignment. The service is consumed
through a self-serve asynchronous HTTP API: callers upload pre-rendered
300-DPI page images, poll the job, and receive markdown plus a normalized
layout JSON (0..1000 bounding boxes per page).

The provider renders the source PDF to 300-DPI RGB page images locally
(PDF text layers are never read), submits the images as one idempotent job,
polls until completion and normalizes the response into the ParseBench
schemas.

Configuration:

- Environment: ``VEKNOWSEED_API_KEY`` (bearer token, self-serve sign-up).
  ``VEKNOWSEED_BASE_URL`` optionally overrides the service root (default:
  https://cdp-api.console.volcengine.com/cdp-staging/marketing_agent/veknowparser).
- Pipeline config: ``dpi`` (default 300), ``timeout`` (per-document job
  deadline, seconds), ``poll_interval`` (seconds), the three parsing switches
  (``drop_header_footer``, ``enable_chart_understanding``,
  ``export_layout_json``) and ``cost_per_page_usd`` for cost accounting.

Quick start::

    uv run parse-bench run veknowseed_seed21pro_300dpi --max_concurrent 4
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from parse_bench.inference.providers.base import (
    Provider,
    ProviderConfigError,
    ProviderPermanentError,
    ProviderRateLimitError,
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
from parse_bench.schemas.pipeline_io import (
    InferenceRequest,
    InferenceResult,
    RawInferenceResult,
)
from parse_bench.schemas.product import ProductType

_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
_POLL_INTERVAL_S = 30.0
_SUBMIT_TIMEOUT_S = 600.0
# PyMuPDF's C layer is not safe for concurrent rasterization across threads;
# serialize renders process-wide (the runner fans out via ThreadPoolExecutor).
_RENDER_LOCK = threading.Lock()
_DEFAULT_BASE_URL = "https://cdp-api.console.volcengine.com/cdp-staging/marketing_agent/veknowparser"


@register_provider("veknowseed")
class VeKnowSeedProvider(Provider):
    """Provider for the VeKnow-Parser asynchronous parsing API."""

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None) -> None:
        super().__init__(provider_name, base_config)
        self.base_url = (os.environ.get("VEKNOWSEED_BASE_URL") or _DEFAULT_BASE_URL).rstrip("/")
        self.api_key = os.environ.get("VEKNOWSEED_API_KEY") or ""
        if not self.api_key:
            raise ProviderConfigError(
                "VeKnow-Parser requires VEKNOWSEED_API_KEY (self-serve sign-up, see the pipeline docs)."
            )

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #

    def _render_pdf_to_pages(self, source_path: Path, dpi: int) -> tuple[list[Path], Path, dict[str, list[float]]]:
        """Render the PDF to 300-DPI RGB page images (client side); return
        (image paths in page order, temp dir, page sizes in PDF points)."""
        try:
            import pymupdf
        except ImportError as exc:
            raise ProviderConfigError(
                "pymupdf is required to render PDFs for VeKnow-Parser "
                "(install with `uv sync --extra veknowseed` or `pip install pymupdf`)."
            ) from exc
        suffix = source_path.suffix.lower()
        if suffix in _MIME:
            # Input is already an image: copy it as page 1 without rescaling
            # (treating it as a 72-DPI document would upscale it ~4.17x).
            work_dir = Path(tempfile.mkdtemp(prefix="veknowseed_pages_"))
            out = work_dir / f"page_0001{suffix}"
            shutil.copyfile(source_path, out)
            with pymupdf.open(out) as img_doc:
                rect = img_doc[0].rect
            page_sizes = {"1": [float(rect.width), float(rect.height)]}
            return [out], work_dir, page_sizes
        work_dir = Path(tempfile.mkdtemp(prefix="veknowseed_pages_"))
        page_sizes: dict[str, list[float]] = {}
        paths: list[Path] = []
        with _RENDER_LOCK:
            doc = pymupdf.open(str(source_path))
            try:
                for i, page in enumerate(doc, start=1):
                    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB)
                    out = work_dir / f"page_{i:04d}.png"
                    pix.save(str(out))
                    paths.append(out)
                    page_sizes[str(i)] = [float(page.rect.width), float(page.rect.height)]
            finally:
                doc.close()
        if not paths:
            raise ProviderPermanentError(f"no pages rendered from {source_path}")
        return paths, work_dir, page_sizes

    def _submit_job(self, paths: list[Path], options: dict[str, Any]) -> str:
        files = [
            ("files", (p.name, p.read_bytes(), _MIME.get(p.suffix.lower(), "application/octet-stream"))) for p in paths
        ]
        try:
            resp = httpx.post(
                f"{self.base_url}/v1/parse/jobs",
                headers={"Authorization": f"Bearer {self.api_key}"},
                files=files,
                data={"options": json.dumps(options, ensure_ascii=False)},
                timeout=_SUBMIT_TIMEOUT_S,
            )
        except httpx.HTTPError as exc:
            # ReadTimeout / ConnectTimeout / ConnectError / RemoteProtocolError:
            # transport-layer failures are retryable — hand them to the runner's
            # retry ladder instead of failing the whole document.
            raise ProviderTransientError(f"submit transport error: {exc}") from exc
        if resp.status_code in (200, 202):
            return resp.json()["job_id"]
        if resp.status_code == 401:
            # Bad key: fail fast with a config error (no point retrying).
            raise ProviderConfigError(f"authentication failed (HTTP 401): {resp.text[:200]}")
        if resp.status_code == 429:
            raise ProviderRateLimitError(f"submit rate limited: {resp.text[:200]}")
        if resp.status_code >= 500:
            raise ProviderTransientError(f"submit transient HTTP {resp.status_code}: {resp.text[:200]}")
        raise ProviderPermanentError(f"submit rejected HTTP {resp.status_code}: {resp.text[:200]}")

    def _get_job(self, job_id: str) -> dict[str, Any]:
        try:
            resp = httpx.get(
                f"{self.base_url}/v1/parse/jobs/{job_id}",
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=60.0,
            )
        except httpx.HTTPError as exc:
            raise ProviderTransientError(f"poll transport error: {exc}") from exc
        if resp.status_code == 429:
            raise ProviderRateLimitError("poll rate limited")
        if resp.status_code >= 500:
            raise ProviderTransientError(f"poll transient HTTP {resp.status_code}")
        if resp.status_code != 200:
            raise ProviderPermanentError(f"poll rejected HTTP {resp.status_code}: {resp.text[:200]}")
        return resp.json()

    def _wait_for_result(self, job_id: str, timeout_s: float, poll_interval_s: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                view = self._get_job(job_id)
            except (ProviderRateLimitError, ProviderTransientError) as exc:
                if time.monotonic() > deadline:
                    raise ProviderTransientError(f"job {job_id} timed out while polling: {exc}") from exc
                time.sleep(poll_interval_s)
                continue
            status = view.get("status")
            if status == "succeeded":
                return view
            if status == "failed":
                error = view.get("error") or {}
                if error.get("retriable"):
                    raise ProviderTransientError(f"job {job_id} failed (retriable): {error}")
                raise ProviderPermanentError(f"job {job_id} failed: {error}")
            if status == "cancelled":
                raise ProviderPermanentError(f"job {job_id} was cancelled")
            if time.monotonic() > deadline:
                raise ProviderTransientError(f"job {job_id} timed out after {timeout_s}s")
            time.sleep(poll_interval_s)

    # ------------------------------------------------------------------ #
    # Provider interface
    # ------------------------------------------------------------------ #

    def run_inference(self, pipeline: Any, request: InferenceRequest) -> RawInferenceResult:
        started_at = datetime.now()
        t0 = time.monotonic()
        cfg = {**(pipeline.config or {}), **(request.config_override or {})}
        dpi = int(cfg.get("dpi", 300))
        timeout_s = float(cfg.get("timeout", 7200))
        poll_interval_s = float(cfg.get("poll_interval", _POLL_INTERVAL_S))
        options = {
            "drop_header_footer": bool(cfg.get("drop_header_footer", False)),
            "enable_chart_understanding": bool(cfg.get("enable_chart_understanding", True)),
            "export_layout_json": bool(cfg.get("export_layout_json", True)),
        }
        # Idempotent per (document, config) pair: safe retries without
        # duplicate spend, and config overrides never hit a stale cached job.
        options["idempotency_key"] = (
            f"parsebench-2/{request.example_id}:dpi={dpi}"
            f":hf={int(options['drop_header_footer'])}"
            f":ch={int(options['enable_chart_understanding'])}"
            f":lo={int(options['export_layout_json'])}"
        )

        source_path = Path(request.source_file_path)
        work_dir: Path | None = None
        try:
            paths, work_dir, page_sizes = self._render_pdf_to_pages(source_path, dpi)
            job_id = self._submit_job(paths, options)
            view = self._wait_for_result(job_id, timeout_s, poll_interval_s)
        finally:
            if work_dir is not None:
                shutil.rmtree(work_dir, ignore_errors=True)

        result = view.get("result") or {}
        completed_at = datetime.now()
        latency_ms = int(round((time.monotonic() - t0) * 1000))

        num_pages = int(view.get("pages_total") or len(page_sizes))
        started_ms = _iso_to_epoch_ms(view.get("started_at"))
        finished_ms = _iso_to_epoch_ms(view.get("finished_at"))
        processing_duration_ms = (
            int(finished_ms - started_ms)
            if started_ms is not None and finished_ms is not None and finished_ms >= started_ms
            else None
        )
        cost_per_page = cfg.get("cost_per_page_usd")
        cost_usd = round(float(cost_per_page) * num_pages, 5) if cost_per_page is not None else None
        raw_output = {
            "markdown": result.get("markdown") or "",
            "veknowseed_pages": result.get("layout_pages"),
            "page_sizes": page_sizes,
            "num_pages": num_pages,
            "job_id": view.get("job_id"),
            "processing_duration_ms": processing_duration_ms,
            "cost_usd": cost_usd,
            "cost_per_page_usd": cost_per_page,
        }
        return RawInferenceResult(
            request=request,
            pipeline=pipeline,
            pipeline_name=pipeline.pipeline_name,
            product_type=ProductType.PARSE,
            raw_output=raw_output,
            started_at=started_at,
            completed_at=completed_at,
            latency_in_ms=latency_ms,
        )

    def normalize(self, raw_result: RawInferenceResult) -> InferenceResult:
        """Map 0..1000-normalized layout boxes back to PDF point coordinates."""
        raw = raw_result.raw_output or {}
        md = str(raw.get("markdown") or "")
        raw_pages = raw.get("veknowseed_pages") or []
        page_sizes = raw.get("page_sizes") or {}

        layout_pages: list[ParseLayoutPageIR] = []
        for page in raw_pages:
            page_no = int(page["page_number"])
            sz = page_sizes.get(str(page_no)) or page.get("image_size") or [1000.0, 1000.0]
            w, h = float(sz[0]), float(sz[1])

            items: list[LayoutItemIR] = []
            for block in page.get("blocks") or []:
                x0, y0, x1, y1 = block["bbox"]
                seg = LayoutSegmentIR(
                    x=x0 * w / 1000.0,
                    y=y0 * h / 1000.0,
                    w=(x1 - x0) * w / 1000.0,
                    h=(y1 - y0) * h / 1000.0,
                    confidence=1.0,
                    label=block["label"],
                )
                txt = block.get("text", "")
                kind = {"Picture": "image", "Table": "table"}.get(block["label"], "text")
                items.append(LayoutItemIR(type=kind, md=txt, value=txt, bbox=seg, layout_segments=[seg]))

            layout_pages.append(
                ParseLayoutPageIR(
                    page_number=page_no,
                    width=w,
                    height=h,
                    items=items,
                    md="\n\n".join(it.md for it in items if it.md),
                )
            )

        output = ParseOutput(
            task_type="parse",
            example_id=raw_result.request.example_id,
            pipeline_name=raw_result.pipeline_name,
            markdown=md,
            pages=[PageIR(page_index=0, markdown=md)],
            layout_pages=layout_pages,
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

    def recompute_cost(self, raw_output: dict[str, Any]) -> None:
        per_page = raw_output.get("cost_per_page_usd")
        if per_page is not None and raw_output.get("num_pages"):
            raw_output["cost_usd"] = round(float(per_page) * int(raw_output["num_pages"]), 5)


def _iso_to_epoch_ms(value: Any) -> float | None:
    """Parse an ISO-8601 UTC timestamp (as returned by the service) to epoch ms."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp() * 1000
    except (ValueError, TypeError):
        return None
