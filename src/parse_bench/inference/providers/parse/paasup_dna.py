"""PAASUP DNA ParseBench provider: converts a document with the PAASUP DNA API and returns a `ParseOutput`.

Flow (public API only, everything a signed-up user can do with their own token):
  1. `POST /document-files/upload-url` -> `PUT` (upload URL) -> `POST .../finalize`: upload the file as a **draft**
     in the account's personal repository
  2. `POST /document-repositories/{id}/draft-conversions`: request a conversion (202; the job runs in a server queue)
  3. `GET /document-repositories/{id}/conversion-result?source=draft`: wait while 202, result on 200
  4. `POST /document-changes/draft/discard`: discard the draft (its conversion result is deleted with it)

Notes:
- No retry loop: the runner retries transient errors. Errors are only classified.
- Each upload goes to a random path (`_bench/<run id>/<random>.<ext>`), so test document names are not kept on
  the server.
- `raw_output` keeps only what scoring needs (`markdown`, `items`, `pages`, `charts`, `pictures`), not repository
  paths, ids or file hashes, since the results repo publishes provider responses.
- Environment: `PAASUP_DNA_API_TOKEN` (personal API token, required), `PAASUP_DNA_API_URL` (default
  https://paasup.ai/api), `PAASUP_DNA_REPOSITORY_ID` (optional; default: the account's personal repository),
  `PAASUP_DNA_RUN_ID` (optional; default: random per run).
"""

from __future__ import annotations

import hashlib
import mimetypes
import os
import secrets
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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
from parse_bench.schemas.pipeline import PipelineSpec
from parse_bench.schemas.pipeline_io import InferenceRequest, InferenceResult, RawInferenceResult

PROVIDER = "paasup_dna"
_DEFAULT_API_URL = "https://paasup.ai/api"
_POLL_SECONDS = 3.0
_HTTP_TIMEOUT = 120
_SUPPORTED_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".jfif", ".tif", ".tiff", ".bmp", ".gif", ".webp"}

# Layout item types: same rule as `_docling_common._docling_item_type`
_TABLE_LABELS = frozenset({"table", "document_index"})
_IMAGE_LABELS = frozenset({"chart", "picture"})
# Labels left out of layout items: same as the shared docling exclusion list
_EXCLUDED_LABELS = frozenset(
    {"empty_value", "field_heading", "field_hint", "field_item", "field_key", "field_region", "field_value", "marker"}
)


# -- Pure conversion functions (no network; module level so they are easy to test) --------------------------------


def chart_text(chart: dict[str, Any]) -> str:
    """Chart text with the table right after the title line (`[차트]` is the API's chart label).

    The API's `charts[].text` has one blank line between the title and the table (`[차트] <title>\\n\\n| ... |`);
    it is removed."""
    lines = str(chart.get("text") or "").split("\n")
    start = next((i for i, ln in enumerate(lines) if ln.lstrip().startswith("|")), len(lines))
    head = [ln for ln in lines[:start] if ln.strip()]
    return "\n".join([*head, *lines[start:]]).strip("\n")


def _split_chart(text: str) -> tuple[tuple[str, ...], str, str, list[str]] | None:
    """Chart text -> (title lines, table header row, separator row, body rows); None when there is no table."""
    lines = text.split("\n")
    start = next((i for i, ln in enumerate(lines) if ln.lstrip().startswith("|")), None)
    if start is None or start + 1 >= len(lines):
        return None
    table = [ln for ln in lines[start:] if ln.lstrip().startswith("|")]
    if len(table) < 2:
        return None
    return tuple(lines[:start]), table[0], table[1], table[2:]


def merged_chart_texts(charts: list[dict[str, Any]]) -> list[str]:
    """The API's `charts[]` are search chunks, so one chart arrives as several entries that repeat its title and
    header row, sometimes with overlapping rows. **Consecutive** entries with the same title and header row are merged
    into one table and repeated rows are kept once (scoring expects one table per chart). Entries with a different
    header row are different charts and are not merged. Entries without a table are kept as they are."""
    out: list[str] = []
    cur: dict[str, Any] | None = None

    def flush() -> None:
        nonlocal cur
        if cur is not None:
            out.append("\n".join([*cur["head"], cur["header"], cur["sep"], *cur["rows"]]))
            cur = None

    for chart in charts:
        if chart.get("kind") != "chart":
            continue
        text = chart_text(chart)
        if not text:
            continue
        parts = _split_chart(text)
        if parts is None:
            flush()
            out.append(text)
            continue
        head, header, sep, rows = parts
        if cur is not None and cur["head"] == head and cur["header"] == header:
            for r in rows:
                if r not in cur["seen"]:
                    cur["seen"].add(r)
                    cur["rows"].append(r)
            continue
        flush()
        cur = {"head": head, "header": header, "sep": sep, "rows": list(dict.fromkeys(rows))}
        cur["seen"] = set(cur["rows"])
    flush()
    return out


def build_markdown(result: dict[str, Any]) -> str:
    """The API markdown as is, with charts (`kind == "chart"`) appended at the end (figure descriptions, `figure`, are
    not added). Chunks of the same chart are merged into one table (`merged_chart_texts`)."""
    parts = [str(result.get("markdown") or "").rstrip("\n"), *merged_chart_texts(result.get("charts") or [])]
    return "\n".join(p for p in parts if p != "") if any(parts) else ""


def _segment(
    bbox: dict[str, Any], page_w: float, page_h: float, label: str, text_len: int | None
) -> LayoutSegmentIR | None:
    """API bbox (page units, bottom-left origin by default) -> `x, y, w, h` in [0, 1] with a top-left origin."""
    if page_w <= 0 or page_h <= 0:
        return None
    left, right = float(bbox["l"]), float(bbox["r"])
    top, bottom = float(bbox["t"]), float(bbox["b"])
    if str(bbox.get("coord_origin", "BOTTOMLEFT")).upper().endswith("TOPLEFT"):
        y1, y2 = top, bottom
    else:
        y1, y2 = page_h - top, page_h - bottom
    width, height = right - left, y2 - y1
    if width <= 0 or height <= 0:
        return None
    start = end = None
    if (
        text_len and text_len > 0
    ):  # text items carry a character span (same rule as `_normalize_docling_charspan`: end inclusive)
        start, end = 0, text_len - 1
    return LayoutSegmentIR(
        x=left / page_w,
        y=y1 / page_h,
        w=width / page_w,
        h=height / page_h,
        confidence=1.0,
        label=label,
        start_index=start,
        end_index=end,
    )


def _union(segments: list[LayoutSegmentIR]) -> LayoutSegmentIR | None:
    if not segments:
        return None
    x1, y1 = min(s.x for s in segments), min(s.y for s in segments)
    x2, y2 = max(s.x + s.w for s in segments), max(s.y + s.h for s in segments)
    return LayoutSegmentIR(x=x1, y=y1, w=x2 - x1, h=y2 - y1, confidence=1.0, label=segments[0].label)


def build_layout_pages(result: dict[str, Any]) -> list[ParseLayoutPageIR]:
    """API items, picture regions and page sizes -> `layout_pages`.

    Only `items` and `pictures` become layout items: chart `bbox_list` boxes are the same boxes as `pictures`, so adding
    them would duplicate. Table rows with the same `table_id` become one table item whose box is the union of the row
    boxes and whose value is the joined row text. A table item has exactly one `layout_segments` entry (the union box):
    per-row segments would make the scorer read the table as several horizontal strips."""
    pages_meta = sorted(result.get("pages") or [], key=lambda p: int(p["page_no"]))
    markdown_by_page = {1: ""}  # test documents are single pages; the caller fills in the full markdown
    layout_pages: list[ParseLayoutPageIR] = []
    for meta in pages_meta:
        page_no = int(meta["page_no"])
        page_w, page_h = float(meta["width"]), float(meta["height"])
        items: list[LayoutItemIR] = []
        # Group table rows: same page and same table_id, in document order, become one item
        table_rows: dict[int, list[dict[str, Any]]] = {}
        order: list[tuple[str, Any]] = []
        for it in result.get("items") or []:
            if int(it.get("page_no", 1)) != page_no or not it.get("bbox"):
                continue
            label = str(it.get("label") or "text").lower()
            if label in _EXCLUDED_LABELS:
                continue
            tid = it.get("table_id")
            if tid is not None:
                if tid not in table_rows:
                    table_rows[tid] = []
                    order.append(("table", tid))
                table_rows[tid].append(it)
            else:
                order.append(("item", it))
        for kind, ref in order:
            if kind == "table":
                rows = table_rows[ref]
                segs = [s for r in rows if (s := _segment(r["bbox"], page_w, page_h, "table", None)) is not None]
                merged = _union(segs)
                if merged is not None:
                    value = "\n".join(str(r.get("text") or "") for r in rows)
                    # One merged segment only: the scorer counts each `layout_segments` entry as a separate prediction
                    # carrying the whole table text, so per-row segments would not overlap the reference table.
                    items.append(LayoutItemIR(type="table", value=value, bbox=merged, layout_segments=[merged]))
                continue
            label = str(ref.get("label") or "text").lower()
            text = str(ref.get("text") or "")
            item_type = "table" if label in _TABLE_LABELS else "image" if label in _IMAGE_LABELS else "text"
            seg = _segment(ref["bbox"], page_w, page_h, label, len(text) if item_type == "text" else None)
            if seg is not None:
                items.append(
                    LayoutItemIR(
                        type=item_type, value=text if item_type == "text" else "", bbox=seg, layout_segments=[seg]
                    )
                )
        for pic in result.get("pictures") or []:
            if int(pic.get("page_no", 1)) != page_no or not pic.get("bbox"):
                continue
            seg = _segment(pic["bbox"], page_w, page_h, "picture", None)
            if seg is not None:
                items.append(LayoutItemIR(type="image", value="", bbox=seg, layout_segments=[seg]))
        layout_pages.append(
            ParseLayoutPageIR(
                page_number=page_no, width=page_w, height=page_h, md=markdown_by_page.get(page_no, ""), items=items
            )
        )
    return layout_pages


def normalize_result(result: dict[str, Any], *, example_id: str, pipeline_name: str) -> ParseOutput:
    """API conversion result -> `ParseOutput`. Test documents are single pages, so a multi-page result is an error."""
    pages_meta = result.get("pages") or []
    if len(pages_meta) > 1:
        raise ProviderPermanentError(
            f"multi-page result ({len(pages_meta)} pages); this provider expects single-page documents"
        )
    markdown = build_markdown(result)
    layout_pages = build_layout_pages(result)
    for lp in layout_pages:
        lp.md = markdown
    pages = [PageIR(page_index=0, markdown=markdown)]
    return ParseOutput(
        task_type="parse",
        example_id=example_id,
        pipeline_name=pipeline_name,
        pages=pages,
        layout_pages=layout_pages,
        markdown=markdown,
    )


def public_raw_output(result: dict[str, Any]) -> dict[str, Any]:
    """The published `raw_output`: only what scoring needs (no repository paths, ids, file hashes or timestamps)."""
    return {
        "format": result.get("format"),
        "markdown": result.get("markdown")
        or "",  # converted text; normalize() builds the ParseOutput from this raw_output alone
        "items": [
            {k: it.get(k) for k in ("text", "page_no", "bbox", "label", "table_id") if k in it}
            for it in result.get("items") or []
        ],
        "charts": [
            {k: c.get(k) for k in ("kind", "text", "page_no", "bbox_list") if k in c}
            for c in result.get("charts") or []
        ],
        "pictures": [{k: p.get(k) for k in ("page_no", "bbox") if k in p} for p in result.get("pictures") or []],
        "pages": [{k: p.get(k) for k in ("page_no", "width", "height") if k in p} for p in result.get("pages") or []],
        "page_count": result.get("page_count"),
        "item_count": result.get("item_count"),
    }


# -- Provider ----------------------------------------------------------------------------------------------------


@register_provider(PROVIDER)
class PaasupDnaProvider(Provider):
    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None):
        super().__init__(provider_name, base_config)
        import requests  # lazy import, so installs that do not use this provider need nothing extra

        self._requests = requests
        self._api = (
            os.environ.get("PAASUP_DNA_API_URL") or self.base_config.get("api_url") or _DEFAULT_API_URL
        ).rstrip("/")
        self._token = (os.environ.get("PAASUP_DNA_API_TOKEN") or "").strip()
        if not self._token:
            raise ProviderConfigError("PAASUP_DNA_API_TOKEN (personal API token) is required")
        self._run_id = (os.environ.get("PAASUP_DNA_RUN_ID") or "").strip() or secrets.token_hex(4)
        self._repo_id = (os.environ.get("PAASUP_DNA_REPOSITORY_ID") or "").strip() or None
        self._timeout = int(self.base_config.get("conversion_timeout_seconds", 1500))

    # -- HTTP ------------------------------------------------------------------------------

    def _call(self, method: str, path: str, **kwargs: Any) -> Any:
        headers = {"Authorization": f"Bearer {self._token}", **kwargs.pop("headers", {})}
        try:
            resp = self._requests.request(method, self._api + path, headers=headers, timeout=_HTTP_TIMEOUT, **kwargs)
        except (self._requests.ConnectionError, self._requests.Timeout) as e:
            raise ProviderTransientError(f"PAASUP DNA connection failed: {type(e).__name__}") from e
        return resp

    def _json(self, resp: Any, what: str) -> Any:
        if resp.status_code == 429:
            raise ProviderRateLimitError(f"{what}: HTTP 429 too many requests")
        if resp.status_code >= 500:
            raise ProviderTransientError(f"{what}: HTTP {resp.status_code}")
        if resp.status_code in (401, 403):
            raise ProviderConfigError(f"{what}: HTTP {resp.status_code}, check the token and its permissions")
        if resp.status_code >= 400:
            raise ProviderPermanentError(f"{what}: HTTP {resp.status_code} {resp.text[:200]}")
        return resp.json() if resp.content else {}

    def _repository(self) -> int:
        if self._repo_id:
            return int(self._repo_id)
        repos = self._json(self._call("GET", "/document-repositories/accessible"), "list repositories")
        personal = [r for r in repos if str(r.get("repo", "")).startswith("personal-")]
        if not personal:
            raise ProviderConfigError("no personal repository found; set PAASUP_DNA_REPOSITORY_ID")
        self._repo_id = str(personal[0]["id"])
        return int(self._repo_id)

    # -- Inference -------------------------------------------------------------------------

    def run_inference(self, pipeline: PipelineSpec, request: InferenceRequest) -> RawInferenceResult:
        path = Path(request.source_file_path)
        suffix = path.suffix.lower()
        if suffix not in _SUPPORTED_SUFFIXES:
            raise ProviderPermanentError(f"unsupported file type: {suffix}")
        started = datetime.now(UTC)
        t0 = time.monotonic()
        repo = self._repository()
        data = path.read_bytes()
        remote = f"_bench/{self._run_id}/{secrets.token_hex(8)}{suffix}"
        up = self._json(
            self._call(
                "POST",
                "/document-files/upload-url",
                json={
                    "repository_id": repo,
                    "file_path": remote,
                    "filename": Path(remote).name,
                    "size": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                },
            ),
            "upload URL",
        )
        try:
            put = self._requests.put(
                up["upload_url"],
                data=data,
                headers={"Content-Type": mimetypes.guess_type(path.name)[0] or "application/octet-stream"},
                timeout=_HTTP_TIMEOUT * 2,
            )
            if put.status_code >= 500:
                raise ProviderTransientError(f"upload HTTP {put.status_code}")
            if put.status_code >= 400:
                raise ProviderPermanentError(f"upload HTTP {put.status_code}")
            self._json(self._call("POST", f"/document-files/upload-url/{up['upload_id']}/finalize"), "finalize upload")
            self._json(
                self._call("POST", f"/document-repositories/{repo}/draft-conversions", json={"path": remote}),
                "request conversion",
            )
            result = self._wait_result(repo, remote)
        finally:
            self._discard(repo, remote)  # discard the draft whether or not the conversion succeeded
        completed = datetime.now(UTC)
        return RawInferenceResult(
            request=request,
            pipeline=pipeline,
            pipeline_name=pipeline.pipeline_name,
            product_type=request.product_type,
            raw_output=public_raw_output(result),
            started_at=started,
            completed_at=completed,
            latency_in_ms=max(0, int((time.monotonic() - t0) * 1000)),
        )

    def _wait_result(self, repo: int, remote: str) -> dict[str, Any]:
        deadline = time.monotonic() + self._timeout
        params = {"path": remote, "source": "draft"}
        while True:
            resp = self._call("GET", f"/document-repositories/{repo}/conversion-result", params=params)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 202:
                if time.monotonic() > deadline:
                    raise ProviderTransientError("timed out waiting for the conversion")
                time.sleep(_POLL_SECONDS)
                continue
            if resp.status_code == 409:
                raise ProviderPermanentError(f"conversion failed: {resp.text[:200]}")
            self._json(resp, "conversion result")  # other 4xx/5xx are raised by kind
            raise ProviderPermanentError(f"unexpected response HTTP {resp.status_code}")

    def _discard(self, repo: int, remote: str) -> None:
        try:
            self._call("POST", "/document-changes/draft/discard", json={"repository_id": repo, "file_path": remote})
        except Exception:  # noqa: BLE001 - a failed discard must not block the result
            pass

    # -- Normalization ---------------------------------------------------------------------

    def normalize(self, raw_result: RawInferenceResult) -> InferenceResult:
        output = normalize_result(
            raw_result.raw_output, example_id=raw_result.request.example_id, pipeline_name=raw_result.pipeline_name
        )
        return InferenceResult(
            request=raw_result.request,
            pipeline_name=raw_result.pipeline_name,
            product_type=raw_result.product_type,
            raw_output=raw_result.raw_output,
            output=output,
            started_at=raw_result.started_at,
            completed_at=raw_result.completed_at,
            latency_in_ms=raw_result.latency_in_ms,
        )


__all__ = [
    "PROVIDER",
    "PaasupDnaProvider",
    "build_layout_pages",
    "build_markdown",
    "chart_text",
    "normalize_result",
    "public_raw_output",
]
