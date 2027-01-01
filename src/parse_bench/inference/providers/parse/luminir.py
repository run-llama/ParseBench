"""Provider for Luminir Document Parser (https://document-parser.luminir.ai).

Uploads each document unchanged to the public REST API (``POST /api/v1/parse``), polls
``GET /api/v1/parse/{jobId}`` until the job finishes and normalizes the returned element JSON
(reading-order elements with category, page number, bbox and content) into Markdown and layout pages.

The API key is read from ``LUMINIR_API_KEY``. ``LUMINIR_BASE_URL`` overrides the server address.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from parse_bench.inference.providers.base import (
    Provider,
    ProviderConfigError,
    ProviderPermanentError,
    ProviderTransientError,
)
from parse_bench.inference.providers.parse._layout_utils import build_layout_pages
from parse_bench.inference.providers.registry import register_provider
from parse_bench.schemas.parse_output import ParseLayoutPageIR, ParseOutput
from parse_bench.schemas.pipeline import PipelineSpec
from parse_bench.schemas.pipeline_io import InferenceRequest, InferenceResult, RawInferenceResult
from parse_bench.schemas.product import ProductType

DEFAULT_BASE_URL = "https://document-parser.luminir.ai"
_SCALE = 1000  # element bboxes are fractions of the page (0-1); layout items use a 1000 x 1000 page

# ---------------------------------------------------------------------------
# Normalization: element JSON -> Markdown and layout pages
#
# - Tables: the API returns canonical HTML with only the first row as <th> and the number of header
#   rows in ``header_rows``; the header rows are marked with <th> here, a full-width title row becomes
#   <caption>, and inline LaTeX in cells is written as text with <sup>/<sub>.
# - Figures: a description is written as ``![description](image)``; a description that holds a data
#   table (a chart) is kept in a <figure> block.
# - Page headers, footers and page numbers go to the page fields of the layout pages.
# ---------------------------------------------------------------------------
_EL_TEXT_ROLE = {"figure_caption": "caption", "table_caption": "caption", "formula": "formula", "footnote": "footnote"}
_FURN = ("Unified Header", "Special Header", "Unified Footer", "Special Footer")
_REF_RE = re.compile(r"\[\[(TABLE|IMAGE)_REF:([^\]]+)\]\]")


_TEX_SYM = {
    "pm": "±",
    "mp": "∓",
    "mu": "μ",
    "times": "×",
    "Omega": "Ω",
    "omega": "ω",
    "dagger": "†",
    "ddagger": "‡",
    "ast": "*",
    "le": "≤",
    "leq": "≤",
    "ge": "≥",
    "geq": "≥",
    "ne": "≠",
    "neq": "≠",
    "approx": "≈",
    "sim": "~",
    "circ": "°",
    "degree": "°",
    "cdot": "·",
    "div": "÷",
    "infty": "∞",
    "downarrow": "↓",
    "uparrow": "↑",
    "rightarrow": "→",
    "leftarrow": "←",
    "to": "→",
    "wedge": "∧",
    "vee": "∨",
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "Delta": "Δ",
    "epsilon": "ε",
    "varepsilon": "ε",
    "theta": "θ",
    "lambda": "λ",
    "pi": "π",
    "sigma": "σ",
    "Sigma": "Σ",
    "tau": "τ",
    "phi": "φ",
    "varphi": "φ",
    "rho": "ρ",
    "eta": "η",
    "%": "%",
    "$": "$",
    "&": "&",
    "#": "#",
    "_": "_",
    "{": "{",
    "}": "}",
    "prime": "′",
    "checkmark": "✓",
    "bullet": "•",
    "star": "*",
    "ldots": "...",
    "cdots": "...",
    "dots": "...",
    "quad": " ",
    "qquad": " ",
    ",": " ",
    ";": " ",
    "!": "",
    " ": " ",
}
_TEX_WRAP = (
    "mathbf",
    "textbf",
    "mathit",
    "textit",
    "mathsf",
    "boldsymbol",
    "overline",
    "bar",
    "underline",
    "hat",
    "widehat",
    "tilde",
    "mathbb",
    "mathcal",
    "rm",
    "it",
    "bf",
)
_TEX_TEXT = ("text", "textrm", "mbox", "mathrm", "operatorname")
_TEX_MATH_RE = re.compile(r"\$\s([^$]*?[\\^_][^$]*?)\s\$")


def _tex_group(s: str, i: int) -> tuple[str, int]:
    while i < len(s) and s[i] == " ":
        i += 1
    if i >= len(s):
        return "", i
    if s[i] == "{":
        depth = 0
        for j in range(i, len(s)):
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
                if depth == 0:
                    return s[i + 1 : j], j + 1
        return s[i + 1 :], len(s)
    if s[i] == "\\":
        m = re.match(r"\\([A-Za-z]+|.)", s[i:])
        return m.group(0), i + len(m.group(0))
    return s[i], i + 1


def _tex_to_html(s: str) -> str:
    """Simple inline LaTeX to text with <sup>/<sub>. Whitespace is dropped as in LaTeX (kept inside \\text{})."""
    out: list[str] = []
    i = 0
    while i < len(s):
        ch = s[i]
        if ch in "^_":
            g, i = _tex_group(s, i + 1)
            tag = "sup" if ch == "^" else "sub"
            out.append(f"<{tag}>{_tex_to_html(g)}</{tag}>")
        elif ch == "{":
            g, i = _tex_group(s, i)
            out.append(_tex_to_html(g))
        elif ch == "}":
            i += 1
        elif ch == "\\":
            m = re.match(r"\\([A-Za-z]+|.)", s[i:])
            if m is None:
                i += 1
                continue
            name = m.group(1)
            i += len(m.group(0))
            if name in _TEX_TEXT:
                g, i = _tex_group(s, i)
                out.append(g.replace("{", "").replace("}", ""))
            elif name in _TEX_WRAP:
                g, i = _tex_group(s, i)
                out.append(_tex_to_html(g))
            elif name in ("frac", "dfrac", "tfrac"):
                a, i = _tex_group(s, i)
                b, i = _tex_group(s, i)
                out.append(f"{_tex_to_html(a)}/{_tex_to_html(b)}")
            elif name in ("left", "right", "big", "Big", "bigl", "bigr", "displaystyle"):
                pass
            elif name in _TEX_SYM:
                out.append(_TEX_SYM[name])
            else:
                out.append(name)
        elif ch.isspace():
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _table_math(html: str) -> str:
    return _TEX_MATH_RE.sub(lambda m: _tex_to_html(m.group(1)), html) if "$" in html else html


def _top_rows(t: Any) -> list:
    return [tr for tr in t.find_all("tr") if tr.find_parent("table") is t]


def _row_cells(tr: Any) -> list:
    return [c for c in tr.find_all(["td", "th"]) if c.find_parent("tr") is tr]


def _span_of(c: Any, name: str) -> int:
    try:
        return max(1, int(str(c.get(name, "1")).strip() or 1))
    except ValueError:
        return 1


def _table_shape(html: str, header_rows: int) -> str:
    """Mark the header rows of one outer table with <th> and move a full-width title row into <caption>."""
    if "<table" not in html:
        return html
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    t = soup.find("table")
    if t is None:
        return html
    rows = _top_rows(t)
    h = header_rows
    if len(rows) >= 2:
        cells = _row_cells(rows[0])
        width = max((sum(_span_of(c, "colspan") for c in _row_cells(tr)) for tr in rows), default=0)
        if (
            len(cells) == 1
            and width >= 2
            and _span_of(cells[0], "colspan") >= width
            and _span_of(cells[0], "rowspan") == 1
            and cells[0].get_text(strip=True)
        ):
            cap = soup.new_tag("caption")
            cap.string = cells[0].get_text(" ", strip=True)
            rows[0].decompose()
            rows = rows[1:]
            t.insert(0, cap)
            h = max(0, h - 1)
    for i, tr in enumerate(rows):
        for c in _row_cells(tr):
            c.name = "th" if i < h else "td"
    return str(soup)


def _apply_table_opts(elements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a copy of the elements with table HTML adapted for scoring."""
    out: list[dict[str, Any]] = []
    for orig in elements:
        if orig.get("category") != "Table":
            out.append(orig)
            continue
        e = dict(orig)
        c = str(e.get("content") or "")
        if c:
            c = _table_shape(_table_math(c), int(e.get("header_rows") or 0))
        e["content"] = c
        out.append(e)
    return out


def _img_desc(content: str) -> str:
    c = (content or "").strip()
    if c.startswith("![") and c.endswith("]"):
        c = c[2:-1]
    return c.strip()


def _fig_md(desc: str) -> str:
    alt = re.sub(r"\s+", " ", desc.replace("[", "(").replace("]", ")")).strip()
    return f"![{alt}](image)" if alt else ""


def _has_table(desc: str) -> bool:
    """True when a figure description holds a table (a chart); it is then kept in a <figure> block."""
    return bool(re.search(r"^\s*\|.*\|\s*$", desc, re.M)) or "<table" in desc


def _figure(desc: str) -> str:
    if not _has_table(desc):
        return _fig_md(desc)
    return f"<figure>\n\n{desc}\n\n</figure>" if desc else ""


def _el_bbox(e: dict[str, Any]) -> list[float] | None:
    b = e.get("bbox") or {}
    box = [float(b.get(k) or 0) for k in ("x1", "y1", "x2", "y2")]
    return box if box[2] > box[0] and box[3] > box[1] else None


def _furn_lines(e: dict[str, Any], for_markdown: bool) -> list[str]:
    items = e.get("items") or [{"category": "Text", "content": e.get("content") or ""}]
    out: list[str] = []
    for it in items:
        cat, c = it.get("category"), str(it.get("content") or "")
        if cat == "Image":
            if for_markdown and _figure(_img_desc(c)):
                out.append(_figure(_img_desc(c)))
        elif c.strip():
            out.append(c.strip())
    return out


def _el_markdown(elements: list[dict[str, Any]]) -> str:
    tables = {e["table_id"]: e for e in elements if e.get("category") == "Table" and e.get("table_id")}
    images = {e["image_id"]: e for e in elements if e.get("category") == "Image" and e.get("image_id")}
    inlined: set[int] = set()

    def expand(html: str) -> str:
        def rep(m: re.Match) -> str:
            kind, ref = m.group(1), m.group(2)
            src = (tables if kind == "TABLE" else images).get(ref)
            if src is None:
                return ""
            inlined.add(id(src))
            if kind == "TABLE":
                return expand(src.get("content") or "")
            desc = _img_desc(src.get("content") or "")
            return _fig_md(desc) if not _has_table(desc) else desc

        return _REF_RE.sub(rep, html)

    table_html = {id(e): expand(e.get("content") or "") for e in elements if e.get("category") == "Table"}
    parts: list[str] = []
    for e in elements:
        if id(e) in inlined:
            continue
        cat, c = e.get("category"), str(e.get("content") or "")
        if cat in _FURN:
            parts.extend(_furn_lines(e, True))
        elif cat == "Header":
            parts.append("#" * int(e.get("level") or 2) + " " + c.strip())
        elif cat == "Table":
            parts.append(table_html[id(e)].strip() or str(e.get("markdown") or "").strip())
        elif cat == "Image":
            parts.append(_figure(_img_desc(c)))
        elif cat == "Code":
            parts.append(f"```\n{c.strip()}\n```")
        else:  # Text, List-item, Page Number
            parts.append(c.strip())
    return "\n\n".join(p for p in parts if p) + "\n"


def _el_label(e: dict[str, Any]) -> str:
    cat = e.get("category")
    if cat == "Header":
        return "title" if int(e.get("level") or 2) == 1 else "section_header"
    if cat == "List-item":
        return "list_item"
    if cat == "Table":
        return "table"
    if cat == "Image":
        return "picture"
    if cat == "Page Number":
        b = _el_bbox(e)
        return "page_header" if b and b[1] < 0.5 else "page_footer"
    if cat in _FURN:
        return "page_header" if str(cat).endswith("Header") else "page_footer"
    return _EL_TEXT_ROLE.get(str(e.get("role") or ""), "text")


def _el_page(e: dict[str, Any], first_page: int) -> int:
    return int(e.get("page_number") or 0) or first_page


def _el_layout_items(elements: list[dict[str, Any]], first_page: int) -> dict[int, list[dict[str, Any]]]:
    """Elements with a bbox to per-page layout items. Elements split from one block share a bbox and are merged."""
    pages: dict[int, list[dict[str, Any]]] = {}
    index: dict[tuple, dict[str, Any]] = {}
    expanded: list[dict[str, Any]] = []
    for e in elements:
        its = e.get("items") or []
        if e.get("category") in _FURN and any(_el_bbox(it) for it in its):
            for it in its:
                if _el_bbox(it):
                    expanded.append(
                        {
                            "category": e["category"],
                            "page_number": e.get("page_number"),
                            "bbox": it["bbox"],
                            "content": "" if it.get("category") == "Image" else str(it.get("content") or ""),
                        }
                    )
        else:
            expanded.append(e)
    for e in expanded:
        box = _el_bbox(e)
        if box is None:
            continue
        cat = e.get("category")
        if cat in _FURN and "items" not in e and "layout_order" not in e:
            text = str(e.get("content") or "").strip()
        elif cat in _FURN:
            text = "\n".join(_furn_lines(e, False))
        elif cat == "Image":
            text = str(e.get("text") or "").strip()
        else:
            text = str(e.get("content") or "").strip()
        page = _el_page(e, first_page)
        key = (page, tuple(round(v, 5) for v in box))
        if key in index:
            if text:
                index[key]["text"] = (index[key]["text"] + "\n" + text).strip()
            continue
        x1, y1, x2, y2 = (v * _SCALE for v in box)
        item = {"label": _el_label(e), "bbox": [x1, y1, x2, y2], "text": text}
        index[key] = item
        pages.setdefault(page, []).append(item)
    return pages


def _el_page_sections(elements: list[dict[str, Any]], pages: list[int]) -> dict[int, dict[str, Any]]:
    """Per page: header, footer and printed page number."""
    out: dict[int, dict[str, Any]] = {}
    for p in pages:
        sec: dict[str, Any] = {"header": [], "footer": [], "hbox": [], "fbox": [], "printed": ""}
        for e in elements:
            if e.get("category") not in _FURN or int(e.get("page_number") or 0) not in (0, p):
                continue
            side = "header" if str(e["category"]).endswith("Header") else "footer"
            sec[side].extend(_furn_lines(e, False))
            bb = _el_bbox(e)
            if bb and (int(e.get("page_number") or 0) == p or p == pages[0]):
                sec["hbox" if side == "header" else "fbox"].append(bb)
        for e in elements:
            if e.get("category") != "Page Number" or int(e.get("page_number") or 0) != p:
                continue
            num = str(e.get("content") or "").strip("| \t\n")
            if not num:
                continue
            sec["printed"] = sec["printed"] or num
            bb = _el_bbox(e)
            top = bb is not None and bb[1] < 0.5
            side, boxes = ("header", sec["hbox"]) if top else ("footer", sec["fbox"])
            first = False
            if bb is not None and boxes:
                ox1, oy1 = min(b[0] for b in boxes), min(b[1] for b in boxes)
                first = bb[1] < oy1 - 0.01 or (abs(bb[1] - oy1) <= 0.02 and bb[0] < ox1)
            tagged = f"<page_number>{num}</page_number>"
            if first:
                sec[side].insert(0, tagged)
            else:
                sec[side].append(tagged)
        out[p] = sec
    return out


def normalize_elements(doc: dict[str, Any]) -> tuple[str, list[ParseLayoutPageIR]]:
    elements = sorted(doc.get("elements") or [], key=lambda e: int(e.get("layout_order") or 0))
    elements = _apply_table_opts(elements)
    total = max(1, int(doc.get("total_pages") or 1))
    page_nums = list(range(1, total + 1))
    markdown = _el_markdown(elements)
    items = _el_layout_items(elements, page_nums[0])
    sections = _el_page_sections(elements, page_nums)
    layout_pages: list[ParseLayoutPageIR] = []
    for p in page_nums:
        its = items.get(p) or []
        lps = (
            build_layout_pages(
                items=its, image_width=_SCALE, image_height=_SCALE, markdown="", page_number=p, bbox_scale=None
            )
            if its
            else []
        )
        sec = sections.get(p) or {}
        if not lps and (sec.get("header") or sec.get("footer")):
            lps = [ParseLayoutPageIR(page_number=p, width=_SCALE, height=_SCALE)]
        for lp in lps:
            lp.page_header_markdown = "\n".join(sec.get("header") or [])
            lp.page_footer_markdown = "\n".join(sec.get("footer") or [])
            lp.printed_page_number = sec.get("printed") or ""
        layout_pages.extend(lps)
    return markdown, layout_pages


@register_provider("luminir")
class LuminirProvider(Provider):
    """Luminir Document Parser REST API."""

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None):
        super().__init__(provider_name, base_config)
        self._api_key = os.environ.get("LUMINIR_API_KEY") or ""
        if not self._api_key:
            raise ProviderConfigError("LUMINIR_API_KEY is not set")
        self._base_url = (
            os.environ.get("LUMINIR_BASE_URL") or self.base_config.get("base_url") or DEFAULT_BASE_URL
        ).rstrip("/")
        self._timeout = float(self.base_config.get("timeout", 1500))
        self._poll_interval = float(self.base_config.get("poll_interval", 3))

    def _call(
        self, method: str, path: str, upload: tuple[str, bytes] | None = None, timeout: float = 60
    ) -> dict[str, Any]:
        """One API call. ``upload`` is (file name, content) sent as the multipart field ``file``."""
        headers = {"Authorization": f"Bearer {self._api_key}", "Accept": "application/json"}
        body = None
        if upload is not None:
            boundary = uuid.uuid4().hex
            name = upload[0].replace("\\", "_").replace('"', "_")
            body = (
                (
                    f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
                    "Content-Type: application/octet-stream\r\n\r\n"
                ).encode()
                + upload[1]
                + f"\r\n--{boundary}--\r\n".encode()
            )
            headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
        req = urllib.request.Request(f"{self._base_url}/api/v1{path}", data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as res:
                text = res.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:200]
            if e.code in (408, 409, 429) or e.code >= 500:
                raise ProviderTransientError(f"HTTP {e.code}: {detail}") from e
            raise ProviderPermanentError(f"HTTP {e.code}: {detail}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise ProviderTransientError(f"request failed: {e}") from e
        try:
            return dict(json.loads(text).get("data") or {})
        except ValueError as e:
            raise ProviderTransientError(f"response is not JSON: {text[:200]}") from e

    def run_inference(self, pipeline: PipelineSpec, request: InferenceRequest) -> RawInferenceResult:
        if request.product_type != ProductType.PARSE:
            raise ProviderPermanentError(f"only PARSE is supported: {request.product_type}")
        started = datetime.now()
        path = Path(request.source_file_path)
        job = self._call("POST", "/parse", upload=(path.name, path.read_bytes()), timeout=300)
        job_id = job.get("jobId")
        if not job_id:
            raise ProviderTransientError("no jobId in the upload response")
        deadline = time.monotonic() + self._timeout
        while True:
            # formats=none: only the elements are needed, not the whole-document text.
            data = self._call("GET", f"/parse/{job_id}?formats=none")
            status = data.get("status")
            if status == "COMPLETED":
                break
            if status == "FAILED":
                raise ProviderPermanentError(f"conversion failed: {data.get('error')}")
            if time.monotonic() > deadline:
                raise ProviderTransientError(f"conversion did not finish in {self._timeout:.0f} s")
            time.sleep(self._poll_interval)
        doc = dict(data.get("result") or {})
        # Cropped figure images are not used for scoring; drop them to keep the stored output small.
        for e in doc.get("elements") or []:
            if e.get("base64"):
                e["base64"] = ""
            for it in e.get("items") or []:
                if it.get("base64"):
                    it["base64"] = ""
        completed = datetime.now()
        return RawInferenceResult(
            request=request,
            pipeline=pipeline,
            pipeline_name=pipeline.pipeline_name,
            product_type=request.product_type,
            raw_output={"job_id": job_id, "elements_doc": doc},
            started_at=started,
            completed_at=completed,
            latency_in_ms=int((completed - started).total_seconds() * 1000),
        )

    def normalize(self, raw_result: RawInferenceResult) -> InferenceResult:
        if raw_result.product_type != ProductType.PARSE:
            raise ProviderPermanentError(f"only PARSE is supported: {raw_result.product_type}")
        markdown, layout_pages = normalize_elements(raw_result.raw_output.get("elements_doc") or {})
        output = ParseOutput(
            task_type="parse",
            example_id=raw_result.request.example_id,
            pipeline_name=raw_result.pipeline_name,
            pages=[],
            layout_pages=layout_pages,
            markdown=markdown,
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
