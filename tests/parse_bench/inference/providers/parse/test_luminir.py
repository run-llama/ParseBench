"""Tests for the Luminir Document Parser provider: API flow and element normalization (no network)."""

from __future__ import annotations

from typing import Any

import pytest

from parse_bench.inference.providers.base import ProviderConfigError, ProviderPermanentError
from parse_bench.inference.providers.parse import luminir
from parse_bench.inference.providers.parse.luminir import LuminirProvider, normalize_elements
from parse_bench.schemas.pipeline import PipelineSpec
from parse_bench.schemas.pipeline_io import InferenceRequest
from parse_bench.schemas.product import ProductType


def _doc() -> dict[str, Any]:
    return {
        "total_pages": 1,
        "elements": [
            {
                "category": "Header",
                "page_number": 1,
                "layout_order": 0,
                "level": 1,
                "bbox": {"x1": 0.1, "y1": 0.05, "x2": 0.9, "y2": 0.1},
                "content": "Annual report",
            },
            {
                "category": "Table",
                "page_number": 1,
                "layout_order": 1,
                "table_id": "t1",
                "header_rows": 2,
                "bbox": {"x1": 0.1, "y1": 0.2, "x2": 0.9, "y2": 0.5},
                "content": (
                    '<table><tr><th colspan="2">Sales by region</th></tr>'
                    "<tr><td>Region</td><td>Total</td></tr><tr><td>East</td><td>$ 10^{3} $</td></tr></table>"
                ),
            },
            {
                "category": "Image",
                "page_number": 1,
                "layout_order": 2,
                "image_id": "i1",
                "bbox": {"x1": 0.1, "y1": 0.6, "x2": 0.5, "y2": 0.8},
                "content": "![A photo of a [red] car]",
                "base64": "AAAA",
            },
        ],
    }


def _provider(monkeypatch: pytest.MonkeyPatch) -> LuminirProvider:
    monkeypatch.setenv("LUMINIR_API_KEY", "test-key")
    monkeypatch.delenv("LUMINIR_BASE_URL", raising=False)
    return LuminirProvider("luminir", {"poll_interval": 0})


def _request(path: str) -> InferenceRequest:
    return InferenceRequest(example_id="text/sample", source_file_path=path, product_type=ProductType.PARSE)


def _pipeline() -> PipelineSpec:
    return PipelineSpec(
        pipeline_name="luminir_document_parser", provider_name="luminir", product_type=ProductType.PARSE, config={}
    )


def test_missing_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LUMINIR_API_KEY", raising=False)
    with pytest.raises(ProviderConfigError):
        LuminirProvider("luminir", {})


def test_normalize_table_and_figure() -> None:
    markdown, layout_pages = normalize_elements(_doc())
    assert "Annual report" in markdown
    # The full-width title row becomes the caption and the remaining header row is marked with <th>.
    assert "<caption>Sales by region</caption>" in markdown
    assert "<th>Region</th>" in markdown and "<td>East</td>" in markdown
    # Inline LaTeX in a cell is written with <sup>.
    assert "10<sup>3</sup>" in markdown
    # A figure description uses Markdown image syntax; brackets inside it are replaced.
    assert "![A photo of a (red) car](image)" in markdown
    assert len(layout_pages) == 1 and layout_pages[0].page_number == 1
    assert len(layout_pages[0].items) == 3


def test_run_inference_polls_until_completed(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    provider = _provider(monkeypatch)
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    calls: list[tuple[str, str]] = []
    states = iter([{"jobId": "j_1", "status": "PROCESSING"}, {"jobId": "j_1", "status": "COMPLETED", "result": _doc()}])

    def fake_call(method: str, path: str, upload: Any = None, timeout: float = 60) -> dict[str, Any]:
        calls.append((method, path))
        if method == "POST":
            assert upload == ("sample.pdf", b"%PDF-1.4")
            return {"jobId": "j_1", "status": "QUEUED"}
        return next(states)

    monkeypatch.setattr(provider, "_call", fake_call)
    monkeypatch.setattr(luminir.time, "sleep", lambda _s: None)
    raw = provider.run_inference(_pipeline(), _request(str(pdf)))
    assert calls == [("POST", "/parse"), ("GET", "/parse/j_1?formats=none"), ("GET", "/parse/j_1?formats=none")]
    # Cropped figure images are dropped from the stored output.
    assert raw.raw_output["elements_doc"]["elements"][2]["base64"] == ""
    result = provider.normalize(raw)
    assert result.output.example_id == "text/sample"
    assert "<caption>Sales by region</caption>" in result.output.markdown


def test_run_inference_failed_job(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    provider = _provider(monkeypatch)
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"%PDF-1.4")

    def fake_call(method: str, path: str, upload: Any = None, timeout: float = 60) -> dict[str, Any]:
        if method == "POST":
            return {"jobId": "j_2", "status": "QUEUED"}
        return {"jobId": "j_2", "status": "FAILED", "error": {"code": "PARSE_FAILED", "message": "bad file"}}

    monkeypatch.setattr(provider, "_call", fake_call)
    with pytest.raises(ProviderPermanentError):
        provider.run_inference(_pipeline(), _request(str(pdf)))
