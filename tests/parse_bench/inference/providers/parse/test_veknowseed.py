"""Tests for the VeKnow-Parser provider wiring, normalization and cost accounting."""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path
from typing import NoReturn

import httpx
import pymupdf
import pytest

from parse_bench.inference.pipelines import get_pipeline
from parse_bench.inference.providers.base import ProviderConfigError, ProviderTransientError
from parse_bench.inference.providers.parse import _PROVIDER_MODULES
from parse_bench.inference.providers.parse.veknowseed import VeKnowSeedProvider
from parse_bench.inference.providers.registry import create_provider
from parse_bench.schemas.pipeline import PipelineSpec
from parse_bench.schemas.pipeline_io import InferenceRequest, RawInferenceResult
from parse_bench.schemas.product import ProductType


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("VEKNOWSEED_BASE_URL", "VEKNOWSEED_API_KEY"):
        monkeypatch.delenv(var, raising=False)


def _spec() -> PipelineSpec:
    return get_pipeline("veknowseed_seed21pro_300dpi")


def _make_raw() -> RawInferenceResult:
    request = InferenceRequest(
        example_id="layout/annotated__demo_p1",
        source_file_path="/tmp/demo.pdf",
        product_type=ProductType.PARSE,
    )
    return RawInferenceResult(
        request=request,
        pipeline=_spec(),
        pipeline_name=_spec().pipeline_name,
        product_type=ProductType.PARSE,
        raw_output={
            "markdown": "# demo",
            "veknowseed_pages": [
                {
                    "page_number": 1,
                    "image_size": [2480, 3508],
                    "blocks": [
                        {
                            "raw_type": "text",
                            "label": "Text",
                            "bbox": [100.0, 200.0, 500.0, 400.0],
                            "angle": 0,
                            "text": "hello",
                        },
                        {
                            "raw_type": "image",
                            "label": "Picture",
                            "bbox": [500.0, 500.0, 900.0, 800.0],
                            "angle": 0,
                            "text": "",
                        },
                    ],
                }
            ],
            "page_sizes": {"1": [595.0, 842.0]},
            "num_pages": 1,
            "cost_per_page_usd": 0.052,
        },
        started_at=datetime.now(),
        completed_at=datetime.now(),
        latency_in_ms=1000,
    )


def test_provider_module_is_registered_for_lazy_loading() -> None:
    """Regression: the module must be in _PROVIDER_MODULES so load_providers() imports it."""
    assert "veknowseed" in _PROVIDER_MODULES


def test_pipeline_spec_is_registered() -> None:
    spec = _spec()
    assert spec.provider_name == "veknowseed"
    assert spec.product_type == ProductType.PARSE
    assert spec.config["dpi"] == 300
    assert spec.config["drop_header_footer"] is False
    assert spec.config["enable_chart_understanding"] is True
    assert spec.config["export_layout_json"] is True
    assert spec.per_file_timeout == 7200.0


def test_missing_api_key_raises_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """BASE_URL now has a service default; a missing API key raises ProviderConfigError."""
    with pytest.raises(ProviderConfigError):
        VeKnowSeedProvider("veknowseed")


def test_default_base_url_is_service_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VEKNOWSEED_API_KEY", "token")
    provider = VeKnowSeedProvider("veknowseed")
    assert provider.base_url == "https://cdp-api.console.volcengine.com/cdp-staging/marketing_agent/veknowparser"


def test_create_provider_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VEKNOWSEED_BASE_URL", "http://localhost:3057")
    monkeypatch.setenv("VEKNOWSEED_API_KEY", "token")
    provider = create_provider(_spec())
    assert isinstance(provider, VeKnowSeedProvider)
    assert provider.base_url == "http://localhost:3057"


def test_normalize_maps_bbox_to_pdf_points(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VEKNOWSEED_BASE_URL", "http://localhost:3057")
    monkeypatch.setenv("VEKNOWSEED_API_KEY", "token")
    provider = VeKnowSeedProvider("veknowseed")
    result = provider.normalize(_make_raw())

    page = result.output.layout_pages[0]
    assert page.page_number == 1
    assert (page.width, page.height) == (595.0, 842.0)
    # 0..1000 box back to PDF points: 100/1000 * 595 = 59.5
    text_item = page.items[0]
    assert text_item.bbox.x == pytest.approx(59.5)
    assert text_item.bbox.w == pytest.approx((500.0 - 100.0) * 595.0 / 1000.0)
    assert text_item.md == "hello"
    # Picture maps to image kind and carries empty md
    pic = page.items[1]
    assert pic.type == "image"
    assert pic.md == ""


def test_submit_transport_error_maps_to_transient(monkeypatch: pytest.MonkeyPatch) -> None:
    """ReadTimeout / ConnectError must map to the retryable ProviderTransientError."""
    monkeypatch.setenv("VEKNOWSEED_API_KEY", "token")
    provider = VeKnowSeedProvider("veknowseed")
    src = Path(__file__).with_name("test_veknowseed.py")  # any existing file works as a path

    def _raise(request: httpx.Request, **kwargs: object) -> NoReturn:
        raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(httpx, "post", _raise)
    with pytest.raises(ProviderTransientError):
        provider._submit_job([src], {})


def test_get_transport_error_maps_to_transient(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VEKNOWSEED_API_KEY", "token")
    provider = VeKnowSeedProvider("veknowseed")

    def _raise(request: httpx.Request, **kwargs: object) -> NoReturn:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", _raise)
    with pytest.raises(ProviderTransientError):
        provider._get_job("job-1")


def test_submit_401_maps_to_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VEKNOWSEED_API_KEY", "token")
    provider = VeKnowSeedProvider("veknowseed")

    def _post(request: httpx.Request, **kwargs: object) -> httpx.Response:
        return httpx.Response(401, text="unauthorized")

    monkeypatch.setattr(httpx, "post", _post)
    with pytest.raises(ProviderConfigError):
        provider._submit_job([Path(__file__)], {})


def test_spec_per_file_timeout_is_7200() -> None:
    """The runner default (1800s) kills long jobs; the pipeline top-level must be 7200s."""
    assert _spec().per_file_timeout == 7200.0


def test_processing_duration_computed_from_iso(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("VEKNOWSEED_API_KEY", "token")
    provider = VeKnowSeedProvider("veknowseed")
    src = tmp_path / "doc.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=200, height=100)
    page.insert_text((20, 40), "t")
    src.write_bytes(doc.tobytes())

    def _post(request: httpx.Request, **kwargs: object) -> httpx.Response:
        return httpx.Response(202, json={"job_id": "job-d"})

    payload = {
        "status": "succeeded",
        "job_id": "job-d",
        "pages_total": 1,
        "result": {"markdown": "# ok", "layout_pages": []},
        "started_at": "2026-12-09T10:00:00Z",
        "finished_at": "2026-12-09T10:01:30Z",
    }
    monkeypatch.setattr(httpx, "post", _post)
    monkeypatch.setattr(httpx, "get", lambda request, **kwargs: httpx.Response(200, json=payload))
    raw = provider.run_inference(
        _spec(), InferenceRequest(example_id="d", source_file_path=str(src), product_type=ProductType.PARSE)
    ).raw_output
    assert raw["processing_duration_ms"] == 90000


def test_render_non_pdf_image_passthrough(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-PDF image input: copied as page 1 without PyMuPDF rescaling."""
    monkeypatch.setenv("VEKNOWSEED_API_KEY", "token")
    provider = VeKnowSeedProvider("veknowseed")
    src = tmp_path / "photo.png"
    doc = pymupdf.open()
    pix = doc.new_page(width=400, height=300).get_pixmap(dpi=72)
    pix.save(src)
    paths, work_dir, sizes = provider._render_pdf_to_pages(src, 300)
    assert len(paths) == 1 and sizes["1"] == [400.0, 300.0]
    shutil.rmtree(work_dir, ignore_errors=True)


def test_recompute_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VEKNOWSEED_BASE_URL", "http://localhost:3057")
    monkeypatch.setenv("VEKNOWSEED_API_KEY", "token")
    provider = VeKnowSeedProvider("veknowseed")
    raw = _make_raw().raw_output
    provider.recompute_cost(raw)
    assert raw["cost_usd"] == pytest.approx(0.052)
