"""Unit tests for the Uzhi-OCR-Luma 3.2.3 (0.85B, Apache-2.0) parse provider."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from parse_bench.inference.pipelines import get_pipeline
from parse_bench.inference.providers.base import ProviderConfigError
from parse_bench.inference.providers.parse import uzhi_ocr_luma as mod
from parse_bench.inference.providers.registry import create_provider
from parse_bench.schemas.parse_output import ParseOutput
from parse_bench.schemas.pipeline import PipelineSpec
from parse_bench.schemas.pipeline_io import InferenceRequest
from parse_bench.schemas.product import ProductType


@dataclass
class _FakePageResult:
    regions: list[dict[str, Any]]
    markdown: str
    page_width_px: int
    page_height_px: int
    latency_ms: float = 42.0
    auto_derotate_cw: int = 0


def test_uzhi_ocr_luma_pipeline_and_provider_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UZHI_LUMA_ENDPOINT_URL", "http://localhost:8000/v1")
    spec = get_pipeline("uzhi_ocr_luma_3_2_3")
    assert spec.provider_name == "uzhi_ocr_luma"
    assert spec.product_type == ProductType.PARSE
    assert spec.config["model"] == "uzhi-ocr-luma-3.2.3"
    assert spec.config["grounding_mode"] == "open_weight_layout_only"
    assert spec.config["enable_dualmode_pdf_grounding"] is False
    assert spec.config["enable_selective_vecview_charts"] is False
    assert spec.config["dpi"] == 260.0
    assert spec.config["full_page_max_side"] == 2600
    assert spec.config["chart_crop_dpi"] == 450.0

    spec_dp = get_pipeline("uzhi_ocr_luma_3_2_3_parser")
    assert spec_dp.provider_name == "uzhi_ocr_luma"
    assert spec_dp.product_type == ProductType.PARSE
    assert spec_dp.config["grounding_mode"] == "document_parser_full"
    assert spec_dp.config["enable_selective_vecview_charts"] is True

    provider = create_provider(spec)
    assert isinstance(provider, mod.UzhiOcrLumaProvider)
    provider_dp = create_provider(spec_dp)
    assert isinstance(provider_dp, mod.UzhiOcrLumaProvider)


def test_uzhi_ocr_luma_pure_vision_disables_all_pdf_ir_flags() -> None:
    provider = mod.UzhiOcrLumaProvider(
        "uzhi_ocr_luma",
        {
            "endpoint_url": "http://localhost:8000/v1",
            "grounding_mode": "pure_vision",
            "enable_dualmode_pdf_grounding": True,
            "enable_pdf_ir_inspection": True,
            "enable_selective_vecview_charts": True,
        },
    )
    assert provider._enable_dualmode_pdf_grounding is False
    assert provider._enable_pdf_ir_inspection is False
    assert provider._enable_selective_vecview_charts is False


def test_uzhi_ocr_luma_requires_endpoint_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("UZHI_LUMA_ENDPOINT_URL", raising=False)
    with pytest.raises(ProviderConfigError, match="UZHI_LUMA_ENDPOINT_URL"):
        mod.UzhiOcrLumaProvider("uzhi_ocr_luma", {})


def test_uzhi_ocr_luma_infer_and_normalize_single_image(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    img_path = tmp_path / "sample.png"
    img_path.write_bytes(b"fake-png")

    captured: dict[str, Any] = {}

    class _FakeParser:
        def __init__(self, **kwargs: Any) -> None:
            captured["init"] = kwargs

        def parse_pdf_page(self, source_path: Path, page_index: int = 0) -> _FakePageResult:
            captured["source_path"] = source_path
            captured["page_index"] = page_index
            table_html = "<table><tr><th>Metric</th><th>Value</th></tr><tr><td>Revenue</td><td>185.4</td></tr></table>"
            return _FakePageResult(
                regions=[
                    {"bbox": [40.0, 50.0, 640.0, 100.0], "category": "doc_title", "content": "# Q4 Financial Summary"},
                    {
                        "bbox": [40.0, 140.0, 920.0, 420.0],
                        "category": "table",
                        "content": table_html,
                    },
                ],
                markdown=f"# Q4 Financial Summary\n\n{table_html}",
                page_width_px=1700,
                page_height_px=2200,
            )

    def _fake_grounding(
        regions: list[dict[str, Any]],
        source_path: Path,
        *,
        page_index: int = 0,
        mode: str = "open_weight_layout_only",
        auto_derotate_cw: int = 0,
    ) -> tuple[list[dict[str, Any]], str, dict[str, int]]:
        captured["grounding_mode"] = mode
        captured["auto_derotate_cw"] = auto_derotate_cw
        md = "\n\n".join(str(r["content"]) for r in regions)
        return regions, md, {"applied": 1}

    monkeypatch.setattr(mod, "_load_clean_apache2_runtime", lambda: (_FakeParser, _fake_grounding))

    spec = PipelineSpec(
        pipeline_name="uzhi_ocr_luma_3_2_3",
        provider_name="uzhi_ocr_luma",
        product_type=ProductType.PARSE,
        config={"endpoint_url": "http://localhost:8000/v1", "model": "uzhi-ocr-luma-3.2.3"},
    )
    provider = mod.UzhiOcrLumaProvider("uzhi_ocr_luma", spec.config)
    req = InferenceRequest(
        example_id="layout/sample",
        source_file_path=str(img_path),
        product_type=ProductType.PARSE,
    )

    raw = provider.run_inference(spec, req)
    res = provider.normalize(raw)

    assert captured["init"]["endpoint_url"] == "http://localhost:8000/v1"
    assert captured["init"]["model_name"] == "uzhi-ocr-luma-3.2.3"
    assert captured["init"]["full_page_dpi"] == 260.0
    assert captured["init"]["full_page_max_side"] == 2600
    assert captured["init"]["chart_crop_dpi"] == 450.0
    assert captured["init"]["enable_dualmode_pdf_grounding"] is False
    assert captured["init"]["enable_pdf_ir_inspection"] is True
    assert captured["init"]["enable_selective_vecview_charts"] is False
    assert captured["grounding_mode"] == "open_weight_layout_only"
    assert captured["auto_derotate_cw"] == 0
    assert isinstance(res.output, ParseOutput)
    assert res.output.example_id == "layout/sample"
    assert res.output.pipeline_name == "uzhi_ocr_luma_3_2_3"
    assert len(res.output.pages) == 1
    assert "# Q4 Financial Summary" in res.output.markdown
    assert len(res.output.layout_pages) == 1
    lp = res.output.layout_pages[0]
    assert lp.width == 1700.0 and lp.height == 2200.0
    assert len(lp.items) == 2
    assert lp.items[0].bbox is not None and lp.items[0].bbox.label == "Title"
    assert lp.items[1].type == "table" and lp.items[1].bbox is not None and lp.items[1].bbox.label == "Table"
    assert res.raw_output == {"num_pages": 1}
