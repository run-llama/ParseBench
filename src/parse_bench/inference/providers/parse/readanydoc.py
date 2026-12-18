"""Provider for ReadAnyDoc (https://github.com/arpitpatel25/ReadAnyDoc).

ReadAnyDoc is an open-source (Apache-2.0) Python library that runs on the user's machine and reads each page with a
vision model on the user's own key (Claude Haiku 5.5 by default). It returns the same response shape as Reducto's
parse API (chunks -> blocks with [0, 1] boxes and 1-based pages), so normalization and layout reuse the Reducto code.

Install: ``pip install "readanydoc[engine]>=0.4.13"``. Needs ``ANTHROPIC_API_KEY``.
"""

from __future__ import annotations

import os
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
from parse_bench.schemas.pipeline import PipelineSpec
from parse_bench.schemas.pipeline_io import InferenceRequest, InferenceResult, RawInferenceResult
from parse_bench.schemas.product import ProductType

_TRANSIENT = ("overloaded", "rate limit", "529", "503", "502", "timeout", "connection")


@register_provider("readanydoc")
class ReadAnyDocProvider(Provider):
    """ReadAnyDoc ``parse`` through the Python library (engine mode, default model unless configured)."""

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None):
        super().__init__(provider_name, base_config)
        try:
            import readanydoc  # noqa: F401
        except ImportError as e:
            raise ProviderConfigError('readanydoc is not installed: pip install "readanydoc[engine]>=0.4.13"') from e
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise ProviderConfigError("ReadAnyDoc's default model needs ANTHROPIC_API_KEY")

    def _options(self) -> dict[str, Any]:
        """Reducto-style parse options: table format, and optionally the chart agent (one model call per chart; a
        chart comes back as its data table), the same option Reducto's ``reducto_agentic_chart`` row uses."""
        opts: dict[str, Any] = {
            "formatting": {"table_output_format": self.base_config.get("table_output_format", "html")}
        }
        if self.base_config.get("advanced_chart_agent"):
            opts["enhance"] = {"agentic": [{"scope": "figure", "advanced_chart_agent": True}]}
        return opts

    def run_inference(self, pipeline: PipelineSpec, request: InferenceRequest) -> RawInferenceResult:
        if request.product_type != ProductType.PARSE:
            raise ProviderPermanentError(f"ReadAnyDoc provider only supports PARSE, got {request.product_type}")
        path = Path(request.source_file_path)
        if not path.exists():
            raise ProviderPermanentError(f"File not found: {path}")

        import readanydoc

        mode = self.base_config.get("mode", "engine")
        started_at = datetime.now()
        try:
            result = readanydoc.parse(
                str(path),
                mode=mode,
                options=self._options(),
                timeout=self.base_config.get("timeout", 900),
            )
        except Exception as e:  # noqa: BLE001
            if any(k in str(e).lower() for k in _TRANSIENT):
                raise ProviderTransientError(f"ReadAnyDoc transient error: {e}") from e
            raise ProviderPermanentError(f"ReadAnyDoc error: {e}") from e
        completed_at = datetime.now()

        raw = dict(result.raw)
        cost = float(result.usage.cost_usd or 0.0)
        raw["_config"] = {
            "readanydoc_version": readanydoc.__version__,
            "mode": mode,
            "options": self._options(),
            "total_pages": result.pages,
        }
        raw["cost_usd"] = cost
        raw["num_pages"] = result.pages
        if result.pages:
            raw["cost_per_page_usd"] = cost / result.pages
        raw["warnings"] = result.warnings
        return RawInferenceResult(
            request=request,
            pipeline=pipeline,
            pipeline_name=pipeline.pipeline_name,
            product_type=request.product_type,
            raw_output=raw,
            started_at=started_at,
            completed_at=completed_at,
            latency_in_ms=int((completed_at - started_at).total_seconds() * 1000),
        )

    def normalize(self, raw_result: RawInferenceResult) -> InferenceResult:
        # Reducto's response shape; Markdown tables (a chart's data table) become HTML so the table and chart
        # metrics can read them, as for LiteParse and Indra.
        from parse_bench.inference.providers.parse.liteparse import LiteParseProvider
        from parse_bench.inference.providers.parse.reducto import ReductoProvider

        res = ReductoProvider.normalize(self, raw_result)  # type: ignore[arg-type]
        to_html = LiteParseProvider._convert_md_tables_to_html
        out = res.output
        out.markdown = to_html(out.markdown)
        for page in out.pages:
            page.markdown = to_html(page.markdown)
        return res
