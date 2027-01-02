"""Provider for BiNN-OCR PARSE (local CPU parser, https://github.com/prateekstark/BiNN-OCR)."""

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from parse_bench.inference.providers.base import (
    ProviderConfigError,
    ProviderPermanentError,
    ProviderTransientError,
)
from parse_bench.inference.providers.parse.liteparse import LiteParseProvider
from parse_bench.inference.providers.registry import register_provider

_DEFAULT_URL = "http://127.0.0.1:8080"
_KINDS = {
    "heading": "heading",
    "table": "table",
    "header": "page_header",
    "pagenum": "page_footer",
    "figure": "figure",
}


@register_provider("binnocr")
class BinnOcrProvider(LiteParseProvider):
    """
    Provider for a running `binnocr-server`.

    BiNN-OCR is a pipeline: digital pages are read from the PDF text layer, tables and vector charts are rebuilt by
    geometric rules, and three small 1-bit networks read scans and pictures. The pages have the same shape as
    LiteParse's (blocks with a kind and a box in points), so its normalization applies unchanged.
    """

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None):
        """
        Initialize the provider.

        :param provider_name: Name of the provider
        :param base_config: Optional configuration. `server_url` overrides the BINNOCR_URL environment variable.
        """
        super().__init__(provider_name, base_config)
        self._url = str(self.base_config.get("server_url") or os.environ.get("BINNOCR_URL") or _DEFAULT_URL).rstrip("/")

    def _request(self, path: str, fmt: str) -> str:
        # Running headers and footers are part of the ground truth.
        query = urllib.parse.urlencode({"filename": Path(path).name, "format": fmt, "headers": "keep"})
        request = urllib.request.Request(f"{self._url}/api/parse?{query}", data=Path(path).read_bytes())
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                return str(json.load(response)["output"])
        except urllib.error.HTTPError as e:
            raise ProviderPermanentError(f"binnocr-server answered {e.code} for {Path(path).name}") from e
        except TimeoutError as e:
            raise ProviderTransientError(f"binnocr-server timed out on {Path(path).name}") from e
        except urllib.error.URLError as e:
            raise ProviderConfigError(
                f"No binnocr-server at {self._url}. Build it from https://github.com/prateekstark/BiNN-OCR, start "
                "`binnocr-server --port 8080 --models-dir models --web-dir web`, or set BINNOCR_URL."
            ) from e

    def _parse(self, pdf_path: str) -> dict[str, Any]:
        document = json.loads(self._request(pdf_path, "json"))
        pages: list[dict[str, Any]] = [
            {"page_index": i, "text": "", "width": w, "height": h, "blocks": []}
            for i, (w, h) in enumerate(document["page_sizes"])
        ]
        for block in document["blocks"]:
            x0, y0, x1, y1 = block["box"]
            pages[block["page"]]["blocks"].append(
                {
                    "kind": _KINDS.get(block["role"], "paragraph"),
                    "text": block["text"],
                    "rows": block.get("rows"),
                    "bbox": {"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0},
                }
            )
        for page in pages:
            page["text"] = "\n\n".join(b["text"] for b in page["blocks"] if b["text"])
        return {
            "pages": pages,
            "num_pages": len(pages),
            "text": self._request(pdf_path, "md"),
            "output_format": "markdown",
        }
