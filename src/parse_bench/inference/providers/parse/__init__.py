"""Parse providers — imported lazily to avoid requiring all SDKs."""

import importlib
import logging

logger = logging.getLogger(__name__)

_PROVIDER_MODULES = [
    "aeddix_alpine_ocr_kdl",
    "amazon_nova",
    "anthropic",
    "anyformat",
    "azure_document_intelligence",
    "chandra2",
    "chunkr",
    "cohere_parse",
    "databricks_ai_parse",
    "datalab",
    "deepseek",
    "deepseekocr2",
    "docai",
    "docling",
    "docling_serve",
    "dots_ocr",
    "extend_parse",
    "falconocr",
    "florin_parser_nano",
    "gemma4",
    "glm_zai",
    "google",
    "google_docai",
    "granite_vision",
    "hunyuanocr",
    "indra",
    "hpd_parsing",
    "infinity_parser2",
    "infinity_parser3",
    "jinaocr",
    "kdl_frontier_nano",
    "landingai",
    "lightonocr-3",
    "liteparse",
    "marker_local",
    "markitdown",
    "meta",
    "opendataloader",
    "pdf_inspector",
    "pymupdf4llm",
    "rakedoc_nano",
    "llamaparse",
    "llamaparse_v2_normalization",
    "minicpm_ocr",
    "mineru25",
    "mineru2605pro",
    "mineru_diffusion",
    "mistral_ocr",
    "nemotron_omni",
    "nemotron_parse_3_5",
    "nutrient_dws",
    "ocria_1",
    "openai",
    "ovisocr2",
    "ovisocr3",
    "paddleocr",
    "pulse",
    "pymupdf",
    "pypdf",
    "qwen",
    "reducto",
    "surya2",
    "teleocr",
    "tencent_hy",
    "tesseract",
    "textract",
    "unlimitedocr",
    "unlimitedocr2",
    "unstructured",
    "upstage",
    "warp_ingest",
    "wevisdoc",
    "oi_parser",
]


def load_provider(name: str) -> None:
    """Load a single built-in provider when the registry key matches a module name."""
    if name in _PROVIDER_MODULES:
        importlib.import_module(f"{__name__}.{name}")


def load_providers() -> None:
    """Import each provider module so it registers itself; skip ones whose SDK is missing.

    Called by ``registry.load_builtin_providers`` on first use rather than on package
    import, so helpers under this package (such as label adapters) stay cheap to import.
    """
    for module in _PROVIDER_MODULES:
        try:
            load_provider(module)
        except ImportError:
            logger.debug("Skipping parse provider %s (missing dependency)", module)
