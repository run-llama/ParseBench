"""Parse pipelines - PDF/document parsing to markdown/HTML.

LlamaParse pipeline names use the ``llamaparse_`` prefix followed by a tier name:
``llamaparse_cost_effective``, ``llamaparse_agentic``, ``llamaparse_agentic_plus``.

V2 SDK pipeline configs (provider_name="llamaparse") must conform to
llama_cloud.types.parsing_create_params.ParsingCreateParams.

Self-hosted model pipelines (e.g. Gemma4, Qwen3.5, Chandra2, DeepSeek-OCR-2,
dots.ocr, PaddleOCR-VL, Granite Vision) have ``server_url`` or ``endpoint_url``
set to empty strings. Users must provide their own deployment endpoint to use
these pipelines.
"""

from parse_bench.schemas.pipeline import PipelineSpec
from parse_bench.schemas.product import ProductType


def register_parse_pipelines(register_fn) -> None:  # type: ignore[no-untyped-def]
    """Register all parse-related pipelines."""

    register_fn(
        PipelineSpec(
            pipeline_name="upstage_dpe_v2",
            provider_name="upstage",
            product_type=ProductType.PARSE,
            config={
                # Upload original PDFs; API internal default rendering applies.
                "model": "document-parse-260930",
                "min_image_short_side": 2000,
                "mode": "enhanced",
                "ocr": "force",
                "chart_recognition": True,
                "cost_per_page_usd": 0.03,
                "timeout": 600,
            },
        )
    )

    # =========================================================================
    # LlamaParse Production Pipelines (V2 SDK)
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="llamaparse_cost_effective",
            provider_name="llamaparse",
            product_type=ProductType.PARSE,
            config={
                "tier": "cost_effective",
                "version": "latest",
                "disable_cache": True,
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="llamaparse_agentic",
            provider_name="llamaparse",
            product_type=ProductType.PARSE,
            config={
                "tier": "agentic",
                "version": "latest",
                "disable_cache": True,
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="llamaparse_agentic_plus",
            provider_name="llamaparse",
            product_type=ProductType.PARSE,
            config={
                "tier": "agentic_plus",
                "version": "latest",
                "disable_cache": True,
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="llamaparse_agentic_granular_bboxes_staging",
            provider_name="llamaparse",
            product_type=ProductType.PARSE,
            config={
                "use_staging": True,
                "tier": "agentic",
                "version": "latest",
                "disable_cache": True,
                "output_options": {
                    "granular_bboxes": ["word"],
                },
            },
        )
    )

    # =========================================================================
    # Extend AI Parse Pipelines
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="extend_parse",
            provider_name="extend_parse",
            product_type=ProductType.PARSE,
            config={
                "target": "markdown",
                "chunking_strategy": "page",
                "block_options": {
                    "tables": {
                        "target_format": "html",
                    }
                },
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="extend_parse_2",
            provider_name="extend_parse",
            product_type=ProductType.PARSE,
            config={
                "target": "markdown",
                "chunking_strategy": "page",
                "engine": "parse_performance",
                "engineVersion": "2.0.0",
                "block_options": {
                    "tables": {"target_format": "html"},
                    "figures": {
                        "enabled": True,
                        "figureImageClippingEnabled": True,
                        "advancedChartExtractionEnabled": True,
                    },
                    "formulas": {"enabled": True},
                },
                "advanced_options": {
                    "enrichmentFormat": "xml",
                    "formattingDetection": [{"type": "change_tracking"}],
                },
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="extend_parse_light",
            provider_name="extend_parse",
            product_type=ProductType.PARSE,
            config={
                "target": "markdown",
                "chunking_strategy": "page",
                "engine": "parse_light",
                "engineVersion": "1.0.0",
                "block_options": {
                    "tables": {"target_format": "html"},
                    "figures": {
                        "enabled": True,
                        "figureImageClippingEnabled": True,
                        "advancedChartExtractionEnabled": True,
                    },
                    "formulas": {"enabled": True},
                },
                "advanced_options": {
                    "enrichmentFormat": "xml",
                },
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="extend_parse_document",
            provider_name="extend_parse",
            product_type=ProductType.PARSE,
            config={
                "target": "markdown",
                "chunking_strategy": "document",
                "block_options": {
                    "tables": {
                        "target_format": "html",
                    }
                },
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="extend_parse_section",
            provider_name="extend_parse",
            product_type=ProductType.PARSE,
            config={
                "target": "markdown",
                "chunking_strategy": "section",
                "block_options": {
                    "tables": {
                        "target_format": "html",
                    }
                },
            },
        )
    )

    # =========================================================================
    # Datalab Pipelines
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="datalab_fast",
            provider_name="datalab",
            product_type=ProductType.PARSE,
            config={
                "output_format": "html,json",
                "max_pages": 25,
                "skip_cache": True,
                "mode": "fast",
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="datalab_balanced",
            provider_name="datalab",
            product_type=ProductType.PARSE,
            config={
                "output_format": "html,json",
                "max_pages": 25,
                "skip_cache": True,
                "mode": "balanced",
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="datalab_accurate",
            provider_name="datalab",
            product_type=ProductType.PARSE,
            config={
                "output_format": "html,json",
                "max_pages": 25,
                "skip_cache": True,
                "mode": "accurate",
            },
        )
    )

    # =========================================================================
    # Pulse Pipelines
    # =========================================================================

    pulse_common_endpoint_config = {
        "async_extract": True,
        "return_html": True,
        "storage": {"enabled": True},
        "markdown_source": "markdown",
        "poll_interval": 1.0,
    }
    pulse_ultra_2_image_prompt = (
        "For charts and plots, output a markdown table where each row is one data point. "
        "Include every visible chart label needed to identify the value as explicit row or column text, "
        "including series names, legend labels, axis labels, category or sign labels, units, "
        "and years. Do not leave grouping labels only in prose."
    )
    pulse_ultra_2_prompt = (
        "Preserve chart captions, title hierarchy, table structure, and semantic formatting. "
        "Carry inline styling into the markdown: **bold**, *italic*, <u>underline</u>, "
        "~~strikethrough~~, <sup>superscript</sup>, <sub>subscript</sub>, <mark>highlight</mark>, "
        "and heading levels (#, ##, ###) that match the visual hierarchy."
    )
    pulse_ultra_2_refine_prompt = (
        "Preserve every inline formatting cue that is visually present in the source page image, "
        "using exactly these syntaxes: **bold**, *italic*, <u>underline</u>, ~~strikethrough~~, "
        "<sup>superscript</sup>, <sub>subscript</sub>, <mark>highlighted</mark>, and fenced code "
        "blocks for monospaced code. Match markdown heading levels (#, ##, ###) to the visual "
        "heading hierarchy on the page. Apply a formatting mark only where it is visible in the "
        "image; never add emphasis that is not there."
    )
    pulse_ultra_2_config = {
        "model": "pulse-ultra-2",
        "credits_per_page": 1,
        "refine": True,
        "extract_figure": True,
        "figure_description": True,
        "additional_prompt": pulse_ultra_2_prompt,
        "custom_image_prompt": pulse_ultra_2_image_prompt,
        "custom_refine_prompt": pulse_ultra_2_refine_prompt,
        **pulse_common_endpoint_config,
    }

    # pulse-ultra-2: hosted tier with native figure extraction.
    # Refinement is enabled for the submitted leaderboard configuration.
    register_fn(
        PipelineSpec(
            pipeline_name="pulse_ultra_2",
            provider_name="pulse",
            product_type=ProductType.PARSE,
            config=pulse_ultra_2_config,
        )
    )

    # =========================================================================
    # Chunkr Pipelines
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="chunkr",
            provider_name="chunkr",
            product_type=ProductType.PARSE,
            config={
                "segmentation_strategy": "LayoutAnalysis",
                "ocr_strategy": "Auto",
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="chunkr_high_res",
            provider_name="chunkr",
            product_type=ProductType.PARSE,
            config={
                "segmentation_strategy": "LayoutAnalysis",
                "ocr_strategy": "All",
                "high_resolution": True,
            },
        )
    )

    # =========================================================================
    # DocAI (ProvidusAI) hosted parse API
    # =========================================================================
    register_fn(
        PipelineSpec(
            pipeline_name="docai_default",
            provider_name="docai",
            product_type=ProductType.PARSE,
            config={"parse_options": {"redact": False}},
            per_file_timeout=3600.0,  # includes the wait in the service's queue at --max_concurrent 30
        )
    )

    # =========================================================================
    # Docling Pipelines
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="docling_parse",
            provider_name="docling_parse",
            product_type=ProductType.PARSE,
            config={
                "endpoint_url": "",  # Set via environment or override
                "timeout": 120,
            },
        )
    )

    # Granite Docling V2 checkpoints served behind the same /predict contract as docling_parse.
    for granite_pipeline_name in ("granite_docling_v2_2b", "granite_docling_v2_500m"):
        register_fn(
            PipelineSpec(
                pipeline_name=granite_pipeline_name,
                provider_name="docling_parse",
                product_type=ProductType.PARSE,
                config={
                    "endpoint_url": "",  # Set via environment or override
                    "timeout": 1200,
                },
            )
        )

    # =========================================================================
    # Docling Serve
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="docling_serve",
            provider_name="docling_serve",
            product_type=ProductType.PARSE,
            config={
                "endpoint_url": "",  # Set via environment or override
                "timeout": 120,
            },
        )
    )

    # =========================================================================
    # Landing AI Pipelines
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="landingai_parse",
            provider_name="landingai",
            product_type=ProductType.PARSE,
            config={
                "model": "dpt-2-latest",
                "split": "page",
            },
        )
    )

    # ===========================
    # Azure Document Intelligence
    # ===========================

    # Azure Document Intelligence with prebuilt-layout model (default)
    register_fn(
        PipelineSpec(
            pipeline_name="azure_di_layout",
            provider_name="azure_document_intelligence",
            product_type=ProductType.PARSE,
            config={
                "model_id": "prebuilt-layout",
                "output_content_format": "markdown",
            },
        )
    )

    # Azure Document Intelligence with prebuilt-read model (OCR-focused)
    # Note: prebuilt-read does NOT support markdown output (only prebuilt-layout does).
    # Using "text" format which is the correct option for this model.
    register_fn(
        PipelineSpec(
            pipeline_name="azure_di_read",
            provider_name="azure_document_intelligence",
            product_type=ProductType.PARSE,
            config={
                "model_id": "prebuilt-read",
                "output_content_format": "text",
            },
        )
    )

    # =========================================================================
    # AWS Textract Pipelines
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="aws_textract",
            provider_name="textract",
            product_type=ProductType.PARSE,
            config={
                "output_tables_as_html": True,
                "detect_tables": True,
                "detect_forms": False,
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="aws_textract_with_forms",
            provider_name="textract",
            product_type=ProductType.PARSE,
            config={
                "output_tables_as_html": True,
                "detect_tables": True,
                "detect_forms": True,
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="aws_textract_text_only",
            provider_name="textract",
            product_type=ProductType.PARSE,
            config={
                "output_tables_as_html": False,
                "detect_tables": False,
                "detect_forms": False,
            },
        )
    )

    # =========================================================================
    # Google Document AI Pipelines
    # =========================================================================

    # Google Document AI OCR processor
    register_fn(
        PipelineSpec(
            pipeline_name="google_docai",
            provider_name="google_docai",
            product_type=ProductType.PARSE,
            config={
                "enable_native_pdf_parsing": True,
                "enable_symbol_detection": False,
            },
        )
    )

    # Google Document AI Layout Parser processor
    register_fn(
        PipelineSpec(
            pipeline_name="google_docai_layout",
            provider_name="google_docai",
            product_type=ProductType.PARSE,
            config={
                "use_layout_parser": True,
            },
        )
    )

    # =========================================================================
    # Baseline/OSS Pipelines
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="liteparse_markdown",
            provider_name="liteparse",
            product_type=ProductType.PARSE,
            config={
                "output_format": "markdown",
                "ocr_enabled": False,
            },
        )
    )

    # LiteParse with OCR, as benchmarked in the LiteParse / ocria-nano reports: running headers and
    # footers kept (they are part of the ParseBench-2 ground truth). `liteparse_ocria_nano` needs the
    # ocria-nano models (`lit models pull ocria-nano`).
    register_fn(
        PipelineSpec(
            pipeline_name="liteparse_tesseract",
            provider_name="liteparse",
            product_type=ProductType.PARSE,
            config={
                "output_format": "markdown",
                "ocr_enabled": True,
                "keep_headers_footers": True,
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="liteparse_ocria_nano",
            provider_name="liteparse",
            product_type=ProductType.PARSE,
            config={
                "output_format": "markdown",
                "ocr_enabled": True,
                "ocr_backend": "ocria-nano",
                "keep_headers_footers": True,
            },
        )
    )

    # Local CPU parsers. Indra: math on, running headers / footers kept (same convention as above).
    register_fn(
        PipelineSpec(
            pipeline_name="indra",
            provider_name="indra",
            product_type=ProductType.PARSE,
            config={"math": True, "keep_furniture": True, "cores": 2},
        )
    )

    # Marker run locally on CPU ("fast" is Marker's CPU mode); `datalab_*` are Datalab's hosted API.
    register_fn(
        PipelineSpec(
            pipeline_name="marker_fast",
            provider_name="marker",
            product_type=ProductType.PARSE,
            config={"mode": "fast"},
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="liteparse_text",
            provider_name="liteparse",
            product_type=ProductType.PARSE,
            config={
                "output_format": "text",
                "ocr_enabled": False,
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="pypdf_baseline",
            provider_name="pypdf",
            product_type=ProductType.PARSE,
            config={},
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="pymupdf_text",
            provider_name="pymupdf",
            product_type=ProductType.PARSE,
            config={
                "text_format": "text",
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="pymupdf_html",
            provider_name="pymupdf",
            product_type=ProductType.PARSE,
            config={
                "text_format": "html",
            },
        )
    )

    for pipeline_name in ("pymupdf_markdown", "pymupdf4llm_markdown"):
        register_fn(
            PipelineSpec(
                pipeline_name=pipeline_name,
                provider_name="pymupdf4llm",
                product_type=ProductType.PARSE,
                config={
                    "use_ocr": True,
                    "ocr_backend": "rapidocr",
                    "ocr_dpi": 150,
                    "table_output": "html",
                },
            )
        )

    register_fn(
        PipelineSpec(
            pipeline_name="markitdown",
            provider_name="markitdown",
            product_type=ProductType.PARSE,
            config={},
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="warp_ingest",
            provider_name="warp_ingest",
            product_type=ProductType.PARSE,
            config={},
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="opendataloader_markdown",
            provider_name="opendataloader",
            product_type=ProductType.PARSE,
            config={"format": "markdown", "table_method": "cluster"},
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="pdf_inspector",
            provider_name="pdf_inspector",
            product_type=ProductType.PARSE,
            config={},
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="tesseract_eng",
            provider_name="tesseract",
            product_type=ProductType.PARSE,
            config={
                "lang": "eng",
                "dpi": 300,
                "output_type": "text",
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="tesseract_high_quality",
            provider_name="tesseract",
            product_type=ProductType.PARSE,
            config={
                "lang": "eng",
                "dpi": 600,
                "output_type": "text",
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="tesseract_fast",
            provider_name="tesseract",
            product_type=ProductType.PARSE,
            config={
                "lang": "eng",
                "dpi": 150,
                "output_type": "text",
            },
        )
    )

    # =========================================================================
    # PaddleOCR Pipelines
    # =========================================================================

    # PaddleOCR-VL vLLM (OpenAI-compatible API)
    register_fn(
        PipelineSpec(
            pipeline_name="paddleocr_vl_vllm",
            provider_name="paddleocr",
            product_type=ProductType.PARSE,
            config={
                "api_format": "openai",
                "task": "table",
            },
        )
    )

    # PaddleOCR-VL Full Pipeline (layout + chart routing)
    register_fn(
        PipelineSpec(
            pipeline_name="paddleocr_vl_pipeline",
            provider_name="paddleocr",
            product_type=ProductType.PARSE,
            config={
                "api_format": "simple",
            },
        )
    )

    # PaddleOCR-VL 1.5 (0.9B) vLLM — OCR prompt (general text/structure)
    register_fn(
        PipelineSpec(
            pipeline_name="paddleocr_vl_1_5_vllm",
            provider_name="paddleocr",
            product_type=ProductType.PARSE,
            config={
                "api_format": "openai",
                "task": "ocr",
            },
        )
    )

    # PaddleOCR-VL 1.5 (0.9B) vLLM — Table Recognition prompt
    register_fn(
        PipelineSpec(
            pipeline_name="paddleocr_vl_1_5_vllm_table",
            provider_name="paddleocr",
            product_type=ProductType.PARSE,
            config={
                "api_format": "openai",
                "task": "table",
            },
        )
    )

    # PaddleOCR-VL 1.5 (0.9B) full pipeline (layout detection + per-region routing)
    register_fn(
        PipelineSpec(
            pipeline_name="paddleocr_vl_1_5_pipeline",
            provider_name="paddleocr",
            product_type=ProductType.PARSE,
            config={
                "api_format": "simple",
            },
        )
    )

    # PaddleOCR-VL 1.6 (0.9B) vLLM — OCR prompt (general text/structure)
    register_fn(
        PipelineSpec(
            pipeline_name="paddleocr_vl_1_6_vllm",
            provider_name="paddleocr",
            product_type=ProductType.PARSE,
            config={
                "api_format": "openai",
                "task": "ocr",
                "served_model_name": "PaddleOCR-VL-1.6-0.9B",
            },
        )
    )

    # PaddleOCR-VL 1.6 (0.9B) vLLM — Table Recognition prompt
    register_fn(
        PipelineSpec(
            pipeline_name="paddleocr_vl_1_6_vllm_table",
            provider_name="paddleocr",
            product_type=ProductType.PARSE,
            config={
                "api_format": "openai",
                "task": "table",
                "served_model_name": "PaddleOCR-VL-1.6-0.9B",
            },
        )
    )

    # PaddleOCR-VL 1.6 (0.9B) full pipeline (layout detection + per-region routing)
    register_fn(
        PipelineSpec(
            pipeline_name="paddleocr_vl_1_6_pipeline",
            provider_name="paddleocr",
            product_type=ProductType.PARSE,
            config={
                "api_format": "simple",
            },
        )
    )

    # PaddleOCR-VL 1.8 (0.9B) full pipeline (layout detection + per-region routing)
    register_fn(
        PipelineSpec(
            pipeline_name="paddleocr_vl_1_8_pipeline",
            provider_name="paddleocr",
            product_type=ProductType.PARSE,
            config={
                "api_format": "simple",
            },
        )
    )

    # =========================================================================
    # Falcon-OCR (TII, 300M early-fusion VLM with built-in layout-aware OCR)
    # =========================================================================

    # Layout-aware OCR via model.generate_with_layout (PP-DocLayoutV3 inside).
    register_fn(
        PipelineSpec(
            pipeline_name="falconocr_pipeline",
            provider_name="falconocr",
            product_type=ProductType.PARSE,
            config={
                "task": "ocr",
            },
        )
    )

    # Plain single-shot OCR (no layout routing) for ablation.
    register_fn(
        PipelineSpec(
            pipeline_name="falconocr_plain",
            provider_name="falconocr",
            product_type=ProductType.PARSE,
            config={
                "task": "plain",
            },
        )
    )

    # =========================================================================
    # Anthropic Claude Vision Parse
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="anthropic_haiku_parse",
            provider_name="anthropic",
            product_type=ProductType.PARSE,
            config={
                "model": "claude-haiku-4-5-20251001",
                "dpi": 150,
                "max_tokens": 4096,
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="anthropic_opus_4_6_parse",
            provider_name="anthropic",
            product_type=ProductType.PARSE,
            config={
                "model": "claude-opus-4-6",
                "dpi": 150,
                "max_tokens": 8192,
            },
        )
    )

    # =========================================================================
    # OpenAI Vision Parse
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="openai_gpt5_mini_reasoning_medium_parse",
            provider_name="openai",
            product_type=ProductType.PARSE,
            config={
                "model": "gpt-5-mini",
                "dpi": 150,
                "max_tokens": 65536,
            },
        )
    )

    # GPT-5 Mini with reasoning=none (no thinking tokens, lower budget sufficient)
    register_fn(
        PipelineSpec(
            pipeline_name="openai_gpt5_mini_reasoning_minimal_parse",
            provider_name="openai",
            product_type=ProductType.PARSE,
            config={
                "model": "gpt-5-mini",
                "dpi": 150,
                "max_tokens": 8192,
                "reasoning_effort": "minimal",
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="openai_gpt_5_4_parse",
            provider_name="openai",
            product_type=ProductType.PARSE,
            config={
                "model": "gpt-5.4-2026-03-05",
                "dpi": 150,
                "max_tokens": 65536,
            },
        )
    )

    # GPT-5.4 with reasoning disabled (`reasoning_effort="none"`)
    register_fn(
        PipelineSpec(
            pipeline_name="openai_gpt_5_4_reasoning_none_parse",
            provider_name="openai",
            product_type=ProductType.PARSE,
            config={
                "model": "gpt-5.4-2026-03-05",
                "dpi": 150,
                "max_tokens": 8192,
                "reasoning_effort": "none",
            },
        )
    )

    # =========================================================================
    # Gemini 3 Flash Vision Parse
    # =========================================================================

    # Gemini 3.1 Pro - Parse (default thinking)
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_1_pro_parse",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3.1-pro-preview",
                "dpi": 150,
                "max_tokens": 32768,
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_flash_lite_parse",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3.1-flash-lite-preview",
                "dpi": 150,
                "max_tokens": 8192,
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_1_flash_lite_parse",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3.1-flash-lite-preview",
                "dpi": 150,
                "max_tokens": 32768,
            },
        )
    )

    # Gemini 3.1 Flash Lite with high thinking budget
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_1_flash_lite_thinking_high_parse",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3.1-flash-lite-preview",
                "dpi": 150,
                "max_tokens": 65536,
                "thinking_level": "high",
            },
        )
    )

    # Gemini 3 Flash with high thinking budget (10x output tokens for thinking room)
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_flash_thinking_high_parse",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3-flash-preview",
                "dpi": 150,
                "max_tokens": 65536,
                "mode": "image",
                "thinking_level": "high",
            },
        )
    )

    # Gemini 3 Flash with minimal thinking (same token budget, thinking disabled)
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_flash_thinking_minimal_parse",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3-flash-preview",
                "dpi": 150,
                "max_tokens": 32768,
                "mode": "image",
                "thinking_level": "minimal",
            },
        )
    )

    # =========================================================================
    # LLM Parse File Mode Pipelines
    # These pipelines send the raw PDF file to the LLM API instead of
    # converting to images first. This allows the LLM to use its native
    # PDF processing capabilities.
    # =========================================================================

    # Anthropic Haiku - File Mode
    register_fn(
        PipelineSpec(
            pipeline_name="anthropic_haiku_parse_file",
            provider_name="anthropic",
            product_type=ProductType.PARSE,
            config={
                "model": "claude-haiku-4-5-20251001",
                "max_tokens": 32768,
                "mode": "file",
            },
        )
    )

    # Anthropic Opus 4.6 - File Mode
    register_fn(
        PipelineSpec(
            pipeline_name="anthropic_opus_4_6_parse_file",
            provider_name="anthropic",
            product_type=ProductType.PARSE,
            config={
                "model": "claude-opus-4-6",
                "max_tokens": 8192,
                "mode": "file",
            },
        )
    )

    # OpenAI GPT-5 Mini - File Mode (default reasoning=medium, needs large budget)
    register_fn(
        PipelineSpec(
            pipeline_name="openai_gpt5_mini_reasoning_medium_parse_file",
            provider_name="openai",
            product_type=ProductType.PARSE,
            config={
                "model": "gpt-5-mini",
                "max_tokens": 65536,
                "mode": "file",
            },
        )
    )

    # OpenAI GPT-5 Mini - File Mode - Reasoning None
    register_fn(
        PipelineSpec(
            pipeline_name="openai_gpt5_mini_reasoning_minimal_parse_file",
            provider_name="openai",
            product_type=ProductType.PARSE,
            config={
                "model": "gpt-5-mini",
                "max_tokens": 32768,
                "mode": "file",
                "reasoning_effort": "minimal",
            },
        )
    )

    # OpenAI GPT-5.4 - File Mode (default reasoning=medium, needs large budget)
    register_fn(
        PipelineSpec(
            pipeline_name="openai_gpt_5_4_parse_file",
            provider_name="openai",
            product_type=ProductType.PARSE,
            config={
                "model": "gpt-5.4-2026-03-05",
                "max_tokens": 65536,
                "mode": "file",
            },
        )
    )

    # Gemini 3 Flash Lite - File Mode
    # GPT-5.4 file mode with reasoning disabled (`reasoning_effort="none"`)
    register_fn(
        PipelineSpec(
            pipeline_name="openai_gpt_5_4_reasoning_none_parse_file",
            provider_name="openai",
            product_type=ProductType.PARSE,
            config={
                "model": "gpt-5.4-2026-03-05",
                "max_tokens": 8192,
                "mode": "file",
                "reasoning_effort": "none",
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_flash_lite_parse_file",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3.1-flash-lite-preview",
                "max_tokens": 8192,
                "mode": "file",
            },
        )
    )

    # =========================================================================
    # dots.ocr Pipelines
    # =========================================================================

    # dots.ocr 1.0 (original)
    register_fn(
        PipelineSpec(
            pipeline_name="dots_ocr_1_0_parse",
            provider_name="dots_ocr_parse",
            product_type=ProductType.PARSE,
            config={
                "model": "dots-ocr",
                "timeout": 300,
                "dpi": 300,
            },
        )
    )

    # dots.ocr 1.5 (layout+text prompt -> parse + cross-eval for layout detection)
    register_fn(
        PipelineSpec(
            pipeline_name="dots_ocr_1_5_parse",
            provider_name="dots_ocr_parse",
            product_type=ProductType.PARSE,
            config={
                "model": "dots-ocr-1.5",
                "prompt_mode": "prompt_layout_all_en_v1_5",
                "timeout": 300,
                "dpi": 300,
            },
        )
    )

    # =========================================================================
    # Unstructured Pipelines
    # =========================================================================

    # Unstructured hi_res strategy (default/recommended)
    register_fn(
        PipelineSpec(
            pipeline_name="unstructured_hi_res",
            provider_name="unstructured",
            product_type=ProductType.PARSE,
            config={
                "strategy": "hi_res",
                "languages": ["eng"],
                "coordinates": True,
                "include_page_breaks": True,
                "split_pdf_concurrency_level": 5,
            },
        )
    )

    # Unstructured fast strategy
    register_fn(
        PipelineSpec(
            pipeline_name="unstructured_fast",
            provider_name="unstructured",
            product_type=ProductType.PARSE,
            config={
                "strategy": "fast",
                "languages": ["eng"],
                "include_page_breaks": True,
            },
        )
    )

    # Unstructured auto strategy
    register_fn(
        PipelineSpec(
            pipeline_name="unstructured_auto",
            provider_name="unstructured",
            product_type=ProductType.PARSE,
            config={
                "strategy": "auto",
                "languages": ["eng"],
                "include_page_breaks": True,
                "split_pdf_concurrency_level": 5,
            },
        )
    )

    # =========================================================================
    # Reducto Pipelines
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="reducto_agentic",
            provider_name="reducto",
            product_type=ProductType.PARSE,
            config={
                "ocr_system": "standard",
                "agentic": True,
                "agentic_scopes": ["text", "table", "figure"],
                "table_output_format": "html",
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="reducto_agentic_formatting",
            provider_name="reducto",
            product_type=ProductType.PARSE,
            config={
                "ocr_system": "standard",
                "agentic": True,
                "agentic_scopes": ["text", "table", "figure"],
                "table_output_format": "html",
                "formatting_include": ["change_tracking", "highlight", "comments"],
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="reducto_r1",
            provider_name="reducto",
            product_type=ProductType.PARSE,
            config={
                "ocr_system": "standard",
                "agentic": False,
                "table_output_format": "html",
                "model": "r-1",
            },
        )
    )

    # r-1-mini: Reducto's lower-cost r-1 variant. Same config as reducto_r1.
    register_fn(
        PipelineSpec(
            pipeline_name="reducto_r1_mini",
            provider_name="reducto",
            product_type=ProductType.PARSE,
            config={
                "ocr_system": "standard",
                "agentic": False,
                "table_output_format": "html",
                "model": "r-1-mini",
            },
        )
    )

    # =========================================================================
    # DeepSeek-OCR-2
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="deepseekocr2_vllm",
            provider_name="deepseekocr2",
            product_type=ProductType.PARSE,
            config={},
        )
    )

    # DeepSeek-OCR-2 Free OCR (no grounding, more token budget for tables)
    register_fn(
        PipelineSpec(
            pipeline_name="deepseekocr2_freeocr",
            provider_name="deepseekocr2",
            product_type=ProductType.PARSE,
            config={},
        )
    )

    # =========================================================================
    # Jina-OCR-v1 (DeepSeek-OCR fine-tune, 3B MoE + FastMTP speculative decoding)
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="jinaocr_vllm",
            provider_name="jinaocr",
            product_type=ProductType.PARSE,
            config={
                "server_url": "",  # Set via JINAOCR_SERVER_URL or override
                # The model card's recommended default prompt, plus a chart clause.
                # The bare default renders charts as a "![Chart: ...]" placeholder,
                # which scores 0 on chart_data_point even though the model can read
                # the values off the plot when asked. The card's other documented
                # prompt — the OmniDocBench one — is the wrong direction here: it
                # instructs the model to ignore all graphical content.
                "prompt": (
                    "Transcribe the provided document image into a clean Markdown format, "
                    "preserving the natural reading order. Convert every table into an HTML table. "
                    "Convert every chart or graph into an HTML table of its underlying data values, "
                    "including the axis and series labels."
                ),
            },
        )
    )

    # =========================================================================
    # HunyuanOCR-1.5 (tencent/HunyuanOCR, end-to-end OCR VLM)
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="hunyuanocr_1_5",
            provider_name="hunyuanocr",
            product_type=ProductType.PARSE,
            config={
                "server_url": "",  # Set via HUNYUANOCR_SERVER_URL or override
            },
        )
    )

    # =========================================================================
    # OvisOCR2 (ATH-MaaS, 0.8B end-to-end page parsing VLM)
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="ovisocr2_vllm",
            provider_name="ovisocr2",
            product_type=ProductType.PARSE,
            config={
                "server_url": "",  # Set via OVISOCR2_SERVER_URL or override
            },
        )
    )

    # OvisOCR3 (ATH-MaaS/OvisOCR3): official structured parse (JSON regions with
    # bbox/category/content) -> markdown + layout; each chart region is re-read
    # with the official chart_parsing prompt (OVISOCR3_SERVER_URL).
    register_fn(
        PipelineSpec(
            pipeline_name="ovisocr3_vllm",
            provider_name="ovisocr3",
            product_type=ProductType.PARSE,
            config={
                "server_url": "",  # Set via OVISOCR3_SERVER_URL or override
            },
        )
    )

    # =========================================================================
    # LightOnOCR-3 (grounding prompt: one pass gives markdown and layout)
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="lightonocr_3_vllm_parse",
            provider_name="lightonocr-3",
            product_type=ProductType.PARSE,
            config={
                "model": "loocr-grounding",
                "server_url_env": "LIGHTONOCR_3_SERVER_URL",
                "prompt": "grounding",
                "dpi": 400,
                "max_pixels": 5_000_000,
                "temperature": 0.1,
                # QwenProvider's 16384 default is the whole context: image + output tokens would overflow.
                "max_tokens": 12288,
            },
        )
    )

    # LightOnOCR-3 4B / 1B / 0.8B with labels through the shared layout label map (ParseBench
    # leaderboards). Same request settings as lightonocr_3_vllm_parse; each size is its own server.
    for _loocr_name, _loocr_model, _loocr_env in (
        ("4b", "lightonocr-3-4b", "LIGHTONOCR_3_4B_SERVER_URL"),
        ("1b", "lightonocr-3-1b", "LIGHTONOCR_3_1B_SERVER_URL"),
        ("0_8b", "lightonocr-3-0.8b", "LIGHTONOCR_3_0_8B_SERVER_URL"),
    ):
        register_fn(
            PipelineSpec(
                pipeline_name=f"lightonocr3_{_loocr_name}_vllm",
                provider_name="lightonocr3",
                product_type=ProductType.PARSE,
                config={
                    "model": _loocr_model,
                    "server_url_env": _loocr_env,
                    "dpi": 400,
                    "max_pixels": 5_000_000,
                    "temperature": 0.1,
                    "max_tokens": 12288,
                },
            )
        )

    # =========================================================================
    # Unlimited-OCR (baidu/Unlimited-OCR, DeepSeek-OCR successor with grounding)
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="unlimitedocr",
            provider_name="unlimitedocr",
            product_type=ProductType.PARSE,
            config={},
        )
    )

    # Unlimited-OCR 2 (baidu/Unlimited-OCR-2): whole document per request on the
    # official SGLang deployment (UNLIMITEDOCR2_SERVER_URL).
    register_fn(
        PipelineSpec(
            pipeline_name="unlimitedocr2",
            provider_name="unlimitedocr2",
            product_type=ProductType.PARSE,
            config={},
        )
    )

    # =========================================================================
    # GLM (z.ai)
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="glm_5_3_flash_parse_with_layout_file",
            provider_name="glm_zai",
            product_type=ProductType.PARSE,
            config={
                "model": "glm-5.3-flash",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
            },
        )
    )

    # =========================================================================
    # DeepSeek-V4.1-Flash
    # =========================================================================

    # The API model id is the unversioned alias "deepseek-flash", which currently
    # serves DeepSeek-V4.1-Flash; the pipeline names pin the version benched.
    # DeepSeek's image input takes JPEG/PNG/GIF/WebP only — there is no PDF
    # content block — so these are image pipelines, with no _file counterpart.
    # Thinking is on by default at "high" effort; the no_thinking variant turns
    # it off outright rather than asking for reasoning_effort "none".
    register_fn(
        PipelineSpec(
            pipeline_name="deepseek_v4_1_flash_parse_with_layout",
            provider_name="deepseek",
            product_type=ProductType.PARSE,
            config={
                "model": "deepseek-flash",
                "max_tokens": 32768,
                "mode": "parse_with_layout",
                "thinking": "enabled",
                "reasoning_effort": "high",
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="deepseek_v4_1_flash_no_thinking_parse_with_layout",
            provider_name="deepseek",
            product_type=ProductType.PARSE,
            config={
                "model": "deepseek-flash",
                "max_tokens": 32768,
                "mode": "parse_with_layout",
                "thinking": "disabled",
            },
        )
    )

    # =========================================================================
    # Tencent Hy4 (TokenHub)
    # =========================================================================

    # Hy4 has two reasoning levels, "high" (the API default) and "no_think";
    # this pins "high". Image pipeline on the DeepSeek-compatible parse path.
    register_fn(
        PipelineSpec(
            pipeline_name="hy4_parse_with_layout",
            provider_name="tencent_hy",
            product_type=ProductType.PARSE,
            config={
                "model": "hy4",
                "mode": "parse_with_layout",
                "max_tokens": 32768,
                "reasoning_effort": "high",
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="hy4_flash_parse_with_layout",
            provider_name="tencent_hy",
            product_type=ProductType.PARSE,
            config={
                "model": "hy4-flash",
                "mode": "parse_with_layout",
                "max_tokens": 32768,
                "reasoning_effort": "high",
            },
        )
    )

    # =========================================================================
    # Qwen3.5-4B vLLM
    # =========================================================================

    # Qwen3.5-4B vLLM — parse mode (pure markdown, no layout)
    register_fn(
        PipelineSpec(
            pipeline_name="qwen3_5_4b_vllm_parse",
            provider_name="qwen3_5",
            product_type=ProductType.PARSE,
            config={
                "model": "qwen3.5-4b",
                "prompt_mode": "parse",
            },
        )
    )

    # Qwen3.5-4B vLLM — layout mode (structured JSON with bboxes + content)
    register_fn(
        PipelineSpec(
            pipeline_name="qwen3_5_4b_vllm_layout",
            provider_name="qwen3_5",
            product_type=ProductType.PARSE,
            config={
                "model": "qwen3.5-4b",
                "prompt_mode": "layout",
            },
        )
    )

    # Qwen3.5-9B vLLM — layout mode (structured JSON with bboxes + content)
    register_fn(
        PipelineSpec(
            pipeline_name="qwen3_5_9b_vllm_layout",
            provider_name="qwen3_5",
            product_type=ProductType.PARSE,
            config={
                "model": "qwen3.5-9b",
                "prompt_mode": "layout",
            },
        )
    )

    # Qwen3.5-2B vLLM — layout mode
    register_fn(
        PipelineSpec(
            pipeline_name="qwen3_5_2b_vllm_layout",
            provider_name="qwen3_5",
            product_type=ProductType.PARSE,
            config={
                "model": "qwen3.5-2b",
                "prompt_mode": "layout",
            },
        )
    )

    # Qwen3.5-0.8B vLLM — layout mode
    register_fn(
        PipelineSpec(
            pipeline_name="qwen3_5_0_8b_vllm_layout",
            provider_name="qwen3_5",
            product_type=ProductType.PARSE,
            config={
                "model": "qwen3.5-0.8b",
                "prompt_mode": "layout",
            },
        )
    )

    # =========================================================================
    # Qwen3.5-35B-A3B FP8 (unified multimodal, GDN + attention hybrid, MoE 35B/3B)
    # =========================================================================

    # Qwen3.5-35B-A3B FP8 vLLM — parse mode (pure markdown, no layout)
    register_fn(
        PipelineSpec(
            pipeline_name="qwen3_5_35b_a3b_fp8_vllm_parse",
            provider_name="qwen3_5",
            product_type=ProductType.PARSE,
            config={
                "model": "qwen3.5-35b-a3b-fp8",
                "prompt_mode": "parse",
            },
        )
    )

    # =========================================================================
    # Qwen3.6-35B-A3B FP8 (unified multimodal, GDN + attention hybrid, MoE 35B/3B)
    # =========================================================================

    # Qwen3.6-35B-A3B FP8 vLLM — parse mode (pure markdown, no layout)
    register_fn(
        PipelineSpec(
            pipeline_name="qwen3_6_35b_a3b_fp8_vllm_parse",
            provider_name="qwen3_5",
            product_type=ProductType.PARSE,
            config={
                "model": "qwen3.6-35b-a3b-fp8",
                "prompt_mode": "parse",
            },
        )
    )

    # Qwen3.6-35B-A3B FP8 vLLM — parse_layout (unified: one layout-prompt call,
    # cross-evaluated on both parse and layout detection, same pattern as dots_ocr_1_5_parse)
    register_fn(
        PipelineSpec(
            pipeline_name="qwen3_6_35b_a3b_fp8_vllm_parse_layout",
            provider_name="qwen3_5",
            product_type=ProductType.PARSE,
            config={
                "model": "qwen3.6-35b-a3b-fp8",
                "prompt_mode": "layout",
            },
        )
    )

    # Qwen3.8-27B FP8 reuses the existing Qwen layout prompt. The two
    # pipelines differ only by the explicit reasoning toggle.
    qwen38_27b_layout_config = {
        "server_url_env": "QWEN3_8_27B_SERVER_URL",
        "model": "qwen3.8-27b-fp8",
        "prompt_mode": "layout",
    }

    register_fn(
        PipelineSpec(
            pipeline_name="qwen3_8_27b_parse_with_layout",
            provider_name="qwen3_8",
            product_type=ProductType.PARSE,
            config={**qwen38_27b_layout_config, "enable_thinking": False},
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="qwen3_8_27b_thinking_parse_with_layout",
            provider_name="qwen3_8",
            product_type=ProductType.PARSE,
            config={**qwen38_27b_layout_config, "enable_thinking": True},
        )
    )

    # Qwen3.8-Flash-Next uses the same Qwen provider, layout prompt, and
    # configuration shape as Qwen3.8-27B. Reasoning is the only difference
    # between the variants.
    qwen38_flash_next_layout_config = {
        "server_url_env": "QWEN3_8_FLASH_NEXT_SERVER_URL",
        "model": "qwen3.8-flash-next-fp8",
        "prompt_mode": "layout",
    }

    register_fn(
        PipelineSpec(
            pipeline_name="qwen3_8_flash_next_parse_with_layout",
            provider_name="qwen3_8",
            product_type=ProductType.PARSE,
            config={**qwen38_flash_next_layout_config, "enable_thinking": False},
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="qwen3_8_flash_next_thinking_parse_with_layout",
            provider_name="qwen3_8",
            product_type=ProductType.PARSE,
            config={**qwen38_flash_next_layout_config, "enable_thinking": True},
        )
    )

    # =========================================================================
    # Gemma 4
    # =========================================================================

    # Gemma 4 26B-A4B vLLM — parse mode (pure markdown, no layout)
    register_fn(
        PipelineSpec(
            pipeline_name="gemma4_26b_vllm",
            provider_name="gemma4",
            product_type=ProductType.PARSE,
            config={
                "model": "gemma-4-26b-a4b",
                "prompt_mode": "parse",
            },
        )
    )

    # Gemma 4 26B-A4B vLLM — layout mode (div+bbox wrappers, Gemini-style)
    register_fn(
        PipelineSpec(
            pipeline_name="gemma4_26b_vllm_with_layout",
            provider_name="gemma4",
            product_type=ProductType.PARSE,
            config={
                "model": "gemma-4-26b-a4b",
                "prompt_mode": "layout",
            },
        )
    )

    # Gemma 4 31B vLLM — layout mode (div+bbox wrappers, Gemini-style)
    register_fn(
        PipelineSpec(
            pipeline_name="gemma4_31b_vllm_with_layout",
            provider_name="gemma4",
            product_type=ProductType.PARSE,
            config={
                "model": "gemma-4-31b",
                "prompt_mode": "layout",
            },
        )
    )

    # Gemma 4 E4B vLLM — dense 8B variant (4.5B effective)
    register_fn(
        PipelineSpec(
            pipeline_name="gemma4_e4b_vllm",
            provider_name="gemma4",
            product_type=ProductType.PARSE,
            config={
                "model": "gemma-4-e4b",
            },
        )
    )

    # Gemma 4 E4B vLLM — parse with layout (structured output + layout_pages)
    register_fn(
        PipelineSpec(
            pipeline_name="gemma4_e4b_vllm_with_layout",
            provider_name="gemma4",
            product_type=ProductType.PARSE,
            config={
                "model": "gemma-4-e4b",
                "prompt_mode": "layout",
                "swap_bbox": True,
            },
        )
    )

    # =========================================================================
    # HPD-Parsing (PaddlePaddle/HPD-Parsing, 1B InternVL3.5 backbone)
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="hpd_parsing_vllm_parse",
            provider_name="hpd_parsing",
            product_type=ProductType.PARSE,
            config={
                "server_url_env": "HPD_PARSING_SERVER_URL",
                "model": "PaddlePaddle/HPD-Parsing",
                "prompt_mode": "fork",
                "dpi": 200,
                "timeout": 900,
            },
        )
    )

    # =========================================================================
    # Nemotron-3-Nano-Omni 30B-A3B Reasoning (BF16)
    # =========================================================================

    # Nemotron-3-Nano-Omni 30B-A3B Reasoning (BF16) — vLLM, thinking disabled.
    # Uses the shared parse prompt (byte-identical to openai/anthropic/gemma4)
    # so this model stays apples-to-apples comparable.
    register_fn(
        PipelineSpec(
            pipeline_name="nemotron_omni_30b_vllm",
            provider_name="nemotron_omni",
            product_type=ProductType.PARSE,
            config={
                "server_url": "",  # Set via NEMOTRON_OMNI_SERVER_URL or override
                "model": "nemotron-omni-30b",
                "enable_thinking": False,
            },
        )
    )

    # Thinking enabled. Uses the shared parse prompt (byte-identical to
    # openai/anthropic/gemma4) so this model stays apples-to-apples comparable.
    # Budget mirrors Gemini's `_thinking_high` (max_tokens=65536,
    # reasoning_budget=16384 ≈ 10x output headroom); the server needs
    # max_model_len=131072 to cover prompt + image + output.
    register_fn(
        PipelineSpec(
            pipeline_name="nemotron_omni_30b_vllm_thinking",
            provider_name="nemotron_omni",
            product_type=ProductType.PARSE,
            config={
                "server_url": "",  # Set via NEMOTRON_OMNI_SERVER_URL or override
                "model": "nemotron-omni-30b",
                "enable_thinking": True,
                "temperature": 0.6,
                "top_k": None,
                "top_p": 0.95,
                "max_tokens": 65536,
                "reasoning_budget": 16384,
                # grace_period=1024 per card → thinking_token_budget=16384+1024
                "thinking_token_budget": 17408,
                "timeout": 1800,
            },
        )
    )

    # =========================================================================
    # Chandra OCR 2
    # =========================================================================

    # Chandra OCR 2 vLLM (OpenAI-compatible API, H100)
    register_fn(
        PipelineSpec(
            pipeline_name="chandra2_vllm",
            provider_name="chandra2",
            product_type=ProductType.PARSE,
            config={
                "api_format": "openai",
                "task": "ocr_layout",
            },
        )
    )

    # Chandra OCR 2 SDK (official SDK with built-in layout + output parsing)
    register_fn(
        PipelineSpec(
            pipeline_name="chandra2_sdk",
            provider_name="chandra2",
            product_type=ProductType.PARSE,
            config={
                "api_format": "simple",
                "task": "ocr_layout",
            },
        )
    )

    # =========================================================================
    # Granite Vision
    # =========================================================================

    # Granite Vision pipeline (PP-DocLayout-V3 layout + per-region Granite Vision)
    register_fn(
        PipelineSpec(
            pipeline_name="granite_vision_pipeline",
            provider_name="granite_vision",
            product_type=ProductType.PARSE,
            config={
                "api_format": "simple",
                "task": "ocr",
            },
        )
    )

    # Granite Vision 4.1 4B (ibm-granite/granite-vision-4.1-4b)
    # Native vLLM support. Provider runs three task tags concurrently per
    # image and concatenates outputs -- one pipeline covers tables, charts,
    # and text without per-dataset task selection.
    register_fn(
        PipelineSpec(
            pipeline_name="granite_vision_4_1_4b",
            provider_name="granite_vision",
            product_type=ProductType.PARSE,
            config={
                "api_format": "openai",
                "task": ["ocr", "tables_html", "chart2csv"],
                "served_model_name": "granite-vision-4.1-4b",
            },
        )
    )

    # =========================================================================
    # Gemini - Parse with Layout
    # =========================================================================

    # Gemini 3 Flash - Parse with Layout - Thinking Minimal
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_flash_thinking_minimal_parse_with_layout",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3-flash-preview",
                "dpi": 150,
                "max_tokens": 32768,
                "mode": "parse_with_layout",
                "thinking_level": "minimal",
            },
        )
    )

    # Gemini 3 Flash - Parse with Layout - Thinking High
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_flash_thinking_high_parse_with_layout",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3-flash-preview",
                "dpi": 150,
                "max_tokens": 65536,
                "mode": "parse_with_layout",
                "thinking_level": "high",
            },
        )
    )

    # Gemini 3 Flash - Parse with Layout File - Thinking Minimal
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_flash_thinking_minimal_parse_with_layout_file",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3-flash-preview",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
                "thinking_level": "minimal",
            },
        )
    )

    # Gemini 3 Flash - Parse with Layout File - Thinking High
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_flash_thinking_high_parse_with_layout_file",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3-flash-preview",
                "max_tokens": 65536,
                "mode": "parse_with_layout_file",
                "thinking_level": "high",
            },
        )
    )

    # Amazon Nova 2 Lite - Parse with Layout (Bedrock Converse, US geo profile)
    # Nova 2 Lite has no in-region endpoint in us-east-1, so it is addressed through the
    #  cross-Region inference profile. Extended thinking is left at its Bedrock
    # default (disabled) — page transcription does not need it and reasoning tokens bill
    # at the output rate.
    register_fn(
        PipelineSpec(
            pipeline_name="amazon_nova_2_lite_parse_with_layout",
            provider_name="amazon_nova",
            product_type=ProductType.PARSE,
            config={
                "model": "us.amazon.nova-2-lite-v1:0",
                "dpi": 150,
                "max_tokens": 32768,
                "mode": "parse_with_layout",
            },
        )
    )

    # Gemini 3.1 Flash Lite - Parse with Layout
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_1_flash_lite_parse_with_layout",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3.1-flash-lite-preview",
                "dpi": 150,
                "max_tokens": 32768,
                "mode": "parse_with_layout",
            },
        )
    )

    # Gemini 3.1 Flash Lite - Parse with Layout File
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_1_flash_lite_parse_with_layout_file",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3.1-flash-lite-preview",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
            },
        )
    )

    # Gemini 3.5 Flash Lite - Parse with Layout File
    # Gemini 3.1 Flash Lite - Parse with Layout File - Thinking High
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_1_flash_lite_thinking_high_parse_with_layout_file",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3.1-flash-lite-preview",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
                "thinking_level": "high",
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_5_flash_lite_parse_with_layout_file",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3.5-flash-lite",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
            },
        )
    )

    # Gemini 3.1 Pro - Parse with Layout File (default thinking)
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_1_pro_parse_with_layout_file",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3.1-pro-preview",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
            },
        )
    )

    # =========================================================================
    # Gemini 3.5 Flash (GA) - Parse with Layout
    # =========================================================================

    # Gemini 3.5 Flash - Parse with Layout (default thinking)
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_5_flash_parse_with_layout",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3.5-flash",
                "dpi": 150,
                "max_tokens": 32768,
                "mode": "parse_with_layout",
            },
        )
    )

    # Gemini 3.5 Flash - Parse with Layout - Thinking Minimal
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_5_flash_no_thinking_parse_with_layout",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3.5-flash",
                "dpi": 150,
                "max_tokens": 32768,
                "mode": "parse_with_layout",
                "thinking_level": "minimal",
            },
        )
    )

    # Gemini 3.5 Flash - Parse with Layout File (default thinking)
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_5_flash_parse_with_layout_file",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3.5-flash",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
            },
        )
    )

    # Gemini 3.5 Flash - Parse with Layout File - Thinking Minimal
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_5_flash_no_thinking_parse_with_layout_file",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3.5-flash",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
                "thinking_level": "minimal",
            },
        )
    )

    # =========================================================================
    # Gemini 3.6 Flash (GA) - Parse with Layout File
    # =========================================================================

    # Gemini 3.6 Flash - Parse with Layout - default (medium thinking, model default — unset)
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_6_flash_parse_with_layout",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3.6-flash",
                "dpi": 150,
                "max_tokens": 32768,
                "mode": "parse_with_layout",
            },
        )
    )

    # Gemini 3.6 Flash - Parse with Layout - thinking explicitly disabled
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_6_flash_no_thinking_parse_with_layout",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3.6-flash",
                "dpi": 150,
                "max_tokens": 32768,
                "mode": "parse_with_layout",
                "thinking_level": "minimal",
            },
        )
    )

    # Gemini 3.6 Flash - Parse with Layout File (default thinking)
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_6_flash_parse_with_layout_file",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3.6-flash",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
            },
        )
    )

    # Gemini 3.6 Flash - Parse with Layout File - Thinking Minimal
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_6_flash_no_thinking_parse_with_layout_file",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3.6-flash",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
                "thinking_level": "minimal",
            },
        )
    )

    # Gemini 3.7 Flash - Parse with Layout File - Thinking High
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_7_flash_thinking_high_parse_with_layout_file",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3.7-flash",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
                "thinking_level": "high",
            },
        )
    )

    # Gemini 3.8 Flash - Parse with Layout File - Thinking High
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_8_flash_thinking_high_parse_with_layout_file",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3.8-flash",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
                "thinking_level": "high",
            },
        )
    )

    # Gemini 3.8 Flash - Parse with Layout File - Thinking Low
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_8_flash_thinking_low_parse_with_layout_file",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3.8-flash",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
                "thinking_level": "low",
            },
        )
    )

    # Gemini 4 Argon - Parse with Layout File - Thinking Low (ParseBench 2 leaderboard)
    register_fn(
        PipelineSpec(
            pipeline_name="gemini_4_argon_thinking_low_parse_with_layout_file",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-4-argon",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
                "thinking_level": "low",
            },
        )
    )

    # Gemini 4 Neon - Parse with Layout File - Thinking Low (ParseBench 2 leaderboard)
    register_fn(
        PipelineSpec(
            pipeline_name="gemini_4_neon_thinking_low_parse_with_layout_file",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-4-neon",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
                "thinking_level": "low",
            },
        )
    )

    # Gemini - Parse with Layout File - thinking-level sweep. Adds levels for models
    # whose other layout-file pipelines are registered above; each config matches that
    # model's sibling except for thinking_level.
    for _gemini_name, _gemini_model, _gemini_max_tokens, _gemini_levels in (
        ("gemini_3_flash", "gemini-3-flash-preview", 65536, ("medium",)),
        ("gemini_3_1_flash_lite", "gemini-3.1-flash-lite-preview", 32768, ("medium",)),
        ("gemini_3_5_flash", "gemini-3.5-flash", 32768, ("high",)),
        ("gemini_3_5_flash_lite", "gemini-3.5-flash-lite", 32768, ("medium", "high")),
        ("gemini_3_6_flash", "gemini-3.6-flash", 32768, ("high",)),
        ("gemini_3_7_flash", "gemini-3.7-flash", 32768, ("low", "medium")),
        ("gemini_3_8_flash", "gemini-3.8-flash", 32768, ("medium",)),
        ("gemini_3_1_pro", "gemini-3.1-pro-preview", 32768, ("low",)),
    ):
        for _gemini_level in _gemini_levels:
            register_fn(
                PipelineSpec(
                    pipeline_name=f"google_{_gemini_name}_thinking_{_gemini_level}_parse_with_layout_file",
                    provider_name="google",
                    product_type=ProductType.PARSE,
                    config={
                        "model": _gemini_model,
                        "max_tokens": _gemini_max_tokens,
                        "mode": "parse_with_layout_file",
                        "thinking_level": _gemini_level,
                    },
                )
            )

    # =========================================================================
    # Gemini - Agentic Vision
    # =========================================================================

    # Gemini 3 Flash - Parse with Layout Agentic Vision - Thinking Minimal
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_flash_thinking_minimal_parse_with_layout_agentic_vision",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3-flash-preview",
                "dpi": 150,
                "max_tokens": 32768,
                "mode": "parse_with_layout_agentic_vision",
                "thinking_level": "minimal",
                "enable_explicit_context_cache": True,
                "context_cache_ttl_seconds": 900,
                "min_cacheable_tokens": 1024,
            },
        )
    )

    # Gemini 3 Flash - Parse with Layout Agentic Vision - Thinking Medium
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_flash_thinking_medium_parse_with_layout_agentic_vision",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3-flash-preview",
                "dpi": 150,
                "max_tokens": 32768,
                "mode": "parse_with_layout_agentic_vision",
                "thinking_level": "medium",
                "enable_explicit_context_cache": True,
                "context_cache_ttl_seconds": 900,
                "min_cacheable_tokens": 1024,
            },
        )
    )

    # Gemini 3 Flash - Parse with Layout Agentic Vision - Thinking High
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_flash_thinking_high_parse_with_layout_agentic_vision",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3-flash-preview",
                "dpi": 150,
                "max_tokens": 65536,
                "mode": "parse_with_layout_agentic_vision",
                "thinking_level": "high",
                "enable_explicit_context_cache": True,
                "context_cache_ttl_seconds": 900,
                "min_cacheable_tokens": 1024,
            },
        )
    )

    # =========================================================================
    # Gemini - File Mode (additional thinking variants)
    # =========================================================================

    # Gemini 3 Flash - File Mode - Thinking Minimal
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_flash_thinking_minimal_parse_file",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3-flash-preview",
                "max_tokens": 32768,
                "mode": "file",
                "thinking_level": "minimal",
            },
        )
    )

    # Gemini 3 Flash - File Mode - Thinking High
    register_fn(
        PipelineSpec(
            pipeline_name="google_gemini_3_flash_thinking_high_parse_file",
            provider_name="google",
            product_type=ProductType.PARSE,
            config={
                "model": "gemini-3-flash-preview",
                "max_tokens": 65536,
                "mode": "file",
                "thinking_level": "high",
            },
        )
    )

    # =========================================================================
    # OpenAI - Parse with Layout
    # =========================================================================

    # OpenAI GPT-5 Mini - Parse with Layout (default reasoning)
    register_fn(
        PipelineSpec(
            pipeline_name="openai_gpt5_mini_reasoning_medium_parse_with_layout",
            provider_name="openai",
            product_type=ProductType.PARSE,
            config={
                "model": "gpt-5-mini",
                "dpi": 150,
                "max_tokens": 65536,
                "mode": "parse_with_layout",
            },
        )
    )

    # OpenAI GPT-5 Mini - Parse with Layout - Reasoning Minimal
    register_fn(
        PipelineSpec(
            pipeline_name="openai_gpt5_mini_reasoning_minimal_parse_with_layout",
            provider_name="openai",
            product_type=ProductType.PARSE,
            config={
                "model": "gpt-5-mini",
                "dpi": 150,
                "max_tokens": 32768,
                "mode": "parse_with_layout",
                "reasoning_effort": "minimal",
            },
        )
    )

    # OpenAI GPT-5 Mini - Parse with Layout File
    register_fn(
        PipelineSpec(
            pipeline_name="openai_gpt5_mini_reasoning_medium_parse_with_layout_file",
            provider_name="openai",
            product_type=ProductType.PARSE,
            config={
                "model": "gpt-5-mini",
                "max_tokens": 65536,
                "mode": "parse_with_layout_file",
            },
        )
    )

    # OpenAI GPT-5 Mini - Parse with Layout File - Reasoning Minimal
    register_fn(
        PipelineSpec(
            pipeline_name="openai_gpt5_mini_reasoning_minimal_parse_with_layout_file",
            provider_name="openai",
            product_type=ProductType.PARSE,
            config={
                "model": "gpt-5-mini",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
                "reasoning_effort": "minimal",
            },
        )
    )

    # OpenAI GPT-5.4 - Parse with Layout File (default reasoning)
    register_fn(
        PipelineSpec(
            pipeline_name="openai_gpt_5_4_parse_with_layout_file",
            provider_name="openai",
            product_type=ProductType.PARSE,
            config={
                "model": "gpt-5.4-2026-03-05",
                "max_tokens": 65536,
                "mode": "parse_with_layout_file",
            },
        )
    )

    # OpenAI GPT-5.5 - Parse with Layout File - Reasoning Medium
    register_fn(
        PipelineSpec(
            pipeline_name="openai_gpt_5_5_reasoning_medium_parse_with_layout_file",
            provider_name="openai",
            product_type=ProductType.PARSE,
            config={
                "model": "gpt-5.5",
                "max_tokens": 65536,
                "mode": "parse_with_layout_file",
                "reasoning_effort": "medium",
            },
        )
    )

    # OpenAI GPT-5.5 - Parse with Layout File - Reasoning None
    register_fn(
        PipelineSpec(
            pipeline_name="openai_gpt_5_5_reasoning_none_parse_with_layout_file",
            provider_name="openai",
            product_type=ProductType.PARSE,
            config={
                "model": "gpt-5.5",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
                "reasoning_effort": "none",
            },
        )
    )

    # OpenAI GPT-5.6 (sol / terra / luna) - Parse with Layout File - reasoning sweep
    # none through max. "max" goes through the Responses API, the others through
    # Chat Completions. The `med` token in the name is medium reasoning effort.
    for _gpt56_suffix, _gpt56_model in (
        ("sol", "gpt-5.6-sol"),
        ("terra", "gpt-5.6-terra"),
        ("luna", "gpt-5.6-luna"),
    ):
        for _gpt56_name_effort, _gpt56_effort in (
            ("none", "none"),
            ("low", "low"),
            ("med", "medium"),
            ("high", "high"),
            ("xhigh", "xhigh"),
            ("max", "max"),
        ):
            register_fn(
                PipelineSpec(
                    pipeline_name=(
                        f"openai_gpt_5_6_{_gpt56_suffix}_reasoning_{_gpt56_name_effort}_parse_with_layout_file"
                    ),
                    provider_name="openai",
                    product_type=ProductType.PARSE,
                    config={
                        "model": _gpt56_model,
                        "max_tokens": 32768,
                        "mode": "parse_with_layout_file",
                        "reasoning_effort": _gpt56_effort,
                        # Chat Completions rejects "max"; only the Responses API takes it.
                        **({"api": "responses"} if _gpt56_effort == "max" else {}),
                    },
                )
            )

    # OpenAI GPT-6 Astra / Sol / Luna - Parse with Layout File - reasoning sweep
    # none through max; "max" goes through the Responses API. Astra rejects
    # "none" (HTTP 400), so its sweep starts at "low". Medium is the model
    # default, pinned explicitly. The `med` token in the name is medium effort.
    for _gpt6_suffix, _gpt6_model in (("astra", "gpt-6-astra"), ("sol", "gpt-6-sol"), ("luna", "gpt-6-luna")):
        for _gpt6_name_effort, _gpt6_effort in (
            ("none", "none"),
            ("low", "low"),
            ("med", "medium"),
            ("high", "high"),
            ("xhigh", "xhigh"),
            ("max", "max"),
        ):
            if _gpt6_suffix == "astra" and _gpt6_effort == "none":
                continue
            register_fn(
                PipelineSpec(
                    pipeline_name=(f"openai_gpt_6_{_gpt6_suffix}_reasoning_{_gpt6_name_effort}_parse_with_layout_file"),
                    provider_name="openai",
                    product_type=ProductType.PARSE,
                    config={
                        "model": _gpt6_model,
                        "max_tokens": 32768,
                        "mode": "parse_with_layout_file",
                        "reasoning_effort": _gpt6_effort,
                        # Chat Completions rejects "max"; only the Responses API takes it.
                        **({"api": "responses"} if _gpt6_effort == "max" else {}),
                    },
                )
            )

    # OpenAI GPT-6.1 Sol - Parse with Layout File - Low Reasoning
    register_fn(
        PipelineSpec(
            pipeline_name="openai_gpt_6_1_sol_reasoning_low_parse_with_layout_file",
            provider_name="openai",
            product_type=ProductType.PARSE,
            config={
                "model": "gpt-6.1-sol",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
                "reasoning_effort": "low",
            },
        )
    )

    # OpenAI GPT-6.1 Terra - Parse with Layout File
    for _terra_name_effort, _terra_effort in (("low", "low"), ("med", "medium")):
        register_fn(
            PipelineSpec(
                pipeline_name=f"openai_gpt_6_1_terra_reasoning_{_terra_name_effort}_parse_with_layout_file",
                provider_name="openai",
                product_type=ProductType.PARSE,
                config={
                    "model": "gpt-6.1-terra",
                    "max_tokens": 32768,
                    "mode": "parse_with_layout_file",
                    "reasoning_effort": _terra_effort,
                },
            )
        )

    # OpenAI GPT-6.2 Sol - Parse with Layout File
    for _gpt62_name_effort, _gpt62_effort in (("low", "low"), ("med", "medium")):
        register_fn(
            PipelineSpec(
                pipeline_name=f"openai_gpt_6_2_sol_reasoning_{_gpt62_name_effort}_parse_with_layout_file",
                provider_name="openai",
                product_type=ProductType.PARSE,
                config={
                    "model": "gpt-6.2-sol",
                    "max_tokens": 32768,
                    "mode": "parse_with_layout_file",
                    "reasoning_effort": _gpt62_effort,
                },
            )
        )

    # OpenAI GPT-5.6 Terra / Luna and GPT-6 Luna - Parse with Layout (image mode) - Low
    # Reasoning (ParseBench 2 leaderboard)
    for _gpt_layout_name, _gpt_layout_model in (
        ("gpt_5_6_terra", "gpt-5.6-terra"),
        ("gpt_5_6_luna", "gpt-5.6-luna"),
        ("gpt_6_luna", "gpt-6-luna"),
    ):
        register_fn(
            PipelineSpec(
                pipeline_name=f"openai_{_gpt_layout_name}_reasoning_low_parse_with_layout",
                provider_name="openai",
                product_type=ProductType.PARSE,
                config={
                    "model": _gpt_layout_model,
                    "max_tokens": 32768,
                    "mode": "parse_with_layout",
                    "dpi": 150,
                    "reasoning_effort": "low",
                },
            )
        )

    # OpenAI GPT-5.4 Nano - Parse with Layout
    register_fn(
        PipelineSpec(
            pipeline_name="openai_gpt_5_4_nano_parse_with_layout",
            provider_name="openai",
            product_type=ProductType.PARSE,
            config={
                "model": "gpt-5.4-nano",
                "dpi": 150,
                "max_tokens": 32768,
                "mode": "parse_with_layout",
            },
        )
    )

    # OpenAI GPT-5.4 Nano - Parse with Layout File
    register_fn(
        PipelineSpec(
            pipeline_name="openai_gpt_5_4_nano_parse_with_layout_file",
            provider_name="openai",
            product_type=ProductType.PARSE,
            config={
                "model": "gpt-5.4-nano",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
            },
        )
    )

    # =========================================================================
    # Meta Muse - Parse with Layout (OpenAI-compatible Responses API)
    # =========================================================================

    # Meta Muse Ember 1.0 - Parse with Layout File - Low Reasoning (ParseBench 2 leaderboard)
    register_fn(
        PipelineSpec(
            pipeline_name="muse_ember_1_0_reasoning_low_parse_with_layout_file",
            provider_name="meta",
            product_type=ProductType.PARSE,
            config={
                "model": "muse-ember-1.0",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
                "reasoning_effort": "low",
            },
        )
    )

    # Meta Muse Ember 1.1 - Parse with Layout File - Low Reasoning (ParseBench 2 leaderboard)
    register_fn(
        PipelineSpec(
            pipeline_name="muse_ember_1_1_reasoning_low_parse_with_layout_file",
            provider_name="meta",
            product_type=ProductType.PARSE,
            config={
                "model": "muse-ember-1.1",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
                "reasoning_effort": "low",
            },
        )
    )

    # Meta Muse Ember 1.1 - Parse with Layout File - High Reasoning (ParseBench 2 leaderboard)
    register_fn(
        PipelineSpec(
            pipeline_name="muse_ember_1_1_reasoning_high_parse_with_layout_file",
            provider_name="meta",
            product_type=ProductType.PARSE,
            config={
                "model": "muse-ember-1.1",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
                "reasoning_effort": "high",
            },
        )
    )

    # =========================================================================
    # Anthropic - Parse with Layout
    # =========================================================================

    # Anthropic Haiku - Parse with Layout
    register_fn(
        PipelineSpec(
            pipeline_name="anthropic_haiku_parse_with_layout",
            provider_name="anthropic",
            product_type=ProductType.PARSE,
            config={
                "model": "claude-haiku-4-5-20251001",
                "dpi": 150,
                "max_tokens": 32768,
                "mode": "parse_with_layout",
            },
        )
    )

    # Anthropic Haiku - Parse with Layout File
    register_fn(
        PipelineSpec(
            pipeline_name="anthropic_haiku_parse_with_layout_file",
            provider_name="anthropic",
            product_type=ProductType.PARSE,
            config={
                "model": "claude-haiku-4-5-20251001",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
            },
        )
    )

    # Anthropic Haiku 5.5 - Parse with Layout File - Adaptive Thinking
    register_fn(
        PipelineSpec(
            pipeline_name="anthropic_haiku_5_5_parse_with_layout_file",
            provider_name="anthropic",
            product_type=ProductType.PARSE,
            config={
                "model": "claude-haiku-5-5",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
                "thinking": {"type": "adaptive"},
            },
        )
    )

    # Anthropic Opus 4.6 - Parse with Layout File
    register_fn(
        PipelineSpec(
            pipeline_name="anthropic_opus_4_6_parse_with_layout_file",
            provider_name="anthropic",
            product_type=ProductType.PARSE,
            config={
                "model": "claude-opus-4-6",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
            },
        )
    )

    # Anthropic Opus 4.7 - Parse with Layout File
    register_fn(
        PipelineSpec(
            pipeline_name="anthropic_opus_4_7_parse_with_layout_file",
            provider_name="anthropic",
            product_type=ProductType.PARSE,
            config={
                "model": "claude-opus-4-7",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
            },
        )
    )

    # Anthropic Opus 4.8 - Parse with Layout File
    register_fn(
        PipelineSpec(
            pipeline_name="anthropic_opus_4_8_parse_with_layout_file",
            provider_name="anthropic",
            product_type=ProductType.PARSE,
            config={
                "model": "claude-opus-4-8",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
            },
        )
    )

    # Anthropic Opus 5.5 - Parse with Layout File
    # Adaptive thinking is always on and cannot be disabled, so no `thinking`
    # key here; effort defaults to "medium" server-side.
    register_fn(
        PipelineSpec(
            pipeline_name="anthropic_opus_5_5_parse_with_layout_file",
            provider_name="anthropic",
            product_type=ProductType.PARSE,
            config={
                "model": "claude-opus-5-5",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
            },
        )
    )

    # Anthropic Opus 5.5 - Parse with Layout File - Effort Low / High
    # Thinking cannot be disabled on Opus 5.5, so effort is the only reasoning
    # knob. Otherwise identical to the default (medium) pipeline above.
    for _opus55_effort in ("low", "high"):
        register_fn(
            PipelineSpec(
                pipeline_name=f"anthropic_opus_5_5_effort_{_opus55_effort}_parse_with_layout_file",
                provider_name="anthropic",
                product_type=ProductType.PARSE,
                config={
                    "model": "claude-opus-5-5",
                    "max_tokens": 32768,
                    "mode": "parse_with_layout_file",
                    "effort": _opus55_effort,
                },
            )
        )

    # Anthropic Opus 5.5 / Haiku 5.5 - Parse with Layout (image mode) (ParseBench 2 leaderboard)
    # Pages are pre-resized to the high-resolution tier and the model answers in pixels
    # of the uploaded image.
    for _claude55_name, _claude55_model in (("opus", "claude-opus-5-5"), ("haiku", "claude-haiku-5-5")):
        register_fn(
            PipelineSpec(
                pipeline_name=f"anthropic_{_claude55_name}_5_5_parse_with_layout",
                provider_name="anthropic",
                product_type=ProductType.PARSE,
                config={
                    "model": _claude55_model,
                    "max_tokens": 32768,
                    "mode": "parse_with_layout",
                    "dpi": 150,
                    "image_resolution": "high",
                    "layout_bbox_space": "pixels",
                },
            )
        )

    # Anthropic Sonnet 5 - Parse with Layout (image mode) - Adaptive Thinking
    register_fn(
        PipelineSpec(
            pipeline_name="anthropic_sonnet_5_parse_with_layout",
            provider_name="anthropic",
            product_type=ProductType.PARSE,
            config={
                "model": "claude-sonnet-5",
                "dpi": 150,
                "max_tokens": 32768,
                "mode": "parse_with_layout",
                "thinking": {"type": "adaptive"},
            },
        )
    )

    # Anthropic Sonnet 5 - Parse with Layout File - Adaptive Thinking
    register_fn(
        PipelineSpec(
            pipeline_name="anthropic_sonnet_5_parse_with_layout_file",
            provider_name="anthropic",
            product_type=ProductType.PARSE,
            config={
                "model": "claude-sonnet-5",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
                "thinking": {"type": "adaptive"},
            },
        )
    )

    # Anthropic Sonnet 5.5 - Parse with Layout File - Adaptive Thinking
    register_fn(
        PipelineSpec(
            pipeline_name="anthropic_sonnet_5_5_parse_with_layout_file",
            provider_name="anthropic",
            product_type=ProductType.PARSE,
            config={
                "model": "claude-sonnet-5-5",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
                "thinking": {"type": "adaptive"},
            },
        )
    )

    # Anthropic Fable 5 - Parse with Layout File
    register_fn(
        PipelineSpec(
            pipeline_name="anthropic_fable_5_parse_with_layout_file",
            provider_name="anthropic",
            product_type=ProductType.PARSE,
            config={
                "model": "claude-fable-5",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
            },
        )
    )

    # Anthropic Fable 5.1 - Parse with Layout File
    register_fn(
        PipelineSpec(
            pipeline_name="anthropic_fable_5_1_parse_with_layout_file",
            provider_name="anthropic",
            product_type=ProductType.PARSE,
            config={
                "model": "claude-fable-5-1",
                "max_tokens": 32768,
                "mode": "parse_with_layout_file",
            },
        )
    )

    # Anthropic Haiku - Parse with Layout File - Thinking
    register_fn(
        PipelineSpec(
            pipeline_name="anthropic_haiku_thinking_parse_with_layout_file",
            provider_name="anthropic",
            product_type=ProductType.PARSE,
            config={
                "model": "claude-haiku-4-5-20251001",
                "max_tokens": 64000,
                "mode": "parse_with_layout_file",
                "thinking": {"type": "enabled", "budget_tokens": 32768},
            },
        )
    )

    # =========================================================================
    # Reducto - Non-agentic
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="reducto",
            provider_name="reducto",
            product_type=ProductType.PARSE,
            config={
                "ocr_system": "standard",
                "agentic": False,
                "table_output_format": "html",
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="reducto_nonagentic_change_tracking",
            provider_name="reducto",
            product_type=ProductType.PARSE,
            config={
                "ocr_system": "standard",
                "agentic": False,
                "table_output_format": "html",
                "formatting_include": ["change_tracking"],
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="reducto_agentic_table",
            provider_name="reducto",
            product_type=ProductType.PARSE,
            config={
                "ocr_system": "standard",
                "agentic": True,
                "agentic_scopes": ["text", "table"],
                "table_output_format": "html",
            },
        )
    )

    # Reducto with advanced chart agent — converts charts/figures to tabular format
    register_fn(
        PipelineSpec(
            pipeline_name="reducto_agentic_chart",
            provider_name="reducto",
            product_type=ProductType.PARSE,
            config={
                "ocr_system": "standard",
                "agentic": True,
                "agentic_scopes": ["text", "table", "figure"],
                "table_output_format": "html",
                "advanced_chart_agent": True,
            },
        )
    )

    # =========================================================================
    # MinerU 2.5 (opendatalab/MinerU2.5-2509-1.2B, 1.2B Qwen2-VL derivative)
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="kdl_frontier_nano",
            provider_name="kdl_frontier_nano",
            product_type=ProductType.PARSE,
            config={
                "endpoint_url": "",  # via KDL_NANO_ENDPOINT_URL
                "model": "",  # via KDL_NANO_MODEL (default kdl-frontier-parser-nano)
                "dpi": 144,
                "timeout": 900,
            },
        )
    )

    # KDLAI/KDL-Frontier-Parser-nano-v2: new weights, same pipeline and prompts.
    # Serve them under this name (vLLM flags as for v1).
    register_fn(
        PipelineSpec(
            pipeline_name="kdl_frontier_nano_v2",
            provider_name="kdl_frontier_nano",
            product_type=ProductType.PARSE,
            config={
                "endpoint_url": "",  # via KDL_NANO_ENDPOINT_URL
                "model": "kdl-frontier-parser-nano-v2",
                "dpi": 144,
                "timeout": 900,
            },
        )
    )

    # OCRia-1 (llamaindex/OCRia-1, 4B, BF16): one vLLM endpoint for the text; layout boxes from the
    # model's box server (examples/serve_boxes.py in the model repo: Heron regions + PDF word positions).
    register_fn(
        PipelineSpec(
            pipeline_name="ocria_1",
            provider_name="ocria_1",
            product_type=ProductType.PARSE,
            config={
                "endpoint_url": "",  # via OCRIA_ENDPOINT_URL
                "model": "",  # via OCRIA_MODEL (default ocria-1)
                "grounding_url": "",  # via OCRIA_GROUNDING_URL (unset = no layout boxes)
                "dpi": 300,
                "max_tokens": 24576,
                "max_model_len": 32768,
                "timeout": 1800,
            },
        )
    )

    # Uzhi-OCR-Luma 3.2.3 (Uzhi-AI/Uzhi-OCR-Luma-3.2.3, 0.85B, BF16, Apache-2.0): single standalone
    # weight served via vLLM (pure-pixel prompts) + pure-CPU Apache-2.0 pypdfium2 grounding.
    register_fn(
        PipelineSpec(
            pipeline_name="uzhi_ocr_luma_3_2_3",
            provider_name="uzhi_ocr_luma",
            product_type=ProductType.PARSE,
            config={
                "endpoint_url": "",  # via UZHI_LUMA_ENDPOINT_URL
                "model": "uzhi-ocr-luma-3.2.3",  # via UZHI_LUMA_MODEL
                "grounding_mode": "open_weight_layout_only",  # via UZHI_LUMA_GROUNDING_MODE
                "enable_dualmode_pdf_grounding": False,  # via UZHI_LUMA_DUALMODE_PDF_GROUNDING
                "enable_pdf_ir_inspection": True,
                "enable_selective_vecview_charts": False,
                "dpi": 260.0,
                "full_page_max_side": 2600,
                "crop_dpi": 350.0,
                "chart_crop_dpi": 450.0,
                "timeout": 600.0,
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="uzhi_ocr_luma_3_2_3_parser",
            provider_name="uzhi_ocr_luma",
            product_type=ProductType.PARSE,
            config={
                "endpoint_url": "",  # via UZHI_LUMA_ENDPOINT_URL
                "model": "uzhi-ocr-luma-3.2.3",  # via UZHI_LUMA_MODEL
                "grounding_mode": "document_parser_full",  # via UZHI_LUMA_GROUNDING_MODE
                "enable_dualmode_pdf_grounding": False,  # via UZHI_LUMA_DUALMODE_PDF_GROUNDING
                "enable_pdf_ir_inspection": True,
                "enable_selective_vecview_charts": True,
                "dpi": 260.0,
                "full_page_max_side": 2600,
                "crop_dpi": 350.0,
                "chart_crop_dpi": 450.0,
                "timeout": 600.0,
            },
        )
    )

    # =========================================================================
    # florin-parser-nano (florin-inc/florin-parser-nano, fine-tune of
    # KDLAI/KDL-Frontier-Parser-nano; same serving requirements)
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="florin_parser_nano",
            provider_name="florin_parser_nano",
            product_type=ProductType.PARSE,
            config={
                "endpoint_url": "",  # via FLORIN_NANO_ENDPOINT_URL
                "model": "",  # via FLORIN_NANO_MODEL (default florin-parser-nano)
                "dpi": 144,
                "timeout": 900,
            },
        )
    )

    # =========================================================================
    # rakedoc-nano (cloudraker/rakedoc-nano, fine-tune of
    # florin-inc/florin-parser-nano; same serving requirements)
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="rakedoc_nano",
            provider_name="rakedoc_nano",
            product_type=ProductType.PARSE,
            config={
                "endpoint_url": "",  # via RAKEDOC_NANO_ENDPOINT_URL
                "model": "",  # via RAKEDOC_NANO_MODEL (default rakedoc-nano)
                "dpi": 144,
                "timeout": 900,
            },
        )
    )

    # =========================================================================
    # aeddix-alpine-ocr (aeddix-labs/aeddix-alpine-ocr, fine-tune of
    # opendatalab/MinerU2.5-Pro-2605-1.2B) through the kdl_frontier_nano
    # pipeline; same serving requirements as KDL-Frontier-Parser-nano
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="aeddix_alpine_ocr_kdl",
            provider_name="aeddix_alpine_ocr_kdl",
            product_type=ProductType.PARSE,
            config={
                "endpoint_url": "",  # via AEDDIX_ALPINE_OCR_KDL_ENDPOINT_URL
                "model": "",  # via AEDDIX_ALPINE_OCR_KDL_MODEL (default aeddix-alpine-ocr)
                "dpi": 144,
                "timeout": 900,
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="mineru25_vllm",
            provider_name="mineru25",
            product_type=ProductType.PARSE,
            config={
                "server_url": "",  # Set via MINERU25_SERVER_URL or override
            },
        )
    )

    # =========================================================================
    # MinerU 2.5 Pro 2605 (opendatalab/MinerU2.5-Pro-2605-1.2B)
    # Same 1.2B Qwen2-VL arch as mineru25, newer checkpoint with improved
    # layout detection + chart/image analysis (server runs the official
    # image_analysis client flag the old deployment was missing).
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="mineru2605pro_vllm",
            provider_name="mineru2605pro",
            product_type=ProductType.PARSE,
            config={
                "server_url": "",  # Set via MINERU2605PRO_SERVER_URL or override
            },
        )
    )

    # =========================================================================
    # MinerU-Diffusion-V1 (opendatalab/MinerU-Diffusion-V1-0320-2.5B)
    # Diffusion-decoding OCR VLM. Runs the official two-stage parse: layout
    # detection, then per-region recognition (table -> OTSL, formula -> LaTeX,
    # else text), merged into markdown with OTSL converted to HTML server-side.
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="mineru_diffusion",
            provider_name="mineru_diffusion",
            product_type=ProductType.PARSE,
            config={
                "server_url": "",  # Set via MINERU_DIFFUSION_SERVER_URL or override
            },
        )
    )

    # TeleOCR (StarDoc-AI/TeleOCR, two-stage layout detection and recognition)
    register_fn(
        PipelineSpec(
            pipeline_name="teleocr_vllm",
            provider_name="teleocr",
            product_type=ProductType.PARSE,
            config={
                "server_url": "",  # Set via TELEOCR_SERVER_URL or override
            },
        )
    )

    # =========================================================================
    # Surya OCR 2 (datalab-to/surya-ocr-2, 650M VLM)
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="surya2_sdk",
            provider_name="surya2",
            product_type=ProductType.PARSE,
            config={
                "server_url": "",  # Set via SURYA2_SERVER_URL or override
            },
        )
    )

    # =========================================================================
    # Nemotron 3.5 Parse (nvidia/Nemotron-3.5-Parse, 0.63B RADIO + mBART)
    # Model repository's nemotron_parse triple pass (full page + detection +
    # Table/Chart crops, region union) on a vLLM backend. Markdown with HTML
    # tables + classed per-block layout boxes.
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="nemotron_parse_3_5_sdk",
            provider_name="nemotron_parse_3_5",
            product_type=ProductType.PARSE,
            config={
                "server_url": "",  # Set via NEMOTRON_PARSE_3_5_SERVER_URL or override
                "mode": "triple",
            },
        )
    )

    # =========================================================================
    # MiniCPM-OCR 1.0 (openbmb/MiniCPM-OCR-1.0, 1.3B SigLIP + Qwen3.5)
    # Official minicpmvocr SDK: PP-DocLayoutV3 regions recognized per label
    # (HTML tables, LaTeX formulas, charts to tables) on a vLLM backend with
    # DSpark speculative decoding. SDK Markdown plus classed region boxes.
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="minicpm_ocr_sdk",
            provider_name="minicpm_ocr",
            product_type=ProductType.PARSE,
            config={
                "server_url": "",  # Set via MINICPM_OCR_SERVER_URL or override
            },
        )
    )

    # =========================================================================
    # Databricks ai_parse_document
    # =========================================================================

    # Infinity-Parser2-Flash (infly/Infinity-Parser2-Flash, vLLM server)
    register_fn(
        PipelineSpec(
            pipeline_name="infinity_parser2_flash",
            provider_name="infinity_parser2",
            product_type=ProductType.PARSE,
            config={
                "model_name": "infly/Infinity-Parser2-Flash",
                "backend": "vllm-server",
                "task_type": "doc2json",
                "output_format": "json",
            },
        )
    )

    # Infinity-Parser2-Pro (infly/Infinity-Parser2-Pro, vLLM server)
    register_fn(
        PipelineSpec(
            pipeline_name="infinity_parser2_pro",
            provider_name="infinity_parser2",
            product_type=ProductType.PARSE,
            config={
                "model_name": "infly/Infinity-Parser2-Pro",
                "backend": "vllm-server",
                "task_type": "doc2json",
                "output_format": "json",
            },
        )
    )

    # Infinity-Parser2 Pro / Flash with figure deep parsing pinned on (ParseBench 2 leaderboard)
    for _inf2_name, _inf2_model in (("pro", "infly/Infinity-Parser2-Pro"), ("flash", "infly/Infinity-Parser2-Flash")):
        register_fn(
            PipelineSpec(
                pipeline_name=f"infinity_parser2_{_inf2_name}_deep",
                provider_name="infinity_parser2",
                product_type=ProductType.PARSE,
                config={
                    "model_name": _inf2_model,
                    "backend": "vllm-server",
                    "task_type": "doc2json",
                    "output_format": "json",
                    "deep_parsing_mode": True,
                },
            )
        )

    register_fn(
        PipelineSpec(
            pipeline_name="databricks_ai_parse",
            provider_name="databricks_ai_parse",
            product_type=ProductType.PARSE,
            config={
                "version": "2.0",
            },
        )
    )

    # =========================================================================
    # Mistral OCR Pipelines
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="mistral_ocr_4",
            provider_name="mistral_ocr",
            product_type=ProductType.PARSE,
            config={
                "model": "mistral-ocr-4-0",
                "include_blocks": True,
                "max_pages": 50,
            },
        )
    )

    # Annotation ("Document AI") mode: same /v1/ocr endpoint with
    # ``bbox_annotation_format`` so each figure's data is transcribed into the
    # markdown (charts -> data tables). Billed at $5/1000 annotated pages.
    # Annotation runs a vision pass per figure, so it is heavier and hits 429s
    # more readily than plain OCR — give it a larger Retry-After backoff budget
    # (the provider already honors the server's Retry-After header).
    register_fn(
        PipelineSpec(
            pipeline_name="mistral_ocr_4_annotation",
            provider_name="mistral_ocr",
            product_type=ProductType.PARSE,
            config={
                "model": "mistral-ocr-4-0",
                "include_blocks": True,
                "bbox_annotation": True,
                "max_pages": 50,
                "rate_limit_retries": 8,
                "rate_limit_base_wait": 2.0,
                "rate_limit_max_wait": 30.0,
            },
        )
    )

    # Mistral OCR 4.1 — same endpoint and list pricing as 4.0 ($4/1000 pages
    # plain OCR; Document AI rate for annotation).
    register_fn(
        PipelineSpec(
            pipeline_name="mistral_ocr_4_1",
            provider_name="mistral_ocr",
            product_type=ProductType.PARSE,
            config={
                "model": "mistral-ocr-4-1",
                "include_blocks": True,
                "max_pages": 50,
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="mistral_ocr_4_1_annotation",
            provider_name="mistral_ocr",
            product_type=ProductType.PARSE,
            config={
                "model": "mistral-ocr-4-1",
                "include_blocks": True,
                "bbox_annotation": True,
                "max_pages": 50,
                "rate_limit_retries": 8,
                "rate_limit_base_wait": 2.0,
                "rate_limit_max_wait": 30.0,
            },
        )
    )

    # =========================================================================
    # OpenInnovation Parser (oi-parser)
    # =========================================================================
    register_fn(
        PipelineSpec(
            pipeline_name="oi_parser",
            provider_name="oi_parser",
            product_type=ProductType.PARSE,
            # Endpoint resolves in the provider: OI_PARSER_BASE_URL env → the provider's
            # default public endpoint. Left unset here so the env override is honored
            # (matches the LlamaParse configurable-base-URL convention).
            config={},
        )
    )

    # =========================================================================
    # anyformat (hosted v3 API, one-node parse workflow per tier)
    # =========================================================================
    for tier in ("standard", "agentic", "lite", "flash"):
        register_fn(
            PipelineSpec(
                pipeline_name=f"anyformat_{tier}",
                provider_name="anyformat",
                product_type=ProductType.PARSE,
                config={"mode": tier},
                per_file_timeout=900.0,
            )
        )

    # =========================================================================
    # WeVisDoc 2B and 4B
    # =========================================================================

    register_fn(
        PipelineSpec(
            pipeline_name="wevisdoc_2b_vllm",
            provider_name="wevisdoc",
            product_type=ProductType.PARSE,
            config={
                "server_url": "",
                "server_url_env": "WEVISDOC_2B_SERVER_URL",
                "served_model_name": "wevisdoc-2b",
            },
        )
    )

    register_fn(
        PipelineSpec(
            pipeline_name="wevisdoc_4b_vllm",
            provider_name="wevisdoc",
            product_type=ProductType.PARSE,
            config={
                "server_url": "",
                "server_url_env": "WEVISDOC_4B_SERVER_URL",
                "served_model_name": "wevisdoc-4b",
            },
        )
    )

    # Nutrient DWS Data Extraction (hosted API), one pipeline per mode.
    # Credits per page: text 1.0, structure 1.5, understand 9.0, agentic 18.0.
    # `text` returns no spatial elements, so it scores no Visual Grounding.
    for _dws_mode, _dws_timeout in (
        ("text", 300),
        ("structure", 600),
        ("understand", 900),
        ("agentic", 1800),
    ):
        register_fn(
            PipelineSpec(
                pipeline_name=f"nutrient_dws_{_dws_mode}",
                provider_name="nutrient_dws",
                product_type=ProductType.PARSE,
                config={
                    "mode": _dws_mode,
                    "timeout_s": _dws_timeout,
                },
            )
        )

    # =========================================================================
    # Cohere Parse Pipelines
    # =========================================================================
    register_fn(
        PipelineSpec(
            pipeline_name="cohere_parse_v5",
            provider_name="cohere_parse",
            product_type=ProductType.PARSE,
            config={
                "model": "parse-v5.0",
                "max_pages": 50,
            },
        )
    )
