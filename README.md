# ParseBench

[![Website](https://img.shields.io/badge/Website-parsebench.ai-blue)](https://parsebench.ai)
[![arXiv](https://img.shields.io/badge/arXiv-2604.08538-b31b1b.svg)](https://arxiv.org/abs/2604.08538)
[![Dataset](https://img.shields.io/badge/HuggingFace-Dataset-yellow)](https://huggingface.co/datasets/llamaindex/ParseBench)
[![ParseBench 2](https://img.shields.io/badge/HuggingFace-ParseBench_2-orange)](https://huggingface.co/datasets/llamaindex/ParseBench-2)
[![Papers with Code: SOTA on ParseBench](https://paperswithcode.co/api/v1/papers/2604.08538/leaderboard-badge.svg?eval=32432&live=1)](https://paperswithcode.co/api/v1/papers/2604.08538/leaderboard-badge-link?eval=32432)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

> **New: [ParseBench 2](#parsebench-2)** — 4,317 test cases in six dimensions (now with forms), scored with
> severity-aware metrics. Run it with `parse-bench run <pipeline> --dataset parsebench-2`.

> **Related:** For schema-guided enterprise document extraction, see our companion benchmark [ExtractBench](https://github.com/run-llama/ExtractBench).

**ParseBench** is a benchmark for evaluating how well document parsing tools convert PDFs into structured output that AI agents can reliably act on. It tests whether parsed output preserves the structure and meaning needed for autonomous decisions — not just whether it looks similar to a reference text.

The original benchmark (ParseBench v1) covers ~2,000 human-verified pages from real enterprise documents (insurance, finance, government), organized around five capability dimensions, each targeting a failure mode that breaks production agent workflows. [ParseBench 2](#parsebench-2) extends it with more pages, a forms dimension and metrics that score each error using human-aligned severity classes.

<p align="center">
  <img src="docs/severity_scoring.png" alt="ParseBench overview: five capability dimensions" width="100%">
</p>

## ParseBench 2

[ParseBench 2](https://huggingface.co/datasets/llamaindex/ParseBench-2) combines broad coverage of real-world documents with metrics calibrated to how much each error matters:

- **Six dimensions.** Text, formatting, tables, charts, layout (visual grounding) and the new forms dimension, with 600 form pages.
- **Severity-aware scoring.** A page score is the lower of a content-recovery score and a severity cap, so recovering most of a page cannot hide a serious error — a changed number, a flipped negation, swapped table headers or a misread form value. Changes between supported formats that keep the same information cost nothing.
- **Calibrated against stated priorities.** The metrics are tuned against 330 controlled scenarios in six severity test suites, each with a target score drop (critical, major, minor or harmless), and check for over 140 error types.
- **4,317 page-level test cases from 2,645 documents.** The revised ParseBench v1 pages, with more complete answer keys (every chart has its full data table), plus targeted datasets of hard cases: complex table headers, financial, insurance and dense tables, headings, strikeout, underline and government forms.

One command downloads the dataset to `./data_parsebench-2`, runs a pipeline on every subset and writes the six dimension scores and the overall score to `output/parsebench-2/_score/<pipeline>/_next_score.json`:

```bash
uv run parse-bench run llamaparse_agentic --dataset parsebench-2

# Only some subsets; every subset that already has results is still scored
uv run parse-bench run llamaparse_agentic --dataset parsebench-2 --group charts,tables

# Check the download and see the case count of each subset
uv run parse-bench status --dataset parsebench-2
```

The overall score is the unweighted mean of the six dimensions. Within a dimension, page scores are averaged per dataset and the datasets are combined with fixed weights, so collecting more pages for one capability does not give it more influence:

| Dimension | Datasets (`--group` name) | Cases | Metric |
|---|---|---:|---|
| Text | `text` | 508 | `text_next` |
| Formatting | `text` (3/4), `headings` (1/8), `strikeout` (1/16), `underline` (1/16) | 508 + 353 | `formatting_v2` |
| Tables | `tables` (1/2), `complex_table_headers`, `financial_tables`, `insurance_filing_tables`, `dense_tables` (1/8 each) | 1,753 | `table_next` |
| Charts | `charts` | 568 | `chart_next` |
| Layout | `layout` | 535 | `layout_grounding_pass_rate` |
| Forms | `forms` (7/8), `fillable_forms` (1/8) | 600 | `forms_v2` |

To score outputs from your own parser, write them in the ParseBench results layout and run `parse-bench evaluation run <dir> --next=SUBSET=RESULTS_DIR::TEST_CASES_DIR,... --next_only` (`--next_only` skips the ParseBench v1 metrics, which the ParseBench 2 score does not use). ParseBench 2 scores are not comparable with ParseBench v1 scores.

### Leaderboard

<!-- LEADERBOARD-V2:START -->
_Top 10 by Overall score. For the full sortable, filterable leaderboard, see [parsebench.ai](https://parsebench.ai); for raw data, see [leaderboard-v2.csv](leaderboard-v2.csv)._

| Rank | Provider | Category | Overall | Text | Formatting | Tables | Charts | Visual Ground. | Forms | ¢ / Page |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | LlamaParse (Agentic Plus) | Document Parsers | 91.69 | 90.92 | 94.47 | 94.88 | 94.00 | 87.93 | 87.92 | 2.81¢ |
| 2 | LlamaParse (Agentic) | Document Parsers | 88.48 | 90.16 | 93.72 | 91.65 | 77.46 | 89.36 | 88.53 | 1.25¢ |
| 3 | Reducto (r-1) | Document Parsers | 87.82 | 88.88 | 92.69 | 91.08 | 78.65 | 89.94 | 85.69 | 1.00¢ |
| 4 | Claude Opus 5.5 | Vision Models | 87.55 | 92.95 | 89.40 | 94.23 | 74.24 | 89.17 | 85.29 | 6.49¢ |
| 5 | LlamaParse (Cost Effective) | Document Parsers | 86.63 | 88.35 | 93.28 | 89.01 | 73.14 | 87.81 | 88.15 | 0.38¢ |
| 6 | Gemini 4 argon (low) | Vision Models | 85.74 | 89.87 | 89.24 | 92.88 | 68.22 | 89.75 | 84.46 | 2.68¢ |
| 7 | OCRia-1 | Open Weight | 85.59 | 88.04 | 91.61 | 86.31 | 77.66 | 85.96 | 83.98 | — |
| 8 | Reducto | Document Parsers | 85.29 | 81.83 | 82.55 | 85.13 | 89.47 | 85.80 | 86.96 | 3.00¢ |
| 9 | Datalab (Accurate) | Document Parsers | 84.53 | 91.32 | 92.57 | 90.41 | 67.72 | 82.37 | 82.82 | 1.00¢ |
| 10 | Extend (Parse 2) | Document Parsers | 84.44 | 80.27 | 83.40 | 84.22 | 85.27 | 85.47 | 88.01 | 2.50¢ |
<!-- LEADERBOARD-V2:END -->

Verified rows are re-scored from their published outputs in [ParseBench-2-results](https://huggingface.co/datasets/llamaindex/ParseBench-2-results) whenever the scorers change (see [leaderboard/README.md](leaderboard/README.md)); rows marked † carry the scores reported in the ParseBench 2 paper until their outputs are published. Systems that do not score all six dimensions are not ranked. To add an open-weight model to the [Hugging Face leaderboard](https://huggingface.co/datasets/llamaindex/ParseBench-2), see [Submit Results to the Leaderboard](https://huggingface.co/datasets/llamaindex/ParseBench-2#submit-results-to-the-leaderboard).

## Leaderboard (ParseBench v1)

<!-- LEADERBOARD:START -->
_Top 10 by Overall score. For the full sortable, filterable leaderboard, see [parsebench.ai](https://parsebench.ai); for raw data, see [leaderboard.csv](leaderboard.csv)._

| Rank | Provider | Category | Overall | Tables | Charts | Content Faith. | Sem. Format. | Visual Ground. | ¢ / Page |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | LlamaParse Agentic Plus | LlamaParse | 86.69 | 93.27 | 92.19 | 89.74 | 82.84 | 75.43 | 5.62¢ |
| 2 | OCRia-1 | VLM - Open Weight | 84.65 | 91.80 | 82.47 | 90.27 | 85.50 | 73.23 | — |
| 3 | LlamaParse Agentic | LlamaParse | 82.83 | 90.90 | 81.20 | 87.84 | 84.81 | 69.42 | 1.25¢ |
| 4 | Pulse Ultra 2 † | Commercial - Startup APIs | 81.60 | 90.35 | 89.70 | 87.63 | 73.97 | 66.35 | 1.50¢ |
| 5 | Upstage Document Parse 2 (Enhanced) | VLM - Proprietary | 80.64 | 89.48 | 77.50 | 87.68 | 76.68 | 71.84 | 3.00¢ |
| 6 | anyformat (Standard) | Commercial - Startup APIs | 80.05 | 86.84 | 85.01 | 86.39 | 79.25 | 62.74 | 4.30¢ |
| 7 | KDL-Frontier-Parser-nano-v2 | VLM - Open Weight | 79.03 | 86.19 | 69.14 | 87.59 | 76.91 | 75.33 | — |
| 8 | Anthropic Opus 5.5 (Effort High) | VLM - Proprietary | 78.80 | 94.26 | 70.89 | 91.25 | 77.06 | 60.56 | 6.13¢ |
| 9 | oi-parser † | Commercial - Startup APIs | 78.30 | 92.62 | 78.28 | 86.17 | 66.88 | 67.53 | — |
| 10 | Anthropic Fable 5.1 | VLM - Proprietary | 77.81 | 91.53 | 66.93 | 90.77 | 76.02 | 63.81 | 16.05¢ |

† Unverified: no published outputs in [ParseBench-results](https://huggingface.co/datasets/llamaindex/ParseBench-results); scores as submitted.
<!-- LEADERBOARD:END -->

**Inclusion criteria:**
1. The model or API needs to be publicly accessible, either via open weights or a self-serve API that any user can sign up for.
2. The benchmark run needs to finish within a reasonable time (roughly single-digit hours).
3. We can adjust concurrency based on the provider's recommended settings, but providers should not require custom framework changes, so the evaluation stays fair across models.
4. The row's per-document outputs are published to [ParseBench-results](https://huggingface.co/datasets/llamaindex/ParseBench-results). Published rows are re-scored automatically whenever the harness changes; see [leaderboard/README.md](leaderboard/README.md).

## Quick Start

**Prerequisites:** Create a `.env` file with the API key for the parsing tool you want to evaluate (see [Configuration](#configuration) for details).

```bash
# Install from PyPI (pick the extras for the providers you want to run)
pip install "parse-bench[runners]"          # every provider SDK
pip install "parse-bench[llamaparse]"       # or just one, e.g. llamaparse / openai / anthropic / google

# Or, from a checkout of this repo
uv sync --extra runners

# Optional: add the `fast` extra for a JIT-accelerated TEDS table metric (numba).
# Scores are identical to the default path — just faster on large tables.
pip install "parse-bench[runners,fast]"

# Quick test run (small dataset, 3 files per category — good for trying things out)
# (drop the `uv run` prefix if you installed from PyPI)
uv run parse-bench run llamaparse_agentic --test

# Full benchmark run (replace llamaparse_agentic with any pipeline name, see "Available Pipelines" below)
uv run parse-bench run llamaparse_agentic

# ParseBench 2: all 13 subsets, scored into six dimensions and an overall score
uv run parse-bench run llamaparse_agentic --dataset parsebench-2

# View interactive reports in your browser
uv run parse-bench serve llamaparse_agentic
```

## Available Pipelines

A **pipeline** is a document parsing tool or configuration that you want to evaluate. There are 180+ pipelines available -- see [docs/pipelines.md](docs/pipelines.md) for the full list, or run `uv run parse-bench pipelines`. To add your own providers, pipelines, products or rule types from another package, see [docs/extending.md](docs/extending.md).

<details>
<summary><strong>Paper baselines (21 pipelines)</strong></summary>

| Pipeline name | Name in paper |
|---------------|---------------|
| `llamaparse_agentic` | LlamaParse Agentic |
| `llamaparse_cost_effective` | LlamaParse Cost Effective |
| `openai_gpt5_mini_reasoning_medium_parse_with_layout_file` | OpenAI GPT-5 Mini (Reasoning Medium) |
| `openai_gpt5_mini_reasoning_minimal_parse_with_layout_file` | OpenAI GPT-5 Mini (Reasoning Minimal) |
| `openai_gpt_5_4_parse_with_layout_file` | OpenAI GPT-5.4 |
| `anthropic_haiku_parse_with_layout_file` | Anthropic Haiku 4.5 (Disable Thinking) |
| `anthropic_haiku_thinking_parse_with_layout_file` | Anthropic Haiku 4.5 (Thinking) |
| `anthropic_opus_4_6_parse_with_layout_file` | Anthropic Opus 4.6 |
| `google_gemini_3_flash_thinking_minimal_parse_with_layout_file` | Google Gemini 3 Flash (Thinking Minimal) |
| `google_gemini_3_flash_thinking_high_parse_with_layout_file` | Google Gemini 3 Flash (Thinking High) |
| `google_gemini_3_1_pro_parse_with_layout_file` | Google Gemini 3.1 Pro |
| `azure_di_layout` | Azure Document Intelligence |
| `aws_textract` | AWS Textract |
| `google_docai_layout` | Google Cloud Document AI |
| `reducto` | Reducto |
| `reducto_agentic` | Reducto (Agentic) |
| `extend_parse` | Extend |
| `landingai_parse` | LandingAI |
| `qwen3_5_4b_vllm_parse` | Qwen 3 VL |
| `dots_ocr_1_5_parse` | Dots OCR 1.5 |
| `docling_parse` | Docling |

</details>

## Dataset (ParseBench v1)

Hosted on HuggingFace: [`llamaindex/ParseBench`](https://huggingface.co/datasets/llamaindex/ParseBench)

The dataset is stratified into five capability dimensions, each with its own ground-truth format and evaluation metric:

| Dimension | File(s) | Metric | Pages | Docs | Rules |
|-----------|---------|--------|------:|-----:|------:|
| **Tables** | `table.jsonl` | GTRM (GriTS + TableRecordMatch) | 503 | 284 | --- |
| **Charts** | `chart.jsonl` | ChartDataPointMatch | 568 | 99 | 4,864 |
| **Content Faithfulness** | `text_content.jsonl` | Content Faithfulness Score | 506 | 506 | 141,322 |
| **Semantic Formatting** | `text_formatting.jsonl` | Semantic Formatting Score | 476 | 476 | 5,997 |
| **Visual Grounding** | `layout.jsonl` | Element Pass Rate | 500 | 321 | 16,325 |
| **Total (unique)** | | | **2,078** | **1,211** | **169,011** |

Content Faithfulness and Semantic Formatting share the same 507 underlying text documents, evaluated with different rule sets. Totals reflect unique pages and documents. Tables uses a continuous metric (no discrete rules).

**What each dimension tests and why it matters for agents:**

- **Tables** — Structural fidelity of merged cells and hierarchical headers. A misaligned header means the agent reads the wrong column when looking up a value.
- **Charts** — Exact data point extraction with correct series and axis labels from bar, line, pie, and compound charts. Most parsers return raw text instead of structured data, leaving agents unable to extract precise values.
- **Content Faithfulness** — Omissions, hallucinations, and reading-order violations. If the agent's context is incomplete or contains fabricated content, every downstream decision is compromised.
- **Semantic Formatting** — Preservation of formatting that carries meaning: strikethrough (marks superseded content), superscript/subscript (footnotes, formulas), bold (defined terms, key values), and title hierarchy. A strikethrough price is not the current price. Italic, underline, and mark/highlight are evaluated as rule-level metrics but intentionally excluded from the headline Semantic Formatting score.
- **Visual Grounding** — Tracing every extracted element back to its source location on the page. Required for auditability in regulated workflows where every value must be traceable.

The dataset is automatically downloaded when you run a pipeline. To manage it manually:

```bash
# Download the full dataset
uv run parse-bench download

# Download a small test dataset (3 files per category, good for trying things out)
uv run parse-bench download --test

# Check whether the dataset has been downloaded and show summary statistics
uv run parse-bench status
```

### Repetition tests

`repetition_overshoot` is a built-in rule that fails an output repeating anything (a dot leader, a unit, a token, a
line, a table row, a whole table) more than the page holds. Restyling, splitting, merging or dropping a repetition
never fails; only overshoot does. An empty answer fails too.

```bash
# Write a repetition test next to each PDF, budgeted from its text layer, then run it
uv run parse-bench repetition make ./my_docs
uv run parse-bench run <pipeline_name> --input_dir ./my_docs

# Run any HuggingFace dataset in the ParseBench layout (downloads to ./data/<name> on first run)
uv run parse-bench run <pipeline_name> --dataset org/name
```

See [docs/repetition-overshoot.md](docs/repetition-overshoot.md) for the rule and its budgets.

## Usage

### Running the Benchmark

The `run` command runs inference (calls the parsing tool), evaluates the results against ground truth, and generates reports:

```bash
# Evaluate a parsing tool on all five dimensions
uv run parse-bench run <pipeline_name>

# Evaluate on a single dimension only (e.g., chart, table, layout, text_content, text_formatting)
uv run parse-bench run <pipeline_name> --group chart

# Skip calling the parsing tool — just re-evaluate existing results
uv run parse-bench run <pipeline_name> --skip_inference

# Control how many pages are processed in parallel
uv run parse-bench run <pipeline_name> --max_concurrent 10

# Run on the small test dataset only (3 files per category, good for trying things out)
uv run parse-bench run <pipeline_name> --test
```

When running all dimensions, the benchmark produces:
- Per-dimension detailed HTML reports with drill-down per test case
- An aggregation dashboard showing all dimensions side-by-side
- A leaderboard comparing all evaluated tools in the output directory
- CSV, Markdown, and JSON exports per dimension

### Viewing & Comparing Results

```bash
# View reports in your browser (needed because browsers block PDF rendering from file:// URLs)
uv run parse-bench serve <pipeline_name>

# Compare two parsing tools side-by-side
uv run parse-bench compare <pipeline_a> <pipeline_b>

# Generate a leaderboard across all evaluated tools
uv run parse-bench leaderboard

# Leaderboard for specific tools only
uv run parse-bench leaderboard llamaparse_agentic llamaparse_cost_effective
```

<details>
<summary><strong>Advanced Subcommands</strong></summary>

For fine-grained control over individual steps:

```bash
# Run inference only (call the parsing tool, don't evaluate)
uv run parse-bench inference run <pipeline_name>

# Run evaluation only (on existing inference results)
uv run parse-bench evaluation run --output_dir ./output/<pipeline_name>

# Generate detailed HTML report from evaluation results
uv run parse-bench analysis generate_report --evaluation_dir ./output/<pipeline_name>

# Regenerate the aggregation dashboard
uv run parse-bench analysis generate_dashboard --evaluation_dir ./output/<pipeline_name>
```

</details>

<details>
<summary><strong>Evaluating Your Own Tool</strong></summary>

To add a new parsing tool to ParseBench, use [Claude Code](https://claude.ai/code):

```bash
/integrate-pipeline <name> <API docs or SDK link>
```

This creates the provider, registers the pipeline, and updates docs. The skill definition lives in [`.claude/commands/integrate-pipeline.md`](.claude/commands/integrate-pipeline.md) and can be adapted for other AI coding agents.

</details>

## Configuration

### API Keys

Each pipeline calls a specific parsing tool's API. You only need the API key for the tool you want to evaluate — add it to a `.env` file at the project root:

```bash
# Only add the keys you need. For example, to evaluate LlamaParse:
LLAMA_CLOUD_API_KEY=...

# Optional: point LlamaParse at a custom API base URL,
# e.g. http://localhost:8000. Takes precedence over staging/EU/prod selection.
LLAMA_CLOUD_BASE_URL=...

# To evaluate OpenAI-based pipelines:
OPENAI_API_KEY=...

# To evaluate Anthropic-based pipelines:
ANTHROPIC_API_KEY=...

# To evaluate Google-based pipelines:
GOOGLE_API_KEY=...
```

By default ParseBench does **not** use LLM-as-a-judge — all evaluation is deterministic and rule-based, and API keys are only used to call the parsing tool being evaluated. (An opt-in chart normalization mode exists but is off by default — see [`LLAMACLOUD_BENCH_LLM_NORMALIZATION`](#environment-variables).)

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `PARSEBENCH_FAST_TEDS` | `1` | Fast Zhang-Shasha TEDS table metric (uses the `numba` JIT when the [`fast` extra](#quick-start) is installed, otherwise an exact pure-Python fallback). Set to `0` to force the original APTED implementation — scores are identical either way, so this is only needed for debugging or benchmarking. |
| `LLAMACLOUD_BENCH_LLM_NORMALIZATION` | `off` | Set to `judge` to opt into LLM-as-judge chart normalization (non-deterministic, needs `ANTHROPIC_API_KEY`). |

### CLI Reference

| Command | Description |
|---------|-------------|
| `parse-bench run` | Evaluate a parsing tool end-to-end (inference + evaluation + reports) |
| `parse-bench download` | Download the benchmark dataset from HuggingFace |
| `parse-bench status` | Check whether the dataset has been downloaded |
| `parse-bench pipelines` | List all available parsing tools / pipeline configurations |
| `parse-bench compare` | Compare results from two parsing tools side-by-side |
| `parse-bench leaderboard` | Generate a leaderboard across all evaluated tools |
| `parse-bench rescore` | Apply an exported Metric Lab policy JSON to saved evaluations |
| `parse-bench serve` | View HTML reports in your browser (with PDF rendering support) |
| `parse-bench version` | Print the installed `parse-bench` version |

Advanced subcommands: `inference`, `evaluation`, `analysis`, `pipeline`, `data`, `repetition`

<details>
<summary><strong>Output Structure</strong></summary>

```
output/
├── _leaderboard.html                       # Cross-pipeline leaderboard
└── <pipeline_name>/
    ├── chart/
    │   ├── *.result.json                    # Inference results
    │   ├── _evaluation_report.json          # Evaluation summary
    │   ├── _evaluation_report_detailed.html # Interactive detailed report
    │   ├── _evaluation_results.csv          # Per-example CSV
    │   └── _evaluation_report.md            # Markdown summary
    ├── layout/   (same structure)
    ├── table/    (same structure)
    ├── text_content/   (same structure)
    ├── text_formatting/ (same structure)
    ├── _evaluation_report_dashboard.html    # Aggregation dashboard
    └── _metadata.json                       # Run metadata
```

</details>

<details>
<summary><strong>Project Structure</strong></summary>

```
src/parse_bench/
├── cli.py                           # Fire CLI entry point
├── pipeline/cli.py                  # End-to-end pipeline orchestration
├── data/
│   ├── download.py                  # HuggingFace dataset download
│   └── cli.py                       # Data management CLI
├── inference/
│   ├── runner.py                    # Batch inference with concurrency
│   ├── pipelines/                   # Pipeline registry (parse, extract, layout)
│   └── providers/                   # Provider implementations per product type
├── evaluation/
│   ├── runner.py                    # Parallel evaluation
│   ├── evaluators/                  # Product-specific evaluators (parse, extract, layout)
│   ├── metrics/                     # Metric implementations (TEDS, GriTS, rules, IoU)
│   └── reports/                     # CSV, HTML, markdown export
├── analysis/
│   ├── aggregation_report.py        # Multi-category dashboard
│   ├── detailed_report.py           # Interactive per-category HTML report
│   ├── comparison.py                # Pipeline comparison
│   └── comparison_report.py         # Comparison HTML report
├── test_cases/
│   ├── loader.py                    # Load test cases (JSONL or sidecar .test.json)
│   └── schema.py                    # TestCase types (Parse, Extract, LayoutDetection)
└── schemas/
    ├── pipeline_io.py               # InferenceRequest, InferenceResult
    ├── evaluation.py                # EvaluationResult, EvaluationSummary
    └── product.py                   # ProductType enum (PARSE, EXTRACT, LAYOUT_DETECTION)
```

</details>

## Citation

```bibtex
@misc{zhang2026parsebench,
  title={ParseBench: A Document Parsing Benchmark for AI Agents},
  author={Boyang Zhang and Sebastián G. Acosta and Preston Carlson and Sacha Bron and Pierre-Loïc Doulcet and Daniel B. Ospina and Simon Suo},
  year={2026},
  eprint={2604.08538},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2604.08538},
}
```

## Links

- **Paper**: [arXiv:2604.08538](https://arxiv.org/abs/2604.08538)
- **HuggingFace Dataset**: [llamaindex/ParseBench](https://huggingface.co/datasets/llamaindex/ParseBench)
- **ParseBench 2 Dataset**: [llamaindex/ParseBench-2](https://huggingface.co/datasets/llamaindex/ParseBench-2)
- **Code**: [run-llama/ParseBench](https://github.com/run-llama/ParseBench)
- **ExtractBench**: [run-llama/ExtractBench](https://github.com/run-llama/ExtractBench) - A Benchmark for Schema-Guided Enterprise Document Extraction



### Rescore with a Metric Lab policy

Set your weights and error classes in [Metric Lab](https://www.parsebench.ai/lab/index.html),
then click **Export policy JSON**. Use the downloaded file with saved evaluation results:

```bash
# Generate extended scores and retain the counts needed for later policy changes.
parse-bench evaluation run ./output/parser --next=text --next_only
parse-bench rescore ./output/parser --policy parsebench-policy.json --next=text

# Combine separately evaluated subsets using the same mapping as evaluation.
parse-bench rescore ./output/parser --policy parsebench-policy.json \
  --next='text=text-results,tables=table-results,charts=chart-results'
```

`rescore` reads `_evaluation_report.json` in each directory and writes `_policy_score.json`.
Use `--report_dir` to choose its destination. The output contains the policy, per-page scores,
dimension scores and overall score, all on a 0–1 scale. Original evaluation reports stay unchanged.
It makes no inference requests. Missing dimensions with positive weights leave the overall score
unavailable; dimensions weighted zero are excluded.

The versioned JSON includes severity weights, dimension weights, scaling constants and error classes.
Older reports without exact counts must be regenerated with `evaluation run --next --next_only`
using saved parser outputs. The CLI preserves exact mixed-severity counts and per-chart omission
limits, so custom scores can differ from Metric Lab's legacy data where those details were estimated.
