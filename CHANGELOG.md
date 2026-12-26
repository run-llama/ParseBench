# Changelog

All notable changes to `parse-bench` are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [2.4.0] - 2026-12-24

### Scoring
- Forms scores can change on saved predictions. Rescore all systems with the same package and dataset versions. [ParseBench 2 v2.19](https://huggingface.co/datasets/llamaindex/ParseBench-2/tree/v2.19) separately corrects the annotations on 269 Forms pages and one Fillable Forms page. The scoring weights are unchanged.
- Use [printed field locations](docs/forms-field-locations.md), section numbers and row and column spans to distinguish repeated fields. A numbered question above a table can identify a row. Explicit blanks preserve position when a row becomes a list.
- Keep marks with their own question, rating column and option. Distinguish an explicit empty text field from an unchecked box. Check conflicting copies of selections, dates and signatures.
- Separate printed examples, column numbers, cents and units from entered amounts. Use printed date masks to resolve day and month order. Preserve punctuation in email addresses and required leading zeros in identifiers.
- Match tax periods, line codes and amounts in adjacent columns. Thanks to @ndenStanford for the examples and fixes adapted from [#409](https://github.com/run-llama/ParseBench/pull/409).
- Decode numeric and named HTML entities in table cells in a single pass so equivalent spellings preserve the same literal text.
- Read numerical QA answers such as `.75` and `-.25` as decimals when the leading zero is omitted.

### Evaluation
- Load ParseBench 2 predictions in evaluation workers to limit memory use while pages wait in the queue.

## [2.3.0] - 2026-12-18

### Scoring
- Forms scores can change on existing predictions. Rescore saved Markdown with the same CLI and dataset versions for every system. Dataset v2.14 also corrects Forms annotations. The scoring weights are unchanged.
- A standalone uppercase X can select an exact declaration of six or more tokens. In tables, it must start the first populated cell or match the ordered options of one question. A truncated row requires at least two matching preceding options. An X alone in a mapped, unmerged checkbox cell also counts as selected.
- In a headerless matrix, an explicit `[printed row, Column N of M, field label]` path can identify the answer by position. A unique matching row and its logical width identify the cell. For an explicitly annotated unit, the scorer also handles split currency columns, a merged first amount, transposed columns and flattened unit-delimited lists.
- Sparse Forms references can provide printed field locations through `metadata.field_locations`, keyed by rule ID. They distinguish repeated questions, numbered options, unit-type groups and table columns. A missing mark in a resolved section cannot receive credit from a neighboring section.
- Forms now reads circled crosses and typeset box marks beside Male and Female. It pairs two isolated marks with their Yes/No or Ja/Nein captions in order, distinguishes a repeated three-option heading from the marked list, and lets an option introduce its own text field.
- For rules with a dotted row number and a Yes/No or Ja/Nein column, the scorer reads a single explicit mark at the matching row and column. It also distinguishes a printed line number from an amount after empty cells and separates example marks in instructions from the answer.

### Changed
- Anthropic provider: dropped the `claude-sonnet-4-5` pricing row (Sonnet 4.5 was retired on the Anthropic API; use Sonnet 4.6). `claude-sonnet-4-5*` ids still price at $3/$15 via the `claude-sonnet-4` row.

## [2.2.4] - 2026-11-27

### Scoring
- Forms: with the page's printed text (`metadata.printed_text`, added to every Forms page in dataset v2.11), a field answer made only of printed form text (an instruction, a caption, an input mask) is not charged as a claimed value. Every word must be on the page and none may be a word of any expected value. In a blank field it is printed text in a blank field (minor) rather than an invented value (critical). Where a value is due it is a lost value (major) rather than a wrong value (critical). Without the page text, verdicts are unchanged. On the v2.11 Forms pages this raises every pipeline's forms score by 1.2–2.9 points (fillable_forms 0.4–1.8). Rescore saved outputs with the same dataset to compare.
- Forms: a field whose best copy states no value while another copy states a wrong one is charged that wrong value once, not as a lost value plus a contradicting copy.

## [2.2.3] - 2026-11-26

### Scoring
- Text: page text an output writes inside image alt text is matched when the page prints the line more than once and the body has fewer copies than the reference (a line under a logo that the first paragraph repeats was read as a repeat of the body and reported omitted). When alt text holds an unbroken copy of page text with description around it and no number or identifier outside the copy, only the copy is read as text. This can change existing text scores; rescore saved outputs with the same dataset to compare.
- Text: redaction markers read the same whatever their spelling. `[REDACTED]`, `[redacted]`, `[censored]`, `[redaction]`, `[blacked out]` and a bar drawn as a run of `█` all read as `[REDACTED]`; `[illegible]` and a marker left out are still charged, as a wrong or missing word: an upper-case `[REDACTED]` in a reference no longer makes another marker in its place a changed name (critical) per redaction. This can change existing text scores on pages with redactions; rescore saved outputs with the same dataset to compare.

## [2.2.2] - 2026-11-24

### Scoring
- Text: separate explicitly quoted lettering from surrounding image-alt narration when recovering printed text. Preserve errors inside the quotation and its adjacent parenthetical citation. This can change existing text scores; rescore saved outputs with the same dataset to compare.

## [2.2.1] - 2026-11-23

### Scoring
- Charts: accept explicit per-point relative and absolute tolerances in GT; annotations without overrides keep existing scoring. Overrides remain attached to their points when color groups are merged.

## [2.2.0] - 2026-11-22

### Scoring
- Layout: block HTML returned as element text by vendor adapters (Datalab, Chandra) is reduced to plain text before
  word matching; tags and attributes (`<p block-type="Text">`) were counted as words. Only lowercase HTML tags are
  stripped (inline tags without a space, block tags as a space; `<sub>` / `<sup>` kept for the metric), so template
  placeholders such as `<PL Number>` and XML samples in document text are unchanged. Re-scoring the published
  ParseBench-2 outputs raises layout for `datalab_accurate` (73.3 -> 82.4) and `chandra2_vllm` (72.4 -> 80.6); every
  other published system moves by at most 0.02.
- LiteParse: `merged_table` (learned-table), `page_header` and `page_footer` blocks now reach the layout metric
  (they were dropped).

### Providers
- `indra`: Indra (`indra-ocr`) run locally through its CLI (`INDRA_OCR_BIN`); pipeline `indra`.
- `marker`: Marker (`marker-pdf`) run locally (`MARKER_PYTHON`), as opposed to Datalab's hosted API; pipeline
  `marker_fast`.
- `liteparse`: `ocr_backend` and `keep_headers_footers` options; pipelines `liteparse_tesseract` and
  `liteparse_ocria_nano` (LiteParse with its OCRia-nano-1 models, `lit models pull ocria-nano`).
- New optional dependency group `indra` (Pillow, for image inputs).

## [2.1.3] - 2026-11-19

### Scoring
- Forms accepts an explicitly annotated `printed_value_prefix` alone in an otherwise blank field
  (for example the preprinted `DE` in a blank IBAN). Omission or spaced character boxes are accepted;
  additional digits or other entered content still fail. Unannotated fields and the existing external
  subtraction-operator behavior are unchanged. This opt-in support is required by the v2.07 dataset candidate.

## [2.1.2] - 2026-11-18

### Scoring
- Text/TAL scores complete Mermaid `flowchart` / `graph` blocks by their visible node, group and edge
  labels. Directives, internal IDs and repeated edge references no longer count as document text.
  Incorrect, missing and additional labels remain scored. Unsupported, malformed and unclosed blocks
  retain their previous treatment; ordinary code blocks are unchanged. This can move existing Text
  scores on Mermaid outputs; compare runs using the same scorer version. No GT migration is required.
- Resolve explicitly labelled flowchart nodes declared after an edge reference when their IDs contain
  underscores, keeping the identifier out of the visible label.

## [2.1.1] - 2026-11-18

### Scoring
- Form rules support a source-verified `printed_value_prefix` for a subtraction operator outside an
  unsigned answer box. This is opt-in; unannotated and entered negative signs remain significant.
- Form matching handles split caption hints, explicitly numbered two-row field grids and date-header
  tiers without skipping blank answer rows. Unambiguous OCR/LaTeX checkbox marks retain option ownership.
  Printed instructions before a currency-marked answer and numbered blank-slot markers stay outside values.
- Preserve numeric signs in form values through token extraction and printed-frame normalization.
  Wrong explicit signs now fail; telephone-code parentheses, identifier hyphens and Markdown list markers
  retain their formatting meaning. Digit-box amounts retain their first digit. Numeric parentheses
  are accepted as an unsigned printed frame or an accounting negative; explicit minus remains significant.
- Form rule references normalize explicit question/option checkbox labels, tolerate split printed IDs
  such as `14 a` versus `14a`, and resolve unambiguous numbered table rows against their column captions,
  including shared Yes/No checkbox headers. Unique captions can match without a section prefix;
  uniquely owned `caption: value` fields can recover from GT ordering differences.
  These fixes can move existing Forms scores; compare saved outputs with the same scorer version.
  Table matching uses captions and row IDs, not expected values; swapped values remain errors.
  Repeated inline headers and relocated bracketed field codes preserve answer boundaries;
  ambiguous side-by-side header groups retain contextual matching. Indexed checkbox rows,
  inherited section headings and explicit numbered subfields preserve local ownership. Reordered
  possessive parent sections and mixed Yes/No question labels retain their own answers. Printed
  field codes and date-format header hints no longer become entered values in the audited cases.
- A layout page the provider returned no layout for scores 0 instead of being left out of the average, as a document
  with no layout at all already did; a provider that skips hard pages no longer scores above one that attempts them.
  The leaderboard re-score now re-scores those dimensions instead of keeping their old value. Two scorer crashes that
  left pages out are fixed: layout labels outside the 11 core classes (`Code`, `Document Index`, ...) map to their core
  class in every `parse_with_layout` adapter, and the TEDS, header-accuracy and structural-consistency table metrics
  read a malformed `colspan`/`rowspan` as HTML does (GriTS and TRM already count such a table as unparseable). On the
  ParseBench leaderboard this moves GLM-5.3 Flash Grounding -0.44, PyMuPDF4LLM -0.25, Anthropic Haiku 5.5 -0.04,
  Infinity-Parser2-Flash Tables -0.16 and Qianfan-OCR -0.14; ParseBench 2 already scored such pages and is unchanged.

## [2.1.0] - 2026-11-17

### Scoring
- Opt-in word-height outward layout tolerance (`bbox_tolerance`, `outward-word-height-10-v1`). Annotated datasets can allow up to 10% of letter height outside each edge, capped by neighbors. Existing datasets retain their scores; localization, attribution, grouping and extra-box penalties are unchanged. Box-only, table and rotated regions retain legacy tightness. See `docs/layout-outward-tolerance.md` for dataset preparation and compatibility.

## [2.0.4] - 2026-11-16

### Fixed
- Associate complete checkbox option groups with their GT questions, including reordered questions and clear table marker/label pairs; preserve existing behavior when ownership is ambiguous.
- Read local printed-ID values after instructions without confusing inline subfields with amount columns, skipping empty answer cells, or splitting currency amounts.
- Preserve exact parenthesized caption suffixes and support values above explicit footer captions; avoid mistaking row descriptions for table headers.
- Reuse identical caption-matching windows and avoid unnecessary field-line regex work on pathological repeated output.

- Missing layout-only outputs count as zero in extended layout averages, matching the product type used by
  successful evaluations. Failed or timed-out pool workers retain identifiable failure rows in evaluation reports,
  so downstream coverage checks can identify them. Infrastructure failures remain excluded from zero-padding.
- `chart_next` skips empty HTML rows when combining per-series tables. An empty `<tr></tr>` no longer aborts
  extended scoring for the document.
- Evaluation's pipeline-name filter matches the exact name stored in each result. Similarly named pipelines
  and matching ancestor directories no longer contaminate a selected pipeline's metrics; renamed or flat result
  directories remain filterable using their saved `pipeline_name` rather than the renamed directory name.

### Added
- Explicit `metadata.forms.reference_scope: mapped_fields_only` support for partial native form trees; only extra-field detection is disabled.
- Reviewed v2.03 GT compatibility notes and all-parser sanity-check results: 32,993 saved form outputs across 55 parsers, with coverage gaps and remaining limitations recorded. Blank-field policy remains label required, empty marker optional.

## [2.0.3] - 2026-11-16

### Fixed
- Add opt-in `section_matching: nested-v1` for header/footer rules; nested formatting and pagination tags no longer cause false failures. Unflagged rules retain legacy behavior.
- Add dataset metadata `sub_page_handling: transparent-v1` to ignore GT-only `<sub_page>` containers in text and formatting scoring while retaining their content. Required by dataset v2.02; old datasets retain their existing behavior.
- Bound oversized form-scoring inputs to avoid excessive matching work.

### Added
- Replay saved evaluations with Metric Lab scoring policies and retain reclassifiable form-coverage events.
- Add provider configurations and published results for additional OCR pipelines, including Falcon-OCR and TeleOCR.

## [2.0.2] - 2026-11-14

### Added
- ParseBench 2 leaderboard accountability, as for ParseBench v1: `leaderboard/results-v2.yaml` ties every
  `leaderboard-v2.csv` row to its published outputs in `llamaindex/ParseBench-2-results`, `leaderboard-v2.csv` gains a
  `Verified` column (unverified rows are marked † in the README), and the leaderboard scripts take `--board v2`.
  A verified row is re-scored over all 13 subsets with `evaluation run --next ... --next_only`. The verification and
  daily re-score workflows cover both leaderboards. All 44 rows are verified.
- Optional `run_dates` on results-map rows: when the published outputs were produced, from the records'
  `started_at`/`completed_at`. Filled for every ParseBench 2 row.
- The remaining ParseBench 2 leaderboard pipelines, under their leaderboard names, so their published outputs replay
  with the provider's layout adapter: `anthropic_{opus,haiku}_5_5_parse_with_layout`,
  `openai_gpt_5_6_{terra,luna}_reasoning_low_parse_with_layout`, `openai_gpt_6_luna_reasoning_low_parse_with_layout`,
  `gemini_4_argon_thinking_low_parse_with_layout_file`, `muse_ember_1_0_reasoning_low_parse_with_layout_file`,
  `lightonocr3_{4b,0_8b}_vllm` and `infinity_parser2_{pro,flash}_deep`; also `lightonocr3_1b_vllm` (ParseBench
  leaderboard).
- `meta` parse provider for Meta Muse models (OpenAI-compatible Responses API, `META_API_KEY`), with a `meta` layout
  adapter.
- `lightonocr3` parse provider: the `lightonocr-3` grounding request with labels mapped through the shared layout
  label map, with a `lightonocr3` layout adapter. Each model size reads its own server URL variable
  (`LIGHTONOCR_3_4B_SERVER_URL`, `LIGHTONOCR_3_1B_SERVER_URL`, `LIGHTONOCR_3_0_8B_SERVER_URL`).
- Anthropic provider: `image_resolution` (`"high"` pre-resizes pixel-frame pages to the 2576 px / 4784 token tier)
  and `layout_bbox_space: "pixels"` (`parse_with_layout`: asks for bboxes in pixels of the uploaded image, stating its
  exact size in the prompt).
- Gemini 4 Argon pricing in the Google provider.

### Scoring
- Layout adapters for the `mineru2605pro` and `mistral_ocr` providers. Their results fell back to the LlamaParse
  adapter, which re-scaled MinerU2.5-Pro's normalized boxes to the page corner (ParseBench 2 visual grounding 75.81
  instead of 82.23) and read Mistral OCR's blocks slightly differently (81.86 instead of 81.82).
- The ParseBench leaderboard's LightOnOCR-3 rows (`lightonocr3_{4b,1b,0_8b}_vllm`) are scored with the new
  `lightonocr3` layout adapter instead of the LlamaParse fallback. The adapter collapses labels outside the 11 core
  classes (`Code`, `Document Index`, `Key-Value Region`) to their core class instead of failing the page.
- `text_next` and `formatting_v2` read an escaped dollar sign (`\$`) as a literal `$`, never as a math delimiter, so
  escaping currency in Markdown no longer costs points. Real maths (`$x^2$`, `$$…$$`, `\(…\)`, `\[…\]`) reads as
  before. ParseBench 2 Text: MinerU2.5-Pro +0.29, LightOnOCR-3 0.8B +0.28, LightOnOCR-3 4B +0.26, Claude Opus 5.5
  +0.02, Qwen3.8 27B -0.01; no Formatting change on the 11 systems most affected.
- `table_next` reads Markdown pipe-table cells like HTML cells: escaped pipes (`\|`) stay inside the cell, backslash
  escapes and entities are decoded, and inline tags are stripped. A Markdown table now scores the same as the equivalent
  HTML table. ParseBench 2 Tables: Nemotron Parse 3.5 +0.10, Qwen3.8 27B +0.02; no other change on the 11 systems
  most affected.

### Fixed
- `scripts/leaderboard/rescore.py` resolves `--gt-cache` to an absolute path. The workflows pass a relative one,
  which `evaluation run --next` resolved against the results folder, so every ParseBench 2 subset came back
  "not evaluated" and no v2 row could be verified or re-scored in CI.

## [2.0.1] - 2026-11-12

### Added
- `leaderboard-v2.csv`, the ParseBench 2 leaderboard (the systems ranked in the ParseBench 2 paper, all six dimensions
  scored), and its top 10 in the README. `scripts/update_readme.py` regenerates both README tables, between
  `LEADERBOARD:START`/`END` and `LEADERBOARD-V2:START`/`END`.

### Changed
- Faster scoring, with identical scores. `table_next` caches its label-similarity and digit-normalization helpers,
  which large tables call millions of times (one dense-tables page goes from 67 s to 5 s). Documents with both layout
  and parse rules (most ParseBench 2 layout pages) are scored in the worker pool instead of one at a time in the
  main process, unless an extension registered its own `parse` or `layout_detection` evaluator.
- `evaluation run --next_only` computes only the extended scorers and skips the ParseBench v1 metrics (GriTS, rule
  pass rates, v1 visual grounding and the rest), which the ParseBench 2 score does not use. `run --dataset
  parsebench-2` turns it on. The per-page reports then hold only the extended metrics. A page whose v1 evaluator
  crashed used to count 0 in the ParseBench 2 aggregates even when its extended metrics were computed; with
  `--next_only` it keeps them. On one parser's outputs, scoring all 13 subsets drops from about 15.5 to 6 minutes,
  with identical extended metrics on every page.

## [2.0.0] - 2026-11-11

ParseBench 2: `--dataset parsebench-2` runs the 13 ParseBench 2 subsets and scores them into six dimensions and an
overall score. The extended scorers are synced with the internal harness. Scores change for
tables, formatting and layout (see Scoring); ParseBench 2 scores are not comparable with ParseBench v1
scores.

### Scoring (changes evaluation numbers)
- `table_next`: a blank cell drawn as a dash is no longer an error wherever it sits (row label, section row, corner
  cell), as was already the case for values; a dash written over a value is still a wrong value. A label that takes
  another name of the reference (headers swapped or shifted, so the values sit under the wrong label) or whose number
  changes by an inserted decimal point ("2025" read "202.5") is now a critical error, where it was read as a
  rewording. A `th` row of column numbers that holds a formula is a header row, and a reference whose values are all
  empty markers ("None", "N/A") is scored. About 1.5% of page scores change on saved outputs; the Tables score of a
  system moves by about 0.1 point or less.
- `table_next`: a whole cell holding one of the protocol's bracketed mark words reads as the mark it names:
  `[yes]`, `[checked]`, `[icon: bullet]` as checked, `[unchecked]` / `[empty]` as unchecked, `[no]` / `[cross]` as `✗`.
  Against a reference `●` these words scored 0.6, below an empty cell; they now score 0.95 like `✓`.
- `formatting_v2`: a strike written with a space inside its delimiters (`~~Risk ~~Factors`) reads as struck instead of
  plain text, and no longer pairs with a later span's `~~`. `a.`, `b)` and `i.` are list markers like `1.`, and a marker
  inside the item's opening style (`~~a. Violation~~`) reads the same as one outside it (`a. ~~Violation~~`). Scores on
  strikeout pages written this way rise (four audited LlamaParse pages go from 0.00–0.71 to 1.00).
- `formatting_v2`: Markdown delimiters inside HTML table cells stay literal (`<td>**x**</td>` is not bold), and a link
  label counts as underlined only where the reference underlines that text; elsewhere link markup is neutral.
  `table_next`: a non-numeric cell that only partly matches is charged as "value partly differs", not "unit lost"
  (same severity).
- `layout_grounding_pass_rate`: a predicted box on an ignore/optional element inside a table (a checkbox mark) is
  neutral instead of a garbage child of the table.
- Visual Grounding attribution for PARSE results no longer depends on whether the raw provider response is
  present. Cross-evaluation evaluated a synthetic layout result and re-resolved its adapter from it, which only
  sees `raw_output`; LlamaParse-style adapters then lost the pages read from `ParseOutput.layout_pages` and fell
  back to prediction-level blocks that drop chart and table content. The runner now passes the adapter that
  produced the layout to the evaluator. Published results carry no raw response, so Visual Grounding rises for
  providers read through the LlamaParse adapter (on LlamaParse Agentic, 57.77 -> 69.42 for the same outputs,
  matching a local run that kept the raw response).
- A layout page the provider returned no layout for ("<adapter> requires non-empty layout_pages") now counts as 0
  in the aggregate, like output that cannot be adapted to a `LayoutOutput` already did. It was treated as a harness
  error and silently dropped from the denominator, so a pipeline that returned nothing on its hardest pages scored
  as if those pages did not exist. Visual Grounding drops for affected pipelines (median 3 of 500 pages; up to 78
  for some lightweight models).
- Layout adapters read `layout_pages` whose boxes are 0-1 fractions of the page, which `LayoutSegmentIR` allows
  alongside page units. Fractional pages are scaled to page units before projection, for detection and attribution
  alike. Without it, providers without a dedicated adapter (Surya, MinerU, Unlimited-OCR, Qianfan, LightOnOCR, GLM,
  Mistral OCR, Nova) and Nutrient DWS localized nothing and scored 0 Visual Grounding.
- The LlamaParse layout adapter reads `raw_output["pages"]` only when it is LlamaParse's own page payload (items with
  `bBox`/`layoutAwareBbox`). Providers that keep a native `pages` list (Mistral OCR, GLM, Nova) now fall through to
  their normalized `layout_pages` instead of yielding no boxes.
- The Upstage label mapper accepts canonical labels (`Page-header`, `Text`) as well as Upstage categories, and
  `openai_compatible_vlm_layout` (DeepSeek parse-with-layout) maps through the Qwen3-VL label indices like the other
  parse-with-layout VLMs. Both previously raised on every page.

### Added
- Leaderboard accountability: `leaderboard/results.yaml` ties every `leaderboard.csv` row to its published outputs
  in `llamaindex/ParseBench-results`, `leaderboard.csv` gains a `Verified` column, and `scripts/leaderboard/`
  re-scores rows from those outputs. Two workflows use it: *Leaderboard verification* checks
  leaderboard PRs against a re-score, and *Leaderboard re-score* re-scores every verified row daily when the harness
  changes and opens a PR. See `leaderboard/README.md`.
- `--dataset parsebench-2` on `download`, `status` and `run` for ParseBench 2 (`llamaindex/ParseBench-2`, 13 subsets,
  downloaded to `./data_parsebench-2`). `parse-bench run <pipeline> --dataset parsebench-2` runs inference on each
  subset folder and scores every subset with results with the extended scorers (`evaluation run --next`) into the six
  dimensions and the overall score, written to `output/parsebench-2/_score/<pipeline>/_next_score.json`. `--group`
  takes subset names (`charts,tables`) to run only those.
- The `markdown_attribution` rule and its scorer (`md_attribution_v1_*` metrics, scorer version 2), ported from the
  internal harness. ParseBench 2's `layout` subset carries one on each of its 86 `markdown_block_layout` pages,
  which failed to load before. Its metrics are diagnostics: the Layout dimension stays `layout_grounding_pass_rate`.
  Re-scoring the internal Azure Document Intelligence layout run with this code reproduces all of its layout and
  attribution aggregates and every page's layout score.

### Fixed
- `tables_values` rules no longer crash scoring when the table is matched but too few cells match exactly.
  That failure path returned a third tuple item, which the metric read as a score
  (`could not convert string to float`), so the page lost every rule result instead of failing this one rule.
  Such pages are now scored, with the rule reported as failed.

## [1.0.7] - 2026-11-01

Released as 1.0.5 to 1.0.7 without per-version entries; this lists what shipped by 1.0.7.

### Added
- `repetition_overshoot`, a built-in rule that fails an output repeating anything (a leader, a unit, a token, a line,
  a table row, a whole table) more than the page holds. `parse-bench repetition make <dir>` writes this test next to
  each of your own PDFs, budgeted from its text layer. See `docs/repetition-overshoot.md`.
- `--dataset` on `download`, `status` and `run` accepts any HuggingFace dataset repo id (`org/name`) in the ParseBench
  layout, downloaded to `./data/<name>`.
- `ovisocr3_vllm` pipeline and `ovisocr3` provider for OvisOCR3
  (`OVISOCR3_SERVER_URL`). Sends the official structured-parsing prompt, re-reads
  each chart region with the official chart-parsing prompt, and scores layout
  through `LayoutDetectionModel.OVISOCR3_LAYOUT`.
- `unlimitedocr2` pipeline and provider for Unlimited-OCR 2
  (`UNLIMITEDOCR2_SERVER_URL`). Converts the model's layout-block output with
  Baidu's official converter (vendored) and scores layout through
  `LayoutDetectionModel.UNLIMITED_OCR_2_LAYOUT`.
- `nemotron_parse_3_5_sdk` pipeline and `nemotron_parse_3_5` provider for
  Nemotron 3.5 Parse, driven by an SDK server that runs the model repository's
  triple-pass pipeline (`NEMOTRON_PARSE_3_5_SERVER_URL`). Its layout adapter
  keeps the Canonical17 label strings under the new
  `LayoutDetectionModel.NEMOTRON_PARSE_LAYOUT` (with a `LAYOUT_MODEL_INFO`
  entry), and a passthrough label mapper resolves them, so Visual Grounding is
  scored instead of raising `UnknownRawLayoutLabelError`.
- `minicpm_ocr_sdk` pipeline and `minicpm_ocr` provider for MiniCPM-OCR 1.0,
  driven by a server running the official `minicpmvocr` SDK
  (`MINICPM_OCR_SERVER_URL`). PP-DocLayoutV3 regions are mapped to canonical
  labels and scored for Visual Grounding under the new
  `LayoutDetectionModel.MINICPM_OCR_LAYOUT` (with a `LAYOUT_MODEL_INFO` entry).
- `register_reference_thumbnailer` (exported from `parse_bench.extensions`):
  how a rule's `reference_image` is rendered into the detailed report. parse-bench
  keeps no image stack in its core dependencies, so it ships no default and
  simply omits the inline crop; a harness that already depends on one can
  register its renderer to get crops back. A thumbnailer that raises costs the
  report its crop, never the rule its score.

### Changed
- Dropped the `scikit-learn` dependency. Layout-detection average precision is
  now computed with a small numpy implementation that matches
  `sklearn.metrics.average_precision_score` (including tied-score handling),
  so evaluation numbers are unchanged. `scipy` remains a core dependency.
- Built-in providers now register on the first `create_provider` call instead
  of when `parse_bench.inference.providers` (or any module under it) is
  imported. Importing `parse_bench.extensions` or the layout adapter and label
  mapper registries no longer loads every provider and its SDK: about 0.4 s
  instead of about 4.8 s in a full install. The provider subpackages expose
  `load_providers()` and the registry `load_builtin_providers()`; code that
  read `_PROVIDER_REGISTRY` directly should call the latter first.

### Fixed
- `parse-bench run` without `--group` now exits non-zero when the evaluation of
  any category fails, and stops when Ctrl-C interrupts a category evaluation.
  `EvaluationCLI.run` returns an exit code instead of raising, and the
  per-category loop ignored it, so a run with failed evaluations exited `0` and
  Ctrl-C only skipped to the next category.
- Layout attribution no longer crashes on layout rules without an `ro_index`.
  `LayoutDetectionEvaluator` dumps rules with `ro_index=None`, which
  `parse_gt_elements` kept, so the reading-order sort raised `TypeError` and
  the page was dropped. A null `ro_index` now reads as `0`, as an absent key
  already did.
- `diagram_graph` rules no longer crash when their `reference_image` resolves.
  The rule reached for `rules_image.thumbnail_data_uri`, a module that only
  exists in the internal harness, so scoring a diagram with a reference render
  raised `ModuleNotFoundError` instead of returning a score. The crash was
  latent until 1.0.1 started forwarding the test case and source paths, which
  is what lets the reference resolve in the first place.

## [1.0.4] - 2026-09-04

### Added
- `LayoutDetectionModel.FIRECRAWL_LAYOUT` (with a `LAYOUT_MODEL_INFO` entry) so
  Firecrawl parse output can be cross-evaluated on the layout-attribution
  datasets, matching the other layout-capable parse providers.

## [1.0.2] - 2026-09-04

Ports two fixes that landed in the internal harness while 1.0.1 was being cut.

### Scoring (changes evaluation numbers)
- `chart_data_point`: number parsing accepts accounting negatives (`(4)`,
  `$(4)`, `($4)`, trailing minus), the `bn` billion suffix, and no longer
  reads a comma followed by a space as a decimal separator. A numeric rule
  value no longer fuzzy-matches a compound cell (`249` vs `249, 188`); a cell
  that carries one numeric token plus an axis unit (`68.7 days`) does match.
  A repeated column header after a body section label counts as local scope
  only when the complete pair precedes the candidate.

### Added
- Granular pages carry a `cells` layer; the LlamaParse adapter reads the
  provider-neutral `granular_layers` on normalized pages before falling back
  to the grounded-page payload.

## [1.0.1] - 2026-09-03

Harness-facing release: no evaluation number changes. Everything here lets a
downstream benchmark harness build on `parse-bench` without overriding
built-in rule classes or patching package models at import time.

### Fixed
- `diagram_graph` rules with a `reference_image` never received the test case
  or source file path from the evaluator, so the reference render was never
  found. `ParseEvaluator` now forwards `source_file_path` and
  `test_case_file_path` to the rule metric.

### Added
- `RuleBasedMetric._prepare_rule(rule, actual, kwargs)`: one hook, run inside
  the per-rule timeout, that hands a freshly created rule its side inputs.
  Injection is attribute-driven, so any rule (built-in or extension) that
  declares `raw_output`, `source_file_path` or `test_case_path` receives the
  matching `compute` keyword argument. Subclasses extend it for
  harness-specific inputs.
- `ChartTableCache`: chart rules on one document share a single parsed-table
  pass. Pass `chart_table_cache=` to `compute` to read the parse back.
- Page-parallel GriTS pairwise scoring: `GriTSMetric(pair_workers=N)`,
  `ParseEvaluator(grits_pair_workers=N)`, or `BENCH_GRITS_PAIR_WORKERS`.
  The evaluation runner splits the CPU budget so `doc_workers x pair_workers`
  stays within the core count. Scores are identical to the sequential path
  (guarded by `test_grits_perf_equivalence`).
- `py.typed` marker: the package is now typed for downstream mypy.
- Rotated-box geometry: `parse_bench.geometry.rotated_bbox` (`xywh_r` <->
  polygon conversion, containment) and rotated polygon IoU / IoA in
  `evaluation.metrics.layoutdet.iou` for datasets whose layout ground truth
  carries an `r` rotation.

### Layout adapters and schemas (changes layout numbers for the providers named)
- Azure Document Intelligence: checkbox items carry `scope=mark`, so mark-scope
  checkbox datasets score them; Textract and Azure DI adapters build granular
  (line / word) pages for granular layout scoring.
- LlamaParse: the adapter also matches results whose `ParseOutput` carries
  `grounded_pages`, and builds granular pages from that payload before falling
  back to the raw response; merged granular bboxes keep a shared rotation `r`.
- Projection prefers `layout_pages[*].items` over the legacy flat
  `predictions` list when any page has items (canonical labels coerced
  directly), and a missing detector score projects as 0.0 in both paths.
- `LayoutOutput` gains the `ParseOutput`-parity fields (`pages`,
  `grounded_pages`, `job_id`); `LayoutDetectionModel` gains
  `OPENAI_COMPATIBLE_VLM_LAYOUT`, `CHECKBOX_DETECTOR_YOLOV8`, `COHERE_PARSE_LAYOUT`.
- Parse IR: `LineNumberIR`, `LinkIR`, `RevisionIR`, `GranularUnitIR` /
  `GranularLayerIR`, `LayoutSegmentIR.r`, `ParseLayoutPageIR.links /
  revisions / granular_layers` and `ParseOutput.grounded_pages`.
- `register_pipeline_resolver` (in `parse_bench.extensions`): a harness with
  its own pipeline registry can map `pipeline_name` to a provider key, so the
  adapter and mapper registries resolve its pipelines too.
- Adapter aliases: `anthropic_haiku` resolves to the Anthropic adapter.

### Changed
- `MetricValue` and `RunStat` accept extra fields (`extra="allow"`) so
  provenance a harness attaches round-trips losslessly.
- `ParseRuleInput` and `ParseTestRule.__init__` accept any `ParseRuleBase`
  subclass, not only the closed built-in union, so extension rule classes
  need no cast to call `super().__init__`.
- `FieldCitation.bbox` is optional: a page-only citation carries `bbox=None`.

## [1.0.0] - 2026-09-02

This release brings the public evaluator back to parity with the internal
LlamaIndex benchmark harness, which had accumulated five months of fixes since
ParseBench was extracted from it. Existing leaderboard rows were produced by the
internal harness and are therefore already consistent with this code; runs made
with `parse-bench` 0.2.0 or earlier are **not** directly comparable to runs made
with this version.

### Scoring (changes evaluation numbers)
- Text similarity: removed an erroneous `/100` that made `text_similarity` ~100x too small.
- Text normalization: combining marks are preserved for Thai, Indic and related scripts;
  abutting inline tags (`</u><s>`) no longer weld adjacent words; trailing dot-leader
  stripping is linear instead of quadratic; shared dot-leader, boolean-marker (checkmark),
  quote and dash normalizers are applied consistently across table metrics.
- Tables: table cell text now *replaces* the table in the rule-augmented text instead of
  being appended, which previously counted every table word two to three times in
  occurrence-counting rules; `<thead>/<tbody>/<tfoot>`, `scope=`, `<colgroup>` and
  `<caption>` are honoured; a `<th>` section-label row inside `<tbody>` is no longer folded
  into the column headers; row provenance uses identity instead of structural equality.
- Table pairing: GriTS and TEDS pair GT and predicted tables per page (`expected_pages`
  metadata) instead of document-wide, and a `<caption>` on one side versus a title band
  on the other is neutralised symmetrically.
- Table record match and header accuracy compare cells leader-insensitively, so `no.`
  and `no` no longer unmatch a whole column.
- Rules: `order` anchors strip residual HTML; bag-of-words rules use a Unicode word class
  and ignore markdown image alt text; degenerate marker-only rules are excluded from the
  denominator instead of scoring 0; a per-document rule budget and a timeout around
  normalization stop a single pathological page from stalling a run.
- Formatting rules: emphasis is resolved with a delimiter-run pairer instead of regex,
  typographic and ASCII quotes are folded, and `<strong>/<em>/<mark>/<sup>/<sub>` with
  attributes are recognised.
- Visual grounding: the LlamaParse V2 `code` item type is mapped (code blocks were
  silently dropped); LlamaParse attribution is restricted to layout-aware segments
  rather than falling back to coarse item bboxes; Docling attribution blocks no longer
  fall back to the item bbox; layout checkbox predictions are de-duplicated.
- Extract accuracy: a missing object or array is weighted by its leaf count instead of 1;
  date normalization handles `MM/DD/YY`, missing spaces after commas and out-of-range
  years; keyless lists are aligned order-invariantly; nullable numeric fields treat `0`
  and `null` as equal when the schema allows null.
- Aggregation: `micro_*` aggregates are emitted for standalone F1, accuracy and pass-rate
  metrics; fractional `passed` counts are no longer dropped from `total_*` metrics.
- Inference providers: 13 self-hosted VLM/OCR providers (Chandra 2, DeepSeek-OCR 2,
  Falcon OCR, Gemma 4, Granite Vision, Infinity Parser 2, MinerU 2.5/2605/Diffusion,
  Nemotron Omni, PaddleOCR, Surya 2, Unlimited-OCR) rendered only the first page of a
  multi-page PDF; Reducto output was truncated to the first chunk; Gemini empty and
  RECITATION responses are retried instead of scored as empty output;
  `amazon_nova_2_lite_parse_with_layout` now actually enables layout mode.
- Cost columns: Pulse cost used an account-wide cumulative page counter; LlamaParse now
  bills cost-optimised pages at the cost-effective rate; OpenAI GPT-5 Mini and GPT-5.6
  prices corrected; AWS Textract and Extend now report cost; Anthropic prompt-cache
  tokens are priced. `parse-bench inference renormalize` re-prices saved runs via
  `Provider.recompute_cost` without re-running inference.

### Added
- Rule types from the internal harness: `heading_structure`, `list_level`, `page_decoration`,
  `watermark_removal`, `diagram_graph` / `diagram_edge` / `diagram_count`, `table_marker_cells`,
  `text_color`, `absent_unless_strikeout`, `present_as_strikeout`, `is_not_latex`; metadata-only
  `table_merging` and `cross_page_table_consistency` metrics; extended `form_field` rule
  (`label` list, `label_max_diffs`, `value_max_diffs`). None are used by the public dataset yet.
- `ParseTestCase` accepts layout and extract-field rules on `test_rules` and carries `metadata`.
- Evaluation worker pool: a hung document is now killed and retried once instead of
  blocking the run forever; `*.images/` artifact directories are skipped.
- Runner: `per_file_timeout` (CLI > pipeline > default 1800s), randomised external
  filenames for third-party providers, a hint when a corpus contains only unsupported
  extensions.
- New pipelines: Reducto change-tracking / agentic table / agentic chart, GPT-5.4
  reasoning-none, Sonnet 5 parse-with-layout, Gemini 3.6 / 3.7 / 3.1 Flash Lite
  layout variants, Mistral OCR 4.1, Nemotron Omni vLLM, Qwen3.8 Flash Next.
- `parse_bench_version` is recorded in `_metadata.json` and `_evaluation_report.json`.
- Leaderboard: the *LiteParse (no OCR)* row was re-run with LiteParse 2.14.3 and this release's scoring (overall 32.8 -> 36.9; visual grounding 10.7 -> 31.8 now that layout blocks are scored).
- `parse-bench` is now published to PyPI. Install with `pip install "parse-bench[runners]"`.
- Per-provider extras (`llamaparse`, `openai`, `anthropic`, `google`, `azure`, `aws`,
  `reducto`, `datalab`, `landingai`, `unstructured`, `chunkr`, `extend`, `docling`, `local`)
  so a runner can be installed without every provider SDK. `runners` remains the union.
- `parse-bench version` command.
- `liteparse` extra installs the released `lit` CLI from PyPI; the provider finds it on `PATH`.
- LlamaParse normalisation rewrites `layout_pages[*].items[*].type` to canonical layout classes (splitting items whose segments disagree) and synthesises checkbox mark items, matching the internal harness's output contract. ParseBench's own layout scores are unchanged; it lets other consumers of saved outputs classify without the raw-label adapter.
- LiteParse now requests `--extract-blocks` and emits `layout_pages` from the block kinds and bboxes, with a matching layout adapter and label mapper, so the Visual Grounding column can be scored (set `extract_blocks: false` in the pipeline config to disable).
- `markdown2` floor raised to 2.5.5: 2.5.4 renders `*`/`_` runs inside table cells differently, which changed 12 of 2078 LiteParse outputs between environments.
- CI (lint, tests, wheel smoke test) and a tag-driven PyPI publish workflow.

### Changed
- Dropped unused core dependencies `datasets` (which pulled in pyarrow, 123 MB) and `tqdm`; a base install is now ~280 MB instead of ~410 MB.
- The package version is single-sourced from `parse_bench.__version__`.
- `.env` discovery now walks up from the current directory instead of assuming a repo checkout.
- The optional LlamaParse job-log HTML renderer is configured with `PARSE_BENCH_LOG_VIEWER`
  instead of a hard-coded sibling-directory path.
- The `liteparse` provider locates the `lit` binary via `LITEPARSE_BIN` or `PATH`.

## [0.2.0] - 2026-09-01

Last version distributed as a source checkout only. See the git history for details.
