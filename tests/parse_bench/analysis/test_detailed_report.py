"""Detailed HTML report: the embedded viewer script."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from parse_bench.analysis.cli import AnalysisCLI
from parse_bench.analysis.detailed_report import generate_detailed_html_report
from parse_bench.schemas.evaluation import EvaluationResult, EvaluationSummary, MetricValue


def _summary() -> EvaluationSummary:
    return EvaluationSummary(
        total_examples=1,
        successful=1,
        failed=0,
        skipped=0,
        aggregate_metrics={"avg_rule_pass_rate": 0.5, "min_rule_pass_rate": 0.5, "max_rule_pass_rate": 0.5},
        per_example_results=[
            EvaluationResult(
                test_id="group/doc with spaces",
                example_id="group/doc with spaces",
                pipeline_name="p",
                product_type="parse",
                success=True,
                metrics=[
                    MetricValue(
                        metric_name="rule_pass_rate",
                        value=0.5,
                        metadata={
                            "passed": 1,
                            "total": 2,
                            "rule_results": [
                                {"type": "text_presence", "id": "r1", "passed": True, "message": "ok"},
                                {"type": "text_presence", "id": "r2", "passed": False, "message": "missing"},
                            ],
                        },
                    )
                ],
            )
        ],
    )


def _render(tmp_path: Path, **kwargs: object) -> str:
    report_dir = tmp_path / "report"
    report_dir.mkdir(exist_ok=True)
    path = generate_detailed_html_report(_summary(), report_dir, test_cases_dir=tmp_path / "cases", **kwargs)  # type: ignore[arg-type]
    return path.read_text(encoding="utf-8")


def test_pdf_url_builder_encodes_root_relative_bases(tmp_path: Path) -> None:
    """Only ``http(s)://`` bases used to be percent-encoded; a root-relative
    ``/files/...`` base with spaces or unicode in the test id produced a broken
    PDF URL. Both forms now go through ``buildPdfDocumentUrl``."""
    html = _render(tmp_path, pdf_base_url="/files/data")

    assert "function buildPdfDocumentUrl(baseUrl, testId)" in html
    builder = html[html.index("function buildPdfDocumentUrl") :]
    builder = builder[: builder.index("window.loadPdf")]
    assert re.search(r"/\^https\?:\\/\\//i\.test\(baseUrl\) \|\| baseUrl\.charAt\(0\) === '/'", builder)
    assert "encodeURIComponent" in builder
    # loadPdf delegates instead of carrying its own copy of the logic.
    load_pdf = html[html.index("window.loadPdf = function") :]
    load_pdf = load_pdf[: load_pdf.index("function doLoadPdf")]
    assert "buildPdfDocumentUrl(baseUrl, testId)" in load_pdf
    assert "encodeURIComponent" not in load_pdf


def test_rule_results_panel_reports_failed_count_and_auto_expands(tmp_path: Path) -> None:
    """The panel used to render collapsed with a bare rule count; readers open
    an example to see the failures, so it now says ``N failed / M rules`` and
    starts expanded whenever anything failed."""
    html = _render(tmp_path)

    assert "failedRules" in html
    assert "' failed</span> / ' + totalRules + ' rules'" in html
    assert "var ruleOpenClass = failedRules > 0 ? ' open' : '';" in html
    assert "'<div class=\"detail-collapsible-body' + ruleOpenClass + '\">'" in html
    # Both the boolean and the tri-state shapes count as a failure.
    assert "metricRules[fri].status === 'fail' || metricRules[fri].passed === false" in html


def _extract_data_blob(html: str) -> dict[str, object]:
    match = re.search(r"const DATA = (\{.*?\});\n</script>", html, re.DOTALL)
    assert match is not None
    return json.loads(match.group(1))  # type: ignore[no-any-return]


def test_generate_detailed_html_report_respects_output_file_and_relative_pdf_base(tmp_path: Path) -> None:
    report_dir = tmp_path / "eval"
    report_dir.mkdir()
    cases_dir = tmp_path / "cases"
    cases_dir.mkdir()
    custom_file = tmp_path / "nested" / "exports" / "custom_report.html"

    written = generate_detailed_html_report(
        _summary(),
        report_dir,
        test_cases_dir=cases_dir,
        output_file=custom_file,
    )

    assert written == custom_file
    assert custom_file.exists()
    assert not (report_dir / "_evaluation_report_detailed.html").exists()

    blob = _extract_data_blob(custom_file.read_text(encoding="utf-8"))
    assert blob["pdfBaseUrl"] == os.path.relpath(cases_dir.resolve(), custom_file.parent.resolve())


def test_analysis_cli_generate_report_respects_output_file(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    (eval_dir / "_evaluation_report.json").write_text(_summary().model_dump_json(), encoding="utf-8")
    custom_file = tmp_path / "out" / "my_report.html"

    rc = AnalysisCLI().generate_report(evaluation_dir=eval_dir, output_file=custom_file)

    assert rc == 0
    assert custom_file.exists()
    assert not (eval_dir / "_evaluation_report_detailed.html").exists()


def test_analysis_cli_multi_category_finds_shared_inference_and_forwards_group(tmp_path: Path) -> None:
    pipeline_dir = tmp_path / "my_pipeline"
    text_inf_dir = pipeline_dir / "text"
    text_content_dir = pipeline_dir / "text_content"
    text_inf_dir.mkdir(parents=True)
    text_content_dir.mkdir(parents=True)

    (text_inf_dir / "doc1.result.json").write_text(
        json.dumps({"output": {"markdown": "# Shared Predicted Text"}}),
        encoding="utf-8",
    )
    summary = EvaluationSummary(
        total_examples=1,
        successful=1,
        failed=0,
        skipped=0,
        aggregate_metrics={"avg_rule_pass_rate": 1.0, "min_rule_pass_rate": 1.0, "max_rule_pass_rate": 1.0},
        per_example_results=[
            EvaluationResult(
                test_id="text_content/doc1",
                example_id="text_content/doc1",
                pipeline_name="my_pipeline",
                product_type="parse",
                success=True,
                metrics=[MetricValue(metric_name="rule_pass_rate", value=1.0)],
            )
        ],
    )
    (text_content_dir / "_evaluation_report.json").write_text(summary.model_dump_json(), encoding="utf-8")

    rc = AnalysisCLI().generate_report(evaluation_dir=pipeline_dir, pipeline_name="my_pipeline")

    assert rc == 0
    html_path = text_content_dir / "_evaluation_report_detailed.html"
    assert html_path.exists()
    blob = _extract_data_blob(html_path.read_text(encoding="utf-8"))
    assert blob["runInfo"] == {
        "pipelineName": "my_pipeline",
        "providerName": "",
        "productType": "",
        "category": "text_content",
        "config": {},
    }
    examples = blob["examples"]
    assert isinstance(examples, list)
    assert examples[0]["predictedOutput"] == "# Shared Predicted Text"


def test_analysis_cli_multi_category_returns_nonzero_on_category_failure(tmp_path: Path) -> None:
    pipeline_dir = tmp_path / "broken_pipeline"
    good_dir = pipeline_dir / "chart"
    bad_dir = pipeline_dir / "table"
    good_dir.mkdir(parents=True)
    bad_dir.mkdir(parents=True)

    (good_dir / "_evaluation_report.json").write_text(_summary().model_dump_json(), encoding="utf-8")
    (bad_dir / "_evaluation_report.json").write_text("{not valid json", encoding="utf-8")

    rc = AnalysisCLI().generate_report(evaluation_dir=pipeline_dir)

    assert rc == 1
    assert (good_dir / "_evaluation_report_detailed.html").exists()
