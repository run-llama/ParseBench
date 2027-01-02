"""Exercise Parser3 with a local image and simulated vLLM replies."""

import base64
import io
import json
import subprocess
import sys
import textwrap
from hashlib import sha256

import httpx
import pytest
from PIL import Image

from parse_bench.evaluation.layout_adapters import create_layout_adapter_for_result
from parse_bench.evaluation.layout_adapters.adapters import InfinityParser3LayoutAdapter
from parse_bench.inference.pipelines import get_pipeline
from parse_bench.inference.providers import (
    ProviderConfigError,
    ProviderPermanentError,
    ProviderRateLimitError,
    ProviderTransientError,
    create_provider,
)
from parse_bench.inference.providers.parse import infinity_parser3 as parser
from parse_bench.schemas.layout_detection_output import LayoutDetectionModel
from parse_bench.schemas.pipeline_io import InferenceRequest, RawInferenceResult

_LIST = {"bbox": [100, 200, 600, 800], "category": "list", "text": "<ul><li>Alpha</li></ul>"}
_TITLE = {"bbox": [0, 0, 1000, 150], "category": "title", "text": "<h2>Results</h2>"}
_FIGURE = {"bbox": [100, 200, 600, 800], "category": "figure", "text": ""}
_LONG_TEXT = "x" * 66_000


@pytest.fixture
def source(tmp_path, monkeypatch):
    for key in ("API_URL", "API_KEY", "MODEL_NAME", "TIMEOUT"):
        monkeypatch.delenv(f"INFINITY_PARSER3_{key}", raising=False)
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    path = tmp_path / "input.png"
    Image.new("RGB", (100, 200), "white").save(path)
    return path


@pytest.fixture
def infer(source, monkeypatch):
    def run(*replies, group="layout", path=source, **config):
        calls = []
        responses = iter(replies)

        def send(self, request, **kwargs):
            calls.append(request)
            reply = next(responses)
            if isinstance(reply, int):
                return httpx.Response(reply, request=request)
            content = reply if isinstance(reply, str) else json.dumps(reply)
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]}, request=request)

        monkeypatch.setattr(httpx.Client, "send", send)
        spec = get_pipeline("infinity_parser3").model_copy(deep=True)
        spec.config.update(config)
        provider = create_provider(spec)
        request = InferenceRequest(example_id=f"{group}/sample", source_file_path=str(path), product_type="parse")
        return provider, provider.run_inference(spec, request), calls

    return run


def _request_parts(request):
    body = json.loads(request.content)
    image_part, text_part = body["messages"][0]["content"]
    prefix, data = image_part["image_url"]["url"].split(",", 1)
    assert prefix == "data:image/png;base64"
    with Image.open(io.BytesIO(base64.b64decode(data))) as image:
        return body, text_part["text"], image.size


def test_isolated_inference_in_fresh_interpreter(source, monkeypatch):
    monkeypatch.setenv("INFINITY_PARSER2_API_URL", "https://example.invalid/v1/chat/completions")
    monkeypatch.setenv("INFINITY_PARSER2_MODEL_NAME", "wrong-model")
    probe = textwrap.dedent(
        """
        import json
        import sys
        import httpx

        class RejectParser2:
            def find_spec(self, fullname, *args):
                if "infinity_parser2" in fullname:
                    raise AssertionError(fullname)

        sys.meta_path.insert(0, RejectParser2())
        from parse_bench.inference.pipelines import get_pipeline
        from parse_bench.inference.providers import create_provider
        from parse_bench.schemas.pipeline_io import InferenceRequest
        from parse_bench.evaluation.layout_adapters import create_layout_adapter_for_result

        def send(self, request, **kwargs):
            assert str(request.url) == "http://localhost:8000/v1/chat/completions"
            assert json.loads(request.content)["model"] == "infly/Infinity-Parser3-Preview"
            return httpx.Response(200, json={"choices": [{"message": {"content": "[]"}}]})

        httpx.Client.send = send
        spec = get_pipeline("infinity_parser3")
        request = InferenceRequest(example_id="text/sample", source_file_path=sys.argv[1], product_type="parse")
        result = create_provider(spec).run_inference_normalized(spec, request)
        assert create_layout_adapter_for_result(result).to_layout_output(result).model == "infinity_parser3_layout"
        """
    )
    subprocess.run([sys.executable, "-c", probe, str(source)], check=True, timeout=120)


@pytest.mark.parametrize("timeout", [None, 600])
def test_registered_config_and_request(infer, monkeypatch, timeout):
    monkeypatch.setenv("INFINITY_PARSER3_API_URL", "https://example.invalid/v1")
    monkeypatch.setenv("INFINITY_PARSER3_MODEL_NAME", "custom")
    monkeypatch.setenv("VLLM_API_KEY", "test-token")
    if timeout is not None:
        monkeypatch.setenv("INFINITY_PARSER3_TIMEOUT", str(timeout))
    _, raw, (request,) = infer([_TITLE], max_new_tokens=123, temperature=0.2)
    assert raw.pipeline.config["model_name"] == parser.DEFAULT_MODEL_NAME == "infly/Infinity-Parser3-Preview"
    assert str(request.url) == "https://example.invalid/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer test-token"
    assert request.extensions["timeout"]["read"] == (timeout or 180)
    body, prompt, size = _request_parts(request)
    assert (body["model"], body["temperature"], body["max_tokens"]) == ("custom", 0.2, 123)
    assert size == (96, 192)
    assert prompt == parser.PROMPT_DOC2JSON_WITH_FORMAT
    assert sha256(prompt.encode()).hexdigest() == "0abff5506118276695285f535a38505ce39053960786b0a15467c33a50a28bef"
    assert json.loads(raw.raw_output["result"])[0]["bbox"] == [0, 0, 100, 30]
    assert "test-token" not in raw.model_dump_json()


@pytest.mark.parametrize("fmt", ["json", "md"])
@pytest.mark.parametrize("payload", [[_LIST, _TITLE], {"elements": [_LIST, _TITLE]}, _LIST])
def test_json_shapes_and_markdown_roundtrip(infer, fmt, payload):
    provider, raw, _ = infer(f"Here is the result:\n```json\r\n{json.dumps(payload)}\r\n```", output_format=fmt)
    saved = RawInferenceResult.model_validate_json(raw.model_dump_json())
    expected = _LIST["text"] if payload == _LIST else _LIST["text"] + "\n\n" + _TITLE["text"]
    if fmt == "md":
        assert saved.raw_output["result"] == expected
        saved.raw_output["result"] = "[]"
    result = provider.normalize(saved)
    assert result.output.markdown == result.output.pages[0].markdown == expected
    adapter = create_layout_adapter_for_result(result)
    assert isinstance(adapter, InfinityParser3LayoutAdapter)
    layout = adapter.to_layout_output(result)
    assert layout.model == LayoutDetectionModel.INFINITY_PARSER3_LAYOUT
    labels = ["List-item"] if payload == _LIST else ["List-item", "Section-header"]
    assert [p.label for p in layout.predictions] == labels
    assert layout.predictions[0].bbox == [10, 40, 60, 160]
    if fmt == "md":
        del saved.raw_output["layout_elements"]
        saved.raw_output["result"] = "Hello"
        with pytest.raises(ProviderPermanentError, match="rerun inference"):
            provider.normalize(saved)


@pytest.mark.parametrize(
    ("group", "config", "extract"),
    [
        ("chart", {}, True),
        ("charts", {}, True),
        ("layout", {}, False),
        ("text", {}, False),
        ("chart", {"deep_parsing_mode": False}, False),
        ("layout", {"deep_parsing_groups": ["*"]}, True),
    ],
)
def test_chart_crop_and_group_selection(infer, group, config, extract):
    table = "<table><tr><th>R&amp;D</th></tr></table>"
    provider, raw, calls = infer([_FIGURE], table, group=group, **config)
    assert len(calls) == (2 if extract else 1)
    assert provider.normalize(raw).output.markdown == (table if extract else "")
    if extract:
        body, prompt, size = _request_parts(calls[1])
        assert prompt == "Extract and format the chart data as a HTML table."
        assert body["max_tokens"] == 2048
        assert size == (64, 128)


def test_pdf_page_order_and_archived_coordinates(infer, tmp_path, monkeypatch):
    def render(path, *, dpi, use_cropbox):
        assert dpi == 300 and use_cropbox
        return [Image.new("RGB", (100, 200)), Image.new("RGB", (400, 300))]

    monkeypatch.setattr(parser, "convert_from_path", render)
    pdf = tmp_path / "input.pdf"
    pdf.touch()
    provider, raw, _ = infer([_LIST], [_TITLE], path=pdf)
    pages = raw.raw_output["page_results"]
    assert raw.raw_output["result"] == pages[0]["result"]
    pages[0]["result"] = {"elements": [_LIST]}
    result = provider.normalize(raw)
    assert result.output.markdown == _LIST["text"] + "\n\n" + _TITLE["text"]
    assert [p.page_index for p in result.output.pages] == [0, 1]
    adapter = create_layout_adapter_for_result(result)
    assert [p.bbox for p in adapter.to_layout_output(result).predictions] == [[10, 40, 60, 160], [0, 0, 400, 45]]
    filtered = adapter.to_layout_output(result, page_filter=2)
    assert (filtered.image_width, filtered.image_height) == (400, 300)
    assert [p.page for p in filtered.predictions] == [2]
    pages[1]["result"] = '{"unknown":[]}'
    with pytest.raises(ProviderPermanentError, match="layout/sample, page 2"):
        provider.normalize(raw)


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ("[" + json.dumps(_LIST) + ', {"bbox":[1,2', _LIST["text"]),
        (r'{"elements":[{"bbox":[100,200,600,800],"text":"\*note\*"}]}', r"\*note\*"),
        ({"elements": []}, ""),
        ([_LIST | {"text": _LONG_TEXT}, _TITLE], f"{_LONG_TEXT}\n\n{_TITLE['text']}"),
        ([_TITLE | {"text": "Results"}, _LIST | {"category": "formula", "text": "$(a+b)$"}], "# Results\n\n$$(a+b)$$"),
    ],
    ids=["truncated", "escapes", "empty", "long", "title-and-formula"],
)
def test_page_markdown(infer, payload, expected):
    provider, raw, _ = infer(payload)
    output = provider.normalize(raw).output
    assert output.markdown == expected
    if not expected:
        assert output.layout_pages[0].items == []


@pytest.mark.parametrize("payload", ["null", "broken", '{"unknown":[]}', '{"elements":[42]}', '[{"bbox":[0,1]}]'])
def test_malformed_page_fails(infer, payload):
    with pytest.raises(ProviderPermanentError, match="doc2json"):
        infer(payload)


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (401, ProviderConfigError),
        (429, ProviderRateLimitError),
        (500, ProviderTransientError),
        (400, ProviderPermanentError),
    ],
)
def test_http_errors(infer, status, error):
    with pytest.raises(error):
        infer(status)


@pytest.mark.parametrize("fmt", ["json", "md"])
def test_table_html_is_preserved_without_guessing_headers(infer, fmt):
    html = "<table><tr><td>2025</td><td><b>42</b></td></tr><tr><td>2026</td><td>51</td></tr></table>"
    provider, raw, calls = infer([_FIGURE | {"category": "table", "text": html}], group="charts", output_format=fmt)
    output = provider.normalize(raw).output
    (item,) = output.layout_pages[0].items
    assert len(calls) == 1
    assert item.type == "Table"
    assert item.html == item.value == item.md == output.markdown == html


def test_figure_failure_keeps_other_tables(infer):
    table = "<table><tr><td>2025</td></tr></table>"
    provider, raw, calls = infer([_FIGURE, _FIGURE | {"text": "original"}], table, 500, group="charts")
    assert len(calls) == 3
    items = provider.normalize(raw).output.layout_pages[0].items
    assert [(item.type, item.md) for item in items] == [("Picture", table), ("Picture", "original")]


@pytest.mark.parametrize("fmt", ["json", "md"])
def test_preserve_model_order_and_all_nonempty_text(infer, fmt):
    elements = [
        _TITLE | {"category": "footer", "text": "01"},
        _TITLE | {"text": "### Results"},
        _FIGURE,
        _TITLE | {"category": "page_footnote", "text": "Note"},
        _TITLE | {"category": "header", "text": "Report"},
    ]
    provider, raw, _ = infer(elements, output_format=fmt)
    if fmt == "md":
        assert raw.raw_output["result"] == "01\n\n### Results\n\nNote\n\nReport"
    output = provider.normalize(raw).output
    page = output.layout_pages[0]
    assert [item.md for item in page.items] == ["01", "# Results", "", "Note", "Report"]
    assert (page.page_header_markdown, page.page_footer_markdown) == ("Report", "01")
    assert page.md == output.markdown == "01\n\n# Results\n\nNote\n\nReport"


def test_json_repair_preserves_valid_escapes_and_rejects_truncated_archives(infer):
    text = 'Quote " and newline\n' + r"\alpha \*"
    provider, raw, _ = infer([_LIST | {"text": text}])
    assert provider.normalize(raw).output.markdown == text
    raw.raw_output["result"] = raw.raw_output["result"][:-1]
    with pytest.raises(ProviderPermanentError, match="Invalid doc2json"):
        provider.normalize(raw)
