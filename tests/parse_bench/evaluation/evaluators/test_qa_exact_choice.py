"""Check the response passed from the QA service to the choice grader."""

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from parse_bench.evaluation.evaluators.qa import QAEvaluator
from parse_bench.evaluation.qa.llm_service import QALLMService
from parse_bench.schemas.parse_output import ParseOutput
from parse_bench.schemas.pipeline_io import InferenceRequest, InferenceResult
from parse_bench.schemas.product import ProductType
from parse_bench.test_cases.schema import ParseTestCase, QAConfig


@pytest.mark.parametrize(
    ("response", "strict", "score"),
    [
        ("Answer: C", True, 1.0),
        ("C", True, 0.0),
        ("Answer: C because ...", True, 0.0),
        ("Answer: C\nAnswer: A", True, 0.0),
        ("Answer: C because ...", False, 1.0),
    ],
)
def test_choice_response_grading(response: str, strict: bool, score: float) -> None:
    case = ParseTestCase(
        test_id="grp/doc",
        group="grp",
        file_path=Path("doc.pdf"),
        qa_config=QAConfig(
            question="Which option?",
            answer="C",
            question_type="single_choice",
            metadata={"grading_mode": "exact_choice"} if strict else None,
        ),
    )
    inference = InferenceResult(
        request=InferenceRequest(example_id="grp/doc", source_file_path="doc.pdf", product_type=ProductType.PARSE),
        pipeline_name="test",
        product_type=ProductType.PARSE,
        raw_output={},
        output=ParseOutput(example_id="grp/doc", pipeline_name="test", markdown="Option C"),
        started_at=datetime.now(UTC),
        completed_at=datetime.now(UTC),
        latency_in_ms=1,
    )
    with patch("parse_bench.evaluation.qa.llm_service.OpenAI"):
        service = QALLMService(api_key="unused", provider="openai")
    with patch.object(service, "_call_openai", return_value=response):
        result = QAEvaluator(llm_service=service).evaluate(inference, case)

    assert result.success
    assert result.metrics[0].value == score
    assert result.metrics[0].metadata["predicted"] == (response if strict else "C")
