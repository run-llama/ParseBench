"""Numerical QA comparisons for decimals without a leading zero."""

import pytest

from parse_bench.evaluation.metrics.qa.answer_comparison import AnswerComparisonMetric


@pytest.mark.parametrize(
    ("predicted", "expected", "score"),
    [
        ("−3.5", "-3.5", 1.0),
        ("−3.5", "3.5", 0.0),
        ("1e−3", "0.001", 1.0),
        (".25", "0.25", 1.0),
        ("0.25", ".25", 1.0),
        (".25", "25", 0.0),
        ("Answer: -.5e-2", "-0.005", 1.0),
        ("1,234.5", "1234.5", 1.0),
    ],
)
def test_numerical_answers(predicted: str, expected: str, score: float) -> None:
    result = AnswerComparisonMetric().compare(predicted, expected, "numerical")

    assert result.value == score
    assert result.metadata["passed"] == bool(score)
