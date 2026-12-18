"""table_next: equivalent plus-minus spellings (\\pm, +-, +/-) score identically to ±."""

from __future__ import annotations

import pytest

from parse_bench.evaluation.metrics.parse.table_next import nx_norm, score_table_next, value_sim

HTML_REF = (
    "<table>"
    "<tr><th>Characteristic</th><th>Control (Mean ± SD)</th><th>Treated (Mean ± SD)</th></tr>"
    "<tr><td>Age (years)</td><td>29.2 ± 3.9</td><td>31.4 ± 4.1</td></tr>"
    "<tr><td>BMI (kg/m2)</td><td>24.1 ± 2.8</td><td>25.3 ± 3.2</td></tr>"
    "<tr><td>Delta</td><td>± 0.5</td><td>± 0.8</td></tr>"
    "</table>"
)

MD_REF = (
    "| Characteristic | Control (Mean ± SD) | Treated (Mean ± SD) |\n"
    "|---|---|---|\n"
    "| Age (years) | 29.2 ± 3.9 | 31.4 ± 4.1 |\n"
    "| BMI (kg/m2) | 24.1 ± 2.8 | 25.3 ± 3.2 |\n"
    "| Delta | ± 0.5 | ± 0.8 |"
)


@pytest.mark.parametrize(
    "variant",
    [
        r"29.2 \pm 3.9",
        r"29.2\pm3.9",
        r"29.2 $\pm$ 3.9",
        r"29.2 $\pm$3.9",
        r"$29.2 \pm 3.9$",
        "29.2 +- 3.9",
        "29.2+-3.9",
        "29.2 +− 3.9",
        "29.2 +/- 3.9",
        "29.2+/-3.9",
        "29.2 + / - 3.9",
        "29.2 +/− 3.9",
        "29.2±3.9",
    ],
)
def test_equivalent_plus_minus_spellings_score_one(variant: str) -> None:
    assert nx_norm(variant) == nx_norm("29.2 ± 3.9")
    assert value_sim("29.2 ± 3.9", variant) == 1.0


@pytest.mark.parametrize("token", [r"\pm", "+-", "+/-", "+ / -", r"$\pm$"])
def test_table_next_does_not_penalize_plus_minus_variants_in_html_and_markdown(token: str) -> None:
    for ref in (HTML_REF, MD_REF):
        out = ref.replace("±", token)
        res = score_table_next(ref, out)
        assert res.score == pytest.approx(1.0)
        assert [e for e in res.events.items if e[-1] != "detail"] == []


def test_plus_minus_inside_inline_latex_math_cell_scores_one() -> None:
    out = HTML_REF.replace("29.2 ± 3.9", r"$29.2 \pm 3.9$").replace("± 0.5", r"$\pm 0.5$")
    res = score_table_next(HTML_REF, out)
    assert res.score == pytest.approx(1.0)
    assert res.events.items == []


def test_plus_minus_does_not_mask_wrong_operators_numbers_or_non_pm_tokens() -> None:
    # Different operators or numbers stay penalized.
    assert value_sim("29.2 ± 3.9", "29.2 - 3.9") == 0.5
    assert value_sim("29.2 ± 3.9", "29.2 + 3.9") == 0.5
    assert value_sim("29.2 ± 3.9", "29.2 ∓ 3.9") == 0.5
    assert value_sim("29.2 ± 3.9", r"29.2 \mp 3.9") == 0.5
    assert value_sim("29.2 ± 3.9", "29.2 ± 4.0") == 0.0
    assert value_sim("29.2 ± 3.9", "29.2") == 0.0

    # Non-plus-minus tokens remain intact (word boundary on \pm, repeated signs, spaced signs, currency).
    assert nx_norm(r"\pmin 3.9") == r"\pmin 3.9"
    assert nx_norm("++/-") == "++/-"
    assert nx_norm("+/--") == "+/--"
    assert nx_norm("+---+") == "+---+"
    assert nx_norm("3 + -5") == "3 + -5"
    assert nx_norm(r"$50 \pm $5") == "$50 ± $5"
