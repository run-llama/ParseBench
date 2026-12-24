"""Currency fields embedded in printed prose and extracted as a separate column."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_tree, score_forms


def test_printed_amount_continuation_does_not_hide_changed_or_duplicated_values() -> None:
    caption = "The maximum refund allowed for a household in this category is"
    suffix = "a year (7% of gross pay) according to this schedule."
    ref = reference_from_tree(
        [{"page_number": 1, "items": [{"type": "field", "field": "text", "label": caption, "value": "0.00"}]}]
    )
    ref.page_text = f"{caption}  $ 0.00  {suffix}"
    line = f"{caption} $0.00 {suffix}"
    assert score_forms(ref, line).score == 1
    for wrong in ("$42.00", "$0.00 $0.00", "[___]", "$0.00 42"):
        assert score_forms(ref, line.replace("$0.00", wrong)).score < 1
    assert score_forms(ref, line + "\n$42.00").score < 1
    control = f'<p>{caption} <input type="text" value="$ 0.00"/> {suffix}</p>'
    assert score_forms(ref, control).score == 1
    for wrong in ("$ 1.00", "", "$ 0.00 $ 1.00", "$ 0.00 5"):
        assert score_forms(ref, control.replace("$ 0.00", wrong)).score < 1
    for competing in (' <input type="text" value="$ 1.00"/>', " $ 1.00"):
        assert score_forms(ref, control.replace(suffix, competing + " " + suffix)).score < 1


def test_detached_amounts_keep_order_and_require_complete_captions() -> None:
    first = "If you pay more than the standard annual assessment"
    second = "If you pay less than the standard annual assessment then claim a credit of 5% on rent."
    rules = [
        {"type": "field", "field": "text", "label": label, "value": amount}
        for label, amount in [(first, "2.00"), (second, "3.00")]
    ]
    ref = reference_from_tree([{"page_number": 1, "items": rules}])
    ref.page_text = f"{first}  $ 2.00\nrecord the difference.\n" + second.replace("then", "  $ 3.00\nthen")

    def errors(text: str) -> set[int]:
        return {e.item for e in score_forms(ref, text).events if e.charged}

    body = f"{first}\nrecord the difference.\n\n{second}\n\n"
    amounts = "$2.00\n\n$3.00"
    assert not errors(body + amounts)
    assert not errors(body.replace("5% ", "") + "5%\n" + amounts)
    assert errors(body + amounts.replace("2.00", "6.00")) == {0}
    assert errors(body + amounts.replace("3.00", "6.00")) == {1}
    assert errors(body + "$3.00\n$2.00") == {0, 1}
    for wrong in ("", "$2.00", amounts + "\n$3.00"):
        assert errors(body + wrong)
    assert errors(body.replace("less", "more") + "$3.00\n$3.00") == {0, 1}
    assert errors(body.replace("more", "less") + "$3.00\n$3.00") == {0, 1}
