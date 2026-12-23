"""Repeated option and bilingual date captions must stay within the printed section."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_repeated_checkbox_caption_needs_the_section_number_and_own_mark() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"{section} 1. 이력 [ ]포함", "value_type": "checkbox", "value": state}
            for section, state in [("가족", True), ("본인", False)]
        ]
    )
    assert ref
    md = "### 가족 기록\n1. 이력 [x] 포함( [ ] 과거)\n### 본인 기록\n1. 이력 [ ] 포함"
    assert score_forms(ref, md).score == 1
    for wrong in [
        md.replace("[x] 포함( [ ]", "[ ] 포함( [x]"),
        md.replace("[ ] 포함", "[x] 포함"),
        md.replace("[ ] 포함", "포함"),
        md.replace("본인", "가족"),
        md + "\n1. 이력 [x] 포함",
    ]:
        assert score_forms(ref, wrong).score < 1


def test_translated_subfield_cannot_use_another_sections_duplicate() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"{number} (2)所在地", "value_type": "text", "value": value}
            for number, value in [(7, "松戸市"), (9, None)]
        ]
    )
    assert ref
    ref.page_text = "Address  Name"
    md = "## 7 会社 Company\n(2)所在地 Address 松戸市\n## 9 学校 School\n(2)所在 地 Address [___]"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("[___]", "松戸市")).score < 1
    assert score_forms(ref, md.replace("松戸市", "千葉市")).score < 1
    assert score_forms(ref, md.replace("9 学校", "7 学校")).score < 1
    assert score_forms(ref, md + "\n(2)所在地 Address 松戸市").score < 1


def test_date_range_distinguishes_the_same_unit_in_both_endpoints() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"8 期間 日 ({end})", "value_type": "text", "value": value}
            for end, value in [("から", "16"), ("まで", None)]
        ]
    )
    assert ref
    md = (
        "8 期間 Period from\n年 Year: 2028\n月 Month: 6\n日 Day: 16\nから to\n"
        "年 Year: [___]\n月 Month: [___]\n日 Day: [___]"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("Day: [___]", "Day: 16")).score < 1
    assert score_forms(ref, md.replace("Day: 16", "Day: 17")).score < 1
    assert score_forms(ref, md.replace("から to\n", "")).score < 1


def test_side_by_side_history_columns_cannot_borrow_a_second_record() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"8 記録 店名 ({n})", "value_type": "text", "value": name}
            for n, name in [(1, "橋"), (2, "森")]
        ]
    )
    assert ref
    heads = '<th>入社</th><th rowspan="2">店名 Store</th>'
    md = (
        f"## 8 記 録 History\n<table><tr>{heads}{heads}</tr><tr><th>年</th><th>年</th></tr>"
        "<tr><td>2020</td><td>橋</td><td></td><td></td></tr>"
        "<tr><td>2024</td><td>森</td><td></td><td></td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("森", "橋")).score < 1
    assert score_forms(ref, md.replace("森</td><td></td><td>", "</td><td></td><td>森")).score < 1
