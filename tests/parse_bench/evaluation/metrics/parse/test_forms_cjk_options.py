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


def test_circled_alternatives_keep_their_marks_across_an_unlabelled_choice() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "支払方法 現金（○）", "value_type": "checkbox", "value": True},
            {"type": "form_field", "label": "支払方法 振込（○）", "value_type": "checkbox", "value": False},
        ]
    )
    assert ref
    ref.page_text = "Payment method  現 金  カード  振込"
    lead = "[x] 現金 [ ] カード [ ] 振込"
    assert score_forms(ref, "Payment method " + lead).score == 1
    assert score_forms(ref, "現金 [x]\nカード [ ]\n振込 [ ]").score == 1
    flipped = score_forms(ref, "[ ] 現金 [ ] カード [x] 振込")
    assert {event.item for event in flipped.events if event.charged} == {0, 1}
    for wrong in (
        "現金 カード 振込",
        "[x] 現金 [x] カード [ ] 振込",
        "[x] 現金 [ ] カード [x] 振込",
        "[x] 現金 [ ] 振込",
        "[x] 現金 [ ] 振込 [ ] カード",
        lead + " [x]",
        "[ ] " + lead,
        lead + "\n[x] 振込",
        lead + "\n" + lead,
    ):
        assert score_forms(ref, wrong).score < 1


def test_single_leading_mark_on_full_choice_row_cannot_move_to_middle_option() -> None:
    labels = ["現金", "カード・電子", "振込"]
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"支払方法 {name}（○）", "value_type": "checkbox", "value": j == 0}
            for j, name in enumerate(labels)
        ]
    )
    assert ref
    ref.page_text = "Payment method  現 金  カード・電子  振込"
    complete = "[x] 現金\n[ ] カード·電子\n[ ] 振込"
    assert score_forms(ref, complete).score == 1
    partial = "[x] 現金 カード ·電子 振込"
    result = score_forms(ref, partial)
    assert {(e.item, e.cls) for e in result.events if e.charged} == {(1, "minor"), (2, "minor")}
    for wrong in (partial.replace("[x]", "[ ]"), partial.replace("[x]", ""), partial + "\n[ ] 現金"):
        assert any(e.item == 0 and e.charged for e in score_forms(ref, wrong).events)


def test_partial_circled_row_cannot_borrow_a_neighbors_mark() -> None:
    labels = ["本人", "世帯主・世帯員", "代理人"]
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"来庁者 {name}（○）", "value_type": "checkbox", "value": j == 0}
            for j, name in enumerate(labels)
        ]
    )
    assert ref
    ref.page_text = "Visitor  本人  世帯主・世帯員  代理人"
    assert score_forms(ref, "[x] 本人 [ ] 世帯主·世帯員 [ ] 代理人").score == 1
    assert score_forms(ref, "本人 [x] 世帯主·世帯員 [ ] 代理人 [ ]").score == 1
    assert score_forms(ref, "[x] 本人\n世帯主·世帯員 [ ]\n[ ] 代理人").score == 1
    repeated = "来庁者 本人 [x] 来庁者 世帯主・世帯員 [ ] 来庁者 代理人"
    assert score_forms(ref, repeated + " [ ]").score == 1
    assert {e.item for e in score_forms(ref, repeated).events if e.charged} == {0, 1, 2}
    for md in (
        "[ ] 本人 世帯主・世帯員 [x] 代理人",
        "[x] 本人 [ ] 世帯主・世帯員 [ ] 代理人\n[ ] 本人 [x] 世帯主・世帯員",
        "Visitor 本人 [ ] 世帯主・世帯員 代理人 [x]",
        "[x] 本人 世帯主・世帯員 [x] 代理人 [ ]",
        "[x] 本人 [ ] 世帯主・世帯員 [ ] 代理人\n[ ] 本人 [x] 世帯主・世帯員 [ ] 代理人",
    ):
        assert any(e.item == 1 and e.charged for e in score_forms(ref, md).events)


def test_printed_circle_hint_cannot_override_or_replace_the_option_mark() -> None:
    labels = ["支払方法 現金（○）", "支払方法 振込（○）"]
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": label, "value_type": "checkbox", "value": j == 0}
            for j, label in enumerate(labels)
        ]
    )
    assert ref
    first, second = labels
    for sep in (" ", "\n"):
        for good in (f"[x] {first}{sep}[ ] {second}", f"{first} [x]{sep}{second} [ ]"):
            assert score_forms(ref, good).score == 1
            assert score_forms(ref, good.replace("（○）", "(○)")).score == 1
            for index, wrong in enumerate((good.replace("[x]", "[ ]"), good.replace("[ ]", "[x]"))):
                assert [(e.item, e.cls) for e in score_forms(ref, wrong).events if e.charged] == [(index, "critical")]
    assert score_forms(ref, f"[x] {first}\n{second}").score < 1
    assert score_forms(ref, f"[ ] [x] {first}\n[ ] {second}").score < 1


def test_complete_unmarked_row_locates_the_captions_but_loses_every_state() -> None:
    labels = ["現金", "カード・電子", "振込"]
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"支払方法 {name}（○）", "value_type": "checkbox", "value": j == 0}
            for j, name in enumerate(labels)
        ]
    )
    assert ref
    ref.page_text = "Payment method  現 金  カード・電子  振込"
    for row in ("現金\nカード・電子 振込", "現金\nカード・電子：\n振込"):
        result = score_forms(ref, row)
        assert result.located == 3
        assert {(e.item, e.kind) for e in result.events if e.charged} == {
            (0, "checked state lost"),
            (1, "unchecked state lost"),
            (2, "unchecked state lost"),
        }
    assert score_forms(ref, "現金\n振込").located < 3
    assert score_forms(ref, "案内 現金 カード・電子 振込 受付").located < 3


def test_trailing_tick_belongs_to_the_preceding_printed_square_and_label() -> None:
    labels = ["首次登记", "变更登记"]
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": ["登记类型", label], "value_type": "checkbox", "value": j == 0}
            for j, label in enumerate(labels)
        ]
    )
    assert ref
    ref.page_text = "登记类型\n□首次登记（参见第 3 项）  □变更登记"
    line = "□首次登记（参见第 3 项） ✓ □变更登记"
    for text in (line, f"<table><tr><td>{line}</td></tr></table>"):
        assert score_forms(ref, text).score == 1
        moved = text.replace(" ✓ □变更登记", " □变更登记 ✓")
        assert {e.item for e in score_forms(ref, moved).events if e.charged} == {1, 2}
        assert score_forms(ref, text.replace("✓", "")).score < 1
        assert score_forms(ref, text.replace("✓", "[x]")).score < 1
        assert score_forms(ref, text + "\n[ ] 首次登记 [x] 变更登记").score < 1
