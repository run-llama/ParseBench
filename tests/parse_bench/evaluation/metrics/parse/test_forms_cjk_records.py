"""Numbered bilingual controls retain their owner across repeated headings."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_paired_rows_preserve_each_owners_phonetic_name_and_marks() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": f"No.{i} {title}",
                "value_type": "checkbox" if isinstance(value, bool) else "text",
                "value": value,
            }
            for i, entries in [(1, ("ナツ", "夏", True, None)), (2, ("フユ", "冬", False, "秋"))]
            for title, value in zip(("読み（名前）", "名前 Name", "種類 赤（○）", "別名"), entries, strict=True)
        ]
    )
    assert ref
    md = (
        '<table><tr><th rowspan="2">No</th><th>読み Reading</th>'
        '<th rowspan="2">種類 Type</th><th rowspan="2">別名 Alias</th></tr>'
        "<tr><th>名前 Name</th></tr>"
        '<tr><td rowspan="2">1</td><td>ナツ</td><td rowspan="2">[x] 赤 Red [ ] 青 Blue</td><td rowspan="2"></td></tr>'
        "<tr><td>夏</td></tr>"
        '<tr><td rowspan="2">2</td><td>フユ</td><td rowspan="2">[ ] 赤 Red [x] 青 Blue</td><td rowspan="2">秋</td></tr>'
        "<tr><td>冬</td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    for wrong in [
        md.replace("ナツ", "夏"),
        md.replace(">夏<", ">冬<"),
        md.replace("[x] 赤", "[ ] 赤"),
        md.replace('2"></td>', '2">秋</td>'),
        md.replace(">2<", ">1<"),
        md.translate(str.maketrans("ナツフユ", "フユナツ")),
        md.replace("[ ] 赤", "赤"),
        md + md,
    ]:
        assert score_forms(ref, wrong).score < 1


def test_numbered_bilingual_options_reject_wrong_or_duplicate_marks() -> None:
    ref = reference_from_rules(
        [
            {
                "type": "form_field",
                "label": f"{n} {title} {choice}",
                "value_type": "checkbox",
                "value": (n == 3) == (choice == "有"),
            }
            for n, title in [(3, "資格"), (4, "登録")]
            for choice in ["有", "無"]
        ]
    )
    assert ref
    md = "3 資格 Qualified: [x] 有 Yes ・ / [ ] 無 No\n4 登録 Registration\n[ ] 有 Yes ・ / [x] 無 No"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("[x] 有", "[ ] 有")).score < 1
    assert score_forms(ref, md + " [x] 無 No").score < 1
    assert score_forms(ref, md.replace("[x] 無", "無")).score < 1
    assert score_forms(ref, md.replace("[x] 有 Yes ・ / [ ] 無", "[ ] 有 Yes ・ / [x] 無")).score < 1
    assert score_forms(ref, md.replace("4 登録", "4 資格")).score < 1
