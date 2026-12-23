"""Printed row numbers and owner positions in multilingual forms."""

from parse_bench.evaluation.metrics.parse.forms_v2 import reference_from_rules, score_forms


def test_line_number_and_caption_must_agree_even_when_amounts_repeat() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": f"第{line}行 费用", "value_type": "text", "value": amount}
            for line, amount in [("3", "0.00"), ("12", "114.30"), ("20", None)]
        ]
    )
    assert ref
    md = "| 一、费用 | 12 | 114.30 |\n| 费用（含税） | 3 | 0.00 |\n| 费用 | 20 | |"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("20 | |", "20 | 114.30 |")).score < 1
    assert score_forms(ref, md.replace("114.30", "0.00")).score < 1
    assert score_forms(ref, md.replace("费用（含税）", "其他")).score < 1
    assert score_forms(ref, md.replace(" 3 ", " 4 ")).score < 1
    assert score_forms(ref, md + "\n| 费用 | 12 | 0.00 |").score < 1


def test_owner_keeps_phone_components_and_signature_separate_from_furigana() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "2 申請人2 (4) 電話（局番）", "value_type": "text", "value": "0256"},
            {"type": "form_field", "label": "2 申請人1 (5) 氏名", "value_type": "signature", "value": True},
            {"type": "form_field", "label": "2 申請人1 (5) フリガナ", "value_type": "text", "value": "イノウエ"},
        ]
    )
    assert ref
    md = (
        '<table><tr><td rowspan="2">2 申請人</td><td>(4) 電話</td><td>012-4567-0000</td><td>012-0256-1111</td></tr>'
        "<tr><td>(5) 氏名</td><td>フリガナ イノウエ 井上</td><td>フリガナ モリ 森</td></tr></table>"
    )
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("井上", "[___]")).score < 1
    assert score_forms(ref, md.replace("井上", "")).score < 1
    assert score_forms(ref, md.replace("0256", "4567").replace("4567-0000", "0256-0000")).score < 1
    assert score_forms(ref, md.replace("2 申請人", "3 申請人")).score < 1


def test_phonetic_line_does_not_replace_name_on_following_line() -> None:
    ref = reference_from_rules(
        [
            {"type": "form_field", "label": "8 氏名", "value_type": "text", "value": "井上"},
            {"type": "form_field", "label": "8 フリガナ", "value_type": "text", "value": "イノウエ"},
        ]
    )
    assert ref
    md = "## 8 申請人の氏名\n氏名 フリガナ イノウエ\n井上"
    assert score_forms(ref, md).score == 1
    assert score_forms(ref, md.replace("井上", "森")).score < 1
    assert score_forms(ref, md.replace("8", "9")).score < 1
