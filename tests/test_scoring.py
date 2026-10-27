from scoring import check, parse_date, parse_number


def test_number_tolerance():
    assert check("1234.56", 1234.56, "number", 0.01)
    assert check("约 1234.5 元", 1234.56, "number", 0.1)
    assert not check("1200", 1234.56, "number", 0.01)


def test_number_with_thousands_separator():
    assert parse_number("1,234,567.8 元") == 1234567.8


def test_ratio_accepts_fraction_form():
    # 标准答案 32.5（百分数），模型写了 0.325
    assert check("0.325", 32.5, "ratio", 0.1)
    assert check("32.5%", 32.5, "ratio", 0.1)


def test_category_containment():
    assert check("上海", "上海", "category")
    assert check("最高的城市是上海。", "上海", "category")
    assert not check("北京", "上海", "category")


def test_list_set_comparison_is_order_insensitive():
    expected = ["奶茶", "快餐", "火锅"]
    assert check("快餐、奶茶、火锅", expected, "list")
    assert check("火锅，快餐，奶茶", expected, "list")
    assert not check("快餐、奶茶", expected, "list")


def test_list_rejects_long_explanation():
    expected = ["奶茶", "快餐", "火锅"]
    answer = "奶茶、快餐、火锅、甜点、水果、西式简餐，这几个都不错"
    assert not check(answer, expected, "list")


def test_date_formats():
    assert parse_date("2025-03-05") == "2025-03-05"
    assert parse_date("2025年3月5日") == "2025-03-05"
    assert check("2025/03/05", "2025-03-05", "date")


def test_none_and_refusal_fail():
    assert not check(None, 1, "number", 0)
    assert not check("无法回答：数据里没有这个字段", 1, "number", 0)


def test_negated_text_is_not_a_match():
    assert not check("最高的城市不是上海。", "上海", "category")
    assert not check("这并不是北京", "北京", "category")
    # 否定之后又给出正确说法时，仍应按正确说法判对
    assert check("不是北京，是上海。", "上海", "category")
    assert not check("不是 1234.56 元", 1234.56, "number", 0.01)
    assert check("不是 1200 元，是 1234.56 元", 1234.56, "number", 0.01)


def test_list_numbers_match_whole_tokens_not_substrings():
    # 曾经 "1" 会命中 "10"
    assert not check("10", ["1"], "list")
    assert check("10", ["10"], "list")
    assert check("上海、10", ["上海", "10"], "list")


def test_negated_list_item_is_not_accepted():
    assert not check("上海、不是北京", ["上海", "北京"], "list")
