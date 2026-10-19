from app.parser import extract_code, extract_final, strip_code


def test_extracts_tagged_block():
    reply = "先看看数据：\n```python\nprint(df.shape)\n```\n"
    assert extract_code(reply) == "print(df.shape)"


def test_extracts_untagged_block():
    assert extract_code("```\nprint(1)\n```") == "print(1)"


def test_takes_last_block_when_several():
    reply = "```python\nprint(1)\n```\n改一下：\n```python\nprint(2)\n```"
    assert extract_code(reply) == "print(2)"


def test_handles_truncated_fence():
    assert extract_code("```python\nprint(1)\n") == "print(1)"


def test_ignores_non_python_language():
    assert extract_code("```sql\nSELECT 1\n```") is None


def test_final_answer_halfwidth_colon():
    assert extract_final("FINAL_ANSWER: 1234.5") == "1234.5"


def test_final_answer_fullwidth_colon_and_bold():
    assert extract_final("**FINAL_ANSWER：** 上海") == "上海"


def test_final_answer_strips_trailing_period():
    assert extract_final("FINAL_ANSWER: 上海。") == "上海"


def test_no_final_answer_returns_none():
    assert extract_final("```python\nprint(1)\n```") is None


def test_tilde_fence_is_supported():
    assert extract_code("~~~python\nprint(1)\n~~~") == "print(1)"


def test_final_answer_inside_code_block_is_ignored():
    # 代码里打印这个标记不能导致循环提前结束
    reply = '```python\nprint("FINAL_ANSWER: 42")\n```'
    assert extract_final(reply) is None
    assert extract_code(reply) is not None


def test_strip_code_removes_block_and_marker():
    text = strip_code("我想想\n```python\nprint(1)\n```\nFINAL_ANSWER: 42")
    assert "```" not in text
    assert "42" not in text
    assert "我想想" in text
