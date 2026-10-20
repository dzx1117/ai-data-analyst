"""多格式读取的单元测试。

这些测试保证 UI 上写的"什么表格都能传"是真的：每一种格式都
真的被读成了 DataFrame，而不是只换了提示文案。
"""

import json

import pandas as pd
import pytest

from app.loaders import UnsupportedFormat, is_supported, load_table
from app.sandbox import LocalSandbox

FRAME = pd.DataFrame(
    {
        "city": ["上海", "北京", "杭州"],
        "pay_amount": ["10.5", "20.0", "30.25"],
    }
)


# ---------------------------------------------------------------------------
# 分隔文本
# ---------------------------------------------------------------------------
def test_reads_utf8_csv(tmp_path):
    path = tmp_path / "a.csv"
    FRAME.to_csv(path, index=False, encoding="utf-8-sig")
    got = load_table(path)
    assert list(got.columns) == ["city", "pay_amount"]
    assert len(got) == 3


def test_reads_semicolon_csv_with_gbk_encoding(tmp_path):
    path = tmp_path / "b.csv"
    path.write_bytes(FRAME.to_csv(index=False, sep=";").encode("gb18030"))
    got = load_table(path)
    assert list(got.columns) == ["city", "pay_amount"]
    assert got.iloc[0]["city"] == "上海"


def test_reads_tsv(tmp_path):
    path = tmp_path / "c.tsv"
    FRAME.to_csv(path, index=False, sep="\t")
    got = load_table(path)
    assert list(got.columns) == ["city", "pay_amount"]


def test_reads_pipe_delimited_txt(tmp_path):
    path = tmp_path / "d.txt"
    FRAME.to_csv(path, index=False, sep="|")
    got = load_table(path)
    assert list(got.columns) == ["city", "pay_amount"]


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------
def test_reads_json_array(tmp_path):
    path = tmp_path / "e.json"
    path.write_text(FRAME.to_json(orient="records"), encoding="utf-8")
    got = load_table(path)
    assert list(got.columns) == ["city", "pay_amount"]
    assert len(got) == 3


def test_reads_json_with_data_key(tmp_path):
    path = tmp_path / "f.json"
    path.write_text(
        json.dumps({"code": 0, "data": FRAME.to_dict(orient="records")}),
        encoding="utf-8",
    )
    got = load_table(path)
    assert list(got.columns) == ["city", "pay_amount"]


def test_reads_json_lines(tmp_path):
    path = tmp_path / "g.jsonl"
    lines = "\n".join(
        json.dumps(row) for row in FRAME.to_dict(orient="records")
    )
    path.write_text(lines, encoding="utf-8")
    got = load_table(path)
    assert list(got.columns) == ["city", "pay_amount"]
    assert len(got) == 3


def test_reads_a_json_file_that_is_really_json_lines(tmp_path):
    path = tmp_path / "h.json"
    lines = "\n".join(
        json.dumps(row) for row in FRAME.to_dict(orient="records")
    )
    path.write_text(lines, encoding="utf-8")
    got = load_table(path)
    assert len(got) == 3


# ---------------------------------------------------------------------------
# Excel / 列式 / HTML
# ---------------------------------------------------------------------------
def test_reads_excel_first_sheet(tmp_path):
    path = tmp_path / "i.xlsx"
    FRAME.to_excel(path, index=False)
    got = load_table(path)
    assert list(got.columns) == ["city", "pay_amount"]
    assert got.iloc[1]["city"] == "北京"


def test_reads_excel_by_sheet_index(tmp_path):
    path = tmp_path / "j.xlsx"
    with pd.ExcelWriter(path) as writer:
        FRAME.to_excel(writer, sheet_name="first", index=False)
        FRAME.head(1).to_excel(writer, sheet_name="second", index=False)
    got = load_table(path, sheet=1)
    assert len(got) == 1


def test_reads_parquet(tmp_path):
    path = tmp_path / "k.parquet"
    FRAME.to_parquet(path, index=False)
    got = load_table(path)
    assert list(got.columns) == ["city", "pay_amount"]


def test_reads_feather(tmp_path):
    path = tmp_path / "l.feather"
    FRAME.to_feather(path)
    got = load_table(path)
    assert list(got.columns) == ["city", "pay_amount"]


def test_reads_first_html_table(tmp_path):
    path = tmp_path / "m.html"
    path.write_text(
        "<html><body>" + FRAME.to_html(index=False) + "</body></html>",
        encoding="utf-8",
    )
    got = load_table(path)
    assert list(got.columns) == ["city", "pay_amount"]
    assert len(got) == 3


# ---------------------------------------------------------------------------
# 边界
# ---------------------------------------------------------------------------
def test_unsupported_suffix_is_rejected(tmp_path):
    path = tmp_path / "n.pdf"
    path.write_bytes(b"%PDF-1.4")
    assert not is_supported(path)
    with pytest.raises(UnsupportedFormat):
        load_table(path)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_table(tmp_path / "nope.csv")


def test_empty_file_raises(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_bytes(b"")
    with pytest.raises(ValueError):
        load_table(path)


# ---------------------------------------------------------------------------
# 端到端：沙箱子进程也要能读非 CSV
# ---------------------------------------------------------------------------
def test_worker_loads_an_excel_file(tmp_path):
    path = tmp_path / "tiny.xlsx"
    pd.DataFrame({"a": [1, 2, 3]}).to_excel(path, index=False)

    box = LocalSandbox(path, tmp_path / "work", timeout=30)
    try:
        result = box.run("print(int(df['a'].sum()))")
    finally:
        box.close()

    assert result.ok, result.error
    assert "6" in result.stdout
