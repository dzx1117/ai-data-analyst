from dataclasses import replace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import server.main as main_module
from app.config import load_settings


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main_module, "_UPLOAD_DIR", tmp_path / "datasets")
    monkeypatch.setattr(main_module, "_ASK_DIR", tmp_path / "asks")
    return TestClient(main_module.app)


def test_health_never_returns_the_key(client):
    body = client.get("/api/health").json()
    assert body["ok"] is True
    assert "sk-" not in str(body)
    assert isinstance(body["api_key_configured"], bool)


def test_upload_rejects_unsupported_format(client):
    resp = client.post("/api/upload", files={"file": ("report.zip", b"PK\x03\x04")})
    assert resp.status_code == 400
    assert "不支持" in resp.json()["detail"]


PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


def test_upload_accepts_image(client, monkeypatch):
    monkeypatch.setattr(
        main_module, "settings", replace(load_settings(), vision_api_key="")
    )
    resp = client.post("/api/upload", files={"file": ("shot.png", PNG, "image/png")})
    assert resp.status_code == 200

    body = resp.json()
    assert body["kind"] == "image"
    assert body["format"] == "图片"
    assert body["columns"] == []
    assert body["vision_configured"] is False  # 测试环境没有配视觉密钥


def test_upload_rejects_a_fake_image(client):
    resp = client.post(
        "/api/upload", files={"file": ("shot.png", b"not really a png")}
    )
    assert resp.status_code == 400
    assert "不是有效的图片" in resp.json()["detail"]


def test_upload_accepts_multiple_tables(client):
    resp = client.post(
        "/api/upload",
        files=[
            (
                "files",
                ("orders.csv", "id,city,pay\n1,上海,10\n2,北京,20\n".encode(), "text/csv"),
            ),
            ("files", ("customers.csv", "id,name\n1,张三\n".encode(), "text/csv")),
        ],
    )
    assert resp.status_code == 200

    body = resp.json()
    assert body["kind"] == "table"
    assert body["table_count"] == 2
    assert [table["name"] for table in body["tables"]] == ["orders", "customers"]
    assert body["rows"] == 2  # 第一张表的行数，前端用它做预览
    assert "customers" in body["profile"]


def test_upload_accepts_pdf_table(client, tmp_path):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle

    path = tmp_path / "report.pdf"
    table = Table([["city", "amount"], ["Shanghai", "1"]])
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 1, colors.black)]))
    SimpleDocTemplate(str(path), pagesize=A4).build([table])

    resp = client.post("/api/upload", files={"file": ("report.pdf", path.read_bytes())})
    assert resp.status_code == 200
    body = resp.json()
    assert body["kind"] == "table"
    assert body["columns"] == ["city", "amount"]


def test_upload_rejects_image_mixed_with_tables(client):
    resp = client.post(
        "/api/upload",
        files=[
            ("files", ("a.csv", b"x\n1\n", "text/csv")),
            ("files", ("shot.png", PNG, "image/png")),
        ],
    )
    assert resp.status_code == 400
    assert "图片只能单张上传" in resp.json()["detail"]


def test_ask_image_without_vision_key_returns_503(client, monkeypatch):
    dataset_id = client.post(
        "/api/upload", files={"file": ("shot.png", PNG, "image/png")}
    ).json()["dataset_id"]
    monkeypatch.setattr(
        main_module,
        "settings",
        replace(
            load_settings(),
            api_key="sk-" + "x" * 30,
            vision_api_key="",
        ),
    )

    resp = client.post(
        "/api/ask", json={"dataset_id": dataset_id, "question": "图里是什么？"}
    )
    assert resp.status_code == 503
    assert "VISION_API_KEY" in resp.json()["detail"]


def test_upload_rejects_empty_file(client):
    resp = client.post("/api/upload", files={"file": ("empty.csv", b"   ")})
    assert resp.status_code == 400


def test_upload_accepts_csv(client):
    csv_bytes = "city,pay_amount\n上海,10\n北京,20\n".encode("utf-8")
    resp = client.post("/api/upload", files={"file": ("orders.csv", csv_bytes)})
    assert resp.status_code == 200

    body = resp.json()
    assert body["rows"] == 2
    assert body["columns"] == ["city", "pay_amount"]
    assert body["format"] == "CSV"
    assert len(body["dataset_id"]) == 32
    assert "pay_amount" in body["profile"]


def test_upload_accepts_excel(client, tmp_path):
    path = tmp_path / "orders.xlsx"
    pd.DataFrame({"city": ["上海", "北京"], "pay_amount": [10, 20]}).to_excel(
        path, index=False
    )
    resp = client.post(
        "/api/upload",
        files={
            "file": (
                "orders.xlsx",
                path.read_bytes(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert resp.status_code == 200

    body = resp.json()
    assert body["format"] == "Excel"
    assert body["rows"] == 2
    assert body["columns"] == ["city", "pay_amount"]


def test_ask_without_api_key_returns_503(client, monkeypatch):
    monkeypatch.setattr(
        main_module, "settings", replace(load_settings(), api_key="")
    )
    csv_bytes = "a\n1\n".encode("utf-8")
    dataset_id = client.post(
        "/api/upload", files={"file": ("x.csv", csv_bytes)}
    ).json()["dataset_id"]

    resp = client.post("/api/ask", json={"dataset_id": dataset_id, "question": "多少行？"})
    assert resp.status_code == 503
    assert "DEEPSEEK_API_KEY" in resp.json()["detail"]


def test_unknown_dataset_returns_404(client):
    resp = client.post("/api/ask", json={"dataset_id": "0" * 32, "question": "多少行？"})
    assert resp.status_code == 404


def test_chart_path_traversal_is_rejected(client):
    resp = client.get("/api/asks/" + "0" * 32 + "/charts/..%2F..%2Fsecret.png")
    assert resp.status_code == 404


def test_index_page_is_served(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "AI 数据分析 Agent" in resp.text
