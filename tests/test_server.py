import os
from dataclasses import replace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import server.main as main_module
from app.config import PROVIDER_ENV, load_settings


@pytest.fixture
def anon_client(tmp_path, monkeypatch):
    monkeypatch.setattr(main_module, "_UPLOAD_DIR", tmp_path / "datasets")
    monkeypatch.setattr(main_module, "_ASK_DIR", tmp_path / "asks")
    # 限流器是模块级的，跨测试累计会让后面的登录莫名其妙被 429
    main_module._login_limiter.reset_all()
    yield TestClient(main_module.app)
    main_module._login_limiter.reset_all()


@pytest.fixture
def client(anon_client):
    credentials = {
        "username": main_module.settings.app_username,
        "password": main_module.settings.app_password,
    }
    resp = anon_client.post("/api/login", json=credentials)
    assert resp.status_code == 200
    return anon_client


@pytest.fixture
def providers_env(tmp_path, monkeypatch):
    keys = list(PROVIDER_ENV.values())
    original_env = {key: os.environ.get(key) for key in keys}
    original_settings = main_module.settings
    path = tmp_path / "providers.json"
    monkeypatch.setattr(main_module, "_PROVIDERS_FILE", path)
    try:
        yield path
    finally:
        for key, value in original_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        main_module.settings = original_settings


def test_health_never_returns_the_key(client):
    body = client.get("/api/health").json()
    assert body["ok"] is True
    assert "sk-" not in str(body)
    assert isinstance(body["api_key_configured"], bool)


def test_private_api_requires_login(anon_client):
    assert anon_client.get("/api/me").status_code == 401
    resp = anon_client.post(
        "/api/upload", files={"file": ("a.csv", b"x\n1\n")}
    )
    assert resp.status_code == 401


def test_login_flow(anon_client):
    credentials = {
        "username": main_module.settings.app_username,
        "password": main_module.settings.app_password,
    }
    wrong = dict(credentials, password=credentials["password"] + "-wrong")
    assert anon_client.post("/api/login", json=wrong).status_code == 401

    resp = anon_client.post("/api/login", json=credentials)
    assert resp.status_code == 200
    assert resp.json()["username"] == credentials["username"]

    me = anon_client.get("/api/me")
    assert me.status_code == 200
    assert me.json()["username"] == credentials["username"]

    assert anon_client.post("/api/logout").status_code == 200
    assert anon_client.get("/api/me").status_code == 401


def test_login_with_non_ascii_credentials_is_rejected_not_crashed(anon_client):
    # compare_digest 对非 ASCII 的 str 会抛 TypeError，曾经变成 500。
    assert (
        anon_client.post(
            "/api/login", json={"username": "张三", "password": "anything"}
        ).status_code
        == 401
    )
    assert (
        anon_client.post(
            "/api/login",
            json={"username": "admin", "password": "密码"},
        ).status_code
        == 401
    )


def test_login_rate_limit_blocks_even_correct_password(anon_client):
    credentials = {
        "username": main_module.settings.app_username,
        "password": main_module.settings.app_password,
    }
    wrong = dict(credentials, password="definitely-wrong")
    for _ in range(main_module._login_limiter.max_failures):
        assert anon_client.post("/api/login", json=wrong).status_code == 401

    blocked = anon_client.post("/api/login", json=credentials)
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) > 0
    # 被限流期间连正确密码也不放行
    assert anon_client.post("/api/login", json=credentials).status_code == 429


def test_successful_login_does_not_consume_failure_quota(anon_client):
    credentials = {
        "username": main_module.settings.app_username,
        "password": main_module.settings.app_password,
    }
    for _ in range(main_module._login_limiter.max_failures - 1):
        anon_client.post("/api/login", json=dict(credentials, password="nope"))
    assert anon_client.post("/api/login", json=credentials).status_code == 200
    # 成功一次就清零，之前那几次失败不会再导致下一轮被挡
    assert anon_client.post("/api/login", json=credentials).status_code == 200


def test_providers_crud_and_activate(client, providers_env):
    listing = client.get("/api/providers").json()
    assert listing["providers"] == []
    assert listing["active"] == ""

    created = client.post(
        "/api/providers",
        json={
            "name": "测试供应商",
            "base_url": "https://example.com/v1",
            "api_key": "sk-" + "x" * 30,
            "model": "test-model",
            "vision_base_url": "",
            "vision_model": "",
            "vision_api_key": "",
        },
    )
    assert created.status_code == 201
    body = created.json()
    assert "sk-" not in str(body)  # 密钥不回传
    provider = body["providers"][0]
    assert provider["has_api_key"] is True
    provider_id = provider["id"]

    activated = client.post(f"/api/providers/{provider_id}/activate")
    assert activated.status_code == 200
    assert activated.json()["active"] == provider_id
    assert main_module.settings.model == "test-model"
    assert os.environ["DEEPSEEK_BASE_URL"] == "https://example.com/v1"

    # 编辑时 api_key 留空表示保留原值
    updated = client.put(
        f"/api/providers/{provider_id}",
        json={
            "name": "改名",
            "base_url": "https://example.com/v1",
            "api_key": "",
            "model": "test-model-2",
            "vision_base_url": "",
            "vision_model": "",
            "vision_api_key": "",
        },
    )
    assert updated.status_code == 200
    assert updated.json()["current"]["model"] == "test-model-2"
    assert main_module.settings.model == "test-model-2"
    assert os.environ["DEEPSEEK_API_KEY"] == "sk-" + "x" * 30

    removed = client.delete(f"/api/providers/{provider_id}")
    assert removed.status_code == 200
    assert removed.json()["providers"] == []


@pytest.fixture
def baseline_env(monkeypatch):
    """固定一份可预测的 .env 基线，避免测试依赖本机真实密钥。"""
    from app import config

    baseline = {env: None for env in PROVIDER_ENV.values()}
    baseline["DEEPSEEK_MODEL"] = "baseline-model"
    monkeypatch.setattr(config, "_ENV_BASELINE", baseline)
    return baseline


def test_first_provider_is_activated_automatically(client, providers_env, baseline_env):
    body = client.post(
        "/api/providers",
        json={
            "name": "测试供应商",
            "base_url": "https://example.com/v1",
            "api_key": "sk-" + "x" * 30,
            "model": "first-model",
        },
    ).json()
    assert body["active"] == body["providers"][0]["id"]
    assert main_module.settings.model == "first-model"


def test_deleting_active_provider_restores_env_baseline(
    client, providers_env, baseline_env
):
    provider = client.post(
        "/api/providers",
        json={
            "name": "带视觉的供应商",
            "base_url": "https://example.com/v1",
            "api_key": "sk-" + "x" * 30,
            "model": "vision-provider-model",
            "vision_base_url": "https://vision.example.com/v1",
            "vision_model": "vision-provider",
            "vision_api_key": "vision-" + "x" * 30,
        },
    ).json()["providers"][0]

    assert os.environ["VISION_MODEL"] == "vision-provider"
    assert client.delete(f"/api/providers/{provider['id']}").status_code == 200

    # 删掉当前供应商后应该回到 .env，而不是继续用它留下的环境变量。
    assert main_module.settings.model == "baseline-model"
    assert os.environ["DEEPSEEK_MODEL"] == "baseline-model"
    assert "VISION_MODEL" not in os.environ
    assert "VISION_API_KEY" not in os.environ
    assert "DEEPSEEK_BASE_URL" not in os.environ
    assert main_module.settings.vision_api_key == ""


def test_switching_provider_clears_previous_vision_settings(
    client, providers_env, baseline_env
):
    first = client.post(
        "/api/providers",
        json={
            "name": "A",
            "base_url": "https://a.example.com/v1",
            "api_key": "sk-" + "a" * 30,
            "model": "model-a",
            "vision_model": "vision-a",
            "vision_api_key": "vision-" + "a" * 30,
        },
    ).json()["providers"][0]
    second = client.post(
        "/api/providers",
        json={
            "name": "B",
            "base_url": "https://b.example.com/v1",
            "api_key": "sk-" + "b" * 30,
            "model": "model-b",
        },
    ).json()["providers"][1]

    assert client.post(f"/api/providers/{first['id']}/activate").status_code == 200
    assert os.environ["VISION_MODEL"] == "vision-a"

    assert client.post(f"/api/providers/{second['id']}/activate").status_code == 200
    # B 没有视觉配置，A 的视觉模型/密钥不能残留。
    assert "VISION_MODEL" not in os.environ
    assert "VISION_API_KEY" not in os.environ
    assert main_module.settings.model == "model-b"
    assert main_module.settings.vision_api_key == ""


def test_provider_validation(client, providers_env):
    resp = client.post(
        "/api/providers", json={"name": "", "base_url": "", "model": ""}
    )
    assert resp.status_code == 422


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
    assert "只能单张上传" in resp.json()["detail"]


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


def test_delete_dataset_removes_server_files(client):
    body = client.post(
        "/api/upload", files={"file": ("orders.csv", b"city,pay\nA,1\nB,2\n")}
    ).json()
    dataset_id = body["dataset_id"]
    directory = main_module._UPLOAD_DIR / dataset_id
    assert directory.is_dir()

    resp = client.delete(f"/api/datasets/{dataset_id}")
    assert resp.status_code == 200
    assert resp.json()["ok"] is True
    assert not directory.exists()

    # 再删一次是 404（前端据此把本地残留记录也清掉）
    assert client.delete(f"/api/datasets/{dataset_id}").status_code == 404


def test_delete_dataset_rejects_unknown_ids(client):
    assert client.delete("/api/datasets/" + "0" * 32).status_code == 404
    assert client.delete("/api/datasets/not-a-valid-id").status_code == 404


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
    assert "小x数据分析助手" in resp.text
