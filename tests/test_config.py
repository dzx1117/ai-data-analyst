from dataclasses import replace
from pathlib import Path

from app.config import load_settings


def test_placeholder_key_counts_as_missing():
    settings = replace(load_settings(), api_key="sk-your-key-here")
    assert settings.has_api_key is False
    assert settings.masked_key == "***missing***"


def test_empty_key_counts_as_missing():
    assert replace(load_settings(), api_key="").has_api_key is False


def test_real_looking_key_counts_as_configured():
    settings = replace(load_settings(), api_key="sk-" + "a" * 32)
    assert settings.has_api_key is True
    # 掩码里绝不能出现密钥内容
    assert "aaaa" not in settings.masked_key


def test_defaults_are_sane():
    settings = load_settings()
    assert settings.max_steps >= 1
    assert settings.exec_timeout >= 1
    assert settings.base_url.startswith("http")
    assert isinstance(settings.runs_dir, Path)
