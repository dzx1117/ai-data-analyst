import os

import pytest

from app.sandbox import LocalSandbox


@pytest.fixture
def box_factory(tiny_csv, tmp_path):
    def make(timeout: float = 20.0) -> LocalSandbox:
        return LocalSandbox(tiny_csv, tmp_path / "work", timeout=timeout)

    return make


def test_executes_code_and_loads_dataframe(box_factory):
    with box_factory() as box:
        result = box.run("print(df.shape)")
    assert result.ok
    assert "(4, 5)" in result.stdout


def test_state_persists_between_steps(box_factory):
    with box_factory() as box:
        first = box.run("x = 21")
        second = box.run("print(x * 2)")
    assert first.ok and second.ok
    assert "42" in second.stdout


def test_last_expression_is_captured(box_factory):
    with box_factory() as box:
        result = box.run("df['pay_amount'].sum()")
    assert result.ok
    assert "100.0" in result.result_repr


def test_runtime_error_is_captured_not_raised(box_factory):
    with box_factory() as box:
        result = box.run("1 / 0")
        after = box.run("print('still alive')")
    assert not result.ok
    assert result.error_type == "ZeroDivisionError"
    assert "ZeroDivisionError" in result.error
    assert after.ok and "still alive" in after.stdout


def test_syntax_error_is_captured(box_factory):
    with box_factory() as box:
        result = box.run("def broken(:\n    pass")
    assert not result.ok
    assert result.error_type == "SyntaxError"


def test_system_exit_does_not_kill_the_worker(box_factory):
    with box_factory() as box:
        result = box.run("raise SystemExit(3)")
        after = box.run("print('alive')")
    assert not result.ok
    assert after.ok


def test_timeout_kills_and_restarts(tmp_path, tiny_csv):
    box = LocalSandbox(tiny_csv, tmp_path / "work", timeout=2)
    try:
        result = box.run("while True:\n    pass")
        assert not result.ok
        assert result.error_type == "TimeoutError"
        # 重启后 df 会被重新加载
        after = box.run("print(len(df))")
        assert after.ok and "4" in after.stdout
    finally:
        box.close()


def test_figure_is_saved(box_factory, tmp_path):
    with box_factory() as box:
        result = box.run(
            "plt.bar(['a', 'b'], [1, 2])\n"
            "plt.title('test')\n"
            "plt.show()"
        )
    assert result.ok
    assert result.charts
    assert (tmp_path / "work" / result.charts[0]).is_file()


def test_zeros_do_not_create_charts(box_factory):
    with box_factory() as box:
        result = box.run("print(1)")
    assert result.ok
    assert result.charts == []


def test_network_is_blocked(box_factory):
    with box_factory() as box:
        result = box.run("import socket\nsocket.socket()")
    assert not result.ok
    assert result.error_type == "OSError"


def test_input_does_not_eat_the_protocol(box_factory):
    with box_factory() as box:
        result = box.run("input('name? ')")
        after = box.run("print('protocol ok')")
    assert not result.ok
    assert result.error_type == "EOFError"
    assert after.ok and "protocol ok" in after.stdout


def test_api_key_is_not_in_child_environment(box_factory, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-should-never-leak")
    with box_factory() as box:
        result = box.run("import os\nprint(os.environ.get('DEEPSEEK_API_KEY'))")
    assert result.ok
    assert "None" in result.stdout
    assert "sk-should-never-leak" not in result.stdout


def test_variable_manifest(box_factory):
    with box_factory() as box:
        result = box.run("total = df['pay_amount'].sum()\nprint(total)")
    assert result.ok
    assert "total" in result.variables
    assert "df" in result.variables
    assert result.variables["df"].startswith("DataFrame")


def test_working_directory_is_the_run_dir(box_factory, tmp_path):
    with box_factory() as box:
        result = box.run("import os\nprint(os.getcwd())")
    assert result.ok
    assert os.path.basename(str(tmp_path / "work")) in result.stdout
