"""独立脚本必须能把 stdout 直接交给 JSON 解析器，第三方日志仍可见。"""

import json
import logging
import sys
from io import StringIO
from pathlib import Path
from runpy import run_path

import pytest
from click.testing import CliRunner

from pitchside_ads.common.diagnostics import diagnostics_to_stderr


@pytest.mark.parametrize("failure", [False, True])
def test_route_stdout_and_restore_previous_console_and_files(monkeypatch, tmp_path, failure):
    out, err, external = StringIO(), StringIO(), StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    logger = logging.getLogger("ultralytics")
    console = logging.StreamHandler(out)
    custom = logging.StreamHandler(external)
    dest = tmp_path / "events.txt"
    file = logging.FileHandler(dest, encoding="utf-8")
    file.name = "ultralytics.utils.set_logging"
    monkeypatch.setattr(logger, "handlers", [console, custom, file])
    monkeypatch.setattr(logger, "propagate", False)
    monkeypatch.setattr(logger, "disabled", False)
    monkeypatch.setattr(logger, "level", logging.DEBUG)

    def job():
        with diagnostics_to_stderr():
            sys.stdout.write("loading\n")
            logger.warning("warning")
            if failure:
                raise ValueError("failed")

    try:
        if failure:
            with pytest.raises(ValueError, match="failed"):
                job()
        else:
            job()
        assert console.stream is out and sys.stdout is out
        assert out.getvalue() == "" and err.getvalue() == "loading\nwarning\n"
        assert external.getvalue() == "warning\n"
    finally:
        file.close()
    assert dest.read_text(encoding="utf-8") == "warning\n"


def test_first_import_under_redirect(monkeypatch):
    out, err = StringIO(), StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    log = logging.getLogger("ultralytics")
    monkeypatch.setattr(log, "handlers", [])
    with diagnostics_to_stderr():
        handler = logging.StreamHandler(sys.stdout)
        handler.name = "ultralytics.utils.set_logging"
        log.addHandler(handler)
        sys.stdout.write("settings\n")
    assert handler.stream is out
    assert err.getvalue() == "settings\n" and not out.getvalue()


def test_benchmark_entry_outputs_one_json_document(monkeypatch):
    entry = Path(__file__).resolve().parents[2] / "scripts/benchmark_football.py"
    cli = run_path(str(entry))["main"]

    def run(*args, **kwargs):
        sys.stdout.write("third party status\n")
        return {"ok": True}

    monkeypatch.setitem(cli.callback.__globals__, "benchmark_football", run)
    monkeypatch.setitem(cli.callback.__globals__, "setup_logging", lambda: None)
    result = CliRunner().invoke(cli, ["mock", "--calibration", "fixture"])
    assert result.exit_code == 0
    assert json.loads(result.stdout) == {"ok": True}
    assert "third party status" in result.stderr
