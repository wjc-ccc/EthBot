import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_agent_main_script_does_not_shadow_stdlib_types():
    """直接执行 agent/main.py 时，agent/types 不能挡住标准库 types。"""
    result = subprocess.run(
        [sys.executable, str(ROOT / "agent" / "main.py"), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert "MappingProxyType" not in result.stderr
    assert result.returncode == 0
    assert "--cli" in result.stdout


def test_main_loads_nested_runtime_config(tmp_path, monkeypatch):
    import json
    from agent import main
    from logging import loggingTool
    path = tmp_path / "runtime.json"
    path.write_text(json.dumps({"use_memory": False,
        "gateway_config": {"workers": 3}}), encoding="utf-8")
    captured = []
    monkeypatch.setattr(loggingTool, "setup_logging", lambda: None)
    monkeypatch.setattr(main, "build_runtime", lambda config: config)
    monkeypatch.setattr(main, "_run_cli", captured.append)
    monkeypatch.setattr(sys, "argv", ["main.py", "--cli", "--config", str(path)])
    main.main()
    config, = captured
    assert config.use_memory is False
    assert config.gateway_config.workers == 3


@pytest.mark.parametrize("switches, expected", [
    ([], True),
    (["--no-use-memory"], False),
    (["--no-use-memory", "--use-memory"], True),
])
def test_http_startup_passes_effective_switches_to_runtime(monkeypatch, switches, expected):
    from agent import main
    from logging import loggingTool

    captured = []
    monkeypatch.setattr(loggingTool, "setup_logging", lambda: None)
    monkeypatch.setattr(main, "build_runtime", lambda config: config)
    monkeypatch.setattr(main, "_run_http", lambda runtime, **kwargs: captured.append((runtime, kwargs)))
    monkeypatch.setattr(sys, "argv", ["main.py", "--port", "9000", "--no-enable-memory-debug", *switches])
    main.main()
    (config, http_options), = captured
    assert config.use_memory == expected
    assert http_options == {"port": 9000, "enable_memory_debug": False}


def test_main_permission_mode_cli_flag_overrides_config_default_mode(tmp_path, monkeypatch):
    import json
    from agent import main
    from logging import loggingTool

    path = tmp_path / "runtime.json"
    path.write_text(
        json.dumps(
            {
                "use_memory": False,
                "permissions": {
                    "default_mode": "plan",
                    "allow": ["bash(pytest *)"],
                    "deny": ["read_file(**/.env)"],
                },
            }
        ),
        encoding="utf-8",
    )
    captured = []
    monkeypatch.setattr(loggingTool, "setup_logging", lambda: None)
    monkeypatch.setattr(main, "build_runtime", lambda config: config)
    monkeypatch.setattr(main, "_run_cli", captured.append)
    monkeypatch.setattr(
        sys,
        "argv",
        ["main.py", "--cli", "--config", str(path), "--permission-mode", "acceptEdits"],
    )
    main.main()
    config, = captured
    assert config.permissions is not None
    assert config.permissions.default_mode == "acceptEdits"
    assert config.permissions.allow == ("bash(pytest *)",)
    assert config.permissions.deny == ("read_file(**/.env)",)
