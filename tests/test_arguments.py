"""Command-line arguments that used to be accepted and then behaved badly."""

from __future__ import annotations

import subprocess
import sys

import pytest

from conftest import ROOT


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
    return subprocess.run(
        [sys.executable, "-m", "mcp_tether", *args],
        capture_output=True, text=True, timeout=20, env=env, stdin=subprocess.DEVNULL,
    )


@pytest.mark.parametrize("sub", ["run", "wrap"])
@pytest.mark.parametrize("value", ["0", "0s", "0ms", "0.0m"])
def test_idle_zero_is_refused(sub: str, value: str) -> None:
    # `--idle 0` hibernated the server ~13 ms after it spawned, before the client said anything.
    tail = ["--", sys.executable, "-c", "pass"] if sub == "run" else ["--tether-command", "/abs/t", "--file", "/nonexistent.json"]
    r = _cli(sub, "--idle", value, *tail)
    assert r.returncode == 2
    assert "must be greater than zero" in r.stderr


@pytest.mark.parametrize("sub", ["run", "wrap"])
@pytest.mark.parametrize("value", ["-1", "-5"])
def test_negative_restart_is_refused(sub: str, value: str) -> None:
    tail = ["--", sys.executable, "-c", "pass"] if sub == "run" else ["--tether-command", "/abs/t", "--file", "/nonexistent.json"]
    r = _cli(sub, f"--restart={value}", *tail)
    assert r.returncode == 2
    assert "must be 0 or more" in r.stderr


def test_restart_not_a_number_still_a_clean_error() -> None:
    r = _cli("run", "--restart", "x", "--", sys.executable, "-c", "pass")
    assert r.returncode == 2
    assert "not a whole number" in r.stderr


def test_valid_idle_and_zero_restart_still_accepted() -> None:
    r = _cli("run", "--idle", "1s", "--restart", "0", "--", sys.executable, "-c", "pass")
    assert r.returncode == 0, r.stderr


# --- wrap/unwrap: inputs that used to write a broken config or read as a clean result ----------

_CONFIG = '{"mcpServers": {"a": {"command": "echo", "args": ["x"]}, "r": {"url": "http://x"}}}'


@pytest.mark.parametrize("value", ["/nonexistent/mcp-tether", "relative/not-there", "", "'unclosed"])
def test_tether_command_must_be_an_executable_file(tmp_path, value: str) -> None:  # type: ignore[no-untyped-def]
    # `wrap --write --tether-command /typo` pointed every server at a binary that does not exist.
    cfg = tmp_path / "c.json"
    cfg.write_text(_CONFIG)
    r = _cli("wrap", "--file", str(cfg), "--write", "--tether-command", value)
    assert r.returncode == 2
    assert "tether-command" in r.stderr
    assert cfg.read_text() == _CONFIG  # untouched, and no backup written
    assert [p.name for p in tmp_path.iterdir()] == ["c.json"]


def test_tether_command_not_executable_is_refused(tmp_path) -> None:  # type: ignore[no-untyped-def]
    cfg, tool = tmp_path / "c.json", tmp_path / "tool"
    cfg.write_text(_CONFIG)
    tool.write_text("#!/bin/sh\n")  # exists, mode 0644
    r = _cli("wrap", "--file", str(cfg), "--tether-command", str(tool))
    assert r.returncode == 2 and "not an executable file" in r.stderr


def test_tether_command_relative_is_made_absolute(tmp_path) -> None:  # type: ignore[no-untyped-def]
    cfg, tool = tmp_path / "c.json", tmp_path / "tool"
    cfg.write_text(_CONFIG)
    tool.write_text("#!/bin/sh\n")
    tool.chmod(0o755)
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
    r = subprocess.run(
        [sys.executable, "-m", "mcp_tether", "wrap", "--file", "c.json", "--write", "--tether-command", "./tool"],
        capture_output=True, text=True, timeout=20, env=env, cwd=tmp_path, stdin=subprocess.DEVNULL,
    )
    assert r.returncode == 0, r.stderr
    assert str(tool) in cfg.read_text()  # absolute, so it still works from any client cwd


@pytest.mark.parametrize("mode", ["wrap", "unwrap"])
def test_unknown_server_name_is_an_error(tmp_path, mode: str) -> None:  # type: ignore[no-untyped-def]
    # A mistyped --server printed "(no stdio servers)" / "Nothing to do." and exited 0.
    cfg = tmp_path / "c.json"
    cfg.write_text(_CONFIG)
    extra = ["--tether-command", sys.executable] if mode == "wrap" else []
    r = _cli(mode, "--file", str(cfg), "--server", "typo", "--write", *extra)
    assert r.returncode == 2
    assert "no server named 'typo'" in r.stderr and "known: a, r" in r.stderr
    assert cfg.read_text() == _CONFIG


def test_unknown_server_name_blocks_writes_to_the_other_files(tmp_path) -> None:  # type: ignore[no-untyped-def]
    # One known and one mistyped name: refuse before touching any file.
    cfg = tmp_path / "c.json"
    cfg.write_text(_CONFIG)
    r = _cli("wrap", "--file", str(cfg), "--server", "a", "--server", "typo", "--write", "--tether-command", sys.executable)
    assert r.returncode == 2 and cfg.read_text() == _CONFIG


def test_known_server_name_still_works_even_if_remote_or_already_tethered(tmp_path) -> None:  # type: ignore[no-untyped-def]
    cfg = tmp_path / "c.json"
    cfg.write_text(_CONFIG)
    r = _cli("wrap", "--file", str(cfg), "--server", "r", "--tether-command", sys.executable)
    assert r.returncode == 0 and "remote server" in r.stdout
    r = _cli("unwrap", "--file", str(cfg), "--server", "a")  # exists, just not tethered
    assert r.returncode == 0 and "Nothing to do" in r.stdout


# --- durations written into client configs must be ones `run` accepts back -------------------


@pytest.mark.parametrize("seconds", [1e6, 1_234_567.0, 1e-5, 1e-7, 0.0001234567, 259_201.0, 123_456_789.123])
def test_fmt_duration_never_uses_exponent_notation(seconds: float) -> None:
    # `{:g}` printed 1000000 as '1e+06s'; `run --idle 1e+06s` is "not a duration".
    from mcp_tether.cli import fmt_duration, parse_duration

    text = fmt_duration(seconds)
    assert "e" not in text.lower()
    assert parse_duration(text) == pytest.approx(seconds, rel=1e-6)


@pytest.mark.parametrize("value", ["1000000", "0.00001", "1234567"])
def test_wrap_writes_durations_that_run_accepts(tmp_path, value: str) -> None:  # type: ignore[no-untyped-def]
    # Before: wrap --idle 1000000 wrote "1e+06s" into the client config, and the client's next
    # restart launched `mcp-tether run --idle 1e+06s ...`, which exits 2 before starting the server.
    import json

    cfg = tmp_path / "c.json"
    cfg.write_text(_CONFIG)
    r = _cli("wrap", "--file", str(cfg), "--server", "a", "--idle", value, "--grace", value,
             "--write", "--tether-command", sys.executable)
    assert r.returncode == 0, r.stderr
    args = json.loads(cfg.read_text())["mcpServers"]["a"]["args"]
    assert args[0] == "run"
    sep = args.index("--")
    probe = _cli("run", *args[1:sep], "--", sys.executable, "-c", "pass")
    assert probe.returncode == 0, probe.stderr


def test_absurdly_long_number_is_not_a_duration() -> None:
    # float("9" * 400) is inf: --grace inf would never close the server, and wrap would write "infs".
    r = _cli("run", "--grace", "9" * 400, "--", sys.executable, "-c", "pass")
    assert r.returncode == 2
    assert "not a duration" in r.stderr
