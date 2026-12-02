from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from medical_bench.anon import wrapper_client


def test_run_anon_subprocess_shape(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = []

    def fake_run(argv, cwd, env, check, timeout):
        calls.append((argv, cwd, env, check, timeout))
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(wrapper_client.subprocess, "run", fake_run)
    root = tmp_path / "cloned-anon"
    root.mkdir()
    wrapper_client.run_anon("selection", "in.wav", "out.wav", root, timeout_s=1800, seed="abc")

    argv, cwd, env, check, timeout = calls[0]
    assert argv == [
        str(root / ".venv" / "bin" / "python"),
        str(root / "wrapper.py"),
        "selection",
        "in.wav",
        "out.wav",
    ]
    assert cwd == str(root)
    assert env["AVA_CLONED_ANON_SEED"] == "abc"
    assert check is True
    assert timeout == 1800


def test_run_anon_propagates_called_process_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def fake_run(*args, **kwargs):
        raise subprocess.CalledProcessError(1, ["x"])

    monkeypatch.setattr(wrapper_client.subprocess, "run", fake_run)
    with pytest.raises(subprocess.CalledProcessError):
        wrapper_client.run_anon("selection", "in.wav", "out.wav", tmp_path, seed="1")


def test_run_anon_propagates_timeout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def fake_run(*args, **kwargs):
        raise subprocess.TimeoutExpired(["x"], timeout=2)

    monkeypatch.setattr(wrapper_client.subprocess, "run", fake_run)
    with pytest.raises(subprocess.TimeoutExpired):
        wrapper_client.run_anon("selection", "in.wav", "out.wav", tmp_path, timeout_s=2, seed="1")
