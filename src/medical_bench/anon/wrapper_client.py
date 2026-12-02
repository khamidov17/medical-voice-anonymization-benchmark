"""Persistent daemon client for cloned-anon — loads models once per GPU worker."""

from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path


class _Daemon:
    """One long-lived subprocess per GPU. Reads seed/in/out jobs from stdin."""

    def __init__(self, python: Path, daemon_script: Path, root: Path, method: str, env: dict):
        self._lock = threading.Lock()
        self.proc = subprocess.Popen(
            [str(python), str(daemon_script), method],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,  # inherited → goes to shard log file
            cwd=str(root),
            env=env,
        )
        # Block until daemon signals it has loaded all models.
        line = self._readline(timeout_s=300)
        if line != "READY":
            self.proc.kill()
            raise RuntimeError(f"daemon did not start: {line!r}")

    def _readline(self, timeout_s: int) -> str:
        result: list[str] = []
        exc: list[BaseException] = []

        def _read():
            try:
                result.append(self.proc.stdout.readline().decode().strip())
            except Exception as e:
                exc.append(e)

        t = threading.Thread(target=_read, daemon=True)
        t.start()
        t.join(timeout_s)
        if exc:
            raise exc[0]
        if not result:
            raise TimeoutError(f"daemon readline timed out after {timeout_s}s")
        return result[0]

    def run(self, seed: str, in_wav: str, out_wav: str, timeout_s: int) -> None:
        with self._lock:
            self.proc.stdin.write(f"{seed}\t{in_wav}\t{out_wav}\n".encode())
            self.proc.stdin.flush()
            line = self._readline(timeout_s=timeout_s)
        if line != "OK":
            raise RuntimeError(f"daemon returned: {line}")

    def alive(self) -> bool:
        return self.proc.poll() is None


_daemons: dict[str, _Daemon] = {}
_global_lock = threading.Lock()


def _key(root: str, method: str) -> str:
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    return f"{root}:{method}:{gpu}"


def run_anon(
    method: str,
    in_wav: Path | str,
    out_wav: Path | str,
    cloned_anon_root: Path | str,
    *,
    timeout_s: int = 1800,
    seed: str | int,
) -> None:
    root = Path(cloned_anon_root)
    python = root / ".venv" / "bin" / "python"
    daemon_script = root / "wrapper_daemon.py"

    # Fall back to original subprocess-per-call mode if daemon script missing.
    if not daemon_script.exists():
        env = dict(os.environ)
        env["AVA_CLONED_ANON_SEED"] = str(seed)
        subprocess.run(
            [str(python), str(root / "wrapper.py"), method, str(in_wav), str(out_wav)],
            cwd=str(root),
            env=env,
            check=True,
            timeout=timeout_s,
        )
        return

    key = _key(str(root), method)
    env = dict(os.environ)
    # Allow the daemon to use a different GPU than the orchestrator (e.g. when the
    # anonymizer model is too large to share a GPU with WeSep/TSE). If
    # ANON_DAEMON_CUDA_VISIBLE_DEVICES is set, override CUDA_VISIBLE_DEVICES in the
    # daemon's env only — the orchestrator keeps the original value.
    daemon_gpu = os.environ.get("ANON_DAEMON_CUDA_VISIBLE_DEVICES")
    if daemon_gpu is not None:
        env = {**env, "CUDA_VISIBLE_DEVICES": daemon_gpu}

    with _global_lock:
        d = _daemons.get(key)
        if d is None or not d.alive():
            d = _Daemon(python, daemon_script, root, method, env)
            _daemons[key] = d

    d.run(str(seed), str(in_wav), str(out_wav), timeout_s)
