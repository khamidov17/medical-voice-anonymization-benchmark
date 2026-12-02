"""Injectable anonymization wrapper for the three new_3 engines.

`process_dialog` (existing pipeline) accepts a `wrapper` object with a
`run_anon(engine, in_wav, out_wav, cloned_anon_root, *, timeout_s, seed)` method
(see medical_bench/anon/pipeline.py:_call_wrapper). This class IS that object,
so the entire existing diarize / TSE / mask / remix pipeline is reused unchanged
— only the per-stream anonymizer is swapped.

Engines:
  mcadams  — in-process DSP (no model, no subprocess).
  asrbn    — subprocess daemon in the asrbn venv (stdin protocol).
  seedvc   — the OFFICIAL seed-vc CLI (inference_v2.py) run per stream, unchanged.

The asrbn daemon speaks the exact protocol the project already uses
(`seed<TAB>in<TAB>out` -> `OK`), mirroring medical_bench/anon/wrapper_client.py.
Seed-VC is driven entirely through its own inference_v2.py CLI — no custom
integration code touches the model.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import threading
from pathlib import Path

# Seed-VC CLI defaults (overridable via env). Match the documented recommendations.
SEEDVC_DIFFUSION_STEPS = int(os.environ.get("SEEDVC_DIFFUSION_STEPS", "25"))
SEEDVC_INTELLIGIBILITY_CFG = float(os.environ.get("SEEDVC_INTELLIGIBILITY_CFG", "0.7"))
SEEDVC_SIMILARITY_CFG = float(os.environ.get("SEEDVC_SIMILARITY_CFG", "0.7"))

HERE = Path(__file__).resolve().parent


class _Daemon:
    """One long-lived engine subprocess; serialized stdin/stdout job protocol."""

    def __init__(self, python: Path, script: Path, cwd: Path, env: dict, args: list[str]):
        self._lock = threading.Lock()
        self.proc = subprocess.Popen(
            [str(python), str(script), *args],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None,
            cwd=str(cwd), env=env,
        )
        line = self._readline(timeout_s=600)
        if line != "READY":
            self.proc.kill()
            raise RuntimeError(f"daemon did not start: {line!r}")

    def _readline(self, timeout_s: int) -> str:
        result: list[str] = []
        exc: list[BaseException] = []

        def _read():
            try:
                result.append(self.proc.stdout.readline().decode().strip())
            except Exception as e:  # noqa: BLE001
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


class New3Wrapper:
    """Dispatches the injected `engine` string to one of the three new methods."""

    def __init__(
        self,
        *,
        asrbn_python: Path | None = None,
        asrbn_anon_level: str = "random_per_utt",
        seedvc_python: Path | None = None,
        seedvc_repo: Path | None = None,
    ):
        # Make paths absolute (subprocesses set cwd elsewhere) but DO NOT use
        # .resolve(): a venv's bin/python is a symlink to the base interpreter, and
        # resolving it would launch the base python -> the venv's site-packages
        # (torch, etc.) wouldn't be active. os.path.abspath keeps the symlink.
        self.asrbn_python = Path(os.path.abspath(asrbn_python)) if asrbn_python else None
        self.asrbn_anon_level = asrbn_anon_level
        self.seedvc_python = Path(os.path.abspath(seedvc_python)) if seedvc_python else None
        self.seedvc_repo = Path(os.path.abspath(seedvc_repo)) if seedvc_repo else None
        self._daemons: dict[str, _Daemon] = {}
        self._lock = threading.Lock()

    def _daemon_for(self, engine: str) -> _Daemon:
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        key = f"{engine}:{gpu}"
        with self._lock:
            d = self._daemons.get(key)
            if d is not None and d.alive():
                return d
            # The orchestrator runs in a DIFFERENT venv than the engine daemons.
            # Strip vars that would make the engine venv's python load the
            # orchestrator's (or a base conda) site-packages instead of its own,
            # and force its own site only — otherwise imports like `munch` that
            # live only in the engine venv go missing.
            env = {k: v for k, v in os.environ.items()
                   if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP")}
            env["PYTHONNOUSERSITE"] = "1"
            if engine == "asrbn":
                if not self.asrbn_python:
                    raise RuntimeError("asrbn engine needs --asrbn-python")
                d = _Daemon(self.asrbn_python, HERE / "engines" / "asrbn_daemon.py",
                            cwd=HERE, env=env, args=[self.asrbn_anon_level])
            else:
                raise ValueError(f"no daemon for engine {engine!r}")
            self._daemons[key] = d
            return d

    def _run_seedvc_cli(self, in_wav: str, out_wav: str, timeout_s: int) -> None:
        """Anonymize one stream with the OFFICIAL seed-vc inference_v2.py CLI.

        Runs `python inference_v2.py --source S --target S --output DIR
        --anonymization-only true ...` from inside the seed-vc repo (so the repo's
        own `modules` import as upstream intends), then takes the single wav it
        writes and resamples it to the stream's sample rate for the remix.
        seed is intentionally not threaded in — the official CLI exposes no seed.
        """
        import librosa
        import numpy as np
        import soundfile as sf

        if not (self.seedvc_python and self.seedvc_repo):
            raise RuntimeError("seedvc engine needs --seedvc-python and --seedvc-repo")
        target_sr = sf.info(in_wav).samplerate
        env = {k: v for k, v in os.environ.items()
               if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP")}
        env["PYTHONNOUSERSITE"] = "1"
        with tempfile.TemporaryDirectory(prefix="seedvc_") as td:
            cmd = [
                str(self.seedvc_python), "inference_v2.py",
                "--source", in_wav, "--target", in_wav, "--output", td,
                "--anonymization-only", "true",
                "--diffusion-steps", str(SEEDVC_DIFFUSION_STEPS),
                "--intelligibility-cfg-rate", str(SEEDVC_INTELLIGIBILITY_CFG),
                "--similarity-cfg-rate", str(SEEDVC_SIMILARITY_CFG),
            ]
            proc = subprocess.run(cmd, cwd=str(self.seedvc_repo), env=env,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                  timeout=timeout_s)
            if proc.returncode != 0:
                raise RuntimeError(f"seed-vc CLI failed (rc={proc.returncode}): "
                                   f"{proc.stderr.decode(errors='replace')[-600:]}")
            outs = sorted(Path(td).glob("*.wav"))
            if not outs:
                raise RuntimeError("seed-vc CLI produced no output wav")
            audio, sr = sf.read(str(outs[0]))
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            audio = audio.astype("float32")
            if sr != target_sr:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
            audio = np.clip(np.nan_to_num(audio), -1.0, 1.0).astype("float32")
            Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_wav), audio, target_sr, subtype="PCM_16")

    def run_anon(self, engine, in_wav, out_wav, cloned_anon_root, *, timeout_s=1800, seed):
        # cloned_anon_root is part of the existing wrapper contract; unused here.
        if engine == "mcadams":
            from engines import mcadams  # lazy: only mcadams runs need librosa
            mcadams.anonymize_file(in_wav, out_wav, seed=str(seed))
            return
        if engine == "asrbn":
            self._daemon_for(engine).run(str(seed), str(in_wav), str(out_wav), timeout_s)
            return
        if engine == "seedvc":
            self._run_seedvc_cli(str(in_wav), str(out_wav), timeout_s)
            return
        raise ValueError(f"unknown new_3 engine: {engine!r}")
