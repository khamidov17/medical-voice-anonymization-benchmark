"""ASR-BN anonymizer daemon (VPC-2026 asrbn / deep-privacy SA-toolkit).

Loads the unified SA-toolkit anonymization model ONCE, then serves per-wav jobs
over the same stdin protocol as the project's other daemons:

    stdin:  seed<TAB>in_wav<TAB>out_wav\n
    stdout: READY\n   (once, after the model loads)
            OK\n      (per job)  or  ERROR: <message>\n

Run inside the asrbn venv (see new_3/setup/setup_asrbn.sh):
    python asrbn_daemon.py [anon_level]
where anon_level defaults to "random_per_utt" (each stream → a random target
speaker; mirrors how selection/ohnn randomize per speaker).

The model bundles a wav2vec2-VQ content bottleneck (strips identity), a TDNN-F
speaker embedder, and a HiFiGAN vocoder; `model.convert(audio, target=...)`
re-renders the content in a different speaker's voice.
"""
from __future__ import annotations

import hashlib
import os
import random
import sys
from pathlib import Path

# Protect the stdin/stdout job protocol from library chatter.
_proto_out = sys.stdout
sys.stdout = sys.stderr

import numpy as np
import soundfile as sf
import torch

INTERNAL_SR = 16000
TAG_VERSION = os.environ.get("ASRBN_TAG", "hifigan_bn_tdnnf_wav2vec2_vq_48_v1")
# VPC constant flavor uses fixed target speaker "6081".
DEFAULT_CONSTANT_SPKID = "6081"


class Wav:
    """Verbatim from VPC anonymise_dir.py — model.get_f0 expects this wrapper,
    not a bare tensor."""

    def __init__(self, w):
        self.wav = w


def _device() -> str:
    if os.environ.get("AVA_FORCE_CPU") == "1":
        return "cpu"
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA not available — the asrbn venv likely installed a CPU/incompatible "
            "torch wheel (rebuild with setup_asrbn.sh + a cu118 index). "
            "Set AVA_FORCE_CPU=1 to override intentionally."
        )
    return "cuda"


def _read_mono(path: Path):
    audio, sr = sf.read(str(path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    if sr != INTERNAL_SR:
        import resampy
        audio = resampy.resample(audio, sr, INTERNAL_SR)
    return audio, sr


def _possible_targets(model) -> list:
    """Speaker ids the vocoder can render. SA-toolkit exposes these on the model;
    fall back across the known attribute names so we don't hard-fail on a version skew."""
    for attr in ("spk", "speakers", "spk_list", "target_speakers"):
        val = getattr(model, attr, None)
        if val is None:
            continue
        try:
            ids = list(val.keys()) if hasattr(val, "keys") else list(val)
        except TypeError:
            continue
        if ids:
            return ids
    raise RuntimeError(
        "could not enumerate target speakers from the model; inspect the SA-toolkit "
        "model object and set _possible_targets() to the right attribute."
    )


def _pick_target(seed: str, targets: list):
    rng = random.Random(int(hashlib.md5(str(seed).encode()).hexdigest()[:8], 16))
    return rng.choice(targets)


def main() -> None:
    anon_level = sys.argv[1] if len(sys.argv) > 1 else "random_per_utt"
    device = _device()
    sys.stderr.write(f"[asrbn] loading {TAG_VERSION} on {device} (anon_level={anon_level})...\n")

    model = torch.hub.load(
        "deep-privacy/SA-toolkit", "anonymization",
        tag_version=TAG_VERSION,
        exit_if_new_version=False,
        force_reload=False,
        trust_repo=True,
    )
    model = model.to(device)
    model.eval()
    targets = _possible_targets(model)  # upstream: possible_targets = model.spk.copy()
    constant_id = os.environ.get("ASRBN_CONSTANT_SPKID", DEFAULT_CONSTANT_SPKID)
    sys.stderr.write(f"[asrbn] READY — {len(targets)} target speakers\n")

    _proto_out.write("READY\n")
    _proto_out.flush()

    for raw in sys.stdin:
        line = raw.strip()
        if not line or line == "EXIT":
            break
        parts = line.split("\t")
        if len(parts) != 3:
            _proto_out.write(f"ERROR: bad job line: {line!r}\n")
            _proto_out.flush()
            continue
        seed, in_wav, out_wav = parts[0], Path(parts[1]), Path(parts[2])
        try:
            if not in_wav.exists():
                raise FileNotFoundError(f"input not found: {in_wav}")
            audio_np, sr_in = _read_mono(in_wav)
            audio_1d = torch.from_numpy(audio_np).float()         # (N,)
            audio_in = audio_1d.unsqueeze(0).to(device)           # (1, N) — for convert + get_f0 (yaapt expects batch dim)

            if anon_level == "constant":
                target_spks = [constant_id]
            else:  # random_per_utt (default)
                target_spks = [_pick_target(seed, targets)]

            with torch.no_grad():
                # yaapt expects (batch, T) so pass audio_in (1,N) not audio_1d (N,)
                f0 = model.get_f0(Wav(audio_in))
                model.set_f0(f0.to(device))
                wav_conv = model.convert(audio_in, target=target_spks)

            out = wav_conv.squeeze().detach().cpu().numpy().astype(np.float32)
            if sr_in != INTERNAL_SR:
                import resampy
                out = resampy.resample(out, INTERNAL_SR, sr_in)
            out = np.clip(np.nan_to_num(out), -1.0, 1.0)
            out_wav.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_wav), out, sr_in, subtype="PCM_16")
            _proto_out.write("OK\n")
        except Exception as exc:  # noqa: BLE001
            _proto_out.write(f"ERROR: {exc}\n")
        _proto_out.flush()


if __name__ == "__main__":
    main()
