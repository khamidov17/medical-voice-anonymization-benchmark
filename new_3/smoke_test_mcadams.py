#!/usr/bin/env python
"""Local end-to-end check of the McAdams engine (no GPU, no models).

Generates a short synthetic vowel-like signal, anonymizes it, and asserts the
output is finite, same-length, non-silent, and changed from the input. Also
checks the seed -> coefficient mapping is deterministic and in-range.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import soundfile as sf

from engines import mcadams


def main() -> int:
    sr = 16000
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False)
    # Two formant-ish resonances + harmonics so LPC has structure to shift.
    sig = (0.5 * np.sin(2 * np.pi * 120 * t)
           + 0.3 * np.sin(2 * np.pi * 700 * t)
           + 0.2 * np.sin(2 * np.pi * 1220 * t)).astype(np.float32)
    sig *= 0.8 / (np.max(np.abs(sig)) + 1e-9)

    with tempfile.TemporaryDirectory() as td:
        ip = Path(td) / "in.wav"
        op = Path(td) / "out.wav"
        sf.write(str(ip), sig, sr, subtype="PCM_16")

        mcadams.anonymize_file(ip, op, seed="dialog::oracle::SPK_0")
        out, sr_out = sf.read(str(op))

    assert sr_out == sr, f"sr changed: {sr_out}"
    assert np.all(np.isfinite(out)), "non-finite output"
    assert abs(len(out) - len(sig)) <= sr * 0.05, f"length drift: {len(out)} vs {len(sig)}"
    assert np.sqrt(np.mean(out**2)) > 1e-4, "output is silent"
    n = min(len(out), len(sig))
    assert not np.allclose(out[:n], sig[:n], atol=1e-3), "output identical to input"

    c1 = mcadams.coeff_from_seed("dialog::oracle::SPK_0")
    c2 = mcadams.coeff_from_seed("dialog::oracle::SPK_0")
    c3 = mcadams.coeff_from_seed("dialog::oracle::SPK_1")
    assert c1 == c2, "coeff not deterministic"
    assert c1 != c3, "coeff identical across speakers (collision)"
    assert mcadams.MC_COEFF_MIN <= c1 < mcadams.MC_COEFF_MAX, f"coeff out of range: {c1}"

    print(f"[PASS] McAdams engine OK — coeff(SPK_0)={c1:.4f} coeff(SPK_1)={c3:.4f}, "
          f"in_rms={np.sqrt(np.mean(sig**2)):.4f} out_rms={np.sqrt(np.mean(out**2)):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
