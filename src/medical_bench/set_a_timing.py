"""Single source of truth for set_a inter-turn silence gaps.

set_a is a sequential, single-speaker-per-turn concatenation with a deterministic
silence gap inserted BEFORE every turn except the first. The exact gap is needed in
three places that MUST agree byte-for-byte, or set_a reference timelines silently
desync from the audio (corrupting DER and tcpWER):

  * scripts/synth_set_a.py        — BUILT set_a with these gaps
  * eval/reference_rttm.py        — rebuilds the ground-truth RTTM for DER
  * scripts/compute_tcpwer.py     — rebuilds the reference segments for tcpWER

Keeping the logic here (pure: hashlib + numpy only, no torch / audio I/O) means those
three import the identical implementation instead of hand-copying it.
"""

from __future__ import annotations

import hashlib

GAP_MIN_MS = 300  # per-turn-boundary silence min
GAP_MAX_MS = 800  # per-turn-boundary silence max


def _md5_seed(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest()[:16], 16)


def gap_samples(dialog_id: str, turn_index: int, sample_rate: int) -> int:
    """Deterministic inter-turn silence in samples.

    Seeded by the RAW dialog_id (e.g. 'mts_dialog::train::382') and the turn's own
    ``index`` field — NOT its position in a (possibly filtered) list. Applied before
    every turn except the first (see scripts/synth_set_a.py).
    """
    import numpy as np

    seed = _md5_seed(f"{dialog_id}::gap::{turn_index}::seta")
    rng = np.random.default_rng(seed)
    gap_ms = int(rng.integers(GAP_MIN_MS, GAP_MAX_MS + 1))
    return int(gap_ms / 1000.0 * sample_rate)
