"""DIHARD III overlap-ratio math.

Two responsibilities:

1. **Validate target ratios** — `parse_target_ratio` rejects garbage early so
   the CLI driver fails before opening any audio.

2. **Measure actual overlap** — `measure_actual_ratio_from_intervals` walks
   the scheduled `[start_sample, end_sample)` intervals and returns
   `overlapped_speech_samples / total_speech_samples` following the DIHARD III
   `OVL` convention: every output sample with ≥2 simultaneously active
   speakers contributes ONCE to the numerator (i.e., 3-way overlap is not
   double-counted as "two overlapping pairs"). See plan §3.

Both helpers operate in **sample units** (integers). The float conversion to
the user-facing ratio happens last; intermediate math stays exact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


# Fixed by the benchmark protocol.
VALID_TARGET_RATIOS: tuple[float, ...] = (0.0, 0.05, 0.20)


@dataclass(frozen=True)
class Interval:
    """A scheduled turn interval on the rendered timeline.

    `start_sample` is inclusive, `end_sample` is exclusive (the standard
    half-open convention — turn duration in samples = end - start).
    """

    start_sample: int
    end_sample: int

    def __post_init__(self) -> None:
        if self.start_sample < 0:
            raise ValueError(f"start_sample must be ≥ 0, got {self.start_sample}")
        if self.end_sample < self.start_sample:
            raise ValueError(
                f"end_sample ({self.end_sample}) must be ≥ start_sample "
                f"({self.start_sample})"
            )

    @property
    def duration_samples(self) -> int:
        return self.end_sample - self.start_sample


def parse_target_ratio(value: float) -> float:
    """Validate and canonicalize a target overlap ratio.

    Accepts only values close to one of `VALID_TARGET_RATIOS` (rev 6 lock).
    `close` here means absolute tolerance 1e-9 — we want to reject 0.06 as
    "not in the protocol-fixed set" but tolerate 0.0500000001 from JSON parsing.

    Raises `ValueError` for NaN, negative, >1.0, or not in the locked set.
    """
    if not isinstance(value, (int, float)):
        raise ValueError(f"target ratio must be numeric, got {type(value).__name__}")
    f = float(value)
    if math.isnan(f):
        raise ValueError("target ratio is NaN")
    if f < 0.0 or f > 1.0:
        raise ValueError(f"target ratio must be in [0.0, 1.0], got {f}")
    for canonical in VALID_TARGET_RATIOS:
        if abs(f - canonical) < 1e-9:
            return canonical
    raise ValueError(
        f"target ratio {f} not in locked set "
        f"{VALID_TARGET_RATIOS} (see docs/phase-4-overlap-plan.md §1)"
    )


def measure_overlapped_samples(intervals: list[Interval]) -> int:
    """Count output samples covered by ≥2 intervals (DIHARD III §OVL).

    Sweep-line algorithm: for each unique boundary, track the active count
    and accumulate the length of any segment where active ≥ 2. O(N log N)
    on the number of intervals, irrespective of timeline length.

    Returns 0 for empty input, single intervals, or fully-disjoint intervals.
    A 3-way overlap region of length L contributes L (not 2L) — the metric
    is "number of samples with ≥2 active speakers", not the integral of
    per-sample active count.
    """
    if not intervals:
        return 0

    # Build (position, +1/-1) events. Start at +1, end at -1.
    events: list[tuple[int, int]] = []
    for iv in intervals:
        if iv.duration_samples <= 0:
            continue  # zero-length contributes nothing
        events.append((iv.start_sample, +1))
        events.append((iv.end_sample, -1))

    if not events:
        return 0

    # Sort by position; on tie, -1 before +1 so an interval ending at the
    # exact sample another begins does NOT count as overlapping.
    events.sort(key=lambda e: (e[0], e[1]))

    overlapped = 0
    active = 0
    prev_pos = events[0][0]
    for pos, delta in events:
        if active >= 2 and pos > prev_pos:
            overlapped += pos - prev_pos
        active += delta
        prev_pos = pos
    return overlapped


def total_speech_samples(intervals: list[Interval]) -> int:
    """Sum each interval's duration. NOT a function of overlap — fixed by
    the per-turn source audio lengths. See plan §3.
    """
    return sum(iv.duration_samples for iv in intervals)


def measure_actual_ratio_from_intervals(intervals: list[Interval]) -> float:
    """Return `overlapped_speech_samples / total_speech_samples` (DIHARD III).

    Empty intervals or all-zero-duration intervals return 0.0 (not NaN). This
    is the ground-truth measurement function — Phase 4 uses it both at
    render-time (to populate `timing.json.actual_overlap_ratio`) and at QA
    time (`verify_set_b.py`). Important: it must NOT use waveform VAD; the
    scheduled intervals are authoritative.
    """
    total = total_speech_samples(intervals)
    if total <= 0:
        return 0.0
    return measure_overlapped_samples(intervals) / total


def max_pair_overlap_samples(dur_a: int, dur_b: int) -> int:
    """Per-pair cap: 50% of the shorter of the two adjacent turn durations.

    Floor rounding ensures we never request more than physically achievable.
    See plan §4 Step 3.
    """
    if dur_a < 0 or dur_b < 0:
        raise ValueError(f"durations must be non-negative, got ({dur_a}, {dur_b})")
    return min(dur_a, dur_b) // 2
