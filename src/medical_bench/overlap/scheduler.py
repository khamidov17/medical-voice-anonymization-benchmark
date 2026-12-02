"""Turn-timeline scheduling for Set B overlap simulation.

The two public entry points mirror plan §4:

  * `solve_pair_overlaps` — Step 4. Pure integer math on per-turn durations.
    Picks per-pair overlap budgets via a deterministic 2-pass greedy that
    respects the 50%-of-shorter-turn cap and reaches `actual_target` whenever
    the dialog has enough slack.

  * `schedule_timeline` — Steps 5 + 6 fused (per rev 5 / rev 4). Places each
    turn on the rendered timeline using mutually-exclusive gap-mode or
    overlap-mode (rev 5 G1 fix), and enforces the N_max simultaneous-speaker
    cap *during* the loop (rev 4 / B7 fix).

All randomness funnels through `_md5_seed` so the same `(dialog_id,
target_ratio)` always produces the same plan on any platform — see plan §8.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from medical_bench.overlap.ratio import (
    Interval,
    max_pair_overlap_samples,
    measure_actual_ratio_from_intervals,
    measure_overlapped_samples,
    total_speech_samples,
)

logger = logging.getLogger(__name__)


# Plan §4 constants.
GAP_RANGE_MIN_MS = 300
GAP_RANGE_MAX_MS = 800
DEFAULT_N_MAX = 3
JITTER_LOW = 0.6
JITTER_HIGH = 1.0


@dataclass(frozen=True)
class TurnSpec:
    """One turn to be scheduled.

    `duration_samples` is the authoritative source of truth — caller must
    have already harmonized any manifest-vs-WAV drift before reaching the
    scheduler (plan §11 failure mode #8).
    """

    index: int
    speaker_id: str
    duration_samples: int

    def __post_init__(self) -> None:
        if self.duration_samples < 0:
            raise ValueError(
                f"turn {self.index!r}: duration_samples must be ≥ 0, got "
                f"{self.duration_samples}"
            )


@dataclass(frozen=True)
class ScheduledTurn:
    """A turn that has been placed on the rendered timeline."""

    index: int
    speaker_id: str
    start_sample: int
    end_sample: int

    @property
    def duration_samples(self) -> int:
        return self.end_sample - self.start_sample

    def to_interval(self) -> Interval:
        return Interval(self.start_sample, self.end_sample)


@dataclass(frozen=True)
class SolveResult:
    """Output of `solve_pair_overlaps` (plan §4 Step 4)."""

    target_ratio: float
    achievable_ratio: float
    target_overlap_samples: int
    allocated_overlap_samples: int
    pair_overlaps: dict[int, int]  # key: i means overlap between turn i-1 and i
    candidate_pair_indices: list[int]
    total_speech_samples_value: int

    @property
    def shortfall_samples(self) -> int:
        return self.target_overlap_samples - self.allocated_overlap_samples


@dataclass(frozen=True)
class ScheduleResult:
    """Output of `schedule_timeline` (plan §4 Steps 5+6)."""

    sample_rate: int
    n_max_concurrent_speakers: int
    target_ratio: float
    achievable_ratio: float
    actual_ratio: float
    target_overlap_samples: int
    allocated_overlap_samples: int
    overlapped_samples: int
    total_speech_samples_value: int
    scheduled_turns: list[ScheduledTurn]
    n_max_backoff_pairs: list[int] = field(default_factory=list)


def _md5_seed(s: str) -> int:
    """Stable PRNG seed from a string. Same string always → same seed.

    Lifted verbatim from `voice_assignment._hash_int` but kept here so the
    overlap package has no semantic dependency on voice assignment.
    """
    return int(hashlib.md5(s.encode()).hexdigest()[:16], 16)


def _candidate_pair_indices(turns: list[TurnSpec]) -> list[int]:
    """Pair indices (i) where turn i-1 and turn i can overlap.

    Excludes:
      * `i == 0` (no predecessor)
      * same-speaker pairs (B4 fix — a speaker can't talk over themselves)
      * zero-duration turns (no overlap budget there)
    """
    out: list[int] = []
    for i in range(1, len(turns)):
        if turns[i - 1].speaker_id == turns[i].speaker_id:
            continue
        if turns[i - 1].duration_samples == 0 or turns[i].duration_samples == 0:
            continue
        out.append(i)
    return out


def solve_pair_overlaps(
    turns: list[TurnSpec],
    *,
    dialog_id: str,
    target_ratio: float,
) -> SolveResult:
    """Allocate per-pair overlap budgets via 2-pass deterministic greedy.

    Plan §4 Step 4. Raises `ValueError` if `total_speech_samples == 0`
    (plan §4 M3 zero-speech guard).
    """
    total_speech = total_speech_samples([Interval(0, t.duration_samples) for t in turns])
    if total_speech == 0:
        raise ValueError(
            f"dialog {dialog_id!r}: zero total speech (all turns have zero duration)"
        )

    candidate_idxs = _candidate_pair_indices(turns)

    # Achievable cap: 50% of shorter-turn for each candidate pair.
    pair_cap: dict[int, int] = {
        i: max_pair_overlap_samples(
            turns[i - 1].duration_samples, turns[i].duration_samples
        )
        for i in candidate_idxs
    }
    max_total_overlap = sum(pair_cap.values())
    achievable_ratio = max_total_overlap / total_speech if total_speech > 0 else 0.0

    if target_ratio > achievable_ratio + 1e-12:
        logger.warning(
            "dialog %s: target overlap %.4f unachievable, max is %.4f",
            dialog_id,
            target_ratio,
            achievable_ratio,
        )
        actual_target = achievable_ratio
    else:
        actual_target = target_ratio

    target_overlap_samples = round(actual_target * total_speech)

    pair_overlaps: dict[int, int] = {i: 0 for i in candidate_idxs}

    if not candidate_idxs or target_overlap_samples == 0:
        return SolveResult(
            target_ratio=target_ratio,
            achievable_ratio=achievable_ratio,
            target_overlap_samples=target_overlap_samples,
            allocated_overlap_samples=0,
            pair_overlaps=pair_overlaps,
            candidate_pair_indices=candidate_idxs,
            total_speech_samples_value=total_speech,
        )

    overlap_seed = _md5_seed(f"{dialog_id}::overlap::{target_ratio:.4f}")
    rng = np.random.default_rng(overlap_seed)
    shuffled = list(rng.permutation(candidate_idxs))

    remaining_budget = target_overlap_samples

    # PASS 1: jittered allocation (plan §4 Step 4 pass 1).
    for pair_idx in shuffled:
        if remaining_budget <= 0:
            break
        cap = pair_cap[pair_idx]
        jitter_frac = JITTER_LOW + (JITTER_HIGH - JITTER_LOW) * float(rng.uniform())
        amount = min(remaining_budget, int(cap * jitter_frac))
        pair_overlaps[pair_idx] = amount
        remaining_budget -= amount

    # PASS 2: top up — distribute any leftover budget to pairs with headroom.
    while remaining_budget > 0 and any(
        pair_overlaps[p] < pair_cap[p] for p in candidate_idxs
    ):
        progress = 0
        for pair_idx in shuffled:
            if remaining_budget <= 0:
                break
            headroom = pair_cap[pair_idx] - pair_overlaps[pair_idx]
            if headroom <= 0:
                continue
            add = min(remaining_budget, headroom)
            pair_overlaps[pair_idx] += add
            remaining_budget -= add
            progress += add
        if progress == 0:
            break  # no pair has headroom (shouldn't happen given the outer guard)

    allocated = sum(pair_overlaps.values())
    return SolveResult(
        target_ratio=target_ratio,
        achievable_ratio=achievable_ratio,
        target_overlap_samples=target_overlap_samples,
        allocated_overlap_samples=allocated,
        pair_overlaps=pair_overlaps,
        candidate_pair_indices=candidate_idxs,
        total_speech_samples_value=total_speech,
    )


def _max_active_in(committed: list[Interval], start: int, end: int) -> int:
    """Sweep-line: max simultaneously-active committed intervals in [start, end).

    Half-open: an interval ending at `end` does NOT count as active at `end`.
    """
    if start >= end:
        return 0
    events: list[tuple[int, int]] = []
    for iv in committed:
        s = max(iv.start_sample, start)
        e = min(iv.end_sample, end)
        if s < e:
            events.append((s, +1))
            events.append((e, -1))
    if not events:
        return 0
    # (-1) sorts before (+1) at tied positions because -1 < +1 — that matches
    # the half-open semantics (an ending interval is NOT counted at the exact
    # sample a new one begins).
    events.sort()
    max_active = active = 0
    for _pos, delta in events:
        active += delta
        if active > max_active:
            max_active = active
    return max_active


def _resolve_nmax_backoff(
    committed: list[Interval],
    tentative_start: int,
    duration: int,
    backoff_floor: int,
    n_max: int,
) -> tuple[int, bool]:
    """Find smallest start ≥ `tentative_start` that satisfies the N_max cap.

    Semantically equivalent to plan §6's `start_i += 1` walk but jumps from
    one committed-interval-end event to the next so it stays O(N_committed²)
    rather than O(duration).

    **Strictly forward-only**. The plan's
    `backoff_floor` clamp ("if start_i >= end_{i-1} + min_gap_samples:
    start_i = backoff_floor; break") only fires when the walk *crosses*
    the floor while moving forward — i.e., when `tentative_start <
    backoff_floor` (overlap-mode). In gap-mode the caller already passed
    `tentative_start = end_prev + random_gap ≥ end_prev + min_gap_samples
    = backoff_floor`, so the clamp would move the start *backward* and
    could still violate N_max. We disable the clamp in that case and let
    the walk continue forward indefinitely; it always terminates because
    eventually we walk past every committed interval's end and the cap
    is trivially satisfied (count drops to 0).

    Returns (`final_start`, `moved`). `moved == True` whenever we ended up
    strictly later than `tentative_start`.
    """
    candidate = tentative_start
    floor_active = tentative_start < backoff_floor
    while True:
        if _max_active_in(committed, candidate, candidate + duration) + 1 <= n_max:
            return candidate, candidate != tentative_start
        next_end = min(
            (iv.end_sample for iv in committed if iv.end_sample > candidate),
            default=None,
        )
        if next_end is None:
            # Defensive: max_active > 0 implies at least one committed
            # interval has end > candidate (half-open), so this branch is
            # unreachable. Return the candidate unchanged just in case.
            return candidate, candidate != tentative_start
        if floor_active and next_end >= backoff_floor:
            return backoff_floor, True
        candidate = next_end


def schedule_timeline(
    turns: list[TurnSpec],
    solve: SolveResult,
    *,
    dialog_id: str,
    sample_rate: int,
    n_max: int = DEFAULT_N_MAX,
) -> ScheduleResult:
    """Place turns on the timeline (plan §4 Steps 5+6).

    Step 5: mutually exclusive gap-mode / overlap-mode placement (rev 5 G1).
    Step 6: N_max back-off interleaved into the per-turn loop (rev 4 B7).
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
    if n_max < 1:
        raise ValueError(f"n_max must be ≥ 1, got {n_max}")

    if not turns:
        return ScheduleResult(
            sample_rate=sample_rate,
            n_max_concurrent_speakers=n_max,
            target_ratio=solve.target_ratio,
            achievable_ratio=solve.achievable_ratio,
            actual_ratio=0.0,
            target_overlap_samples=0,
            allocated_overlap_samples=0,
            overlapped_samples=0,
            total_speech_samples_value=0,
            scheduled_turns=[],
        )

    gap_seed = _md5_seed(f"{dialog_id}::gaps::{solve.target_ratio:.4f}")
    gap_rng = np.random.default_rng(gap_seed)

    min_gap_samples = int(GAP_RANGE_MIN_MS / 1000.0 * sample_rate)
    max_gap_samples = int(GAP_RANGE_MAX_MS / 1000.0 * sample_rate)

    scheduled: list[ScheduledTurn] = []
    committed: list[Interval] = []
    backoffs: list[int] = []

    # Turn 0 anchors the timeline.
    t0 = turns[0]
    s0 = ScheduledTurn(
        index=t0.index,
        speaker_id=t0.speaker_id,
        start_sample=0,
        end_sample=t0.duration_samples,
    )
    scheduled.append(s0)
    committed.append(s0.to_interval())

    for i in range(1, len(turns)):
        ti = turns[i]
        end_prev = scheduled[i - 1].end_sample
        cur_overlap = solve.pair_overlaps.get(i, 0)

        if cur_overlap > 0:
            # Overlap mode: interruption — turn i starts BEFORE turn i-1 ends.
            # No silence gap is added (you can't pause and interrupt at the
            # same moment).
            tentative_start = end_prev - cur_overlap
        else:
            # Gap mode: natural inter-turn pause. Sample inclusive of upper
            # bound because rng.integers high-arg is exclusive.
            cur_gap = int(gap_rng.integers(min_gap_samples, max_gap_samples + 1))
            tentative_start = end_prev + cur_gap

        backoff_floor = end_prev + min_gap_samples
        final_start, backed_off = _resolve_nmax_backoff(
            committed,
            tentative_start=tentative_start,
            duration=ti.duration_samples,
            backoff_floor=backoff_floor,
            n_max=n_max,
        )
        if backed_off:
            logger.warning(
                "dialog %s: N_max=%d forced back-off on pair (%d, %d)",
                dialog_id,
                n_max,
                i - 1,
                i,
            )
            backoffs.append(i)

        st = ScheduledTurn(
            index=ti.index,
            speaker_id=ti.speaker_id,
            start_sample=final_start,
            end_sample=final_start + ti.duration_samples,
        )
        scheduled.append(st)
        committed.append(st.to_interval())

    intervals = [s.to_interval() for s in scheduled]
    overlapped = measure_overlapped_samples(intervals)
    total = solve.total_speech_samples_value
    actual_ratio = overlapped / total if total > 0 else 0.0

    # Sanity: scheduler should reach the solver's allocation within rounding,
    # except when N_max back-offs reduce realized overlap. Use this for an
    # informative log, NOT for failing the dialog.
    if not backoffs:
        drift = abs(overlapped - solve.allocated_overlap_samples)
        if drift > 1:
            logger.warning(
                "dialog %s: actual_overlap_samples=%d differs from allocated=%d "
                "by %d samples (no N_max back-off was triggered)",
                dialog_id,
                overlapped,
                solve.allocated_overlap_samples,
                drift,
            )

    return ScheduleResult(
        sample_rate=sample_rate,
        n_max_concurrent_speakers=n_max,
        target_ratio=solve.target_ratio,
        achievable_ratio=solve.achievable_ratio,
        actual_ratio=actual_ratio,
        target_overlap_samples=solve.target_overlap_samples,
        allocated_overlap_samples=solve.allocated_overlap_samples,
        overlapped_samples=overlapped,
        total_speech_samples_value=total,
        scheduled_turns=scheduled,
        n_max_backoff_pairs=backoffs,
    )


def schedule_dialog(
    turns: Iterable[TurnSpec],
    *,
    dialog_id: str,
    target_ratio: float,
    sample_rate: int,
    n_max: int = DEFAULT_N_MAX,
) -> ScheduleResult:
    """Convenience wrapper: solve + schedule in one call.

    Most callers (pipeline + tests) only ever need the combined result. The
    solve and schedule entry points stay public for tests that want to
    inspect intermediate state.
    """
    turn_list = list(turns)
    solve = solve_pair_overlaps(
        turn_list, dialog_id=dialog_id, target_ratio=target_ratio
    )
    return schedule_timeline(
        turn_list,
        solve,
        dialog_id=dialog_id,
        sample_rate=sample_rate,
        n_max=n_max,
    )
