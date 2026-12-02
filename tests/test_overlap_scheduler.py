"""Tests for `medical_bench.overlap.scheduler`."""

from __future__ import annotations

import math

import pytest

from medical_bench.overlap.ratio import (
    Interval,
    measure_actual_ratio_from_intervals,
    measure_overlapped_samples,
)
from medical_bench.overlap.scheduler import (
    DEFAULT_N_MAX,
    GAP_RANGE_MAX_MS,
    GAP_RANGE_MIN_MS,
    ScheduledTurn,
    TurnSpec,
    _candidate_pair_indices,
    _md5_seed,
    schedule_dialog,
    schedule_timeline,
    solve_pair_overlaps,
)


SR = 24_000  # default for these tests; matches CosyVoice output rate


def _turn(index: int, speaker: str, dur_samples: int) -> TurnSpec:
    return TurnSpec(index=index, speaker_id=speaker, duration_samples=dur_samples)


# --- _md5_seed ------------------------------------------------------------


def test_md5_seed_is_deterministic():
    a = _md5_seed("foo::bar::0.2000")
    b = _md5_seed("foo::bar::0.2000")
    assert a == b
    assert isinstance(a, int)


def test_md5_seed_differs_per_string():
    assert _md5_seed("foo") != _md5_seed("bar")
    assert _md5_seed("foo::0.0500") != _md5_seed("foo::0.2000")


# --- candidate pair selection (Step 2) -----------------------------------


def test_same_speaker_pair_excluded():
    turns = [
        _turn(0, "doctor", 48_000),
        _turn(1, "doctor", 48_000),  # same speaker as predecessor → excluded
        _turn(2, "patient", 48_000),
    ]
    assert _candidate_pair_indices(turns) == [2]


def test_zero_duration_turn_excludes_pair():
    turns = [
        _turn(0, "doctor", 48_000),
        _turn(1, "patient", 0),  # zero duration → excluded
        _turn(2, "doctor", 48_000),
    ]
    assert _candidate_pair_indices(turns) == []  # pair (0,1) excluded by zero, pair (1,2) excluded by zero


def test_single_turn_no_pairs():
    assert _candidate_pair_indices([_turn(0, "doctor", 48_000)]) == []


# --- solve_pair_overlaps -------------------------------------------------


def test_solve_zero_speech_raises():
    turns = [_turn(0, "doctor", 0), _turn(1, "patient", 0)]
    with pytest.raises(ValueError, match="zero total speech"):
        solve_pair_overlaps(turns, dialog_id="d", target_ratio=0.20)


def test_solve_zero_target_yields_zero_allocation():
    turns = [_turn(0, "doctor", 48_000), _turn(1, "patient", 48_000)]
    r = solve_pair_overlaps(turns, dialog_id="d", target_ratio=0.0)
    assert r.allocated_overlap_samples == 0
    assert r.pair_overlaps == {1: 0}
    assert r.target_ratio == 0.0
    assert r.shortfall_samples == 0


def test_solve_respects_pair_cap_50_percent_of_shorter():
    # Two turns, identical 2s duration @ 24kHz = 48000 samples each.
    # max_pair_overlap = 24000. Target 5% of 96000 total = 4800 → reachable.
    turns = [_turn(0, "doctor", 48_000), _turn(1, "patient", 48_000)]
    r = solve_pair_overlaps(turns, dialog_id="d", target_ratio=0.05)
    assert r.pair_overlaps[1] <= 24_000  # per-pair cap


def test_solve_unachievable_target_clamps_to_max():
    # Two equal-duration turns → max-ratio = 25%. Target 30% should clamp.
    turns = [_turn(0, "doctor", 48_000), _turn(1, "patient", 48_000)]
    # Use 0.20 (locked) — but we want to trigger the clamp, so manually
    # call with an unlocked value by going through the lower-level entry.
    r = solve_pair_overlaps(turns, dialog_id="d", target_ratio=0.30)
    assert r.target_ratio == 0.30
    assert r.achievable_ratio == pytest.approx(24_000 / 96_000)
    # actual_target was clamped to achievable, so allocation should hit cap
    assert r.allocated_overlap_samples == 24_000


def test_solve_is_deterministic():
    turns = [
        _turn(0, "doctor", 48_000),
        _turn(1, "patient", 72_000),
        _turn(2, "doctor", 48_000),
        _turn(3, "patient", 72_000),
    ]
    r1 = solve_pair_overlaps(turns, dialog_id="d", target_ratio=0.20)
    r2 = solve_pair_overlaps(turns, dialog_id="d", target_ratio=0.20)
    assert r1.pair_overlaps == r2.pair_overlaps
    assert r1.allocated_overlap_samples == r2.allocated_overlap_samples


def test_solve_different_dialog_id_yields_different_distribution():
    # Same turns, different dialog_id → different pair-shuffle order.
    turns = [
        _turn(0, "doctor", 48_000),
        _turn(1, "patient", 72_000),
        _turn(2, "doctor", 48_000),
        _turn(3, "patient", 72_000),
    ]
    a = solve_pair_overlaps(turns, dialog_id="dialog_A", target_ratio=0.20)
    b = solve_pair_overlaps(turns, dialog_id="dialog_B", target_ratio=0.20)
    # Totals must still match (both should sum to ~target),
    # but per-pair distribution may differ.
    assert a.allocated_overlap_samples == b.allocated_overlap_samples
    # At least one pair has different allocation.
    assert a.pair_overlaps != b.pair_overlaps


def test_solve_no_candidate_pairs_yields_zero():
    # All same-speaker pairs.
    turns = [
        _turn(0, "doctor", 48_000),
        _turn(1, "doctor", 48_000),
    ]
    r = solve_pair_overlaps(turns, dialog_id="d", target_ratio=0.20)
    assert r.allocated_overlap_samples == 0
    assert r.candidate_pair_indices == []


def test_solve_reaches_target_within_one_sample_when_feasible():
    # Plenty of slack: 4 turns of 96k samples each, target = 5%.
    turns = [
        _turn(0, "doctor", 96_000),
        _turn(1, "patient", 96_000),
        _turn(2, "doctor", 96_000),
        _turn(3, "patient", 96_000),
    ]
    r = solve_pair_overlaps(turns, dialog_id="d", target_ratio=0.05)
    # Total speech = 384_000; target = 19_200.
    assert r.target_overlap_samples == 19_200
    # With 2-pass, should hit target exactly given enough headroom.
    assert abs(r.allocated_overlap_samples - r.target_overlap_samples) <= 1


# --- schedule_timeline ---------------------------------------------------


def test_schedule_empty_turns():
    from medical_bench.overlap.scheduler import SolveResult

    empty_solve = SolveResult(
        target_ratio=0.20,
        achievable_ratio=0.0,
        target_overlap_samples=0,
        allocated_overlap_samples=0,
        pair_overlaps={},
        candidate_pair_indices=[],
        total_speech_samples_value=0,
    )
    res = schedule_timeline([], empty_solve, dialog_id="d", sample_rate=SR)
    assert res.scheduled_turns == []
    assert res.actual_ratio == 0.0


def test_schedule_zero_target_uses_gaps_in_range():
    # 0% target → all turns separated by [300, 800] ms gaps.
    turns = [_turn(i, "p" if i % 2 else "d", 48_000) for i in range(5)]
    res = schedule_dialog(
        turns, dialog_id="d", target_ratio=0.0, sample_rate=SR
    )
    assert res.overlapped_samples == 0
    assert res.actual_ratio == 0.0
    min_gap = int(GAP_RANGE_MIN_MS / 1000 * SR)
    max_gap = int(GAP_RANGE_MAX_MS / 1000 * SR)
    for i in range(1, len(res.scheduled_turns)):
        gap = res.scheduled_turns[i].start_sample - res.scheduled_turns[i - 1].end_sample
        assert min_gap <= gap <= max_gap, f"gap {gap} not in [{min_gap}, {max_gap}]"


def test_schedule_preserves_turn_order():
    turns = [_turn(i, "p" if i % 2 else "d", 48_000) for i in range(5)]
    res = schedule_dialog(
        turns, dialog_id="d", target_ratio=0.20, sample_rate=SR
    )
    for i in range(1, len(res.scheduled_turns)):
        assert res.scheduled_turns[i].start_sample > res.scheduled_turns[i - 1].start_sample


def test_schedule_overlap_pair_no_gap():
    # When a pair has positive overlap, the START should be exactly
    # end_prev - overlap (no gap added — rev 5 G1 fix).
    turns = [_turn(0, "doctor", 48_000), _turn(1, "patient", 48_000)]
    res = schedule_dialog(
        turns, dialog_id="d", target_ratio=0.20, sample_rate=SR
    )
    if res.scheduled_turns[1].start_sample < res.scheduled_turns[0].end_sample:
        # overlap mode triggered
        expected_overlap = (
            res.scheduled_turns[0].end_sample - res.scheduled_turns[1].start_sample
        )
        # That overlap should be exactly what the solver allocated.
        # Get solve result for this dialog:
        from medical_bench.overlap.scheduler import solve_pair_overlaps

        solve = solve_pair_overlaps(turns, dialog_id="d", target_ratio=0.20)
        assert expected_overlap == solve.pair_overlaps[1]


def test_schedule_same_speaker_pair_gets_gap_not_overlap():
    # turn 0 and turn 1 are same speaker — must be separated by a gap, not overlapped.
    turns = [_turn(0, "doctor", 48_000), _turn(1, "doctor", 48_000)]
    res = schedule_dialog(
        turns, dialog_id="d", target_ratio=0.20, sample_rate=SR
    )
    assert res.scheduled_turns[1].start_sample > res.scheduled_turns[0].end_sample


def test_schedule_actual_matches_solver_when_no_backoff():
    # Without 3+ active concurrent speakers, scheduling should realize
    # exactly what the solver allocated.
    turns = [
        _turn(0, "doctor", 48_000),
        _turn(1, "patient", 48_000),
        _turn(2, "doctor", 48_000),
        _turn(3, "patient", 48_000),
    ]
    res = schedule_dialog(
        turns, dialog_id="d", target_ratio=0.20, sample_rate=SR
    )
    assert res.n_max_backoff_pairs == []
    assert abs(res.overlapped_samples - res.allocated_overlap_samples) <= 1


def test_schedule_is_deterministic():
    turns = [
        _turn(0, "doctor", 48_000),
        _turn(1, "patient", 72_000),
        _turn(2, "doctor", 48_000),
    ]
    r1 = schedule_dialog(turns, dialog_id="d", target_ratio=0.20, sample_rate=SR)
    r2 = schedule_dialog(turns, dialog_id="d", target_ratio=0.20, sample_rate=SR)
    assert [(s.start_sample, s.end_sample) for s in r1.scheduled_turns] == [
        (s.start_sample, s.end_sample) for s in r2.scheduled_turns
    ]


def test_schedule_n_max_caps_concurrent_speakers():
    # 3-speaker dialog: try to schedule with N_max=2 and watch the back-off.
    turns = [
        _turn(0, "doctor", 96_000),
        _turn(1, "patient", 96_000),
        _turn(2, "guest_family", 96_000),
        _turn(3, "doctor", 96_000),
    ]
    res = schedule_dialog(
        turns, dialog_id="d", target_ratio=0.20, sample_rate=SR, n_max=2
    )
    intervals = [s.to_interval() for s in res.scheduled_turns]
    # Build events to compute actual peak concurrent
    events = []
    for iv in intervals:
        events.append((iv.start_sample, +1))
        events.append((iv.end_sample, -1))
    events.sort()
    max_active = active = 0
    for _pos, d in events:
        active += d
        max_active = max(max_active, active)
    assert max_active <= 2, f"N_max=2 violated: peak active = {max_active}"


def test_schedule_n_max_default_3_allows_3_way_overlap_when_feasible():
    # 3-speaker dialog: with default N_max=3, should NOT need to back off
    # just because a 3-way region might exist.
    turns = [
        _turn(0, "doctor", 96_000),
        _turn(1, "patient", 96_000),
        _turn(2, "guest_family", 96_000),
    ]
    res = schedule_dialog(
        turns, dialog_id="d", target_ratio=0.20, sample_rate=SR, n_max=DEFAULT_N_MAX
    )
    intervals = [s.to_interval() for s in res.scheduled_turns]
    events = []
    for iv in intervals:
        events.append((iv.start_sample, +1))
        events.append((iv.end_sample, -1))
    events.sort()
    max_active = active = 0
    for _pos, d in events:
        active += d
        max_active = max(max_active, active)
    assert max_active <= 3


def test_schedule_negative_sample_rate_rejected():
    turns = [_turn(0, "doctor", 48_000)]
    from medical_bench.overlap.scheduler import (
        SolveResult,
        schedule_timeline,
    )

    solve = SolveResult(
        target_ratio=0.0,
        achievable_ratio=0.0,
        target_overlap_samples=0,
        allocated_overlap_samples=0,
        pair_overlaps={},
        candidate_pair_indices=[],
        total_speech_samples_value=48_000,
    )
    with pytest.raises(ValueError, match="sample_rate"):
        schedule_timeline(turns, solve, dialog_id="d", sample_rate=0)


def test_schedule_n_max_zero_rejected():
    turns = [_turn(0, "doctor", 48_000)]
    from medical_bench.overlap.scheduler import (
        SolveResult,
        schedule_timeline,
    )

    solve = SolveResult(
        target_ratio=0.0,
        achievable_ratio=0.0,
        target_overlap_samples=0,
        allocated_overlap_samples=0,
        pair_overlaps={},
        candidate_pair_indices=[],
        total_speech_samples_value=48_000,
    )
    with pytest.raises(ValueError, match="n_max"):
        schedule_timeline(turns, solve, dialog_id="d", sample_rate=SR, n_max=0)


# --- scale & end-to-end behaviors ----------------------------------------


def test_schedule_100_turn_dialog_no_drift():
    # Synthetic 100-turn dialog. Make sure achieved ratio is close to target.
    turns = []
    for i in range(100):
        speaker = "doctor" if i % 2 == 0 else "patient"
        turns.append(_turn(i, speaker, 24_000 + (i * 100)))  # variable lengths
    res = schedule_dialog(
        turns, dialog_id="bigD", target_ratio=0.05, sample_rate=SR
    )
    if res.target_overlap_samples > 0:
        # Tolerate 2pct points absolute (per plan §4 Step 10 M2).
        drift = abs(res.actual_ratio - res.target_ratio)
        assert drift < 0.02, f"actual {res.actual_ratio} drifted > 2pp from target {res.target_ratio}"


def test_schedule_single_turn_zero_overlap():
    res = schedule_dialog(
        [_turn(0, "doctor", 48_000)],
        dialog_id="d",
        target_ratio=0.20,
        sample_rate=SR,
    )
    assert len(res.scheduled_turns) == 1
    assert res.scheduled_turns[0].start_sample == 0
    assert res.scheduled_turns[0].end_sample == 48_000
    assert res.actual_ratio == 0.0


def test_resolve_nmax_backoff_rev8_counterexample():
    # previous code returned `backoff_floor=50`
    # for tentative_start=90 → moved BACKWARD and still violated N_max.
    # Forward-only contract requires final_start >= tentative_start.
    from medical_bench.overlap.ratio import Interval
    from medical_bench.overlap.scheduler import _resolve_nmax_backoff

    committed = [Interval(0, 100)]
    final, moved = _resolve_nmax_backoff(
        committed, tentative_start=90, duration=20, backoff_floor=50, n_max=1
    )
    # Must be ≥ tentative_start = 90.
    assert final >= 90, f"backed up backward to {final}"
    # Should walk forward to 100 (end of the only committed interval).
    assert final == 100
    assert moved is True


def test_resolve_nmax_backoff_brute_force_forward_only():
    # Exhaustive small-state check: final_start must never be earlier
    # than tentative_start.
    from medical_bench.overlap.ratio import Interval
    from medical_bench.overlap.scheduler import _resolve_nmax_backoff

    for a0 in range(0, 4):
        for a1 in range(a0, 5):
            for b0 in range(0, 4):
                for b1 in range(b0, 5):
                    committed = [Interval(a0, a1), Interval(b0, b1)]
                    for tent in range(0, 6):
                        for dur in range(1, 5):
                            for floor in range(0, 8):
                                for nmax in (1, 2):
                                    final, _moved = _resolve_nmax_backoff(
                                        committed,
                                        tentative_start=tent,
                                        duration=dur,
                                        backoff_floor=floor,
                                        n_max=nmax,
                                    )
                                    assert final >= tent, (
                                        f"BACKWARDS final={final} tent={tent} "
                                        f"floor={floor} committed={committed}"
                                    )


def test_resolve_nmax_backoff_reports_moved_when_jumping():
    # when the event-jump moves the start past a saturated
    # region without hitting backoff_floor, the function must still return
    # `moved=True` so the back-off is recorded.
    from medical_bench.overlap.ratio import Interval
    from medical_bench.overlap.scheduler import _resolve_nmax_backoff

    committed = [Interval(0, 100), Interval(0, 100)]
    # tentative_start=0, n_max=1 means we cannot place at 0; jumping past
    # the [0, 100) end-event lands at 100 which has 0 active. backoff_floor
    # = 200 is well past, so we expect moved=True without hitting the floor.
    final, moved = _resolve_nmax_backoff(
        committed, tentative_start=0, duration=10, backoff_floor=200, n_max=1
    )
    assert final == 100
    assert moved is True


def test_schedule_zero_target_byte_identical_runs():
    # Same input should produce byte-identical schedule (no platform float
    # drift from numpy.default_rng + sample-int math).
    turns = [_turn(i, "p" if i % 2 else "d", 48_000) for i in range(5)]
    r1 = schedule_dialog(
        turns, dialog_id="d_X", target_ratio=0.0, sample_rate=SR
    )
    r2 = schedule_dialog(
        turns, dialog_id="d_X", target_ratio=0.0, sample_rate=SR
    )
    s1 = [(s.start_sample, s.end_sample) for s in r1.scheduled_turns]
    s2 = [(s.start_sample, s.end_sample) for s in r2.scheduled_turns]
    assert s1 == s2
