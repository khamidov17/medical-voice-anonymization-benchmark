"""Tests for `medical_bench.overlap.ratio`."""

from __future__ import annotations

import math

import pytest

from medical_bench.overlap.ratio import (
    Interval,
    VALID_TARGET_RATIOS,
    max_pair_overlap_samples,
    measure_actual_ratio_from_intervals,
    measure_overlapped_samples,
    parse_target_ratio,
    total_speech_samples,
)


# --- parse_target_ratio ---------------------------------------------------


def test_parse_accepts_locked_ratios():
    assert parse_target_ratio(0.0) == 0.0
    assert parse_target_ratio(0.05) == 0.05
    assert parse_target_ratio(0.20) == 0.20


def test_parse_accepts_float_drift():
    # JSON / round-trip float noise must still resolve to the canonical value.
    assert parse_target_ratio(0.0500000001) == 0.05
    assert parse_target_ratio(0.1999999999) == 0.20


def test_parse_rejects_unlocked_ratio():
    with pytest.raises(ValueError, match="not in locked set"):
        parse_target_ratio(0.10)
    with pytest.raises(ValueError, match="not in locked set"):
        parse_target_ratio(0.30)


def test_parse_rejects_negative():
    with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
        parse_target_ratio(-0.01)


def test_parse_rejects_greater_than_one():
    with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
        parse_target_ratio(1.01)


def test_parse_rejects_nan():
    with pytest.raises(ValueError, match="NaN"):
        parse_target_ratio(float("nan"))


def test_parse_rejects_non_numeric():
    with pytest.raises(ValueError, match="must be numeric"):
        parse_target_ratio("0.20")  # type: ignore[arg-type]


def test_locked_set_is_exactly_three_values():
    # Guard against accidental edits to the rev-6 lock.
    assert VALID_TARGET_RATIOS == (0.0, 0.05, 0.20)


# --- Interval -------------------------------------------------------------


def test_interval_rejects_negative_start():
    with pytest.raises(ValueError):
        Interval(start_sample=-1, end_sample=100)


def test_interval_rejects_end_before_start():
    with pytest.raises(ValueError):
        Interval(start_sample=100, end_sample=50)


def test_interval_allows_zero_length():
    iv = Interval(start_sample=100, end_sample=100)
    assert iv.duration_samples == 0


# --- measure_overlapped_samples ------------------------------------------


def test_no_intervals_zero_overlap():
    assert measure_overlapped_samples([]) == 0


def test_single_interval_zero_overlap():
    assert measure_overlapped_samples([Interval(0, 1000)]) == 0


def test_two_disjoint_intervals_zero_overlap():
    a = Interval(0, 1000)
    b = Interval(1000, 2000)
    assert measure_overlapped_samples([a, b]) == 0


def test_touching_boundary_not_overlap():
    # end_a == start_b should NOT count as overlapping.
    a = Interval(0, 1000)
    b = Interval(1000, 2000)
    assert measure_overlapped_samples([a, b]) == 0


def test_simple_two_way_overlap():
    a = Interval(0, 1000)
    b = Interval(800, 1800)
    assert measure_overlapped_samples([a, b]) == 200


def test_three_way_counted_once_per_sample():
    # All three intervals share [400, 600). 3-way overlap = 200 samples
    # counted ONCE (DIHARD III convention), not 200*2.
    a = Interval(0, 600)
    b = Interval(400, 1000)
    c = Interval(400, 800)
    # Pairwise overlaps:
    #   a∩b = [400, 600) = 200
    #   a∩c = [400, 600) = 200
    #   b∩c = [400, 800) = 400
    # Union of "≥2 active" regions = [400, 1000) - the c-only and b-only
    # bits that have at least 2 active. Let's compute:
    #   [400, 600): 3 active
    #   [600, 800): 2 active (b, c)
    #   [800, 1000): 1 active (b)
    # ≥2 active spans = [400, 800) = 400 samples.
    assert measure_overlapped_samples([a, b, c]) == 400


def test_zero_duration_interval_ignored():
    a = Interval(100, 100)  # zero-length
    b = Interval(0, 200)
    assert measure_overlapped_samples([a, b]) == 0


def test_identical_intervals_full_overlap():
    a = Interval(0, 1000)
    b = Interval(0, 1000)
    assert measure_overlapped_samples([a, b]) == 1000


def test_one_interval_engulfs_another():
    a = Interval(0, 1000)
    b = Interval(200, 400)
    assert measure_overlapped_samples([a, b]) == 200


# --- total_speech_samples / actual_ratio ---------------------------------


def test_total_speech_samples_sum():
    intervals = [Interval(0, 1000), Interval(500, 2000), Interval(2500, 3000)]
    assert total_speech_samples(intervals) == 1000 + 1500 + 500


def test_actual_ratio_zero_total_returns_zero():
    assert measure_actual_ratio_from_intervals([]) == 0.0
    assert measure_actual_ratio_from_intervals([Interval(0, 0)]) == 0.0


def test_actual_ratio_dihard_iii_example():
    # Plan §3 example: 3 turns 2.0s, 3.0s, 2.0s @ sr=1000 (sample-equivalent
    # numbers). Turn 0+1 overlap 0.5s, turn 1+2 overlap 1.0s.
    # Total speech samples = 2000 + 3000 + 2000 = 7000.
    # Overlapped samples = 500 + 1000 = 1500.
    # Ratio = 1500 / 7000 = 0.2142857...
    t0 = Interval(0, 2000)
    t1 = Interval(1500, 4500)  # overlaps t0 by 500
    t2 = Interval(3500, 5500)  # overlaps t1 by 1000
    ratio = measure_actual_ratio_from_intervals([t0, t1, t2])
    assert math.isclose(ratio, 1500 / 7000, abs_tol=1e-9)


# --- max_pair_overlap_samples --------------------------------------------


def test_max_pair_overlap_is_half_shorter():
    assert max_pair_overlap_samples(1000, 2000) == 500
    assert max_pair_overlap_samples(2000, 1000) == 500


def test_max_pair_overlap_floors():
    assert max_pair_overlap_samples(1001, 2000) == 500  # floor(1001/2) = 500


def test_max_pair_overlap_zero_input():
    assert max_pair_overlap_samples(0, 1000) == 0


def test_max_pair_overlap_negative_rejected():
    with pytest.raises(ValueError):
        max_pair_overlap_samples(-1, 1000)
