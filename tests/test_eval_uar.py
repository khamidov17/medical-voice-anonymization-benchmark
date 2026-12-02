from __future__ import annotations

from pathlib import Path

from medical_bench.eval.uar import compute_uar, exclusion_counts
from medical_bench.eval.uar_calibration import AVDLogisticCalibrator


class StubAVD:
    def predict_avd(self, wav_path: Path) -> list[float]:
        name = wav_path.name
        if "angry" in name:
            return [1.0, 0.0, 0.0]
        if "sad" in name:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]


def test_calibrator_fits_and_predicts() -> None:
    cal = AVDLogisticCalibrator.fit(
        [[1, 0, 0], [0.9, 0.1, 0], [0, 1, 0], [0.1, 0.9, 0]],
        ["angry", "angry", "sad", "sad"],
    )

    assert cal.predict_one([1.0, 0.0, 0.0]) == "angry"
    assert cal.predict_one([0.0, 1.0, 0.0]) == "sad"


def test_mechanical_filter_and_fallback_rate() -> None:
    turns = [
        {"requested_emotion": "angry", "realized_emotion": "angry", "fallback": False, "wav_path": "angry.wav"},
        {"requested_emotion": "sad", "realized_emotion": "sad", "fallback": False, "wav_path": "sad.wav"},
        {"requested_emotion": "neutral", "realized_emotion": "neutral", "fallback": False, "wav_path": "n.wav"},
        {"requested_emotion": "happy", "realized_emotion": "neutral", "fallback": True, "wav_path": "h.wav"},
        {"requested_emotion": "fearful", "realized_emotion": "sad", "fallback": False, "wav_path": "f.wav"},
    ]
    cal = AVDLogisticCalibrator.fit(
        [[1, 0, 0], [0, 1, 0]],
        ["angry", "sad"],
    )

    result = compute_uar(turns, avd_model=StubAVD(), calibrator=cal)

    assert result["n_eligible_turns"] == 2
    assert result["n_excluded_neutral"] == 1
    assert result["n_excluded_fallback"] == 1
    assert result["n_excluded_realized_mismatch"] == 1
    assert result["fallback_rate"] == 1 / 4
    assert result["uar"] == 1.0
    assert exclusion_counts(turns)["fallback_rate"] == 1 / 4

