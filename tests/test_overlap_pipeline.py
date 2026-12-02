"""End-to-end pipeline tests with synthetic 3-turn fixtures."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from medical_bench.overlap.pipeline import (
    CODE_REVISION,
    build_rttm_rows,
    build_timing_json,
    output_already_exists,
    render_one_dialog,
    set_b_dialog_dir,
    write_pipeline_outputs,
)


SR = 24_000


def _sine_wav(seconds: float, freq: float, amp: float = 0.3) -> np.ndarray:
    n = int(seconds * SR)
    t = np.arange(n, dtype=np.float32) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _make_set_a_fixture(
    tmp_path: Path,
    dialog_id: str,
    turns: list[tuple[str, float, float]],
    *,
    voice_id: str = "1089",
) -> dict[str, Any]:
    """Write fake Set A WAVs + manifest, return the manifest dict.

    `turns` is a list of (speaker_id, seconds, freq) tuples.
    """
    dialog_dir = tmp_path / "data/processed/set_a" / dialog_id.replace("::", "__")
    dialog_dir.mkdir(parents=True, exist_ok=True)
    manifest_turns = []
    for i, (spk, dur_s, freq) in enumerate(turns):
        audio = _sine_wav(dur_s, freq)
        wav_path = dialog_dir / f"turn_{i:04d}.wav"
        sf.write(str(wav_path), audio, SR, subtype="PCM_16")
        # store relative path the same way manifest.json does
        rel = wav_path.relative_to(tmp_path)
        manifest_turns.append(
            {
                "index": i,
                "speaker_id": spk,
                "speaker_role": spk,
                "voice_speaker_id": voice_id,
                "voice_gender": "m",
                "duration_s": dur_s,
                "wav_path": str(rel),
            }
        )
    manifest = {
        "dialog_id": dialog_id,
        "sample_rate": SR,
        "n_turns": len(turns),
        "turns": manifest_turns,
    }
    (dialog_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def test_render_3turn_dialog_zero_overlap(tmp_path: Path):
    manifest = _make_set_a_fixture(
        tmp_path,
        "test::dlg::a",
        [("doctor", 1.0, 440.0), ("patient", 1.2, 660.0), ("doctor", 0.8, 440.0)],
    )
    result = render_one_dialog(manifest, target_ratio=0.0, repo_root=tmp_path)
    assert result.schedule.overlapped_samples == 0
    assert len(result.schedule.scheduled_turns) == 3
    # mono float32
    assert result.mix.ndim == 1
    assert result.mix.dtype == np.float32


def test_render_3turn_dialog_20pct_overlap(tmp_path: Path):
    manifest = _make_set_a_fixture(
        tmp_path,
        "test::dlg::b",
        [("doctor", 2.0, 440.0), ("patient", 2.0, 660.0), ("doctor", 2.0, 440.0)],
    )
    result = render_one_dialog(manifest, target_ratio=0.20, repo_root=tmp_path)
    # 20% of 6.0s = 1.2s overlap target.
    # Two candidate pairs (1, 2), each capped at 1.0s overlap → total cap 2.0s.
    # Should easily hit target.
    assert result.schedule.target_overlap_samples == round(0.20 * 6.0 * SR)
    assert result.schedule.actual_ratio == pytest.approx(0.20, abs=0.02)


def test_render_invalid_target_raises(tmp_path: Path):
    manifest = _make_set_a_fixture(
        tmp_path,
        "test::dlg::c",
        [("doctor", 1.0, 440.0), ("patient", 1.0, 660.0)],
    )
    with pytest.raises(ValueError, match="not in locked set"):
        render_one_dialog(manifest, target_ratio=0.10, repo_root=tmp_path)


def test_render_sample_rate_mismatch_raises(tmp_path: Path):
    # Manifest claims 16 kHz but we render with the WAVs at 24 kHz.
    manifest = _make_set_a_fixture(
        tmp_path,
        "test::dlg::d",
        [("doctor", 0.5, 440.0)],
    )
    manifest["sample_rate"] = 16_000
    with pytest.raises(ValueError, match="sample-rate mismatch"):
        render_one_dialog(manifest, target_ratio=0.0, repo_root=tmp_path)


def test_write_pipeline_outputs_creates_all_three(tmp_path: Path):
    manifest = _make_set_a_fixture(
        tmp_path,
        "test::dlg::e",
        [("doctor", 1.0, 440.0), ("patient", 1.0, 660.0)],
    )
    result = render_one_dialog(manifest, target_ratio=0.05, repo_root=tmp_path)
    out_dir = tmp_path / "data/processed/set_b/overlap_05/test__dlg__e"
    paths = write_pipeline_outputs(result, out_dir=out_dir)
    assert paths["dialog_wav"].is_file()
    assert paths["dialog_rttm"].is_file()
    assert paths["timing_json"].is_file()


def test_timing_json_schema_has_sample_indices(tmp_path: Path):
    manifest = _make_set_a_fixture(
        tmp_path,
        "test::dlg::f",
        [("doctor", 1.0, 440.0), ("patient", 1.0, 660.0)],
    )
    result = render_one_dialog(manifest, target_ratio=0.0, repo_root=tmp_path)
    payload = build_timing_json(result)
    assert payload["dialog_id"] == "test::dlg::f"
    assert payload["sample_rate"] == SR
    assert "start_sample" in payload["turns"][0]
    assert "end_sample" in payload["turns"][0]
    assert "duration_samples" in payload["turns"][0]
    assert payload["code_revision"] == CODE_REVISION


def test_timing_json_round_trip(tmp_path: Path):
    manifest = _make_set_a_fixture(
        tmp_path,
        "test::dlg::g",
        [("doctor", 1.0, 440.0), ("patient", 1.0, 660.0), ("doctor", 1.0, 440.0)],
    )
    result = render_one_dialog(manifest, target_ratio=0.20, repo_root=tmp_path)
    out_dir = tmp_path / "set_b/overlap_20/test__dlg__g"
    write_pipeline_outputs(result, out_dir=out_dir)
    reloaded = json.loads((out_dir / "timing.json").read_text())
    assert reloaded["dialog_id"] == "test::dlg::g"
    assert reloaded["target_overlap_ratio"] == pytest.approx(0.20)
    assert len(reloaded["turns"]) == 3


def test_dialog_wav_duration_matches_schedule(tmp_path: Path):
    manifest = _make_set_a_fixture(
        tmp_path,
        "test::dlg::h",
        [("doctor", 1.0, 440.0), ("patient", 1.0, 660.0)],
    )
    result = render_one_dialog(manifest, target_ratio=0.20, repo_root=tmp_path)
    out_dir = tmp_path / "set_b/overlap_20/test__dlg__h"
    write_pipeline_outputs(result, out_dir=out_dir)
    audio, sr = sf.read(str(out_dir / "dialog.wav"))
    assert sr == SR
    # mix length must equal max(end_sample) across scheduled turns.
    expected = max(s.end_sample for s in result.schedule.scheduled_turns)
    assert audio.shape[0] == expected


def test_rttm_one_row_per_scheduled_turn(tmp_path: Path):
    manifest = _make_set_a_fixture(
        tmp_path,
        "test::dlg::i",
        [("doctor", 1.0, 440.0), ("patient", 1.0, 660.0), ("doctor", 1.0, 440.0)],
    )
    result = render_one_dialog(manifest, target_ratio=0.05, repo_root=tmp_path)
    rows = build_rttm_rows(result)
    assert len(rows) == 3
    assert rows[0].dialog_id == "test::dlg::i"


def test_set_b_dialog_dir_layout():
    out = set_b_dialog_dir(
        set_b_root=Path("/x/data/processed/set_b"),
        target_ratio=0.20,
        dialog_id="aci_bench::train::D2N001",
    )
    assert out == Path("/x/data/processed/set_b/overlap_20/aci_bench__train__D2N001")


def test_set_b_dialog_dir_zero():
    out = set_b_dialog_dir(
        set_b_root=Path("/x/set_b"),
        target_ratio=0.0,
        dialog_id="mts_dialog::train::1",
    )
    assert out == Path("/x/set_b/overlap_00/mts_dialog__train__1")


def test_set_b_dialog_dir_05():
    out = set_b_dialog_dir(
        set_b_root=Path("/x/set_b"),
        target_ratio=0.05,
        dialog_id="d",
    )
    assert out.name == "d"
    assert out.parent.name == "overlap_05"


def test_output_already_exists_partial_returns_false(tmp_path: Path):
    d = tmp_path / "x"
    d.mkdir()
    (d / "dialog.wav").write_bytes(b"")
    assert not output_already_exists(d)


def test_output_already_exists_full_returns_true(tmp_path: Path):
    d = tmp_path / "x"
    d.mkdir()
    (d / "dialog.wav").write_bytes(b"")
    (d / "dialog.rttm").write_bytes(b"")
    (d / "timing.json").write_bytes(b"")
    assert output_already_exists(d)


def test_render_deterministic_two_runs_match(tmp_path: Path):
    manifest = _make_set_a_fixture(
        tmp_path,
        "test::dlg::det",
        [("doctor", 1.0, 440.0), ("patient", 1.0, 660.0), ("doctor", 1.0, 440.0)],
    )
    r1 = render_one_dialog(manifest, target_ratio=0.20, repo_root=tmp_path)
    r2 = render_one_dialog(manifest, target_ratio=0.20, repo_root=tmp_path)
    s1 = [(s.start_sample, s.end_sample) for s in r1.schedule.scheduled_turns]
    s2 = [(s.start_sample, s.end_sample) for s in r2.schedule.scheduled_turns]
    assert s1 == s2
    np.testing.assert_array_equal(r1.mix, r2.mix)


def test_timing_json_serializes_with_allow_nan_false(tmp_path: Path):
    # a silent / very-short dialog used to leak `-Infinity`
    # into timing.json. After the fix all non-finite floats become null and
    # allow_nan=False forces a hard failure if any sneak through.
    # Use a very short clip so per-turn LUFS is bypassed and final mix LUFS
    # is -inf.
    manifest = _make_set_a_fixture(
        tmp_path,
        "test::dlg::short",
        [("doctor", 0.05, 440.0), ("patient", 0.05, 660.0)],  # 50 ms each
    )
    result = render_one_dialog(manifest, target_ratio=0.0, repo_root=tmp_path)
    out_dir = tmp_path / "set_b/overlap_00/test__dlg__short"
    # Should not raise even though final_mix_lufs is -inf.
    write_pipeline_outputs(result, out_dir=out_dir)
    payload = json.loads((out_dir / "timing.json").read_text())
    # No NaN/Infinity strings in the serialized JSON.
    raw = (out_dir / "timing.json").read_text()
    assert "Infinity" not in raw and "NaN" not in raw


def test_timing_json_records_lufs_skipped_count(tmp_path: Path):
    # every render reports how many turns bypassed LUFS.
    manifest = _make_set_a_fixture(
        tmp_path,
        "test::dlg::skiprate",
        [("doctor", 0.1, 440.0), ("patient", 0.1, 660.0), ("doctor", 0.1, 440.0)],
    )
    result = render_one_dialog(manifest, target_ratio=0.0, repo_root=tmp_path)
    payload = build_timing_json(result)
    # All turns are 100 ms < 400 ms → all three skipped.
    assert payload["lufs_skipped_count"] == 3
    assert payload["lufs_applied_count"] == 0


def test_set_b_dialog_dir_rejects_non_canonical_ratio():
    # helper now validates the ratio.
    with pytest.raises(ValueError, match="not in locked set"):
        set_b_dialog_dir(
            set_b_root=Path("/x/set_b"),
            target_ratio=0.075,
            dialog_id="d",
        )


def test_render_rejects_sample_rate_override_mismatch(tmp_path: Path):
    # SR override must agree with the manifest.
    manifest = _make_set_a_fixture(
        tmp_path,
        "test::dlg::sroverride",
        [("doctor", 1.0, 440.0)],
    )
    with pytest.raises(ValueError, match="sample_rate override"):
        render_one_dialog(
            manifest, target_ratio=0.0, repo_root=tmp_path, sample_rate=16_000
        )


def test_render_accepts_sample_rate_override_match(tmp_path: Path):
    manifest = _make_set_a_fixture(
        tmp_path,
        "test::dlg::sroverride_ok",
        [("doctor", 1.0, 440.0)],
    )
    # Passing the same SR is a no-op.
    r = render_one_dialog(
        manifest, target_ratio=0.0, repo_root=tmp_path, sample_rate=SR
    )
    assert r.sample_rate == SR


def test_render_three_valid_ratios_all_succeed(tmp_path: Path):
    manifest = _make_set_a_fixture(
        tmp_path,
        "test::dlg::3R",
        [("doctor", 1.5, 440.0), ("patient", 1.5, 660.0), ("doctor", 1.5, 440.0)],
    )
    for r in (0.0, 0.05, 0.20):
        result = render_one_dialog(manifest, target_ratio=r, repo_root=tmp_path)
        assert result.mix.size > 0
        assert math.isfinite(result.final_peak_scale)
