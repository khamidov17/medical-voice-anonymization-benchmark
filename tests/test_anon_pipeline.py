from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from medical_bench.anon.diarize import Segment
from medical_bench.anon.pipeline import (
    CODE_REVISION,
    _oracle_speakers,
    anon_output_dir,
    output_valid,
    process_dialog,
)

SR = 24_000


def _sine(freq: float, seconds: float = 1.0, amp: float = 0.08) -> np.ndarray:
    t = np.arange(int(seconds * SR), dtype=np.float32) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _write(path: Path, audio: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, SR, subtype="PCM_16")
    return path


class FakeWeSepTSE:
    def __init__(self):
        self.calls = []

    def extract(self, mixture, reference, *, sample_rate):
        self.calls.append((len(mixture), len(reference), sample_rate))
        return np.asarray(mixture, dtype=np.float32) * 0.5


class SilentOnceTSE(FakeWeSepTSE):
    def extract(self, mixture, reference, *, sample_rate):
        self.calls.append((len(mixture), len(reference), sample_rate))
        if len(self.calls) == 1:
            return np.zeros_like(mixture, dtype=np.float32)
        return np.asarray(mixture, dtype=np.float32) * 0.5


class FakeWrapperClient:
    def __init__(self):
        self.calls = []

    def __call__(self, method, in_wav, out_wav, cloned_anon_root, *, timeout_s, seed):
        self.calls.append((method, Path(in_wav), Path(out_wav), Path(cloned_anon_root), timeout_s, seed))
        shutil.copyfile(in_wav, out_wav)


class FailingWrapper(FakeWrapperClient):
    def __call__(self, *args, **kwargs):
        super().__call__(*args, **kwargs)
        raise RuntimeError("wrapper failed")


def _voice_plan(tmp_path: Path, n: int) -> dict:
    refs = []
    for i in range(n):
        ref_path = _write(tmp_path / f"ref_{i}.wav", _sine(440 + i * 80, amp=0.1))
        real_path = _write(tmp_path / f"enroll_real_{i}.wav", _sine(450 + i * 80, amp=0.1))
        synth_path = _write(tmp_path / f"enroll_synth_{i}.wav", _sine(460 + i * 80, amp=0.1))
        refs.append({
            "speaker_id": f"speaker_{i}",
            "voice_speaker_id": f"{1000 + i}",
            "ref_wav_path": str(ref_path),
            "enroll_real_wav_path": str(real_path),
            "enroll_synth_wav_path": str(synth_path),
        })
    return {"dialog_id": "d", "assignments": refs}


def test_oracle_pipeline_two_speaker_orchestration(tmp_path: Path) -> None:
    mix_path = _write(tmp_path / "dialog.wav", _sine(440, seconds=2.0) + _sine(660, seconds=2.0))
    tse = FakeWeSepTSE()
    wrapper = FakeWrapperClient()
    out_dir = tmp_path / "out"

    result = process_dialog(
        dialog_wav=mix_path,
        out_dir=out_dir,
        dialog_id="dlg::1",
        source_set="set_a",
        variant="oracle",
        cloned_anon_root=tmp_path / "cloned",
        voice_plan=_voice_plan(tmp_path, 2),
        tse=tse,
        wrapper=wrapper,
        temp_root=tmp_path,
    )

    assert result is not None
    assert len(tse.calls) == 2
    assert len(wrapper.calls) == 2
    assert (out_dir / "dialog.wav").is_file()
    assert (out_dir / "timing.json").is_file()
    payload = json.loads((out_dir / "timing.json").read_text())
    assert payload["code_revision"] == CODE_REVISION
    assert payload["n_speakers"] == 2
    audio, sr = sf.read(str(out_dir / "dialog.wav"), dtype="float32")
    assert sr == SR
    assert audio.shape[0] == 2 * SR


def test_oracle_pipeline_three_speakers(tmp_path: Path) -> None:
    mix_path = _write(tmp_path / "dialog.wav", _sine(440, seconds=1.0))
    tse = FakeWeSepTSE()
    wrapper = FakeWrapperClient()
    process_dialog(
        dialog_wav=mix_path,
        out_dir=tmp_path / "out",
        dialog_id="dlg::3",
        source_set="set_a",
        variant="oracle",
        cloned_anon_root=tmp_path,
        voice_plan=_voice_plan(tmp_path, 3),
        tse=tse,
        wrapper=wrapper,
        temp_root=tmp_path,
    )
    assert len(tse.calls) == 3
    assert len(wrapper.calls) == 3


def test_silent_tse_retries_once(tmp_path: Path) -> None:
    mix_path = _write(tmp_path / "dialog.wav", _sine(440, seconds=1.0))
    tse = SilentOnceTSE()
    wrapper = FakeWrapperClient()
    process_dialog(
        dialog_wav=mix_path,
        out_dir=tmp_path / "out",
        dialog_id="dlg::retry",
        source_set="set_a",
        variant="oracle",
        cloned_anon_root=tmp_path,
        voice_plan=_voice_plan(tmp_path, 1),
        tse=tse,
        wrapper=wrapper,
        temp_root=tmp_path,
    )
    assert len(tse.calls) == 2
    assert len(wrapper.calls) == 1


def test_retry_exhaustion_writes_failed_json_and_no_dialog(tmp_path: Path) -> None:
    mix_path = _write(tmp_path / "dialog.wav", _sine(440, seconds=1.0))
    process_dialog(
        dialog_wav=mix_path,
        out_dir=tmp_path / "out",
        dialog_id="dlg::fail",
        source_set="set_a",
        variant="oracle",
        cloned_anon_root=tmp_path,
        voice_plan=_voice_plan(tmp_path, 1),
        tse=FakeWeSepTSE(),
        wrapper=FailingWrapper(),
        temp_root=tmp_path,
    )
    assert not (tmp_path / "out" / "dialog.wav").exists()
    sentinel = tmp_path / "out.failed.json"
    assert sentinel.is_file()
    assert json.loads(sentinel.read_text())["error_type"] == "RuntimeError"


def test_resume_requires_revision_variant_and_source(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "dialog.wav").write_bytes(b"x")
    (out / "timing.json").write_text(
        json.dumps({"code_revision": CODE_REVISION, "anon_variant": "oracle", "source_set": "set_a"})
    )
    assert output_valid(out, variant="oracle", source_set="set_a")
    assert not output_valid(out, variant="predicted", source_set="set_a")
    assert not output_valid(out, variant="oracle", source_set="set_b")


def test_predicted_pipeline_writes_rttm(tmp_path: Path) -> None:
    mix_path = _write(tmp_path / "dialog.wav", _sine(440, seconds=2.0))
    diarizer = lambda *args, **kwargs: [Segment(0.0, 1.0, "A"), Segment(1.0, 2.0, "B")]
    wrapper = FakeWrapperClient()
    tse = FakeWeSepTSE()
    process_dialog(
        dialog_wav=mix_path,
        out_dir=tmp_path / "out",
        dialog_id="dlg::pred",
        source_set="set_a",
        variant="predicted",
        cloned_anon_root=tmp_path,
        diarizer=diarizer,
        tse=tse,
        wrapper=wrapper,
        temp_root=tmp_path,
    )
    assert len(tse.calls) == 2
    assert (tmp_path / "out" / "diar_pred.rttm").is_file()
    payload = json.loads((tmp_path / "out" / "timing.json").read_text())
    assert payload["anon_variant"] == "predicted"


# --- Phase 7b: enroll_mode ---


def test_oracle_speakers_picks_ref_per_enroll_mode(tmp_path: Path) -> None:
    plan = _voice_plan(tmp_path, 1)
    a = plan["assignments"][0]
    cases = {
        "selfmatch": (a["ref_wav_path"], "selfmatch_prompt"),
        "heldout_real": (a["enroll_real_wav_path"], "heldout_real_libri"),
        "heldout_synth": (a["enroll_synth_wav_path"], "heldout_synth_cosyvoice"),
    }
    for mode, (expected_path, expected_kind) in cases.items():
        speakers = _oracle_speakers(plan, mode)
        assert str(speakers[0].ref_wav_path) == expected_path
        assert speakers[0].ref_kind == expected_kind


def test_oracle_speakers_missing_enroll_key_raises(tmp_path: Path) -> None:
    plan = {"dialog_id": "d", "assignments": [
        {"speaker_id": "doctor", "voice_speaker_id": "1089", "ref_wav_path": "/x.wav"},
    ]}
    with pytest.raises(ValueError, match="enroll_real_wav_path"):
        _oracle_speakers(plan, "heldout_real")
    # selfmatch only needs ref_wav_path, so it must still work.
    speakers = _oracle_speakers(plan, "selfmatch")
    assert str(speakers[0].ref_wav_path) == "/x.wav"


def test_timing_records_enroll_mode(tmp_path: Path) -> None:
    mix_path = _write(tmp_path / "dialog.wav", _sine(440, seconds=1.0))
    process_dialog(
        dialog_wav=mix_path,
        out_dir=tmp_path / "out",
        dialog_id="dlg::synth",
        source_set="set_a",
        variant="oracle",
        cloned_anon_root=tmp_path,
        voice_plan=_voice_plan(tmp_path, 1),
        tse=FakeWeSepTSE(),
        wrapper=FakeWrapperClient(),
        temp_root=tmp_path,
        enroll_mode="heldout_synth",
    )
    payload = json.loads((tmp_path / "out" / "timing.json").read_text())
    assert payload["enroll_mode"] == "heldout_synth"
    assert payload["tse_ref_kind"] == "heldout_synth_cosyvoice"


def test_output_valid_rejects_other_enroll_mode(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "dialog.wav").write_bytes(b"x")
    (out / "timing.json").write_text(json.dumps({
        "code_revision": CODE_REVISION, "anon_variant": "oracle",
        "source_set": "set_a", "enroll_mode": "heldout_real",
    }))
    assert output_valid(out, variant="oracle", source_set="set_a", enroll_mode="heldout_real")
    assert not output_valid(out, variant="oracle", source_set="set_a", enroll_mode="heldout_synth")
    assert not output_valid(out, variant="oracle", source_set="set_a", enroll_mode="selfmatch")
    # enroll_mode=None (back-compat / non-oracle) skips the check.
    assert output_valid(out, variant="oracle", source_set="set_a")


def test_anon_output_dir_encodes_enroll_mode(tmp_path: Path) -> None:
    rel = Path("set_b/overlap_20")
    real = anon_output_dir(tmp_path, "oracle", rel, "dlg::1", engine="selection", enroll_mode="heldout_real")
    synth = anon_output_dir(tmp_path, "oracle", rel, "dlg::1", engine="selection", enroll_mode="heldout_synth")
    ceil = anon_output_dir(tmp_path, "oracle", rel, "dlg::1", engine="selection", enroll_mode="selfmatch")
    assert real != synth != ceil and real != ceil
    assert "oracle_heldout_real_selection" in str(real)
    assert "oracle_heldout_synth_selection" in str(synth)
    assert "oracle_selfmatch_selection" in str(ceil)
    # Non-oracle variants ignore enroll_mode (path unchanged).
    pred = anon_output_dir(tmp_path, "predicted", rel, "dlg::1", engine="ohnn")
    assert "predicted_ohnn" in str(pred)
