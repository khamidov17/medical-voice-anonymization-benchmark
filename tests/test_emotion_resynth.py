from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import synth_set_c  # noqa: E402
from medical_bench.emotion.instructions import EMOTION_TO_INSTRUCTION  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FakeCosyVoice:
    sample_rate = 24000

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[dict] = []

    def inference_instruct2(self, text, instruction, ref_wav_path, zero_shot_spk_id="", stream=False, text_frontend=False):
        self.calls.append(
            {
                "text": text,
                "instruction": instruction,
                "ref_wav_path": ref_wav_path,
                "zero_shot_spk_id": zero_shot_spk_id,
                "stream": stream,
                "text_frontend": text_frontend,
            }
        )
        if self.fail:
            raise RuntimeError("Kernel size can't be greater than actual input size")
        value = (len(self.calls) + 1) / 10.0
        audio = np.concatenate([np.full((1, 100), value, dtype=np.float32), np.zeros((1, 400), dtype=np.float32)], axis=-1)
        yield {"tts_speech": audio}


@pytest.fixture
def fixture_dirs(tmp_path, monkeypatch):
    processed = tmp_path / "processed"
    set_a = processed / "set_a"
    set_c = processed / "set_c_perturn"
    labels = processed / "emotion_labels"
    labels.mkdir(parents=True)
    (processed / "voice_assignments.jsonl").write_text("")

    monkeypatch.setattr(synth_set_c, "PROCESSED", processed)
    monkeypatch.setattr(synth_set_c, "SET_A", set_a)
    monkeypatch.setattr(synth_set_c, "SET_C", set_c)
    monkeypatch.setattr(synth_set_c, "LABEL_DIR", labels)
    monkeypatch.setattr(synth_set_c, "_model_revision", lambda: "test-sha")
    return processed, set_a, set_c, labels


def write_dialog(
    processed: Path,
    set_a: Path,
    labels: Path,
    dialog_id: str = "mts_dialog::train::1",
    emotions: list[str] | None = None,
    texts: list[str] | None = None,
    label_texts: list[str] | None = None,
) -> dict:
    emotions = emotions or ["neutral", "sad", "neutral"]
    texts = texts or ["Hello there.", "I feel chest pain today.", "Okay."]
    label_texts = label_texts or texts
    turns = [
        {"index": i, "speaker_role": "doctor" if i % 2 == 0 else "patient", "speaker_id": "doctor" if i % 2 == 0 else "patient", "text": text}
        for i, text in enumerate(texts)
    ]
    row = {"dialog_id": dialog_id, "source": "mts_dialog", "split": "train", "turns": turns}
    (processed / "mts_dialog_train.jsonl").write_text(json.dumps(row) + "\n")

    dialog_dir = synth_set_c.dialog_dir_name(dialog_id)
    set_a_dir = set_a / dialog_dir
    set_a_dir.mkdir(parents=True)
    set_a_turns = []
    for i, text in enumerate(texts):
        wav_path = set_a_dir / f"turn_{i:04d}.wav"
        wav_path.write_bytes(f"set-a-turn-{i}".encode())
        set_a_turns.append(
            {
                "index": i,
                "speaker_id": turns[i]["speaker_id"],
                "text_chars": len(text),
                "duration_s": 1.25 + i,
                "wav_path": str(wav_path),
            }
        )
    (set_a_dir / "manifest.json").write_text(
        json.dumps({"dialog_id": dialog_id, "sample_rate": 24000, "voice_pool_hash": "hash", "turns": set_a_turns})
    )
    label_turns = [
        {"index": i, "speaker_label": "Doctor" if i % 2 == 0 else "Patient", "emotion": emotions[i], "text": label_texts[i]}
        for i in range(len(texts))
    ]
    (labels / f"{dialog_dir}.json").write_text(json.dumps({"n_turns": len(texts), "turns": label_turns}))
    return {
        "dialog_id": dialog_id,
        "voice_pool_hash": "hash",
        "assignments": [
            {"speaker_id": "doctor", "voice_speaker_id": "111", "ref_wav_path": "/ref/doctor.wav"},
            {"speaker_id": "patient", "voice_speaker_id": "222", "ref_wav_path": "/ref/patient.wav"},
        ],
    }


def run_synth(fixture_dirs, **kwargs):
    processed, set_a, set_c, labels = fixture_dirs
    plan = write_dialog(processed, set_a, labels, **kwargs)
    cosy = FakeCosyVoice()
    manifest = synth_set_c.synth_dialog(cosy, plan, {"shard": "test"}, processed=processed, set_a_root=set_a, set_c_root=set_c, label_dir=labels)
    return manifest, cosy, processed, set_a, set_c, labels, plan


def test_neutral_turn_byte_identical_copy(fixture_dirs):
    manifest, _, _, set_a, set_c, _, plan = run_synth(fixture_dirs, emotions=["neutral", "neutral", "neutral"])
    dialog_dir = synth_set_c.dialog_dir_name(plan["dialog_id"])
    assert sha256(set_c / dialog_dir / "turn_0000.wav") == sha256(set_a / dialog_dir / "turn_0000.wav")
    assert manifest["turns"][0]["source"] == "set_a_copy"


def test_non_neutral_calls_instruct2_with_instruction_not_zero_shot(fixture_dirs):
    _, cosy, *_ = run_synth(fixture_dirs, emotions=["neutral", "happy", "neutral"])
    assert len(cosy.calls) == 1
    assert cosy.calls[0]["instruction"] == EMOTION_TO_INSTRUCTION["happy"]
    assert cosy.calls[0]["zero_shot_spk_id"] == ""
    assert cosy.calls[0]["text_frontend"] is False


def test_mixed_dialog_manifest_sources(fixture_dirs):
    manifest, *_ = run_synth(fixture_dirs, emotions=["neutral", "sad", "neutral"])
    assert [t["source"] for t in manifest["turns"]] == ["set_a_copy", "instruct2", "set_a_copy"]


def test_failed_resynth_falls_back_to_set_a_copy(fixture_dirs):
    processed, set_a, set_c, labels = fixture_dirs
    plan = write_dialog(processed, set_a, labels, emotions=["neutral", "sad", "neutral"])
    cosy = FakeCosyVoice(fail=True)
    manifest = synth_set_c.synth_dialog(cosy, plan, {"shard": "test"}, processed=processed, set_a_root=set_a, set_c_root=set_c, label_dir=labels)
    rec = manifest["turns"][1]
    assert rec["source"] == "set_a_fallback"
    assert rec["fallback"] is True
    assert rec["realized_emotion"] == "neutral"
    dialog_dir = synth_set_c.dialog_dir_name(plan["dialog_id"])
    assert sha256(set_c / dialog_dir / "turn_0001.wav") == sha256(set_a / dialog_dir / "turn_0001.wav")


def test_manifest_schema_uniform_across_sources(fixture_dirs):
    processed, set_a, set_c, labels = fixture_dirs
    plan = write_dialog(processed, set_a, labels, emotions=["neutral", "sad", "happy"])
    cosy = FakeCosyVoice(fail=True)
    manifest = synth_set_c.synth_dialog(cosy, plan, {"shard": "test"}, processed=processed, set_a_root=set_a, set_c_root=set_c, label_dir=labels)
    fields = set(synth_set_c.REQUIRED_TURN_FIELDS)
    assert all(fields <= set(turn) for turn in manifest["turns"])


def test_long_turn_chunks_trims_and_concats_in_order(fixture_dirs, monkeypatch):
    texts = ["Hello.", "First sentence. " * 40, "Bye."]
    calls = {"trim": 0}
    original_trim = synth_set_c.trim_trailing_silence

    def spy_trim(wav, sample_rate, db_threshold=synth_set_c.TRIM_DB_THRESHOLD, keep_tail_ms=synth_set_c.TRIM_KEEP_TAIL_MS):
        calls["trim"] += 1
        return original_trim(wav, sample_rate, db_threshold, keep_tail_ms)

    monkeypatch.setattr(synth_set_c, "trim_trailing_silence", spy_trim)
    manifest, cosy, *_ = run_synth(fixture_dirs, emotions=["neutral", "sad", "neutral"], texts=texts)
    assert manifest["turns"][1]["n_chunks"] > 1
    assert calls["trim"] == manifest["turns"][1]["n_chunks"]
    assert [call["text"] for call in cosy.calls] == synth_set_c.chunk_text(texts[1])


def test_resume_skips_existing_manifest(fixture_dirs):
    processed, set_a, set_c, labels = fixture_dirs
    plan = write_dialog(processed, set_a, labels)
    out_dir = set_c / synth_set_c.dialog_dir_name(plan["dialog_id"])
    out_dir.mkdir(parents=True)
    (out_dir / "manifest.json").write_text("{}")
    cosy = FakeCosyVoice()
    assert synth_set_c.synth_dialog(cosy, plan, {"shard": "test"}, processed=processed, set_a_root=set_a, set_c_root=set_c, label_dir=labels) is None
    assert cosy.calls == []


def test_label_text_mismatch_skips_dialog(fixture_dirs):
    processed, set_a, set_c, labels = fixture_dirs
    plan = write_dialog(processed, set_a, labels, label_texts=["Hello there.", "Different.", "Okay."])
    cosy = FakeCosyVoice()
    assert synth_set_c.synth_dialog(cosy, plan, {"shard": "test"}, processed=processed, set_a_root=set_a, set_c_root=set_c, label_dir=labels) is None


def test_atomic_partial_files_cleaned_on_success(fixture_dirs):
    manifest, _, _, _, set_c, _, plan = run_synth(fixture_dirs)
    dialog_dir = synth_set_c.dialog_dir_name(plan["dialog_id"])
    assert manifest is not None
    assert not list((set_c / dialog_dir).glob("*.partial*"))


def test_invalid_emotion_raises_key_error(fixture_dirs):
    processed, set_a, set_c, labels = fixture_dirs
    plan = write_dialog(processed, set_a, labels, emotions=["neutral", "confused", "neutral"])
    with pytest.raises(KeyError):
        synth_set_c.synth_dialog(FakeCosyVoice(), plan, {"shard": "test"}, processed=processed, set_a_root=set_a, set_c_root=set_c, label_dir=labels)


def test_manifest_counters_match_actual_counts(fixture_dirs):
    processed, set_a, set_c, labels = fixture_dirs
    plan = write_dialog(processed, set_a, labels, emotions=["sad", "happy", "neutral"])
    manifest = synth_set_c.synth_dialog(FakeCosyVoice(), plan, {"shard": "test"}, processed=processed, set_a_root=set_a, set_c_root=set_c, label_dir=labels)
    assert manifest["n_resynthesized"] == sum(1 for t in manifest["turns"] if t["source"] == "instruct2")
    assert manifest["n_fallback"] == sum(1 for t in manifest["turns"] if t["fallback"] is True)


def test_instruction_field_by_source(fixture_dirs):
    manifest, *_ = run_synth(fixture_dirs, emotions=["neutral", "angry", "neutral"])
    assert manifest["turns"][0]["instruction"] is None
    assert manifest["turns"][1]["instruction"] == EMOTION_TO_INSTRUCTION["angry"]


def test_apply_padding_suffix_and_template() -> None:
    assert synth_set_c.apply_padding("No", ". Right.") == "No. Right."
    assert synth_set_c.apply_padding("No.", ". Right.") == "No.. Right."
    assert synth_set_c.apply_padding("No", "Okay, {} Right, I see.") == "Okay, No Right, I see."


def test_kernel_retry_exhausts_padding_ladder() -> None:
    cosy = FakeCosyVoice(fail=True)
    result = synth_set_c.synth_instruct2_with_retries(cosy, "No", EMOTION_TO_INSTRUCTION["sad"], "/ref.wav", 24000)
    assert result is None
    assert len(cosy.calls) == len(synth_set_c.PADDING_LEVELS) * synth_set_c.N_RETRIES_PER_LEVEL


def test_chunk_text_keeps_short_tail_merged() -> None:
    chunks = synth_set_c.chunk_text("A" * 300 + " end", 300)
    assert len(chunks) == 1
    assert chunks[0].endswith("end")
