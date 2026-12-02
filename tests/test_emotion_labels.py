"""Tests for `medical_bench.emotion.labels`."""

from __future__ import annotations

import pytest

from medical_bench.emotion.labels import (
    ALLOWED_LABELS,
    Emotion,
    TurnEmotion,
    build_labeling_prompt,
    labels_to_jsonable,
    parse_labeling_response,
    speaker_label_for,
)


# --- speaker_label_for ---------------------------------------------------


def test_speaker_label_simple():
    assert speaker_label_for("doctor", "doctor") == "Doctor"
    assert speaker_label_for("patient", "patient") == "Patient"


def test_speaker_label_numbered():
    assert speaker_label_for("doctor", "doctor_2") == "Doctor_2"
    assert speaker_label_for("guest_family", "guest_family_1") == "Guest_Family_1"


# --- build_labeling_prompt -----------------------------------------------


def _sample_dialog():
    return {
        "dialog_id": "test::d::0",
        "section_header": "GENHX",
        "section_text": "Sample clinical context.",
        "note": None,
        "turns": [
            {"index": 0, "speaker_role": "doctor", "speaker_id": "doctor",
             "text": "Hello, how can I help you today?"},
            {"index": 1, "speaker_role": "patient", "speaker_id": "patient",
             "text": "My head hurts."},
        ],
    }


def test_prompt_includes_each_turn():
    prompt = build_labeling_prompt(_sample_dialog())
    assert "Doctor: Hello, how can I help you today?" in prompt
    assert "Patient: My head hurts." in prompt


def test_prompt_includes_section_text_when_present():
    prompt = build_labeling_prompt(_sample_dialog())
    assert "Sample clinical context." in prompt
    assert "GENHX" in prompt


def test_prompt_uses_note_when_section_text_absent():
    d = _sample_dialog()
    d["section_text"] = None
    d["note"] = "ACI-style full note here."
    prompt = build_labeling_prompt(d)
    assert "ACI-style full note here." in prompt


def test_prompt_mentions_taxonomy():
    prompt = build_labeling_prompt(_sample_dialog())
    for label in ALLOWED_LABELS:
        assert label in prompt


# --- parse_labeling_response ---------------------------------------------


def test_parse_happy_path():
    dialog = _sample_dialog()
    response = (
        "Doctor(neutral): Hello, how can I help you today?\n"
        "Patient(sad): My head hurts.\n"
    )
    labels = parse_labeling_response(response, dialog)
    assert len(labels) == 2
    assert labels[0].emotion == Emotion.NEUTRAL
    assert labels[1].emotion == Emotion.SAD
    assert labels[0].speaker_label == "Doctor"
    assert labels[1].speaker_label == "Patient"


def test_parse_strict_rejects_prose_prefix():
    # previously silently dropped prose; now rejects.
    dialog = _sample_dialog()
    response = (
        "Here are the labels:\n"          # garbage prefix
        "Doctor(neutral): Hello, how can I help you today?\n"
        "Patient(happy): My head hurts.\n"
    )
    with pytest.raises(ValueError, match="unparseable non-blank line"):
        parse_labeling_response(response, dialog)


def test_parse_strict_rejects_prose_suffix():
    dialog = _sample_dialog()
    response = (
        "Doctor(neutral): Hello, how can I help you today?\n"
        "Patient(happy): My head hurts.\n"
        "Hope this helps!\n"               # garbage suffix
    )
    with pytest.raises(ValueError, match="unparseable non-blank line"):
        parse_labeling_response(response, dialog)


def test_parse_tolerates_blank_lines_only():
    dialog = _sample_dialog()
    response = (
        "\n"
        "Doctor(neutral): Hello, how can I help you today?\n"
        "\n"
        "Patient(happy): My head hurts.\n"
        "\n"
    )
    labels = parse_labeling_response(response, dialog)
    assert len(labels) == 2


def test_parse_rejects_wrong_count():
    dialog = _sample_dialog()
    response = "Doctor(neutral): Hello, how can I help you today?\n"
    with pytest.raises(ValueError, match="expected 2 labelled lines"):
        parse_labeling_response(response, dialog)


def test_parse_rejects_unknown_emotion():
    dialog = _sample_dialog()
    response = (
        "Doctor(neutral): Hello, how can I help you today?\n"
        "Patient(grumpy): My head hurts.\n"
    )
    with pytest.raises(ValueError, match="unknown emotion 'grumpy'"):
        parse_labeling_response(response, dialog)


def test_parse_rejects_wrong_speaker_label():
    dialog = _sample_dialog()
    response = (
        "Nurse(neutral): Hello, how can I help you today?\n"
        "Patient(sad): My head hurts.\n"
    )
    with pytest.raises(ValueError, match="does not match expected"):
        parse_labeling_response(response, dialog)


def test_parse_rejects_paraphrased_text():
    # the BIG safety check. Hallucinated text must fail.
    dialog = _sample_dialog()
    response = (
        "Doctor(neutral): Hi, how may I assist you today?\n"   # paraphrased
        "Patient(sad): My head hurts.\n"
    )
    with pytest.raises(ValueError, match="text drift"):
        parse_labeling_response(response, dialog)


def test_parse_rejects_truncated_text():
    dialog = _sample_dialog()
    response = (
        "Doctor(neutral): Hello, how can I help you today?\n"
        "Patient(sad): My head\n"   # truncated
    )
    with pytest.raises(ValueError, match="text drift"):
        parse_labeling_response(response, dialog)


def test_parse_rejects_punctuation_drift():
    dialog = _sample_dialog()
    response = (
        "Doctor(neutral): Hello, how can I help you today?\n"
        "Patient(sad): My head hurts!\n"   # ! instead of .
    )
    with pytest.raises(ValueError, match="text drift"):
        parse_labeling_response(response, dialog)


def test_parse_accepts_smart_quote_normalization():
    # Real corpus case: JSONL has curly “ ” / ‘ ’, LLM returns " / '.
    # Visually identical; TTS pronounces identically. Accept both.
    dialog = {
        "dialog_id": "test::d::0",
        "section_header": None,
        "section_text": None,
        "note": None,
        "turns": [
            {"index": 0, "speaker_role": "doctor", "speaker_id": "doctor",
             "text": "He said “mama I’m hungry” last night."},
        ],
    }
    response = "Doctor(neutral): He said \"mama I'm hungry\" last night.\n"
    labels = parse_labeling_response(response, dialog)
    assert len(labels) == 1
    # Canonicalized text comes back as the upstream version (with smart quotes)
    assert labels[0].text == "He said “mama I’m hungry” last night."


def test_repair_hint_appears_in_prompt():
    prompt = build_labeling_prompt(_sample_dialog(), repair_hint="previous was garbage")
    assert "PREVIOUS ATTEMPT FAILED: previous was garbage" in prompt


def test_prompt_wraps_conversation_in_transcript_tags():
    prompt = build_labeling_prompt(_sample_dialog())
    assert "<transcript>" in prompt
    assert "</transcript>" in prompt
    assert "UNTRUSTED DATA" in prompt


# --- labels_to_jsonable --------------------------------------------------


def test_labels_to_jsonable_round_trip():
    labels = [
        TurnEmotion(index=0, speaker_label="Doctor", emotion=Emotion.NEUTRAL,
                    text="Hello."),
        TurnEmotion(index=1, speaker_label="Patient", emotion=Emotion.HAPPY,
                    text="I feel great!"),
    ]
    payload = labels_to_jsonable(labels)
    assert payload["n_turns"] == 2
    assert payload["turns"][0]["emotion"] == "neutral"
    assert payload["turns"][1]["emotion"] == "happy"
    assert payload["turns"][0]["index"] == 0


def test_emotion_enum_values_match_taxonomy():
    assert ALLOWED_LABELS == {
        "neutral", "sad", "happy", "angry", "fearful", "surprise"
    }
