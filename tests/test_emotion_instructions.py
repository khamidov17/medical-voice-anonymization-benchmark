import pytest

from medical_bench.emotion.instructions import EMOTION_TO_INSTRUCTION, INSTRUCT_MAPPING_VERSION


def test_instruction_map_covers_non_neutral_only() -> None:
    assert set(EMOTION_TO_INSTRUCTION) == {"sad", "happy", "angry", "fearful", "surprise"}
    assert "neutral" not in EMOTION_TO_INSTRUCTION


def test_instruction_values_are_wrapped() -> None:
    for value in EMOTION_TO_INSTRUCTION.values():
        assert value.startswith("You are a helpful assistant. ")
        assert value.endswith("<|endofprompt|>")


def test_instruction_mapping_version_pin() -> None:
    assert INSTRUCT_MAPPING_VERSION == "phase5b-rev4"


def test_neutral_lookup_raises_key_error() -> None:
    with pytest.raises(KeyError):
        EMOTION_TO_INSTRUCTION["neutral"]


@pytest.mark.parametrize(
    ("emotion", "core"),
    [
        ("sad", "Say this in a sad, controlled tone, as if disappointed."),
        ("happy", "Say this in a pleasant, mildly upbeat tone."),
        ("angry", "Say this in a slightly frustrated, firm tone."),
        ("fearful", "Say this in a worried, anxious tone."),
        ("surprise", "Say this in a mildly surprised tone."),
    ],
)
def test_instruction_exact_strings(emotion: str, core: str) -> None:
    assert EMOTION_TO_INSTRUCTION[emotion] == f"You are a helpful assistant. {core}<|endofprompt|>"
