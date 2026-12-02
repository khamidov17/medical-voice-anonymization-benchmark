"""CosyVoice instruct2 prompts for Phase 5b emotion re-synthesis."""

from __future__ import annotations

_PROMPT_PREFIX = "You are a helpful assistant. "
_PROMPT_SUFFIX = "<|endofprompt|>"


def _wrap(core: str) -> str:
    return f"{_PROMPT_PREFIX}{core}{_PROMPT_SUFFIX}"


EMOTION_TO_INSTRUCTION = {
    "sad": _wrap("Say this in a sad, controlled tone, as if disappointed."),
    "happy": _wrap("Say this in a pleasant, mildly upbeat tone."),
    "angry": _wrap("Say this in a slightly frustrated, firm tone."),
    "fearful": _wrap("Say this in a worried, anxious tone."),
    "surprise": _wrap("Say this in a mildly surprised tone."),
}

INSTRUCT_MAPPING_VERSION = "phase5b-rev4"
