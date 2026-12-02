"""Held-out enrollment selection for Phase 7b (protocol-faithful TSE enrollment).

Pure text/path logic — no audio I/O, no model loading — so it is unit-testable
without LibriSpeech on disk. The scripts (build_enroll_pool.py / build_enroll_synth.py)
do the audio reading, resampling, and TTS.

Recipe (protocol): the TSE enrollment utterance must be a DIFFERENT
utterance from the same speaker than the one used as the TTS voice-cloning prompt
that built the dialog. We find the prompt's source utterance(s) by matching the stored
prompt transcript against LibriSpeech, EXCLUDE them, then pick a held-out utterance
(preferring a different chapter). Fails closed if the prompt source can't be located —
we never risk handing back the prompt utterance itself.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

_NONALNUM = re.compile(r"[^A-Z0-9 ]+")
_WS = re.compile(r"\s+")

# Minimum raw-transcript length for a held-out utterance to be usable by BOTH flavors.
# The synthetic flavor voice-clones the chosen utterance with CosyVoice, whose conv
# kernel underflows on ultra-short text — so the REAL pool must not select an utterance
# the SYNTH pool can't reproduce, or the two flavors would cover different speakers.
# Shared with scripts/build_enroll_synth.py (its MIN_TEXT_CHARS) so they can't drift.
ENROLL_MIN_TEXT_CHARS = 24


def normalize_text(s: str) -> str:
    """Normalize for cross-source matching.

    voice_pool.json transcripts are cased + punctuated ("The influence which...").
    LibriSpeech .trans.txt is normalized uppercase, no punctuation, apostrophes kept
    ("THE INFLUENCE WHICH..."). Uppercase, drop apostrophes/hyphens, strip remaining
    punctuation, collapse whitespace → both sides become identical for clean matches.
    """
    s = s.upper().replace("'", "").replace("-", " ")
    s = _NONALNUM.sub(" ", s)
    return _WS.sub(" ", s).strip()


@dataclass(frozen=True)
class Utterance:
    utt_id: str          # e.g. "1089-134686-0000"
    speaker_id: str      # LibriSpeech speaker, e.g. "1089"
    chapter_id: str      # e.g. "134686"
    text: str            # raw LibriSpeech transcript (uppercase)
    audio_path: Path     # .../1089-134686-0000.flac


@dataclass(frozen=True)
class EnrollChoice:
    speaker_id: str
    chosen_utt_id: str
    chosen_chapter_id: str
    chosen_text: str
    chosen_audio_path: Path
    excluded_utt_ids: list[str] = field(default_factory=list)
    match_method: str = "exact"   # how the prompt source was located


def index_librispeech(subset_root: Path) -> dict[str, list[Utterance]]:
    """Index a LibriSpeech subset dir (e.g. .../LibriSpeech/test-clean).

    Layout: {subset}/{speaker}/{chapter}/{speaker}-{chapter}-{idx}.flac
            {subset}/{speaker}/{chapter}/{speaker}-{chapter}.trans.txt
    Returns {speaker_id: [Utterance, ...]}.
    """
    index: dict[str, list[Utterance]] = {}
    for trans in sorted(subset_root.glob("*/*/*.trans.txt")):
        chapter_dir = trans.parent
        for line in trans.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            utt_id, _, text = line.partition(" ")
            parts = utt_id.split("-")
            if len(parts) != 3:
                continue
            spk, chap, _idx = parts
            index.setdefault(spk, []).append(
                Utterance(
                    utt_id=utt_id,
                    speaker_id=spk,
                    chapter_id=chap,
                    text=text,
                    audio_path=chapter_dir / f"{utt_id}.flac",
                )
            )
    return index


def _token_overlap_ratio(a: str, b: str) -> float:
    """Jaccard token overlap between two normalized strings."""
    ta = set(a.split()); tb = set(b.split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def find_source_utterances(
    utts: list[Utterance], prompt_transcript: str, fuzzy_threshold: float = 0.75
) -> tuple[list[str], str]:
    """Locate the prompt clip's source utterance(s) → the EXCLUDE set.

    Returns (utt_ids, match_method). match_method is one of:
      "exact"         - exactly one normalized-equal utterance
      "exact_multi"   - >1 normalized-equal (rare; exclude all, still safe)
      "containment"   - one utterance whose text contains / is contained by the prompt
      "containment_multi" - several containment hits (exclude all)
      "fuzzy"         - one utterance with token-Jaccard ≥ fuzzy_threshold
                        (handles ASR-vs-LibriSpeech spelling diffs, e.g. defense/defence)
      "fuzzy_multi"   - multiple fuzzy hits above threshold (exclude all; still safe)
      "none"          - no match → caller must FAIL CLOSED

    Excluding extra utterances is harmless (just shrinks the candidate pool); the only
    dangerous outcome is failing to exclude the true source, so "none" is fatal.
    """
    target = normalize_text(prompt_transcript)
    if not target:
        return [], "none"
    norm = {u.utt_id: normalize_text(u.text) for u in utts}
    exact = sorted(uid for uid, t in norm.items() if t == target)
    if len(exact) == 1:
        return exact, "exact"
    if len(exact) > 1:
        return exact, "exact_multi"
    contained = sorted(
        uid for uid, t in norm.items() if t and (target in t or t in target)
    )
    if len(contained) == 1:
        return contained, "containment"
    if len(contained) >= 2:
        return contained, "containment_multi"
    # Fuzzy fallback: token-Jaccard ≥ threshold handles 1–2 word ASR/LibriSpeech diffs
    # (e.g. ASR "defense" vs LibriSpeech "DEFENCE"). At 0.80 over 20–30 tokens this
    # confidently identifies the source without matching unrelated utterances.
    fuzzy = sorted(uid for uid, t in norm.items() if t and _token_overlap_ratio(target, t) >= fuzzy_threshold)
    if len(fuzzy) == 1:
        return fuzzy, "fuzzy"
    if len(fuzzy) >= 2:
        return fuzzy, "fuzzy_multi"
    return [], "none"


def pick_heldout(
    utts: list[Utterance], exclude_ids: list[str], *, seed_key: str,
    min_text_chars: int = 0, extra_exclude: list[str] | None = None
) -> Utterance:
    """Deterministically pick one held-out utterance (∉ exclude set).

    Prefers a chapter other than the prompt's (different recording session). The
    "random" pick is a stable hash of seed_key (= voice_speaker_id) so the pool is
    reproducible across runs. If `min_text_chars > 0`, candidates whose raw transcript
    is shorter than that are dropped first (so the chosen utterance is also
    synth-reproducible). Raises ValueError if no candidate remains.
    """
    excl = set(exclude_ids) | set(extra_exclude or [])
    cands = [u for u in utts if u.utt_id not in excl]
    if min_text_chars > 0:
        cands = [u for u in cands if len(u.text.strip()) >= min_text_chars]
    if not cands:
        raise ValueError(
            "no held-out candidate remains after exclusion"
            + (f" / min_text_chars={min_text_chars}" if min_text_chars else "")
        )
    excluded_chapters = {u.chapter_id for u in utts if u.utt_id in excl}
    diff_chapter = [u for u in cands if u.chapter_id not in excluded_chapters]
    pool = sorted(diff_chapter or cands, key=lambda u: u.utt_id)
    idx = int(hashlib.md5(seed_key.encode()).hexdigest()[:8], 16) % len(pool)
    return pool[idx]


def choose_enrollment(
    utts: list[Utterance], prompt_transcript: str, *, speaker_id: str,
    min_text_chars: int = 0, extra_exclude: list[str] | None = None
) -> EnrollChoice | None:
    """Full per-speaker selection. Returns None if the prompt source can't be
    located (fail closed) so the caller records it as unmatched.

    `min_text_chars` (default 0 = off) is forwarded to pick_heldout; the build_enroll_pool
    script passes ENROLL_MIN_TEXT_CHARS so the real pool only selects synth-reproducible
    utterances. A speaker with no long-enough held-out utterance raises in pick_heldout
    and is recorded as unmatched (fail closed), keeping the real/synth flavors aligned.
    """
    if not utts:
        return None
    exclude_ids, method = find_source_utterances(utts, prompt_transcript)
    if method == "none":
        return None
    chosen = pick_heldout(utts, exclude_ids, seed_key=speaker_id,
                          min_text_chars=min_text_chars, extra_exclude=extra_exclude)
    return EnrollChoice(
        speaker_id=speaker_id,
        chosen_utt_id=chosen.utt_id,
        chosen_chapter_id=chosen.chapter_id,
        chosen_text=chosen.text,
        chosen_audio_path=chosen.audio_path,
        excluded_utt_ids=exclude_ids,
        match_method=method,
    )
