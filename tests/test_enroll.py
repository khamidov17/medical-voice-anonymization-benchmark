from __future__ import annotations

from pathlib import Path

import pytest

from medical_bench.anon.enroll import (
    choose_enrollment,
    find_source_utterances,
    index_librispeech,
    normalize_text,
    pick_heldout,
)


def _make_trans(root: Path, spk: str, chap: str, lines: dict[str, str]) -> None:
    d = root / "test-clean" / spk / chap
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{spk}-{chap}.trans.txt").write_text(
        "\n".join(f"{spk}-{chap}-{idx} {text}" for idx, text in lines.items())
    )
    for idx in lines:
        (d / f"{spk}-{chap}-{idx}.flac").write_bytes(b"")  # presence only; logic is text/path


def test_normalize_text_matches_across_case_and_punctuation() -> None:
    pool = "The influence which the Timaeus has exercised, upon posterity."
    libri = "THE INFLUENCE WHICH THE TIMAEUS HAS EXERCISED UPON POSTERITY"
    assert normalize_text(pool) == normalize_text(libri)


def test_index_librispeech(tmp_path: Path) -> None:
    _make_trans(tmp_path, "1089", "134686", {"0000": "HELLO WORLD", "0001": "GOODBYE NOW"})
    index = index_librispeech(tmp_path / "test-clean")
    assert set(u.utt_id for u in index["1089"]) == {"1089-134686-0000", "1089-134686-0001"}
    assert index["1089"][0].chapter_id == "134686"


def test_find_source_exact_and_none(tmp_path: Path) -> None:
    _make_trans(tmp_path, "61", "70968", {"0000": "THE QUICK BROWN FOX", "0001": "JUMPS OVER"})
    utts = index_librispeech(tmp_path / "test-clean")["61"]
    ids, method = find_source_utterances(utts, "The quick brown fox.")
    assert method == "exact" and ids == ["61-70968-0000"]
    ids2, method2 = find_source_utterances(utts, "completely different sentence")
    assert method2 == "none" and ids2 == []


def test_find_source_containment(tmp_path: Path) -> None:
    _make_trans(tmp_path, "61", "70968", {"0000": "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG"})
    utts = index_librispeech(tmp_path / "test-clean")["61"]
    ids, method = find_source_utterances(utts, "the quick brown fox jumps over")  # truncated prompt
    assert method == "containment" and ids == ["61-70968-0000"]


def test_pick_heldout_excludes_and_prefers_other_chapter(tmp_path: Path) -> None:
    _make_trans(tmp_path, "200", "111", {"0000": "PROMPT SOURCE", "0001": "SAME CHAPTER ALT"})
    _make_trans(tmp_path, "200", "222", {"0000": "OTHER CHAPTER ONE", "0001": "OTHER CHAPTER TWO"})
    utts = index_librispeech(tmp_path / "test-clean")["200"]
    chosen = pick_heldout(utts, ["200-111-0000"], seed_key="200")
    assert chosen.utt_id != "200-111-0000"
    assert chosen.chapter_id == "222"  # prefers the chapter the prompt did NOT come from


def test_pick_heldout_deterministic(tmp_path: Path) -> None:
    _make_trans(tmp_path, "200", "222", {"0000": "A", "0001": "B", "0002": "C"})
    utts = index_librispeech(tmp_path / "test-clean")["200"]
    a = pick_heldout(utts, [], seed_key="200")
    b = pick_heldout(utts, [], seed_key="200")
    assert a.utt_id == b.utt_id


def test_pick_heldout_no_candidate_raises(tmp_path: Path) -> None:
    _make_trans(tmp_path, "200", "111", {"0000": "ONLY ONE"})
    utts = index_librispeech(tmp_path / "test-clean")["200"]
    with pytest.raises(ValueError, match="no held-out candidate"):
        pick_heldout(utts, ["200-111-0000"], seed_key="200")


def test_choose_enrollment_fails_closed_when_source_unknown(tmp_path: Path) -> None:
    _make_trans(tmp_path, "300", "111", {"0000": "FOO BAR", "0001": "BAZ QUX"})
    utts = index_librispeech(tmp_path / "test-clean")["300"]
    # prompt transcript matches nothing → fail closed (None), never guess.
    assert choose_enrollment(utts, "totally unrelated text", speaker_id="300") is None


def test_choose_enrollment_excludes_source(tmp_path: Path) -> None:
    _make_trans(tmp_path, "300", "111", {"0000": "FOO BAR"})
    _make_trans(tmp_path, "300", "222", {"0000": "HELD OUT LINE"})
    utts = index_librispeech(tmp_path / "test-clean")["300"]
    choice = choose_enrollment(utts, "Foo bar.", speaker_id="300")
    assert choice is not None
    assert choice.chosen_utt_id == "300-222-0000"
    assert choice.excluded_utt_ids == ["300-111-0000"]


def test_find_source_exact_multi_excludes_all_duplicates(tmp_path: Path) -> None:
    # Two utterances with identical text → both must be excluded (never half-exclude
    # the true source). method == 'exact_multi'.
    _make_trans(tmp_path, "400", "111", {"0000": "SAME LINE HERE", "0001": "SAME LINE HERE"})
    utts = index_librispeech(tmp_path / "test-clean")["400"]
    ids, method = find_source_utterances(utts, "Same line here.")
    assert method == "exact_multi"
    assert ids == ["400-111-0000", "400-111-0001"]


def test_find_source_containment_multi(tmp_path: Path) -> None:
    # Prompt text contained in two different utterances → exclude both.
    _make_trans(tmp_path, "401", "111", {
        "0000": "ALPHA BETA GAMMA DELTA", "0001": "ALPHA BETA GAMMA EPSILON"})
    utts = index_librispeech(tmp_path / "test-clean")["401"]
    ids, method = find_source_utterances(utts, "alpha beta gamma")
    assert method == "containment_multi"
    assert ids == ["401-111-0000", "401-111-0001"]


def test_find_source_containment_libri_in_prompt(tmp_path: Path) -> None:
    # The OTHER containment direction: the LibriSpeech text is contained in the prompt.
    _make_trans(tmp_path, "402", "111", {"0000": "BROWN FOX"})
    utts = index_librispeech(tmp_path / "test-clean")["402"]
    ids, method = find_source_utterances(utts, "the quick brown fox jumps")
    assert method == "containment" and ids == ["402-111-0000"]


def test_find_source_empty_prompt_is_none(tmp_path: Path) -> None:
    _make_trans(tmp_path, "403", "111", {"0000": "ANYTHING"})
    utts = index_librispeech(tmp_path / "test-clean")["403"]
    assert find_source_utterances(utts, "   ")[1] == "none"
    assert find_source_utterances(utts, "")[1] == "none"


def test_pick_heldout_min_text_chars_filters_and_fails_closed(tmp_path: Path) -> None:
    # All non-excluded candidates shorter than the threshold → must raise (fail closed)
    # rather than hand back an un-synthesizable utterance.
    _make_trans(tmp_path, "500", "111", {"0000": "PROMPT", "0001": "SHORT", "0002": "TINY"})
    utts = index_librispeech(tmp_path / "test-clean")["500"]
    with pytest.raises(ValueError, match="min_text_chars"):
        pick_heldout(utts, ["500-111-0000"], seed_key="500", min_text_chars=24)


def test_pick_heldout_min_text_chars_keeps_long_enough(tmp_path: Path) -> None:
    _make_trans(tmp_path, "501", "111", {
        "0000": "PROMPT SOURCE LINE", "0001": "X",
        "0002": "THIS HELD OUT UTTERANCE IS DEFINITELY LONG ENOUGH TO CLONE"})
    utts = index_librispeech(tmp_path / "test-clean")["501"]
    chosen = pick_heldout(utts, ["501-111-0000"], seed_key="501", min_text_chars=24)
    assert chosen.utt_id == "501-111-0002"  # the only candidate >= 24 chars
