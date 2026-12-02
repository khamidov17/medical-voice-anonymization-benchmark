"""Deterministic speaker-verification pair sampling for Phase 8 EER."""

from __future__ import annotations

import hashlib
import itertools
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class EmbeddingRecord:
    dialog_id: str
    voice_speaker_id: str
    split: str
    source_set: str
    overlap: str
    snr: str
    variant: str
    role: str = ""
    duration_bin: str = ""
    embedding: object | None = None

    @property
    def bucket_key(self) -> tuple[str, str, str, str, str]:
        return (self.split, self.source_set, self.overlap, self.snr, self.variant)

    @property
    def strata_key(self) -> tuple[str, str, str, str, str, str]:
        return (
            self.split,
            self.source_set,
            self.overlap,
            self.snr,
            self.role,
            self.duration_bin,
        )


Pair = tuple[EmbeddingRecord, EmbeddingRecord]


def md5_int(value: str) -> int:
    return int(hashlib.md5(value.encode()).hexdigest(), 16)


def _pair_key(pair: Pair, seed: int, label: str) -> tuple[int, str, str]:
    a, b = pair
    left = f"{a.dialog_id}:{a.voice_speaker_id}"
    right = f"{b.dialog_id}:{b.voice_speaker_id}"
    if right < left:
        left, right = right, left
    digest = md5_int(f"{seed}:{label}:{left}:{right}")
    return digest, left, right


def _take_md5(pairs: Iterable[Pair], *, n: int, seed: int, label: str) -> list[Pair]:
    ordered = sorted(pairs, key=lambda p: _pair_key(p, seed, label))
    return ordered[: min(n, len(ordered))]


def sample_same_speaker_pairs(
    records: list[EmbeddingRecord],
    *,
    n_pairs: int = 5000,
    seed: int = 0,
) -> list[Pair]:
    """Sample matching-voice cross-dialog pairs within each bucket."""
    by_voice: dict[tuple[tuple[str, str, str, str, str], str], list[EmbeddingRecord]] = defaultdict(list)
    for rec in records:
        by_voice[(rec.bucket_key, rec.voice_speaker_id)].append(rec)

    candidates: list[Pair] = []
    for group in by_voice.values():
        for a, b in itertools.combinations(group, 2):
            if a.dialog_id != b.dialog_id:
                candidates.append((a, b))
    return _take_md5(candidates, n=n_pairs, seed=seed, label="same")


def duration_bin(seconds: float) -> str:
    if seconds < 5:
        return "lt5"
    if seconds < 15:
        return "05_15"
    if seconds < 30:
        return "15_30"
    return "gte30"


def _same_pair_strata_distribution(pairs: list[Pair]) -> dict[tuple[str, str, str, str, str, str], int]:
    counts: dict[tuple[str, str, str, str, str, str], int] = defaultdict(int)
    for a, b in pairs:
        # Same-speaker pairs should have matching role/duration strata in the
        # common case. When they differ, count both sides so negatives match the
        # marginal distribution rather than inventing an impossible joint key.
        counts[a.strata_key] += 1
        if b.strata_key != a.strata_key:
            counts[b.strata_key] += 1
    return counts


def sample_different_speaker_pairs(
    records: list[EmbeddingRecord],
    same_pairs: list[Pair],
    *,
    n_pairs: int = 5000,
    seed: int = 0,
) -> list[Pair]:
    """Sample different-speaker pairs matched to positive-pair strata."""
    by_bucket_strata: dict[
        tuple[tuple[str, str, str, str, str], tuple[str, str, str, str, str, str]],
        list[EmbeddingRecord],
    ] = defaultdict(list)
    for rec in records:
        by_bucket_strata[(rec.bucket_key, rec.strata_key)].append(rec)

    strata_counts = _same_pair_strata_distribution(same_pairs)
    total_strata_events = sum(strata_counts.values())
    if total_strata_events == 0:
        return []

    candidates_by_strata: dict[tuple[str, str, str, str, str, str], list[Pair]] = {}
    for (bucket, strata), group in by_bucket_strata.items():
        candidates: list[Pair] = []
        for a, b in itertools.combinations(group, 2):
            if a.voice_speaker_id != b.voice_speaker_id and a.dialog_id != b.dialog_id:
                candidates.append((a, b))
        if candidates:
            candidates_by_strata[strata] = candidates_by_strata.get(strata, []) + candidates

    sampled: list[Pair] = []
    for strata, count in sorted(strata_counts.items()):
        candidates = candidates_by_strata.get(strata, [])
        if not candidates:
            continue
        quota = max(1, round(n_pairs * count / total_strata_events))
        sampled.extend(_take_md5(candidates, n=quota, seed=seed, label=f"diff:{strata}"))

    return _take_md5(sampled, n=n_pairs, seed=seed, label="diff:final")


def sample_eer_pairs(
    records: list[EmbeddingRecord],
    *,
    n_positive: int = 5000,
    n_negative: int = 5000,
    seed: int = 0,
) -> tuple[list[Pair], list[Pair]]:
    positives = sample_same_speaker_pairs(records, n_pairs=n_positive, seed=seed)
    negatives = sample_different_speaker_pairs(
        records,
        positives,
        n_pairs=n_negative,
        seed=seed,
    )
    return positives, negatives

