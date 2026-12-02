"""Shared Phase 8 script helpers."""

from __future__ import annotations

import json
from pathlib import Path

_VARIANTS = {"diar_mask", "target", "predicted", "oracle"}
_ENGINES = {"selection", "ohnn"}


def _split_variant_engine(part: str) -> tuple[str | None, str | None]:
    if "_" in part:
        head, _, tail = part.rpartition("_")
        if head in _VARIANTS and tail in _ENGINES:
            return head, tail
    return None, None


def load_upstream(processed: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for path in sorted(processed.glob("*_*.jsonl")):
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                # Require BOTH dialog_id and turns: the glob also matches
                # metadata files like voice_assignments.jsonl which carry
                # dialog_id but no turns; without this guard they overwrite
                # real upstream entries with empty-transcript rows.
                if "dialog_id" in row and "turns" in row:
                    out[row["dialog_id"]] = row
    return out


def infer_source_set(root: Path, rel_parts: tuple[str, ...]) -> str:
    for part in (*root.parts, *rel_parts):
        if part in {"set_a", "set_b", "set_c", "set_c_perturn", "set_d", "primock57", "fareez2022"}:
            return "set_c" if part == "set_c_perturn" else part
    return root.name


def infer_variant(root: Path, rel_parts: tuple[str, ...], timing: dict | None = None) -> str:
    if timing and timing.get("anon_variant") in _VARIANTS:
        return timing["anon_variant"]
    # Path fallback: only root.name + rel_parts. Scanning full ancestry would
    # misclassify if a parent dir happens to be named "target"/"oracle".
    for part in (root.name, *rel_parts):
        if part in _VARIANTS:
            return part
        v, _ = _split_variant_engine(part)
        if v:
            return v
    return "original"


def infer_overlap(rel_parts: tuple[str, ...]) -> str:
    return next((p for p in rel_parts if p.startswith("overlap_")), "overlap_00")


def infer_snr(rel_parts: tuple[str, ...]) -> str:
    return next((p for p in rel_parts if p.startswith("snr_")), "clean")


def infer_anon_method(root: Path, rel_parts: tuple[str, ...] = (), timing: dict | None = None) -> str:
    if timing and timing.get("anon_variant") in _VARIANTS:
        return "anon"
    for part in (root.name, *rel_parts):
        if part == "anon" or part in _VARIANTS:
            return "anon"
        if _split_variant_engine(part)[0]:
            return "anon"
    return "none"
