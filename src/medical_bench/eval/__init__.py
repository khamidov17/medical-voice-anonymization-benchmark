"""Phase 8 evaluation utilities."""

from __future__ import annotations

CANONICAL_COLUMNS = [
    "dialog_id",
    "split",
    "source_set",
    "overlap",
    "snr",
    "variant",
    "anon_method",
    "metric_name",
    "metric_value",
    "n_items",
    "n_excluded",
    "excluded_reason",
    "seed",
    "prompt_version",
    "prompt_variant",
    "source_transcript_kind",
    "asr_model",
    "judge_model",
    "summary_model",
    "sample_policy",
    "extra_json",
]


def canonical_row(**kwargs: object) -> dict[str, object]:
    """Return a canonical long-form metric row with missing fields blanked."""
    return {col: kwargs.get(col, "") for col in CANONICAL_COLUMNS}

