"""Tests for the timing-first variant/anon-method inference helpers."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from eval_common import infer_anon_method, infer_variant  # noqa: E402


def test_timing_first_diar_mask_variant() -> None:
    timing = {"anon_variant": "diar_mask", "anon_engine": "selection"}
    assert infer_variant(Path("/tmp/anywhere"), (), timing) == "diar_mask"


def test_timing_first_target_variant() -> None:
    timing = {"anon_variant": "target", "anon_engine": "ohnn"}
    assert infer_variant(Path("/tmp/x"), (), timing) == "target"


def test_path_fallback_recognises_diar_mask_selection_root_name() -> None:
    assert (
        infer_variant(Path("/srv/diar_mask_selection"), ("set_a", "d1"), None)
        == "diar_mask"
    )


def test_path_fallback_recognises_target_ohnn_root_name() -> None:
    assert (
        infer_variant(Path("/srv/target_ohnn"), ("set_a", "d1"), None)
        == "target"
    )


def test_path_fallback_returns_original_when_nothing_matches() -> None:
    assert infer_variant(Path("/srv/raw"), ("set_a", "d1"), None) == "original"


def test_path_fallback_no_full_ancestry_false_match() -> None:
    """A parent dir literally named 'target' must NOT misclassify the run."""
    # root.name is 'unrelated'; only root.name + rel_parts are scanned, so the
    # 'target' parent in the absolute path must be ignored.
    root = Path("/tmp/target/some/run/unrelated")
    assert infer_variant(root, ("set_a", "d1"), None) == "original"
    assert infer_anon_method(root, ("set_a", "d1"), None) == "none"


def test_predicted_and_oracle_legacy_cases_still_work() -> None:
    assert infer_variant(Path("/srv/predicted"), (), None) == "predicted"
    assert infer_variant(Path("/srv/oracle"), (), None) == "oracle"


def test_anon_method_timing_first() -> None:
    timing = {"anon_variant": "diar_mask"}
    assert infer_anon_method(Path("/tmp/anywhere"), (), timing) == "anon"


def test_anon_method_path_fallback_root_name() -> None:
    assert infer_anon_method(Path("/srv/diar_mask_selection"), (), None) == "anon"
    assert infer_anon_method(Path("/srv/target_ohnn"), (), None) == "anon"


def test_anon_method_path_fallback_legacy_anon_dirname() -> None:
    assert infer_anon_method(Path("/srv/anon"), (), None) == "anon"


def test_anon_method_none_for_original_root() -> None:
    assert infer_anon_method(Path("/srv/raw"), (), None) == "none"
    assert infer_anon_method(Path("/srv/processed/set_a"), ("d1",), None) == "none"
