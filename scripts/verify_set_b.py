"""Post-hoc QA for Set B (plan §4 Step 10 + §11 failure mode #5).

Walks `data/processed/set_b/overlap_*/{dialog}/timing.json` and reports:

  * Per-ratio coverage (how many dialogs rendered).
  * Per-ratio mean / p50 / p95 of `actual_overlap_ratio`.
  * Dialogs where `|actual - achievable| > 2 percentage points` (rendering
    drift — a potential bug). NOT flagged if `achievable < target` (that's
    a data limitation, recorded honestly).
  * Dialogs that triggered N_max back-off (informational).

Important: this verifier reads `timing.json` (the scheduled-interval truth),
NOT the waveform. The rendered dialog.wav is the FAITHFUL output
of the scheduled intervals.

Usage:
  python scripts/verify_set_b.py
  python scripts/verify_set_b.py --drift-threshold 0.02
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean, median

REPO = Path(__file__).resolve().parent.parent
DEFAULT_SET_DIR = REPO / "data" / "processed" / "set_b"


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    k = int(round((p / 100.0) * (len(s) - 1)))
    return s[max(0, min(len(s) - 1, k))]


def audit_ratio_dir(ratio_dir: Path, *, drift_threshold: float) -> dict:
    report = {
        "ratio_dir": ratio_dir.name,
        "n_dialogs": 0,
        "actual_ratios": [],
        "achievability_shortfall": 0,
        "drift_above_threshold": [],
        "backoff_dialogs": [],
        "missing_timing_json": [],
    }
    if not ratio_dir.is_dir():
        return report
    for dialog_dir in sorted(ratio_dir.iterdir()):
        if not dialog_dir.is_dir():
            continue
        timing_path = dialog_dir / "timing.json"
        if not timing_path.is_file():
            report["missing_timing_json"].append(dialog_dir.name)
            continue
        payload = json.loads(timing_path.read_text())
        report["n_dialogs"] += 1
        actual = float(payload["actual_overlap_ratio"])
        achievable = float(payload["achievable_overlap_ratio"])
        target = float(payload["target_overlap_ratio"])
        report["actual_ratios"].append(actual)
        # `expected` is what the solver was supposed to realize:
        #   - if target ≤ achievable, the solver aimed at target;
        #   - if target > achievable, the solver clamped to achievable.
        # We flag drift only when the solver missed `expected` by more than
        # `drift_threshold`. Pure achievability shortfall (target > max) is
        # surfaced separately — that's data, not bug.
        expected = min(target, achievable)
        if achievable + 1e-9 < target:
            report["achievability_shortfall"] += 1
        if abs(actual - expected) > drift_threshold:
            report["drift_above_threshold"].append(
                {
                    "dialog": dialog_dir.name,
                    "actual": actual,
                    "expected": expected,
                    "drift": actual - expected,
                }
            )
        if payload.get("n_max_backoff_pairs"):
            report["backoff_dialogs"].append(dialog_dir.name)
    return report


def print_report(report: dict) -> None:
    actuals = report["actual_ratios"]
    print(f"\n=== {report['ratio_dir']} ===")
    print(f"  dialogs rendered: {report['n_dialogs']}")
    if actuals:
        print(
            f"  actual_overlap_ratio: mean={mean(actuals):.4f} "
            f"median={median(actuals):.4f} p95={_percentile(actuals, 95):.4f}"
        )
    if report["achievability_shortfall"]:
        print(
            f"  achievability_shortfall: "
            f"{report['achievability_shortfall']} (target > max — data limitation, not bug)"
        )
    if report["backoff_dialogs"]:
        print(f"  N_max back-offs in {len(report['backoff_dialogs'])} dialogs (informational)")
    if report["drift_above_threshold"]:
        print(f"  DRIFT > threshold in {len(report['drift_above_threshold'])} dialogs:")
        for row in report["drift_above_threshold"][:5]:
            print(
                f"    {row['dialog']}: actual={row['actual']:.4f} "
                f"expected={row['expected']:.4f} drift={row['drift']:+.4f}"
            )
        if len(report["drift_above_threshold"]) > 5:
            print(f"    ... and {len(report['drift_above_threshold']) - 5} more")
    if report["missing_timing_json"]:
        print(f"  missing timing.json in {len(report['missing_timing_json'])} dialogs")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--drift-threshold",
        type=float,
        default=0.02,
        help="absolute |actual-achievable| difference flagged as drift",
    )
    parser.add_argument(
        "--set-root",
        type=Path,
        default=DEFAULT_SET_DIR,
        help=(
            "Root containing the overlap_NN/{dialog}/timing.json trees "
            "(default: data/processed/set_b). For Phase 5c pass "
            "data/processed/set_c."
        ),
    )
    args = parser.parse_args()
    set_root = args.set_root.resolve() if isinstance(args.set_root, Path) else Path(args.set_root).resolve()

    if not set_root.is_dir():
        print(f"set root not found: {set_root}", file=sys.stderr)
        return 2

    ratio_dirs = sorted(d for d in set_root.iterdir() if d.is_dir() and d.name.startswith("overlap_"))
    if not ratio_dirs:
        print(f"no overlap_NN/ subdirectories under {set_root}", file=sys.stderr)
        return 2

    any_drift = False
    for rd in ratio_dirs:
        report = audit_ratio_dir(rd, drift_threshold=args.drift_threshold)
        print_report(report)
        if report["drift_above_threshold"]:
            any_drift = True

    return 1 if any_drift else 0


if __name__ == "__main__":
    raise SystemExit(main())
