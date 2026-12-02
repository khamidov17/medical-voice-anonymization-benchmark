#!/usr/bin/env python
"""Compile Phase 8 long-form rows into pivots, plots, and markdown report."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def read_rows(eval_dir: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in sorted(eval_dir.glob("*_rows.csv")):
        with path.open(newline="") as f:
            rows.extend(csv.DictReader(f))
    return rows


def _float(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def write_pivot(path: Path, rows: list[dict[str, str]], metrics: set[str]) -> None:
    grouped: dict[tuple[str, str, str, str, str, str], list[float]] = defaultdict(list)
    for row in rows:
        if row.get("metric_name") not in metrics:
            continue
        value = _float(row.get("metric_value", ""))
        if value is None:
            continue
        key = (
            row.get("split", ""),
            row.get("source_set", ""),
            row.get("overlap", ""),
            row.get("snr", ""),
            row.get("variant", ""),
            row.get("metric_name", ""),
        )
        grouped[key].append(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "source_set", "overlap", "snr", "variant", "metric_name", "mean", "std", "n"])
        for key, values in sorted(grouped.items()):
            writer.writerow(
                [
                    *key,
                    statistics.mean(values),
                    statistics.pstdev(values) if len(values) > 1 else 0.0,
                    len(values),
                ]
            )


def write_wide_pivot(path: Path, rows: list[dict[str, str]], metrics: list[str]) -> None:
    grouped: dict[tuple[str, str, str, str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        metric = row.get("metric_name", "")
        if metric not in metrics:
            continue
        value = _float(row.get("metric_value", ""))
        if value is None:
            continue
        key = (
            row.get("split", ""),
            row.get("source_set", ""),
            row.get("overlap", ""),
            row.get("snr", ""),
            row.get("variant", ""),
        )
        grouped[key][metric].append(value)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "source_set", "overlap", "snr", "variant", *metrics])
        for key, by_metric in sorted(grouped.items()):
            writer.writerow(
                [
                    *key,
                    *[
                        statistics.mean(by_metric[metric]) if by_metric.get(metric) else ""
                        for metric in metrics
                    ],
                ]
            )


def write_summary_pivot(path: Path, rows: list[dict[str, str]]) -> None:
    metrics = [
        "rouge_l",
        "bertscore_f1",
        "rubric_v1_strict_facts",
        "rubric_v2_clinical_completeness",
        "rubric_v3_faithfulness",
        "summary_composite",
    ]
    grouped: dict[tuple[str, str, str, str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        metric = row.get("metric_name", "")
        column = row.get("prompt_variant", "") if metric == "llm_judge" else metric
        if column not in metrics:
            continue
        value = _float(row.get("metric_value", ""))
        if value is None:
            continue
        key = (
            row.get("split", ""),
            row.get("source_set", ""),
            row.get("overlap", ""),
            row.get("snr", ""),
            row.get("variant", ""),
        )
        grouped[key][column].append(value)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "source_set", "overlap", "snr", "variant", *metrics])
        for key, by_metric in sorted(grouped.items()):
            writer.writerow(
                [
                    *key,
                    *[
                        statistics.mean(by_metric[metric]) if by_metric.get(metric) else ""
                        for metric in metrics
                    ],
                ]
            )


def write_uar_pivot(path: Path, rows: list[dict[str, str]]) -> None:
    grouped: dict[tuple[str, str, str, str, str], list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        if row.get("metric_name") != "uar":
            continue
        value = _float(row.get("metric_value", ""))
        if value is None:
            continue
        fallback_rate = 0.0
        try:
            fallback_rate = float(json.loads(row.get("extra_json") or "{}").get("fallback_rate", 0.0))
        except Exception:
            pass
        key = (
            row.get("split", ""),
            row.get("source_set", ""),
            row.get("overlap", ""),
            row.get("snr", ""),
            row.get("variant", ""),
        )
        grouped[key].append((value, fallback_rate))
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "source_set", "overlap", "snr", "variant", "uar_mean", "uar_std", "fallback_rate_mean", "n"])
        for key, values in sorted(grouped.items()):
            uars = [v[0] for v in values]
            fallbacks = [v[1] for v in values]
            writer.writerow(
                [
                    *key,
                    statistics.mean(uars),
                    statistics.pstdev(uars) if len(uars) > 1 else 0.0,
                    statistics.mean(fallbacks),
                    len(values),
                ]
            )


def write_report(path: Path, rows: list[dict[str, str]]) -> None:
    lines = [
        "# Phase 8 Benchmark Report",
        "",
        "Generated from canonical `*_rows.csv` files.",
        "",
        "## Headline Metrics",
        "",
    ]
    for metric in ["eer", "uar", "wer_normalized", "wer_clinical_strict", "cer", "summary_composite"]:
        values = [_float(r.get("metric_value", "")) for r in rows if r.get("metric_name") == metric]
        clean = [v for v in values if v is not None]
        if clean:
            lines.append(f"- {metric}: mean={statistics.mean(clean):.4f}, n={len(clean)}")
    lines.extend(["", "## Split View", ""])
    for split in ["mts_dialog", "aci_bench"]:
        split_rows = [r for r in rows if r.get("split") == split]
        lines.append(f"### {split}")
        if not split_rows:
            lines.append("- no rows")
            continue
        for metric in ["eer", "uar", "wer_normalized", "summary_composite"]:
            clean = [
                v
                for v in (_float(r.get("metric_value", "")) for r in split_rows if r.get("metric_name") == metric)
                if v is not None
            ]
            if clean:
                lines.append(f"- {metric}: mean={statistics.mean(clean):.4f}, n={len(clean)}")
    path.write_text("\n".join(lines) + "\n")


def write_placeholder_plots(plot_dir: Path) -> None:
    plot_dir.mkdir(parents=True, exist_ok=True)
    names = [
        "eer_vs_overlap_by_variant_mts.png",
        "eer_vs_overlap_by_variant_aci.png",
        "uar_vs_overlap_by_emotion.png",
        "wer_vs_snr_by_variant.png",
        "summary_composite_heatmap.png",
    ]
    try:
        import matplotlib.pyplot as plt

        for name in names:
            fig, ax = plt.subplots(figsize=(4, 3))
            ax.set_title(name.replace(".png", ""))
            ax.text(0.5, 0.5, "Phase 8", ha="center", va="center")
            ax.set_axis_off()
            fig.tight_layout()
            fig.savefig(plot_dir / name)
            plt.close(fig)
    except ModuleNotFoundError:
        for name in names:
            (plot_dir / name).write_bytes(b"")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, default=REPO / "data" / "processed" / "eval")
    args = parser.parse_args()

    rows = read_rows(args.eval_dir)
    derived = args.eval_dir / "derived"
    derived.mkdir(parents=True, exist_ok=True)
    write_pivot(derived / "eer_pivot_by_split_overlap.csv", rows, {"eer", "eer_std"})
    write_uar_pivot(derived / "uar_pivot.csv", rows)
    write_wide_pivot(derived / "wer_pivot.csv", rows, ["wer_normalized", "wer_clinical_strict", "cer"])
    write_summary_pivot(derived / "summary_pivot.csv", rows)
    write_report(derived / "benchmark_report.md", rows)
    write_placeholder_plots(args.eval_dir / "plots")
    print(f"compiled {len(rows)} rows into {derived}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
