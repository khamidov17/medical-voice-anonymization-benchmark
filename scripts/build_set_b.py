"""Phase 4 — Set B build driver (also reused for Phase 5c Set C overlap).

Reads per-turn manifests from `--input-root` (default `data/processed/set_a`),
renders overlap-mixed dialogs at the locked ratios {0%, 5%, 20%}, and writes
outputs to `--output-root` (default `data/processed/set_b`).

Phase 5c reuses this driver verbatim by passing
`--input-root data/processed/set_c_perturn --output-root data/processed/set_c`.
The overlap mixer (rev 8) is set-agnostic — manifests with
extra fields (e.g. Set C's `requested_emotion` / `realized_emotion` /
`fallback` / `source` / `instruction`) are read transparently.

Sharding: deterministic via MD5(dialog_id) % num_shards. Same scheme as
`scripts/synth_set_a.py`, so a 6-worker launcher can reuse the same
wrapper pattern. Both phases are CPU-only — the `--shard` flag exists
purely for parallelism, not GPU pinning.

Resume-on-failure: a dialog/ratio combo with all three output artifacts
present (`dialog.wav`, `dialog.rttm`, `timing.json`) is skipped.

Usage:
  # Phase 4 (Set B) — default
  python scripts/build_set_b.py --shard 0 --num-shards 6
  # Phase 5c (Set C)
  python scripts/build_set_b.py --shard 0 --num-shards 6 \\
      --input-root data/processed/set_c_perturn \\
      --output-root data/processed/set_c
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from medical_bench.overlap.pipeline import (
    output_already_exists,
    render_one_dialog,
    set_b_dialog_dir,
    write_pipeline_outputs,
)
from medical_bench.overlap.ratio import VALID_TARGET_RATIOS, parse_target_ratio

class _ShardDefault(logging.Filter):
    """Inject a default `shard` attribute so library-side log records don't
    blow up the formatter when they propagate through the root handler.
    """

    def __init__(self, shard_label: str) -> None:
        super().__init__()
        self.shard_label = shard_label

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: D401
        if not hasattr(record, "shard"):
            record.shard = self.shard_label
        return True


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [shard %(shard)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("build_set_b")

DEFAULT_INPUT_ROOT = REPO / "data" / "processed" / "set_a"
DEFAULT_OUTPUT_ROOT = REPO / "data" / "processed" / "set_b"


def _md5_shard(s: str, num_shards: int) -> int:
    return int(hashlib.md5(s.encode()).hexdigest()[:16], 16) % num_shards


def iter_manifests(shard: int, num_shards: int, input_root: Path):
    """Yield `(dialog_id, manifest_path, manifest)` for this shard."""
    for manifest_path in sorted(input_root.glob("*/manifest.json")):
        try:
            manifest = json.loads(manifest_path.read_text())
        except json.JSONDecodeError:
            log.error("invalid manifest, skipping: %s", manifest_path)
            continue
        dialog_id = manifest["dialog_id"]
        if _md5_shard(dialog_id, num_shards) != shard:
            continue
        yield dialog_id, manifest_path, manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument(
        "--ratios",
        nargs="*",
        type=float,
        default=list(VALID_TARGET_RATIOS),
        help="target overlap ratios (default: all locked values)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="cap dialogs processed per shard (for smoke tests)",
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=DEFAULT_INPUT_ROOT,
        help=(
            "Per-turn manifest source (default: data/processed/set_a). "
            "For Phase 5c pass data/processed/set_c_perturn."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=(
            "Where overlap-mixed dialogs land (default: data/processed/set_b). "
            "For Phase 5c pass data/processed/set_c."
        ),
    )
    args = parser.parse_args()
    args.input_root = args.input_root.resolve()
    args.output_root = args.output_root.resolve()
    if not args.input_root.is_dir():
        print(f"input-root does not exist: {args.input_root}", file=sys.stderr)
        return 2

    if args.num_shards < 1 or args.shard < 0 or args.shard >= args.num_shards:
        print(f"invalid shard config: shard={args.shard}, num_shards={args.num_shards}",
              file=sys.stderr)
        return 2

    # Install the shard-default filter early so subsequent log records have
    # the `shard` attribute the formatter expects (including the error path
    # below).
    shard_label = f"{args.shard:02d}/{args.num_shards:02d}"
    log_extra = {"shard": shard_label}
    for h in logging.getLogger().handlers:
        h.addFilter(_ShardDefault(shard_label))

    # Validate every ratio up-front. Failing here means
    # 0 dialogs render, instead of 4,884 per-dialog tracebacks.
    if not args.ratios:
        log.error("--ratios must not be empty", extra=log_extra)
        return 2
    try:
        args.ratios = [parse_target_ratio(r) for r in args.ratios]
    except ValueError as e:
        log.error("invalid --ratios: %s", e, extra=log_extra)
        return 2
    log.info("ratios: %s", args.ratios, extra=log_extra)
    log.info("input root:  %s", args.input_root, extra=log_extra)
    log.info("output root: %s", args.output_root, extra=log_extra)

    n_rendered = 0
    n_skipped = 0
    n_errors = 0
    t0 = time.time()

    for i, (dialog_id, mfp, manifest) in enumerate(
        iter_manifests(args.shard, args.num_shards, args.input_root), start=1
    ):
        if args.limit is not None and i > args.limit:
            break
        for target in args.ratios:
            out_dir = set_b_dialog_dir(
                set_b_root=args.output_root,
                target_ratio=target,
                dialog_id=dialog_id,
            )
            if output_already_exists(out_dir):
                n_skipped += 1
                continue
            try:
                result = render_one_dialog(
                    manifest, target_ratio=target, repo_root=REPO
                )
                write_pipeline_outputs(result, out_dir=out_dir)
                n_rendered += 1
                log.info(
                    "%s @%.2f → actual=%.4f achievable=%.4f backoffs=%d",
                    dialog_id,
                    target,
                    result.schedule.actual_ratio,
                    result.schedule.achievable_ratio,
                    len(result.schedule.n_max_backoff_pairs),
                    extra=log_extra,
                )
            except Exception as e:
                n_errors += 1
                log.exception(
                    "dialog %s @%.2f failed: %s", dialog_id, target, e, extra=log_extra
                )

    elapsed = time.time() - t0
    log.info(
        "SHARD DONE in %.1fs: rendered=%d skipped=%d errors=%d",
        elapsed,
        n_rendered,
        n_skipped,
        n_errors,
        extra=log_extra,
    )
    return 0 if n_errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
