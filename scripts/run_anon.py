#!/usr/bin/env python
"""Phase 7 anonymization CLI driver."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterable

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from medical_bench.anon.diarize import AntiDiarDiarizer, PyannoteDiarizer  # noqa: E402
from medical_bench.anon.pipeline import (  # noqa: E402
    ENROLL_MODES,
    AnonStatus,
    anon_output_dir,
    process_dialog,
)
from medical_bench.anon.tse import WeSepTSE  # noqa: E402

log = logging.getLogger("run_anon")


def _md5_shard(s: str, num_shards: int) -> int:
    return int(hashlib.md5(s.encode()).hexdigest()[:16], 16) % num_shards


def _dialog_id_from_dir(path: Path) -> str:
    return path.name.replace("__", "::")


def load_voice_plans(path: Path) -> dict[str, dict[str, Any]]:
    plans: dict[str, dict[str, Any]] = {}
    with path.open() as f:
        for line in f:
            if line.strip():
                payload = json.loads(line)
                plans[str(payload["dialog_id"])] = payload
    return plans


def iter_source_dialogs(processed_root: Path) -> Iterable[tuple[str, Path, Path]]:
    """Yield `(source_set, rel_dir, dialog_wav)` for Set A/B/C/D inputs."""
    for wav in sorted((processed_root / "set_a").glob("*/dialog.wav")):
        yield "set_a", Path("set_a"), wav
    for source in ("set_b", "set_c"):
        for wav in sorted((processed_root / source).glob("overlap_*/*/dialog.wav")):
            yield source, Path(source) / wav.parents[1].name, wav
    for wav in sorted((processed_root / "set_d").glob("snr_*/overlap_*/*/dialog.wav")):
        yield "set_d", Path("set_d") / wav.parents[2].name / wav.parents[1].name, wav


def _configure_logging(output_root: Path, shard: int, num_shards: int) -> None:
    log_dir = output_root / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] [shard %(shard)s] %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.INFO)
    for handler in (logging.StreamHandler(), logging.FileHandler(log_dir / f"anon_{shard:02d}.log")):
        handler.setFormatter(fmt)
        root.addHandler(handler)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 7 anonymization locally.")
    parser.add_argument("--variant", choices=["diar_mask", "predicted", "oracle", "target"], required=True)
    parser.add_argument("--anon-engine", choices=["selection", "ohnn"], default="selection",
                        help="anonymization engine (default: selection). Outputs go to {variant}_{engine}/.")
    parser.add_argument("--enroll", choices=list(ENROLL_MODES), default="heldout_real",
                        help="oracle-only: TSE enrollment flavor. heldout_real (default, option 1), "
                             "heldout_synth , or selfmatch (ceiling). Outputs go to "
                             "oracle_{enroll}_{engine}/.")
    parser.add_argument("--diar-cache-root", type=Path, default=None,
                        help="shared diarization cache root; segments computed once per dialog and reused "
                             "across variants/engines. Omit to disable caching.")
    parser.add_argument("--diarizer", choices=["anti_diar", "pyannote"], default="anti_diar",
                        help="diarization backend (default: anti_diar)")
    parser.add_argument("--anti-diar-root", type=Path, default=Path(os.environ.get("ANTI_DIAR_ROOT", "third_party/anti-diar")),
                        help="path to anti-diar repo root (for anti_diar backend)")
    parser.add_argument("--processed-root", type=Path, default=REPO / "data" / "processed")
    parser.add_argument("--output-root", type=Path, default=REPO / "data" / "processed" / "anon")
    parser.add_argument("--voice-assignments", type=Path, default=REPO / "data" / "processed" / "voice_assignments.jsonl")
    parser.add_argument("--cloned-anon-root", type=Path, required=True)
    parser.add_argument("--temp-root", type=Path, default=Path("/private/tmp/phase7_anon"))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--subshard", type=int, default=0)
    parser.add_argument("--num-subshards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--include-prefix", type=str, default=None,
                        help="comma-separated rel-dir scope, e.g. 'set_a,set_c/overlap_00'. "
                             "Only dialogs whose rel-dir exactly matches one prefix are processed.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.num_shards < 1 or args.shard < 0 or args.shard >= args.num_shards:
        print(f"invalid shard config: shard={args.shard}, num_shards={args.num_shards}", file=sys.stderr)
        return 2
    if not args.cloned_anon_root.is_dir():
        print(f"cloned-anon root does not exist: {args.cloned_anon_root}", file=sys.stderr)
        return 2
    if args.variant == "oracle" and not args.voice_assignments.is_file():
        print(f"voice assignments missing: {args.voice_assignments}", file=sys.stderr)
        return 2

    _configure_logging(args.output_root, args.shard, args.num_shards)
    extra = {"shard": f"{args.shard:02d}/{args.num_shards:02d}"}

    voice_plans = load_voice_plans(args.voice_assignments) if args.variant == "oracle" else {}
    if args.variant in ("predicted", "diar_mask", "target"):
        if args.diarizer == "anti_diar":
            diarizer = AntiDiarDiarizer(anti_diar_root=args.anti_diar_root)
        else:
            diarizer = PyannoteDiarizer()
    else:
        diarizer = None
    tse = WeSepTSE() if args.variant in ("predicted", "oracle") else None

    include_prefixes = set(args.include_prefix.split(",")) if args.include_prefix else None

    n_done = n_skip = n_error = n_seen = 0
    t0 = time.time()
    for source_set, rel_dir, wav in iter_source_dialogs(args.processed_root):
        if include_prefixes is not None and str(rel_dir) not in include_prefixes:
            continue
        dialog_id = _dialog_id_from_dir(wav.parent)
        if _md5_shard(dialog_id, args.num_shards) != args.shard:
            continue
        if args.num_subshards > 1 and _md5_shard(dialog_id + ":ss", args.num_subshards) != args.subshard:
            continue
        n_seen += 1
        if args.limit is not None and n_seen > args.limit:
            break
        try:
            enroll_mode = args.enroll if args.variant == "oracle" else "heldout_real"
            out_dir = anon_output_dir(
                args.output_root, args.variant, rel_dir, dialog_id,
                engine=args.anon_engine,
                enroll_mode=(args.enroll if args.variant == "oracle" else None),
            )
            diar_cache_dir = (args.diar_cache_root / rel_dir / wav.parent.name) if args.diar_cache_root else None
            result = process_dialog(
                dialog_wav=wav,
                out_dir=out_dir,
                dialog_id=dialog_id,
                source_set=source_set,
                variant=args.variant,
                anon_engine=args.anon_engine,
                cloned_anon_root=args.cloned_anon_root,
                voice_plan=voice_plans.get(dialog_id),
                diarizer=diarizer,
                tse=tse,
                temp_root=args.temp_root,
                diar_cache_dir=diar_cache_dir,
                enroll_mode=enroll_mode,
                force=args.force,
            )
            # distinguish skip vs failure.
            if result.status == AnonStatus.RENDERED:
                n_done += 1
                log.info("%s %s rendered", args.variant, dialog_id, extra=extra)
            elif result.status == AnonStatus.SKIPPED_RESUME:
                n_skip += 1
            elif result.status == AnonStatus.FAILED:
                n_error += 1
                log.error("%s %s failed (.failed.json sentinel written)",
                          args.variant, dialog_id, extra=extra)
            else:
                n_error += 1
                log.error("%s %s unknown status: %s",
                          args.variant, dialog_id, result.status, extra=extra)
        except Exception as e:
            n_error += 1
            log.exception("%s %s crashed (unhandled exception): %s",
                          args.variant, dialog_id, e, extra=extra)

    log.info(
        "SHARD DONE in %.1fs: rendered=%d skipped=%d errors=%d",
        time.time() - t0,
        n_done,
        n_skip,
        n_error,
        extra=extra,
    )
    return 0 if n_error == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
