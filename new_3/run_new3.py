#!/usr/bin/env python
"""new_3 anonymization driver — McAdams / ASR-BN / Seed-VC.

Reuses the existing Phase-7 pipeline (diarize / TSE / mask / remix) verbatim and
only injects a different per-stream anonymizer via `New3Wrapper`. Nothing in
src/medical_bench is modified.

Outputs land under --output-root as {variant}[ _enroll]_{engine}/<rel>/<dialog>/
exactly like the existing engines, so the existing eval harnesses work unchanged:
    diar_mask_mcadams/  oracle_heldout_real_seedvc/  ...

Examples
--------
McAdams, oracle (held-out real enrollment), set_b/overlap_00 only:
    python run_new3.py --engine mcadams --variant oracle --enroll heldout_real \
        --include-prefix set_b/overlap_00

ASR-BN, diar_mask, sharded:
    python run_new3.py --engine asrbn --variant diar_mask \
        --asrbn-python /path/to/new_3/venvs/asrbn/bin/python \
        --shard 0 --num-shards 4
"""
from __future__ import annotations
import os

import argparse
import hashlib
import logging
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))            # for `engines`, `new3_wrapper`
sys.path.insert(0, str(REPO / "src"))    # for `medical_bench`

from medical_bench.anon.diarize import AntiDiarDiarizer, PyannoteDiarizer  # noqa: E402
from medical_bench.anon.pipeline import (  # noqa: E402
    AnonStatus, anon_output_dir, process_dialog,
)
from medical_bench.anon.tse import WeSepTSE  # noqa: E402

from new3_wrapper import New3Wrapper  # noqa: E402

# Reuse the existing runner's dialog iteration + voice-plan loading + sharding so
# coverage matches the other engines exactly.
sys.path.insert(0, str(REPO / "scripts"))
from run_anon import (  # noqa: E402
    _dialog_id_from_dir, _md5_shard, iter_source_dialogs, load_voice_plans,
)

log = logging.getLogger("run_new3")


def _configure_logging(output_root: Path, shard: int, num_shards: int) -> None:
    log_dir = output_root / "_logs_new3"
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.INFO)
    for h in (logging.StreamHandler(), logging.FileHandler(log_dir / f"new3_{shard:02d}.log")):
        h.setFormatter(fmt)
        root.addHandler(h)


def main() -> int:
    p = argparse.ArgumentParser(description="new_3 anonymization (mcadams/asrbn/seedvc).")
    p.add_argument("--engine", choices=["mcadams", "asrbn", "seedvc"], required=True)
    p.add_argument("--variant", choices=["diar_mask", "oracle"], required=True,
                   help="match the existing reported variants: diar_mask and oracle.")
    p.add_argument("--enroll", choices=["selfmatch", "heldout_real", "heldout_synth"],
                   default="heldout_real", help="oracle only.")
    p.add_argument("--diarizer", choices=["anti_diar", "pyannote"], default="anti_diar")
    p.add_argument("--anti-diar-root", type=Path, default=Path(os.environ.get("ANTI_DIAR_ROOT", "third_party/anti-diar")))
    p.add_argument("--processed-root", type=Path, default=REPO / "data" / "processed")
    p.add_argument("--output-root", type=Path, default=REPO / "data" / "processed" / "anon")
    p.add_argument("--voice-assignments", type=Path,
                   default=REPO / "data" / "processed" / "voice_assignments.jsonl")
    p.add_argument("--diar-cache-root", type=Path, default=None)
    p.add_argument("--temp-root", type=Path, default=Path("/tmp/new3_anon"))
    # engine wiring
    p.add_argument("--asrbn-python", type=Path, default=None)
    p.add_argument("--asrbn-anon-level", default="random_per_utt",
                   choices=["random_per_utt", "constant"])
    p.add_argument("--seedvc-python", type=Path, default=None)
    p.add_argument("--seedvc-repo", type=Path, default=None)
    # scope / sharding (mirrors run_anon.py)
    p.add_argument("--include-prefix", type=str, default=None,
                   help="comma-separated rel-dir scope, e.g. 'set_a,set_c/overlap_00'.")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--timeout-s", type=int, default=1800)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    if args.num_shards < 1 or not (0 <= args.shard < args.num_shards):
        print(f"invalid shard config: {args.shard}/{args.num_shards}", file=sys.stderr)
        return 2
    if args.variant == "oracle" and not args.voice_assignments.is_file():
        print(f"voice assignments missing: {args.voice_assignments}", file=sys.stderr)
        return 2

    _configure_logging(args.output_root, args.shard, args.num_shards)

    wrapper = New3Wrapper(
        asrbn_python=args.asrbn_python,
        asrbn_anon_level=args.asrbn_anon_level,
        seedvc_python=args.seedvc_python,
        seedvc_repo=args.seedvc_repo,
    )

    voice_plans = load_voice_plans(args.voice_assignments) if args.variant == "oracle" else {}
    if args.variant == "diar_mask":
        diarizer = (AntiDiarDiarizer(anti_diar_root=args.anti_diar_root)
                    if args.diarizer == "anti_diar" else PyannoteDiarizer())
        tse = None
    else:  # oracle
        diarizer = None
        tse = WeSepTSE()

    include = set(args.include_prefix.split(",")) if args.include_prefix else None
    enroll_mode = args.enroll if args.variant == "oracle" else "heldout_real"

    n_done = n_skip = n_err = n_seen = 0
    t0 = time.time()
    for source_set, rel_dir, wav in iter_source_dialogs(args.processed_root):
        if include is not None and str(rel_dir) not in include:
            continue
        dialog_id = _dialog_id_from_dir(wav.parent)
        if _md5_shard(dialog_id, args.num_shards) != args.shard:
            continue
        n_seen += 1
        if args.limit is not None and n_seen > args.limit:
            break
        try:
            out_dir = anon_output_dir(
                args.output_root, args.variant, rel_dir, dialog_id,
                engine=args.engine,
                enroll_mode=(args.enroll if args.variant == "oracle" else None),
            )
            diar_cache_dir = (args.diar_cache_root / rel_dir / wav.parent.name
                              if args.diar_cache_root else None)
            result = process_dialog(
                dialog_wav=wav,
                out_dir=out_dir,
                dialog_id=dialog_id,
                source_set=source_set,
                variant=args.variant,
                anon_engine=args.engine,
                cloned_anon_root=REPO,          # unused by New3Wrapper, must be a real dir
                voice_plan=voice_plans.get(dialog_id),
                diarizer=diarizer,
                tse=tse,
                wrapper=wrapper,                # <-- the only real difference vs run_anon.py
                timeout_s=args.timeout_s,
                temp_root=args.temp_root,
                diar_cache_dir=diar_cache_dir,
                enroll_mode=enroll_mode,
                force=args.force,
            )
            if result.status == AnonStatus.RENDERED:
                n_done += 1
                log.info("%s/%s %s rendered", args.variant, args.engine, dialog_id)
            elif result.status == AnonStatus.SKIPPED_RESUME:
                n_skip += 1
            else:
                n_err += 1
                log.error("%s/%s %s failed", args.variant, args.engine, dialog_id)
        except Exception as e:  # noqa: BLE001
            n_err += 1
            log.exception("%s/%s %s crashed: %s", args.variant, args.engine, dialog_id, e)

    log.info("DONE in %.1fs: rendered=%d skipped=%d errors=%d",
             time.time() - t0, n_done, n_skip, n_err)
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
