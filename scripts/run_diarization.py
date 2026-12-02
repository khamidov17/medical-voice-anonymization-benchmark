#!/usr/bin/env python
"""Phase 8 — hypothesis diarization with DiariZen (verbatim, the benchmark's diarizer).

Runs DiariZenPipeline (BUT-FIT/diarizen-wavlm-large-s80-md by default) on each target
dialog.wav and lets the pipeline write the RTTM (sess_name = the safe dialog id, so the
file-id matches the reference RTTM and dscore can pair them). We add NO diarization logic
of our own — only enumeration, sharding, and idempotent resume.

Targets: the original mixtures (baseline DER row) and/or every anonymized output.
Run on the GPU box (one process per GPU via run_diarization_parallel.sh).
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
import time
from pathlib import Path
from typing import Iterable

REPO = Path(__file__).resolve().parent.parent

log = logging.getLogger("run_diarization")
DEFAULT_MODEL = "BUT-FIT/diarizen-wavlm-large-s80-md"


def _md5_shard(s: str, num_shards: int) -> int:
    return int(hashlib.md5(s.encode()).hexdigest()[:16], 16) % num_shards


def iter_original_dialogs(processed_root: Path) -> Iterable[Path]:
    yield from sorted((processed_root / "set_a").glob("*/dialog.wav"))
    for src in ("set_b", "set_c"):
        yield from sorted((processed_root / src).glob("overlap_*/*/dialog.wav"))
    yield from sorted((processed_root / "set_d").glob("snr_*/overlap_*/*/dialog.wav"))


def iter_anon_dialogs(anon_root: Path) -> Iterable[Path]:
    # anon/<variant_enroll_engine>/<source_rel_dir>/<safe_id>/dialog.wav
    yield from sorted(anon_root.glob("*/**/dialog.wav"))


def _hyp_path(wav: Path, file_id: str) -> Path:
    return wav.parent / f"{file_id}.rttm"


def main() -> int:
    ap = argparse.ArgumentParser(description="DiariZen hypothesis RTTMs for DER (Phase 8).")
    ap.add_argument("--targets", choices=["originals", "anon", "all"], default="all")
    ap.add_argument("--processed-root", type=Path, default=REPO / "data" / "processed")
    ap.add_argument("--anon-root", type=Path, default=REPO / "data" / "processed" / "anon")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="DiariZen pretrained model id")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--batch-size", type=int, default=None,
                    help="override DiariZen inference batch_size (default: from model config, 32). "
                         "Reduce to 4-8 on 24 GiB GPUs.")
    args = ap.parse_args()

    if not (0 <= args.shard < args.num_shards):
        print(f"invalid shard config: {args.shard}/{args.num_shards}", file=sys.stderr)
        return 2

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

    targets: list[Path] = []
    if args.targets in ("originals", "all"):
        targets += list(iter_original_dialogs(args.processed_root))
    if args.targets in ("anon", "all"):
        targets += list(iter_anon_dialogs(args.anon_root))

    # Shard + resume filtering BEFORE loading the model (cheap, lets idle shards exit fast).
    todo: list[tuple[Path, str]] = []
    for wav in targets:
        file_id = wav.parent.name
        if _md5_shard(file_id, args.num_shards) != args.shard:
            continue
        if not args.force and _hyp_path(wav, file_id).is_file():
            continue
        todo.append((wav, file_id))
        if args.limit is not None and len(todo) >= args.limit:
            break

    log.info("shard %d/%d: %d dialogs to diarize", args.shard, args.num_shards, len(todo))
    if not todo:
        return 0

    # Import + load the pipeline ONCE (model load is the expensive part). DiariZen writes
    # <sess_name>.rttm into rttm_out_dir; we point that at a single staging dir and move
    # each result next to its wav. No diarization logic here — DiariZen owns it.
    import shutil
    import tempfile

    from diarizen.pipelines.inference import DiariZenPipeline

    t0 = time.time()
    n_ok = n_fail = 0
    failed: list[tuple[str, str]] = []   # (file_id, abs wav path) for the sidecar
    with tempfile.TemporaryDirectory(prefix="diarizen-") as staging:
        staging_dir = Path(staging)
        if args.batch_size:
            from huggingface_hub import hf_hub_download, snapshot_download
            import toml, torch
            _hub = snapshot_download(args.model, cache_dir=str(Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"),
                                     local_files_only=True)
            _emb = hf_hub_download("pyannote/wespeaker-voxceleb-resnet34-LM", filename="pytorch_model.bin",
                                   cache_dir=str(Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"),
                                   local_files_only=True)
            _cfg_raw = toml.load(str(Path(_hub) / "config.toml"))
            _cfg_raw["inference"]["args"]["batch_size"] = args.batch_size
            pipe = DiariZenPipeline(diarizen_hub=Path(_hub), embedding_model=_emb,
                                    config_parse=_cfg_raw, rttm_out_dir=str(staging_dir))
        else:
            pipe = DiariZenPipeline.from_pretrained(args.model, rttm_out_dir=str(staging_dir))
        for wav, file_id in todo:
            try:
                pipe(str(wav), sess_name=file_id)        # writes staging/<file_id>.rttm
                produced = staging_dir / f"{file_id}.rttm"
                if not produced.is_file():
                    raise RuntimeError("DiariZen did not write the expected RTTM")
                hyp = _hyp_path(wav, file_id)
                hyp.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(produced), str(hyp))     # place next to dialog.wav
                n_ok += 1
            except Exception as e:
                n_fail += 1
                failed.append((file_id, str(wav)))
                log.exception("diarization failed for %s: %s", file_id, e)
            if (n_ok + n_fail) % 50 == 0:
                log.info("progress %d/%d (ok=%d fail=%d)", n_ok + n_fail, len(todo), n_ok, n_fail)

    # Persist the failed file-ids so a permanently-failing dialog is auditable after logs
    # rotate (otherwise it only ever surfaces as a 'missing_hyp' count in score_der).
    if failed:
        sidecar = args.anon_root.parent / f"diarization_failed.shard{args.shard}of{args.num_shards}.tsv"
        try:
            sidecar.parent.mkdir(parents=True, exist_ok=True)
            sidecar.write_text("\n".join(f"{fid}\t{p}" for fid, p in failed) + "\n")
            log.warning("wrote %d failed file-ids to %s", len(failed), sidecar)
        except OSError as e:
            log.error("could not write failure sidecar %s: %s", sidecar, e)

    log.info("SHARD DONE in %.1fs: ok=%d fail=%d", time.time() - t0, n_ok, n_fail)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
