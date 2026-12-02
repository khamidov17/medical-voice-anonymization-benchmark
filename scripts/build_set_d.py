#!/usr/bin/env python
"""Phase 6 — Set D ambient-noise overlay build driver."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import soundfile as sf

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from medical_bench.noise.corpus import NoisePool  # noqa: E402
from medical_bench.noise.overlay import CODE_REVISION, SAMPLE_RATE, SNR_LEVELS_DB, snr_mix  # noqa: E402
from medical_bench.overlap.mixer import measure_integrated_lufs  # noqa: E402

log = logging.getLogger("build_set_d")
NOISE_POOL_VERSION = CODE_REVISION


class _ShardDefault(logging.Filter):
    def __init__(self, shard_label: str) -> None:
        super().__init__()
        self.shard_label = shard_label

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "shard"):
            record.shard = self.shard_label
        return True


def _md5_shard(s: str, num_shards: int) -> int:
    return int(hashlib.md5(s.encode()).hexdigest()[:16], 16) % num_shards


def _dialog_dir_name(dialog_id: str) -> str:
    return dialog_id.replace("::", "__")


def _parse_overlap(path: Path) -> str:
    name = path.name
    if not name.startswith("overlap_"):
        raise ValueError(f"unexpected overlap directory: {path}")
    return name.split("_", 1)[1]


def _read_wav(path: Path) -> tuple[Any, int]:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if sr != SAMPLE_RATE:
        raise ValueError(f"sample-rate mismatch at {path}: expected {SAMPLE_RATE}, got {sr}")
    if getattr(audio, "ndim", 1) == 2:
        if audio.shape[1] != 1:
            raise ValueError(f"multi-channel input not supported at {path}")
        audio = audio[:, 0]
    return audio, int(sr)


def _noise_wav_path(clip, manifest_path: Path) -> Path:
    p = Path(clip.wav_path)
    if p.is_absolute():
        return p
    repo_relative = (REPO / p).resolve()
    if repo_relative.is_file():
        return repo_relative
    return (manifest_path.parent / p).resolve()


def _atomic_write_wav(path: Path, audio, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.{uuid.uuid4().hex}.partial{path.suffix}")
    sf.write(str(tmp), audio, sample_rate, subtype="PCM_16")
    tmp.replace(path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.{uuid.uuid4().hex}.partial{path.suffix}")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False))
    tmp.replace(path)


def _existing_valid(out_dir: Path, *, snr_db: float, pool_version: str) -> bool:
    """Resume-on-failure validator.

    compare against the LOADED pool's `version`,
    not the hardcoded `NOISE_POOL_VERSION` constant. Re-curating the pool
    with a different clip set under the same const would otherwise let
    stale outputs slip through resume.
    """
    wav = out_dir / "dialog.wav"
    timing = out_dir / "timing.json"
    if not (wav.is_file() and timing.is_file()):
        return False
    try:
        payload = json.loads(timing.read_text())
    except (json.JSONDecodeError, OSError):
        return False
    # missing / non-numeric `noise_target_snr_db` must trigger
    # a re-render, not crash. Wrap the comparison in a defensive try.
    try:
        recorded_snr = float(payload.get("noise_target_snr_db"))
    except (TypeError, ValueError):
        return False
    return (
        payload.get("code_revision") == CODE_REVISION
        and payload.get("noise_pool_version") == pool_version
        and recorded_snr == float(snr_db)
    )


def iter_set_c_dialogs(set_c_root: Path, shard: int, num_shards: int):
    for overlap_dir in sorted(set_c_root.glob("overlap_*")):
        if not overlap_dir.is_dir():
            continue
        overlap_nn = _parse_overlap(overlap_dir)
        for timing_path in sorted(overlap_dir.glob("*/timing.json")):
            try:
                timing = json.loads(timing_path.read_text())
            except json.JSONDecodeError:
                log.error("invalid timing.json, skipping: %s", timing_path)
                continue
            dialog_id = str(timing.get("dialog_id") or timing_path.parent.name.replace("__", "::"))
            if _md5_shard(dialog_id, num_shards) != shard:
                continue
            yield dialog_id, overlap_nn, timing_path.parent, timing


def build_one(
    *,
    dialog_id: str,
    overlap_nn: str,
    set_c_dir: Path,
    set_c_timing: dict[str, Any],
    snr_db: float,
    pool: NoisePool,
    noise_pool_path: Path,
    output_root: Path,
) -> bool:
    out_dir = output_root / f"snr_{int(snr_db):02d}" / f"overlap_{overlap_nn}" / _dialog_dir_name(dialog_id)
    if _existing_valid(out_dir, snr_db=snr_db, pool_version=pool.version):
        return False

    seed = f"{dialog_id}::overlap_{overlap_nn}::snr_{int(snr_db)}::noise"
    offset_seed = f"{dialog_id}::overlap_{overlap_nn}::snr_{int(snr_db)}::offset"
    clip = pool.pick_for(seed)

    speech, sr = _read_wav(set_c_dir / "dialog.wav")
    speech_lufs = measure_integrated_lufs(speech, sr)
    if not math.isfinite(speech_lufs):
        log.warning("skipping silent dialog: %s overlap_%s snr_%s", dialog_id, overlap_nn, snr_db)
        return False

    noise_path = _noise_wav_path(clip, noise_pool_path)
    noise, noise_sr = _read_wav(noise_path)
    mix, meta = snr_mix(
        speech,
        noise,
        snr_db,
        sample_rate=sr,
        noise_offset_seed=offset_seed,
    )
    noise_source_lufs = measure_integrated_lufs(noise, noise_sr)
    payload = dict(set_c_timing)
    payload.update(meta)
    payload.update(
        {
            "noise_clip_id": clip.clip_id,
            "noise_source_lufs": float(noise_source_lufs) if math.isfinite(noise_source_lufs) else None,
            "noise_pool_version": pool.version,
            "code_revision": CODE_REVISION,
        }
    )

    _atomic_write_wav(out_dir / "dialog.wav", mix, sr)
    _atomic_write_json(out_dir / "timing.json", payload)
    return True


def _configure_logging(output_root: Path, shard_label: str, shard: int) -> None:
    log_dir = output_root / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] [shard %(shard)s] %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.INFO)
    filt = _ShardDefault(shard_label)
    for handler in (
        logging.StreamHandler(),
        logging.FileHandler(log_dir / f"build_shard_{shard:02d}.log"),
    ):
        handler.setFormatter(fmt)
        handler.addFilter(filt)
        root.addHandler(handler)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Phase 6 Set D noise overlays.")
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--set-c-root", type=Path, default=REPO / "data" / "processed" / "set_c")
    parser.add_argument("--noise-pool", type=Path, default=REPO / "data" / "noise_pool" / "manifest.json")
    parser.add_argument("--output-root", type=Path, default=REPO / "data" / "processed" / "set_d")
    parser.add_argument("--snrs", nargs="*", type=float, default=list(SNR_LEVELS_DB))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if args.num_shards < 1 or args.shard < 0 or args.shard >= args.num_shards:
        print(f"invalid shard config: shard={args.shard}, num_shards={args.num_shards}", file=sys.stderr)
        return 2
    if not args.set_c_root.is_dir():
        print(f"set-c-root does not exist: {args.set_c_root}", file=sys.stderr)
        return 2
    if not args.noise_pool.is_file():
        print(f"noise-pool manifest does not exist: {args.noise_pool}", file=sys.stderr)
        return 2

    args.output_root = args.output_root.resolve()
    shard_label = f"{args.shard:02d}/{args.num_shards:02d}"
    _configure_logging(args.output_root, shard_label, args.shard)
    extra = {"shard": shard_label}

    pool = NoisePool.load(args.noise_pool)
    if not pool.clips:
        log.error("noise pool is empty: %s", args.noise_pool, extra=extra)
        return 2

    n_rendered = n_skipped = n_errors = 0
    t0 = time.time()
    n_seen = 0
    for dialog_id, overlap_nn, set_c_dir, timing in iter_set_c_dialogs(
        args.set_c_root.resolve(), args.shard, args.num_shards
    ):
        n_seen += 1
        if args.limit is not None and n_seen > args.limit:
            break
        for snr in args.snrs:
            try:
                rendered = build_one(
                    dialog_id=dialog_id,
                    overlap_nn=overlap_nn,
                    set_c_dir=set_c_dir,
                    set_c_timing=timing,
                    snr_db=float(snr),
                    pool=pool,
                    noise_pool_path=args.noise_pool.resolve(),
                    output_root=args.output_root,
                )
                if rendered:
                    n_rendered += 1
                    log.info("%s overlap_%s snr_%02d rendered", dialog_id, overlap_nn, int(snr), extra=extra)
                else:
                    n_skipped += 1
            except Exception as e:
                n_errors += 1
                log.exception("%s overlap_%s snr_%s failed: %s", dialog_id, overlap_nn, snr, e, extra=extra)

    log.info(
        "SHARD DONE in %.1fs: rendered=%d skipped=%d errors=%d",
        time.time() - t0,
        n_rendered,
        n_skipped,
        n_errors,
        extra=extra,
    )
    return 0 if n_errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
