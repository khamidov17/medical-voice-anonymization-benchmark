"""Phase 5b — Set C emotional per-turn synthesis worker.

Neutral labelled turns are byte-copied from Set A. Non-neutral turns are
rendered with CosyVoice 3 instruct2 using the same reference voice plan as
Set A, with Set A as byte-identical fallback if the padding ladder exhausts
only the known short-token kernel failure.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parent.parent
COSY = REPO / "third_party" / "CosyVoice"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(COSY))
sys.path.insert(0, str(COSY / "third_party" / "Matcha-TTS"))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from medical_bench.emotion.instructions import (  # noqa: E402
    EMOTION_TO_INSTRUCTION,
    INSTRUCT_MAPPING_VERSION,
)
from medical_bench.emotion.labels import ALLOWED_LABELS  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [shard %(shard)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("synth_set_c")

MODEL_DIR = COSY / "pretrained_models" / "Fun-CosyVoice3-0.5B"
PROCESSED = REPO / "data" / "processed"
SET_A = PROCESSED / "set_a"
SET_C = PROCESSED / "set_c_perturn"
LABEL_DIR = PROCESSED / "emotion_labels"
ASSIGN_PATH = PROCESSED / "voice_assignments.jsonl"
MODEL_NAME = "Fun-CosyVoice3-0.5B-2512"
SAMPLE_RATE = 24000

MAX_CHARS_PER_CHUNK = 300
MIN_CHUNK_CHARS = 24
N_RETRIES_PER_LEVEL = 5
PADDING_LEVELS = [
    None,
    ". Right.",
    "Okay, {} Right, I see.",
    "Okay, alright. {} Right, I see. Yes.",
]
TRIM_DB_THRESHOLD = -40.0
TRIM_KEEP_TAIL_MS = 80
REQUIRED_TURN_FIELDS = [
    "index",
    "speaker_id",
    "voice_speaker_id",
    "text",
    "requested_emotion",
    "realized_emotion",
    "fallback",
    "source",
    "instruction",
    "duration_s",
    "synth_seconds",
    "rtf",
    "pad_used",
    "n_chunks",
    "wav_path",
]

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_SUB_SPLIT = re.compile(r"(?<=[,;:])\s+")


class _ShardDefault(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "shard"):
            record.shard = "--/--"
        return True


logging.getLogger().addFilter(_ShardDefault())
log.addFilter(_ShardDefault())


def _md5_seed(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest()[:16], 16)


def dialog_dir_name(dialog_id: str) -> str:
    return dialog_id.replace("::", "__")


def label_path_for_dialog(dialog_id: str) -> Path:
    return LABEL_DIR / f"{dialog_dir_name(dialog_id)}.json"


def _json_load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def upstream_paths(processed: Path = PROCESSED) -> list[Path]:
    return sorted(processed.glob("*_train.jsonl")) + sorted(processed.glob("*_validation.jsonl")) + sorted(processed.glob("*_test.jsonl"))


def load_all_upstream(processed: Path = PROCESSED) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for path in upstream_paths(processed):
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                out[row["dialog_id"]] = row
    return out


def _load_dialog(dialog_id: str, processed: Path = PROCESSED) -> dict[str, Any]:
    src, split, *_ = dialog_id.split("::")
    path = processed / f"{src}_{split}.jsonl"
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            if row["dialog_id"] == dialog_id:
                return row
    raise KeyError(f"dialog {dialog_id!r} not in {path}")


def load_voice_plans(assign_path: Path = ASSIGN_PATH) -> dict[str, dict[str, Any]]:
    plans: dict[str, dict[str, Any]] = {}
    with assign_path.open() as f:
        for line in f:
            plan = json.loads(line)
            plans[plan["dialog_id"]] = plan
    return plans


def _sub_split_overlong(sentence: str, max_chars: int) -> list[str]:
    parts = _SUB_SPLIT.split(sentence)
    out: list[str] = []
    current = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(current) + len(part) + 1 <= max_chars:
            current = (current + " " + part).strip()
        else:
            if current:
                out.append(current)
            current = part
    if current:
        out.append(current)
    return out


def _merge_short_chunks(chunks: list[str], min_chars: int) -> list[str]:
    if len(chunks) <= 1:
        return chunks
    result: list[str] = []
    for chunk in chunks:
        if result and len(chunk.strip()) < min_chars:
            result[-1] = (result[-1] + " " + chunk).strip()
        else:
            result.append(chunk.strip())
    while len(result) > 1 and len(result[0]) < min_chars:
        result[1] = (result[0] + " " + result[1]).strip()
        result = result[1:]
    return [chunk for chunk in result if chunk]


def chunk_text(text: str, max_chars: int = MAX_CHARS_PER_CHUNK) -> list[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text]
    sentences = _SENT_SPLIT.split(text)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    def flush() -> None:
        nonlocal current, current_len
        if current:
            chunks.append(" ".join(current).strip())
            current = []
            current_len = 0

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        added_len = current_len + (1 if current else 0) + len(sentence)
        if added_len <= max_chars:
            current.append(sentence)
            current_len = added_len
            continue
        flush()
        if len(sentence) <= max_chars:
            current.append(sentence)
            current_len = len(sentence)
            continue
        for sub in _sub_split_overlong(sentence, max_chars):
            if len(sub) <= max_chars:
                chunks.append(sub)
            else:
                for i in range(0, len(sub), max_chars):
                    chunks.append(sub[i : i + max_chars].strip())
    flush()
    return _merge_short_chunks([chunk for chunk in chunks if chunk], MIN_CHUNK_CHARS)


def apply_padding(text: str, level_template: str | None) -> str:
    if level_template is None:
        return text
    if "{}" in level_template:
        return level_template.format(text)
    return f"{text}{level_template}"


def _is_torch_tensor(wav: Any) -> bool:
    return wav.__class__.__module__.startswith("torch")


def trim_trailing_silence(
    wav: Any,
    sample_rate: int,
    db_threshold: float = TRIM_DB_THRESHOLD,
    keep_tail_ms: int = TRIM_KEEP_TAIL_MS,
) -> Any:
    if getattr(wav, "numel", None):
        if wav.numel() == 0:
            return wav
    elif np.asarray(wav).size == 0:
        return wav

    threshold = 10 ** (db_threshold / 20.0)
    if _is_torch_tensor(wav):
        mono = wav.abs().mean(dim=0)
        above = (mono > threshold).nonzero(as_tuple=False)
        if above.numel() == 0:
            return wav
        last_loud = int(above[-1].item())
        keep_tail_samples = int(keep_tail_ms / 1000.0 * sample_rate)
        end = min(last_loud + 1 + keep_tail_samples, wav.shape[-1])
        return wav[..., :end]

    arr = np.asarray(wav)
    mono = np.abs(arr).mean(axis=0) if arr.ndim == 2 else np.abs(arr)
    above = np.flatnonzero(mono > threshold)
    if above.size == 0:
        return wav
    end = min(int(above[-1]) + 1 + int(keep_tail_ms / 1000.0 * sample_rate), arr.shape[-1])
    return arr[..., :end]


def _concat_audio(pieces: list[Any]) -> Any:
    if not pieces:
        raise ValueError("no audio pieces to concatenate")
    if _is_torch_tensor(pieces[0]):
        import torch

        return torch.cat(pieces, dim=-1)
    return np.concatenate([np.asarray(p) for p in pieces], axis=-1)


def _audio_duration_s(wav: Any, sample_rate: int) -> float:
    return float(wav.shape[-1]) / float(sample_rate)


def _unique_partial_path(target: Path) -> Path:
    """PID+UUID-scoped partial path so two accidentally overlapping workers
    on the same output target can't race on the same temp file.
    """
    return target.with_name(
        f"{target.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.partial{target.suffix}"
    )


def _save_wav_atomic(path: Path, wav: Any, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_partial_path(path)
    if _is_torch_tensor(wav):
        try:
            import torchaudio

            torchaudio.save(str(tmp), wav, sample_rate)
        except ModuleNotFoundError:
            arr = wav.detach().cpu().numpy()
            sf.write(tmp, arr.T if arr.ndim == 2 else arr, sample_rate)
    else:
        arr = np.asarray(wav)
        sf.write(tmp, arr.T if arr.ndim == 2 else arr, sample_rate)
    tmp.replace(path)


def _copy_wav_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_partial_path(dst)
    shutil.copy(src, tmp)
    tmp.replace(dst)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(
        f"{path.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.json.partial"
    )
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)


def _model_revision() -> str:
    if not COSY.is_dir():
        return "unknown"
    try:
        return subprocess.check_output(
            ["git", "-C", str(COSY), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _turn_base(
    idx: int,
    upstream_turn: dict[str, Any],
    set_a_turn: dict[str, Any],
    label_turn: dict[str, Any],
    assign: dict[str, Any],
    wav_path: Path,
) -> dict[str, Any]:
    return {
        "index": idx,
        "speaker_id": upstream_turn["speaker_id"],
        "voice_speaker_id": assign["voice_speaker_id"],
        "text": label_turn["text"],
        "requested_emotion": label_turn["emotion"],
        "realized_emotion": None,
        "fallback": None,
        "source": None,
        "instruction": None,
        "duration_s": set_a_turn["duration_s"],
        "synth_seconds": None,
        "rtf": None,
        "pad_used": None,
        "n_chunks": None,
        "wav_path": str(wav_path.relative_to(REPO)) if wav_path.is_relative_to(REPO) else str(wav_path),
    }


def _validate_inputs(dialog_id: str, labels: dict[str, Any], set_a: dict[str, Any], upstream: dict[str, Any]) -> None:
    if not (len(labels["turns"]) == len(set_a["turns"]) == len(upstream["turns"])):
        raise ValueError(
            f"turn-count mismatch labels={len(labels['turns'])} "
            f"set_a={len(set_a['turns'])} upstream={len(upstream['turns'])}"
        )
    for i, (label_turn, set_a_turn, upstream_turn) in enumerate(zip(labels["turns"], set_a["turns"], upstream["turns"])):
        emotion = label_turn["emotion"]
        if emotion not in ALLOWED_LABELS:
            raise KeyError(emotion)
        if label_turn["text"] != upstream_turn["text"]:
            raise ValueError(f"turn {i}: label text != upstream text")
        if label_turn["index"] != upstream_turn["index"]:
            raise ValueError(f"turn {i}: label index != upstream index")
        # Set A index/speaker must agree with upstream
        # too — Set A ordering or speaker drift would otherwise pass silently
        # if text lengths happen to coincide.
        if set_a_turn["index"] != upstream_turn["index"]:
            raise ValueError(f"turn {i}: Set A index != upstream index")
        if set_a_turn["speaker_id"] != upstream_turn["speaker_id"]:
            raise ValueError(
                f"turn {i}: Set A speaker_id {set_a_turn['speaker_id']!r} != "
                f"upstream speaker_id {upstream_turn['speaker_id']!r}"
            )
        if len(label_turn["text"]) != set_a_turn["text_chars"]:
            raise ValueError(f"turn {i}: label text length != Set A text_chars")


def synth_instruct2_with_retries(
    cosyvoice: Any,
    text: str,
    instruction: str,
    ref_wav_path: str,
    sample_rate: int,
) -> tuple[Any, str | None, int] | None:
    pieces: list[Any] = []
    pad_used: str | None = None
    chunks = chunk_text(text, MAX_CHARS_PER_CHUNK)
    for chunk in chunks:
        chunk_out = None
        chunk_pad_used = None
        for level in PADDING_LEVELS:
            padded = apply_padding(chunk, level)
            for _attempt in range(N_RETRIES_PER_LEVEL):
                try:
                    out = None
                    for piece in cosyvoice.inference_instruct2(
                        padded,
                        instruction,
                        ref_wav_path,
                        zero_shot_spk_id="",
                        stream=False,
                        text_frontend=False,
                    ):
                        out = piece["tts_speech"]
                        break
                    if out is None:
                        raise RuntimeError("cosyvoice returned no audio")
                    chunk_out = trim_trailing_silence(out, sample_rate)
                    chunk_pad_used = None if level is None else padded
                    break
                except RuntimeError as exc:
                    if "Kernel size can't be greater" not in str(exc):
                        raise
                    gc.collect()
                    try:
                        import torch

                        torch.cuda.empty_cache()
                    except ModuleNotFoundError:
                        pass
                    continue
            if chunk_out is not None:
                break
        if chunk_out is None:
            return None
        if chunk_pad_used is not None and pad_used is None:
            pad_used = chunk_pad_used
        pieces.append(chunk_out)
    return _concat_audio(pieces), pad_used, len(chunks)


def is_dialog_complete(out_dir: Path) -> bool:
    return (out_dir / "manifest.json").is_file()


def synth_dialog(
    cosyvoice: Any,
    plan: dict[str, Any],
    log_extra: dict[str, str] | None = None,
    *,
    processed: Path = PROCESSED,
    set_a_root: Path = SET_A,
    set_c_root: Path = SET_C,
    label_dir: Path = LABEL_DIR,
) -> dict[str, Any] | None:
    log_extra = log_extra or {"shard": "--/--"}
    sr = int(getattr(cosyvoice, "sample_rate", SAMPLE_RATE))
    dialog_id = plan["dialog_id"]
    dialog_dir = dialog_dir_name(dialog_id)
    out_dir = set_c_root / dialog_dir
    manifest_path = out_dir / "manifest.json"
    if is_dialog_complete(out_dir):
        log.info("skip %s (already complete)", dialog_id, extra=log_extra)
        return None

    upstream = _load_dialog(dialog_id, processed)
    labels = _json_load(label_dir / f"{dialog_dir}.json")
    set_a = _json_load(set_a_root / dialog_dir / "manifest.json")
    try:
        _validate_inputs(dialog_id, labels, set_a, upstream)
    except KeyError:
        raise
    except Exception as exc:
        log.error("skip %s: %s", dialog_id, exc, extra=log_extra)
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    speaker_map = {a["speaker_id"]: a for a in plan["assignments"]}
    model_revision = _model_revision()
    turn_records: list[dict[str, Any]] = []
    n_resynth = 0
    n_fallback = 0

    for i, (label_turn, set_a_turn, upstream_turn) in enumerate(zip(labels["turns"], set_a["turns"], upstream["turns"])):
        emotion = label_turn["emotion"]
        assign = speaker_map[upstream_turn["speaker_id"]]
        set_a_wav = REPO / set_a_turn["wav_path"]
        set_c_wav = out_dir / f"turn_{i:04d}.wav"
        rec = _turn_base(i, upstream_turn, set_a_turn, label_turn, assign, set_c_wav)

        if emotion == "neutral":
            _copy_wav_atomic(set_a_wav, set_c_wav)
            rec.update(
                {
                    "realized_emotion": "neutral",
                    "fallback": False,
                    "source": "set_a_copy",
                }
            )
            turn_records.append(rec)
            continue

        instruction = EMOTION_TO_INSTRUCTION[emotion]
        t0 = time.time()
        result = synth_instruct2_with_retries(
            cosyvoice,
            label_turn["text"],
            instruction,
            assign["ref_wav_path"],
            sr,
        )
        if result is None:
            _copy_wav_atomic(set_a_wav, set_c_wav)
            n_fallback += 1
            rec.update(
                {
                    "realized_emotion": "neutral",
                    "fallback": True,
                    "source": "set_a_fallback",
                    "instruction": instruction,
                }
            )
            log.warning("re-synth failed for %s turn %d; using Set A fallback", dialog_id, i, extra=log_extra)
            turn_records.append(rec)
            continue

        wav, pad_used, n_chunks = result
        synth_s = time.time() - t0
        duration_s = _audio_duration_s(wav, sr)
        _save_wav_atomic(set_c_wav, wav, sr)
        n_resynth += 1
        rec.update(
            {
                "realized_emotion": emotion,
                "fallback": False,
                "source": "instruct2",
                "instruction": instruction,
                "duration_s": round(duration_s, 3),
                "synth_seconds": round(synth_s, 3),
                "rtf": round(synth_s / max(duration_s, 1e-9), 3),
                "pad_used": pad_used,
                "n_chunks": n_chunks,
            }
        )
        turn_records.append(rec)

    manifest = {
        "dialog_id": dialog_id,
        "sample_rate": sr,
        "n_turns": len(turn_records),
        "n_resynthesized": n_resynth,
        "n_fallback": n_fallback,
        "model": MODEL_NAME,
        "model_revision": model_revision,
        "instruct_mapping_version": INSTRUCT_MAPPING_VERSION,
        "voice_pool_hash": plan["voice_pool_hash"],
        "turns": turn_records,
    }
    _write_json_atomic(manifest_path, manifest)
    log.info(
        "done %s  %d turns  resynth=%d fallback=%d",
        dialog_id,
        len(turn_records),
        n_resynth,
        n_fallback,
        extra=log_extra,
    )
    return manifest


def load_shard(shard: int, num_shards: int, assign_path: Path = ASSIGN_PATH) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with assign_path.open() as f:
        for line in f:
            plan = json.loads(line)
            if _md5_seed(plan["dialog_id"]) % num_shards == shard:
                out.append(plan)
    return out


def _load_model() -> Any:
    from cosyvoice.cli.cosyvoice import AutoModel

    return AutoModel(model_dir=str(MODEL_DIR))


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 5b Set C synthesis worker.")
    parser.add_argument("--shard", type=int, default=None, help="This worker's shard index (0..K-1)")
    parser.add_argument("--num-shards", type=int, default=None, help="Total number of shards")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on dialogs (debug)")
    parser.add_argument(
        "--dialog-id",
        action="append",
        default=[],
        help=(
            "Render specific dialog_id(s) instead of MD5-sharded selection. "
            "Repeatable. When set, --shard / --num-shards are ignored."
        ),
    )
    args = parser.parse_args()

    if not args.dialog_id and (args.shard is None or args.num_shards is None):
        parser.error("either --dialog-id (repeatable) OR --shard + --num-shards are required")

    if args.dialog_id:
        shard_label = f"smoke({len(args.dialog_id)})"
    else:
        shard_label = f"{args.shard:02d}/{args.num_shards:02d}"
    log_extra = {"shard": shard_label}
    if not MODEL_DIR.is_dir():
        log.error("model not found: %s", MODEL_DIR, extra=log_extra)
        return 2

    if args.dialog_id:
        all_plans = {p["dialog_id"]: p for p in load_shard(0, 1)}  # load all
        missing = [d for d in args.dialog_id if d not in all_plans]
        if missing:
            log.error("dialog_id(s) not found in voice_assignments: %s", missing, extra=log_extra)
            return 2
        plans = [all_plans[d] for d in args.dialog_id]
    else:
        plans = load_shard(args.shard, args.num_shards)
    if args.limit:
        plans = plans[: args.limit]
    log.info("shard has %d plans to synthesize", len(plans), extra=log_extra)
    SET_C.mkdir(parents=True, exist_ok=True)

    log.info("loading Fun-CosyVoice 3 (one-time)...", extra=log_extra)
    t0 = time.time()
    cosyvoice = _load_model()
    log.info("model loaded in %.1fs", time.time() - t0, extra=log_extra)

    n_done = n_skipped = n_failed = 0
    t_shard0 = time.time()
    for i, plan in enumerate(plans, start=1):
        try:
            manifest = synth_dialog(cosyvoice, plan, log_extra)
            if manifest is None:
                n_skipped += 1
            else:
                n_done += 1
        except Exception as exc:
            n_failed += 1
            log.error("dialog %s FAILED: %s", plan["dialog_id"], exc, extra=log_extra)
            # Clean up CUDA state so a transient OOM doesn't cascade into
            # repeated failures on subsequent dialogs.
            gc.collect()
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:
                pass
            # If this looks like a CUDA OOM, exit immediately so the
            # caller knows to restart the worker rather than silently
            # logging error after error.
            if "CUDA out of memory" in str(exc) or "CUDA error" in str(exc):
                log.error(
                    "fatal CUDA error in shard, exiting non-zero so launcher "
                    "marks this worker failed",
                    extra=log_extra,
                )
                return 2
        if i % 20 == 0 or i == len(plans):
            elapsed = time.time() - t_shard0
            rate = i / elapsed if elapsed > 0 else 0
            eta = (len(plans) - i) / rate if rate > 0 else 0
            log.info(
                "progress %d/%d  (done=%d skipped=%d failed=%d)  elapsed %.1f min  ETA %.1f min",
                i,
                len(plans),
                n_done,
                n_skipped,
                n_failed,
                elapsed / 60,
                eta / 60,
                extra=log_extra,
            )
    elapsed = time.time() - t_shard0
    log.info("SHARD DONE  %d new + %d skipped + %d failed in %.1f min", n_done, n_skipped, n_failed, elapsed / 60, extra=log_extra)
    return 0 if n_failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
