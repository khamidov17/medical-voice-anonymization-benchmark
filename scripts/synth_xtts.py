"""XTTS v2 synthesis worker — primock57 / fareez2022.

Mirrors synth_set_a.py but uses Coqui XTTS v2 instead of CosyVoice 3.
One worker per GPU, sharded by MD5(dialog_id) % num_shards.

Key differences from synth_set_a.py:
  - Engine: TTS('tts_models/multilingual/multi-dataset/xtts_v2', gpu=True)
  - No ref_transcript needed — XTTS clones voice from speaker_wav only
  - MAX_CHARS_PER_CHUNK = 250 (XTTS context limit)
  - Output is numpy float32 at 24 kHz → converted to torch (1, samples)

Usage:
    CUDA_VISIBLE_DEVICES=2 python scripts/synth_xtts.py \
        --input data/processed/primock57_xtts_input.jsonl \
        --voice-assignments data/processed/voice_assignments_primock57_xtts.jsonl \
        --output-root outputs/primock57_xtts_synth \
        --shard-idx 0 --num-shards 4

Idempotent: dialogs with existing manifest.json + dialog.wav are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["COQUI_TOS_AGREED"] = "1"  # bypass interactive ToS prompt in non-TTY runs

import torch

# PyTorch ≥2.6 changed torch.load default to weights_only=True, which blocks TTS checkpoints.
_orig_torch_load = torch.load
def _patched_torch_load(*a, **kw):
    kw.setdefault("weights_only", False)
    return _orig_torch_load(*a, **kw)
torch.load = _patched_torch_load

import numpy as np
import torchaudio

from medical_bench.set_a_timing import gap_samples  # same deterministic gaps as set_a

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [shard %(shard)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("synth_xtts")

SR = 24000
MAX_CHARS_PER_CHUNK = 250
MIN_TURN_CHARS = 35
MIN_CHUNK_CHARS = 35
TRIM_DB_THRESHOLD = -50.0
TRIM_KEEP_TAIL_MS = 80

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_SUB_SPLIT = re.compile(r"(?<=[,;:])\s+")
_XTTS_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,!?])")
_LEADING_PUNCT = re.compile(r"^[.,;\-\s]+")
_TRAILING_FRAGMENT = re.compile(
    r"\s+(and|or|but|the|a|an|to|for|in|of|on|at|um|uh|with|by|from)\s*$", re.I
)

# Common single-word or very-short medical responses → natural expansions
_SHORT_EXPANSIONS = {
    "no": "No, I don't think so.",
    "yes": "Yes, that's right.",
    "okay": "Okay, I understand.",
    "ok": "Okay, I understand.",
    "yeah": "Yeah, that's right.",
    "yep": "Yes, that's right.",
    "nope": "No, I don't think so.",
    "good": "Good, I'm glad to hear that.",
    "fine": "I'm doing fine, thank you.",
    "alright": "Alright, I understand.",
    "sure": "Sure, that sounds good.",
    "right": "Right, I understand.",
    "hmm": "Hmm, let me think about that.",
    "mm-hmm": "Yes, I understand, please go on.",
    "uh-huh": "Yes, I'm following, please continue.",
}


def _md5_int(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest()[:16], 16)


def _clean_turn_text(text: str) -> str:
    """Fix common transcript artifacts before padding."""
    t = text.strip()
    t = _SPACE_BEFORE_PUNCT.sub(r"\1", t)   # "Yep ." → "Yep."
    t = _LEADING_PUNCT.sub("", t)            # ". Is it" → "Is it"
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _is_fragment(t: str) -> bool:
    """Detect clearly truncated / continuation turns."""
    if not t:
        return True
    if t[0].islower():                       # starts lowercase → mid-sentence
        return True
    if _TRAILING_FRAGMENT.search(t):         # ends in conjunction/preposition
        return True
    return False


def _merge_xtts_sentences(text: str, min_chars: int = 40) -> str:
    """Merge XTTS-internal sentence fragments shorter than min_chars.

    XTTS splits on .!? internally; fragments under ~40 chars cause word skipping.
    Merging ensures each XTTS-internal sentence is long enough for reliable synthesis.
    """
    sents = _XTTS_SENT_SPLIT.split(text)
    if len(sents) <= 1:
        return text
    merged: list[str] = []
    for s in sents:
        s = s.strip()
        if not s:
            continue
        if merged and len(s) < min_chars:
            merged[-1] = merged[-1].rstrip(".!?") + ", " + s[0].lower() + s[1:]
        else:
            merged.append(s)
    while len(merged) > 1 and len(merged[0]) < min_chars:
        merged[1] = merged[0].rstrip(".!?") + ", " + merged[1][0].lower() + merged[1][1:]
        merged = merged[1:]
    return " ".join(merged)


def pad_short_text(text: str, min_chars: int = MIN_TURN_CHARS) -> str:
    t = _clean_turn_text(text)

    if len(t) >= min_chars:
        return t

    # Exact-match expansion for common very-short responses
    key = t.rstrip(".!?,").lower().strip()
    if key in _SHORT_EXPANSIONS:
        expanded = _SHORT_EXPANSIONS[key]
        return expanded if len(expanded) >= min_chars else expanded + " I understand."

    # Flatten internal sentence breaks to commas so XTTS sees one long sentence
    t_flat = _XTTS_SENT_SPLIT.sub(", ", t).rstrip(".,!?").strip()

    for candidate in (
        f"I see, {t_flat}",
        f"I see, {t_flat}, alright",
        f"I see, {t_flat}, alright, I understand",
        f"I see, {t_flat}, alright, I understand, thank you",
    ):
        if len(candidate) >= min_chars:
            return candidate
    return f"I see, {t_flat}, alright, I understand, thank you for letting me know"


def _merge_short_chunks(chunks: list[str], min_chars: int) -> list[str]:
    if len(chunks) <= 1:
        return chunks
    result: list[str] = []
    for c in chunks:
        if result and len(c.strip()) < min_chars:
            result[-1] = (result[-1] + " " + c).strip()
        else:
            result.append(c.strip())
    while len(result) > 1 and len(result[0]) < min_chars:
        result[1] = (result[0] + " " + result[1]).strip()
        result = result[1:]
    return [c for c in result if c]


def _sub_split_overlong(sentence: str, max_chars: int) -> list[str]:
    parts = _SUB_SPLIT.split(sentence)
    out: list[str] = []
    current = ""
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if len(current) + len(p) + 1 <= max_chars:
            current = (current + " " + p).strip()
        else:
            if current:
                out.append(current)
            current = p
    if current:
        out.append(current)
    return out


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

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        added_len = current_len + (1 if current else 0) + len(sent)
        if added_len <= max_chars:
            current.append(sent)
            current_len = added_len
            continue
        flush()
        if len(sent) <= max_chars:
            current.append(sent)
            current_len = len(sent)
        else:
            for sub in _sub_split_overlong(sent, max_chars):
                if len(sub) <= max_chars:
                    chunks.append(sub)
                else:
                    for i in range(0, len(sub), max_chars):
                        chunks.append(sub[i: i + max_chars].strip())
    flush()
    return _merge_short_chunks([c for c in chunks if c], MIN_CHUNK_CHARS)


def trim_trailing_silence(
    wav: torch.Tensor,
    db_threshold: float = TRIM_DB_THRESHOLD,
    keep_tail_ms: int = TRIM_KEEP_TAIL_MS,
) -> torch.Tensor:
    if wav.numel() == 0:
        return wav
    mono = wav.abs().mean(dim=0)
    threshold = 10 ** (db_threshold / 20.0)
    above = (mono > threshold).nonzero(as_tuple=False)
    if above.numel() == 0:
        return wav
    last_loud = int(above[-1].item())
    keep_tail = int(keep_tail_ms / 1000.0 * SR)
    end = min(last_loud + 1 + keep_tail, wav.shape[-1])
    return wav[..., :end]


def synth_turn(tts, turn_text: str, ref_wav_path: str) -> tuple[torch.Tensor, list[str]]:
    padded = pad_short_text(turn_text)
    chunks = chunk_text(padded)

    pieces: list[torch.Tensor] = []
    for ch in chunks:
        ch_safe = _merge_xtts_sentences(ch)  # prevent XTTS from seeing tiny sentence fragments
        arr = tts.tts(text=ch_safe, speaker_wav=ref_wav_path, language="en")
        wav = torch.tensor(np.array(arr), dtype=torch.float32).unsqueeze(0)
        wav = trim_trailing_silence(wav)
        pieces.append(wav)

    if len(pieces) == 1:
        return pieces[0], chunks
    return torch.cat(pieces, dim=-1), chunks


def is_complete(out_dir: Path, dialog_id: str, expected_turns: int) -> bool:
    manifest = out_dir / "manifest.json"
    if not manifest.is_file():
        return False
    try:
        m = json.loads(manifest.read_text())
    except json.JSONDecodeError:
        return False
    return (
        m.get("dialog_id") == dialog_id
        and m.get("n_input_turns") == expected_turns  # total input turns, not synthesized
        and (out_dir / "dialog.wav").is_file()
    )


def synth_dialog(tts, dialog: dict, plan: dict, output_root: Path,
                 log_extra: dict) -> dict | None:
    dialog_id = dialog["dialog_id"]
    turns = dialog["turns"]
    speaker_map = {a["speaker_id"]: a for a in plan["assignments"]}

    safe_id = dialog_id.replace("::", "__")
    out_dir = output_root / safe_id
    out_dir.mkdir(parents=True, exist_ok=True)

    if is_complete(out_dir, dialog_id, len(turns)):
        log.info("skip %s (complete)", dialog_id, extra=log_extra)
        return None

    turn_records: list[dict] = []
    timeline: list[torch.Tensor] = []
    total_audio_s = 0.0
    total_synth_s = 0.0
    chunk_total = 0

    t_dialog0 = time.time()
    for turn in turns:
        cleaned = _clean_turn_text(turn["text"])
        if _is_fragment(cleaned):
            log.debug("skip fragment turn %d: %r", turn["index"], turn["text"][:60],
                      extra=log_extra)
            continue

        assign = speaker_map[turn["speaker_id"]]
        t0 = time.time()
        try:
            wav, chunks_used = synth_turn(tts, turn["text"], assign["ref_wav_path"])
        except Exception as e:
            log.error("turn %d of %s failed: %s", turn["index"], dialog_id, e,
                      extra=log_extra)
            raise
        synth_s = time.time() - t0

        turn_path = out_dir / f"turn_{turn['index']:04d}.wav"
        torchaudio.save(str(turn_path), wav, SR)

        duration_s = wav.shape[-1] / SR
        total_audio_s += duration_s
        total_synth_s += synth_s
        chunk_total += len(chunks_used)

        if timeline:
            gap_n = gap_samples(dialog_id, turn["index"], SR)
            silence = torch.zeros((1, gap_n), dtype=wav.dtype)
            timeline.append(silence)
        timeline.append(wav)

        turn_records.append({
            "index": turn["index"],
            "speaker_id": turn["speaker_id"],
            "speaker_role": turn["speaker_role"],
            "voice_speaker_id": assign["voice_speaker_id"],
            "voice_gender": assign["voice_gender"],
            "text_chars": len(turn["text"]),
            "n_chunks": len(chunks_used),
            "duration_s": round(duration_s, 3),
            "synth_seconds": round(synth_s, 3),
            "rtf": round(synth_s / max(duration_s, 1e-9), 3),
            "wav_path": str(turn_path),
        })

    dialog_wav = torch.cat(timeline, dim=-1)
    dialog_duration_s = dialog_wav.shape[-1] / SR
    dialog_path = out_dir / "dialog.wav"
    dialog_tmp = out_dir / "dialog.partial.wav"
    torchaudio.save(str(dialog_tmp), dialog_wav, SR)
    dialog_tmp.replace(dialog_path)

    wall_s = time.time() - t_dialog0

    manifest = {
        "dialog_id": dialog_id,
        "source": dialog["source"],
        "n_input_turns": len(turns),
        "n_turns": len(turn_records),
        "n_distinct_voices": len({t["voice_speaker_id"] for t in turn_records}),
        "n_chunks_total": chunk_total,
        "sample_rate": SR,
        "model": "xtts_v2",
        "voice_pool_hash": plan["voice_pool_hash"],
        "total_turn_audio_s": round(total_audio_s, 3),
        "total_synth_seconds": round(total_synth_s, 3),
        "dialog_total_duration_s": round(dialog_duration_s, 3),
        "dialog_wall_seconds": round(wall_s, 3),
        "mean_turn_rtf": round(total_synth_s / max(total_audio_s, 1e-9), 3),
        "turns": turn_records,
        "dialog_wav": str(dialog_path),
    }
    mfp_tmp = out_dir / "manifest.json.tmp"
    mfp_tmp.write_text(json.dumps(manifest, indent=2))
    mfp_tmp.replace(out_dir / "manifest.json")

    log.info(
        "done %s  %d turns  %.1fs audio  %.1fs synth  RTF %.2f  wall %.1fs",
        dialog_id, len(turn_records), total_audio_s, total_synth_s,
        manifest["mean_turn_rtf"], wall_s,
        extra=log_extra,
    )
    return manifest


def load_shard(input_path: Path, assign_path: Path,
               shard: int, num_shards: int) -> list[tuple[dict, dict]]:
    dialogs: dict[str, dict] = {}
    with input_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if _md5_int(d["dialog_id"]) % num_shards == shard:
                dialogs[d["dialog_id"]] = d

    plans: dict[str, dict] = {}
    with assign_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            p = json.loads(line)
            if p["dialog_id"] in dialogs:
                plans[p["dialog_id"]] = p

    pairs = []
    for did, dialog in dialogs.items():
        if did not in plans:
            log.warning("no voice plan for %s — skipping", did)
            continue
        pairs.append((dialog, plans[did]))
    return pairs


def main() -> int:
    parser = argparse.ArgumentParser(description="XTTS v2 synthesis worker.")
    parser.add_argument("--input", type=Path, required=True,
                        help="Path to {source}_xtts_input.jsonl")
    parser.add_argument("--voice-assignments", type=Path, required=True,
                        help="Path to voice_assignments_{source}_xtts.jsonl")
    parser.add_argument("--output-root", type=Path, required=True,
                        help="Root directory for synthesized dialogs")
    parser.add_argument("--shard-idx", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--limit", type=int, default=None,
                        help="Cap on dialogs (debug)")
    args = parser.parse_args()

    log_extra = {"shard": f"{args.shard_idx:02d}/{args.num_shards:02d}"}

    pairs = load_shard(args.input, args.voice_assignments,
                       args.shard_idx, args.num_shards)
    if args.limit:
        pairs = pairs[:args.limit]
    log.info("shard has %d dialogs", len(pairs), extra=log_extra)

    args.output_root.mkdir(parents=True, exist_ok=True)

    from TTS.api import TTS

    def _load_tts():
        log.info("loading XTTS v2 model...", extra=log_extra)
        t0 = time.time()
        m = TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=True)
        log.info("model loaded in %.1fs", time.time() - t0, extra=log_extra)
        return m

    tts = _load_tts()

    n_done = n_skipped = n_failed = 0
    cuda_fails = 0
    t_shard0 = time.time()
    for i, (dialog, plan) in enumerate(pairs, start=1):
        if cuda_fails >= 3:
            log.warning("reinitialising TTS model after %d CUDA errors", cuda_fails,
                        extra=log_extra)
            del tts
            torch.cuda.empty_cache()
            time.sleep(3)
            tts = _load_tts()
            cuda_fails = 0
        try:
            result = synth_dialog(tts, dialog, plan, args.output_root, log_extra)
            torch.cuda.empty_cache()
            cuda_fails = 0
            if result is None:
                n_skipped += 1
            else:
                n_done += 1
        except Exception as e:
            n_failed += 1
            if "cuda" in str(e).lower() or "CUDA" in str(e):
                cuda_fails += 1
            log.error("dialog %s FAILED: %s", dialog["dialog_id"], e, extra=log_extra)
        if i % 10 == 0 or i == len(pairs):
            elapsed = time.time() - t_shard0
            rate = i / elapsed if elapsed > 0 else 0
            eta = (len(pairs) - i) / rate if rate > 0 else 0
            log.info(
                "progress %d/%d  done=%d skipped=%d failed=%d  "
                "elapsed %.1fmin  ETA %.1fmin",
                i, len(pairs), n_done, n_skipped, n_failed,
                elapsed / 60, eta / 60,
                extra=log_extra,
            )

    log.info(
        "SHARD DONE  %d new + %d skipped + %d failed in %.1fmin",
        n_done, n_skipped, n_failed,
        (time.time() - t_shard0) / 60,
        extra=log_extra,
    )
    return 0 if n_failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
