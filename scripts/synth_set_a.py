"""Phase 3 — Set A synthesis worker (single GPU).

Synthesizes per-turn WAVs for every dialog in this shard, concatenates them
into one dialog.wav per dialog with deterministic 300-800 ms silence gaps,
and writes a per-dialog manifest.

Designed to be launched once per GPU via scripts/run_set_a_parallel.sh,
which sets CUDA_VISIBLE_DEVICES=N and --shard N --num-shards K so each
worker handles a disjoint subset of the 1628 dialogs.

Idempotent: a dialog with a complete `manifest.json` is skipped on rerun.

Chunking strategy:
  - 1 TTS call per turn (the natural per-speaker boundary).
  - For turns > MAX_CHARS_PER_CHUNK (default 300), split at sentence
    boundaries (.!?) and synthesize each chunk separately, concatenate
    with ZERO silence within the turn (same speaker continuing).
  - Between turns: deterministic silence sampled from [300, 800] ms.

CUDA quirk on this host:
  Driver is CUDA 12.8 but torch is built for 12.1. With 8 GPUs visible,
  multi-device enumeration fails at import time. Workaround: set
  CUDA_VISIBLE_DEVICES=0 (or whichever single GPU you want) BEFORE
  invoking python. The launcher script does this automatically.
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

# CosyVoice and Matcha-TTS are vendored under third_party.
REPO = Path(__file__).resolve().parent.parent
COSY = REPO / "third_party" / "CosyVoice"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(COSY))
sys.path.insert(0, str(COSY / "third_party" / "Matcha-TTS"))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torchaudio

from cosyvoice.cli.cosyvoice import AutoModel  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [shard %(shard)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("synth_set_a")

MODEL_DIR = COSY / "pretrained_models" / "Fun-CosyVoice3-0.5B"
PROCESSED = REPO / "data" / "processed"
SET_A = PROCESSED / "set_a"

# Synthesis params.
MAX_CHARS_PER_CHUNK = 300         # CosyVoice 3 quality plateau; conservative
MIN_TURN_CHARS = 24               # see pad_short_text() — guards CosyVoice's conv-kernel size 4
MIN_CHUNK_CHARS = 24              # see _merge_short_chunks() — no chunk smaller than this
# Inter-turn gap lives in the shared module so reference_rttm / compute_tcpwer can't drift.
from medical_bench.set_a_timing import GAP_MIN_MS, GAP_MAX_MS, gap_samples  # noqa: E402,F401
SYSTEM_PROMPT = "You are a helpful assistant."  # canonical CosyVoice 3 instruction prefix
SHORT_TURN_PAD = " Right, I see."  # appended to ultra-short turns; minimal prosodic impact

# Trailing-silence trim params.
TRIM_DB_THRESHOLD = -40.0         # what counts as "silence"
TRIM_KEEP_TAIL_MS = 80            # natural decay margin


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_SUB_SPLIT = re.compile(r"(?<=[,;:])\s+")


def _md5_seed(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest()[:16], 16)


def pad_short_text(text: str, min_chars: int = MIN_TURN_CHARS) -> str:
    """Pad ultra-short turn text so CosyVoice's internal conv kernel (size 4)
    never sees a tensor smaller than itself.

    Symptom this guards against:
      "Calculated padded input size per channel: (3). Kernel size: (4).
       Kernel size can't be greater than actual input size"

    Some short backchannel tokens like 'mm-hmm' tokenize to 1-2 tokens
    regardless of surrounding suffix-only padding. This version applies
    BOTH prefix and suffix padding, which pushes the problematic short
    token deeper into the input sequence so downstream conv layers see
    enough preceding context.

    The original text remains in the middle, surrounded by benign
    medical-conversation fillers. Final audio still says the original
    word with a brief lead-in/lead-out we accept as audio "padding".

    Idempotent: if the text is already >= min_chars, returned unchanged.
    """
    t = text.strip()
    if len(t) >= min_chars:
        return text

    # Add prefix + suffix. Prefix pushes the short token off position 0,
    # which is the position most sensitive to conv-kernel underflow.
    prefix = "Okay, "
    suffix_endings = " Right, I see."
    suffix_default = ". Right, I see."

    # Determine suffix based on whether `t` already ends with punctuation.
    suffix = suffix_endings if t.endswith((".", "!", "?")) else suffix_default
    out = f"{prefix}{t}{suffix}"

    # Loop with additional suffix rounds until comfortably above min_chars.
    safety = 0
    while len(out) < min_chars and safety < 4:
        out = f"{out}{suffix_endings}"
        safety += 1
    return out


def chunk_text(text: str, max_chars: int = MAX_CHARS_PER_CHUNK) -> list[str]:
    """Split overlong turn text into chunks <= max_chars at sentence boundaries.

    Algorithm:
      1. If text already fits, return [text].
      2. Split at .!? sentence boundaries; greedy-pack into chunks.
      3. If a single sentence still exceeds max_chars, sub-split at ,;:.
      4. If a comma-clause still exceeds, hard-split at character boundary.
    """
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
        # Will sent fit in the current chunk?
        added_len = current_len + (1 if current else 0) + len(sent)
        if added_len <= max_chars:
            current.append(sent)
            current_len = added_len
            continue
        # Otherwise: flush, then handle sent alone.
        flush()
        if len(sent) <= max_chars:
            current.append(sent)
            current_len = len(sent)
        else:
            # Single sentence too long: sub-split on ,;:
            for sub in _sub_split_overlong(sent, max_chars):
                if len(sub) <= max_chars:
                    chunks.append(sub)
                else:
                    # Hard-split at char boundary as a last resort.
                    for i in range(0, len(sub), max_chars):
                        chunks.append(sub[i : i + max_chars].strip())
    flush()
    return _merge_short_chunks([c for c in chunks if c], MIN_CHUNK_CHARS)


def _merge_short_chunks(chunks: list[str], min_chars: int) -> list[str]:
    """Merge any chunk shorter than min_chars into its neighbor.

    Handles the D2N047 edge case: a 303-char unpunctuated turn hard-splits
    into [300_chars, 3_chars], and the 3-char chunk crashes the model. We
    merge it back into the previous chunk (slightly exceeding max_chars
    is a far better outcome than a kernel error).
    """
    if len(chunks) <= 1:
        return chunks
    result: list[str] = []
    for c in chunks:
        if result and len(c.strip()) < min_chars:
            result[-1] = (result[-1] + " " + c).strip()
        else:
            result.append(c.strip())
    # If the FIRST chunk is too short, merge forward.
    while len(result) > 1 and len(result[0]) < min_chars:
        result[1] = (result[0] + " " + result[1]).strip()
        result = result[1:]
    return [c for c in result if c]


def _sub_split_overlong(sentence: str, max_chars: int) -> list[str]:
    """Sub-split a single overlong sentence on commas / semicolons / colons."""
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


def trim_trailing_silence(
    wav: torch.Tensor, sample_rate: int,
    db_threshold: float = TRIM_DB_THRESHOLD,
    keep_tail_ms: int = TRIM_KEEP_TAIL_MS,
) -> torch.Tensor:
    """Trim near-silent tail samples that CosyVoice adds (200-500ms typical).

    Scans backward for first sample above -40 dBFS, keeps `keep_tail_ms`
    natural decay beyond that. Returns the trimmed tensor.
    """
    if wav.numel() == 0:
        return wav
    # wav shape: (channels, samples). Use channel mean for detection.
    mono = wav.abs().mean(dim=0)
    threshold = 10 ** (db_threshold / 20.0)
    # Find last sample above threshold.
    above = (mono > threshold).nonzero(as_tuple=False)
    if above.numel() == 0:
        # Pathologically silent — return original to avoid empty output.
        return wav
    last_loud = int(above[-1].item())
    keep_tail_samples = int(keep_tail_ms / 1000.0 * sample_rate)
    end = min(last_loud + 1 + keep_tail_samples, wav.shape[-1])
    return wav[..., :end]


def synth_one_chunk(
    cosyvoice: AutoModel, chunk_text: str, prompt_text: str, ref_wav_path: str
) -> torch.Tensor:
    """One non-streaming TTS call. Returns shape (channels, samples).

    `text_frontend=False` bypasses CosyVoice's wetext text-normalization step.
    On this L20 host the network to ModelScope's wetext mirror is unreliable,
    and bypassing the frontend makes synthesis fully offline and deterministic.
    Trade-off: raw text goes to TTS as-is; we accept that some numeric strings
    may pronounce digit-by-digit unless we pre-normalize ourselves.
    """
    out: torch.Tensor | None = None
    for piece in cosyvoice.inference_zero_shot(
        chunk_text, prompt_text, ref_wav_path,
        stream=False, text_frontend=False,
    ):
        out = piece["tts_speech"]
        break
    if out is None:
        raise RuntimeError(f"cosyvoice returned no audio for chunk: {chunk_text[:50]!r}")
    return out


def synth_turn(
    cosyvoice: AutoModel, turn_text: str, ref_transcript: str, ref_wav_path: str
) -> tuple[torch.Tensor, list[str]]:
    """Synthesize one turn. Handles within-turn chunking for long text.

    Returns (turn_audio, chunks_used) where chunks_used is the list of
    chunk strings sent to TTS (useful for debugging / manifest).
    """
    prompt = f"{SYSTEM_PROMPT}<|endofprompt|>{ref_transcript}"
    # Pad ultra-short turns BEFORE chunking so the model never sees
    # an input smaller than its convolution-kernel minimum.
    padded = pad_short_text(turn_text)
    chunks = chunk_text(padded)

    if len(chunks) == 1:
        wav = synth_one_chunk(cosyvoice, chunks[0], prompt, ref_wav_path)
        return trim_trailing_silence(wav, cosyvoice.sample_rate), chunks

    # Multi-chunk turn: synthesize each, trim within-chunk tail, concat.
    pieces: list[torch.Tensor] = []
    for ch in chunks:
        w = synth_one_chunk(cosyvoice, ch, prompt, ref_wav_path)
        # Trim trailing silence of each chunk so we don't accumulate gaps
        # across the within-turn chunk boundaries.
        w = trim_trailing_silence(w, cosyvoice.sample_rate)
        pieces.append(w)
    wav = torch.cat(pieces, dim=-1)
    return wav, chunks


def _load_dialog(dialog_id: str) -> dict:
    """Look up a dialog by id across all processed JSONL files."""
    src = dialog_id.split("::")[0]
    split = dialog_id.split("::")[1]
    path = PROCESSED / f"{src}_{split}.jsonl"
    with path.open() as f:
        for line in f:
            d = json.loads(line)
            if d["dialog_id"] == dialog_id:
                return d
    raise KeyError(f"dialog {dialog_id!r} not in {path}")


def is_dialog_complete(out_dir: Path, dialog_id: str, expected_turns: int) -> bool:
    """Check whether a previous run already finished this dialog."""
    manifest = out_dir / "manifest.json"
    if not manifest.is_file():
        return False
    try:
        m = json.loads(manifest.read_text())
    except json.JSONDecodeError:
        return False
    if m.get("dialog_id") != dialog_id:
        return False
    if m.get("n_turns") != expected_turns:
        return False
    if not (out_dir / "dialog.wav").is_file():
        return False
    return True


def synth_dialog(
    cosyvoice: AutoModel, plan: dict, log_extra: dict
) -> dict | None:
    sr = cosyvoice.sample_rate
    dialog_id = plan["dialog_id"]
    dialog = _load_dialog(dialog_id)

    out_dir = SET_A / dialog_id.replace("::", "__")
    out_dir.mkdir(parents=True, exist_ok=True)

    expected_turns = len(dialog["turns"])
    if is_dialog_complete(out_dir, dialog_id, expected_turns):
        log.info("skip %s (already complete)", dialog_id, extra=log_extra)
        return None

    speaker_map = {a["speaker_id"]: a for a in plan["assignments"]}

    turn_records: list[dict] = []
    timeline: list[torch.Tensor] = []
    total_audio_s = 0.0
    total_synth_s = 0.0
    chunk_total = 0

    t_dialog0 = time.time()
    for turn in dialog["turns"]:
        assign = speaker_map[turn["speaker_id"]]
        t0 = time.time()
        try:
            wav, chunks_used = synth_turn(
                cosyvoice,
                turn["text"],
                assign["ref_transcript"],
                assign["ref_wav_path"],
            )
        except Exception as e:
            log.error(
                "turn %d of %s failed: %s", turn["index"], dialog_id, e,
                extra=log_extra,
            )
            raise
        synth_s = time.time() - t0

        # Persist per-turn WAV.
        turn_path = out_dir / f"turn_{turn['index']:04d}.wav"
        torchaudio.save(str(turn_path), wav, sr)

        duration_s = wav.shape[-1] / sr
        total_audio_s += duration_s
        total_synth_s += synth_s
        chunk_total += len(chunks_used)

        # Add to timeline: silence gap (after first turn) then the turn audio.
        if timeline:
            gap_n = gap_samples(dialog_id, turn["index"], sr)
            silence = torch.zeros((wav.shape[0], gap_n), dtype=wav.dtype)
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
            "wav_path": str(turn_path.relative_to(REPO)),
        })

    # Concatenate timeline → dialog.wav (atomic write).
    # Tempname keeps the .wav extension because Linux torchaudio uses the
    # ffmpeg backend, which auto-detects format from the filename. Anything
    # without a .wav extension fails with "Invalid argument".
    dialog_wav = torch.cat(timeline, dim=-1)
    dialog_duration_s = dialog_wav.shape[-1] / sr
    dialog_path = out_dir / "dialog.wav"
    dialog_tmp = out_dir / "dialog.partial.wav"
    torchaudio.save(str(dialog_tmp), dialog_wav, sr)
    dialog_tmp.replace(dialog_path)

    wall_s = time.time() - t_dialog0

    manifest = {
        "dialog_id": dialog_id,
        "source": dialog["source"],
        "split": dialog["split"],
        "n_turns": len(turn_records),
        "n_distinct_voices": len({t["voice_speaker_id"] for t in turn_records}),
        "n_chunks_total": chunk_total,
        "sample_rate": sr,
        "model": "Fun-CosyVoice3-0.5B-2512",
        "voice_pool_hash": plan["voice_pool_hash"],
        "total_turn_audio_s": round(total_audio_s, 3),
        "total_synth_seconds": round(total_synth_s, 3),
        "dialog_total_duration_s": round(dialog_duration_s, 3),
        "dialog_wall_seconds": round(wall_s, 3),
        "mean_turn_rtf": round(total_synth_s / max(total_audio_s, 1e-9), 3),
        "turns": turn_records,
        "dialog_wav": str(dialog_path.relative_to(REPO)),
    }
    mfp = out_dir / "manifest.json"
    mfp_tmp = out_dir / "manifest.json.tmp"
    mfp_tmp.write_text(json.dumps(manifest, indent=2))
    mfp_tmp.replace(mfp)

    log.info(
        "done %s  %d turns  %.1fs audio  %.1fs synth  RTF %.2f  wall %.1fs",
        dialog_id, len(turn_records), total_audio_s, total_synth_s,
        manifest["mean_turn_rtf"], wall_s,
        extra=log_extra,
    )
    return manifest


def load_shard(shard: int, num_shards: int) -> list[dict]:
    """Load voice plans for THIS shard only.

    Sharding scheme: hash(dialog_id) % num_shards == shard.
    Deterministic, well-balanced for moderate dialog counts.
    """
    assign_path = PROCESSED / "voice_assignments.jsonl"
    out: list[dict] = []
    with assign_path.open() as f:
        for line in f:
            p = json.loads(line)
            if _md5_seed(p["dialog_id"]) % num_shards == shard:
                out.append(p)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 3 Set A synthesis worker.")
    parser.add_argument("--shard", type=int, required=True, help="This worker's shard index (0..K-1)")
    parser.add_argument("--num-shards", type=int, required=True, help="Total number of shards")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on dialogs (debug)")
    args = parser.parse_args()

    log_extra = {"shard": f"{args.shard:02d}/{args.num_shards:02d}"}

    if not MODEL_DIR.is_dir():
        log.error("model not found: %s", MODEL_DIR, extra=log_extra)
        return 2

    plans = load_shard(args.shard, args.num_shards)
    if args.limit:
        plans = plans[: args.limit]
    log.info("shard has %d plans to synthesize", len(plans), extra=log_extra)

    SET_A.mkdir(parents=True, exist_ok=True)

    log.info("loading Fun-CosyVoice 3 (one-time)...", extra=log_extra)
    t0 = time.time()
    cosyvoice = AutoModel(model_dir=str(MODEL_DIR))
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
        except Exception as e:
            n_failed += 1
            log.error("dialog %s FAILED: %s", plan["dialog_id"], e, extra=log_extra)
        if i % 20 == 0 or i == len(plans):
            elapsed = time.time() - t_shard0
            rate = i / elapsed if elapsed > 0 else 0
            eta = (len(plans) - i) / rate if rate > 0 else 0
            log.info(
                "progress %d/%d  (done=%d skipped=%d failed=%d)  "
                "elapsed %.1f min  ETA %.1f min",
                i, len(plans), n_done, n_skipped, n_failed,
                elapsed / 60, eta / 60,
                extra=log_extra,
            )

    elapsed = time.time() - t_shard0
    log.info(
        "SHARD DONE  %d new + %d skipped + %d failed in %.1f min",
        n_done, n_skipped, n_failed, elapsed / 60,
        extra=log_extra,
    )
    return 0 if n_failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
