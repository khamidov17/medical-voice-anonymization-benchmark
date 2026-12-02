"""Third pass — multi-retry on turns that still have padding after the
re-synth pass.

Targets only the ~74 turns where the current manifest has `pad_used != None`.
For each such turn, attempts up to N_RETRIES with un-padded original text
before falling back to escalating padding. This catches the CosyVoice 3
sampling lottery where the same input occasionally produces ≥4 speech
tokens on retry (passing the conv-kernel constraint).

Strategy per turn:
  - Up to N_RETRIES of original un-padded text (the sampling lottery)
  - If still failing → escalate to mild suffix padding
  - If still failing → escalate to prefix+suffix padding
  - If even maximum padding fails → keep the existing v2 result, no change

Updates manifest's pad_used field if successful (None if clean; else the
new padding string).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
COSY = REPO / "third_party" / "CosyVoice"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(COSY))
sys.path.insert(0, str(COSY / "third_party" / "Matcha-TTS"))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torchaudio

from cosyvoice.cli.cosyvoice import AutoModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [shard %(shard)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("third_pass")

MODEL_DIR = COSY / "pretrained_models" / "Fun-CosyVoice3-0.5B"
PROCESSED = REPO / "data" / "processed"
SET_A = PROCESSED / "set_a"

# Synthesis params — must mirror v2 for timing consistency.
N_RETRIES_PER_LEVEL = 5
GAP_MIN_MS = 300
GAP_MAX_MS = 800
SYSTEM_PROMPT = "You are a helpful assistant."
TRIM_DB_THRESHOLD = -40.0
TRIM_KEEP_TAIL_MS = 80

# Padding escalation. None first, retry up to N times. Then escalate.
PADDING_LEVELS = [
    None,
    ". Right.",
    "Okay, {} Right, I see.",
    "Okay, alright. {} Right, I see. Yes.",
]


def _md5_seed(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest()[:16], 16)


def trim_trailing_silence(
    wav: torch.Tensor, sample_rate: int,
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
    keep_tail_samples = int(keep_tail_ms / 1000.0 * sample_rate)
    end = min(last_loud + 1 + keep_tail_samples, wav.shape[-1])
    return wav[..., :end]


def apply_padding(text: str, level_template: str | None) -> str:
    if level_template is None:
        return text
    if "{}" in level_template:
        return level_template.format(text)
    if text.endswith((".", "!", "?")):
        return f"{text}{level_template}"
    return f"{text}{level_template}"


def synth_with_retries(
    cosyvoice: AutoModel,
    text: str,
    prompt_text: str,
    ref_wav_path: str,
    log_extra: dict,
    label: str,
) -> tuple[torch.Tensor, str | None] | None:
    """Returns (audio, pad_used_or_None) on success; None if all retries fail."""
    for level in PADDING_LEVELS:
        padded = apply_padding(text, level)
        for attempt in range(N_RETRIES_PER_LEVEL):
            try:
                out: torch.Tensor | None = None
                for piece in cosyvoice.inference_zero_shot(
                    padded, prompt_text, ref_wav_path, stream=False, text_frontend=False
                ):
                    out = piece["tts_speech"]
                    break
                if out is None:
                    raise RuntimeError("no audio")
                # Success — log if it took the sampling lottery
                if level is None and attempt > 0:
                    log.info("  %s: clean SUCCESS on attempt %d/%d (sampling lottery won)",
                             label, attempt + 1, N_RETRIES_PER_LEVEL, extra=log_extra)
                elif level is not None:
                    log.info("  %s: succeeded with padding level=%r (attempt %d/%d)",
                             label, level, attempt + 1, N_RETRIES_PER_LEVEL, extra=log_extra)
                return out, (None if level is None else padded)
            except RuntimeError as e:
                if "Kernel size can't be greater" not in str(e):
                    raise
                gc.collect()
                torch.cuda.empty_cache()
                continue
    return None


# gap_samples: shared single source of truth so this repair script can't drift from
# synth_set_a / reference_rttm / compute_tcpwer (see src/medical_bench/set_a_timing.py).
from medical_bench.set_a_timing import gap_samples  # noqa: E402,F401


def _load_dialog(dialog_id: str) -> dict:
    src = dialog_id.split("::")[0]
    split = dialog_id.split("::")[1]
    path = PROCESSED / f"{src}_{split}.jsonl"
    with path.open() as f:
        for line in f:
            d = json.loads(line)
            if d["dialog_id"] == dialog_id:
                return d
    raise KeyError(dialog_id)


def has_padded_turn(manifest: dict) -> bool:
    return any(t.get("pad_used") is not None for t in manifest["turns"])


def retry_dialog(
    cosyvoice: AutoModel, plan: dict, log_extra: dict
) -> tuple[int, int]:
    """Retry padded turns in this dialog. Returns (n_cleaned, n_still_padded)."""
    sr = cosyvoice.sample_rate
    dialog_id = plan["dialog_id"]
    dialog = _load_dialog(dialog_id)
    out_dir = SET_A / dialog_id.replace("::", "__")
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.is_file():
        return 0, 0

    manifest = json.loads(manifest_path.read_text())
    speaker_map = {a["speaker_id"]: a for a in plan["assignments"]}
    text_map = {t["index"]: t["text"] for t in dialog["turns"]}

    n_cleaned = 0
    n_still_padded = 0
    any_change = False

    for turn_rec in manifest["turns"]:
        if turn_rec.get("pad_used") is None:
            continue  # already clean
        idx = turn_rec["index"]
        assign = speaker_map[turn_rec["speaker_id"]]
        prompt = f"{SYSTEM_PROMPT}<|endofprompt|>{assign['ref_transcript']}"
        original_text = text_map[idx]
        label = f"{dialog_id} turn {idx}"

        t0 = time.time()
        result = synth_with_retries(
            cosyvoice, original_text, prompt, assign["ref_wav_path"], log_extra, label,
        )

        if result is None:
            log.warning("  %s: all retries failed, keeping v2 result", label, extra=log_extra)
            n_still_padded += 1
            continue

        new_wav, new_pad_used = result
        if new_pad_used == turn_rec.get("pad_used"):
            # Same padding as before — no improvement
            n_still_padded += 1
            continue

        # New result is strictly better (None or less aggressive). Persist.
        new_wav = trim_trailing_silence(new_wav, sr)
        duration_s = new_wav.shape[-1] / sr
        turn_path = out_dir / f"turn_{idx:04d}.wav"
        tmp = out_dir / f"turn_{idx:04d}.partial.wav"
        torchaudio.save(str(tmp), new_wav, sr)
        tmp.replace(turn_path)

        turn_rec["pad_used"] = new_pad_used
        turn_rec["duration_s"] = round(duration_s, 3)
        turn_rec["synth_seconds"] = round(time.time() - t0, 3)
        turn_rec["rtf"] = round(turn_rec["synth_seconds"] / max(duration_s, 1e-9), 3)
        turn_rec["third_pass"] = True
        any_change = True
        if new_pad_used is None:
            n_cleaned += 1
        else:
            n_still_padded += 1

    if not any_change:
        return n_cleaned, n_still_padded

    # Re-concatenate dialog.wav from the (now-updated) turn WAVs
    timeline: list[torch.Tensor] = []
    for rec in sorted(manifest["turns"], key=lambda r: r["index"]):
        turn_wav_path = REPO / rec["wav_path"]
        if not turn_wav_path.is_file():
            continue
        wav, file_sr = torchaudio.load(str(turn_wav_path))
        if file_sr != sr:
            continue
        if timeline:
            gap_n = gap_samples(dialog_id, rec["index"], sr)
            silence = torch.zeros((wav.shape[0], gap_n), dtype=wav.dtype)
            timeline.append(silence)
        timeline.append(wav)

    if timeline:
        dialog_wav = torch.cat(timeline, dim=-1)
        dialog_path = out_dir / "dialog.wav"
        dialog_tmp = out_dir / "dialog.partial.wav"
        torchaudio.save(str(dialog_tmp), dialog_wav, sr)
        dialog_tmp.replace(dialog_path)
        manifest["dialog_total_duration_s"] = round(dialog_wav.shape[-1] / sr, 3)

    manifest["third_pass_timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    mfp_tmp = manifest_path.with_suffix(".json.tmp")
    mfp_tmp.write_text(json.dumps(manifest, indent=2))
    mfp_tmp.replace(manifest_path)

    return n_cleaned, n_still_padded


def load_shard_with_padded(shard: int, num_shards: int) -> list[dict]:
    """Return voice plans whose dialog manifest has at least one padded turn."""
    out: list[dict] = []
    with (PROCESSED / "voice_assignments.jsonl").open() as f:
        for line in f:
            p = json.loads(line)
            if _md5_seed(p["dialog_id"]) % num_shards != shard:
                continue
            mfp = SET_A / p["dialog_id"].replace("::", "__") / "manifest.json"
            if not mfp.is_file():
                continue
            try:
                manifest = json.loads(mfp.read_text())
            except json.JSONDecodeError:
                continue
            if has_padded_turn(manifest):
                out.append(p)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    args = parser.parse_args()

    log_extra = {"shard": f"{args.shard:02d}/{args.num_shards:02d}"}

    plans = load_shard_with_padded(args.shard, args.num_shards)
    log.info("shard has %d dialogs with at least one padded turn", len(plans), extra=log_extra)

    if not plans:
        log.info("nothing to do for this shard", extra=log_extra)
        return 0

    log.info("loading Fun-CosyVoice 3...", extra=log_extra)
    t0 = time.time()
    cosyvoice = AutoModel(model_dir=str(MODEL_DIR))
    log.info("model loaded in %.1fs", time.time() - t0, extra=log_extra)

    total_cleaned = 0
    total_still_padded = 0
    t_shard0 = time.time()
    for i, plan in enumerate(plans, start=1):
        try:
            cleaned, still = retry_dialog(cosyvoice, plan, log_extra)
            total_cleaned += cleaned
            total_still_padded += still
            log.info("  %s: cleaned=%d still_padded=%d",
                     plan["dialog_id"], cleaned, still, extra=log_extra)
        except Exception as e:
            log.error("dialog %s failed: %s", plan["dialog_id"], e, extra=log_extra)

    elapsed = time.time() - t_shard0
    log.info(
        "SHARD DONE in %.1f min: total cleaned=%d  total still padded=%d",
        elapsed / 60, total_cleaned, total_still_padded,
        extra=log_extra,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
