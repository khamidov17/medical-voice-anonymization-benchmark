"""Phase 5 — per-turn emotion labelling driver.

For each dialog in the shard, call the local LLM judge (Claude CLI) (`claude -p
--model sonnet`) once, parse the labelled lines back into structured
turns, validate, and write `data/processed/emotion_labels/{dialog_id}.json`.

Resume-on-failure: a dialog with an existing label file is skipped. A
small per-call retry handles transient parse failures (LLM sometimes
adds an extra blank line or rephrases — we retry once before giving up).

Sharding: MD5(dialog_id) % num_shards, same scheme as Phase 3 / 4 so
multiple workers can run in parallel without contention.

Usage:
  python scripts/label_emotions.py --shard 0 --num-shards 8
  python scripts/label_emotions.py --shard 0 --num-shards 1 --limit 5
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from medical_bench.emotion.labels import (
    build_labeling_prompt,
    labels_to_jsonable,
    parse_labeling_response,
)

PROCESSED = REPO / "data" / "processed"
LABEL_DIR = PROCESSED / "emotion_labels"
DIALOG_FILES = [
    PROCESSED / "mts_dialog_train.jsonl",
    PROCESSED / "mts_dialog_validation.jsonl",
    PROCESSED / "mts_dialog_test.jsonl",
    PROCESSED / "aci_bench_train.jsonl",
    PROCESSED / "aci_bench_validation.jsonl",
    PROCESSED / "aci_bench_test.jsonl",
]

CLAUDE_CMD = ["claude", "-p", "--model", "sonnet"]
PER_CALL_TIMEOUT_S = 180
MAX_RETRIES = 6              # was 2; bumped after rate-limit fallout in run #1
RATE_LIMIT_BASE_S = 30       # initial backoff on `claude exited 1`
RATE_LIMIT_MAX_S = 600       # cap the backoff at 10 min
INTER_CALL_SLEEP_S = 0.5     # gentle pacing between successful calls


class _ShardDefault(logging.Filter):
    def __init__(self, shard_label: str) -> None:
        super().__init__()
        self.shard_label = shard_label

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "shard"):
            record.shard = self.shard_label
        return True


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [shard %(shard)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("label_emotions")


def _md5_shard(s: str, num_shards: int) -> int:
    return int(hashlib.md5(s.encode()).hexdigest()[:16], 16) % num_shards


def iter_dialogs():
    for path in DIALOG_FILES:
        if not path.is_file():
            continue
        with path.open() as f:
            for line in f:
                yield json.loads(line)


_RATE_LIMIT_MARKERS = ("rate", "limit", "quota", "throttle", "429", "5-hour")


def _looks_like_rate_limit(proc: subprocess.CompletedProcess) -> bool:
    """Classify a non-zero `claude` exit as a rate limit (vs parse error).

    Signature observed in the first labelling run: returncode=1, stderr is
    empty (or matches one of `_RATE_LIMIT_MARKERS`). When this triggers,
    every CLI call across all shards starts failing simultaneously — the
    only fix is to back off and try again later.
    """
    if proc.returncode == 0:
        return False
    blob = (proc.stderr + proc.stdout).lower()
    if any(m in blob for m in _RATE_LIMIT_MARKERS):
        return True
    # Empty stderr + non-zero exit is the most common rate-limit signal.
    return proc.returncode == 1 and not proc.stderr.strip()


def label_one_dialog(
    dialog: dict, log_extra: dict, claude_version: str
) -> dict | None:
    """Returns the JSONable label dict on success, None on failure.

    Two retry tracks:
      * Parse/format failures: feed the error back as a repair_hint and
        retry with a fresh prompt.
      * Rate-limit signals (empty-stderr exit 1): exponential backoff
        (30s → 60s → 120s → 240s → ...) capped at RATE_LIMIT_MAX_S,
        then retry the SAME prompt. Does not consume a parse-retry slot.
    """
    last_err: Exception | None = None
    repair_hint: str | None = None
    rate_attempts = 0
    parse_attempts = 0
    while parse_attempts < MAX_RETRIES:
        prompt = build_labeling_prompt(dialog, repair_hint=repair_hint)
        try:
            proc = subprocess.run(
                CLAUDE_CMD + [prompt],
                capture_output=True,
                text=True,
                timeout=PER_CALL_TIMEOUT_S,
                check=False,
            )
            if proc.returncode != 0:
                if _looks_like_rate_limit(proc):
                    rate_attempts += 1
                    backoff = min(
                        RATE_LIMIT_BASE_S * (2 ** (rate_attempts - 1)),
                        RATE_LIMIT_MAX_S,
                    )
                    log.warning(
                        "%s rate-limited (backoff %ds, total rate-attempt %d)",
                        dialog["dialog_id"],
                        backoff,
                        rate_attempts,
                        extra=log_extra,
                    )
                    time.sleep(backoff)
                    continue  # NOT a parse-retry; keep going
                raise RuntimeError(f"claude exited {proc.returncode}: {proc.stderr[:300]}")
            labels = parse_labeling_response(proc.stdout, dialog)
            payload = labels_to_jsonable(labels)
            payload["provenance"] = {
                "dialog_id": dialog["dialog_id"],
                "source": dialog.get("source"),
                "split": dialog.get("split"),
                "labeler_command": " ".join(CLAUDE_CMD),
                "model_alias": "sonnet",
                "claude_version": claude_version,
                "labelled_at_utc": dt.datetime.now(dt.timezone.utc)
                    .replace(microsecond=0).isoformat(),
                "attempts_used": parse_attempts + 1,
                "rate_limit_backoffs": rate_attempts,
            }
            return payload
        except (ValueError, RuntimeError, subprocess.TimeoutExpired) as e:
            last_err = e
            repair_hint = str(e)[:240]
            parse_attempts += 1
            log.warning(
                "%s parse attempt %d/%d failed: %s",
                dialog["dialog_id"],
                parse_attempts,
                MAX_RETRIES,
                e,
                extra=log_extra,
            )
    log.error(
        "%s: all %d parse attempts failed; last error %s",
        dialog["dialog_id"],
        MAX_RETRIES,
        last_err,
        extra=log_extra,
    )
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if args.num_shards < 1 or args.shard < 0 or args.shard >= args.num_shards:
        print("invalid shard config", file=sys.stderr)
        return 2

    shard_label = f"{args.shard:02d}/{args.num_shards:02d}"
    log_extra = {"shard": shard_label}
    for h in logging.getLogger().handlers:
        h.addFilter(_ShardDefault(shard_label))

    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    log.info("label dir: %s", LABEL_DIR, extra=log_extra)

    # Capture claude CLI version once for the provenance block.
    try:
        ver_proc = subprocess.run(
            ["claude", "--version"], capture_output=True, text=True, timeout=10
        )
        claude_version = ver_proc.stdout.strip() if ver_proc.returncode == 0 else "unknown"
    except Exception:
        claude_version = "unknown"
    log.info("claude version: %s", claude_version, extra=log_extra)

    n_done = 0
    n_skipped = 0
    n_errors = 0
    t0 = time.time()

    for i, dialog in enumerate(iter_dialogs(), start=1):
        dialog_id = dialog["dialog_id"]
        if _md5_shard(dialog_id, args.num_shards) != args.shard:
            continue
        if args.limit is not None and (n_done + n_skipped) >= args.limit:
            break

        out_path = LABEL_DIR / f"{dialog_id.replace('::', '__')}.json"
        if out_path.is_file():
            n_skipped += 1
            continue

        t_call = time.time()
        result = label_one_dialog(dialog, log_extra, claude_version)
        elapsed = time.time() - t_call

        if result is None:
            n_errors += 1
            continue

        # Atomic write with a PID+UUID-scoped temp name so two accidentally
        # overlapping shards can't race on the same partial path.
        tmp = out_path.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex[:8]}.partial")
        tmp.write_text(json.dumps(result, indent=2))
        tmp.replace(out_path)
        n_done += 1

        # Gentle pacing — empirically the first run held steady at 4 parallel
        # CLI calls for ~23 min before tripping the subscription rate limit.
        # A small post-success sleep gives the backend breathing room.
        if INTER_CALL_SLEEP_S > 0:
            time.sleep(INTER_CALL_SLEEP_S)

        non_neutral = sum(1 for t in result["turns"] if t["emotion"] != "neutral")
        log.info(
            "%s: %d turns labelled, %d non-neutral (%.1fs)",
            dialog_id,
            result["n_turns"],
            non_neutral,
            elapsed,
            extra=log_extra,
        )

    elapsed = time.time() - t0
    log.info(
        "SHARD DONE in %.1fs: labelled=%d skipped=%d errors=%d",
        elapsed,
        n_done,
        n_skipped,
        n_errors,
        extra=log_extra,
    )
    return 0 if n_errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
