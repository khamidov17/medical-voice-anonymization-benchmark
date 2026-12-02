#!/usr/bin/env python
"""Phase 8 summary metric (LLM judge, Claude CLI): summarize + 3-rubric judge over
pre-extracted ASR hypotheses (summary_inputs.jsonl). Resumable; BERTScore is
computed separately on GPU (see run_bertscore.py).

Deviation from medical_bench.eval.summary.run_claude_cli: the claude CLI has no
--temperature flag, so it is omitted; model alias "sonnet" is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from medical_bench.eval.summary import (  # noqa: E402
    RUBRIC_VARIANTS,
    SUMMARY_PROMPT_ID,
    md5_dialog_order,
    rouge_l_f1,
)

MODEL = "sonnet"
_write_lock = threading.Lock()


def claude_call(prompt: str, timeout_s: int = 240) -> str:
    cmd = ["claude", "--model", MODEL, "--print", prompt]
    return subprocess.check_output(cmd, text=True, timeout=timeout_s).strip()


def summarize(transcript: str) -> str:
    prompt = (
        f"prompt_id={SUMMARY_PROMPT_ID}\n"
        "Create a concise SOAP-like clinical summary from this transcript.\n\n"
        f"{transcript}"
    )
    return claude_call(prompt)


def judge(reference: str, predicted: str, rubric: str) -> float:
    prompt = (
        f"prompt_id={SUMMARY_PROMPT_ID}\n"
        f"prompt_variant={rubric}\n"
        "Score the predicted clinical summary against the reference from 0 to 1. "
        "Return only a JSON object with key score.\n\n"
        f"REFERENCE:\n{reference}\n\nPREDICTED:\n{predicted}"
    )
    raw = claude_call(prompt)
    try:
        return float(json.loads(raw)["score"])
    except Exception:
        m = re.search(r"\{[^{}]*\"score\"[^{}]*\}", raw)
        if m:
            return float(json.loads(m.group(0))["score"])
        return float(raw.strip())


def subsample(rows: list[dict], max_per_bucket: int) -> list[dict]:
    by_bucket: dict[tuple, list[dict]] = {}
    for r in rows:
        key = (r["condition"], r["split"], r["source_set"], r["overlap"], r["snr"])
        by_bucket.setdefault(key, []).append(r)
    out: list[dict] = []
    for key in sorted(by_bucket):
        out.extend(
            sorted(by_bucket[key], key=lambda r: md5_dialog_order(r["dialog_id"]))[:max_per_bucket]
        )
    return out


def process(item: dict, out_path: Path) -> str:
    transcript = item["hypothesis"]
    reference = item["reference_summary"]
    predicted = summarize(transcript)
    rubric_scores = {r: judge(reference, predicted, r) for r in RUBRIC_VARIANTS}
    rec = {
        **{k: item[k] for k in (
            "condition", "dialog_id", "split", "source_set", "overlap", "snr",
            "variant", "anon_method", "reference_summary",
        )},
        "transcript": transcript,
        "predicted_summary": predicted,
        "rouge_l": rouge_l_f1(reference, predicted),
        "rubric_scores": rubric_scores,
    }
    with _write_lock, out_path.open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return f"{item['condition']}/{item['dialog_id']}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, default=REPO / "data/processed/eval/summary_inputs.jsonl")
    ap.add_argument("--output", type=Path, default=REPO / "data/processed/eval/summary_claude_results.jsonl")
    ap.add_argument("--max-per-bucket", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="cap items this run (0 = no cap)")
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.inputs.open()]
    rows = [r for r in rows if r["hypothesis"].strip() and r["reference_summary"].strip()]
    sampled = subsample(rows, args.max_per_bucket)

    done: set[tuple[str, str]] = set()
    if args.output.is_file():
        for l in args.output.open():
            try:
                rec = json.loads(l)
                done.add((rec["condition"], rec["dialog_id"]))
            except Exception:
                continue
    todo = [r for r in sampled if (r["condition"], r["dialog_id"]) not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"sampled={len(sampled)} done={len(done)} todo={len(todo)}", flush=True)
    if not todo:
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process, item, args.output): item for item in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                fut.result()
            except Exception as e:
                failed += 1
                it = futs[fut]
                print(f"FAIL {it['condition']}/{it['dialog_id']}: {e}", flush=True)
            if i % 25 == 0 or i == len(todo):
                print(f"[{i}/{len(todo)}] failed={failed}", flush=True)
    print(f"run complete: {len(todo) - failed} ok, {failed} failed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
