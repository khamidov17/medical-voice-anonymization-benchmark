#!/usr/bin/env python
"""Convert prior anti_diar RTTM predictions into the pipeline's diar-cache.

The pipeline (`_predicted_speakers`) reads diarization from
`<diar_cache_root>/<rel_dir>/<dialog_dir>/segments.json` and only falls back to
a live diarizer on a cache miss. By materializing the EXACT RTTM segments the
diar_mask/ohnn run already produced, mcadams (and any other new_3 engine) reuses
identical diarization — so the results stay comparable and no diarizer/torch is
needed locally.

RTTM line: SPEAKER <id> 1 <start_s> <dur_s> <NA> <NA> <label> <NA> <NA>
segments.json: {"dialog_id": <id>, "segments": [{start_s,end_s,label}, ...]}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_rttm(path: Path) -> list[dict]:
    segs = []
    for line in path.read_text().splitlines():
        f = line.split()
        if not f or f[0] != "SPEAKER":
            continue
        start, dur, label = float(f[3]), float(f[4]), str(f[7])
        if dur <= 0:
            continue
        segs.append({"start_s": start, "end_s": start + dur, "label": label})
    return segs


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--rttm-root", type=Path, required=True,
                   help="dir of <dialog_dir>/<dialog>.rttm (e.g. .../prediction_diar_mask_ohnn_rttm/set_a)")
    p.add_argument("--cache-root", type=Path, required=True,
                   help="diar-cache root to populate")
    p.add_argument("--rel-dir", type=str, required=True,
                   help="rel-dir scope this RTTM set maps to, e.g. 'set_a'")
    args = p.parse_args()

    n_ok = n_empty = 0
    for rttm in sorted(args.rttm_root.glob("*/*.rttm")):
        dialog_dir = rttm.parent.name
        segs = parse_rttm(rttm)
        if not segs:
            n_empty += 1
            continue
        out_dir = args.cache_root / args.rel_dir / dialog_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "segments.json").write_text(
            json.dumps({"dialog_id": dialog_dir, "segments": segs})
        )
        n_ok += 1
    print(f"wrote {n_ok} segments.json under {args.cache_root / args.rel_dir} (empty/skipped: {n_empty})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
