#!/usr/bin/env python3
"""Generate per-engine/variant WER+CER markdown from compute_wer rows CSV(s).

CSV cols: source_set, overlap, snr, variant, anon_method, metric_name, metric_value, n_items.
metric_name in {cer, wer_normalized, wer_clinical_strict}. We aggregate mean(metric_value)
grouped by (anon_method, variant, source_set, overlap, snr) and emit one markdown per
(anon_method, variant) with a table per source_set.

Usage: gen_wer_md.py <label> <rows.csv> [<rows.csv> ...]
  <label> is just a hint for the output filename if engine/variant can't be inferred.
"""
from __future__ import annotations
import csv, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

OUTDIR = Path(__file__).resolve().parent
METRICS = ["wer_normalized", "wer_clinical_strict", "cer"]

def cond_label(overlap, snr):
    snr = (snr or "").strip()
    ov = (overlap or "").strip()
    if snr and snr != "clean":
        return snr.replace("snr_", "snr")          # set_d -> snr10/15/20
    if ov and ov != "overlap_00":
        return ov.replace("overlap_", "ov")        # ov05/ov20
    if ov == "overlap_00":
        return "ov00"
    return "clean"

def main():
    if len(sys.argv) < 3:
        print("usage: gen_wer_md.py <label> <rows.csv> ..."); return 2
    label = sys.argv[1]
    vals = defaultdict(lambda: defaultdict(list))   # (eng,var,set,cond)->metric->[v]
    ncount = defaultdict(int)
    for p in sys.argv[2:]:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                m = r.get("metric_name", "")
                if m not in METRICS: continue
                try: v = float(r["metric_value"])
                except (ValueError, KeyError): continue
                key = (r.get("anon_method", ""), r.get("variant", ""), r.get("source_set", ""),
                       cond_label(r.get("overlap"), r.get("snr")))
                vals[key][m].append(v)
    byev = defaultdict(lambda: defaultdict(dict))
    for (eng, var, sset, cond), md in vals.items():
        rec = {"n": max(len(md.get(m, [])) for m in METRICS)}
        for m in METRICS:
            if md.get(m): rec[m] = mean(md[m])
        byev[(eng, var)][sset][cond] = rec
    written = []
    for (eng, var), sets in sorted(byev.items()):
        fn = OUTDIR / f"wer_{eng or label}_{var or 'diar_mask'}.md"
        L = [f"# WER / CER — **{eng}** · **{var}**", "",
             "WER% = word error rate (normalized) · WERc% = clinical-strict · CER% = char error rate. Lower is better.", ""]
        for sset in sorted(sets):
            L += [f"## {sset}", "", "| condition | WER% | WERc% | CER% | n |", "|---|---|---|---|---|"]
            for cond in sorted(sets[sset]):
                r = sets[sset][cond]
                w  = f"{r['wer_normalized']*100:.2f}" if "wer_normalized" in r else "—"
                wc = f"{r['wer_clinical_strict']*100:.2f}" if "wer_clinical_strict" in r else "—"
                c  = f"{r['cer']*100:.2f}" if "cer" in r else "—"
                L.append(f"| {cond} | {w} | {wc} | {c} | {r['n']} |")
            L.append("")
        fn.write_text("\n".join(L)); written.append(str(fn))
    print("wrote:\n  " + "\n  ".join(written))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
