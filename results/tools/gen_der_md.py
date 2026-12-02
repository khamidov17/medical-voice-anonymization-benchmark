#!/usr/bin/env python3
"""One consolidated DER markdown from score_der.py der_results.csv files.
Reads scope=set rows: target,scope,dataset,set,overlap,snr,n_dialogs,der_pct,jer_pct.
target -> (engine, variant). One section per set; rows = engine·variant; cols = DER/JER per dataset.
Usage: gen_der_md.py <out.md> <der_results.csv> [<der_results.csv> ...]"""
from __future__ import annotations
import csv, sys
from collections import defaultdict
from pathlib import Path

def parse_target(t):
    if t == "originals": return ("before", "")
    for v, lab in (("diar_mask", "diar"), ("oracle_heldout_real", "tse")):
        if t.startswith(v): return (t[len(v)+1:], lab)
    return (t, "")

ORDER = [("before",""),("selection","diar"),("selection","tse"),("mcadams","diar"),
         ("mcadams","tse"),("asrbn","diar"),("asrbn","tse"),("ohnn","diar"),("ohnn","tse")]
SETS = ["set_a","set_b","set_c","set_d"]
DATASETS = ["mts_dialog","aci_bench"]

def main():
    out = sys.argv[1]; csvs = sys.argv[2:]
    # data[set][(engine,variant)][dataset] = (der, jer, n)
    data = defaultdict(lambda: defaultdict(dict))
    for fp in csvs:
        if not Path(fp).is_file(): continue
        with open(fp, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("scope") != "set": continue
                ev = parse_target(r["target"]); s = r["set"]; ds = r["dataset"]
                try: der = float(r["der_pct"]); jer = float(r["jer_pct"]); n = int(r["n_dialogs"])
                except (ValueError, KeyError): continue
                data[s][ev][ds] = (der, jer, n)
    L = ["# DER — Diarization Error Rate (all engines × {diar, tse} × all sets)", "",
         "DER% / JER% — collar 0, overlaps scored, time-weighted (dscore, DiariZen hyps vs energy-trimmed GT ref). "
         "Lower = diarization better preserved. `diar` = diar_mask, `tse` = oracle (held-out real enrollment). "
         "Per dataset: mts_dialog / aci_bench.", ""]
    for s in SETS:
        if s not in data: continue
        L += [f"## {s}", "", "| engine · variant | DER mts | JER mts | DER aci | JER aci | n (mts/aci) |",
              "|---|---|---|---|---|---|"]
        for ev in ORDER:
            if ev not in data[s]: continue
            row = data[s][ev]; m = row.get("mts_dialog"); a = row.get("aci_bench")
            def c(x, i): return f"{x[i]:.2f}" if x else "—"
            nm = m[2] if m else "–"; na = a[2] if a else "–"
            lbl = ev[0] if ev[0] == "before" else f"{ev[0]} · {ev[1]}"
            L.append(f"| {lbl} | {c(m,0)} | {c(m,1)} | {c(a,0)} | {c(a,1)} | {nm}/{na} |")
        L.append("")
    Path(out).write_text("\n".join(L))
    print("wrote", out, "—", sum(len(v) for v in data.values()), "engine·variant rows across", len(data), "sets")

if __name__ == "__main__": raise SystemExit(main())
