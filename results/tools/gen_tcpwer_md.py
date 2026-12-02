#!/usr/bin/env python3
"""Generate per-engine/variant tcpWER markdown from compute_tcpwer rows CSV(s).
metric_name in {tcp_wer, cp_wer} (plus *_errors/_length we ignore). Aggregates mean per
(anon_method, variant, source_set, overlap, snr)."""
from __future__ import annotations
import csv, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
OUTDIR = Path(__file__).resolve().parent
METRICS = ["tcp_wer", "cp_wer"]
def cond_label(ov, snr):
    snr=(snr or "").strip(); ov=(ov or "").strip()
    if snr and snr!="clean": return snr.replace("snr_","snr")
    if ov and ov!="overlap_00": return ov.replace("overlap_","ov")
    if ov=="overlap_00": return "ov00"
    return "clean"
def main():
    if len(sys.argv)<3: print("usage: gen_tcpwer_md.py <engine_label> <rows.csv> ..."); return 2
    label=sys.argv[1]
    vals=defaultdict(lambda: defaultdict(list))
    for p in sys.argv[2:]:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                m=r.get("metric_name","")
                if m not in METRICS: continue
                try: v=float(r["metric_value"])
                except (ValueError,KeyError): continue
                key=(label, r.get("variant",""), r.get("source_set",""), cond_label(r.get("overlap"),r.get("snr")))
                vals[key][m].append(v)
    byev=defaultdict(lambda: defaultdict(dict))
    for (eng,var,sset,cond),md in vals.items():
        rec={"n":max(len(md.get(m,[])) for m in METRICS)}
        for m in METRICS:
            if md.get(m): rec[m]=mean(md[m])
        byev[(eng,var)][sset][cond]=rec
    written=[]
    for (eng,var),sets in sorted(byev.items()):
        fn=OUTDIR/f"tcpwer_{eng}_{var or 'unknown'}.md"
        L=[f"# tcpWER / cpWER — **{eng}** · **{var}**","",
           "tcpWER% = time-constrained min-permutation WER · cpWER% = concatenated min-permutation WER. Lower is better.",""]
        for sset in sorted(sets):
            L+=[f"## {sset}","","| condition | tcpWER% | cpWER% | n |","|---|---|---|---|"]
            for cond in sorted(sets[sset]):
                r=sets[sset][cond]
                t=f"{r['tcp_wer']*100:.2f}" if 'tcp_wer' in r else "—"
                c=f"{r['cp_wer']*100:.2f}" if 'cp_wer' in r else "—"
                L.append(f"| {cond} | {t} | {c} | {r['n']} |")
            L.append("")
        fn.write_text("\n".join(L)); written.append(str(fn))
    print("wrote:\n  "+"\n  ".join(written)); return 0
if __name__=="__main__": raise SystemExit(main())
