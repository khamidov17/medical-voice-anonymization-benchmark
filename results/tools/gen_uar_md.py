#!/usr/bin/env python3
"""UAR (emotion2vec) markdown from SER prediction CSVs.
CSV cols: key,condition,dataset,set,dialog_id,turn_idx,gt_emotion,pred9,status.
UA = unweighted avg recall (macro), WA = accuracy. 6cl = raw; 4cl folds surprise->happy, fearful->sad.
Output: one md per condition (diar_selection->diar_mask, tse_selection->oracle), table per set,
rows = Overall/mts_dialog/aci_bench, cols = 4cl UA/WA + 6cl UA/WA."""
from __future__ import annotations
import csv, sys, glob
from collections import defaultdict
from pathlib import Path
OUTDIR = Path(__file__).resolve().parent
FOLD = {"surprise":"happy","fearful":"sad"}
def norm(e): return (e or "").strip().lower()
def fold4(e): return FOLD.get(e, e)

def ua_wa(pairs):  # list of (gt,pred) -> (UA, WA, n)
    if not pairs: return None
    per = defaultdict(lambda:[0,0])  # class -> [correct,total]
    correct=0
    for gt,pr in pairs:
        per[gt][1]+=1
        if gt==pr: per[gt][0]+=1; correct+=1
    recalls=[c/t for c,t in per.values() if t>0]
    ua=sum(recalls)/len(recalls) if recalls else 0
    wa=correct/len(pairs)
    return ua, wa, len(pairs)

def main():
    files=sys.argv[1:] or glob.glob(str(OUTDIR/"_uar_csv"/"*.csv"))
    seen=set()
    # data[condition][set][dataset] -> list of (gt,pred) raw
    data=defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for fp in files:
        with open(fp, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("status")!="ok": continue
                k=(r.get("condition"),r.get("set"),r.get("dialog_id"),r.get("turn_idx"))
                if k in seen: continue
                seen.add(k)
                gt=norm(r.get("gt_emotion")); pr=norm(r.get("pred9"))
                if not gt or not pr: continue
                data[r["condition"]][r["set"]][r["dataset"]].append((gt,pr))
    name={"diar_selection":("selection","diar_mask"),"tse_selection":("selection","oracle")}
    written=[]
    for cond,sets in sorted(data.items()):
        eng,var=name.get(cond,(cond,""))
        fn=OUTDIR/f"uar_{eng}_{var}.md"
        L=[f"# UAR (emotion2vec) — **{eng}** · **{var}**","",
           "UA = unweighted avg recall (macro) = UAR · WA = accuracy. 4cl folds surprise→happy, fearful→sad. Higher = better preservation.",""]
        for s in sorted(sets):
            L+=[f"## {s}","","| dataset | 4cl UA | 4cl WA | 6cl UA | 6cl WA | n turns |","|---|---|---|---|---|---|"]
            datasets=sets[s]
            allp=[p for ds in datasets.values() for p in ds]
            rows=[("Overall",allp)]+[(d,datasets[d]) for d in sorted(datasets)]
            for dname,pairs in rows:
                u6=ua_wa(pairs); u4=ua_wa([(fold4(g),fold4(p)) for g,p in pairs])
                if not u6: continue
                L.append(f"| {dname} | {u4[0]*100:.1f} | {u4[1]*100:.1f} | {u6[0]*100:.1f} | {u6[1]*100:.1f} | {u6[2]} |")
            L.append("")
        fn.write_text("\n".join(L)); written.append(str(fn))
    print("wrote:\n  "+"\n  ".join(written)); return 0
if __name__=="__main__": raise SystemExit(main())
