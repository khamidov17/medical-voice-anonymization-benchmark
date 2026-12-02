#!/usr/bin/env python3
"""Write {dialog_id}.rttm into each anon output dir for EER speaker segmentation.

set_b anon outputs carry no RTTM, but the SOURCE set_b/overlap_00 timing.json has
per-turn speaker_id + start_sample/end_sample (ground-truth speaker regions). We turn
those into a NIST RTTM (one SPEAKER line per turn) so the existing EER harness
(embed_worker.read_rttm -> segs_by_label) works unchanged, for ALL variants incl.
oracle TSE (which never diarizes).

Usage:
  setb_gen_pseudo_rttm.py --proc-root <.../data/processed> --variant-root <.../anon/<variant>> [--overwrite]
  (writes <variant-root>/set_b/overlap_00/<dialog>/<dialog_id_safe>.rttm)
"""
import argparse, json, os, glob

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc-root", required=True)        # source set_b lives at <proc>/set_b/overlap_00
    ap.add_argument("--variant-root", required=True)     # e.g. <proc>/anon/oracle_heldout_real_ohnn
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    sub = "set_b/overlap_00"
    n_ok = n_skip = n_miss = 0
    for ddir in sorted(glob.glob(os.path.join(a.variant_root, sub, "*"))):
        if not os.path.isdir(ddir):
            continue
        safe = os.path.basename(ddir)                    # e.g. mts_dialog__train__173
        rttm_path = os.path.join(ddir, f"{safe}.rttm")
        if os.path.exists(rttm_path) and not a.overwrite:
            n_skip += 1; continue
        src_t = os.path.join(a.proc_root, sub, safe, "timing.json")
        if not os.path.exists(src_t):
            n_miss += 1; print(f"[no source timing] {safe}"); continue
        t = json.load(open(src_t))
        sr = float(t.get("sample_rate") or 24000)
        lines = []
        for turn in t.get("turns", []):
            spk = str(turn.get("speaker_id") or f"spk{turn.get('index')}")
            onset = float(turn["start_sample"]) / sr
            dur = (float(turn["end_sample"]) - float(turn["start_sample"])) / sr
            if dur <= 0:
                continue
            # NIST RTTM: SPEAKER <file> 1 <onset> <dur> <NA> <NA> <spk> <NA> <NA>
            lines.append(f"SPEAKER {safe} 1 {onset:.3f} {dur:.3f} <NA> <NA> {spk} <NA> <NA>")
        tmp = rttm_path + ".tmp"
        with open(tmp, "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        os.replace(tmp, rttm_path)
        n_ok += 1
    print(f"{a.variant_root}: wrote {n_ok} rttm, skipped {n_skip} (exist), missing-src {n_miss}")

if __name__ == "__main__":
    main()
