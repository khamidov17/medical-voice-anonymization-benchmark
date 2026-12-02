#!/usr/bin/env python
"""Phase 8 — score DER per dataset / per set / total, protocol-faithful (vendored dscore).

For each target (originals and/or each anon variant_enroll_engine), pair every dialog's
reference RTTM with its DiariZen hypothesis RTTM, then run the vendored dscore
(--collar 0, overlaps scored) once per group so each number is a correct time-weighted
DER (never an average of per-file DERs):

  scope=bucket  : (dataset, set, overlap, snr)
  scope=set     : (dataset, set)               collapses overlap/snr
  scope=dataset : (dataset)                     all sets
  scope=total   : ()                            all dialogs, both datasets

Writes results/der/der_results.{csv,json}. Run AFTER build_reference_rttm.py and
run_diarization.py. dscore: third_party/dscore/score.py (git submodule add
https://github.com/nryant/dscore third_party/dscore).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from medical_bench.eval.der import DialogLoc, file_id_consistent, locate, score_protocol  # noqa: E402


def _iter_target_wavs(target: str, processed_root: Path, anon_root: Path):
    if target == "originals":
        yield from sorted((processed_root / "set_a").glob("*/dialog.wav"))
        for src in ("set_b", "set_c"):
            yield from sorted((processed_root / src).glob("overlap_*/*/dialog.wav"))
        yield from sorted((processed_root / "set_d").glob("snr_*/overlap_*/*/dialog.wav"))
    else:
        yield from sorted((anon_root / target).glob("**/dialog.wav"))


def _discover_anon_targets(anon_root: Path) -> list[str]:
    return sorted(d.name for d in anon_root.iterdir() if d.is_dir() and not d.name.startswith("_")) \
        if anon_root.is_dir() else []


def _collect(target: str, processed_root: Path, anon_root: Path, ref_root: Path):
    """Return (locs_with_valid_pair, coverage_dict).

    Drops (and counts) dialogs with a missing ref RTTM, missing hyp RTTM, or a file-id
    mismatch in either RTTM.
    """
    locs: list[DialogLoc] = []
    cov = {"expected": 0, "scored": 0, "missing_ref": 0, "missing_hyp": 0,
           "bad_file_id": 0, "bad_path": 0}
    for wav in _iter_target_wavs(target, processed_root, anon_root):
        cov["expected"] += 1
        try:
            loc = locate(wav, ref_root)
        except ValueError as e:
            # A stray dialog.wav with no set_* component (the anon glob is **) must not
            # abort the whole run — count it and skip, like the other coverage drops.
            cov["bad_path"] += 1
            print(f"[{target}] unlocatable path, skipping: {wav} ({e})", file=sys.stderr)
            continue
        if not loc.ref_path.is_file():
            cov["missing_ref"] += 1
            continue
        if not loc.hyp_path.is_file():
            cov["missing_hyp"] += 1
            continue
        if not (file_id_consistent(loc.ref_path, loc.file_id)
                and file_id_consistent(loc.hyp_path, loc.file_id)):
            cov["bad_file_id"] += 1
            print(f"[{target}] file-id mismatch, skipping {loc.file_id} "
                  f"(ref={loc.ref_path} hyp={loc.hyp_path})", file=sys.stderr)
            continue
        locs.append(loc)
    cov["scored"] = len(locs)
    return locs, cov


def _score_group(locs: list[DialogLoc], dscore_py: Path) -> dict | None:
    if not locs:
        return None
    res = score_protocol(                       # protocol-locked: collar 0, overlaps scored
        dscore_score_py=dscore_py,
        ref_rttms=[l.ref_path for l in locs],
        sys_rttms=[l.hyp_path for l in locs],
    )
    return {"n_dialogs": len(locs), "der_pct": res.der_pct, "jer_pct": res.jer_pct}


def main() -> int:
    ap = argparse.ArgumentParser(description="Score DER per dataset/set/total (Phase 8).")
    ap.add_argument("--targets", nargs="+", default=["originals", "ALL_ANON"],
                    help="'originals', 'ALL_ANON' (every anon dir), or explicit dir names.")
    ap.add_argument("--processed-root", type=Path, default=REPO / "data" / "processed")
    ap.add_argument("--anon-root", type=Path, default=REPO / "data" / "processed" / "anon")
    ap.add_argument("--ref-root", type=Path, default=REPO / "data" / "processed" / "ref_rttm")
    ap.add_argument("--dscore", type=Path, default=REPO / "third_party" / "dscore" / "score.py")
    ap.add_argument("--out-dir", type=Path, default=REPO / "results" / "der")
    ap.add_argument("--allow-missing", action="store_true",
                    help="score anyway if some dialogs lack a ref/hyp RTTM or have a bad "
                         "file-id (default: exit non-zero so partial results aren't mistaken "
                         "for complete).")
    args = ap.parse_args()

    targets: list[str] = []
    for t in args.targets:
        if t == "ALL_ANON":
            targets += _discover_anon_targets(args.anon_root)
        else:
            targets.append(t)
    if not targets:
        print("no targets to score", file=sys.stderr)
        return 2

    rows: list[dict] = []
    coverage: list[dict] = []
    incomplete = False
    for target in targets:
        locs, cov = _collect(target, args.processed_root, args.anon_root, args.ref_root)
        coverage.append({"target": target, **cov})
        gaps = cov["missing_ref"] + cov["missing_hyp"] + cov["bad_file_id"] + cov["bad_path"]
        if gaps:
            incomplete = True
            print(f"[{target}] coverage: {cov['scored']}/{cov['expected']} scored, "
                  f"{cov['missing_ref']} missing-ref, {cov['missing_hyp']} missing-hyp, "
                  f"{cov['bad_file_id']} bad-file-id, {cov['bad_path']} bad-path", file=sys.stderr)
        if not locs:
            print(f"[{target}] nothing to score (no paired RTTMs)", file=sys.stderr)
            continue

        # Group at four scopes. Each group is scored with its own dscore call so the DER
        # is time-weighted over exactly that group.
        buckets: dict[tuple, list[DialogLoc]] = defaultdict(list)
        sets: dict[tuple, list[DialogLoc]] = defaultdict(list)
        datasets: dict[str, list[DialogLoc]] = defaultdict(list)
        for l in locs:
            buckets[(l.dataset, l.set_name, l.overlap, l.snr)].append(l)
            sets[(l.dataset, l.set_name)].append(l)
            datasets[l.dataset].append(l)

        def _emit(scope: str, key: dict, group: list[DialogLoc]) -> None:
            r = _score_group(group, args.dscore)
            if r:
                rows.append({"target": target, "scope": scope, **key, **r})

        for (ds, st, ov, sn), g in sorted(buckets.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
            _emit("bucket", {"dataset": ds, "set": st, "overlap": ov, "snr": sn}, g)
        for (ds, st), g in sorted(sets.items()):
            _emit("set", {"dataset": ds, "set": st, "overlap": None, "snr": None}, g)
        for ds, g in sorted(datasets.items()):
            _emit("dataset", {"dataset": ds, "set": None, "overlap": None, "snr": None}, g)
        _emit("total", {"dataset": None, "set": None, "overlap": None, "snr": None}, locs)
        print(f"[{target}] scored {len(locs)} dialogs across "
              f"{len(buckets)} buckets / {len(sets)} sets / {len(datasets)} datasets + total")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Persist coverage alongside results so partial runs can't be
    # mistaken for complete after logs are gone.
    (args.out_dir / "der_results.json").write_text(
        json.dumps({"results": rows, "coverage": coverage}, indent=2))
    cols = ["target", "scope", "dataset", "set", "overlap", "snr", "n_dialogs", "der_pct", "jer_pct"]
    with (args.out_dir / "der_results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c) for c in cols})
    (args.out_dir / "der_coverage.csv").open("w").write(
        "target,expected,scored,missing_ref,missing_hyp,bad_file_id,bad_path\n"
        + "\n".join(f"{c['target']},{c['expected']},{c['scored']},{c['missing_ref']},"
                    f"{c['missing_hyp']},{c['bad_file_id']},{c.get('bad_path', 0)}" for c in coverage) + "\n")
    print(f"\nwrote {args.out_dir}/der_results.{{json,csv}} ({len(rows)} rows) + der_coverage.csv")
    if incomplete and not args.allow_missing:
        print("incomplete coverage (missing/bad RTTMs); re-run after fixing or pass "
              "--allow-missing to accept partial results", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
