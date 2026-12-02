"""
MSA-style batch EER / FAR over an (orig/, anon/, meta.tsv) bundle.

Reuses the EXACT functions from MSA/eval/eval/asv/compute_em.py:
  compute_det_curve, compute_eer, compute_far, extract_vector.

Input layout (what the user uploads — as a ZIP or a directory):

    ori/<utt_id>.wav    (or .flac .mp3 .ogg)
    anon/<utt_id>.wav
    meta.tsv            with header columns: id, speaker_id

Process:
  1. For each utt_id with a speaker_id in meta.tsv, compute ECAPA-TDNN
     embedding for the original and the anonymized waveform.
  2. Build positive (same-speaker orig-orig) and negative (different-speaker
     orig-orig) trial scores. Compute EER + threshold from those.
  3. Build (orig, anon) scores and compute FAR at the EER threshold.
  4. Return everything as JSON-ready dict.
"""
from __future__ import annotations
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchaudio
from sklearn.metrics.pairwise import cosine_distances

import sys as _sys  # noqa: E402
_sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from metrics import _asv  # noqa: E402


# ---- exact copies of MSA/eval/eval/asv/compute_em.py helpers ----

def compute_det_curve(target_scores: np.ndarray, nontarget_scores: np.ndarray):
    n_scores = target_scores.size + nontarget_scores.size
    all_scores = np.concatenate((target_scores, nontarget_scores))
    labels = np.concatenate((np.ones(target_scores.size),
                             np.zeros(nontarget_scores.size)))
    indices = np.argsort(all_scores, kind="mergesort")
    labels = labels[indices]
    tar_trial_sums = np.cumsum(labels)
    nontarget_trial_sums = (nontarget_scores.size -
                            (np.arange(1, n_scores + 1) - tar_trial_sums))
    frr = np.concatenate((np.atleast_1d(0), tar_trial_sums / target_scores.size))
    far = np.concatenate((np.atleast_1d(1),
                          nontarget_trial_sums / nontarget_scores.size))
    thresholds = np.concatenate((np.atleast_1d(all_scores[indices[0]] - 0.001),
                                 all_scores[indices]))
    return frr, far, thresholds


def compute_eer(target_scores: np.ndarray, nontarget_scores: np.ndarray):
    frr, far, thr = compute_det_curve(target_scores, nontarget_scores)
    abs_diffs = np.abs(frr - far)
    min_index = np.argmin(abs_diffs)
    eer = np.mean((frr[min_index], far[min_index]))
    return eer, thr[min_index]


def compute_far(scores: np.ndarray, threshold: float) -> float:
    return float(np.sum(scores > threshold) / scores.size)


# ---- pair generation (mirrors compute_em.py::gen_pos_neg) ----

def _gen_pos_neg(meta_path: Path):
    df = pd.read_csv(meta_path, sep="\t", usecols=["id", "speaker_id"])
    df = df[df["speaker_id"].notna()]
    records = list(df.to_records(index=False))
    pos, neg = [], []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            id1, s1 = records[i]
            id2, s2 = records[j]
            (pos if s1 == s2 else neg).append((str(id1), str(id2)))
    return pos, neg


# ---- embedding ----

def _find_audio(dir_path: Path, utt_id: str) -> Path | None:
    for ext in (".wav", ".flac", ".ogg", ".mp3"):
        p = dir_path / f"{utt_id}{ext}"
        if p.is_file():
            return p
    return None


def _embed(audio_path: Path) -> np.ndarray:
    wav, sr = torchaudio.load(str(audio_path))
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
    classifier = _asv()
    with torch.no_grad():
        emb = classifier.encode_batch(wavs=wav).squeeze(0)  # [1,D]
    return emb.cpu().numpy()  # [1,D] — matches MSA's vectorN shape


# ---- top-level ----

def run_msa(bundle_dir: Path, max_pairs: int = 1000) -> dict:
    bundle_dir = Path(bundle_dir)
    ori_dir = bundle_dir / "ori"
    anon_dir = bundle_dir / "anon"
    meta_path = bundle_dir / "meta.tsv"
    for p, name in [(ori_dir, "ori/"), (anon_dir, "anon/"), (meta_path, "meta.tsv")]:
        if not p.exists():
            raise FileNotFoundError(f"bundle missing {name} ({p})")

    pos_pairs, neg_pairs = _gen_pos_neg(meta_path)
    pos_pairs = pos_pairs[:max_pairs]
    neg_pairs = neg_pairs[:max_pairs]

    # cache embeddings per utt for speed
    emb_ori: dict[str, np.ndarray] = {}
    emb_anon: dict[str, np.ndarray] = {}

    def get_ori(uid: str) -> np.ndarray:
        if uid not in emb_ori:
            p = _find_audio(ori_dir, uid)
            if not p:
                raise FileNotFoundError(f"no ori audio for {uid}")
            emb_ori[uid] = _embed(p)
        return emb_ori[uid]

    def get_anon(uid: str) -> np.ndarray:
        if uid not in emb_anon:
            p = _find_audio(anon_dir, uid)
            if not p:
                raise FileNotFoundError(f"no anon audio for {uid}")
            emb_anon[uid] = _embed(p)
        return emb_anon[uid]

    # Flavor A (MSA, compute_em.py):
    #   pos_scores = cosine(orig_A, orig_B) for SAME-speaker pairs
    #   neg_scores = cosine(orig_A, orig_B) for DIFF-speaker pairs
    #   oa_scores  = cosine(orig_A, anon_B) for SAME-speaker pairs  (for FAR)
    # Flavor B (VPC linkability):
    #   oa_pos = oa_scores                              (same-speaker orig-anon)
    #   oa_neg = cosine(orig_A, anon_B) for DIFF speakers
    pos_scores, neg_scores, oa_scores, oa_neg_scores = [], [], [], []

    for id1, id2 in pos_pairs:
        v1 = get_ori(id1); v2 = get_ori(id2); v3 = get_anon(id2)
        pos_scores.append(1 - float(cosine_distances(v1, v2)[0, 0]))
        oa_scores.append(1 - float(cosine_distances(v1, v3)[0, 0]))

    for id1, id2 in neg_pairs:
        v1 = get_ori(id1); v2 = get_ori(id2); v3 = get_anon(id2)
        neg_scores.append(1 - float(cosine_distances(v1, v2)[0, 0]))
        oa_neg_scores.append(1 - float(cosine_distances(v1, v3)[0, 0]))

    pos = np.array(pos_scores)
    neg = np.array(neg_scores)
    oa = np.array(oa_scores)
    oa_neg = np.array(oa_neg_scores)

    if pos.size == 0 or neg.size == 0:
        return {
            "error": "need at least one same-speaker pair and one different-speaker pair",
            "n_pos": int(pos.size), "n_neg": int(neg.size),
        }

    # ----- Flavor A: ASV baseline EER on orig-orig trials -----
    eer, thr = compute_eer(pos, neg)

    # ----- Flavor B: Linkability EER on orig-anon trials (VPC style) -----
    # Positive = (orig, anon) same speaker → oa_scores
    # Negative = (orig, anon) different speaker → oa_neg_scores
    if oa.size and oa_neg.size:
        link_eer, link_thr = compute_eer(oa, oa_neg)
        link_far = compute_far(oa_neg, link_thr)   # diff-spk pairs accepted = leak
        link_frr = 1 - compute_far(oa, link_thr)   # same-spk pairs rejected
    else:
        link_eer = link_thr = link_far = link_frr = None
    # MSA's privacy metric: what fraction of orig-anon pairs would the attacker
    # still accept as "same speaker" at the EER-threshold? That's FAR on OA.
    # FRR is the complement — fraction the attacker rejects (= privacy rate),
    # since every OA pair has ground-truth label "same speaker".
    far_oa = compute_far(oa, thr) if oa.size else None
    frr_oa = (1 - far_oa) if far_oa is not None else None
    # At the EER point on orig-orig pairs FAR == FRR == EER by definition —
    # include them explicitly for clarity in the report.
    far_oo = compute_far(neg, thr)
    frr_oo = 1 - compute_far(pos, thr)  # pos pairs scored above threshold = accepted = not rejected

    def hist(arr: np.ndarray, bins: int = 30):
        if arr.size == 0:
            return {"edges": [], "counts": []}
        cnt, edges = np.histogram(arr, bins=bins, range=(-0.2, 1.0), density=False)
        return {"edges": edges.tolist(), "counts": cnt.tolist()}

    return {
        # ---- Flavor A: ASV baseline (orig-orig only) ----
        "eer_pct": round(float(eer) * 100, 3),
        "eer_threshold": round(float(thr), 4),
        "far_pct": round(float(far_oa) * 100, 3) if far_oa is not None else None,
        "far_oa_pct": round(float(far_oa) * 100, 3) if far_oa is not None else None,
        "frr_oa_pct": round(float(frr_oa) * 100, 3) if frr_oa is not None else None,
        "far_oo_pct": round(float(far_oo) * 100, 3),
        "frr_oo_pct": round(float(frr_oo) * 100, 3),
        # ---- Flavor B: VPC linkability EER (orig-anon trials) ----
        "link_eer_pct": round(float(link_eer) * 100, 3) if link_eer is not None else None,
        "link_threshold": round(float(link_thr), 4) if link_thr is not None else None,
        "link_far_pct": round(float(link_far) * 100, 3) if link_far is not None else None,
        "link_frr_pct": round(float(link_frr) * 100, 3) if link_frr is not None else None,
        # ---- trial counts / histograms ----
        "n_pos": int(pos.size),
        "n_neg": int(neg.size),
        "n_oa": int(oa.size),
        "n_oa_neg": int(oa_neg.size),
        "pos_hist": hist(pos),
        "neg_hist": hist(neg),
        "oa_hist": hist(oa),
        "oa_neg_hist": hist(oa_neg),
        "pos_mean": round(float(pos.mean()), 4),
        "neg_mean": round(float(neg.mean()), 4),
        "oa_mean": round(float(oa.mean()), 4) if oa.size else None,
        "oa_neg_mean": round(float(oa_neg.mean()), 4) if oa_neg.size else None,
    }
