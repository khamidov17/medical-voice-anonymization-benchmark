"""Pure-numpy EER math extracted from legacy `eval_legacy/asv/compute_em.py`.

The legacy module imports torch + speechbrain + matplotlib AT MODULE LOAD and
also constructs an `EncoderClassifier` (downloads weights) — none of which is
needed for the DET-curve math. To keep the canonical algorithm but stay
test-friendly, we extract just `compute_det_curve` / `compute_eer` /
`compute_far` here. The implementations are byte-identical to the prior
project's MSA reference (see `eval_legacy/asv/compute_em.py:31-108`).
"""

from __future__ import annotations

import numpy as np


def compute_det_curve(target_scores, nontarget_scores):
    """frr, far, thresholds from target / non-target similarity scores."""
    n_scores = target_scores.size + nontarget_scores.size
    all_scores = np.concatenate((target_scores, nontarget_scores))
    labels = np.concatenate((np.ones(target_scores.size),
                             np.zeros(nontarget_scores.size)))
    indices = np.argsort(all_scores, kind='mergesort')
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


def compute_eer(target_scores, nontarget_scores):
    """Canonical MSA EER: pick the FRR/FAR intersection on the DET curve."""
    frr, far, thr = compute_det_curve(target_scores, nontarget_scores)
    abs_diffs = np.abs(frr - far)
    min_index = int(np.argmin(abs_diffs))
    eer = float(np.mean((frr[min_index], far[min_index])))
    return eer, float(thr[min_index])


def compute_far(scores, threshold):
    """Compute false-acceptance rate at the given threshold."""
    scores = np.asarray(scores)
    if scores.size == 0:
        return 0.0
    return float(np.sum(scores >= threshold) / scores.size)
