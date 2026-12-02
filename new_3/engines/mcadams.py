"""McAdams DSP anonymizer (VPC-2026 mcadams module), self-contained.

Pure signal processing — no model, CPU-only. Shifts the angles of the LPC
poles by the McAdams coefficient, which warps the vocal-tract formants and
therefore the speaker identity, while leaving linguistic content/pitch intact.

The core `anonym_v2` is transcribed verbatim from
  Voice-Privacy-Challenge-2026/anonymization/modules/mcadams/
  anonymise_dir_mcadams_rand_seed.py
with one change: the original calls the private `librosa.core.spectrum.__overlap_add`,
which is not part of librosa's public API and breaks across versions. We replace
it with an explicit, mathematically-identical overlap-add (`_overlap_add`).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import librosa
import numpy as np
import scipy.signal
import soundfile as sf

# VPC defaults.
MC_COEFF_MIN = 0.5
MC_COEFF_MAX = 0.9
LP_ORDER = 20
WIN_MS = 20
SHIFT_MS = 10
# The official VPC pipeline runs McAdams on 16 kHz audio and lp_order=20 is tuned
# for it. Our dialogs are 24 kHz, so we resample to 16 kHz for the (verbatim)
# anonym_v2 call and back — matching the official operating point, not the code.
PROC_SR = 16000


def _overlap_add(out: np.ndarray, frames_T: np.ndarray, shift: int) -> None:
    """In-place overlap-add. `frames_T` is (winlen, nframe); frame i starts at i*shift."""
    winlen, nframe = frames_T.shape
    for i in range(nframe):
        start = i * shift
        end = start + winlen
        if end > out.shape[0]:
            end = out.shape[0]
        out[start:end] += frames_T[: end - start, i]


def anonym_v2(freq, samples, winLengthinms=WIN_MS, shiftLengthinms=SHIFT_MS,
              lp_order=LP_ORDER, mcadams=0.8):
    """McAdams anonymization of a single waveform. Verbatim VPC math."""
    eps = np.finfo(np.float32).eps
    samples = samples + eps

    winlen = np.floor(winLengthinms * 0.001 * freq).astype(int)
    shift = np.floor(shiftLengthinms * 0.001 * freq).astype(int)
    length_sig = len(samples)

    wPR = np.hanning(winlen)
    K = np.sum(wPR) / shift
    win = np.sqrt(wPR / K)

    frames = librosa.util.frame(samples, frame_length=winlen, hop_length=shift).T
    windowed_frames = frames * win
    nframe = windowed_frames.shape[0]

    lpc_coefs = librosa.core.lpc(windowed_frames + eps, order=lp_order, axis=1)
    ar_poles = np.array([scipy.signal.tf2zpk(np.array([1]), x)[1] for x in lpc_coefs])

    def _mcadam_angle(poles, mcadams):
        old_angles = np.angle(poles)
        new_angles = np.zeros_like(old_angles) + old_angles
        real_idx = ~np.isreal(poles)
        neg_idx = np.bitwise_and(real_idx, old_angles < 0.0)
        pos_idx = np.bitwise_and(real_idx, old_angles > 0.0)
        new_angles[neg_idx] = -((-np.angle(poles[neg_idx])) ** mcadams)
        new_angles[pos_idx] = np.angle(poles[pos_idx]) ** mcadams
        return new_angles

    def _new_poles(old_poles, new_angles):
        return np.abs(old_poles) * np.exp(1j * new_angles)

    def _lpc_ana_syn(old_lpc_coef, new_lpc_coef, data):
        res = scipy.signal.lfilter(old_lpc_coef, np.array(1), data)
        return scipy.signal.lfilter(np.array([1]), new_lpc_coef, res)

    pole_new_angles = _mcadam_angle(ar_poles, mcadams)
    poles_new = _new_poles(ar_poles, pole_new_angles)

    # Numerical-stability guard (NOT in upstream): on near-silent frames the LPC
    # fit is degenerate (poles land far outside the unit circle, |z| up to ~1e4),
    # so the synthesis filter 1/A(z) diverges -> inf / loud buzz. Upstream never
    # hit this because VPC uses trimmed clean 16 kHz speech; our dialogs have many
    # silent frames. For exactly those degenerate frames (any |pole| >= 1) we pass
    # the original windowed frame through unchanged; all valid frames get the
    # verbatim McAdams synthesis below. Typically ~6-9% of frames are passed through.
    recon_frames = []
    for x in np.arange(nframe):
        if np.any(np.abs(ar_poles[x]) >= 1.0):
            recon_frames.append(windowed_frames[x])
        else:
            recon_frames.append(
                _lpc_ana_syn(lpc_coefs[x], np.real(np.poly(poles_new[x])), windowed_frames[x])
            )
    recon_frames = np.stack(recon_frames, axis=0) * win

    anonymized_data = np.zeros_like(samples)
    _overlap_add(anonymized_data, recon_frames.T, shift)
    return anonymized_data


def coeff_from_seed(seed: str, lo: float = MC_COEFF_MIN, hi: float = MC_COEFF_MAX) -> float:
    """Deterministic McAdams coefficient in [lo, hi) from the pipeline seed.

    Same *spirit* as VPC's `rand_seed` flavor (per-utterance coefficient drawn
    uniformly from [mc_coeff_min, mc_coeff_max]=[0.5,0.9]), but NOT bit-identical:
    upstream draws all N coeffs from one global RNG seeded by a fixed constant
    (`np.random.default_rng(hash('VPC2024')).uniform(min,max,N)`), whose values
    depend on utterance ordering. We instead key the coefficient to the per-stream
    seed (dialog::variant::speaker), so it is reproducible regardless of shard /
    process order — the right choice for our sharded pipeline. Range and
    per-utterance variation match; the exact coefficient values do not.
    """
    h = hashlib.md5(str(seed).encode()).hexdigest()
    frac = int(h[:8], 16) / 0xFFFFFFFF
    return lo + (hi - lo) * frac


def anonymize_file(in_wav: Path | str, out_wav: Path | str, *, seed: str,
                   lp_order: int = LP_ORDER) -> None:
    """Read a mono wav, McAdams-anonymize it, write at the same sample rate."""
    audio, sr = sf.read(str(in_wav))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    # Resample to the official 16 kHz operating point; anonym_v2 itself is verbatim.
    proc = librosa.resample(audio, orig_sr=sr, target_sr=PROC_SR) if sr != PROC_SR else audio
    coeff = coeff_from_seed(seed)
    out = anonym_v2(PROC_SR, proc, lp_order=lp_order, mcadams=coeff)
    out = np.nan_to_num(out).astype(np.float32)
    if sr != PROC_SR:
        out = librosa.resample(out, orig_sr=PROC_SR, target_sr=sr)
    # Official VPC output handling: peak-normalize (samples / max(abs)).
    peak = float(np.max(np.abs(out)))
    if peak > 0:
        out = (out / peak) * 0.99
    out = out.astype(np.float32)
    Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), out, sr, subtype="PCM_16")
