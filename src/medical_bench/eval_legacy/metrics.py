"""
Per-pair metrics for an (original, anonymized) audio pair.

Reuses the EXACT modules that MSA uses:
  * speechbrain/spkrec-ecapa-voxceleb  (same classifier as MSA/eval/eval/asv/compute_em.py)
  * facebook/wav2vec2-*                (same family as MSA/eval/eval/asr/predict.py)
  * speechbrain.utils.edit_distance    (what MSA/eval/eval/asr/compute_wer.py uses)

Heavy models are lazy-loaded once per process.
"""

from __future__ import annotations
import logging
import os
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

warnings.filterwarnings("ignore")
logging.getLogger("speechbrain").setLevel(logging.ERROR)

_ASR_MODEL_NAME = os.environ.get("EVAL_ASR_MODEL", "facebook/wav2vec2-base-960h")
_ASV_MODEL_NAME = "speechbrain/spkrec-ecapa-voxceleb"
_MOS_DIR = Path(__file__).resolve().parent / "mos" / "mos-finetune-ssl"
_models: dict[str, object] = {}


def _load_audio_16k_mono(path: str) -> tuple[np.ndarray, int]:
    """Return (mono_float32, 16000). Resamples with librosa if needed."""
    import librosa
    audio, sr = sf.read(path, always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    if sr != 16000:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        sr = 16000
    return audio, sr


# ---------- backends (lazy) ----------

def _asv():
    if "asv" not in _models:
        from speechbrain.inference.speaker import EncoderClassifier
        _models["asv"] = EncoderClassifier.from_hparams(
            source=_ASV_MODEL_NAME,
            savedir=str(Path.home() / ".cache" / "speechbrain" / "spkrec-ecapa"),
            run_opts={"device": "cpu"},
        )
    return _models["asv"]


def _pmos():
    """Load MSA's exact SSL-MOS stack once. Uses MosPredictor from
    mos-finetune-ssl/mos_fairseq.py with facebook's wav2vec_small.pt and the
    ckpt_w2vsmall checkpoint from the MSA release."""
    if "pmos" in _models:
        return _models["pmos"]
    import sys
    ssl_path = _MOS_DIR / "fairseq" / "wav2vec_small.pt"
    ckpt_path = _MOS_DIR / "pretrained" / "ckpt_w2vsmall"
    if not ssl_path.exists() or not ckpt_path.exists():
        raise FileNotFoundError(f"PMOS weights missing. Expected {ssl_path} and {ckpt_path}.")
    # make fairseq accept the old checkpoint + map to CPU
    _orig = torch.load
    def _patched(*a, **k):
        k.setdefault("weights_only", False)
        k.setdefault("map_location", "cpu")
        return _orig(*a, **k)
    torch.load = _patched
    try:
        import fairseq
        sys.path.insert(0, str(_MOS_DIR))
        from mos_fairseq import MosPredictor
        model, _, _ = fairseq.checkpoint_utils.load_model_ensemble_and_task([str(ssl_path)])
        ssl = model[0]; ssl.remove_pretraining_modules()
        net = MosPredictor(ssl, 768).eval()
        net.load_state_dict(torch.load(str(ckpt_path)))
    finally:
        torch.load = _orig
    _models["pmos"] = net
    return net


def pmos_score(audio: np.ndarray) -> float:
    net = _pmos()
    wav = torch.from_numpy(audio).float().unsqueeze(0).unsqueeze(1)  # [1,1,T]
    with torch.no_grad():
        return float(net(wav).item())


def _asr():
    if "asr" not in _models:
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        proc = Wav2Vec2Processor.from_pretrained(_ASR_MODEL_NAME)
        model = Wav2Vec2ForCTC.from_pretrained(_ASR_MODEL_NAME).eval()
        _models["asr"] = (proc, model)
    return _models["asr"]


# ---------- individual metrics ----------

def basic_stats(audio: np.ndarray, sr: int) -> dict:
    rms = float(np.sqrt(np.mean(audio ** 2) + 1e-12))
    dbfs = 20 * np.log10(rms + 1e-12)
    peak = float(np.max(np.abs(audio)) + 1e-12)
    return {
        "duration_s": round(len(audio) / sr, 3),
        "samples": int(len(audio)),
        "sample_rate": int(sr),
        "rms": round(rms, 5),
        "rms_dbfs": round(dbfs, 2),
        "peak": round(peak, 5),
    }


def f0_stats(audio: np.ndarray, sr: int) -> dict:
    import librosa
    # pyin on 16k, voice band 65-400 Hz
    try:
        f0, _, _ = librosa.pyin(audio, fmin=65, fmax=400, sr=sr)
    except Exception as e:  # pragma: no cover
        return {"error": str(e)}
    voiced = f0[~np.isnan(f0)]
    if voiced.size == 0:
        return {"mean_hz": None, "std_hz": None, "voiced_frac": 0.0}
    return {
        "mean_hz": round(float(np.mean(voiced)), 2),
        "std_hz": round(float(np.std(voiced)), 2),
        "voiced_frac": round(float(voiced.size / f0.size), 3),
    }


def transcribe(audio: np.ndarray, sr: int) -> str:
    proc, model = _asr()
    assert sr == 16000
    with torch.no_grad():
        inputs = proc(audio, sampling_rate=16000, return_tensors="pt", padding=True)
        logits = model(inputs.input_values).logits
        ids = torch.argmax(logits, dim=-1)
        text = proc.batch_decode(ids)[0]
    return text.strip()


def wer_from_texts(ref: str, hyp: str) -> dict:
    """Use the same speechbrain edit-distance helpers MSA's compute_wer.py uses."""
    from speechbrain.utils import edit_distance
    ref_tok = ref.split()
    hyp_tok = hyp.split()
    # MSA calls wer_details_by_utterance on dicts {uttid: list[tokens]}
    details = edit_distance.wer_details_by_utterance(
        ref_dict={"u": ref_tok},
        hyp_dict={"u": hyp_tok},
        compute_alignments=False,
        scoring_mode="present",
    )
    d = details[0]
    return {
        "ref": ref,
        "hyp": hyp,
        "wer_pct": round(float(d["WER"]), 2),
        "num_edits": int(d["num_edits"]),
        "num_ref_tokens": int(d["num_ref_tokens"]),
        "insertions": int(d["insertions"]),
        "deletions": int(d["deletions"]),
        "substitutions": int(d["substitutions"]),
    }


def embedding(audio: np.ndarray) -> np.ndarray:
    classifier = _asv()
    sig = torch.from_numpy(audio).float().unsqueeze(0)
    with torch.no_grad():
        emb = classifier.encode_batch(wavs=sig).squeeze(0).squeeze(0)
    return emb.cpu().numpy()


def cosine_similarity(e1: np.ndarray, e2: np.ndarray) -> float:
    n1 = e1 / (np.linalg.norm(e1) + 1e-12)
    n2 = e2 / (np.linalg.norm(e2) + 1e-12)
    return float(np.dot(n1, n2))


def pesq_stoi(orig: np.ndarray, anon: np.ndarray, sr: int) -> dict:
    """Both metrics need equal-length mono signals >= 16 kHz. We truncate to the
    shorter of the two — results only make sense when anonymization preserves
    alignment (e.g. resynthesis pipelines)."""
    from pesq import pesq as pesq_fn, PesqError
    from pystoi import stoi as stoi_fn
    n = min(len(orig), len(anon))
    a = orig[:n].astype(np.float32)
    b = anon[:n].astype(np.float32)
    out = {"trimmed_to_samples": int(n), "trimmed_to_seconds": round(n / sr, 3)}
    try:
        out["pesq_wb"] = round(float(pesq_fn(sr, a, b, "wb")), 3)
    except (PesqError, Exception) as e:
        out["pesq_wb"] = None
        out["pesq_error"] = str(e)
    try:
        out["stoi"] = round(float(stoi_fn(a, b, sr, extended=False)), 4)
        out["estoi"] = round(float(stoi_fn(a, b, sr, extended=True)), 4)
    except Exception as e:
        out["stoi"] = None
        out["stoi_error"] = str(e)
    return out


# ---------- top-level runner ----------

@dataclass
class Selection:
    basic: bool = True
    f0: bool = True
    wer: bool = True
    cosine: bool = True
    pesq_stoi: bool = True
    pmos: bool = True


def run_pair(orig_path: str, anon_path: str, sel: Selection | None = None) -> dict:
    sel = sel or Selection()
    orig, sr = _load_audio_16k_mono(orig_path)
    anon, _  = _load_audio_16k_mono(anon_path)

    report: dict = {"asr_model": _ASR_MODEL_NAME, "asv_model": _ASV_MODEL_NAME}
    if sel.basic:
        report["orig_basic"] = basic_stats(orig, sr)
        report["anon_basic"] = basic_stats(anon, sr)
        report["duration_ratio"] = round(
            report["anon_basic"]["duration_s"] / max(report["orig_basic"]["duration_s"], 1e-6), 3
        )
        report["loudness_delta_db"] = round(
            report["anon_basic"]["rms_dbfs"] - report["orig_basic"]["rms_dbfs"], 2
        )
    if sel.f0:
        report["orig_f0"] = f0_stats(orig, sr)
        report["anon_f0"] = f0_stats(anon, sr)
        if report["orig_f0"].get("mean_hz") and report["anon_f0"].get("mean_hz"):
            report["f0_mean_delta_hz"] = round(
                report["anon_f0"]["mean_hz"] - report["orig_f0"]["mean_hz"], 2
            )
    if sel.cosine:
        try:
            e1 = embedding(orig)
            e2 = embedding(anon)
            cs = cosine_similarity(e1, e2)
            report["cosine_similarity"] = round(cs, 4)
            report["cosine_distance"] = round(1 - cs, 4)
        except Exception as e:
            report["cosine_error"] = f"{type(e).__name__}: {e}"
    if sel.wer:
        try:
            ref = transcribe(orig, sr)
            hyp = transcribe(anon, sr)
            report["wer"] = wer_from_texts(ref, hyp)
        except Exception as e:
            report["wer_error"] = f"{type(e).__name__}: {e}"
    if sel.pesq_stoi:
        try:
            report["pesq_stoi"] = pesq_stoi(orig, anon, sr)
        except Exception as e:
            report["pesq_stoi_error"] = f"{type(e).__name__}: {e}"
    if sel.pmos:
        try:
            report["pmos_orig"] = round(pmos_score(orig), 3)
            report["pmos_anon"] = round(pmos_score(anon), 3)
            report["pmos_delta"] = round(report["pmos_anon"] - report["pmos_orig"], 3)
        except Exception as e:
            report["pmos_error"] = f"{type(e).__name__}: {e}"

    return report


if __name__ == "__main__":
    import argparse, json
    p = argparse.ArgumentParser()
    p.add_argument("orig")
    p.add_argument("anon")
    args = p.parse_args()
    print(json.dumps(run_pair(args.orig, args.anon), indent=2))
