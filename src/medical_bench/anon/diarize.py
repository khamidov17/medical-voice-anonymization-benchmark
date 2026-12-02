"""Diarization wrappers for Phase 7 predicted anonymization.

Two backends:
  PyannoteDiarizer  — pyannote/speaker-diarization-3.1 (requires HF token)
  AntiDiarDiarizer  — Anti_diar (Silero VAD + CAMPPlus + spectral clustering)
                      Uses exact code from https://github.com/xiaoxiaomiao323/Anti_diar
"""

from __future__ import annotations

import os
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


DEFAULT_DIAR_MODEL = "pyannote/speaker-diarization-3.1"
DEFAULT_ANTI_DIAR_ROOT = Path(os.environ.get("ANTI_DIAR_ROOT", "third_party/anti-diar"))


@dataclass(frozen=True)
class Segment:
    """One diarized speaker segment in seconds."""

    start_s: float
    end_s: float
    label: str

    def __post_init__(self) -> None:
        if self.start_s < 0.0:
            raise ValueError(f"start_s must be >= 0, got {self.start_s}")
        if self.end_s <= self.start_s:
            raise ValueError(f"end_s must be > start_s, got {self.end_s} <= {self.start_s}")
        if not self.label:
            raise ValueError("label must not be empty")

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


def _iter_pyannote_tracks(annotation: Any) -> Iterable[tuple[float, float, str]]:
    """Yield `(start, end, label)` triples from a pyannote Annotation-like object."""
    for item in annotation.itertracks(yield_label=True):
        if len(item) == 3:
            turn, _track, label = item
        elif len(item) == 2:
            turn, label = item
        else:
            raise ValueError(f"unexpected pyannote itertracks item: {item!r}")
        yield float(turn.start), float(turn.end), str(label)


def parse_annotation(annotation: Any) -> list[Segment]:
    """Convert a pyannote Annotation into sorted internal `Segment` objects."""
    segments = [
        Segment(start_s=start, end_s=end, label=label)
        for start, end, label in _iter_pyannote_tracks(annotation)
    ]
    segments.sort(key=lambda s: (s.start_s, s.end_s, s.label))
    if not segments:
        raise ValueError("diarization returned no segments")
    return segments


def write_segments_rttm(path: Path | str, dialog_id: str, segments: list[Segment]) -> None:
    """Write predicted diarization RTTM using PID+UUID partial names."""
    p = Path(path)
    if p.suffix != ".rttm":
        raise ValueError(f"write_segments_rttm expects .rttm path, got {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.stem}.{os.getpid()}.{uuid.uuid4().hex}.partial{p.suffix}")
    with tmp.open("w") as f:
        for s in segments:
            f.write(
                f"SPEAKER {dialog_id} 1 {s.start_s:.3f} {s.duration_s:.3f} "
                f"<NA> <NA> {s.label} <NA> <NA>\n"
            )
    tmp.replace(p)


class PyannoteDiarizer:
    """Lazy pyannote Pipeline wrapper.

    Importing this module never imports pyannote; tests can monkeypatch
    `pyannote.audio.Pipeline.from_pretrained` before constructing the class.
    """

    def __init__(self, model_name: str = DEFAULT_DIAR_MODEL, *, hf_token: str | None = None) -> None:
        self.model_name = model_name
        self.hf_token = hf_token
        self._pipeline: Any | None = None

    def _load(self) -> Any:
        if self._pipeline is None:
            from pyannote.audio import Pipeline

            kwargs: dict[str, Any] = {}
            token = self.hf_token or os.environ.get("HF_TOKEN")
            if token:
                kwargs["use_auth_token"] = token
            try:
                self._pipeline = Pipeline.from_pretrained(self.model_name, **kwargs)
            except TypeError:
                if "use_auth_token" not in kwargs:
                    raise
                self._pipeline = Pipeline.from_pretrained(self.model_name, token=kwargs["use_auth_token"])
        return self._pipeline

    def diarize(self, wav_path: Path | str, *, num_speakers: int | None = None) -> list[Segment]:
        # seed torch + numpy + random for
        # deterministic pyannote diarization (matches plan §6).
        try:
            import torch

            torch.manual_seed(0)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(0)
        except Exception:
            pass
        try:
            import numpy as _np

            _np.random.seed(0)
        except Exception:
            pass
        try:
            import random as _random

            _random.seed(0)
        except Exception:
            pass
        kwargs: dict[str, Any] = {}
        if num_speakers is not None:
            kwargs["num_speakers"] = int(num_speakers)
        annotation = self._load()(str(wav_path), **kwargs)
        return parse_annotation(annotation)

    def __call__(self, wav_path: Path | str, *, num_speakers: int | None = None) -> list[Segment]:
        return self.diarize(wav_path, num_speakers=num_speakers)


class AntiDiarDiarizer:
    """Anti_diar diarization: Silero VAD + CAMPPlus embeddings + spectral clustering.

    Uses exact code from https://github.com/xiaoxiaomiao323/Anti_diar.
    Requires anti_diar_root with:
      modules/speaker_encoder_cam.py
      pretrained_models/cam-vox2.model

    Silero VAD is loaded via the silero-vad pip package (already in cloned-anon venv).
    """

    def __init__(
        self,
        anti_diar_root: Path | str = DEFAULT_ANTI_DIAR_ROOT,
        *,
        model_path: Path | str | None = None,
        vad_threshold: float = 0.18,
        min_duration: float = 0.255,
        window_secs: float = 1.5,
        period_secs: float = 0.75,
        batch_size: int = 96,
        p: float = 0.01,
        min_num_spks: int = 2,
        max_num_spks: int = 10,
    ) -> None:
        self.anti_diar_root = Path(anti_diar_root)
        self.model_path = Path(model_path) if model_path else (
            self.anti_diar_root / "pretrained_models" / "cam-vox2.model"
        )
        self.vad_threshold = vad_threshold
        self.min_duration = min_duration
        self.window_secs = window_secs
        self.period_secs = period_secs
        self.batch_size = batch_size
        self.p = p
        self.min_num_spks = min_num_spks
        self.max_num_spks = max_num_spks
        self._vad_model: Any = None
        self._cam_model: Any = None

    def _load_vad(self) -> Any:
        if self._vad_model is None:
            from silero_vad import load_silero_vad
            self._vad_model = load_silero_vad()
        return self._vad_model

    def _load_cam(self) -> Any:
        if self._cam_model is None:
            import torch
            modules_dir = str(self.anti_diar_root / "modules")
            if modules_dir not in sys.path:
                sys.path.insert(0, modules_dir)
            from speaker_encoder_cam import CAMPPlus
            model = CAMPPlus()
            if torch.cuda.is_available():
                model = model.cuda()
            model.eval()
            state = torch.load(str(self.model_path), map_location="cuda" if torch.cuda.is_available() else "cpu")
            self_state = model.state_dict()
            for name, param in state.items():
                key = name.replace("speaker_encoder.", "") if name not in self_state else name
                if key in self_state:
                    self_state[key].copy_(param)
            for param in model.parameters():
                param.requires_grad = False
            self._cam_model = model
        return self._cam_model

    def _vad(self, wav_path: Path, sampling_rate: int = 16000) -> list[tuple[float, float]]:
        """Run Silero VAD, return list of (start_s, end_s) speech segments."""
        import torch
        import torchaudio
        from silero_vad import get_speech_timestamps

        vad_model = self._load_vad()
        wav, sr = torchaudio.load(str(wav_path))
        if sr != sampling_rate:
            wav = torchaudio.functional.resample(wav, sr, sampling_rate)
        wav = wav.mean(dim=0)  # mono
        timestamps = get_speech_timestamps(wav, vad_model, sampling_rate=sampling_rate,
                                           threshold=self.vad_threshold)
        segments = []
        for ts in timestamps:
            begin = ts["start"] / sampling_rate
            end = ts["end"] / sampling_rate
            if end - begin >= self.min_duration:
                segments.append((begin, end))
        return segments

    def _embeddings(self, wav_path: Path, vad_segs: list[tuple[float, float]],
                    sampling_rate: int = 16000) -> tuple[list[str], Any]:
        """Extract CAMPPlus embeddings for VAD segments via sliding window."""
        import torch
        import torchaudio
        import numpy as np

        model = self._load_cam()
        window_fs = int(self.window_secs * sampling_rate)
        period_fs = int(self.period_secs * sampling_rate)

        signal, sr = torchaudio.load(str(wav_path), channels_first=False)
        if sr != sampling_rate:
            signal = torchaudio.functional.resample(signal.T, sr, sampling_rate).T
        signal = signal[:, 0] if signal.shape[1] > 1 else signal[:, 0]

        def repeat_to_fill(x, target_len):
            num = (target_len + len(x) - 1) // len(x)
            return x.repeat(num)[:target_len]

        subseg_names: list[str] = []
        subseg_signals: list[torch.Tensor] = []
        utt = wav_path.stem

        for (begin, end) in vad_segs:
            seg_begin = int(begin * sampling_rate)
            seg_end = int(end * sampling_rate)
            seg = signal[seg_begin:seg_end + 1]
            seg_len = seg_end - seg_begin

            if seg_len <= window_fs:
                name = f"{utt}-{int(begin*1000):08d}-{int(end*1000):08d}-00000000-{int(seg_len/sampling_rate*1000/10):08d}"
                subseg_names.append(name)
                subseg_signals.append(repeat_to_fill(seg, window_fs))
            else:
                max_begin = seg_len - window_fs + period_fs
                for sb in range(0, max_begin, period_fs):
                    se = min(sb + window_fs, seg_len)
                    name = (f"{utt}-{int(begin*1000):08d}-{int(end*1000):08d}"
                            f"-{int(sb/sampling_rate*1000/10):08d}-{int(se/sampling_rate*1000/10):08d}")
                    subseg_names.append(name)
                    subseg_signals.append(repeat_to_fill(seg[sb:se + 1], window_fs))

        if not subseg_names:
            return [], None

        wavs = torch.stack(subseg_signals)  # (N, window_fs)
        all_embs = []
        for i in range(0, wavs.shape[0], self.batch_size):
            batch = wavs[i:i + self.batch_size]
            if torch.cuda.is_available():
                batch = batch.cuda()
            with torch.no_grad():
                emb = model(batch)
            all_embs.append(emb.cpu().numpy())
        import numpy as np
        return subseg_names, np.vstack(all_embs)

    def _cluster(self, embeddings: Any) -> list[int]:
        """Spectral clustering on cosine similarity matrix."""
        import numpy as np
        import scipy.linalg
        from sklearn.cluster._kmeans import k_means

        if len(embeddings) <= 2:
            return [0] * len(embeddings)

        M = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        sim = 0.5 * (1.0 + np.dot(M, M.T))

        # Prune
        m = sim.shape[0]
        n = max(m - 10, 2) if m < 1000 else int((1.0 - self.p) * m)
        for i in range(m):
            idxs = np.argsort(sim[i])
            sim[i, idxs[:n]] = 0.0
            sim[i, idxs[n:]] = 1.0
        sim = 0.5 * (sim + sim.T)

        # Laplacian
        sim[np.diag_indices(m)] = 0.0
        D = np.diag(np.sum(np.abs(sim), axis=1))
        L = D - sim

        # Spectral
        evals, evecs = scipy.linalg.eigh(L)
        num_spks = int(np.argmax(np.diff(evals[:self.max_num_spks + 1])) + 1)
        num_spks = max(num_spks, self.min_num_spks)
        spec_embs = evecs[:, :num_spks]

        _, labels, _ = k_means(spec_embs, num_spks, random_state=None, n_init=10)
        return labels.tolist()

    def _labels_to_segments(self, subseg_names: list[str], labels: list[int],
                             frame_shift: int = 10) -> list[Segment]:
        """Convert subseg cluster labels to merged Segment objects (same logic as make_rttm.py)."""
        from collections import OrderedDict

        utt_to_subseg: dict[str, list[tuple[float, float, str]]] = OrderedDict()
        for name, lbl in zip(subseg_names, labels):
            parts = name.split("-")
            utt = parts[0]
            begin_ms = int(parts[1])
            begin_frames = int(parts[3])
            end_frames = int(parts[4])
            begin = (begin_ms + begin_frames * frame_shift) / 1000.0
            end = (begin_ms + end_frames * frame_shift) / 1000.0
            label_str = f"speaker{int(lbl) + 1}"
            if utt not in utt_to_subseg:
                utt_to_subseg[utt] = []
            utt_to_subseg[utt].append((begin, end, label_str))

        merged: list[tuple[float, float, str]] = []
        for segs in utt_to_subseg.values():
            if not segs:
                continue
            begin, end, label = segs[0]
            e = end
            for (b, e, la) in segs[1:]:
                if b <= end and la == label:
                    end = e
                elif b > end:
                    merged.append((begin, end, label))
                    begin, end, label = b, e, la
                else:
                    pivot = (b + end) / 2.0
                    merged.append((begin, pivot, label))
                    begin, end, label = pivot, e, la
            merged.append((begin, e, label))

        result: list[Segment] = []
        for (begin, end, label) in merged:
            if end > begin:
                result.append(Segment(start_s=begin, end_s=end, label=label))
        result.sort(key=lambda s: (s.start_s, s.end_s))
        return result

    def diarize(self, wav_path: Path | str, *, num_speakers: int | None = None) -> list[Segment]:
        wav = Path(wav_path)
        vad_segs = self._vad(wav)
        if not vad_segs:
            raise ValueError(f"Anti_diar VAD found no speech in {wav}")
        subseg_names, embeddings = self._embeddings(wav, vad_segs)
        if not subseg_names or embeddings is None:
            raise ValueError(f"Anti_diar embedding extraction failed for {wav}")
        labels = self._cluster(embeddings)
        segments = self._labels_to_segments(subseg_names, labels)
        if not segments:
            raise ValueError(f"Anti_diar produced no segments for {wav}")
        return segments

    def __call__(self, wav_path: Path | str, *, num_speakers: int | None = None) -> list[Segment]:
        return self.diarize(wav_path, num_speakers=num_speakers)
