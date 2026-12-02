"""UAR calibration: deterministic Set C sampling and AVD-to-class fitting."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

CALIBRATION_VERSION = "phase8-uar-cal-rev1"
NON_NEUTRAL_CLASSES = ["angry", "sad", "happy", "fearful", "surprised"]
ALL_CLASSES = ["neutral", *NON_NEUTRAL_CLASSES]


def md5_order_key(value: str) -> str:
    return hashlib.md5(value.encode()).hexdigest()


@dataclass(frozen=True)
class CalibrationExample:
    dialog_id: str
    turn_index: int
    requested_emotion: str
    wav_path: Path


def is_calibration_eligible(turn: dict[str, Any]) -> bool:
    requested = str(turn.get("requested_emotion", ""))
    return (
        requested != "neutral"
        and turn.get("fallback") is False
        and str(turn.get("realized_emotion", "")) == requested
    )


def sample_calibration_examples(
    manifests: list[dict[str, Any]],
    *,
    per_class: int = 40,
    minimum_per_class: int = 10,
    repo_root: Path | None = None,
) -> list[CalibrationExample]:
    """Sample up to 200 realized non-neutral Set C turns, stratified by class."""
    repo_root = repo_root or Path(".")
    by_class: dict[str, list[CalibrationExample]] = {label: [] for label in NON_NEUTRAL_CLASSES}
    for manifest in manifests:
        dialog_id = str(manifest["dialog_id"])
        for turn in manifest.get("turns", []):
            if not is_calibration_eligible(turn):
                continue
            label = str(turn["requested_emotion"])
            if label not in by_class:
                continue
            wav_path = Path(str(turn["wav_path"]))
            if not wav_path.is_absolute():
                wav_path = repo_root / wav_path
            by_class[label].append(
                CalibrationExample(
                    dialog_id=dialog_id,
                    turn_index=int(turn["index"]),
                    requested_emotion=label,
                    wav_path=wav_path,
                )
            )

    selected: list[CalibrationExample] = []
    for label in NON_NEUTRAL_CLASSES:
        ordered = sorted(
            by_class[label],
            key=lambda ex: md5_order_key(f"{ex.dialog_id}:{ex.turn_index}:{label}"),
        )
        if len(ordered) < minimum_per_class:
            raise ValueError(
                f"not enough calibration examples for {label}: "
                f"{len(ordered)} < {minimum_per_class}"
            )
        selected.extend(ordered[:per_class])
    return selected


class AVDLogisticCalibrator:
    """Small JSON-serializable AVD -> emotion classifier wrapper."""

    def __init__(
        self,
        *,
        labels: list[str] | None = None,
        model_type: str = "nearest_centroid",
        centroids: dict[str, list[float]] | None = None,
        sklearn_payload: str | None = None,
    ) -> None:
        self.labels = labels or list(ALL_CLASSES)
        self.model_type = model_type
        self.centroids = centroids or {}
        self.sklearn_payload = sklearn_payload
        self._sklearn_model: Any | None = None
        if sklearn_payload:
            self._sklearn_model = self._loads_sklearn(sklearn_payload)

    @staticmethod
    def _dumps_sklearn(model: Any) -> str:
        import base64
        import pickle

        return base64.b64encode(pickle.dumps(model)).decode("ascii")

    @staticmethod
    def _loads_sklearn(payload: str) -> Any:
        import base64
        import pickle

        return pickle.loads(base64.b64decode(payload.encode("ascii")))

    @classmethod
    def fit(cls, avd_vectors: list[list[float]], labels: list[str]) -> "AVDLogisticCalibrator":
        if len(avd_vectors) != len(labels):
            raise ValueError("avd_vectors and labels length mismatch")
        x = np.asarray(avd_vectors, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 3:
            raise ValueError(f"AVD vectors must be shape (n, 3), got {x.shape}")

        try:
            from sklearn.linear_model import LogisticRegression

            model = LogisticRegression(random_state=0, max_iter=1000, multi_class="auto")
            model.fit(x, labels)
            return cls(
                labels=sorted(set(labels)),
                model_type="sklearn_logistic_regression",
                sklearn_payload=cls._dumps_sklearn(model),
            )
        except ModuleNotFoundError:
            centroids: dict[str, list[float]] = {}
            for label in sorted(set(labels)):
                centroids[label] = np.mean(x[[i for i, y in enumerate(labels) if y == label]], axis=0).tolist()
            return cls(labels=sorted(set(labels)), model_type="nearest_centroid", centroids=centroids)

    def predict_one(self, avd: list[float] | tuple[float, float, float] | np.ndarray) -> str:
        x = np.asarray(avd, dtype=np.float64).reshape(1, -1)
        if x.shape[1] != 3:
            raise ValueError(f"AVD vector must have 3 values, got {x.shape[1]}")
        if self._sklearn_model is not None:
            return str(self._sklearn_model.predict(x)[0])
        if not self.centroids:
            raise ValueError("calibrator has no centroids or sklearn model")
        best_label = ""
        best_dist = float("inf")
        row = x.reshape(-1)
        for label, centroid in self.centroids.items():
            dist = float(np.linalg.norm(row - np.asarray(centroid, dtype=np.float64)))
            if dist < best_dist:
                best_dist = dist
                best_label = label
        return best_label

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "version": CALIBRATION_VERSION,
            "labels": self.labels,
            "model_type": self.model_type,
            "centroids": self.centroids,
            "sklearn_payload": self.sklearn_payload,
        }

    @classmethod
    def from_json_dict(cls, payload: dict[str, Any]) -> "AVDLogisticCalibrator":
        if payload.get("version") != CALIBRATION_VERSION:
            raise ValueError(
                f"unsupported UAR calibration version: {payload.get('version')!r}"
            )
        return cls(
            labels=list(payload.get("labels", ALL_CLASSES)),
            model_type=str(payload.get("model_type", "nearest_centroid")),
            centroids={k: list(v) for k, v in dict(payload.get("centroids", {})).items()},
            sklearn_payload=payload.get("sklearn_payload"),
        )

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.partial")
        tmp.write_text(json.dumps(self.to_json_dict(), indent=2, sort_keys=True))
        tmp.replace(p)

    @classmethod
    def load(cls, path: Path | str) -> "AVDLogisticCalibrator":
        return cls.from_json_dict(json.loads(Path(path).read_text()))

