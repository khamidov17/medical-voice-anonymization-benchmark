from __future__ import annotations

from dataclasses import dataclass

import pytest

from medical_bench.anon.diarize import PyannoteDiarizer, Segment, parse_annotation


@dataclass
class FakeTurn:
    start: float
    end: float


class FakeAnnotation:
    def __init__(self, rows):
        self.rows = rows

    def itertracks(self, yield_label: bool = False):
        assert yield_label
        for start, end, label in self.rows:
            yield FakeTurn(start, end), "track", label


def test_parse_annotation_to_segments() -> None:
    ann = FakeAnnotation([(1.0, 2.0, "B"), (0.0, 0.5, "A")])
    assert parse_annotation(ann) == [
        Segment(0.0, 0.5, "A"),
        Segment(1.0, 2.0, "B"),
    ]


def test_pyannote_diarizer_uses_from_pretrained(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    class FakePipeline:
        @classmethod
        def from_pretrained(cls, model_name, **kwargs):
            calls.append((model_name, kwargs))
            return cls()

        def __call__(self, wav_path, **kwargs):
            assert kwargs == {"num_speakers": 2}
            return FakeAnnotation([(0.0, 1.0, "SPEAKER_00"), (1.2, 2.0, "SPEAKER_01")])

    import sys
    import types

    pyannote_pkg = types.ModuleType("pyannote")
    pyannote_pkg.__path__ = []
    pyannote_audio = types.ModuleType("pyannote.audio")
    pyannote_audio.Pipeline = FakePipeline
    pyannote_pkg.audio = pyannote_audio
    monkeypatch.setitem(sys.modules, "pyannote", pyannote_pkg)
    monkeypatch.setitem(sys.modules, "pyannote.audio", pyannote_audio)

    diarizer = PyannoteDiarizer("fake-model", hf_token="tok")
    segments = diarizer.diarize("x.wav", num_speakers=2)
    assert calls == [("fake-model", {"use_auth_token": "tok"})]
    assert segments == [Segment(0.0, 1.0, "SPEAKER_00"), Segment(1.2, 2.0, "SPEAKER_01")]


def test_empty_annotation_raises() -> None:
    with pytest.raises(ValueError, match="no segments"):
        parse_annotation(FakeAnnotation([]))
