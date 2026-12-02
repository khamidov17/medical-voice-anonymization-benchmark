from __future__ import annotations

import json

from medical_bench.eval.summary import RUBRIC_VARIANTS, build_summary_rows, subsample_dialogs


class StubASR:
    def transcribe(self, wav_path: str) -> str:
        return "patient has cough and normal blood pressure"


def stub_claude(prompt: str, **_: object) -> str:
    if "prompt_variant=" not in prompt:
        return "Patient has cough. Blood pressure is normal."
    if "rubric_v1" in prompt:
        return json.dumps({"score": 0.7})
    if "rubric_v2" in prompt:
        return json.dumps({"score": 0.8})
    return json.dumps({"score": 0.9})


def test_subsample_is_reproducible() -> None:
    dialogs = [
        {"dialog_id": f"d{i}", "split": "test", "source_set": "set_c", "overlap": "overlap_05", "snr": "clean", "variant": "original"}
        for i in range(10)
    ]

    assert subsample_dialogs(dialogs, max_per_bucket=4) == subsample_dialogs(dialogs, max_per_bucket=4)
    assert len(subsample_dialogs(dialogs, max_per_bucket=4)) == 4


def test_summary_three_rubrics_produce_distinct_rows() -> None:
    rows = build_summary_rows(
        dialog_id="d1",
        split="test",
        source_set="set_c",
        overlap="overlap_05",
        snr="clean",
        variant="original",
        anon_method="none",
        reference_summary="Patient has cough and normal blood pressure.",
        wav_path="dialog.wav",
        asr=StubASR(),
        claude_runner=stub_claude,
        bertscore_fn=lambda reference, prediction: 0.6,
    )

    rubric_rows = [r for r in rows if r["metric_name"] == "llm_judge"]
    assert [r["prompt_variant"] for r in rubric_rows] == RUBRIC_VARIANTS
    assert [r["metric_value"] for r in rubric_rows] == [0.7, 0.8, 0.9]
    assert any(r["metric_name"] == "summary_composite" for r in rows)

