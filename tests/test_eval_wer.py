from __future__ import annotations

from medical_bench.eval.wer import clinical_token_audit, compute_wer_variants


def test_three_wer_variants_are_computed() -> None:
    variants = compute_wer_variants("BP 120/80 and A1c 7.5", "BP 120 80 and A1c 7 5")

    assert set(variants) == {"wer_normalized", "wer_clinical_strict", "cer"}
    assert variants["wer_clinical_strict"] > 0
    assert variants["cer"] > 0


def test_clinical_token_audit_counts_errors() -> None:
    audit = clinical_token_audit(
        "BP 120/80, A1c 7.5, O2 98%, +2 edema, 5-10 mg/dL CBC",
        "BP 120 over 80, A1c 75, O2 98, edema, 5 to 10 mg CBC",
    )

    assert audit["reference_clinical_token_count"] >= 7
    assert audit["clinical_token_errors"] > 0
    assert audit["by_token"]["120/80"]["reference_count"] == 1
    assert audit["by_token"]["120/80"]["hypothesis_count"] == 0

