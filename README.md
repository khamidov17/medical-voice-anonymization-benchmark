# Medical Voice Anonymization Benchmark

[![CI](https://github.com/khamidov17/medical-voice-anonymization-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/khamidov17/medical-voice-anonymization-benchmark/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) ![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)

A benchmark for **speaker anonymization of multi-speaker clinical conversations**: real doctor-patient recordings plus controllable synthetic dialogs, evaluated for privacy (EER), intelligibility (WER / tcpWER), emotion preservation (UAR) and diarization (DER).

## Overview

Sharing clinical speech requires removing speaker identity while keeping the words, the emotion and the turn structure intact. Existing anonymization work targets single-speaker audio. This benchmark evaluates anonymizers on two-speaker clinical dialogs, under two multi-speaker processing strategies, across overlap, emotion and noise conditions.

```mermaid
flowchart LR
  subgraph SRC[Source text]
    MTS[MTS-Dialog]
    ACI[ACI-bench]
  end
  subgraph REAL[Real recordings]
    PM[PriMock57]
    FZ[Fareez2022]
  end
  MTS --> TTS
  ACI --> TTS
  TTS["TTS synthesis<br/>(CosyVoice 3, LibriSpeech voices)"] --> SETS["Synthetic sets A-D<br/>overlap / emotion / noise"]
  SETS --> SEP
  PM --> SEP
  FZ --> SEP
  SEP{"Speaker separation<br/>D: DiariZen diarize+mask<br/>T: WeSep target-speaker extraction"}
  SEP --> ANON["Anonymizers<br/>McAdams / OHNN / ASR-BN /<br/>X-vector selection<br/>(Seed-VC: experimental)"]
  ANON --> EVAL["Evaluation<br/>EER (ECAPA, WavLM) / WER / tcpWER<br/>DER / emotion UAR"]
```

**Benchmark conditions** (synthetic, 1,628 dialogs each): Set A (0% overlap, neutral), Set B (overlap 0 / 5 / 20%), Set C (emotion-conditioned synthesis), Set D (additive noise at 10 / 15 / 20 dB SNR). Real data: PriMock57 (57 dialogs) and Fareez2022 (272 dialogs).

**Anonymizers**

| Engine | Type |
|---|---|
| X-vector selection | neural, x-vector replacement + neural vocoder |
| McAdams | signal processing (formant warping) |
| ASR-BN | ASR bottleneck features + HiFi-GAN resynthesis |
| OHNN | orthogonal Householder neural network |
| Seed-VC | diffusion voice conversion, wrapper provided in `new_3/`; no results reported here |

## Headline results

Privacy: EER on the original-vs-anonymized trials (OA; higher is better) with two attackers, ECAPA-TDNN and WavLM-based. Utility: ASR WER (lower is better). Synthetic Set A (neutral, 0% overlap). Unanonymized WER baseline on the same set: 3.89%.

| Engine | Strategy | EER OA, ECAPA (%) | EER OA, WavLM (%) | WER (%) | WER n |
|---|---|---|---|---|---|
| Selection | Diarization mask | 56.27 | 14.47 | 3.98 | 1628 |
| Selection | TSE (held-out enrollment) | 54.71 | 15.42 | 4.75 | 813 |
| McAdams | Diarization mask | 21.50 | 10.79 | 6.35 | 1628 |
| McAdams | TSE (held-out enrollment) | 21.96 | 14.04 | 9.70 | 1628 |
| ASR-BN | Diarization mask | 48.86 | 35.88 | 6.31 | 1051 |
| ASR-BN | TSE (held-out enrollment) | 48.74 | 36.00 | 9.17 | 649 |
| OHNN | Diarization mask | 34.70 | 13.92 | 3.85 | 856 |
| OHNN | TSE (held-out enrollment) | 37.03 | 15.15 | 4.42 | 649 |

Source: [results/ALL_METRICS.md](results/ALL_METRICS.md) (EER sections 1; WER section 2). `WER n` is the number of dialogs scored; several engine/strategy cells cover a subset of the 1,628 dialogs (see the coverage notes in `results/ALL_METRICS.md`), so rows are not strictly comparable. The same file has EER, WER, tcpWER, UAR and DER for every set and condition.

Real recordings, EER OA (%), overall:

| Engine · strategy | PriMock57 ECAPA | PriMock57 WavLM | Fareez2022 ECAPA | Fareez2022 WavLM |
|---|---|---|---|---|
| Selection · diarization mask | 46.56 | 13.52 | 47.39 | 17.51 |
| Selection · TSE | 43.33 | 16.67 | 50.0 | 18.12 |
| McAdams · diarization mask | 26.68 | 39.17 | 30.69 | 37.16 |
| McAdams · TSE | 20.0 | 32.5 | 29.94 | 34.58 |
| ASR-BN · diarization mask | 46.6 | 31.71 | 45.55 | 34.76 |
| ASR-BN · TSE | 45.96 | 34.17 | 46.75 | 36.13 |
| OHNN · diarization mask | 24.17 | 15.83 | 31.35 | 17.65 |
| OHNN · TSE | 25.0 | 15.0 | 33.56 | 19.37 |

Sources: [results/primock57_real_all_metrics.md](results/primock57_real_all_metrics.md), [results/fareez2022_real_all_metrics.md](results/fareez2022_real_all_metrics.md).

Reading the numbers: privacy depends strongly on attacker strength (see the ECAPA vs WavLM columns), and McAdams is the weakest privacy baseline on synthetic data. Utility under overlap and noise is in `results/`.

## Datasets

No dataset text or audio is redistributed in this repository. Download each source from its official location and place it under `data/`. Licenses are summarized in [DATA_LICENSES.md](DATA_LICENSES.md); check each source for the current terms.

| Dataset | Used for | Official source |
|---|---|---|
| MTS-Dialog | dialog text for synthesis | https://github.com/abachaa/MTS-Dialog |
| ACI-bench | dialog text for synthesis | https://github.com/wyim/aci-bench |
| PriMock57 | real recordings | https://github.com/babylonhealth/primock57 |
| Fareez2022 | real recordings | https://doi.org/10.6084/m9.figshare.16550987 (Scientific Data, https://doi.org/10.1038/s41597-022-01423-1) |
| LibriSpeech | donor / enrollment voices | https://www.openslr.org/12 |
| MUSAN | noise for Set D | https://www.openslr.org/17 |

```bash
mkdir -p data && cd data
git clone --depth 1 https://github.com/abachaa/MTS-Dialog.git
git clone --depth 1 https://github.com/wyim/aci-bench.git
git clone --depth 1 https://github.com/babylonhealth/primock57.git
# Fareez2022: download from the figshare page above
# LibriSpeech train-clean-100 / test-clean and MUSAN: download from openslr.org
```

## Installation

Python >= 3.10.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # core: ingestion, schemas, overlap/noise mixing, metrics helpers
pip install -r requirements.txt    # evaluation + audio stack (torch, speechbrain, jiwer, ...)
pytest                             # unit tests (torch-dependent tests need torch installed)
```

Heavy third-party components are cloned separately into `third_party/` (git-ignored): CosyVoice 3 (synthesis), WeSep (TSE), DiariZen (diarization), the OHNN / selection anonymizer code, and dscore (DER). Anonymizer-specific environments for ASR-BN and Seed-VC are in `new_3/`. Set `HF_TOKEN` if a gated Hugging Face model is needed (pyannote), and `ANTI_DIAR_ROOT` to point at an Anti_diar checkout.

## Reproduce the benchmark

Emotion labelling (`scripts/label_emotions.py`) and the summary metric (`src/medical_bench/eval/summary.py`) use an LLM judge via the Claude CLI (`claude`), a genuine runtime dependency; install and authenticate it separately, or skip those steps.

All scripts take paths and shard settings on the command line; run each with `--help`. Outputs go under `data/processed/` (git-ignored). Scripts were developed as a multi-GPU pipeline; `--shard / --num-shards` split the work.

```bash
# 1. Ingest source text
python scripts/run_ingest.py --mts-dialog-root data/MTS-Dialog --aci-bench-root data/aci-bench --output-dir data/processed
# 2. Voices and synthesis (Set A, neutral)
# provide data/processed/voice_assignments.jsonl (format below) and data/processed/voice_pool.json
python scripts/synth_set_a.py --shard 0 --num-shards 1
# 3. Overlap (Set B), emotion labels + synthesis (Set C), noise (Set D)
python scripts/build_set_b.py
python scripts/label_emotions.py && python scripts/synth_set_c.py
python scripts/build_noise_pool.py --musan-root data/musan --output-dir data/processed/noise_pool
python scripts/build_set_d.py
# 4. Held-out enrollment for target-speaker extraction
python scripts/build_enroll_pool.py && python scripts/build_enroll_synth.py
# 5. Anonymize (variants: diar_mask, oracle/TSE; engines: selection, ohnn, ...)
python scripts/run_anon.py --variant diar_mask --anon-engine selection
python new_3/run_new3.py --engine mcadams --variant diar_mask     # McAdams / ASR-BN / Seed-VC
# 6. Evaluate
python scripts/compute_eer.py --inputs-root <anon_tree>
python scripts/compute_wer.py --inputs-root <anon_tree>
python scripts/compute_tcpwer.py --inputs-root <anon_tree>
python scripts/compute_uar.py --inputs-root <anon_tree>
python scripts/run_diarization.py && python scripts/score_der.py
python scripts/compile_results.py --eval-dir <eval_dir>
```

The per-item result tables are not shipped (they embed dialog text); the aggregate tables in `results/` are the reference results. `results/tools/gen_*_md.py` regenerate those tables from per-item CSVs.

## Input format: speaker-to-reference-voice mapping

Synthesis and the oracle (TSE) anonymization variant read `data/processed/voice_assignments.jsonl`, one JSON object per dialog (the mapping is user-supplied; reference voices are e.g. LibriSpeech utterances with transcripts):

```json
{
  "dialog_id": "mts_dialog::train::0",
  "voice_pool_hash": "<hash of the voice pool used, copied into output manifests>",
  "assignments": [
    {
      "speaker_id": "doctor",
      "voice_speaker_id": "1089",
      "voice_gender": "F",
      "ref_wav_path": "data/ref_voices/1089.wav",
      "ref_transcript": "Transcript of the reference clip.",
      "enroll_real_wav_path": "optional: held-out real clip (added by scripts/patch_enroll_paths.py)",
      "enroll_synth_wav_path": "optional: synthetic clone of the held-out clip"
    }
  ]
}
```

- `dialog_id` matches the ingested dialog id (`<source>::<split>::<id>`); `speaker_id` matches the per-dialog speaker id in `data/processed/*.jsonl` (for example `doctor`, `patient`, `doctor_2`).
- Each dialog needs one assignment per distinct `speaker_id`; every turn of that speaker is synthesized with that reference voice (zero-shot, prompt = `ref_transcript` + `ref_wav_path`).
- `data/processed/voice_pool.json` has the shape `{"voices": [{"speaker_id": "<LibriSpeech speaker id>", "transcript": "...", ...}]}` and is used by `scripts/build_enroll_pool.py` to choose held-out enrollment clips.

## Repository structure

```
src/medical_bench/   schemas, ingestion, overlap mixer, noise overlay, emotion labels,
                     anonymization pipeline (diar_mask / TSE), evaluation (EER, WER, tcpWER, UAR, DER)
scripts/             pipeline drivers: synthesis, set builders, anonymization, metrics
new_3/               McAdams, ASR-BN and Seed-VC anonymizer wrappers and setup scripts
tests/               pytest suite
results/             aggregate result tables (markdown)
```

## How to cite

If you use this benchmark, please cite the repository (see [CITATION.cff](CITATION.cff)).

## License

Code: MIT, see [LICENSE](LICENSE). Datasets and third-party components keep their own licenses, see [DATA_LICENSES.md](DATA_LICENSES.md).

## Acknowledgements

Built on public corpora and open-source tools: MTS-Dialog, ACI-bench, PriMock57, Fareez2022, LibriSpeech, MUSAN, CosyVoice, DiariZen, WeSep, SpeechBrain, NVIDIA Parakeet, emotion2vec, MeetEval, dscore, and the Voice Privacy Challenge baselines.
