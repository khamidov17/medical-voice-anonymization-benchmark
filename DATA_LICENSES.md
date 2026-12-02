# Data and third-party licenses

The MIT license in `LICENSE` covers the code in this repository only. **No dataset text, audio, labels or model weights are included.** The licenses below are listed to the best of our knowledge; always confirm the current terms at the official source before use or redistribution.

| Resource | Official source | License (verify at source) |
|---|---|---|
| MTS-Dialog | https://github.com/abachaa/MTS-Dialog | CC BY 4.0 |
| ACI-bench | https://github.com/wyim/aci-bench | CC BY 4.0 |
| PriMock57 | https://github.com/babylonhealth/primock57 | CC BY 4.0 |
| Fareez2022 | https://doi.org/10.6084/m9.figshare.16550987 | CC BY 4.0 |
| LibriSpeech | https://www.openslr.org/12 | CC BY 4.0 |
| MUSAN | https://www.openslr.org/17 | mixed per-file terms, see the corpus README |

Derived data (synthetic dialogs, anonymized audio, per-item metrics) embeds source text and is therefore not redistributed. Regenerate it with the scripts after obtaining the source datasets yourself.

Models used at run time are downloaded from their own sources under their own licenses: CosyVoice 3, DiariZen, WeSep, SpeechBrain ECAPA, WavLM, NVIDIA Parakeet, emotion2vec, Seed-VC, the anonymizer models from the Voice Privacy Challenge baselines. Note that some TTS/voice-conversion models carry non-commercial terms (for example Coqui XTTS v2, used by `scripts/synth_xtts.py`).

Vendored code in `src/medical_bench/eval_legacy/` includes files derived from Microsoft WavLM (MIT, see file headers) and from the Voice Privacy Challenge evaluation code; refer to the upstream repositories for their licenses.
