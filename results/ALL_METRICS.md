# Medical Voice Anonymization Benchmark — All Metrics

Consolidated results across **4 anonymization engines** {selection, mcadams, asrbn, ohnn} × **2 variants** {diar_mask (D), oracle/TSE (T)} × **4 sets** (set_a, set_b/{ov00,ov05,ov20}, set_c/ov00, set_d/{snr10,15,20}) = 13,024 dialogs/phase. `before` = un-anonymized baseline.

**Metrics:** EER (privacy ↑ better), WER/CER (intelligibility ↓), tcpWER (speaker-attributed WER ↓), UAR (emotion preservation ↑), DER (diarizability ↓).

---

# 1. EER — Equal Error Rate (privacy)

OO=orig-vs-orig (~0), **OA=orig-enroll vs anon-trial (key privacy metric)**, AA=anon-vs-anon. Higher OA = more anonymous. Two ASV backends (ECAPA, WavLM).

## EER — selection
#### EER — **selection**

EER% (equal error rate). **OO**=orig-vs-orig (baseline ~0). **OA**=orig-enroll vs anon-trial (key privacy metric). **AA**=anon-vs-anon. Higher OA/AA = harder to re-identify = more anonymous. enroll_ratio=0.15. Trial counts in `eer_trial_counts.md`.

##### ASV: ECAPA (spkrec-ecapa-voxceleb)

### diar_mask

| condition | OO | OA (overall) | AA | OA (mts) | OA (aci) |
|---|---|---|---|---|---|
| set_a | 0.24 | **56.27** | 14.27 | 56.19 | 58.48 |
| set_b/ov00 | 0.24 | **55.16** | 13.43 | 55.28 | 59.40 |
| set_b/ov05 | 0.34 | **56.55** | 13.96 | 56.78 | 60.31 |
| set_b/ov20 | 1.38 | **57.30** | 19.89 | 57.61 | 56.35 |
| set_c/ov00 | 0.23 | **57.17** | 14.40 | 57.78 | 60.01 |
| set_d/snr10 | 0.42 | **56.20** | 16.83 | 56.31 | 56.85 |
| set_d/snr15 | 0.35 | **57.42** | 15.56 | 57.48 | 59.90 |
| set_d/snr20 | 0.23 | **57.59** | 14.71 | 58.19 | 60.93 |
| **overall** | 0.46 | **56.57** | 15.45 | 56.85 | 59.02 |

### oracle (TSE)

| condition | OO | OA (overall) | AA | OA (mts) | OA (aci) |
|---|---|---|---|---|---|
| set_a | 0.24 | **54.71** | 19.55 | 55.36 | 51.27 |
| set_b/ov00 | 0.24 | **54.28** | 19.40 | 54.44 | 52.91 |
| set_b/ov05 | 0.34 | **58.42** | 20.20 | 58.45 | 54.23 |
| set_b/ov20 | 1.38 | **62.39** | 17.60 | 62.49 | 57.87 |
| set_c/ov00 | 0.23 | **56.40** | 19.59 | 56.72 | 55.33 |
| set_d/snr10 | 0.42 | **57.90** | 23.55 | 58.52 | 54.26 |
| set_d/snr15 | 0.35 | **57.43** | 22.67 | 57.44 | 55.84 |
| set_d/snr20 | 0.23 | **58.13** | 21.97 | 58.53 | 54.82 |
| **overall** | 0.46 | **57.31** | 20.82 | 57.70 | 54.38 |

##### ASV: WavLM (ecapa_ssl)

### diar_mask

| condition | OO | OA (overall) | AA | OA (mts) | OA (aci) |
|---|---|---|---|---|---|
| set_a | 6.24 | **14.47** | 14.68 | 13.89 | 16.75 |
| set_b/ov00 | 6.04 | **14.35** | 15.15 | 13.85 | 16.36 |
| set_b/ov05 | 6.58 | **15.19** | 16.64 | 14.85 | 18.27 |
| set_b/ov20 | 10.37 | **20.54** | 22.61 | 19.56 | 24.30 |
| set_c/ov00 | 9.37 | **20.05** | 21.01 | 19.52 | 25.38 |
| set_d/snr10 | 15.82 | **23.82** | 24.28 | 23.25 | 27.41 |
| set_d/snr15 | 13.48 | **22.62** | 23.04 | 21.78 | 23.77 |
| set_d/snr20 | 12.30 | **21.94** | 22.51 | 21.11 | 26.94 |
| **overall** | 9.99 | **19.23** | 20.04 | 18.62 | 22.78 |

### oracle (TSE)

| condition | OO | OA (overall) | AA | OA (mts) | OA (aci) |
|---|---|---|---|---|---|
| set_a | 6.24 | **15.42** | 16.68 | 15.56 | 17.72 |
| set_b/ov00 | 6.04 | **13.81** | 14.61 | 12.89 | 14.72 |
| set_b/ov05 | 6.58 | **17.90** | 20.58 | 17.69 | 18.78 |
| set_b/ov20 | 10.37 | **22.15** | 25.71 | 21.43 | 24.87 |
| set_c/ov00 | 9.37 | **21.01** | 22.78 | 20.90 | 23.86 |
| set_d/snr10 | 15.82 | **27.70** | 27.47 | 26.52 | 27.92 |
| set_d/snr15 | 13.48 | **25.01** | 25.75 | 24.42 | 25.89 |
| set_d/snr20 | 12.30 | **25.09** | 25.51 | 24.13 | 22.89 |
| **overall** | 9.99 | **21.11** | 23.25 | 20.73 | 22.53 |

## EER — mcadams
#### EER — **mcadams**

EER% (equal error rate). **OO**=orig-vs-orig (baseline ~0). **OA**=orig-enroll vs anon-trial (key privacy metric). **AA**=anon-vs-anon. Higher OA/AA = harder to re-identify = more anonymous. enroll_ratio=0.15. Trial counts in `eer_trial_counts.md`.

##### ASV: ECAPA (spkrec-ecapa-voxceleb)

### diar_mask

| condition | OO | OA (overall) | AA | OA (mts) | OA (aci) |
|---|---|---|---|---|---|
| set_a | 0.24 | **21.50** | 15.04 | 20.86 | 18.78 |
| set_b/ov00 | 0.24 | **21.50** | 14.23 | 21.24 | 19.29 |
| set_b/ov05 | 0.34 | **21.96** | 14.54 | 21.82 | 19.19 |
| set_b/ov20 | 1.38 | **24.29** | 18.06 | 24.45 | 25.32 |
| set_c/ov00 | 0.23 | **21.44** | 14.87 | 21.53 | 19.88 |
| set_d/snr10 | 0.42 | **22.23** | 15.36 | 22.62 | 20.79 |
| set_d/snr15 | 0.35 | **22.17** | 15.37 | 21.66 | 19.80 |
| set_d/snr20 | 0.23 | **22.32** | 14.64 | 22.29 | 19.29 |
| **overall** | 0.46 | **22.27** | 15.36 | 22.12 | 20.43 |

### oracle (TSE)

| condition | OO | OA (overall) | AA | OA (mts) | OA (aci) |
|---|---|---|---|---|---|
| set_a | 0.24 | **21.96** | 17.02 | 21.44 | 18.78 |
| set_b/ov00 | 0.24 | **22.53** | 17.29 | 21.94 | 19.29 |
| set_b/ov05 | 0.34 | **22.34** | 17.25 | 21.82 | 21.32 |
| set_b/ov20 | 1.38 | **25.63** | 21.16 | 25.24 | 27.41 |
| set_c/ov00 | 0.23 | **22.90** | 17.55 | 22.50 | 19.20 |
| set_d/snr10 | 0.42 | **24.66** | 19.87 | 24.79 | 23.86 |
| set_d/snr15 | 0.35 | **23.40** | 18.40 | 22.92 | 20.30 |
| set_d/snr20 | 0.23 | **22.94** | 18.33 | 22.50 | 21.70 |
| **overall** | 0.46 | **23.40** | 18.57 | 22.93 | 21.44 |

##### ASV: WavLM (ecapa_ssl)

### diar_mask

| condition | OO | OA (overall) | AA | OA (mts) | OA (aci) |
|---|---|---|---|---|---|
| set_a | 6.24 | **10.79** | 10.18 | 10.64 | 9.64 |
| set_b/ov00 | 6.04 | **10.90** | 9.99 | 10.55 | 10.66 |
| set_b/ov05 | 6.58 | **11.55** | 11.43 | 11.22 | 11.68 |
| set_b/ov20 | 10.37 | **15.80** | 17.44 | 15.23 | 20.93 |
| set_c/ov00 | 9.37 | **14.87** | 14.60 | 14.20 | 18.76 |
| set_d/snr10 | 15.82 | **19.39** | 19.52 | 19.10 | 23.86 |
| set_d/snr15 | 13.48 | **18.02** | 17.44 | 17.64 | 21.70 |
| set_d/snr20 | 12.30 | **16.63** | 17.05 | 16.12 | 19.29 |
| **overall** | 9.99 | **14.78** | 14.70 | 14.35 | 17.20 |

### oracle (TSE)

| condition | OO | OA (overall) | AA | OA (mts) | OA (aci) |
|---|---|---|---|---|---|
| set_a | 6.24 | **14.04** | 14.61 | 13.52 | 13.20 |
| set_b/ov00 | 6.04 | **13.62** | 14.04 | 12.97 | 11.68 |
| set_b/ov05 | 6.58 | **14.19** | 15.07 | 13.81 | 14.21 |
| set_b/ov20 | 10.37 | **17.71** | 21.04 | 17.32 | 23.86 |
| set_c/ov00 | 9.37 | **17.36** | 18.21 | 17.05 | 19.29 |
| set_d/snr10 | 15.82 | **23.97** | 24.16 | 23.21 | 26.98 |
| set_d/snr15 | 13.48 | **20.94** | 21.67 | 20.90 | 23.90 |
| set_d/snr20 | 12.30 | **20.09** | 21.54 | 19.82 | 19.80 |
| **overall** | 9.99 | **17.76** | 19.12 | 17.35 | 19.29 |

## EER — asrbn
#### EER — **asrbn**

EER% (equal error rate). **OO**=orig-vs-orig (baseline ~0). **OA**=orig-enroll vs anon-trial (key privacy metric). **AA**=anon-vs-anon. Higher OA/AA = harder to re-identify = more anonymous. enroll_ratio=0.15. Trial counts in `eer_trial_counts.md`.

##### ASV: ECAPA (spkrec-ecapa-voxceleb)

### diar_mask

| condition | OO | OA (overall) | AA | OA (mts) | OA (aci) |
|---|---|---|---|---|---|
| set_a | 0.24 | **48.86** | 48.73 | 49.14 | 48.73 |
| set_b/ov00 | 0.24 | **48.59** | 49.43 | 48.85 | 51.78 |
| set_b/ov05 | 0.34 | **48.28** | 48.54 | 48.44 | 47.21 |
| set_b/ov20 | 1.38 | **49.08** | 49.01 | 49.35 | 49.85 |
| set_c/ov00 | 0.23 | **48.75** | 49.14 | 49.10 | 49.24 |
| set_d/snr10 | 0.42 | **49.10** | 49.06 | 49.34 | 48.81 |
| set_d/snr15 | 0.35 | **48.94** | 49.17 | 49.35 | 50.19 |
| set_d/snr20 | 0.23 | **48.86** | 49.44 | 48.89 | 48.22 |
| **overall** | 0.46 | **48.88** | 49.12 | 49.07 | 49.87 |

### oracle (TSE)

| condition | OO | OA (overall) | AA | OA (mts) | OA (aci) |
|---|---|---|---|---|---|
| set_a | 0.24 | **48.74** | 49.01 | 48.51 | 47.72 |
| set_b/ov00 | 0.24 | **48.81** | 48.85 | 49.10 | 47.62 |
| set_b/ov05 | 0.34 | **48.81** | 48.93 | 48.68 | 49.75 |
| set_b/ov20 | 1.38 | **49.08** | 49.77 | 49.10 | 49.35 |
| set_c/ov00 | 0.23 | **48.67** | 48.64 | 48.93 | 47.80 |
| set_d/snr10 | 0.42 | **48.83** | 49.14 | 49.10 | 49.11 |
| set_d/snr15 | 0.35 | **48.56** | 49.02 | 48.60 | 48.13 |
| set_d/snr20 | 0.23 | **49.32** | 49.56 | 49.36 | 47.27 |
| **overall** | 0.46 | **48.92** | 49.14 | 48.93 | 48.47 |

##### ASV: WavLM (ecapa_ssl)

### diar_mask

| condition | OO | OA (overall) | AA | OA (mts) | OA (aci) |
|---|---|---|---|---|---|
| set_a | 6.24 | **35.88** | 36.95 | 36.92 | 34.01 |
| set_b/ov00 | 6.04 | **36.58** | 37.12 | 36.18 | 35.03 |
| set_b/ov05 | 6.58 | **36.45** | 37.38 | 36.16 | 34.60 |
| set_b/ov20 | 10.37 | **39.10** | 41.01 | 38.97 | 41.12 |
| set_c/ov00 | 9.37 | **39.64** | 40.15 | 40.34 | 38.58 |
| set_d/snr10 | 15.82 | **41.34** | 41.64 | 41.01 | 42.13 |
| set_d/snr15 | 13.48 | **40.31** | 40.53 | 40.47 | 40.63 |
| set_d/snr20 | 12.30 | **40.56** | 40.50 | 40.06 | 39.09 |
| **overall** | 9.99 | **38.70** | 39.53 | 38.74 | 37.88 |

### oracle (TSE)

| condition | OO | OA (overall) | AA | OA (mts) | OA (aci) |
|---|---|---|---|---|---|
| set_a | 6.24 | **36.00** | 37.22 | 35.75 | 34.52 |
| set_b/ov00 | 6.04 | **35.77** | 37.00 | 35.59 | 33.07 |
| set_b/ov05 | 6.58 | **36.15** | 37.53 | 36.64 | 35.03 |
| set_b/ov20 | 10.37 | **37.88** | 41.05 | 37.96 | 38.16 |
| set_c/ov00 | 9.37 | **38.61** | 39.91 | 39.21 | 38.58 |
| set_d/snr10 | 15.82 | **40.57** | 41.61 | 40.39 | 40.10 |
| set_d/snr15 | 13.48 | **40.07** | 41.72 | 40.09 | 42.72 |
| set_d/snr20 | 12.30 | **40.18** | 41.22 | 39.97 | 39.70 |
| **overall** | 9.99 | **38.22** | 40.05 | 38.18 | 38.20 |

## EER — ohnn
#### EER — **ohnn**

EER% (equal error rate). **OO**=orig-vs-orig (baseline ~0). **OA**=orig-enroll vs anon-trial (key privacy metric). **AA**=anon-vs-anon. Higher OA/AA = harder to re-identify = more anonymous. enroll_ratio=0.15. Trial counts in `eer_trial_counts.md`.

##### ASV: ECAPA (spkrec-ecapa-voxceleb)

### diar_mask

| condition | OO | OA (overall) | AA | OA (mts) | OA (aci) |
|---|---|---|---|---|---|
| set_a | 0.24 | **34.70** | 15.00 | 35.13 | 34.52 |
| set_b/ov00 | 0.24 | **34.81** | 15.30 | 35.04 | 33.93 |
| set_b/ov05 | 0.34 | **35.00** | 16.03 | 35.50 | 35.97 |
| set_b/ov20 | 1.38 | **37.68** | 19.89 | 38.52 | 37.56 |
| set_c/ov00 | 0.23 | **36.19** | 15.52 | 36.66 | 36.04 |
| set_d/snr10 | 0.42 | **37.38** | 19.32 | 37.62 | 36.46 |
| set_d/snr15 | 0.35 | **36.38** | 18.02 | 36.79 | 36.98 |
| set_d/snr20 | 0.23 | **36.92** | 17.18 | 37.03 | 36.05 |
| **overall** | 0.46 | **36.32** | 17.04 | 36.65 | 35.98 |

### oracle (TSE)

| condition | OO | OA (overall) | AA | OA (mts) | OA (aci) |
|---|---|---|---|---|---|
| set_a | 0.24 | **37.03** | 15.08 | 37.34 | 36.04 |
| set_b/ov00 | 0.24 | **38.18** | 16.64 | 38.89 | 34.01 |
| set_b/ov05 | 0.34 | **38.48** | 15.88 | 39.13 | 35.53 |
| set_b/ov20 | 1.38 | **40.48** | 15.07 | 41.30 | 40.20 |
| set_c/ov00 | 0.23 | **38.45** | 16.02 | 39.08 | 35.53 |
| set_d/snr10 | 0.42 | **41.57** | 19.94 | 42.11 | 36.55 |
| set_d/snr15 | 0.35 | **41.38** | 19.21 | 41.97 | 37.50 |
| set_d/snr20 | 0.23 | **40.34** | 18.71 | 40.93 | 36.04 |
| **overall** | 0.46 | **39.57** | 17.07 | 40.11 | 36.68 |

##### ASV: WavLM (ecapa_ssl)

### diar_mask

| condition | OO | OA (overall) | AA | OA (mts) | OA (aci) |
|---|---|---|---|---|---|
| set_a | 6.24 | **13.92** | 14.00 | 13.31 | 15.74 |
| set_b/ov00 | 6.04 | **13.85** | 14.27 | 13.61 | 15.23 |
| set_b/ov05 | 6.58 | **14.96** | 15.30 | 14.48 | 16.24 |
| set_b/ov20 | 10.37 | **19.47** | 20.97 | 19.23 | 25.84 |
| set_c/ov00 | 9.37 | **19.67** | 19.71 | 19.65 | 20.81 |
| set_d/snr10 | 15.82 | **23.24** | 23.37 | 22.83 | 25.38 |
| set_d/snr15 | 13.48 | **22.43** | 22.32 | 22.58 | 24.37 |
| set_d/snr20 | 12.30 | **20.86** | 21.40 | 20.61 | 23.90 |
| **overall** | 9.99 | **18.61** | 18.96 | 18.38 | 21.69 |

### oracle (TSE)

| condition | OO | OA (overall) | AA | OA (mts) | OA (aci) |
|---|---|---|---|---|---|
| set_a | 6.24 | **15.15** | 16.56 | 14.69 | 20.81 |
| set_b/ov00 | 6.04 | **16.46** | 17.94 | 16.22 | 17.89 |
| set_b/ov05 | 6.58 | **17.26** | 18.74 | 16.89 | 18.27 |
| set_b/ov20 | 10.37 | **22.20** | 23.99 | 21.44 | 27.89 |
| set_c/ov00 | 9.37 | **20.48** | 21.31 | 20.48 | 24.98 |
| set_d/snr10 | 15.82 | **27.20** | 26.16 | 26.64 | 29.95 |
| set_d/snr15 | 13.48 | **24.89** | 24.39 | 24.64 | 26.40 |
| set_d/snr20 | 12.30 | **24.59** | 24.63 | 24.34 | 24.97 |
| **overall** | 9.99 | **21.00** | 22.44 | 20.78 | 24.76 |

## EER — trial counts
#### EER — trial counts (per condition × subset)

Engine- and ASV-independent (depend only on speakers + enroll split, enroll_ratio=0.15). Same counts apply to every EER table.

##### set_a

| subset | enroll spk | target trials | impostor trials |
|---|---|---|---|
| overall | 40 | 2614 | 101946 |
| mts_dialog | 40 | 2397 | 93483 |
| aci_bench | 39 | 197 | 7486 |

##### set_b/ov00

| subset | enroll spk | target trials | impostor trials |
|---|---|---|---|
| overall | 40 | 2614 | 101946 |
| mts_dialog | 40 | 2397 | 93483 |
| aci_bench | 39 | 197 | 7486 |

##### set_b/ov05

| subset | enroll spk | target trials | impostor trials |
|---|---|---|---|
| overall | 40 | 2614 | 101946 |
| mts_dialog | 40 | 2397 | 93483 |
| aci_bench | 39 | 197 | 7486 |

##### set_b/ov20

| subset | enroll spk | target trials | impostor trials |
|---|---|---|---|
| overall | 40 | 2614 | 101946 |
| mts_dialog | 40 | 2397 | 93483 |
| aci_bench | 39 | 197 | 7486 |

##### set_c/ov00

| subset | enroll spk | target trials | impostor trials |
|---|---|---|---|
| overall | 40 | 2603 | 101517 |
| mts_dialog | 40 | 2387 | 93093 |
| aci_bench | 39 | 197 | 7486 |

##### set_d/snr10

| subset | enroll spk | target trials | impostor trials |
|---|---|---|---|
| overall | 40 | 2603 | 101517 |
| mts_dialog | 40 | 2387 | 93093 |
| aci_bench | 39 | 197 | 7486 |

##### set_d/snr15

| subset | enroll spk | target trials | impostor trials |
|---|---|---|---|
| overall | 40 | 2603 | 101517 |
| mts_dialog | 40 | 2387 | 93093 |
| aci_bench | 39 | 197 | 7486 |

##### set_d/snr20

| subset | enroll spk | target trials | impostor trials |
|---|---|---|---|
| overall | 40 | 2603 | 101517 |
| mts_dialog | 40 | 2387 | 93093 |
| aci_bench | 39 | 197 | 7486 |

---

# 2. WER / CER (intelligibility)
#### WER / CER / tcpWER — **before** (un-anonymized baseline)

Original rendered audio, no anonymization. Shared baseline for all engines. WER%=normalized WER · WERc%=clinical-strict · CER% · tcpWER%. parakeet-tdt-0.6b-v3.

##### set_a

| condition | WER% | WERc% | CER% | tcpWER% | n |
|---|---|---|---|---|---|
| ov00 | 3.89 | 12.20 | 3.73 | 16.55 | 1628 |

##### set_b

| condition | WER% | WERc% | CER% | tcpWER% | n |
|---|---|---|---|---|---|
| ov00 | 3.97 | 12.25 | 3.80 | 16.44 | 1628 |
| ov05 | 6.39 | 14.77 | 6.14 | 31.31 | 1627 |
| ov20 | 16.24 | 24.41 | 15.47 | 67.83 | 1628 |

##### set_c

| condition | WER% | WERc% | CER% | tcpWER% | n |
|---|---|---|---|---|---|
| ov00 | 3.91 | 12.04 | 3.72 | 16.91 | 1628 |

##### set_d

| condition | WER% | WERc% | CER% | tcpWER% | n |
|---|---|---|---|---|---|
| snr10 | 5.72 | 14.00 | 5.37 | 16.30 | 1628 |
| snr15 | 5.16 | 13.34 | 4.85 | 15.63 | 1628 |
| snr20 | 4.86 | 13.06 | 4.63 | 15.86 | 1628 |

> Coverage: set_a/set_b·ov00/set_c = full 1628; set_b ov05/ov20 + set_d snr10/15/20 = ~820 each (one WER shard failed — re-scoring the other half).

#### WER / CER — **selection** · **diar_mask**

WER% = word error rate (normalized) · WERc% = clinical-strict · CER% = char error rate. Lower is better.

##### set_a

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| ov00 | 3.98 | 12.53 | 3.74 | 1628 |

##### set_b

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| ov00 | 4.04 | 12.57 | 3.79 | 1628 |
| ov05 | 10.72 | 19.77 | 10.21 | 822 |
| ov20 | 21.17 | 30.58 | 19.04 | 807 |

##### set_c

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| ov00 | 3.89 | 12.36 | 3.61 | 1628 |

##### set_d

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| snr10 | 8.86 | 17.97 | 7.59 | 820 |
| snr15 | 6.54 | 15.61 | 5.89 | 811 |
| snr20 | 4.93 | 13.17 | 4.33 | 825 |

#### WER / CER — **selection** · **oracle**

WER% = word error rate (normalized) · WERc% = clinical-strict · CER% = char error rate. Lower is better.

##### set_a

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| ov00 | 4.75 | 13.54 | 4.29 | 813 |

##### set_b

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| ov00 | 4.16 | 12.45 | 3.72 | 792 |

##### set_c

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| ov00 | 4.88 | 13.65 | 4.36 | 848 |

##### set_d

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| snr10 | 17.82 | 25.90 | 14.72 | 808 |
| snr15 | 13.75 | 21.78 | 11.79 | 817 |
| snr20 | 15.55 | 48.74 | 18.86 | 15 |

> Coverage: all n=1628 except set_b/ov05=1627 (1 short clip skipped). WER/CER/tcpWER mean per-dialog, parakeet-tdt-0.6b-v3. set_d tcpWER via patched set_d branch.

#### WER / CER / tcpWER — **mcadams** · **diar_mask**

WER% = word error rate (normalized) · WERc% = clinical-strict · CER% = char error rate · tcpWER% = time-constrained cpWER. Lower is better.

##### set_a

| condition | WER% | WERc% | CER% | tcpWER% | n |
|---|---|---|---|---|---|
| ov00 | 6.35 | 14.62 | 5.44 | 18.25 | 1628 |

##### set_b

| condition | WER% | WERc% | CER% | tcpWER% | n |
|---|---|---|---|---|---|
| ov00 | 6.32 | 14.54 | 5.33 | 18.27 | 1628 |
| ov05 | 8.32 | 16.85 | 7.24 | 32.52 | 1627 |
| ov20 | 18.27 | 26.76 | 16.68 | 67.85 | 1628 |

##### set_c

| condition | WER% | WERc% | CER% | tcpWER% | n |
|---|---|---|---|---|---|
| ov00 | 6.20 | 14.37 | 5.23 | 18.68 | 1628 |

##### set_d

| condition | WER% | WERc% | CER% | tcpWER% | n |
|---|---|---|---|---|---|
| snr10 | 9.41 | 17.59 | 7.96 | 19.39 | 1628 |
| snr15 | 7.97 | 16.23 | 6.66 | 17.74 | 1628 |
| snr20 | 6.92 | 15.23 | 5.84 | 18.21 | 1628 |

> Coverage: all n=1628 except set_b/ov05=1627 (1 short clip skipped). WER/CER/tcpWER mean per-dialog, parakeet-tdt-0.6b-v3. set_d tcpWER via patched set_d branch.

#### WER / CER / tcpWER — **mcadams** · **oracle**

WER% = word error rate (normalized) · WERc% = clinical-strict · CER% = char error rate · tcpWER% = time-constrained cpWER. Lower is better.

##### set_a

| condition | WER% | WERc% | CER% | tcpWER% | n |
|---|---|---|---|---|---|
| ov00 | 9.70 | 17.90 | 8.71 | 20.43 | 1628 |

##### set_b

| condition | WER% | WERc% | CER% | tcpWER% | n |
|---|---|---|---|---|---|
| ov00 | 9.92 | 18.19 | 8.89 | 20.54 | 1628 |
| ov05 | 11.58 | 20.01 | 10.54 | 34.06 | 1627 |
| ov20 | 20.29 | 28.83 | 18.67 | 68.41 | 1628 |

##### set_c

| condition | WER% | WERc% | CER% | tcpWER% | n |
|---|---|---|---|---|---|
| ov00 | 9.76 | 17.90 | 8.69 | 20.89 | 1628 |

##### set_d

| condition | WER% | WERc% | CER% | tcpWER% | n |
|---|---|---|---|---|---|
| snr10 | 17.19 | 25.05 | 15.01 | 25.56 | 1628 |
| snr15 | 13.75 | 21.73 | 12.04 | 22.34 | 1628 |
| snr20 | 12.23 | 20.30 | 10.71 | 21.84 | 1628 |

#### WER / CER — **asrbn** · **diar_mask**

WER% = word error rate (normalized) · WERc% = clinical-strict · CER% = char error rate. Lower is better.

##### set_a

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| ov00 | 6.31 | 15.38 | 5.09 | 1051 |

##### set_b

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| ov00 | 6.07 | 14.77 | 4.81 | 1005 |
| ov05 | 15.68 | 25.05 | 14.11 | 815 |
| ov20 | 29.82 | 40.05 | 26.94 | 787 |

##### set_c

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| ov00 | 6.15 | 14.67 | 4.76 | 789 |

##### set_d

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| snr10 | 12.21 | 21.90 | 10.24 | 809 |
| snr15 | 9.08 | 18.96 | 7.64 | 801 |
| snr20 | 8.34 | 17.50 | 6.58 | 812 |

#### WER / CER — **asrbn** · **oracle**

WER% = word error rate (normalized) · WERc% = clinical-strict · CER% = char error rate. Lower is better.

##### set_a

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| ov00 | 9.17 | 17.77 | 7.91 | 649 |

##### set_b

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| ov00 | 10.10 | 18.45 | 8.58 | 593 |
| ov05 | 14.63 | 23.39 | 13.08 | 606 |
| ov20 | 22.05 | 32.16 | 20.26 | 587 |

##### set_c

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| ov00 | 9.51 | 17.67 | 7.97 | 602 |

##### set_d

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| snr10 | 21.64 | 30.17 | 18.38 | 597 |
| snr15 | 17.84 | 26.68 | 15.18 | 594 |
| snr20 | 16.64 | 25.61 | 14.29 | 520 |

#### WER / CER — **ohnn** · **diar_mask**

WER% = word error rate (normalized) · WERc% = clinical-strict · CER% = char error rate. Lower is better.

##### set_a

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| ov00 | 3.85 | 12.44 | 3.82 | 856 |

##### set_b

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| ov00 | 4.17 | 12.53 | 3.89 | 796 |
| ov05 | 9.79 | 18.55 | 9.10 | 812 |
| ov20 | 20.86 | 30.77 | 18.66 | 787 |

##### set_c

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| ov00 | 4.06 | 12.40 | 3.67 | 673 |

##### set_d

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| snr10 | 8.58 | 17.38 | 7.32 | 597 |
| snr15 | 6.41 | 15.25 | 5.82 | 594 |
| snr20 | 5.01 | 13.78 | 4.51 | 602 |

#### WER / CER — **ohnn** · **oracle**

WER% = word error rate (normalized) · WERc% = clinical-strict · CER% = char error rate. Lower is better.

##### set_a

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| ov00 | 4.42 | 12.94 | 4.16 | 649 |

##### set_b

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| ov00 | 7.66 | 15.59 | 7.17 | 593 |
| ov05 | 12.10 | 20.54 | 11.26 | 606 |
| ov20 | 19.39 | 28.96 | 18.16 | 587 |

##### set_c

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| ov00 | 4.42 | 12.42 | 3.84 | 602 |
| ov05 | 9.68 | 17.03 | 8.90 | 219 |
| ov20 | 13.40 | 23.99 | 12.28 | 46 |

##### set_d

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| snr10 | 19.59 | 27.46 | 16.59 | 597 |
| snr15 | 15.12 | 23.29 | 13.23 | 594 |
| snr20 | 14.14 | 23.42 | 12.51 | 433 |

---

# 3. tcpWER / cpWER (speaker-attributed)

#### tcpWER / cpWER — **selection** · **diar_mask**

tcpWER% = time-constrained min-permutation WER · cpWER% = concatenated min-permutation WER. Lower is better.

> Coverage: set_a, **set_b (ov00/ov05/ov20)**, set_c done. **set_d pending** — blocked on a missing set_d diar_cache (see status).

##### set_a

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| ov00 | 16.34 | 16.21 | 1628 |

##### set_b

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| ov00 | 16.09 | 16.00 | 1627 |
| ov05 | 33.30 | 22.42 | 1619 |
| ov20 | 69.01 | 35.01 | 1622 |

##### set_c

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| ov00 | 16.62 | 16.54 | 1627 |

> Coverage: only set_a + set_c scored (tcpWER run didn't cover set_b ov05/ov20 or set_d — re-run needed for the overlap conditions where tcpWER matters most).

#### tcpWER / cpWER — **selection** · **oracle**

tcpWER% = time-constrained min-permutation WER · cpWER% = concatenated min-permutation WER. Lower is better.

##### set_a

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| ov00 | 17.24 | 17.15 | 1628 |

##### set_c

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| ov00 | 17.49 | 17.40 | 1627 |

#### tcpWER / cpWER — **mcadams** · **diar_mask**

tcpWER% = time-constrained min-permutation WER · cpWER% = concatenated min-permutation WER. Lower is better.

##### set_a

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| ov00 | 18.31 | 18.21 | 1627 |

##### set_b

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| ov00 | 18.27 | 18.17 | 1628 |
| ov05 | 32.52 | 21.04 | 1628 |
| ov20 | 67.93 | 32.96 | 1627 |

##### set_c

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| ov00 | 18.68 | 18.59 | 1628 |

##### set_d

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| snr10 | 19.40 | 19.29 | 1626 |
| snr15 | 17.95 | 17.85 | 1628 |
| snr20 | 18.12 | 18.00 | 1628 |

#### tcpWER / cpWER — **mcadams** · **oracle**

tcpWER% = time-constrained min-permutation WER · cpWER% = concatenated min-permutation WER. Lower is better.

##### set_a

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| ov00 | 20.43 | 20.34 | 1611 |

##### set_b

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| ov00 | 20.53 | 20.42 | 1611 |
| ov05 | 33.92 | 23.17 | 1612 |
| ov20 | 68.51 | 34.82 | 1624 |

##### set_c

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| ov00 | 20.83 | 20.74 | 1611 |

##### set_d

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| snr10 | 25.51 | 25.29 | 1601 |
| snr15 | 22.47 | 22.30 | 1610 |
| snr20 | 21.79 | 21.65 | 1610 |

#### tcpWER / cpWER — **asrbn** · **diar_mask**

tcpWER% = time-constrained min-permutation WER · cpWER% = concatenated min-permutation WER. Lower is better.

##### set_a

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| ov00 | 18.14 | 18.05 | 1627 |

##### set_b

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| ov00 | 17.75 | 17.65 | 1627 |
| ov05 | 36.71 | 26.36 | 1598 |
| ov20 | 70.28 | 39.71 | 1588 |

##### set_c

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| ov00 | 18.37 | 18.28 | 1628 |

##### set_d

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| snr10 | 21.06 | 20.86 | 1624 |
| snr15 | 19.05 | 18.91 | 1624 |
| snr20 | 18.31 | 18.19 | 1624 |

#### tcpWER / cpWER — **asrbn** · **oracle**

tcpWER% = time-constrained min-permutation WER · cpWER% = concatenated min-permutation WER. Lower is better.

##### set_a

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| ov00 | 20.53 | 20.43 | 1613 |

##### set_b

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| ov00 | 20.42 | 20.32 | 1610 |
| ov05 | 35.23 | 24.94 | 1602 |
| ov20 | 68.89 | 35.69 | 1610 |

##### set_c

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| ov00 | 21.05 | 20.96 | 1608 |

##### set_d

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| snr10 | 29.84 | 29.56 | 1610 |
| snr15 | 25.75 | 25.56 | 1611 |
| snr20 | 24.08 | 23.91 | 1614 |

#### tcpWER / cpWER — **ohnn** · **diar_mask**

tcpWER% = time-constrained min-permutation WER · cpWER% = concatenated min-permutation WER. Lower is better.

##### set_a

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| ov00 | 16.42 | 16.33 | 1238 |

##### set_b

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| ov00 | 16.12 | 16.02 | 1221 |
| ov05 | 33.52 | 21.55 | 1086 |
| ov20 | 70.32 | 34.71 | 1009 |

##### set_c

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| ov00 | 16.45 | 16.38 | 996 |

##### set_d

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| snr10 | 19.28 | 19.13 | 1007 |
| snr15 | 16.43 | 16.31 | 1011 |
| snr20 | 16.53 | 16.42 | 1034 |

#### tcpWER / cpWER — **ohnn** · **oracle**

tcpWER% = time-constrained min-permutation WER · cpWER% = concatenated min-permutation WER. Lower is better.

##### set_a

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| ov00 | 17.23 | 17.14 | 1628 |

##### set_b

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| ov00 | 18.70 | 18.61 | 1587 |
| ov05 | 33.63 | 23.06 | 1407 |
| ov20 | 68.46 | 33.89 | 1427 |

##### set_c

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| ov00 | 17.67 | 17.58 | 1426 |

##### set_d

| condition | tcpWER% | cpWER% | n |
|---|---|---|---|
| snr10 | 26.87 | 26.61 | 1407 |
| snr15 | 22.56 | 22.35 | 1422 |
| snr20 | 21.99 | 21.83 | 1408 |

---

# 4. UAR — emotion preservation (emotion2vec)
#### UAR (emotion2vec) — **before** (un-anonymized baseline)

UA% = unweighted avg recall (UAR, macro) · WA% = weighted accuracy. 4-class and 6-class. Shared baseline for all engines. Higher = emotion better preserved.

##### set_a

| metric | 4-class | 6-class | n(turns) |
|---|---|---|---|
| UA (UAR) | 38.5 | 28.9 | 21108 |
| WA (acc) | 69.3 | 68.7 | 21108 |

##### set_b_ov00

| metric | 4-class | 6-class | n(turns) |
|---|---|---|---|
| UA (UAR) | 38.5 | 28.9 | 21108 |
| WA (acc) | 69.2 | 68.7 | 21108 |

##### set_b_ov05

| metric | 4-class | 6-class | n(turns) |
|---|---|---|---|
| UA (UAR) | 38.9 | 29.1 | 21108 |
| WA (acc) | 70.4 | 69.9 | 21108 |

##### set_b_ov20

| metric | 4-class | 6-class | n(turns) |
|---|---|---|---|
| UA (UAR) | 38.1 | 28.5 | 21108 |
| WA (acc) | 72.2 | 71.7 | 21108 |

##### set_c_ov00

| metric | 4-class | 6-class | n(turns) |
|---|---|---|---|
| UA (UAR) | 49.3 | 41.7 | 21108 |
| WA (acc) | 71.8 | 71.1 | 21108 |

##### set_d_snr10

| metric | 4-class | 6-class | n(turns) |
|---|---|---|---|
| UA (UAR) | 48.8 | 39.8 | 21108 |
| WA (acc) | 74.0 | 73.1 | 21108 |

##### set_d_snr15

| metric | 4-class | 6-class | n(turns) |
|---|---|---|---|
| UA (UAR) | 48.9 | 39.8 | 21108 |
| WA (acc) | 73.9 | 73.0 | 21108 |

##### set_d_snr20

| metric | 4-class | 6-class | n(turns) |
|---|---|---|---|
| UA (UAR) | 49.2 | 39.9 | 21108 |
| WA (acc) | 73.7 | 72.8 | 21108 |

#### UAR (emotion2vec) — **selection** · **diar_mask**

UA = unweighted avg recall (macro) = UAR · WA = accuracy. 4cl folds surprise→happy, fearful→sad. Higher = better preservation.

##### set_a

| dataset | 4cl UA | 4cl WA | 6cl UA | 6cl WA | n turns |
|---|---|---|---|---|---|
| Overall | 34.9 | 59.3 | 25.5 | 58.8 | 21108 |
| aci_bench | 34.9 | 56.6 | 25.8 | 56.4 | 6865 |
| mts_dialog | 34.7 | 60.6 | 25.2 | 60.0 | 14243 |

##### set_b_ov00

| dataset | 4cl UA | 4cl WA | 6cl UA | 6cl WA | n turns |
|---|---|---|---|---|---|
| Overall | 35.4 | 59.4 | 25.7 | 58.9 | 21108 |
| aci_bench | 34.9 | 56.5 | 25.7 | 56.2 | 6865 |
| mts_dialog | 35.4 | 60.8 | 25.5 | 60.2 | 14243 |

##### set_b_ov05

| dataset | 4cl UA | 4cl WA | 6cl UA | 6cl WA | n turns |
|---|---|---|---|---|---|
| Overall | 34.1 | 57.3 | 24.9 | 56.8 | 21108 |
| aci_bench | 32.6 | 54.0 | 24.0 | 53.6 | 6865 |
| mts_dialog | 34.3 | 58.9 | 25.0 | 58.3 | 14243 |

##### set_b_ov20

| dataset | 4cl UA | 4cl WA | 6cl UA | 6cl WA | n turns |
|---|---|---|---|---|---|
| Overall | 28.9 | 48.4 | 21.2 | 48.0 | 21108 |
| aci_bench | 27.5 | 43.4 | 19.6 | 43.0 | 6865 |
| mts_dialog | 29.2 | 50.9 | 21.5 | 50.4 | 14243 |

##### set_c_ov00

| dataset | 4cl UA | 4cl WA | 6cl UA | 6cl WA | n turns |
|---|---|---|---|---|---|
| Overall | 42.8 | 61.0 | 32.0 | 60.3 | 21108 |
| aci_bench | 42.0 | 57.1 | 31.8 | 56.7 | 6865 |
| mts_dialog | 42.7 | 62.8 | 31.8 | 62.1 | 14243 |

##### set_d_snr10

| dataset | 4cl UA | 4cl WA | 6cl UA | 6cl WA | n turns |
|---|---|---|---|---|---|
| Overall | 42.6 | 61.3 | 31.9 | 60.6 | 21108 |
| aci_bench | 40.2 | 56.8 | 30.4 | 56.4 | 6865 |
| mts_dialog | 43.1 | 63.4 | 32.1 | 62.6 | 14243 |

##### set_d_snr15

| dataset | 4cl UA | 4cl WA | 6cl UA | 6cl WA | n turns |
|---|---|---|---|---|---|
| Overall | 42.5 | 62.3 | 31.7 | 61.6 | 21108 |
| aci_bench | 41.5 | 59.0 | 31.5 | 58.6 | 6865 |
| mts_dialog | 42.5 | 63.8 | 31.4 | 63.0 | 14243 |

##### set_d_snr20

| dataset | 4cl UA | 4cl WA | 6cl UA | 6cl WA | n turns |
|---|---|---|---|---|---|
| Overall | 44.2 | 62.7 | 32.8 | 62.0 | 21108 |
| aci_bench | 42.4 | 59.5 | 32.2 | 59.1 | 6865 |
| mts_dialog | 44.4 | 64.2 | 32.7 | 63.4 | 14243 |

#### UAR (emotion2vec) — **selection** · **oracle**

UA = unweighted avg recall (macro) = UAR · WA = accuracy. 4cl folds surprise→happy, fearful→sad. Higher = better preservation.

##### set_a

| dataset | 4cl UA | 4cl WA | 6cl UA | 6cl WA | n turns |
|---|---|---|---|---|---|
| Overall | 34.5 | 56.4 | 25.1 | 55.8 | 21108 |
| aci_bench | 37.8 | 56.9 | 27.4 | 56.5 | 6865 |
| mts_dialog | 33.3 | 56.1 | 24.2 | 55.5 | 14243 |

##### set_b_ov00

| dataset | 4cl UA | 4cl WA | 6cl UA | 6cl WA | n turns |
|---|---|---|---|---|---|
| Overall | 35.1 | 52.9 | 25.7 | 52.3 | 21108 |
| aci_bench | 37.0 | 52.5 | 27.1 | 52.1 | 6865 |
| mts_dialog | 34.2 | 53.1 | 25.2 | 52.3 | 14243 |

##### set_b_ov05

| dataset | 4cl UA | 4cl WA | 6cl UA | 6cl WA | n turns |
|---|---|---|---|---|---|
| Overall | 33.0 | 55.2 | 23.9 | 54.7 | 21108 |
| aci_bench | 34.8 | 54.9 | 24.8 | 54.5 | 6865 |
| mts_dialog | 32.1 | 55.4 | 23.2 | 54.7 | 14243 |

##### set_b_ov20

| dataset | 4cl UA | 4cl WA | 6cl UA | 6cl WA | n turns |
|---|---|---|---|---|---|
| Overall | 30.8 | 52.9 | 22.4 | 52.5 | 21108 |
| aci_bench | 28.3 | 49.4 | 20.1 | 49.1 | 6865 |
| mts_dialog | 31.2 | 54.6 | 22.7 | 54.1 | 14243 |

##### set_c_ov00

| dataset | 4cl UA | 4cl WA | 6cl UA | 6cl WA | n turns |
|---|---|---|---|---|---|
| Overall | 44.1 | 58.6 | 32.6 | 57.9 | 21108 |
| aci_bench | 43.6 | 58.5 | 32.7 | 57.9 | 6865 |
| mts_dialog | 43.8 | 58.7 | 32.2 | 57.8 | 14243 |

##### set_d_snr10

| dataset | 4cl UA | 4cl WA | 6cl UA | 6cl WA | n turns |
|---|---|---|---|---|---|
| Overall | 37.7 | 55.6 | 27.8 | 55.0 | 21108 |
| aci_bench | 35.3 | 53.4 | 26.0 | 53.0 | 6865 |
| mts_dialog | 38.1 | 56.7 | 28.1 | 55.9 | 14243 |

##### set_d_snr15

| dataset | 4cl UA | 4cl WA | 6cl UA | 6cl WA | n turns |
|---|---|---|---|---|---|
| Overall | 40.1 | 57.1 | 29.4 | 56.3 | 21108 |
| aci_bench | 40.8 | 56.5 | 30.6 | 56.1 | 6865 |
| mts_dialog | 39.4 | 57.3 | 28.7 | 56.5 | 14243 |

##### set_d_snr20

| dataset | 4cl UA | 4cl WA | 6cl UA | 6cl WA | n turns |
|---|---|---|---|---|---|
| Overall | 41.3 | 56.9 | 30.6 | 56.2 | 21108 |
| aci_bench | 42.7 | 57.3 | 31.9 | 56.8 | 6865 |
| mts_dialog | 40.4 | 56.8 | 29.9 | 55.9 | 14243 |

#### UAR (emotion2vec) — **mcadams** · **diar_mask**

UA% = unweighted avg recall (UAR, macro) · WA% = weighted accuracy. 4-class and 6-class. Higher is better.

##### set_a

| metric | 4-class | 6-class | n(turns) |
|---|---|---|---|
| UA (UAR) | 35.7 | 27.4 | 21108 |
| WA (acc) | 53.9 | 53.3 | 21108 |

##### set_b_ov00

| metric | 4-class | 6-class | n(turns) |
|---|---|---|---|
| UA (UAR) | 35.8 | 27.2 | 21108 |
| WA (acc) | 53.8 | 53.2 | 21108 |

##### set_b_ov05

| metric | 4-class | 6-class | n(turns) |
|---|---|---|---|
| UA (UAR) | 36.3 | 27.1 | 21108 |
| WA (acc) | 55.9 | 55.3 | 21108 |

##### set_b_ov20

| metric | 4-class | 6-class | n(turns) |
|---|---|---|---|
| UA (UAR) | 33.0 | 24.0 | 21108 |
| WA (acc) | 58.6 | 58.0 | 21108 |

##### set_c_ov00

| metric | 4-class | 6-class | n(turns) |
|---|---|---|---|
| UA (UAR) | 42.8 | 35.4 | 21108 |
| WA (acc) | 55.5 | 54.9 | 21108 |

##### set_d_snr10

| metric | 4-class | 6-class | n(turns) |
|---|---|---|---|
| UA (UAR) | 42.7 | 34.7 | 21108 |
| WA (acc) | 58.2 | 57.4 | 21108 |

##### set_d_snr15

| metric | 4-class | 6-class | n(turns) |
|---|---|---|---|
| UA (UAR) | 42.3 | 34.3 | 21108 |
| WA (acc) | 58.3 | 57.4 | 21108 |

##### set_d_snr20

| metric | 4-class | 6-class | n(turns) |
|---|---|---|---|
| UA (UAR) | 42.8 | 35.1 | 21108 |
| WA (acc) | 57.7 | 57.0 | 21108 |

#### UAR (emotion2vec) — **mcadams** · **oracle**

UA% = unweighted avg recall (UAR, macro) · WA% = weighted accuracy. 4-class and 6-class. Higher is better.

##### set_a

| metric | 4-class | 6-class | n(turns) |
|---|---|---|---|
| UA (UAR) | 34.8 | 26.6 | 21108 |
| WA (acc) | 50.6 | 49.9 | 21108 |

##### set_b_ov00

| metric | 4-class | 6-class | n(turns) |
|---|---|---|---|
| UA (UAR) | 35.3 | 26.6 | 21108 |
| WA (acc) | 50.7 | 50.0 | 21108 |

##### set_b_ov05

| metric | 4-class | 6-class | n(turns) |
|---|---|---|---|
| UA (UAR) | 34.2 | 25.3 | 21108 |
| WA (acc) | 53.1 | 52.4 | 21108 |

##### set_b_ov20

| metric | 4-class | 6-class | n(turns) |
|---|---|---|---|
| UA (UAR) | 33.4 | 24.7 | 21108 |
| WA (acc) | 58.9 | 58.4 | 21108 |

##### set_c_ov00

| metric | 4-class | 6-class | n(turns) |
|---|---|---|---|
| UA (UAR) | 40.3 | 32.9 | 21108 |
| WA (acc) | 52.6 | 51.8 | 21108 |

##### set_d_snr10

| metric | 4-class | 6-class | n(turns) |
|---|---|---|---|
| UA (UAR) | 37.9 | 30.5 | 21108 |
| WA (acc) | 53.3 | 52.3 | 21108 |

##### set_d_snr15

| metric | 4-class | 6-class | n(turns) |
|---|---|---|---|
| UA (UAR) | 41.0 | 32.8 | 21108 |
| WA (acc) | 53.2 | 52.3 | 21108 |

##### set_d_snr20

| metric | 4-class | 6-class | n(turns) |
|---|---|---|---|
| UA (UAR) | 39.7 | 32.3 | 21108 |
| WA (acc) | 53.6 | 52.7 | 21108 |

---

# 5. DER — Diarization Error Rate (diarizability)
## DER — Diarization Error Rate (all engines × {diar, tse} × all sets)

DER% / JER% — collar 0, overlaps scored, time-weighted (dscore, DiariZen hyps vs energy-trimmed GT ref). Lower = diarization better preserved. `diar` = diar_mask, `tse` = oracle (held-out real enrollment). Per dataset: mts_dialog / aci_bench.

> **Coverage (read before using):**
> - ✅ **asrbn, mcadams** — full set_a/b/c (set_b = ov00+ov05+ov20, n=4503/381) **and** set_d. Diarized this session from the unified `eer_data` trees, incl. the 62 regenerated 3-speaker dialogs (the silence bug `pipeline.py:642` is fixed).
> - ✅ **set_d** — all 4 engines × {diar, tse}. (oracle had 17–30 still-silent set_d dialogs/tree excluded — same bug, not regenerated.)
> - ⚠️ **selection, ohnn (set_a/b/c)** — PARTIAL. `diar`: set_a/c full + **set_b is overlap_00 only** (n=1501/127). `tse`: **only set_b/overlap_00** — set_a/c tse + set_b overlaps were never diarized (the original DER run was hard-coded to set_a/c). To complete: diarize selection/ohnn a/b/c from `eer_data` like asrbn/mcadams.
> - ✅ **before** = originals (DiariZen on un-anonymized mixtures).

## set_a

| engine · variant | DER mts | JER mts | DER aci | JER aci | n (mts/aci) |
|---|---|---|---|---|---|
| before | 23.81 | 31.33 | 17.88 | 21.74 | 1501/127 |
| selection · diar | 24.24 | 36.12 | 23.57 | 25.42 | 1501/127 |
| mcadams · diar | 26.39 | 32.49 | 23.43 | 30.06 | 1501/127 |
| mcadams · tse | 36.21 | 40.13 | 31.63 | 39.38 | 1501/127 |
| asrbn · diar | 23.90 | 31.79 | 19.27 | 22.09 | 1501/127 |
| asrbn · tse | 41.72 | 50.94 | 35.97 | 48.32 | 1501/127 |
| ohnn · diar | 30.58 | 38.90 | 25.55 | 31.26 | 1501/127 |

## set_b

| engine · variant | DER mts | JER mts | DER aci | JER aci | n (mts/aci) |
|---|---|---|---|---|---|
| before | 25.92 | 27.46 | 24.56 | 23.43 | 4503/381 |
| selection · diar | 24.02 | 35.75 | 24.68 | 25.65 | 1501/127 |
| selection · tse | 40.03 | 55.67 | 36.27 | 53.18 | 1501/127 |
| mcadams · diar | 31.91 | 32.06 | 33.44 | 29.95 | 4503/381 |
| mcadams · tse | 38.28 | 34.99 | 41.84 | 33.93 | 4503/381 |
| asrbn · diar | 32.48 | 33.61 | 36.72 | 31.20 | 4503/381 |
| asrbn · tse | 38.95 | 38.56 | 43.39 | 36.08 | 4503/381 |
| ohnn · diar | 28.53 | 37.52 | 26.62 | 32.79 | 1501/127 |
| ohnn · tse | 39.53 | 53.86 | 33.04 | 48.93 | 1501/127 |

## set_c

| engine · variant | DER mts | JER mts | DER aci | JER aci | n (mts/aci) |
|---|---|---|---|---|---|
| before | 25.71 | 26.77 | 24.82 | 23.41 | 4503/381 |
| selection · diar | 23.04 | 34.72 | 24.73 | 24.81 | 1501/127 |
| mcadams · diar | 25.89 | 31.06 | 22.27 | 28.58 | 1501/127 |
| mcadams · tse | 35.21 | 39.39 | 31.11 | 39.52 | 1501/127 |
| asrbn · diar | 23.81 | 31.13 | 19.10 | 21.75 | 1501/127 |
| asrbn · tse | 41.77 | 51.50 | 35.30 | 48.48 | 1501/127 |
| ohnn · diar | 30.23 | 37.96 | 26.45 | 32.03 | 1501/127 |

## set_d

| engine · variant | DER mts | JER mts | DER aci | JER aci | n (mts/aci) |
|---|---|---|---|---|---|
| before | 43.33 | 26.06 | 52.34 | 24.92 | 13509/1143 |
| selection · diar | 58.46 | 36.07 | 88.25 | 29.25 | 4503/381 |
| selection · tse | 69.26 | 52.13 | 118.20 | 49.15 | 4483/381 |
| mcadams · diar | 70.23 | 38.55 | 73.03 | 40.49 | 4503/381 |
| mcadams · tse | 70.72 | 42.72 | 93.31 | 43.79 | 4473/381 |
| asrbn · diar | 64.89 | 37.66 | 73.21 | 35.61 | 4503/381 |
| asrbn · tse | 74.82 | 51.04 | 96.96 | 51.83 | 4483/381 |
| ohnn · diar | 62.42 | 39.17 | 96.12 | 32.33 | 4503/381 |
| ohnn · tse | 69.19 | 51.96 | 111.95 | 48.82 | 4486/381 |

---

