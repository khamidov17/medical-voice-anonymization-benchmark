# DER — Diarization Error Rate (all engines × {diar, tse} × all sets)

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
