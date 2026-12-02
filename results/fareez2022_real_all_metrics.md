# Fareez2022 (REAL) — All Metrics

**Dataset:** real Fareez2022 recordings (272 dialogs; DER n=270 after excluding RES0002/RES0054 = no usable turns). EER/WER/tcpWER and DER computed with the scripts in this repository.

## EER — ECAPA-TDNN  (OO / OA / AA, %)
| Variant | OO | OA | AA |
|---|---|---|---|
| Selection · diar | 7.02 | 47.39 | 17.29 |
| Selection · TSE | 7.02 | 50.0 | 18.32 |
| McAdams · diar | 7.02 | 30.69 | 4.97 |
| McAdams · TSE | 7.02 | 29.94 | 9.21 |
| ASR-BN · diar | 7.02 | 45.55 | 2.57 |
| ASR-BN · TSE | 7.02 | 46.75 | 7.88 |
| OHNN · diar | 7.02 | 31.35 | 6.34 |
| OHNN · TSE | 7.02 | 33.56 | 6.68 |

## EER — WavLM-Large  (OO / OA / AA, %)
| Variant | OO | OA | AA |
|---|---|---|---|
| Selection · diar | 12.99 | 17.51 | 14.55 |
| Selection · TSE | 12.99 | 18.12 | 14.04 |
| McAdams · diar | 12.99 | 37.16 | 9.59 |
| McAdams · TSE | 12.99 | 34.58 | 10.45 |
| ASR-BN · diar | 12.99 | 34.76 | 7.36 |
| ASR-BN · TSE | 12.99 | 36.13 | 11.27 |
| OHNN · diar | 12.99 | 17.65 | 11.67 |
| OHNN · TSE | 12.99 | 19.37 | 11.3 |

## WER / CER  (corpus-mean %, n=272)
| Variant | WER % | CER % |
|---|---|---|
| original (no anon) | 17.44 | 12.83 |
| Selection · diar | 22.52 | 15.97 |
| Selection · TSE | 31.14 | 23.74 |
| McAdams · diar | 32.32 | 24.61 |
| McAdams · TSE | 36.15 | 29.13 |
| ASR-BN · diar | 42.86 | 29.1 |
| ASR-BN · TSE | 50.99 | 36.9 |
| OHNN · diar | 23.28 | 16.43 |
| OHNN · TSE | 31.0 | 23.49 |

## tcpWER / cpWER  (corpus-mean %, n=272)
| Variant | tcpWER % | cpWER % |
|---|---|---|
| original (no anon) | 21.26 | 20.22 |
| Selection · diar | 25.67 | 24.56 |
| Selection · TSE | 32.6 | 31.51 |
| McAdams · diar | 35.31 | 34.12 |
| McAdams · TSE | 37.75 | 36.58 |
| ASR-BN · diar | 45.01 | 43.96 |
| ASR-BN · TSE | 52.22 | 51.16 |
| OHNN · diar | 26.44 | 25.32 |
| OHNN · TSE | 32.39 | 31.28 |

## DER / JER  (DiariZen, collar 0, %)  — *from source CSVs*
| Variant | DER % | JER % | n |
|---|---|---|---|
| original (no anon) | 22.93 | 22.64 | 270 |
| Selection · diar | 41.44 | 41.47 | 270 |
| Selection · TSE | 58.27 | 64.63 | 268 |
| McAdams · diar | 38.13 | 41.38 | 270 |
| McAdams · TSE | 45.07 | 49.37 | 267 |
| ASR-BN · diar | 30.66 | 31.42 | 270 |
| ASR-BN · TSE | 51.66 | 57.87 | 268 |
| OHNN · diar | 45.44 | 58.92 | 270 |
| OHNN · TSE | 49.34 | 59.79 | 268 |
