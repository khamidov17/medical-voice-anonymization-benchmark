# Fareez2022 (SYNTHETIC) — All Metrics

**Dataset:** synthetic XTTS Fareez2022 (270 dialogs, 2 spk). n=270/condition. All numbers from source files.

## EER — ECAPA-TDNN  (OO / OA / AA, %)
| Variant | OO | OA | AA |
|---|---|---|---|
| Selection · diar | 0.0 | 63.09 | 3.64 |
| Selection · TSE | 0.0 | 59.91 | 14.98 |
| McAdams · diar | 0.0 | 21.13 | 18.22 |
| McAdams · TSE | 0.0 | 19.82 | 15.95 |
| ASR-BN · diar | 0.0 | 50.57 | 48.47 |
| ASR-BN · TSE | 0.0 | 50.11 | 45.79 |
| OHNN · diar | 0.0 | 34.37 | 8.66 |
| OHNN · TSE | 0.0 | 35.31 | 9.99 |

## EER — WavLM-Large  (OO / OA / AA, %)
| Variant | OO | OA | AA |
|---|---|---|---|
| Selection · diar | 7.49 | 16.59 | 12.72 |
| Selection · TSE | 7.49 | 17.08 | 15.48 |
| McAdams · diar | 7.49 | 12.71 | 12.76 |
| McAdams · TSE | 7.49 | 13.21 | 12.53 |
| ASR-BN · diar | 7.49 | 36.45 | 39.87 |
| ASR-BN · TSE | 7.49 | 34.85 | 36.27 |
| OHNN · diar | 7.49 | 14.81 | 11.39 |
| OHNN · TSE | 7.49 | 14.53 | 13.41 |

## WER / CER  (corpus-mean %, n=270)
| Variant | WER % | CER % |
|---|---|---|
| Selection · diar | 20.85 | 20.31 |
| Selection · TSE | 22.9 | 21.62 |
| McAdams · diar | 22.33 | 21.53 |
| McAdams · TSE | 23.3 | 22.41 |
| ASR-BN · diar | 26.37 | 23.01 |
| ASR-BN · TSE | 28.13 | 24.4 |
| OHNN · diar | 21.1 | 20.58 |
| OHNN · TSE | 21.67 | 20.86 |

## tcpWER / cpWER  (corpus-mean %, n=270)
| Variant | tcpWER % | cpWER % |
|---|---|---|
| Selection · diar | 26.66 | 25.95 |
| Selection · TSE | 28.51 | 27.66 |
| McAdams · diar | 28.32 | 27.51 |
| McAdams · TSE | 29.37 | 28.4 |
| ASR-BN · diar | 31.44 | 30.62 |
| ASR-BN · TSE | 33.82 | 32.87 |
| OHNN · diar | 26.86 | 26.16 |
| OHNN · TSE | 27.43 | 26.68 |

## DER / JER  (DiariZen, collar 0, %, n=270)
| Variant | DER % | JER % |
|---|---|---|
| original | 14.76 | 15.19 |
| Selection · diar | 22.69 | 25.72 |
| Selection · TSE | 37.56 | 45.30 |
| McAdams · diar | 22.35 | 23.68 |
| McAdams · TSE | 28.52 | 30.68 |
| ASR-BN · diar | 21.26 | 22.39 |
| ASR-BN · TSE | 30.21 | 36.04 |
| OHNN · diar | 31.76 | 34.79 |
| OHNN · TSE | 34.10 | 41.90 |
