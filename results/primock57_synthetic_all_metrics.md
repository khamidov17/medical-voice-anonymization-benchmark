# PriMock57 (SYNTHETIC) — All Metrics

**Dataset:** synthetic XTTS PriMock57 (57 dialogs, 2 spk). n=57/condition. All numbers from source files.

## EER — ECAPA-TDNN  (OO / OA / AA, %)
| Variant | OO | OA | AA |
|---|---|---|---|
| Selection · diar | 0.0 | 66.56 | 11.91 |
| Selection · TSE | 0.0 | 65.33 | 25.1 |
| McAdams · diar | 0.0 | 17.33 | 27.87 |
| McAdams · TSE | 0.0 | 17.12 | 22.67 |
| ASR-BN · diar | 0.0 | 50.88 | 45.08 |
| ASR-BN · TSE | 0.0 | 50.8 | 46.73 |
| OHNN · diar | 0.0 | 30.67 | 13.46 |
| OHNN · TSE | 0.0 | 37.33 | 17.33 |

## EER — WavLM-Large  (OO / OA / AA, %)
| Variant | OO | OA | AA |
|---|---|---|---|
| Selection · diar | 10.88 | 22.67 | 16.0 |
| Selection · TSE | 10.88 | 22.67 | 19.96 |
| McAdams · diar | 10.88 | 16.26 | 17.03 |
| McAdams · TSE | 10.88 | 18.67 | 17.38 |
| ASR-BN · diar | 10.88 | 38.67 | 38.58 |
| ASR-BN · TSE | 10.88 | 44.0 | 45.33 |
| OHNN · diar | 10.88 | 20.32 | 16.0 |
| OHNN · TSE | 10.88 | 18.67 | 18.67 |

## WER / CER  (corpus-mean %, n=57)
| Variant | WER % | CER % |
|---|---|---|
| Selection · diar | 21.33 | 21.91 |
| Selection · TSE | 23.32 | 23.3 |
| McAdams · diar | 22.55 | 22.82 |
| McAdams · TSE | 24.76 | 24.47 |
| ASR-BN · diar | 27.67 | 25.15 |
| ASR-BN · TSE | 29.8 | 26.69 |
| OHNN · diar | 21.61 | 22.18 |
| OHNN · TSE | 22.4 | 22.72 |

## tcpWER / cpWER  (corpus-mean %, n=57)
| Variant | tcpWER % | cpWER % |
|---|---|---|
| Selection · diar | 23.7 | 23.25 |
| Selection · TSE | 25.5 | 24.94 |
| McAdams · diar | 24.76 | 24.19 |
| McAdams · TSE | 27.21 | 26.48 |
| ASR-BN · diar | 29.21 | 28.59 |
| ASR-BN · TSE | 31.53 | 30.77 |
| OHNN · diar | 23.94 | 23.5 |
| OHNN · TSE | 24.67 | 24.19 |

## DER / JER  (DiariZen, collar 0, %, n=57)
| Variant | DER % | JER % |
|---|---|---|
| original | 19.08 | 18.81 |
| Selection · diar | 26.13 | 28.09 |
| Selection · TSE | 41.52 | 49.25 |
| McAdams · diar | 22.87 | 23.38 |
| McAdams · TSE | 30.58 | 32.78 |
| ASR-BN · diar | 23.02 | 22.93 |
| ASR-BN · TSE | 34.51 | 40.85 |
| OHNN · diar | 33.56 | 36.22 |
| OHNN · TSE | 38.69 | 46.29 |
