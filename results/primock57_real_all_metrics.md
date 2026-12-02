# PriMock57 (REAL) — All Metrics

**Dataset:** real PriMock57 recordings (57 dialogs, doctor+patient). EER/WER/tcpWER and DER computed with the scripts in this repository.

## EER — ECAPA-TDNN  (OO / OA / AA, %)
| Variant | OO | OA | AA |
|---|---|---|---|
| Selection · diar | 4.12 | 46.56 | 8.33 |
| Selection · TSE | 4.12 | 43.33 | 10.0 |
| McAdams · diar | 4.12 | 26.68 | 3.33 |
| McAdams · TSE | 4.12 | 20.0 | 6.68 |
| ASR-BN · diar | 4.12 | 46.6 | 2.5 |
| ASR-BN · TSE | 4.12 | 45.96 | 7.37 |
| OHNN · diar | 4.12 | 24.17 | 3.33 |
| OHNN · TSE | 4.12 | 25.0 | 4.17 |

## EER — WavLM-Large  (OO / OA / AA, %)
| Variant | OO | OA | AA |
|---|---|---|---|
| Selection · diar | 9.17 | 13.52 | 10.0 |
| Selection · TSE | 9.17 | 16.67 | 9.17 |
| McAdams · diar | 9.17 | 39.17 | 7.5 |
| McAdams · TSE | 9.17 | 32.5 | 10.0 |
| ASR-BN · diar | 9.17 | 31.71 | 7.5 |
| ASR-BN · TSE | 9.17 | 34.17 | 10.0 |
| OHNN · diar | 9.17 | 15.83 | 9.17 |
| OHNN · TSE | 9.17 | 15.0 | 9.8 |

## WER / CER  (corpus-mean %, n=57)
| Variant | WER % | CER % |
|---|---|---|
| original (no anon) | 13.57 | 12.94 |
| Selection · diar | 21.68 | 18.04 |
| Selection · TSE | 27.63 | 22.51 |
| McAdams · diar | 28.43 | 24.52 |
| McAdams · TSE | 28.47 | 25.02 |
| ASR-BN · diar | 46.11 | 34.55 |
| ASR-BN · TSE | 51.4 | 38.82 |
| OHNN · diar | 22.53 | 18.47 |
| OHNN · TSE | 26.7 | 21.84 |

## tcpWER / cpWER  (corpus-mean %, n=57)
| Variant | tcpWER % | cpWER % |
|---|---|---|
| original (no anon) | 17.46 | 17.25 |
| Selection · diar | 24.4 | 24.16 |
| Selection · TSE | 30.77 | 30.45 |
| McAdams · diar | 30.96 | 30.67 |
| McAdams · TSE | 31.36 | 31.07 |
| ASR-BN · diar | 47.98 | 47.57 |
| ASR-BN · TSE | 53.4 | 52.94 |
| OHNN · diar | 25.58 | 25.32 |
| OHNN · TSE | 29.61 | 29.29 |

## DER / JER  (DiariZen, collar 0, %)  — *from source CSVs*
| Variant | DER % | JER % | n |
|---|---|---|---|
| original (no anon) | 17.66 | 18.22 | 57 |
| Selection · diar | 37.11 | 37.63 | 57 |
| Selection · TSE | 46.24 | 56.04 | 57 |
| McAdams · diar | 29.44 | 33.77 | 57 |
| McAdams · TSE | 31.53 | 37.23 | 57 |
| ASR-BN · diar | 27.95 | 30.40 | 57 |
| ASR-BN · TSE | 41.35 | 48.25 | 57 |
| OHNN · diar | 44.61 | 63.78 | 57 |
| OHNN · TSE | 43.84 | 61.75 | 57 |
