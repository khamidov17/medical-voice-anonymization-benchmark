> Coverage: all n=1628 except set_b/ov05=1627 (1 short clip skipped). WER/CER/tcpWER mean per-dialog, parakeet-tdt-0.6b-v3. set_d tcpWER via patched set_d branch.

# WER / CER / tcpWER — **mcadams** · **diar_mask**

WER% = word error rate (normalized) · WERc% = clinical-strict · CER% = char error rate · tcpWER% = time-constrained cpWER. Lower is better.

## set_a

| condition | WER% | WERc% | CER% | tcpWER% | n |
|---|---|---|---|---|---|
| ov00 | 6.35 | 14.62 | 5.44 | 18.25 | 1628 |

## set_b

| condition | WER% | WERc% | CER% | tcpWER% | n |
|---|---|---|---|---|---|
| ov00 | 6.32 | 14.54 | 5.33 | 18.27 | 1628 |
| ov05 | 8.32 | 16.85 | 7.24 | 32.52 | 1627 |
| ov20 | 18.27 | 26.76 | 16.68 | 67.85 | 1628 |

## set_c

| condition | WER% | WERc% | CER% | tcpWER% | n |
|---|---|---|---|---|---|
| ov00 | 6.20 | 14.37 | 5.23 | 18.68 | 1628 |

## set_d

| condition | WER% | WERc% | CER% | tcpWER% | n |
|---|---|---|---|---|---|
| snr10 | 9.41 | 17.59 | 7.96 | 19.39 | 1628 |
| snr15 | 7.97 | 16.23 | 6.66 | 17.74 | 1628 |
| snr20 | 6.92 | 15.23 | 5.84 | 18.21 | 1628 |
