> Coverage: all n=1628 except set_b/ov05=1627 (1 short clip skipped). WER/CER/tcpWER mean per-dialog, parakeet-tdt-0.6b-v3. set_d tcpWER via patched set_d branch.

# WER / CER / tcpWER — **mcadams** · **oracle**

WER% = word error rate (normalized) · WERc% = clinical-strict · CER% = char error rate · tcpWER% = time-constrained cpWER. Lower is better.

## set_a

| condition | WER% | WERc% | CER% | tcpWER% | n |
|---|---|---|---|---|---|
| ov00 | 9.70 | 17.90 | 8.71 | 20.43 | 1628 |

## set_b

| condition | WER% | WERc% | CER% | tcpWER% | n |
|---|---|---|---|---|---|
| ov00 | 9.92 | 18.19 | 8.89 | 20.54 | 1628 |
| ov05 | 11.58 | 20.01 | 10.54 | 34.06 | 1627 |
| ov20 | 20.29 | 28.83 | 18.67 | 68.41 | 1628 |

## set_c

| condition | WER% | WERc% | CER% | tcpWER% | n |
|---|---|---|---|---|---|
| ov00 | 9.76 | 17.90 | 8.69 | 20.89 | 1628 |

## set_d

| condition | WER% | WERc% | CER% | tcpWER% | n |
|---|---|---|---|---|---|
| snr10 | 17.19 | 25.05 | 15.01 | 25.56 | 1628 |
| snr15 | 13.75 | 21.73 | 12.04 | 22.34 | 1628 |
| snr20 | 12.23 | 20.30 | 10.71 | 21.84 | 1628 |
