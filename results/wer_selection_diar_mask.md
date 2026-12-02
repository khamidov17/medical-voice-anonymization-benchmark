> Coverage: set_a/set_b·ov00/set_c = full 1628; set_b ov05/ov20 + set_d snr10/15/20 = ~820 each (one WER shard failed — re-scoring the other half).

# WER / CER — **selection** · **diar_mask**

WER% = word error rate (normalized) · WERc% = clinical-strict · CER% = char error rate. Lower is better.

## set_a

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| ov00 | 3.98 | 12.53 | 3.74 | 1628 |

## set_b

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| ov00 | 4.04 | 12.57 | 3.79 | 1628 |
| ov05 | 10.72 | 19.77 | 10.21 | 822 |
| ov20 | 21.17 | 30.58 | 19.04 | 807 |

## set_c

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| ov00 | 3.89 | 12.36 | 3.61 | 1628 |

## set_d

| condition | WER% | WERc% | CER% | n |
|---|---|---|---|---|
| snr10 | 8.86 | 17.97 | 7.59 | 820 |
| snr15 | 6.54 | 15.61 | 5.89 | 811 |
| snr20 | 4.93 | 13.17 | 4.33 | 825 |
