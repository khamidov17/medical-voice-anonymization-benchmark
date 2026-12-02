# Evaluating the new_3 engines

The new engines write to `data/processed/anon/{variant}[_enroll]_{engine}/…`
with the same `dialog.wav` + `timing.json` layout as `selection`/`ohnn`, so the
existing harnesses score them with no changes — only the source/engine name differs.

Engine source names to pass through:
- `diar_mask_mcadams`, `diar_mask_asrbn`, `diar_mask_seedvc`
- `oracle_heldout_real_mcadams` (= `tse_mcadams`), `…_asrbn`, `…_seedvc`

Metrics to reproduce (same as `setb_results.md` / `setac_results.md`):

| metric | harness |
|---|---|
| EER (OO/OA/AA, 2 ASV models) | `scripts/eer_vpc/reduce_eer_vpc.py` (exhaustive) + the two ASV models |
| WER / CER | `scripts/compute_wer.py` |
| tcpWER | `scripts/compute_tcpwer.py` |
| UAR (4- & 6-class) | `scripts/compute_uar.py` (emotion2vec) |
| DER | `scripts/score_der.py` (DiariZen hyp vs trimmed ref) |

Point each harness's `--source` / input-dir at the new engine folders exactly as
done for `tse_selection` etc., then append the rows to the comparison tables so
all five engines sit side by side.

> EER on the oracle set_a/set_c outputs is still a TODO for selection/ohnn
> (see `setac_results.md`); compute it for the new engines at the same time.
