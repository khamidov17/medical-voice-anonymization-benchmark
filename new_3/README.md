# new_3 — three additional anonymization engines

Self-contained add-on for **McAdams (DSP)**, **ASR-BN (neural bottleneck)**, and
**Seed-VC (diffusion)**. Nothing under `src/medical_bench` is modified.

These are three more single-speaker anonymizers, dropped into the *same*
diarize → anonymize-per-speaker → remix pipeline the project already uses for
`selection` and `ohnn`. We reuse that pipeline read-only: `process_dialog`
already accepts an injectable `wrapper`, so `run_new3.py` passes a `New3Wrapper`
and changes nothing else. Outputs are written under the same naming scheme
(`{variant}[_enroll]_{engine}/…`), so the existing eval harnesses work unchanged.

## Layout

```
new_3/
├── run_new3.py              # driver — reuses existing pipeline, injects New3Wrapper
├── new3_wrapper.py          # engine dispatch: mcadams in-process; asrbn/seedvc daemons
├── engines/
│   ├── mcadams.py           # verbatim VPC anonym_v2 + seed→coeff + anonymize_file
│   ├── asrbn_daemon.py      # SA-toolkit anonymization model, stdin protocol
│   └── seedvc_daemon.py     # seed-vc convert_voice_with_streaming(anonymization_only=True)
├── setup/{setup_asrbn.sh,setup_seedvc.sh}
├── requirements-asrbn.txt   requirements-seedvc.txt
├── smoke_test_mcadams.py    # local end-to-end test (no GPU) — PASSING
└── eval/EVAL.md             # how to score the outputs with existing harnesses
```

## Engines

| engine | how it anonymizes | model | compute | daemon? |
|---|---|---|---|---|
| `mcadams` | LPC pole-angle shift (formant warp) | none | CPU | no — in-process |
| `asrbn` | strip identity at wav2vec2-VQ bottleneck, re-render via HiFiGAN | `hifigan_bn_tdnnf_wav2vec2_vq_48_v1` (torch.hub) | GPU | yes |
| `seedvc` | diffusion VC toward an "average voice" | seed-vc v2 CFM+AR (HF auto-dl) | GPU | yes |

Seeds are taken from the existing pipeline (`_seed_for(dialog, variant, speaker)`),
so every method is deterministic and reproducible:
- mcadams → McAdams coefficient in [0.5, 0.9);
- asrbn → random target speaker pick (`random_per_utt`);
- seedvc → torch/np RNG for the diffusion/AR sampling.

## Run

Coverage to match the current reported results: variants `diar_mask` + `oracle`
(`heldout_real`); sets `set_a`, `set_b/overlap_00`, `set_c/overlap_00`.

```bash
# 1. McAdams — no setup needed, runs in the main pipeline venv (needs librosa/scipy/soundfile).
python new_3/run_new3.py --engine mcadams --variant diar_mask \
    --include-prefix set_a,set_b/overlap_00,set_c/overlap_00
python new_3/run_new3.py --engine mcadams --variant oracle --enroll heldout_real \
    --include-prefix set_a,set_b/overlap_00,set_c/overlap_00

# 2. ASR-BN — one-time setup, then run with the engine venv.
bash new_3/setup/setup_asrbn.sh                       # creates new_3/venvs/asrbn
python new_3/run_new3.py --engine asrbn --variant diar_mask \
    --asrbn-python new_3/venvs/asrbn/bin/python \
    --include-prefix set_a,set_b/overlap_00,set_c/overlap_00
python new_3/run_new3.py --engine asrbn --variant oracle --enroll heldout_real \
    --asrbn-python new_3/venvs/asrbn/bin/python --include-prefix ...

# 3. Seed-VC — one-time setup (clones repo, downloads checkpoints), then run.
bash new_3/setup/setup_seedvc.sh                      # repo→new_3/third_party/seed-vc, venv→new_3/venvs/seedvc
python new_3/run_new3.py --engine seedvc --variant diar_mask \
    --seedvc-python new_3/venvs/seedvc/bin/python \
    --seedvc-repo new_3/third_party/seed-vc --include-prefix ...
```

Sharding (`--shard/--num-shards`), `--diar-cache-root`, `--temp-root`, and
`--force` behave exactly as in `scripts/run_anon.py`. Reuse the existing
`--diar-cache-root` so diarization isn't recomputed per engine.

## Status / verification

- **McAdams**: implemented and **verified end-to-end locally** (`smoke_test_mcadams.py`
  passes: finite, length-preserving, non-silent, changed output; deterministic
  in-range coefficient). Ready to run the full pipeline as-is.
- **ASR-BN / Seed-VC**: code complete and cross-checked line-by-line against the
  real upstream sources. Fixes applied from that cross-check:
  - asrbn: f0 now computed as upstream does — `model.get_f0(Wav(audio))` with the
    verbatim `Wav` wrapper class (not a bare tensor); constant-mode target defaults
    to `"6081"` (the VPC fixed speaker); targets via `model.spk`.
  - seedvc: `_build_wrapper` now mirrors `inference_v2.load_v2_models` exactly —
    `to(device)` → `eval()` → `setup_ar_caches(max_batch_size=1, max_seq_len=4096,
    dtype, device)` (the AR-cache setup is a hard inference requirement that was
    missing); `load_checkpoints` called cfm-first.
  They still need a GPU + checkpoint downloads, so final confirmation comes from the
  setup scripts' on-box smoke checks (model load + speaker enumeration / checkpoint
  load). Two spots remain version-sensitive and are defensively coded / flagged
  in-file: `asrbn_daemon._possible_targets()` (target-id enumeration) and
  `seedvc_daemon._to_wav()` (the `full_audio` tuple format — confirmed `(sr, float32
  ndarray)` against upstream).

## Notes

- The orchestrator passes `cloned_anon_root=REPO` only to satisfy the existing
  wrapper signature; `New3Wrapper` ignores it.
- asrbn/seedvc daemons load the model once per worker and stay warm — never invoke
  the upstream CLIs per-wav (that would reload the model every dialog).
