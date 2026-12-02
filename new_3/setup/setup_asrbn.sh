#!/usr/bin/env bash
# Create the ASR-BN engine venv and pre-fetch the SA-toolkit anonymization model.
# Run on the GPU box. Usage: bash setup_asrbn.sh [/path/to/new_3/venvs/asrbn]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${1:-$HERE/venvs/asrbn}"
# Force a known-good CUDA torch for the RTX 3090s (override TORCH_INDEX for other CUDA).
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu118}"
TORCH_SPEC="${TORCH_SPEC:-torch torchaudio}"

python3 -m venv "$VENV"
"$VENV/bin/pip" install --upgrade pip
# CUDA torch first (explicit index), then the rest.
"$VENV/bin/pip" install --index-url "$TORCH_INDEX" $TORCH_SPEC
"$VENV/bin/pip" install -r "$HERE/requirements-asrbn.txt"

# Verify CUDA + pre-download + sanity-check the hub model (enumerates target speakers).
ASRBN_TAG="${ASRBN_TAG:-hifigan_bn_tdnnf_wav2vec2_vq_48_v1}" \
"$VENV/bin/python" - <<'PY'
import os, torch
assert torch.cuda.is_available(), "torch reports no CUDA — fix TORCH_INDEX for this box"
print(f"[ok] torch {torch.__version__} CUDA {torch.version.cuda} on {torch.cuda.get_device_name(0)}")
tag = os.environ["ASRBN_TAG"]
m = torch.hub.load("deep-privacy/SA-toolkit", "anonymization",
                   tag_version=tag, exit_if_new_version=False,
                   force_reload=False, trust_repo=True)
for attr in ("spk", "speakers", "spk_list", "target_speakers"):
    v = getattr(m, attr, None)
    if v is not None:
        try:
            ids = list(v.keys()) if hasattr(v, "keys") else list(v)
        except TypeError:
            continue
        if ids:
            print(f"[ok] {len(ids)} target speakers via .{attr}; sample={ids[:3]}")
            break
else:
    print("[WARN] could not enumerate target speakers — adjust _possible_targets() in asrbn_daemon.py")
PY

echo "ASR-BN venv ready: $VENV"
echo "Run: python $HERE/run_new3.py --engine asrbn --variant diar_mask --asrbn-python $VENV/bin/python ..."
