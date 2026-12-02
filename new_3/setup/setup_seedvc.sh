#!/usr/bin/env bash
# Clone seed-vc, create its venv, install deps, pre-fetch default checkpoints.
# Run on the GPU box. Usage: bash setup_seedvc.sh [/path/to/seed-vc] [/path/to/venv]
#
# NOTE: upstream seed-vc requirements.txt ships a self-contradictory torch spec
# (nightly cu126 AND a pinned 2.4.0) and a strict numpy==1.26.4. On an RTX 3090
# (CUDA 11.x) that resolves to a CPU-only or driver-incompatible torch. So we:
#   1) install upstream reqs,
#   2) FORCE a known-good CUDA torch from the explicit wheel index,
#   3) re-pin numpy<2 last so the loose extra reqs can't clobber it.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_DIR="${1:-$HERE/third_party/seed-vc}"
VENV="${2:-$HERE/venvs/seedvc}"
# Override for a different CUDA: e.g. TORCH_INDEX=https://download.pytorch.org/whl/cu121
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu118}"
TORCH_SPEC="${TORCH_SPEC:-torch==2.4.0 torchaudio==2.4.0 torchvision==0.19.0}"
# seed-vc / funasr are happiest on python 3.10.
PYTHON="${PYTHON:-$(command -v python3.10 || command -v python3)}"
echo "[setup_seedvc] python=$PYTHON  torch_index=$TORCH_INDEX"
case "$($PYTHON -V 2>&1)" in
  *" 3.10."*) : ;;
  *) echo "[WARN] $($PYTHON -V) — upstream recommends Python 3.10; set PYTHON=python3.10 if available." ;;
esac

if [ ! -d "$REPO_DIR/.git" ]; then
  git clone https://github.com/Plachtaa/seed-vc "$REPO_DIR"
fi

"$PYTHON" -m venv "$VENV"
"$VENV/bin/pip" install --upgrade pip

# 1) upstream pins first.
"$VENV/bin/pip" install -r "$REPO_DIR/requirements.txt"
# 2) force the correct CUDA torch (overrides whatever upstream resolved).
"$VENV/bin/pip" install --index-url "$TORCH_INDEX" $TORCH_SPEC
# 3) our glue extras, then re-assert the numpy<2 ABI pin LAST.
"$VENV/bin/pip" install -r "$HERE/requirements-seedvc.txt"
"$VENV/bin/pip" install "numpy==1.26.4"
# 4) remove the `typing` backport if a dep dragged it in — on py3.10 it shadows
#    and corrupts the stdlib `typing`, causing spurious ModuleNotFoundErrors.
"$VENV/bin/pip" uninstall -y typing 2>/dev/null || true

# Verify CUDA torch + warm the default CFM+AR checkpoints (auto-dl from HF) and
# build the wrapper exactly as the daemon does.
( cd "$REPO_DIR" && "$VENV/bin/python" - <<'PY'
import torch, yaml
assert torch.cuda.is_available(), "torch reports no CUDA — wheel/driver mismatch, fix TORCH_INDEX"
print(f"[ok] torch {torch.__version__} CUDA {torch.version.cuda} on {torch.cuda.get_device_name(0)}")
from hydra.utils import instantiate
from omegaconf import DictConfig
cfg = DictConfig(yaml.safe_load(open("configs/v2/vc_wrapper.yaml")))
vc = instantiate(cfg)
vc.load_checkpoints(cfm_checkpoint_path=None, ar_checkpoint_path=None)
vc.to("cuda"); vc.eval()
vc.setup_ar_caches(max_batch_size=1, max_seq_len=4096, dtype=torch.float16, device=torch.device("cuda"))
print("[ok] seed-vc wrapper built (load_checkpoints + setup_ar_caches) — ready")
PY
)

echo "Seed-VC ready: repo=$REPO_DIR venv=$VENV"
echo "Run: python $HERE/run_new3.py --engine seedvc --variant diar_mask \\"
echo "       --seedvc-python $VENV/bin/python --seedvc-repo $REPO_DIR ..."
