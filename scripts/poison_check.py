"""Poison check — verify that catching the kernel-size RuntimeError leaves
the CosyVoice 3 model in a usable state for subsequent calls.

This is the critical pre-flight check before we commit ~45 minutes of
re-synth across 6 GPUs. If the model state gets poisoned by a caught
exception, every subsequent inference call could fail or produce silent
output, and we'd burn compute for nothing.

Test sequence (all on the SAME AutoModel instance):
  1. Synthesize "mm-hmm." un-padded → expect RuntimeError (kernel size mismatch)
  2. Catch it, run gc.collect() + torch.cuda.empty_cache()
  3. Synthesize the padded version "Okay, mm-hmm. Right, I see." → expect success
  4. Synthesize a normal long sentence → expect success
  5. Synthesize "yes." un-padded → expect RuntimeError again
  6. Catch it, then synthesize another normal long sentence → expect success

If all 6 steps behave as expected, the model is resilient to caught exceptions.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
COSY = REPO / "third_party" / "CosyVoice"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(COSY))
sys.path.insert(0, str(COSY / "third_party" / "Matcha-TTS"))

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from cosyvoice.cli.cosyvoice import AutoModel


SYSTEM_PROMPT = "You are a helpful assistant."

# Use a known ref voice from our pool.
REF_PATH = str(REPO / "data" / "ref_voices" / "1089.wav")
REF_TRANSCRIPT = (
    "He hoped there would be stew for dinner, turnips and carrots and "
    "bruised potatoes and fat mutton pieces to be ladled out in thick, "
    "peppered, flour fattened sauce"
)
PROMPT = f"{SYSTEM_PROMPT}<|endofprompt|>{REF_TRANSCRIPT}"


def synth_one(cosyvoice, text):
    """Single non-streaming synthesis call. Returns the tensor or raises."""
    for chunk in cosyvoice.inference_zero_shot(
        text, PROMPT, REF_PATH, stream=False, text_frontend=False
    ):
        return chunk["tts_speech"]
    raise RuntimeError("no output")


def is_kernel_error(e: Exception) -> bool:
    return "Kernel size can't be greater" in str(e)


def step(name, expect_success, fn):
    print(f"\n--- {name} ---", flush=True)
    t0 = time.time()
    try:
        out = fn()
        ok = expect_success
        if out is not None and hasattr(out, "shape"):
            print(f"  RESULT: success, shape={tuple(out.shape)}, t={time.time()-t0:.1f}s", flush=True)
        else:
            print(f"  RESULT: success (no audio), t={time.time()-t0:.1f}s", flush=True)
        return "PASS" if ok else "UNEXPECTED_SUCCESS"
    except RuntimeError as e:
        if is_kernel_error(e):
            print(f"  RESULT: caught kernel-size error (expected={'yes' if not expect_success else 'no'}), t={time.time()-t0:.1f}s", flush=True)
            return "PASS" if not expect_success else "UNEXPECTED_KERNEL_ERROR"
        print(f"  RESULT: caught OTHER runtime error, t={time.time()-t0:.1f}s", flush=True)
        traceback.print_exc()
        return "OTHER_RUNTIME_ERROR"
    except Exception as e:
        print(f"  RESULT: caught unexpected exception type {type(e).__name__}: {e}", flush=True)
        traceback.print_exc()
        return "UNEXPECTED_EXCEPTION"


def main() -> int:
    model_dir = COSY / "pretrained_models" / "Fun-CosyVoice3-0.5B"
    print(f"loading model from {model_dir}", flush=True)
    t0 = time.time()
    cosyvoice = AutoModel(model_dir=str(model_dir))
    print(f"loaded in {time.time()-t0:.1f}s", flush=True)

    long_text = "The patient reports persistent shortness of breath since last Tuesday morning, especially when climbing stairs or lifting groceries."

    results = []

    # Step 1: known-failing short text un-padded
    results.append(("1. mm-hmm. (unpadded, expect kernel error)",
                    step("1", expect_success=False, fn=lambda: synth_one(cosyvoice, "mm-hmm."))))

    # Cleanup after caught error
    gc.collect()
    torch.cuda.empty_cache()

    # Step 2: padded version, same model instance
    results.append(("2. Padded mm-hmm. (expect success)",
                    step("2", expect_success=True,
                         fn=lambda: synth_one(cosyvoice, "Okay, mm-hmm. Right, I see."))))

    # Step 3: normal long sentence on same instance
    results.append(("3. Normal long sentence (expect success)",
                    step("3", expect_success=True, fn=lambda: synth_one(cosyvoice, long_text))))

    # Step 4: another known-failing un-padded
    results.append(("4. yes. (unpadded, expect kernel error)",
                    step("4", expect_success=False, fn=lambda: synth_one(cosyvoice, "yes."))))

    gc.collect()
    torch.cuda.empty_cache()

    # Step 5: another normal sentence to confirm recovery
    results.append(("5. Another normal sentence after 2nd caught error (expect success)",
                    step("5", expect_success=True, fn=lambda: synth_one(cosyvoice, long_text))))

    # Step 6: short backchannel that should succeed un-padded (boundary case)
    results.append(("6. Hello there. (12 chars, may or may not fail)",
                    step("6", expect_success=True, fn=lambda: synth_one(cosyvoice, "Hello there."))))

    print("\n" + "=" * 70)
    print("POISON CHECK SUMMARY")
    print("=" * 70)
    all_pass = True
    for name, status in results:
        marker = "✓" if status == "PASS" else "✗"
        print(f"  {marker} {name}: {status}")
        if status != "PASS":
            all_pass = False

    print()
    if all_pass:
        print("VERDICT: SAFE — try/catch retry pattern is sound. Proceed to re-synth.")
        return 0
    print("VERDICT: NOT SAFE — caught exceptions corrupt model state. Need per-error AutoModel recreate.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
