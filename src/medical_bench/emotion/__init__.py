"""Phase 5 — Set C emotional re-synthesis.

Per-turn emotion labels come from an LLM that reads the whole dialog and
tags each turn with one of `neutral / sad / happy / angry / fearful /
surprise` (the benchmark taxonomy). Non-neutral turns get re-synthesized
through CosyVoice 3's `inference_instruct2()`; neutral turns reuse Set A
audio unchanged.
"""
