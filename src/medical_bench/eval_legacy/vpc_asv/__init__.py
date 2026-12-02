"""VPC 2026 reference ASV stack — verbatim copy vendored.

The original vendored files use
absolute imports like `from evaluation.privacy.asv.X import Y` (matching
the Voice-Privacy-Challenge-2026 repo layout). To preserve the legacy
files unmodified while making them importable under our package path,
this __init__ installs a sys.modules shim aliasing the upstream package
path to our location.

Modifications go in src/medical_bench/eval/, not here.
"""

from __future__ import annotations

import sys as _sys
import types as _types
from importlib import import_module as _import_module

# Map evaluation.privacy.asv.* -> medical_bench.eval_legacy.vpc_asv.*
# (without this, ecapa_ssl backend
# ImportError's on `from evaluation.privacy.asv.X import Y`.)
_HERE_PKG = "medical_bench.eval_legacy.vpc_asv"
_UPSTREAM_PARENTS = (
    "evaluation",
    "evaluation.privacy",
)
for _name in _UPSTREAM_PARENTS:
    if _name not in _sys.modules:
        _sys.modules[_name] = _types.ModuleType(_name)

# The leaf alias IS this package.
_sys.modules.setdefault("evaluation.privacy.asv", _sys.modules[_HERE_PKG])

# Also alias each sibling submodule so that
#   from evaluation.privacy.asv.modules import ...
# resolves to medical_bench.eval_legacy.vpc_asv.modules.
for _sub in ("modules", "utils", "WavLM", "ecapa_model_wavlm_24layer",
             "asv", "speechbrain_vectors"):
    _key = f"evaluation.privacy.asv.{_sub}"
    if _key not in _sys.modules:
        try:
            _sys.modules[_key] = _import_module(f"{_HERE_PKG}.{_sub}")
        except Exception:
            # Some submodules pull in heavy deps (torch, speechbrain) —
            # skip preloading; the shim covers attribute lookup once the
            # caller actually imports.
            pass

del _sys, _types, _import_module
