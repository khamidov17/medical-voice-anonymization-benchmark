"""DER scoring glue (Phase 8) — protocol-faithful via vendored dscore.

This module does NOT implement DER. It shells out to the exact `dscore` scorer that the
DiariZen repo vendors (github.com/nryant/dscore), with the benchmark's flags:

    score.py -R <ref.scp> -S <sys.scp> --collar 0.0      # NO --ignore_overlaps

(verified verbatim from Lakoc/DiariZen recipes/diar_ssl/run_stage.sh). We use the script
-R/-S form so large buckets / the grand total don't overflow argv. Aggregation is done by
calling dscore once per group (it sums errors/durations internally → correct time-weighted
DER), never by averaging per-file DERs.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

_OVERALL_RE = re.compile(r"\*\*\*\s*OVERALL\s*\*\*\*(.*)")
_FLOAT_RE = re.compile(r"-?\d+\.\d+")


def dataset_of(dialog_id: str) -> str:
    """'mts_dialog::train::932' -> 'mts_dialog'."""
    return dialog_id.split("::", 1)[0]


@dataclass(frozen=True)
class DialogLoc:
    file_id: str          # safe id, e.g. 'mts_dialog__train__932' (RTTM file-id)
    dataset: str          # 'mts_dialog' | 'aci_bench'
    set_name: str         # 'set_a'..'set_d'
    overlap: str | None   # 'overlap_20' | None
    snr: str | None       # 'snr_10' | None
    ref_path: "Path"      # canonical reference RTTM
    hyp_path: "Path"      # DiariZen hypothesis RTTM (next to dialog.wav)


def locate(wav: "Path", ref_root: "Path") -> DialogLoc:
    """Resolve a dialog.wav (original OR anon output) to its bucket + ref/hyp RTTM paths.

    Works for both trees because it keys off the first 'set_*' path component:
      .../set_b/overlap_20/<id>/dialog.wav
      .../anon/<variant_enroll_engine>/set_d/snr_10/overlap_20/<id>/dialog.wav
    The reference tree is target-independent: ref_root/<set[/snr][/overlap]>/<id>.rttm.
    """
    from pathlib import Path

    parts = wav.parts
    try:
        si = next(i for i, p in enumerate(parts) if p.startswith("set_"))
    except StopIteration as e:
        raise ValueError(f"no set_* component in path: {wav}") from e
    seg = parts[si:-1]                 # set_x ... <file_id>  (drops 'dialog.wav')
    file_id = wav.parent.name
    set_name = parts[si]
    overlap = next((p for p in seg if p.startswith("overlap_")), None)
    snr = next((p for p in seg if p.startswith("snr_")), None)
    rel_before_id = Path(*seg[:-1])    # set_x[/snr_NN][/overlap_NN]
    return DialogLoc(
        file_id=file_id,
        dataset=dataset_of(file_id.replace("__", "::")),
        set_name=set_name,
        overlap=overlap,
        snr=snr,
        ref_path=Path(ref_root) / rel_before_id / f"{file_id}.rttm",
        hyp_path=wav.parent / f"{file_id}.rttm",
    )


@dataclass(frozen=True)
class DERResult:
    der_pct: float
    jer_pct: float | None
    n_files: int


def parse_overall_der(stdout: str) -> tuple[float, float | None]:
    """Parse the `*** OVERALL ***` row of dscore's table → (DER, JER).

    dscore columns: File | DER | JER | B3-* | ... ; the OVERALL row holds the
    time-weighted totals. We take the first two floats after the marker.
    """
    for line in stdout.splitlines():
        m = _OVERALL_RE.search(line)
        if m:
            floats = _FLOAT_RE.findall(m.group(1))
            if not floats:
                raise ValueError(f"no DER value in OVERALL row: {line!r}")
            der = float(floats[0])
            jer = float(floats[1]) if len(floats) > 1 else None
            return der, jer
    raise ValueError("dscore output had no '*** OVERALL ***' row")


def _write_scp(paths: list[Path], tmp_dir: Path, name: str) -> Path:
    scp = tmp_dir / name
    scp.write_text("\n".join(str(p) for p in paths) + "\n")
    return scp


def rttm_file_ids(rttm_path: "Path") -> set[str]:
    """Set of file-ids (column 2) across the SPEAKER rows of an RTTM."""
    from pathlib import Path

    ids: set[str] = set()
    for line in Path(rttm_path).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == "SPEAKER":
            ids.add(parts[1])
    return ids


def file_id_consistent(rttm_path: "Path", file_id: str) -> bool:
    """True iff every SPEAKER row uses `file_id`.

    An empty RTTM (no SPEAKER rows, e.g. a hypothesis that found no speech) is allowed:
    it is a real diarization outcome, not an id mismatch. Any *other* id is a mismatch
    that would silently inflate DER, so it must be caught before scoring.
    """
    return rttm_file_ids(rttm_path) <= {file_id}


def score_protocol(
    *,
    dscore_score_py: "Path",
    ref_rttms: list["Path"],
    sys_rttms: list["Path"],
    python_exe: str | None = None,
) -> DERResult:
    """The ONE protocol-faithful invocation (collar=0, overlaps scored) — flags locked.

    Use this for the benchmark. `run_dscore` below keeps the knobs for ad-hoc analysis,
    but the benchmark must not vary them.
    """
    return run_dscore(
        dscore_score_py=dscore_score_py,
        ref_rttms=ref_rttms,
        sys_rttms=sys_rttms,
        collar=0.0,
        ignore_overlaps=False,
        python_exe=python_exe,
    )


def run_dscore(
    *,
    dscore_score_py: Path,
    ref_rttms: list[Path],
    sys_rttms: list[Path],
    collar: float = 0.0,
    ignore_overlaps: bool = False,
    python_exe: str | None = None,
    uem: Path | None = None,
) -> DERResult:
    """Low-level dscore invocation. NOT protocol-locked — for the benchmark use `score_protocol`.

    Benchmark config is collar=0.0, ignore_overlaps=False; changing them breaks comparability
    with Tomashenko et al.
    """
    if not ref_rttms or not sys_rttms:
        raise ValueError("run_dscore needs at least one ref and one sys RTTM")
    if not Path(dscore_score_py).is_file():
        raise FileNotFoundError(f"dscore score.py not found at {dscore_score_py} "
                                "(vendor it: git submodule add https://github.com/nryant/dscore third_party/dscore)")
    py = python_exe or sys.executable
    with tempfile.TemporaryDirectory(prefix="der-") as td:
        tmp = Path(td)
        ref_scp = _write_scp(ref_rttms, tmp, "ref.scp")
        sys_scp = _write_scp(sys_rttms, tmp, "sys.scp")
        cmd = [py, str(dscore_score_py), "-R", str(ref_scp), "-S", str(sys_scp),
               "--collar", str(collar)]
        if ignore_overlaps:
            cmd.append("--ignore_overlaps")
        if uem is not None:
            cmd += ["-u", str(uem)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"dscore failed (exit {proc.returncode})\nCMD: {' '.join(cmd)}\n"
                f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
            )
        der, jer = parse_overall_der(proc.stdout)
    return DERResult(der_pct=der, jer_pct=jer, n_files=len(sys_rttms))
