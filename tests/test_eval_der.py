from __future__ import annotations

from pathlib import Path

import pytest

from medical_bench.eval import der as der_mod
from medical_bench.eval.der import (
    dataset_of,
    file_id_consistent,
    locate,
    parse_overall_der,
    run_dscore,
    score_protocol,
)

_DSCORE_STDOUT = """\
File                   DER    JER  B3-Precision
mts_dialog__train__1  10.00  18.0  0.9
mts_dialog__train__2  14.00  22.0  0.8
*** OVERALL ***       12.34  20.50  0.85
"""


def test_dataset_of() -> None:
    assert dataset_of("mts_dialog::train::932") == "mts_dialog"
    assert dataset_of("aci_bench::test::D2N0") == "aci_bench"


def test_parse_overall_der() -> None:
    der, jer = parse_overall_der(_DSCORE_STDOUT)
    assert der == 12.34
    assert jer == 20.50


def test_parse_overall_der_missing_raises() -> None:
    with pytest.raises(ValueError, match="OVERALL"):
        parse_overall_der("File DER\nfoo 1.0\n")


def test_run_dscore_uses_protocol_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    score_py = tmp_path / "score.py"
    score_py.write_text("# stub")
    ref = tmp_path / "r.rttm"; ref.write_text("x")
    sys_ = tmp_path / "s.rttm"; sys_.write_text("x")

    captured = {}

    class _Proc:
        returncode = 0
        stdout = _DSCORE_STDOUT
        stderr = ""

    def fake_run(cmd, capture_output, text):
        captured["cmd"] = cmd
        return _Proc()

    monkeypatch.setattr(der_mod.subprocess, "run", fake_run)
    res = run_dscore(dscore_score_py=score_py, ref_rttms=[ref], sys_rttms=[sys_])

    cmd = captured["cmd"]
    assert "--collar" in cmd and cmd[cmd.index("--collar") + 1] == "0.0"
    assert "--ignore_overlaps" not in cmd          # benchmark scores overlaps
    assert "-R" in cmd and "-S" in cmd             # script-file form (argv-safe)
    assert res.der_pct == 12.34
    assert res.n_files == 1


def test_run_dscore_missing_binary_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="dscore"):
        run_dscore(dscore_score_py=tmp_path / "nope.py",
                   ref_rttms=[tmp_path / "r.rttm"], sys_rttms=[tmp_path / "s.rttm"])


def test_run_dscore_propagates_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    score_py = tmp_path / "score.py"; score_py.write_text("# stub")
    r = tmp_path / "r.rttm"; r.write_text("x")
    s = tmp_path / "s.rttm"; s.write_text("x")

    class _Proc:
        returncode = 1
        stdout = ""
        stderr = "boom"

    monkeypatch.setattr(der_mod.subprocess, "run", lambda *a, **k: _Proc())
    with pytest.raises(RuntimeError, match="dscore failed"):
        run_dscore(dscore_score_py=score_py, ref_rttms=[r], sys_rttms=[s])


def test_locate_set_b() -> None:
    wav = Path("/x/data/processed/set_b/overlap_20/mts_dialog__train__9/dialog.wav")
    loc = locate(wav, Path("/x/ref"))
    assert loc.set_name == "set_b" and loc.overlap == "overlap_20" and loc.snr is None
    assert loc.dataset == "mts_dialog" and loc.file_id == "mts_dialog__train__9"
    assert loc.ref_path == Path("/x/ref/set_b/overlap_20/mts_dialog__train__9.rttm")
    assert loc.hyp_path == wav.parent / "mts_dialog__train__9.rttm"


def test_locate_set_d_and_anon_share_ref() -> None:
    orig = Path("/x/data/processed/set_d/snr_10/overlap_20/aci_bench__test__D2N0/dialog.wav")
    loc = locate(orig, Path("/x/ref"))
    assert loc.set_name == "set_d" and loc.snr == "snr_10" and loc.overlap == "overlap_20"
    assert loc.dataset == "aci_bench"
    assert loc.ref_path == Path("/x/ref/set_d/snr_10/overlap_20/aci_bench__test__D2N0.rttm")

    anon = Path("/x/data/processed/anon/oracle_heldout_real_selection/set_b/overlap_05/"
                "mts_dialog__train__9/dialog.wav")
    aloc = locate(anon, Path("/x/ref"))
    # reference is target-independent: same ref path an original set_b/overlap_05 would use
    assert aloc.ref_path == Path("/x/ref/set_b/overlap_05/mts_dialog__train__9.rttm")
    assert aloc.hyp_path == anon.parent / "mts_dialog__train__9.rttm"


def test_locate_set_a() -> None:
    wav = Path("/x/data/processed/set_a/mts_dialog__train__382/dialog.wav")
    loc = locate(wav, Path("/x/ref"))
    assert loc.set_name == "set_a" and loc.overlap is None and loc.snr is None
    assert loc.ref_path == Path("/x/ref/set_a/mts_dialog__train__382.rttm")


def test_locate_raises_on_path_without_set_component() -> None:
    # score_der._collect relies on this raising (it catches ValueError and skips the
    # stray file instead of aborting the whole run).
    with pytest.raises(ValueError, match="no set_. component"):
        locate(Path("/x/data/junk/dialog.wav"), Path("/x/ref"))


def test_file_id_consistent(tmp_path: Path) -> None:
    good = tmp_path / "g.rttm"
    good.write_text("SPEAKER mts__1 1 0.0 1.0 <NA> <NA> A <NA> <NA>\n"
                    "SPEAKER mts__1 1 1.2 0.8 <NA> <NA> B <NA> <NA>\n")
    bad = tmp_path / "b.rttm"
    bad.write_text("SPEAKER dialog 1 0.0 1.0 <NA> <NA> A <NA> <NA>\n")   # wrong file-id
    empty = tmp_path / "e.rttm"
    empty.write_text("")                                                 # no speech -> allowed
    assert file_id_consistent(good, "mts__1")
    assert not file_id_consistent(bad, "mts__1")
    assert file_id_consistent(empty, "mts__1")


def test_score_protocol_locks_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    score_py = tmp_path / "score.py"; score_py.write_text("# stub")
    r = tmp_path / "r.rttm"; r.write_text("x")
    s = tmp_path / "s.rttm"; s.write_text("x")
    captured = {}

    class _Proc:
        returncode = 0
        stdout = _DSCORE_STDOUT
        stderr = ""

    monkeypatch.setattr(der_mod.subprocess, "run",
                        lambda cmd, capture_output, text: (captured.update(cmd=cmd) or _Proc()))
    score_protocol(dscore_score_py=score_py, ref_rttms=[r], sys_rttms=[s])
    cmd = captured["cmd"]
    assert cmd[cmd.index("--collar") + 1] == "0.0"
    assert "--ignore_overlaps" not in cmd
