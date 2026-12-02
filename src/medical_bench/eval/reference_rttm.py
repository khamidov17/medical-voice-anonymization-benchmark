"""Reference (ground-truth) RTTM assembly for DER scoring (Phase 8).

Pure helpers — no audio/model I/O — so they unit-test without data on disk:
  - set_b / set_c : the overlap mixer already wrote `dialog.rttm`; we only re-stamp the
                    file-id (column 2) to the canonical id so dscore pairs ref↔hyp.
  - set_d         : reuse the matching set_c overlap RTTM (noise doesn't move speakers).
  - set_a         : no mixer RTTM (sequential per-turn, 0% overlap) — derive the timeline
                    from per-turn durations + the SAME deterministic inter-turn gap that
                    scripts/synth_set_a.py used. This reconstructs the known ground truth;
                    it is not a scoring algorithm.

The DER math is dscore's, untouched (see eval.der).
"""

from __future__ import annotations

from medical_bench.overlap.rttm import RTTMRow
# Single source of truth — the same gap logic synth_set_a.py used to BUILD set_a.
# (Re-exported so existing `from ...reference_rttm import gap_samples` callers keep working.)
from medical_bench.set_a_timing import gap_samples  # noqa: F401


def derive_set_a_rows(
    *,
    dialog_id: str,
    file_id: str,
    turns: list[dict],
    turn_duration_samples: dict[int, int],
    sample_rate: int,
) -> list[RTTMRow]:
    """Rebuild set_a's single-speaker timeline.

    `dialog_id` is the RAW id (e.g. 'mts_dialog::train::382') — needed because the gap
    seed used it. `file_id` is the RTTM column-2 id (e.g. 'mts_dialog__train__382') that
    must match the hypothesis RTTM. `turns` are manifest turns (ordered, each with 'index'
    and 'voice_speaker_id'); `turn_duration_samples` maps turn index → exact sample count
    (from the turn wav).
    """
    rows: list[RTTMRow] = []
    pos = 0
    for i, turn in enumerate(turns):
        idx = int(turn["index"])
        if i > 0:
            pos += gap_samples(dialog_id, idx, sample_rate)
        dur = int(turn_duration_samples[idx])
        rows.append(
            RTTMRow(
                dialog_id=file_id,
                speaker_id=str(turn["voice_speaker_id"]),
                start_sample=pos,
                end_sample=pos + dur,
                sample_rate=sample_rate,
            )
        )
        pos += dur
    return rows


def restamp_rttm(rttm_text: str, file_id: str) -> str:
    """Rewrite the file-id (column 2) of every SPEAKER line to `file_id`.

    Used for set_b/c/d passthrough so the reference and hypothesis RTTMs share the id
    dscore matches on. Non-SPEAKER lines are passed through unchanged.
    """
    out_lines: list[str] = []
    for line in rttm_text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == "SPEAKER":
            parts[1] = file_id
            out_lines.append(" ".join(parts))
        elif line.strip():
            out_lines.append(line)
    return "\n".join(out_lines) + ("\n" if out_lines else "")
