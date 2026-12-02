"""Export every dialog from both datasets to CSV + HTML.

One file per dataset (MTS-Dialog: 1501 rows, ACI-bench: 127 rows).
Train/validation/test are merged with a `split` column. Full transcripts
are preserved verbatim from the source (no edits, no truncation).

Outputs:
  data/processed/tables/mts_dialog_all.csv
  data/processed/tables/mts_dialog_all.html
  data/processed/tables/aci_bench_all.csv
  data/processed/tables/aci_bench_all.html

Estimated audio length is computed at 150 wpm conversational rate.
"""

from __future__ import annotations

import csv
import html
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = REPO_ROOT / "data" / "processed"
OUT_DIR = PROCESSED / "tables"

WORDS_PER_MIN = 150.0  # conversational speech rate


def _est_audio_seconds(text: str) -> float:
    n_words = len(text.split())
    return n_words / WORDS_PER_MIN * 60.0


def _fmt_audio(s: float) -> str:
    if s < 60:
        return f"{s:.1f} s"
    return f"{s/60:.2f} min ({s:.0f} s)"


def collect_dataset(source: str) -> list[dict]:
    rows: list[dict] = []
    for split in ("train", "validation", "test"):
        path = PROCESSED / f"{source}_{split}.jsonl"
        if not path.is_file():
            continue
        with path.open() as f:
            for line in f:
                d = json.loads(line)
                rows.append({
                    "dialog_id": d["dialog_id"],
                    "upstream_id": d["upstream_id"],
                    "split": split,
                    "section_header": d.get("section_header") or "",
                    "section_text": d.get("section_text") or "",
                    "note": d.get("note") or "",
                    "demographics": d.get("patient_demographics", {}),
                    "n_turns": len(d["turns"]),
                    "speakers": sorted({t["speaker_id"] for t in d["turns"]}),
                    "n_speakers": len({t["speaker_id"] for t in d["turns"]}),
                    "raw_dialogue": d["raw_dialogue"],
                    "n_words": sum(len(t["text"].split()) for t in d["turns"]),
                })
    return rows


def write_csv(rows: list[dict], out_path: Path, source: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        if source == "mts_dialog":
            fieldnames = [
                "#", "dialog_id", "upstream_id", "split", "section_header",
                "section_text", "n_speakers", "speakers", "n_segments",
                "n_words", "est_audio_seconds", "est_audio_pretty",
                "full_transcript",
            ]
        else:
            fieldnames = [
                "#", "dialog_id", "upstream_id", "split",
                "patient_gender", "patient_age", "patient_first_name",
                "chief_complaint", "n_speakers", "speakers", "n_segments",
                "n_words", "est_audio_seconds", "est_audio_pretty",
                "full_transcript", "full_note",
            ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for i, r in enumerate(rows, start=1):
            est_s = _est_audio_seconds(r["raw_dialogue"])
            common = {
                "#": i,
                "dialog_id": r["dialog_id"],
                "upstream_id": r["upstream_id"],
                "split": r["split"],
                "n_speakers": r["n_speakers"],
                "speakers": ", ".join(r["speakers"]),
                "n_segments": r["n_turns"],
                "n_words": r["n_words"],
                "est_audio_seconds": round(est_s, 1),
                "est_audio_pretty": _fmt_audio(est_s),
                "full_transcript": r["raw_dialogue"],
            }
            if source == "mts_dialog":
                w.writerow({
                    **common,
                    "section_header": r["section_header"],
                    "section_text": r["section_text"],
                })
            else:
                dem = r["demographics"] or {}
                w.writerow({
                    **common,
                    "patient_gender": dem.get("gender", ""),
                    "patient_age": dem.get("age") if dem.get("age") is not None else "",
                    "patient_first_name": dem.get("first_name") or "",
                    "chief_complaint": dem.get("chief_complaint") or "",
                    "full_note": r["note"],
                })


def write_html(rows: list[dict], out_path: Path, source: str) -> None:
    """Render rows as a self-contained HTML file with sticky header,
    in-page filter box, and clean styling.
    """
    title = "MTS-Dialog — all sections (1501 rows)" if source == "mts_dialog" else "ACI-bench — all encounters (127 rows)"
    sub = (
        "Each row is one SOAP section dialogue from the upstream MTS-Dialog corpus."
        if source == "mts_dialog"
        else "Each row is one complete patient encounter from the upstream ACI-bench corpus."
    )
    upstream = (
        "https://github.com/abachaa/MTS-Dialog"
        if source == "mts_dialog"
        else "https://github.com/wyim/aci-bench"
    )

    def cell(val) -> str:
        if val is None:
            return ""
        return html.escape(str(val))

    css = """
    :root { color-scheme: light dark; }
    * { box-sizing: border-box; }
    body {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
        margin: 0;
        padding: 16px 24px;
        background: #fafafa;
        color: #222;
        font-size: 13px;
        line-height: 1.5;
    }
    @media (prefers-color-scheme: dark) {
        body { background: #1a1a1a; color: #e0e0e0; }
        h1 { color: #fff; }
        table { background: #222; }
        thead th { background: #2a2a2a !important; color: #fff; }
        tbody tr:nth-child(even) { background: #1f1f1f; }
        tbody tr:hover { background: #2d2d2d !important; }
        .transcript { background: #0d0d0d; color: #d0d0d0; }
        .meta { color: #888; }
        a { color: #6ab0ff; }
        #filter { background: #222; color: #e0e0e0; border-color: #444; }
    }
    h1 { font-size: 20px; margin: 0 0 4px 0; }
    .meta { color: #666; margin-bottom: 16px; }
    .meta a { color: inherit; }
    .controls { position: sticky; top: 0; background: inherit; padding: 8px 0; z-index: 20; }
    #filter {
        width: 100%;
        max-width: 480px;
        padding: 8px 10px;
        font-size: 14px;
        border: 1px solid #ccc;
        border-radius: 6px;
    }
    table {
        width: 100%;
        border-collapse: collapse;
        background: #fff;
        box-shadow: 0 1px 4px rgba(0,0,0,0.04);
        border-radius: 6px;
        overflow: hidden;
    }
    thead th {
        position: sticky;
        top: 56px;
        background: #f0f0f0;
        text-align: left;
        padding: 10px 12px;
        font-weight: 600;
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        z-index: 10;
        border-bottom: 2px solid #ddd;
    }
    tbody td {
        padding: 10px 12px;
        vertical-align: top;
        border-bottom: 1px solid #eee;
    }
    tbody tr:nth-child(even) { background: #f9f9f9; }
    tbody tr:hover { background: #fff4d6; }
    td.idx { font-variant-numeric: tabular-nums; font-weight: 600; color: #888; width: 50px; }
    td.id  { font-family: ui-monospace, "SF Mono", Menlo, monospace; font-size: 11px; word-break: break-all; min-width: 160px; max-width: 220px; }
    td.split { font-size: 11px; padding: 2px 6px; border-radius: 3px; background: #eef; color: #224; display: inline-block; }
    td.section { font-family: ui-monospace, monospace; font-size: 11px; min-width: 100px; }
    td.transcript-cell { min-width: 480px; }
    .transcript {
        white-space: pre-wrap;
        font-family: ui-monospace, "SF Mono", Menlo, monospace;
        font-size: 12px;
        background: #fafafa;
        padding: 10px;
        border-radius: 4px;
        max-height: 320px;
        overflow-y: auto;
        border: 1px solid #ececec;
    }
    td.stats { font-variant-numeric: tabular-nums; min-width: 100px; }
    td.stats b { font-size: 14px; }
    .pill {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 12px;
        background: #e8f4ff;
        color: #034b8a;
        font-size: 11px;
        margin: 2px 4px 2px 0;
    }
    .pill-multi { background: #ffe8e8; color: #8a0303; }
    .demo { font-size: 11px; color: #666; }
    """

    js = """
    document.addEventListener('DOMContentLoaded', () => {
      const inp = document.getElementById('filter');
      const rows = Array.from(document.querySelectorAll('tbody tr'));
      const count = document.getElementById('count');
      inp.addEventListener('input', () => {
        const q = inp.value.trim().toLowerCase();
        let shown = 0;
        rows.forEach(r => {
          const ok = !q || r.textContent.toLowerCase().includes(q);
          r.style.display = ok ? '' : 'none';
          if (ok) shown++;
        });
        count.textContent = shown + ' / ' + rows.length;
      });
    });
    """

    parts: list[str] = []
    parts.append(f"<!DOCTYPE html><html><head><meta charset='utf-8'>")
    parts.append(f"<title>{html.escape(title)}</title>")
    parts.append(f"<style>{css}</style></head><body>")
    parts.append(f"<h1>{html.escape(title)}</h1>")
    parts.append(
        f"<div class='meta'>{html.escape(sub)}  ·  "
        f"Upstream: <a href='{upstream}'>{upstream}</a>  ·  "
        f"Generated locally from <code>data/processed/{source}_*.jsonl</code></div>"
    )
    parts.append("<div class='controls'>")
    parts.append(
        "<input id='filter' placeholder='Filter rows (search across all columns)…' />"
        f"  <span id='count'>{len(rows)} / {len(rows)}</span>"
    )
    parts.append("</div>")
    parts.append("<table>")

    if source == "mts_dialog":
        parts.append(
            "<thead><tr>"
            "<th>#</th><th>dialog_id</th><th>split</th><th>section</th>"
            "<th>Full transcript (verbatim)</th>"
            "<th>Speakers</th><th>Segments &amp; audio</th>"
            "</tr></thead>"
        )
    else:
        parts.append(
            "<thead><tr>"
            "<th>#</th><th>dialog_id</th><th>split</th><th>patient</th>"
            "<th>Full transcript (verbatim)</th>"
            "<th>Speakers</th><th>Segments &amp; audio</th>"
            "</tr></thead>"
        )

    parts.append("<tbody>")
    for i, r in enumerate(rows, start=1):
        est_s = _est_audio_seconds(r["raw_dialogue"])
        speaker_pills = "".join(
            f"<span class='pill{' pill-multi' if r['n_speakers'] >= 3 else ''}'>{cell(s)}</span>"
            for s in r["speakers"]
        )
        common_pre = (
            f"<tr><td class='idx'>{i}</td>"
            f"<td class='id'>{cell(r['dialog_id'])}<br><span class='demo'>upstream id: {cell(r['upstream_id'])}</span></td>"
            f"<td><span class='split'>{cell(r['split'])}</span></td>"
        )
        transcript_html = (
            f"<td class='transcript-cell'><div class='transcript'>{cell(r['raw_dialogue'])}</div>"
        )
        if r.get("section_text"):
            transcript_html += (
                f"<div class='demo' style='margin-top:6px'>"
                f"<b>Reference summary (section_text):</b><br>{cell(r['section_text'])}</div>"
            )
        if r.get("note"):
            # Truncate the long ACI note for the table cell so the page stays usable.
            note = r["note"]
            shown_note = note[:600] + ("…" if len(note) > 600 else "")
            transcript_html += (
                f"<div class='demo' style='margin-top:6px'>"
                f"<b>Reference clinical note (first 600 chars):</b><br>{cell(shown_note)}</div>"
            )
        transcript_html += "</td>"

        speakers_cell = f"<td><b>{r['n_speakers']}</b><br>{speaker_pills}</td>"
        stats_cell = (
            f"<td class='stats'><b>{r['n_turns']} segments</b><br>"
            f"<span class='demo'>{r['n_words']} words</span><br>"
            f"<span class='demo'>~{_fmt_audio(est_s)}</span></td>"
        )

        if source == "mts_dialog":
            section_cell = f"<td class='section'>{cell(r['section_header'])}</td>"
            parts.append(common_pre + section_cell + transcript_html + speakers_cell + stats_cell + "</tr>")
        else:
            dem = r["demographics"] or {}
            patient_bits: list[str] = []
            if dem.get("first_name"): patient_bits.append(cell(dem["first_name"]))
            if dem.get("gender"): patient_bits.append(cell(dem["gender"]))
            if dem.get("age") is not None: patient_bits.append(f"age {dem['age']}")
            if dem.get("chief_complaint"): patient_bits.append(f"cc: {cell(dem['chief_complaint'])}")
            patient_cell = f"<td class='demo'>{('<br>'.join(patient_bits)) or '—'}</td>"
            parts.append(common_pre + patient_cell + transcript_html + speakers_cell + stats_cell + "</tr>")

    parts.append("</tbody></table>")
    parts.append(f"<script>{js}</script>")
    parts.append("</body></html>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for source in ("mts_dialog", "aci_bench"):
        rows = collect_dataset(source)
        csv_path = OUT_DIR / f"{source}_all.csv"
        html_path = OUT_DIR / f"{source}_all.html"
        write_csv(rows, csv_path, source)
        write_html(rows, html_path, source)
        # Totals
        n = len(rows)
        n_turns = sum(r["n_turns"] for r in rows)
        n_words = sum(r["n_words"] for r in rows)
        est_total_s = sum(_est_audio_seconds(r["raw_dialogue"]) for r in rows)
        print(
            f"{source:12s} : {n:4d} rows  {n_turns:6d} turns  "
            f"{n_words:7d} words  ~{est_total_s/3600:.2f} h est audio"
        )
        print(f"             -> {csv_path}")
        print(f"             -> {html_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
