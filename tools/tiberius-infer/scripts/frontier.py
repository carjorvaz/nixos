#!/usr/bin/env python3
"""Frontier and loss-curve tracker for tiberius-infer hillclimbing.

Zero external dependencies (Python 3.9+ stdlib only).

Commands:
  check   Validate FRONTIER.jsonl schema, caps, and monotonic non-regression.
  record  Append a verified run (or negative/rejected trial) to FRONTIER.jsonl.
  render  Deterministically regenerate FRONTIER.md from FRONTIER.jsonl.
  curve   Render ASCII frontier curves in terminal and/or interactive SVG/HTML.
  --self-test  Run isolated self-tests in a temporary directory.
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_FRONTIER = Path(__file__).resolve().parent.parent / "FRONTIER.jsonl"
DEFAULT_MARKDOWN = Path(__file__).resolve().parent.parent / "FRONTIER.md"

VRAM_CAP_MIB = 21504.0
SYS_RAM_CAP_GIB = 145.0
OPTANE_TEMP_CAP_C = 78.0
SCORE_EPSILON = 0.05

VALID_STATUSES = ("baseline", "accepted", "rejected")

TRACKS: Dict[str, Dict[str, Any]] = {
    "hy4-sq128-off": {
        "model": "hy4-flash",
        "formula": "hy4",
        "ceiling_score": 42.785,
        "ceiling_desc": "c1=36.3, c4/c8=45.5, prefill=1100 tok/s (RTX 2080 Ti + 5-ch DDR4)",
        "label": "Hy4-Flash SQ-128 (draft=off)",
    },
    "hy4-sq128-dfly2": {
        "model": "hy4-flash",
        "formula": "hy4",
        "ceiling_score": 42.785,
        "ceiling_desc": "c1=36.3, c4/c8=45.5, prefill=1100 tok/s (base ceiling; spec lifts c1)",
        "label": "Hy4-Flash SQ-128 (dfly2 spec)",
    },
    "hy4-sq96-off": {
        "model": "hy4-flash",
        "formula": "hy4",
        "ceiling_score": 54.585,
        "ceiling_desc": "c1=47.1, c4/c8=59.1, prefill=1300 tok/s (RTX 2080 Ti + 5-ch DDR4)",
        "label": "Hy4-Flash SQ-96 (draft=off)",
    },
    "hy4-sq96-dfly2": {
        "model": "hy4-flash",
        "formula": "hy4",
        "ceiling_score": 54.585,
        "ceiling_desc": "c1=47.1, c4/c8=59.1, prefill=1300 tok/s (base ceiling; spec lifts c1)",
        "label": "Hy4-Flash SQ-96 (dfly2 spec)",
    },
    "dsv41-iq2xxs": {
        "model": "deepseek-v4.1-flash",
        "formula": "dsv41",
        "ceiling_score": 54.500,
        "ceiling_desc": "c1=35.0, c4=70.0, prefill=1600 tok/s (RTX 2080 Ti + 5-ch DDR4 + Optane)",
        "label": "DeepSeek-V4.1-Flash IQ2_XXS (763B)",
    },
    "dsv41-http-off": {
        "model": "deepseek-v4.1-flash",
        "formula": "dsv41",
        "ceiling_score": 54.500,
        "ceiling_desc": "c1=35.0, c4=70.0, prefill=1600 tok/s (live HTTP off-ms4)",
        "label": "DeepSeek-V4.1-Flash IQ2_XXS Live HTTP (off-ms4)",
    },
    "dsv41-http-hybrid": {
        "model": "deepseek-v4.1-flash",
        "formula": "dsv41",
        "ceiling_score": 33.500,
        "ceiling_desc": "c1=35.0, prefill=1600 tok/s (live HTTP base ceiling; DSpark spec lifts c1, c4=n/a)",
        "label": "DeepSeek-V4.1-Flash IQ2_XXS Live HTTP (DSpark hybrid)",
    },
}


def _fnum(metrics: Dict[str, Any], key: str) -> float:
    val = metrics.get(key)
    if val is None:
        return 0.0
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return 0.0
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0:
        return 0.0
    return fval


def compute_score(track: str, metrics: Dict[str, Any]) -> Optional[float]:
    spec = TRACKS.get(track)
    if spec is None:
        return None
    formula = spec["formula"]
    c1 = _fnum(metrics, "c1_decode")
    c4 = _fnum(metrics, "c4_aggregate")
    c8 = _fnum(metrics, "c8_aggregate")
    p4k = _fnum(metrics, "prefill_4096")
    p32k = _fnum(metrics, "prefill_32000")
    if p32k == 0.0:
        p32k = _fnum(metrics, "prefill_32768")
    if formula == "hy4":
        raw = 0.45 * c1 + 0.25 * c4 + 0.15 * c8 + 0.15 * (0.5 * (p4k / 20.0) + 0.5 * (p32k / 20.0))
        return round(raw, 3)
    if formula == "dsv41":
        raw = 0.50 * c1 + 0.30 * c4 + 0.20 * (0.5 * (p4k / 20.0) + 0.5 * (p32k / 20.0))
        return round(raw, 3)
    return None


def load_entries(path: Path) -> List[Tuple[int, Dict[str, Any]]]:
    if not path.exists():
        raise FileNotFoundError(f"frontier file not found: {path}")
    out: List[Tuple[int, Dict[str, Any]]] = []
    text = path.read_text(encoding="utf-8")
    for idx, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{idx}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{idx}: expected JSON object")
        out.append((idx, obj))
    return out


def validate_entries(
    rows: List[Tuple[int, Dict[str, Any]]],
    tolerance: float = 0.0,
) -> Tuple[List[str], Dict[str, Dict[str, Any]]]:
    errors: List[str] = []
    seen_keys: set = set()
    best_by_track: Dict[str, Dict[str, Any]] = {}
    counts_by_track: Dict[str, Dict[str, int]] = {}

    required_str = ("ts", "track", "model", "run", "commit", "status")

    for lineno, entry in rows:
        prefix = f"line {lineno}"
        for key in required_str:
            val = entry.get(key)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"{prefix}: missing/empty string field '{key}'")

        status = entry.get("status")
        if status not in VALID_STATUSES:
            errors.append(f"{prefix}: invalid status {status!r}; expected one of {VALID_STATUSES}")

        gates_ok = entry.get("gates_ok")
        if not isinstance(gates_ok, bool):
            errors.append(f"{prefix}: 'gates_ok' must be boolean")

        score = entry.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)):
            errors.append(f"{prefix}: 'score' must be a finite number")
            score_f = None
        else:
            score_f = float(score)
            if score_f < 0.0:
                errors.append(f"{prefix}: 'score' must be non-negative (got {score_f})")

        metrics = entry.get("metrics")
        if not isinstance(metrics, dict):
            errors.append(f"{prefix}: 'metrics' must be an object")
            metrics = {}

        track = entry.get("track") if isinstance(entry.get("track"), str) else ""
        run = entry.get("run") if isinstance(entry.get("run"), str) else ""
        if track and run:
            key_pair = (track, run)
            if key_pair in seen_keys:
                errors.append(f"{prefix}: duplicate (track, run) = ({track!r}, {run!r})")
            seen_keys.add(key_pair)

        if track and score_f is not None and isinstance(metrics, dict):
            expected = compute_score(track, metrics)
            if expected is not None and abs(score_f - expected) > SCORE_EPSILON:
                errors.append(
                    f"{prefix}: score {score_f:.3f} != formula score {expected:.3f} for track {track!r}"
                )

        if status == "accepted":
            if gates_ok is not True:
                errors.append(f"{prefix}: accepted run {run!r} has gates_ok={gates_ok!r}")
            vram = metrics.get("peak_vram_mib")
            if isinstance(vram, (int, float)) and not isinstance(vram, bool) and float(vram) > VRAM_CAP_MIB:
                errors.append(
                    f"{prefix}: accepted run {run!r} breaches VRAM cap ({vram} > {VRAM_CAP_MIB} MiB)"
                )
            ram = metrics.get("peak_sys_ram_gib")
            if isinstance(ram, (int, float)) and not isinstance(ram, bool) and float(ram) > SYS_RAM_CAP_GIB:
                errors.append(
                    f"{prefix}: accepted run {run!r} breaches SysRAM cap ({ram} > {SYS_RAM_CAP_GIB} GiB)"
                )
            opt_c = metrics.get("optane_max_media_c")
            if isinstance(opt_c, (int, float)) and not isinstance(opt_c, bool) and float(opt_c) >= OPTANE_TEMP_CAP_C:
                errors.append(
                    f"{prefix}: accepted run {run!r} breaches Optane temp cap ({opt_c} >= {OPTANE_TEMP_CAP_C} C)"
                )

        if track:
            counts = counts_by_track.setdefault(track, {"baseline": 0, "accepted": 0, "rejected": 0})
            if status in counts:
                counts[status] += 1

        if track and status in ("baseline", "accepted") and score_f is not None:
            prev = best_by_track.get(track)
            if prev is not None:
                prev_score = float(prev["score"])
                if score_f + tolerance < prev_score:
                    errors.append(
                        f"{prefix}: monotonic regression on track {track!r}: "
                        f"{run!r} score {score_f:.3f} < previous frontier {prev['run']!r} ({prev_score:.3f})"
                    )
                else:
                    best_by_track[track] = entry
            else:
                best_by_track[track] = entry

    summary: Dict[str, Dict[str, Any]] = {}
    for track, best in best_by_track.items():
        spec = TRACKS.get(track, {})
        ceiling = spec.get("ceiling_score")
        pct = round(100.0 * float(best["score"]) / float(ceiling), 1) if ceiling else None
        summary[track] = {
            "best": best,
            "counts": counts_by_track.get(track, {}),
            "ceiling_score": ceiling,
            "ceiling_pct": pct,
        }
    return errors, summary


def ledger_row_to_metrics(row: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    metrics: Dict[str, Any] = {}
    mapping = (
        ("c1_decode", "c1_decode"),
        ("sustained_c1", "sustained_c1"),
        ("c4_aggregate", "c4_aggregate"),
        ("c8_aggregate", "c8_aggregate"),
        ("prefill_4096", "prefill_4096"),
        ("prefill_32000", "prefill_32000"),
        ("ttft_short_ms", "ttft_short_ms"),
        ("startup_s", "startup_s"),
        ("peak_vram_mib", "peak_vram_mib"),
        ("peak_sys_ram_gib", "peak_sys_ram_gib"),
    )
    for src, dst in mapping:
        val = row.get(src)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            metrics[dst] = round(float(val), 3)
    if "sustained_c1" not in metrics and isinstance(row.get("sustained_c1_decode"), (int, float)):
        metrics["sustained_c1"] = round(float(row["sustained_c1_decode"]), 3)
    if "prefill_32000" not in metrics and isinstance(row.get("prefill_32768"), (int, float)):
        metrics["prefill_32000"] = round(float(row["prefill_32768"]), 3)
    hw_end = row.get("hw_end")
    if isinstance(hw_end, dict):
        opt_c = hw_end.get("optane_max_media_c")
        if isinstance(opt_c, (int, float)) and not isinstance(opt_c, bool):
            metrics["optane_max_media_c"] = round(float(opt_c), 1)
    srv_metrics = row.get("metrics")
    if isinstance(srv_metrics, dict):
        for k in ("vram_hit_pct", "spec_accept_rate_pct"):
            v = srv_metrics.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                metrics[k] = round(float(v), 2)
    gates_ok = bool(row.get("ok", False))
    return metrics, gates_ok


def record_entry(
    frontier_path: Path,
    track: str,
    run: str,
    commit: str,
    status: str,
    metrics: Dict[str, Any],
    gates_ok: bool,
    score: Optional[float] = None,
    model: Optional[str] = None,
    notes: str = "",
    source: str = "",
    ts: Optional[str] = None,
) -> Dict[str, Any]:
    if score is None:
        computed = compute_score(track, metrics)
        if computed is None:
            raise ValueError(f"unknown track {track!r}: explicit --score is required")
        score = computed
    if model is None:
        spec = TRACKS.get(track)
        model = spec["model"] if spec else "unknown"
    if ts is None:
        ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    entry: Dict[str, Any] = {
        "ts": ts,
        "track": track,
        "model": model,
        "run": run,
        "commit": commit,
        "status": status,
        "score": round(float(score), 3),
        "gates_ok": bool(gates_ok),
        "metrics": metrics,
    }
    if notes:
        entry["notes"] = notes
    if source:
        entry["source"] = source

    existing: List[Tuple[int, Dict[str, Any]]] = []
    if frontier_path.exists():
        existing = load_entries(frontier_path)
    next_lineno = (existing[-1][0] + 1) if existing else 1
    errors, _ = validate_entries(existing + [(next_lineno, entry)])
    if errors:
        raise ValueError("frontier validation failed:\n  " + "\n  ".join(errors))

    frontier_path.parent.mkdir(parents=True, exist_ok=True)
    with frontier_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, separators=(", ", ": "), sort_keys=False) + "\n")
    return entry


def _fmt(val: Any, suffix: str = "", digits: int = 2) -> str:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return "-"
    return f"{float(val):.{digits}f}{suffix}"


def render_markdown(rows: List[Tuple[int, Dict[str, Any]]]) -> str:
    _, summary = validate_entries(rows)
    by_track: Dict[str, List[Dict[str, Any]]] = {}
    for _, entry in rows:
        by_track.setdefault(entry["track"], []).append(entry)

    ordered_tracks: List[str] = [t for t in TRACKS if t in by_track]
    for t in sorted(by_track):
        if t not in ordered_tracks:
            ordered_tracks.append(t)

    lines: List[str] = [
        "# Tiberius-Infer Performance Frontier",
        "",
        "Generated from [`FRONTIER.jsonl`](FRONTIER.jsonl) via `./scripts/frontier.py render`.",
        "Monotonic non-regression is enforced by `./scripts/frontier.py check` across all `baseline` and `accepted` entries per track.",
        "",
        "## Reward Functions",
        "",
        "- **Hy4-Flash (`hy4-*`)**: `score = 0.45*c1 + 0.25*c4 + 0.15*c8 + 0.15*(0.5*(p4k/20) + 0.5*(p32k/20))`",
        "- **DeepSeek-V4.1-Flash (`dsv41-*`)**: `score = 0.50*c1 + 0.30*c4 + 0.20*(0.5*(p4k/20) + 0.5*(p32k/20))`",
        f"- **Hard Watchdog Caps** (`accepted` runs): `peak_vram_mib <= {VRAM_CAP_MIB:.0f} MiB`, `peak_sys_ram_gib <= {SYS_RAM_CAP_GIB:.1f} GiB`, `optane_max_media_c < {OPTANE_TEMP_CAP_C:.0f} C`, `gates_ok == true`.",
        "",
        "## Current Frontier Summary",
        "",
        "| Track | Best Run | Commit | Score | % Ceiling | c=1 (tok/s) | c=4 agg | c=8 agg | 4K prefill | 32K prefill | VRAM (MiB) | SysRAM (GiB) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for track in ordered_tracks:
        info = summary.get(track)
        if not info:
            continue
        best = info["best"]
        m = best.get("metrics", {})
        pct = f"{info['ceiling_pct']:.1f}%" if info["ceiling_pct"] is not None else "-"
        lines.append(
            f"| `{track}` | `{best['run']}` | `{best['commit']}` | **{best['score']:.3f}** | {pct} | "
            f"{_fmt(m.get('c1_decode'))} | {_fmt(m.get('c4_aggregate'))} | {_fmt(m.get('c8_aggregate'))} | "
            f"{_fmt(m.get('prefill_4096'), digits=1)} | {_fmt(m.get('prefill_32000'), digits=1)} | "
            f"{_fmt(m.get('peak_vram_mib'), digits=0)} | {_fmt(m.get('peak_sys_ram_gib'))} |"
        )

    lines.extend(["", "## Track History", ""])
    for track in ordered_tracks:
        spec = TRACKS.get(track, {})
        label = spec.get("label", track)
        ceiling = spec.get("ceiling_score")
        ceil_desc = spec.get("ceiling_desc", "")
        lines.append(f"### `{track}` — {label}")
        if ceiling is not None:
            lines.append(f"Physical ceiling score: **{ceiling:.3f}** ({ceil_desc})")
        lines.append("")
        lines.append("| # | Date | Run | Commit | Status | Score | Delta | c=1 | c=4 | c=8 | 4K | 32K | Gates | Notes |")
        lines.append("| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |")
        prev_frontier: Optional[float] = None
        for idx, entry in enumerate(by_track[track], start=1):
            m = entry.get("metrics", {})
            st = entry["status"]
            sc = float(entry["score"])
            if prev_frontier is None:
                delta_str = "base"
            else:
                delta = sc - prev_frontier
                delta_str = f"{delta:+.3f}"
            if st in ("baseline", "accepted"):
                prev_frontier = sc
            date_s = entry["ts"][:10]
            gates_s = "PASS" if entry.get("gates_ok") else "FAIL"
            notes_s = str(entry.get("notes", "")).replace("|", "/")
            lines.append(
                f"| {idx} | {date_s} | `{entry['run']}` | `{entry['commit']}` | `{st}` | "
                f"{sc:.3f} | {delta_str} | {_fmt(m.get('c1_decode'))} | {_fmt(m.get('c4_aggregate'))} | "
                f"{_fmt(m.get('c8_aggregate'))} | {_fmt(m.get('prefill_4096'), digits=1)} | "
                f"{_fmt(m.get('prefill_32000'), digits=1)} | {gates_s} | {notes_s} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_ascii_curve(
    rows: List[Tuple[int, Dict[str, Any]]],
    track_filter: Optional[str] = None,
    width: int = 56,
    height: int = 10,
) -> str:
    by_track: Dict[str, List[Dict[str, Any]]] = {}
    for _, entry in rows:
        t = entry["track"]
        if track_filter and t != track_filter:
            continue
        by_track.setdefault(t, []).append(entry)

    if not by_track:
        return "(no matching frontier entries)\n"

    blocks: List[str] = []
    ordered_tracks = [t for t in TRACKS if t in by_track] + [t for t in sorted(by_track) if t not in TRACKS]
    for track in ordered_tracks:
        entries = by_track[track]
        spec = TRACKS.get(track, {})
        ceiling = spec.get("ceiling_score")
        scores = [float(e["score"]) for e in entries]
        hi = max(scores + ([float(ceiling)] if ceiling is not None else [1.0]))
        lo = min(0.0, min(scores))
        span = max(hi - lo, 1e-6)

        grid = [[" " for _ in range(width)] for _ in range(height)]

        if ceiling is not None:
            cy = height - 1 - int(round((float(ceiling) - lo) / span * (height - 1)))
            cy = max(0, min(height - 1, cy))
            for x in range(width):
                grid[cy][x] = "-"

        n = len(entries)
        pts: List[Tuple[int, int, str]] = []
        for idx, e in enumerate(entries):
            x = int(round(idx / max(n - 1, 1) * (width - 1))) if n > 1 else 0
            y = height - 1 - int(round((float(e["score"]) - lo) / span * (height - 1)))
            y = max(0, min(height - 1, y))
            ch = "x" if e["status"] == "rejected" else ("*" if e["status"] == "accepted" else "o")
            pts.append((x, y, ch))

        accepted_pts = [(x, y) for (x, y, ch) in pts if ch != "x"]
        for i in range(1, len(accepted_pts)):
            x0, y0 = accepted_pts[i - 1]
            x1, y1 = accepted_pts[i]
            steps = max(abs(x1 - x0), abs(y1 - y0), 1)
            for s in range(1, steps):
                xi = int(round(x0 + (x1 - x0) * s / steps))
                yi = int(round(y0 + (y1 - y0) * s / steps))
                if grid[yi][xi] in (" ", "-"):
                    grid[yi][xi] = "."

        for x, y, ch in pts:
            grid[y][x] = ch

        accepted = [e for e in entries if e["status"] != "rejected"]
        best = accepted[-1] if accepted else entries[-1]
        pct = f" ({100.0 * float(best['score']) / float(ceiling):.1f}% ceiling)" if ceiling else ""
        header = f"=== {track}: best={best['score']:.3f}{pct} [{best['run']}] ==="
        out = [header]
        for r in range(height):
            val = hi - (r / max(height - 1, 1)) * span
            out.append(f"{val:6.1f} |{''.join(grid[r])}|")
        out.append("       +" + "-" * width + "+")
        out.append(f"       runs 1..{n}   legend: o=baseline *=accepted x=rejected ---=ceiling")
        blocks.append("\n".join(out))
    return "\n\n".join(blocks) + "\n"


def render_html_viewer(rows: List[Tuple[int, Dict[str, Any]]], track_filter: Optional[str] = None) -> str:
    entries = [e for _, e in rows if not track_filter or e["track"] == track_filter]
    by_track: Dict[str, List[Dict[str, Any]]] = {}
    for e in entries:
        by_track.setdefault(e["track"], []).append(e)

    ordered_tracks = [t for t in TRACKS if t in by_track] + [t for t in sorted(by_track) if t not in TRACKS]

    palette = ["#38bdf8", "#34d399", "#fbbf24", "#c084fc", "#f97316", "#f472b6", "#2dd4bf"]
    cards_html: List[str] = []
    charts_html: List[str] = []

    for tidx, track in enumerate(ordered_tracks):
        t_entries = by_track[track]
        spec = TRACKS.get(track, {})
        label = spec.get("label", track)
        ceiling = spec.get("ceiling_score")
        color = palette[tidx % len(palette)]
        accepted = [e for e in t_entries if e["status"] != "rejected"]
        best = accepted[-1] if accepted else t_entries[-1]
        bm = best.get("metrics", {})
        pct = f"{100.0 * float(best['score']) / float(ceiling):.1f}%" if ceiling else "n/a"

        cards_html.append(
            f'<div class="card" data-track="{html.escape(track)}">'
            f'<div class="card-track" style="color:{color}">{html.escape(track)}</div>'
            f'<div class="card-score">{float(best["score"]):.3f} <span class="card-pct">{pct}</span></div>'
            f'<div class="card-meta">{html.escape(best["run"])} @ {html.escape(best["commit"])}</div>'
            f'<div class="card-metrics">c1={_fmt(bm.get("c1_decode"))} | c4={_fmt(bm.get("c4_aggregate"))} | '
            f'4K={_fmt(bm.get("prefill_4096"), digits=0)} | 32K={_fmt(bm.get("prefill_32000"), digits=0)}</div>'
            f'</div>'
        )

        svg_w, svg_h = 640, 240
        pad_l, pad_r, pad_t, pad_b = 54, 24, 20, 34
        plot_w = svg_w - pad_l - pad_r
        plot_h = svg_h - pad_t - pad_b
        max_y = max([float(e["score"]) for e in t_entries] + ([float(ceiling)] if ceiling else [1.0])) * 1.06
        min_y = 0.0
        n = len(t_entries)

        def sx(i: int) -> float:
            if n <= 1:
                return pad_l + plot_w * 0.5
            return pad_l + (i / (n - 1)) * plot_w

        def sy(val: float) -> float:
            return pad_t + plot_h - ((val - min_y) / max(max_y - min_y, 1e-6)) * plot_h

        svg_parts: List[str] = [
            f'<svg viewBox="0 0 {svg_w} {svg_h}" class="chart-svg" role="img" aria-label="{html.escape(track)} frontier curve">',
        ]
        for tick in range(5):
            yv = min_y + (max_y - min_y) * tick / 4.0
            yp = sy(yv)
            svg_parts.append(
                f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{svg_w - pad_r}" y2="{yp:.1f}" stroke="#1e293b" stroke-width="1"/>'
                f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yv:.1f}</text>'
            )

        if ceiling is not None:
            cy = sy(float(ceiling))
            svg_parts.append(
                f'<line x1="{pad_l}" y1="{cy:.1f}" x2="{svg_w - pad_r}" y2="{cy:.1f}" '
                f'stroke="#f87171" stroke-width="1.5" stroke-dasharray="6 4"/>'
                f'<text x="{svg_w - pad_r}" y="{cy - 5:.1f}" text-anchor="end" fill="#f87171" font-size="11">'
                f'Ceiling {float(ceiling):.2f}</text>'
            )

        acc_coords: List[str] = []
        area_coords: List[str] = []
        for idx, e in enumerate(t_entries):
            if e["status"] != "rejected":
                px, py = sx(idx), sy(float(e["score"]))
                acc_coords.append(f"{px:.1f},{py:.1f}")
                area_coords.append(f"{px:.1f},{py:.1f}")

        if len(acc_coords) >= 2:
            first_x = acc_coords[0].split(",")[0]
            last_x = acc_coords[-1].split(",")[0]
            base_y = f"{pad_t + plot_h:.1f}"
            poly = " ".join([f"{first_x},{base_y}"] + area_coords + [f"{last_x},{base_y}"])
            svg_parts.append(f'<polygon points="{poly}" fill="{color}" fill-opacity="0.12"/>')
            svg_parts.append(
                f'<polyline points="{" ".join(acc_coords)}" fill="none" stroke="{color}" stroke-width="2.5"/>'
            )

        for idx, e in enumerate(t_entries):
            px, py = sx(idx), sy(float(e["score"]))
            m = e.get("metrics", {})
            tip = (
                f"{e['run']} ({e['status']}, {e['commit']}) | score={float(e['score']):.3f} | "
                f"c1={_fmt(m.get('c1_decode'))} c4={_fmt(m.get('c4_aggregate'))} c8={_fmt(m.get('c8_aggregate'))} "
                f"4K={_fmt(m.get('prefill_4096'), digits=1)} 32K={_fmt(m.get('prefill_32000'), digits=1)}"
            )
            if e.get("notes"):
                tip += f" | {e['notes']}"
            if e["status"] == "rejected":
                svg_parts.append(
                    f'<g class="pt" data-tip="{html.escape(tip)}">'
                    f'<line x1="{px - 4:.1f}" y1="{py - 4:.1f}" x2="{px + 4:.1f}" y2="{py + 4:.1f}" stroke="#ef4444" stroke-width="2"/>'
                    f'<line x1="{px - 4:.1f}" y1="{py + 4:.1f}" x2="{px + 4:.1f}" y2="{py - 4:.1f}" stroke="#ef4444" stroke-width="2"/>'
                    f'<circle cx="{px:.1f}" cy="{py:.1f}" r="8" fill="transparent"/></g>'
                )
            else:
                fill = "#0f172a" if e["status"] == "baseline" else color
                svg_parts.append(
                    f'<g class="pt" data-tip="{html.escape(tip)}">'
                    f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{fill}" stroke="{color}" stroke-width="2"/>'
                    f'<circle cx="{px:.1f}" cy="{py:.1f}" r="9" fill="transparent"/></g>'
                )
            if idx in (0, n - 1) or n <= 6:
                lbl = e["run"][:14]
                svg_parts.append(
                    f'<text x="{px:.1f}" y="{svg_h - 10}" text-anchor="middle" fill="#94a3b8" font-size="10">'
                    f'{html.escape(lbl)}</text>'
                )

        svg_parts.append("</svg>")
        charts_html.append(
            f'<section class="panel" data-track="{html.escape(track)}">'
            f'<div class="panel-head"><h2>{html.escape(label)} <code>{html.escape(track)}</code></h2>'
            f'<span class="pill" style="border-color:{color};color:{color}">best {float(best["score"]):.3f} ({pct})</span></div>'
            + "".join(svg_parts)
            + "</section>"
        )

    table_rows: List[str] = []
    for e in entries:
        m = e.get("metrics", {})
        st = e["status"]
        table_rows.append(
            f'<tr data-track="{html.escape(e["track"])}" class="st-{html.escape(st)}">'
            f'<td><code>{html.escape(e["track"])}</code></td>'
            f'<td>{html.escape(e["ts"][:10])}</td>'
            f'<td><code>{html.escape(e["run"])}</code></td>'
            f'<td><code>{html.escape(e["commit"])}</code></td>'
            f'<td><span class="badge badge-{html.escape(st)}">{html.escape(st)}</span></td>'
            f'<td class="num"><b>{float(e["score"]):.3f}</b></td>'
            f'<td class="num">{_fmt(m.get("c1_decode"))}</td>'
            f'<td class="num">{_fmt(m.get("c4_aggregate"))}</td>'
            f'<td class="num">{_fmt(m.get("c8_aggregate"))}</td>'
            f'<td class="num">{_fmt(m.get("prefill_4096"), digits=1)}</td>'
            f'<td class="num">{_fmt(m.get("prefill_32000"), digits=1)}</td>'
            f'<td class="num">{_fmt(m.get("peak_vram_mib"), digits=0)}</td>'
            f'<td>{html.escape(str(e.get("notes", "")))}</td></tr>'
        )

    filter_btns = ['<button class="fbtn active" data-filter="all">All tracks</button>'] + [
        f'<button class="fbtn" data-filter="{html.escape(t)}">{html.escape(t)}</button>'
        for t in ordered_tracks
    ]

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>tiberius-infer Frontier Viewer</title>
<style>
:root {{ --bg:#0b1120; --panel:#111827; --border:#1f2937; --text:#e2e8f0; --muted:#94a3b8; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; padding:24px; background:var(--bg); color:var(--text); font:14px/1.5 ui-sans-serif,system-ui,-apple-system,sans-serif; }}
header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; margin-bottom:18px; }}
h1 {{ margin:0; font-size:20px; letter-spacing:-0.01em; }}
.filters {{ display:flex; flex-wrap:wrap; gap:8px; }}
.fbtn {{ background:var(--panel); color:var(--text); border:1px solid var(--border); padding:6px 12px; border-radius:999px; cursor:pointer; font-size:12px; }}
.fbtn.active {{ background:#1e293b; border-color:#38bdf8; color:#38bdf8; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; margin-bottom:20px; }}
.card {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px; }}
.card-track {{ font-size:12px; font-weight:600; font-family:ui-monospace,monospace; }}
.card-score {{ font-size:24px; font-weight:700; margin:4px 0; }}
.card-pct {{ font-size:12px; color:var(--muted); font-weight:500; }}
.card-meta,.card-metrics {{ font-size:12px; color:var(--muted); font-family:ui-monospace,monospace; }}
.charts {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(460px,1fr)); gap:16px; margin-bottom:24px; }}
.panel {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px; }}
.panel-head {{ display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:8px; }}
.panel h2 {{ margin:0; font-size:15px; }}
.panel code {{ color:var(--muted); font-size:12px; }}
.pill {{ border:1px solid; border-radius:999px; padding:2px 9px; font-size:12px; font-family:ui-monospace,monospace; }}
.chart-svg {{ width:100%; height:auto; display:block; }}
.pt {{ cursor:pointer; }}
#tip {{ position:fixed; pointer-events:none; background:#020617; color:#f8fafc; border:1px solid #334155; padding:8px 10px; border-radius:6px; font:12px ui-monospace,monospace; max-width:460px; display:none; z-index:99; }}
table {{ width:100%; border-collapse:collapse; background:var(--panel); border:1px solid var(--border); border-radius:10px; overflow:hidden; font-size:12px; }}
th,td {{ padding:8px 10px; border-bottom:1px solid var(--border); text-align:left; }}
th {{ background:#0f172a; color:var(--muted); font-weight:600; }}
td.num,th.num {{ text-align:right; font-family:ui-monospace,monospace; }}
.badge {{ padding:2px 7px; border-radius:999px; font-size:11px; font-family:ui-monospace,monospace; }}
.badge-baseline {{ background:#1e293b; color:#cbd5e1; }}
.badge-accepted {{ background:#064e3b; color:#6ee7b7; }}
.badge-rejected {{ background:#450a0a; color:#fca5a5; }}
.hidden {{ display:none !important; }}
</style>
</head>
<body>
<header>
  <div><h1>tiberius-infer Frontier &amp; Loss-Curve Viewer</h1></div>
  <div class="filters">{"".join(filter_btns)}</div>
</header>
<div class="cards">{"".join(cards_html)}</div>
<div class="charts">{"".join(charts_html)}</div>
<table>
  <thead><tr><th>Track</th><th>Date</th><th>Run</th><th>Commit</th><th>Status</th><th class="num">Score</th><th class="num">c=1</th><th class="num">c=4</th><th class="num">c=8</th><th class="num">4K</th><th class="num">32K</th><th class="num">VRAM</th><th>Notes</th></tr></thead>
  <tbody>{"".join(table_rows)}</tbody>
</table>
<div id="tip"></div>
<script>
const tip = document.getElementById('tip');
document.querySelectorAll('.pt').forEach(el => {{
  el.addEventListener('mouseenter', e => {{ tip.textContent = el.dataset.tip; tip.style.display = 'block'; }});
  el.addEventListener('mousemove', e => {{ tip.style.left = Math.min(window.innerWidth - 480, e.clientX + 12) + 'px'; tip.style.top = (e.clientY + 12) + 'px'; }});
  el.addEventListener('mouseleave', () => {{ tip.style.display = 'none'; }});
}});
document.querySelectorAll('.fbtn').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('.fbtn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const f = btn.dataset.filter;
    document.querySelectorAll('[data-track]').forEach(el => {{
      el.classList.toggle('hidden', f !== 'all' && el.dataset.track !== f);
    }});
  }});
}});
</script>
</body>
</html>
"""


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="ti_frontier_test_") as td:
        tmp = Path(td)
        fp = tmp / "FRONTIER.jsonl"
        md = tmp / "FRONTIER.md"
        html_out = tmp / "frontier.html"
        ledger_p = tmp / "ledger.jsonl"

        s_hy4 = compute_score("hy4-sq128-off", {"c1_decode": 14.41, "c4_aggregate": 21.08, "c8_aggregate": 25.04, "prefill_4096": 518.9, "prefill_32000": 451.3})
        assert s_hy4 == 19.149, f"unexpected hy4 score: {s_hy4}"
        s_dsv = compute_score("dsv41-iq2xxs", {"c1_decode": 29.94, "c4_aggregate": 36.62, "prefill_4096": 494.4, "prefill_32000": 459.6})
        assert s_dsv == 30.726, f"unexpected dsv41 score: {s_dsv}"
        s_http_off = compute_score("dsv41-http-off", {"c1_decode": 17.61, "c4_aggregate": 22.83, "prefill_4096": 702.7, "prefill_32000": 839.8})
        assert s_http_off == 23.367, f"unexpected dsv41-http-off score: {s_http_off}"
        s_http_hyb = compute_score("dsv41-http-hybrid", {"c1_decode": 20.14, "prefill_4096": 790.0, "prefill_32000": 834.9})
        assert s_http_hyb == 18.195, f"unexpected dsv41-http-hybrid score: {s_http_hyb}"

        record_entry(
            fp,
            track="hy4-sq128-off",
            run="base-1",
            commit="aaaa111",
            status="baseline",
            metrics={"c1_decode": 10.0, "c4_aggregate": 12.0, "c8_aggregate": 15.0, "prefill_4096": 200.0, "prefill_32000": 180.0, "peak_vram_mib": 19000.0},
            gates_ok=True,
            notes="baseline",
        )
        record_entry(
            fp,
            track="hy4-sq128-off",
            run="acc-2",
            commit="bbbb222",
            status="accepted",
            metrics={"c1_decode": 14.0, "c4_aggregate": 20.0, "c8_aggregate": 24.0, "prefill_4096": 500.0, "prefill_32000": 440.0, "peak_vram_mib": 21100.0, "peak_sys_ram_gib": 135.0, "optane_max_media_c": 71.0},
            gates_ok=True,
            notes="improved",
        )
        record_entry(
            fp,
            track="hy4-sq128-off",
            run="rej-3",
            commit="cccc333",
            status="rejected",
            metrics={"c1_decode": 11.0, "c4_aggregate": 15.0, "c8_aggregate": 18.0, "prefill_4096": 400.0, "prefill_32000": 350.0},
            gates_ok=False,
            notes="regressed trial",
        )

        # Regression on accepted MUST be rejected
        try:
            record_entry(
                fp,
                track="hy4-sq128-off",
                run="bad-reg",
                commit="dddd444",
                status="accepted",
                metrics={"c1_decode": 12.0, "c4_aggregate": 15.0, "c8_aggregate": 18.0, "prefill_4096": 400.0, "prefill_32000": 350.0},
                gates_ok=True,
            )
            raise AssertionError("expected regression failure")
        except ValueError as exc:
            assert "monotonic regression" in str(exc), str(exc)

        # VRAM cap breach on accepted MUST be rejected
        try:
            record_entry(
                fp,
                track="hy4-sq128-off",
                run="bad-vram",
                commit="eeee555",
                status="accepted",
                metrics={"c1_decode": 16.0, "c4_aggregate": 22.0, "c8_aggregate": 26.0, "prefill_4096": 520.0, "prefill_32000": 460.0, "peak_vram_mib": 21600.0},
                gates_ok=True,
            )
            raise AssertionError("expected VRAM cap failure")
        except ValueError as exc:
            assert "VRAM cap" in str(exc), str(exc)

        # gates_ok=False on accepted MUST be rejected
        try:
            record_entry(
                fp,
                track="hy4-sq128-off",
                run="bad-gate",
                commit="ffff666",
                status="accepted",
                metrics={"c1_decode": 16.0, "c4_aggregate": 22.0, "c8_aggregate": 26.0, "prefill_4096": 520.0, "prefill_32000": 460.0},
                gates_ok=False,
            )
            raise AssertionError("expected gates_ok failure")
        except ValueError as exc:
            assert "gates_ok" in str(exc), str(exc)

        # Score tampering MUST be caught
        try:
            record_entry(
                fp,
                track="hy4-sq128-off",
                run="bad-score",
                commit="1111777",
                status="accepted",
                score=99.0,
                metrics={"c1_decode": 15.0, "c4_aggregate": 21.0, "c8_aggregate": 25.0, "prefill_4096": 520.0, "prefill_32000": 460.0},
                gates_ok=True,
            )
            raise AssertionError("expected score mismatch failure")
        except ValueError as exc:
            assert "formula score" in str(exc), str(exc)

        # Ledger import helper
        ledger_p.write_text(
            json.dumps({
                "name": "dsv-run-1",
                "ok": True,
                "c1_decode": 24.0,
                "c4_aggregate": 35.0,
                "prefill_4096": 480.0,
                "prefill_32000": 440.0,
                "peak_vram_mib": 20800.0,
                "peak_sys_ram_gib": 105.0,
                "hw_end": {"optane_max_media_c": 66.0},
            }) + "\n",
            encoding="utf-8",
        )
        lrow = json.loads(ledger_p.read_text(encoding="utf-8").strip())
        m, g_ok = ledger_row_to_metrics(lrow)
        record_entry(fp, track="dsv41-iq2xxs", run="dsv-run-1", commit="1234abc", status="baseline", metrics=m, gates_ok=g_ok)
        record_entry(
            fp,
            track="dsv41-http-off",
            run="http-off-base",
            commit="49f2b57",
            status="baseline",
            metrics={"c1_decode": 17.61, "c4_aggregate": 22.83, "prefill_4096": 702.7, "prefill_32000": 839.8, "peak_vram_mib": 20752.0, "peak_sys_ram_gib": 26.9, "optane_max_media_c": 71.0},
            gates_ok=True,
        )
        record_entry(
            fp,
            track="dsv41-http-hybrid",
            run="http-hyb-base",
            commit="49f2b57",
            status="baseline",
            metrics={"c1_decode": 20.14, "prefill_4096": 790.0, "prefill_32000": 834.9, "peak_vram_mib": 20836.0, "peak_sys_ram_gib": 25.5, "optane_max_media_c": 72.0, "spec_accept_rate_pct": 77.57},
            gates_ok=True,
        )

        rows = load_entries(fp)
        errs, summary = validate_entries(rows)
        assert not errs, f"unexpected errors: {errs}"
        assert "hy4-sq128-off" in summary and "dsv41-iq2xxs" in summary
        assert "dsv41-http-off" in summary and "dsv41-http-hybrid" in summary

        md_text = render_markdown(rows)
        md.write_text(md_text, encoding="utf-8")
        assert "acc-2" in md_text and "rej-3" in md_text and "dsv-run-1" in md_text
        assert "http-off-base" in md_text and "http-hyb-base" in md_text

        ascii_out = render_ascii_curve(rows)
        assert "hy4-sq128-off" in ascii_out and "dsv41-iq2xxs" in ascii_out
        assert "dsv41-http-off" in ascii_out and "dsv41-http-hybrid" in ascii_out

        html_text = render_html_viewer(rows)
        html_out.write_text(html_text, encoding="utf-8")
        assert "<svg" in html_text and "<script src=" not in html_text and "<link href=" not in html_text

    print("frontier self-test PASSED (schema, monotonicity, caps, ledger-import, render, ASCII+HTML curve)")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    path = Path(args.file)
    try:
        rows = load_entries(path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    errors, summary = validate_entries(rows, tolerance=args.tolerance)
    if errors:
        print(f"FRONTIER CHECK FAILED ({len(errors)} error(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(f"FRONTIER CHECK PASSED ({len(rows)} entries across {len(summary)} tracks):")
    for track, info in summary.items():
        b = info["best"]
        c = info["counts"]
        pct = f" ({info['ceiling_pct']:.1f}% ceiling)" if info["ceiling_pct"] is not None else ""
        print(
            f"  {track:18s} best={b['score']:6.3f}{pct:16s} run={b['run']} "
            f"[base={c.get('baseline',0)} acc={c.get('accepted',0)} rej={c.get('rejected',0)}]"
        )
    return 0


def cmd_record(args: argparse.Namespace) -> int:
    path = Path(args.file)
    metrics: Dict[str, Any] = {}
    gates_ok: bool = not args.gates_fail
    if args.from_ledger:
        lp = Path(args.from_ledger)
        found = None
        for line in lp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("name") == args.ledger_name:
                found = obj
        if found is None:
            print(f"ERROR: run {args.ledger_name!r} not found in {lp}", file=sys.stderr)
            return 1
        metrics, ledger_ok = ledger_row_to_metrics(found)
        if not args.gates_ok and not args.gates_fail:
            gates_ok = ledger_ok
    if args.metrics_json:
        extra = json.loads(args.metrics_json)
        if not isinstance(extra, dict):
            print("ERROR: --metrics-json must be a JSON object", file=sys.stderr)
            return 1
        metrics.update(extra)
    try:
        entry = record_entry(
            frontier_path=path,
            track=args.track,
            run=args.run,
            commit=args.commit,
            status=args.status,
            metrics=metrics,
            gates_ok=gates_ok,
            score=args.score,
            model=args.model,
            notes=args.notes or "",
            source=args.source or "",
            ts=args.ts,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"RECORDED {entry['track']} {entry['run']} ({entry['status']}) score={entry['score']:.3f}")
    if args.render:
        rows = load_entries(path)
        out_md = Path(args.md_out)
        out_md.write_text(render_markdown(rows), encoding="utf-8")
        print(f"RENDERED {out_md}")
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    path = Path(args.file)
    rows = load_entries(path)
    errors, _ = validate_entries(rows)
    if errors:
        print("ERROR: refusing to render invalid frontier:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.write_text(render_markdown(rows), encoding="utf-8")
    print(f"Rendered {out} ({len(rows)} entries)")
    return 0


def cmd_curve(args: argparse.Namespace) -> int:
    path = Path(args.file)
    rows = load_entries(path)
    errors, _ = validate_entries(rows)
    if errors:
        print("ERROR: invalid frontier:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(render_ascii_curve(rows, track_filter=args.track, width=args.width, height=args.height), end="")
    if args.html:
        html_path = Path(args.html)
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(render_html_viewer(rows, track_filter=args.track), encoding="utf-8")
        print(f"Wrote interactive HTML frontier viewer to {html_path}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="tiberius-infer frontier & loss-curve tracker")
    parser.add_argument("--self-test", action="store_true", help="Run isolated self-tests")
    sub = parser.add_subparsers(dest="cmd")

    p_chk = sub.add_parser("check", help="Validate FRONTIER.jsonl schema and monotonicity")
    p_chk.add_argument("--file", default=str(DEFAULT_FRONTIER))
    p_chk.add_argument("--tolerance", type=float, default=0.0)

    p_rec = sub.add_parser("record", help="Append a verified run to FRONTIER.jsonl")
    p_rec.add_argument("--file", default=str(DEFAULT_FRONTIER))
    p_rec.add_argument("--track", required=True)
    p_rec.add_argument("--run", required=True)
    p_rec.add_argument("--commit", required=True)
    p_rec.add_argument("--status", choices=VALID_STATUSES, default="accepted")
    p_rec.add_argument("--score", type=float, default=None)
    p_rec.add_argument("--model", default=None)
    p_rec.add_argument("--metrics-json", default=None)
    p_rec.add_argument("--from-ledger", default=None)
    p_rec.add_argument("--ledger-name", default=None)
    p_rec.add_argument("--gates-ok", action="store_true")
    p_rec.add_argument("--gates-fail", action="store_true")
    p_rec.add_argument("--notes", default="")
    p_rec.add_argument("--source", default="")
    p_rec.add_argument("--ts", default=None)
    p_rec.add_argument("--render", action="store_true")
    p_rec.add_argument("--md-out", default=str(DEFAULT_MARKDOWN))

    p_ren = sub.add_parser("render", help="Regenerate FRONTIER.md from FRONTIER.jsonl")
    p_ren.add_argument("--file", default=str(DEFAULT_FRONTIER))
    p_ren.add_argument("--out", default=str(DEFAULT_MARKDOWN))

    p_cur = sub.add_parser("curve", help="Render ASCII frontier curves and optional HTML/SVG viewer")
    p_cur.add_argument("--file", default=str(DEFAULT_FRONTIER))
    p_cur.add_argument("--track", default=None)
    p_cur.add_argument("--width", type=int, default=56)
    p_cur.add_argument("--height", type=int, default=10)
    p_cur.add_argument("--html", default=None, help="Output path for self-contained SVG/HTML viewer")

    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.cmd == "check":
        return cmd_check(args)
    if args.cmd == "record":
        return cmd_record(args)
    if args.cmd == "render":
        return cmd_render(args)
    if args.cmd == "curve":
        return cmd_curve(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
