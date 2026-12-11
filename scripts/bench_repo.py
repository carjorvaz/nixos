#!/usr/bin/env python3
"""Repo hillclimbing frontier collector, verifier, and Unified Loss-Curve HTML UI.

Zero external dependencies (Python 3.10+ stdlib only).
Strictly read-only when collecting metrics; never builds Linux closures on macOS `air`.

Commands:
  bench        Collect read-only repository hygiene/eval metrics (never mutates).
  check        Validate FRONTIER.jsonl schema, caps, and monotonic non-regression.
  record       Append a verified run (or rejected trial) to FRONTIER.jsonl.
  render       Render a deterministic Markdown summary from FRONTIER.jsonl.
  curve        Render ASCII frontier curves and/or standalone Unified HTML/SVG UI
               plotting BOTH root FRONTIER.jsonl and tools/tiberius-infer/FRONTIER.jsonl.
  --self-test  Run isolated self-tests in a temporary directory.
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

DEFAULT_ROOT = Path(__file__).resolve().parent.parent
UTC = getattr(dt, "UTC", None) or dt.timezone(dt.timedelta(0))
DEFAULT_FRONTIER = DEFAULT_ROOT / "FRONTIER.jsonl"
DEFAULT_INFER_FRONTIER = DEFAULT_ROOT / "tools" / "tiberius-infer" / "FRONTIER.jsonl"

VALID_STATUSES = ("baseline", "accepted", "rejected")
SCORE_EPSILON = 0.15

HADRIANUS_CAP_MIB = 2048.0
BRIDGE_CAP_MIB = 1024.0
CLOSURE_MAX_REGRESS_RATIO = 0.05

# Shared watchdog constants for tools/tiberius-infer/ Unified Loss-Curve UI
INFER_VRAM_CAP_MIB = 21504.0
INFER_SYS_RAM_CAP_GIB = 145.0
INFER_OPTANE_CAP_C = 78.0

REPO_TRACKS: dict[str, dict[str, Any]] = {
    "air-eval-hygiene": {
        "group": "repo",
        "ceiling_score": 100.0,
        "ceiling_desc": "validate<=35s, lock<=35, strict=100%, unverified=0, ruff=0",
        "label": "NixOS Monorepo Eval & Hygiene (air)",
    },
    "linux-closure": {
        "group": "repo",
        "ceiling_score": 100.0,
        "ceiling_desc": "vm_tests>=6, eval_checks>=32, hadrianus<=2048MiB, bridge<=1024MiB",
        "label": "Linux Fleet Closures & VM DST (trajanus/pius)",
    },
}

INFER_TRACKS: dict[str, dict[str, Any]] = {
    "hy4-sq128-off": {
        "group": "tiberius-infer",
        "ceiling_score": 42.785,
        "ceiling_desc": "c1=36.3, c4/c8=45.5, prefill=1100 tok/s (RTX 2080 Ti + 5-ch DDR4)",
        "label": "Hy4-Flash SQ-128 (draft=off)",
    },
    "hy4-sq128-dfly2": {
        "group": "tiberius-infer",
        "ceiling_score": 42.785,
        "ceiling_desc": "c1=36.3, c4/c8=45.5, prefill=1100 tok/s (dfly2 spec)",
        "label": "Hy4-Flash SQ-128 (dfly2 spec)",
    },
    "hy4-sq96-off": {
        "group": "tiberius-infer",
        "ceiling_score": 54.585,
        "ceiling_desc": "c1=47.1, c4/c8=59.1, prefill=1300 tok/s (RTX 2080 Ti + 5-ch DDR4)",
        "label": "Hy4-Flash SQ-96 (draft=off)",
    },
    "hy4-sq96-dfly2": {
        "group": "tiberius-infer",
        "ceiling_score": 54.585,
        "ceiling_desc": "c1=47.1, c4/c8=59.1, prefill=1300 tok/s (dfly2 spec)",
        "label": "Hy4-Flash SQ-96 (dfly2 spec)",
    },
    "dsv41-iq2xxs": {
        "group": "tiberius-infer",
        "ceiling_score": 54.500,
        "ceiling_desc": "c1=35.0, c4=70.0, prefill=1600 tok/s (RTX 2080 Ti + 5-ch DDR4 + Optane)",
        "label": "DeepSeek-V4.1-Flash IQ2_XXS (763B)",
    },
    "dsv41-http-off": {
        "group": "tiberius-infer",
        "ceiling_score": 54.500,
        "ceiling_desc": "c1=35.0, c4=70.0, prefill=1600 tok/s (live HTTP off-ms4)",
        "label": "DeepSeek-V4.1-Flash IQ2_XXS Live HTTP (off-ms4)",
    },
    "dsv41-http-hybrid": {
        "group": "tiberius-infer",
        "ceiling_score": 33.500,
        "ceiling_desc": "c1=35.0, prefill=1600 tok/s (live HTTP base ceiling; DSpark spec lifts c1, c4=n/a)",
        "label": "DeepSeek-V4.1-Flash IQ2_XXS Live HTTP (DSpark hybrid)",
    },
}

STRICT_OPTION_TYPE_RE = re.compile(
    r"\b(?:types\.(?:bool|port|package|enum|strMatching|nonEmptyStr|path|pathInStore|"
    r"ints\.(?:positive|unsigned|between|u8|u16|u32)|numbers\.(?:nonnegative|positive|between)|"
    r"either|submodule)|mkEnableOption|mkPackageOption)\b"
)
MK_OPTION_RE = re.compile(r"\b(?:lib\.)?(?:mkOption|mkEnableOption|mkPackageOption)\b")
RUN_NIXOS_TEST_RE = re.compile(r"\brunNixOSTest\b")


def _fnum(metrics: dict[str, Any], key: str) -> float:
    val = metrics.get(key)
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return 0.0
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0:
        return 0.0
    return fval


def compute_score(track: str, metrics: dict[str, Any]) -> float | None:
    if track == "air-eval-hygiene":
        validate_s = _fnum(metrics, "validate_s")
        lock_nodes = _fnum(metrics, "flake_lock_nodes")
        strict_pct = _fnum(metrics, "strict_option_pct")
        unverified = _fnum(metrics, "unverified_active_profiles")
        ruff_err = _fnum(metrics, "ruff_errors")

        t_val = 35.0 * min(1.0, 35.0 / validate_s) if validate_s > 0.0 else 0.0
        t_lock = 15.0 * min(1.0, 35.0 / lock_nodes) if lock_nodes > 0.0 else 0.0
        t_strict = 25.0 * min(1.0, strict_pct / 100.0)
        t_unver = 15.0 * max(0.0, 1.0 - unverified / 12.0)
        t_ruff = 10.0 * max(0.0, 1.0 - ruff_err / 300.0)
        return round(t_val + t_lock + t_strict + t_unver + t_ruff, 1)

    if track == "linux-closure":
        vm_tests = _fnum(metrics, "vm_tests_passed")
        if vm_tests == 0.0:
            vm_tests = _fnum(metrics, "vm_tests")
        total_checks = _fnum(metrics, "total_eval_checks")
        hadrianus = _fnum(metrics, "hadrianus_mib")
        bridge = _fnum(metrics, "pius_unlock_bridge_mib")
        headroom: list[float] = []
        if hadrianus > 0.0:
            headroom.append(min(1.0, 1536.0 / hadrianus))
        if bridge > 0.0:
            headroom.append(min(1.0, 768.0 / bridge))
        closure_term = sum(headroom) / len(headroom) if headroom else 0.5
        raw = (
            50.0 * min(1.0, vm_tests / 6.0)
            + 25.0 * min(1.0, total_checks / 32.0)
            + 25.0 * closure_term
        )
        return round(raw, 1)

    return None


def load_entries(path: Path) -> list[tuple[int, dict[str, Any]]]:
    if not path.exists():
        raise FileNotFoundError(f"frontier file not found: {path}")
    out: list[tuple[int, dict[str, Any]]] = []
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
            raise TypeError(f"{path}:{idx}: expected JSON object")
        out.append((idx, obj))
    return out


def validate_entries(
    rows: list[tuple[int, dict[str, Any]]],
    tolerance: float = 0.0,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    errors: list[str] = []
    seen_keys: set[tuple[str, str]] = set()
    best_by_track: dict[str, dict[str, Any]] = {}
    counts_by_track: dict[str, dict[str, int]] = {}
    last_checks_count: int | None = None
    last_closures: dict[str, float] = {}

    required_str = ("ts", "track", "run", "commit", "status")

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
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(float(score))
        ):
            errors.append(f"{prefix}: 'score' must be a finite number")
            score_f = None
        else:
            score_f = float(score)
            if score_f < 0.0 or score_f > 100.0:
                errors.append(f"{prefix}: 'score' must be in [0, 100] (got {score_f})")

        metrics = entry.get("metrics")
        if not isinstance(metrics, dict):
            errors.append(f"{prefix}: 'metrics' must be an object")
            metrics = {}

        track = entry.get("track") if isinstance(entry.get("track"), str) else ""
        run = entry.get("run") if isinstance(entry.get("run"), str) else ""
        if track and track not in REPO_TRACKS:
            errors.append(
                f"{prefix}: unknown track {track!r}; expected one of {tuple(REPO_TRACKS)}"
            )
        if track and run:
            key_pair = (track, run)
            if key_pair in seen_keys:
                errors.append(f"{prefix}: duplicate (track, run) = ({track!r}, {run!r})")
            seen_keys.add(key_pair)

        if track in REPO_TRACKS and score_f is not None and isinstance(metrics, dict):
            expected = compute_score(track, metrics)
            if expected is not None and abs(score_f - expected) > SCORE_EPSILON:
                errors.append(
                    f"{prefix}: score {score_f:.1f} != formula score {expected:.1f} for track {track!r}"
                )

        if status == "accepted":
            if gates_ok is not True:
                errors.append(f"{prefix}: accepted run {run!r} has gates_ok={gates_ok!r}")

            had_mib = metrics.get("hadrianus_mib")
            if (
                isinstance(had_mib, (int, float))
                and not isinstance(had_mib, bool)
                and float(had_mib) > HADRIANUS_CAP_MIB
            ):
                errors.append(
                    f"{prefix}: accepted run {run!r} breaches hadrianus closure cap "
                    f"({had_mib} > {HADRIANUS_CAP_MIB} MiB)"
                )

            br_mib = metrics.get("pius_unlock_bridge_mib")
            if (
                isinstance(br_mib, (int, float))
                and not isinstance(br_mib, bool)
                and float(br_mib) > BRIDGE_CAP_MIB
            ):
                errors.append(
                    f"{prefix}: accepted run {run!r} breaches pius-unlock-bridge closure cap "
                    f"({br_mib} > {BRIDGE_CAP_MIB} MiB)"
                )

            notes_str = str(entry.get("notes", ""))
            if "[closure-justified]" not in notes_str:
                for mk, mv in metrics.items():
                    if (
                        mk.endswith("_mib")
                        and isinstance(mv, (int, float))
                        and not isinstance(mv, bool)
                    ):
                        prev_mib = last_closures.get(mk)
                        if prev_mib and float(mv) > prev_mib * (1.0 + CLOSURE_MAX_REGRESS_RATIO):
                            errors.append(
                                f"{prefix}: accepted run {run!r} regressed {mk} by >5% "
                                f"({prev_mib:.1f} -> {float(mv):.1f} MiB; add [closure-justified] if intentional)"
                            )

        if status in ("baseline", "accepted"):
            chk_cnt = metrics.get("total_eval_checks")
            if isinstance(chk_cnt, (int, float)) and not isinstance(chk_cnt, bool):
                chk_int = int(chk_cnt)
                if last_checks_count is not None and chk_int < last_checks_count:
                    errors.append(
                        f"{prefix}: total_eval_checks decreased ({last_checks_count} -> {chk_int}); "
                        "never relax verification to game eval speed"
                    )
                else:
                    last_checks_count = chk_int
            for mk, mv in metrics.items():
                if mk.endswith("_mib") and isinstance(mv, (int, float)) and not isinstance(mv, bool):
                    last_closures[mk] = float(mv)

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
                        f"{run!r} score {score_f:.1f} < previous frontier {prev['run']!r} ({prev_score:.1f})"
                    )
                else:
                    best_by_track[track] = entry
            else:
                best_by_track[track] = entry

    summary: dict[str, dict[str, Any]] = {}
    for track, best in best_by_track.items():
        spec = REPO_TRACKS.get(track, {})
        ceiling = spec.get("ceiling_score")
        pct = round(100.0 * float(best["score"]) / float(ceiling), 1) if ceiling else None
        summary[track] = {
            "best": best,
            "counts": counts_by_track.get(track, {}),
            "ceiling_score": ceiling,
            "ceiling_pct": pct,
        }
    return errors, summary


def collect_static_metrics(root: Path) -> dict[str, Any]:
    """Collect strictly read-only repository hygiene metrics without building closures."""
    root = root.resolve()
    metrics: dict[str, Any] = {}

    # 1. flake.lock node count & distinct nixpkgs revisions
    lock_path = root / "flake.lock"
    if lock_path.is_file():
        try:
            lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
            nodes = lock_data.get("nodes") or {}
            metrics["flake_lock_nodes"] = len(nodes) - (1 if "root" in nodes else 0)
            np_revs: set[str] = set()
            for node in nodes.values():
                if not isinstance(node, dict):
                    continue
                orig = node.get("original") or {}
                locked = node.get("locked") or {}
                repo = str(orig.get("repo") or locked.get("repo") or "").lower()
                if repo == "nixpkgs":
                    rev = str(locked.get("rev") or locked.get("narHash") or "")
                    if rev:
                        np_revs.add(rev)
            metrics["nixpkgs_dups"] = len(np_revs)
        except (OSError, json.JSONDecodeError):
            pass

    # 2. Option typing coverage & unverified option-declaring profiles
    total_opts = 0
    strict_opts = 0
    unverified_profiles = 0
    for base_sub in ("modules/nixos", "profiles"):
        base_dir = root / base_sub
        if not base_dir.is_dir():
            continue
        for p in sorted(base_dir.rglob("*.nix")):
            if not p.is_file():
                continue
            text = p.read_text(encoding="utf-8", errors="replace")
            matches = list(MK_OPTION_RE.finditer(text))
            if not matches:
                continue
            for m in matches:
                total_opts += 1
                token = m.group(0)
                window = text[m.start() : m.start() + 260]
                if (
                    "mkEnableOption" in token
                    or "mkPackageOption" in token
                    or STRICT_OPTION_TYPE_RE.search(window)
                ):
                    strict_opts += 1
            if base_sub == "profiles" and not re.search(r"\bassertions\s*=", text):
                unverified_profiles += 1

    metrics["total_options"] = total_opts
    metrics["strict_options"] = strict_opts
    metrics["strict_option_pct"] = round(100.0 * strict_opts / total_opts, 1) if total_opts else 100.0
    metrics["unverified_active_profiles"] = unverified_profiles

    # 3. Count VM tests under checks/*.nix
    checks_dir = root / "checks"
    vm_tests = 0
    if checks_dir.is_dir():
        for p in sorted(checks_dir.glob("*.nix")):
            text = p.read_text(encoding="utf-8", errors="replace")
            vm_tests += len(RUN_NIXOS_TEST_RE.findall(text))
    metrics["vm_tests"] = vm_tests

    # 4. ruff & shellcheck counts (if available on PATH, strictly read-only)
    py_files = [
        p
        for p in sorted(root.rglob("*.py"))
        if p.is_file()
        and not p.is_symlink()
        and ".git" not in p.parts
        and ".jj" not in p.parts
        and "result" not in p.parts
        and not p.relative_to(root).as_posix().startswith("tools/tiberius-infer/")
    ]
    ruff_bin = shutil.which("ruff")
    if ruff_bin and py_files:
        proc = subprocess.run(
            [ruff_bin, "check", "--no-cache", "--output-format", "json", *[str(p) for p in py_files]],
            capture_output=True,
            text=True,
            check=False,
        )
        try:
            diags = json.loads(proc.stdout) if proc.stdout.strip() else []
            metrics["ruff_errors"] = len(diags) if isinstance(diags, list) else (0 if proc.returncode == 0 else 1)
        except json.JSONDecodeError:
            metrics["ruff_errors"] = 0 if proc.returncode == 0 else 1

    sc_bin = shutil.which("shellcheck")
    sh_files: list[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        if any(part in {".git", ".jj", "target", "result", "node_modules"} for part in p.parts):
            continue
        rel = p.relative_to(root).as_posix()
        if rel.startswith("tools/tiberius-infer/"):
            continue
        if p.suffix.lower() in (".sh", ".bash"):
            sh_files.append(p)
        elif rel.startswith("scripts/") and p.suffix == "":
            try:
                first = p.open("r", encoding="utf-8", errors="replace").readline()
            except OSError:
                first = ""
            if first.startswith("#!") and ("sh" in first):
                sh_files.append(p)

    if sc_bin and sh_files:
        proc = subprocess.run(
            [sc_bin, "-f", "gcc", *[str(p) for p in sh_files]],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            metrics["shellcheck_errors"] = 0
        else:
            err_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
            metrics["shellcheck_errors"] = max(1, len(err_lines))

    return metrics


def measure_batched_checks_eval(root: Path) -> tuple[float, int]:
    """Time a single read-only batched evaluation of checks.x86_64-linux.*.drvPath."""
    t0 = time.monotonic()
    proc = subprocess.run(
        [
            "nix",
            "eval",
            "--no-write-lock-file",
            "--json",
            ".#checks.x86_64-linux",
            "--apply",
            "builtins.mapAttrs (_: v: v.drvPath)",
        ],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = round(time.monotonic() - t0, 2)
    if proc.returncode != 0:
        raise RuntimeError(f"nix eval checks failed ({proc.returncode}): {proc.stderr.strip()}")
    data = json.loads(proc.stdout)
    return elapsed, len(data)


def record_entry(
    frontier_path: Path,
    track: str,
    run: str,
    commit: str,
    status: str,
    metrics: dict[str, Any],
    gates_ok: bool,
    score: float | None = None,
    notes: str = "",
    source: str = "",
    ts: str | None = None,
) -> dict[str, Any]:
    if score is None:
        computed = compute_score(track, metrics)
        if computed is None:
            raise ValueError(f"unknown track {track!r}: explicit --score is required")
        score = computed
    if ts is None:
        ts = dt.datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    entry: dict[str, Any] = {
        "ts": ts,
        "track": track,
        "run": run,
        "commit": commit,
        "status": status,
        "score": round(float(score), 1),
        "gates_ok": bool(gates_ok),
        "metrics": metrics,
    }
    if notes:
        entry["notes"] = notes
    if source:
        entry["source"] = source

    existing: list[tuple[int, dict[str, Any]]] = []
    if frontier_path.exists():
        existing = load_entries(frontier_path)
    next_lineno = (existing[-1][0] + 1) if existing else 1
    errors, _ = validate_entries([*existing, (next_lineno, entry)])
    if errors:
        raise ValueError("frontier validation failed:\n  " + "\n  ".join(errors))

    frontier_path.parent.mkdir(parents=True, exist_ok=True)
    with frontier_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, separators=(", ", ": "), sort_keys=False) + "\n")
    return entry


def _fmt(val: Any, suffix: str = "", digits: int = 1) -> str:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return "-"
    return f"{float(val):.{digits}f}{suffix}"


def render_markdown(rows: list[tuple[int, dict[str, Any]]]) -> str:
    _, summary = validate_entries(rows)
    by_track: dict[str, list[dict[str, Any]]] = {}
    for _, entry in rows:
        by_track.setdefault(entry["track"], []).append(entry)

    ordered_tracks = [t for t in REPO_TRACKS if t in by_track] + [
        t for t in sorted(by_track) if t not in REPO_TRACKS
    ]

    lines: list[str] = [
        "# nixos Monorepo Frontier",
        "",
        "Generated from [`FRONTIER.jsonl`](FRONTIER.jsonl) via `./scripts/bench_repo.py render`.",
        "Monotonic non-regression and hard gates are enforced by `./scripts/bench_repo.py check`.",
        "",
        "## Current Frontier Summary",
        "",
        "| Track | Best Run | Commit | Score | % Ceiling | validate (s) | lock nodes | strict opts | unverified | ruff | VM tests |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for track in ordered_tracks:
        info = summary.get(track)
        if not info:
            continue
        best = info["best"]
        m = best.get("metrics", {})
        pct = f"{info['ceiling_pct']:.1f}%" if info["ceiling_pct"] is not None else "-"
        lines.append(
            f"| `{track}` | `{best['run']}` | `{best['commit']}` | **{best['score']:.1f}** | {pct} | "
            f"{_fmt(m.get('validate_s'))} | {_fmt(m.get('flake_lock_nodes'), digits=0)} | "
            f"{_fmt(m.get('strict_option_pct'), '%')} | {_fmt(m.get('unverified_active_profiles'), digits=0)} | "
            f"{_fmt(m.get('ruff_errors'), digits=0)} | {_fmt(m.get('vm_tests') or m.get('vm_tests_passed'), digits=0)} |"
        )

    lines.extend(["", "## Track History", ""])
    for track in ordered_tracks:
        spec = REPO_TRACKS.get(track, {})
        lines.append(f"### `{track}` — {spec.get('label', track)}")
        lines.append("")
        lines.append(
            "| # | Date | Run | Commit | Status | Score | Delta | validate (s) | lock | strict% | ruff | Gates | Notes |"
        )
        lines.append("| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |")
        prev_frontier: float | None = None
        for idx, entry in enumerate(by_track[track], start=1):
            m = entry.get("metrics", {})
            st = entry["status"]
            sc = float(entry["score"])
            delta_str = "base" if prev_frontier is None else f"{sc - prev_frontier:+.1f}"
            if st in ("baseline", "accepted"):
                prev_frontier = sc
            gates_s = "PASS" if entry.get("gates_ok") else "FAIL"
            notes_s = str(entry.get("notes", "")).replace("|", "/")
            lines.append(
                f"| {idx} | {entry['ts'][:10]} | `{entry['run']}` | `{entry['commit']}` | `{st}` | "
                f"{sc:.1f} | {delta_str} | {_fmt(m.get('validate_s'))} | "
                f"{_fmt(m.get('flake_lock_nodes'), digits=0)} | {_fmt(m.get('strict_option_pct'))} | "
                f"{_fmt(m.get('ruff_errors'), digits=0)} | {gates_s} | {notes_s} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_ascii_curve(
    rows: list[tuple[int, dict[str, Any]]],
    track_specs: dict[str, dict[str, Any]],
    track_filter: str | None = None,
    width: int = 56,
    height: int = 10,
) -> str:
    by_track: dict[str, list[dict[str, Any]]] = {}
    for _, entry in rows:
        t = entry["track"]
        if track_filter and t != track_filter:
            continue
        by_track.setdefault(t, []).append(entry)

    if not by_track:
        return "(no matching frontier entries)\n"

    blocks: list[str] = []
    ordered_tracks = [t for t in track_specs if t in by_track] + [
        t for t in sorted(by_track) if t not in track_specs
    ]
    for track in ordered_tracks:
        entries = by_track[track]
        spec = track_specs.get(track, {})
        ceiling = spec.get("ceiling_score")
        scores = [float(e["score"]) for e in entries]
        hi = max(scores + ([float(ceiling)] if ceiling is not None else [100.0]))
        lo = min(0.0, min(scores))
        span = max(hi - lo, 1e-6)

        grid = [[" " for _ in range(width)] for _ in range(height)]
        if ceiling is not None:
            cy = max(0, min(height - 1, height - 1 - round((float(ceiling) - lo) / span * (height - 1))))
            for x in range(width):
                grid[cy][x] = "-"

        n = len(entries)
        pts: list[tuple[int, int, str]] = []
        for idx, e in enumerate(entries):
            x = round(idx / max(n - 1, 1) * (width - 1)) if n > 1 else 0
            y = max(0, min(height - 1, height - 1 - round((float(e["score"]) - lo) / span * (height - 1))))
            ch = "x" if e["status"] == "rejected" else ("*" if e["status"] == "accepted" else "o")
            pts.append((x, y, ch))

        acc_pts = [(x, y) for (x, y, ch) in pts if ch != "x"]
        for i in range(1, len(acc_pts)):
            x0, y0 = acc_pts[i - 1]
            x1, y1 = acc_pts[i]
            steps = max(abs(x1 - x0), abs(y1 - y0), 1)
            for s in range(1, steps):
                xi = round(x0 + (x1 - x0) * s / steps)
                yi = round(y0 + (y1 - y0) * s / steps)
                if grid[yi][xi] in (" ", "-"):
                    grid[yi][xi] = "."

        for x, y, ch in pts:
            grid[y][x] = ch

        accepted = [e for e in entries if e["status"] != "rejected"]
        best = accepted[-1] if accepted else entries[-1]
        pct = f" ({100.0 * float(best['score']) / float(ceiling):.1f}% ceiling)" if ceiling else ""
        header = f"=== {track}: best={float(best['score']):.1f}{pct} [{best['run']}] ==="
        out = [header]
        for r in range(height):
            val = hi - (r / max(height - 1, 1)) * span
            out.append(f"{val:6.1f} |{''.join(grid[r])}|")
        out.append("       +" + "-" * width + "+")
        out.append(f"       runs 1..{n}   legend: o=baseline *=accepted x=rejected ---=ceiling")
        blocks.append("\n".join(out))
    return "\n\n".join(blocks) + "\n"


def _build_track_svg(
    track: str,
    entries: list[dict[str, Any]],
    ceiling: float | None,
    color: str,
    group: str,
) -> str:
    svg_w, svg_h = 640, 236
    pad_l, pad_r, pad_t, pad_b = 54, 24, 20, 34
    plot_w = svg_w - pad_l - pad_r
    plot_h = svg_h - pad_t - pad_b
    max_y = max([float(e["score"]) for e in entries] + ([float(ceiling)] if ceiling else [100.0])) * 1.06
    min_y = 0.0
    n = len(entries)

    def sx(i: int) -> float:
        if n <= 1:
            return pad_l + plot_w * 0.5
        return pad_l + (i / (n - 1)) * plot_w

    def sy(val: float) -> float:
        return pad_t + plot_h - ((val - min_y) / max(max_y - min_y, 1e-6)) * plot_h

    parts: list[str] = [
        f'<svg viewBox="0 0 {svg_w} {svg_h}" class="chart-svg" role="img" aria-label="{html.escape(track)} curve">'
    ]
    for tick in range(5):
        yv = min_y + (max_y - min_y) * tick / 4.0
        yp = sy(yv)
        parts.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{svg_w - pad_r}" y2="{yp:.1f}" stroke="#1e293b" stroke-width="1"/>'
            f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yv:.1f}</text>'
        )

    if ceiling is not None:
        cy = sy(float(ceiling))
        parts.append(
            f'<line x1="{pad_l}" y1="{cy:.1f}" x2="{svg_w - pad_r}" y2="{cy:.1f}" '
            f'stroke="#f87171" stroke-width="1.5" stroke-dasharray="6 4"/>'
            f'<text x="{svg_w - pad_r}" y="{cy - 5:.1f}" text-anchor="end" fill="#f87171" font-size="11">'
            f"Ceiling {float(ceiling):.2f}</text>"
        )

    acc_coords: list[str] = []
    for idx, e in enumerate(entries):
        if e["status"] != "rejected":
            acc_coords.append(f"{sx(idx):.1f},{sy(float(e['score'])):.1f}")

    if len(acc_coords) >= 2:
        first_x = acc_coords[0].split(",")[0]
        last_x = acc_coords[-1].split(",")[0]
        base_y = f"{pad_t + plot_h:.1f}"
        poly = " ".join([f"{first_x},{base_y}", *acc_coords, f"{last_x},{base_y}"])
        parts.append(f'<polygon points="{poly}" fill="{color}" fill-opacity="0.14"/>')
        parts.append(
            f'<polyline points="{" ".join(acc_coords)}" fill="none" stroke="{color}" stroke-width="2.5"/>'
        )

    for idx, e in enumerate(entries):
        px, py = sx(idx), sy(float(e["score"]))
        m = e.get("metrics", {})
        if group == "repo":
            detail = (
                f"validate={_fmt(m.get('validate_s'), 's')} lock={_fmt(m.get('flake_lock_nodes'), digits=0)} "
                f"strict={_fmt(m.get('strict_option_pct'), '%')} ruff={_fmt(m.get('ruff_errors'), digits=0)} "
                f"vm={_fmt(m.get('vm_tests') or m.get('vm_tests_passed'), digits=0)}"
            )
        else:
            detail = (
                f"c1={_fmt(m.get('c1_decode'), digits=2)} c4={_fmt(m.get('c4_aggregate'), digits=2)} "
                f"4K={_fmt(m.get('prefill_4096'), digits=0)} VRAM={_fmt(m.get('peak_vram_mib'), digits=0)}MiB "
                f"RAM={_fmt(m.get('peak_sys_ram_gib'), digits=1)}GiB Optane={_fmt(m.get('optane_max_media_c'), 'C', digits=0)}"
            )
        tip = f"{e['run']} ({e['status']}, {e['commit']}) | score={float(e['score']):.3f} | {detail}"
        if e.get("notes"):
            tip += f" | {e['notes']}"

        if e["status"] == "rejected":
            parts.append(
                f'<g class="pt" data-tip="{html.escape(tip)}">'
                f'<line x1="{px - 4:.1f}" y1="{py - 4:.1f}" x2="{px + 4:.1f}" y2="{py + 4:.1f}" stroke="#ef4444" stroke-width="2"/>'
                f'<line x1="{px - 4:.1f}" y1="{py + 4:.1f}" x2="{px + 4:.1f}" y2="{py - 4:.1f}" stroke="#ef4444" stroke-width="2"/>'
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="9" fill="transparent"/></g>'
            )
        else:
            fill = "#0f172a" if e["status"] == "baseline" else color
            parts.append(
                f'<g class="pt" data-tip="{html.escape(tip)}">'
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{fill}" stroke="{color}" stroke-width="2"/>'
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="9" fill="transparent"/></g>'
            )
        if idx in (0, n - 1) or n <= 6:
            lbl = str(e["run"])[:16]
            parts.append(
                f'<text x="{px:.1f}" y="{svg_h - 10}" text-anchor="middle" fill="#94a3b8" font-size="10">'
                f"{html.escape(lbl)}</text>"
            )

    parts.append("</svg>")
    return "".join(parts)


def _watchdog_meter(label: str, value: float | None, cap: float, unit: str) -> str:
    if value is None:
        return (
            f'<div class="cap-row"><span class="cap-lbl">{html.escape(label)}</span>'
            f'<div class="cap-bar"><div class="cap-fill" style="width:0%"></div></div>'
            f'<span class="cap-val">n/a / {cap:.0f} {unit}</span></div>'
        )
    pct = min(100.0, max(0.0, 100.0 * value / cap))
    cls = "cap-crit" if value >= cap else ("cap-warn" if pct >= 92.0 else "cap-ok")
    return (
        f'<div class="cap-row"><span class="cap-lbl">{html.escape(label)}</span>'
        f'<div class="cap-bar"><div class="cap-fill {cls}" style="width:{pct:.1f}%"></div></div>'
        f'<span class="cap-val">{value:.1f} / {cap:.0f} {unit}</span></div>'
    )


def render_unified_html(
    repo_rows: list[tuple[int, dict[str, Any]]],
    infer_rows: list[tuple[int, dict[str, Any]]],
    track_filter: str | None = None,
) -> str:
    """Render standalone zero-framework HTML/SVG Unified Frontier Loss-Curve UI."""
    all_specs = {**REPO_TRACKS, **INFER_TRACKS}
    palette = ["#38bdf8", "#22c55e", "#f59e0b", "#c084fc", "#fb7185", "#2dd4bf", "#a3e635"]

    combined: list[tuple[str, dict[str, Any]]] = []
    for _, e in repo_rows:
        if not track_filter or e["track"] == track_filter:
            combined.append(("repo", e))
    for _, e in infer_rows:
        if not track_filter or e["track"] == track_filter:
            combined.append(("tiberius-infer", e))

    by_track: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for grp, e in combined:
        by_track.setdefault(e["track"], []).append((grp, e))

    ordered_tracks = [t for t in REPO_TRACKS if t in by_track] + [
        t for t in INFER_TRACKS if t in by_track
    ] + [t for t in sorted(by_track) if t not in all_specs]

    cards_html: list[str] = []
    charts_html: list[str] = []
    table_rows: list[str] = []

    for tidx, track in enumerate(ordered_tracks):
        grp_entries = by_track[track]
        grp = grp_entries[0][0]
        entries = [e for _, e in grp_entries]
        spec = all_specs.get(track, {"group": grp, "label": track, "ceiling_score": None})
        ceiling = spec.get("ceiling_score")
        color = palette[tidx % len(palette)]
        accepted = [e for e in entries if e["status"] != "rejected"]
        best = accepted[-1] if accepted else entries[-1]
        bm = best.get("metrics", {})
        pct = f"{100.0 * float(best['score']) / float(ceiling):.1f}%" if ceiling else "n/a"

        if grp == "repo":
            sub_meta = (
                f"validate={_fmt(bm.get('validate_s'), 's')} | lock={_fmt(bm.get('flake_lock_nodes'), digits=0)} | "
                f"strict={_fmt(bm.get('strict_option_pct'), '%')} | ruff={_fmt(bm.get('ruff_errors'), digits=0)}"
            )
            caps_html = (
                _watchdog_meter("hadrianus", bm.get("hadrianus_mib"), HADRIANUS_CAP_MIB, "MiB")
                + _watchdog_meter("unlock-bridge", bm.get("pius_unlock_bridge_mib"), BRIDGE_CAP_MIB, "MiB")
            )
        else:
            sub_meta = (
                f"c1={_fmt(bm.get('c1_decode'), digits=2)} | c4={_fmt(bm.get('c4_aggregate'), digits=2)} | "
                f"4K={_fmt(bm.get('prefill_4096'), digits=0)} | 32K={_fmt(bm.get('prefill_32000'), digits=0)}"
            )
            caps_html = (
                _watchdog_meter("VRAM", bm.get("peak_vram_mib"), INFER_VRAM_CAP_MIB, "MiB")
                + _watchdog_meter("SysRAM", bm.get("peak_sys_ram_gib"), INFER_SYS_RAM_CAP_GIB, "GiB")
                + _watchdog_meter("Optane", bm.get("optane_max_media_c"), INFER_OPTANE_CAP_C, "C")
            )

        cards_html.append(
            f'<div class="card" data-group="{html.escape(grp)}" data-track="{html.escape(track)}">'
            f'<div class="card-top"><span class="card-track" style="color:{color}">{html.escape(track)}</span>'
            f'<span class="grp-tag grp-{html.escape(grp)}">{html.escape(grp)}</span></div>'
            f'<div class="card-score">{float(best["score"]):.2f} <span class="card-pct">{pct}</span></div>'
            f'<div class="card-meta">{html.escape(best["run"])} @ {html.escape(best["commit"])}</div>'
            f'<div class="card-metrics">{html.escape(sub_meta)}</div>'
            f"</div>"
        )

        svg = _build_track_svg(track, entries, ceiling, color, grp)
        charts_html.append(
            f'<section class="panel" data-group="{html.escape(grp)}" data-track="{html.escape(track)}">'
            f'<div class="panel-head"><div><h2>{html.escape(str(spec.get("label", track)))} '
            f'<code>{html.escape(track)}</code></h2>'
            f'<div class="ceil-desc">{html.escape(str(spec.get("ceiling_desc", "")))}</div></div>'
            f'<span class="pill" style="border-color:{color};color:{color}">best {float(best["score"]):.2f} ({pct})</span></div>'
            f"{svg}"
            f'<div class="caps-wrap">{caps_html}</div>'
            f"</section>"
        )

        for e in entries:
            m = e.get("metrics", {})
            st = e["status"]
            key_metric = (
                f"validate={_fmt(m.get('validate_s'), 's')} lock={_fmt(m.get('flake_lock_nodes'), digits=0)} ruff={_fmt(m.get('ruff_errors'), digits=0)}"
                if grp == "repo"
                else f"c1={_fmt(m.get('c1_decode'), digits=2)} c4={_fmt(m.get('c4_aggregate'), digits=2)} VRAM={_fmt(m.get('peak_vram_mib'), digits=0)}"
            )
            table_rows.append(
                f'<tr data-group="{html.escape(grp)}" data-track="{html.escape(track)}" class="st-{html.escape(st)}">'
                f'<td><span class="grp-tag grp-{html.escape(grp)}">{html.escape(grp)}</span></td>'
                f'<td><code>{html.escape(track)}</code></td>'
                f'<td>{html.escape(str(e["ts"])[:10])}</td>'
                f'<td><code>{html.escape(str(e["run"]))}</code></td>'
                f'<td><code>{html.escape(str(e["commit"]))}</code></td>'
                f'<td><span class="badge badge-{html.escape(st)}">{html.escape(st)}</span></td>'
                f'<td class="num"><b>{float(e["score"]):.2f}</b></td>'
                f'<td class="mono">{html.escape(key_metric)}</td>'
                f'<td>{html.escape(str(e.get("notes", "")))}</td></tr>'
            )

    filter_btns = [
        '<button class="fbtn active" data-filter="all">All Tracks</button>',
        '<button class="fbtn" data-filter="group:repo">Repo Frontier</button>',
        '<button class="fbtn" data-filter="group:tiberius-infer">tiberius-infer (5)</button>',
    ] + [
        f'<button class="fbtn" data-filter="track:{html.escape(t)}">{html.escape(t)}</button>'
        for t in ordered_tracks
    ]

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>nixos Unified Frontier &amp; Loss-Curve Viewer</title>
<style>
:root {{ --bg:#0b1120; --panel:#111827; --border:#1f2937; --text:#e2e8f0; --muted:#94a3b8; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; padding:24px; background:var(--bg); color:var(--text); font:14px/1.5 ui-sans-serif,system-ui,-apple-system,sans-serif; }}
header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:flex-start; gap:12px; margin-bottom:18px; }}
h1 {{ margin:0; font-size:20px; letter-spacing:-0.01em; }}
.sub {{ color:var(--muted); font-size:12px; margin-top:2px; }}
.filters {{ display:flex; flex-wrap:wrap; gap:6px; }}
.fbtn {{ background:var(--panel); color:var(--text); border:1px solid var(--border); padding:5px 11px; border-radius:999px; cursor:pointer; font-size:12px; }}
.fbtn.active {{ background:#1e293b; border-color:#38bdf8; color:#38bdf8; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:12px; margin-bottom:20px; }}
.card {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px; }}
.card-top {{ display:flex; justify-content:space-between; align-items:center; gap:6px; }}
.card-track {{ font-size:12px; font-weight:600; font-family:ui-monospace,monospace; }}
.card-score {{ font-size:24px; font-weight:700; margin:4px 0; }}
.card-pct {{ font-size:12px; color:var(--muted); font-weight:500; }}
.card-meta,.card-metrics,.mono {{ font-size:12px; color:var(--muted); font-family:ui-monospace,monospace; }}
.grp-tag {{ font-size:10px; padding:1px 7px; border-radius:999px; font-family:ui-monospace,monospace; border:1px solid var(--border); }}
.grp-repo {{ color:#38bdf8; border-color:#1e3a5f; background:#0c1e35; }}
.grp-tiberius-infer {{ color:#fbbf24; border-color:#533b0c; background:#231906; }}
.charts {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(460px,1fr)); gap:16px; margin-bottom:24px; }}
.panel {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px; }}
.panel-head {{ display:flex; justify-content:space-between; align-items:flex-start; gap:8px; margin-bottom:8px; }}
.panel h2 {{ margin:0; font-size:15px; }}
.panel code {{ color:var(--muted); font-size:12px; }}
.ceil-desc {{ font-size:11px; color:var(--muted); margin-top:2px; }}
.pill {{ border:1px solid; border-radius:999px; padding:2px 9px; font-size:12px; font-family:ui-monospace,monospace; white-space:nowrap; }}
.chart-svg {{ width:100%; height:auto; display:block; }}
.pt {{ cursor:pointer; }}
.caps-wrap {{ margin-top:10px; padding-top:8px; border-top:1px solid var(--border); display:grid; gap:5px; }}
.cap-row {{ display:grid; grid-template-columns:96px 1fr 130px; align-items:center; gap:8px; font-size:11px; font-family:ui-monospace,monospace; }}
.cap-lbl {{ color:var(--muted); }}
.cap-bar {{ height:7px; background:#0f172a; border-radius:999px; overflow:hidden; border:1px solid #1e293b; }}
.cap-fill {{ height:100%; border-radius:999px; }}
.cap-ok {{ background:#22c55e; }}
.cap-warn {{ background:#f59e0b; }}
.cap-crit {{ background:#ef4444; }}
.cap-val {{ text-align:right; color:var(--muted); }}
#tip {{ position:fixed; pointer-events:none; background:#020617; color:#f8fafc; border:1px solid #334155; padding:8px 10px; border-radius:6px; font:12px ui-monospace,monospace; max-width:500px; display:none; z-index:99; }}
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
  <div>
    <h1>nixos Unified Frontier &amp; Loss-Curve Viewer</h1>
    <div class="sub">Root repo eval/closure tracks (FRONTIER.jsonl) + tiberius-infer hardware tracks (tools/tiberius-infer/FRONTIER.jsonl) | Keys: a=all r=repo t=infer</div>
  </div>
  <div class="filters">{"".join(filter_btns)}</div>
</header>
<div class="cards">{"".join(cards_html)}</div>
<div class="charts">{"".join(charts_html)}</div>
<table>
  <thead><tr><th>Suite</th><th>Track</th><th>Date</th><th>Run</th><th>Commit</th><th>Status</th><th class="num">Score</th><th>Key Metrics</th><th>Notes</th></tr></thead>
  <tbody>{"".join(table_rows)}</tbody>
</table>
<div id="tip"></div>
<script>
const tip = document.getElementById('tip');
document.querySelectorAll('.pt').forEach(el => {{
  el.addEventListener('mouseenter', () => {{ tip.textContent = el.dataset.tip; tip.style.display = 'block'; }});
  el.addEventListener('mousemove', e => {{ tip.style.left = Math.min(window.innerWidth - 520, e.clientX + 12) + 'px'; tip.style.top = (e.clientY + 12) + 'px'; }});
  el.addEventListener('mouseleave', () => {{ tip.style.display = 'none'; }});
}});
function applyFilter(f) {{
  document.querySelectorAll('.fbtn').forEach(b => b.classList.toggle('active', b.dataset.filter === f));
  document.querySelectorAll('[data-track]').forEach(el => {{
    let show = true;
    if (f.startsWith('group:')) show = el.dataset.group === f.slice(6);
    else if (f.startsWith('track:')) show = el.dataset.track === f.slice(6);
    el.classList.toggle('hidden', !show);
  }});
}}
document.querySelectorAll('.fbtn').forEach(btn => btn.addEventListener('click', () => applyFilter(btn.dataset.filter)));
window.addEventListener('keydown', e => {{
  if (e.target.tagName === 'INPUT') return;
  if (e.key === 'a') applyFilter('all');
  if (e.key === 'r') applyFilter('group:repo');
  if (e.key === 't') applyFilter('group:tiberius-infer');
}});
</script>
</body>
</html>
"""


def run_self_test() -> int:
    # 1. Formula verification against R0 measured baseline (#39)
    r0_metrics = {
        "validate_s": 215.4,
        "checks_eval_s": 67.7,
        "flake_lock_nodes": 68,
        "nixpkgs_dups": 8,
        "strict_option_pct": 59.8,
        "unverified_active_profiles": 6,
        "ruff_errors": 272,
        "vm_tests": 2,
        "total_eval_checks": 27,
    }
    s_r0 = compute_score("air-eval-hygiene", r0_metrics)
    assert s_r0 == 36.8, f"expected R0 score 36.8, got {s_r0}"

    s_r4 = compute_score(
        "air-eval-hygiene",
        {
            "validate_s": 34.0,
            "flake_lock_nodes": 35,
            "strict_option_pct": 90.0,
            "unverified_active_profiles": 0,
            "ruff_errors": 0,
        },
    )
    assert s_r4 == 97.5, f"expected R4 score 97.5, got {s_r4}"

    with tempfile.TemporaryDirectory(prefix="bench_repo_test_") as td:
        tmp = Path(td)
        fp = tmp / "FRONTIER.jsonl"
        infer_fp = tmp / "infer_FRONTIER.jsonl"
        html_out = tmp / "unified.html"

        record_entry(
            fp,
            track="air-eval-hygiene",
            run="r0-base",
            commit="aaaa111",
            status="baseline",
            metrics=r0_metrics,
            gates_ok=True,
            notes="baseline",
        )
        record_entry(
            fp,
            track="air-eval-hygiene",
            run="r1-batched",
            commit="bbbb222",
            status="accepted",
            metrics={
                "validate_s": 70.0,
                "flake_lock_nodes": 68,
                "strict_option_pct": 59.8,
                "unverified_active_profiles": 6,
                "ruff_errors": 272,
                "total_eval_checks": 27,
            },
            gates_ok=True,
            notes="batched checks",
        )
        record_entry(
            fp,
            track="air-eval-hygiene",
            run="r1-rejected",
            commit="cccc333",
            status="rejected",
            metrics={
                "validate_s": 90.0,
                "flake_lock_nodes": 68,
                "strict_option_pct": 59.8,
                "unverified_active_profiles": 6,
                "ruff_errors": 272,
            },
            gates_ok=False,
            notes="failed gate",
        )

        # Monotonic regression on accepted MUST fail
        try:
            record_entry(
                fp,
                track="air-eval-hygiene",
                run="bad-reg",
                commit="dddd444",
                status="accepted",
                metrics=r0_metrics,
                gates_ok=True,
            )
            raise AssertionError("expected monotonic regression error")
        except ValueError as exc:
            assert "monotonic regression" in str(exc), str(exc)

        # Decreasing total_eval_checks MUST fail
        try:
            record_entry(
                fp,
                track="air-eval-hygiene",
                run="bad-dropped-checks",
                commit="eeee555",
                status="accepted",
                metrics={
                    "validate_s": 40.0,
                    "flake_lock_nodes": 40,
                    "strict_option_pct": 90.0,
                    "unverified_active_profiles": 0,
                    "ruff_errors": 0,
                    "total_eval_checks": 20,
                },
                gates_ok=True,
            )
            raise AssertionError("expected dropped check count failure")
        except ValueError as exc:
            assert "total_eval_checks decreased" in str(exc), str(exc)

        # Linux closure cap breach MUST fail
        record_entry(
            fp,
            track="linux-closure",
            run="lin-r0",
            commit="1111111",
            status="baseline",
            metrics={
                "vm_tests_passed": 2,
                "total_eval_checks": 27,
                "hadrianus_mib": 1400.0,
                "pius_unlock_bridge_mib": 650.0,
            },
            gates_ok=True,
        )
        try:
            record_entry(
                fp,
                track="linux-closure",
                run="lin-over-cap",
                commit="2222222",
                status="accepted",
                metrics={
                    "vm_tests_passed": 6,
                    "total_eval_checks": 32,
                    "hadrianus_mib": 2200.0,
                    "pius_unlock_bridge_mib": 650.0,
                },
                gates_ok=True,
            )
            raise AssertionError("expected hadrianus cap breach")
        except ValueError as exc:
            assert "hadrianus closure cap" in str(exc), str(exc)

        # Seed mock tiberius-infer frontier to test Unified HTML viewer
        infer_fp.write_text(
            json.dumps(
                {
                    "ts": "2026-11-29T06:00:00Z",
                    "track": "dsv41-iq2xxs",
                    "model": "deepseek-v4.1-flash",
                    "run": "ti-dsv41-gen134",
                    "commit": "6bdc4ee",
                    "status": "accepted",
                    "score": 35.834,
                    "gates_ok": True,
                    "metrics": {
                        "c1_decode": 29.59,
                        "c4_aggregate": 54.23,
                        "peak_vram_mib": 20812.0,
                        "peak_sys_ram_gib": 104.0,
                        "optane_max_media_c": 67.0,
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )

        # Static collector on tiny fixture
        (tmp / "flake.lock").write_text(
            json.dumps(
                {
                    "nodes": {
                        "root": {},
                        "nixpkgs": {"locked": {"repo": "nixpkgs", "rev": "abc"}},
                        "flake-utils": {"locked": {"repo": "flake-utils", "rev": "def"}},
                    }
                }
            ),
            encoding="utf-8",
        )
        (tmp / "modules" / "nixos").mkdir(parents=True)
        (tmp / "modules" / "nixos" / "m.nix").write_text(
            '{ lib, ... }: { options.x.enable = lib.mkEnableOption "x"; }\n',
            encoding="utf-8",
        )
        (tmp / "checks").mkdir()
        (tmp / "checks" / "vm-demo.nix").write_text(
            "{ pkgs }: { demo = pkgs.testers.runNixOSTest {}; }\n", encoding="utf-8"
        )
        snap = collect_static_metrics(tmp)
        assert snap["flake_lock_nodes"] == 2, snap
        assert snap["nixpkgs_dups"] == 1, snap
        assert snap["strict_option_pct"] == 100.0, snap
        assert snap["vm_tests"] == 1, snap

        repo_rows = load_entries(fp)
        infer_rows = load_entries(infer_fp)
        errs, summary = validate_entries(repo_rows)
        assert not errs and "air-eval-hygiene" in summary and "linux-closure" in summary

        md = render_markdown(repo_rows)
        assert "r1-batched" in md and "lin-r0" in md

        asc = render_ascii_curve(repo_rows, REPO_TRACKS)
        assert "air-eval-hygiene" in asc and "linux-closure" in asc

        html_doc = render_unified_html(repo_rows, infer_rows)
        html_out.write_text(html_doc, encoding="utf-8")
        assert "<svg" in html_doc
        assert "air-eval-hygiene" in html_doc and "dsv41-iq2xxs" in html_doc
        assert "21504" in html_doc and "145" in html_doc and "78" in html_doc
        assert "<script src=" not in html_doc and "<link href=" not in html_doc

    print(
        "bench_repo self-test PASSED (reward formula, monotonicity, check-count/closure caps, static collector, unified HTML UI)"
    )
    return 0


def _resolve_frontier_path(args: argparse.Namespace) -> Path:
    if getattr(args, "file", None):
        return Path(args.file)
    return Path(args.root) / "FRONTIER.jsonl"


def cmd_check(args: argparse.Namespace) -> int:
    path = _resolve_frontier_path(args)
    try:
        rows = load_entries(path)
    except (FileNotFoundError, TypeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    errors, summary = validate_entries(rows, tolerance=args.tolerance)
    if errors:
        print(f"REPO FRONTIER CHECK FAILED ({len(errors)} error(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(f"REPO FRONTIER CHECK PASSED ({len(rows)} entries across {len(summary)} track(s)):")
    for track, info in summary.items():
        b = info["best"]
        c = info["counts"]
        pct = f" ({info['ceiling_pct']:.1f}% ceiling)" if info["ceiling_pct"] is not None else ""
        print(
            f"  {track:18s} best={float(b['score']):5.1f}{pct:16s} run={b['run']} "
            f"[base={c.get('baseline', 0)} acc={c.get('accepted', 0)} rej={c.get('rejected', 0)}]"
        )
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    if args.linux_closures and sys.platform == "darwin":
        print(
            "ERROR: refusing --linux-closures on macOS air (never build/measure Linux closures on air)",
            file=sys.stderr,
        )
        return 2

    metrics = collect_static_metrics(root)

    if args.measure_eval and not args.static_only:
        try:
            checks_s, checks_n = measure_batched_checks_eval(root)
            metrics["checks_eval_s"] = checks_s
            metrics["total_eval_checks"] = checks_n
        except RuntimeError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

    if args.run_validate and not args.static_only:
        t0 = time.monotonic()
        proc = subprocess.run(
            ["./scripts/validate", "--strict"],
            cwd=str(root),
            check=False,
        )
        metrics["validate_s"] = round(time.monotonic() - t0, 2)
        metrics["validate_exit_code"] = proc.returncode

    score = compute_score("air-eval-hygiene", metrics) if "validate_s" in metrics else None
    payload = {
        "ts": dt.datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "platform": sys.platform,
        "root": str(root),
        "metrics": metrics,
        "air_eval_hygiene_score": score,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Repo read-only benchmark snapshot ({root}):")
        for k in sorted(metrics):
            print(f"  {k:28s} = {metrics[k]}")
        if score is not None:
            print(f"  {'air-eval-hygiene score':28s} = {score:.1f} / 100.0")
    return 0


def cmd_record(args: argparse.Namespace) -> int:
    path = _resolve_frontier_path(args)
    metrics: dict[str, Any] = {}
    if args.metrics_json:
        parsed = json.loads(args.metrics_json)
        if not isinstance(parsed, dict):
            print("ERROR: --metrics-json must be a JSON object", file=sys.stderr)
            return 1
        metrics.update(parsed)
    gates_ok = not args.gates_fail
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
            notes=args.notes or "",
            source=args.source or "",
            ts=args.ts,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"RECORDED {entry['track']} {entry['run']} ({entry['status']}) score={entry['score']:.1f}")
    if args.render and args.md_out:
        rows = load_entries(path)
        Path(args.md_out).write_text(render_markdown(rows), encoding="utf-8")
        print(f"RENDERED {args.md_out}")
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    path = _resolve_frontier_path(args)
    rows = load_entries(path)
    errors, _ = validate_entries(rows)
    if errors:
        print("ERROR: refusing to render invalid frontier:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    md = render_markdown(rows)
    if args.out and args.out != "-":
        Path(args.out).write_text(md, encoding="utf-8")
        print(f"Rendered {args.out} ({len(rows)} entries)")
    else:
        print(md, end="")
    return 0


def cmd_curve(args: argparse.Namespace) -> int:
    path = _resolve_frontier_path(args)
    rows = load_entries(path)
    errors, _ = validate_entries(rows)
    if errors:
        print("ERROR: invalid repo frontier:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    if args.infer_file:
        infer_path = Path(args.infer_file)
    else:
        sibling_infer = Path(args.root).resolve().parent / "tiberius-infer" / "FRONTIER.jsonl"
        legacy_infer = Path(args.root) / "tools" / "tiberius-infer" / "FRONTIER.jsonl"
        infer_path = sibling_infer if sibling_infer.is_file() else legacy_infer
    infer_rows: list[tuple[int, dict[str, Any]]] = []
    if infer_path.is_file():
        infer_rows = load_entries(infer_path)

    print(
        render_ascii_curve(
            rows,
            REPO_TRACKS,
            track_filter=args.track,
            width=args.width,
            height=args.height,
        ),
        end="",
    )
    if infer_rows and (args.include_infer or (args.track and args.track in INFER_TRACKS)):
        print(
            render_ascii_curve(
                infer_rows,
                INFER_TRACKS,
                track_filter=args.track,
                width=args.width,
                height=args.height,
            ),
            end="",
        )

    if args.html:
        html_path = Path(args.html)
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(
            render_unified_html(rows, infer_rows, track_filter=args.track),
            encoding="utf-8",
        )
        print(
            f"Wrote Unified Frontier Loss-Curve HTML UI to {html_path} "
            f"({len(rows)} repo + {len(infer_rows)} tiberius-infer entries)"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="nixos monorepo frontier benchmark, gate verifier, and Unified Loss-Curve UI"
    )
    parser.add_argument("--self-test", action="store_true", help="Run isolated self-tests")
    sub = parser.add_subparsers(dest="cmd")

    p_bench = sub.add_parser("bench", help="Collect read-only repo metrics snapshot")
    p_bench.add_argument("--root", default=str(DEFAULT_ROOT))
    p_bench.add_argument("--static-only", action="store_true", help="Skip nix eval/validate calls")
    p_bench.add_argument("--measure-eval", action="store_true", help="Time batched checks.x86_64-linux eval")
    p_bench.add_argument("--run-validate", action="store_true", help="Time ./scripts/validate --strict")
    p_bench.add_argument("--linux-closures", action="store_true", help="Linux-only closure sizing")
    p_bench.add_argument("--json", action="store_true", help="Emit JSON snapshot")

    p_chk = sub.add_parser("check", help="Validate FRONTIER.jsonl schema, gates, and monotonicity")
    p_chk.add_argument("--root", default=str(DEFAULT_ROOT))
    p_chk.add_argument("--file", default=None)
    p_chk.add_argument("--tolerance", type=float, default=0.0)

    p_rec = sub.add_parser("record", help="Append a verified run to FRONTIER.jsonl")
    p_rec.add_argument("--root", default=str(DEFAULT_ROOT))
    p_rec.add_argument("--file", default=None)
    p_rec.add_argument("--track", required=True, choices=tuple(REPO_TRACKS))
    p_rec.add_argument("--run", required=True)
    p_rec.add_argument("--commit", required=True)
    p_rec.add_argument("--status", choices=VALID_STATUSES, default="accepted")
    p_rec.add_argument("--score", type=float, default=None)
    p_rec.add_argument("--metrics-json", required=True)
    p_rec.add_argument("--gates-ok", action="store_true")
    p_rec.add_argument("--gates-fail", action="store_true")
    p_rec.add_argument("--notes", default="")
    p_rec.add_argument("--source", default="")
    p_rec.add_argument("--ts", default=None)
    p_rec.add_argument("--render", action="store_true")
    p_rec.add_argument("--md-out", default=None)

    p_ren = sub.add_parser("render", help="Render deterministic Markdown summary from FRONTIER.jsonl")
    p_ren.add_argument("--root", default=str(DEFAULT_ROOT))
    p_ren.add_argument("--file", default=None)
    p_ren.add_argument("--out", default="-", help="Output file path, or '-' for stdout")

    p_cur = sub.add_parser("curve", help="Render ASCII curves and Unified HTML/SVG Loss-Curve UI")
    p_cur.add_argument("--root", default=str(DEFAULT_ROOT))
    p_cur.add_argument("--file", default=None)
    p_cur.add_argument("--infer-file", default=None)
    p_cur.add_argument("--track", default=None)
    p_cur.add_argument("--include-infer", action="store_true", help="Also print tiberius-infer ASCII curves")
    p_cur.add_argument("--width", type=int, default=56)
    p_cur.add_argument("--height", type=int, default=10)
    p_cur.add_argument("--html", default=None, help="Output path for standalone Unified HTML/SVG UI")

    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.cmd == "bench":
        return cmd_bench(args)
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
    raise SystemExit(main())
