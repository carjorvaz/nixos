#!/usr/bin/env python3
"""Human-gated Fleet Diff & Activation Triage Inbox for nixos monorepo.

Paradigm "Superhuman Decision Inbox" (zero external deps, Python 3.10+ stdlib only):
- Strictly read-only and non-mutating: NEVER runs `switch`, `boot`, Linux builds on
  macOS `air`, or secret decryption.
- Discovers NixOS and nix-darwin hosts from `flake.nix`.
- Collects invariant badges (`REPO-L01..L07`, `air` APFS free GiB warning, `flake.lock`
  node/nixpkgs counts, optional `dix` closure diffs & kernel/CUDA alarms).
- Generates a keyboard-first (`j/k` navigate, `s` copy `switch`, `b` copy `boot`,
  `d` inspect diff) standalone HTML/TUI Decision Inbox.
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_ROOT = Path(__file__).resolve().parent.parent
UTC = getattr(dt, "UTC", None) or dt.timezone(dt.timedelta(0))

HOST_METADATA: dict[str, dict[str, Any]] = {
    "trajanus": {
        "platform": "x86_64-linux",
        "channel": "nixpkgs-unstable",
        "role": "Primary workstation & fast remote Linux builder (kvm, nixos-test, big-parallel)",
        "build_host": "root@trajanus",
        "bootloader": "lanzaboote/systemd-boot",
        "invariants": [
            'Clear LoaderEntryDefault (`bootctl set-default ""`)',
            "MT7922 initrd + SN6140 mic GPIO1 + zdata/nix canmount=noauto",
        ],
    },
    "pius": {
        "platform": "x86_64-linux",
        "channel": "nixos-26.11",
        "role": "Core home server (hindsight, firecrawl, open-webui, searx, homer, Docker) & builder",
        "build_host": "root@pius",
        "bootloader": "lanzaboote/systemd-boot",
        "invariants": [
            'Clear LoaderEntryDefault (`bootctl set-default ""`)',
            "open-webui loopback guard (127.0.0.1) + searx-health timer",
            "Firecrawl loopback + kernel egress isolation + epmd loopback (127.0.0.1:4369)",
        ],
    },
    "tiberius": {
        "platform": "x86_64-linux",
        "channel": "nixos-26.11",
        "role": "Local LLM host (RTX 2080 Ti 22 GiB, Xeon 6246, 156 GiB RAM, Optane FSDAX)",
        "build_host": "root@trajanus",
        "bootloader": "systemd-boot",
        "invariants": [
            'Clear LoaderEntryDefault (`bootctl set-default ""`)',
            "Symmetric GPU lane conflict clique (strata / tiberius-infer / qwen38)",
            "Cap local CUDA build jobs; verify formatOptane == false",
        ],
    },
    "hadrianus": {
        "platform": "x86_64-linux",
        "channel": "nixos-26.11",
        "role": "2 GiB Netcup VPS (mail / bastion); remote ZFS initrd unlock",
        "build_host": "root@trajanus",
        "bootloader": "systemd-boot",
        "closure_cap_mib": 2048.0,
        "invariants": [
            "Closure cap <= 2,048 MiB; OOM-protect postfix/rspamd/redis-rspamd/dovecot",
            "Verify remote ZFS initrd unlock + bastion allowlists before reboot",
        ],
    },
    "julius": {
        "platform": "x86_64-linux",
        "channel": "nixos-26.11",
        "role": "Secondary NixOS host with shutdown ZFS rollback",
        "build_host": "root@trajanus",
        "bootloader": "systemd-boot",
        "invariants": [
            'Clear LoaderEntryDefault (`bootctl set-default ""`)',
            "Shutdown ZFS rollback active; verify /persist bindings",
        ],
    },
    "pius-unlock-bridge": {
        "platform": "armv6l-linux (cross on x86_64-linux)",
        "channel": "nixos-26.11",
        "role": "Raspberry Pi 1 unlock bridge; cross-built on trajanus",
        "build_host": "root@trajanus",
        "bootloader": "raspberry-pi",
        "closure_cap_mib": 1024.0,
        "invariants": [
            "Cross-build strictly on root@trajanus (never on air)",
            "Closure cap <= 1,024 MiB",
        ],
    },
    "phoneputer": {
        "platform": "aarch64-linux (cross on x86_64-linux)",
        "channel": "nixpkgs-mobile",
        "role": "OnePlus 6 (mobile-nixos sdm845, cross-build)",
        "build_host": "root@trajanus",
        "bootloader": "mobile-nixos",
        "invariants": [
            "Pinned nixpkgs-mobile sdm845 kernel; cross-build on root@trajanus",
        ],
    },
    "phoneputer-native": {
        "platform": "aarch64-linux (native)",
        "channel": "nixpkgs-mobile",
        "role": "OnePlus 6 (mobile-nixos sdm845, native build)",
        "build_host": "root@phoneputer",
        "bootloader": "mobile-nixos",
        "invariants": [
            "Pinned nixpkgs-mobile sdm845 kernel; native aarch64 target",
        ],
    },
    "air": {
        "platform": "aarch64-darwin",
        "channel": "nixpkgs-darwin",
        "role": "Primary macOS laptop (~8 GiB free APFS). Eval & static checks only.",
        "build_host": "local (air darwin only)",
        "bootloader": "macos",
        "invariants": [
            "NEVER build Linux NixOS closures on air (APFS ENOSPC guard)",
            "Never mutate /Applications/cmux.app (macOS code-sign & TCC integrity)",
            "Keep ~/.pi/agent (except Nix ketch skill) & ~/.codex/config.toml mutable",
        ],
    },
}

KERNEL_ALARM_RE = re.compile(
    r"\b(?:linux-[0-9]|zfs-[0-9]|lanzaboote|systemd-boot|initrd|kernel|nvidia-x11)",
    re.IGNORECASE,
)
CUDA_ALARM_RE = re.compile(
    r"\b(?:cuda[a-z0-9_-]*|libcublas[a-z0-9_-]*|cublas|nvcc|turing-unlock|tiberius-infer|strata|qwen38)\b",
    re.IGNORECASE,
)
SYSTEMD_ALARM_RE = re.compile(r"\b(?:systemd-[0-9]|\.service\b|\.timer\b)", re.IGNORECASE)
SIZE_DELTA_RE = re.compile(
    r"([+-]?\d+(?:\.\d+)?)\s*(KiB|MiB|GiB)\b",
    re.IGNORECASE,
)


def _strip_nix_comments(text: str) -> str:
    out = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return re.sub(r"#[^\n]*", "", out)


def _extract_attrset_top_keys(text: str, start_brace: int) -> list[str]:
    """Extract top-level attribute names inside a `{ ... }` Nix attrset."""
    depth = 0
    i = start_brace
    n = len(text)
    in_dstr = False
    in_mstr = False
    keys: list[str] = []
    stmt_buf: list[str] = []

    while i < n:
        ch = text[i]
        if in_dstr:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_dstr = False
            i += 1
            continue
        if in_mstr:
            if ch == "'" and i + 1 < n and text[i + 1] == "'":
                if i + 2 < n and text[i + 2] in ("'", "$", "\\"):
                    i += 3
                    continue
                in_mstr = False
                i += 2
                continue
            i += 1
            continue

        if ch == '"':
            in_dstr = True
            i += 1
            continue
        if ch == "'" and i + 1 < n and text[i + 1] == "'":
            in_mstr = True
            i += 2
            continue

        if ch == "{":
            depth += 1
            if depth == 1:
                stmt_buf = []
            i += 1
            continue
        if ch == "}":
            depth -= 1
            if depth == 0:
                break
            i += 1
            continue

        if depth == 1:
            if ch == ";":
                stmt_buf = []
            elif ch == "=":
                lhs = "".join(stmt_buf).strip()
                m = re.fullmatch(r'([A-Za-z_][A-Za-z0-9_-]*|"[^"]+")', lhs)
                if m:
                    keys.append(m.group(1).strip('"'))
                stmt_buf = []
            else:
                stmt_buf.append(ch)
        i += 1
    return keys


def discover_hosts(root: Path) -> list[dict[str, str]]:
    """Discover NixOS and nix-darwin hosts by parsing flake.nix (read-only, no nix eval)."""
    flake_path = root / "flake.nix"
    if not flake_path.is_file():
        return []
    cleaned = _strip_nix_comments(flake_path.read_text(encoding="utf-8", errors="replace"))
    hosts: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for kind, attr in (("nixos", "nixosConfigurations"), ("darwin", "darwinConfigurations")):
        # Match `attr = { ... };`
        m_block = re.search(rf"\b{attr}\s*=\s*\{{", cleaned)
        if m_block:
            brace_pos = m_block.end() - 1
            for name in _extract_attrset_top_keys(cleaned, brace_pos):
                if (kind, name) not in seen:
                    seen.add((kind, name))
                    hosts.append({"name": name, "kind": kind})

        # Also match dotted `attr.<name> = ...;`
        for m_dot in re.finditer(rf"\b{attr}\.([A-Za-z_][A-Za-z0-9_-]*)\s*=", cleaned):
            name = m_dot.group(1)
            if (kind, name) not in seen:
                seen.add((kind, name))
                hosts.append({"name": name, "kind": kind})

    return hosts


def inspect_flake_lock(root: Path) -> dict[str, Any]:
    lock_path = root / "flake.lock"
    if not lock_path.is_file():
        return {"nodes": None, "nixpkgs_dups": None}
    try:
        data = json.loads(lock_path.read_text(encoding="utf-8"))
        nodes = data.get("nodes") or {}
        non_root = len(nodes) - (1 if "root" in nodes else 0)
        revs: set[str] = set()
        for node in nodes.values():
            if not isinstance(node, dict):
                continue
            orig = node.get("original") or {}
            locked = node.get("locked") or {}
            repo = str(orig.get("repo") or locked.get("repo") or "").lower()
            if repo == "nixpkgs":
                rev = str(locked.get("rev") or locked.get("narHash") or "")
                if rev:
                    revs.add(rev)
        return {"nodes": non_root, "nixpkgs_dups": len(revs)}
    except (OSError, json.JSONDecodeError):
        return {"nodes": None, "nixpkgs_dups": None}


def inspect_disk_free_gib(path: str = "/") -> dict[str, Any]:
    try:
        st = os.statvfs(path)
        free_gib = round((st.f_bavail * st.f_frsize) / (1024**3), 2)
        total_gib = round((st.f_blocks * st.f_frsize) / (1024**3), 2)
    except OSError:
        return {"free_gib": None, "total_gib": None, "level": "unknown", "platform": sys.platform}
    if free_gib < 8.0:
        level = "critical"
    elif free_gib < 14.0:
        level = "warn"
    else:
        level = "ok"
    return {
        "free_gib": free_gib,
        "total_gib": total_gib,
        "level": level,
        "platform": sys.platform,
    }


def inspect_repo_invariants(root: Path) -> dict[str, Any]:
    """Run REPO-L01..L07 static checker in-process (non-strict, read-only)."""
    rc_path = root / "scripts" / "repo_check.py"
    if not rc_path.is_file():
        rc_path = Path(__file__).resolve().parent / "repo_check.py"
    if not rc_path.is_file():
        return {"ok": None, "total_findings": 0, "by_rule": {}}

    spec = importlib.util.spec_from_file_location("_repo_check_mod", rc_path)
    if spec is None or spec.loader is None:
        return {"ok": None, "total_findings": 0, "by_rule": {}}
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    findings = mod.check_repo(root, strict=False)
    by_rule: dict[str, int] = {f"REPO-L0{i}": 0 for i in range(1, 8)}
    for f in findings:
        by_rule[f.rule] = by_rule.get(f.rule, 0) + 1
    return {
        "ok": len(findings) == 0,
        "total_findings": len(findings),
        "by_rule": by_rule,
        "sample": [f.format() for f in findings[:12]],
    }


def parse_dix_diff(text: str) -> dict[str, Any]:
    """Parse optional `dix` closure diff output for package counts, delta, and risk alarms."""
    added = 0
    removed = 0
    changed = 0
    alarms: list[str] = []
    size_delta_mib: float | None = None

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("[A"):
            added += 1
        elif line.startswith("[R"):
            removed += 1
        elif line.startswith(("[U", "[D", "[C")):
            changed += 1
        if "SIZE" in line.upper() or "CLOSURE" in line.upper():
            m = SIZE_DELTA_RE.search(line)
            if m:
                val = float(m.group(1))
                unit = m.group(2).lower()
                if unit == "kib":
                    size_delta_mib = round(val / 1024.0, 2)
                elif unit == "gib":
                    size_delta_mib = round(val * 1024.0, 1)
                else:
                    size_delta_mib = round(val, 1)

    if KERNEL_ALARM_RE.search(text):
        alarms.append("KERNEL/BOOT: kernel, ZFS, initrd, or bootloader changed — prefer [b] boot")
    if CUDA_ALARM_RE.search(text):
        alarms.append("CUDA/GPU: GPU/LLM stack changed — verify remote builder & GPU lane state")
    if SYSTEMD_ALARM_RE.search(text):
        alarms.append("SYSTEMD: systemd or unit definitions changed — review service restarts")

    recommended_action = "boot" if any(a.startswith("KERNEL/BOOT") for a in alarms) else "switch"
    return {
        "present": True,
        "added": added,
        "removed": removed,
        "changed": changed,
        "size_delta_mib": size_delta_mib,
        "alarms": alarms,
        "recommended_action": recommended_action,
        "raw": text.strip()[:12000],
    }


def _build_host_commands(name: str, kind: str, meta: dict[str, Any]) -> dict[str, str]:
    if kind == "darwin":
        return {
            "eval": f"nix eval --no-write-lock-file --raw .#darwinConfigurations.{name}.system",
            "switch": f"sudo darwin-rebuild switch --flake .#{name}",
            "boot": f"darwin-rebuild build --flake .#{name}",
            "diff": f"dix diff /run/current-system ./result  # after darwin-rebuild build --flake .#{name}",
        }
    build_host = meta.get("build_host", "root@trajanus")
    target = f"root@{name}"
    if name in ("phoneputer", "phoneputer-native"):
        return {
            "eval": f"./scripts/validate --host {name}",
            "switch": f"nixos-rebuild switch --flake .#{name} --target-host root@phoneputer --build-host {build_host}",
            "boot": f"nixos-rebuild boot --flake .#{name} --target-host root@phoneputer --build-host {build_host}",
            "diff": f"nix build --dry-run --no-link .#nixosConfigurations.{name}.config.system.build.toplevel",
        }
    return {
        "eval": f"./scripts/validate --host {name}",
        "switch": f"nixos-rebuild switch --flake .#{name} --target-host {target} --build-host {build_host}",
        "boot": f"nixos-rebuild boot --flake .#{name} --target-host {target} --build-host {build_host}",
        "diff": (
            f"ssh {build_host} 'nix build --no-link --print-out-paths "
            f".#nixosConfigurations.{name}.config.system.build.toplevel' && "
            f"ssh {target} 'dix diff /run/current-system <new-system-path>'"
        ),
    }


def build_inbox_report(
    root: Path,
    host_filter: list[str] | None = None,
    dix_dir: Path | None = None,
    skip_repo_check: bool = False,
) -> dict[str, Any]:
    root = root.resolve()
    discovered = discover_hosts(root)
    if host_filter:
        wanted = set(host_filter)
        discovered = [h for h in discovered if h["name"] in wanted]

    lock_info = inspect_flake_lock(root)
    disk_info = inspect_disk_free_gib("/")
    repo_info = (
        {"ok": None, "total_findings": 0, "by_rule": {}, "skipped": True}
        if skip_repo_check
        else inspect_repo_invariants(root)
    )

    cards: list[dict[str, Any]] = []
    for item in discovered:
        name = item["name"]
        kind = item["kind"]
        meta = HOST_METADATA.get(
            name,
            {
                "platform": "aarch64-darwin" if kind == "darwin" else "x86_64-linux",
                "channel": "nixpkgs-darwin" if kind == "darwin" else "nixpkgs",
                "role": "Configured flake host",
                "build_host": "local" if kind == "darwin" else "root@trajanus",
                "bootloader": "macos" if kind == "darwin" else "systemd-boot",
                "invariants": [],
            },
        )
        commands = _build_host_commands(name, kind, meta)
        diff_info: dict[str, Any] = {
            "present": False,
            "added": 0,
            "removed": 0,
            "changed": 0,
            "size_delta_mib": None,
            "alarms": [],
            "recommended_action": "switch",
            "raw": "",
        }
        if dix_dir is not None and dix_dir.is_dir():
            for suffix in (".txt", ".diff", ".dix"):
                cand = dix_dir / f"{name}{suffix}"
                if cand.is_file():
                    diff_info = parse_dix_diff(cand.read_text(encoding="utf-8", errors="replace"))
                    break

        badges: list[dict[str, str]] = []
        if repo_info.get("ok") is True:
            badges.append({"label": "REPO-L01..L07 PASS", "level": "ok"})
        elif repo_info.get("ok") is False:
            badges.append(
                {
                    "label": f"REPO-CHECK FAIL ({repo_info['total_findings']})",
                    "level": "crit",
                }
            )
        if name == "air" and disk_info.get("free_gib") is not None:
            badges.append(
                {
                    "label": f"APFS free {disk_info['free_gib']:.1f} GiB",
                    "level": str(disk_info["level"]),
                }
            )
        if lock_info.get("nodes") is not None:
            badges.append(
                {
                    "label": f"lock {lock_info['nodes']} nodes / {lock_info['nixpkgs_dups']} nixpkgs",
                    "level": "ok" if int(lock_info["nodes"]) <= 45 else "warn",
                }
            )
        if diff_info["present"]:
            delta_s = (
                f"{diff_info['size_delta_mib']:+.1f} MiB"
                if diff_info["size_delta_mib"] is not None
                else "diff loaded"
            )
            badges.append(
                {
                    "label": f"dix +{diff_info['added']}/-{diff_info['removed']}/~{diff_info['changed']} ({delta_s})",
                    "level": "warn" if diff_info["alarms"] else "ok",
                }
            )
        for alarm in diff_info["alarms"]:
            badges.append({"label": alarm.split(":", 1)[0], "level": "crit"})

        cards.append(
            {
                "name": name,
                "kind": kind,
                "platform": meta["platform"],
                "channel": meta["channel"],
                "role": meta["role"],
                "build_host": meta["build_host"],
                "bootloader": meta["bootloader"],
                "closure_cap_mib": meta.get("closure_cap_mib"),
                "invariants": list(meta.get("invariants", [])),
                "badges": badges,
                "commands": commands,
                "diff": diff_info,
            }
        )

    return {
        "generated_at": dt.datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "root": str(root),
        "non_mutating": True,
        "flake_lock": lock_info,
        "host_disk": disk_info,
        "repo_invariants": repo_info,
        "hosts": cards,
    }


def render_tui(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lock = report["flake_lock"]
    disk = report["host_disk"]
    repo = report["repo_invariants"]
    repo_st = (
        "SKIPPED"
        if repo.get("skipped")
        else ("PASS (0 findings)" if repo.get("ok") else f"FAIL ({repo.get('total_findings')} findings)")
    )
    lines.append("=" * 84)
    lines.append("NIXOS FLEET DECISION INBOX (Human-Gated, Strictly Non-Mutating)")
    lines.append(
        f"Generated: {report['generated_at']} | REPO-L01..L07: {repo_st} | "
        f"flake.lock: {lock.get('nodes')} nodes ({lock.get('nixpkgs_dups')} nixpkgs) | "
        f"Local disk free: {disk.get('free_gib')} GiB ({disk.get('level')})"
    )
    lines.append("=" * 84)
    if not report["hosts"]:
        lines.append("(no matching hosts discovered)")
        return "\n".join(lines) + "\n"

    lines.append(
        f"{'HOST':20s} {'KIND':7s} {'CHANNEL':17s} {'BUILD HOST':16s} {'ACTION':7s} ALARMS"
    )
    lines.append("-" * 84)
    for h in report["hosts"]:
        alarms = ", ".join(a.split(":", 1)[0] for a in h["diff"]["alarms"]) or "none"
        lines.append(
            f"{h['name']:20s} {h['kind']:7s} {h['channel']:17s} "
            f"{h['build_host']:16s} {h['diff']['recommended_action']:7s} {alarms}"
        )
    lines.append("")
    for h in report["hosts"]:
        lines.append(f"[{h['name']}] {h['role']} ({h['platform']})")
        lines.append(f"  [e] eval  : {h['commands']['eval']}")
        lines.append(f"  [s] switch: {h['commands']['switch']}")
        lines.append(f"  [b] boot  : {h['commands']['boot']}")
        lines.append(f"  [d] diff  : {h['commands']['diff']}")
        for inv in h["invariants"]:
            lines.append(f"  ! guard   : {inv}")
        for alarm in h["diff"]["alarms"]:
            lines.append(f"  * ALARM   : {alarm}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_html_inbox(report: dict[str, Any]) -> str:
    """Render standalone zero-framework keyboard-first Superhuman Decision Inbox HTML."""
    payload_json = json.dumps(report).replace("</", "<\\/")
    lock = report["flake_lock"]
    disk = report["host_disk"]
    repo = report["repo_invariants"]
    repo_badge = (
        '<span class="pill pill-muted">REPO-L01..L07 skipped</span>'
        if repo.get("skipped")
        else (
            '<span class="pill pill-ok">REPO-L01..L07 PASS</span>'
            if repo.get("ok")
            else f'<span class="pill pill-crit">REPO-L01..L07 FAIL ({repo.get("total_findings")})</span>'
        )
    )
    disk_cls = (
        "pill-crit"
        if disk.get("level") == "critical"
        else ("pill-warn" if disk.get("level") == "warn" else "pill-ok")
    )
    disk_badge = (
        f'<span class="pill {disk_cls}">Local disk free: {disk.get("free_gib")} GiB</span>'
        if disk.get("free_gib") is not None
        else ""
    )
    lock_badge = (
        f'<span class="pill pill-ok">flake.lock: {lock.get("nodes")} nodes / {lock.get("nixpkgs_dups")} nixpkgs</span>'
        if lock.get("nodes") is not None
        else ""
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>nixos Fleet Decision Inbox</title>
<style>
:root {{ --bg:#090d16; --panel:#111827; --panel2:#0f172a; --border:#1f2937; --text:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--text); font:14px/1.5 ui-sans-serif,system-ui,-apple-system,sans-serif; height:100vh; display:flex; flex-direction:column; }}
header {{ padding:14px 20px; border-bottom:1px solid var(--border); background:var(--panel); display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; }}
h1 {{ margin:0; font-size:17px; letter-spacing:-0.01em; }}
.sub {{ font-size:12px; color:var(--muted); }}
.hdr-badges {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; }}
.pill {{ font:11px ui-monospace,monospace; padding:3px 9px; border-radius:999px; border:1px solid var(--border); }}
.pill-ok {{ background:#064e3b; color:#6ee7b7; border-color:#065f46; }}
.pill-warn {{ background:#451a03; color:#fcd34d; border-color:#78350f; }}
.pill-crit {{ background:#450a0a; color:#fca5a5; border-color:#7f1d1d; }}
.pill-muted {{ background:#1e293b; color:#cbd5e1; }}
main {{ flex:1; display:grid; grid-template-columns:280px 1fr; min-height:0; }}
aside {{ border-right:1px solid var(--border); background:var(--panel2); display:flex; flex-direction:column; min-height:0; }}
.search-wrap {{ padding:10px; border-bottom:1px solid var(--border); }}
#filter {{ width:100%; background:#090d16; border:1px solid var(--border); color:var(--text); padding:7px 10px; border-radius:6px; font:12px ui-monospace,monospace; }}
#queue {{ overflow-y:auto; flex:1; padding:6px; }}
.qitem {{ padding:10px 12px; border-radius:8px; cursor:pointer; border:1px solid transparent; margin-bottom:4px; }}
.qitem:hover {{ background:#162033; }}
.qitem.active {{ background:#17253d; border-color:var(--accent); }}
.qitem.reviewed {{ opacity:0.65; }}
.qrow {{ display:flex; justify-content:space-between; align-items:center; gap:6px; }}
.qname {{ font:600 13px ui-monospace,monospace; }}
.qmeta {{ font-size:11px; color:var(--muted); margin-top:2px; }}
.detail {{ overflow-y:auto; padding:22px 26px; }}
.card-head {{ display:flex; justify-content:space-between; align-items:flex-start; gap:12px; margin-bottom:14px; }}
.card-head h2 {{ margin:0; font-size:22px; font-family:ui-monospace,monospace; }}
.role {{ color:var(--muted); margin-top:3px; }}
.badges {{ display:flex; flex-wrap:wrap; gap:6px; margin-bottom:16px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:10px; margin-bottom:18px; }}
.kv {{ background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:10px 12px; }}
.k {{ font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:0.04em; }}
.v {{ font:13px ui-monospace,monospace; margin-top:3px; }}
.actions {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:16px; }}
.abtn {{ background:var(--panel); color:var(--text); border:1px solid var(--border); border-radius:8px; padding:8px 13px; cursor:pointer; font:12px ui-monospace,monospace; }}
.abtn:hover {{ border-color:var(--accent); color:var(--accent); }}
.abtn.rec {{ border-color:#22c55e; background:#052e16; color:#86efac; }}
kbd {{ background:#1e293b; border:1px solid #334155; border-radius:4px; padding:1px 5px; font-size:11px; margin-right:5px; }}
.section {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px 16px; margin-bottom:14px; }}
.section h3 {{ margin:0 0 8px 0; font-size:13px; color:var(--muted); text-transform:uppercase; letter-spacing:0.04em; }}
pre {{ margin:0; background:#050810; border:1px solid var(--border); border-radius:6px; padding:10px 12px; overflow-x:auto; font:12px/1.45 ui-monospace,monospace; color:#cbd5e1; white-space:pre-wrap; word-break:break-all; }}
ul {{ margin:0; padding-left:18px; }}
li {{ margin:4px 0; font-size:13px; }}
.alarm {{ color:#fca5a5; font-weight:600; }}
.cmd-row {{ display:grid; grid-template-columns:72px 1fr; gap:8px; align-items:center; margin-bottom:8px; }}
.cmd-lbl {{ font:600 11px ui-monospace,monospace; color:var(--muted); text-transform:uppercase; }}
footer {{ padding:8px 20px; border-top:1px solid var(--border); background:var(--panel); font:12px ui-monospace,monospace; color:var(--muted); display:flex; flex-wrap:wrap; gap:14px; }}
#toast {{ position:fixed; bottom:48px; right:24px; background:#0ea5e9; color:#020617; font:600 12px ui-monospace,monospace; padding:9px 14px; border-radius:8px; display:none; box-shadow:0 8px 24px rgba(0,0,0,0.45); }}
</style>
</head>
<body>
<header>
  <div>
    <h1>nixos Fleet Decision Inbox</h1>
    <div class="sub">Human-gated rollout review (strictly non-mutating: copies commands only, never switches or decrypts secrets)</div>
  </div>
  <div class="hdr-badges">{repo_badge}{lock_badge}{disk_badge}</div>
</header>
<main>
  <aside>
    <div class="search-wrap"><input id="filter" type="text" placeholder="Filter hosts (press /)..." aria-label="Filter hosts"></div>
    <div id="queue"></div>
  </aside>
  <section class="detail" id="detail"></section>
</main>
<footer>
  <span><kbd>j</kbd>/<kbd>k</kbd> next/prev host</span>
  <span><kbd>s</kbd> copy switch cmd</span>
  <span><kbd>b</kbd> copy boot cmd</span>
  <span><kbd>d</kbd> toggle diff pane</span>
  <span><kbd>r</kbd> toggle reviewed</span>
  <span><kbd>/</kbd> filter</span>
</footer>
<div id="toast"></div>
<script>
const REPORT = {payload_json};
let visible = REPORT.hosts.slice();
let activeIdx = 0;
let showDiff = true;
const reviewed = new Set();

function esc(s) {{
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}}

function toast(msg) {{
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.style.display = 'block';
  clearTimeout(window._t);
  window._t = setTimeout(() => {{ el.style.display = 'none'; }}, 2200);
}}

function copyCmd(label, cmd) {{
  if (navigator.clipboard && navigator.clipboard.writeText) {{
    navigator.clipboard.writeText(cmd).then(() => toast('Copied ' + label + ': ' + cmd)).catch(() => toast(label + ': ' + cmd));
  }} else {{
    toast(label + ': ' + cmd);
  }}
}}

function renderQueue() {{
  const q = document.getElementById('queue');
  q.innerHTML = visible.map((h, i) => {{
    const cls = ['qitem', i === activeIdx ? 'active' : '', reviewed.has(h.name) ? 'reviewed' : ''].join(' ');
    const pillCls = h.diff.alarms.length ? 'pill-crit' : (reviewed.has(h.name) ? 'pill-ok' : 'pill-muted');
    const tag = h.diff.alarms.length ? 'ALARM' : (reviewed.has(h.name) ? 'DONE' : h.kind);
    return `<div class="${{cls}}" data-idx="${{i}}"><div class="qrow"><span class="qname">${{esc(h.name)}}</span><span class="pill ${{pillCls}}">${{esc(tag)}}</span></div><div class="qmeta">${{esc(h.channel)}} | ${{esc(h.platform)}}</div></div>`;
  }}).join('');
  q.querySelectorAll('.qitem').forEach(el => el.addEventListener('click', () => {{
    activeIdx = Number(el.dataset.idx);
    render();
  }}));
}}

function renderDetail() {{
  const d = document.getElementById('detail');
  if (!visible.length) {{
    d.innerHTML = '<div class="section">No matching hosts.</div>';
    return;
  }}
  const h = visible[activeIdx];
  const badges = h.badges.map(b => `<span class="pill pill-${{esc(b.level)}}">${{esc(b.label)}}</span>`).join('');
  const invs = h.invariants.map(x => `<li>${{esc(x)}}</li>`).join('') || '<li>No special host guards</li>';
  const alarms = h.diff.alarms.length
    ? `<div class="section"><h3>Closure &amp; Risk Alarms</h3><ul>${{h.diff.alarms.map(a => `<li class="alarm">${{esc(a)}}</li>`).join('')}}</ul></div>`
    : '';
  const diffBody = h.diff.present
    ? `<pre>${{esc(h.diff.raw)}}</pre>`
    : `<pre># No dix diff loaded for ${{esc(h.name)}}. Generate on Linux builder:\n${{esc(h.commands.diff)}}</pre>`;
  const diffSec = showDiff ? `<div class="section"><h3>Closure Diff Inspector (d)</h3>${{diffBody}}</div>` : '';
  const swRec = h.diff.recommended_action === 'switch' ? ' rec' : '';
  const btRec = h.diff.recommended_action === 'boot' ? ' rec' : '';

  d.innerHTML = `
    <div class="card-head">
      <div><h2>${{esc(h.name)}}</h2><div class="role">${{esc(h.role)}}</div></div>
      <span class="pill pill-muted">${{esc(h.kind)}}</span>
    </div>
    <div class="badges">${{badges}}</div>
    <div class="grid">
      <div class="kv"><div class="k">Platform</div><div class="v">${{esc(h.platform)}}</div></div>
      <div class="kv"><div class="k">Channel</div><div class="v">${{esc(h.channel)}}</div></div>
      <div class="kv"><div class="k">Build Host</div><div class="v">${{esc(h.build_host)}}</div></div>
      <div class="kv"><div class="k">Bootloader</div><div class="v">${{esc(h.bootloader)}}</div></div>
    </div>
    <div class="actions">
      <button class="abtn${{swRec}}" id="btn-s"><kbd>s</kbd>Copy switch</button>
      <button class="abtn${{btRec}}" id="btn-b"><kbd>b</kbd>Copy boot</button>
      <button class="abtn" id="btn-d"><kbd>d</kbd>${{showDiff ? 'Hide' : 'Show'}} diff</button>
      <button class="abtn" id="btn-r"><kbd>r</kbd>${{reviewed.has(h.name) ? 'Unmark' : 'Mark'}} reviewed</button>
    </div>
    ${{alarms}}
    <div class="section">
      <h3>Human-Gated Commands</h3>
      <div class="cmd-row"><span class="cmd-lbl">eval</span><pre>${{esc(h.commands.eval)}}</pre></div>
      <div class="cmd-row"><span class="cmd-lbl">switch</span><pre>${{esc(h.commands.switch)}}</pre></div>
      <div class="cmd-row"><span class="cmd-lbl">boot</span><pre>${{esc(h.commands.boot)}}</pre></div>
    </div>
    <div class="section"><h3>Host Invariants &amp; Guardrails</h3><ul>${{invs}}</ul></div>
    ${{diffSec}}
  `;
  document.getElementById('btn-s').onclick = () => copyCmd('switch', h.commands.switch);
  document.getElementById('btn-b').onclick = () => copyCmd('boot', h.commands.boot);
  document.getElementById('btn-d').onclick = () => {{ showDiff = !showDiff; renderDetail(); }};
  document.getElementById('btn-r').onclick = () => {{
    if (reviewed.has(h.name)) reviewed.delete(h.name); else reviewed.add(h.name);
    render();
  }};
}}

function render() {{
  if (activeIdx >= visible.length) activeIdx = Math.max(0, visible.length - 1);
  renderQueue();
  renderDetail();
}}

document.getElementById('filter').addEventListener('input', e => {{
  const q = e.target.value.trim().toLowerCase();
  visible = REPORT.hosts.filter(h => !q || h.name.toLowerCase().includes(q) || h.role.toLowerCase().includes(q));
  activeIdx = 0;
  render();
}});

window.addEventListener('keydown', e => {{
  const f = document.getElementById('filter');
  if (document.activeElement === f) {{
    if (e.key === 'Escape') f.blur();
    return;
  }}
  if (e.key === '/') {{ e.preventDefault(); f.focus(); return; }}
  if (!visible.length) return;
  const h = visible[activeIdx];
  if (e.key === 'j' || e.key === 'ArrowDown') {{ activeIdx = (activeIdx + 1) % visible.length; render(); }}
  else if (e.key === 'k' || e.key === 'ArrowUp') {{ activeIdx = (activeIdx - 1 + visible.length) % visible.length; render(); }}
  else if (e.key === 's') copyCmd('switch', h.commands.switch);
  else if (e.key === 'b') copyCmd('boot', h.commands.boot);
  else if (e.key === 'd') {{ showDiff = !showDiff; renderDetail(); }}
  else if (e.key === 'r') {{
    if (reviewed.has(h.name)) reviewed.delete(h.name); else reviewed.add(h.name);
    render();
  }}
}});

render();
</script>
</body>
</html>
"""


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="fleet_inbox_test_") as td:
        tmp = Path(td)
        (tmp / "flake.nix").write_text(
            "{\n"
            "  outputs = { ... }: {\n"
            "    nixosConfigurations = {\n"
            "      hadrianus = { modules = [ ./hosts/hadrianus.nix ]; };\n"
            "      tiberius = { modules = [ ./hosts/tiberius.nix ]; };\n"
            "      pius-unlock-bridge = { modules = [ ./hosts/pius-unlock-bridge.nix ]; };\n"
            "    };\n"
            "    darwinConfigurations.air = { modules = [ ./hosts/air.nix ]; };\n"
            "  };\n"
            "}\n",
            encoding="utf-8",
        )
        (tmp / "flake.lock").write_text(
            json.dumps(
                {
                    "nodes": {
                        "root": {},
                        "nixpkgs": {"locked": {"repo": "nixpkgs", "rev": "rev1"}},
                        "nixpkgs-unstable": {"locked": {"repo": "nixpkgs", "rev": "rev2"}},
                        "just": {"locked": {"repo": "just", "rev": "rev3"}},
                    }
                }
            ),
            encoding="utf-8",
        )
        dix_dir = tmp / "dix"
        dix_dir.mkdir()
        (dix_dir / "tiberius.txt").write_text(
            "[U.] linux-6.12.1 -> 6.12.2\n"
            "[A.] cuda_nvcc 12.9\n"
            "[R.] old-pkg 1.0\n"
            "SIZE: +42.5 MiB\n",
            encoding="utf-8",
        )

        hosts = discover_hosts(tmp)
        names = [h["name"] for h in hosts]
        assert names == ["hadrianus", "tiberius", "pius-unlock-bridge", "air"], names

        report = build_inbox_report(tmp, dix_dir=dix_dir, skip_repo_check=True)
        assert report["non_mutating"] is True
        assert report["flake_lock"] == {"nodes": 3, "nixpkgs_dups": 2}
        assert len(report["hosts"]) == 4

        tib = next(h for h in report["hosts"] if h["name"] == "tiberius")
        assert tib["diff"]["present"] is True
        assert tib["diff"]["added"] == 1 and tib["diff"]["removed"] == 1 and tib["diff"]["changed"] == 1
        assert tib["diff"]["size_delta_mib"] == 42.5
        assert tib["diff"]["recommended_action"] == "boot"
        assert any("KERNEL/BOOT" in a for a in tib["diff"]["alarms"])
        assert any("CUDA/GPU" in a for a in tib["diff"]["alarms"])

        filtered = build_inbox_report(tmp, host_filter=["air"], skip_repo_check=True)
        assert [h["name"] for h in filtered["hosts"]] == ["air"]
        assert "darwin-rebuild switch" in filtered["hosts"][0]["commands"]["switch"]

        tui = render_tui(report)
        assert "tiberius" in tui and "hadrianus" in tui and "air" in tui

        html_doc = render_html_inbox(report)
        html_out = tmp / "inbox.html"
        html_out.write_text(html_doc, encoding="utf-8")
        assert "nixos Fleet Decision Inbox" in html_doc
        assert "copyCmd('switch'" in html_doc and "copyCmd('boot'" in html_doc
        assert "<script src=" not in html_doc and "<link href=" not in html_doc

    print(
        "fleet_inbox self-test PASSED (host discovery, flake.lock/disk badges, dix alarm parser, TUI+HTML inbox)"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Human-gated Fleet Diff & Activation Decision Inbox (non-mutating)"
    )
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="Repository root")
    ap.add_argument(
        "--host",
        action="append",
        dest="hosts",
        default=[],
        help="Filter inbox to specific host(s); repeatable",
    )
    ap.add_argument(
        "--dix-dir",
        default=None,
        help="Optional directory of read-only `<host>.txt`/`.diff` outputs from `dix`",
    )
    ap.add_argument(
        "--skip-repo-check",
        action="store_true",
        help="Skip in-process REPO-L01..L07 scan",
    )
    ap.add_argument("--json", action="store_true", help="Emit structured JSON report")
    ap.add_argument("--html", default=None, help="Write standalone keyboard-first HTML Decision Inbox")
    ap.add_argument("--self-test", action="store_true", help="Run isolated self-tests")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    report = build_inbox_report(
        root=Path(args.root),
        host_filter=args.hosts or None,
        dix_dir=Path(args.dix_dir) if args.dix_dir else None,
        skip_repo_check=args.skip_repo_check,
    )
    if args.html:
        out = Path(args.html)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_html_inbox(report), encoding="utf-8")
        if not args.json:
            print(f"Wrote Fleet Decision Inbox HTML to {out} ({len(report['hosts'])} host(s))")
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(render_tui(report), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
