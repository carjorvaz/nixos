#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

STALE_DOCS = (
    "ARCHITECTURE.md",
    "THEORY.md",
    "PLAN.md",
    "DSV41_THEORY.md",
    "DSV41_PLAN.md",
)

STALE_DIRS = (
    "docs",
    ".skills",
)

REQUIRED_SWARM_FILES = (
    "AGENTS.md",
    "GOAL.md",
    "LOOP.md",
    "FRONTIER.jsonl",
    "FRONTIER.md",
    "tiger.layers.yaml",
    "scripts/verify.sh",
)

FORBIDDEN_PTX_RE = re.compile(r"(?:\bm16n8k16\b|cp\.async|\.bf16\b)")
SAFETY_COMMENT_RE = re.compile(r"^SAFETY:\s+\S")
FORBID_UNSAFE_RE = re.compile(r"#!\s*\[\s*forbid\s*\(\s*unsafe_code\s*\)\s*\]")
ATTR_TEST_RE = re.compile(
    r"#\s*\[\s*(?:cfg\s*\(\s*test\s*\)|(?:(?:core|std)\s*::\s*prelude\s*::\s*v\d+\s*::\s*)?test)\s*\]"
)


@dataclass
class Finding:
    rule: str
    path: str
    line: int
    message: str

    def format(self) -> str:
        loc = f"{self.path}:{self.line}" if self.line > 0 else self.path
        return f"[{self.rule}] {loc}: {self.message}"


@dataclass
class CommentToken:
    kind: str  # "line" or "block"
    line: int
    body: str  # comment text without // or /* */


@dataclass
class LexResult:
    comments: list[CommentToken]
    code_only: str  # strings and comments replaced with spaces/newlines (line numbers preserved)
    code_and_strings: str  # comments replaced with spaces/newlines, strings preserved


def _is_ident_start(ch: str) -> bool:
    return ch == "_" or ch.isalpha()


def _is_ident_cont(ch: str) -> bool:
    return ch == "_" or ch.isalnum()


def _preserve_newlines(segment: str) -> str:
    return "".join("\n" if ch == "\n" else " " for ch in segment)


def lex_source(text: str, is_rust: bool) -> LexResult:
    """Proper lexer for Rust and CUDA-C++ that respects strings, raw strings,
    char literals, lifetimes, escapes, and (nested in Rust) block comments."""
    n = len(text)
    i = 0
    line = 1
    comments: list[CommentToken] = []
    code_only_out: list[str] = []
    code_str_out: list[str] = []

    while i < n:
        ch = text[i]

        # 1. Line comment: // ...
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            start_line = line
            j = i + 2
            while j < n and text[j] != "\n":
                j += 1
            body = text[i + 2 : j]
            comments.append(CommentToken("line", start_line, body))
            spaces = " " * (j - i)
            code_only_out.append(spaces)
            code_str_out.append(spaces)
            i = j
            continue

        # 2. Block comment: /* ... */ (nested in Rust, non-nested in C++/CUDA)
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            start_line = line
            start = i
            i += 2
            depth = 1
            while i < n and depth > 0:
                if text[i] == "\n":
                    line += 1
                    i += 1
                elif is_rust and text[i] == "/" and i + 1 < n and text[i + 1] == "*":
                    depth += 1
                    i += 2
                elif text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            raw_seg = text[start:i]
            body = raw_seg[2:-2] if raw_seg.endswith("*/") else raw_seg[2:]
            comments.append(CommentToken("block", start_line, body))
            blanked = _preserve_newlines(raw_seg)
            code_only_out.append(blanked)
            code_str_out.append(blanked)
            continue

        # 3. Rust raw strings: r"...", r#"..."#, br#"..."#, cr#"..."#
        if is_rust and ch in ("r", "b", "c"):
            prev_is_ident = i > 0 and _is_ident_cont(text[i - 1])
            if not prev_is_ident:
                p = i
                if ch in ("b", "c") and p + 1 < n and text[p + 1] == "r":
                    p += 2
                elif ch == "r":
                    p += 1
                else:
                    p = -1
                if p != -1:
                    hashes = 0
                    while p < n and text[p] == "#":
                        hashes += 1
                        p += 1
                    if p < n and text[p] == '"':
                        start = i
                        p += 1
                        closing = '"' + ("#" * hashes)
                        while p < n:
                            if text.startswith(closing, p):
                                p += len(closing)
                                break
                            if text[p] == "\n":
                                line += 1
                            p += 1
                        seg = text[start:p]
                        code_only_out.append(_preserve_newlines(seg))
                        code_str_out.append(seg)
                        i = p
                        continue

        # 4. C++ raw strings in CUDA: R"delim(...)delim"
        if not is_rust and ch == "R" and i + 1 < n and text[i + 1] == '"':
            prev_is_ident = i > 0 and _is_ident_cont(text[i - 1])
            if not prev_is_ident:
                paren = text.find("(", i + 2)
                if paren != -1 and "\n" not in text[i + 2 : paren] and (paren - (i + 2)) <= 16:
                    delim = text[i + 2 : paren]
                    end_marker = ")" + delim + '"'
                    end_pos = text.find(end_marker, paren + 1)
                    if end_pos != -1:
                        end_idx = end_pos + len(end_marker)
                    else:
                        end_idx = n
                    seg = text[i:end_idx]
                    line += seg.count("\n")
                    code_only_out.append(_preserve_newlines(seg))
                    code_str_out.append(seg)
                    i = end_idx
                    continue

        # 5. Byte/C string prefixes in Rust: b"...", c"..."
        if is_rust and ch in ("b", "c") and i + 1 < n and text[i + 1] == '"':
            prev_is_ident = i > 0 and _is_ident_cont(text[i - 1])
            if not prev_is_ident:
                start = i
                i += 2
                while i < n:
                    c = text[i]
                    if c == "\\":
                        if i + 1 < n:
                            if text[i + 1] == "\n":
                                line += 1
                            i += 2
                            continue
                    if c == "\n":
                        line += 1
                    if c == '"':
                        i += 1
                        break
                    i += 1
                seg = text[start:i]
                code_only_out.append(_preserve_newlines(seg))
                code_str_out.append(seg)
                continue

        # 6. Normal double-quoted string literal: "..."
        if ch == '"':
            start = i
            i += 1
            while i < n:
                c = text[i]
                if c == "\\":
                    if i + 1 < n:
                        if text[i + 1] == "\n":
                            line += 1
                        i += 2
                        continue
                if c == "\n":
                    line += 1
                if c == '"':
                    i += 1
                    break
                i += 1
            seg = text[start:i]
            code_only_out.append(_preserve_newlines(seg))
            code_str_out.append(seg)
            continue

        # 7. Rust byte char literal: b'...'
        if is_rust and ch == "b" and i + 1 < n and text[i + 1] == "'":
            prev_is_ident = i > 0 and _is_ident_cont(text[i - 1])
            if not prev_is_ident:
                end_idx = _scan_char_literal(text, i + 1)
                if end_idx is not None:
                    seg = text[i:end_idx]
                    code_only_out.append(_preserve_newlines(seg))
                    code_str_out.append(seg)
                    i = end_idx
                    continue

        # 8. Char literal vs Rust lifetime
        if ch == "'":
            if is_rust:
                end_idx = _scan_char_literal(text, i)
                if end_idx is not None:
                    seg = text[i:end_idx]
                    code_only_out.append(_preserve_newlines(seg))
                    code_str_out.append(seg)
                    i = end_idx
                    continue
                # Otherwise it's a Rust lifetime ('a, 'static, '_)
                code_only_out.append(ch)
                code_str_out.append(ch)
                i += 1
                continue
            else:
                # C++ char literal (or digit separator 1'000)
                if i > 0 and text[i - 1].isalnum() and i + 1 < n and text[i + 1].isalnum():
                    code_only_out.append(ch)
                    code_str_out.append(ch)
                    i += 1
                    continue
                end_idx = _scan_char_literal(text, i)
                if end_idx is not None:
                    seg = text[i:end_idx]
                    code_only_out.append(_preserve_newlines(seg))
                    code_str_out.append(seg)
                    i = end_idx
                    continue

        if ch == "\n":
            line += 1
        code_only_out.append(ch)
        code_str_out.append(ch)
        i += 1

    return LexResult(
        comments=comments,
        code_only="".join(code_only_out),
        code_and_strings="".join(code_str_out),
    )


def _scan_char_literal(text: str, quote_idx: int) -> int | None:
    """Return index right after closing quote if text[quote_idx:] is a char literal, else None."""
    n = len(text)
    if quote_idx >= n or text[quote_idx] != "'":
        return None
    j = quote_idx + 1
    if j >= n or text[j] == "\n":
        return None
    if text[j] == "\\":
        j += 1
        if j >= n or text[j] == "\n":
            return None
        if text[j] == "u" and j + 1 < n and text[j + 1] == "{":
            close_brace = text.find("}", j + 2)
            if close_brace == -1 or "\n" in text[j:close_brace]:
                return None
            j = close_brace + 1
        elif text[j] == "x":
            j += 3
        else:
            j += 1
        if j < n and text[j] == "'":
            return j + 1
        return None
    if text[j] != "'" and j + 1 < n and text[j + 1] == "'":
        return j + 2
    return None


def parse_layers_yaml(path: Path) -> dict[str, dict[str, Any]]:
    """Parse tiger.layers.yaml using pure stdlib (no PyYAML dependency)."""
    layers: dict[str, dict[str, Any]] = {}
    in_layers = False
    cur_layer: str | None = None
    cur_list_key: str | None = None

    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        stripped = raw.strip()

        if indent == 0:
            in_layers = stripped == "layers:"
            cur_layer = None
            cur_list_key = None
            continue

        if not in_layers:
            continue

        if indent == 2 and stripped.endswith(":"):
            cur_layer = stripped[:-1].strip()
            layers[cur_layer] = {
                "crates": [],
                "planned_crates": [],
                "allowed_deps": [],
                "banned_tokens_lib": [],
                "banned_tokens_src": [],
                "allow_unit_tests": False,
                "require_sim_dep": False,
                "forbid_unsafe": False,
            }
            cur_list_key = None
        elif indent == 4 and cur_layer is not None:
            if ":" in stripped:
                k, v = stripped.split(":", 1)
                k = k.strip()
                v = v.strip()
                if not v:
                    cur_list_key = k
                    layers[cur_layer].setdefault(k, [])
                elif v == "[]":
                    cur_list_key = None
                    layers[cur_layer][k] = []
                else:
                    cur_list_key = None
                    if v.lower() in ("true", "false"):
                        layers[cur_layer][k] = v.lower() == "true"
                    else:
                        layers[cur_layer][k] = v.strip("'\"")
        elif indent >= 6 and cur_layer is not None and cur_list_key is not None:
            if stripped.startswith("- "):
                val = stripped[2:].strip().strip("'\"")
                layers[cur_layer][cur_list_key].append(val)

    return layers


def parse_workspace_members(cargo_toml: Path) -> list[str]:
    text = cargo_toml.read_text(encoding="utf-8")
    m = re.search(r"members\s*=\s*\[(.*?)\]", text, re.DOTALL)
    if not m:
        return []
    return re.findall(r'"([^"]+)"', m.group(1))


def parse_crate_manifest(cargo_toml: Path) -> tuple[str, list[str]]:
    text = cargo_toml.read_text(encoding="utf-8")
    name = cargo_toml.parent.name
    deps: list[str] = []
    section = ""
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("[") and s.endswith("]"):
            section = s[1:-1].strip()
            continue
        if section == "package" and s.startswith("name"):
            m = re.match(r'name\s*=\s*"([^"]+)"', s)
            if m:
                name = m.group(1)
        elif section in ("dependencies", "dev-dependencies", "build-dependencies"):
            m = re.match(r"^([A-Za-z0-9_-]+)\s*=", s)
            if m:
                deps.append(m.group(1))
    return name, deps


def check_ts_l01(root: Path) -> list[Finding]:
    findings: list[Finding] = []
    ws_toml = root / "Cargo.toml"
    lock_path = root / "Cargo.lock"
    if not ws_toml.exists():
        return [Finding("TS-L01", "Cargo.toml", 0, "missing workspace Cargo.toml")]
    if not lock_path.exists():
        return [Finding("TS-L01", "Cargo.lock", 0, "missing Cargo.lock")]

    members = parse_workspace_members(ws_toml)
    workspace_names: set[str] = set()
    for rel in members:
        mpath = root / rel / "Cargo.toml"
        if mpath.exists():
            cname, _ = parse_crate_manifest(mpath)
            workspace_names.add(cname)
        else:
            workspace_names.add(Path(rel).name)

    cur_name: str | None = None
    cur_line = 0
    for idx, line in enumerate(lock_path.read_text(encoding="utf-8").splitlines(), 1):
        s = line.strip()
        if s == "[[package]]":
            cur_name = None
            cur_line = idx
        elif s.startswith("name = "):
            m = re.match(r'name\s*=\s*"([^"]+)"', s)
            if m:
                cur_name = m.group(1)
                if workspace_names and cur_name not in workspace_names:
                    findings.append(
                        Finding(
                            "TS-L01",
                            "Cargo.lock",
                            idx,
                            f"external crate '{cur_name}' forbidden (workspace-only Cargo.lock required)",
                        )
                    )
        elif s.startswith("source = "):
            findings.append(
                Finding(
                    "TS-L01",
                    "Cargo.lock",
                    idx,
                    f"external dependency source on package '{cur_name or '?'}' (zero external crates allowed)",
                )
            )
    return findings


def _find_token_occurrences(code_only: str, token: str) -> list[int]:
    if "::" in token:
        parts = [re.escape(p) for p in token.split("::")]
        pat = re.compile(r"\b" + r"\s*::\s*".join(parts) + r"\b")
    else:
        pat = re.compile(r"\b" + re.escape(token) + r"\b")
    lines: list[int] = []
    for m in pat.finditer(code_only):
        line_no = code_only.count("\n", 0, m.start()) + 1
        lines.append(line_no)
    return lines


def check_workspace(
    root: Path,
    allow_legacy_unit_tests: bool = False,
    exclude_crates: set[str] | None = None,
) -> list[Finding]:
    findings: list[Finding] = []
    excluded: set[str] = set(exclude_crates or ())
    root = root.resolve()

    # TS-L07: Required swarm operational files & zero stale narrative docs
    for rel in REQUIRED_SWARM_FILES:
        if not (root / rel).is_file():
            findings.append(Finding("TS-L07", rel, 0, "required swarm operational file missing"))
    for stale in STALE_DOCS:
        if (root / stale).exists():
            findings.append(Finding("TS-L07", stale, 0, "stale narrative doc must be removed"))
    for stale_dir in STALE_DIRS:
        if (root / stale_dir).exists():
            findings.append(Finding("TS-L07", stale_dir, 0, "stale directory must be removed"))

    # TS-L01: Zero external crates in Cargo.lock
    findings.extend(check_ts_l01(root))

    # Load tiger.layers.yaml
    layers_path = root / "tiger.layers.yaml"
    layers: dict[str, dict[str, Any]] = {}
    crate_to_layer: dict[str, str] = {}
    active_declared: dict[str, str] = {}
    if layers_path.is_file():
        layers = parse_layers_yaml(layers_path)
        for lname, lcfg in layers.items():
            for cname in lcfg.get("crates", []):
                crate_to_layer[cname] = lname
                active_declared[cname] = lname
            for cname in lcfg.get("planned_crates", []):
                crate_to_layer.setdefault(cname, lname)

    # Layer dependency direction check (part of TS-L04)
    crates_dir = root / "crates"
    present_crates: dict[str, list[str]] = {}
    if crates_dir.is_dir() and layers:
        for manifest in sorted(crates_dir.glob("*/Cargo.toml")):
            cname, deps = parse_crate_manifest(manifest)
            present_crates[cname] = deps
            rel_m = manifest.relative_to(root).as_posix()
            if cname not in crate_to_layer:
                findings.append(
                    Finding("TS-L04", rel_m, 0, f"crate '{cname}' missing from tiger.layers.yaml")
                )
                continue
            src_layer = crate_to_layer[cname]
            allowed = set(layers[src_layer].get("allowed_deps", []))
            for dep in deps:
                if dep in crate_to_layer:
                    dep_layer = crate_to_layer[dep]
                    if dep_layer not in allowed:
                        findings.append(
                            Finding(
                                "TS-L04",
                                rel_m,
                                0,
                                f"layer violation: '{cname}' ({src_layer}) cannot depend on '{dep}' ({dep_layer})",
                            )
                        )

        for declared_crate, lname in sorted(active_declared.items()):
            if declared_crate not in present_crates:
                findings.append(
                    Finding(
                        "TS-L04",
                        "tiger.layers.yaml",
                        0,
                        f"active crate '{declared_crate}' in layer '{lname}' does not exist under crates/ (move to planned_crates if not yet created)",
                    )
                )

        # Automated offline DST/differential onboarding gate (part of TS-L03):
        # Every present crate in a layer with require_sim_dep: true must be wired into crates/ti-sim.
        sim_crates = [
            cname
            for cname in sorted(present_crates)
            if cname not in excluded
            and cname in crate_to_layer
            and bool(layers[crate_to_layer[cname]].get("require_sim_dep", False))
        ]
        if sim_crates:
            sim_manifest = crates_dir / "ti-sim" / "Cargo.toml"
            sim_deps = set(present_crates.get("ti-sim", []))
            sim_code_chunks: list[str] = []
            sim_dir = crates_dir / "ti-sim"
            if sim_dir.is_dir():
                for sim_rs in sorted(sim_dir.rglob("*.rs")):
                    sim_text = sim_rs.read_text(encoding="utf-8", errors="replace")
                    sim_code_chunks.append(lex_source(sim_text, is_rust=True).code_only)
            sim_code = "\n".join(sim_code_chunks)
            for mc in sim_crates:
                if not sim_manifest.is_file() or mc not in sim_deps:
                    findings.append(
                        Finding(
                            "TS-L03",
                            "crates/ti-sim/Cargo.toml",
                            0,
                            f"model crate '{mc}' must be a dependency of ti-sim for offline DST/differential verification",
                        )
                    )
                rust_ident = mc.replace("-", "_")
                if not re.search(r"\b" + re.escape(rust_ident) + r"\b", sim_code):
                    findings.append(
                        Finding(
                            "TS-L03",
                            "crates/ti-sim/src/lib.rs",
                            0,
                            f"model crate '{mc}' (`{rust_ident}`) has no offline DST/differential coverage in crates/ti-sim",
                        )
                    )

        # Verification crates with forbid_unsafe: true must declare #![forbid(unsafe_code)] on entrypoints.
        for cname in sorted(present_crates):
            if cname in excluded or cname not in crate_to_layer:
                continue
            if not bool(layers[crate_to_layer[cname]].get("forbid_unsafe", False)):
                continue
            cdir = crates_dir / cname
            entrypoints: list[Path] = []
            if (cdir / "src" / "lib.rs").is_file():
                entrypoints.append(cdir / "src" / "lib.rs")
            if (cdir / "src" / "main.rs").is_file():
                entrypoints.append(cdir / "src" / "main.rs")
            bin_dir = cdir / "src" / "bin"
            if bin_dir.is_dir():
                entrypoints.extend(sorted(bin_dir.glob("*.rs")))
            tests_dir = cdir / "tests"
            if tests_dir.is_dir():
                entrypoints.extend(sorted(tests_dir.glob("*.rs")))
            for ep in entrypoints:
                ep_text = ep.read_text(encoding="utf-8", errors="replace")
                ep_code = lex_source(ep_text, is_rust=True).code_only
                if not FORBID_UNSAFE_RE.search(ep_code):
                    findings.append(
                        Finding(
                            "TS-L03",
                            ep.relative_to(root).as_posix(),
                            1,
                            f"verification crate '{cname}' entrypoint must declare #![forbid(unsafe_code)]",
                        )
                    )

    # Scan crates/**/*.{rs,cu}
    if crates_dir.is_dir():
        source_files = sorted(
            p for p in crates_dir.rglob("*") if p.is_file() and p.suffix in (".rs", ".cu")
        )
        for path in source_files:
            rel = path.relative_to(root).as_posix()
            parts = path.relative_to(crates_dir).parts
            crate_name = parts[0] if parts else ""
            if crate_name in excluded:
                continue
            layer_name = crate_to_layer.get(crate_name, "")
            layer_cfg = layers.get(layer_name, {})
            is_rust = path.suffix == ".rs"
            text = path.read_text(encoding="utf-8", errors="replace")

            # TS-L05: Zero hardcoded /nix/store/ paths
            if "/nix/store/" in text:
                for lno, ln in enumerate(text.splitlines(), 1):
                    if "/nix/store/" in ln:
                        findings.append(
                            Finding("TS-L05", rel, lno, "hardcoded /nix/store/ path forbidden")
                        )

            lexed = lex_source(text, is_rust=is_rust)

            # TS-L02: Zero prose comments outside single-line // SAFETY: <reason>
            for tok in lexed.comments:
                if tok.kind == "block":
                    findings.append(
                        Finding(
                            "TS-L02",
                            rel,
                            tok.line,
                            "block comment forbidden (only concise single-line `// SAFETY: ...` allowed)",
                        )
                    )
                else:
                    body = tok.body.strip()
                    if not SAFETY_COMMENT_RE.match(body):
                        findings.append(
                            Finding(
                                "TS-L02",
                                rel,
                                tok.line,
                                "prose comment forbidden (only concise single-line `// SAFETY: ...` allowed)",
                            )
                        )

            if is_rust:
                is_verification = bool(layer_cfg.get("allow_unit_tests", False))
                # TS-L03: Zero #[cfg(test)] or #[test] in production crates
                if not is_verification and not allow_legacy_unit_tests:
                    for m in ATTR_TEST_RE.finditer(lexed.code_only):
                        lno = lexed.code_only.count("\n", 0, m.start()) + 1
                        findings.append(
                            Finding(
                                "TS-L03",
                                rel,
                                lno,
                                f"inline unit test attribute `{m.group(0).strip()}` forbidden in production crate (use crates/ti-sim)",
                            )
                        )

                # TS-L04: Determinism & banned tokens per tiger.layers.yaml
                is_src = len(parts) >= 2 and parts[1] == "src"
                is_bin = len(parts) >= 3 and parts[1] == "src" and parts[2] == "bin"
                if is_src and not is_verification:
                    banned: list[str] = []
                    if not is_bin:
                        banned.extend(layer_cfg.get("banned_tokens_lib", []))
                    banned.extend(layer_cfg.get("banned_tokens_src", []))
                    # Deduplicate preserving order
                    seen_tok: set[str] = set()
                    for tok_name in banned:
                        if tok_name in seen_tok:
                            continue
                        seen_tok.add(tok_name)
                        for lno in _find_token_occurrences(lexed.code_only, tok_name):
                            findings.append(
                                Finding(
                                    "TS-L04",
                                    rel,
                                    lno,
                                    f"forbidden non-deterministic primitive `{tok_name}` in layer `{layer_name}`",
                                )
                            )
            else:
                # TS-L06: Zero forbidden sm_80+ PTX opcodes in .cu (including inline asm strings)
                for lno, ln in enumerate(lexed.code_and_strings.splitlines(), 1):
                    m = FORBIDDEN_PTX_RE.search(ln)
                    if m:
                        findings.append(
                            Finding(
                                "TS-L06",
                                rel,
                                lno,
                                f"forbidden sm_80+ PTX opcode `{m.group(0)}` in Turing sm_75 CUDA kernel",
                            )
                        )

    # TS-L05 & TS-L07 in configs/
    configs_dir = root / "configs"
    if configs_dir.is_dir():
        for cfg_file in sorted(configs_dir.rglob("*.json")):
            rel = cfg_file.relative_to(root).as_posix()
            raw_cfg = cfg_file.read_text(encoding="utf-8")
            try:
                json.loads(raw_cfg)
            except json.JSONDecodeError as exc:
                findings.append(
                    Finding("TS-L07", rel, exc.lineno, f"invalid JSON in config: {exc.msg}")
                )
            for lno, ln in enumerate(raw_cfg.splitlines(), 1):
                if "/nix/store/" in ln:
                    findings.append(
                        Finding("TS-L05", rel, lno, "hardcoded /nix/store/ path forbidden in config")
                    )

    return findings


def _write_clean_fixture(base: Path) -> None:
    (base / "scripts").mkdir(parents=True, exist_ok=True)
    (base / "configs").mkdir(parents=True, exist_ok=True)
    (base / "crates" / "ti-kv" / "src").mkdir(parents=True, exist_ok=True)
    (base / "crates" / "ti-cuda" / "kernels").mkdir(parents=True, exist_ok=True)
    (base / "crates" / "ti-sim" / "tests").mkdir(parents=True, exist_ok=True)

    for rel in REQUIRED_SWARM_FILES:
        p = base / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if rel == "tiger.layers.yaml":
            p.write_text(
                """schema_version: 1
layers:
  deterministic_core:
    crates:
      - ti-kv
    allowed_deps:
      - deterministic_core
    banned_tokens_lib:
      - HashMap
      - HashSet
      - SystemTime
      - Instant::now
      - thread::spawn
  engine_runtime:
    crates:
      - ti-cuda
    planned_crates:
      - ti-moe
    allowed_deps:
      - deterministic_core
      - engine_runtime
    banned_tokens_src:
      - HashMap
      - HashSet
  model_engines:
    crates: []
    planned_crates:
      - ti-qwen4
      - ti-ergo
    allowed_deps:
      - deterministic_core
      - engine_runtime
    banned_tokens_src:
      - HashMap
      - HashSet
    require_sim_dep: true
  verification:
    crates:
      - ti-sim
    allowed_deps:
      - deterministic_core
      - engine_runtime
      - model_engines
      - verification
    allow_unit_tests: true
    forbid_unsafe: true
""",
                encoding="utf-8",
            )
        else:
            p.write_text("ok\n", encoding="utf-8")

    (base / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["crates/ti-kv", "crates/ti-cuda", "crates/ti-sim"]\n',
        encoding="utf-8",
    )
    (base / "Cargo.lock").write_text(
        'version = 4\n\n[[package]]\nname = "ti-kv"\nversion = "0.1.0"\n\n'
        '[[package]]\nname = "ti-cuda"\nversion = "0.1.0"\n\n'
        '[[package]]\nname = "ti-sim"\nversion = "0.1.0"\n',
        encoding="utf-8",
    )
    (base / "crates" / "ti-kv" / "Cargo.toml").write_text(
        '[package]\nname = "ti-kv"\nversion = "0.1.0"\n', encoding="utf-8"
    )
    (base / "crates" / "ti-cuda" / "Cargo.toml").write_text(
        '[package]\nname = "ti-cuda"\nversion = "0.1.0"\n[dependencies]\nti-kv = { path = "../ti-kv" }\n',
        encoding="utf-8",
    )
    (base / "crates" / "ti-sim" / "Cargo.toml").write_text(
        '[package]\nname = "ti-sim"\nversion = "0.1.0"\n[dependencies]\nti-kv = { path = "../ti-kv" }\n',
        encoding="utf-8",
    )
    # Exercise tricky Rust lexer constructs: URLs, raw strings, char '/', lifetimes, SAFETY comment
    (base / "crates" / "ti-kv" / "src" / "lib.rs").write_text(
        '#![allow(dead_code)]\n'
        'pub const URL: &str = "http://127.0.0.1:8080/v1/models";\n'
        'pub const RAW: &str = r#"// not a comment /* nope */ #[test] HashMap"#;\n'
        'pub const RAW2: &str = r##"has "# // still string"##;\n'
        'pub const ESC: &str = "quote \\" // still string";\n'
        "pub fn slash<'a>(s: &'a str) -> bool {\n"
        "    let c = '/';\n"
        "    let b = b'/';\n"
        "    // SAFETY: pointer is aligned and non-null\n"
        "    let _ = (c, b);\n"
        "    s.contains(\"//\")\n"
        "}\n",
        encoding="utf-8",
    )
    (base / "crates" / "ti-cuda" / "kernels" / "ok.cu").write_text(
        '#include <cuda_fp16.h>\n'
        'extern "C" __global__ void k(float* out) {\n'
        '    // SAFETY: caller ensures grid covers N\n'
        '    out[0] = 1.0f;\n'
        '}\n',
        encoding="utf-8",
    )
    (base / "crates" / "ti-sim" / "tests" / "dst.rs").write_text(
        "#![forbid(unsafe_code)]\n#[test]\nfn sim_ok() { assert_eq!(1, 1); }\n",
        encoding="utf-8",
    )
    (base / "configs" / "ok.json").write_text(
        '{"name": "ok", "launch_cmd": ["ti-server", "--mock"]}\n',
        encoding="utf-8",
    )


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="tiger_check_test_") as td:
        root = Path(td)
        _write_clean_fixture(root)

        # 1. Clean workspace must produce zero findings
        clean = check_workspace(root)
        assert clean == [], f"expected 0 findings on clean fixture, got: {[f.format() for f in clean]}"

        # 2. TS-L01: external crate in Cargo.lock
        lock_p = root / "Cargo.lock"
        orig_lock = lock_p.read_text(encoding="utf-8")
        lock_p.write_text(
            orig_lock + '\n[[package]]\nname = "serde"\nversion = "1.0.0"\nsource = "registry+https://github.com/rust-lang/crates.io-index"\n',
            encoding="utf-8",
        )
        rules = {f.rule for f in check_workspace(root)}
        assert "TS-L01" in rules, f"TS-L01 missed external crate: {rules}"
        lock_p.write_text(orig_lock, encoding="utf-8")

        # 3. TS-L02: prose line comment, doc comment, block comment, empty SAFETY
        kv_lib = root / "crates" / "ti-kv" / "src" / "lib.rs"
        orig_kv = kv_lib.read_text(encoding="utf-8")
        for bad in ("// hello world\n", "/// doc comment\n", "/* block */\n", "// SAFETY:\n"):
            kv_lib.write_text(orig_kv + bad, encoding="utf-8")
            rules = {f.rule for f in check_workspace(root)}
            assert "TS-L02" in rules, f"TS-L02 missed {bad!r}: {rules}"
        kv_lib.write_text(orig_kv, encoding="utf-8")

        # 4. TS-L03: inline #[cfg(test)] / #[test] in production crate (and --allow-legacy-unit-tests)
        kv_lib.write_text(orig_kv + "#[cfg(test)]\nmod tests { #[test] fn t() {} }\n", encoding="utf-8")
        strict_rules = {f.rule for f in check_workspace(root, allow_legacy_unit_tests=False)}
        assert "TS-L03" in strict_rules, f"TS-L03 missed inline test: {strict_rules}"
        relaxed_rules = {f.rule for f in check_workspace(root, allow_legacy_unit_tests=True)}
        assert "TS-L03" not in relaxed_rules, f"TS-L03 failed to honor --allow-legacy-unit-tests: {relaxed_rules}"
        kv_lib.write_text(orig_kv, encoding="utf-8")

        # 5. TS-L04: non-determinism primitives + layer violation
        for snippet in (
            "use std::collections::HashMap;\n",
            "use std::time::Instant;\nfn f() { let _ = Instant::now(); }\n",
            "use std::time::SystemTime;\n",
            "fn g() { let _ = std::thread::spawn(|| {}); }\n",
        ):
            kv_lib.write_text(orig_kv + snippet, encoding="utf-8")
            rules = {f.rule for f in check_workspace(root)}
            assert "TS-L04" in rules, f"TS-L04 missed {snippet!r}: {rules}"
        kv_lib.write_text(orig_kv, encoding="utf-8")

        # Layer direction violation: deterministic_core depending on engine_runtime
        kv_toml = root / "crates" / "ti-kv" / "Cargo.toml"
        orig_kv_toml = kv_toml.read_text(encoding="utf-8")
        kv_toml.write_text(orig_kv_toml + '[dependencies]\nti-cuda = { path = "../ti-cuda" }\n', encoding="utf-8")
        rules = {f.rule for f in check_workspace(root)}
        assert "TS-L04" in rules, f"TS-L04 missed layer direction violation: {rules}"
        kv_toml.write_text(orig_kv_toml, encoding="utf-8")

        # 6. TS-L05: hardcoded /nix/store/ in .rs and config
        cfg_p = root / "configs" / "ok.json"
        orig_cfg = cfg_p.read_text(encoding="utf-8")
        cfg_p.write_text('{"env": {"CUDA_HOME": "/nix/store/deadbeef-cuda"}}\n', encoding="utf-8")
        rules = {f.rule for f in check_workspace(root)}
        assert "TS-L05" in rules, f"TS-L05 missed /nix/store/ in config: {rules}"
        cfg_p.write_text(orig_cfg, encoding="utf-8")

        # 7. TS-L06: forbidden sm_80+ PTX opcode inside CUDA inline asm string
        cu_p = root / "crates" / "ti-cuda" / "kernels" / "ok.cu"
        orig_cu = cu_p.read_text(encoding="utf-8")
        for bad_ptx in (
            '__device__ void bad() { asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 ..."); }\n',
            '__device__ void bad() { asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"); }\n',
            '__device__ void bad() { asm volatile("fma.rn.bf16 %0, %1, %2, %3;"); }\n',
        ):
            cu_p.write_text(orig_cu + bad_ptx, encoding="utf-8")
            rules = {f.rule for f in check_workspace(root)}
            assert "TS-L06" in rules, f"TS-L06 missed {bad_ptx!r}: {rules}"
        cu_p.write_text(orig_cu, encoding="utf-8")

        # 8. --exclude-crate isolates an actively edited crate while default remains strict
        kv_lib.write_text(orig_kv + "// temporary prose\n", encoding="utf-8")
        assert "TS-L02" in {f.rule for f in check_workspace(root)}, "default mode must flag prose"
        assert check_workspace(root, exclude_crates={"ti-kv"}) == [], "--exclude-crate failed to skip ti-kv"
        kv_lib.write_text(orig_kv, encoding="utf-8")

        # 9. TS-L07: stale narrative doc detection, invalid config JSON, & missing swarm file
        stale_p = root / "PLAN.md"
        stale_p.write_text("stale\n", encoding="utf-8")
        rules = {f.rule for f in check_workspace(root)}
        assert "TS-L07" in rules, f"TS-L07 missed stale PLAN.md: {rules}"
        stale_p.unlink()

        cfg_p.write_text("{broken json\n", encoding="utf-8")
        rules = {f.rule for f in check_workspace(root)}
        assert "TS-L07" in rules, f"TS-L07 missed invalid config JSON: {rules}"
        cfg_p.write_text(orig_cfg, encoding="utf-8")

        # 10. Multi-model planned_crates activation, cross-model isolation, & require_sim_dep gate
        qwen_dir = root / "crates" / "ti-qwen4" / "src"
        qwen_dir.mkdir(parents=True, exist_ok=True)
        (qwen_dir / "lib.rs").write_text("pub fn ok() -> u32 { 1 }\n", encoding="utf-8")
        (root / "crates" / "ti-qwen4" / "Cargo.toml").write_text(
            '[package]\nname = "ti-qwen4"\nversion = "0.1.0"\n[dependencies]\nti-cuda = { path = "../ti-cuda" }\n',
            encoding="utf-8",
        )
        # Missing ti-sim wiring must fail TS-L03
        qwen_findings = check_workspace(root)
        assert any(f.rule == "TS-L03" and "ti-qwen4" in f.message for f in qwen_findings), qwen_findings
        # Cross-model dep (ti-qwen4 -> ti-ergo) must fail TS-L04
        (root / "crates" / "ti-qwen4" / "Cargo.toml").write_text(
            '[package]\nname = "ti-qwen4"\nversion = "0.1.0"\n[dependencies]\nti-ergo = { path = "../ti-ergo" }\n',
            encoding="utf-8",
        )
        assert any(f.rule == "TS-L04" and "layer violation" in f.message for f in check_workspace(root))
        # Wiring into ti-sim and depending only on engine_runtime must pass cleanly
        (root / "crates" / "ti-qwen4" / "Cargo.toml").write_text(
            '[package]\nname = "ti-qwen4"\nversion = "0.1.0"\n[dependencies]\nti-cuda = { path = "../ti-cuda" }\n',
            encoding="utf-8",
        )
        sim_toml = root / "crates" / "ti-sim" / "Cargo.toml"
        orig_sim_toml = sim_toml.read_text(encoding="utf-8")
        sim_toml.write_text(orig_sim_toml + 'ti-qwen4 = { path = "../ti-qwen4" }\n', encoding="utf-8")
        sim_dst = root / "crates" / "ti-sim" / "tests" / "dst.rs"
        orig_sim_dst = sim_dst.read_text(encoding="utf-8")
        sim_dst.write_text(
            "#![forbid(unsafe_code)]\n#[test]\nfn sim_ok() { let _ = ti_qwen4::ok(); }\n",
            encoding="utf-8",
        )
        assert check_workspace(root) == [], f"expected clean multi-model crate, got: {check_workspace(root)}"
        # Dropping #![forbid(unsafe_code)] in ti-sim tests or src/bin must fail TS-L03
        sim_dst.write_text("#[test]\nfn sim_ok() { let _ = ti_qwen4::ok(); }\n", encoding="utf-8")
        assert any(f.rule == "TS-L03" and "forbid(unsafe_code)" in f.message for f in check_workspace(root))
        sim_dst.write_text(
            "#![forbid(unsafe_code)]\n#[test]\nfn sim_ok() { let _ = ti_qwen4::ok(); }\n",
            encoding="utf-8",
        )
        sim_bin_dir = root / "crates" / "ti-sim" / "src" / "bin"
        sim_bin_dir.mkdir(parents=True, exist_ok=True)
        sim_bin = sim_bin_dir / "ti_sim.rs"
        sim_bin.write_text("fn main() {}\n", encoding="utf-8")
        assert any(f.rule == "TS-L03" and "ti_sim.rs" in f.path for f in check_workspace(root))
        sim_bin.write_text("#![forbid(unsafe_code)]\nfn main() {}\n", encoding="utf-8")
        assert check_workspace(root) == [], f"expected clean ti-sim bin, got: {check_workspace(root)}"
        sim_bin.unlink()
        sim_bin_dir.rmdir()
        (root / "crates" / "ti-sim" / "src").rmdir()
        sim_dst.write_text(orig_sim_dst, encoding="utf-8")
        sim_toml.write_text(orig_sim_toml, encoding="utf-8")
        (qwen_dir / "lib.rs").unlink()
        (root / "crates" / "ti-qwen4" / "Cargo.toml").unlink()
        qwen_dir.rmdir()
        (root / "crates" / "ti-qwen4").rmdir()

        (root / "GOAL.md").unlink()
        rules = {f.rule for f in check_workspace(root)}
        assert "TS-L07" in rules, f"TS-L07 missed missing GOAL.md: {rules}"

    print("tiger_check self-test PASSED (TS-L01..TS-L07 + Rust/CUDA lexer + multi-model DAG/sim gates)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="TigerStyle & swarm-readiness static checker for tiberius-infer")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent), help="Workspace root")
    ap.add_argument(
        "--allow-legacy-unit-tests",
        action="store_true",
        help="Temporarily allow inline #[cfg(test)]/#[test] in production crates",
    )
    ap.add_argument(
        "--exclude-crate",
        action="append",
        default=[],
        help="Exclude a crate from source checks (repeatable or comma-separated); default checks all crates",
    )
    ap.add_argument("--json", action="store_true", help="Emit findings as JSON")
    ap.add_argument("--self-test", action="store_true", help="Run built-in lexer and rule self-tests")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    excluded: set[str] = set()
    for item in args.exclude_crate:
        for part in item.split(","):
            name = part.strip()
            if name:
                excluded.add(name)

    findings = check_workspace(
        Path(args.root),
        allow_legacy_unit_tests=args.allow_legacy_unit_tests,
        exclude_crates=excluded,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "ok": len(findings) == 0,
                    "count": len(findings),
                    "findings": [f.__dict__ for f in findings],
                },
                indent=2,
            )
        )
    else:
        if not findings:
            print("tiger_check: PASS (0 findings across TS-L01..TS-L07)")
        else:
            for f in findings:
                print(f.format(), file=sys.stderr)
            by_rule: dict[str, int] = {}
            for f in findings:
                by_rule[f.rule] = by_rule.get(f.rule, 0) + 1
            summary = ", ".join(f"{k}={v}" for k, v in sorted(by_rule.items()))
            print(f"tiger_check: FAIL ({len(findings)} findings: {summary})", file=sys.stderr)

    return 0 if not findings else 1


if __name__ == "__main__":
    raise SystemExit(main())
