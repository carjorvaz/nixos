#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import json
import os
import posixpath
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SKIP_DIRS = frozenset(
    {
        ".git",
        ".jj",
        ".direnv",
        ".ruff_cache",
        ".stfolder",
        ".stversions",
        ".agent-backups",
        "target",
        "result",
        "node_modules",
    }
)

BINARY_SUFFIXES = frozenset(
    {
        ".age",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".pdf",
        ".bin",
        ".woff",
        ".woff2",
        ".ttf",
        ".otf",
        ".xz",
        ".gz",
        ".bz2",
        ".zst",
        ".tar",
        ".zip",
        ".wasm",
        ".so",
        ".dylib",
        ".o",
        ".a",
        ".pyc",
        ".class",
        ".gguf",
        ".strata",
    }
)

DEFAULT_REQUIRED_FILES = (
    "AGENTS.md",
    "repo.layers.yaml",
    "scripts/repo_check.py",
    "scripts/validate",
    "justfile",
    ".gitignore",
)

DEFAULT_FORBIDDEN_DIRS = (
    "docs",
    ".skills",
    ".claude/skills",
)

DEFAULT_EXTERNAL_DOCS_PREFIXES = ("ott-rs",)

DEFAULT_GENERIC_MODULE_FORBIDDEN = (
    "vaz.ovh",
    "tailscaleAuth",
    "/persist",
    "agenix",
    "hadrianus",
    "pius",
    "julius",
    "tiberius",
    "trajanus",
    "phoneputer",
    "air",
)

DEFAULT_PUBLIC_BOUNDARY_PATTERNS: dict[str, str] = {
    "pem_private_key": "-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----",
    "age_secret_key": "AGE[-]SECRET[-]KEY-",
    "github_pat": r"\b(?:ghp|gho)_[A-Za-z0-9]{10,}",
    "slack_bot_token": r"\bxoxb-[A-Za-z0-9-]{10,}",
    "openai_style_key": r"\bsk-[A-Za-z0-9_-]{20,}",
    "google_api_key": r"\bAIza[0-9A-Za-z_-]{20,}",
    "nix_store_path": r"/nix/store/[a-z0-9]{32}-",
    "url_credentials": r"[a-zA-Z][a-zA-Z0-9+.-]*://[^/\s:@]+:[^/\s@]+@",
}

DEFAULT_HARNESS_INVARIANTS: dict[str, list[str]] = {
    "gitignore_entries": [".jj/"],
    "frontier_files": ["GOAL.md", "FRONTIER.jsonl"],
    "executable_files": [
        "scripts/validate",
        "scripts/repo_check.py",
        "scripts/bench_repo.py",
        "scripts/fleet_inbox.py",
    ],
    "justfile_recipes": [
        "jj-status",
        "jj-diff",
        "jj-ops",
        "verify-infer",
        "check-repo",
        "bench-repo",
        "frontier-check",
        "frontier-curve",
        "fleet-inbox",
    ],
    "agents_jj_markers": [
        "jj status",
        "jj diff",
        "jj bookmark move",
        "Git/GitHub",
    ],
    "devshell_tools": [
        "jujutsu",
        "difftastic",
        "dix",
        "just",
        "python3",
        "ruff",
        "shellcheck",
    ],
    "searx_health_markers": [
        "searx-health = {",
        "timers.searx-health = {",
        "/var/lib/searx-health/health.json",
        "unresponsive_engines",
    ],
}

ATTR_SEG = r'(?:[A-Za-z_][A-Za-z0-9_-]*|"[^"\n]+")'
ATTR_PATH = ATTR_SEG + r"(?:\." + ATTR_SEG + r")*"
NIX_CODE_LINE_RE = re.compile(
    r"^(?:"
    + ATTR_PATH
    + r"\s*=\s*.+;\s*(?:#.*)?$"
    + r"|"
    + ATTR_PATH
    + r"\s*=\s*[\{\[]\s*(?:#.*)?$"
    + r"|[\}\]][\;\,]*\s*(?:#.*)?$"
    + r"|\{\s*(?:#.*)?$"
    + r"|\.\.?/[A-Za-z0-9_./-]+\.nix\b.*"
    + r'|"?\$\{self\}/[A-Za-z0-9_./-]+\.nix"?.*'
    + r"|pkgs\.[A-Za-z0-9_.-]+.*"
    + r"|inputs\.[A-Za-z0-9_.-]+.*"
    + r"|inherit\s+.*;\s*(?:#.*)?$"
    + r'|"[^"]+"\s*(?:#.*)?$'
    + r")"
)

CHAT_PROSE_RE = re.compile(r"see notes in the reply", re.IGNORECASE)
PRIVATE_AGENTS_PATH_RE = re.compile(r"~/agents/")
SHEBANG_SHELL_RE = re.compile(r"^#!\s*(?:/usr/bin/env\s+(?:-S\s+)?|/\S*/)(?:ba|da|k)?sh\b")

DOCS_REF_RE = re.compile(r"\bdocs/[A-Za-z0-9_./-]+")
HTTP_URL_RE = re.compile(r"https?://\S+")

REL_NIX_IMPORT_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])(\.\.?/[A-Za-z0-9_./-]+\.nix)(?![A-Za-z0-9_.-])"
)
PROFILE_NIX_REF_RE = re.compile(
    r"(?:\$\{self\}/|/)?(profiles/[A-Za-z0-9_./-]+\.nix)(?![A-Za-z0-9_.-])"
)

URL_CRED_STRUCT_RE = re.compile(
    r"([a-zA-Z][a-zA-Z0-9+.-]*)://([^/\s:@\"'<>]+):([^/\s@\"'<>]+)@([^/\s/?#\"'<>]+)"
)
DUMMY_URL_HOSTS = frozenset(
    {
        "localhost",
        "127.0.0.1",
        "[::1]",
        "::1",
        "example.com",
        "example.org",
        "example.net",
    }
)
DUMMY_URL_HOST_SUFFIXES = (
    ".invalid",
    ".test",
    ".example",
    ".localhost",
    ".example.com",
    ".example.org",
    ".example.net",
)
DUMMY_TEST_CRED_PAIRS = frozenset(
    {
        ("user", "pass"),
        ("user", "password"),
        ("test", "test"),
        ("dummy", "dummy"),
        ("fake", "fake"),
        ("foo", "bar"),
    }
)

OPTION_DOTTED_RE = re.compile(
    r"\boptions\.([A-Za-z_][A-Za-z0-9_-]*(?:\.[A-Za-z_][A-Za-z0-9_-]*)+)\s*="
)
OPTION_BLOCK_DOTTED_RE = re.compile(
    r"\boptions\s*=\s*\{\s*([A-Za-z_][A-Za-z0-9_-]*(?:\.[A-Za-z_][A-Za-z0-9_-]*)+)\s*="
)
TESTS_REF_RE = re.compile(r"""(?:["'./\s])tests(?:/|["'\s;])""")

TIBERIUS_INFER_PREFIX = "tools/tiberius-infer/"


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
class NixComment:
    kind: str  # "line" or "block"
    line: int
    body: str
    full_line: bool


@dataclass
class NixLexResult:
    comments: list[NixComment]
    code_only: str  # strings and comments blanked with spaces/newlines
    code_and_strings: str  # comments blanked, strings preserved


def _preserve_newlines(segment: str) -> str:
    return "".join("\n" if ch == "\n" else " " for ch in segment)


def lex_nix(text: str) -> NixLexResult:
    """State-stack Nix lexer handling # line comments, /* */ block comments,
    "..." strings, ''...'' multiline strings (with ''', ''$, ''\\ escapes),
    and nested ${ ... } interpolations inside strings."""
    n = len(text)
    i = 0
    line = 1
    line_start = 0

    stack: list[tuple[str, int]] = [("code", -1)]
    comments: list[NixComment] = []
    code_only_out: list[str] = []
    code_str_out: list[str] = []

    while i < n:
        mode, depth = stack[-1]
        ch = text[i]

        if mode == "code":
            if ch == "#":
                start_line = line
                j = i + 1
                while j < n and text[j] != "\n":
                    j += 1
                prefix = text[line_start:i]
                full_line = prefix.strip() == ""
                comments.append(NixComment("line", start_line, text[i + 1 : j], full_line))
                spaces = " " * (j - i)
                code_only_out.append(spaces)
                code_str_out.append(spaces)
                i = j
                continue

            if ch == "/" and i + 1 < n and text[i + 1] == "*":
                start_line = line
                start = i
                prefix = text[line_start:i]
                full_line = prefix.strip() == ""
                i += 2
                while i < n:
                    if text[i] == "\n":
                        line += 1
                        line_start = i + 1
                        i += 1
                    elif text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                        i += 2
                        break
                    else:
                        i += 1
                raw_seg = text[start:i]
                body = raw_seg[2:-2] if raw_seg.endswith("*/") else raw_seg[2:]
                comments.append(NixComment("block", start_line, body, full_line))
                blanked = _preserve_newlines(raw_seg)
                code_only_out.append(blanked)
                code_str_out.append(blanked)
                continue

            if ch == "'" and i + 1 < n and text[i + 1] == "'":
                stack.append(("mstr", 0))
                code_only_out.append("  ")
                code_str_out.append("''")
                i += 2
                continue

            if ch == '"':
                stack.append(("dstr", 0))
                code_only_out.append(" ")
                code_str_out.append('"')
                i += 1
                continue

            if depth >= 0:
                if ch == "{":
                    stack[-1] = ("code", depth + 1)
                elif ch == "}":
                    if depth == 1:
                        stack.pop()
                    else:
                        stack[-1] = ("code", depth - 1)

            if ch == "\n":
                line += 1
                line_start = i + 1
            code_only_out.append(ch)
            code_str_out.append(ch)
            i += 1
            continue

        if mode == "dstr":
            if ch == "\\" and i + 1 < n:
                seg = text[i : i + 2]
                if text[i + 1] == "\n":
                    line += 1
                    line_start = i + 2
                code_only_out.append(_preserve_newlines(seg))
                code_str_out.append(seg)
                i += 2
                continue
            if ch == "$" and i + 1 < n and text[i + 1] == "{":
                stack.append(("code", 1))
                code_only_out.append("${")
                code_str_out.append("${")
                i += 2
                continue
            if ch == '"':
                stack.pop()
                code_only_out.append(" ")
                code_str_out.append('"')
                i += 1
                continue
            if ch == "\n":
                line += 1
                line_start = i + 1
                code_only_out.append("\n")
            else:
                code_only_out.append(" ")
            code_str_out.append(ch)
            i += 1
            continue

        if ch == "'" and i + 1 < n and text[i + 1] == "'":
            if i + 2 < n and text[i + 2] in ("'", "$"):
                seg = text[i : i + 3]
                code_only_out.append("   ")
                code_str_out.append(seg)
                i += 3
                continue
            if i + 2 < n and text[i + 2] == "\\":
                end_idx = min(i + 4, n)
                seg = text[i:end_idx]
                if "\n" in seg:
                    line += seg.count("\n")
                    line_start = i + seg.rfind("\n") + 1
                code_only_out.append(_preserve_newlines(seg))
                code_str_out.append(seg)
                i = end_idx
                continue
            stack.pop()
            code_only_out.append("  ")
            code_str_out.append("''")
            i += 2
            continue

        if ch == "$" and i + 1 < n and text[i + 1] == "{":
            stack.append(("code", 1))
            code_only_out.append("${")
            code_str_out.append("${")
            i += 2
            continue

        if ch == "\n":
            line += 1
            line_start = i + 1
            code_only_out.append("\n")
        else:
            code_only_out.append(" ")
        code_str_out.append(ch)
        i += 1

    return NixLexResult(
        comments=comments,
        code_only="".join(code_only_out),
        code_and_strings="".join(code_str_out),
    )


def _unquote_yaml_scalar(val: str) -> str:
    val = val.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
        inner = val[1:-1]
        if val[0] == '"':
            return inner.replace("\\\\", "\\").replace('\\"', '"')
        return inner
    return val


def parse_repo_layers_yaml(path: Path) -> dict[str, Any]:
    """Parse repo.layers.yaml using pure Python stdlib (no PyYAML dependency)."""
    list_sections = (
        "required_files",
        "forbidden_dirs",
        "external_docs_prefixes",
        "parked_profiles",
        "generic_module_forbidden",
    )
    data: dict[str, Any] = {
        "required_files": [],
        "forbidden_dirs": [],
        "external_docs_prefixes": [],
        "parked_profiles": [],
        "generic_module_forbidden": [],
        "public_boundary_patterns": {},
        "harness_invariants": {},
        "rules": {},
    }
    section: str | None = None
    sub_key: str | None = None

    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        stripped = raw.strip()

        if indent == 0:
            sub_key = None
            if ":" in stripped:
                k, v = stripped.split(":", 1)
                k = k.strip()
                v = v.strip()
                if v == "[]" and k in list_sections:
                    data[k] = []
                    section = None
                else:
                    section = k if not v else None
            else:
                section = None
            continue

        if section in list_sections:
            if indent >= 2 and stripped.startswith("- "):
                data[section].append(_unquote_yaml_scalar(stripped[2:]))
        elif section in ("public_boundary_patterns", "rules"):
            if indent == 2 and ":" in stripped:
                k, v = stripped.split(":", 1)
                data[section][k.strip()] = _unquote_yaml_scalar(v)
        elif section == "harness_invariants":
            if indent == 2 and stripped.endswith(":"):
                sub_key = stripped[:-1].strip()
                data["harness_invariants"].setdefault(sub_key, [])
            elif indent == 2 and ":" in stripped:
                k, v = stripped.split(":", 1)
                if v.strip() == "[]":
                    data["harness_invariants"][k.strip()] = []
                    sub_key = None
            elif indent >= 4 and sub_key is not None and stripped.startswith("- "):
                data["harness_invariants"][sub_key].append(_unquote_yaml_scalar(stripped[2:]))

    return data


def walk_repo_files(root: Path) -> list[Path]:
    """Walk all regular files under root without relying on .git."""
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames if d not in SKIP_DIRS and not d.startswith("result-")
        )
        base = Path(dirpath)
        for name in sorted(filenames):
            p = base / name
            if p.is_symlink() or not p.is_file():
                continue
            files.append(p)
    return files


def _is_binary_file(path: Path) -> bool:
    if path.suffix.lower() in BINARY_SUFFIXES:
        return True
    try:
        with path.open("rb") as fh:
            chunk = fh.read(8192)
    except OSError:
        return True
    return b"\x00" in chunk


def _is_shell_script(path: Path) -> bool:
    if path.suffix.lower() in (".sh", ".bash"):
        return True
    if path.suffix != "":
        return False
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            first_line = fh.readline()
    except OSError:
        return False
    return bool(SHEBANG_SHELL_RE.match(first_line))


def _compile_generic_module_pattern(token: str) -> re.Pattern[str]:
    if token.startswith("/"):
        return re.compile(re.escape(token) + r"(?![A-Za-z0-9_-])")
    if "." in token:
        return re.compile(re.escape(token), re.IGNORECASE)
    return re.compile(r"\b" + re.escape(token) + r"\b", re.IGNORECASE)


def _extract_module_option_paths(code_only: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for pat in (OPTION_DOTTED_RE, OPTION_BLOCK_DOTTED_RE):
        for m in pat.finditer(code_only):
            opt_path = m.group(1)
            if opt_path not in seen:
                seen.add(opt_path)
                found.append(opt_path)
    return found


def _module_is_referenced(
    module_file: Path,
    option_paths: list[str],
    other_nix_code: dict[str, str],
) -> bool:
    filename = module_file.name
    stem_suffix = f"/{filename}"
    for content in other_nix_code.values():
        if stem_suffix in content or f"modules/nixos/{filename}" in content:
            return True
        for opt_path in option_paths:
            if opt_path in content:
                return True
            parts = opt_path.split(".")
            if len(parts) >= 3:
                tail = ".".join(parts[-2:])
                if tail in content:
                    return True
            if len(parts) >= 2:
                parent, leaf = parts[0], parts[1]
                if re.search(r"\b" + re.escape(parent) + r"\b", content) and re.search(
                    r"(?:\." + re.escape(leaf) + r"\b|\b" + re.escape(leaf) + r"\s*=)",
                    content,
                ):
                    return True
    return False


def _compute_reachable_nix_files(nix_lexed: dict[str, NixLexResult]) -> set[str]:
    """Compute transitive Nix import reachability starting from flake.nix, hosts/, and checks/."""
    seeds = [
        rel for rel in nix_lexed if rel == "flake.nix" or rel.startswith(("hosts/", "checks/"))
    ]
    visited: set[str] = set(seeds)
    queue: list[str] = list(seeds)

    while queue:
        cur = queue.pop()
        code_str = nix_lexed[cur].code_and_strings
        src_dir = posixpath.dirname(cur)
        targets: set[str] = set()

        for m in REL_NIX_IMPORT_RE.finditer(code_str):
            resolved = posixpath.normpath(posixpath.join(src_dir, m.group(1)))
            if resolved in nix_lexed:
                targets.add(resolved)

        for m in PROFILE_NIX_REF_RE.finditer(code_str):
            cand = m.group(1)
            if cand in nix_lexed:
                targets.add(cand)

        for nxt in targets:
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)

    return visited


def _is_url_credential_allowed(rel: str, user: str, password: str, host_port: str) -> bool:
    """Allow env/template placeholders and explicit dummy test hosts/credentials."""
    # Allow template / environment-variable placeholders in password (e.g. Frigate {FRIGATE_RTSP_PASSWORD})
    if (
        (password.startswith("{") and password.endswith("}"))
        or (password.startswith("${") and password.endswith("}"))
        or (password.startswith("$") and len(password) > 1)
        or (password.startswith("<") and password.endswith(">"))
        or (password.startswith("%") and password.endswith("%") and len(password) > 2)
    ):
        return True

    host = host_port.lower()
    if host.startswith("["):
        bracket_end = host.find("]")
        if bracket_end != -1:
            host = host[: bracket_end + 1]
    elif ":" in host:
        host = host.split(":", 1)[0]

    if host in DUMMY_URL_HOSTS or host.endswith(DUMMY_URL_HOST_SUFFIXES):
        return True

    is_test_file = rel.startswith("checks/") or rel == "scripts/repo_check.py"
    return is_test_file and (user.lower(), password.lower()) in DUMMY_TEST_CRED_PAIRS


def _extract_devshells_slice(flake_text: str) -> str:
    m_start = re.search(r"^\s*devShells(?:\.[A-Za-z0-9_.-]+)?\s*=", flake_text, re.MULTILINE)
    if not m_start:
        return ""
    rest = flake_text[m_start.start() :]
    m_end = re.search(r"^\s{6}packages\s*=", rest, re.MULTILINE)
    return rest[: m_end.start()] if m_end else rest


def check_repo(root: Path, strict: bool = False) -> list[Finding]:
    findings: list[Finding] = []
    root = root.resolve()

    layers_path = root / "repo.layers.yaml"
    cfg: dict[str, Any] = {}
    if layers_path.is_file():
        cfg = parse_repo_layers_yaml(layers_path)

    required_files = cfg.get("required_files") or list(DEFAULT_REQUIRED_FILES)
    forbidden_dirs = cfg.get("forbidden_dirs") or list(DEFAULT_FORBIDDEN_DIRS)
    external_docs_prefixes = cfg.get("external_docs_prefixes") or list(
        DEFAULT_EXTERNAL_DOCS_PREFIXES
    )
    parked_profiles = set(cfg.get("parked_profiles", []))
    generic_forbidden = cfg.get("generic_module_forbidden") or list(
        DEFAULT_GENERIC_MODULE_FORBIDDEN
    )
    pub_patterns_raw = cfg.get("public_boundary_patterns") or dict(DEFAULT_PUBLIC_BOUNDARY_PATTERNS)
    harness_inv = dict(DEFAULT_HARNESS_INVARIANTS)
    for k, v in (cfg.get("harness_invariants") or {}).items():
        if v:
            harness_inv[k] = v

    # ------------------------------------------------------------------
    # REPO-L01: Required operational files, zero forbidden dirs, zero dangling docs/ refs
    # ------------------------------------------------------------------
    for rel in required_files:
        if not (root / rel).is_file():
            findings.append(Finding("REPO-L01", rel, 0, "required operational file missing"))

    for rel_dir in forbidden_dirs:
        if (root / rel_dir).exists():
            findings.append(
                Finding(
                    "REPO-L01",
                    rel_dir,
                    0,
                    "forbidden distraction directory must be removed (use AGENTS.md / repo.layers.yaml)",
                )
            )

    all_files = walk_repo_files(root)

    # Pre-lex all *.nix files once for REPO-L02, REPO-L03, REPO-L07
    nix_lexed: dict[str, NixLexResult] = {}
    nix_texts: dict[str, str] = {}
    for p in all_files:
        if p.suffix == ".nix":
            rel = p.relative_to(root).as_posix()
            text = p.read_text(encoding="utf-8", errors="replace")
            nix_texts[rel] = text
            nix_lexed[rel] = lex_nix(text)

    docs_exempt = {"AGENTS.md", "repo.layers.yaml", "scripts/repo_check.py"}
    ext_docs_re = (
        re.compile(
            r"\b(?:"
            + "|".join(re.escape(pref) for pref in external_docs_prefixes)
            + r")\s+docs/[A-Za-z0-9_./-]+"
        )
        if external_docs_prefixes
        else None
    )
    for p in all_files:
        rel = p.relative_to(root).as_posix()
        if rel in docs_exempt or p.name == "flake.lock" or _is_binary_file(p):
            continue
        text = nix_texts.get(rel)
        if text is None:
            text = p.read_text(encoding="utf-8", errors="replace")
        for lno, ln in enumerate(text.splitlines(), 1):
            cleaned = HTTP_URL_RE.sub("", ln)
            if ext_docs_re is not None:
                cleaned = ext_docs_re.sub("", cleaned)
            m_doc = DOCS_REF_RE.search(cleaned)
            if m_doc:
                findings.append(
                    Finding(
                        "REPO-L01",
                        rel,
                        lno,
                        f"dangling local docs/ reference `{m_doc.group(0)}` (docs/ is forbidden)",
                    )
                )

    # ------------------------------------------------------------------
    # REPO-L02: Comment & dead-code hygiene + unreachable profiles + unreferenced modules
    # ------------------------------------------------------------------
    for rel, lexed in sorted(nix_lexed.items()):
        run: list[NixComment] = []

        def _flush_run(r: list[NixComment], file_rel: str) -> None:
            if len(r) >= 3:
                findings.append(
                    Finding(
                        "REPO-L02",
                        file_rel,
                        r[0].line,
                        f"dead commented-out Nix block ({len(r)} consecutive code lines: {r[0].body.strip()[:60]})",
                    )
                )

        for cmt in lexed.comments:
            if cmt.kind == "block":
                _flush_run(run, rel)
                run = []
                block_run = 0
                block_start = cmt.line
                for offset, bln in enumerate(cmt.body.splitlines()):
                    s = bln.strip()
                    if s and NIX_CODE_LINE_RE.match(s):
                        if block_run == 0:
                            block_start = cmt.line + offset
                        block_run += 1
                    else:
                        if block_run >= 3:
                            findings.append(
                                Finding(
                                    "REPO-L02",
                                    rel,
                                    block_start,
                                    f"dead commented-out Nix block inside /* */ ({block_run} consecutive code lines)",
                                )
                            )
                        block_run = 0
                if block_run >= 3:
                    findings.append(
                        Finding(
                            "REPO-L02",
                            rel,
                            block_start,
                            f"dead commented-out Nix block inside /* */ ({block_run} consecutive code lines)",
                        )
                    )
                continue

            s = cmt.body.strip()
            if cmt.full_line and s and NIX_CODE_LINE_RE.match(s):
                if run and cmt.line == run[-1].line + 1:
                    run.append(cmt)
                else:
                    _flush_run(run, rel)
                    run = [cmt]
            else:
                _flush_run(run, rel)
                run = []
        _flush_run(run, rel)

    prose_exempt = {"AGENTS.md", "repo.layers.yaml", "scripts/repo_check.py"}
    for p in all_files:
        rel = p.relative_to(root).as_posix()
        if rel in prose_exempt or p.name == "flake.lock" or _is_binary_file(p):
            continue
        text = nix_texts.get(rel)
        if text is None:
            text = p.read_text(encoding="utf-8", errors="replace")
        for lno, ln in enumerate(text.splitlines(), 1):
            if CHAT_PROSE_RE.search(ln):
                findings.append(
                    Finding("REPO-L02", rel, lno, "leftover chat prose forbidden in tracked file")
                )
            if PRIVATE_AGENTS_PATH_RE.search(ln):
                findings.append(
                    Finding(
                        "REPO-L02",
                        rel,
                        lno,
                        "private home-directory ~/agents/ reference forbidden in public repo",
                    )
                )

    reachable_nix = _compute_reachable_nix_files(nix_lexed)
    for rel in sorted(nix_lexed):
        if rel.startswith("profiles/") and rel not in reachable_nix and rel not in parked_profiles:
            findings.append(
                Finding(
                    "REPO-L02",
                    rel,
                    0,
                    "unreachable profile under profiles/ (not transitively imported from flake.nix, hosts/, or checks/)",
                )
            )

    modules_dir = root / "modules" / "nixos"
    if modules_dir.is_dir():
        other_nix_code = {
            rel: lex.code_and_strings
            for rel, lex in nix_lexed.items()
            if not rel.startswith("modules/nixos/")
            and not rel.startswith("checks/")
            and (not rel.startswith("profiles/") or rel in reachable_nix)
        }
        for mod_path in sorted(modules_dir.glob("*.nix")):
            rel = mod_path.relative_to(root).as_posix()
            lexed = nix_lexed.get(rel)
            if lexed is None:
                continue
            opt_paths = _extract_module_option_paths(lexed.code_only)
            if not _module_is_referenced(mod_path, opt_paths, other_nix_code):
                findings.append(
                    Finding(
                        "REPO-L02",
                        rel,
                        0,
                        "unreferenced module under modules/nixos/ (no active reference in reachable profiles or hosts)",
                    )
                )

    # ------------------------------------------------------------------
    # REPO-L03: Ban unwired agent unit-test dirs under pkgs/**/tests/
    # ------------------------------------------------------------------
    pkgs_dir = root / "pkgs"
    if pkgs_dir.is_dir():
        for dirpath, dirnames, _filenames in os.walk(pkgs_dir, followlinks=False):
            dirnames[:] = sorted(
                d for d in dirnames if d not in SKIP_DIRS and not d.startswith("result-")
            )
            cur = Path(dirpath)
            if cur.name == "tests":
                rel_tests = cur.relative_to(root).as_posix()
                pkg_parent = cur.parent
                wired = False
                for nix_cand in sorted(pkg_parent.glob("*.nix")):
                    cand_rel = nix_cand.relative_to(root).as_posix()
                    cand_lex = nix_lexed.get(cand_rel)
                    code_str = (
                        cand_lex.code_and_strings
                        if cand_lex is not None
                        else nix_cand.read_text(encoding="utf-8", errors="replace")
                    )
                    if TESTS_REF_RE.search(code_str):
                        wired = True
                        break
                if not wired:
                    findings.append(
                        Finding(
                            "REPO-L03",
                            rel_tests,
                            0,
                            "unwired unit-test directory under pkgs/ (not referenced by any *.nix file in package dir)",
                        )
                    )

    # ------------------------------------------------------------------
    # REPO-L04: Generic-module isolation across ALL modules/nixos/*.nix
    # ------------------------------------------------------------------
    if modules_dir.is_dir():
        compiled_generic = [(tok, _compile_generic_module_pattern(tok)) for tok in generic_forbidden]
        for mod_path in sorted(modules_dir.glob("*.nix")):
            rel = mod_path.relative_to(root).as_posix()
            text = nix_texts.get(rel) or mod_path.read_text(encoding="utf-8", errors="replace")
            for lno, ln in enumerate(text.splitlines(), 1):
                for tok, pat in compiled_generic:
                    if pat.search(ln):
                        findings.append(
                            Finding(
                                "REPO-L04",
                                rel,
                                lno,
                                f"generic module leaks private/host token `{tok}` (keep host/domain/proxy/persistence/agenix wiring in profiles/)",
                            )
                        )

    # ------------------------------------------------------------------
    # REPO-L05: Public-boundary scanner across text files
    # ------------------------------------------------------------------
    compiled_pub = [
        (name, re.compile(pattern))
        for name, pattern in sorted(pub_patterns_raw.items())
        if name != "url_credentials"
    ]
    scan_url_creds = True
    for p in all_files:
        rel = p.relative_to(root).as_posix()
        if p.name == "flake.lock" or _is_binary_file(p):
            continue
        text = nix_texts.get(rel)
        if text is None:
            text = p.read_text(encoding="utf-8", errors="replace")
        for lno, ln in enumerate(text.splitlines(), 1):
            for pat_name, pat in compiled_pub:
                if pat.search(ln):
                    findings.append(
                        Finding(
                            "REPO-L05",
                            rel,
                            lno,
                            f"public-boundary violation ({pat_name}): forbidden secret or hardcoded store path",
                        )
                    )
            if scan_url_creds:
                for m_cred in URL_CRED_STRUCT_RE.finditer(ln):
                    _scheme, user, password, host_port = m_cred.groups()
                    if not _is_url_credential_allowed(rel, user, password, host_port):
                        findings.append(
                            Finding(
                                "REPO-L05",
                                rel,
                                lno,
                                "public-boundary violation (url_credentials): plaintext credentials embedded in URL",
                            )
                        )

    # ------------------------------------------------------------------
    # REPO-L06: Python ast.parse + expanded shellcheck + ruff check
    # ------------------------------------------------------------------
    lint_py_files: list[Path] = []
    shell_scripts: list[Path] = []
    for p in all_files:
        rel = p.relative_to(root).as_posix()
        if p.suffix == ".py":
            source = p.read_text(encoding="utf-8", errors="replace")
            try:
                ast.parse(source, filename=rel)
            except SyntaxError as exc:
                findings.append(
                    Finding(
                        "REPO-L06",
                        rel,
                        exc.lineno or 0,
                        f"Python syntax error: {exc.msg}",
                    )
                )
            if not rel.startswith(TIBERIUS_INFER_PREFIX):
                lint_py_files.append(p)
        elif not rel.startswith(TIBERIUS_INFER_PREFIX) and (
            p.suffix.lower() in (".sh", ".bash")
            or (rel.startswith("scripts/") and _is_shell_script(p))
        ):
            shell_scripts.append(p)

    if shell_scripts:
        sc_bin = shutil.which("shellcheck")
        if sc_bin is None:
            if strict:
                findings.append(
                    Finding(
                        "REPO-L06",
                        "scripts",
                        0,
                        "shellcheck not found on PATH (required under --strict)",
                    )
                )
        else:
            proc = subprocess.run(
                [sc_bin, "-f", "gcc", *[str(s) for s in shell_scripts]],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                lines = [ln for ln in (proc.stdout + "\n" + proc.stderr).splitlines() if ln.strip()]
                if not lines:
                    findings.append(
                        Finding(
                            "REPO-L06",
                            "scripts",
                            0,
                            f"shellcheck failed with exit code {proc.returncode}",
                        )
                    )
                for ln in lines:
                    m = re.match(r"^(.+?):(\d+):\d+:\s*(.+)$", ln)
                    if m:
                        fpath = Path(m.group(1))
                        try:
                            rel_s = fpath.resolve().relative_to(root).as_posix()
                        except ValueError:
                            rel_s = m.group(1)
                        findings.append(
                            Finding("REPO-L06", rel_s, int(m.group(2)), f"shellcheck: {m.group(3)}")
                        )
                    else:
                        findings.append(Finding("REPO-L06", "scripts", 0, f"shellcheck: {ln}"))

    if lint_py_files:
        ruff_bin = shutil.which("ruff")
        if ruff_bin is None:
            if strict:
                findings.append(
                    Finding(
                        "REPO-L06",
                        ".",
                        0,
                        "ruff not found on PATH (required under --strict)",
                    )
                )
        else:
            proc = subprocess.run(
                [
                    ruff_bin,
                    "check",
                    "--no-cache",
                    "--output-format",
                    "json",
                    *[str(p) for p in lint_py_files],
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                parsed_json = False
                if proc.stdout.strip():
                    try:
                        diags = json.loads(proc.stdout)
                        if isinstance(diags, list):
                            parsed_json = True
                            for item in diags:
                                raw_path = str(item.get("filename", ""))
                                try:
                                    rel_p = Path(raw_path).resolve().relative_to(root).as_posix()
                                except ValueError:
                                    rel_p = raw_path or "."
                                loc = item.get("location") or {}
                                row = int(loc.get("row", 0) or 0)
                                code = item.get("code") or "RUFF"
                                msg = item.get("message") or "lint error"
                                findings.append(
                                    Finding("REPO-L06", rel_p, row, f"ruff {code}: {msg}")
                                )
                    except json.JSONDecodeError:
                        parsed_json = False
                if not parsed_json:
                    err_lines = [
                        ln for ln in (proc.stdout + "\n" + proc.stderr).splitlines() if ln.strip()
                    ]
                    if err_lines:
                        for ln in err_lines:
                            findings.append(Finding("REPO-L06", ".", 0, f"ruff: {ln}"))
                    else:
                        findings.append(
                            Finding(
                                "REPO-L06",
                                ".",
                                0,
                                f"ruff check failed with exit code {proc.returncode}",
                            )
                        )

    # ------------------------------------------------------------------
    # REPO-L07: Repo harness invariants
    # ------------------------------------------------------------------
    gitignore_p = root / ".gitignore"
    if gitignore_p.is_file():
        gi_lines = {ln.strip() for ln in gitignore_p.read_text(encoding="utf-8").splitlines()}
        for entry in harness_inv.get("gitignore_entries", []):
            if entry not in gi_lines:
                findings.append(
                    Finding(
                        "REPO-L07",
                        ".gitignore",
                        0,
                        f"missing required .gitignore entry `{entry}`",
                    )
                )

    for rel_frontier in harness_inv.get("frontier_files", []):
        if not (root / rel_frontier).is_file():
            findings.append(
                Finding("REPO-L07", rel_frontier, 0, "required frontier harness file missing")
            )

    for rel_exec in harness_inv.get("executable_files", []):
        p_exec = root / rel_exec
        if not p_exec.is_file():
            findings.append(
                Finding("REPO-L07", rel_exec, 0, "required executable harness script missing")
            )
        elif not os.access(p_exec, os.X_OK):
            findings.append(
                Finding("REPO-L07", rel_exec, 0, "required harness script must be executable")
            )

    justfile_p = root / "justfile"
    if justfile_p.is_file():
        jf_text = justfile_p.read_text(encoding="utf-8")
        for recipe in harness_inv.get("justfile_recipes", []):
            name = recipe.rstrip(":")
            if not re.search(r"^" + re.escape(name) + r"(?:\s|:)", jf_text, re.MULTILINE):
                findings.append(
                    Finding(
                        "REPO-L07",
                        "justfile",
                        0,
                        f"justfile missing required recipe `{name}`",
                    )
                )

    agents_p = root / "AGENTS.md"
    if agents_p.is_file():
        ag_text = agents_p.read_text(encoding="utf-8")
        for marker in harness_inv.get("agents_jj_markers", []):
            if marker not in ag_text:
                findings.append(
                    Finding(
                        "REPO-L07",
                        "AGENTS.md",
                        0,
                        f"AGENTS.md missing required JJ/Git workflow marker `{marker}`",
                    )
                )

    flake_p = root / "flake.nix"
    if flake_p.is_file():
        flake_text = nix_texts.get("flake.nix") or flake_p.read_text(encoding="utf-8")
        devshells_slice = _extract_devshells_slice(flake_text)
        if not devshells_slice:
            findings.append(Finding("REPO-L07", "flake.nix", 0, "missing devShells definition"))
        else:
            for tool in harness_inv.get("devshell_tools", []):
                if not re.search(r"\b" + re.escape(tool) + r"\b", devshells_slice):
                    findings.append(
                        Finding(
                            "REPO-L07",
                            "flake.nix",
                            0,
                            f"devShells missing required harness tool `{tool}`",
                        )
                    )
    else:
        findings.append(Finding("REPO-L07", "flake.nix", 0, "missing flake.nix"))

    open_webui_rel = "profiles/nixos/open-webui.nix"
    if open_webui_rel in nix_lexed:
        ow_code = nix_lexed[open_webui_rel].code_and_strings
        if 'WEBUI_AUTH = "False";' in ow_code and 'host = "127.0.0.1";' not in ow_code:
            findings.append(
                Finding(
                    "REPO-L07",
                    open_webui_rel,
                    0,
                    'open-webui WEBUI_AUTH = "False" requires loopback host = "127.0.0.1" guard',
                )
            )
    else:
        findings.append(Finding("REPO-L07", open_webui_rel, 0, "missing open-webui profile"))

    searx_rel = "profiles/nixos/searx.nix"
    if searx_rel in nix_lexed:
        sx_code = nix_lexed[searx_rel].code_and_strings
        for marker in harness_inv.get("searx_health_markers", []):
            if marker not in sx_code:
                findings.append(
                    Finding(
                        "REPO-L07",
                        searx_rel,
                        0,
                        f"searx health monitor missing marker `{marker}`",
                    )
                )
    else:
        findings.append(Finding("REPO-L07", searx_rel, 0, "missing searx profile"))

    return findings


def _make_executable(path: Path) -> None:
    mode = path.stat().st_mode
    path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _write_clean_fixture(base: Path) -> None:
    for sub in (
        "scripts",
        "hosts",
        "modules/nixos",
        "profiles/nixos",
        "pkgs/demo",
        "checks",
        ".claude",
    ):
        (base / sub).mkdir(parents=True, exist_ok=True)

    (base / ".gitignore").write_text("/result\n.jj/\n", encoding="utf-8")
    (base / "AGENTS.md").write_text(
        "# AGENTS.md\nUse jj status, jj diff, jj bookmark move master --to @- before Git/GitHub push.\n",
        encoding="utf-8",
    )
    (base / "GOAL.md").write_text("# GOAL.md\nTrack air-eval-hygiene.\n", encoding="utf-8")
    (base / "FRONTIER.jsonl").write_text(
        '{"ts": "2026-11-30T00:00:00Z", "track": "air-eval-hygiene", "run": "r0", "commit": "base", "status": "baseline", "score": 36.8, "gates_ok": true, "metrics": {}}\n',
        encoding="utf-8",
    )
    layers_src = Path(__file__).resolve().parent.parent / "repo.layers.yaml"
    (base / "repo.layers.yaml").write_text(
        layers_src.read_text(encoding="utf-8")
        if layers_src.is_file()
        else (
            "schema_version: 1\n"
            "required_files:\n  - AGENTS.md\n  - repo.layers.yaml\n  - scripts/repo_check.py\n"
            "  - scripts/validate\n  - justfile\n  - .gitignore\n"
            "forbidden_dirs:\n  - docs\n  - .skills\n  - .claude/skills\n"
            "parked_profiles: []\n"
        ),
        encoding="utf-8",
    )
    (base / "justfile").write_text(
        "validate:\n    ./scripts/validate\n"
        "verify-infer *args:\n    ./tools/tiberius-infer/scripts/verify.sh {{args}}\n"
        "check-repo:\n    ./scripts/repo_check.py\n"
        "bench-repo:\n    ./scripts/bench_repo.py bench\n"
        "frontier-check:\n    ./scripts/bench_repo.py check\n"
        "frontier-curve:\n    ./scripts/bench_repo.py curve\n"
        "fleet-inbox:\n    ./scripts/fleet_inbox.py\n"
        "jj-status:\n    jj status\n"
        "jj-diff:\n    jj diff\n"
        "jj-ops:\n    jj op log\n",
        encoding="utf-8",
    )
    val_sh = base / "scripts" / "validate"
    val_sh.write_text("#!/usr/bin/env bash\nset -euo pipefail\necho ok\n", encoding="utf-8")
    _make_executable(val_sh)

    for script_name in ("repo_check.py", "bench_repo.py", "fleet_inbox.py"):
        py_p = base / "scripts" / script_name
        py_p.write_text('#!/usr/bin/env python3\nprint("ok")\n', encoding="utf-8")
        _make_executable(py_p)

    (base / "flake.nix").write_text(
        "{\n"
        "  outputs = { ... }: {\n"
        "    devShells.default = [\n"
        "      jujutsu\n"
        "      difftastic\n"
        "      dix\n"
        "      just\n"
        "      python3\n"
        "      ruff\n"
        "      shellcheck\n"
        "    ];\n"
        "  };\n"
        "}\n",
        encoding="utf-8",
    )

    (base / "hosts" / "demo.nix").write_text(
        "{\n"
        "  imports = [\n"
        '    "${self}/profiles/nixos/demo.nix"\n'
        '    "${self}/profiles/nixos/open-webui.nix"\n'
        '    "${self}/profiles/nixos/searx.nix"\n'
        "  ];\n"
        "}\n",
        encoding="utf-8",
    )

    (base / "modules" / "nixos" / "demo-svc.nix").write_text(
        "{ lib, ... }:\n"
        "{\n"
        '  options.services.demoSvc.enable = lib.mkEnableOption "demo";\n'
        "  # Concise load-bearing workaround note (2 lines is fine).\n"
        "  # Keep CSS and bash comments inside multiline strings ignored:\n"
        "  config.demoCss = ''\n"
        "    #waybar {\n"
        "    #  color = 1;\n"
        "    #  bg = 2;\n"
        "    #  fg = 3;\n"
        "    ''${not_interp}\n"
        "    '''escaped quotes'''\n"
        '    ${"nested # not a comment"}\n'
        "  '';\n"
        "}\n",
        encoding="utf-8",
    )
    (base / "profiles" / "nixos" / "demo.nix").write_text(
        "{\n  services.demoSvc.enable = true;\n}\n",
        encoding="utf-8",
    )
    (base / "profiles" / "nixos" / "open-webui.nix").write_text(
        '{\n  services.open-webui = {\n    host = "127.0.0.1";\n    environment.WEBUI_AUTH = "False";\n  };\n}\n',
        encoding="utf-8",
    )
    (base / "profiles" / "nixos" / "searx.nix").write_text(
        "{\n"
        "  systemd.services.searx-health = {\n"
        '    script = "/var/lib/searx-health/health.json unresponsive_engines";\n'
        "  };\n"
        "  systemd.timers.searx-health = { };\n"
        "}\n",
        encoding="utf-8",
    )
    (base / "pkgs" / "demo" / "default.nix").write_text(
        "{ pkgs }: pkgs.hello\n", encoding="utf-8"
    )
    (base / ".claude" / "settings.local.json").write_text(
        '{"permissions": {"allow": ["WebSearch"]}}\n', encoding="utf-8"
    )


def run_self_test() -> int:
    # 0. Direct Nix lexer unit checks
    lex_sample = (
        "# line comment\n"
        "let\n"
        '  a = "string # not comment ${ /* inner block */ "inner \\" #" }";\n'
        "  b = ''\n"
        "    # multiline hash\n"
        "    ''' # still multiline\n"
        "    ''$ # still multiline\n"
        "    ${ # real interp comment\n"
        '      "ok"\n'
        "    }\n"
        "  '';\n"
        "in a + b\n"
    )
    lex_res = lex_nix(lex_sample)
    comment_bodies = [c.body.strip() for c in lex_res.comments]
    assert comment_bodies == [
        "line comment",
        "inner block",
        "real interp comment",
    ], f"Nix lexer misparsed comments: {comment_bodies}"

    with tempfile.TemporaryDirectory(prefix="repo_check_test_") as td:
        root = Path(td)
        _write_clean_fixture(root)

        # 1. Clean workspace must produce zero findings
        clean = check_repo(root, strict=False)
        assert clean == [], f"expected 0 findings on clean fixture, got: {[f.format() for f in clean]}"

        # 2. REPO-L01: forbidden dirs, missing required files, dangling local docs/ refs
        for bad_dir in ("docs", ".skills", ".claude/skills"):
            d = root / bad_dir
            d.mkdir(parents=True, exist_ok=True)
            rules = {f.rule for f in check_repo(root)}
            assert "REPO-L01" in rules, f"REPO-L01 missed forbidden dir {bad_dir}: {rules}"
            d.rmdir()
        agents_orig = (root / "AGENTS.md").read_text(encoding="utf-8")
        (root / "AGENTS.md").unlink()
        assert "REPO-L01" in {f.rule for f in check_repo(root)}, "REPO-L01 missed missing AGENTS.md"
        (root / "AGENTS.md").write_text(agents_orig, encoding="utf-8")

        demo_prof = root / "profiles" / "nixos" / "demo.nix"
        orig_demo = demo_prof.read_text(encoding="utf-8")
        demo_prof.write_text(orig_demo + "# see docs/VALIDATION.md\n", encoding="utf-8")
        assert "REPO-L01" in {f.rule for f in check_repo(root)}, "REPO-L01 missed dangling docs/ ref"
        demo_prof.write_text(orig_demo + "# see ../../docs/exec-plans/active/plan.md\n", encoding="utf-8")
        assert "REPO-L01" in {f.rule for f in check_repo(root)}, "REPO-L01 missed relative dangling docs/ ref"
        # External URLs and explicit external-repo prefixes must NOT trigger REPO-L01
        demo_prof.write_text(
            orig_demo
            + "# upstream https://example.org/docs/guide.html and ott-rs docs/tv-client.md\n",
            encoding="utf-8",
        )
        assert "REPO-L01" not in {f.rule for f in check_repo(root)}, "REPO-L01 false-positived URL/external docs ref"
        demo_prof.write_text(orig_demo, encoding="utf-8")

        # 3. REPO-L02: >=3 commented-out Nix lines, chat prose, ~/agents/, unreachable profile, unreferenced module
        demo_prof.write_text(
            orig_demo
            + "# services.dead = {\n#   enable = true;\n#   port = 8080; # inline\n# };\n",
            encoding="utf-8",
        )
        assert "REPO-L02" in {f.rule for f in check_repo(root)}, "REPO-L02 missed dead commented Nix block"

        demo_prof.write_text(
            orig_demo + "# trial only, " + "see notes " + "in the reply\n", encoding="utf-8"
        )
        assert "REPO-L02" in {f.rule for f in check_repo(root)}, "REPO-L02 missed leftover chat prose"

        demo_prof.write_text(orig_demo + "# see " + "~" + "/agents/notes.md\n", encoding="utf-8")
        assert "REPO-L02" in {f.rule for f in check_repo(root)}, "REPO-L02 missed ~/agents/ path leak"
        demo_prof.write_text(orig_demo, encoding="utf-8")

        # Unreachable profile must fail REPO-L02 unless explicitly allowlisted in parked_profiles
        parked_prof = root / "profiles" / "nixos" / "parked.nix"
        parked_prof.write_text("{ services.orphanSvc.enable = true; }\n", encoding="utf-8")
        assert "REPO-L02" in {f.rule for f in check_repo(root)}, "REPO-L02 missed unreachable profile"

        # Module referenced ONLY by an unreachable profile must ALSO fail REPO-L02
        orphan_mod = root / "modules" / "nixos" / "orphan.nix"
        orphan_mod.write_text(
            '{ lib, ... }: { options.services.orphanSvc.enable = lib.mkEnableOption "orphan"; }\n',
            encoding="utf-8",
        )
        l02_paths = {f.path for f in check_repo(root) if f.rule == "REPO-L02"}
        assert "profiles/nixos/parked.nix" in l02_paths, f"expected parked.nix in {l02_paths}"
        assert "modules/nixos/orphan.nix" in l02_paths, f"expected orphan.nix in {l02_paths}"
        orphan_mod.unlink()

        # Allowlisting parked.nix in repo.layers.yaml parked_profiles permits it
        layers_p = root / "repo.layers.yaml"
        orig_layers = layers_p.read_text(encoding="utf-8")
        layers_p.write_text(
            orig_layers.replace("parked_profiles: []", "parked_profiles:\n  - profiles/nixos/parked.nix"),
            encoding="utf-8",
        )
        assert "REPO-L02" not in {f.rule for f in check_repo(root)}, "REPO-L02 should allow parked_profiles entry"
        layers_p.write_text(orig_layers, encoding="utf-8")
        parked_prof.unlink()

        # 4. REPO-L03: unwired pkgs/**/tests/ vs wired pkgs/**/tests/
        pkg_tests = root / "pkgs" / "demo" / "tests"
        pkg_tests.mkdir()
        (pkg_tests / "unit.test.ts").write_text("export {};\n", encoding="utf-8")
        assert "REPO-L03" in {f.rule for f in check_repo(root)}, "REPO-L03 missed unwired pkgs/demo/tests"
        pkg_def = root / "pkgs" / "demo" / "default.nix"
        orig_pkg = pkg_def.read_text(encoding="utf-8")
        pkg_def.write_text('{ pkgs }: pkgs.runCommand "t" {} "ls ./tests"\n', encoding="utf-8")
        assert "REPO-L03" not in {f.rule for f in check_repo(root)}, "REPO-L03 false-positived wired tests"
        pkg_def.write_text(orig_pkg, encoding="utf-8")
        (pkg_tests / "unit.test.ts").unlink()
        pkg_tests.rmdir()

        # 5. REPO-L04: generic-module isolation (both code and comments)
        mod_p = root / "modules" / "nixos" / "demo-svc.nix"
        orig_mod = mod_p.read_text(encoding="utf-8")
        for bad_line in (
            "# hosted on vaz.ovh\n",
            "# uses tailscaleAuth\n",
            "# stored in /persist/data\n",
            "# secret via agenix\n",
            "# benchmarked on pius\n",
            "# built on air\n",
        ):
            mod_p.write_text(orig_mod + bad_line, encoding="utf-8")
            assert "REPO-L04" in {f.rule for f in check_repo(root)}, f"REPO-L04 missed {bad_line!r}"
        mod_p.write_text(orig_mod + "# fair pair repair chair\n", encoding="utf-8")
        assert "REPO-L04" not in {f.rule for f in check_repo(root)}, "REPO-L04 false-positived on substring of air"
        mod_p.write_text(orig_mod, encoding="utf-8")

        # 6. REPO-L05: public-boundary scanner (PEM, AGE, API tokens, /nix/store/<32>-, URL credentials)
        claude_cfg = root / ".claude" / "settings.local.json"
        orig_claude = claude_cfg.read_text(encoding="utf-8")
        bad_payloads = (
            "-----BEGIN " + "OPENSSH PRIVATE KEY-----\n",
            "AGE-SECRET-" + "KEY-1" + "Q" * 58 + "\n",
            "ghp" + "_" + "A" * 36 + "\n",
            "gho" + "_" + "B" * 36 + "\n",
            "sk" + "-" + "C" * 32 + "\n",
            "xoxb" + "-" + "1234567890-abcdef123456\n",
            "AI" + "za" + "Sy" + "D" * 33 + "\n",
            "/nix/" + "store/" + "a" * 32 + "-ghostty-bin-1.3.1\n",
            "rtsp" + "://admin:" + "SecretCamPass" + "@192.168.1.11:554/stream\n",
            "https" + "://alice:" + "ProdToken99" + "@api.internal.corp/v1\n",
        )
        for payload in bad_payloads:
            claude_cfg.write_text(payload, encoding="utf-8")
            assert "REPO-L05" in {f.rule for f in check_repo(root)}, f"REPO-L05 missed {payload[:16]!r}"

        # Safe URL credential placeholders and local/dummy test hosts MUST be allowed
        safe_url_payloads = (
            "rtsp://admin:{FRIGATE_RTSP_PASSWORD}@192.168.1.11:554/stream\n",
            "postgres://app:${DB_PASS}@10.0.0.5:5432/db\n",
            "http://user:pass@127.0.0.1:8080/health\n",
            "http://test:test@localhost:5432/db\n",
            "https://alice:dummy@service.example.com/api\n",
            "https://alice:dummy@backend.invalid/api\n",
            "https://alice:dummy@stub.test/api\n",
        )
        for safe_payload in safe_url_payloads:
            claude_cfg.write_text(safe_payload, encoding="utf-8")
            assert "REPO-L05" not in {f.rule for f in check_repo(root)}, (
                f"REPO-L05 false-positived safe URL {safe_payload!r}"
            )
        claude_cfg.write_text(orig_claude, encoding="utf-8")

        # Dummy user:pass inside checks/ allowed, real credentials inside checks/ rejected
        chk_file = root / "checks" / "url-test.nix"
        chk_file.write_text('{ u = "http://user:pass@10.0.0.9:8080/"; }\n', encoding="utf-8")
        assert "REPO-L05" not in {f.rule for f in check_repo(root)}, "REPO-L05 should allow user:pass in checks/"
        chk_file.write_text(
            '{ u = "' + "http" + "://admin:" + "RealSecret" + '@10.0.0.9:8080/"; }\n',
            encoding="utf-8",
        )
        assert "REPO-L05" in {f.rule for f in check_repo(root)}, "REPO-L05 missed real cred in checks/"
        chk_file.unlink()

        # *.age files must be skipped
        age_p = root / "secret.age"
        age_p.write_text("AGE-SECRET-" + "KEY-1" + "Q" * 58 + "\n", encoding="utf-8")
        assert "REPO-L05" not in {f.rule for f in check_repo(root)}, "REPO-L05 must skip *.age files"
        age_p.unlink()

        # 7. REPO-L06: Python syntax error + expanded shellcheck + ruff + --strict missing tools
        bad_py = root / "scripts" / "broken.py"
        bad_py.write_text("def broken(:\n    pass\n", encoding="utf-8")
        assert "REPO-L06" in {f.rule for f in check_repo(root)}, "REPO-L06 missed Python SyntaxError"
        bad_py.unlink()

        if shutil.which("ruff") is not None:
            unused_py = root / "scripts" / "unused_imp.py"
            unused_py.write_text("import os\n", encoding="utf-8")
            assert "REPO-L06" in {f.rule for f in check_repo(root)}, "REPO-L06 missed ruff F401"
            unused_py.unlink()

            # tools/tiberius-infer/ is excluded from root ruff check
            ti_dir = root / "tools" / "tiberius-infer"
            ti_dir.mkdir(parents=True, exist_ok=True)
            ti_py = ti_dir / "ignored_lint.py"
            ti_py.write_text("import os\n", encoding="utf-8")
            assert "REPO-L06" not in {f.rule for f in check_repo(root)}, (
                "REPO-L06 must exclude tools/tiberius-infer/ from root ruff check"
            )
            ti_py.unlink()

        if shutil.which("shellcheck") is not None:
            tools_dir = root / "tools"
            tools_dir.mkdir(parents=True, exist_ok=True)
            bad_sh = tools_dir / "bad.sh"
            bad_sh.write_text("#!/usr/bin/env bash\nunused_var=1\n", encoding="utf-8")
            assert "REPO-L06" in {f.rule for f in check_repo(root)}, "REPO-L06 missed tools/*.sh shellcheck"
            bad_sh.unlink()

        orig_path = os.environ.get("PATH", "")
        try:
            os.environ["PATH"] = ""
            assert "REPO-L06" not in {
                f.rule for f in check_repo(root, strict=False)
            }, "non-strict mode must skip missing shellcheck/ruff"
            l06_msgs = [f.message for f in check_repo(root, strict=True) if f.rule == "REPO-L06"]
            assert any("shellcheck" in m for m in l06_msgs), f"--strict missed shellcheck: {l06_msgs}"
            assert any("ruff" in m for m in l06_msgs), f"--strict missed ruff: {l06_msgs}"
        finally:
            os.environ["PATH"] = orig_path

        # 8. REPO-L07: open-webui loopback guard, devShells dix, GOAL.md/FRONTIER.jsonl, executable scripts, justfile
        ow_p = root / "profiles" / "nixos" / "open-webui.nix"
        orig_ow = ow_p.read_text(encoding="utf-8")
        ow_p.write_text('{\n  services.open-webui.environment.WEBUI_AUTH = "False";\n}\n', encoding="utf-8")
        assert "REPO-L07" in {f.rule for f in check_repo(root)}, "REPO-L07 missed open-webui loopback guard"
        ow_p.write_text(orig_ow, encoding="utf-8")

        fl_p = root / "flake.nix"
        orig_fl = fl_p.read_text(encoding="utf-8")
        fl_p.write_text(orig_fl.replace("dix", "hello"), encoding="utf-8")
        assert "REPO-L07" in {f.rule for f in check_repo(root)}, "REPO-L07 missed missing dix in devShells"
        fl_p.write_text(orig_fl, encoding="utf-8")

        goal_p = root / "GOAL.md"
        orig_goal = goal_p.read_text(encoding="utf-8")
        goal_p.unlink()
        assert "REPO-L07" in {f.rule for f in check_repo(root)}, "REPO-L07 missed missing GOAL.md"
        goal_p.write_text(orig_goal, encoding="utf-8")

        inbox_p = root / "scripts" / "fleet_inbox.py"
        inbox_p.chmod(0o644)
        assert "REPO-L07" in {f.rule for f in check_repo(root)}, "REPO-L07 missed non-executable fleet_inbox.py"
        _make_executable(inbox_p)

    print("repo_check self-test PASSED (REPO-L01..REPO-L07 + Nix lexer + reachability + URL creds + --strict)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Paradigm-swarms operational harness & static checker for nixos repo"
    )
    ap.add_argument(
        "--root",
        default=str(Path(__file__).resolve().parent.parent),
        help="Repository root (works in git checkout or Nix store source copy)",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Fail if optional external linters such as shellcheck or ruff are missing from PATH",
    )
    ap.add_argument("--json", action="store_true", help="Emit findings as JSON")
    ap.add_argument("--self-test", action="store_true", help="Run built-in Nix lexer and rule self-tests")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    findings = check_repo(Path(args.root), strict=args.strict)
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
            print("repo_check: PASS (0 findings across REPO-L01..REPO-L07)")
        else:
            for f in findings:
                print(f.format(), file=sys.stderr)
            by_rule: dict[str, int] = {}
            for f in findings:
                by_rule[f.rule] = by_rule.get(f.rule, 0) + 1
            summary = ", ".join(f"{k}={v}" for k, v in sorted(by_rule.items()))
            print(f"repo_check: FAIL ({len(findings)} findings: {summary})", file=sys.stderr)

    return 0 if not findings else 1


if __name__ == "__main__":
    raise SystemExit(main())
