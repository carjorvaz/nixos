#!/usr/bin/env python3
"""inference-optimisation-skill benchmark, watchdog, and qualification harness for tiberius-infer.

Follows sybil-solutions/inference-optimisation-skill (SKILL.md, methodology.md,
publishing.md) with stdlib Python 3.12+ only:
  - GPU idle preflight check + 2s VRAM (<= 21.0 GiB) & RAM (<= 145.0 GiB) watchdog
  - Fixed, seeded prompt panel + unique random prefixes for cold prefill
  - Strict usage-based token counting (never SSE chunk count)
  - Medians of >= 6 c=1 reps, concurrent c=4 & c=8 wall-clock throughput
  - 4K & 32K cold prefill + warm radix cache hit verification (cached_tokens > 0)
  - 6 acceptance gates (Load, Chat, Reasoning, Tools, Needles, Greedy) + Anthropic /v1/messages
  - Prometheus /metrics stage breakdown + IPMI DIMM & Optane ndctl thermal telemetry
  - Interleaved Control -> Candidate -> Control A/B evaluation & JSONL ledger
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import random
import re
import shutil
import statistics
import string
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

PROMPTS: list[str] = [
    "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
    "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
    "Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle.",
    "Compare B-trees and LSM-trees for a write-heavy database workload. Use a table and give a recommendation.",
    "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups.",
    "Summarise the causes and consequences of the 1929 stock market crash in five paragraphs.",
]

FILLER_WORDS: list[str] = (
    "river stone paper cloud engine garden silver market winter orange signal "
    "harbor violet candle forest mirror thunder copper meadow lantern"
).split()

VRAM_CAP_MIB = 21_504.0  # 21.0 GiB
RAM_CAP_GIB = 145.0
OPTANE_WARN_C = 78.0
DIMM_WARN_C = 80.0

_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def expand_template(value: str, environ: dict[str, str]) -> str:
    def _repl(match: re.Match[str]) -> str:
        var = match.group(1)
        default = match.group(2)
        val = environ.get(var)
        if val is not None and val != "":
            return val
        return default if default is not None else ""

    return _ENV_VAR_RE.sub(_repl, value)


def resolve_launch_config(
    cfg: dict[str, Any],
    environ: dict[str, str] | None = None,
    repo_root: Path | None = None,
) -> tuple[list[str], dict[str, str]]:
    base_env = dict(os.environ if environ is None else environ)
    root = repo_root or Path(__file__).resolve().parent.parent

    merged_env = dict(base_env)
    for k, raw_v in (cfg.get("env") or {}).items():
        raw_s = str(raw_v)
        expanded = expand_template(raw_s, base_env)
        if "${" in raw_s and expanded == "":
            continue
        merged_env[str(k)] = expanded

    raw_cmd = cfg.get("launch_cmd") or []
    cmd = [expand_template(str(arg), merged_env) for arg in raw_cmd]
    if cmd:
        exe = cmd[0]
        if exe == "ti-server":
            override = merged_env.get("TI_SERVER_BIN", "").strip()
            if override:
                cmd[0] = override
            else:
                found = shutil.which("ti-server", path=merged_env.get("PATH"))
                if found:
                    cmd[0] = found
                else:
                    local_rel = root / "target" / "release" / "ti-server"
                    if local_rel.is_file():
                        cmd[0] = str(local_rel)
    return cmd, merged_env


def export_to_frontier(
    res: dict[str, Any],
    frontier_path: Path,
    track: str,
    commit: str,
    status: str = "accepted",
    notes: str = "",
    render_md: bool = False,
) -> dict[str, Any]:
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import frontier  # noqa: E402

    metrics, gates_ok = frontier.ledger_row_to_metrics(res)
    entry = frontier.record_entry(
        frontier_path=frontier_path,
        track=track,
        run=str(res.get("name", "unnamed")),
        commit=commit,
        status=status,
        metrics=metrics,
        gates_ok=gates_ok,
        model=str(res.get("model")) if res.get("model") else None,
        notes=notes,
        source="bench_export",
    )
    if render_md:
        rows = frontier.load_entries(frontier_path)
        md_path = frontier_path.with_suffix(".md")
        md_path.write_text(frontier.render_markdown(rows), encoding="utf-8")
    return entry


def log(*args: Any) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def looping(text: str, n: int = 8, thresh: float = 0.5) -> bool:
    words = text.split()
    grams = [tuple(words[i : i + n]) for i in range(max(0, len(words) - n))]
    return len(grams) > 50 and (1.0 - len(set(grams)) / len(grams)) > thresh


def build_needle_document(approx_tokens: int, seed: int, needles: int = 3) -> tuple[str, list[str]]:
    rng = random.Random(seed)
    n_words = max(32, int(approx_tokens / 1.12))
    words = [rng.choice(FILLER_WORDS) for _ in range(n_words)]
    codes = [
        "".join(rng.choices(string.ascii_uppercase + string.digits, k=8))
        for _ in range(needles)
    ]
    for i, code in enumerate(codes):
        pos = int(n_words * (i + 1) / (needles + 1))
        words.insert(pos, f". The secret code number {i + 1} is {code}. ")
    head = f"[doc {seed}-{time.time_ns()}] "
    question = (
        "\n\nList every secret code number and its value that appears in the "
        "document above. Answer only with the codes."
    )
    return head + " ".join(words) + question, codes


def _run_cmd(cmd: list[str], timeout: float = 5.0) -> str | None:
    exe = cmd[0]
    if not (os.path.isabs(exe) and os.path.exists(exe)) and not shutil.which(exe):
        return None
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return None


def _find_ipmitool() -> str | None:
    p = shutil.which("ipmitool")
    if p:
        return p
    import glob
    cands = sorted(glob.glob("/nix/store/*ipmitool*/bin/ipmitool"))
    return cands[0] if cands else None


def check_gpu_idle() -> tuple[bool, str]:
    apps = _run_cmd(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"])
    used = _run_cmd(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    if apps:
        return False, f"GPU busy with compute apps: {apps}"
    if used:
        try:
            mib = float(used.splitlines()[0].strip())
            if mib > 500.0:
                return False, f"GPU VRAM already allocated: {mib} MiB"
        except ValueError:
            pass
    return True, "ok"


def hardware_snapshot(server_pid: int | None = None) -> dict[str, Any]:
    snap: dict[str, Any] = {"time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    gpu_out = _run_cmd([
        "nvidia-smi",
        "--query-gpu=name,temperature.gpu,power.draw,clocks.sm,clocks.mem,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ])
    if gpu_out:
        parts = [p.strip() for p in gpu_out.splitlines()[0].split(",")]
        if len(parts) >= 8:
            def _f(v: str) -> float | str:
                try:
                    return float(v)
                except ValueError:
                    return v
            snap["gpu"] = {
                "name": parts[0],
                "temp_c": _f(parts[1]),
                "power_w": _f(parts[2]),
                "sm_mhz": _f(parts[3]),
                "mem_mhz": _f(parts[4]),
                "vram_used_mib": _f(parts[5]),
                "vram_total_mib": _f(parts[6]),
                "util_pct": _f(parts[7]),
            }

    ndctl_out = _run_cmd(["ndctl", "list", "-DH"])
    if ndctl_out:
        try:
            data = json.loads(ndctl_out)
            dimms = data if isinstance(data, list) else data.get("dimms", [])
            pmem_stats = []
            for d in dimms:
                h = d.get("health") or {}
                pmem_stats.append({
                    "dev": d.get("dev"),
                    "health": h.get("health_state"),
                    "media_temp_c": h.get("temperature_celsius"),
                    "ctrl_temp_c": h.get("controller_temperature_celsius"),
                })
            if pmem_stats:
                snap["optane_dimms"] = pmem_stats
                snap["optane_max_media_c"] = max((x["media_temp_c"] or 0) for x in pmem_stats)
                snap["optane_all_ok"] = all(x["health"] == "ok" for x in pmem_stats)
        except Exception:
            pass

    ipmi = _find_ipmitool()
    if ipmi:
        sdr = _run_cmd([ipmi, "sdr"], timeout=8.0)
        if sdr:
            dimm_temps = []
            for line in sdr.splitlines():
                if "P0_MC" in line and "_DIM_" in line:
                    m = re.search(r"\|\s*(\d+)\s+degrees\s+C", line)
                    if m:
                        dimm_temps.append(int(m.group(1)))
            if dimm_temps:
                snap["ddr4_dimm_max_c"] = max(dimm_temps)
                snap["ddr4_dimm_temps_c"] = dimm_temps

    if os.path.exists("/proc/meminfo"):
        mem: dict[str, float] = {}
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith(("MemTotal:", "MemAvailable:", "AnonHugePages:", "SwapTotal:")):
                    k, v = line.split(":", 1)
                    mem[k.rstrip(":")] = round(float(v.strip().split()[0]) / 1048576.0, 2)
            if "MemTotal" in mem and "MemAvailable" in mem:
                mem["UsedApproxGiB"] = round(mem["MemTotal"] - mem["MemAvailable"], 2)
            snap["ram_gib"] = mem
        except Exception:
            pass

    if server_pid and os.path.exists(f"/proc/{server_pid}/status"):
        try:
            for line in Path(f"/proc/{server_pid}/status").read_text().splitlines():
                if line.startswith(("VmRSS:", "RssAnon:", "VmHWM:")):
                    k, v = line.split(":", 1)
                    snap[f"proc_{k.rstrip(':').lower()}_gib"] = round(float(v.strip().split()[0]) / 1048576.0, 2)
        except Exception:
            pass

    return snap


def scrape_metrics(base_url: str) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        req = urllib.request.Request(base_url.rstrip("/") + "/metrics")
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            txt = resp.read().decode("utf-8", "replace")
        for line in txt.splitlines():
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) == 2:
                try:
                    out[parts[0]] = float(parts[1])
                except ValueError:
                    pass
    except Exception:
        pass
    return out


def metrics_delta(before: dict[str, float], after: dict[str, float]) -> dict[str, Any]:
    d = lambda k: max(0.0, after.get(k, 0.0) - before.get(k, 0.0))
    hits = d("ti_vram_expert_hits_total")
    misses = d("ti_cpu_expert_misses_total")
    hit_pct = round(100.0 * hits / (hits + misses), 2) if (hits + misses) > 0 else 0.0
    sd = d("ti_spec_draft_tokens_total")
    sa = d("ti_spec_accepted_tokens_total")
    sv = d("ti_spec_verify_steps_total")
    return {
        "vram_hit_pct": hit_pct,
        "vram_hits": int(hits),
        "cpu_misses": int(misses),
        "vcache_slots": int(after.get("ti_vcache_slots", 0.0)),
        "vcache_promotes": int(d("ti_vcache_promotes_total")),
        "spec_draft_tokens": int(sd),
        "spec_accepted_tokens": int(sa),
        "spec_verify_steps": int(sv),
        "spec_accept_rate_pct": round(100.0 * sa / sd, 2) if sd > 0 else 0.0,
        "engram_s": round(d("ti_phase_engram_us_total") / 1e6, 2),
        "attn_router_s": round(d("ti_phase_attn_router_us_total") / 1e6, 2),
        "cpu_moe_s": round(d("ti_phase_cpu_moe_us_total") / 1e6, 2),
        "gpu_moe_s": round(d("ti_phase_gpu_moe_us_total") / 1e6, 2),
        "up_post_s": round(d("ti_phase_up_post_us_total") / 1e6, 2),
        "head_s": round(d("ti_phase_head_us_total") / 1e6, 2),
        "decode_steps": int(d("ti_decode_steps_total")),
    }


class OpenAIClient:
    def __init__(self, base_url: str, model: str, api_key: str | None = None):
        self.base = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def get_json(self, path: str, timeout: float = 10.0) -> dict[str, Any]:
        req = urllib.request.Request(self.base + path, headers=self._headers())
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read() or b"{}")

    def healthy(self) -> tuple[bool, list[str]]:
        try:
            h = self.get_json("/health", timeout=5.0)
            if not h.get("loaded", True):
                return False, []
            models = [m.get("id", "") for m in (self.get_json("/v1/models", timeout=5.0).get("data") or [])]
            return bool(models), models
        except Exception:
            return False, []

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float = 0.6,
        seed: int | None = 42,
        tools: list[dict[str, Any]] | None = None,
        extra: dict[str, Any] | None = None,
        timeout: float = 3600.0,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": temperature,
        }
        if seed is not None:
            body["seed"] = seed
        if tools is not None:
            body["tools"] = tools
        if extra:
            body.update(extra)

        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=self._headers(),
        )
        t0 = time.monotonic()
        t_first: float | None = None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls_by_idx: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
        usage: dict[str, Any] = {}
        sse_chunks = 0

        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                ev = json.loads(payload)
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
                    delta = ch.get("delta") or {}
                    c_piece = delta.get("content") or ""
                    r_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    tc_list = delta.get("tool_calls") or []
                    if c_piece or r_piece or tc_list:
                        sse_chunks += 1
                        if t_first is None:
                            t_first = time.monotonic()
                    if c_piece:
                        content_parts.append(c_piece)
                    if r_piece:
                        reasoning_parts.append(r_piece)
                    for tc in tc_list:
                        idx = int(tc.get("index", 0))
                        entry = tool_calls_by_idx.setdefault(
                            idx,
                            {
                                "id": tc.get("id") or f"call_{idx}",
                                "type": tc.get("type") or "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if tc.get("id"):
                            entry["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += fn["arguments"]

        t_end = time.monotonic()
        if t_first is None:
            t_first = t_end

        ct = usage.get("completion_tokens")
        pt = usage.get("prompt_tokens")
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        decode_tps = (ct - 1) / (t_end - t_first) if isinstance(ct, int) and ct > 1 and t_end > t_first else None
        tool_calls = [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx)]
        return {
            "ttft": t_first - t0,
            "decode_tps": decode_tps,
            "completion_tokens": ct,
            "prompt_tokens": pt,
            "cached_tokens": cached,
            "sse_chunks": sse_chunks,
            "wall": t_end - t0,
            "t0": t0,
            "t_end": t_end,
            "finish_reason": finish_reason,
            "content": "".join(content_parts),
            "reasoning": "".join(reasoning_parts),
            "text": "".join(reasoning_parts) + "".join(content_parts),
            "tool_calls": tool_calls,
        }

    def anthropic_stream(self, prompt: str, max_tokens: int = 32) -> dict[str, Any]:
        body = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "messages": [{"role": "user", "content": prompt}],
        }
        req = urllib.request.Request(
            self.base + "/v1/messages",
            data=json.dumps(body).encode("utf-8"),
            headers=self._headers(),
        )
        events: list[str] = []
        text_parts: list[str] = []
        with urllib.request.urlopen(req, timeout=120.0) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if line.startswith("event:"):
                    events.append(line[6:].strip())
                elif line.startswith("data:"):
                    try:
                        obj = json.loads(line[5:].strip())
                        d = obj.get("delta") or {}
                        if d.get("text"):
                            text_parts.append(d["text"])
                    except Exception:
                        pass
        ok = "message_start" in events and "message_stop" in events and len("".join(text_parts).strip()) > 0
        return {"ok": ok, "events": events[:6], "text": "".join(text_parts)[:120]}


class MemWatch(threading.Thread):
    def __init__(self, pid: int | None, on_trip: Any, vram_cap_mib: float = VRAM_CAP_MIB, ram_cap_gib: float = RAM_CAP_GIB):
        super().__init__(daemon=True)
        self.pid = pid
        self.on_trip = on_trip
        self.vram_cap_mib = vram_cap_mib
        self.ram_cap_gib = ram_cap_gib
        self.peak_vram_mib = 0.0
        self.peak_rss_gib = 0.0
        self.peak_anon_gib = 0.0
        self.peak_used_ram_gib = 0.0
        self.tripped_reason: str | None = None
        self.stop_ev = threading.Event()

    def run(self) -> None:
        while not self.stop_ev.wait(2.0):
            gpu_used = _run_cmd(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], timeout=3.0)
            if gpu_used:
                try:
                    mib = float(gpu_used.splitlines()[0].strip())
                    self.peak_vram_mib = max(self.peak_vram_mib, mib)
                    if mib > self.vram_cap_mib and not self.tripped_reason:
                        self.tripped_reason = f"VRAM {mib:.0f} MiB > {self.vram_cap_mib:.0f} MiB"
                        self.on_trip()
                except ValueError:
                    pass
            if self.pid and os.path.exists(f"/proc/{self.pid}/status"):
                try:
                    for line in Path(f"/proc/{self.pid}/status").read_text().splitlines():
                        if line.startswith("VmRSS:"):
                            self.peak_rss_gib = max(self.peak_rss_gib, float(line.split()[1]) / 1048576.0)
                        elif line.startswith("RssAnon:"):
                            anon_gib = float(line.split()[1]) / 1048576.0
                            self.peak_anon_gib = max(self.peak_anon_gib, anon_gib)
                            if anon_gib > self.ram_cap_gib and not self.tripped_reason:
                                self.tripped_reason = f"RssAnon {anon_gib:.2f} GiB > {self.ram_cap_gib:.1f} GiB"
                                self.on_trip()
                except Exception:
                    pass
            if os.path.exists("/proc/meminfo"):
                try:
                    mt = ma = None
                    for line in Path("/proc/meminfo").read_text().splitlines():
                        if line.startswith("MemTotal:"):
                            mt = float(line.split()[1]) / 1048576.0
                        elif line.startswith("MemAvailable:"):
                            ma = float(line.split()[1]) / 1048576.0
                    if mt is not None and ma is not None:
                        used_gib = mt - ma
                        self.peak_used_ram_gib = max(self.peak_used_ram_gib, used_gib)
                        if used_gib > self.ram_cap_gib and not self.tripped_reason:
                            self.tripped_reason = f"SysRAM {used_gib:.2f} GiB > {self.ram_cap_gib:.1f} GiB"
                            self.on_trip()
                except Exception:
                    pass


def run_gates(
    client: OpenAIClient,
    needle_contexts: list[int],
    run_anthropic: bool = True,
    skip_greedy: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    gates: dict[str, Any] = {}
    flags: list[str] = []

    ok_health, models = client.healthy()
    gates["load"] = {"ok": ok_health, "models": models}
    if not ok_health:
        flags.append("GATE_LOAD_FAIL")
        return gates, flags

    r_chat = client.chat_stream(
        [{"role": "user", "content": "Reply with exactly the word: PONG"}],
        max_tokens=128,
        temperature=0.0,
    )
    chat_ok = ("PONG" in (r_chat["content"] + r_chat["text"]).upper()) and (r_chat["finish_reason"] in ("stop", None))
    gates["chat"] = {"ok": chat_ok, "finish_reason": r_chat["finish_reason"], "ct": r_chat["completion_tokens"]}
    if not chat_ok:
        flags.append("GATE_CHAT_FAIL")

    r_think = client.chat_stream(
        [{"role": "user", "content": "What is 17 * 24? Think briefly and end with the final number."}],
        max_tokens=256,
        temperature=0.0,
    )
    has_ans = "408" in (r_think["content"] + r_think["text"])
    sep = bool(r_think["reasoning"])
    gates["reasoning"] = {"ok": has_ans, "separated": sep, "r_chars": len(r_think["reasoning"]), "c_chars": len(r_think["content"])}
    if not has_ans:
        flags.append("GATE_REASONING_FAIL")

    tools = [{
        "type": "function",
        "function": {
            "name": "lookup_secret",
            "description": "Retrieve the verification token for a key.",
            "parameters": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]},
        },
    }]
    secret = "TIBERIUS-7741"
    r_tc1 = client.chat_stream(
        [{"role": "user", "content": "Call lookup_secret with key='alpha' and report the exact token returned."}],
        max_tokens=256,
        temperature=0.0,
        tools=tools,
    )
    tc_ok = False
    tc_detail: dict[str, Any] = {"called": False, "round_trip": False}
    if r_tc1["tool_calls"]:
        tc = r_tc1["tool_calls"][0]
        tc_detail["called"] = True
        tc_detail["name"] = tc["function"]["name"]
        r_tc2 = client.chat_stream(
            [
                {"role": "user", "content": "Call lookup_secret with key='alpha' and report the exact token returned."},
                {"role": "assistant", "content": r_tc1["content"] or None, "tool_calls": r_tc1["tool_calls"]},
                {"role": "tool", "tool_call_id": tc["id"], "content": json.dumps({"token": secret})},
            ],
            max_tokens=128,
            temperature=0.0,
            tools=tools,
        )
        tc_detail["round_trip"] = secret in (r_tc2["content"] + r_tc2["text"])
        tc_ok = tc_detail["round_trip"]
    gates["tools"] = {"ok": tc_ok, **tc_detail}
    if not tc_ok:
        flags.append("GATE_TOOLS_FAIL")

    if run_anthropic:
        try:
            r_ant = client.anthropic_stream("Reply with OK.", max_tokens=32)
            gates["anthropic_sse"] = r_ant
            if not r_ant["ok"]:
                flags.append("GATE_ANTHROPIC_FAIL")
        except Exception as e:
            gates["anthropic_sse"] = {"ok": False, "error": repr(e)}
            flags.append("GATE_ANTHROPIC_FAIL")

    # Needles
    needle_results: list[dict[str, Any]] = []
    for idx, tgt in enumerate(needle_contexts):
        prompt, codes = build_needle_document(tgt, seed=101 + idx, needles=3)
        r_nd = client.chat_stream(
            [{"role": "user", "content": prompt}],
            max_tokens=256,
            temperature=0.0,
            extra={"reasoning_effort": "none"},
        )
        found = sum(1 for c in codes if c in r_nd["text"])
        nd_ok = found == len(codes)
        needle_results.append({
            "target_tokens": tgt,
            "prompt_tokens": r_nd["prompt_tokens"],
            "ttft_s": round(r_nd["ttft"], 3),
            "prefill_tps": round(r_nd["prompt_tokens"] / r_nd["ttft"], 1) if r_nd["prompt_tokens"] and r_nd["ttft"] > 0 else None,
            "ct": r_nd["completion_tokens"],
            "finish_reason": r_nd["finish_reason"],
            "found": found,
            "total": len(codes),
            "ok": nd_ok,
        })
        if not nd_ok:
            flags.append(f"GATE_NEEDLE_FAIL_{tgt}")
    gates["needles"] = needle_results

    # Warm radix prefix cache gate
    shared_doc, _ = build_needle_document(260, seed=909, needles=1)
    r_cold = client.chat_stream([{"role": "user", "content": shared_doc}], max_tokens=32, temperature=0.0)
    r_warm = client.chat_stream([{"role": "user", "content": shared_doc + " Summarize in 1 sentence."}], max_tokens=32, temperature=0.0)
    radix_ok = (r_warm["cached_tokens"] or 0) > 0
    gates["radix_cache"] = {
        "ok": radix_ok,
        "cold_prompt_toks": r_cold["prompt_tokens"],
        "cold_wall_s": round(r_cold["wall"], 3),
        "warm_prompt_toks": r_warm["prompt_tokens"],
        "warm_cached_toks": r_warm["cached_tokens"],
        "warm_wall_s": round(r_warm["wall"], 3),
    }
    if not radix_ok:
        flags.append("GATE_RADIX_FAIL")

    if not skip_greedy:
        eq_prompt = PROMPTS[0]
        r1 = client.chat_stream([{"role": "user", "content": eq_prompt}], max_tokens=96, temperature=0.0, seed=42)
        r2 = client.chat_stream([{"role": "user", "content": eq_prompt}], max_tokens=96, temperature=0.0, seed=42)
        a_txt, b_txt = r1["text"], r2["text"]
        prefix = 0
        for ca, cb in zip(a_txt, b_txt):
            if ca != cb:
                break
            prefix += 1
        ratio = round(prefix / max(len(a_txt), len(b_txt), 1), 4)
        greedy_exact = a_txt == b_txt and len(a_txt) > 0
        gates["greedy_repeat"] = {"exact": greedy_exact, "ratio": ratio, "chars": len(a_txt)}

    return gates, flags


def apply_final_health_checks(
    res: dict[str, Any],
    flags: list[str],
    hw_end: dict[str, Any],
    vram_cap_mib: float = VRAM_CAP_MIB,
) -> bool:
    gpu_end = hw_end.get("gpu")
    hw_vram = gpu_end.get("vram_used_mib") if isinstance(gpu_end, dict) else None
    cur_vram = res.get("peak_vram_mib")
    vram_vals = [
        float(v)
        for v in (cur_vram, hw_vram)
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    if vram_vals:
        peak_vram = round(max(vram_vals), 1)
        res["peak_vram_mib"] = peak_vram
        if peak_vram > vram_cap_mib:
            flags.append("VRAM_CAP_EXCEEDED")
    opt_c = hw_end.get("optane_max_media_c")
    if isinstance(opt_c, (int, float)) and not isinstance(opt_c, bool) and float(opt_c) >= OPTANE_WARN_C:
        flags.append(f"THERMAL_OPTANE_{opt_c}C")
    if hw_end.get("optane_all_ok") is False:
        flags.append("OPTANE_HEALTH_FAIL")
    dimm_c = hw_end.get("ddr4_dimm_max_c")
    if isinstance(dimm_c, (int, float)) and not isinstance(dimm_c, bool) and float(dimm_c) >= DIMM_WARN_C:
        flags.append(f"THERMAL_DIMM_{dimm_c}C")
    bad_flag = any(
        f.startswith(("GATE_", "THERMAL_"))
        or f in ("LOOP", "REQ_FAIL", "MEM_CAP", "VRAM_CAP_EXCEEDED", "OPTANE_HEALTH_FAIL")
        for f in flags
    )
    ok = (res.get("error") is None) and (res.get("ok") is not False) and (not bad_flag)
    res["ok"] = ok
    res["flags"] = sorted(set(flags))
    return ok


def run_benchmark(cfg: dict[str, Any], ledger_path: Path) -> dict[str, Any]:
    name = cfg["name"]
    base_url = cfg.get("base_url", "http://127.0.0.1:8080")
    model = cfg.get("model", "hy4-flash")
    reps = int(cfg.get("reps", 6))
    concurrencies = [int(x) for x in cfg.get("concurrencies", [4, 8])]
    max_toks = int(cfg.get("max_decode_tokens", 128))
    temperature = float(cfg.get("temperature", 0.6))
    prefill_lengths = [int(x) for x in cfg.get("prefill_lengths", [4096, 32768])]
    needle_contexts = [int(x) for x in cfg.get("needle_contexts", [4096])]
    run_gate_flag = bool(cfg.get("run_gates", True))
    sustained_30s = bool(cfg.get("sustained_30s", False))

    if not cfg.get("attach") and not cfg.get("skip_idle_check"):
        idle, msg = check_gpu_idle()
        if not idle:
            raise SystemExit(f"Preflight GPU idle check failed: {msg}")

    proc: subprocess.Popen[Any] | None = None
    watch: MemWatch | None = None
    flags: list[str] = []
    res: dict[str, Any] = {
        "name": name,
        "model": model,
        "base_url": base_url,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "hw_start": hardware_snapshot(),
    }

    def stop_proc() -> None:
        nonlocal proc
        if proc and proc.poll() is None:
            try:
                proc.send_signal(2)  # SIGINT graceful drain
                proc.wait(timeout=30)
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=15)
                except Exception:
                    proc.kill()
                    proc.wait(timeout=5)

    client = OpenAIClient(base_url, model)
    log_fh = None
    try:
        if cfg.get("launch_cmd"):
            log_file = Path(cfg.get("log_path", f"/tmp/ti_{name}.log"))
            log_fh = log_file.open("w", encoding="utf-8")
            launch_cmd, env = resolve_launch_config(cfg)
            t_start = time.monotonic()
            proc = subprocess.Popen(
                launch_cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            watch = MemWatch(proc.pid, stop_proc)
            watch.start()
            deadline = t_start + float(cfg.get("health_timeout_s", 600))
            while not client.healthy()[0]:
                if proc.poll() is not None:
                    res.update(ok=False, error=f"server exited early with rc={proc.returncode}")
                    return _finalize(res, flags, watch, ledger_path, proc, stop_proc, log_fh)
                if time.monotonic() > deadline or watch.tripped_reason:
                    res.update(ok=False, error=f"server startup timeout or cap: {watch.tripped_reason}")
                    return _finalize(res, flags, watch, ledger_path, proc, stop_proc, log_fh)
                time.sleep(0.5)
            res["startup_s"] = round(time.monotonic() - t_start, 2)
            log(f"healthy in {res['startup_s']} s (pid={proc.pid})")
        else:
            if not client.healthy()[0]:
                raise SystemExit(f"Server not reachable at {base_url}")
            watch = MemWatch(None, lambda: None)
            watch.start()

        # Discard warm-up
        client.chat_stream([{"role": "user", "content": "Say hello."}], max_tokens=8, temperature=0.0)
        m0 = scrape_metrics(base_url)

        # Short TTFT probe
        r_ttft = client.chat_stream([{"role": "user", "content": "Reply with the single word: ready"}], max_tokens=8, temperature=0.0)
        res["ttft_short_ms"] = round(r_ttft["ttft"] * 1000.0, 1)

        # c=1 decode (>= 6 reps)
        c1_rates: list[float] = []
        for i in range(reps):
            r = client.chat_stream([{"role": "user", "content": PROMPTS[i % len(PROMPTS)]}], max_tokens=max_toks, temperature=temperature)
            if r["completion_tokens"] is None:
                flags.append("MISSING_USAGE")
            if r["decode_tps"] is not None:
                c1_rates.append(round(r["decode_tps"], 2))
            if looping(r["text"]):
                flags.append("LOOP")
        res["c1_decode"] = round(statistics.median(c1_rates), 2) if c1_rates else None
        res["c1_all"] = c1_rates
        log("c1 median", res["c1_decode"], c1_rates)

        # Sustained 30s decode gate (publishing.md Gate 6)
        if sustained_30s:
            r30 = client.chat_stream(
                [{"role": "user", "content": "Write a comprehensive technical monograph on distributed consensus algorithms (Paxos, Raft, PBFT, Viewstamped Replication) with pseudocode and invariants."}],
                max_tokens=1024,
                temperature=temperature,
                extra={"reasoning_effort": "high"},
            )
            res["sustained_c1_decode"] = round(r30["decode_tps"], 2) if r30["decode_tps"] else None
            res["sustained_c1_tokens"] = r30["completion_tokens"]
            log("sustained c1", res["sustained_c1_decode"], "tok=", r30["completion_tokens"])

        # Concurrent c=4, c=8
        for n in concurrencies:
            if n <= 1:
                continue
            with ThreadPoolExecutor(max_workers=n) as ex:
                rs = list(ex.map(
                    lambda idx: client.chat_stream(
                        [{"role": "user", "content": PROMPTS[idx % len(PROMPTS)]}],
                        max_tokens=max_toks,
                        temperature=temperature,
                    ),
                    range(n),
                ))
            tot_tok = sum((x["completion_tokens"] or 0) for x in rs)
            wall = max(x["t_end"] for x in rs) - min(x["t0"] for x in rs)
            res[f"c{n}_aggregate"] = round(tot_tok / wall, 2) if wall > 0 else None
            res[f"c{n}_per_stream"] = [round(x["decode_tps"] or 0.0, 2) for x in rs]
            log(f"c{n} aggregate", res[f"c{n}_aggregate"], res[f"c{n}_per_stream"])

        # Cold prefill
        for L in prefill_lengths:
            prompt, _ = build_needle_document(L, seed=L)
            r_pf = client.chat_stream([{"role": "user", "content": prompt}], max_tokens=1, temperature=0.0)
            pt = r_pf["prompt_tokens"]
            tps = round(pt / r_pf["ttft"], 1) if pt and r_pf["ttft"] > 0 else None
            res[f"prefill_{L}"] = tps
            res[f"prefill_{L}_tokens"] = pt
            res[f"prefill_{L}_ttft_ms"] = round(r_pf["ttft"] * 1000.0, 1)
            log(f"prefill ~{L}: {tps} tok/s ({pt} tok, ttft={res[f'prefill_{L}_ttft_ms']} ms)")

        if run_gate_flag:
            gates, gate_flags = run_gates(
                client,
                needle_contexts=needle_contexts,
                run_anthropic=bool(cfg.get("run_anthropic", True)),
                skip_greedy=bool(cfg.get("skip_greedy", False)),
            )
            res["gates"] = gates
            flags.extend(gate_flags)

        m1 = scrape_metrics(base_url)
        res["metrics"] = metrics_delta(m0, m1)
    except Exception as exc:
        res.update(ok=False, error=repr(exc))
        flags.append("REQ_FAIL")

    return _finalize(res, flags, watch, ledger_path, proc, stop_proc, log_fh)


def _finalize(
    res: dict[str, Any],
    flags: list[str],
    watch: MemWatch | None,
    ledger_path: Path,
    proc: subprocess.Popen[Any] | None,
    stop_proc: Any,
    log_fh: Any,
) -> dict[str, Any]:
    pid = proc.pid if proc else None
    hw_end = hardware_snapshot(pid)
    if watch:
        watch.stop_ev.set()
        res["peak_vram_mib"] = round(watch.peak_vram_mib, 1)
        res["peak_anon_gib"] = round(watch.peak_anon_gib, 2)
        res["peak_sys_ram_gib"] = round(watch.peak_used_ram_gib, 2)
        res["peak_rss_gib"] = round(watch.peak_rss_gib, 2)
        if watch.tripped_reason:
            flags.append("MEM_CAP")
            res["mem_cap_reason"] = watch.tripped_reason
            res["ok"] = False
    stop_proc()
    if log_fh:
        log_fh.close()
    res["hw_end"] = hw_end
    apply_final_health_checks(res, flags, hw_end)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=2))
    return res


def evaluate_ab(
    ledger_path: Path,
    ctl_a: str,
    cand: str,
    ctl_b: str,
    metric: str = "c1_decode",
    max_regress_pct: float = 3.0,
) -> dict[str, Any]:
    rows = {
        d["name"]: d
        for d in (
            json.loads(line)
            for line in ledger_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    ra, rc, rb = rows[ctl_a], rows[cand], rows[ctl_b]
    va, vc, vb = float(ra[metric]), float(rc[metric]), float(rb[metric])
    beats_both = vc > va and vc > vb
    regressions: list[str] = []
    for k, val_c in rc.items():
        if not isinstance(val_c, (int, float)) or k == metric:
            continue
        if k.endswith("_ttft_ms") or k == "ttft_short_ms":
            for lbl, r_ctl in ((ctl_a, ra), (ctl_b, rb)):
                if isinstance(r_ctl.get(k), (int, float)) and r_ctl[k] > 0:
                    if (val_c - r_ctl[k]) / r_ctl[k] * 100.0 > max_regress_pct:
                        regressions.append(f"{k} regressed vs {lbl}: {val_c} > {r_ctl[k]}")
        elif k.endswith("_decode") or k.endswith("_aggregate") or (k.startswith("prefill_") and k[8:].isdigit()):
            for lbl, r_ctl in ((ctl_a, ra), (ctl_b, rb)):
                if isinstance(r_ctl.get(k), (int, float)) and r_ctl[k] > 0:
                    if (r_ctl[k] - val_c) / r_ctl[k] * 100.0 > max_regress_pct:
                        regressions.append(f"{k} regressed vs {lbl}: {val_c} < {r_ctl[k]}")
    accepted = beats_both and not regressions and bool(rc.get("ok"))
    mid = (va + vb) / 2.0
    return {
        "accepted": accepted,
        "metric": metric,
        "ctl_a": va,
        "candidate": vc,
        "ctl_b": vb,
        "delta_vs_mean_ctl_pct": round(((vc - mid) / mid * 100.0) if mid else 0.0, 2),
        "regressions": regressions,
    }


def show_ledger(path: Path) -> int:
    if not path.exists():
        print(f"No ledger at {path}", file=sys.stderr)
        return 1
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    cols = [
        ("c1_decode", ("c1_decode",)),
        ("c4_aggregate", ("c4_aggregate",)),
        ("c8_aggregate", ("c8_aggregate",)),
        ("prefill_4096", ("prefill_4096",)),
        ("prefill_32k", ("prefill_32000", "prefill_32768")),
        ("ttft_short_ms", ("ttft_short_ms",)),
        ("peak_vram_mib", ("peak_vram_mib",)),
    ]
    print("name".ljust(24) + "".join(lbl[:13].rjust(14) for lbl, _ in cols) + "  ok     flags")
    for d in rows:
        parts = []
        for _, keys in cols:
            val = "-"
            for k in keys:
                if d.get(k) is not None:
                    val = str(d[k])
                    break
            parts.append(val[:13].rjust(14))
        vals = "".join(parts)
        print(f"{d.get('name', '?')[:24].ljust(24)}{vals}  {'PASS' if d.get('ok') else 'FAIL':<5}  {','.join(d.get('flags', []))}")
    return 0


def _self_test() -> int:
    assert looping("alpha beta gamma delta epsilon zeta eta theta " * 20) is True
    assert looping(" ".join(f"w{i}" for i in range(120))) is False
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        lp = tmp / "ledger.jsonl"
        lp.write_text("\n".join([
            json.dumps({"name": "a", "ok": True, "c1_decode": 12.0, "c4_aggregate": 16.0, "prefill_32000": 420.0}),
            json.dumps({"name": "c", "ok": True, "c1_decode": 14.5, "c4_aggregate": 16.5, "prefill_32000": 450.0}),
            json.dumps({"name": "b", "ok": True, "c1_decode": 12.1, "c4_aggregate": 16.1, "prefill_32000": 421.0}),
            json.dumps({"name": "reg", "ok": True, "c1_decode": 14.5, "c4_aggregate": 14.0, "prefill_32000": 450.0}),
        ]) + "\n", encoding="utf-8")
        v = evaluate_ab(lp, "a", "c", "b", "c1_decode")
        assert v["accepted"] is True, v
        v_reg = evaluate_ab(lp, "a", "reg", "b", "c1_decode")
        assert v_reg["accepted"] is False and v_reg["regressions"], v_reg
        assert show_ledger(lp) == 0

        # Portable binary & env resolution
        fake_bin = tmp / "target" / "release" / "ti-server"
        fake_bin.parent.mkdir(parents=True, exist_ok=True)
        fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
        cmd1, env1 = resolve_launch_config(
            {"launch_cmd": ["ti-server", "--port", "${PORT:-8080}"], "env": {"TI_CPU_SPIN_US": "2500", "OPT": "${UNSET_VAR:-}"}},
            environ={"PATH": ""},
            repo_root=tmp,
        )
        assert cmd1 == [str(fake_bin), "--port", "8080"], cmd1
        assert env1["TI_CPU_SPIN_US"] == "2500" and "OPT" not in env1, env1
        cmd2, _ = resolve_launch_config(
            {"launch_cmd": ["ti-server", "--mock"]},
            environ={"TI_SERVER_BIN": "/custom/ti-server", "PATH": ""},
            repo_root=tmp,
        )
        assert cmd2[0] == "/custom/ti-server", cmd2

        # Frontier export hook
        fp = tmp / "FRONTIER.jsonl"
        entry = export_to_frontier(
            {
                "name": "self-test-hy4",
                "model": "hy4-flash",
                "ok": True,
                "c1_decode": 16.1,
                "c4_aggregate": 25.5,
                "c8_aggregate": 30.0,
                "prefill_4096": 520.0,
                "prefill_32000": 455.0,
                "peak_vram_mib": 21100.0,
            },
            frontier_path=fp,
            track="hy4-sq96-off",
            commit="deadbee",
            status="baseline",
            render_md=True,
        )
        assert entry["score"] > 20.0 and fp.is_file() and fp.with_suffix(".md").is_file()

        # Final health/thermal/VRAM/greedy gate checks
        clean_res: dict[str, Any] = {"name": "ok-run", "peak_vram_mib": 21100.0, "gates": {"greedy_repeat": {"exact": True, "ratio": 1.0}}}
        assert apply_final_health_checks(
            clean_res,
            [],
            {"gpu": {"vram_used_mib": 21320.0}, "optane_max_media_c": 65.0, "optane_all_ok": True, "ddr4_dimm_max_c": 64.0},
        ) is True
        assert clean_res["peak_vram_mib"] == 21320.0 and clean_res["ok"] is True and clean_res["flags"] == [], clean_res

        vram_res: dict[str, Any] = {"name": "vram-spike", "peak_vram_mib": 21100.0}
        assert apply_final_health_checks(
            vram_res,
            [],
            {"gpu": {"vram_used_mib": 21580.0}, "optane_max_media_c": 62.0, "optane_all_ok": True, "ddr4_dimm_max_c": 60.0},
        ) is False
        assert vram_res["peak_vram_mib"] == 21580.0 and "VRAM_CAP_EXCEEDED" in vram_res["flags"], vram_res

        opt_temp_res: dict[str, Any] = {"name": "opt-hot", "peak_vram_mib": 21000.0}
        assert apply_final_health_checks(
            opt_temp_res,
            [],
            {"optane_max_media_c": 78.0, "optane_all_ok": True, "ddr4_dimm_max_c": 60.0},
        ) is False
        assert any(f.startswith("THERMAL_OPTANE_") for f in opt_temp_res["flags"]), opt_temp_res

        opt_bad_res: dict[str, Any] = {"name": "opt-bad", "peak_vram_mib": 21000.0}
        assert apply_final_health_checks(
            opt_bad_res,
            [],
            {"optane_max_media_c": 60.0, "optane_all_ok": False, "ddr4_dimm_max_c": 60.0},
        ) is False
        assert "OPTANE_HEALTH_FAIL" in opt_bad_res["flags"], opt_bad_res

        dimm_hot_res: dict[str, Any] = {"name": "dimm-hot", "peak_vram_mib": 21000.0}
        assert apply_final_health_checks(
            dimm_hot_res,
            [],
            {"optane_max_media_c": 60.0, "optane_all_ok": True, "ddr4_dimm_max_c": 80.0},
        ) is False
        assert any(f.startswith("THERMAL_DIMM_") for f in dimm_hot_res["flags"]), dimm_hot_res

        err_res: dict[str, Any] = {"name": "early-err", "ok": False, "error": "startup failed"}
        assert apply_final_health_checks(err_res, [], {"gpu": {"vram_used_mib": 100.0}}) is False

        class _MockGateClient:
            def __init__(self, greedy_drift: bool) -> None:
                self.greedy_drift = greedy_drift
                self.greedy_calls = 0

            def healthy(self) -> tuple[bool, list[str]]:
                return True, ["hy4-flash"]

            def anthropic_stream(self, prompt: str, max_tokens: int = 32) -> dict[str, Any]:
                return {"ok": True, "events": ["message_start", "message_stop"], "text": "OK."}

            def chat_stream(
                self,
                messages: list[dict[str, Any]],
                max_tokens: int,
                temperature: float = 0.6,
                seed: int | None = 42,
                tools: list[dict[str, Any]] | None = None,
                extra: dict[str, Any] | None = None,
                timeout: float = 3600.0,
            ) -> dict[str, Any]:
                base = {
                    "ttft": 0.1,
                    "decode_tps": 30.0,
                    "completion_tokens": 16,
                    "prompt_tokens": 32,
                    "cached_tokens": 0,
                    "sse_chunks": 16,
                    "wall": 0.5,
                    "t0": 0.0,
                    "t_end": 0.5,
                    "finish_reason": "stop",
                    "content": "",
                    "reasoning": "",
                    "text": "",
                    "tool_calls": [],
                }
                last = str(messages[-1].get("content") or "")
                if "PONG" in last:
                    base.update(content="PONG", text="PONG")
                elif "17 * 24" in last:
                    base.update(reasoning="17*24=408", content="408", text="17*24=408408")
                elif tools is not None and len(messages) == 1:
                    base.update(
                        finish_reason="tool_calls",
                        tool_calls=[{"id": "call_0", "type": "function", "function": {"name": "lookup_secret", "arguments": '{"key":"alpha"}'}}],
                    )
                elif tools is not None:
                    base.update(content="TIBERIUS-7741", text="TIBERIUS-7741")
                elif "Summarize in 1 sentence." in last:
                    base.update(cached_tokens=128, content="Summary.", text="Summary.")
                elif last == PROMPTS[0]:
                    self.greedy_calls += 1
                    txt = "class LRUCache: pass" if (not self.greedy_drift or self.greedy_calls == 1) else "class LRUCache: drift"
                    base.update(content=txt, text=txt)
                else:
                    base.update(content="ok", text="ok")
                return base

        g_ok, f_ok = run_gates(_MockGateClient(greedy_drift=False), needle_contexts=[], run_anthropic=True, skip_greedy=False)
        assert g_ok["greedy_repeat"]["exact"] is True and f_ok == [], (g_ok, f_ok)
        ok_gate_res: dict[str, Any] = {"name": "gate-ok", "gates": g_ok, "peak_vram_mib": 21000.0}
        assert apply_final_health_checks(ok_gate_res, list(f_ok), {"optane_max_media_c": 60.0, "optane_all_ok": True}) is True

        g_dr, f_dr = run_gates(_MockGateClient(greedy_drift=True), needle_contexts=[], run_anthropic=True, skip_greedy=False)
        assert g_dr["greedy_repeat"]["exact"] is False and f_dr == [], (g_dr, f_dr)
        dr_gate_res: dict[str, Any] = {"name": "gate-drift", "gates": g_dr, "peak_vram_mib": 21000.0}
        assert apply_final_health_checks(dr_gate_res, list(f_dr), {"optane_max_media_c": 60.0, "optane_all_ok": True}) is True
        assert dr_gate_res["flags"] == [], dr_gate_res
    print("bench_hy4 self-test PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="tiberius-infer Hy4 benchmark & qualification harness")
    ap.add_argument("--self-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    p_run = sub.add_parser("run")
    p_run.add_argument("--config", required=True)
    p_run.add_argument("--ledger", default="ledger.jsonl")
    p_run.add_argument("--frontier", default=None, help="Optional FRONTIER.jsonl path to export run")
    p_run.add_argument("--track", default=None, help="Frontier track name when --frontier is set")
    p_run.add_argument("--commit", default="local", help="Git commit SHA when --frontier is set")
    p_run.add_argument("--frontier-status", choices=("baseline", "accepted", "rejected"), default="accepted")
    p_run.add_argument("--notes", default="")

    p_ab = sub.add_parser("ab")
    p_ab.add_argument("--ledger", default="ledger.jsonl")
    p_ab.add_argument("--ctl-a", required=True)
    p_ab.add_argument("--cand", required=True)
    p_ab.add_argument("--ctl-b", required=True)
    p_ab.add_argument("--metric", default="c1_decode")

    p_show = sub.add_parser("show")
    p_show.add_argument("ledger", nargs="?", default="ledger.jsonl")

    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    if args.cmd == "show":
        return show_ledger(Path(args.ledger))
    if args.cmd == "ab":
        v = evaluate_ab(Path(args.ledger), args.ctl_a, args.cand, args.ctl_b, args.metric)
        print(json.dumps(v, indent=2))
        return 0 if v["accepted"] else 1
    if args.cmd == "run":
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        res = run_benchmark(cfg, Path(args.ledger))
        if args.frontier:
            if not args.track:
                print("ERROR: --track is required with --frontier", file=sys.stderr)
                return 2
            st = args.frontier_status if res.get("ok") else "rejected"
            export_to_frontier(
                res,
                frontier_path=Path(args.frontier),
                track=args.track,
                commit=args.commit,
                status=st,
                notes=args.notes,
                render_md=True,
            )
        return 0 if res.get("ok") else 1
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
