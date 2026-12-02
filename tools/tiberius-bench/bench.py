"""Engine-agnostic LLM serving benchmark & qualification gate harness.

Implements the measurement methodology and acceptance gates from
sybil-solutions/inference-optimisation-skill (SKILL.md, methodology.md,
publishing.md) using Python 3.12+ standard library only.

Subcommands:
  python3 bench.py run --base-url http://127.0.0.1:8080 --model ... [options]
  python3 bench.py run --config configs/run.json [options]
  python3 bench.py show [ledger.jsonl]
  python3 bench.py ab --ledger ledger.jsonl --ctl-a NAME --cand NAME --ctl-b NAME --metric c1_decode
  python3 bench.py --self-test
"""

from __future__ import annotations

import argparse
import glob
import http.server
import json
import os
import random
import shutil
import socketserver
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

# Fixed, seeded prompt panel (methodology.md: never randomize prompts across A/B arms).
PROMPTS: list[str] = [
    "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
    "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
    "Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle.",
    "Compare B-trees and LSM-trees for a write-heavy database workload. Use a table and give a recommendation.",
    "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups.",
    "Summarise the causes and consequences of the 1929 stock market crash in five paragraphs.",
]

FILLER_WORDS: list[str] = [
    "river",
    "stone",
    "paper",
    "cloud",
    "engine",
    "garden",
    "silver",
    "market",
    "winter",
    "orange",
    "signal",
    "harbor",
    "violet",
    "candle",
    "forest",
    "mirror",
    "thunder",
    "copper",
    "meadow",
    "lantern",
]

DEFAULT_PREFILL_LENGTHS: list[int] = [4096, 32768, 131072]


def log(*args: Any) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def looping(text: str, n: int = 8, thresh: float = 0.5) -> bool:
    """Degenerate-output detector: share of repeated word n-grams."""
    words = text.split()
    grams = [tuple(words[i : i + n]) for i in range(max(0, len(words) - n))]
    return len(grams) > 50 and (1.0 - len(set(grams)) / len(grams)) > thresh


def build_needle_document(approx_tokens: int, seed: int, needles: int = 3) -> tuple[str, list[str]]:
    """Build a unique filler document of ~`approx_tokens` tokens with `needles` codes.

    Uses a unique timestamp-ns prefix so prefix caching cannot hit unless
    deliberately tested. Real prompt token count is read back from server usage.
    """
    rng = random.Random(seed)
    n_words = max(32, int(approx_tokens / 1.6))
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


def on_ac() -> bool:
    """Best-effort AC power check (refuse battery-skewed runs when require_ac=true)."""
    try:
        if sys.platform == "darwin":
            out = subprocess.run(
                ["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5, check=False
            ).stdout
            return "AC Power" in out or "Battery" not in out
        vals = [Path(p).read_text().strip() for p in glob.glob("/sys/class/power_supply/*/online")]
        return not vals or "1" in vals
    except (OSError, subprocess.SubprocessError):
        return True


def _run_cmd(cmd: list[str], timeout: float = 5.0) -> str | None:
    if not shutil.which(cmd[0]):
        return None
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        if res.returncode == 0:
            return res.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def hardware_snapshot() -> dict[str, Any]:
    """Collect GPU, Optane PMEM, CPU/DIMM thermal, and host memory telemetry."""
    snap: dict[str, Any] = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "platform": sys.platform,
        "on_ac": on_ac(),
    }

    # NVIDIA GPU telemetry
    gpu_out = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,temperature.gpu,power.draw,clocks.sm,clocks.mem,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    if gpu_out:
        gpus = []
        for line in gpu_out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 8:
                def _f(v: str) -> float | str:
                    try:
                        return float(v)
                    except ValueError:
                        return v

                gpus.append(
                    {
                        "name": parts[0],
                        "temp_c": _f(parts[1]),
                        "power_w": _f(parts[2]),
                        "sm_mhz": _f(parts[3]),
                        "mem_mhz": _f(parts[4]),
                        "vram_used_mib": _f(parts[5]),
                        "vram_total_mib": _f(parts[6]),
                        "util_pct": _f(parts[7]),
                    }
                )
        if gpus:
            snap["gpus"] = gpus

    # Optane PMEM telemetry via ndctl list -DH
    ndctl_out = _run_cmd(["ndctl", "list", "-DH"])
    if ndctl_out:
        try:
            data = json.loads(ndctl_out)
            dimms = data if isinstance(data, list) else data.get("dimms", [])
            pmem_stats = []
            for d in dimms:
                h = d.get("health") or {}
                pmem_stats.append(
                    {
                        "dev": d.get("dev"),
                        "health": h.get("health_state"),
                        "media_temp_c": h.get("temperature_celsius"),
                        "ctrl_temp_c": h.get("controller_temperature_celsius"),
                    }
                )
            if pmem_stats:
                snap["optane_dimms"] = pmem_stats
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            log(f"WARN: failed to parse ndctl telemetry: {exc}")

    # Linux /proc/meminfo & loadavg
    if os.path.exists("/proc/meminfo"):
        mem: dict[str, float] = {}
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith(("MemTotal:", "MemAvailable:", "SwapTotal:", "SwapFree:")):
                    k, v = line.split(":", 1)
                    kb = float(v.strip().split()[0])
                    mem[k] = round(kb / 1048576.0, 2)
            snap["ram_gib"] = mem
        except (OSError, ValueError) as exc:
            log(f"WARN: failed to read /proc/meminfo: {exc}")

    try:
        la = os.getloadavg()
        snap["loadavg"] = [round(x, 2) for x in la]
    except OSError:
        pass

    return snap


class OpenAIClient:
    """Minimal stdlib HTTP client for OpenAI-compatible /v1 endpoints."""

    def __init__(self, base_url: str, model: str, api_key: str | None = None, extra_body: dict[str, Any] | None = None):
        self.base = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.extra_body = extra_body or {}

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
            models = [m.get("id", "") for m in (self.get_json("/v1/models").get("data") or [])]
            return bool(models), models
        except (OSError, urllib.error.URLError, json.JSONDecodeError, ValueError):
            return False, []

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float = 0.6,
        seed: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        extra_override: dict[str, Any] | None = None,
        timeout: float = 7200.0,
    ) -> dict[str, Any]:
        """Stream /v1/chat/completions with stream_options.include_usage=True."""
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
        body.update(self.extra_body)
        if extra_override:
            body.update(extra_override)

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
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        decode_tps = None
        if isinstance(ct, int) and ct > 1 and t_end > t_first:
            decode_tps = (ct - 1) / (t_end - t_first)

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


def run_acceptance_gates(
    client: OpenAIClient,
    needle_contexts: list[int],
    baseline_client: OpenAIClient | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Run publishing.md acceptance gates + 50%/100% context needle + greedy check."""
    gates: dict[str, Any] = {}
    flags: list[str] = []

    # 1. Load / models check
    ok_health, models = client.healthy()
    gates["load"] = {"ok": ok_health, "models": models}
    if not ok_health:
        flags.append("GATE_LOAD_FAIL")
        return gates, flags

    # 2. Basic chat gate
    r_chat = client.chat_stream(
        [{"role": "user", "content": "Reply with exactly the word: PONG"}],
        max_tokens=256,
        temperature=0.0,
    )
    chat_ok = ("PONG" in r_chat["content"].upper()) and (r_chat["finish_reason"] in ("stop", None))
    gates["chat"] = {
        "ok": chat_ok,
        "finish_reason": r_chat["finish_reason"],
        "completion_tokens": r_chat["completion_tokens"],
    }
    if not chat_ok:
        flags.append("GATE_CHAT_FAIL")

    # 3. Reasoning / thinking gate
    r_think = client.chat_stream(
        [{"role": "user", "content": "What is 17 * 24? Think briefly and end with the final number."}],
        max_tokens=256,
        temperature=0.0,
    )
    has_answer = "408" in r_think["content"] or "408" in r_think["text"]
    separated = bool(r_think["reasoning"]) or ("<think>" in r_think["content"] and "</think>" in r_think["content"])
    gates["reasoning"] = {
        "ok": has_answer,
        "separated_thinking": separated,
        "reasoning_chars": len(r_think["reasoning"]),
        "content_chars": len(r_think["content"]),
    }
    if not has_answer:
        flags.append("GATE_REASONING_FAIL")

    # 4. Tool-call round-trip gate
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_secret",
                "description": "Retrieve the verification token for a key.",
                "parameters": {
                    "type": "object",
                    "properties": {"key": {"type": "string"}},
                    "required": ["key"],
                },
            },
        }
    ]
    tool_secret = "TIBERIUS-7741"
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
        tc_detail["tool_name"] = tc["function"]["name"]
        messages_rt: list[dict[str, Any]] = [
            {"role": "user", "content": "Call lookup_secret with key='alpha' and report the exact token returned."},
            {"role": "assistant", "content": r_tc1["content"] or None, "tool_calls": r_tc1["tool_calls"]},
            {"role": "tool", "tool_call_id": tc["id"], "content": json.dumps({"token": tool_secret})},
        ]
        r_tc2 = client.chat_stream(messages_rt, max_tokens=128, temperature=0.0, tools=tools)
        tc_detail["round_trip"] = tool_secret in r_tc2["content"]
        tc_ok = tc_detail["round_trip"]
    gates["tools"] = {"ok": tc_ok, **tc_detail}
    if not tc_ok:
        flags.append("GATE_TOOLS_FAIL")

    # 5. Needle retrieval at 50% and 100% of configured target context
    needle_results: list[dict[str, Any]] = []
    for idx, target_toks in enumerate(needle_contexts):
        prompt, codes = build_needle_document(target_toks, seed=101 + idx, needles=3)
        r_nd = client.chat_stream(
            [{"role": "user", "content": prompt}],
            max_tokens=256,
            temperature=0.0,
        )
        found = sum(1 for c in codes if c in r_nd["text"])
        nd_ok = found == len(codes)
        needle_results.append(
            {
                "target_tokens": target_toks,
                "prompt_tokens": r_nd["prompt_tokens"],
                "ttft_s": round(r_nd["ttft"], 2),
                "prefill_tps": round(r_nd["prompt_tokens"] / r_nd["ttft"], 1)
                if r_nd["prompt_tokens"] and r_nd["ttft"] > 0
                else None,
                "decode_tps": round(r_nd["decode_tps"], 2) if r_nd["decode_tps"] else None,
                "found": found,
                "total": len(codes),
                "ok": nd_ok,
            }
        )
        if not nd_ok:
            flags.append(f"GATE_NEEDLE_FAIL_{target_toks}")
    gates["needles"] = needle_results

    # 6. Greedy equivalence check (vs baseline server if provided, else repeat determinism)
    eq_prompt = PROMPTS[0]
    r_cand = client.chat_stream(
        [{"role": "user", "content": eq_prompt}], max_tokens=128, temperature=0.0, seed=42
    )
    if baseline_client is not None:
        r_ref = baseline_client.chat_stream(
            [{"role": "user", "content": eq_prompt}], max_tokens=128, temperature=0.0, seed=42
        )
        mode = "vs_baseline"
    else:
        r_ref = client.chat_stream(
            [{"role": "user", "content": eq_prompt}], max_tokens=128, temperature=0.0, seed=42
        )
        mode = "repeat_determinism"
    a_txt, b_txt = r_cand["text"], r_ref["text"]
    prefix_match = 0
    for ca, cb in zip(a_txt, b_txt):
        if ca != cb:
            break
        prefix_match += 1
    max_len = max(len(a_txt), len(b_txt), 1)
    eq_ok = a_txt == b_txt and len(a_txt) > 0
    gates["greedy_equivalence"] = {
        "mode": mode,
        "exact_match": eq_ok,
        "prefix_match_chars": prefix_match,
        "max_chars": max_len,
        "match_ratio": round(prefix_match / max_len, 4),
    }
    if not eq_ok:
        flags.append("GATE_GREEDY_DIVERGED")

    return gates, flags


class MemWatch(threading.Thread):
    """Optional background RSS/VRAM watchdog executing a user-supplied byte probe."""

    def __init__(self, mcfg: dict[str, Any], on_trip: Any):
        super().__init__(daemon=True)
        self.mcfg = mcfg
        self.on_trip = on_trip
        self.peak = 0
        self.tripped = False
        self.probe_failures = 0
        self.stop_ev = threading.Event()

    def run(self) -> None:
        cap = float(self.mcfg.get("cap_gib", 1e9)) * (2**30)
        interval = float(self.mcfg.get("interval_s", 3))
        max_failures = int(self.mcfg.get("max_probe_failures", 3))
        while not self.stop_ev.wait(interval):
            try:
                proc = subprocess.run(
                    self.mcfg["probe"], capture_output=True, text=True, timeout=30, check=True
                )
                out = proc.stdout.strip()
                b = int(out or 0)
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                self.probe_failures += 1
                log(f"WARN: memory probe failed ({self.probe_failures}/{max_failures}): {exc}")
                if self.probe_failures >= max_failures and not self.tripped:
                    self.tripped = True
                    log("MEMORY WATCHDOG BLIND: probe failed repeatedly, tripping stop handler")
                    self.on_trip()
                continue
            self.probe_failures = 0
            self.peak = max(self.peak, b)
            if b > cap and not self.tripped:
                self.tripped = True
                log(f"MEMORY CAP EXCEEDED: {b / 2**30:.1f} GiB > {cap / 2**30:.1f} GiB")
                self.on_trip()


def run_benchmark(cfg: dict[str, Any], ledger_path: Path) -> dict[str, Any]:
    name = cfg["name"]
    base_url = cfg["base_url"]
    model = cfg["model"]
    reps = int(cfg.get("reps", 6))
    if reps < 6:
        log(f"WARN: reps={reps} < 6 (methodology.md recommends >=6 decode samples)")
    concurrency = int(cfg.get("concurrency", 4))
    max_decode_tokens = int(cfg.get("max_decode_tokens", 512))
    temperature = float(cfg.get("temperature", 0.6))
    prefill_lengths = [int(x) for x in cfg.get("prefill_lengths", DEFAULT_PREFILL_LENGTHS)]
    needle_contexts = [int(x) for x in cfg.get("needle_contexts", [])]
    run_gates = bool(cfg.get("run_gates", True))

    if cfg.get("require_ac") and not on_ac():
        raise SystemExit("refusing to run on battery (require_ac=true)")

    client = OpenAIClient(
        base_url=base_url,
        model=model,
        api_key=cfg.get("api_key"),
        extra_body=cfg.get("extra_body"),
    )
    baseline_client = None
    if cfg.get("baseline_url"):
        baseline_client = OpenAIClient(
            base_url=cfg["baseline_url"],
            model=cfg.get("baseline_model", model),
            api_key=cfg.get("api_key"),
            extra_body=cfg.get("extra_body"),
        )

    flags: list[str] = []
    res: dict[str, Any] = {
        "name": name,
        "model": model,
        "base_url": base_url,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "hw_start": hardware_snapshot(),
        "_require_ac": bool(cfg.get("require_ac")),
    }

    def stop_server() -> None:
        if cfg.get("stop"):
            proc = subprocess.run(cfg["stop"], capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                log(f"WARN: stop command exited {proc.returncode}: {(proc.stderr or '').strip()}")

    watch = MemWatch(cfg["memory"], stop_server) if cfg.get("memory", {}).get("probe") else None

    if cfg.get("launch"):
        stop_server()
        t0 = time.monotonic()
        subprocess.run(cfg["launch"], check=True, capture_output=True)
        if watch:
            watch.start()
        deadline = t0 + float(cfg.get("health_timeout_s", 900))
        while not client.healthy()[0]:
            if time.monotonic() > deadline or (watch and watch.tripped):
                res.update(ok=False, error="server did not become healthy")
                return _finalize(res, flags, watch, ledger_path)
            time.sleep(1)
        res["startup_s"] = round(time.monotonic() - t0, 1)
        log("healthy after", res["startup_s"], "s")
    else:
        if not client.healthy()[0]:
            raise SystemExit(f"server not reachable at {base_url} and no launch command given")
        if watch:
            watch.start()

    try:
        # Warm-up request (discarded, methodology.md: discard cold first run / JIT)
        client.chat_stream([{"role": "user", "content": "Say hello."}], max_tokens=16, temperature=0.0)

        # Short TTFT probe
        r_ttft = client.chat_stream(
            [{"role": "user", "content": "Reply with the single word: ready"}],
            max_tokens=8,
            temperature=0.0,
        )
        res["ttft_short_ms"] = round(r_ttft["ttft"] * 1000.0, 1)

        # c=1 decode across >= 6 fixed prompts
        c1_rates: list[float] = []
        for i in range(reps):
            r = client.chat_stream(
                [{"role": "user", "content": PROMPTS[i % len(PROMPTS)]}],
                max_tokens=max_decode_tokens,
                temperature=temperature,
            )
            if r["completion_tokens"] is None:
                flags.append("MISSING_USAGE")
            if r["decode_tps"] is not None:
                c1_rates.append(round(r["decode_tps"], 2))
            if looping(r["text"]):
                flags.append("LOOP")
        res["c1_decode"] = round(statistics.median(c1_rates), 2) if c1_rates else None
        res["c1_all"] = c1_rates
        log("c1 median", res["c1_decode"], c1_rates)

        # c=N concurrent decode (wall clock from first start to last finish)
        if concurrency > 1 and not cfg.get("skip_cn"):
            with ThreadPoolExecutor(max_workers=concurrency) as ex:
                rs = list(
                    ex.map(
                        lambda idx: client.chat_stream(
                            [{"role": "user", "content": PROMPTS[idx % len(PROMPTS)]}],
                            max_tokens=max_decode_tokens,
                            temperature=temperature,
                        ),
                        range(concurrency),
                    )
                )
            total_toks = sum((x["completion_tokens"] or 0) for x in rs)
            wall = max(x["t_end"] for x in rs) - min(x["t0"] for x in rs)
            res[f"c{concurrency}_aggregate"] = round(total_toks / wall, 2) if wall > 0 else None
            res[f"c{concurrency}_per_stream"] = [round(x["decode_tps"] or 0.0, 2) for x in rs]
            log(f"c{concurrency} aggregate", res[f"c{concurrency}_aggregate"])

        # Cold prefill at configured prompt lengths (e.g. 4K, 32K, 128K)
        if not cfg.get("skip_prefill"):
            for L in prefill_lengths:
                prompt, _ = build_needle_document(L, seed=L)
                r_pf = client.chat_stream(
                    [{"role": "user", "content": prompt}],
                    max_tokens=1,
                    temperature=0.0,
                )
                pt = r_pf["prompt_tokens"]
                tps = round(pt / r_pf["ttft"], 1) if pt and r_pf["ttft"] > 0 else None
                res[f"prefill_{L}"] = tps
                res[f"prefill_{L}_tokens"] = pt
                res[f"prefill_{L}_ttft_ms"] = round(r_pf["ttft"] * 1000.0, 1)
                log(f"prefill ~{L}", tps, "tok/s over", pt, "tokens")

        # Qualification gates + 50% / 100% context needle + greedy equivalence
        if run_gates:
            gates, gate_flags = run_acceptance_gates(
                client, needle_contexts=needle_contexts, baseline_client=baseline_client
            )
            res["gates"] = gates
            flags.extend(gate_flags)

        res["ok"] = not any(f.startswith("GATE_") or f in ("LOOP", "REQ_FAIL") for f in flags)
    except (OSError, urllib.error.URLError, json.JSONDecodeError, subprocess.SubprocessError, KeyError, ValueError, RuntimeError) as exc:
        res.update(ok=False, error=repr(exc))
        flags.append("REQ_FAIL")

    return _finalize(res, flags, watch, ledger_path)


def _finalize(
    res: dict[str, Any],
    flags: list[str],
    watch: MemWatch | None,
    ledger_path: Path,
) -> dict[str, Any]:
    if watch:
        watch.stop_ev.set()
        res["mem_peak_gib"] = round(watch.peak / (2**30), 2)
        if watch.tripped:
            flags.append("MEM_CAP")
            res["ok"] = False
    if res.pop("_require_ac", False) and not on_ac():
        flags.append("ON_BATTERY")
        res["ok"] = False
    res["hw_end"] = hardware_snapshot()
    res["flags"] = sorted(set(flags))
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=2))
    return res


def show_ledger(path: Path) -> int:
    if not path.exists():
        print(f"No ledger found at {path}", file=sys.stderr)
        return 1
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        print("Ledger is empty.")
        return 0
    agg = sorted({k for d in rows for k in d if k.startswith("c") and k.endswith("_aggregate")})
    pre = sorted(
        {k for d in rows for k in d if k.startswith("prefill_") and k[8:].isdigit()},
        key=lambda k: int(k[8:]),
    )
    keys = ["c1_decode", *agg, *pre, "ttft_short_ms", "startup_s", "mem_peak_gib"]
    header = "name".ljust(24) + "".join(k[:13].rjust(14) for k in keys) + "  ok     flags"
    print(header)
    for d in rows:
        vals = "".join(str(d.get(k, "-"))[:13].rjust(14) for k in keys)
        ok_s = "PASS" if d.get("ok") else "FAIL"
        print(f"{d.get('name', '?')[:24].ljust(24)}{vals}  {ok_s:<5}  {','.join(d.get('flags', []))}")
    return 0


def evaluate_ab(
    ledger_path: Path,
    ctl_a: str,
    cand: str,
    ctl_b: str,
    metric: str = "c1_decode",
    max_regress_pct: float = 3.0,
) -> dict[str, Any]:
    """Interleaved Control-A -> Candidate -> Control-B verdict (SKILL.md §2.2)."""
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
        if k.endswith("_ttft_ms") or k == "ttft_short_ms" or k == "startup_s":
            # Lower is better
            for lbl, r_ctl in ((ctl_a, ra), (ctl_b, rb)):
                if (
                    isinstance(r_ctl.get(k), (int, float))
                    and r_ctl[k] > 0
                    and (val_c - r_ctl[k]) / r_ctl[k] * 100.0 > max_regress_pct
                ):
                    regressions.append(f"{k} regressed vs {lbl}: {val_c} > {r_ctl[k]}")
        elif k.endswith(("_decode", "_aggregate")) or (k.startswith("prefill_") and k[8:].isdigit()):
            # Higher is better
            for lbl, r_ctl in ((ctl_a, ra), (ctl_b, rb)):
                if (
                    isinstance(r_ctl.get(k), (int, float))
                    and r_ctl[k] > 0
                    and (r_ctl[k] - val_c) / r_ctl[k] * 100.0 > max_regress_pct
                ):
                    regressions.append(f"{k} regressed vs {lbl}: {val_c} < {r_ctl[k]}")

    accepted = beats_both and not regressions and bool(rc.get("ok"))
    ctl_mid = (va + vb) / 2.0
    delta_pct = ((vc - ctl_mid) / ctl_mid * 100.0) if ctl_mid else 0.0
    return {
        "accepted": accepted,
        "metric": metric,
        "ctl_a": va,
        "candidate": vc,
        "ctl_b": vb,
        "delta_vs_mean_ctl_pct": round(delta_pct, 2),
        "regressions": regressions,
    }


def _run_self_test() -> int:
    """Run full benchmark + gates + A/B harness locally against an in-process mock server."""

    class MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": "mock-hy4"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(404)

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            msgs = req.get("messages") or []
            last = msgs[-1]
            content = last.get("content") or ""
            tools = req.get("tools") or []
            prompt_toks = max(8, sum(len((m.get("content") or "").split()) for m in msgs))

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def emit(obj: dict[str, Any]) -> None:
                self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
                self.wfile.flush()

            # Tool call round-trip handling
            if last.get("role") == "tool":
                tool_data = json.loads(content)
                reply = f"Verified token: {tool_data['token']}"
                comp_toks = 12
                emit({"choices": [{"index": 0, "delta": {"content": reply}, "finish_reason": None}]})
                time.sleep(0.01)
                emit({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": prompt_toks, "completion_tokens": comp_toks}})
                self.wfile.write(b"data: [DONE]\n\n")
                return

            if tools and "lookup_secret" in content:
                emit(
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_mock_1",
                                            "type": "function",
                                            "function": {"name": "lookup_secret", "arguments": '{"key":"alpha"}'},
                                        }
                                    ]
                                },
                                "finish_reason": None,
                            }
                        ]
                    }
                )
                time.sleep(0.01)
                emit({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": prompt_toks, "completion_tokens": 10}})
                self.wfile.write(b"data: [DONE]\n\n")
                return

            if "secret code number" in content:
                import re

                found = re.findall(r"secret code number \d+ is ([A-Z0-9]{8})", content)
                reply = " ".join(found)
                comp_toks = max(4, len(found) * 4)
                emit({"choices": [{"index": 0, "delta": {"content": reply}, "finish_reason": None}]})
                time.sleep(0.01)
                emit({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": prompt_toks, "completion_tokens": comp_toks}})
                self.wfile.write(b"data: [DONE]\n\n")
                return

            if "17 * 24" in content:
                emit({"choices": [{"index": 0, "delta": {"reasoning_content": "17*20=340, 17*4=68, sum=408"}, "finish_reason": None}]})
                time.sleep(0.01)
                emit({"choices": [{"index": 0, "delta": {"content": "408"}, "finish_reason": None}]})
                emit({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": prompt_toks, "completion_tokens": 20}})
                self.wfile.write(b"data: [DONE]\n\n")
                return

            if "single word: ready" in content or "word: PONG" in content:
                word = "PONG" if "PONG" in content else "ready"
                emit({"choices": [{"index": 0, "delta": {"content": word}, "finish_reason": None}]})
                time.sleep(0.005)
                emit({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": prompt_toks, "completion_tokens": 2}})
                self.wfile.write(b"data: [DONE]\n\n")
                return

            # Standard decode (intentionally emits multi-token SSE chunks to verify usage-based counting)
            max_t = int(req.get("max_tokens", 64))
            comp_toks = min(max_t, 64) if max_t > 1 else 1
            for chunk_idx in range(3):
                emit({"choices": [{"index": 0, "delta": {"content": f"chunk-{chunk_idx} deterministic output. "}, "finish_reason": None}]})
                time.sleep(0.015)
            emit({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": prompt_toks, "completion_tokens": comp_toks}})
            self.wfile.write(b"data: [DONE]\n\n")

    class ReusableThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    srv = ReusableThreadingHTTPServer(("127.0.0.1", 0), MockOpenAIHandler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "ledger.jsonl"
            base_cfg = {
                "name": "self-test-cand",
                "base_url": f"http://127.0.0.1:{port}",
                "baseline_url": f"http://127.0.0.1:{port}",
                "model": "mock-hy4",
                "reps": 6,
                "concurrency": 4,
                "max_decode_tokens": 64,
                "prefill_lengths": [128, 256],
                "needle_contexts": [256, 512],
                "run_gates": True,
                "require_ac": False,
            }
            res = run_benchmark(base_cfg, ledger)
            assert res["ok"] is True, f"Expected ok=True, got {res}"
            assert len(res["c1_all"]) == 6, "Expected 6 c=1 reps"
            assert res["c1_decode"] is not None and res["c1_decode"] > 0
            assert res["c4_aggregate"] is not None and res["c4_aggregate"] > 0
            assert res["gates"]["load"]["ok"] is True
            assert res["gates"]["chat"]["ok"] is True
            assert res["gates"]["reasoning"]["ok"] is True
            assert res["gates"]["tools"]["ok"] is True
            assert res["gates"]["greedy_equivalence"]["exact_match"] is True
            assert all(n["ok"] and n["found"] == 3 for n in res["gates"]["needles"])

            # Verify looping detector
            assert looping("repeat this phrase eight times now " * 20) is True
            assert looping("unique words " + " ".join(f"w{i}" for i in range(100))) is False

            # Verify interleaved A/B check
            with ledger.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"name": "ctl-a", "ok": True, "c1_decode": 40.0, "c4_aggregate": 100.0}) + "\n")
                fh.write(json.dumps({"name": "cand-x", "ok": True, "c1_decode": 45.0, "c4_aggregate": 102.0}) + "\n")
                fh.write(json.dumps({"name": "ctl-b", "ok": True, "c1_decode": 41.0, "c4_aggregate": 99.0}) + "\n")
            verdict = evaluate_ab(ledger, "ctl-a", "cand-x", "ctl-b", metric="c1_decode")
            assert verdict["accepted"] is True, f"Expected A/B accepted, got {verdict}"
            assert show_ledger(ledger) == 0
            print("SELF-TEST PASSED")
            return 0
    finally:
        srv.shutdown()
        srv.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Engine-agnostic inference benchmark & gate harness.")
    parser.add_argument("--self-test", action="store_true", help="Run local self-test without an external server")
    sub = parser.add_subparsers(dest="cmd")

    p_run = sub.add_parser("run", help="Run benchmark & qualification gates")
    p_run.add_argument("--config", help="Path to JSON run config")
    p_run.add_argument("--name", default="run", help="Run name in ledger")
    p_run.add_argument("--base-url", default="http://127.0.0.1:8080", help="Target OpenAI base URL")
    p_run.add_argument("--model", default="default", help="Served model ID")
    p_run.add_argument("--baseline-url", help="Optional baseline server URL for greedy equivalence")
    p_run.add_argument("--baseline-model", help="Optional baseline model ID")
    p_run.add_argument("--reps", type=int, default=6, help="Number of c=1 decode reps (recommended >= 6)")
    p_run.add_argument("--concurrency", type=int, default=4, help="Concurrent streams N for c=N test")
    p_run.add_argument("--max-decode-tokens", type=int, default=512)
    p_run.add_argument("--temperature", type=float, default=0.6)
    p_run.add_argument("--prefill-lengths", default="4096,32768,131072", help="Comma-separated prefill prompt lengths")
    p_run.add_argument("--context-length", type=int, default=131072, help="Target context length for 50%%/100%% needle checks")
    p_run.add_argument("--needle-contexts", help="Explicit comma-separated needle lengths (overrides 50%%/100%% of --context-length)")
    p_run.add_argument("--skip-cn", action="store_true")
    p_run.add_argument("--skip-prefill", action="store_true")
    p_run.add_argument("--skip-gates", action="store_true")
    p_run.add_argument("--require-ac", action="store_true")
    p_run.add_argument("--ledger", default="ledger.jsonl")

    p_show = sub.add_parser("show", help="Display ledger summary table")
    p_show.add_argument("ledger", nargs="?", default="ledger.jsonl")

    p_ab = sub.add_parser("ab", help="Evaluate interleaved control-candidate-control A/B run")
    p_ab.add_argument("--ledger", default="ledger.jsonl")
    p_ab.add_argument("--ctl-a", required=True)
    p_ab.add_argument("--cand", required=True)
    p_ab.add_argument("--ctl-b", required=True)
    p_ab.add_argument("--metric", default="c1_decode")
    p_ab.add_argument("--max-regress-pct", type=float, default=3.0)

    args = parser.parse_args(argv)
    if args.self_test:
        return _run_self_test()
    if args.cmd == "show":
        return show_ledger(Path(args.ledger))
    if args.cmd == "ab":
        verdict = evaluate_ab(
            Path(args.ledger),
            args.ctl_a,
            args.cand,
            args.ctl_b,
            metric=args.metric,
            max_regress_pct=args.max_regress_pct,
        )
        print(json.dumps(verdict, indent=2))
        return 0 if verdict["accepted"] else 1
    if args.cmd == "run":
        cfg: dict[str, Any] = {}
        if args.config:
            cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        cfg.setdefault("name", args.name)
        cfg.setdefault("base_url", args.base_url)
        cfg.setdefault("model", args.model)
        if args.baseline_url:
            cfg["baseline_url"] = args.baseline_url
        if args.baseline_model:
            cfg["baseline_model"] = args.baseline_model
        cfg.setdefault("reps", args.reps)
        cfg.setdefault("concurrency", args.concurrency)
        cfg.setdefault("max_decode_tokens", args.max_decode_tokens)
        cfg.setdefault("temperature", args.temperature)
        cfg.setdefault("prefill_lengths", [int(x) for x in args.prefill_lengths.split(",") if x.strip()])
        if args.needle_contexts:
            cfg["needle_contexts"] = [int(x) for x in args.needle_contexts.split(",") if x.strip()]
        elif "needle_contexts" not in cfg:
            ctx = args.context_length
            cfg["needle_contexts"] = [max(512, ctx // 2), max(1024, int(ctx * 0.95))]
        if args.skip_cn:
            cfg["skip_cn"] = True
        if args.skip_prefill:
            cfg["skip_prefill"] = True
        if args.skip_gates:
            cfg["run_gates"] = False
        if args.require_ac:
            cfg["require_ac"] = True
        res = run_benchmark(cfg, Path(args.ledger))
        return 0 if res.get("ok") else 1

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
