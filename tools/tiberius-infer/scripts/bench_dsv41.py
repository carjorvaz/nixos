#!/usr/bin/env python3
"""Live benchmark, 6-gate, A/B, and oracle harness for DeepSeek-V4.1-Flash on tiberius."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# Reuse hardware telemetry, portable launch resolver, metrics, A/B & needle helpers from bench_hy4.py.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_hy4  # noqa: E402


ORACLE_PROMPTS = [
    {
        "id": "token_16_short",
        "kind": "completion",
        "prompt": "The capital of France is Paris, and the capital of Portugal is",
    },
    {
        "id": "reasoning_hw",
        "kind": "chat",
        "messages": [
            {"role": "user", "content": "Briefly explain why 5-channel DDR4 beats single-channel DDR4 for sparse MoE inference."}
        ],
    },
    {
        "id": "code_rust",
        "kind": "chat",
        "messages": [
            {"role": "user", "content": "Write a concise Rust function using binary search to find a sorted slice element."}
        ],
    },
]


def greedy_match_summary(a_txt: str, b_txt: str) -> dict[str, Any]:
    prefix = 0
    for ca, cb in zip(a_txt, b_txt):
        if ca != cb:
            break
        prefix += 1
    ratio = round(prefix / max(len(a_txt), len(b_txt), 1), 4)
    return {"exact": a_txt == b_txt and len(a_txt) > 0, "ratio": ratio, "chars": len(a_txt)}


class OpenAIClient:
    def __init__(self, base_url: str, model: str, timeout: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def _req(self, path: str, payload: dict[str, Any] | None = None, extra_headers: dict[str, str] | None = None) -> urllib.request.Request:
        headers = {"Content-Type": "application/json"}
        if extra_headers:
            headers.update(extra_headers)
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        return urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers)

    def health(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/health", timeout=2.0) as r:
                return r.status == 200
        except Exception:
            return False

    def models(self) -> dict[str, Any]:
        with urllib.request.urlopen(self._req("/v1/models"), timeout=15.0) as r:
            return json.loads(r.read().decode("utf-8"))

    def tokenize(self, content: str) -> list[int]:
        req = self._req("/tokenize", {"content": content})
        with urllib.request.urlopen(req, timeout=30.0) as r:
            return json.loads(r.read().decode("utf-8")).get("tokens", [])

    def completion_greedy(self, prompt: str, n_predict: int = 32, n_probs: int = 5) -> dict[str, Any]:
        payload = {
            "prompt": prompt,
            "n_predict": n_predict,
            "temperature": 0.0,
            "seed": 42,
            "n_probs": n_probs,
            "stream": False,
        }
        with urllib.request.urlopen(self._req("/completion", payload), timeout=self.timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def anthropic_stream(self, prompt: str, max_tokens: int = 32) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "messages": [{"role": "user", "content": prompt}],
        }
        req = self._req("/v1/messages", payload, extra_headers={"anthropic-version": "2023-06-01"})
        events: list[str] = []
        text_parts: list[str] = []
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", errors="replace").strip()
                if line.startswith("event:"):
                    events.append(line[6:].strip())
                elif line.startswith("data:"):
                    body = line[5:].strip()
                    if not body or body == "[DONE]":
                        continue
                    try:
                        ev = json.loads(body)
                    except json.JSONDecodeError:
                        continue
                    delta = ev.get("delta") or {}
                    if isinstance(delta, dict) and delta.get("text"):
                        text_parts.append(str(delta["text"]))
        text = "".join(text_parts).strip()
        ok = ("message_start" in events) and bool(text)
        return {"ok": ok, "events": events[:16], "text": text[:120]}

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 128,
        temperature: float = 0.6,
        tools: list[dict[str, Any]] | None = None,
        enable_thinking: bool = True,
        ignore_eos: bool = False,
        seed: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        if seed is not None:
            payload["seed"] = seed
        elif temperature == 0.0:
            payload["seed"] = 42
        if ignore_eos:
            payload["ignore_eos"] = True
        if tools:
            payload["tools"] = tools
        t0 = time.monotonic()
        t_first: float | None = None
        parts: list[str] = []
        rparts: list[str] = []
        tool_calls_acc: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
        usage: dict[str, Any] | None = None
        timings: dict[str, Any] | None = None

        with urllib.request.urlopen(self._req("/v1/chat/completions", payload), timeout=self.timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                ev = json.loads(body)
                if "usage" in ev and ev["usage"]:
                    usage = ev["usage"]
                if "timings" in ev and ev["timings"]:
                    timings = ev["timings"]
                choices = ev.get("choices") or []
                if not choices:
                    continue
                ch = choices[0]
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                if delta.get("reasoning_content"):
                    if t_first is None:
                        t_first = time.monotonic()
                    rparts.append(delta["reasoning_content"])
                if delta.get("content"):
                    if t_first is None:
                        t_first = time.monotonic()
                    parts.append(delta["content"])
                for tc in delta.get("tool_calls") or []:
                    if t_first is None:
                        t_first = time.monotonic()
                    idx = int(tc.get("index", 0))
                    entry = tool_calls_acc.setdefault(
                        idx, {"id": tc.get("id") or f"call_{idx+1}", "type": "function", "function": {"name": "", "arguments": ""}}
                    )
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["function"]["arguments"] += fn["arguments"]

        t_end = time.monotonic()
        pt = (usage or {}).get("prompt_tokens")
        ct = (usage or {}).get("completion_tokens")
        ttft = (t_first - t0) if t_first is not None else (t_end - t0)
        gen_s = (t_end - t_first) if (t_first is not None and t_end > t_first) else 0.0
        dec_tps = None
        if timings and timings.get("predicted_per_second"):
            dec_tps = float(timings["predicted_per_second"])
        elif ct and ct > 1 and gen_s > 0:
            dec_tps = (ct - 1) / gen_s
        return {
            "content": "".join(parts),
            "reasoning": "".join(rparts),
            "text": "".join(rparts) + "".join(parts),
            "tool_calls": [tool_calls_acc[k] for k in sorted(tool_calls_acc)],
            "finish_reason": finish_reason,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "cached_tokens": ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0),
            "ttft": ttft,
            "t0": t0,
            "t_end": t_end,
            "wall": t_end - t0,
            "decode_tps": dec_tps,
            "timings": timings,
        }


def run_benchmark(cfg: dict[str, Any], ledger_path: Path | None) -> tuple[int, dict[str, Any]]:
    if not cfg.get("attach") and not cfg.get("skip_idle_check"):
        idle, msg = bench_hy4.check_gpu_idle()
        if not idle:
            raise SystemExit(f"Preflight GPU idle check failed: {msg}")

    launch_cmd, env = bench_hy4.resolve_launch_config(cfg)
    log_path = Path(cfg.get("log_path", f"/tmp/dsv41_{cfg['name']}.log"))
    logf = log_path.open("w", encoding="utf-8")
    base_url = cfg.get("base_url", "http://127.0.0.1:8080")
    model = cfg.get("model", "deepseek-v4.1-flash")

    proc: subprocess.Popen[Any] | None = None
    if launch_cmd and not cfg.get("attach"):
        proc = subprocess.Popen(launch_cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, start_new_session=True)

    client = OpenAIClient(base_url, model)
    flags: list[str] = []
    watch = bench_hy4.MemWatch(
        proc.pid if proc else None,
        (lambda: proc.terminate()) if proc else (lambda: None),
        vram_cap_mib=float(cfg.get("vram_cap_mib", bench_hy4.VRAM_CAP_MIB)),
        ram_cap_gib=float(cfg.get("ram_cap_gib", bench_hy4.RAM_CAP_GIB)),
    )
    watch.start()

    startup_s: float | None = None
    hw_start: dict[str, Any] | None = None
    ttfts: list[float] = []
    c1_rates: list[float] = []
    c1_med: float | None = None
    sustained_tps: float | None = None
    sustained_tok: int | None = None
    conc_res: dict[str, Any] = {}
    prefill_res: dict[str, Any] = {}
    gates: dict[str, Any] = {}
    metrics_out: dict[str, Any] = {}
    m0: dict[str, float] = {}

    try:
        t0 = time.monotonic()
        deadline = t0 + float(cfg.get("startup_timeout_s", 1200.0))
        while time.monotonic() < deadline:
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(f"server exited early with {proc.returncode}; see {log_path}")
            if client.health():
                break
            time.sleep(0.5)
        else:
            raise RuntimeError("server startup timeout")
        startup_s = round(time.monotonic() - t0, 2)
        hw_start = bench_hy4.hardware_snapshot(proc.pid if proc else None)
        print(f"healthy in {startup_s}s pid={proc.pid if proc else 'attach'} rss={hw_start.get('proc_vmrss_gib')}GiB", flush=True)

        # Warmup
        client.chat_stream([{"role": "user", "content": "Say hi in one word."}], max_tokens=16, temperature=0.0, enable_thinking=False)
        m0 = bench_hy4.scrape_metrics(base_url)

        reps = int(cfg.get("reps", 6))
        max_dec = int(cfg.get("max_decode_tokens", 128))
        temp = float(cfg.get("temperature", 0.6))
        for i in range(reps):
            r = client.chat_stream(
                [{"role": "user", "content": f"[{i}] " + bench_hy4.PROMPTS[i % len(bench_hy4.PROMPTS)]}],
                max_tokens=max_dec,
                temperature=temp,
                enable_thinking=False,
            )
            if r["decode_tps"]:
                c1_rates.append(round(r["decode_tps"], 2))
            if bench_hy4.looping(r["text"]):
                flags.append("LOOP")
            ttfts.append(r["ttft"] * 1000.0)
        c1_med = round(statistics.median(c1_rates), 2) if c1_rates else None
        print(f"c1 median {c1_med} {c1_rates}", flush=True)

        if cfg.get("sustained_30s", False):
            rs = client.chat_stream(
                [{"role": "user", "content": "Write a comprehensive technical deep-dive into B-tree storage engines and WAL recovery."}],
                max_tokens=1024,
                temperature=0.6,
                enable_thinking=False,
                ignore_eos=True,
            )
            sustained_tps = round(rs["decode_tps"], 2) if rs["decode_tps"] else None
            sustained_tok = rs["completion_tokens"]
            print(f"sustained_30s {sustained_tps} tok={sustained_tok}", flush=True)

        for n in cfg.get("concurrencies", []):
            n = int(n)
            if n <= 1:
                continue
            with ThreadPoolExecutor(max_workers=n) as ex:
                rs = list(ex.map(
                    lambda idx: client.chat_stream(
                        [{"role": "user", "content": f"[c{n}-{idx}] " + bench_hy4.PROMPTS[idx % len(bench_hy4.PROMPTS)]}],
                        max_tokens=max_dec,
                        temperature=temp,
                        enable_thinking=False,
                    ),
                    range(n),
                ))
            tot_tok = sum((x["completion_tokens"] or 0) for x in rs)
            wall = max(x["t_end"] for x in rs) - min(x["t0"] for x in rs)
            conc_res[f"c{n}_aggregate"] = round(tot_tok / wall, 2) if wall > 0 else None
            conc_res[f"c{n}_per_stream"] = [round(x["decode_tps"] or 0.0, 2) for x in rs]
            print(f"c{n} aggregate {conc_res[f'c{n}_aggregate']} {conc_res[f'c{n}_per_stream']}", flush=True)

        # Prefill checks with unique cold random prefix
        for tgt in cfg.get("prefill_lengths", []):
            doc, _ = bench_hy4.build_needle_document(int(tgt), seed=9000 + int(tgt), needles=1)
            rp = client.chat_stream(
                [{"role": "user", "content": doc + "\nReply with OK."}],
                max_tokens=8,
                temperature=0.0,
                enable_thinking=False,
            )
            pt = rp["prompt_tokens"] or int(tgt)
            ptps = round(pt / rp["ttft"], 1) if rp["ttft"] > 0 else None
            prefill_res[f"prefill_{tgt}"] = ptps
            prefill_res[f"prefill_{tgt}_tokens"] = pt
            prefill_res[f"prefill_{tgt}_ttft_ms"] = round(rp["ttft"] * 1000.0, 1)
            print(f"prefill ~{tgt}: {ptps} tok/s ({pt} tok, ttft={round(rp['ttft']*1000,1)} ms)", flush=True)

        # Gates
        if cfg.get("run_gates", True):
            mids = [x["id"] for x in client.models().get("data", [])]
            gates["load"] = {"ok": len(mids) > 0, "models": mids}

            rc = client.chat_stream([{"role": "user", "content": "Reply with exactly HELLO."}], max_tokens=64, temperature=0.0, enable_thinking=False)
            gates["chat"] = {"ok": bool(rc["content"].strip()), "finish_reason": rc["finish_reason"], "ct": rc["completion_tokens"]}

            rr = client.chat_stream([{"role": "user", "content": "What is 27 * 43? Show reasoning briefly then answer."}], max_tokens=256, temperature=0.0, enable_thinking=True)
            gates["reasoning"] = {"ok": bool(rr["reasoning"].strip()) and bool(rr["content"].strip()), "r_chars": len(rr["reasoning"]), "c_chars": len(rr["content"])}

            tools = [{
                "type": "function",
                "function": {
                    "name": "lookup_secret",
                    "description": "Retrieve the verification token for a key.",
                    "parameters": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]},
                },
            }]
            rt1 = client.chat_stream([{"role": "user", "content": "Call lookup_secret with key='alpha' and report the exact token returned."}], max_tokens=256, temperature=0.0, tools=tools, enable_thinking=False)
            tc_ok = False
            if rt1["tool_calls"]:
                tc = rt1["tool_calls"][0]
                rt2 = client.chat_stream(
                    [
                        {"role": "user", "content": "Call lookup_secret with key='alpha' and report the exact token returned."},
                        {"role": "assistant", "content": rt1["content"] or None, "tool_calls": rt1["tool_calls"]},
                        {"role": "tool", "tool_call_id": tc["id"], "content": json.dumps({"token": "TIBERIUS-7741"})},
                    ],
                    max_tokens=128,
                    temperature=0.0,
                    tools=tools,
                    enable_thinking=False,
                )
                tc_ok = "TIBERIUS-7741" in (rt2["content"] + rt2["text"])
            gates["tools"] = {"ok": tc_ok, "called": bool(rt1["tool_calls"]), "round_trip": tc_ok}

            if cfg.get("run_anthropic", False):
                try:
                    r_ant = client.anthropic_stream("Reply with OK.", max_tokens=32)
                    gates["anthropic_sse"] = r_ant
                    if not r_ant["ok"]:
                        flags.append("GATE_ANTHROPIC_FAIL")
                except Exception as exc:
                    gates["anthropic_sse"] = {"ok": False, "error": repr(exc)}
                    flags.append("GATE_ANTHROPIC_FAIL")

            nd_out = []
            for idx, nt in enumerate(cfg.get("needle_contexts", [])):
                doc, codes = bench_hy4.build_needle_document(int(nt), seed=101 + idx, needles=3)
                rnd = client.chat_stream([{"role": "user", "content": doc}], max_tokens=256, temperature=0.0, enable_thinking=False)
                found = sum(1 for c in codes if c in rnd["text"])
                nd_out.append({"target_tokens": nt, "prompt_tokens": rnd["prompt_tokens"], "ttft_s": round(rnd["ttft"], 3), "found": found, "total": len(codes), "ok": found == len(codes)})
                if found != len(codes):
                    flags.append(f"NEEDLE_{nt}_FAIL")
            gates["needles"] = nd_out

            if cfg.get("run_radix", False):
                shared_doc, _ = bench_hy4.build_needle_document(260, seed=909, needles=1)
                r_cold = client.chat_stream([{"role": "user", "content": shared_doc}], max_tokens=32, temperature=0.0, enable_thinking=False)
                r_warm = client.chat_stream([{"role": "user", "content": shared_doc + " Summarize in 1 sentence."}], max_tokens=32, temperature=0.0, enable_thinking=False)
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

            if not cfg.get("skip_greedy", False):
                eq_prompt = bench_hy4.PROMPTS[0]
                g1 = client.chat_stream([{"role": "user", "content": eq_prompt}], max_tokens=96, temperature=0.0, enable_thinking=False, seed=42)
                g2 = client.chat_stream([{"role": "user", "content": eq_prompt}], max_tokens=96, temperature=0.0, enable_thinking=False, seed=42)
                gm = greedy_match_summary(g1["text"], g2["text"])
                gates["greedy_repeat"] = gm
                if not gm["exact"]:
                    flags.append("GATE_GREEDY_DRIFT")

            if not gates["load"]["ok"]:
                flags.append("GATE_LOAD_FAIL")
            if not gates["chat"]["ok"]:
                flags.append("GATE_CHAT_FAIL")
            if not gates["reasoning"]["ok"]:
                flags.append("GATE_REASONING_FAIL")
            if not gates["tools"]["ok"]:
                flags.append("GATE_TOOLS_FAIL")

        m1 = bench_hy4.scrape_metrics(base_url)
        if m0 or m1:
            metrics_out = bench_hy4.metrics_delta(m0, m1)
    except Exception as exc:
        flags.append(f"ERROR:{exc!r}")
    finally:
        hw_end = bench_hy4.hardware_snapshot(proc.pid if proc else None)
        watch.stop_ev.set()
        vram_peak = max(watch.peak_vram_mib, float((hw_end.get("gpu") or {}).get("vram_used_mib") or 0.0))
        opt_max = hw_end.get("optane_max_media_c") or 0.0
        dimm_max = hw_end.get("ddr4_dimm_max_c") or 0.0
        if watch.tripped_reason:
            flags.append(f"MEM_CAP:{watch.tripped_reason}")
        if vram_peak > float(cfg.get("vram_cap_mib", bench_hy4.VRAM_CAP_MIB)):
            flags.append("VRAM_CAP_EXCEEDED")
        if not hw_end.get("optane_all_ok", True) or opt_max >= 78.0:
            flags.append("OPTANE_THERMAL_OR_HEALTH")
        if dimm_max >= bench_hy4.DIMM_WARN_C:
            flags.append(f"THERMAL_DIMM_{dimm_max}C")

        rec = {
            "name": cfg["name"],
            "model": model,
            "base_url": base_url,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "startup_s": startup_s,
            "ttft_short_ms": round(statistics.median(ttfts), 1) if ttfts else None,
            "c1_decode": c1_med,
            "c1_all": c1_rates,
            "sustained_c1_decode": sustained_tps,
            "sustained_c1_tokens": sustained_tok,
            **conc_res,
            **prefill_res,
            "peak_vram_mib": round(vram_peak, 1),
            "peak_sys_ram_gib": round(watch.peak_used_ram_gib, 2),
            "peak_rss_gib": round(watch.peak_rss_gib, 2),
            "peak_anon_gib": round(watch.peak_anon_gib, 2),
            "gates": gates,
            "metrics": metrics_out,
            "hw_start": hw_start,
            "hw_end": hw_end,
            "flags": sorted(set(flags)),
            "ok": len(flags) == 0,
        }
        print(json.dumps(rec, indent=2), flush=True)
        if ledger_path:
            ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with ledger_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except Exception:
                proc.kill()
        logf.close()
    return (0 if rec["ok"] else 1), rec


def capture_oracle(base_url: str, out_path: Path) -> int:
    client = OpenAIClient(base_url, "deepseek-v4.1-flash")
    items = []
    for spec in ORACLE_PROMPTS:
        if spec["kind"] == "completion":
            toks = client.tokenize(spec["prompt"])
            comp = client.completion_greedy(spec["prompt"], n_predict=32, n_probs=5)
            items.append({
                "id": spec["id"],
                "prompt": spec["prompt"],
                "prompt_tokens": toks,
                "content": comp.get("content"),
                "completion_probabilities": comp.get("completion_probabilities"),
            })
        else:
            r = client.chat_stream(spec["messages"], max_tokens=64, temperature=0.0, enable_thinking=True)
            items.append({
                "id": spec["id"],
                "messages": spec["messages"],
                "reasoning": r["reasoning"],
                "content": r["content"],
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
            })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"captured": time.strftime("%Y-%m-%dT%H:%M:%S"), "items": items}, indent=2), encoding="utf-8")
    print(f"Saved oracle to {out_path} ({len(items)} items)")
    return 0


def _self_test() -> int:
    g_eq = greedy_match_summary("hello world", "hello world")
    assert g_eq["exact"] is True and g_eq["ratio"] == 1.0, g_eq
    g_diff = greedy_match_summary("hello world", "hello there")
    assert g_diff["exact"] is False and 0.4 < g_diff["ratio"] < 0.7, g_diff

    m = bench_hy4.metrics_delta(
        {"ti_vram_expert_hits_total": 100.0, "ti_cpu_expert_misses_total": 50.0},
        {"ti_vram_expert_hits_total": 300.0, "ti_cpu_expert_misses_total": 150.0},
    )
    assert m["vram_hit_pct"] == 66.67, m

    with tempfile.TemporaryDirectory(prefix="bench_dsv41_test_") as td:
        tmp = Path(td)
        lp = tmp / "dsv41_ledger.jsonl"
        lp.write_text("\n".join([
            json.dumps({"name": "ctl-a", "ok": True, "c1_decode": 28.0, "c4_aggregate": 50.0, "prefill_4096": 490.0, "prefill_32000": 455.0}),
            json.dumps({"name": "cand", "ok": True, "c1_decode": 31.2, "c4_aggregate": 54.0, "prefill_4096": 495.0, "prefill_32000": 460.0}),
            json.dumps({"name": "ctl-b", "ok": True, "c1_decode": 28.2, "c4_aggregate": 50.1, "prefill_4096": 491.0, "prefill_32000": 456.0}),
            json.dumps({"name": "bad", "ok": True, "c1_decode": 31.2, "c4_aggregate": 45.0, "prefill_4096": 495.0, "prefill_32000": 460.0}),
        ]) + "\n", encoding="utf-8")

        v_ok = bench_hy4.evaluate_ab(lp, "ctl-a", "cand", "ctl-b", "c1_decode")
        assert v_ok["accepted"] is True, v_ok
        v_bad = bench_hy4.evaluate_ab(lp, "ctl-a", "bad", "ctl-b", "c1_decode")
        assert v_bad["accepted"] is False and v_bad["regressions"], v_bad
        assert bench_hy4.show_ledger(lp) == 0

        cmd, env = bench_hy4.resolve_launch_config(
            {"launch_cmd": ["ti-server", "--gguf", "/data/model.gguf"], "env": {"TI_DSV41_SPEC_MODE": "suffix", "TI_DSV41_DSPARK_GGUF": "${TI_DSV41_DSPARK_GGUF:-}"}},
            environ={"TI_SERVER_BIN": "/opt/bin/ti-server", "PATH": ""},
            repo_root=tmp,
        )
        assert cmd[0] == "/opt/bin/ti-server" and env["TI_DSV41_SPEC_MODE"] == "suffix" and "TI_DSV41_DSPARK_GGUF" not in env

        fp = tmp / "FRONTIER.jsonl"
        entry = bench_hy4.export_to_frontier(
            {
                "name": "dsv41-selftest",
                "model": "deepseek-v4.1-flash",
                "ok": True,
                "c1_decode": 30.0,
                "c4_aggregate": 54.0,
                "prefill_4096": 500.0,
                "prefill_32000": 460.0,
                "peak_vram_mib": 20800.0,
            },
            frontier_path=fp,
            track="dsv41-iq2xxs",
            commit="beef123",
            status="baseline",
            render_md=True,
        )
        assert entry["score"] == 36.0, entry

    print("bench_dsv41 self-test PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="tiberius-infer DeepSeek-V4.1-Flash benchmark, A/B & oracle harness")
    ap.add_argument("--self-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    p_run = sub.add_parser("run")
    p_run.add_argument("--config", required=True)
    p_run.add_argument("--ledger", default="dsv41_ledger.jsonl")
    p_run.add_argument("--frontier", default=None, help="Optional FRONTIER.jsonl path to export run")
    p_run.add_argument("--track", default="dsv41-iq2xxs", help="Frontier track name when --frontier is set")
    p_run.add_argument("--commit", default="local", help="Git commit SHA when --frontier is set")
    p_run.add_argument("--frontier-status", choices=("baseline", "accepted", "rejected"), default="accepted")
    p_run.add_argument("--notes", default="")

    p_ab = sub.add_parser("ab")
    p_ab.add_argument("--ledger", default="dsv41_ledger.jsonl")
    p_ab.add_argument("--ctl-a", required=True)
    p_ab.add_argument("--cand", required=True)
    p_ab.add_argument("--ctl-b", required=True)
    p_ab.add_argument("--metric", default="c1_decode")

    p_show = sub.add_parser("show")
    p_show.add_argument("ledger", nargs="?", default="dsv41_ledger.jsonl")

    p_or = sub.add_parser("oracle")
    p_or.add_argument("--base-url", default="http://127.0.0.1:8080")
    p_or.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    if args.cmd == "show":
        return bench_hy4.show_ledger(Path(args.ledger))
    if args.cmd == "ab":
        v = bench_hy4.evaluate_ab(Path(args.ledger), args.ctl_a, args.cand, args.ctl_b, args.metric)
        print(json.dumps(v, indent=2))
        return 0 if v["accepted"] else 1
    if args.cmd == "run":
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        rc, rec = run_benchmark(cfg, Path(args.ledger))
        if args.frontier:
            st = args.frontier_status if rec.get("ok") else "rejected"
            bench_hy4.export_to_frontier(
                rec,
                frontier_path=Path(args.frontier),
                track=args.track,
                commit=args.commit,
                status=st,
                notes=args.notes,
                render_md=True,
            )
        return rc
    if args.cmd == "oracle":
        return capture_oracle(args.base_url, Path(args.out))
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
