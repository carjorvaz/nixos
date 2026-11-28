#!/usr/bin/env python3
"""Live benchmark, 6-gate, and oracle harness for DeepSeek-V4.1-Flash on tiberius."""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# Reuse hardware telemetry and needle builder helpers from bench_hy4.py.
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


class OpenAIClient:
    def __init__(self, base_url: str, model: str, timeout: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def _req(self, path: str, payload: dict[str, Any] | None = None) -> urllib.request.Request:
        headers = {"Content-Type": "application/json"}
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

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 128,
        temperature: float = 0.6,
        tools: list[dict[str, Any]] | None = None,
        enable_thinking: bool = True,
        ignore_eos: bool = False,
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
        if temperature == 0.0:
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


def run_benchmark(cfg: dict[str, Any], ledger_path: Path | None) -> int:
    launch_cmd = cfg["launch_cmd"]
    log_path = Path(cfg.get("log_path", f"/tmp/dsv41_{cfg['name']}.log"))
    env = os.environ.copy()
    env.update({str(k): str(v) for k, v in cfg.get("env", {}).items()})
    logf = log_path.open("w")
    proc = subprocess.Popen(launch_cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
    client = OpenAIClient(cfg["base_url"], cfg.get("model", "dsv41"))
    flags: list[str] = []
    watch = bench_hy4.MemWatch(
        proc.pid,
        lambda: proc.terminate(),
        vram_cap_mib=float(cfg.get("vram_cap_mib", bench_hy4.VRAM_CAP_MIB)),
        ram_cap_gib=float(cfg.get("ram_cap_gib", bench_hy4.RAM_CAP_GIB)),
    )
    watch.start()
    try:
        t0 = time.monotonic()
        deadline = t0 + float(cfg.get("startup_timeout_s", 1200.0))
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited early with {proc.returncode}; see {log_path}")
            if client.health():
                break
            time.sleep(1.0)
        else:
            raise RuntimeError("server startup timeout")
        startup_s = round(time.monotonic() - t0, 2)
        hw_start = bench_hy4.hardware_snapshot(proc.pid)
        print(f"healthy in {startup_s}s pid={proc.pid} rss={hw_start.get('proc_vmrss_gib')}GiB", flush=True)

        # Warmup
        client.chat_stream([{"role": "user", "content": "Say hi in one word."}], max_tokens=16, temperature=0.0, enable_thinking=False)

        c1_rates: list[float] = []
        ttfts: list[float] = []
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
            ttfts.append(r["ttft"] * 1000.0)
        c1_med = round(statistics.median(c1_rates), 2) if c1_rates else None
        print(f"c1 median {c1_med} {c1_rates}", flush=True)

        sustained_tps = None
        sustained_tok = None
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

        conc_res: dict[str, Any] = {}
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
        prefill_res: dict[str, Any] = {}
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
        gates: dict[str, Any] = {}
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

            nd_out = []
            for idx, nt in enumerate(cfg.get("needle_contexts", [])):
                doc, codes = bench_hy4.build_needle_document(int(nt), seed=101 + idx, needles=3)
                rnd = client.chat_stream([{"role": "user", "content": doc}], max_tokens=256, temperature=0.0, enable_thinking=False)
                found = sum(1 for c in codes if c in rnd["text"])
                nd_out.append({"target_tokens": nt, "prompt_tokens": rnd["prompt_tokens"], "ttft_s": round(rnd["ttft"], 3), "found": found, "total": len(codes), "ok": found == len(codes)})
                if found != len(codes):
                    flags.append(f"NEEDLE_{nt}_FAIL")
            gates["needles"] = nd_out

            if not gates["load"]["ok"]:
                flags.append("GATE_LOAD_FAIL")
            if not gates["chat"]["ok"]:
                flags.append("GATE_CHAT_FAIL")
            if not gates["reasoning"]["ok"]:
                flags.append("GATE_REASONING_FAIL")
            if not gates["tools"]["ok"]:
                flags.append("GATE_TOOLS_FAIL")
    except Exception as exc:
        flags.append(f"ERROR:{exc!r}")
        if "startup_s" not in locals():
            startup_s = None
        if "hw_start" not in locals():
            hw_start = None
        if "ttfts" not in locals():
            ttfts = []
        if "c1_rates" not in locals():
            c1_rates = []
        if "c1_med" not in locals():
            c1_med = None
        if "sustained_tps" not in locals():
            sustained_tps = None
        if "sustained_tok" not in locals():
            sustained_tok = None
        if "conc_res" not in locals():
            conc_res = {}
        if "prefill_res" not in locals():
            prefill_res = {}
        if "gates" not in locals():
            gates = {}
    finally:
        hw_end = bench_hy4.hardware_snapshot(proc.pid)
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
            "hw_start": hw_start,
            "hw_end": hw_end,
            "flags": flags,
            "ok": len(flags) == 0,
        }
        print(json.dumps(rec, indent=2), flush=True)
        if ledger_path:
            with ledger_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except Exception:
                proc.kill()
        logf.close()
    return 0 if rec["ok"] else 1


def capture_oracle(base_url: str, out_path: Path) -> int:
    client = OpenAIClient(base_url, "dsv41")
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
    out_path.write_text(json.dumps({"captured": time.strftime("%Y-%m-%dT%H:%M:%S"), "items": items}, indent=2))
    print(f"Saved oracle to {out_path} ({len(items)} items)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--config", required=True)
    p_run.add_argument("--ledger", default="dsv41_ledger.jsonl")
    p_or = sub.add_parser("oracle")
    p_or.add_argument("--base-url", default="http://127.0.0.1:8080")
    p_or.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "run":
        return run_benchmark(json.loads(Path(args.config).read_text()), Path(args.ledger))
    return capture_oracle(args.base_url, Path(args.out))


if __name__ == "__main__":
    raise SystemExit(main())
