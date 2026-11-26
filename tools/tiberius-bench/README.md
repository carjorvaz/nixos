# Tiberius Inference Benchmark & Qualification Harness

Engine-agnostic benchmark and acceptance-gate harness implementing
[`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill)
(`SKILL.md`, `methodology.md`, `publishing.md`) using Python 3.12+ standard library only.

## Features (`bench.py`)

- **Usage-based token counting**: always uses `stream_options: {"include_usage": true}` (`usage.completion_tokens`, `usage.prompt_tokens`), never SSE chunk counts.
- **Controlled `c=1` decode**: fixed 6-prompt panel (`PROMPTS`), warm-up discarded, `>= 6` reps, median reported alongside all samples.
- **Concurrent `c=N` decode**: `ThreadPoolExecutor(N)` aggregate wall-clock tok/s (`sum(completion_tokens) / (max(t_end) - min(t0))`).
- **Cold unique prefill**: 4K / 32K / 128K (`4096,32768,131072`) with unique `time.time_ns()` prefix so prefix cache cannot hit.
- **Qualification gates**: `/v1/models` load, chat stop finish, reasoning/thinking separation, full `tool_calls` round-trip, 50% & 100% context 3-needle retrieval, and greedy equivalence (`--baseline-url` or repeat determinism).
- **Safety & drift detection**: repeated 8-gram loop detector (`LOOP`), GPU (`nvidia-smi`), Optane (`ndctl list -DH`), and host RAM (`/proc/meminfo`) snapshots at start and end of every run, appended to `ledger.jsonl`.
- **Interleaved A/B verdict (`bench.py ab`)**: checks `Control A -> Candidate -> Control B` so a candidate is accepted only if it beats both adjacent controls without regressing other metrics by `> 3%`.

## Quick Verification (Local, No Server)

```bash
python3 -m py_compile tools/tiberius-bench/bench.py
python3 tools/tiberius-bench/bench.py --self-test
```

## Controlled Baselines on `tiberius`

> **Methodology rules (non-negotiable)**:
> 1. Run one GPU job at a time (stop `tiberius-strata.service` or run against a dedicated isolated port after stopping production).
> 2. Measure `Control A -> Candidate -> Control B` back-to-back on the same day.
> 3. Keep `tiberius` on AC power (`--require-ac`), verify Optane temps via `ndctl list -DH`, and inspect `hw_start`/`hw_end` in `ledger.jsonl`.

### 1. `Qwen3.8-Flash-Next IQ3_S` (`strata`, `c=1` & `--batch 4`)

Staged model shards:
- `/optane-pool/models/qwen38-gsq-rco/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`
- `/optane-pool/models/qwen38-gsq-rco/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf`

Run `c=1` baseline (existing `tiberius-strata` or isolated `strata` serve config without `--batch`):

```bash
python3 tools/tiberius-bench/bench.py run \
  --name qwen38-iq3s-c1 \
  --base-url http://127.0.0.1:8081 \
  --model qwen3.8-flash-next-iq3_s \
  --reps 6 --concurrency 1 \
  --prefill-lengths 4096,32768,131072 \
  --context-length 131072 \
  --require-ac \
  --ledger /optane-pool/bench/ledger.jsonl
```

Run `--batch 4` baseline (launch `strata` via `server.py` with `"--batch", "4"` in `args` and `--resident-budget-gib 96` on 156 GiB RAM):

```bash
python3 tools/tiberius-bench/bench.py run \
  --name qwen38-iq3s-batch4 \
  --base-url http://127.0.0.1:8089 \
  --model qwen3.8-flash-next-iq3_s \
  --reps 6 --concurrency 4 \
  --prefill-lengths 4096,32768,131072 \
  --context-length 131072 \
  --require-ac \
  --ledger /optane-pool/bench/ledger.jsonl
```

### 2. `Hy4-Flash SQ-96` and `SQ-128` (`pkgs/strata-hy4`, `0.1.67`)

Staged model files:
- `/optane-pool/models/hy4-flash/Hy4-Flash-SQ-128.strata` (113.65 GB)
- `/optane-pool/models/hy4-flash/Hy4-Flash-SQ-96.strata` (89.58 GB)
- `/optane-pool/models/hy4-flash/Hy4-Flash-Engram-Q8.strata` (67.58 GB)

Note: `strata-hy4` serves one request at a time (no `--batch` / continuous batching yet), so benchmark with `--concurrency 1` (and use `--skip-cn` or `--concurrency 1`). `HY4_VCACHE_FRAC=0.35` reserves 65% static VRAM for hot-ranked experts and 35% adaptive vcache slabs so mixed-precision packs (`SQ-96`/`SQ-128`) do not waste VRAM on uniform max-sized slots.

**SQ-128** (closest to BF16; ~13 GiB VRAM + ~93 GiB RAM = 100% RAM+VRAM resident on 156 GiB DDR4):

```bash
# In strata-hy4-sq128.json for terminal/serve/server.py:
#   "exe": "/nix/store/<strata-hy4>/bin/strata-hy4",
#   "arch": "hy4flash",
#   "drafting": "dfly2",
#   "env": { "HY4_VCACHE_FRAC": "0.35" },
#   "args": [
#     "--native", "/optane-pool/models/hy4-flash/Hy4-Flash-SQ-128.strata",
#     "--engram", "/optane-pool/models/hy4-flash/Hy4-Flash-Engram-Q8.strata",
#     "--kv", "q8", "--draft", "dfly2", "--max-context", "131072",
#     "--session-reuse", "1", "--ram-experts-gb", "120",
#     "--conversation-cache-dir", "/optane-pool/hy4-convcache",
#     "--conversation-cache-gib", "40"
#   ]

python3 tools/tiberius-bench/bench.py run \
  --name hy4-sq128-c1 \
  --base-url http://127.0.0.1:8089 \
  --model hy4-flash-sq-128 \
  --reps 6 --concurrency 1 \
  --prefill-lengths 4096,32768,131072 \
  --context-length 131072 \
  --require-ac \
  --ledger /optane-pool/bench/ledger.jsonl
```

**SQ-96** (~13 GiB VRAM + ~70 GiB RAM, leaving ~75 GiB RAM free for Engram/OS page cache):

```bash
# Same server.py config with:
#   "--native", "/optane-pool/models/hy4-flash/Hy4-Flash-SQ-96.strata",
#   "--ram-experts-gb", "96"

python3 tools/tiberius-bench/bench.py run \
  --name hy4-sq96-c1 \
  --base-url http://127.0.0.1:8089 \
  --model hy4-flash-sq-96 \
  --reps 6 --concurrency 1 \
  --prefill-lengths 4096,32768,131072 \
  --context-length 131072 \
  --require-ac \
  --ledger /optane-pool/bench/ledger.jsonl
```

### 3. `Inkling-2-Mini SQ-15` (`strata-inkling --parallel 8`)

`strata-inkling` supports 1..64 continuous-batching slots (`--parallel 8`). Benchmark at both `c=1` and `c=8` (plus `c=4` for cross-engine comparison):

```bash
# Start strata-inkling behind terminal/serve/server.py with:
#   strata-inkling --serve --native /optane-pool/models/inkling2/Inkling-2-Mini-SQ-15.strata \
#     --max-context 131072 --parallel 8 --kv k8v8 --draft auto

python3 tools/tiberius-bench/bench.py run \
  --name inkling2-sq15-p8-c4 \
  --base-url http://127.0.0.1:8089 \
  --model inkling-2-mini-sq-15 \
  --reps 6 --concurrency 4 \
  --prefill-lengths 4096,32768,131072 \
  --context-length 131072 \
  --require-ac \
  --ledger /optane-pool/bench/ledger.jsonl

python3 tools/tiberius-bench/bench.py run \
  --name inkling2-sq15-p8-c8 \
  --base-url http://127.0.0.1:8089 \
  --model inkling-2-mini-sq-15 \
  --reps 6 --concurrency 8 \
  --skip-prefill --skip-gates \
  --require-ac \
  --ledger /optane-pool/bench/ledger.jsonl
```

### 4. Inspecting the Ledger & Evaluating Interleaved A/B Runs

```bash
python3 tools/tiberius-bench/bench.py show /optane-pool/bench/ledger.jsonl
python3 tools/tiberius-bench/bench.py ab \
  --ledger /optane-pool/bench/ledger.jsonl \
  --ctl-a hy4-sq96-ctl-a \
  --cand hy4-sq96-cand \
  --ctl-b hy4-sq96-ctl-b \
  --metric c1_decode
```
