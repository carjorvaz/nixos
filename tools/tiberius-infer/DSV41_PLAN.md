# `DeepSeek-V4.1-Flash` Experiment Plan & Hill-Climb Log (`DSV41_PLAN.md`)

> Follows [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) (`SKILL.md` §1–§3, `methodology.md`, `levers.md`, `publishing.md`).
> Companion docs: [`DSV41_THEORY.md`](./DSV41_THEORY.md) · Ledger: [`dsv41_ledger.jsonl`](./dsv41_ledger.jsonl).

## Target & Constraints
- **Model**: `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF` `IQ2_XXS` (`138.24 GB` backbone on `/data/models/dsv41-iq2xxs/`, `110.60 GB` `Engram-IQ4_NL` shard 6 on `/optane-pool/models/dsv41-iq2xxs/` `fsdax`).
- **Stage 1 (Baseline Engine + Oracle)**: Build `ewhacc/tandem.cpp` v0.5.2 (`CUDA sm_75`, `0` VBMI), verify full shard SHA-256, measure `cold`, `warm` (`hot.txt` + `share-tune.tsv`), and concurrent (`-np 4`) baselines via `scripts/bench_dsv41.py`, and capture `/optane-pool/dsv41-oracle/oracle.json`.
- **Stage 2 (`ti-dsv41` Native Rust Engine)**: After Stage 1 baselines + bottleneck attribution are logged, design and optimize native `tiberius-infer` GGUF (`deepseek41` + `IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ4_NL`) to beat `tandem.cpp` across interleaved A/B triads (`c1`, `c4`, `c8`, `4K`/`32K` prefill, all 6 clean-build NixOS gates).
- **Safety Caps**: `VRAM <= 21,504 MiB`, `SysRAM <= 145.0 GiB`, Optane `< 78 °C` (`5/5 ok`), DIMM `< 80 °C`, `32K 3/3` needles, `0` VBMI opcodes, never delete `Hy4-Flash` or `Qwen3.8`, never pass `-lm none` with `103 GiB` Engram shard.

## Milestones

| Date | Stage | Run / Commit | `c1` | `c4` agg | `4K` / `32K` prefill | Key Notes / Verdict |
|---|---|---|---:|---:|---|---|
| 2026-11-28 | Setup | Shard 1..6 verify + `tandem.cpp` build | — | — | — | `8d077f9` (`f5222f25c`) `CUDA sm_75`, `vbmi=0`; all 6 GGUF SHA-256 `OK`; dense `5.74 GiB`, routed `123.00 GiB`, Engram `103.00 GiB` |
| 2026-11-28 | Stage 1 | `tandem-iq2xxs-cold` | `18.26` | — | `277.7` / `392.1` | **PASS** (`flags=[]`); sust `19.20` (1024 tok); `20,738 MiB` VRAM, `142.98 GiB` SysRAM, Optane `63 °C`, all 6 gates + `32K 3/3` needles; hit `64.05%` (`11.21 GiB` cache) |
| 2026-11-28 | Stage 1 | `tandem-iq2xxs-warm` | `18.49` | — | `276.2` / `390.9` | **PASS** (`flags=[]`); sust `18.84` (1024 tok); `20,758 MiB` VRAM, `142.92 GiB` SysRAM, Optane `67 °C`, all 6 gates + `32K 3/3`; hit `63.92%`, hot list saved |
| 2026-11-28 | Stage 1 | `tandem-iq2xxs-np4` | `18.15` | `18.23` (`[5.33×4]`) | `280.6` / — | **PASS** (`flags=[]`); `20,972 MiB` VRAM, `142.35 GiB` SysRAM, Optane `67 °C`; hit `55.05%`, `19.8%` multi-tok CPU kernels (`0%` c4 aggregate speedup over c1) |
| 2026-11-28 | Stage 1 | Oracle capture | — | — | — | Deterministic reference (`--moe-cache-mib 0`, `PIN_EXPS=0`) saved at `/optane-pool/dsv41-oracle/oracle.json` (`3` items) |

## Stage 1 Bottleneck Attribution (`tandem.cpp` v0.5.2 Telemetry)

1. **Startup & Memory Headroom Tightness (`428–433s` load, `142.98 / 145.0 GiB` SysRAM):** `LLAMA_MOE_PIN_EXPS=auto` reads and pins all `123.00 GiB` routed experts into anonymous hugepages (`400s`), duplicating the `~11.2 GiB` GPU-cached experts in host RAM and leaving only `~2 GiB` below the `145.0 GiB` SysRAM cap (`tiberius` total `156.86 GiB`). Meanwhile, forcing `LLAMA_MOE_PIN_EXPS=0` + `LLAMA_MOE_ARENA_MIB=auto` (`reserve=16 GiB`) fell back to compressed-ZFS `O_DIRECT` misses (`5.7 tok/s` c1). Target for Stage 2: exclusive GPU+pinned-RAM placement (evicted VRAM experts resident once, or zero-duplication layout) cutting startup & RAM overhead.
2. **CPU Dequant Throughput on Cascade Lake without VBMI (`16.75–16.94 GB/s`, `24%` of `70.7 GB/s` DDR4):** `tandem.cpp` measures `16.94 GB/s` (`446–456 us/expert` across 11 threads) on `IQ1_M`/`IQ2_XXS`/`IQ2_XS`, giving `hybrid auto share = 0.25` vs `12.19 GB/s` PCIe Gen3 x16. In single-stream decode (`c1`), `sync = 1,164–1,170 us/layer` (`46.8 ms/tok` across 40 layers) + `146–206 us/layer` GPU waiting on CPU caps decode at `~18.3–19.2 tok/s`.
3. **Zero Concurrent Batch Scaling (`c4_aggregate = 18.23 tok/s` vs `c1 = 18.15 tok/s`):** At `ubatch = 4` (`-np 4`), `384`-expert routing drops decode hit rate from `64.05% -> 55.05%` and only `19.8%` of CPU calls hit multi-token kernels (`1.00 tokens/expert`), inflating `sync = 1,600 us/layer` and `CPU job = 1,194 us/layer`. Target for Stage 2: fast non-VBMI `AVX-512` multi-token `IQ1_M`/`IQ2_XXS`/`IQ2_XS` kernels + reduced per-layer barrier latency to unlock true `c4`/`c8` scaling.
4. **Long-Context Prefill (`277–281 tok/s` at `4K`, `391–392 tok/s` at `32K`):** `MoE layer streaming` stays off because `2 × 3,746 MiB` staging exceeds free VRAM beside the cache under margin `2560 MiB`, forcing `slot lending` (`2,960 MiB` lent) and `prefill share` with `6.7–7.1 ms/layer` GPU stalls (`73.0–73.2 s` TTFT at `~28.6K` tokens). Target for Stage 2: smaller pipelined double-buffer streaming / partial layer staging + fast CPU prefill dequant.
