# `tiberius-infer` Experiment Plan & Hill-Climb Log (`PLAN.md`)

> Follows [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) (`SKILL.md` §1–§3, `references/methodology.md`, `references/levers.md`, `references/publishing.md`).
> Companion docs: [`ARCHITECTURE.md`](./ARCHITECTURE.md) · [`THEORY.md`](./THEORY.md).

---

## Completed Milestones (Phases 0–2)

| Date | Commit | Experiment / Milestone | Key Live Measurement on `tiberius` | Verdict |
|---|---|---|---|---|
| 2026-11-26 | `b73e829` | Phase 0 `ti-roofline` + `sm75_moe_bench` | 5-ch DDR4 `70.70 GB/s`; Optane 4K `MAP_SHARED` `16.48 GB/s` vs `O_DIRECT` `11.05 GB/s` (`+49%`); `ti-cpu` 1T `Q8_1×INT4` `22.43 GB/s` (`5.97×`); `sm_75` `hmma` `106.09 TFLOPS`, `__dp4a` `M=1..16` `0.054→0.264 ms` (`1,214 GB/s` amortized) | **PASS** |
| 2026-11-26 | `80c5adc` | Phase 1a `ti-format` + `ti-engram` | Verified real `Hy4-Flash-SQ-128.strata` + `SQ-96.strata` + `Engram-Q8.strata` (`16,500,161` pages); `ti-engram` `6.60 µs/tok` batched (`9.70M row/s`), `11.40 µs/tok` `c=1` | **PASS** |
| 2026-11-27 | `f9c357e` / `d1bdda6` | Phase 1b `ti-cpu` + `ti-cuda` smoke | 41L `SQ-128` `ti-cpu-bench`: `rel_l2=4.083e-5`, `12.81 / 13.55 / 14.52 agg tok/s` (`M=1/4/8`), `0` VBMI / `864` `vpdpbusd`; `ti-cuda-smoke`: `max_abs_err=3.576e-7`, `9.85 µs` CUDA Graph replay | **PASS** |
| 2026-11-27 | `a8353c5` | Phase 2 `ti-hy4` 42L CPU parity + `sm_75` trunk bench | `ti-hy4-parity --mmap-experts --kv-q8 --fp16-act`: `88/88` hooks vs `/optane-pool/hy4-oracle`, **`8/8` greedy tokens** `[120029, 3354, 298, 2643, 688, 737, 8933, 10784]`, `VmRSS=8.89/9.78 GiB`; `ti-cuda-trunk-bench`: `rel_l2 <= 1.17e-5`, projected 42L GPU trunk `13.88 / 22.83 / 34.85 ms` (`72.0 / 175.2 / 229.6 agg tok/s`) | **PASS** |
| 2026-11-27 | Milestone A | `ti-server` `--verify-tokenizer` + `--mock` + `sm_75` PTX | `cargo test --release --workspace` **27/27** (`0` warnings); `0` VBMI / `864` `vpdpbusd`; `0` `sm_80+` across all 5 `.cu` PTX files; `--verify-tokenizer` exact `8/8` match to `oracle_gen8`; `--mock` HTTP/SSE + `SIGTERM` drain `PASS` | **PASS** |
| 2026-11-27 | Milestone B1 | `ti-hy4-parity --gpu` (`--vram-experts-mib 0` & `10240`) | `vram=0`: `7,365.8 MiB` VRAM, `cos=0.988648`, **`8/8` parity**; `vram=10240`: `17,605.8 MiB` VRAM (`2,124` experts), `cos=0.990239`, **`8/8` parity**; clean exit (`0 MiB` leaked) | **PASS** |
| 2026-11-27 | Milestone B2 | Live `ti-server` (`SQ-128`, `--vram-experts-mib 11264`, `2,336` experts, `18.31 GiB` VRAM) | **`c=1 = 8.49 tok/s`** (`+6.4%` vs `strata-hy4` plain `7.98`), **`c=4 = 11.54 tok/s`** (`+35.9%`), **`c=8 = 14.10 tok/s`** (`+66.1%`, **`1.51×`** `strata-hy4` `DFly2` `9.34`); `4K` needle **`3/3`**, `greedy_equivalence` **`1.0` (`554/554`)**, Anthropic SSE `PASS`, `tools` (`lookup_secret`) `PASS`, warm radix **`272/294` tok (`18.67→5.43 s`)**; `SIGTERM` clean (`1 MiB` VRAM); Optane `53–75 °C` (`ok`) | **PASS** |

---

## Phase 3b Optimization Plan (Post-Milestone B Hill-Climb)

### Measured Phase 3 Baseline (`[M]`, Milestone B2)
- `Hy4-Flash-SQ-128.strata` + `Engram-Q8.strata` (`18.31 GiB` VRAM / `18,870 MiB` `nvidia-smi`, `114.28 GiB` RAM used, `42.58 GiB` free, `max_slots=8`, `max_kv=32768`):
  - Decode: **`8.49 tok/s`** (`c=1` 6-rep median `[8.48, 8.60, 8.34, 8.50, 8.59, 8.47]`), **`11.54 tok/s`** (`c=4`), **`14.10 tok/s`** (`c=8`).
  - Prefill / TTFT: `19.1 tok/s` (`4K` prompt), `ttft_short = 1,393.6 ms` (`620.4 ms` `c=8` run).
  - Final `/metrics` snapshot: `ti_requests_total=33`, `ti_prompt_tokens_total=7828`, `ti_cached_tokens_total=880`, `ti_generation_tokens_total=2125`, `ti_decode_steps_total=1906`, `ti_batch_tokens_total=9040`.

### Ordered Hill-Climb Levers (`control -> candidate -> control`, `>= 6` reps)
1. **L1 — `sm_75` `hmma.m16n8k8` Prefill GEMM (`chunk = 128..512`)**: replace `M<=16` `__dp4a` GEMV prefill (`19.1 tok/s`) with Tensor Core FP16→FP32 prefill (`92–106 TFLOPS` `[M]`) to unlock `800–1,100 tok/s` cold prefill.
2. **L2 — Decode CUDA Graphs + GPU Argmax**: capture steady-state GPU trunk regions across `M=1/2/4/8` (`CudaGraphExec` pool keyed by `M`) to remove per-layer host launch jitter (`13.88–34.85 ms` trunk floor `[M]`).
3. **L3 — Real-Trace Hot-Expert Profiling (`vram_load_order`)**: profile `41 × 512` routing frequencies on agent/code traces and pin hottest experts (`--vram-experts-mib 11264..12288`) to raise VRAM hit rate from `11.1%` uniform toward `25–40%` (`29–45 tok/s` DDR4 ceiling).
4. **L4 — Speculative Decoding (`model.dfly_layers.*` DFlash2)**: load the `442.9 MB` DFlash2 head into VRAM once base trunk+KV+hot-expert budgets are locked and benchmark `c=1` vs `c=4..16` speedup/regression separately.
