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
| 2026-11-27 | Phase 7 A | `ti-cpu-bench` (`_mm_prefetch` + lock-free pool) + `sm_75` PTX + `libcublas` | `cargo test --release --workspace` **31/31** (`0` warnings); `0` VBMI / `864` `vpdpbusd`; `0` `sm_80+` across all 5 `.cu` PTX files; `ti-cpu-bench` (`31L`, `12C`, `reps=7`): **`46.26 / 46.20 / 46.37 GB/s`** (`14.35 / 14.81 / 15.96 agg tok/s` 41L, **`+9.7–12.6%`** vs Phase 1b) | **PASS** |
| 2026-11-27 | Phase 7 B1 | `ti-hy4-parity --gpu` (`vram=10240`, `--prefill-chunk 256`, `cublas=true`) | Both `--no-cuda-graphs` & `--cuda-graphs` bit-identical: `17,949.8 MiB` VRAM (`2,124` experts), `cos=0.973843`, `prefill=2.56 s`, `2.57 tok/s`, **`8/8` greedy parity** (`0 MiB` leaked) | **PASS** |
| 2026-11-27 | Phase 7 B2 | Live `ti-server` (`L1+L2`, `2,336` sequential experts, `18.62 GiB` VRAM) | **`c=1 = 10.17 tok/s`** (`+19.8%` vs Phase 6), **`c=4 = 12.83`**, **`c=8 = 15.81`**, `4K` prefill **`37.7 tok/s`** (`2.0×`), `ttft_short=970.2 ms`; `11.16%` VRAM hit; flushed `/optane-pool/hy4-expert-profile.bin` (`top_2336=62.34%` of `5.64M` hits) | **PASS** |
| 2026-11-27 | Phase 7 B3 | Live `ti-server` (`L1+L2+L3`, `--expert-profile`, `2,196` hot experts, `18.62 GiB` VRAM) | **`c=1 = 11.54 tok/s`** (`+35.9%` vs Phase 6, **`+44.6%`** vs `strata-hy4` plain, **`+23.6%`** vs `DFly2`), **`c=4 = 14.61`**, **`c=8 = 17.82`** (**`1.91×` `DFly2`**), **`4K` prefill = `56.4 tok/s`** (`2.95×`), `ttft_short=852.2 ms`; **`60.92%`** VRAM hit (`5.46×` vs B2); `4K` needle `3/3`, `greedy=1.0`, Anthropic SSE, warm radix `272/294` (`7.47→2.24 s`); `SIGTERM` clean (`1 MiB` VRAM) | **PASS** |

---

## Phase 3b Completed Results & Next Levers (Post-Phase 7)

### Measured Phase 3b Progression (`[M]`, `Hy4-Flash-SQ-128` + `Engram-Q8` on `tiberius`)
- **Phase 3 (Phase 6 baseline, `18.31 GiB` VRAM)**: `c=1 = 8.49 tok/s`, `c=4 = 11.54 tok/s`, `c=8 = 14.10 tok/s`, `4K` prefill `19.1 tok/s`, `ttft_short = 1,393.6 ms`.
- **Phase 3b B2 (`L1` `cuBLAS` `prefill=256` + `L2` fused `S_K` MLA + pre-resolved handles + async `MoePool` + Decode CUDA Graphs, `11.16%` VRAM hit)**:
  - `c=1 = 10.17 tok/s` (`[10.08, 10.28, 9.89, 10.26, 10.56, 10.06]`), `c=4 = 12.83 tok/s`, `c=8 = 15.81 tok/s`, `4K` prefill `37.7 tok/s` (`2,942` tok in `78.1 s`), `ttft_short = 970.2 ms` (`600.8 ms` `c=8`).
  - `/metrics` phase totals (`s`): `engram=0.33`, `attn_router=138.46`, `cpu_moe=219.42`, `gpu_moe=7.22`, `up_post=1.53`, `head=1.81` (`628,915 / 5,636,352` = `11.16%` VRAM hit).
- **Phase 3b B3 (`L1+L2+L3` `TIEXPROF` `/optane-pool/hy4-expert-profile.bin`, `2,196` hot experts, `18.62 GiB` VRAM)**:
  - **`c=1 = 11.54 tok/s`** (`[12.01, 11.37, 11.57, 11.51, 11.34, 11.57]`), **`c=4 = 14.61 tok/s`**, **`c=8 = 17.82 tok/s`**, **`4K` prefill = `56.4 tok/s`** (`2,942` tok in `52.2 s`), `ttft_short = 852.2 ms` (`525.2 ms` `c=8`), warm radix `272/294` tok (`7.47 -> 2.24 s`).
  - `/metrics`: `ti_vram_expert_hit_ratio = 0.609156` (`3,446,602` hits / `2,211,398` misses at bench end; `0.599046` at shutdown), `cpu_moe` dropped `219.42 -> 150.83 s` (`gpu_moe=25.09 s`, `attn_router=136.12 s`).
  - Thermals (`hw_end`): GPU `37 -> 58 °C` (`164.12 W`), Optane `62–70 °C` media / `65–75 °C` ctrl (`ok`), DIMMs `62–70 °C`, `CPU_Temp 70 °C`.

### Next Hill-Climb Bottlenecks Revealed by `/metrics`
1. **Attention/Router Graph Consolidation (`attn_router = 136.12 s` across B3, ~43% of total compute)**:
   - Currently each layer breaks CUDA Graph across `download_async(eids, ew, z_in)` + `stream.synchronize()`, plus 30 SWA layers use scalar `k_mla_paged_attn_f32` / `k_mla_vup_gate_sk` instead of FP16 tensor-core batched prefill attention (`56.4 tok/s` prefill bottlenecked inside attention + sequential `quantize_and_linear_raw` calls on `M >= 16` where `k_dequant_sk_matrix_f16` runs per-projection). Caching `k_dequant_sk_matrix_f16` across fused QKV projections or writing a warp-cooperative `sm_75` FlashMLA prefill kernel (`hmma.m16n8k8`) will push prefill toward `400–800+ tok/s`.
2. **VRAM Hit Rate + DFlash2 (`L4`)**:
   - Replacing `d_kv_b_f32` or trimming `max_kv_tokens` (`16K` vs `32K`) frees `~1–2 GiB` for additional `TIEXPROF` hot experts (`top_4096 = 74.35%` hit rate), and loading `model.dfly_layers.*` (`442.9 MB`) unlocks speculative multi-token verification for `c=1`.
