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
| 2026-11-27 | Phase 8 A & B1 | L4 (`attn_router` + `cuBLAS` FlashAttention) & L5 (`DFly2` speculative decode) | `cargo test --release --workspace` **35/35** (`0` warnings); `0` VBMI / `864` `vpdpbusd`; `0` `sm_80+`, max SMEM `16,384 B`; `ti-hy4-parity --gpu` **`8/8` greedy parity** across `--no-cuda-graphs --draft off`, `--cuda-graphs --draft off` (`17,953.8 MiB`), & `--cuda-graphs --draft dfly2` (`18,377.8 MiB`, `spec=3/16`), `0 MiB` leaked | **PASS** |
| 2026-11-27 | Phase 8 B2 | Live `ti-server` (`L4`, `--draft off`, `2,196` hot experts, `18.62 GiB` VRAM) | **`prefill_4096 = 187.0 tok/s`** (**`3.32×`** Phase 7 `56.4`, **`9.79×`** Phase 6 `19.1`), **`prefill_32768 = 168.9 tok/s`**, `ttft_short=657.7 ms`; **`c=1 = 11.27`**, **`c=4 = 15.07`** (`+3.1%`), **`c=8 = 18.37 agg tok/s`** (**`1.97×`** `strata-hy4` `DFly2`); `attn_router` **`2.36×` faster** (`136.12→57.71 s`), `gpu_moe` **`1.98×` faster** (`25.09→12.66 s`), `69.99%` VRAM hit; `4K` needle `3/3`, `greedy=1.0`, Anthropic SSE, warm radix `272/294` (`5.03→1.90 s`), clean `SIGTERM` (`1 MiB` VRAM) | **PASS** |
| 2026-11-27 | Phase 8 B3 | Live `ti-server` (`L4+L5`, `--draft dfly2 --dfly-conf 0.30 --vram-experts-mib 10752`, `2,094` hot experts, `18.54 GiB` VRAM) | `c=1 = 11.13`, `c=4 = 14.84`, `c=8` bypass `18.18 tok/s` (`1.95×` `DFly2`), `prefill_4096 = 181.7 tok/s`; **`greedy_equivalence = 1.0`** (`554/554`), **`ti_spec_accept_rate = 34.81%`** (`559/1,606`); `4K` needle `3/3`, Anthropic SSE, warm radix `272/294` (`5.75→2.55 s`), clean `SIGTERM` (`1 MiB` VRAM). **Verdict:** keep `--draft off` default (`cpu_moe` union-expert amplification `-1.2%` `c=1`), `--draft dfly2` available opt-in | **PASS (L5 opt-in)** |
| 2026-11-27 | Phase 9 A & B1 | `L6+L7+L8`: ISA/SMEM audits, 31L `ti-cpu-bench`, 42L `ti-hy4-parity --gpu` (`hi` vs `q8`, `dfly2`) | `cargo test --release --workspace` **38/38** (`0` warnings); `0` VBMI (`vpdpbusd=7,176`, `vcvtph2ps=290`); `0` `sm_80+`, max SMEM `16,384 B` (`k_dfly_cand_score_s8k=12,288 B`, `k_dfly_topn_f32=1,036 B`); 31L CPU `q8=46.05/46.78/46.28`, `hi=45.73/46.62/46.01 GB/s`; `--moe-act hi` **`8/8` parity** (`--draft off` `20,528 MiB` & `--draft dfly2` `spec=3/11` `20,442 MiB`) vs `q8` `7/8` -> **`--moe-act hi`** stays default; `0 MiB` leaked | **PASS** |
| 2026-11-27 | Phase 9 B2 | Live `ti-server` (`L6+L7`, `--draft off --vram-experts-mib 13312 --vcache-frac 0.35 --moe-act hi`, `2,379` experts / `772` `vcache` slots, `20,778 MiB` peak) | **`c=1 = 12.04`** (`+6.8%` vs Phase 8, `+50.9%` vs `strata-hy4` plain), **`c=4 = 16.95`** (`+12.5%`), **`c=8 = 19.33 agg tok/s`** (**`2.07×`** `strata-hy4` `DFly2`), **`prefill_4096 = 205.3`**, **`prefill_32768 = 222.5 tok/s`** (`+31.7%` vs Phase 8 `168.9`), `ttft_short=562.6 ms`; **`72.61%` VRAM hit** (`6,917` promotes); `4K` needle `3/3`, Anthropic SSE, warm radix `272/294` (`4.27→1.76 s`), `SIGTERM` clean (`1 MiB` VRAM) | **PASS** |
| 2026-11-27 | Phase 9 B3 | Live `ti-server` (`L6+L7+L8`, `--draft dfly2 --dfly-max-k 3 --dfly-conf 0.30 --vram-experts-mib 12800 --vcache-frac 0.35 --moe-act hi`, `2,299` experts / `747` `vcache` slots, `20,796 MiB` peak) | **`c=1 = 13.36 tok/s`** (**`+11.0%`** vs B2, **`+20.0%`** vs Phase 8 `DFly2`, **`+43.0%`** vs `strata-hy4` `DFly2`, **`+67.4%`** vs `strata-hy4` plain), `c=4 = 15.51`, `c=8` bypass `18.83`, `prefill_4096 = 201.0 tok/s`; **`ti_spec_accept_rate = 55.24%`** (`749/1,356`, decode steps cut `1,528→663`); **`greedy = 1.0`** (`582/582`), `4K` needle `3/3`, Anthropic SSE, warm radix `272/294` (`4.45→1.91 s`); `SIGTERM` clean (`1 MiB` VRAM, Optane `5/5 ok`) | **PASS** |

---

## Phase 3d Completed Results (`L6` + `L7` + `L8`, `Hy4-Flash-SQ-128` + `Engram-Q8`)

- **Lever L6 (`ti-cpu`)**: `f16c` `_mm_cvtph_ps`, const-specialized `unpack_planes_no_vbmi<CODE>` + 2-row `row_dot_2r`, `[ActPtrs; 32]` zero-alloc dispatch, `quantize_q8_1_g64_avx512`, `swiglu_limit_64_avx512`, and lock-free `UnsafeCell<PoolJob>` w/ `TI_CPU_SPIN_US=2500`. `31L ti-cpu-bench` (`144,994 MiB` avail): `q8 = 46.05 / 46.78 / 46.28 GB/s`, `hi = 45.73 / 46.62 / 46.01 GB/s`. `--moe-act hi` stays default after passing **`8/8` GPU parity** vs `q8` `7/8`.
- **Lever L7 (`ti-cuda` + `ti-hy4`)**: Two-tier `AdaptiveVcache` (`static + vcache`, `--vcache-frac 0.35`, `VPROM_RING=8`, hysteresis `1.25/1.05`), dual-stream `stream_xfer` D2H/Part-B overlap, zero-alloc flat partition, and `prepare_linear_input` quant/cast dedup pushed VRAM hit to **`72.61%`** (`6,917` promotes), lifting B2 (`--draft off`) to **`c=1 = 12.04`**, **`c=4 = 16.95`**, **`c=8 = 19.33 agg tok/s`**, **`4K = 205.3 tok/s`**, and **`32K = 222.5 tok/s`** (`+31.7%` vs Phase 8).
- **Lever L8 (`DFly2` top-256 shortlist + `SpecInfer`)**: Batched `lm_head` once + `k_dfly_topn_f32` (`1,036 B` SMEM) + `k_dfly_cand_score_s8k` (`12,288 B` SMEM) + `--dfly-max-k 3` + lossless stochastic `SpecInfer` (`DraftCandidate.q_dist` + `specinfer_verify_step`) lifted `c=1` (`temp=0.6`) to **`13.36 tok/s`** (**`55.24%` accept**, decode steps `1,528 → 663`), **`greedy = 1.0`** (`582/582`).
- **Operational Operating Points**: Use **`--draft dfly2 --dfly-max-k 3 --dfly-conf 0.30 --moe-act hi`** for single-user interactive decode (`c=1 = 13.36 tok/s`, `+67.4%` vs `strata-hy4` plain), and **`--draft off --moe-act hi`** for `c=4`/`c=8` concurrent subagents & long-context prefill (`16.95 / 19.33`, `32K 222.5 tok/s`, `72.61%` hit).

---

## Phase 3c Completed Results & Remaining Ceiling Analysis

### Measured Phase 3c Summary (`[M]`, `Hy4-Flash-SQ-128` + `Engram-Q8` on `tiberius`)
- **Lever L4 (`attn_router` + Tensor Core `M >= 16` FlashAttention + `k_gather_rows_f32`)** delivered the primary step-change:
  - `prefill_4096` surged **`3.32×`** (`56.4 → 187.0 tok/s`) and sustained `168.9 tok/s` at `32K` context (`ttft_short = 657.7 ms`, `424.5 ms` `c=8`, `419.8 ms` `pf32k`).
  - `/metrics` `attn_router` dropped **`-57.6%` (`2.36×` faster)**: `136.12 → 57.71 s`, and `gpu_moe` dropped **`-49.5%` (`1.98×` faster)**: `25.09 → 12.66 s` (`c=4 = 15.07`, `c=8 = 18.37 agg tok/s`).
  - Kernel details: warp-coalesced 1-warp/row `k_mla_vup_gate_sk` (`128` threads, `16,384 B` SMEM), batch-tiled `k_mla_prep_q_sk` (`6,144 B` SMEM), 8-warp key-parallel FlashDecoding `k_mla_paged_attn_f32` (`10,560 B` SMEM, 4 barriers total vs `8,192`), `cublasGemmStridedBatchedEx` FlashAttention (`K_BLK=512, HC=32`, `+0 B` net VRAM reusing `d_kv_b_f32`), and `k_gather_rows_f32`.
- **Lever L5 (`DFly2` 87-tensor speculative decoder, `422.41 MiB`)**:
  - Verified lossless (`8/8` parity + `greedy_equivalence = 1.0`, `34.81%` acceptance `559/1,606`, safe SWA snapshot/restore + `ti_kv::rollback_seq`, auto-bypassed at `running.len() > 1` so `c=8 = 18.18 tok/s`).
  - On single-GPU + DDR4/Optane sparse MoE (`HY4`), wider verify-batch expert union (`cpu_moe = 164.17 vs 146.65 s`) plus `102` displaced hot VRAM experts (`55.84%` vs `69.99%`) leaves `c=1 = 11.13` vs `--draft off` `11.27 tok/s` (`-1.2%`), making **`--draft off`** the recommended default (with `--draft dfly2` available opt-in).
- **Remaining Primary Bottleneck (`B2 /metrics`)**: `cpu_moe = 146.65 s` (~`66%` of active compute time) vs `attn_router = 57.71 s`, `gpu_moe = 12.66 s`, `head = 1.75 s`, `up_post = 1.56 s`, `engram = 0.33 s`. Next gains target lowering cold MoE miss rate & DDR4 miss-expert bandwidth (`~70.70 GB/s` 5-ch ceiling).


---

## Phases 10–12: `L9a–L9d`, Rejected `L10`, `SQ-128` & `SQ-96` Squeeze, and Clean NixOS Qualification

### Experiment Log (`tiberius`, closed-case `fanQuiet`, `reps=6`, `4K+32K` prefill & needles)

| Commit / Run | Milestone | `c1` (med) | `c4` agg | `c8` agg | `4K` / `32K` prefill | Key Notes / Verdict |
|---|---|---:|---:|---:|---|---|
| `808d228`..`21e2686` | `L9a–L9d` (`off`) | `14.34` | `20.60` | `25.29` | `517.8` / `452.3` | `ATTN_SUBCHUNK=256`, `MAX_PREFILL_CHUNK=2048`, `--prefill-cpu-frac 0.75`, `d_swa_stage`, Phase B packing (**PASS**) |
| `21e2686` | `L9d` (`dfly2`) | `14.29` | `20.42` | `25.00` | `516.9` / `450.7` | Interleaved A/B vs `L9c` passed (`+5.00%` `c1`, `+122.85%/+84.18%` prefill, `32K 3/3` needles) (**PASS**) |
| `1809ac7` | `L10` CUDA decode+DFly2 graphs | `14.33` / `14.31` | `20.89` / `20.45` | `24.54` / `24.89` | `~519` / `~451` | Neutral/negative (`-0.42%/-2.64%` `off`, `0.00%/+0.87%` `dfly2`) -> logged & **REVERTED** |
| `ee2fd96` | `best-sq128-off` (A/B vs `L9d`) | `14.27` | `21.08` | **`25.21`** | `517.5` / `450.3` | `--vram-experts-mib 13312 --vcache-frac 0.40 --vcache-max-swaps 1 --prefill-chunk 2048 --prefill-cpu-frac 0.75` (**PASS**, `regs=[]`) |
| `ee2fd96` | `best-sq128-dfly2` (A/B vs `L9d`) | **`14.68`** | **`20.95`** | **`25.11`** | `514.4` / `446.3` | `--vram-experts-mib 12800 --vcache-frac 0.45 --vcache-max-swaps 1 --dfly-max-k 4 --dfly-conf 0.40` (`+2.69%/+3.05%/+0.80%`, **PASS**) |
| `b37a34e` | `sq96-c0-off` / `dfly2` | `16.18` / `16.54` | `25.05` / `24.94` | `29.86` / `29.46` | `518.0/425.0` · `515.8/423.3` | Initial `SQ-96` baselines w/ `/optane-pool/hy4-sq96-expert-profile.bin` (`20,574 / 20,484 MiB` VRAM, **PASS**) |
| `b37a34e` | `best-sq96-off` (A/B vs `c0`) | `16.08` | **`26.00`** | **`30.06`** | `~520` / `~456` | `--vram-experts-mib 14336 --vcache-frac 0.45 --vcache-max-swaps 2 --prefill-cpu-frac 0.65` (`+4.08%` `c4`, `+1.14%` `c8`, **PASS**) |
| `b37a34e` | `best-sq96-dfly2` (A/B vs `c0`) | **`17.26`** | **`25.20`** | **`29.86`** | `518.9` / **`455.1`** | `--vram-experts-mib 14336 --vcache-frac 0.45 --vcache-max-swaps 2 --prefill-cpu-frac 0.65 --dfly-max-k 2 --dfly-conf 0.30` (`63.17%` acc, **PASS**) |

### Final Clean-Build NixOS Qualification (`pkgs.tiberius-infer`, zero runtime `nvcc`)

- **Precompiled PTX + Packaging**: `gpu_runtime.rs` loads audited PTX from `TI_PTX_DIR` or `../share/tiberius-infer/ptx/` before falling back to `nvcc`; `pkgs/tiberius-infer/default.nix` compiles Cascade Lake (`0` VBMI) + `sm_75` PTX (`0` `sm_80+`), runs `43/43` workspace unit tests (including deterministic `jval_to_json` canonical schema order), and wraps binaries with `zstd` + `TI_PTX_DIR`. `profiles/nixos/tiberius-infer.nix` exposes switchable `services.tiberius-infer` presets (default disabled).
- **`nvcc`-free Parity (`env -i PATH=/usr/bin:/bin`, `SQ-128`, `/optane-pool/hy4-oracle`)**: **`8/8`** exact greedy match `[120029, 3354, 298, 2643, 688, 737, 8933, 10784]`.
- **Clean Nix 6-Gate Qualification (`sustained_30s: true`, `1024` tokens, `32K 3/3` needles, `ok=True, flags=[]` on all 4)**:
  - `qual-nix-sq128-off`: `c1=14.41`, `sust=14.63`, `c4=21.08`, `c8=25.04`, `4K=518.9`, `32K=451.3`, `21,152 MiB` VRAM, `139.22 GiB` SysRAM, Optane `71.0 °C` (`5/5 ok`).
  - `qual-nix-sq128-dfly2`: `c1=14.65`, `sust=13.09`, `c4=20.17`, `c8=24.80`, `4K=512.4`, `32K=444.5`, `52.22%` accept, `21,164 MiB` VRAM, `134.18 GiB` SysRAM, Optane `74.0 °C` (`5/5 ok`).
  - `qual-nix-sq96-off`: `c1=16.04`, `sust=15.98`, `c4=25.71`, `c8=30.15`, `4K=520.2`, `32K=456.3`, `21,110 MiB` VRAM, `108.89 GiB` SysRAM, Optane `74.0 °C` (`5/5 ok`).
  - `qual-nix-sq96-dfly2`: `c1=17.19`, `sust=15.05`, `c4=24.80`, `c8=29.53`, `4K=519.9`, `32K=455.4`, `54.67%` accept, `21,124 MiB` VRAM, `102.22 GiB` SysRAM, Optane `74.0 °C` (`5/5 ok`).
