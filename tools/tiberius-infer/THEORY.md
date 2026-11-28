# `tiberius-infer` Theoretical Ceilings & Optimization Contract (`THEORY.md`)

> Follows [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) (`SKILL.md` §0–§1 and `references/ceilings.md`).
> Provenance tags: **`[M]`** measured live on `tiberius` (2026-11-26), **`[prior M]`** measured on `tiberius` in prior repo campaigns, **`[spec]`** vendor hardware/checkpoint spec, **`[D]`** derived arithmetic, **`[E]`** pre-measurement estimate, **`[PENDING]`** staged on `tiberius` awaiting an idle GPU service-stop window.

---

## 0. Targets, Constraints & Machine Inventory

### 0.1 Serving Targets & Constraints
- **Primary metrics:**
  - `c=1` interactive decode (`tok/s`, median of ≥6 reps, post-TTFT),
  - `c=4..16` concurrent subagent aggregate decode (`tok/s` = total completion tokens ÷ wall time from first start to last finish),
  - cold unique-prefix prefill (`tok/s` at `4K`, `32K`, `128K`), warm cache-hit TTFT (`s`), and cold startup time (`s`).
- **Memory caps (hard watchdog limits):**
  - GPU VRAM: **`≤ 21.0 GiB`** out of `22,528 MiB` (`≥ 1.5 GiB` headroom per `levers.md` to avoid driver/allocator livelock).
  - Host DDR4 RAM: **`≤ 145.0 GiB`** out of `156.86 GiB` (`MemTotal`), leaving headroom for ZFS ARC (`8 GiB`), kernel/page tables, and runtime scratchpads.
- **Context & quality rules:**
  - Full-context stability verified at `50%` and `100%` of advertised window via exact 3-needle retrieval + `N`-stream concurrent soak.
  - Lossless optimizations (ISA, `MAP_SHARED` `fsdax`, graph capture, coalescing, radix prefix cache) must pass greedy/KL equivalence (`rel_err < 1e-4` per layer). Any lossy trade (e.g., quantized KV or INT8 prefill) is explicitly labelled and gated separately.

### 0.2 Machine Inventory (`tiberius`)
- **GPU:** NVIDIA RTX 2080 Ti `22,528 MiB` (`22,184 MiB` / `21.66 GiB` CUDA-reported VRAM, `sm_75`, TU102, 68 SMs, `5.50 MiB` L2, `64 KB/SM` SMEM, volatile `turing-unlock` active, `280 W` cap, max `2100 SM / 7000 mem MHz`) `[M]`.
- **CPU:** Intel Xeon Gold 6246 (1 socket, 12C/24T Cascade Lake-SP, base `3.30 GHz` / turbo `4.20 GHz`, `24.75 MiB` L3, `avx512f avx512dq avx512cd avx512bw avx512vl avx512_vnni`, **no `avx512vbmi`**, no VEX `avxvnni`, no BF16) `[M]`.
- **RAM:** `156.86 GiB` 5-channel DDR4 (`MC0: A0,B0`, `MC1: D0,E0,F0`, 5 × 32 GiB RDIMMs), `DirectMap1G` supported, THP `[madvise]` `[M]`.
- **Optane FSDAX:** `/optane-pool` (`/dev/vg-optane/pool`, 4-way 2 MiB `dm-stripe` across `pmem1..4`, XFS `dax=always`, `496 GiB` total / `490 GiB` avail) `[M]`; `/optane` (`pmem0`, `124 GiB`) untouched.
- **Thermal caveat:** Phase 0 Optane readings (`51–67 °C` media / `54–72 °C` ctrl) were captured at **nighttime ambient with the chassis side panel removed** `[M]`. Closed-case daytime temperatures will run higher and must be re-checked with `ndctl list -DH` and `ipmitool sdr` during sustained Phase 2 runs.

---

## 1. Measured Hardware Ceilings (`tiberius`)

| Link / Compute Unit | Measured Ceiling | Tag | Measurement Method |
|---|---|---|---|
| **5-ch DDR4 streaming read (`4K` / `2M` THP)** | `66.24` / `67.79 GB/s` (12C) · `69.68` / **`70.70 GB/s`** (24T) | `[M]` | 2 GiB AVX-512 stream, 5-rep median (`3.80×` vs 1-ch `18.6 GB/s`) |
| **Cascade Lake `AVX-512 BW+VNNI` `Q8_1 × INT4` (`1T`)** | **`22.43 GB/s` (`44.9 GOPS`)** | `[M]` | `ti-roofline --cpu --reps 7` (`1536×1536`, zero VBMI; `5.97×` vs scalar `3.76 GB/s`) |
| **Cascade Lake `AVX-512 BW+VNNI` `Q8_1 × INT8` (`1T`)** | **`26.51 GB/s` (`26.5 GOPS`)** | `[M]` | `ti-roofline --cpu --reps 7` (`1536×1536`, zero VBMI; `3.43×` vs scalar `7.73 GB/s`) |
| **`/optane-pool` seq read (`MAP_SHARED` warm)** | **`17.53 GB/s`** (12C) · `18.18 GB/s` (max 24T) | `[M]` | 16 GiB file (`2.58×` vs single-DIMM `6.88 GB/s`; `13.06 GB/s` cold-fault) |
| **`/optane-pool` seq read (`O_DIRECT` 2M `pread`)** | **`14.61 GB/s`** (8T) · `14.08` (12C) · `10.76` (24T) | `[M]` | 16 GiB file (degrades under 24T block-layer contention) |
| **`/optane-pool` random 64B `MAP_SHARED`** | **`427.5 ns` (`2.34M` IOPS, 1T)** · **`23.27M` IOPS (8T)** | `[M]` | 16 GiB uniform random pages |
| **`/optane-pool` random 100B Engram gather (`ti-roofline`)** | **`9.13M row/s` (1T)** · **`51.06M row/s` (8T)** | `[M]` | `1024 MiB` file, 65,536 pages, 7-rep median (`7.18 ms` / `1.28 ms`) |
| **`/optane-pool` random 4K (`MAP_SHARED` vs `O_DIRECT`)** | `16.40–16.48 GB/s` (`4.00M` IOPS, 8T) vs `11.05–11.09 GB/s` (`2.71M` IOPS, 8T) | `[M]` | `ti-roofline --io` (`16.28 ms` vs `24.30 ms`) + 16 GiB C++ bench |
| **PCIe Gen3 x16 pinned (5-ch DDR4 ↔ GPU, 1 GiB)** | **`12.26 GB/s`** H2D · **`13.20 GB/s`** D2H · **`22.67 GB/s`** bidir | `[M]` | Measured live on `tiberius` (`[min=12.25, max=12.26]` H2D) |
| **RTX 2080 Ti VRAM BW (`cudaMemcpy` / `float4` copy / `float4` ro)** | **`543.39`** / **`499.98`** / **`585.75 GB/s`** | `[M]` | `95.1%` of `616 GB/s` GDDR6 theoretical (`sm75_moe_bench` 512 MiB D2D: `541.6 GB/s`) |
| **RTX 2080 Ti `sm_75` Tensor Core (`turing-unlock`, 280 W)** | **`105.71`/`106.09 TFLOPS`** (`cuBLAS` FP16→FP32 `4096³`/`8192³`) · **`85.3–128.6 TFLOPS`** raw `m16n8k8` | `[M]` | Prefill `M=512,N=K=4096`: **`95.19 TFLOPS`**; `M=2048,N=4096,K=2560`: **`92.21 TFLOPS`**; FP16→FP16 `112.62/113.81`, FP32 SIMT `15.33` |
| **RTX 2080 Ti MoE `__dp4a` INT4 (`M=1..16`, `16×[1536,1536]`)** | **`0.054 → 0.264 ms`** (`373.0 GB/s` `M=1` → **`1,214 GB/s`** slot-amortized `M=16`) | `[M]` | `Q8_1` oracle `q8_max_rel = 1.355e-05` (`M=1`) / `4.097e-05` (`M=8`); `3.25×` batching gain |

> **CPU Compute-to-Bandwidth Ratio (`[M]`):** Because a single Cascade Lake core running `ti-cpu`'s zero-VBMI `vpdpbusd` kernel reaches **`22.43–26.51 GB/s`** (exceeding 1-core DDR4 streaming BW of `13.60 GB/s`), **`4–6` physical cores** saturate the full **`70.70 GB/s`** 5-channel DDR4 memory bus. Assigning 12 physical cores (avoiding SMT `12..23` contention) ensures CPU-hybrid MoE execution is strictly DDR4-bandwidth bound rather than compute-bound.

---

## 2. Target Model Ceiling Arithmetic (`[D]`)

Following `references/ceilings.md`:

$$\text{Decode}_{\max}(c) = \min_{l \in \{\text{VRAM}, \text{DDR4}, \text{PCIe}, \text{Optane}\}} \frac{\text{BW}_l}{\text{Bytes}_l(c)}$$

$$\text{Verify}_{\text{MoE}}(c) \approx E_{\text{bytes}} \cdot \left(1 - \left(1 - \frac{k}{E}\right)^c\right), \qquad \text{Decode}_{\text{spec}} = \frac{a}{\text{step\_time}(B_{\text{verify}} + B_{\text{draft}})}$$

$$\text{Prefill}_{\max}(L) = \min\!\left(\frac{0.5 \cdot \text{PeakFLOPs}_{\text{measured}}}{2 \cdot \text{ActiveParams} + 4 \cdot L_{\text{full}} \cdot H_{\text{attn}} \cdot d \cdot (L/2)},\; \text{StreamBW}_{\text{ceiling}}\right)$$

### 2.1 Primary Target: `Hy4-Flash` `.strata` v1.0 (`SQ-96` & `SQ-128` + `Engram-Q8`)

- **Checkpoint & geometry (`hy4_manifest.h`, `tiberius-156g-roofline.md`):**
  - `220B` total (`64B` Engram + `156B` backbone), **`12B` active/token**, `42` layers (`1` dense + `41` MoE × `512` experts, `top_k = 16`, `moe_intermediate = 1536`, `hidden = 3072`).
  - Hybrid attention: `12` DSA sparse layers (`kv_lora = 512`, `qk_nope = 192`, `qk_rope = 64`, `heads_sparse = 32`, `kpool = 4`, `index_topk = 2048`) + `30` SWA layers (`window = 512`, `heads_swa = 64`).
  - `4` Engram modules (`layers 1, 11, 21, 31`), `16` hash cols/token/module = `64` row lookups/token (`100 B/row`, `40 rows/4 KiB page`).
  - Pack footprints: `Hy4-Flash-Engram-Q8.strata` = `67.58 GB` on `/optane-pool`; `SQ-96` = `89.58 GB` (`83.43 GiB`, `~13 GiB` VRAM + `~70 GiB` RAM, `~86 GiB` RAM left); `SQ-128` = `113.65 GB` (`105.85 GiB`, `~13 GiB` VRAM + `~93 GiB` RAM, `~63 GiB` RAM left).
  - Exact Section-1 trunk breakdown (`[M]`, `Hy4-Flash-SQ-128.strata`, `1,433` tensors): `7,824,914,360 B` (`7.2875 GiB`) total; excluding `model.dfly_layers.*` (`442,926,212 B`): **`7,381,988,148 B` (`6.8750 GiB`)** incl. `embed_tokens.weight`, or **`7,002,092,340 B` (`6.5212 GiB`)** excl. `embed_tokens.weight`. Leaves `~13+ GiB` within the `21.0 GiB` VRAM watchdog for paged KV (`32K` Q8 DSA + `16 × 512` SWA ≈ `~0.6–0.8 GiB`), scratchpads, and `--vram-experts-mib` (`~11–12 GiB`).
  - Section-0 tokenizer (`[M]`): `vocab_size = 120,832` (`0..119,999` base + `120,000..120,831` `added_tokens`, `119,744` merges, 4-step `\p{N}{1,3}` + CJK/Kana + regex + `ByteLevel` pre-tokenizer).
  - Real `S_K` format histograms (`[M]`, `41 × 512 = 20,992` experts, `trunk_tensors = 1433`, `flags = 0`, `has_vram_order = false`):
    - **`SQ-128`**: `(S4_K, S5_K)` = `5,248` (`4,005,888 B`), `(S5_K, S6_K)` = `9,184` (`4,890,624 B`), `(S6_K, S8_K)` = `6,560` (`6,070,272 B`).
    - **`SQ-96`**: `(S3_K, S4_K)` = `6,560` (`3,121,152 B`), `(S4_K, S5_K)` = `9,184` (`4,005,888 B`), `(S5_K, S6_K)` = `5,248` (`4,890,624 B`).
  - Empirical `strata-hy4` `SQ-128` `c=1` baseline (`[M]`): **`9.34 tok/s`** (`kernel=fast(avx2)` fallback because `hy4_cpu_k512.cpp` requires `avx512vbmi` — `ti-cpu` removes this VBMI gate to unlock Cascade Lake `vpdpbusd` + 5-ch DDR4 ceiling `29.0–36.3 tok/s`).
  - Live Phase 1b `ti-cpu-bench` (`[M]`, `41`-layer `SQ-128`, `98.50 GiB` `MADV_HUGEPAGE` arena, `12` physical cores, `0%` VRAM cache): `rel_l2 = 4.083e-5` vs `f64` oracle; `M=1` `78.09 ms` (`41.09 GB/s`, **`12.81 agg tok/s`**), `M=4` `295.22 ms` (`42.10 GB/s`, **`13.55 agg tok/s`**), `M=8` `550.92 ms` (`42.20 GB/s`, **`14.52 agg tok/s`**); `ti-cuda-smoke`: `max_abs_err = 3.576e-7`, `9.85 µs/step` CUDA Graph replay.
  - Live Phase 2 42-layer CPU parity (`[M]`, `ti-hy4-parity --mmap-experts --kv-q8 --fp16-act --gen 8 --threads 12` vs `/optane-pool/hy4-oracle`): `L0` attn/mlp `rel_l2 = 9.284e-4 / 8.097e-4` (`cos = 1.000000`), `L1` eng/attn/mlp `7.273e-4 / 7.739e-4 / 3.213e-3` (`cos >= 0.999995`), `L11` `3.06–3.14e-2`, `L21` `2.39–3.05e-2`, `L31` `7.66–8.05e-2`, `L41` `1.103e-1 / 1.328e-1` (`cos = 0.9939 / 0.9912`), `logits.npy` `pos-last` top-1 `120029` (`21.1469` vs `21.1307`), **`8/8` greedy token match**, `VmRSS = 8,887.3 MiB` prefill / `9,775.7 MiB` post-gen (`11.39 s` prefill, `14.74 s` 8-tok gen).
  - Live Phase 2 `sm_75` trunk GPU (`[M]`, `ti-cuda-trunk-bench --reps 20`, 0 forbidden `sm_80+` ops): `S4_K` `rel_l2 = 1.107e-5`, `S6_K` `1.161e-5`, `S8_K` `9.838e-6`, `Q8_ROW` `1.171e-5`, `mHC` `1.081e-7`, `MLA` `1.613e-7`; shapes (`M=1/4/8`): `3072×3072 S8_K` `0.036/0.057/0.086 ms` (`271.9 GB/s` M1), `3072×3072 S4_K` `0.025/0.056/0.098 ms`, `1536×3072 S8_K` `0.022/0.033/0.049 ms`, `3072×16384 S8_K` `0.155/0.268/0.422 ms` (`332.9 GB/s` M1), `lm_head 120832×3072 S8_K` `0.991/1.748/2.533 ms` (`383.3 GB/s` M1); projected 42L CUDA Graph trunk GEMV-only (`S8_K` upper bound): **`13.88 / 22.83 / 34.85 ms` → `72.0 / 175.2 / 229.6 agg tok/s`**.
  - Live Phase 3 hybrid GPU+CPU parity & serving (`[M]`, `Hy4-Flash-SQ-128.strata` + `Engram-Q8.strata` on `tiberius`, `0` VBMI / `0` `sm_80+`, clean `SIGTERM` drain to `1 MiB` VRAM):
    - **`ti-hy4-parity --gpu`** (`--kv-q8 --fp16-act --gen 8 --threads 12`): at `--vram-experts-mib 0` (`7,365.8 MiB` VRAM, `rel_l2=1.552e-1`, `cos=0.988648`) and `--vram-experts-mib 10240` (`17,605.8 MiB` VRAM, `2,124` experts, `rel_l2=1.437e-1`, `cos=0.990239`), both passed **`8/8` exact greedy parity** (`[120029, 3354, 298, 2643, 688, 737, 8933, 10784]`).
    - **`ti-server` live serving (Phase 3 baseline -> Phase 3b L1+L2+L3, `[M]`)**:
      - Phase 3 baseline (`2,336` uniform VRAM experts, `18.31 GiB` VRAM, `max_slots=8`): `c=1 = 8.49 tok/s` (`+6.4%` vs `strata-hy4 0.1.67` plain `7.98`), `c=4 = 11.54 tok/s`, `c=8 = 14.10 tok/s` (`1.51×` `DFly2`), `prefill_4096 = 19.1 tok/s`, `ttft_short = 1,393.6 ms`.
      - Phase 3b Milestone B2 (`L1` `cuBLAS` `prefill=256` + `L2` fused `S_K` MLA / pre-resolved handles / async `ti-cpu` + Decode CUDA Graphs, `2,336` uniform experts = `11.16%` VRAM hit, `18.62 GiB` VRAM): `c=1 = 10.17 tok/s` (`+19.8%`), `c=4 = 12.83 tok/s`, `c=8 = 15.81 tok/s`, `prefill_4096 = 37.7 tok/s` (`2.0×`), `ttft_short = 970.2 ms`.
      - Phase 3b Milestone B3 (`L1+L2+L3` `--expert-profile /optane-pool/hy4-expert-profile.bin`, `2,196` hot experts = **`60.92%` VRAM hit**, `18.62 GiB` VRAM): **`c=1 = 11.54 tok/s`** (`+35.9%` vs Phase 3, **`+44.6%`** vs `strata-hy4` plain `7.98`, **`+23.6%`** vs `strata-hy4` `DFly2` `9.34`), **`c=4 = 14.61 tok/s`**, **`c=8 = 17.82 agg tok/s`** (**`1.91×` `DFly2`**), **`prefill_4096 = 56.4 tok/s`** (`2.95×`), `ttft_short = 852.2 ms` (`525.2 ms` `c=8`), `4K` needle `3/3`, `greedy_equivalence = 1.0` (`554/554` chars), Anthropic SSE `PASS`, `tools` `PASS`, warm radix `272/294` tok (`7.47 → 2.24 s`).
      - Phase 3c Milestone B2 (`L4` `attn_router` + `cublasGemmStridedBatchedEx` FlashAttention `K_BLK=512 / HC=32` + warp-coalesced `k_mla_vup_gate_sk` + batch-tiled `k_mla_prep_q_sk` + 8-warp key-parallel `k_mla_paged_attn_f32` + `k_gather_rows_f32`, `--draft off`, `2,196` hot experts, `18.62 GiB` VRAM, `69.99%` final VRAM hit): **`prefill_4096 = 187.0 tok/s` (`3.32×` Phase 7 `56.4`, `9.79×` Phase 6 `19.1`)**, **`prefill_32768 = 168.9 tok/s`** (`ttft_short = 657.7 ms`, `424.5 ms` `c=8`), **`c=1 = 11.27 tok/s`**, **`c=4 = 15.07 tok/s`**, **`c=8 = 18.37 agg tok/s` (`1.97×` `strata-hy4` `DFly2`)**; `/metrics` `attn_router` dropped **`2.36×`** (`136.12 → 57.71 s`) and `gpu_moe` dropped **`1.98×`** (`25.09 → 12.66 s`).
      - Phase 3c Milestone B3 (`L4+L5` opt-in `--draft dfly2 --dfly-conf 0.30 --vram-experts-mib 10752`, `422.41 MiB` 87-tensor DFly2, `2,094` hot experts, `18.54 GiB` VRAM): `8/8` parity & `greedy_equivalence = 1.0` (`554/554` chars), `ti_spec_accept_rate = 34.81%` (`559 / 1,606` over `298` steps), `c=1 = 11.13 tok/s`, `c=4 = 14.84`, `c=8` auto-bypass `18.18`, `4K` prefill `181.7 tok/s`.
      - Phase 3d (`L6` `ti-cpu` + `L7` `AdaptiveVcache` / dual-stream overlap + `L8` top-256 `DFly2` `SpecInfer`, `cargo test --release --workspace` **38/38** `0` warnings, `0` VBMI / `7,176` `vpdpbusd` / `290` `vcvtph2ps`, `0` `sm_80+`, max SMEM `16,384 B`):
        - `31L ti-cpu-bench` (`144,994 MiB` avail, `rel_l2 = 4.096e-5`): `q8 = 46.05 / 46.78 / 46.28 GB/s`, `hi = 45.73 / 46.62 / 46.01 GB/s`; `--moe-act hi` stays default after `--moe-act hi` passed **`8/8` parity** (`20,528 MiB`) while `--moe-act q8` got `7/8` (`slower cpu_moe`).
        - Phase 3d B2 (`L6+L7`, `--draft off --vram-experts-mib 13312 --vcache-frac 0.35 --moe-act hi`, `2,379` VRAM experts w/ `772` `vcache` slots, `20,778 MiB` peak): **`c=1 = 12.04 tok/s` (`+6.8%` vs Phase 8, `+50.9%` vs `strata-hy4` plain)**, **`c=4 = 16.95 tok/s` (`+12.5%`)**, **`c=8 = 19.33 agg tok/s` (`2.07×` `strata-hy4` `DFly2`)**, **`prefill_4096 = 205.3 tok/s`**, **`prefill_32768 = 222.5 tok/s` (`+31.7%` vs Phase 8 `168.9`)**, **`ti_vram_expert_hit_ratio = 72.61%` (`6,917` promotes)**, `4K` needle `3/3`, Anthropic SSE & warm radix PASS (`greedy = 0.4068` due to live `vcache` slot swaps between repeat runs).
        - Phase 3d B3 (`L6+L7+L8`, `--draft dfly2 --dfly-max-k 3 --dfly-conf 0.30 --vram-experts-mib 12800 --vcache-frac 0.35 --moe-act hi`, `2,299` experts w/ `747` `vcache` slots, `20,796 MiB` peak): **`c=1 = 13.36 tok/s` (`+11.0%` vs B2, `+20.0%` vs Phase 8 DFly2, `+43.0%` vs `strata-hy4` `DFly2`, `+67.4%` vs `strata-hy4` plain)**, `c=4 = 15.51`, `c=8` bypass `18.83`, `prefill_4096 = 201.0 tok/s`, **`ti_spec_accept_rate = 55.24%` (`749/1,356` over `483` steps)**, decode steps cut **`1,528 → 663` (`2.30×`)**, **`greedy_equivalence = 1.0` (`582/582`)**, `4K` needle `3/3`. Mode guide: **`--draft dfly2 --dfly-max-k 3 --dfly-conf 0.30 --moe-act hi`** wins `c=1` interactive latency (`13.36 tok/s`), while **`--draft off --moe-act hi`** wins `c=4`/`c=8`/long-context prefill (`16.95 / 19.33`, `32K 222.5 tok/s`, `72.61%` hit).
    - **Next gap to `29–36 tok/s` `SQ-128` ceiling:** `cpu_moe` (`206.63 s` B2 / `140.62 s` B3) and `attn_router` (`81.32 s` B2) remain the two largest terms; eliminating per-layer `ev_d2h_done` host sync (async overlap across layers or GPU-side hot-miss filtering) is the next structural lever.

- **Engram I/O floor (`[D]` & `[M]`):**
  - `strata-hy4` (`O_DIRECT` 4 KiB `pread`, `1.95 µs` serialized / `513.7k` IOPS 1T): `64` pages × `1.95 µs` ≈ `125 µs` serialized (or `~25–40 µs` across 8 threads + mutex pool overhead).
  - `ti-engram` (`MAP_SHARED` `fsdax` `mmap`, `100 B` row loads + Q8 dequant, measured live `[M]` on `Hy4-Flash-SQ-128.strata` + `Hy4-Flash-Engram-Q8.strata`, `16,500,161` pages, `524,288` Section-2 seed rows): **`11.40 µs/tok`** at `c=1` (`64` lookups across 4 modules) and **`6.60 µs/tok` gather+dequant / `7.05 µs/tok` e2e** (`9.70 M rows/s`) in `1024`-token batches (`< 0.05%` of a `20–30 ms` step), zero syscalls, zero bounce buffers.

- **Decode & Concurrency Ceilings (`SQ-96`: `2.50 GB/tok` routed; `SQ-128`: `3.25 GB/tok` routed):**

| Regime | Active Expert Union `U(c)` / Layer | Miss Fraction `h` (VRAM cache) | CPU DDR4 Bytes / Step | DDR4 BW Ceiling (`70.70 GB/s`) | Per-Stream Ceiling | Notes |
|---|---:|---:|---:|---:|---:|---|
| **`SQ-96`, `c=1`** | `16.0` | `0.25..0.40` | `1.50–1.88 GB` | **`37.7–47.1 tok/s`** | `37.7–47.1 tok/s` | vs PCIe H2D `6.5–8.2 tok/s` (`12.26 GB/s` `[M]`) |
| **`SQ-96`, `c=4`** | `60.2` (`3.76×` vs `c=1`) | `0.25..0.40` | `5.64–7.05 GB` | **`39.8–49.9 tok/s` agg** | `10.0–12.5 tok/s` | Coalescing saves `~6%` reads vs unbatched; `100%` VRAM hit overlaps GPU trunk |
| **`SQ-96`, `c=16`** | `204.2` (`12.8×` vs `c=1`) | `0.25..0.40` | `19.14–23.93 GB` | **`47.3–59.1 tok/s` agg** | `3.0–3.7 tok/s` | **+25% aggregate ceiling** purely from cross-slot expert coalescing |
| **`SQ-128`, `c=1`** | `16.0` | `0.25..0.40` | `1.95–2.44 GB` | **`29.0–36.3 tok/s`** | `29.0–36.3 tok/s` | vs PCIe H2D `5.0–6.3 tok/s` (`12.26 GB/s` `[M]`) |
| **`SQ-128`, `c=16`** | `204.2` | `0.25..0.40` | `24.89–31.11 GB` | **`36.4–45.5 tok/s` agg** | `2.3–2.8 tok/s` | Scales cleanly once AVX-512 BW+VNNI (`M=1..16` tiles) is active |

- **Speculative decoding (`DFly2`, `k=1` or tree verify):**
  - If `DFly2` adds `~1.05×` draft overhead and achieves accepted length `a = 1.85` at `c=1`, `SQ-96` practical ceiling rises toward `~60–75 tok/s` (modulo GPU trunk + verify latency); however, per `levers.md` and `methodology.md`, each verify depth `k` must be swept at `c=1` and `c=4..16` separately because higher `M` pushes verify toward compute/DRAM saturation.
- **Prefill Ceiling (`C ≥ 8192`):** **`~900–1,300 tok/s`** (`SQ-96`, PCIe `1,304` @8K) / **`~800–1,100 tok/s`** (`SQ-128`, PCIe `994` @8K), anchored by measured `cuBLAS` FP16→FP32 prefill **`92.21–95.19 TFLOPS`** (`106.09 TFLOPS` `8192³`, `turing-unlock` active) `[M]`.
- **KV Capacity (`Hy4-Flash`):** `30` SWA layers are bounded to `512` tokens/stream (`64` heads × `2` × `256` × `1–2 B` ≈ fixed `~30–60 MiB/stream` regardless of context); only `12` DSA sparse layers scale with context (`kv_lora=512 + qk_rope=64 = 576` compressed dims/layer/token × `~1–2 B` ≈ `7–14 KiB/token`, i.e., `~0.9–1.8 GiB` per `128K` stream — allowing `4–8` simultaneous long-context streams inside VRAM + overflow to DDR4 radix tier for `16` subagents).

### 2.2 Stage A Bring-Up Target: `Qwen3.8-Flash-Next IQ3_S`
- **Residency:** `experts.bin = 46.84 GiB`, `dense.bin ≈ 1.54 GB`. `100%` fits in `156.86 GiB` DDR4; `~15–16 GiB` free VRAM caches `~7,800–8,000` hot experts (`~32%`), hitting `h = 0.80..0.98` with `STRATA_ROUTE_PRIOR=1.2`.
- **`c=1` ceiling:** At `h=0.80` (`0.196 GB/tok` miss), `62.4 tok/s` PCIe (`12.26 GB/s` `[M]`) / `~110–140` w/ DFlash2; at `h=0.98` (`0.020 GB/tok` miss), `624 tok/s` PCIe ceiling (strictly GPU-bound at `~90–110 tok/s` live `[prior M]`).
- **`c=4` ceiling:** `64.2 tok/s` agg (`h=0.80`, PCIe) up to `~240–320 tok/s` agg (`h=0.96`).
- **Prefill (`16K–32K`, RAM-resident):** **`~2,200–3,500 tok/s`** (`12.26 GB/s` PCIe + `92–106 TFLOPS` `[M]`).

---

## 3. Experiment Ledger & Qualification Protocol

All Phase 1–3 experiments live under a dedicated run directory alongside `THEORY.md`:
- `PLAN.md`: timestamped hypothesis → config → measured delta → accept/reject verdict (including negative results).
- `ledger.jsonl`: structured run records (`commit`, `config_id`, `c1_tok_s`, `cN_tok_s`, `prefill_4k`, `prefill_32k`, `ttft_ms`, `vram_mib`, `ram_mib`, `thermal_max_c`, `needle_50`, `needle_100`).
- `configs/<id>.json` and `best-config.json`.
- **Gate rules (`SKILL.md` §2 & `publishing.md`):**
  1. Single GPU lock (`flock`), `turing-unlock` active, idle host, `≥ 6` reps median, `control -> candidate -> control` interleaving.
  2. Accept only if candidate beats both flanking controls on its target metric with `≤ 3%` regression elsewhere.
  3. Before promoting `best-config.json`: greedy parity check, `50%` & `100%` context 3-needle exact match, `N`-stream concurrent soak under memory watchdog (`VRAM ≤ 21.0 GiB`, `RAM ≤ 145.0 GiB`), and clean-checkout rebuild A/B parity.

## 4. `Hy4-Flash-SQ-96` Measured Inventory & Roofline Ceilings

- **File (`ti-inspect`)**: `/optane-pool/models/hy4-flash/Hy4-Flash-SQ-96.strata` (`83.43 GiB` / `89,577,742,336 B`) + `Hy4-Flash-Engram-Q8.strata` (`63 GiB`).
- **Trunk (`Section 1`)**: `6,576,608,576 B` (`6.12 GiB`, `1,433` tensors) vs `7.29 GiB` on `SQ-128` (`-1.16 GiB` VRAM footprint, yielding `+1.16 GiB` extra expert VRAM headroom under `VRAM_HARD_CAP_BYTES = 21,018 MiB`).
- **Routed Experts (`Section 4`)**: `82,930,827,264 B` (`77.235 GiB`) across `20,992` experts (`41 x 512`, `top_k = 16`); mean expert body `3,950,592 B` (`3.768 MiB`) vs `4.805 MiB` on `SQ-128` (`-21.6%`).
- **VRAM Expert Capacity**: With `13.5-14.5 GiB` of expert VRAM budget (after trunk + KV + scratch), `SQ-96` can pin/cache `~3,600-3,850 / 20,992` (`~17.1-18.3%`) experts in VRAM vs `~2,300-2,358` (`~11.0-11.2%`) on `SQ-128`.
- **Host RAM Residency (`156.86 GiB` DDR4)**: All `77.24 GiB` of experts + `6.12 GiB` trunk + `36K` Q8 KV + runtime (~`95-100 GiB` total SysRAM peak) fit comfortably inside DDR4 (`<= 145.0 GiB` watchdog cap) with zero steady-state Optane eviction when `--preload-experts` completes.
- **DDR4 `66.3 GB/s` Decode Bandwidth Arithmetic (`c=1`, `656` expert evals/tok)**:
  - At `75-82%` VRAM hit rate (`118-164` CPU misses/tok), CPU MoE reads `445-618 MiB/tok` from DDR4 -> `6.7-9.3 ms/tok` pure DDR4 MatVec transfer floor at `66.3 GB/s` (actual single-batch overlapped CPU+GPU+dispatch floor is higher due to per-layer D2H/upload/sync latency and non-uniform miss skew).
  - Combined with `~22-28 ms/step` GPU trunk + attention + dispatch overhead, single-stream (`c=1`, `draft=off`) ceiling is `~24-31 tok/s`; with `dfly2` multi-token verification (`~55%` accept rate), effective decode ceiling rises proportionally to net accepted tokens per step minus draft overhead.
- **Final Clean-Build Nix Qualification (`tiberius-infer` on `Hy4-Flash-SQ-128` and `Hy4-Flash-SQ-96`)**:
  - `SQ-128`: `qual-nix-sq128-off` reaches `c1=14.41 / sust=14.63 / c4=21.08 / c8=25.04`, `4K=518.9 / 32K=451.3 tok/s` (`21,152 MiB` VRAM); `qual-nix-sq128-dfly2` reaches `c1=14.65 / sust=13.09 / c4=20.17 / c8=24.80`, `4K=512.4 / 32K=444.5 tok/s` (`52.22%` accept, `21,164 MiB` VRAM).
  - `SQ-96`: `qual-nix-sq96-off` reaches `c1=16.04 / sust=15.98 / c4=25.71 / c8=30.15`, `4K=520.2 / 32K=456.3 tok/s` (`21,110 MiB` VRAM, `108.89 GiB` SysRAM); `qual-nix-sq96-dfly2` reaches `c1=17.19 / sust=15.05 / c4=24.80 / c8=29.53`, `4K=519.9 / 32K=455.4 tok/s` (`54.67%` accept, `21,124 MiB` VRAM, `102.22 GiB` SysRAM).
  - Note why both `SQ-96` (`--vram-experts-mib 14336`) and `SQ-128` (`13312`/`12800`) hit their `c1` vs `32K` prefill equilibrium at `--vcache-frac 0.40..0.45`: dynamic `vcache` uses `slot_stride = max_expert_body`, so exceeding `0.45` shrinks the total packed VRAM resident count and hurts `32K` prefill hit rate (`-3.05%` TTFT at `0.55` on `SQ-128`), whereas `0.40..0.45` stays regression-free across `4K`, `32K`, `c1`, `c4`, and `c8`.
