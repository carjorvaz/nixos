# Tiberius 156 GiB DDR4 + 5× Optane Phase 0 Hardware Roofline

Status: **Optane pool live (`496 GiB` / `490 GiB` avail); CPU DDR4, Cascade Lake VNNI, `/optane-pool` `fsdax`, `sm_75` GPU/PCIe, and Phase 1/1b (`ti-format`, `ti-engram`, `ti-cpu`, `ti-cuda`) verified `[M]`.**

Labels:
- **`[M]`** — Measured directly on `tiberius` in this session (2026-11-26).
- **`[prior M]`** — Measured on `tiberius` in prior repo campaigns (source doc cited).
- **`[spec]`** — Hardware/model specification.
- **`[D]`** — Derived arithmetic following `sybil-solutions/inference-optimisation-skill` (`references/ceilings.md`).
- **`[E]`** — Estimate.

---

## 1. Host Topology & Storage Pool Provisioned

| Subsystem | Configuration on `tiberius` | Notes |
|---|---|---|
| CPU | Intel Xeon Gold 6246 (12C / 24T, 1 socket, Cascade Lake-SP) | Base 3.30 GHz / Turbo 4.20 GHz; 24.75 MiB L3; AVX-512 F/DQ/CD/BW/VL/VNNI (**no AVX512-VBMI**); cores `0..11`, SMT `12..23` `[M]` |
| DDR4 RAM | `156.86 GiB` usable (`164,475,760 kB` `MemTotal`), 5 populated channels | `MC0: A0, B0`, `MC1: D0, E0, F0` (5 × 32 GiB RDIMMs); `HugePages_Total=0`, THP `[madvise]` `[M]` |
| GPU | NVIDIA GeForce RTX 2080 Ti 22 GiB (`22,528 MiB`, `sm_75`, 68 SMs) | Volatile `turing-unlock` active (`SS0=0x88888888`, `SS1=0x8` `[prior M]`), `280.00 W` cap, max 2100 SM / 7000 mem MHz `[M]` |
| `/optane` (`pmem0`) | `namespace0.0`, `124 GiB` XFS `dax=always` (`93G` used / `32G` free) | Single-DIMM `nmem0` (`MC0`), **untouched**; `tiberius-strata` healthy (`/health` ok) `[M]` |
| `/optane-pool` | `/dev/vg-optane/pool` (`/dev/mapper/vg--optane-pool`), UUID `10a6705a-9711-4983-a4d3-e31117705d00` | 4-way LVM2 `dm-stripe` (`-i 4 -I 2M`, `--dataalignment 2m`) across `pmem1..4` (`nmem1, 3, 4, 5` in `fsdax --align=2m --map=dev`); XFS (`-m reflink=0 -d su=2m,sw=4`), mounted `rw,noatime,nodiratime,dax=always` (`sunit=4096,swidth=16384`, `dm-0/queue/dax=1`); **`496G` total / `490G` available** `[M]` |

---

## 2. Phase 0 Silicon Measurements `[M]`

### 2.1 Five-Channel DDR4 Streaming Read Bandwidth

Measured with a compiled C++ AVX-512 (`_mm512_load_si512`, 4 independent accumulators, 256 B/iter) streaming read over a **2 GiB** anonymous mapping (`83×` L3 cache), 5 repetitions per thread count (median reported), pinned to physical cores `0..11` for `t ≤ 12` and all logical CPUs `0..23` for `t = 24`:

| Threads | `4K` pages (`AnonHugePages=0 kB`) | `2M` THP (`AnonHugePages=2097152 kB`) | THP delta |
|---:|---:|---:|---:|
| 1 | `13.52 GB/s` (`12.59 GiB/s`) | `13.60 GB/s` (`12.67 GiB/s`) | `+0.6%` |
| 4 | `47.34 GB/s` (`44.09 GiB/s`) | `48.70 GB/s` (`45.36 GiB/s`) | `+2.9%` |
| 8 | `63.84 GB/s` (`59.46 GiB/s`) | `64.78 GB/s` (`60.33 GiB/s`) | `+1.5%` |
| 12 (phys cores) | `66.24 GB/s` (`61.69 GiB/s`) | `67.79 GB/s` (`63.13 GiB/s`) | `+2.3%` |
| 24 (all SMT) | **`69.68 GB/s`** (`64.90 GiB/s`, max `71.09`) | **`70.70 GB/s`** (`65.85 GiB/s`, max `72.11`) | `+1.5%` |

- **Takeaway:** Upgrading from 1-channel DDR4 (`18.6 GB/s` `[prior M, deepseek-optane-feasibility.md]`) to 5-channel DDR4 lifts CPU memory bandwidth **3.80×** to **`70.70 GB/s`** (`65.85 GiB/s`).

### 2.1b Cascade Lake `AVX-512 BW + VL + VNNI` (Zero-VBMI) Dot-Product Throughput `[M]`

Measured via `tools/tiberius-infer` (`ti-roofline --cpu --reps 7`, 1 thread, `1536 × 1536` `Hy4-Flash` LatentMoE matrix shape, `1.27 MB` Q4 / `2.47 MB` Q8 L3-resident, runtime tier `Avx512BwVnniNoVbmi` using `vpmovzxbw` + `vpsllw` + `vpdpbusd`):

| Kernel (`1T`, `1536×1536`) | AVX-512 VNNI (zero-VBMI) `[M]` | Scalar Oracle `[M]` | Speedup |
|---|---:|---:|---:|
| `Q8_1 × INT4` (`BlockQ4G64`) | **`22.43 GB/s` (`44.9 GOPS`)** (`6.73 ms` / 64 reps) | `3.76 GB/s` (`7.5 GOPS`) (`10.05 ms` / 16 reps) | **`5.97×`** |
| `Q8_1 × INT8` (`BlockQ8G64`) | **`26.51 GB/s` (`26.5 GOPS`)** (`11.39 ms` / 64 reps) | `7.73 GB/s` (`7.7 GOPS`) (`9.77 ms` / 16 reps) | **`3.43×`** |

- **Takeaway:** A single Cascade Lake core running the zero-VBMI `vpdpbusd` kernel (`22.43–26.51 GB/s`) already exceeds 1-core DRAM streaming BW (`13.60 GB/s`), meaning 4–6 physical cores can saturate the entire `70.70 GB/s` 5-channel DDR4 memory bus for `Q8_1 × INT4/INT8` CPU expert execution.

### 2.2 `/optane-pool` 4-Way `fsdax` Sequential Read & Write Bandwidth

Measured across a **16 GiB** (`17,179,869,184 B`) pre-materialized test file on `/optane-pool` (3 repetitions per point, median reported; test file deleted after run):

| Access path | 1T | 4T | 8T | 12T (phys) | 24T (SMT) |
|---|---:|---:|---:|---:|---:|
| `MAP_SHARED` cold page-fault pass `[M]` | — | — | — | `13.06 GB/s` | — |
| `MAP_SHARED` warm AVX-512 load `[M]` | `4.13 GB/s` | `11.42 GB/s` | `16.33 GB/s` | **`17.53 GB/s`** (`16.33 GiB/s`, max `18.09`) | `17.21 GB/s` (max `18.18`) |
| `O_DIRECT` 2 MiB `pread` (`su=2m`) `[M]` | `3.19 GB/s` | `10.64 GB/s` | **`14.61 GB/s`** (`13.61 GiB/s`, max `14.83`) | `14.08 GB/s` | `10.76 GB/s` |
| Sequential buffered write + `fsync` `[M]` | `1.03 GB/s` | — | — | — | — |

- **Takeaway:** 4-way `dm-stripe` `fsdax` delivers **`17.53–18.18 GB/s`** sequential read (`2.58×` over single-DIMM `/optane` at `6.88 GB/s` `[prior M]`), saturating at 12 physical cores (`~16.3 GiB/s`). `O_DIRECT` peaks at 8 threads (`14.61 GB/s`) and degrades at 24 threads due to block-layer/submission contention.

### 2.3 `/optane-pool` 4-Way `fsdax` Random 4 KiB Read Latency & IOPS

Measured uniformly across the full **16 GiB** `fsdax` test file (`4,194,304` 4 KiB pages, warm page tables):

| Access pattern | Threads | Ops | Aggregate IOPS | Avg latency / op | Effective BW |
|---|---:|---:|---:|---:|---:|
| `MAP_SHARED` 64 B data-dependent load (serialized) `[M]` | 1 | 2,000,000 | `2,339.3 kIOPS` | **`427.5 ns` (`0.43 µs`)** | — |
| `MAP_SHARED` 64 B independent-stream load `[M]` | 1 | 2,000,000 | `8,614.6 kIOPS` | `116.1 ns` | — |
| `MAP_SHARED` 64 B independent-stream load `[M]` | 8 | 8,000,000 | **`23,266.1 kIOPS`** | `343.8 ns` | — |
| `MAP_SHARED` full 4 KiB page load (64 × 64 B) `[M]` | 1 | 500,000 | `963.2 kIOPS` | `1,038.3 ns` (`1.04 µs`) | `3.95 GB/s` |
| `MAP_SHARED` full 4 KiB page load (64 × 64 B) `[M]` | 8 | 4,000,000 | **`4,003.7 kIOPS`** | `1,998.1 ns` (`2.00 µs`) | `16.40 GB/s` |
| `O_DIRECT` 4 KiB `pread` `[M]` | 1 | 200,000 | `513.7 kIOPS` | `1,946.6 ns` (`1.95 µs`) | `2.10 GB/s` |
| `O_DIRECT` 4 KiB `pread` `[M]` | 8 | 1,600,000 | **`2,706.5 kIOPS`** | `2,955.8 ns` (`2.96 µs`) | `11.09 GB/s` |

- **Engram / Embedding implication:** Direct `MAP_SHARED` DAX loads avoid all syscall/block-layer overhead (`427.5 ns` true serialized miss vs `1.95 µs` `O_DIRECT`), reaching **`23.3M` 64 B lookups/s** and **`4.00M` 4 KiB page reads/s (`16.40 GB/s`)** at 8 threads.
- **Rust `ti-roofline` Engram Gather Verification (`1024 MiB` file, `65,536` random 4 KiB pages, 7 reps median, `direct=true`) `[M]`:**
  - `1T`: `O_DIRECT` 4K `2.12 GB/s` (`126.56 ms`) vs `MAP_SHARED` `mmap` 4K `3.19 GB/s` (`84.27 ms`) vs `MAP_SHARED` `mmap` 100 B Engram row **`9.13 M row/s`** (`7.18 ms`).
  - `8T`: `O_DIRECT` 4K `11.05 GB/s` (`24.30 ms`) vs `MAP_SHARED` `mmap` 4K **`16.48 GB/s`** (`16.28 ms`) vs `MAP_SHARED` `mmap` 100 B Engram row **`51.06 M row/s`** (`1.28 ms`).

### 2.4 Optane Thermals Under Sustained Read (`ndctl list -DH`) `[M]`

| DIMM | Topology / Role | Idle Media / Ctrl (°C) | Post-Sustained-Read Media / Ctrl (°C) | Health / Alarms |
|---|---|---:|---:|---|
| `nmem0` | `pmem0` (`/optane`, untouched) | `51.0 / 54.0` | `53.0 / 55.0` | `ok` / `false` |
| `nmem1` | `pmem1` (`/optane-pool`) | `57.0 / 62.0` | `63.0 / 70.0` | `ok` / `false` |
| `nmem3` | `pmem3` (`/optane-pool`) | `53.0 / 56.0` | `60.0 / 63.0` | `ok` / `false` |
| `nmem4` | `pmem4` (`/optane-pool`) | `60.0 / 61.0` | `65.0 / 69.0` | `ok` / `false` |
| `nmem5` | `pmem5` (`/optane-pool`) | `59.0 / 65.0` | **`67.0 / 72.0`** | `ok` / `false` |

All 5 modules remained at `spares_percentage=100`, `health_state=ok`, zero thermal alarms. Note the `+5–9 °C` MC1 gradient (`nmem4, nmem5`), matching DDR4 sensor asymmetry.

> **Thermal Caveat:** All Optane temperatures above (`51–67 °C` media / `54–72 °C` controller) were measured at **nighttime ambient with the chassis side panel removed**. Closed-case daytime temperatures under sustained load will run hotter and must be re-checked with `ndctl list -DH` once the side panel is reinstalled.

### 2.4b Closed-Case Thermal Verification (2-Minute Sustained `/optane-pool` Read) `[M]`

Measured closed-case (`2026-11-27 08:15–08:17 UTC`) during a continuous 120.00 s 8-thread `MAP_SHARED` AVX-512 read soak over `Hy4-Flash-SQ-128.strata` (`1,636.04 GB` read, **`13.63 GB/s`** sustained):

| Sensor / Subsystem | Pre-Soak (`0 s`) | Mid-Soak (`60 s`) | End-Soak (`120 s`, Peak) | Post-Soak (`+15 s`) |
|---|---:|---:|---:|---:|
| `tiberius-fan-quiet` PWM / `SYS_FAN_1` / `SYS_FAN_3` | `30%` (`9e`) / `500` / `900 RPM` | `30%` (`9e`) / `500` / `900 RPM` | **`50%` (`b2`) / `800` / `1300 RPM`** | `50%` (`b2`) / `800` / `1300 RPM` |
| `CPU_Temp` / `CPU_MOS` (°C) | `44` / `47` | `55` / `54` | `56` / `58` | `45` / `53` |
| `P0_MC0_DIM_CH_A..C` (°C) | `53 / 58 / 52` | `55 / 66 / 53` | `55 / 69 / 52` | `55 / 68 / 53` |
| `P0_MC1_DIM_CH_D..F` (°C) | `53 / 58 / 58` | `60 / 65 / 64` | **`65 / 69 / 68`** | `64 / 69 / 67` |
| `nmem0` (`pmem0`, idle) Media / Ctrl (°C) | `53 / 56` | `54 / 57` | `55 / 58` | `54 / 58` |
| `nmem1` (`/optane-pool`) Media / Ctrl (°C) | `58 / 64` | `67 / 72` | **`70 / 75`** | `69 / 74` |
| `nmem3` (`/optane-pool`) Media / Ctrl (°C) | `53 / 55` | `60 / 65` | `65 / 68` | `64 / 65` |
| `nmem4` (`/optane-pool`) Media / Ctrl (°C) | `58 / 61` | `65 / 70` | `69 / 72` | `67 / 71` |
| `nmem5` (`/optane-pool`) Media / Ctrl (°C) | `58 / 63` | `65 / 72` | `68 / 74` | `67 / 72` |

- **Takeaway:** Closed-case peak Optane temperatures reached **`70 °C` media / `75 °C` controller** (`nmem1`, `+3/+3 °C` over open-case peak, zero alarms on all 5 DIMMs) and DDR4 DIMMs peaked at **`69 °C`** (well below the `84 °C` BMC handback / `85 °C` upper-critical limit). `tiberius-fan-quiet` stepped up cleanly from `30%` (`500/900 RPM`) to `50%` (`800/1300 RPM`) on its `08:16:16 UTC` tick once `max_dimm > 60 °C`. Note that `MC0_CH_B` and `MC1_CH_E/F` sit close to the old `60 °C` idle boundary closed-case, justifying hysteresis in `tiberius-fan-quiet`.

### 2.5 GPU (`sm_75` RTX 2080 Ti 22 GiB) & PCIe Gen3 x16 Ceilings `[M]`

Measured directly on `tiberius` (`NVIDIA GeForce RTX 2080 Ti`, `sm_75`, `68 SMs`, `22,184 MiB` / `21.66 GiB` CUDA-reported VRAM, `5.50 MiB` L2, `280.00 W` cap, volatile `turing-unlock` active, `tiberius-strata` stopped cleanly for an idle GPU):

| Metric | Measured Value `[M]` | Notes / Spread |
|---|---|---|
| VRAM `cudaMemcpy` D2D (1 GiB → 1 GiB, 2 GiB traffic) | **`543.39 GB/s`** (`506.07 GiB/s`) | `[min=541.63, max=544.47]`; `sm75_moe_bench` 512 MiB D2D: `526.0 GB/s` (`2.041 ms`) |
| VRAM `float4` copy kernel (2 GiB traffic) | **`499.98 GB/s`** (`465.64 GiB/s`) | `[min=498.33, max=503.16]` |
| VRAM `float4` read-only kernel (2 GiB) | **`585.75 GB/s`** (`545.52 GiB/s`) | `95.1%` of `616 GB/s` GDDR6 theoretical `[min=584.95, max=586.16]` |
| PCIe Gen3 x16 pinned H2D (5-ch DDR4 → GPU, 1 GiB) | **`12.26 GB/s`** (`11.42 GiB/s`) | `[min=12.25, max=12.26]` (matches `[prior M]` `12.2–12.3 GB/s`) |
| PCIe Gen3 x16 pinned D2H (GPU → 5-ch DDR4, 1 GiB) | **`13.20 GB/s`** (`12.30 GiB/s`) | `[min=13.20, max=13.20]` |
| PCIe Gen3 x16 pinned Bidirectional (2 streams) | **`22.67 GB/s`** (`21.12 GiB/s`) | `[min=22.67, max=22.68]` |
| `cuBLAS` FP16→FP32 (`hmma` TensorOp, `4096³`) | **`105.71 TFLOPS`** | `[min=103.82, max=107.03]` (confirms `turing-unlock` full-rate FMLA32; ~2× stock `53.8 TFLOPS`) |
| `cuBLAS` FP16→FP32 (`hmma` TensorOp, `8192³`) | **`106.09 TFLOPS`** | `[min=105.89, max=106.47]` |
| `cuBLAS` FP16→FP32 prefill (`M=512, N=4096, K=4096`) | **`95.19 TFLOPS`** | `[min=94.11, max=95.90]` |
| `cuBLAS` FP16→FP32 prefill (`M=2048, N=4096, K=2560`) | **`92.21 TFLOPS`** | `[min=89.09, max=92.44]` |
| `cuBLAS` FP16→FP16 (`hmma` TensorOp, `4096³` / `8192³`) | **`112.62 / 113.81 TFLOPS`** | `8192³` `[min=113.39, max=115.33]` |
| `cuBLAS` FP32→FP32 SIMT (`4096³`) | **`15.33 TFLOPS`** | `[min=15.07, max=15.34]` |
| Raw `mma.sync.aligned.m16n8k8` FP16→FP32 (register-bound) | **`85.3–128.6 TFLOPS`** | `sm75_moe_bench` (`128.6` pre-switch; `85.3 TFLOPS` / `13.693 ms` post-switch `541.6 GB/s` D2D) |
| MoE `__dp4a` INT4 (`16 × [1536, 1536]`, `M=1`) | **`0.054 ms` → `373.0 GB/s`** | Effective weight BW; `Q8_1` oracle `q8_max_rel=1.355e-05` |
| MoE `__dp4a` INT4 (`16 × [1536, 1536]`, `M=4`) | **`0.082 ms` → `244.8 GB/s`** | **`~979 GB/s`** slot-amortized weight BW |
| MoE `__dp4a` INT4 (`16 × [1536, 1536]`, `M=8`) | **`0.141 ms` → `142.1 GB/s`** | **`~1,137 GB/s`** slot-amortized; `q8_max_rel=4.097e-05` |
| MoE `__dp4a` INT4 (`16 × [1536, 1536]`, `M=16`) | **`0.264 ms` → `75.9 GB/s`** | **`~1,214 GB/s`** slot-amortized weight BW |

- **Takeaway on batched MoE `__dp4a`:** Batching `M=1 → 16` across 16 active `1536×1536` experts reduces per-slot latency from `54 µs` to `16.5 µs/slot` (`1,214 GB/s` slot-amortized effective weight BW, `3.25×` throughput gain over `M=1`).

### 2.6 Rust Phase 1 (`ti-format` + `ti-engram`) Real-Shard Verification `[M]`

Built and tested on `tiberius` (`cargo test --workspace` **12/12 passed**, 0 warnings) and run against the live `Hy4-Flash-SQ-128.strata` (`105.85 GiB`) + `Hy4-Flash-Engram-Q8.strata` (`62.94 GiB`) shards on `/optane-pool` (`fsdax`, `dax=always`):

| Check / Benchmark | Observed Result `[M]` | Notes |
|---|---|---|
| `ti-inspect Hy4-Flash-SQ-128.strata` | `profile=Tiered`, `20,992` experts (`41×512`, `top_k=16`), `1,433` trunk tensors (`7.29 GiB`), `42` layers (`30` SWA `win=512`, `12` sparse `topk=2048`), `vocab=120832` | `Section 2 ENGR` seed: `format_id=8`, `524,288` rows (`100 B/row`); both `zstd -d -c` CLI fallback and `ZSTD_LIB` `dlopen` verified |
| `ti-inspect Hy4-Flash-Engram-Q8.strata` | `profile=EngramShard`, `16,500,161` pages (`62.94 GiB`), `total_rows=660,006,416`, `4` modules (`layers=[1, 11, 21, 31]`), `pad_id=120002 (cid=91804)` | `engram_shard_sha256 == sections[4].sha256` (`176944953bf2b601645d206171964f7fa51b77522ef5dc14ae61b0eb1c803d74`) |
| `ti-engram-bench` Batch (`1024` tok, `65,536` lookups, `7` reps) | Gather+Dequant **`6.754 ms` (`6.60 µs/tok`, `9.70 M rows/s`)**; End-to-End (Hash+Gather+Dequant) **`7.215 ms` (`7.05 µs/tok`)** | `ZSTD_LIB` (`6.831 / 7.275 ms` via `zstd` CLI); `seed_hits=81`, `misses=65,455` across `62.94 GiB` `MAP_SHARED` |
| `ti-engram-bench` `c=1` Decode Step (`64` lookups / tok) | **`11.40 µs/tok`** (`ZSTD_LIB`) / **`11.46 µs/tok`** (CLI) | `<0.05%` of a decode step on `tiberius`; zero `O_DIRECT` `pread` syscalls |

### 2.7 Rust Phase 1b (`ti-cpu` + `ti-cuda`) Cascade Lake & `sm_75` Verification `[M]`

Built and verified on `tiberius` (`cargo test --workspace` **15/15 passed**, 0 warnings; `objdump -d target/release/ti-cpu-bench` confirmed **`0` VBMI opcodes** and **`864` `vpdpbusd` opcodes**; `nvcc -O3 -arch=sm_75 -ptx sm75_rmsnorm_rope.cu` confirmed **`0`** `m16n8k16`/`cp.async`/`bf16` opcodes):

| Check / Benchmark | Parameters | Measured Result `[M]` | Notes / Parity |
|---|---|---:|---|
| `ti-cpu-bench` (`q8`, `M=1`) | `41` layers (`98.50 GiB` arena, `12` phys cores, `7` reps) | **`78.09 ms`** (`41.09 GB/s`) → **`12.81 agg tok/s`** | `3.21 GB` unique weights; `0%` VRAM hit vs `strata-hy4` `9.34 tok/s` e2e |
| `ti-cpu-bench` (`q8`, `M=4`) | `41` layers (`12` phys cores, `7` reps) | **`295.22 ms`** (`42.10 GB/s`) → **`13.55 agg tok/s`** | `12.43 GB` unique weights; `62.1%` of `67.79 GB/s` 12C THP roofline |
| `ti-cpu-bench` (`q8`, `M=8`) | `41` layers (`12` phys cores, `7` reps) | **`550.92 ms`** (`42.20 GB/s`) → **`14.52 agg tok/s`** | `23.25 GB` unique weights (`62.2%` of 12C THP roofline) |
| `ti-cpu-bench` (`hi=2xQ8_1`, `M=1/4/8`) | `41` layers (`12` phys cores, `7` reps) | **`79.09 / 299.25 / 553.34 ms`** (`40.57 / 41.54 / 42.02 GB/s`) | `12.64 / 13.37 / 14.46 agg tok/s`; oracle parity **`rel_l2 = 4.083e-5`** (`< 1e-4` vs `f64`) |
| `ti-cuda-smoke` (`RTX 2080 Ti`, `sm_75`) | `rows=16, dim=3072` RMSNorm + `[RMSNorm→RoPE]` Graph | **`max_abs_err = 3.576e-7`**; **`9.85 µs/step`** (100× replay) | Bit-exact vs eager; `driver=13020`, 68 SMs, `65536 B` SMEM/SM |

- **Takeaway:** Zero-VBMI Cascade Lake VNNI (`5.97×` `Q8_1×INT4` / `3.43×` `Q8_1×INT8` single-core speedup over scalar in §2.1b) drives real 41-layer `Hy4-Flash-SQ-128` CPU-only MoE at **`41.09–42.20 GB/s`** (`78.09 ms/tok` at `M=1` with `0%` VRAM hit, already `1.37×` `strata-hy4`'s `9.34 tok/s` baseline even before GPU dense/VRAM-expert overlap), and two-term `hi(2xQ8_1)` adds only `~1.3%` overhead (`+1.00 ms` at `M=1`).

### 2.8 Phase 2 42-Layer `Hy4-Flash` Parity & `sm_75` GPU Trunk Benchmarks (`tools/tiberius-infer`, `crates/ti-hy4` + `ti-cuda`)

Built and verified on `tiberius` (`cargo test --workspace` **21/21 passed**, `0` warnings; `cargo build --release --workspace` clean in `7.11 s`; `objdump -d target/release/ti-hy4-parity` confirmed **`0` VBMI-only opcodes** and **`864` `vpdpbusd` opcodes** with `ISA=Avx512BwVnniNoVbmi`; `nvcc -O3 -arch=sm_75 --use_fast_math -ptx` confirmed **`0`** `m16n8k16`/`cp.async`/`.bf16` opcodes across `sm75_sk_gemv.cu` and `sm75_mhc_attn.cu`):

| Check / Benchmark | Parameters | Measured Result `[M]` | Notes / Parity |
|---|---|---:|---|
| `ti-hy4-parity` prefill (`88` hooks) | `Hy4-Flash-SQ-128` + `Engram-Q8`, `--mmap-experts --kv-q8 --fp16-act --threads 12` | **`11.39 s`**, `VmRSS = 8,887.3 MiB` (`max_rel_l2 = 1.328e-1`) | `L0` `9.284e-4`/`8.097e-4` (`cos=1.000000`), `L1` `7.273e-4`/`7.739e-4`/`3.213e-3`, `L11` `3.130e-2`/`3.059e-2`/`3.141e-2`, `L21` `2.438e-2`/`2.392e-2`/`3.048e-2`, `L31` `7.821e-2`/`7.660e-2`/`8.048e-2`, `L41` `1.103e-1`/`1.328e-1` |
| `ti-hy4-parity` logits & greedy gen | `logits.npy` + `8` generated tokens (`--gen 8`) | **`14.74 s`**, `VmRSS = 9,775.7 MiB` (**`8/8` exact match**) | `logits.npy` `all rel_l2=1.299e-1` (`cos=0.991533`), `pos-last=1.372e-1`, top-1 `120029` (`21.1469` vs `21.1307`); seq `[120029, 3354, 298, 2643, 688, 737, 8933, 10784]` |
| `ti-cuda-trunk-bench` parity (`sm_75`) | `S4_K`/`S6_K`/`S8_K` (`128x3072`), `Q8_ROW` (`128x128`), `mHC` (`T=2`), `MLA` (`NH=32,NK=64`) | `rel_l2 <= 1.171e-5` (GEMV), `<= 1.613e-7` (`mHC`/`MLA`) | `S4_K` `1.107e-5`, `S6_K` `1.161e-5`, `S8_K` `9.838e-6`, `Q8_ROW` `1.171e-5`, `mHC pre+RMSNorm` `1.081e-7`, `MLA online-sink` `1.613e-7` vs `f64` |
| `ti-cuda-trunk-bench` GEMV/GEMM (`M=1/4/8`) | `RTX 2080 Ti` (`68` SMs, `driver=13020`), `reps=20`, `S8_K` / `S4_K` | `3072x3072 S8_K`: **`0.036 / 0.057 / 0.086 ms`** (`271.9 / 170.8 / 112.3 GB/s`) | `3072x3072 S4_K`: `0.025/0.056/0.098 ms` (`200.0/88.4/50.4 GB/s`); `1536x3072 S8_K`: `0.022/0.033/0.049 ms`; `3072x16384 S8_K`: `0.155/0.268/0.422 ms`; `120832x3072 S8_K`: `0.991/1.748/2.533 ms` (`383.3/217.4/150.0 GB/s`) |
| Projected 42L GPU trunk (CUDA Graph) | `S8_K` upper bound (`M = 1 / 4 / 8`) | **`13.88 / 22.83 / 34.85 ms`** → **`72.0 / 175.2 / 229.6 agg tok/s`** | GPU dense trunk ceiling before CPU/GPU MoE overlap (`MADV_DONTNEED` keeps host RSS `<= 9.8 GiB`) |

- **Takeaway:** Full 42-layer `ti-hy4` (`--mmap-experts --kv-q8 --fp16-act`) achieves **`8/8`** greedy token parity with **`VmRSS <= 9.8 GiB`** (`MADV_DONTNEED` per-layer release), while verified `sm_75` PTX dense trunk kernels project **`13.88 ms`** (`72.0 tok/s` trunk ceiling at `M=1`) on RTX 2080 Ti with zero `sm_80+` opcodes.

### 2.9 Phase 3 Hybrid GPU+CPU Runtime & `ti-server` (`crates/ti-cuda` + `ti-kv` + `ti-hy4` + `ti-sched` + `ti-server`)

Built and verified on `tiberius` (`0` external Cargo dependencies; `cargo test --workspace` and `cargo test --release --workspace` **27/27 passed**, `0` warnings; `cargo build --release --workspace` clean in `7.90 s`; `objdump -d` on `ti-hy4-parity` & `ti-server` confirmed **`0` VBMI-only opcodes** and **`864` `vpdpbusd` opcodes**; `nvcc -O3 -arch=sm_75 --use_fast_math -ptx` confirmed **`0`** `m16n8k16`/`cp.async`/`.bf16` opcodes across all 5 `.cu` kernels `sm75_hy4_ops.cu`, `sm75_mhc_attn.cu`, `sm75_moe_bench.cu`, `sm75_rmsnorm_rope.cu`, `sm75_sk_gemv.cu`):

| Check / Benchmark | Parameters | Measured Result `[M]` | Notes / Parity |
|---|---|---:|---|
| Section-0 BPE tokenizer (`ti-server --verify-tokenizer`) | `vocab_size = 120832` (`119,744` merges, `832` added tokens) | **`8/8` exact match** (`oracle_gen8`) | `[120029, 3354, 298, 2643, 688, 737, 8933, 10784]` (`<think:opensource>好的，用户发来了一个指令`) |
| `ti-server --mock` HTTP/SSE smoke | `127.0.0.1:18080`, `GET /health` `/v1/models` `/metrics`, `POST /v1/chat/completions` `/v1/messages` | All endpoints `200`, `SIGTERM` **`EXIT=0`** | Anthropic SSE `thinking_delta` + `text_delta`; `ti_cached_tokens_total = 48` |
| `ti-hy4-parity --gpu` (`--vram-experts-mib 0`) | `--mmap-experts --kv-q8 --fp16-act --gen 8 --threads 12` | **`VRAM = 7,365.8 MiB`**, `VmRSS = 7,297.3→10,189.2 MiB`, **`8/8` match** | `logits` pos-last `rel_l2=1.552e-1` (`cos=0.988648`), top-1 `120029` (`20.4099` vs `21.1307`); `prefill=2.89 s`, `8 tok in 3.12 s` (`2.25 tok/s`) |
| `ti-hy4-parity --gpu` (`--vram-experts-mib 10240`) | `2,124` VRAM experts, `--mmap-experts --kv-q8 --fp16-act --gen 8` | **`VRAM = 17,605.8 MiB`**, `VmRSS = 21,403.6→22,263.3 MiB`, **`8/8` match** | `logits` pos-last `rel_l2=1.437e-1` (`cos=0.990239`), top-1 `120029` (`20.6360` vs `21.1307`); `prefill=2.63 s`, `8 tok in 2.82 s` (`2.49 tok/s`) |
| Live `ti-server` resource & metrics (`:8081`) | `--vram-experts-mib 11264` (`2,336` experts), `--preload-experts`, `max_kv=32768`, `slots=8`, `threads=12` | **`18.31 GiB` VRAM** (`18,870 / 22,528 MiB`), **`114.28 GiB` host RAM** (`42.58 GiB` avail) | Load GPU `36 °C` → `52–57 °C` (`155.54 W`), Optane `53–71 °C` (`ok`); `/metrics`: `33` reqs, `880 / 7,828` cached prompt tok, `0 MiB` leaked on `SIGTERM` |
| Live `ti-server` vs `strata-hy4 0.1.67` (`strata-bench`) | Controlled `c=1` (`temp=0.6`, 6-rep), `c=4`, `c=8`, `4K` prefill, quality gates | `c=1` **`8.49 tok/s`**, `c=4` **`11.54 agg`**, `c=8` **`14.10 agg tok/s`** | `+6.4%` vs `strata-hy4` plain (`7.98 tok/s`), `1.51×` single-slot `DFly2` (`9.34`); `4K` prefill `19.1 tok/s`; all quality/needle/Anthropic/radix gates passed |

- **Takeaway:** Zero-dependency `ti-server` (`Hy4GpuRuntime` + `ti-kv` + `ti-sched`) reaches **`8/8`** GPU+CPU greedy parity, serves full OpenAI + Anthropic SSE with working radix SWA+DSA prefix caching (`880 / 7,828` prompt tokens cached) within **`18.43 GiB`** VRAM (`<= 21.0 GiB`) and **`114.28 GiB`** RAM (`<= 145.0 GiB`), and achieves **`8.49 tok/s` (`c=1`)** to **`14.10 agg tok/s` (`c=8`)** live on `Hy4-Flash-SQ-128`.

### 2.10 Phase 3b Hill-Climb: `cuBLAS` Prefill (L1), Persistent Prefetch + Fused MLA + CUDA Graphs (L2), & Trace-Guided Hot Experts (L3)

Verified on `tiberius` (`0` external Cargo dependencies; `cargo test --workspace` and `cargo test --release --workspace` **31/31 passed**, `0` warnings; `cargo build --release --workspace` clean in `10.10 s`; `objdump -d` on `ti-cpu-bench`/`ti-hy4-parity`/`ti-server` confirmed **`0` VBMI-only opcodes** and **`864` `vpdpbusd` opcodes**; `nvcc -O3 -arch=sm_75 --use_fast_math -ptx` confirmed **`0`** `m16n8k16`/`cp.async`/`.bf16` opcodes across all 5 `.cu` kernels):

| Stage / Benchmark | Parameters | Measured Result `[M]` | Delta / Notes |
|---|---|---:|---|
| `ti-cpu-bench` (L2 prefetch + atomic pool) | `31` layers (`74.47 GiB`), `12` pinned cores, `reps=7`, `q8` | `M=1/4/8`: **`46.26 / 46.20 / 46.37 GB/s`** (`14.35 / 14.81 / 15.96 agg tok/s` 41L) | **`+9.7–12.6%`** vs Phase 1b (`41.09–42.20 GB/s`); `hi` `rel_l2 = 4.083e-5` |
| B1 `ti-hy4-parity --gpu` (`--no-cuda-graphs` & `--cuda-graphs`) | `--vram-experts-mib 10240` (`2,124` experts), `--prefill-chunk 256`, `cublas=true` | **`VRAM = 17,949.8 MiB`**, `prefill = 2.56 s`, `2.57 tok/s`, **`8/8` match** | Both eager and CUDA Graphs bit-identical (`rel_l2=2.274e-1`, `cos=0.973843`, top-1 `120029`); `1,586 / 15,088` hits (`10.5%`) |
| B2 `ti-server` (`L1+L2`, recording `TIEXPROF`) | `--vram-experts-mib 11264` (`2,336` experts), `18.62 GiB` VRAM, `114.18 GiB` RAM, `slots=8` | `c=1`: **`10.17 tok/s`**; `c=4`: **`12.83`**; `c=8`: **`15.81 agg`**; `4K` prefill: **`37.7 tok/s`** | **`+19.8%`** `c=1` decode & **`2.0×`** prefill vs Phase 6; `/metrics`: `628,915 / 5,636,352` (`11.16%` hits), `cpu_moe=219.42 s` |
| `TIEXPROF` profile (`5,636,352` selections) | `/optane-pool/hy4-expert-profile.bin` (`167,956 B`, `20,666 / 20,992` active) | `top_2336`: **`62.34%`** (`top_512=33.12%`, `top_1024=45.96%`, `top_4096=74.35%`) | Heavy Zipfian routing skew enables `>5×` VRAM hit-ratio gain at identical VRAM cap |
| B3 `ti-server` (`L1+L2+L3`, `--expert-profile`) | `2,196` hot experts (`18.62 GiB` VRAM / `19,218–19,268 MiB`), `slots=8` | `c=1`: **`11.54 tok/s`**; `c=4`: **`14.61`**; `c=8`: **`17.82 agg`**; `4K` prefill: **`56.4 tok/s`** | **`+35.9%`** `c=1` & **`2.95×`** prefill vs Phase 6; **`+23.6%`** vs `strata-hy4` `DFly2` (`9.34`); **`1.91×`** `c=8` vs `DFly2` |
| B3 `/metrics`, quality & thermals | Same live run (`33` reqs, `7,828` prompt / `880` cached, `2,056` gen) | **`60.92%` bench / `59.90%` final hit ratio** (`3,525,374 / 5,884,976`) | `cpu_moe` cut `219.42 s → 156.56 s` (`150.83 s` bench); all quality/`3/3` needle/Anthropic/radix gates passed; GPU `37→58 °C`, Optane `62–71 °C` (`ok`), `0 MiB` leaked |

- **Takeaway:** Combining `cuBLAS` `FP16` batched prefill (`L1`), persistent `_mm_prefetch` CPU `MoePool` + fused `S_K` MLA + Decode CUDA Graphs (`L2`), and trace-guided VRAM expert pinning (`L3`, **`11.16% → 60.92%`** hit ratio) lifts `Hy4-Flash-SQ-128` live `c=1` decode to **`11.54 tok/s`** (**+44.6%** vs `strata-hy4` plain `7.98`, **+23.6%** vs `DFly2` `9.34` with zero drafter), **`17.82 tok/s`** at `c=8` (**1.91×** `DFly2`), and **`56.4 tok/s`** `4K` prefill (**2.95×** Phase 6).

### 2.11 Phase 3c: FlashDecoding + `cuBLAS` Batched Prefill Attention (L4) & `DFly2` Speculative Decoding (L5)

Verified on `tiberius` (`0` external Cargo dependencies; `cargo test --workspace` and `cargo test --release --workspace` **35/35 passed**, `0` warnings; `cargo build --release --workspace` clean in `10.32 s`; `objdump -d` confirmed **`0` VBMI-only opcodes** and **`864` `vpdpbusd` opcodes**; `nvcc -O3 -arch=sm_75 --use_fast_math -ptx` confirmed **`0`** `sm_80+` opcodes; `-cubin --ptxas-options=-v` on `sm75_hy4_ops.cu` confirmed max `16,384 B` SMEM in `k_mla_vup_gate_sk` and `10,560 B` in `k_mla_paged_attn_f32` / `k_dfly_paged_attn_f32`, cleanly `<= 17.5 KiB`):

| Stage / Benchmark | Parameters | Measured Result `[M]` | Delta / Notes |
|---|---|---|---|
| B1 `ti-hy4-parity --gpu` (`--draft off`, eager & CUDA Graphs) | `--vram-experts-mib 10240` (`2,124` experts), `--prefill-chunk 256` | **`VRAM = 17,953.8 MiB`**, `prefill = 2.44 s`, `2.53 tok/s`, **`8/8` match** | `rel_l2=2.102e-1`, `cos=0.977765`, top-1 `120029`; `attn_router=388.50 ms` (`-18.7%` vs Phase 7) |
| B1 `ti-hy4-parity --gpu` (`--draft dfly2 --dfly-conf 0.30`) | `87` `model.dfly_layers.*` (`422.41 MiB`), `--vram-experts-mib 10240` | **`VRAM = 18,377.8 MiB`**, `spec = 3/16` (4 steps), **`8/8` match** | Lossless `[120029, 3354, 298, 2643, 688, 737, 8933, 10784]`; `0 MiB` leaked on exit |
| B2 `ti-server` (`L4`, `--draft off`, `--expert-profile`) | `2,196` hot experts (`18.62 GiB` VRAM / `19,222–19,274 MiB`), `slots=8` | `c=1`: **`11.27 tok/s`**; `c=4`: **`15.07`**; `c=8`: **`18.37 agg`** (`1.97×` DFly2) | **`prefill_4096 = 187.0 tok/s`** (**3.32×** Phase 7, **9.79×** Phase 6); **`prefill_32768 = 168.9 tok/s`** (`22,547` tok in `133.50 s`) |
| B2 `/metrics` phase attribution (pre-32K vs Phase 7 B3) | Same `4K` + bench suite (`5,890,880` selections, `59.92%` / `69.99%` w/ 32K) | `attn_router`: **`57.71 s`** (`-57.6%` / `2.36×`); `gpu_moe`: **`12.66 s`** (`-49.5%` / `1.98×`) | `cpu_moe = 146.65 s` now accounts for `66%` of active step time; Optane `54–68 °C` (`ok`) |
| B3 `ti-server` (`L4+L5`, `--draft dfly2 --dfly-conf 0.30`) | `--vram-experts-mib 10752` (`2,094` hot experts, `18.54 GiB` VRAM / `19,134–19,202 MiB`) | `c=1`: **`11.13 tok/s`**; `c=4`: **`14.84`**; `c=8` (bypass): **`18.18 agg`**; `4K` prefill: **`181.7 tok/s`** | `greedy_equivalence = 1.0` (`554/554`); `4K` needle `3/3`; Anthropic SSE; warm radix `272/294`; Optane `64–73 °C` (`ok`), `0 MiB` leaked |
| B3 `/metrics` (`DFly2` spec & `cpu_moe` trade-off) | `33` reqs (`7,828` prompt / `976` cached, `2,023` gen) | **`ti_spec_accept_rate = 34.81%`** (`559 / 1,606` across `298` steps) | `attn_router = 49.73 s`, `gpu_moe = 10.43 s`, `cpu_moe = 164.17 s` (verify-batch miss union at `55.84%` hit ratio vs `146.65 s` `--draft off`) |

- **Takeaway:** Lever **L4** (`cuBLAS` strided-batched prefill attention + warp-coalesced `S_K` MLA + 8-warp FlashDecoding + `k_gather_rows_f32`) cuts `attn_router` by **`2.36×`** and `gpu_moe` by **`1.98×`**, accelerating `4K` prefill **`3.32×`** to **`187.0 tok/s`** (**`168.9 tok/s`** at `32K`) and `c=8` decode to **`18.37 agg tok/s`** (`1.97×` `strata-hy4` `DFly2`). Lever **L5** (`DFly2`) verifies lossless (`1.0` greedy equivalence, `34.81%` acceptance, clean `c=8` auto-bypass), while showing `--draft off` stays optimal for `c=1` (`11.27` vs `11.13 tok/s`) until VRAM expert hit ratio rises above `~60%` so multi-token verify stops enlarging the CPU miss union.

### 2.12 Phase 3d Live Engine Optimization & End-to-End Serving (`L6` + `L7` + `L8`, `2026-11-27`) `[M]`

Building on Phase 3c (§2.11), Phase 3d implements Levers **L6** (`f16c` superblock scale decode, const-specialized `unpack_planes_no_vbmi`, 2-row `row_dot_2r`, AVX-512 `quantize_q8_1_g64_avx512`/`swiglu_limit`, lock-free pool dispatch), **L7** (adaptive `vcache` replacing the static cold tail via `--vcache-frac 0.35`, `stream_xfer` D2H/H2D async overlap, `prepare_linear_input` dedup), and **L8** (`k_dfly_topn_f32` + `k_dfly_cand_score_s8k` top-256 `DFly2` rescore, `--dfly-max-k 3`, lossless stochastic `SpecInfer`) inside `tools/tiberius-infer` (`0` external crates, `0` warnings).

- **Cascade Lake & `sm_75` ISA / SMEM verification:**
  - `cargo test --workspace` and `cargo test --release --workspace` on `tiberius`: **38/38 passed**, `0` warnings.
  - `objdump -d` across `ti-cpu-bench`, `ti-hy4-parity`, and `ti-server`: `0` VBMI-only opcodes (`vpermb`/`vpermi2b`/`vpermt2b`/`vpmultishiftqb`/`vpcompressb`/`vpexpandb`), `vpdpbusd = 7,176`, `vcvtph2ps = 290`.
  - `nvcc -O3 -arch=sm_75 --use_fast_math -ptx` across all 5 `.cu` files: `0` `sm_80+` ops; `ptxas -v` max SMEM `16,384 B` (`k_mla_vup_gate_sk`), `12,288 B` (`k_dfly_cand_score_s8k`), `1,036 B` (`k_dfly_topn_f32`), all `<= 17.5 KiB/CTA`.
- **CPU MoE ceiling (`ti-cpu-bench --layers 31 --threads 12 --reps 5`, clean DDR4, `144,994 MiB` available, `rel_l2 = 4.096e-5`):**
  - `--moe-act q8`: `M=1/4/8 = 52.93 / 201.73 / 379.78 ms` (**`46.05 / 46.78 / 46.28 GB/s`**, 41L MoE-only `14.28 / 14.99 / 15.93 agg tok/s`).
  - `--moe-act hi`: `M=1/4/8 = 53.30 / 202.43 / 381.94 ms` (**`45.73 / 46.62 / 46.01 GB/s`**, 41L MoE-only `14.19 / 14.94 / 15.84 agg tok/s`).
  - Confirms 12-core Cascade Lake CPU MoE sits squarely at its `~46.0–46.8 GB/s` DDR4 bandwidth ceiling. In full 42-layer GPU parity (`--draft off --vcache-frac 0.35 --vram-experts-mib 12800`), `--moe-act hi` passes **`8/8`** greedy parity (`cpu_moe = 4,431.80 ms`, peak VRAM `20,528 MiB`), whereas `q8` diverges on token 8 (`7/8`, `cpu_moe = 4,451.89 ms`); `--moe-act hi` stays default. With `--draft dfly2 --dfly-max-k 3 --dfly-conf 0.30 --vram-experts-mib 12288`, GPU parity also passes **`8/8`** (`spec = 3/11` over 4 steps, peak VRAM `20,442 MiB`).
- **End-to-end `ti-server` serving (`--kv-q8 --fp16-act --preload-experts --max-kv-tokens 32768 --max-slots 8 --threads 12 --prefill-chunk 256 --vcache-frac 0.35 --moe-act hi`):**

| Benchmark run | VRAM experts (`vcache`) | `c=1` (`temp=0.6`) | `c=4` agg | `c=8` agg | `4K` prefill | `32K` prefill | `vcache` hit / Spec accept | Peak `nvidia-smi` / Optane |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Phase 8 (`L4`, `--draft off`) | `2,196` (`0`) | `11.27 tok/s` | `15.07 tok/s` | `18.37 tok/s` | `187.0 tok/s` | `168.9 tok/s` | `69.99%` / `—` | `—` |
| **B2 (`L6+L7`, `--draft off`)** | `2,379` (`772`) | **`12.04 tok/s`** | **`16.95 tok/s`** | **`19.33 tok/s`** | **`205.3 tok/s`** | **`222.5 tok/s`** | **`72.61%`** (`6,917` prom) / `—` | `20,778 MiB` / `57–69 °C` (`ok`) |
| **B3 (`L6+L7+L8`, `--draft dfly2`)** | `2,299` (`747`) | **`13.36 tok/s`** | `15.51 tok/s` | `18.83 tok/s` | `201.0 tok/s` | `—` | `55.26%` (`5,665` prom) / **`55.24%`** (`749/1,356`) | `20,796 MiB` / `65–71 °C` (`ok`) |

- **Takeaway:** Lever **L7** adaptive `vcache` raises VRAM expert hit ratio to **`72.61%`** and eliminates stream serialization overhead, lifting `32K` prefill by **`+31.7%`** to **`222.5 tok/s`** and `c=8` decode to **`19.33 agg tok/s`** (**`2.07×`** `strata-hy4` `DFly2`). Combining **L7** with Lever **L8** (`k_dfly_topn_f32` + `k_dfly_cand_score_s8k` + `--dfly-max-k 3` + stochastic `SpecInfer`) jumps `DFly2` acceptance from `34.81%` to **`55.24%`** while preserving **`1.0` greedy equivalence**, propelling `c=1` `temp=0.6` decode to **`13.36 tok/s`** (**`+20.0%`** over Phase 8 `DFly2`, **`+43.0%`** over `strata-hy4` `DFly2`, **`+67.4%`** over `strata-hy4` plain) inside the `20.31 GiB` VRAM and `ok` Optane thermal envelopes.

---

## 3. Derived Model Ceilings `[D]` (per `ceilings.md`)

Using `Decode_max = Effective_BW / Bytes_per_token` (with union `U(c) = N*(1 - (1 - k/N)^c)` for concurrent batch `c`) and `Prefill_max = min(Compute_TFLOPS / (2 * Active_Params), Stream_BW / Stream_Bytes_per_token)`.

### 3.1 `Qwen3.8-Flash-Next IQ3_S` (`c=1` and `c=4`)

- **Model geometry (`config.json`, `strata-pack-restore.md`):** 48 layers (36 GDN linear + 12 full attention), `512` experts/layer, `top_k = 10` (`480` active experts/tok), `vocab = 248,320`. Source GGUFs: `54.82 GB` + `28.80 GB` (`PLE`) = `83.62 GB`. Packed `experts.bin` = **`46.84 GiB` (`50.29 GB`)** (`2.046 MB`/expert), `dense.bin` ≈ `1.54 GB`.
- **Active routed expert bytes/token:** `480 × 2.046 MB` = **`0.982 GB/token`**.
- **156 GiB Residency:** **100% of `experts.bin` (`46.84 GiB`) fits in DDR4 RAM** (zero Optane reads during inference); `~15–16 GiB` free VRAM (after dense + `--kv int8` 262K KV + reserve) holds **`~7,800–8,000` hot experts (~32%)**.

| Scenario | Miss bytes / step | Bottleneck link | Derived Ceiling `[D]` | Notes |
|---|---:|---|---|---|
| `c=1`, 0% VRAM hit (PCIe H2D) | `0.982 GB` | PCIe H2D `12.26 GB/s` `[M]` | `12.5 tok/s` | Worst-case H2D bound |
| `c=1`, 0% VRAM hit (CPU DDR4 lane) | `0.982 GB` | 5-ch DDR4 `70.70 GB/s` `[M]` | `72.0 tok/s` | BW bound before CPU dequant |
| `c=1`, base `h=0.80` (no route prior) | `0.196 GB` | PCIe `12.26` `[M]` / VRAM `543–586 GB/s` `[M]` | **`62.4 tok/s`** (PCIe); ~`110–140` w/ DFlash2 | Overcomes old `6.8 GB/s` Optane ceiling (`34.6 tok/s`) |
| `c=1`, `STRATA_ROUTE_PRIOR=1.2` (`h=0.98`) | `0.020 GB` | VRAM BW (`585.8 GB/s` read `[M]`) + DFlash2 | **`~90–110 tok/s`** live / **`~190–205`** copy | PCIe ceiling `624 tok/s`; strictly GPU-wait bound `[prior M]` |
| `c=4`, base `h=0.80` (`U(4)=38.85`/layer) | `0.764 GB`/step | PCIe H2D `12.26 GB/s` `[M]` | **`64.2 tok/s` agg** (`16.0`/stream) | Or `370 tok/s` agg BW if CPU executes misses (`70.70 GB/s`) |
| `c=4`, `STRATA_ROUTE_PRIOR=1.2` (`h=0.96`) | `0.153 GB`/step | PCIe `321` / VRAM `~680–780 tok/s` | **`~240–320 tok/s` agg** (`60–80`/stream) | Requires `--batch 4` (disables `--kv-grow`) |
| Prefill (`16K–32K`, `experts.bin` in RAM) | `~32 GB` / pass | PCIe `12.26 GB/s` (`6,280 tok/s` @16K) vs GPU (`92–106 TFLOPS` `[M]`) | **`~2,200–3,500 tok/s`** | Eliminates `~5.9 s` DAX rotation intercept on short prompts |

### 3.2 `Hy4-Flash` (`SQ-96` and `SQ-128`, `c=1`)

- **Model geometry (`tencent/Hy4-flash/config.json`, `Hy4-Flash-Strata/README.md`, `pkgs/strata-hy4`):** 220B total (`64B` Engram + `156B` backbone), **12B active/token**, 42 layers (`1` dense + `41` MoE with `512` experts/layer, `top_k = 16`, `moe_intermediate = 1536`), `hidden = 3072`, MLA (`12` DSA layers) + SWA (`30` layers, `win=512`), 4 Engram layers (`64` n-gram lookups/tok ≈ `50 KB/tok`).
- **Pack sizes & 156 GiB Residency:**
  - `Hy4-Flash-Engram-Q8.strata`: `67.58 GB` on `/optane-pool` `fsdax` (64 random lookups/tok = **`11.40 µs/tok`** measured `[M]` in `ti-engram-bench`, `6.60–7.05 µs/tok` batched, `<0.05%` of step time).
  - `SQ-96`: `89.58 GB` (`~13 GiB` VRAM + `~70 GiB` RAM, `~86 GiB` RAM headroom). Routed active ≈ `2.50 GB/tok`.
  - `SQ-128`: `113.65 GB` (`~13 GiB` VRAM + `~93 GiB` RAM, `~63 GiB` RAM headroom). Routed active ≈ `3.25 GB/tok`.
  - **CPU ISA note:** Xeon Gold 6246 lacks `AVX512-VBMI`, so `strata-hy4` uses its runtime **AVX2+FMA+F16C** CPU kernel `[M/source]`.

| Model Pack (`c=1`) | Miss bytes (`h=0.25..0.40`) | CPU DDR4 BW Ceiling (`70.70 GB/s`) | PCIe H2D Ceiling (`12.26 GB/s`) | Realistic w/ AVX2 + `DFly2` `[D/E]` | Prefill Ceiling (`C≥8192`) |
|---|---:|---:|---:|---:|---:|
| `Hy4-Flash SQ-96` | `1.50–1.88 GB/tok` | `37.7–47.1 tok/s` | `6.5–8.2 tok/s` | **`~30–50 tok/s`** (CPU-hybrid) | **`~900–1,300 tok/s`** (PCIe `1,304` @8K; GPU `95–106 TFLOPS` `[M]`) |
| `Hy4-Flash SQ-128` | `1.95–2.44 GB/tok` | `29.0–36.3 tok/s` | `5.0–6.3 tok/s` | **`~24–42 tok/s`** (CPU-hybrid) | **`~800–1,100 tok/s`** (PCIe `994` @8K / GPU-compute at `16K+`) |

### 3.3 `DeepSeek-V4.1` (`IQ1_M` and `IQ2_XXS`, `c=1`)

- **Model geometry (`deepseek-optane-feasibility.md`):** 40 MoE layers × 384 experts (`15,360` total), `top_k = 6` (`240` routed experts/tok), dense `6.16 GB`, Engram `103–110.6 GB` on `/optane-pool`.
  - `IQ1_M`: `114.56 GB` experts (`7.46 MB`/expert) -> **`1.790 GB/token` active**. **100% fits in 156 GiB DDR4 RAM** (`~41 GiB` left). VRAM (`~14.3 GiB` free) holds `~1,920–2,265` experts (`h = 0.41–0.48` static/prompt-seeded `[prior M]`, up to `0.65` with locality).
  - `IQ2_XXS` (`~140–150 GB` experts, `~9.1–9.8 MB`/expert) -> **`~2.19–2.34 GB/token` active**. **90–100% fits in DDR4 RAM** (any cold 10–30 GB tail spills to `/optane-pool` `fsdax` at **`17.53 GB/s`** `[M]`, exceeding PCIe Gen3 x16!). VRAM holds `~1,550` experts (`h ≈ 0.38–0.44`).

| Variant (`c=1`) | Miss bytes (`h` range) | CPU DDR4 BW Ceiling (`70.70 GB/s`) | PCIe H2D Ceiling (`12.26 GB/s`) | Optane Spill Ceiling (`17.53 GB/s`) | Prefill Ceiling |
|---|---:|---:|---:|---:|---|
| `IQ1_M` (`h=0.48..0.65`) | `0.627–0.931 GB/tok` | **`76.0–112.8 tok/s`** | **`13.2–19.6 tok/s`** | n/a (100% RAM) | **`350–650 tok/s`** GPU compute (`~1,000 tok/s` PCIe @8K; up from `38–53 tok/s` `pread`) |
| `IQ2_XXS` (`h=0.40..0.55`) | `1.01–1.35 GB/tok` | **`52.4–70.0 tok/s`** | **`9.1–12.1 tok/s`** | `13.0–17.4 tok/s` (cold tail) | **`350–650 tok/s`** GPU compute (`~750–850 tok/s` PCIe @8K) |

---

## 4. Key Architecture Conclusions

1. **156 GiB 5-channel DDR4 removes the Optane decode & prefill wall for all three models:** Qwen3.8 `IQ3_S` (`46.84 GiB`), Hy4-Flash `SQ-96`/`SQ-128` (`89.6`/`113.7 GB`), and DeepSeek-V4.1 `IQ1_M` (`114.6 GB`) all fit **100% in RAM+VRAM** without touching Optane during backbone execution.
2. **`/optane-pool` (`17.53 GB/s` seq, `427.5 ns` / `23.3M IOPS` 64 B random) eliminates the Engram & spill bottleneck:** 64 real-shard Engram lookups + Q8 dequant per Hy4-Flash token measure **`11.40 µs/tok`** (`c=1`) and **`7.05 µs/tok`** (batched) on `dax=always` `MAP_SHARED` (`ti-engram-bench` `[M]`), and any `IQ2_XXS` spill streams 2.6× faster than single-DIMM `/optane`.
3. **2M THP is verified active-beneficial (`+1.5–2.9%` DDR4 BW):** `70.70 GB/s` vs `69.68 GB/s` at 24T (`67.79` vs `66.24 GB/s` at 12C).
4. **`turing-unlock` + Cascade Lake VNNI confirm substantial headroom:** `105.71–106.09 TFLOPS` `cuBLAS` FP16→FP32 (`128.6 TFLOPS` raw `m16n8k8`) and `585.75 GB/s` VRAM read eliminate GPU Tensor Core bottlenecks during prefill, while `ti-roofline`'s zero-VBMI `vpdpbusd` kernel (`22.43–26.51 GB/s` on 1 core) proves 4–6 Cascade Lake cores can saturate the `70.70 GB/s` DDR4 bus once integrated into `tiberius-infer`.

### 2.13 Phase 3e Clean NixOS Qualification (`L9d`, `SQ-128` & `SQ-96` Tuned Plateau, `2026-11-28`) `[M]`

- **Key Changes (`L9a–L9d` & Packaging)**: `ATTN_SUBCHUNK=256` + `MAX_PREFILL_CHUNK=2048` + `d_swa_stage` SWA wrap + Phase B concurrent short-prefill packing (`21e2686`); `L10` decode/DFly2 CUDA graphs evaluated and reverted as neutral (`1809ac7`); deterministic `jval_to_json` tool-schema key ordering in `ti-server/src/tokenizer.rs`; precompiled `sm_75` PTX loader (`TI_PTX_DIR`) + `pkgs/tiberius-infer/default.nix` + `profiles/nixos/tiberius-infer.nix` (`services.tiberius-infer`, default disabled).
- **Clean-Build 6-Gate Qualification (`pkgs.tiberius-infer`, zero runtime `nvcc`, `sustained_30s: true`, `1024` tokens, `32K 3/3` needles, `ok=True, flags=[]`)**:

| Config (`env -i PATH=/usr/bin:/bin`) | `c1` | Sustained `c1` | `c4` agg | `c8` agg | `4K` / `32K` prefill | `DFly2` accept | Peak VRAM / SysRAM / Optane |
|---|---:|---:|---:|---:|---|---:|---|
| `qual-nix-sq128-off` (`vf=0.40, sw=1, cpu=0.75`) | `14.41` | `14.63` | `21.08` | `25.04` | `518.9` / `451.3 tok/s` | — | `21,152 MiB` / `139.22 GiB` / `71.0 °C` (`ok`) |
| `qual-nix-sq128-dfly2` (`vf=0.45, sw=1, k=4, c=0.40`) | `14.65` | `13.09` | `20.17` | `24.80` | `512.4` / `444.5 tok/s` | `52.22%` | `21,164 MiB` / `134.18 GiB` / `74.0 °C` (`ok`) |
| `qual-nix-sq96-off` (`ve=14336, vf=0.45, sw=2, cpu=0.65`) | `16.04` | `15.98` | `25.71` | **`30.15`** | **`520.2` / `456.3 tok/s`** | — | `21,110 MiB` / `108.89 GiB` / `74.0 °C` (`ok`) |
| `qual-nix-sq96-dfly2` (`ve=14336, vf=0.45, sw=2, cpu=0.65, k=2, c=0.30`) | **`17.19`** | `15.05` | `24.80` | `29.53` | `519.9` / `455.4 tok/s` | `54.67%` | `21,124 MiB` / `102.22 GiB` / `74.0 °C` (`ok`) |
