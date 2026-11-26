# Tiberius 156 GiB DDR4 + 5× Optane Phase 0 Hardware Roofline

Status: **Optane pool live (`496 GiB` / `490 GiB` avail); CPU DDR4 & `/optane-pool` silicon rooflines measured; GPU `sm_75` microbench pending interactive window.**

Labels:
- **`[M]`** — Measured directly on `tiberius` in this session (2026-11-26).
- **`[prior M]`** — Measured on `tiberius` in prior repo campaigns (source doc cited).
- **`[spec]`** — Hardware/model specification.
- **`[D]`** — Derived arithmetic following `sybil-solutions/inference-optimisation-skill` (`references/ceilings.md`).
- **`[E]`** — Estimate where a silicon microbenchmark is pending.
- **`[PENDING]`** — Live GPU microbenchmark blocked by 60 s command-approval timeout during service-stop window.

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

### 2.5 GPU (`sm_75` RTX 2080 Ti 22 GiB) & PCIe Gen3 x16 Ceilings

| Metric | Value | Provenance / Status |
|---|---|---|
| PCIe Gen3 x16 pinned H2D | `12.2–12.3 GB/s` | `[prior M, maya-optane-recon.md §2b]`; live 5-ch re-check `[PENDING]` |
| PCIe Gen3 x16 pinned D2H | `~12.0–12.3 GB/s` | `[E]` (symmetric PCIe Gen3 x16); live check `[PENDING]` |
| VRAM device-to-device copy BW | `616 GB/s` theoretical (`~500–540 GB/s` practical) | `[spec]` / `[E]` (352-bit GDDR6 @ 14 Gbps); live check `[PENDING]` |
| `sm_75` FP16→FP32 `hmma.m16n8k8` GEMM | `~53.8–62 TFLOPS` peak (`~15–25 TFLOPS` quantized prefill) | `[spec]` / `[prior M, turing-unlock-assessment.md]` (`-37..-39%` FP16 MMA phases under `turing-unlock`, 280 W cap); live cuBLAS check `[PENDING]` |

> **Pending Note:** Both `/tmp/gpu_bench` and `/tmp/sm75_moe_bench` are compiled and staged on `tiberius`, but the `<20 s` `systemctl stop tiberius-strata` SSH execution step timed out after 60 s waiting for command-approval confirmation. Production `tiberius-strata` was never stopped and remains healthy. Re-run when the user approves/retries the GPU maintenance window.

---

## 3. Derived Model Ceilings `[D]` (per `ceilings.md`)

Using `Decode_max = Effective_BW / Bytes_per_token` (with union `U(c) = N*(1 - (1 - k/N)^c)` for concurrent batch `c`) and `Prefill_max = min(Compute_TFLOPS / (2 * Active_Params), Stream_BW / Stream_Bytes_per_token)`.

### 3.1 `Qwen3.8-Flash-Next IQ3_S` (`c=1` and `c=4`)

- **Model geometry (`config.json`, `strata-pack-restore.md`):** 48 layers (36 GDN linear + 12 full attention), `512` experts/layer, `top_k = 10` (`480` active experts/tok), `vocab = 248,320`. Source GGUFs: `54.82 GB` + `28.80 GB` (`PLE`) = `83.62 GB`. Packed `experts.bin` = **`46.84 GiB` (`50.29 GB`)** (`2.046 MB`/expert), `dense.bin` ≈ `1.54 GB`.
- **Active routed expert bytes/token:** `480 × 2.046 MB` = **`0.982 GB/token`**.
- **156 GiB Residency:** **100% of `experts.bin` (`46.84 GiB`) fits in DDR4 RAM** (zero Optane reads during inference); `~15–16 GiB` free VRAM (after dense + `--kv int8` 262K KV + reserve) holds **`~7,800–8,000` hot experts (~32%)**.

| Scenario | Miss bytes / step | Bottleneck link | Derived Ceiling `[D]` | Notes |
|---|---:|---|---|---|
| `c=1`, 0% VRAM hit (PCIe H2D) | `0.982 GB` | PCIe H2D `12.2 GB/s` | `12.4 tok/s` | Worst-case H2D bound |
| `c=1`, 0% VRAM hit (CPU DDR4 lane) | `0.982 GB` | 5-ch DDR4 `70.7 GB/s` | `72.0 tok/s` | BW bound before CPU dequant |
| `c=1`, base `h=0.80` (no route prior) | `0.196 GB` | PCIe `12.2` / VRAM `~500 GB/s` | **`62.1 tok/s`** (PCIe); ~`110–140` w/ DFlash2 | Overcomes old `6.8 GB/s` Optane ceiling (`34.6 tok/s`) |
| `c=1`, `STRATA_ROUTE_PRIOR=1.2` (`h=0.98`) | `0.020 GB` | VRAM BW + DFlash2 (`~27–29 ms`/win) | **`~90–110 tok/s`** live / **`~190–205`** copy | PCIe ceiling `621 tok/s`; strictly GPU-wait bound `[prior M]` |
| `c=4`, base `h=0.80` (`U(4)=38.85`/layer) | `0.764 GB`/step | PCIe H2D `12.2 GB/s` | **`63.9 tok/s` agg** (`16.0`/stream) | Or `370 tok/s` agg BW if CPU executes misses (`70.7 GB/s`) |
| `c=4`, `STRATA_ROUTE_PRIOR=1.2` (`h=0.96`) | `0.153 GB`/step | PCIe `319` / VRAM `~625–710 tok/s` | **`~240–320 tok/s` agg** (`60–80`/stream) | Requires `--batch 4` (disables `--kv-grow`) |
| Prefill (`16K–32K`, `experts.bin` in RAM) | `~32 GB` / pass | PCIe `12.2 GB/s` (`6,250 tok/s` @16K) vs GPU compute | **`~1,800–3,000 tok/s`** | Eliminates `~5.9 s` DAX rotation intercept on short prompts |

### 3.2 `Hy4-Flash` (`SQ-96` and `SQ-128`, `c=1`)

- **Model geometry (`tencent/Hy4-flash/config.json`, `Hy4-Flash-Strata/README.md`, `pkgs/strata-hy4`):** 220B total (`64B` Engram + `156B` backbone), **12B active/token**, 42 layers (`1` dense + `41` MoE with `512` experts/layer, `top_k = 16`, `moe_intermediate = 1536`), `hidden = 3072`, MLA (`12` DSA layers) + SWA (`30` layers, `win=512`), 4 Engram layers (`64` n-gram lookups/tok ≈ `50 KB/tok`).
- **Pack sizes & 156 GiB Residency:**
  - `Hy4-Flash-Engram-Q8.strata`: `67.58 GB` on `/optane-pool` `fsdax` (64 random lookups/tok = `~15–40 µs/tok` at `427.5 ns` / `23.3M IOPS` `[M]`, `<0.2%` of step time).
  - `SQ-96`: `89.58 GB` (`~13 GiB` VRAM + `~70 GiB` RAM, `~86 GiB` RAM headroom). Routed active ≈ `2.50 GB/tok`.
  - `SQ-128`: `113.65 GB` (`~13 GiB` VRAM + `~93 GiB` RAM, `~63 GiB` RAM headroom). Routed active ≈ `3.25 GB/tok`.
  - **CPU ISA note:** Xeon Gold 6246 lacks `AVX512-VBMI`, so `strata-hy4` uses its runtime **AVX2+FMA+F16C** CPU kernel `[M/source]`.

| Model Pack (`c=1`) | Miss bytes (`h=0.25..0.40`) | CPU DDR4 BW Ceiling (`70.7 GB/s`) | PCIe H2D Ceiling (`12.2 GB/s`) | Realistic w/ AVX2 + `DFly2` `[D/E]` | Prefill Ceiling (`C≥8192`) |
|---|---:|---:|---:|---:|---:|
| `Hy4-Flash SQ-96` | `1.50–1.88 GB/tok` | `37.7–47.1 tok/s` | `6.5–8.1 tok/s` | **`~30–50 tok/s`** (CPU-hybrid) | **`~700–1,050 tok/s`** (2080 Ti compute bound; PCIe `1,300` @8K) |
| `Hy4-Flash SQ-128` | `1.95–2.44 GB/tok` | `29.0–36.3 tok/s` | `5.0–6.3 tok/s` | **`~24–42 tok/s`** (CPU-hybrid) | **`~700–990 tok/s`** (PCIe `990` @8K / compute bound at `16K+`) |

### 3.3 `DeepSeek-V4.1` (`IQ1_M` and `IQ2_XXS`, `c=1`)

- **Model geometry (`deepseek-optane-feasibility.md`):** 40 MoE layers × 384 experts (`15,360` total), `top_k = 6` (`240` routed experts/tok), dense `6.16 GB`, Engram `103–110.6 GB` on `/optane-pool`.
  - `IQ1_M`: `114.56 GB` experts (`7.46 MB`/expert) -> **`1.790 GB/token` active**. **100% fits in 156 GiB DDR4 RAM** (`~41 GiB` left). VRAM (`~14.3 GiB` free) holds `~1,920–2,265` experts (`h = 0.41–0.48` static/prompt-seeded `[prior M]`, up to `0.65` with locality).
  - `IQ2_XXS` (`~140–150 GB` experts, `~9.1–9.8 MB`/expert) -> **`~2.19–2.34 GB/token` active**. **90–100% fits in DDR4 RAM** (any cold 10–30 GB tail spills to `/optane-pool` `fsdax` at **`17.53 GB/s`** `[M]`, exceeding PCIe Gen3 x16!). VRAM holds `~1,550` experts (`h ≈ 0.38–0.44`).

| Variant (`c=1`) | Miss bytes (`h` range) | CPU DDR4 BW Ceiling (`70.7 GB/s`) | PCIe H2D Ceiling (`12.2 GB/s`) | Optane Spill Ceiling (`17.5 GB/s`) | Prefill Ceiling |
|---|---:|---:|---:|---:|---|
| `IQ1_M` (`h=0.48..0.65`) | `0.627–0.931 GB/tok` | **`76.0–112.8 tok/s`** | **`13.1–19.5 tok/s`** | n/a (100% RAM) | **`350–650 tok/s`** GPU compute (`~1,000 tok/s` PCIe @8K; up from `38–53 tok/s` `pread`) |
| `IQ2_XXS` (`h=0.40..0.55`) | `1.01–1.35 GB/tok` | **`52.4–70.0 tok/s`** | **`9.0–12.1 tok/s`** | `13.0–17.4 tok/s` (cold tail) | **`350–650 tok/s`** GPU compute (`~750–850 tok/s` PCIe @8K) |

---

## 4. Key Architecture Conclusions

1. **156 GiB 5-channel DDR4 removes the Optane decode & prefill wall for all three models:** Qwen3.8 `IQ3_S` (`46.84 GiB`), Hy4-Flash `SQ-96`/`SQ-128` (`89.6`/`113.7 GB`), and DeepSeek-V4.1 `IQ1_M` (`114.6 GB`) all fit **100% in RAM+VRAM** without touching Optane during backbone execution.
2. **`/optane-pool` (`17.53 GB/s` seq, `427.5 ns` / `23.3M IOPS` 64 B random) eliminates the Engram & spill bottleneck:** 64 Engram lookups per Hy4-Flash token cost `<40 µs` on `dax=always` `MAP_SHARED`, and any `IQ2_XXS` spill streams 2.6× faster than single-DIMM `/optane`.
3. **2M THP is verified active-beneficial (`+1.5–2.9%` DDR4 BW):** `70.70 GB/s` vs `69.68 GB/s` at 24T (`67.79` vs `66.24 GB/s` at 12C).
4. **Next verification step:** Run `/tmp/gpu_bench.cu` during a scheduled idle window to replace the `[spec]/[E]` RTX 2080 Ti VRAM copy and cuBLAS FP16→FP32 GEMM entries with `[M]` values.
