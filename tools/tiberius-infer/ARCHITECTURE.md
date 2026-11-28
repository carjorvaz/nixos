# `tiberius-infer` Architecture Specification

> From-scratch Rust + CUDA (`sm_75`) + Cascade Lake (`AVX-512 BW + VNNI`) hybrid inference engine tuned strictly to `tiberius`, structured around [`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill).

---

## 1. Target Hardware Profile (`tiberius`, live-measured)

| Subsystem | Live Hardware Specification | Key Architectural Implication |
|---|---|---|
| **GPU** | RTX 2080 Ti `22,528 MiB` (`22,184 MiB` CUDA-reported, `sm_75`, TU102, 68 SMs, volatile `turing-unlock`, 280 W cap) | Full-rate FP16→FP32 **`105.71–106.09 TFLOPS`** `cuBLAS` / **`128.6 TFLOPS`** raw `m16n8k8` `[M]`, **`543.39 GB/s`** D2D / **`585.75 GB/s`** read-only VRAM `[M]`, **`12.26 GB/s`** H2D / **`13.20 GB/s`** D2H / **`22.67 GB/s`** bidir PCIe Gen3 x16 `[M]`; **64 KB/SM** shared memory (no `sm_80` `m16n8k16`, no BF16, no `cp.async`). |
| **CPU** | Intel Xeon Gold 6246 (Cascade Lake-SP, 12C/24T, 1 socket) | `avx512f`, `avx512dq`, `avx512bw`, `avx512vl`, `avx512_vnni` (`vpdpbusd`). **NO `avx512vbmi`** (`vpermb`, `vpermi2b`, `vpmultishiftqb`) and **NO VEX `avxvnni`**. |
| **Host RAM** | 156 GiB usable 5-channel DDR4 (`MC0: A0,B0`, `MC1: D0,E0,F0`), `DirectMap1G` | Hot/warm MoE experts + large radix KV tier fit in DDR4 with 5-channel aggregate bandwidth (vs legacy 1-channel DDR4). |
| **Persistent Memory** | `/optane-pool`: 496 GiB (490 GiB usable) 4-way 2 MiB `dm-stripe` LVM2 LV (`pmem1..4`, `fsdax --align=2m --map=dev`), `XFS` `-m reflink=0 -d su=2m,sw=4`, `dax=always` (`UUID=10a6705a-9711-4983-a4d3-e31117705d00`) | Direct zero-syscall `MAP_SHARED` `fsdax` `mmap` loads for the 67.6 GB Engram shard and cold KV/expert spill. (`/optane` on `pmem0` 124 GiB remains untouched.) |

### Measured Hardware Roofline (Phase 0 Baseline)

> Grounded in `@optane-ops`'s live measurements in [`docs/exec-plans/active/tiberius-156g-roofline.md`](../../docs/exec-plans/active/tiberius-156g-roofline.md) and [`THEORY.md`](./THEORY.md) (`[M]` = measured live 2026-11-26, `[D]` = derived ceiling, `[PENDING]` = MoE `__dp4a` `M=1..16` sweep awaiting re-run after oracle update in `sm75_moe_bench.cu`).

| Metric | Measured / Derived Value | Tag | Source / Implication |
|---|---:|---|---|
| 5-ch DDR4 read (`4K` pages, 12C / 24T) | `66.24` / `69.68 GB/s` | `[M]` | 2 GiB AVX-512 stream, 5-rep median (`13.52 GB/s` 1T) |
| 5-ch DDR4 read (`2M` THP, 12C / 24T) | `67.79` / **`70.70 GB/s`** | `[M]` | `+1.5–2.9%` over 4K; **3.80×** over 1-ch DDR4 (`18.6 GB/s`) |
| Cascade Lake `AVX-512 BW+VNNI` `Q8_1 × INT4` (`1T`, `1536×1536`) | **`22.43 GB/s` (`44.9 GOPS`)** | `[M]` | `ti-roofline --cpu` (7-rep median; **`5.97×`** vs scalar `3.76 GB/s`) |
| Cascade Lake `AVX-512 BW+VNNI` `Q8_1 × INT8` (`1T`, `1536×1536`) | **`26.51 GB/s` (`26.5 GOPS`)** | `[M]` | `ti-roofline --cpu` (7-rep median; **`3.43×`** vs scalar `7.73 GB/s`); 4–6 cores saturate `70.70 GB/s` DDR4 |
| `/optane-pool` seq read (`MAP_SHARED` warm, 12C / max 24T) | **`17.53`** / `18.18 GB/s` | `[M]` | **2.58×** over single-DIMM `/optane` (`6.88 GB/s`); `13.06 GB/s` cold-fault |
| `/optane-pool` seq read (`O_DIRECT` 2M, 8T / 12C / 24T) | `14.61` / `14.08` / `10.76 GB/s` | `[M]` | Degrades at 24T due to block-layer contention |
| `/optane-pool` random 64B `MAP_SHARED` (1T serialized / 8T indep) | **`427.5 ns` (`2.34M` IOPS)** / **`23.27M` IOPS** | `[M]` | Eliminates syscall overhead; `< 40 µs/tok` for 64 Engram lookups |
| `/optane-pool` `ti-roofline --io` 100B `MAP_SHARED` (1T / 8T) | **`9.13M`** / **`51.06M` row/s** | `[M]` | `7.18 ms` (1T) / `1.28 ms` (8T) for 65,536 random Engram rows |
| `/optane-pool` `ti-roofline --io` 4K `MAP_SHARED` vs `O_DIRECT` (8T) | **`16.48 GB/s`** vs `11.05 GB/s` | `[M]` | `16.28 ms` vs `24.30 ms` (`+49%` 8T throughput, matches `4.00M` vs `2.71M` IOPS) |
| Optane thermals (open-case vs closed-case 2-min `13.63 GB/s` soak) | `53–67 °C` open / **`70 °C` media / `75 °C` ctrl** closed (`nmem1`) | `[M]` | Zero alarms; DDR4 closed-case peak `69 °C`; `fanQuiet` `30% -> 50%` (`800/1300 RPM`) |
| PCIe Gen3 x16 pinned (5-ch DDR4 ↔ GPU, 1 GiB) | **`12.26`** H2D / **`13.20`** D2H / **`22.67 GB/s`** bidir | `[M]` | Measured live with 5-ch DDR4 |
| VRAM `cudaMemcpy` D2D / `float4` copy / `float4` read-only | **`543.39`** / **`499.98`** / **`585.75 GB/s`** | `[M]` | `95.1%` of `616 GB/s` theoretical (`sm75_moe_bench` 512 MiB D2D: `541.6 GB/s`) |
| `sm_75` FP16→FP32 (`cuBLAS` `4096³`/`8192³` · prefill · raw `m16n8k8`) | **`105.71`/`106.09`** · **`92.21–95.19`** · **`85.3–128.6 TFLOPS`** | `[M]` | Confirms `turing-unlock` full-rate FMLA32 (~2× stock `53.8 TFLOPS`); FP16→FP16 `112.62/113.81`, FP32 `15.33` |
| `sm_75` MoE `__dp4a` INT4 (`16 × [1536,1536]`, `M=1,4,8,16`) | **`373.0 / 244.8 / 142.1 / 75.9 GB/s`** (`0.054 -> 0.264 ms`) | `[M]` | **`~1,214 GB/s` slot-amortized** at `M=16` (`3.25×` over `M=1`); `q8_max_rel = 1.355e-05` (`M=1`), `4.097e-05` (`M=8`) |
| `ti-engram` real `Hy4-Flash-SQ-128` + `Engram-Q8` (`62.94 GiB`) | **`6.60 µs/tok`** batch (`9.70M row/s`) · **`11.40 µs/tok`** `c=1` | `[M]` | `1024` tok / `65,536` lookups (`seed_hits=81`, `misses=65,455`); `16,500,161` pages, SHA-256 paired |
| `strata-hy4 0.1.67` live `Hy4-Flash SQ-128` (`c=1` plain / `DFly2`) | **`7.98`** / **`9.34 tok/s`** (`kernel=fast(avx2)`) | `[M]` | Logged `isa=avx512-vnni`, yet fell back to AVX2 (no VBMI); no continuous batching (`c=1` only) |
| **`tiberius-infer` Phase 3 live (`ti-hy4-parity --gpu` + `ti-server`)** | **`8.49`** (`c=1`) · **`11.54`** (`c=4`) · **`14.10 tok/s`** (`c=8`) | `[M]` | `Hy4-Flash-SQ-128` (`2,336` uniform VRAM experts, `18.31 GiB` VRAM); **`8/8` parity**, `554/554` greedy, `3/3` 4K needle, `19.1 tok/s` 4K prefill |
| **`tiberius-infer` Phase 3b live (`L1+L2+L3` `TIEXPROF`)** | **`11.54`** (`c=1`) · **`14.61`** (`c=4`) · **`17.82 tok/s`** (`c=8`) | `[M]` | `2,196` hot experts (`60.92%` VRAM hit, `18.62 GiB` VRAM); **`+44.6%` vs `strata-hy4` plain**, **`+23.6%` vs `DFly2` (`1.91×` `c=8`)**, **`56.4 tok/s`** 4K prefill |

**Verified Real `.strata` Expert Histograms (`#86`, `41` MoE layers × `512` = `20,992` experts, `flags=0`, `has_vram_order=false`):**
- **`Hy4-Flash-SQ-128.strata`** (`trunk=1433`, `4 KiB`-aligned): `(S4_K, S5_K)` = `5,248` (`4,005,888 B`), `(S5_K, S6_K)` = `9,184` (`4,890,624 B`), `(S6_K, S8_K)` = `6,560` (`6,070,272 B`).
- **`Hy4-Flash-SQ-96.strata`** (`trunk=1433`, `4 KiB`-aligned): `(S3_K, S4_K)` = `6,560` (`3,121,152 B`), `(S4_K, S5_K)` = `9,184` (`4,005,888 B`), `(S5_K, S6_K)` = `5,248` (`4,890,624 B`).
- Every expert body matches `body[0..3072]` (`1536 × fp16 smooth_q`), `body[3072..dn_off]` (`gate+up`, `dn_off = 3072 + 18432 * gu_sb`), `body[dn_off .. dn_off + 9216 * dn_sb]` (`down`) + `3072 B` zero pad.

**Derived `Hy4-Flash` `c=1` Decode Ceilings (`[D]`, 41 MoE layers × 512 experts, `top_k=16`, `hidden=3072`, `moe_intermediate=1536`):**
- **`Hy4-Flash SQ-96` (`89.58 GB` + `67.58 GB` Engram):** `~13 GiB` VRAM + `~70 GiB` RAM (`100%` fits in 156 GiB DDR4 + VRAM; `~86 GiB` RAM headroom). Routed active `2.50 GB/tok`; at VRAM hit rate `h=0.25..0.40`, miss bytes = `1.50–1.88 GB/tok` → **5-ch DDR4 ceiling `37.7–47.1 tok/s`** (vs PCIe H2D ceiling `6.5–8.2 tok/s`; prefill `~900–1,300 tok/s`).
- **`Hy4-Flash SQ-128` (`113.65 GB` + `67.58 GB` Engram):** `~13 GiB` VRAM + `~93 GiB` RAM (`100%` fits in 156 GiB DDR4 + VRAM; `~63 GiB` RAM headroom). Routed active `3.25 GB/tok`; at `h=0.25..0.40`, miss bytes = `1.95–2.44 GB/tok` → **5-ch DDR4 ceiling `29.0–36.3 tok/s`** (vs PCIe H2D ceiling `5.0–6.3 tok/s`; prefill `~800–1,100 tok/s`).
- **Implication for `tiberius-infer`:** Because `100%` of `SQ-96` / `SQ-128` fits in `RAM + VRAM` and `c=1` CPU-hybrid decode is strictly bounded by `70.70 GB/s` 5-ch DDR4 reads + Cascade Lake CPU kernel throughput, unlocking **AVX-512 BW+VNNI (`vpdpbusd`)** + **2M THP** (`+1.5–2.9%` DDR4 BW) + **cross-slot MoE coalescing** (`U(c) = 512 * (1 - (1 - 16/512)^c)` amortizing the `70.70 GB/s` read across `c=1..16` subagents) is the dominant architectural lever. Meanwhile `ti-engram` `MAP_SHARED` drops Engram cost to `~15–40 µs/tok` (`< 0.2%` of step time).

---

## 2. Target #1 Recommendation & Staged Bring-Up

### Why `Hy4-Flash` `.strata` v1.0 Is Target #1

After a rapid dense bring-up smoke test on `Qwen3.8-27B` (GGUF) or synthetic layer forward passes to validate `ti-cuda`, `ti-kv`, and `ti-server` end-to-end, **`Hy4-Flash` (`.strata` v1.0)** is the #1 optimization target over the existing `strata-hy4` C++ engine for three structural reasons observed directly in `Niko1221/Strata/engine/src/hy4flash/run/`:

1. **No Continuous Batching or Cross-Slot MoE Coalescing (`strata-hy4`)**:
   - `strata-hy4` processes one logical request/tree-verify batch at a time without continuous iteration-level scheduling across `1..16` parallel subagent streams, and without priority preemption for interactive `c1` requests over background subagent prefills.
   - In a 512-expert `top_k = 16` MoE (`n_layers = 42`, `hidden = 3072`, `[1536, 1536]` LatentMoE projections), `N` concurrent decode slots hit overlapping routed experts. Coalescing expert matmuls across slots turns `N` separate weight-bandwidth reads into 1 read with `M = N` activation rows (`vpdpbusd` / `__dp4a` / `hmma`), multiplying effective throughput.
2. **Cascade Lake AVX-512 + VNNI Locked Out by VBMI Requirement (`hy4_cpu_k512.cpp`)**:
   - `hy4_cpu_k512.cpp` compiles with `avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi` and uses `_mm512_permutexvar_epi8`, `_mm512_permutex2var_epi8`, and `_mm512_multishift_epi64_epi8`.
   - `hy4_cpu_experts.cpp:probe_kernel_caps()` gates `k512` on CPUID `07h:ECX[1]` (`avx512vbmi`). Because Xeon Gold 6246 lacks `avx512vbmi` and VEX `avxvnni`, `strata-hy4` drops all the way down to **`k2` (plain AVX2 + FMA + F16C)** — losing 512-bit ZMM registers and hardware `vpdpbusd`.
   - `ti-cpu` implements `S2_K..S8_K` and `INT4/INT8` unpacking strictly via **AVX-512 BW + F** (`_mm512_cvtepu8_epi16` / `vpmovzxbw`, `_mm512_slli_epi16` / `vpsllw`, `_mm512_shuffle_epi8` / `vpshufb`, `_mm512_ternarylogic_epi32` / `vpternlogd`) + **AVX-512 VNNI** (`_mm512_dpbusd_epi32`), unlocking full 512-bit VNNI on Cascade Lake with **zero VBMI instructions**.
3. **`O_DIRECT` `pread` Syscalls Instead of Direct `fsdax` `mmap` (`hy4_engram.cpp`)**:
   - `hy4_engram.cpp` (`PageFile::open_impl` / `read_pages`) forces `O_DIRECT` when `HY4_ENGRAM_ODIRECT=1` or RAM is tight, issuing blocking `pread()` syscalls for 4 KiB pages into `posix_memalign` bounce buffers across a mutex/condition-variable worker pool (`helper_pool()`), even when the shard sits on an `XFS dax=always` filesystem!
   - On `/optane-pool` (`XFS dax=always`), each Engram lookup only needs `100` bytes (`4 B f32 scale + 96 i8`, 2 cachelines out of a 4096 B page holding 40 rows). `ti-engram` maps the shard `MAP_SHARED` once at startup and loads the exact 100-byte row directly from virtual memory with `_mm_prefetch`, eliminating `pread` syscalls, kernel `iomap` traversal, bounce copies, and 4 KiB read amplification.

### Staged Bring-Up Sequence

1. **Stage A (Dense Bring-Up, `Qwen3.8-27B` GGUF / Synthetic Layers)**: Validate `ti-format` (GGUF mmap), `ti-cuda` (`libcuda` FFI, `sm_75` `hmma.m16n8k8` prefill, `__dp4a` decode, CUDA Graph capture), `ti-kv` (paged KV + radix tree), and `ti-server` (OpenAI/Anthropic SSE + greedy parity).
2. **Stage B (`Hy4-Flash` `.strata` v1.0 Single-Stream Parity)**: Load `Hy4-Flash` trunk on RTX 2080 Ti (22 GiB VRAM), routed experts in 156 GiB 5-ch DDR4 (`ti-cpu` AVX-512 BW+VNNI) + hot experts pinned in remaining VRAM (`ti-cuda`), and Engram shard on `/optane-pool` (`ti-engram` `fsdax` `mmap`). Verify greedy output parity + 50%/100% needle retrieval against `strata-hy4`.
3. **Stage C (Multi-Subagent Scale-Out, 1..16 Slots)**: Enable `ti-sched` continuous batching, cross-slot MoE expert coalescing, chunked prefill, and interactive-over-subagent priority scheduling.

---

## 3. Concrete Crate Breakdown

Workspace root: `tools/tiberius-infer/`

| Crate | Responsibility | Key `tiberius`-Specific Design Choices |
|---|---|---|
| **`ti-format`** | Zero-copy `mmap` `.strata` v1.0 container + GGUF v3 reader | Parses `.strata` v1.0 header (`StrataHeader`, 6× 64-byte `StrataSectionEntry`, 32-byte `StrataExpertEntry`), Section 0 JSON manifest (`Cfg`, `EngramCfg`, `trunk_tensors`), Section 2 `ENGR` 64 MiB hot-row seed (`sha256`-verified against shard Section 4), and Section 4 expert/engram payload. Supports GGUF for Stage A dense bring-up. |
| **`ti-cuda`** *(Phase 1b–3d, implemented)* | Thin `libcuda` + dynamic `libcublas.so.12` Tensor Core GEMM + `sm_75` kernels | Zero PyTorch/libtorch bloat. Dynamic `dlopen("libcuda.so.1")` (`ffi.rs`) incl. `cuEventQuery`/`cuStreamWaitEvent` + `dlopen("libcublas.so.12")` (`cublas.rs`), RAII `CudaContext`/`CudaBuffer`/`CudaPinnedBuffer`/`CudaModule`/`CudaStream`/`CudaEvent`/`CudaGraphExec`, `sm_75` kernels (`sm75_rmsnorm_rope.cu`, `sm75_moe_bench.cu`, `sm75_sk_gemv.cu`, `sm75_mhc_attn.cu`, `sm75_hy4_ops.cu` incl. L4 FlashAttention/MLA kernels & L8 `k_dfly_topn_f32` `1,036 B` SMEM + `k_dfly_cand_score_s8k` `12,288 B` SMEM). Max SMEM `16,384 B <= 17.5 KiB`/CTA, `0` `sm_80+` ops. |
| **`ti-cpu`** *(Phase 1b–3d, implemented)* | Cascade Lake `AVX-512 BW + VL + VNNI + F16C` MoE kernels + lock-free pool | Strictly **zero VBMI** (`no avx512vbmi`, verified `0` VBMI / `7,176` `vpdpbusd` / `290` `vcvtph2ps` in live `objdump`). Covers all 8 `S_K` codecs, two-term `Q8_1`, const-specialized zero-VBMI `AVX-512 BW+F+VL+VNNI+F16C` (`avx512_sk.rs`, `f16c` `_mm_cvtph_ps`, 2-row `row_dot_2r`, `[ActPtrs; 32]` zero-alloc dispatch, `quantize_q8_1_g64_avx512`, `swiglu_limit_64_avx512`), lock-free `UnsafeCell<PoolJob>` + adaptive spin (`TI_CPU_SPIN_US=2500`, `moe_pool.rs`): 31L `SQ-128` reaches **`46.05 / 46.78 / 46.28 GB/s`** (`q8`) and **`45.73 / 46.62 / 46.01 GB/s`** (`hi`) `[M]`. |
| **`ti-hy4`** *(Phase 2–3e, implemented)* | 42-layer `Hy4-Flash` CPU oracle + hybrid `Hy4GpuRuntime` (`L1–L9d`) | CPU path (`ti-hy4-parity`): `8/8` parity, `88/88` hooks vs `/optane-pool/hy4-oracle` `[M]`. GPU hybrid (`gpu_runtime.rs`, `vcache.rs`, `dfly2.rs`, `profile.rs`): precompiled `TI_PTX_DIR` + `../share/tiberius-infer/ptx/` loader with `nvcc` fallback and `sm_80+` audit, `AdaptiveVcache` (`--vcache-frac 0.40..0.45`, `--vcache-max-swaps 1..2`), `MAX_PREFILL_CHUNK=2048` + `--prefill-cpu-frac 0.65..0.75`, deterministic GPU expert sorting, and `DFly2` SpecInfer (`14.65` `c1` / `444.5` `32K` on `SQ-128`; `17.19` `c1` / `455.4` `32K` on `SQ-96`). |
| **`ti-engram`** *(Phase 1a, implemented)* | Direct `MAP_SHARED` `fsdax` Optane 100 B row gather + prefetch | Implements bigram/trigram multiplicative-XOR hashing (`engram_hash`, `engram_hash_tree`) over 4 modules × 16 cols (`ENGRAM_ROW_BYTES=100`, `40 rows/page`). Checks Section-2 seed table → sharded lock-free hot cache → direct `fsdax` `mmap` pointer read (`_mm_prefetch(_MM_HINT_T0)`), zero `O_DIRECT` `pread` syscalls (`6.60 µs/tok` batched `[M]`). |
| **`ti-kv`** *(Phase 3 + 3c, implemented)* | Paged DSA (`BLOCK_SIZE=16`) + SWA (`win=512`) KV allocator + `RadixPrefixTree` + rollback | Models `Hy4-Flash` hybrid geometry (`12` DSA sparse layers × `576` dims, `30` SWA ring layers × `512` slots, `Fp16` or `Q8`). Supports prefix sharing (`matched_blocks`, `cached_tokens`), SWA tail snapshots across radix hits, `rollback_seq` tail reclamation, and LRU leaf eviction (`free_seq`/`commit_prefix`). |
| **`ti-sched`** *(Phase 3–3e, implemented)* | Continuous batching + cross-slot MoE coalescing + priority + lossless `SpecInfer` | Zero-dep iteration-level `Scheduler<R>` (`1..16` slots) separating **Interactive** (`Priority::Interactive`) and **Batch/Subagent** (`Priority::Batch`) queues with Phase B concurrent prefill packing, `>256` single-request SWA-wrapping prefill, radix cache hits, `temperature`/`top_p`/`top_k` sampling, lossless `SpecInfer` auto-bypassed at `running.len() > 1`, and Prometheus metrics. |
| **`ti-server`** *(Phase 3–3e, implemented)* | Pure-`std` HTTP/1.1 + SSE server + Hy4 Section-0 BPE tokenizer (`0` external deps) | Self-contained multi-threaded `TcpListener` server + `Condvar`-woken scheduler worker + graceful `SIGINT`/`SIGTERM` drain. Embeds pure-Rust Section-0 BPE tokenizer (`vocab=120832`, `119744` merges, `StreamUtf8Decoder`, Hy4 `chat_template`, deterministic canonical-order `jval_to_json`, `<think:opensource>` + `<tool_call:opensource>` parser). Serves `/health`, `/v1/models`, `/metrics`, `/v1/chat/completions`, `/v1/messages`, and `--mock` / `--verify-tokenizer`. |
| **`ti-roofline`** *(Phase 0, implemented)* | Standalone hardware roofline & oracle parity crate | Houses `avx512_vnni.rs` (zero-VBMI `Q8_1 × INT4/INT8` + scalar oracle), `io_bench.rs` (`fsdax mmap` vs `O_DIRECT pread`), and `ti-roofline` CLI. |

---

## 4. Exact Phase 0–3 Hill-Climbing Plan (`inference-optimisation-skill`)

Every optimization experiment follows `inference-optimisation-skill`:
- Workspace tracking directory (created per target model): `THEORY.md` (ceiling math), `PLAN.md` (timestamped experiment log including negative results), `ledger.jsonl` (harness output), `configs/<id>.json`, and `best-config.json`.
- **Non-negotiable measurement discipline**:
  - Single GPU lock (`flock`) — stop `tiberius-strata` before any benchmark; never `pkill -f`.
  - Fixed environment: AC power, locked GPU clocks / `turing-unlock` active, idle host, Optane & MC1 DIMM thermal monitoring.
  - **Noise control**: median of `>= 6` repetitions; interleaved `control -> candidate -> control` triplets; accept only if candidate beats both flanking controls on target metric and regresses nothing by `> 3%`; bootstrap 95% CI `> 1.0` for cross-engine claims.
  - **Counting**: always count tokens via server `usage` / tokenizer (never SSE chunk count); unique random-prefix prompts for cold prefill (`prompt_tokens / TTFT`); separate warm cache-hit runs.

### Phase 0: Hardware Ceilings & Microbenchmarks (`THEORY.md`)
1. Run `ti-roofline --all --file /optane-pool/ti-roofline.bin --size-mib 2048 --pages 65536 --reps 7` and `sm75_moe_bench` (`nvcc -O3 -arch=sm_75`) on idle `tiberius`, cross-checked against `@optane-ops`'s `tiberius-156g-roofline.md`.
2. Compute theoretical ceilings in `THEORY.md`:
   - **Decode ceiling**:
     `B_step = B_dense_vram + B_kv_read(ctx) + B_lm_head + B_moe_active + B_engram_miss`
     Split by physical link: GPU-resident bytes `÷ BW_vram_measured` overlapped/pipelined with CPU-resident MoE bytes `÷ BW_ddr4_5ch_measured` + Engram `mmap` bytes `÷ BW_optane_4way_measured`.
   - **Prefill ceiling**:
     `FLOPs_tok ≈ 2 * active_params + 4 * n_attn_layers * n_heads * head_dim * (L / 2)`
     `prefill_ceiling(L) ≈ 0.5 * TFLOPS_sm75_hmma_measured / FLOPs_tok`.
   - **KV concurrency ceiling**:
     `max_streams = (VRAM_cap - 1.5 GiB_headroom - W_vram - scratch) / (kv_bytes_per_tok * ctx)` (plus DDR4 tier capacity for paused/radix-cached subagent contexts).

### Phase 1: Baseline Bring-Up & Correctness Gates (No Tuning Yet)
1. Implement `ti-format`, `ti-cuda`, `ti-cpu`, `ti-engram` (Stage A `Qwen3.8-27B` smoke test → Stage B `Hy4-Flash` `.strata` v1.0).
2. Pass the 4-level lossless verification ladder (`levers.md`):
   - Weight load bit-identity (`sha256` + tensor checksums).
   - Layer-by-layer parity vs CPU `f64` reference (`rel_err < 1e-4` for `Q8_1 × S_K` / `__dp4a`, bit-exact integer inner products).
   - Eager vs CUDA Graph output parity.
   - Greedy token parity + `50%` and `100%` context needle retrieval (3 random codes at distinct depths, exact match).
3. Record Phase 1 un-optimized baseline in `ledger.jsonl` and `PLAN.md`.

### Phase 2: Ordered Lever Hill-Climb (`levers.md` Priority Order)
Execute **one lever per config**, keeping only winners across `control -> candidate -> control`:
1. **Eager weight load + persistent PTX/cubin & CUDA Graph caches**: eliminate cold-start `mmap` stall where eager preload into pinned/VRAM buffers is faster.
2. **Decode CUDA Graphs + GPU-resident sampling**: capture full target forward + GPU argmax/top-p to remove host launch jitter (historically ~2× `c1` win).
3. **Cascade Lake AVX-512 BW+VNNI physical-core MoE dispatch + hot-expert VRAM pinning**: move hottest routed experts into remaining 22 GiB VRAM headroom; run remaining cold/warm experts across 12 physical cores (`vpdpbusd`, zero VBMI, zero SMT contention).
4. **Direct `fsdax` `mmap` Engram + Section-2 seed + sharded L1 row cache**: replace `O_DIRECT pread`; overlap Engram hash/gather on CPU with GPU attention layers.
5. **Continuous batching + cross-slot MoE coalescing + radix KV cache (`1..16` subagents)**: verify `cached_tokens > 0`, sweep `max_running` and prefill chunk size (`1024 / 2048 / 4096`) trading prefill throughput vs `c1` interactive decode p99 stall.
6. **Speculative decoding (`Hy4-Flash` Tree-N / draft head)**: measure per-step latency and accepted length `a` separately; sweep draft length per concurrency (`c1` vs `c4..c16`) and prune draft LM head vocabulary if bottlenecked.
7. **`sm_75` kernel tile / occupancy tuning**: profile non-graph step breakdown; tune `__dp4a` `KC`/`RW` and `hmma.m16n8k8` K-tile sizes for TU102's 68 SMs and 64 KB/SM.

### Phase 3: Qualification & Publication (`publishing.md`)
1. Pin exact git commit, `nvcc` / Rust toolchain, and model revision; build from a clean checkout.
2. Run all 6 acceptance gates on the clean build: Load (`/v1/models`), Chat, Reasoning, Tools round-trip, `85%+` / `100%` Needle, and 30 s sustained Speed + `N`-stream full-context soak under memory watchdog (`VRAM <= 21.0 GiB`, `RAM <= 145 GiB`).
3. Run back-to-back interleaved A/B between the clean build and Phase 2 `best-config.json` to prove statistical equivalence within noise, then publish `THEORY.md`, `PLAN.md`, and `ledger.jsonl`.

---

## 5. NixOS Packaging & Deployment (`pkgs.tiberius-infer`)

- **Derivation (`pkgs/tiberius-infer/default.nix`)**: Offline locked Cargo release build with `RUSTFLAGS="-C target-cpu=cascadelake -D warnings"`, precompiling `sm75_sk_gemv.cu`, `sm75_mhc_attn.cu`, and `sm75_hy4_ops.cu` via `nvcc -O3 -arch=sm_75 --use_fast_math -ptx` into `$out/share/tiberius-infer/ptx/`.
- **Build-Time Verification (`checkPhase`)**: Runs `cargo test --workspace --offline --locked` (`43/43` tests), audits `0` AVX512-VBMI opcodes via `objdump -d`, and audits `0` `sm_80+` opcodes (`m16n8k16`, `cp.async`, `.bf16`) across compiled `.ptx`.
- **Runtime Wrappers**: Wraps `ti-server`, `ti-hy4-parity`, `ti-inspect`, and `ti-roofline` with `TI_PTX_DIR=$out/share/tiberius-infer/ptx`, `zstd` on `PATH` (for compressed `.strata` manifest decompression), and `cuda_cudart` + `libcublas` on `LD_LIBRARY_PATH`—zero runtime `nvcc` or `CUDA_HOME` needed.
- **NixOS Module (`profiles/nixos/tiberius-infer.nix`)**: Exposes `services.tiberius-infer` (`enable = false` default, `model = "sq128" | "sq96"`, `draftMode = "off" | "dfly2"`, `CAP_SYS_ADMIN` for `pagemap` hugepage arena diagnostics, `conflicts` with `tiberius-strata.service`).
