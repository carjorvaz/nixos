# GOAL.md — tiberius-infer Hardware Rooflines, Oracles & Scored Rungs

Machine-checkable performance targets, empirical hardware ceilings, model geometries, oracle tolerances, and hillclimbing rungs for `tools/tiberius-infer/`.
Every empirical constant below is live-measured (`[M]`) on `tiberius` or derived (`[D]`) directly from `[M]` + model geometry.

## 1. Target Hardware Rooflines (`tiberius`, `[M]`)

### GPU — NVIDIA GeForce RTX 2080 Ti (22 GiB Mod, Turing `sm_75`)

| Parameter | Measured Value | Notes |
| --- | --- | --- |
| Architecture / SMs | TU102 (`sm_75`), 68 SMs, 5.50 MiB L2, 64 KiB/SM SMEM | Volatile `turing-unlock`, 280 W cap, stock 2100 SM / 7000 Mem MHz; `infer-tuned` NVML (`28932d3`): `+1200 MHz` GDDR6 (`8000 MHz` P2 / `8200 MHz` P0), `+150 MHz` core V/F (`>= 15 MHz` below clean `+165 MHz`), SM boost floor `1500..2100 MHz`, PCIe ClockPM cleared |
| VRAM Capacity | `22,528 MiB` total (`22,184 MiB` / `21.66 GiB` CUDA-reported) | Hard watchdog cap: **`<= 21,504 MiB` (`21.0 GiB`)** |
| VRAM Bandwidth | **`585.75 GB/s`** stock float4 RO (`95.1%` of 616 GB/s); up to **`706.9 GB/s`** EDC-free @ `8200 MHz` P2 (`28932d3`) | Stock `543.39 GB/s` D2D, `499.98 GB/s` float4 copy; `infer-tuned` runs `8000 MHz` P2 with `>= 200 MHz` verified EDC-free headroom |
| Tensor Core (`turing-unlock`) | **`105.71 / 106.09 TFLOPS`** cuBLAS FP16->FP32 (`4096^3 / 8192^3`) | `92.21–95.19 TFLOPS` prefill, `85.3–128.6 TFLOPS` raw `m16n8k8`, `112.62/113.81` FP16->FP16, `15.33` FP32 SIMT |
| PCIe Gen3 x16 (pinned, 1 GiB) | **`12.26 GB/s`** H2D / **`13.20 GB/s`** D2H / **`22.67 GB/s`** bidir | 5-ch DDR4 <-> GPU DMA |
| `sm_75` MoE `__dp4a` INT4 (`16x[1536,1536]`) | `0.054 ms` (`373.0 GB/s`, M=1) -> `0.264 ms` (**`1,214 GB/s`** slot-amortized, M=16) | `q8_max_rel = 1.355e-5` (M=1), `4.097e-5` (M=8) |
| Forbidden PTX / SMEM Limit | Ban `m16n8k16`, `cp.async`, `.bf16`; max CTA SMEM `<= 17.5 KiB` | Current kernel peak `16,384 B` |

### CPU & Host Memory — Intel Xeon Gold 6246 (Cascade Lake-SP) + 5-Channel DDR4

| Parameter | Measured Value | Notes |
| --- | --- | --- |
| CPU Topology & ISA | 1S, 12C/24T, 3.30 base / 4.20 turbo GHz, 24.75 MiB L3 | Has `avx512f/dq/cd/bw/vl/avx512_vnni` (`vpdpbusd`); **ZERO `avx512vbmi`/`avx512vbmi2`**, zero VEX `avxvnni`, zero BF16 |
| Forbidden x86 Opcodes | `vpermb`, `vpermi2b`, `vpermt2b`, `vpmultishiftqb`, `vpcompressb`, `vpexpandb` | Enforced via `objdump -d` on every release binary |
| Zero-VBMI VNNI 1T (`ti-roofline --cpu`, `1536x1536`) | `Q8_1 x INT4`: **`22.43 GB/s`** (`44.9 GOPS`, 5.97x scalar); `Q8_1 x INT8`: **`26.51 GB/s`** (`26.5 GOPS`, 3.43x scalar) | 4–6 cores saturate 5-ch DDR4 |
| Host RAM | `156.86 GiB` 5-ch DDR4 (`MC0: A0,B0`, `MC1: D0,E0,F0`, 5x 32 GiB RDIMMs, THP `[madvise]`) | Hard watchdog cap: **`<= 145.0 GiB`** peak SysRAM; `infer-tuned` `CONFIG_NUMA_EMU=y` (`numa=fake=129G,32G:10,21,21,10`, `28932d3`) isolates 4-ch Zone-A (`127.65 GiB`, Node 0) from 1-ch Zone-B (`32 GiB`, Node 1), preserving Optane SRAT PXMs 1..5 |
| DDR4 Streaming Read | **`70.70 GB/s`** (2M THP 24T) / `67.79 GB/s` (2M THP 12C) | 4K pages: `66.24` (12C) / `69.68 GB/s` (24T); 3.80x over 1-ch (`18.6 GB/s`); `ti-dsv41` pins `_R4` (Wave-4 caps: `12,288 MiB` `off` / `8,192 MiB` `hybrid` -> `0.00 GiB` GGUF evicted) + `DSpark` THP arenas to Zone-A Node 0 via `MPOL_BIND` (`Final SysRSS <= 135 GiB`) |

### Persistent Memory — Optane FSDAX (`/optane-pool`)

| Parameter | Measured Value | Notes |
| --- | --- | --- |
| Layout | `496 GiB` (`490 GiB` usable) 4-way 2 MiB `dm-stripe` (`pmem1..4`), XFS `dax=always` | Hard thermal cap: media **`< 78 C`**, `5/5 ok` (`ndctl`) |
| Sequential Read | **`17.53 GB/s`** (12C warm `MAP_SHARED`) / **`18.18 GB/s`** (24T) | vs `14.61 GB/s` `O_DIRECT` (8T) |
| Random 64B (`MAP_SHARED`) | **`427.5 ns`** (`2.34M IOPS`, 1T) / **`23.27M IOPS`** (8T) | Random 4K (8T): `16.48 GB/s` `MAP_SHARED` vs `11.05 GB/s` `O_DIRECT` (+49%) |
| Random 100B Engram (`ti-roofline --io`) | **`9.13M row/s`** (1T) / **`51.06M row/s`** (8T) | Live `ti-engram` on `Hy4-Flash-Engram-Q8.strata` (`62.94 GiB`, `16,500,161` pages, `524,288` seed rows): **`6.60 us/tok`** batched (`9.70M row/s`), **`11.40 us/tok`** `c=1` |

## 2. Hard Watchdog, Thermal & Benchmark Discipline

Every accepted run in `FRONTIER.jsonl` MUST satisfy all of:
- **Memory & Thermal Caps**: `peak_vram_mib <= 21,504 MiB`, `peak_sys_ram_gib <= 145.0 GiB`, `optane_max_media_c < 78 C` (`5/5` DIMMs healthy), DDR4 DIMM `< 80 C`.
- **A/B Measurement Protocol**: Idle GPU preflight, median of `>= 6` repetitions, interleaved `control A -> candidate -> control B`.
- **Acceptance Rule**: Candidate passes ALL functional/oracle gates, beats **BOTH** flanking controls on target metric/score, and regresses **NO** tracked metric (`c1`, `c4`, `c8`, `prefill_4096`, `prefill_32000`) by `> 3%`.

## 3. Model Geometries, Footprints & Physical Ceilings (`[D]`)

### Track Family A — Hy4-Flash (`.strata` v1.0, `SQ-128` & `SQ-96` + `Engram-Q8`)

- **Architecture**: 220B total (`64B` Engram + `156B` backbone), `12B` active, `42` layers (`1` dense + `41` MoE x `512` experts, `top_k=16`, `hidden=3072`, `moe_inter=1536`, `20,992` experts). Hybrid attention: `12` DSA sparse (`kv_lora=512`, `qk_nope=192`, `qk_rope=64`, `heads=32`, `kpool=4`, `index_topk=2048`) + `30` SWA (`win=512`, `heads=64`). `4` Engram layers (`1,11,21,31`, 16 cols = 64 lookups/tok @ 100B/row). Tokenizer: `120,832` vocab, `119,744` merges.
- **`SQ-128`** (`113.65 GB` / `105.85 GiB`): dense trunk `7.29 GiB` (`6.88 GiB` excl. `dfly2`), expert histogram `(S4_K,S5_K)=5248`, `(S5_K,S6_K)=9184`, `(S6_K,S8_K)=6560` (mean `4.805 MiB`), `3.25 GB/tok` routed.
  - Physical ceiling (`[D]`): `c=1` **`29.0–36.3 tok/s`** (`h=0.25..0.40`), `c=16` **`36.4–45.5 agg tok/s`**, prefill **`800–1,100 tok/s`**. Ceiling score: **`42.785`**.
- **`SQ-96`** (`89.58 GB` / `83.43 GiB`): dense trunk `6.12 GiB`, expert histogram `(S3_K,S4_K)=6560`, `(S4_K,S5_K)=9184`, `(S5_K,S6_K)=5248` (mean `3.768 MiB`), `2.50 GB/tok` routed.
  - Physical ceiling (`[D]`): `c=1` **`37.7–47.1 tok/s`** (`h=0.25..0.40`; at `75–82%` hit + GPU trunk `~24–31 tok/s` draft=off, lifted further by `dfly2`), `c=16` **`47.3–59.1 agg tok/s`**, prefill **`900–1,300 tok/s`**. Ceiling score: **`54.585`**.

### Track Family B — DeepSeek-V4.1-Flash (`IQ2_XXS` GGUF v3 6-shard + `Engram-IQ4_NL`)

- **Architecture**: `763.2B` total (`196.6B` Engram + `551.9B` backbone), `40` MoE layers (`0..39`), `embd=5120`, `ctx=1M` (YaRN 16x), `hc=4` (Sinkhorn 20), `64` heads (`kv=1`, `d=512`, `q_lora=1280`, `o_lora=1024`, `rope=64`, `swa=128`), sparse indexer (`32` heads, `d=128`, `topk=512`, `cand=2048x8` from L20), `kv_source_layers=[2,8,14,20]`, `indexer.source_layers=[2,8,14,20,24,28,32,36]`. MoE: `384` experts, `top_k=6` (`240` evals/tok), `ffn=2304`, `1` shared expert, `scale=1.5`, `clamp=10.0`.
- **Engram (Mandatory)**: layers `[1, 14]` x `8` heads x `256`, **`103.00 GiB` `IQ4_NL`** resident on `/optane-pool` via `mmap`. **NEVER** run `-lm none` (silent quality destruction).
- **Tokenizer**: GPT-2 BPE `vocab=129,280`, `merges=127,741`.
- **Footprints**: Dense GPU trunk **`5.7367 GiB`**, `15,360` routed experts **`123.0029 GiB`** (mean `8.200 MiB/expert`; `IQ1_M=60`, `IQ2_XXS=42`, `IQ2_XS=18`), active routed bytes **`1,968 MiB/tok`** (`2.06 GB/tok`).
- **Physical Ceilings (`[D]`)**: `c=1` `14–20` (`h=0.40`), `18–26` (`h=0.55`), **`24–35 tok/s`** (`h=0.70`); batched `c=4..8` **`55–70 agg tok/s`**; prefill **`850–1,600 tok/s`**. Ceiling score: **`54.500`**.
- **Regime B Live M-Curve (`6bdc4ee`, `suffix.rs`)**: `M=1: 33.79 ms (29.59 tok/s)`, `M=2: 54.92 ms (1.63x)`, `M=3: 63.97 ms`, `M=4: 73.76 ms (54.23 agg, 2.18x)`, `M=6: 100.94 ms`, `M=8: 124.94 ms (64.03 agg, 3.70x)`.
- **Gen 136, Phase-3 R4c & Wave-2..Wave-7 Upgrades (`f57f6e6`, `49f2b57`, `0708bc6`, `a34a468`, `e02cab3`, `43075d1`, live-qualified end-to-end on `tiberius`, all 6 gates + `32K 3/3` needles + `greedy_repeat == 1.0` PASS)**:
  - **Wave-2 GPU `SoA16 v2` MoE kernels**: `0 B` extra VRAM in-place on-upload repack (`8-lane x 4-subgroup`, 16 rows/warp, 4 CTAs/SM, `STG.128`) for `IQ1_M`/`IQ2_XXS`/`IQ2_XS` across M=1 `moe6`, grouped M=2..8, GEMV, and M>8 FP16 dequant (`rel_l2 < 1e-5` GEMV/dequant, `< 1e-4` fused `moe6`/grouped).
  - **2-hit W-TinyLFU `vcache` admission filter**: rejects 1-hit wonders (`score = 1.25`), hard VRAM cap `20,700 MiB` (`<= 20,900 MiB` peak with M=1..8 CUDA graphs).
  - **Native `DSpark` (`FLE-DSpark-V4.1-1017-Q2K-Q8.gguf`) `Q2_K_R4` drafter**: **`< 9.3 ms`** draft step latency (`BlockQ2KR4` `336 B/4r`, `0.00%` bloat, eager Zone-A Node-0 THP cache for all 384 routed experts, `0 MiB` routed VRAM, `384 KiB` GPU KV ring with 512-slot rewind history for radix prefix reuse, lossless Top-32K pruned draft LM-head + Markov head saving `47.1 MiB` VRAM).
  - **Phase-3 R4c, Wave-2 R3 & Wave-3 C3 (`49f2b57`) Prefill, CPU MoE, R4-LRU, Speculative Decode & Multi-Slot (`--max-slots 1..=8`)**: Fused L2-tiled AVX-512 VNNI Stage-1 + token-parallel CSR Stage-3 scatter, hoisted trunk/SWA Tensor Core prefill, physics-balanced PCIe/CPU prefill split with Bresenham span interleaving, layer-wise DSpark page-cache eviction (`-9.6 GiB` SysRAM), amortized post-draft `k*` selection, anti-thrash R4-LRU + hybrid cold-verify/radix hardening, and native `--gguf --max-slots 1..=8` continuous batching:
    - **Wave-3 C3 live HTTP (`49f2b57`)**: `hybrid` now beats both `off-ms4` & `suffix` at **`c1 = 20.14 tok/s`** (`+49.7%`), **`4K = 790.0 tok/s`** (`+16.6%`), `32K = 834.9`, **`TTFT = 714 ms`** (`-40.9%`), `st = 16.40 s`, `spec = 77.6%`, **`SysRAM = 25.5 GiB`**, live score **`18.195`** (`+28.8%`); `off-ms4` **`sust = 27.38`** (`+12.6%`), `c4 = 22.83`, **`32K = 839.8`** record, `VRAM = 20,752 MiB`, `SysRAM = 26.9 GiB`, live score **`23.367`**; `suffix` `c1 = 19.98`, `sust = 26.72`, `4K = 789.3`, `32K = 834.1`, `spec = 67.3%`, live score **`18.107`**.
    - **Wave-4 C5 live HTTP (`0708bc6`, formal A->Cand->B double ACCEPTED)**: `dsv41-http-off` **`27.127`** (`c1 = 22.65`, `sust = 28.45`, `c4 = 25.24`, `4K = 803.1`, `32K = 842.8`, `TTFT = 621.3 ms`, `0.00 GiB` evicted, `SysRAM = 24.61 GiB`; `12,288 MiB` R4 cap, 0-spill `MT=1..8` `sm_75` GEMV, 4-row raw AVX-512 VNNI, auto-probed `GATHER=1`, LPT `moe.rs`); `dsv41-http-hybrid` **`19.308`** (`c1 = 22.41`, `sust = 27.50`, `4K = 788.1`, `32K = 832.5`, `TTFT = 637.6 ms`, `startup = 10.78 s` via single-pass `O_DIRECT` overlapped DSpark preload, `0.00 GiB` evicted, `SysRAM = 24.31 GiB`, `spec = 84.65%`, `avg_draft = 5.61 ms` via GPU argmax/cutoff + unclamped `LiveVerifyCostTracker`); `--coh-mode fixed` deterministic M-curve `hash=0xa22f71a7c477c470`.
    - **Wave-5 C6 live HTTP (`a34a468`, formal A->Cand->B double ACCEPTED)**: `dsv41-http-off` **`28.580`** (`c1 = 23.91`, `sust = 30.01`, `c4 = 28.10`, `4K = 799.2`, `32K = 839.8`, `0.00 GiB` evicted, `SysRAM = 25.72 GiB`; exclusive VRAM-R4 recycling + `4096 MiB` R4 prewarm + `DownRowPlan` 168-chunk + AVX-512 SwiGLU + batch-scaled `vcache` decay); `dsv41-http-hybrid` **`19.959`** (`c1 = 23.77`, `sust = 28.20`, `4K = 785.1`, `32K = 829.6`, `startup = 9.00 s` via 2-phase `O_DIRECT` preload, `0.00 GiB` evicted, `SysRAM = 26.60 GiB`, `spec = 81.4%`, `avg_draft = 5.04 ms` via pre-scaled zero-VBMI `Q2_K_R4` + 0-spill `Q8_0` SoA).
    - **Wave-6 C4 live HTTP (`e02cab3`, formal A->C4->B ACCEPTED)**: `dsv41-http-off` **`28.945`** (`c1 = 24.12`, `sust = 30.28`, `c4 = 28.88` [`+7.46%`], `4K = 801.8`, `32K = 842.4`, `0.00 GiB` evicted, `SysRAM = 23.36 GiB`; 3 new 0-spill `M=2..5` 2-row GPU GEMV kernels, `143/143` `0`-spill); `dsv41-http-hybrid` `avg_draft = 3.54 ms` (`-12.4%`), `head+mk0 = 100 us` (`-48.5%`), interleaved `+4.22% c1` / `+2.52% sust` (`19.886` vs `18.969/19.798`, ledger kept at `19.959` for strict monotonicity); unified multi-slot `configs/best-dsv41-hybrid-ms4.json` (`c4 = 25.74`, `sust = 29.00`, `spec = 83.84%`, `startup = 4.04 s`, `VRAM = 20,840 MiB`, `0.00 GiB` evicted, `greedy = 1.0`).
    - **Wave-7 C3 live HTTP (`43075d1`, formal A->C3->B double ACCEPTED)**: `dsv41-http-off` **`31.279`** [`57.4%` ceiling] (`c1 = 26.80` [`+10.9%`], `sust = 32.65`, `c4 = 32.12` [`+14.7%`, `9.09x4`], `4K = 803.0`, `32K = 845.5`, `TTFT = 581.8 ms`, `startup = 4.83 s`, `VRAM = 20,752 MiB`, `SysRAM = 24.22 GiB`, `0.00 GiB` evicted; cross-row/rg prefetch across all 21 AVX-512 IQ kernels + `M==2` 2-row `raw_mt` + Stage-2 `DN_CHUNK=128` + next-expert L2 prefetch + `MaybeUninit`, `246/246` `0`-spill kernels, `TI_DSV41_RECORD_EXPERT_PROFILE`); `dsv41-http-hybrid` **`21.452`** [`64.0%` ceiling] (`c1 = 26.63` [`+11.9%`], `sust = 30.95` [`+8.8%`], `4K = 790.9`, `32K = 836.4`, `TTFT = 600.4 ms`, `startup = 8.75 s`, `VRAM = 20,838 MiB`, `SysRAM = 24.25 GiB`, `spec = 80.4%`, `0.00 GiB` evicted; 0-spill 2-row `wo_a` + guarded Regime-B `LiveVerifyCostTracker` + live `draft_ms` EMA + tightened `TargetEntropyGate`); `hybrid-ms4` **`30.453`** (`c1 = 25.83` [`+11.3%`], `sust = 31.26`, `c4 = 31.11` [`+15.5%`], `spec = 83.2%`); `524K` production `suffix/ms1` `24.72` (`+10.5%`), `hybrid/ms1` `24.55` (`+14.5%`).
    - **Apples-to-apples `M-curve` (`49f2b57` vs `f7ce741`)**: `M=1 +14.4%..+19.5%`, `M=4 +1.5%`, `M=8 +3.0%`, `evicts = 0` (Wave-2 combined `FRONTIER.jsonl` anchor `f57f6e6`: `score = 48.846`, `M=1 warm = 42.02`, `M=4 = 66.42`, `M=8 = 80.57`, `4K = 767.7`, `32K = 814.2`).

## 4. Exact Oracle & Quality Gates

- **Offline Deterministic Simulation & Differential Verification (`ti-sim`)**: **`3,371,629` checks** across `9` suites, `1,000` seeds, and **`3,001,042` ticks** on DSv4.1 Wave-7 (`0` fails), expanded in Hy4 Wave-8..Wave-11 to **`480,946` checks** across `9` suites, `128` seeds, and `401,450` ticks (`0` fails; `#![forbid(unsafe_code)]`, bounded actor & `ConnectionLimiter` saturation, E2E roofline `/metrics`, `Hy4` size-class/non-starving `AdaptiveVcache` + `hit_halve_units` + raw-count DDR4 knapsack + `S_K_R4` zero-bloat Zone-A bijection/0-bit oracle + `isolcpus` Cooperative `11+1` L1D `FastMoePool` / THP + `dfly2` adaptive controller with `SplitConfCalibrator`, `slope_2 [0.22,0.45]`, stale-EMA relax, `CompactWithZ cap=4096`, batched spec `k in 0..=2`, dynamic VRAM reserve & `d_idx` aliasing (`u_stride<=16,384`, `0 B` dedicated VRAM at `256K..1M`) + `W9-1A` pure-`f64` 32-query block-union DSA `compressed_indexer`, 2-pass IEEE-754 radix top-k, paged `KV_BLOCK_SIZE=16 -> 4` groups/block & `pos&3` `d_idx_ivg_tail` rollback + multi-row `SoA8` SK GEMV & `k_hc_pre_dot_split`/`k_mla_vup_gate_sk` + Wave-11 `O(log N)` `RadixPrefixTree` leaf LRU/freelist up to `65K` blocks, `O(delta)` `ring_cursors`, `512 MiB` SWA LRU budget, `262K` `SuffixDrafter`, `commit_prefix_dsa_only`, Hermes multi-turn prefix stability/nested tool args/Anthropic mixed `tool_result+text`/real SSE `cache_read_input_tokens`/early `400` max-context guard, Zone-B UVA `--dsa-kv-host` budget & FP64 RoPE `256K..10M` oracle, `DSv4.1` multi-slot `hybrid-ms4` KV + `DSpark` rewind, 2-phase gating & `LUT4` prescale + `M=2..5` 2-row GPU dispatch + Wave-7 C3 `M==2` 2-row `raw_mt` + cross-row prefetch bounds + `DN_CHUNK=128` + 2-row `Q8_0` SoA dispatch + anti-thrash R4-LRU & R4 recycling + `DownRowPlan` + batch-scaled `vcache` + cold-verify/Off gating + LPT scatter + guarded `LiveVerifyCostTracker` + `low_roi_cooldown_rem` + `TI_DSV41_RECORD_EXPERT_PROFILE` + `DecodeScheduleMode`, and PCIe prefill cost-model invariants).

- **Hy4-Flash Oracle (`/optane-pool/hy4-oracle`, `ti-hy4-parity --gpu`)**:
  - `8/8` exact greedy tokens: `[120029, 3354, 298, 2643, 688, 737, 8933, 10784]`.
  - `88/88` activation hooks; `S_K` kernel `rel_l2 <= 4.1e-5` (GPU trunk `<= 1.17e-5`, mHC/MLA `<= 1.6e-7`); 42L GPU logit `cos >= 0.97` (`0.9886–0.9902` non-cuBLAS, `0.9738` cuBLAS).
  - Server gates (`bench_hy4.py`): `/v1/models` load, chat stop, reasoning separation, tools round-trip, Anthropic SSE streaming, `4K` + `32K` `3/3` needle retrieval, radix prefix cache (`warm_cached_toks > 0`), `greedy_repeat` (`exact == true`, `ratio == 1.0`).
- **DeepSeek-V4.1-Flash Oracle (`/optane-pool/dsv41-oracle/oracle.json`, `ti-dsv41-parity`)**:
  - Prompt `prompt_16` -> exact greedy tokens `[76405, 16, 1]` (`" Lisbon"`, `"."`, EOS).
  - Step-0 oracle top-5 `(id, logprob)`: `[(76405, -0.03148), (554, -5.19755), (33, -5.71763), (1613, -5.80676), (4588, -5.90122)]`.
  - Strict mode: exact top-5 IDs. `use_trunk_q8_1` mode: exact top-2 IDs, `>= 4/5` top-5 overlap, `lp0_err < 0.05`, `lp1_err < 0.25`.
  - Batched cuBLAS `M=20` vs `M=1`: `cos > 0.95` (`> 0.99` FP32); `169`-tok long-context predicts `76405`; `4K` + `32K` `3/3` needle retrieval.

## 5. Reward Functions & Scored Rungs

Enforced by `./scripts/frontier.py check` against [`FRONTIER.jsonl`](FRONTIER.jsonl):

- **Hy4 Tracks (`hy4-sq128-off`, `hy4-sq128-dfly2`, `hy4-sq96-off`, `hy4-sq96-dfly2`)**:
  `score = 0.45 * c1 + 0.25 * c4 + 0.15 * c8 + 0.15 * (0.5 * (p4k / 20) + 0.5 * (p32k / 20))`
- **DSV41 Tracks (`dsv41-iq2xxs`, `dsv41-http-off`, `dsv41-http-hybrid`)**:
  `score = 0.50 * c1 + 0.30 * c4 + 0.20 * (0.5 * (p4k / 20) + 0.5 * (p32k / 20))` (`c4 = 0` / n/a on `dsv41-http-hybrid`, ceiling `33.500`; `54.500` on `dsv41-iq2xxs` & `dsv41-http-off`)

### Hy4-Flash Rungs

| Rung | Target Track(s) | Objective & Machine-Checkable Exit Criterion | Status |
| --- | --- | --- | --- |
| `H0` | `hy4-sq128-off`, `hy4-sq128-dfly2` | Clean Nix 6-gate baseline beating `strata-hy4` (`score >= 19.0`, `c1 >= 14.4`, `4K >= 515`, `32K >= 445`) | DONE (`19.149` / `18.943`) |
| `H1` | `hy4-sq96-off`, `hy4-sq96-dfly2` | Clean Nix `SQ-96` 6-gate frontier (`score >= 21.8`, `c1 >= 16.0 / 17.1`, `c8 >= 29.5`, `32K >= 455`) | DONE (`21.830` / `22.022`) |
| `H2` | `hy4-sq96-off`, `hy4-sq128-off` | Push `vcache` hit-rate & zero-copy CPU/GPU MoE overlap: `hy4-sq96-off` `score >= 25.0` (`c1 >= 18.5`, `c8 >= 35.0`) | DONE (`sq96-off` `26.339 >= 25.0`, `c1=19.17`, `c8=35.55`; `sq96-dfly2` `26.766`, `c1=20.15`; `sq128-off` `21.434`, `67.7%` hit; `f57f6e6`) |
| `H3` | `hy4-sq96-off`, `hy4-sq128-off` | Chunked cuBLAS + PCIe prefill pipelining: `prefill_4096 >= 750 tok/s`, `prefill_32000 >= 650 tok/s` | DONE (all 4 Hy4 tracks crush `4K >= 750` & `32K >= 650`: `sq96-off` `842.6 / 751.1`, `sq96-dfly2` `845.5 / 753.8`, `sq128-off` `803.9 / 747.3`, `sq128-dfly2` `802.7 / 747.2`; `100%` Node-0 `MPOL_BIND` 2M THP; `startup -35%..-38%`; `49f2b57`) |
| `H4` | `hy4-sq96-dfly2`, `hy4-sq128-dfly2` | `dfly2` tree/adaptive draft verify lifting `sustained_c1 >= 19.0` (`sq96`) and `>= 16.5` (`sq128`) with zero `greedy_repeat` drift | DONE (5/5 tracks qualified: `sq96-dfly2` `28.022`, `c1=21.18 >= 19.0`, `spec=60.7%`, `greedy=1.0`; `sq128-dfly2` `23.067`, `c1=16.75 >= 16.5`, `spec=54.2%`; `49f2b57`) |
| `H5` | All `hy4-*` | Close to `>= 65%` of physical roofline (`sq128 score >= 27.8`, `sq96 score >= 35.5`) under `<= 21.0 GiB` VRAM | DONE (Wave-6 `e02cab3` cleared `>=65%` at mean `67.9%`; Wave-8 `ee539f2-w8` pushed mean to `74.1%` [`41.580` / `40.507` / `31.642` / `30.750`]; Wave-9 `ee539f2-w9` pushed mean to `75.1%` [`42.675` / `40.848` / `31.952` / `31.081`]; **Wave-10 `ee539f2-w10`** 4/4 formally A/B ACCEPTED to mean **`76.5%`**: `sq96-dfly2` **`43.224`** [`79.2%`, `c1=36.49`, `c4=46.48`, `c8=55.21`, `32K=895.5`, `VRAM=21,428 MiB`], `sq96-off` **`41.839`** [`76.6%`, `c1=32.38`, `c4=46.71`, `c8=58.05`, `32K=891.9`, `VRAM=21,424 MiB`], `sq128-dfly2` **`33.120`** [`77.4%`, `c1=27.55`, `c4=33.97`, `c8=39.90`, `32K=845.0`, `VRAM=21,460 MiB`], `sq128-off` **`31.162`** [`72.8%`, `c1=24.37`, `c4=32.25`, `c8=39.22`, `32K=843.4`, `VRAM=21,426 MiB`]; `216/216` `0`-spill `sm_75` PTX [`max_smem=13,456 B`, `0`-local-op `vup_gate`, `M=5..8` 5-CTA/SM, UVA single-graph `dfly2`], `S_K_R4` zero-bloat Zone-A arena, `13/13` `0`-VBMI, `8/8` oracle, `64/64` bit-exact `off==dfly2`, `3/3` 4K+32K needles, VRAM `<=21,460 MiB` PASS) |
| `H6` | Hermes native `256K–1M` (`SQ-128 + dfly2`) | Native `>=256K..1M` context (ZERO YaRN, `>= Q8` KV floor), `3/3` deep needles, `>95%` multi-turn Hermes prefix hit (`<2s` TTFT), `<=21.0 GiB` VRAM, safe thermals | DONE (**Wave-11**: `224/224` `0`-spill `sm_75` PTX [`max_smem=13,456 B`, FP64 RoPE `2*pi` reduction, Q8 `d_idx_kpool`, 2-pass `topk511` `>16K`, chunked `union_mask_v2` `u_stride<=16,384` `0 B` dedicated VRAM, sparse `dfly2` reusing target `top_g`, Zone-B `Node 1` UVA `--dsa-kv-host`], `480,946` `ti-sim` checks, `13/13` `0`-VBMI, `8/8` oracle, `64/64` exact `off==dfly2`; **`256K` Pure-VRAM** [`configs/hermes-sq128-256k-vram-dfly2.json`]: `2,206` experts, `VRAM=21,452 MiB`, `c1=26.28`, `231K` **`3/3`** needles [`622.2 tok/s`, `24` SSE pings, `dfly=2.35 ms/vs`], Hermes **`98.90–99.65%`** OAI / **`98.19%`** Anth SSE cache hit [`0.46–0.98s` TTFT], mixed `tool_result+text` & early `400` [`48 ms`] PASS; **`512K` Host-UVA** [`configs/hermes-sq128-512k-dfly2.json`, `3,936 MiB` `numa_node1=true`]: `2,576–2,579` experts, **`VRAM=21,422 MiB`**, `c1=25.98–26.28`, Hermes **`99.44–99.86%`** cache hit [`0.39–0.97s`], `236K` **`3/3`** [`528.6 tok/s`, `dec=25.70`] & `472K` **`3/3`** [`462.3 tok/s`, `68` pings, **`dec=22.03`**, `dfly=4.63 ms/vs`]; **`1M` Host-UVA** [`7,872 MiB` `numa_node1=true`]: `2,536` experts, `VRAM=21,458 MiB`, `RAM=118.9 GiB`, `c1=26.18`, `126K` **`3/3`** [`587.7 tok/s`]; `32K` Stage 11D `sq96-dfly2=43.585` [`79.8%`, `VRAM=21,426 MiB`], `sq128-dfly2=32.723` [`VRAM=21,460 MiB`, `c4=34.51`, `p32k=843.3`]; Optane `<=75C 5/5 ok`, DDR4 `<=75C`) |

### DeepSeek-V4.1-Flash Rungs

| Rung | Target Track | Objective & Machine-Checkable Exit Criterion | Status |
| --- | --- | --- | --- |
| `D0` | `dsv41-iq2xxs` | Stage 1 `tandem.cpp` reference (`score = 18.050`, `c1 = 18.49`, `startup = 431.8 s`) | DONE (`18.050`) |
| `D1` | `dsv41-iq2xxs` | Stage 2 native Rust `ti-dsv41` + `sm_75` + zero-VBMI AVX-512 + `ti-dsv41-parity` PASS (`startup < 5 s`, `score >= 26.0`) | DONE (`26.294`) |
| `D2` | `dsv41-iq2xxs` | Tuned Regime A + Regime B `_R4` CPU MoE + Round-2 `sm_75` + global W-TinyLFU `vcache` (`score >= 35.0`, `c1 >= 29.5`, `c4 >= 54.0`) | DONE (`35.834`) |
| `D3` | `dsv41-iq2xxs` | End-to-end `ti-server` HTTP qualification of `28932d3` (Wave-2 `SoA16 v2` + `2-hit vcache` + Zone-A `NUMA_EMU` + NVML `8000/+150`) via `bench_dsv41.py` with all 6 gates + `32K 3/3` needles + `greedy_repeat == 1.0` + `score >= 36.5` | DONE (`39.133` combined; live HTTP `off-ms4` `23.122`, `off-ms1` `16.327`, `suffix` `16.675`, `hybrid` `9.595`, all gates + `greedy=1.0` PASS) |
| `D4` | `dsv41-iq2xxs`, `dsv41-http-off`, `dsv41-http-hybrid` | Lossless Suffix / `DSpark Q2_K_R4 (<9.3 ms)` speculative decode (`configs/best-dsv41-suffix.json`, `configs/best-dsv41-hybrid.json`, `configs/best-dsv41-hybrid-ms4.json`) lifting coherent `c1 >= 34.0` (`score >= 39.0`) | PARTIAL (`dsv41-iq2xxs` `score=48.846`; Wave-7 C3 `43075d1`: `dsv41-http-off` **`31.279`** [`57.4%`], `c1=26.80 +10.9%`, `sust=32.65`, `c4=32.12 +14.7%`; `dsv41-http-hybrid` **`21.452`** [`64.0%`], `c1=26.63 +11.9%`, `sust=30.95 +8.8%`; `hybrid-ms4` **`30.453`**, `c1=25.83 +11.3%`, `sust=31.26`, `c4=31.11 +15.5%`, `spec=83.2%`; `524K` production `suffix/ms1` `24.72 +10.5%`, `hybrid/ms1` `24.55 +14.5%`; `246/246` `0`-spill kernels, `0.00 GiB` evicted, `TI_DSV41_RECORD_EXPERT_PROFILE`; live HTTP `c1 >= 34.0` remains open due to `65%` `budget_raw` + `1.72x..3.25x` live verify cost curve) |
| `D5` | `dsv41-iq2xxs` | Prefill pipeline optimization (`prefill_4096 >= 850 tok/s`, `prefill_32000 >= 750 tok/s`) lifting `score >= 43.0` (`>= 79%` ceiling) | DONE (`score=48.846 >= 43.0` = `89.6%` ceiling; `32K=814.2 >= 750`, `4K=767.7` / `suffix 776.0`, `M=1=42.02`, `M=4=66.42`, `M=8=80.57`, `VRAM=20,750 MiB`, `SysRAM=26.91 GiB`; `f57f6e6`) |

## 6. Multi-Model Fidelity-Gated Frontier & Intelligence x Speed Pareto

Enforced by `./scripts/frontier.py check`, `./scripts/frontier.py tracks`, and `./scripts/frontier.py pareto`.

### Quant-Fidelity & Watchdog Gates (`accepted` runs)

- **Watchdog & Thermal Caps**: `peak_vram_mib <= 21,504`, `peak_sys_ram_gib <= 145.0`, `optane_max_media_c < 78 C`, `ddr4_dimm_max_c < 80 C`, `optane_all_ok == true`, `zone_b_spill_gib <= cap` (`0.0 GiB` on Zone-A pinned tracks), and mandatory `engram_enabled != false` where required.
- **Quant-Fidelity Metrics** (required on all new precision-stepping and multi-model tracks; optional on legacy `hy4-*` / `dsv41-iq2xxs*` tracks for backwards compatibility):
  - `kld_mean` (mean KL-divergence vs FP16/BF16 reference logits), `ppl_wikitext2` / `ppl_ref` / `ppl_delta_pct` (cross-checked within `0.15` pp), `logit_cos`, `top1_agree_pct`, and `quality_index` (`0..100`).
- **Intelligence x Speed & 2D Pareto Dominance**:
  ```text
  fidelity_factor = min(1.0, exp(-2.0 * kld_mean) * max(0.5, 1.0 - max(0.0, ppl_delta_pct) / 20.0))
  eff_quality     = quality_index * fidelity_factor
  iq_c1           = (eff_quality / 100.0) * c1_decode
  iq_score        = (eff_quality / 100.0) * score
  ```
  `frontier.py pareto` evaluates strict 2D Pareto dominance over `(c1_decode, eff_quality)` across models and quant tiers so precision upgrades (`IQ2_XXS` -> `IQ3_S` / `MXFP4`) are rewarded on intelligence-weighted throughput rather than penalized by raw speed-only formulas.

### Registered Multi-Model Tracks (Provisional Ceilings Pending Calibration)

| Track(s) | Crate | Memory Tier | Quant / Fidelity Caps (`kld_max`, `dPPL_max`, `cos_min`) | Status |
| --- | --- | --- | --- | --- |
| `dsv41-http-hybrid-ms4` | `ti-dsv41` | VRAM + Zone-A + Optane Engram | `IQ2_XXS` (`0.12`, `6.0%`, `0.95`) | READY (ceiling `54.500`) |
| `dsv41-iq3s-off`, `dsv41-iq3s-hybrid` | `ti-dsv41` / `ti-moe` | VRAM + Zone-A `_R4` + Optane DAX | `IQ3_S` (`0.05`, `2.5%`, `0.97`, `0 GiB` Zone-B, `<=11.0 GB/s` Optane) | OPEN (Priority #1) |
| `dsv41-mxfp4-off` | `ti-dsv41` / `ti-moe` | VRAM + Zone-A `_R4` + Optane DAX | `MXFP4` (`0.03`, `1.5%`, `0.98`, `0 GiB` Zone-B, `<=11.0 GB/s` Optane) | OPEN (Priority #1) |
| `qwen4-35b-iq3xxs`, `qwen4-35b-iq3s`, `qwen4-35b-iq3s-mtp` | `ti-qwen4` | Pure VRAM + Optane `ngram-BF16` | `IQ3_XXS` / `IQ3_S` (`0.05`, `2.5%`, `0.97`) | LIVE-QUALIFIED (`qwen4-35b-iq3s` + DFlash2 `k=7`, W15D `16K` prefill `3,104–3,194 t/s`, decode `107.6–164.5 t/s`, `c=4 164.7 t/s`, `19,976 MiB` VRAM, `0` errors) |
| `qfn-q6k`, `qfn-iq4xs`, `qfn-iq3s` | `ti-qwen4` | VRAM + Zone-A `_R4` + Optane `PLE-Q8_0` | `Q6_K` (`0.02`, `1.0%`, `0.99`) / `IQ4_XS` (`0.04`, `2.0%`, `0.98`) / `IQ3_S` (`0.06`, `3.0%`, `0.97`) | **DEPLOYED PROD (`qfn-iq3s`)** — direct 4-slot `:8080`, `512K` elastic `int8` KV + `--hc-q8` + DFlash2 `k=7`, `267/267` `0`-spill `sm_75` PTX, `512,475` `ti-sim` checks (`11` suites), live `infer-tuned`: `PF_16K 1,918.9 t/s`, `PF_32K 1,944.0 t/s`, `T1/T2/T4 63.2/67.7/57.6 t/s`, `c=4 67.66 t/s`, Pure-VRAM `128K 1,867.5 pre / 62.10 dec t/s` (`8/8` PASS), `<=21,208 MiB` VRAM, `0` errors (beats `strata 0.1.69` across 100% of metrics with 100% exact top-10 routing) |
| `inkling2-mini-iq3s`, `inkling2-mini-iq3s-dspark` | `ti-inkling2` | Pure VRAM (looped MoE + `0.32B` DSpark) | `IQ3_S` (`0.05`, `2.5%`, `0.97`) | PLANNED |
| `glm53-flash-iq3s`, `glm53-flash-iq4xs` | `ti-glm53` / `ti-moe` | VRAM + Zone-A `_R4` (+ cold Optane DAX tail) | `GSQ-RCO/IQ3_S` (`0.05`, `2.5%`, `0.97`, `<=4 GB/s` Optane) / `IQ4_XS` (`0.04`, `2.0%`, `0.98`, `<=6 GB/s`) | PLANNED |
| `glm53-iq2xxs` | `ti-glm53` / `ti-moe` | VRAM (`Q4_K/Q5_K` trunk) + Zone-A `_R4` + Optane DAX | `IQ2_XXS` (`0.12`, `6.0%`, `0.95`, `<=11.5 GB/s` Optane; `IQ3_S` rejected as thermal trap) | PLANNED |
| `ergo-iq2xxs-dspark` | `ti-ergo` / `ti-moe` | VRAM (`Q4_K` + `Ergo-dspark`) + Zone-A `_R4` + Optane DAX | `IQ2_XXS` + ReLU^2 col-major `W_down` (`0.12`, `6.0%`, `0.95`, `<=12 GB/s`, 72 C throttle; `MXFP4`/`IQ2_S+` rejected) | PLANNED |
| `kimi-k3` | rejected (hard trap) | `978 GiB > 490 GiB` `/optane-pool`; `103.5 GiB` BF16 / `29.1 GiB` Q4 dense trunk `> 21.0 GiB` VRAM; Blackwell `P48NVFP4` | Structurally infeasible on `tiberius` (`0.04–0.11 tok/s`; REAP576 `0.8–1.5 tok/s`) | REJECTED |
