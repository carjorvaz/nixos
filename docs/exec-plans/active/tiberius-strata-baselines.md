# Tiberius Strata Baselines (156 GiB DDR4 + 22 GiB RTX 2080 Ti + `/optane-pool`)

All measurements below are `[M]` closed-case baselines collected via
[`tools/tiberius-bench/bench.py`](../../../tools/tiberius-bench/bench.py)
following `sybil-solutions/inference-optimisation-skill` (`SKILL.md`,
`methodology.md`, `publishing.md`) against `tiberius` (`Xeon Gold 6246` 12C/24T
Cascade Lake-SP without `avx512vbmi`, `156.86 GiB` 5-channel DDR4, `RTX 2080 Ti`
`22,528 MiB` `sm_75` at `280 W` with `turing-unlock`, `/optane` `124 GiB`,
`/optane-pool` `496 GiB` 4-way LVM2 `dm-stripe` `XFS dax=always`).

## 1. Summary Comparison `[M]`

| Run | Engine / Model | Placement | `c1_decode` (median of 6) | `c4_aggregate` | `ttft_short` | `prefill_4096` | `prefill_32768` | Needles (`32K` / `61K`) | Gates (`load` / `chat` / `think` / `tools`) |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| `qwen38-ud-iq2xs-ram-0169` | `strata 0.1.69` / `UD-IQ2_XS` (`DFlash2 --spec 6`) | 100% RAM+VRAM (`9,018` VRAM slots, `0` SSD) | **`74.21 tok/s`** | — (`p=1`) | `466.3 ms` | `1,024.6 tok/s` (`2,839` tok) | `2,015.3 tok/s` (`21,573` tok) | `3/3` / `3/3` (`87.4` / `86.11` dec) | `PASS` / `length@32`* / `PASS` / `PASS` |
| `qwen38-gsq-iq3s-df2-0169` | `strata 0.1.69` / `GSQ-RCO IQ3_S` (**`DFlash2` `Q4_0` `--spec 6`**) | 100% RAM+VRAM (`7,959` VRAM slots, `0` SSD) | **`72.66 tok/s`** | — (`p=1`) | `470.3 ms` | `840.7 tok/s` (`2,839` tok) | **`2,025.3 tok/s`** (`21,573` tok) | `3/3` / `3/3` (`87.84` / `94.93` dec) | `PASS` / `PASS` / `PASS` / `PASS` |
| `qwen38-gsq-iq3s-p1-0169` | `strata 0.1.69` / `GSQ-RCO IQ3_S` (`--spec 6` lookup) | 100% RAM+VRAM (`8,303` VRAM slots, `0` SSD) | `58.30 tok/s` | — (`p=1`) | `489.4 ms` | `864.0 tok/s` (`2,839` tok) | `2,023.3 tok/s` (`21,573` tok) | `3/3` / `3/3` (`67.16` / `69.43` dec) | `PASS` / `PASS` / `PASS` / `PASS` |
| `qwen38-gsq-iq3s-p4-0169` | `strata 0.1.69` / `GSQ-RCO IQ3_S` (`--batch 4 --spec 6`) | Clamped to **3 slots** (`10.96 GiB` KV, `998` VRAM slots) | `43.94 tok/s` | **`48.61 tok/s`** | `756.2 ms` | `315.8 tok/s` (`2,839` tok) | `391.7 tok/s` (`21,573` tok) | `3/3` / `3/3` (`49.30` / `48.01` dec) | `PASS` / `PASS` / `PASS` / `PASS` |
| `hy4-sq128-c1-0167` | `strata-hy4 0.1.67` / `Hy4-Flash SQ-128` + `Engram-Q8` (`DFly2`, `--kv q8`) | 100% RAM+VRAM (`1,808` VRAM, `98.39 GB` RAM, `0` SSD) | `9.34 tok/s` (`7.98` plain) | — (`p=1`) | `860.9 ms` | `272.1 tok/s` (`2,942` tok) | `395.1 tok/s` (`22,547` tok) | `3/3` / `3/3` (`9.71` / `9.33` dec) | `PASS` / `PASS` / `PASS` / `PASS` |
| `ti-hy4-c4/c8-010` | `ti-server` (Rust Phase 3) / `Hy4-Flash SQ-128` + `Engram-Q8` (no DFly2, `--kv-q8`) | 100% RAM+VRAM (`2,336` VRAM = `18.31 GiB`, `42.5 GiB` free RAM) | `8.49 tok/s` | `11.54 tok/s` (`c8`: `14.10`) | `1,393.6 ms` (`620.4` warm) | `19.1 tok/s` (`2,942` tok) | — | `4K`: `3/3` (`5.34` dec) | `PASS` / `PASS` / `PASS` / `PASS` |
| `ti-hy4-b2-c4/c8` | `ti-server` (Phase 3b `L1+L2`: `cuBLAS`+Graphs+async pool) | 100% RAM+VRAM (`2,336` VRAM = `18.62 GiB`, `11.16%` hit) | `10.17 tok/s` | `12.83 tok/s` (`c8`: `15.81`) | `970.2 ms` (`600.8` warm) | `37.7 tok/s` (`2,942` tok) | — | `4K`: `3/3` (`6.33` dec) | `PASS` / `PASS` / `PASS` / `PASS` |
| `ti-hy4-b3-c4/c8` | `ti-server` (Phase 3b `L1+L2+L3`: + `TIEXPROF` profile) | 100% RAM+VRAM (`2,196` VRAM = `18.62 GiB`, `60.92%` hit) | **`11.54 tok/s`** | `14.61 tok/s` (`c8`: `17.82`) | `852.2 ms` (`525.2` warm) | `56.4 tok/s` (`2,942` tok) | — | `4K`: `3/3` (`6.88` dec) | `PASS` / `PASS` / `PASS` / `PASS` |
| `ti-hy4-p8-b2-c4/c8` | `ti-server` (Phase 3c `L4` warp MLA + FlashDec + strided `cuBLAS`, `--draft off`) | 100% RAM+VRAM (`2,196` VRAM = `18.62 GiB`, `69.99%` e2e hit) | `11.27 tok/s` | `15.07 tok/s` (`c8`: `18.37`) | `657.7 ms` (`419.8` warm) | `187.0 tok/s` (`2,942` tok) | `168.9 tok/s` (`22,547` tok) | `4K`: `3/3` (`10.69` dec) | `PASS` / `PASS` / `PASS` / `PASS` |
| `ti-hy4-p8-b3-c4/c8` | `ti-server` (Phase 3c `L4+L5`: + `DFly2` `--dfly-conf 0.30`) | 100% RAM+VRAM (`2,094` VRAM = `18.54 GiB`, `55.84%` hit) | `11.13 tok/s` | `14.84 tok/s` (`c8`: `18.18` bypass) | `675.6 ms` (`427.5` warm) | `181.7 tok/s` (`2,942` tok) | — | `4K`: `3/3` (`7.23` dec) | `PASS` / `PASS` / `PASS` / `PASS` |
| `ti-hy4-p9-b2-c4/c8` | `ti-server` (Phase 3d `L6+L7`: 2-row VNNI + `vcache`, `--draft off`) | 100% RAM+VRAM (`2,379` VRAM = `20.10 GiB`, **`72.61%` hit**, `772` `vcache`) | `12.04 tok/s` | **`16.95 tok/s`** (`c8`: **`19.33`**) | `562.6 ms` (`424.0` warm) | **`205.3 tok/s`** (`2,942` tok) | **`222.5 tok/s`** (`22,547` tok) | `4K`: `3/3` (`10.95` dec) | `PASS` / `PASS` / `PASS` / `PASS` |
| `ti-hy4-p9-b3-c4/c8` | `ti-server` (Phase 3d `L6+L7+L8`: + `DFly2` top-256 + `SpecInfer`) | 100% RAM+VRAM (`2,299` VRAM = `20.10 GiB`, `55.26%` hit, `747` `vcache`) | **`13.36 tok/s`** | `15.51 tok/s` (`c8`: `18.83` bypass) | `596.3 ms` (`400.8` warm) | `201.0 tok/s` (`2,942` tok) | — | `4K`: `3/3` (`9.89` dec) | `PASS` / `PASS` / `PASS` / `PASS` |

\* `qwen38-ud-iq2xs-ram-0169` ran before the `bench.py` `chat`-gate `max_tokens` bump (`32 -> 256`), so default-ON thinking hit `finish_reason="length"` at `32` tokens; all subsequent runs used `max_tokens=256` and passed `chat`.
All four `strata`/`strata-hy4` runs flagged `GATE_GREEDY_DIVERGED` on repeat `temperature=0.0, seed=42` checks (`0.22–0.23` match on `Qwen3.8` speculative runs; `0.80` on `Hy4-Flash SQ-128`), expected under adaptive expert routing and `M=1` vs `M=k` speculative verification numerics; five `ti-server` runs achieved **`1.0` (`554–582` chars)** greedy determinism, while `ti-hy4-p9-b2` (`0.4068`) reflected adaptive `vcache` expert swaps between repeat runs.

## 2. Detailed Run Records `[M]`

### 2.1 `Qwen3.8-Flash-Next UD-IQ2_XS` (`strata 0.1.69`, `parallel=1`)
- **Config**: `/optane/strata-data/packs/ud-iq2_xs`, RAM-resident (`mmapExperts=false`), `--kv int8 --kv-grow --max-context 262144 --conversation-cache-mib 16384`, DFlash2 (`--spec 6 --draft-conf 0.8`).
- **`c1_all`**: `[67.83, 74.22, 67.76, 74.20, 77.42, 74.32]` tok/s (median `74.21 tok/s`).
- **Prefill**: `4K` (`2,839` tokens, `2,770.7 ms`) = `1,024.6 tok/s`; `32K` (`21,573` tokens, `10,704.5 ms`) = `2,015.3 tok/s`.
- **Thermals**: GPU `27 -> 56 °C` (`265.7 W`, `1,875 MHz`, `21,264 -> 21,522 MiB` VRAM); Optane media `53–62 °C`, ctrl `57–67 °C`; `MemAvailable 104.39 -> 102.05 GiB`.

### 2.2 `Hy4-Flash SQ-128` + `Engram-Q8` (`strata-hy4 0.1.67`)
- **Config**: `/optane-pool/models/hy4-flash/Hy4-Flash-SQ-128.strata` (`113.65 GB`) + `Hy4-Flash-Engram-Q8.strata` (`67.58 GB`), `--kv q8 --draft dfly2 --max-context 131072 --session-reuse 1 --ram-experts-gb 120`, `HY4_VCACHE_FRAC=0.35`.
- **Placement**: `1,214` static VRAM (`7.37 GB`) + `594` adaptive vcache (`3.61 GB`) = `10.98 GB` VRAM (`20,934 MiB` total VRAM); `19,778` experts (`98.39 GB`, `91.63 GB` `AnonHugePages` THP, `mlock=yes`) in DDR4 RAM across 12 threads; `0` experts on SSD; total load `2.1–2.2 s`.
- **`c1_all`**: `[9.30, 10.03, 8.79, 8.68, 9.38, 9.57]` tok/s (median `9.34 tok/s`).
- **Bottlenecks observed live**:
  1. `[cpuexp]` detected `isa=avx512-vnni` but selected `kernel=fast(avx2)` because Cascade Lake-SP lacks `AVX512-VBMI` (required by `hy4_cpu_k512.cpp`).
  2. Prefill streamed `94.78 GB/pass` of RAM experts over PCIe Gen3 x16 (`272.1 tok/s` at `4K`, `395.1 tok/s` at `32K`), matching the PCIe ceiling (~`12.3 GB/s`).
  3. **Upstream `--conversation-cache-dir` bug**: combining `--conversation-cache-dir` with `--kv q8` triggered `HIP error 1 (invalid argument) at hy4_convcache.h:121` (`checkpoint()` `hipMemcpy`); omitting `--conversation-cache-dir` ran cleanly.
- **Standalone CLI reference & `--engram-probe`** (`--draft off --kv q8 --ctx 2048 --prof`, 16-token prompt `120000 791 1272 315 11244 374 264 6864 315 279 1694 4940 30 120006 120007 120025`):
  - Plain decode (no `DFly2`): `7.98 tok/s` (`124.7 ms/step` median; `43.31 ms/step` CPU expert wait; `32.2%` VRAM expert hit rate).
  - `--engram-probe`: `20,000` random 4 KiB pages in `0.026 s` = `761,314 pages/s` (`3,118 MB/s`). Per decode step: `54.0` pages, `0.095 ms` page-read wall (`0.165 ms` whole fetch), `10/64` seed+LRU hits.
  - Pos-15 `top5`: `120029(22.317) 94577(12.494) 12861(12.168) 11244(11.889) 802(11.462)`; first 8 generated IDs: `120029 3354 298 2643 688 737 8933 10784`.
- **Thermals (closed-case)**: GPU `34 -> 55 °C` (`144.2 W`); Optane media `52–59 -> 62–67 °C`, ctrl `54–63 -> 64–72 °C` (`nmem1` peak `67/72 °C`, zero alarms); `MemAvailable 143.8 -> 46.37 GiB`.

### 2.3 `Qwen3.8-Flash-Next GSQ-RCO IQ3_S` (`strata 0.1.69`, `parallel=1` vs `parallel=4`)
- **Pack**: `/optane-pool/packs/iq3_s` (`experts.bin` `46.84 GiB`, `dense.bin` `1.43 GiB`, `index.txt` 1,079 tensors, `tokenizer/`).
- **`parallel=1` (`qwen38-gsq-iq3s-p1-0169`)**:
  - `8,303 / 24,576` expert slots (`15.75 GiB` VRAM, `33.8%`), elastic `--kv-grow` `16,384 -> 40,960` cells (`0.23 -> 0.52 GiB`), `MemAvailable 92.51 -> 90.32 GiB`.
  - **`c1_all`**: `[58.59, 59.19, 57.97, 58.00, 59.68, 57.43]` tok/s (median `58.30 tok/s`, `--spec 6` lookup; `67.16 / 69.43 tok/s` on 32K/61K needle runs).
  - **Operational note**: `server.py` looks for `dflash2` at `<pack>/../../dflash2`. When `/optane-pool/dflash2` is absent, `server.py` omits both `--draft dflash2` and `--spec`, causing `strata` to reject the native IQ pack unless `--spec >= 2` (or `/optane-pool/dflash2` -> `/optane/strata-data/dflash2` / explicit `--draft-model`) is supplied.
  - **Thermals**: GPU `40 -> 64 °C` (`259.1 W`), Optane `59–67 °C` media / `62–71 °C` ctrl, DIMMs `57–67 °C`, `SYS_FAN_1/3` `800/1300 RPM`.
- **`parallel=4` (`qwen38-gsq-iq3s-p4-0169`, `--batch 4 --spec 6 --max-context 262144`)**:
  - **Slot clamping**: at `262144` max context, each `--batch` slot reserves `3.65 GiB` VRAM, so `--batch 4` automatically clamped to **3 slots** (`10.96 GiB` VRAM for KV+GDN state), shrinking VRAM expert cache from `8,303` to **`998` slots (`1.92 GiB`)**.
  - **`c1_all`**: `[43.92, 44.98, 43.96, 42.45, 44.51, 42.61]` tok/s (median `43.94 tok/s`).
  - **`c4_aggregate`**: **`48.61 tok/s`** wall-clock across 4 concurrent streams over 3 active slots (per-stream `[19.70, 17.58, 37.44, 19.77]`).
  - **Prefill impact**: `4K` dropped `864.0 -> 315.8 tok/s`, `32K` dropped `2,023.3 -> 391.7 tok/s` due to the smaller `1.92 GiB` (`220`-slot prompt borrow) VRAM cache.
  - **Thermals**: GPU `49 -> 61 °C` (`241.0 W`), Optane peak `nmem1` `70 °C` media / `75 °C` ctrl (zero alarms), DIMMs `61–70 °C` (`P0_MC0_DIM_CH_B` `70 °C`), `SYS_FAN_1/3` `800/1300 RPM`.

### 2.4 `Qwen3.8-Flash-Next GSQ-RCO IQ3_S` + `DFlash2` (`strata 0.1.69`, deployed `parallel=1`)
- **Config**: `/optane-pool/packs/iq3_s` (`46.84 GiB` RAM-resident arena, `3.42 GiB/s` load) + `/optane-pool/dflash2/qwen3.8-flash-next-dflash2.q4_0-selq4.pack` (`492 MiB` drafter + `81.2 MiB` 40,525-token draft head, `Q4_0` selector codebooks, `--draft dflash2 --draft-fallback none --spec 6 --draft-conf 0.8`), `--kv int8 --kv-grow --max-context 262144 --conversation-cache-mib 16384`.
- **Placement**: `7,959 / 24,576` VRAM expert slots (`15.09 GiB`, `32.4%`, `915 MiB` VRAM free at boot), shrinking to `7,807` slots as elastic KV grew `16,384 -> 40,960` cells (`0.23 -> 0.52 GiB`); `0` experts on SSD; `MemAvailable 91.52 -> 89.11 GiB`.
- **`c1_all`**: `[70.41, 72.71, 66.76, 75.50, 75.23, 72.60]` tok/s (median **`72.66 tok/s`**, **+24.6%** vs `58.30 tok/s` lookup-only `IQ3_S`, within `2.1%` of `UD-IQ2_XS`'s `74.21 tok/s`).
- **DFlash2 acceptance**: `1,690 / 1,984` (`85.2%`) session-wide (`3,942` output tokens across `18` requests); `1,131 / 1,376` (`82.2%`) across the 6 `c1` reps (`81.2%–83.7%` per rep); `119 / 122` (`97.5%`) on `32K` needle (`87.84 tok/s`); `159 / 172` (`92.4%`) on `61K` needle (`94.93 tok/s`).
- **Prefill & Gates**: `4K` (`2,839` tok, `3,377.1 ms`) = `840.7 tok/s`; `32K` (`21,573` tok, `10,651.7 ms`) = **`2,025.3 tok/s`** (`2,031.1` / `2,057.3 tok/s` on `32K`/`61K` needles); `ttft_short = 470.3 ms`; `load`, `chat`, `reasoning`, `tools`, `32K` (`3/3`), `61K` (`3/3`) all `PASS` (`0.2193` greedy repeat match).
- **Thermals (closed-case)**: GPU `32 -> 61 °C` (`260.09 W`, `1,875 MHz`, `21,270 -> 21,490 MiB` VRAM); Optane `55–63 °C` media / `58–67 °C` ctrl (zero alarms); DIMMs `55–63 °C` (`P0_MC0_DIM_CH_B` peak `63 °C`); `CPU_Temp` `48 °C`; `SYS_FAN_1/3` `800/1300 RPM`.

### 2.5 `Hy4-Flash SQ-128` Deterministic Layer-0/1/41 Reference Oracle (`/optane-pool/hy4-oracle/`)
- **Capture**: `strata-hy4 0.1.67` (`--draft off --kv q8 --ctx 2048 --det 1 --ram-experts-gb 120 --all-logits --dump`, `HY4_VCACHE_FRAC=0.35`, no `--conversation-cache-dir`) on `16`-token prompt `[120000, 791, 1272, 315, 11244, 374, 264, 6864, 315, 279, 1694, 4940, 30, 120006, 120007, 120025]`.
- **Artifact**: `89` FP32 `.npy` tensors (`76.95 MB` total, SHA-256 indexed in `/optane-pool/hy4-oracle/manifest.json`), including `x_L0_{attn,mlp}.npy`, `x_L1_{engram,attn,mlp}.npy` .. `x_L41_mlp.npy` (`[16, 4, 3072]` `float32`) and `logits.npy` (`[16, 120832]` `float32`), verified bit-identical across two independent runs (`cmp -s`); deterministic greedy `gen=8` decode (`7.83 tok/s`) yields `[120029, 3354, 298, 2643, 688, 737, 8933, 10784]`.

### 2.6 `tools/tiberius-infer` `ti-server` Phase 3 Live (`Hy4-Flash SQ-128` + `Engram-Q8`, `max_slots=8`)
- **Config**: `ti-server` (`tools/tiberius-infer`, zero external Cargo deps) serving `Hy4-Flash-SQ-128.strata` + `Hy4-Flash-Engram-Q8.strata` on `127.0.0.1:8081` with `--vram-experts-mib 11264 --max-kv-tokens 32768 --max-slots 8 --kv-q8 --fp16-act --preload-experts --threads 12` (no speculative drafter).
- **Placement**: `18.31 GiB` engine VRAM (`19,663,125,504 B`, `2,336` hot VRAM experts; `nvidia-smi` `18,870 / 22,528 MiB`), full `MADV_HUGEPAGE` DDR4 expert preload (`MemAvailable 42.73 -> 42.54 GiB`).
- **Head-to-head vs `strata-hy4 0.1.67`**:
  - **`c=1` decode (`temp=0.6`, 6 reps × 64 tok)**: **`8.49 tok/s`** median (`[8.48, 8.60, 8.34, 8.50, 8.59, 8.47]`), **+6.4%** over `strata-hy4` plain (`7.98 tok/s`); `strata-hy4` with `DFly2` reaches `9.34 tok/s` (`c=1` only).
  - **`c=4` / `c=8` concurrent decode**: **`11.54 tok/s`** (`c=4`, per-stream `[3.11, 3.03, 3.20, 3.23]`, **+35.9%** over `c=1`) and **`14.10 tok/s`** (`c=8`, per-stream `[1.88, 1.94, 1.90, 1.92, 1.97, 1.97, 2.04, 2.04]`, **+66.1%** over `c=1` and **1.51×** `strata-hy4` single-slot `DFly2`), confirming cross-slot `MoePool` coalescing scales on DDR4.
  - **Prefill & TTFT**: `ttft_short = 1,393.6 ms` (`620.4 ms` on `c=8` run); `prefill_4096 = 19.1 tok/s` (`2,942` tokens in `154.0 s`) — expected current ceiling while `Hy4GpuRuntime::step_batch` runs GEMV-shaped per-step prefill vs `strata-hy4`'s streaming cuBLAS prefill (`272.1 tok/s`).
- **Quality, API & Prefix Cache**: `load`, `chat` (`stop`, `24` tok), `reasoning` (`432` reasoning / `43` content chars), `tools` (`lookup_secret` round-trip), `4K` needle (`3/3` at `2,889` tokens, `19.2` ppts, `5.34` dec), and `greedy_equivalence` (`554/554` chars = `1.0`) all `PASS` (`ok: true`, `flags: []`). Direct `POST /v1/messages` Anthropic SSE smoke returned `message_start` -> `thinking_delta` -> `message_stop`; radix prefix cache hit `272 / 294` tokens (`18.67 s -> 5.43 s`); final `/metrics` reported `ti_requests_total 33`, `ti_cached_tokens_total 880`, `ti_generation_tokens_total 2,125`, `ti_decode_steps_total 1,906`.
- **Thermals (closed-case)**: GPU `36 -> 54 °C` peak (`141.58 W`, `1,785 MHz`, `51 °C` post); Optane `nmem{0,1,3,4,5}` `53–69 °C` media / `56–75 °C` ctrl (zero alarms); DIMMs `60–70 °C` (`P0_MC0_DIM_CH_B` `70 °C`); `CPU_Temp` `69 °C`; `SYS_FAN_1/3` `800/1300 RPM`.

### 2.7 `tools/tiberius-infer` `ti-server` Phase 3b Hill-Climb (`L1+L2` vs `L1+L2+L3`, `Hy4-Flash SQ-128`)
- **Levers**:
  - **L1+L2 (B2 `ti-hy4-b2-*`)**: dynamic `libcublas.so.12` Tensor Core prefill (`--prefill-chunk 256`), pre-resolved 42-layer handles, fused `S_K` MLA kernels, persistent atomic `MoePool` with `_mm_prefetch`, and decode CUDA Graphs (`M in {1,2,4,8}`) with `--vram-experts-mib 11264` (`2,336` sequential experts, `18.62 GiB` engine VRAM / `19,266 MiB` `nvidia-smi`).
  - **L1+L2+L3 (B3 `ti-hy4-b3-*`)**: identical flags plus `--expert-profile /optane-pool/hy4-expert-profile.bin` (`TIEXPROF`, `5,636,352` profiled routings from B2), loading `2,196` globally ranked hot experts (`18.62 GiB` VRAM / `19,268 MiB` `nvidia-smi`).
- **Measured B2 (`L1+L2`, `11.16%` VRAM hit rate)**:
  - `c=1`: **`10.17 tok/s`** (`[10.08, 10.28, 9.89, 10.26, 10.56, 10.06]`, **+19.8%** vs Phase 6 `8.49`, beating `strata-hy4` both `7.98` plain and `9.34` `DFly2` without a drafter).
  - `c=4`: **`12.83 tok/s`** (`[3.31, 3.47, 3.47, 3.47]`); `c=8`: **`15.81 tok/s`** (`[2.04×3, 2.13×5]`).
  - `prefill_4096`: **`37.7 tok/s`** (`2,942` tok in `78.1 s`, **+97.4%** vs Phase 6 `19.1`); `ttft_short`: `970.2 ms` (`600.8 ms` on `c=8`).
  - `/metrics`: `628,915` VRAM hits / `5,007,437` CPU misses (`0.111582`), `cpu_moe=219.42 s`, `attn_router=138.46 s`, `gpu_moe=7.22 s`.
- **Measured B3 (`L1+L2+L3`, `60.92%` VRAM hit rate)**:
  - `c=1`: **`11.54 tok/s`** (`[12.01, 11.37, 11.57, 11.51, 11.34, 11.57]`, **+35.9%** vs Phase 6 `8.49`, **+44.6%** vs `strata-hy4` plain `7.98`, **+23.6%** vs `strata-hy4` `DFly2` `9.34`).
  - `c=4`: **`14.61 tok/s`** (`[3.77, 3.96, 3.96, 3.96]`, **+26.6%** vs Phase 6); `c=8`: **`17.82 tok/s`** (`[2.30×3, 2.40×5]`, **1.91×** `strata-hy4` `DFly2`).
  - `prefill_4096`: **`56.4 tok/s`** (`2,942` tok in `52.2 s`, **2.95×** Phase 6 `19.1`); `ttft_short`: `852.2 ms` (`525.2 ms` on `c=8`).
  - `/metrics` & gates: `3,446,602` VRAM hits / `2,211,398` CPU misses (**`0.609156` = `60.92%`**, **5.46×** B2), shifting `cpu_moe` `219.42 -> 150.83 s` and `gpu_moe` `7.22 -> 25.09 s`; `load`/`chat`/`reasoning`/`tools`/`4K` needle (`3/3` at `56.9` ppts, `6.88` dec)/`greedy` (`1.0`, `554/554` chars)/Anthropic SSE PASS; warm radix `272/294` tok (`7.47 -> 2.24 s`).
  - **Thermals (closed-case)**: GPU `37 -> 58 °C` peak (`164.12 W`, `1,860–1,875 MHz`); Optane `62–70 °C` media / `65–75 °C` ctrl (zero alarms); DIMMs `62–70 °C` (`P0_MC0_DIM_CH_B` `70 °C`); `CPU_Temp` `70 °C`; `SYS_FAN_1/3` `800/1300 RPM`; `MemAvailable 42.70 -> 42.59 GiB`.

### 2.8 `tools/tiberius-infer` `ti-server` Phase 3c (`L4` `attn_router` vs `L4+L5` `DFly2`, `Hy4-Flash SQ-128`)
- **Measured Phase 8 B2 (`L4` `--draft off`, `--vram-experts-mib 11264` = `2,196` hot experts, `18.62 GiB` VRAM / `19,274 MiB` `nvidia-smi`)**:
  - **Prefill & TTFT breakthrough**: `4K` prefill (`2,942` tok) jumped to **`187.0 tok/s`** (`15.73 s`, **3.32×** Phase 7 `56.4` and **9.79×** Phase 6 `19.1`), and `32K` prefill (`22,547` tok) measured **`168.9 tok/s`** (`133.50 s`), via `cublasGemmStridedBatchedEx` Tensor Core attention (`M >= 16`) + `k_gather_rows_f32`; `ttft_short = 657.7 ms` (`419.8–424.5 ms` warm).
  - **Throughput**: `c=1 = 11.27 tok/s` (`[11.70, 11.30, 11.20, 11.23, 11.14, 11.41]`), **`c=4 = 15.07 tok/s`** (`[3.86, 4.00×3]`), **`c=8 = 18.37 tok/s`** (`[2.35×2, 2.42, 2.35, 2.42×4]`, **1.97×** `strata-hy4` `DFly2`).
  - **Phase timers (`/metrics`, pre-32K check)**: `attn_router` dropped **`136.12 -> 57.71 s` (`2.36×` faster)** and `gpu_moe` dropped **`25.09 -> 12.66 s` (`1.98×` faster)**; overall B2 VRAM expert hit rate reached `69.99%` across `36` requests (`59.92%` pre-32K).
  - **Gates & Thermals**: `load`/`chat`/`reasoning`/`tools`/`4K` needle (`3/3`, `193.4` ppts, `10.69` dec)/`greedy` (`1.0`, `582/582` chars)/Anthropic SSE/radix (`272/294`, `5.03 -> 1.90 s`) all PASS; GPU `35 -> 57 °C` (`176.53 W`), Optane `54–68 °C` media / `58–74 °C` ctrl (`ok`), DIMMs `57–65 °C`, `CPU_Temp 65 °C`.
- **Measured Phase 8 B3 (`L4+L5` `--draft dfly2 --dfly-conf 0.30 --vram-experts-mib 10752` = `2,094` hot experts, `18.54 GiB` VRAM / `19,202 MiB` `nvidia-smi`)**:
  - **Speculative verify & bypass**: `c=1 = 11.13 tok/s` (`[11.50, 11.16, 11.11, 11.09, 10.90, 11.37]`), `c=4 = 14.84 tok/s` (`[3.81, 3.94×3]`), `c=8 = 18.18 tok/s` (`[2.31, 2.39×7]`, auto-bypass active at `slots > 1`), `4K` prefill `181.7 tok/s` (`16.19 s`), `ttft_short = 675.6 ms` (`427.5 ms` warm).
  - **`/metrics` & `DFly2` acceptance**: `ti_spec_draft_tokens_total = 1,606`, `ti_spec_accepted_tokens_total = 559`, `ti_spec_verify_steps_total = 298` (**`34.81%` accept rate**, `~2.88` tokens/verify step); `ti_vram_expert_hit_ratio = 0.558443` (`2,094` hot experts after reserving `424 MiB` VRAM for DFly2 weights); `attn_router = 49.73 s`, `cpu_moe = 164.17 s` (verify-batch union experts offset speculative token savings at `c=1`).
  - **Gates & Thermals**: `load`/`chat`/`reasoning`/`tools`/`4K` needle (`3/3`, `188.3` ppts, `7.23` dec)/`greedy` (`1.0`, `554/554` chars)/Anthropic SSE/radix (`272/294`, `5.75 -> 2.55 s`) all PASS; GPU `41 -> 58 °C` (`167.29 W`), Optane `64–73 °C` media / `68–78 °C` ctrl (`ok`, zero alarms), DIMMs `63–73 °C`, `CPU_Temp 73 °C`, `SYS_FAN_1/3` `800/1300 RPM`, `MemAvailable 42.74 -> 42.53 GiB`.

### 2.9 `tools/tiberius-infer` `ti-server` Phase 3d (`L6+L7` `vcache` vs `L6+L7+L8` `SpecInfer DFly2`)
- **Measured Phase 9 B2 (`L6+L7` `--draft off --vram-experts-mib 13312 --vcache-frac 0.35 --moe-act hi`, `2,379` experts / `772` `vcache` slots, `20,778 MiB` `nvidia-smi`)**:
  - **Adaptive `vcache` + Dual-Stream Overlap + `L6`**: `c=1 = 12.04 tok/s` (`[11.96, 11.95, 11.94, 12.34, 12.19, 12.11]`, **+50.9%** vs `strata-hy4` plain), **`c=4 = 16.95 tok/s`** (`[4.39×3, 4.51]`), **`c=8 = 19.33 tok/s`** (`[2.46×2, 2.53×6]`, **2.07×** `strata-hy4` `DFly2`), **`4K` prefill = `205.3 tok/s`** (`14.33 s`), **`32K` prefill = `222.5 tok/s`** (`101.33 s`, **+31.7%** vs Phase 8 `168.9`).
  - **`/metrics` & Gates**: **`ti_vram_expert_hit_ratio = 0.726108` (`72.61%`)**, `ti_vcache_promotes_total = 6,917`; `cpu_moe = 206.63 s`, `gpu_moe = 107.01 s`, `attn_router = 81.32 s`; `load`/`chat`/`reasoning`/`tools`/`4K` needle (`3/3`, `242.5` ppts, `10.95` dec)/Anthropic SSE/radix (`272/294`, `4.27 -> 1.76 s`) PASS; `greedy_equivalence = 0.4068` (`vcache` swaps between runs); GPU `33 -> 58 °C` (`203.97 W`), Optane `57–69 °C` media / `59–74 °C` ctrl (`ok`), DIMMs `60–69 °C`.
- **Measured Phase 9 B3 (`L6+L7+L8` `--draft dfly2 --dfly-max-k 3 --dfly-conf 0.30 --vram-experts-mib 12800 --vcache-frac 0.35 --moe-act hi`, `2,299` experts / `747` `vcache` slots, `20,796 MiB` `nvidia-smi`)**:
  - **`SpecInfer` + Top-256 `DFly2` Shortlist**: **`c=1 = 13.36 tok/s`** (`[13.66, 13.06, 12.59, 14.43, 12.06, 14.50]`, **+20.0%** vs Phase 8 DFly2 `11.13`, **+43.0%** vs `strata-hy4` `DFly2` `9.34`, **+67.4%** vs `strata-hy4` plain `7.98`), `c=4 = 15.51 tok/s` (`[3.99×2, 4.12×2]`), `c=8` bypass `18.83 tok/s` (`[2.43×5, 2.48×3]`), `4K` prefill `201.0 tok/s` (`14.64 s`), `ttft_short = 596.3 ms` (`400.8 ms` warm).
  - **`/metrics` & Gates**: **`ti_spec_accept_rate = 0.552360` (`55.24%`**, `749 / 1,356` across `483` verify steps, vs Phase 8 `34.81%`), cutting total decode steps **`1,528 -> 663` (`2.30×`)** and `cpu_moe` **`206.63 -> 140.62 s`** (`attn_router = 41.22 s`, `gpu_moe = 51.14 s`); `ti_vram_expert_hit_ratio = 0.552617`, `ti_vcache_promotes_total = 5,665`; `load`/`chat`/`reasoning`/`tools`/`4K` needle (`3/3`, `224.2` ppts, `9.89` dec)/`greedy` (`1.0`, `582/582` chars)/Anthropic SSE/radix (`272/294`, `4.45 -> 1.91 s`) all PASS; GPU `40 -> 57 °C` (`159.52 W`), Optane `65–71 °C` media / `68–77 °C` ctrl (`ok`), DIMMs `63–71 °C`, `CPU_Temp 72 °C`, `MemAvailable 42.69 -> 42.46 GiB`.

## 3. Next Recommendations `[D]`

1. **Completed (`22e7b9c`)**: `Qwen3.8-Flash-Next GSQ-RCO IQ3_S` + `DFlash2` (`--spec 6 --draft-conf 0.8`) is now the `tiberius` daily driver (`72.66 tok/s` `c=1`, `2,025.3 tok/s` `32K` prefill, `3/3` needles to `61K`).
2. **For `parallel=4` on 22 GiB VRAM**: reduce per-slot `--max-context` from `262144` to `65536` or `131072` so all 4 slots fit without clamping to 3 slots and more VRAM remains for hot experts.
3. **For `Hy4-Flash` (`tools/tiberius-infer`)**: Phase 3d (`L6+L7+L8`) achieves **`13.36 tok/s` `c=1`** (`DFly2` SpecInfer `55.24%` accept, **+43.0%** vs `strata-hy4` `DFly2`), **`19.33 tok/s` `c=8`** (**2.07×** `strata-hy4` `DFly2`), and **`222.5 tok/s` `32K` prefill**; next wins are overlapping CPU `attn_router` (`~41–81 s`) with `cpu_moe` (`~141 s`) across split micro-batches and fusing multi-slot `DFly2` speculative verification (`c=4`).

### 2.10 `tools/tiberius-infer` Phase 3e: `L9a–L9d`, `SQ-128` & `SQ-96` Squeeze, and Clean Nix Qualification `[M]`
- **`L9a–L9d` (`21e2686`) + Rejected `L10` (`1809ac7`)**: `ATTN_SUBCHUNK=256`, `MAX_PREFILL_CHUNK=2048`, `--prefill-cpu-frac 0.75`, `d_swa_stage`, and Phase B continuous prefill packing more than doubled `4K`/`32K` prefill to **`517.8` / `452.3 tok/s` (`off`)** and lifted `c8` to **`25.29 tok/s`**; `L10` CUDA decode/DFly2 graphs measured neutral/negative in interleaved A/B (`-0.42%/-2.64%` `off`, `0.00%/+0.87%` `dfly2`) and were reverted.
- **Confirmed `SQ-128` A/B Bests (`ee2fd96`, vs `L9d`)**: `best-sq128-off` (`14.27 / 21.08 / 25.21`, `+0.52%` `c8`, `0` regressions) and `best-sq128-dfly2` (`14.68 / 20.95 / 25.11`, `+2.69%` `c1`, `+3.05%` `c4`, `+0.80%` `c8`, `0` regressions).
- **Confirmed `SQ-96` A/B Bests (`b37a34e`, `/optane-pool/hy4-sq96-expert-profile.bin`)**: `best-sq96-off` (`16.08 / 26.00 / 30.06`, `+4.08%` `c4`, `+1.14%` `c8`, `32K 456.4 tok/s`) and `best-sq96-dfly2` (`17.26 / 25.20 / 29.86`, `+4.54%` `c1`, `+1.37%` `c4`, `+1.93%` `c8`, `63.17%` accept).
- **Clean Nix Build Qualification (`pkgs.tiberius-infer`, zero runtime `nvcc`, `sustained_30s: true`, `1024` tokens, `32K 3/3` needles, `ok=True, flags=[]`)**:
  - `nvcc`-free `ti-hy4-parity` on `SQ-128`: **`8/8`** greedy match.
  - `qual-nix-sq128-off`: `14.41` (`sust 14.63`) / `21.08` / `25.04`, `4K 518.9` / `32K 451.3`, `21,152 MiB` VRAM, `139.22 GiB` SysRAM, Optane `71.0 °C` (`ok`).
  - `qual-nix-sq128-dfly2`: `14.65` (`sust 13.09`) / `20.17` / `24.80`, `4K 512.4` / `32K 444.5`, `52.22%` acc, `21,164 MiB` VRAM, `134.18 GiB` SysRAM, Optane `74.0 °C` (`ok`).
  - `qual-nix-sq96-off`: `16.04` (`sust 15.98`) / `25.71` / **`30.15`**, `4K 520.2` / `32K 456.3`, `21,110 MiB` VRAM, `108.89 GiB` SysRAM, Optane `74.0 °C` (`ok`).
  - `qual-nix-sq96-dfly2`: **`17.19`** (`sust 15.05`) / `24.80` / `29.53`, `4K 519.9` / `32K 455.4`, `54.67%` acc, `21,124 MiB` VRAM, `102.22 GiB` SysRAM, Optane `74.0 °C` (`ok`).
