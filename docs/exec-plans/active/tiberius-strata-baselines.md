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
| `hy4-sq128-c1-0167` | `strata-hy4 0.1.67` / `Hy4-Flash SQ-128` + `Engram-Q8` (`DFly2`, `--kv q8`) | 100% RAM+VRAM (`1,808` VRAM, `98.39 GB` RAM, `0` SSD) | `9.34 tok/s` | — (`p=1`) | `860.9 ms` | `272.1 tok/s` (`2,942` tok) | `395.1 tok/s` (`22,547` tok) | `3/3` / `3/3` (`9.71` / `9.33` dec) | `PASS` / `PASS` / `PASS` / `PASS` |

\* `qwen38-ud-iq2xs-ram-0169` ran before the `bench.py` `chat`-gate `max_tokens` bump (`32 -> 256`), so default-ON thinking hit `finish_reason="length"` at `32` tokens; all subsequent runs used `max_tokens=256` and passed `chat`.
All five runs used `temperature=0.6` for decode panels (`c1_all` below) and flagged `GATE_GREEDY_DIVERGED` on repeat `temperature=0.0, seed=42` checks (`0.22–0.23` match on `Qwen3.8` speculative runs; `0.80` on `Hy4-Flash SQ-128`), expected under adaptive expert routing and `M=1` vs `M=k` speculative verification numerics.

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

## 3. Next Recommendations `[D]`

1. **Completed (`22e7b9c`)**: `Qwen3.8-Flash-Next GSQ-RCO IQ3_S` + `DFlash2` (`--spec 6 --draft-conf 0.8`) is now the `tiberius` daily driver (`72.66 tok/s` `c=1`, `2,025.3 tok/s` `32K` prefill, `3/3` needles to `61K`).
2. **For `parallel=4` on 22 GiB VRAM**: reduce per-slot `--max-context` from `262144` to `65536` or `131072` so all 4 slots fit without clamping to 3 slots and more VRAM remains for hot experts.
3. **For `Hy4-Flash`**: `strata-hy4 0.1.67` hits both the Cascade Lake VBMI lock-out (`9.34 tok/s` `c=1` vs `29–47 tok/s` theoretical 5-ch DDR4 ceiling) and single-slot serving; `tools/tiberius-infer` directly targets both bottlenecks (`AVX-512 BW+VNNI` without VBMI + cross-slot MoE coalescing), validated against `/optane-pool/hy4-oracle/manifest.json`.
