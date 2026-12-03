# Tiberius-Infer Performance Frontier

Generated from [`FRONTIER.jsonl`](FRONTIER.jsonl) via `./scripts/frontier.py render`.
Monotonic non-regression is enforced by `./scripts/frontier.py check` across all `baseline` and `accepted` entries per track.

## Reward Functions

- **Hy4-Flash (`hy4-*`)**: `score = 0.45*c1 + 0.25*c4 + 0.15*c8 + 0.15*(0.5*(p4k/20) + 0.5*(p32k/20))`
- **DeepSeek-V4.1-Flash (`dsv41-*`)**: `score = 0.50*c1 + 0.30*c4 + 0.20*(0.5*(p4k/20) + 0.5*(p32k/20))`
- **Hard Watchdog Caps** (`accepted` runs): `peak_vram_mib <= 21504 MiB`, `peak_sys_ram_gib <= 145.0 GiB`, `optane_max_media_c < 78 C`, `gates_ok == true`.

## Current Frontier Summary

| Track | Best Run | Commit | Score | % Ceiling | c=1 (tok/s) | c=4 agg | c=8 agg | 4K prefill | 32K prefill | VRAM (MiB) | SysRAM (GiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hy4-sq128-off` | `cand-w6c4-sq128-off` | `e02cab3` | **28.420** | 66.4% | 23.14 | 28.51 | 33.93 | 793.0 | 750.9 | 21360 | 111.04 |
| `hy4-sq128-dfly2` | `cand-w6c4-sq128-dfly2` | `e02cab3` | **28.820** | 67.4% | 24.90 | 26.85 | 34.23 | 788.0 | 750.1 | 21410 | 111.27 |
| `hy4-sq96-off` | `cand-w6c4-sq96-off` | `e02cab3` | **37.215** | 68.2% | 29.89 | 41.07 | 49.63 | 855.7 | 758.4 | 21320 | 90.55 |
| `hy4-sq96-dfly2` | `cand-w6c4-sq96-dfly2` | `e02cab3` | **37.966** | 69.6% | 32.50 | 40.07 | 48.58 | 851.5 | 758.3 | 21348 | 91.35 |
| `dsv41-iq2xxs` | `cand-w2r3-dsv41-full` | `f57f6e6` | **48.846** | 89.6% | 42.02 | 66.42 | 80.57 | 767.7 | 814.2 | 20750 | 26.91 |
| `dsv41-http-off` | `cand-w7c3-off` | `43075d1` | **31.279** | 57.4% | 26.80 | 32.12 | - | 803.0 | 845.5 | 20752 | 24.22 |
| `dsv41-http-hybrid` | `cand-w7c3-hyb` | `43075d1` | **21.452** | 64.0% | 26.63 | - | - | 790.9 | 836.4 | 20838 | 24.25 |

## Track History

### `hy4-sq128-off` — Hy4-Flash SQ-128 (draft=off)
Physical ceiling score: **42.785** (c1=36.3, c4/c8=45.5, prefill=1100 tok/s (RTX 2080 Ti + 5-ch DDR4))

| # | Date | Run | Commit | Status | Score | Delta | c=1 | c=4 | c=8 | 4K | 32K | Gates | Notes |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 2026-11-26 | `strata-hy4-plain` | `baseline` | `baseline` | 3.591 | base | 7.98 | - | - | - | - | PASS | Upstream strata-hy4 reference binary (no batching) |
| 2 | 2026-11-27 | `phase3-baseline` | `79f55c3` | `accepted` | 8.892 | +5.301 | 8.49 | 11.54 | 14.10 | 19.1 | - | PASS | Phase 3 initial ti-server + AVX-512 + sm_75 baseline |
| 3 | 2026-11-27 | `phase3b-b2-l1l2` | `5b6ec91` | `accepted` | 10.297 | +1.405 | 10.17 | 12.83 | 15.81 | 37.7 | - | PASS | L1+L2 dynamic GPU expert cache + AVX-512 dispatch |
| 4 | 2026-11-27 | `phase3b-b3-l1l2l3` | `5b6ec91` | `accepted` | 11.730 | +1.433 | 11.54 | 14.61 | 17.82 | 56.4 | - | PASS | L1+L2+L3 W-TinyLFU expert residency + CPU/GPU overlap |
| 5 | 2026-11-27 | `phase3c-b2-l4` | `c1901c1` | `accepted` | 12.929 | +1.199 | 11.27 | 15.07 | 18.37 | 187.0 | 168.9 | PASS | L4 chunked cuBLAS Tensor Core prefill (+231% 4K prefill) |
| 6 | 2026-11-27 | `phase3d-b2-l6l7` | `6501758` | `accepted` | 14.159 | +1.230 | 12.04 | 16.95 | 19.33 | 205.3 | 222.5 | PASS | L6+L7 full GPU dense trunk + expanded VRAM expert pool |
| 7 | 2026-11-27 | `l9d2-off` | `21e2686` | `accepted` | 19.034 | +4.875 | 14.34 | 20.60 | 25.29 | 517.8 | 452.3 | PASS | L9d2 fused GPU trunk + PCIe prefill pipelining |
| 8 | 2026-11-28 | `qual-nix-sq128-off` | `7a870a9` | `accepted` | 19.149 | +0.115 | 14.41 | 21.08 | 25.04 | 518.9 | 451.3 | PASS | Clean Nix build; all 6 gates + 32K 3/3 needles + exact greedy repeat PASS |
| 9 | 2026-12-01 | `cand-p3r2-sq128-off` | `aec5280` | `accepted` | 20.974 | +1.825 | 15.64 | 21.84 | 26.21 | 646.4 | 565.4 | PASS | Phase 3 Hy4 R2 SQ-128 draft=off (+9.5% vs 19.149); 1031 vcache slots (74.3% hit), 4K needle 763.9 / 32K needle 613.8; all 6 gates + 3/3 4K/32K needles + radix + tools PASS |
| 10 | 2026-12-01 | `cand-w2r3-sq128-off` | `f57f6e6` | `accepted` | 21.434 | +0.460 | 16.31 | 22.28 | 26.88 | 623.5 | 574.6 | PASS | Wave-2 Hy4 R3 SQ-128 draft=off (+2.2% vs 20.974); c1=16.31 (+4.3%), c8=26.88, 32K=574.6 (needle 617.8), 67.7% vcache hit; all 6 gates + 3/3 needles + radix + tools PASS |
| 11 | 2026-12-01 | `cand-w3c3b-sq128-off` | `49f2b57` | `accepted` | 22.835 | +1.401 | 16.27 | 22.46 | 27.21 | 803.9 | 747.3 | PASS | Wave-3 Hy4 Round 3b SQ-128 draft=off (+6.5% vs 21.434); closes H3 (4K=803.9 needle 860.0 >= 750, 32K=747.3 needle 748.0 >= 650); FastMoePool + 97.8 GiB Node-0 2M THP + startup 16.75s (-35%) + 73.9% vcache hit; all 6 gates + 3/3 needles + radix + tools PASS |
| 12 | 2026-12-02 | `cand-c3-sq128-off` | `0708bc6` | `accepted` | 26.019 | +3.184 | 20.72 | 25.06 | 30.17 | 816.2 | 758.4 | PASS | Wave-4 Hy4 C3 SQ-128 draft=off (+13.9% vs Wave-3, 60.8% ceiling); c1=20.72 (+27.4%), c8=30.17, 4K=816.2, 32K=758.4, 73.9% vcache hit, Optane 72C; 4/4 GPU parity (cos=0.980283 on 13312 MiB) + all 6 gates + tools + 3/3 needles PASS |
| 13 | 2026-12-02 | `cand-w5c7-sq128-off` | `a34a468` | `accepted` | 27.511 | +1.492 | 22.07 | 27.76 | 32.35 | 791.5 | 751.7 | PASS | Wave-5 Hy4 C7 SQ-128 draft=off (+5.67% / +1.476 vs interleaved 2bc1e21 mid=26.035, drift=0.80%; 64.30% ceiling); c1=22.07 (+6.6%), c4=27.76 (+9.9%), c8=32.35 (+7.5%), 4K=791.5 (-2.85% inside <=3%!), 32K=751.7 (-0.58%); 4/4 exact 8/8 GPU parity (cos=0.9891), 6/6 gates + greedy 1.0 PASS |
| 14 | 2026-12-02 | `cand-w6c4-sq128-off` | `e02cab3` | `accepted` | 28.420 | +0.909 | 23.14 | 28.51 | 33.93 | 793.0 | 750.9 | PASS | Wave-6 Hy4 C4 SQ-128 draft=off formal A->C4->B ACCEPTED (ab: accepted=true, regressions=[]; 66.43% ceiling closing H5 >= 27.8!, +0.909 over Wave-5); c1=23.14 (+4.56%), c4=28.51, c8=33.93, 4K=793.0 (+0.3%), 32K=750.9; 245/245 0-spill kernels, 4/4 exact 8/8 parity, 6/6 gates PASS |

### `hy4-sq128-dfly2` — Hy4-Flash SQ-128 (dfly2 spec)
Physical ceiling score: **42.785** (c1=36.3, c4/c8=45.5, prefill=1100 tok/s (base ceiling; spec lifts c1))

| # | Date | Run | Commit | Status | Score | Delta | c=1 | c=4 | c=8 | 4K | 32K | Gates | Notes |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 2026-11-26 | `strata-hy4-dfly2` | `baseline` | `baseline` | 4.203 | base | 9.34 | - | - | - | - | PASS | Upstream strata-hy4 reference binary with dragonfly-2 |
| 2 | 2026-11-27 | `phase3c-b3-l4l5` | `c1901c1` | `accepted` | 12.127 | +7.924 | 11.13 | 14.84 | 18.18 | 181.7 | - | PASS | L4+L5 chunked prefill + initial dfly2 speculative decode |
| 3 | 2026-11-27 | `phase3d-b3-l6l7l8` | `6501758` | `accepted` | 13.468 | +1.341 | 13.36 | 15.51 | 18.83 | 201.0 | - | PASS | L6+L7+L8 multi-step dfly2 verification |
| 4 | 2026-11-27 | `l9d2-dfly2` | `21e2686` | `accepted` | 18.914 | +5.446 | 14.29 | 20.42 | 25.00 | 516.9 | 450.7 | PASS | L9d2 fused GPU trunk + dfly2 spec |
| 5 | 2026-11-28 | `qual-nix-sq128-dfly2` | `7a870a9` | `accepted` | 18.943 | +0.029 | 14.65 | 20.17 | 24.80 | 512.4 | 444.5 | PASS | Clean Nix build; all 6 gates + exact greedy repeat PASS |
| 6 | 2026-12-01 | `cand-p3r2-sq128-dfly2` | `aec5280` | `accepted` | 20.845 | +1.902 | 15.44 | 21.97 | 26.21 | 636.4 | 556.5 | PASS | Phase 3 Hy4 R2 SQ-128 dfly2 (+10.0% vs 18.943); c1=15.44 tok/s, 54.6% spec accept, 1123 vcache slots (72.9% hit), 4K needle 758.9 / 32K needle 611.0; all 6 gates + 3/3 needles + radix + tools PASS |
| 7 | 2026-12-01 | `cand-w2r3-sq128-dfly2` | `f57f6e6` | `accepted` | 21.568 | +0.723 | 16.54 | 22.54 | 27.31 | 609.3 | 562.2 | PASS | Wave-2 Hy4 R3 SQ-128 dfly2 (+3.5% vs 20.845); closes H4 (c1=16.54 >= 16.5, 55.6% spec accept), c8=27.31, 4K needle 683.7 / 32K needle 586.5; all 6 gates + 3/3 needles + radix + tools PASS |
| 8 | 2026-12-01 | `cand-w3c3b-sq128-dfly2` | `49f2b57` | `accepted` | 23.067 | +1.499 | 16.75 | 22.46 | 27.35 | 802.7 | 747.2 | PASS | Wave-3 Hy4 Round 3b SQ-128 dfly2 (+7.0% vs 21.568); closes H3 (4K=802.7 needle 853.2, 32K=747.2 needle 744.1); c1=16.75, c8=27.35, 54.2% spec accept, 71.4% vcache hit, 97.9 GiB Node-0 2M THP, startup 16.81s (-35%); all 6 gates + 3/3 needles + radix + tools PASS |
| 9 | 2026-12-02 | `cand-c3-sq128-dfly2` | `0708bc6` | `accepted` | 25.968 | +2.901 | 20.86 | 25.11 | 29.38 | 814.9 | 757.4 | PASS | Wave-4 Hy4 C3 SQ-128 dfly2 (+12.6% vs Wave-3, 60.7% ceiling); c1=20.86 (+24.5%), 61.5% spec accept, 4K=814.9, 32K=757.4, 72.1% vcache hit, Optane 72C; all 6 gates + tools + 3/3 needles PASS |
| 10 | 2026-12-02 | `cand-w5c7-sq128-dfly2` | `a34a468` | `accepted` | 28.490 | +2.522 | 24.45 | 27.42 | 32.42 | 788.1 | 750.4 | PASS | Wave-5 Hy4 C7 SQ-128 dfly2 (+9.60% / +2.495 vs interleaved 2bc1e21 mid=25.995, drift=0.04%; 66.59% ceiling clearing H5 >= 27.8!); c1=24.45 (+17.5%), c4=27.42 (+8.6%), c8=32.42 (+9.5%), 32K=750.4 (-0.64%), post-c8 cold 4K=788.1 (-3.07%); 4/4 exact 8/8 GPU parity (cos=0.9762), 6/6 gates PASS |
| 11 | 2026-12-02 | `cand-w6c4-sq128-dfly2` | `e02cab3` | `accepted` | 28.820 | +0.330 | 24.90 | 26.85 | 34.23 | 788.0 | 750.1 | PASS | Wave-6 Hy4 C4 SQ-128 dfly2 formal A->C4->B ACCEPTED (ab: accepted=true, regressions=[]; 67.36% ceiling closing H5 >= 27.8!); c1=24.90 (+1.41%), c4=26.85, c8=34.23, 4K=788.0 (+0.3%), 32K=750.1; 245/245 0-spill kernels, 4/4 exact 8/8 parity, 6/6 gates PASS |

### `hy4-sq96-off` — Hy4-Flash SQ-96 (draft=off)
Physical ceiling score: **54.585** (c1=47.1, c4/c8=59.1, prefill=1300 tok/s (RTX 2080 Ti + 5-ch DDR4))

| # | Date | Run | Commit | Status | Score | Delta | c=1 | c=4 | c=8 | 4K | 32K | Gates | Notes |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 2026-11-28 | `sq96-c0-off` | `b37a34e` | `baseline` | 21.559 | base | 16.18 | 25.05 | 29.86 | 518.0 | 425.0 | PASS | SQ-96 initial qualification baseline (draft=off) |
| 2 | 2026-11-28 | `best-sq96-off-tools-fail` | `b37a34e` | `rejected` | 21.814 | +0.255 | 16.07 | 25.65 | 30.06 | 519.8 | 456.4 | FAIL | Rejected: GATE_TOOLS_FAIL before tool-call parser normalization |
| 3 | 2026-11-28 | `qual-nix-sq96-off` | `7a870a9` | `accepted` | 21.830 | +0.271 | 16.04 | 25.71 | 30.15 | 520.2 | 456.3 | PASS | Clean Nix build; 1338 vcache slots; all 6 gates PASS |
| 4 | 2026-11-30 | `qual-p2-sq96-off` | `abfb0ae` | `accepted` | 22.950 | +1.120 | 17.21 | 26.50 | 30.93 | 553.7 | 497.3 | PASS | Phase 2 live qual on infer-tuned (NVML 8000/+150, bounded actor, E2E telemetry); +5.1% vs qual-nix-sq96-off; all 6 gates + 3/3 4K/32K needles + greedy 1.0 PASS |
| 5 | 2026-12-01 | `cand-p3r2-sq96-off` | `aec5280` | `accepted` | 24.814 | +1.864 | 18.12 | 27.69 | 32.70 | 688.2 | 600.4 | PASS | Phase 3 Hy4 R2 formal A->Cand->B ACCEPTED (+8.0% score, +5.1% c1 vs CTL A/B, 0 regressions); hoisted Part-A dequant, 1597 size-class vcache slots (63.7% hit), m=1..8+part_c CUDA graphs; 4K needle 785.8 / 32K needle 632.0; all gates + greedy 1.0 PASS |
| 6 | 2026-12-01 | `cand-w2r3-sq96-off` | `f57f6e6` | `accepted` | 26.339 | +1.525 | 19.17 | 29.39 | 35.55 | 706.1 | 636.0 | PASS | Wave-2 Hy4 R3 formal A->Cand->B ACCEPTED (+6.1% vs 24.814, +6.03% c1 vs CTL A/B, 0 regressions); closes H2 (26.339 >= 25.0, c1=19.17, c8=35.55); log-capped prefill vcache + 1-pass Q8_1 linear_gate/o_proj + hi q_b; 4K needle 799.0 / 32K needle 692.5; all 6 gates + tools + greedy 1.0 PASS |
| 7 | 2026-12-01 | `cand-w3c3b-sq96-off` | `49f2b57` | `accepted` | 27.216 | +0.877 | 19.00 | 29.73 | 35.05 | 842.6 | 751.1 | PASS | Wave-3 Hy4 Round 3b SQ-96 draft=off (+3.3% vs 26.339); closes H3 (4K=842.6 needle 890.4 >= 750, 32K=751.1 needle 753.2 >= 650); FastMoePool + 100% Node-0 MPOL_BIND 2M THP + startup 13.65s (-38%) + 62.8% vcache hit; all 6 gates + tools + greedy 1.0 PASS |
| 8 | 2026-12-02 | `cand-c3-sq96-off` | `0708bc6` | `accepted` | 33.008 | +5.792 | 26.80 | 34.78 | 40.57 | 881.5 | 763.1 | PASS | Wave-4 Hy4 C3 SQ-96 draft=off formal A->Cand->B ACCEPTED (5/5 metrics: c1 +40.68%, c4 +18.40%, c8 +13.86%, 4K +3.98%, 32K +1.31%, 0 regressions; 60.5% ceiling, +21.3% vs Wave-3); 0-spill packed Q8_1 sm75_sk_gemv + 4-launch batched GPU MoE + IEEE expf_poly_cpu + cross-class vcache/hy4-expert-profile (81.5% hit) + 256-row FastMoePool; all 6 gates + tools + greedy 1.0 PASS |
| 9 | 2026-12-02 | `cand-w5c7-sq96-off` | `a34a468` | `accepted` | 35.339 | +2.331 | 27.82 | 39.30 | 46.39 | 852.8 | 756.8 | PASS | Wave-5 Hy4 C7 SQ-96 draft=off (+7.46% / +2.452 vs interleaved 2bc1e21 mid=32.887, drift=0.29%; 64.74% ceiling); c1=27.82 (+4.6%), c4=39.30 (+12.9%), c8=46.39 (+15.1%), 32K=756.8 (-0.62%), post-c8 cold 4K=852.8 (-3.45% static-slot trade-off); 2913 vcache slots (14592 MiB cap, VRAM=21314 MiB), 6/6 gates + greedy 1.0 PASS |
| 10 | 2026-12-02 | `cand-w6c4-sq96-off` | `e02cab3` | `accepted` | 37.215 | +1.876 | 29.89 | 41.07 | 49.63 | 855.7 | 758.4 | PASS | Wave-6 Hy4 C4 SQ-96 draft=off 2x formal A->C4->B confirmed (37.000 & 37.215, 68.18% ceiling closing H5 >= 35.5!, +1.876 over Wave-5); c1=29.89 (+6.94%), c4=41.07, c8=49.63, 4K=855.7, 32K=758.4, 0 throughput regressions; 245/245 0-spill kernels, 6/6 gates + greedy 1.0 PASS |

### `hy4-sq96-dfly2` — Hy4-Flash SQ-96 (dfly2 spec)
Physical ceiling score: **54.585** (c1=47.1, c4/c8=59.1, prefill=1300 tok/s (base ceiling; spec lifts c1))

| # | Date | Run | Commit | Status | Score | Delta | c=1 | c=4 | c=8 | 4K | 32K | Gates | Notes |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 2026-11-28 | `sq96-c0-dfly2` | `b37a34e` | `baseline` | 21.619 | base | 16.54 | 24.94 | 29.46 | 515.8 | 423.3 | PASS | SQ-96 initial dfly2 baseline |
| 2 | 2026-11-28 | `qual-nix-sq96-dfly2` | `7a870a9` | `accepted` | 22.022 | +0.403 | 17.19 | 24.80 | 29.53 | 519.9 | 455.4 | PASS | Clean Nix build; 1297 vcache slots; all 6 gates PASS |
| 3 | 2026-12-01 | `cand-p3r2-sq96-dfly2` | `aec5280` | `accepted` | 24.957 | +2.935 | 19.05 | 26.82 | 32.49 | 685.1 | 596.6 | PASS | Phase 3 Hy4 R2 SQ-96 dfly2 (+13.3% vs 22.022); c1=19.05 tok/s, 64.2% spec accept, 1549 vcache slots (62.9% hit), 4K needle 780.5 / 32K needle 629.6; all 6 gates + 3/3 needles + greedy 1.0 PASS |
| 4 | 2026-12-01 | `cand-w2r3-sq96-dfly2` | `f57f6e6` | `accepted` | 26.766 | +1.809 | 20.15 | 29.14 | 36.06 | 701.6 | 633.0 | PASS | Wave-2 Hy4 R3 SQ-96 dfly2 (+7.2% vs 24.957); first >20 tok/s Hy4-220B c1 (20.15), c8=36.06, 62.3% spec accept, 4K needle 800.1 / 32K needle 676.4; all 6 gates + 3/3 needles + tools + greedy 1.0 PASS |
| 5 | 2026-12-01 | `cand-w3c3b-sq96-dfly2-r2` | `49f2b57` | `accepted` | 28.022 | +1.256 | 21.18 | 28.86 | 35.19 | 845.5 | 753.8 | PASS | Wave-3 Hy4 Round 3b SQ-96 dfly2 (+4.7% vs 26.766); closes H3 (4K=845.5 needle 886.8, 32K=753.8 needle 754.2); new Hy4-220B c1 record 21.18 tok/s (60.7% spec accept), startup 13.78s (-38%), 60.8% vcache hit, 100% Node-0 2M THP; all 6 gates + tools + greedy 1.0 PASS |
| 6 | 2026-12-02 | `cand-c3-sq96-dfly2` | `0708bc6` | `accepted` | 34.028 | +6.006 | 29.13 | 34.98 | 40.06 | 880.7 | 763.4 | PASS | Wave-4 Hy4 C3 SQ-96 dfly2 formal A->Cand->B ACCEPTED (5/5 metrics: c1 +38.45% to 29.13 tok/s, c4 +19.73%, c8 +13.82%, 4K +4.03%, 32K +1.29%, 0 regressions; 62.3% ceiling, +21.4% vs Wave-3); single-graph dfly2 + j==1 conf gating (k=3, 67.0% spec accept) + 0-spill packed GEMV + 4-launch GPU MoE + 80.1% vcache hit; all 6 gates + tools + greedy 1.0 PASS |
| 7 | 2026-12-02 | `cand-w5c7-sq96-dfly2` | `a34a468` | `accepted` | 37.067 | +3.039 | 31.96 | 39.78 | 44.74 | 847.8 | 759.9 | PASS | Wave-5 Hy4 C7 SQ-96 dfly2 (+9.14% / +3.104 vs interleaved 2bc1e21 mid=33.964, drift=0.74%; 67.91% ceiling clearing H5 >= 35.5!); c1=31.96 (+10.6%), c4=39.78 (+12.9%), c8=44.74 (+12.0%), 32K=759.9 (-0.30%), post-c8 cold 4K=847.8 (-3.52% static-slot trade-off); -394 MiB host-staged embed_tokens, raw-count DDR4 knapsack, L1D-resident FastMoePool & hy4-sq96 profile; 6/6 gates PASS |
| 8 | 2026-12-02 | `cand-w6c4-sq96-dfly2` | `e02cab3` | `accepted` | 37.966 | +0.899 | 32.50 | 40.07 | 48.58 | 851.5 | 758.3 | PASS | Wave-6 Hy4 C4 SQ-96 dfly2 formal A->C4->B ACCEPTED (ab: accepted=true, regressions=[]; 69.55% ceiling closing H5 >= 35.5!); c1=32.50 (+2.36%), c4=40.07, c8=48.58, 4K=851.5, 32K=758.3; mc>=2 multi-row 0-spill SK GEMV + 0-spill k_hc_pre_dot_split/k_mla_vup_gate_sk + decode vprom overlap; 245/245 0-spill kernels, 18/18 self-test, 4/4 exact 8/8 parity, 6/6 gates + greedy 1.0 PASS |

### `dsv41-iq2xxs` — DeepSeek-V4.1-Flash IQ2_XXS (763B)
Physical ceiling score: **54.500** (c1=35.0, c4=70.0, prefill=1600 tok/s (RTX 2080 Ti + 5-ch DDR4 + Optane))

| # | Date | Run | Commit | Status | Score | Delta | c=1 | c=4 | c=8 | 4K | 32K | Gates | Notes |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 2026-11-28 | `tandem-iq2xxs-cold` | `a7d18d1` | `baseline` | 12.479 | base | 18.26 | - | - | 277.7 | 392.1 | PASS | Stage 1 tandem.cpp reference baseline (cold Optane -> DDR4 load) |
| 2 | 2026-11-28 | `tandem-iq2xxs-warm` | `a7d18d1` | `accepted` | 18.050 | +5.571 | 18.49 | 18.23 | - | 276.2 | 390.9 | PASS | Stage 1 tandem.cpp warm + np4 batched reference |
| 3 | 2026-11-28 | `ti-dsv41-stage2-r1` | `40d8891` | `accepted` | 26.294 | +8.244 | 23.40 | 33.60 | - | 468.1 | 434.6 | PASS | Stage 2 native Rust ti-dsv41 + sm_75 + zero-VBMI AVX-512 (138x faster startup) |
| 4 | 2026-11-28 | `ti-dsv41-vpgather-4way` | `2273529` | `accepted` | 28.209 | +1.915 | 24.83 | 36.59 | - | 500.5 | 462.9 | PASS | 4-way AVX-512 vpgatherdd IQ1_M/IQ2_XXS/IQ2_XS LUT decode |
| 5 | 2026-11-28 | `ti-dsv41-infer-tuned-gen133` | `fc271c5` | `accepted` | 30.726 | +2.517 | 29.94 | 36.62 | - | 494.4 | 459.6 | PASS | Regime A tuned ti-dsv41 + CUDA Graph + Q8_1 trunk + fused attn/MoE |
| 6 | 2026-11-29 | `ti-dsv41-r4-round2-gen134` | `6bdc4ee` | `accepted` | 35.834 | +5.108 | 29.59 | 54.23 | 64.03 | 494.4 | 459.6 | PASS | Regime B _R4 4-row interleaved CPU MoE + Round-2 sm_75 + global W-TinyLFU vcache + lossless suffix/dspark spec |
| 7 | 2026-12-01 | `cand-r4c-dsv41-full` | `aec5280` | `accepted` | 39.133 | +3.299 | 31.61 | 53.13 | 60.36 | 727.0 | 750.9 | PASS | Phase 3 R4c formal A->Cand->B ACCEPTED (+9.2% vs 35.834, 0 regressions); combines ti-dsv41-bench M-curve (M=1 warm 31.61, M=4 53.13, M=8 60.36) with live bench_dsv41 off-ms4 (4K=727.0, 32K=750.9, VRAM=20748 MiB, SysRAM=30.06 GiB, Optane=71C); live HTTP all-gates + greedy 1.0 + 3/3 needles PASS: off-ms4 c1=18.57 c4=21.49 (23.122), off-ms1 c1=17.96 sust=25.20 (16.327), suffix c1=18.62 spec=74.4% (16.675), hybrid 32K=717.9 spec=86.8% radix-fixed (9.595) |
| 8 | 2026-12-01 | `cand-w2r3-dsv41-full` | `f57f6e6` | `accepted` | 48.846 | +9.713 | 42.02 | 66.42 | 80.57 | 767.7 | 814.2 | PASS | Wave-2 DSv4.1 R3 formal A->Cand->B ACCEPTED (+24.8% vs 39.133, 89.6% ceiling, +9.27% 32K / +57.54% c1 vs CTL A/B, 0 regressions); closes D5 (48.846 >= 43.0); combines ti-dsv41-bench M-curve (M=1 warm 42.02, M=4 66.42, M=8 80.57) with live bench_dsv41 off-ms4 (4K=767.7, 32K=814.2, VRAM=20750 MiB, SysRAM=26.91 GiB, Optane=72C); live HTTP all-gates + greedy 1.0 + 3/3 needles PASS: off-ms4 c1=17.03 c4=21.68 (22.928), suffix c1=18.84 4K=776.0 32K=808.3 spec=69.8% (17.341), hybrid c1=13.45 4K=677.3 (+133.6%) 32K=802.8 spec=82.4% SysRAM=25.7 GiB (14.125) |

### `dsv41-http-off` — DeepSeek-V4.1-Flash IQ2_XXS Live HTTP (off-ms4)
Physical ceiling score: **54.500** (c1=35.0, c4=70.0, prefill=1600 tok/s (live HTTP off-ms4))

| # | Date | Run | Commit | Status | Score | Delta | c=1 | c=4 | c=8 | 4K | 32K | Gates | Notes |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 2026-12-02 | `ctla-c5-off` | `f0077dc` | `baseline` | 24.065 | base | 19.06 | 22.23 | - | 732.2 | 841.1 | PASS | Wave-3 control A baseline for live HTTP off-ms4 (0.62 GiB GGUF evicted under 16 GiB R4 arena) |
| 2 | 2026-12-02 | `cand-c5-off` | `0708bc6` | `accepted` | 27.127 | +3.062 | 22.65 | 25.24 | - | 803.1 | 842.8 | PASS | Wave-4 DSv4.1 C5 live HTTP off-ms4 formal A->Cand->B ACCEPTED (4/4 metrics: c1 +10.65%, c4 +12.83%, 4K +5.17%, 32K +0.28%, 0 regressions; 49.8% ceiling); 12288 MiB R4 cap eliminates GGUF eviction (0.00 GiB evicted, SysRAM 24.61 GiB), 0-spill MT=1..8 sm_75 GEMV + 4-row raw AVX-512 VNNI + auto-probed GATHER=1 + LPT moe.rs; 6/6 gates + greedy 1.0 + 3/3 needles PASS |
| 3 | 2026-12-02 | `cand-w5c6-off` | `a34a468` | `accepted` | 28.580 | +1.453 | 23.91 | 28.10 | - | 799.2 | 839.8 | PASS | Wave-5 DSv4.1 C6 live HTTP off-ms4 formal A->Cand->B ACCEPTED (accepted=true, regressions=[], +3.93% / +1.082 vs interleaved 2bc1e21 mid=27.498, +1.453 vs Wave-4; 52.44% ceiling); c1=23.91 (+1.74%), sust=30.01 (+5.39%), c4=28.10 (+11.33%), 4K=799.2 (+0.50%), 32K=839.8; exclusive VRAM-R4 recycling + 4096 MiB R4 prewarm + DownRowPlan 168-chunk + AVX-512 SwiGLU + batch-scaled vcache decay (+2.9pp hit); 0.00 GiB GGUF evicted, 6/6 gates + greedy 1.0 + 4/4 parity PASS |
| 4 | 2026-12-03 | `cand-w6c4-off` | `e02cab3` | `accepted` | 28.945 | +0.365 | 24.12 | 28.88 | - | 801.8 | 842.4 | PASS | Wave-6 DSv4.1 C4 live HTTP off-ms4 formal A->C4->B ACCEPTED (ab --metric c4_aggregate: accepted=true, regressions=[], +7.46% c4, +0.58 vs mean ctl 28.368, +0.365 over Wave-5; 53.11% ceiling); c1=24.12, sust=30.28, c4=28.88 (8.04x4), 4K=801.8, 32K=842.4; 3 new 0-spill M=2..5 2-row GPU GEMV kernels (143/143 0-spill), 0.00 GiB GGUF evicted, 6/6 gates + greedy 1.0 + 4/4 parity PASS |
| 5 | 2026-12-03 | `cand-w7c3-off` | `43075d1` | `accepted` | 31.279 | +2.334 | 26.80 | 32.12 | - | 803.0 | 845.5 | PASS | Wave-7 DSv4.1 C3 live HTTP off-ms4 formal A->C3->B ACCEPTED (6/6 ab metrics accepted=true, regressions=[], +8.84% / +2.540 vs interleaved 79b7de1 mid=28.740, +2.334 over Wave-6; 57.39% ceiling); c1=26.80 (+10.88%), sust=32.65, c4=32.12 (+14.73%, 9.09x4), 4K=803.0, 32K=845.5, ttft=581.8ms; cross-row/rg prefetch across all 21 AVX-512 IQ kernels + M==2 2-row raw_mt + Stage-2 DN_CHUNK=128 + next-expert L2 prefetch + MaybeUninit; 246/246 0-spill kernels, 0.00 GiB GGUF evicted, 6/6 gates + greedy 1.0 + 4/4 parity PASS |

### `dsv41-http-hybrid` — DeepSeek-V4.1-Flash IQ2_XXS Live HTTP (DSpark hybrid)
Physical ceiling score: **33.500** (c1=35.0, prefill=1600 tok/s (live HTTP base ceiling; DSpark spec lifts c1, c4=n/a))

| # | Date | Run | Commit | Status | Score | Delta | c=1 | c=4 | c=8 | 4K | 32K | Gates | Notes |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 2026-12-02 | `ctla-c5-hyb` | `f0077dc` | `baseline` | 18.591 | base | 21.01 | - | - | 785.7 | 831.5 | PASS | Wave-3 control A baseline for live HTTP DSpark hybrid (c4=n/a, startup=16.42s, spec=78.66%) |
| 2 | 2026-12-02 | `cand-c5-hyb` | `0708bc6` | `accepted` | 19.308 | +0.717 | 22.41 | - | - | 788.1 | 832.5 | PASS | Wave-4 DSv4.1 C5 live HTTP DSpark hybrid formal A->Cand->B ACCEPTED (4/4 metrics: c1 +4.74%, sust +15.30%, 4K +0.35%, 32K +0.12%, 0 regressions; 57.6% ceiling); single-pass O_DIRECT overlapped DSpark preload cuts startup 16.42s->10.78s (0.005 GiB cached), 8192 MiB hybrid R4 cap keeps 0.00 GiB GGUF evicted (SysRAM 24.31 GiB), GPU argmax/cutoff + unclamped LiveVerifyCostTracker lift spec 84.65% (1.91 acc/st, avg_draft 5.61ms); 6/6 gates + greedy 1.0 + 3/3 needles PASS |
| 3 | 2026-12-02 | `cand-w5c6-hyb` | `a34a468` | `accepted` | 19.959 | +0.651 | 23.77 | - | - | 785.1 | 829.6 | PASS | Wave-5 DSv4.1 C6 live HTTP DSpark hybrid formal A->Cand->B ACCEPTED (accepted=true, regressions=[], +1.94% / +0.379 vs interleaved 2bc1e21 mid=19.580, drift=0.46%, +0.651 vs Wave-4; 59.58% ceiling); c1=23.77 (+3.57%), sust=28.20 (+0.97%), startup=9.00s (-16.63% via 2-phase O_DIRECT preload), avg_draft=5.04ms (pre-scaled zero-VBMI Q2_K_R4 + 0-spill Q8_0 SoA +90 MiB VRAM), spec=81.37%, hit=15.31% (+3.2pp), 0.00 GiB GGUF evicted, 6/6 gates + greedy 1.0 + 4/4 parity PASS |
| 4 | 2026-12-03 | `cand-w7c3-hyb` | `43075d1` | `accepted` | 21.452 | +1.493 | 26.63 | - | - | 790.9 | 836.4 | PASS | Wave-7 DSv4.1 C3 live HTTP DSpark hybrid formal A->C3->B ACCEPTED (accepted=true, regressions=[], +7.04% / +1.410 vs interleaved 79b7de1 mid=20.042, +1.493 over Wave-5/6; 64.04% ceiling); c1=26.63 (+11.94%), sust=30.95 (+8.81%), 4K=790.9, 32K=836.4, ttft=600.4ms, startup=8.75s, spec=80.40% (DSpark calls 658->353 -46%); 0-spill 2-row wo_a + guarded Regime-B LiveVerifyCostTracker + live draft_ms EMA + tightened TargetEntropyGate + cross-row prefetch/DN_CHUNK=128; 0.00 GiB GGUF evicted, 6/6 gates + greedy 1.0 + 4/4 parity PASS |
