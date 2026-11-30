# AGENTS.md — tiberius-infer

Operational contract for coding agents and swarms working in `tools/tiberius-infer/`.
`tiberius-infer` is a zero-dependency Rust + CUDA (`sm_75`) + AVX-512 inference engine targeting `Hy4-Flash` (220B `.strata`) and `DeepSeek-V4.1-Flash` (763B `IQ2_XXS` GGUF + `Engram-IQ4_NL`) on `tiberius` (RTX 2080 Ti 22 GiB + Xeon Gold 6246 + 156.86 GiB 5-ch DDR4 + 496 GiB Optane FSDAX).

## 1. Hard Hardware & Dependency Invariants

- **Cascade Lake-SP AVX-512 Zero-VBMI**: Target CPU has `avx512f/dq/cd/bw/vl/avx512_vnni` (`vpdpbusd`), **ZERO `avx512vbmi`/`avx512vbmi2`**, zero VEX `avxvnni`, zero BF16.
  - Required release flags: `RUSTFLAGS="-C target-cpu=cascadelake -C target-feature=-avx512vbmi,-avx512vbmi2 -D warnings"`.
  - Banned opcodes in every `target/release/ti-*` binary (`objdump -d`): `vpermb`, `vpermi2b`, `vpermt2b`, `vpmultishiftqb`, `vpcompressb`, `vpexpandb`.
- **Turing `sm_75` PTX**: Target GPU is TU102 (68 SMs, 64 KiB/SM SMEM, volatile `turing-unlock`).
  - Banned PTX opcodes in `crates/**/*.cu` and compiled `.ptx` (`TS-L06`): `m16n8k16`, `cp.async`, `.bf16`.
  - Keep per-CTA shared memory `<= 17.5 KiB` (current ceiling `16,384 B`).
- **Zero External Cargo Dependencies (`TS-L01`)**: `Cargo.lock` must contain workspace crates only. Never add `crates.io` or git dependencies.
- **Zero Hardcoded `/nix/store/` Paths (`TS-L05`)**: Discover `libcuda`, `libcublas`, `nvcc`, and `ti-server` via `PATH`, dynamic loader, or explicit env vars (`TI_SERVER_BIN`, `CUDA_HOME`).
- **Build Host Hygiene**: Never run `nix build`, `nix shell`, `git commit`, or `cargo` locally on macOS (`air`, ~8 GiB free). Run static checks on `air`; build/test/benchmark on `root@trajanus` or `root@tiberius`.
- **Hard Watchdog & Thermal Caps**: Peak VRAM `<= 21,504 MiB` (`21.0 GiB`), peak SysRAM `<= 145.0 GiB`, Optane media `< 78 C` (`5/5 ok`), DDR4 DIMM `< 80 C`. Never run DeepSeek-V4.1-Flash without its `103.00 GiB` `Engram-IQ4_NL` table (`-lm none` is forbidden).

### Host Data & Oracle Paths (`tiberius`)

| Artifact | Path |
| --- | --- |
| Hy4-Flash `SQ-128` / `SQ-96` | `/optane-pool/models/hy4-flash/Hy4-Flash-SQ-{128,96}.strata` |
| Hy4-Flash Engram + Oracle | `/optane-pool/models/hy4-flash/Hy4-Flash-Engram-Q8.strata`, `/optane-pool/hy4-oracle` |
| DeepSeek-V4.1-Flash `IQ2_XXS` | `/data/models/dsv41-iq2xxs/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf` |
| DeepSeek-V4.1-Flash Oracle | `/optane-pool/dsv41-oracle/oracle.json` |

## 2. TigerStyle & Architecture Layers

Enforced via [`tiger.layers.yaml`](tiger.layers.yaml) and [`scripts/tiger_check.py`](scripts/tiger_check.py):

| Layer | Crates | Rules |
| --- | --- | --- |
| `deterministic_core` | `ti-kv`, `ti-sched`, `ti-format`, `ti-engram` | Pure deterministic logic. Zero `HashMap`/`HashSet`, `SystemTime`, `Instant::now`, `thread::spawn` in `src/` (excl. `src/bin/`). |
| `engine_runtime` | `ti-cpu`, `ti-cuda`, `ti-hy4`, `ti-dsv41`, `ti-roofline` | May depend on `deterministic_core` + `engine_runtime`. Zero `HashMap`/`HashSet`. |
| `edge_server` | `ti-server` | HTTP/SSE/Anthropic/OpenAI boundary + runners. Zero `HashMap`/`HashSet`. |
| `verification` | `ti-sim` | Sole owner of all automated tests (DST + Differential + Property tests). `#![forbid(unsafe_code)]`. |

- **Explicit Bounds**: Every loop, queue, HTTP body/header, KV page pool, and tensor copy must enforce an explicit upper bound.
- **Static / Pre-Allocated Hot Paths**: Pre-allocate decode/prefill scratchpads once at startup; avoid per-token heap allocation inside decode steps.
- **Fixed-Width ABI Types**: Use explicit `u32`/`u64`/`i32`/`f32` across CUDA FFI, `.strata`/GGUF headers, and IPC/HTTP wire boundaries.
- **Control-Plane Assertions**: Assert preconditions, invariants, and postconditions at state transitions (KV refcounts, radix prefix tree, scheduler batch state, cache slot bounds). Parse untrusted external input (HTTP, files, env vars) with explicit `Result` errors, never silent fallback or panic.

## 3. Strict Comment & Test Policies

- **Zero Prose Comments (`TS-L02`)**: Narrative line comments (`// ...`), doc comments (`/// ...`), and block comments (`/* ... */`) are **FORBIDDEN** in `crates/**/*.{rs,cu}`.
  - The **ONLY** allowed comment form is a concise single-line `// SAFETY: <concrete invariant>` on `unsafe` blocks/FFI calls, plus Rust compiler attributes (`#![...]`, `#[...]`).
  - Put engineering rationale in commit messages, `GOAL.md`, or `FRONTIER.jsonl` notes—never in source files.
- **Zero Inline Production Unit Tests (`TS-L03`)**: `#[cfg(test)]` and `#[test]` are **FORBIDDEN** in all production crates (`crates/ti-*` except `crates/ti-sim`).
  - Place **ALL** automated tests in `crates/ti-sim`: Deterministic Simulation Tests (`tests/dst.rs`, seeded via `TI_SIM_SEEDS`, `TI_SIM_TICKS`, `TI_SIM_SEED`) and Differential Tests (`tests/diff.rs`) against independent reference oracles.
- **Never Relax Verification**: Never loosen oracle tolerances, delete assertions, raise VRAM/RAM/thermal caps, or weaken `ti-sim` tests to make a change pass.

## 4. Verification & Frontier Commands

Single offline verification entrypoint:

```bash
./scripts/verify.sh --fast                  # static + self-tests + cargo check/test (TI_SIM_SEEDS=64)
./scripts/verify.sh --static-only           # eval-only host without cargo (e.g. macOS air)
./scripts/verify.sh --full --seeds 128      # + Cascade Lake release build + objdump VBMI + nvcc sm_75 PTX audit
./scripts/verify.sh --gpu                   # + live RTX 2080 Ti parity (ti-hy4-parity, ti-dsv41-parity)
```

Frontier & benchmarking commands:

```bash
./scripts/frontier.py check                 # enforce schema, watchdog caps, and monotonic non-regression
./scripts/frontier.py curve --html /tmp/frontier.html
./scripts/bench_hy4.py run --config configs/best-sq96-off.json --ledger ledger.jsonl
./scripts/bench_hy4.py ab --ledger ledger.jsonl --ctl-a <ctl-a> --cand <cand> --ctl-b <ctl-b> --metric c1_decode
./scripts/bench_dsv41.py run --config configs/best-dsv41-off.json --ledger dsv41_ledger.jsonl
./scripts/bench_dsv41.py ab --ledger dsv41_ledger.jsonl --ctl-a <ctl-a> --cand <cand> --ctl-b <ctl-b> --metric c1_decode
```

Read [`GOAL.md`](GOAL.md) for rooflines, oracle tolerances, reward formulas, and open rungs. Follow [`LOOP.md`](LOOP.md) for every optimization cycle.

## 5. Prompt Templates ("Say the Right Words")

### Hillclimbing Prompt

```text
Read tools/tiberius-infer/AGENTS.md, GOAL.md, LOOP.md, and FRONTIER.md.
Target open rung <RUNG_ID> on track <TRACK>. State a falsifiable roofline hypothesis
(bytes/FLOPs/latency budget) before editing code. Keep changes minimal, deterministic,
and prose-comment-free (TS-L02). Add or extend seeded DST/differential coverage in
crates/ti-sim (TS-L03). Run ./scripts/verify.sh --full on x86_64-linux, then run an
interleaved A->B->A' benchmark (bench_hy4.py ab or bench_dsv41.py ab). Accept ONLY if
all 6 gates + watchdog caps pass, no metric regresses >3%, and FRONTIER.jsonl advances
monotonically (./scripts/frontier.py record --render && ./scripts/frontier.py check).
If the hypothesis fails, log status="rejected" in FRONTIER.jsonl and revert.
```

### Superpowered-FAR (Find -> Analyze -> Refactor / Fix -> Audit -> Reverify)

```text
Read tools/tiberius-infer/AGENTS.md and tiger.layers.yaml.
1. FIND: Reproduce <BUG_OR_INVARIANT> with a deterministic failing seed in crates/ti-sim
   (tests/dst.rs or tests/diff.rs) without modifying production tolerances.
2. ANALYZE: Trace the root cause to exact state transitions, bounds, or kernel math;
   verify whether similar sites violate TigerStyle or determinism across the layer.
3. REFACTOR & REVERIFY: Apply the minimal fix with explicit bounds and control-plane
   assertions (zero prose comments; // SAFETY: only on unsafe). Verify the new ti-sim
   seed fails before the fix and passes across TI_SIM_SEEDS=256 after. Finish with
   ./scripts/verify.sh --full (and --gpu if kernels or runtime parity were touched).
```
