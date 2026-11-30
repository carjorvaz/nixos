# LOOP.md — Monotonic Hillclimbing Protocol

Every optimization or architectural change in `tools/tiberius-infer/` follows this closed loop. No step may be skipped.

## 1. The Hillclimbing Cycle

1. **Inspect Frontier & Pick One Rung**
   - Run `./scripts/frontier.py check` and `./scripts/frontier.py curve`.
   - Choose a single open rung in [`GOAL.md`](GOAL.md) (e.g. `H2`, `D3`, `D4`).
2. **State a Falsifiable Roofline Hypothesis**
   - Anchor to measured hardware ceilings in `GOAL.md` (585.75 GB/s VRAM, 70.70 GB/s DDR4, 12.26 GB/s H2D PCIe, 105.7 TFLOPS TC, 17.53 GB/s Optane).
   - Predict the exact bottleneck shift and expected delta before writing code.
3. **Implement Minimal Change (TigerStyle)**
   - Enforce [`AGENTS.md`](AGENTS.md): zero prose comments (`TS-L02`), zero inline production unit tests (`TS-L03`), deterministic core (`TS-L04`), zero external deps (`TS-L01`), zero `/nix/store/` paths (`TS-L05`), Turing `sm_75` PTX only (`TS-L06`).
   - Add or extend deterministic simulation or differential tests in `crates/ti-sim` covering the new behavior and edge cases.
4. **Verify Offline (`./scripts/verify.sh`)**
   - Fast gate: `./scripts/verify.sh --fast` (static lint + Python self-tests + `cargo check -D warnings` + `cargo test` with `ti-sim` DST/diff).
   - Release/kernel gate on `x86_64-linux` (`trajanus` or `tiberius`): `./scripts/verify.sh --full --seeds 128` (Cascade Lake release build + `objdump` VBMI opcode ban on all `ti-*` binaries + `nvcc -arch=sm_75 -ptx` audit).
   - GPU parity gate on `tiberius` whenever kernels, quantization, attention, KV, or routing change: `./scripts/verify.sh --gpu`.
5. **Measure with Interleaved A/B (`control A -> candidate -> control B`)**
   - Confirm idle GPU (`util < 5%`, `vram < 50 MiB`) and healthy thermals (Optane `< 78 C`, DDR4 `< 80 C`).
   - Run `bench_hy4.py ab` or `bench_dsv41.py ab` (`>= 6` reps per `c=1` decode).
   - Never compare against stale numbers from a different thermal state or binary build.
6. **Evaluate Against Hard Gates & Monotonic Frontier**
   - Candidate MUST pass all 6 functional gates (`load`, `chat`, `reasoning`, `tools`, `needles 4K/32K 3/3`, `radix_cache`, `greedy_repeat == 1.0`, plus `anthropic_sse` on `ti-server`).
   - Candidate MUST stay under hard watchdog caps (`peak_vram_mib <= 21504`, `peak_sys_ram_gib <= 145.0`, `optane_max_media_c < 78`).
   - Candidate MUST beat BOTH flanking controls on the target metric/score and regress NO tracked metric by `> 3%`.
7. **Record, Render & Decide**
   - **Accept**: Append verified entry with `./scripts/frontier.py record --status accepted --render ...`, verify `./scripts/frontier.py check` passes, inspect `./scripts/frontier.py curve --html /tmp/frontier.html`, and commit.
   - **Reject**: If the hypothesis failed, regressed, or tripped a gate/cap, record the negative result honestly with `--status rejected` (keeping institutional memory so future swarms do not repeat dead ends), revert the code change, and return to Step 1.

## 2. Hard Prohibitions (Anti-Patterns)

- **Never game the verifier**: Never relax oracle tolerances (`ti-hy4-parity`, `ti-dsv41-parity`), delete `ti-sim` seeds/assertions, skip `Engram-IQ4_NL` (`-lm none`), or raise VRAM/RAM/thermal caps.
- **Never average away a regression**: A candidate that improves `c=1` by +5% while dropping `prefill_32000` by -8% is rejected unless explicitly moved to a separate documented track.
- **Never leave dead experiments uncommitted in code**: Rejected code paths must be reverted; only the `rejected` telemetry row in `FRONTIER.jsonl` stays.
- **Never edit outside `tools/tiberius-infer/`** during an inference hillclimbing loop unless updating Nix packaging/validation in lockstep.
