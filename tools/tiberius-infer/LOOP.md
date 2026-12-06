# LOOP.md — Monotonic Hillclimbing Protocol

Every optimization or architectural change in `tools/tiberius-infer/` follows this closed loop. No step may be skipped.

## 1. The Hillclimbing Cycle

1. **Inspect Frontier, Pareto & Pick One Rung**
   - Run `./scripts/frontier.py check`, `./scripts/frontier.py pareto`, and `./scripts/frontier.py curve`.
   - Choose a single open rung in [`GOAL.md`](GOAL.md) (e.g. `D4`, Optane-DAX precision stepping `IQ3_S`/`MXFP4`, or a multi-model onboarding track from `./scripts/frontier.py tracks`).
2. **State a Falsifiable Roofline Hypothesis**
   - Anchor to measured hardware ceilings in `GOAL.md` (`680–707 GB/s` tuned VRAM [`585.75 GB/s` stock], `70.70 GB/s` 4-ch Zone-A DDR4, `12.26 GB/s` H2D PCIe, `105.7 TFLOPS` TC, `17.53 GB/s` Optane FSDAX sharing MC0/MC1 IMC with DDR4).
   - Predict the exact bottleneck shift, memory-tier budget (VRAM `<= 21.0 GiB`, Zone-A `_R4`, `0 GiB` Zone-B spill), and expected speed/fidelity delta before writing code.
3. **Implement Minimal Change (TigerStyle)**
   - Enforce [`AGENTS.md`](AGENTS.md): zero prose comments (`TS-L02`), zero inline production unit tests (`TS-L03`), deterministic core & zero cross-model coupling (`TS-L04`), zero external deps (`TS-L01`), zero `/nix/store/` paths (`TS-L05`), Turing `sm_75` PTX only & `<= 17.5 KiB` CTA SMEM (`TS-L06`).
   - Add or extend deterministic simulation or pure-`f64` differential tests in `crates/ti-sim` covering the new behavior, quant blocks, and edge cases.
4. **Verify Offline (`./scripts/verify.sh`)**
   - Eval-only macOS `air`: `./scripts/verify.sh --static-only` (NEVER run `cargo` or `nix build` on `air`; inspect `./scripts/verify.sh --remote-plan` for the canonical multi-host contract).
   - Fast gate (`x86_64-linux`): `./scripts/verify.sh --fast` (static lint + Python self-tests + `cargo check -D warnings` + `cargo test` with `ti-sim` DST/diff).
   - Release/kernel gate (`trajanus` or `tiberius`): `./scripts/verify.sh --full --seeds 128` (Cascade Lake release build + `objdump` VBMI opcode ban on all `ti-*` binaries + auto-discovered `nvcc -arch=sm_75 -ptx` opcode & `<= 17.5 KiB` SMEM audit).
   - GPU parity gate on `tiberius` whenever kernels, quantization, attention, KV, or routing change: `./scripts/verify.sh --gpu --model <model>`.
5. **Measure Fidelity & Interleaved A/B (`control A -> candidate -> control B`)**
   - Confirm idle GPU (`util < 5%`, `vram < 50 MiB`) and healthy thermals (Optane `< 78 C` `5/5 ok`, DDR4 DIMM `< 80 C`).
   - For precision-stepping (`IQ2_XXS` -> `IQ3_S`/`MXFP4`) or new model tracks, measure quant fidelity (`kld_mean`, `ppl_wikitext2`/`ppl_ref`/`ppl_delta_pct`, `logit_cos`, `top1_agree_pct`, `quality_index`) against the FP16/BF16 reference.
   - Run `bench_hy4.py ab` or `bench_dsv41.py ab` (`>= 6` reps per `c=1` decode).
   - Never compare against stale numbers from a different thermal state or binary build.
6. **Evaluate Against Hard Gates, Fidelity Caps & Monotonic Frontier**
   - Candidate MUST pass all 6 functional gates (`load`, `chat`, `reasoning`, `tools`, `needles 4K/32K 3/3`, `radix_cache`, `greedy_repeat == 1.0`, plus `anthropic_sse` on `ti-server`).
   - Candidate MUST stay under hard watchdog caps (`peak_vram_mib <= 21504`, `peak_sys_ram_gib <= 145.0`, `optane_max_media_c < 78`, `ddr4_dimm_max_c < 80`, `optane_all_ok == true`, `zone_b_spill_gib <= cap`, mandatory Engram/PLE/N-gram enabled).
   - On fidelity-gated tracks, candidate MUST pass per-track `kld_max`, `ppl_delta_max_pct`, `logit_cos_min`, and `top1_agree_min` caps enforced by `./scripts/frontier.py check`.
   - Candidate MUST beat BOTH flanking controls on the target metric/score and regress NO tracked metric by `> 3%`.
7. **Record, Render & Decide**
   - **Accept**: Append verified entry with `./scripts/frontier.py record --status accepted --render ...`, verify `./scripts/frontier.py check` and `./scripts/frontier.py pareto`, inspect `./scripts/frontier.py curve --html /tmp/frontier.html`, and commit.
   - **Reject**: If the hypothesis failed, regressed, or tripped a gate/fidelity/thermal cap, record the negative result honestly with `--status rejected` (keeping institutional memory so future swarms do not repeat dead ends), revert the code change, and return to Step 1.

## 2. Hard Prohibitions (Anti-Patterns)

- **Never game the verifier**: Never relax oracle tolerances (`ti-hy4-parity`, `ti-dsv41-parity`), delete `ti-sim` seeds/assertions, skip mandatory `Engram`/`PLE`/`N-gram` tables (`-lm none`), or raise VRAM/RAM/thermal/KLD/PPL caps.
- **Never trade silent quant fidelity for speed**: Stepping down precision or loosening KLD/PPL fidelity to raise `tok/s` on an existing track is forbidden; every quant tier has its own track and hard KLD/PPL/cosine gates in `frontier.py`.
- **Never average away a regression**: A candidate that improves `c=1` by +5% while dropping `prefill_32000` by -8% is rejected unless explicitly moved to a separate documented track.
- **Never leave dead experiments uncommitted in code**: Rejected code paths must be reverted; only the `rejected` telemetry row in `FRONTIER.jsonl` stays.
- **Never edit outside `tools/tiberius-infer/`** during an inference hillclimbing loop unless updating Nix packaging/validation in lockstep.
