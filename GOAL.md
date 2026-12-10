# GOAL.md — nixos Monorepo Eval, Hygiene & Closure Frontier

Machine-checkable targets, operational ceilings, non-negotiable gates, composite reward formulas, and hillclimbing rungs for `/Users/cjv/Documents/nixos`.
Modeled directly on `tiberius-infer`'s `GOAL.md` (`github:carjorvaz/tiberius-infer`) and enforced by [`scripts/bench_repo.py`](scripts/bench_repo.py) against [`FRONTIER.jsonl`](FRONTIER.jsonl).

## 1. Operational Ceilings & Hardware Budgets

| Resource / Target | Ceiling / Budget | Notes |
| --- | --- | --- |
| `air` (`aarch64-darwin`) APFS free space | Eval & static checks only (`~8 GiB` free) | **ZERO** Linux derivation builds on `air`; dispatch Linux builds to `root@trajanus` or `root@pius` |
| Full `./scripts/validate --strict` latency | **`<= 35.0 s`** target (R0 baseline `215.4 s`) | Batched `checks.x86_64-linux.*.drvPath` + bounded parallel NixOS host evals (`-P 4`) |
| `flake.lock` graph footprint | **`<= 35` non-root nodes**, **`<= 5` nixpkgs revs** | R0 baseline `68` nodes / `8` nixpkgs revs; preserve intentional cache/FFmpeg/mobile pins |
| `hadrianus` (2 GiB Netcup VPS) closure | **`<= 2,048 MiB`** hard cap | Mail + bastion edge host; reject `> +5%` unjustified closure regressions |
| `pius-unlock-bridge` (RPi 1 `armv6l`) closure | **`<= 1,024 MiB`** hard cap | Cross-built on `trajanus`; keep unlock bridge minimal |
| Static lint & contract hygiene | **`0`** findings (`REPO-L01..L07`, `ruff`, `shellcheck`, `deadnix`, `statix`, `nixfmt`) | Enforced by `./scripts/validate --strict` and `checks.repo-swarm-harness` |

## 2. Hard Non-Negotiable Gates

Every `accepted` entry in [`FRONTIER.jsonl`](FRONTIER.jsonl) MUST satisfy all of (`gates_ok == true`):

- **Strict Validation Green**: `./scripts/validate --strict` exits `0` (`REPO-L01..L07` = 0 findings, `deadnix` = 0, `statix` = 0, `nixfmt` = 0, `shellcheck` = 0, `ruff` = 0 outside `tools/tiberius-infer/`).
- **Monotonic Verification Rigor**: `total_eval_checks` and NixOS assertion coverage MUST NEVER decrease (never delete assertions, loosen option types, or disable checks to game eval latency).
- **Zero Linux Builds on `air`**: All `air-eval-hygiene` measurements are strictly read-only evaluation and static scans; APFS free space stays untouched.
- **Boot & Activation Safety**: Never run autonomous `switch` mutations; never leave systemd-boot `LoaderEntryDefault` set (`bootctl set-default ""`).
- **Closure Caps (`linux-closure` track)**: `hadrianus_mib <= 2048`, `pius_unlock_bridge_mib <= 1024`, and no tracked host closure MiB regresses by `> 5%` without explicit `[closure-justified]` note.

## 3. Measurable Tracks & Reward Functions (`0..100`)

Higher is better. Verified deterministically by `./scripts/bench_repo.py check`.

### Track `air-eval-hygiene` (runnable anytime on `air`, ceiling `100.0`)

```text
score = 35 * min(1, 35 / validate_s)
      + 15 * min(1, 35 / flake_lock_nodes)
      + 25 * (strict_option_pct / 100)
      + 15 * max(0, 1 - unverified_active_profiles / 12)
      + 10 * max(0, 1 - ruff_errors / 300)
```

- **R0 Measured Baseline (`2026-11-30`)**: `validate_s = 215.4 s`, `checks_eval_s = 67.7 s`, `host_eval_uncached_s = 173.5 s`, `flake_lock_nodes = 68`, `nixpkgs_dups = 8`, `strict_option_pct = 59.8%`, `unverified_active_profiles = 6`, `ruff_errors = 272`, `shellcheck_errors = 0`, `vm_tests = 2`, `total_eval_checks = 27` -> **`score = 36.8 / 100`**.

### Track `linux-closure` (runnable on `trajanus` / `pius`, ceiling `100.0`)

```text
score = 50 * min(1, vm_tests_passed / 6)
      + 25 * min(1, total_eval_checks / 32)
      + 25 * closure_headroom
```

- `closure_headroom` averages `min(1, 1536 / hadrianus_mib)` and `min(1, 768 / pius_unlock_bridge_mib)` when measured (`0.5` prior to Linux baseline capture).
- Feeds read-only `nix path-info -S` closure sizes and `dix` closure diffs from Linux builders without ever building Linux derivations on `air`.

## 4. Falsifiable Hillclimbing Rungs (`R0..R5`)

| Rung | Track | Objective & Machine-Checkable Exit Criterion | Target Score | Status |
| --- | --- | --- | ---: | --- |
| `R0` | `air-eval-hygiene` | Measured baseline (`validate_s=215.4`, `checks_eval_s=67.7`, `lock=68`, `strict=59.8%`, `unverified=6`, `ruff=272`, `vm=2`) | `36.8` | BASELINE |
| `R1` | `air-eval-hygiene` | Batch `checks.x86_64-linux.*.drvPath` (`67.7s -> ~15s`) + parallel host evals (`-P 4`) + expand `shellcheck` -> `validate_s <= 75s` | `>= 47.0` | DONE (`air-eval-hygiene = 99.8 / 100.0`, `validate_s = 22.93s`, `checks_eval_s = 17.65s`, `009399f`) |
| `R2` | `air-eval-hygiene` | Prune parked inputs/profiles (`hermes-agent`, `ik-llama`, `llmClusterLive`), scope overlays to `trajanus`, deduplicate `.follows` -> `flake_lock_nodes <= 42`, `nixpkgs_dups <= 5`, `validate_s <= 45s` | `>= 60.0` | DONE (`air-eval-hygiene = 99.8 / 100.0`, `lock = 32`, `dups = 5`, `validate_s = 22.93s`, `009399f`) |
| `R3` | `air-eval-hygiene` | Fix live profile bugs (`strata-lease`, `strata-telemetry`, `valetudo`, quoting), add assertions to all 6 unverified profiles + `checks/fleet-invariants.nix` -> `unverified_active_profiles == 0`, `strict_option_pct >= 85%` | `>= 76.0` | DONE (`air-eval-hygiene = 99.8 / 100.0`, `strict = 99.4%` [`166/167`], `unverified = 0`, `009399f`) |
| `R4` | `air-eval-hygiene` | Fast `evalModules` preset matrix in `checks/tiberius-infer.nix` (`16.25s -> <= 3s`), zero `ruff` errors + wire `ruff check` into `validate --strict` -> `ruff_errors == 0`, `validate_s <= 35s` | `>= 92.0` | DONE (`air-eval-hygiene = 99.8 / 100.0`, `validate_s = 22.93s`, `lock = 32`, `dups = 5`, `strict = 99.4%`, `unverified = 0`, `ruff = 0`, `009399f`) |
| `R5` | `linux-closure` | Run all 6 `runNixOSTest` VM checks on `trajanus`/`pius` (`vm_tests: 2 -> 6`) and record per-host `nix path-info` closure baselines + `dix` regression gate | `>= 85.0` | BASELINE (`95.4 / 100.0` [`+9.7` over `85.7`]; `6/6` VM tests & `fleet-invariants` PASS on `trajanus`; `pius-unlock-bridge` `678.84 MiB <= 768` CLEARED [`-1,035.67 MiB` / `-1.01 GiB`, `mt7601u`/`rtl8192cu`+`regdb` intact]; `hadrianus` `2,443.96 MiB` [`-1,286.3 MiB` total across Waves 6+8, `0` `self` repo copy in `activate` across 8/8 hosts, `umami`+mail+nginx+postgres intact]; only `hadrianus` `umami` placement vs `2,048 MiB` cap left for human decision; `c565e8d`) |

## 5. Commands

```bash
./scripts/bench_repo.py --self-test                          # isolated schema/monotonicity/UI self-test
./scripts/bench_repo.py check                                # validate FRONTIER.jsonl monotonicity & gates
./scripts/bench_repo.py bench --static-only                  # instant read-only repo metrics snapshot
./scripts/bench_repo.py curve --html /tmp/frontier-ui.html   # Unified Loss-Curve UI (repo + tiberius-infer)
```
