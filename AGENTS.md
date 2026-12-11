# AGENTS.md — nixos

Operational contract for coding agents and swarms working in this public NixOS, nix-darwin, and Home Manager flake monorepo.
For the standalone inference engine flake input (`github:carjorvaz/tiberius-infer`), read its `AGENTS.md` (`TS-L01..TS-L07`).
For quantitative eval, hygiene, and closure targets, read [`GOAL.md`](GOAL.md) and [`FRONTIER.jsonl`](FRONTIER.jsonl).

## 1. Architecture & Layer DAG

Enforced via [`repo.layers.yaml`](repo.layers.yaml) and [`scripts/repo_check.py`](scripts/repo_check.py). Follow strict dependency direction:

```text
hosts -> profiles -> modules / packages -> nixpkgs inputs
```

| Layer | Paths | Role & Rules |
| --- | --- | --- |
| `hosts` | `hosts/` | Concrete host composition (`hadrianus`, `pius`, `julius`, `tiberius`, `trajanus`, `phoneputer`, `pius-unlock-bridge`, `air`). Compose profiles/modules; avoid reusable logic here. |
| `profiles` | `profiles/{nixos,darwin,home-manager}/` | Infrastructure composition: reverse proxies, ACME, Tailscale auth, Homer entries, persistence, agenix wiring. Must stay transitively reachable from `flake.nix`, `hosts/`, or `checks/` (`REPO-L02`). |
| `modules` | `modules/nixos/` | Generic reusable NixOS modules (auto-imported by `profiles/nixos/base.nix`). Zero private domains, `tailscaleAuth`, `/persist`, `agenix`, or host names (`REPO-L04`). |
| `packages` | `pkgs/` | Auto-discovered local packages and narrow wrappers exposed via `packages.<system>`. |
| `verification` | `checks/`, `scripts/` | Deterministic `evalModules`/`extendModules` assertions, cross-host `checks/fleet-invariants.nix`, offline `runNixOSTest` VM simulations (`checks/vm-{hadrianus-edge,tiberius-gpu-lanes,openwebui-searx,zfs-backup-e2e}.nix`), frontier tracking (`scripts/bench_repo.py`), rollout triage (`scripts/fleet_inbox.py`), and static harness enforcers. |

- **Channel Policy**: Default stable pin is `nixpkgs` (`nixos-26.11`). Stable NixOS hosts access `pkgs.unstable.*` via the overlay in `profiles/nixos/base.nix`. `trajanus` follows `nixpkgs-unstable`; `air` uses `nixpkgs-darwin`.
- **Prefer Upstream Modules**: Before writing a custom systemd service, check whether `nixpkgs` already exposes `services.*`.
- **Flake Source Snapshot**: Git-track (`git add`) any new file imported by Nix before trusting `nix eval`, `nix build`, or `./scripts/validate`.

### Host & Builder Map

| Host | Platform / Channel | Role & Build Constraints |
| --- | --- | --- |
| `trajanus` | `x86_64-linux` (`nixpkgs-unstable`) | Primary workstation & fast remote Linux builder (`kvm`, `nixos-test`, `big-parallel`). |
| `pius` | `x86_64-linux` (`nixos-26.11`) | Core home server (`hindsight`, `firecrawl`, `open-webui`, `searx`, `homer`, Docker) & remote Linux builder. |
| `tiberius` | `x86_64-linux` (`nixos-26.11`) | Local LLM host (RTX 2080 Ti 22 GiB, Xeon 6246, 156 GiB RAM, Optane FSDAX); cap local CUDA build jobs. |
| `hadrianus` | `x86_64-linux` (`nixos-26.11`) | 2 GiB Netcup VPS (mail / bastion); remote ZFS initrd unlock. |
| `julius` | `x86_64-linux` (`nixos-26.11`) | Secondary NixOS host with shutdown ZFS rollback. |
| `pius-unlock-bridge` | `armv6l-linux` (cross on `x86_64-linux`) | Raspberry Pi 1 unlock bridge; cross-built on `trajanus`. |
| `phoneputer` | `aarch64-linux` (`nixpkgs-mobile`) | OnePlus 6 (`mobile-nixos`); cross (`phoneputer`) or native (`phoneputer-native`). |
| `air` | `aarch64-darwin` (`nixpkgs-darwin`) | Primary macOS laptop (~8 GiB free APFS). Eval & static checks only; dispatch Linux builds remotely. |

## 2. Hard Operational & Public-Boundary Invariants

- **Public IaC Boundary (`REPO-L05`)**: This repository is public. Never commit plaintext secrets, `.env` files, private keys, API tokens, plaintext URL credentials (`scheme://<user>:<pass>@<host>`), raw logs/transcripts, private operational/incident state, hardcoded `/nix/store/<hash>-` paths, or bulky build artifacts. Never add public CI that SSHes, deploys, decrypts secrets, or dumps evaluated real-host configs.
- **Secrets Model**: Encrypt all secrets with `agenix` (`secrets/*.age` registered in `secrets/secrets.nix`) and pass service credentials via systemd `LoadCredential` (never plaintext Nix store paths or unmanaged `.env` files).
- **Never Build NixOS Closures on macOS `air`**: `air` has ~8 GiB free on APFS and hits `ENOSPC` on Linux closures. Keep `air` strictly to evaluation and static checks; build Linux closures on `root@trajanus`, `root@pius`, or the target (`nixos-rebuild --build-host root@<host>`).
- **GC-Rooted `tiberius` Builds**: Build `tiberius` on `trajanus` only via `just tiberius-build [rev]` (pushed revision, persistent root `/nix/var/nix/gcroots/per-user/root/tiberius-system` + `tiberius-kernel-dev`) and activate via human-gated `just tiberius-switch`; unrooted `--build-host` outputs are evicted by `trajanus` `nix-gc`, forcing a ~60 min infer-tuned kernel recompile. Keep `specialisation.stock-fallback` on the unpatched cache.nixos.org kernel (zero `kernelPatches`).
- **Never Leave `LoaderEntryDefault` Set**: A persistent systemd-boot `LoaderEntryDefault` EFI variable outranks Lanzaboote and `loader.conf`, silently pinning boots to an old generation. Always clear it with `bootctl set-default ""`; never repoint it.
- **Human-Gated Activation**: Never run autonomous `nixos-rebuild switch`, `darwin-rebuild switch`, `nh os switch`, or live host mutations without explicit human confirmation. Use `./scripts/fleet_inbox.py` for non-mutating rollout review. All default validation commands are strictly non-mutating.
- **Mutable User State**: Keep `~/.pi/agent` (except Nix-owned `skills/ketch/SKILL.md`) and stateful keys in `~/.codex/config.toml` mutable outside Nix store links.
- **macOS `cmux.app` Signature Integrity**: Never mutate files or signatures inside `/Applications/cmux.app` (breaks macOS code signing and TCC permissions).
- **JJ-on-Git Workflow**: Use Jujutsu (`jj status`, `jj diff`, `jj log`, `jj op log`, `jj undo`) for local history and Git/GitHub for publication. Before pushing to `master`:
  ```bash
  jj commit -m "Concise change summary"
  jj bookmark move master --to @-
  git push origin master
  jj status
  ```

## 3. Paradigm Swarm Rules (`REPO-L01..REPO-L07`)

- **`REPO-L01` Zero Distraction Dirs & Dangling Refs**: Keep operational guidance in `AGENTS.md`, `GOAL.md`, and `repo.layers.yaml`. `docs/`, `docs/exec-plans/`, `.skills/`, `.claude/skills/`, and dangling local `docs/...` references are **FORBIDDEN**.
- **`REPO-L02` Comment, Dead-Code & Reachability Hygiene**: Zero `>=3`-line commented-out Nix code blocks, zero leftover chat prose, zero private `~/agents/` path references, zero unreferenced `modules/nixos/*.nix` files, and zero unreachable `profiles/**/*.nix` files outside `parked_profiles` in `repo.layers.yaml`. Keep comments concise and load-bearing only (hardware quirks, nixpkgs/macOS TCC workarounds, security rationale).
- **`REPO-L03` Ban Agent-Written Unit Tests**: Never add mocked/synthetic unit tests or unwired `pkgs/**/tests/` directories. Verify Nix changes with deterministic `lib.evalModules` / `extendModules` positive+negative assertion checks (`checks/*.nix`, `checks/fleet-invariants.nix`), offline `pkgs.testers.runNixOSTest` VM simulations (`checks/vm-*.nix`, `checks/firecrawl.nix`, `checks/hindsight.nix`), `dix`/`nvd` closure diffs, or seeded DST in the standalone `tiberius-infer` repo (`crates/ti-sim`).
- **`REPO-L04` Generic Module Isolation**: All `modules/nixos/*.nix` files must stay free of `vaz.ovh`, `tailscaleAuth`, `/persist`, `agenix`, and host names (in both code and comments).
- **`REPO-L05`..`REPO-L07`**: Enforced static scans for public-boundary secrets, store paths, and plaintext URL credentials; Python `ast.parse`, expanded `shellcheck`, and `ruff check` outside `tools/tiberius-infer/`; `.jj/` gitignore, `GOAL.md`/`FRONTIER.jsonl`, executable harness scripts (`validate`, `repo_check.py`, `bench_repo.py`, `fleet_inbox.py`), `justfile` frontier/inbox recipes, `devShells` tools including `dix`, `open-webui` loopback guard, and `searx` health monitor.
- **Never Relax Verification**: Never delete assertions, loosen option types, or disable checks to make validation pass.

## 4. Verification, Frontier & Rollout Triage Entrypoints

Single public-safe, non-mutating verification entrypoint (run via `nix develop -c ...` if tools are not on `PATH`):

```bash
./scripts/validate                                    # diff + repo_check + shellcheck + ruff + nix lint/fmt + parallel host & batched check evals
./scripts/validate --strict                           # fail if deadnix, nixfmt, statix, shellcheck, ruff, or python3 is missing
./scripts/validate --host tiberius                    # limit NixOS toplevel eval to specific host(s)
./scripts/validate --dry-run-checks                   # also dry-run every checks.x86_64-linux.* attribute
./scripts/validate --verify-infer                     # also run ../tiberius-infer/scripts/verify.sh --fast if checked out alongside nixos
./scripts/repo_check.py --self-test && ./scripts/repo_check.py --strict
./scripts/bench_repo.py check                         # validate FRONTIER.jsonl monotonic non-regression & gates
./scripts/bench_repo.py bench --static-only           # instant read-only repo metrics snapshot
./scripts/bench_repo.py curve --html /tmp/frontier.html   # Unified Loss-Curve UI (root + tiberius-infer)
./scripts/fleet_inbox.py --html /tmp/fleet-inbox.html     # human-gated keyboard-first rollout Decision Inbox
just --list                                           # ergonomic menu (validate*, check-repo, bench-repo, frontier-*, fleet-inbox, verify-infer, jj-*)
```

## 5. Prompt Templates ("Say the Right Words")

### Nix / Module Hardening ("Superpowered-FAR")

```text
Read AGENTS.md, GOAL.md, and repo.layers.yaml.
1. FIND: Inspect <MODULE_OR_PROFILE> and every host/profile caller for untyped string options,
   missing assertions, silent misconfigurations, or layering/closure leaks.
2. ANALYZE: Encode valid states in lib.types (enum, strMatching, port, path) and NixOS
   assertions so invalid combinations fail deterministically at eval time.
3. REFACTOR & REVERIFY: Apply the minimal generic fix (zero commented-out Nix blocks, zero
   private-infra leakage in modules/nixos/*). Add positive and negative-path evalModules /
   extendModules assertions in checks/*.nix. Finish with ./scripts/validate --strict.
```

### Closure / Eval Hillclimbing

```text
Read AGENTS.md, GOAL.md, FRONTIER.jsonl, and repo.layers.yaml.
Measure baseline flake eval latency or host closure size (./scripts/bench_repo.py / dix / nvd)
on Linux infra for <TARGET>. State a falsifiable hypothesis before editing. Eliminate redundant
inputs, unconditional package pulls, or eval hot spots without weakening assertions or
breaking host behavior. Re-measure closure diff, verify ./scripts/validate --strict (plus
checks.x86_64-linux.* on Linux), and record via ./scripts/bench_repo.py record ONLY if metrics
improve cleanly with zero regressions.
```

### Autonomous Verification

```text
Read AGENTS.md, GOAL.md, and repo.layers.yaml.
Run the full non-mutating verification suite on Linux infra (./scripts/validate --strict
--dry-run-checks --verify-infer, plus targeted nix build --no-link on affected
checks.x86_64-linux.* including checks/fleet-invariants.nix and checks/vm-*.nix VM tests).
Never relax assertions, never weaken repo_check.py, never build NixOS closures on macOS air,
and never run live switch/activation. Report exact commands, closure diffs, and pass/fail evidence.
```
