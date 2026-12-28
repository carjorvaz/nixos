set shell := ["bash", "-euo", "pipefail", "-c"]

# Show available repository tasks
_default:
    @just --list

# Run the public-safe non-mutating validation harness (includes repo_check + shellcheck + ruff + deadnix + nixfmt + statix)
validate:
    ./scripts/validate

# Run strict validation (fails if deadnix, nixfmt, statix, shellcheck, ruff, or python3 is missing)
validate-strict:
    ./scripts/validate --strict

# Validate one NixOS host's toplevel evaluation
validate-host host:
    ./scripts/validate --host {{host}}

# Run validation plus dry-run checks for x86_64-linux check attributes
validate-dry:
    ./scripts/validate --dry-run-checks

# Run the Paradigm-swarms repo static checker (pass --strict, --json, etc.)
check-repo *args:
    ./scripts/repo_check.py {{args}}

# Run built-in Nix lexer and rule self-tests for scripts/repo_check.py
check-repo-self-test:
    ./scripts/repo_check.py --self-test

# Collect a read-only repo eval/hygiene metrics snapshot (never builds Linux closures on air)
bench-repo *args:
    ./scripts/bench_repo.py bench {{args}}

# Verify FRONTIER.jsonl schema, gates, and monotonic non-regression
frontier-check *args:
    ./scripts/bench_repo.py check {{args}}

# Render ASCII frontier curves and optional Unified HTML/SVG Loss-Curve UI (--html <path>)
frontier-curve *args:
    ./scripts/bench_repo.py curve {{args}}

# Open/generate the human-gated non-mutating Fleet Decision Inbox (--html <path>, --host <name>, --json)
fleet-inbox *args:
    ./scripts/fleet_inbox.py {{args}}

# Run read-only Frigate schema oracle, live audit, or Real-Room MP4 replay on julius
frigate-eval *args:
    ./scripts/frigate_eval.py {{args}}

# Verify the pinned standalone tiberius-infer flake input (swarm harness)
verify-infer:
    nix build --no-link ".#checks.$(nix eval --raw --impure --expr 'builtins.currentSystem').tiberius-infer-swarm-harness"

# Build a pushed revision's tiberius closure on trajanus, pinned as a persistent GC root so nix-gc never evicts the infer-tuned kernel (non-mutating for tiberius)
tiberius-build rev="master":
    #!/usr/bin/env bash
    set -euo pipefail
    rev="$(git rev-parse --verify '{{rev}}^{commit}')"
    git merge-base --is-ancestor "$rev" origin/master || { echo "error: $rev is not on origin/master; push it first" >&2; exit 1; }
    ssh -o BatchMode=yes root@trajanus "set -euo pipefail
      roots=/nix/var/nix/gcroots/per-user/root
      flake='github:carjorvaz/nixos/$rev#nixosConfigurations.tiberius'
      mkdir -p \"\$roots\"
      time nix build --print-build-logs -o \"\$roots/tiberius-system\" \"\$flake.config.system.build.toplevel\"
      dev=\$(nix eval --raw \"\$flake.config.boot.kernelPackages.kernel.dev.outPath\")
      if nix-store --check-validity \"\$dev\" 2>/dev/null; then nix-store --add-root \"\$roots/tiberius-kernel-dev\" --realise \"\$dev\" >/dev/null; fi
      readlink -f \"\$roots/tiberius-system\""

# Human-gated: pull the GC-rooted trajanus tiberius closure onto tiberius (signature-checked) and switch to it
tiberius-switch:
    #!/usr/bin/env bash
    set -euo pipefail
    path="$(ssh -o BatchMode=yes root@trajanus readlink -f /nix/var/nix/gcroots/per-user/root/tiberius-system)"
    ssh -o BatchMode=yes root@tiberius "set -euo pipefail
      nix copy --from 'ssh-ng://nix-ssh@trajanus?ssh-key=/persist/etc/ssh/builder@tiberius' '$path'
      nix-env -p /nix/var/nix/profiles/system --set '$path'
      '$path/bin/switch-to-configuration' switch"

# Show flake outputs without writing the lock file
show:
    nix flake show --allow-import-from-derivation --no-write-lock-file

# Show Jujutsu working-copy and bookmark state
jj-status:
    jj status

# Show the current Jujutsu diff
jj-diff:
    jj diff

# Show Jujutsu operation history for undo/recovery
jj-ops:
    jj op log

# List check attributes for the current system
checks:
    nix eval --json ".#checks.$(nix eval --raw --impure --expr 'builtins.currentSystem')" --apply 'builtins.attrNames'

# Check formatting of tracked Nix files without rewriting them
fmt-check:
    nixfmt --check $(git ls-files '*.nix')

# Run lightweight Nix static analysis; deadnix + nixfmt are already in validate
lint-nix:
    statix check .

# Verify Tailscale Quad9 DoH is active and MagicDNS resolves (FQDN + short names)
mac-dns-check:
    ./scripts/mac-dns-check

# Temporarily disable Tailscale DNS to fall back to DHCP DNS (offline-safe, e.g. captive portals)
mac-dns-off:
    tailscale set --accept-dns=false
    @echo "Tailscale DNS disabled (using DHCP DNS); re-enable with: just mac-dns-on"

# Re-enable Tailscale DNS (Quad9 Auto-DoH + MagicDNS)
mac-dns-on:
    tailscale set --accept-dns=true
    @echo "Tailscale DNS enabled; verify with: just mac-dns-check"
