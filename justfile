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

# Verify the pinned standalone tiberius-infer flake input (swarm harness)
verify-infer:
    nix build --no-link ".#checks.$(nix eval --raw --impure --expr 'builtins.currentSystem').tiberius-infer-swarm-harness"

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
