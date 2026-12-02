{ pkgs, ... }:

let
  repoRoot = ../.;
in
{
  repo-swarm-harness =
    pkgs.runCommand "repo-swarm-harness"
      {
        nativeBuildInputs = [ pkgs.python3 ];
      }
      ''
        export PYTHONDONTWRITEBYTECODE=1
        cd ${repoRoot}
        pids=()
        for cmd in \
          "python3 scripts/repo_check.py --self-test" \
          "python3 scripts/repo_check.py --root ${repoRoot}" \
          "python3 scripts/bench_repo.py --self-test" \
          "python3 scripts/bench_repo.py check --root ${repoRoot}" \
          "python3 scripts/fleet_inbox.py --self-test" \
          "python3 tools/tiberius-bench/bench.py --self-test" \
          "python3 tools/strata-knob-screen/knob_screen.py --self-test"
        do
          # shellcheck disable=SC2086
          $cmd &
          pids+=("$!")
        done
        for pid in "''${pids[@]}"; do
          wait "$pid"
        done
        touch "$out"
      '';
}
