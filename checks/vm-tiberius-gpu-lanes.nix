{
  pkgs,
  lib,
}:

let
  stubNvidiaPkg = pkgs.runCommand "stub-nvidia-package" { } ''
    mkdir -p $out/lib $out/bin
  '';

  stubNvidiaModule =
    { lib, ... }:
    {
      disabledModules = [ "hardware/video/nvidia.nix" ];
      options.hardware.nvidia = {
        package = lib.mkOption {
          type = lib.types.package;
          default = stubNvidiaPkg;
        };
        open = lib.mkOption {
          type = lib.types.bool;
          default = false;
        };
      };
    };

  stubServerScript = pkgs.writeText "vm-gpu-lane-stub.py" ''
    import argparse
    import http.server
    import json
    import os
    import signal
    import threading

    parser = argparse.ArgumentParser()
    parser.add_argument("--engine-name", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--metrics-file", default="")
    args, _unknown = parser.parse_known_args()

    DEFAULT_METRICS = {
        "live": {"state": "generating", "tok_s": 52.0, "tok_s_mean": 52.0},
        "engine": {"expert_slots": 64, "vram_free_mib": 1400},
        "conversation_cache": {"parks": 1, "restores": 1, "evictions": 0},
        "hardware": {"gpu_temp": 68, "gpu_power": 180},
        "totals": {"requests": 3, "output_tokens": 256},
    }


    class ReusableServer(http.server.ThreadingHTTPServer):
        allow_reuse_address = True


    class Handler(http.server.BaseHTTPRequestHandler):
        def _json(self, code: int, payload: dict):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._json(200, {"status": "ok", "engine": args.engine_name})
                return
            if path == "/v1/models":
                self._json(200, {"object": "list", "data": [{"id": args.engine_name}]})
                return
            if path == "/metrics":
                payload = DEFAULT_METRICS
                if args.metrics_file and os.path.exists(args.metrics_file):
                    with open(args.metrics_file, encoding="utf-8") as fh:
                        payload = json.load(fh)
                self._json(200, payload)
                return
            self._json(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            self._json(
                200,
                {
                    "id": "stub",
                    "engine": args.engine_name,
                    "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                },
            )

        def log_message(self, _fmt, *_args):
            pass


    server = ReusableServer((args.host, args.port), Handler)


    def _stop(_sig, _frame):
        threading.Thread(target=server.shutdown, daemon=True).start()


    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    server.serve_forever()
    server.server_close()
  '';

  stubStrataPkg = pkgs.runCommand "stub-strata-sm75" { } ''
    mkdir -p $out/bin $out/share/strata/data $out/share/strata/serve
    cat > $out/bin/strata <<'EOF'
    #!${pkgs.bash}/bin/bash
    exit 0
    EOF
    chmod +x $out/bin/strata
    : > $out/share/strata/data/expert-profile.bin
    cat > $out/share/strata/serve/server.py <<'EOF'
    import os
    import sys

    os.execv(
        sys.executable,
        [
            sys.executable,
            "${stubServerScript}",
            "--engine-name",
            "strata",
            "--metrics-file",
            "/run/strata-mock-metrics.json",
            *sys.argv[1:],
        ],
    )
    EOF
  '';

  stubInferPkg = pkgs.writeShellScriptBin "ti-server" ''
    exec ${pkgs.python3}/bin/python3 ${stubServerScript} --engine-name tiberius-infer "$@"
  '';

  mkStubQwen38 =
    {
      nvidiaPackage ? null,
    }:
    pkgs.runCommand "stub-qwen38-sm75"
      {
        passthru = {
          inherit nvidiaPackage;
        };
      }
      ''
        mkdir -p $out/bin
        cat > $out/bin/qwen38-sm75-prepare <<'EOF'
        #!${pkgs.bash}/bin/bash
        set -euo pipefail
        mkdir -p "''${1:-/persist/qwen38-sm75}"
        EOF
        cat > $out/bin/qwen38-sm75-prepare-uncensored <<'EOF'
        #!${pkgs.bash}/bin/bash
        exit 0
        EOF
        cat > $out/bin/qwen38-sm75-serve <<'EOF'
        #!${pkgs.bash}/bin/bash
        exec ${pkgs.python3}/bin/python3 ${stubServerScript} --engine-name qwen38 "$@"
        EOF
        chmod +x $out/bin/qwen38-sm75-prepare $out/bin/qwen38-sm75-prepare-uncensored $out/bin/qwen38-sm75-serve
      '';

  stubQwen38Pkg = lib.makeOverridable mkStubQwen38 { };
in
{
  vm-tiberius-gpu-lanes = pkgs.testers.runNixOSTest {
    name = "vm-tiberius-gpu-lanes";

    node.pkgs = lib.mkForce (
      pkgs
      // {
        qwen38-sm75 = stubQwen38Pkg;
      }
    );

    nodes.tiberius = {
      imports = [
        stubNvidiaModule
        ../profiles/nixos/strata.nix
        ../profiles/nixos/strata-telemetry.nix
        ../profiles/nixos/tiberius-infer.nix
        ../profiles/nixos/tiberius-qwen38.nix
      ];

      virtualisation = {
        cores = 1;
        memorySize = 1024;
      };

      networking = {
        hostName = "tiberius";
        extraHosts = ''
          127.0.0.2 pius
        '';
      };

      # Satisfy profiles asserting NVIDIA driver selection without pulling
      # unfree kernel modules into the offline VM test closure (beats qemu-vm's
      # priority-10 mkVMOverride [ "modesetting" ]).
      services.xserver.videoDrivers = lib.mkOverride 5 [ "nvidia" ];

      # Missing Optane mount at boot exercises WantsMountsFor non-deadlock
      # and automatic Restart=on-failure recovery once the mount appears.
      fileSystems."/optane-pool" = {
        device = "/dev/disk/by-label/missing-optane-test";
        fsType = "ext4";
        options = [
          "nofail"
          "x-systemd.device-timeout=2"
        ];
      };

      services = {
        tiberius-strata = {
          enable = true;
          package = stubStrataPkg;
          lane = "gsq-rco-iq3_s";
          context = 262144;
          kv = "int8";
          hostTierGib = 0.0;
          mmapExperts = false;
          conversationCacheMib = 16384;
          parallel = 1;
          port = 8080;
          mountOptane = false;
          formatOptane = false;
        };

        tiberius-strata-telemetry = {
          enable = true;
          dataDir = "/persist/strata/metrics";
          interval = "2s";
        };

        tiberius-infer = {
          enable = true;
          package = stubInferPkg;
          model = "sq128";
          draftMode = "dfly2";
          host = "0.0.0.0";
          port = 8080;
        };

        tiberius-qwen38.enable = true;
      };

      systemd.services = {
        # Match tiberius boot state: strata is default, infer/qwen38 are manual lanes.
        tiberius-infer.wantedBy = lib.mkForce [ ];
        tiberius-strata.serviceConfig.RestartSec = lib.mkForce "2s";
        tiberius-strata-lease.serviceConfig.RestartSec = lib.mkForce "1s";
        tiberius-strata-telemetry.environment.STRATA_TELEMETRY_BOOT_DELAY = lib.mkForce "1s";
      };

      environment.systemPackages = [
        pkgs.curl
        pkgs.jq
      ];

      system.stateVersion = "25.11";
    };

    testScript = ''
      import json

      def assert_health(port, expected_engine):
          tiberius.wait_until_succeeds(
              f"curl -fsS --max-time 5 http://127.0.0.1:{port}/health | jq -e '.status == \"ok\" and .engine == \"{expected_engine}\"'",
              timeout=30,
          )

      try:
          with subtest("missing mount with WantsMountsFor does not deadlock boot"):
              tiberius.wait_for_unit("multi-user.target", timeout=120)
              tiberius.wait_for_unit("tiberius-strata-telemetry.service", timeout=60)
              unit_text = tiberius.succeed("systemctl cat tiberius-strata.service")
              assert "WantsMountsFor=" in unit_text and "RequiresMountsFor=" not in unit_text
              result = tiberius.succeed("systemctl show tiberius-strata.service -P Result").strip()
              assert result != "dependency", f"WantsMountsFor must not fail with dependency result, got {result}"

              tiberius.wait_until_succeeds(
                  "ls /persist/strata/metrics/*.jsonl >/dev/null 2>&1 && "
                  "grep -q '\"state\":\"down\"' /persist/strata/metrics/*.jsonl",
                  timeout=30,
              )

          with subtest("late /optane-pool mount lets strata recover and telemetry record metrics"):
              tiberius.succeed(
                  "mkdir -p /optane-pool /optane/strata-data/dflash2 /persist/qwen38-sm75",
                  "mount -t tmpfs tmpfs /optane-pool",
                  "mkdir -p /optane-pool/packs/iq3_s /optane-pool/models/qwen38-gsq-rco /optane-pool/models/hy4-flash",
                  "touch /optane-pool/packs/iq3_s/experts.bin",
                  "touch /optane-pool/models/qwen38-gsq-rco/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
                  "touch /optane-pool/models/qwen38-gsq-rco/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf",
                  "touch /optane-pool/models/hy4-flash/Hy4-Flash-SQ-128.strata",
                  "touch /optane-pool/models/hy4-flash/Hy4-Flash-Engram-Q8.strata",
                  "touch /optane-pool/hy4-expert-profile.bin",
              )

              tiberius.wait_for_unit("tiberius-strata.service", timeout=45)
              tiberius.succeed("systemctl is-active tiberius-strata-lease.service || systemctl start tiberius-strata-lease.service")
              tiberius.wait_for_unit("tiberius-strata-lease.service", timeout=30)

              assert_health(8081, "strata")
              assert_health(8080, "strata")
              assert tiberius.succeed("curl -sS -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/settings").strip() == "404"

              tiberius.wait_until_succeeds(
                  "grep -q '\"state\":\"generating\"' /persist/strata/metrics/*.jsonl",
                  timeout=30,
              )
              raw_lines = tiberius.succeed("cat /persist/strata/metrics/*.jsonl").strip().splitlines()
              parsed = [json.loads(line) for line in raw_lines]
              assert any(row.get("state") == "down" for row in parsed)
              assert any(row.get("state") == "generating" and row.get("tok_s_mean") == 52.0 for row in parsed)

              hot_metrics = {
                  "live": {"state": "generating", "tok_s": 50.0, "tok_s_mean": 50.0},
                  "engine": {"expert_slots": 64, "vram_free_mib": 1400},
                  "conversation_cache": {"parks": 1, "restores": 1, "evictions": 0},
                  "hardware": {"gpu_temp": 85, "gpu_power": 265},
                  "totals": {"requests": 4, "output_tokens": 512},
              }
              tiberius.succeed(f"cat > /run/strata-mock-metrics.json <<'EOF'\n{json.dumps(hot_metrics)}\nEOF")
              tiberius.wait_until_succeeds(
                  "journalctl -t strata-telemetry --no-pager | grep -qF 'GPU temp 85 C is at or above 82 C'",
                  timeout=30,
              )

          with subtest("starting tiberius-infer stops both strata and strata-lease cleanly"):
              tiberius.succeed("systemctl start tiberius-infer.service")
              tiberius.wait_for_unit("tiberius-infer.service", timeout=30)
              tiberius.wait_until_succeeds("test \"$(systemctl is-active tiberius-strata.service || true)\" = inactive", timeout=15)
              tiberius.wait_until_succeeds("test \"$(systemctl is-active tiberius-strata-lease.service || true)\" = inactive", timeout=15)
              assert_health(8080, "tiberius-infer")

          with subtest("switching back to strata restores upstream :8081 and lease proxy :8080"):
              tiberius.succeed("systemctl start tiberius-strata.service tiberius-strata-lease.service")
              tiberius.wait_for_unit("tiberius-strata.service", timeout=30)
              tiberius.wait_for_unit("tiberius-strata-lease.service", timeout=30)
              tiberius.wait_until_succeeds("test \"$(systemctl is-active tiberius-infer.service || true)\" = inactive", timeout=15)
              assert_health(8081, "strata")
              assert_health(8080, "strata")

          with subtest("starting tiberius-qwen38 stops both strata and strata-lease cleanly"):
              tiberius.succeed("systemctl start tiberius-qwen38.service")
              tiberius.wait_for_unit("tiberius-qwen38.service", timeout=30)
              tiberius.wait_until_succeeds("test \"$(systemctl is-active tiberius-strata.service || true)\" = inactive", timeout=15)
              tiberius.wait_until_succeeds("test \"$(systemctl is-active tiberius-strata-lease.service || true)\" = inactive", timeout=15)
              assert_health(8080, "qwen38")

              tiberius.succeed("systemctl start tiberius-strata.service tiberius-strata-lease.service")
              tiberius.wait_for_unit("tiberius-strata.service", timeout=30)
              tiberius.wait_for_unit("tiberius-strata-lease.service", timeout=30)
              tiberius.wait_until_succeeds("test \"$(systemctl is-active tiberius-qwen38.service || true)\" = inactive", timeout=15)
              assert_health(8081, "strata")
              assert_health(8080, "strata")
      except Exception:
          print(tiberius.succeed("systemctl --no-pager --full status tiberius-strata.service tiberius-strata-lease.service tiberius-strata-telemetry.service tiberius-infer.service tiberius-qwen38.service || true"))
          print(tiberius.succeed("journalctl --no-pager -u tiberius-strata.service -u tiberius-strata-lease.service -u tiberius-strata-telemetry.service -u tiberius-infer.service -u tiberius-qwen38.service -n 200 || true"))
          print(tiberius.succeed("ss -ltnp || true"))
          raise
    '';
  };
}
