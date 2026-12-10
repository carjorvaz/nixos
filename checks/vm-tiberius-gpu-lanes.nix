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
    import signal
    import threading

    parser = argparse.ArgumentParser()
    parser.add_argument("--engine-name", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model-id", default="qwen3.8-flash-next")
    args, _unknown = parser.parse_known_args()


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
                self._json(200, {"status": "ok", "engine": args.engine_name, "model": args.model_id, "loaded": True})
                return
            if path == "/v1/models":
                self._json(200, {"object": "list", "data": [{"id": args.model_id}]})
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
                    "model": args.model_id,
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

  stubInferPkg = pkgs.writeShellScriptBin "ti-server" ''
    exec ${pkgs.python3}/bin/python3 ${stubServerScript} --engine-name tiberius-infer "$@"
  '';
in
{
  vm-tiberius-gpu-lanes = pkgs.testers.runNixOSTest {
    name = "vm-tiberius-gpu-lanes";

    nodes.tiberius = {
      imports = [
        stubNvidiaModule
        ../profiles/nixos/tiberius-infer.nix
      ];

      virtualisation = {
        cores = 1;
        memorySize = 1024;
      };

      networking.hostName = "tiberius";

      # Satisfy profiles asserting NVIDIA driver selection without pulling
      # unfree kernel modules into the offline VM test closure.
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

      services.tiberius-infer = {
        enable = true;
        package = stubInferPkg;
        model = "qfn";
        draftMode = "dflash2";
        dflash2Path = "/optane-pool/dflash2/qwen3.8-flash-next-dflash2.q4_0-selq4.pack";
        dflash2MaxK = 7;
        maxSlots = 4;
        maxContext = 524288;
        kvQuant = "int8";
        kvGrow = true;
        hcQ8 = true;
        host = "0.0.0.0";
        port = 8080;
      };

      systemd.services.tiberius-infer.serviceConfig.RestartSec = lib.mkForce "2s";

      environment.systemPackages = [
        pkgs.curl
        pkgs.jq
      ];

      system.stateVersion = "26.05";
    };

    testScript = ''
      def assert_health(port):
          tiberius.wait_until_succeeds(
              f"curl -fsS --max-time 5 http://127.0.0.1:{port}/health | jq -e '.status == \"ok\" and .engine == \"tiberius-infer\" and .model == \"qwen3.8-flash-next\"'",
              timeout=30,
          )

      try:
          with subtest("missing mount with WantsMountsFor does not deadlock boot"):
              tiberius.wait_for_unit("multi-user.target", timeout=120)
              unit_text = tiberius.succeed("systemctl cat tiberius-infer.service")
              assert "WantsMountsFor=" in unit_text and "RequiresMountsFor=" not in unit_text
              result = tiberius.succeed("systemctl show tiberius-infer.service -P Result").strip()
              assert result != "dependency", f"WantsMountsFor must not fail with dependency result, got {result}"

          with subtest("late /optane-pool mount lets tiberius-infer auto-recover directly on :8080"):
              tiberius.succeed(
                  "mkdir -p /optane-pool",
                  "mount -t tmpfs tmpfs /optane-pool",
                  "mkdir -p /optane-pool/models/qwen38-gsq-rco /optane-pool/dflash2",
                  "touch /optane-pool/models/qwen38-gsq-rco/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
                  "touch /optane-pool/models/qwen38-gsq-rco/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf",
                  "touch /optane-pool/dflash2/qwen3.8-flash-next-dflash2.q4_0-selq4.pack",
                  "touch /optane-pool/qfn-expert-profile.bin",
              )

              tiberius.wait_for_unit("tiberius-infer.service", timeout=45)
              assert_health(8080)
              tiberius.succeed(
                  "curl -fsS --max-time 5 http://127.0.0.1:8080/v1/models | jq -e '.data[0].id == \"qwen3.8-flash-next\"'"
              )
              tiberius.succeed(
                  "curl -fsS --max-time 5 -X POST http://127.0.0.1:8080/v1/chat/completions -d '{}' | jq -e '.choices[0].message.content == \"ok\"'"
              )
              tiberius.fail("systemctl cat tiberius-infer-lease.service")

          with subtest("clean restart keeps direct :8080 service healthy"):
              tiberius.succeed("systemctl restart tiberius-infer.service")
              tiberius.wait_for_unit("tiberius-infer.service", timeout=30)
              assert_health(8080)
      except Exception:
          print(tiberius.succeed("systemctl --no-pager --full status tiberius-infer.service || true"))
          print(tiberius.succeed("journalctl --no-pager -u tiberius-infer.service -n 200 || true"))
          print(tiberius.succeed("ss -ltnp || true"))
          raise
    '';
  };
}
