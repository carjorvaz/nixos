{
  pkgs,
  lib,
}:

let
  machineLanIp = "198.51.100.10";

  stubImpermanence =
    { lib, ... }:
    {
      options.environment.persistence = lib.mkOption {
        type = lib.types.attrsOf lib.types.anything;
        default = { };
      };
    };

  mockEngineScript = pkgs.writeText "vm-searx-mock-engine.py" ''
    import http.server
    import json
    import sys
    import urllib.parse

    BIND_IP = sys.argv[1]
    BIND_PORT = int(sys.argv[2])


    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            query = (qs.get("q") or [""])[0]
            payload = {
                "results": [
                    {
                        "url": "https://nix.dev/manual/nix/stable",
                        "title": f"NixOS Fixture: {query}",
                        "content": "Deterministic offline search result for NixOS VM test.",
                    },
                    {
                        "url": "https://docs.searxng.org/admin/settings/",
                        "title": "SearXNG Loopback Fixture",
                        "content": "Local mock upstream engine response.",
                    },
                ]
            }
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _fmt, *_args):
            pass


    http.server.ThreadingHTTPServer((BIND_IP, BIND_PORT), Handler).serve_forever()
  '';

  nonLoopbackProbeScript = pkgs.writeText "vm-non-loopback-probe.py" ''
    import http.server
    import json
    import sys

    BIND_IP = sys.argv[1]
    BIND_PORT = int(sys.argv[2])


    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"ok": True, "scope": "non-loopback"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _fmt, *_args):
            pass


    http.server.ThreadingHTTPServer((BIND_IP, BIND_PORT), Handler).serve_forever()
  '';

  tailscaleAuthDenyScript = pkgs.writeText "vm-tailscale-auth-deny.py" ''
    import os
    import socket

    if os.environ.get("LISTEN_FDS") == "1":
        srv = socket.fromfd(3, socket.AF_UNIX, socket.SOCK_STREAM)
    else:
        sock_path = "/run/tailscale-nginx-auth/tailscale-nginx-auth.sock"
        if os.path.exists(sock_path):
            os.unlink(sock_path)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(sock_path)
        srv.listen(16)

    while True:
        conn, _addr = srv.accept()
        try:
            conn.settimeout(2.0)
            conn.recv(4096)
            conn.sendall(
                b"HTTP/1.1 401 Unauthorized\r\n"
                b"Content-Type: text/plain\r\n"
                b"Content-Length: 12\r\n"
                b"Connection: close\r\n\r\n"
                b"unauthorized"
            )
        except OSError:
            pass
        finally:
            conn.close()
  '';

  stubOpenWebuiServer = pkgs.writeText "vm-open-webui-stub.py" ''
    import argparse
    import http.server
    import json
    import os
    import pathlib
    import signal
    import threading
    import urllib.parse
    import urllib.request

    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", nargs="?")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=11111)
    args, _unknown = parser.parse_known_args()

    data_dir = pathlib.Path(os.environ.get("DATA_DIR", "/var/lib/open-webui/data"))
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "started").write_text("ok\n", encoding="utf-8")


    class Handler(http.server.BaseHTTPRequestHandler):
        def _json(self, code: int, payload: dict):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/health":
                self._json(
                    200,
                    {
                        "status": "ok",
                        "host": args.host,
                        "port": args.port,
                        "webui_auth": os.environ.get("WEBUI_AUTH"),
                        "searxng_query_url": os.environ.get("SEARXNG_QUERY_URL"),
                    },
                )
                return
            if parsed.path == "/api/search":
                qs = urllib.parse.parse_qs(parsed.query)
                query = (qs.get("q") or ["nixos"])[0]
                template = os.environ["SEARXNG_QUERY_URL"]
                url = template.replace("<query>", urllib.parse.quote_plus(query))
                if "format=json" not in url:
                    sep = "&" if "?" in url else "?"
                    url = f"{url}{sep}format=json"
                req = urllib.request.Request(url, headers={"Accept": "application/json"})
                with urllib.request.urlopen(req, timeout=10) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                self._json(200, data)
                return
            self._json(404, {"error": "not found"})

        def log_message(self, _fmt, *_args):
            pass


    server = http.server.ThreadingHTTPServer((args.host, args.port), Handler)


    def _stop(_sig, _frame):
        threading.Thread(target=server.shutdown, daemon=True).start()


    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    server.serve_forever()
    server.server_close()
  '';

  stubOpenWebuiPkg = pkgs.writeShellScriptBin "open-webui" ''
    exec ${pkgs.python3}/bin/python3 ${stubOpenWebuiServer} "$@"
  '';

  testCertVhosts =
    lib.genAttrs
      [
        "searx.vaz.ovh"
        "chat.vaz.ovh"
      ]
      (_: {
        useACMEHost = lib.mkForce null;
        sslCertificate = "/run/test-certs/vaz.ovh.crt";
        sslCertificateKey = "/run/test-certs/vaz.ovh.key";
      });
in
{
  vm-openwebui-searx = pkgs.testers.runNixOSTest {
    name = "vm-openwebui-searx";

    # profiles/nixos/open-webui.nix reads pkgs.unstable.open-webui directly;
    # provide the lightweight loopback fixture via node.pkgs so the check
    # evaluates without the host unstable overlay or heavy ML dependencies.
    node.pkgs = lib.mkForce (
      pkgs
      // {
        unstable = {
          open-webui = stubOpenWebuiPkg;
        };
      }
    );

    nodes.machine = {
      imports = [
        stubImpermanence
        ../modules/nixos/homer-entries.nix
        ../profiles/nixos/searx.nix
        ../profiles/nixos/open-webui.nix
      ];

      virtualisation = {
        cores = 2;
        memorySize = 2048;
        vlans = [ 1 ];
      };

      networking = {
        hostName = "machine";
        useDHCP = false;
        firewall.enable = false;
        interfaces.eth1.ipv4.addresses = [
          {
            address = machineLanIp;
            prefixLength = 24;
          }
        ];
      };

      services = {
        # Disable tailscaled offline; tailscale-nginx-auth stub denies non-tailnet traffic.
        tailscale.enable = lib.mkForce false;

        nginx = {
          tailscaleAuth.expectedTailnet = "tail01b8d.ts.net";
          virtualHosts = testCertVhosts;
        };

        searx.settings = {
          use_default_settings = lib.mkForce {
            engines.keep_only = [ "startpage" ];
          };
          outgoing = {
            request_timeout = 2.0;
            max_request_timeout = 3.0;
          };
          engines = lib.mkForce [
            {
              name = "startpage";
              disabled = true;
            }
            {
              name = "localfixture";
              engine = "json_engine";
              shortcut = "lf";
              categories = [
                "general"
                "web"
              ];
              disabled = false;
              enable_http = true;
              search_url = "http://127.0.0.1:18080/search?q={query}";
              results_query = "results";
              url_query = "url";
              title_query = "title";
              content_query = "content";
            }
          ];
        };
      };

      systemd.services = {
        searx-mock-engine = {
          description = "Deterministic local JSON upstream engine for SearXNG";
          wantedBy = [ "multi-user.target" ];
          before = [ "searx.service" ];
          serviceConfig = {
            Type = "simple";
            ExecStart = "${pkgs.python3}/bin/python3 ${mockEngineScript} 127.0.0.1 18080";
          };
        };

        non-loopback-egress-target = {
          description = "Non-loopback HTTP listener to verify searx-health IPAddressDeny";
          wantedBy = [ "multi-user.target" ];
          after = [ "network.target" ];
          serviceConfig = {
            Type = "simple";
            ExecStart = "${pkgs.python3}/bin/python3 ${nonLoopbackProbeScript} ${machineLanIp} 18081";
          };
        };

        test-vaz-ovh-cert = {
          description = "Generate offline self-signed TLS cert for vaz.ovh vhosts";
          wantedBy = [
            "nginx.service"
            "multi-user.target"
          ];
          before = [ "nginx.service" ];
          serviceConfig = {
            Type = "oneshot";
            RemainAfterExit = true;
          };
          script = ''
            set -euo pipefail
            install -d -m 0750 -o root -g nginx /run/test-certs
            ${pkgs.openssl}/bin/openssl req -x509 -newkey rsa:2048 -nodes \
              -keyout /run/test-certs/vaz.ovh.key \
              -out /run/test-certs/vaz.ovh.crt \
              -days 1 -subj "/CN=*.vaz.ovh" \
              -addext "subjectAltName=DNS:*.vaz.ovh,DNS:vaz.ovh" >/dev/null 2>&1
            chown root:nginx /run/test-certs/vaz.ovh.key /run/test-certs/vaz.ovh.crt
            chmod 0640 /run/test-certs/vaz.ovh.key
            chmod 0644 /run/test-certs/vaz.ovh.crt
          '';
        };

        tailscale-nginx-auth.serviceConfig = {
          ExecStart = lib.mkForce "${pkgs.python3}/bin/python3 ${tailscaleAuthDenyScript}";
          BindPaths = lib.mkForce [ ];
        };
      };

      environment.systemPackages = [
        pkgs.curl
        pkgs.jq
        pkgs.python3
      ];

      system.stateVersion = "25.11";
    };

    testScript = ''
      import json
      import re

      try:
          with subtest("cold-boot ordering: searx-gen-secret -> searx-init -> searx"):
              for unit in [
                  "searx-mock-engine.service",
                  "non-loopback-egress-target.service",
                  "searx-init.service",
                  "searx.service",
                  "open-webui.service",
                  "nginx.service",
              ]:
                  machine.wait_for_unit(unit, timeout=180)

              machine.wait_until_succeeds("systemctl show searx-gen-secret.service -P Result | grep -Fx success", timeout=30)
              assert machine.succeed("stat -c '%a' /run/searx-secret").strip() == "400"
              secret_line = machine.succeed("cat /run/searx-secret").strip()
              assert re.fullmatch(r"SEARX_SECRET_KEY=[0-9a-f]{64}", secret_line), "unexpected /run/searx-secret format"
              machine.fail("grep -F '$SEARX_SECRET_KEY' /run/searx/settings.yml")

          with subtest("loopback-only binds, nginx tailnet gate, and open-webui -> searx search"):
              machine.wait_until_succeeds("ss -ltn | grep -F '127.0.0.1:8888'", timeout=60)
              machine.wait_until_succeeds("ss -ltn | grep -F '127.0.0.1:11111'", timeout=60)
              machine.fail("ss -ltn | grep -E '(0\\.0\\.0\\.0|\\*):8888\\b'")
              machine.fail("ss -ltn | grep -E '(0\\.0\\.0\\.0|\\*):11111\\b'")

              machine.fail("curl -fsS --connect-timeout 3 http://${machineLanIp}:8888/config")
              machine.fail("curl -fsS --connect-timeout 3 http://${machineLanIp}:11111/health")

              for host in ("searx.vaz.ovh", "chat.vaz.ovh"):
                  code = machine.succeed(
                      f"curl -ksS --resolve {host}:443:127.0.0.1 -o /dev/null -w '%{{http_code}}' https://{host}/"
                  ).strip()
                  assert code == "401", f"expected 401 behind tailscaleAuth on {host}, got {code}"

              webui_health = json.loads(machine.succeed("curl -fsS http://127.0.0.1:11111/health"))
              assert webui_health["status"] == "ok"
              assert webui_health["webui_auth"] == "False"
              assert webui_health["searxng_query_url"] == "http://127.0.0.1:8888/search?q=<query>"
              machine.succeed("test -f /var/lib/open-webui/data/started")

              search_data = json.loads(machine.succeed("curl -fsS 'http://127.0.0.1:11111/api/search?q=nixos'"))
              results = search_data.get("results", [])
              assert len(results) >= 1, f"expected searx results via open-webui, got {search_data}"
              assert any("nix.dev" in r.get("url", "") for r in results)

          with subtest("searx-health hardening, atomic 0640 health.json schema, and egress lock"):
              assert machine.succeed("systemctl show searx-health.service -P DynamicUser").strip() == "yes"
              assert machine.succeed("systemctl show searx-health.service -P ProtectSystem").strip() == "strict"
              ip_allow = machine.succeed("systemctl show searx-health.service -P IPAddressAllow").strip()
              ip_deny = machine.succeed("systemctl show searx-health.service -P IPAddressDeny").strip()
              assert "127.0.0.1/32" in ip_allow, f"unexpected IPAddressAllow: {ip_allow}"
              assert ip_deny == "any" or set(ip_deny.split()) == {"0.0.0.0/0", "::/0"}, f"unexpected IPAddressDeny: {ip_deny}"

              machine.systemctl("start --wait searx-health.service")
              assert machine.succeed("stat -c '%a' /var/lib/searx-health/health.json").strip() == "640"

              health = json.loads(machine.succeed("cat /var/lib/searx-health/health.json"))
              assert health["timestamp"].endswith("Z")
              assert health["config"]["ok"] is True
              assert isinstance(health["key_engine_enabled"], dict)
              assert "nixos wiki" in health["key_engine_enabled"]
              assert len(health["queries"]) == 3
              for entry in health["queries"]:
                  assert entry["ok"] is True, f"query failed: {entry}"
                  assert entry["result_count"] >= 1, f"empty query results: {entry}"
                  assert "localfixture" in entry["engine_counts"]
                  assert "nix.dev" in entry["top_domains"]
              assert health["unresponsive_engines"] == []

              # Verify kernel IPAddressAllow/IPAddressDeny blocks non-loopback egress.
              machine.wait_until_succeeds("curl -fsS http://${machineLanIp}:18081/ | jq -e '.ok == true'", timeout=30)
              sandbox_args = (
                  "systemd-run --wait --pipe "
                  "-p DynamicUser=yes -p ProtectSystem=strict "
                  "-p IPAddressAllow=127.0.0.1/32 -p IPAddressDeny=any "
                  "-p RestrictAddressFamilies=AF_INET"
              )
              machine.succeed(f"{sandbox_args} ${pkgs.curl}/bin/curl -fsS --max-time 5 http://127.0.0.1:8888/config >/dev/null")
              machine.fail(f"{sandbox_args} ${pkgs.curl}/bin/curl -fsS --connect-timeout 3 --max-time 5 http://${machineLanIp}:18081/")
      except Exception:
          print(machine.succeed("systemctl --no-pager --full status searx-gen-secret.service searx-init.service searx.service searx-health.service open-webui.service nginx.service tailscale-nginx-auth.service || true"))
          print(machine.succeed("journalctl --no-pager -u searx-gen-secret.service -u searx-init.service -u searx.service -u searx-health.service -u open-webui.service -u nginx.service -n 200 || true"))
          print(machine.succeed("ss -ltnp || true"))
          raise
    '';
  };
}
