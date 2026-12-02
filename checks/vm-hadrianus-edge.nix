{
  pkgs,
  lib,
  blockyPackage ? pkgs.unstable.blocky,
}:

let
  bastionPublicIp = "198.51.100.1";
  probeClientIp = "198.51.100.2";
  bastionTailnetIp = "100.103.78.39";
  piusTailnetIp = "100.121.87.116";
  blockyAnswerIp = "198.51.100.10";
  unboundAnswerIp = "198.51.100.40";

  # Profiles assume agenix/impermanence modules from baseModules; declare only
  # the options they touch so the VM test runs without real secrets or persist.
  stubHostModules =
    { lib, ... }:
    {
      options = {
        environment.persistence = lib.mkOption {
          type = lib.types.attrsOf lib.types.anything;
          default = { };
        };
        age.secrets = lib.mkOption {
          type = lib.types.attrsOf (
            lib.types.submodule (
              { name, ... }:
              {
                freeformType = lib.types.attrsOf lib.types.anything;
                options.path = lib.mkOption {
                  type = lib.types.str;
                  default = "/run/test-secrets/${name}";
                };
              }
            )
          );
          default = { };
        };
      };
    };

  dnsStubScript = pkgs.writeText "vm-dns-stub.py" ''
    import socket
    import struct
    import sys
    import threading

    BIND_IP = sys.argv[1]
    BIND_PORT = int(sys.argv[2])
    ANSWER_IP = sys.argv[3]


    def parse_question(data: bytes):
        idx = 12
        labels = []
        while idx < len(data):
            length = data[idx]
            idx += 1
            if length == 0:
                break
            labels.append(data[idx : idx + length].decode("ascii", "replace"))
            idx += length
        qtype, qclass = struct.unpack("!HH", data[idx : idx + 4])
        return ".".join(labels).lower(), qtype, qclass, idx + 4


    def build_reply(data: bytes) -> bytes:
        txid, flags, _qd, _an, _ns, _ar = struct.unpack("!HHHHHH", data[:12])
        qname, qtype, qclass, qend = parse_question(data)
        question = data[12:qend]
        resp_flags = 0x8400 | (flags & 0x0100) | 0x0080
        if qname == "split-dns.vaz.one" and qtype == 1 and qclass == 1:
            answer = (
                b"\xc0\x0c"
                + struct.pack("!HHIH", 1, 1, 60, 4)
                + socket.inet_aton(ANSWER_IP)
            )
            return struct.pack("!HHHHHH", txid, resp_flags, 1, 1, 0, 0) + question + answer
        return struct.pack("!HHHHHH", txid, resp_flags, 1, 0, 0, 0) + question


    def serve_udp():
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((BIND_IP, BIND_PORT))
        while True:
            data, addr = sock.recvfrom(4096)
            if len(data) < 12:
                continue
            try:
                sock.sendto(build_reply(data), addr)
            except Exception:
                pass


    def handle_tcp(conn):
        try:
            raw_len = conn.recv(2)
            if len(raw_len) != 2:
                return
            length = struct.unpack("!H", raw_len)[0]
            data = b""
            while len(data) < length:
                chunk = conn.recv(length - len(data))
                if not chunk:
                    return
                data += chunk
            reply = build_reply(data)
            conn.sendall(struct.pack("!H", len(reply)) + reply)
        finally:
            conn.close()


    def serve_tcp():
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((BIND_IP, BIND_PORT))
        sock.listen(16)
        while True:
            conn, _addr = sock.accept()
            threading.Thread(target=handle_tcp, args=(conn,), daemon=True).start()


    threading.Thread(target=serve_tcp, daemon=True).start()
    serve_udp()
  '';

  piusHttpStubScript = pkgs.writeText "vm-pius-http-stub.py" ''
    import http.server
    import json
    import sys

    BIND_IP = sys.argv[1]
    BIND_PORT = int(sys.argv[2])


    class Handler(http.server.BaseHTTPRequestHandler):
        def _respond(self, code: int, payload: dict):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            host = self.headers.get("Host", "")
            auth = self.headers.get("Authorization", "")
            if host == "ott-rs.pius.internal" and self.path.startswith("/api/v1/"):
                if auth == "Bearer test-token":
                    self._respond(200, {"ok": True, "host": host, "path": self.path})
                else:
                    self._respond(401, {"error": "unauthorized"})
                return
            self._respond(200, {"ok": True, "host": host, "path": self.path})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            self.do_GET()

        def log_message(self, _fmt, *_args):
            pass


    server = http.server.ThreadingHTTPServer((BIND_IP, BIND_PORT), Handler)
    server.serve_forever()
  '';

  bastionTestCertVhosts =
    lib.genAttrs
      [
        "cloud.vaz.one"
        "jellyfin.vaz.one"
        "jellyseerr.vaz.one"
        "ott.vaz.one"
        "lisp.vaz.one"
      ]
      (_: {
        useACMEHost = lib.mkForce null;
        sslCertificate = "/run/test-certs/vaz.one.crt";
        sslCertificateKey = "/run/test-certs/vaz.one.key";
      });
in
{
  vm-hadrianus-edge = pkgs.testers.runNixOSTest {
    name = "vm-hadrianus-edge";

    node.specialArgs = {
      self = ../.;
    };

    nodes = {
      piusStub = {
        virtualisation = {
          cores = 1;
          memorySize = 512;
          vlans = [
            1
            2
          ];
        };

        networking = {
          hostName = "piusStub";
          useDHCP = false;
          firewall.enable = false;
          interfaces = {
            eth1.ipv4.addresses = [
              {
                address = probeClientIp;
                prefixLength = 24;
              }
            ];
            eth2.ipv4.addresses = [
              {
                address = piusTailnetIp;
                prefixLength = 10;
              }
            ];
          };
        };

        systemd.services = {
          pius-http-stub = {
            description = "Mock pius HTTP upstream for bastion tests";
            wantedBy = [ "multi-user.target" ];
            after = [ "network.target" ];
            serviceConfig = {
              Type = "simple";
              ExecStart = "${pkgs.python3}/bin/python3 ${piusHttpStubScript} ${piusTailnetIp} 80";
            };
          };

          pius-dns-blocky = {
            description = "Offline DNS upstream for blocky";
            wantedBy = [ "multi-user.target" ];
            after = [ "network.target" ];
            serviceConfig = {
              Type = "simple";
              ExecStart = "${pkgs.python3}/bin/python3 ${dnsStubScript} ${piusTailnetIp} 5353 ${blockyAnswerIp}";
            };
          };

          pius-dns-unbound = {
            description = "Offline DNS upstream for unbound";
            wantedBy = [ "multi-user.target" ];
            after = [ "network.target" ];
            serviceConfig = {
              Type = "simple";
              ExecStart = "${pkgs.python3}/bin/python3 ${dnsStubScript} ${piusTailnetIp} 5354 ${unboundAnswerIp}";
            };
          };
        };

        environment.systemPackages = [
          pkgs.curl
          pkgs.jq
        ];

        system.stateVersion = "25.11";
      };

      bastion = {
        imports = [
          stubHostModules
          ../profiles/nixos/dns/blocky-doq.nix
          ../profiles/nixos/fail2ban.nix
          ../profiles/nixos/nginx/bastion.nix
        ];

        virtualisation = {
          cores = 2;
          memorySize = 2048;
          vlans = [
            1
            2
          ];
        };

        networking = {
          hostName = "bastion";
          useDHCP = false;
          firewall.enable = true;
          interfaces = {
            eth1.ipv4.addresses = [
              {
                address = bastionPublicIp;
                prefixLength = 24;
              }
            ];
            eth2.ipv4.addresses = [
              {
                address = bastionTailnetIp;
                prefixLength = 10;
              }
            ];
          };
        };

        services = {
          blocky = {
            package = blockyPackage;
            settings = {
              conditional.mapping = lib.mkForce { };
              upstreams.groups.default = lib.mkForce [ "${piusTailnetIp}:5353" ];
            };
          };

          kresd.enable = lib.mkForce false;

          unbound = {
            enable = true;
            resolveLocalQueries = false;
            enableRootTrustAnchor = false;
            settings = {
              server = {
                interface = [ "127.0.0.4" ];
                access-control = [ "127.0.0.0/8 allow" ];
                prefetch = true;
                hide-identity = true;
                hide-version = true;
                domain-insecure = [ "." ];
              };
              forward-zone = [
                {
                  name = ".";
                  forward-addr = [ "${piusTailnetIp}@5354" ];
                }
              ];
            };
          };

          redis.servers.rspamd = {
            enable = true;
            bind = "127.0.0.1";
            port = 6380;
          };

          rspamd = {
            enable = true;
            postfix.enable = true;
            locals = {
              "options.inc".text = ''
                dns {
                  nameserver = ["127.0.0.4"];
                }
              '';
              "redis.conf".text = ''
                servers = "127.0.0.1:6380";
              '';
              "classifier-bayes.conf".text = ''
                store_tokens = true;
                backend = "redis";
              '';
            };
          };

          postfix = {
            enable = true;
            settings.main = {
              myhostname = "mail.vaz.one";
              mydomain = "vaz.one";
              inet_interfaces = "loopback-only";
              mynetworks = [
                "127.0.0.0/8"
                "[::1]/128"
              ];
            };
          };

          nginx.virtualHosts = bastionTestCertVhosts;
        };

        environment.etc."postfix-resolv.conf".text = ''
          nameserver 127.0.0.4
          options edns0 trust-ad
        '';

        systemd.services = {
          test-edge-fixtures = {
            description = "Generate offline test TLS cert, htpasswd, and OTT update fixture";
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
              install -d -m 0750 -o root -g nginx /run/test-certs /run/test-secrets
              ${pkgs.openssl}/bin/openssl req -x509 -newkey rsa:2048 -nodes \
                -keyout /run/test-certs/vaz.one.key \
                -out /run/test-certs/vaz.one.crt \
                -days 1 -subj "/CN=*.vaz.one" \
                -addext "subjectAltName=DNS:*.vaz.one,DNS:vaz.one" >/dev/null 2>&1
              chown root:nginx /run/test-certs/vaz.one.key /run/test-certs/vaz.one.crt
              chmod 0640 /run/test-certs/vaz.one.key
              chmod 0644 /run/test-certs/vaz.one.crt

              ${pkgs.apacheHttpd}/bin/htpasswd -nbB testuser testpass > /run/test-secrets/lispCorpusShareHtpasswd
              chown root:nginx /run/test-secrets/lispCorpusShareHtpasswd
              chmod 0440 /run/test-secrets/lispCorpusShareHtpasswd

              install -d -m 0755 -o root -g nginx /var/www/ott.vaz.one /var/www/ott.vaz.one/app
              printf '{"version":"1.0.0"}\n' > /var/www/ott.vaz.one/app/latest.json
              printf 'forbidden\n' > /var/www/ott.vaz.one/secret
              chmod 0644 /var/www/ott.vaz.one/app/latest.json /var/www/ott.vaz.one/secret
            '';
          };

          # Mirror profiles/nixos/mail.nix unit resilience and resolver isolation.
          postfix = {
            requires = [ "rspamd.service" ];
            after = [
              "rspamd.service"
              "systemd-resolved.service"
            ];
            wantedBy = [
              "multi-user.target"
              "rspamd.service"
            ];
            serviceConfig = {
              BindReadOnlyPaths = [
                "/etc/postfix-resolv.conf:/run/systemd/resolve/stub-resolv.conf"
              ];
              OOMScoreAdjust = -800;
              ManagedOOMPreference = "avoid";
            };
          };

          rspamd = {
            requires = [ "redis-rspamd.service" ];
            after = [
              "redis-rspamd.service"
              "blocky.service"
              "unbound.service"
            ];
            wants = [
              "blocky.service"
              "unbound.service"
            ];
            startLimitIntervalSec = 0;
            serviceConfig = {
              OOMScoreAdjust = -800;
              ManagedOOMPreference = "avoid";
              RestartSec = "2s";
            };
          };

          redis-rspamd.serviceConfig = {
            Restart = "always";
            RestartSec = "2s";
            OOMScoreAdjust = -800;
            ManagedOOMPreference = "avoid";
          };
        };

        environment.systemPackages = [
          pkgs.curl
          pkgs.dnsutils
          pkgs.jq
          pkgs.netcat
          pkgs.util-linux
        ];

        system.stateVersion = "25.11";
      };
    };

    testScript = ''
      import json

      try:
          # Boot piusStub first so blocky's startup upstream probe sees live DNS/HTTP listeners.
          piusStub.start()
          piusStub.wait_for_unit("multi-user.target", timeout=120)
          for unit in [
              "pius-http-stub.service",
              "pius-dns-blocky.service",
              "pius-dns-unbound.service",
          ]:
              piusStub.wait_for_unit(unit, timeout=60)
          piusStub.wait_until_succeeds("ss -ltn | grep -F '${piusTailnetIp}:80'", timeout=30)
          piusStub.wait_until_succeeds("ss -lun | grep -F '${piusTailnetIp}:5353'", timeout=30)
          piusStub.wait_until_succeeds("ss -ltn | grep -F '${piusTailnetIp}:5353'", timeout=30)
          piusStub.wait_until_succeeds("ss -lun | grep -F '${piusTailnetIp}:5354'", timeout=30)
          piusStub.wait_until_succeeds("ss -ltn | grep -F '${piusTailnetIp}:5354'", timeout=30)

          bastion.start()
          for unit in [
              "systemd-resolved.service",
              "blocky.service",
              "unbound.service",
              "redis-rspamd.service",
              "rspamd.service",
              "postfix.service",
              "nginx.service",
              "fail2ban.service",
          ]:
              bastion.wait_for_unit(unit, timeout=180)

          with subtest("blocky and unbound coexist on port 53 with split resolution"):
              bastion.wait_until_succeeds("ss -lun | grep -F '127.0.0.1:53'", timeout=30)
              bastion.wait_until_succeeds("ss -lun | grep -F '127.0.0.4:53'", timeout=30)
              assert bastion.succeed("dig +short +time=3 @127.0.0.1 split-dns.vaz.one A").strip() == "${blockyAnswerIp}"
              assert bastion.succeed("dig +short +time=3 @127.0.0.4 split-dns.vaz.one A").strip() == "${unboundAnswerIp}"
              assert bastion.succeed("dig +short +time=3 split-dns.vaz.one A").strip() == "${blockyAnswerIp}"

              postfix_pid = bastion.succeed("systemctl show -p MainPID --value postfix.service").strip()
              assert postfix_pid.isdigit() and int(postfix_pid) > 1
              bastion.succeed(
                  f"nsenter -t {postfix_pid} -m grep -Fx 'nameserver 127.0.0.4' /run/systemd/resolve/stub-resolv.conf"
              )
              ns_answer = bastion.succeed(
                  f"nsenter -t {postfix_pid} -m dig +short +time=3 split-dns.vaz.one A"
              ).strip()
              assert ns_answer == "${unboundAnswerIp}", f"expected postfix namespace to resolve via unbound, got {ns_answer!r}"

          with subtest("mail stack OOM kill recovery on redis-rspamd and rspamd"):
              smtp_probe = (
                  "${pkgs.python3}/bin/python3 -c "
                  "\"import socket; "
                  "s = socket.create_connection(('127.0.0.1', 25), timeout=5); "
                  "b = s.recv(1024).decode('ascii', 'replace'); "
                  "assert b.startswith('220 '), repr(b); "
                  "s.sendall(b'QUIT' + bytes([13, 10])); "
                  "s.recv(1024); s.close()\""
              )
              bastion.wait_until_succeeds("ss -ltn | grep -F '127.0.0.1:25'", timeout=30)
              bastion.succeed(smtp_probe)

              redis_pid_before = bastion.succeed("systemctl show -p MainPID --value redis-rspamd.service").strip()
              bastion.succeed("systemctl kill -s KILL redis-rspamd.service")
              bastion.wait_until_succeeds(
                  f"pid=$(systemctl show -p MainPID --value redis-rspamd.service); "
                  f"test \"$(systemctl is-active redis-rspamd.service)\" = active && test \"$pid\" != '{redis_pid_before}' && test \"$pid\" != 0",
                  timeout=60,
              )
              bastion.wait_for_unit("rspamd.service", timeout=60)
              bastion.wait_for_unit("postfix.service", timeout=60)
              bastion.wait_until_succeeds(smtp_probe, timeout=30)

              rspamd_pid_before = bastion.succeed("systemctl show -p MainPID --value rspamd.service").strip()
              bastion.succeed("systemctl kill -s KILL rspamd.service")
              bastion.wait_until_succeeds(
                  f"pid=$(systemctl show -p MainPID --value rspamd.service); "
                  f"test \"$(systemctl is-active rspamd.service)\" = active && test \"$pid\" != '{rspamd_pid_before}' && test \"$pid\" != 0",
                  timeout=60,
              )
              bastion.wait_for_unit("postfix.service", timeout=60)
              bastion.wait_until_succeeds(smtp_probe, timeout=30)

          with subtest("nginx bastion enforces auth, method, traversal, and Host rewrite"):
              bastion.wait_until_succeeds("ss -ltn | grep -F ':443'", timeout=30)

              def https_code(host, path, method="GET", extra=""):
                  return bastion.succeed(
                      f"curl -ksS --path-as-is --resolve {host}:443:127.0.0.1 "
                      f"-X {method} {extra} -o /tmp/edge-resp.body -w '%{{http_code}}' "
                      f"https://{host}{path}"
                  ).strip()

              assert https_code("ott.vaz.one", "/api/v1/status") == "401"
              assert https_code("ott.vaz.one", "/api/v1/status", method="PUT", extra="-H 'Authorization: Bearer test-token'") == "405"
              assert https_code("ott.vaz.one", "/app/../secret", extra="-H 'Authorization: Bearer test-token'") == "404"
              assert https_code("ott.vaz.one", "/app/evil.sh", extra="-H 'Authorization: Bearer test-token'") == "404"

              assert https_code("ott.vaz.one", "/api/v1/status", extra="-H 'Authorization: Bearer test-token'") == "200"
              api_body = json.loads(bastion.succeed("cat /tmp/edge-resp.body"))
              assert api_body["ok"] is True and api_body["host"] == "ott-rs.pius.internal"

              assert https_code("ott.vaz.one", "/app/latest.json") == "401"
              assert https_code("ott.vaz.one", "/app/latest.json", extra="-H 'Authorization: Bearer test-token'") == "200"
              app_body = json.loads(bastion.succeed("cat /tmp/edge-resp.body"))
              assert app_body["version"] == "1.0.0"

              assert https_code("lisp.vaz.one", "/") == "401"
              assert https_code("lisp.vaz.one", "/", extra="-u testuser:testpass") == "200"

          with subtest("fail2ban nginx-probe journald filter bans repeated /.env probes"):
              bastion.succeed("test 0 -eq $(fail2ban-client get nginx-probe banned ${probeClientIp})")
              for _ in range(3):
                  code = piusStub.succeed(
                      "curl -ksS --connect-timeout 5 --resolve ott.vaz.one:443:${bastionPublicIp} "
                      "-o /dev/null -w '%{http_code}' https://ott.vaz.one/.env"
                  ).strip()
                  assert code == "404", f"expected 404 on /.env probe, got {code}"

              bastion.wait_until_succeeds(
                  "test 1 -eq $(fail2ban-client get nginx-probe banned ${probeClientIp})",
                  timeout=60,
              )
              piusStub.fail(
                  "curl -ksS --connect-timeout 3 --max-time 5 --resolve ott.vaz.one:443:${bastionPublicIp} https://ott.vaz.one/"
              )
      except Exception:
          print(bastion.succeed("systemctl --no-pager --full status blocky.service unbound.service redis-rspamd.service rspamd.service postfix.service nginx.service fail2ban.service || true"))
          print(bastion.succeed("journalctl --no-pager -u nginx.service -u fail2ban.service -u rspamd.service -u postfix.service -n 200 || true"))
          print(bastion.succeed("fail2ban-client status nginx-probe || true"))
          print(bastion.succeed("ss -ltnup || true"))
          raise
    '';
  };
}
