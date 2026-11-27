{
  pkgs,
  lib,
  tiberius,
}:

let
  strataUnit = tiberius.config.systemd.units."tiberius-strata.service".text or "";
  prepareUnit = tiberius.config.systemd.units."strata-optane-prepare.service".text or "";
  leaseUnit = tiberius.config.systemd.units."tiberius-strata-lease.service".text or "";
  telemetryUnit = tiberius.config.systemd.units."tiberius-strata-telemetry.service".text or "";
  telemetryTimerUnit = tiberius.config.systemd.units."tiberius-strata-telemetry.timer".text or "";
  strataExecStart = tiberius.config.systemd.services.tiberius-strata.serviceConfig.ExecStart or "";
  fanQuietExec = toString (
    tiberius.config.systemd.services.tiberius-fan-quiet.serviceConfig.ExecStart or ""
  );
  udIq2Tiberius = tiberius.extendModules {
    modules = [
      { services.tiberius-strata.lane = lib.mkForce "ud-iq2_xs"; }
    ];
  };
  udIq2StrataUnit = udIq2Tiberius.config.systemd.units."tiberius-strata.service".text or "";
  udIq2ExecStart =
    udIq2Tiberius.config.systemd.services.tiberius-strata.serviceConfig.ExecStart or "";

  # The rendered unit file separates sections with a blank line, so the body of a
  # section runs from its header line up to the first blank or "[Header]" line.
  idxOf =
    list: pred:
    let
      len = builtins.length list;
      go =
        i:
        if i >= len then
          null
        else if pred (builtins.elemAt list i) then
          i
        else
          go (i + 1);
    in
    go 0;

  takeWhile =
    pred: list:
    let
      len = builtins.length list;
      go = i: if i >= len || !(pred (builtins.elemAt list i)) then i else go (i + 1);
    in
    builtins.genList (j: builtins.elemAt list j) (go 0);

  drop =
    n: list:
    let
      len = builtins.length list;
    in
    builtins.genList (j: builtins.elemAt list (j + n)) (if n >= len then 0 else len - n);

  linesOf = text: builtins.filter builtins.isString (builtins.split "\n" text);

  sectionOf =
    name: text:
    let
      lines = linesOf text;
      start = idxOf lines (l: l == "[${name}]");
      body = if start == null then [ ] else drop (start + 1) lines;
    in
    lib.concatStringsSep "\n" (takeWhile (l: l != "" && !(lib.hasPrefix "[" l)) body);

  unitSection = sectionOf "Unit" strataUnit;
  serviceSection = sectionOf "Service" strataUnit;
  leaseServiceSection = sectionOf "Service" leaseUnit;
  telemetryServiceSection = sectionOf "Service" telemetryUnit;
  unitLines = linesOf unitSection;
  afterLine = lib.findFirst (l: lib.hasPrefix "After=" l) "" unitLines;

  kernelPatchNames = map (p: p.name) tiberius.config.boot.kernelPatches;
  optanePoolFs = tiberius.config.fileSystems."/optane-pool" or null;

  failures =
    lib.optional (
      (tiberius.config.zramSwap.memoryPercent or null) != 15
    ) "hosts/tiberius.nix must override zramSwap.memoryPercent to 15 on 156 GiB RAM"
    ++ lib.optional (
      !(builtins.elem "zfs.zfs_arc_max=8589934592" tiberius.config.boot.kernelParams)
    ) "boot.kernelParams must set zfs.zfs_arc_max=8589934592 (8 GiB)"
    ++ lib.optional (
      (tiberius.config.boot.kernel.sysctl."vm.swappiness" or null) != 10
    ) "boot.kernel.sysctl.\"vm.swappiness\" must be 10 on 156 GiB RAM"
    ++ lib.optional (
      !(tiberius.config.services.lvm.enable or false)
    ) "services.lvm.enable must be true for /optane-pool"
    ++ lib.optional (
      optanePoolFs == null
      || optanePoolFs.fsType != "xfs"
      || !(builtins.elem "dax=always" optanePoolFs.options)
      || !(builtins.elem "nofail" optanePoolFs.options)
    ) "fileSystems.\"/optane-pool\" must mount XFS with dax=always and nofail"
    ++ lib.optional (
      (tiberius.config.services.tiberius-strata.conversationCacheMib or null) != 16384
    ) "tiberius-strata must configure conversationCacheMib = 16384"
    ++
      lib.optional ((tiberius.config.services.tiberius-strata.mmapExperts or true) != false)
        "tiberius-strata must disable mmapExperts on 156 GiB RAM so ExpertArena + --kv-grow both stay active"
    ++ lib.optional (
      (tiberius.config.services.tiberius-strata.parallel or null) != 1
    ) "tiberius-strata must default parallel to 1"
    ++ lib.optional (
      (tiberius.config.services.tiberius-strata.lane or null) != "gsq-rco-iq3_s"
    ) "tiberius-strata must default lane to \"gsq-rco-iq3_s\""
    ++ lib.optional (
      !(builtins.any (p: (p.pname or "") == "strata-hy4") tiberius.config.environment.systemPackages)
    ) "hosts/tiberius.nix must include pkgs.strata-hy4 in environment.systemPackages"
    ++ lib.optional (
      !(lib.hasInfix "/optane-pool" unitSection)
    ) "tiberius-strata.service [Unit] WantsMountsFor= must include /optane-pool for gsq-rco-iq3_s"
    ++
      lib.optional (!(lib.hasInfix "strata-link-dflash2" serviceSection))
        "tiberius-strata.service [Service] ExecStartPre= must link /optane-pool/dflash2 via strata-link-dflash2"
    ++ lib.optional (
      !(lib.hasInfix "/data/strata-models" (sectionOf "Unit" udIq2StrataUnit))
    ) "ud-iq2_xs lane must include /data/strata-models in WantsMountsFor="
    ++ lib.optional (
      !(lib.hasInfix "StartLimitIntervalSec=600" unitSection)
    ) "tiberius-strata.service [Unit] must set StartLimitIntervalSec=600"
    ++ lib.optional (
      !(lib.hasInfix "StartLimitBurst=10" unitSection)
    ) "tiberius-strata.service [Unit] must set StartLimitBurst=10"
    ++ lib.optional (lib.hasInfix "StartLimit" serviceSection) "tiberius-strata.service [Service] must not contain StartLimit* (keep them in unitConfig)"
    ++ lib.optional (
      !(lib.hasInfix "WantsMountsFor=" unitSection)
    ) "tiberius-strata.service [Unit] must use WantsMountsFor= for late mounts"
    ++ lib.optional (lib.hasInfix "RequiresMountsFor=" unitSection) "tiberius-strata.service [Unit] must not use RequiresMountsFor= (a failed mount fails the start job with result 'dependency', which Restart= never retries)"
    ++ lib.optional (
      !(lib.hasInfix "tiberius-qwen38.service" afterLine)
    ) "tiberius-strata.service [Unit] After= must order after tiberius-qwen38.service"
    ++ lib.optional (
      !(lib.hasInfix "tiberius-qwen38-uncensored.service" afterLine)
    ) "tiberius-strata.service [Unit] After= must order after tiberius-qwen38-uncensored.service"
    ++ lib.optional (
      !(lib.hasInfix "tiberius-ninfer.service" afterLine)
    ) "tiberius-strata.service [Unit] After= must order after tiberius-ninfer.service"
    ++ lib.optional (
      !(lib.hasInfix "--host 127.0.0.1" strataExecStart)
    ) "tiberius-strata.service must bind loopback (--host 127.0.0.1)"
    ++ lib.optional (
      !(lib.hasInfix "--block-web-ui" leaseServiceSection)
    ) "tiberius-strata-lease.service must pass --block-web-ui"
    ++ lib.optional (lib.hasInfix ":8090" leaseServiceSection) "tiberius-strata-lease.service must not bind unused :8090 door"
    ++ lib.optional (
      !(lib.hasInfix "Type=simple" telemetryServiceSection)
    ) "tiberius-strata-telemetry.service must be a Type=simple daemon"
    ++ lib.optional (telemetryTimerUnit != "") "tiberius-strata-telemetry.timer must not be present"
    ++ lib.optional (
      !(lib.hasInfix "DefaultDependencies=false" prepareUnit)
    ) "strata-optane-prepare.service must set DefaultDependencies=false"
    ++ lib.optional (
      !(lib.hasInfix "Before=optane.mount" prepareUnit)
    ) "strata-optane-prepare.service must set Before=optane.mount"
    ++ lib.optional (
      !(lib.hasInfix "WantedBy=optane.mount" prepareUnit)
    ) "strata-optane-prepare.service must set WantedBy=optane.mount"
    ++ lib.optional (
      !(builtins.elem "fsdax-longterm-pin" kernelPatchNames)
    ) "boot.kernelPatches must include the fsdax-longterm-pin patch"
    ++ lib.optional (
      !(builtins.elem "fsdax_longterm_pin=1" tiberius.config.boot.kernelParams)
    ) "boot.kernelParams must include fsdax_longterm_pin=1";

  leaseTestScript = pkgs.writeText "test_strata_lease_proxy.py" ''
    import asyncio
    import http.client
    import importlib.util
    import json
    import subprocess
    import sys
    import time
    import unittest

    PROXY_PATH = sys.argv[1]
    spec = importlib.util.spec_from_file_location("strata_lease_proxy", PROXY_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)


    class LeaseProxyTests(unittest.TestCase):
        def test_inflight_lease_and_web_ui_block(self):
            asyncio.run(self._run_async_checks())

        async def _run_async_checks(self):
            events = []
            upstream_calls = []

            async def handle_upstream(reader, writer):
                try:
                    head = await reader.readuntil(b"\r\n\r\n")
                    req_line = head.split(b"\r\n", 1)[0].decode("latin-1")
                    method, target, _ = req_line.split()
                    headers = mod.header_index(head[:-4].split(b"\r\n")[1:])
                    cl = int(headers.get(b"content-length", [b"0"])[-1])
                    body = await reader.readexactly(cl) if cl else b""
                    upstream_calls.append((method, target))
                    if target == "/v1/chat/completions":
                        tag = json.loads(body.decode())["tag"]
                        events.append(("start", tag, time.monotonic()))
                        if tag == "interactive":
                            await asyncio.sleep(0.55)
                        events.append(("end", tag, time.monotonic()))
                        resp = json.dumps({"tag": tag}).encode()
                    else:
                        resp = json.dumps({"ok": True, "path": target}).encode()
                    writer.write(
                        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                        + str(len(resp)).encode()
                        + b"\r\nConnection: close\r\n\r\n"
                        + resp
                    )
                    await writer.drain()
                finally:
                    writer.close()

            up_srv = await asyncio.start_server(handle_upstream, "127.0.0.1", 0)
            up_port = up_srv.sockets[0].getsockname()[1]

            proxy = mod.LeaseProxy(("127.0.0.1", up_port), lease_seconds=0.2, hold_cap=5.0, block_web_ui=True)
            front_srv = await asyncio.start_server(
                lambda r, w: proxy.handle(r, w, mod.DOOR_FRONT), "127.0.0.1", 0
            )
            back_srv = await asyncio.start_server(
                lambda r, w: proxy.handle(r, w, mod.DOOR_BACK), "127.0.0.1", 0
            )
            front_port = front_srv.sockets[0].getsockname()[1]
            back_port = back_srv.sockets[0].getsockname()[1]

            def do_req(port, method, path, payload=None):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                headers = {}
                body = None
                if payload is not None:
                    body = json.dumps(payload).encode()
                    headers["Content-Type"] = "application/json"
                conn.request(method, path, body=body, headers=headers)
                resp = conn.getresponse()
                data = resp.read()
                conn.close()
                return resp.status, data

            try:
                # 1. --block-web-ui returns 404 without forwarding, while API paths pass through.
                for m, p in [
                    ("GET", "/"),
                    ("GET", "/api-monitor"),
                    ("GET", "/settings"),
                    ("POST", "/settings"),
                    ("GET", "/web/app.js"),
                    ("GET", "/fonts/inter.woff2"),
                ]:
                    status, _ = await asyncio.to_thread(do_req, front_port, m, p, {} if m == "POST" else None)
                    self.assertEqual(status, 404, f"{m} {p} should be 404")
                self.assertEqual(upstream_calls, [])

                for p in ("/health", "/v1/models"):
                    status, _ = await asyncio.to_thread(do_req, front_port, "GET", p)
                    self.assertEqual(status, 200)
                self.assertEqual(len(upstream_calls), 2)

                # 2. An interactive request taking longer than lease_seconds (0.55s > 0.2s)
                #    must still hold a concurrent background request until it finishes.
                t_inter = asyncio.create_task(
                    asyncio.to_thread(do_req, front_port, "POST", "/v1/chat/completions", {"tag": "interactive"})
                )
                await asyncio.sleep(0.30)  # past lease_seconds=0.2, while interactive is still running
                t_back = asyncio.create_task(
                    asyncio.to_thread(do_req, back_port, "POST", "/v1/chat/completions", {"tag": "background"})
                )
                (s1, _), (s2, _) = await asyncio.gather(t_inter, t_back)
                self.assertEqual((s1, s2), (200, 200))
                by_tag = {(k, tag): ts for k, tag, ts in events}
                self.assertGreaterEqual(
                    by_tag[("start", "background")],
                    by_tag[("end", "interactive")],
                    f"background ran while interactive was still in flight: {events}",
                )
            finally:
                front_srv.close()
                back_srv.close()
                up_srv.close()
                await asyncio.gather(
                    front_srv.wait_closed(), back_srv.wait_closed(), up_srv.wait_closed(), return_exceptions=True
                )

        def test_front_only_cli_without_back(self):
            # Verify --back is optional via CLI arg parsing and run() startup.
            asyncio.run(self._run_front_only())

        async def _run_front_only(self):
            import socket
            s1 = socket.socket()
            s1.bind(("127.0.0.1", 0))
            front_port = s1.getsockname()[1]
            s1.close()

            proc = subprocess.Popen(
                [
                    sys.executable,
                    PROXY_PATH,
                    "--front",
                    f"127.0.0.1:{front_port}",
                    "--upstream",
                    "127.0.0.1:1",
                    "--block-web-ui",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                for _ in range(30):
                    try:
                        conn = http.client.HTTPConnection("127.0.0.1", front_port, timeout=1)
                        conn.request("GET", "/settings")
                        resp = conn.getresponse()
                        resp.read()
                        conn.close()
                        self.assertEqual(resp.status, 404)
                        return
                    except OSError:
                        await asyncio.sleep(0.05)
                self.fail("front-only proxy did not start listening")
            finally:
                proc.terminate()
                proc.wait(timeout=5)


    if __name__ == "__main__":
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(LeaseProxyTests)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        raise SystemExit(0 if res.wasSuccessful() else 1)
  '';
in
{
  tiberius-strata-module-eval =
    if failures == [ ] then
      pkgs.runCommand "tiberius-strata-module-eval"
        {
          nativeBuildInputs = [ pkgs.python312 ];
        }
        ''
          cfg=$(printf '%s\n' ${lib.escapeShellArg strataExecStart} | grep -oE '/nix/store/[^[:space:]"]+strata-general\.json' | head -n1)
          udiq2_cfg=$(printf '%s\n' ${lib.escapeShellArg udIq2ExecStart} | grep -oE '/nix/store/[^[:space:]"]+strata-general\.json' | head -n1)
          fan_quiet=${lib.escapeShellArg fanQuietExec}
          dflash2_link=$(printf '%s\n' ${lib.escapeShellArg serviceSection} | grep -oE '/nix/store/[^[:space:]"]+strata-link-dflash2' | head -n1)
          if [ -z "$cfg" ] || [ ! -f "$cfg" ]; then
            echo "missing strata-general.json in tiberius-strata ExecStart" >&2
            exit 1
          fi
          if [ -z "$udiq2_cfg" ] || [ ! -f "$udiq2_cfg" ]; then
            echo "missing ud-iq2_xs strata-general.json in ExecStart" >&2
            exit 1
          fi
          if [ -z "$fan_quiet" ] || [ ! -f "$fan_quiet" ]; then
            echo "missing tiberius-fan-quiet script" >&2
            exit 1
          fi
          if [ -z "$dflash2_link" ] || [ ! -f "$dflash2_link" ]; then
            echo "missing strata-link-dflash2 script in tiberius-strata ExecStartPre" >&2
            exit 1
          fi
          grep -q -- 'max_dimm_sensor' "$fan_quiet"
          grep -q -- '-ge 65' "$fan_quiet"
          grep -q -- '-le 58' "$fan_quiet"
          grep -q -- '-ge 84' "$fan_quiet"
          grep -q -- '\[ -L "\$link" \] || \[ ! -e "\$link" \]' "$dflash2_link"
          grep -q -- '/optane-pool/dflash2' "$dflash2_link"
          python3 - "$cfg" "$udiq2_cfg" <<'PY'
          import json
          import sys

          with open(sys.argv[1], encoding="utf-8") as fh:
              data = json.load(fh)
          with open(sys.argv[2], encoding="utf-8") as fh:
              udiq2 = json.load(fh)

          args = data.get("args", [])
          env = data.get("env", {})

          assert not any(str(a).startswith("--conversation-park-") for a in args), (
              "strata-general.json must not contain --conversation-park-*"
          )
          assert "--kv-grow" in args, "strata-general.json must enable --kv-grow"
          assert "--mmap-experts" not in args, (
              "strata-general.json must omit --mmap-experts when ExpertArena runs in 156 GiB RAM"
          )
          assert "--resident-budget-gib" not in args, (
              "strata-general.json must omit --resident-budget-gib (which disables --kv-grow)"
          )
          idx = args.index("--conversation-cache-mib")
          assert args[idx + 1] == "16384", f"expected 16384 MiB conversation cache, got {args[idx + 1]}"
          assert "STRATA_REGISTER_DAX" not in env, "STRATA_REGISTER_DAX must be gated off when experts live in RAM"
          assert "STRATA_REGISTER_DAX_MIB" not in env, "STRATA_REGISTER_DAX_MIB must be gated off when experts live in RAM"
          assert "parallel" not in data, "strata-general.json must omit parallel when set to 1"
          assert args[args.index("--pack") + 1] == "/optane-pool/packs/iq3_s"
          assert args[args.index("--native") + 1] == (
              "/persist/strata/native/gsq-rco-iq3_s/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
          )
          assert args[args.index("--ple-gguf") + 1] == (
              "/persist/strata/native/gsq-rco-iq3_s/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf"
          )
          assert data.get("tokenizer") == "/optane-pool/packs/iq3_s/tokenizer"
          assert data.get("model_name") == "qwen3.8-flash-next-iq3_s"
          assert data.get("drafting") == "dflash2"

          ud_args = udiq2.get("args", [])
          assert ud_args[ud_args.index("--pack") + 1] == "/optane/strata-data/packs/ud-iq2_xs"
          assert ud_args[ud_args.index("--native") + 1] == (
              "/persist/strata/native/ud-iq2_xs/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf"
          )
          assert ud_args[ud_args.index("--ple-gguf") + 1] == (
              "/persist/strata/native/ud-iq2_xs/Qwen3.8-Flash-Next-UD-IQ2_XS-00003-of-00003.gguf"
          )
          assert udiq2.get("model_name") == "qwen3.8-flash-next-unsloth-ud-iq2_xs"
          assert udiq2.get("drafting") == "dflash2"
          PY
          touch $out
        ''
    else
      throw (lib.concatStringsSep "; " failures);

  tiberius-strata-lease-tests =
    pkgs.runCommand "tiberius-strata-lease-tests"
      {
        nativeBuildInputs = [ pkgs.python312 ];
      }
      ''
        python3 ${leaseTestScript} ${../pkgs/strata-lease-proxy.py}
        touch $out
      '';
}
