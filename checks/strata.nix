{
  pkgs,
  lib,
  tiberius,
}:

let
  strataTiberius = tiberius.extendModules {
    modules = [
      {
        services = {
          tiberius-infer.enable = lib.mkForce false;
          tiberius-strata.enable = lib.mkForce true;
          tiberius-strata-telemetry.enable = lib.mkForce true;
        };
      }
    ];
  };
  strataUnit = strataTiberius.config.systemd.units."tiberius-strata.service".text or "";
  prepareUnit = strataTiberius.config.systemd.units."strata-optane-prepare.service".text or "";
  leaseUnit = strataTiberius.config.systemd.units."tiberius-strata-lease.service".text or "";
  telemetryUnit = strataTiberius.config.systemd.units."tiberius-strata-telemetry.service".text or "";
  telemetryTimerUnit =
    strataTiberius.config.systemd.units."tiberius-strata-telemetry.timer".text or "";
  strataExecStart =
    strataTiberius.config.systemd.services.tiberius-strata.serviceConfig.ExecStart or "";
  fanQuietExec = toString (
    strataTiberius.config.systemd.services.tiberius-fan-quiet.serviceConfig.ExecStart or ""
  );
  dflash2LinkExec = lib.findFirst (lib.hasInfix "strata-link-dflash2") "" (
    strataTiberius.config.systemd.services.tiberius-strata.serviceConfig.ExecStartPre or [ ]
  );
  evalStrata =
    strataCfg:
    lib.evalModules {
      specialArgs = { inherit pkgs; };
      modules = [
        ../profiles/nixos/strata.nix
        {
          options = {
            assertions = lib.mkOption {
              type = lib.types.listOf lib.types.anything;
              default = [ ];
            };
            warnings = lib.mkOption {
              type = lib.types.listOf lib.types.str;
              default = [ ];
            };
            hardware.nvidia.package = lib.mkOption {
              type = lib.types.anything;
              default = tiberius.config.hardware.nvidia.package;
            };
            environment.systemPackages = lib.mkOption {
              type = lib.types.listOf lib.types.anything;
              default = [ ];
            };
            fileSystems = lib.mkOption {
              type = lib.types.attrsOf lib.types.anything;
              default = { };
            };
            systemd.services = lib.mkOption {
              type = lib.types.attrsOf lib.types.anything;
              default = { };
            };
            services.logrotate.settings = lib.mkOption {
              type = lib.types.attrsOf lib.types.anything;
              default = { };
            };
          };
          config.services.tiberius-strata = {
            enable = true;
            package = tiberius.config.services.tiberius-strata.package;
            formatOptane = false;
            kv = "int8";
            mmapExperts = false;
            conversationCacheMib = 16384;
            parallel = 1;
          }
          // strataCfg;
        }
      ];
    };

  allStrataAssertionsPass = cfg: lib.all (a: a.assertion) cfg.config.assertions;
  hasStrataFailedAssertion =
    needle: cfg: builtins.any (a: !a.assertion && lib.hasInfix needle a.message) cfg.config.assertions;

  udIq2Eval = evalStrata {
    lane = "ud-iq2_xs";
    context = 262144;
  };
  strata1mEval = evalStrata {
    lane = "gsq-rco-iq3_s";
    context = 1048576;
    ropeScaling = "none";
    kvResident = 20480;
  };
  strataRopeDefaultEval = evalStrata {
    lane = "gsq-rco-iq3_s";
    context = 262144;
    ropeScaling = "default";
  };
  badStrata1mNoResident = evalStrata {
    lane = "gsq-rco-iq3_s";
    context = 1048576;
    kvResident = null;
  };
  badStrataResidentTooSmall = evalStrata {
    lane = "gsq-rco-iq3_s";
    context = 262144;
    kvResident = 512;
  };
  badStrataResidentGtCtx = evalStrata {
    lane = "gsq-rco-iq3_s";
    context = 4096;
    kvResident = 8192;
  };
  badStrataCtxOverflow =
    builtins.tryEval
      (evalStrata {
        context = 1048577;
      }).config.services.tiberius-strata.context;
  badStrataRopeYarn =
    builtins.tryEval
      (evalStrata {
        ropeScaling = "yarn";
      }).config.services.tiberius-strata.ropeScaling;

  udIq2WantsMounts = lib.toList (
    udIq2Eval.config.systemd.services.tiberius-strata.unitConfig.WantsMountsFor or [ ]
  );
  udIq2ExecStart = udIq2Eval.config.systemd.services.tiberius-strata.serviceConfig.ExecStart or "";
  strata1mExecStart =
    strata1mEval.config.systemd.services.tiberius-strata.serviceConfig.ExecStart or "";
  strataRopeDefaultExecStart =
    strataRopeDefaultEval.config.systemd.services.tiberius-strata.serviceConfig.ExecStart or "";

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
  leaseUnitSection = sectionOf "Unit" leaseUnit;
  leaseServiceSection = sectionOf "Service" leaseUnit;
  telemetryServiceSection = sectionOf "Service" telemetryUnit;
  unitLines = linesOf unitSection;
  afterLine = lib.findFirst (l: lib.hasPrefix "After=" l) "" unitLines;
  leaseConflictsLine = lib.findFirst (l: lib.hasPrefix "Conflicts=" l) "" (linesOf leaseUnitSection);

  kernelPatchNames = map (p: p.name) tiberius.config.boot.kernelPatches;
  stockFallbackCfg = tiberius.config.specialisation."stock-fallback".configuration;
  optanePoolFs = tiberius.config.fileSystems."/optane-pool" or null;

  failures =
    lib.optional (
      (tiberius.config.zramSwap.memoryPercent or null) != 15
    ) "hosts/tiberius.nix must override zramSwap.memoryPercent to 15 on 156 GiB RAM"
    ++ lib.optional (
      !(builtins.elem "zfs.zfs_arc_max=2147483648" tiberius.config.boot.kernelParams)
    ) "default infer-tuned boot.kernelParams must set zfs.zfs_arc_max=2147483648 (2 GiB)"
    ++ lib.optional (
      !(builtins.elem "zfs.zfs_arc_max=8589934592" stockFallbackCfg.boot.kernelParams)
    ) "stock-fallback boot.kernelParams must set zfs.zfs_arc_max=8589934592 (8 GiB)"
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
      !(builtins.elem "/data/strata-models" udIq2WantsMounts)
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
      !(lib.hasInfix "BindsTo=tiberius-strata.service" leaseUnitSection)
    ) "tiberius-strata-lease.service [Unit] must set BindsTo=tiberius-strata.service"
    ++ lib.optional (
      !(lib.hasInfix "PartOf=tiberius-strata.service" leaseUnitSection)
    ) "tiberius-strata-lease.service [Unit] must set PartOf=tiberius-strata.service"
    ++ lib.optional (lib.hasInfix "WantedBy=" leaseUnit) "tiberius-strata-lease.service must not set WantedBy= (avoids Wants/BindsTo restart-storm loop on ExecStartPre failure)"
    ++
      lib.optional
        (!(lib.hasInfix "systemctl start --no-block tiberius-strata-lease.service" serviceSection))
        "tiberius-strata.service [Service] ExecStartPost= must start tiberius-strata-lease.service after ExecStartPre passes"
    ++ lib.optional (
      !(lib.hasInfix "tiberius-infer.service" leaseConflictsLine)
      || !(lib.hasInfix "tiberius-qwen38.service" leaseConflictsLine)
      || !(lib.hasInfix "tiberius-qwen38-uncensored.service" leaseConflictsLine)
    ) "tiberius-strata-lease.service [Unit] Conflicts= must include competing :8080 GPU engines"
    ++ lib.optional (
      !(lib.hasInfix "DynamicUser=true" leaseServiceSection)
    ) "tiberius-strata-lease.service [Service] must run unprivileged with DynamicUser=true"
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
    ) "boot.kernelParams must include fsdax_longterm_pin=1"
    ++ lib.optional (
      (tiberius.config.services.tiberius-strata.ropeScaling or null) != "none"
    ) "tiberius-strata must default ropeScaling to \"none\" (zero-YaRN)"
    ++ lib.optional (
      (tiberius.config.services.tiberius-strata.kvResident or 0) != null
    ) "tiberius-strata must default kvResident to null (pure-VRAM --kv-grow)"
    ++ lib.optional (
      !(allStrataAssertionsPass strata1mEval)
    ) "tiberius-strata 1M zero-YaRN config with kvResident = 20480 must pass all NixOS assertions"
    ++ lib.optional (
      !(allStrataAssertionsPass strataRopeDefaultEval)
    ) "tiberius-strata with ropeScaling = \"default\" must pass all NixOS assertions"
    ++ lib.optional (
      !(hasStrataFailedAssertion "kvResident" badStrata1mNoResident)
    ) "tiberius-strata with context = 1048576 and kvResident = null must fail NixOS assertions"
    ++ lib.optional (
      !(hasStrataFailedAssertion "1024" badStrataResidentTooSmall)
    ) "tiberius-strata with kvResident < 1024 must fail NixOS assertions"
    ++ lib.optional (
      !(hasStrataFailedAssertion "context" badStrataResidentGtCtx)
    ) "tiberius-strata with kvResident > context must fail NixOS assertions"
    ++ lib.optional badStrataCtxOverflow.success "tiberius-strata context must reject values > 1048576 at the Nix type level"
    ++ lib.optional badStrataRopeYarn.success "tiberius-strata ropeScaling must reject \"yarn\" at the Nix type level";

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

        def test_rfc9112_framing_rejects_smuggling(self):
            asyncio.run(self._run_framing_checks())

        async def _send_raw(self, port, payload):
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            try:
                writer.write(payload)
                await writer.drain()
                head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
                status = int(head.split(b"\r\n", 1)[0].split(b" ", 2)[1])
                body = await asyncio.wait_for(reader.read(), timeout=5.0)
                return status, body
            finally:
                writer.close()
                await writer.wait_closed()

        async def _run_framing_checks(self):
            upstream_calls = []

            async def handle_upstream(reader, writer):
                try:
                    head = await reader.readuntil(b"\r\n\r\n")
                    req_line = head.split(b"\r\n", 1)[0].decode("latin-1")
                    method, target, _ = req_line.split()
                    headers = mod.header_index(head[:-4].split(b"\r\n")[1:])
                    kind, length = mod.request_body_kind(headers)
                    if kind == "length" and length:
                        body = await reader.readexactly(length)
                    elif kind == "chunked":
                        chunks = []
                        while True:
                            size_line = await reader.readuntil(b"\r\n")
                            size = int(size_line.split(b";", 1)[0].strip(), 16)
                            if size == 0:
                                while await reader.readuntil(b"\r\n") != b"\r\n":
                                    pass
                                break
                            chunks.append(await reader.readexactly(size))
                            await reader.readexactly(2)
                        body = b"".join(chunks)
                    else:
                        body = b""
                    upstream_calls.append((method, target, body))
                    resp = json.dumps({"ok": True}).encode()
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
            front_port = front_srv.sockets[0].getsockname()[1]
            try:
                smuggle_payloads = [
                    (
                        "duplicate identical CL",
                        b"POST /v1/models HTTP/1.1\r\nHost: localhost\r\n"
                        b"Content-Length: 4\r\nContent-Length: 4\r\n\r\ntest",
                    ),
                    (
                        "duplicate conflicting CL",
                        b"POST /v1/models HTTP/1.1\r\nHost: localhost\r\n"
                        b"Content-Length: 4\r\nContent-Length: 8\r\n\r\ntest",
                    ),
                    (
                        "TE + CL (TE first)",
                        b"POST /v1/models HTTP/1.1\r\nHost: localhost\r\n"
                        b"Transfer-Encoding: chunked\r\nContent-Length: 4\r\n\r\n0\r\n\r\n",
                    ),
                    (
                        "CL + TE (CL first)",
                        b"POST /v1/models HTTP/1.1\r\nHost: localhost\r\n"
                        b"Content-Length: 4\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
                    ),
                    (
                        "comma-separated CL",
                        b"POST /v1/models HTTP/1.1\r\nHost: localhost\r\n"
                        b"Content-Length: 4, 4\r\n\r\ntest",
                    ),
                    (
                        "whitespace before colon",
                        b"POST /v1/models HTTP/1.1\r\nHost: localhost\r\n"
                        b"Content-Length : 4\r\n\r\ntest",
                    ),
                ]
                for label, raw in smuggle_payloads:
                    status, _ = await self._send_raw(front_port, raw)
                    self.assertEqual(status, 400, f"{label} should return 400")
                self.assertEqual(upstream_calls, [], "smuggled requests must never reach upstream")

                # Legitimate single Content-Length and chunked requests still pass through.
                status, _ = await self._send_raw(
                    front_port,
                    b"POST /v1/models HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
                )
                self.assertEqual(status, 200)
                status, _ = await self._send_raw(
                    front_port,
                    b"POST /v1/models HTTP/1.1\r\nHost: localhost\r\n"
                    b"Transfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n",
                )
                self.assertEqual(status, 200)
                self.assertEqual(len(upstream_calls), 2)
            finally:
                front_srv.close()
                up_srv.close()
                await asyncio.gather(front_srv.wait_closed(), up_srv.wait_closed(), return_exceptions=True)

        def test_web_ui_canonical_path_blocking(self):
            asyncio.run(self._run_web_ui_bypass_checks())

        async def _run_web_ui_bypass_checks(self):
            upstream_calls = []

            async def handle_upstream(reader, writer):
                try:
                    head = await reader.readuntil(b"\r\n\r\n")
                    req_line = head.split(b"\r\n", 1)[0].decode("latin-1")
                    method, target, _ = req_line.split()
                    upstream_calls.append((method, target))
                    resp = b'{"ok":true}'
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
            front_port = front_srv.sockets[0].getsockname()[1]
            try:
                bypass_cases = [
                    ("GET", "//settings"),
                    ("POST", "//settings"),
                    ("GET", "/./settings"),
                    ("GET", "/%73ettings"),
                    ("POST", "/%73ettings"),
                    ("GET", "/%2573ettings"),
                    ("GET", "/a/../settings"),
                    ("POST", "/a/../settings"),
                    ("GET", "/settings?foo=1"),
                    ("GET", "/settings/"),
                    ("GET", "/%2e/settings"),
                    ("GET", "/%2fsettings"),
                    ("GET", "//api-monitor"),
                    ("GET", "/web//app.js"),
                    ("GET", "/a/../web/app.js"),
                    ("GET", "/a/../fonts/inter.woff2"),
                    ("GET", "//"),
                    ("GET", "http://127.0.0.1/settings"),
                ]
                for method, target in bypass_cases:
                    self.assertTrue(
                        mod.is_web_ui_request(method, target),
                        f"is_web_ui_request({method!r}, {target!r}) should be True",
                    )
                    raw = (
                        f"{method} {target} HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n"
                    ).encode("latin-1")
                    status, _ = await self._send_raw(front_port, raw)
                    self.assertEqual(status, 404, f"{method} {target} should return 404")
                self.assertEqual(upstream_calls, [], "blocked web-UI bypass must never hit upstream")

                # Legitimate API endpoints remain unaffected.
                for method, target in [("GET", "/health"), ("GET", "/v1/models")]:
                    self.assertFalse(mod.is_web_ui_request(method, target))
                    raw = f"{method} {target} HTTP/1.1\r\nHost: localhost\r\n\r\n".encode("latin-1")
                    status, _ = await self._send_raw(front_port, raw)
                    self.assertEqual(status, 200)
                self.assertEqual(len(upstream_calls), 2)
            finally:
                front_srv.close()
                up_srv.close()
                await asyncio.gather(front_srv.wait_closed(), up_srv.wait_closed(), return_exceptions=True)

        def test_background_dns_retry_and_ttl_refresh(self):
            asyncio.run(self._run_dns_refresh_checks())

        async def _run_dns_refresh_checks(self):
            # Sequence: boot DNS failure -> first IP -> rotated IP -> transient outage.
            outcomes = [
                OSError("Temporary failure in name resolution"),
                ["100.121.87.116"],
                ["100.121.87.200"],
                OSError("transient DNS hiccup"),
            ]
            call_times = []

            def fake_resolver(_host):
                call_times.append(time.monotonic())
                idx = min(len(call_times) - 1, len(outcomes) - 1)
                result = outcomes[idx]
                if isinstance(result, Exception):
                    raise result
                return result

            sources = mod.BackgroundSources(["pius"], ttl=0.06, retry=0.02, resolver=fake_resolver)
            stop = asyncio.Event()
            task = asyncio.create_task(sources.resolve(stop))
            try:
                # Attempt 1 failed -> short retry (~0.02s) brings attempt 2 online.
                deadline = time.monotonic() + 1.0
                while not sources.contains("100.121.87.116"):
                    self.assertLess(time.monotonic(), deadline, "DNS retry did not resolve background host")
                    await asyncio.sleep(0.005)
                self.assertGreaterEqual(len(call_times), 2)

                # TTL refresh picks up rotated IP and drops stale IP.
                deadline = time.monotonic() + 1.0
                while not sources.contains("100.121.87.200"):
                    self.assertLess(time.monotonic(), deadline, "DNS TTL refresh did not update IP")
                    await asyncio.sleep(0.005)
                self.assertFalse(sources.contains("100.121.87.116"))

                # Transient failure preserves the last known address instead of clearing it.
                deadline = time.monotonic() + 1.0
                while len(call_times) < 4:
                    self.assertLess(time.monotonic(), deadline, "DNS loop stopped refreshing")
                    await asyncio.sleep(0.005)
                self.assertTrue(sources.contains("100.121.87.200"))
            finally:
                stop.set()
                await task

            # Verify default constants use short retry (< TTL) for boot resilience.
            self.assertLess(mod.RESOLVE_RETRY, mod.RESOLVE_TTL)
            self.assertEqual(mod.RESOLVE_TTL, 60.0)
            self.assertEqual(mod.RESOLVE_RETRY, 5.0)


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
          strata_1m_cfg=$(printf '%s\n' ${lib.escapeShellArg strata1mExecStart} | grep -oE '/nix/store/[^[:space:]"]+strata-general\.json' | head -n1)
          rope_def_cfg=$(printf '%s\n' ${lib.escapeShellArg strataRopeDefaultExecStart} | grep -oE '/nix/store/[^[:space:]"]+strata-general\.json' | head -n1)
          fan_quiet=${lib.escapeShellArg fanQuietExec}
          dflash2_link=${lib.escapeShellArg dflash2LinkExec}
          if [ -z "$cfg" ] || [ ! -f "$cfg" ]; then
            echo "missing strata-general.json in tiberius-strata ExecStart" >&2
            exit 1
          fi
          if [ -z "$udiq2_cfg" ] || [ ! -f "$udiq2_cfg" ]; then
            echo "missing ud-iq2_xs strata-general.json in ExecStart" >&2
            exit 1
          fi
          if [ -z "$strata_1m_cfg" ] || [ ! -f "$strata_1m_cfg" ]; then
            echo "missing 1M strata-general.json in ExecStart" >&2
            exit 1
          fi
          if [ -z "$rope_def_cfg" ] || [ ! -f "$rope_def_cfg" ]; then
            echo "missing ropeScaling=default strata-general.json in ExecStart" >&2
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
          grep -q -- 'max_optane_media' "$fan_quiet"
          grep -q -- '-ge 65' "$fan_quiet"
          grep -q -- '-le 58' "$fan_quiet"
          grep -q -- '-ge 82' "$fan_quiet"
          grep -q -- '-ge 78' "$fan_quiet"
          grep -q -- '\[ -L "\$link" \] || \[ ! -e "\$link" \]' "$dflash2_link"
          grep -q -- '/optane-pool/dflash2' "$dflash2_link"
          python3 - "$cfg" "$udiq2_cfg" "$strata_1m_cfg" "$rope_def_cfg" <<'PY'
          import json
          import sys

          with open(sys.argv[1], encoding="utf-8") as fh:
              data = json.load(fh)
          with open(sys.argv[2], encoding="utf-8") as fh:
              udiq2 = json.load(fh)
          with open(sys.argv[3], encoding="utf-8") as fh:
              strata_1m = json.load(fh)
          with open(sys.argv[4], encoding="utf-8") as fh:
              rope_def = json.load(fh)

          args = data.get("args", [])
          user_args = data.get("user_args", [])
          env = data.get("env", {})

          assert not any(str(a).startswith("--conversation-park-") for a in args), (
              "strata-general.json must not contain --conversation-park-*"
          )
          assert "--kv-grow" in args, "strata-general.json must enable --kv-grow"
          assert args[args.index("--rope-scaling") + 1] == "none", (
              "strata-general.json must pass --rope-scaling none by default for zero-YaRN"
          )
          assert user_args[user_args.index("--kv-resident") + 1] == "0", (
              "default pure-VRAM strata-general.json must keep --kv-resident 0 in user_args"
          )
          assert env.get("STRATA_KV_GROW_HOLD") == "1", (
              "default pure-VRAM strata-general.json must keep STRATA_KV_GROW_HOLD=1"
          )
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

          m1_args = strata_1m.get("args", [])
          m1_uargs = strata_1m.get("user_args", [])
          m1_env = strata_1m.get("env", {})
          assert m1_args[m1_args.index("--max-context") + 1] == "1048576"
          assert m1_args[m1_args.index("--rope-scaling") + 1] == "none"
          assert m1_args[m1_args.index("--kv-resident") + 1] == "20480"
          assert "--kv-grow" not in m1_args, "1M kvResident config must omit --kv-grow"
          assert "--kv-resident" not in m1_uargs, "1M kvResident config must omit --kv-resident 0 from user_args"
          assert "STRATA_KV_GROW_HOLD" not in m1_env, "1M kvResident config must omit STRATA_KV_GROW_HOLD"

          rd_args = rope_def.get("args", [])
          assert "--rope-scaling" not in rd_args, "ropeScaling=default must omit --rope-scaling"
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
