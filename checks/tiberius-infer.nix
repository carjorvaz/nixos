{
  pkgs,
  lib,
  tiberius ? null,
}:

let
  inferRoot = ../tools/tiberius-infer;
  justfilePath = ../justfile;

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

  lineWith = prefix: text: lib.findFirst (l: lib.hasPrefix prefix l) "" (linesOf text);

  mkModuleCheck =
    tiberiusCfg:
    let
      strataUnit = tiberiusCfg.config.systemd.units."tiberius-strata.service".text or "";
      qwenUnit = tiberiusCfg.config.systemd.units."tiberius-qwen38.service".text or "";
      qwenUncensoredUnit =
        tiberiusCfg.config.systemd.units."tiberius-qwen38-uncensored.service".text or "";

      strataUnitSec = sectionOf "Unit" strataUnit;
      qwenUnitSec = sectionOf "Unit" qwenUnit;
      qwenUncensoredUnitSec = sectionOf "Unit" qwenUncensoredUnit;

      xidWatchDrv = tiberiusCfg.config.systemd.services.tiberius-gpu-xid-watch.serviceConfig.ExecStart;
      xidWatchText = xidWatchDrv.text or "";
      xidWatchExec = toString xidWatchDrv;

      mkInferTiberius =
        inferCfg:
        tiberiusCfg.extendModules {
          modules = [
            {
              services.tiberius-infer = {
                enable = true;
              }
              // inferCfg;
            }
          ];
        };

      allAssertionsPass = cfg: lib.all (a: a.assertion) cfg.config.assertions;
      hasFailedAssertion =
        needle: cfg: builtins.any (a: !a.assertion && lib.hasInfix needle a.message) cfg.config.assertions;

      sq128Cfg = mkInferTiberius { model = "sq128"; };
      sq96OffCfg = mkInferTiberius {
        model = "sq96";
        draftMode = "off";
      };
      dsv41DefaultCfg = mkInferTiberius {
        model = "dsv41";
        threads = 8;
      };
      dsv41HybridCfg = mkInferTiberius {
        model = "dsv41";
        draftMode = "hybrid";
        dsparkGgufPath = "/data/models/dsv41-dspark/dspark.gguf";
      };

      badDsv41Dfly2 = mkInferTiberius {
        model = "dsv41";
        draftMode = "dfly2";
      };
      badSq128Suffix = mkInferTiberius {
        model = "sq128";
        draftMode = "suffix";
      };
      badDsv41DsparkNoPath = mkInferTiberius {
        model = "dsv41";
        draftMode = "dspark";
      };
      badSq128DsparkPath = mkInferTiberius {
        model = "sq128";
        draftMode = "dfly2";
        dsparkGgufPath = "/data/models/dsv41-dspark/dspark.gguf";
      };

      sq128Unit = sq128Cfg.config.systemd.units."tiberius-infer.service".text or "";
      sq128UnitSec = sectionOf "Unit" sq128Unit;
      sq128ServiceSec = sectionOf "Service" sq128Unit;
      sq128After = lineWith "After=" sq128UnitSec;
      sq128Conflicts = lineWith "Conflicts=" sq128UnitSec;
      sq128Exec = sq128Cfg.config.systemd.services.tiberius-infer.serviceConfig.ExecStart or "";
      sq128Env = sq128Cfg.config.systemd.services.tiberius-infer.environment or { };

      sq96OffExec = sq96OffCfg.config.systemd.services.tiberius-infer.serviceConfig.ExecStart or "";

      dsv41Unit = dsv41DefaultCfg.config.systemd.units."tiberius-infer.service".text or "";
      dsv41UnitSec = sectionOf "Unit" dsv41Unit;
      dsv41Exec = dsv41DefaultCfg.config.systemd.services.tiberius-infer.serviceConfig.ExecStart or "";
      dsv41Env = dsv41DefaultCfg.config.systemd.services.tiberius-infer.environment or { };

      dsv41HybridUnit = dsv41HybridCfg.config.systemd.units."tiberius-infer.service".text or "";
      dsv41HybridServiceSec = sectionOf "Service" dsv41HybridUnit;
      dsv41HybridEnv = dsv41HybridCfg.config.systemd.services.tiberius-infer.environment or { };

      pkg = pkgs.tiberius-infer;
      pkgBinaries = pkg.passthru.binaries or [ ];
      expectedBinaries = [
        "ti-server"
        "ti-hy4-parity"
        "ti-inspect"
        "ti-roofline"
        "ti-dsv41-bench"
        "ti-dsv41-parity"
        "ti-dsv41-cpubench"
        "ti-gguf-inspect"
        "ti-cpu-bench"
        "ti-cuda-smoke"
        "ti-cuda-trunk-bench"
        "ti-engram-bench"
        "ti-sim"
      ];

      failures =
        lib.optional (tiberiusCfg.config.services.tiberius-infer.enable or false
        ) "hosts/tiberius.nix must keep services.tiberius-infer disabled by default"
        ++ lib.optional (
          !(builtins.any (
            p: (p.pname or "") == "tiberius-infer"
          ) tiberiusCfg.config.environment.systemPackages)
        ) "hosts/tiberius.nix must include pkgs.tiberius-infer in environment.systemPackages"
        ++ lib.optional (
          !(lib.hasInfix "tiberius-infer.service" (lineWith "Conflicts=" strataUnitSec))
        ) "tiberius-strata.service [Unit] Conflicts= must include tiberius-infer.service"
        ++ lib.optional (
          !(lib.hasInfix "tiberius-infer.service" (lineWith "After=" strataUnitSec))
        ) "tiberius-strata.service [Unit] After= must include tiberius-infer.service"
        ++ lib.optional (
          !(lib.hasInfix "tiberius-infer.service" (lineWith "Conflicts=" qwenUnitSec))
        ) "tiberius-qwen38.service [Unit] Conflicts= must include tiberius-infer.service"
        ++ lib.optional (
          !(lib.hasInfix "tiberius-infer.service" (lineWith "After=" qwenUnitSec))
        ) "tiberius-qwen38.service [Unit] After= must include tiberius-infer.service"
        ++ lib.optional (
          !(lib.hasInfix "tiberius-infer.service" (lineWith "Conflicts=" qwenUncensoredUnitSec))
        ) "tiberius-qwen38-uncensored.service [Unit] Conflicts= must include tiberius-infer.service"
        ++ lib.optional (
          !(lib.hasInfix "tiberius-infer.service" (lineWith "After=" qwenUncensoredUnitSec))
        ) "tiberius-qwen38-uncensored.service [Unit] After= must include tiberius-infer.service"
        ++ lib.optional (
          !(lib.hasInfix "tiberius-infer.service" xidWatchText)
        ) "tiberius-gpu-xid-watch must stop tiberius-infer.service during an Xid storm"
        ++ lib.optional (
          !(allAssertionsPass sq128Cfg)
        ) "sq128 default preset must pass all NixOS assertions"
        ++ lib.optional (
          sq128Cfg.config.services.tiberius-infer.draftMode != "dfly2"
        ) "sq128 preset must default draftMode to dfly2"
        ++ lib.optional (
          !(lib.hasInfix "tiberius-strata.service" sq128Conflicts)
          || !(lib.hasInfix "tiberius-qwen38.service" sq128Conflicts)
          || !(lib.hasInfix "tiberius-qwen38-uncensored.service" sq128Conflicts)
          || !(lib.hasInfix "tiberius-ninfer.service" sq128Conflicts)
        ) "tiberius-infer.service [Unit] Conflicts= must cover all competing GPU engines"
        ++
          lib.optional
            (
              !(lib.hasInfix "nvidia-persistenced.service" sq128After)
              || !(lib.hasInfix "tiberius-strata.service" sq128After)
              || !(lib.hasInfix "tiberius-qwen38.service" sq128After)
              || !(lib.hasInfix "tiberius-qwen38-uncensored.service" sq128After)
            )
            "tiberius-infer.service [Unit] After= must order after nvidia-persistenced and competing GPU engines"
        ++ lib.optional (
          !(lib.hasInfix "WantsMountsFor=/optane-pool" sq128UnitSec)
        ) "tiberius-infer.service [Unit] must declare WantsMountsFor=/optane-pool for sq128"
        ++ lib.optional (lib.hasInfix "RequiresMountsFor=" sq128UnitSec) "tiberius-infer.service [Unit] must use WantsMountsFor= rather than RequiresMountsFor="
        ++ lib.optional (
          !(lib.hasInfix "StartLimitIntervalSec=600" sq128UnitSec)
          || !(lib.hasInfix "StartLimitBurst=5" sq128UnitSec)
        ) "tiberius-infer.service [Unit] must set StartLimitIntervalSec=600 and StartLimitBurst=5"
        ++ lib.optional (lib.hasInfix "StartLimit" sq128ServiceSec) "tiberius-infer.service [Service] must not contain StartLimit* (keep them in unitConfig)"
        ++ lib.optional (
          !(lib.hasInfix "PrivateTmp=true" sq128ServiceSec)
          || !(lib.hasInfix "ProtectHome=true" sq128ServiceSec)
          || !(lib.hasInfix "NoNewPrivileges=true" sq128ServiceSec)
          || !(lib.hasInfix "ProtectKernelLogs=true" sq128ServiceSec)
          || !(lib.hasInfix "ProtectControlGroups=true" sq128ServiceSec)
        ) "tiberius-infer.service [Service] must apply safe systemd hardening"
        ++
          lib.optional
            (
              lib.hasInfix "PrivateDevices=true" sq128ServiceSec
              || lib.hasInfix "ProtectSystem=strict" sq128ServiceSec
            )
            "tiberius-infer.service [Service] must not enable PrivateDevices or ProtectSystem=strict (breaks /dev/nvidia* or /optane-pool)"
        ++
          lib.optional
            (
              !(lib.hasInfix "CapabilityBoundingSet=CAP_SYS_ADMIN" sq128ServiceSec)
              || !(lib.hasInfix "AmbientCapabilities=CAP_SYS_ADMIN" sq128ServiceSec)
              || !(lib.hasInfix "LimitMEMLOCK=infinity" sq128ServiceSec)
              || !(lib.hasInfix "TimeoutStopSec=30s" sq128ServiceSec)
            )
            "tiberius-infer.service [Service] must preserve CAP_SYS_ADMIN, LimitMEMLOCK=infinity, and TimeoutStopSec=30s"
        ++
          lib.optional
            (
              !(lib.hasInfix "Hy4-Flash-SQ-128.strata" sq128Exec)
              || !(lib.hasInfix "--threads 12" sq128Exec)
              || !(lib.hasInfix "--draft dfly2" sq128Exec)
              || !(lib.hasInfix "--dfly-max-k 4" sq128Exec)
              || !(lib.hasInfix "--vram-experts-mib 12800" sq128Exec)
              || !(lib.hasInfix "--host 127.0.0.1" sq128Exec)
            )
            "sq128 ExecStart must wire Hy4-Flash-SQ-128, threads, dfly2 draft args, VRAM budget, and loopback bind"
        ++ lib.optional (
          (sq128Env.TI_CPU_SPIN_US or "") != "2500"
        ) "tiberius-infer.service environment must set TI_CPU_SPIN_US=2500"
        ++ lib.optional (!(allAssertionsPass sq96OffCfg)) "sq96 off preset must pass all NixOS assertions"
        ++ lib.optional (
          !(lib.hasInfix "Hy4-Flash-SQ-96.strata" sq96OffExec)
          || !(lib.hasInfix "hy4-sq96-expert-profile.bin" sq96OffExec)
          || !(lib.hasInfix "--prefill-cpu-frac 0.65" sq96OffExec)
          || !(lib.hasInfix "--vram-experts-mib 14336" sq96OffExec)
          || !(lib.hasInfix "--draft off" sq96OffExec)
          || lib.hasInfix "--dfly-max-k" sq96OffExec
        ) "sq96 off preset must wire SQ-96 paths, 0.65 prefill CPU frac, 14336 MiB VRAM, and --draft off"
        ++ lib.optional (
          !(allAssertionsPass dsv41DefaultCfg)
        ) "dsv41 default preset must pass all NixOS assertions"
        ++ lib.optional (
          dsv41DefaultCfg.config.services.tiberius-infer.draftMode != "off"
        ) "dsv41 preset must default draftMode to off (not dfly2)"
        ++ lib.optional (
          !(lib.hasInfix "/optane-pool" dsv41UnitSec) || !(lib.hasInfix "/data" dsv41UnitSec)
        ) "dsv41 preset [Unit] WantsMountsFor= must include both /optane-pool and /data"
        ++ lib.optional (
          (dsv41Env.TI_DSV41_THREADS or "") != "8"
          || (dsv41Env.TI_DSV41_CPU_THREADS or "") != "8"
          || (dsv41Env.TI_DSV41_SPEC_MODE or "") != "off"
        ) "dsv41 preset must wire TI_DSV41_THREADS, TI_DSV41_CPU_THREADS, and TI_DSV41_SPEC_MODE"
        ++ lib.optional (
          !(lib.hasInfix "--gguf /data/models/dsv41-iq2xxs/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf" dsv41Exec)
          || !(lib.hasInfix "--model-id deepseek-v4.1-flash" dsv41Exec)
          || !(lib.hasInfix "--expert-profile /optane-pool/dsv41-expert-profile.bin" dsv41Exec)
          || !(lib.hasInfix "--prefill-chunk 4096" dsv41Exec)
          || !(lib.hasInfix "--prefill-pcie-frac 0.40" dsv41Exec)
          || lib.hasInfix "--strata" dsv41Exec
        ) "dsv41 ExecStart must pass GGUF flags without Hy4 --strata arguments"
        ++ lib.optional (
          !(allAssertionsPass dsv41HybridCfg)
        ) "dsv41 hybrid preset with dsparkGgufPath must pass all NixOS assertions"
        ++
          lib.optional
            (
              (dsv41HybridEnv.TI_DSV41_SPEC_MODE or "") != "hybrid"
              || (dsv41HybridEnv.TI_DSV41_DSPARK_GGUF or "") != "/data/models/dsv41-dspark/dspark.gguf"
              || !(lib.hasInfix "/data/models/dsv41-dspark/dspark.gguf" dsv41HybridServiceSec)
            )
            "dsv41 hybrid preset must export TI_DSV41_SPEC_MODE=hybrid, TI_DSV41_DSPARK_GGUF, and check the file in ExecStartPre"
        ++
          lib.optional (!(hasFailedAssertion "dsv41" badDsv41Dfly2))
            "dsv41 with draftMode = \"dfly2\" must fail NixOS assertions instead of silently ignoring draftMode"
        ++ lib.optional (
          !(hasFailedAssertion "sq128" badSq128Suffix)
        ) "sq128 with draftMode = \"suffix\" must fail NixOS assertions"
        ++ lib.optional (
          !(hasFailedAssertion "dsparkGgufPath" badDsv41DsparkNoPath)
        ) "dsv41 with draftMode = \"dspark\" and null dsparkGgufPath must fail NixOS assertions"
        ++ lib.optional (
          !(hasFailedAssertion "dsparkGgufPath" badSq128DsparkPath)
        ) "sq128 with non-null dsparkGgufPath must fail NixOS assertions"
        ++ lib.optional (
          (pkg.pname or "") != "tiberius-infer"
        ) "pkgs.tiberius-infer pname must be tiberius-infer"
        ++ lib.optional (
          (pkg.meta.mainProgram or "") != "ti-server"
        ) "pkgs.tiberius-infer meta.mainProgram must be ti-server"
        ++ lib.optional (
          (pkg.meta.platforms or [ ]) != [ "x86_64-linux" ]
        ) "pkgs.tiberius-infer meta.platforms must be [ \"x86_64-linux\" ]"
        ++ lib.optional (!(pkg.doCheck or false)) "pkgs.tiberius-infer must keep doCheck = true"
        ++ lib.optional (
          !(lib.hasInfix "-C target-cpu=cascadelake -C target-feature=-avx512vbmi,-avx512vbmi2 -D warnings" (
            pkg.buildPhase or ""
          ))
        ) "pkgs.tiberius-infer buildPhase must pin cascadelake without avx512vbmi/avx512vbmi2"
        ++
          lib.optional
            (
              !(lib.hasInfix "cargo test --workspace --offline --locked" (pkg.checkPhase or ""))
              || !(lib.hasInfix "target/release/ti-roofline" (pkg.checkPhase or ""))
              || !(lib.hasInfix "target/release/ti-sim" (pkg.checkPhase or ""))
              || !(lib.hasInfix "vpermb|vpermi2b|vpermt2b|vpmultishiftqb|vpcompressb|vpexpandb" (
                pkg.checkPhase or ""
              ))
              || !(lib.hasInfix "m16n8k16|cp\\.async|\\.bf16" (pkg.checkPhase or ""))
            )
            "pkgs.tiberius-infer checkPhase must run workspace tests, full VBMI objdump audit (incl. ti-roofline, ti-sim, vpcompressb|vpexpandb), and sm_75 PTX audit"
        ++ lib.optional (
          !(builtins.all (b: builtins.elem b pkgBinaries) expectedBinaries)
        ) "pkgs.tiberius-infer passthru.binaries must include all 13 workspace binaries including ti-sim";
    in
    if failures == [ ] then
      pkgs.runCommand "tiberius-infer-module-eval" { } ''
        xid_watch=${lib.escapeShellArg xidWatchExec}
        if [ -z "$xid_watch" ] || [ ! -f "$xid_watch" ]; then
          echo "missing tiberius-gpu-xid-watch script" >&2
          exit 1
        fi
        grep -qE 'systemctl stop .*tiberius-infer\.service' "$xid_watch"
        touch "$out"
      ''
    else
      throw (lib.concatStringsSep "; " failures);
in
{
  tiberius-infer-swarm-harness = pkgs.runCommand "tiberius-infer-swarm-harness" { } ''
    cd ${inferRoot}

    missing=0
    for path in \
      AGENTS.md \
      GOAL.md \
      LOOP.md \
      FRONTIER.jsonl \
      tiger.layers.yaml \
      scripts/verify.sh \
      scripts/tiger_check.py \
      scripts/frontier.py \
      crates/ti-sim/Cargo.toml
    do
      if [ ! -e "$path" ]; then
        echo "missing required tiberius-infer swarm operational file: tools/tiberius-infer/$path" >&2
        missing=1
      fi
    done

    if [ "$missing" -ne 0 ]; then
      exit 1
    fi

    if [ ! -x scripts/verify.sh ]; then
      echo "tools/tiberius-infer/scripts/verify.sh must be executable" >&2
      exit 1
    fi

    if ! grep -Fq "verify-infer" ${justfilePath}; then
      echo "justfile must expose verify-infer recipe" >&2
      exit 1
    fi

    touch "$out"
  '';
}
// lib.optionalAttrs (tiberius != null) {
  tiberius-infer-module-eval = mkModuleCheck tiberius;
}
