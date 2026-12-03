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
      strataEnabledEval = lib.evalModules {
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
                default = "/stub/nvidia";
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
              package = pkgs.emptyDirectory;
              mmapExperts = false;
              mountOptane = false;
              formatOptane = false;
            };
          }
        ];
      };
      inferUnit = tiberiusCfg.config.systemd.units."tiberius-infer.service".text or "";
      inferLeaseUnit = tiberiusCfg.config.systemd.units."tiberius-infer-lease.service".text or "";
      strataSvc = strataEnabledEval.config.systemd.services.tiberius-strata;
      strataConflicts = strataSvc.conflicts or [ ];
      strataAfter = strataSvc.after or [ ];
      qwenUnit = tiberiusCfg.config.systemd.units."tiberius-qwen38.service".text or "";
      qwenUncensoredUnit =
        tiberiusCfg.config.systemd.units."tiberius-qwen38-uncensored.service".text or "";

      inferUnitSec = sectionOf "Unit" inferUnit;
      inferSvcSec = sectionOf "Service" inferUnit;
      inferLeaseUnitSec = sectionOf "Unit" inferLeaseUnit;
      inferLeaseSvcSec = sectionOf "Service" inferLeaseUnit;
      qwenUnitSec = sectionOf "Unit" qwenUnit;
      qwenUncensoredUnitSec = sectionOf "Unit" qwenUncensoredUnit;

      tiberiusInferCfg = tiberiusCfg.config.services.tiberius-infer;
      tiberiusInferExec =
        tiberiusCfg.config.systemd.services.tiberius-infer.serviceConfig.ExecStart or "";
      tiberiusInferEnv = tiberiusCfg.config.systemd.services.tiberius-infer.environment or { };

      xidWatchDrv = tiberiusCfg.config.systemd.services.tiberius-gpu-xid-watch.serviceConfig.ExecStart;
      xidWatchText = xidWatchDrv.text or "";
      xidWatchExec = toString xidWatchDrv;

      # Lightweight lib.evalModules harness for the 8 preset/negative-path
      # option cases (avoids re-evaluating full tiberius + specialisations 8x).
      evalInfer =
        inferCfg:
        lib.evalModules {
          specialArgs = { inherit pkgs; };
          modules = [
            ../profiles/nixos/tiberius-infer.nix
            {
              options = {
                assertions = lib.mkOption {
                  type = lib.types.listOf (
                    lib.types.submodule {
                      options = {
                        assertion = lib.mkOption { type = lib.types.bool; };
                        message = lib.mkOption { type = lib.types.str; };
                      };
                    }
                  );
                  default = [ ];
                };
                warnings = lib.mkOption {
                  type = lib.types.listOf lib.types.str;
                  default = [ ];
                };
                hardware.nvidia.package = lib.mkOption {
                  type = lib.types.anything;
                  default = "/stub/nvidia";
                };
                systemd.services = lib.mkOption {
                  type = lib.types.attrsOf lib.types.anything;
                  default = { };
                };
                environment.systemPackages = lib.mkOption {
                  type = lib.types.listOf lib.types.anything;
                  default = [ ];
                };
              };
            }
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

      sq128Cfg = evalInfer { model = "sq128"; };
      sq128OffCfg = evalInfer {
        model = "sq128";
        draftMode = "off";
      };
      sq96OffCfg = evalInfer {
        model = "sq96";
        draftMode = "off";
      };
      sq96Dfly2Cfg = evalInfer {
        model = "sq96";
        draftMode = "dfly2";
      };
      dsv41DefaultCfg = evalInfer {
        model = "dsv41";
        threads = 8;
      };
      dsv41HybridCfg = evalInfer {
        model = "dsv41";
        draftMode = "hybrid";
        dsparkGgufPath = "/data/models/dsv41-dspark-1017/FLE-DSpark-V4.1-1017-Q2K-Q8.gguf";
      };
      dsv41LeaseCfg = evalInfer {
        model = "dsv41";
        draftMode = "suffix";
        specRegime = "b";
        maxSlots = 1;
        maxKvTokens = 524288;
        host = "127.0.0.1";
        port = 8081;
        leaseProxy.enable = true;
      };

      badDsv41Dfly2 = evalInfer {
        model = "dsv41";
        draftMode = "dfly2";
      };
      badSq128Suffix = evalInfer {
        model = "sq128";
        draftMode = "suffix";
      };
      badDsv41DsparkNoPath = evalInfer {
        model = "dsv41";
        draftMode = "dspark";
      };
      badSq128DsparkPath = evalInfer {
        model = "sq128";
        draftMode = "dfly2";
        dsparkGgufPath = "/data/models/dsv41-dspark/dspark.gguf";
      };
      badDsv41TooManySlots = evalInfer {
        model = "dsv41";
        maxSlots = 9;
      };
      badLeaseNonLoopback = evalInfer {
        model = "dsv41";
        host = "0.0.0.0";
        port = 8081;
        leaseProxy.enable = true;
      };
      badLeasePortCollision = evalInfer {
        model = "dsv41";
        host = "127.0.0.1";
        port = 8080;
        leaseProxy = {
          enable = true;
          port = 8080;
        };
      };

      sq128Svc = sq128Cfg.config.systemd.services.tiberius-infer;
      sq128UnitCfg = sq128Svc.unitConfig or { };
      sq128SvcCfg = sq128Svc.serviceConfig or { };
      sq128After = sq128Svc.after or [ ];
      sq128Conflicts = sq128Svc.conflicts or [ ];
      sq128WantsMounts = lib.toList (sq128UnitCfg.WantsMountsFor or [ ]);
      sq128Exec = sq128SvcCfg.ExecStart or "";
      sq128Env = sq128Svc.environment or { };

      sq128OffExec = sq128OffCfg.config.systemd.services.tiberius-infer.serviceConfig.ExecStart or "";
      sq96OffExec = sq96OffCfg.config.systemd.services.tiberius-infer.serviceConfig.ExecStart or "";
      sq96Dfly2Exec = sq96Dfly2Cfg.config.systemd.services.tiberius-infer.serviceConfig.ExecStart or "";

      dsv41Svc = dsv41DefaultCfg.config.systemd.services.tiberius-infer;
      dsv41WantsMounts = lib.toList (dsv41Svc.unitConfig.WantsMountsFor or [ ]);
      dsv41Exec = dsv41Svc.serviceConfig.ExecStart or "";
      dsv41Env = dsv41Svc.environment or { };

      dsv41HybridSvc = dsv41HybridCfg.config.systemd.services.tiberius-infer;
      dsv41HybridExecStartPre = lib.concatStringsSep "\n" (
        lib.toList (dsv41HybridSvc.serviceConfig.ExecStartPre or [ ])
      );
      dsv41HybridEnv = dsv41HybridSvc.environment or { };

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
        lib.optional
          (
            !(tiberiusInferCfg.enable or false)
            || tiberiusInferCfg.model != "dsv41"
            || tiberiusInferCfg.draftMode != "suffix"
            || tiberiusInferCfg.specRegime != "b"
            || tiberiusInferCfg.maxSlots != 1
            || tiberiusInferCfg.maxKvTokens != 524288
            || tiberiusInferCfg.host != "127.0.0.1"
            || tiberiusInferCfg.port != 8081
            || !(tiberiusInferCfg.leaseProxy.enable or false)
            || tiberiusInferCfg.leaseProxy.port != 8080
          )
          "hosts/tiberius.nix must enable services.tiberius-infer (dsv41, suffix, regime b, 1 slot, 512K ctx, loopback :8081 behind lease proxy :8080)"
        ++
          lib.optional
            (
              !(lib.hasInfix "--max-slots 1" tiberiusInferExec)
              || !(lib.hasInfix "--max-kv-tokens 524288" tiberiusInferExec)
              || !(lib.hasInfix "--host 127.0.0.1" tiberiusInferExec)
              || !(lib.hasInfix "--port 8081" tiberiusInferExec)
              || (tiberiusInferEnv.TI_DSV41_SPEC_MODE or "") != "suffix"
              || (tiberiusInferEnv.TI_DSV41_SPEC_REGIME or "") != "b"
            )
            "hosts/tiberius.nix tiberius-infer ExecStart/env must wire 1-slot 512K dsv41 suffix regime b on 127.0.0.1:8081"
        ++
          lib.optional
            (
              !(lib.hasInfix "BindsTo=tiberius-infer.service" inferLeaseUnitSec)
              || !(lib.hasInfix "PartOf=tiberius-infer.service" inferLeaseUnitSec)
              || !(lib.hasInfix "DynamicUser=true" inferLeaseSvcSec)
              || !(lib.hasInfix "--front 0.0.0.0:8080" inferLeaseSvcSec)
              || !(lib.hasInfix "--upstream 127.0.0.1:8081" inferLeaseSvcSec)
              || !(lib.hasInfix "--background-host pius" inferLeaseSvcSec)
              || !(lib.hasInfix "--block-web-ui" inferLeaseSvcSec)
            )
            "tiberius-infer-lease.service must bind to tiberius-infer, run DynamicUser, and front :8080 -> 127.0.0.1:8081 with --background-host pius"
        ++ lib.optional (lib.hasInfix "WantedBy=" inferLeaseUnit) "tiberius-infer-lease.service must not set WantedBy= (avoids Wants/BindsTo restart-storm loop on ExecStartPre failure)"
        ++
          lib.optional (!(lib.hasInfix "systemctl start --no-block tiberius-infer-lease.service" inferSvcSec))
            "tiberius-infer.service [Service] ExecStartPost= must start tiberius-infer-lease.service after ExecStartPre passes"
        ++ lib.optional (
          !(lib.hasInfix "tiberius-strata-lease.service" (lineWith "Conflicts=" inferUnitSec))
        ) "tiberius-infer.service [Unit] Conflicts= must include tiberius-strata-lease.service"
        ++ lib.optional (
          !(builtins.any (
            p: (p.pname or "") == "tiberius-infer"
          ) tiberiusCfg.config.environment.systemPackages)
        ) "hosts/tiberius.nix must include pkgs.tiberius-infer in environment.systemPackages"
        ++
          lib.optional
            (
              !(builtins.elem "tiberius-infer.service" strataConflicts)
              || !(builtins.elem "tiberius-infer-lease.service" strataConflicts)
            )
            "tiberius-strata.service [Unit] Conflicts= must include tiberius-infer.service and tiberius-infer-lease.service"
        ++
          lib.optional
            (
              !(builtins.elem "tiberius-infer.service" strataAfter)
              || !(builtins.elem "tiberius-infer-lease.service" strataAfter)
            )
            "tiberius-strata.service [Unit] After= must include tiberius-infer.service and tiberius-infer-lease.service"
        ++
          lib.optional
            (
              !(lib.hasInfix "tiberius-infer.service" (lineWith "Conflicts=" qwenUnitSec))
              || !(lib.hasInfix "tiberius-infer-lease.service" (lineWith "Conflicts=" qwenUnitSec))
            )
            "tiberius-qwen38.service [Unit] Conflicts= must include tiberius-infer.service and tiberius-infer-lease.service"
        ++
          lib.optional
            (
              !(lib.hasInfix "tiberius-infer.service" (lineWith "After=" qwenUnitSec))
              || !(lib.hasInfix "tiberius-infer-lease.service" (lineWith "After=" qwenUnitSec))
            )
            "tiberius-qwen38.service [Unit] After= must include tiberius-infer.service and tiberius-infer-lease.service"
        ++
          lib.optional
            (
              !(lib.hasInfix "tiberius-infer.service" (lineWith "Conflicts=" qwenUncensoredUnitSec))
              || !(lib.hasInfix "tiberius-infer-lease.service" (lineWith "Conflicts=" qwenUncensoredUnitSec))
            )
            "tiberius-qwen38-uncensored.service [Unit] Conflicts= must include tiberius-infer.service and tiberius-infer-lease.service"
        ++
          lib.optional
            (
              !(lib.hasInfix "tiberius-infer.service" (lineWith "After=" qwenUncensoredUnitSec))
              || !(lib.hasInfix "tiberius-infer-lease.service" (lineWith "After=" qwenUncensoredUnitSec))
            )
            "tiberius-qwen38-uncensored.service [Unit] After= must include tiberius-infer.service and tiberius-infer-lease.service"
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
          !(builtins.elem "tiberius-strata.service" sq128Conflicts)
          || !(builtins.elem "tiberius-qwen38.service" sq128Conflicts)
          || !(builtins.elem "tiberius-qwen38-uncensored.service" sq128Conflicts)
          || !(builtins.elem "tiberius-ninfer.service" sq128Conflicts)
        ) "tiberius-infer.service [Unit] Conflicts= must cover all competing GPU engines"
        ++
          lib.optional
            (
              !(builtins.elem "nvidia-persistenced.service" sq128After)
              || !(builtins.elem "tiberius-strata.service" sq128After)
              || !(builtins.elem "tiberius-qwen38.service" sq128After)
              || !(builtins.elem "tiberius-qwen38-uncensored.service" sq128After)
            )
            "tiberius-infer.service [Unit] After= must order after nvidia-persistenced and competing GPU engines"
        ++ lib.optional (
          !(builtins.elem "/optane-pool" sq128WantsMounts)
        ) "tiberius-infer.service [Unit] must declare WantsMountsFor=/optane-pool for sq128"
        ++ lib.optional (
          sq128UnitCfg ? RequiresMountsFor
        ) "tiberius-infer.service [Unit] must use WantsMountsFor= rather than RequiresMountsFor="
        ++ lib.optional (
          toString (sq128UnitCfg.StartLimitIntervalSec or "") != "600"
          || toString (sq128UnitCfg.StartLimitBurst or "") != "5"
        ) "tiberius-infer.service [Unit] must set StartLimitIntervalSec=600 and StartLimitBurst=5"
        ++ lib.optional (builtins.any (lib.hasPrefix "StartLimit") (builtins.attrNames sq128SvcCfg)) "tiberius-infer.service [Service] must not contain StartLimit* (keep them in unitConfig)"
        ++ lib.optional (
          !(sq128SvcCfg.PrivateTmp or false)
          || !(sq128SvcCfg.ProtectHome or false)
          || !(sq128SvcCfg.NoNewPrivileges or false)
          || !(sq128SvcCfg.ProtectKernelLogs or false)
          || !(sq128SvcCfg.ProtectControlGroups or false)
        ) "tiberius-infer.service [Service] must apply safe systemd hardening"
        ++
          lib.optional
            ((sq128SvcCfg.PrivateDevices or false) || (sq128SvcCfg.ProtectSystem or "") == "strict")
            "tiberius-infer.service [Service] must not enable PrivateDevices or ProtectSystem=strict (breaks /dev/nvidia* or /optane-pool)"
        ++
          lib.optional
            (
              !(builtins.elem "CAP_SYS_ADMIN" (lib.toList (sq128SvcCfg.CapabilityBoundingSet or [ ])))
              || !(builtins.elem "CAP_SYS_ADMIN" (lib.toList (sq128SvcCfg.AmbientCapabilities or [ ])))
              || (sq128SvcCfg.LimitMEMLOCK or "") != "infinity"
              || (sq128SvcCfg.TimeoutStopSec or "") != "30s"
            )
            "tiberius-infer.service [Service] must preserve CAP_SYS_ADMIN, LimitMEMLOCK=infinity, and TimeoutStopSec=30s"
        ++
          lib.optional
            (
              !(lib.hasInfix "Hy4-Flash-SQ-128.strata" sq128Exec)
              || !(lib.hasInfix "--threads 12" sq128Exec)
              || !(lib.hasInfix "--draft dfly2" sq128Exec)
              || !(lib.hasInfix "--dfly-max-k 3" sq128Exec)
              || !(lib.hasInfix "--dfly-conf 0.40" sq128Exec)
              || !(lib.hasInfix "--vram-experts-mib 14336" sq128Exec)
              || !(lib.hasInfix "--vcache-frac 0.74" sq128Exec)
              || !(lib.hasInfix "--vcache-decay 0.985" sq128Exec)
              || !(lib.hasInfix "--vcache-max-swaps 2" sq128Exec)
              || !(lib.hasInfix "--prefill-cpu-frac 0.75" sq128Exec)
              || !(lib.hasInfix "--host 127.0.0.1" sq128Exec)
            )
            "sq128 dfly2 ExecStart must wire Wave-5 SQ-128 dfly2 flags (14336 MiB VRAM, vcache 0.74/0.985/2, prefill 0.75, dfly2 k=3 conf=0.40, loopback)"
        ++ lib.optional (!(allAssertionsPass sq128OffCfg)) "sq128 off preset must pass all NixOS assertions"
        ++
          lib.optional
            (
              !(lib.hasInfix "Hy4-Flash-SQ-128.strata" sq128OffExec)
              || !(lib.hasInfix "hy4-expert-profile.bin" sq128OffExec)
              || !(lib.hasInfix "--prefill-cpu-frac 0.75" sq128OffExec)
              || !(lib.hasInfix "--vram-experts-mib 14592" sq128OffExec)
              || !(lib.hasInfix "--vcache-frac 0.74" sq128OffExec)
              || !(lib.hasInfix "--vcache-decay 0.985" sq128OffExec)
              || !(lib.hasInfix "--vcache-max-swaps 2" sq128OffExec)
              || !(lib.hasInfix "--draft off" sq128OffExec)
              || lib.hasInfix "--dfly-max-k" sq128OffExec
            )
            "sq128 off preset must wire Wave-5 SQ-128 off flags (14592 MiB VRAM, vcache 0.74/0.985/2, prefill 0.75, --draft off)"
        ++ lib.optional (
          (sq128Env.TI_CPU_SPIN_US or "") != "2500"
        ) "tiberius-infer.service environment must set TI_CPU_SPIN_US=2500"
        ++ lib.optional (!(allAssertionsPass sq96OffCfg)) "sq96 off preset must pass all NixOS assertions"
        ++
          lib.optional
            (
              !(lib.hasInfix "Hy4-Flash-SQ-96.strata" sq96OffExec)
              || !(lib.hasInfix "hy4-sq96-expert-profile.bin" sq96OffExec)
              || !(lib.hasInfix "--prefill-cpu-frac 0.75" sq96OffExec)
              || !(lib.hasInfix "--vram-experts-mib 14592" sq96OffExec)
              || !(lib.hasInfix "--vcache-frac 0.80" sq96OffExec)
              || !(lib.hasInfix "--vcache-decay 0.985" sq96OffExec)
              || !(lib.hasInfix "--vcache-max-swaps 2" sq96OffExec)
              || !(lib.hasInfix "--draft off" sq96OffExec)
              || lib.hasInfix "--dfly-max-k" sq96OffExec
            )
            "sq96 off preset must wire Wave-5 SQ-96 off flags (0.75 prefill, 14592 MiB VRAM, vcache 0.80/0.985/2, --draft off)"
        ++ lib.optional (
          !(allAssertionsPass sq96Dfly2Cfg)
        ) "sq96 dfly2 preset must pass all NixOS assertions"
        ++
          lib.optional
            (
              !(lib.hasInfix "Hy4-Flash-SQ-96.strata" sq96Dfly2Exec)
              || !(lib.hasInfix "hy4-sq96-expert-profile.bin" sq96Dfly2Exec)
              || !(lib.hasInfix "--prefill-cpu-frac 0.75" sq96Dfly2Exec)
              || !(lib.hasInfix "--vram-experts-mib 14336" sq96Dfly2Exec)
              || !(lib.hasInfix "--vcache-frac 0.80" sq96Dfly2Exec)
              || !(lib.hasInfix "--vcache-decay 0.985" sq96Dfly2Exec)
              || !(lib.hasInfix "--vcache-max-swaps 2" sq96Dfly2Exec)
              || !(lib.hasInfix "--draft dfly2" sq96Dfly2Exec)
              || !(lib.hasInfix "--dfly-max-k 3" sq96Dfly2Exec)
              || !(lib.hasInfix "--dfly-conf 0.40" sq96Dfly2Exec)
            )
            "sq96 dfly2 preset must wire Wave-5 SQ-96 dfly2 flags (0.75 prefill, 14336 MiB VRAM, vcache 0.80/0.985/2, dfly2 k=3 conf=0.40)"
        ++ lib.optional (
          !(allAssertionsPass dsv41DefaultCfg)
        ) "dsv41 default preset must pass all NixOS assertions"
        ++ lib.optional (
          dsv41DefaultCfg.config.services.tiberius-infer.draftMode != "off"
        ) "dsv41 preset must default draftMode to off (not dfly2)"
        ++ lib.optional (
          !(builtins.elem "/optane-pool" dsv41WantsMounts) || !(builtins.elem "/data" dsv41WantsMounts)
        ) "dsv41 preset [Unit] WantsMountsFor= must include both /optane-pool and /data"
        ++
          lib.optional
            (
              (dsv41Env.TI_DSV41_THREADS or "") != "8"
              || (dsv41Env.TI_DSV41_CPU_THREADS or "") != "8"
              || (dsv41Env.TI_DSV41_SPEC_MODE or "") != "off"
              || (dsv41Env.TI_DSV41_R4_PREWARM_MIB or "") != "4096"
              || (dsv41Env.TI_DSV41_R4_PREWARM_MS or "") != "1500"
            )
            "dsv41 off preset must wire TI_DSV41_THREADS, TI_DSV41_CPU_THREADS, TI_DSV41_SPEC_MODE=off, and Wave-5 R4 prewarm env (4096 MiB / 1500 ms)"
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
              ||
                (dsv41HybridEnv.TI_DSV41_DSPARK_GGUF or "")
                != "/data/models/dsv41-dspark-1017/FLE-DSpark-V4.1-1017-Q2K-Q8.gguf"
              || (dsv41HybridEnv ? TI_DSV41_R4_PREWARM_MIB)
              || (dsv41HybridEnv ? TI_DSV41_R4_PREWARM_MS)
              || !(lib.hasInfix "/data/models/dsv41-dspark-1017/FLE-DSpark-V4.1-1017-Q2K-Q8.gguf" dsv41HybridExecStartPre)
            )
            "dsv41 hybrid preset must export TI_DSV41_SPEC_MODE=hybrid, TI_DSV41_DSPARK_GGUF, omit off-only R4 prewarm env, and check the file in ExecStartPre"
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
          !(allAssertionsPass dsv41LeaseCfg)
        ) "dsv41 512K suffix regime b with leaseProxy must pass all NixOS assertions"
        ++ lib.optional (
          !(hasFailedAssertion "maxSlots" badDsv41TooManySlots)
        ) "dsv41 with maxSlots > 8 must fail NixOS assertions"
        ++ lib.optional (
          !(hasFailedAssertion "leaseProxy" badLeaseNonLoopback)
        ) "leaseProxy with non-loopback host must fail NixOS assertions"
        ++ lib.optional (
          !(hasFailedAssertion "leaseProxy" badLeasePortCollision)
        ) "leaseProxy with port == leaseProxy.port must fail NixOS assertions"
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
