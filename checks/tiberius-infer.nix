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
      inferHasLeaseUnit = tiberiusCfg.config.systemd.units ? "tiberius-infer-lease.service";
      strataSvc = strataEnabledEval.config.systemd.services.tiberius-strata;
      strataConflicts = strataSvc.conflicts or [ ];
      strataAfter = strataSvc.after or [ ];
      qwenUnit = tiberiusCfg.config.systemd.units."tiberius-qwen38.service".text or "";
      qwenUncensoredUnit =
        tiberiusCfg.config.systemd.units."tiberius-qwen38-uncensored.service".text or "";

      inferUnitSec = sectionOf "Unit" inferUnit;
      inferSvcSec = sectionOf "Service" inferUnit;
      qwenUnitSec = sectionOf "Unit" qwenUnit;
      qwenUncensoredUnitSec = sectionOf "Unit" qwenUncensoredUnit;

      dsv41LeaseInferSvc = dsv41LeaseCfg.config.systemd.services.tiberius-infer;
      dsv41LeaseProxySvc = dsv41LeaseCfg.config.systemd.services.tiberius-infer-lease;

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

      qfnDefaultCfg = evalInfer {
        model = "qfn";
      };
      qfn1mDflash2Cfg = evalInfer {
        model = "qfn";
        qsaKvHost = true;
        hcQ8 = true;
        kvRot = true;
        draftMode = "dflash2";
        dflash2Path = "/optane-pool/dflash2";
        dflash2MaxK = 6;
      };
      qwen435bDefaultCfg = evalInfer {
        model = "qwen4-35b";
      };
      qwen435bDflash2Cfg = evalInfer {
        model = "qwen4-35b";
        draftMode = "dflash2";
        dflash2Path = "/optane-pool/dflash2/qwen4-35b-a3b-dflash2.q4_0-selq4.pack";
        dflash2MaxK = 7;
      };

      badQfn1mNoHostKv = evalInfer {
        model = "qfn";
        maxContext = 1048576;
        qsaKvHost = false;
      };
      badQfnDflash2NoPath = evalInfer {
        model = "qfn";
        draftMode = "dflash2";
      };
      badDsv41Dflash2Path = evalInfer {
        model = "dsv41";
        dflash2Path = "/optane-pool/dflash2";
      };
      badQwen435bDflash2NoPath = evalInfer {
        model = "qwen4-35b";
        draftMode = "dflash2";
      };
      badQfnDflash2ZeroK = evalInfer {
        model = "qfn";
        draftMode = "dflash2";
        dflash2Path = "/optane-pool/dflash2/qwen3.8-flash-next-dflash2.q4_0-selq4.pack";
        dflash2MaxK = 0;
      };
      badQwen435bMtpZero = evalInfer {
        model = "qwen4-35b";
        draftMode = "mtp";
        mtpDraftLen = 0;
      };
      badQwen435b1mNoGrowNoHost = evalInfer {
        model = "qwen4-35b";
        maxContext = 1048576;
        kvGrow = false;
        qsaKvHost = false;
      };
      badQfnDraftDfly2 = evalInfer {
        model = "qfn";
        draftMode = "dfly2";
      };
      badQwen435bDraftDfly2 = evalInfer {
        model = "qwen4-35b";
        draftMode = "dfly2";
      };
      badDsv41Qwen4Flags = evalInfer {
        model = "dsv41";
        hcQ8 = true;
      };
      badKvQuantSub8Bit =
        builtins.tryEval
          (evalInfer {
            model = "qfn";
            kvQuant = "q4_0";
          }).config.services.tiberius-infer.kvQuant;
      badMaxContextTooLarge =
        builtins.tryEval
          (evalInfer {
            model = "qfn";
            maxContext = 2000000;
          }).config.services.tiberius-infer.maxContext;
      badMtpDraftLenTooLarge =
        builtins.tryEval
          (evalInfer {
            model = "qwen4-35b";
            mtpDraftLen = 8;
          }).config.services.tiberius-infer.mtpDraftLen;

      qfnSvc = qfnDefaultCfg.config.systemd.services.tiberius-infer;
      qfnWantsMounts = lib.toList (qfnSvc.unitConfig.WantsMountsFor or [ ]);
      qfnExec = qfnSvc.serviceConfig.ExecStart or "";
      qfnEnv = qfnSvc.environment or { };

      qfn1mSvc = qfn1mDflash2Cfg.config.systemd.services.tiberius-infer;
      qfn1mExec = qfn1mSvc.serviceConfig.ExecStart or "";
      qfn1mExecStartPre = lib.concatStringsSep "\n" (
        lib.toList (qfn1mSvc.serviceConfig.ExecStartPre or [ ])
      );
      qfn1mEnv = qfn1mSvc.environment or { };

      qwen435bSvc = qwen435bDefaultCfg.config.systemd.services.tiberius-infer;
      qwen435bWantsMounts = lib.toList (qwen435bSvc.unitConfig.WantsMountsFor or [ ]);
      qwen435bExec = qwen435bSvc.serviceConfig.ExecStart or "";
      qwen435bEnv = qwen435bSvc.environment or { };

      qwen435bDf2Svc = qwen435bDflash2Cfg.config.systemd.services.tiberius-infer;
      qwen435bDf2WantsMounts = lib.toList (qwen435bDf2Svc.unitConfig.WantsMountsFor or [ ]);
      qwen435bDf2Exec = qwen435bDf2Svc.serviceConfig.ExecStart or "";
      qwen435bDf2ExecStartPre = lib.concatStringsSep "\n" (
        lib.toList (qwen435bDf2Svc.serviceConfig.ExecStartPre or [ ])
      );
      qwen435bDf2Env = qwen435bDf2Svc.environment or { };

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
        "ti_qwen4_parity"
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
            || tiberiusInferCfg.model != "qfn"
            || tiberiusInferCfg.draftMode != "dflash2"
            || tiberiusInferCfg.dflash2Path != "/optane-pool/dflash2/qwen3.8-flash-next-dflash2.q4_0-selq4.pack"
            || tiberiusInferCfg.dflash2MaxK != 7
            || tiberiusInferCfg.threads != 12
            || tiberiusInferCfg.maxSlots != 4
            || tiberiusInferCfg.maxContext != 524288
            || tiberiusInferCfg.kvQuant != "int8"
            || tiberiusInferCfg.kvGrow != true
            || tiberiusInferCfg.hcQ8 != true
            || tiberiusInferCfg.thinkWrapFrac != 0.80
            || tiberiusInferCfg.host != "0.0.0.0"
            || tiberiusInferCfg.port != 8080
            || (tiberiusInferCfg.leaseProxy.enable or false)
          )
          "hosts/tiberius.nix must enable services.tiberius-infer (qfn, dflash2 k=7, 4 slots, 512K elastic int8 KV + hcQ8, direct 0.0.0.0:8080 without leaseProxy)"
        ++
          lib.optional
            (
              !(lib.hasInfix "--model-id qwen3.8-flash-next" tiberiusInferExec)
              || !(lib.hasInfix "--dflash2 /optane-pool/dflash2/qwen3.8-flash-next-dflash2.q4_0-selq4.pack" tiberiusInferExec)
              || !(lib.hasInfix "--dflash2-max-k 7" tiberiusInferExec)
              || !(lib.hasInfix "--max-slots 4" tiberiusInferExec)
              || !(lib.hasInfix "--max-context 524288" tiberiusInferExec)
              || !(lib.hasInfix "--kv-quant int8" tiberiusInferExec)
              || !(lib.hasInfix "--kv-grow" tiberiusInferExec)
              || !(lib.hasInfix "--hc-q8" tiberiusInferExec)
              || !(lib.hasInfix "--prefill-chunk 16384" tiberiusInferExec)
              || !(lib.hasInfix "--host 0.0.0.0" tiberiusInferExec)
              || !(lib.hasInfix "--port 8080" tiberiusInferExec)
              || (tiberiusInferEnv.TI_QWEN4_SPEC_MODE or "") != "dflash2"
            )
            "hosts/tiberius.nix tiberius-infer ExecStart/env must wire 4-slot 512K qfn dflash2 k=7 with --hc-q8 and 16K prefill chunk directly on 0.0.0.0:8080"
        ++ lib.optional inferHasLeaseUnit "hosts/tiberius.nix must not instantiate tiberius-infer-lease.service when leaseProxy.enable = false"
        ++ lib.optional (lib.hasInfix "tiberius-infer-lease.service" inferSvcSec) "hosts/tiberius.nix tiberius-infer.service must not start tiberius-infer-lease.service when leaseProxy.enable = false"
        ++
          lib.optional
            (
              !(builtins.elem "tiberius-infer.service" (dsv41LeaseProxySvc.bindsTo or [ ]))
              || !(builtins.elem "tiberius-infer.service" (dsv41LeaseProxySvc.partOf or [ ]))
              || !(dsv41LeaseProxySvc.serviceConfig.DynamicUser or false)
              || !(lib.hasInfix "--front 0.0.0.0:8080" (dsv41LeaseProxySvc.serviceConfig.ExecStart or ""))
              || !(lib.hasInfix "--upstream 127.0.0.1:8081" (dsv41LeaseProxySvc.serviceConfig.ExecStart or ""))
              || !(lib.hasInfix "--background-host pius" (dsv41LeaseProxySvc.serviceConfig.ExecStart or ""))
              || !(lib.hasInfix "--block-web-ui" (dsv41LeaseProxySvc.serviceConfig.ExecStart or ""))
              || (dsv41LeaseProxySvc.wantedBy or [ ]) != [ ]
              || !(builtins.any (lib.hasInfix "systemctl start --no-block tiberius-infer-lease.service") (
                dsv41LeaseInferSvc.serviceConfig.ExecStartPost or [ ]
              ))
            )
            "leaseProxy.enable = true must wire DynamicUser tiberius-infer-lease.service bound to tiberius-infer with empty wantedBy and ExecStartPost trigger"
        ++
          lib.optional
            (
              !(lib.hasInfix "tiberius-infer-tune.service" (lineWith "After=" inferUnitSec))
              || !(lib.hasInfix "tiberius-infer-tune.service" (lineWith "Wants=" inferUnitSec))
            )
            "hosts/tiberius.nix tiberius-infer.service must order Wants=/After= tiberius-infer-tune.service when inferTuned is enabled"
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
          !(allAssertionsPass qfnDefaultCfg)
        ) "qfn default preset must pass all NixOS assertions"
        ++
          lib.optional
            (
              qfnDefaultCfg.config.services.tiberius-infer.draftMode != "auto"
              || qfnDefaultCfg.config.services.tiberius-infer.maxContext != 262144
              || qfnDefaultCfg.config.services.tiberius-infer.kvQuant != "int8"
              || qfnDefaultCfg.config.services.tiberius-infer.kvGrow != true
              || qfnDefaultCfg.config.services.tiberius-infer.qsaKvHost != false
              || qfnDefaultCfg.config.services.tiberius-infer.hcQ8 != false
              || qfnDefaultCfg.config.services.tiberius-infer.kvRot != false
              || qfnDefaultCfg.config.services.tiberius-infer.thinkWrapFrac != 0.80
            )
            "qfn preset must default to auto draftMode, 262K maxContext, int8 KV, kvGrow=true, thinkWrapFrac=0.80"
        ++ lib.optional (
          !(builtins.elem "/optane-pool" qfnWantsMounts)
        ) "qfn preset [Unit] WantsMountsFor= must include /optane-pool"
        ++
          lib.optional
            (
              (qfnEnv.TI_QWEN4_SPEC_MODE or "") != "auto"
              || (qfnEnv.TI_QWEN4_CPU_R4 or "") != "1"
              || (qfnEnv.TI_QWEN4_R4_EAGER or "") != "1"
              || (qfnEnv.TI_QWEN4_CPU_WARM or "") != "1"
              || (qfnEnv.TI_QWEN4_OPT_GPU_SOA or "") != "1"
              || (qfnEnv ? TI_QWEN4_VCACHE_MAX_SWAPS)
            )
            "qfn default preset must export TI_QWEN4_{SPEC_MODE=auto,CPU_R4=1,R4_EAGER=1,CPU_WARM=1,OPT_GPU_SOA=1} and avoid hardcoding TI_QWEN4_VCACHE_MAX_SWAPS"
        ++
          lib.optional
            (
              !(lib.hasInfix "--gguf /optane-pool/models/qwen38-gsq-rco/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" qfnExec)
              || !(lib.hasInfix "--model-id qwen3.8-flash-next" qfnExec)
              || !(lib.hasInfix "--expert-profile /optane-pool/qfn-expert-profile.bin" qfnExec)
              || !(lib.hasInfix "--max-context 262144" qfnExec)
              || !(lib.hasInfix "--kv-quant int8" qfnExec)
              || !(lib.hasInfix "--kv-grow" qfnExec)
              || !(lib.hasInfix "--prefill-chunk 16384" qfnExec)
              || !(lib.hasInfix "--prefill-pcie-frac 0.75" qfnExec)
              || !(lib.hasInfix "--decode-pcie-auto" qfnExec)
              || !(lib.hasInfix "--think-wrap-frac 0.8" qfnExec)
              || lib.hasInfix "--qsa-kv-host" qfnExec
              || lib.hasInfix "--hc-q8" qfnExec
              || lib.hasInfix "--kv-rot" qfnExec
              || lib.hasInfix "--dflash2" qfnExec
              || lib.hasInfix "--strata" qfnExec
            )
            "qfn default ExecStart must wire QFN GGUF, profile, 262K ctx, int8 KV, --kv-grow, --decode-pcie-auto, and omit disabled optional flags"
        ++ lib.optional (
          !(allAssertionsPass qfn1mDflash2Cfg)
        ) "qfn 1M qsaKvHost + hcQ8 + kvRot + dflash2 preset must pass all NixOS assertions"
        ++
          lib.optional
            (
              qfn1mDflash2Cfg.config.services.tiberius-infer.maxContext != 1048576
              || (qfn1mEnv.TI_QWEN4_SPEC_MODE or "") != "dflash2"
              || !(lib.hasInfix "--max-context 1048576" qfn1mExec)
              || !(lib.hasInfix "--qsa-kv-host" qfn1mExec)
              || !(lib.hasInfix "--hc-q8" qfn1mExec)
              || !(lib.hasInfix "--kv-rot" qfn1mExec)
              || !(lib.hasInfix "--dflash2 /optane-pool/dflash2" qfn1mExec)
              || !(lib.hasInfix "--dflash2-max-k 6" qfn1mExec)
              || !(lib.hasInfix "/optane-pool/dflash2" qfn1mExecStartPre)
            )
            "qfn 1M dflash2 preset must default maxContext to 1048576, wire --qsa-kv-host/--hc-q8/--kv-rot/--dflash2, and verify dflash2Path in ExecStartPre"
        ++ lib.optional (
          !(allAssertionsPass qwen435bDefaultCfg)
        ) "qwen4-35b default preset must pass all NixOS assertions"
        ++
          lib.optional
            (
              qwen435bDefaultCfg.config.services.tiberius-infer.draftMode != "auto"
              || qwen435bDefaultCfg.config.services.tiberius-infer.maxContext != 1048576
              || qwen435bDefaultCfg.config.services.tiberius-infer.mtpDraftLen != 3
              || qwen435bWantsMounts != [ ]
              || (qwen435bEnv.TI_QWEN4_SPEC_MODE or "") != "auto"
              || (qwen435bEnv.TI_QWEN4_OPT_GPU_SOA or "") != "1"
              || (qwen435bEnv ? TI_QWEN4_CPU_R4)
              || !(lib.hasInfix "--gguf /dev/shm/qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf" qwen435bExec)
              || !(lib.hasInfix "--model-id qwen4-35b-a3b" qwen435bExec)
              || !(lib.hasInfix "--max-context 1048576" qwen435bExec)
              || !(lib.hasInfix "--kv-quant int8" qwen435bExec)
              || !(lib.hasInfix "--kv-grow" qwen435bExec)
              || !(lib.hasInfix "--mtp-draft-len 3" qwen435bExec)
              || !(lib.hasInfix "--prefill-chunk 16384" qwen435bExec)
              || !(lib.hasInfix "--think-wrap-frac 0.8" qwen435bExec)
              || lib.hasInfix "--expert-profile" qwen435bExec
              || lib.hasInfix "--prefill-pcie-frac" qwen435bExec
              || lib.hasInfix "--dflash2" qwen435bExec
            )
            "qwen4-35b preset must wire /dev/shm GGUF, 1M maxContext, int8 KV, --kv-grow, --mtp-draft-len 3, --prefill-chunk 16384, and omit QFN-only CPU R4/profile flags"
        ++ lib.optional (
          !(allAssertionsPass qwen435bDflash2Cfg)
        ) "qwen4-35b dflash2 preset must pass all NixOS assertions"
        ++
          lib.optional
            (
              !(builtins.elem "/optane-pool" qwen435bDf2WantsMounts)
              || (qwen435bDf2Env.TI_QWEN4_SPEC_MODE or "") != "dflash2"
              || !(lib.hasInfix "--dflash2 /optane-pool/dflash2/qwen4-35b-a3b-dflash2.q4_0-selq4.pack" qwen435bDf2Exec)
              || !(lib.hasInfix "--dflash2-max-k 7" qwen435bDf2Exec)
              || !(lib.hasInfix "--prefill-chunk 16384" qwen435bDf2Exec)
              || !(lib.hasInfix "/optane-pool/dflash2/qwen4-35b-a3b-dflash2.q4_0-selq4.pack" qwen435bDf2ExecStartPre)
            )
            "qwen4-35b dflash2 preset must wire WantsMountsFor=/optane-pool, --dflash2, --dflash2-max-k 7, --prefill-chunk 16384, and ExecStartPre check"
        ++ lib.optional (
          !(hasFailedAssertion "qsaKvHost" badQfn1mNoHostKv)
        ) "qfn with maxContext = 1048576 and qsaKvHost = false must fail NixOS assertions"
        ++ lib.optional (
          !(hasFailedAssertion "dflash2Path" badQfnDflash2NoPath)
        ) "qfn with draftMode = \"dflash2\" and null dflash2Path must fail NixOS assertions"
        ++ lib.optional (
          !(hasFailedAssertion "dflash2Path" badDsv41Dflash2Path)
        ) "dsv41 with non-null dflash2Path must fail NixOS assertions"
        ++ lib.optional (
          !(hasFailedAssertion "dflash2Path" badQwen435bDflash2NoPath)
        ) "qwen4-35b with draftMode = \"dflash2\" and null dflash2Path must fail NixOS assertions"
        ++ lib.optional (
          !(hasFailedAssertion "dflash2MaxK" badQfnDflash2ZeroK)
        ) "qfn with draftMode = \"dflash2\" and dflash2MaxK = 0 must fail NixOS assertions"
        ++ lib.optional (
          !(hasFailedAssertion "mtpDraftLen" badQwen435bMtpZero)
        ) "qwen4-35b with draftMode = \"mtp\" and mtpDraftLen = 0 must fail NixOS assertions"
        ++
          lib.optional (!(hasFailedAssertion "kvGrow" badQwen435b1mNoGrowNoHost))
            "qwen4-35b with maxContext = 1048576, kvGrow = false, qsaKvHost = false must fail NixOS assertions"
        ++ lib.optional (
          !(hasFailedAssertion "qfn" badQfnDraftDfly2)
        ) "qfn with draftMode = \"dfly2\" must fail NixOS assertions"
        ++ lib.optional (
          !(hasFailedAssertion "qwen4-35b" badQwen435bDraftDfly2)
        ) "qwen4-35b with draftMode = \"dfly2\" must fail NixOS assertions"
        ++ lib.optional (
          !(hasFailedAssertion "qsaKvHost,hcQ8,kvRot" badDsv41Qwen4Flags)
        ) "dsv41 with hcQ8 = true must fail NixOS assertions"
        ++ lib.optional badKvQuantSub8Bit.success "kvQuant must reject < 8-bit formats such as q4_0 at the Nix type level"
        ++ lib.optional badMaxContextTooLarge.success "maxContext must reject values > 1048576 at the Nix type level"
        ++ lib.optional badMtpDraftLenTooLarge.success "mtpDraftLen must reject values > 7 at the Nix type level"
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
        ++
          lib.optional
            (
              !(lib.hasInfix "-C target-cpu=cascadelake -C target-feature=-avx512vbmi,-avx512vbmi2 -D warnings" (
                pkg.buildPhase or ""
              ))
              || !(lib.hasInfix "crates/ti-qwen4/kernels/qwen4_sm75.cu" (pkg.buildPhase or ""))
              || !(lib.hasInfix "ptx_out/qwen4_sm75.ptx" (pkg.buildPhase or ""))
            )
            "pkgs.tiberius-infer buildPhase must pin cascadelake without avx512vbmi/avx512vbmi2 and compile qwen4_sm75.cu -> ptx_out/qwen4_sm75.ptx"
        ++
          lib.optional
            (
              !(lib.hasInfix "cargo test --release --workspace --offline --locked" (pkg.checkPhase or ""))
              || !(lib.hasInfix "target/release/ti_qwen4_parity" (pkg.checkPhase or ""))
              || !(lib.hasInfix "target/release/ti-roofline" (pkg.checkPhase or ""))
              || !(lib.hasInfix "target/release/ti-sim" (pkg.checkPhase or ""))
              || !(lib.hasInfix "vpermb|vpermi2b|vpermt2b|vpmultishiftqb|vpcompressb|vpexpandb" (
                pkg.checkPhase or ""
              ))
              || !(lib.hasInfix "ptx_out/qwen4_sm75.ptx" (pkg.checkPhase or ""))
              || !(lib.hasInfix "m16n8k16|cp\\.async|\\.bf16" (pkg.checkPhase or ""))
            )
            "pkgs.tiberius-infer checkPhase must run workspace tests, full VBMI objdump audit (incl. ti_qwen4_parity, ti-roofline, ti-sim, vpcompressb|vpexpandb), and sm_75 PTX audit incl. qwen4_sm75.ptx"
        ++
          lib.optional (!(builtins.all (b: builtins.elem b pkgBinaries) expectedBinaries))
            "pkgs.tiberius-infer passthru.binaries must include all 14 workspace binaries including ti_qwen4_parity and ti-sim";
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
