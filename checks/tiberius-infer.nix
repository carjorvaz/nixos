{
  pkgs,
  lib,
  tiberius ? null,
  tiberiusInferSrc,
}:

let
  inferRoot = tiberiusInferSrc;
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
      inferUnit = tiberiusCfg.config.systemd.units."tiberius-infer.service".text or "";
      inferHasLeaseUnit = tiberiusCfg.config.systemd.units ? "tiberius-infer-lease.service";

      inferUnitSec = sectionOf "Unit" inferUnit;
      inferSvcSec = sectionOf "Service" inferUnit;

      tiberiusInferCfg = tiberiusCfg.config.services.tiberius-infer;
      tiberiusInferSvc = tiberiusCfg.config.systemd.services.tiberius-infer;
      tiberiusInferExec = tiberiusInferSvc.serviceConfig.ExecStart or "";
      tiberiusInferExecStartPre = lib.concatStringsSep "\n" (
        lib.toList (tiberiusInferSvc.serviceConfig.ExecStartPre or [ ])
      );
      tiberiusInferEnv = tiberiusInferSvc.environment or { };
      tiberiusInferWantsMounts = lib.toList (tiberiusInferSvc.unitConfig.WantsMountsFor or [ ]);

      xidWatchDrv = tiberiusCfg.config.systemd.services.tiberius-gpu-xid-watch.serviceConfig.ExecStart;
      xidWatchText = xidWatchDrv.text or "";
      xidWatchExec = toString xidWatchDrv;

      tiSwitchPkg = lib.findFirst (
        p: (p.name or "") == "ti-switch"
      ) null tiberiusCfg.config.environment.systemPackages;
      tiSwitchPresets = if tiSwitchPkg != null then tiSwitchPkg.passthru.presets or [ ] else [ ];
      tiSwitchCatalog = if tiSwitchPkg != null then tiSwitchPkg.passthru.presetCatalog or null else null;

      expectedSwitchPresets = [
        "nemochonk-nano"
        "nemochonk-heretic"
        "nemochonk-flash"
        "inkling2-mini"
        "muse-glimmer-30b"
        "muse-glimmer-30b-dflash2"
        "qfn"
        "qwen4-35b"
        "dsv41"
        "dsv41-hybrid"
        "dsv41-hybrid-lora"
        "sq128"
        "sq96"
      ];

      # Lightweight lib.evalModules harness for preset/negative-path option cases
      # (avoids re-evaluating full tiberius + specialisations per case).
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
        dsaKvHost = true;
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
        dsparkGgufPath = "/optane-pool/models/dsv41-1214-dspark/DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.gguf";
        loraPath = "/data/models/dsv41-1214-lora/DeepSeek-V4.1-Flash-1214-Uncensored-LoRA.gguf";
        loraAlias = "deepseek-v4.1-flash-uncensored";
        loraIncludeExperts = true;
      };

      nemochonkDefaultCfg = evalInfer {
        model = "nemochonk-nano";
        loraPath = "/optane/models/nemochonk-nano/NemoChonk-Nano-95B-A7B-Heretic-r3-LoRA.gguf";
        loraAlias = "nemochonk-nano-uncensored";
      };
      nemochonkHereticCfg = evalInfer {
        model = "nemochonk-heretic";
      };
      nemochonkFlashCfg = evalInfer {
        model = "nemochonk-flash";
      };
      inkling2DefaultCfg = evalInfer {
        model = "inkling2-mini";
      };
      museDefaultCfg = evalInfer {
        model = "muse-glimmer-30b";
      };
      museDflash2Cfg = evalInfer {
        model = "muse-glimmer-30b";
        draftMode = "dflash2";
        dflash2Path = "/optane/models/muse-glimmer-30b/dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf";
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
        dsparkGgufPath = "/optane-pool/models/dsv41-1214-dspark/DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.gguf";
      };
      badDsv41TooManySlots = evalInfer {
        model = "dsv41";
        maxSlots = 9;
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
      qwen435bAutoCfg = evalInfer {
        model = "qwen4-35b";
        draftMode = "auto";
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
        dflash2Path = null;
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
      badNemoChonkDraftDfly2 = evalInfer {
        model = "nemochonk-nano";
        draftMode = "dfly2";
      };
      badNemoChonkMtpTooDeep = evalInfer {
        model = "nemochonk-nano";
        draftMode = "mtp";
        mtpDraftLen = 4;
      };
      badMuseDraftMtp = evalInfer {
        model = "muse-glimmer-30b";
        draftMode = "mtp";
      };
      badMuseDflash2NoPath = evalInfer {
        model = "muse-glimmer-30b";
        draftMode = "dflash2";
      };
      badQfnLoraPath = evalInfer {
        model = "qfn";
        loraPath = "/optane/models/nemochonk-nano/NemoChonk-Nano-95B-A7B-Heretic-r3-LoRA.gguf";
      };
      badMuseLoraPath = evalInfer {
        model = "muse-glimmer-30b";
        loraPath = "/optane/models/nemochonk-nano/NemoChonk-Nano-95B-A7B-Heretic-r3-LoRA.gguf";
      };
      badNemoChonkLoraAliasNoPath = evalInfer {
        model = "nemochonk-nano";
        loraAlias = "nemochonk-nano-uncensored";
      };
      badNemoChonkLoraIncludeExperts = evalInfer {
        model = "nemochonk-nano";
        loraPath = "/optane/models/nemochonk-nano/NemoChonk-Nano-95B-A7B-Heretic-r3-LoRA.gguf";
        loraIncludeExperts = true;
      };
      badQfnTrunkQ8 = evalInfer {
        model = "qfn";
        trunkQ8 = true;
      };
      badQfnDsaKvHost = evalInfer {
        model = "qfn";
        dsaKvHost = true;
      };
      badNemoChonkVramCapTooHigh = evalInfer {
        model = "nemochonk-nano";
        vramCapMib = 22000;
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
      qwen435bExecStartPre = lib.concatStringsSep "\n" (
        lib.toList (qwen435bSvc.serviceConfig.ExecStartPre or [ ])
      );
      qwen435bEnv = qwen435bSvc.environment or { };

      qwen435bAutoSvc = qwen435bAutoCfg.config.systemd.services.tiberius-infer;
      qwen435bAutoExec = qwen435bAutoSvc.serviceConfig.ExecStart or "";
      qwen435bAutoEnv = qwen435bAutoSvc.environment or { };

      sq128Svc = sq128Cfg.config.systemd.services.tiberius-infer;
      sq128UnitCfg = sq128Svc.unitConfig or { };
      sq128SvcCfg = sq128Svc.serviceConfig or { };
      sq128After = sq128Svc.after or [ ];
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
      dsv41HybridWantsMounts = lib.toList (dsv41HybridSvc.unitConfig.WantsMountsFor or [ ]);
      dsv41HybridExec = dsv41HybridSvc.serviceConfig.ExecStart or "";
      dsv41HybridExecStartPre = lib.concatStringsSep "\n" (
        lib.toList (dsv41HybridSvc.serviceConfig.ExecStartPre or [ ])
      );
      dsv41HybridEnv = dsv41HybridSvc.environment or { };

      ncNanoSvc = nemochonkDefaultCfg.config.systemd.services.tiberius-infer;
      ncNanoWantsMounts = lib.toList (ncNanoSvc.unitConfig.WantsMountsFor or [ ]);
      ncNanoExec = ncNanoSvc.serviceConfig.ExecStart or "";
      ncNanoExecStartPre = lib.concatStringsSep "\n" (
        lib.toList (ncNanoSvc.serviceConfig.ExecStartPre or [ ])
      );
      ncNanoEnv = ncNanoSvc.environment or { };

      ncHereticSvc = nemochonkHereticCfg.config.systemd.services.tiberius-infer;
      ncHereticWantsMounts = lib.toList (ncHereticSvc.unitConfig.WantsMountsFor or [ ]);
      ncHereticExec = ncHereticSvc.serviceConfig.ExecStart or "";

      ncFlashSvc = nemochonkFlashCfg.config.systemd.services.tiberius-infer;
      ncFlashWantsMounts = lib.toList (ncFlashSvc.unitConfig.WantsMountsFor or [ ]);
      ncFlashExec = ncFlashSvc.serviceConfig.ExecStart or "";
      ncFlashExecStartPre = lib.concatStringsSep "\n" (
        lib.toList (ncFlashSvc.serviceConfig.ExecStartPre or [ ])
      );
      ncFlashEnv = ncFlashSvc.environment or { };

      inkSvc = inkling2DefaultCfg.config.systemd.services.tiberius-infer;
      inkWantsMounts = lib.toList (inkSvc.unitConfig.WantsMountsFor or [ ]);
      inkExec = inkSvc.serviceConfig.ExecStart or "";
      inkExecStartPre = lib.concatStringsSep "\n" (lib.toList (inkSvc.serviceConfig.ExecStartPre or [ ]));

      museSvc = museDefaultCfg.config.systemd.services.tiberius-infer;
      museWantsMounts = lib.toList (museSvc.unitConfig.WantsMountsFor or [ ]);
      museExec = museSvc.serviceConfig.ExecStart or "";
      museEnv = museSvc.environment or { };

      museDf2Svc = museDflash2Cfg.config.systemd.services.tiberius-infer;
      museDf2Exec = museDf2Svc.serviceConfig.ExecStart or "";
      museDf2ExecStartPre = lib.concatStringsSep "\n" (
        lib.toList (museDf2Svc.serviceConfig.ExecStartPre or [ ])
      );
      museDf2Env = museDf2Svc.environment or { };

      pkg = pkgs.tiberius-infer;
      pkgBinaries = pkg.passthru.binaries or [ ];
      ptxAuditSrc = builtins.readFile "${inferRoot}/scripts/ptx_audit.py";
      expectedBinaries = [
        "ti-server"
        "ti-hy4-parity"
        "ti-qwen4-parity"
        "ti-ergo-parity"
        "ti-inkling2-parity"
        "ti-glm53-parity"
        "ti-muse-parity"
        "ti-nemochonk-parity"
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
            || tiberiusInferCfg.model != "nemochonk-nano"
            || tiberiusInferCfg.draftMode != "mtp"
            || tiberiusInferCfg.mtpDraftLen != 3
            || tiberiusInferCfg.trunkQ8 != true
            || tiberiusInferCfg.threads != 11
            || tiberiusInferCfg.maxSlots != 4
            || tiberiusInferCfg.maxContext != 32768
            ||
              tiberiusInferCfg.loraPath
              != "/optane/models/nemochonk-nano/NemoChonk-Nano-95B-A7B-Heretic-r3-LoRA.gguf"
            || tiberiusInferCfg.loraAlias != "nemochonk-nano-uncensored"
            || tiberiusInferCfg.thinkWrapFrac != 0.80
            || tiberiusInferCfg.host != "0.0.0.0"
            || tiberiusInferCfg.port != 8080
          )
          "hosts/tiberius.nix must enable services.tiberius-infer (nemochonk-nano, mtp-3, trunkQ8, 11 threads, 4 slots, 32K ctx, r3 Heretic LoRA alias, direct 0.0.0.0:8080)"
        ++
          lib.optional
            (
              !(lib.hasInfix "--nemochonk-gguf /optane/models/nemochonk-nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf" tiberiusInferExec)
              || !(lib.hasInfix "--model-id nemochonk-nano-95b" tiberiusInferExec)
              || !(lib.hasInfix "--expert-profile /optane-pool/nemochonk-expert-profile.bin" tiberiusInferExec)
              || !(lib.hasInfix "--trunk-q8" tiberiusInferExec)
              || !(lib.hasInfix "--threads 11" tiberiusInferExec)
              || !(lib.hasInfix "--max-slots 4" tiberiusInferExec)
              || !(lib.hasInfix "--max-context 32768" tiberiusInferExec)
              || !(lib.hasInfix "--mtp-draft-len 3" tiberiusInferExec)
              || !(lib.hasInfix "--vram-cap-mib 21504" tiberiusInferExec)
              || !(lib.hasInfix "--lora /optane/models/nemochonk-nano/NemoChonk-Nano-95B-A7B-Heretic-r3-LoRA.gguf" tiberiusInferExec)
              || !(lib.hasInfix "--lora-alias nemochonk-nano-uncensored" tiberiusInferExec)
              || !(lib.hasInfix "--host 0.0.0.0" tiberiusInferExec)
              || !(lib.hasInfix "--port 8080" tiberiusInferExec)
              || !(lib.hasInfix "/optane/models/nemochonk-nano/NemoChonk-Nano-95B-A7B-Heretic-r3-LoRA.gguf" tiberiusInferExecStartPre)
              || !(builtins.elem "/optane" tiberiusInferWantsMounts)
              || !(builtins.elem "/optane-pool" tiberiusInferWantsMounts)
              || (tiberiusInferEnv ? TI_CPU_SPIN_US)
            )
            "hosts/tiberius.nix tiberius-infer ExecStart/mounts/env must wire nemochonk-nano (--trunk-q8, MTP-3, r3 LoRA alias, WantsMountsFor /optane + /optane-pool, native Coop 11+1 spin) on 0.0.0.0:8080"
        ++ lib.optional (
          tiSwitchPkg == null
          || tiSwitchCatalog == null
          || !(builtins.all (p: builtins.elem p tiSwitchPresets) expectedSwitchPresets)
        ) "hosts/tiberius.nix must install ti-switch with all 13 declarative runtime presets"
        ++ lib.optional inferHasLeaseUnit "hosts/tiberius.nix must not instantiate tiberius-infer-lease.service"
        ++ lib.optional (lib.hasInfix "tiberius-infer-lease.service" inferSvcSec) "hosts/tiberius.nix tiberius-infer.service must not reference tiberius-infer-lease.service"
        ++
          lib.optional
            (
              !(lib.hasInfix "tiberius-infer-tune.service" (lineWith "After=" inferUnitSec))
              || !(lib.hasInfix "tiberius-infer-tune.service" (lineWith "Wants=" inferUnitSec))
            )
            "hosts/tiberius.nix tiberius-infer.service must order Wants=/After= tiberius-infer-tune.service when inferTuned is enabled"
        ++ lib.optional (
          !(builtins.any (
            p: (p.pname or "") == "tiberius-infer"
          ) tiberiusCfg.config.environment.systemPackages)
        ) "hosts/tiberius.nix must include pkgs.tiberius-infer in environment.systemPackages"
        ++
          lib.optional
            (
              !(lib.hasInfix "tiberius-infer.service" xidWatchText)
              || !(lib.hasInfix "journalctl" xidWatchText)
              || !(lib.hasInfix "NVRM: Xid" xidWatchText)
              || lib.hasInfix "/bin/dmesg" xidWatchText
            )
            "tiberius-gpu-xid-watch must stop tiberius-infer.service using cursor-tracked journalctl NVRM: Xid"
        ++ lib.optional (
          !(allAssertionsPass sq128Cfg)
        ) "sq128 default preset must pass all NixOS assertions"
        ++ lib.optional (
          sq128Cfg.config.services.tiberius-infer.draftMode != "dfly2"
        ) "sq128 preset must default draftMode to dfly2"
        ++ lib.optional (
          !(builtins.elem "nvidia-persistenced.service" sq128After)
        ) "tiberius-infer.service [Unit] After= must order after nvidia-persistenced.service"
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
              || !(lib.hasInfix "--threads 11" sq128Exec)
              || !(lib.hasInfix "--max-slots 8" sq128Exec)
              || !(lib.hasInfix "--max-kv-tokens 33280" sq128Exec)
              || !(lib.hasInfix "--draft dfly2" sq128Exec)
              || !(lib.hasInfix "--dfly-max-k 5" sq128Exec)
              || !(lib.hasInfix "--dfly-conf 0.40" sq128Exec)
              || !(lib.hasInfix "--vram-experts-mib 15360" sq128Exec)
              || !(lib.hasInfix "--vcache-frac 0.94" sq128Exec)
              || !(lib.hasInfix "--vcache-decay 0.985" sq128Exec)
              || !(lib.hasInfix "--vcache-max-swaps 1" sq128Exec)
              || !(lib.hasInfix "--prefill-cpu-frac 0.75" sq128Exec)
              || lib.hasInfix "--dsa-kv-host" sq128Exec
              || !(lib.hasInfix "--host 127.0.0.1" sq128Exec)
            )
            "sq128 dfly2 ExecStart must wire Wave-10 SQ-128 dfly2 flags (11T, 8 slots, 15360 MiB VRAM, vcache 0.94/0.985/1, prefill 0.75, dfly2 k=5 conf=0.40, loopback)"
        ++ lib.optional (
          !(allAssertionsPass sq128OffCfg)
        ) "sq128 off + dsaKvHost preset must pass all NixOS assertions"
        ++
          lib.optional
            (
              !(lib.hasInfix "Hy4-Flash-SQ-128.strata" sq128OffExec)
              || !(lib.hasInfix "hy4-expert-profile.bin" sq128OffExec)
              || !(lib.hasInfix "--threads 11" sq128OffExec)
              || !(lib.hasInfix "--max-slots 8" sq128OffExec)
              || !(lib.hasInfix "--dsa-kv-host" sq128OffExec)
              || !(lib.hasInfix "--prefill-cpu-frac 0.75" sq128OffExec)
              || !(lib.hasInfix "--vram-experts-mib 15360" sq128OffExec)
              || !(lib.hasInfix "--vcache-frac 0.94" sq128OffExec)
              || !(lib.hasInfix "--vcache-decay 0.985" sq128OffExec)
              || !(lib.hasInfix "--vcache-max-swaps 1" sq128OffExec)
              || !(lib.hasInfix "--draft off" sq128OffExec)
              || lib.hasInfix "--dfly-max-k" sq128OffExec
            )
            "sq128 off preset must wire Wave-10 SQ-128 off flags (15360 MiB VRAM, vcache 0.94/0.985/1, --max-slots 8, --dsa-kv-host, --draft off)"
        ++ lib.optional (
          (sq128Env.TI_CPU_SPIN_US or "") != "10000"
        ) "Hy4 preset environment must set TI_CPU_SPIN_US=10000"
        ++ lib.optional (!(allAssertionsPass sq96OffCfg)) "sq96 off preset must pass all NixOS assertions"
        ++
          lib.optional
            (
              !(lib.hasInfix "Hy4-Flash-SQ-96.strata" sq96OffExec)
              || !(lib.hasInfix "hy4-sq96-expert-profile.bin" sq96OffExec)
              || !(lib.hasInfix "--threads 11" sq96OffExec)
              || !(lib.hasInfix "--max-slots 8" sq96OffExec)
              || !(lib.hasInfix "--prefill-cpu-frac 0.68" sq96OffExec)
              || !(lib.hasInfix "--vram-experts-mib 15360" sq96OffExec)
              || !(lib.hasInfix "--vcache-frac 0.95" sq96OffExec)
              || !(lib.hasInfix "--vcache-decay 0.985" sq96OffExec)
              || !(lib.hasInfix "--vcache-max-swaps 1" sq96OffExec)
              || !(lib.hasInfix "--draft off" sq96OffExec)
              || lib.hasInfix "--dfly-max-k" sq96OffExec
            )
            "sq96 off preset must wire Wave-10 SQ-96 off flags (0.68 prefill, 15360 MiB VRAM, vcache 0.95/0.985/1, --draft off)"
        ++ lib.optional (
          !(allAssertionsPass sq96Dfly2Cfg)
        ) "sq96 dfly2 preset must pass all NixOS assertions"
        ++
          lib.optional
            (
              !(lib.hasInfix "Hy4-Flash-SQ-96.strata" sq96Dfly2Exec)
              || !(lib.hasInfix "hy4-sq96-expert-profile.bin" sq96Dfly2Exec)
              || !(lib.hasInfix "--threads 11" sq96Dfly2Exec)
              || !(lib.hasInfix "--prefill-cpu-frac 0.68" sq96Dfly2Exec)
              || !(lib.hasInfix "--vram-experts-mib 15360" sq96Dfly2Exec)
              || !(lib.hasInfix "--vcache-frac 0.95" sq96Dfly2Exec)
              || !(lib.hasInfix "--vcache-decay 0.985" sq96Dfly2Exec)
              || !(lib.hasInfix "--vcache-max-swaps 1" sq96Dfly2Exec)
              || !(lib.hasInfix "--draft dfly2" sq96Dfly2Exec)
              || !(lib.hasInfix "--dfly-max-k 5" sq96Dfly2Exec)
              || !(lib.hasInfix "--dfly-conf 0.40" sq96Dfly2Exec)
            )
            "sq96 dfly2 preset must wire Wave-10 SQ-96 dfly2 flags (0.68 prefill, 15360 MiB VRAM, vcache 0.95/0.985/1, dfly2 k=5 conf=0.40)"
        ++ lib.optional (
          !(allAssertionsPass dsv41DefaultCfg)
        ) "dsv41 default preset must pass all NixOS assertions"
        ++ lib.optional (
          dsv41DefaultCfg.config.services.tiberius-infer.draftMode != "off"
        ) "dsv41 preset must default draftMode to off (not dfly2)"
        ++ lib.optional (
          dsv41WantsMounts != [ "/optane-pool" ]
        ) "dsv41 default 1214 FSDAX preset [Unit] WantsMountsFor= must be [/optane-pool]"
        ++ lib.optional (
          (dsv41Env.TI_DSV41_THREADS or "") != "8"
          || (dsv41Env.TI_DSV41_CPU_THREADS or "") != "8"
          || (dsv41Env.TI_DSV41_SPEC_MODE or "") != "off"
          || (dsv41Env.TI_DSV41_BACKING_STORAGE or "") != "dax"
          || (dsv41Env.TI_DSV41_R4_DAX_CAP_MIB or "") != "122880"
          || (dsv41Env.TI_DSV41_R4_PREWARM_MIB or "") != "122880"
          || (dsv41Env.TI_DSV41_R4_PREWARM_MS or "") != "60000"
          || (dsv41Env.TI_DSV41_VRAM_CAP_MIB or "") != "21150"
          || (dsv41Env.TI_DSV41_VCACHE_R4_DMA or "") != "1"
          || (dsv41Env.TI_DSV41_VCACHE_PIN_HOT_FRAC or "") != "0.0"
          || (dsv41Env.TI_DSV41_PREFILL_HOT_PROMOTE or "") != "1"
          || (dsv41Env ? TI_CPU_SPIN_US)
        ) "dsv41 off preset must wire 1214 FSDAX D8/D9b P1_PIN00 env and omit hardcoded TI_CPU_SPIN_US"
        ++ lib.optional (
          !(lib.hasInfix "--gguf /optane-pool/models/dsv41-1214-iq2xxs/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00007.gguf" dsv41Exec)
          || !(lib.hasInfix "--model-id deepseek-v4.1-flash" dsv41Exec)
          || !(lib.hasInfix "--expert-profile /optane-pool/dsv41-1214-iq2xxs-expert-profile.bin" dsv41Exec)
          || !(lib.hasInfix "--max-slots 4" dsv41Exec)
          || !(lib.hasInfix "--prefill-chunk 4096" dsv41Exec)
          || !(lib.hasInfix "--prefill-pcie-frac 0.40" dsv41Exec)
          || lib.hasInfix "--strata" dsv41Exec
        ) "dsv41 ExecStart must pass 1214 FSDAX GGUF flags without Hy4 --strata arguments"
        ++ lib.optional (
          !(allAssertionsPass dsv41HybridCfg)
        ) "dsv41 hybrid + LoRA preset must pass all NixOS assertions"
        ++
          lib.optional
            (
              !(builtins.elem "/optane-pool" dsv41HybridWantsMounts)
              || !(builtins.elem "/data" dsv41HybridWantsMounts)
              || (dsv41HybridEnv.TI_DSV41_SPEC_MODE or "") != "hybrid"
              || (dsv41HybridEnv.TI_DSV41_BACKING_STORAGE or "") != "dax"
              || (dsv41HybridEnv.TI_DSV41_R4_PREWARM_MIB or "") != "122880"
              || (dsv41HybridEnv.TI_DSV41_R4_DSPARK_RESERVE_MIB or "") != "4096"
              || (dsv41HybridEnv.TI_DSV41_DSPARK_PROFILE or "") != "1"
              ||
                (dsv41HybridEnv.TI_DSV41_DSPARK_GGUF or "")
                != "/optane-pool/models/dsv41-1214-dspark/DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.gguf"
              || !(lib.hasInfix "--lora /data/models/dsv41-1214-lora/DeepSeek-V4.1-Flash-1214-Uncensored-LoRA.gguf" dsv41HybridExec)
              || !(lib.hasInfix "--lora-alias deepseek-v4.1-flash-uncensored" dsv41HybridExec)
              || !(lib.hasInfix "--lora-include-experts" dsv41HybridExec)
              || !(lib.hasInfix "DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.gguf" dsv41HybridExecStartPre)
              || !(lib.hasInfix "DeepSeek-V4.1-Flash-1214-Uncensored-LoRA.gguf" dsv41HybridExecStartPre)
            )
            "dsv41 hybrid + LoRA preset must export D8/D9b + DSpark env, wire --lora/--lora-alias/--lora-include-experts, check files in ExecStartPre, and mount /optane-pool + /data"
        ++ lib.optional (
          !(allAssertionsPass nemochonkDefaultCfg)
        ) "nemochonk-nano preset with LoRA must pass all NixOS assertions"
        ++
          lib.optional
            (
              !(builtins.elem "/optane" ncNanoWantsMounts)
              || !(builtins.elem "/optane-pool" ncNanoWantsMounts)
              || (ncNanoEnv ? TI_CPU_SPIN_US)
              || !(lib.hasInfix "--nemochonk-gguf /optane/models/nemochonk-nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf" ncNanoExec)
              || !(lib.hasInfix "--model-id nemochonk-nano-95b" ncNanoExec)
              || !(lib.hasInfix "--expert-profile /optane-pool/nemochonk-expert-profile.bin" ncNanoExec)
              || !(lib.hasInfix "--trunk-q8" ncNanoExec)
              || !(lib.hasInfix "--layer-major-prefill" ncNanoExec)
              || !(lib.hasInfix "--threads 11" ncNanoExec)
              || !(lib.hasInfix "--max-slots 4" ncNanoExec)
              || !(lib.hasInfix "--max-context 32768" ncNanoExec)
              || !(lib.hasInfix "--mtp-draft-len 3" ncNanoExec)
              || !(lib.hasInfix "--vram-cap-mib 21504" ncNanoExec)
              || !(lib.hasInfix "--lora /optane/models/nemochonk-nano/NemoChonk-Nano-95B-A7B-Heretic-r3-LoRA.gguf" ncNanoExec)
              || !(lib.hasInfix "--lora-alias nemochonk-nano-uncensored" ncNanoExec)
              || !(lib.hasInfix "NemoChonk-Nano-95B-A7B-Heretic-r3-LoRA.gguf" ncNanoExecStartPre)
            )
            "nemochonk-nano preset must wire MXFP4 GGUF, profile, --trunk-q8, MTP-3, r3 LoRA alias, WantsMountsFor /optane + /optane-pool, and omit TI_CPU_SPIN_US"
        ++ lib.optional (
          !(allAssertionsPass nemochonkHereticCfg)
        ) "nemochonk-heretic preset must pass all NixOS assertions"
        ++
          lib.optional
            (
              !(builtins.elem "/data" ncHereticWantsMounts)
              || !(builtins.elem "/optane-pool" ncHereticWantsMounts)
              || !(lib.hasInfix "--nemochonk-gguf /data/models/nemochonk-nano-heretic/NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE-00001-of-00002.gguf" ncHereticExec)
              || !(lib.hasInfix "--model-id nemochonk-nano-95b-heretic" ncHereticExec)
              || !(lib.hasInfix "--trunk-q8" ncHereticExec)
              || !(lib.hasInfix "--layer-major-prefill" ncHereticExec)
              || lib.hasInfix "--lora" ncHereticExec
            )
            "nemochonk-heretic preset must wire full Heretic GGUF, WantsMountsFor /data + /optane-pool, --trunk-q8, and omit --lora"
        ++
          lib.optional
            (
              !(allAssertionsPass nemochonkFlashCfg)
              || ncFlashWantsMounts != [ "/optane-pool" ]
              || (ncFlashEnv.TI_NEMOCHONK_ZONE_A_CAP_MIB or "") != "121856"
              || (ncFlashEnv.TI_NEMOCHONK_ZONE_A_RESERVE_MIB or "") != "8192"
              || !(lib.hasInfix "--nemochonk-gguf /optane-pool/models/nemochonk-flash-422b/NemoChonk-Flash-422B-A24B-Preview-MXFP4_MOE-00001-of-00007.gguf" ncFlashExec)
              || !(lib.hasInfix "--expert-profile /optane-pool/nemochonk-flash-expert-profile.bin" ncFlashExec)
              || !(lib.hasInfix "--model-id nemochonk-flash-422b" ncFlashExec)
              || !(lib.hasInfix "--mtp-draft-len 3" ncFlashExec)
              || !(lib.hasInfix "--trunk-q4k" ncFlashExec)
              || lib.hasInfix "--trunk-q8" ncFlashExec
              || !(lib.hasInfix "--layer-major-prefill" ncFlashExec)
              || !(lib.hasInfix "--arena-excl" ncFlashExec)
              || !(lib.hasInfix "--cache-prior auto" ncFlashExec)
              || !(lib.hasInfix "nemochonk-flash-expert-profile.bin" ncFlashExecStartPre)
            )
            "nemochonk-flash preset must wire Flash-422B MXFP4_MOE GGUF, calibrated profile, WantsMountsFor=/optane-pool, TI_NEMOCHONK_ZONE_A_CAP_MIB=121856, TI_NEMOCHONK_ZONE_A_RESERVE_MIB=8192, --trunk-q4k, --layer-major-prefill, --arena-excl, --cache-prior auto, and --mtp-draft-len 3"
        ++
          lib.optional
            (
              !(allAssertionsPass inkling2DefaultCfg)
              || inkWantsMounts != [ "/optane-pool" ]
              || !(lib.hasInfix "--inkling2-gguf /optane-pool/models/inkling2-mini/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf" inkExec)
              || !(lib.hasInfix "--inkling2-dspark-gguf /optane-pool/models/inkling2-mini/dspark-Inkling-2-Mini-Q8_0.gguf" inkExec)
              || !(lib.hasInfix "--model-id inkling-2-mini" inkExec)
              || !(lib.hasInfix "--vram-cap-mib 21000" inkExec)
              || !(lib.hasInfix "dspark-Inkling-2-Mini-Q8_0.gguf" inkExecStartPre)
            )
            "inkling2-mini default preset must wire /optane-pool GGUF + DSpark, WantsMountsFor=/optane-pool, --model-id inkling-2-mini, and ExecStartPre check"
        ++ lib.optional (
          !(allAssertionsPass museDefaultCfg)
        ) "muse-glimmer-30b default preset must pass all NixOS assertions"
        ++
          lib.optional
            (
              museWantsMounts != [ "/optane" ]
              || (museEnv.TI_MUSE_CUDA_GRAPHS or "") != "1"
              || (museEnv ? TI_MUSE_ADAPTIVE_DFLASH2)
              || (museEnv ? TI_CPU_SPIN_US)
              || !(lib.hasInfix "--muse-gguf /optane/models/muse-glimmer-30b/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf" museExec)
              || !(lib.hasInfix "--model-id muse-glimmer-30b" museExec)
              || !(lib.hasInfix "--threads 11" museExec)
              || !(lib.hasInfix "--max-slots 4" museExec)
              || !(lib.hasInfix "--max-context 65536" museExec)
              || !(lib.hasInfix "--vram-cap-mib 21000" museExec)
              || lib.hasInfix "--dflash2-gguf" museExec
            )
            "muse-glimmer-30b default preset must wire /optane GGUF, 65536 maxContext, 4 slots, CUDA graphs, and omit DFlash-2"
        ++ lib.optional (
          !(allAssertionsPass museDflash2Cfg)
        ) "muse-glimmer-30b dflash2 preset must pass all NixOS assertions"
        ++
          lib.optional
            (
              (museDf2Env.TI_MUSE_CUDA_GRAPHS or "") != "1"
              || (museDf2Env.TI_MUSE_ADAPTIVE_DFLASH2 or "") != "1"
              || !(lib.hasInfix "--dflash2-gguf /optane/models/muse-glimmer-30b/dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf" museDf2Exec)
              || !(lib.hasInfix "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf" museDf2ExecStartPre)
            )
            "muse-glimmer-30b dflash2 preset must wire --dflash2-gguf, TI_MUSE_ADAPTIVE_DFLASH2=1, and ExecStartPre check"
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
          !(hasFailedAssertion "maxSlots" badDsv41TooManySlots)
        ) "dsv41 with maxSlots > 8 must fail NixOS assertions"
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
              (qfnEnv.TI_CPU_SPIN_US or "") != "2500"
              || (qfnEnv.TI_QWEN4_SPEC_MODE or "") != "auto"
              || (qfnEnv.TI_QWEN4_CPU_R4 or "") != "1"
              || (qfnEnv.TI_QWEN4_R4_EAGER or "") != "1"
              || (qfnEnv.TI_QWEN4_CPU_WARM or "") != "1"
              || (qfnEnv.TI_QWEN4_OPT_GPU_SOA or "") != "1"
              || (qfnEnv.TI_QWEN4_PREFILL_SPARSE_CPU or "") != "1"
              || (qfnEnv.TI_QWEN4_DFLASH2_ASYNC_INGEST or "") != "1"
              || (qfnEnv.TI_QWEN4_PREFILL_ASYNC_PROMOTE or "") != "1"
              || (qfnEnv ? TI_QWEN4_VCACHE_MAX_SWAPS)
              || (qfnEnv ? TI_QWEN4_EXPERT_PROFILE_RO)
            )
            "qfn default preset must export TI_CPU_SPIN_US=2500 and TI_QWEN4_* flags while avoiding hardcoded VCACHE_MAX_SWAPS or EXPERT_PROFILE_RO"
        ++
          lib.optional
            (
              !(lib.hasInfix "--gguf /optane-pool/models/qwen38-gsq-rco/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" qfnExec)
              || !(lib.hasInfix "--model-id qwen3.8-flash-next" qfnExec)
              || !(lib.hasInfix "--expert-profile /optane-pool/qfn-expert-profile.bin" qfnExec)
              || !(lib.hasInfix "--max-context 262144" qfnExec)
              || !(lib.hasInfix "--kv-quant int8" qfnExec)
              || !(lib.hasInfix "--kv-grow" qfnExec)
              || !(lib.hasInfix "--no-hc-q8" qfnExec)
              || lib.hasInfix " --hc-q8 " qfnExec
              || !(lib.hasInfix "--prefill-chunk 16384" qfnExec)
              || !(lib.hasInfix "--prefill-pcie-frac 0.75" qfnExec)
              || !(lib.hasInfix "--decode-pcie-auto" qfnExec)
              || !(lib.hasInfix "--think-wrap-frac 0.8" qfnExec)
              || lib.hasInfix "--qsa-kv-host" qfnExec
              || lib.hasInfix "--kv-rot" qfnExec
              || lib.hasInfix "--dflash2" qfnExec
              || lib.hasInfix "--strata" qfnExec
            )
            "qfn default ExecStart must wire QFN GGUF, profile, 262K ctx, int8 KV, --kv-grow, explicit --no-hc-q8, --decode-pcie-auto, and omit disabled optional flags"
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
              || lib.hasInfix "--no-hc-q8" qfn1mExec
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
              qwen435bDefaultCfg.config.services.tiberius-infer.draftMode != "dflash2"
              || qwen435bDefaultCfg.config.services.tiberius-infer.maxContext != 1048576
              || qwen435bDefaultCfg.config.services.tiberius-infer.dflash2MaxK != 7
              || qwen435bWantsMounts != [ "/optane-pool" ]
              || (qwen435bEnv.TI_QWEN4_SPEC_MODE or "") != "dflash2"
              || (qwen435bEnv.TI_QWEN4_OPT_GPU_SOA or "") != "1"
              || (qwen435bEnv ? TI_QWEN4_CPU_R4)
              || !(lib.hasInfix "--gguf /optane-pool/models/qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_S.gguf" qwen435bExec)
              || lib.hasInfix "/dev/shm" qwen435bExec
              || !(lib.hasInfix "--model-id qwen4-35b-a3b" qwen435bExec)
              || !(lib.hasInfix "--max-context 1048576" qwen435bExec)
              || !(lib.hasInfix "--kv-quant int8" qwen435bExec)
              || !(lib.hasInfix "--kv-grow" qwen435bExec)
              || !(lib.hasInfix "--no-hc-q8" qwen435bExec)
              || !(lib.hasInfix "--dflash2 /optane-pool/dflash2/qwen4-35b-a3b-dflash2.q4_0-selq4.pack" qwen435bExec)
              || !(lib.hasInfix "--dflash2-max-k 7" qwen435bExec)
              || !(lib.hasInfix "--prefill-chunk 16384" qwen435bExec)
              || !(lib.hasInfix "--think-wrap-frac 0.8" qwen435bExec)
              || !(lib.hasInfix "/optane-pool/dflash2/qwen4-35b-a3b-dflash2.q4_0-selq4.pack" qwen435bExecStartPre)
              || lib.hasInfix "--expert-profile" qwen435bExec
              || lib.hasInfix "--prefill-pcie-frac" qwen435bExec
            )
            "qwen4-35b default preset must wire /optane-pool GGUF (never /dev/shm), WantsMountsFor=/optane-pool, --dflash2 --dflash2-max-k 7, 1M maxContext, int8 KV, --kv-grow, --no-hc-q8, and omit QFN-only CPU R4/profile flags"
        ++ lib.optional (
          !(allAssertionsPass qwen435bAutoCfg)
          || (qwen435bAutoEnv.TI_QWEN4_SPEC_MODE or "") != "auto"
          || lib.hasInfix "--dflash2" qwen435bAutoExec
        ) "qwen4-35b auto preset must omit --dflash2 when draftMode = auto"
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
        ++ lib.optional (
          !(hasFailedAssertion "nemochonk-nano" badNemoChonkDraftDfly2)
        ) "nemochonk-nano with draftMode = \"dfly2\" must fail NixOS assertions"
        ++ lib.optional (
          !(hasFailedAssertion "mtpDraftLen" badNemoChonkMtpTooDeep)
        ) "nemochonk-nano with mtpDraftLen = 4 must fail NixOS assertions (max 3)"
        ++ lib.optional (
          !(hasFailedAssertion "muse-glimmer-30b" badMuseDraftMtp)
        ) "muse-glimmer-30b with draftMode = \"mtp\" must fail NixOS assertions"
        ++ lib.optional (
          !(hasFailedAssertion "dflash2Path" badMuseDflash2NoPath)
        ) "muse-glimmer-30b with draftMode = \"dflash2\" and null dflash2Path must fail NixOS assertions"
        ++ lib.optional (
          !(hasFailedAssertion "loraPath" badQfnLoraPath)
        ) "qfn with loraPath must fail NixOS assertions"
        ++ lib.optional (
          !(hasFailedAssertion "loraPath" badMuseLoraPath)
        ) "muse-glimmer-30b with loraPath must fail NixOS assertions"
        ++ lib.optional (
          !(hasFailedAssertion "loraAlias" badNemoChonkLoraAliasNoPath)
        ) "nemochonk-nano with loraAlias and null loraPath must fail NixOS assertions"
        ++ lib.optional (
          !(hasFailedAssertion "loraIncludeExperts" badNemoChonkLoraIncludeExperts)
        ) "nemochonk-nano with loraIncludeExperts must fail NixOS assertions"
        ++ lib.optional (
          !(hasFailedAssertion "trunkQ8" badQfnTrunkQ8)
        ) "qfn with trunkQ8 = true must fail NixOS assertions"
        ++ lib.optional (
          !(hasFailedAssertion "dsaKvHost" badQfnDsaKvHost)
        ) "qfn with dsaKvHost = true must fail NixOS assertions"
        ++ lib.optional (
          !(hasFailedAssertion "vramCapMib" badNemoChonkVramCapTooHigh)
        ) "nemochonk-nano with vramCapMib > 21504 must fail NixOS assertions"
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
              || !(lib.hasInfix "find crates -type f -name '*.cu'" (pkg.buildPhase or ""))
              || !(lib.hasInfix "-arch=sm_75" (pkg.buildPhase or ""))
              || !(lib.hasInfix ''ptx="ptx_out/$base.ptx"'' (pkg.buildPhase or ""))
            )
            "pkgs.tiberius-infer buildPhase must pin cascadelake without avx512vbmi/avx512vbmi2 and compile all sm_75 *.cu kernels into ptx_out/*.ptx"
        ++
          lib.optional
            (
              !(lib.hasInfix "export TI_SIM_STRESS=1" (pkg.checkPhase or ""))
              || !(lib.hasInfix "export TI_SIM_SEEDS=128" (pkg.checkPhase or ""))
              || !(lib.hasInfix "cargo test --release -p ti-sim --offline --locked" (pkg.checkPhase or ""))
              || !(lib.hasInfix "ptx_audit.py --audit-vbmi" (pkg.checkPhase or ""))
              || !(lib.hasInfix "target/release/ti-server" (pkg.checkPhase or ""))
              || !(lib.hasInfix "target/release/ti-qwen4-parity" (pkg.checkPhase or ""))
              || !(lib.hasInfix "target/release/ti-ergo-parity" (pkg.checkPhase or ""))
              || !(lib.hasInfix "target/release/ti-inkling2-parity" (pkg.checkPhase or ""))
              || !(lib.hasInfix "target/release/ti-glm53-parity" (pkg.checkPhase or ""))
              || !(lib.hasInfix "target/release/ti-muse-parity" (pkg.checkPhase or ""))
              || !(lib.hasInfix "target/release/ti-nemochonk-parity" (pkg.checkPhase or ""))
              || !(lib.hasInfix "target/release/ti-roofline" (pkg.checkPhase or ""))
              || !(lib.hasInfix "target/release/ti-sim" (pkg.checkPhase or ""))
              || !(lib.hasInfix "ptx_audit.py --audit-ptx" (pkg.checkPhase or ""))
              || !(lib.hasInfix "ptx_out/*.ptx" (pkg.checkPhase or ""))
              || !(builtins.all (op: lib.hasInfix op ptxAuditSrc) [
                "\"vpermb\""
                "\"vpermi2b\""
                "\"vpermt2b\""
                "\"vpmultishiftqb\""
                "\"vpcompressb\""
                "\"vpexpandb\""
                "\"vpcompressw\""
                "\"vpexpandw\""
                "\"vpshld\""
                "\"vpshrd\""
                "m16n8k16"
                "m16n8k32"
                "cp\\.async"
                "\\.bf16"
                "\\.tf32"
                "wgmma\\."
                "SMEM_CAP_BYTES = 17_920"
              ])
            )
            "pkgs.tiberius-infer checkPhase must run the 128-seed TI_SIM_STRESS ti-sim suite, the scripts/ptx_audit.py VBMI audit over all release binaries (incl. ti-server, ti-qwen4-parity, ti-ergo-parity, ti-inkling2-parity, ti-glm53-parity, ti-muse-parity, ti-nemochonk-parity, ti-roofline, ti-sim), and the scripts/ptx_audit.py sm_75 PTX/SMEM audit over every ptx_out/*.ptx, with ptx_audit.py banning all 10 VBMI opcodes, sm_80+ PTX, and >17920 B SMEM"
        ++
          lib.optional (!(builtins.all (b: builtins.elem b pkgBinaries) expectedBinaries))
            "pkgs.tiberius-infer passthru.binaries must include all 19 workspace binaries including ti-muse-parity, ti-nemochonk-parity, ti-qwen4-parity, and ti-sim";
    in
    if failures == [ ] then
      pkgs.runCommand "tiberius-infer-module-eval" { } ''
        xid_watch=${lib.escapeShellArg xidWatchExec}
        if [ -z "$xid_watch" ] || [ ! -f "$xid_watch" ]; then
          echo "missing tiberius-gpu-xid-watch script" >&2
          exit 1
        fi
        grep -qE 'systemctl stop .*tiberius-infer\.service' "$xid_watch"
        grep -qF 'NVRM: Xid' "$xid_watch"

        ti_switch=${lib.escapeShellArg "${tiSwitchPkg}/bin/ti-switch"}
        catalog=${lib.escapeShellArg "${tiSwitchCatalog}"}
        if [ ! -x "$ti_switch" ]; then
          echo "missing executable ti-switch wrapper" >&2
          exit 1
        fi
        for preset in ${lib.concatStringsSep " " expectedSwitchPresets}; do
          test -f "$catalog/$preset.conf"
          test -x "$catalog/$preset.check"
          grep -qFx 'Environment=' "$catalog/$preset.conf"
          grep -qFx 'ExecStartPre=' "$catalog/$preset.conf"
          grep -qFx 'ExecStart=' "$catalog/$preset.conf"
        done
        grep -qF -- '--layer-major-prefill' "$catalog/nemochonk-nano.conf"
        grep -qF -- '--trunk-q4k' "$catalog/nemochonk-flash.conf"
        grep -qF -- '--arena-excl' "$catalog/nemochonk-flash.conf"
        grep -qF -- '--cache-prior auto' "$catalog/nemochonk-flash.conf"
        grep -qF -- 'TI_NEMOCHONK_ZONE_A_CAP_MIB=121856' "$catalog/nemochonk-flash.conf"
        grep -qF -- 'TI_NEMOCHONK_ZONE_A_RESERVE_MIB=8192' "$catalog/nemochonk-flash.conf"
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
        echo "missing required tiberius-infer swarm operational file: $path" >&2
        missing=1
      fi
    done

    if [ "$missing" -ne 0 ]; then
      exit 1
    fi

    if [ ! -x scripts/verify.sh ]; then
      echo "tiberius-infer scripts/verify.sh must be executable" >&2
      exit 1
    fi

    ${pkgs.python3}/bin/python3 scripts/tiger_check.py --self-test
    ${pkgs.python3}/bin/python3 scripts/tiger_check.py
    ${pkgs.python3}/bin/python3 scripts/frontier.py --self-test
    ${pkgs.python3}/bin/python3 scripts/frontier.py check
    ${pkgs.python3}/bin/python3 scripts/frontier.py render --check

    grep -qF 'verify-infer' ${justfilePath}

    touch "$out"
  '';
}
// lib.optionalAttrs (tiberius != null) {
  tiberius-infer-module-eval = mkModuleCheck tiberius;
}
