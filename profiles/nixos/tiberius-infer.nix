{
  config,
  lib,
  pkgs,
  ...
}:

# tiberius-infer (Hy4-Flash, DeepSeek-V4.1-Flash, Qwen3.8-Flash-Next, and Qwen4-35B-A3B)
# systemd service module. Disabled by default; intended for explicit operator
# switchover on tiberius (conflicts bidirectionally with tiberius-strata and
# fallback engines so only one holds GPU VRAM).
let
  cfg = config.services.tiberius-infer;
  absPathPattern = "^/[^[:space:]]+$";

  hy4DraftModes = [
    "off"
    "dfly2"
  ];

  dsv41DraftModes = [
    "off"
    "suffix"
    "dspark"
    "hybrid"
  ];

  qfnDraftModes = [
    "off"
    "auto"
    "suffix"
    "dflash2"
  ];

  qwen435bDraftModes = [
    "off"
    "auto"
    "mtp"
    "suffix"
    "dflash2"
  ];

  modelSpecs = {
    sq128 = {
      strataPath = "/optane-pool/models/hy4-flash/Hy4-Flash-SQ-128.strata";
      profilePath = "/optane-pool/hy4-expert-profile.bin";
      prefillCpuFrac = "0.75";
      vcacheDecay = "0.985";
      draftPresets = {
        off = {
          vramExpertsMib = "14592";
          vcacheFrac = "0.74";
          vcacheMaxSwaps = "2";
          extraDraftArgs = [
            "--draft"
            "off"
          ];
        };
        dfly2 = {
          vramExpertsMib = "14336";
          vcacheFrac = "0.74";
          vcacheMaxSwaps = "2";
          extraDraftArgs = [
            "--draft"
            "dfly2"
            "--dfly-max-k"
            "3"
            "--dfly-conf"
            "0.40"
          ];
        };
      };
    };
    sq96 = {
      strataPath = "/optane-pool/models/hy4-flash/Hy4-Flash-SQ-96.strata";
      profilePath = "/optane-pool/hy4-sq96-expert-profile.bin";
      prefillCpuFrac = "0.75";
      vcacheDecay = "0.985";
      draftPresets = {
        off = {
          vramExpertsMib = "14592";
          vcacheFrac = "0.80";
          vcacheMaxSwaps = "2";
          extraDraftArgs = [
            "--draft"
            "off"
          ];
        };
        dfly2 = {
          vramExpertsMib = "14336";
          vcacheFrac = "0.80";
          vcacheMaxSwaps = "2";
          extraDraftArgs = [
            "--draft"
            "dfly2"
            "--dfly-max-k"
            "3"
            "--dfly-conf"
            "0.40"
          ];
        };
      };
    };
  };

  dsv41Spec = {
    ggufPath = "/data/models/dsv41-iq2xxs/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf";
    profilePath = "/optane-pool/dsv41-expert-profile.bin";
    prefillPcieFrac = "0.40";
    offEnv = {
      TI_DSV41_R4_PREWARM_MIB = "4096";
      TI_DSV41_R4_PREWARM_MS = "1500";
    };
  };

  qwen4Specs = {
    qfn = {
      ggufPath = "/optane-pool/models/qwen38-gsq-rco/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf";
      profilePath = "/optane-pool/qfn-expert-profile.bin";
      modelId = "qwen3.8-flash-next";
      prefillPcieFrac = "0.75";
      env = {
        TI_QWEN4_CPU_R4 = "1";
        TI_QWEN4_R4_EAGER = "1";
        TI_QWEN4_CPU_WARM = "1";
        TI_QWEN4_OPT_GPU_SOA = "1";
      };
    };
    qwen4-35b = {
      ggufPath = "/dev/shm/qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf";
      profilePath = null;
      modelId = "qwen4-35b-a3b";
      prefillPcieFrac = null;
      env = {
        TI_QWEN4_OPT_GPU_SOA = "1";
      };
    };
  };

  leaseProxy = ../../pkgs/strata-lease-proxy.py;

  isDsv41 = cfg.model == "dsv41";
  isQfn = cfg.model == "qfn";
  isQwen435b = cfg.model == "qwen4-35b";
  isQwen4 = isQfn || isQwen435b;
  isHy4 = !isDsv41 && !isQwen4;

  selectedModel = modelSpecs.${if isHy4 then cfg.model else "sq128"};
  selectedDraft =
    selectedModel.draftPresets.${
      if builtins.hasAttr cfg.draftMode selectedModel.draftPresets then cfg.draftMode else "off"
    };
  selectedQwen4 = qwen4Specs.${if isQwen4 then cfg.model else "qfn"};
  qwen4GgufPath = if cfg.ggufPath != null then cfg.ggufPath else selectedQwen4.ggufPath;
  qwen4ProfilePath =
    if cfg.expertProfilePath != null then cfg.expertProfilePath else selectedQwen4.profilePath;
  qwen4MtpDraftLen = if cfg.draftMode == "off" then 0 else cfg.mtpDraftLen;
  usesDspark =
    isDsv41
    && builtins.elem cfg.draftMode [
      "dspark"
      "hybrid"
    ];
  qwen4Mounts = lib.unique (
    lib.optional (
      lib.hasPrefix "/optane-pool/" qwen4GgufPath
      || (qwen4ProfilePath != null && lib.hasPrefix "/optane-pool/" qwen4ProfilePath)
      || (cfg.dflash2Path != null && lib.hasPrefix "/optane-pool/" cfg.dflash2Path)
    ) "/optane-pool"
    ++ lib.optional (
      lib.hasPrefix "/data/" qwen4GgufPath
      || (qwen4ProfilePath != null && lib.hasPrefix "/data/" qwen4ProfilePath)
      || (cfg.dflash2Path != null && lib.hasPrefix "/data/" cfg.dflash2Path)
    ) "/data"
  );
in
{
  options.services.tiberius-infer = {
    enable = lib.mkEnableOption "tiberius-infer Hy4-Flash / DeepSeek-V4.1-Flash / Qwen4 inference service";

    package = lib.mkPackageOption pkgs "tiberius-infer" { };

    model = lib.mkOption {
      type = lib.types.enum [
        "sq128"
        "sq96"
        "dsv41"
        "qfn"
        "qwen4-35b"
      ];
      default = "sq128";
      description = "Model preset: Hy4-Flash (`sq128`, `sq96`), DeepSeek-V4.1-Flash GGUF (`dsv41`), Qwen3.8-Flash-Next (`qfn`), or Qwen4-35B-A3B (`qwen4-35b`).";
    };

    draftMode = lib.mkOption {
      type = lib.types.enum [
        "off"
        "dfly2"
        "suffix"
        "dspark"
        "hybrid"
        "auto"
        "mtp"
        "dflash2"
      ];
      default =
        if cfg.model == "dsv41" then
          "off"
        else if cfg.model == "qfn" || cfg.model == "qwen4-35b" then
          "auto"
        else
          "dfly2";
      defaultText = lib.literalExpression ''if config.services.tiberius-infer.model == "dsv41" then "off" else if config.services.tiberius-infer.model == "qfn" || config.services.tiberius-infer.model == "qwen4-35b" then "auto" else "dfly2"'';
      description = "Speculative decoding mode (`off`/`dfly2` for Hy4; `off`/`suffix`/`dspark`/`hybrid` for `dsv41`; `off`/`auto`/`suffix`/`dflash2` for `qfn`; `off`/`auto`/`mtp`/`suffix`/`dflash2` for `qwen4-35b`).";
    };

    dsparkGgufPath = lib.mkOption {
      type = lib.types.nullOr (lib.types.strMatching absPathPattern);
      default = null;
      description = "Path to the DSpark-1017 GGUF drafter when `model = \"dsv41\"` and `draftMode` is `dspark` or `hybrid`.";
    };

    ggufPath = lib.mkOption {
      type = lib.types.nullOr (lib.types.strMatching absPathPattern);
      default = null;
      description = "Optional GGUF shard-1 path override for `qfn` or `qwen4-35b`.";
    };

    expertProfilePath = lib.mkOption {
      type = lib.types.nullOr (lib.types.strMatching absPathPattern);
      default = null;
      description = "Optional TIEXPROF expert-profile path override for `qfn`.";
    };

    qsaKvHost = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = "Keep Qwen4/QFN QSA KV cache in Zone-B host-mapped UVA RAM with in-GPU ClockCache (`--qsa-kv-host`; required for QFN contexts > 770048 on 22 GiB VRAM).";
    };

    kvGrow = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Enable elastic VMM KV growth (`--kv-grow`) starting at 16K so spare VRAM feeds vcache on Qwen4/QFN.";
    };

    kvQuant = lib.mkOption {
      type = lib.types.enum [
        "int8"
        "q8_0"
        "f16"
      ];
      default = "int8";
      description = "Qwen4/QFN QSA KV cache quantization (`>= 8-bit` required: `int8`, `q8_0`, or `f16`).";
    };

    hcQ8 = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = "Quantize Qwen4/QFN BF16 hyper-connection weights to Q8_0_SoA (`--hc-q8`).";
    };

    kvRot = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = "Apply lossless FWHT-256 KV rotation before >=8-bit quantization on Qwen4/QFN (`--kv-rot`).";
    };

    mtpDraftLen = lib.mkOption {
      type = lib.types.ints.between 0 7;
      default = 3;
      description = "Qwen4/QFN MTP / suffix speculative draft depth (`0..=7`).";
    };

    dflash2Path = lib.mkOption {
      type = lib.types.nullOr (lib.types.strMatching absPathPattern);
      default = null;
      description = "Path to the Qwen4/QFN DFlash2 drafter pack directory/file (`--dflash2`, supported on `qfn` and `qwen4-35b`).";
    };

    dflash2MaxK = lib.mkOption {
      type = lib.types.ints.between 0 7;
      default = 7;
      description = "Maximum Qwen4/QFN DFlash2 draft depth (`--dflash2-max-k`, `0..=7`).";
    };

    thinkWrapFrac = lib.mkOption {
      type = lib.types.numbers.between 0.0 0.98;
      default = 0.80;
      description = "Near-cap soft `</think>` wrap budget fraction (`--think-wrap-frac`, `0.0` disables).";
    };

    maxContext = lib.mkOption {
      type = lib.types.ints.between 1 1048576;
      default =
        if cfg.model == "qwen4-35b" then
          1048576
        else if cfg.model == "qfn" then
          if cfg.qsaKvHost then 1048576 else 262144
        else
          cfg.maxKvTokens;
      defaultText = lib.literalExpression ''if config.services.tiberius-infer.model == "qwen4-35b" then 1048576 else if config.services.tiberius-infer.model == "qfn" then (if config.services.tiberius-infer.qsaKvHost then 1048576 else 262144) else config.services.tiberius-infer.maxKvTokens'';
      description = "Maximum context length in tokens for Qwen4/QFN (`--max-context`, `1..=1048576`).";
    };

    host = lib.mkOption {
      type = lib.types.strMatching "^[^[:space:]]+$";
      default = "127.0.0.1";
      description = "Listen address for ti-server.";
    };

    port = lib.mkOption {
      type = lib.types.port;
      default = 8080;
      description = "Listen port for ti-server.";
    };

    threads = lib.mkOption {
      type = lib.types.ints.positive;
      default = 12;
      description = "CPU MoE worker thread count.";
    };

    maxSlots = lib.mkOption {
      type = lib.types.ints.positive;
      default = 1;
      description = "Maximum concurrent KV sequence slots (1..=8 for dsv41).";
    };

    specRegime = lib.mkOption {
      type = lib.types.enum [
        "a"
        "b"
      ];
      default = "b";
      description = "Speculative verification cost-model regime for dsv41 (`a` or `b`).";
    };

    maxKvTokens = lib.mkOption {
      type = lib.types.ints.positive;
      default = 36864;
      description = "Maximum KV cache context length in tokens.";
    };

    leaseProxy = {
      enable = lib.mkEnableOption "two-door lease proxy fronting tiberius-infer on the tailnet port";

      port = lib.mkOption {
        type = lib.types.port;
        default = 8080;
        description = "Tailnet-facing front port for tiberius-infer-lease.";
      };

      backgroundHosts = lib.mkOption {
        type = lib.types.listOf (lib.types.strMatching "^[A-Za-z0-9._-]+$");
        default = [ "pius" ];
        description = "Hostnames classified as background traffic on the front door.";
      };

      blockWebUi = lib.mkOption {
        type = lib.types.bool;
        default = true;
        description = "Block non-API web UI routes on the lease proxy.";
      };
    };

    engramPath = lib.mkOption {
      type = lib.types.strMatching "^/[^[:space:]]+$";
      default = "/optane-pool/models/hy4-flash/Hy4-Flash-Engram-Q8.strata";
      description = "Path to the Hy4-Flash Engram shard.";
    };

    extraArgs = lib.mkOption {
      type = lib.types.listOf lib.types.nonEmptyStr;
      default = [ ];
      description = "Extra CLI arguments appended to ti-server.";
    };
  };

  config = lib.mkIf cfg.enable {
    assertions = [
      {
        assertion = !isHy4 || builtins.elem cfg.draftMode hy4DraftModes;
        message = "services.tiberius-infer.draftMode = \"${cfg.draftMode}\" is not supported for model = \"${cfg.model}\" (expected \"off\" or \"dfly2\").";
      }
      {
        assertion = !isDsv41 || builtins.elem cfg.draftMode dsv41DraftModes;
        message = "services.tiberius-infer.draftMode = \"${cfg.draftMode}\" is not supported for model = \"dsv41\" (expected \"off\", \"suffix\", \"dspark\", or \"hybrid\").";
      }
      {
        assertion = !isQfn || builtins.elem cfg.draftMode qfnDraftModes;
        message = "services.tiberius-infer.draftMode = \"${cfg.draftMode}\" is not supported for model = \"qfn\" (expected \"off\", \"auto\", \"suffix\", or \"dflash2\").";
      }
      {
        assertion = !isQwen435b || builtins.elem cfg.draftMode qwen435bDraftModes;
        message = "services.tiberius-infer.draftMode = \"${cfg.draftMode}\" is not supported for model = \"qwen4-35b\" (expected \"off\", \"auto\", \"mtp\", \"suffix\", or \"dflash2\").";
      }
      {
        assertion = !usesDspark || (cfg.dsparkGgufPath != null && cfg.dsparkGgufPath != "");
        message = "services.tiberius-infer.dsparkGgufPath must be set when model = \"dsv41\" and draftMode is \"${cfg.draftMode}\".";
      }
      {
        assertion = cfg.dsparkGgufPath == null || usesDspark;
        message = "services.tiberius-infer.dsparkGgufPath is only used when model = \"dsv41\" and draftMode is \"dspark\" or \"hybrid\".";
      }
      {
        assertion = !(isQwen4 && cfg.draftMode == "dflash2") || cfg.dflash2Path != null;
        message = "services.tiberius-infer.dflash2Path must be set when model = \"${cfg.model}\" and draftMode = \"dflash2\".";
      }
      {
        assertion = cfg.dflash2Path == null || isQwen4;
        message = "services.tiberius-infer.dflash2Path is only supported for Qwen4/QFN models (`qfn` or `qwen4-35b`).";
      }
      {
        assertion = !(isQwen4 && cfg.draftMode == "dflash2") || cfg.dflash2MaxK > 0;
        message = "services.tiberius-infer.dflash2MaxK must be > 0 when model = \"${cfg.model}\" and draftMode = \"dflash2\".";
      }
      {
        assertion = !(isQwen435b && cfg.draftMode == "mtp") || cfg.mtpDraftLen > 0;
        message = "services.tiberius-infer.mtpDraftLen must be > 0 when model = \"qwen4-35b\" and draftMode = \"mtp\".";
      }
      {
        assertion = isQwen4 || (!cfg.qsaKvHost && !cfg.hcQ8 && !cfg.kvRot);
        message = "services.tiberius-infer.{qsaKvHost,hcQ8,kvRot} are only supported for Qwen4/QFN models (`qfn` or `qwen4-35b`).";
      }
      {
        assertion = !(isQfn && cfg.maxContext > 770048) || cfg.qsaKvHost;
        message = "services.tiberius-infer.maxContext (${toString cfg.maxContext}) > 770048 on model = \"qfn\" requires qsaKvHost = true to stay within 22 GiB VRAM.";
      }
      {
        assertion = !(isQwen435b && cfg.maxContext > 262144) || (cfg.kvGrow || cfg.qsaKvHost);
        message = "services.tiberius-infer.maxContext (${toString cfg.maxContext}) > 262144 on model = \"qwen4-35b\" requires kvGrow = true or qsaKvHost = true.";
      }
      {
        assertion = (!isDsv41 && !isQwen4) || cfg.maxSlots <= 8;
        message = "services.tiberius-infer.maxSlots must be <= 8 when model = \"${cfg.model}\".";
      }
      {
        assertion = !cfg.leaseProxy.enable || (cfg.host == "127.0.0.1" && cfg.port != cfg.leaseProxy.port);
        message = "services.tiberius-infer.leaseProxy requires services.tiberius-infer.host = \"127.0.0.1\" and port != leaseProxy.port.";
      }
    ];

    systemd.services = {
      tiberius-infer = {
        description = "tiberius-infer (${cfg.model}, draft=${cfg.draftMode}) on RTX 2080 Ti / Optane";
        wantedBy = [ "multi-user.target" ];
        wants = [ "network-online.target" ];
        after = [
          "network-online.target"
          "nvidia-persistenced.service"
          "tiberius-strata.service"
          "tiberius-strata-lease.service"
          "tiberius-qwen38.service"
          "tiberius-qwen38-uncensored.service"
          "tiberius-ninfer.service"
        ];
        conflicts = [
          "tiberius-strata.service"
          "tiberius-strata-lease.service"
          "tiberius-qwen38.service"
          "tiberius-qwen38-uncensored.service"
          "tiberius-ninfer.service"
        ];
        unitConfig = {
          WantsMountsFor =
            if isDsv41 then
              [
                "/optane-pool"
                "/data"
              ]
            else if isQwen4 then
              qwen4Mounts
            else
              [ "/optane-pool" ];
          StartLimitIntervalSec = 600;
          StartLimitBurst = 5;
        };
        environment = {
          LD_LIBRARY_PATH = "${config.hardware.nvidia.package}/lib";
          TI_CPU_SPIN_US = "2500";
        }
        // lib.optionalAttrs isDsv41 (
          {
            TI_DSV41_THREADS = toString cfg.threads;
            TI_DSV41_CPU_THREADS = toString cfg.threads;
            TI_DSV41_SPEC_MODE = cfg.draftMode;
            TI_DSV41_SPEC_REGIME = cfg.specRegime;
          }
          // lib.optionalAttrs (cfg.draftMode == "off") dsv41Spec.offEnv
          // lib.optionalAttrs (usesDspark && cfg.dsparkGgufPath != null) {
            TI_DSV41_DSPARK_GGUF = cfg.dsparkGgufPath;
          }
        )
        // lib.optionalAttrs isQwen4 (
          selectedQwen4.env
          // {
            TI_QWEN4_SPEC_MODE = cfg.draftMode;
          }
        );
        serviceConfig = {
          Type = "exec";
          LimitMEMLOCK = "infinity";
          CapabilityBoundingSet = [ "CAP_SYS_ADMIN" ];
          AmbientCapabilities = [ "CAP_SYS_ADMIN" ];
          NoNewPrivileges = true;
          PrivateTmp = true;
          ProtectHome = true;
          ProtectKernelLogs = true;
          ProtectControlGroups = true;
          Restart = "on-failure";
          RestartSec = "10s";
          TimeoutStopSec = "30s";
          ExecStartPre =
            if isDsv41 then
              [
                "${pkgs.coreutils}/bin/test -f ${dsv41Spec.ggufPath}"
                "${pkgs.coreutils}/bin/test -f ${dsv41Spec.profilePath}"
              ]
              ++ lib.optional (
                usesDspark && cfg.dsparkGgufPath != null
              ) "${pkgs.coreutils}/bin/test -f ${lib.escapeShellArg cfg.dsparkGgufPath}"
            else if isQwen4 then
              [
                "${pkgs.coreutils}/bin/test -f ${lib.escapeShellArg qwen4GgufPath}"
              ]
              ++ lib.optional (
                isQfn && qwen4ProfilePath != null
              ) "${pkgs.coreutils}/bin/test -f ${lib.escapeShellArg qwen4ProfilePath}"
              ++ lib.optional (
                isQwen4 && cfg.dflash2Path != null
              ) "${pkgs.coreutils}/bin/test -e ${lib.escapeShellArg cfg.dflash2Path}"
            else
              [
                "${pkgs.coreutils}/bin/test -f ${selectedModel.strataPath}"
                "${pkgs.coreutils}/bin/test -f ${lib.escapeShellArg cfg.engramPath}"
                "${pkgs.coreutils}/bin/test -f ${selectedModel.profilePath}"
              ];
          ExecStart = lib.escapeShellArgs (
            (
              if isDsv41 then
                [
                  "${cfg.package}/bin/ti-server"
                  "--gguf"
                  dsv41Spec.ggufPath
                  "--model-id"
                  "deepseek-v4.1-flash"
                  "--expert-profile"
                  dsv41Spec.profilePath
                  "--threads"
                  (toString cfg.threads)
                  "--max-slots"
                  (toString cfg.maxSlots)
                  "--max-kv-tokens"
                  (toString cfg.maxKvTokens)
                  "--prefill-chunk"
                  "4096"
                  "--prefill-pcie-frac"
                  dsv41Spec.prefillPcieFrac
                ]
              else if isQwen4 then
                [
                  "${cfg.package}/bin/ti-server"
                  "--gguf"
                  qwen4GgufPath
                  "--model-id"
                  selectedQwen4.modelId
                ]
                ++ lib.optionals (isQfn && qwen4ProfilePath != null) [
                  "--expert-profile"
                  qwen4ProfilePath
                ]
                ++ [
                  "--threads"
                  (toString cfg.threads)
                  "--max-slots"
                  (toString cfg.maxSlots)
                  "--max-context"
                  (toString cfg.maxContext)
                  "--kv-quant"
                  cfg.kvQuant
                  (if cfg.kvGrow then "--kv-grow" else "--no-kv-grow")
                ]
                ++ lib.optional cfg.qsaKvHost "--qsa-kv-host"
                ++ lib.optional cfg.hcQ8 "--hc-q8"
                ++ lib.optional cfg.kvRot "--kv-rot"
                ++ [
                  "--mtp-draft-len"
                  (toString qwen4MtpDraftLen)
                ]
                ++ lib.optionals (isQwen4 && cfg.dflash2Path != null) [
                  "--dflash2"
                  cfg.dflash2Path
                  "--dflash2-max-k"
                  (toString cfg.dflash2MaxK)
                ]
                ++ [
                  "--prefill-chunk"
                  "16384"
                ]
                ++ lib.optionals (selectedQwen4.prefillPcieFrac != null) [
                  "--prefill-pcie-frac"
                  selectedQwen4.prefillPcieFrac
                  "--decode-pcie-auto"
                ]
                ++ [
                  "--think-wrap-frac"
                  (toString cfg.thinkWrapFrac)
                ]
              else
                [
                  "${cfg.package}/bin/ti-server"
                  "--strata"
                  selectedModel.strataPath
                  "--engram"
                  cfg.engramPath
                  "--expert-profile"
                  selectedModel.profilePath
                  "--preload-experts"
                  "--threads"
                  (toString cfg.threads)
                  "--vram-experts-mib"
                  selectedDraft.vramExpertsMib
                  "--vcache-frac"
                  selectedDraft.vcacheFrac
                  "--vcache-decay"
                  selectedModel.vcacheDecay
                  "--vcache-max-swaps"
                  selectedDraft.vcacheMaxSwaps
                  "--moe-act"
                  "hi"
                  "--max-kv-tokens"
                  (toString cfg.maxKvTokens)
                  "--prefill-chunk"
                  "2048"
                  "--prefill-cpu-frac"
                  selectedModel.prefillCpuFrac
                ]
                ++ selectedDraft.extraDraftArgs
            )
            ++ [
              "--host"
              cfg.host
              "--port"
              (toString cfg.port)
            ]
            ++ cfg.extraArgs
          );
          # Start the bound lease proxy only after ExecStartPre succeeds and
          # ti-server has exec'd; WantedBy=tiberius-infer.service + BindsTo=
          # forms a cycle that bypasses RestartSec on ExecStartPre failure.
          ExecStartPost = lib.optional cfg.leaseProxy.enable "+${pkgs.systemd}/bin/systemctl start --no-block tiberius-infer-lease.service";
        };
      };

      tiberius-infer-lease = lib.mkIf cfg.leaseProxy.enable {
        description = "Lease front end for tiberius-infer (:${toString cfg.leaseProxy.port})";
        wantedBy = [ ];
        bindsTo = [ "tiberius-infer.service" ];
        partOf = [ "tiberius-infer.service" ];
        after = [
          "tiberius-infer.service"
          "nss-lookup.target"
          "tiberius-strata.service"
          "tiberius-strata-lease.service"
          "tiberius-qwen38.service"
          "tiberius-qwen38-uncensored.service"
        ];
        conflicts = [
          "tiberius-strata.service"
          "tiberius-strata-lease.service"
          "tiberius-qwen38.service"
          "tiberius-qwen38-uncensored.service"
        ];
        serviceConfig = {
          Type = "exec";
          Restart = "on-failure";
          RestartSec = "5s";
          ExecStart = lib.escapeShellArgs (
            [
              "${pkgs.python312}/bin/python3"
              "${leaseProxy}"
              "--front"
              "0.0.0.0:${toString cfg.leaseProxy.port}"
              "--upstream"
              "127.0.0.1:${toString cfg.port}"
            ]
            ++ lib.concatMap (host: [
              "--background-host"
              host
            ]) cfg.leaseProxy.backgroundHosts
            ++ lib.optional cfg.leaseProxy.blockWebUi "--block-web-ui"
          );
          DynamicUser = true;
          NoNewPrivileges = true;
          ProtectSystem = "strict";
          ProtectHome = true;
          PrivateTmp = true;
          PrivateDevices = true;
          ProtectKernelTunables = true;
          ProtectKernelModules = true;
          ProtectControlGroups = true;
          RestrictSUIDSGID = true;
          LockPersonality = true;
          RestrictAddressFamilies = [
            "AF_INET"
            "AF_INET6"
            "AF_UNIX"
          ];
        };
      };
    };
  };
}
