{
  config,
  lib,
  pkgs,
  ...
}:

# tiberius-infer (Hy4-Flash-SQ-128 / SQ-96 + Engram-Q8, and DeepSeek-V4.1-Flash GGUF)
# systemd service module. Disabled by default; intended for explicit operator
# switchover on tiberius (conflicts bidirectionally with tiberius-strata and
# fallback engines so only one holds GPU VRAM).
let
  cfg = config.services.tiberius-infer;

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

  leaseProxy = ../../pkgs/strata-lease-proxy.py;

  isDsv41 = cfg.model == "dsv41";
  selectedModel = modelSpecs.${if isDsv41 then "sq128" else cfg.model};
  selectedDraft =
    selectedModel.draftPresets.${
      if builtins.hasAttr cfg.draftMode selectedModel.draftPresets then cfg.draftMode else "off"
    };
  usesDspark =
    isDsv41
    && builtins.elem cfg.draftMode [
      "dspark"
      "hybrid"
    ];
in
{
  options.services.tiberius-infer = {
    enable = lib.mkEnableOption "tiberius-infer Hy4-Flash / DeepSeek-V4.1-Flash inference service";

    package = lib.mkPackageOption pkgs "tiberius-infer" { };

    model = lib.mkOption {
      type = lib.types.enum [
        "sq128"
        "sq96"
        "dsv41"
      ];
      default = "sq128";
      description = "Model preset: Hy4-Flash (`sq128`, `sq96`) or DeepSeek-V4.1-Flash GGUF (`dsv41`).";
    };

    draftMode = lib.mkOption {
      type = lib.types.enum [
        "off"
        "dfly2"
        "suffix"
        "dspark"
        "hybrid"
      ];
      default = if cfg.model == "dsv41" then "off" else "dfly2";
      defaultText = lib.literalExpression ''if config.services.tiberius-infer.model == "dsv41" then "off" else "dfly2"'';
      description = "Speculative decoding mode (`off` or `dfly2` for Hy4-Flash `sq128`/`sq96`; `off`, `suffix`, `dspark`, or `hybrid` for `dsv41`).";
    };

    dsparkGgufPath = lib.mkOption {
      type = lib.types.nullOr (lib.types.strMatching "^/[^[:space:]]+$");
      default = null;
      description = "Path to the DSpark-1017 GGUF drafter when `model = \"dsv41\"` and `draftMode` is `dspark` or `hybrid`.";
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
        assertion = isDsv41 || builtins.elem cfg.draftMode hy4DraftModes;
        message = "services.tiberius-infer.draftMode = \"${cfg.draftMode}\" is not supported for model = \"${cfg.model}\" (expected \"off\" or \"dfly2\").";
      }
      {
        assertion = !isDsv41 || builtins.elem cfg.draftMode dsv41DraftModes;
        message = "services.tiberius-infer.draftMode = \"${cfg.draftMode}\" is not supported for model = \"dsv41\" (expected \"off\", \"suffix\", \"dspark\", or \"hybrid\").";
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
        assertion = !isDsv41 || cfg.maxSlots <= 8;
        message = "services.tiberius-infer.maxSlots must be <= 8 when model = \"dsv41\".";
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
