{
  config,
  lib,
  pkgs,
  ...
}:

# Strata (Qwen3.8-Flash-Next: GSQ-RCO IQ3_S default on /optane-pool or Unsloth UD-IQ2_XS on /optane):
# - Optane PMEM fsdax + XFS(dax=always) mount (/optane) and 4-way Optane pool (/optane-pool)
# - Loopback Strata server (127.0.0.1:8081) via pkgs/strata-sm75
# - Lease proxy on :8080 (pkgs/strata-lease-proxy.py) protecting interactive turns
# - Conflicts with parked vLLM fallback lanes so only one engine holds the GPU
let
  cfg = config.services.tiberius-strata;
  strataModel = import ./strata-model.nix;
  absPathPattern = "^/[^[:space:]]+$";

  inherit (cfg) upstreamPort;

  leaseProxy = pkgs.writeText "strata-lease-proxy.py" (
    builtins.readFile ../../pkgs/strata-lease-proxy.py
  );

  python = pkgs.python312.withPackages (ps: [
    ps.regex
    ps.numpy
    ps.requests
    ps.jinja2
    ps.pillow
    ps.psutil
    ps.jsonschema
  ]);

  defaultContext = 262144;

  lanes = {
    ud-iq2_xs = {
      id = "ud-iq2_xs";
      packDir = "${cfg.dataDir}/packs/ud-iq2_xs";
      shard1Name = "Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf";
      shard1Source = "${cfg.modelsRoot}/UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf";
      midShards = [
        {
          name = "Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf";
          source = "${cfg.modelsRoot}/UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf";
        }
      ];
      pleName = "Qwen3.8-Flash-Next-UD-IQ2_XS-00003-of-00003.gguf";
      pleSource = "${cfg.dataDir}/ple/Qwen3.8-Flash-Next-UD-IQ2_XS-00003-of-00003.gguf";
      profile = "expert-profile.bin";
      modelName = "qwen3.8-flash-next-unsloth-ud-iq2_xs";
      mounts = [
        cfg.dataDir
        cfg.modelsRoot
      ];
    };
    gsq-rco-iq3_s = {
      id = "gsq-rco-iq3_s";
      packDir = "/optane-pool/packs/iq3_s";
      shard1Name = "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf";
      shard1Source = "/optane-pool/models/qwen38-gsq-rco/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf";
      midShards = [ ];
      pleName = "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf";
      pleSource = "/optane-pool/models/qwen38-gsq-rco/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf";
      profile = "expert-profile.bin";
      modelName = strataModel.general;
      mounts = [
        cfg.dataDir
        "/optane-pool"
      ];
    };
  };

  selectedLane = lanes.${cfg.lane};

  # drafting.py resolves DFlash2 assets at Path(packDir).parents[1] / "dflash2".
  # When serving a pack under /optane-pool, link /optane-pool/dflash2 to
  # ${cfg.dataDir}/dflash2 if absent or already a symlink (never clobber a real dir).
  ensureDflash2 = pkgs.writeShellScript "strata-link-dflash2" ''
    set -eu
    target=${lib.escapeShellArg "${cfg.dataDir}/dflash2"}
    link=/optane-pool/dflash2
    if [ -L "$link" ] || [ ! -e "$link" ]; then
      ${pkgs.coreutils}/bin/ln -sfn "$target" "$link"
    elif [ ! -d "$link" ]; then
      echo "$link exists and is neither a directory nor a symlink" >&2
      exit 1
    fi
  '';

  # upstream's gguf_split_paths() requires every split sibling beside --native;
  # ExecStartPre links all shards for the selected lane into one directory.
  nativeDir = "${cfg.stateDir}/native/${selectedLane.id}";

  strataJson = pkgs.writeText "strata-general.json" (
    builtins.toJSON (
      {
        exe = "${cfg.package}/bin/strata";
        args = [
          "--pack"
          selectedLane.packDir
          "--native"
          "${nativeDir}/${selectedLane.shard1Name}"
          "--ple-gguf"
          "${nativeDir}/${selectedLane.pleName}"
          "--ple-io"
          "mmap"
          "--expert-profile"
          "${cfg.package}/share/strata/data/${selectedLane.profile}"
          "--expert-cache"
          "auto"
          # 16384 bounds the prompt borrow so --kv-grow maps the full 262K window.
          "--prefill"
          "16384"
          "--max-context"
          (toString cfg.context)
          "--kv"
          cfg.kv
        ]
        ++ lib.optionals (cfg.ropeScaling == "none") [
          "--rope-scaling"
          "none"
        ]
        ++ (
          if cfg.kvResident != null then
            [
              "--kv-resident"
              (toString cfg.kvResident)
            ]
          else
            [ "--kv-grow" ]
        )
        ++ [
          "--conversation-cache-mib"
          (toString cfg.conversationCacheMib)
          "--conversation-cache-slots"
          "4"
          "--conversation-cache-min-tokens"
          "1536"
          "--conversation-cache-min-free-mib"
          "384"
          "--conversation-cache-park-gain"
          "512"
        ]
        ++ lib.optionals (cfg.hostTierGib > 0) [
          "--resident-budget-gib"
          (toString cfg.hostTierGib)
        ]
        ++ lib.optionals (cfg.hostTierGib <= 0 && cfg.mmapExperts) [
          "--mmap-experts"
        ];
        user_args =
          lib.optionals (cfg.kvResident == null) [
            "--kv-resident"
            "0"
          ]
          ++ [
            "--conversation-spill-mib"
            "8192"
            "--conversation-spill-persist"
            "--adapt-every"
            "1"
          ];
        cwd = "${cfg.package}/share/strata";
        tokenizer = "${selectedLane.packDir}/tokenizer";
        model_name = selectedLane.modelName;
        drafting = "dflash2";
        log = "${cfg.stateDir}/strata-general.log";
        lib_dirs = [ "${config.hardware.nvidia.package}/lib" ];
        env = {
          STRATA_SPLIT_TIMING = "1";
          STRATA_ROUTE_PRIOR = "1.2";
          STRATA_SM75_PERF = "1";
          STRATA_GDN_CONVL2 = "2";
          STRATA_HC_Q8 = "1";
          STRATA_PARK_SEGPOOL_MIB = "0";
          STRATA_STAGER_RING = "4";
          STRATA_PREFILL_CPU_SHARE = "0";
          STRATA_ROUTE_TAIL_SKIP = "7";
          STRATA_DF2_LOOKUP_SKIP = "8";
          STRATA_PCIE_FRAC_DEFAULT = "old";
          STRATA_BF16_TC = "1";
          STRATA_REFILL_PIN_SRC = "1";
        }
        // lib.optionalAttrs (cfg.kvResident == null) {
          STRATA_KV_GROW_HOLD = "1";
        }
        // lib.optionalAttrs (cfg.hostTierGib <= 0 && cfg.mmapExperts) {
          STRATA_REGISTER_DAX = "1";
          STRATA_REGISTER_DAX_MIB = "6144";
        }
        // lib.optionalAttrs (cfg.hostTierGib > 0) {
          STRATA_UNBUFFERED_LOAD = "0";
        }
        // lib.optionalAttrs (cfg.kv == "int8") {
          STRATA_KV_ROT = "1";
        };
        port = upstreamPort;
        allowed_hosts = [
          "tiberius"
          "tiberius.local"
          "tiberius.tail01b8d.ts.net"
        ];
        host = "127.0.0.1";
      }
      // lib.optionalAttrs (cfg.parallel > 1) {
        inherit (cfg) parallel;
      }
    )
  );

  prepareScript = ''
    set -euo pipefail

    if [ ! -e /dev/pmem0 ]; then
      echo "no /dev/pmem0: nothing to prepare (is the Optane DIMM present?)"
      exit 0
    fi

    mode="$(ndctl list -n namespace0.0 2>/dev/null | ${pkgs.jq}/bin/jq -r 'if type == "array" then (.[0].mode // "") else (.mode // "") end' 2>/dev/null || true)"
    fstype="$(blkid -o value -s TYPE /dev/pmem0 || true)"

    if [ "$mode" = "fsdax" ] && [ "$fstype" = "xfs" ]; then
      echo "/dev/pmem0 already carries fsdax+xfs: nothing to do"
      exit 0
    fi

    if [ "$mode" != "fsdax" ]; then
      if [ "${lib.boolToString cfg.formatOptane}" != "true" ]; then
        echo "namespace0.0 mode is '$mode', not fsdax, and formatOptane is off." >&2
        echo "Recreating it destroys whatever is in that namespace.  If that is intended:" >&2
        echo "  services.tiberius-strata.formatOptane = true;" >&2
        exit 1
      fi
      ndctl destroy-namespace namespace0.0 --force
      ndctl create-namespace --mode=fsdax --align=2m
    fi

    fstype="$(blkid -o value -s TYPE /dev/pmem0 || true)"
    if [ -z "$fstype" ]; then
      if [ "${lib.boolToString cfg.formatOptane}" != "true" ]; then
        echo "/dev/pmem0 has no filesystem and formatOptane is off." >&2
        exit 1
      fi
      mkfs.xfs -f -K -m reflink=0 -d su=2m,sw=1 /dev/pmem0
    elif [ "$fstype" != "xfs" ]; then
      if [ "${lib.boolToString cfg.formatOptane}" != "true" ]; then
        echo "/dev/pmem0 carries a '$fstype' filesystem, not xfs: refusing to format it." >&2
        echo "Set services.tiberius-strata.formatOptane = true to wipe it." >&2
        exit 1
      fi
      mkfs.xfs -f -K -m reflink=0 -d su=2m,sw=1 /dev/pmem0
    fi
  '';
in
{
  options.services.tiberius-strata = {
    enable = lib.mkEnableOption "the Strata engine on the Optane PMEM";

    package = lib.mkOption {
      type = lib.types.package;
      default = pkgs.strata-sm75;
      description = "The strata engine package (pkgs/strata-sm75).";
    };

    dataDir = lib.mkOption {
      type = lib.types.strMatching absPathPattern;
      default = "/optane/strata-data";
      description = "Prepared model data root: packs/, ple/, dflash2/, sessions/.";
    };

    modelsRoot = lib.mkOption {
      type = lib.types.strMatching absPathPattern;
      default = "/data/strata-models";
      description = "Root of raw split GGUF shards linked into stateDir/native/ on start.";
    };

    stateDir = lib.mkOption {
      type = lib.types.strMatching absPathPattern;
      default = "/persist/strata";
      description = "Persistent engine log and symlink directory.";
    };

    lane = lib.mkOption {
      type = lib.types.enum [
        "ud-iq2_xs"
        "gsq-rco-iq3_s"
      ];
      default = "gsq-rco-iq3_s";
      description = "Model lane served by tiberius-strata (gsq-rco-iq3_s on /optane-pool or ud-iq2_xs on /optane).";
    };

    context = lib.mkOption {
      type = lib.types.ints.between 1 1048576;
      default = defaultContext;
      description = "Maximum context in tokens (1..=1048576; native window 262144, empirically zero-YaRN verified to ~1M with kvResident).";
    };

    ropeScaling = lib.mkOption {
      type = lib.types.enum [
        "none"
        "default"
      ];
      default = "none";
      description = "RoPE scaling policy (`none` emits `--rope-scaling none` for zero-YaRN; `default` lets strata pick).";
    };

    kvResident = lib.mkOption {
      type = lib.types.nullOr lib.types.ints.positive;
      default = null;
      description = "Optional VRAM-resident KV cell budget (`--kv-resident <N>`) for pinned-RAM KV streaming (required above 770048 tokens on 22 GiB VRAM, e.g. 20480 for 1M).";
    };

    kv = lib.mkOption {
      type = lib.types.enum [
        "fp16"
        "int8"
        "q4_0"
        "k8v4"
      ];
      default = "int8";
      description = "KV cache quantization format (int8 + STRATA_KV_ROT=1).";
    };

    hostTierGib = lib.mkOption {
      type = lib.types.numbers.nonnegative;
      default = 0.0;
      description = "GiB of profile-ranked host-RAM experts via --resident-budget-gib (disables --kv-grow when > 0; 0 uses mmapExperts or full RAM ExpertArena).";
    };

    mmapExperts = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Use --mmap-experts and sliding STRATA_REGISTER_DAX when hostTierGib <= 0; set to false on high-RAM hosts to load the full ExpertArena into RAM while keeping --kv-grow active.";
    };

    conversationCacheMib = lib.mkOption {
      type = lib.types.ints.unsigned;
      default = 16384;
      description = "Host-RAM budget in MiB for parked conversations (--conversation-cache-mib).";
    };

    parallel = lib.mkOption {
      type = lib.types.ints.positive;
      default = 1;
      description = "Concurrent decode slots written to strata-general.json as \"parallel\" when > 1 (incompatible with --kv-grow).";
    };

    port = lib.mkOption {
      type = lib.types.port;
      default = 8080;
      description = "Public port served by the lease proxy; engine listens on 127.0.0.1:<upstreamPort>.";
    };

    upstreamPort = lib.mkOption {
      type = lib.types.port;
      default = 8081;
      description = "Loopback port served by the Strata engine behind tiberius-strata-lease.";
    };

    mountOptane = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Declare the /optane XFS(dax=always) mount and its prepare unit.";
    };

    formatOptane = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = "Allow recreating namespace0.0 and formatting /dev/pmem0 with XFS (DESTRUCTIVE).";
    };
  };

  config = lib.mkIf cfg.enable {
    assertions = [
      {
        assertion = cfg.port != cfg.upstreamPort;
        message = "services.tiberius-strata.port (${toString cfg.port}) must differ from upstreamPort (${toString cfg.upstreamPort}).";
      }
      {
        assertion = cfg.port >= 1024;
        message = "services.tiberius-strata.port (${toString cfg.port}) must be >= 1024 because tiberius-strata-lease runs unprivileged (DynamicUser).";
      }
      {
        assertion = !(cfg.hostTierGib > 0 && cfg.mmapExperts);
        message = "services.tiberius-strata: hostTierGib > 0 (--resident-budget-gib) and mmapExperts = true (--mmap-experts) are mutually exclusive.";
      }
      {
        assertion = cfg.parallel == 1;
        message = "services.tiberius-strata.parallel (${toString cfg.parallel}) > 1 is incompatible with --kv-grow / STRATA_KV_GROW_HOLD=1 enabled by this profile.";
      }
      {
        assertion = !(cfg.context > 770048 && cfg.kvResident == null);
        message = "services.tiberius-strata.context (${toString cfg.context}) > 770048 exceeds 22 GiB pure-VRAM --kv-grow capacity; set kvResident (e.g. 20480) for pinned-RAM KV streaming.";
      }
      {
        assertion = cfg.kvResident == null || cfg.kvResident <= cfg.context;
        message = "services.tiberius-strata.kvResident (${toString cfg.kvResident}) must be <= context (${toString cfg.context}).";
      }
      {
        assertion = cfg.kvResident == null || cfg.kvResident >= 1024;
        message = "services.tiberius-strata.kvResident (${toString cfg.kvResident}) must be >= 1024 cells for QSA sparse attention.";
      }
      {
        assertion = (!cfg.formatOptane) || cfg.mountOptane;
        message = "services.tiberius-strata.formatOptane requires mountOptane = true.";
      }
    ];

    warnings = lib.optional cfg.formatOptane ''
      services.tiberius-strata.formatOptane is enabled; recreating namespace0.0 or formatting /dev/pmem0 destroys existing Optane data.
    '';

    environment.systemPackages = [
      cfg.package
      pkgs.libndctl
    ];

    systemd.services = {
      strata-optane-prepare = lib.mkIf cfg.mountOptane {
        description = "Prepare the Optane PMEM fsdax namespace and XFS (idempotent)";
        # DefaultDependencies=false avoids an ordering cycle with basic.target -> optane.mount.
        wantedBy = [ "optane.mount" ];
        before = [ "optane.mount" ];
        after = [ "dev-pmem0.device" ];
        unitConfig.DefaultDependencies = false;
        serviceConfig = {
          Type = "oneshot";
          RemainAfterExit = true;
        };
        path = with pkgs; [
          libndctl
          xfsprogs
          util-linux
          jq
          coreutils
        ];
        script = prepareScript;
      };

      tiberius-strata = {
        description = "Strata (Qwen3.8-Flash-Next) on the RTX 2080 Ti / Optane";
        wantedBy = [ "multi-user.target" ];
        wants = [ "network-online.target" ];
        after = [
          "network-online.target"
          "nvidia-persistenced.service"
          "tiberius-infer.service"
          "tiberius-infer-lease.service"
          "tiberius-qwen38.service"
          "tiberius-qwen38-uncensored.service"
          "tiberius-ninfer.service"
        ];
        conflicts = [
          "tiberius-infer.service"
          "tiberius-infer-lease.service"
          "tiberius-qwen38.service"
          "tiberius-qwen38-uncensored.service"
          "tiberius-ninfer.service"
        ];
        # WantsMountsFor (not RequiresMountsFor) lets Restart= retry late mounts.
        unitConfig.WantsMountsFor = selectedLane.mounts;
        startLimitIntervalSec = 600;
        startLimitBurst = 10;
        environment = {
          LD_LIBRARY_PATH = "${config.hardware.nvidia.package}/lib";
        };
        serviceConfig = {
          Type = "exec";
          LimitMEMLOCK = "infinity";
          Restart = "on-failure";
          RestartSec = "10s";
          ExecStartPre = [
            (lib.escapeShellArgs [
              "${pkgs.coreutils}/bin/mkdir"
              "-p"
              cfg.stateDir
            ])
            # Refuse to start without experts.bin; silent GGUF fallback on SATA is ~20x slower.
            (lib.escapeShellArgs [
              "${pkgs.coreutils}/bin/test"
              "-f"
              "${selectedLane.packDir}/experts.bin"
            ])
            (lib.escapeShellArgs [
              "${pkgs.coreutils}/bin/test"
              "-f"
              selectedLane.shard1Source
            ])
            (lib.escapeShellArgs [
              "${pkgs.coreutils}/bin/test"
              "-f"
              selectedLane.pleSource
            ])
            (lib.escapeShellArgs [
              "${pkgs.coreutils}/bin/mkdir"
              "-p"
              nativeDir
            ])
            (lib.escapeShellArgs [
              "${pkgs.coreutils}/bin/ln"
              "-sfn"
              selectedLane.shard1Source
              "${nativeDir}/${selectedLane.shard1Name}"
            ])
          ]
          ++ lib.optional (selectedLane.id == "gsq-rco-iq3_s") "${ensureDflash2}"
          ++ map (
            s:
            lib.escapeShellArgs [
              "${pkgs.coreutils}/bin/ln"
              "-sfn"
              s.source
              "${nativeDir}/${s.name}"
            ]
          ) selectedLane.midShards
          ++ [
            (lib.escapeShellArgs [
              "${pkgs.coreutils}/bin/ln"
              "-sfn"
              selectedLane.pleSource
              "${nativeDir}/${selectedLane.pleName}"
            ])
            (lib.escapeShellArgs [
              "${pkgs.coreutils}/bin/mkdir"
              "-p"
              "${cfg.dataDir}/sessions"
            ])
          ];
          ExecStart = lib.escapeShellArgs [
            "${python}/bin/python3"
            "${cfg.package}/share/strata/serve/server.py"
            "--engine"
            "strata"
            "--config"
            (toString strataJson)
            "--host"
            "127.0.0.1"
            "--port"
            (toString upstreamPort)
            "--slot-save-path"
            "${cfg.dataDir}/sessions"
          ];
          # Start the bound lease proxy only after ExecStartPre succeeds and
          # server.py has exec'd; WantedBy=tiberius-strata.service + BindsTo=
          # forms a cycle that bypasses RestartSec on ExecStartPre failure.
          ExecStartPost = [
            "${pkgs.systemd}/bin/systemctl start --no-block tiberius-strata-lease.service"
          ];
        };
      };

      tiberius-strata-lease = {
        description = "Lease front end for Strata (:${toString cfg.port})";
        wantedBy = [ ];
        bindsTo = [ "tiberius-strata.service" ];
        partOf = [ "tiberius-strata.service" ];
        after = [
          "tiberius-strata.service"
          "nss-lookup.target"
          "tiberius-infer.service"
          "tiberius-infer-lease.service"
          "tiberius-qwen38.service"
          "tiberius-qwen38-uncensored.service"
        ];
        conflicts = [
          "tiberius-infer.service"
          "tiberius-infer-lease.service"
          "tiberius-qwen38.service"
          "tiberius-qwen38-uncensored.service"
        ];
        serviceConfig = {
          Type = "exec";
          Restart = "on-failure";
          RestartSec = "5s";
          ExecStart = lib.escapeShellArgs [
            "${pkgs.python312}/bin/python3"
            "${leaseProxy}"
            "--front"
            "0.0.0.0:${toString cfg.port}"
            "--upstream"
            "127.0.0.1:${toString upstreamPort}"
            "--background-host"
            "pius"
            "--block-web-ui"
          ];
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

    fileSystems."/optane" = lib.mkIf cfg.mountOptane {
      device = "/dev/pmem0";
      fsType = "xfs";
      options = [
        "dax=always"
        "noatime"
        "nofail"
        "x-systemd.device-timeout=30"
      ];
      noCheck = true;
    };

    services.logrotate.settings.strata = {
      files = "${cfg.stateDir}/strata-*.log";
      size = "256M";
      rotate = 4;
      missingok = true;
      copytruncate = true;
    };
  };
}
