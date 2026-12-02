{
  pkgs,
  lib,
  hosts,
}:

let
  allAssertionsPass = cfg: lib.all (a: a.assertion) cfg.config.assertions;
  hasFailedAssertion =
    needle: cfg: builtins.any (a: !a.assertion && lib.hasInfix needle a.message) cfg.config.assertions;
  evalFails = expr: !(builtins.tryEval (builtins.deepSeq expr true)).success;

  mkAnyOption =
    default:
    lib.mkOption {
      type = lib.types.attrsOf lib.types.anything;
      inherit default;
    };

  assertionStub =
    { lib, ... }:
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
      };
    };

  evalZfsRemoteUnlock =
    extraConfig:
    lib.evalModules {
      specialArgs = { inherit pkgs; };
      modules = [
        ../modules/nixos/zfsRemoteUnlock.nix
        assertionStub
        (
          { lib, ... }:
          {
            options.boot = {
              plymouth.enable = lib.mkOption {
                type = lib.types.bool;
                default = true;
              };
              kernelParams = lib.mkOption {
                type = lib.types.listOf lib.types.str;
                default = [ ];
              };
              zfs.requestEncryptionCredentials = lib.mkOption {
                type = lib.types.anything;
                default = true;
              };
              initrd = {
                supportedFilesystems = lib.mkOption {
                  type = lib.types.listOf lib.types.str;
                  default = [ ];
                };
                kernelModules = lib.mkOption {
                  type = lib.types.listOf lib.types.str;
                  default = [ ];
                };
                network = mkAnyOption { };
                systemd = {
                  enable = lib.mkOption {
                    type = lib.types.bool;
                    default = true;
                  };
                  package = lib.mkOption {
                    type = lib.types.anything;
                    default = pkgs.systemd;
                  };
                  extraBin = mkAnyOption { };
                  users = mkAnyOption { };
                  services = mkAnyOption { };
                };
              };
            };
          }
        )
        extraConfig
      ];
    };

  evalColorscheme =
    extraConfig:
    lib.evalModules {
      modules = [
        ../modules/nixos/colorscheme.nix
        assertionStub
        extraConfig
      ];
    };

  evalDefaultTerminal =
    extraConfig:
    lib.evalModules {
      modules = [
        ../modules/nixos/defaultTerminal.nix
        extraConfig
      ];
    };

  evalFirecrawl =
    firecrawlCfg:
    lib.evalModules {
      specialArgs = { inherit pkgs; };
      modules = [
        ../modules/nixos/firecrawl.nix
        assertionStub
        (
          { lib, ... }:
          {
            options = {
              users.users = mkAnyOption { };
              users.groups = mkAnyOption { };
              services = {
                redis.servers = mkAnyOption { };
                rabbitmq = mkAnyOption { };
                postgresql = lib.mkOption {
                  type = lib.types.submodule {
                    freeformType = lib.types.attrsOf lib.types.anything;
                    options.package = lib.mkOption {
                      type = lib.types.anything;
                      default = pkgs.postgresql;
                    };
                  };
                  default = { };
                };
              };
              systemd.services = mkAnyOption { };
            };
            config.services.firecrawl = {
              enable = true;
              package = pkgs.firecrawl;
            }
            // firecrawlCfg;
          }
        )
      ];
    };

  evalHindsight =
    hindsightCfg:
    lib.evalModules {
      specialArgs = { inherit pkgs; };
      modules = [
        ../modules/nixos/hindsight.nix
        assertionStub
        (
          { lib, ... }:
          {
            options = {
              users.users = mkAnyOption { };
              users.groups = mkAnyOption { };
              systemd = {
                tmpfiles.rules = lib.mkOption {
                  type = lib.types.listOf lib.types.str;
                  default = [ ];
                };
                services = mkAnyOption { };
              };
              networking.firewall.allowedTCPPorts = lib.mkOption {
                type = lib.types.listOf lib.types.port;
                default = [ ];
              };
            };
            config.services.hindsight = {
              enable = true;
              package = pkgs.hindsight;
              databaseUrl = "postgresql://hindsight@127.0.0.1:5432/hindsight";
              llmApiKeyFile = "/run/keys/hindsight-llm";
              embeddingsOpenAIApiKeyFile = "/run/keys/hindsight-embeddings";
            }
            // hindsightCfg;
          }
        )
      ];
    };

  evalHomerEntries =
    homerCfg:
    lib.evalModules {
      modules = [
        ../modules/nixos/homer-entries.nix
        assertionStub
        (
          { lib, ... }:
          {
            options.services.homer = {
              enable = lib.mkOption {
                type = lib.types.bool;
                default = true;
              };
              settings.services = lib.mkOption {
                type = lib.types.listOf lib.types.anything;
                default = [ ];
              };
            };
            config.services.homer = homerCfg;
          }
        )
      ];
    };

  evalBootstrap =
    extraConfig:
    lib.evalModules {
      modules = [
        ../modules/nixos/bootstrap.nix
        assertionStub
        extraConfig
      ];
    };

  evalRollback =
    {
      modules,
      extraConfig ? { },
    }:
    lib.evalModules {
      specialArgs = { inherit pkgs; };
      modules = modules ++ [
        assertionStub
        (
          { lib, ... }:
          {
            options = {
              boot = {
                zfs.package = lib.mkOption {
                  type = lib.types.anything;
                  default = pkgs.zfs;
                };
                initrd.systemd = {
                  enable = lib.mkOption {
                    type = lib.types.bool;
                    default = false;
                  };
                  services = mkAnyOption { };
                };
              };
              systemd.shutdownRamfs = {
                contents = mkAnyOption { };
                storePaths = lib.mkOption {
                  type = lib.types.listOf lib.types.str;
                  default = [ ];
                };
              };
            };
          }
        )
        extraConfig
      ];
    };

  evalBackupTarget =
    targetCfg:
    lib.evalModules {
      specialArgs = {
        inherit pkgs;
        self = toString ../.;
      };
      modules = [
        ../profiles/nixos/zfs/backupTarget.nix
        assertionStub
        (
          { lib, ... }:
          {
            options = {
              environment = {
                systemPackages = lib.mkOption {
                  type = lib.types.listOf lib.types.anything;
                  default = [ ];
                };
                persistence = mkAnyOption { };
              };
              services.sanoid = {
                enable = lib.mkOption {
                  type = lib.types.bool;
                  default = false;
                };
                templates = mkAnyOption { };
                datasets = mkAnyOption { };
              };
              users.users = mkAnyOption { };
              users.groups = mkAnyOption { };
              systemd.services = mkAnyOption { };
            };
            config.services.zfsBackup.target = {
              enable = true;
            }
            // targetCfg;
          }
        )
      ];
    };

  evalBackupSource =
    {
      networkManagerEnable ? false,
      sourceCfg ? { },
    }:
    lib.evalModules {
      specialArgs = {
        inherit pkgs;
        self = toString ../.;
      };
      modules = [
        ../profiles/nixos/zfs/backupSource.nix
        assertionStub
        (
          { lib, ... }:
          {
            options = {
              networking.networkmanager.enable = lib.mkOption {
                type = lib.types.bool;
                default = networkManagerEnable;
              };
              environment.systemPackages = lib.mkOption {
                type = lib.types.listOf lib.types.anything;
                default = [ ];
              };
              services = {
                sanoid = {
                  enable = lib.mkOption {
                    type = lib.types.bool;
                    default = false;
                  };
                  templates = mkAnyOption { };
                  datasets = mkAnyOption { };
                };
                syncoid = mkAnyOption { };
              };
              programs.ssh.knownHosts = mkAnyOption { };
              systemd.services = mkAnyOption { };
            };
            config.services.zfsBackup.source = {
              enable = true;
              sshKey = "/run/keys/syncoid";
              datasets."zroot/safe".target = "syncoid@backup:zsafe/backups/host";
            }
            // sourceCfg;
          }
        )
      ];
    };

  strataStubs =
    { lib, ... }:
    {
      options = {
        environment.systemPackages = lib.mkOption {
          type = lib.types.listOf lib.types.anything;
          default = [ ];
        };
        fileSystems = mkAnyOption { };
        hardware.nvidia.package = lib.mkOption {
          type = lib.types.anything;
          default = pkgs.emptyDirectory;
        };
        services.logrotate.settings = mkAnyOption { };
        systemd = {
          services = mkAnyOption { };
          tmpfiles.rules = lib.mkOption {
            type = lib.types.listOf lib.types.str;
            default = [ ];
          };
        };
      };
    };

  evalStrata =
    strataCfg:
    lib.evalModules {
      specialArgs = { inherit pkgs; };
      modules = [
        ../profiles/nixos/strata.nix
        assertionStub
        strataStubs
        {
          services.tiberius-strata = {
            enable = true;
            package = pkgs.emptyDirectory;
            mmapExperts = false;
          }
          // strataCfg;
        }
      ];
    };

  evalStrataTelemetry =
    {
      strataCfg ? {
        enable = true;
      },
      telemetryCfg ? { },
    }:
    lib.evalModules {
      specialArgs = { inherit pkgs; };
      modules = [
        ../profiles/nixos/strata.nix
        ../profiles/nixos/strata-telemetry.nix
        assertionStub
        strataStubs
        {
          services.tiberius-strata = {
            package = pkgs.emptyDirectory;
            mmapExperts = false;
          }
          // strataCfg;
          services.tiberius-strata-telemetry = {
            enable = true;
          }
          // telemetryCfg;
        }
      ];
    };

  evalQwen38 =
    {
      videoDrivers ? [ "nvidia" ],
      qwenCfg ? { },
    }:
    lib.evalModules {
      specialArgs = {
        pkgs = pkgs // {
          qwen38-sm75 = {
            override = _: pkgs.emptyDirectory;
          };
        };
      };
      modules = [
        ../profiles/nixos/tiberius-qwen38.nix
        assertionStub
        (
          { lib, ... }:
          {
            options = {
              environment.systemPackages = lib.mkOption {
                type = lib.types.listOf lib.types.anything;
                default = [ ];
              };
              hardware.nvidia.package = lib.mkOption {
                type = lib.types.anything;
                default = pkgs.emptyDirectory;
              };
              services.xserver.videoDrivers = lib.mkOption {
                type = lib.types.listOf lib.types.str;
                default = videoDrivers;
              };
              systemd.services = mkAnyOption { };
            };
            config.services.tiberius-qwen38 = {
              enable = true;
            }
            // qwenCfg;
          }
        )
      ];
    };

  evalHomeAssistant =
    haCfg:
    lib.evalModules {
      modules = [
        ../profiles/nixos/home-assistant.nix
        assertionStub
        (
          { lib, ... }:
          {
            options = {
              networking.hostName = lib.mkOption {
                type = lib.types.str;
                default = "pius";
              };
              services = {
                nginx.virtualHosts = mkAnyOption { };
                home-assistant = mkAnyOption { };
                homer.entries = lib.mkOption {
                  type = lib.types.listOf lib.types.anything;
                  default = [ ];
                };
              };
              environment.persistence = mkAnyOption { };
            };
            config.cjv.homeAssistant = haCfg;
          }
        )
      ];
    };

  evalDarwinBackups =
    backupCfg:
    lib.evalModules {
      specialArgs = {
        inherit pkgs;
        self = toString ../.;
      };
      modules = [
        ../profiles/nixos/darwin-file-backups.nix
        assertionStub
        (
          { lib, ... }:
          {
            options = {
              environment.systemPackages = lib.mkOption {
                type = lib.types.listOf lib.types.anything;
                default = [ ];
              };
              services.sanoid = {
                enable = lib.mkOption {
                  type = lib.types.bool;
                  default = false;
                };
                templates = mkAnyOption { };
                datasets = mkAnyOption { };
              };
              systemd = {
                services = mkAnyOption { };
                tmpfiles.rules = lib.mkOption {
                  type = lib.types.listOf lib.types.str;
                  default = [ ];
                };
              };
            };
            config.cjv.storage.pius.darwinFileBackups = backupCfg;
          }
        )
      ];
    };

  evalSamba =
    {
      sambaCfg ? { },
      extraConfig ? { },
    }:
    lib.evalModules {
      specialArgs = { inherit pkgs; };
      modules = [
        ../profiles/nixos/samba.nix
        assertionStub
        (
          { lib, ... }:
          {
            options = {
              services = {
                samba = lib.mkOption {
                  type = lib.types.submodule {
                    freeformType = lib.types.attrsOf lib.types.anything;
                    options.openFirewall = lib.mkOption {
                      type = lib.types.bool;
                      default = false;
                    };
                  };
                  default = { };
                };
                samba-wsdd = mkAnyOption { };
                avahi = mkAnyOption { };
              };
              fileSystems = mkAnyOption { };
              systemd = {
                services = mkAnyOption { };
                tmpfiles.rules = lib.mkOption {
                  type = lib.types.listOf lib.types.str;
                  default = [ ];
                };
              };
              users.users = mkAnyOption { };
              environment.persistence = mkAnyOption { };
            };
            config.cjv.storage.pius.samba = sambaCfg;
          }
        )
        extraConfig
      ];
    };

  evalTuringUnlock =
    {
      hostModDirVersion ? "6.18.54",
      turingCfg ? { },
    }:
    lib.evalModules {
      specialArgs = {
        pkgs = pkgs // {
          callPackage = _: _: {
            firmware = pkgs.emptyDirectory;
            module = pkgs.emptyDirectory;
            nvVersion = "610.43.03";
            firmwareFiles = [ "gsp.bin" ];
          };
          linuxPackages.kernel.modDirVersion = "6.18.54";
        };
      };
      modules = [
        ../profiles/nixos/turing-unlock.nix
        assertionStub
        (
          { lib, ... }:
          {
            options = {
              hardware.firmware = lib.mkOption {
                type = lib.types.listOf lib.types.anything;
                default = [ ];
              };
              boot = {
                kernelPackages.kernel.modDirVersion = lib.mkOption {
                  type = lib.types.str;
                  default = hostModDirVersion;
                };
                extraModulePackages = lib.mkOption {
                  type = lib.types.listOf lib.types.anything;
                  default = [ ];
                };
                initrd = {
                  kernelModules = lib.mkOption {
                    type = lib.types.listOf lib.types.str;
                    default = [ ];
                  };
                  extraFirmwarePaths = lib.mkOption {
                    type = lib.types.listOf lib.types.str;
                    default = [ ];
                  };
                };
                kernelParams = lib.mkOption {
                  type = lib.types.listOf lib.types.str;
                  default = [ ];
                };
              };
            };
            config.hardware.turingUnlock = {
              enable = true;
            }
            // turingCfg;
          }
        )
      ];
    };

  validPalette = {
    bg = "282828";
    fg = "ebdbb2";
    softFg = "d4be98";
    border = "a89984";
    accent = "d79921";
    info = "458588";
    warning = "d6995c";
    critical = "fb4934";
  };

  validAppNames = {
    foot = "gruvbox-dark";
    ghostty = "Gruvbox Dark Hard";
    helix = "gruvbox_dark_hard";
    opencode = "gruvbox";
    vscodeDark = "Gruvbox Dark Hard";
    vscodeLight = "Gruvbox Light Hard";
    zellij = "gruvbox-dark";
  };

  # zfsRemoteUnlock fixtures
  zfsUnlockValid = evalZfsRemoteUnlock {
    cjv.zfsRemoteUnlock = {
      enable = true;
      hostKeyFile = "/etc/initrd-hostkey";
      authorizedKeys = [ "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITest test@host" ];
      driver = "virtio_net";
      static = {
        enable = true;
        address = "192.0.2.10";
        gateway = "192.0.2.1";
        netmask = "255.255.255.0";
        interface = "ens3";
      };
    };
  };
  zfsUnlockNoHostKey = evalZfsRemoteUnlock {
    cjv.zfsRemoteUnlock = {
      enable = true;
      authorizedKeys = [ "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITest test@host" ];
    };
  };
  zfsUnlockNoKeys = evalZfsRemoteUnlock {
    cjv.zfsRemoteUnlock = {
      enable = true;
      hostKeyFile = "/etc/initrd-hostkey";
    };
  };
  zfsUnlockIncompleteStatic = evalZfsRemoteUnlock {
    cjv.zfsRemoteUnlock = {
      enable = true;
      hostKeyFile = "/etc/initrd-hostkey";
      authorizedKeys = [ "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITest test@host" ];
      static = {
        enable = true;
        address = "192.0.2.10";
      };
    };
  };
  zfsUnlockEmptyDriver = evalZfsRemoteUnlock {
    cjv.zfsRemoteUnlock = {
      enable = true;
      driver = "";
    };
  };
  zfsUnlockBadStaticAddress = evalZfsRemoteUnlock {
    cjv.zfsRemoteUnlock = {
      enable = true;
      static = {
        enable = true;
        address = "not-an-ip";
      };
    };
  };

  # colorscheme fixtures
  colorschemeValid = evalColorscheme {
    graphical.theme = {
      name = "gruvbox";
      wallpaper = ../profiles/nixos/graphical/themes/gruvbox.jpg;
      palette = validPalette;
      appNames = validAppNames;
    };
  };
  colorschemeEmptyName = evalColorscheme {
    graphical.theme.name = "";
  };
  colorschemeHashPrefixHex = evalColorscheme {
    graphical.theme.palette = validPalette // {
      bg = "#282828";
    };
  };
  colorschemeNonHex = evalColorscheme {
    graphical.theme.palette = validPalette // {
      fg = "zzzzzz";
    };
  };
  colorschemeEmptyAppName = evalColorscheme {
    graphical.theme.appNames = validAppNames // {
      foot = "";
    };
  };

  # defaultTerminal fixtures
  terminalValidFoot = evalDefaultTerminal { };
  terminalValidGhostty = evalDefaultTerminal { graphical.defaultTerminal = "ghostty"; };
  terminalInvalid = evalDefaultTerminal { graphical.defaultTerminal = "xterm-unsupported"; };

  # firecrawl new-guard fixtures
  firecrawlValid = evalFirecrawl {
    logLevel = "warn";
    postgresql.user = "firecrawl_app";
    environment = {
      ALLOW_LOCAL_WEBHOOKS = false;
    };
  };
  firecrawlNullLogLevel = evalFirecrawl {
    logLevel = null;
  };
  firecrawlBadLogLevel = evalFirecrawl {
    logLevel = "verbose-invalid";
  };
  firecrawlBadPgUser = evalFirecrawl {
    postgresql.user = "firecrawl; DROP TABLE nuq;";
  };
  firecrawlOwnedEnvOverride = evalFirecrawl {
    environment = {
      HOST = "0.0.0.0";
      NUQ_POD_NAME = "override";
    };
  };
  firecrawlBadPublicUrl = evalFirecrawl {
    publicUrl = "https://firecrawl.example.invalid";
  };
  firecrawlBadRedisUrl = evalFirecrawl {
    redis.url = "http://127.0.0.1:6379";
  };

  # hindsight provider fixtures
  hindsightValidDefault = evalHindsight { };
  hindsightValidOpenRouter = evalHindsight {
    llmProvider = "openrouter";
    embeddingsProvider = "tei";
  };
  hindsightEmptyLlmProvider = evalHindsight {
    llmProvider = "";
  };
  hindsightInvalidEmbeddingsProvider = evalHindsight {
    embeddingsProvider = "bad provider";
  };
  hindsightBadTenantExt = evalHindsight {
    tenantExtension = "not-a-dotted-extension";
  };

  # homer-entries fixtures
  homerValid = evalHomerEntries {
    entries = [
      {
        name = "Firecrawl";
        url = "https://firecrawl.example.invalid";
        logo = "";
        group = "ai";
      }
      {
        name = "Local Tool";
        url = "http://127.0.0.1:8080/ui";
        group = "services";
      }
      {
        name = "Firecrawl";
        url = "https://firecrawl-alt.example.invalid";
        group = "services";
      }
    ];
  };
  homerEmptyName = evalHomerEntries {
    entries = [
      {
        name = "";
        url = "https://example.invalid";
        group = "services";
      }
    ];
  };
  homerEmptyGroup = evalHomerEntries {
    entries = [
      {
        name = "BadGroup";
        url = "https://example.invalid";
        group = "";
      }
    ];
  };
  homerBadUrlScheme = evalHomerEntries {
    entries = [
      {
        name = "Bad";
        url = "javascript:alert(1)";
        group = "services";
      }
    ];
  };
  homerDuplicateInGroup = evalHomerEntries {
    entries = [
      {
        name = "Sonarr";
        url = "https://sonarr-a.example.invalid";
        group = "arr";
      }
      {
        name = "Sonarr";
        url = "https://sonarr-b.example.invalid";
        group = "arr";
      }
    ];
  };

  # bootstrap fixtures
  bootstrapNull = evalBootstrap { };
  bootstrapValidSha512 = evalBootstrap {
    cjv.bootstrap.initialHashedPassword = "$6$rounds=50000$saltsalt$hashedpasswordvalue";
  };
  bootstrapValidYescrypt = evalBootstrap {
    cjv.bootstrap.initialHashedPassword = "$y$j9T$saltsalt$hashedpasswordvalue";
  };
  bootstrapPlaintext = evalBootstrap {
    cjv.bootstrap.initialHashedPassword = "not-a-hash";
  };
  bootstrapTruncatedHash = evalBootstrap {
    cjv.bootstrap.initialHashedPassword = "$6$onlysalt";
  };
  bootstrapShadowColon = evalBootstrap {
    cjv.bootstrap.initialHashedPassword = "$6$salt$hash:0:0";
  };
  bootstrapEmptyPassword = evalBootstrap {
    cjv.bootstrap.initialHashedPassword = "";
  };

  moduleFailures =
    # zfsRemoteUnlock
    lib.optional (
      !(allAssertionsPass zfsUnlockValid)
    ) "zfsRemoteUnlock valid config must pass assertions"
    ++ lib.optional (
      !(hasFailedAssertion "hostKeyFile" zfsUnlockNoHostKey)
    ) "zfsRemoteUnlock must fail assertion when hostKeyFile is null"
    ++ lib.optional (
      !(hasFailedAssertion "authorizedKeys" zfsUnlockNoKeys)
    ) "zfsRemoteUnlock must fail assertion when authorizedKeys is empty"
    ++ lib.optional (
      !(hasFailedAssertion "static requires non-empty" zfsUnlockIncompleteStatic)
    ) "zfsRemoteUnlock must fail assertion when static fields are missing"
    ++ lib.optional (
      !(evalFails zfsUnlockEmptyDriver.config.cjv.zfsRemoteUnlock.driver)
    ) "zfsRemoteUnlock must reject empty driver string"
    ++ lib.optional (
      !(evalFails zfsUnlockBadStaticAddress.config.cjv.zfsRemoteUnlock.static.address)
    ) "zfsRemoteUnlock must reject malformed static IPv4 address"
    ++ lib.optional (!(allAssertionsPass hosts.hadrianus)) "hosts.hadrianus must pass all assertions"
    ++ lib.optional (!(allAssertionsPass hosts.trajanus)) "hosts.trajanus must pass all assertions"
    # colorscheme
    ++ lib.optional (
      !(allAssertionsPass colorschemeValid)
    ) "colorscheme valid config must pass assertions"
    ++ lib.optional (
      colorschemeValid.config.graphical.theme.palette.bg != "282828"
    ) "colorscheme must preserve valid 6-char hex palette colors"
    ++ lib.optional (
      !(hasFailedAssertion "graphical.theme.name" colorschemeEmptyName)
    ) "colorscheme must reject empty theme name"
    ++ lib.optional (
      !(evalFails colorschemeHashPrefixHex.config.graphical.theme.palette.bg)
    ) "colorscheme must reject #-prefixed palette color"
    ++ lib.optional (
      !(evalFails colorschemeNonHex.config.graphical.theme.palette.fg)
    ) "colorscheme must reject non-hex palette color"
    ++ lib.optional (
      !(evalFails colorschemeEmptyAppName.config.graphical.theme.appNames.foot)
    ) "colorscheme must reject empty appNames entry"
    ++ lib.optional (
      hosts.trajanus.config.graphical.theme.palette.bg != "282828"
    ) "hosts.trajanus colorscheme palette must evaluate cleanly"
    # defaultTerminal
    ++ lib.optional (
      terminalValidFoot.config.graphical.defaultTerminal != "foot"
    ) "defaultTerminal must default to foot"
    ++ lib.optional (
      terminalValidGhostty.config.graphical.defaultTerminal != "ghostty"
    ) "defaultTerminal must accept ghostty"
    ++ lib.optional (
      !(evalFails terminalInvalid.config.graphical.defaultTerminal)
    ) "defaultTerminal must reject unsupported terminal values"
    ++ lib.optional (
      hosts.trajanus.config.graphical.defaultTerminal != "ghostty"
    ) "hosts.trajanus defaultTerminal must remain ghostty"
    # firecrawl
    ++ lib.optional (!(allAssertionsPass firecrawlValid)) "firecrawl valid config must pass assertions"
    ++ lib.optional (!(allAssertionsPass firecrawlNullLogLevel)) "firecrawl must allow null logLevel"
    ++ lib.optional (
      !(evalFails firecrawlBadLogLevel.config.services.firecrawl.logLevel)
    ) "firecrawl must reject invalid logLevel enum values"
    ++ lib.optional (
      !(hasFailedAssertion "postgresql.user" firecrawlBadPgUser)
    ) "firecrawl must reject unsafe SQL identifier in postgresql.user"
    ++ lib.optional (
      !(hasFailedAssertion "module-owned environment keys" firecrawlOwnedEnvOverride)
    ) "firecrawl must reject overrides of module-owned environment keys"
    ++ lib.optional (
      !(evalFails firecrawlBadPublicUrl.config.services.firecrawl.publicUrl)
    ) "firecrawl must reject publicUrl containing scheme or invalid characters"
    ++ lib.optional (
      !(evalFails firecrawlBadRedisUrl.config.services.firecrawl.redis.url)
    ) "firecrawl must reject non-redis:// external Redis URL"
    # hindsight
    ++ lib.optional (
      !(allAssertionsPass hindsightValidDefault)
    ) "hindsight valid default config must pass assertions"
    ++ lib.optional (
      !(allAssertionsPass hindsightValidOpenRouter)
    ) "hindsight must remain compatible with upstream provider names"
    ++ lib.optional (
      !(evalFails hindsightEmptyLlmProvider.config.services.hindsight.llmProvider)
    ) "hindsight must reject empty llmProvider"
    ++ lib.optional (
      !(evalFails hindsightInvalidEmbeddingsProvider.config.services.hindsight.embeddingsProvider)
    ) "hindsight must reject whitespace/invalid embeddingsProvider"
    ++ lib.optional (
      !(evalFails hindsightBadTenantExt.config.services.hindsight.tenantExtension)
    ) "hindsight must reject malformed tenantExtension module:Class path"
    # homer-entries
    ++ lib.optional (!(allAssertionsPass homerValid)) "homer-entries valid config must pass assertions"
    ++ lib.optional (
      (builtins.head homerValid.config.services.homer.settings.services).name != "AI"
    ) "homer-entries must preserve groupOrder/groupLabels ordering"
    ++ lib.optional (
      (builtins.head (builtins.head homerValid.config.services.homer.settings.services).items) ? logo
    ) "homer-entries must strip empty logo strings"
    ++ lib.optional (
      !(evalFails homerEmptyName.config.services.homer.entries)
    ) "homer-entries must reject empty entry name"
    ++ lib.optional (
      !(evalFails homerEmptyGroup.config.services.homer.entries)
    ) "homer-entries must reject empty entry group"
    ++ lib.optional (
      !(evalFails homerBadUrlScheme.config.services.homer.entries)
    ) "homer-entries must reject non-http(s) url schemes"
    ++ lib.optional (
      !(hasFailedAssertion "duplicate entry names" homerDuplicateInGroup)
    ) "homer-entries must reject duplicate names within a group"
    ++ lib.optional (!(allAssertionsPass hosts.pius)) "hosts.pius must pass all assertions"
    ++ lib.optional (
      hosts.pius.config.services.homer.settings.services == [ ]
    ) "hosts.pius must render non-empty Homer services"
    # bootstrap
    ++ lib.optional (
      !(allAssertionsPass bootstrapNull) || bootstrapNull.config.warnings != [ ]
    ) "bootstrap null default must pass assertions without warnings"
    ++ lib.optional (
      !(allAssertionsPass bootstrapValidSha512) || bootstrapValidSha512.config.warnings == [ ]
    ) "bootstrap valid SHA-512 hash must pass assertions and emit reminder warning"
    ++ lib.optional (
      !(allAssertionsPass bootstrapValidYescrypt)
    ) "bootstrap valid yescrypt hash must pass assertions"
    ++ lib.optional (
      !(hasFailedAssertion "crypt(3)" bootstrapPlaintext)
    ) "bootstrap must reject plaintext password"
    ++ lib.optional (
      !(hasFailedAssertion "crypt(3)" bootstrapTruncatedHash)
    ) "bootstrap must reject truncated crypt hash"
    ++ lib.optional (
      !(hasFailedAssertion "crypt(3)" bootstrapShadowColon)
    ) "bootstrap must reject shadow-colon injection"
    ++ lib.optional (
      !(evalFails bootstrapEmptyPassword.config.cjv.bootstrap.initialHashedPassword)
    ) "bootstrap must reject empty initialHashedPassword";

  # rollback-zfs-boot & rollback-zfs-shutdown fixtures
  bootRollbackValid = evalRollback {
    modules = [ ../profiles/nixos/impermanence/rollback-zfs-boot.nix ];
    extraConfig.cjv.impermanence.zfsBootRollback.rootDataset = "zroot/local/root";
  };
  bootRollbackDisabled = evalRollback {
    modules = [ ../profiles/nixos/impermanence/rollback-zfs-boot.nix ];
  };
  bootRollbackEmptyDataset = evalRollback {
    modules = [ ../profiles/nixos/impermanence/rollback-zfs-boot.nix ];
    extraConfig.cjv.impermanence.zfsBootRollback.rootDataset = "";
  };
  bootRollbackPoolOnlyDataset = evalRollback {
    modules = [ ../profiles/nixos/impermanence/rollback-zfs-boot.nix ];
    extraConfig.cjv.impermanence.zfsBootRollback.rootDataset = "zroot";
  };
  bootRollbackMismatchedSnapshot = evalRollback {
    modules = [ ../profiles/nixos/impermanence/rollback-zfs-boot.nix ];
    extraConfig.cjv.impermanence.zfsBootRollback = {
      rootDataset = "zroot/local/root";
      blankSnapshot = "other/root@blank";
    };
  };
  bootRollbackSnapshotWithoutDataset = evalRollback {
    modules = [ ../profiles/nixos/impermanence/rollback-zfs-boot.nix ];
    extraConfig.cjv.impermanence.zfsBootRollback.blankSnapshot = "zroot/local/root@blank";
  };
  shutdownRollbackValid = evalRollback {
    modules = [ ../profiles/nixos/impermanence/rollback-zfs-shutdown.nix ];
  };
  shutdownRollbackBadSnapshot = evalRollback {
    modules = [ ../profiles/nixos/impermanence/rollback-zfs-shutdown.nix ];
    extraConfig.cjv.impermanence.zfsShutdownRollback.blankSnapshot = "not-a-snapshot";
  };
  rollbackBothActive = evalRollback {
    modules = [
      ../profiles/nixos/impermanence/rollback-zfs-boot.nix
      ../profiles/nixos/impermanence/rollback-zfs-shutdown.nix
    ];
    extraConfig.cjv.impermanence.zfsBootRollback.rootDataset = "zroot/local/root";
  };
  rollbackBootDisabledWithShutdown = evalRollback {
    modules = [
      ../profiles/nixos/impermanence/rollback-zfs-boot.nix
      ../profiles/nixos/impermanence/rollback-zfs-shutdown.nix
    ];
  };
  hadrianusWithShutdownConflict = hosts.hadrianus.extendModules {
    modules = [ ../profiles/nixos/impermanence/rollback-zfs-shutdown.nix ];
  };

  # backupTarget fixtures
  backupTargetValid = evalBackupTarget {
    sshPublicKeys = [ "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITest syncoid@source" ];
    dataset = "zsafe/backups";
    mountpoint = "/mnt/backups";
  };
  backupTargetQuoted = evalBackupTarget {
    sshPublicKeys = [ "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITest syncoid@source" ];
    dataset = "zsafe/my backups";
    mountpoint = "/mnt/my backups";
  };
  backupTargetNoKeys = evalBackupTarget { };
  backupTargetEmptyDataset = evalBackupTarget {
    sshPublicKeys = [ "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITest syncoid@source" ];
    dataset = "";
  };
  backupTargetRelativeMountpoint = evalBackupTarget {
    sshPublicKeys = [ "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITest syncoid@source" ];
    mountpoint = "mnt/backups";
  };
  backupTargetQuotedScript =
    backupTargetQuoted.config.systemd.services.syncoid-permissions.script or "";
  piusBackupTargetScript = hosts.pius.config.systemd.services.syncoid-permissions.script or "";

  # backupSource fixtures
  backupSourceNetworkd = evalBackupSource { networkManagerEnable = false; };
  backupSourceNetworkManager = evalBackupSource { networkManagerEnable = true; };
  backupSourceEmptyDatasets = evalBackupSource {
    sourceCfg.datasets = lib.mkForce { };
  };
  backupSourceBadBookmark = evalBackupSource {
    sourceCfg = {
      snapshotMode = "ephemeral";
      createBookmark = true;
    };
  };
  backupSourceBadKeepSnaps = evalBackupSource {
    sourceCfg = {
      snapshotMode = "existing";
      keepSyncSnapshots = true;
    };
  };
  backupSourceBadTarget = evalBackupSource {
    sourceCfg.datasets."zroot/safe".target = "not-a-syncoid-target";
  };
  backupSourceBadSendOpts = evalBackupSource {
    sourceCfg.datasets."zroot/safe".sendOptions = "w; rm -rf /";
  };
  trajanusSyncoidUnit = hosts.trajanus.config.systemd.units."syncoid-zroot-safe.service".text or "";
  hadrianusSyncoidUnit = hosts.hadrianus.config.systemd.units."syncoid-zroot-safe.service".text or "";

  # strata fixtures
  strataValid = evalStrata { };
  strataHostTierNoMmap = evalStrata {
    hostTierGib = 16.0;
    mmapExperts = false;
  };
  strataPortCollision = evalStrata { port = 8081; };
  strataPrivPort = evalStrata { port = 80; };
  strataZeroContext = evalStrata { context = 0; };
  strataNegHostTier = evalStrata { hostTierGib = -1.0; };
  strataHostTierAndMmap = evalStrata {
    hostTierGib = 16.0;
    mmapExperts = true;
  };
  strataParallelGt1 = evalStrata { parallel = 2; };
  strataFormatWithoutMount = evalStrata {
    formatOptane = true;
    mountOptane = false;
  };
  strataFormatWithMount = evalStrata {
    formatOptane = true;
    mountOptane = true;
  };
  strataRelativeDataDir = evalStrata { dataDir = "optane/strata"; };
  strataSpaceStateDir = evalStrata { stateDir = "/persist/strata dir"; };
  strataSpecialStateDir = evalStrata { stateDir = "/persist/strata$lane"; };
  strataValidLease = strataValid.config.systemd.services.tiberius-strata-lease;

  # strata-telemetry fixtures
  telemetryValid = evalStrataTelemetry { };
  telemetryCustomPort = evalStrataTelemetry {
    strataCfg = {
      enable = true;
      upstreamPort = 18081;
    };
  };
  telemetryWithoutStrata = evalStrataTelemetry {
    strataCfg.enable = false;
  };
  telemetryBadIntervalMin = evalStrataTelemetry {
    telemetryCfg.interval = "1m";
  };
  telemetryBadIntervalZero = evalStrataTelemetry {
    telemetryCfg.interval = "0s";
  };
  telemetryRelativeDataDir = evalStrataTelemetry {
    telemetryCfg.dataDir = "persist/metrics";
  };

  # tiberius-qwen38 fixtures
  qwen38Valid = evalQwen38 { };
  qwen38NoNvidia = evalQwen38 { videoDrivers = [ ]; };
  qwen38MainSvc = qwen38Valid.config.systemd.services.tiberius-qwen38;
  qwen38UncensoredSvc = qwen38Valid.config.systemd.services.tiberius-qwen38-uncensored;

  # home-assistant fixtures
  haValid = evalHomeAssistant { };
  haValidAllInterfaces = evalHomeAssistant {
    serverHost = [
      "0.0.0.0"
      "::"
    ];
  };
  haBadDomainScheme = evalHomeAssistant { domain = "https://ha.vaz.ovh"; };
  haBadDomainSpace = evalHomeAssistant { domain = "ha bad.vaz.ovh"; };
  haEmptyHomerName = evalHomeAssistant { homerName = ""; };
  haBadServerHost = evalHomeAssistant { serverHost = "::1"; };
  haMissingTrustedProxy = evalHomeAssistant { trustedProxies = [ "10.0.0.1" ]; };
  haClobberHttpPort = evalHomeAssistant { extraConfig.http.server_port = 9999; };
  haClobberHttpHost = evalHomeAssistant { extraConfig.http.server_host = "::1"; };

  # darwin-file-backups fixtures
  darwinBackupsValid = evalDarwinBackups { };
  darwinBackupsScript =
    darwinBackupsValid.config.systemd.services.darwin-file-backups-dataset.script or "";
  darwinBackupsSpecialMount = evalDarwinBackups { mountpoint = "/mnt/mac-backups$test"; };
  darwinBackupsSpecialScript =
    darwinBackupsSpecialMount.config.systemd.services.darwin-file-backups-dataset.script or "";
  darwinBackupsPoolOnly = evalDarwinBackups { dataset = "zsafe"; };
  darwinBackupsRelMount = evalDarwinBackups { mountpoint = "mnt/mac-backups"; };
  darwinBackupsEmptyHosts = evalDarwinBackups { hosts = [ ]; };
  darwinBackupsSlashHost = evalDarwinBackups { hosts = [ "air/evil" ]; };
  darwinBackupsDotDotHost = evalDarwinBackups { hosts = [ ".." ]; };
  darwinBackupsDupHosts = evalDarwinBackups {
    hosts = [
      "air"
      "air"
    ];
  };

  # samba fixtures
  sambaValid = evalSamba { };
  sambaQuotaScript = sambaValid.config.systemd.services.zfs-timemachine-quota.script or "";
  sambaBadDataset = evalSamba { sambaCfg.privateDataset = "zsafe"; };
  sambaBadPath = evalSamba { sambaCfg.privatePath = "mnt/samba"; };
  sambaSameDataset = evalSamba { sambaCfg.timeMachineDataset = "zsafe/samba"; };
  sambaSamePath = evalSamba { sambaCfg.timeMachinePath = "/mnt/samba/private"; };
  sambaOpenFirewall = evalSamba {
    extraConfig.services.samba.openFirewall = true;
  };

  # turing-unlock fixtures
  turingValidBdf = evalTuringUnlock { };
  turingValidAll = evalTuringUnlock { turingCfg.targets = [ "all" ]; };
  turingBadTarget = evalTuringUnlock { turingCfg.targets = [ "17:00.0" ]; };
  turingEmptyTargets = evalTuringUnlock { turingCfg.targets = [ ]; };
  turingAllWithBdf = evalTuringUnlock {
    turingCfg.targets = [
      "all"
      "0000:17:00.0"
    ];
  };
  turingDupTarget = evalTuringUnlock {
    turingCfg.targets = [
      "0000:17:00.0"
      "0000:17:00.0"
    ];
  };
  turingVermagicMismatch = evalTuringUnlock { hostModDirVersion = "6.19.0"; };

  profileFailures =
    # impermanence rollback
    lib.optional (
      !(allAssertionsPass bootRollbackValid)
    ) "rollback-zfs-boot valid config must pass assertions"
    ++ lib.optional (
      !(allAssertionsPass bootRollbackDisabled)
    ) "rollback-zfs-boot disabled (null rootDataset) must pass assertions"
    ++ lib.optional (
      !(evalFails bootRollbackEmptyDataset.config.cjv.impermanence.zfsBootRollback.rootDataset)
    ) "rollback-zfs-boot must reject empty rootDataset"
    ++ lib.optional (
      !(evalFails bootRollbackPoolOnlyDataset.config.cjv.impermanence.zfsBootRollback.rootDataset)
    ) "rollback-zfs-boot must reject pool-only rootDataset"
    ++ lib.optional (
      !(hasFailedAssertion "blankSnapshot" bootRollbackMismatchedSnapshot)
    ) "rollback-zfs-boot must reject blankSnapshot from another dataset"
    ++ lib.optional (
      !(hasFailedAssertion "blankSnapshot" bootRollbackSnapshotWithoutDataset)
    ) "rollback-zfs-boot must reject blankSnapshot when rootDataset is null"
    ++ lib.optional (
      !(allAssertionsPass shutdownRollbackValid)
    ) "rollback-zfs-shutdown default config must pass assertions"
    ++ lib.optional (
      !(evalFails shutdownRollbackBadSnapshot.config.cjv.impermanence.zfsShutdownRollback.blankSnapshot)
    ) "rollback-zfs-shutdown must reject invalid blankSnapshot"
    ++ lib.optional (
      !(hasFailedAssertion "cannot both be active simultaneously" rollbackBothActive)
    ) "rollback-zfs-boot and rollback-zfs-shutdown must reject simultaneous activation"
    ++ lib.optional (
      !(allAssertionsPass rollbackBootDisabledWithShutdown)
    ) "rollback-zfs-shutdown must allow rollback-zfs-boot import when rootDataset is null"
    ++ lib.optional (
      !(hasFailedAssertion "cannot both be active simultaneously" hadrianusWithShutdownConflict)
    ) "hosts.hadrianus + rollback-zfs-shutdown must fail mutual-exclusion assertion"
    ++ lib.optional (!(allAssertionsPass hosts.julius)) "hosts.julius must pass all assertions"
    ++ lib.optional (!(allAssertionsPass hosts.tiberius)) "hosts.tiberius must pass all assertions"
    # backupTarget
    ++ lib.optional (
      !(allAssertionsPass backupTargetValid)
    ) "backupTarget valid config must pass assertions"
    ++ lib.optional (
      !(lib.hasInfix "'zsafe/my backups'" backupTargetQuotedScript)
      || !(lib.hasInfix "'/mnt/my backups'" backupTargetQuotedScript)
    ) "backupTarget syncoid-permissions script must shell-quote dataset and mountpoint"
    ++ lib.optional (
      !(hasFailedAssertion "sshPublicKeys" backupTargetNoKeys)
    ) "backupTarget must reject empty sshPublicKeys"
    ++ lib.optional (
      !(evalFails backupTargetEmptyDataset.config.services.zfsBackup.target.dataset)
    ) "backupTarget must reject empty dataset"
    ++ lib.optional (
      !(evalFails backupTargetRelativeMountpoint.config.services.zfsBackup.target.mountpoint)
    ) "backupTarget must reject relative mountpoint"
    ++ lib.optional (
      !(lib.hasInfix "zsafe/backups" piusBackupTargetScript)
      || !(lib.hasInfix "/mnt/backups" piusBackupTargetScript)
    ) "hosts.pius syncoid-permissions script must reference zsafe/backups and /mnt/backups"
    # backupSource
    ++ lib.optional (
      !(allAssertionsPass backupSourceNetworkd)
    ) "backupSource on networkd host must pass assertions"
    ++ lib.optional (
      backupSourceNetworkd.config.systemd.services ? "syncoid-zroot-safe"
    ) "backupSource must not wire nmcli ExecCondition when networking.networkmanager.enable is false"
    ++ lib.optional (
      !(allAssertionsPass backupSourceNetworkManager)
    ) "backupSource on NetworkManager host must pass assertions"
    ++ lib.optional (
      !(lib.hasInfix "is-metered" (
        toString (
          backupSourceNetworkManager.config.systemd.services."syncoid-zroot-safe".serviceConfig.ExecCondition
            or ""
        )
      ))
    ) "backupSource must wire is-metered ExecCondition when networking.networkmanager.enable is true"
    ++ lib.optional (
      !(hasFailedAssertion "datasets" backupSourceEmptyDatasets)
    ) "backupSource must reject empty datasets"
    ++ lib.optional (
      !(hasFailedAssertion "createBookmark" backupSourceBadBookmark)
    ) "backupSource must reject createBookmark with ephemeral mode"
    ++ lib.optional (
      !(hasFailedAssertion "keepSyncSnapshots" backupSourceBadKeepSnaps)
    ) "backupSource must reject keepSyncSnapshots with existing mode"
    ++ lib.optional (
      !(evalFails backupSourceBadTarget.config.services.zfsBackup.source.datasets."zroot/safe".target)
    ) "backupSource must reject malformed syncoid target"
    ++ lib.optional (
      !(evalFails
        backupSourceBadSendOpts.config.services.zfsBackup.source.datasets."zroot/safe".sendOptions
      )
    ) "backupSource must reject shell metacharacters in sendOptions"
    ++ lib.optional (
      hosts.trajanus.config.networking.networkmanager.enable != false
    ) "hosts.trajanus must keep networking.networkmanager.enable = false"
    ++ lib.optional (
      hosts.hadrianus.config.networking.networkmanager.enable != false
    ) "hosts.hadrianus must keep networking.networkmanager.enable = false"
    ++
      lib.optional
        (lib.hasInfix "networkmanager" trajanusSyncoidUnit || lib.hasInfix "is-metered" trajanusSyncoidUnit)
        "hosts.trajanus syncoid-zroot-safe.service must not reference networkmanager when networkmanager is disabled"
    ++
      lib.optional
        (
          lib.hasInfix "networkmanager" hadrianusSyncoidUnit || lib.hasInfix "is-metered" hadrianusSyncoidUnit
        )
        "hosts.hadrianus syncoid-zroot-safe.service must not reference networkmanager when networkmanager is disabled"
    # strata
    ++ lib.optional (
      !(allAssertionsPass strataValid) || strataValid.config.warnings != [ ]
    ) "strata valid config must pass assertions without warnings"
    ++ lib.optional (
      !(allAssertionsPass strataHostTierNoMmap)
    ) "strata hostTierGib > 0 with mmapExperts = false must pass assertions"
    ++
      lib.optional
        (
          strataValidLease.bindsTo != [ "tiberius-strata.service" ]
          || strataValidLease.partOf != [ "tiberius-strata.service" ]
          || !(strataValidLease.serviceConfig.DynamicUser or false)
          || !(builtins.elem "tiberius-infer.service" strataValidLease.conflicts)
          || !(builtins.elem "tiberius-qwen38.service" strataValidLease.conflicts)
          || !(builtins.elem "tiberius-qwen38-uncensored.service" strataValidLease.conflicts)
        )
        "tiberius-strata-lease must bind to tiberius-strata, run DynamicUser, and conflict with competing :8080 GPU engines"
    ++ lib.optional (
      !(hasFailedAssertion "upstreamPort" strataPortCollision)
    ) "strata must reject port == upstreamPort"
    ++ lib.optional (
      !(hasFailedAssertion ">= 1024" strataPrivPort)
    ) "strata must reject privileged port < 1024 for DynamicUser lease proxy"
    ++ lib.optional (
      !(evalFails strataZeroContext.config.services.tiberius-strata.context)
    ) "strata must reject non-positive context"
    ++ lib.optional (
      !(evalFails strataNegHostTier.config.services.tiberius-strata.hostTierGib)
    ) "strata must reject negative hostTierGib"
    ++ lib.optional (
      !(hasFailedAssertion "mutually exclusive" strataHostTierAndMmap)
    ) "strata must reject contradictory hostTierGib > 0 with mmapExperts = true"
    ++ lib.optional (
      !(hasFailedAssertion "--kv-grow" strataParallelGt1)
    ) "strata must reject parallel > 1 while --kv-grow is enabled"
    ++ lib.optional (
      !(hasFailedAssertion "mountOptane" strataFormatWithoutMount)
    ) "strata must reject formatOptane = true when mountOptane = false"
    ++ lib.optional (
      !(allAssertionsPass strataFormatWithMount) || strataFormatWithMount.config.warnings == [ ]
    ) "strata formatOptane = true with mountOptane = true must pass assertions and emit warning"
    ++ lib.optional (
      !(evalFails strataRelativeDataDir.config.services.tiberius-strata.dataDir)
    ) "strata must reject relative dataDir"
    ++ lib.optional (
      !(evalFails strataSpaceStateDir.config.services.tiberius-strata.stateDir)
    ) "strata must reject whitespace in stateDir"
    ++ lib.optional (
      !(builtins.any (
        cmd: lib.hasInfix "'/persist/strata$lane'" cmd
      ) strataSpecialStateDir.config.systemd.services.tiberius-strata.serviceConfig.ExecStartPre)
    ) "strata ExecStartPre must shell-quote stateDir"
    # strata-telemetry
    ++ lib.optional (
      !(allAssertionsPass telemetryValid)
    ) "strata-telemetry valid config must pass assertions"
    ++ lib.optional (
      (telemetryValid.config.systemd.services.tiberius-strata-telemetry.environment.STRATA_TELEMETRY_URL
        or ""
      ) != "http://127.0.0.1:8081/metrics"
    ) "strata-telemetry must derive default STRATA_TELEMETRY_URL from tiberius-strata.upstreamPort"
    ++ lib.optional (
      !(allAssertionsPass telemetryCustomPort)
      ||
        (telemetryCustomPort.config.systemd.services.tiberius-strata-telemetry.environment.STRATA_TELEMETRY_URL
          or ""
        ) != "http://127.0.0.1:18081/metrics"
    ) "strata-telemetry must track custom tiberius-strata.upstreamPort"
    ++ lib.optional (
      !(hasFailedAssertion "tiberius-strata.enable" telemetryWithoutStrata)
    ) "strata-telemetry must fail assertion when tiberius-strata is disabled"
    ++ lib.optional (
      !(evalFails telemetryBadIntervalMin.config.services.tiberius-strata-telemetry.interval)
    ) "strata-telemetry must reject minute-suffixed interval"
    ++ lib.optional (
      !(evalFails telemetryBadIntervalZero.config.services.tiberius-strata-telemetry.interval)
    ) "strata-telemetry must reject zero interval"
    ++ lib.optional (
      !(evalFails telemetryRelativeDataDir.config.services.tiberius-strata-telemetry.dataDir)
    ) "strata-telemetry must reject relative dataDir"
    # tiberius-qwen38
    ++ lib.optional (
      !(allAssertionsPass qwen38Valid)
    ) "tiberius-qwen38 valid config must pass assertions"
    ++
      lib.optional
        (
          !(builtins.elem "tiberius-strata.service" qwen38MainSvc.conflicts)
          || !(builtins.elem "tiberius-strata-lease.service" qwen38MainSvc.conflicts)
          || !(builtins.elem "tiberius-strata.service" qwen38UncensoredSvc.conflicts)
          || !(builtins.elem "tiberius-strata-lease.service" qwen38UncensoredSvc.conflicts)
        )
        "tiberius-qwen38 and uncensored units must conflict with tiberius-strata and tiberius-strata-lease"
    ++ lib.optional (
      (qwen38MainSvc.unitConfig ? RequiresMountsFor)
      || (qwen38UncensoredSvc.unitConfig ? RequiresMountsFor)
      || !(qwen38MainSvc.unitConfig ? WantsMountsFor)
      || !(qwen38UncensoredSvc.unitConfig ? WantsMountsFor)
    ) "tiberius-qwen38 units must use WantsMountsFor instead of RequiresMountsFor"
    ++ lib.optional (
      qwen38MainSvc.serviceConfig.Restart != "on-failure"
      || qwen38UncensoredSvc.serviceConfig.Restart != "on-failure"
    ) "tiberius-qwen38 units must unify Restart = \"on-failure\""
    ++ lib.optional (
      !(hasFailedAssertion "NVIDIA" qwen38NoNvidia)
    ) "tiberius-qwen38 must fail assertion when nvidia driver is missing"
    # home-assistant
    ++ lib.optional (!(allAssertionsPass haValid)) "home-assistant default config must pass assertions"
    ++ lib.optional (
      !(allAssertionsPass haValidAllInterfaces)
    ) "home-assistant 0.0.0.0 list serverHost must pass assertions"
    ++ lib.optional (
      !(evalFails haBadDomainScheme.config.cjv.homeAssistant.domain)
    ) "home-assistant must reject domain with URL scheme"
    ++ lib.optional (
      !(evalFails haBadDomainSpace.config.cjv.homeAssistant.domain)
    ) "home-assistant must reject domain with whitespace"
    ++ lib.optional (
      !(evalFails haEmptyHomerName.config.cjv.homeAssistant.homerName)
    ) "home-assistant must reject empty homerName"
    ++ lib.optional (
      !(hasFailedAssertion "serverHost" haBadServerHost)
    ) "home-assistant must reject serverHost incompatible with nginx 127.0.0.1 proxy"
    ++ lib.optional (
      !(hasFailedAssertion "trustedProxies" haMissingTrustedProxy)
    ) "home-assistant must require 127.0.0.1 in trustedProxies"
    ++ lib.optional (
      !(hasFailedAssertion "extraConfig" haClobberHttpPort)
    ) "home-assistant must reject extraConfig overriding http.server_port"
    ++ lib.optional (
      !(hasFailedAssertion "extraConfig" haClobberHttpHost)
    ) "home-assistant must reject extraConfig overriding http.server_host"
    # darwin-file-backups
    ++ lib.optional (
      !(allAssertionsPass darwinBackupsValid)
    ) "darwin-file-backups default config must pass assertions"
    ++ lib.optional (
      !(lib.hasInfix "zsafe/mac-backups" darwinBackupsScript)
      || !(lib.hasInfix "/mnt/mac-backups/air" darwinBackupsScript)
      || !(lib.hasInfix "'/mnt/mac-backups$test'" darwinBackupsSpecialScript)
      || !(lib.hasInfix "'/mnt/mac-backups$test/air'" darwinBackupsSpecialScript)
    ) "darwin-file-backups script must reference dataset/mountpoint and shell-quote special characters"
    ++ lib.optional (
      !(evalFails darwinBackupsPoolOnly.config.cjv.storage.pius.darwinFileBackups.dataset)
    ) "darwin-file-backups must reject pool-only dataset"
    ++ lib.optional (
      !(evalFails darwinBackupsRelMount.config.cjv.storage.pius.darwinFileBackups.mountpoint)
    ) "darwin-file-backups must reject relative mountpoint"
    ++ lib.optional (
      !(evalFails darwinBackupsEmptyHosts.config.cjv.storage.pius.darwinFileBackups.hosts)
    ) "darwin-file-backups must reject empty hosts list"
    ++ lib.optional (
      !(evalFails darwinBackupsSlashHost.config.cjv.storage.pius.darwinFileBackups.hosts)
    ) "darwin-file-backups must reject slash in host name"
    ++ lib.optional (
      !(hasFailedAssertion ".." darwinBackupsDotDotHost)
    ) "darwin-file-backups must reject '..' host traversal segment"
    ++ lib.optional (
      !(hasFailedAssertion "duplicate" darwinBackupsDupHosts)
    ) "darwin-file-backups must reject duplicate host names"
    # samba
    ++ lib.optional (!(allAssertionsPass sambaValid)) "samba default config must pass assertions"
    ++ lib.optional (
      (sambaValid.config.services.samba.settings.global."hosts deny" or "") != "ALL"
    ) "samba must set hosts deny = ALL to cover IPv6"
    ++ lib.optional (
      !(lib.hasInfix "quota=2T zsafe/timemachine" sambaQuotaScript)
    ) "samba zfs-timemachine-quota script must set quota on timeMachineDataset"
    ++ lib.optional (
      !(evalFails sambaBadDataset.config.cjv.storage.pius.samba.privateDataset)
    ) "samba must reject pool-only ZFS dataset"
    ++ lib.optional (
      !(evalFails sambaBadPath.config.cjv.storage.pius.samba.privatePath)
    ) "samba must reject relative share path"
    ++ lib.optional (
      !(hasFailedAssertion "privateDataset and timeMachineDataset" sambaSameDataset)
    ) "samba must reject colliding privateDataset and timeMachineDataset"
    ++ lib.optional (
      !(hasFailedAssertion "privatePath and timeMachinePath" sambaSamePath)
    ) "samba must reject colliding privatePath and timeMachinePath"
    ++ lib.optional (
      !(hasFailedAssertion "openFirewall" sambaOpenFirewall)
    ) "samba must reject services.samba.openFirewall = true"
    # turing-unlock
    ++ lib.optional (
      !(allAssertionsPass turingValidBdf)
    ) "turing-unlock default PCI BDF target must pass assertions"
    ++ lib.optional (
      !(allAssertionsPass turingValidAll)
    ) "turing-unlock targets = [ \"all\" ] must pass assertions"
    ++ lib.optional (
      !(evalFails turingBadTarget.config.hardware.turingUnlock.targets)
    ) "turing-unlock must reject malformed PCI BDF target"
    ++ lib.optional (
      !(evalFails turingEmptyTargets.config.hardware.turingUnlock.targets)
    ) "turing-unlock must reject empty targets list"
    ++ lib.optional (
      !(hasFailedAssertion "all" turingAllWithBdf)
    ) "turing-unlock must reject mixing \"all\" with individual PCI targets"
    ++ lib.optional (
      !(hasFailedAssertion "duplicate" turingDupTarget)
    ) "turing-unlock must reject duplicate PCI targets"
    ++ lib.optional (
      !(hasFailedAssertion "vermagic" turingVermagicMismatch)
    ) "turing-unlock must fail assertion on kernel vermagic mismatch";
in
{
  nixos-modules-eval =
    if moduleFailures == [ ] then
      pkgs.runCommand "nixos-modules-eval" { } ''
        touch "$out"
      ''
    else
      throw (lib.concatStringsSep "; " moduleFailures);

  nixos-profiles-eval =
    if profileFailures == [ ] then
      pkgs.runCommand "nixos-profiles-eval" { } ''
        touch "$out"
      ''
    else
      throw (lib.concatStringsSep "; " profileFailures);
}
