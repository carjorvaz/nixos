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
              users = {
                users = lib.mkOption {
                  type = lib.types.attrsOf (lib.types.attrsOf lib.types.anything);
                  default = { };
                };
                groups = mkAnyOption { };
              };
              services = {
                redis.servers = mkAnyOption { };
                epmd = mkAnyOption { };
                rabbitmq = lib.mkOption {
                  type = lib.types.submodule {
                    freeformType = lib.types.attrsOf lib.types.anything;
                    options.configItems = mkAnyOption { };
                  };
                  default = { };
                };
                postgresql = lib.mkOption {
                  type = lib.types.submodule {
                    freeformType = lib.types.attrsOf lib.types.anything;
                    options = {
                      package = lib.mkOption {
                        type = lib.types.anything;
                        default = pkgs.postgresql;
                      };
                      finalPackage = lib.mkOption {
                        type = lib.types.anything;
                        default = pkgs.postgresql;
                      };
                      settings = mkAnyOption { };
                      authentication = lib.mkOption {
                        type = lib.types.lines;
                        default = "";
                      };
                    };
                  };
                  default = { };
                };
              };
              networking = {
                nftables = {
                  enable = lib.mkOption {
                    type = lib.types.bool;
                    default = false;
                  };
                  preCheckRuleset = lib.mkOption {
                    type = lib.types.lines;
                    default = "";
                  };
                  tables = mkAnyOption { };
                };
                firewall = {
                  extraCommands = lib.mkOption {
                    type = lib.types.lines;
                    default = "";
                  };
                  extraStopCommands = lib.mkOption {
                    type = lib.types.lines;
                    default = "";
                  };
                };
              };
              systemd = {
                slices = mkAnyOption { };
                sockets = lib.mkOption {
                  type = lib.types.attrsOf (
                    lib.types.submodule {
                      freeformType = lib.types.attrsOf lib.types.anything;
                      options.listenStreams = lib.mkOption {
                        type = lib.types.listOf lib.types.str;
                        default = [ ];
                      };
                    }
                  );
                  default = { };
                };
                targets = mkAnyOption { };
                services = lib.mkOption {
                  type = lib.types.attrsOf (
                    lib.types.submodule {
                      freeformType = lib.types.attrsOf lib.types.anything;
                      options = {
                        environment = mkAnyOption { };
                        serviceConfig = mkAnyOption { };
                      };
                    }
                  );
                  default = { };
                };
                timers = mkAnyOption { };
              };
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
              cjv.zfs.failureNotifyUnit = lib.mkOption {
                type = lib.types.nullOr lib.types.nonEmptyStr;
                default = null;
              };
              environment = {
                systemPackages = lib.mkOption {
                  type = lib.types.listOf lib.types.anything;
                  default = [ ];
                };
                persistence = mkAnyOption { };
              };
              services = {
                openssh.extraConfig = lib.mkOption {
                  type = lib.types.lines;
                  default = "";
                };
                sanoid = {
                  enable = lib.mkOption {
                    type = lib.types.bool;
                    default = false;
                  };
                  interval = lib.mkOption {
                    type = lib.types.str;
                    default = "hourly";
                  };
                  templates = mkAnyOption { };
                  datasets = mkAnyOption { };
                };
              };
              users.users = mkAnyOption { };
              users.groups = mkAnyOption { };
              systemd = {
                services = mkAnyOption { };
                timers = mkAnyOption { };
              };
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
      failureNotifyUnit ? null,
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
              cjv.zfs.failureNotifyUnit = lib.mkOption {
                type = lib.types.nullOr lib.types.nonEmptyStr;
                default = failureNotifyUnit;
              };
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
              systemd = {
                services = mkAnyOption { };
                timers = mkAnyOption { };
              };
            };
            config.services.zfsBackup.source = {
              enable = true;
              sshKey = "/run/keys/syncoid";
              datasets."zroot/safe".target = "syncoid-host@backup:zsafe/backups/raw/host/safe";
            }
            // sourceCfg;
          }
        )
      ];
    };

  evalZfsCommon =
    extraConfig:
    lib.evalModules {
      specialArgs = { inherit pkgs; };
      modules = [
        ../profiles/nixos/zfs/common.nix
        assertionStub
        (
          { lib, ... }:
          {
            options = {
              boot.zfs = {
                package = lib.mkOption {
                  type = lib.types.anything;
                  default = pkgs.zfs;
                };
                forceImportRoot = lib.mkOption {
                  type = lib.types.bool;
                  default = true;
                };
              };
              services.zfs = {
                trim.enable = lib.mkOption {
                  type = lib.types.bool;
                  default = false;
                };
                autoScrub.enable = lib.mkOption {
                  type = lib.types.bool;
                  default = false;
                };
              };
              systemd.services = mkAnyOption { };
            };
          }
        )
        extraConfig
      ];
    };

  evalImpermanenceCache =
    cacheCfg:
    lib.evalModules {
      specialArgs = { inherit pkgs; };
      modules = [
        ../profiles/nixos/impermanence/cache.nix
        assertionStub
        (
          { lib, ... }:
          {
            options = {
              boot.zfs.package = lib.mkOption {
                type = lib.types.anything;
                default = pkgs.zfs;
              };
              environment.persistence = mkAnyOption { };
              fileSystems = mkAnyOption { };
              system.preSwitchChecks = mkAnyOption { };
            };
            config.cjv.impermanence.cache = cacheCfg;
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
                timers = mkAnyOption { };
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
                timers = mkAnyOption { };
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
    allowLocalWebhooks = false;
  };
  firecrawlValidPgUser = builtins.head firecrawlValid.config.services.postgresql.ensureUsers;
  firecrawlCustomPgUser = evalFirecrawl {
    user = "firecrawl_app";
    postgresql.user = "firecrawl_app";
  };
  firecrawlDiffDbUser = builtins.head firecrawlCustomPgUser.config.services.postgresql.ensureUsers;
  firecrawlNullLogLevel = evalFirecrawl {
    logLevel = null;
  };
  firecrawlBadLogLevel = evalFirecrawl {
    logLevel = "verbose-invalid";
  };
  firecrawlBadPgUser = evalFirecrawl {
    postgresql.user = "firecrawl; DROP TABLE nuq;";
  };
  firecrawlPrivilegedUser = evalFirecrawl {
    user = "root";
  };
  firecrawlOwnedEnvOverride = evalFirecrawl {
    environment = {
      HOST = "0.0.0.0";
      NUQ_POD_NAME = "override";
    };
  };
  firecrawlUnsafeTestEnvOverride = evalFirecrawl {
    environment = {
      TEST_SUITE_SELF_HOSTED = true;
    };
  };
  firecrawlBadPublicUrl = evalFirecrawl {
    publicUrl = "https://firecrawl.example.invalid";
  };
  firecrawlBadRedisUrl = evalFirecrawl {
    redis.url = "http://127.0.0.1:6379";
  };
  firecrawlPeerAuthMismatch = evalFirecrawl {
    postgresql.user = "firecrawl_app";
  };
  firecrawlTcpValidIpv4 = evalFirecrawl {
    postgresql = {
      socketDirectory = null;
      bind = "127.0.0.1";
    };
  };
  firecrawlTcpIpv4Auth = firecrawlTcpValidIpv4.config.services.postgresql.authentication;
  firecrawlTcpValidIpv6 = evalFirecrawl {
    postgresql = {
      socketDirectory = null;
      bind = "::1";
    };
  };
  firecrawlTcpIpv6Auth = firecrawlTcpValidIpv6.config.services.postgresql.authentication;
  firecrawlTcpInvalidLocalhost = evalFirecrawl {
    postgresql = {
      socketDirectory = null;
      bind = "localhost";
    };
  };
  firecrawlTcpInvalidWildcard = evalFirecrawl {
    postgresql = {
      socketDirectory = null;
      bind = "0.0.0.0";
    };
  };
  firecrawlCredentialsValid = evalFirecrawl {
    postgresql = {
      enable = false;
      urlFile = "/run/credentials/firecrawl-pg-url";
    };
    redis = {
      enable = false;
      urlFile = "/run/credentials/firecrawl-redis-url";
    };
    rabbitmq = {
      enable = false;
      urlFile = "/run/credentials/firecrawl-amqp-url";
    };
    credentialEnvFiles.OPENAI_API_KEY = "/run/credentials/firecrawl-openai";
  };
  firecrawlCredSvc = firecrawlCredentialsValid.config.systemd.services.firecrawl-api;
  firecrawlAllowLocalWebhooksTrue = evalFirecrawl {
    allowLocalWebhooks = true;
  };
  firecrawlLocalWhEnv =
    firecrawlAllowLocalWebhooksTrue.config.systemd.services.firecrawl-api.environment;
  firecrawlPortCollision = evalFirecrawl {
    workerPort = 3002;
  };
  firecrawlExtractDisabled = evalFirecrawl {
    extractWorker.enable = false;
    extractWorkerPort = 3002;
  };
  firecrawlXorRedisBoth = evalFirecrawl {
    redis = {
      enable = true;
      url = "redis://127.0.0.1:6380";
    };
  };
  firecrawlXorPgNone = evalFirecrawl {
    postgresql.enable = false;
  };
  firecrawlXorRabbitBoth = evalFirecrawl {
    rabbitmq = {
      enable = false;
      url = "amqp://127.0.0.1:5672";
      urlFile = "/run/credentials/firecrawl-amqp-url";
    };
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
    ++ lib.optional (
      !(firecrawlValidPgUser.ensureDBOwnership or false)
    ) "firecrawl must set ensureDBOwnership when postgresql.user == database"
    ++ lib.optional (
      !(allAssertionsPass firecrawlCustomPgUser) || firecrawlDiffDbUser ? ensureDBOwnership
    ) "firecrawl must allow user != database without ensureDBOwnership"
    ++ lib.optional (!(allAssertionsPass firecrawlNullLogLevel)) "firecrawl must allow null logLevel"
    ++ lib.optional (
      !(evalFails firecrawlBadLogLevel.config.services.firecrawl.logLevel)
    ) "firecrawl must reject invalid logLevel enum values"
    ++ lib.optional (
      !(evalFails firecrawlBadPgUser.config.services.firecrawl.postgresql.user)
    ) "firecrawl must reject unsafe SQL identifier in postgresql.user"
    ++ lib.optional (
      !(hasFailedAssertion "privileged" firecrawlPrivilegedUser)
    ) "firecrawl must reject privileged system accounts"
    ++ lib.optional (
      !(hasFailedAssertion "module-owned environment keys" firecrawlOwnedEnvOverride)
    ) "firecrawl must reject overrides of module-owned environment keys"
    ++ lib.optional (
      !(hasFailedAssertion "TEST_SUITE_SELF_HOSTED" firecrawlUnsafeTestEnvOverride)
    ) "firecrawl must reject TEST_SUITE_SELF_HOSTED override in environment"
    ++ lib.optional (
      !(evalFails firecrawlBadPublicUrl.config.services.firecrawl.publicUrl)
    ) "firecrawl must reject publicUrl containing scheme or invalid characters"
    ++ lib.optional (
      !(evalFails firecrawlBadRedisUrl.config.services.firecrawl.redis.url)
    ) "firecrawl must reject non-redis:// external Redis URL"
    ++ lib.optional (
      !(hasFailedAssertion "peer authentication" firecrawlPeerAuthMismatch)
    ) "firecrawl must reject Unix-socket postgresql.user != user mismatch"
    ++ lib.optional (
      !(allAssertionsPass firecrawlTcpValidIpv4)
      || !(lib.hasInfix "127.0.0.1/32 trust" firecrawlTcpIpv4Auth)
    ) "firecrawl must accept IPv4 loopback TCP PostgreSQL with /32 trust"
    ++ lib.optional (
      !(allAssertionsPass firecrawlTcpValidIpv6) || !(lib.hasInfix "::1/128 trust" firecrawlTcpIpv6Auth)
    ) "firecrawl must accept IPv6 loopback TCP PostgreSQL with /128 trust"
    ++ lib.optional (
      !(hasFailedAssertion "loopback IP literal" firecrawlTcpInvalidLocalhost)
    ) "firecrawl must reject localhost in TCP PostgreSQL mode"
    ++ lib.optional (
      !(hasFailedAssertion "loopback IP literal" firecrawlTcpInvalidWildcard)
    ) "firecrawl must reject 0.0.0.0 in TCP PostgreSQL mode"
    ++ lib.optional (
      !(allAssertionsPass firecrawlCredentialsValid)
      || firecrawlCredSvc.serviceConfig ? EnvironmentFile
      || builtins.length firecrawlCredSvc.serviceConfig.LoadCredential != 4
      || firecrawlCredSvc.environment ? POSTGRES_HOST
    ) "firecrawl must load credentialEnvFiles and *UrlFile via LoadCredential"
    ++ lib.optional (
      !(allAssertionsPass firecrawlAllowLocalWebhooksTrue)
      || (firecrawlLocalWhEnv.ALLOW_LOCAL_WEBHOOKS or null) != "true"
    ) "firecrawl must emit ALLOW_LOCAL_WEBHOOKS=true when allowLocalWebhooks is enabled"
    ++ lib.optional (
      !(hasFailedAssertion "pairwise disjoint" firecrawlPortCollision)
    ) "firecrawl must reject colliding active local listener ports"
    ++ lib.optional (
      !(allAssertionsPass firecrawlExtractDisabled)
      || firecrawlExtractDisabled.config.systemd.services ? firecrawl-extract-worker
    ) "firecrawl must omit extract worker and exclude its port when disabled"
    ++ lib.optional (
      !(hasFailedAssertion "Exactly one of services.firecrawl.redis" firecrawlXorRedisBoth)
    ) "firecrawl must reject redis.enable together with redis.url"
    ++ lib.optional (
      !(hasFailedAssertion "Exactly one of services.firecrawl.postgresql" firecrawlXorPgNone)
    ) "firecrawl must reject disabled postgresql without url or urlFile"
    ++ lib.optional (
      !(hasFailedAssertion "Exactly one of services.firecrawl.rabbitmq" firecrawlXorRabbitBoth)
    ) "firecrawl must reject rabbitmq.url together with rabbitmq.urlFile"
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
  backupTargetValidScript =
    backupTargetValid.config.systemd.services.syncoid-permissions.script or "";
  backupTargetValidSshCfg = backupTargetValid.config.services.openssh.extraConfig or "";
  sanoidHealthScript = backupTargetValid.config.systemd.services.sanoid-health.script or "";
  backupTargetSourcesValid = evalBackupTarget {
    dataset = "zsafe/backups";
    mountpoint = "/mnt/backups";
    sources = {
      hadrianus = {
        sshPublicKeys = [ "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestA syncoid@hadrianus" ];
        from = "100.103.78.39";
      };
      trajanus = {
        sshPublicKeys = [ "restrict ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestB syncoid@trajanus" ];
        allowDestroy = true;
      };
    };
  };
  backupTargetSourcesScript =
    backupTargetSourcesValid.config.systemd.services.syncoid-permissions.script or "";
  backupTargetMixedValid = evalBackupTarget {
    dataset = "zsafe/backups";
    mountpoint = "/mnt/backups";
    sshPublicKeys = [ "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestLegacy syncoid@legacy" ];
    sources.hadrianus = {
      sshPublicKeys = [ "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestA syncoid@hadrianus" ];
    };
  };
  backupTargetQuoted = evalBackupTarget {
    sshPublicKeys = [ "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITest syncoid@source" ];
    dataset = "zsafe/backups";
    mountpoint = "/mnt/my backups";
  };
  backupTargetSpacesDataset = evalBackupTarget {
    sshPublicKeys = [ "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITest syncoid@source" ];
    dataset = "zsafe/my backups";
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
  backupTargetSourceEmptyKeys = evalBackupTarget {
    sources.alpha.sshPublicKeys = [ ];
  };
  backupTargetSourceBadName = evalBackupTarget {
    sources."BadName".sshPublicKeys = [ "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITest a@b" ];
  };
  backupTargetSourceOutsideRoot = evalBackupTarget {
    sources.alpha = {
      sshPublicKeys = [ "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITest a@b" ];
      dataset = "other/alpha";
    };
  };
  backupTargetSourceDuplicateDataset = evalBackupTarget {
    sources = {
      alpha = {
        sshPublicKeys = [ "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestA a@b" ];
        dataset = "zsafe/backups/raw/shared";
      };
      beta = {
        sshPublicKeys = [ "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestB b@b" ];
        dataset = "zsafe/backups/raw/shared";
      };
    };
  };
  backupTargetSourceNestedDataset = evalBackupTarget {
    sources = {
      alpha = {
        sshPublicKeys = [ "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestA a@b" ];
        dataset = "zsafe/backups/raw/alpha";
      };
      beta = {
        sshPublicKeys = [ "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestB b@b" ];
        dataset = "zsafe/backups/raw/alpha/sub";
      };
    };
  };
  backupTargetSourceBadFrom = evalBackupTarget {
    sources.alpha = {
      sshPublicKeys = [ "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITest a@b" ];
      from = ''10.0.0.1",command="sh'';
    };
  };
  backupTargetQuotedScript =
    backupTargetQuoted.config.systemd.services.syncoid-permissions.script or "";
  piusBackupTargetScript = hosts.pius.config.systemd.services.syncoid-permissions.script or "";

  # backupSource fixtures
  backupSourceNetworkd = evalBackupSource { networkManagerEnable = false; };
  backupSourceNetworkdArgs = backupSourceNetworkd.config.services.syncoid.commonArgs or [ ];
  backupSourceNetworkManager = evalBackupSource { networkManagerEnable = true; };
  backupSourceHardenedOpts = evalBackupSource {
    failureNotifyUnit = "zfs-failure-notify@%n.service";
    sourceCfg = {
      compress = "zstd-fast";
      noRollback = true;
      useHold = true;
      sshOptions = [
        "BatchMode=yes"
        "ConnectTimeout=5"
      ];
      datasets = lib.mkForce {
        "zroot/single" = {
          target = "syncoid-host@backup:zsafe/backups/raw/host/single";
          recursive = false;
        };
      };
    };
  };
  backupSourceHardenedArgs = backupSourceHardenedOpts.config.services.syncoid.commonArgs or [ ];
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
  backupSourceBadRecvOpts = evalBackupSource {
    sourceCfg.datasets."zroot/safe".recvOptions = "o canmount=noauto; rm -rf /";
  };
  backupSourceBadCompress = evalBackupSource {
    sourceCfg.compress = "bzip2";
  };
  trajanusSyncoidUnit = hosts.trajanus.config.systemd.units."syncoid-zroot-safe.service".text or "";
  hadrianusSyncoidUnit = hosts.hadrianus.config.systemd.units."syncoid-zroot-safe.service".text or "";

  # zfs/common fixtures
  zfsCommonDefault = evalZfsCommon { };
  zfsCommonValid = evalZfsCommon {
    cjv.zfs.datasetProperties."zdata/models" = {
      recordsize = "1M";
      compression = "off";
      atime = "off";
      primarycache = "metadata";
      "org.example:note" = "hello world";
    };
  };
  zfsCommonTuningScript = zfsCommonValid.config.systemd.services.zfs-dataset-tuning.script or "";
  zfsCommonPoolOnly = evalZfsCommon {
    cjv.zfs.datasetProperties."zroot".atime = "off";
  };
  zfsCommonBadDataset = evalZfsCommon {
    cjv.zfs.datasetProperties."zroot/safe; rm -rf /".atime = "off";
  };
  zfsCommonBadProp = evalZfsCommon {
    cjv.zfs.datasetProperties."zroot/safe"."BadProp" = "off";
  };
  zfsCommonBadPropAssign = evalZfsCommon {
    cjv.zfs.datasetProperties."zroot/safe"."atime=off" = "off";
  };
  zfsCommonEmptyPropVal = evalZfsCommon {
    cjv.zfs.datasetProperties."zroot/safe".atime = "";
  };
  zfsCommonPoolValid = evalZfsCommon {
    cjv.zfs.poolProperties.zroot = {
      autotrim = "off";
    };
  };
  zfsCommonPoolTuningScript = zfsCommonPoolValid.config.systemd.services.zfs-pool-tuning.script or "";
  zfsCommonPoolWithSlash = evalZfsCommon {
    cjv.zfs.poolProperties."zroot/safe".autotrim = "off";
  };
  zfsCommonBadPool = evalZfsCommon {
    cjv.zfs.poolProperties."zroot; rm -rf /".autotrim = "off";
  };
  zfsCommonBadPoolProp = evalZfsCommon {
    cjv.zfs.poolProperties.zroot."AutoTrim" = "off";
  };
  zfsCommonEmptyPoolPropVal = evalZfsCommon {
    cjv.zfs.poolProperties.zroot.autotrim = "";
  };

  # impermanence/cache fixtures
  cacheDisabled = evalImpermanenceCache {
    directories = [ "/var/log/journal" ];
    files = [ "/var/log/wtmp" ];
  };
  cacheEnabled = evalImpermanenceCache {
    enable = true;
    dataset = "zlocal/cache";
    directories = [ "/var/log/journal" ];
    files = [ "/var/log/wtmp" ];
  };
  cacheEnabledNoDataset = evalImpermanenceCache {
    enable = true;
  };
  cachePersistMountpoint = evalImpermanenceCache {
    enable = true;
    dataset = "zlocal/cache";
    mountpoint = "/persist";
  };
  cachePersistMountpointSlash = evalImpermanenceCache {
    mountpoint = "/persist/";
  };
  cachePoolOnlyDataset = evalImpermanenceCache {
    enable = true;
    dataset = "zlocal";
  };
  cacheRelMountpoint = evalImpermanenceCache {
    mountpoint = "cache";
  };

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
      !(lib.hasPrefix "restrict ssh-ed25519 " (
        builtins.head (backupTargetValid.config.users.users.syncoid.openssh.authorizedKeys.keys or [ "" ])
      ))
    ) "backupTarget must prefix legacy syncoid authorized_keys with restrict"
    ++ lib.optional (
      !(lib.hasInfix "PermitUserEnvironment no" backupTargetValidSshCfg)
      || !(lib.hasInfix "Match User syncoid*" backupTargetValidSshCfg)
      || !(lib.hasInfix "AllowTcpForwarding no" backupTargetValidSshCfg)
      || !(lib.hasInfix "AllowAgentForwarding no" backupTargetValidSshCfg)
      || !(lib.hasInfix "PermitTTY no" backupTargetValidSshCfg)
      || !(lib.hasInfix "X11Forwarding no" backupTargetValidSshCfg)
      || !(lib.hasInfix "AllowStreamLocalForwarding no" backupTargetValidSshCfg)
      || !(lib.hasInfix "PermitTunnel no" backupTargetValidSshCfg)
    ) "backupTarget must lock down SSH via PermitUserEnvironment no and Match User syncoid*"
    ++
      lib.optional
        (
          lib.hasInfix ",send" backupTargetValidScript
          || lib.hasInfix " send" backupTargetValidScript
          || (backupTargetValid.config.services.sanoid.interval or "") != "*-*-* *:30:00"
          || !(backupTargetValid.config.services.sanoid.datasets."zsafe/backups".recursive or false)
          || !(backupTargetValid.config.services.sanoid.datasets."zsafe/backups".process_children_only
            or false
          )
          || (backupTargetValid.config.services.sanoid.templates.backup.frequently or null) != 0
        )
        "backupTarget legacy mode must omit send delegation, stagger sanoid interval, and monitor root dataset with recursive + process_children_only"
    ++
      lib.optional
        (
          !(lib.hasInfix "|| rc=$?" sanoidHealthScript)
          || lib.hasInfix "if ! " sanoidHealthScript
          || !(lib.hasInfix "--monitor-health" sanoidHealthScript)
          || !(lib.hasInfix "--monitor-capacity" sanoidHealthScript)
          || !(lib.hasInfix "--monitor-snapshots" sanoidHealthScript)
        )
        "sanoid-health.service must capture real non-zero exit codes via '|| rc=$?' (never 'if ! ') across all three monitor checks"
    ++
      lib.optional
        (
          !(allAssertionsPass backupTargetSourcesValid)
          || backupTargetSourcesValid.config.users.users ? syncoid
          || !(backupTargetSourcesValid.config.users.users ? "syncoid-hadrianus")
          || !(backupTargetSourcesValid.config.users.users ? "syncoid-trajanus")
          || !(lib.hasPrefix ''restrict,from="100.103.78.39" ssh-ed25519 '' (
            builtins.head (
              backupTargetSourcesValid.config.users.users."syncoid-hadrianus".openssh.authorizedKeys.keys
                or [ "" ]
            )
          ))
          ||
            (builtins.head (
              backupTargetSourcesValid.config.users.users."syncoid-trajanus".openssh.authorizedKeys.keys or [ "" ]
            )) != "restrict ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestB syncoid@trajanus"
          || !(builtins.elem "/var/lib/syncoid-hadrianus" (
            backupTargetSourcesValid.config.environment.persistence."/persist".directories or [ ]
          ))
          || !(builtins.elem "/var/lib/syncoid-trajanus" (
            backupTargetSourcesValid.config.environment.persistence."/persist".directories or [ ]
          ))
          || !(lib.hasInfix "syncoid-hadrianus canmount,change-key,compression,create,hold,mount,mountpoint,receive,release,rollback zsafe/backups/raw/hadrianus" backupTargetSourcesScript)
          || !(lib.hasInfix "syncoid-trajanus canmount,change-key,compression,create,hold,mount,mountpoint,receive,release,rollback,destroy,snapshot zsafe/backups/raw/trajanus" backupTargetSourcesScript)
          || lib.hasInfix ",send" backupTargetSourcesScript
          || backupTargetSourcesValid.config.services.sanoid.datasets ? "zsafe/backups"
          || backupTargetSourcesValid.config.services.sanoid.datasets ? "zsafe/backups/raw"
          || !(backupTargetSourcesValid.config.services.sanoid.datasets."zsafe/backups/raw/hadrianus".recursive
            or false
          )
          || !(backupTargetSourcesValid.config.services.sanoid.datasets."zsafe/backups/raw/hadrianus".process_children_only
            or false
          )
          || !(backupTargetSourcesValid.config.services.sanoid.datasets."zsafe/backups/raw/trajanus".recursive
            or false
          )
          || !(backupTargetSourcesValid.config.services.sanoid.datasets."zsafe/backups/raw/trajanus".process_children_only
            or false
          )
        )
        "backupTarget pure sources mode must create scoped syncoid-<name> users, restrict+from keys, least-privilege delegations without send, and monitor only each src.dataset with recursive + process_children_only (omitting root dataset)"
    ++
      lib.optional
        (
          !(allAssertionsPass backupTargetMixedValid)
          || !(backupTargetMixedValid.config.users.users ? syncoid)
          || !(backupTargetMixedValid.config.users.users ? "syncoid-hadrianus")
          || !(backupTargetMixedValid.config.services.sanoid.datasets."zsafe/backups".recursive or false)
          || !(backupTargetMixedValid.config.services.sanoid.datasets."zsafe/backups".process_children_only
            or false
          )
          || !(backupTargetMixedValid.config.services.sanoid.datasets."zsafe/backups/raw".process_children_only
            or false
          )
          || !(backupTargetMixedValid.config.services.sanoid.datasets."zsafe/backups/raw/hadrianus".process_children_only
            or false
          )
        )
        "backupTarget mixed legacy+sources mode must monitor root dataset recursively while marking intermediate and source containers process_children_only"
    ++ lib.optional (
      !(lib.hasInfix "zsafe/backups" backupTargetQuotedScript)
      || !(lib.hasInfix "'/mnt/my backups'" backupTargetQuotedScript)
    ) "backupTarget syncoid-permissions script must shell-quote dataset and mountpoint"
    ++ lib.optional (
      !(evalFails backupTargetSpacesDataset.config.services.zfsBackup.target.dataset)
    ) "backupTarget must reject spaces in dataset"
    ++ lib.optional (
      !(hasFailedAssertion "sshPublicKeys" backupTargetNoKeys)
    ) "backupTarget must reject empty sshPublicKeys and sources"
    ++ lib.optional (
      !(evalFails backupTargetEmptyDataset.config.services.zfsBackup.target.dataset)
    ) "backupTarget must reject empty dataset"
    ++ lib.optional (
      !(evalFails backupTargetRelativeMountpoint.config.services.zfsBackup.target.mountpoint)
    ) "backupTarget must reject relative mountpoint"
    ++ lib.optional (
      !(hasFailedAssertion "sshPublicKeys" backupTargetSourceEmptyKeys)
    ) "backupTarget must reject per-source entry with empty sshPublicKeys"
    ++ lib.optional (
      !(hasFailedAssertion "source name" backupTargetSourceBadName)
    ) "backupTarget must reject invalid per-source name"
    ++ lib.optional (
      !(hasFailedAssertion "must be under" backupTargetSourceOutsideRoot)
    ) "backupTarget must reject per-source dataset outside target root"
    ++ lib.optional (
      !(hasFailedAssertion "distinct" backupTargetSourceDuplicateDataset)
    ) "backupTarget must reject duplicate per-source datasets"
    ++ lib.optional (
      !(hasFailedAssertion "must not nest" backupTargetSourceNestedDataset)
    ) "backupTarget must reject nested per-source datasets"
    ++ lib.optional (
      !(hasFailedAssertion "from" backupTargetSourceBadFrom)
    ) "backupTarget must reject unsafe characters in per-source from pattern"
    ++ lib.optional (
      !(lib.hasInfix "zsafe/backups" piusBackupTargetScript)
      || !(lib.hasInfix "/mnt/backups" piusBackupTargetScript)
    ) "hosts.pius syncoid-permissions script must reference zsafe/backups and /mnt/backups"
    # backupSource
    ++ lib.optional (
      !(allAssertionsPass backupSourceNetworkd)
    ) "backupSource on networkd host must pass assertions"
    ++
      lib.optional
        (
          backupSourceNetworkd.config.services.zfsBackup.source.snapshotMode != "existing"
          || backupSourceNetworkd.config.services.zfsBackup.source.interval != "*-*-* *:05:00"
          || backupSourceNetworkd.config.services.zfsBackup.source.noResume != false
          || backupSourceNetworkd.config.services.zfsBackup.source.noStream != false
          || backupSourceNetworkd.config.services.zfsBackup.source.noRollback != false
          || backupSourceNetworkd.config.services.zfsBackup.source.useHold != false
          || backupSourceNetworkd.config.services.zfsBackup.source.compress != "none"
          ||
            backupSourceNetworkd.config.services.zfsBackup.source.datasets."zroot/safe".recvOptions
            != "o canmount=noauto"
          || !(builtins.elem "--compress=none" backupSourceNetworkdArgs)
          || !(builtins.elem "--no-sync-snap" backupSourceNetworkdArgs)
          || !(builtins.elem "--sshoption=BatchMode=yes" backupSourceNetworkdArgs)
          || !(builtins.elem "--sshoption=ConnectTimeout=15" backupSourceNetworkdArgs)
          || !(builtins.elem "--sshoption=ServerAliveInterval=30" backupSourceNetworkdArgs)
          || !(builtins.elem "--sshoption=ServerAliveCountMax=3" backupSourceNetworkdArgs)
          || builtins.elem "--no-stream" backupSourceNetworkdArgs
          || builtins.elem "--no-resume" backupSourceNetworkdArgs
          || builtins.elem "--no-rollback" backupSourceNetworkdArgs
          || builtins.elem "--use-hold" backupSourceNetworkdArgs
          || (backupSourceNetworkd.config.services.sanoid.datasets."zroot/safe".recursive or null) != "zfs"
          || (backupSourceNetworkd.config.services.sanoid.templates.default.frequently or null) != 0
        )
        "backupSource defaults must enable existing/resumable/streaming/compress=none, dashless recvOptions, sshOptions, and atomic recursive = \"zfs\""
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
    ++
      lib.optional
        (
          !(allAssertionsPass backupSourceHardenedOpts)
          || !(builtins.elem "--compress=zstd-fast" backupSourceHardenedArgs)
          || !(builtins.elem "--no-rollback" backupSourceHardenedArgs)
          || !(builtins.elem "--use-hold" backupSourceHardenedArgs)
          || !(builtins.elem "--sshoption=ConnectTimeout=5" backupSourceHardenedArgs)
          ||
            (backupSourceHardenedOpts.config.services.sanoid.datasets."zroot/single".recursive or null) != false
          ||
            (backupSourceHardenedOpts.config.services.syncoid.service.onFailure or [ ]) != [
              "zfs-failure-notify@%n.service"
            ]
          ||
            (backupSourceHardenedOpts.config.systemd.services.sanoid.onFailure or [ ]) != [
              "zfs-failure-notify@%n.service"
            ]
          ||
            (backupSourceHardenedOpts.config.systemd.services.sanoid-health.onFailure or [ ]) != [
              "zfs-failure-notify@%n.service"
            ]
        )
        "backupSource must wire compress/noRollback/useHold/sshOptions, non-recursive sanoid false, and onFailure hooks"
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
      !(evalFails
        backupSourceBadRecvOpts.config.services.zfsBackup.source.datasets."zroot/safe".recvOptions
      )
    ) "backupSource must reject shell metacharacters in recvOptions"
    ++ lib.optional (
      !(evalFails backupSourceBadCompress.config.services.zfsBackup.source.compress)
    ) "backupSource must reject unsupported compress enum values"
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
    # zfs/common
    ++
      lib.optional
        (
          !(allAssertionsPass zfsCommonDefault)
          || zfsCommonDefault.config.boot.zfs.forceImportRoot != false
          || zfsCommonDefault.config.services.zfs.autoScrub.enable != true
          || zfsCommonDefault.config.systemd.services ? zfs-dataset-tuning
          || zfsCommonDefault.config.systemd.services ? zfs-pool-tuning
        )
        "zfs/common default must set forceImportRoot = false, autoScrub = true, and omit tuning units when poolProperties and datasetProperties are empty"
    ++ lib.optional (
      !(allAssertionsPass zfsCommonPoolValid)
      || !(zfsCommonPoolValid.config.systemd.services ? zfs-pool-tuning)
      || zfsCommonPoolValid.config.systemd.services ? zfs-dataset-tuning
      || !(lib.hasInfix "/run/booted-system/sw/bin/zpool" zfsCommonPoolTuningScript)
      || !(lib.hasInfix "autotrim=off" zfsCommonPoolTuningScript)
      || !(lib.hasInfix "zroot" zfsCommonPoolTuningScript)
    ) "zfs/common poolProperties must pass assertions and emit shell-quoted zfs-pool-tuning script"
    ++ lib.optional (
      !(hasFailedAssertion "invalid pool name" zfsCommonPoolWithSlash)
    ) "zfs/common must reject dataset path in poolProperties"
    ++ lib.optional (
      !(hasFailedAssertion "invalid pool name" zfsCommonBadPool)
    ) "zfs/common must reject unsafe pool name in poolProperties"
    ++ lib.optional (
      !(hasFailedAssertion "invalid property name" zfsCommonBadPoolProp)
    ) "zfs/common must reject uppercase/invalid property name in poolProperties"
    ++ lib.optional (
      !(evalFails zfsCommonEmptyPoolPropVal.config.cjv.zfs.poolProperties.zroot.autotrim)
    ) "zfs/common must reject empty property value in poolProperties"
    ++
      lib.optional
        (
          !(allAssertionsPass zfsCommonValid)
          || !(zfsCommonValid.config.systemd.services ? zfs-dataset-tuning)
          || !(lib.hasInfix "/run/booted-system/sw/bin/zfs" zfsCommonTuningScript)
          || !(lib.hasInfix "zdata/models" zfsCommonTuningScript)
          || !(lib.hasInfix "recordsize=1M" zfsCommonTuningScript)
          || !(lib.hasInfix "compression=off" zfsCommonTuningScript)
          || !(lib.hasInfix "atime=off" zfsCommonTuningScript)
          || !(lib.hasInfix "org.example:note='hello world'" zfsCommonTuningScript)
        )
        "zfs/common datasetProperties must pass assertions and emit shell-quoted zfs-dataset-tuning script"
    ++ lib.optional (
      !(hasFailedAssertion "invalid dataset name" zfsCommonPoolOnly)
    ) "zfs/common must reject pool-only dataset name in datasetProperties"
    ++ lib.optional (
      !(hasFailedAssertion "invalid dataset name" zfsCommonBadDataset)
    ) "zfs/common must reject unsafe dataset name in datasetProperties"
    ++ lib.optional (
      !(hasFailedAssertion "invalid property name" zfsCommonBadProp)
    ) "zfs/common must reject uppercase/invalid property name in datasetProperties"
    ++ lib.optional (
      !(hasFailedAssertion "invalid property name" zfsCommonBadPropAssign)
    ) "zfs/common must reject '=' in property name in datasetProperties"
    ++ lib.optional (
      !(evalFails zfsCommonEmptyPropVal.config.cjv.zfs.datasetProperties."zroot/safe".atime)
    ) "zfs/common must reject empty property value in datasetProperties"
    # impermanence/cache
    ++
      lib.optional
        (
          !(allAssertionsPass cacheDisabled)
          ||
            (cacheDisabled.config.environment.persistence."/persist".directories or [ ]) != [
              "/var/log/journal"
            ]
          || (cacheDisabled.config.environment.persistence."/persist".files or [ ]) != [ "/var/log/wtmp" ]
          || cacheDisabled.config.fileSystems ? "/cache"
          || cacheDisabled.config.system.preSwitchChecks ? checkImpermanenceCacheDataset
        )
        "impermanence/cache enable = false must fall back to /persist without /cache mount or preSwitchCheck"
    ++
      lib.optional
        (
          !(allAssertionsPass cacheEnabled)
          || (cacheEnabled.config.fileSystems."/cache".device or "") != "zlocal/cache"
          || (cacheEnabled.config.fileSystems."/cache".fsType or "") != "zfs"
          || !(cacheEnabled.config.fileSystems."/cache".neededForBoot or false)
          || !(cacheEnabled.config.environment.persistence."/cache".hideMounts or false)
          ||
            (cacheEnabled.config.environment.persistence."/cache".directories or [ ]) != [
              "/var/log/journal"
            ]
          || (cacheEnabled.config.environment.persistence."/cache".files or [ ]) != [ "/var/log/wtmp" ]
          || cacheEnabled.config.environment.persistence ? "/persist"
          || !(cacheEnabled.config.system.preSwitchChecks ? checkImpermanenceCacheDataset)
          || !(lib.hasInfix "zfs create -o mountpoint=/cache -o atime=off -o compression=lz4 zlocal/cache" (
            cacheEnabled.config.system.preSwitchChecks.checkImpermanenceCacheDataset or ""
          ))
        )
        "impermanence/cache enable = true must declare neededForBoot /cache mount, separate persistence tier, and preSwitchCheck"
    ++ lib.optional (
      !(hasFailedAssertion "dataset must be set" cacheEnabledNoDataset)
    ) "impermanence/cache must reject enable = true when dataset is null"
    ++ lib.optional (
      !(hasFailedAssertion "/persist" cachePersistMountpoint)
    ) "impermanence/cache must reject mountpoint = \"/persist\""
    ++ lib.optional (
      !(hasFailedAssertion "/persist" cachePersistMountpointSlash)
    ) "impermanence/cache must reject mountpoint = \"/persist/\""
    ++ lib.optional (
      !(evalFails cachePoolOnlyDataset.config.cjv.impermanence.cache.dataset)
    ) "impermanence/cache must reject pool-only dataset"
    ++ lib.optional (
      !(evalFails cacheRelMountpoint.config.cjv.impermanence.cache.mountpoint)
    ) "impermanence/cache must reject relative mountpoint"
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
      !(lib.hasInfix "recordsize=1M compression=off atime=off primarycache=metadata quota=2T zsafe/timemachine" sambaQuotaScript)
    ) "samba zfs-timemachine-quota script must set tuning properties and quota on timeMachineDataset"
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
