{
  lib,
  pkgs,
  pius,
}:

let
  firecrawlModule = ../modules/nixos/firecrawl.nix;
  firecrawlModuleText = builtins.readFile firecrawlModule;

  targetLanIp = "93.184.216.20";
  firecrawlLanIp = "93.184.216.10";
  targetDomain = "target.example.com";
  targetCgnatIp = "100.64.0.20";
  firecrawlCgnatIp = "100.64.0.10";

  mkAnyOption =
    default:
    lib.mkOption {
      type = lib.types.attrsOf lib.types.anything;
      inherit default;
    };

  mkEvalCheck =
    name: failures:
    if failures == [ ] then
      pkgs.runCommand name { } ''
        touch "$out"
      ''
    else
      throw "${name}: ${lib.concatStringsSep "; " failures}";

  allAssertionsPass = cfg: lib.all (a: a.assertion) cfg.config.assertions;
  hasFailedAssertion =
    needle: cfg: builtins.any (a: !a.assertion && lib.hasInfix needle a.message) cfg.config.assertions;
  hasExactFailedAssertion =
    expected: cfg: builtins.any (a: !a.assertion && a.message == expected) cfg.config.assertions;
  evalFails = expr: !(builtins.tryEval (builtins.deepSeq expr true)).success;

  parseSeconds =
    v:
    if builtins.isInt v then
      v
    else if builtins.isString v then
      let
        secMatch = builtins.match "^([0-9]+)s?$" v;
        minMatch = builtins.match "^([0-9]+)(m|min)$" v;
      in
      if secMatch != null then
        lib.toInt (builtins.head secMatch)
      else if minMatch != null then
        lib.toInt (builtins.head minMatch) * 60
      else
        0
    else
      0;

  mkFirecrawlConfigWith =
    {
      extraModules ? [ ],
      firecrawlConfig ? { },
    }:
    lib.evalModules {
      specialArgs = { inherit pkgs; };
      modules = [
        firecrawlModule
        (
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
            // firecrawlConfig;
          }
        )
      ]
      ++ extraModules;
    };

  mkFirecrawlConfig = firecrawlConfig: mkFirecrawlConfigWith { inherit firecrawlConfig; };

  # 1. Generic module isolation & EnvironmentFile ban
  genericQualityForbidden = [
    "tailscaleAuth"
    "services.homer"
    "homer."
    "vaz.ovh"
    "useACMEHost"
    "/persist"
    "agenix"
    "age.secrets"
    "EnvironmentFile"
    "environmentFile"
  ];

  genericQualityFailures = lib.concatMap (
    tok:
    lib.optional (lib.hasInfix tok firecrawlModuleText) "modules/nixos/firecrawl.nix must not reference forbidden token ${tok}"
  ) genericQualityForbidden;

  # 2. Non-loopback bind & DB auth contract (negative + positive complements)
  unsafeBindMsg = "services.firecrawl.bindAddress must remain loopback when services.firecrawl.useDbAuthentication is false.";
  supabaseRequiredMsg = "services.firecrawl requires SUPABASE_URL in environment or credentialEnvFiles when services.firecrawl.useDbAuthentication is true.";

  unsafeBindIpv4 = mkFirecrawlConfig {
    bindAddress = "0.0.0.0";
    useDbAuthentication = false;
  };
  unsafeBindIpv6 = mkFirecrawlConfig {
    bindAddress = "::";
    useDbAuthentication = false;
  };
  authBindMissingSupabase = mkFirecrawlConfig {
    bindAddress = "0.0.0.0";
    useDbAuthentication = true;
  };
  authBindWithEnvSupabase = mkFirecrawlConfig {
    bindAddress = "0.0.0.0";
    useDbAuthentication = true;
    environment.SUPABASE_URL = "https://supabase.example.invalid";
  };
  authBindWithCredSupabase = mkFirecrawlConfig {
    bindAddress = "0.0.0.0";
    useDbAuthentication = true;
    credentialEnvFiles.SUPABASE_URL = "/run/credentials/firecrawl-supabase-url";
  };
  loopbackBindIpv6 = mkFirecrawlConfig {
    bindAddress = "::1";
    useDbAuthentication = false;
  };
  loopbackBindLocalhost = mkFirecrawlConfig {
    bindAddress = "localhost";
    useDbAuthentication = false;
  };

  unsafeBindFailures =
    lib.optional (
      !(hasExactFailedAssertion unsafeBindMsg unsafeBindIpv4)
    ) "0.0.0.0 without DB auth must trigger exact loopback bind assertion"
    ++ lib.optional (
      !(hasExactFailedAssertion unsafeBindMsg unsafeBindIpv6)
    ) ":: without DB auth must trigger exact loopback bind assertion"
    ++ lib.optional (
      !(hasExactFailedAssertion supabaseRequiredMsg authBindMissingSupabase)
    ) "useDbAuthentication=true without SUPABASE_URL must fail exact assertion"
    ++ lib.optional (
      !(allAssertionsPass authBindWithEnvSupabase)
    ) "0.0.0.0 with useDbAuthentication=true and env SUPABASE_URL must pass"
    ++ lib.optional (
      !(allAssertionsPass authBindWithCredSupabase)
    ) "0.0.0.0 with useDbAuthentication=true and credential SUPABASE_URL must pass"
    ++ lib.optional (
      !(allAssertionsPass loopbackBindIpv6)
    ) "::1 with useDbAuthentication=false must pass assertions"
    ++ lib.optional (
      !(allAssertionsPass loopbackBindLocalhost)
    ) "localhost with useDbAuthentication=false must pass assertions";

  # 3. Local webhooks & unsafe test mode disabled by default
  minimalConfig = mkFirecrawlConfig { };
  minimalFc = minimalConfig.config.services.firecrawl;
  minimalApi = minimalConfig.config.systemd.services.firecrawl-api;
  minimalWorker = minimalConfig.config.systemd.services.firecrawl-worker;
  minimalExtract = minimalConfig.config.systemd.services.firecrawl-extract-worker;
  minimalUnits = [
    minimalApi
    minimalWorker
    minimalExtract
  ];
  minimalFw = minimalConfig.config.networking.firewall;
  minimalReaperTimer = minimalConfig.config.systemd.timers.firecrawl-nuq-reaper;
  minimalRedis = minimalConfig.config.services.redis.servers.firecrawl;
  minimalSlice = minimalConfig.config.systemd.slices.firecrawl.sliceConfig;
  minimalRabbitDist =
    minimalConfig.config.services.rabbitmq.configItems."distribution.listener.interface" or "";

  localWebhooksOverrideCfg = mkFirecrawlConfig {
    environment.ALLOW_LOCAL_WEBHOOKS = true;
  };

  localWebhooksFailures =
    lib.optional minimalFc.allowLocalWebhooks "allowLocalWebhooks must default to false"
    ++ lib.optional minimalFc.allowUnsafeTestMode "allowUnsafeTestMode must default to false"
    ++ lib.optional (
      !(lib.all (u: (u.environment.ALLOW_LOCAL_WEBHOOKS or null) == "false") minimalUnits)
    ) "all default Firecrawl units must set ALLOW_LOCAL_WEBHOOKS=false"
    ++ lib.optional (builtins.any (
      u: u.environment ? TEST_SUITE_SELF_HOSTED
    ) minimalUnits) "default Firecrawl units must omit TEST_SUITE_SELF_HOSTED"
    ++ lib.optional (
      !(lib.all (u: (u.environment.DISABLE_WEBHOOK_DELIVERY or null) == "true") minimalUnits)
    ) "all default Firecrawl units must set DISABLE_WEBHOOK_DELIVERY=true"
    ++ lib.optional (
      !(hasFailedAssertion "ALLOW_LOCAL_WEBHOOKS" localWebhooksOverrideCfg)
    ) "environment must not override module-owned ALLOW_LOCAL_WEBHOOKS";

  # 4. Comprehensive module evaluation & assertion matrix
  expectedSocketPgUrl = "postgresql://firecrawl@/firecrawl?host=%%2Frun%%2Fpostgresql&port=5432";
  expectedIpv6PgUrl = "postgresql://firecrawl@[::1]:5432/firecrawl";
  expectedLoadCredentials = [
    "NUQ_DATABASE_URL:/run/credentials/firecrawl-pg"
    "REDIS_URL:/run/credentials/firecrawl-redis"
    "NUQ_RABBITMQ_URL:/run/credentials/firecrawl-amqp"
    "OPENAI_API_KEY:/run/credentials/firecrawl-openai"
  ];

  credConfig = mkFirecrawlConfig {
    postgresql = {
      enable = false;
      urlFile = "/run/credentials/firecrawl-pg";
    };
    redis = {
      enable = false;
      urlFile = "/run/credentials/firecrawl-redis";
    };
    rabbitmq = {
      enable = false;
      urlFile = "/run/credentials/firecrawl-amqp";
    };
    credentialEnvFiles.OPENAI_API_KEY = "/run/credentials/firecrawl-openai";
    environment.CUSTOM_PCT = "100%safe";
    searxngEndpoint = "http://127.0.0.1:8888";
  };
  credApi = credConfig.config.systemd.services.firecrawl-api;
  credWorker = credConfig.config.systemd.services.firecrawl-worker;
  credExtract = credConfig.config.systemd.services.firecrawl-extract-worker;
  credUnits = [
    credApi
    credWorker
    credExtract
  ];

  nftablesConfig = mkFirecrawlConfigWith {
    extraModules = [
      {
        networking.nftables.enable = true;
      }
    ];
    firecrawlConfig.egressIsolation = {
      allowedLoopbackPorts = [ 8888 ];
      allowedEndpoints = [
        {
          address = "100.64.0.2";
          port = 8080;
        }
      ];
    };
  };
  nftTable = nftablesConfig.config.networking.nftables.tables.firecrawl-egress or { };
  nftContent = nftTable.content or "";
  nftPreCheck = nftablesConfig.config.networking.nftables.preCheckRuleset;
  nftChainSplit = lib.splitString "chain firecrawl-egress" nftContent;
  nftChainOrdered =
    builtins.length nftChainSplit == 2
    && !(lib.hasInfix "chain output" (builtins.head nftChainSplit))
    && lib.hasInfix "chain output" (builtins.elemAt nftChainSplit 1);

  extractDisabledCfg = mkFirecrawlConfig {
    extractWorker.enable = false;
  };
  extractDisabledApi = extractDisabledCfg.config.systemd.services.firecrawl-api;
  extractDisabledNuqBefore = extractDisabledCfg.config.systemd.services.firecrawl-nuq-init.before;

  externalUrlsValidCfg = mkFirecrawlConfig {
    postgresql = {
      enable = false;
      url = "postgresql://firecrawl@127.0.0.1:5433/firecrawl";
    };
    redis = {
      enable = false;
      url = "redis://127.0.0.1:6390";
    };
    rabbitmq = {
      enable = false;
      url = "amqp://127.0.0.1:5673";
    };
  };

  ipv6RabbitCfg = mkFirecrawlConfig {
    rabbitmq.bind = "::1";
  };
  ipv6RabbitApi = ipv6RabbitCfg.config.systemd.services.firecrawl-api;

  unsafeTestModeEnabledCfg = mkFirecrawlConfig {
    allowUnsafeTestMode = true;
  };
  unsafeTestApi = unsafeTestModeEnabledCfg.config.systemd.services.firecrawl-api;

  missingRedisUrl = mkFirecrawlConfig {
    redis.enable = false;
  };
  missingPgUrl = mkFirecrawlConfig {
    postgresql.enable = false;
  };
  missingRabbitUrl = mkFirecrawlConfig {
    rabbitmq.enable = false;
  };
  xorRedisEnableUrl = mkFirecrawlConfig {
    redis = {
      enable = true;
      url = "redis://127.0.0.1:6380";
    };
  };
  xorPgEnableUrl = mkFirecrawlConfig {
    postgresql = {
      enable = true;
      url = "postgresql://firecrawl@127.0.0.1:5432/firecrawl";
    };
  };
  xorRabbitEnableUrl = mkFirecrawlConfig {
    rabbitmq = {
      enable = true;
      url = "amqp://127.0.0.1:5672";
    };
  };
  tcpPgValidIpv4 = mkFirecrawlConfig {
    postgresql = {
      socketDirectory = null;
      bind = "127.0.0.1";
    };
  };
  tcpPgIpv4Auth = tcpPgValidIpv4.config.services.postgresql.authentication;
  tcpPgValidIpv6 = mkFirecrawlConfig {
    postgresql = {
      socketDirectory = null;
      bind = "::1";
    };
  };
  tcpPgIpv6Auth = tcpPgValidIpv6.config.services.postgresql.authentication;
  tcpPgIpv6Api = tcpPgValidIpv6.config.systemd.services.firecrawl-api;
  tcpPgInvalidLocalhost = mkFirecrawlConfig {
    postgresql = {
      socketDirectory = null;
      bind = "localhost";
    };
  };
  tcpPgInvalidWildcard = mkFirecrawlConfig {
    postgresql = {
      socketDirectory = null;
      bind = "0.0.0.0";
    };
  };
  peerAuthMismatch = mkFirecrawlConfig {
    postgresql.user = "other_user";
  };
  zeroPortCfg = mkFirecrawlConfig {
    port = 0;
  };
  portCollisionCfg = mkFirecrawlConfig {
    workerPort = 3002;
  };
  privilegedUserCfg = mkFirecrawlConfig {
    user = "root";
  };
  privilegedGroupCfg = mkFirecrawlConfig {
    group = "wheel";
  };
  privilegedPgUserCfg = mkFirecrawlConfig {
    postgresql.user = "postgres";
  };
  testModeOverrideCfg = mkFirecrawlConfig {
    environment.TEST_SUITE_SELF_HOSTED = true;
  };
  credEnvOverlapCfg = mkFirecrawlConfig {
    environment.OPENAI_API_KEY = "plain-value";
    credentialEnvFiles.OPENAI_API_KEY = "/run/credentials/firecrawl-openai";
  };
  credEnvOwnedCfg = mkFirecrawlConfig {
    credentialEnvFiles.HOST = "/run/credentials/firecrawl-host";
  };
  nonLoopbackRedisCfg = mkFirecrawlConfig {
    redis.bind = "0.0.0.0";
  };
  nonLoopbackRabbitCfg = mkFirecrawlConfig {
    rabbitmq.bind = "0.0.0.0";
  };

  moduleEvalFailures =
    lib.optional (!(allAssertionsPass minimalConfig)) "minimal config must pass assertions"
    ++ lib.optional (
      (minimalApi.environment.HOME or null) != "/var/lib/firecrawl"
      || (minimalApi.environment.XDG_CACHE_HOME or null) != "/var/cache/firecrawl"
      || (minimalApi.environment.HOST or null) != "127.0.0.1"
      || (minimalApi.environment.PORT or null) != "3002"
      || (minimalApi.environment.WORKER_PORT or null) != "3005"
      || (minimalApi.environment.EXTRACT_WORKER_PORT or null) != "3004"
      || (minimalApi.environment.NUQ_WORKER_COUNT or null) != "1"
      || (minimalApi.environment.ENV or null) != "local"
      || (minimalApi.environment.IS_PRODUCTION or null) != "true"
      || (minimalApi.environment.USE_DB_AUTHENTICATION or null) != "false"
      || (minimalApi.environment.LOGGING_LEVEL or null) != "info"
    ) "minimal baseEnvironment core keys mismatch"
    ++ lib.optional (
      (minimalApi.environment.REDIS_URL or null) != "redis://127.0.0.1:6380"
      || (minimalApi.environment.REDIS_RATE_LIMIT_URL or null) != "redis://127.0.0.1:6380"
      || (minimalApi.environment.NUQ_RABBITMQ_URL or null) != "amqp://127.0.0.1:5672"
      || (minimalApi.environment.POSTGRES_HOST or null) != "/run/postgresql"
      || (minimalApi.environment.POSTGRES_PORT or null) != "5432"
      || (minimalApi.environment.POSTGRES_DB or null) != "firecrawl"
      || (minimalApi.environment.POSTGRES_USER or null) != "firecrawl"
      || (minimalApi.environment.NUQ_DATABASE_URL or null) != expectedSocketPgUrl
      || (minimalApi.environment.NUQ_DATABASE_URL_LISTEN or null) != expectedSocketPgUrl
    ) "minimal baseEnvironment backend URLs and %% escaping mismatch"
    ++ lib.optional (
      (minimalApi.environment.NUQ_POD_NAME or null) != "api"
      || (minimalWorker.environment.NUQ_POD_NAME or null) != "worker"
      || (minimalExtract.environment.NUQ_POD_NAME or null) != "extract-worker"
    ) "per-unit NUQ_POD_NAME values mismatch"
    ++ lib.optional (
      minimalApi.serviceConfig.ExecStart != "${pkgs.firecrawl}/bin/firecrawl-api"
      || minimalWorker.serviceConfig.ExecStart != "${pkgs.firecrawl}/bin/firecrawl-worker"
      || minimalExtract.serviceConfig.ExecStart != "${pkgs.firecrawl}/bin/firecrawl-extract-worker"
    ) "minimal ExecStart paths must point directly to package binaries"
    ++ lib.optional (
      minimalApi.serviceConfig.RuntimeDirectory != "firecrawl/api"
      || minimalWorker.serviceConfig.RuntimeDirectory != "firecrawl/worker"
      || minimalExtract.serviceConfig.RuntimeDirectory != "firecrawl/extract-worker"
    ) "Firecrawl units must use distinct per-unit RuntimeDirectory paths"
    ++ lib.optional (
      builtins.any (u: u.serviceConfig ? EnvironmentFile) minimalUnits
      || !(lib.all (u: (u.serviceConfig.LoadCredential or null) == [ ]) minimalUnits)
    ) "minimal units must omit EnvironmentFile and set empty LoadCredential"
    ++ lib.optional (
      (minimalConfig.config.services.epmd.listenStream or null) != "127.0.0.1:4369"
      || minimalRabbitDist != "127.0.0.1"
    ) "epmd.socket and RabbitMQ distribution listener must bind 127.0.0.1"
    ++ lib.optional (
      !(minimalConfig.config.systemd.services ? firecrawl-nuq-reaper)
      || !(minimalConfig.config.systemd.timers ? firecrawl-nuq-reaper)
      || (minimalReaperTimer.timerConfig.OnCalendar or null) != "*:0/15"
      || (minimalReaperTimer.timerConfig.Unit or null) != "firecrawl-nuq-reaper.service"
    ) "firecrawl-nuq-reaper service and timer must be enabled by default"
    ++ lib.optional (
      !(minimalRedis.enable or false)
      || (minimalRedis.settings.maxmemory or null) != "512mb"
      || (minimalRedis.settings.maxmemory-policy or null) != "noeviction"
    ) "redis-firecrawl must enable 512mb maxmemory with noeviction policy"
    ++ lib.optional (
      (minimalSlice.MemoryHigh or null) != "2G"
      || (minimalSlice.MemoryMax or null) != "4G"
      || (minimalSlice.TasksMax or null) != 512
      || !(minimalConfig.config.systemd.targets ? firecrawl)
    ) "firecrawl.slice limits and firecrawl.target must be configured"
    ++ lib.optional (
      !(lib.hasInfix "firecrawl-egress" minimalFw.extraCommands)
      || !(lib.hasInfix "--uid-owner firecrawl" minimalFw.extraCommands)
      || !(lib.hasInfix "127.0.0.0/8 -j REJECT" minimalFw.extraCommands)
      || !(lib.hasInfix "100.64.0.0/10 -j REJECT" minimalFw.extraCommands)
      || !(lib.hasInfix "--dport 6380 -j ACCEPT" minimalFw.extraCommands)
      || !(lib.hasInfix "--dport 5672 -j ACCEPT" minimalFw.extraCommands)
      || !(lib.hasInfix "firecrawl-egress" minimalFw.extraStopCommands)
      || !(builtins.elem "-/run/systemd/resolve/io.systemd.Resolve" (
        minimalApi.serviceConfig.InaccessiblePaths or [ ]
      ))
    ) "default iptables egressIsolation rules and InaccessiblePaths missing"
    ++ lib.optional (
      !(allAssertionsPass nftablesConfig)
      || (nftTable.family or null) != "inet"
      || !nftChainOrdered
      || !(lib.hasInfix ''meta skuid "firecrawl"'' nftPreCheck)
      || !(lib.hasInfix "ruleset.conf" nftPreCheck)
      || !(lib.hasInfix ''meta skuid "firecrawl" jump firecrawl-egress'' nftContent)
      || !(lib.hasInfix "ip daddr 127.0.0.1 tcp dport 8888 accept" nftContent)
      || !(lib.hasInfix "ip daddr 100.64.0.2 tcp dport 8080 accept" nftContent)
      || !(lib.hasInfix "ip daddr 100.64.0.0/10 reject" nftContent)
      || nftablesConfig.config.networking.firewall.extraCommands != ""
    ) "nftables egressIsolation rules, chain order, or preCheckRuleset mismatch"
    ++ lib.optional (
      !(allAssertionsPass credConfig)
      || builtins.any (u: u.serviceConfig ? EnvironmentFile) credUnits
      || (credApi.serviceConfig.LoadCredential or [ ]) != expectedLoadCredentials
      || !(lib.isDerivation credApi.serviceConfig.ExecStart)
      || credApi.environment ? NUQ_DATABASE_URL
      || credApi.environment ? REDIS_URL
      || credApi.environment ? NUQ_RABBITMQ_URL
      || credApi.environment ? POSTGRES_HOST
      || (credApi.environment.CUSTOM_PCT or null) != "100%%safe"
      || (credApi.environment.SEARXNG_ENDPOINT or null) != "http://127.0.0.1:8888"
    ) "LoadCredential wiring, %% escaping, or SEARXNG_ENDPOINT mismatch"
    ++ lib.optional (
      !(allAssertionsPass extractDisabledCfg)
      || extractDisabledCfg.config.systemd.services ? firecrawl-extract-worker
      || extractDisabledApi.environment ? EXTRACT_WORKER_PORT
      || builtins.elem "firecrawl-extract-worker.service" extractDisabledNuqBefore
    ) "extractWorker.enable=false must omit worker unit, port env, and init ordering"
    ++ lib.optional (
      !(allAssertionsPass externalUrlsValidCfg)
    ) "external URLs for all three backends must pass assertions"
    ++ lib.optional (
      !(allAssertionsPass ipv6RabbitCfg)
      || (ipv6RabbitCfg.config.services.epmd.listenStream or null) != "[::1]:4369"
      || (ipv6RabbitApi.environment.NUQ_RABBITMQ_URL or null) != "amqp://[::1]:5672"
    ) "IPv6 RabbitMQ bind must bracket [::1] in epmd listenStream and AMQP URL"
    ++ lib.optional (
      !(allAssertionsPass unsafeTestModeEnabledCfg)
      || (unsafeTestApi.environment.TEST_SUITE_SELF_HOSTED or null) != "true"
    ) "allowUnsafeTestMode=true must emit TEST_SUITE_SELF_HOSTED=true"
    ++ lib.optional (
      !(hasFailedAssertion "Exactly one of services.firecrawl.redis" missingRedisUrl)
    ) "disabled local Redis without url/urlFile must fail assertion"
    ++ lib.optional (
      !(hasFailedAssertion "Exactly one of services.firecrawl.postgresql" missingPgUrl)
    ) "disabled local PostgreSQL without url/urlFile must fail assertion"
    ++ lib.optional (
      !(hasFailedAssertion "Exactly one of services.firecrawl.rabbitmq" missingRabbitUrl)
    ) "disabled local RabbitMQ without url/urlFile must fail assertion"
    ++ lib.optional (
      !(hasFailedAssertion "Exactly one of services.firecrawl.redis" xorRedisEnableUrl)
    ) "redis.enable with redis.url must fail XOR assertion"
    ++ lib.optional (
      !(hasFailedAssertion "Exactly one of services.firecrawl.postgresql" xorPgEnableUrl)
    ) "postgresql.enable with postgresql.url must fail XOR assertion"
    ++ lib.optional (
      !(hasFailedAssertion "Exactly one of services.firecrawl.rabbitmq" xorRabbitEnableUrl)
    ) "rabbitmq.enable with rabbitmq.url must fail XOR assertion"
    ++ lib.optional (
      !(allAssertionsPass tcpPgValidIpv4) || !(lib.hasInfix "127.0.0.1/32 trust" tcpPgIpv4Auth)
    ) "TCP PostgreSQL with 127.0.0.1 must pass and emit /32 trust rule"
    ++ lib.optional (
      !(allAssertionsPass tcpPgValidIpv6)
      || !(lib.hasInfix "::1/128 trust" tcpPgIpv6Auth)
      || (tcpPgIpv6Api.environment.NUQ_DATABASE_URL or null) != expectedIpv6PgUrl
    ) "TCP PostgreSQL with ::1 must pass, bracket [::1], and emit /128 trust rule"
    ++ lib.optional (
      !(hasFailedAssertion "loopback IP literal" tcpPgInvalidLocalhost)
    ) "TCP PostgreSQL must reject localhost bind"
    ++ lib.optional (
      !(hasFailedAssertion "loopback IP literal" tcpPgInvalidWildcard)
    ) "TCP PostgreSQL must reject 0.0.0.0 bind"
    ++ lib.optional (
      !(hasFailedAssertion "peer authentication" peerAuthMismatch)
    ) "Unix-socket PostgreSQL must reject postgresql.user != user"
    ++ lib.optional (
      !(evalFails zeroPortCfg.config.services.firecrawl.port)
    ) "port 0 must be rejected by non-zero port option type"
    ++ lib.optional (
      !(hasFailedAssertion "pairwise disjoint" portCollisionCfg)
    ) "colliding local listener ports must fail assertion"
    ++ lib.optional (
      !(hasFailedAssertion "services.firecrawl.user must not be a privileged" privilegedUserCfg)
    ) "privileged user account must fail assertion"
    ++ lib.optional (
      !(hasFailedAssertion "services.firecrawl.group must not be a privileged" privilegedGroupCfg)
    ) "privileged group account must fail assertion"
    ++ lib.optional (
      !(hasFailedAssertion "postgresql.user must not be a privileged" privilegedPgUserCfg)
    ) "privileged postgresql.user account must fail assertion"
    ++ lib.optional (
      !(hasFailedAssertion "TEST_SUITE_SELF_HOSTED" testModeOverrideCfg)
    ) "TEST_SUITE_SELF_HOSTED in environment must fail module-owned assertion"
    ++ lib.optional (
      !(hasFailedAssertion "must not overlap services.firecrawl.environment" credEnvOverlapCfg)
    ) "overlapping environment and credentialEnvFiles keys must fail assertion"
    ++ lib.optional (
      !(hasFailedAssertion "credentialEnvFiles must not override module-owned" credEnvOwnedCfg)
    ) "module-owned key in credentialEnvFiles must fail assertion"
    ++ lib.optional (
      !(hasFailedAssertion "redis.bind must remain loopback" nonLoopbackRedisCfg)
    ) "non-loopback local Redis bind must fail assertion"
    ++ lib.optional (
      !(hasFailedAssertion "rabbitmq.bind must remain loopback" nonLoopbackRabbitCfg)
    ) "non-loopback local RabbitMQ bind must fail assertion";

  # 5. Deployed pius Firecrawl profile invariants (eval-time)
  piusCfg = pius.config;
  piusFc = piusCfg.services.firecrawl;
  piusApi = piusCfg.systemd.services.firecrawl-api;
  piusWorker = piusCfg.systemd.services.firecrawl-worker;
  piusNuqWorker = piusCfg.systemd.services.firecrawl-nuq-worker;
  piusNuqPrefetch = piusCfg.systemd.services.firecrawl-nuq-prefetch-worker;
  piusNuqReconciler = piusCfg.systemd.services.firecrawl-nuq-reconciler;
  piusRabbitSvc = piusCfg.systemd.services.rabbitmq;
  piusNuqInit = piusCfg.systemd.services.firecrawl-nuq-init;
  piusActiveUnits = [
    piusApi
    piusWorker
    piusNuqWorker
    piusNuqPrefetch
    piusNuqReconciler
  ];
  piusAllUnits = pred: lib.all pred piusActiveUnits;
  piusVhost = piusCfg.services.nginx.virtualHosts."firecrawl.vaz.ovh";
  piusVhostLocExtra = piusVhost.locations."/".extraConfig or "";
  piusTailscaleVhosts = piusCfg.services.nginx.tailscaleAuth.virtualHosts or [ ];
  piusRabbitDist = piusCfg.services.rabbitmq.configItems."distribution.listener.interface" or "";
  piusPersistedDirs = map (d: if builtins.isAttrs d then d.directory else d) (
    piusCfg.environment.persistence."/persist".directories or [ ]
  );
  piusNftablesEnabled = piusCfg.networking.nftables.enable or false;
  piusEgressFirewallOk =
    if piusNftablesEnabled then
      piusCfg.networking.nftables.tables ? firecrawl-egress
      && lib.hasInfix "firecrawl-egress" (
        piusCfg.networking.nftables.tables.firecrawl-egress.content or ""
      )
    else
      lib.hasInfix "firecrawl-egress" (piusCfg.networking.firewall.extraCommands or "")
      && lib.hasInfix "--dport 8888 -j ACCEPT" (piusCfg.networking.firewall.extraCommands or "")
      && lib.hasInfix "firecrawl-egress" (piusCfg.networking.firewall.extraStopCommands or "");
  piusOpenWebuiEnv = piusCfg.services.open-webui.environment or { };
  piusRedisSettings = piusCfg.services.redis.servers.firecrawl.settings or { };
  piusSliceCfg = piusCfg.systemd.slices.firecrawl.sliceConfig or { };

  deployConfigFailures =
    lib.optional (!piusFc.enable) "pius: services.firecrawl must be enabled"
    ++ lib.optional (
      piusFc.bindAddress != "127.0.0.1"
    ) "pius: services.firecrawl.bindAddress must be 127.0.0.1"
    ++ lib.optional (
      piusFc.useDbAuthentication || piusFc.allowLocalWebhooks || piusFc.allowUnsafeTestMode
    ) "pius: useDbAuthentication, allowLocalWebhooks, and allowUnsafeTestMode must stay false"
    ++ lib.optional (
      piusFc.extractWorker.enable || piusCfg.systemd.services ? firecrawl-extract-worker
    ) "pius: extractWorker must remain disabled without an extract worker unit"
    ++ lib.optional (
      !(piusAllUnits (u: (u.environment.ALLOW_LOCAL_WEBHOOKS or null) == "false"))
    ) "pius: Firecrawl units must pin ALLOW_LOCAL_WEBHOOKS=false"
    ++ lib.optional (builtins.any (
      u: u.environment ? TEST_SUITE_SELF_HOSTED
    ) piusActiveUnits) "pius: Firecrawl units must omit TEST_SUITE_SELF_HOSTED"
    ++ lib.optional (builtins.any (
      u: u.serviceConfig ? EnvironmentFile
    ) piusActiveUnits) "pius: Firecrawl units must not use EnvironmentFile"
    ++ lib.optional (
      !(piusAllUnits (u: (u.environment.SEARXNG_ENDPOINT or null) == "http://127.0.0.1:8888"))
    ) "pius: Firecrawl units must wire SEARXNG_ENDPOINT=http://127.0.0.1:8888"
    ++ lib.optional (
      !(piusVhost.forceSSL or false) || (piusVhost.useACMEHost or null) != "vaz.ovh"
    ) "pius: firecrawl.vaz.ovh must enforce forceSSL and useACMEHost=vaz.ovh"
    ++ lib.optional (
      !(builtins.elem "firecrawl.vaz.ovh" piusTailscaleVhosts)
    ) "pius: firecrawl.vaz.ovh must be protected by nginx.tailscaleAuth"
    ++ lib.optional (
      !(lib.hasInfix "client_max_body_size 10m;" (piusVhost.extraConfig or ""))
      || !(lib.hasInfix "gzip off;" piusVhostLocExtra)
      || !(lib.hasInfix "brotli off;" piusVhostLocExtra)
    ) "pius: firecrawl.vaz.ovh must set client_max_body_size 10m, gzip off, and brotli off"
    ++ lib.optional (
      (piusCfg.services.epmd.listenStream or null) != "127.0.0.1:4369"
      || (piusCfg.systemd.sockets.epmd.socketConfig.ListenStream or null) != "127.0.0.1:4369"
      || (piusCfg.systemd.sockets.epmd.listenStreams or [ ]) != [ ]
    ) "pius: epmd.socket must be pinned exclusively to 127.0.0.1:4369"
    ++ lib.optional (
      piusRabbitDist != "127.0.0.1"
    ) "pius: RabbitMQ distribution.listener.interface must be 127.0.0.1"
    ++
      lib.optional
        (
          (piusRabbitSvc.environment.ERL_EPMD_ADDRESS or null) != "127.0.0.1"
          || (piusRabbitSvc.environment.RABBITMQ_NODENAME or null) != "rabbit@localhost"
        )
        "pius: rabbitmq.service must set ERL_EPMD_ADDRESS=127.0.0.1 and RABBITMQ_NODENAME=rabbit@localhost"
    ++ lib.optional (!piusEgressFirewallOk) "pius: firecrawl-egress firewall must be active"
    ++ lib.optional (
      (piusSliceCfg.MemoryMax or null) != "4G"
      || (piusSliceCfg.MemoryHigh or null) != "2G"
      || (piusSliceCfg.CPUQuota or null) != "200%"
      || (piusSliceCfg.TasksMax or null) != 512
      || !(lib.all (u: (u.serviceConfig.Slice or null) == "firecrawl.slice") piusActiveUnits)
    ) "pius: firecrawl.slice limits and unit Slice assignment must be configured"
    ++ lib.optional (
      parseSeconds (piusApi.serviceConfig.TimeoutStartSec or null) <= 15
      || parseSeconds (piusApi.serviceConfig.TimeoutStopSec or null) <= 15
      || parseSeconds (piusWorker.serviceConfig.TimeoutStartSec or null) <= 15
      || parseSeconds (piusWorker.serviceConfig.TimeoutStopSec or null) <= 15
      || parseSeconds (piusRabbitSvc.serviceConfig.TimeoutStartSec or null) <= 15
      || parseSeconds (piusRabbitSvc.serviceConfig.TimeoutStopSec or null) <= 15
      || parseSeconds (piusNuqInit.serviceConfig.TimeoutStartSec or null) <= 15
    ) "pius: Firecrawl, RabbitMQ, and nuq-init timeouts must exceed base.nix 15s default"
    ++ lib.optional (
      !(builtins.elem "/var/lib/rabbitmq" piusPersistedDirs)
      || !(builtins.elem "/var/lib/firecrawl" piusPersistedDirs)
      || !(builtins.elem "/var/lib/postgresql" piusPersistedDirs)
      || builtins.elem "/var/cache/firecrawl" piusPersistedDirs
    ) "pius: /persist must persist rabbitmq, firecrawl, postgres (not cache)"
    ++ lib.optional (
      (piusOpenWebuiEnv.WEB_LOADER_ENGINE or null) != "firecrawl"
      || (piusOpenWebuiEnv.FIRECRAWL_API_BASE_URL or null) != "http://127.0.0.1:3002"
    ) "pius: open-webui must wire WEB_LOADER_ENGINE=firecrawl and FIRECRAWL_API_BASE_URL"
    ++
      lib.optional
        (
          !(piusCfg.systemd.services ? firecrawl-nuq-finisher)
          || !(piusCfg.systemd.services ? firecrawl-nuq-reaper)
          || !(piusCfg.systemd.timers ? firecrawl-nuq-reaper)
          || (piusRedisSettings.maxmemory or null) != "512mb"
          || (piusRedisSettings.maxmemory-policy or null) != "noeviction"
        )
        "pius: firecrawl-nuq-finisher, firecrawl-nuq-reaper, and redis-firecrawl 512mb/noeviction must stay enabled";

  # 6. 2-node offline VM fixtures
  stubImpermanence =
    { lib, ... }:
    {
      options.environment.persistence = lib.mkOption {
        type = lib.types.attrsOf lib.types.anything;
        default = { };
      };
    };

  targetHttpScript = pkgs.writeText "vm-firecrawl-target.py" ''
    import http.server
    import sys

    BIND_IP = sys.argv[1]
    BIND_PORT = int(sys.argv[2])

    HOME_HTML = (
        "<!doctype html><html><head><title>Firecrawl Target</title></head>"
        "<body><main><h1>Firecrawl Target Home</h1>"
        "<p>Firecrawl NixOS 2-node fixture home page.</p>"
        '<p><a href="/page2">Second Page</a></p>'
        "</main></body></html>\n"
    ).encode("utf-8")

    PAGE2_HTML = (
        "<!doctype html><html><head><title>Firecrawl Page 2</title></head>"
        "<body><main><h1>Firecrawl Page Two</h1>"
        "<p>Firecrawl NixOS crawl second page content.</p>"
        "</main></body></html>\n"
    ).encode("utf-8")

    ROBOTS_TXT = b"User-agent: *\nAllow: /\n"


    class Handler(http.server.BaseHTTPRequestHandler):
        def _send(self, code: int, content_type: str, body: bytes):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self._send(200, "text/html; charset=utf-8", HOME_HTML)
            elif self.path == "/page2":
                self._send(200, "text/html; charset=utf-8", PAGE2_HTML)
            elif self.path == "/robots.txt":
                self._send(200, "text/plain; charset=utf-8", ROBOTS_TXT)
            elif self.path == "/redirect-loopback":
                self.send_response(302)
                self.send_header("Location", "http://127.0.0.1:18080/secret")
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif self.path == "/redirect-cgnat":
                self.send_response(302)
                self.send_header("Location", "http://${targetCgnatIp}:18081/secret")
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self._send(404, "text/plain; charset=utf-8", b"not found\n")

        def log_message(self, _fmt, *_args):
            pass


    http.server.ThreadingHTTPServer((BIND_IP, BIND_PORT), Handler).serve_forever()
  '';

  decoyHttpScript = pkgs.writeText "vm-firecrawl-decoy.py" ''
    import http.server
    import sys

    BIND_IP = sys.argv[1]
    BIND_PORT = int(sys.argv[2])
    SECRET_BODY = (sys.argv[3] + "\n").encode("utf-8")


    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(SECRET_BODY)))
            self.end_headers()
            self.wfile.write(SECRET_BODY)

        def log_message(self, _fmt, *_args):
            pass


    http.server.ThreadingHTTPServer((BIND_IP, BIND_PORT), Handler).serve_forever()
  '';

  tailscaleAuthDenyScript = pkgs.writeText "vm-firecrawl-tailscale-auth-deny.py" ''
    import os
    import socket

    if os.environ.get("LISTEN_FDS") == "1":
        srv = socket.fromfd(3, socket.AF_UNIX, socket.SOCK_STREAM)
    else:
        sock_path = "/run/tailscale-nginx-auth/tailscale-nginx-auth.sock"
        if os.path.exists(sock_path):
            os.unlink(sock_path)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(sock_path)
        srv.listen(16)

    while True:
        conn, _addr = srv.accept()
        try:
            conn.settimeout(2.0)
            conn.recv(4096)
            conn.sendall(
                b"HTTP/1.1 401 Unauthorized\r\n"
                b"Content-Type: text/plain\r\n"
                b"Content-Length: 12\r\n"
                b"Connection: close\r\n\r\n"
                b"unauthorized"
            )
        except OSError:
            pass
        finally:
            conn.close()
  '';
in
{
  firecrawl-module-generic-quality = mkEvalCheck "firecrawl-module-generic-quality" genericQualityFailures;

  firecrawl-unsafe-bind-rejected = mkEvalCheck "firecrawl-unsafe-bind-rejected" unsafeBindFailures;

  firecrawl-local-webhooks-disabled-by-default = mkEvalCheck "firecrawl-local-webhooks-disabled-by-default" localWebhooksFailures;

  firecrawl-module-eval = mkEvalCheck "firecrawl-module-eval" moduleEvalFailures;

  firecrawl-deploy-config = mkEvalCheck "firecrawl-deploy-config" deployConfigFailures;

  firecrawl-nixos-smoke = pkgs.testers.runNixOSTest {
    name = "firecrawl-nixos-smoke";

    nodes = {
      target = {
        virtualisation = {
          cores = 1;
          memorySize = 512;
          vlans = [
            1
            2
          ];
        };

        networking = {
          hostName = "target";
          useDHCP = false;
          firewall.enable = false;
          interfaces = {
            eth1.ipv4.addresses = [
              {
                address = targetLanIp;
                prefixLength = 24;
              }
            ];
            eth2.ipv4.addresses = [
              {
                address = targetCgnatIp;
                prefixLength = 24;
              }
            ];
          };
        };

        systemd.services = {
          target-http = {
            description = "Deterministic target HTTP site for Firecrawl scrape/crawl tests";
            wantedBy = [ "multi-user.target" ];
            after = [ "network.target" ];
            serviceConfig = {
              Type = "simple";
              ExecStart = "${pkgs.python3}/bin/python3 ${targetHttpScript} ${targetLanIp} 80";
            };
          };

          target-cgnat-decoy = {
            description = "CGNAT/tailnet decoy HTTP listener for SSRF and egress firewall tests";
            wantedBy = [ "multi-user.target" ];
            after = [ "network.target" ];
            serviceConfig = {
              Type = "simple";
              ExecStart = "${pkgs.python3}/bin/python3 ${decoyHttpScript} ${targetCgnatIp} 18081 TOP_SECRET_TAILNET";
            };
          };
        };

        system.stateVersion = "25.11";
      };

      firecrawl = {
        imports = [
          stubImpermanence
          ../modules/nixos/homer-entries.nix
          firecrawlModule
          ../profiles/nixos/firecrawl.nix
        ];

        virtualisation = {
          cores = 2;
          memorySize = 4096;
          vlans = [
            1
            2
          ];
        };

        networking = {
          hostName = "firecrawl";
          useDHCP = false;
          firewall.enable = true;
          extraHosts = "${targetLanIp} ${targetDomain}";
          interfaces = {
            eth1.ipv4.addresses = [
              {
                address = firecrawlLanIp;
                prefixLength = 24;
              }
            ];
            eth2.ipv4.addresses = [
              {
                address = firecrawlCgnatIp;
                prefixLength = 24;
              }
            ];
          };
        };

        systemd.services = {
          firecrawl-loopback-decoy = {
            description = "Loopback decoy HTTP listener for SSRF and egress firewall proof";
            wantedBy = [ "multi-user.target" ];
            after = [ "network.target" ];
            serviceConfig = {
              Type = "simple";
              ExecStart = "${pkgs.python3}/bin/python3 ${decoyHttpScript} 127.0.0.1 18080 TOP_SECRET_LOOPBACK";
            };
          };

          test-vaz-ovh-cert = {
            description = "Generate offline self-signed TLS cert for firecrawl.vaz.ovh";
            wantedBy = [
              "nginx.service"
              "multi-user.target"
            ];
            before = [ "nginx.service" ];
            serviceConfig = {
              Type = "oneshot";
              RemainAfterExit = true;
            };
            script = ''
              set -euo pipefail
              install -d -m 0750 -o root -g nginx /run/test-certs
              ${pkgs.openssl}/bin/openssl req -x509 -newkey rsa:2048 -nodes \
                -keyout /run/test-certs/vaz.ovh.key \
                -out /run/test-certs/vaz.ovh.crt \
                -days 1 -subj "/CN=*.vaz.ovh" \
                -addext "subjectAltName=DNS:*.vaz.ovh,DNS:vaz.ovh" >/dev/null 2>&1
              chown root:nginx /run/test-certs/vaz.ovh.key /run/test-certs/vaz.ovh.crt
              chmod 0640 /run/test-certs/vaz.ovh.key
              chmod 0644 /run/test-certs/vaz.ovh.crt
            '';
          };

          tailscale-nginx-auth.serviceConfig = {
            ExecStart = lib.mkForce "${pkgs.python3}/bin/python3 ${tailscaleAuthDenyScript}";
            BindPaths = lib.mkForce [ ];
          };
        };

        services = {
          # Disable tailscaled offline; tailscale-nginx-auth stub denies non-tailnet traffic.
          tailscale.enable = lib.mkForce false;

          nginx = {
            enable = true;
            tailscaleAuth.expectedTailnet = "tail01b8d.ts.net";
            virtualHosts."firecrawl.vaz.ovh" = {
              useACMEHost = lib.mkForce null;
              sslCertificate = "/run/test-certs/vaz.ovh.crt";
              sslCertificateKey = "/run/test-certs/vaz.ovh.key";
            };
          };
        };

        environment.systemPackages = [
          pkgs.curl
          pkgs.jq
          pkgs.postgresql
          pkgs.procps
          pkgs.python3
        ];

        system.stateVersion = "25.11";
      };
    };

    testScript = ''
      import json
      import time

      def wait_for_loopback_port(port, timeout=180):
          firecrawl.wait_until_succeeds(
              f"ss -tlnp | grep -E '127\\.0\\.0\\.1:{port}[[:space:]]'",
              timeout=timeout,
          )

      try:
          target.start()
          for unit in ["target-http.service", "target-cgnat-decoy.service"]:
              target.wait_for_unit(unit, timeout=120)
          target.wait_until_succeeds("ss -ltn | grep -F '${targetLanIp}:80'", timeout=30)
          target.wait_until_succeeds("ss -ltn | grep -F '${targetCgnatIp}:18081'", timeout=30)

          firecrawl.start()
          for unit in [
              "firewall.service",
              "postgresql.service",
              "rabbitmq.service",
              "redis-firecrawl.service",
              "firecrawl-nuq-init.service",
              "firecrawl-nuq-finisher.service",
              "firecrawl-api.service",
              "firecrawl-worker.service",
              "firecrawl-nuq-worker.service",
              "firecrawl-nuq-prefetch-worker.service",
              "firecrawl-nuq-reconciler.service",
              "firecrawl-loopback-decoy.service",
              "nginx.service",
          ]:
              firecrawl.wait_for_unit(unit, timeout=240)

          with subtest("nuq-init schema, grants, idempotent re-run, and nuq-reaper"):
              firecrawl.wait_until_succeeds(
                  "systemctl show firecrawl-nuq-init.service -P Result | grep -Fx success",
                  timeout=60,
              )
              table_count = int(
                  firecrawl.succeed(
                      "su -s /bin/sh postgres -c \"${pkgs.postgresql}/bin/psql -X -d firecrawl -tAc "
                      "\\\"SELECT count(*) FROM information_schema.tables WHERE table_schema = 'nuq'\\\"\""
                  ).strip()
              )
              assert table_count >= 4, f"expected >= 4 nuq tables, got {table_count}"
              has_priv = firecrawl.succeed(
                  "su -s /bin/sh postgres -c \"${pkgs.postgresql}/bin/psql -X -d firecrawl -tAc "
                  "\\\"SELECT has_table_privilege('firecrawl', 'nuq.queue_scrape', 'SELECT, INSERT, UPDATE, DELETE')\\\"\""
              ).strip()
              assert has_priv == "t", f"expected firecrawl role privileges on nuq.queue_scrape, got {has_priv!r}"

              firecrawl.systemctl("restart firecrawl-nuq-init.service")
              firecrawl.wait_until_succeeds(
                  "systemctl show firecrawl-nuq-init.service -P Result | grep -Fx success",
                  timeout=60,
              )
              firecrawl.systemctl("start --wait firecrawl-nuq-reaper.service")
              for unit in (
                  "firecrawl-api.service",
                  "firecrawl-worker.service",
                  "firecrawl-nuq-worker.service",
                  "firecrawl-nuq-prefetch-worker.service",
                  "firecrawl-nuq-reconciler.service",
              ):
                  firecrawl.wait_for_unit(unit, timeout=120)
                  env = firecrawl.succeed(f"systemctl show {unit} -P Environment")
                  assert "ALLOW_LOCAL_WEBHOOKS=false" in env, f"{unit} missing ALLOW_LOCAL_WEBHOOKS=false"
                  assert "TEST_SUITE_SELF_HOSTED" not in env, f"{unit} unexpectedly sets TEST_SUITE_SELF_HOSTED"
                  assert "NUQ_DATABASE_URL=postgresql://firecrawl@/firecrawl?host=%2Frun%2Fpostgresql&port=5432" in env
                  assert firecrawl.succeed(f"systemctl show {unit} -P Slice").strip() == "firecrawl.slice"
                  start_timeout = firecrawl.succeed(f"systemctl show {unit} -P TimeoutStartUSec").strip()
                  stop_timeout = firecrawl.succeed(f"systemctl show {unit} -P TimeoutStopUSec").strip()
                  assert start_timeout in ("1min 30s", "90s"), f"unexpected TimeoutStartUSec on {unit}: {start_timeout!r}"
                  assert stop_timeout in ("1min", "60s"), f"unexpected TimeoutStopUSec on {unit}: {stop_timeout!r}"

              rabbit_start_timeout = firecrawl.succeed("systemctl show rabbitmq.service -P TimeoutStartUSec").strip()
              rabbit_stop_timeout = firecrawl.succeed("systemctl show rabbitmq.service -P TimeoutStopUSec").strip()
              assert rabbit_start_timeout in ("1h", "1min 30s", "90s"), (
                  f"unexpected TimeoutStartUSec on rabbitmq.service: {rabbit_start_timeout!r}"
              )
              assert rabbit_stop_timeout in ("1min", "60s", "1h", "1min 30s"), (
                  f"unexpected TimeoutStopUSec on rabbitmq.service: {rabbit_stop_timeout!r}"
              )

              firecrawl.fail("systemctl is-active --quiet firecrawl-extract-worker.service")

          with subtest("all Firecrawl and broker sockets are strictly loopback-only"):
              wait_for_loopback_port(18080, timeout=30)
              for port in (3002, 3005, 3006, 3011, 3012, 6380, 5672, 4369, 25672):
                  wait_for_loopback_port(port, timeout=120)
              for port in (3002, 3004, 3005, 3006, 3011, 3012, 6380, 5672, 4369, 25672):
                  firecrawl.fail(
                      f"ss -tlnp | grep -E '(0\\.0\\.0\\.0|\\*|\\[::\\]|${firecrawlLanIp}|${firecrawlCgnatIp}):{port}[[:space:]]'"
                  )
              firecrawl.fail("ss -tlnp | grep -E ':3004[[:space:]]'")

          with subtest("end-to-end POST /v1/scrape against target node"):
              scrape_raw = firecrawl.succeed(
                  "curl -fsS --max-time 60 -H 'Content-Type: application/json' "
                  "-d '{\"url\":\"http://${targetDomain}/\",\"formats\":[\"markdown\"],\"onlyMainContent\":true}' "
                  "http://127.0.0.1:3002/v1/scrape"
              )
              scrape_json = json.loads(scrape_raw)
              assert scrape_json.get("success") is True, f"scrape failed: {scrape_json}"
              assert "Firecrawl NixOS 2-node fixture home page" in scrape_json["data"]["markdown"]

          with subtest("end-to-end POST /v1/crawl traverses / and /page2 via NUQ"):
              crawl_start = json.loads(
                  firecrawl.succeed(
                      "curl -fsS --max-time 60 -H 'Content-Type: application/json' "
                      "-d '{\"url\":\"http://${targetDomain}/\",\"limit\":5,\"scrapeOptions\":{\"formats\":[\"markdown\"],\"onlyMainContent\":true}}' "
                      "http://127.0.0.1:3002/v1/crawl"
                  )
              )
              assert crawl_start.get("success") is True and crawl_start.get("id"), f"crawl start failed: {crawl_start}"
              crawl_id = crawl_start["id"]

              crawl_result = None
              last_poll = None
              for _ in range(90):
                  poll = json.loads(
                      firecrawl.succeed(f"curl -fsS --max-time 30 http://127.0.0.1:3002/v1/crawl/{crawl_id}")
                  )
                  last_poll = poll
                  status = poll.get("status")
                  if status == "completed":
                      crawl_result = poll
                      break
                  assert status not in ("failed", "cancelled"), f"crawl terminated unexpectedly: {poll}"
                  time.sleep(1)

              assert crawl_result is not None, f"crawl {crawl_id} did not complete within 90s; last poll: {last_poll}"
              docs = crawl_result.get("data", [])
              assert len(docs) >= 2, f"expected >= 2 crawled pages, got {crawl_result}"
              all_markdown = "\n".join(doc.get("markdown", "") for doc in docs)
              assert "Firecrawl NixOS 2-node fixture home page" in all_markdown, f"missing home page: {docs}"
              assert "Firecrawl NixOS crawl second page content" in all_markdown, f"missing /page2: {docs}"

          with subtest("SSRF direct and 302 redirect denial for loopback and CGNAT"):
              assert "TOP_SECRET_LOOPBACK" in firecrawl.succeed(
                  "curl -fsS --max-time 5 http://127.0.0.1:18080/secret"
              )
              assert "TOP_SECRET_TAILNET" in firecrawl.succeed(
                  "curl -fsS --max-time 5 http://${targetCgnatIp}:18081/secret"
              )

              for blocked_url in (
                  "http://127.0.0.1:18080/secret",
                  "http://${targetDomain}/redirect-loopback",
                  "http://${targetCgnatIp}:18081/secret",
                  "http://${targetDomain}/redirect-cgnat",
              ):
                  payload = json.dumps({"url": blocked_url, "formats": ["markdown"]})
                  code = firecrawl.succeed(
                      f"curl -sS --max-time 30 -H 'Content-Type: application/json' "
                      f"-d '{payload}' -o /tmp/firecrawl-ssrf.json -w '%{{http_code}}' "
                      f"http://127.0.0.1:3002/v1/scrape"
                  ).strip()
                  body = firecrawl.succeed("cat /tmp/firecrawl-ssrf.json")
                  assert "TOP_SECRET_LOOPBACK" not in body, f"SSRF leaked loopback secret for {blocked_url}: {body}"
                  assert "TOP_SECRET_TAILNET" not in body, f"SSRF leaked CGNAT secret for {blocked_url}: {body}"
                  if code == "200":
                      parsed = json.loads(body)
                      assert parsed.get("success") is not True, f"SSRF unexpectedly succeeded for {blocked_url}: {parsed}"

          with subtest("kernel UID egress firewall blocks firecrawl user to loopback/CGNAT but allows target"):
              firecrawl.fail(
                  "su -s /bin/sh firecrawl -c '${pkgs.curl}/bin/curl -fsS --max-time 2 http://127.0.0.1:18080/secret'"
              )
              firecrawl.fail(
                  "su -s /bin/sh firecrawl -c '${pkgs.curl}/bin/curl -fsS --max-time 2 http://${targetCgnatIp}:18081/secret'"
              )
              firecrawl.succeed(
                  "su -s /bin/sh firecrawl -c '${pkgs.curl}/bin/curl -fsS --max-time 5 http://${targetDomain}/' "
                  "| grep -F 'Firecrawl NixOS 2-node fixture home page'"
              )

          with subtest("nginx tailscaleAuth boundary rejects unauthorized requests with 401"):
              firecrawl.wait_until_succeeds("ss -ltn | grep -F ':443'", timeout=30)
              code = firecrawl.succeed(
                  "curl -ksS --resolve firecrawl.vaz.ovh:443:127.0.0.1 "
                  "-o /dev/null -w '%{http_code}' https://firecrawl.vaz.ovh/"
              ).strip()
              assert code == "401", f"expected 401 behind tailscaleAuth, got {code}"

          with subtest("chaos recovery after SIGKILL on firecrawl-nuq-worker"):
              worker_pid_before = firecrawl.succeed(
                  "systemctl show -p MainPID --value firecrawl-nuq-worker.service"
              ).strip()
              assert worker_pid_before.isdigit() and int(worker_pid_before) > 1
              firecrawl.succeed("pkill -9 -u firecrawl -f '[n]uq-worker'")
              firecrawl.wait_until_succeeds(
                  f"pid=$(systemctl show -p MainPID --value firecrawl-nuq-worker.service); "
                  f"test \"$(systemctl is-active firecrawl-nuq-worker.service)\" = active "
                  f"&& test \"$pid\" != '{worker_pid_before}' && test \"$pid\" != 0",
                  timeout=90,
              )
              wait_for_loopback_port(3006, timeout=60)
              recovered_raw = firecrawl.succeed(
                  "curl -fsS --max-time 60 -H 'Content-Type: application/json' "
                  "-d '{\"url\":\"http://${targetDomain}/page2\",\"formats\":[\"markdown\"],\"onlyMainContent\":true}' "
                  "http://127.0.0.1:3002/v1/scrape"
              )
              recovered_json = json.loads(recovered_raw)
              assert recovered_json.get("success") is True, f"post-SIGKILL scrape failed: {recovered_json}"
              assert "Firecrawl NixOS crawl second page content" in recovered_json["data"]["markdown"]
      except Exception:
          print(firecrawl.succeed("systemctl --no-pager --full status firewall.service postgresql.service rabbitmq.service redis-firecrawl.service firecrawl-nuq-init.service firecrawl-nuq-reaper.service firecrawl-api.service firecrawl-worker.service nginx.service tailscale-nginx-auth.service || true"))
          print(firecrawl.succeed("journalctl --no-pager -u firecrawl-nuq-init.service -u firecrawl-nuq-reaper.service -u firecrawl-api.service -u firecrawl-worker.service -u nginx.service -n 300 || true"))
          print(firecrawl.succeed("ss -tlnp || true"))
          print(firecrawl.succeed("iptables -L firecrawl-egress -n -v || true"))
          print(firecrawl.succeed("iptables -L OUTPUT -n -v || true"))
          raise
    '';
  };
}
