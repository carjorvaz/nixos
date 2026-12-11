{
  config,
  lib,
  pkgs,
  ...
}:

let
  cfg = config.services.firecrawl;
  urlEncode = lib.strings.escapeURL;

  absPathRegex = "^/[^[:space:]]+$";
  unixNameRegex = "^[a-z_][a-z0-9_-]*$";

  ipv4Octet = "(25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])";
  ipv4Re = "${ipv4Octet}\\.${ipv4Octet}\\.${ipv4Octet}\\.${ipv4Octet}";
  ipv4LoopbackRe = "127\\.${ipv4Octet}\\.${ipv4Octet}\\.${ipv4Octet}";
  ipv4PrefixRe = "(3[0-2]|[12]?[0-9])";

  h = "[0-9a-fA-F]{1,4}";
  ipv6Re = lib.concatStringsSep "|" [
    "(${h}:){7}${h}"
    "(${h}:){1,7}:"
    "(${h}:){1,6}:${h}"
    "(${h}:){1,5}(:${h}){1,2}"
    "(${h}:){1,4}(:${h}){1,3}"
    "(${h}:){1,3}(:${h}){1,4}"
    "(${h}:){1,2}(:${h}){1,5}"
    "${h}:((:${h}){1,6})"
    ":((:${h}){1,7}|:)"
  ];
  ipv6PrefixRe = "(12[0-8]|1[01][0-9]|[1-9]?[0-9])";

  ipv4OrCidrRe = "(${ipv4Re})(/${ipv4PrefixRe})?";
  ipv6OrCidrRe = "(${ipv6Re})(/${ipv6PrefixRe})?";
  bindAddressRegex = "^(localhost|${ipv4Re}|${ipv6Re})$";
  ipv4OrIpv6CidrRegex = "^(${ipv4OrCidrRe}|${ipv6OrCidrRe})$";

  dnsLabel = "[A-Za-z0-9]([A-Za-z0-9-]{0,61}[A-Za-z0-9])?";
  publicHostRegex = "^(localhost|${dnsLabel}(\\.${dnsLabel})+)$";

  isIpv4 = addr: builtins.match "^${ipv4Re}$" addr != null;
  isIpv6 = addr: builtins.match "^${ipv6Re}$" addr != null;
  isIpv6Loopback = addr: addr == "::1" || builtins.match "^0{1,4}(:0{1,4}){6}:0{0,3}1$" addr != null;
  isLoopbackIpLiteral =
    addr: (builtins.match "^${ipv4LoopbackRe}$" addr != null) || isIpv6Loopback addr;
  isLoopbackBindAddress = addr: addr == "localhost" || isLoopbackIpLiteral addr;

  formatHost = host: if lib.hasInfix ":" host then "[${host}]" else host;
  formatHostPort = host: port: "${formatHost host}:${toString port}";

  privilegedAccounts = [
    "root"
    "postgres"
    "wheel"
  ];

  countTrue = xs: builtins.length (builtins.filter lib.id xs);

  redisModeCount = countTrue [
    cfg.redis.enable
    (cfg.redis.url != null)
    (cfg.redis.urlFile != null)
  ];
  postgresqlModeCount = countTrue [
    cfg.postgresql.enable
    (cfg.postgresql.url != null)
    (cfg.postgresql.urlFile != null)
  ];
  rabbitmqModeCount = countTrue [
    cfg.rabbitmq.enable
    (cfg.rabbitmq.url != null)
    (cfg.rabbitmq.urlFile != null)
  ];

  redisUnit =
    if cfg.redis.serverName == "" then "redis.service" else "redis-${cfg.redis.serverName}.service";

  redisUrl =
    if cfg.redis.url != null then
      cfg.redis.url
    else
      "redis://${formatHostPort cfg.redis.bind cfg.redis.port}";

  postgresqlUrl =
    if cfg.postgresql.url != null then
      cfg.postgresql.url
    else if cfg.postgresql.socketDirectory != null then
      "postgresql://${urlEncode cfg.postgresql.user}@/${urlEncode cfg.postgresql.database}?host=${urlEncode cfg.postgresql.socketDirectory}&port=${toString cfg.postgresql.port}"
    else
      "postgresql://${urlEncode cfg.postgresql.user}@${formatHostPort cfg.postgresql.bind cfg.postgresql.port}/${urlEncode cfg.postgresql.database}";

  rabbitmqUrl =
    if cfg.rabbitmq.url != null then
      cfg.rabbitmq.url
    else
      "amqp://${formatHostPort cfg.rabbitmq.bind cfg.rabbitmq.port}";

  postgresqlBindCidr =
    if isIpv6 cfg.postgresql.bind then "${cfg.postgresql.bind}/128" else "${cfg.postgresql.bind}/32";

  rabbitmqListenIp = if cfg.rabbitmq.bind == "localhost" then "127.0.0.1" else cfg.rabbitmq.bind;

  postgresqlUnit = "postgresql.service";
  postgresqlSetupUnit = "postgresql-setup.service";
  rabbitmqUnit = "rabbitmq.service";
  nuqInitUnit = "firecrawl-nuq-init.service";

  dependencyUnits =
    lib.optional cfg.redis.enable redisUnit
    ++ lib.optional cfg.rabbitmq.enable rabbitmqUnit
    ++ lib.optionals cfg.postgresql.enable [
      postgresqlUnit
      postgresqlSetupUnit
      nuqInitUnit
    ];

  postgresqlPackage = config.services.postgresql.finalPackage or config.services.postgresql.package;
  psql = "${postgresqlPackage}/bin/psql";
  psqlConnectionArgs =
    if cfg.postgresql.socketDirectory != null then
      "-h ${lib.escapeShellArg cfg.postgresql.socketDirectory} -p ${toString cfg.postgresql.port}"
    else
      "-p ${toString cfg.postgresql.port}";

  nuqInitScript = pkgs.writeShellScript "firecrawl-nuq-init" ''
    set -euo pipefail

    ${psql} -X ${psqlConnectionArgs} -v ON_ERROR_STOP=1 -d ${lib.escapeShellArg cfg.postgresql.database} -f ${./firecrawl-nuq-schema.sql}
    ${psql} -X ${psqlConnectionArgs} -v ON_ERROR_STOP=1 -d ${lib.escapeShellArg cfg.postgresql.database} <<'SQL'
    GRANT ALL PRIVILEGES ON DATABASE "${cfg.postgresql.database}" TO "${cfg.postgresql.user}";
    GRANT USAGE, CREATE ON SCHEMA nuq TO "${cfg.postgresql.user}";
    GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA nuq TO "${cfg.postgresql.user}";
    GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA nuq TO "${cfg.postgresql.user}";
    ALTER DEFAULT PRIVILEGES IN SCHEMA nuq GRANT ALL PRIVILEGES ON TABLES TO "${cfg.postgresql.user}";
    ALTER DEFAULT PRIVILEGES IN SCHEMA nuq GRANT ALL PRIVILEGES ON SEQUENCES TO "${cfg.postgresql.user}";
    GRANT USAGE ON TYPE nuq.job_status TO "${cfg.postgresql.user}";
    GRANT USAGE ON TYPE nuq.group_status TO "${cfg.postgresql.user}";
    SQL
  '';

  nuqFinisherSql = pkgs.writeText "firecrawl-nuq-finisher.sql" ''
    UPDATE nuq.queue_scrape
    SET status = 'queued'::nuq.job_status, lock = NULL, locked_at = NULL, stalls = COALESCE(stalls, 0) + 1
    WHERE locked_at <= now() - interval '1 minute'
      AND status = 'active'::nuq.job_status
      AND COALESCE(stalls, 0) < 9;

    WITH stallfail AS (
      UPDATE nuq.queue_scrape
      SET status = 'failed'::nuq.job_status, lock = NULL, locked_at = NULL, stalls = COALESCE(stalls, 0) + 1,
          finished_at = now(), failedreason = COALESCE(failedreason, 'Job stalled')
      WHERE locked_at <= now() - interval '1 minute'
        AND status = 'active'::nuq.job_status
        AND COALESCE(stalls, 0) >= 9
      RETURNING id
    )
    SELECT pg_notify('nuq.queue_scrape', (id::text || '|failed')) FROM stallfail;

    UPDATE nuq.queue_crawl_finished
    SET status = 'queued'::nuq.job_status, lock = NULL, locked_at = NULL, stalls = COALESCE(stalls, 0) + 1
    WHERE locked_at <= now() - interval '1 minute'
      AND status = 'active'::nuq.job_status
      AND COALESCE(stalls, 0) < 9;

    WITH stallfail AS (
      UPDATE nuq.queue_crawl_finished
      SET status = 'failed'::nuq.job_status, lock = NULL, locked_at = NULL, stalls = COALESCE(stalls, 0) + 1,
          finished_at = now(), failedreason = COALESCE(failedreason, 'Job stalled')
      WHERE locked_at <= now() - interval '1 minute'
        AND status = 'active'::nuq.job_status
        AND COALESCE(stalls, 0) >= 9
      RETURNING id
    )
    SELECT pg_notify('nuq.queue_crawl_finished', (id::text || '|failed')) FROM stallfail;

    WITH finished_groups AS (
      UPDATE nuq.group_crawl
      SET status = 'completed'::nuq.group_status,
          expires_at = now() + MAKE_INTERVAL(secs => nuq.group_crawl.ttl / 1000)
      WHERE status = 'active'::nuq.group_status
        AND created_at <= now() - interval '2 seconds'
        AND NOT EXISTS (
          SELECT 1 FROM nuq.queue_scrape
          WHERE nuq.queue_scrape.status IN ('active', 'queued')
            AND nuq.queue_scrape.group_id = nuq.group_crawl.id
        )
        AND NOT EXISTS (
          SELECT 1 FROM nuq.queue_scrape_backlog
          WHERE nuq.queue_scrape_backlog.group_id = nuq.group_crawl.id
        )
      RETURNING id, owner_id
    )
    INSERT INTO nuq.queue_crawl_finished (data, owner_id, group_id)
    SELECT '{}'::jsonb, finished_groups.owner_id, finished_groups.id
    FROM finished_groups;
  '';

  nuqFinisherScript = pkgs.writeShellScript "firecrawl-nuq-finisher" ''
    set -euo pipefail
    trap 'exit 0' TERM INT

    while true; do
      ${psql} -qX ${psqlConnectionArgs} -v ON_ERROR_STOP=1 -d ${lib.escapeShellArg cfg.postgresql.database} -f ${nuqFinisherSql}
      ${pkgs.coreutils}/bin/sleep 5 &
      wait $!
    done
  '';

  retentionInterval = "${toString cfg.nuqReaper.retentionHours} hours";
  nuqReaperScript = pkgs.writeShellScript "firecrawl-nuq-reaper" ''
    set -euo pipefail

    ${psql} -X ${psqlConnectionArgs} -v ON_ERROR_STOP=1 -d ${lib.escapeShellArg cfg.postgresql.database} <<'SQL'
    DELETE FROM nuq.queue_scrape
    WHERE status = 'completed'::nuq.job_status
      AND group_id IS NULL
      AND created_at < now() - interval '${retentionInterval}'
      AND (finished_at IS NULL OR finished_at < now() - interval '${retentionInterval}');

    DELETE FROM nuq.queue_scrape
    WHERE status = 'failed'::nuq.job_status
      AND group_id IS NULL
      AND created_at < now() - interval '${retentionInterval}'
      AND (finished_at IS NULL OR finished_at < now() - interval '${retentionInterval}');

    DELETE FROM nuq.queue_crawl_finished
    WHERE status = 'completed'::nuq.job_status
      AND group_id IS NULL
      AND created_at < now() - interval '${retentionInterval}'
      AND (finished_at IS NULL OR finished_at < now() - interval '${retentionInterval}');

    DELETE FROM nuq.queue_crawl_finished
    WHERE status = 'failed'::nuq.job_status
      AND group_id IS NULL
      AND created_at < now() - interval '${retentionInterval}'
      AND (finished_at IS NULL OR finished_at < now() - interval '${retentionInterval}');

    DELETE FROM nuq.queue_scrape_backlog
    WHERE times_out_at IS NOT NULL
      AND times_out_at < now();

    WITH victims AS (
      SELECT id FROM nuq.group_crawl
      WHERE status = 'completed'::nuq.group_status
        AND expires_at IS NOT NULL
        AND expires_at < now()
      ORDER BY expires_at
      LIMIT 500
      FOR UPDATE SKIP LOCKED
    ), cleaned_groups AS (
      DELETE FROM nuq.group_crawl
      WHERE id IN (SELECT id FROM victims)
      RETURNING id
    ), cleaned_scrape AS (
      DELETE FROM nuq.queue_scrape
      WHERE group_id IN (SELECT id FROM cleaned_groups)
    ), cleaned_backlog AS (
      DELETE FROM nuq.queue_scrape_backlog
      WHERE group_id IN (SELECT id FROM cleaned_groups)
    )
    DELETE FROM nuq.queue_crawl_finished
    WHERE group_id IN (SELECT id FROM cleaned_groups);
    SQL
  '';

  toEnvValue = value: if lib.isBool value then lib.boolToString value else toString value;
  toSystemdEnvironmentValue = value: lib.replaceStrings [ "%" ] [ "%%" ] (toEnvValue value);

  baseEnvironment = {
    HOME = "/var/lib/firecrawl";
    XDG_CACHE_HOME = "/var/cache/firecrawl";

    HOST = cfg.bindAddress;
    PORT = cfg.port;
    ENV = "local";
    IS_PRODUCTION = true;

    USE_DB_AUTHENTICATION = cfg.useDbAuthentication;
    ALLOW_LOCAL_WEBHOOKS = cfg.allowLocalWebhooks;

    WORKER_PORT = cfg.workerPort;
    NUQ_WORKER_PORT = cfg.nuqWorkerPort;
    NUQ_PREFETCH_WORKER_PORT = cfg.nuqPrefetchWorkerPort;
    NUQ_PREFETCH_REPLICAS = 1;
    NUQ_RECONCILER_WORKER_PORT = cfg.nuqReconcilerWorkerPort;
    NUQ_WORKER_COUNT = cfg.nuqWorkerCount;

    DISABLE_WEBHOOK_DELIVERY = true;
    LOGGING_LEVEL = cfg.logLevel;
  }
  // lib.optionalAttrs cfg.extractWorker.enable {
    EXTRACT_WORKER_PORT = cfg.extractWorkerPort;
  }
  // lib.optionalAttrs (cfg.redis.urlFile == null) {
    REDIS_URL = redisUrl;
    REDIS_RATE_LIMIT_URL = redisUrl;
  }
  // lib.optionalAttrs cfg.postgresql.enable {
    POSTGRES_HOST =
      if cfg.postgresql.socketDirectory != null then
        cfg.postgresql.socketDirectory
      else
        cfg.postgresql.bind;
    POSTGRES_PORT = cfg.postgresql.port;
    POSTGRES_DB = cfg.postgresql.database;
    POSTGRES_USER = cfg.postgresql.user;
  }
  // lib.optionalAttrs (cfg.postgresql.urlFile == null) {
    NUQ_DATABASE_URL = postgresqlUrl;
    NUQ_DATABASE_URL_LISTEN = postgresqlUrl;
  }
  // lib.optionalAttrs (cfg.rabbitmq.urlFile == null) {
    NUQ_RABBITMQ_URL = rabbitmqUrl;
  }
  // lib.optionalAttrs cfg.allowUnsafeTestMode {
    TEST_SUITE_SELF_HOSTED = true;
  }
  // lib.optionalAttrs (cfg.playwrightMicroserviceUrl != null) {
    PLAYWRIGHT_MICROSERVICE_URL = cfg.playwrightMicroserviceUrl;
  }
  // lib.optionalAttrs (cfg.searxngEndpoint != null) {
    SEARXNG_ENDPOINT = cfg.searxngEndpoint;
  }
  // lib.optionalAttrs (cfg.publicUrl != null) {
    FIRECRAWL_APP_SCHEME = "https";
    FIRECRAWL_APP_HOST = cfg.publicUrl;
    FIRECRAWL_APP_PORT = "443";
  };

  moduleOwnedEnvironmentKeys = lib.unique (
    lib.attrNames baseEnvironment
    ++ [
      "EXTRACT_WORKER_PORT"
      "REDIS_URL"
      "REDIS_RATE_LIMIT_URL"
      "POSTGRES_HOST"
      "POSTGRES_PORT"
      "POSTGRES_DB"
      "POSTGRES_USER"
      "NUQ_DATABASE_URL"
      "NUQ_DATABASE_URL_LISTEN"
      "NUQ_RABBITMQ_URL"
      "TEST_SUITE_SELF_HOSTED"
      "PLAYWRIGHT_MICROSERVICE_URL"
      "SEARXNG_ENDPOINT"
      "FIRECRAWL_APP_SCHEME"
      "FIRECRAWL_APP_HOST"
      "FIRECRAWL_APP_PORT"
      "NUQ_POD_NAME"
    ]
  );

  envKeyRe = "^[A-Z_][A-Z0-9_]*$";
  isValidEnvKey = key: builtins.match envKeyRe key != null;

  invalidEnvironmentKeys = lib.filter (key: !(isValidEnvKey key)) (lib.attrNames cfg.environment);
  newlineEnvironmentKeys = lib.attrNames (
    lib.filterAttrs (
      _: value:
      let
        rendered = toEnvValue value;
      in
      lib.hasInfix "\n" rendered || lib.hasInfix "\r" rendered
    ) cfg.environment
  );
  overriddenModuleEnvironmentKeys = lib.intersectLists moduleOwnedEnvironmentKeys (
    lib.attrNames cfg.environment
  );

  invalidCredentialEnvKeys = lib.filter (key: !(isValidEnvKey key)) (
    lib.attrNames cfg.credentialEnvFiles
  );
  overriddenCredentialEnvKeys = lib.intersectLists moduleOwnedEnvironmentKeys (
    lib.attrNames cfg.credentialEnvFiles
  );
  overlappingEnvAndCredentialKeys = lib.intersectLists (lib.attrNames cfg.environment) (
    lib.attrNames cfg.credentialEnvFiles
  );

  hasSupabaseUrl =
    (cfg.environment ? SUPABASE_URL && toEnvValue cfg.environment.SUPABASE_URL != "")
    || (cfg.credentialEnvFiles ? SUPABASE_URL);

  unownedExtraEnvironment = builtins.removeAttrs cfg.environment moduleOwnedEnvironmentKeys;

  serviceEnvironment = lib.mapAttrs (_: toSystemdEnvironmentValue) (
    lib.filterAttrs (_: value: value != null) (unownedExtraEnvironment // baseEnvironment)
  );

  credentialsDirectory = "$CREDENTIALS_DIRECTORY";

  urlCredentialSpecs =
    lib.optional (cfg.postgresql.urlFile != null) {
      credentialName = "NUQ_DATABASE_URL";
      file = cfg.postgresql.urlFile;
      envVars = [
        "NUQ_DATABASE_URL"
        "NUQ_DATABASE_URL_LISTEN"
      ];
    }
    ++ lib.optional (cfg.redis.urlFile != null) {
      credentialName = "REDIS_URL";
      file = cfg.redis.urlFile;
      envVars = [
        "REDIS_URL"
        "REDIS_RATE_LIMIT_URL"
      ];
    }
    ++ lib.optional (cfg.rabbitmq.urlFile != null) {
      credentialName = "NUQ_RABBITMQ_URL";
      file = cfg.rabbitmq.urlFile;
      envVars = [ "NUQ_RABBITMQ_URL" ];
    };

  validCredentialEnvFiles = lib.filterAttrs (
    key: _: isValidEnvKey key && !(lib.elem key moduleOwnedEnvironmentKeys)
  ) cfg.credentialEnvFiles;

  envCredentialSpecs = lib.mapAttrsToList (key: file: {
    credentialName = key;
    inherit file;
    envVars = [ key ];
  }) validCredentialEnvFiles;

  runtimeCredentialSpecs = urlCredentialSpecs ++ envCredentialSpecs;
  secretCredentials = map (spec: "${spec.credentialName}:${spec.file}") runtimeCredentialSpecs;

  mkStartScript =
    executable:
    pkgs.writeShellScript "${executable}-start" (
      ''
        set -eu
      ''
      + lib.concatMapStringsSep "\n" (spec: ''
        value=$(${pkgs.coreutils}/bin/tr -d '\r\n' < "${credentialsDirectory}/${spec.credentialName}")
        if [ -z "$value" ]; then
          echo "${spec.credentialName} is empty; refusing to start with an empty credential" >&2
          exit 1
        fi
        ${lib.concatMapStringsSep "\n" (envVar: ''export ${envVar}="$value"'') spec.envVars}
        unset value
      '') runtimeCredentialSpecs
      + ''
        exec ${lib.escapeShellArg "${cfg.package}/bin/${executable}"}
      ''
    );

  activeLocalListeners = [
    {
      name = "port";
      inherit (cfg) port;
    }
    {
      name = "workerPort";
      port = cfg.workerPort;
    }
    {
      name = "nuqWorkerPort";
      port = cfg.nuqWorkerPort;
    }
    {
      name = "nuqPrefetchWorkerPort";
      port = cfg.nuqPrefetchWorkerPort;
    }
    {
      name = "nuqReconcilerWorkerPort";
      port = cfg.nuqReconcilerWorkerPort;
    }
  ]
  ++ lib.optional cfg.extractWorker.enable {
    name = "extractWorkerPort";
    port = cfg.extractWorkerPort;
  }
  ++ lib.optional cfg.redis.enable {
    name = "redis.port";
    inherit (cfg.redis) port;
  }
  ++ lib.optional cfg.rabbitmq.enable {
    name = "rabbitmq.port";
    inherit (cfg.rabbitmq) port;
  }
  ++ lib.optional (cfg.postgresql.enable && cfg.postgresql.socketDirectory == null) {
    name = "postgresql.port";
    inherit (cfg.postgresql) port;
  };

  collidingPortGroups = lib.filterAttrs (_: entries: builtins.length entries > 1) (
    lib.groupBy (entry: toString entry.port) activeLocalListeners
  );
  portCollisionSummary = lib.concatStringsSep "; " (
    lib.mapAttrsToList (
      portStr: entries: "${portStr} (${lib.concatStringsSep ", " (map (e: e.name) entries)})"
    ) collidingPortGroups
  );

  useNftables = config.networking.nftables.enable or false;
  sliceUnitName = lib.removeSuffix ".slice" cfg.resources.slice;

  firecrawlListeningPorts = [
    cfg.port
    cfg.workerPort
    cfg.nuqWorkerPort
    cfg.nuqPrefetchWorkerPort
    cfg.nuqReconcilerWorkerPort
  ]
  ++ lib.optional cfg.extractWorker.enable cfg.extractWorkerPort;

  localServiceTcpTargets =
    lib.optional cfg.redis.enable {
      address = if cfg.redis.bind == "localhost" then "127.0.0.1" else cfg.redis.bind;
      inherit (cfg.redis) port;
    }
    ++ lib.optional cfg.rabbitmq.enable {
      address = rabbitmqListenIp;
      inherit (cfg.rabbitmq) port;
    }
    ++ lib.optional (cfg.postgresql.enable && cfg.postgresql.socketDirectory == null) {
      address = cfg.postgresql.bind;
      inherit (cfg.postgresql) port;
    };

  egressLoopbackPorts = lib.unique (
    map (t: t.port) localServiceTcpTargets ++ cfg.egressIsolation.allowedLoopbackPorts
  );

  allowedIpv4Endpoints =
    lib.filter (t: isIpv4 t.address && t.address != "127.0.0.1") localServiceTcpTargets
    ++ lib.filter (ep: !(lib.hasInfix ":" ep.address)) cfg.egressIsolation.allowedEndpoints;

  allowedIpv6Endpoints =
    lib.filter (t: isIpv6 t.address && t.address != "::1") localServiceTcpTargets
    ++ lib.filter (ep: lib.hasInfix ":" ep.address) cfg.egressIsolation.allowedEndpoints;

  blockedIpv4Cidrs = [
    "127.0.0.0/8"
    "10.0.0.0/8"
    "172.16.0.0/12"
    "192.168.0.0/16"
    "100.64.0.0/10"
    "169.254.0.0/16"
    "0.0.0.0/8"
  ];

  blockedIpv6Cidrs = [
    "::1/128"
    "fc00::/7"
    "fe80::/10"
    "::ffff:0:0/96"
  ];

  iptablesAllowPort =
    bin: dest: proto: portFlag: port:
    "${bin} -A firecrawl-egress -d ${dest} -p ${proto} ${portFlag} ${toString port} -j ACCEPT";

  ip6tablesAllowPort =
    dest: proto: portFlag: port:
    "  " + iptablesAllowPort "ip6tables" dest proto portFlag port;

  iptablesRejectCidr = bin: cidr: "${bin} -A firecrawl-egress -d ${cidr} -j REJECT";

  ipv4EgressRuleLines = [
    "iptables -N firecrawl-egress 2>/dev/null || true"
    "iptables -F firecrawl-egress"
    "iptables -A firecrawl-egress -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT"
  ]
  ++ map (iptablesAllowPort "iptables" "127.0.0.0/8" "tcp" "--sport") firecrawlListeningPorts
  ++ [
    (iptablesAllowPort "iptables" "127.0.0.1/32" "udp" "--dport" 53)
    (iptablesAllowPort "iptables" "127.0.0.1/32" "tcp" "--dport" 53)
    (iptablesAllowPort "iptables" "127.0.0.53/32" "udp" "--dport" 53)
    (iptablesAllowPort "iptables" "127.0.0.53/32" "tcp" "--dport" 53)
  ]
  ++ map (iptablesAllowPort "iptables" "127.0.0.1/32" "tcp" "--dport") egressLoopbackPorts
  ++ map (ep: iptablesAllowPort "iptables" ep.address "tcp" "--dport" ep.port) allowedIpv4Endpoints
  ++ map (iptablesRejectCidr "iptables") blockedIpv4Cidrs
  ++ [
    "while iptables -D OUTPUT -m owner --uid-owner ${cfg.user} -j firecrawl-egress 2>/dev/null; do :; done"
    "iptables -I OUTPUT 1 -m owner --uid-owner ${cfg.user} -j firecrawl-egress"
  ];

  ipv6EgressRuleLines = [
    "  ip6tables -N firecrawl-egress 2>/dev/null || true"
    "  ip6tables -F firecrawl-egress"
    "  ip6tables -A firecrawl-egress -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT"
  ]
  ++ map (ip6tablesAllowPort "::1/128" "tcp" "--sport") firecrawlListeningPorts
  ++ [
    (ip6tablesAllowPort "::1/128" "udp" "--dport" 53)
    (ip6tablesAllowPort "::1/128" "tcp" "--dport" 53)
  ]
  ++ map (ip6tablesAllowPort "::1/128" "tcp" "--dport") egressLoopbackPorts
  ++ map (ep: ip6tablesAllowPort ep.address "tcp" "--dport" ep.port) allowedIpv6Endpoints
  ++ map (cidr: "  " + iptablesRejectCidr "ip6tables" cidr) blockedIpv6Cidrs
  ++ [
    "  while ip6tables -D OUTPUT -m owner --uid-owner ${cfg.user} -j firecrawl-egress 2>/dev/null; do :; done"
    "  ip6tables -I OUTPUT 1 -m owner --uid-owner ${cfg.user} -j firecrawl-egress"
  ];

  iptablesExtraCommands = lib.concatStringsSep "\n" (
    ipv4EgressRuleLines
    ++ [
      "if command -v ip6tables >/dev/null 2>&1 && ip6tables -L -n >/dev/null 2>&1; then"
    ]
    ++ ipv6EgressRuleLines
    ++ [
      "fi"
    ]
  );

  iptablesExtraStopCommands = ''
    while iptables -D OUTPUT -m owner --uid-owner ${cfg.user} -j firecrawl-egress 2>/dev/null; do :; done
    iptables -F firecrawl-egress 2>/dev/null || true
    iptables -X firecrawl-egress 2>/dev/null || true
    if command -v ip6tables >/dev/null 2>&1 && ip6tables -L -n >/dev/null 2>&1; then
      while ip6tables -D OUTPUT -m owner --uid-owner ${cfg.user} -j firecrawl-egress 2>/dev/null; do :; done
      ip6tables -F firecrawl-egress 2>/dev/null || true
      ip6tables -X firecrawl-egress 2>/dev/null || true
    fi
  '';

  nftablesEgressRuleLines = [
    "  ct state established,related accept"
  ]
  ++ map (p: "  ip daddr 127.0.0.0/8 tcp sport ${toString p} accept") firecrawlListeningPorts
  ++ map (p: "  ip6 daddr ::1/128 tcp sport ${toString p} accept") firecrawlListeningPorts
  ++ [
    "  ip daddr { 127.0.0.1, 127.0.0.53 } udp dport 53 accept"
    "  ip daddr { 127.0.0.1, 127.0.0.53 } tcp dport 53 accept"
    "  ip6 daddr ::1 udp dport 53 accept"
    "  ip6 daddr ::1 tcp dport 53 accept"
  ]
  ++ map (p: "  ip daddr 127.0.0.1 tcp dport ${toString p} accept") egressLoopbackPorts
  ++ map (p: "  ip6 daddr ::1 tcp dport ${toString p} accept") egressLoopbackPorts
  ++ map (ep: "  ip daddr ${ep.address} tcp dport ${toString ep.port} accept") allowedIpv4Endpoints
  ++ map (ep: "  ip6 daddr ${ep.address} tcp dport ${toString ep.port} accept") allowedIpv6Endpoints
  ++ map (cidr: "  ip daddr ${cidr} reject") blockedIpv4Cidrs
  ++ map (cidr: "  ip6 daddr ${cidr} reject") blockedIpv6Cidrs;

  nftablesEgressRules = lib.concatStringsSep "\n" (
    [
      "chain firecrawl-egress {"
    ]
    ++ nftablesEgressRuleLines
    ++ [
      "}"
      ""
      "chain output {"
      "  type filter hook output priority filter; policy accept;"
      "  meta skuid \"${cfg.user}\" jump firecrawl-egress"
      "}"
    ]
  );

  postgresOneshotHardening = {
    Type = "oneshot";
    User = "postgres";
    Group = "postgres";
    UMask = "0077";
    AmbientCapabilities = "";
    CapabilityBoundingSet = "";
    LockPersonality = true;
    MemoryDenyWriteExecute = true;
    NoNewPrivileges = true;
    PrivateDevices = true;
    PrivateMounts = true;
    PrivateTmp = true;
    ProtectClock = true;
    ProtectControlGroups = true;
    ProtectHome = true;
    ProtectHostname = true;
    ProtectKernelLogs = true;
    ProtectKernelModules = true;
    ProtectKernelTunables = true;
    ProtectProc = "invisible";
    ProtectSystem = "strict";
    RemoveIPC = true;
    RestrictAddressFamilies =
      if cfg.postgresql.socketDirectory != null then
        [ "AF_UNIX" ]
      else
        [
          "AF_UNIX"
          "AF_INET"
          "AF_INET6"
        ];
    RestrictNamespaces = true;
    RestrictRealtime = true;
    RestrictSUIDSGID = true;
    SystemCallArchitectures = "native";
    SystemCallErrorNumber = "EPERM";
    SystemCallFilter = [
      "@system-service"
      "~@privileged"
      "~@resources"
    ];
  };

  serviceConfig = {
    User = cfg.user;
    Group = cfg.group;
    Slice = cfg.resources.slice;
    StateDirectory = "firecrawl";
    StateDirectoryMode = "0700";
    CacheDirectory = "firecrawl";
    CacheDirectoryMode = "0700";
    RuntimeDirectoryMode = "0700";
    LoadCredential = secretCredentials;
    UMask = "0077";
    Restart = "on-failure";
    RestartSec = "5s";
    TimeoutStartSec = "90s";
    TimeoutStopSec = "60s";

    AmbientCapabilities = "";
    CapabilityBoundingSet = "";
    InaccessiblePaths = lib.optionals cfg.egressIsolation.enable [
      "-/run/systemd/resolve/io.systemd.Resolve"
      "-/run/avahi-daemon/socket"
    ];
    LockPersonality = true;
    NoNewPrivileges = true;
    PrivateDevices = true;
    PrivateMounts = true;
    PrivateTmp = true;
    ProtectClock = true;
    ProtectControlGroups = true;
    ProtectHome = true;
    ProtectHostname = true;
    ProtectKernelLogs = true;
    ProtectKernelModules = true;
    ProtectKernelTunables = true;
    ProtectProc = "invisible";
    ProtectSystem = "strict";
    RemoveIPC = true;
    RestrictAddressFamilies = [
      "AF_UNIX"
      "AF_INET"
      "AF_INET6"
      "AF_NETLINK"
    ];
    RestrictNamespaces = true;
    RestrictRealtime = true;
    RestrictSUIDSGID = true;
    SystemCallArchitectures = "native";
    # Return EPERM instead of SIGSYS so Node.js/V8 speculative resource calls
    # degrade cleanly while seccomp still enforces ~@privileged and ~@resources.
    SystemCallErrorNumber = "EPERM";
    SystemCallFilter = [
      "@system-service"
      "~@privileged"
      "~@resources"
    ];
  };

  mkFirecrawlService =
    {
      description,
      executable,
      runtimeDirectory,
      extraEnvironment ? { },
    }:
    {
      inherit description;
      wantedBy = [
        "firecrawl.target"
        "multi-user.target"
      ];
      partOf = [ "firecrawl.target" ];
      after = [ "network-online.target" ] ++ dependencyUnits;
      wants = [ "network-online.target" ] ++ dependencyUnits;
      requires = lib.optional cfg.postgresql.enable nuqInitUnit;
      unitConfig = {
        StartLimitIntervalSec = "5min";
        StartLimitBurst = 5;
      };
      environment = serviceEnvironment // lib.mapAttrs (_: toSystemdEnvironmentValue) extraEnvironment;
      serviceConfig = serviceConfig // {
        RuntimeDirectory = runtimeDirectory;
        ExecStart =
          if runtimeCredentialSpecs == [ ] then
            "${cfg.package}/bin/${executable}"
          else
            mkStartScript executable;
      };
    };
in
{
  options.services.firecrawl = {
    enable = lib.mkEnableOption "Firecrawl web extraction service";

    package = lib.mkPackageOption pkgs "firecrawl" { };

    user = lib.mkOption {
      type = lib.types.strMatching unixNameRegex;
      default = "firecrawl";
      description = "User account running the Firecrawl services.";
    };

    group = lib.mkOption {
      type = lib.types.strMatching unixNameRegex;
      default = "firecrawl";
      description = "Group account running the Firecrawl services.";
    };

    bindAddress = lib.mkOption {
      type = lib.types.strMatching bindAddressRegex;
      default = "127.0.0.1";
      description = "Address the Firecrawl API server binds to.";
    };

    port = lib.mkOption {
      type = lib.types.ints.between 1 65535;
      default = 3002;
      description = "Firecrawl API server port.";
    };

    workerPort = lib.mkOption {
      type = lib.types.ints.between 1 65535;
      default = 3005;
      description = "Internal queue-worker liveness port.";
    };

    nuqWorkerPort = lib.mkOption {
      type = lib.types.ints.between 1 65535;
      default = 3006;
      description = "Internal NUQ scrape/crawl worker metrics port.";
    };

    nuqPrefetchWorkerPort = lib.mkOption {
      type = lib.types.ints.between 1 65535;
      default = 3011;
      description = "Internal NUQ prefetch worker metrics port.";
    };

    nuqReconcilerWorkerPort = lib.mkOption {
      type = lib.types.ints.between 1 65535;
      default = 3012;
      description = "Internal NUQ reconciler worker metrics port.";
    };

    extractWorker = {
      enable = lib.mkOption {
        type = lib.types.bool;
        default = true;
        description = "Whether to run the Firecrawl extract worker service.";
      };
    };

    extractWorkerPort = lib.mkOption {
      type = lib.types.ints.between 1 65535;
      default = 3004;
      description = "Internal extract-worker liveness port.";
    };

    nuqWorkerCount = lib.mkOption {
      type = lib.types.ints.positive;
      default = 1;
      description = "Number of NUQ workers advertised to Firecrawl when started outside the upstream harness.";
    };

    logLevel = lib.mkOption {
      type = lib.types.nullOr (
        lib.types.enum [
          "none"
          "error"
          "warn"
          "info"
          "debug"
          "trace"
        ]
      );
      default = "info";
      description = "Firecrawl LOGGING_LEVEL value.";
    };

    publicUrl = lib.mkOption {
      type = lib.types.nullOr (lib.types.strMatching publicHostRegex);
      default = null;
      description = "Public/private DNS name for FIRECRAWL_APP_* environment values.";
    };

    playwrightMicroserviceUrl = lib.mkOption {
      type = lib.types.nullOr (lib.types.strMatching "^https?://[^[:space:]]+$");
      default = null;
      description = "Optional Firecrawl Playwright microservice URL.";
    };

    searxngEndpoint = lib.mkOption {
      type = lib.types.nullOr (lib.types.strMatching "^https?://[^[:space:]]+$");
      default = null;
      description = "Optional SearXNG endpoint URL for Firecrawl search endpoints.";
    };

    useDbAuthentication = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = ''
        Whether to enable Firecrawl's Supabase-backed database authentication.
        Keep this disabled only for loopback-only deployments or for endpoints
        exposed exclusively through a trusted, authenticated reverse proxy.
      '';
    };

    allowLocalWebhooks = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = ''
        Whether to set ALLOW_LOCAL_WEBHOOKS=true, relaxing Firecrawl's
        application-level loopback and private-network fetch guards. Keep this
        disabled in production.
      '';
    };

    allowUnsafeTestMode = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = ''
        Whether to emit TEST_SUITE_SELF_HOSTED=true. Keep this disabled outside
        isolated test fixtures.
      '';
    };

    environment = lib.mkOption {
      type = lib.types.attrsOf (
        lib.types.oneOf [
          lib.types.str
          lib.types.path
          lib.types.int
          lib.types.bool
        ]
      );
      default = { };
      description = ''
        Additional non-secret Firecrawl environment variables. Must not
        override module-owned keys. Supply secrets via credentialEnvFiles or
        backend urlFile options instead.
      '';
    };

    credentialEnvFiles = lib.mkOption {
      type = lib.types.attrsOf (lib.types.strMatching absPathRegex);
      default = { };
      description = ''
        Mapping of environment variable name to absolute runtime file path
        loaded through systemd LoadCredential. Keys must match
        ^[A-Z_][A-Z0-9_]*$ and must not override module-owned keys.
      '';
    };

    egressIsolation = {
      enable = lib.mkOption {
        type = lib.types.bool;
        default = true;
        description = ''
          Whether to install kernel UID-scoped egress firewall rules blocking
          outbound Firecrawl connections to loopback, RFC 1918, CGNAT,
          link-local, and IPv6 local/mapped ranges except required local
          backends, DNS, and explicitly allowlisted endpoints.
        '';
      };

      allowedLoopbackPorts = lib.mkOption {
        type = lib.types.listOf (lib.types.ints.between 1 65535);
        default = [ ];
        description = "Additional loopback TCP destination ports Firecrawl is allowed to reach on 127.0.0.1 and ::1.";
      };

      allowedEndpoints = lib.mkOption {
        type = lib.types.listOf (
          lib.types.submodule {
            options = {
              address = lib.mkOption {
                type = lib.types.strMatching ipv4OrIpv6CidrRegex;
                description = "IPv4/IPv6 address or CIDR destination Firecrawl is allowed to reach.";
              };

              port = lib.mkOption {
                type = lib.types.ints.between 1 65535;
                description = "TCP destination port Firecrawl is allowed to reach at address.";
              };
            };
          }
        );
        default = [ ];
        description = "Additional private or overlay-network IP/CIDR + TCP port destinations Firecrawl is allowed to reach.";
      };
    };

    resources = {
      slice = lib.mkOption {
        type = lib.types.strMatching "^[A-Za-z0-9_.:-]+\\.slice$";
        default = "firecrawl.slice";
        description = "Systemd slice unit grouping the Firecrawl services.";
      };

      memoryHigh = lib.mkOption {
        type = lib.types.nullOr (lib.types.strMatching "^([0-9]+([.][0-9]+)?[KMGT%]?|infinity)$");
        default = "2G";
        description = "Systemd MemoryHigh soft memory limit for the Firecrawl slice.";
      };

      memoryMax = lib.mkOption {
        type = lib.types.nullOr (lib.types.strMatching "^([0-9]+([.][0-9]+)?[KMGT%]?|infinity)$");
        default = "4G";
        description = "Systemd MemoryMax hard memory limit for the Firecrawl slice.";
      };

      cpuQuota = lib.mkOption {
        type = lib.types.nullOr (lib.types.strMatching "^[1-9][0-9]*([.][0-9]+)?%$");
        default = null;
        description = "Optional systemd CPUQuota limit for the Firecrawl slice.";
      };

      tasksMax = lib.mkOption {
        type = lib.types.nullOr lib.types.ints.positive;
        default = 512;
        description = "Systemd TasksMax limit for the Firecrawl slice.";
      };
    };

    nuqReaper = {
      enable = lib.mkOption {
        type = lib.types.bool;
        default = true;
        description = "Whether to run a periodic systemd timer reaping stalled and expired local NUQ PostgreSQL jobs.";
      };

      schedule = lib.mkOption {
        type = lib.types.nonEmptyStr;
        default = "*:0/15";
        description = "systemd OnCalendar schedule for the local NUQ PostgreSQL reaper timer.";
      };

      retentionHours = lib.mkOption {
        type = lib.types.ints.positive;
        default = 24;
        description = "Hours to retain completed and failed NUQ jobs before reaping.";
      };
    };

    postgresql = {
      enable = lib.mkOption {
        type = lib.types.bool;
        default = true;
        description = "Whether to create a local PostgreSQL NUQ database for Firecrawl.";
      };

      database = lib.mkOption {
        type = lib.types.strMatching "^[a-zA-Z_][a-zA-Z0-9_-]*$";
        default = "firecrawl";
        description = "PostgreSQL database used by Firecrawl NUQ queues.";
      };

      user = lib.mkOption {
        type = lib.types.strMatching unixNameRegex;
        default = "firecrawl";
        description = "PostgreSQL user used by Firecrawl NUQ queues.";
      };

      bind = lib.mkOption {
        type = lib.types.strMatching bindAddressRegex;
        default = "127.0.0.1";
        description = "PostgreSQL TCP listen/connect address used when postgresql.socketDirectory is null and local PostgreSQL is enabled.";
      };

      port = lib.mkOption {
        type = lib.types.ints.between 1 65535;
        default = 5432;
        description = "PostgreSQL port used for local Unix socket or TCP connections.";
      };

      socketDirectory = lib.mkOption {
        type = lib.types.nullOr (lib.types.strMatching absPathRegex);
        default = "/run/postgresql";
        description = ''
          Local PostgreSQL Unix socket directory used when local PostgreSQL is
          enabled. Set this to null to use the TCP bind/port path instead.
        '';
      };

      url = lib.mkOption {
        type = lib.types.nullOr (lib.types.strMatching "^postgres(ql)?://[^[:space:]]+$");
        default = null;
        description = "External NUQ PostgreSQL connection URL. Mutually exclusive with postgresql.enable and postgresql.urlFile.";
      };

      urlFile = lib.mkOption {
        type = lib.types.nullOr (lib.types.strMatching absPathRegex);
        default = null;
        description = "Runtime file containing the external NUQ PostgreSQL connection URL, loaded via systemd LoadCredential.";
      };
    };

    rabbitmq = {
      enable = lib.mkOption {
        type = lib.types.bool;
        default = true;
        description = "Whether to run a local RabbitMQ instance for Firecrawl NUQ/extract queues.";
      };

      bind = lib.mkOption {
        type = lib.types.strMatching bindAddressRegex;
        default = "127.0.0.1";
        description = "RabbitMQ bind address used when local RabbitMQ is enabled.";
      };

      port = lib.mkOption {
        type = lib.types.ints.between 1 65535;
        default = 5672;
        description = "RabbitMQ AMQP port used when local RabbitMQ is enabled.";
      };

      url = lib.mkOption {
        type = lib.types.nullOr (lib.types.strMatching "^amqps?://[^[:space:]]+$");
        default = null;
        description = "External RabbitMQ AMQP URL. Mutually exclusive with rabbitmq.enable and rabbitmq.urlFile.";
      };

      urlFile = lib.mkOption {
        type = lib.types.nullOr (lib.types.strMatching absPathRegex);
        default = null;
        description = "Runtime file containing the external RabbitMQ AMQP URL, loaded via systemd LoadCredential.";
      };
    };

    redis = {
      enable = lib.mkOption {
        type = lib.types.bool;
        default = true;
        description = "Whether to run a local Redis instance for Firecrawl queues and rate limits.";
      };

      serverName = lib.mkOption {
        type = lib.types.strMatching "^[a-zA-Z0-9_-]*$";
        default = "firecrawl";
        description = "Name of the NixOS Redis server instance.";
      };

      bind = lib.mkOption {
        type = lib.types.strMatching bindAddressRegex;
        default = "127.0.0.1";
        description = "Redis bind address used when local Redis is enabled.";
      };

      port = lib.mkOption {
        type = lib.types.ints.between 1 65535;
        default = 6380;
        description = "Redis TCP port used when local Redis is enabled.";
      };

      maxMemory = lib.mkOption {
        type = lib.types.nullOr (lib.types.strMatching "^[0-9]+[kKmMgG][bB]?$");
        default = "512mb";
        description = "Optional Redis maxmemory cap for the local Firecrawl Redis instance.";
      };

      url = lib.mkOption {
        type = lib.types.nullOr (lib.types.strMatching "^rediss?://[^[:space:]]+$");
        default = null;
        description = "External Redis URL. Mutually exclusive with redis.enable and redis.urlFile.";
      };

      urlFile = lib.mkOption {
        type = lib.types.nullOr (lib.types.strMatching absPathRegex);
        default = null;
        description = "Runtime file containing the external Redis URL, loaded via systemd LoadCredential.";
      };
    };
  };

  config = lib.mkIf cfg.enable {
    assertions = [
      {
        assertion = redisModeCount == 1;
        message = "Exactly one of services.firecrawl.redis.enable, services.firecrawl.redis.url, or services.firecrawl.redis.urlFile must be set.";
      }
      {
        assertion = postgresqlModeCount == 1;
        message = "Exactly one of services.firecrawl.postgresql.enable, services.firecrawl.postgresql.url, or services.firecrawl.postgresql.urlFile must be set.";
      }
      {
        assertion = rabbitmqModeCount == 1;
        message = "Exactly one of services.firecrawl.rabbitmq.enable, services.firecrawl.rabbitmq.url, or services.firecrawl.rabbitmq.urlFile must be set.";
      }
      {
        assertion = cfg.useDbAuthentication || isLoopbackBindAddress cfg.bindAddress;
        message = "services.firecrawl.bindAddress must remain loopback when services.firecrawl.useDbAuthentication is false.";
      }
      {
        assertion = !cfg.useDbAuthentication || hasSupabaseUrl;
        message = "services.firecrawl requires SUPABASE_URL in environment or credentialEnvFiles when services.firecrawl.useDbAuthentication is true.";
      }
      {
        assertion = !cfg.redis.enable || isLoopbackBindAddress cfg.redis.bind;
        message = "services.firecrawl.redis.bind must remain loopback when the local Firecrawl Redis server is enabled.";
      }
      {
        assertion = !cfg.rabbitmq.enable || isLoopbackBindAddress cfg.rabbitmq.bind;
        message = "services.firecrawl.rabbitmq.bind must remain loopback when the local Firecrawl RabbitMQ server is enabled.";
      }
      {
        assertion =
          !(cfg.postgresql.enable && cfg.postgresql.socketDirectory != null)
          || cfg.postgresql.user == cfg.user;
        message = "services.firecrawl.postgresql.user must match services.firecrawl.user for local Unix-socket peer authentication.";
      }
      {
        assertion =
          !(cfg.postgresql.enable && cfg.postgresql.socketDirectory == null)
          || isLoopbackIpLiteral cfg.postgresql.bind;
        message = "services.firecrawl.postgresql.bind must be a loopback IP literal (127.x.x.x or ::1), not localhost or a non-loopback address, when local PostgreSQL TCP mode is enabled.";
      }
      {
        assertion = !(lib.elem cfg.user privilegedAccounts);
        message = "services.firecrawl.user must not be a privileged system account (${lib.concatStringsSep ", " privilegedAccounts}).";
      }
      {
        assertion = !(lib.elem cfg.group privilegedAccounts);
        message = "services.firecrawl.group must not be a privileged system group (${lib.concatStringsSep ", " privilegedAccounts}).";
      }
      {
        assertion = !(lib.elem cfg.postgresql.user privilegedAccounts);
        message = "services.firecrawl.postgresql.user must not be a privileged account (${lib.concatStringsSep ", " privilegedAccounts}).";
      }
      {
        assertion = collidingPortGroups == { };
        message = "services.firecrawl active local listener ports must be pairwise disjoint; collisions: ${portCollisionSummary}.";
      }
      {
        assertion = invalidEnvironmentKeys == [ ];
        message = "services.firecrawl.environment keys must match ${envKeyRe}: ${lib.concatStringsSep ", " invalidEnvironmentKeys}";
      }
      {
        assertion = newlineEnvironmentKeys == [ ];
        message = "services.firecrawl.environment values must not contain newline characters: ${lib.concatStringsSep ", " newlineEnvironmentKeys}";
      }
      {
        assertion = overriddenModuleEnvironmentKeys == [ ];
        message = "services.firecrawl.environment must not override module-owned environment keys: ${lib.concatStringsSep ", " overriddenModuleEnvironmentKeys}";
      }
      {
        assertion = invalidCredentialEnvKeys == [ ];
        message = "services.firecrawl.credentialEnvFiles keys must match ${envKeyRe}: ${lib.concatStringsSep ", " invalidCredentialEnvKeys}";
      }
      {
        assertion = overriddenCredentialEnvKeys == [ ];
        message = "services.firecrawl.credentialEnvFiles must not override module-owned environment keys: ${lib.concatStringsSep ", " overriddenCredentialEnvKeys}";
      }
      {
        assertion = overlappingEnvAndCredentialKeys == [ ];
        message = "services.firecrawl.credentialEnvFiles must not overlap services.firecrawl.environment keys: ${lib.concatStringsSep ", " overlappingEnvAndCredentialKeys}";
      }
    ];

    users = {
      users = lib.mkIf (!(lib.elem cfg.user privilegedAccounts)) {
        ${cfg.user} = {
          inherit (cfg) group;
          isSystemUser = true;
          home = lib.mkDefault "/var/lib/firecrawl";
          createHome = lib.mkDefault false;
        };
      };
      groups = lib.mkIf (!(lib.elem cfg.group privilegedAccounts)) {
        ${cfg.group} = { };
      };
    };

    services = {
      redis.servers = lib.mkIf cfg.redis.enable {
        ${cfg.redis.serverName} = {
          enable = true;
          inherit (cfg.redis) bind port;
          openFirewall = false;
          save = [ ];
          appendOnly = false;
          settings = {
            maxmemory-policy = "noeviction";
          }
          // lib.optionalAttrs (cfg.redis.maxMemory != null) {
            maxmemory = cfg.redis.maxMemory;
          };
        };
      };

      rabbitmq = lib.mkIf cfg.rabbitmq.enable {
        enable = true;
        listenAddress = lib.mkDefault rabbitmqListenIp;
        port = lib.mkDefault cfg.rabbitmq.port;
        configItems."distribution.listener.interface" = lib.mkDefault rabbitmqListenIp;
      };

      epmd = lib.mkIf cfg.rabbitmq.enable {
        listenStream = lib.mkForce (formatHostPort rabbitmqListenIp 4369);
      };

      postgresql = lib.mkIf cfg.postgresql.enable (
        {
          enable = true;
          ensureDatabases = [ cfg.postgresql.database ];
          ensureUsers = [
            (
              {
                name = cfg.postgresql.user;
              }
              // lib.optionalAttrs (cfg.postgresql.user == cfg.postgresql.database) {
                ensureDBOwnership = true;
              }
            )
          ];
        }
        // lib.optionalAttrs (cfg.postgresql.socketDirectory == null) {
          enableTCPIP = true;
          settings.listen_addresses = lib.mkDefault cfg.postgresql.bind;

          # Prefer the default Unix socket path. When explicitly opting into TCP,
          # keep the local passwordless setup narrowly scoped to this DB/user/loopback IP.
          authentication = lib.mkBefore ''
            host ${cfg.postgresql.database} ${cfg.postgresql.user} ${postgresqlBindCidr} trust
          '';
        }
      );
    };

    networking = {
      firewall = lib.mkIf (cfg.egressIsolation.enable && !useNftables) {
        extraCommands = iptablesExtraCommands;
        extraStopCommands = iptablesExtraStopCommands;
      };

      nftables = lib.mkIf (cfg.egressIsolation.enable && useNftables) {
        # The build sandbox lacks /etc/passwd entries for service users, so
        # rewrite the named UID check to numeric 0 only during nft -c checks.
        preCheckRuleset = ''
          sed 's/meta skuid "${cfg.user}"/meta skuid 0/g' -i ruleset.conf
        '';

        tables.firecrawl-egress = {
          family = "inet";
          content = nftablesEgressRules;
        };
      };
    };

    systemd = {
      slices.${sliceUnitName} = {
        description = "Firecrawl resource-control slice";
        sliceConfig =
          lib.optionalAttrs (cfg.resources.memoryHigh != null) {
            MemoryHigh = cfg.resources.memoryHigh;
          }
          // lib.optionalAttrs (cfg.resources.memoryMax != null) {
            MemoryMax = cfg.resources.memoryMax;
          }
          // lib.optionalAttrs (cfg.resources.cpuQuota != null) {
            CPUQuota = cfg.resources.cpuQuota;
          }
          // lib.optionalAttrs (cfg.resources.tasksMax != null) {
            TasksMax = cfg.resources.tasksMax;
          };
      };

      targets.firecrawl = {
        description = "Firecrawl service group";
        wantedBy = [ "multi-user.target" ];
      };

      services = {
        firecrawl-api = mkFirecrawlService {
          description = "Firecrawl API server";
          executable = "firecrawl-api";
          runtimeDirectory = "firecrawl/api";
          extraEnvironment.NUQ_POD_NAME = "api";
        };

        firecrawl-worker = mkFirecrawlService {
          description = "Firecrawl queue worker";
          executable = "firecrawl-worker";
          runtimeDirectory = "firecrawl/worker";
          extraEnvironment.NUQ_POD_NAME = "worker";
        };

        firecrawl-nuq-worker = mkFirecrawlService {
          description = "Firecrawl NUQ scrape/crawl worker";
          executable = "firecrawl-nuq-worker";
          runtimeDirectory = "firecrawl/nuq-worker";
          extraEnvironment.NUQ_POD_NAME = "nuq-worker-0";
        };

        firecrawl-nuq-prefetch-worker = mkFirecrawlService {
          description = "Firecrawl NUQ queue prefetch worker";
          executable = "firecrawl-nuq-prefetch-worker";
          runtimeDirectory = "firecrawl/nuq-prefetch-worker";
          extraEnvironment.NUQ_POD_NAME = "nuq-prefetch-worker-0";
        };

        firecrawl-nuq-reconciler = mkFirecrawlService {
          description = "Firecrawl NUQ concurrency queue reconciler";
          executable = "firecrawl-nuq-reconciler";
          runtimeDirectory = "firecrawl/nuq-reconciler";
          extraEnvironment.NUQ_POD_NAME = "nuq-reconciler-worker-0";
        };
      }
      // lib.optionalAttrs cfg.extractWorker.enable {
        firecrawl-extract-worker = mkFirecrawlService {
          description = "Firecrawl extract worker";
          executable = "firecrawl-extract-worker";
          runtimeDirectory = "firecrawl/extract-worker";
          extraEnvironment.NUQ_POD_NAME = "extract-worker";
        };
      }
      // lib.optionalAttrs cfg.rabbitmq.enable {
        rabbitmq = {
          # RabbitMQ spawns `epmd -daemon` directly; pin ERL_EPMD_ADDRESS and use
          # rabbit@localhost so prelaunch resolves epmd on loopback instead of a LAN/tailnet IP.
          environment = {
            ERL_EPMD_ADDRESS = lib.mkDefault rabbitmqListenIp;
            RABBITMQ_NODENAME = lib.mkDefault "rabbit@localhost";
          };
          serviceConfig = {
            TimeoutStartSec = lib.mkDefault "90s";
            TimeoutStopSec = lib.mkDefault "60s";
          };
        };
      }
      // lib.optionalAttrs cfg.postgresql.enable {
        firecrawl-nuq-init = {
          description = "Initialize Firecrawl NUQ PostgreSQL schema";
          after = [
            postgresqlUnit
            postgresqlSetupUnit
          ];
          requires = [
            postgresqlUnit
            postgresqlSetupUnit
          ];
          before = [
            "firecrawl-api.service"
            "firecrawl-worker.service"
            "firecrawl-nuq-worker.service"
            "firecrawl-nuq-prefetch-worker.service"
            "firecrawl-nuq-reconciler.service"
          ]
          ++ lib.optional cfg.extractWorker.enable "firecrawl-extract-worker.service";
          wantedBy = [ "multi-user.target" ];
          serviceConfig = postgresOneshotHardening // {
            ExecStart = nuqInitScript;
            RemainAfterExit = true;
            TimeoutStartSec = "90s";
          };
        };

        # Replaces upstream pg_cron's 15s group-crawl completion and stalled-lock
        # transitions without modifying shared PostgreSQL shared_preload_libraries.
        firecrawl-nuq-finisher = {
          description = "Firecrawl NUQ crawl-group finisher and lock reaper";
          wantedBy = [
            "firecrawl.target"
            "multi-user.target"
          ];
          partOf = [ "firecrawl.target" ];
          after = [
            postgresqlUnit
            postgresqlSetupUnit
            nuqInitUnit
          ];
          requires = [
            postgresqlUnit
            postgresqlSetupUnit
            nuqInitUnit
          ];
          serviceConfig = postgresOneshotHardening // {
            Type = "simple";
            ExecStart = nuqFinisherScript;
            Restart = "on-failure";
            RestartSec = "5s";
            MemoryMax = "64M";
            TasksMax = 16;
            StandardOutput = "null";
            TimeoutStopSec = "10s";
          };
        };
      }
      // lib.optionalAttrs (cfg.postgresql.enable && cfg.nuqReaper.enable) {
        firecrawl-nuq-reaper = {
          description = "Reap stalled and expired Firecrawl NUQ PostgreSQL jobs";
          after = [
            postgresqlUnit
            postgresqlSetupUnit
            nuqInitUnit
          ];
          requires = [
            postgresqlUnit
            postgresqlSetupUnit
            nuqInitUnit
          ];
          serviceConfig = postgresOneshotHardening // {
            ExecStart = nuqReaperScript;
            TimeoutStartSec = "60s";
          };
        };
      };

      timers = lib.mkIf (cfg.postgresql.enable && cfg.nuqReaper.enable) {
        firecrawl-nuq-reaper = {
          description = "Periodic Firecrawl NUQ PostgreSQL job reaper";
          wantedBy = [ "timers.target" ];
          timerConfig = {
            OnCalendar = cfg.nuqReaper.schedule;
            Persistent = true;
            RandomizedDelaySec = "2m";
            Unit = "firecrawl-nuq-reaper.service";
          };
        };
      };
    };
  };
}
