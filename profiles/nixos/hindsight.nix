{
  self,
  config,
  lib,
  pkgs,
  ...
}:

let
  domain = "hindsight.vaz.ovh";
  port = 8889;
  postgresqlDatabase = "hindsight";
  postgresqlUser = "hindsight";
  databaseUrl = "postgresql://${postgresqlUser}@/${postgresqlDatabase}?host=/run/postgresql";
  postgresqlUnit = "postgresql.service";
  postgresqlSetupUnit = "postgresql-setup.service";
  tiberiusModel = "nemochonk-nano-95b";
  vectorInitScript = pkgs.writeShellScript "hindsight-vector-init" ''
    set -euo pipefail

    ${config.services.postgresql.finalPackage}/bin/psql -v ON_ERROR_STOP=1 -d ${lib.escapeShellArg postgresqlDatabase} <<'SQL'
    CREATE EXTENSION IF NOT EXISTS vector;
    SQL
  '';
in
{
  imports = [
    ./impermanence/cache.nix
    "${self}/modules/nixos/hindsight.nix"
  ];
  age.secrets = {
    hindsightApiToken = {
      file = ../../secrets/hindsightApiToken.age;
      mode = "0400";
    };
  };

  services = {
    hindsight = {
      enable = true;
      bindAddress = "127.0.0.1";
      inherit port;
      stateDir = "/var/lib/hindsight";
      inherit databaseUrl;
      # Direct 4-slot tiberius-infer NemoChonk-Nano-95B on :8080 (OpenAI-compatible
      # over the tailnet). Thinking is disabled, concurrency stays 1 so background
      # Hindsight jobs use at most 1 of the 4 slots, and timeouts cover cold prefills.
      llmProvider = "openai";
      llmModel = tiberiusModel;
      llmBaseUrl = "http://tiberius:8080/v1";
      embeddingsProvider = "onnx";
      tenantApiKeyFile = config.age.secrets.hindsightApiToken.path;
      tenantExtension = "hindsight_api.extensions.builtin.tenant:ApiKeyTenantExtension";
      environment = {
        HINDSIGHT_API_WORKER_ID = "pius-hindsight";
        HINDSIGHT_API_LLM_TRACE_ENABLED = "false";
        # DB-backed recall does not require inference. Do not block API startup
        # if tiberius is rebooting or temporarily offline.
        HINDSIGHT_API_SKIP_LLM_VERIFICATION = "true";
        # Required for update_mode='append' on session-scoped documents;
        # disabling causes follow-up retains to fail asynchronously.
        HINDSIGHT_API_STORE_DOCUMENT_TEXT = "true";
        HINDSIGHT_API_EMBEDDINGS_ONNX_MODEL_ID = "intfloat/multilingual-e5-small";
        HINDSIGHT_API_EMBEDDINGS_ONNX_DIMENSIONS = "384";
        HINDSIGHT_API_RERANKER_PROVIDER = "flashrank";
        HINDSIGHT_API_RERANKER_FLASHRANK_CACHE_DIR = "/var/cache/hindsight/flashrank";
        # Rerank only the coarse-retrieval top slice: measured ~45 ms/pair on
        # pius' CPU (quantized MiniLM-L-12, batch 32), so the global default of
        # 300 candidates scored costs 12-14 s even at low budget. Tiered caps
        # keep relevance (cross-encoder reorders the top slice) at ~1-4 s.
        HINDSIGHT_API_RERANKER_MAX_CANDIDATES_LOW = "24";
        HINDSIGHT_API_RERANKER_MAX_CANDIDATES_MID = "48";
        HINDSIGHT_API_RERANKER_MAX_CANDIDATES_HIGH = "96";
        HINDSIGHT_API_REFLECT_LLM_PROVIDER = "openai";
        HINDSIGHT_API_REFLECT_LLM_MODEL = tiberiusModel;
        HINDSIGHT_API_LLM_EXTRA_BODY = ''{"chat_template_kwargs":{"enable_thinking":false}}'';
        HINDSIGHT_API_LLM_TIMEOUT = "600";
        HINDSIGHT_API_LLM_MAX_CONCURRENT = "1";
        # Upstream 300 s reflect cap aborts multi-turn refreshes queued behind
        # other jobs; 1800 s leaves the 600 s per-call LLM timeout operative.
        HINDSIGHT_API_REFLECT_WALL_TIMEOUT = "1800";
        # Cap worker slots at 4 (2 consolidation + 2 shared pool) so queued
        # refreshes do not hit the absolute 1800 s wall timeout while sharing
        # tiberius' 4-slot engine at LLM concurrency 1.
        HINDSIGHT_API_WORKER_MAX_SLOTS = "4";
      };
      user = "hindsight";
      group = "hindsight";
      package = pkgs.hindsight.override {
        withLocalOnnx = true;
      };
    };

    postgresql = {
      enable = true;
      extensions = postgresqlPackages: [
        postgresqlPackages.pgvector
      ];
      ensureDatabases = [ postgresqlDatabase ];
      ensureUsers = [
        {
          name = postgresqlUser;
          ensureDBOwnership = true;
        }
      ];
    };

    nginx = {
      # Everything behind this vhost -- the API, but also /metrics, /docs,
      # /openapi.json and /mcp -- must be reachable only from the tailnet: the
      # host firewall opens 80/443 on every interface, so this nginx gate
      # (tailscale.nginx-auth) is what keeps non-tailnet clients out.
      tailscaleAuth = {
        enable = true;
        virtualHosts = [ domain ];
      };

      virtualHosts.${domain} = {
        forceSSL = true;
        useACMEHost = "vaz.ovh";
        locations."/" = {
          proxyPass = "http://127.0.0.1:${toString port}";
          proxyWebsockets = true;
          # The app's own LLM timeout is 600s; nginx must not cut a
          # synchronous retain/reflect short before that.
          extraConfig = ''
            proxy_read_timeout 600s;
          '';
        };
      };
    };

    homer.entries = [
      {
        name = "Hindsight";
        subtitle = "Memory API";
        url = "https://${domain}";
        group = "ai";
      }
    ];
  };

  users.groups.hindsight.gid = lib.mkDefault 1000;
  users.users.hindsight = {
    isSystemUser = true;
    uid = lib.mkDefault 1000;
    group = "hindsight";
    home = "/var/lib/hindsight";
    createHome = false;
  };

  systemd.services = {
    hindsight = {
      after = [ "hindsight-vector-init.service" ];
      wants = [ "hindsight-vector-init.service" ];
      requires = [ "hindsight-vector-init.service" ];
    };

    hindsight-vector-init = {
      description = "Initialize Hindsight PostgreSQL vector extension";
      after = [
        postgresqlUnit
        postgresqlSetupUnit
      ];
      requires = [
        postgresqlUnit
        postgresqlSetupUnit
      ];
      before = [ "hindsight.service" ];
      wantedBy = [ "multi-user.target" ];
      serviceConfig = {
        Type = "oneshot";
        User = "postgres";
        Group = "postgres";
        ExecStart = vectorInitScript;
        RemainAfterExit = true;
      };
    };
  };

  environment.persistence."/persist".directories = [
    {
      directory = "/var/lib/hindsight";
      user = "hindsight";
      group = "hindsight";
      mode = "0700";
    }
  ];

  cjv.impermanence.cache.directories = [
    {
      directory = "/var/cache/hindsight";
      user = "hindsight";
      group = "hindsight";
      mode = "0700";
    }
  ];
}
