{
  config,
  lib,
  pkgs,
  ...
}:

let
  domain = "firecrawl.vaz.ovh";
  firecrawl = config.services.firecrawl;
  proxyHost =
    if lib.hasInfix ":" firecrawl.bindAddress && !(lib.hasPrefix "[" firecrawl.bindAddress) then
      "[${firecrawl.bindAddress}]"
    else
      firecrawl.bindAddress;
  searxPort = config.services.searx.settings.server.port or null;
  hasLocalSearx = (config.services.searx.enable or false) && searxPort != null;
in
{
  services = {
    firecrawl = {
      enable = true;
      package = pkgs.firecrawl;
      publicUrl = domain;
      logLevel = "warn";

      # This singleton is private behind nginx + Tailscale auth, so keep
      # Firecrawl's Supabase-style API-key machinery disabled and bind only
      # to loopback in the generic service module.
      useDbAuthentication = false;
      allowLocalWebhooks = false;

      # No LLM backend is wired on pius; disable the extract worker instead of
      # idling a 24/7 daemon.
      extractWorker.enable = false;

      searxngEndpoint = if hasLocalSearx then "http://127.0.0.1:${toString searxPort}" else null;

      egressIsolation = {
        enable = true;
        allowedLoopbackPorts = lib.optional hasLocalSearx searxPort;
      };

      redis.maxMemory = "512mb";

      resources = {
        memoryHigh = "2G";
        memoryMax = "4G";
        cpuQuota = "200%";
        tasksMax = 512;
      };
    };

    nginx = {
      tailscaleAuth = {
        enable = true;
        virtualHosts = [ domain ];
      };

      virtualHosts.${domain} = {
        forceSSL = true;
        useACMEHost = "vaz.ovh";
        extraConfig = ''
          client_max_body_size 10m;
          add_header X-Robots-Tag "noindex, nofollow" always;
          add_header X-Content-Type-Options "nosniff" always;
          add_header Cache-Control "no-store" always;
        '';
        locations."/" = {
          proxyPass = "http://${proxyHost}:${toString firecrawl.port}";
          proxyWebsockets = true;
          extraConfig = ''
            proxy_connect_timeout 30s;
            proxy_send_timeout 300s;
            proxy_read_timeout 300s;
            proxy_buffering off;
            proxy_request_buffering off;
            proxy_max_temp_file_size 0;
            gzip off;
          ''
          + lib.optionalString (config.services.nginx.recommendedBrotliSettings or false) ''
            brotli off;
          '';
        };
      };
    };

    homer.entries = [
      {
        name = "Firecrawl";
        subtitle = "Web extraction";
        url = "https://${domain}";
        group = "ai";
      }
    ];
  };

  # Keep /var/cache/firecrawl ephemeral on root to avoid unbounded /persist growth.
  # Avoid duplicate /var/lib/postgresql entries when nextcloud already persists it.
  environment.persistence."/persist".directories = [
    {
      directory = "/var/lib/firecrawl";
      user = "firecrawl";
      group = "firecrawl";
      mode = "0700";
    }
    {
      directory = "/var/lib/rabbitmq";
      user = "rabbitmq";
      group = "rabbitmq";
      mode = "0750";
    }
  ]
  ++ lib.optional (!(config.services.nextcloud.enable or false)) "/var/lib/postgresql";
}
