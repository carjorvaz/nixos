{
  config,
  ...
}:

let
  # Nginx resolves proxyPass hostnames at startup. Use pius's stable Tailscale
  # IPv4 address so hadrianus can switch before MagicDNS is warm.
  piusTailscaleIPv4 = "100.121.87.116";
  ottRsInternalHost = "ott-rs.pius.internal";
  ottTvUpdateRoot = "/var/www/ott.vaz.one";
  lispCorpusHtpasswdFile = config.age.secrets.lispCorpusShareHtpasswd.path;
  ottApiProxyPolicy = ''
    client_max_body_size 1k;
    limit_req zone=ott_api burst=30 nodelay;
    limit_req_status 429;
    limit_conn ott_addr 8;

    proxy_set_header Host ${ottRsInternalHost};
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_set_header X-Forwarded-Host $host;
    proxy_set_header X-Forwarded-Server $hostname;
    proxy_set_header Connection "";
    proxy_set_header Authorization $http_authorization;

    if ($request_method !~ "^(GET|POST)$") {
      return 405;
    }

    if ($http_authorization !~ "^Bearer .+") {
      return 401;
    }
  '';
in
{
  imports = [ ./common.nix ];

  age.secrets = {
    lispCorpusShareHtpasswd = {
      file = ../../../secrets/lispCorpusShareHtpasswd.age;
      owner = "root";
      group = "nginx";
      mode = "0440";
    };

    lispCorpusSharePassword = {
      file = ../../../secrets/lispCorpusSharePassword.age;
      owner = "root";
      group = "root";
      mode = "0400";
    };
  };

  services.nginx = {
    appendHttpConfig = ''
      limit_req_zone $binary_remote_addr zone=lisp_corpus_share:10m rate=3r/s;
      limit_req_zone $binary_remote_addr zone=ott_api:10m rate=5r/s;
      limit_req_zone $binary_remote_addr zone=ott_updates:10m rate=6r/m;
      limit_conn_zone $binary_remote_addr zone=ott_addr:10m;
    '';

    virtualHosts = {
      "cloud.vaz.one" = {
        forceSSL = true;
        useACMEHost = "vaz.one";
        extraConfig = ''
          # Match pius Nextcloud maxUploadSize (16G) and stream directly over
          # Tailscale instead of buffering multi-GB uploads onto this 2 GiB VPS.
          client_max_body_size 16G;
        '';
        locations."/" = {
          proxyPass = "http://${piusTailscaleIPv4}:80";
          extraConfig = ''
            proxy_request_buffering off;
            proxy_buffering off;
            proxy_max_temp_file_size 0;
            proxy_read_timeout 600s;
            proxy_send_timeout 600s;
          '';
        };
      };

      "jellyfin.vaz.one" = {
        forceSSL = true;
        useACMEHost = "vaz.one";
        locations."/".proxyPass = "http://${piusTailscaleIPv4}:8096";
      };

      "jellyseerr.vaz.one" = {
        forceSSL = true;
        useACMEHost = "vaz.one";
        locations."/".proxyPass = "http://${piusTailscaleIPv4}:${toString config.services.seerr.port}";
      };

      "ott.vaz.one" = {
        forceSSL = true;
        useACMEHost = "vaz.one";
        root = ottTvUpdateRoot;

        extraConfig = ''
          server_tokens off;
          add_header X-Robots-Tag "noindex, nofollow, noarchive" always;
          add_header X-Content-Type-Options "nosniff" always;
          add_header Referrer-Policy "no-referrer" always;
          add_header Cache-Control "no-store" always;
          add_header Cross-Origin-Resource-Policy "same-origin" always;
        '';

        locations = {
          "/" = {
            return = "404";
          };

          "= /_ott_auth" = {
            proxyPass = "http://${piusTailscaleIPv4}:80/api/v1/status";
            recommendedProxySettings = false;
            extraConfig = ''
              internal;
              proxy_pass_request_body off;
              proxy_set_header Content-Length "";
              proxy_set_header Host ${ottRsInternalHost};
              proxy_set_header X-Real-IP $remote_addr;
              proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
              proxy_set_header X-Forwarded-Proto $scheme;
              proxy_set_header Authorization $http_authorization;
            '';
          };

          "^~ /app/" = {
            tryFiles = "$uri =404";
            extraConfig = ''
              auth_request /_ott_auth;
              limit_req zone=ott_updates burst=3 nodelay;
              limit_req_status 429;
              limit_conn ott_addr 2;
              disable_symlinks on from=$document_root;
              default_type application/octet-stream;
              types {
                application/json json;
                application/vnd.android.package-archive apk;
              }

              if ($uri !~ "^/app/(latest\.json|ott-tv-[0-9][0-9A-Za-z._-]*\.apk)$") {
                return 404;
              }

              limit_except GET {
                deny all;
              }
            '';
          };

          "^~ /api/v1/playback/" = {
            proxyPass = "http://${piusTailscaleIPv4}:80";
            recommendedProxySettings = false;
            extraConfig = ''
              ${ottApiProxyPolicy}
              proxy_connect_timeout 5s;
              proxy_read_timeout 3h;
              proxy_send_timeout 3h;
              proxy_buffering off;
              proxy_request_buffering off;
              proxy_max_temp_file_size 0;
            '';
          };

          "^~ /api/v1/" = {
            proxyPass = "http://${piusTailscaleIPv4}:80";
            recommendedProxySettings = false;
            extraConfig = ''
              ${ottApiProxyPolicy}
              proxy_connect_timeout 5s;
              proxy_read_timeout 20s;
              proxy_send_timeout 20s;
              proxy_buffering off;
              proxy_max_temp_file_size 0;
            '';
          };
        };
      };

      "lisp.vaz.one" = {
        forceSSL = true;
        useACMEHost = "vaz.one";
        basicAuthFile = lispCorpusHtpasswdFile;

        extraConfig = ''
          server_tokens off;
          add_header X-Robots-Tag "noindex, nofollow, noarchive" always;
          add_header Cache-Control "private, no-store" always;
          add_header X-Content-Type-Options "nosniff" always;
          add_header Referrer-Policy "no-referrer" always;
          add_header Content-Security-Policy "default-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'self'; base-uri 'none'; form-action 'none'" always;
          add_header Cross-Origin-Resource-Policy "same-origin" always;
        '';

        locations."/" = {
          proxyPass = "http://${piusTailscaleIPv4}:80";
          extraConfig = ''
            limit_except GET {
              deny all;
            }

            limit_req zone=lisp_corpus_share burst=60 nodelay;
            limit_req_status 429;
            proxy_buffering off;
            proxy_max_temp_file_size 0;
            proxy_set_header Authorization $http_authorization;
          '';
        };
      };
    };
  };

  systemd.tmpfiles.rules = [
    "d ${ottTvUpdateRoot} 0755 root nginx - -"
    "d ${ottTvUpdateRoot}/app 0755 root nginx - -"
    "Z ${ottTvUpdateRoot} 0755 root nginx - -"
  ];
}
