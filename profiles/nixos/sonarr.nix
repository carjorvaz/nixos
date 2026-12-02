{
  config,
  lib,
  pkgs,
  ...
}:

let
  domain = "sonarr.vaz.ovh";
  transmissionCategory = "tv-sonarr";
in
{
  services = {
    nginx = {
      tailscaleAuth = {
        enable = true;
        virtualHosts = [ domain ];
      };

      virtualHosts.${domain} = {
        forceSSL = true;
        useACMEHost = "vaz.ovh";
        locations."/".proxyPass = "http://127.0.0.1:8989";
      };
    };

    sonarr = {
      enable = true;
      settings.server.bindaddress = "127.0.0.1";
    };

    homer.entries = [
      {
        name = "Sonarr";
        subtitle = "TV shows";
        url = "https://${domain}";
        logo = "/assets/icons/sonarr.svg";
        group = "arr";
      }
    ];
  };

  users.users.sonarr.extraGroups = [ "media" ];

  systemd.services.sonarr.serviceConfig.UMask = lib.mkForce "0002";

  systemd.services.sonarr-configure-transmission = lib.mkIf (config.age.secrets ? sonarrApiKey) {
    description = "Ensure Sonarr uses a dedicated Transmission category";
    after = [
      "agenix.service"
      "sonarr.service"
      "transmission.service"
    ];
    wants = [
      "agenix.service"
      "transmission.service"
    ];
    wantedBy = [ "sonarr.service" ];
    serviceConfig = {
      Type = "oneshot";
      TimeoutStartSec = 120;
      DynamicUser = true;
      LoadCredential = [ "api_key:${config.age.secrets.sonarrApiKey.path}" ];
      UMask = "0077";
      CapabilityBoundingSet = "";
      IPAddressAllow = [ "127.0.0.1/32" ];
      IPAddressDeny = [ "any" ];
      LockPersonality = true;
      NoNewPrivileges = true;
      PrivateDevices = true;
      PrivateTmp = true;
      ProtectClock = true;
      ProtectControlGroups = true;
      ProtectHome = true;
      ProtectHostname = true;
      ProtectKernelLogs = true;
      ProtectKernelModules = true;
      ProtectKernelTunables = true;
      ProtectSystem = "strict";
      RemoveIPC = true;
      RestrictAddressFamilies = [ "AF_INET" ];
      RestrictNamespaces = true;
      RestrictRealtime = true;
      RestrictSUIDSGID = true;
      SystemCallArchitectures = "native";
    };
    path = with pkgs; [
      coreutils
      curl
      jq
    ];
    script = ''
      set -euo pipefail

      api_key="$(tr -d '\r\n' < "$CREDENTIALS_DIRECTORY/api_key")"
      base_url="http://127.0.0.1:8989"

      sonarr_get() {
        endpoint="$1"
        label="$2"
        response=""
        for attempt in $(seq 1 60); do
          if response="$(
            printf 'header = "X-Api-Key: %s"\n' "$api_key" \
              | curl -fsS -K - "$base_url$endpoint"
          )"; then
            printf '%s' "$response"
            return 0
          fi
          if [ "$attempt" -eq 60 ]; then
            echo "$label did not become ready" >&2
            return 1
          fi
          sleep 2
        done
      }

      sonarr_put() {
        endpoint="$1"
        label="$2"
        payload="$3"
        payload_file="$(mktemp)"
        trap 'rm -f "$payload_file"' RETURN
        printf '%s' "$payload" > "$payload_file"
        for attempt in $(seq 1 60); do
          if printf 'header = "X-Api-Key: %s"\n' "$api_key" \
            | curl -fsS -K - -X PUT \
              -H "Content-Type: application/json" \
              --data-binary "@$payload_file" \
              "$base_url$endpoint" \
            >/dev/null; then
            return 0
          fi
          if [ "$attempt" -eq 60 ]; then
            echo "$label did not accept update" >&2
            return 1
          fi
          sleep 2
        done
      }

      sonarr_get "/api/v3/system/status" "Sonarr system status" >/dev/null

      client_id="$(
        sonarr_get "/api/v3/downloadclient" "Sonarr download clients" \
          | jq -r '.[] | select(.implementation == "Transmission") | .id' \
          | head -n1
      )"

      if [ -z "$client_id" ] || [ "$client_id" = "null" ]; then
        exit 0
      fi

      current="$(
        sonarr_get "/api/v3/downloadclient/$client_id" "Sonarr download client $client_id"
      )"
      updated="$(
        printf '%s' "$current" \
          | jq --arg category "${transmissionCategory}" \
            '(.fields[] | select(.name == "tvCategory")).value = $category'
      )"

      if [ "$current" != "$updated" ]; then
        sonarr_put "/api/v3/downloadclient/$client_id" "Sonarr download client $client_id" "$updated"
      fi
    '';
  };

  environment.persistence."/persist".directories = [
    {
      directory = "/var/lib/sonarr";
      user = "sonarr";
      group = "sonarr";
    }
  ];
}
