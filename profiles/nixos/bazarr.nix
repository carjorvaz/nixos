{
  config,
  lib,
  pkgs,
  ...
}:

let
  domain = "bazarr.vaz.ovh";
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
        locations."/".proxyPass = "http://127.0.0.1:6767";
      };
    };

    bazarr.enable = true;

    homer.entries = [
      {
        name = "Bazarr";
        subtitle = "Subtitles";
        url = "https://${domain}";
        logo = "/assets/icons/bazarr.svg";
        group = "arr";
      }
    ];
  };

  users.users.bazarr.extraGroups = [ "media" ];

  systemd.services.bazarr = {
    # nixpkgs' bazarr module exposes no bind-address option; pin general.ip to
    # loopback before startup so tailscale0 cannot bypass nginx tailscaleAuth.
    preStart = lib.mkBefore ''
      set -euo pipefail
      cfg=${lib.escapeShellArg "${config.services.bazarr.dataDir}/config/config.yaml"}
      if [ -f "$cfg" ]; then
        tmp="$(${pkgs.coreutils}/bin/mktemp "$cfg.XXXXXX")"
        trap '${pkgs.coreutils}/bin/rm -f "$tmp"' EXIT
        ${pkgs.yq-go}/bin/yq '.general.ip = "127.0.0.1"' "$cfg" > "$tmp"
        ${pkgs.coreutils}/bin/mv -f "$tmp" "$cfg"
        trap - EXIT
      fi
    '';
    serviceConfig.UMask = lib.mkForce "0002";
  };

  environment.persistence."/persist".directories = [
    {
      directory = "/var/lib/bazarr";
      user = "bazarr";
      group = "bazarr";
    }
  ];
}
