{
  config,
  lib,
  pkgs,
  ...
}:
let
  failureNotify = config.cjv.zfs.failureNotifyUnit or null;
  sanoidPkg = config.services.sanoid.package or pkgs.sanoid;
in
{
  # Syncoid transfer optimizations (compression and buffering)
  environment.systemPackages = with pkgs; [
    lzop
    mbuffer
  ];

  services.sanoid = {
    enable = true;

    # Default snapshot template
    templates.default = {
      frequently = 0; # opt-in per host alongside services.sanoid.interval = "*:0/15"
      hourly = 24; # every hour, keep 24 (1 day)
      daily = 7; # every day, keep 7 (1 week)
      weekly = 4; # every week, keep 4 (1 month)
      monthly = 12; # every month, keep 12 (1 year)
      yearly = 2; # every year, keep 2
      autosnap = true;
      autoprune = true;
    };
  };

  systemd = {
    services = {
      sanoid.onFailure = lib.optional (failureNotify != null) failureNotify;

      sanoid-health = {
        description = "Sanoid ZFS pool health, capacity, and snapshot freshness check";
        after = [ "zfs.target" ];
        onFailure = lib.optional (failureNotify != null) failureNotify;
        environment.TZ = "UTC";
        unitConfig.ConditionPathExists = "/etc/sanoid/sanoid.conf";
        serviceConfig = {
          Type = "oneshot";
          DynamicUser = true;
          RuntimeDirectory = "sanoid-health";
        };
        # Each --monitor-* sub in sanoid 2.3.0 calls exit immediately, so run all
        # three checks separately and propagate the worst non-zero exit code.
        script = ''
          set -uo pipefail
          status=0
          for flag in --monitor-health --monitor-capacity --monitor-snapshots; do
            rc=0
            ${sanoidPkg}/bin/sanoid --configdir /etc/sanoid --cache-dir /run/sanoid-health --run-dir /run/sanoid-health "$flag" || rc=$?
            if [ "$rc" -gt "$status" ]; then
              status=$rc
            fi
          done
          exit "$status"
        '';
      };
    };

    timers.sanoid-health = {
      description = "Daily Sanoid ZFS health check";
      wantedBy = [ "timers.target" ];
      timerConfig = {
        OnCalendar = "daily";
        Persistent = true;
        RandomizedDelaySec = "30m";
      };
    };
  };
}
