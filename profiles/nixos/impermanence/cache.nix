{
  config,
  lib,
  pkgs,
  ...
}:

let
  cfg = config.cjv.impermanence.cache;
  datasetPattern = "^[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)+$";
  mountpointPattern = "^/[^[:space:]]+$";
  normalizedMountpoint = lib.removeSuffix "/" cfg.mountpoint;
  zfsPackage = config.boot.zfs.package or pkgs.zfs;
in
{
  options.cjv.impermanence.cache = {
    enable = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = ''
        Store non-backed-up persistent logs and caches on a dedicated ZFS
        dataset separate from `/persist`. When disabled, entries transparently
        fall back to `/persist` so existing hosts remain boot-safe until the
        cache dataset is created.
      '';
    };

    dataset = lib.mkOption {
      type = lib.types.nullOr (lib.types.strMatching datasetPattern);
      default = null;
      example = "zlocal/cache";
      description = "ZFS dataset backing the separate cache persistence tier.";
    };

    mountpoint = lib.mkOption {
      type = lib.types.strMatching mountpointPattern;
      default = "/cache";
      example = "/cache";
      description = "Mountpoint for the non-backed-up cache persistence tier.";
    };

    directories = lib.mkOption {
      type = lib.types.listOf lib.types.anything;
      default = [ ];
      description = "Directories persisted in the cache tier (or `/persist` while disabled).";
    };

    files = lib.mkOption {
      type = lib.types.listOf lib.types.anything;
      default = [ ];
      description = "Files persisted in the cache tier (or `/persist` while disabled).";
    };
  };

  config = lib.mkMerge [
    {
      assertions = [
        {
          assertion = (!cfg.enable) || cfg.dataset != null;
          message = "cjv.impermanence.cache.dataset must be set when cjv.impermanence.cache.enable is true.";
        }
        {
          assertion = normalizedMountpoint != "/persist";
          message = "cjv.impermanence.cache.mountpoint must not be \"/persist\".";
        }
      ];
    }

    (lib.mkIf (!cfg.enable) {
      environment.persistence."/persist" = {
        inherit (cfg) directories files;
      };
    })

    (lib.mkIf (cfg.enable && cfg.dataset != null && normalizedMountpoint != "/persist") {
      # Impermanence bind mounts must be available before stage 2.
      fileSystems.${cfg.mountpoint} = {
        device = cfg.dataset;
        fsType = "zfs";
        options = [ "zfsutil" ];
        neededForBoot = true;
      };

      environment.persistence.${cfg.mountpoint} = {
        hideMounts = true;
        inherit (cfg) directories files;
      };

      # Refuse live activation when the cache ZFS dataset does not yet exist so
      # the host cannot reboot into a missing neededForBoot mount.
      system.preSwitchChecks.checkImpermanenceCacheDataset = ''
        checkImpermanenceCacheDataset() {
          if [[ ! -e /run/booted-system ]]; then
            return
          fi

          local zfs="/run/booted-system/sw/bin/zfs"
          if [[ ! -x "$zfs" ]]; then
            zfs=${lib.escapeShellArg "${zfsPackage}/bin/zfs"}
          fi

          if ! "$zfs" list -H -o name ${lib.escapeShellArg cfg.dataset} >/dev/null 2>&1; then
            printf '%s\n' \
              ${lib.escapeShellArg "ERROR: cjv.impermanence.cache dataset '${cfg.dataset}' does not exist."} \
              ${lib.escapeShellArg "Create it before switching so the next boot does not fail on neededForBoot mount '${cfg.mountpoint}':"} \
              ${lib.escapeShellArg "  zfs create -o mountpoint=${cfg.mountpoint} -o atime=off -o compression=lz4 ${cfg.dataset}"} >&2
            exit 1
          fi
        }
        checkImpermanenceCacheDataset
      '';
    })
  ];
}
