{
  config,
  self,
  lib,
  pkgs,
  ...
}:

let
  cfg = config.cjv.storage.pius.darwinFileBackups;
  # Keep the existing dataset and mountpoint names to avoid moving live backup
  # data around on pius just for nomenclature.
  inherit (cfg) dataset mountpoint hosts;
  zfsDatasetPattern = "^[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)+$";
  absPathPattern = "^/[^[:space:]]+$";
  hostSegmentPattern = "^[A-Za-z0-9._-]+$";
in
{
  options.cjv.storage.pius.darwinFileBackups = {
    dataset = lib.mkOption {
      type = lib.types.strMatching zfsDatasetPattern;
      default = "zsafe/mac-backups";
      description = "ZFS dataset for plain-file Darwin backups.";
    };

    mountpoint = lib.mkOption {
      type = lib.types.strMatching absPathPattern;
      default = "/mnt/mac-backups";
      description = "Mountpoint for plain-file Darwin backups.";
    };

    hosts = lib.mkOption {
      type = lib.types.nonEmptyListOf (lib.types.strMatching hostSegmentPattern);
      default = [ "air" ];
      description = "Darwin host directories to ensure under the backup mountpoint.";
    };
  };

  imports = [
    "${self}/profiles/nixos/zfs/sanoid.nix"
  ];

  config = {
    assertions = [
      {
        assertion = hosts != [ ];
        message = "cjv.storage.pius.darwinFileBackups.hosts must not be empty.";
      }
      {
        assertion = builtins.all (h: h != "." && h != "..") hosts;
        message = "cjv.storage.pius.darwinFileBackups.hosts must not contain '.' or '..'.";
      }
      {
        assertion = builtins.length (lib.unique hosts) == builtins.length hosts;
        message = "cjv.storage.pius.darwinFileBackups.hosts must not contain duplicate host names.";
      }
    ];

    services.sanoid = {
      templates.darwinFiles = {
        frequently = 0;
        hourly = 48;
        daily = 30;
        weekly = 12;
        monthly = 24;
        yearly = 5;
        autosnap = true;
        autoprune = true;
      };

      datasets.${dataset} = {
        use_template = [ "darwinFiles" ];
        recursive = true;
      };
    };

    systemd.services.darwin-file-backups-dataset = {
      description = "Create and tune the ZFS dataset for plain-file Darwin backups";
      wantedBy = [ "multi-user.target" ];
      after = [ "zfs.target" ];
      serviceConfig = {
        Type = "oneshot";
        RemainAfterExit = true;
      };
      script = ''
        set -euo pipefail
        ZFS=/run/booted-system/sw/bin/zfs
        [ -x "$ZFS" ] || ZFS=${pkgs.zfs}/bin/zfs

        if ! "$ZFS" list -H -o name ${lib.escapeShellArg dataset} >/dev/null 2>&1; then
          "$ZFS" create -o mountpoint=${lib.escapeShellArg mountpoint} ${lib.escapeShellArg dataset}
        fi

        "$ZFS" set atime=off primarycache=metadata ${lib.escapeShellArg dataset}
        "$ZFS" mount ${lib.escapeShellArg dataset} >/dev/null 2>&1 || true
        ${lib.concatMapStringsSep "\n" (
          host: "${pkgs.coreutils}/bin/install -d -m 0750 ${lib.escapeShellArg "${mountpoint}/${host}"}"
        ) hosts}
      '';
    };

    systemd.tmpfiles.rules = [
      "d ${mountpoint} 0750 root root -"
    ];
  };
}
