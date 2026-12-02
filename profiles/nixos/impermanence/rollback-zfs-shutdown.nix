{
  config,
  lib,
  pkgs,
  ...
}:

# ZFS-based impermanence that rolls root back on clean shutdown rather than at
# the next boot. This keeps rollback policy separate from the storage layout.
let
  cfg = config.cjv.impermanence.zfsShutdownRollback;
  cfgZfs = config.boot.zfs;
  bootRollbackActive = (config.cjv.impermanence.zfsBootRollback.rootDataset or null) != null;
  snapshotPattern = "^[a-zA-Z0-9._-]+(/[a-zA-Z0-9._-]+)+@[a-zA-Z0-9._:-]+$";
  isValidSnapshot = snap: builtins.match snapshotPattern snap != null;
in
{
  options.cjv.impermanence.zfsShutdownRollback = {
    enable = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Roll back the ZFS root dataset on clean shutdown.";
    };

    blankSnapshot = lib.mkOption {
      type = lib.types.strMatching snapshotPattern;
      default = "zroot/local/root@blank";
      description = "ZFS snapshot to roll back to during clean shutdown.";
    };
  };

  config = lib.mkIf cfg.enable {
    assertions = [
      {
        assertion = !bootRollbackActive;
        message = "cjv.impermanence.zfsBootRollback and cjv.impermanence.zfsShutdownRollback cannot both be active simultaneously.";
      }
      {
        assertion = isValidSnapshot cfg.blankSnapshot;
        message = "cjv.impermanence.zfsShutdownRollback.blankSnapshot must be a valid ZFS snapshot (pool/dataset@snapshot), got: ${cfg.blankSnapshot}";
      }
    ];

    systemd.shutdownRamfs.contents."/etc/systemd/system-shutdown/zpool".source = lib.mkForce (
      pkgs.writeShellScript "zpool-sync-shutdown" ''
        ${cfgZfs.package}/bin/zfs rollback -r ${lib.escapeShellArg cfg.blankSnapshot}
        exec ${cfgZfs.package}/bin/zpool sync
      ''
    );

    systemd.shutdownRamfs.storePaths = [ "${cfgZfs.package}/bin/zfs" ];
  };
}
