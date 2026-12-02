{
  config,
  lib,
  ...
}:

let
  cfg = config.cjv.impermanence.zfsBootRollback;
  shutdownRollbackActive = config.cjv.impermanence.zfsShutdownRollback.enable or false;
  datasetPattern = "^[a-zA-Z0-9._-]+(/[a-zA-Z0-9._-]+)+$";
  snapshotPattern = "^[a-zA-Z0-9._-]+(/[a-zA-Z0-9._-]+)+@[a-zA-Z0-9._:-]+$";
  isValidDataset = ds: builtins.match datasetPattern ds != null;
  isValidSnapshot = snap: builtins.match snapshotPattern snap != null;
  pool =
    if cfg.rootDataset == null then null else builtins.elemAt (lib.splitString "/" cfg.rootDataset) 0;
  snapshot =
    if cfg.rootDataset == null then
      null
    else if cfg.blankSnapshot != null then
      cfg.blankSnapshot
    else
      "${cfg.rootDataset}@blank";
  importService = if pool == null then null else "zfs-import-${pool}.service";
in
{
  options.cjv.impermanence.zfsBootRollback = {
    rootDataset = lib.mkOption {
      type = lib.types.nullOr (lib.types.strMatching datasetPattern);
      default = null;
      example = "zlocal/root";
      description = ''
        Root dataset to roll back before mounting `/sysroot` in initrd.
        Leave unset to disable boot-time ZFS rollback.
      '';
    };

    blankSnapshot = lib.mkOption {
      type = lib.types.nullOr (lib.types.strMatching snapshotPattern);
      default = null;
      example = "zlocal/root@blank";
      description = ''
        Snapshot to roll back to before mounting the root dataset. Defaults to
        `<rootDataset>@blank`.
      '';
    };
  };

  config = lib.mkMerge [
    {
      assertions = [
        {
          assertion = cfg.rootDataset != null || cfg.blankSnapshot == null;
          message = "cjv.impermanence.zfsBootRollback.blankSnapshot cannot be set when rootDataset is null.";
        }
      ];
    }

    (lib.mkIf (cfg.rootDataset != null) {
      assertions = [
        {
          assertion = !shutdownRollbackActive;
          message = "cjv.impermanence.zfsBootRollback and cjv.impermanence.zfsShutdownRollback cannot both be active simultaneously.";
        }
        {
          assertion = isValidDataset cfg.rootDataset;
          message = "cjv.impermanence.zfsBootRollback.rootDataset must be a valid non-empty ZFS dataset path (pool/dataset), got: ${cfg.rootDataset}";
        }
        {
          assertion = isValidSnapshot snapshot && lib.hasPrefix "${cfg.rootDataset}@" snapshot;
          message = "cjv.impermanence.zfsBootRollback.blankSnapshot must be a valid snapshot of ${cfg.rootDataset}, got: ${snapshot}";
        }
      ];

      boot.initrd.systemd.enable = true;

      boot.initrd.systemd.services.zfs-rollback-root = {
        description = "Roll back ZFS root dataset before mounting /sysroot";
        requiredBy = [ "sysroot.mount" ];
        requires = [ importService ];
        after = [ importService ];
        before = [
          "sysroot.mount"
          "shutdown.target"
        ];
        conflicts = [ "shutdown.target" ];
        unitConfig.DefaultDependencies = false;
        serviceConfig = {
          Type = "oneshot";
          RemainAfterExit = true;
        };
        script = ''
          printf 'Rolling back %s to %s\n' ${lib.escapeShellArg cfg.rootDataset} ${lib.escapeShellArg snapshot}
          /bin/zfs rollback -r ${lib.escapeShellArg snapshot}
        '';
      };
    })
  ];
}
