{
  config,
  lib,
  pkgs,
  self,
  ...
}:
let
  cfg = config.services.zfsBackup.target;
in
{
  # sanoid is a shared dependency between backupTarget and backupSource;
  # the module system handles duplicate imports idempotently.
  imports = [
    "${self}/profiles/nixos/zfs/sanoid.nix"
  ];

  options.services.zfsBackup.target = {
    enable = lib.mkEnableOption "Enable ZFS backup target (receive backups from other hosts)";

    sshPublicKeys = lib.mkOption {
      type = lib.types.listOf lib.types.nonEmptyStr;
      default = [ ];
      description = "SSH public host keys of source machines that can send backups";
      example = [
        "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIFoo... root@trajanus"
      ];
    };

    dataset = lib.mkOption {
      type = lib.types.nonEmptyStr;
      default = "zsafe/backups";
      description = "ZFS dataset where backups will be stored (syncoid user gets permissions on this dataset and descendants)";
    };

    mountpoint = lib.mkOption {
      type = lib.types.strMatching "^/.+$";
      default = "/mnt/backups";
      description = "Where to mount the backup dataset";
    };
  };

  config = lib.mkIf cfg.enable {
    assertions = [
      {
        assertion = cfg.sshPublicKeys != [ ];
        message = "services.zfsBackup.target.sshPublicKeys must not be empty when services.zfsBackup.target.enable is true.";
      }
      {
        assertion = cfg.dataset != "";
        message = "services.zfsBackup.target.dataset must not be empty when services.zfsBackup.target.enable is true.";
      }
      {
        assertion = lib.hasPrefix "/" cfg.mountpoint;
        message = "services.zfsBackup.target.mountpoint must be an absolute path.";
      }
    ];

    # Prune-only with ~2x source retention so sources prune first and syncoid
    # advances to a newer common base snapshot before the target prunes old
    # ones. Sanoid never prunes below retention minimums if replication stops.
    services.sanoid = {
      templates.backup = {
        frequently = 0;
        hourly = 48;
        daily = 14;
        weekly = 8;
        monthly = 24;
        yearly = 5;
        autosnap = false;
        autoprune = true;
      };

      datasets.${cfg.dataset} = {
        use_template = [ "backup" ];
        recursive = true;
      };
    };

    users.users.syncoid = {
      isSystemUser = true;
      group = "syncoid";
      home = "/var/lib/syncoid";
      createHome = true;
      openssh.authorizedKeys.keys = cfg.sshPublicKeys;
      shell = pkgs.bash;
    };

    users.groups.syncoid = { };

    systemd.services.syncoid-permissions = {
      description = "Grant ZFS permissions to syncoid user for receiving backups";
      wantedBy = [ "multi-user.target" ];
      after = [ "zfs.target" ];
      serviceConfig = {
        Type = "oneshot";
        RemainAfterExit = true;
      };
      script = ''
        ${pkgs.zfs}/bin/zfs allow -u syncoid canmount,compression,create,destroy,hold,mount,mountpoint,receive,release,send,snapshot,rollback ${lib.escapeShellArg cfg.dataset}
        chown syncoid:syncoid ${lib.escapeShellArg cfg.mountpoint}
      '';
    };

    environment.persistence."/persist".directories = [
      "/var/lib/syncoid"
    ];
  };
}
