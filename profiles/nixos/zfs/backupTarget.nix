{
  config,
  lib,
  pkgs,
  self,
  ...
}:
let
  cfg = config.services.zfsBackup.target;
  zfsDatasetPattern = "^[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)+$";
  sourceNamePattern = "^[a-z0-9_-]+$";

  # Ancestor datasets strictly between `base` and `ds`, shallowest-first, so each
  # intermediate container dataset gets explicit canmount=off and mountpoint=none.
  parentDatasetsUnder =
    base: ds:
    let
      rel = lib.removePrefix "${base}/" ds;
      parts = lib.splitString "/" rel;
      parentParts = lib.init parts;
    in
    builtins.genList (i: "${base}/${lib.concatStringsSep "/" (lib.take (i + 1) parentParts)}") (
      builtins.length parentParts
    );

  formatAuthorizedKey =
    from: key:
    let
      prefix = if from == null then "restrict" else ''restrict,from="${from}"'';
      firstToken = builtins.head (lib.splitString " " key);
      isBareKey =
        lib.hasPrefix "ssh-" firstToken
        || lib.hasPrefix "ecdsa-" firstToken
        || lib.hasPrefix "sk-" firstToken;
    in
    if lib.hasPrefix "restrict " key then
      if from == null then key else "${prefix} ${lib.removePrefix "restrict " key}"
    else if lib.hasPrefix "restrict," key then
      if from == null || lib.hasInfix "from=" firstToken then
        key
      else
        "${prefix},${lib.removePrefix "restrict," key}"
    else if isBareKey then
      "${prefix} ${key}"
    else
      "${prefix},${key}";

  sourceDatasets = lib.mapAttrsToList (_: src: src.dataset) cfg.sources;
  validSourceDatasets = builtins.filter (ds: lib.hasPrefix "${cfg.dataset}/" ds) sourceDatasets;
  allParentDatasets = lib.unique (
    lib.concatMap (parentDatasetsUnder cfg.dataset) validSourceDatasets
  );
  containerDatasets = lib.unique (allParentDatasets ++ validSourceDatasets);

  legacyPerms = "canmount,change-key,compression,create,destroy,hold,mount,mountpoint,receive,release,rollback,snapshot";
  sourceBasePerms = "canmount,change-key,compression,create,hold,mount,mountpoint,receive,release,rollback";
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
      description = "Legacy shared SSH public keys authorized for the shared `syncoid` user.";
      example = [
        "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIFoo... root@trajanus"
      ];
    };

    dataset = lib.mkOption {
      type = lib.types.strMatching zfsDatasetPattern;
      default = "zsafe/backups";
      description = "Root ZFS dataset where backups will be stored.";
    };

    mountpoint = lib.mkOption {
      type = lib.types.strMatching "^/.+$";
      default = "/mnt/backups";
      description = "Where to mount the backup dataset.";
    };

    sources = lib.mkOption {
      type = lib.types.attrsOf (
        lib.types.submodule (
          { name, ... }:
          {
            options = {
              sshPublicKeys = lib.mkOption {
                type = lib.types.listOf lib.types.nonEmptyStr;
                default = [ ];
                description = "SSH public keys authorized for the isolated `syncoid-${name}` user.";
                example = [
                  "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIFoo... syncoid@hadrianus"
                ];
              };

              from = lib.mkOption {
                type = lib.types.nullOr lib.types.nonEmptyStr;
                default = null;
                description = "Optional OpenSSH authorized_keys `from=\"...\"` restriction pattern.";
                example = "100.103.78.39";
              };

              dataset = lib.mkOption {
                type = lib.types.strMatching zfsDatasetPattern;
                default = "${cfg.dataset}/raw/${name}";
                defaultText = lib.literalExpression ''"''${config.services.zfsBackup.target.dataset}/raw/''${name}"'';
                description = "Isolated ZFS container dataset delegated exclusively to `syncoid-${name}`.";
              };

              allowDestroy = lib.mkOption {
                type = lib.types.bool;
                default = false;
                description = "Whether to also delegate `destroy` and `snapshot` permissions to `syncoid-${name}`.";
              };
            };
          }
        )
      );
      default = { };
      description = "Per-source isolated backup targets with dedicated system users and scoped ZFS delegations.";
    };
  };

  config = lib.mkIf cfg.enable {
    assertions = [
      {
        assertion = cfg.sshPublicKeys != [ ] || cfg.sources != { };
        message = "services.zfsBackup.target must configure non-empty sshPublicKeys or sources when services.zfsBackup.target.enable is true.";
      }
      {
        assertion = cfg.dataset != "";
        message = "services.zfsBackup.target.dataset must not be empty when services.zfsBackup.target.enable is true.";
      }
      {
        assertion = lib.hasPrefix "/" cfg.mountpoint;
        message = "services.zfsBackup.target.mountpoint must be an absolute path.";
      }
      {
        assertion = builtins.length (lib.unique sourceDatasets) == builtins.length sourceDatasets;
        message = "services.zfsBackup.target.sources datasets must be distinct across all sources.";
      }
      {
        assertion = lib.all (
          ds: !(builtins.any (other: other != ds && lib.hasPrefix "${other}/" ds) sourceDatasets)
        ) sourceDatasets;
        message = "services.zfsBackup.target.sources datasets must not nest inside another source's dataset.";
      }
    ]
    ++ lib.concatLists (
      lib.mapAttrsToList (name: src: [
        {
          assertion = builtins.match sourceNamePattern name != null;
          message = "services.zfsBackup.target.sources.${name}: source name must match ${sourceNamePattern}.";
        }
        {
          assertion = src.sshPublicKeys != [ ];
          message = "services.zfsBackup.target.sources.${name}.sshPublicKeys must not be empty.";
        }
        {
          assertion = lib.hasPrefix "${cfg.dataset}/" src.dataset;
          message = "services.zfsBackup.target.sources.${name}.dataset (${src.dataset}) must be under ${cfg.dataset}/.";
        }
        {
          assertion = src.from == null || builtins.match ''^[^[:space:]"]+$'' src.from != null;
          message = "services.zfsBackup.target.sources.${name}.from must not contain whitespace or double quotes.";
        }
      ]) cfg.sources
    );

    # Prune-only with ~2x source retention so sources prune first and syncoid
    # advances to a newer common base snapshot before the target prunes old
    # ones. Sanoid never prunes below retention minimums if replication stops.
    services.sanoid = {
      interval = lib.mkDefault "*-*-* *:30:00";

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

      datasets =
        if cfg.sshPublicKeys != [ ] then
          {
            ${cfg.dataset} = {
              use_template = [ "backup" ];
              recursive = true;
              process_children_only = true;
            };
          }
          // lib.genAttrs containerDatasets (_: {
            use_template = [ "backup" ];
            process_children_only = true;
          })
        else
          lib.mapAttrs' (
            _: src:
            lib.nameValuePair src.dataset {
              use_template = [ "backup" ];
              recursive = true;
              process_children_only = true;
            }
          ) cfg.sources;
    };

    # PermitUserEnvironment is global-only in OpenSSH (disallowed inside Match blocks).
    services.openssh.extraConfig = ''
      PermitUserEnvironment no
      Match User syncoid*
        AllowTcpForwarding no
        AllowAgentForwarding no
        PermitTTY no
        X11Forwarding no
        AllowStreamLocalForwarding no
        PermitTunnel no
    '';

    users = {
      groups.syncoid = { };

      users =
        lib.optionalAttrs (cfg.sshPublicKeys != [ ]) {
          syncoid = {
            isSystemUser = true;
            group = "syncoid";
            home = "/var/lib/syncoid";
            createHome = true;
            openssh.authorizedKeys.keys = map (formatAuthorizedKey null) cfg.sshPublicKeys;
            shell = pkgs.bash;
          };
        }
        // lib.mapAttrs' (
          name: src:
          lib.nameValuePair "syncoid-${name}" {
            isSystemUser = true;
            group = "syncoid";
            home = "/var/lib/syncoid-${name}";
            createHome = true;
            openssh.authorizedKeys.keys = map (formatAuthorizedKey src.from) src.sshPublicKeys;
            shell = pkgs.bash;
          }
        ) cfg.sources;
    };

    systemd.services.syncoid-permissions = {
      description = "Provision backup datasets and grant least-privilege ZFS permissions to syncoid users";
      wantedBy = [ "multi-user.target" ];
      after = [ "zfs.target" ];
      before = [
        "sanoid.service"
        "sanoid-health.service"
      ];
      serviceConfig = {
        Type = "oneshot";
        RemainAfterExit = true;
      };
      script = ''
        set -euo pipefail
        ZFS=/run/booted-system/sw/bin/zfs
        [ -x "$ZFS" ] || ZFS=${pkgs.zfs}/bin/zfs

        if ! "$ZFS" list -H -o name ${lib.escapeShellArg cfg.dataset} >/dev/null 2>&1; then
          "$ZFS" create -p -o mountpoint=${lib.escapeShellArg cfg.mountpoint} ${lib.escapeShellArg cfg.dataset}
        fi
        "$ZFS" set atime=off primarycache=metadata ${lib.escapeShellArg cfg.dataset}
      ''
      + lib.optionalString (cfg.sshPublicKeys != [ ]) ''

        "$ZFS" allow -u syncoid ${lib.escapeShellArg legacyPerms} ${lib.escapeShellArg cfg.dataset}
        if [ -d ${lib.escapeShellArg cfg.mountpoint} ]; then
          ${pkgs.coreutils}/bin/chown syncoid:syncoid ${lib.escapeShellArg cfg.mountpoint}
        fi
      ''
      + lib.concatMapStrings (parent: ''

        if ! "$ZFS" list -H -o name ${lib.escapeShellArg parent} >/dev/null 2>&1; then
          "$ZFS" create -p -o canmount=off -o mountpoint=none ${lib.escapeShellArg parent}
        fi
      '') allParentDatasets
      + lib.concatStrings (
        lib.mapAttrsToList (
          name: src:
          let
            user = "syncoid-${name}";
            perms = if src.allowDestroy then "${sourceBasePerms},destroy,snapshot" else sourceBasePerms;
          in
          ''

            if ! "$ZFS" list -H -o name ${lib.escapeShellArg src.dataset} >/dev/null 2>&1; then
              "$ZFS" create -p -o canmount=off -o mountpoint=none -o atime=off -o primarycache=metadata ${lib.escapeShellArg src.dataset}
            else
              "$ZFS" set canmount=off mountpoint=none atime=off primarycache=metadata ${lib.escapeShellArg src.dataset}
            fi
            "$ZFS" allow -u ${lib.escapeShellArg user} ${lib.escapeShellArg perms} ${lib.escapeShellArg src.dataset}
          ''
        ) cfg.sources
      );
    };

    environment.persistence."/persist".directories =
      lib.optional (cfg.sshPublicKeys != [ ]) "/var/lib/syncoid"
      ++ lib.mapAttrsToList (name: _: "/var/lib/syncoid-${name}") cfg.sources;
  };
}
