{
  config,
  lib,
  ...
}:

let
  cfg = config.cjv.zfs;
  poolPattern = "^[A-Za-z0-9._-]+$";
  datasetPattern = "^[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)+$";
  propertyPattern = "^[a-z][a-z0-9_.:-]*$";

  invalidPools = builtins.filter (pool: builtins.match poolPattern pool == null) (
    builtins.attrNames cfg.poolProperties
  );

  invalidPoolProperties = lib.concatLists (
    lib.mapAttrsToList (
      pool: props:
      map (prop: "${pool}:${prop}") (
        builtins.filter (prop: builtins.match propertyPattern prop == null) (builtins.attrNames props)
      )
    ) cfg.poolProperties
  );

  invalidDatasets = builtins.filter (ds: builtins.match datasetPattern ds == null) (
    builtins.attrNames cfg.datasetProperties
  );

  invalidProperties = lib.concatLists (
    lib.mapAttrsToList (
      ds: props:
      map (prop: "${ds}:${prop}") (
        builtins.filter (prop: builtins.match propertyPattern prop == null) (builtins.attrNames props)
      )
    ) cfg.datasetProperties
  );

  nonEmptyPools = lib.filterAttrs (_: props: props != { }) cfg.poolProperties;
  nonEmptyDatasets = lib.filterAttrs (_: props: props != { }) cfg.datasetProperties;

  poolTuningCommands = lib.concatStringsSep "\n" (
    lib.mapAttrsToList (
      pool: props:
      let
        propArgs = lib.concatStringsSep " " (
          lib.mapAttrsToList (k: v: "${lib.escapeShellArg k}=${lib.escapeShellArg v}") props
        );
        quotedPool = lib.escapeShellArg pool;
      in
      ''
        if "$ZPOOL" list -H -o name ${quotedPool} >/dev/null 2>&1; then
          "$ZPOOL" set ${propArgs} ${quotedPool}
        else
          printf 'zfs-pool-tuning: pool %s is not available; skipping\n' ${quotedPool} >&2
        fi
      ''
    ) nonEmptyPools
  );

  tuningCommands = lib.concatStringsSep "\n" (
    lib.mapAttrsToList (
      ds: props:
      let
        propArgs = lib.concatStringsSep " " (
          lib.mapAttrsToList (k: v: "${lib.escapeShellArg k}=${lib.escapeShellArg v}") props
        );
        quotedDs = lib.escapeShellArg ds;
      in
      ''
        if "$ZFS" list -H -o name ${quotedDs} >/dev/null 2>&1; then
          "$ZFS" set ${propArgs} ${quotedDs}
        else
          printf 'zfs-dataset-tuning: dataset %s is not available; skipping\n' ${quotedDs} >&2
        fi
      ''
    ) nonEmptyDatasets
  );
in
{
  options.cjv.zfs = {
    poolProperties = lib.mkOption {
      type = lib.types.attrsOf (lib.types.attrsOf lib.types.nonEmptyStr);
      default = { };
      description = ''
        Declarative ZFS pool properties applied after zfs.target. Maps each
        pool name to an attribute set of property/value pairs; missing pools
        are logged and skipped cleanly.
      '';
    };

    datasetProperties = lib.mkOption {
      type = lib.types.attrsOf (lib.types.attrsOf lib.types.nonEmptyStr);
      default = { };
      description = ''
        Declarative ZFS dataset properties applied after zfs.target. Maps each
        dataset ("pool/dataset") to an attribute set of property/value pairs;
        missing datasets are logged and skipped cleanly.
      '';
    };
  };

  config = {
    assertions = [
      {
        assertion = invalidPools == [ ];
        message = "cjv.zfs.poolProperties contains invalid pool name(s): ${lib.concatStringsSep ", " invalidPools} (expected pool name matching ${poolPattern}).";
      }
      {
        assertion = invalidPoolProperties == [ ];
        message = "cjv.zfs.poolProperties contains invalid property name(s): ${lib.concatStringsSep ", " invalidPoolProperties} (expected property name matching ${propertyPattern}).";
      }
      {
        assertion = invalidDatasets == [ ];
        message = "cjv.zfs.datasetProperties contains invalid dataset name(s): ${lib.concatStringsSep ", " invalidDatasets} (expected pool/dataset matching ${datasetPattern}).";
      }
      {
        assertion = invalidProperties == [ ];
        message = "cjv.zfs.datasetProperties contains invalid property name(s): ${lib.concatStringsSep ", " invalidProperties} (expected property name matching ${propertyPattern}).";
      }
    ];

    # Avoid force-importing a root pool that may still be active on another host.
    boot.zfs.forceImportRoot = lib.mkDefault false;

    services.zfs = {
      trim.enable = true;
      autoScrub.enable = true;
    };

    systemd.services = {
      zfs-pool-tuning = lib.mkIf (nonEmptyPools != { }) {
        description = "Apply declarative ZFS pool properties";
        wantedBy = [ "multi-user.target" ];
        after = [ "zfs.target" ];
        serviceConfig = {
          Type = "oneshot";
          RemainAfterExit = true;
        };
        script = ''
          set -euo pipefail
          ZPOOL=/run/booted-system/sw/bin/zpool
          [ -x "$ZPOOL" ] || ZPOOL=${lib.escapeShellArg "${config.boot.zfs.package}/bin/zpool"}
          ${poolTuningCommands}
        '';
      };

      zfs-dataset-tuning = lib.mkIf (nonEmptyDatasets != { }) {
        description = "Apply declarative ZFS dataset properties";
        wantedBy = [ "multi-user.target" ];
        after = [ "zfs.target" ];
        serviceConfig = {
          Type = "oneshot";
          RemainAfterExit = true;
        };
        script = ''
          set -euo pipefail
          ZFS=/run/booted-system/sw/bin/zfs
          [ -x "$ZFS" ] || ZFS=${lib.escapeShellArg "${config.boot.zfs.package}/bin/zfs"}
          ${tuningCommands}
        '';
      };
    };
  };
}
