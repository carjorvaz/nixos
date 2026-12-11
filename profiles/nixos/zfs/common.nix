{
  config,
  lib,
  ...
}:

let
  cfg = config.cjv.zfs;
  datasetPattern = "^[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)+$";
  propertyPattern = "^[a-z][a-z0-9_.:-]*$";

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

  nonEmptyDatasets = lib.filterAttrs (_: props: props != { }) cfg.datasetProperties;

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
  options.cjv.zfs.datasetProperties = lib.mkOption {
    type = lib.types.attrsOf (lib.types.attrsOf lib.types.nonEmptyStr);
    default = { };
    description = ''
      Declarative ZFS dataset properties applied after zfs.target. Maps each
      dataset ("pool/dataset") to an attribute set of property/value pairs;
      missing datasets are logged and skipped cleanly.
    '';
  };

  config = {
    assertions = [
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

    systemd.services.zfs-dataset-tuning = lib.mkIf (nonEmptyDatasets != { }) {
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
}
