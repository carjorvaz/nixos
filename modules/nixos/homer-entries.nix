{ lib, config, ... }:

let
  cfg = config.services.homer;

  # Controls display order on the dashboard; unlisted groups appear at the end.
  groupOrder = [
    "arr"
    "media"
    "ai"
    "home"
    "productivity"
    "services"
  ];

  groupLabels = {
    arr = "Arr!";
    media = "Media";
    ai = "AI";
    home = "Home";
    productivity = "Productivity";
    services = "Services";
  };

  grouped = lib.groupBy (e: e.group) cfg.entries;
  knownGroups = builtins.filter (g: builtins.hasAttr g grouped) groupOrder;
  unknownGroups = builtins.filter (g: !(builtins.elem g groupOrder)) (builtins.attrNames grouped);
  orderedGroups = knownGroups ++ unknownGroups;

  # Strip the internal "group" key and any empty-string fields before serialization.
  cleanEntry = e: lib.filterAttrs (n: v: n != "group" && v != "") e;

  sortedItems = items: lib.sort (a: b: a.name < b.name) (map cleanEntry items);

  toHomerServices = map (key: {
    name = groupLabels.${key} or key;
    items = sortedItems grouped.${key};
  }) orderedGroups;

  emptyNameEntries = builtins.filter (e: e.name == "") cfg.entries;
  emptyGroupEntries = builtins.filter (e: e.group == "") cfg.entries;
  hasValidUrlScheme = url: builtins.match "^https?://[^[:space:]/][^[:space:]]*$" url != null;
  invalidUrlEntries = builtins.filter (e: !(hasValidUrlScheme e.url)) cfg.entries;

  duplicateNamesInGroup =
    items:
    let
      counts = lib.foldl' (
        acc: item: if item.name == "" then acc else acc // { ${item.name} = (acc.${item.name} or 0) + 1; }
      ) { } items;
    in
    lib.filter (name: counts.${name} > 1) (builtins.attrNames counts);

  duplicateGroupEntries = lib.concatMap (
    group: map (name: "${group}/${name}") (duplicateNamesInGroup grouped.${group})
  ) (builtins.attrNames grouped);
in
{
  options.services.homer.entries = lib.mkOption {
    type = lib.types.listOf (
      lib.types.submodule {
        freeformType = lib.types.attrsOf lib.types.anything;
        options = {
          name = lib.mkOption {
            type = lib.types.nonEmptyStr;
            description = "Display name of the service entry.";
          };
          url = lib.mkOption {
            type = lib.types.strMatching "^https?://[^[:space:]/][^[:space:]]*$";
            description = "HTTP(S) URL for the dashboard entry.";
          };
          group = lib.mkOption {
            type = lib.types.nonEmptyStr;
            default = "services";
            description = "Group key for categorizing the entry on the dashboard.";
          };
        };
      }
    );
    default = [ ];
    description = "Service entries for the Homer dashboard, auto-collected from profiles.";
  };

  config = lib.mkIf cfg.enable {
    assertions = [
      {
        assertion = emptyNameEntries == [ ];
        message = "services.homer.entries items must have a non-empty name.";
      }
      {
        assertion = emptyGroupEntries == [ ];
        message = "services.homer.entries items must have a non-empty group.";
      }
      {
        assertion = invalidUrlEntries == [ ];
        message = "services.homer.entries items must use an http:// or https:// url: ${
          lib.concatStringsSep ", " (map (e: "${e.name} (${e.url})") invalidUrlEntries)
        }";
      }
      {
        assertion = duplicateGroupEntries == [ ];
        message = "services.homer.entries must not contain duplicate entry names within a group: ${lib.concatStringsSep ", " duplicateGroupEntries}";
      }
    ];

    services.homer.settings.services = toHomerServices;
  };
}
