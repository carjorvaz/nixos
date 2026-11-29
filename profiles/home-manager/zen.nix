{
  inputs,
  pkgs,
  lib,
  ...
}:

let
  shared = import ./firefox-common.nix { inherit inputs pkgs lib; };

  # Zen is a Firefox fork, so it keeps Firefox's profile layout: profiles.ini
  # and installs.ini in the app-data root plus one directory per profile. We pin
  # a single managed profile and leave whatever profile Zen creates for itself
  # alone.
  zenConfigPath = "Library/Application Support/zen";
  zenProfileName = "hm-managed";
  zenProfilePath = "${zenConfigPath}/Profiles/${zenProfileName}";

  # Firefox derives this from the install path (CityHash64 of the app's
  # directory, upper-case hex); Zen computed it itself and wrote it to
  # installs.ini on first launch. It stays stable while Zen lives in
  # /Applications/Zen.app. Pinning it stops Zen from creating a fresh profile on
  # every launch.
  zenInstallHash = "6ED35B3CA1B5D3AF";

  # "Usual extensions", minus Sidebery: Zen ships native vertical tabs, and a
  # sidebar add-on would fight them.
  zenExtensions =
    shared.commonExtensions ++ lib.remove shared.firefoxAddons.sidebery shared.macManagedExtensions;

  # Firefox loads profile extensions from one directory, one <addon-id>.xpi per
  # add-on. Building them through buildEnv produces exactly that layout (the
  # same trick home-manager's own Firefox module uses), so no add-on ids are
  # hardcoded here.
  zenExtensionsEnv = pkgs.buildEnv {
    name = "zen-extensions";
    paths = zenExtensions;
  };
  zenExtensionsStorePath = "${zenExtensionsEnv}/share/mozilla/extensions/{ec8030f7-c20a-464f-9b0e-13a3a9e97384}";

  # user.js is re-applied on every start, which is what makes these settings
  # declarative: the browser cannot drift away from them.
  toUserJs =
    settings:
    lib.concatStringsSep "\n" (
      lib.mapAttrsToList (
        name: value: "user_pref(${builtins.toJSON name}, ${builtins.toJSON value});"
      ) settings
    )
    + "\n";

  # The [Install<hash>] section is what actually selects the profile for this
  # install. "Default=1" on its own is legacy and ignored: with only that, Zen
  # creates a fresh profile and registers its own [Install...] section.
  zenProfilesIni = ''
    [Profile0]
    Name=${zenProfileName}
    IsRelative=1
    Path=Profiles/${zenProfileName}
    Default=1

    [Install${zenInstallHash}]
    Default=Profiles/${zenProfileName}
    Locked=1

    [General]
    StartWithLastProfile=1
    Version=2
  '';

  # Tab unloading. Zen removed its own time-based unloader and now defers to
  # Firefox's, which only fires under memory pressure, so there are two layers:
  # the native idle gate below, and Auto Tab Discard for time-based unloading
  # that does not wait for pressure.
  zenTabSettings = {
    # Minimum idle time (ms) before a tab is even a candidate for native
    # unloading. Actual unloading still depends on memory pressure; the ranked
    # queue is visible at about:unloads.
    "browser.tabs.min_inactive_duration_before_unload" = 300000;

    # Let the native unloader act, and make unloaded tabs look unloaded.
    "browser.tabs.unloadOnLowMemory" = true;
    "browser.tabs.fadeOutUnloadedTabs" = true;

    # Extensions dropped into the profile come up enabled rather than waiting
    # for a manual allow.
    "extensions.autoDisableScopes" = 0;

    # Bypass Paywalls Clean is a self-built, unsigned xpi. Zen is not
    # Mozilla-branded, so it honours this pref; official Firefox release builds
    # ignore it. If the add-on still does not load, that is why.
    "xpinstall.signatures.required" = false;
  };
in

# STATE:
# - Pick Kagi as the default search engine (search.json.mozlz4 is not managed
#   here; set it once in Settings > Search and it persists in the profile)
# - Enable Bitwarden only once Zen is a keeper; unlocking caches the vault key
#   in this profile
# - Configure Auto Tab Discard: keep pinned/active tabs, tune the idle
#   threshold, add exceptions for anything that must not reload
# - Decide whether Zen's Essentials/pinned row replaces the Sidebery workflow
# - Set as default browser only if the trial sticks
{
  # These live inside the profile and Firefox only ever reads them, so a store
  # symlink is fine.
  home.file = lib.mkIf pkgs.stdenv.hostPlatform.isDarwin {
    "${zenProfilePath}/user.js" = {
      text = toUserJs (shared.commonSettings // zenTabSettings);
      force = true;
    };

    "${zenProfilePath}/extensions" = {
      source = zenExtensionsStorePath;
      recursive = true;
      force = true;
    };

    # Firefox only creates this to timestamp a profile it made itself; seeding
    # it keeps the managed profile from looking brand new.
    "${zenProfilePath}/times.json" = {
      text = builtins.toJSON { created = 1763000000000; };
      force = true;
    };
  };

  # profiles.ini must be a writable real file. Zen rewrites it as it registers
  # the install's default profile, and a read-only Nix symlink made that write
  # fail, after which the profile it had just created could not be resolved
  # ("profile could not be loaded"). Same reason the Brave external-extension
  # descriptors in this repo are materialised as real files rather than links.
  home.activation.zenProfileRegistration = lib.mkIf pkgs.stdenv.hostPlatform.isDarwin (
    lib.hm.dag.entryAfter [ "linkGeneration" ] ''
      zenDir="$HOME/${zenConfigPath}"
      zenProfile="$zenDir/Profiles/${zenProfileName}"

      $DRY_RUN_CMD mkdir -p "$zenProfile"

      # installs.ini goes too: a stale entry there pointing at a profile we have
      # since removed is the other way this goes wrong.
      $DRY_RUN_CMD rm -f "$zenDir/profiles.ini" "$zenDir/installs.ini"

      $DRY_RUN_CMD install -m 0644 ${pkgs.writeText "zen-profiles.ini" zenProfilesIni} "$zenDir/profiles.ini"
    ''
  );
}
