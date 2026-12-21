{
  config,
  lib,
  pkgs,
  ...
}:

let
  emacsLiquidGlassIcon = pkgs.fetchurl {
    url = "https://raw.githubusercontent.com/leaferiksen/emacs-liquid-glass-icon/1d2cba63900f1e9d67914774c38d74b19601b630/Resources/Emacs.icns";
    sha256 = "1saxgm6rxl0q4mp6gchwwj9gcgicr60bj4gx2jlwaipfa7kfgv9p";
  };

  emacsLiquidGlassAssets = pkgs.fetchurl {
    url = "https://raw.githubusercontent.com/leaferiksen/emacs-liquid-glass-icon/1d2cba63900f1e9d67914774c38d74b19601b630/Resources/Assets.car";
    sha256 = "08bzygf6ihsglj81x9g143ccwyv68n1p9ss4pjmlsaagji3jzlqd";
  };

  primaryUser = config.system.primaryUser;
  primaryHome = config.users.users.${primaryUser}.home;
  expandUserVars =
    value:
    builtins.replaceStrings
      [
        "$HOME"
        "$USER"
      ]
      [
        primaryHome
        primaryUser
      ]
      (toString value);

  baseSystemPath = [
    "/usr/bin"
    "/bin"
    "/usr/sbin"
    "/sbin"
  ];

  # macOS Sequoia+ ignores PATH in Info.plist LSEnvironment for LaunchServices
  # GUI launches, so repair PATH inside Emacs.app's own wrapper instead of
  # relying on a mutable Doom envvar snapshot (which also bakes stale
  # emacs-packages-deps store hashes across rebuilds).
  guiPathEntries = lib.unique (
    map expandUserVars (
      (config.home-manager.users.${primaryUser}.home.sessionPath or [ ])
      ++ lib.splitString ":" config.environment.systemPath
    )
  );
  guiPrefixEntries = builtins.filter (dir: !(builtins.elem dir baseSystemPath)) guiPathEntries;
  guiPath = lib.concatStringsSep ":" guiPathEntries;
  guiPrefixPath = lib.concatStringsSep ":" guiPrefixEntries;

  guiDefaultVariables = {
    NIX_PROFILES = lib.concatStringsSep " " (
      map expandUserVars (lib.reverseList config.environment.profiles)
    );
    NIX_USER_PROFILE_DIR = "/nix/var/nix/profiles/per-user/${primaryUser}";
  }
  // lib.mapAttrs (_: expandUserVars) (
    lib.filterAttrs (
      name: _:
      builtins.elem name [
        "EDITOR"
        "HOMEBREW_CELLAR"
        "HOMEBREW_NO_ANALYTICS"
        "HOMEBREW_PREFIX"
        "HOMEBREW_REPOSITORY"
        "NIX_SSL_CERT_FILE"
        "PAGER"
        "TERMINFO_DIRS"
        "XDG_CONFIG_DIRS"
        "XDG_DATA_DIRS"
      ]
    ) config.environment.variables
  );

  guiEnvironment = {
    PATH = guiPath;
  }
  // guiDefaultVariables;

  exportGuiDefaultVars = lib.concatStrings (
    lib.mapAttrsToList (name: value: ''
      if [ -z "''${${name}+x}" ]; then
        export ${name}=${lib.escapeShellArg value}
      fi
    '') guiDefaultVariables
  );
in
{
  environment.systemPackages = with pkgs; [
    # Emacs - https://github.com/leaferiksen/emacs-liquid-glass-icon
    (
      let
        # Use stock nixpkgs Emacs (NS/Cocoa port) to stay on the binary cache;
        # Doom's auto-dark tracks macOS appearance asynchronously via defaults.
        myEmacs = (emacsPackagesFor emacs).emacsWithPackages (epkgs: [
          epkgs.pdf-tools
          epkgs.org-roam
          epkgs.treesit-grammars.with-all-grammars
        ]);
        emacsGuiWrapper = pkgs.writeShellScript "emacs-gui-wrapper" ''
          case ":''${PATH:-}:" in
            *:/run/current-system/sw/bin:*) ;;
            *)
              if [ -n "''${PATH:-}" ]; then
                export PATH=${lib.escapeShellArg guiPrefixPath}:"$PATH"
              else
                export PATH=${lib.escapeShellArg guiPath}
              fi
              ;;
          esac
          ${exportGuiDefaultVars}
          exec ${lib.escapeShellArg "${myEmacs}/Applications/Emacs.app/Contents/MacOS/.Emacs-wrapped"} "$@"
        '';
      in
      pkgs.symlinkJoin {
        name = "emacs-liquid-glass";
        paths = [ myEmacs ];
        nativeBuildInputs = [ pkgs.makeBinaryWrapper ];
        passthru = {
          inherit guiEnvironment;
        };
        postBuild = ''
                    plist="$out/Applications/Emacs.app/Contents/Info.plist"
                    macos_dir="$out/Applications/Emacs.app/Contents/MacOS"

                    # Keep a legacy .icns fallback, but declare the liquid-glass asset
                    # catalog explicitly so the modern icon path is coherent.
                    rm $out/Applications/Emacs.app/Contents/Resources/Emacs.icns
                    cp ${emacsLiquidGlassIcon} $out/Applications/Emacs.app/Contents/Resources/Emacs.icns
                    cp ${emacsLiquidGlassAssets} $out/Applications/Emacs.app/Contents/Resources/Assets.car

                    if ! grep -q '<key>CFBundleIconName</key>' "$plist"; then
                      sed -i '/<string>Emacs\.icns<\/string>/a\
          \t<key>CFBundleIconName</key>\
          \t<string>Emacs</string>' "$plist"
                    fi

                    # Keep CFBundleExecutable as a Mach-O binary (makeBinaryWrapper) for
                    # macOS TCC permissions while injecting Nix/Homebrew/user PATH
                    # only when LaunchServices handed us a bare environment.
                    rm "$macos_dir/Emacs" "$macos_dir/.Emacs-wrapped"
                    cp ${emacsGuiWrapper} "$macos_dir/.Emacs-wrapped"
                    chmod 0555 "$macos_dir/.Emacs-wrapped"
                    makeBinaryWrapper "$macos_dir/.Emacs-wrapped" "$macos_dir/Emacs" --inherit-argv0
        '';
      }
    )

    # Runtime tools (LSPs, formatters, etc.)
    nixfmt
    cmake
    ccls
    coreutils-prefixed # gls for dired on macOS
    nodejs
    clang-tools
    fontconfig # fc-list for Doom's font checks
    graphviz
    black
    shellcheck
    shfmt
    nil # nix LSP
    js-beautify
    stylelint
    pandoc # markdown preview/export
    pyright
    python3Packages.pygments
    # Use project dev shells for cargo/rustc and full TeX Live.
    rust-analyzer
    texlab
    sqlite # org-roam
    zstd # undo-fu-session compression
    imagemagick
    (ripgrep.override { withPCRE2 = true; })
  ];
}
