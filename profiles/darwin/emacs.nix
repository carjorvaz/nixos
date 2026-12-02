{ pkgs, ... }:

let
  emacsLiquidGlassIcon = pkgs.fetchurl {
    url = "https://raw.githubusercontent.com/leaferiksen/emacs-liquid-glass-icon/1d2cba63900f1e9d67914774c38d74b19601b630/Resources/Emacs.icns";
    sha256 = "1saxgm6rxl0q4mp6gchwwj9gcgicr60bj4gx2jlwaipfa7kfgv9p";
  };

  emacsLiquidGlassAssets = pkgs.fetchurl {
    url = "https://raw.githubusercontent.com/leaferiksen/emacs-liquid-glass-icon/1d2cba63900f1e9d67914774c38d74b19601b630/Resources/Assets.car";
    sha256 = "08bzygf6ihsglj81x9g143ccwyv68n1p9ss4pjmlsaagji3jzlqd";
  };

  emacsSystemAppearancePatch = pkgs.fetchurl {
    url = "https://raw.githubusercontent.com/d12frosted/homebrew-emacs-plus/76117b7139803c48fc9b35f0402f60b7917b0250/patches/emacs-31/system-appearance.patch";
    sha256 = "53283503db5ed2887e9d733baaaf80f2c810e668e782e988bda5855a0b1ebeb4";
  };
in
{
  environment.systemPackages = with pkgs; [
    # Emacs - https://github.com/leaferiksen/emacs-liquid-glass-icon
    (
      let
        # Apply emacs-plus's system-appearance patch so upstream Emacs (NS/Cocoa
        # port) exposes ns-system-appearance-change-functions for auto-dark
        # without polling.
        emacsPackage = emacs.overrideAttrs (old: {
          patches = (old.patches or [ ]) ++ [ emacsSystemAppearancePatch ];
        });
        myEmacs = (emacsPackagesFor emacsPackage).emacsWithPackages (epkgs: [
          epkgs.vterm
          epkgs.pdf-tools
          epkgs.org-roam
          epkgs.treesit-grammars.with-all-grammars
        ]);
      in
      pkgs.symlinkJoin {
        name = "emacs-liquid-glass";
        paths = [ myEmacs ];
        postBuild = ''
                    plist="$out/Applications/Emacs.app/Contents/Info.plist"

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
