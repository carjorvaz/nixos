{
  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixos-26.05";
    nixpkgs-unstable.url = "github:nixos/nixpkgs/nixos-unstable";
    nixpkgs-darwin.url = "github:NixOS/nixpkgs/nixpkgs-unstable";

    nixpkgs-mobile = {
      url = "https://releases.nixos.org/nixos/unstable/nixos-26.05pre940249.00c21e4c93d9/nixexprs.tar.xz";
      flake = false;
    };

    mobile-nixos = {
      url = "github:mwlaboratories/mobile-nixos/sdm845-bleeding-edge";
      flake = false;
    };

    nix-darwin.url = "github:LnL7/nix-darwin/master";
    nix-darwin.inputs.nixpkgs.follows = "nixpkgs-darwin";

    nix-flatpak.url = "github:gmodena/nix-flatpak/?ref=latest";

    nix-index-database.url = "github:nix-community/nix-index-database";
    nix-index-database.inputs.nixpkgs.follows = "nixpkgs";

    nixos-hardware.url = "github:NixOS/nixos-hardware/master";
    nixos-hardware.inputs.nixpkgs.follows = "nixpkgs-unstable";

    agenix.url = "github:ryantm/agenix";
    agenix.inputs.nixpkgs.follows = "nixpkgs";

    # Keep nixpkgs unfollowed to preserve lantian binary cache hits.
    nix-cachyos-kernel = {
      url = "github:xddxdd/nix-cachyos-kernel/release";
      inputs.flake-compat.follows = "simple-nixos-mailserver/flake-compat";
      inputs.flake-parts.follows = "llm-agents/flake-parts";
    };

    disko.url = "github:nix-community/disko";
    disko.inputs.nixpkgs.follows = "nixpkgs";

    lanzaboote = {
      url = "github:nix-community/lanzaboote/v1.1.0";
      inputs.nixpkgs.follows = "nixpkgs";
      # Upstream lanzaboote does not bind pre-commit in flake outputs.
      inputs.pre-commit.follows = "";
    };

    firefox-addons.url = "gitlab:rycee/nur-expressions?dir=pkgs/firefox-addons";
    firefox-addons.inputs.nixpkgs.follows = "nixpkgs";

    home-manager.url = "github:nix-community/home-manager";
    home-manager.inputs.nixpkgs.follows = "nixpkgs-unstable";

    home-manager-darwin.url = "github:nix-community/home-manager";
    home-manager-darwin.inputs.nixpkgs.follows = "nixpkgs-darwin";

    impermanence = {
      url = "github:nix-community/impermanence";
      inputs.nixpkgs.follows = "nixpkgs";
      inputs.home-manager.follows = "home-manager";
    };

    niri = {
      url = "github:sodiboo/niri-flake";
      inputs.nixpkgs.follows = "nixpkgs-unstable";
      inputs.nixpkgs-stable.follows = "nixpkgs";
    };

    simple-nixos-mailserver.url = "gitlab:simple-nixos-mailserver/nixos-mailserver/nixos-26.05";
    simple-nixos-mailserver.inputs.nixpkgs.follows = "nixpkgs";

    olx-scraper.url = "github:carjorvaz/olx-scraper-rs";
    olx-scraper.inputs.nixpkgs.follows = "nixpkgs-unstable";

    strava-trophy-rs = {
      url = "git+ssh://git@github.com/carjorvaz/strava-trophy-rs.git?ref=refs/heads/main";
      inputs.nixpkgs.follows = "nixpkgs-unstable";
      inputs.flake-utils.follows = "ott-rs/flake-utils";
    };

    # Pin the nixpkgs rev qualified against ott-rs' FFmpeg field-duration patch;
    # following host nixpkgs pulls a newer FFmpeg that rejects the patch.
    ott-rs = {
      url = "git+ssh://git@github.com/carjorvaz/ott-rs.git?ref=refs/heads/master";
      inputs.nixpkgs.url = "github:NixOS/nixpkgs/567a49d1913ce81ac6e9582e3553dd90a955875f";
      inputs.flake-utils.inputs.systems.follows = "llm-agents/systems";
    };

    rustab.url = "github:carjorvaz/rustab";
    rustab.inputs.nixpkgs.follows = "nixpkgs-unstable";

    telegram-mirror-rs = {
      url = "git+ssh://git@github.com/carjorvaz/telegram-mirror-rs.git";
      inputs.nixpkgs.follows = "nixpkgs";
      inputs.flake-utils.follows = "ott-rs/flake-utils";
    };

    llm-agents.url = "github:numtide/llm-agents.nix";

    tuxedo-nixos = {
      url = "github:sund3RRR/tuxedo-nixos";
      inputs.nixpkgs.follows = "nixpkgs-unstable";
      inputs.flake-compat.follows = "simple-nixos-mailserver/flake-compat";
    };
  };

  outputs =
    { self, ... }@inputs:
    let
      # Skip data-only pkgs/ subdirs lacking default.nix (e.g. kernel-patches).
      pkgsDir = ./pkgs;
      packageEntries =
        let
          isPackage =
            name: type:
            (type == "directory" && builtins.pathExists (pkgsDir + "/${name}/default.nix"))
            || (type == "regular" && inputs.nixpkgs.lib.hasSuffix ".nix" name);
        in
        inputs.nixpkgs.lib.filterAttrs isPackage (builtins.readDir pkgsDir);

      mkLocalPackages =
        pkgs:
        inputs.nixpkgs.lib.mapAttrs' (
          name: _:
          let
            packagePath = pkgsDir + "/${name}";
            packageFunction = import packagePath;
            extraArgs =
              if builtins.hasAttr "inputs" (builtins.functionArgs packageFunction) then
                { inherit inputs; }
              else
                { };
          in
          {
            name = inputs.nixpkgs.lib.removeSuffix ".nix" name;
            value = pkgs.callPackage packagePath extraArgs;
          }
        ) packageEntries;

      availableLocalPackages =
        pkgs:
        inputs.nixpkgs.lib.filterAttrs (
          _: pkg: inputs.nixpkgs.lib.meta.availableOn pkgs.stdenv.hostPlatform pkg
        ) (mkLocalPackages pkgs);

      localPackagesNixpkgs =
        system:
        if inputs.nixpkgs.lib.hasSuffix "darwin" system then inputs.nixpkgs-darwin else inputs.nixpkgs;

      localPackagesOverlay = final: _: mkLocalPackages final;

      # Allow the unfree runtimes required by exposed local packages, without
      # broadening host-level package policy.
      localPackagesNixpkgsConfig = {
        allowUnfreePredicate =
          pkg:
          builtins.elem (inputs.nixpkgs.lib.getName pkg) [
            "cloakbrowser"
            "cloakbrowser-chromium"
            "cuda_cccl"
            "cuda_cudart"
            "cuda_nvcc"
            "cuda_nvtx"
            "discord"
            "libcublas"
            "libcurand"
            "libnvjitlink"
            "libnvvm"
            "nvidia-x11"
          ];
      };

      baseModules = [
        inputs.agenix.nixosModules.default
        inputs.disko.nixosModules.disko
        inputs.lanzaboote.nixosModules.lanzaboote
        inputs.impermanence.nixosModule
        {
          nixpkgs.overlays = [
            localPackagesOverlay
          ];
          programs = {
            command-not-found.enable = false;
          };
          system.configurationRevision = self.rev or self.dirtyRev or null;
        }
      ];

      desktopModules = [
        inputs.niri.nixosModules.niri
        inputs.nix-flatpak.nixosModules.nix-flatpak
        inputs.home-manager.nixosModules.home-manager
        {
          nixpkgs.overlays = [
            inputs.llm-agents.overlays.shared-nixpkgs
          ];
          home-manager = {
            useGlobalPkgs = true;
            useUserPackages = true;
            extraSpecialArgs = { inherit inputs; };
          };
        }
      ];

      impermanenceBaseModule = ./profiles/nixos/impermanence/base.nix;
      impermanenceLoginRecordsModule = ./profiles/nixos/impermanence/login-records.nix;
      zfsBootRollbackModule = ./profiles/nixos/impermanence/rollback-zfs-boot.nix;
      zfsShutdownRollbackModule = ./profiles/nixos/impermanence/rollback-zfs-shutdown.nix;

      mkPhoneputer =
        buildPlatform:
        import "${inputs.nixpkgs-mobile}/nixos/lib/eval-config.nix" {
          system = "aarch64-linux";
          specialArgs = { inherit inputs self; };
          modules = [
            { nixpkgs = { inherit buildPlatform; }; }
            inputs.agenix.nixosModules.default
            (import "${inputs.mobile-nixos}/lib/configuration.nix" {
              device = "oneplus-enchilada";
            })
            ./hosts/phoneputer.nix
          ];
        };
    in
    {
      nixosConfigurations = {
        hadrianus = inputs.nixpkgs.lib.nixosSystem {
          system = "x86_64-linux";
          specialArgs = { inherit inputs self; };
          modules = baseModules ++ [
            ./hosts/hadrianus.nix
            ./disko/base.nix
            ./disko/encryption.nix
            impermanenceBaseModule
            impermanenceLoginRecordsModule
            zfsBootRollbackModule
            { cjv.impermanence.zfsBootRollback.rootDataset = "zroot/local/root"; }
            { _module.args.disks = [ "/dev/sda" ]; }
          ];
        };

        pius = inputs.nixpkgs.lib.nixosSystem {
          system = "x86_64-linux";
          specialArgs = { inherit inputs self; };
          modules = baseModules ++ [
            inputs.ott-rs.nixosModules.ott-rs
            inputs.strava-trophy-rs.nixosModules.terreno
            inputs.olx-scraper.nixosModules.default
            inputs.telegram-mirror-rs.nixosModules.default
            ./hosts/pius.nix
            ./disko/pius.nix
            impermanenceBaseModule
            zfsBootRollbackModule
            {
              _module.args.disks = [
                "/dev/nvme0n1"
                "/dev/sda"
                "/dev/sdb"
              ];
            }
          ];
        };

        pius-unlock-bridge = inputs.nixpkgs.lib.nixosSystem {
          # Build the Pi 1 image from trajanus instead of trying to bootstrap
          # the whole ARMv6 system under emulation.
          system = "x86_64-linux";
          specialArgs = { inherit inputs self; };
          modules = [
            {
              nixpkgs = {
                buildPlatform = "x86_64-linux";
                hostPlatform = inputs.nixpkgs.lib.systems.examples.raspberryPi;
              };
            }
            ./hosts/pius-unlock-bridge.nix
          ];
        };

        phoneputer = mkPhoneputer "x86_64-linux";
        phoneputer-native = mkPhoneputer "aarch64-linux";

        julius = inputs.nixpkgs.lib.nixosSystem {
          system = "x86_64-linux";
          specialArgs = { inherit inputs self; };
          modules = baseModules ++ [
            ./hosts/julius.nix
            ./disko/base.nix
            impermanenceBaseModule
            impermanenceLoginRecordsModule
            zfsShutdownRollbackModule
            { _module.args.disks = [ "/dev/nvme0n1" ]; }
          ];
        };

        tiberius = inputs.nixpkgs.lib.nixosSystem {
          system = "x86_64-linux";
          specialArgs = { inherit inputs self; };
          modules = baseModules ++ [
            ./hosts/tiberius.nix
            ./disko/tiberius.nix
            impermanenceBaseModule
            zfsBootRollbackModule
            {
              _module.args.disks = [
                "/dev/sda"
                "/dev/sdb"
              ];
            }
          ];
        };
        trajanus = inputs.nixpkgs-unstable.lib.nixosSystem {
          system = "x86_64-linux";
          specialArgs = {
            inherit inputs self;
            isUnstableChannel = true;
          };
          modules =
            baseModules
            ++ desktopModules
            ++ [
              {
                nixpkgs.overlays = [
                  # `pinned` keeps cachyosKernels on the kernel flake's own nixpkgs — the
                  # revision its Hydra/Attic builds were made against. The default overlay
                  # drifts onto our nixpkgs, which turns cache hits into local kernel
                  # builds. The `release` input only advances to revisions whose CI jobs
                  # succeeded; bumping to master can force local LTO builds.
                  inputs.nix-cachyos-kernel.overlays.pinned
                ];
              }
              inputs.nixos-hardware.nixosModules.tuxedo-infinitybook-pro14-gen9-amd
              inputs.tuxedo-nixos.nixosModules.default
              ./hosts/trajanus.nix
              ./disko/base.nix
              ./disko/desktop.nix
              ./disko/encryption.nix
              impermanenceBaseModule
              impermanenceLoginRecordsModule
              zfsBootRollbackModule
              { cjv.impermanence.zfsBootRollback.rootDataset = "zroot/local/root"; }
              { _module.args.disks = [ "/dev/nvme0n1" ]; }
            ];
        };
      };

      darwinConfigurations.air = inputs.nix-darwin.lib.darwinSystem {
        system = "aarch64-darwin";
        specialArgs = { inherit inputs self; };
        modules = [
          inputs.agenix.darwinModules.default
          inputs.home-manager-darwin.darwinModules.home-manager
          {
            home-manager = {
              useGlobalPkgs = true;
              useUserPackages = true;
              extraSpecialArgs = { inherit inputs; };
            };
            nixpkgs.overlays = [
              localPackagesOverlay
              inputs.llm-agents.overlays.shared-nixpkgs
            ];
          }
          inputs.nix-index-database.darwinModules.nix-index
          { programs.nix-index-database.comma.enable = true; }
          ./hosts/air.nix
        ];
      };

      checks =
        let
          mkRepoHarnessChecks =
            system:
            let
              pkgs = import (localPackagesNixpkgs system) {
                inherit system;
                config = localPackagesNixpkgsConfig;
                overlays = [ localPackagesOverlay ];
              };
            in
            (import ./checks/repository-harness.nix {
              inherit pkgs;
              lib = inputs.nixpkgs.lib;
            })
            // (import ./checks/tiberius-infer.nix {
              inherit pkgs;
              lib = inputs.nixpkgs.lib;
            });
        in
        inputs.nixpkgs.lib.genAttrs [
          "aarch64-darwin"
          "x86_64-darwin"
        ] mkRepoHarnessChecks
        // {
          x86_64-linux =
            let
              system = "x86_64-linux";
              pkgs = import inputs.nixpkgs {
                inherit system;
                config = localPackagesNixpkgsConfig;
                overlays = [ localPackagesOverlay ];
              };
            in
            (import ./checks/repository-harness.nix {
              inherit pkgs;
              lib = inputs.nixpkgs.lib;
            })
            // (import ./checks/firecrawl.nix {
              inherit pkgs;
              lib = inputs.nixpkgs.lib;
            })
            // (import ./checks/fleet-invariants.nix {
              inherit pkgs;
              lib = inputs.nixpkgs.lib;
              hosts = self.nixosConfigurations;
              darwinHosts = self.darwinConfigurations;
            })
            // (import ./checks/hindsight.nix {
              inherit pkgs;
              lib = inputs.nixpkgs.lib;
              pius = self.nixosConfigurations.pius;
            })
            // (import ./checks/modules.nix {
              inherit pkgs;
              lib = inputs.nixpkgs.lib;
              hosts = self.nixosConfigurations;
            })
            // (import ./checks/strata.nix {
              inherit pkgs;
              lib = inputs.nixpkgs.lib;
              tiberius = self.nixosConfigurations.tiberius;
            })
            // (import ./checks/tiberius-infer.nix {
              inherit pkgs;
              lib = inputs.nixpkgs.lib;
              tiberius = self.nixosConfigurations.tiberius;
            })
            // (import ./checks/vm-hadrianus-edge.nix {
              inherit pkgs;
              lib = inputs.nixpkgs.lib;
            })
            // (import ./checks/vm-tiberius-gpu-lanes.nix {
              inherit pkgs;
              lib = inputs.nixpkgs.lib;
            })
            // (import ./checks/vm-openwebui-searx.nix {
              inherit pkgs;
              lib = inputs.nixpkgs.lib;
            })
            // (import ./checks/vm-zfs-backup-e2e.nix {
              inherit pkgs;
              lib = inputs.nixpkgs.lib;
            });
        };

      devShells =
        inputs.nixpkgs.lib.genAttrs
          [
            "aarch64-darwin"
            "x86_64-darwin"
            "x86_64-linux"
          ]
          (
            system:
            let
              pkgs = import (localPackagesNixpkgs system) {
                inherit system;
                config = localPackagesNixpkgsConfig;
                overlays = [ localPackagesOverlay ];
              };
            in
            {
              default = pkgs.mkShellNoCC {
                packages = with pkgs; [
                  deadnix
                  difftastic
                  dix
                  git
                  just
                  jujutsu
                  nil
                  nixfmt
                  python3
                  ruff
                  shellcheck
                  statix
                ];

                shellHook = ''
                  echo "nixos repo shell: run 'just --list' or './scripts/validate'"
                '';
              };
            }
          );

      packages = inputs.nixpkgs.lib.genAttrs inputs.nixpkgs.lib.systems.flakeExposed (
        system:
        let
          pkgs = import (localPackagesNixpkgs system) {
            inherit system;
            config = localPackagesNixpkgsConfig;
          };
        in
        availableLocalPackages pkgs
      );
    };
}
