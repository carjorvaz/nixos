args@{
  self,
  config,
  lib,
  pkgs,
  inputs,
  options,
  ...
}:

let
  isUnstableChannel = args.isUnstableChannel or false;
  bootstrapPassword = config.cjv.bootstrap.initialHashedPassword;
  loginPasswordFile = config.age.secrets.cjvHashedPassword.path;
  hasCoredumpSettings = options.systemd.coredump ? settings;
  hasJournaldSettings = options.services.journald ? settings;
  hasManCacheEnable = lib.versionAtLeast lib.version "26.05pre";

  allowedUnfree = [
    "claude-code"
    # CUDA toolkit/runtime pieces for Beellama, NInfer and the Turing vLLM port.
    # FlashInfer's JIT also includes cuRAND headers.
    # All unfree under the same NVIDIA EULA.
    "cuda_cccl"
    "cuda_cudart"
    "cuda_nvcc"
    "cuda_nvtx"
    "discord"
    "discord-unwrapped"
    "ib-tws"
    "ib-tws-unwrapped"
    "libcublas"
    "libcurand"
    "libnvjitlink"
    "libnvvm"
    "nvidia-kernel-modules"
    # NVIDIA 610.43.03 firmware images fetched at build time for the volatile
    # TU102 tensor-core unlock (pkgs/turing-unlock; never committed).
    "turing-unlock-firmware"
    "nvidia-persistenced"
    "nvidia-settings"
    "nvidia-x11"
    "open-webui"
  ];

  # Automatically import all .nix files from modules/nixos
  nixosModules =
    let
      moduleDir = "${self}/modules/nixos";
      moduleFiles = builtins.readDir moduleDir;
      nixFiles = lib.filterAttrs (name: type: type == "regular" && lib.hasSuffix ".nix" name) moduleFiles;
    in
    lib.mapAttrsToList (name: _: "${moduleDir}/${name}") nixFiles;
in
{
  imports = [
    "${self}/profiles/nixos/shell/fish.nix"
    "${self}/profiles/nixos/locale.nix"
  ]
  ++ nixosModules;

  boot = {
    kernel.sysctl = {
      # -- Network: TCP congestion control --
      # BBR significantly increases throughput and reduces latency.
      "net.core.default_qdisc" = "fq";
      "net.ipv4.tcp_congestion_control" = "bbr";

      # -- Network: TCP tuning --
      "net.ipv4.tcp_mtu_probing" = 1;
      "net.ipv4.tcp_fastopen" = 3;
      "net.ipv4.tcp_slow_start_after_idle" = 0;
      "net.ipv4.tcp_tw_reuse" = 1;
      "net.ipv4.tcp_fin_timeout" = 10;
      "net.ipv4.tcp_max_syn_backlog" = 8192;
      "net.ipv4.tcp_keepalive_time" = 60;
      "net.ipv4.tcp_keepalive_intvl" = 10;
      "net.ipv4.tcp_keepalive_probes" = 6;

      # -- Network: buffer sizes (tuned for 10Gbps) --
      "net.core.somaxconn" = 8192;
      "net.core.netdev_max_backlog" = 65536;
      "net.core.netdev_budget" = 600;
      "net.core.netdev_budget_usecs" = 20000;
      "net.core.rmem_default" = 1048576;
      "net.core.rmem_max" = 67108864;
      "net.core.wmem_default" = 1048576;
      "net.core.wmem_max" = 67108864;
      "net.core.optmem_max" = 65536;
      "net.ipv4.tcp_rmem" = "4096 1048576 67108864";
      "net.ipv4.tcp_wmem" = "4096 65536 67108864";
      "net.ipv4.udp_rmem_min" = 8192;
      "net.ipv4.udp_wmem_min" = 8192;
      "net.ipv4.ip_local_port_range" = "1024 65535";

      # -- VM: dirty page writeback --
      "vm.dirty_bytes" = 268435456;
      "vm.dirty_background_bytes" = 67108864;
      "vm.dirty_writeback_centisecs" = 1500;

      # -- VM: memory management --
      "vm.max_map_count" = 2147483642;
      "vm.compaction_proactiveness" = 0;
      "vm.min_free_kbytes" = 65536;

      # -- Kernel --
      "kernel.nmi_watchdog" = 0;
      "kernel.printk" = "3 3 3 3";
      "kernel.kptr_restrict" = 2;

      # -- Filesystem limits --
      "fs.inotify.max_user_watches" = 524288;
      "fs.inotify.max_user_instances" = 524288;
      "fs.file-max" = 2097152;
    };

    kernelParams = [
      "rcutree.enable_rcu_lazy=1"
      "transparent_hugepage=madvise"
      "zswap.enabled=0"
    ];

    tmp.cleanOnBoot = lib.mkDefault true;
  };

  environment = {
    localBinInPath = true;

    systemPackages = with pkgs; [
      inputs.agenix.packages."${pkgs.stdenv.hostPlatform.system}".default
      bubblewrap
      fd
      file
      delta
      gh
      git
      jq
      pv
      ripgrep
      socat
      trash-cli
      tree
      unzip
      wget
      zip
    ];

    etc = {
      "channels/nixpkgs".source = inputs.nixpkgs.outPath;

      # Fix /dev/zfs permissions after boot.
      "tmpfiles.d/zfs.conf".text = ''
        z /dev/zfs 0666 - - -
      '';

      # Keep user services from stretching logout/shutdown to systemd's
      # upstream 90-second default. NixOS' `systemd.user.settings` option is
      # not available on every channel this repo evaluates, so write the
      # systemd-user.conf drop-in directly.
      "systemd/user.conf.d/50-timeouts.conf".text = ''
        [Manager]
        DefaultTimeoutStartSec=15s
        DefaultTimeoutStopSec=10s
      '';
    };
  };

  nix = {
    channel.enable = lib.mkDefault false;

    gc = {
      automatic = lib.mkDefault true;
      randomizedDelaySec = "14m";
      options = "--delete-older-than 30d";
    };

    settings = {
      auto-optimise-store = true;
      experimental-features = [
        "nix-command"
        "flakes"
      ];

      # cache.garnix.io was dropped 2026-10: garnix retired the cache, the
      # hostname no longer resolves, and every nix invocation paid its retries.
      # attic.xuyh0120.win/lantian migrated to cache.lantian.pub/lantian with a
      # rotated key (xddxdd/nix-cachyos-kernel#110).
      substituters = [
        "https://cache.lantian.pub/lantian"
        "https://cache.numtide.com"
        "https://lanzaboote.cachix.org"
      ];
      trusted-public-keys = [
        "lantian:WVGO7vsRMSEN+h7Lp7kv6SAmrkEXgUGbbXm7jMDjBuQ="
        "niks3.numtide.com-1:DTx8wZduET09hRmMtKdQDxNNthLQETkc/yaX7M4qK0g="
        "lanzaboote.cachix.org-1:Nt9//zGmqkg1k5iu+B3bkj3OmHPC30CL3ENQBOH9aVM="
      ];

      connect-timeout = 5;
      fallback = true;
      log-lines = 25;
      min-free = lib.mkDefault (512 * 1024 * 1024);
      max-free = lib.mkDefault (3000 * 1024 * 1024);
      builders-use-substitutes = true;
      trusted-users = [ "@wheel" ];
    };

    registry = lib.mkDefault {
      nixpkgs.flake = inputs.nixpkgs;
      unstable.flake = inputs.nixpkgs-unstable;
    };

    nixPath = [
      "nixpkgs=${inputs.nixpkgs.outPath}"
      "unstable=${inputs.nixpkgs-unstable.outPath}"
    ];

    daemonCPUSchedPolicy = "idle";
    daemonIOSchedClass = "idle";
    daemonIOSchedPriority = 7;
  };

  nixpkgs = {
    config.allowUnfreePredicate = pkg: builtins.elem (lib.getName pkg) allowedUnfree;

    overlays = [
      (_final: prev: {
        # Hosts already evaluated from nixpkgs-unstable (e.g. trajanus) reuse
        # `prev` directly instead of instantiating a second full nixpkgs-unstable
        # fixpoint; using `prev` (not `final`) avoids self-referential recursion.
        unstable =
          if isUnstableChannel then
            prev
          else
            import inputs.nixpkgs-unstable {
              system = prev.stdenv.hostPlatform.system;
              config.allowUnfreePredicate = pkg: builtins.elem (lib.getName pkg) allowedUnfree;
            };
      })
    ];
  };

  programs = {
    htop.enable = true;

    neovim = {
      enable = true;
      viAlias = true;
      vimAlias = true;
      defaultEditor = lib.mkDefault true;
    };

    tmux.enable = true;

    # Pre-populate known hosts for common forges (avoids TOFU).
    ssh.knownHosts = {
      "github.com".publicKey =
        "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl";
      "gitlab.com".publicKey =
        "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIAfuCHKVTjquxvt6CM6tdG4SLp1Btn/nOeHHE5UOzRdf";
    };
  };

  hardware.enableRedistributableFirmware = true;

  services = {
    fwupd.enable = true;
    irqbalance.enable = true;

    udev.extraRules = ''
      ACTION=="add|change", KERNEL=="nvme[0-9]*", ATTR{queue/scheduler}="none"
      ACTION=="add|change", KERNEL=="sd[a-z]*|mmcblk[0-9]*", ATTR{queue/rotational}=="0", ATTR{queue/scheduler}="mq-deadline"
      ACTION=="add|change", KERNEL=="sd[a-z]*", ATTR{queue/rotational}=="1", ATTR{queue/scheduler}="bfq"
    '';

    udev.packages = [
      (pkgs.writeTextFile {
        name = "ethtool-ring-buffer-udev";
        destination = "/etc/udev/rules.d/60-net-ring-buffer.rules";
        text = ''
          ACTION=="add", SUBSYSTEM=="net", KERNEL=="eth*|en*", RUN+="${pkgs.ethtool}/bin/ethtool -G $name rx 4096 tx 4096"
        '';
      })
    ];

    journald =
      lib.optionalAttrs hasJournaldSettings {
        settings.Journal = {
          SystemMaxUse = "50M";
          RuntimeMaxUse = "10M";
        };
      }
      // lib.optionalAttrs (!hasJournaldSettings) {
        extraConfig = ''
          SystemMaxUse=50M
          RuntimeMaxUse=10M
        '';
      };
  };

  users = {
    mutableUsers = lib.mkDefault false;

    users.root = lib.mkMerge [
      (lib.mkIf (bootstrapPassword == null) {
        hashedPasswordFile = lib.mkDefault loginPasswordFile;
      })
      (lib.mkIf (bootstrapPassword != null) {
        initialHashedPassword = lib.mkDefault bootstrapPassword;
      })
    ];
  };

  age.secrets.cjvHashedPassword.file = "${self}/secrets/cjvHashedPassword.age";

  security.sudo = {
    execWheelOnly = true;
    extraConfig = ''
      Defaults lecture = never
    '';
  };

  assertions = [
    {
      assertion = !config.users.mutableUsers;
      message = "profiles/nixos/base.nix requires users.mutableUsers = false.";
    }
    {
      assertion = config.security.sudo.execWheelOnly;
      message = "profiles/nixos/base.nix requires security.sudo.execWheelOnly = true.";
    }
    {
      assertion = !config.systemd.enableEmergencyMode;
      message = "profiles/nixos/base.nix requires systemd.enableEmergencyMode = false.";
    }
    {
      assertion = (config.boot.kernel.sysctl."kernel.kptr_restrict" or 0) == 2;
      message = "profiles/nixos/base.nix requires boot.kernel.sysctl.\"kernel.kptr_restrict\" = 2.";
    }
    {
      assertion =
        !(builtins.any (lib.hasInfix "cache.garnix.io") (config.nix.settings.substituters or [ ]));
      message = "profiles/nixos/base.nix forbids retired cache.garnix.io in nix.settings.substituters.";
    }
    {
      assertion =
        !(builtins.any (lib.hasInfix "attic.xuyh0120.win") (config.nix.settings.substituters or [ ]));
      message = "profiles/nixos/base.nix forbids retired attic.xuyh0120.win in nix.settings.substituters (migrated to cache.lantian.pub).";
    }
  ];

  # Refuse to activate a closure on a machine whose running hostname does not
  # match `networking.hostName`: `nixos-rebuild --target-host root@host` with
  # the wrong `--flake .#host` would otherwise install another host's
  # configuration without a warning. Skips installs (no /run/booted-system or
  # the nixos-installer hostname) and accepts EXPECTED_HOSTNAME for automation.
  # Adapted from numtide/srvos nixos/common/detect-hostname-change.nix.
  system.preSwitchChecks.detectHostnameChange = ''
    detectHostnameChange() {
      local actual
      actual="$(< /proc/sys/kernel/hostname)"

      if [[ ! -e /run/booted-system || "$actual" == "nixos-installer" ]]; then
        return
      fi

      desired="${config.networking.hostName}"

      if [[ "$actual" == "$desired" ]]; then
        return
      fi

      if [[ "''${EXPECTED_HOSTNAME:-}" == "$desired" ]]; then
        return
      fi

      log() {
        echo "$*" >&2
      }

      log "WARNING: machine hostname change detected from '$actual' to '$desired'"
      log
      log "Are you deploying on the right host?"
      log
      log "Type YES to continue:"
      read -r reply
      if [[ $reply != YES ]]; then
        echo "aborting"
        exit 1
      fi
    }
    detectHostnameChange
  '';

  # Show package changes between the running and incoming system before
  # switching. dix reads the Nix database directly; nvd would pull a Python
  # closure, while dix is a cached 2.2 MB binary (glibc/gcc-lib refs only).
  # Adapted from numtide/srvos (shared/common/update-diff.nix).
  system.preSwitchChecks.update-diff = ''
    incoming="''${1-}"
    if [[ -e /run/current-system && -n "$incoming" ]]; then
      echo "--- diff to current-system"
      ${lib.getExe pkgs.dix} --force-correctness /run/current-system "$incoming" || true
      echo "---"
    fi
  '';

  # Following section copied from: https://github.com/numtide/srvos/
  systemd = {
    oomd.enable = false;
    enableEmergencyMode = false;

    settings.Manager = {
      RuntimeWatchdogSec = "20s";
      RebootWatchdogSec = "30s";
      DefaultTimeoutStartSec = "15s";
      DefaultTimeoutStopSec = "15s";
      DefaultLimitNOFILE = "524288:524288";
    };

    coredump =
      lib.optionalAttrs hasCoredumpSettings {
        settings.Coredump = {
          Storage = "none";
          ProcessSizeMax = "0";
        };
      }
      // lib.optionalAttrs (!hasCoredumpSettings) {
        extraConfig = ''
          Storage=none
          ProcessSizeMax=0
        '';
      };

    # THP defrag: allow synchronous compaction for madvise requests so apps
    # that opt in reliably get huge pages.
    tmpfiles.rules = [
      # DynamicUser services create StateDirectory entries under this path.
      "z /var/lib/private 0700 root root -"
      "w! /sys/kernel/mm/transparent_hugepage/defrag - - - - defer+madvise"
    ];

    services.nix-daemon.serviceConfig.OOMScoreAdjust = lib.mkDefault 250;

    services.nix-gc.serviceConfig = {
      CPUSchedulingPolicy = "batch";
      IOSchedulingClass = "idle";
      IOSchedulingPriority = 7;
    };
  };
}
// lib.optionalAttrs hasManCacheEnable {
  documentation.man.cache.enable = true;
}
// lib.optionalAttrs (!hasManCacheEnable) {
  documentation.man.generateCaches = true;
}
