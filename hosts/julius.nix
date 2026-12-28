{
  self,
  config,
  lib,
  pkgs,
  modulesPath,
  ...
}:

let
  networkInterface = "enp0s31f6";

  # Preserve a ~10% main-battery reserve during long blackouts so a dead CMOS
  # coin cell cannot lose RTC and halt the ThinkPad at BIOS error 0271 on AC
  # return.
  batteryReserveCheck = pkgs.writeShellApplication {
    name = "julius-battery-reserve";
    runtimeInputs = [
      pkgs.coreutils
      pkgs.systemd
    ];
    text = ''
      bat="/sys/class/power_supply/BAT0"
      [ -r "$bat/status" ] && [ -r "$bat/capacity" ] || exit 0
      status="$(cat "$bat/status")"
      capacity="$(cat "$bat/capacity")"
      if [ "$status" = "Discharging" ] && [ "$capacity" -le 10 ]; then
        echo "BAT0 discharging at ''${capacity}% (<=10% reserve); powering off cleanly to protect RTC/CMOS"
        exec systemctl poweroff
      fi
    '';
  };
in
{
  imports = [
    (modulesPath + "/installer/scan/not-detected.nix")
    "${self}/profiles/nixos/base.nix"
    "${self}/profiles/nixos/server.nix"
    "${self}/profiles/nixos/bootloader/systemd-boot.nix"
    "${self}/profiles/nixos/lanzaboote.nix"
    "${self}/profiles/nixos/cpu/intel.nix"
    "${self}/profiles/nixos/gpu/intel.nix"
    "${self}/profiles/nixos/dns/blocky-doq.nix"
    "${self}/profiles/nixos/laptopServer.nix"
    "${self}/profiles/nixos/ssh.nix"
    "${self}/profiles/nixos/tailscale.nix" # STATE: sudo tailscale up; disable key expiry
    "${self}/profiles/nixos/zfs/common.nix"
    "${self}/profiles/nixos/zramSwap.nix"

    "${self}/profiles/nixos/acme/dns-vaz-ovh.nix"
    "${self}/profiles/nixos/frigate.nix"
    "${self}/profiles/nixos/nginx/common.nix"
  ];

  boot = {
    # The 500 MiB ESP cannot retain eight generations with signed UKIs.
    lanzaboote.configurationLimit = 3;

    initrd = {
      availableKernelModules = [
        "xhci_pci"
        "nvme"
        "usbhid"
        "usb_storage"
        "sd_mod"
      ];

      network.flushBeforeStage2 = true;

      # Do not block local keyboard unlock when Ethernet is unplugged.
      systemd.network.wait-online.enable = false;
    };

    kernelParams = [
      "zfs.zfs_arc_max=2147483648"
      # Batch 3x more NVR segments and SQLite WAL commits per TXG to cut QLC
      # metadata write amplification (safe with the laptop battery as UPS).
      "zfs.zfs_txg_timeout=15"
      "consoleblank=60"
      "console=ttyS0,115200n8"
      "console=tty0"
    ];
  };

  # Avoid continuous per-TXG discards on the 2 TB Intel 660p QLC NVMe; weekly
  # zpool-trim.timer from profiles/nixos/zfs/common.nix trims in one batch.
  disko.devices.zpool.zroot = {
    options.autotrim = lib.mkForce "off";

    # Store Frigate's H.264 recordings on a dedicated dataset mounted directly
    # over the impermanence bind mount (legacy ZFS mountpoint so systemd orders
    # it after /var/lib/frigate instead of zfs-mount.service racing before
    # impermanence). LZ4 early-aborts interior H.264 blocks while stripping
    # trailing zeros from the final partial 1M block of each 10s MP4 (~12% less
    # quota use and QLC NAND writes). Quota keeps the pool below the ~80% QLC
    # SLC-cache cliff with ~850 GiB left for offsite backups.
    datasets."safe/frigate" = {
      type = "zfs_fs";
      mountpoint = "/var/lib/frigate/recordings";
      options = {
        mountpoint = "legacy";
        atime = "off";
        compression = "lz4";
        primarycache = "metadata";
        quota = "600G";
        recordsize = "1M";
      };
    };
  };

  age.secrets.juliusInitrdHostKey = {
    file = ../secrets/juliusInitrdHostKey.age;
    path = "/etc/initrd-hostkey";
    symlink = false;
    mode = "0400";
  };

  cjv = {
    # Initrd SSH remote unlock for the encrypted zroot pool. From Lisbon, jump
    # through baracal-gw (100.104.69.120, LAN 192.168.1.254):
    #   ssh -J root@100.104.69.120 -p 2222 root@192.168.1.1
    zfsRemoteUnlock = {
      enable = true;
      port = 2222;
      authorizedKeys = config.users.users.root.openssh.authorizedKeys.keys;
      hostKeyFile = "/etc/initrd-hostkey";
      driver = "e1000e";
      static = {
        enable = true;
        inherit ((builtins.head config.networking.interfaces.${networkInterface}.ipv4.addresses)) address;
        gateway = config.networking.defaultGateway.address;
        netmask = "255.255.255.0";
        interface = networkInterface;
      };
    };

    zfs = {
      poolProperties.zroot.autotrim = "off";

      datasetProperties = {
        "zroot/safe/persist" = {
          atime = "off";
        };
        "zroot/safe/frigate" = {
          atime = "off";
          compression = "lz4";
          primarycache = "metadata";
          quota = "600G";
          recordsize = "1M";
        };
        "zroot/local/nix" = {
          atime = "off";
          compression = "lz4";
        };
      };
    };
  };

  # zram is the only swap device; oomd kills the pressure source before the
  # kernel spins in reclaim. Frigate is the intended victim (recordings resume);
  # the gateway/DNS/mesh units must survive.
  systemd = {
    tmpfiles.rules = [
      "w /sys/module/zfs/parameters/zfs_txg_timeout - - - - 15"
    ];

    oomd = {
      enable = lib.mkForce true;
      enableSystemSlice = true;
    };

    services = {
      blocky.serviceConfig.ManagedOOMPreference = "avoid";
      tailscaled.serviceConfig.ManagedOOMPreference = "avoid";
      nginx.serviceConfig.ManagedOOMPreference = "avoid";
      sshd.serviceConfig.ManagedOOMPreference = "avoid";

      julius-battery-reserve = {
        description = "Power off cleanly at <=10% battery to preserve RTC/CMOS reserve";
        serviceConfig = {
          Type = "oneshot";
          ExecStart = "${batteryReserveCheck}/bin/julius-battery-reserve";
        };
      };
    };

    timers.julius-battery-reserve = {
      description = "Periodic low-battery reserve check";
      wantedBy = [ "timers.target" ];
      timerConfig = {
        OnBootSec = "2min";
        OnUnitActiveSec = "2min";
        AccuracySec = "15s";
      };
    };
  };

  services = {
    thermald.enable = true;
    # laptopServer.nix enables TLP, whose default WOL_DISABLE="Y" would cancel
    # wakeOnLan.enable on enp0s31f6; keep WoL enabled for remote recovery.
    # Also disable unused radios and turbo boost on this 24/7 wired NVR.
    tlp.settings = {
      WOL_DISABLE = "N";
      CPU_ENERGY_PERF_POLICY_ON_AC = "balance_power";
      CPU_BOOST_ON_AC = 0;
      DEVICES_TO_DISABLE_ON_STARTUP = "bluetooth wifi wwan";
      PCIE_ASPM_ON_AC = "powersave";
      RUNTIME_PM_ON_AC = "auto";
      USB_AUTOSUSPEND = 1;
    };
  };

  networking = {
    hostName = "julius";
    hostId = "236fb370";

    interfaces.${networkInterface} = {
      useDHCP = false;
      wakeOnLan.enable = true; # Requires enabling WoL in BIOS

      ipv4.addresses = [
        {
          address = "192.168.1.1";
          prefixLength = 24;
        }
      ];
    };

    # networkd requires the default gateway to name its interface.
    defaultGateway = {
      address = "192.168.1.254";
      interface = networkInterface;
    };
  };

  nixpkgs.hostPlatform = lib.mkDefault "x86_64-linux";

  system.stateVersion = "25.05";
}
