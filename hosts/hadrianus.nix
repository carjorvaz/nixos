{
  self,
  config,
  lib,
  modulesPath,
  pkgs,
  ...
}:

let
  networkInterface = "ens3";
in
{
  imports = [
    (modulesPath + "/installer/scan/not-detected.nix")
    (modulesPath + "/profiles/qemu-guest.nix")
    "${self}/profiles/nixos/base.nix"
    "${self}/profiles/nixos/server.nix"
    "${self}/profiles/nixos/bootloader/systemd-boot.nix"
    "${self}/profiles/nixos/dns/blocky-doq.nix"
    "${self}/profiles/nixos/zfs/common.nix"
    "${self}/profiles/nixos/zfs/email.nix"
    "${self}/profiles/nixos/zfs/backupSource.nix"
    "${self}/profiles/nixos/zramSwap.nix"

    "${self}/profiles/nixos/acme/dns-vaz-one.nix"
    "${self}/profiles/nixos/fail2ban.nix"
    "${self}/profiles/nixos/mail.nix"
    "${self}/profiles/nixos/nginx/common.nix"
    "${self}/profiles/nixos/nginx/bastion.nix"
    "${self}/profiles/nixos/terreno-bastion.nix"
    "${self}/profiles/nixos/nginx/blog.nix"
    "${self}/profiles/nixos/ssh.nix"
    "${self}/profiles/nixos/umami.nix"

    # STATE: sudo tailscale up; disable key expiry
    "${self}/profiles/nixos/tailscale.nix"
  ];

  boot = {
    initrd.availableKernelModules = [
      "ata_piix"
      "uhci_hcd"
      "virtio_pci"
      "virtio_net"
      "virtio_scsi"
      "sd_mod"
      "sr_mod"
    ];

    # This VM has 2 GB of RAM. The default ARC cap (~60% of RAM) plus the mail,
    # DNS and web stack left no headroom, so the nightly nix-gc store walk
    # pushed the kernel into global OOM kills. Cap ARC at 384 MiB and dirty
    # TXG data at 64 MiB.
    kernelParams = [
      "zfs.zfs_arc_max=402653184"
      "zfs.zfs_dirty_data_max=67108864"
    ];

    # The Redis NixOS module (pulled in for rspamd) sets this to 1, which makes
    # the kernel never refuse an allocation and turns memory pressure into
    # random OOM kills instead of a failing allocation. Use the heuristic.
    kernel.sysctl."vm.overcommit_memory" = lib.mkForce 0;
  };

  systemd = {
    # zram is the only swap device here, and its compressed pool is not
    # charged to any cgroup, so the kernel OOM path is the only failure mode:
    # thin provisioning can keep should_reclaim_retry() spinning instead of
    # killing. oomd turns sustained PSI pressure into a clean kill. base.nix
    # disables it (srvos default), and `enable` alone configures no kill target.
    oomd = {
      enable = lib.mkForce true;
      enableSystemSlice = true;
    };

    # One virtual NIC, always present. Wait for it so blocky does not start
    # before the routes exist (its first upstream probes failed with "network
    # is unreachable"). Ignore tailscale0 so the wait cannot deadlock against
    # tailscaled; any-interface keeps a missing link from holding boot.
    network.wait-online = {
      enable = true;
      anyInterface = true;
      ignoredInterfaces = [ "tailscale0" ];
      timeout = 60;
    };

    # oomd monitors system.slice; keep DNS, the web edge and remote access out
    # of its victim pool. Mail units are marked in profiles/nixos/mail.nix.
    services = {
      blocky = {
        serviceConfig.ManagedOOMPreference = "avoid";
        after = [ "network-online.target" ];
      };
      unbound.serviceConfig.ManagedOOMPreference = "avoid";
      nginx.serviceConfig.ManagedOOMPreference = "avoid";
      tailscaled.serviceConfig.ManagedOOMPreference = "avoid";
      sshd.serviceConfig.ManagedOOMPreference = "avoid";

      # base.nix marks nix-daemon as a preferred OOM victim (+250). On this
      # 2 GB host that made store imports the first casualty; keep it below
      # mail (-800) but not the default victim.
      nix-daemon.serviceConfig.OOMScoreAdjust = lib.mkForce (-200);
    };
  };

  networking = {
    hostName = "hadrianus";
    hostId = "ce9c10db";

    # Static single-NIC Netcup VM; networkd owns the link. wait-online is off so
    # a missing link cannot hold boot for 120s (srvos server default).
    useNetworkd = true;

    interfaces.${networkInterface} = {
      useDHCP = false;

      ipv4.addresses = [
        {
          address = "46.38.242.172";
          prefixLength = 22;
        }
      ];

      ipv6.addresses = [
        {
          address = "2a03:4000:7:68::";
          prefixLength = 64;
        }
      ];
    };

    defaultGateway = {
      address = "46.38.240.1";
      interface = networkInterface;
    };
    defaultGateway6 = {
      address = "fe80::1";
      interface = "ens3";
    };
  };

  # networkd cannot infer an on-link link-local IPv6 gateway; without
  # GatewayOnLink the static fe80::1 default route is not installed.
  systemd.network.networks."40-ens3".routes = lib.mkForce [
    { Gateway = "46.38.240.1"; }
    {
      Gateway = "fe80::1";
      GatewayOnLink = true;
    }
  ];

  age.secrets = {
    # https://nixos.wiki/wiki/Agenix#Using_secrets_in_initrd
    hadrianusInitrdHostKey = {
      file = ../secrets/hadrianusInitrdHostKey.age;
      path = "/etc/initrd-hostkey";
      symlink = false;
    };

    # ZFS backup source configuration
    syncoidSshKey = {
      file = ../secrets/syncoidHadrianusKey.age;
      owner = "syncoid";
      group = "syncoid";
      mode = "0400";
    };
  };

  # STATE: Comment this block when deploying, as agenix won't be able to get the
  # host keys and won't create the boot entry.
  # After deploying, enable again and rebuild.
  # Same steps if adding a new secret: add secret, rebuild with commented block, then rebuild properly with block.
  cjv.zfsRemoteUnlock = {
    enable = true;
    # Prevent the MitM message by using different host keys in the same host.
    port = 2222;
    authorizedKeys = config.users.users.root.openssh.authorizedKeys.keys;

    # https://nixos.wiki/wiki/Agenix#Using_secrets_in_initrd
    hostKeyFile = "/etc/initrd-hostkey";

    driver = "virtio_net";
    static = {
      enable = true;
      # Gets the first IP address from the system network configuration.
      inherit ((builtins.head config.networking.interfaces.${networkInterface}.ipv4.addresses)) address;
      gateway = config.networking.defaultGateway.address;
      # TODO automatically set this according to prefixLength above
      netmask = "255.255.252.0";
      interface = networkInterface;
    };
  };

  cjv.zfs.datasetProperties = {
    "zroot/safe/persist" = {
      atime = "off";
    };
    "zroot/local/nix" = {
      atime = "off";
    };
  };

  services = {
    # Pin PG 17 for Umami (PG 14 reached EOL in Nov 2026).
    postgresql = {
      package = pkgs.postgresql_17;
      settings = {
        wal_init_zero = false;
        wal_recycle = false;
      };
    };

    tailscale.useRoutingFeatures = "both";
    qemuGuest.enable = true;

    # No firmware updates or removable disks on this VM; keep them out of the
    # memory budget and the OOM victim pool.
    fwupd.enable = lib.mkForce false;
    udisks2.enable = lib.mkForce false;

    # ZFS backup source configuration
    zfsBackup.source = {
      enable = true;
      sshKey = config.age.secrets.syncoidSshKey.path;
      targetHosts.pius = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIKAJul712iSthWHXLAgBh38x4lpjXgsTd2KzlP5Jnf55";
      snapshotMode = "existing";
      noStream = false;
      noResume = false;
      interval = "*-*-* *:10:00";
      compress = "none";
      datasets."zroot/safe" = {
        target = "syncoid-hadrianus@pius:zsafe/backups/raw/hadrianus/safe";
        recursive = true;
        sendOptions = "w";
      };
    };
  };

  # Pure QEMU/KVM guest without physical PCI/USB devices needing firmware blobs
  # (fwupd and udisks2 are already disabled).
  hardware.enableRedistributableFirmware = false;

  # Headless 2 GiB VPS built remotely; keep both nixpkgs source trees out of
  # the runtime closure.
  environment.etc."channels/nixpkgs".enable = false;
  nix = {
    registry = lib.mkForce { };
    nixPath = lib.mkForce [ ];
  };

  nixpkgs.hostPlatform = lib.mkDefault "x86_64-linux";

  system = {
    # Deployed remotely; drop nixos-install / nixos-generate-config / nixos-enter.
    disableInstallerTools = true;
    stateVersion = "22.11";
  };
}
