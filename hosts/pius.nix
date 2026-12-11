{
  self,
  config,
  lib,
  pkgs,
  modulesPath,
  ...
}:

let
  waitForTransmissionNetwork = pkgs.writeShellScript "transmission-wait-for-default-route" ''
    hasDefaultRoute() {
      while read -r _interface destination _rest; do
        if [ "$destination" = "00000000" ]; then
          return 0
        fi
      done < /proc/net/route
      return 1
    }

    attempts=0
    until hasDefaultRoute; do
      attempts=$((attempts + 1))
      if [ "$attempts" -ge 120 ]; then
        echo "No IPv4 default route after 120 seconds" >&2
        exit 1
      fi
      ${pkgs.coreutils}/bin/sleep 1
    done
  '';
in
{
  imports = [
    (modulesPath + "/installer/scan/not-detected.nix")
    "${self}/profiles/nixos/base.nix"
    "${self}/profiles/nixos/server.nix"
    "${self}/profiles/nixos/remote-builder.nix"
    "${self}/profiles/nixos/lanzaboote.nix"
    "${self}/profiles/nixos/cpu/intel.nix"
    "${self}/profiles/nixos/gpu/intel.nix"
    "${self}/profiles/nixos/dns/blocky-doq.nix"
    "${self}/profiles/nixos/tailscale.nix" # STATE: sudo tailscale up; disable key expiry; announce exit node
    "${self}/profiles/nixos/zfs/common.nix"
    "${self}/profiles/nixos/zfs/email.nix"
    "${self}/profiles/nixos/zfs/backupTarget.nix"
    "${self}/profiles/nixos/zramSwap.nix"

    "${self}/profiles/nixos/acme/dns-vaz-ovh.nix"
    "${self}/profiles/nixos/audiobookshelf.nix"
    "${self}/profiles/nixos/bazarr.nix"
    "${self}/profiles/nixos/olx-scraper.nix"
    "${self}/profiles/nixos/ott-rs.nix"
    "${self}/profiles/nixos/terreno.nix"
    "${self}/profiles/nixos/telegram-mirror.nix"
    "${self}/profiles/nixos/firecrawl.nix"
    "${self}/profiles/nixos/hindsight.nix"
    "${self}/profiles/nixos/calibre.nix"
    "${self}/profiles/nixos/docker.nix"
    "${self}/profiles/nixos/home-assistant.nix"
    "${self}/profiles/nixos/homer.nix"
    "${self}/profiles/nixos/jellyfin.nix"
    "${self}/profiles/nixos/jellyseerr.nix"
    "${self}/profiles/nixos/lisp-corpus.nix"
    "${self}/profiles/nixos/msmtp.nix"
    "${self}/profiles/nixos/darwin-file-backups.nix"
    "${self}/profiles/nixos/nextcloud.nix"
    "${self}/profiles/nixos/nginx/common.nix"
    "${self}/profiles/nixos/open-webui.nix"
    "${self}/profiles/nixos/prowlarr.nix"
    "${self}/profiles/nixos/radarr.nix"
    "${self}/profiles/nixos/recyclarr.nix"
    "${self}/profiles/nixos/samba.nix"
    "${self}/profiles/nixos/searx.nix"
    "${self}/profiles/nixos/sonarr.nix"
    "${self}/profiles/nixos/ssh.nix"
    "${self}/profiles/nixos/transmission.nix"
  ];

  # pius is a separate physical site, so keep its Home Assistant under the
  # host-scoped private namespace rather than a top-level logical service name.
  cjv.homeAssistant = {
    domain = "home-assistant.pius.vaz.ovh";
    homerName = "Home Assistant (pius)";
    homerSubtitle = "Parents' home";
    extraComponents = [ "utility_meter" ];
    extraConfig = {
      utility_meter.pius_monthly_energy = {
        source = "sensor.athom_smart_plug_v2_9d9101_total_energy";
        cycle = "monthly";
      };

      template = [
        {
          sensor = [
            {
              name = "Pius monthly electricity cost";
              unique_id = "pius_monthly_electricity_cost";
              unit_of_measurement = "€";
              device_class = "monetary";
              availability = ''
                {{ states('sensor.pius_monthly_energy') not in ['unknown', 'unavailable'] }}
              '';
              state = ''
                {{ (states('sensor.pius_monthly_energy') | float(0) * 0.16) | round(2) }}
              '';
            }
          ];
        }
      ];
    };
  };

  boot = {
    # The 512 MiB ESP cannot retain eight generations with ~54 MiB initrds.
    lanzaboote.configurationLimit = 3;

    initrd.availableKernelModules = [
      "xhci_pci"
      "ahci"
      "nvme"
      "usb_storage"
      "sd_mod"
    ];

    zfs.requestEncryptionCredentials = false;

    # powersave governor (from cpu/intel.nix) already allows full turbo under
    # intel_pstate active mode. hwp_dynamic_boost lets firmware boost more
    # aggressively during sustained load (inference).
    kernelParams = [
      "intel_pstate.hwp_dynamic_boost=1"
      "transparent_hugepage=always" # THP for model weights loaded via --run-time-repack
      # OpenZFS 2.4 defaults zfs_arc_max=0 to max(RAM-1 GiB, 5/8 RAM), i.e.
      # ~61.6 GiB of this 62.6 GiB host. oomd's candidate list cannot see
      # ARC, so cap it and leave real headroom for services.
      "zfs.zfs_arc_max=34359738368"
      # Cap dirty ZFS writeback at 1 GiB to smooth HDD mirror TXG flushes.
      "zfs.zfs_dirty_data_max=1073741824"
    ];

    # As a Tailscale exit node, pius enables IPv6 forwarding. Linux only accepts
    # IPv6 router advertisements on forwarding interfaces when accept_ra=2.
    # Without this, pius sees the LAN router but never installs its global IPv6
    # address or default route.
    kernel.sysctl = {
      "net.ipv6.conf.wlan0.accept_ra" = 2;

      # services.redis (pulled in by Nextcloud and Firecrawl) sets this to 1,
      # which lets the kernel overcommit blindly and conflicts with zram +
      # systemd-oomd. Restore the heuristic default.
      "vm.overcommit_memory" = lib.mkForce 0;
    };
  };

  networking = {
    hostName = "pius";
    hostId = "b10eb16e";

    # Keep DHCP from blocking boot when Wi-Fi is unavailable. This router does
    # not answer RFC 4361 DUID client IDs, so identify wlan0 by its MAC instead.
    dhcpcd = {
      wait = "background";
      extraConfig = ''
        clientid ""
        metric 100
      '';
    };

    interfaces = {
      enp2s0 = {
        useDHCP = false;
        wakeOnLan.enable = true; # Requires enabling WoL in BIOS

        ipv4.addresses = [
          {
            address = "10.77.0.2";
            prefixLength = 30;
          }
        ];
      };

      wlan0.useDHCP = true;
    };

    wireless.iwd = {
      enable = true;
      settings.General = {
        # A stable MAC avoids an iwd/dhcpcd startup race on this fixed server.
        Country = "PT";
      };
    };
  };

  # Docker's data (images/overlays; the containers' own data is on /persist
  # already) goes to /persist directly rather than through a bind, so the
  # daemon always writes the persistent copy - a bind would go stale between
  # reboots. Migrated 2026-11-23 with the daemon stopped; the old
  # /var/lib/docker is left in place as a fallback.
  virtualisation.docker.daemon.settings = {
    data-root = "/persist/var/lib/docker";
  };

  environment = {
    persistence."/persist".directories = [ "/var/lib/iwd" ];

    shellAliases = {
      wakeNerva = "${pkgs.wol}/bin/wol 38:2c:4a:e7:e0:8c";
      wakeCommodus = "${pkgs.wol}/bin/wol 00:68:eb:cd:f5:31";
    };

    etc.aliases = {
      mode = "0644";
      text = ''
        root: zfs@carjorvaz.com
        default: zfs@carjorvaz.com
      '';
    };
  };

  cjv.zfs.datasetProperties = {
    "zsafe/persist" = {
      atime = "off";
    };
    "zlocal/nix" = {
      atime = "off";
      compression = "lz4";
    };
    "zsafe/samba" = {
      atime = "off";
    };
  };

  services = {
    # Shared cluster for nextcloud, hindsight, and firecrawl on this 62.6 GiB host;
    # pin PG 17 (PG 14 reached EOL in Nov 2026) and raise defaults above NixOS's
    # 100-connection / 128 MB baseline without starving ARC.
    postgresql = {
      package = pkgs.postgresql_17;
      settings = {
        max_connections = 200;
        shared_buffers = "512MB";
        effective_cache_size = "16GB";
        work_mem = "16MB";
        wal_init_zero = false;
        wal_recycle = false;
      };
    };

    postgresqlBackup = {
      enable = true;
      location = "/persist/var/backup/postgresql";
      compression = "zstd";
      startAt = "*-*-* 03:30:00";
    };

    # STATE: Enable zsafe/persist snapshots and cjv.impermanence.cache.enable = true
    # after splitting zsafe/media, zsafe/docker, zsafe/reddit-mirror, and
    # zsafe/postgresql onto dedicated datasets on live disk.
    sanoid.datasets."zsafe/samba".use_template = [ "default" ];

    nginx = {
      tailscaleAuth = {
        enable = true;
        virtualHosts = [ "router.vaz.ovh" ];
      };

      virtualHosts = {
        "router.vaz.ovh" = {
          forceSSL = true;
          useACMEHost = "vaz.ovh";
          locations."/".proxyPass = "http://192.168.1.1";
        };
      };
    };

    # STATE: sudo tailscale up --advertise-exit-node
    # Allows this device to be used as a VPN from other devices (geo-blocking, snooping).
    # Clients should run: sudo tailscale up --exit-node=<exit_node_tailscale_ip>
    tailscale.useRoutingFeatures = "both";

    # ZFS backup target configuration
    zfsBackup.target = {
      enable = true;
      sources = {
        hadrianus = {
          sshPublicKeys = [
            "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIJrrIpOBpX03+punCUL8ODQiqNuQ//RBdUNxIaLt+x0w syncoid@hadrianus"
          ];
          from = "100.103.78.39";
        };
        trajanus = {
          sshPublicKeys = [
            "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIIKG4viU84jy3jZj2yvk9Esyem8pgkHGQnAHmDgTxdtK syncoid@trajanus"
          ];
        };
      };
    };
  };

  systemd = {
    # zram is the only swap device and its compressed pool is not charged to
    # any cgroup, so oomd turns sustained PSI pressure into a clean kill.
    # base.nix pins oomd off (srvos copy) and `enable` alone configures no
    # kill target; ARC is capped above so victims track cgroup memory.
    oomd = {
      enable = lib.mkForce true;
      enableSystemSlice = true;
    };

    # Keep the wireless name stable across udev reloads and reboots. The iwd
    # default link policy otherwise preserves whichever kernel name appeared first.
    network.links."40-pius-wifi" = {
      matchConfig.PermanentMACAddress = "e0:e2:58:ab:77:f5";
      linkConfig.Name = "wlan0";
    };

    services = {
      # oomd ignores OOMScoreAdjust, so protection must be explicit. Keep the
      # stateful databases and the ingress/DNS/mesh units off the kill list;
      # jellyfin, hindsight, firecrawl and container scopes stay eligible.
      postgresql.serviceConfig.ManagedOOMPreference = "avoid";
      home-assistant.serviceConfig.ManagedOOMPreference = "avoid";
      blocky.serviceConfig.ManagedOOMPreference = "avoid";
      tailscaled.serviceConfig.ManagedOOMPreference = "avoid";
      nginx.serviceConfig.ManagedOOMPreference = "avoid";
      sshd.serviceConfig.ManagedOOMPreference = "avoid";

      # dhcpcd deliberately runs in the background so boot does not depend on
      # Wi-Fi. Transmission still needs a default route for tracker startup; its
      # sandbox excludes AF_NETLINK, so the readiness check reads procfs.
      transmission = {
        wants = [ "network-online.target" ];
        after = [ "network-online.target" ];

        serviceConfig = {
          ExecStartPre = lib.mkBefore [ waitForTransmissionNetwork ];
          Restart = "on-failure";
          RestartSec = "15s";
          TimeoutStartSec = "3min";
        };
      };

      reddit-mirror-batch = {
        description = "Reddit mirror resumable preservation batch";
        documentation = [ "file:/persist/reddit-mirror/_ops/README.md" ];
        # Run from a timer: the full backlog can spend hours on very large
        # subreddits and should not hold boot or nixos-rebuild activation.
        wants = [ "network-online.target" ];
        after = [ "network-online.target" ];
        unitConfig = {
          ConditionPathExists = "/persist/reddit-mirror/_ops/run-pius-batch.sh";
          StartLimitIntervalSec = "1h";
          StartLimitBurst = 3;
        };
        path = [
          pkgs.bash
          pkgs.coreutils
          pkgs.findutils
          pkgs.gawk
          pkgs.gnugrep
          pkgs.nix
          pkgs.python3
          pkgs.util-linux
        ];
        environment = {
          BASE = "/persist/reddit-mirror";
          GUARD_KIB = "524288000";
        };
        serviceConfig = {
          Type = "oneshot";
          WorkingDirectory = "/persist/reddit-mirror";
          TimeoutStartSec = "infinity";
          MemoryMax = "48G";
          MemorySwapMax = "16G";
          Nice = 10;
          IOSchedulingClass = "best-effort";
          IOSchedulingPriority = 7;
        };
        script = ''
          set -o pipefail
          /persist/reddit-mirror/_ops/run-pius-batch.sh 2>&1 | tee -a /persist/reddit-mirror/_logs/batch-pius-systemd.log
        '';
      };

      reddit-mirror-weekly-priority = {
        description = "Reddit mirror weekly freshness pass";
        documentation = [ "file:/persist/reddit-mirror/_ops/WEEKLY-SCHEDULE.md" ];
        wants = [ "network-online.target" ];
        after = [ "network-online.target" ];
        unitConfig.ConditionPathExists = "/persist/reddit-mirror/_ops/run-weekly-priority.sh";
        path = [
          pkgs.bash
          pkgs.coreutils
          pkgs.findutils
          pkgs.gawk
          pkgs.gnugrep
          pkgs.nix
          pkgs.python3
          pkgs.util-linux
        ];
        # The bounded freshness set needs far less temporary space than the bulk
        # backlog. Keep 200 GiB free while allowing priority updates to continue.
        environment = {
          BASE = "/persist/reddit-mirror";
          GUARD_KIB = "209715200";
        };
        serviceConfig = {
          Type = "oneshot";
          WorkingDirectory = "/persist/reddit-mirror";
          TimeoutStartSec = "infinity";
          Nice = 10;
          IOSchedulingClass = "best-effort";
          IOSchedulingPriority = 7;
        };
        script = ''
          set -o pipefail
          /persist/reddit-mirror/_ops/run-weekly-priority.sh 2>&1 | tee -a /persist/reddit-mirror/_logs/weekly-priority-systemd.log
        '';
      };
    };

    timers = {
      reddit-mirror-batch = {
        wantedBy = [ "timers.target" ];
        timerConfig = {
          OnActiveSec = "30m";
          OnUnitInactiveSec = "6h";
          RandomizedDelaySec = "30m";
          Unit = "reddit-mirror-batch.service";
        };
      };

      reddit-mirror-weekly-priority = {
        wantedBy = [ "timers.target" ];
        timerConfig = {
          OnCalendar = "Sat *-*-* 04:30:00";
          Persistent = true;
          RandomizedDelaySec = "30m";
          Unit = "reddit-mirror-weekly-priority.service";
        };
      };
    };
  };

  age.secrets.mailPiusPassword = {
    file = ../secrets/mailPiusPassword.age;
    mode = "400";
  };

  age.secrets.piusInitrdHostKey = {
    file = ../secrets/piusInitrdHostKey.age;
    path = "/etc/initrd-hostkey";
    symlink = false;
  };

  programs.msmtp.accounts.default = {
    auth = true;
    aliases = "/etc/aliases";
    user = "pius@carjorvaz.com";
    from = "pius <pius@carjorvaz.com>";
    host = "mail.vaz.one";
    passwordeval = "${pkgs.coreutils}/bin/cat ${config.age.secrets.mailPiusPassword.path}";
  };

  powerManagement.powertop.enable = true;

  nixpkgs.hostPlatform = lib.mkDefault "x86_64-linux";

  # Sign store paths produced for remote builders (tiberius trusts this key).
  nix.settings.secret-key-files = [ "/persist/etc/nix/builder.signing-key" ];

  system.stateVersion = "23.05";
}
