{
  config,
  lib,
  pkgs,
  self,
  ...
}:

let
  # Narrow firmware slice for the repurposed Asus Skylake/Kaby Lake laptops
  # (i915 GuC/HuC/DMC + RTL8723BE Wi-Fi/BT) so the system fits comfortably on
  # 3.8 GB USB sticks without the ~850 MiB redistributable firmware bundle.
  asusKioskFirmware = pkgs.runCommand "asus-tv-kiosk-firmware" { } ''
    shopt -s nullglob
    mkdir -p "$out/lib/firmware/i915" "$out/lib/firmware/rtlwifi" "$out/lib/firmware/rtl_bt" "$out/lib/firmware/rtl_nic"

    i915_blobs=(
      ${pkgs.linux-firmware}/lib/firmware/i915/skl_*
      ${pkgs.linux-firmware}/lib/firmware/i915/kbl_*
    )
    wifi_blobs=(${pkgs.linux-firmware}/lib/firmware/rtlwifi/rtl8723befw*)
    bt_blobs=(${pkgs.linux-firmware}/lib/firmware/rtl_bt/rtl8723b_*)
    nic_blobs=(${pkgs.linux-firmware}/lib/firmware/rtl_nic/rtl8168g-*)

    if [ "''${#i915_blobs[@]}" -eq 0 ] || [ "''${#wifi_blobs[@]}" -eq 0 ]; then
      echo "missing i915 or rtl8723be firmware blobs in linux-firmware" >&2
      exit 1
    fi

    for src in "''${i915_blobs[@]}"; do
      cp -L "$src" "$out/lib/firmware/i915/"
    done
    for src in "''${wifi_blobs[@]}"; do
      cp -L "$src" "$out/lib/firmware/rtlwifi/"
    done
    for src in "''${bt_blobs[@]}"; do
      cp -L "$src" "$out/lib/firmware/rtl_bt/"
    done
    for src in "''${nic_blobs[@]}"; do
      cp -L "$src" "$out/lib/firmware/rtl_nic/"
    done
  '';

  # Quiet Asus EC fan control using validated ACPI EC methods (X556UF & X541UJ):
  # 0 RPM below 56 C (re-enters 0 RPM at <= 51 C), gentle manual PWM 56-69 C,
  # and automatic handback to BIOS EC thermal control at >= 70 C or on error/exit.
  asusFanQuietScript = pkgs.writeShellScript "asus-fan-quiet" ''
    set -u

    ec_call() {
      printf '%s\n' "$1" > /proc/acpi/call 2>/dev/null || return 1
      tr -d '\0' < /proc/acpi/call 2>/dev/null || return 1
    }

    is_hex_or_dec() {
      case "$1" in
        0x[0-9a-fA-F]*|[0-9]*) return 0 ;;
        *) return 1 ;;
      esac
    }

    restore_auto() {
      local reg val new_val
      reg=$(ec_call '\_SB.PCI0.LPCB.EC0.RRAM 0x0521') || return 1
      is_hex_or_dec "$reg" || return 1
      val=$((reg))
      new_val=$((val | 0x80))
      ec_call "$(printf '\\_SB.PCI0.LPCB.EC0.WRAM 0x0521 0x%02x' "$new_val")" >/dev/null || return 1
      return 0
    }

    set_manual_pwm() {
      local pwm="$1"
      local reg val new_val
      reg=$(ec_call '\_SB.PCI0.LPCB.EC0.RRAM 0x0521') || return 1
      is_hex_or_dec "$reg" || return 1
      val=$((reg))
      new_val=$((val & 0x7f))
      ec_call "$(printf '\\_SB.PCI0.LPCB.EC0.WRAM 0x0521 0x%02x' "$new_val")" >/dev/null || return 1
      ec_call "$(printf '\\_SB.PCI0.LPCB.EC0.ST84 0 0x%02x' "$pwm")" >/dev/null || return 1
      return 0
    }

    read_pkg_temp_c() {
      local zone ztype raw max_mc=0
      for zone in /sys/class/thermal/thermal_zone*; do
        [ -r "$zone/type" ] && [ -r "$zone/temp" ] || continue
        ztype=$(cat "$zone/type" 2>/dev/null || true)
        if [ "$ztype" = "x86_pkg_temp" ]; then
          raw=$(cat "$zone/temp" 2>/dev/null || true)
          if [ -n "$raw" ] && [ "$raw" -gt 0 ] 2>/dev/null; then
            printf '%d\n' "$((raw / 1000))"
            return 0
          fi
        fi
      done
      for zone in /sys/class/thermal/thermal_zone*; do
        [ -r "$zone/temp" ] || continue
        raw=$(cat "$zone/temp" 2>/dev/null || true)
        if [ -n "$raw" ] && [ "$raw" -gt "$max_mc" ] 2>/dev/null; then
          max_mc="$raw"
        fi
      done
      if [ "$max_mc" -gt 0 ]; then
        printf '%d\n' "$((max_mc / 1000))"
        return 0
      fi
      return 1
    }

    trap 'restore_auto || true; exit 0' INT TERM EXIT

    if [ ! -w /proc/acpi/call ]; then
      echo "acpi_call unavailable; leaving BIOS fan control active" >&2
      exit 0
    fi

    mode="init"
    while true; do
      if ! temp=$(read_pkg_temp_c); then
        echo "thermal read failed; restoring BIOS auto fan control" >&2
        restore_auto || true
        mode="auto"
        sleep 5
        continue
      fi

      if [ "$temp" -ge 70 ]; then
        if [ "$mode" != "auto" ]; then
          restore_auto || true
          mode="auto"
        fi
      elif [ "$temp" -ge 63 ]; then
        if [ "$mode" != "med" ]; then
          set_manual_pwm 88 || restore_auto || true
          mode="med"
        fi
      elif [ "$temp" -ge 56 ] || { [ "$mode" = "low" ] && [ "$temp" -gt 51 ]; }; then
        if [ "$mode" != "low" ]; then
          set_manual_pwm 56 || restore_auto || true
          mode="low"
        fi
      else
        if [ "$mode" != "zero" ]; then
          set_manual_pwm 0 || restore_auto || true
          mode="zero"
        fi
      fi
      sleep 3
    done
  '';

  asusFanRestoreScript = pkgs.writeShellScript "asus-fan-restore-auto" ''
    set -u
    [ -w /proc/acpi/call ] || exit 0
    printf '%s\n' '\_SB.PCI0.LPCB.EC0.RRAM 0x0521' > /proc/acpi/call 2>/dev/null || exit 0
    reg=$(tr -d '\0' < /proc/acpi/call 2>/dev/null || true)
    case "$reg" in
      0x[0-9a-fA-F]*|[0-9]*) ;;
      *) exit 0 ;;
    esac
    val=$((reg | 0x80))
    printf '\\_SB.PCI0.LPCB.EC0.WRAM 0x0521 0x%02x\n' "$val" > /proc/acpi/call 2>/dev/null || true
  '';

  # Keep internal laptop backlight dark when an external HDMI TV is attached,
  # and restore it when unplugged for desk testing or maintenance.
  edpBacklightSyncScript = pkgs.writeShellScript "edp-backlight-sync" ''
    set -u
    hdmi_connected=0
    for st in /sys/class/drm/card*-HDMI*/status; do
      [ -r "$st" ] || continue
      if [ "$(cat "$st" 2>/dev/null)" = "connected" ]; then
        hdmi_connected=1
        break
      fi
    done

    for bl in /sys/class/backlight/*; do
      [ -d "$bl" ] || continue
      if [ "$hdmi_connected" -eq 1 ]; then
        [ -w "$bl/brightness" ] && printf '0\n' > "$bl/brightness" 2>/dev/null || true
        [ -w "$bl/bl_power" ] && printf '4\n' > "$bl/bl_power" 2>/dev/null || true
      else
        [ -w "$bl/bl_power" ] && printf '0\n' > "$bl/bl_power" 2>/dev/null || true
        if [ -r "$bl/max_brightness" ] && [ -w "$bl/brightness" ]; then
          max_b=$(cat "$bl/max_brightness" 2>/dev/null || printf '100')
          printf '%d\n' "$((max_b * 60 / 100))" > "$bl/brightness" 2>/dev/null || true
        fi
      fi
    done
  '';

  labwcConfigDir = pkgs.runCommand "ott-kiosk-labwc-cfg" { } ''
    mkdir -p "$out"
    cat > "$out/rc.xml" <<'EOF'
    <?xml version="1.0"?>
    <labwc_config>
      <core>
        <decoration>client</decoration>
      </core>
      <windowRules>
        <windowRule identifier="*">
          <action name="Maximize" />
        </windowRule>
      </windowRules>
    </labwc_config>
    EOF
  '';

  kioskLaunchScript = pkgs.writeShellScript "ott-kiosk-session" ''
    export LIBVA_DRIVER_NAME=iHD
    export WLR_LIBINPUT_NO_DEVICES=1
    export XDG_SESSION_TYPE=wayland
    export OTT_BASE_URL="https://ott-web.vaz.ovh"
    export OTT_STATE_DIR="/var/lib/ott-kiosk"
    export OTT_WEB_PORT="8080"
    if [ -r /etc/ott-kiosk/token ]; then
      export OTT_TOKEN_FILE="/etc/ott-kiosk/token"
    fi

    # Wait briefly for PipeWire socket so mpv attaches cleanly on first frame.
    for _ in $(seq 1 30); do
      [ -S "''${XDG_RUNTIME_DIR:-/run/user/1000}/pipewire-0" ] && break
      sleep 0.1
    done

    exec ${pkgs.labwc}/bin/labwc -C ${labwcConfigDir} -S ${pkgs.ott-kiosk}/bin/ott-kiosk
  '';
in
{
  time.timeZone = "Europe/Lisbon";
  i18n.defaultLocale = "pt_PT.UTF-8";

  boot = {
    loader = {
      systemd-boot = {
        enable = true;
        configurationLimit = 2;
        editor = false;
      };
      # Portable USB install: install UEFI fallback \EFI\BOOT\BOOTX64.EFI
      # without mutating the build host's or laptop's NVRAM variables.
      efi.canTouchEfiVariables = false;
      timeout = 1;
    };

    kernelPackages = pkgs.linuxPackages;
    extraModulePackages = [ config.boot.kernelPackages.acpi_call ];
    kernelModules = [
      "acpi_call"
      "ec_sys"
    ];
    kernelParams = [
      "ec_sys.write_support=1"
      "quiet"
      "loglevel=3"
    ];

    supportedFilesystems = lib.mkForce {
      btrfs = true;
      cifs = false;
      ext2 = false;
      ext3 = false;
      ext4 = false;
      f2fs = false;
      ntfs = false;
      vfat = true;
      xfs = false;
      zfs = false;
    };

    initrd = {
      availableKernelModules = [
        "xhci_pci"
        "ehci_pci"
        "ahci"
        "usb_storage"
        "uas"
        "sd_mod"
        "btrfs"
        "vfat"
      ];
      supportedFilesystems = lib.mkForce [
        "btrfs"
        "vfat"
      ];
    };
  };

  hardware = {
    enableRedistributableFirmware = lib.mkForce false;
    wirelessRegulatoryDatabase = true;
    firmware = [ asusKioskFirmware ];
    graphics = {
      enable = true;
      extraPackages = [ pkgs.intel-media-driver ];
    };
  };

  fonts = {
    fontconfig.enable = true;
    enableDefaultPackages = false;
    packages = [ pkgs.dejavu_fonts ];
  };

  networking = {
    usePredictableInterfaceNames = false;
    useDHCP = false;

    wireless = {
      enable = false;
      iwd = {
        enable = true;
        settings = {
          General = {
            Country = "PT";
            EnableNetworkConfiguration = true;
          };
          Network = {
            NameResolvingService = "systemd";
            RoutePriorityOffset = 300;
          };
          Settings.AutoConnect = true;
        };
      };
    };

    firewall = {
      enable = true;
      trustedInterfaces = [ "tailscale0" ];
      # Local phone web remote (no credentials or stream URLs exposed).
      allowedTCPPorts = [ 8080 ];
      interfaces.eth0.allowedTCPPorts = [ 22 ];
    };
  };

  systemd.network = {
    enable = true;
    wait-online.enable = false;
    networks."10-eth0" = {
      matchConfig.Name = "eth0";
      networkConfig.DHCP = "yes";
      dhcpV4Config.RouteMetric = 100;
      ipv6AcceptRAConfig.RouteMetric = 100;
      linkConfig.RequiredForOnline = "no";
    };
  };

  services = {
    resolved.enable = true;
    avahi = {
      enable = true;
      nssmdns4 = true;
      settings.publish = {
        disable-publishing = false;
        publish-addresses = true;
      };
    };
    # graphical-desktop.nix enables speech-dispatcher by default (~760 MiB of TTS voices).
    speechd.enable = lib.mkForce false;

    openssh = {
      enable = true;
      openFirewall = false;
      hostKeys = [
        {
          path = "/etc/ssh/ssh_host_ed25519_key";
          type = "ed25519";
        }
      ];
      settings = {
        KbdInteractiveAuthentication = false;
        PasswordAuthentication = false;
        PermitRootLogin = "prohibit-password";
        StreamLocalBindUnlink = true;
        UseDns = false;
        X11Forwarding = false;
      };
    };

    tailscale = {
      enable = true;
      openFirewall = true;
      useRoutingFeatures = "client";
    };

    pipewire = {
      enable = true;
      alsa.enable = true;
      pulse.enable = true;
      wireplumber.enable = true;
    };

    greetd = {
      enable = true;
      settings.default_session = {
        user = "kiosk";
        command = "${kioskLaunchScript}";
      };
    };

    logind.settings.Login = {
      HandleLidSwitch = "ignore";
      HandleLidSwitchExternalPower = "ignore";
      HandleLidSwitchDocked = "ignore";
      HandlePowerKey = "ignore";
      IdleAction = "ignore";
    };

    udev.extraRules = ''
      ACTION=="change", SUBSYSTEM=="drm", TAG+="systemd", ENV{SYSTEMD_WANTS}="edp-backlight-sync.service"
    '';

    # Keep journald in RAM to avoid continuous NAND wear on the USB sticks.
    journald.settings.Journal = {
      Storage = "volatile";
      RuntimeMaxUse = "32M";
    };
  };

  security = {
    rtkit.enable = true;
    sudo.execWheelOnly = true;
  };

  users = {
    mutableUsers = false;
    users = {
      root = {
        hashedPassword = "!";
        openssh.authorizedKeys.keys = import "${self}/profiles/nixos/ssh-keys.nix";
      };
      kiosk = {
        isNormalUser = true;
        uid = 1000;
        hashedPassword = "!";
        linger = true;
        extraGroups = [
          "video"
          "render"
          "audio"
          "input"
        ];
      };
    };
  };

  systemd = {
    sleep.settings.Sleep = {
      AllowSuspend = "no";
      AllowHibernation = "no";
      AllowHybridSleep = "no";
      AllowSuspendThenHibernate = "no";
    };

    tmpfiles.rules = [
      "d /var/lib/ott-kiosk 0750 kiosk users -"
      "d /etc/ott-kiosk 0750 root users -"
    ];

    services = {
      # Clear Intel PCH GEN_PMCON_B AFTERG3_EN (bit 0) on every boot so the
      # batteryless Asus laptops auto-boot whenever AC returns after a blackout.
      asus-after-g3 = {
        description = "Enable automatic power-on after AC power loss (PCH AFTERG3_EN=0)";
        wantedBy = [ "multi-user.target" ];
        serviceConfig = {
          Type = "oneshot";
          ExecStart = "${pkgs.pciutils}/bin/setpci -s 00:1f.2 a4.b=0:1";
          RemainAfterExit = true;
        };
      };

      asus-fan-quiet = {
        description = "Quiet 0-RPM Asus EC fan curve with automatic thermal fail-safe";
        wantedBy = [ "multi-user.target" ];
        after = [ "systemd-modules-load.service" ];
        serviceConfig = {
          Type = "simple";
          ExecStart = "${asusFanQuietScript}";
          ExecStopPost = "${asusFanRestoreScript}";
          Restart = "on-failure";
          RestartSec = "5s";
        };
      };

      edp-backlight-sync = {
        description = "Disable internal eDP backlight when HDMI TV is connected";
        wantedBy = [ "multi-user.target" ];
        serviceConfig = {
          Type = "oneshot";
          ExecStart = "${edpBacklightSyncScript}";
        };
      };

      systemd-rfkill.enable = false;
    };

    sockets.systemd-rfkill.enable = false;
  };

  environment = {
    defaultPackages = lib.mkForce [ ];
    etc."channels/nixpkgs".enable = false;
    systemPackages = with pkgs; [
      bashInteractive
      btrfs-progs
      coreutils
      iproute2
      iputils
      iw
      iwd
      openssh
      pciutils
      pulseaudio
      tailscale
      usbutils
    ];
  };

  documentation = {
    enable = false;
    man.enable = false;
  };

  xdg = {
    autostart.enable = lib.mkForce false;
    icons.enable = lib.mkForce false;
    menus.enable = lib.mkForce false;
    mime.enable = lib.mkForce false;
    sounds.enable = lib.mkForce false;
  };

  nix = {
    channel.enable = lib.mkForce false;
    registry = lib.mkForce { };
    nixPath = lib.mkForce [ ];
    gc = {
      automatic = true;
      dates = "weekly";
      options = "--delete-older-than 14d";
    };
    settings = {
      experimental-features = [
        "nix-command"
        "flakes"
      ];
      auto-optimise-store = true;
    };
  };

  zramSwap = {
    enable = true;
    memoryPercent = 50;
  };

  system.stateVersion = "25.11";
}
