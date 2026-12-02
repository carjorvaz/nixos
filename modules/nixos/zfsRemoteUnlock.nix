{
  config,
  lib,
  pkgs,
  ...
}:

# Reference:
#
# Direct unlock:
#   ssh -4 -p 2222 root@host

let
  inherit (lib) types;
  cfg = config.cjv.zfsRemoteUnlock;
  useSystemdInitrd = config.boot.initrd.systemd.enable;
  missingStaticFields = lib.filter (name: cfg.static.${name} == "") [
    "address"
    "gateway"
    "netmask"
    "interface"
  ];
  systemdAskPasswordAgent = "${config.boot.initrd.systemd.package}/bin/systemd-tty-ask-password-agent";
  systemdInitrdShell = pkgs.writeShellScript "initrd-zfs-remote-unlock" ''
    ${systemdAskPasswordAgent} --watch
    status=$?

    if [ "$status" -eq 0 ]; then
      printf '\nUnlock accepted, continuing boot...\n'
      sleep 1
    fi

    exit "$status"
  '';
in
{
  options = {
    cjv.zfsRemoteUnlock = {
      enable = lib.mkEnableOption "Encrypted ZFS pool remote unlock";

      port = lib.mkOption {
        type = types.port;
        default = 2222;
        description = ''
          To prevent SSH clients from freaking out because a different host key is used,
          a different port for ssh is useful (assuming the same host has also a regular sshd running).
        '';
      };

      authorizedKeys = lib.mkOption {
        type = types.listOf types.nonEmptyStr;
        default = [ ];
        description = ''
          List of authorized SSH keys for remote unlock.
        '';
      };

      hostKeyFile = lib.mkOption {
        type = types.nullOr types.path;
        default = null;
        description = ''
          Path to the SSH host keys to be used in the initrd.
          Generate key with: ssh-keygen -t ed25519 -N "" -f /path/to/ssh_host_ed25519_key
        '';
      };

      driver = lib.mkOption {
        type = types.nullOr types.nonEmptyStr;
        default = null;
        description = ''
          The network driver kernel module so that the initrd has networking.
          Checking the output of `lspci -v` on a running system may be helpful.
        '';
      };

      testHoldSeconds = lib.mkOption {
        type = types.ints.unsigned;
        default = 0;
        description = ''
          Temporarily block the initrd before mounting the real root so remote
          unlock reachability can be tested without committing to an encrypted
          boot dependency. Leave this at 0 for normal operation.
        '';
      };

      static = {
        enable = lib.mkEnableOption "Static IP configuration";

        address = lib.mkOption {
          type = types.strMatching "^(([0-9]{1,3}\\.){3}[0-9]{1,3})?$";
          default = "";
          description = "The static IPv4 address to be used.";
        };

        gateway = lib.mkOption {
          type = types.strMatching "^(([0-9]{1,3}\\.){3}[0-9]{1,3})?$";
          default = "";
          description = "The gateway IPv4 address to be used.";
        };

        netmask = lib.mkOption {
          type = types.strMatching "^(([0-9]{1,3}\\.){3}[0-9]{1,3})?$";
          default = "";
          description = "The network mask to be used.";
        };

        interface = lib.mkOption {
          type = types.strMatching "^([a-zA-Z0-9._-]+)?$";
          default = "";
          description = "The network interface device to be used.";
        };
      };
    };
  };

  config = lib.mkIf cfg.enable {
    assertions = [
      {
        assertion =
          !(
            useSystemdInitrd
            && cfg.testHoldSeconds == 0
            && config.boot.zfs.requestEncryptionCredentials == false
          );
        message = ''
          cjv.zfsRemoteUnlock with systemd initrd expects boot.zfs.requestEncryptionCredentials
          to stay enabled so the initrd SSH session can answer the pending ZFS password prompt.
          Set cjv.zfsRemoteUnlock.testHoldSeconds for a temporary reachability test
          before encrypted datasets are part of boot.
        '';
      }
      {
        assertion = cfg.hostKeyFile != null;
        message = "cjv.zfsRemoteUnlock.hostKeyFile must be set when cjv.zfsRemoteUnlock.enable is true.";
      }
      {
        assertion = cfg.authorizedKeys != [ ];
        message = "cjv.zfsRemoteUnlock.authorizedKeys must not be empty when cjv.zfsRemoteUnlock.enable is true.";
      }
      {
        assertion = !cfg.static.enable || missingStaticFields == [ ];
        message = "cjv.zfsRemoteUnlock.static requires non-empty ${lib.concatStringsSep ", " missingStaticFields} when static.enable is true.";
      }
    ];

    boot = {
      plymouth.enable = false;

      kernelParams = lib.mkIf cfg.static.enable [
        "ip=${cfg.static.address}::${cfg.static.gateway}:${cfg.static.netmask}::${cfg.static.interface}:none"
      ];
      initrd = {
        supportedFilesystems = [ "zfs" ];
        kernelModules = lib.optionals (cfg.driver != null) [ cfg.driver ];

        network = {
          inherit (cfg) enable;

          ssh = {
            enable = true;
            inherit (cfg) port authorizedKeys;
            hostKeys = lib.optional (cfg.hostKeyFile != null) "${cfg.hostKeyFile}";
          };

          postCommands = lib.mkIf (!useSystemdInitrd) ''
            # Import all pools
            zpool import -a

            # Add the load-key command to the .profile
            echo "zfs load-key -a; killall zfs" >> /root/.profile
          '';
        };

        systemd = lib.mkIf useSystemdInitrd (
          lib.mkMerge [
            {
              extraBin.initrd-zfs-remote-unlock = systemdInitrdShell;
              users.root.shell = "/bin/initrd-zfs-remote-unlock";
            }
            (lib.mkIf (cfg.testHoldSeconds > 0) {
              services.remote-unlock-test-hold = {
                description = "Hold initrd for remote unlock reachability testing";
                requiredBy = [ "sysroot.mount" ];
                after = [
                  "network.target"
                  "sshd.service"
                ];
                before = [
                  "sysroot.mount"
                  "shutdown.target"
                ];
                conflicts = [ "shutdown.target" ];
                unitConfig.DefaultDependencies = false;
                script = ''
                  echo "Holding initrd for ${toString cfg.testHoldSeconds} seconds to test remote unlock reachability..."
                  sleep ${toString cfg.testHoldSeconds}
                '';
                # Keep the completed requirement active until switch-root so
                # sysroot.mount cannot start the timed hold a second time.
                serviceConfig = {
                  Type = "oneshot";
                  RemainAfterExit = true;
                };
              };
            })
          ]
        );
      };
    };
  };
}
