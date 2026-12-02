{
  pkgs,
  lib,
}:

let
  inherit (import "${pkgs.path}/nixos/tests/ssh-keys.nix" pkgs)
    snakeOilPrivateKey
    snakeOilPublicKey
    snakeOilEd25519PrivateKey
    snakeOilEd25519PublicKey
    ;

  stubImpermanence =
    { lib, ... }:
    {
      options.environment.persistence = lib.mkOption {
        type = lib.types.attrsOf lib.types.anything;
        default = { };
      };
    };
in
{
  vm-zfs-backup-e2e = pkgs.testers.runNixOSTest {
    name = "vm-zfs-backup-e2e";

    node.specialArgs = {
      self = ../.;
    };

    nodes = {
      source = {
        imports = [ ../profiles/nixos/zfs/backupSource.nix ];

        virtualisation = {
          cores = 2;
          memorySize = 1536;
          diskSize = 2048;
        };

        boot = {
          supportedFilesystems = [ "zfs" ];
          zfs.forceImportRoot = false;
        };

        networking = {
          hostName = "source";
          hostId = "daa82e91";
        };

        services.zfsBackup.source = {
          enable = true;
          snapshotMode = "existing";
          createBookmark = true;
          noStream = true;
          noResume = true;
          excludeSnapshots = [ "^autosnap_.*_frequently$" ];
          sshKey = "/run/syncoid-test-key";
          targetHosts.target = snakeOilPublicKey;
          datasets."zroot/safe" = {
            target = "syncoid@target:zsafe/backups/source";
            recursive = true;
            sendOptions = "";
          };
        };

        systemd = {
          # Trigger sanoid/syncoid explicitly in testScript to avoid wall-clock races.
          timers = {
            sanoid.enable = lib.mkForce false;
            "syncoid-zroot-safe".enable = lib.mkForce false;
          };

          services.test-zpool-init = {
            description = "Initialize file-backed source ZFS pool and syncoid key";
            wantedBy = [ "multi-user.target" ];
            before = [
              "sanoid.service"
              "syncoid-zroot-safe.service"
            ];
            after = [
              "local-fs.target"
              "systemd-modules-load.service"
            ];
            path = [
              pkgs.coreutils
              pkgs.kmod
              pkgs.zfs
            ];
            serviceConfig = {
              Type = "oneshot";
              RemainAfterExit = true;
            };
            script = ''
              set -euo pipefail
              modprobe zfs || true
              mkdir -p /var/lib/zpool-imgs
              if ! zpool list zroot >/dev/null 2>&1; then
                truncate -s 256M /var/lib/zpool-imgs/zroot.img
                zpool create -f -m /mnt/zroot zroot /var/lib/zpool-imgs/zroot.img
                zfs create zroot/safe
                zfs create zroot/safe/app
              fi
              install -m 0400 -o syncoid -g syncoid ${snakeOilEd25519PrivateKey} /run/syncoid-test-key
            '';
          };
        };

        system.stateVersion = "25.11";
      };

      target = {
        imports = [
          stubImpermanence
          ../profiles/nixos/zfs/backupTarget.nix
        ];

        virtualisation = {
          cores = 2;
          memorySize = 1536;
          diskSize = 2048;
        };

        boot = {
          supportedFilesystems = [ "zfs" ];
          zfs.forceImportRoot = false;
        };

        networking = {
          hostName = "target";
          hostId = "dcf39d36";
          firewall.allowedTCPPorts = [ 22 ];
        };

        services = {
          openssh = {
            enable = true;
            hostKeys = [
              {
                path = "/etc/ssh/ssh_host_ecdsa_key";
                type = "ecdsa";
              }
            ];
            settings = {
              PermitRootLogin = "no";
              PasswordAuthentication = false;
            };
          };

          zfsBackup.target = {
            enable = true;
            dataset = "zsafe/backups";
            mountpoint = "/mnt/backups";
            sshPublicKeys = [ snakeOilEd25519PublicKey ];
          };
        };

        systemd = {
          timers.sanoid.enable = lib.mkForce false;

          services = {
            sshd.preStart = lib.mkBefore ''
              install -d -m 0755 /etc/ssh
              install -m 0600 ${snakeOilPrivateKey} /etc/ssh/ssh_host_ecdsa_key
            '';

            test-zpool-init = {
              description = "Initialize file-backed target ZFS backup pool";
              wantedBy = [
                "syncoid-permissions.service"
                "multi-user.target"
              ];
              before = [
                "syncoid-permissions.service"
                "sanoid.service"
              ];
              after = [
                "local-fs.target"
                "systemd-modules-load.service"
              ];
              path = [
                pkgs.coreutils
                pkgs.kmod
                pkgs.zfs
              ];
              serviceConfig = {
                Type = "oneshot";
                RemainAfterExit = true;
              };
              script = ''
                set -euo pipefail
                modprobe zfs || true
                mkdir -p /var/lib/zpool-imgs /mnt/backups
                if ! zpool list zsafe >/dev/null 2>&1; then
                  truncate -s 256M /var/lib/zpool-imgs/zsafe.img
                  zpool create -f -m none zsafe /var/lib/zpool-imgs/zsafe.img
                  zfs create -o mountpoint=/mnt/backups zsafe/backups
                fi
              '';
            };
          };
        };

        system.stateVersion = "25.11";
      };
    };

    testScript = ''
      start_all()

      try:
          source.wait_for_unit("multi-user.target", timeout=180)
          source.wait_for_unit("test-zpool-init.service", timeout=60)
          target.wait_for_unit("multi-user.target", timeout=180)
          target.wait_for_unit("test-zpool-init.service", timeout=60)
          target.wait_for_unit("syncoid-permissions.service", timeout=60)
          target.wait_for_unit("sshd.service", timeout=60)
          target.wait_for_open_port(22)

          with subtest("syncoid-permissions delegates ZFS receive rights to unprivileged syncoid"):
              allow_out = target.succeed("zfs allow zsafe/backups")
              assert "user syncoid" in allow_out, f"missing syncoid delegation: {allow_out}"
              for perm in ("canmount", "create", "destroy", "receive", "rollback"):
                  assert perm in allow_out, f"missing delegated permission {perm}: {allow_out}"
              assert target.succeed("stat -c '%U:%G' /mnt/backups").strip() == "syncoid:syncoid"

              # Confirm unprivileged syncoid SSH auth succeeds with declarative known_hosts.
              who = source.succeed(
                  "su -s ${pkgs.bash}/bin/bash syncoid -c "
                  "'${pkgs.openssh}/bin/ssh -i /run/syncoid-test-key -o BatchMode=yes syncoid@target id -un'"
              ).strip()
              assert who == "syncoid", f"expected unprivileged syncoid user, got {who!r}"

          with subtest("sanoid snapshots + syncoid recursive replication skips frequently and creates bookmarks"):
              source.succeed(
                  "printf 'gen1-root\\n' > /mnt/zroot/safe/data.txt",
                  "printf 'gen1-child\\n' > /mnt/zroot/safe/app/child.txt",
              )
              source.systemctl("start --wait sanoid.service")

              src_snaps = source.succeed("zfs list -H -t snapshot -o name -r zroot/safe").splitlines()
              assert any(s.startswith("zroot/safe@autosnap_") and s.endswith("_frequently") for s in src_snaps)
              assert any(s.startswith("zroot/safe@autosnap_") and s.endswith("_hourly") for s in src_snaps)
              assert any(s.startswith("zroot/safe/app@autosnap_") and s.endswith("_hourly") for s in src_snaps)

              source.systemctl("start --wait syncoid-zroot-safe.service")

              assert target.succeed("zfs get -H -o value canmount zsafe/backups/source").strip() == "noauto"
              assert target.succeed("zfs get -H -o value canmount zsafe/backups/source/app").strip() == "noauto"

              dst_snaps_root = target.succeed("zfs list -H -t snapshot -o name zsafe/backups/source").splitlines()
              dst_snaps_app = target.succeed("zfs list -H -t snapshot -o name zsafe/backups/source/app").splitlines()
              assert len(dst_snaps_root) >= 1 and len(dst_snaps_app) >= 1
              assert not any(s.endswith("_frequently") for s in dst_snaps_root + dst_snaps_app), (
                  f"frequently snapshots must be excluded: {dst_snaps_root + dst_snaps_app}"
              )

              src_bookmarks_root = source.succeed("zfs list -H -t bookmark -o name zroot/safe").splitlines()
              src_bookmarks_app = source.succeed("zfs list -H -t bookmark -o name zroot/safe/app").splitlines()
              assert len(src_bookmarks_root) >= 1 and len(src_bookmarks_app) >= 1

              target.succeed("zfs mount zsafe/backups/source && zfs mount zsafe/backups/source/app")
              assert target.succeed("cat /mnt/backups/source/data.txt").strip() == "gen1-root"
              assert target.succeed("cat /mnt/backups/source/app/child.txt").strip() == "gen1-child"
              target.succeed("zfs umount zsafe/backups/source/app && zfs umount zsafe/backups/source")

          with subtest("incremental syncoid replication succeeds via bookmark after destroying all source snapshots"):
              source.succeed("zfs destroy -r zroot/safe@%")
              assert source.succeed("zfs list -H -t snapshot -o name -r zroot/safe").strip() == ""
              assert len(source.succeed("zfs list -H -t bookmark -o name -r zroot/safe").splitlines()) >= 2

              source.succeed(
                  "printf 'gen2-root\\n' > /mnt/zroot/safe/data.txt",
                  "printf 'gen2-child\\n' > /mnt/zroot/safe/app/child.txt",
                  "sleep 2",
                  # Clear sanoid's 20-minute snapshot cache after manual zfs destroy so --cron rescans ZFS.
                  "systemctl clean --what=cache sanoid.service || rm -rf /var/cache/sanoid/* /var/cache/private/sanoid/*",
              )
              source.systemctl("start --wait sanoid.service")
              src_snaps_2 = source.succeed("zfs list -H -t snapshot -o name -r zroot/safe").splitlines()
              assert any(s.startswith("zroot/safe@autosnap_") and s.endswith("_hourly") for s in src_snaps_2), (
                  f"expected fresh hourly snapshot on root after cache clear, got {src_snaps_2}"
              )
              assert any(s.startswith("zroot/safe/app@autosnap_") and s.endswith("_hourly") for s in src_snaps_2), (
                  f"expected fresh hourly snapshot on child after cache clear, got {src_snaps_2}"
              )
              source.systemctl("start --wait syncoid-zroot-safe.service")

              dst_snaps_root_2 = target.succeed("zfs list -H -t snapshot -o name zsafe/backups/source").splitlines()
              dst_snaps_app_2 = target.succeed("zfs list -H -t snapshot -o name zsafe/backups/source/app").splitlines()
              assert len(dst_snaps_root_2) > len(dst_snaps_root), (
                  f"expected incremental snapshot appended on root: {dst_snaps_root} -> {dst_snaps_root_2}"
              )
              assert len(dst_snaps_app_2) > len(dst_snaps_app), (
                  f"expected incremental snapshot appended on child: {dst_snaps_app} -> {dst_snaps_app_2}"
              )
              assert not any(s.endswith("_frequently") for s in dst_snaps_root_2 + dst_snaps_app_2)

              target.succeed("zfs mount zsafe/backups/source && zfs mount zsafe/backups/source/app")
              assert target.succeed("cat /mnt/backups/source/data.txt").strip() == "gen2-root"
              assert target.succeed("cat /mnt/backups/source/app/child.txt").strip() == "gen2-child"
              target.succeed("zfs umount zsafe/backups/source/app && zfs umount zsafe/backups/source")

              # Target prune-only sanoid runs cleanly without taking snapshots.
              target.systemctl("start --wait sanoid.service")
              assert len(target.succeed("zfs list -H -t snapshot -o name zsafe/backups/source").splitlines()) == len(dst_snaps_root_2)
      except Exception:
          print(source.succeed("systemctl --no-pager --full status test-zpool-init.service sanoid.service syncoid-zroot-safe.service || true"))
          print(source.succeed("journalctl --no-pager -u sanoid.service -u syncoid-zroot-safe.service -n 200 || true"))
          print(target.succeed("systemctl --no-pager --full status test-zpool-init.service syncoid-permissions.service sshd.service sanoid.service || true"))
          print(target.succeed("zfs list -t all || true"))
          raise
    '';
  };
}
