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

  # Deterministic 32-byte raw AES-256-GCM test key (test-only fixture).
  testRawKey = "0123456789abcdef0123456789abcdef";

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

        services = {
          # Opt into frequently snapshots on the source so the test verifies
          # _frequently is created locally yet excluded from replication.
          sanoid.templates.default.frequently = lib.mkForce 4;

          zfsBackup.source = {
            enable = true;
            snapshotMode = "existing";
            createBookmark = false;
            noStream = false;
            noResume = false;
            compress = "none";
            excludeSnapshots = [ "^autosnap_.*_frequently$" ];
            sshKey = "/run/syncoid-test-key";
            targetHosts.target = snakeOilPublicKey;
            datasets."zroot/safe" = {
              target = "syncoid-source@target:zsafe/backups/raw/source/safe";
              recursive = true;
              sendOptions = "w";
            };
          };
        };

        systemd = {
          # Trigger sanoid/syncoid explicitly in testScript to avoid wall-clock races.
          timers = {
            sanoid.enable = lib.mkForce false;
            sanoid-health.enable = lib.mkForce false;
            "syncoid-zroot-safe".enable = lib.mkForce false;
          };

          services.test-zpool-init = {
            description = "Initialize encrypted file-backed source ZFS pool and syncoid key";
            wantedBy = [ "multi-user.target" ];
            before = [
              "sanoid.service"
              "sanoid-health.service"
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
              printf '%s' ${lib.escapeShellArg testRawKey} > /run/zroot-safe.key
              chmod 0400 /run/zroot-safe.key
              if ! zpool list zroot >/dev/null 2>&1; then
                truncate -s 256M /var/lib/zpool-imgs/zroot.img
                zpool create -f -m /mnt/zroot zroot /var/lib/zpool-imgs/zroot.img
                zfs create \
                  -o encryption=aes-256-gcm \
                  -o keyformat=raw \
                  -o keylocation=file:///run/zroot-safe.key \
                  zroot/safe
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
            sources.source = {
              sshPublicKeys = [ snakeOilEd25519PublicKey ];
            };
          };
        };

        systemd = {
          timers = {
            sanoid.enable = lib.mkForce false;
            sanoid-health.enable = lib.mkForce false;
          };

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
                "sanoid-health.service"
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
                printf '%s' ${lib.escapeShellArg testRawKey} > /run/verify-safe.key
                chmod 0400 /run/verify-safe.key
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

      def read_encrypted_backup():
          # syncoid -r sends each child dataset in its own raw -w stream, so each
          # received dataset is its own encryptionroot on the target.
          target.succeed(
              "zfs load-key -L file:///run/verify-safe.key zsafe/backups/raw/source/safe",
              "zfs load-key -L file:///run/verify-safe.key zsafe/backups/raw/source/safe/app",
              "mkdir -p /mnt/verify-root /mnt/verify-app",
              "zfs set mountpoint=/mnt/verify-root zsafe/backups/raw/source/safe",
              "zfs set mountpoint=/mnt/verify-app zsafe/backups/raw/source/safe/app",
              "zfs mount -o ro zsafe/backups/raw/source/safe",
              "zfs mount -o ro zsafe/backups/raw/source/safe/app",
          )
          try:
              root_data = target.succeed("cat /mnt/verify-root/data.txt").strip()
              child_data = target.succeed("cat /mnt/verify-app/child.txt").strip()
              return root_data, child_data
          finally:
              target.succeed(
                  "zfs umount zsafe/backups/raw/source/safe/app",
                  "zfs umount zsafe/backups/raw/source/safe",
                  "zfs inherit mountpoint zsafe/backups/raw/source/safe/app",
                  "zfs inherit mountpoint zsafe/backups/raw/source/safe",
                  "zfs unload-key zsafe/backups/raw/source/safe/app",
                  "zfs unload-key zsafe/backups/raw/source/safe",
              )

      try:
          source.wait_for_unit("multi-user.target", timeout=180)
          source.wait_for_unit("test-zpool-init.service", timeout=60)
          target.wait_for_unit("multi-user.target", timeout=180)
          target.wait_for_unit("test-zpool-init.service", timeout=60)
          target.wait_for_unit("syncoid-permissions.service", timeout=60)
          target.wait_for_unit("sshd.service", timeout=60)
          target.wait_for_open_port(22)

          with subtest("isolated syncoid-source delegation and SSH lockdown on target"):
              parent_allow = target.succeed("zfs allow zsafe/backups")
              assert "syncoid-source" not in parent_allow, f"parent must not delegate to syncoid-source: {parent_allow}"

              allow_out = target.succeed("zfs allow zsafe/backups/raw/source")
              assert "user syncoid-source" in allow_out, f"missing syncoid-source delegation: {allow_out}"
              for perm in ("canmount", "change-key", "compression", "create", "hold", "mount", "mountpoint", "receive", "release", "rollback"):
                  assert perm in allow_out, f"missing delegated permission {perm}: {allow_out}"
              for forbidden in ("destroy", "send", "snapshot"):
                  assert forbidden not in allow_out, f"forbidden permission {forbidden} delegated: {allow_out}"

              sshd_cfg = target.succeed("cat /etc/ssh/sshd_config")
              assert "Match User syncoid*" in sshd_cfg
              assert "AllowTcpForwarding no" in sshd_cfg
              assert "PermitTTY no" in sshd_cfg
              assert "PermitUserEnvironment no" in sshd_cfg

              auth_keys = target.succeed("cat /etc/ssh/authorized_keys.d/syncoid-source").strip()
              assert auth_keys.startswith("restrict "), f"expected restrict prefix on key: {auth_keys!r}"

              # Confirm isolated syncoid-source SSH auth succeeds with declarative known_hosts.
              who = source.succeed(
                  "su -s ${pkgs.bash}/bin/bash syncoid -c "
                  "'${pkgs.openssh}/bin/ssh -i /run/syncoid-test-key -o BatchMode=yes syncoid-source@target id -un'"
              ).strip()
              assert who == "syncoid-source", f"expected isolated syncoid-source user, got {who!r}"

          with subtest("initial raw encrypted replication streams all retention tiers while excluding frequently"):
              source.succeed(
                  "printf 'gen1-root\\n' > /mnt/zroot/safe/data.txt",
                  "printf 'gen1-child\\n' > /mnt/zroot/safe/app/child.txt",
              )
              source.systemctl("start --wait sanoid.service")

              src_snaps = source.succeed("zfs list -H -t snapshot -o name -r zroot/safe").splitlines()
              for tier in ("_frequently", "_hourly", "_daily", "_weekly", "_monthly", "_yearly"):
                  assert any(s.startswith("zroot/safe@autosnap_") and s.endswith(tier) for s in src_snaps), (
                      f"missing {tier} snapshot on zroot/safe: {src_snaps}"
                  )
                  assert any(s.startswith("zroot/safe/app@autosnap_") and s.endswith(tier) for s in src_snaps), (
                      f"missing {tier} snapshot on zroot/safe/app: {src_snaps}"
                  )

              source.systemctl("start --wait syncoid-zroot-safe.service")

              for ds in ("zsafe/backups/raw/source/safe", "zsafe/backups/raw/source/safe/app"):
                  assert target.succeed(f"zfs get -H -o value canmount {ds}").strip() == "noauto"
                  assert target.succeed(f"zfs get -H -o value encryption {ds}").strip() == "aes-256-gcm"
                  assert target.succeed(f"zfs get -H -o value keystatus {ds}").strip() == "unavailable"

              dst_snaps_root = target.succeed("zfs list -H -t snapshot -o name zsafe/backups/raw/source/safe").splitlines()
              dst_snaps_app = target.succeed("zfs list -H -t snapshot -o name zsafe/backups/raw/source/safe/app").splitlines()
              for tier in ("_hourly", "_daily", "_weekly", "_monthly", "_yearly"):
                  assert any(s.endswith(tier) for s in dst_snaps_root), (
                      f"missing {tier} snapshot on target root (C1 regression): {dst_snaps_root}"
                  )
                  assert any(s.endswith(tier) for s in dst_snaps_app), (
                      f"missing {tier} snapshot on target child (C1 regression): {dst_snaps_app}"
                  )
              assert not any(s.endswith("_frequently") for s in dst_snaps_root + dst_snaps_app), (
                  f"frequently snapshots must be excluded: {dst_snaps_root + dst_snaps_app}"
              )
              assert source.succeed("zfs list -H -t bookmark -o name -r zroot/safe").strip() == "", (
                  "createBookmark = false must not create bookmarks on source"
              )

              root_data, child_data = read_encrypted_backup()
              assert root_data == "gen1-root", f"unexpected root data: {root_data!r}"
              assert child_data == "gen1-child", f"unexpected child data: {child_data!r}"
              assert target.succeed("zfs get -H -o value keystatus zsafe/backups/raw/source/safe").strip() == "unavailable"

          with subtest("incremental raw replication appends new hourly, excludes frequently, and decrypts cleanly"):
              source.succeed(
                  "printf 'gen2-root\\n' > /mnt/zroot/safe/data.txt",
                  "printf 'gen2-child\\n' > /mnt/zroot/safe/app/child.txt",
                  "sleep 2",
                  'ts=$(date -u +%Y-%m-%d_%H:%M:%S); zfs snapshot -r "zroot/safe@autosnap_''${ts}_hourly"',
                  "sleep 1",
                  'ts2=$(date -u +%Y-%m-%d_%H:%M:%S); zfs snapshot -r "zroot/safe@autosnap_''${ts2}_frequently"',
              )
              source.systemctl("start --wait syncoid-zroot-safe.service")

              dst_snaps_root_2 = target.succeed("zfs list -H -t snapshot -o name zsafe/backups/raw/source/safe").splitlines()
              dst_snaps_app_2 = target.succeed("zfs list -H -t snapshot -o name zsafe/backups/raw/source/safe/app").splitlines()
              assert len(dst_snaps_root_2) > len(dst_snaps_root), (
                  f"expected incremental snapshot appended on root: {dst_snaps_root} -> {dst_snaps_root_2}"
              )
              assert len(dst_snaps_app_2) > len(dst_snaps_app), (
                  f"expected incremental snapshot appended on child: {dst_snaps_app} -> {dst_snaps_app_2}"
              )
              assert not any(s.endswith("_frequently") for s in dst_snaps_root_2 + dst_snaps_app_2), (
                  f"frequently snapshots must remain excluded after incremental sync: {dst_snaps_root_2 + dst_snaps_app_2}"
              )
              assert target.succeed("zfs get -H -o value encryption zsafe/backups/raw/source/safe").strip() == "aes-256-gcm"
              assert target.succeed("zfs get -H -o value keystatus zsafe/backups/raw/source/safe").strip() == "unavailable"

              root_data_2, child_data_2 = read_encrypted_backup()
              assert root_data_2 == "gen2-root", f"unexpected incremental root data: {root_data_2!r}"
              assert child_data_2 == "gen2-child", f"unexpected incremental child data: {child_data_2!r}"

          with subtest("least-privilege isolation prevents syncoid-source destroy and send on target"):
              sample_snap = dst_snaps_root_2[-1]
              target.fail(
                  f"su -s ${pkgs.bash}/bin/bash syncoid-source -c 'zfs destroy {sample_snap}'"
              )
              target.fail(
                  f"su -s ${pkgs.bash}/bin/bash syncoid-source -c 'zfs send {sample_snap} >/dev/null'"
              )
              # Verify the snapshot survived the rejected destroy attempt.
              assert sample_snap in target.succeed("zfs list -H -t snapshot -o name zsafe/backups/raw/source/safe").splitlines()

          with subtest("sanoid monitor health checks and target prune-only sanoid run cleanly"):
              source.systemctl("start --wait sanoid-health.service")
              target.systemctl("start --wait sanoid.service")
              target.systemctl("start --wait sanoid-health.service")
              assert len(target.succeed("zfs list -H -t snapshot -o name zsafe/backups/raw/source/safe").splitlines()) == len(dst_snaps_root_2)
      except Exception:
          print(source.succeed("systemctl --no-pager --full status test-zpool-init.service sanoid.service sanoid-health.service syncoid-zroot-safe.service || true"))
          print(source.succeed("journalctl --no-pager -u sanoid.service -u sanoid-health.service -u syncoid-zroot-safe.service -n 200 || true"))
          print(target.succeed("systemctl --no-pager --full status test-zpool-init.service syncoid-permissions.service sshd.service sanoid.service sanoid-health.service || true"))
          print(target.succeed("zfs list -t all || true"))
          raise
    '';
  };
}
