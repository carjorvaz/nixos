{ disks, ... }:
{
  cjv.impermanence.zfsBootRollback.rootDataset = "zlocal/root";

  disko.devices = {
    disk =
      let
        mirrorDiskConfig = {
          type = "disk";
          content = {
            type = "gpt";
            partitions = {
              data = {
                size = "100%";
                content = {
                  type = "zfs";
                  pool = "zsafe";
                };
              };
            };
          };
        };
      in
      {
        nvme = {
          device = builtins.elemAt disks 0;
          type = "disk";
          content = {
            type = "gpt";
            partitions = {
              ESP = {
                size = "512M";
                type = "EF00";
                content = {
                  type = "filesystem";
                  format = "vfat";
                  mountpoint = "/boot";
                };
              };
              root = {
                size = "100%";
                content = {
                  type = "zfs";
                  pool = "zlocal";
                };
              };
            };
          };
        };

        sda = mirrorDiskConfig // {
          device = builtins.elemAt disks 1;
        };

        sdb = mirrorDiskConfig // {
          device = builtins.elemAt disks 2;
        };
      };

    zpool =
      let
        commonPoolConfig = {
          type = "zpool";

          options.ashift = "12";

          rootFsOptions = {
            acltype = "posixacl";
            # systemd-tmpfiles age cleanup requires STATX_ATIME. With ZFS atime=off,
            # systemd 260 reports statx(...): Protocol driver not attached for /tmp.
            # Keep atime available while relatime limits normal access-time churn.
            atime = "on";
            canmount = "off";
            compression = "zstd";
            dnodesize = "auto";
            normalization = "formD";
            xattr = "sa";
            mountpoint = "none";
            relatime = "on";
          };
        };
      in
      {
        zlocal = commonPoolConfig // {
          options = commonPoolConfig.options // {
            autotrim = "on";
          };

          # Create blank snapshot if it doesn't already exist
          postCreateHook = "zfs list -t snapshot -H -o name | grep -E '^zlocal/root@blank$' || zfs snapshot zlocal/root@blank";

          datasets = {
            "root" = {
              type = "zfs_fs";
              mountpoint = "/";
            };

            "nix" = {
              type = "zfs_fs";
              mountpoint = "/nix";
              options = {
                atime = "off";
                compression = "lz4";
              };
            };

            "reserved" = {
              type = "zfs_fs";
              options = {
                mountpoint = "none";
                refreservation = "10G";
              };
            };
          };
        };

        zsafe = commonPoolConfig // {
          mode = "mirror";
          datasets = {
            "persist" = {
              type = "zfs_fs";
              mountpoint = "/persist";
              options.atime = "off";
            };

            "reserved" = {
              type = "zfs_fs";
              options = {
                mountpoint = "none";
                refreservation = "10G";
              };
            };
          };
        };
      };
  };
}
