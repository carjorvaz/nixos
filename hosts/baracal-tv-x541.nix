{
  self,
  ...
}:

{
  imports = [
    "${self}/profiles/nixos/tv-kiosk.nix"
  ];

  networking.hostName = "baracal-tv-x541";

  # Asus X541UJ (Kaby Lake i5-7200U): disable RTL8723BE firmware link power
  # saving for rock-solid always-on IPTV streaming over Wi-Fi.
  boot.extraModprobeConfig = ''
    options rtl8723be fwlps=0
  '';

  fileSystems."/" = {
    device = "/dev/disk/by-label/BARACAL-X541";
    fsType = "btrfs";
    options = [
      "compress=zstd:3"
      "noatime"
      "ssd"
      "discard=async"
    ];
  };

  fileSystems."/boot" = {
    device = "/dev/disk/by-label/ESP-X541";
    fsType = "vfat";
    options = [
      "fmask=0077"
      "dmask=0077"
    ];
  };
}
