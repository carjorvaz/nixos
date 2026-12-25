{
  self,
  ...
}:

{
  imports = [
    "${self}/profiles/nixos/tv-kiosk.nix"
  ];

  networking.hostName = "baracal-tv-x556";

  # Asus X556UF (Skylake i7-6500U): single-antenna RTL8723BE needs ant_sel=2
  # to avoid severe (-80 dBm) RX attenuation, plus fwlps=0 for drop-free Wi-Fi.
  boot.extraModprobeConfig = ''
    options rtl8723be ant_sel=2 fwlps=0
  '';

  fileSystems."/" = {
    device = "/dev/disk/by-label/BARACAL-X556";
    fsType = "btrfs";
    options = [
      "compress=zstd:3"
      "noatime"
      "ssd"
      "discard=async"
    ];
  };

  fileSystems."/boot" = {
    device = "/dev/disk/by-label/ESP-X556";
    fsType = "vfat";
    options = [
      "fmask=0077"
      "dmask=0077"
    ];
  };
}
