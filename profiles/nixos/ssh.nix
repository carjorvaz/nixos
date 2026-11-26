{ lib, pkgs, ... }:

{
  # Ensure privilege-separation dir exists even if systemd-tmpfiles-setup is skipped.
  systemd.services.sshd.serviceConfig.ExecStartPre = [
    "+${pkgs.coreutils}/bin/mkdir -p /var/empty"
  ];

  services.openssh = {
    enable = true;
    openFirewall = true;

    settings = {
      PasswordAuthentication = false;
      KbdInteractiveAuthentication = false;
      X11Forwarding = false;
      UseDns = false;
      StreamLocalBindUnlink = true;
    };

    # Only allow SSH keys explictly set here, in the NixOS configuration.
    authorizedKeysFiles = lib.mkForce [ "/etc/ssh/authorized_keys.d/%u" ];
    hostKeys = [
      {
        path = "/persist/etc/ssh/ssh_host_ed25519_key";
        type = "ed25519";
      }
    ];
  };

  programs.mosh.enable = true;

  users.users.root.openssh.authorizedKeys.keys = import ./ssh-keys.nix;
}
