{
  config,
  lib,
  ...
}:

let
  sendmailWrapper = config.services.mail.sendmailSetuidWrapper or null;
  hasSendmail = sendmailWrapper != null && (sendmailWrapper.enable or true);
  rawRecipients = config.services.zfs.zed.settings.ZED_EMAIL_ADDR or [ "zfs@carjorvaz.com" ];
  recipients = if builtins.isList rawRecipients then rawRecipients else [ rawRecipients ];
  recipientHeader = lib.concatStringsSep ", " recipients;
  inherit (config.networking) hostName;
in
{
  options.cjv.zfs.failureNotifyUnit = lib.mkOption {
    type = lib.types.nullOr lib.types.nonEmptyStr;
    default = null;
    description = ''
      Systemd template unit name (suitable for systemd OnFailure=) that emails
      ZFS unit failure notifications when a sendmail wrapper is configured.
    '';
  };

  config = {
    services.zfs.zed.settings.ZED_EMAIL_ADDR = [ "zfs@carjorvaz.com" ];

    cjv.zfs.failureNotifyUnit = lib.mkIf hasSendmail (lib.mkDefault "zfs-failure-notify@%n.service");

    systemd.services."zfs-failure-notify@" = lib.mkIf hasSendmail {
      description = "Send ZFS failure notification email for %i";
      scriptArgs = "%i";
      serviceConfig = {
        Type = "oneshot";
      };
      script = ''
        set -euo pipefail
        unit="$1"
        {
          printf 'To: %s\n' ${lib.escapeShellArg recipientHeader}
          printf 'Subject: [ZFS] %s failed on %s\n' "$unit" ${lib.escapeShellArg hostName}
          printf 'Content-Type: text/plain; charset=utf-8\n\n'
          printf 'Systemd unit %s failed on %s.\n\nLast 50 journal lines:\n\n' "$unit" ${lib.escapeShellArg hostName}
          ${config.systemd.package}/bin/journalctl -u "$unit" -n 50 --no-pager || true
        } | /run/wrappers/bin/sendmail -i -t
      '';
    };
  };
}
