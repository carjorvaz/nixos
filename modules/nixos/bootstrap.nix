{ config, lib, ... }:

let
  cfg = config.cjv.bootstrap;
  isCryptHash = hash: builtins.match "^\\$[a-zA-Z0-9]+(\\$[^$:[:space:]]+){2,}$" hash != null;
in
{
  options.cjv.bootstrap.initialHashedPassword = lib.mkOption {
    type = lib.types.nullOr lib.types.nonEmptyStr;
    default = null;
    description = ''
      Temporary hashed password for bootstrapping a new system before age
      secrets can be decrypted. Leave null for normal age-backed passwords.
    '';
  };

  config = lib.mkIf (cfg.initialHashedPassword != null) {
    assertions = [
      {
        assertion = isCryptHash cfg.initialHashedPassword;
        message = "cjv.bootstrap.initialHashedPassword must be a valid modular crypt(3) password hash (e.g. $6$... or $y$...).";
      }
    ];

    warnings = [
      "cjv.bootstrap.initialHashedPassword is set; reset it to null once encrypted password secrets are active."
    ];
  };
}
