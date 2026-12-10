{
  pkgs,
  lib,
  hosts,
  darwinHosts,
}:

let
  secretsMap = import ../secrets/secrets.nix;
  darwinBackupSrc = builtins.readFile ../profiles/darwin/darwin-file-backup.nix;

  expectedNixosHosts = [
    "hadrianus"
    "pius"
    "julius"
    "tiberius"
    "trajanus"
    "pius-unlock-bridge"
    "phoneputer"
    "phoneputer-native"
  ];

  baseHosts = [
    "hadrianus"
    "pius"
    "julius"
    "tiberius"
    "trajanus"
  ];

  impermanentHosts = baseHosts;
  blockyDoqHosts = baseHosts;

  hadrianusTailscaleIPv4 = "100.103.78.39";
  piusTailscaleIPv4 = "100.121.87.116";
  expectedTailnet = "tail01b8d.ts.net";

  # Documented private *.vaz.ovh vhosts intentionally relying on native app auth
  # instead of nginx tailscaleAuth (native mobile/TV clients cannot use browser auth).
  vazOvhAuthAllowlist = [
    "jellyfin.vaz.ovh"
    "home-assistant.pius.vaz.ovh"
    "home-assistant.trajanus.vaz.ovh"
  ];

  allowedSecretModes = [
    "0400"
    "0440"
    "400"
    "440"
    "0600"
    "600"
  ];

  # Expected per-host system keys from secrets/secrets.nix (pius retains its
  # original root@commodus key comment).
  hostSecretKeys = {
    pius = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIKAJul712iSthWHXLAgBh38x4lpjXgsTd2KzlP5Jnf55 root@commodus";
    hadrianus = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIFI1Mcb4pU6+2ZCmS5wBJqb4oLZdcSxryvTOUf9ZLxIU root@hadrianus";
    julius = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAINEIQuRyifNhgbFI8ufu22kcj1Jx8WkTRlpl2HIFGZBZ root@julius";
    trajanus = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIPGoGQXDEcTd0T72g+YRzoQO30E09BvbfD9eBtcl3NRf root@trajanus";
    tiberius = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICX0M2EnM7JcZfCi9w7OkXht64HRRd0/BJxiIGbkSEJg root@tiberius";
    phoneputer = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIKdeg5qEW5tEXXFbsVXJOBXgULiwdZwaX4bYxMTqVOrC root@phoneputer";
    phoneputer-native = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIKdeg5qEW5tEXXFbsVXJOBXgULiwdZwaX4bYxMTqVOrC root@phoneputer";
  };

  hasBastionAllowlist =
    vh:
    let
      allExtra = lib.concatStringsSep "\n" (
        [ (vh.extraConfig or "") ]
        ++ lib.mapAttrsToList (_: loc: loc.extraConfig or "") (vh.locations or { })
      );
    in
    lib.hasInfix "allow ${hadrianusTailscaleIPv4};" allExtra && lib.hasInfix "deny all;" allExtra;

  persistedDirsOf =
    cfg:
    map (d: if builtins.isAttrs d then d.directory else d) (
      cfg.environment.persistence."/persist".directories or [ ]
    );

  # Lightweight isolated evaluation of tiberius-strata so the symmetric GPU-lane
  # conflict clique is verified without re-evaluating full tiberius.
  evalTiberiusStrata = lib.evalModules {
    specialArgs = { inherit pkgs; };
    modules = [
      ../profiles/nixos/strata.nix
      (
        { lib, ... }:
        {
          options = {
            assertions = lib.mkOption {
              type = lib.types.listOf lib.types.anything;
              default = [ ];
            };
            warnings = lib.mkOption {
              type = lib.types.listOf lib.types.str;
              default = [ ];
            };
            hardware.nvidia.package = lib.mkOption {
              type = lib.types.anything;
              default = pkgs.emptyDirectory;
            };
            environment.systemPackages = lib.mkOption {
              type = lib.types.listOf lib.types.anything;
              default = [ ];
            };
            fileSystems = lib.mkOption {
              type = lib.types.attrsOf lib.types.anything;
              default = { };
            };
            systemd.services = lib.mkOption {
              type = lib.types.attrsOf lib.types.anything;
              default = { };
            };
            services.xserver.videoDrivers = lib.mkOption {
              type = lib.types.listOf lib.types.str;
              default = [ "nvidia" ];
            };
            services.logrotate = lib.mkOption {
              type = lib.types.anything;
              default = { };
            };
          };
          config.services.tiberius-strata = {
            enable = true;
            package = pkgs.emptyDirectory;
            mountOptane = false;
            formatOptane = false;
          };
        }
      )
    ];
  };

  hadrianus = hosts.hadrianus.config;
  pius = hosts.pius.config;
  bridge = hosts."pius-unlock-bridge".config;
  tiberius = hosts.tiberius.config;
  trajanus = hosts.trajanus.config;
  air = darwinHosts.air.config;

  # 1. Security & Auth
  securityAuthFailures =
    lib.concatMap (
      name:
      if !(hosts ? ${name}) then
        [ "missing expected NixOS host configuration: ${name}" ]
      else
        let
          c = hosts.${name}.config;
          sshSettings = c.services.openssh.settings or { };
        in
        lib.optional (
          !(lib.all (a: a.assertion) (c.assertions or [ ]))
        ) "${name}: one or more NixOS assertions failed"
        ++ lib.optional (!(c.services.openssh.enable or false)) "${name}: services.openssh must be enabled"
        ++ lib.optional (
          (sshSettings.PasswordAuthentication or true) != false
        ) "${name}: SSH PasswordAuthentication must be false"
        ++ lib.optional (
          (sshSettings.KbdInteractiveAuthentication or true) != false
        ) "${name}: SSH KbdInteractiveAuthentication must be false"
        ++ lib.optional (
          (sshSettings.PermitRootLogin or "prohibit-password") == "yes"
        ) "${name}: SSH PermitRootLogin must not be \"yes\""
        ++ lib.optional (
          (c.users.users.root.openssh.authorizedKeys.keys or [ ]) == [ ]
        ) "${name}: root must declare non-empty SSH authorizedKeys"
        ++ lib.optional (
          !(c.networking.firewall.enable or false)
        ) "${name}: networking.firewall.enable must be true"
    ) expectedNixosHosts
    ++ lib.concatMap (
      name:
      let
        c = hosts.${name}.config;
      in
      lib.optional (c.users.mutableUsers != false) "${name}: users.mutableUsers must be false"
      ++ lib.optional (
        !(c.security.sudo.execWheelOnly or false)
      ) "${name}: security.sudo.execWheelOnly must be true"
      ++ lib.optional (
        (c.systemd.enableEmergencyMode or true) != false
      ) "${name}: systemd.enableEmergencyMode must be false"
      ++ lib.optional (
        (c.boot.kernel.sysctl."kernel.kptr_restrict" or null) != 2
      ) "${name}: kernel.kptr_restrict must be 2"
      ++ lib.optional (
        !(c.system.preSwitchChecks ? detectHostnameChange)
      ) "${name}: system.preSwitchChecks must include detectHostnameChange"
      ++ lib.optional (
        !(c.system.preSwitchChecks ? update-diff)
      ) "${name}: system.preSwitchChecks must include update-diff"
      ++ lib.optional (builtins.any (s: lib.hasInfix "cache.garnix.io" s) (
        c.nix.settings.substituters or [ ]
      )) "${name}: nix.settings.substituters must not reference retired cache.garnix.io"
      ++ lib.optional (builtins.any (s: lib.hasInfix "attic.xuyh0120.win" s) (
        c.nix.settings.substituters or [ ]
      )) "${name}: nix.settings.substituters must not reference retired attic.xuyh0120.win"
    ) baseHosts;

  # 2. Zero Unauthenticated Private Vhosts & Loopback Isolation
  piusLoopbackPorts = [
    {
      name = "open-webui";
      port = pius.services.open-webui.port;
    }
    {
      name = "searx";
      port = pius.services.searx.settings.server.port;
    }
    {
      name = "hindsight";
      port = pius.services.hindsight.port;
    }
    {
      name = "firecrawl";
      port = pius.services.firecrawl.port;
    }
    {
      name = "audiobookshelf";
      port = pius.services.audiobookshelf.port;
    }
    {
      name = "ott-rs.clientApi";
      port = pius.services.ott-rs.clientApi.port;
    }
    {
      name = "ott-rs.web";
      port = pius.services.ott-rs.web.port;
    }
    {
      name = "terreno";
      port = pius.services.terreno.port;
    }
    {
      name = "home-assistant";
      port = pius.cjv.homeAssistant.serverPort;
    }
  ];

  vhostLoopbackFailures =
    lib.concatMap (
      name:
      let
        c = hosts.${name}.config;
        nginxEnabled = c.services.nginx.enable or false;
        tsAuth = c.services.nginx.tailscaleAuth or { };
        tsVhosts = tsAuth.virtualHosts or [ ];
        vhosts = c.services.nginx.virtualHosts or { };
      in
      lib.optionals nginxEnabled (
        lib.optional (
          (tsAuth.enable or false) && (tsAuth.expectedTailnet or "") != expectedTailnet
        ) "${name}: nginx.tailscaleAuth.expectedTailnet must be ${expectedTailnet}"
        ++ lib.concatLists (
          lib.mapAttrsToList (
            vhName: vh:
            let
              isPrivateOvh = vhName == "vaz.ovh" || lib.hasSuffix ".vaz.ovh" vhName;
              allowlisted = builtins.elem vhName vazOvhAuthAllowlist;
            in
            lib.optionals isPrivateOvh (
              lib.optional (!(vh.forceSSL or false)) "${name}: private vhost ${vhName} must set forceSSL = true"
              ++ lib.optional (
                (vh.useACMEHost or null) != "vaz.ovh"
              ) "${name}: private vhost ${vhName} must set useACMEHost = \"vaz.ovh\""
              ++ lib.optional (
                !allowlisted && !(builtins.elem vhName tsVhosts)
              ) "${name}: private vhost ${vhName} must be protected by nginx.tailscaleAuth"
            )
          ) vhosts
        )
      )
    ) expectedNixosHosts
    # Public *.vaz.one vhosts on hadrianus must enforce TLS/ACME; sensitive shares keep basicAuth.
    ++ lib.concatLists (
      lib.mapAttrsToList (
        vhName: vh:
        lib.optionals (lib.hasSuffix ".vaz.one" vhName) (
          lib.optional (!(vh.forceSSL or false)) "hadrianus: ${vhName} must set forceSSL = true"
          ++ lib.optional (
            (vh.useACMEHost or null) != "vaz.one" && !(vh.enableACME or false)
          ) "hadrianus: ${vhName} must use ACME for TLS"
        )
      ) hadrianus.services.nginx.virtualHosts
    )
    ++ lib.optional (
      (hadrianus.services.nginx.virtualHosts."terreno.vaz.one".basicAuthFile or null) == null
    ) "hadrianus: terreno.vaz.one must keep basicAuthFile enabled"
    ++ lib.optional (
      (hadrianus.services.nginx.virtualHosts."lisp.vaz.one".basicAuthFile or null) == null
    ) "hadrianus: lisp.vaz.one must keep basicAuthFile enabled"
    # Bastion-backed *.vaz.one vhosts on pius must restrict access to hadrianus.
    ++ lib.concatLists (
      lib.mapAttrsToList (
        vhName: vh:
        lib.optional (lib.hasSuffix ".vaz.one" vhName && !(hasBastionAllowlist vh))
          "pius: ${vhName} backend vhost must enforce bastion-only allow ${hadrianusTailscaleIPv4}; deny all;"
      ) pius.services.nginx.virtualHosts
    )
    # Loopback-only bindings
    ++ lib.optional (
      pius.services.open-webui.host != "127.0.0.1"
    ) "pius: services.open-webui.host must bind 127.0.0.1"
    ++ lib.optional (
      pius.services.searx.settings.server.bind_address != "127.0.0.1"
    ) "pius: services.searx must bind 127.0.0.1"
    ++ lib.optional (
      pius.services.hindsight.bindAddress != "127.0.0.1"
    ) "pius: services.hindsight must bind 127.0.0.1"
    ++ lib.optional (
      pius.services.firecrawl.bindAddress != "127.0.0.1"
    ) "pius: services.firecrawl must bind 127.0.0.1"
    ++ lib.optional (
      pius.services.audiobookshelf.host != "127.0.0.1"
    ) "pius: services.audiobookshelf must bind 127.0.0.1"
    ++ lib.optional (
      pius.services.ott-rs.clientApi.bindAddress != "127.0.0.1"
      || pius.services.ott-rs.web.bindAddress != "127.0.0.1"
    ) "pius: services.ott-rs clientApi and web must bind 127.0.0.1"
    ++ lib.optional (
      pius.services.terreno.bindAddress != "127.0.0.1"
    ) "pius: services.terreno must bind 127.0.0.1"
    ++ lib.optional (
      !(lib.hasInfix "--host 0.0.0.0" (
        tiberius.systemd.services.tiberius-infer.serviceConfig.ExecStart or ""
      ))
      || !(lib.hasInfix "--port 8080" (
        tiberius.systemd.services.tiberius-infer.serviceConfig.ExecStart or ""
      ))
      || tiberius.services.tiberius-infer.host != "0.0.0.0"
      || tiberius.services.tiberius-infer.port != 8080
    ) "tiberius: tiberius-infer must serve 0.0.0.0:8080 directly"
    ++ lib.optional (
      builtins.elem 8080 (tiberius.networking.firewall.allowedTCPPorts or [ ])
      || !(builtins.elem "tailscale0" (tiberius.networking.firewall.trustedInterfaces or [ ]))
    ) "tiberius: port 8080 must stay tailnet-only via tailscale0 (never in firewall.allowedTCPPorts)"
    ++ lib.optional (
      !(lib.hasPrefix "127.0.0.1:" (trajanus.services.syncthing.guiAddress or ""))
    ) "trajanus: services.syncthing.guiAddress must bind 127.0.0.1"
    ++ lib.optional (builtins.any (l: (l.address or "") == "0.0.0.0") (
      trajanus.services.mosquitto.listeners or [ ]
    )) "trajanus: mosquitto listeners must not bind 0.0.0.0 (tailscale0 exposure)"
    ++ lib.optional (
      builtins.length (lib.unique (map (p: p.port) piusLoopbackPorts))
      != builtins.length piusLoopbackPorts
    ) "pius: loopback backend ports must be pairwise disjoint";

  # 3. Cross-Host Graph Consistency
  hadrianusVhosts = hadrianus.services.nginx.virtualHosts;
  piusVhosts = pius.services.nginx.virtualHosts;
  ottBastionLocations = hadrianusVhosts."ott.vaz.one".locations or { };
  piusMsmtp = pius.programs.msmtp.accounts.default;
  airMachinesText = air.environment.etc."nix/machines".text or "";
  piusKnownKey = tiberius.programs.ssh.knownHosts.pius.publicKey;
  trajanusKnownKey = tiberius.programs.ssh.knownHosts.trajanus.publicKey;

  crossHostFailures =
    # hadrianus bastion <-> pius backends
    lib.optional (
      (hadrianusVhosts."cloud.vaz.one".locations."/".proxyPass or "") != "http://${piusTailscaleIPv4}:80"
      || !(pius.services.nextcloud.enable or false)
      || pius.services.nextcloud.hostName != "cloud.vaz.one"
      || !(builtins.elem hadrianusTailscaleIPv4 (pius.services.nextcloud.settings.trusted_proxies or [ ]))
    ) "bastion<->pius mismatch for cloud.vaz.one / Nextcloud"
    ++ lib.optional (
      (hadrianusVhosts."jellyfin.vaz.one".locations."/".proxyPass or "")
      != "http://${piusTailscaleIPv4}:8096"
      || !(pius.services.jellyfin.enable or false)
    ) "bastion<->pius mismatch for jellyfin.vaz.one"
    ++ lib.optional (
      (hadrianusVhosts."jellyseerr.vaz.one".locations."/".proxyPass or "")
      != "http://${piusTailscaleIPv4}:${toString pius.services.seerr.port}"
      || !(pius.services.seerr.enable or false)
    ) "bastion<->pius mismatch for jellyseerr.vaz.one"
    ++ lib.optional (
      !(lib.hasInfix "Host ${pius.services.ott-rs.internalApi.hostName};" (
        ottBastionLocations."^~ /api/v1/".extraConfig or ""
      ))
      || !(pius.services.ott-rs.internalApi.enable or false)
      || !(builtins.elem hadrianusTailscaleIPv4 (
        pius.services.ott-rs.internalApi.allowedAddresses or [ ]
      ))
    ) "bastion<->pius mismatch for ott.vaz.one / ott-rs internalApi"
    ++ lib.optional (
      (hadrianusVhosts."lisp.vaz.one".locations."/".proxyPass or "") != "http://${piusTailscaleIPv4}:80"
      || !(piusVhosts ? "lisp.vaz.one")
    ) "bastion<->pius mismatch for lisp.vaz.one"
    ++ lib.optional (
      (hadrianusVhosts."terreno.vaz.one".locations."/".proxyPass or "")
      != "http://${piusTailscaleIPv4}:80"
      || !(pius.services.terreno.enable or false)
      || !(piusVhosts ? "terreno.vaz.one")
    ) "bastion<->pius mismatch for terreno.vaz.one"
    # pius msmtp <-> hadrianus mailserver
    ++ lib.optional (
      piusMsmtp.host != hadrianus.mailserver.fqdn || !(hadrianus.mailserver.accounts ? ${piusMsmtp.user})
    ) "pius msmtp relay host/user must match hadrianus mailserver"
    # pius hindsight <-> tiberius infer (direct 4-slot qfn on :8080)
    ++ lib.optional (
      pius.services.hindsight.llmModel != "qwen3.8-flash-next"
      || tiberius.services.tiberius-infer.leaseProxy.enable
      || tiberius.services.tiberius-infer.host != "0.0.0.0"
      || tiberius.services.tiberius-infer.port != 8080
      ||
        pius.services.hindsight.llmBaseUrl
        != "http://tiberius:${toString tiberius.services.tiberius-infer.port}/v1"
    ) "pius hindsight llmModel/llmBaseUrl must match direct 4-slot tiberius-infer qfn on :8080"
    # ZFS backup sources (hadrianus, trajanus) <-> pius target
    ++ lib.optional (
      !(pius.services.zfsBackup.target.enable or false)
    ) "pius must enable services.zfsBackup.target"
    ++
      lib.concatMap
        (
          srcName:
          let
            src = hosts.${srcName}.config;
            expectedTarget = "syncoid@pius:${pius.services.zfsBackup.target.dataset}/${srcName}";
          in
          lib.optional (
            !(src.services.zfsBackup.source.enable or false)
          ) "${srcName}: must enable services.zfsBackup.source"
          ++ lib.optional (
            (src.services.zfsBackup.source.datasets."zroot/safe".target or "") != expectedTarget
          ) "${srcName}: zfsBackup source target must match ${expectedTarget}"
          ++ lib.optional (
            (src.services.zfsBackup.source.targetHosts.pius or "") != piusKnownKey
          ) "${srcName}: zfsBackup targetHosts.pius key must match pius host key"
          ++ lib.optional (
            !(builtins.any (k: lib.hasInfix "syncoid@${srcName}" k) (
              pius.services.zfsBackup.target.sshPublicKeys or [ ]
            ))
          ) "pius: zfsBackup.target.sshPublicKeys must authorize syncoid@${srcName}"
        )
        [
          "hadrianus"
          "trajanus"
        ]
    # air darwin-file-backup <-> pius darwinFileBackups
    ++ lib.optional (
      !(air.launchd.user.agents ? "air-file-backup")
      || !(builtins.elem "air" pius.cjv.storage.pius.darwinFileBackups.hosts)
      || !(lib.hasInfix "backupRoot = \"${pius.cjv.storage.pius.darwinFileBackups.mountpoint}\"" darwinBackupSrc)
    ) "air backup launchd agent and backupRoot must match pius darwinFileBackups"
    # Remote builders (trajanus, pius) <-> clients (tiberius, air)
    ++
      lib.concatMap
        (
          builderName:
          let
            b = hosts.${builderName}.config;
          in
          lib.optional (
            !(b.nix.sshServe.enable or false)
          ) "${builderName}: remote builder must enable nix.sshServe"
          ++ lib.optional (
            (b.nix.settings.secret-key-files or [ ]) == [ ]
          ) "${builderName}: remote builder must configure nix.settings.secret-key-files"
          ++ lib.optional (
            !(builtins.any (k: lib.hasInfix "builder@air" k) (b.nix.sshServe.keys or [ ]))
            || !(builtins.any (k: lib.hasInfix "builder@tiberius" k) (b.nix.sshServe.keys or [ ]))
          ) "${builderName}: nix.sshServe.keys must authorize builder@air and builder@tiberius"
        )
        [
          "trajanus"
          "pius"
        ]
    ++ lib.optional (
      !(builtins.all (
        m:
        builtins.elem m.hostName [
          "trajanus"
          "pius"
        ]
        && (tiberius.programs.ssh.knownHosts ? ${m.hostName})
      ) (tiberius.nix.buildMachines or [ ]))
    ) "tiberius: nix.buildMachines must target known remote builders (trajanus/pius)"
    ++ lib.optional (
      !(lib.hasInfix "nix-ssh@trajanus" airMachinesText)
      || !(lib.hasInfix "nix-ssh@pius" airMachinesText)
      || (air.programs.ssh.knownHosts.pius.publicKey or "") != piusKnownKey
      || (air.programs.ssh.knownHosts.trajanus.publicKey or "") != trajanusKnownKey
    ) "air: /etc/nix/machines and ssh knownHosts must match remote builders (trajanus/pius)"
    # DNS split: blocky-doq hosts + hadrianus unbound
    ++ lib.concatMap (
      name:
      let
        c = hosts.${name}.config;
        resolve = c.services.resolved.settings.Resolve or { };
      in
      lib.optional (!(c.services.blocky.enable or false)) "${name}: services.blocky must be enabled"
      ++ lib.optional (
        !(builtins.elem "--accept-dns=false" (c.services.tailscale.extraSetFlags or [ ]))
      ) "${name}: tailscale.extraSetFlags must pass --accept-dns=false"
      ++ lib.optional (
        !(c.services.resolved.enable or false)
        ||
          (resolve.DNS or [ ]) != [
            "127.0.0.1"
            "::1"
          ]
        || (resolve.FallbackDNS or [ ]) != [ "" ]
      ) "${name}: systemd-resolved must point DNS at loopback with empty FallbackDNS"
    ) blockyDoqHosts
    ++
      lib.optional
        (
          !(hadrianus.services.unbound.enable or false)
          || (hadrianus.services.kresd.enable or false)
          || (hadrianus.services.unbound.settings.server.interface or [ ]) != [ "127.0.0.4" ]
          ||
            (hadrianus.services.blocky.settings.ports.dns or [ ]) != [
              "127.0.0.1:53"
              "[::1]:53"
            ]
          || !(lib.hasInfix "127.0.0.4" (hadrianus.services.rspamd.locals."options.inc".text or ""))
          || !(lib.hasInfix "127.0.0.4" (hadrianus.environment.etc."postfix-resolv.conf".text or ""))
        )
        "hadrianus: unbound (127.0.0.4) must stay disjoint from blocky (127.0.0.1) and wired into rspamd + postfix";

  # 4. Secret Hygiene
  secretHygieneFailures = lib.concatMap (
    name:
    let
      c = hosts.${name}.config;
      secrets = c.age.secrets or { };
      secretPaths = lib.mapAttrsToList (_: s: s.path) secrets;
      hostKey = hostSecretKeys.${name} or null;
    in
    lib.concatLists (
      lib.mapAttrsToList (
        secName: sec:
        let
          fileName = builtins.unsafeDiscardStringContext (builtins.baseNameOf (toString sec.file));
          entry = secretsMap.${fileName} or null;
        in
        lib.optional (
          entry == null
        ) "${name}: age.secrets.${secName} references ${fileName} missing from secrets/secrets.nix"
        ++ lib.optional (
          entry != null && hostKey != null && !(builtins.elem hostKey entry.publicKeys)
        ) "${name}: secrets/secrets.nix does not authorize ${name} for ${fileName}"
        ++ lib.optional (
          !(builtins.elem sec.mode allowedSecretModes)
        ) "${name}: age.secrets.${secName} has overly permissive mode ${sec.mode}"
      ) secrets
    )
    ++ lib.concatLists (
      lib.mapAttrsToList (
        svcName: svc:
        lib.concatLists (
          lib.mapAttrsToList (
            envKey: envVal:
            let
              valStr = toString envVal;
              leaksSecret = builtins.any (sp: lib.hasInfix sp valStr) secretPaths;
            in
            lib.optional (leaksSecret && !(lib.hasSuffix "_FILE" envKey))
              "${name}: systemd.services.${svcName}.environment.${envKey} exposes secret path outside *_FILE variable"
          ) (svc.environment or { })
        )
      ) (c.systemd.services or { })
    )
  ) expectedNixosHosts;

  # 5. Symmetric tiberius GPU-Lane Conflict Clique
  gpuCliqueServices = {
    "tiberius-strata.service" = evalTiberiusStrata.config.systemd.services.tiberius-strata;
    "tiberius-infer.service" = tiberius.systemd.services.tiberius-infer;
    "tiberius-qwen38.service" = tiberius.systemd.services.tiberius-qwen38;
    "tiberius-qwen38-uncensored.service" = tiberius.systemd.services.tiberius-qwen38-uncensored;
  };
  gpuCliqueNames = builtins.attrNames gpuCliqueServices;
  strataLeaseSvc = evalTiberiusStrata.config.systemd.services.tiberius-strata-lease;
  xidWatchText = tiberius.systemd.services.tiberius-gpu-xid-watch.serviceConfig.ExecStart.text or "";
  fanQuietText = tiberius.systemd.services.tiberius-fan-quiet.serviceConfig.ExecStart.text or "";
  tiberiusKernelPatches = map (p: p.name) (tiberius.boot.kernelPatches or [ ]);
  tiberiusHasStockFallback = tiberius.specialisation ? "stock-fallback";
  tiberiusStockFallback =
    if tiberiusHasStockFallback then tiberius.specialisation."stock-fallback".configuration else { };
  tiberiusFallbackKernelPatches = map (p: p.name) (tiberiusStockFallback.boot.kernelPatches or [ ]);
  tiberiusFallbackParams = tiberiusStockFallback.boot.kernelParams or [ ];

  gpuLaneFailures =
    lib.concatMap (
      unitName:
      let
        svc = gpuCliqueServices.${unitName};
        peers = builtins.filter (p: p != unitName) gpuCliqueNames;
      in
      lib.concatMap (
        peer:
        lib.optional (
          !(builtins.elem peer (svc.conflicts or [ ]))
        ) "tiberius GPU clique: ${unitName} missing Conflicts=${peer}"
        ++ lib.optional (
          !(builtins.elem peer (svc.after or [ ]))
        ) "tiberius GPU clique: ${unitName} missing After=${peer}"
      ) peers
    ) gpuCliqueNames
    ++
      lib.optional (tiberius.systemd.services ? tiberius-infer-lease)
        "tiberius: multi-slot tiberius-infer must serve :8080 directly without tiberius-infer-lease.service"
    ++
      lib.optional
        (
          !(builtins.elem "tiberius-strata.service" (strataLeaseSvc.bindsTo or [ ]))
          || !(builtins.elem "tiberius-strata.service" (strataLeaseSvc.partOf or [ ]))
          || !(builtins.elem "tiberius-infer.service" (strataLeaseSvc.conflicts or [ ]))
          || !(builtins.elem "tiberius-infer-lease.service" (strataLeaseSvc.conflicts or [ ]))
          || !(builtins.elem "tiberius-qwen38.service" (strataLeaseSvc.conflicts or [ ]))
          || !(builtins.elem "tiberius-qwen38-uncensored.service" (strataLeaseSvc.conflicts or [ ]))
        )
        "tiberius: tiberius-strata-lease must bind to tiberius-strata and conflict with competing :8080 GPU engines"
    ++
      lib.optional
        (
          !(builtins.elem "tiberius-strata-lease.service" (
            tiberius.systemd.services.tiberius-qwen38.conflicts or [ ]
          ))
          || !(builtins.elem "tiberius-infer-lease.service" (
            tiberius.systemd.services.tiberius-qwen38.conflicts or [ ]
          ))
          || !(builtins.elem "tiberius-strata-lease.service" (
            tiberius.systemd.services.tiberius-qwen38-uncensored.conflicts or [ ]
          ))
          || !(builtins.elem "tiberius-infer-lease.service" (
            tiberius.systemd.services.tiberius-qwen38-uncensored.conflicts or [ ]
          ))
        )
        "tiberius: tiberius-qwen38 units must conflict with tiberius-strata-lease.service and tiberius-infer-lease.service"
    ++ lib.concatMap (
      unitName:
      lib.optional (
        !(lib.hasInfix unitName xidWatchText)
      ) "tiberius: tiberius-gpu-xid-watch must stop ${unitName} on Xid storm"
    ) gpuCliqueNames
    ++ lib.optional (
      tiberius.hardware.nvidia.open != false || tiberius.hardware.nvidia.gsp.enable != false
    ) "tiberius: hardware.nvidia.open and hardware.nvidia.gsp.enable must stay false"
    ++ lib.optional (
      tiberius.hardware.nvidia.modesetting.enable != false
      || tiberius.hardware.nvidia.powerManagement.enable != false
      || (tiberius.hardware.nvidia.moduleParams."nvidia-drm".modeset or 0) != 0
      || (tiberius.hardware.nvidia.moduleParams."nvidia-drm".fbdev or 0) != 0
      || (tiberius.hardware.nvidia.moduleParams.nvidia.NVreg_PreserveVideoMemoryAllocations or 0) != 0
    ) "tiberius: headless hardware.nvidia.modesetting.enable and powerManagement.enable must stay false"
    ++
      lib.optional
        (
          !(lib.hasInfix "/bin/timeout " fanQuietText)
          || !(lib.hasInfix "return 1" fanQuietText)
          || !(lib.hasInfix "if ! gpu=$(gpu_temp)" fanQuietText)
          || !(lib.hasInfix "GPU temperature read failed; restoring automatic fan control" fanQuietText)
        )
        "tiberius: tiberius-fan-quiet must bound nvidia-smi with timeout and fail safe to BMC auto on read error"
    ++ lib.optional (
      tiberius.services.tiberius-strata.formatOptane != false
    ) "tiberius: services.tiberius-strata.formatOptane must stay false"
    ++ lib.optional (
      (tiberius.services.tiberius-infer.kvQuant or "") != "int8"
      || (tiberius.services.tiberius-infer.hcQ8 or false) != true
      || !(lib.hasInfix "--hc-q8" (
        tiberius.systemd.services.tiberius-infer.serviceConfig.ExecStart or ""
      ))
    ) "tiberius: services.tiberius-infer must enable int8 KV and hcQ8 (--hc-q8)"
    # Default infer-tuned promotion & 1-click stock-fallback boot entry
    ++
      lib.optional
        (
          (tiberius.cjv.tiberius.inferTuned or false) != true
          || (tiberius.powerManagement.cpuFreqGovernor or "") != "performance"
          || (tiberius.hardware.turingUnlock.enable or true) != false
          || !(builtins.elem "turing_unlock" (tiberius.boot.initrd.kernelModules or [ ]))
          || !(builtins.elem "fsdax-longterm-pin" tiberiusKernelPatches)
          || !(builtins.elem "numa-emu-explicit-sizes" tiberiusKernelPatches)
          || !(builtins.elem "x86-cascadelake-march" tiberiusKernelPatches)
          || !(builtins.elem "infer-tuned-kconfig" tiberiusKernelPatches)
          || !(builtins.elem "numa=fake=129G,32G:10,21,21,10" (tiberius.boot.kernelParams or [ ]))
          || !(builtins.elem "isolcpus=domain,managed_irq,1-11" (tiberius.boot.kernelParams or [ ]))
          || !(builtins.elem "mitigations=off" (tiberius.boot.kernelParams or [ ]))
          || !(builtins.elem "zfs.zfs_arc_max=2147483648" (tiberius.boot.kernelParams or [ ]))
          || builtins.elem "zfs.zfs_arc_max=8589934592" (tiberius.boot.kernelParams or [ ])
          || !(tiberius.systemd.services ? tiberius-infer-tune)
          || !(builtins.elem "tiberius-infer-tune.service" (
            tiberius.systemd.services.tiberius-infer.after or [ ]
          ))
          || !(builtins.elem "tiberius-infer-tune.service" (
            tiberius.systemd.services.tiberius-infer.wants or [ ]
          ))
          || (tiberius.systemd.services.irqbalance.environment.IRQBALANCE_BANNED_CPULIST or "") != "1-23"
          || (tiberius.systemd.services.tiberius-infer.serviceConfig.NUMAPolicy or "") != "preferred"
          || (tiberius.systemd.services.tiberius-infer.serviceConfig.NUMAMask or "") != "0"
        )
        "tiberius: default boot entry must enable infer-tuned kernel, Zone-A/B NUMA split, isolcpus, 2 GiB ARC cap, custom-kernel turing_unlock, and tiberius-infer-tune"
    ++ lib.optional (
      tiberius.specialisation ? "infer-tuned"
    ) "tiberius: infer-tuned is now the default and must not remain a redundant specialisation"
    ++ lib.optional (
      !tiberiusHasStockFallback
    ) "tiberius: must expose specialisation.stock-fallback as a 1-click stock-kernel boot entry"
    ++ lib.optionals tiberiusHasStockFallback (
      lib.optional (!(lib.all (a: a.assertion) (tiberiusStockFallback.assertions or [ ])))
        "tiberius: specialisation.stock-fallback must pass all NixOS assertions (incl. stock-kernel turingUnlock vermagic)"
      ++
        lib.optional
          (
            (tiberiusStockFallback.cjv.tiberius.inferTuned or true) != false
            || (tiberiusStockFallback.hardware.turingUnlock.enable or false) != true
            || (tiberiusStockFallback.powerManagement.cpuFreqGovernor or "") != "powersave"
            || tiberiusFallbackKernelPatches != [ "fsdax-longterm-pin" ]
            || !(builtins.elem "zfs.zfs_arc_max=8589934592" tiberiusFallbackParams)
            || !(builtins.elem "turing_unlock.targets=0000:17:00.0" tiberiusFallbackParams)
            || !(builtins.elem "transparent_hugepage=madvise" tiberiusFallbackParams)
            || builtins.elem "zfs.zfs_arc_max=2147483648" tiberiusFallbackParams
            || builtins.any (
              p: lib.hasPrefix "isolcpus=" p || lib.hasPrefix "numa=fake=" p
            ) tiberiusFallbackParams
            || builtins.elem "mitigations=off" tiberiusFallbackParams
            || builtins.elem "pcie_aspm=off" tiberiusFallbackParams
            || builtins.elem "nowatchdog" tiberiusFallbackParams
            || (tiberiusStockFallback.systemd.services ? tiberius-infer-tune)
            || builtins.elem "tiberius-infer-tune.service" (
              tiberiusStockFallback.systemd.services.tiberius-infer.after or [ ]
            )
            || (tiberiusStockFallback.systemd.services.irqbalance.environment ? IRQBALANCE_BANNED_CPULIST)
            || !(builtins.elem "stock-fallback" (tiberiusStockFallback.system.nixos.tags or [ ]))
          )
          "tiberius: specialisation.stock-fallback must stay on stock 6.18.54 + fsdax kernel, stock hardware.turingUnlock, powersave, 8 GiB ARC, and zero infer-tuned overrides"
    );

  # 6. Impermanence, OOM & Darwin (air) Guardrails
  statefulPersistenceChecks = c: [
    {
      cond = c.services.tailscale.enable or false;
      dir = "/var/lib/tailscale";
    }
    {
      cond = c.networking.wireless.iwd.enable or false;
      dir = "/var/lib/iwd";
    }
    {
      cond = c.boot.lanzaboote.enable or false;
      dir = "/var/lib/sbctl";
    }
    {
      cond = c.services.fail2ban.enable or false;
      dir = "/var/lib/fail2ban";
    }
    {
      cond = (c.security.acme.certs or { }) != { };
      dir = "/var/lib/acme";
    }
    {
      cond = c.services.postgresql.enable or false;
      dir = "/var/lib/postgresql";
    }
    {
      cond = c.services.nextcloud.enable or false;
      dir = "/var/lib/nextcloud";
    }
    {
      cond = c.services.home-assistant.enable or false;
      dir = "/var/lib/hass";
    }
    {
      cond = c.services.hindsight.enable or false;
      dir = "/var/lib/hindsight";
    }
    {
      cond = c.services.firecrawl.enable or false;
      dir = "/var/lib/firecrawl";
    }
    {
      cond = c.services.open-webui.enable or false;
      dir = "/var/lib/open-webui";
    }
    {
      cond = c.services.samba.enable or false;
      dir = "/var/lib/samba";
    }
    {
      cond = c.services.frigate.enable or false;
      dir = "/var/lib/frigate";
    }
    {
      cond = (c.services.mosquitto.enable or false) && (c.services.mosquitto.persistence or false);
      dir = "/var/lib/mosquitto";
    }
    {
      cond = c.services.flatpak.enable or false;
      dir = "/var/lib/flatpak";
    }
    {
      cond = c.services.jellyfin.enable or false;
      dir = "/var/lib/jellyfin";
    }
    {
      cond = c.services.sonarr.enable or false;
      dir = "/var/lib/sonarr";
    }
    {
      cond = c.services.radarr.enable or false;
      dir = "/var/lib/radarr";
    }
    {
      cond = c.services.bazarr.enable or false;
      dir = "/var/lib/bazarr";
    }
    {
      cond = c.services.prowlarr.enable or false;
      dir = "/var/lib/private/prowlarr";
    }
    {
      cond = c.services.transmission.enable or false;
      dir = "/var/lib/transmission";
    }
    {
      cond = c.services.audiobookshelf.enable or false;
      dir = "/var/lib/audiobookshelf";
    }
    {
      cond = c.mailserver.enable or false;
      dir = "/var/vmail";
    }
    {
      cond = c.mailserver.enable or false;
      dir = "/var/dkim";
    }
    {
      cond = c.mailserver.enable or false;
      dir = "/var/lib/rspamd";
    }
    {
      cond = c.mailserver.enable or false;
      dir = "/var/lib/unbound";
    }
    {
      cond = c.mailserver.enable or false;
      dir = "/var/lib/redis-rspamd";
    }
  ];

  airPostActivation = air.system.activationScripts.postActivation.text or "";
  airCmuxSettings = builtins.fromJSON (
    air.home-manager.users.cjv.home.file.".config/cmux/settings.json".text or "{}"
  );

  impermanenceOomDarwinFailures =
    lib.concatMap (
      name:
      let
        c = hosts.${name}.config;
        bootRbActive = (c.cjv.impermanence.zfsBootRollback.rootDataset or null) != null;
        shutdownRbActive = c.cjv.impermanence.zfsShutdownRollback.enable or false;
        persisted = persistedDirsOf c;
        oomdSystemSlice = (c.systemd.oomd.enable or false) && (c.systemd.oomd.enableSystemSlice or false);
        avoidPref =
          unit: (c.systemd.services.${unit}.serviceConfig.ManagedOOMPreference or null) == "avoid";
      in
      lib.optional (
        !(c.fileSystems."/persist".neededForBoot or false)
      ) "${name}: fileSystems.\"/persist\".neededForBoot must be true"
      ++ lib.optional (
        !(c.environment.persistence."/persist".hideMounts or false)
      ) "${name}: environment.persistence.\"/persist\".hideMounts must be true"
      ++ lib.optional (
        bootRbActive == shutdownRbActive
      ) "${name}: impermanent host must have exactly one active ZFS rollback mode"
      ++ lib.concatMap (
        chk:
        lib.optional (
          chk.cond && !(builtins.elem chk.dir persisted)
        ) "${name}: stateful directory ${chk.dir} must be persisted under /persist"
      ) (statefulPersistenceChecks c)
      ++ lib.optional (
        (c.virtualisation.docker.enable or false)
        && !(lib.hasPrefix "/persist/" (c.virtualisation.docker.daemon.settings.data-root or ""))
      ) "${name}: docker data-root must reside under /persist"
      ++ lib.optionals oomdSystemSlice (
        lib.concatMap
          (
            unit:
            lib.optional (
              !(avoidPref unit)
            ) "${name}: oomd system-slice host must set ManagedOOMPreference = \"avoid\" on ${unit}"
          )
          (
            [
              "sshd"
              "tailscaled"
              "blocky"
            ]
            ++ lib.optional (c.services.nginx.enable or false) "nginx"
            ++ lib.optional (
              (c.services.postgresql.enable or false)
              && (
                (c.services.nextcloud.enable or false)
                || (c.services.hindsight.enable or false)
                || (c.services.firecrawl.enable or false)
              )
            ) "postgresql"
            ++ lib.optionals (c.mailserver.enable or false) [
              "postfix"
              "rspamd"
              "redis-rspamd"
              "dovecot"
            ]
          )
      )
    ) impermanentHosts
    ++ lib.optional (
      !(trajanus.systemd.oomd.enable or false) || !(trajanus.systemd.oomd.enableRootSlice or false)
    ) "trajanus: systemd.oomd must stay enabled on root slice"
    # Darwin (air) guardrails
    ++ lib.optional (
      air.nix.enable != false
    ) "air: nix.enable must remain false (external installer-managed Nix)"
    ++ lib.optional (
      air.homebrew.enableFishIntegration != false
    ) "air: homebrew.enableFishIntegration must remain false (cmux TCC workaround)"
    ++ lib.optional (
      air.homebrew.onActivation.upgrade != false
    ) "air: homebrew.onActivation.upgrade must remain false for reproducible activations"
    ++ lib.optional (
      lib.hasInfix "ln -s" (
        lib.concatStringsSep "\n" (
          builtins.filter (l: lib.hasInfix "cmux.app" l) (lib.splitString "\n" airPostActivation)
        )
      )
      || lib.hasInfix "cp " (
        lib.concatStringsSep "\n" (
          builtins.filter (l: lib.hasInfix "cmux.app" l) (lib.splitString "\n" airPostActivation)
        )
      )
      || lib.hasInfix "install " (
        lib.concatStringsSep "\n" (
          builtins.filter (l: lib.hasInfix "cmux.app" l) (lib.splitString "\n" airPostActivation)
        )
      )
    ) "air: postActivation must never mutate or write inside /Applications/cmux.app"
    ++ lib.optional (
      (airCmuxSettings.app.sendAnonymousTelemetry or true) != false
      || (airCmuxSettings.browser.openTerminalLinksInCmuxBrowser or true) != false
      || (airCmuxSettings.browser.interceptTerminalOpenCommandInCmuxBrowser or true) != false
    ) "air: cmux/settings.json must keep telemetry and link hijacking disabled";

  # 7. Closure Diet & Firmware Isolation Guardrails
  closureDietFailures =
    lib.optional (
      hadrianus.hardware.enableRedistributableFirmware != false
    ) "hadrianus: hardware.enableRedistributableFirmware must stay false (QEMU guest)"
    ++
      lib.optional
        (
          (hadrianus.nix.registry or { }) != { }
          || (hadrianus.nix.nixPath or [ ]) != [ ]
          || (hadrianus.environment.etc."channels/nixpkgs".enable or true) != false
        )
        "hadrianus: nix.registry, nix.nixPath, and /etc/channels/nixpkgs must stay disabled to keep nixpkgs sources out of closure"
    ++
      lib.optional
        (
          bridge.hardware.enableRedistributableFirmware != false
          || bridge.hardware.wirelessRegulatoryDatabase != true
        )
        "pius-unlock-bridge: must disable redistributable firmware bundle while keeping wirelessRegulatoryDatabase enabled"
    ++
      lib.optional ((bridge.nix.registry or { }) != { } || (bridge.nix.nixPath or [ ]) != [ ])
        "pius-unlock-bridge: nix.registry and nix.nixPath must stay empty to keep nixpkgs source out of closure";

  failures =
    securityAuthFailures
    ++ vhostLoopbackFailures
    ++ crossHostFailures
    ++ secretHygieneFailures
    ++ gpuLaneFailures
    ++ impermanenceOomDarwinFailures
    ++ closureDietFailures;
in
{
  fleet-invariants-eval =
    if failures == [ ] then
      pkgs.runCommand "fleet-invariants-eval" { } ''
        touch "$out"
      ''
    else
      throw (lib.concatStringsSep "; " failures);
}
