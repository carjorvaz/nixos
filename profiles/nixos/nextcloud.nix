{
  config,
  lib,
  pkgs,
  ...
}:

# Backup notes:
# - https://docs.nextcloud.com/server/latest/admin_manual/maintenance/backup.html
# - https://docs.nextcloud.com/server/latest/admin_manual/maintenance/restore.html
# - /var/lib/nextcloud must be owned by nextcloud (sudo chown -R nextcloud: /var/lib/nextcloud)
let
  domain = "cloud.vaz.one";
  nextcloudOccHelpers = with pkgs; [
    ffmpeg
    procps
    which
  ];
in
{
  # STATE: still requires running after deploying
  # # chown -R nextcloud: /var/lib/nextcloud
  # # chown -R nextcloud: /persist/var/lib/nextcloud
  services = {
    nextcloud = {
      enable = true;
      package = pkgs.nextcloud35; # Major upgrades require an app compatibility review.
      hostName = domain;
      database.createLocally = true;
      configureRedis = true;

      maxUploadSize = "16G";
      https = true;
      appstoreEnable = false;
      fastcgiTimeout = 300;

      extraAppsEnable = true;
      extraApps =
        let
          packagedApps = config.services.nextcloud.package.packages.apps;
          cameraRawPreviewsApp =
            (pkgs.fetchNextcloudApp {
              appName = "camerarawpreviews";
              appVersion = "1.3.0";
              url = "https://github.com/ariselseng/camerarawpreviews/releases/download/v1.3.0/camerarawpreviews_nextcloud.tar.gz";
              hash = "sha256-SQ7bu80hoZimfxMjx/7h6fgSIF9NpZ9I0GdzqrXtZCU=";
              license = "agpl3Only";
              description = "Preview and show camera RAW files in Nextcloud";
              homepage = "https://github.com/ariselseng/camerarawpreviews";
            }).overrideAttrs
              (old: {
                # The bundled x86_64 RAW fallback needs the NixOS loader and C++
                # runtime; drop the foreign-arch binary before autoPatchelfHook.
                nativeBuildInputs = (old.nativeBuildInputs or [ ]) ++ [ pkgs.autoPatchelfHook ];
                buildInputs = (old.buildInputs or [ ]) ++ [ pkgs.stdenv.cc.cc.lib ];
                postPatch = (old.postPatch or "") + ''
                  rm -f bin/rs-fallback-linux-aarch64
                '';
                phases = old.phases ++ [ "fixupPhase" ];
              });
        in
        {
          inherit (packagedApps)
            calendar
            cookbook
            contacts
            cospend
            mail
            memories
            news
            notes
            previewgenerator # Useful on its own; required by Memories when enabled
            tasks
            ;

          camerarawpreviews = cameraRawPreviewsApp;
        };

      settings = {
        default_phone_region = "PT";
        overwriteprotocol = "https";
        trusted_proxies = [ "100.103.78.39" ];
        mail_smtpmode = "sendmail";
        mail_sendmailmode = "pipe";
        maintenance_window_start = 2;

        # App-registered providers (e.g. camerarawpreviews) register separately;
        # declare the core providers including HEIC and video thumbnails, and cap
        # generated preview dimensions to keep preview cache size bounded.
        enabledPreviewProviders = [
          "OC\\Preview\\BMP"
          "OC\\Preview\\GIF"
          "OC\\Preview\\HEIC"
          "OC\\Preview\\JPEG"
          "OC\\Preview\\Krita"
          "OC\\Preview\\MarkDown"
          "OC\\Preview\\Movie"
          "OC\\Preview\\OpenDocument"
          "OC\\Preview\\PNG"
          "OC\\Preview\\TXT"
          "OC\\Preview\\WebP"
          "OC\\Preview\\XBitmap"
        ];
        preview_max_x = 2048;
        preview_max_y = 2048;

        # Memories binary paths (exiftool, ffmpeg, ffprobe, go-vod) are hardcoded
        # by nixpkgs's memories-paths.diff; keep runtime and Intel VAAPI flags
        # declarative here.
        "memories.db.triggers.fcu" = true;
        "memories.gis_type" = 2;
        "memories.vod.disable" = false;
        "memories.vod.vaapi" = true;
        "memories.vod.vaapi.low_power" = true;
      };

      config = {
        dbtype = "pgsql";
      };

      phpOptions = {
        # NixOS sets memory_limit = maxUploadSize (16G), which allows a single
        # runaway PHP worker to pressure this oomd-monitored shared host. Keep
        # 16G upload_max_filesize/post_max_size while bounding worker RAM.
        memory_limit = lib.mkForce "2G";
        # Nextcloud 35 + enabled apps ships >20k PHP files (nixpkgs default is 10000).
        "opcache.interned_strings_buffer" = "64";
        "opcache.max_accelerated_files" = "32531";
        "opcache.memory_consumption" = "256";
      };
    };

    phpfpm.pools.nextcloud.phpEnv.LIBVA_DRIVER_NAME = "iHD";

    # Restrict the cleartext :80 Nextcloud vhost to the hadrianus bastion over
    # Tailscale (and loopback) so LAN peers cannot bypass TLS termination.
    nginx.virtualHosts.${domain}.extraConfig = ''
      allow 100.103.78.39;
      allow 127.0.0.1;
      deny all;
    '';

    homer.entries = [
      {
        name = "Nextcloud";
        subtitle = "Cloud storage";
        url = "https://${domain}";
        logo = "/assets/icons/nextcloud.svg";
        group = "productivity";
      }
    ];
  };

  # Preview and media CLI tools needed on PATH (php-fpm env[PATH] uses
  # /run/current-system/sw/bin for OC\Preview\Movie; Memories binaries are
  # pinned directly inside nixpkgs's memories package).
  environment.systemPackages = with pkgs; [
    exiftool
    ffmpeg
    imagemagick
  ];

  users.users.nextcloud.extraGroups = [
    "render"
    "video"
  ];

  environment.persistence."/persist".directories = [
    {
      directory = "/var/lib/nextcloud";
      user = "nextcloud";
      group = "nextcloud";
    }
    "/var/lib/postgresql"
  ];

  # Some apps shell out during `occ` maintenance/activation steps, and
  # previewgenerator runs `OC\Preview\Movie` under nextcloud-cron. Expose only
  # the Intel VAAPI render node to phpfpm-nextcloud for Memories go-vod.
  systemd.services = {
    nextcloud-cron.path = nextcloudOccHelpers;
    nextcloud-setup = {
      path = nextcloudOccHelpers;
      postStart = ''
        ${config.services.nextcloud.occ}/bin/nextcloud-occ app:disable app_api
      '';
    };
    nextcloud-update-db.path = nextcloudOccHelpers;
    phpfpm-nextcloud.serviceConfig = {
      PrivateDevices = lib.mkForce false;
      DevicePolicy = "closed";
      DeviceAllow = [ "/dev/dri/renderD128 rw" ];
    };
  };
}
