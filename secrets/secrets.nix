let
  piusSystem = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIKAJul712iSthWHXLAgBh38x4lpjXgsTd2KzlP5Jnf55 root@commodus";
  hadrianusSystem = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIFI1Mcb4pU6+2ZCmS5wBJqb4oLZdcSxryvTOUf9ZLxIU root@hadrianus";
  juliusSystem = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAINEIQuRyifNhgbFI8ufu22kcj1Jx8WkTRlpl2HIFGZBZ root@julius";
  trajanusSystem = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIPGoGQXDEcTd0T72g+YRzoQO30E09BvbfD9eBtcl3NRf root@trajanus";
  tiberiusSystem = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICX0M2EnM7JcZfCi9w7OkXht64HRRd0/BJxiIGbkSEJg root@tiberius";
  phoneputerSystem = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIKdeg5qEW5tEXXFbsVXJOBXgULiwdZwaX4bYxMTqVOrC root@phoneputer";
  systems = [
    piusSystem
    hadrianusSystem
    juliusSystem
    trajanusSystem
    tiberiusSystem
  ];

  airUser = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIKabE30sEDKJPK6Oq5zHn80qyakDSMqG3Y5tAfcUs2c9 cjv@air";
  trajanusUser = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIF+Oo/MZBaS2tWj8/QGYFnYSnXT8i9AaTE4dJs4TRSUr cjv@trajanus";
  users = [
    airUser
    trajanusUser
  ];
in
{
  "cjvHashedPassword.age".publicKeys = systems ++ users;
  "phoneputerIwdMacSeed.age".publicKeys = [ phoneputerSystem ] ++ users;
  "phoneputerWirelessPrimary.age".publicKeys = [ phoneputerSystem ] ++ users;
  "phoneputerWirelessSecondary.age".publicKeys = [ phoneputerSystem ] ++ users;
  "piusInitrdHostKey.age".publicKeys = [
    piusSystem
  ]
  ++ users;
  "hadrianusInitrdHostKey.age".publicKeys = [
    hadrianusSystem
  ]
  ++ users;
  "trajanusInitrdHostKey.age".publicKeys = [
    trajanusSystem
  ]
  ++ users;
  "juliusInitrdHostKey.age".publicKeys = [
    juliusSystem
  ]
  ++ users;
  "frigateRtspEnv.age".publicKeys = [
    juliusSystem
  ]
  ++ users;
  "mailCarlosHashedPassword.age".publicKeys = [
    hadrianusSystem
  ]
  ++ users;
  "mailMafaldaHashedPassword.age".publicKeys = [
    hadrianusSystem
  ]
  ++ users;
  "mailPiusPassword.age".publicKeys = [
    piusSystem
  ]
  ++ users;
  "mailPiusHashedPassword.age".publicKeys = [
    hadrianusSystem
  ]
  ++ users;
  "nextcloud-admin-pass.age".publicKeys = [
    piusSystem
  ]
  ++ users;
  "ovh.age".publicKeys = [
    piusSystem
    hadrianusSystem
    juliusSystem
    trajanusSystem
  ]
  ++ users;

  # olx-scraper (webhook/URL pairs, see flake.nix for format)
  "olx-scraper-config.age".publicKeys = [
    piusSystem
  ]
  ++ users;

  # Telegram API credentials and peer IDs shared by pius services
  "piusTelegramEnv.age".publicKeys = [
    piusSystem
  ]
  ++ users;

  # Bearer token for ott-rs's loopback client API on pius
  "ottTvClientApiToken.age".publicKeys = [
    piusSystem
  ]
  ++ users;

  # Hindsight API raw bearer token on pius
  "hindsightApiToken.age".publicKeys = [ piusSystem ] ++ users;

  # Brave Search API key (omp web_search, etc.)
  "brave-search-api-key.age".publicKeys = users;

  # Terreno web app credentials
  "terrenoEnv.age".publicKeys = [
    piusSystem
  ]
  ++ users;
  "terrenoHtpasswd.age".publicKeys = [
    hadrianusSystem
  ]
  ++ users;

  # Private Lisp corpus share credential
  "lispCorpusShareHtpasswd.age".publicKeys = [
    piusSystem
    hadrianusSystem
  ]
  ++ users;
  "lispCorpusSharePassword.age".publicKeys = [
    piusSystem
    hadrianusSystem
  ]
  ++ users;

  # Rustab Firefox AMO signing credentials
  "rustabWebExtCredentials.age".publicKeys = [
    trajanusSystem
  ]
  ++ users;

  # Recyclarr API keys for Radarr/Sonarr
  "radarrApiKey.age".publicKeys = [
    piusSystem
  ]
  ++ users;
  "sonarrApiKey.age".publicKeys = [
    piusSystem
  ]
  ++ users;

  # Syncoid SSH keys for ZFS replication
  "syncoidTrajanusKey.age".publicKeys = [
    trajanusSystem
  ]
  ++ users;
  "syncoidHadrianusKey.age".publicKeys = [
    hadrianusSystem
  ]
  ++ users;

  # Umami analytics session signing secret
  "umamiAppSecret.age".publicKeys = [
    hadrianusSystem
  ]
  ++ users;

  # Offline recovery copies of Secure Boot signing keys
  "piusSecureBootKeys.age".publicKeys = users;
  "juliusSecureBootKeys.age".publicKeys = users;
}
