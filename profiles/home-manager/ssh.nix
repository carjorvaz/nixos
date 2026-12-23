_:

{
  programs.ssh = {
    enable = true;
    enableDefaultConfig = false;

    settings =
      let
        serverConf = {
          User = "root";
          SetEnv = {
            TERM = "xterm-256color";
          };
        };
      in
      {
        hadrianus = serverConf;
        julius = serverConf;
        julius-unlock = {
          HostName = "192.168.1.1";
          Port = 2222;
          User = "root";
          ProxyJump = "root@100.104.69.120";
          HostKeyAlias = "julius-initrd";
          StrictHostKeyChecking = "yes";
          IdentitiesOnly = "yes";
        };
        pius = serverConf;
        trajanus = serverConf;
      };
  };
}
