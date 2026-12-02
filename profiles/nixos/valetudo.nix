_:
let
  domain = "valetudo.trajanus.vaz.ovh";
  robotHost = "192.168.1.140";
  lanAddress = "192.168.1.2";
  mqttListener = address: {
    inherit address;
    port = 1883;
    omitPasswordAuth = true;
    settings.allow_anonymous = true;
    acl = [
      "topic readwrite valetudo/#"
      "topic readwrite homeassistant/#"
      "topic readwrite homie/#"
    ];
  };
in
{
  services = {
    nginx = {
      tailscaleAuth = {
        enable = true;
        virtualHosts = [ domain ];
      };
      virtualHosts.${domain} = {
        forceSSL = true;
        useACMEHost = "vaz.ovh";
        locations."/" = {
          proxyPass = "http://${robotHost}:80";
          proxyWebsockets = true;
        };
      };
    };

    # Apartment-local broker for Valetudo -> Home Assistant discovery/state.
    # Bind only to the apartment LAN address (for the robot) and loopback (for
    # local Home Assistant) so anonymous MQTT is never reachable on tailscale0.
    mosquitto = {
      enable = true;
      persistence = true;
      listeners = [
        (mqttListener lanAddress)
        (mqttListener "127.0.0.1")
      ];
    };

    homer.entries = [
      {
        name = "Valetudo";
        subtitle = "Dreame X40 Ultra";
        url = "https://${domain}";
        group = "home";
      }
    ];
  };

  networking.firewall.interfaces.enp103s0f4u1.allowedTCPPorts = [ 1883 ];

  environment.persistence."/persist".directories = [
    {
      directory = "/var/lib/mosquitto";
      user = "mosquitto";
      group = "mosquitto";
      mode = "0700";
    }
  ];
}
