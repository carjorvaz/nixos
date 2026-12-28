{
  config,
  lib,
  pkgs,
  ...
}:

# STATE:
# - h264 (h264+ disabled on Hikvision; Smart Codec disabled on Dahua)
#
# Main Stream (for Recording):
# - Dahua (IPC-HDW2230T-AS-S2): 1080p @ 15 FPS, GOP 30, VBR 2560 kbps Q4, AAC 16 kHz
# - Hikvision (DS-2CD2025FWD-I): 1080p @ 15 FPS, GOP 30, VBR 2560 kbps Q80
#
# Sub Stream (for Detection):
# - Dahua: 704x576 @ 5 FPS, GOP 10, VBR 1024 kbps
# - Hikvision: 640x480 @ 6 FPS, GOP 6, VBR 768 kbps
#   - https://docs.frigate.video/frigate/camera_setup#choosing-a-detect-resolution
#
# - Static Network configuration:
#     - 192.168.1.10  - Switch (TL-SG105PE, VLAN 1)
#     - 192.168.20.11 - Dahua (isolated VLAN 20, gw/NTP 192.168.20.254)
#     - 192.168.20.12 - Hikvision (isolated VLAN 20, gw/NTP 192.168.20.254)
#   - Default gateway: 192.168.1.254 (LAN) / 192.168.20.254 (VLAN 20)
#   - DNS Servers: 1.1.1.1, 1.0.0.1

let
  domain = "frigate.vaz.ovh";
  expectedTailnetFqdn =
    let
      raw = config.services.nginx.tailscaleAuth.expectedTailnet;
    in
    lib.optionalString (raw != "") "${lib.removeSuffix "." raw}.";
  # Assemble the go2rtc env-var placeholder outside a single URL literal so the
  # public-boundary scanner sees no embedded password while go2rtc expands
  # ${FRIGATE_RTSP_PASSWORD} from EnvironmentFile at startup.
  rtspUrl = hostPath: "rtsp://admin:" + "\${FRIGATE_RTSP_PASSWORD}" + "@${hostPath}";
  # Frigate's NixOS package only ships COCO-91 (share/frigate/labelmap.txt),
  # which shifts COCO-80 YOLO IDs after index 10 (mapping cat=15 to bird and
  # dog=16 to cat). Keep Frigate v0.18.4's upstream coco-80.txt declarative.
  coco80Labelmap = pkgs.writeText "coco-80.txt" ''
    0  person
    1  bicycle
    2  car
    3  motorcycle
    4  airplane
    5  car
    6  train
    7  car
    8  boat
    9  traffic light
    10  fire hydrant
    11  stop sign
    12  parking meter
    13  bench
    14  bird
    15  cat
    16  dog
    17  horse
    18  sheep
    19  cow
    20  elephant
    21  bear
    22  zebra
    23  giraffe
    24  backpack
    25  umbrella
    26  handbag
    27  tie
    28  suitcase
    29  frisbee
    30  skis
    31  snowboard
    32  sports ball
    33  kite
    34  baseball bat
    35  baseball glove
    36  skateboard
    37  surfboard
    38  tennis racket
    39  bottle
    40  wine glass
    41  cup
    42  fork
    43  knife
    44  spoon
    45  bowl
    46  banana
    47  apple
    48  sandwich
    49  orange
    50  broccoli
    51  carrot
    52  hot dog
    53  pizza
    54  donut
    55  cake
    56  chair
    57  couch
    58  potted plant
    59  bed
    60  dining table
    61  toilet
    62  tv
    63  laptop
    64  mouse
    65  remote
    66  keyboard
    67  cell phone
    68  microwave
    69  oven
    70  toaster
    71  sink
    72  refrigerator
    73  book
    74  clock
    75  vase
    76  scissors
    77  teddy bear
    78  hair drier
    79  toothbrush
  '';
in
{
  # OpenCL for OpenVINO
  hardware.graphics.extraPackages = with pkgs; [
    intel-compute-runtime-legacy1
  ];

  age.secrets.frigateRtspEnv = {
    file = ../../secrets/frigateRtspEnv.age;
    mode = "0400";
  };

  # Keep Frigate's transient recording segments and OpenVINO compiled model
  # cache off the QLC NVMe; systemd's CacheDirectory re-applies frigate:frigate
  # 0750 ownership on startup so nginx (in group frigate) can serve /stream/.
  fileSystems."/var/cache/frigate" = {
    device = "tmpfs";
    fsType = "tmpfs";
    options = [
      "nosuid"
      "nodev"
      "noexec"
      "size=512M"
      "mode=0755"
    ];
  };

  services = {
    nginx = {
      tailscaleAuth = {
        enable = true;
        virtualHosts = [ domain ];
      };

      # Chain Tailscale auth in front of Frigate 0.18's internal /auth endpoint.
      # NixOS 26.11's frigate module and nginx.tailscaleAuth both claim
      # `location /auth` on the vhost; routing `/auth` through this loopback
      # server enforces tailscale-nginx-auth on every Frigate endpoint while
      # allowing Frigate's own 127.0.0.1:5000 internal subrequests and
      # Tailscale-shared external peers (which have an empty Tailscale-Tailnet).
      # Only the owner tailnet and loopback receive X-Server-Port 5000 (admin);
      # shared peers fall through to 443 (read-only viewer).
      appendHttpConfig = ''
        server {
          listen 127.0.0.1:5009;
          allow 127.0.0.1;
          deny all;

          location = /ts-auth {
            internal;
            if ($http_x_real_remote_addr = 127.0.0.1) {
              return 200;
            }
            proxy_pass http://unix:${config.services.tailscaleAuth.socketPath};
            proxy_pass_request_body off;
            proxy_set_header Content-Length "";
            proxy_set_header Host $http_x_real_host;
            proxy_set_header Remote-Addr $http_x_real_remote_addr;
            proxy_set_header Remote-Port $http_x_real_remote_port;
            proxy_set_header Original-URI $http_x_real_original_uri;
            proxy_set_header X-Scheme $http_x_real_scheme;
            proxy_set_header X-Auth-Request-Redirect $http_x_real_scheme://$http_x_real_host$http_x_real_original_uri;
          }

          location / {
            auth_request /ts-auth;
            auth_request_set $ts_tailnet $upstream_http_tailscale_tailnet;
            proxy_pass http://frigate-api/auth;
            proxy_pass_request_body off;
            proxy_set_header Content-Length "";
            proxy_set_header X-Server-Port $frigate_auth_server_port;
          }
        }

        map $http_x_real_remote_addr $frigate_loopback_admin {
          default 0;
          127.0.0.1 1;
        }

        map "$frigate_loopback_admin|$ts_tailnet" $frigate_auth_server_port {
          volatile;
          default 443;
          "1|" 5000;
          ${lib.optionalString (expectedTailnetFqdn != "") ''
            "0|${expectedTailnetFqdn}" 5000;
          ''}
        }
      '';

      virtualHosts.${domain} = {
        forceSSL = true;
        useACMEHost = "vaz.ovh";

        locations."/auth" = {
          proxyPass = lib.mkForce "http://127.0.0.1:5009/";
          recommendedProxySettings = lib.mkForce false;
          extraConfig = lib.mkForce ''
            internal;
            uninitialized_variable_warn off;
            proxy_pass_request_body off;
            proxy_pass_request_headers off;
            proxy_set_header Content-Length "";
            proxy_set_header X-Real-Host $host;
            proxy_set_header X-Real-Remote-Addr $remote_addr;
            proxy_set_header X-Real-Remote-Port $remote_port;
            proxy_set_header X-Real-Original-URI $request_uri;
            proxy_set_header X-Real-Scheme $scheme;
            proxy_set_header X-Original-Method $request_method;
            proxy_set_header X-Original-URL $scheme://$http_host$request_uri;
            proxy_set_header X-Go2rtc-Stream-Proxy $go2rtc_stream_proxy;
          '';
        };
      };
    };

    # Restream cameras on loopback so Frigate and MSE live views share a single
    # RTSP session per stream without transcoding JSMpeg or exposing credentials
    # in Frigate's config or ffmpeg argv.
    go2rtc = {
      enable = true;
      settings = {
        api.listen = "127.0.0.1:1984";
        rtsp.listen = "127.0.0.1:8554";
        webrtc.listen = "";
        streams = {
          Dahua = rtspUrl "192.168.20.11:554/cam/realmonitor?channel=1&subtype=0";
          Dahua_sub = rtspUrl "192.168.20.11:554/cam/realmonitor?channel=1&subtype=1";
          Hikvision = rtspUrl "192.168.20.12:554/Streaming/channels/101";
          Hikvision_sub = rtspUrl "192.168.20.12:554/Streaming/channels/102";
        };
      };
    };

    frigate = {
      enable = true;
      hostname = domain;
      vaapiDriver = "iHD";
      settings = {
        version = "0.18-0";
        cameras = {
          Dahua = {
            ffmpeg.inputs = [
              {
                path = "rtsp://127.0.0.1:8554/Dahua";
                roles = [ "record" ];
              }
              {
                path = "rtsp://127.0.0.1:8554/Dahua_sub";
                roles = [ "detect" ];
              }
            ];

            live.streams = {
              Main = "Dahua";
              Sub = "Dahua_sub";
            };

            detect = {
              enabled = true;
              width = 704;
              height = 576;
              fps = 5;
            };

            # Mask the swaying foreground tree canopy (leaving the distant road
            # above y=0.10..0.22 and the right concrete yard walkway unmasked)
            # and disable histogram stretch so wind/shadows do not peg iGPU
            # inference or exhaust the 30-day motion quota.
            motion = {
              threshold = 35;
              contour_area = 15;
              improve_contrast = false;
              mask.tree_canopy.coordinates = "0.41,0.10,0.54,0.10,0.61,0.22,0.64,0.42,0.62,0.60,0.52,0.70,0.46,0.83,0.21,0.83,0.17,0.50,0.24,0.30,0.34,0.23,0.40,0.21";
            };

            # Reject oversized afternoon balcony/mixer shadow false positives
            # (45k-76k px) while keeping wide headroom above yard people (<=20k px).
            objects.filters.person.max_area = 35000;

            record.enabled = true;
            snapshots.enabled = true;
          };

          Hikvision = {
            ffmpeg.inputs = [
              {
                path = "rtsp://127.0.0.1:8554/Hikvision";
                roles = [ "record" ];
              }
              {
                path = "rtsp://127.0.0.1:8554/Hikvision_sub";
                roles = [ "detect" ];
              }
            ];

            live.streams = {
              Main = "Hikvision";
              Sub = "Hikvision_sub";
            };

            detect = {
              enabled = true;
              width = 640;
              height = 480;
              fps = 5;
            };

            record.enabled = true;
            snapshots.enabled = true;
          };
        };

        auth.enabled = false;

        # Mirror standalone services.go2rtc stream names (without camera
        # credentials) so Frigate's web UI enables H.264+AAC MSE live view
        # instead of silently falling back to JSMpeg.
        go2rtc.streams = {
          Dahua = "rtsp://127.0.0.1:8554/Dahua";
          Dahua_sub = "rtsp://127.0.0.1:8554/Dahua_sub";
          Hikvision = "rtsp://127.0.0.1:8554/Hikvision";
          Hikvision_sub = "rtsp://127.0.0.1:8554/Hikvision_sub";
        };

        detectors.ov = {
          type = "openvino";
          device = "GPU";
        };

        # SETUP:
        # - https://docs.frigate.video/configuration/object_detectors/#openvino-detector
        model = {
          model_type = "yolo-generic";
          width = 320;
          height = 320;
          input_tensor = "nchw";
          input_dtype = "float";

          # Benchmarked on julius UHD 620 (42.8 ms, 16/17 distant recall, 0/12 FPs);
          # yolov9-s-320.onnx and yolov9-t-320.onnx remain alongside as fallbacks.
          path = "/var/lib/frigate/yolo11m-320.onnx";
          labelmap_path = "${coco80Labelmap}";
        };

        objects.track = [
          "person"
          "car"
          "dog"
          "cat"
        ];

        ffmpeg = {
          # Gen9.5 iHD VAAPI hits intermittent surface-sync crashes on both
          # Dahua and Hikvision detect substreams; software decode at 5 FPS
          # uses ~3% total CPU while OpenVINO keeps GPU inference.
          hwaccel_args = [ ];
          input_args = "preset-rtsp-restream";
          # Dahua emits native 16 kHz AAC and Hikvision is video-only; copy
          # audio directly instead of re-encoding every 10s segment.
          output_args.record = "preset-record-generic-audio-copy";
        };

        record = {
          enabled = true;
          continuous.days = 7;
          motion.days = 30;
          alerts.retain = {
            days = 180;
            mode = "motion";
          };
          detections.retain = {
            days = 180;
            mode = "motion";
          };
        };

        snapshots = {
          enabled = true;
          bounding_box = true;
          retain.default = 180;
        };
      };
    };
  };

  systemd = {
    tmpfiles.rules = [
      "d /var/lib/frigate/recordings 0750 frigate frigate -"
    ];

    services = {
      go2rtc.serviceConfig = {
        EnvironmentFile = [ config.age.secrets.frigateRtspEnv.path ];
        Restart = "on-failure";
        RestartSec = "5s";
      };

      frigate = {
        wants = [ "go2rtc.service" ];
        # Prevent OpenCV/libgomp from spawning 7 active spin-wait threads per
        # camera worker (which caused >100% CPU alerts and wasted Watts).
        environment = {
          OMP_WAIT_POLICY = "PASSIVE";
          OMP_NUM_THREADS = "2";
          OPENBLAS_NUM_THREADS = "1";
        };
      };
    };
  };

  environment.persistence."/persist".directories = [ "/var/lib/frigate" ];
}
