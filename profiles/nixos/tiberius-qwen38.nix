{
  config,
  lib,
  pkgs,
  ...
}:

# Parked Qwen3.8-27B vLLM fallback lanes for tiberius (never started at boot;
# manually switchable with `systemctl start tiberius-qwen38`). Conflicts with
# tiberius-strata.service so only one engine holds the 22 GB RTX 2080 Ti.
let
  cfg = config.services.tiberius-qwen38;

  qwenRuntimeRoot = "/persist/qwen38-sm75";
  qwenPackage = pkgs.qwen38-sm75.override {
    nvidiaPackage = config.hardware.nvidia.package;
  };
  modelAlias = "qwen3.8-27b";
  qwenPort = 8080;

  qwenWarmupPrefillBody = pkgs.writeText "qwen-warmup-prefill.json" (
    builtins.toJSON {
      model = modelAlias;
      messages = [
        {
          role = "user";
          content = builtins.concatStringsSep " " (
            lib.genList (_: "alpha bravo charlie delta echo foxtrot golf hotel india juliet") 200
          );
        }
      ];
      max_tokens = 1;
      chat_template_kwargs.enable_thinking = false;
    }
  );

  qwenWarmupBody = pkgs.writeText "qwen-warmup.json" (
    builtins.toJSON {
      model = modelAlias;
      messages = [
        {
          role = "user";
          content = "Write a Python function that squares each integer in a list.";
        }
      ];
      max_tokens = 64;
      chat_template_kwargs.enable_thinking = false;
    }
  );

  qwenWarmup = ''
    set -eu
    url="http://127.0.0.1:${toString qwenPort}/v1/chat/completions"
    until ${pkgs.curl}/bin/curl -fs -m 5 -o /dev/null "http://127.0.0.1:${toString qwenPort}/health"; do
      ${pkgs.coreutils}/bin/sleep 5
    done
    ${pkgs.curl}/bin/curl -fsS -m 1200 -o /dev/null \
      -H Content-Type:application/json --data @${qwenWarmupPrefillBody} "$url"
    ${pkgs.curl}/bin/curl -fsS -m 1200 -o /dev/null \
      -H Content-Type:application/json --data @${qwenWarmupBody} "$url"
  '';
in
{
  options.services.tiberius-qwen38 = {
    enable = lib.mkEnableOption "parked Qwen3.8-27B vLLM fallback lanes on tiberius";
  };

  config = lib.mkIf cfg.enable {
    assertions = [
      {
        assertion = builtins.elem "nvidia" config.services.xserver.videoDrivers;
        message = "services.tiberius-qwen38 requires the NVIDIA driver (services.xserver.videoDrivers must include \"nvidia\").";
      }
    ];

    environment.systemPackages = [ qwenPackage ];

    systemd.services = {
      tiberius-qwen38-prepare = {
        description = "Prepare the pinned Qwen3.8 Turing runtime and checkpoints";
        wants = [ "network-online.target" ];
        after = [ "network-online.target" ];
        unitConfig.WantsMountsFor = [ qwenRuntimeRoot ];
        serviceConfig = {
          Type = "oneshot";
          RemainAfterExit = true;
          ExecStart = "${qwenPackage}/bin/qwen38-sm75-prepare ${qwenRuntimeRoot}";
          TimeoutStartSec = "infinity";
          MemoryHigh = "2G";
          MemoryMax = "3G";
          MemorySwapMax = "512M";
          UMask = "0077";
        };
      };

      tiberius-qwen38-uncensored-prepare = {
        description = "Prepare the optional uncensored Qwen3.8 checkpoint";
        wants = [ "network-online.target" ];
        after = [
          "network-online.target"
          "tiberius-qwen38-prepare.service"
        ];
        requires = [ "tiberius-qwen38-prepare.service" ];
        unitConfig.WantsMountsFor = [ "/data" ];
        serviceConfig = {
          Type = "oneshot";
          RemainAfterExit = true;
          ExecStart = "${qwenPackage}/bin/qwen38-sm75-prepare-uncensored ${qwenRuntimeRoot}";
          TimeoutStartSec = "infinity";
          MemoryHigh = "512M";
          MemoryMax = "1G";
          MemorySwapMax = "256M";
          UMask = "0077";
        };
      };

      tiberius-qwen38-uncensored = {
        description = "Qwen3.8-27B uncensored on the RTX 2080 Ti (alternative lane)";
        conflicts = [
          "tiberius-infer.service"
          "tiberius-infer-lease.service"
          "tiberius-qwen38.service"
          "tiberius-ninfer.service"
          "tiberius-strata.service"
          "tiberius-strata-lease.service"
        ];
        requires = [ "tiberius-qwen38-uncensored-prepare.service" ];
        after = [
          "tiberius-qwen38-uncensored-prepare.service"
          "nvidia-persistenced.service"
          "tiberius-infer.service"
          "tiberius-infer-lease.service"
          "tiberius-ninfer.service"
          "tiberius-qwen38.service"
          "tiberius-strata.service"
          "tiberius-strata-lease.service"
        ];
        unitConfig = {
          WantsMountsFor = [
            qwenRuntimeRoot
            "/data"
          ];
          StartLimitIntervalSec = 600;
          StartLimitBurst = 5;
        };
        environment = {
          QWEN_RUNTIME_ROOT = qwenRuntimeRoot;
          OMP_NUM_THREADS = "1";
          VLLM_GDN_DECODE_KERNEL = "triton";
          FLA_TRIL_PRECISION = "ieee";
          VLLM_USE_FLASHINFER_SAMPLER = "0";
          FLASHINFER_DISABLE_VERSION_CHECK = "1";
          VLLM_SPEC_DECODE_ATTN = "1";
          VLLM_SPEC_DECODE_ATTN_QMAX = "8";
          VLLM_DRAFT_TOPK_TOPP = "1";
          MTP_DRAFT_VOCAB = "1";
          PYTORCH_ALLOC_CONF = "expandable_segments:True";
          VLLM_ENGINE_STALL_SENTINEL_S = "120";
          VLLM_MTP_LOOKUP = "1";
        };
        serviceConfig = {
          Type = "exec";
          EnvironmentFile = "-${qwenRuntimeRoot}/serve.env";
          ExecStart = "${qwenPackage}/bin/qwen38-sm75-serve ${
            lib.escapeShellArgs [
              "/persist/qwen38-sm75/models/uncensored"
              "--served-model-name"
              modelAlias
              "--host"
              "0.0.0.0"
              "--port"
              (toString qwenPort)
              "--dtype"
              "float16"
              "--language-model-only"
              "--attention-backend"
              "TRITON_ATTN"
              "--kv-cache-dtype"
              "int4_per_token_head"
              "--mamba-cache-dtype"
              "float16"
              "--mamba-ssm-cache-dtype"
              "float16"
              "--kv-cache-memory"
              "5905580032"
              "--max-model-len"
              "262144"
              "--max-num-seqs"
              "1"
              "--max-num-batched-tokens"
              "2048"
              "--enable-prefix-caching"
              "--prefix-match-unit"
              "16"
              "--mamba-cache-mode"
              "align"
              "--speculative-config"
              (builtins.toJSON {
                method = "mtp";
                num_speculative_tokens = 4;
                draft_sample_method = "probabilistic";
                attention_backend = "TRITON_ATTN";
              })
              "--compilation-config"
              (builtins.toJSON {
                mode = "VLLM_COMPILE";
                cudagraph_mode = "FULL_AND_PIECEWISE";
                max_cudagraph_capture_size = 8;
                custom_ops = [
                  "+rms_norm"
                  "+silu_and_mul"
                ];
              })
              "--async-scheduling"
              "--load-format"
              "runai_streamer"
              "--model-loader-extra-config"
              (builtins.toJSON {
                memory_limit = 1610612736;
                concurrency = 2;
              })
              "--default-chat-template-kwargs"
              (builtins.toJSON { reasoning_effort = "medium"; })
              "--reasoning-parser"
              "qwen3"
              "--enable-auto-tool-choice"
              "--tool-call-parser"
              "qwen3_coder"
              "--enable-prompt-tokens-details"
              "--sse-keep-alive-interval"
              "30"
            ]
          }";
          Restart = "on-failure";
          RestartSec = "15s";
          TimeoutStopSec = "30s";
          LimitMEMLOCK = "infinity";
          MemoryHigh = "5G";
          MemoryMax = "6G";
          MemorySwapMax = "1G";
          UMask = "0077";
        };
      };

      tiberius-qwen38 = {
        description = "Qwen3.8-27B on the RTX 2080 Ti (vLLM)";
        wantedBy = lib.mkForce [ ];
        conflicts = [
          "tiberius-infer.service"
          "tiberius-infer-lease.service"
          "tiberius-ninfer.service"
          "tiberius-qwen38-uncensored.service"
          "tiberius-strata.service"
          "tiberius-strata-lease.service"
        ];
        requires = [ "tiberius-qwen38-prepare.service" ];
        after = [
          "tiberius-qwen38-prepare.service"
          "nvidia-persistenced.service"
          "tiberius-infer.service"
          "tiberius-infer-lease.service"
          "tiberius-ninfer.service"
          "tiberius-qwen38-uncensored.service"
          "tiberius-strata.service"
          "tiberius-strata-lease.service"
        ];
        unitConfig = {
          WantsMountsFor = [ qwenRuntimeRoot ];
          StartLimitIntervalSec = 600;
          StartLimitBurst = 5;
        };
        environment = {
          QWEN_RUNTIME_ROOT = qwenRuntimeRoot;
          OMP_NUM_THREADS = "1";
          VLLM_GDN_DECODE_KERNEL = "triton";
          FLA_TRIL_PRECISION = "ieee";
          VLLM_USE_FLASHINFER_SAMPLER = "0";
          FLASHINFER_DISABLE_VERSION_CHECK = "1";
          VLLM_SPEC_DECODE_ATTN = "1";
          VLLM_SPEC_DECODE_ATTN_QMAX = "8";
          MTP_DRAFT_VOCAB = "1";
          VLLM_DRAFT_TOPK_TOPP = "1";
          PYTORCH_ALLOC_CONF = "expandable_segments:True";
          VLLM_ENGINE_STALL_SENTINEL_S = "120";
          VLLM_MTP_LOOKUP = "1";
        };
        serviceConfig = {
          Type = "exec";
          EnvironmentFile = "-${qwenRuntimeRoot}/serve.env";
          ExecStart = "${qwenPackage}/bin/qwen38-sm75-serve ${
            lib.escapeShellArgs [
              "${qwenRuntimeRoot}/models/target"
              "--served-model-name"
              modelAlias
              "--host"
              "0.0.0.0"
              "--port"
              (toString qwenPort)
              "--dtype"
              "float16"
              "--language-model-only"
              "--attention-backend"
              "TRITON_ATTN"
              "--kv-cache-dtype"
              "int4_per_token_head"
              "--mamba-cache-dtype"
              "float16"
              "--mamba-ssm-cache-dtype"
              "float16"
              "--kv-cache-memory"
              "5905580032"
              "--max-model-len"
              "262144"
              "--max-num-seqs"
              "1"
              "--max-num-batched-tokens"
              "4096"
              "--enable-prefix-caching"
              "--prefix-match-unit"
              "16"
              "--mamba-cache-mode"
              "align"
              "--speculative-config"
              (builtins.toJSON {
                method = "mtp";
                num_speculative_tokens = 4;
                draft_sample_method = "probabilistic";
                attention_backend = "TRITON_ATTN";
              })
              "--compilation-config"
              (builtins.toJSON {
                mode = "VLLM_COMPILE";
                cudagraph_mode = "FULL_AND_PIECEWISE";
                max_cudagraph_capture_size = 8;
                custom_ops = [
                  "+rms_norm"
                  "+silu_and_mul"
                ];
              })
              "--async-scheduling"
              "--load-format"
              "runai_streamer"
              "--model-loader-extra-config"
              (builtins.toJSON {
                memory_limit = 1610612736;
                concurrency = 2;
              })
              "--default-chat-template-kwargs"
              (builtins.toJSON { reasoning_effort = "medium"; })
              "--reasoning-parser"
              "qwen3"
              "--enable-auto-tool-choice"
              "--tool-call-parser"
              "qwen3_coder"
              "--enable-prompt-tokens-details"
              "--sse-keep-alive-interval"
              "30"
            ]
          }";
          Restart = "on-failure";
          RestartSec = "15s";
          TimeoutStopSec = "30s";
          LimitMEMLOCK = "infinity";
          MemoryHigh = "5G";
          MemoryMax = "6G";
          MemorySwapMax = "1G";
          UMask = "0077";
        };
      };

      tiberius-qwen38-warmup = {
        description = "Warm the Qwen speculative inference graph";
        wantedBy = [ "tiberius-qwen38.service" ];
        after = [ "tiberius-qwen38.service" ];
        bindsTo = [ "tiberius-qwen38.service" ];
        partOf = [ "tiberius-qwen38.service" ];
        script = qwenWarmup;
        serviceConfig = {
          Type = "oneshot";
          RemainAfterExit = true;
          TimeoutStartSec = "25min";
          DynamicUser = true;
          NoNewPrivileges = true;
          PrivateTmp = true;
          ProtectHome = true;
          ProtectSystem = "strict";
        };
      };
    };
  };
}
