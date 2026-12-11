{
  config,
  lib,
  pkgs,
  ...
}:

# tiberius-infer (NemoChonk-Nano, Muse-Glimmer-30B, Qwen3.8-Flash-Next,
# Qwen4-35B-A3B, DeepSeek-V4.1-Flash, and Hy4-Flash) systemd service module
# serving multi-slot OpenAI/Anthropic endpoints directly, with single-source
# declarative presets and zero-reboot `ti-switch <preset>`.
let
  cfg = config.services.tiberius-infer;
  absPathPattern = "^/[^[:space:]]+$";

  hy4DraftModes = [
    "off"
    "dfly2"
  ];

  dsv41DraftModes = [
    "off"
    "suffix"
    "dspark"
    "hybrid"
  ];

  qfnDraftModes = [
    "off"
    "auto"
    "suffix"
    "dflash2"
  ];

  qwen435bDraftModes = [
    "off"
    "auto"
    "mtp"
    "suffix"
    "dflash2"
  ];

  nemochonkDraftModes = [
    "off"
    "mtp"
  ];

  museDraftModes = [
    "off"
    "dflash2"
  ];

  inkling2DraftModes = [
    "off"
    "dspark"
  ];

  hy4Specs = {
    sq128 = {
      strataPath = "/optane-pool/models/hy4-flash/Hy4-Flash-SQ-128.strata";
      profilePath = "/optane-pool/hy4-expert-profile.bin";
      prefillCpuFrac = "0.75";
      vcacheDecay = "0.985";
      draftPresets = {
        off = {
          vramExpertsMib = "15360";
          vcacheFrac = "0.94";
          vcacheMaxSwaps = "1";
          extraDraftArgs = [
            "--draft"
            "off"
          ];
        };
        dfly2 = {
          vramExpertsMib = "15360";
          vcacheFrac = "0.94";
          vcacheMaxSwaps = "1";
          extraDraftArgs = [
            "--draft"
            "dfly2"
            "--dfly-max-k"
            "5"
            "--dfly-conf"
            "0.40"
          ];
        };
      };
    };
    sq96 = {
      strataPath = "/optane-pool/models/hy4-flash/Hy4-Flash-SQ-96.strata";
      profilePath = "/optane-pool/hy4-sq96-expert-profile.bin";
      prefillCpuFrac = "0.68";
      vcacheDecay = "0.985";
      draftPresets = {
        off = {
          vramExpertsMib = "15360";
          vcacheFrac = "0.95";
          vcacheMaxSwaps = "1";
          extraDraftArgs = [
            "--draft"
            "off"
          ];
        };
        dfly2 = {
          vramExpertsMib = "15360";
          vcacheFrac = "0.95";
          vcacheMaxSwaps = "1";
          extraDraftArgs = [
            "--draft"
            "dfly2"
            "--dfly-max-k"
            "5"
            "--dfly-conf"
            "0.40"
          ];
        };
      };
    };
  };

  dsv41Spec = {
    ggufPath = "/optane-pool/models/dsv41-1214-iq2xxs/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00007.gguf";
    profilePath = "/optane-pool/dsv41-1214-iq2xxs-expert-profile.bin";
    dsparkDefaultPath = "/optane-pool/models/dsv41-1214-dspark/DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.gguf";
    loraDefaultPath = "/data/models/dsv41-1214-lora/DeepSeek-V4.1-Flash-1214-Uncensored-LoRA.gguf";
    prefillPcieFrac = "0.40";
    # Wave D8/D9b P1_PIN00 FSDAX tuning (active across all draft modes).
    baseEnv = {
      TI_DSV41_BACKING_STORAGE = "dax";
      TI_DSV41_R4_DAX_CAP_MIB = "122880";
      TI_DSV41_R4_ZONE_A_RESERVE_MIB = "3072";
      TI_DSV41_R4_PREWARM_MIB = "122880";
      TI_DSV41_R4_PREWARM_MS = "60000";
      TI_DSV41_R4_BG_PREWARM_MIB = "122880";
      TI_DSV41_R4_IQ1M_NOLUT = "0";
      TI_DSV41_R4_IQ1M_NOLUT_MAX_EXPERTS = "0";
      TI_DSV41_VRAM_CAP_MIB = "21150";
      TI_DSV41_VCACHE_R4_DMA = "1";
      TI_DSV41_VCACHE_R4_PIN_MIB = "0";
      TI_DSV41_VCACHE_PIN_HOT_FRAC = "0.0";
      TI_DSV41_VCACHE_ADMIT_MIN = "1.5";
      TI_DSV41_VCACHE_MAX_SWAPS = "4";
      TI_DSV41_VCACHE_EMA_DECAY = "0.985";
      TI_DSV41_DECODE_MT_PCIE_FRAC = "0.0";
      TI_DSV41_PREFILL_HOT_PROMOTE = "1";
    };
    dsparkEnv = {
      TI_DSV41_R4_DSPARK_RESERVE_MIB = "4096";
      TI_DSV41_DSPARK_PROFILE = "1";
    };
  };

  qwen4Specs = {
    qfn = {
      ggufPath = "/optane-pool/models/qwen38-gsq-rco/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf";
      profilePath = "/optane-pool/qfn-expert-profile.bin";
      dflash2DefaultPath = "/optane-pool/dflash2/qwen3.8-flash-next-dflash2.q4_0-selq4.pack";
      modelId = "qwen3.8-flash-next";
      prefillPcieFrac = "0.75";
      env = {
        TI_QWEN4_CPU_R4 = "1";
        TI_QWEN4_R4_EAGER = "1";
        TI_QWEN4_CPU_WARM = "1";
        TI_QWEN4_OPT_GPU_SOA = "1";
        TI_QWEN4_PREFILL_SPARSE_CPU = "1";
        TI_QWEN4_DFLASH2_ASYNC_INGEST = "1";
        TI_QWEN4_PREFILL_ASYNC_PROMOTE = "1";
      };
    };
    qwen4-35b = {
      ggufPath = "/optane-pool/models/qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_S.gguf";
      profilePath = null;
      dflash2DefaultPath = "/optane-pool/dflash2/qwen4-35b-a3b-dflash2.q4_0-selq4.pack";
      modelId = "qwen4-35b-a3b";
      prefillPcieFrac = null;
      env = {
        TI_QWEN4_OPT_GPU_SOA = "1";
      };
    };
  };

  nemochonkSpecs = {
    nemochonk-nano = {
      ggufPath = "/optane/models/nemochonk-nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf";
      profilePath = "/optane-pool/nemochonk-expert-profile.bin";
      loraDefaultPath = "/optane/models/nemochonk-nano/NemoChonk-Nano-95B-A7B-Heretic-r3-LoRA.gguf";
      loraDefaultAlias = "nemochonk-nano-uncensored";
      modelId = "nemochonk-nano-95b";
    };
    nemochonk-heretic = {
      ggufPath = "/data/models/nemochonk-nano-heretic/NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE-00001-of-00002.gguf";
      profilePath = "/optane-pool/nemochonk-expert-profile.bin";
      loraDefaultPath = null;
      loraDefaultAlias = null;
      modelId = "nemochonk-nano-95b-heretic";
    };
    nemochonk-flash = {
      ggufPath = "/optane-pool/models/nemochonk-flash-422b/NemoChonk-Flash-422B-A24B-Preview-MXFP4_MOE-00001-of-00007.gguf";
      profilePath = "/optane-pool/nemochonk-flash-expert-profile.bin";
      loraDefaultPath = null;
      loraDefaultAlias = null;
      modelId = "nemochonk-flash-422b";
    };
  };

  museSpec = {
    ggufPath = "/optane/models/muse-glimmer-30b/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf";
    dflash2DefaultPath = "/optane/models/muse-glimmer-30b/dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf";
    modelId = "muse-glimmer-30b";
  };

  inkling2Spec = {
    ggufPath = "/optane-pool/models/inkling2-mini/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf";
    dsparkDefaultPath = "/optane-pool/models/inkling2-mini/dspark-Inkling-2-Mini-Q8_0.gguf";
    modelId = "inkling-2-mini";
  };

  modelFlags =
    model:
    let
      isDsv41 = model == "dsv41";
      isQfn = model == "qfn";
      isQwen435b = model == "qwen4-35b";
      isQwen4 = isQfn || isQwen435b;
      isNemoChonkNano = model == "nemochonk-nano";
      isNemoChonkHeretic = model == "nemochonk-heretic";
      isNemoChonkFlash = model == "nemochonk-flash";
      isNemoChonk = isNemoChonkNano || isNemoChonkHeretic || isNemoChonkFlash;
      isMuse = model == "muse-glimmer-30b";
      isInkling2 = model == "inkling2-mini";
      isHy4 = !isDsv41 && !isQwen4 && !isNemoChonk && !isMuse && !isInkling2;
    in
    {
      inherit
        isDsv41
        isQfn
        isQwen435b
        isQwen4
        isNemoChonkNano
        isNemoChonkHeretic
        isNemoChonkFlash
        isNemoChonk
        isMuse
        isInkling2
        isHy4
        ;
    };

  mountsForPaths =
    paths:
    lib.unique (
      lib.concatMap (
        p:
        lib.optional (lib.hasPrefix "/optane/" p) "/optane"
        ++ lib.optional (lib.hasPrefix "/optane-pool/" p) "/optane-pool"
        ++ lib.optional (lib.hasPrefix "/data/" p) "/data"
      ) (builtins.filter (p: p != null) paths)
    );

  # Single-source preset renderer shared by the boot `tiberius-infer.service`
  # unit and every zero-reboot `ti-switch <preset>` systemd drop-in.
  mkPresetSpec =
    p:
    let
      f = modelFlags p.model;
      selectedHy4 = hy4Specs.${if f.isHy4 then p.model else "sq128"};
      selectedHy4Draft =
        selectedHy4.draftPresets.${
          if builtins.hasAttr p.draftMode selectedHy4.draftPresets then p.draftMode else "off"
        };
      selectedQwen4 = qwen4Specs.${if f.isQwen4 then p.model else "qfn"};
      selectedNemoChonk = nemochonkSpecs.${if f.isNemoChonk then p.model else "nemochonk-nano"};

      dsv41GgufPath = if p.ggufPath != null then p.ggufPath else dsv41Spec.ggufPath;
      dsv41ProfilePath =
        if p.expertProfilePath != null then p.expertProfilePath else dsv41Spec.profilePath;
      qwen4GgufPath = if p.ggufPath != null then p.ggufPath else selectedQwen4.ggufPath;
      qwen4ProfilePath =
        if p.expertProfilePath != null then p.expertProfilePath else selectedQwen4.profilePath;
      nemochonkGgufPath = if p.ggufPath != null then p.ggufPath else selectedNemoChonk.ggufPath;
      nemochonkProfilePath =
        if p.expertProfilePath != null then p.expertProfilePath else selectedNemoChonk.profilePath;
      museGgufPath = if p.ggufPath != null then p.ggufPath else museSpec.ggufPath;
      inkling2GgufPath = if p.ggufPath != null then p.ggufPath else inkling2Spec.ggufPath;

      usesDspark =
        (
          f.isDsv41
          && builtins.elem p.draftMode [
            "dspark"
            "hybrid"
          ]
        )
        || (f.isInkling2 && p.draftMode == "dspark");
      usesMuseDflash2 = f.isMuse && p.draftMode == "dflash2" && p.dflash2Path != null;
      qwen4MtpDraftLen = if p.draftMode == "off" then 0 else p.mtpDraftLen;
      nemochonkMtpDraftLen = if p.draftMode == "off" then 0 else p.mtpDraftLen;

      loraArgs = lib.optionals (p.loraPath != null) (
        [
          "--lora"
          p.loraPath
        ]
        ++ lib.optionals (p.loraAlias != null) [
          "--lora-alias"
          p.loraAlias
        ]
        ++ lib.optionals (p.loraDefaultScale != 1.0) [
          "--lora-default-scale"
          (toString p.loraDefaultScale)
        ]
        ++ lib.optional p.loraIncludeExperts "--lora-include-experts"
      );

      referencedPaths =
        if f.isDsv41 then
          [
            dsv41GgufPath
            dsv41ProfilePath
            (if usesDspark then p.dsparkGgufPath else null)
            p.loraPath
          ]
        else if f.isQwen4 then
          [
            qwen4GgufPath
            (if f.isQfn then qwen4ProfilePath else null)
            p.dflash2Path
          ]
        else if f.isNemoChonk then
          [
            nemochonkGgufPath
            nemochonkProfilePath
            p.loraPath
          ]
        else if f.isMuse then
          [
            museGgufPath
            (if usesMuseDflash2 then p.dflash2Path else null)
          ]
        else if f.isInkling2 then
          [
            inkling2GgufPath
            (if usesDspark then p.dsparkGgufPath else null)
          ]
        else
          [
            selectedHy4.strataPath
            p.engramPath
            selectedHy4.profilePath
          ];

      environment = {
        LD_LIBRARY_PATH = "${config.hardware.nvidia.package}/lib";
      }
      // lib.optionalAttrs (p.cpuSpinUs != null) {
        TI_CPU_SPIN_US = toString p.cpuSpinUs;
      }
      // lib.optionalAttrs f.isDsv41 (
        dsv41Spec.baseEnv
        // {
          TI_DSV41_THREADS = toString p.threads;
          TI_DSV41_CPU_THREADS = toString p.threads;
          TI_DSV41_SPEC_MODE = p.draftMode;
          TI_DSV41_SPEC_REGIME = p.specRegime;
        }
        // lib.optionalAttrs usesDspark dsv41Spec.dsparkEnv
        // lib.optionalAttrs (usesDspark && p.dsparkGgufPath != null) {
          TI_DSV41_DSPARK_GGUF = p.dsparkGgufPath;
        }
      )
      // lib.optionalAttrs f.isQwen4 (
        selectedQwen4.env
        // {
          TI_QWEN4_SPEC_MODE = p.draftMode;
        }
      )
      // lib.optionalAttrs (f.isNemoChonk && p.zoneACapMib != null) {
        TI_NEMOCHONK_ZONE_A_CAP_MIB = toString p.zoneACapMib;
      }
      // lib.optionalAttrs (f.isNemoChonk && p.zoneAReserveMib != null) {
        TI_NEMOCHONK_ZONE_A_RESERVE_MIB = toString p.zoneAReserveMib;
      }
      // lib.optionalAttrs f.isMuse (
        {
          TI_MUSE_CUDA_GRAPHS = "1";
        }
        // lib.optionalAttrs usesMuseDflash2 {
          TI_MUSE_ADAPTIVE_DFLASH2 = "1";
        }
      );

      execStartPre =
        if f.isDsv41 then
          [
            "${pkgs.coreutils}/bin/test -f ${lib.escapeShellArg dsv41GgufPath}"
            "${pkgs.coreutils}/bin/test -f ${lib.escapeShellArg dsv41ProfilePath}"
          ]
          ++ lib.optional (
            usesDspark && p.dsparkGgufPath != null
          ) "${pkgs.coreutils}/bin/test -f ${lib.escapeShellArg p.dsparkGgufPath}"
          ++ lib.optional (
            p.loraPath != null
          ) "${pkgs.coreutils}/bin/test -f ${lib.escapeShellArg p.loraPath}"
        else if f.isQwen4 then
          [
            "${pkgs.coreutils}/bin/test -f ${lib.escapeShellArg qwen4GgufPath}"
          ]
          ++ lib.optional (
            f.isQfn && qwen4ProfilePath != null
          ) "${pkgs.coreutils}/bin/test -f ${lib.escapeShellArg qwen4ProfilePath}"
          ++ lib.optional (
            p.dflash2Path != null
          ) "${pkgs.coreutils}/bin/test -e ${lib.escapeShellArg p.dflash2Path}"
        else if f.isNemoChonk then
          [
            "${pkgs.coreutils}/bin/test -f ${lib.escapeShellArg nemochonkGgufPath}"
          ]
          ++ lib.optional (
            nemochonkProfilePath != null
          ) "${pkgs.coreutils}/bin/test -f ${lib.escapeShellArg nemochonkProfilePath}"
          ++ lib.optional (
            p.loraPath != null
          ) "${pkgs.coreutils}/bin/test -f ${lib.escapeShellArg p.loraPath}"
        else if f.isMuse then
          [
            "${pkgs.coreutils}/bin/test -f ${lib.escapeShellArg museGgufPath}"
          ]
          ++ lib.optional usesMuseDflash2 "${pkgs.coreutils}/bin/test -f ${lib.escapeShellArg p.dflash2Path}"
        else if f.isInkling2 then
          [
            "${pkgs.coreutils}/bin/test -f ${lib.escapeShellArg inkling2GgufPath}"
          ]
          ++ lib.optional (
            usesDspark && p.dsparkGgufPath != null
          ) "${pkgs.coreutils}/bin/test -f ${lib.escapeShellArg p.dsparkGgufPath}"
        else
          [
            "${pkgs.coreutils}/bin/test -f ${lib.escapeShellArg selectedHy4.strataPath}"
            "${pkgs.coreutils}/bin/test -f ${lib.escapeShellArg p.engramPath}"
            "${pkgs.coreutils}/bin/test -f ${lib.escapeShellArg selectedHy4.profilePath}"
          ];

      execArgs =
        (
          if f.isDsv41 then
            [
              "${p.package}/bin/ti-server"
              "--gguf"
              dsv41GgufPath
              "--model-id"
              "deepseek-v4.1-flash"
              "--expert-profile"
              dsv41ProfilePath
              "--threads"
              (toString p.threads)
              "--max-slots"
              (toString p.maxSlots)
              "--max-kv-tokens"
              (toString p.maxKvTokens)
              "--prefill-chunk"
              "4096"
              "--prefill-pcie-frac"
              dsv41Spec.prefillPcieFrac
              "--think-wrap-frac"
              (toString p.thinkWrapFrac)
            ]
            ++ loraArgs
          else if f.isQwen4 then
            [
              "${p.package}/bin/ti-server"
              "--gguf"
              qwen4GgufPath
              "--model-id"
              selectedQwen4.modelId
            ]
            ++ lib.optionals (f.isQfn && qwen4ProfilePath != null) [
              "--expert-profile"
              qwen4ProfilePath
            ]
            ++ [
              "--threads"
              (toString p.threads)
              "--max-slots"
              (toString p.maxSlots)
              "--max-context"
              (toString p.maxContext)
              "--kv-quant"
              p.kvQuant
              (if p.kvGrow then "--kv-grow" else "--no-kv-grow")
              (if p.hcQ8 then "--hc-q8" else "--no-hc-q8")
            ]
            ++ lib.optional p.qsaKvHost "--qsa-kv-host"
            ++ lib.optional p.kvRot "--kv-rot"
            ++ [
              "--mtp-draft-len"
              (toString qwen4MtpDraftLen)
            ]
            ++ lib.optionals (p.dflash2Path != null) [
              "--dflash2"
              p.dflash2Path
              "--dflash2-max-k"
              (toString p.dflash2MaxK)
            ]
            ++ [
              "--prefill-chunk"
              "16384"
            ]
            ++ lib.optionals (selectedQwen4.prefillPcieFrac != null) [
              "--prefill-pcie-frac"
              selectedQwen4.prefillPcieFrac
              "--decode-pcie-auto"
            ]
            ++ [
              "--think-wrap-frac"
              (toString p.thinkWrapFrac)
            ]
          else if f.isNemoChonk then
            [
              "${p.package}/bin/ti-server"
              "--nemochonk-gguf"
              nemochonkGgufPath
              "--model-id"
              selectedNemoChonk.modelId
            ]
            ++ lib.optionals (nemochonkProfilePath != null) [
              "--expert-profile"
              nemochonkProfilePath
            ]
            ++ [
              (
                if p.trunkQ4k then
                  "--trunk-q4k"
                else if p.trunkQ8 then
                  "--trunk-q8"
                else
                  "--no-trunk-q8"
              )
              "--threads"
              (toString p.threads)
              "--max-slots"
              (toString p.maxSlots)
              "--max-context"
              (toString p.maxContext)
              "--kv-quant"
              p.kvQuant
              "--mtp-draft-len"
              (toString nemochonkMtpDraftLen)
            ]
            ++ lib.optional p.layerMajorPrefill "--layer-major-prefill"
            ++ lib.optional p.arenaExcl "--arena-excl"
            ++ lib.optionals (p.cachePrior != null) [
              "--cache-prior"
              p.cachePrior
            ]
            ++ lib.optionals (p.vramCapMib != null) [
              "--vram-cap-mib"
              (toString p.vramCapMib)
            ]
            ++ loraArgs
            ++ [
              "--think-wrap-frac"
              (toString p.thinkWrapFrac)
            ]
          else if f.isMuse then
            [
              "${p.package}/bin/ti-server"
              "--muse-gguf"
              museGgufPath
            ]
            ++ lib.optionals usesMuseDflash2 [
              "--dflash2-gguf"
              p.dflash2Path
            ]
            ++ [
              "--model-id"
              museSpec.modelId
              "--threads"
              (toString p.threads)
              "--max-slots"
              (toString p.maxSlots)
              "--max-context"
              (toString p.maxContext)
              "--kv-quant"
              p.kvQuant
            ]
            ++ lib.optionals (p.vramCapMib != null) [
              "--vram-cap-mib"
              (toString p.vramCapMib)
            ]
            ++ [
              "--think-wrap-frac"
              (toString p.thinkWrapFrac)
            ]
          else if f.isInkling2 then
            [
              "${p.package}/bin/ti-server"
              "--inkling2-gguf"
              inkling2GgufPath
            ]
            ++ lib.optionals (usesDspark && p.dsparkGgufPath != null) [
              "--inkling2-dspark-gguf"
              p.dsparkGgufPath
            ]
            ++ [
              "--model-id"
              inkling2Spec.modelId
              "--threads"
              (toString p.threads)
              "--max-slots"
              (toString p.maxSlots)
              "--max-context"
              (toString p.maxContext)
            ]
            ++ lib.optionals (p.vramCapMib != null) [
              "--vram-cap-mib"
              (toString p.vramCapMib)
            ]
            ++ [
              "--think-wrap-frac"
              (toString p.thinkWrapFrac)
            ]
          else
            [
              "${p.package}/bin/ti-server"
              "--strata"
              selectedHy4.strataPath
              "--engram"
              p.engramPath
              "--expert-profile"
              selectedHy4.profilePath
              "--preload-experts"
              "--threads"
              (toString p.threads)
              "--vram-experts-mib"
              selectedHy4Draft.vramExpertsMib
              "--vcache-frac"
              selectedHy4Draft.vcacheFrac
              "--vcache-decay"
              selectedHy4.vcacheDecay
              "--vcache-max-swaps"
              selectedHy4Draft.vcacheMaxSwaps
              "--moe-act"
              "hi"
              "--max-slots"
              (toString p.maxSlots)
              "--max-kv-tokens"
              (toString p.maxKvTokens)
              "--prefill-chunk"
              "2048"
              "--prefill-cpu-frac"
              selectedHy4.prefillCpuFrac
            ]
            ++ lib.optional p.dsaKvHost "--dsa-kv-host"
            ++ selectedHy4Draft.extraDraftArgs
            ++ [
              "--think-wrap-frac"
              (toString p.thinkWrapFrac)
            ]
        )
        ++ [
          "--host"
          p.host
          "--port"
          (toString p.port)
        ]
        ++ p.extraArgs;
    in
    {
      inherit environment execStartPre;
      execStart = lib.escapeShellArgs execArgs;
      wantsMounts = mountsForPaths referencedPaths;
    };

  curFlags = modelFlags cfg.model;
  inherit (curFlags)
    isDsv41
    isQfn
    isQwen435b
    isQwen4
    isNemoChonkNano
    isNemoChonkHeretic
    isNemoChonkFlash
    isNemoChonk
    isMuse
    isInkling2
    isHy4
    ;

  usesDspark =
    (
      isDsv41
      && builtins.elem cfg.draftMode [
        "dspark"
        "hybrid"
      ]
    )
    || (isInkling2 && cfg.draftMode == "dspark");

  bootSpec = mkPresetSpec cfg;

  # Base preset defaults for `ti-switch <preset>`, preserving host/port/package.
  switchBase = {
    inherit (cfg)
      package
      host
      port
      engramPath
      thinkWrapFrac
      extraArgs
      ;
    ggufPath = null;
    expertProfilePath = null;
    dsparkGgufPath = null;
    dflash2Path = null;
    dflash2MaxK = 7;
    mtpDraftLen = 3;
    kvQuant = "f16";
    kvGrow = true;
    qsaKvHost = false;
    hcQ8 = false;
    kvRot = false;
    dsaKvHost = false;
    trunkQ8 = false;
    trunkQ4k = false;
    layerMajorPrefill = false;
    arenaExcl = false;
    cachePrior = null;
    zoneACapMib = null;
    zoneAReserveMib = null;
    vramCapMib = null;
    loraPath = null;
    loraAlias = null;
    loraDefaultScale = 1.0;
    loraIncludeExperts = false;
    specRegime = "b";
    maxKvTokens = 36864;
    maxContext = 32768;
    maxSlots = 4;
    threads = 11;
    cpuSpinUs = null;
  };

  switchPresets = {
    nemochonk-nano = switchBase // {
      model = "nemochonk-nano";
      draftMode = "mtp";
      mtpDraftLen = 3;
      trunkQ8 = true;
      layerMajorPrefill = true;
      threads = 11;
      maxSlots = 4;
      maxContext = 32768;
      vramCapMib = 21504;
      loraPath = nemochonkSpecs.nemochonk-nano.loraDefaultPath;
      loraAlias = nemochonkSpecs.nemochonk-nano.loraDefaultAlias;
    };
    nemochonk-heretic = switchBase // {
      model = "nemochonk-heretic";
      draftMode = "mtp";
      mtpDraftLen = 3;
      trunkQ8 = true;
      layerMajorPrefill = true;
      threads = 11;
      maxSlots = 4;
      maxContext = 32768;
      vramCapMib = 21504;
    };
    nemochonk-flash = switchBase // {
      model = "nemochonk-flash";
      draftMode = "mtp";
      mtpDraftLen = 3;
      trunkQ8 = false;
      trunkQ4k = true;
      layerMajorPrefill = true;
      arenaExcl = true;
      cachePrior = "auto";
      zoneACapMib = 121856;
      zoneAReserveMib = 8192;
      threads = 11;
      maxSlots = 4;
      maxContext = 32768;
      vramCapMib = 21504;
    };
    inkling2-mini = switchBase // {
      model = "inkling2-mini";
      draftMode = "dspark";
      dsparkGgufPath = inkling2Spec.dsparkDefaultPath;
      threads = 11;
      maxSlots = 4;
      maxContext = 32768;
      vramCapMib = 21000;
    };
    muse-glimmer-30b = switchBase // {
      model = "muse-glimmer-30b";
      draftMode = "off";
      threads = 11;
      maxSlots = 4;
      maxContext = 65536;
      vramCapMib = 21000;
    };
    muse-glimmer-30b-dflash2 = switchBase // {
      model = "muse-glimmer-30b";
      draftMode = "dflash2";
      dflash2Path = museSpec.dflash2DefaultPath;
      threads = 11;
      maxSlots = 4;
      maxContext = 65536;
      vramCapMib = 21000;
    };
    qfn = switchBase // {
      model = "qfn";
      draftMode = "dflash2";
      dflash2Path = qwen4Specs.qfn.dflash2DefaultPath;
      dflash2MaxK = 7;
      threads = 12;
      maxSlots = 4;
      maxContext = 524288;
      kvQuant = "int8";
      kvGrow = true;
      hcQ8 = true;
      cpuSpinUs = 2500;
    };
    qwen4-35b = switchBase // {
      model = "qwen4-35b";
      draftMode = "dflash2";
      dflash2Path = qwen4Specs.qwen4-35b.dflash2DefaultPath;
      dflash2MaxK = 7;
      threads = 12;
      maxSlots = 8;
      maxContext = 131072;
      kvQuant = "int8";
      kvGrow = true;
      hcQ8 = true;
      cpuSpinUs = 2500;
    };
    dsv41 = switchBase // {
      model = "dsv41";
      draftMode = "off";
      threads = 12;
      maxSlots = 4;
      maxKvTokens = 36864;
    };
    dsv41-hybrid = switchBase // {
      model = "dsv41";
      draftMode = "hybrid";
      dsparkGgufPath = dsv41Spec.dsparkDefaultPath;
      threads = 12;
      maxSlots = 4;
      maxKvTokens = 36864;
    };
    dsv41-hybrid-lora = switchBase // {
      model = "dsv41";
      draftMode = "hybrid";
      dsparkGgufPath = dsv41Spec.dsparkDefaultPath;
      loraPath = dsv41Spec.loraDefaultPath;
      loraAlias = "deepseek-v4.1-flash-uncensored";
      threads = 12;
      maxSlots = 4;
      maxKvTokens = 36864;
    };
    sq128 = switchBase // {
      model = "sq128";
      draftMode = "dfly2";
      threads = 11;
      maxSlots = 8;
      maxKvTokens = 33280;
      cpuSpinUs = 10000;
    };
    sq96 = switchBase // {
      model = "sq96";
      draftMode = "dfly2";
      threads = 11;
      maxSlots = 8;
      maxKvTokens = 33280;
      cpuSpinUs = 10000;
    };
  };

  renderDropIn =
    name: presetCfg:
    let
      spec = mkPresetSpec presetCfg;
      envLines = lib.mapAttrsToList (k: v: ''Environment="${k}=${v}"'') spec.environment;
      preLines = map (cmd: "ExecStartPre=${cmd}") spec.execStartPre;
    in
    pkgs.writeText "ti-switch-${name}.conf" (
      lib.concatStringsSep "\n" (
        [
          "# Managed by ti-switch (preset: ${name})"
          "[Unit]"
          "Description=tiberius-infer (ti-switch preset: ${name}, model=${presetCfg.model}, draft=${presetCfg.draftMode})"
          "[Service]"
          "Environment="
          ''Environment="PATH=${
            lib.makeBinPath [
              pkgs.libndctl
              pkgs.coreutils
            ]
          }"''
        ]
        ++ envLines
        ++ [ "ExecStartPre=" ]
        ++ preLines
        ++ [
          "ExecStart="
          "ExecStart=${spec.execStart}"
          ""
        ]
      )
    );

  renderPreflight =
    name: presetCfg:
    let
      spec = mkPresetSpec presetCfg;
    in
    pkgs.writeShellScript "ti-switch-${name}-check" ''
      set -euo pipefail
      ${lib.concatMapStringsSep "\n" (
        cmd: ''${cmd} || { echo "ti-switch: preflight failed for preset '${name}': ${cmd}" >&2; exit 1; }''
      ) spec.execStartPre}
    '';

  presetCatalog = pkgs.linkFarm "tiberius-infer-presets" (
    lib.concatLists (
      lib.mapAttrsToList (name: presetCfg: [
        {
          name = "${name}.conf";
          path = renderDropIn name presetCfg;
        }
        {
          name = "${name}.check";
          path = renderPreflight name presetCfg;
        }
      ]) switchPresets
    )
  );

  presetNames = lib.concatStringsSep "\n" (builtins.attrNames switchPresets);

  tiSwitch =
    (pkgs.writeShellScriptBin "ti-switch" ''
      set -euo pipefail

      catalog=${lib.escapeShellArg "${presetCatalog}"}
      dropin_dir=/run/systemd/system/tiberius-infer.service.d
      dropin_file="$dropin_dir/50-ti-switch.conf"
      state_dir=/run/tiberius-infer
      state_file="$state_dir/active-preset"
      boot_default=${lib.escapeShellArg cfg.model}
      port=${toString cfg.port}

      usage() {
        cat <<'EOF'
      Usage: ti-switch <list | status | default | <preset>>
      Zero-reboot runtime preset switcher for tiberius-infer.service.
      EOF
      }

      list_presets() {
        cat <<'EOF'
      ${presetNames}
      EOF
      }

      show_status() {
        local active
        if [ -f "$state_file" ]; then
          active=$(${pkgs.coreutils}/bin/cat "$state_file")
        else
          active="default ($boot_default)"
        fi
        printf 'preset:  %s\n' "$active"
        printf 'service: %s\n' "$(systemctl is-active tiberius-infer.service 2>/dev/null || true)"
        ${pkgs.curl}/bin/curl -fsS --max-time 3 "http://127.0.0.1:''${port}/health" 2>/dev/null \
          | ${pkgs.jq}/bin/jq -c . 2>/dev/null || echo 'health:  unavailable'
      }

      wait_ready() {
        local deadline=$((SECONDS + 120))
        local health
        while [ "$SECONDS" -lt "$deadline" ]; do
          if systemctl is-failed --quiet tiberius-infer.service; then
            echo "ti-switch: tiberius-infer.service failed during startup; check journalctl -u tiberius-infer.service -n 50" >&2
            return 1
          fi
          health=$(${pkgs.curl}/bin/curl -fsS --max-time 2 "http://127.0.0.1:''${port}/health" 2>/dev/null || true)
          if [ -n "$health" ] && printf '%s\n' "$health" | ${pkgs.jq}/bin/jq -e '.status == "ok" and (.loaded // true)' >/dev/null 2>&1; then
            printf 'ready:   %s\n' "$(printf '%s\n' "$health" | ${pkgs.jq}/bin/jq -c .)"
            return 0
          fi
          ${pkgs.coreutils}/bin/sleep 1
        done
        echo "ti-switch: timed out waiting for http://127.0.0.1:''${port}/health" >&2
        return 1
      }

      cmd="''${1:-status}"
      case "$cmd" in
        -h|--help)
          usage
          exit 0
          ;;
        list)
          list_presets
          exit 0
          ;;
        status)
          show_status
          exit 0
          ;;
        default|reset)
          if [ "$(${pkgs.coreutils}/bin/id -u)" -ne 0 ]; then
            echo "ti-switch: root required to switch tiberius-infer.service" >&2
            exit 1
          fi
          ${pkgs.coreutils}/bin/rm -f "$dropin_file" "$state_file"
          systemctl daemon-reload
          systemctl restart tiberius-infer.service
          wait_ready
          ;;
        *)
          if [ ! -f "$catalog/$cmd.conf" ] || [ ! -x "$catalog/$cmd.check" ]; then
            echo "ti-switch: unknown preset '$cmd'. Available presets:" >&2
            list_presets >&2
            exit 2
          fi
          if [ "$(${pkgs.coreutils}/bin/id -u)" -ne 0 ]; then
            echo "ti-switch: root required to switch tiberius-infer.service" >&2
            exit 1
          fi
          # Preflight required model/profile/LoRA paths BEFORE stopping the active server.
          "$catalog/$cmd.check"
          ${pkgs.coreutils}/bin/mkdir -p "$dropin_dir" "$state_dir"
          ${pkgs.coreutils}/bin/install -m 0644 "$catalog/$cmd.conf" "$dropin_file"
          printf '%s\n' "$cmd" > "$state_file"
          systemctl daemon-reload
          systemctl restart tiberius-infer.service
          wait_ready
          ;;
      esac
    '').overrideAttrs
      (old: {
        passthru = (old.passthru or { }) // {
          inherit presetCatalog;
          presets = builtins.attrNames switchPresets;
        };
      });
in
{
  options.services.tiberius-infer = {
    enable = lib.mkEnableOption "tiberius-infer NemoChonk / Muse / Qwen4 / DeepSeek-V4.1 / Hy4 inference service";

    package = lib.mkPackageOption pkgs "tiberius-infer" { };

    model = lib.mkOption {
      type = lib.types.enum [
        "sq128"
        "sq96"
        "dsv41"
        "qfn"
        "qwen4-35b"
        "nemochonk-nano"
        "nemochonk-heretic"
        "nemochonk-flash"
        "muse-glimmer-30b"
        "inkling2-mini"
      ];
      default = "nemochonk-nano";
      description = "Model preset: NemoChonk (`nemochonk-nano`, `nemochonk-heretic`, `nemochonk-flash`), Muse-Glimmer-1.5-30B (`muse-glimmer-30b`), Inkling-2-Mini (`inkling2-mini`), Qwen3.8-Flash-Next (`qfn`), Qwen4-35B-A3B (`qwen4-35b`), DeepSeek-V4.1-Flash (`dsv41`), or Hy4-Flash (`sq128`, `sq96`).";
    };

    draftMode = lib.mkOption {
      type = lib.types.enum [
        "off"
        "dfly2"
        "suffix"
        "dspark"
        "hybrid"
        "auto"
        "mtp"
        "dflash2"
      ];
      default =
        if isDsv41 || isMuse then
          "off"
        else if isInkling2 then
          "dspark"
        else if isQwen435b then
          "dflash2"
        else if isQfn then
          "auto"
        else if isNemoChonk then
          "mtp"
        else
          "dfly2";
      defaultText = lib.literalExpression ''if isDsv41 || isMuse then "off" else if isInkling2 then "dspark" else if isQwen435b then "dflash2" else if isQfn then "auto" else if isNemoChonk then "mtp" else "dfly2"'';
      description = "Speculative decoding mode (`off`/`mtp` for NemoChonk; `off`/`dflash2` for Muse; `off`/`dspark` for `inkling2-mini`; `off`/`auto`/`suffix`/`dflash2` for `qfn`; `off`/`auto`/`mtp`/`suffix`/`dflash2` for `qwen4-35b`; `off`/`suffix`/`dspark`/`hybrid` for `dsv41`; `off`/`dfly2` for Hy4).";
    };

    dsparkGgufPath = lib.mkOption {
      type = lib.types.nullOr (lib.types.strMatching absPathPattern);
      default = if isInkling2 && cfg.draftMode == "dspark" then inkling2Spec.dsparkDefaultPath else null;
      defaultText = lib.literalExpression ''if config.services.tiberius-infer.model == "inkling2-mini" && config.services.tiberius-infer.draftMode == "dspark" then "/optane-pool/models/inkling2-mini/dspark-Inkling-2-Mini-Q8_0.gguf" else null'';
      description = "Path to the DSpark GGUF drafter when `model = \"dsv41\"` (`dspark`/`hybrid`) or `model = \"inkling2-mini\"` (`dspark`).";
    };

    ggufPath = lib.mkOption {
      type = lib.types.nullOr (lib.types.strMatching absPathPattern);
      default = null;
      description = "Optional GGUF shard-1 path override for GGUF models (`nemochonk-*`, `muse-glimmer-30b`, `qfn`, `qwen4-35b`, `dsv41`).";
    };

    expertProfilePath = lib.mkOption {
      type = lib.types.nullOr (lib.types.strMatching absPathPattern);
      default = null;
      description = "Optional TIEXPROF expert-profile path override for MoE GGUF models (`nemochonk-*`, `qfn`, `dsv41`).";
    };

    qsaKvHost = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = "Keep Qwen4/QFN QSA KV cache in Zone-B host-mapped UVA RAM with in-GPU ClockCache (`--qsa-kv-host`; required for QFN contexts > 770048 on 22 GiB VRAM).";
    };

    dsaKvHost = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = "Keep Hy4-Flash DSA KV cache in Zone-B host-mapped UVA RAM (`--dsa-kv-host`; saves VRAM at >= 256K).";
    };

    kvGrow = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Enable elastic VMM KV growth (`--kv-grow`) starting at 16K so spare VRAM feeds vcache on Qwen4/QFN.";
    };

    kvQuant = lib.mkOption {
      type = lib.types.enum [
        "int8"
        "q8_0"
        "f16"
      ];
      default = if isQwen4 then "int8" else "f16";
      defaultText = lib.literalExpression ''if config.services.tiberius-infer.model == "qfn" || config.services.tiberius-infer.model == "qwen4-35b" then "int8" else "f16"'';
      description = "KV cache quantization (`>= 8-bit` required: `int8`, `q8_0`, or `f16`).";
    };

    hcQ8 = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = "Quantize Qwen4/QFN BF16 hyper-connection weights to Q8_0_SoA (`--hc-q8` vs explicit `--no-hc-q8`).";
    };

    trunkQ8 = lib.mkOption {
      type = lib.types.bool;
      default = isNemoChonkNano || isNemoChonkHeretic;
      defaultText = lib.literalExpression ''config.services.tiberius-infer.model == "nemochonk-nano" || config.services.tiberius-infer.model == "nemochonk-heretic"'';
      description = "Quantize NemoChonk BF16 dense trunk & lm_head to Q8_0 at load (`--trunk-q8` vs `--no-trunk-q8`).";
    };

    trunkQ4k = lib.mkOption {
      type = lib.types.bool;
      default = isNemoChonkFlash;
      defaultText = lib.literalExpression ''config.services.tiberius-infer.model == "nemochonk-flash"'';
      description = "Quantize NemoChonk dense trunk to Q4_K at load while keeping head/latent/eh_proj in Q8_0 (`--trunk-q4k`).";
    };

    layerMajorPrefill = lib.mkOption {
      type = lib.types.bool;
      default = isNemoChonk;
      defaultText = lib.literalExpression "isNemoChonk";
      description = "Enable NemoChonk pinned split-join layer-major span prefill (`--layer-major-prefill`).";
    };

    arenaExcl = lib.mkOption {
      type = lib.types.bool;
      default = isNemoChonkFlash;
      defaultText = lib.literalExpression ''config.services.tiberius-infer.model == "nemochonk-flash"'';
      description = "Store VRAM and Zone-A MoE experts exclusively without duplication (`--arena-excl`).";
    };

    cachePrior = lib.mkOption {
      type = lib.types.nullOr (
        lib.types.enum [
          "auto"
          "off"
          "2/2"
        ]
      );
      default = if isNemoChonkFlash then "auto" else null;
      defaultText = lib.literalExpression ''if config.services.tiberius-infer.model == "nemochonk-flash" then "auto" else null'';
      description = "NemoChonk Flash Optane cache-prior routing mode (`--cache-prior auto|off|2/2`).";
    };

    zoneACapMib = lib.mkOption {
      type = lib.types.nullOr (lib.types.ints.between 1 130048);
      default = if isNemoChonkFlash then 121856 else null;
      defaultText = lib.literalExpression ''if config.services.tiberius-infer.model == "nemochonk-flash" then 121856 else null'';
      description = "Optional `TI_NEMOCHONK_ZONE_A_CAP_MIB` Zone-A arena cap in MiB (`1..=130048`).";
    };

    zoneAReserveMib = lib.mkOption {
      type = lib.types.nullOr (lib.types.ints.between 4096 32768);
      default = if isNemoChonkFlash then 8192 else null;
      defaultText = lib.literalExpression ''if config.services.tiberius-infer.model == "nemochonk-flash" then 8192 else null'';
      description = "Optional `TI_NEMOCHONK_ZONE_A_RESERVE_MIB` Node-0 headroom reserve in MiB (`4096..=32768`).";
    };

    kvRot = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = "Apply lossless FWHT-256 KV rotation before >=8-bit quantization on Qwen4/QFN (`--kv-rot`).";
    };

    mtpDraftLen = lib.mkOption {
      type = lib.types.ints.between 0 7;
      default = 3;
      description = "MTP / suffix speculative draft depth (`0..=7` for Qwen4/QFN; `0..=3` for NemoChonk).";
    };

    dflash2Path = lib.mkOption {
      type = lib.types.nullOr (lib.types.strMatching absPathPattern);
      default =
        if isQwen435b && cfg.draftMode == "dflash2" then qwen4Specs.qwen4-35b.dflash2DefaultPath else null;
      defaultText = lib.literalExpression ''if config.services.tiberius-infer.model == "qwen4-35b" && config.services.tiberius-infer.draftMode == "dflash2" then "/optane-pool/dflash2/qwen4-35b-a3b-dflash2.q4_0-selq4.pack" else null'';
      description = "Path to the DFlash2 drafter pack/GGUF (`--dflash2` on `qfn`/`qwen4-35b`, `--dflash2-gguf` on `muse-glimmer-30b`).";
    };

    dflash2MaxK = lib.mkOption {
      type = lib.types.ints.between 0 7;
      default = 7;
      description = "Maximum Qwen4/QFN DFlash2 draft depth (`--dflash2-max-k`, `0..=7`).";
    };

    loraPath = lib.mkOption {
      type = lib.types.nullOr (lib.types.strMatching absPathPattern);
      default = null;
      description = "Optional live r<=8 GGUF LoRA adapter path (`--lora`, supported on `nemochonk-*` and `dsv41`).";
    };

    loraAlias = lib.mkOption {
      type = lib.types.nullOr lib.types.nonEmptyStr;
      default = null;
      description = "Served OpenAI/Anthropic model alias that activates the live LoRA adapter (`--lora-alias`, requires `loraPath`).";
    };

    loraDefaultScale = lib.mkOption {
      type = lib.types.numbers.between 0.0 2.0;
      default = 1.0;
      description = "Default LoRA scale for `loraAlias` requests (`--lora-default-scale`, `0.0..=2.0`).";
    };

    loraIncludeExperts = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = "Also load 3D routed-expert LoRA tensors on `dsv41` (`--lora-include-experts`).";
    };

    vramCapMib = lib.mkOption {
      type = lib.types.nullOr lib.types.ints.positive;
      default =
        if isNemoChonk then
          21504
        else if isMuse || isInkling2 then
          21000
        else
          null;
      defaultText = lib.literalExpression "if isNemoChonk then 21504 else if isMuse || isInkling2 then 21000 else null";
      description = "Hard VRAM budget cap in MiB (`--vram-cap-mib`, <= 21504 on RTX 2080 Ti 22G).";
    };

    cpuSpinUs = lib.mkOption {
      type = lib.types.nullOr (lib.types.ints.between 0 60000000);
      default =
        if isHy4 then
          10000
        else if isQwen4 then
          2500
        else
          null;
      defaultText = lib.literalExpression "if isHy4 then 10000 else if isQwen4 then 2500 else null";
      description = "Optional `TI_CPU_SPIN_US` worker-pool spin budget in microseconds (`null` uses the engine's native 20000 us Coop 11+1 default).";
    };

    thinkWrapFrac = lib.mkOption {
      type = lib.types.numbers.between 0.0 0.98;
      default = 0.80;
      description = "Near-cap soft `</think>` wrap budget fraction (`--think-wrap-frac`, `0.0` disables).";
    };

    maxContext = lib.mkOption {
      type = lib.types.ints.between 1 1048576;
      default =
        if isQwen435b then
          1048576
        else if isQfn then
          if cfg.qsaKvHost then 1048576 else 262144
        else if isNemoChonk || isInkling2 then
          32768
        else if isMuse then
          65536
        else
          cfg.maxKvTokens;
      defaultText = lib.literalExpression ''if model == "qwen4-35b" then 1048576 else if model == "qfn" then (if qsaKvHost then 1048576 else 262144) else if isNemoChonk || isInkling2 then 32768 else if isMuse then 65536 else maxKvTokens'';
      description = "Maximum context length in tokens (`--max-context`, `1..=1048576`).";
    };

    host = lib.mkOption {
      type = lib.types.strMatching "^[^[:space:]]+$";
      default = "127.0.0.1";
      description = "Listen address for ti-server.";
    };

    port = lib.mkOption {
      type = lib.types.port;
      default = 8080;
      description = "Listen port for ti-server.";
    };

    threads = lib.mkOption {
      type = lib.types.ints.positive;
      default = if isQwen4 || isDsv41 then 12 else 11;
      defaultText = lib.literalExpression "if isQwen4 || isDsv41 then 12 else 11";
      description = "CPU MoE worker thread count (11 for Coop 11+1 on isolcpus=1-11, 12 for Qwen4/DSv4.1).";
    };

    maxSlots = lib.mkOption {
      type = lib.types.ints.positive;
      default =
        if isHy4 then
          8
        else if isNemoChonk || isMuse || isInkling2 || isDsv41 then
          4
        else
          1;
      defaultText = lib.literalExpression "if isHy4 then 8 else if isNemoChonk || isMuse || isInkling2 || isDsv41 then 4 else 1";
      description = "Maximum concurrent KV sequence slots.";
    };

    specRegime = lib.mkOption {
      type = lib.types.enum [
        "a"
        "b"
      ];
      default = "b";
      description = "Speculative verification cost-model regime for dsv41 (`a` or `b`).";
    };

    maxKvTokens = lib.mkOption {
      type = lib.types.ints.positive;
      default = if isHy4 then 33280 else 36864;
      defaultText = lib.literalExpression "if isHy4 then 33280 else 36864";
      description = "Maximum KV cache context length in tokens for Hy4 / DSv4.1 (`--max-kv-tokens`).";
    };

    engramPath = lib.mkOption {
      type = lib.types.strMatching "^/[^[:space:]]+$";
      default = "/optane-pool/models/hy4-flash/Hy4-Flash-Engram-Q8.strata";
      description = "Path to the Hy4-Flash Engram shard.";
    };

    extraArgs = lib.mkOption {
      type = lib.types.listOf lib.types.nonEmptyStr;
      default = [ ];
      description = "Extra CLI arguments appended to ti-server.";
    };
  };

  config = lib.mkIf cfg.enable {
    assertions = [
      {
        assertion = !isHy4 || builtins.elem cfg.draftMode hy4DraftModes;
        message = "services.tiberius-infer.draftMode = \"${cfg.draftMode}\" is not supported for model = \"${cfg.model}\" (expected \"off\" or \"dfly2\").";
      }
      {
        assertion = !isDsv41 || builtins.elem cfg.draftMode dsv41DraftModes;
        message = "services.tiberius-infer.draftMode = \"${cfg.draftMode}\" is not supported for model = \"dsv41\" (expected \"off\", \"suffix\", \"dspark\", or \"hybrid\").";
      }
      {
        assertion = !isQfn || builtins.elem cfg.draftMode qfnDraftModes;
        message = "services.tiberius-infer.draftMode = \"${cfg.draftMode}\" is not supported for model = \"qfn\" (expected \"off\", \"auto\", \"suffix\", or \"dflash2\").";
      }
      {
        assertion = !isQwen435b || builtins.elem cfg.draftMode qwen435bDraftModes;
        message = "services.tiberius-infer.draftMode = \"${cfg.draftMode}\" is not supported for model = \"qwen4-35b\" (expected \"off\", \"auto\", \"mtp\", \"suffix\", or \"dflash2\").";
      }
      {
        assertion = !isNemoChonk || builtins.elem cfg.draftMode nemochonkDraftModes;
        message = "services.tiberius-infer.draftMode = \"${cfg.draftMode}\" is not supported for model = \"${cfg.model}\" (expected \"off\" or \"mtp\").";
      }
      {
        assertion = !isMuse || builtins.elem cfg.draftMode museDraftModes;
        message = "services.tiberius-infer.draftMode = \"${cfg.draftMode}\" is not supported for model = \"muse-glimmer-30b\" (expected \"off\" or \"dflash2\").";
      }
      {
        assertion = !isInkling2 || builtins.elem cfg.draftMode inkling2DraftModes;
        message = "services.tiberius-infer.draftMode = \"${cfg.draftMode}\" is not supported for model = \"inkling2-mini\" (expected \"off\" or \"dspark\").";
      }
      {
        assertion = !usesDspark || (cfg.dsparkGgufPath != null && cfg.dsparkGgufPath != "");
        message = "services.tiberius-infer.dsparkGgufPath must be set when model = \"${cfg.model}\" and draftMode is \"${cfg.draftMode}\".";
      }
      {
        assertion = cfg.dsparkGgufPath == null || usesDspark;
        message = "services.tiberius-infer.dsparkGgufPath is only used when model = \"dsv41\" (`dspark`/`hybrid`) or `inkling2-mini` (`dspark`).";
      }
      {
        assertion = !((isQwen4 || isMuse) && cfg.draftMode == "dflash2") || cfg.dflash2Path != null;
        message = "services.tiberius-infer.dflash2Path must be set when model = \"${cfg.model}\" and draftMode = \"dflash2\".";
      }
      {
        assertion = cfg.dflash2Path == null || isQwen4 || isMuse;
        message = "services.tiberius-infer.dflash2Path is only supported for Qwen4/QFN or Muse models (`qfn`, `qwen4-35b`, `muse-glimmer-30b`).";
      }
      {
        assertion = !(isQwen4 && cfg.draftMode == "dflash2") || cfg.dflash2MaxK > 0;
        message = "services.tiberius-infer.dflash2MaxK must be > 0 when model = \"${cfg.model}\" and draftMode = \"dflash2\".";
      }
      {
        assertion = !(isQwen435b && cfg.draftMode == "mtp") || cfg.mtpDraftLen > 0;
        message = "services.tiberius-infer.mtpDraftLen must be > 0 when model = \"qwen4-35b\" and draftMode = \"mtp\".";
      }
      {
        assertion =
          !(isNemoChonk && cfg.draftMode == "mtp") || (cfg.mtpDraftLen > 0 && cfg.mtpDraftLen <= 3);
        message = "services.tiberius-infer.mtpDraftLen must be in 1..=3 when model = \"${cfg.model}\" and draftMode = \"mtp\".";
      }
      {
        assertion = isQwen4 || (!cfg.qsaKvHost && !cfg.hcQ8 && !cfg.kvRot);
        message = "services.tiberius-infer.{qsaKvHost,hcQ8,kvRot} are only supported for Qwen4/QFN models (`qfn` or `qwen4-35b`).";
      }
      {
        assertion = isHy4 || !cfg.dsaKvHost;
        message = "services.tiberius-infer.dsaKvHost is only supported for Hy4-Flash models (`sq128` or `sq96`).";
      }
      {
        assertion =
          isNemoChonk || (!cfg.trunkQ8 && !cfg.trunkQ4k && !cfg.layerMajorPrefill && !cfg.arenaExcl);
        message = "services.tiberius-infer.{trunkQ8,trunkQ4k,layerMajorPrefill,arenaExcl} are only supported for NemoChonk models (`nemochonk-nano`, `nemochonk-heretic`, `nemochonk-flash`).";
      }
      {
        assertion = !(cfg.trunkQ8 && cfg.trunkQ4k);
        message = "services.tiberius-infer.trunkQ8 and trunkQ4k are mutually exclusive.";
      }
      {
        assertion = cfg.cachePrior == null || isNemoChonk;
        message = "services.tiberius-infer.cachePrior is only supported for NemoChonk models (`nemochonk-*`).";
      }
      {
        assertion = cfg.zoneACapMib == null || isNemoChonk;
        message = "services.tiberius-infer.zoneACapMib is only supported for NemoChonk models (`nemochonk-*`).";
      }
      {
        assertion = cfg.zoneAReserveMib == null || isNemoChonk;
        message = "services.tiberius-infer.zoneAReserveMib is only supported for NemoChonk models (`nemochonk-*`).";
      }
      {
        assertion = cfg.loraPath == null || isNemoChonk || isDsv41;
        message = "services.tiberius-infer.loraPath is only supported for NemoChonk (`nemochonk-*`) and DeepSeek-V4.1 (`dsv41`).";
      }
      {
        assertion = cfg.loraAlias == null || cfg.loraPath != null;
        message = "services.tiberius-infer.loraAlias requires services.tiberius-infer.loraPath to be set.";
      }
      {
        assertion = !cfg.loraIncludeExperts || (isDsv41 && cfg.loraPath != null);
        message = "services.tiberius-infer.loraIncludeExperts requires model = \"dsv41\" and a non-null loraPath.";
      }
      {
        assertion = cfg.vramCapMib == null || cfg.vramCapMib <= 21504;
        message = "services.tiberius-infer.vramCapMib (${toString cfg.vramCapMib}) must be <= 21504 MiB (21.0 GiB RTX 2080 Ti cap).";
      }
      {
        assertion = !(isQfn && cfg.maxContext > 770048) || cfg.qsaKvHost;
        message = "services.tiberius-infer.maxContext (${toString cfg.maxContext}) > 770048 on model = \"qfn\" requires qsaKvHost = true to stay within 22 GiB VRAM.";
      }
      {
        assertion = !(isQwen435b && cfg.maxContext > 262144) || (cfg.kvGrow || cfg.qsaKvHost);
        message = "services.tiberius-infer.maxContext (${toString cfg.maxContext}) > 262144 on model = \"qwen4-35b\" requires kvGrow = true or qsaKvHost = true.";
      }
      {
        assertion = (!isDsv41 && !isQwen4) || cfg.maxSlots <= 8;
        message = "services.tiberius-infer.maxSlots must be <= 8 when model = \"${cfg.model}\".";
      }
    ];

    environment.systemPackages = [ tiSwitch ];

    systemd.services = {
      tiberius-infer = {
        description = "tiberius-infer (${cfg.model}, draft=${cfg.draftMode}) on RTX 2080 Ti / Optane";
        wantedBy = [ "multi-user.target" ];
        wants = [ "network-online.target" ];
        after = [
          "network-online.target"
          "nvidia-persistenced.service"
        ];
        unitConfig = {
          WantsMountsFor = bootSpec.wantsMounts;
          StartLimitIntervalSec = 600;
          StartLimitBurst = 5;
        };
        path = [ pkgs.libndctl ];
        inherit (bootSpec) environment;
        serviceConfig = {
          Type = "exec";
          LimitMEMLOCK = "infinity";
          CapabilityBoundingSet = [ "CAP_SYS_ADMIN" ];
          AmbientCapabilities = [ "CAP_SYS_ADMIN" ];
          NoNewPrivileges = true;
          PrivateTmp = true;
          ProtectHome = true;
          ProtectKernelLogs = true;
          ProtectControlGroups = true;
          Restart = "on-failure";
          RestartSec = "10s";
          TimeoutStopSec = "30s";
          ExecStartPre = bootSpec.execStartPre;
          ExecStart = bootSpec.execStart;
        };
      };
    };
  };
}
