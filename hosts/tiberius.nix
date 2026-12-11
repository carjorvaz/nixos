{
  self,
  config,
  lib,
  modulesPath,
  pkgs,
  ...
}:

let
  # USB Ethernet (Realtek r8152). The onboard RJ45 is BMC-only (NC-SI sideband);
  # the host has no wired NIC of its own.
  iface = "enp0s20f0u5";

  # Both populated chassis fans hang off BMC PWM channels, so quieting them is
  # a raw IPMI write (Tyan/MiTAC OEM netfn 0x2e): duty 0x00-0x64 percent, 0xff
  # returns the channel to automatic control, and a manual duty reads back as
  # 0x80|duty.  Channel map measured on this board 2026-10-09: PWM 1 and 3
  # drive SYS_FAN_3 (one zone, both carry its value), PWM 2 drives SYS_FAN_1,
  # and PWM 0/4/5/6 sit on unpopulated headers.  With 10/12 DIMM slots
  # populated (5 DDR4 + 5 Optane PMEM) and a 280 W RTX 2080 Ti, idle
  # P0_MC0_DIM_CH_B sits around 60 C.  Three stepped duties with hysteresis keep
  # idle quiet while capping Optane media (< 78 C) and DIMMs (< 85 C critical):
  # 30% cold idle (500/~900 RPM), 50% warm (~800/~1300 RPM), and 70% sustained
  # heavy load before handing back to the BMC automatic curve at trip limits.
  fanQuiet = pkgs.writeShellScript "tiberius-fan-quiet" ''
    set -u
    ipmi=${pkgs.ipmitool}/bin/ipmitool
    ndctl=${pkgs.libndctl}/bin/ndctl
    jq=${pkgs.jq}/bin/jq
    nvidiaSmi=${lib.getBin config.hardware.nvidia.package}/bin/nvidia-smi
    logger=${pkgs.util-linux}/bin/logger
    state=/run/tiberius-fan-quiet.state

    # The in-band device can lag boot; wait for it instead of mistaking a slow
    # boot for a failed BMC.
    tries=0
    while ! "$ipmi" mc info >/dev/null 2>&1; do
      tries=$((tries + 1))
      if [ "$tries" -ge 12 ]; then
        "$logger" -t tiberius-fan-quiet "in-band IPMI did not come up; fan control untouched"
        exit 1
      fi
      ${pkgs.coreutils}/bin/sleep 5
    done

    sensor() {
      printf '%s\n' "$sdr" \
        | ${pkgs.gnugrep}/bin/grep -m1 -E -- "^[[:space:]]*$1[[:space:]]*\\|" \
        | ${pkgs.gawk}/bin/awk '{ for (i = 1; i <= NF; i++) if ($i ~ /^[0-9]+$/) { print $i; exit } }'
    }

    # MC0/MC1 DIMMs: guard on the hottest populated P0_MC*_DIM_* channel and
    # skip unpopulated/unreadable slots.
    max_dimm_sensor() {
      printf '%s\n' "$sdr" \
        | ${pkgs.gawk}/bin/awk -F'|' '
            $1 ~ /^[[:space:]]*P0_MC[0-9]+_DIM_/ {
              n = split($2, f, /[[:space:]]+/)
              for (i = 1; i <= n; i++) {
                if (f[i] ~ /^[0-9]+$/) {
                  v = f[i] + 0
                  if (!seen || v > max) { max = v; seen = 1 }
                  break
                }
              }
            }
            END { if (seen) print max }
          '
    }

    max_optane_media() {
      out=$("$ndctl" list -DH 2>/dev/null \
        | "$jq" -r '[.. | objects | .temperature_celsius? | numbers | floor] | max // 0' 2>/dev/null || true)
      case "$out" in
        ""|*[!0-9]*) printf '0\n' ;;
        *) printf '%s\n' "$out" ;;
      esac
    }

    gpu_temp() {
      local raw out
      raw=$(${pkgs.coreutils}/bin/timeout 10 "$nvidiaSmi" --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null) || return 1
      out=$(printf '%s\n' "$raw" | ${pkgs.gawk}/bin/awk 'NR == 1 && $1 ~ /^[0-9]+$/ { print $1; exit }')
      case "$out" in
        ""|*[!0-9]*) return 1 ;;
        *) printf '%s\n' "$out" ;;
      esac
    }

    restore_auto() {
      local rc=0 ch rb ok
      for ch in 1 2 3; do
        ok=0
        rb=""
        for _ in 1 2 3; do
          if "$ipmi" raw 0x2e 0x05 0xfd 0x19 0x00 "$ch" 0xff >/dev/null 2>&1; then
            rb=$("$ipmi" raw 0x2e 0x05 0xfd 0x19 0x00 "$ch" 0xfe 2>/dev/null | ${pkgs.gawk}/bin/awk '{ print $NF }' || true)
            case "$rb" in
              [0-9a-fA-F][0-9a-fA-F])
                if [ $(( 0x$rb & 0x80 )) -eq 0 ]; then
                  ok=1
                  break
                fi
                ;;
            esac
          fi
          ${pkgs.coreutils}/bin/sleep 1
        done
        if [ "$ok" -ne 1 ]; then
          "$logger" -p daemon.crit -t tiberius-fan-quiet "CRITICAL: restore_auto readback failed on PWM $ch (got '$rb')"
          rc=1
        fi
      done
      return "$rc"
    }

    # The in-band KCS read hiccups occasionally ("unexpected ID"): retry before
    # believing a failure, or one bad read would hand the fans to the BMC for
    # the rest of a busy session.
    cpu=""
    dimm=""
    mos=""
    inlet=""
    tries=0
    while [ "$tries" -lt 3 ]; do
      sdr=$("$ipmi" sdr 2>/dev/null || true)
      cpu=$(sensor CPU_Temp)
      dimm=$(max_dimm_sensor)
      mos=$(sensor CPU_MOS)
      inlet=$(sensor MB_Air_Inlet)
      if [ -n "$cpu" ] && [ -n "$dimm" ] && [ -n "$mos" ] && [ -n "$inlet" ]; then
        break
      fi
      tries=$((tries + 1))
      ${pkgs.coreutils}/bin/sleep 2
    done
    if [ -z "$cpu" ] || [ -z "$dimm" ] || [ -z "$mos" ] || [ -z "$inlet" ]; then
      # Fail safe to the BMC, but do not latch: a chassis that cannot be read
      # right now must not pin the loud curve for the rest of the session.
      "$logger" -t tiberius-fan-quiet "chassis sensor read failed; restoring automatic fan control"
      restore_auto || exit 1
      exit 0
    fi

    optane=$(max_optane_media)
    if ! gpu=$(gpu_temp) || [ -z "$gpu" ]; then
      # Fail safe to the BMC without latching if nvidia-smi errors or times out,
      # so a wedged driver cannot silently read 0 C and pin chassis fans to 30%.
      "$logger" -t tiberius-fan-quiet "GPU temperature read failed; restoring automatic fan control"
      restore_auto || exit 1
      exit 0
    fi

    # Below BMC/Optane critical limits (DIMM 85, Optane 80+, CPU 100, VRM 110,
    # MB_Air_Inlet #0x3b UCR 50), so the manual pin cannot hide a rising trend.
    if [ "$dimm" -ge 82 ] || [ "$optane" -ge 78 ] || [ "$cpu" -ge 90 ] || [ "$mos" -ge 90 ] || [ "$inlet" -ge 49 ]; then
      "$logger" -t tiberius-fan-quiet "hot (CPU=$cpu DIMM=$dimm MOS=$mos INLET=$inlet OPTANE=$optane GPU=$gpu); restoring automatic fan control"
      restore_auto || exit 1
      ${pkgs.coreutils}/bin/echo auto > "$state"
      exit 0
    fi

    # After a trip, stay on the BMC's curve until the chassis has genuinely
    # cooled - a wide band against fan oscillation at the trip points.
    cur=""
    if [ -e "$state" ]; then
      cur=$(${pkgs.coreutils}/bin/cat "$state" 2>/dev/null || true)
    fi
    if [ "$cur" = auto ]; then
      if [ "$dimm" -le 74 ] && [ "$optane" -le 70 ] && [ "$cpu" -le 70 ] && [ "$mos" -le 70 ] && [ "$inlet" -le 44 ]; then
        if [ "$dimm" -le 62 ] && [ "$optane" -le 60 ] && [ "$cpu" -le 58 ] && [ "$mos" -le 58 ] && [ "$inlet" -le 39 ] && [ "$gpu" -le 62 ]; then
          cur=30
        elif [ "$dimm" -ge 75 ] || [ "$optane" -ge 72 ] || [ "$cpu" -ge 75 ] || [ "$mos" -ge 78 ] || [ "$inlet" -ge 46 ] || [ "$gpu" -ge 80 ]; then
          cur=70
        else
          cur=50
        fi
        ${pkgs.coreutils}/bin/echo "$cur" > "$state"
        "$logger" -t tiberius-fan-quiet "cooled (CPU=$cpu DIMM=$dimm MOS=$mos INLET=$inlet OPTANE=$optane GPU=$gpu); re-arming at ''${cur}%"
      else
        exit 0
      fi
    fi

    # Three-tier hysteresis ladder: 30% cold idle, 50% warm, 70% sustained load.
    if [ "$dimm" -ge 75 ] || [ "$optane" -ge 72 ] || [ "$cpu" -ge 75 ] || [ "$mos" -ge 78 ] || [ "$inlet" -ge 46 ] || [ "$gpu" -ge 80 ]; then
      duty=0x46 want=c6 pct=70
    elif [ "$cur" = 70 ] && ! { [ "$dimm" -le 70 ] && [ "$optane" -le 67 ] && [ "$cpu" -le 70 ] && [ "$mos" -le 72 ] && [ "$inlet" -le 43 ] && [ "$gpu" -le 74 ]; }; then
      duty=0x46 want=c6 pct=70
    elif [ "$dimm" -ge 68 ] || [ "$optane" -ge 64 ] || [ "$cpu" -ge 65 ] || [ "$mos" -ge 65 ] || [ "$inlet" -ge 42 ] || [ "$gpu" -ge 70 ]; then
      duty=0x32 want=b2 pct=50
    elif [ "$dimm" -le 62 ] && [ "$optane" -le 60 ] && [ "$cpu" -le 58 ] && [ "$mos" -le 58 ] && [ "$inlet" -le 39 ] && [ "$gpu" -le 62 ]; then
      duty=0x1e want=9e pct=30
    elif [ "$cur" = 50 ]; then
      duty=0x32 want=b2 pct=50
    else
      duty=0x1e want=9e pct=30
    fi
    ${pkgs.coreutils}/bin/echo "$pct" > "$state"

    # Re-assert the pin: a BMC config reset drops it and the duty write is
    # idempotent.  A pinned channel reads back as 0x80|duty ("9e", "b2", or "c6").
    d1=$("$ipmi" raw 0x2e 0x05 0xfd 0x19 0x00 1 0xfe 2>/dev/null | ${pkgs.gawk}/bin/awk '{ print $NF }' || true)
    d2=$("$ipmi" raw 0x2e 0x05 0xfd 0x19 0x00 2 0xfe 2>/dev/null | ${pkgs.gawk}/bin/awk '{ print $NF }' || true)
    d3=$("$ipmi" raw 0x2e 0x05 0xfd 0x19 0x00 3 0xfe 2>/dev/null | ${pkgs.gawk}/bin/awk '{ print $NF }' || true)
    if [ "$d1" != "$want" ] || [ "$d2" != "$want" ] || [ "$d3" != "$want" ]; then
      for ch in 1 2 3; do
        "$ipmi" raw 0x2e 0x05 0xfd 0x19 0x00 "$ch" "$duty" >/dev/null || {
          "$logger" -t tiberius-fan-quiet "pin write to PWM $ch failed"
          exit 1
        }
      done
      "$logger" -t tiberius-fan-quiet "chassis fans pinned at ''${pct}% (PWM 1/2/3; CPU=$cpu DIMM=$dimm INLET=$inlet OPTANE=$optane GPU=$gpu)"
    fi
  '';

  # Headless NVML clock offsets for the RTX 2080 Ti 22G in the default
  # infer-tuned mode (+1200 MHz real GDDR6 -> 8000 MHz P2 / 8200 MHz P0, with
  # >=200 MHz verified EDC-free headroom up to 8200 MHz P2 / 706.9 GB/s;
  # +150 MHz core V/F offset under the 280 W power limit, >=15 MHz below
  # verified clean +165 MHz). Uses ctypes against libnvidia-ml.so.1 so no X11
  # session or extra Python packages are needed.
  nvmlTune = pkgs.writeText "tiberius-nvml-tune.py" ''
    import ctypes
    import sys


    class NvmlClockOffsetV1(ctypes.Structure):
        _fields_ = [
            ("version", ctypes.c_uint),
            ("type", ctypes.c_int),
            ("pstate", ctypes.c_int),
            ("clockOffsetMHz", ctypes.c_int),
            ("minClockOffsetMHz", ctypes.c_int),
            ("maxClockOffsetMHz", ctypes.c_int),
        ]


    lib = ctypes.CDLL(sys.argv[1])
    if lib.nvmlInit_v2() == 0:
        try:
            handle = ctypes.c_void_p()
            if lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)) == 0:
                ver = (1 << 24) | ctypes.sizeof(NvmlClockOffsetV1)
                # type 0 = GRAPHICS (+150 MHz), type 2 = MEM (+2400 transfer-rate units = +1200 MHz real)
                for clk_type, offset in ((0, 150), (2, 2400)):
                    for pstate in (0, 2):
                        st = NvmlClockOffsetV1(ver, clk_type, pstate, offset, 0, 0)
                        lib.nvmlDeviceSetClockOffsets(handle, ctypes.byref(st))
        finally:
            lib.nvmlShutdown()
  '';

  # Extend Linux 6.18 mm/numa_emulation.c so `numa=fake=<s0>,<s1>[:dist]` splits
  # physical address space at exact channel-interleave boundaries without merging
  # asymmetric remainders (< s0). On tiberius's 5-channel DDR4 map,
  # `numa=fake=129G,32G:10,21,21,10` places 100% of 4-channel Zone-A
  # ([0x1000..0x203fffffff], 127.65 GiB usable RAM, all CPUs 0-23 local) on
  # node 0 and 100% of 1-channel Zone-B ([0x2040000000..0x283fffffff], 32 GiB)
  # on node 1 while preserving Optane SRAT memoryless PXMs 1..5.
  numaEmuExplicitSizesPatch = pkgs.writeText "numa-emu-explicit-sizes.patch" (
    lib.concatStringsSep "\n" [
      "--- a/mm/numa_emulation.c"
      "+++ b/mm/numa_emulation.c"
      "@@ -328,6 +328,72 @@"
      " \t\t\t0, NULL, 0);"
      " }"
      " "
      "+/*"
      "+ * Split physical memory blocks into emulated nodes using explicit"
      "+ * comma-separated physical address spans (e.g. numa=fake=129G,32G:10,21,21,10)."
      "+ * Each span advances a physical-address cursor from 0 so node boundaries land"
      "+ * on exact hardware channel-interleave addresses regardless of low-RAM PCI"
      "+ * holes. Any leftover physical memory is appended to the last created node."
      "+ */"
      "+static int __init split_nodes_explicit_sizes(struct numa_meminfo *ei,"
      "+\t\t\t\t\t     struct numa_meminfo *pi,"
      "+\t\t\t\t\t     u64 first_size,"
      "+\t\t\t\t\t     char **cmdline_p)"
      "+{"
      "+\tchar *p = *cmdline_p;"
      "+\tu64 size = ALIGN_DOWN(first_size, PAGE_SIZE);"
      "+\tu64 cursor = 0;"
      "+\tint nid = 0;"
      "+\tint ret;"
      "+"
      "+\tif (!size)"
      "+\t\treturn -EINVAL;"
      "+"
      "+\twhile (pi->nr_blks > 0 && nid < MAX_NUMNODES) {"
      "+\t\tu64 target_end = (size > U64_MAX - cursor) ? U64_MAX : cursor + size;"
      "+\t\tbool assigned = false;"
      "+"
      "+\t\twhile (pi->nr_blks > 0 && pi->blk[0].start < target_end) {"
      "+\t\t\tu64 chunk = min(target_end, pi->blk[0].end) - pi->blk[0].start;"
      "+"
      "+\t\t\tret = emu_setup_memblk(ei, pi, nid, 0, chunk);"
      "+\t\t\tif (ret < 0)"
      "+\t\t\t\treturn ret;"
      "+\t\t\tassigned = true;"
      "+\t\t}"
      "+"
      "+\t\tcursor = target_end;"
      "+\t\tif (assigned)"
      "+\t\t\tnid++;"
      "+"
      "+\t\tif (*p != ',')"
      "+\t\t\tbreak;"
      "+\t\tp++;"
      "+\t\tsize = ALIGN_DOWN(memparse(p, &p), PAGE_SIZE);"
      "+\t\tif (!size)"
      "+\t\t\treturn -EINVAL;"
      "+\t}"
      "+"
      "+\tif (!nid)"
      "+\t\treturn -EINVAL;"
      "+"
      "+\twhile (pi->nr_blks > 0) {"
      "+\t\tu64 chunk = pi->blk[0].end - pi->blk[0].start;"
      "+"
      "+\t\tret = emu_setup_memblk(ei, pi, nid - 1, 0, chunk);"
      "+\t\tif (ret < 0)"
      "+\t\t\treturn ret;"
      "+\t}"
      "+"
      "+\twhile (*p == ',') {"
      "+\t\tp++;"
      "+\t\tmemparse(p, &p);"
      "+\t}"
      "+"
      "+\t*cmdline_p = p;"
      "+\treturn 0;"
      "+}"
      "+"
      " static int __init setup_emu2phys_nid(int *dfl_phys_nid)"
      " {"
      " \tint i, max_emu_nid = 0;"
      "@@ -437,7 +503,10 @@"
      " \t\tu64 size;"
      " "
      " \t\tsize = memparse(emu_cmdline, &emu_cmdline);"
      "-\t\tret = split_nodes_size_interleave(&ei, &pi, 0, max_addr, size);"
      "+\t\tif (*emu_cmdline == ',')"
      "+\t\t\tret = split_nodes_explicit_sizes(&ei, &pi, size, &emu_cmdline);"
      "+\t\telse"
      "+\t\t\tret = split_nodes_size_interleave(&ei, &pi, 0, max_addr, size);"
      " \t} else {"
      " \t\tunsigned long n;"
      " "
      ""
    ]
  );

  # Reproducible Cascade Lake codegen (-march/-mtune=cascadelake) safe on both
  # local builds and heterogeneous remote builders (unlike CONFIG_X86_NATIVE_CPU).
  x86CascadelakeMarchPatch = pkgs.writeText "x86-cascadelake-march.patch" (
    lib.concatStringsSep "\n" [
      "--- a/arch/x86/Makefile"
      "+++ b/arch/x86/Makefile"
      "@@ -175,7 +175,7 @@"
      "         # generate_rust_target.rs handles Rust APX gating."
      "         KBUILD_RUSTFLAGS += -Ctarget-cpu=native"
      " else"
      "-        KBUILD_CFLAGS += -march=x86-64 -mtune=generic"
      "+        KBUILD_CFLAGS += -march=cascadelake -mtune=cascadelake"
      "         KBUILD_RUSTFLAGS += -Ctarget-cpu=x86-64 -Ztune-cpu=generic"
      " endif"
      " "
      ""
    ]
  );

  inferTuned = config.cjv.tiberius.inferTuned;

  # Rebuild turing_unlock.ko against the custom infer-tuned kernel so its
  # vermagic (non-preemptible 6.18) matches at stage-1 initrd load.
  inferTuringUnlock = pkgs.callPackage ../pkgs/turing-unlock {
    pkgs = pkgs // {
      linuxPackages = config.boot.kernelPackages;
    };
  };

in
{
  imports = [
    (modulesPath + "/installer/scan/not-detected.nix")
    "${self}/profiles/nixos/base.nix"
    "${self}/profiles/nixos/server.nix"
    "${self}/profiles/nixos/bootloader/systemd-boot.nix"
    "${self}/profiles/nixos/gpu/nvidia.nix"
    "${self}/profiles/nixos/cpu/intel.nix"
    "${self}/profiles/nixos/ssh.nix"
    "${self}/profiles/nixos/serial.nix"
    "${self}/profiles/nixos/zfs/common.nix"
    "${self}/profiles/nixos/zramSwap.nix"
    # STATE: sudo tailscale up (first auth is manual)
    "${self}/profiles/nixos/tailscale.nix"
    "${self}/profiles/nixos/dns/blocky-doq.nix"
    # Native multi-slot inference engine (github:carjorvaz/tiberius-infer).
    "${self}/profiles/nixos/tiberius-infer.nix"
    # Volatile TU102 full-rate tensor-core unlock at boot; see pkgs/turing-unlock.
    "${self}/profiles/nixos/turing-unlock.nix"
  ];

  options.cjv.tiberius.inferTuned = lib.mkOption {
    type = lib.types.bool;
    default = true;
    description = ''
      Enable the low-latency Cascade Lake inference kernel, explicit Zone-A/Zone-B
      NUMA split, worker core isolation, and runtime CPU/PCIe/NVML tuning on
      tiberius. Set to false in `specialisation.stock-fallback` for a 1-click
      stock-kernel boot entry.
    '';
  };

  config = lib.mkMerge [
    {
      boot = {
        initrd.availableKernelModules = [
          "xhci_pci"
          "ahci"
          "nvme"
          "usb_storage"
          "sd_mod"
        ];
        zfs.extraPools = [ "zdata" ];
        # DMA-from-pmem: allow FSDAX long-term pins (device DMA straight out of the
        # Optane pmem, no bounce copy). Off unless fsdax_longterm_pin=1 is set.
        # Infer-tuned only (kept in this position so the infer-tuned kernel drv
        # and cmdline stay bit-identical): stock-fallback boots the unpatched
        # cache.nixos.org kernel instead of compiling a second custom kernel.
        kernelPatches = lib.optional inferTuned {
          name = "fsdax-longterm-pin";
          patch = ../pkgs/kernel-patches/fsdax-longterm-pin.patch;
        };
        kernelParams = lib.optional inferTuned "fsdax_longterm_pin=1" ++ [
          "console=tty0"
          "console=ttyS0,115200n8"
          "console=ttyS1,115200n8"
        ];
        # Inherit base.nix's 64 MiB min_free_kbytes (the old 512 MiB + scale 200 were
        # for the retired 18.5 GB mmapped GGUF loader and forced early kswapd reclaim).
        # sysrq is armed so the Xid-storm watchdog can force a kernel reboot.
        kernel.sysctl = {
          "kernel.sysrq" = 1;
          "vm.watermark_scale_factor" = lib.mkForce 75;
          "vm.swappiness" = lib.mkForce 10;
        };
      };

      cjv.zfs.datasetProperties = {
        "zdata/local/data" = {
          recordsize = "1M";
          compression = "off";
          atime = "off";
          primarycache = "metadata";
        };
        "zroot/local/nix" = {
          atime = "off";
          compression = "lz4";
        };
        "zroot/safe/persist" = {
          atime = "off";
        };
      };

      networking = {
        hostName = "tiberius";
        hostId = "5eed08d7";
        # Static single-NIC host (USB Ethernet). networkd owns the link; the BMC is
        # the recovery path, not the NIC.
        useNetworkd = true;
        # Global useDHCP defaults to true, which lets dhcpcd claim every interface
        # and silently ignores per-interface static addresses.
        useDHCP = false;
        # networkd requires the default gateway to name its interface; scripted
        # networking accepts both forms.
        defaultGateway = {
          address = "192.168.1.1";
          interface = iface;
        };
        nameservers = [ "192.168.1.1" ];
        # Static in the low zone next to the remoteUnlock .2 precedent: the router
        # DHCP pool demonstrably covers .140-.217, so "next to trajanus" (.172)
        # would collide. Wake path is the BMC, not the NIC: the USB NIC cannot
        # signal wake, so power-on goes through IPMI (ipmitool -I lanplus ...).
        interfaces.${iface} = {
          useDHCP = false;
          ipv4.addresses = [
            {
              address = "192.168.1.3";
              prefixLength = 24;
            }
          ];
        };
      };

      systemd = {
        # blocky needs working upstream routes; wait for the USB NIC but ignore
        # tailscale0 so the wait cannot deadlock. The 60s cap keeps a missing NIC
        # from holding boot indefinitely (the BMC is the recovery path).
        network.wait-online = {
          enable = true;
          anyInterface = true;
          ignoredInterfaces = [ "tailscale0" ];
          timeout = 60;
        };

        services = {
          # Start blocky only after the link is online, otherwise its first upstream
          # probes fail with "network is unreachable".
          blocky.after = [ "network-online.target" ];

          # The card is factory-capped at 250 W and supports 280 W; under vLLM load
          # it drew 245 W at ~1724 MHz at the cap and 273-287 W at 1680-1800 MHz
          # unlocked. The campaign's same-window measurement read +1.6% on the agent
          # suite (inside the +/-4% single-run band) with the clock rise measured
          # independently. The limit reverts to 250 W on every driver load, so it is
          # re-applied here rather than left to a one-off nvidia-smi call.
          tiberius-gpu-power-limit = {
            description = "Raise the RTX 2080 Ti power limit to its 280 W maximum";
            wantedBy = [ "multi-user.target" ];
            after = [ "nvidia-persistenced.service" ];
            before = [ "tiberius-infer.service" ];
            requires = [ "nvidia-persistenced.service" ];
            serviceConfig = {
              Type = "oneshot";
              RemainAfterExit = true;
              ExecStart = "${lib.getBin config.hardware.nvidia.package}/bin/nvidia-smi -i 0 -pl 280";
            };
          };

          # A storm of Xid lines (hundreds per sampling window) means the GPU
          # channel is wedged: the engine cannot make progress and the driver floods
          # the journal with preemption retries. Stopping the engine releases the
          # channel it owns and keeps the exchange readable. Single Xid lines are
          # ignored; the threshold is deliberately far above transient noise.
          # Track kernel log progress via a monotonic journalctl cursor rather than
          # raw dmesg line counts, which saturate and wrap once the ring buffer fills.
          tiberius-gpu-xid-watch = {
            description = "Stop the inference engine on a GPU Xid storm";
            wantedBy = [ "multi-user.target" ];
            after = [ "multi-user.target" ];
            serviceConfig = {
              Type = "simple";
              Restart = "always";
              RestartSec = "30s";
              ExecStart = pkgs.writeShellScript "tiberius-xid-watch" ''
                set -u
                journalctl=${config.systemd.package}/bin/journalctl
                grep=${pkgs.gnugrep}/bin/grep
                logger=${pkgs.util-linux}/bin/logger
                sleep=${pkgs.coreutils}/bin/sleep
                cursor=/tmp/tiberius-xid-watch.cursor

                # Seed the cursor at the current kernel journal head so historical
                # Xid lines left over from before this unit started never trip it.
                "$journalctl" -k -n 0 --cursor-file="$cursor" >/dev/null 2>&1 || true

                count_new_xids() {
                  local out cnt
                  out=$("$journalctl" -k --cursor-file="$cursor" --no-pager -o cat 2>/dev/null || true)
                  cnt=$(printf '%s\n' "$out" | "$grep" -c 'NVRM: Xid' || true)
                  case "$cnt" in
                    ""|*[!0-9]*) printf '0\n' ;;
                    *) printf '%s\n' "$cnt" ;;
                  esac
                }

                while true; do
                  "$sleep" 30
                  delta=$(count_new_xids)
                  if [ "$delta" -gt 100 ]; then
                    "$logger" -t tiberius-xid-watch "Xid storm: +$delta NVRM: Xid lines in 30s; stopping inference engines"
                    ${config.systemd.package}/bin/systemctl stop tiberius-infer.service 2>/dev/null || true
                    "$sleep" 60
                    after=$(count_new_xids)
                    if [ "$after" -gt 100 ]; then
                      # The storm outlived the engine: the driver is wedged, and the
                      # normal shutdown path is known to hang here. Force a reboot.
                      "$logger" -t tiberius-xid-watch "Xid storm continues (+$after NVRM: Xid lines after engine stop); forcing reboot"
                      echo s > /proc/sysrq-trigger   # emergency sync: keep the journal record of the storm
                      echo b > /proc/sysrq-trigger
                    fi
                  fi
                done
              '';
              NoNewPrivileges = true;
              PrivateTmp = true;
              ProtectHome = true;
            };
          };

          # The two populated chassis fans are the loudest part of this box: the
          # BMC's automatic curve held SYS_FAN_1 at a fixed 100% duty (1400 RPM) and
          # swung SYS_FAN_3 between 61% and 90% (1200-2400 RPM) with the CPU while
          # the inference load kept the Optane DIMM at ~82C of its 85C critical.
          # The two-duty pin in `fanQuiet` (30% cold / 50% warm) measured the same
          # DIMM envelope as the automatic curve and drops the fans to 500/900 RPM
          # whenever nothing is hot.  This timer re-asserts the pin after a BMC
          # config reset and runs the thermal guard: crossing any threshold hands
          # the fans back to the BMC until the chassis cools well below the trip
          # points, so the pin cannot hide a rising trend.  The interface has no UI
          # or Redfish surface.
          tiberius-fan-quiet = {
            description = "Pin the chassis fans quietly, unless the chassis runs hot";
            serviceConfig = {
              Type = "oneshot";
              TimeoutStartSec = "120s";
              ExecStart = fanQuiet;
              NoNewPrivileges = true;
              PrivateTmp = true;
              ProtectHome = true;
            };
          };
        };

        timers.tiberius-fan-quiet = {
          description = "Re-assert the chassis fan pin and run its thermal guard";
          wantedBy = [ "timers.target" ];
          timerConfig = {
            OnBootSec = "30s";
            OnUnitActiveSec = "60s";
            AccuracySec = "5s";
          };
        };
      };

      # Remote builders are reached by the nix daemon (not by an interactive ssh
      # session), and the root filesystem rolls back on every boot: without
      # declarative host keys the daemon fails with "Host key verification failed"
      # and silently falls back to slow local CUDA builds.
      programs.ssh.knownHosts = {
        pius.publicKey = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIKAJul712iSthWHXLAgBh38x4lpjXgsTd2KzlP5Jnf55";
        trajanus.publicKey = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIPGoGQXDEcTd0T72g+YRzoQO30E09BvbfD9eBtcl3NRf";
      };

      nix = {
        settings.builders = [ "@/etc/nix/machines" ];
        distributedBuilds = true;
        # Builders over the tailnet; reachable once `sudo tailscale up` has run.
        buildMachines = [
          {
            hostName = "trajanus";
            sshUser = "nix-ssh";
            sshKey = "/persist/etc/ssh/builder@tiberius";
            systems = [ "x86_64-linux" ];
            protocol = "ssh-ng";
            maxJobs = 8;
            speedFactor = 3;
            supportedFeatures = [
              "nixos-test"
              "benchmark"
              "big-parallel"
              "kvm"
            ];
          }
          {
            hostName = "pius";
            sshUser = "nix-ssh";
            sshKey = "/persist/etc/ssh/builder@tiberius";
            systems = [ "x86_64-linux" ];
            protocol = "ssh-ng";
            maxJobs = 6;
            speedFactor = 2;
            supportedFeatures = [
              "nixos-test"
              "benchmark"
              "big-parallel"
              "kvm"
            ];
          }
        ];
        settings.trusted-public-keys = [
          "cache.nixos.org-1:6NCHdD59X431o0gWypbMrAURkbJ16ZPMQFGspcDShjY="
          "tiberius-builder-pius:Q6Ykvkqf0OoLCFqNMwjCns04A8OK+sOaZK0Tmy7ZMRE="
          "tiberius-builder-trajanus:njMvtYYB/ZQbSrjzquwrsuaclPHvIVxLmtJ1bPdyJOU="
        ];
      };

      # Override zramSwap.nix's 150% default (~235 GiB on 156 GiB RAM -> ~23 GiB).
      zramSwap.memoryPercent = lib.mkForce 15;

      environment.systemPackages = [
        pkgs.libndctl
        pkgs.strata-hy4
        pkgs.tiberius-infer
      ];

      # 4-way 2 MiB-striped LVM2 pool across Optane pmem1..4 (/dev/vg-optane/pool).
      fileSystems."/optane-pool" = {
        device = "/dev/disk/by-uuid/10a6705a-9711-4983-a4d3-e31117705d00";
        fsType = "xfs";
        options = [
          "dax=always"
          "noatime"
          "nodiratime"
          "nofail"
          "x-systemd.device-timeout=30"
        ];
        noCheck = true;
      };

      # Standalone Optane PMEM (/optane) mounted with FSDAX.
      fileSystems."/optane" = {
        device = "/dev/pmem0";
        fsType = "xfs";
        options = [
          "dax=always"
          "noatime"
          "nofail"
          "x-systemd.device-timeout=30"
        ];
        noCheck = true;
      };

      # NemoChonk-Nano-95B-A7B-Preview (MXFP4 + --trunk-q8 + built-in MTP-3) is
      # the default boot engine on this host: 4-slot 32K KV on Coop 11+1 threads
      # served directly on 0.0.0.0:8080 (tailnet-only via tailscale0), with the
      # 3.25 MiB rank-3 Heretic LoRA loaded live for zero-restart per-request
      # Official (`nemochonk-nano-95b`) <-> Uncensored (`nemochonk-nano-uncensored`)
      # toggling. Other models (`qfn`, `muse-glimmer-30b`, `dsv41`, `sq128`, etc.)
      # swap in ~10-35s without reboot via `ti-switch <preset>`.
      services = {
        lvm.enable = true;

        # A driver Xid storm fills the journal until the unit's own logs are evicted.
        # Keep the journal on disk with a much larger burst so an incident leaves
        # evidence; the impermanent root means it does not accumulate across boots.
        journald.settings.Journal = {
          Storage = "persistent";
          RateLimitIntervalSec = "10s";
          RateLimitBurst = 200000;
          SystemMaxUse = lib.mkForce "2G";
        };

        tiberius-infer = {
          enable = true;
          model = "nemochonk-nano";
          draftMode = "mtp";
          mtpDraftLen = 3;
          trunkQ8 = true;
          threads = 11;
          maxSlots = 4;
          maxContext = 32768;
          loraPath = "/optane/models/nemochonk-nano/NemoChonk-Nano-95B-A7B-Heretic-r3-LoRA.gguf";
          loraAlias = "nemochonk-nano-uncensored";
          thinkWrapFrac = 0.80;
          host = "0.0.0.0";
          port = 8080;
        };
      };

      # 1-click stock-kernel fallback boot entry (unpatched nixpkgs 6.18 kernel
      # substituted from cache.nixos.org with zero kernelPatches, so a deploy
      # never compiles a second custom kernel; stock-vermagic
      # hardware.turingUnlock, 8 GiB ZFS ARC, default mitigations and CPU
      # scheduler without isolcpus/numa=fake/fsdax_longterm_pin/tiberius-infer-tune).
      specialisation.stock-fallback.configuration = {
        system.nixos.tags = [ "stock-fallback" ];
        cjv.tiberius.inferTuned = lib.mkForce false;
      };

      nixpkgs.hostPlatform = lib.mkDefault "x86_64-linux";

      system.stateVersion = "26.05";
    }

    # Default low-latency inference mode on tiberius: combines a trimmed Cascade
    # Lake (`-march=cascadelake`, `CONFIG_PREEMPT_NONE`, `CONFIG_HZ_100`,
    # `CONFIG_NUMA_EMU`, `CONFIG_NUMA_BALANCING=n`, `NR_CPUS=64`) kernel splitting
    # 4-channel Zone-A (`[0x1000..0x203fffffff]`, 127.65 GiB, all CPUs local) =
    # node 0 from 1-channel Zone-B (`[0x2040000000..0x283fffffff]`, 32 GiB) =
    # node 1 via `numa=fake=129G,32G:10,21,21,10`, with factor-isolated runtime
    # and boot-only levers: perf gov + EPP=performance + EPB=0, Energy Efficient
    # Turbo disabled in MSR 0x1FC bit 19 while keeping C6 enabled, 2.4 GHz uncore
    # floor, 2 GiB ZFS ARC cap, THP defrag=defer, RTX 2080 Ti SM boost floor +
    # headless NVML 8000/+150 MHz V/F offsets + ClockPM cleared, GPU IRQ->cpu0,
    # `mitigations=off`, `pci=pcie_bus_perf` + `pcie_aspm=off`, and scheduler-
    # domain + tickless isolation on physical worker cores 1-11 (leaving cores 0
    # and 12-23 for SSH, systemd, ZFS, and maintenance).
    (lib.mkIf inferTuned {
      powerManagement.cpuFreqGovernor = "performance";

      # Use turing_unlock.ko rebuilt against the custom infer-tuned kernel
      # (stock-fallback re-enables hardware.turingUnlock with stock vermagic).
      hardware = {
        turingUnlock.enable = false;
        firmware = [ inferTuringUnlock.firmware ];
      };

      boot = {
        extraModulePackages = [ inferTuringUnlock.module ];
        initrd = {
          kernelModules = [ "turing_unlock" ];
          extraFirmwarePaths = map (
            f: "turing-unlock/${inferTuringUnlock.nvVersion}/${f}"
          ) inferTuringUnlock.firmwareFiles;
        };
        kernelModules = [ "msr" ];
        kernelPatches = [
          {
            name = "numa-emu-explicit-sizes";
            patch = numaEmuExplicitSizesPatch;
          }
          {
            name = "x86-cascadelake-march";
            patch = x86CascadelakeMarchPatch;
          }
          {
            name = "infer-tuned-kconfig";
            patch = null;
            structuredExtraConfig = with lib.kernel; {
              NUMA_EMU = lib.mkForce yes;
              NUMA_BALANCING = lib.mkForce no;
              PREEMPT_NONE = lib.mkForce yes;
              PREEMPT_DYNAMIC = lib.mkForce no;
              PREEMPT_LAZY = lib.mkForce no;
              PREEMPT = lib.mkForce no;
              HZ_100 = lib.mkForce yes;
              HZ_1000 = lib.mkForce no;
              NR_CPUS = lib.mkForce (freeform "64");
              MITIGATION_SLS = lib.mkForce no;
              SCHEDSTATS = lib.mkForce no;
              DEBUG_LIST = lib.mkForce no;
              HARDENED_USERCOPY = lib.mkForce no;
              INIT_ON_ALLOC_DEFAULT_ON = lib.mkForce no;
              RANDOMIZE_KSTACK_OFFSET_DEFAULT = lib.mkForce no;
            };
          }
        ];
        kernelParams = [
          "turing_unlock.targets=0000:17:00.0"
          "numa=fake=129G,32G:10,21,21,10"
          "mitigations=off"
          "pci=pcie_bus_perf"
          "pcie_aspm=off"
          "isolcpus=domain,managed_irq,1-11"
          "nohz_full=1-11"
          "rcu_nocbs=1-11"
          "irqaffinity=0,12"
          "kthread_cpus=0,12"
          "nowatchdog"
          "clocksource=tsc"
          "tsc=reliable"
          "zfs.zfs_arc_max=2147483648"
        ];
        kernel.sysctl = {
          "vm.stat_interval" = 120;
          "kernel.timer_migration" = 0;
          "kernel.sched_autogroup_enabled" = 0;
        };
      };

      environment.systemPackages = [
        pkgs.msr-tools
        pkgs.numactl
        pkgs.pciutils
      ];

      systemd = {
        tmpfiles.rules = [
          # Keep unbound kernel workqueues on core 0 + SMT sibling 12 (0x001001).
          "w /sys/devices/virtual/workqueue/cpumask - - - - 001001"
        ];

        services = {
          # Ban all non-CPU0 threads (including SMT sibling 12) so irqbalance
          # cannot migrate the NVIDIA GPU IRQ off CPU 0.
          irqbalance.environment.IRQBALANCE_BANNED_CPULIST = "1-23";

          # Prefer 4-channel Zone-A (node 0) for tiberius-infer while letting
          # page cache overflow cleanly to node 1; ti-dsv41 additionally pins its
          # bounded _R4/DSpark arenas to node 0 with MPOL_BIND.
          tiberius-infer = lib.mkIf config.services.tiberius-infer.enable {
            wants = [ "tiberius-infer-tune.service" ];
            after = [ "tiberius-infer-tune.service" ];
            serviceConfig = {
              NUMAPolicy = "preferred";
              NUMAMask = "0";
            };
          };

          tiberius-infer-tune = {
            description = "Apply runtime CPU/uncore/PCIe/GPU inference tuning";
            wantedBy = [ "multi-user.target" ];
            after = [
              "irqbalance.service"
              "nvidia-persistenced.service"
              "tiberius-gpu-power-limit.service"
              "systemd-modules-load.service"
            ];
            requires = [ "nvidia-persistenced.service" ];
            serviceConfig = {
              Type = "oneshot";
              RemainAfterExit = true;
              ExecStart = pkgs.writeShellScript "tiberius-infer-tune" ''
                set -u
                for f in /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference; do
                  [ -w "$f" ] && echo performance > "$f" || true
                done
                # Set IA32_ENERGY_PERF_BIAS (MSR 0x1B0) to 0 (maximum performance) across all CPUs.
                epb_set=0
                for f in /sys/devices/system/cpu/cpu*/power/energy_perf_bias; do
                  if [ -w "$f" ]; then
                    echo 0 > "$f" && epb_set=1 || true
                  fi
                done
                if [ "$epb_set" -eq 0 ]; then
                  ${pkgs.msr-tools}/bin/wrmsr -a 0x1b0 0 >/dev/null 2>&1 || true
                fi
                # Disable Energy Efficient Turbo (MSR 0x1FC bit 19 = 1) while keeping C6 intact.
                pctl=$(${pkgs.msr-tools}/bin/rdmsr -p 0 -u 0x1fc 2>/dev/null || true)
                if [ -n "$pctl" ]; then
                  new_pctl=$(( pctl | 0x80000 ))
                  if [ "$new_pctl" != "$pctl" ]; then
                    ${pkgs.msr-tools}/bin/wrmsr -a 0x1fc "$(printf '0x%x' "$new_pctl")" || true
                  fi
                fi
                unc_min=/sys/devices/system/cpu/intel_uncore_frequency/package_00_die_00/min_freq_khz
                [ -w "$unc_min" ] && echo 2400000 > "$unc_min" || true
                # Cap ZFS ARC at 2 GiB to reclaim 6 GiB of fast <129 GiB 4-channel DDR4.
                [ -w /sys/module/zfs/parameters/zfs_arc_max ] && echo 2147483648 > /sys/module/zfs/parameters/zfs_arc_max || true
                # Avoid synchronous THP compaction stalls while keeping madvise hugepages async via khugepaged.
                [ -w /sys/kernel/mm/transparent_hugepage/defrag ] && echo defer > /sys/kernel/mm/transparent_hugepage/defrag || true
                ${lib.getBin config.hardware.nvidia.package}/bin/nvidia-smi -i 0 -lgc 1500,2100 >/dev/null 2>&1 || true
                ${pkgs.python3}/bin/python3 ${nvmlTune} "${config.hardware.nvidia.package}/lib/libnvidia-ml.so.1" || true
                for irq in $(${pkgs.gawk}/bin/awk '/nvidia/ { gsub(":", "", $1); print $1 }' /proc/interrupts); do
                  [ -w "/proc/irq/$irq/smp_affinity_list" ] && echo 0 > "/proc/irq/$irq/smp_affinity_list" 2>/dev/null || true
                done
                devctl=$(${pkgs.pciutils}/bin/setpci -s 0000:17:00.0 CAP_EXP+08.w 2>/dev/null || true)
                if [ -n "$devctl" ]; then
                  new_devctl=$(printf '%04x' $(( (0x$devctl & ~0x7000) | 0x5000 )))
                  if [ "$new_devctl" != "$devctl" ]; then
                    ${pkgs.pciutils}/bin/setpci -s 0000:17:00.0 CAP_EXP+08.w="$new_devctl" || true
                  fi
                fi
                # Clear PCIe ClockPM (LnkCtl bit 8) on the RTX 2080 Ti to avoid clock-gating wake latency.
                lnkctl=$(${pkgs.pciutils}/bin/setpci -s 0000:17:00.0 CAP_EXP+10.w 2>/dev/null || true)
                if [ -n "$lnkctl" ]; then
                  new_lnkctl=$(printf '%04x' $(( 0x$lnkctl & ~0x0100 )))
                  if [ "$new_lnkctl" != "$lnkctl" ]; then
                    ${pkgs.pciutils}/bin/setpci -s 0000:17:00.0 CAP_EXP+10.w="$new_lnkctl" || true
                  fi
                fi
              '';
            };
          };
        };
      };
    })

    # Stock-kernel fallback mode (`specialisation.stock-fallback`): restores
    # stock-vermagic hardware.turingUnlock and 8 GiB ZFS ARC on 156 GiB RAM.
    (lib.mkIf (!inferTuned) {
      hardware.turingUnlock.enable = true;
      boot.kernelParams = [ "zfs.zfs_arc_max=8589934592" ];
    })
  ];
}
