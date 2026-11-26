{
  lib,
  stdenv,
  fetchFromGitHub,
  cmake,
  ninja,
  cudaPackages,
  symlinkJoin,
}:

# Strata inference engine (Qwen3.8-Flash-Next, CUDA sm_75).
#
# Built portably (STRATA_PORTABLE=ON, no -march=native) so remote builders
# (e.g. trajanus) can build deterministically for tiberius. With
# STRATA_BUILD_TESTS=OFF and STRATA_OWN_CPU_QUANT=ON, upstream skips ggml-cpu
# entirely and compiles strata_quant with explicit per-file ISA flags + runtime
# CPUID dispatch. See docs/VALIDATION.md for measured tuning history.
let
  c = cudaPackages;
  revision = "b28ca95e3e6847f2d5e317994f253b66716deeaa"; # v0.2.22 / engine 0.1.69

  cudaHome = symlinkJoin {
    name = "strata-cuda-home";
    paths = [
      c.cuda_nvcc
      (lib.getDev c.cuda_nvcc)
      (lib.getBin c.cuda_nvcc)
      c.cuda_cudart
      (lib.getDev c.cuda_cudart)
      (lib.getLib c.cuda_cudart)
      c.cuda_cccl
      c.libcublas
      (lib.getDev c.libcublas)
      (lib.getOutput "include" c.libcublas)
      (lib.getLib c.libcublas)
    ];
    postBuild = "ln -sfn lib $out/lib64";
  };
in
stdenv.mkDerivation {
  pname = "strata-engine";
  version = "0.1.69";

  src = fetchFromGitHub {
    owner = "Niko1221";
    repo = "Strata";
    rev = revision;
    hash = "sha256-NgirO05es3iS5ya4cJfK/PqUzlLJOhllQ6XYQvzG/0k=";
  };

  patches = [
    ./dax-dma.patch
    ./transactional-park.patch
    ./streamed-session-restore.patch
  ];

  # Upstream treats unknown env vars silently; assert every surviving patch
  # marker and active upstream contract stays wired at the pinned revision.
  postPatch = ''
    grep -q 'project(strata VERSION 0.1.69 ' engine/CMakeLists.txt || {
      echo "unexpected strata VERSION in engine/CMakeLists.txt" >&2; exit 1;
    }
    grep -q 'STRATA_REGISTER_DAX' engine/src/core/expert_source.cpp || {
      echo "dax-dma.patch lost STRATA_REGISTER_DAX" >&2; exit 1;
    }
    grep -q 'STRATA_REGISTER_DAX_MIB' engine/src/core/expert_source.cpp || {
      echo "dax-dma.patch lost STRATA_REGISTER_DAX_MIB" >&2; exit 1;
    }
    grep -q 'STRATA_DAX_TIMING' engine/src/core/expert_source.cpp || {
      echo "dax-dma.patch lost STRATA_DAX_TIMING" >&2; exit 1;
    }
    grep -q 'STRATA_REFILL_PIN_SRC' engine/src/program/generate.cpp || {
      echo "dax-dma.patch lost STRATA_REFILL_PIN_SRC" >&2; exit 1;
    }
    grep -q 'nothing evicted' engine/src/program/generate.cpp || {
      echo "transactional-park.patch lost pre-check refusal message" >&2; exit 1;
    }
    grep -q 'available + reclaimable' engine/src/program/generate.cpp || {
      echo "transactional-park.patch lost RAM pre-check (available + reclaimable)" >&2; exit 1;
    }
    grep -q 'session_file_restore_streamed' engine/src/program/generate.cpp || {
      echo "streamed-session-restore.patch lost session_file_restore_streamed" >&2; exit 1;
    }
    grep -q 'SessionStreamMeta' engine/include/strata/core/conversation_file.hpp || {
      echo "streamed-session-restore.patch lost SessionStreamMeta" >&2; exit 1;
    }
    grep -q "drafter's position/tags" engine/src/program/generate.cpp || {
      echo "streamed-session-restore.patch lost DFlash2 invalidate-after-restore" >&2; exit 1;
    }

    grep -q 'STRATA_BF16_TC' engine/src/prefill/gemm.cu || {
      echo "missing STRATA_BF16_TC in gemm.cu" >&2; exit 1;
    }
    grep -q 'STRATA_SM75_PERF' engine/include/strata/core/sm75_series.hpp || {
      echo "missing STRATA_SM75_PERF in sm75_series.hpp" >&2; exit 1;
    }
    grep -q 'STRATA_VNNI_TIER' engine/src/kernels/cpu/expert_layout.cpp || {
      echo "missing STRATA_VNNI_TIER gate in expert_layout.cpp" >&2; exit 1;
    }
    grep -q 'STRATA_STAGER_RING' engine/src/prefill/prefill.cpp || {
      echo "missing STRATA_STAGER_RING in prefill.cpp" >&2; exit 1;
    }
    grep -q 'STRATA_PREFILL_CPU_SHARE' engine/src/prefill/prefill.cpp || {
      echo "missing STRATA_PREFILL_CPU_SHARE in prefill.cpp" >&2; exit 1;
    }
    grep -q 'STRATA_UNBUFFERED_LOAD' engine/src/core/expert_source.cpp || {
      echo "missing STRATA_UNBUFFERED_LOAD in expert_source.cpp" >&2; exit 1;
    }
    grep -q 'STRATA_DF2_LOOKUP_SKIP' engine/include/strata/spec/window_rule.hpp || {
      echo "missing STRATA_DF2_LOOKUP_SKIP in window_rule.hpp" >&2; exit 1;
    }
    for v in STRATA_SPLIT_TIMING STRATA_KV_ROT STRATA_ROUTE_TAIL_SKIP STRATA_PCIE_FRAC_DEFAULT STRATA_HC_Q8; do
      grep -q "$v" engine/src/program/generate.cpp || {
        echo "missing $v in generate.cpp" >&2; exit 1;
      }
    done
    grep -A3 'o.pcie_frac_auto = ' engine/src/program/generate.cpp | grep -q '!pf_old' || {
      echo "STRATA_PCIE_FRAC_DEFAULT=old no longer disables PcieAuto" >&2; exit 1;
    }
    grep -q 'kv_fixed' terminal/strata_control/vram_fit.py || {
      echo "vram_fit lost kv_fixed hook (--kv-resident 0)" >&2; exit 1;
    }
    grep -q 'set(STRATA_GEOMETRY "flash_next"' engine/cmake/strata_geometry.cmake || {
      echo "compiled geometry default is no longer flash_next" >&2; exit 1;
    }
    for v in STRATA_BUILD_INKLING STRATA_BUILD_INKLING2 STRATA_BUILD_HY4; do
      grep -q "option($v " engine/CMakeLists.txt || {
        echo "missing shape-engine option $v in engine/CMakeLists.txt" >&2; exit 1;
      }
    done
    grep -q 'conversation_cache_swap_default_block_mib = 0' engine/include/strata/core/conversation_cache.hpp || {
      echo "conversation-cache host swap is no longer off by default" >&2; exit 1;
    }
  '';

  nativeBuildInputs = [
    cmake
    ninja
  ];

  buildInputs = [
    c.cuda_cudart
    c.libcublas
    c.cuda_cccl
  ];

  env = {
    CUDA_HOME = cudaHome;
    CUDA_PATH = cudaHome;
    CUDAToolkit_ROOT = cudaHome;
    CUDACXX = "${cudaHome}/bin/nvcc";
    CPATH = "${cudaHome}/include";
    CPLUS_INCLUDE_PATH = "${cudaHome}/include";
    LIBRARY_PATH = "${cudaHome}/lib";
  };

  cmakeDir = "../engine";

  cmakeFlags = [
    "-DSTRATA_ENABLE_CUDA=ON"
    "-DSTRATA_BUILD_TESTS=OFF"
    "-DSTRATA_PORTABLE=ON"
    "-DCMAKE_CUDA_ARCHITECTURES=75"
    "-DCMAKE_CUDA_COMPILER=${cudaHome}/bin/nvcc"
    "-DSTRATA_BUILD_INKLING=OFF"
    "-DSTRATA_BUILD_INKLING2=OFF"
    "-DSTRATA_BUILD_HY4=OFF"
    "-DSTRATA_OWN_CPU_QUANT=ON"
  ];

  # Build only the `strata` binary; skips unused bench/shape tools (and upstream
  # q8_gemv_bench which fails gcc 15 without <cstdint>).
  ninjaFlags = [ "strata" ];

  installPhase = ''
    runHook preInstall
    src="$NIX_BUILD_TOP/$sourceRoot"
    [ -d "$src" ] || src="$sourceRoot"
    mkdir -p $out/bin $out/share/strata/data
    install -m755 "$(find . -maxdepth 2 -type f -name strata | head -1)" $out/bin/strata
    cp -r "$src/terminal/serve" "$src/terminal/tools" "$src/terminal/strata_control" $out/share/strata/
    install -m644 "$src/terminal/data/expert-profile.bin" $out/share/strata/data/
    install -m644 "$src/terminal/data/gguf_fingerprints.json" $out/share/strata/data/
    runHook postInstall
  '';

  meta = with lib; {
    description = "Strata inference engine (Qwen3.8-Flash-Next, CUDA sm_75)";
    homepage = "https://github.com/Niko1221/Strata";
    license = licenses.mit;
    platforms = [ "x86_64-linux" ];
    mainProgram = "strata";
  };
}
