{
  lib,
  stdenv,
  fetchFromGitHub,
  cmake,
  ninja,
  cudaPackages,
  symlinkJoin,
  zstd,
}:

# Strata Hy4-Flash inference engine (Tencent Hy4-Flash 220B-A12B .strata, CUDA sm_75).
#
# Built portably (STRATA_PORTABLE=ON, no -march=native, no preferLocalBuild) so
# remote builders (e.g. trajanus) can build deterministically for tiberius.
# Note on Cascade Lake-SP (Xeon Gold 6246, no AVX512-VBMI): upstream
# hy4_cpu_k512.cpp gates its AVX-512 tier on AVX512-VBMI, so strata-hy4
# selects the AVX2+FMA+F16C tier at runtime via CPUID.
#
# Reference launch invocations on tiberius (156 GiB DDR4 + RTX 2080 Ti 22 GiB + /optane-pool):
#   1. Export tokenizer once from the .strata manifest:
#        strata-hy4 --export-tokenizer /optane-pool/models/hy4-flash/Hy4-Flash-SQ-128.strata /var/lib/strata-hy4/tokenizer
#        python3 $out/share/strata/tools/hy4_tokenizer.py ... (or serve/hy4_kind.py via server.py)
#   2. Hy4-Flash SQ-128 (113.65 GB pack + 67.58 GB Engram-Q8; ~13 GiB VRAM + ~93 GiB RAM = 100% RAM+VRAM resident):
#        HY4_VCACHE_FRAC=0.35 strata-hy4 --serve \
#          --native /optane-pool/models/hy4-flash/Hy4-Flash-SQ-128.strata \
#          --engram /optane-pool/models/hy4-flash/Hy4-Flash-Engram-Q8.strata \
#          --kv q8 --draft dfly2 --max-context 131072 --session-reuse 1 \
#          --ram-experts-gb 120 \
#          --conversation-cache-dir /optane-pool/hy4-convcache --conversation-cache-gib 40
#   3. Hy4-Flash SQ-96 (89.58 GB pack + 67.58 GB Engram-Q8; ~13 GiB VRAM + ~70 GiB RAM, extra RAM headroom):
#        HY4_VCACHE_FRAC=0.35 strata-hy4 --serve \
#          --native /optane-pool/models/hy4-flash/Hy4-Flash-SQ-96.strata \
#          --engram /optane-pool/models/hy4-flash/Hy4-Flash-Engram-Q8.strata \
#          --kv q8 --draft dfly2 --max-context 131072 --session-reuse 1 \
#          --ram-experts-gb 96 \
#          --conversation-cache-dir /optane-pool/hy4-convcache --conversation-cache-gib 40
let
  c = cudaPackages;
  revision = "b28ca95e3e6847f2d5e317994f253b66716deeaa"; # v0.2.22 / strata-hy4 0.1.67

  cudaHome = symlinkJoin {
    name = "strata-hy4-cuda-home";
    paths = [
      c.cuda_nvcc
      (lib.getDev c.cuda_nvcc)
      (lib.getBin c.cuda_nvcc)
      c.cuda_cudart
      (lib.getDev c.cuda_cudart)
      (lib.getLib c.cuda_cudart)
      c.cuda_crt
      c.cccl
      c.libcublas
      (lib.getDev c.libcublas)
      (lib.getOutput "include" c.libcublas)
      (lib.getLib c.libcublas)
    ];
    postBuild = "ln -sfn lib $out/lib64";
  };
in
stdenv.mkDerivation {
  pname = "strata-hy4";
  version = "0.1.67";

  src = fetchFromGitHub {
    owner = "Niko1221";
    repo = "Strata";
    rev = revision;
    hash = "sha256-NgirO05es3iS5ya4cJfK/PqUzlLJOhllQ6XYQvzG/0k=";
  };

  # Assert upstream CLI/env contracts remain wired at the pinned revision.
  postPatch = ''
    grep -q '#define HY4_VERSION "0.1.67"' engine/src/hy4flash/run/hy4_main.hip.cpp || {
      echo "unexpected HY4_VERSION in hy4_main.hip.cpp" >&2; exit 1;
    }
    grep -q 'option(STRATA_BUILD_HY4 ' engine/CMakeLists.txt || {
      echo "missing STRATA_BUILD_HY4 option in engine/CMakeLists.txt" >&2; exit 1;
    }
    grep -q 'HY4_VCACHE_FRAC' engine/src/hy4flash/run/hy4_gpu_model.hip.h || {
      echo "missing HY4_VCACHE_FRAC in hy4_gpu_model.hip.h" >&2; exit 1;
    }
    for flag in '--kv' '--draft' '--engram' '--serve' '--conversation-cache-dir' '--ram-experts-gb'; do
      grep -q -- "$flag" engine/src/hy4flash/run/hy4_main.hip.cpp || {
        echo "missing $flag in hy4_main.hip.cpp" >&2; exit 1;
      }
    done
  '';

  nativeBuildInputs = [
    cmake
    ninja
  ];

  buildInputs = [
    c.cuda_cudart
    c.cuda_crt
    c.libcublas
    c.cccl
    zstd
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
    "-DSTRATA_BUILD_HY4=ON"
    "-DSTRATA_ENABLE_CUDA=ON"
    "-DSTRATA_BUILD_TESTS=OFF"
    "-DSTRATA_PORTABLE=ON"
    "-DCMAKE_CUDA_ARCHITECTURES=75"
    "-DCMAKE_CUDA_COMPILER=${cudaHome}/bin/nvcc"
    "-DSTRATA_BUILD_INKLING=OFF"
    "-DSTRATA_BUILD_INKLING2=OFF"
    "-DSTRATA_OWN_CPU_QUANT=ON"
  ];

  ninjaFlags = [ "strata-hy4" ];

  installPhase = ''
    runHook preInstall
    src="$NIX_BUILD_TOP/$sourceRoot"
    [ -d "$src" ] || src="$sourceRoot"
    mkdir -p $out/bin $out/share/strata/data
    install -m755 "$(find . -maxdepth 2 -type f -name strata-hy4 | head -1)" $out/bin/strata-hy4
    cp -r "$src/terminal/serve" "$src/terminal/tools" "$src/terminal/strata_control" $out/share/strata/
    install -m644 "$src/terminal/data/hy4-sources.json" $out/share/strata/data/
    runHook postInstall
  '';

  meta = with lib; {
    description = "Strata Hy4-Flash inference engine (Tencent Hy4-Flash 220B-A12B, CUDA sm_75)";
    homepage = "https://github.com/Niko1221/Strata";
    license = licenses.mit;
    platforms = [ "x86_64-linux" ];
    mainProgram = "strata-hy4";
  };
}
