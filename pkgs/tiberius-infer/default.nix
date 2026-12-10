{
  lib,
  stdenv,
  cargo,
  rustc,
  makeWrapper,
  cudaPackages,
  symlinkJoin,
  zstd,
}:

# tiberius-infer: Rust + hand-written sm_75 PTX inference engine for Hy4-Flash,
# DeepSeek-V4.1-Flash, Qwen3.8-Flash-Next, and Qwen4-35B-A3B on RTX 2080 Ti
# (22 GiB VRAM) + Cascade Lake-SP (AVX-512 VNNI, 0 AVX512-VBMI).
let
  c = cudaPackages;

  binaries = [
    "ti-server"
    "ti-hy4-parity"
    "ti_qwen4_parity"
    "ti-inspect"
    "ti-roofline"
    "ti-dsv41-bench"
    "ti-dsv41-parity"
    "ti-dsv41-cpubench"
    "ti-gguf-inspect"
    "ti-cpu-bench"
    "ti-cuda-smoke"
    "ti-cuda-trunk-bench"
    "ti-engram-bench"
    "ti-sim"
  ];

  cudaHome = symlinkJoin {
    name = "tiberius-infer-cuda-home";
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
  pname = "tiberius-infer";
  version = "0.1.0";

  src = lib.fileset.toSource {
    root = ../../tools/tiberius-infer;
    fileset = lib.fileset.unions [
      ../../tools/tiberius-infer/Cargo.toml
      ../../tools/tiberius-infer/Cargo.lock
      ../../tools/tiberius-infer/configs
      ../../tools/tiberius-infer/crates
    ];
  };

  nativeBuildInputs = [
    cargo
    rustc
    makeWrapper
    cudaHome
    zstd
  ];

  env = {
    CUDA_HOME = cudaHome;
    CUDA_PATH = cudaHome;
    CPATH = "${cudaHome}/include";
    CPLUS_INCLUDE_PATH = "${cudaHome}/include";
  };

  buildPhase = ''
    runHook preBuild

    export CARGO_HOME="$TMPDIR/cargo-home"
    export RUSTFLAGS="-C target-cpu=cascadelake -C target-feature=-avx512vbmi,-avx512vbmi2 -D warnings"
    cargo build --release --offline --locked --workspace

    mkdir -p ptx_out
    for cu in sm75_sk_gemv sm75_mhc_attn sm75_hy4_ops; do
      "${cudaHome}/bin/nvcc" -O3 -arch=sm_75 --use_fast_math -ptx \
        "crates/ti-cuda/kernels/$cu.cu" -o "ptx_out/$cu.ptx"
    done
    "${cudaHome}/bin/nvcc" -O3 -arch=sm_75 -std=c++17 --use_fast_math -ptx \
      "crates/ti-dsv41/kernels/dsv41_sm75.cu" -o "ptx_out/dsv41_sm75.ptx"
    "${cudaHome}/bin/nvcc" -O3 -arch=sm_75 -std=c++17 --use_fast_math -ptx \
      "crates/ti-qwen4/kernels/qwen4_sm75.cu" -o "ptx_out/qwen4_sm75.ptx"

    runHook postBuild
  '';

  doCheck = true;

  checkPhase = ''
    runHook preCheck

    export CARGO_HOME="$TMPDIR/cargo-home"
    export RUSTFLAGS="-C target-cpu=cascadelake -C target-feature=-avx512vbmi,-avx512vbmi2 -D warnings"
    cargo test --release --workspace --offline --locked

    if objdump -d \
      ${lib.concatMapStringsSep " \\\n      " (bin: "target/release/${bin}") binaries} \
      | grep -qE '(^|[[:space:]])(vpermb|vpermi2b|vpermt2b|vpmultishiftqb|vpcompressb|vpexpandb|vpcompressw|vpexpandw|vpshld|vpshrd)([[:space:]]|$)'; then
      echo "ERROR: AVX512-VBMI opcode leaked into Cascade Lake binary" >&2
      exit 1
    fi

    test -s ptx_out/qwen4_sm75.ptx
    if grep -qE 'm16n8k16|cp\.async|\.bf16' ptx_out/*.ptx; then
      echo "ERROR: forbidden sm_80+ PTX opcode in precompiled PTX" >&2
      exit 1
    fi

    runHook postCheck
  '';

  installPhase = ''
    runHook preInstall

    mkdir -p "$out/bin" "$out/share/tiberius-infer/ptx"
    for bin in ${lib.concatStringsSep " " binaries}; do
      install -m755 "target/release/$bin" "$out/bin/$bin"
    done
    install -m644 ptx_out/*.ptx "$out/share/tiberius-infer/ptx/"

    for bin in ${lib.concatStringsSep " " binaries}; do
      wrapProgram "$out/bin/$bin" \
        --prefix PATH : "${lib.makeBinPath [ zstd ]}" \
        --set-default TI_PTX_DIR "$out/share/tiberius-infer/ptx" \
        --suffix LD_LIBRARY_PATH : "${
          lib.makeLibraryPath [
            c.cuda_cudart
            c.libcublas
          ]
        }"
    done

    runHook postInstall
  '';

  passthru = {
    inherit binaries;
  };

  meta = {
    description = "tiberius-infer Hy4-Flash, DeepSeek-V4.1-Flash, and Qwen4/QFN inference server and diagnostics (CUDA sm_75, Cascade Lake-SP)";
    platforms = [ "x86_64-linux" ];
    mainProgram = "ti-server";
  };
}
