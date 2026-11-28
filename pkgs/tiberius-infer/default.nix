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

# tiberius-infer: Rust + hand-written sm_75 PTX inference engine for Hy4-Flash
# on RTX 2080 Ti (22 GiB VRAM) + Cascade Lake-SP (AVX2/FMA/VNNI, 0 AVX512-VBMI).
let
  c = cudaPackages;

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
    export RUSTFLAGS="-C target-cpu=cascadelake -D warnings"
    cargo build --release --offline --locked --workspace

    mkdir -p ptx_out
    for cu in sm75_sk_gemv sm75_mhc_attn sm75_hy4_ops; do
      "${cudaHome}/bin/nvcc" -O3 -arch=sm_75 --use_fast_math -ptx \
        "crates/ti-cuda/kernels/$cu.cu" -o "ptx_out/$cu.ptx"
    done

    runHook postBuild
  '';

  doCheck = true;

  checkPhase = ''
    runHook preCheck

    export CARGO_HOME="$TMPDIR/cargo-home"
    export RUSTFLAGS="-C target-cpu=cascadelake -D warnings"
    cargo test --workspace --offline --locked

    if objdump -d target/release/ti-server target/release/ti-hy4-parity \
      | grep -qE 'vpermb|vpermi2b|vpermt2b|vpmultishiftqb'; then
      echo "ERROR: AVX512-VBMI opcode leaked into Cascade Lake binary" >&2
      exit 1
    fi

    if grep -qE 'm16n8k16|cp\.async|\.bf16' ptx_out/*.ptx; then
      echo "ERROR: forbidden sm_80+ PTX opcode in precompiled PTX" >&2
      exit 1
    fi

    runHook postCheck
  '';

  installPhase = ''
    runHook preInstall

    mkdir -p "$out/bin" "$out/share/tiberius-infer/ptx"
    install -m755 target/release/ti-server "$out/bin/ti-server"
    install -m755 target/release/ti-hy4-parity "$out/bin/ti-hy4-parity"
    install -m755 target/release/ti-inspect "$out/bin/ti-inspect"
    install -m755 target/release/ti-roofline "$out/bin/ti-roofline"
    install -m644 ptx_out/*.ptx "$out/share/tiberius-infer/ptx/"

    for bin in ti-server ti-hy4-parity ti-inspect ti-roofline; do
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

  meta = {
    description = "tiberius-infer Hy4-Flash inference server and diagnostics (CUDA sm_75, Cascade Lake-SP)";
    platforms = [ "x86_64-linux" ];
    mainProgram = "ti-server";
  };
}
