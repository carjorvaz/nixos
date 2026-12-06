#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODE="fast"
STATIC_ONLY=0
RUN_FULL=0
RUN_GPU=0
GPU_MODEL="all"
REMOTE_PLAN=0
ALLOW_LEGACY_TESTS=0
SEEDS="${TI_SIM_SEEDS:-64}"
TICKS="${TI_SIM_TICKS:-256}"
EXCLUDE_CRATES=()

if [[ -n "${TI_TIGER_EXCLUDE_CRATES:-}" ]]; then
  IFS=',' read -r -a _env_excl <<< "$TI_TIGER_EXCLUDE_CRATES"
  for c in "${_env_excl[@]}"; do
    [[ -n "$c" ]] && EXCLUDE_CRATES+=("$c")
  done
fi

usage() {
  cat <<'EOF'
Usage: ./scripts/verify.sh [OPTIONS]
  --fast                     Static checks + Python self-tests + cargo check/test (default)
  --static-only              Static checks + Python self-tests only (no cargo required)
  --full                     --fast + Cascade Lake release build + objdump VBMI + auto-discovered sm_75 PTX/SMEM audit
  --gpu                      --full + live GPU parity (use --model to scope)
  --model NAME               Target model for --gpu parity (default: all; e.g. hy4, dsv41, qwen4, inkling2, glm53, ergo)
  --remote-plan              Print canonical non-mutating air -> trajanus -> tiberius verification commands and exit
  --seeds N                  TI_SIM_SEEDS for deterministic simulation tests (default: 64)
  --ticks N                  TI_SIM_TICKS for deterministic simulation tests (default: 256)
  --allow-legacy-unit-tests  Forward --allow-legacy-unit-tests to tiger_check.py
  --exclude-crate NAME       Forward --exclude-crate NAME to tiger_check.py (repeatable)
  -h, --help                 Show this help
EOF
}

print_remote_plan() {
  cat <<EOF
Canonical non-mutating multi-host verification contract (never build Linux/Cargo on air):
  1. macOS air (eval & static only):
     ./tools/tiberius-infer/scripts/verify.sh --static-only
     ./scripts/repo_check.py --self-test && ./scripts/repo_check.py --strict
  2. Linux builder trajanus (offline DST/diff + Cascade Lake VBMI + sm_75 PTX/SMEM):
     ./tools/tiberius-infer/scripts/verify.sh --full --seeds ${SEEDS} --ticks ${TICKS}
  3. GPU host tiberius (idle preflight + live parity + interleaved A->Cand->B + frontier):
     nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
     ./tools/tiberius-infer/scripts/verify.sh --gpu --model ${GPU_MODEL} --seeds ${SEEDS}
     ./tools/tiberius-infer/scripts/frontier.py check && ./tools/tiberius-infer/scripts/frontier.py pareto
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --fast) MODE="fast"; shift ;;
    --static-only) MODE="static-only"; STATIC_ONLY=1; shift ;;
    --full) MODE="full"; RUN_FULL=1; shift ;;
    --gpu) MODE="gpu"; RUN_FULL=1; RUN_GPU=1; shift ;;
    --model)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --model requires a value" >&2
        exit 2
      fi
      GPU_MODEL="$2"
      shift 2
      ;;
    --remote-plan) REMOTE_PLAN=1; shift ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --ticks) TICKS="$2"; shift 2 ;;
    --allow-legacy-unit-tests) ALLOW_LEGACY_TESTS=1; shift ;;
    --exclude-crate) EXCLUDE_CRATES+=("$2"); shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "$REMOTE_PLAN" -eq 1 ]]; then
  print_remote_plan
  exit 0
fi

log_step() {
  printf '\n[verify.sh] ==> %s\n' "$1"
}

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "ERROR: python3 not found on PATH" >&2
  exit 1
fi

log_step "1/6 tiger_check.py --self-test"
"$PYTHON_BIN" scripts/tiger_check.py --self-test

log_step "2/6 tiger_check.py (TS-L01..TS-L07)"
TIGER_ARGS=()
if [[ "$ALLOW_LEGACY_TESTS" -eq 1 ]]; then
  TIGER_ARGS+=(--allow-legacy-unit-tests)
fi
for c in "${EXCLUDE_CRATES[@]}"; do
  TIGER_ARGS+=(--exclude-crate "$c")
done
"$PYTHON_BIN" scripts/tiger_check.py "${TIGER_ARGS[@]}"

log_step "3/6 frontier.py --self-test & check"
"$PYTHON_BIN" scripts/frontier.py --self-test
"$PYTHON_BIN" scripts/frontier.py check

log_step "4/6 bench_hy4.py & bench_dsv41.py --self-test"
"$PYTHON_BIN" scripts/bench_hy4.py --self-test
"$PYTHON_BIN" scripts/bench_dsv41.py --self-test

if [[ "$STATIC_ONLY" -eq 1 ]]; then
  printf '\n[verify.sh] PASS (mode=%s)\n' "$MODE"
  exit 0
fi

if ! command -v cargo >/dev/null 2>&1; then
  echo "ERROR: cargo not found on PATH (pass --static-only on eval-only hosts)" >&2
  exit 1
fi

UNAME_S="$(uname -s)"
UNAME_M="$(uname -m)"

if [[ "$UNAME_S" == "Linux" && "$UNAME_M" == "x86_64" ]]; then
  export RUSTFLAGS="${RUSTFLAGS:-"-C target-cpu=cascadelake -C target-feature=-avx512vbmi,-avx512vbmi2 -D warnings"}"
else
  export RUSTFLAGS="${RUSTFLAGS:-"-D warnings"}"
fi

log_step "5/6 cargo check & test --workspace --offline --locked (TI_SIM_SEEDS=$SEEDS TI_SIM_TICKS=$TICKS)"
cargo check --workspace --offline --locked
TI_SIM_SEEDS="$SEEDS" TI_SIM_TICKS="$TICKS" cargo test --workspace --offline --locked

if [[ "$RUN_FULL" -eq 1 ]]; then
  log_step "6/6 full release build + Cascade Lake zero-VBMI & sm_75 PTX audits"
  if [[ "$UNAME_S" == "Linux" && "$UNAME_M" == "x86_64" ]]; then
    RUSTFLAGS="-C target-cpu=cascadelake -C target-feature=-avx512vbmi,-avx512vbmi2 -D warnings" \
      cargo build --release --offline --locked --workspace

    if ! command -v objdump >/dev/null 2>&1; then
      echo "ERROR: objdump not found on PATH for VBMI audit" >&2
      exit 1
    fi

    VBMI_PATTERN='(^|[[:space:]])(vpermb|vpermi2b|vpermt2b|vpmultishiftqb|vpcompressb|vpexpandb)([[:space:]]|$)'
    AUDITED=0
    for bin in target/release/ti-*; do
      if [[ -f "$bin" && -x "$bin" && "$bin" != *.d && "$bin" != *.rlib && "$bin" != *.so ]]; then
        echo "  auditing VBMI: $bin"
        if objdump -d "$bin" | grep -Eq "$VBMI_PATTERN"; then
          echo "ERROR: forbidden AVX-512 VBMI/VBMI2 opcode found in $bin:" >&2
          objdump -d "$bin" | grep -E "$VBMI_PATTERN" | head -n 10 >&2
          exit 1
        fi
        AUDITED=$((AUDITED + 1))
      fi
    done
    if [[ "$AUDITED" -eq 0 ]]; then
      echo "ERROR: no target/release/ti-* binaries found to audit" >&2
      exit 1
    fi
    echo "  VBMI audit PASS ($AUDITED binaries clean)"

    NVCC_BIN="$(command -v nvcc || true)"
    if [[ -z "$NVCC_BIN" && -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]]; then
      NVCC_BIN="${CUDA_HOME}/bin/nvcc"
    fi
    if [[ -n "$NVCC_BIN" ]]; then
      PTX_TMP="$(mktemp -d)"
      trap 'rm -rf "$PTX_TMP"' EXIT
      PTX_BAN='m16n8k16|cp\.async|\.bf16'
      SMEM_CAP_BYTES=17920
      CU_FILES=()
      while IFS= read -r cu; do
        [[ -n "$cu" ]] && CU_FILES+=("$cu")
      done < <(find crates -type f -name '*.cu' | LC_ALL=C sort)
      if ((${#CU_FILES[@]} == 0)); then
        echo "ERROR: no CUDA kernel sources found under crates/" >&2
        exit 1
      fi
      PTX_AUDITED=0
      for cu in "${CU_FILES[@]}"; do
        safe_name="${cu//\//_}"
        ptx_out="$PTX_TMP/${safe_name%.cu}.ptx"
        echo "  compiling & auditing sm_75 PTX + SMEM (<=${SMEM_CAP_BYTES} B): $cu"
        NVCC_FLAGS=(-O3 -arch=sm_75 --use_fast_math -ptx)
        case "$cu" in
          crates/ti-cuda/kernels/sm75_*.cu) ;;
          *) NVCC_FLAGS+=(-std=c++17) ;;
        esac
        "$NVCC_BIN" "${NVCC_FLAGS[@]}" "$cu" -o "$ptx_out"
        if grep -Eq "$PTX_BAN" "$ptx_out"; then
          echo "ERROR: forbidden sm_80+ PTX opcode found in $ptx_out:" >&2
          grep -En "$PTX_BAN" "$ptx_out" | head -n 10 >&2
          exit 1
        fi
        "$PYTHON_BIN" - "$ptx_out" "$SMEM_CAP_BYTES" <<'PY'
import re
import sys
from pathlib import Path

ptx_path = Path(sys.argv[1])
cap = int(sys.argv[2])
raw_text = ptx_path.read_text(encoding="utf-8", errors="replace")
text = re.sub(r"/\*.*?\*/", "", raw_text, flags=re.DOTALL)
type_bytes = {
    "b8": 1, "u8": 1, "s8": 1, "pred": 1,
    "b16": 2, "u16": 2, "s16": 2, "f16": 2,
    "b32": 4, "u32": 4, "s32": 4, "f32": 4,
    "b64": 8, "u64": 8, "s64": 8, "f64": 8,
}
entry_re = re.compile(r"(?:^|\s)\.entry\s+([A-Za-z0-9_.$]+)")
func_re = re.compile(r"(?:^|\s)\.func(?:\s*\([^)]*\))?\s+([A-Za-z0-9_.$]+)")
shared_re = re.compile(
    r"^\s*\.shared\b(?:\s+\.align\s+\d+)?(?:\s+\.v([24]))?\s+\.([a-z0-9]+)(?:\s+\.align\s+\d+)?\s+([A-Za-z0-9_.$]+)(?:\[(\d+)\])?\s*;"
)
mangled_local_re = re.compile(r"^_ZZ(\d+)([A-Za-z0-9_]+)")

totals = {}
pending_scope = None
cur_scope = None
brace_depth = 0

for raw in text.splitlines():
    line = raw.split("//", 1)[0]
    if brace_depth == 0:
        m_e = entry_re.search(line)
        if m_e:
            pending_scope = f"entry:{m_e.group(1)}"
        else:
            m_f = func_re.search(line)
            if m_f:
                pending_scope = f"func:{m_f.group(1)}"

    if ".extern" not in line:
        m_s = shared_re.match(line)
        if m_s:
            vec = int(m_s.group(1) or "1")
            tb = type_bytes.get(m_s.group(2), 4)
            sym = m_s.group(3)
            count = int(m_s.group(4) or "1")
            nbytes = vec * tb * count
            if cur_scope is not None:
                bucket = cur_scope
            else:
                m_z = mangled_local_re.match(sym)
                if m_z:
                    klen = int(m_z.group(1))
                    kname = m_z.group(2)[:klen]
                    bucket = f"module:{kname}" if kname else f"module_sym:{sym}"
                else:
                    bucket = f"module_sym:{sym}"
            totals[bucket] = totals.get(bucket, 0) + nbytes

    opens = line.count("{")
    closes = line.count("}")
    if brace_depth == 0 and opens > 0 and pending_scope is not None:
        cur_scope = pending_scope
        totals.setdefault(cur_scope, 0)
        pending_scope = None
    brace_depth = max(0, brace_depth + opens - closes)
    if brace_depth == 0:
        cur_scope = None
        if ";" in line and opens == 0:
            pending_scope = None

bad = [(k, v) for k, v in sorted(totals.items()) if v > cap]
if bad:
    for k, v in bad:
        print(f"ERROR: {ptx_path.name} scope {k} static SMEM {v} B > {cap} B cap", file=sys.stderr)
    sys.exit(1)
PY
        PTX_AUDITED=$((PTX_AUDITED + 1))
      done
      echo "  sm_75 PTX & SMEM audit PASS ($PTX_AUDITED kernels clean)"
    else
      if [[ "$RUN_GPU" -eq 1 || "${TI_REQUIRE_NVCC:-0}" == "1" ]]; then
        echo "ERROR: nvcc not found on PATH or CUDA_HOME/bin/nvcc" >&2
        exit 1
      fi
      echo "  WARN: nvcc not found on PATH; skipping live PTX compile audit (static TS-L06 already passed)"
    fi
  else
    echo "  INFO: skipping x86_64-linux VBMI/PTX release audit on ${UNAME_S}/${UNAME_M}"
  fi
fi

if [[ "$RUN_GPU" -eq 1 ]]; then
  log_step "GPU live parity verification (RTX 2080 Ti, model=$GPU_MODEL)"
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found for --gpu mode" >&2
    exit 1
  fi
  if [[ "$GPU_MODEL" == "all" || "$GPU_MODEL" == "hy4" ]]; then
    HY4_STRATA="${TI_HY4_STRATA:-/optane-pool/models/hy4-flash/Hy4-Flash-SQ-128.strata}"
    HY4_ENGRAM="${TI_HY4_ENGRAM:-/optane-pool/models/hy4-flash/Hy4-Flash-Engram-Q8.strata}"
    HY4_ORACLE="${TI_HY4_ORACLE:-/optane-pool/hy4-oracle}"
    if [[ -x target/release/ti-hy4-parity && -f "$HY4_STRATA" && -d "$HY4_ORACLE" ]]; then
      echo "  running ti-hy4-parity --gpu"
      ./target/release/ti-hy4-parity \
        --strata "$HY4_STRATA" \
        --engram "$HY4_ENGRAM" \
        --oracle "$HY4_ORACLE" \
        --gpu
    else
      echo "ERROR: missing target/release/ti-hy4-parity, $HY4_STRATA, or $HY4_ORACLE" >&2
      exit 1
    fi
  fi
  if [[ "$GPU_MODEL" == "all" || "$GPU_MODEL" == "dsv41" ]]; then
    DSV41_GGUF="${TI_DSV41_GGUF:-/data/models/dsv41-iq2xxs/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf}"
    if [[ -x target/release/ti-dsv41-parity && -f "$DSV41_GGUF" ]]; then
      echo "  running ti-dsv41-parity"
      ./target/release/ti-dsv41-parity "$DSV41_GGUF"
    else
      echo "ERROR: missing target/release/ti-dsv41-parity or $DSV41_GGUF" >&2
      exit 1
    fi
  fi
  if [[ "$GPU_MODEL" != "all" && "$GPU_MODEL" != "hy4" && "$GPU_MODEL" != "dsv41" ]]; then
    PARITY_BIN="target/release/ti-${GPU_MODEL}-parity"
    if [[ ! -x "$PARITY_BIN" ]]; then
      echo "ERROR: missing model parity binary $PARITY_BIN for --model $GPU_MODEL" >&2
      exit 1
    fi
    echo "  running $PARITY_BIN"
    if [[ -n "${TI_MODEL_GGUF:-}" ]]; then
      "./$PARITY_BIN" "$TI_MODEL_GGUF"
    else
      "./$PARITY_BIN"
    fi
  fi
fi

printf '\n[verify.sh] PASS (mode=%s)\n' "$MODE"
