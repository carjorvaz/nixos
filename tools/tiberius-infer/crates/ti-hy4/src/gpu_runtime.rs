//! `Hy4GpuRuntime`: Hybrid `sm_75` RTX 2080 Ti + Cascade Lake `ti-cpu` runtime for `Hy4-Flash`.
//!
//! Phase 3b levers (`L1 + L2 + L3`):
//! - **L1 (`cuBLAS` batched prefill `M <= 256`)**: dynamic `libcublas.so.12` Tensor Core FP16->FP32
//!   GEMM for `M >= 16` via a single reusable FP16 staging buffer, sparse `lm_head` on logit-emitting
//!   rows only (`<= 16`), and fallback to `__dp4a` GEMV for `M < 16` or missing `libcublas.so.12`.
//! - **L2 (Decode fast path)**: zero-alloc pre-resolved 42-layer tensor handles, fused `S_K`
//!   `k_mla_prep_q_sk` / `k_mla_vup_gate_sk` for `M <= 8` (`~4.2 GB/tok` saved), async persistent
//!   `ti-cpu` `MoePool` overlap with GPU `shared_experts` + VRAM experts, and Decode CUDA Graph
//!   capture (`M in {1, 2, 4, 8}`).
//! - **L3 (`TIEXPROF` real-trace hot-expert profiling)**: `--record-expert-profile` /
//!   `--expert-profile` global `(count desc, bytes asc)` VRAM placement under `<= 21.0 GiB` watchdog.

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use ti_cpu::{ExpertMeta, MoePool, SkCode, HY4_D, HY4_E, HY4_TOPK};
use ti_cuda::{
    CublasHandle, CudaBuffer, CudaContext, CudaEvent, CudaFunction, CudaGraphExec, CudaModule,
    CudaPinnedBuffer, CudaStream, CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_32F,
};
use ti_engram::{engram_hash, ENGRAM_COLS, ENGRAM_ROW_BYTES};
use ti_format::{Hy4Config, WeightFormat};
use ti_kv::{KvDtype, PagedKvPool, SeqKvState, KV_BLOCK_SIZE};
use ti_sched::{compute_target_probs, DraftCandidate, SamplingParams};

use crate::attn::AttnPrecision;
use crate::dfly2::{
    dfly_tensor_candidates, resolve_dfly_tensor, DevTensorDesc, DflyDevState, DflyLayerDevHandles,
    DraftMode, DFLY_BMAX, DFLY_DEFAULT_MAX_K, DFLY_HIDDEN, DFLY_KMAX, DFLY_MASK_ID,
    DFLY_MLP_INTER, DFLY_NH, DFLY_NUM_LAYERS, DFLY_Q_LORA, DFLY_TARGET_KV_LAYERS,
    DFLY_TOPN_CANDS,
};
use crate::engram_layer::EngramRuntime;
use crate::profile::{
    load_expert_profile, rank_experts_by_profile, save_expert_profile, StepProfile, HY4_MOE_LAYERS,
};
use crate::vcache::{
    AdaptiveVcache, GpuExpertEntry, VcachePromoteCmd, VcacheSlotState, VPROM_MAX_PER_LAYER,
    VPROM_RING,
};
use crate::weights::{weight_fmt_to_sk, Hy4Weights};

pub const MAX_BATCH: usize = 256;
pub const ATTN_SUBCHUNK: usize = MAX_BATCH;
pub const MAX_PREFILL_CHUNK: usize = 2048;
pub const MAX_LOGIT_ROWS: usize = 16;
pub const DEFAULT_PREFILL_CHUNK: usize = 2048;
pub const PREFILL_K_BLK: usize = 512;
pub const VRAM_HARD_CAP_BYTES: usize = 21_018usize * 1024 * 1024; // 20.53 GiB (leaves ~480 MiB driver margin below 21,504 MiB watchdog)

#[derive(Clone, Copy)]
struct PrefillAttnLayout {
    hc: usize,
    q_f16_off: usize,
    qb_f16_off: usize,
    k_tile_off: usize,
    s_tile_off: usize,
    p_tile_off: usize,
    ctx_tile_off: usize,
    m_state_off: usize,
    l_state_off: usize,
    tile_corr_off: usize,
    total_bytes: usize,
}

impl PrefillAttnLayout {
    fn new(max_nh: usize) -> Self {
        let align256 = |n: usize| (n + 255) & !255;
        let hc = max_nh.min(32).max(1);
        let q_f16_off = 0usize;
        let q_f16_sz = align256(MAX_BATCH * max_nh * 576 * 2);
        let tail_base = q_f16_off + q_f16_sz;
        // qb_f16 is used only during prep_q; attention tile buffers reuse the same tail region.
        let qb_f16_off = tail_base;
        let qb_f16_sz = align256(MAX_BATCH * max_nh * 256 * 2);

        let k_tile_off = tail_base;
        let s_tile_off = k_tile_off + align256(PREFILL_K_BLK * 576 * 2);
        let p_tile_off = s_tile_off + align256(hc * MAX_BATCH * PREFILL_K_BLK * 4);
        let ctx_tile_off = p_tile_off + align256(hc * MAX_BATCH * PREFILL_K_BLK * 2);
        let m_state_off = ctx_tile_off + align256(hc * MAX_BATCH * 512 * 4);
        let ml_sz = align256(max_nh * MAX_BATCH * 4);
        let l_state_off = m_state_off + ml_sz;
        let tile_corr_off = l_state_off + ml_sz;
        let attn_tail_end = tile_corr_off + ml_sz;
        let total_bytes = (tail_base + qb_f16_sz).max(attn_tail_end);
        Self {
            hc,
            q_f16_off,
            qb_f16_off,
            k_tile_off,
            s_tile_off,
            p_tile_off,
            ctx_tile_off,
            m_state_off,
            l_state_off,
            tile_corr_off,
            total_bytes,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GpuRuntimeOptions {
    pub mmap_experts: bool,
    pub threads: usize,
    pub vram_experts_mib: usize,
    pub vcache_frac: f32,
    pub vcache_decay: f64,
    pub vcache_max_swaps: usize,
    pub pcie_miss_frac: f32,
    pub moe_hi: bool,
    pub max_kv_tokens: usize,
    pub kv_dtype: KvDtype,
    pub max_swa_slots: usize,
    pub use_cuda_graphs: bool,
    pub prefill_chunk: usize,
    pub prefill_cpu_frac: f32,
    pub draft_mode: DraftMode,
    pub dfly_max_k: usize,
    pub dfly_conf_threshold: f32,
    pub expert_profile_path: Option<PathBuf>,
    pub record_profile_path: Option<PathBuf>,
}

impl Default for GpuRuntimeOptions {
    fn default() -> Self {
        Self {
            mmap_experts: true,
            threads: 12,
            vram_experts_mib: 0,
            vcache_frac: 0.35,
            vcache_decay: crate::vcache::VCACHE_DECAY,
            vcache_max_swaps: 2,
            pcie_miss_frac: -1.0,
            moe_hi: true,
            max_kv_tokens: 32768,
            kv_dtype: KvDtype::Q8,
            max_swa_slots: 8,
            use_cuda_graphs: true,
            prefill_chunk: DEFAULT_PREFILL_CHUNK,
            prefill_cpu_frac: 0.75,
            draft_mode: DraftMode::Off,
            dfly_max_k: DFLY_DEFAULT_MAX_K,
            dfly_conf_threshold: 0.30,
            expert_profile_path: None,
            record_profile_path: None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct TrunkDevTensor {
    dev_ptr: u64,
    bytes: usize,
    format: WeightFormat,
    n: usize,
    k: usize,
}

#[derive(Clone, Copy)]
struct HcTriple {
    fn_ptr: u64,
    scale_ptr: u64,
    base_ptr: u64,
    norm_ptr: u64,
}

struct EngramGpuConsts {
    d_lnw: CudaBuffer,
    d_kvb: CudaBuffer,
    d_egate: CudaBuffer,
    d_pre_gamma: CudaBuffer,
    d_hcs: CudaBuffer,
}

struct EngramDevHandles {
    key_projs: [TrunkDevTensor; 4],
    value_proj: TrunkDevTensor,
    consts: EngramGpuConsts,
}

#[derive(Clone, Copy)]
struct LayerDevHandles {
    is_swa: bool,
    nh: usize,
    theta: f32,
    kv_cache_ptr: u64,
    attn_hc: HcTriple,
    q_a: TrunkDevTensor,
    q_a_norm_ptr: u64,
    q_b: TrunkDevTensor,
    linear_gate: TrunkDevTensor,
    kv_a: TrunkDevTensor,
    kv_a_norm_ptr: u64,
    kv_b: TrunkDevTensor,
    kv_b_code: i32, // 0 if F32, else 3..=8
    sinks_ptr: u64,
    o_proj: TrunkDevTensor,
    post_proj_norm_ptr: u64,
    mlp_hc: HcTriple,
    // L0 dense MLP
    dense_gate: Option<TrunkDevTensor>,
    dense_up: Option<TrunkDevTensor>,
    dense_down: Option<TrunkDevTensor>,
    dense_post_norm_ptr: u64,
    // L1..41 MoE
    router_gate: Option<TrunkDevTensor>,
    router_bias_ptr: u64,
    routed_down: Option<TrunkDevTensor>,
    sh_gate: Option<TrunkDevTensor>,
    sh_up: Option<TrunkDevTensor>,
    sh_down: Option<TrunkDevTensor>,
    routed_up: Option<TrunkDevTensor>,
    combine_norm_ptr: u64,
}

#[derive(Clone, Copy)]
struct HeadDevHandles {
    embed_ptr: u64,
    hc_head: HcTriple,
    lm_head: TrunkDevTensor,
}

struct VpromSlot {
    h_stage: CudaPinnedBuffer,
    ev_evict_safe: CudaEvent,
    ev_done: CudaEvent,
    pending: Option<VcachePromoteCmd>,
}

/// Sequences & tokens passed into one continuous-batching `step_batch` iteration.
pub struct BatchTokenStep<'a> {
    pub tokens: &'a [i32],
    pub positions: &'a [i32],
    pub tok_histories: &'a [&'a [i32]],
    pub seq_states: &'a [&'a SeqKvState],
    pub phys_slots: &'a [(usize, usize)], // (dsa_slot, swa_slot) per token
    pub logit_rows: &'a [usize],           // subset of 0..m (len <= MAX_LOGIT_ROWS) to emit logits for
}

struct DecodeGraphSet {
    embed: CudaGraphExec,
    engram: Vec<Option<CudaGraphExec>>,
    part_a: Vec<CudaGraphExec>,
    part_b: Vec<Option<CudaGraphExec>>,
    head: Option<CudaGraphExec>,
}

struct Kernels {
    _mod_sk: CudaModule,
    _mod_mhc: CudaModule,
    _mod_ops: CudaModule,
    k_quant: CudaFunction,
    k_s3k: CudaFunction,
    k_s4k: CudaFunction,
    k_s5k: CudaFunction,
    k_s6k: CudaFunction,
    k_s8k: CudaFunction,
    k_q8row: CudaFunction,
    k_f32_row: CudaFunction,
    k_hc_pre: CudaFunction,
    k_hc_post: CudaFunction,
    k_embed: CudaFunction,
    k_engram_rows: CudaFunction,
    k_engram_apply: CudaFunction,
    k_rmsnorm: CudaFunction,
    k_kv_write_f16: CudaFunction,
    k_kv_write_q8: CudaFunction,
    k_dequant_sk: CudaFunction,
    k_dequant_sk_f16: CudaFunction,
    k_dequant_q8row_f16: CudaFunction,
    k_f32_to_f16: CudaFunction,
    k_mla_prep_q: CudaFunction,
    k_mla_prep_q_sk: CudaFunction,
    k_mla_paged_attn: CudaFunction,
    k_mla_vup_gate: CudaFunction,
    k_mla_vup_gate_sk: CudaFunction,
    k_swiglu_unclamped: CudaFunction,
    k_swiglu_clamp_sq: CudaFunction,
    k_router_topk: CudaFunction,
    k_expert_accum: CudaFunction,
    k_argmax: CudaFunction,
    k_gather_rows: CudaFunction,
    k_mla_pack_q_rope_f16: CudaFunction,
    k_mla_init_state: CudaFunction,
    k_kv_gather_f16: CudaFunction,
    k_swa_commit_stage: CudaFunction,
    k_zero_f32: CudaFunction,
    k_expert_scatter_add: CudaFunction,
    k_mla_tile_softmax: CudaFunction,
    k_mla_accum_ctx_tile: CudaFunction,
    k_mla_finalize_ctx_f16: CudaFunction,
    k_mul_sigmoid_gate: CudaFunction,
    k_embed_s8k: CudaFunction,
    k_dfly_mtp_add: CudaFunction,
    k_dfly_rms_resid: CudaFunction,
    k_add_vec: CudaFunction,
    k_dfly_conf_score: CudaFunction,
    k_dfly_paged_attn: CudaFunction,
    k_swa_snapshot: CudaFunction,
    k_swa_restore: CudaFunction,
    k_dfly_topn: CudaFunction,
    k_dfly_cand_score: CudaFunction,
}

pub(crate) fn audit_ptx(stem: &str, ptx: &[u8]) -> Result<(), String> {
    let txt = String::from_utf8_lossy(ptx);
    for forbidden in ["m16n8k16", "cp.async", ".bf16"] {
        if txt.contains(forbidden) {
            return Err(format!("forbidden sm_80+ PTX opcode '{forbidden}' in {stem}"));
        }
    }
    Ok(())
}

fn compile_and_audit_ptx(cu_path: &Path) -> Result<Vec<u8>, String> {
    let stem = cu_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("kernel");
    let out_ptx = std::env::temp_dir().join(format!("ti_hy4_{stem}_{}.ptx", std::process::id()));
    let status = Command::new("nvcc")
        .args(["-O3", "-arch=sm_75", "--use_fast_math", "-ptx"])
        .arg(cu_path)
        .arg("-o")
        .arg(&out_ptx)
        .status()
        .map_err(|e| format!("failed invoking nvcc on {}: {e}", cu_path.display()))?;
    if !status.success() {
        return Err(format!("nvcc -arch=sm_75 failed on {}", cu_path.display()));
    }
    let ptx = std::fs::read(&out_ptx).map_err(|e| format!("read PTX {}: {e}", out_ptx.display()))?;
    let _ = std::fs::remove_file(&out_ptx);
    audit_ptx(stem, &ptx)?;
    Ok(ptx)
}

fn load_or_compile_ptx(stem: &str) -> Result<Vec<u8>, String> {
    if let Some(dir) = std::env::var_os("TI_PTX_DIR") {
        let cand = PathBuf::from(dir).join(format!("{stem}.ptx"));
        if cand.is_file() {
            let ptx = std::fs::read(&cand).map_err(|e| format!("read PTX {}: {e}", cand.display()))?;
            audit_ptx(stem, &ptx)?;
            return Ok(ptx);
        }
    }
    if let Some(cand) = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|b| b.join("../share/tiberius-infer/ptx").join(format!("{stem}.ptx"))))
    {
        if cand.is_file() {
            let ptx = std::fs::read(&cand).map_err(|e| format!("read PTX {}: {e}", cand.display()))?;
            audit_ptx(stem, &ptx)?;
            return Ok(ptx);
        }
    }
    compile_and_audit_ptx(&cuda_kernels_dir().join(format!("{stem}.cu")))
}

fn cuda_kernels_dir() -> PathBuf {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest_dir.join("../ti-cuda/kernels")
}

/// Full hybrid GPU+CPU inference runtime for `Hy4-Flash`.
///
/// NOTE: `ctx: CudaContext` is strictly the LAST field so `decode_graphs`, `cublas`, `kernels`,
/// `stream`, device buffers, and pinned host buffers all drop BEFORE `cuCtxDestroy_v2`.
pub struct Hy4GpuRuntime {
    pub weights: Hy4Weights,
    pub engram: Option<EngramRuntime>,
    pub moe_pool: MoePool,
    pub kv_pool: PagedKvPool,
    pub prec: AttnPrecision,
    pub use_cuda_graphs: bool,
    pub prefill_chunk: usize,
    pub max_chunk: usize,
    pub prefill_cpu_frac: f32,
    pub has_cublas: bool,
    pub moe_hi: bool,
    pub dfly_max_k: usize,
    pub total_vram_bytes: usize,
    pub vram_experts_loaded: usize,
    pub last_profile: StepProfile,
    pub total_profile: StepProfile,

    decode_graphs: HashMap<usize, DecodeGraphSet>,
    cublas: Option<CublasHandle>,
    pub stream: CudaStream,
    stream_d2h: CudaStream,
    stream_vprom: CudaStream,
    stream_pcie: CudaStream,
    ev_router_ready: CudaEvent,
    ev_d2h_done: CudaEvent,
    kernels: Kernels,

    _d_trunk: CudaBuffer,
    layers: Vec<LayerDevHandles>,
    engram_handles: Vec<Option<EngramDevHandles>>,
    head: HeadDevHandles,
    engram_layer_map: Vec<Option<usize>>,

    _d_dsa_kv: CudaBuffer,
    d_swa_kv: CudaBuffer,
    swa_layer_stride: usize,
    swa_slot_bytes: usize,
    d_swa_stage: CudaBuffer,
    d_swa_stage_slots: CudaBuffer,

    d_vram_experts: Option<CudaBuffer>,
    vram_experts: Vec<Option<GpuExpertEntry>>, // len = 41 * 512
    pub vcache: AdaptiveVcache,
    vprom_ring: Vec<VpromSlot>,
    vprom_cursor: usize,
    d_pcie_scratch: [CudaBuffer; 2],
    h_pcie_stage: [CudaPinnedBuffer; 2],
    ev_pcie_ready: [CudaEvent; 2],
    ev_pcie_done: [CudaEvent; 2],
    pcie_miss_frac: f32,
    pcie_auto: bool,
    vcache_max_swaps: usize,
    pending_d2d_promotes: Vec<VcachePromoteCmd>,

    // L1 reusable FP16 staging (excl. lm_head) + L4 prefill FlashAttention layout
    max_w_f16_elems: usize,
    prefill_layout: PrefillAttnLayout,
    d_w_f16: CudaBuffer,
    d_x_f16: CudaBuffer,

    // Pre-allocated scratchpads (zero per-token GPU allocations)
    d_ids: CudaBuffer,
    d_pos: CudaBuffer,
    d_phys_dsa: CudaBuffer,
    d_phys_swa: CudaBuffer,
    d_block_tables: CudaBuffer,
    d_swa_rings: CudaBuffer,
    d_seq_lens: CudaBuffer,

    d_x: CudaBuffer,
    d_x_logits: CudaBuffer,
    d_cur: CudaBuffer,
    d_post: CudaBuffer,
    d_q_a: CudaBuffer,
    d_qr: CudaBuffer,
    d_q_b: CudaBuffer,
    d_gate: CudaBuffer,
    d_kv_a: CudaBuffer,
    d_kv_b_f32: CudaBuffer,
    d_qa: CudaBuffer,
    d_ctx: CudaBuffer,
    d_o_buf: CudaBuffer,
    d_o_proj: CudaBuffer,

    d_qs1: CudaBuffer,
    d_d1: CudaBuffer,
    d_s1: CudaBuffer,
    d_qs2: CudaBuffer,
    d_d2: CudaBuffer,
    d_s2: CudaBuffer,

    d_eng_raw: CudaBuffer,
    d_eng_valid: CudaBuffer,
    d_eng_er: CudaBuffer,
    d_eng_kv: CudaBuffer,

    d_mlp_g: CudaBuffer,
    d_mlp_u: CudaBuffer,
    d_mlp_h: CudaBuffer,
    d_router_logits: CudaBuffer,
    d_eids: CudaBuffer,
    d_ew: CudaBuffer,
    d_z_in: CudaBuffer,
    d_z_out: CudaBuffer,
    d_z_cpu: CudaBuffer,
    d_y_pairs: CudaBuffer,
    d_pos_of: CudaBuffer,
    d_f2: CudaBuffer,
    d_f3m: CudaBuffer,
    d_logits: CudaBuffer,
    d_argmax: CudaBuffer,
    d_gpu_tok_idx: CudaBuffer,
    d_gpu_tok_w: CudaBuffer,

    // Pinned host staging buffers
    h_ids: CudaPinnedBuffer,
    h_pos: CudaPinnedBuffer,
    h_phys_dsa: CudaPinnedBuffer,
    h_phys_swa: CudaPinnedBuffer,
    h_block_tables: CudaPinnedBuffer,
    h_swa_rings: CudaPinnedBuffer,
    h_seq_lens: CudaPinnedBuffer,
    h_eng_raw: CudaPinnedBuffer,
    h_eng_valid: CudaPinnedBuffer,
    h_eids: CudaPinnedBuffer,
    h_ew: CudaPinnedBuffer,
    h_z_in: CudaPinnedBuffer,
    h_z_cpu: CudaPinnedBuffer,
    h_pos_of: CudaPinnedBuffer,
    h_gpu_tok_idx: CudaPinnedBuffer,
    h_gpu_tok_w: CudaPinnedBuffer,
    h_logits: CudaPinnedBuffer,

    // Pre-allocated CPU step scratchpads (zero per-layer allocs)
    scratch_cpu_eids: Vec<i32>,
    scratch_pos_of: Vec<i32>,
    scratch_gpu_tok_idx: Vec<i32>,
    scratch_gpu_tok_w: Vec<f32>,
    scratch_gpu_eids: Vec<usize>,
    scratch_gpu_counts: [usize; HY4_E],
    scratch_gpu_offsets: [usize; HY4_E],
    scratch_gpu_cursors: [usize; HY4_E],
    scratch_gpu_q_flat: Vec<usize>,
    scratch_layer_misses: Vec<(usize, f32)>,
    scratch_pcie_eids: Vec<usize>,
    scratch_miss_counts: [usize; HY4_E],
    scratch_pcie_scores: Vec<(usize, f32)>,
    scratch_row_ids: [u64; ENGRAM_COLS],
    dfly_cand_ids: Vec<i32>,
    dfly_cand_scores: Vec<f32>,

    // L3 real-trace expert histogram
    expert_counts: Vec<u64>,
    record_profile_path: Option<PathBuf>,
    recorded_steps: u64,

    // L5 DFlash2 speculative decoder state
    pub dfly: Option<DflyDevState>,
    pub dfly_conf_threshold: f32,

    arena_pinned: bool,
    pinned_ranges: Vec<(usize, usize)>,
    _arena_pins: Vec<ti_cuda::CudaHostRegistration>,
    // Keep CudaContext dead last so all CUDA objects destroy before cuCtxDestroy_v2!
    pub ctx: CudaContext,
}

impl Drop for Hy4GpuRuntime {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        let _ = self.stream_d2h.synchronize();
        let _ = self.stream_vprom.synchronize();
        let _ = self.stream_pcie.synchronize();
        let _ = self.flush_expert_profile();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PreparedLinearInput {
    CublasF16,
    Q8G64,
    Raw,
}

impl Hy4GpuRuntime {
    pub fn load(
        strata_path: &Path,
        engram_path: Option<&Path>,
        mmap_experts: bool,
        threads: usize,
        vram_experts_mib: usize,
        max_kv_tokens: usize,
        kv_dtype: KvDtype,
        max_swa_slots: usize,
    ) -> Result<Self, String> {
        Self::load_with_options(
            strata_path,
            engram_path,
            GpuRuntimeOptions {
                mmap_experts,
                threads,
                vram_experts_mib,
                max_kv_tokens,
                kv_dtype,
                max_swa_slots,
                ..Default::default()
            },
        )
    }

    pub fn load_with_options(
        strata_path: &Path,
        engram_path: Option<&Path>,
        opts: GpuRuntimeOptions,
    ) -> Result<Self, String> {
        let weights = Hy4Weights::open(strata_path, opts.mmap_experts, None, opts.threads)?;
        let engram = match engram_path {
            Some(ep) => Some(EngramRuntime::open(ep, &weights.sf)?),
            None => None,
        };
        let moe_pool = MoePool::new(opts.threads);
        let cfg = weights.cfg().clone();

        let ctx = CudaContext::new(0)?;
        let dev = ctx.device_info(0)?;
        if dev.cc_major < 7 || (dev.cc_major == 7 && dev.cc_minor < 5) {
            return Err(format!(
                "GPU {} compute cap {}.{} < 7.5",
                dev.name, dev.cc_major, dev.cc_minor
            ));
        }
        let stream = ctx.new_stream()?;
        let stream_d2h = ctx.new_stream()?;
        let stream_vprom = ctx.new_stream()?;
        let stream_pcie = ctx.new_stream()?;
        let ev_router_ready = ctx.new_event()?;
        let ev_d2h_done = ctx.new_event()?;
        let cublas = CublasHandle::new().ok();
        let has_cublas = cublas.is_some();

        let ptx_sk = load_or_compile_ptx("sm75_sk_gemv")?;
        let ptx_mhc = load_or_compile_ptx("sm75_mhc_attn")?;
        let ptx_ops = load_or_compile_ptx("sm75_hy4_ops")?;

        let mod_sk = ctx.load_ptx(&ptx_sk)?;
        let mod_mhc = ctx.load_ptx(&ptx_mhc)?;
        let mod_ops = ctx.load_ptx(&ptx_ops)?;

        let kernels = Kernels {
            k_quant: mod_sk.function("k_quantize_q8_1_g64")?,
            k_s3k: mod_sk.function("k_gemv_s3k_dp4a")?,
            k_s4k: mod_sk.function("k_gemv_s4k_dp4a")?,
            k_s5k: mod_sk.function("k_gemv_s5k_dp4a")?,
            k_s6k: mod_sk.function("k_gemv_s6k_dp4a")?,
            k_s8k: mod_sk.function("k_gemv_s8k_dp4a")?,
            k_q8row: mod_sk.function("k_gemv_q8row_dp4a")?,
            k_f32_row: mod_sk.function("k_gemv_f32_row")?,
            k_hc_pre: mod_mhc.function("k_hc_pre_mix_norm_f32")?,
            k_hc_post: mod_mhc.function("k_add_rms_post_f32")?,
            k_embed: mod_ops.function("k_embed_s8k_hc_f32")?,
            k_engram_rows: mod_ops.function("k_engram_rows_f32")?,
            k_engram_apply: mod_ops.function("k_engram_apply_f32")?,
            k_rmsnorm: mod_ops.function("k_rmsnorm_f32")?,
            k_kv_write_f16: mod_ops.function("k_kv_write_paged_f16")?,
            k_kv_write_q8: mod_ops.function("k_kv_write_paged_q8")?,
            k_dequant_sk: mod_ops.function("k_dequant_sk_matrix_f32")?,
            k_dequant_sk_f16: mod_ops.function("k_dequant_sk_matrix_f16")?,
            k_dequant_q8row_f16: mod_ops.function("k_dequant_q8row_f16")?,
            k_f32_to_f16: mod_ops.function("k_f32_to_f16")?,
            k_mla_prep_q: mod_ops.function("k_mla_prep_q_f32")?,
            k_mla_prep_q_sk: mod_ops.function("k_mla_prep_q_sk")?,
            k_mla_paged_attn: mod_ops.function("k_mla_paged_attn_f32")?,
            k_mla_vup_gate: mod_ops.function("k_mla_vup_gate_f32")?,
            k_mla_vup_gate_sk: mod_ops.function("k_mla_vup_gate_sk")?,
            k_swiglu_unclamped: mod_ops.function("k_swiglu_unclamped_f32")?,
            k_swiglu_clamp_sq: mod_ops.function("k_swiglu_clamp_div_sq_f32")?,
            k_router_topk: mod_ops.function("k_router_topk16_f32")?,
            k_expert_accum: mod_ops.function("k_gpu_expert_accumulate_f32")?,
            k_argmax: mod_ops.function("k_argmax_f32")?,
            k_gather_rows: mod_ops.function("k_gather_rows_f32")?,
            k_mla_pack_q_rope_f16: mod_ops.function("k_mla_pack_q_rope_f16")?,
            k_mla_init_state: mod_ops.function("k_mla_init_state_f32")?,
            k_kv_gather_f16: mod_ops.function("k_kv_gather_f16")?,
            k_swa_commit_stage: mod_ops.function("k_swa_commit_stage")?,
            k_zero_f32: mod_ops.function("k_zero_f32")?,
            k_expert_scatter_add: mod_ops.function("k_expert_scatter_add_f32")?,
            k_mla_tile_softmax: mod_ops.function("k_mla_tile_softmax_f32_f16")?,
            k_mla_accum_ctx_tile: mod_ops.function("k_mla_accum_ctx_tile_f32")?,
            k_mla_finalize_ctx_f16: mod_ops.function("k_mla_finalize_ctx_f16")?,
            k_mul_sigmoid_gate: mod_ops.function("k_mul_sigmoid_gate_f32")?,
            k_embed_s8k: mod_ops.function("k_embed_s8k_f32")?,
            k_dfly_mtp_add: mod_ops.function("k_dfly_mtp_add_f32")?,
            k_dfly_rms_resid: mod_ops.function("k_dfly_rms_resid_f32")?,
            k_add_vec: mod_ops.function("k_add_vec_f32")?,
            k_dfly_conf_score: mod_ops.function("k_dfly_conf_score_f32")?,
            k_dfly_paged_attn: mod_ops.function("k_dfly_paged_attn_f32")?,
            k_swa_snapshot: mod_ops.function("k_swa_snapshot_slots")?,
            k_swa_restore: mod_ops.function("k_swa_restore_slots")?,
            k_dfly_topn: mod_ops.function("k_dfly_topn_f32")?,
            k_dfly_cand_score: mod_ops.function("k_dfly_cand_score_s8k")?,
            _mod_sk: mod_sk,
            _mod_mhc: mod_mhc,
            _mod_ops: mod_ops,
        };

        // 1. Upload all Hy4 trunk tensors (skipping DFlash2 `model.dfly_layers.*`)
        let mut names: Vec<String> = weights
            .manifest
            .trunk_tensors
            .keys()
            .filter(|n| !n.starts_with("model.dfly_layers."))
            .cloned()
            .collect();
        names.sort();

        let mut trunk_map: HashMap<String, TrunkDevTensor> = HashMap::with_capacity(names.len());
        let mut trunk_offsets: HashMap<String, (usize, usize, WeightFormat, usize, usize)> =
            HashMap::with_capacity(names.len());
        let mut trunk_cursor = 0usize;
        let mut max_w_f16_elems = 16_384usize * 3072usize; // fallback 96 MiB
        let mut actual_max_elems = 0usize;

        for name in &names {
            let tt = &weights.manifest.trunk_tensors[name];
            let aligned_off = (trunk_cursor + 255) & !255;
            let bytes = tt.bytes as usize;
            let (n, k) = match tt.shape.len() {
                2 => (tt.shape[0] as usize, tt.shape[1] as usize),
                1 => (tt.shape[0] as usize, 1),
                _ => (bytes, 1),
            };
            if tt.shape.len() == 2
                && name != "lm_head.weight"
                && name != "model.embed_tokens.weight"
            {
                actual_max_elems = actual_max_elems.max(n * k);
            }
            trunk_offsets.insert(name.clone(), (aligned_off, bytes, tt.format, n, k));
            trunk_cursor = aligned_off + bytes;
        }
        if actual_max_elems > 0 {
            max_w_f16_elems = actual_max_elems;
        }

        let d_trunk = ctx.alloc_bytes(trunk_cursor)?;
        let trunk_base = d_trunk.as_device_ptr();
        {
            for name in &names {
                let (_, src) = weights.trunk_tensor(name)?;
                let (off, bytes, format, n, k) = trunk_offsets[name];
                d_trunk.upload_at_async(off, src, &stream)?;
                trunk_map.insert(
                    name.clone(),
                    TrunkDevTensor {
                        dev_ptr: trunk_base + off as u64,
                        bytes,
                        format,
                        n,
                        k,
                    },
                );
            }
            stream.synchronize()?;
        }

        let req_t = |k: &str| -> Result<TrunkDevTensor, String> {
            trunk_map
                .get(k)
                .copied()
                .ok_or_else(|| format!("missing GPU trunk tensor '{k}'"))
        };
        let req_hc = |p: &str, norm: &str| -> Result<HcTriple, String> {
            Ok(HcTriple {
                fn_ptr: req_t(&format!("{p}.hc_fn"))?.dev_ptr,
                scale_ptr: req_t(&format!("{p}.hc_scale"))?.dev_ptr,
                base_ptr: req_t(&format!("{p}.hc_base"))?.dev_ptr,
                norm_ptr: req_t(norm)?.dev_ptr,
            })
        };

        // 2. Allocate PagedKvPool + GPU KV buffers
        let max_dsa_blocks = (opts.max_kv_tokens + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
        let max_swa_rings = opts.max_swa_slots.max(1);
        let mut kv_pool = PagedKvPool::new(
            cfg.is_swa.clone(),
            cfg.window,
            opts.kv_dtype,
            max_dsa_blocks,
            max_swa_rings,
        );
        kv_pool.set_require_swa_snapshots(true);
        let sb = opts.kv_dtype.slot_bytes();
        let dsa_layer_stride = max_dsa_blocks * KV_BLOCK_SIZE * sb;
        let swa_layer_stride = max_swa_rings * cfg.window * sb;
        let d_dsa_kv = ctx.alloc_bytes((kv_pool.n_dsa_layers * dsa_layer_stride).max(64))?;
        let d_swa_kv = ctx.alloc_bytes((kv_pool.n_swa_layers * swa_layer_stride).max(64))?;

        let mut dsa_layer_idx = vec![None; cfg.n_layers];
        let mut swa_layer_idx = vec![None; cfg.n_layers];
        let (mut d_c, mut s_c) = (0usize, 0usize);
        for il in 0..cfg.n_layers {
            if cfg.is_swa[il] {
                swa_layer_idx[il] = Some(s_c);
                s_c += 1;
            } else {
                dsa_layer_idx[il] = Some(d_c);
                d_c += 1;
            }
        }

        // Pre-resolve all 42 layer handles + Engram handles + Head handles
        let mut engram_layer_map = vec![None; cfg.n_layers];
        let mut engram_handles: Vec<Option<EngramDevHandles>> = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            engram_handles.push(None);
        }
        if engram.is_some() {
            for (mo, &layer_id) in weights.manifest.engram.layers.iter().enumerate() {
                let il = layer_id as usize;
                engram_layer_map[il] = Some(mo);
                let p_eng = format!("model.layers.{il}.engram_layer");
                let mut lnw = Vec::with_capacity(ENGRAM_COLS * 96);
                for c in 0..ENGRAM_COLS {
                    lnw.extend(weights.read_f32_vec(&format!("{p_eng}.lookup_per_head_norms.{c}.weight"))?);
                }
                let mut kv_bias = Vec::with_capacity(5 * cfg.hidden);
                for j in 0..4 {
                    kv_bias.extend(weights.read_f32_vec(&format!("{p_eng}.key_projs.{j}.bias"))?);
                }
                kv_bias.extend(weights.read_f32_vec(&format!("{p_eng}.value_proj.bias"))?);

                let mut egate = Vec::with_capacity(4 * cfg.hidden);
                let mut hcs = Vec::with_capacity(4 * cfg.hidden);
                for j in 0..4 {
                    let nk = weights.read_f32_vec(&format!("{p_eng}.norm_key.{j}.weight"))?;
                    let nq = weights.read_f32_vec(&format!("{p_eng}.norm_query.{j}.weight"))?;
                    for (&a, &b) in nk.iter().zip(nq.iter()) {
                        egate.push(a * b);
                    }
                    hcs.extend(weights.read_f32_vec(&format!("{p_eng}.unified_per_hc_scales.{j}"))?);
                }
                let pre_gamma = weights.read_f32_vec(&format!("{p_eng}.unified_pre_gamma"))?;

                let d_lnw = ctx.alloc_bytes(lnw.len() * 4)?;
                let d_kvb = ctx.alloc_bytes(kv_bias.len() * 4)?;
                let d_egate = ctx.alloc_bytes(egate.len() * 4)?;
                let d_pre_gamma = ctx.alloc_bytes(pre_gamma.len() * 4)?;
                let d_hcs = ctx.alloc_bytes(hcs.len() * 4)?;
                d_lnw.upload_async(&lnw, &stream)?;
                d_kvb.upload_async(&kv_bias, &stream)?;
                d_egate.upload_async(&egate, &stream)?;
                d_pre_gamma.upload_async(&pre_gamma, &stream)?;
                d_hcs.upload_async(&hcs, &stream)?;
                stream.synchronize()?;
                engram_handles[il] = Some(EngramDevHandles {
                    key_projs: [
                        req_t(&format!("{p_eng}.key_projs.0.weight"))?,
                        req_t(&format!("{p_eng}.key_projs.1.weight"))?,
                        req_t(&format!("{p_eng}.key_projs.2.weight"))?,
                        req_t(&format!("{p_eng}.key_projs.3.weight"))?,
                    ],
                    value_proj: req_t(&format!("{p_eng}.value_proj.weight"))?,
                    consts: EngramGpuConsts {
                        d_lnw,
                        d_kvb,
                        d_egate,
                        d_pre_gamma,
                        d_hcs,
                    },
                });
            }
            stream.synchronize()?;
        }

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for il in 0..cfg.n_layers {
            let l_p = format!("model.layers.{il}");
            let pa = format!("{l_p}.self_attn");
            let pm = format!("{l_p}.mlp");
            let is_swa = cfg.is_swa[il];
            let nh = if is_swa { cfg.heads_swa } else { cfg.heads_sparse };
            let theta = (if is_swa { cfg.theta_swa } else { cfg.theta_sparse }) as f32;
            let kv_cache_ptr = if is_swa {
                d_swa_kv.as_device_ptr() + (swa_layer_idx[il].unwrap() * swa_layer_stride) as u64
            } else {
                d_dsa_kv.as_device_ptr() + (dsa_layer_idx[il].unwrap() * dsa_layer_stride) as u64
            };
            let kv_b = req_t(&format!("{pa}.kv_b_proj.weight"))?;
            let kv_b_code = if kv_b.format == WeightFormat::F32 {
                0
            } else {
                weight_fmt_to_sk(kv_b.format)? as i32
            };
            let (dense_gate, dense_up, dense_down, dense_post_norm_ptr) = if il == 0 {
                (
                    Some(req_t(&format!("{pm}.gate_proj.weight"))?),
                    Some(req_t(&format!("{pm}.up_proj.weight"))?),
                    Some(req_t(&format!("{pm}.down_proj.weight"))?),
                    req_t(&format!("{pm}.post_fc2_norm.weight"))?.dev_ptr,
                )
            } else {
                (None, None, None, 0)
            };
            let (
                router_gate,
                router_bias_ptr,
                routed_down,
                sh_gate,
                sh_up,
                sh_down,
                routed_up,
                combine_norm_ptr,
            ) = if il >= 1 {
                (
                    Some(req_t(&format!("{pm}.gate.weight"))?),
                    req_t(&format!("{pm}.gate.e_score_correction_bias"))?.dev_ptr,
                    Some(req_t(&format!("{pm}.routed_expert_down_proj.weight"))?),
                    Some(req_t(&format!("{pm}.shared_experts.gate_proj.weight"))?),
                    Some(req_t(&format!("{pm}.shared_experts.up_proj.weight"))?),
                    Some(req_t(&format!("{pm}.shared_experts.down_proj.weight"))?),
                    Some(req_t(&format!("{pm}.routed_expert_up_proj.weight"))?),
                    req_t(&format!("{pm}.combine_output_norm.weight"))?.dev_ptr,
                )
            } else {
                (None, 0, None, None, None, None, None, 0)
            };
            layers.push(LayerDevHandles {
                is_swa,
                nh,
                theta,
                kv_cache_ptr,
                attn_hc: req_hc(&format!("{l_p}.hc_attn_layer.hc_pre"), &format!("{l_p}.input_layernorm.weight"))?,
                q_a: req_t(&format!("{pa}.q_a_proj.weight"))?,
                q_a_norm_ptr: req_t(&format!("{pa}.q_a_layernorm.weight"))?.dev_ptr,
                q_b: req_t(&format!("{pa}.q_b_proj.weight"))?,
                linear_gate: req_t(&format!("{pa}.linear_gate.weight"))?,
                kv_a: req_t(&format!("{pa}.kv_a_proj_with_mqa.weight"))?,
                kv_a_norm_ptr: req_t(&format!("{pa}.kv_a_layernorm.weight"))?.dev_ptr,
                kv_b,
                kv_b_code,
                sinks_ptr: req_t(&format!("{pa}.learnable_sink_param"))?.dev_ptr,
                o_proj: req_t(&format!("{pa}.o_proj.weight"))?,
                post_proj_norm_ptr: req_t(&format!("{pa}.post_proj_norm.weight"))?.dev_ptr,
                mlp_hc: req_hc(&format!("{l_p}.hc_mlp_layer.hc_pre"), &format!("{l_p}.post_attention_layernorm.weight"))?,
                dense_gate,
                dense_up,
                dense_down,
                dense_post_norm_ptr,
                router_gate,
                router_bias_ptr,
                routed_down,
                sh_gate,
                sh_up,
                sh_down,
                routed_up,
                combine_norm_ptr,
            });
        }

        let head = HeadDevHandles {
            embed_ptr: req_t("model.embed_tokens.weight")?.dev_ptr,
            hc_head: HcTriple {
                fn_ptr: req_t("model.hc_head.hc_head_fn")?.dev_ptr,
                scale_ptr: req_t("model.hc_head.hc_head_scale")?.dev_ptr,
                base_ptr: req_t("model.hc_head.hc_head_base")?.dev_ptr,
                norm_ptr: req_t("model.norm.weight")?.dev_ptr,
            },
            lm_head: req_t("lm_head.weight")?,
        };

        // 3. Allocate L1 FP16 staging + ATTN_SUBCHUNK=256 / max_chunk scratchpads
        let max_k = 16_384usize;
        let max_chunk = opts.prefill_chunk.clamp(ATTN_SUBCHUNK, MAX_PREFILL_CHUNK);
        let inter0 = layers[0].dense_gate.unwrap().n;
        let max_nh = cfg.heads_swa.max(cfg.heads_sparse);
        let prefill_layout = PrefillAttnLayout::new(max_nh);
        let mlp_elems = (ATTN_SUBCHUNK * inter0.max(HY4_D).max(DFLY_MLP_INTER))
            .max(max_chunk * HY4_D);
        let x_f16_elems = (ATTN_SUBCHUNK * max_k).max(max_chunk * HY4_D);

        let d_w_f16 = ctx.alloc_bytes(max_w_f16_elems * 2)?;
        let d_x_f16 = ctx.alloc_bytes(x_f16_elems * 2)?;

        let d_ids = ctx.alloc_bytes(max_chunk * 4)?;
        let d_pos = ctx.alloc_bytes(max_chunk * 4)?;
        let d_phys_dsa = ctx.alloc_bytes(max_chunk * 4)?;
        let d_phys_swa = ctx.alloc_bytes(max_chunk * 4)?;
        let d_block_tables = ctx.alloc_bytes(ATTN_SUBCHUNK * max_dsa_blocks.max(1) * 4)?;
        let d_swa_rings = ctx.alloc_bytes(max_chunk * 4)?;
        let d_seq_lens = ctx.alloc_bytes(max_chunk * 4)?;
        let d_swa_stage = ctx.alloc_bytes(ATTN_SUBCHUNK * sb)?;
        let d_swa_stage_slots = ctx.alloc_bytes(ATTN_SUBCHUNK * 4)?;
        let swa_stage_slot_ids: Vec<i32> = (0..ATTN_SUBCHUNK as i32).collect();
        d_swa_stage_slots.upload_async(&swa_stage_slot_ids, &stream)?;

        let d_x = ctx.alloc_bytes(max_chunk * cfg.hc_mult * cfg.hidden * 4)?;
        let d_x_logits = ctx.alloc_bytes(MAX_LOGIT_ROWS * cfg.hc_mult * cfg.hidden * 4)?;
        let d_cur = ctx.alloc_bytes(max_chunk * cfg.hidden * 4)?;
        let d_post = ctx.alloc_bytes(max_chunk * cfg.hc_mult * 4)?;
        let d_q_a = ctx.alloc_bytes(ATTN_SUBCHUNK * cfg.q_lora.max(DFLY_Q_LORA) * 4)?;
        let d_qr = ctx.alloc_bytes(ATTN_SUBCHUNK * cfg.q_lora.max(DFLY_Q_LORA) * 4)?;
        let d_q_b = ctx.alloc_bytes(ATTN_SUBCHUNK * max_nh * 256 * 4)?;
        let d_gate = ctx.alloc_bytes(ATTN_SUBCHUNK * max_nh * 256 * 4)?;
        let d_kv_a = ctx.alloc_bytes(ATTN_SUBCHUNK * 576 * 4)?;
        let d_kv_b_f32 = ctx.alloc_bytes((max_nh * 448 * 512 * 4).max(prefill_layout.total_bytes))?;
        let d_qa = ctx.alloc_bytes(ATTN_SUBCHUNK * max_nh * 576 * 4)?;
        let d_ctx = ctx.alloc_bytes(ATTN_SUBCHUNK * max_nh * 512 * 4)?;
        let d_o_buf = ctx.alloc_bytes(ATTN_SUBCHUNK * max_nh * 256 * 4)?;
        let d_o_proj = ctx.alloc_bytes(ATTN_SUBCHUNK * cfg.hidden * 4)?;

        let d_qs1 = ctx.alloc_bytes(ATTN_SUBCHUNK * (max_k / 4) * 4)?;
        let d_d1 = ctx.alloc_bytes(ATTN_SUBCHUNK * (max_k / 64) * 4)?;
        let d_s1 = ctx.alloc_bytes(ATTN_SUBCHUNK * (max_k / 64) * 4)?;
        let d_qs2 = ctx.alloc_bytes(ATTN_SUBCHUNK * (max_k / 4) * 4)?;
        let d_d2 = ctx.alloc_bytes(ATTN_SUBCHUNK * (max_k / 64) * 4)?;
        let d_s2 = ctx.alloc_bytes(ATTN_SUBCHUNK * (max_k / 64) * 4)?;

        let d_eng_raw = ctx.alloc_bytes(ATTN_SUBCHUNK * ENGRAM_COLS * ENGRAM_ROW_BYTES)?;
        let d_eng_valid = ctx.alloc_bytes(ATTN_SUBCHUNK * ENGRAM_COLS)?;
        let d_eng_er = ctx.alloc_bytes(ATTN_SUBCHUNK * 1536 * 4)?;
        let d_eng_kv = ctx.alloc_bytes(5 * ATTN_SUBCHUNK * cfg.hidden * 4)?;

        let d_mlp_g = ctx.alloc_bytes(mlp_elems * 4)?;
        let d_mlp_u = ctx.alloc_bytes(mlp_elems * 4)?;
        let d_mlp_h = ctx.alloc_bytes(mlp_elems * 4)?;
        let d_router_logits = ctx.alloc_bytes(ATTN_SUBCHUNK * HY4_E * 4)?;
        let d_eids = ctx.alloc_bytes(max_chunk * HY4_TOPK * 4)?;
        let d_ew = ctx.alloc_bytes(max_chunk * HY4_TOPK * 4)?;
        let d_z_in = ctx.alloc_bytes(max_chunk * HY4_D * 4)?;
        let d_z_out = ctx.alloc_bytes(max_chunk * HY4_D * 4)?;
        let d_z_cpu = ctx.alloc_bytes(max_chunk * HY4_D * 4)?;
        let d_y_pairs = ctx.alloc_bytes((ATTN_SUBCHUNK * HY4_TOPK).max(max_chunk) * HY4_D * 4)?;
        let d_pos_of = ctx.alloc_bytes(ATTN_SUBCHUNK * HY4_TOPK * 4)?;
        let d_f2 = ctx.alloc_bytes(ATTN_SUBCHUNK * cfg.hidden * 4)?;
        let d_f3m = ctx.alloc_bytes(max_chunk * cfg.hidden * 4)?;
        let d_logits = ctx.alloc_bytes(MAX_LOGIT_ROWS * cfg.vocab * 4)?;
        let d_argmax = ctx.alloc_bytes(MAX_LOGIT_ROWS * 4)?;
        let d_gpu_tok_idx = ctx.alloc_bytes(max_chunk * HY4_TOPK * 4)?;
        let d_gpu_tok_w = ctx.alloc_bytes(max_chunk * HY4_TOPK * 4)?;

        let h_ids = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let h_pos = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let h_phys_dsa = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let h_phys_swa = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let h_block_tables = ctx.alloc_pinned_bytes(ATTN_SUBCHUNK * max_dsa_blocks.max(1) * 4)?;
        let h_swa_rings = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let h_seq_lens = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let h_eng_raw = ctx.alloc_pinned_bytes(max_chunk * ENGRAM_COLS * ENGRAM_ROW_BYTES)?;
        let h_eng_valid = ctx.alloc_pinned_bytes(max_chunk * ENGRAM_COLS)?;
        let h_eids = ctx.alloc_pinned_bytes(max_chunk * HY4_TOPK * 4)?;
        let h_ew = ctx.alloc_pinned_bytes(max_chunk * HY4_TOPK * 4)?;
        let h_z_in = ctx.alloc_pinned_bytes(max_chunk * HY4_D * 4)?;
        let h_z_cpu = ctx.alloc_pinned_bytes(max_chunk * HY4_D * 4)?;
        let h_pos_of = ctx.alloc_pinned_bytes(ATTN_SUBCHUNK * HY4_TOPK * 4)?;
        let h_gpu_tok_idx = ctx.alloc_pinned_bytes(max_chunk * HY4_TOPK * 4)?;
        let h_gpu_tok_w = ctx.alloc_pinned_bytes(max_chunk * HY4_TOPK * 4)?;
        let h_logits = ctx.alloc_pinned_bytes(MAX_LOGIT_ROWS * cfg.vocab * 4)?;

        let scratch_bytes = d_w_f16.bytes()
            + d_x_f16.bytes()
            + d_swa_stage.bytes()
            + d_x.bytes()
            + d_x_logits.bytes()
            + d_cur.bytes()
            + d_q_b.bytes()
            + d_gate.bytes()
            + d_kv_b_f32.bytes()
            + d_qa.bytes()
            + d_ctx.bytes()
            + d_o_buf.bytes()
            + d_mlp_g.bytes()
            + d_mlp_u.bytes()
            + d_mlp_h.bytes()
            + d_z_in.bytes()
            + d_z_out.bytes()
            + d_z_cpu.bytes()
            + d_f3m.bytes()
            + d_gpu_tok_idx.bytes()
            + d_gpu_tok_w.bytes()
            + d_y_pairs.bytes()
            + d_eng_kv.bytes()
            + d_logits.bytes()
            + 64 * 1024 * 1024; // cuBLAS workspace + alignment margin

        let dfly = if opts.draft_mode == DraftMode::Dfly2 {
            let mut dfly_names: Vec<String> = weights
                .manifest
                .trunk_tensors
                .keys()
                .filter(|n| n.starts_with("model.dfly_layers."))
                .cloned()
                .collect();
            dfly_names.sort();
            if dfly_names.is_empty() {
                return Err("model lacks model.dfly_layers.* tensors for --draft dfly2".to_string());
            }
            let mut dfly_offsets: HashMap<String, (usize, usize, WeightFormat, usize, usize)> =
                HashMap::with_capacity(dfly_names.len());
            let mut dfly_cursor = 0usize;
            for name in &dfly_names {
                let tt = &weights.manifest.trunk_tensors[name];
                let aligned = (dfly_cursor + 255) & !255;
                let bytes = tt.bytes as usize;
                let (n, k) = match tt.shape.len() {
                    2 => (tt.shape[0] as usize, tt.shape[1] as usize),
                    1 => (tt.shape[0] as usize, 1),
                    _ => (bytes, 1),
                };
                dfly_offsets.insert(name.clone(), (aligned, bytes, tt.format, n, k));
                dfly_cursor = aligned + bytes;
            }
            let d_dfly_weights = ctx.alloc_bytes(dfly_cursor.max(64))?;
            let dfly_base = d_dfly_weights.as_device_ptr();
            let mut dfly_map: HashMap<String, DevTensorDesc> =
                HashMap::with_capacity(dfly_names.len());
            for name in &dfly_names {
                let (_, src) = weights.trunk_tensor(name)?;
                let (off, bytes, format, n, k) = dfly_offsets[name];
                d_dfly_weights.upload_at_async(off, src, &stream)?;
                dfly_map.insert(
                    name.clone(),
                    DevTensorDesc {
                        dev_ptr: dfly_base + off as u64,
                        bytes,
                        format,
                        n,
                        k,
                    },
                );
            }
            let req_d = |n: &str| -> Result<DevTensorDesc, String> {
                resolve_dfly_tensor(&dfly_map, &[n])
            };
            let req_dl = |d: usize, s: &str| -> Result<DevTensorDesc, String> {
                let c = dfly_tensor_candidates(d, s);
                resolve_dfly_tensor(&dfly_map, &[c[0].as_str(), c[1].as_str()])
            };
            let mut dl_vec = Vec::with_capacity(DFLY_NUM_LAYERS);
            for d in 0..DFLY_NUM_LAYERS {
                let kv_b = req_dl(d, "self_attn.kv_b_proj.weight")?;
                let kv_b_code = if kv_b.format == WeightFormat::F32 {
                    0
                } else {
                    weight_fmt_to_sk(kv_b.format)? as i32
                };
                dl_vec.push(DflyLayerDevHandles {
                    input_norm_ptr: req_dl(d, "input_layernorm.weight")?.dev_ptr,
                    post_attn_norm_ptr: req_dl(d, "post_attention_layernorm.weight")?.dev_ptr,
                    q_a: req_dl(d, "self_attn.q_a_proj.weight")?,
                    q_a_norm_ptr: req_dl(d, "self_attn.q_a_layernorm.weight")?.dev_ptr,
                    q_b: req_dl(d, "self_attn.q_b_proj.weight")?,
                    kv_a: req_dl(d, "self_attn.kv_a_proj_with_mqa.weight")?,
                    kv_a_norm_ptr: req_dl(d, "self_attn.kv_a_layernorm.weight")?.dev_ptr,
                    kv_b,
                    kv_b_code,
                    linear_gate: req_dl(d, "self_attn.linear_gate.weight")?,
                    o_proj: req_dl(d, "self_attn.o_proj.weight")?,
                    post_proj_norm_ptr: req_dl(d, "self_attn.post_proj_norm.weight")?.dev_ptr,
                    sinks_ptr: req_dl(d, "self_attn.learnable_sink_param")?.dev_ptr,
                    mlp_gate: req_dl(d, "mlp.gate_proj.weight")?,
                    mlp_up: req_dl(d, "mlp.up_proj.weight")?,
                    mlp_down: req_dl(d, "mlp.down_proj.weight")?,
                });
            }
            let dl_arr: [DflyLayerDevHandles; DFLY_NUM_LAYERS] = dl_vec
                .try_into()
                .map_err(|_| "dfly layer count mismatch".to_string())?;

            let d_h = ctx.alloc_bytes(DFLY_BMAX * DFLY_HIDDEN * 4)?;
            let d_hf = ctx.alloc_bytes(DFLY_BMAX * DFLY_HIDDEN * 4)?;
            let d_hcin = ctx.alloc_bytes(2 * DFLY_HIDDEN * 4)?;
            let d_ec = ctx.alloc_bytes(DFLY_HIDDEN * 4)?;
            let d_hcorr = ctx.alloc_bytes(DFLY_HIDDEN * 4)?;
            let d_draft_kv = ctx.alloc_bytes(DFLY_NUM_LAYERS * DFLY_BMAX * sb)?;
            let d_draft_slots = ctx.alloc_bytes(DFLY_BMAX * 4)?;
            let slot_init: [i32; DFLY_BMAX] = [0, 1, 2, 3, 4, 5, 6, 7];
            d_draft_slots.upload_async(&slot_init, &stream)?;
            let d_conf = ctx.alloc_bytes(4)?;
            let d_h_slots = ctx.alloc_bytes(max_swa_rings * DFLY_HIDDEN * 4)?;
            let d_swa_backup = ctx.alloc_bytes(kv_pool.n_swa_layers.max(1) * DFLY_KMAX * sb)?;
            let d_swa_snap_slots = ctx.alloc_bytes(DFLY_KMAX * 4)?;
            let d_cand = ctx.alloc_bytes(DFLY_KMAX * DFLY_TOPN_CANDS * 4)?;
            let d_cscore = ctx.alloc_bytes(DFLY_TOPN_CANDS * 4)?;
            let h_cand = ctx.alloc_pinned_bytes(DFLY_TOPN_CANDS * 4)?;
            let h_cscore = ctx.alloc_pinned_bytes(DFLY_TOPN_CANDS * 4)?;
            stream.synchronize()?;

            let dfly_vram = d_dfly_weights.bytes()
                + d_h.bytes()
                + d_hf.bytes()
                + d_hcin.bytes()
                + d_ec.bytes()
                + d_hcorr.bytes()
                + d_draft_kv.bytes()
                + d_draft_slots.bytes()
                + d_conf.bytes()
                + d_h_slots.bytes()
                + d_swa_backup.bytes()
                + d_swa_snap_slots.bytes()
                + d_cand.bytes()
                + d_cscore.bytes();

            Some(DflyDevState {
                _d_weights: d_dfly_weights,
                vram_bytes: dfly_vram,
                mtp_enorm_ptr: req_d("model.dfly_layers.mtp_fusion.enorm.weight")?.dev_ptr,
                mtp_hnorm_ptr: req_d("model.dfly_layers.mtp_fusion.hnorm.weight")?.dev_ptr,
                mtp_eh_proj: req_d("model.dfly_layers.mtp_fusion.eh_proj.weight")?,
                mtp_gate_ptr: req_d("model.dfly_layers.mtp_fusion.gate")?.dev_ptr,
                layers: dl_arr,
                final_norm_ptr: req_d("model.dfly_layers.final_norm.weight")?.dev_ptr,
                hc_hidden_norm_ptr: req_d("model.dfly_layers.hidden_correction.hidden_norm.weight")?
                    .dev_ptr,
                hc_embed_norm_ptr: req_d("model.dfly_layers.hidden_correction.embed_norm.weight")?
                    .dev_ptr,
                hc_gate: req_d("model.dfly_layers.hidden_correction.gate_proj.weight")?,
                hc_up: req_d("model.dfly_layers.hidden_correction.up_proj.weight")?,
                hc_down: req_d("model.dfly_layers.hidden_correction.down_proj.weight")?,
                conf_w_ptr: req_d("model.dfly_layers.confidence_head.proj.weight")?.dev_ptr,
                conf_b_ptr: req_d("model.dfly_layers.confidence_head.proj.bias")?.dev_ptr,
                d_h,
                d_hf,
                d_hcin,
                d_ec,
                d_hcorr,
                d_draft_kv,
                d_draft_slots,
                d_conf,
                d_h_slots,
                has_hidden: vec![false; max_swa_rings],
                d_swa_backup,
                d_swa_snap_slots,
                d_cand,
                d_cscore,
                h_cand,
                h_cscore,
            })
        } else {
            None
        };

        let dfly_vram_bytes = dfly.as_ref().map_or(0, |d| d.vram_bytes);
        let base_vram =
            d_trunk.bytes() + d_dsa_kv.bytes() + d_swa_kv.bytes() + scratch_bytes + dfly_vram_bytes;
        if base_vram > VRAM_HARD_CAP_BYTES {
            return Err(format!(
                "base VRAM {:.2} GiB exceeds {:.2} GiB watchdog cap",
                base_vram as f64 / (1024.0 * 1024.0 * 1024.0),
                VRAM_HARD_CAP_BYTES as f64 / (1024.0 * 1024.0 * 1024.0)
            ));
        }

        // 4. Two-tier hot VRAM expert placement (static + vcache) bounded under 20.35 GiB
        let moe_layers = cfg.n_layers - 1;
        let mut vram_experts: Vec<Option<GpuExpertEntry>> = Vec::with_capacity(moe_layers * HY4_E);
        for _ in 0..(moe_layers * HY4_E) {
            vram_experts.push(None);
        }
        let mut max_expert_body = 0usize;
        for ml in 0..moe_layers {
            for eid in 0..HY4_E {
                if let Some((meta, _)) = weights.arena.expert(ml, eid) {
                    max_expert_body = max_expert_body.max(meta.body_bytes);
                }
            }
        }
        let pcie_slot_bytes = ((max_expert_body.max(4096) + 4095) & !4095).min(12usize << 20);
        let d_pcie_scratch = [
            ctx.alloc_bytes(pcie_slot_bytes)?,
            ctx.alloc_bytes(pcie_slot_bytes)?,
        ];
        let h_pcie_stage = [
            ctx.alloc_pinned_bytes(pcie_slot_bytes)?,
            ctx.alloc_pinned_bytes(pcie_slot_bytes)?,
        ];
        let ev_pcie_ready = [ctx.new_event()?, ctx.new_event()?];
        let ev_pcie_done = [ctx.new_event()?, ctx.new_event()?];
        ev_pcie_done[0].record(&stream)?;
        ev_pcie_done[1].record(&stream)?;
        let pcie_vram_bytes = d_pcie_scratch[0].bytes() + d_pcie_scratch[1].bytes();

        let mut d_vram_experts: Option<CudaBuffer> = None;
        let mut vram_experts_loaded = 0usize;
        let mut expert_vram_bytes = pcie_vram_bytes;
        let mut vcache = AdaptiveVcache::new(moe_layers, 0, 0, 0);
        vcache.decay = opts.vcache_decay.clamp(0.5, 0.99999);
        let mut vprom_ring: Vec<VpromSlot> = Vec::new();

        if opts.vram_experts_mib > 0 {
            let max_headroom = VRAM_HARD_CAP_BYTES.saturating_sub(base_vram + pcie_vram_bytes + 256 * 1024 * 1024);
            let budget = (opts.vram_experts_mib * 1024 * 1024).min(max_headroom);
            if budget > 8 * 1024 * 1024 {
                let mut candidates: Vec<(usize, usize, usize, usize, SkCode, SkCode)> = Vec::new();
                for ml in 0..moe_layers {
                    for eid in 0..HY4_E {
                        if let Some((meta, _)) = weights.arena.expert(ml, eid) {
                            candidates.push((ml, eid, meta.body_bytes, meta.dn_off, meta.gu_code, meta.dn_code));
                        }
                    }
                }
                let mut ordered_pairs: Vec<(usize, usize)> = Vec::new();
                if let Some(ref prof_path) = opts.expert_profile_path {
                    let counts = load_expert_profile(prof_path)?;
                    let size_items: Vec<(usize, usize, usize)> =
                        candidates.iter().map(|c| (c.0, c.1, c.2)).collect();
                    ordered_pairs = rank_experts_by_profile(&counts, &size_items);
                } else {
                    let vorder = weights.sf.vram_load_order();
                    if !vorder.is_empty() && vorder.len() == moe_layers * HY4_E {
                        let mut pairs: Vec<(u16, usize, usize)> = vorder
                            .iter()
                            .enumerate()
                            .map(|(i, &ord)| (ord, i / HY4_E, i % HY4_E))
                            .collect();
                        pairs.sort_by_key(|p| p.0);
                        ordered_pairs = pairs.into_iter().map(|(_, ml, eid)| (ml, eid)).collect();
                    } else {
                        for eid in 0..HY4_E {
                            for ml in 0..moe_layers {
                                ordered_pairs.push((ml, eid));
                            }
                        }
                    }
                }

                let vcache_frac = opts.vcache_frac.clamp(0.0, 0.85);
                let static_budget = if vcache_frac > 0.0 {
                    ((budget as f64) * (1.0 - vcache_frac as f64)) as usize
                } else {
                    budget
                };

                let mut selected: Vec<(usize, usize, usize, usize, SkCode, SkCode)> = Vec::new();
                let mut is_static = vec![false; moe_layers * HY4_E];
                let mut used = 0usize;
                for &(ml, eid) in &ordered_pairs {
                    if let Some((meta, _)) = weights.arena.expert(ml, eid) {
                        let aligned = (used + 255) & !255;
                        if aligned + meta.body_bytes <= static_budget {
                            selected.push((ml, eid, aligned, meta.dn_off, meta.gu_code, meta.dn_code));
                            is_static[ml * HY4_E + eid] = true;
                            used = aligned + meta.body_bytes;
                        }
                    }
                }

                let vcache_base = (used + 4095) & !4095;
                let slot_stride = (max_expert_body + 4095) & !4095;
                let (n_vcache_slots, total_buf_bytes) =
                    if vcache_frac > 0.0 && slot_stride > 0 && budget > vcache_base {
                        let ns = (budget - vcache_base) / slot_stride;
                        if ns > 0 {
                            (ns, vcache_base + ns * slot_stride)
                        } else {
                            (0, used)
                        }
                    } else {
                        (0, used)
                    };

                if total_buf_bytes > 0 {
                    let buf = ctx.alloc_bytes(total_buf_bytes)?;
                    for (ml, eid, aligned, dn_off, gu_code, dn_code) in selected {
                        if let Some((_, body)) = weights.arena.expert(ml, eid) {
                            buf.upload_at_async(aligned, body, &stream)?;
                            vram_experts[ml * HY4_E + eid] = Some(GpuExpertEntry {
                                dev_offset: aligned,
                                dn_off,
                                gu_code,
                                dn_code,
                                vcache_slot: -1,
                            });
                            vram_experts_loaded += 1;
                        }
                    }

                    vcache = AdaptiveVcache::new(moe_layers, n_vcache_slots, slot_stride, vcache_base);
                    vcache.decay = opts.vcache_decay.clamp(0.5, 0.99999);
                    if n_vcache_slots > 0 {
                        let mut slot = 0usize;
                        for &(ml, eid) in &ordered_pairs {
                            if slot >= n_vcache_slots {
                                break;
                            }
                            if is_static[ml * HY4_E + eid] {
                                continue;
                            }
                            if let Some((meta, body)) = weights.arena.expert(ml, eid) {
                                if meta.body_bytes <= slot_stride {
                                    let dev_off = vcache_base + slot * slot_stride;
                                    buf.upload_at_async(dev_off, body, &stream)?;
                                    vram_experts[ml * HY4_E + eid] = Some(GpuExpertEntry {
                                        dev_offset: dev_off,
                                        dn_off: meta.dn_off,
                                        gu_code: meta.gu_code,
                                        dn_code: meta.dn_code,
                                        vcache_slot: slot as i32,
                                    });
                                    vcache.slots[slot] = VcacheSlotState::Ready { ml, eid };
                                    vram_experts_loaded += 1;
                                    slot += 1;
                                }
                            }
                        }
                        for _ in 0..VPROM_RING {
                            vprom_ring.push(VpromSlot {
                                h_stage: ctx.alloc_pinned_bytes(slot_stride)?,
                                ev_evict_safe: ctx.new_event()?,
                                ev_done: ctx.new_event()?,
                                pending: None,
                            });
                        }
                    }

                    stream.synchronize()?;
                    expert_vram_bytes = pcie_vram_bytes + total_buf_bytes;
                    d_vram_experts = Some(buf);
                }
            }
        }

        stream.synchronize()?;
        let t_pin = Instant::now();
        let ranges = weights.arena.raw_arena_ranges();
        let mut arena_pins: Vec<ti_cuda::CudaHostRegistration> = Vec::with_capacity(ranges.len());
        let mut pinned_ranges: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
        let mut pinned_bytes = 0usize;
        let mut arena_pinned = !ranges.is_empty();
        for (ptr, len) in ranges {
            match ctx.register_host_memory(ptr, len) {
                Ok(reg) => {
                    pinned_bytes += len;
                    pinned_ranges.push((ptr as usize, ptr as usize + len));
                    arena_pins.push(reg);
                }
                Err(e) if len > (2usize << 30) => {
                    let chunk = 2usize << 30;
                    let mut off = 0usize;
                    let mut chunk_ok = true;
                    while off < len {
                        let sub = ((len - off).min(chunk) + 4095) & !4095;
                        let p = unsafe { ptr.add(off) };
                        match ctx.register_host_memory(p, sub) {
                            Ok(reg) => {
                                pinned_bytes += sub;
                                pinned_ranges.push((p as usize, p as usize + sub));
                                arena_pins.push(reg);
                            }
                            Err(ce) => {
                                eprintln!("[ti-hy4] host pinning disabled (fallback to staged copy): {ce}");
                                arena_pins.clear();
                                pinned_ranges.clear();
                                arena_pinned = false;
                                pinned_bytes = 0;
                                chunk_ok = false;
                                break;
                            }
                        }
                        off += (len - off).min(chunk);
                    }
                    let _ = e;
                    if !chunk_ok {
                        break;
                    }
                }
                Err(e) => {
                    eprintln!("[ti-hy4] host pinning disabled (fallback to staged copy): {e}");
                    arena_pins.clear();
                    pinned_ranges.clear();
                    arena_pinned = false;
                    pinned_bytes = 0;
                    break;
                }
            }
        }
        if arena_pinned {
            eprintln!(
                "[ti-hy4] cuMemHostRegister pinned {:.2} GiB across {} slabs in {:.2}s",
                pinned_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                arena_pins.len(),
                t_pin.elapsed().as_secs_f64()
            );
        }
        let pcie_auto = opts.pcie_miss_frac < 0.0;
        let pcie_miss_frac = if pcie_auto {
            if arena_pinned {
                0.15
            } else {
                0.0
            }
        } else {
            opts.pcie_miss_frac.clamp(0.0, 1.0)
        };
        let total_vram_bytes = base_vram + expert_vram_bytes;
        Ok(Self {
            weights,
            engram,
            moe_pool,
            kv_pool,
            prec: AttnPrecision::default(),
            use_cuda_graphs: opts.use_cuda_graphs,
            prefill_chunk: opts.prefill_chunk.clamp(1, max_chunk),
            max_chunk,
            prefill_cpu_frac: opts.prefill_cpu_frac.clamp(0.0, 1.0),
            has_cublas,
            moe_hi: opts.moe_hi,
            dfly_max_k: opts.dfly_max_k.clamp(1, DFLY_KMAX),
            total_vram_bytes,
            vram_experts_loaded,
            last_profile: StepProfile::default(),
            total_profile: StepProfile::default(),
            decode_graphs: HashMap::new(),
            cublas,
            stream,
            stream_d2h,
            stream_vprom,
            stream_pcie,
            ev_router_ready,
            ev_d2h_done,
            kernels,
            _d_trunk: d_trunk,
            layers,
            engram_handles,
            head,
            engram_layer_map,
            _d_dsa_kv: d_dsa_kv,
            d_swa_kv,
            swa_layer_stride,
            swa_slot_bytes: sb,
            d_swa_stage,
            d_swa_stage_slots,
            d_vram_experts,
            vram_experts,
            vcache,
            vprom_ring,
            vprom_cursor: 0,
            d_pcie_scratch,
            h_pcie_stage,
            ev_pcie_ready,
            ev_pcie_done,
            pcie_miss_frac,
            pcie_auto,
            vcache_max_swaps: opts.vcache_max_swaps,
            pending_d2d_promotes: Vec::with_capacity(VPROM_MAX_PER_LAYER * 2),
            max_w_f16_elems,
            prefill_layout,
            d_w_f16,
            d_x_f16,
            d_ids,
            d_pos,
            d_phys_dsa,
            d_phys_swa,
            d_block_tables,
            d_swa_rings,
            d_seq_lens,
            d_x,
            d_x_logits,
            d_cur,
            d_post,
            d_q_a,
            d_qr,
            d_q_b,
            d_gate,
            d_kv_a,
            d_kv_b_f32,
            d_qa,
            d_ctx,
            d_o_buf,
            d_o_proj,
            d_qs1,
            d_d1,
            d_s1,
            d_qs2,
            d_d2,
            d_s2,
            d_eng_raw,
            d_eng_valid,
            d_eng_er,
            d_eng_kv,
            d_mlp_g,
            d_mlp_u,
            d_mlp_h,
            d_router_logits,
            d_eids,
            d_ew,
            d_z_in,
            d_z_out,
            d_z_cpu,
            d_y_pairs,
            d_pos_of,
            d_f2,
            d_f3m,
            d_logits,
            d_argmax,
            d_gpu_tok_idx,
            d_gpu_tok_w,
            h_ids,
            h_pos,
            h_phys_dsa,
            h_phys_swa,
            h_block_tables,
            h_swa_rings,
            h_seq_lens,
            h_eng_raw,
            h_eng_valid,
            h_eids,
            h_ew,
            h_z_in,
            h_z_cpu,
            h_pos_of,
            h_gpu_tok_idx,
            h_gpu_tok_w,
            h_logits,
            scratch_cpu_eids: vec![-1; max_chunk * HY4_TOPK],
            scratch_pos_of: vec![-1; ATTN_SUBCHUNK * HY4_TOPK],
            scratch_gpu_tok_idx: Vec::with_capacity(max_chunk * HY4_TOPK),
            scratch_gpu_tok_w: Vec::with_capacity(max_chunk * HY4_TOPK),
            scratch_gpu_eids: Vec::with_capacity(128),
            scratch_gpu_counts: [0; HY4_E],
            scratch_gpu_offsets: [0; HY4_E],
            scratch_gpu_cursors: [0; HY4_E],
            scratch_gpu_q_flat: Vec::with_capacity(max_chunk * HY4_TOPK),
            scratch_layer_misses: Vec::with_capacity(max_chunk * HY4_TOPK),
            scratch_pcie_eids: Vec::with_capacity(HY4_TOPK * 4),
            scratch_miss_counts: [0; HY4_E],
            scratch_pcie_scores: Vec::with_capacity(HY4_TOPK * 4),
            scratch_row_ids: [0u64; ENGRAM_COLS],
            dfly_cand_ids: vec![0; DFLY_TOPN_CANDS],
            dfly_cand_scores: vec![0.0; DFLY_TOPN_CANDS],
            expert_counts: vec![0u64; HY4_MOE_LAYERS * HY4_E],
            record_profile_path: opts.record_profile_path,
            recorded_steps: 0,
            dfly,
            dfly_conf_threshold: opts.dfly_conf_threshold,
            arena_pinned,
            pinned_ranges,
            _arena_pins: arena_pins,
            ctx,
        })
    }

    pub fn cfg(&self) -> &Hy4Config {
        self.weights.cfg()
    }

    pub fn set_precision(&mut self, prec: AttnPrecision) {
        if self.prec != prec {
            self.prec = prec;
            self.decode_graphs.clear();
        }
    }

    pub fn flush_expert_profile(&self) -> Result<(), String> {
        if let Some(ref p) = self.record_profile_path {
            save_expert_profile(p, &self.expert_counts)?;
        }
        Ok(())
    }

    fn dequant_weight_to_f16(
        &self,
        w_dptr: u64,
        format: WeightFormat,
        n: usize,
        k: usize,
    ) -> Result<(), String> {
        match format {
            WeightFormat::S3K
            | WeightFormat::S4K
            | WeightFormat::S5K
            | WeightFormat::S6K
            | WeightFormat::S8K => {
                let cid = weight_fmt_to_sk(format)? as i32;
                let (mut pw, mut po) = (w_dptr, self.d_w_f16.as_device_ptr());
                let (mut n_i, mut k_i, mut cid_i) = (n as i32, k as i32, cid);
                unsafe {
                    let mut a: [*mut c_void; 5] = [
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut cid_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_dequant_sk_f16.launch(
                        (n as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            WeightFormat::Q8Row => {
                let (mut pw, mut po) = (w_dptr, self.d_w_f16.as_device_ptr());
                let (mut n_i, mut k_i) = (n as i32, k as i32);
                let grid = (((n * k + 255) / 256) as u32).max(1);
                unsafe {
                    let mut a: [*mut c_void; 4] = [
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_dequant_q8row_f16.launch(
                        (grid, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            WeightFormat::F32 => {
                let (mut ps, mut pd) = (w_dptr, self.d_w_f16.as_device_ptr());
                let mut tot_i = (n * k) as i32;
                let grid = (((n * k + 255) / 256) as u32).max(1);
                unsafe {
                    let mut a: [*mut c_void; 3] = [
                        &mut ps as *mut _ as *mut c_void,
                        &mut pd as *mut _ as *mut c_void,
                        &mut tot_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_f32_to_f16.launch(
                        (grid, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            other => return Err(format!("unsupported cuBLAS weight format {:?}", other)),
        }
        Ok(())
    }

    fn quantize_q8_chunk(&self, x_dptr: u64, k: usize, mc: usize, hi: bool) -> Result<(), String> {
        let (mut px, mut pq1, mut pd1, mut ps1, mut pq2, mut pd2, mut ps2) = (
            x_dptr,
            self.d_qs1.as_device_ptr(),
            self.d_d1.as_device_ptr(),
            self.d_s1.as_device_ptr(),
            self.d_qs2.as_device_ptr(),
            self.d_d2.as_device_ptr(),
            self.d_s2.as_device_ptr(),
        );
        let (mut k_i, mut m_i, mut hi_arg) = (k as i32, mc as i32, if hi { 1i32 } else { 0i32 });
        unsafe {
            let mut qp: [*mut c_void; 10] = [
                &mut px as *mut _ as *mut c_void,
                &mut pq1 as *mut _ as *mut c_void,
                &mut pd1 as *mut _ as *mut c_void,
                &mut ps1 as *mut _ as *mut c_void,
                &mut pq2 as *mut _ as *mut c_void,
                &mut pd2 as *mut _ as *mut c_void,
                &mut ps2 as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut hi_arg as *mut _ as *mut c_void,
            ];
            self.kernels.k_quant.launch(
                ((k / 64) as u32, mc as u32, 1),
                (32, 1, 1),
                0,
                &self.stream,
                &mut qp,
            )?;
        }
        Ok(())
    }

    fn launch_gemv_q8_prepared(
        &self,
        w_dptr: u64,
        format: WeightFormat,
        n: usize,
        k: usize,
        y_dptr: u64,
        mc: usize,
        hi: bool,
    ) -> Result<(), String> {
        let (mut pw, mut pq1, mut pd1, mut ps1, mut pq2, mut pd2, mut ps2, mut py) = (
            w_dptr,
            self.d_qs1.as_device_ptr(),
            self.d_d1.as_device_ptr(),
            self.d_s1.as_device_ptr(),
            self.d_qs2.as_device_ptr(),
            self.d_d2.as_device_ptr(),
            self.d_s2.as_device_ptr(),
            y_dptr,
        );
        let (mut n_i, mut k_i, mut m_i, mut hi_arg) = (
            n as i32,
            k as i32,
            mc as i32,
            if hi { 1i32 } else { 0i32 },
        );
        if format == WeightFormat::Q8Row {
            unsafe {
                let mut gp: [*mut c_void; 10] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut pq1 as *mut _ as *mut c_void,
                    &mut pd1 as *mut _ as *mut c_void,
                    &mut pq2 as *mut _ as *mut c_void,
                    &mut pd2 as *mut _ as *mut c_void,
                    &mut py as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut hi_arg as *mut _ as *mut c_void,
                ];
                self.kernels.k_q8row.launch(
                    (((n + 3) / 4) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut gp,
                )?;
            }
        } else {
            let func = match format {
                WeightFormat::S3K => &self.kernels.k_s3k,
                WeightFormat::S4K => &self.kernels.k_s4k,
                WeightFormat::S5K => &self.kernels.k_s5k,
                WeightFormat::S6K => &self.kernels.k_s6k,
                WeightFormat::S8K => &self.kernels.k_s8k,
                other => return Err(format!("unsupported GPU linear format {:?}", other)),
            };
            unsafe {
                let mut gp: [*mut c_void; 12] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut pq1 as *mut _ as *mut c_void,
                    &mut pd1 as *mut _ as *mut c_void,
                    &mut ps1 as *mut _ as *mut c_void,
                    &mut pq2 as *mut _ as *mut c_void,
                    &mut pd2 as *mut _ as *mut c_void,
                    &mut ps2 as *mut _ as *mut c_void,
                    &mut py as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut hi_arg as *mut _ as *mut c_void,
                ];
                func.launch(
                    (((n + 3) / 4) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut gp,
                )?;
            }
        }
        Ok(())
    }

    fn prepare_linear_input(
        &self,
        x_dptr: u64,
        m: usize,
        k: usize,
        hi: bool,
    ) -> Result<PreparedLinearInput, String> {
        if m >= 16 && self.cublas.is_some() {
            let (mut px, mut pd) = (x_dptr, self.d_x_f16.as_device_ptr());
            let mut tot_i = (m * k) as i32;
            let grid = (((m * k + 255) / 256) as u32).max(1);
            unsafe {
                let mut a: [*mut c_void; 3] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pd as *mut _ as *mut c_void,
                    &mut tot_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_f32_to_f16.launch(
                    (grid, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
            return Ok(PreparedLinearInput::CublasF16);
        }
        if m <= 8 {
            self.quantize_q8_chunk(x_dptr, k, m, hi)?;
            return Ok(PreparedLinearInput::Q8G64);
        }
        Ok(PreparedLinearInput::Raw)
    }

    #[inline]
    fn linear_prepared_raw(
        &self,
        prep: PreparedLinearInput,
        w_dptr: u64,
        format: WeightFormat,
        n: usize,
        k: usize,
        x_dptr: u64,
        y_dptr: u64,
        m: usize,
        hi: bool,
    ) -> Result<(), String> {
        if prep == PreparedLinearInput::CublasF16 && m >= 16 && n * k <= self.max_w_f16_elems {
            if let Some(ref cb) = self.cublas {
                self.dequant_weight_to_f16(w_dptr, format, n, k)?;
                return cb.gemm_f16_tn_f32(
                    self.d_w_f16.as_device_ptr(),
                    self.d_x_f16.as_device_ptr(),
                    y_dptr,
                    m,
                    n,
                    k,
                    &self.stream,
                );
            }
        }
        if prep == PreparedLinearInput::Q8G64 && m <= 8 && format != WeightFormat::F32 {
            return self.launch_gemv_q8_prepared(w_dptr, format, n, k, y_dptr, m, hi);
        }
        self.quantize_and_linear_raw(w_dptr, format, n, k, x_dptr, y_dptr, m, hi)
    }

    #[inline]
    fn trunk_linear_prepared_t(
        &self,
        prep: PreparedLinearInput,
        t: &TrunkDevTensor,
        x_dptr: u64,
        y_dptr: u64,
        m: usize,
        hi: bool,
    ) -> Result<(), String> {
        self.linear_prepared_raw(prep, t.dev_ptr, t.format, t.n, t.k, x_dptr, y_dptr, m, hi)
    }

    #[inline]
    fn desc_linear_prepared_t(
        &self,
        prep: PreparedLinearInput,
        t: &DevTensorDesc,
        x_dptr: u64,
        y_dptr: u64,
        m: usize,
        hi: bool,
    ) -> Result<(), String> {
        self.linear_prepared_raw(prep, t.dev_ptr, t.format, t.n, t.k, x_dptr, y_dptr, m, hi)
    }

    /// Launch linear `Y[M, N] = X[M, K] @ W[N, K]^T`, using `cuBLAS` FP16 Tensor Cores when `M >= 16`
    /// and buffer fits `d_w_f16`, otherwise falling back cleanly to `sm_75` `__dp4a` / `F32` GEMV.
    fn quantize_and_linear_raw(
        &self,
        w_dptr: u64,
        format: WeightFormat,
        n: usize,
        k: usize,
        x_dptr: u64,
        y_dptr: u64,
        m: usize,
        hi: bool,
    ) -> Result<(), String> {
        if m >= 16 && n * k <= self.max_w_f16_elems {
            if let Some(ref cb) = self.cublas {
                self.dequant_weight_to_f16(w_dptr, format, n, k)?;
                let (mut px, mut pd) = (x_dptr, self.d_x_f16.as_device_ptr());
                let mut tot_i = (m * k) as i32;
                let grid = (((m * k + 255) / 256) as u32).max(1);
                unsafe {
                    let mut a: [*mut c_void; 3] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pd as *mut _ as *mut c_void,
                        &mut tot_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_f32_to_f16.launch(
                        (grid, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
                return cb.gemm_f16_tn_f32(
                    self.d_w_f16.as_device_ptr(),
                    self.d_x_f16.as_device_ptr(),
                    y_dptr,
                    m,
                    n,
                    k,
                    &self.stream,
                );
            }
        }

        // GEMV path (chunks of up to 8 rows)
        if format == WeightFormat::F32 {
            let mut m0 = 0usize;
            while m0 < m {
                let mc = (m - m0).min(8);
                let xp = x_dptr + (m0 * k * 4) as u64;
                let yp = y_dptr + (m0 * n * 4) as u64;
                let (mut pw, mut px, mut py) = (w_dptr, xp, yp);
                let (mut n_i, mut k_i, mut m_i) = (n as i32, k as i32, mc as i32);
                unsafe {
                    let mut gp: [*mut c_void; 6] = [
                        &mut pw as *mut _ as *mut c_void,
                        &mut px as *mut _ as *mut c_void,
                        &mut py as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_f32_row.launch(
                        (((n + 3) / 4) as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut gp,
                    )?;
                }
                m0 += mc;
            }
            return Ok(());
        }

        let mut m0 = 0usize;
        while m0 < m {
            let mc = (m - m0).min(8);
            let xp = x_dptr + (m0 * k * 4) as u64;
            let yp = y_dptr + (m0 * n * 4) as u64;
            self.quantize_q8_chunk(xp, k, mc, hi)?;
            self.launch_gemv_q8_prepared(w_dptr, format, n, k, yp, mc, hi)?;
            m0 += mc;
        }
        Ok(())
    }

    #[inline]
    fn trunk_linear_t(
        &self,
        t: &TrunkDevTensor,
        x_dptr: u64,
        y_dptr: u64,
        m: usize,
        hi: bool,
    ) -> Result<(), String> {
        self.quantize_and_linear_raw(t.dev_ptr, t.format, t.n, t.k, x_dptr, y_dptr, m, hi)
    }

    #[inline]
    fn desc_linear_t(
        &self,
        t: &DevTensorDesc,
        x_dptr: u64,
        y_dptr: u64,
        m: usize,
        hi: bool,
    ) -> Result<(), String> {
        self.quantize_and_linear_raw(t.dev_ptr, t.format, t.n, t.k, x_dptr, y_dptr, m, hi)
    }

    fn launch_hc_pre_t(
        &self,
        hc: &HcTriple,
        x_dptr: u64,
        nout: usize,
        m: usize,
    ) -> Result<(), String> {
        self.launch_hc_pre_slice(hc, x_dptr, nout, 0, m)
    }

    fn launch_hc_pre_slice(
        &self,
        hc: &HcTriple,
        x_base_dptr: u64,
        nout: usize,
        sub0: usize,
        sub_m: usize,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let px_off = (sub0 * cfg.hc_mult * cfg.hidden * 4) as u64;
        let (mut px, mut pfn, mut psc, mut pbs, mut pnw) = (
            x_base_dptr + px_off,
            hc.fn_ptr,
            hc.scale_ptr,
            hc.base_ptr,
            hc.norm_ptr,
        );
        let (mut pcur, mut ppost) = (
            self.d_cur.as_device_ptr() + (sub0 * cfg.hidden * 4) as u64,
            self.d_post.as_device_ptr() + (sub0 * cfg.hc_mult * 4) as u64,
        );
        let (mut hid_i, mut nout_i) = (cfg.hidden as i32, nout as i32);
        let (mut re, mut he, mut hm) = (cfg.rms_eps, cfg.hc_eps, cfg.hc_mag);
        unsafe {
            let mut args: [*mut c_void; 12] = [
                &mut px as *mut _ as *mut c_void,
                &mut pfn as *mut _ as *mut c_void,
                &mut psc as *mut _ as *mut c_void,
                &mut pbs as *mut _ as *mut c_void,
                &mut pnw as *mut _ as *mut c_void,
                &mut pcur as *mut _ as *mut c_void,
                &mut ppost as *mut _ as *mut c_void,
                &mut hid_i as *mut _ as *mut c_void,
                &mut nout_i as *mut _ as *mut c_void,
                &mut re as *mut _ as *mut c_void,
                &mut he as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.kernels
                .k_hc_pre
                .launch((sub_m as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut args)?;
        }
        Ok(())
    }

    fn launch_hc_post_slice(
        &self,
        a_dptr: u64,
        b_dptr_opt: u64,
        norm_ptr: u64,
        sub0: usize,
        sub_m: usize,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let (mut pa, mut pb, mut pnw, mut px, mut ppost) = (
            a_dptr,
            b_dptr_opt,
            norm_ptr,
            self.d_x.as_device_ptr() + (sub0 * cfg.hc_mult * cfg.hidden * 4) as u64,
            self.d_post.as_device_ptr() + (sub0 * cfg.hc_mult * 4) as u64,
        );
        let (mut hid_i, mut re) = (cfg.hidden as i32, cfg.rms_eps);
        unsafe {
            let mut args: [*mut c_void; 7] = [
                &mut pa as *mut _ as *mut c_void,
                &mut pb as *mut _ as *mut c_void,
                &mut pnw as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut ppost as *mut _ as *mut c_void,
                &mut hid_i as *mut _ as *mut c_void,
                &mut re as *mut _ as *mut c_void,
            ];
            self.kernels
                .k_hc_post
                .launch((sub_m as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut args)?;
        }
        Ok(())
    }

    fn launch_embed(&self, m: usize) -> Result<(), String> {
        let cfg = self.cfg();
        let (mut pw, mut pid, mut px) = (
            self.head.embed_ptr,
            self.d_ids.as_device_ptr(),
            self.d_x.as_device_ptr(),
        );
        let (mut m_i, mut hid_i) = (m as i32, cfg.hidden as i32);
        unsafe {
            let mut args: [*mut c_void; 5] = [
                &mut pw as *mut _ as *mut c_void,
                &mut pid as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut hid_i as *mut _ as *mut c_void,
            ];
            self.kernels
                .k_embed
                .launch((m as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut args)
        }
    }

    fn launch_engram_gpu(&self, il: usize, m: usize, hi: bool) -> Result<(), String> {
        self.launch_engram_gpu_slice(il, 0, m, hi)
    }

    fn launch_engram_gpu_slice(&self, il: usize, sub0: usize, sub_m: usize, hi: bool) -> Result<(), String> {
        let eh = self.engram_handles[il].as_ref().unwrap();
        let ec = &eh.consts;
        let cfg = self.cfg();
        let (mut pr, mut pl, mut pv, mut pe) = (
            self.d_eng_raw.as_device_ptr(),
            ec.d_lnw.as_device_ptr(),
            self.d_eng_valid.as_device_ptr(),
            self.d_eng_er.as_device_ptr(),
        );
        let mut m_i = sub_m as i32;
        unsafe {
            let mut a: [*mut c_void; 5] = [
                &mut pr as *mut _ as *mut c_void,
                &mut pl as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void,
                &mut pe as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_engram_rows.launch(
                (sub_m as u32, 1, 1),
                (512, 1, 1),
                0,
                &self.stream,
                &mut a,
            )?;
        }
        for j in 0..4 {
            self.trunk_linear_t(
                &eh.key_projs[j],
                self.d_eng_er.as_device_ptr(),
                self.d_eng_kv.as_device_ptr() + (j * sub_m * cfg.hidden * 4) as u64,
                sub_m,
                hi,
            )?;
        }
        self.trunk_linear_t(
            &eh.value_proj,
            self.d_eng_er.as_device_ptr(),
            self.d_eng_kv.as_device_ptr() + (4 * sub_m * cfg.hidden * 4) as u64,
            sub_m,
            hi,
        )?;
        let (mut px, mut pkv, mut pkvb, mut peg, mut ppg, mut phcs) = (
            self.d_x.as_device_ptr() + (sub0 * cfg.hc_mult * cfg.hidden * 4) as u64,
            self.d_eng_kv.as_device_ptr(),
            ec.d_kvb.as_device_ptr(),
            ec.d_egate.as_device_ptr(),
            ec.d_pre_gamma.as_device_ptr(),
            ec.d_hcs.as_device_ptr(),
        );
        let mut hid_i = cfg.hidden as i32;
        unsafe {
            let mut a: [*mut c_void; 9] = [
                &mut px as *mut _ as *mut c_void,
                &mut pkv as *mut _ as *mut c_void,
                &mut pkvb as *mut _ as *mut c_void,
                &mut peg as *mut _ as *mut c_void,
                &mut ppg as *mut _ as *mut c_void,
                &mut phcs as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut hid_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_engram_apply.launch(
                (sub_m as u32, 4, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    fn launch_layer_part_a(
        &self,
        il: usize,
        m: usize,
        max_blocks: usize,
        hi: bool,
        fp16_i: i32,
        kv_q8_i: i32,
        contig_prefill: Option<(i32, i32)>,
    ) -> Result<(), String> {
        self.launch_layer_part_a_slice(il, 0, m, m, max_blocks, hi, fp16_i, kv_q8_i, contig_prefill)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_layer_part_a_slice(
        &self,
        il: usize,
        sub0: usize,
        sub_m: usize,
        total_m: usize,
        max_blocks: usize,
        hi: bool,
        fp16_i: i32,
        kv_q8_i: i32,
        sub_contig_prefill: Option<(i32, i32)>,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let l = &self.layers[il];
        let x_cur = self.d_cur.as_device_ptr() + (sub0 * cfg.hidden * 4) as u64;
        let pos_ptr = self.d_pos.as_device_ptr() + (sub0 * 4) as u64;
        let phys_dsa_ptr = self.d_phys_dsa.as_device_ptr() + (sub0 * 4) as u64;
        let phys_swa_ptr = self.d_phys_swa.as_device_ptr() + (sub0 * 4) as u64;
        let swa_rings_ptr = self.d_swa_rings.as_device_ptr() + (sub0 * 4) as u64;
        let seq_lens_ptr = self.d_seq_lens.as_device_ptr() + (sub0 * 4) as u64;

        self.launch_hc_pre_slice(&l.attn_hc, self.d_x.as_device_ptr(), 8, sub0, sub_m)?;
        let prep_cur = self.prepare_linear_input(x_cur, sub_m, l.q_a.k, hi)?;
        self.trunk_linear_prepared_t(prep_cur, &l.q_a, x_cur, self.d_q_a.as_device_ptr(), sub_m, hi)?;
        self.trunk_linear_prepared_t(prep_cur, &l.linear_gate, x_cur, self.d_gate.as_device_ptr(), sub_m, hi)?;
        self.trunk_linear_prepared_t(prep_cur, &l.kv_a, x_cur, self.d_kv_a.as_device_ptr(), sub_m, hi)?;
        {
            let (mut px, mut pw, mut py) = (
                self.d_q_a.as_device_ptr(),
                l.q_a_norm_ptr,
                self.d_qr.as_device_ptr(),
            );
            let (mut d_i, mut m_i, mut eps, mut fr) =
                (cfg.q_lora as i32, sub_m as i32, cfg.rms_eps, fp16_i);
            unsafe {
                let mut a: [*mut c_void; 7] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut py as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels
                    .k_rmsnorm
                    .launch((sub_m as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)?;
            }
        }
        self.trunk_linear_t(&l.q_b, self.d_qr.as_device_ptr(), self.d_q_b.as_device_ptr(), sub_m, hi)?;

        // L2 (`total_m <= 8`): batch-tiled fused S_K prep_q & warp-coalesced vup_gate + 8-warp FlashDecoding
        // L4/L9d (`total_m >= 9`): Tensor Core cuBLAS strided-batched prep_q / prefill FlashAttention / vup_gate
        // Note: checking `total_m <= 8` ensures even a trailing `sub_m <= 8` of a large prefill still stages SWA safely.
        let use_fused_sk = total_m <= 8;
        let stage_swa = l.is_swa
            && sub_contig_prefill.is_some_and(|(p0, _)| p0 + sub_m as i32 > cfg.window as i32)
            && !use_fused_sk
            && self.cublas.is_some();

        {
            let (mut pkva, mut pnw, mut pc, mut psl, mut ppos) = (
                self.d_kv_a.as_device_ptr(),
                l.kv_a_norm_ptr,
                if stage_swa { self.d_swa_stage.as_device_ptr() } else { l.kv_cache_ptr },
                if stage_swa {
                    self.d_swa_stage_slots.as_device_ptr()
                } else if l.is_swa {
                    phys_swa_ptr
                } else {
                    phys_dsa_ptr
                },
                pos_ptr,
            );
            let (mut m_i, mut th, mut eps) = (sub_m as i32, l.theta, cfg.rms_eps);
            unsafe {
                let mut a: [*mut c_void; 8] = [
                    &mut pkva as *mut _ as *mut c_void,
                    &mut pnw as *mut _ as *mut c_void,
                    &mut pc as *mut _ as *mut c_void,
                    &mut psl as *mut _ as *mut c_void,
                    &mut ppos as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut th as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                let f = if kv_q8_i != 0 {
                    &self.kernels.k_kv_write_q8
                } else {
                    &self.kernels.k_kv_write_f16
                };
                f.launch((sub_m as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)?;
            }
        }

        if use_fused_sk {
            {
                let (mut pqb, mut pkvb, mut ppos, mut pqa) = (
                    self.d_q_b.as_device_ptr(),
                    l.kv_b.dev_ptr,
                    pos_ptr,
                    self.d_qa.as_device_ptr(),
                );
                let (mut m_i, mut nh_i, mut th, mut fr, mut cid) =
                    (sub_m as i32, l.nh as i32, l.theta, fp16_i, l.kv_b_code);
                unsafe {
                    let mut a: [*mut c_void; 9] = [
                        &mut pqb as *mut _ as *mut c_void,
                        &mut pkvb as *mut _ as *mut c_void,
                        &mut ppos as *mut _ as *mut c_void,
                        &mut pqa as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut th as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                        &mut cid as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_mla_prep_q_sk.launch(
                        (l.nh as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }

            {
                let (mut pqa, mut pc, mut ps, mut pctx, mut pbt, mut psl) = (
                    self.d_qa.as_device_ptr(),
                    l.kv_cache_ptr,
                    l.sinks_ptr,
                    self.d_ctx.as_device_ptr(),
                    if l.is_swa { swa_rings_ptr } else { self.d_block_tables.as_device_ptr() },
                    seq_lens_ptr,
                );
                let (mut mb_i, mut bs_i, mut swa_i, mut win_i, mut kq8_i, mut fr, mut nh_i, mut m_i) = (
                    if l.is_swa { 1i32 } else { max_blocks as i32 },
                    KV_BLOCK_SIZE as i32,
                    if l.is_swa { 1i32 } else { 0i32 },
                    cfg.window as i32,
                    kv_q8_i,
                    fp16_i,
                    l.nh as i32,
                    sub_m as i32,
                );
                unsafe {
                    let mut a: [*mut c_void; 14] = [
                        &mut pqa as *mut _ as *mut c_void,
                        &mut pc as *mut _ as *mut c_void,
                        &mut ps as *mut _ as *mut c_void,
                        &mut pctx as *mut _ as *mut c_void,
                        &mut pbt as *mut _ as *mut c_void,
                        &mut psl as *mut _ as *mut c_void,
                        &mut mb_i as *mut _ as *mut c_void,
                        &mut bs_i as *mut _ as *mut c_void,
                        &mut swa_i as *mut _ as *mut c_void,
                        &mut win_i as *mut _ as *mut c_void,
                        &mut kq8_i as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_mla_paged_attn.launch(
                        (l.nh as u32, sub_m as u32, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }

            {
                let (mut pctx, mut pkvb, mut pgate, mut po) = (
                    self.d_ctx.as_device_ptr(),
                    l.kv_b.dev_ptr,
                    self.d_gate.as_device_ptr(),
                    self.d_o_buf.as_device_ptr(),
                );
                let (mut nh_i, mut m_i, mut fr, mut cid) =
                    (l.nh as i32, sub_m as i32, fp16_i, l.kv_b_code);
                unsafe {
                    let mut a: [*mut c_void; 8] = [
                        &mut pctx as *mut _ as *mut c_void,
                        &mut pkvb as *mut _ as *mut c_void,
                        &mut pgate as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                        &mut cid as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_mla_vup_gate_sk.launch(
                        (64, l.nh as u32, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
        } else if let Some(ref cb) = self.cublas {
            let pl = self.prefill_layout;
            let ws = self.d_kv_b_f32.as_device_ptr();
            let q_f16_ptr = ws + pl.q_f16_off as u64;
            let qb_f16_ptr = ws + pl.qb_f16_off as u64;
            let kv_b_f16_ptr = self.d_w_f16.as_device_ptr();

            if l.kv_b_code == 0 {
                let (mut pi, mut po, mut n_el) = (
                    l.kv_b.dev_ptr,
                    kv_b_f16_ptr,
                    (l.kv_b.n * l.kv_b.k) as i32,
                );
                unsafe {
                    let mut a: [*mut c_void; 3] = [
                        &mut pi as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut n_el as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_f32_to_f16.launch(
                        (((n_el as usize + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            } else {
                let (mut pw, mut po) = (l.kv_b.dev_ptr, kv_b_f16_ptr);
                let (mut n_i, mut k_i, mut cid) =
                    (l.kv_b.n as i32, l.kv_b.k as i32, l.kv_b_code);
                unsafe {
                    let mut a: [*mut c_void; 5] = [
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut cid as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_dequant_sk_f16.launch(
                        (l.kv_b.n as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }

            {
                let mut n_qb = (sub_m * l.nh * 256) as i32;
                let (mut pi, mut po) = (self.d_q_b.as_device_ptr(), qb_f16_ptr);
                unsafe {
                    let mut a: [*mut c_void; 3] = [
                        &mut pi as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut n_qb as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_f32_to_f16.launch(
                        (((n_qb as usize + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }

            cb.gemm_strided_batched_f16_in(
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                512,
                sub_m,
                192,
                1.0,
                kv_b_f16_ptr,
                512,
                (448 * 512) as i64,
                qb_f16_ptr,
                l.nh * 256,
                256,
                0.0,
                self.d_qa.as_device_ptr(),
                CUDA_R_32F,
                l.nh * 576,
                576,
                l.nh,
                &self.stream,
            )?;

            {
                let (mut pqa, mut pqb, mut ppos, mut pqhm) = (
                    self.d_qa.as_device_ptr(),
                    self.d_q_b.as_device_ptr(),
                    pos_ptr,
                    if sub_contig_prefill.is_some() { q_f16_ptr } else { 0u64 },
                );
                let (mut m_i, mut nh_i, mut th, mut fr) =
                    (sub_m as i32, l.nh as i32, l.theta, fp16_i);
                unsafe {
                    let mut a: [*mut c_void; 8] = [
                        &mut pqa as *mut _ as *mut c_void,
                        &mut pqb as *mut _ as *mut c_void,
                        &mut ppos as *mut _ as *mut c_void,
                        &mut pqhm as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut th as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_mla_pack_q_rope_f16.launch(
                        (l.nh as u32, sub_m as u32, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }

            let ctx_f16_ptr = q_f16_ptr; // safe reuse after Q_f16 attention finishes
            if let Some((p0, swa_ring)) = sub_contig_prefill {
                let k_tile_ptr = ws + pl.k_tile_off as u64;
                let s_tile_ptr = ws + pl.s_tile_off as u64;
                let p_tile_ptr = ws + pl.p_tile_off as u64;
                let ctx_tile_ptr = ws + pl.ctx_tile_off as u64;
                let m_state_ptr = ws + pl.m_state_off as u64;
                let l_state_ptr = ws + pl.l_state_off as u64;
                let tile_corr_ptr = ws + pl.tile_corr_off as u64;

                {
                    let (mut ps, mut pm, mut plst, mut pctx) =
                        (l.sinks_ptr, m_state_ptr, l_state_ptr, self.d_ctx.as_device_ptr());
                    let (mut nh_i, mut m_i) = (l.nh as i32, sub_m as i32);
                    unsafe {
                        let mut a: [*mut c_void; 6] = [
                            &mut ps as *mut _ as *mut c_void,
                            &mut pm as *mut _ as *mut c_void,
                            &mut plst as *mut _ as *mut c_void,
                            &mut pctx as *mut _ as *mut c_void,
                            &mut nh_i as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                        ];
                        self.kernels.k_mla_init_state.launch(
                            (l.nh as u32, sub_m as u32, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut a,
                        )?;
                    }
                }

                let pos_max = p0 + sub_m as i32 - 1;
                let lo_min = if l.is_swa {
                    (p0 + 1 - cfg.window as i32).max(0)
                } else {
                    0
                };
                let is_swa_i = if l.is_swa { 1i32 } else { 0i32 };
                let stage_opt_ptr = if stage_swa { self.d_swa_stage.as_device_ptr() } else { 0u64 };
                let stage_p0_i = if stage_swa { p0 } else { i32::MAX };
                let mut tile_start = lo_min;
                while tile_start <= pos_max {
                    let k_len = ((pos_max - tile_start + 1) as usize).min(PREFILL_K_BLK);
                    {
                        let (mut pc, mut pkt, mut pbt, mut pstg) = (
                            l.kv_cache_ptr,
                            k_tile_ptr,
                            self.d_block_tables.as_device_ptr(),
                            stage_opt_ptr,
                        );
                        let (
                            mut stg_p0,
                            mut sr_i,
                            mut mb_i,
                            mut bs_i,
                            mut swa_i,
                            mut win_i,
                            mut kq8_i,
                            mut ts_i,
                            mut kl_i,
                        ) = (
                            stage_p0_i,
                            swa_ring,
                            max_blocks as i32,
                            KV_BLOCK_SIZE as i32,
                            is_swa_i,
                            cfg.window as i32,
                            kv_q8_i,
                            tile_start,
                            k_len as i32,
                        );
                        unsafe {
                            let mut a: [*mut c_void; 13] = [
                                &mut pc as *mut _ as *mut c_void,
                                &mut pkt as *mut _ as *mut c_void,
                                &mut pbt as *mut _ as *mut c_void,
                                &mut pstg as *mut _ as *mut c_void,
                                &mut stg_p0 as *mut _ as *mut c_void,
                                &mut sr_i as *mut _ as *mut c_void,
                                &mut mb_i as *mut _ as *mut c_void,
                                &mut bs_i as *mut _ as *mut c_void,
                                &mut swa_i as *mut _ as *mut c_void,
                                &mut win_i as *mut _ as *mut c_void,
                                &mut kq8_i as *mut _ as *mut c_void,
                                &mut ts_i as *mut _ as *mut c_void,
                                &mut kl_i as *mut _ as *mut c_void,
                            ];
                            self.kernels.k_kv_gather_f16.launch(
                                (k_len as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut a,
                            )?;
                        }
                    }

                    let mut h0 = 0usize;
                    while h0 < l.nh {
                        let hc = pl.hc.min(l.nh - h0);
                        cb.gemm_strided_batched_f16_in(
                            CUBLAS_OP_T,
                            CUBLAS_OP_N,
                            k_len,
                            sub_m,
                            576,
                            0.0625,
                            k_tile_ptr,
                            576,
                            0,
                            q_f16_ptr + (h0 * sub_m * 576 * 2) as u64,
                            576,
                            (sub_m * 576) as i64,
                            0.0,
                            s_tile_ptr,
                            CUDA_R_32F,
                            k_len,
                            (sub_m * k_len) as i64,
                            hc,
                            &self.stream,
                        )?;

                        {
                            let (mut pst, mut ppt, mut pm, mut plst, mut ptc) = (
                                s_tile_ptr,
                                p_tile_ptr,
                                m_state_ptr,
                                l_state_ptr,
                                tile_corr_ptr,
                            );
                            let (
                                mut h0_i,
                                mut hc_i,
                                mut m_i,
                                mut kl_i,
                                mut ts_i,
                                mut p0_i,
                                mut swa_i,
                                mut win_i,
                            ) = (
                                h0 as i32,
                                hc as i32,
                                sub_m as i32,
                                k_len as i32,
                                tile_start,
                                p0,
                                is_swa_i,
                                cfg.window as i32,
                            );
                            unsafe {
                                let mut a: [*mut c_void; 13] = [
                                    &mut pst as *mut _ as *mut c_void,
                                    &mut ppt as *mut _ as *mut c_void,
                                    &mut pm as *mut _ as *mut c_void,
                                    &mut plst as *mut _ as *mut c_void,
                                    &mut ptc as *mut _ as *mut c_void,
                                    &mut h0_i as *mut _ as *mut c_void,
                                    &mut hc_i as *mut _ as *mut c_void,
                                    &mut m_i as *mut _ as *mut c_void,
                                    &mut kl_i as *mut _ as *mut c_void,
                                    &mut ts_i as *mut _ as *mut c_void,
                                    &mut p0_i as *mut _ as *mut c_void,
                                    &mut swa_i as *mut _ as *mut c_void,
                                    &mut win_i as *mut _ as *mut c_void,
                                ];
                                self.kernels.k_mla_tile_softmax.launch(
                                    (hc as u32, sub_m as u32, 1),
                                    (256, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut a,
                                )?;
                            }
                        }

                        cb.gemm_strided_batched_f16_in(
                            CUBLAS_OP_N,
                            CUBLAS_OP_N,
                            512,
                            sub_m,
                            k_len,
                            1.0,
                            k_tile_ptr,
                            576,
                            0,
                            p_tile_ptr,
                            k_len,
                            (sub_m * k_len) as i64,
                            0.0,
                            ctx_tile_ptr,
                            CUDA_R_32F,
                            512,
                            (sub_m * 512) as i64,
                            hc,
                            &self.stream,
                        )?;

                        {
                            let (mut pctx, mut pct, mut ptc) =
                                (self.d_ctx.as_device_ptr(), ctx_tile_ptr, tile_corr_ptr);
                            let (mut h0_i, mut hc_i, mut nh_i, mut m_i) =
                                (h0 as i32, hc as i32, l.nh as i32, sub_m as i32);
                            unsafe {
                                let mut a: [*mut c_void; 7] = [
                                    &mut pctx as *mut _ as *mut c_void,
                                    &mut pct as *mut _ as *mut c_void,
                                    &mut ptc as *mut _ as *mut c_void,
                                    &mut h0_i as *mut _ as *mut c_void,
                                    &mut hc_i as *mut _ as *mut c_void,
                                    &mut nh_i as *mut _ as *mut c_void,
                                    &mut m_i as *mut _ as *mut c_void,
                                ];
                                self.kernels.k_mla_accum_ctx_tile.launch(
                                    (hc as u32, sub_m as u32, 1),
                                    (256, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut a,
                                )?;
                            }
                        }

                        h0 += hc;
                    }
                    tile_start += PREFILL_K_BLK as i32;
                }

                if stage_swa {
                    let (mut pstg, mut pcache, mut pswa) = (
                        self.d_swa_stage.as_device_ptr(),
                        l.kv_cache_ptr,
                        phys_swa_ptr,
                    );
                    let (mut sm_i, mut sb_i) = (sub_m as i32, self.swa_slot_bytes as i32);
                    unsafe {
                        let mut a: [*mut c_void; 5] = [
                            &mut pstg as *mut _ as *mut c_void,
                            &mut pcache as *mut _ as *mut c_void,
                            &mut pswa as *mut _ as *mut c_void,
                            &mut sm_i as *mut _ as *mut c_void,
                            &mut sb_i as *mut _ as *mut c_void,
                        ];
                        self.kernels.k_swa_commit_stage.launch(
                            (sub_m as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut a,
                        )?;
                    }
                }

                {
                    let (mut pctx, mut plst, mut pcf) =
                        (self.d_ctx.as_device_ptr(), l_state_ptr, ctx_f16_ptr);
                    let (mut nh_i, mut m_i, mut fr) = (l.nh as i32, sub_m as i32, fp16_i);
                    unsafe {
                        let mut a: [*mut c_void; 6] = [
                            &mut pctx as *mut _ as *mut c_void,
                            &mut plst as *mut _ as *mut c_void,
                            &mut pcf as *mut _ as *mut c_void,
                            &mut nh_i as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut fr as *mut _ as *mut c_void,
                        ];
                        self.kernels.k_mla_finalize_ctx_f16.launch(
                            (l.nh as u32, sub_m as u32, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut a,
                        )?;
                    }
                }
            } else {
                {
                    let (mut pqa, mut pc, mut ps, mut pctx, mut pbt, mut psl) = (
                        self.d_qa.as_device_ptr(),
                        l.kv_cache_ptr,
                        l.sinks_ptr,
                        self.d_ctx.as_device_ptr(),
                        if l.is_swa { swa_rings_ptr } else { self.d_block_tables.as_device_ptr() },
                        seq_lens_ptr,
                    );
                    let (mut mb_i, mut bs_i, mut swa_i, mut win_i, mut kq8_i, mut fr, mut nh_i, mut m_i) = (
                        if l.is_swa { 1i32 } else { max_blocks as i32 },
                        KV_BLOCK_SIZE as i32,
                        if l.is_swa { 1i32 } else { 0i32 },
                        cfg.window as i32,
                        kv_q8_i,
                        fp16_i,
                        l.nh as i32,
                        sub_m as i32,
                    );
                    unsafe {
                        let mut a: [*mut c_void; 14] = [
                            &mut pqa as *mut _ as *mut c_void,
                            &mut pc as *mut _ as *mut c_void,
                            &mut ps as *mut _ as *mut c_void,
                            &mut pctx as *mut _ as *mut c_void,
                            &mut pbt as *mut _ as *mut c_void,
                            &mut psl as *mut _ as *mut c_void,
                            &mut mb_i as *mut _ as *mut c_void,
                            &mut bs_i as *mut _ as *mut c_void,
                            &mut swa_i as *mut _ as *mut c_void,
                            &mut win_i as *mut _ as *mut c_void,
                            &mut kq8_i as *mut _ as *mut c_void,
                            &mut fr as *mut _ as *mut c_void,
                            &mut nh_i as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                        ];
                        self.kernels.k_mla_paged_attn.launch(
                            (l.nh as u32, sub_m as u32, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut a,
                        )?;
                    }
                }
                let mut n_ctx = (sub_m * l.nh * 512) as i32;
                let (mut pi, mut po) = (self.d_ctx.as_device_ptr(), ctx_f16_ptr);
                unsafe {
                    let mut a: [*mut c_void; 3] = [
                        &mut pi as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut n_ctx as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_f32_to_f16.launch(
                        (((n_ctx as usize + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }

            let wv_ptr = kv_b_f16_ptr + (192 * 512 * 2) as u64;
            cb.gemm_strided_batched_f16_in(
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                256,
                sub_m,
                512,
                1.0,
                wv_ptr,
                512,
                (448 * 512) as i64,
                ctx_f16_ptr,
                l.nh * 512,
                512,
                0.0,
                self.d_o_buf.as_device_ptr(),
                CUDA_R_32F,
                l.nh * 256,
                256,
                l.nh,
                &self.stream,
            )?;

            {
                let (mut po, mut pg) = (self.d_o_buf.as_device_ptr(), self.d_gate.as_device_ptr());
                let (mut n_el, mut fr) = ((sub_m * l.nh * 256) as i32, fp16_i);
                unsafe {
                    let mut a: [*mut c_void; 4] = [
                        &mut po as *mut _ as *mut c_void,
                        &mut pg as *mut _ as *mut c_void,
                        &mut n_el as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_mul_sigmoid_gate.launch(
                        (((n_el as usize + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
        } else {
            if l.kv_b_code == 0 {
                self.d_kv_b_f32
                    .copy_from_dev_async(0, l.kv_b.dev_ptr, l.kv_b.bytes, &self.stream)?;
            } else {
                let (mut pw, mut po) = (l.kv_b.dev_ptr, self.d_kv_b_f32.as_device_ptr());
                let (mut n_i, mut k_i, mut cid) =
                    (l.kv_b.n as i32, l.kv_b.k as i32, l.kv_b_code);
                unsafe {
                    let mut a: [*mut c_void; 5] = [
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut cid as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_dequant_sk.launch(
                        (l.kv_b.n as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            let (mut pqb, mut pkvb, mut ppos, mut pqa) = (
                self.d_q_b.as_device_ptr(),
                self.d_kv_b_f32.as_device_ptr(),
                pos_ptr,
                self.d_qa.as_device_ptr(),
            );
            let (mut m_i, mut nh_i, mut th, mut fr) = (sub_m as i32, l.nh as i32, l.theta, fp16_i);
            unsafe {
                let mut a: [*mut c_void; 8] = [
                    &mut pqb as *mut _ as *mut c_void,
                    &mut pkvb as *mut _ as *mut c_void,
                    &mut ppos as *mut _ as *mut c_void,
                    &mut pqa as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut th as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels.k_mla_prep_q.launch(
                    (l.nh as u32, sub_m as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
            {
                let (mut pqa, mut pc, mut ps, mut pctx, mut pbt, mut psl) = (
                    self.d_qa.as_device_ptr(),
                    l.kv_cache_ptr,
                    l.sinks_ptr,
                    self.d_ctx.as_device_ptr(),
                    if l.is_swa { swa_rings_ptr } else { self.d_block_tables.as_device_ptr() },
                    seq_lens_ptr,
                );
                let (mut mb_i, mut bs_i, mut swa_i, mut win_i, mut kq8_i, mut fr, mut nh_i, mut m_i) = (
                    if l.is_swa { 1i32 } else { max_blocks as i32 },
                    KV_BLOCK_SIZE as i32,
                    if l.is_swa { 1i32 } else { 0i32 },
                    cfg.window as i32,
                    kv_q8_i,
                    fp16_i,
                    l.nh as i32,
                    sub_m as i32,
                );
                unsafe {
                    let mut a: [*mut c_void; 14] = [
                        &mut pqa as *mut _ as *mut c_void,
                        &mut pc as *mut _ as *mut c_void,
                        &mut ps as *mut _ as *mut c_void,
                        &mut pctx as *mut _ as *mut c_void,
                        &mut pbt as *mut _ as *mut c_void,
                        &mut psl as *mut _ as *mut c_void,
                        &mut mb_i as *mut _ as *mut c_void,
                        &mut bs_i as *mut _ as *mut c_void,
                        &mut swa_i as *mut _ as *mut c_void,
                        &mut win_i as *mut _ as *mut c_void,
                        &mut kq8_i as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_mla_paged_attn.launch(
                        (l.nh as u32, sub_m as u32, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            let (mut pctx, mut pkvb, mut pgate, mut po) = (
                self.d_ctx.as_device_ptr(),
                self.d_kv_b_f32.as_device_ptr(),
                self.d_gate.as_device_ptr(),
                self.d_o_buf.as_device_ptr(),
            );
            let (mut nh_i, mut m_i, mut fr) = (l.nh as i32, sub_m as i32, fp16_i);
            unsafe {
                let mut a: [*mut c_void; 7] = [
                    &mut pctx as *mut _ as *mut c_void,
                    &mut pkvb as *mut _ as *mut c_void,
                    &mut pgate as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels.k_mla_vup_gate.launch(
                    (l.nh as u32, sub_m as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }

        self.trunk_linear_t(&l.o_proj, self.d_o_buf.as_device_ptr(), self.d_o_proj.as_device_ptr(), sub_m, hi)?;
        self.launch_hc_post_slice(self.d_o_proj.as_device_ptr(), 0, l.post_proj_norm_ptr, sub0, sub_m)?;
        self.launch_hc_pre_slice(&l.mlp_hc, self.d_x.as_device_ptr(), 8, sub0, sub_m)?;

        if il == 0 {
            let g_t = l.dense_gate.as_ref().unwrap();
            let u_t = l.dense_up.as_ref().unwrap();
            let d_t = l.dense_down.as_ref().unwrap();
            let inter0 = g_t.n;
            let prep_mlp = self.prepare_linear_input(x_cur, sub_m, g_t.k, hi)?;
            self.trunk_linear_prepared_t(prep_mlp, g_t, x_cur, self.d_mlp_g.as_device_ptr(), sub_m, hi)?;
            self.trunk_linear_prepared_t(prep_mlp, u_t, x_cur, self.d_mlp_u.as_device_ptr(), sub_m, hi)?;
            let mut n_sw = (sub_m * inter0) as i32;
            let (mut pg, mut pu, mut ph) = (
                self.d_mlp_g.as_device_ptr(),
                self.d_mlp_u.as_device_ptr(),
                self.d_mlp_h.as_device_ptr(),
            );
            unsafe {
                let mut a: [*mut c_void; 4] = [
                    &mut pg as *mut _ as *mut c_void,
                    &mut pu as *mut _ as *mut c_void,
                    &mut ph as *mut _ as *mut c_void,
                    &mut n_sw as *mut _ as *mut c_void,
                ];
                self.kernels.k_swiglu_unclamped.launch(
                    (((sub_m * inter0 + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
            self.trunk_linear_t(d_t, self.d_mlp_h.as_device_ptr(), self.d_f2.as_device_ptr(), sub_m, hi)?;
            self.launch_hc_post_slice(self.d_f2.as_device_ptr(), 0, l.dense_post_norm_ptr, sub0, sub_m)?;
        } else {
            let rg_t = l.router_gate.as_ref().unwrap();
            let rd_t = l.routed_down.as_ref().unwrap();
            let prep_mlp = self.prepare_linear_input(x_cur, sub_m, rg_t.k, hi)?;
            self.trunk_linear_prepared_t(prep_mlp, rg_t, x_cur, self.d_router_logits.as_device_ptr(), sub_m, hi)?;
            self.trunk_linear_prepared_t(
                prep_mlp,
                rd_t,
                x_cur,
                self.d_z_in.as_device_ptr() + (sub0 * HY4_D * 4) as u64,
                sub_m,
                hi,
            )?;
            {
                let (mut plg, mut pb, mut pidx, mut pw) = (
                    self.d_router_logits.as_device_ptr(),
                    l.router_bias_ptr,
                    self.d_eids.as_device_ptr() + (sub0 * HY4_TOPK * 4) as u64,
                    self.d_ew.as_device_ptr() + (sub0 * HY4_TOPK * 4) as u64,
                );
                let (mut e_i, mut k_i, mut sc, mut m_i) =
                    (HY4_E as i32, HY4_TOPK as i32, cfg.routed_scale, sub_m as i32);
                unsafe {
                    let mut a: [*mut c_void; 8] = [
                        &mut plg as *mut _ as *mut c_void,
                        &mut pb as *mut _ as *mut c_void,
                        &mut pidx as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut e_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut sc as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_router_topk.launch(
                        (sub_m as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn launch_layer_part_b_shared(&self, il: usize, m: usize, hi: bool) -> Result<(), String> {
        self.launch_layer_part_b_shared_slice(il, 0, m, hi)
    }

    fn launch_layer_part_b_shared_slice(
        &self,
        il: usize,
        sub0: usize,
        sub_m: usize,
        hi: bool,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let l = &self.layers[il];
        let sg = l.sh_gate.as_ref().unwrap();
        let su = l.sh_up.as_ref().unwrap();
        let sd = l.sh_down.as_ref().unwrap();
        let x_cur = self.d_cur.as_device_ptr() + (sub0 * cfg.hidden * 4) as u64;
        let prep_sh = self.prepare_linear_input(x_cur, sub_m, sg.k, hi)?;
        self.trunk_linear_prepared_t(prep_sh, sg, x_cur, self.d_mlp_g.as_device_ptr(), sub_m, hi)?;
        self.trunk_linear_prepared_t(prep_sh, su, x_cur, self.d_mlp_u.as_device_ptr(), sub_m, hi)?;
        {
            let mut n_sw = (sub_m * HY4_D) as i32;
            let (mut pg, mut pu, mut ph) = (
                self.d_mlp_g.as_device_ptr(),
                self.d_mlp_u.as_device_ptr(),
                self.d_mlp_h.as_device_ptr(),
            );
            unsafe {
                let mut a: [*mut c_void; 4] = [
                    &mut pg as *mut _ as *mut c_void,
                    &mut pu as *mut _ as *mut c_void,
                    &mut ph as *mut _ as *mut c_void,
                    &mut n_sw as *mut _ as *mut c_void,
                ];
                self.kernels.k_swiglu_unclamped.launch(
                    (((sub_m * HY4_D + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }
        self.trunk_linear_t(
            sd,
            self.d_mlp_h.as_device_ptr(),
            self.d_f3m.as_device_ptr() + (sub0 * cfg.hidden * 4) as u64,
            sub_m,
            hi,
        )
    }

    fn launch_head_full(&self, x_dptr: u64, n_rows: usize, hi: bool) -> Result<(), String> {
        self.launch_hc_pre_t(&self.head.hc_head, x_dptr, 4, n_rows)?;
        self.trunk_linear_t(
            &self.head.lm_head,
            self.d_cur.as_device_ptr(),
            self.d_logits.as_device_ptr(),
            n_rows,
            hi,
        )
    }

    fn poll_vcache_completions(&mut self) -> Result<(), String> {
        for slot in &mut self.vprom_ring {
            if slot.pending.is_some() && slot.ev_done.query()? {
                let cmd = slot.pending.take().unwrap();
                self.vcache.complete_promotion(&cmd, &mut self.vram_experts);
            }
        }
        for cmd in self.pending_d2d_promotes.drain(..) {
            self.vcache.complete_promotion(&cmd, &mut self.vram_experts);
        }
        Ok(())
    }

    fn free_vprom_slots(&self) -> usize {
        self.vprom_ring.iter().filter(|s| s.pending.is_none()).count()
    }

    #[inline]
    fn is_host_pinned(&self, ptr: *const u8, len: usize) -> bool {
        if !self.arena_pinned || len == 0 {
            return false;
        }
        let addr = ptr as usize;
        self.pinned_ranges
            .iter()
            .any(|&(s, e)| addr >= s && addr + len <= e)
    }

    fn enqueue_pcie_upload(&mut self, buf: usize, ml: usize, eid: usize) -> Result<(), String> {
        let Some((_, body)) = self.weights.arena.expert(ml, eid) else {
            return Ok(());
        };
        self.stream_pcie.wait_event(&self.ev_pcie_done[buf])?;
        if self.is_host_pinned(body.as_ptr(), body.len()) {
            self.d_pcie_scratch[buf].upload_at_async_raw(
                0,
                body.as_ptr(),
                body.len(),
                &self.stream_pcie,
            )?;
        } else {
            let n = {
                let stage = self.h_pcie_stage[buf].as_mut_slice();
                let copy_n = body.len().min(stage.len());
                stage[..copy_n].copy_from_slice(&body[..copy_n]);
                copy_n
            };
            self.d_pcie_scratch[buf].upload_at_async(
                0,
                &self.h_pcie_stage[buf].as_slice()[..n],
                &self.stream_pcie,
            )?;
        }
        self.ev_pcie_ready[buf].record(&self.stream_pcie)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_one_gpu_expert(
        &self,
        base: u64,
        dev_offset: usize,
        dn_off: usize,
        gu_code: SkCode,
        dn_code: SkCode,
        mg: usize,
        p_off: usize,
        y_out_dptr: u64,
        swiglu_limit: f32,
    ) -> Result<(), String> {
        {
            let (mut psrc, mut pidx, mut pdst) = (
                self.d_z_in.as_device_ptr(),
                self.d_gpu_tok_idx.as_device_ptr() + (p_off * 4) as u64,
                self.d_mlp_h.as_device_ptr(),
            );
            let (mut m_out, mut d_i) = (mg as i32, HY4_D as i32);
            unsafe {
                let mut a: [*mut c_void; 5] = [
                    &mut psrc as *mut _ as *mut c_void,
                    &mut pidx as *mut _ as *mut c_void,
                    &mut pdst as *mut _ as *mut c_void,
                    &mut m_out as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_gather_rows.launch(
                    (mg as u32, ((HY4_D + 255) / 256) as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }
        let gu_fmt = sk_code_to_weight_fmt(gu_code)?;
        let dn_fmt = sk_code_to_weight_fmt(dn_code)?;
        let rbytes_gu = 6 * gu_code.superblock_bytes();
        let wg_ptr = base + (dev_offset + 3072) as u64;
        let wu_ptr = wg_ptr + (HY4_D * rbytes_gu) as u64;
        let wd_ptr = base + (dev_offset + dn_off) as u64;
        let sq_ptr = base + dev_offset as u64;

        let prep_exp =
            self.prepare_linear_input(self.d_mlp_h.as_device_ptr(), mg, HY4_D, self.moe_hi)?;
        self.linear_prepared_raw(
            prep_exp,
            wg_ptr,
            gu_fmt,
            HY4_D,
            HY4_D,
            self.d_mlp_h.as_device_ptr(),
            self.d_mlp_g.as_device_ptr(),
            mg,
            self.moe_hi,
        )?;
        self.linear_prepared_raw(
            prep_exp,
            wu_ptr,
            gu_fmt,
            HY4_D,
            HY4_D,
            self.d_mlp_h.as_device_ptr(),
            self.d_mlp_u.as_device_ptr(),
            mg,
            self.moe_hi,
        )?;
        {
            let (mut pg, mut pu, mut psq, mut po) = (
                self.d_mlp_g.as_device_ptr(),
                self.d_mlp_u.as_device_ptr(),
                sq_ptr,
                self.d_mlp_h.as_device_ptr(),
            );
            let (mut n_i, mut dm, mut lim) = ((mg * HY4_D) as i32, HY4_D as i32, swiglu_limit);
            unsafe {
                let mut a: [*mut c_void; 7] = [
                    &mut pg as *mut _ as *mut c_void,
                    &mut pu as *mut _ as *mut c_void,
                    &mut psq as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut dm as *mut _ as *mut c_void,
                    &mut lim as *mut _ as *mut c_void,
                ];
                self.kernels.k_swiglu_clamp_sq.launch(
                    (((mg * HY4_D + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }
        self.quantize_and_linear_raw(
            wd_ptr,
            dn_fmt,
            HY4_D,
            HY4_D,
            self.d_mlp_h.as_device_ptr(),
            y_out_dptr,
            mg,
            self.moe_hi,
        )
    }

    fn scatter_add_gpu_expert(&self, mg: usize, p_off: usize) -> Result<(), String> {
        let (mut py, mut pidx, mut pw, mut pz) = (
            self.d_y_pairs.as_device_ptr(),
            self.d_gpu_tok_idx.as_device_ptr() + (p_off * 4) as u64,
            self.d_gpu_tok_w.as_device_ptr() + (p_off * 4) as u64,
            self.d_z_out.as_device_ptr(),
        );
        let (mut mg_i, mut d_i) = (mg as i32, HY4_D as i32);
        unsafe {
            let mut a: [*mut c_void; 6] = [
                &mut py as *mut _ as *mut c_void,
                &mut pidx as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut pz as *mut _ as *mut c_void,
                &mut mg_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_expert_scatter_add.launch(
                (mg as u32, ((HY4_D + 255) / 256) as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    fn dispatch_vcache_cmd(&mut self, cmd: VcachePromoteCmd) -> Result<(), String> {
        let Some(ref vram_buf) = self.d_vram_experts else {
            return Ok(());
        };
        let n_ring = self.vprom_ring.len();
        if n_ring == 0 {
            return Ok(());
        }
        let mut chosen = None;
        for step in 0..n_ring {
            let idx = (self.vprom_cursor + step) % n_ring;
            if self.vprom_ring[idx].pending.is_none() {
                chosen = Some(idx);
                self.vprom_cursor = (idx + 1) % n_ring;
                break;
            }
        }
        let Some(ridx) = chosen else {
            return Ok(());
        };
        let Some((_, body)) = self.weights.arena.expert(cmd.ml, cmd.eid) else {
            return Ok(());
        };
        let can_zero_copy = self.is_host_pinned(body.as_ptr(), body.len());
        let slot = &mut self.vprom_ring[ridx];
        slot.ev_evict_safe.record(&self.stream)?;
        self.stream_vprom.wait_event(&slot.ev_evict_safe)?;
        if can_zero_copy {
            vram_buf.upload_at_async_raw(
                cmd.dev_offset,
                body.as_ptr(),
                body.len(),
                &self.stream_vprom,
            )?;
        } else {
            let copy_len = {
                let stage = slot.h_stage.as_mut_slice();
                let n = body.len().min(stage.len());
                stage[..n].copy_from_slice(&body[..n]);
                n
            };
            vram_buf.upload_at_async(
                cmd.dev_offset,
                &slot.h_stage.as_slice()[..copy_len],
                &self.stream_vprom,
            )?;
        }
        slot.ev_done.record(&self.stream_vprom)?;
        slot.pending = Some(cmd);
        Ok(())
    }

    fn schedule_vcache_decode_promotes(&mut self, ml: usize, max_swaps: usize) -> Result<(), String> {
        self.poll_vcache_completions()?;
        let avail = self.free_vprom_slots().min(max_swaps);
        if avail == 0 {
            return Ok(());
        }
        let cmds = {
            let arena = &self.weights.arena;
            self.vcache.plan_layer_promotions(
                ml,
                &self.scratch_layer_misses,
                &mut self.vram_experts,
                |l, e| arena.expert(l, e).map(|(m, _)| (m.body_bytes, m.dn_off, m.gu_code, m.dn_code)),
                avail,
            )
        };
        for cmd in cmds {
            self.dispatch_vcache_cmd(cmd)?;
        }
        Ok(())
    }

    fn rebalance_vcache_prefill(&mut self) -> Result<(), String> {
        self.poll_vcache_completions()?;
        let avail = self.free_vprom_slots();
        if avail == 0 {
            return Ok(());
        }
        let cmds = {
            let arena = &self.weights.arena;
            self.vcache.plan_global_rebalance(
                &mut self.vram_experts,
                |l, e| arena.expert(l, e).map(|(m, _)| (m.body_bytes, m.dn_off, m.gu_code, m.dn_code)),
                avail,
            )
        };
        for cmd in cmds {
            self.dispatch_vcache_cmd(cmd)?;
        }
        Ok(())
    }

    /// Execute one batched forward pass over `m <= self.max_chunk` tokens across 42 layers on GPU+CPU.
    /// Returns `[logit_rows.len(), vocab]` logits (empty when `logit_rows.is_empty()`).
    pub fn step_batch(&mut self, step: &BatchTokenStep<'_>) -> Result<Vec<f32>, String> {
        let m = step.tokens.len();
        if m == 0 {
            return Ok(Vec::new());
        }
        assert!(m <= self.max_chunk, "batch size {m} > max_chunk ({})", self.max_chunk);
        assert!(
            step.logit_rows.len() <= MAX_LOGIT_ROWS,
            "logit_rows len {} > MAX_LOGIT_ROWS ({MAX_LOGIT_ROWS})",
            step.logit_rows.len()
        );
        if self.vcache.n_slots > 0 {
            self.poll_vcache_completions()?;
        }
        let cfg = self.cfg().clone();
        let hi = true;
        let fp16_i = if self.prec.fp16_act { 1i32 } else { 0i32 };
        let kv_q8_i = if self.prec.kv_q8 || self.kv_pool.dtype.is_q8() {
            1i32
        } else {
            0i32
        };
        let mut prof = StepProfile::default();

        let contig_prefill = if m >= 16 && self.cublas.is_some() {
            let is_contig_pos = step.positions.windows(2).all(|w| w[1] == w[0] + 1);
            let is_same_seq = step.seq_states.windows(2).all(|w| {
                core::ptr::eq(w[0], w[1])
                    || (w[0].swa_ring_id == w[1].swa_ring_id && w[0].block_table == w[1].block_table)
            });
            if is_contig_pos && is_same_seq {
                Some((step.positions[0], step.seq_states[0].swa_ring_id as i32))
            } else {
                None
            }
        } else {
            None
        };
        if contig_prefill.is_none() {
            assert!(
                m <= ATTN_SUBCHUNK,
                "non-contiguous batch size {m} > ATTN_SUBCHUNK ({ATTN_SUBCHUNK})"
            );
        }

        // Upload step metadata using pinned staging buffers
        let max_blocks = self.kv_pool.max_dsa_blocks.max(1);
        let bt_rows = if contig_prefill.is_some() { 1 } else { m };
        {
            let ids_s = unsafe { core::slice::from_raw_parts_mut(self.h_ids.as_mut_ptr() as *mut i32, m) };
            let pos_s = unsafe { core::slice::from_raw_parts_mut(self.h_pos.as_mut_ptr() as *mut i32, m) };
            let pd_s = unsafe { core::slice::from_raw_parts_mut(self.h_phys_dsa.as_mut_ptr() as *mut i32, m) };
            let ps_s = unsafe { core::slice::from_raw_parts_mut(self.h_phys_swa.as_mut_ptr() as *mut i32, m) };
            let sr_s = unsafe { core::slice::from_raw_parts_mut(self.h_swa_rings.as_mut_ptr() as *mut i32, m) };
            let sl_s = unsafe { core::slice::from_raw_parts_mut(self.h_seq_lens.as_mut_ptr() as *mut i32, m) };
            let bt_s = unsafe {
                core::slice::from_raw_parts_mut(self.h_block_tables.as_mut_ptr() as *mut i32, bt_rows * max_blocks)
            };
            for i in 0..m {
                ids_s[i] = step.tokens[i];
                pos_s[i] = step.positions[i];
                pd_s[i] = step.phys_slots[i].0 as i32;
                ps_s[i] = step.phys_slots[i].1 as i32;
                sr_s[i] = step.seq_states[i].swa_ring_id as i32;
                sl_s[i] = step.positions[i] + 1;
            }
            for i in 0..bt_rows {
                let bt = &step.seq_states[i].block_table;
                for (bi, &bid) in bt.iter().enumerate() {
                    if bi < max_blocks {
                        bt_s[i * max_blocks + bi] = bid as i32;
                    }
                }
            }
            self.d_ids.upload_async(ids_s, &self.stream)?;
            self.d_pos.upload_async(pos_s, &self.stream)?;
            self.d_phys_dsa.upload_async(pd_s, &self.stream)?;
            self.d_phys_swa.upload_async(ps_s, &self.stream)?;
            self.d_swa_rings.upload_async(sr_s, &self.stream)?;
            self.d_seq_lens.upload_async(sl_s, &self.stream)?;
            self.d_block_tables.upload_async(bt_s, &self.stream)?;
        }

        let is_graph_size = self.use_cuda_graphs && matches!(m, 1 | 2 | 4 | 8);
        let mut capture_set: Option<DecodeGraphSet> = if is_graph_size && !self.decode_graphs.contains_key(&m) {
            Some(DecodeGraphSet {
                embed: {
                    self.stream.begin_capture()?;
                    self.launch_embed(m)?;
                    let g = self.stream.end_capture_instantiate()?;
                    g.launch(&self.stream)?;
                    g
                },
                engram: Vec::with_capacity(cfg.n_layers),
                part_a: Vec::with_capacity(cfg.n_layers),
                part_b: Vec::with_capacity(cfg.n_layers),
                head: None,
            })
        } else {
            None
        };

        if let Some(ref gs) = self.decode_graphs.get(&m).filter(|_| is_graph_size) {
            gs.embed.launch(&self.stream)?;
        } else if capture_set.is_none() {
            self.launch_embed(m)?;
        }

        let has_graph_ready = is_graph_size && self.decode_graphs.contains_key(&m);

        for il in 0..cfg.n_layers {
            // Engram on L1, L11, L21, L31
            if let (Some(ref eng), Some(mo)) = (&self.engram, self.engram_layer_map[il]) {
                let ecfg = &self.weights.manifest.engram;
                let t_eng = Instant::now();
                let mut sub0 = 0usize;
                while sub0 < m {
                    let sub_m = (m - sub0).min(ATTN_SUBCHUNK);
                    {
                        let r_base = sub0 * ENGRAM_COLS * ENGRAM_ROW_BYTES;
                        let r_end = (sub0 + sub_m) * ENGRAM_COLS * ENGRAM_ROW_BYTES;
                        let v_base = sub0 * ENGRAM_COLS;
                        let v_end = (sub0 + sub_m) * ENGRAM_COLS;
                        let raw_dst = &mut self.h_eng_raw.as_mut_slice()[r_base..r_end];
                        let val_dst = &mut self.h_eng_valid.as_mut_slice()[v_base..v_end];
                        for i in 0..sub_m {
                            let tok_i = sub0 + i;
                            let pos = step.positions[tok_i] as usize;
                            engram_hash(
                                ecfg,
                                mo,
                                step.tok_histories[tok_i],
                                pos,
                                pos + 1,
                                &mut self.scratch_row_ids,
                                &mut val_dst[i * ENGRAM_COLS..(i + 1) * ENGRAM_COLS],
                            );
                            eng.reader.fetch_raw(
                                &self.scratch_row_ids,
                                &mut raw_dst[i * ENGRAM_COLS * ENGRAM_ROW_BYTES
                                    ..(i + 1) * ENGRAM_COLS * ENGRAM_ROW_BYTES],
                            )?;
                        }
                        self.d_eng_raw.upload_async(raw_dst, &self.stream)?;
                        self.d_eng_valid.upload_async(val_dst, &self.stream)?;
                    }

                    if has_graph_ready {
                        let g = self.decode_graphs[&m].engram[il].as_ref().unwrap();
                        g.launch(&self.stream)?;
                    } else if let Some(ref mut cs) = capture_set {
                        self.stream.begin_capture()?;
                        self.launch_engram_gpu(il, m, hi)?;
                        let g = self.stream.end_capture_instantiate()?;
                        g.launch(&self.stream)?;
                        cs.engram.push(Some(g));
                    } else {
                        self.launch_engram_gpu_slice(il, sub0, sub_m, hi)?;
                    }
                    sub0 += sub_m;
                }
                prof.engram_us += t_eng.elapsed().as_micros() as u64;
            } else if let Some(ref mut cs) = capture_set {
                cs.engram.push(None);
            }

            // Part A: Attention + Router + routed_down (or L0 Dense MLP), sub-chunked at ATTN_SUBCHUNK
            let t_ar = Instant::now();
            if has_graph_ready {
                self.decode_graphs[&m].part_a[il].launch(&self.stream)?;
            } else if let Some(ref mut cs) = capture_set {
                self.stream.begin_capture()?;
                self.launch_layer_part_a(
                    il,
                    m,
                    max_blocks,
                    hi,
                    fp16_i,
                    kv_q8_i,
                    contig_prefill,
                )?;
                let g = self.stream.end_capture_instantiate()?;
                g.launch(&self.stream)?;
                cs.part_a.push(g);
            } else {
                let mut sub0 = 0usize;
                while sub0 < m {
                    let sub_m = (m - sub0).min(ATTN_SUBCHUNK);
                    let sub_cp = contig_prefill.map(|(p0, ring)| (p0 + sub0 as i32, ring));
                    self.launch_layer_part_a_slice(
                        il,
                        sub0,
                        sub_m,
                        m,
                        max_blocks,
                        hi,
                        fp16_i,
                        kv_q8_i,
                        sub_cp,
                    )?;
                    sub0 += sub_m;
                }
            }

            if il == 0 {
                if let Some(ref mut cs) = capture_set {
                    cs.part_b.push(None);
                }
                prof.attn_router_us += t_ar.elapsed().as_micros() as u64;
                continue;
            }

            // Dual-stream overlap: schedule D2H on stream_d2h and queue Part B shared_experts on stream concurrently
            self.ev_router_ready.record(&self.stream)?;
            self.stream_d2h.wait_event(&self.ev_router_ready)?;
            let n_pairs = m * HY4_TOPK;
            unsafe {
                let eids_host =
                    core::slice::from_raw_parts_mut(self.h_eids.as_mut_ptr() as *mut i32, n_pairs);
                let ew_host =
                    core::slice::from_raw_parts_mut(self.h_ew.as_mut_ptr() as *mut f32, n_pairs);
                let zin_host =
                    core::slice::from_raw_parts_mut(self.h_z_in.as_mut_ptr() as *mut f32, m * HY4_D);
                self.d_eids.download_async(eids_host, &self.stream_d2h)?;
                self.d_ew.download_async(ew_host, &self.stream_d2h)?;
                self.d_z_in.download_async(zin_host, &self.stream_d2h)?;
            }
            self.ev_d2h_done.record(&self.stream_d2h)?;

            if has_graph_ready {
                self.decode_graphs[&m].part_b[il].as_ref().unwrap().launch(&self.stream)?;
            } else if let Some(ref mut cs) = capture_set {
                self.stream.begin_capture()?;
                self.launch_layer_part_b_shared(il, m, hi)?;
                let g = self.stream.end_capture_instantiate()?;
                g.launch(&self.stream)?;
                cs.part_b.push(Some(g));
            } else {
                let mut sub0 = 0usize;
                while sub0 < m {
                    let sub_m = (m - sub0).min(ATTN_SUBCHUNK);
                    self.launch_layer_part_b_shared_slice(il, sub0, sub_m, hi)?;
                    sub0 += sub_m;
                }
            }

            self.ev_d2h_done.synchronize()?;
            prof.attn_router_us += t_ar.elapsed().as_micros() as u64;
            let t_gpu_moe = Instant::now();

            let is_prefill = m >= 16;
            let ml = il - 1;
            let base_ml = ml * HY4_E;
            let mut has_cpu = false;
            let mut total_gpu_pairs = 0usize;
            {
                let eids_host = unsafe {
                    core::slice::from_raw_parts(self.h_eids.as_ptr() as *const i32, n_pairs)
                };
                let ew_host = unsafe {
                    core::slice::from_raw_parts(self.h_ew.as_ptr() as *const f32, n_pairs)
                };
                self.scratch_cpu_eids[..n_pairs].copy_from_slice(eids_host);
                if !is_prefill {
                    self.scratch_pos_of[..n_pairs].fill(-1);
                }
                self.scratch_gpu_eids.clear();
                self.scratch_pcie_eids.clear();
                self.scratch_gpu_q_flat.clear();
                self.scratch_layer_misses.clear();

                let use_pcie_decode = !is_prefill && self.pcie_miss_frac > 0.0;
                let use_pcie_prefill = m >= 64 && self.prefill_cpu_frac < 1.0;
                let record_prof = self.record_profile_path.is_some();
                for q in 0..n_pairs {
                    let e = eids_host[q] as usize;
                    let ew = ew_host[q];
                    if record_prof && e < HY4_E {
                        self.expert_counts[base_ml + e] += 1;
                    }
                    if self.vcache.n_slots > 0 && e < HY4_E {
                        self.vcache.record_access(ml, e, ew);
                    }
                    if self.vram_experts_loaded > 0 && e < HY4_E && self.vram_experts[base_ml + e].is_some() {
                        self.scratch_cpu_eids[q] = -1;
                        prof.vram_hits += 1;
                        if self.scratch_gpu_counts[e] == 0 {
                            self.scratch_gpu_eids.push(e);
                        }
                        self.scratch_gpu_counts[e] += 1;
                        total_gpu_pairs += 1;
                    } else {
                        has_cpu = true;
                        prof.cpu_misses += 1;
                        if self.vcache.n_slots > 0 && e < HY4_E {
                            self.scratch_layer_misses.push((e, ew));
                        }
                        if (use_pcie_decode || use_pcie_prefill)
                            && e < HY4_E
                            && self.weights.arena.expert(ml, e).is_some()
                        {
                            if self.scratch_miss_counts[e] == 0 {
                                self.scratch_pcie_eids.push(e);
                            }
                            self.scratch_miss_counts[e] += 1;
                        }
                    }
                }
                if !self.scratch_pcie_eids.is_empty() {
                    self.scratch_pcie_scores.clear();
                    if is_prefill {
                        for &e in &self.scratch_pcie_eids {
                            let cnt = self.scratch_miss_counts[e];
                            if cnt >= 16 {
                                self.scratch_pcie_scores.push((e, cnt as f32));
                            } else {
                                self.scratch_miss_counts[e] = 0;
                            }
                        }
                        self.scratch_pcie_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
                        let n_miss = self.scratch_pcie_eids.len();
                        let n_cpu = ((n_miss as f32) * self.prefill_cpu_frac).round() as usize;
                        let n_pcie = n_miss
                            .saturating_sub(n_cpu)
                            .min(self.scratch_pcie_scores.len());
                        self.scratch_pcie_eids.clear();
                        for &(e, _) in self.scratch_pcie_scores.iter().take(n_pcie) {
                            self.scratch_pcie_eids.push(e);
                        }
                        for &(e, _) in self.scratch_pcie_scores.iter().skip(n_pcie) {
                            self.scratch_miss_counts[e] = 0;
                        }
                    } else {
                        for &e in &self.scratch_pcie_eids {
                            if !self.pcie_auto || self.scratch_miss_counts[e] >= 2 {
                                let s = (self.scratch_miss_counts[e] as f32) * 100.0 + self.vcache.score(ml, e);
                                self.scratch_pcie_scores.push((e, s));
                            } else {
                                self.scratch_miss_counts[e] = 0;
                            }
                        }
                        let n_cand = self.scratch_pcie_scores.len();
                        let raw = ((self.scratch_pcie_eids.len() as f32) * self.pcie_miss_frac).round() as usize;
                        let n_pcie = if n_cand == 0 {
                            0
                        } else {
                            let min_take = if self.pcie_miss_frac >= 0.12 { 1 } else { 0 };
                            raw.clamp(min_take, n_cand)
                        };
                        self.scratch_pcie_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
                        self.scratch_pcie_eids.clear();
                        for &(e, _) in self.scratch_pcie_scores.iter().take(n_pcie) {
                            self.scratch_pcie_eids.push(e);
                        }
                        for &(e, _) in self.scratch_pcie_scores.iter().skip(n_pcie) {
                            self.scratch_miss_counts[e] = 0;
                        }
                    }
                    if !self.scratch_pcie_eids.is_empty() {
                        has_cpu = false;
                        for q in 0..n_pairs {
                            let e_i = self.scratch_cpu_eids[q];
                            if e_i >= 0 {
                                let eu = e_i as usize;
                                if eu < HY4_E && self.scratch_miss_counts[eu] > 0 {
                                    self.scratch_cpu_eids[q] = -1;
                                    total_gpu_pairs += 1;
                                } else {
                                    has_cpu = true;
                                }
                            }
                        }
                    }
                }
                self.scratch_gpu_tok_idx.clear();
                self.scratch_gpu_tok_w.clear();
                if total_gpu_pairs > 0 {
                    self.scratch_gpu_eids.sort_unstable();
                    let mut off = 0usize;
                    for &e in &self.scratch_gpu_eids {
                        self.scratch_gpu_offsets[e] = off;
                        self.scratch_gpu_cursors[e] = off;
                        off += self.scratch_gpu_counts[e];
                    }
                    for &e in &self.scratch_pcie_eids {
                        self.scratch_gpu_offsets[e] = off;
                        self.scratch_gpu_cursors[e] = off;
                        off += self.scratch_miss_counts[e];
                    }
                    self.scratch_gpu_q_flat.resize(total_gpu_pairs, 0);
                    for q in 0..n_pairs {
                        if self.scratch_cpu_eids[q] < 0 {
                            let e = eids_host[q] as usize;
                            let dst = self.scratch_gpu_cursors[e];
                            self.scratch_gpu_q_flat[dst] = q;
                            self.scratch_gpu_cursors[e] = dst + 1;
                        }
                    }
                    self.scratch_gpu_tok_idx.resize(total_gpu_pairs, 0);
                    if is_prefill {
                        self.scratch_gpu_tok_w.resize(total_gpu_pairs, 0.0);
                        for (p_cur, &q) in self.scratch_gpu_q_flat.iter().enumerate() {
                            self.scratch_gpu_tok_idx[p_cur] = (q / HY4_TOPK) as i32;
                            self.scratch_gpu_tok_w[p_cur] = ew_host[q];
                        }
                    } else {
                        for (p_cur, &q) in self.scratch_gpu_q_flat.iter().enumerate() {
                            self.scratch_pos_of[q] = p_cur as i32;
                            self.scratch_gpu_tok_idx[p_cur] = (q / HY4_TOPK) as i32;
                        }
                    }
                }
            }

            // Overlap: submit ti-cpu MoePool asynchronously BEFORE GPU VRAM + PCIe experts
            let t_cpu_start = Instant::now();
            let cpu_gen = if has_cpu {
                let zin_host = unsafe {
                    core::slice::from_raw_parts(self.h_z_in.as_ptr() as *const f32, m * HY4_D)
                };
                let ew_host = unsafe {
                    core::slice::from_raw_parts(self.h_ew.as_ptr() as *const f32, n_pairs)
                };
                let zcpu_host = unsafe {
                    core::slice::from_raw_parts_mut(self.h_z_cpu.as_mut_ptr() as *mut f32, m * HY4_D)
                };
                Some(self.moe_pool.submit_layer_async(
                    &self.weights.arena,
                    ml,
                    m,
                    zin_host,
                    &self.scratch_cpu_eids[..n_pairs],
                    ew_host,
                    zcpu_host,
                    self.moe_hi,
                    2,
                ))
            } else {
                let zcpu_host = unsafe {
                    core::slice::from_raw_parts_mut(self.h_z_cpu.as_mut_ptr() as *mut f32, m * HY4_D)
                };
                zcpu_host.fill(0.0);
                None
            };

            let n_gp = self.scratch_gpu_eids.len();
            let n_pcie = self.scratch_pcie_eids.len();
            if total_gpu_pairs > 0 {
                let idx_host = unsafe {
                    core::slice::from_raw_parts_mut(
                        self.h_gpu_tok_idx.as_mut_ptr() as *mut i32,
                        self.scratch_gpu_tok_idx.len(),
                    )
                };
                idx_host.copy_from_slice(&self.scratch_gpu_tok_idx);
                self.d_gpu_tok_idx.upload_async(idx_host, &self.stream)?;
                if is_prefill {
                    let w_host = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.h_gpu_tok_w.as_mut_ptr() as *mut f32,
                            self.scratch_gpu_tok_w.len(),
                        )
                    };
                    w_host.copy_from_slice(&self.scratch_gpu_tok_w);
                    self.d_gpu_tok_w.upload_async(w_host, &self.stream)?;
                    let mut n_z = (m * HY4_D) as i32;
                    let mut pzo = self.d_z_out.as_device_ptr();
                    unsafe {
                        let mut a: [*mut c_void; 2] = [
                            &mut pzo as *mut _ as *mut c_void,
                            &mut n_z as *mut _ as *mut c_void,
                        ];
                        self.kernels.k_zero_f32.launch(
                            (((m * HY4_D + 255) / 256) as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut a,
                        )?;
                    }
                }
            }
            if n_pcie > 0 {
                let first_eid = self.scratch_pcie_eids[0];
                self.enqueue_pcie_upload(0, ml, first_eid)?;
            }
            if n_gp > 0 {
                if let Some(ref vram_buf) = self.d_vram_experts {
                    let base = vram_buf.as_device_ptr();
                    let y_base = self.d_y_pairs.as_device_ptr();
                    for gi in 0..n_gp {
                        let eid = self.scratch_gpu_eids[gi];
                        let mg = self.scratch_gpu_counts[eid];
                        let p_off = self.scratch_gpu_offsets[eid];
                        self.scratch_gpu_counts[eid] = 0;
                        let ge = self.vram_experts[base_ml + eid].as_ref().unwrap();
                        let y_out = if is_prefill {
                            y_base
                        } else {
                            y_base + (p_off * HY4_D * 4) as u64
                        };
                        self.launch_one_gpu_expert(
                            base,
                            ge.dev_offset,
                            ge.dn_off,
                            ge.gu_code,
                            ge.dn_code,
                            mg,
                            p_off,
                            y_out,
                            cfg.swiglu_limit,
                        )?;
                        if is_prefill {
                            self.scatter_add_gpu_expert(mg, p_off)?;
                        }
                    }
                } else {
                    for &eid in &self.scratch_gpu_eids {
                        self.scratch_gpu_counts[eid] = 0;
                    }
                }
            }
            let mut d2d_swaps = 0usize;
            if n_pcie > 0 {
                let y_base = self.d_y_pairs.as_device_ptr();
                for pi in 0..n_pcie {
                    let buf = pi & 1;
                    let eid = self.scratch_pcie_eids[pi];
                    let mg = self.scratch_miss_counts[eid];
                    let p_off = self.scratch_gpu_offsets[eid];
                    self.scratch_miss_counts[eid] = 0;
                    if pi + 1 < n_pcie {
                        let next_eid = self.scratch_pcie_eids[pi + 1];
                        self.enqueue_pcie_upload((pi + 1) & 1, ml, next_eid)?;
                    }
                    let Some((body_bytes, dn_off, gu_code, dn_code)) = self
                        .weights
                        .arena
                        .expert(ml, eid)
                        .map(|(mt, _)| (mt.body_bytes, mt.dn_off, mt.gu_code, mt.dn_code))
                    else {
                        continue;
                    };
                    self.stream.wait_event(&self.ev_pcie_ready[buf])?;
                    let scratch_ptr = self.d_pcie_scratch[buf].as_device_ptr();
                    let y_out = if is_prefill {
                        y_base
                    } else {
                        y_base + (p_off * HY4_D * 4) as u64
                    };
                    self.launch_one_gpu_expert(
                        scratch_ptr,
                        0,
                        dn_off,
                        gu_code,
                        dn_code,
                        mg,
                        p_off,
                        y_out,
                        cfg.swiglu_limit,
                    )?;
                    if is_prefill {
                        self.scatter_add_gpu_expert(mg, p_off)?;
                    } else if self.vcache.n_slots > 0 && d2d_swaps < self.vcache_max_swaps {
                        if let Some(ref vram_buf) = self.d_vram_experts {
                            if let Some(cmd) = self.vcache.try_promote_eid(
                                ml,
                                eid,
                                &mut self.vram_experts,
                                body_bytes,
                                dn_off,
                                gu_code,
                                dn_code,
                            ) {
                                vram_buf.copy_from_dev_async(
                                    cmd.dev_offset,
                                    scratch_ptr,
                                    body_bytes,
                                    &self.stream,
                                )?;
                                self.pending_d2d_promotes.push(cmd);
                                d2d_swaps += 1;
                            }
                        }
                    }
                    self.ev_pcie_done[buf].record(&self.stream)?;
                }
            }
            prof.gpu_moe_us += t_gpu_moe.elapsed().as_micros() as u64;

            let rem_swaps = self.vcache_max_swaps.saturating_sub(d2d_swaps);
            if self.vcache.n_slots > 0 && !is_prefill && rem_swaps > 0 && !self.scratch_layer_misses.is_empty() {
                self.schedule_vcache_decode_promotes(ml, rem_swaps)?;
            }

            // Join CPU miss experts after GPU shared_experts + VRAM experts have been queued
            if let Some(g) = cpu_gen {
                self.moe_pool.wait_layer(g);
                self.weights
                    .arena
                    .release_layer_mmap_pages(ml, &self.scratch_cpu_eids[..n_pairs]);
                prof.cpu_moe_us += t_cpu_start.elapsed().as_micros() as u64;
            }

            let t_up = Instant::now();
            {
                let zcpu_host = unsafe {
                    core::slice::from_raw_parts(self.h_z_cpu.as_ptr() as *const f32, m * HY4_D)
                };
                self.d_z_cpu.upload_async(zcpu_host, &self.stream)?;
            }
            if total_gpu_pairs == 0 {
                self.d_z_out.copy_from_dev_async(
                    0,
                    self.d_z_cpu.as_device_ptr(),
                    m * HY4_D * 4,
                    &self.stream,
                )?;
            } else if is_prefill {
                if has_cpu {
                    let mut n_add = (m * HY4_D) as i32;
                    let (mut pd, mut ps) = (
                        self.d_z_out.as_device_ptr(),
                        self.d_z_cpu.as_device_ptr(),
                    );
                    unsafe {
                        let mut a: [*mut c_void; 3] = [
                            &mut pd as *mut _ as *mut c_void,
                            &mut ps as *mut _ as *mut c_void,
                            &mut n_add as *mut _ as *mut c_void,
                        ];
                        self.kernels.k_add_vec.launch(
                            (((m * HY4_D + 255) / 256) as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut a,
                        )?;
                    }
                }
            } else {
                let pos_of_s = unsafe {
                    core::slice::from_raw_parts_mut(self.h_pos_of.as_mut_ptr() as *mut i32, n_pairs)
                };
                pos_of_s.copy_from_slice(&self.scratch_pos_of[..n_pairs]);
                self.d_pos_of.upload_async(pos_of_s, &self.stream)?;
                let (mut pyp, mut ppo, mut pew, mut pcpu, mut pzout) = (
                    self.d_y_pairs.as_device_ptr(),
                    self.d_pos_of.as_device_ptr(),
                    self.d_ew.as_device_ptr(),
                    self.d_z_cpu.as_device_ptr(),
                    self.d_z_out.as_device_ptr(),
                );
                let (mut m_i, mut tk_i, mut d_i) = (m as i32, HY4_TOPK as i32, HY4_D as i32);
                unsafe {
                    let mut a: [*mut c_void; 8] = [
                        &mut pyp as *mut _ as *mut c_void,
                        &mut ppo as *mut _ as *mut c_void,
                        &mut pew as *mut _ as *mut c_void,
                        &mut pcpu as *mut _ as *mut c_void,
                        &mut pzout as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut tk_i as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_expert_accum.launch(
                        (m as u32, ((HY4_D + 255) / 256) as u32, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }

            let l_routed_up = self.layers[il].routed_up.as_ref().unwrap();
            let l_comb_norm = self.layers[il].combine_norm_ptr;
            let mut sub0 = 0usize;
            while sub0 < m {
                let sub_m = (m - sub0).min(ATTN_SUBCHUNK);
                self.trunk_linear_t(
                    l_routed_up,
                    self.d_z_out.as_device_ptr() + (sub0 * HY4_D * 4) as u64,
                    self.d_f2.as_device_ptr(),
                    sub_m,
                    hi,
                )?;
                self.launch_hc_post_slice(
                    self.d_f2.as_device_ptr(),
                    self.d_f3m.as_device_ptr() + (sub0 * cfg.hidden * 4) as u64,
                    l_comb_norm,
                    sub0,
                    sub_m,
                )?;
                sub0 += sub_m;
            }
            prof.up_post_us += t_up.elapsed().as_micros() as u64;
        }

        if let Some(cs) = capture_set {
            self.decode_graphs.insert(m, cs);
        }

        if self.vcache.n_slots > 0 {
            self.poll_vcache_completions()?;
            self.vcache.advance_step();
            if m >= 16 {
                self.rebalance_vcache_prefill()?;
            }
        }
        prof.vcache_slots = self.vcache.n_slots as u64;
        prof.vcache_promotes_total = self.vcache.promotes_total;

        self.recorded_steps += 1;
        if self.record_profile_path.is_some() && (self.recorded_steps % 200 == 0) {
            let _ = self.flush_expert_profile();
        }

        if step.logit_rows.is_empty() {
            self.stream.synchronize()?;
            self.last_profile = prof;
            self.total_profile.add_assign(&prof);
            return Ok(Vec::new());
        }

        let t_head = Instant::now();
        let n_emit = step.logit_rows.len();
        let full_seq_rows = n_emit == m && step.logit_rows.iter().enumerate().all(|(i, &r)| i == r);

        if full_seq_rows && m <= MAX_LOGIT_ROWS {
            if is_graph_size {
                let need_cap = self
                    .decode_graphs
                    .get(&m)
                    .map(|g| g.head.is_none())
                    .unwrap_or(false);
                if need_cap {
                    self.stream.begin_capture()?;
                    self.launch_head_full(self.d_x.as_device_ptr(), m, hi)?;
                    let hg = self.stream.end_capture_instantiate()?;
                    hg.launch(&self.stream)?;
                    self.decode_graphs.get_mut(&m).unwrap().head = Some(hg);
                } else if let Some(ref hg) = self.decode_graphs[&m].head {
                    hg.launch(&self.stream)?;
                } else {
                    self.launch_head_full(self.d_x.as_device_ptr(), m, hi)?;
                }
            } else {
                self.launch_head_full(self.d_x.as_device_ptr(), m, hi)?;
            }
        } else {
            // Gather ONLY the requested sparse logit rows (e.g. [m - 1] on a prefill chunk)
            let row_bytes = cfg.hc_mult * cfg.hidden * 4;
            for (out_i, &r) in step.logit_rows.iter().enumerate() {
                self.d_x_logits.copy_from_dev_async(
                    out_i * row_bytes,
                    self.d_x.as_device_ptr() + (r * row_bytes) as u64,
                    row_bytes,
                    &self.stream,
                )?;
            }
            self.launch_head_full(self.d_x_logits.as_device_ptr(), n_emit, hi)?;
        }

        if let Some(ref mut dfly) = self.dfly {
            for (out_i, &r) in step.logit_rows.iter().enumerate() {
                let ring = step.seq_states[r].swa_ring_id;
                if ring < dfly.has_hidden.len() {
                    dfly.d_h_slots.copy_from_dev_async(
                        ring * DFLY_HIDDEN * 4,
                        self.d_cur.as_device_ptr() + (out_i * DFLY_HIDDEN * 4) as u64,
                        DFLY_HIDDEN * 4,
                        &self.stream,
                    )?;
                    dfly.has_hidden[ring] = true;
                }
            }
        }

        let logits_s = unsafe {
            core::slice::from_raw_parts_mut(self.h_logits.as_mut_ptr() as *mut f32, n_emit * cfg.vocab)
        };
        self.d_logits.download_at_async(0, logits_s, &self.stream)?;
        self.stream.synchronize()?;
        prof.head_us += t_head.elapsed().as_micros() as u64;

        self.last_profile = prof;
        self.total_profile.add_assign(&prof);
        Ok(logits_s.to_vec())
    }

    /// Convenience helper for sequential token parity (`--gpu` in `ti-hy4-parity`).
    pub fn forward_sequence_parity(
        &mut self,
        tokens: &[i32],
        seq_state: &mut SeqKvState,
        tok_history: &mut Vec<i32>,
    ) -> Result<Vec<f32>, String> {
        let mut last_logits = Vec::new();
        let mut off = 0usize;
        while off < tokens.len() {
            let p0 = tok_history.len();
            let chunk = (tokens.len() - off).min(self.prefill_chunk).max(1);
            let tok_slice = &tokens[off..off + chunk];
            let slots = self.kv_pool.reserve_positions(seq_state, chunk)?;
            let mut positions = Vec::with_capacity(chunk);
            let mut histories_owned = Vec::with_capacity(chunk);
            for i in 0..chunk {
                tok_history.push(tok_slice[i]);
                positions.push((p0 + i) as i32);
                histories_owned.push(tok_history.clone());
            }
            let hist_refs: Vec<&[i32]> = histories_owned.iter().map(|v| v.as_slice()).collect();
            let seq_refs = vec![&*seq_state; chunk];
            let emit_last = [chunk - 1];
            let logit_rows: &[usize] = if off + chunk == tokens.len() {
                &emit_last
            } else {
                &[]
            };
            let step = BatchTokenStep {
                tokens: tok_slice,
                positions: &positions,
                tok_histories: &hist_refs,
                seq_states: &seq_refs,
                phys_slots: &slots,
                logit_rows,
            };
            last_logits = self.step_batch(&step)?;
            off += chunk;
        }
        Ok(last_logits)
    }

    /// Run on-GPU argmax across `[m, vocab]` in `self.d_logits` and download `[m]` token IDs.
    pub fn argmax_gpu(&self, m: usize) -> Result<Vec<i32>, String> {
        if m == 0 || m > MAX_LOGIT_ROWS {
            return Err(format!("argmax_gpu m={m} out of 1..={MAX_LOGIT_ROWS}"));
        }
        let v = self.weights.manifest.config.vocab as i32;
        let (mut pl, mut po, mut v_i, mut m_i) = (
            self.d_logits.as_device_ptr(),
            self.d_argmax.as_device_ptr(),
            v,
            m as i32,
        );
        unsafe {
            let mut a: [*mut c_void; 4] = [
                &mut pl as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
            ];
            self.kernels
                .k_argmax
                .launch((m as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)?;
        }
        let mut out = vec![0i32; m];
        self.d_argmax.download_at_async(0, &mut out, &self.stream)?;
        self.stream.synchronize()?;
        Ok(out)
    }

    /// Snapshot `swa_slots` across all SWA layers before speculative verify writes candidate slots.
    pub fn snapshot_swa_for_spec(&mut self, swa_slots: &[usize]) -> Result<(), String> {
        let Some(ref dfly) = self.dfly else {
            return Ok(());
        };
        let n_swa = self.kv_pool.n_swa_layers;
        let n_slots = swa_slots.len().min(DFLY_KMAX);
        if n_swa == 0 || n_slots == 0 {
            return Ok(());
        }
        let slot_bytes = self.kv_pool.dtype.slot_bytes() as i32;
        {
            let h_s = unsafe {
                core::slice::from_raw_parts_mut(self.h_pos.as_mut_ptr() as *mut i32, n_slots)
            };
            for (i, &s) in swa_slots[..n_slots].iter().enumerate() {
                h_s[i] = s as i32;
            }
            dfly.d_swa_snap_slots.upload_async(h_s, &self.stream)?;
        }
        let (mut pswa, mut pbak, mut psl) = (
            self.d_swa_kv.as_device_ptr(),
            dfly.d_swa_backup.as_device_ptr(),
            dfly.d_swa_snap_slots.as_device_ptr(),
        );
        let (mut nl_i, mut ns_i, mut lstr, mut sb_i) = (
            n_swa as i32,
            n_slots as i32,
            self.swa_layer_stride,
            slot_bytes,
        );
        unsafe {
            let mut a: [*mut c_void; 7] = [
                &mut pswa as *mut _ as *mut c_void,
                &mut pbak as *mut _ as *mut c_void,
                &mut psl as *mut _ as *mut c_void,
                &mut nl_i as *mut _ as *mut c_void,
                &mut ns_i as *mut _ as *mut c_void,
                &mut lstr as *mut _ as *mut c_void,
                &mut sb_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_swa_snapshot.launch(
                (n_swa as u32, n_slots as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )?;
        }
        Ok(())
    }

    /// Snapshot winning `accepted_row` hidden state, truncate KV, and restore rejected SWA slots.
    pub fn finish_spec_verify(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        accepted_row: usize,
        all_swa_slots: &[usize],
        rollback_from: usize,
    ) -> Result<(), String> {
        if let Some(ref mut dfly) = self.dfly {
            let ring = seq.swa_ring_id;
            if ring < dfly.has_hidden.len() {
                dfly.d_h_slots.copy_from_dev_async(
                    ring * DFLY_HIDDEN * 4,
                    self.d_cur.as_device_ptr() + (accepted_row * DFLY_HIDDEN * 4) as u64,
                    DFLY_HIDDEN * 4,
                    &self.stream,
                )?;
                dfly.has_hidden[ring] = true;
            }
            let n_swa = self.kv_pool.n_swa_layers;
            let n_slots = all_swa_slots.len().min(DFLY_KMAX);
            if n_swa > 0 && rollback_from < n_slots {
                let slot_bytes = self.kv_pool.dtype.slot_bytes() as i32;
                let (mut pswa, mut pbak, mut psl) = (
                    self.d_swa_kv.as_device_ptr(),
                    dfly.d_swa_backup.as_device_ptr(),
                    dfly.d_swa_snap_slots.as_device_ptr(),
                );
                let (mut nl_i, mut st_i, mut ns_i, mut lstr, mut sb_i) = (
                    n_swa as i32,
                    rollback_from as i32,
                    n_slots as i32,
                    self.swa_layer_stride,
                    slot_bytes,
                );
                unsafe {
                    let mut a: [*mut c_void; 8] = [
                        &mut pswa as *mut _ as *mut c_void,
                        &mut pbak as *mut _ as *mut c_void,
                        &mut psl as *mut _ as *mut c_void,
                        &mut nl_i as *mut _ as *mut c_void,
                        &mut st_i as *mut _ as *mut c_void,
                        &mut ns_i as *mut _ as *mut c_void,
                        &mut lstr as *mut _ as *mut c_void,
                        &mut sb_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_swa_restore.launch(
                        (n_swa as u32, (n_slots - rollback_from) as u32, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
                self.stream.synchronize()?;
            }
        }
        self.kv_pool.rollback_seq(seq, new_len);
        Ok(())
    }

    /// Generate up to `max_draft` speculative tokens + candidate distributions via DFlash2 (L8).
    pub fn dfly_draft_tokens(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        seq: &SeqKvState,
        max_draft: usize,
        sampling: &SamplingParams,
        rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        let k_req = max_draft.min(self.dfly_max_k).min(DFLY_KMAX);
        let Some(ref dfly) = self.dfly else {
            return Ok(Vec::new());
        };
        if k_req == 0
            || self.layers.len() <= DFLY_TARGET_KV_LAYERS[DFLY_NUM_LAYERS - 1]
            || seq.swa_ring_id >= dfly.has_hidden.len()
            || !dfly.has_hidden[seq.swa_ring_id]
        {
            return Ok(Vec::new());
        }

        let cfg = self.cfg().clone();
        let hi = true;
        let fp16_i = if self.prec.fp16_act { 1i32 } else { 0i32 };
        let kv_q8_i = if self.prec.kv_q8 || self.kv_pool.dtype.is_q8() {
            1i32
        } else {
            0i32
        };
        let sb = self.kv_pool.dtype.slot_bytes();
        let b = k_req + 1;
        let max_blocks = self.kv_pool.max_dsa_blocks.max(1);
        let theta_sparse = cfg.theta_sparse as f32;

        // Upload block tokens [anchor_tok, 120009 x k_req], positions, and target block_table row
        {
            let ids_s = unsafe { core::slice::from_raw_parts_mut(self.h_ids.as_mut_ptr() as *mut i32, b) };
            let pos_s = unsafe { core::slice::from_raw_parts_mut(self.h_pos.as_mut_ptr() as *mut i32, b) };
            ids_s[0] = anchor_tok;
            pos_s[0] = anchor_pos as i32;
            for j in 1..b {
                ids_s[j] = DFLY_MASK_ID;
                pos_s[j] = (anchor_pos + j) as i32;
            }
            self.d_ids.upload_async(ids_s, &self.stream)?;
            self.d_pos.upload_async(pos_s, &self.stream)?;

            let bt_len = seq.block_table.len().min(max_blocks);
            if bt_len > 0 {
                let bt_s = unsafe {
                    core::slice::from_raw_parts_mut(
                        self.h_block_tables.as_mut_ptr() as *mut i32,
                        bt_len,
                    )
                };
                for (bi, &bid) in seq.block_table[..bt_len].iter().enumerate() {
                    bt_s[bi] = bid as i32;
                }
                self.d_block_tables.upload_async(bt_s, &self.stream)?;
            }
        }

        // Embed block [B, 3072] -> d_h
        {
            let (mut pw, mut pids, mut pout) = (
                self.head.embed_ptr,
                self.d_ids.as_device_ptr(),
                dfly.d_h.as_device_ptr(),
            );
            let (mut m_i, mut hid_i) = (b as i32, DFLY_HIDDEN as i32);
            unsafe {
                let mut a: [*mut c_void; 5] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut pids as *mut _ as *mut c_void,
                    &mut pout as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut hid_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_embed_s8k.launch(
                    (b as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }

        // Slot-0 mtp_fusion: H[0] += gate * (eh_proj @ [rmsnorm(H[0], enorm); rmsnorm(h_{a-1}, hnorm)])
        {
            let (mut px, mut pw, mut po) =
                (dfly.d_h.as_device_ptr(), dfly.mtp_enorm_ptr, dfly.d_hcin.as_device_ptr());
            let (mut d_i, mut m_i, mut eps, mut fr) = (DFLY_HIDDEN as i32, 1i32, cfg.rms_eps, fp16_i);
            unsafe {
                let mut a: [*mut c_void; 7] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels.k_rmsnorm.launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)?;
            }
            let (mut ph, mut pnw, mut po2) = (
                dfly.d_h_slots.as_device_ptr() + (seq.swa_ring_id * DFLY_HIDDEN * 4) as u64,
                dfly.mtp_hnorm_ptr,
                dfly.d_hcin.as_device_ptr() + (DFLY_HIDDEN * 4) as u64,
            );
            unsafe {
                let mut a: [*mut c_void; 7] = [
                    &mut ph as *mut _ as *mut c_void,
                    &mut pnw as *mut _ as *mut c_void,
                    &mut po2 as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels.k_rmsnorm.launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)?;
            }
            self.desc_linear_t(
                &dfly.mtp_eh_proj,
                dfly.d_hcin.as_device_ptr(),
                self.d_cur.as_device_ptr(),
                1,
                hi,
            )?;
            let (mut pdst, mut pgate, mut pdel) = (
                dfly.d_h.as_device_ptr(),
                dfly.mtp_gate_ptr,
                self.d_cur.as_device_ptr(),
            );
            let mut d_i = DFLY_HIDDEN as i32;
            unsafe {
                let mut a: [*mut c_void; 4] = [
                    &mut pdst as *mut _ as *mut c_void,
                    &mut pgate as *mut _ as *mut c_void,
                    &mut pdel as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_dfly_mtp_add.launch(
                    (((DFLY_HIDDEN + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }

        // 5 draft layers
        for d in 0..DFLY_NUM_LAYERS {
            let dl = &dfly.layers[d];
            let target_kv_ptr = self.layers[DFLY_TARGET_KV_LAYERS[d]].kv_cache_ptr;
            let draft_kv_ptr = dfly.d_draft_kv.as_device_ptr() + (d * DFLY_BMAX * sb) as u64;

            // input_layernorm
            {
                let (mut px, mut pw, mut po) =
                    (dfly.d_h.as_device_ptr(), dl.input_norm_ptr, self.d_cur.as_device_ptr());
                let (mut d_i, mut m_i, mut eps, mut fr) =
                    (DFLY_HIDDEN as i32, b as i32, cfg.rms_eps, fp16_i);
                unsafe {
                    let mut a: [*mut c_void; 7] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_rmsnorm.launch(
                        (b as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }

            let prep_attn = self.prepare_linear_input(self.d_cur.as_device_ptr(), b, dl.q_a.k, hi)?;
            self.desc_linear_prepared_t(prep_attn, &dl.q_a, self.d_cur.as_device_ptr(), self.d_q_a.as_device_ptr(), b, hi)?;
            self.desc_linear_prepared_t(prep_attn, &dl.linear_gate, self.d_cur.as_device_ptr(), self.d_gate.as_device_ptr(), b, hi)?;
            self.desc_linear_prepared_t(prep_attn, &dl.kv_a, self.d_cur.as_device_ptr(), self.d_kv_a.as_device_ptr(), b, hi)?;
            {
                let (mut px, mut pw, mut po) =
                    (self.d_q_a.as_device_ptr(), dl.q_a_norm_ptr, self.d_qr.as_device_ptr());
                let (mut d_i, mut m_i, mut eps, mut fr) =
                    (DFLY_Q_LORA as i32, b as i32, cfg.rms_eps, fp16_i);
                unsafe {
                    let mut a: [*mut c_void; 7] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_rmsnorm.launch(
                        (b as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            self.desc_linear_t(&dl.q_b, self.d_qr.as_device_ptr(), self.d_q_b.as_device_ptr(), b, hi)?;

            {
                let (mut pkva, mut pnw, mut pc, mut psl, mut ppos) = (
                    self.d_kv_a.as_device_ptr(),
                    dl.kv_a_norm_ptr,
                    draft_kv_ptr,
                    dfly.d_draft_slots.as_device_ptr(),
                    self.d_pos.as_device_ptr(),
                );
                let (mut m_i, mut th, mut eps) = (b as i32, theta_sparse, cfg.rms_eps);
                unsafe {
                    let mut a: [*mut c_void; 8] = [
                        &mut pkva as *mut _ as *mut c_void,
                        &mut pnw as *mut _ as *mut c_void,
                        &mut pc as *mut _ as *mut c_void,
                        &mut psl as *mut _ as *mut c_void,
                        &mut ppos as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut th as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                    ];
                    let f = if kv_q8_i != 0 {
                        &self.kernels.k_kv_write_q8
                    } else {
                        &self.kernels.k_kv_write_f16
                    };
                    f.launch((b as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)?;
                }
            }

            {
                let (mut pqb, mut pkvb, mut ppos, mut pqa) = (
                    self.d_q_b.as_device_ptr(),
                    dl.kv_b.dev_ptr,
                    self.d_pos.as_device_ptr(),
                    self.d_qa.as_device_ptr(),
                );
                let (mut m_i, mut nh_i, mut th, mut fr, mut cid) =
                    (b as i32, DFLY_NH as i32, theta_sparse, fp16_i, dl.kv_b_code);
                unsafe {
                    let mut a: [*mut c_void; 9] = [
                        &mut pqb as *mut _ as *mut c_void,
                        &mut pkvb as *mut _ as *mut c_void,
                        &mut ppos as *mut _ as *mut c_void,
                        &mut pqa as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut th as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                        &mut cid as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_mla_prep_q_sk.launch(
                        (DFLY_NH as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }

            {
                let (mut pqa, mut ptc, mut pdc, mut ps, mut pctx, mut pbt) = (
                    self.d_qa.as_device_ptr(),
                    target_kv_ptr,
                    draft_kv_ptr,
                    dl.sinks_ptr,
                    self.d_ctx.as_device_ptr(),
                    self.d_block_tables.as_device_ptr(),
                );
                let (mut bs_i, mut ap_i, mut kq8_i, mut fr, mut nh_i, mut b_i) = (
                    KV_BLOCK_SIZE as i32,
                    anchor_pos as i32,
                    kv_q8_i,
                    fp16_i,
                    DFLY_NH as i32,
                    b as i32,
                );
                unsafe {
                    let mut a: [*mut c_void; 12] = [
                        &mut pqa as *mut _ as *mut c_void,
                        &mut ptc as *mut _ as *mut c_void,
                        &mut pdc as *mut _ as *mut c_void,
                        &mut ps as *mut _ as *mut c_void,
                        &mut pctx as *mut _ as *mut c_void,
                        &mut pbt as *mut _ as *mut c_void,
                        &mut bs_i as *mut _ as *mut c_void,
                        &mut ap_i as *mut _ as *mut c_void,
                        &mut kq8_i as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut b_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_dfly_paged_attn.launch(
                        (DFLY_NH as u32, b as u32, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }

            {
                let (mut pctx, mut pkvb, mut pgate, mut po) = (
                    self.d_ctx.as_device_ptr(),
                    dl.kv_b.dev_ptr,
                    self.d_gate.as_device_ptr(),
                    self.d_o_buf.as_device_ptr(),
                );
                let (mut nh_i, mut m_i, mut fr, mut cid) =
                    (DFLY_NH as i32, b as i32, fp16_i, dl.kv_b_code);
                unsafe {
                    let mut a: [*mut c_void; 8] = [
                        &mut pctx as *mut _ as *mut c_void,
                        &mut pkvb as *mut _ as *mut c_void,
                        &mut pgate as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                        &mut cid as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_mla_vup_gate_sk.launch(
                        (64, DFLY_NH as u32, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }

            self.desc_linear_t(
                &dl.o_proj,
                self.d_o_buf.as_device_ptr(),
                self.d_o_proj.as_device_ptr(),
                b,
                hi,
            )?;

            {
                let (mut px, mut po, mut pnw) = (
                    dfly.d_h.as_device_ptr(),
                    self.d_o_proj.as_device_ptr(),
                    dl.post_proj_norm_ptr,
                );
                let (mut d_i, mut m_i, mut eps, mut fr) =
                    (DFLY_HIDDEN as i32, b as i32, cfg.rms_eps, fp16_i);
                unsafe {
                    let mut a: [*mut c_void; 7] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut pnw as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_dfly_rms_resid.launch(
                        (b as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }

            // post_attention_layernorm + unclamped dense SwiGLU MLP + residual
            {
                let (mut px, mut pw, mut po) = (
                    dfly.d_h.as_device_ptr(),
                    dl.post_attn_norm_ptr,
                    self.d_cur.as_device_ptr(),
                );
                let (mut d_i, mut m_i, mut eps, mut fr) =
                    (DFLY_HIDDEN as i32, b as i32, cfg.rms_eps, fp16_i);
                unsafe {
                    let mut a: [*mut c_void; 7] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_rmsnorm.launch(
                        (b as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            let prep_mlp = self.prepare_linear_input(self.d_cur.as_device_ptr(), b, dl.mlp_gate.k, hi)?;
            self.desc_linear_prepared_t(prep_mlp, &dl.mlp_gate, self.d_cur.as_device_ptr(), self.d_mlp_g.as_device_ptr(), b, hi)?;
            self.desc_linear_prepared_t(prep_mlp, &dl.mlp_up, self.d_cur.as_device_ptr(), self.d_mlp_u.as_device_ptr(), b, hi)?;
            {
                let mut n_sw = (b * DFLY_MLP_INTER) as i32;
                let (mut pg, mut pu, mut ph) = (
                    self.d_mlp_g.as_device_ptr(),
                    self.d_mlp_u.as_device_ptr(),
                    self.d_mlp_h.as_device_ptr(),
                );
                unsafe {
                    let mut a: [*mut c_void; 4] = [
                        &mut pg as *mut _ as *mut c_void,
                        &mut pu as *mut _ as *mut c_void,
                        &mut ph as *mut _ as *mut c_void,
                        &mut n_sw as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_swiglu_unclamped.launch(
                        (((b * DFLY_MLP_INTER + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            self.desc_linear_t(&dl.mlp_down, self.d_mlp_h.as_device_ptr(), self.d_o_proj.as_device_ptr(), b, hi)?;
            {
                let mut n_add = (b * DFLY_HIDDEN) as i32;
                let (mut pd, mut ps) = (dfly.d_h.as_device_ptr(), self.d_o_proj.as_device_ptr());
                unsafe {
                    let mut a: [*mut c_void; 3] = [
                        &mut pd as *mut _ as *mut c_void,
                        &mut ps as *mut _ as *mut c_void,
                        &mut n_add as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_add_vec.launch(
                        (((b * DFLY_HIDDEN + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
        }

        // final_norm -> dfly.d_hf[B, 3072]
        {
            let (mut px, mut pw, mut po) =
                (dfly.d_h.as_device_ptr(), dfly.final_norm_ptr, dfly.d_hf.as_device_ptr());
            let (mut d_i, mut m_i, mut eps, mut fr) =
                (DFLY_HIDDEN as i32, b as i32, cfg.rms_eps, fp16_i);
            unsafe {
                let mut a: [*mut c_void; 7] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels
                    .k_rmsnorm
                    .launch((b as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)?;
            }
        }

        // L8 candidate shortlist: run batched lm_head ONCE over draft rows d_hf[1..=k_req], then top-N radix shortlist
        let lm_code_opt = if self.head.lm_head.format == WeightFormat::F32 {
            Some(0i32)
        } else {
            weight_fmt_to_sk(self.head.lm_head.format).ok().map(|c| c as i32)
        };
        let cand_n = DFLY_TOPN_CANDS.min(cfg.vocab);
        if lm_code_opt.is_some() && cand_n > 0 {
            let hf_draft_ptr = dfly.d_hf.as_device_ptr() + (DFLY_HIDDEN * 4) as u64;
            self.trunk_linear_t(
                &self.head.lm_head,
                hf_draft_ptr,
                self.d_logits.as_device_ptr(),
                k_req,
                hi,
            )?;
            let (mut plog, mut pcand) = (self.d_logits.as_device_ptr(), dfly.d_cand.as_device_ptr());
            let (mut v_i, mut k_i, mut n_i) = (cfg.vocab as i32, k_req as i32, cand_n as i32);
            unsafe {
                let mut a: [*mut c_void; 5] = [
                    &mut plog as *mut _ as *mut c_void,
                    &mut pcand as *mut _ as *mut c_void,
                    &mut v_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_dfly_topn.launch(
                    (k_req as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }

        // Autoregressive hidden_correction + confidence_head + candidate scoring for j = 1..=k_req
        let mut prev_tok = anchor_tok;
        let mut drafted = Vec::with_capacity(k_req);
        let greedy = sampling.temperature <= 0.0 || sampling.top_k == 1;
        for j in 1..=k_req {
            {
                let ids_s = unsafe {
                    core::slice::from_raw_parts_mut(self.h_ids.as_mut_ptr() as *mut i32, 1)
                };
                ids_s[0] = prev_tok;
                self.d_ids.upload_async(ids_s, &self.stream)?;
            }
            {
                let (mut pw, mut pids, mut pout) = (
                    self.head.embed_ptr,
                    self.d_ids.as_device_ptr(),
                    dfly.d_ec.as_device_ptr(),
                );
                let (mut m_i, mut hid_i) = (1i32, DFLY_HIDDEN as i32);
                unsafe {
                    let mut a: [*mut c_void; 5] = [
                        &mut pw as *mut _ as *mut c_void,
                        &mut pids as *mut _ as *mut c_void,
                        &mut pout as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut hid_i as *mut _ as *mut c_void,
                    ];
                    self.kernels
                        .k_embed_s8k
                        .launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)?;
                }
            }
            let hfj_ptr = dfly.d_hf.as_device_ptr() + (j * DFLY_HIDDEN * 4) as u64;
            {
                let (mut px, mut pw, mut po) =
                    (hfj_ptr, dfly.hc_hidden_norm_ptr, dfly.d_hcin.as_device_ptr());
                let (mut d_i, mut m_i, mut eps, mut fr) =
                    (DFLY_HIDDEN as i32, 1i32, cfg.rms_eps, fp16_i);
                unsafe {
                    let mut a: [*mut c_void; 7] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                    ];
                    self.kernels
                        .k_rmsnorm
                        .launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)?;
                }
                let (mut pe, mut pew, mut po2) = (
                    dfly.d_ec.as_device_ptr(),
                    dfly.hc_embed_norm_ptr,
                    dfly.d_hcin.as_device_ptr() + (DFLY_HIDDEN * 4) as u64,
                );
                unsafe {
                    let mut a: [*mut c_void; 7] = [
                        &mut pe as *mut _ as *mut c_void,
                        &mut pew as *mut _ as *mut c_void,
                        &mut po2 as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                    ];
                    self.kernels
                        .k_rmsnorm
                        .launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)?;
                }
            }
            let prep_hc = self.prepare_linear_input(dfly.d_hcin.as_device_ptr(), 1, dfly.hc_gate.k, hi)?;
            self.desc_linear_prepared_t(prep_hc, &dfly.hc_gate, dfly.d_hcin.as_device_ptr(), self.d_mlp_g.as_device_ptr(), 1, hi)?;
            self.desc_linear_prepared_t(prep_hc, &dfly.hc_up, dfly.d_hcin.as_device_ptr(), self.d_mlp_u.as_device_ptr(), 1, hi)?;
            {
                let mut n_sw = DFLY_HIDDEN as i32;
                let (mut pg, mut pu, mut ph) = (
                    self.d_mlp_g.as_device_ptr(),
                    self.d_mlp_u.as_device_ptr(),
                    self.d_mlp_h.as_device_ptr(),
                );
                unsafe {
                    let mut a: [*mut c_void; 4] = [
                        &mut pg as *mut _ as *mut c_void,
                        &mut pu as *mut _ as *mut c_void,
                        &mut ph as *mut _ as *mut c_void,
                        &mut n_sw as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_swiglu_unclamped.launch(
                        (((DFLY_HIDDEN + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            self.desc_linear_t(&dfly.hc_down, self.d_mlp_h.as_device_ptr(), self.d_o_proj.as_device_ptr(), 1, hi)?;
            dfly.d_hcorr
                .copy_from_dev_async(0, hfj_ptr, DFLY_HIDDEN * 4, &self.stream)?;
            {
                let mut n_add = DFLY_HIDDEN as i32;
                let (mut pd, mut ps) = (dfly.d_hcorr.as_device_ptr(), self.d_o_proj.as_device_ptr());
                unsafe {
                    let mut a: [*mut c_void; 3] = [
                        &mut pd as *mut _ as *mut c_void,
                        &mut ps as *mut _ as *mut c_void,
                        &mut n_add as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_add_vec.launch(
                        (((DFLY_HIDDEN + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }

            if self.dfly_conf_threshold > 0.0 && j > 1 {
                let (mut phc, mut pw, mut pb, mut po) = (
                    dfly.d_hcorr.as_device_ptr(),
                    dfly.conf_w_ptr,
                    dfly.conf_b_ptr,
                    dfly.d_conf.as_device_ptr(),
                );
                let mut d_i = DFLY_HIDDEN as i32;
                unsafe {
                    let mut a: [*mut c_void; 5] = [
                        &mut phc as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut pb as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                    ];
                    self.kernels
                        .k_dfly_conf_score
                        .launch((1, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)?;
                }
                let mut conf_val = 0.0f32;
                dfly.d_conf
                    .download_at_async(0, core::slice::from_mut(&mut conf_val), &self.stream)?;
                self.stream.synchronize()?;
                if conf_val < self.dfly_conf_threshold {
                    break;
                }
            }

            let cand_res = if let Some(lm_code_i) = lm_code_opt.filter(|_| cand_n > 0) {
                let cand_off = (j - 1) * cand_n * 4;
                let (mut pw, mut pcand, mut px, mut pout) = (
                    self.head.lm_head.dev_ptr,
                    dfly.d_cand.as_device_ptr() + cand_off as u64,
                    dfly.d_hcorr.as_device_ptr(),
                    dfly.d_cscore.as_device_ptr(),
                );
                let (mut n_i, mut hid_i, mut cid_i) =
                    (cand_n as i32, DFLY_HIDDEN as i32, lm_code_i);
                unsafe {
                    let mut a: [*mut c_void; 7] = [
                        &mut pw as *mut _ as *mut c_void,
                        &mut pcand as *mut _ as *mut c_void,
                        &mut px as *mut _ as *mut c_void,
                        &mut pout as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut hid_i as *mut _ as *mut c_void,
                        &mut cid_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_dfly_cand_score.launch(
                        (((cand_n + 7) / 8) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
                {
                    let c_ids = unsafe {
                        core::slice::from_raw_parts_mut(dfly.h_cand.as_ptr() as *mut i32, cand_n)
                    };
                    let c_sc = unsafe {
                        core::slice::from_raw_parts_mut(dfly.h_cscore.as_ptr() as *mut f32, cand_n)
                    };
                    dfly.d_cand.download_at_async(cand_off, c_ids, &self.stream)?;
                    dfly.d_cscore.download_at_async(0, c_sc, &self.stream)?;
                    self.stream.synchronize()?;
                    self.dfly_cand_ids[..cand_n].copy_from_slice(c_ids);
                    self.dfly_cand_scores[..cand_n].copy_from_slice(c_sc);
                }
                if greedy {
                    let mut best_i = 0usize;
                    let mut best_s = f32::NEG_INFINITY;
                    for ci in 0..cand_n {
                        if self.dfly_cand_scores[ci] > best_s {
                            best_s = self.dfly_cand_scores[ci];
                            best_i = ci;
                        }
                    }
                    DraftCandidate {
                        token_id: self.dfly_cand_ids[best_i],
                        q_dist: Vec::new(),
                    }
                } else {
                    let probs = compute_target_probs(&self.dfly_cand_scores[..cand_n], sampling);
                    let q_dist: Vec<(i32, f32)> = probs
                        .iter()
                        .map(|&(ci, p)| (self.dfly_cand_ids[ci], p as f32))
                        .collect();
                    let tok = sample_q_dist(&q_dist, rng_state);
                    DraftCandidate { token_id: tok, q_dist }
                }
            } else {
                self.trunk_linear_t(
                    &self.head.lm_head,
                    dfly.d_hcorr.as_device_ptr(),
                    self.d_logits.as_device_ptr(),
                    1,
                    hi,
                )?;
                if greedy {
                    let tok = self.argmax_gpu(1)?[0];
                    DraftCandidate {
                        token_id: tok,
                        q_dist: Vec::new(),
                    }
                } else {
                    let logits_s = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.h_logits.as_mut_ptr() as *mut f32,
                            cfg.vocab,
                        )
                    };
                    self.d_logits.download_at_async(0, logits_s, &self.stream)?;
                    self.stream.synchronize()?;
                    let probs = compute_target_probs(logits_s, sampling);
                    let q_dist: Vec<(i32, f32)> =
                        probs.iter().map(|&(id, p)| (id as i32, p as f32)).collect();
                    let tok = sample_q_dist(&q_dist, rng_state);
                    DraftCandidate { token_id: tok, q_dist }
                }
            };
            prev_tok = cand_res.token_id;
            drafted.push(cand_res);
        }
        Ok(drafted)
    }
}

fn sample_q_dist(q_dist: &[(i32, f32)], rng_state: &mut u64) -> i32 {
    if q_dist.is_empty() {
        return 0;
    }
    let mut x = *rng_state;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng_state = x;
    let u = ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) / ((1u64 << 53) as f64);
    let mut acc = 0.0f64;
    for &(tok, p) in q_dist {
        acc += p as f64;
        if acc >= u {
            return tok;
        }
    }
    q_dist[q_dist.len() - 1].0
}

impl ti_sched::ModelRunner for Hy4GpuRuntime {
    fn on_worker_start(&mut self) -> Result<(), String> {
        self.ctx.set_current()
    }

    fn kv_window(&self) -> usize {
        self.kv_pool.window
    }

    fn take_step_metrics(&mut self) -> ti_sched::RunnerStepMetrics {
        let p = self.last_profile;
        self.last_profile = StepProfile::default();
        ti_sched::RunnerStepMetrics {
            vram_hits: p.vram_hits,
            cpu_misses: p.cpu_misses,
            vcache_slots: p.vcache_slots,
            vcache_promotes_total: p.vcache_promotes_total,
            engram_us: p.engram_us,
            attn_router_us: p.attn_router_us,
            cpu_moe_us: p.cpu_moe_us,
            gpu_moe_us: p.gpu_moe_us,
            up_post_us: p.up_post_us,
            head_us: p.head_us,
        }
    }

    fn flush_profile(&self) {
        let _ = self.flush_expert_profile();
    }

    fn vocab_size(&self) -> usize {
        self.weights.manifest.config.vocab
    }

    fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        let (seq, swa_blocks) = self.kv_pool.allocate_seq(prompt_tokens)?;
        if let Some(ref mut dfly) = self.dfly {
            if seq.swa_ring_id < dfly.has_hidden.len() {
                dfly.has_hidden[seq.swa_ring_id] = false;
            }
        }
        if seq.cached_tokens > 0 && !swa_blocks.is_empty() {
            let win = self.kv_pool.window.max(1);
            let sb = self.kv_pool.dtype.slot_bytes();
            let ring_bytes = win * sb;
            let blk_layer_bytes = KV_BLOCK_SIZE * sb;
            for (b, blob) in &swa_blocks {
                if blob.len() != self.kv_pool.n_swa_layers * blk_layer_bytes {
                    continue;
                }
                let ring_off = ((*b * KV_BLOCK_SIZE) % win) * sb;
                for swa_i in 0..self.kv_pool.n_swa_layers {
                    let dev_off =
                        swa_i * self.swa_layer_stride + seq.swa_ring_id * ring_bytes + ring_off;
                    let src = &blob[swa_i * blk_layer_bytes..(swa_i + 1) * blk_layer_bytes];
                    self.d_swa_kv.upload_at_async(dev_off, src, &self.stream)?;
                }
            }
            self.stream.synchronize()?;
        }
        Ok(seq)
    }

    fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        self.kv_pool.reserve_positions(seq, add_tokens)
    }

    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        let win = self.kv_pool.window.max(1);
        let sb = self.kv_pool.dtype.slot_bytes();
        let ring_bytes = win * sb;
        let blk_layer_bytes = KV_BLOCK_SIZE * sb;
        let missing = self.kv_pool.radix.missing_swa_blocks(full_tokens);
        let mut captured: Vec<(usize, Arc<Vec<u8>>)> = Vec::new();
        for b in missing {
            if b * KV_BLOCK_SIZE + win < seq.seq_len {
                continue;
            }
            let ring_off = ((b * KV_BLOCK_SIZE) % win) * sb;
            let mut blob = vec![0u8; self.kv_pool.n_swa_layers * blk_layer_bytes];
            let mut ok = true;
            for swa_i in 0..self.kv_pool.n_swa_layers {
                let dev_off =
                    swa_i * self.swa_layer_stride + seq.swa_ring_id * ring_bytes + ring_off;
                let dst = &mut blob[swa_i * blk_layer_bytes..(swa_i + 1) * blk_layer_bytes];
                if self
                    .d_swa_kv
                    .download_at_async(dev_off, dst, &self.stream)
                    .is_err()
                {
                    ok = false;
                    break;
                }
            }
            if ok && self.stream.synchronize().is_ok() {
                captured.push((b, Arc::new(blob)));
            }
        }
        self.kv_pool.commit_prefix(seq, full_tokens, &captured);
    }

    fn free_seq(&mut self, seq: SeqKvState) {
        self.kv_pool.free_seq(seq);
    }

    fn draft_tokens(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        seq: &SeqKvState,
        max_draft: usize,
        sampling: &SamplingParams,
        rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        self.dfly_draft_tokens(anchor_tok, anchor_pos, seq, max_draft, sampling, rng_state)
    }

    fn snapshot_swa_for_spec(&mut self, swa_slots: &[usize]) -> Result<(), String> {
        Hy4GpuRuntime::snapshot_swa_for_spec(self, swa_slots)
    }

    fn finish_spec_verify(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        accepted_row: usize,
        all_swa_slots: &[usize],
        rollback_from: usize,
    ) -> Result<(), String> {
        Hy4GpuRuntime::finish_spec_verify(self, seq, new_len, accepted_row, all_swa_slots, rollback_from)
    }

    fn step_batch(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        let batch = BatchTokenStep {
            tokens,
            positions,
            tok_histories,
            seq_states,
            phys_slots,
            logit_rows,
        };
        Hy4GpuRuntime::step_batch(self, &batch)
    }
}

fn sk_code_to_weight_fmt(c: SkCode) -> Result<WeightFormat, String> {
    match c {
        SkCode::S3K => Ok(WeightFormat::S3K),
        SkCode::S4K => Ok(WeightFormat::S4K),
        SkCode::S5K => Ok(WeightFormat::S5K),
        SkCode::S6K => Ok(WeightFormat::S6K),
        SkCode::S8K => Ok(WeightFormat::S8K),
        other => Err(format!("unsupported VRAM expert format {:?}", other)),
    }
}

/// CPU-only helper check keeping `ExpertMeta` cleanly imported.
pub fn _expert_meta_size() -> usize {
    core::mem::size_of::<ExpertMeta>()
}

#[cfg(test)]
mod ptx_tests {
    use super::*;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn audit_ptx_accepts_sm75_and_rejects_sm80_opcodes() {
        assert!(audit_ptx("clean", b".version 7.0\n.target sm_75\nfma.rn.f32 %f0, %f1, %f2, %f3;\n").is_ok());
        for bad in ["m16n8k16", "cp.async", ".bf16"] {
            let src = format!(".version 7.5\n.target sm_80\n// {bad}\n");
            let err = audit_ptx("bad", src.as_bytes()).unwrap_err();
            assert!(err.contains(bad), "unexpected error: {err}");
        }
    }

    #[test]
    fn load_or_compile_ptx_prefers_and_audits_env_dir() {
        let _guard = ENV_LOCK.lock().unwrap();
        let dir = std::env::temp_dir().join(format!("ti_ptx_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let stem = "ti_unit_test_kernel";
        let ptx_path = dir.join(format!("{stem}.ptx"));
        let prev = std::env::var_os("TI_PTX_DIR");

        std::fs::write(&ptx_path, b".version 7.0\n.target sm_75\nret;\n").unwrap();
        std::env::set_var("TI_PTX_DIR", &dir);
        let loaded = load_or_compile_ptx(stem).expect("should load clean precompiled PTX without nvcc");
        assert!(String::from_utf8_lossy(&loaded).contains("sm_75"));

        std::fs::write(&ptx_path, b".version 7.5\ncp.async.ca.shared.global [%r0], [%r1], 16;\n").unwrap();
        let err = load_or_compile_ptx(stem).expect_err("should reject forbidden opcode in precompiled PTX");
        assert!(err.contains("cp.async"));

        match prev {
            Some(v) => std::env::set_var("TI_PTX_DIR", v),
            None => std::env::remove_var("TI_PTX_DIR"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
