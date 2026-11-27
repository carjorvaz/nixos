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
    CublasHandle, CudaBuffer, CudaContext, CudaFunction, CudaGraphExec, CudaModule,
    CudaPinnedBuffer, CudaStream,
};
use ti_engram::{engram_hash, ENGRAM_COLS, ENGRAM_ROW_BYTES};
use ti_format::{Hy4Config, WeightFormat};
use ti_kv::{KvDtype, PagedKvPool, SeqKvState, KV_BLOCK_SIZE};

use crate::attn::AttnPrecision;
use crate::engram_layer::EngramRuntime;
use crate::profile::{
    load_expert_profile, rank_experts_by_profile, save_expert_profile, StepProfile, HY4_MOE_LAYERS,
};
use crate::weights::{weight_fmt_to_sk, Hy4Weights};

pub const MAX_BATCH: usize = 256;
pub const MAX_LOGIT_ROWS: usize = 16;
pub const DEFAULT_PREFILL_CHUNK: usize = 256;
pub const VRAM_HARD_CAP_BYTES: usize = 21usize * 1024 * 1024 * 1024; // 21.0 GiB

#[derive(Clone, Debug)]
pub struct GpuRuntimeOptions {
    pub mmap_experts: bool,
    pub threads: usize,
    pub vram_experts_mib: usize,
    pub max_kv_tokens: usize,
    pub kv_dtype: KvDtype,
    pub max_swa_slots: usize,
    pub use_cuda_graphs: bool,
    pub prefill_chunk: usize,
    pub expert_profile_path: Option<PathBuf>,
    pub record_profile_path: Option<PathBuf>,
}

impl Default for GpuRuntimeOptions {
    fn default() -> Self {
        Self {
            mmap_experts: true,
            threads: 12,
            vram_experts_mib: 0,
            max_kv_tokens: 32768,
            kv_dtype: KvDtype::Q8,
            max_swa_slots: 8,
            use_cuda_graphs: true,
            prefill_chunk: DEFAULT_PREFILL_CHUNK,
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

struct GpuExpertEntry {
    dev_offset: usize,
    dn_off: usize,
    gu_code: SkCode,
    dn_code: SkCode,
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
    let txt = String::from_utf8_lossy(&ptx);
    for forbidden in ["m16n8k16", "cp.async", ".bf16"] {
        if txt.contains(forbidden) {
            return Err(format!("forbidden sm_80+ PTX opcode '{forbidden}' in {stem}"));
        }
    }
    Ok(ptx)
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
    pub has_cublas: bool,
    pub total_vram_bytes: usize,
    pub vram_experts_loaded: usize,
    pub last_profile: StepProfile,
    pub total_profile: StepProfile,

    decode_graphs: HashMap<usize, DecodeGraphSet>,
    cublas: Option<CublasHandle>,
    pub stream: CudaStream,
    kernels: Kernels,

    _d_trunk: CudaBuffer,
    layers: Vec<LayerDevHandles>,
    engram_handles: Vec<Option<EngramDevHandles>>,
    head: HeadDevHandles,
    engram_layer_map: Vec<Option<usize>>,

    _d_dsa_kv: CudaBuffer,
    d_swa_kv: CudaBuffer,
    swa_layer_stride: usize,

    d_vram_experts: Option<CudaBuffer>,
    vram_experts: Vec<Option<GpuExpertEntry>>, // len = 41 * 512

    // L1 reusable FP16 staging (excl. lm_head)
    max_w_f16_elems: usize,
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
    h_logits: CudaPinnedBuffer,

    // Pre-allocated CPU step scratchpads (zero per-layer allocs)
    scratch_cpu_eids: Vec<i32>,
    scratch_pos_of: Vec<i32>,
    scratch_gpu_pairs: Vec<(usize, Vec<usize>)>,
    scratch_eid_slot: [i32; HY4_E],
    scratch_row_ids: [u64; ENGRAM_COLS],

    // L3 real-trace expert histogram
    expert_counts: Vec<u64>,
    record_profile_path: Option<PathBuf>,
    recorded_steps: u64,

    // Keep CudaContext dead last so all CUDA objects destroy before cuCtxDestroy_v2!
    pub ctx: CudaContext,
}

impl Drop for Hy4GpuRuntime {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        let _ = self.flush_expert_profile();
    }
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
        let cublas = CublasHandle::new().ok();
        let has_cublas = cublas.is_some();

        let kdir = cuda_kernels_dir();
        let ptx_sk = compile_and_audit_ptx(&kdir.join("sm75_sk_gemv.cu"))?;
        let ptx_mhc = compile_and_audit_ptx(&kdir.join("sm75_mhc_attn.cu"))?;
        let ptx_ops = compile_and_audit_ptx(&kdir.join("sm75_hy4_ops.cu"))?;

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

        // 3. Allocate L1 FP16 staging + MAX_BATCH=256 scratchpads
        let max_k = 16_384usize;
        let inter0 = layers[0].dense_gate.unwrap().n;
        let max_nh = cfg.heads_swa.max(cfg.heads_sparse);

        let d_w_f16 = ctx.alloc_bytes(max_w_f16_elems * 2)?;
        let d_x_f16 = ctx.alloc_bytes(MAX_BATCH * max_k * 2)?;

        let d_ids = ctx.alloc_bytes(MAX_BATCH * 4)?;
        let d_pos = ctx.alloc_bytes(MAX_BATCH * 4)?;
        let d_phys_dsa = ctx.alloc_bytes(MAX_BATCH * 4)?;
        let d_phys_swa = ctx.alloc_bytes(MAX_BATCH * 4)?;
        let d_block_tables = ctx.alloc_bytes(MAX_BATCH * max_dsa_blocks.max(1) * 4)?;
        let d_swa_rings = ctx.alloc_bytes(MAX_BATCH * 4)?;
        let d_seq_lens = ctx.alloc_bytes(MAX_BATCH * 4)?;

        let d_x = ctx.alloc_bytes(MAX_BATCH * cfg.hc_mult * cfg.hidden * 4)?;
        let d_x_logits = ctx.alloc_bytes(MAX_LOGIT_ROWS * cfg.hc_mult * cfg.hidden * 4)?;
        let d_cur = ctx.alloc_bytes(MAX_BATCH * cfg.hidden * 4)?;
        let d_post = ctx.alloc_bytes(MAX_BATCH * cfg.hc_mult * 4)?;
        let d_q_a = ctx.alloc_bytes(MAX_BATCH * cfg.q_lora * 4)?;
        let d_qr = ctx.alloc_bytes(MAX_BATCH * cfg.q_lora * 4)?;
        let d_q_b = ctx.alloc_bytes(MAX_BATCH * max_nh * 256 * 4)?;
        let d_gate = ctx.alloc_bytes(MAX_BATCH * max_nh * 256 * 4)?;
        let d_kv_a = ctx.alloc_bytes(MAX_BATCH * 576 * 4)?;
        let d_kv_b_f32 = ctx.alloc_bytes(max_nh * 448 * 512 * 4)?;
        let d_qa = ctx.alloc_bytes(MAX_BATCH * max_nh * 576 * 4)?;
        let d_ctx = ctx.alloc_bytes(MAX_BATCH * max_nh * 512 * 4)?;
        let d_o_buf = ctx.alloc_bytes(MAX_BATCH * max_nh * 256 * 4)?;
        let d_o_proj = ctx.alloc_bytes(MAX_BATCH * cfg.hidden * 4)?;

        let d_qs1 = ctx.alloc_bytes(MAX_BATCH * (max_k / 4) * 4)?;
        let d_d1 = ctx.alloc_bytes(MAX_BATCH * (max_k / 64) * 4)?;
        let d_s1 = ctx.alloc_bytes(MAX_BATCH * (max_k / 64) * 4)?;
        let d_qs2 = ctx.alloc_bytes(MAX_BATCH * (max_k / 4) * 4)?;
        let d_d2 = ctx.alloc_bytes(MAX_BATCH * (max_k / 64) * 4)?;
        let d_s2 = ctx.alloc_bytes(MAX_BATCH * (max_k / 64) * 4)?;

        let d_eng_raw = ctx.alloc_bytes(MAX_BATCH * ENGRAM_COLS * ENGRAM_ROW_BYTES)?;
        let d_eng_valid = ctx.alloc_bytes(MAX_BATCH * ENGRAM_COLS)?;
        let d_eng_er = ctx.alloc_bytes(MAX_BATCH * 1536 * 4)?;
        let d_eng_kv = ctx.alloc_bytes(5 * MAX_BATCH * cfg.hidden * 4)?;

        let d_mlp_g = ctx.alloc_bytes(MAX_BATCH * inter0.max(HY4_D) * 4)?;
        let d_mlp_u = ctx.alloc_bytes(MAX_BATCH * inter0.max(HY4_D) * 4)?;
        let d_mlp_h = ctx.alloc_bytes(MAX_BATCH * inter0.max(HY4_D) * 4)?;
        let d_router_logits = ctx.alloc_bytes(MAX_BATCH * HY4_E * 4)?;
        let d_eids = ctx.alloc_bytes(MAX_BATCH * HY4_TOPK * 4)?;
        let d_ew = ctx.alloc_bytes(MAX_BATCH * HY4_TOPK * 4)?;
        let d_z_in = ctx.alloc_bytes(MAX_BATCH * HY4_D * 4)?;
        let d_z_out = ctx.alloc_bytes(MAX_BATCH * HY4_D * 4)?;
        let d_z_cpu = ctx.alloc_bytes(MAX_BATCH * HY4_D * 4)?;
        let d_y_pairs = ctx.alloc_bytes(MAX_BATCH * HY4_TOPK * HY4_D * 4)?;
        let d_pos_of = ctx.alloc_bytes(MAX_BATCH * HY4_TOPK * 4)?;
        let d_f2 = ctx.alloc_bytes(MAX_BATCH * cfg.hidden * 4)?;
        let d_f3m = ctx.alloc_bytes(MAX_BATCH * cfg.hidden * 4)?;
        let d_logits = ctx.alloc_bytes(MAX_LOGIT_ROWS * cfg.vocab * 4)?;
        let d_argmax = ctx.alloc_bytes(MAX_LOGIT_ROWS * 4)?;

        let h_ids = ctx.alloc_pinned_bytes(MAX_BATCH * 4)?;
        let h_pos = ctx.alloc_pinned_bytes(MAX_BATCH * 4)?;
        let h_phys_dsa = ctx.alloc_pinned_bytes(MAX_BATCH * 4)?;
        let h_phys_swa = ctx.alloc_pinned_bytes(MAX_BATCH * 4)?;
        let h_block_tables = ctx.alloc_pinned_bytes(MAX_BATCH * max_dsa_blocks.max(1) * 4)?;
        let h_swa_rings = ctx.alloc_pinned_bytes(MAX_BATCH * 4)?;
        let h_seq_lens = ctx.alloc_pinned_bytes(MAX_BATCH * 4)?;
        let h_eng_raw = ctx.alloc_pinned_bytes(MAX_BATCH * ENGRAM_COLS * ENGRAM_ROW_BYTES)?;
        let h_eng_valid = ctx.alloc_pinned_bytes(MAX_BATCH * ENGRAM_COLS)?;
        let h_eids = ctx.alloc_pinned_bytes(MAX_BATCH * HY4_TOPK * 4)?;
        let h_ew = ctx.alloc_pinned_bytes(MAX_BATCH * HY4_TOPK * 4)?;
        let h_z_in = ctx.alloc_pinned_bytes(MAX_BATCH * HY4_D * 4)?;
        let h_z_cpu = ctx.alloc_pinned_bytes(MAX_BATCH * HY4_D * 4)?;
        let h_pos_of = ctx.alloc_pinned_bytes(MAX_BATCH * HY4_TOPK * 4)?;
        let h_logits = ctx.alloc_pinned_bytes(MAX_LOGIT_ROWS * cfg.vocab * 4)?;

        let scratch_bytes = d_w_f16.bytes()
            + d_x_f16.bytes()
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
            + d_y_pairs.bytes()
            + d_eng_kv.bytes()
            + d_logits.bytes()
            + 64 * 1024 * 1024; // cuBLAS workspace + alignment margin

        let base_vram = d_trunk.bytes() + d_dsa_kv.bytes() + d_swa_kv.bytes() + scratch_bytes;
        if base_vram > VRAM_HARD_CAP_BYTES {
            return Err(format!(
                "base VRAM {:.2} GiB exceeds 21.0 GiB watchdog cap",
                base_vram as f64 / (1024.0 * 1024.0 * 1024.0)
            ));
        }

        // 4. Optional hot VRAM expert pinning strictly bounded under 21.0 GiB (L3 profile or vram_load_order)
        let moe_layers = cfg.n_layers - 1;
        let mut vram_experts: Vec<Option<GpuExpertEntry>> = Vec::with_capacity(moe_layers * HY4_E);
        for _ in 0..(moe_layers * HY4_E) {
            vram_experts.push(None);
        }
        let mut d_vram_experts: Option<CudaBuffer> = None;
        let mut vram_experts_loaded = 0usize;
        let mut expert_vram_bytes = 0usize;

        if opts.vram_experts_mib > 0 {
            let max_headroom = VRAM_HARD_CAP_BYTES.saturating_sub(base_vram + 256 * 1024 * 1024);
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

                let mut selected: Vec<(usize, usize, usize, usize, SkCode, SkCode)> = Vec::new();
                let mut used = 0usize;
                for (ml, eid) in ordered_pairs {
                    if let Some((meta, _)) = weights.arena.expert(ml, eid) {
                        let aligned = (used + 255) & !255;
                        if aligned + meta.body_bytes <= budget {
                            selected.push((ml, eid, aligned, meta.dn_off, meta.gu_code, meta.dn_code));
                            used = aligned + meta.body_bytes;
                        }
                    }
                }

                if used > 0 {
                    let buf = ctx.alloc_bytes(used)?;
                    for (ml, eid, aligned, dn_off, gu_code, dn_code) in selected {
                        if let Some((_, body)) = weights.arena.expert(ml, eid) {
                            buf.upload_at_async(aligned, body, &stream)?;
                            vram_experts[ml * HY4_E + eid] = Some(GpuExpertEntry {
                                dev_offset: aligned,
                                dn_off,
                                gu_code,
                                dn_code,
                            });
                            vram_experts_loaded += 1;
                        }
                    }
                    stream.synchronize()?;
                    expert_vram_bytes = used;
                    d_vram_experts = Some(buf);
                }
            }
        }

        stream.synchronize()?;
        let total_vram_bytes = base_vram + expert_vram_bytes;
        Ok(Self {
            weights,
            engram,
            moe_pool,
            kv_pool,
            prec: AttnPrecision::default(),
            use_cuda_graphs: opts.use_cuda_graphs,
            prefill_chunk: opts.prefill_chunk.clamp(1, MAX_BATCH),
            has_cublas,
            total_vram_bytes,
            vram_experts_loaded,
            last_profile: StepProfile::default(),
            total_profile: StepProfile::default(),
            decode_graphs: HashMap::new(),
            cublas,
            stream,
            kernels,
            _d_trunk: d_trunk,
            layers,
            engram_handles,
            head,
            engram_layer_map,
            _d_dsa_kv: d_dsa_kv,
            d_swa_kv,
            swa_layer_stride,
            d_vram_experts,
            vram_experts,
            max_w_f16_elems,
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
            h_logits,
            scratch_cpu_eids: vec![-1; MAX_BATCH * HY4_TOPK],
            scratch_pos_of: vec![-1; MAX_BATCH * HY4_TOPK],
            scratch_gpu_pairs: Vec::with_capacity(64),
            scratch_eid_slot: [-1; HY4_E],
            scratch_row_ids: [0u64; ENGRAM_COLS],
            expert_counts: vec![0u64; HY4_MOE_LAYERS * HY4_E],
            record_profile_path: opts.record_profile_path,
            recorded_steps: 0,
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
                // 1. Dequant/cast W[N, K] -> d_w_f16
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

                // 2. Cast X[M, K] -> d_x_f16
                {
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
                }

                // 3. Tensor Core FP16xFP16 -> FP32 GEMM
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

        let hi_i = if hi { 1i32 } else { 0i32 };
        let mut m0 = 0usize;
        while m0 < m {
            let mc = (m - m0).min(8);
            let xp = x_dptr + (m0 * k * 4) as u64;
            let yp = y_dptr + (m0 * n * 4) as u64;

            let (mut px, mut pq1, mut pd1, mut ps1, mut pq2, mut pd2, mut ps2) = (
                xp,
                self.d_qs1.as_device_ptr(),
                self.d_d1.as_device_ptr(),
                self.d_s1.as_device_ptr(),
                self.d_qs2.as_device_ptr(),
                self.d_d2.as_device_ptr(),
                self.d_s2.as_device_ptr(),
            );
            let (mut k_i, mut m_i, mut hi_arg) = (k as i32, mc as i32, hi_i);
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

            let mut pw = w_dptr;
            let mut py = yp;
            let mut n_i = n as i32;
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

    fn launch_hc_pre_t(
        &self,
        hc: &HcTriple,
        x_dptr: u64,
        nout: usize,
        m: usize,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let (mut px, mut pfn, mut psc, mut pbs, mut pnw) =
            (x_dptr, hc.fn_ptr, hc.scale_ptr, hc.base_ptr, hc.norm_ptr);
        let (mut pcur, mut ppost) = (self.d_cur.as_device_ptr(), self.d_post.as_device_ptr());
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
                .launch((m as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut args)?;
        }
        Ok(())
    }

    fn launch_hc_post_t(
        &self,
        a_dptr: u64,
        b_dptr_opt: u64,
        norm_ptr: u64,
        m: usize,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let (mut pa, mut pb, mut pnw, mut px, mut ppost) = (
            a_dptr,
            b_dptr_opt,
            norm_ptr,
            self.d_x.as_device_ptr(),
            self.d_post.as_device_ptr(),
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
                .launch((m as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut args)?;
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
        let eh = self.engram_handles[il].as_ref().unwrap();
        let ec = &eh.consts;
        let cfg = self.cfg();
        let (mut pr, mut pl, mut pv, mut pe) = (
            self.d_eng_raw.as_device_ptr(),
            ec.d_lnw.as_device_ptr(),
            self.d_eng_valid.as_device_ptr(),
            self.d_eng_er.as_device_ptr(),
        );
        let mut m_i = m as i32;
        unsafe {
            let mut a: [*mut c_void; 5] = [
                &mut pr as *mut _ as *mut c_void,
                &mut pl as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void,
                &mut pe as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_engram_rows.launch(
                (m as u32, 1, 1),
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
                self.d_eng_kv.as_device_ptr() + (j * m * cfg.hidden * 4) as u64,
                m,
                hi,
            )?;
        }
        self.trunk_linear_t(
            &eh.value_proj,
            self.d_eng_er.as_device_ptr(),
            self.d_eng_kv.as_device_ptr() + (4 * m * cfg.hidden * 4) as u64,
            m,
            hi,
        )?;
        let (mut px, mut pkv, mut pkvb, mut peg, mut ppg, mut phcs) = (
            self.d_x.as_device_ptr(),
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
                (m as u32, 4, 1),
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
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let l = &self.layers[il];

        self.launch_hc_pre_t(&l.attn_hc, self.d_x.as_device_ptr(), 8, m)?;
        self.trunk_linear_t(&l.q_a, self.d_cur.as_device_ptr(), self.d_q_a.as_device_ptr(), m, hi)?;
        {
            let (mut px, mut pw, mut py) = (
                self.d_q_a.as_device_ptr(),
                l.q_a_norm_ptr,
                self.d_qr.as_device_ptr(),
            );
            let (mut d_i, mut m_i, mut eps, mut fr) =
                (cfg.q_lora as i32, m as i32, cfg.rms_eps, fp16_i);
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
                    .launch((m as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)?;
            }
        }
        self.trunk_linear_t(&l.q_b, self.d_qr.as_device_ptr(), self.d_q_b.as_device_ptr(), m, hi)?;
        self.trunk_linear_t(&l.linear_gate, self.d_cur.as_device_ptr(), self.d_gate.as_device_ptr(), m, hi)?;
        self.trunk_linear_t(&l.kv_a, self.d_cur.as_device_ptr(), self.d_kv_a.as_device_ptr(), m, hi)?;

        {
            let (mut pkva, mut pnw, mut pc, mut psl, mut ppos) = (
                self.d_kv_a.as_device_ptr(),
                l.kv_a_norm_ptr,
                l.kv_cache_ptr,
                if l.is_swa {
                    self.d_phys_swa.as_device_ptr()
                } else {
                    self.d_phys_dsa.as_device_ptr()
                },
                self.d_pos.as_device_ptr(),
            );
            let (mut m_i, mut th, mut eps) = (m as i32, l.theta, cfg.rms_eps);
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
                f.launch((m as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)?;
            }
        }

        // L2 optimization: fused S_K MLA when M <= 8 skips 58.7 MB d_kv_b_f32 dequant write+read
        let use_fused_sk = m <= 8;
        if use_fused_sk {
            let (mut pqb, mut pkvb, mut ppos, mut pqa) = (
                self.d_q_b.as_device_ptr(),
                l.kv_b.dev_ptr,
                self.d_pos.as_device_ptr(),
                self.d_qa.as_device_ptr(),
            );
            let (mut m_i, mut nh_i, mut th, mut fr, mut cid) =
                (m as i32, l.nh as i32, l.theta, fp16_i, l.kv_b_code);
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
                    (l.nh as u32, m as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        } else {
            if l.kv_b_code == 0 {
                self.d_kv_b_f32
                    .copy_from_dev_async(0, l.kv_b.dev_ptr, l.kv_b.bytes, &self.stream)?;
            } else {
                let (mut pw, mut po) = (l.kv_b.dev_ptr, self.d_kv_b_f32.as_device_ptr());
                let (mut n_i, mut k_i, mut cid) = (l.kv_b.n as i32, l.kv_b.k as i32, l.kv_b_code);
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
                self.d_pos.as_device_ptr(),
                self.d_qa.as_device_ptr(),
            );
            let (mut m_i, mut nh_i, mut th, mut fr) = (m as i32, l.nh as i32, l.theta, fp16_i);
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
                    (l.nh as u32, m as u32, 1),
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
                if l.is_swa {
                    self.d_swa_rings.as_device_ptr()
                } else {
                    self.d_block_tables.as_device_ptr()
                },
                self.d_seq_lens.as_device_ptr(),
            );
            let (mut mb_i, mut bs_i, mut swa_i, mut win_i, mut kq8_i, mut fr, mut nh_i, mut m_i) = (
                if l.is_swa { 1i32 } else { max_blocks as i32 },
                KV_BLOCK_SIZE as i32,
                if l.is_swa { 1i32 } else { 0i32 },
                cfg.window as i32,
                kv_q8_i,
                fp16_i,
                l.nh as i32,
                m as i32,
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
                    (l.nh as u32, m as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }

        if use_fused_sk {
            let (mut pctx, mut pkvb, mut pgate, mut po) = (
                self.d_ctx.as_device_ptr(),
                l.kv_b.dev_ptr,
                self.d_gate.as_device_ptr(),
                self.d_o_buf.as_device_ptr(),
            );
            let (mut nh_i, mut m_i, mut fr, mut cid) =
                (l.nh as i32, m as i32, fp16_i, l.kv_b_code);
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
                    (l.nh as u32, m as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        } else {
            let (mut pctx, mut pkvb, mut pgate, mut po) = (
                self.d_ctx.as_device_ptr(),
                self.d_kv_b_f32.as_device_ptr(),
                self.d_gate.as_device_ptr(),
                self.d_o_buf.as_device_ptr(),
            );
            let (mut nh_i, mut m_i, mut fr) = (l.nh as i32, m as i32, fp16_i);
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
                    (l.nh as u32, m as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }

        self.trunk_linear_t(&l.o_proj, self.d_o_buf.as_device_ptr(), self.d_o_proj.as_device_ptr(), m, hi)?;
        self.launch_hc_post_t(self.d_o_proj.as_device_ptr(), 0, l.post_proj_norm_ptr, m)?;
        self.launch_hc_pre_t(&l.mlp_hc, self.d_x.as_device_ptr(), 8, m)?;

        if il == 0 {
            let g_t = l.dense_gate.as_ref().unwrap();
            let u_t = l.dense_up.as_ref().unwrap();
            let d_t = l.dense_down.as_ref().unwrap();
            let inter0 = g_t.n;
            self.trunk_linear_t(g_t, self.d_cur.as_device_ptr(), self.d_mlp_g.as_device_ptr(), m, hi)?;
            self.trunk_linear_t(u_t, self.d_cur.as_device_ptr(), self.d_mlp_u.as_device_ptr(), m, hi)?;
            let mut n_sw = (m * inter0) as i32;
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
                    (((m * inter0 + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
            self.trunk_linear_t(d_t, self.d_mlp_h.as_device_ptr(), self.d_f2.as_device_ptr(), m, hi)?;
            self.launch_hc_post_t(self.d_f2.as_device_ptr(), 0, l.dense_post_norm_ptr, m)?;
        } else {
            let rg_t = l.router_gate.as_ref().unwrap();
            let rd_t = l.routed_down.as_ref().unwrap();
            self.trunk_linear_t(rg_t, self.d_cur.as_device_ptr(), self.d_router_logits.as_device_ptr(), m, hi)?;
            {
                let (mut plg, mut pb, mut pidx, mut pw) = (
                    self.d_router_logits.as_device_ptr(),
                    l.router_bias_ptr,
                    self.d_eids.as_device_ptr(),
                    self.d_ew.as_device_ptr(),
                );
                let (mut e_i, mut k_i, mut sc, mut m_i) =
                    (HY4_E as i32, HY4_TOPK as i32, cfg.routed_scale, m as i32);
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
                        (m as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            self.trunk_linear_t(rd_t, self.d_cur.as_device_ptr(), self.d_z_in.as_device_ptr(), m, hi)?;
        }
        Ok(())
    }

    fn launch_layer_part_b_shared(&self, il: usize, m: usize, hi: bool) -> Result<(), String> {
        let l = &self.layers[il];
        let sg = l.sh_gate.as_ref().unwrap();
        let su = l.sh_up.as_ref().unwrap();
        let sd = l.sh_down.as_ref().unwrap();
        self.trunk_linear_t(sg, self.d_cur.as_device_ptr(), self.d_mlp_g.as_device_ptr(), m, hi)?;
        self.trunk_linear_t(su, self.d_cur.as_device_ptr(), self.d_mlp_u.as_device_ptr(), m, hi)?;
        {
            let mut n_sw = (m * HY4_D) as i32;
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
                    (((m * HY4_D + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }
        self.trunk_linear_t(sd, self.d_mlp_h.as_device_ptr(), self.d_f3m.as_device_ptr(), m, hi)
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

    /// Execute one batched forward pass over `m <= MAX_BATCH` tokens across 42 layers on GPU+CPU.
    /// Returns `[logit_rows.len(), vocab]` logits (empty when `logit_rows.is_empty()`).
    pub fn step_batch(&mut self, step: &BatchTokenStep<'_>) -> Result<Vec<f32>, String> {
        let m = step.tokens.len();
        if m == 0 {
            return Ok(Vec::new());
        }
        assert!(m <= MAX_BATCH, "batch size {m} > MAX_BATCH ({MAX_BATCH})");
        assert!(
            step.logit_rows.len() <= MAX_LOGIT_ROWS,
            "logit_rows len {} > MAX_LOGIT_ROWS ({MAX_LOGIT_ROWS})",
            step.logit_rows.len()
        );
        let cfg = self.cfg().clone();
        let hi = true;
        let fp16_i = if self.prec.fp16_act { 1i32 } else { 0i32 };
        let kv_q8_i = if self.prec.kv_q8 || self.kv_pool.dtype.is_q8() {
            1i32
        } else {
            0i32
        };
        let mut prof = StepProfile::default();

        // Upload step metadata using pinned staging buffers
        let max_blocks = self.kv_pool.max_dsa_blocks.max(1);
        {
            let ids_s = unsafe { core::slice::from_raw_parts_mut(self.h_ids.as_mut_ptr() as *mut i32, m) };
            let pos_s = unsafe { core::slice::from_raw_parts_mut(self.h_pos.as_mut_ptr() as *mut i32, m) };
            let pd_s = unsafe { core::slice::from_raw_parts_mut(self.h_phys_dsa.as_mut_ptr() as *mut i32, m) };
            let ps_s = unsafe { core::slice::from_raw_parts_mut(self.h_phys_swa.as_mut_ptr() as *mut i32, m) };
            let sr_s = unsafe { core::slice::from_raw_parts_mut(self.h_swa_rings.as_mut_ptr() as *mut i32, m) };
            let sl_s = unsafe { core::slice::from_raw_parts_mut(self.h_seq_lens.as_mut_ptr() as *mut i32, m) };
            let bt_s = unsafe {
                core::slice::from_raw_parts_mut(self.h_block_tables.as_mut_ptr() as *mut i32, m * max_blocks)
            };
            for i in 0..m {
                ids_s[i] = step.tokens[i];
                pos_s[i] = step.positions[i];
                pd_s[i] = step.phys_slots[i].0 as i32;
                ps_s[i] = step.phys_slots[i].1 as i32;
                sr_s[i] = step.seq_states[i].swa_ring_id as i32;
                sl_s[i] = step.positions[i] + 1;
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

        let ecfg = &self.weights.manifest.engram;
        let has_graph_ready = is_graph_size && self.decode_graphs.contains_key(&m);

        for il in 0..cfg.n_layers {
            // Engram on L1, L11, L21, L31
            if let (Some(ref eng), Some(mo)) = (&self.engram, self.engram_layer_map[il]) {
                let t_eng = Instant::now();
                let raw_dst = self.h_eng_raw.as_mut_slice();
                let val_dst = self.h_eng_valid.as_mut_slice();
                for i in 0..m {
                    let pos = step.positions[i] as usize;
                    engram_hash(
                        ecfg,
                        mo,
                        step.tok_histories[i],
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
                self.d_eng_raw.upload_async(
                    &raw_dst[..m * ENGRAM_COLS * ENGRAM_ROW_BYTES],
                    &self.stream,
                )?;
                self.d_eng_valid
                    .upload_async(&val_dst[..m * ENGRAM_COLS], &self.stream)?;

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
                    self.launch_engram_gpu(il, m, hi)?;
                }
                prof.engram_us += t_eng.elapsed().as_micros() as u64;
            } else if let Some(ref mut cs) = capture_set {
                cs.engram.push(None);
            }

            // Part A: Attention + Router + routed_down (or L0 Dense MLP)
            let t_ar = Instant::now();
            if has_graph_ready {
                self.decode_graphs[&m].part_a[il].launch(&self.stream)?;
            } else if let Some(ref mut cs) = capture_set {
                self.stream.begin_capture()?;
                self.launch_layer_part_a(il, m, max_blocks, hi, fp16_i, kv_q8_i)?;
                let g = self.stream.end_capture_instantiate()?;
                g.launch(&self.stream)?;
                cs.part_a.push(g);
            } else {
                self.launch_layer_part_a(il, m, max_blocks, hi, fp16_i, kv_q8_i)?;
            }

            if il == 0 {
                if let Some(ref mut cs) = capture_set {
                    cs.part_b.push(None);
                }
                prof.attn_router_us += t_ar.elapsed().as_micros() as u64;
                continue;
            }

            // Download (eids, ew, z_in) for CPU miss routing + L3 profiling
            let eids_host = unsafe {
                core::slice::from_raw_parts_mut(self.h_eids.as_mut_ptr() as *mut i32, m * HY4_TOPK)
            };
            let ew_host = unsafe {
                core::slice::from_raw_parts_mut(self.h_ew.as_mut_ptr() as *mut f32, m * HY4_TOPK)
            };
            let zin_host = unsafe {
                core::slice::from_raw_parts_mut(self.h_z_in.as_mut_ptr() as *mut f32, m * HY4_D)
            };
            self.d_eids.download_async(eids_host, &self.stream)?;
            self.d_ew.download_async(ew_host, &self.stream)?;
            self.d_z_in.download_async(zin_host, &self.stream)?;
            self.stream.synchronize()?;
            prof.attn_router_us += t_ar.elapsed().as_micros() as u64;

            let ml = il - 1;
            let n_pairs = m * HY4_TOPK;
            {
                let cpu_eids = &mut self.scratch_cpu_eids[..n_pairs];
                cpu_eids.copy_from_slice(eids_host);
                let pos_of = &mut self.scratch_pos_of[..n_pairs];
                pos_of.fill(-1);
                for v in &mut self.scratch_gpu_pairs {
                    v.1.clear();
                }
                self.scratch_gpu_pairs.clear();
                self.scratch_eid_slot.fill(-1);
            }

            let mut has_cpu = false;
            let record_prof = self.record_profile_path.is_some();
            let base_ml = ml * HY4_E;
            for q in 0..n_pairs {
                let e = eids_host[q] as usize;
                if record_prof && e < HY4_E {
                    self.expert_counts[base_ml + e] += 1;
                }
                if self.vram_experts_loaded > 0 && e < HY4_E && self.vram_experts[base_ml + e].is_some() {
                    self.scratch_cpu_eids[q] = -1;
                    prof.vram_hits += 1;
                    let slot = self.scratch_eid_slot[e];
                    if slot >= 0 {
                        self.scratch_gpu_pairs[slot as usize].1.push(q);
                    } else {
                        let idx = self.scratch_gpu_pairs.len();
                        self.scratch_eid_slot[e] = idx as i32;
                        self.scratch_gpu_pairs.push((e, vec![q]));
                    }
                } else {
                    has_cpu = true;
                    prof.cpu_misses += 1;
                }
            }
            if !self.scratch_gpu_pairs.is_empty() {
                let mut p_cur = 0i32;
                for (_, qs) in &self.scratch_gpu_pairs {
                    for &q in qs {
                        self.scratch_pos_of[q] = p_cur;
                        p_cur += 1;
                    }
                }
            }

            // Overlap: submit ti-cpu MoePool asynchronously BEFORE GPU shared_experts + VRAM experts!
            let zcpu_host = unsafe {
                core::slice::from_raw_parts_mut(self.h_z_cpu.as_mut_ptr() as *mut f32, m * HY4_D)
            };
            let t_cpu_start = Instant::now();
            let cpu_gen = if has_cpu {
                Some(self.moe_pool.submit_layer_async(
                    &self.weights.arena,
                    ml,
                    m,
                    zin_host,
                    &self.scratch_cpu_eids[..n_pairs],
                    ew_host,
                    zcpu_host,
                    hi,
                    2,
                ))
            } else {
                zcpu_host.fill(0.0);
                None
            };

            // Part B: GPU shared_experts (CUDA Graph on decode) + dynamic VRAM-resident experts
            let t_gpu_moe = Instant::now();
            if has_graph_ready {
                self.decode_graphs[&m].part_b[il].as_ref().unwrap().launch(&self.stream)?;
            } else if let Some(ref mut cs) = capture_set {
                self.stream.begin_capture()?;
                self.launch_layer_part_b_shared(il, m, hi)?;
                let g = self.stream.end_capture_instantiate()?;
                g.launch(&self.stream)?;
                cs.part_b.push(Some(g));
            } else {
                self.launch_layer_part_b_shared(il, m, hi)?;
            }

            let n_gp = self.scratch_gpu_pairs.len();
            if n_gp > 0 {
                if let Some(ref vram_buf) = self.d_vram_experts {
                    let base = vram_buf.as_device_ptr();
                    let mut p_off = 0usize;
                    for gi in 0..n_gp {
                        let eid = self.scratch_gpu_pairs[gi].0;
                        let mg = self.scratch_gpu_pairs[gi].1.len();
                        let ge = self.vram_experts[base_ml + eid].as_ref().unwrap();
                        for i in 0..mg {
                            let tok = self.scratch_gpu_pairs[gi].1[i] / HY4_TOPK;
                            self.d_mlp_h.copy_from_dev_async(
                                i * HY4_D * 4,
                                self.d_z_in.as_device_ptr() + (tok * HY4_D * 4) as u64,
                                HY4_D * 4,
                                &self.stream,
                            )?;
                        }
                        let gu_fmt = sk_code_to_weight_fmt(ge.gu_code)?;
                        let dn_fmt = sk_code_to_weight_fmt(ge.dn_code)?;
                        let rbytes_gu = 6 * ge.gu_code.superblock_bytes();
                        let wg_ptr = base + (ge.dev_offset + 3072) as u64;
                        let wu_ptr = wg_ptr + (HY4_D * rbytes_gu) as u64;
                        let wd_ptr = base + (ge.dev_offset + ge.dn_off) as u64;
                        let sq_ptr = base + ge.dev_offset as u64;

                        self.quantize_and_linear_raw(
                            wg_ptr,
                            gu_fmt,
                            HY4_D,
                            HY4_D,
                            self.d_mlp_h.as_device_ptr(),
                            self.d_mlp_g.as_device_ptr(),
                            mg,
                            hi,
                        )?;
                        self.quantize_and_linear_raw(
                            wu_ptr,
                            gu_fmt,
                            HY4_D,
                            HY4_D,
                            self.d_mlp_h.as_device_ptr(),
                            self.d_mlp_u.as_device_ptr(),
                            mg,
                            hi,
                        )?;
                        {
                            let (mut pg, mut pu, mut psq, mut po) = (
                                self.d_mlp_g.as_device_ptr(),
                                self.d_mlp_u.as_device_ptr(),
                                sq_ptr,
                                self.d_mlp_h.as_device_ptr(),
                            );
                            let (mut n_i, mut dm, mut lim) =
                                ((mg * HY4_D) as i32, HY4_D as i32, cfg.swiglu_limit);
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
                            self.d_y_pairs.as_device_ptr() + (p_off * HY4_D * 4) as u64,
                            mg,
                            hi,
                        )?;
                        p_off += mg;
                    }
                }
            }
            prof.gpu_moe_us += t_gpu_moe.elapsed().as_micros() as u64;

            // Join CPU miss experts after GPU shared_experts + VRAM experts have been queued
            if let Some(g) = cpu_gen {
                self.moe_pool.wait_layer(g);
                self.weights
                    .arena
                    .release_layer_mmap_pages(ml, &self.scratch_cpu_eids[..n_pairs]);
                prof.cpu_moe_us += t_cpu_start.elapsed().as_micros() as u64;
            }

            let t_up = Instant::now();
            self.d_z_cpu.upload_async(zcpu_host, &self.stream)?;
            if self.scratch_gpu_pairs.is_empty() {
                self.d_z_out.copy_from_dev_async(
                    0,
                    self.d_z_cpu.as_device_ptr(),
                    m * HY4_D * 4,
                    &self.stream,
                )?;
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
            self.trunk_linear_t(
                l_routed_up,
                self.d_z_out.as_device_ptr(),
                self.d_f2.as_device_ptr(),
                m,
                hi,
            )?;
            self.launch_hc_post_t(
                self.d_f2.as_device_ptr(),
                self.d_f3m.as_device_ptr(),
                l_comb_norm,
                m,
            )?;
            prof.up_post_us += t_up.elapsed().as_micros() as u64;
        }

        if let Some(cs) = capture_set {
            self.decode_graphs.insert(m, cs);
        }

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
            // Gather ONLY the requested sparse logit rows (e.g. [m - 1] on a 256-token prefill chunk)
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
            let win = self.kv_pool.window.max(1);
            let room_in_win = win - (p0 % win);
            let chunk = (tokens.len() - off)
                .min(self.prefill_chunk)
                .min(room_in_win);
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
