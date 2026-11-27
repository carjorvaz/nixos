//! `Hy4GpuRuntime`: Hybrid `sm_75` RTX 2080 Ti + Cascade Lake `ti-cpu` runtime for `Hy4-Flash`.
//!
//! Keeps trunk (`~6.91 GiB`) + paged KV (`ti-kv`) + optional hot VRAM experts (`--vram-experts-mib`)
//! strictly within `tiberius`'s `<= 21.0 GiB` VRAM watchdog cap, overlapping `ti-cpu` `MoePool` misses
//! with GPU `shared_experts` + VRAM-resident experts.

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::process::Command;

use ti_cpu::{ExpertMeta, MoePool, SkCode, HY4_D, HY4_E, HY4_TOPK};
use ti_cuda::{CudaBuffer, CudaContext, CudaFunction, CudaModule, CudaPinnedBuffer, CudaStream};
use ti_engram::{engram_hash, ENGRAM_COLS, ENGRAM_ROW_BYTES};
use ti_format::{Hy4Config, WeightFormat};
use ti_kv::{KvDtype, PagedKvPool, SeqKvState, KV_BLOCK_SIZE};

use crate::attn::AttnPrecision;
use crate::engram_layer::EngramRuntime;
use crate::weights::{weight_fmt_to_sk, Hy4Weights};

pub const MAX_BATCH: usize = 16;
pub const VRAM_HARD_CAP_BYTES: usize = 21usize * 1024 * 1024 * 1024; // 21.0 GiB

#[derive(Clone, Copy, Debug)]
struct TrunkDevTensor {
    dev_offset: usize,
    bytes: usize,
    format: WeightFormat,
    n: usize,
    k: usize,
}

struct EngramGpuConsts {
    d_lnw: CudaBuffer,
    d_kvb: CudaBuffer,
    d_egate: CudaBuffer,
    d_pre_gamma: CudaBuffer,
    d_hcs: CudaBuffer,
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
    pub compute_logits: bool,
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
    k_rmsnorm: CudaFunction,
    k_engram_rows: CudaFunction,
    k_engram_apply: CudaFunction,
    k_kv_write_f16: CudaFunction,
    k_kv_write_q8: CudaFunction,
    k_dequant_sk: CudaFunction,
    k_mla_prep_q: CudaFunction,
    k_mla_paged_attn: CudaFunction,
    k_mla_vup_gate: CudaFunction,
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
        .map_err(|e| format!("failed spawning nvcc: {e}"))?;
    if !status.success() {
        return Err(format!(
            "nvcc -arch=sm_75 -ptx failed on {}: {status}",
            cu_path.display()
        ));
    }
    let bytes = std::fs::read(&out_ptx).map_err(|e| format!("read ptx: {e}"))?;
    let _ = std::fs::remove_file(&out_ptx);
    let txt = String::from_utf8_lossy(&bytes);
    for forbidden in ["m16n8k16", "cp.async", ".bf16"] {
        if txt.contains(forbidden) {
            return Err(format!(
                "forbidden sm_80+ PTX opcode '{forbidden}' found in {}",
                cu_path.display()
            ));
        }
    }
    Ok(bytes)
}

fn cuda_kernels_dir() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir.join("../ti-cuda/kernels")
}

/// Full hybrid GPU+CPU inference runtime for `Hy4-Flash`.
pub struct Hy4GpuRuntime {
    pub weights: Hy4Weights,
    pub engram: Option<EngramRuntime>,
    pub moe_pool: MoePool,
    pub kv_pool: PagedKvPool,
    pub prec: AttnPrecision,
    pub stream: CudaStream,
    kernels: Kernels,

    d_trunk: CudaBuffer,
    trunk_map: HashMap<String, TrunkDevTensor>,
    eng_consts: Vec<EngramGpuConsts>,

    d_dsa_kv: CudaBuffer,
    d_swa_kv: CudaBuffer,
    dsa_layer_idx: Vec<Option<usize>>,
    swa_layer_idx: Vec<Option<usize>>,
    dsa_layer_stride: usize,
    swa_layer_stride: usize,

    d_vram_experts: Option<CudaBuffer>,
    vram_experts: Vec<Option<GpuExpertEntry>>, // len = 41 * 512
    pub total_vram_bytes: usize,
    pub vram_experts_loaded: usize,

    // Pre-allocated scratchpads (zero per-token GPU allocations)
    d_ids: CudaBuffer,
    d_pos: CudaBuffer,
    d_phys_dsa: CudaBuffer,
    d_phys_swa: CudaBuffer,
    d_block_tables: CudaBuffer,
    d_swa_rings: CudaBuffer,
    d_seq_lens: CudaBuffer,

    d_x: CudaBuffer,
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
    // Keep CudaContext dead last so all streams, modules, device buffers, and pinned host buffers
    // drop BEFORE cuCtxDestroy_v2 runs.
    pub ctx: CudaContext,
}

impl Drop for Hy4GpuRuntime {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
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
        let weights = Hy4Weights::open(strata_path, mmap_experts, None, threads)?;
        let engram = match engram_path {
            Some(p) => Some(EngramRuntime::open(p, &weights.sf)?),
            None => None,
        };
        let cfg = weights.cfg().clone();
        let moe_pool = MoePool::new(threads);

        let ctx = CudaContext::new(0)?;
        let info = ctx.device_info(0)?;
        if (info.cc_major, info.cc_minor) != (7, 5) {
            return Err(format!(
                "Hy4GpuRuntime tuned for sm_75, found sm_{}{}",
                info.cc_major, info.cc_minor
            ));
        }
        let stream = ctx.new_stream()?;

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
            k_rmsnorm: mod_ops.function("k_rmsnorm_f32")?,
            k_engram_rows: mod_ops.function("k_engram_rows_f32")?,
            k_engram_apply: mod_ops.function("k_engram_apply_f32")?,
            k_kv_write_f16: mod_ops.function("k_kv_write_paged_f16")?,
            k_kv_write_q8: mod_ops.function("k_kv_write_paged_q8")?,
            k_dequant_sk: mod_ops.function("k_dequant_sk_matrix_f32")?,
            k_mla_prep_q: mod_ops.function("k_mla_prep_q_f32")?,
            k_mla_paged_attn: mod_ops.function("k_mla_paged_attn_f32")?,
            k_mla_vup_gate: mod_ops.function("k_mla_vup_gate_f32")?,
            k_swiglu_unclamped: mod_ops.function("k_swiglu_unclamped_f32")?,
            k_swiglu_clamp_sq: mod_ops.function("k_swiglu_clamp_div_sq_f32")?,
            k_router_topk: mod_ops.function("k_router_topk16_f32")?,
            k_expert_accum: mod_ops.function("k_gpu_expert_accumulate_f32")?,
            k_argmax: mod_ops.function("k_argmax_f32")?,
            _mod_sk: mod_sk,
            _mod_mhc: mod_mhc,
            _mod_ops: mod_ops,
        };

        // 1. Lay out and upload all Hy4 trunk tensors (skipping DFlash2 `model.dfly_layers.*`)
        let mut names: Vec<String> = weights
            .manifest
            .trunk_tensors
            .keys()
            .filter(|n| !n.starts_with("model.dfly_layers."))
            .cloned()
            .collect();
        names.sort();

        let mut trunk_map = HashMap::with_capacity(names.len());
        let mut trunk_cursor = 0usize;
        for name in &names {
            let tt = &weights.manifest.trunk_tensors[name];
            let aligned_off = (trunk_cursor + 255) & !255;
            let bytes = tt.bytes as usize;
            let (n, k) = match tt.shape.len() {
                2 => (tt.shape[0] as usize, tt.shape[1] as usize),
                1 => (tt.shape[0] as usize, 1),
                _ => (bytes / 4, 1),
            };
            trunk_map.insert(
                name.clone(),
                TrunkDevTensor {
                    dev_offset: aligned_off,
                    bytes,
                    format: tt.format,
                    n,
                    k,
                },
            );
            trunk_cursor = aligned_off + bytes;
        }
        let d_trunk = ctx.alloc_bytes(trunk_cursor)?;
        for name in &names {
            let ent = trunk_map[name];
            let (_, slice) = weights.trunk_tensor(name)?;
            d_trunk.upload_at_async(ent.dev_offset, slice, &stream)?;
        }

        // Pre-pack small per-Engram-module constants on GPU
        let mut eng_consts = Vec::new();
        if engram.is_some() {
            for &il in &weights.manifest.engram.layers {
                let p = format!("model.layers.{il}.engram_layer");
                let mut lnw = Vec::with_capacity(ENGRAM_COLS * 96);
                for c in 0..ENGRAM_COLS {
                    lnw.extend_from_slice(
                        &weights.read_f32_vec(&format!("{p}.lookup_per_head_norms.{c}.weight"))?,
                    );
                }
                let mut kvb = Vec::with_capacity(5 * cfg.hidden);
                let mut egate = Vec::with_capacity(4 * cfg.hidden);
                let mut hcs = Vec::with_capacity(4 * cfg.hidden);
                for j in 0..4 {
                    kvb.extend_from_slice(&weights.read_f32_vec(&format!("{p}.key_projs.{j}.bias"))?);
                    let nk = weights.read_f32_vec(&format!("{p}.norm_key.{j}.weight"))?;
                    let nq = weights.read_f32_vec(&format!("{p}.norm_query.{j}.weight"))?;
                    for d in 0..cfg.hidden {
                        egate.push(nk[d] * nq[d]);
                    }
                    hcs.extend_from_slice(
                        &weights.read_f32_vec(&format!("{p}.unified_per_hc_scales.{j}"))?,
                    );
                }
                kvb.extend_from_slice(&weights.read_f32_vec(&format!("{p}.value_proj.bias"))?);
                let pre_gamma = weights.read_f32_vec(&format!("{p}.unified_pre_gamma"))?;

                let d_lnw = ctx.alloc_bytes(lnw.len() * 4)?;
                let d_kvb = ctx.alloc_bytes(kvb.len() * 4)?;
                let d_egate = ctx.alloc_bytes(egate.len() * 4)?;
                let d_pre_gamma = ctx.alloc_bytes(pre_gamma.len() * 4)?;
                let d_hcs = ctx.alloc_bytes(hcs.len() * 4)?;
                d_lnw.upload_async(&lnw, &stream)?;
                d_kvb.upload_async(&kvb, &stream)?;
                d_egate.upload_async(&egate, &stream)?;
                d_pre_gamma.upload_async(&pre_gamma, &stream)?;
                d_hcs.upload_async(&hcs, &stream)?;
                eng_consts.push(EngramGpuConsts {
                    d_lnw,
                    d_kvb,
                    d_egate,
                    d_pre_gamma,
                    d_hcs,
                });
            }
        }

        // 2. Allocate PagedKvPool + GPU KV buffers
        let max_dsa_blocks = (max_kv_tokens + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
        let max_swa_rings = max_swa_slots.max(1);
        let mut kv_pool = PagedKvPool::new(
            cfg.is_swa.clone(),
            cfg.window,
            kv_dtype,
            max_dsa_blocks,
            max_swa_rings,
        );
        kv_pool.set_require_swa_snapshots(true);
        let sb = kv_dtype.slot_bytes();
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

        // 3. Pre-allocate scratchpads
        let max_k = 16_384usize;
        let inter0 = weights
            .trunk_tensor("model.layers.0.mlp.gate_proj.weight")?
            .0
            .shape[0] as usize;
        let max_nh = cfg.heads_swa.max(cfg.heads_sparse);

        let d_ids = ctx.alloc_bytes(MAX_BATCH * 4)?;
        let d_pos = ctx.alloc_bytes(MAX_BATCH * 4)?;
        let d_phys_dsa = ctx.alloc_bytes(MAX_BATCH * 4)?;
        let d_phys_swa = ctx.alloc_bytes(MAX_BATCH * 4)?;
        let d_block_tables = ctx.alloc_bytes(MAX_BATCH * max_dsa_blocks.max(1) * 4)?;
        let d_swa_rings = ctx.alloc_bytes(MAX_BATCH * 4)?;
        let d_seq_lens = ctx.alloc_bytes(MAX_BATCH * 4)?;

        let d_x = ctx.alloc_bytes(MAX_BATCH * cfg.hc_mult * cfg.hidden * 4)?;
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
        let d_logits = ctx.alloc_bytes(MAX_BATCH * cfg.vocab * 4)?;
        let d_argmax = ctx.alloc_bytes(MAX_BATCH * 4)?;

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
        let h_logits = ctx.alloc_pinned_bytes(MAX_BATCH * cfg.vocab * 4)?;

        let base_vram = d_trunk.bytes()
            + d_dsa_kv.bytes()
            + d_swa_kv.bytes()
            + d_x.bytes()
            + d_kv_b_f32.bytes()
            + d_logits.bytes()
            + 64 * 1024 * 1024;
        if base_vram > VRAM_HARD_CAP_BYTES {
            return Err(format!(
                "base VRAM {:.2} GiB exceeds 21.0 GiB watchdog cap",
                base_vram as f64 / (1024.0 * 1024.0 * 1024.0)
            ));
        }

        // 4. Optional hot VRAM expert pinning strictly bounded under 21.0 GiB
        let moe_layers = cfg.n_layers - 1;
        let mut vram_experts: Vec<Option<GpuExpertEntry>> = Vec::with_capacity(moe_layers * HY4_E);
        for _ in 0..(moe_layers * HY4_E) {
            vram_experts.push(None);
        }
        let mut d_vram_experts: Option<CudaBuffer> = None;
        let mut vram_experts_loaded = 0usize;
        let mut expert_vram_bytes = 0usize;

        if vram_experts_mib > 0 {
            let max_headroom = VRAM_HARD_CAP_BYTES.saturating_sub(base_vram + 256 * 1024 * 1024);
            let budget = (vram_experts_mib * 1024 * 1024).min(max_headroom);
            if budget > 8 * 1024 * 1024 {
                let mut selected: Vec<(usize, usize, usize, usize, SkCode, SkCode)> = Vec::new();
                let mut used = 0usize;
                let vorder = weights.sf.vram_load_order();
                if !vorder.is_empty() && vorder.len() == moe_layers * HY4_E {
                    let mut pairs: Vec<(u16, usize, usize)> = vorder
                        .iter()
                        .enumerate()
                        .map(|(i, &ord)| (ord, i / HY4_E, i % HY4_E))
                        .collect();
                    pairs.sort_by_key(|p| p.0);
                    for (_, ml, eid) in pairs {
                        if let Some((meta, _)) = weights.arena.expert(ml, eid) {
                            let aligned = (used + 255) & !255;
                            if aligned + meta.body_bytes <= budget {
                                selected.push((ml, eid, aligned, meta.dn_off, meta.gu_code, meta.dn_code));
                                used = aligned + meta.body_bytes;
                            }
                        }
                    }
                } else {
                    'outer: for eid in 0..HY4_E {
                        for ml in 0..moe_layers {
                            if let Some((meta, _)) = weights.arena.expert(ml, eid) {
                                let aligned = (used + 255) & !255;
                                if aligned + meta.body_bytes > budget {
                                    break 'outer;
                                }
                                selected.push((ml, eid, aligned, meta.dn_off, meta.gu_code, meta.dn_code));
                                used = aligned + meta.body_bytes;
                            }
                        }
                    }
                }

                if used > 0 {
                    let buf = ctx.alloc_bytes(used)?;
                    for (ml, eid, off, dn_off, gu_code, dn_code) in selected {
                        let (_, body) = weights.arena.expert(ml, eid).unwrap();
                        buf.upload_at_async(off, body, &stream)?;
                        vram_experts[ml * HY4_E + eid] = Some(GpuExpertEntry {
                            dev_offset: off,
                            dn_off,
                            gu_code,
                            dn_code,
                        });
                        vram_experts_loaded += 1;
                    }
                    expert_vram_bytes = buf.bytes();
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
            stream,
            kernels,
            d_trunk,
            trunk_map,
            eng_consts,
            d_dsa_kv,
            d_swa_kv,
            dsa_layer_idx,
            swa_layer_idx,
            dsa_layer_stride,
            swa_layer_stride,
            d_vram_experts,
            vram_experts,
            total_vram_bytes,
            vram_experts_loaded,
            d_ids,
            d_pos,
            d_phys_dsa,
            d_phys_swa,
            d_block_tables,
            d_swa_rings,
            d_seq_lens,
            d_x,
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
            ctx,
        })
    }

    pub fn cfg(&self) -> &Hy4Config {
        self.weights.cfg()
    }

    pub fn set_precision(&mut self, prec: AttnPrecision) {
        self.prec = prec;
    }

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
        let mut m0 = 0usize;
        while m0 < m {
            let mc = (m - m0).min(8);
            let xp = x_dptr + (m0 * k * 4) as u64;
            let yp = y_dptr + (m0 * n * 4) as u64;

            if format == WeightFormat::F32 {
                let (mut pw, mut px, mut py) = (w_dptr, xp, yp);
                let (mut n_i, mut k_i, mut m_i) = (n as i32, k as i32, mc as i32);
                let mut args: [*mut c_void; 6] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut px as *mut _ as *mut c_void,
                    &mut py as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.kernels.k_f32_row.launch(
                        (((n + 3) / 4) as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut args,
                    )?;
                }
                m0 += mc;
                continue;
            }

            let mut px = xp;
            let mut pq1 = self.d_qs1.as_device_ptr();
            let mut pd1 = self.d_d1.as_device_ptr();
            let mut ps1 = self.d_s1.as_device_ptr();
            let mut pq2 = self.d_qs2.as_device_ptr();
            let mut pd2 = self.d_d2.as_device_ptr();
            let mut ps2 = self.d_s2.as_device_ptr();
            let (mut k_i, mut m_i, mut hi_i) = (k as i32, mc as i32, if hi { 1i32 } else { 0i32 });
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
                    &mut hi_i as *mut _ as *mut c_void,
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
                        &mut hi_i as *mut _ as *mut c_void,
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
                        &mut hi_i as *mut _ as *mut c_void,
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

    fn trunk_linear(
        &self,
        name: &str,
        x_dptr: u64,
        y_dptr: u64,
        m: usize,
        hi: bool,
    ) -> Result<(), String> {
        let ent = self
            .trunk_map
            .get(name)
            .ok_or_else(|| format!("missing GPU trunk tensor '{name}'"))?;
        self.quantize_and_linear_raw(
            self.d_trunk.as_device_ptr() + ent.dev_offset as u64,
            ent.format,
            ent.n,
            ent.k,
            x_dptr,
            y_dptr,
            m,
            hi,
        )
    }

    fn trunk_ptr(&self, name: &str) -> Result<u64, String> {
        let ent = self
            .trunk_map
            .get(name)
            .ok_or_else(|| format!("missing GPU trunk tensor '{name}'"))?;
        Ok(self.d_trunk.as_device_ptr() + ent.dev_offset as u64)
    }

    fn launch_hc_pre(
        &self,
        fn_name: &str,
        sc_name: &str,
        bs_name: &str,
        nw_name: &str,
        nout: usize,
        m: usize,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let (mut px, mut pfn, mut psc, mut pbs, mut pnw) = (
            self.d_x.as_device_ptr(),
            self.trunk_ptr(fn_name)?,
            self.trunk_ptr(sc_name)?,
            self.trunk_ptr(bs_name)?,
            self.trunk_ptr(nw_name)?,
        );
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

    fn launch_hc_post(
        &self,
        a_dptr: u64,
        b_dptr_opt: u64,
        nw_name: &str,
        m: usize,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let (mut pa, mut pb, mut pnw, mut px, mut ppost) = (
            a_dptr,
            b_dptr_opt,
            self.trunk_ptr(nw_name)?,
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

    /// Execute one batched forward pass over `m <= MAX_BATCH` tokens across 42 layers on GPU+CPU.
    /// Returns `logits [m, vocab]` if `step.compute_logits` is true, else empty `Vec`.
    pub fn step_batch(&mut self, step: &BatchTokenStep<'_>) -> Result<Vec<f32>, String> {
        let m = step.tokens.len();
        if m == 0 {
            return Ok(Vec::new());
        }
        assert!(m <= MAX_BATCH, "batch size {m} > MAX_BATCH ({MAX_BATCH})");
        let cfg = self.cfg().clone();
        let hi = true;
        let fp16_i = if self.prec.fp16_act { 1i32 } else { 0i32 };
        let kv_q8_i = if self.prec.kv_q8 || self.kv_pool.dtype.is_q8() { 1i32 } else { 0i32 };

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

        // Embed -> 4 streams
        {
            let (mut pw, mut pid, mut px) = (
                self.trunk_ptr("model.embed_tokens.weight")?,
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
                    .launch((m as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut args)?;
            }
        }

        let e_layers = self.weights.manifest.engram.layers.clone();
        let ecfg = &self.weights.manifest.engram;

        for il in 0..cfg.n_layers {
            // Engram on L1, L11, L21, L31
            if let Some(ref eng) = self.engram {
                if let Some(mo) = e_layers.iter().position(|&l| l == il as i32) {
                    let raw_dst = self.h_eng_raw.as_mut_slice();
                    let val_dst = self.h_eng_valid.as_mut_slice();
                    let mut row_ids = vec![0u64; ENGRAM_COLS];
                    for i in 0..m {
                        let pos = step.positions[i] as usize;
                        engram_hash(
                            ecfg,
                            mo,
                            step.tok_histories[i],
                            pos,
                            pos + 1,
                            &mut row_ids,
                            &mut val_dst[i * ENGRAM_COLS..(i + 1) * ENGRAM_COLS],
                        );
                        eng.reader.fetch_raw(
                            &row_ids,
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

                    let ec = &self.eng_consts[mo];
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
                    let p_eng = format!("model.layers.{il}.engram_layer");
                    for j in 0..4 {
                        self.trunk_linear(
                            &format!("{p_eng}.key_projs.{j}.weight"),
                            self.d_eng_er.as_device_ptr(),
                            self.d_eng_kv.as_device_ptr() + (j * m * cfg.hidden * 4) as u64,
                            m,
                            hi,
                        )?;
                    }
                    self.trunk_linear(
                        &format!("{p_eng}.value_proj.weight"),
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
                        )?;
                    }
                }
            }

            // Attention
            let l_p = format!("model.layers.{il}");
            let pa = format!("{l_p}.self_attn");
            let is_swa = cfg.is_swa[il];
            let nh = if is_swa { cfg.heads_swa } else { cfg.heads_sparse };
            let theta = (if is_swa { cfg.theta_swa } else { cfg.theta_sparse }) as f32;

            self.launch_hc_pre(
                &format!("{l_p}.hc_attn_layer.hc_pre.hc_fn"),
                &format!("{l_p}.hc_attn_layer.hc_pre.hc_scale"),
                &format!("{l_p}.hc_attn_layer.hc_pre.hc_base"),
                &format!("{l_p}.input_layernorm.weight"),
                8,
                m,
            )?;

            self.trunk_linear(
                &format!("{pa}.q_a_proj.weight"),
                self.d_cur.as_device_ptr(),
                self.d_q_a.as_device_ptr(),
                m,
                hi,
            )?;
            {
                let (mut px, mut pw, mut py) = (
                    self.d_q_a.as_device_ptr(),
                    self.trunk_ptr(&format!("{pa}.q_a_layernorm.weight"))?,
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
            self.trunk_linear(
                &format!("{pa}.q_b_proj.weight"),
                self.d_qr.as_device_ptr(),
                self.d_q_b.as_device_ptr(),
                m,
                hi,
            )?;
            self.trunk_linear(
                &format!("{pa}.linear_gate.weight"),
                self.d_cur.as_device_ptr(),
                self.d_gate.as_device_ptr(),
                m,
                hi,
            )?;
            self.trunk_linear(
                &format!("{pa}.kv_a_proj_with_mqa.weight"),
                self.d_cur.as_device_ptr(),
                self.d_kv_a.as_device_ptr(),
                m,
                hi,
            )?;

            let cache_ptr = if is_swa {
                self.d_swa_kv.as_device_ptr()
                    + (self.swa_layer_idx[il].unwrap() * self.swa_layer_stride) as u64
            } else {
                self.d_dsa_kv.as_device_ptr()
                    + (self.dsa_layer_idx[il].unwrap() * self.dsa_layer_stride) as u64
            };
            {
                let (mut pkva, mut pnw, mut pc, mut psl, mut ppos) = (
                    self.d_kv_a.as_device_ptr(),
                    self.trunk_ptr(&format!("{pa}.kv_a_layernorm.weight"))?,
                    cache_ptr,
                    if is_swa {
                        self.d_phys_swa.as_device_ptr()
                    } else {
                        self.d_phys_dsa.as_device_ptr()
                    },
                    self.d_pos.as_device_ptr(),
                );
                let (mut m_i, mut th, mut eps) = (m as i32, theta, cfg.rms_eps);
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

            // Dequant kv_b_proj into scratch -> prep_q -> paged_attn -> vup_gate -> o_proj
            let kvb_ent = self.trunk_map[&format!("{pa}.kv_b_proj.weight")];
            if kvb_ent.format == WeightFormat::F32 {
                self.d_kv_b_f32.copy_from_dev_async(
                    0,
                    self.d_trunk.as_device_ptr() + kvb_ent.dev_offset as u64,
                    kvb_ent.bytes,
                    &self.stream,
                )?;
            } else {
                let kvb_code = weight_fmt_to_sk(kvb_ent.format)? as i32;
                let (mut pw, mut po) = (
                    self.d_trunk.as_device_ptr() + kvb_ent.dev_offset as u64,
                    self.d_kv_b_f32.as_device_ptr(),
                );
                let (mut n_i, mut k_i, mut cid) = (kvb_ent.n as i32, kvb_ent.k as i32, kvb_code);
                unsafe {
                    let mut a: [*mut c_void; 5] = [
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut cid as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_dequant_sk.launch(
                        (kvb_ent.n as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            {
                let (mut pqb, mut pkvb, mut ppos, mut pqa) = (
                    self.d_q_b.as_device_ptr(),
                    self.d_kv_b_f32.as_device_ptr(),
                    self.d_pos.as_device_ptr(),
                    self.d_qa.as_device_ptr(),
                );
                let (mut m_i, mut nh_i, mut th, mut fr) = (m as i32, nh as i32, theta, fp16_i);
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
                        (nh as u32, m as u32, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            {
                let (mut pqa, mut pc, mut psinks, mut pctx, mut pbt, mut psl) = (
                    self.d_qa.as_device_ptr(),
                    cache_ptr,
                    self.trunk_ptr(&format!("{pa}.learnable_sink_param"))?,
                    self.d_ctx.as_device_ptr(),
                    if is_swa {
                        self.d_swa_rings.as_device_ptr()
                    } else {
                        self.d_block_tables.as_device_ptr()
                    },
                    self.d_seq_lens.as_device_ptr(),
                );
                let (mut mb_i, mut bs_i, mut swa_i, mut win_i) = (
                    if is_swa { 1i32 } else { max_blocks as i32 },
                    KV_BLOCK_SIZE as i32,
                    if is_swa { 1i32 } else { 0i32 },
                    cfg.window as i32,
                );
                let (mut kq8_i, mut fr, mut nh_i, mut m_i) =
                    (kv_q8_i, fp16_i, nh as i32, m as i32);
                unsafe {
                    let mut a: [*mut c_void; 14] = [
                        &mut pqa as *mut _ as *mut c_void,
                        &mut pc as *mut _ as *mut c_void,
                        &mut psinks as *mut _ as *mut c_void,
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
                        (nh as u32, m as u32, 1),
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
                    self.d_kv_b_f32.as_device_ptr(),
                    self.d_gate.as_device_ptr(),
                    self.d_o_buf.as_device_ptr(),
                );
                let (mut nh_i, mut m_i, mut fr) = (nh as i32, m as i32, fp16_i);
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
                        (nh as u32, m as u32, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            self.trunk_linear(
                &format!("{pa}.o_proj.weight"),
                self.d_o_buf.as_device_ptr(),
                self.d_o_proj.as_device_ptr(),
                m,
                hi,
            )?;
            self.launch_hc_post(
                self.d_o_proj.as_device_ptr(),
                0,
                &format!("{pa}.post_proj_norm.weight"),
                m,
            )?;

            // MLP (L0 dense vs L1..41 LatentMoE)
            let pm = format!("{l_p}.mlp");
            self.launch_hc_pre(
                &format!("{l_p}.hc_mlp_layer.hc_pre.hc_fn"),
                &format!("{l_p}.hc_mlp_layer.hc_pre.hc_scale"),
                &format!("{l_p}.hc_mlp_layer.hc_pre.hc_base"),
                &format!("{l_p}.post_attention_layernorm.weight"),
                8,
                m,
            )?;

            if il == 0 {
                let inter0 = self.trunk_map[&format!("{pm}.gate_proj.weight")].n;
                self.trunk_linear(
                    &format!("{pm}.gate_proj.weight"),
                    self.d_cur.as_device_ptr(),
                    self.d_mlp_g.as_device_ptr(),
                    m,
                    hi,
                )?;
                self.trunk_linear(
                    &format!("{pm}.up_proj.weight"),
                    self.d_cur.as_device_ptr(),
                    self.d_mlp_u.as_device_ptr(),
                    m,
                    hi,
                )?;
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
                self.trunk_linear(
                    &format!("{pm}.down_proj.weight"),
                    self.d_mlp_h.as_device_ptr(),
                    self.d_f2.as_device_ptr(),
                    m,
                    hi,
                )?;
                self.launch_hc_post(
                    self.d_f2.as_device_ptr(),
                    0,
                    &format!("{pm}.post_fc2_norm.weight"),
                    m,
                )?;
            } else {
                // Router + routed_expert_down_proj
                self.trunk_linear(
                    &format!("{pm}.gate.weight"),
                    self.d_cur.as_device_ptr(),
                    self.d_router_logits.as_device_ptr(),
                    m,
                    hi,
                )?;
                {
                    let (mut plg, mut pb, mut pidx, mut pw) = (
                        self.d_router_logits.as_device_ptr(),
                        self.trunk_ptr(&format!("{pm}.gate.e_score_correction_bias"))?,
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
                self.trunk_linear(
                    &format!("{pm}.routed_expert_down_proj.weight"),
                    self.d_cur.as_device_ptr(),
                    self.d_z_in.as_device_ptr(),
                    m,
                    hi,
                )?;

                // Download (eids, ew, z_in) for CPU miss routing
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

                let ml = il - 1;
                let mut cpu_eids = eids_host.to_vec();
                let mut gpu_pairs: Vec<(usize, Vec<usize>)> = Vec::new();
                let mut pos_of = vec![-1i32; m * HY4_TOPK];
                let mut has_cpu = false;
                if self.vram_experts_loaded > 0 {
                    let mut by_eid: HashMap<usize, usize> = HashMap::new();
                    for q in 0..(m * HY4_TOPK) {
                        let e = eids_host[q] as usize;
                        if self.vram_experts[ml * HY4_E + e].is_some() {
                            cpu_eids[q] = -1;
                            let idx = match by_eid.get(&e) {
                                Some(&i) => i,
                                None => {
                                    let i = gpu_pairs.len();
                                    by_eid.insert(e, i);
                                    gpu_pairs.push((e, Vec::new()));
                                    i
                                }
                            };
                            gpu_pairs[idx].1.push(q);
                        } else {
                            has_cpu = true;
                        }
                    }
                    let mut p_cur = 0i32;
                    for &(_, ref qs) in &gpu_pairs {
                        for &q in qs {
                            pos_of[q] = p_cur;
                            p_cur += 1;
                        }
                    }
                } else {
                    has_cpu = true;
                }

                // Launch shared_experts on GPU while ti-cpu MoePool computes CPU-resident misses in parallel!
                let zcpu_host = unsafe {
                    core::slice::from_raw_parts_mut(self.h_z_cpu.as_mut_ptr() as *mut f32, m * HY4_D)
                };
                let arena = &self.weights.arena;
                let pool = &self.moe_pool;
                std::thread::scope(|s| -> Result<(), String> {
                    let cpu_handle = if has_cpu {
                        Some(s.spawn(|| {
                            pool.forward_layer(
                                arena,
                                ml,
                                m,
                                zin_host,
                                &cpu_eids,
                                ew_host,
                                zcpu_host,
                                hi,
                                2,
                            );
                            arena.release_layer_mmap_pages(ml, &cpu_eids);
                        }))
                    } else {
                        zcpu_host.fill(0.0);
                        None
                    };

                    // GPU runs shared_experts + any VRAM-pinned experts concurrently
                    self.trunk_linear(
                        &format!("{pm}.shared_experts.gate_proj.weight"),
                        self.d_cur.as_device_ptr(),
                        self.d_mlp_g.as_device_ptr(),
                        m,
                        hi,
                    )?;
                    self.trunk_linear(
                        &format!("{pm}.shared_experts.up_proj.weight"),
                        self.d_cur.as_device_ptr(),
                        self.d_mlp_u.as_device_ptr(),
                        m,
                        hi,
                    )?;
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
                    self.trunk_linear(
                        &format!("{pm}.shared_experts.down_proj.weight"),
                        self.d_mlp_h.as_device_ptr(),
                        self.d_f3m.as_device_ptr(),
                        m,
                        hi,
                    )?;

                    if let Some(ref vram_buf) = self.d_vram_experts {
                        let base = vram_buf.as_device_ptr();
                        let mut p_off = 0usize;
                        for (eid, qs) in &gpu_pairs {
                            let ge = self.vram_experts[ml * HY4_E + *eid].as_ref().unwrap();
                            let mg = qs.len();
                            // Gather mg activation rows into d_mlp_h [mg, 1536] via D2D copies
                            for (i, &q) in qs.iter().enumerate() {
                                let tok = q / HY4_TOPK;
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

                    if let Some(h) = cpu_handle {
                        h.join().map_err(|_| "MoePool worker thread panicked".to_string())?;
                    }
                    Ok(())
                })?;

                self.d_z_cpu.upload_async(zcpu_host, &self.stream)?;
                if gpu_pairs.is_empty() {
                    self.d_z_out.copy_from_dev_async(
                        0,
                        self.d_z_cpu.as_device_ptr(),
                        m * HY4_D * 4,
                        &self.stream,
                    )?;
                } else {
                    let pos_of_s = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.h_pos_of.as_mut_ptr() as *mut i32,
                            m * HY4_TOPK,
                        )
                    };
                    pos_of_s.copy_from_slice(&pos_of);
                    self.d_pos_of.upload_async(pos_of_s, &self.stream)?;
                    let (mut pyp, mut ppo, mut pew, mut pcpu, mut pzout) = (
                        self.d_y_pairs.as_device_ptr(),
                        self.d_pos_of.as_device_ptr(),
                        self.d_ew.as_device_ptr(),
                        self.d_z_cpu.as_device_ptr(),
                        self.d_z_out.as_device_ptr(),
                    );
                    let (mut m_i, mut tk_i, mut d_i) =
                        (m as i32, HY4_TOPK as i32, HY4_D as i32);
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

                self.trunk_linear(
                    &format!("{pm}.routed_expert_up_proj.weight"),
                    self.d_z_out.as_device_ptr(),
                    self.d_f2.as_device_ptr(),
                    m,
                    hi,
                )?;
                self.launch_hc_post(
                    self.d_f2.as_device_ptr(),
                    self.d_f3m.as_device_ptr(),
                    &format!("{pm}.combine_output_norm.weight"),
                    m,
                )?;
            }
        }

        if !step.compute_logits {
            self.stream.synchronize()?;
            return Ok(Vec::new());
        }

        self.launch_hc_pre(
            "model.hc_head.hc_head_fn",
            "model.hc_head.hc_head_scale",
            "model.hc_head.hc_head_base",
            "model.norm.weight",
            4,
            m,
        )?;
        self.trunk_linear(
            "lm_head.weight",
            self.d_cur.as_device_ptr(),
            self.d_logits.as_device_ptr(),
            m,
            hi,
        )?;

        let logits_s = unsafe {
            core::slice::from_raw_parts_mut(self.h_logits.as_mut_ptr() as *mut f32, m * cfg.vocab)
        };
        self.d_logits.download_async(logits_s, &self.stream)?;
        self.stream.synchronize()?;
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
            let chunk = (tokens.len() - off).min(MAX_BATCH).min(room_in_win);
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
            let step = BatchTokenStep {
                tokens: tok_slice,
                positions: &positions,
                tok_histories: &hist_refs,
                seq_states: &seq_refs,
                phys_slots: &slots,
                compute_logits: off + chunk == tokens.len(),
            };
            last_logits = self.step_batch(&step)?;
            off += chunk;
        }
        Ok(last_logits)
    }

    /// Run on-GPU argmax across `[m, vocab]` in `self.d_logits` and download `[m]` token IDs.
    pub fn argmax_gpu(&self, m: usize) -> Result<Vec<i32>, String> {
        if m == 0 || m > MAX_BATCH {
            return Err(format!("argmax_gpu m={m} out of 1..={MAX_BATCH}"));
        }
        let v = self.weights.manifest.config.vocab as i32;
        let (mut pl, mut po, mut v_i) = (
            self.d_logits.as_device_ptr(),
            self.d_argmax.as_device_ptr(),
            v,
        );
        unsafe {
            let mut a: [*mut c_void; 3] = [
                &mut pl as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
            ];
            self.kernels
                .k_argmax
                .launch((m as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)?;
        }
        let mut out = vec![0i32; m];
        self.d_argmax.download_async(&mut out, &self.stream)?;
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
        let mut captured: Vec<(usize, std::sync::Arc<Vec<u8>>)> = Vec::new();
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
                captured.push((b, std::sync::Arc::new(blob)));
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
        compute_logits: bool,
    ) -> Result<Vec<f32>, String> {
        let batch = BatchTokenStep {
            tokens,
            positions,
            tok_histories,
            seq_states,
            phys_slots,
            compute_logits,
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

/// CPU-only unused helper check: ensure `ExpertMeta` stays imported without warnings.
pub fn _expert_meta_size() -> usize {
    core::mem::size_of::<ExpertMeta>()
}
