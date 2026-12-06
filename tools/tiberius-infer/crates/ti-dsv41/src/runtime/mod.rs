mod cuda_graphs;
mod decode;
mod init;
mod prefill;
mod spec;
pub mod telemetry;

pub use decode::choose_prefill_pcie_take;
pub use telemetry::{
    Dsv41PhaseTelemetry, RuntimeStats, DDR4_ROOFLINE_BPS, GDDR6_ROOFLINE_BPS,
    OPTANE_DAX_ROOFLINE_BPS, PCIE_ROOFLINE_BPS,
};

use std::path::PathBuf;

use ti_cuda::{
    CublasHandle, CudaBuffer, CudaContext, CudaEvent, CudaFunction, CudaModule, CudaPinnedBuffer,
    CudaStream,
};
use ti_format::gguf::{GgmlType, GgufModel};

use crate::config::{Dsv41Config, Dsv41RuntimeConfig};
use crate::cpu_iq::Dsv41CpuPool;
use crate::kv::Dsv41KvCache;
use crate::moe::CpuMoeExperts;
use crate::vcache::{Dsv41Vcache, VramExpertLoc};

use cuda_graphs::DecodeGraphs;
use telemetry::GpuBreakdown;

const FP16_STAGE_BYTES: usize = 80 * 1024 * 1024;
const DEFAULT_MAX_CHUNK: usize = 4096;
const ATTN_SUBCHUNK: usize = 256;
const GPU_MOE_MAX_M: usize = 512;
const BLOCK_Q8_1_BYTES: usize = 40;
const MAX_GROUPED_MOE_DESCS: usize = 64;
const MAX_GROUPED_MOE_SLOTS: usize = 48;

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct MoeGroupDesc {
    gate_ptr: u64,
    up_ptr: u64,
    down_ptr: u64,
    m_cnt: i32,
    mid_base: i32,
    tok_ids: [i32; 4],
    weights: [f32; 4],
}
const _: () = assert!(core::mem::size_of::<MoeGroupDesc>() == 64);

#[derive(Clone, Copy)]
struct DevWeight {
    buf_idx: usize,
    ty: GgmlType,
    n_out: usize,
    k_in: usize,
    is_q8_0_soa: bool,
}

struct TrunkLayer {
    attn_norm: DevWeight,
    attn_sinks: DevWeight,
    wq_a: DevWeight,
    attn_q_a_norm: DevWeight,
    wq_b: DevWeight,
    wkv: DevWeight,
    attn_kv_a_norm: DevWeight,
    wo_a: DevWeight,
    wo_b: DevWeight,
    hc_attn_fn: DevWeight,
    hc_attn_base: DevWeight,
    hc_attn_scale: DevWeight,
    hc_ffn_fn: DevWeight,
    hc_ffn_base: DevWeight,
    hc_ffn_scale: DevWeight,
    ffn_norm: DevWeight,
    ffn_gate_inp: DevWeight,
    exp_probs_b: DevWeight,
    ffn_gate_shexp: DevWeight,
    ffn_up_shexp: DevWeight,
    ffn_down_shexp: DevWeight,

    attn_comp_wkv: Option<DevWeight>,
    attn_comp_wgate: Option<DevWeight>,
    attn_comp_norm: Option<DevWeight>,
    indexer_attn_k: Option<DevWeight>,
    indexer_k_norm: Option<DevWeight>,
    indexer_attn_q_b: Option<DevWeight>,
    indexer_proj: Option<DevWeight>,

    engram_kv: Option<DevWeight>,
    engram_gate: Option<DevWeight>,
}

struct Kernels {
    quantize_q8_1: CudaFunction,
    hc_pre_rms_norm_q8_1: CudaFunction,
    rms_norm_q8_1: CudaFunction,
    rope_dsv41_to_q8_1: CudaFunction,
    rope_q_kv_write_raw_f16: CudaFunction,
    dsv41_attn_mqa_f16: CudaFunction,
    dsv41_attn_split_reduce: CudaFunction,
    gemv_q5_k_q8_1: CudaFunction,
    gemv_q5_k_q8_1_mt_2rows: CudaFunction,
    gemv_q5_k_q8_1_splitk: CudaFunction,
    gemv_q5_k_q8_1_m1_2rows: CudaFunction,
    gemv_q5_k_q8_1_m1_2rows_halfk: CudaFunction,
    gemv_q5_k_q8_1_m1_splitk: CudaFunction,
    q5_k_gate_up_swiglu_m1: CudaFunction,
    q5_k_gate_up_swiglu_q8_mt: CudaFunction,
    grouped_gemv_q5_k_q8_1: CudaFunction,
    grouped_gemv_q5_k_q8_1_mt_2rows: CudaFunction,
    grouped_gemv_q5_k_q8_1_m1: CudaFunction,
    gemv_q8_0_q8_1: CudaFunction,
    gemv_q8_0_q8_1_splitk: CudaFunction,
    gemv_q8_0_q8_1_m1: CudaFunction,
    gemv_q8_0_q8_1_m1_2rows: CudaFunction,
    gemv_q8_0_q8_1_m1_splitk: CudaFunction,
    gemv_iq2_xxs_q8_1: CudaFunction,
    gemv_iq2_xs_q8_1: CudaFunction,
    gemv_iq2_s_q8_1: CudaFunction,
    gemv_iq3_xxs_q8_1: CudaFunction,
    gemv_iq1_m_q8_1: CudaFunction,
    moe6_iq2_xxs_gate_up_swiglu: CudaFunction,
    moe6_iq2_xxs_down_add: CudaFunction,
    moe6_iq2_xs_gate_up_swiglu: CudaFunction,
    moe6_iq2_xs_down_add: CudaFunction,
    moe6_iq2_s_gate_up_swiglu: CudaFunction,
    moe6_iq2_s_down_add: CudaFunction,
    moe6_iq3_xxs_gate_up_swiglu: CudaFunction,
    moe6_iq3_xxs_down_add: CudaFunction,
    moe6_iq1_m_gate_up_swiglu: CudaFunction,
    moe6_iq1_m_down_add: CudaFunction,
    moe6_iq1_m_gate_up_swiglu_q8: CudaFunction,
    moe6_iq1_m_down_add_p4: CudaFunction,
    moe6_reduce_add: CudaFunction,
    moe_grouped_iq1_m_gate_up_swiglu_q8: CudaFunction,
    moe_grouped_iq1_m_down_scatter_add: CudaFunction,
    moe_grouped_iq2_xxs_gate_up_swiglu_q8: CudaFunction,
    moe_grouped_iq2_xxs_down_scatter_add: CudaFunction,
    moe_grouped_iq2_xs_gate_up_swiglu_q8: CudaFunction,
    moe_grouped_iq2_xs_down_scatter_add: CudaFunction,
    moe_grouped_iq2_s_gate_up_swiglu_q8: CudaFunction,
    moe_grouped_iq2_s_down_scatter_add: CudaFunction,
    moe_grouped_iq3_xxs_gate_up_swiglu_q8: CudaFunction,
    moe_grouped_iq3_xxs_down_scatter_add: CudaFunction,
    dequant_iq2_xxs_f16: CudaFunction,
    dequant_iq2_xs_f16: CudaFunction,
    dequant_iq2_s_f16: CudaFunction,
    dequant_iq3_xxs_f16: CudaFunction,
    dequant_iq1_m_f16: CudaFunction,
    gather_rows_f32: CudaFunction,
    gather_rows_f16: CudaFunction,
    weighted_add_rows: CudaFunction,

    gemv_q5_k_f32: CudaFunction,
    grouped_gemv_q5_k_f32: CudaFunction,
    dequant_q5_k_f16: CudaFunction,
    gemv_q8_0_f32: CudaFunction,
    dequant_q8_0_f16: CudaFunction,
    gemv_bf16_f32: CudaFunction,
    gemv_bf16_f32_vec: CudaFunction,
    gemv_bf16_f32_m1_vec: CudaFunction,
    dequant_bf16_f16: CudaFunction,
    gemv_f32_f32: CudaFunction,
    gemv_f32_f32_splitk4_rmsnorm: CudaFunction,
    reduce_splitk_rmsnorm_f32: CudaFunction,
    reduce_splitk_rmsnorm_hc_mix_m1: CudaFunction,
    gemv_f32_f32_splitk_rmsnorm_mt: CudaFunction,
    reduce_splitk_rmsnorm_hc_mix_mt: CudaFunction,
    gemv_f32_f32_batched: CudaFunction,
    f32_to_f16: CudaFunction,
    rms_norm_f32: CudaFunction,
    rope_dsv41: CudaFunction,
    rope_dsv41_to_f16: CudaFunction,
    hc_init: CudaFunction,
    hc_take0: CudaFunction,
    hc_mix_sinkhorn: CudaFunction,
    hc_pre: CudaFunction,
    hc_post: CudaFunction,
    hc_post_inplace: CudaFunction,
    engram_apply: CudaFunction,
    swiglu_clamp: CudaFunction,
    swiglu_clamp_f16: CudaFunction,
    add_inplace: CudaFunction,
    scale_inplace: CudaFunction,
    moe_route: CudaFunction,
    moe_route_fast: CudaFunction,
    kv_write_raw_f16: CudaFunction,
    compress_r2_finish: CudaFunction,
    pack_comp_cache_f16: CudaFunction,
    fill_neg_inf: CudaFunction,
    indexer_reduce_relu_w: CudaFunction,
    lightning_indexer_score: CudaFunction,
    lightning_indexer_score_cand: CudaFunction,
    lightning_indexer_score_fast: CudaFunction,
    lightning_indexer_score_cand_fast: CudaFunction,
    cand_pool_topk: CudaFunction,
    indexer_topk_sort: CudaFunction,
    gather_attn_kv_f16: CudaFunction,
    attn_softmax_sinks_f16: CudaFunction,
    gather_raw_span_f16: CudaFunction,
    attn_softmax_sinks_swa_f16: CudaFunction,
    dsv41_attn_f16: CudaFunction,

    dequant_q8_0_soa_f16: CudaFunction,
    gemv_q8_0_soa_f32: CudaFunction,
    gemv_q8_0_soa_q8_1_m1_sk2: CudaFunction,
    gemv_q8_0_soa_q8_1_m1_2rows: CudaFunction,
    gemv_q8_0_soa_pair_m1: CudaFunction,
    gemv_q8_0_soa_q8_1_mt: CudaFunction,
    gemv_q8_0_soa_q8_1_mt_2rows: CudaFunction,
    q5_k_gate_up_swiglu_m1_sk5: CudaFunction,
    gemv_q5_k_q8_1_m1_2rows_sk3: CudaFunction,
    gemv_q5_k_q8_1_m1_2rows_sk4: CudaFunction,
    grouped_gemv_q5_k_q8_1_m1_q8out: CudaFunction,
    hc_post_inplace_pre_rms_norm_q8_1: CudaFunction,
    gemv_bf16_f32_m1_3rows: CudaFunction,
    dsv41_attn_mqa_tc_f16: CudaFunction,
    dsv41_attn_split_reduce_f16: CudaFunction,
    moe6_iq1_m_gate_up_swiglu_q8_r2: CudaFunction,
    moe6_iq1_m_down_p4_r2: CudaFunction,
    moe6_iq2_xxs_down_p4_r2: CudaFunction,
    moe6_iq2_xs_down_p4_r2: CudaFunction,
    pool_mhc_mean: CudaFunction,
    dspark_attn_bidir_swa: CudaFunction,

    repack_iq1_m_soa16: CudaFunction,
    repack_iq2_xxs_soa16: CudaFunction,
    repack_iq2_xs_soa16: CudaFunction,
    repack_iq2_s_soa16: CudaFunction,
    repack_iq3_xxs_soa16: CudaFunction,
    moe6_iq1_m_soa16_gate_up_swiglu_q8: CudaFunction,
    moe6_iq1_m_soa16_down_p4: CudaFunction,
    moe6_iq2_xxs_soa16_gate_up_swiglu_q8: CudaFunction,
    moe6_iq2_xxs_soa16_down_p4: CudaFunction,
    moe6_iq2_xs_soa16_gate_up_swiglu_q8: CudaFunction,
    moe6_iq2_xs_soa16_down_p4: CudaFunction,
    moe6_iq2_s_soa16_gate_up_swiglu_q8: CudaFunction,
    moe6_iq2_s_soa16_down_p4: CudaFunction,
    moe6_iq3_xxs_soa16_gate_up_swiglu_q8: CudaFunction,
    moe6_iq3_xxs_soa16_down_p4: CudaFunction,
    moe_grouped_iq1_m_soa16_gate_up_swiglu_q8: CudaFunction,
    moe_grouped_iq1_m_soa16_down_scatter_add: CudaFunction,
    moe_grouped_iq2_xxs_soa16_gate_up_swiglu_q8: CudaFunction,
    moe_grouped_iq2_xxs_soa16_down_scatter_add: CudaFunction,
    moe_grouped_iq2_xs_soa16_gate_up_swiglu_q8: CudaFunction,
    moe_grouped_iq2_xs_soa16_down_scatter_add: CudaFunction,
    moe_grouped_iq2_s_soa16_gate_up_swiglu_q8: CudaFunction,
    moe_grouped_iq2_s_soa16_down_scatter_add: CudaFunction,
    moe_grouped_iq3_xxs_soa16_gate_up_swiglu_q8: CudaFunction,
    moe_grouped_iq3_xxs_soa16_down_scatter_add: CudaFunction,
    gemv_iq1_m_soa16_q8_1: CudaFunction,
    gemv_iq2_xxs_soa16_q8_1: CudaFunction,
    gemv_iq2_xs_soa16_q8_1: CudaFunction,
    gemv_iq2_s_soa16_q8_1: CudaFunction,
    gemv_iq3_xxs_soa16_q8_1: CudaFunction,
    dequant_iq1_m_soa16_f16: CudaFunction,
    dequant_iq2_xxs_soa16_f16: CudaFunction,
    dequant_iq2_xs_soa16_f16: CudaFunction,
    dequant_iq2_s_soa16_f16: CudaFunction,
    dequant_iq3_xxs_soa16_f16: CudaFunction,
}

pub struct Dsv41Runtime {
    pub cfg: Dsv41Config,
    pub max_chunk: usize,
    pub max_ctx: usize,
    pub model: GgufModel,
    pub moe: CpuMoeExperts,
    pub vcache: Dsv41Vcache,
    pool: &'static Dsv41CpuPool,
    pub stats: RuntimeStats,
    phase_telemetry: Dsv41PhaseTelemetry,
    pub profile_phases: bool,
    pub use_cuda_graphs: bool,
    pub use_trunk_q8_1: bool,
    pub use_f32_splitk: bool,
    pub prefill_pcie_frac: f32,
    pub decode_pcie_min: usize,
    pub opt_moe6: u8,
    pub opt_mt: bool,
    pub opt_trunk: bool,
    pub opt_attn: bool,
    pub opt_engram: bool,
    pub opt_r2_moe6: bool,
    pub opt_r2_q5k: bool,
    pub opt_r2_hc: bool,
    pub opt_r2_attn: u8,
    pub opt_r2_q80: bool,
    pub opt_gpu_soa: bool,
    pub decode_mt_pcie_frac: f32,
    pub deterministic: bool,
    pub runtime_cfg: Dsv41RuntimeConfig,
    debug_stats: bool,
    prefill_profile: bool,

    decode_graphs: [Option<DecodeGraphs>; 9],
    gpu_breakdown: Option<GpuBreakdown>,
    dspark_main_hidden: Option<CudaBuffer>,
    dspark_r4_preload: Option<crate::dspark::DsparkPreloadHandle>,
    _cublas: CublasHandle,
    stream: CudaStream,
    stream_d2h: CudaStream,
    stream_pcie: CudaStream,
    stream_soa_repack: CudaStream,
    ev_router_ready: CudaEvent,
    ev_d2h_done: CudaEvent,
    ev_soa_repack: CudaEvent,
    soa_repack_in_flight: bool,
    ev_pcie_ready: [CudaEvent; 4],
    ev_pcie_done: [CudaEvent; 4],
    ev_pcie_h2d_done: [CudaEvent; 4],
    ev_engram_ready: Vec<CudaEvent>,
    kernels: Kernels,
    _module: CudaModule,
    weight_bufs: Vec<CudaBuffer>,
    pub kv: Dsv41KvCache,
    pub extra_kv: Vec<Dsv41KvCache>,

    d_iq1s_grid: CudaBuffer,
    d_iq2xxs_grid: CudaBuffer,
    d_iq2xs_grid: CudaBuffer,
    d_iq2s_grid: CudaBuffer,
    d_iq3xxs_grid: CudaBuffer,
    d_ksigns_iq2xs: CudaBuffer,

    layers: Vec<TrunkLayer>,
    output_norm: DevWeight,
    output_weight: DevWeight,

    w_f16_stage: CudaBuffer,
    x_f16_stage: CudaBuffer,
    x_q8_1: CudaBuffer,
    cur_q8_1: CudaBuffer,
    inp_buf: CudaBuffer,
    sub_inp_tmp: CudaBuffer,
    cur_f32: CudaBuffer,
    hc_flat: CudaBuffer,
    hc_mixes: CudaBuffer,
    attn_pre: CudaBuffer,
    attn_post: CudaBuffer,
    attn_comb: CudaBuffer,
    pre_prev: CudaBuffer,
    ffn_post: CudaBuffer,
    ffn_comb: CudaBuffer,
    qr: CudaBuffer,
    q: CudaBuffer,
    kv_cur: CudaBuffer,
    attn_out: CudaBuffer,
    oa: CudaBuffer,
    comp_kv: CudaBuffer,
    comp_score: CudaBuffer,
    comp_latent: CudaBuffer,
    ik_buf: CudaBuffer,
    iq_buf: CudaBuffer,
    iw_buf: CudaBuffer,
    idx_scores: CudaBuffer,
    cand_blocks: CudaBuffer,
    topk_idx: CudaBuffer,
    shexp_gate: CudaBuffer,
    shexp_up: CudaBuffer,
    gpu_moe_x_tmp: CudaBuffer,
    gpu_moe_q8_x: CudaBuffer,
    gpu_moe_gate: CudaBuffer,
    gpu_moe_up: CudaBuffer,
    gpu_moe_q8_mid: CudaBuffer,
    gpu_moe_down: CudaBuffer,
    d_pcie_scratch: [CudaBuffer; 4],
    pcie_slot_stride: usize,
    dev_row_idxs: CudaBuffer,
    dev_row_weights: CudaBuffer,
    dev_moe_descs: CudaBuffer,
    moe_logits: CudaBuffer,
    dev_topk_ids: CudaBuffer,
    dev_topk_weights: CudaBuffer,
    dev_moe_out: CudaBuffer,
    dev_logits: CudaBuffer,
    dev_pos: CudaBuffer,
    dev_comp_pos: CudaBuffer,
    dev_n_vis_r2: CudaBuffer,
    dev_n_vis_r1: CudaBuffer,
    engram_rows_dev: Vec<CudaBuffer>,
    engram_kv_proj: CudaBuffer,

    pin_emb: CudaPinnedBuffer,
    pin_engram_rows: Vec<CudaPinnedBuffer>,
    pin_pos: CudaPinnedBuffer,
    pin_comp_pos: CudaPinnedBuffer,
    pin_n_vis_r2: CudaPinnedBuffer,
    pin_n_vis_r1: CudaPinnedBuffer,
    pin_row_idxs: CudaPinnedBuffer,
    pin_row_weights: CudaPinnedBuffer,
    pin_moe_descs: CudaPinnedBuffer,
    pin_ids: CudaPinnedBuffer,
    pin_weights: CudaPinnedBuffer,
    pin_cur: CudaPinnedBuffer,
    pin_moe_out: CudaPinnedBuffer,
    pin_logits: CudaPinnedBuffer,
    h_pcie_stage: [CudaPinnedBuffer; 4],

    exp_pairs: Vec<Vec<(usize, f32)>>,
    gpu_hits: Vec<(VramExpertLoc, usize)>,
    pcie_misses: Vec<usize>,
    cpu_misses: Vec<(usize, Vec<(usize, f32)>)>,
    access_eids: Vec<usize>,
    host_engram_ids: Vec<u32>,
    pub vcache_soa_repacks: u64,

    profile_counts: Option<Vec<u64>>,
    record_profile_path: Option<PathBuf>,

    pub vocab_size: usize,
    pub trunk_vram_bytes: usize,
    trunk_non_shexp_vram_bytes: u64,
    trunk_shexp_vram_bytes: u64,
    output_head_vram_bytes: u64,
    pub ctx: CudaContext,
}

#[derive(Clone, Debug)]
pub struct Dsv41RuntimeOptions {
    pub max_ctx: usize,
    pub max_slots: usize,
    pub vram_cache_mib: Option<usize>,
    pub prefill_pcie_frac: Option<f32>,
    pub expert_profile_path: Option<PathBuf>,
    pub record_profile_path: Option<PathBuf>,
}

impl Default for Dsv41RuntimeOptions {
    fn default() -> Self {
        Self {
            max_ctx: 8192,
            max_slots: 1,
            vram_cache_mib: None,
            prefill_pcie_frac: None,
            expert_profile_path: None,
            record_profile_path: None,
        }
    }
}

impl Dsv41Runtime {
    #[inline]
    pub fn max_slots(&self) -> usize {
        1 + self.extra_kv.len()
    }

    #[inline]
    pub fn kv_slot(&self, slot: usize) -> &Dsv41KvCache {
        if slot == 0 {
            &self.kv
        } else {
            &self.extra_kv[slot - 1]
        }
    }

    #[inline]
    pub fn kv_slot_mut(&mut self, slot: usize) -> &mut Dsv41KvCache {
        if slot == 0 {
            &mut self.kv
        } else {
            &mut self.extra_kv[slot - 1]
        }
    }
}

#[inline]
fn div_ceil(a: usize, b: usize) -> u32 {
    ((a + b - 1) / b) as u32
}

#[inline]
fn align256(n: usize) -> usize {
    (n + 255) & !255
}

fn dsv4_rope_attn_factor(freq_scale: f32, ext_factor: f32) -> f32 {
    if ext_factor == 0.0 {
        1.0
    } else {
        1.0 / (1.0 + 0.1 * (1.0 / freq_scale).ln())
    }
}

#[inline]
unsafe fn pin_slice<T>(buf: &CudaPinnedBuffer, len: usize) -> &[T] {
    debug_assert!(len * core::mem::size_of::<T>() <= buf.bytes());
    core::slice::from_raw_parts(buf.as_ptr() as *const T, len)
}

#[inline]
unsafe fn pin_mut_slice<T>(buf: &mut CudaPinnedBuffer, len: usize) -> &mut [T] {
    debug_assert!(len * core::mem::size_of::<T>() <= buf.bytes());
    core::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut T, len)
}

impl Drop for Dsv41Runtime {
    fn drop(&mut self) {
        let _ = self.flush_expert_profile();
        let _ = self.stream.synchronize();
        let _ = self.stream_d2h.synchronize();
        let _ = self.stream_pcie.synchronize();
        let _ = self.stream_soa_repack.synchronize();
        let _ = self.vcache.sync_copy_stream();
        self.moe.wait_cpu_jobs_bg(self.pool);
        self.moe.stop_r4_prewarm();
    }
}

// SAFETY: Dsv41Runtime owns its CUDA context/streams and synchronizes all async work before drop; callers serialize &mut self access.
unsafe impl Send for Dsv41Runtime {}
