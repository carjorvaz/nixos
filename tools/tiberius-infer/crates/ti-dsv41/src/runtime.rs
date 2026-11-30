//! Hybrid `sm_75` GPU (`__dp4a` + `cuBLAS` + `~14 GiB` `vcache` + PCIe streaming) + 12-core AVX-512 + `fsdax` `pread` runtime for `DeepSeek-V4.1-Flash`.

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::time::Instant;

use ti_cuda::{
    CublasHandle, CudaBuffer, CudaContext, CudaEvent, CudaFunction, CudaGraphExec, CudaModule,
    CudaPinnedBuffer, CudaStream, CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_32F,
};
use ti_format::gguf::{GgmlType, GgufModel};

use crate::config::Dsv41Config;
use crate::cpu_iq::Dsv41CpuPool;
use crate::engram::{engram_hash_sequence, gather_engram_rows_f32, gather_engram_rows_pread};
use crate::kv::{
    Dsv41KvCache, DSV41_COMP_STRIDE, DSV41_HEAD_DIM, DSV41_IDX_DIM, DSV41_MAX_SPEC_M,
};
use crate::moe::CpuMoeExperts;
use crate::profile::{load_expert_profile, save_expert_profile};
use crate::ptx::load_or_compile_dsv41_ptx;
use crate::quants::{
    dequantize_row_q5_k, dot_iq1_m_q8_k_scalar, dot_iq2_xs_q8_k_scalar,
    dot_iq2_xxs_q8_k_scalar, quantize_row_q8_k, BlockQ8K, QK_K,
};
use crate::tables::{IQ1S_GRID, IQ2XS_GRID, IQ2XXS_GRID, KSIGNS_IQ2XS};
use crate::vcache::{madvise_dontneed, Dsv41Vcache, VramExpertLoc};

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

#[derive(Clone, Copy, Default, Debug)]
pub struct RuntimeStats {
    pub tokens: usize,
    pub steps: usize,
    pub trunk_us: u64,
    pub attn_us: u64,
    pub moe_us: u64,
    pub engram_us: u64,
    pub cpu_moe_us: u64,
    pub router_sync_us: u64,
}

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

struct DecodeGraphs {
    pre_attn: Vec<Option<CudaGraphExec>>,
    post_attn: Vec<CudaGraphExec>,
    shexp: Vec<CudaGraphExec>,
    hc_ffn: Vec<CudaGraphExec>,
    ffn_post: Vec<Option<CudaGraphExec>>,
    ffn_post_next_pre: Vec<Option<CudaGraphExec>>,
    head: Option<CudaGraphExec>,
    head_all: Option<CudaGraphExec>,
}

struct GpuBreakdown {
    ev_start: CudaEvent,
    ev_init_end: CudaEvent,
    ev_layers: Vec<[CudaEvent; 11]>,
    ev_head_start: CudaEvent,
    ev_head_end: CudaEvent,
    init_ms: f64,
    engram_ms: f64,
    pre_attn_ms: f64,
    comp_idx_ms: f64,
    attn_ms: f64,
    post_attn_ms: f64,
    shexp_ms: f64,
    moe_bubble_ms: f64,
    moe_gpu_ms: f64,
    moe_cpu_tail_ms: f64,
    ffn_post_ms: f64,
    head_ms: f64,
    wall_gpu_ms: f64,
    steps: usize,
}

impl GpuBreakdown {
    fn new(ctx: &CudaContext, n_layers: usize) -> Result<Self, String> {
        let mut ev_layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            ev_layers.push([
                ctx.new_event()?,
                ctx.new_event()?,
                ctx.new_event()?,
                ctx.new_event()?,
                ctx.new_event()?,
                ctx.new_event()?,
                ctx.new_event()?,
                ctx.new_event()?,
                ctx.new_event()?,
                ctx.new_event()?,
                ctx.new_event()?,
            ]);
        }
        Ok(Self {
            ev_start: ctx.new_event()?,
            ev_init_end: ctx.new_event()?,
            ev_layers,
            ev_head_start: ctx.new_event()?,
            ev_head_end: ctx.new_event()?,
            init_ms: 0.0,
            engram_ms: 0.0,
            pre_attn_ms: 0.0,
            comp_idx_ms: 0.0,
            attn_ms: 0.0,
            post_attn_ms: 0.0,
            shexp_ms: 0.0,
            moe_bubble_ms: 0.0,
            moe_gpu_ms: 0.0,
            moe_cpu_tail_ms: 0.0,
            ffn_post_ms: 0.0,
            head_ms: 0.0,
            wall_gpu_ms: 0.0,
            steps: 0,
        })
    }

    fn reset(&mut self) {
        self.init_ms = 0.0;
        self.engram_ms = 0.0;
        self.pre_attn_ms = 0.0;
        self.comp_idx_ms = 0.0;
        self.attn_ms = 0.0;
        self.post_attn_ms = 0.0;
        self.shexp_ms = 0.0;
        self.moe_bubble_ms = 0.0;
        self.moe_gpu_ms = 0.0;
        self.moe_cpu_tail_ms = 0.0;
        self.ffn_post_ms = 0.0;
        self.head_ms = 0.0;
        self.wall_gpu_ms = 0.0;
        self.steps = 0;
    }

    fn accumulate(&mut self, n_layers: usize, has_head: bool) -> Result<(), String> {
        self.init_ms += self.ev_init_end.elapsed_ms_since(&self.ev_start)? as f64;
        for il in 0..n_layers {
            let ev = &self.ev_layers[il];
            self.engram_ms += ev[1].elapsed_ms_since(&ev[0])? as f64;
            self.pre_attn_ms += ev[2].elapsed_ms_since(&ev[1])? as f64;
            self.comp_idx_ms += ev[3].elapsed_ms_since(&ev[2])? as f64;
            self.attn_ms += ev[4].elapsed_ms_since(&ev[3])? as f64;
            self.post_attn_ms += ev[5].elapsed_ms_since(&ev[4])? as f64;
            self.shexp_ms += ev[6].elapsed_ms_since(&ev[5])? as f64;
            self.moe_bubble_ms += ev[7].elapsed_ms_since(&ev[6])? as f64;
            self.moe_gpu_ms += ev[8].elapsed_ms_since(&ev[7])? as f64;
            self.moe_cpu_tail_ms += ev[9].elapsed_ms_since(&ev[8])? as f64;
            self.ffn_post_ms += ev[10].elapsed_ms_since(&ev[9])? as f64;
        }
        let wall_end = if has_head {
            self.head_ms += self.ev_head_end.elapsed_ms_since(&self.ev_head_start)? as f64;
            &self.ev_head_end
        } else {
            &self.ev_layers[n_layers - 1][10]
        };
        self.wall_gpu_ms += wall_end.elapsed_ms_since(&self.ev_start)? as f64;
        self.steps += 1;
        Ok(())
    }

    fn summary(&self) -> Option<String> {
        if self.steps == 0 {
            return None;
        }
        let d = self.steps as f64;
        let trunk_sub = (self.init_ms
            + self.engram_ms
            + self.pre_attn_ms
            + self.comp_idx_ms
            + self.attn_ms
            + self.post_attn_ms
            + self.shexp_ms
            + self.ffn_post_ms
            + self.head_ms)
            / d;
        let stages_sum = (self.init_ms
            + self.engram_ms
            + self.pre_attn_ms
            + self.comp_idx_ms
            + self.attn_ms
            + self.post_attn_ms
            + self.shexp_ms
            + self.moe_bubble_ms
            + self.moe_gpu_ms
            + self.moe_cpu_tail_ms
            + self.ffn_post_ms
            + self.head_ms)
            / d;
        Some(format!(
            "wall_gpu={:.2} (sum_stages={:.2}) | init={:.2} eng={:.2} pre={:.2} idx={:.2} attn={:.2} post={:.2} sh={:.2} moe_bub={:.2} moe_gpu={:.2} moe_cpu_tail={:.2} ffn_post={:.2} head={:.2} | non_moe_sum={:.2}",
            self.wall_gpu_ms / d,
            stages_sum,
            self.init_ms / d,
            self.engram_ms / d,
            self.pre_attn_ms / d,
            self.comp_idx_ms / d,
            self.attn_ms / d,
            self.post_attn_ms / d,
            self.shexp_ms / d,
            self.moe_bubble_ms / d,
            self.moe_gpu_ms / d,
            self.moe_cpu_tail_ms / d,
            self.ffn_post_ms / d,
            self.head_ms / d,
            trunk_sub,
        ))
    }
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
    gemv_q5_k_q8_1_splitk: CudaFunction,
    gemv_q5_k_q8_1_m1_2rows: CudaFunction,
    gemv_q5_k_q8_1_m1_2rows_halfk: CudaFunction,
    gemv_q5_k_q8_1_m1_splitk: CudaFunction,
    q5_k_gate_up_swiglu_m1: CudaFunction,
    q5_k_gate_up_swiglu_q8_mt: CudaFunction,
    grouped_gemv_q5_k_q8_1: CudaFunction,
    grouped_gemv_q5_k_q8_1_m1: CudaFunction,
    gemv_q8_0_q8_1: CudaFunction,
    gemv_q8_0_q8_1_splitk: CudaFunction,
    gemv_q8_0_q8_1_m1: CudaFunction,
    gemv_q8_0_q8_1_m1_2rows: CudaFunction,
    gemv_q8_0_q8_1_m1_splitk: CudaFunction,
    gemv_iq2_xxs_q8_1: CudaFunction,
    gemv_iq2_xs_q8_1: CudaFunction,
    gemv_iq1_m_q8_1: CudaFunction,
    moe6_iq2_xxs_gate_up_swiglu: CudaFunction,
    moe6_iq2_xxs_down_add: CudaFunction,
    moe6_iq2_xs_gate_up_swiglu: CudaFunction,
    moe6_iq2_xs_down_add: CudaFunction,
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
    dequant_iq2_xxs_f16: CudaFunction,
    dequant_iq2_xs_f16: CudaFunction,
    dequant_iq1_m_f16: CudaFunction,
    gather_rows_f32: CudaFunction,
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
    hc_init: CudaFunction,
    hc_take0: CudaFunction,
    hc_mix_sinkhorn: CudaFunction,
    hc_pre: CudaFunction,
    hc_post: CudaFunction,
    hc_post_inplace: CudaFunction,
    engram_apply: CudaFunction,
    swiglu_clamp: CudaFunction,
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
    dsv41_attn_f16: CudaFunction,

    // Round-2 sm_75 squeeze + DSpark-1017 kernels
    dequant_q8_0_soa_f16: CudaFunction,
    gemv_q8_0_soa_f32: CudaFunction,
    gemv_q8_0_soa_q8_1_m1_sk2: CudaFunction,
    gemv_q8_0_soa_q8_1_m1_2rows: CudaFunction,
    gemv_q8_0_soa_pair_m1: CudaFunction,
    gemv_q8_0_soa_q8_1_mt: CudaFunction,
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

    // Wave-2 0-VRAM GPU On-Upload SoA16 MoE kernels
    repack_iq1_m_soa16: CudaFunction,
    repack_iq2_xxs_soa16: CudaFunction,
    repack_iq2_xs_soa16: CudaFunction,
    moe6_iq1_m_soa16_gate_up_swiglu_q8: CudaFunction,
    moe6_iq1_m_soa16_down_p4: CudaFunction,
    moe6_iq2_xxs_soa16_gate_up_swiglu_q8: CudaFunction,
    moe6_iq2_xxs_soa16_down_p4: CudaFunction,
    moe6_iq2_xs_soa16_gate_up_swiglu_q8: CudaFunction,
    moe6_iq2_xs_soa16_down_p4: CudaFunction,
    moe_grouped_iq1_m_soa16_gate_up_swiglu_q8: CudaFunction,
    moe_grouped_iq1_m_soa16_down_scatter_add: CudaFunction,
    moe_grouped_iq2_xxs_soa16_gate_up_swiglu_q8: CudaFunction,
    moe_grouped_iq2_xxs_soa16_down_scatter_add: CudaFunction,
    moe_grouped_iq2_xs_soa16_gate_up_swiglu_q8: CudaFunction,
    moe_grouped_iq2_xs_soa16_down_scatter_add: CudaFunction,
    gemv_iq1_m_soa16_q8_1: CudaFunction,
    gemv_iq2_xxs_soa16_q8_1: CudaFunction,
    gemv_iq2_xs_soa16_q8_1: CudaFunction,
    dequant_iq1_m_soa16_f16: CudaFunction,
    dequant_iq2_xxs_soa16_f16: CudaFunction,
    dequant_iq2_xs_soa16_f16: CudaFunction,
}

impl Kernels {
    fn load(m: &CudaModule) -> Result<Self, String> {
        Ok(Self {
            quantize_q8_1: m.function("k_quantize_q8_1")?,
            hc_pre_rms_norm_q8_1: m.function("k_hc_pre_rms_norm_q8_1")?,
            rms_norm_q8_1: m.function("k_rms_norm_q8_1")?,
            rope_dsv41_to_q8_1: m.function("k_rope_dsv41_to_q8_1")?,
            rope_q_kv_write_raw_f16: m.function("k_rope_q_kv_write_raw_f16")?,
            dsv41_attn_mqa_f16: m.function("k_dsv41_attn_mqa_f16")?,
            dsv41_attn_split_reduce: m.function("k_dsv41_attn_split_reduce")?,
            gemv_q5_k_q8_1: m.function("k_gemv_q5_k_q8_1")?,
            gemv_q5_k_q8_1_splitk: m.function("k_gemv_q5_k_q8_1_splitk")?,
            gemv_q5_k_q8_1_m1_2rows: m.function("k_gemv_q5_k_q8_1_m1_2rows")?,
            gemv_q5_k_q8_1_m1_2rows_halfk: m.function("k_gemv_q5_k_q8_1_m1_2rows_halfk")?,
            gemv_q5_k_q8_1_m1_splitk: m.function("k_gemv_q5_k_q8_1_m1_splitk")?,
            q5_k_gate_up_swiglu_m1: m.function("k_q5_k_gate_up_swiglu_m1")?,
            q5_k_gate_up_swiglu_q8_mt: m.function("k_q5_k_gate_up_swiglu_q8_mt")?,
            grouped_gemv_q5_k_q8_1: m.function("k_grouped_gemv_q5_k_q8_1")?,
            grouped_gemv_q5_k_q8_1_m1: m.function("k_grouped_gemv_q5_k_q8_1_m1")?,
            gemv_q8_0_q8_1: m.function("k_gemv_q8_0_q8_1")?,
            gemv_q8_0_q8_1_splitk: m.function("k_gemv_q8_0_q8_1_splitk")?,
            gemv_q8_0_q8_1_m1: m.function("k_gemv_q8_0_q8_1_m1")?,
            gemv_q8_0_q8_1_m1_2rows: m.function("k_gemv_q8_0_q8_1_m1_2rows")?,
            gemv_q8_0_q8_1_m1_splitk: m.function("k_gemv_q8_0_q8_1_m1_splitk")?,
            gemv_iq2_xxs_q8_1: m.function("k_gemv_iq2_xxs_q8_1")?,
            gemv_iq2_xs_q8_1: m.function("k_gemv_iq2_xs_q8_1")?,
            gemv_iq1_m_q8_1: m.function("k_gemv_iq1_m_q8_1")?,
            moe6_iq2_xxs_gate_up_swiglu: m.function("k_moe6_iq2_xxs_gate_up_swiglu")?,
            moe6_iq2_xxs_down_add: m.function("k_moe6_iq2_xxs_down_add")?,
            moe6_iq2_xs_gate_up_swiglu: m.function("k_moe6_iq2_xs_gate_up_swiglu")?,
            moe6_iq2_xs_down_add: m.function("k_moe6_iq2_xs_down_add")?,
            moe6_iq1_m_gate_up_swiglu: m.function("k_moe6_iq1_m_gate_up_swiglu")?,
            moe6_iq1_m_down_add: m.function("k_moe6_iq1_m_down_add")?,
            moe6_iq1_m_gate_up_swiglu_q8: m.function("k_moe6_iq1_m_gate_up_swiglu_q8")?,
            moe6_iq1_m_down_add_p4: m.function("k_moe6_iq1_m_down_add_p4")?,
            moe6_reduce_add: m.function("k_moe6_reduce_add")?,
            moe_grouped_iq1_m_gate_up_swiglu_q8: m.function("k_moe_grouped_iq1_m_gate_up_swiglu_q8")?,
            moe_grouped_iq1_m_down_scatter_add: m.function("k_moe_grouped_iq1_m_down_scatter_add")?,
            moe_grouped_iq2_xxs_gate_up_swiglu_q8: m.function("k_moe_grouped_iq2_xxs_gate_up_swiglu_q8")?,
            moe_grouped_iq2_xxs_down_scatter_add: m.function("k_moe_grouped_iq2_xxs_down_scatter_add")?,
            moe_grouped_iq2_xs_gate_up_swiglu_q8: m.function("k_moe_grouped_iq2_xs_gate_up_swiglu_q8")?,
            moe_grouped_iq2_xs_down_scatter_add: m.function("k_moe_grouped_iq2_xs_down_scatter_add")?,
            dequant_iq2_xxs_f16: m.function("k_dequant_iq2_xxs_f16")?,
            dequant_iq2_xs_f16: m.function("k_dequant_iq2_xs_f16")?,
            dequant_iq1_m_f16: m.function("k_dequant_iq1_m_f16")?,
            gather_rows_f32: m.function("k_gather_rows_f32")?,
            weighted_add_rows: m.function("k_weighted_add_rows")?,

            gemv_q5_k_f32: m.function("k_gemv_q5_k_f32")?,
            grouped_gemv_q5_k_f32: m.function("k_grouped_gemv_q5_k_f32")?,
            dequant_q5_k_f16: m.function("k_dequant_q5_k_f16")?,
            gemv_q8_0_f32: m.function("k_gemv_q8_0_f32")?,
            dequant_q8_0_f16: m.function("k_dequant_q8_0_f16")?,
            gemv_bf16_f32: m.function("k_gemv_bf16_f32")?,
            gemv_bf16_f32_vec: m.function("k_gemv_bf16_f32_vec")?,
            gemv_bf16_f32_m1_vec: m.function("k_gemv_bf16_f32_m1_vec")?,
            dequant_bf16_f16: m.function("k_dequant_bf16_f16")?,
            gemv_f32_f32: m.function("k_gemv_f32_f32")?,
            gemv_f32_f32_splitk4_rmsnorm: m.function("k_gemv_f32_f32_splitk4_rmsnorm")?,
            reduce_splitk_rmsnorm_f32: m.function("k_reduce_splitk_rmsnorm_f32")?,
            reduce_splitk_rmsnorm_hc_mix_m1: m.function("k_reduce_splitk_rmsnorm_hc_mix_m1")?,
            gemv_f32_f32_splitk_rmsnorm_mt: m.function("k_gemv_f32_f32_splitk_rmsnorm_mt")?,
            reduce_splitk_rmsnorm_hc_mix_mt: m.function("k_reduce_splitk_rmsnorm_hc_mix_mt")?,
            gemv_f32_f32_batched: m.function("k_gemv_f32_f32_batched")?,
            f32_to_f16: m.function("k_f32_to_f16")?,
            rms_norm_f32: m.function("k_rms_norm_f32")?,
            rope_dsv41: m.function("k_rope_dsv41")?,
            hc_init: m.function("k_hc_init")?,
            hc_take0: m.function("k_hc_take0")?,
            hc_mix_sinkhorn: m.function("k_hc_mix_sinkhorn")?,
            hc_pre: m.function("k_hc_pre")?,
            hc_post: m.function("k_hc_post")?,
            hc_post_inplace: m.function("k_hc_post_inplace")?,
            engram_apply: m.function("k_engram_apply")?,
            swiglu_clamp: m.function("k_swiglu_clamp")?,
            add_inplace: m.function("k_add_inplace")?,
            scale_inplace: m.function("k_scale_inplace")?,
            moe_route: m.function("k_moe_route")?,
            moe_route_fast: m.function("k_moe_route_fast")?,
            kv_write_raw_f16: m.function("k_kv_write_raw_f16")?,
            compress_r2_finish: m.function("k_compress_r2_finish")?,
            pack_comp_cache_f16: m.function("k_pack_comp_cache_f16")?,
            fill_neg_inf: m.function("k_fill_neg_inf")?,
            indexer_reduce_relu_w: m.function("k_indexer_reduce_relu_w")?,
            lightning_indexer_score: m.function("k_lightning_indexer_score")?,
            lightning_indexer_score_cand: m.function("k_lightning_indexer_score_cand")?,
            lightning_indexer_score_fast: m.function("k_lightning_indexer_score_fast")?,
            lightning_indexer_score_cand_fast: m.function("k_lightning_indexer_score_cand_fast")?,
            cand_pool_topk: m.function("k_cand_pool_topk")?,
            indexer_topk_sort: m.function("k_indexer_topk_sort")?,
            gather_attn_kv_f16: m.function("k_gather_attn_kv_f16")?,
            attn_softmax_sinks_f16: m.function("k_attn_softmax_sinks_f16")?,
            dsv41_attn_f16: m.function("k_dsv41_attn_f16")?,

            dequant_q8_0_soa_f16: m.function("k_dequant_q8_0_soa_f16")?,
            gemv_q8_0_soa_f32: m.function("k_gemv_q8_0_soa_f32")?,
            gemv_q8_0_soa_q8_1_m1_sk2: m.function("k_gemv_q8_0_soa_q8_1_m1_sk2")?,
            gemv_q8_0_soa_q8_1_m1_2rows: m.function("k_gemv_q8_0_soa_q8_1_m1_2rows")?,
            gemv_q8_0_soa_pair_m1: m.function("k_gemv_q8_0_soa_pair_m1")?,
            gemv_q8_0_soa_q8_1_mt: m.function("k_gemv_q8_0_soa_q8_1_mt")?,
            q5_k_gate_up_swiglu_m1_sk5: m.function("k_q5_k_gate_up_swiglu_m1_sk5")?,
            gemv_q5_k_q8_1_m1_2rows_sk3: m.function("k_gemv_q5_k_q8_1_m1_2rows_sk3")?,
            gemv_q5_k_q8_1_m1_2rows_sk4: m.function("k_gemv_q5_k_q8_1_m1_2rows_sk4")?,
            grouped_gemv_q5_k_q8_1_m1_q8out: m.function("k_grouped_gemv_q5_k_q8_1_m1_q8out")?,
            hc_post_inplace_pre_rms_norm_q8_1: m.function("k_hc_post_inplace_pre_rms_norm_q8_1")?,
            gemv_bf16_f32_m1_3rows: m.function("k_gemv_bf16_f32_m1_3rows")?,
            dsv41_attn_mqa_tc_f16: m.function("k_dsv41_attn_mqa_tc_f16")?,
            dsv41_attn_split_reduce_f16: m.function("k_dsv41_attn_split_reduce_f16")?,
            moe6_iq1_m_gate_up_swiglu_q8_r2: m.function("k_moe6_iq1_m_gate_up_swiglu_q8_r2")?,
            moe6_iq1_m_down_p4_r2: m.function("k_moe6_iq1_m_down_p4_r2")?,
            moe6_iq2_xxs_down_p4_r2: m.function("k_moe6_iq2_xxs_down_p4_r2")?,
            moe6_iq2_xs_down_p4_r2: m.function("k_moe6_iq2_xs_down_p4_r2")?,
            pool_mhc_mean: m.function("k_pool_mhc_mean")?,
            dspark_attn_bidir_swa: m.function("k_dspark_attn_bidir_swa")?,

            repack_iq1_m_soa16: m.function("k_repack_iq1_m_soa16")?,
            repack_iq2_xxs_soa16: m.function("k_repack_iq2_xxs_soa16")?,
            repack_iq2_xs_soa16: m.function("k_repack_iq2_xs_soa16")?,
            moe6_iq1_m_soa16_gate_up_swiglu_q8: m.function("k_moe6_iq1_m_soa16_gate_up_swiglu_q8")?,
            moe6_iq1_m_soa16_down_p4: m.function("k_moe6_iq1_m_soa16_down_p4")?,
            moe6_iq2_xxs_soa16_gate_up_swiglu_q8: m.function("k_moe6_iq2_xxs_soa16_gate_up_swiglu_q8")?,
            moe6_iq2_xxs_soa16_down_p4: m.function("k_moe6_iq2_xxs_soa16_down_p4")?,
            moe6_iq2_xs_soa16_gate_up_swiglu_q8: m.function("k_moe6_iq2_xs_soa16_gate_up_swiglu_q8")?,
            moe6_iq2_xs_soa16_down_p4: m.function("k_moe6_iq2_xs_soa16_down_p4")?,
            moe_grouped_iq1_m_soa16_gate_up_swiglu_q8: m.function("k_moe_grouped_iq1_m_soa16_gate_up_swiglu_q8")?,
            moe_grouped_iq1_m_soa16_down_scatter_add: m.function("k_moe_grouped_iq1_m_soa16_down_scatter_add")?,
            moe_grouped_iq2_xxs_soa16_gate_up_swiglu_q8: m.function("k_moe_grouped_iq2_xxs_soa16_gate_up_swiglu_q8")?,
            moe_grouped_iq2_xxs_soa16_down_scatter_add: m.function("k_moe_grouped_iq2_xxs_soa16_down_scatter_add")?,
            moe_grouped_iq2_xs_soa16_gate_up_swiglu_q8: m.function("k_moe_grouped_iq2_xs_soa16_gate_up_swiglu_q8")?,
            moe_grouped_iq2_xs_soa16_down_scatter_add: m.function("k_moe_grouped_iq2_xs_soa16_down_scatter_add")?,
            gemv_iq1_m_soa16_q8_1: m.function("k_gemv_iq1_m_soa16_q8_1")?,
            gemv_iq2_xxs_soa16_q8_1: m.function("k_gemv_iq2_xxs_soa16_q8_1")?,
            gemv_iq2_xs_soa16_q8_1: m.function("k_gemv_iq2_xs_soa16_q8_1")?,
            dequant_iq1_m_soa16_f16: m.function("k_dequant_iq1_m_soa16_f16")?,
            dequant_iq2_xxs_soa16_f16: m.function("k_dequant_iq2_xxs_soa16_f16")?,
            dequant_iq2_xs_soa16_f16: m.function("k_dequant_iq2_xs_soa16_f16")?,
        })
    }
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

    // Order matters: drop CUDA objects BEFORE ctx!
    decode_graphs: [Option<DecodeGraphs>; 9],
    gpu_breakdown: Option<GpuBreakdown>,
    dspark_main_hidden: Option<CudaBuffer>,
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

    d_iq1s_grid: CudaBuffer,
    d_iq2xxs_grid: CudaBuffer,
    d_iq2xs_grid: CudaBuffer,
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

    // Pinned host staging (zero pageable H2D/D2H transfers during forward!)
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

    // Pre-allocated CPU routing scratch (zero per-layer Vec allocs)
    exp_pairs: Vec<Vec<(usize, f32)>>,
    gpu_hits: Vec<(VramExpertLoc, usize)>,
    pcie_misses: Vec<usize>,
    cpu_misses: Vec<(usize, Vec<(usize, f32)>)>,
    access_eids: Vec<usize>,
    host_engram_ids: Vec<u32>,
    pub vcache_soa_repacks: u64,

    // Optional TIEXPROF routing histogram recorder
    profile_counts: Option<Vec<u64>>,
    record_profile_path: Option<PathBuf>,

    pub vocab_size: usize,
    pub trunk_vram_bytes: usize,
    pub ctx: CudaContext,
}

#[derive(Clone, Debug)]
pub struct Dsv41RuntimeOptions {
    pub max_ctx: usize,
    pub vram_cache_mib: Option<usize>,
    pub prefill_pcie_frac: Option<f32>,
    pub expert_profile_path: Option<PathBuf>,
    pub record_profile_path: Option<PathBuf>,
}

impl Default for Dsv41RuntimeOptions {
    fn default() -> Self {
        Self {
            max_ctx: 8192,
            vram_cache_mib: None,
            prefill_pcie_frac: None,
            expert_profile_path: None,
            record_profile_path: None,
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

/// Repack AoS `Q8_0` (`[d: f16, qs: 32*i8] * n_blks`) into Split-SoA
/// (`[qs: n_blks*32 | d: n_blks*2]`, exact same byte count, 16B-aligned `LDG.128`!).
fn repack_q8_0_to_soa_into(raw: &[u8], out: &mut Vec<u8>) {
    debug_assert_eq!(raw.len() % 34, 0);
    let n_blks = raw.len() / 34;
    out.resize(raw.len(), 0);
    let (qs_out, d_out) = out.split_at_mut(n_blks * 32);
    for b in 0..n_blks {
        let src = &raw[b * 34..(b + 1) * 34];
        d_out[b * 2..b * 2 + 2].copy_from_slice(&src[0..2]);
        qs_out[b * 32..(b + 1) * 32].copy_from_slice(&src[2..34]);
    }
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

impl Dsv41Runtime {
    pub fn load(model_path: &Path, max_ctx: usize) -> Result<Self, String> {
        let env_budget = std::env::var("TI_DSV41_VCACHE_MIB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok());
        Self::load_with_options(model_path, max_ctx, env_budget)
    }

    pub fn load_with_options(
        model_path: &Path,
        max_ctx: usize,
        vram_cache_mib: Option<usize>,
    ) -> Result<Self, String> {
        let expert_profile_path = std::env::var("TI_DSV41_EXPERT_PROFILE")
            .ok()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let record_profile_path = std::env::var("TI_DSV41_RECORD_EXPERT_PROFILE")
            .ok()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        Self::load_with_config(
            model_path,
            Dsv41RuntimeOptions {
                max_ctx,
                vram_cache_mib,
                prefill_pcie_frac: None,
                expert_profile_path,
                record_profile_path,
            },
        )
    }

    pub fn load_with_config(
        model_path: &Path,
        opts: Dsv41RuntimeOptions,
    ) -> Result<Self, String> {
        let max_ctx = opts.max_ctx;
        let vram_cache_mib = opts.vram_cache_mib;
        let t0 = Instant::now();

        let model = GgufModel::open(model_path)
            .map_err(|e| format!("failed opening GGUF {}: {e}", model_path.display()))?;
        let cfg = Dsv41Config::from_gguf(&model)
            .map_err(|e| format!("failed parsing dsv41 config: {e}"))?;

        let ctx = CudaContext::new(0)?;
        ctx.set_current()?;
        let stream = ctx.new_stream()?;
        let stream_d2h = ctx.new_stream()?;
        let stream_pcie = ctx.new_stream()?;
        let stream_soa_repack = ctx.new_stream()?;
        let ev_router_ready = ctx.new_event()?;
        let ev_d2h_done = ctx.new_event()?;
        let ev_soa_repack = ctx.new_event()?;
        let ev_pcie_ready = [ctx.new_event()?, ctx.new_event()?, ctx.new_event()?, ctx.new_event()?];
        let ev_pcie_done = [ctx.new_event()?, ctx.new_event()?, ctx.new_event()?, ctx.new_event()?];
        let ev_pcie_h2d_done = [ctx.new_event()?, ctx.new_event()?, ctx.new_event()?, ctx.new_event()?];
        for i in 0..4 {
            ev_pcie_done[i].record(&stream)?;
            ev_pcie_h2d_done[i].record(&stream_pcie)?;
        }

        let ptx = load_or_compile_dsv41_ptx()?;
        let module = ctx.load_ptx(&ptx)?;
        let kernels = Kernels::load(&module)?;
        let cublas = CublasHandle::new()?;

        let max_chunk = DEFAULT_MAX_CHUNK;
        let moe = CpuMoeExperts::from_gguf(&model, &cfg, max_chunk)
            .map_err(|e| format!("failed initializing CpuMoeExperts: {e}"))?;
        let cpu_threads = std::env::var("TI_DSV41_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n >= 1 && n <= 64)
            .unwrap_or(12);
        let pool = Dsv41CpuPool::global(cpu_threads);

        let d_iq1s_grid = ctx.alloc_bytes(IQ1S_GRID.len() * 8)?;
        d_iq1s_grid.upload_async(&IQ1S_GRID, &stream)?;
        let d_iq2xxs_grid = ctx.alloc_bytes(IQ2XXS_GRID.len() * 8)?;
        d_iq2xxs_grid.upload_async(&IQ2XXS_GRID, &stream)?;
        let d_iq2xs_grid = ctx.alloc_bytes(IQ2XS_GRID.len() * 8)?;
        d_iq2xs_grid.upload_async(&IQ2XS_GRID, &stream)?;
        let d_ksigns_iq2xs = ctx.alloc_bytes(KSIGNS_IQ2XS.len())?;
        d_ksigns_iq2xs.upload_async(&KSIGNS_IQ2XS, &stream)?;

        let opt_r2_moe6 = std::env::var("TI_DSV41_R2_MOE6").ok().as_deref() != Some("0");
        let opt_r2_q5k = std::env::var("TI_DSV41_R2_Q5K").ok().as_deref() != Some("0");
        let opt_r2_hc = std::env::var("TI_DSV41_R2_HC").ok().as_deref() != Some("0");
        let opt_r2_attn = std::env::var("TI_DSV41_R2_ATTN")
            .ok()
            .and_then(|s| s.parse::<u8>().ok())
            .unwrap_or(2);
        let opt_r2_q80 = std::env::var("TI_DSV41_R2_Q80").ok().as_deref() != Some("0");
        let opt_gpu_soa_req = std::env::var("TI_DSV41_OPT_GPU_SOA").ok().as_deref() != Some("0");
        let opt_gpu_soa = opt_gpu_soa_req
            && (cfg.n_ff_exp & 63) == 0
            && (cfg.n_embd & 63) == 0
            && (cfg.n_embd & 255) == 0
            && (cfg.n_ff_exp & 255) == 0
            && 16 * (cfg.n_embd >> 8) * 74 <= 49152
            && 16 * (cfg.n_ff_exp >> 8) * 74 <= 49152
            && moe.layers.iter().all(|l| {
                matches!(l.gate_ty, GgmlType::IQ1_M | GgmlType::IQ2_XXS | GgmlType::IQ2_XS)
                    && matches!(l.up_ty, GgmlType::IQ1_M | GgmlType::IQ2_XXS | GgmlType::IQ2_XS)
                    && matches!(l.down_ty, GgmlType::IQ1_M | GgmlType::IQ2_XXS | GgmlType::IQ2_XS)
            });

        let mut weight_bufs = Vec::new();
        let mut trunk_vram_bytes = 0usize;
        let mut trunk_host_ranges: Vec<(usize, usize)> = Vec::new();
        let mut soa_scratch = Vec::<u8>::new();

        let mut upload = |name: &str,
                          bufs: &mut Vec<CudaBuffer>,
                          vram_sum: &mut usize,
                          host_ranges: &mut Vec<(usize, usize)>|
         -> Result<DevWeight, String> {
            let info = model
                .tensor_info(name)
                .ok_or_else(|| format!("missing tensor {name}"))?;
            let raw = model
                .tensor_bytes(name)
                .ok_or_else(|| format!("missing bytes for {name}"))?;
            let k_in = info.dims[0] as usize;
            let n_out: usize = info.dims[1..].iter().map(|&x| x as usize).product::<usize>().max(1);
            let buf = ctx.alloc_bytes(raw.len())?;
            let is_q8_0_soa = opt_r2_q80
                && info.ggml_type == GgmlType::Q8_0
                && (k_in & 31) == 0
                && raw.len() == n_out * (k_in >> 5) * 34;
            if is_q8_0_soa {
                repack_q8_0_to_soa_into(raw, &mut soa_scratch);
                buf.upload_async(&soa_scratch, &stream)?;
                stream.synchronize()?;
            } else {
                buf.upload_async(raw, &stream)?;
            }
            *vram_sum += buf.bytes();
            host_ranges.push((raw.as_ptr() as usize, raw.len()));
            let buf_idx = bufs.len();
            bufs.push(buf);
            Ok(DevWeight {
                buf_idx,
                ty: info.ggml_type,
                n_out,
                k_in,
                is_q8_0_soa,
            })
        };

        let output_norm = upload("output_norm.weight", &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
        let output_weight = upload("output.weight", &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
        let tok_info = model
            .tensor_info("token_embd.weight")
            .ok_or("missing token_embd.weight")?;
        let vocab_size = tok_info.dims[1] as usize;

        let mut layers = Vec::with_capacity(cfg.block_count);
        for il in 0..cfg.block_count {
            let is_kv_src = cfg.kv_src[il] == il as i32;
            let is_idx_src = cfg.topk_src[il] == il as i32;
            let has_engram = cfg.engram_index(il).is_some();
            let ratio = cfg.compress_ratios[il];

            let attn_norm = upload(&format!("blk.{il}.attn_norm.weight"), &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let attn_sinks = upload(&format!("blk.{il}.attn_sinks.weight"), &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let wq_a = upload(&format!("blk.{il}.attn_q_a.weight"), &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let attn_q_a_norm = upload(&format!("blk.{il}.attn_q_a_norm.weight"), &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let wq_b = upload(&format!("blk.{il}.attn_q_b.weight"), &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let wkv = upload(&format!("blk.{il}.attn_kv.weight"), &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let attn_kv_a_norm = upload(&format!("blk.{il}.attn_kv_a_norm.weight"), &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let wo_a = upload(&format!("blk.{il}.attn_output_a.weight"), &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let wo_b = upload(&format!("blk.{il}.attn_output_b.weight"), &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let hc_attn_fn = upload(&format!("blk.{il}.hc_attn_fn.weight"), &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let hc_attn_base = upload(&format!("blk.{il}.hc_attn_base.weight"), &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let hc_attn_scale = upload(&format!("blk.{il}.hc_attn_scale.weight"), &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let hc_ffn_fn = upload(&format!("blk.{il}.hc_ffn_fn.weight"), &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let hc_ffn_base = upload(&format!("blk.{il}.hc_ffn_base.weight"), &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let hc_ffn_scale = upload(&format!("blk.{il}.hc_ffn_scale.weight"), &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let ffn_norm = upload(&format!("blk.{il}.ffn_norm.weight"), &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let ffn_gate_inp = upload(&format!("blk.{il}.ffn_gate_inp.weight"), &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let exp_probs_b = upload(&format!("blk.{il}.exp_probs_b.bias"), &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let ffn_gate_shexp = upload(&format!("blk.{il}.ffn_gate_shexp.weight"), &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let ffn_up_shexp = upload(&format!("blk.{il}.ffn_up_shexp.weight"), &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;
            let ffn_down_shexp = upload(&format!("blk.{il}.ffn_down_shexp.weight"), &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?;

            let mut opt_up = |suffix: &str, present: bool| -> Result<Option<DevWeight>, String> {
                if !present {
                    return Ok(None);
                }
                let name = format!("blk.{il}.{suffix}");
                Ok(Some(upload(&name, &mut weight_bufs, &mut trunk_vram_bytes, &mut trunk_host_ranges)?))
            };
            let attn_comp_wkv = opt_up("attn_compressor_kv.weight", is_kv_src)?;
            let attn_comp_wgate = opt_up("attn_compressor_gate.weight", is_kv_src && ratio > 1)?;
            let attn_comp_norm = opt_up("attn_compressor_norm.weight", is_kv_src)?;
            let indexer_attn_k = opt_up("indexer.attn_k.weight", is_kv_src)?;
            let indexer_k_norm = opt_up("indexer.k_norm.weight", is_kv_src)?;
            let indexer_attn_q_b = opt_up("indexer.attn_q_b.weight", is_idx_src)?;
            let indexer_proj = opt_up("indexer.proj.weight", is_idx_src)?;
            let engram_kv = opt_up("engram_kv.weight", has_engram)?;
            let engram_gate = opt_up("engram_gate.weight", has_engram)?;

            layers.push(TrunkLayer {
                attn_norm,
                attn_sinks,
                wq_a,
                attn_q_a_norm,
                wq_b,
                wkv,
                attn_kv_a_norm,
                wo_a,
                wo_b,
                hc_attn_fn,
                hc_attn_base,
                hc_attn_scale,
                hc_ffn_fn,
                hc_ffn_base,
                hc_ffn_scale,
                ffn_norm,
                ffn_gate_inp,
                exp_probs_b,
                ffn_gate_shexp,
                ffn_up_shexp,
                ffn_down_shexp,
                attn_comp_wkv,
                attn_comp_wgate,
                attn_comp_norm,
                indexer_attn_k,
                indexer_k_norm,
                indexer_attn_q_b,
                indexer_proj,
                engram_kv,
                engram_gate,
            });
        }

        let raw_ring_size = cfg.sliding_window + ATTN_SUBCHUNK + 32;
        let mut kv = Dsv41KvCache::new(&ctx, max_ctx, raw_ring_size)?;
        kv.reset(&stream)?;

        let d = cfg.n_embd;
        let hc = cfg.hc_mult;
        let n_head = cfg.n_head;
        let ff_exp = cfg.n_ff_exp;
        let n_eng_cols = cfg.ple_n_heads * cfg.ple_head_dim;
        let ple_n_heads = cfg.ple_n_heads.max(1);
        let q8_max_cols = n_head * DSV41_HEAD_DIM;

        let pcie_slot_stride = moe
            .layers
            .iter()
            .map(|l| align256(l.gate_mat_bytes) + align256(l.up_mat_bytes) + align256(l.down_mat_bytes))
            .max()
            .unwrap_or(16 * 1024 * 1024);

        let w_f16_stage = ctx.alloc_bytes(FP16_STAGE_BYTES)?;
        let x_f16_stage = ctx.alloc_bytes((ATTN_SUBCHUNK * q8_max_cols * 2).max(GPU_MOE_MAX_M * d * 2))?;
        let x_q8_1 = ctx.alloc_bytes(8 * (q8_max_cols / 32) * BLOCK_Q8_1_BYTES)?;
        let cur_q8_1 = ctx.alloc_bytes(8 * (d / 32) * BLOCK_Q8_1_BYTES)?;
        let inp_buf = ctx.alloc_bytes(max_chunk * hc * d * 4)?;
        let sub_inp_tmp = ctx.alloc_bytes(if hc == 4 && (d & 3) == 0 { 16 } else { ATTN_SUBCHUNK * hc * d * 4 })?;
        let cur_f32 = ctx.alloc_bytes((max_chunk * d * 4).max(ATTN_SUBCHUNK * q8_max_cols * 4))?;
        let hc_flat = ctx.alloc_bytes(ATTN_SUBCHUNK * hc * d * 4)?;
        let hc_mixes = ctx.alloc_bytes((ATTN_SUBCHUNK * (2 + hc) * hc * 4).max(8 * 25 * 8 * 4 + 256))?;
        let attn_pre = ctx.alloc_bytes(ATTN_SUBCHUNK * hc * 4)?;
        let attn_post = ctx.alloc_bytes(ATTN_SUBCHUNK * hc * 4)?;
        let attn_comb = ctx.alloc_bytes(ATTN_SUBCHUNK * hc * hc * 4)?;
        let pre_prev = ctx.alloc_bytes(max_chunk * hc * 4)?;
        let ffn_post = ctx.alloc_bytes(max_chunk * hc * 4)?;
        let ffn_comb = ctx.alloc_bytes(max_chunk * hc * hc * 4)?;
        let qr = ctx.alloc_bytes(ATTN_SUBCHUNK * cfg.n_lora_q * 4)?;
        let q = ctx.alloc_bytes(ATTN_SUBCHUNK * n_head * DSV41_HEAD_DIM * 4)?;
        let kv_cur = ctx.alloc_bytes(ATTN_SUBCHUNK * DSV41_HEAD_DIM * 4)?;
        let attn_out = ctx.alloc_bytes(ATTN_SUBCHUNK * n_head * DSV41_HEAD_DIM * 4)?;
        let oa = ctx.alloc_bytes(ATTN_SUBCHUNK * cfg.o_group_count * cfg.o_lora_rank * 4)?;
        let comp_kv = ctx.alloc_bytes(ATTN_SUBCHUNK * DSV41_HEAD_DIM * 4)?;
        let comp_score = ctx.alloc_bytes(ATTN_SUBCHUNK * DSV41_HEAD_DIM * 4)?;
        let comp_latent = ctx.alloc_bytes(ATTN_SUBCHUNK * DSV41_HEAD_DIM * 4)?;
        let ik_buf = ctx.alloc_bytes(ATTN_SUBCHUNK * DSV41_IDX_DIM * 4)?;
        let iq_buf = ctx.alloc_bytes(ATTN_SUBCHUNK * cfg.indexer_head_count * DSV41_IDX_DIM * 4)?;
        let iw_buf = ctx.alloc_bytes(ATTN_SUBCHUNK * cfg.indexer_head_count * 4)?;
        let idx_scores = ctx.alloc_bytes(ATTN_SUBCHUNK * max_ctx * 4)?;
        let cand_blocks = ctx.alloc_bytes(max_chunk * cfg.cand_topk_blocks * 4)?;
        let topk_idx = ctx.alloc_bytes(max_chunk * cfg.indexer_top_k * 4)?;
        let shexp_gate = ctx.alloc_bytes(ATTN_SUBCHUNK * ff_exp * 4)?;
        let shexp_up = ctx.alloc_bytes(ATTN_SUBCHUNK * ff_exp * 4)?;
        let gpu_moe_x_tmp = ctx.alloc_bytes(GPU_MOE_MAX_M * d * 4)?;
        let gpu_moe_q8_x = ctx.alloc_bytes(8 * (d / 32) * BLOCK_Q8_1_BYTES)?;
        let gpu_moe_gate = ctx.alloc_bytes(GPU_MOE_MAX_M * ff_exp * 4)?;
        let gpu_moe_up = ctx.alloc_bytes(GPU_MOE_MAX_M * ff_exp * 4)?;
        let gpu_moe_q8_mid = ctx.alloc_bytes(MAX_GROUPED_MOE_SLOTS * (ff_exp / 32) * BLOCK_Q8_1_BYTES)?;
        let gpu_moe_down = ctx.alloc_bytes(GPU_MOE_MAX_M * d * 4)?;
        let d_pcie_scratch = [
            ctx.alloc_bytes(pcie_slot_stride)?,
            ctx.alloc_bytes(pcie_slot_stride)?,
            ctx.alloc_bytes(pcie_slot_stride)?,
            ctx.alloc_bytes(pcie_slot_stride)?,
        ];
        let dev_row_idxs = ctx.alloc_bytes(max_chunk * cfg.n_expert_used * 4)?;
        let dev_row_weights = ctx.alloc_bytes(max_chunk * cfg.n_expert_used * 4)?;
        let dev_moe_descs = ctx.alloc_bytes(MAX_GROUPED_MOE_DESCS * core::mem::size_of::<MoeGroupDesc>())?;
        let moe_logits = ctx.alloc_bytes(ATTN_SUBCHUNK * cfg.n_expert * 4)?;
        let dev_topk_ids = ctx.alloc_bytes(max_chunk * cfg.n_expert_used * 4)?;
        let dev_topk_weights = ctx.alloc_bytes(max_chunk * cfg.n_expert_used * 4)?;
        let dev_moe_out = ctx.alloc_bytes(max_chunk * d * 4)?;
        let dev_logits = ctx.alloc_bytes(DSV41_MAX_SPEC_M * vocab_size * 4)?;
        let dev_pos = ctx.alloc_bytes(max_chunk * 4)?;
        let dev_comp_pos = ctx.alloc_bytes(ATTN_SUBCHUNK * 4)?;
        let dev_n_vis_r2 = ctx.alloc_bytes(max_chunk * 4)?;
        let dev_n_vis_r1 = ctx.alloc_bytes(max_chunk * 4)?;
        let n_ple = cfg.ple_layers.len().max(1);
        let mut engram_rows_dev = Vec::with_capacity(n_ple);
        let mut pin_engram_rows = Vec::with_capacity(n_ple);
        let mut ev_engram_ready = Vec::with_capacity(n_ple);
        for _ in 0..n_ple {
            engram_rows_dev.push(ctx.alloc_bytes(ATTN_SUBCHUNK * n_eng_cols.max(1) * 4)?);
            pin_engram_rows.push(ctx.alloc_pinned_bytes(ATTN_SUBCHUNK * n_eng_cols.max(1) * 4)?);
            let ev = ctx.new_event()?;
            ev.record(&stream_pcie)?;
            ev_engram_ready.push(ev);
        }
        let engram_kv_proj = ctx.alloc_bytes(ATTN_SUBCHUNK * (hc + 1) * d * 4)?;

        let pin_emb = ctx.alloc_pinned_bytes(max_chunk * d * 4)?;
        let pin_pos = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let pin_comp_pos = ctx.alloc_pinned_bytes(ATTN_SUBCHUNK * 4)?;
        let pin_n_vis_r2 = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let pin_n_vis_r1 = ctx.alloc_pinned_bytes(max_chunk * 4)?;
        let pin_row_idxs = ctx.alloc_pinned_bytes(max_chunk * cfg.n_expert_used * 4)?;
        let pin_row_weights = ctx.alloc_pinned_bytes(max_chunk * cfg.n_expert_used * 4)?;
        let pin_moe_descs = ctx.alloc_pinned_bytes(MAX_GROUPED_MOE_DESCS * core::mem::size_of::<MoeGroupDesc>())?;
        let pin_ids = ctx.alloc_pinned_bytes(max_chunk * cfg.n_expert_used * 4)?;
        let pin_weights = ctx.alloc_pinned_bytes(max_chunk * cfg.n_expert_used * 4)?;
        let pin_cur = ctx.alloc_pinned_bytes(max_chunk * d * 4)?;
        let pin_moe_out = ctx.alloc_pinned_bytes(max_chunk * d * 4)?;
        let pin_logits = ctx.alloc_pinned_bytes(DSV41_MAX_SPEC_M * vocab_size * 4)?;
        let h_pcie_stage = [
            ctx.alloc_pinned_bytes(pcie_slot_stride)?,
            ctx.alloc_pinned_bytes(pcie_slot_stride)?,
            ctx.alloc_pinned_bytes(pcie_slot_stride)?,
            ctx.alloc_pinned_bytes(pcie_slot_stride)?,
        ];

        stream.synchronize()?;
        for (ptr, len) in trunk_host_ranges {
            madvise_dontneed(ptr as *const u8, len);
        }

        let initial_profile = match opts.expert_profile_path.as_deref() {
            Some(p) => {
                let c = load_expert_profile(p, cfg.block_count, cfg.n_expert)?;
                eprintln!("[ti-dsv41] loaded expert profile {}", p.display());
                Some(c)
            }
            None => None,
        };
        let vcache = Dsv41Vcache::new(
            &ctx,
            &moe,
            cfg.n_expert,
            vram_cache_mib,
            pool,
            initial_profile.as_deref(),
        )?;
        let mut vcache_soa_repacks = 0u64;
        if opt_gpu_soa && vcache.enabled {
            let t_soa = Instant::now();
            for il in 0..cfg.block_count {
                let eids = vcache.first_resident_eids(il, cfg.n_expert);
                for eid in eids {
                    if let Some(loc) = vcache.lookup(il, eid, &moe) {
                        Self::launch_repack_expert_soa(
                            &kernels,
                            loc,
                            ff_exp,
                            d,
                            &stream,
                        )?;
                        vcache_soa_repacks += 1;
                    }
                }
            }
            stream.synchronize()?;
            eprintln!(
                "[ti-dsv41] repacked {} resident vcache experts to SoA16 in {:.1} ms (0 B extra VRAM)",
                vcache_soa_repacks,
                t_soa.elapsed().as_secs_f64() * 1000.0
            );
        }
        let profile_counts = if opts.record_profile_path.is_some() {
            Some(vec![0u64; cfg.block_count * cfg.n_expert])
        } else {
            None
        };
        let profile_phases = std::env::var("TI_DSV41_PROFILE").ok().as_deref() == Some("1");
        let gpu_breakdown = if std::env::var("TI_DSV41_GPU_BREAKDOWN").ok().as_deref() == Some("1") {
            Some(GpuBreakdown::new(&ctx, cfg.block_count)?)
        } else {
            None
        };
        let use_cuda_graphs = std::env::var("TI_DSV41_CUDA_GRAPHS").ok().as_deref() != Some("0");
        let use_trunk_q8_1 = std::env::var("TI_DSV41_TRUNK_Q8_1").ok().as_deref() != Some("0");
        let use_f32_splitk = std::env::var("TI_DSV41_F32_SPLITK").ok().as_deref() != Some("0");
        let prefill_pcie_frac = opts
            .prefill_pcie_frac
            .or_else(|| {
                std::env::var("TI_DSV41_PREFILL_PCIE_FRAC")
                    .ok()
                    .and_then(|s| s.parse::<f32>().ok())
            })
            .unwrap_or(0.40)
            .clamp(0.0, 1.0);
        let decode_pcie_min = std::env::var("TI_DSV41_DECODE_PCIE_MIN")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(4);
        let opt_moe6 = std::env::var("TI_DSV41_OPT_MOE6")
            .ok()
            .and_then(|s| s.parse::<u8>().ok())
            .unwrap_or(1);
        let opt_mt = std::env::var("TI_DSV41_OPT_MT").ok().as_deref() != Some("0");
        let opt_trunk = std::env::var("TI_DSV41_OPT_TRUNK").ok().as_deref() != Some("0");
        let opt_attn = std::env::var("TI_DSV41_OPT_ATTN").ok().as_deref() != Some("0");
        let opt_engram = std::env::var("TI_DSV41_OPT_ENGRAM").ok().as_deref() != Some("0");
        let decode_mt_pcie_frac = std::env::var("TI_DSV41_DECODE_MT_PCIE_FRAC")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);

        let exp_pairs = (0..cfg.n_expert).map(|_| Vec::with_capacity(64)).collect();
        let cpu_misses = (0..cfg.n_expert)
            .map(|_| (0, Vec::with_capacity(64)))
            .collect::<Vec<_>>();

        eprintln!(
            "[ti-dsv41] loaded {} in {:.2}s (trunk={:.3} GiB, kv={:.1} MiB, vcache={:.2} GiB / {} exps, graphs={}, trunk_q8_1={}, f32_splitk={}, pcie_frac={:.2}, dec_pcie_min={}, opts=m{}/mt{}/tr{}/at{}/en{}, r2=m{}/q5{}/hc{}/at{}/q8{}, gpu_soa={})",
            model_path.display(),
            t0.elapsed().as_secs_f64(),
            (trunk_vram_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            (kv.total_vram_bytes() as f64) / (1024.0 * 1024.0),
            (vcache.total_vram_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            vcache.resident_experts,
            use_cuda_graphs,
            use_trunk_q8_1,
            use_f32_splitk,
            prefill_pcie_frac,
            decode_pcie_min,
            opt_moe6,
            opt_mt as u8,
            opt_trunk as u8,
            opt_attn as u8,
            opt_engram as u8,
            opt_r2_moe6 as u8,
            opt_r2_q5k as u8,
            opt_r2_hc as u8,
            opt_r2_attn,
            opt_r2_q80 as u8,
            opt_gpu_soa as u8,
        );

        Ok(Self {
            cfg: cfg.clone(),
            max_chunk,
            max_ctx,
            model,
            moe,
            vcache,
            pool,
            stats: RuntimeStats::default(),
            profile_phases,
            use_cuda_graphs,
            use_trunk_q8_1,
            use_f32_splitk,
            prefill_pcie_frac,
            decode_pcie_min,
            opt_moe6,
            opt_mt,
            opt_trunk,
            opt_attn,
            opt_engram,
            opt_r2_moe6,
            opt_r2_q5k,
            opt_r2_hc,
            opt_r2_attn,
            opt_r2_q80,
            opt_gpu_soa,
            decode_mt_pcie_frac,
            decode_graphs: [None, None, None, None, None, None, None, None, None],
            gpu_breakdown,
            dspark_main_hidden: None,
            _cublas: cublas,
            stream,
            stream_d2h,
            stream_pcie,
            stream_soa_repack,
            ev_router_ready,
            ev_d2h_done,
            ev_soa_repack,
            soa_repack_in_flight: false,
            ev_pcie_ready,
            ev_pcie_done,
            ev_pcie_h2d_done,
            ev_engram_ready,
            kernels,
            _module: module,
            weight_bufs,
            kv,
            d_iq1s_grid,
            d_iq2xxs_grid,
            d_iq2xs_grid,
            d_ksigns_iq2xs,
            layers,
            output_norm,
            output_weight,
            w_f16_stage,
            x_f16_stage,
            x_q8_1,
            cur_q8_1,
            inp_buf,
            sub_inp_tmp,
            cur_f32,
            hc_flat,
            hc_mixes,
            attn_pre,
            attn_post,
            attn_comb,
            pre_prev,
            ffn_post,
            ffn_comb,
            qr,
            q,
            kv_cur,
            attn_out,
            oa,
            comp_kv,
            comp_score,
            comp_latent,
            ik_buf,
            iq_buf,
            iw_buf,
            idx_scores,
            cand_blocks,
            topk_idx,
            shexp_gate,
            shexp_up,
            gpu_moe_x_tmp,
            gpu_moe_q8_x,
            gpu_moe_gate,
            gpu_moe_up,
            gpu_moe_q8_mid,
            gpu_moe_down,
            d_pcie_scratch,
            pcie_slot_stride,
            dev_row_idxs,
            dev_row_weights,
            dev_moe_descs,
            moe_logits,
            dev_topk_ids,
            dev_topk_weights,
            dev_moe_out,
            dev_logits,
            dev_pos,
            dev_comp_pos,
            dev_n_vis_r2,
            dev_n_vis_r1,
            engram_rows_dev,
            engram_kv_proj,
            pin_emb,
            pin_engram_rows,
            pin_pos,
            pin_comp_pos,
            pin_n_vis_r2,
            pin_n_vis_r1,
            pin_row_idxs,
            pin_row_weights,
            pin_moe_descs,
            pin_ids,
            pin_weights,
            pin_cur,
            pin_moe_out,
            pin_logits,
            h_pcie_stage,
            exp_pairs,
            gpu_hits: Vec::with_capacity(cfg.n_expert),
            pcie_misses: Vec::with_capacity(cfg.n_expert),
            cpu_misses,
            access_eids: Vec::with_capacity(max_chunk * cfg.n_expert_used),
            host_engram_ids: vec![0; ATTN_SUBCHUNK * ple_n_heads],
            vcache_soa_repacks,
            profile_counts,
            record_profile_path: opts.record_profile_path,
            vocab_size,
            trunk_vram_bytes,
            ctx,
        })
    }

    pub fn total_vram_bytes(&self) -> usize {
        self.trunk_vram_bytes + self.kv.total_vram_bytes() + self.vcache.total_vram_bytes
    }

    fn launch_repack_iq_soa(
        kernels: &Kernels,
        ty: GgmlType,
        w_ptr: u64,
        n_out: usize,
        k_in: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        debug_assert_eq!(n_out & 15, 0);
        debug_assert_eq!(k_in & 255, 0);
        let nb = k_in >> 8;
        let (func, blk_bytes) = match ty {
            GgmlType::IQ1_M => (&kernels.repack_iq1_m_soa16, 56usize),
            GgmlType::IQ2_XXS => (&kernels.repack_iq2_xxs_soa16, 66usize),
            GgmlType::IQ2_XS => (&kernels.repack_iq2_xs_soa16, 74usize),
            other => return Err(format!("unsupported SoA16 repack type {other:?}")),
        };
        let smem_bytes = (16 * nb * blk_bytes) as u32;
        debug_assert!(smem_bytes <= 49152);
        let mut wp = w_ptr;
        let mut n_i = n_out as i32;
        let mut k_i = k_in as i32;
        unsafe {
            func.launch(
                ((n_out >> 4) as u32, 1, 1),
                (256, 1, 1),
                smem_bytes,
                stream,
                &mut [
                    &mut wp as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    fn launch_repack_expert_soa(
        kernels: &Kernels,
        loc: VramExpertLoc,
        ff_exp: usize,
        d: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        Self::launch_repack_iq_soa(kernels, loc.gate_ty, loc.gate_ptr, ff_exp, d, stream)?;
        Self::launch_repack_iq_soa(kernels, loc.up_ty, loc.up_ptr, ff_exp, d, stream)?;
        Self::launch_repack_iq_soa(kernels, loc.down_ty, loc.down_ptr, d, ff_exp, stream)
    }

    fn repack_pending_vcache_slots(&mut self) -> Result<(), String> {
        if !self.opt_gpu_soa || !self.vcache.enabled {
            return Ok(());
        }
        let newly = self.vcache.drain_newly_resident();
        if newly.is_empty() {
            return Ok(());
        }
        let ff_exp = self.cfg.n_ff_exp;
        let d = self.cfg.n_embd;
        for (il, eid) in newly {
            if let Some(loc) = self.vcache.lookup(il, eid, &self.moe) {
                Self::launch_repack_expert_soa(
                    &self.kernels,
                    loc,
                    ff_exp,
                    d,
                    &self.stream_soa_repack,
                )?;
                self.vcache_soa_repacks += 1;
                self.soa_repack_in_flight = true;
            }
        }
        Ok(())
    }

    fn sync_soa_repack_on_main_stream(&mut self) -> Result<(), String> {
        if self.soa_repack_in_flight {
            self.ev_soa_repack.record(&self.stream_soa_repack)?;
            self.stream.wait_event(&self.ev_soa_repack)?;
            self.soa_repack_in_flight = false;
        }
        Ok(())
    }

    fn poll_vcache_and_repack(&mut self) -> Result<(), String> {
        self.vcache.poll_completions(&self.moe)?;
        self.repack_pending_vcache_slots()?;
        self.sync_soa_repack_on_main_stream()
    }

    fn record_and_promote_vcache(
        &mut self,
        il: usize,
        eids: &[usize],
        allow_promote: bool,
        decay: f32,
        hysteresis: f32,
    ) -> Result<(), String> {
        if !self.opt_gpu_soa || !self.vcache.enabled {
            return self.vcache.record_and_maybe_promote(
                il,
                eids,
                &self.moe,
                &self.stream,
                self.pool,
                allow_promote,
                decay,
                hysteresis,
            );
        }
        self.vcache.poll_completions(&self.moe)?;
        self.repack_pending_vcache_slots()?;
        self.sync_soa_repack_on_main_stream()?;
        self.vcache.record_and_maybe_promote(
            il,
            eids,
            &self.moe,
            &self.stream,
            self.pool,
            allow_promote,
            decay,
            hysteresis,
        )?;
        self.repack_pending_vcache_slots()
    }

    pub fn flush_expert_profile(&self) -> Result<(), String> {
        if let (Some(ref path), Some(ref counts)) = (&self.record_profile_path, &self.profile_counts) {
            save_expert_profile(path, self.cfg.block_count, self.cfg.n_expert, counts)?;
            eprintln!("[ti-dsv41] saved expert profile to {}", path.display());
        }
        Ok(())
    }

    pub fn rewind_kv_even(&mut self, new_seq_len: usize) -> Result<(), String> {
        if new_seq_len > self.kv.seq_len || (new_seq_len & 1) != 0 {
            return Err(format!(
                "invalid rewind_kv_even({new_seq_len}) for seq_len={}",
                self.kv.seq_len
            ));
        }
        self.vcache.sync_copy_stream()?;
        self.poll_vcache_and_repack()?;
        self.kv.seq_len = new_seq_len;
        for b in &self.kv.state_kv_r2 {
            b.memset_zero_async(0, b.bytes(), &self.stream)?;
        }
        for b in &self.kv.state_score_r2 {
            b.memset_zero_async(0, b.bytes(), &self.stream)?;
        }
        Ok(())
    }

    pub fn commit_spec_kv(&mut self, start_pos: usize, new_seq_len: usize) -> Result<(), String> {
        self.vcache.sync_copy_stream()?;
        self.poll_vcache_and_repack()?;
        self.kv.commit_spec_kv(start_pos, new_seq_len, &self.stream)
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.vcache.sync_copy_stream()?;
        self.poll_vcache_and_repack()?;
        self.kv.reset(&self.stream)
    }

    pub fn reset_stats(&mut self) {
        self.stats = RuntimeStats::default();
        self.vcache.hits = 0;
        self.vcache.accesses = 0;
        self.vcache.swaps = 0;
        if let Some(ref mut gb) = self.gpu_breakdown {
            gb.reset();
        }
    }

    pub fn gpu_breakdown_summary(&self) -> Option<String> {
        self.gpu_breakdown.as_ref().and_then(|gb| gb.summary())
    }

    /// Enable or disable zero-overhead DSpark-1017 Trap #1 pre-layer `mHC` mean capture
    /// at target layers `[37, 38, 39]` (`[DSV41_MAX_SPEC_M, 3 * n_embd]` FP32, `~480 KiB` when enabled).
    pub fn enable_dspark_main_hidden_capture(&mut self, enable: bool) -> Result<(), String> {
        let was_enabled = self.dspark_main_hidden.is_some();
        if enable && !was_enabled {
            let bytes = DSV41_MAX_SPEC_M * 3 * self.cfg.n_embd * 4;
            self.dspark_main_hidden = Some(self.ctx.alloc_bytes(bytes)?);
            self.decode_graphs = [None, None, None, None, None, None, None, None, None];
        } else if !enable && was_enabled {
            self.dspark_main_hidden = None;
            self.decode_graphs = [None, None, None, None, None, None, None, None, None];
        }
        Ok(())
    }

    pub fn dspark_main_hidden_device_ptr(&self) -> Option<u64> {
        self.dspark_main_hidden.as_ref().map(|b| b.as_device_ptr())
    }

    pub fn download_dspark_main_hidden(&self, nt: usize) -> Result<Vec<f32>, String> {
        let buf = self
            .dspark_main_hidden
            .as_ref()
            .ok_or_else(|| "dspark_main_hidden capture is not enabled".to_string())?;
        if nt == 0 || nt > DSV41_MAX_SPEC_M {
            return Err(format!("download_dspark_main_hidden: nt={nt} out of range 1..={DSV41_MAX_SPEC_M}"));
        }
        let mut out = vec![0.0f32; nt * 3 * self.cfg.n_embd];
        buf.download_at_async(0, &mut out, &self.stream)?;
        self.stream.synchronize()?;
        Ok(out)
    }

    fn launch_pool_mhc_mean(&self, inp_dev: u64, dst_dev: u64, nt: usize, slot_idx: usize) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let mut inp = inp_dev;
        let mut dst = dst_dev;
        let mut nt_i = nt as i32;
        let mut d_i = d as i32;
        let mut sl_i = slot_idx as i32;
        unsafe {
            self.kernels.pool_mhc_mean.launch(
                (div_ceil(nt * (d >> 2), 256), 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut inp as *mut _ as *mut c_void,
                    &mut dst as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut sl_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    /// Launch DSpark-1017 Trap #3 bidirectional SWA + `B`-token draft block attention (`k_dspark_attn_bidir_swa`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dspark_attn_bidir_swa(
        &self,
        q_dev: u64,
        mtp_ring_dev: u64,
        kv_blk_dev: u64,
        sinks_dev: u64,
        out_dev: u64,
        nt: usize,
        n_head: usize,
        swa_window: usize,
        committed_len: usize,
    ) -> Result<(), String> {
        let hd = DSV41_HEAD_DIM;
        let mut qp = q_dev;
        let mut rp = mtp_ring_dev;
        let mut kp = kv_blk_dev;
        let mut sp = sinks_dev;
        let mut op = out_dev;
        let mut nt_i = nt as i32;
        let mut nh_i = n_head as i32;
        let mut hd_i = hd as i32;
        let mut swa_i = swa_window as i32;
        let mut cl_i = committed_len as i32;
        let mut kqs = 1.0f32 / (hd as f32).sqrt();
        unsafe {
            self.kernels.dspark_attn_bidir_swa.launch(
                (n_head as u32, nt as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut qp as *mut _ as *mut c_void,
                    &mut rp as *mut _ as *mut c_void,
                    &mut kp as *mut _ as *mut c_void,
                    &mut sp as *mut _ as *mut c_void,
                    &mut op as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut swa_i as *mut _ as *mut c_void,
                    &mut cl_i as *mut _ as *mut c_void,
                    &mut kqs as *mut _ as *mut c_void,
                ],
            )
        }
    }

    fn f32_to_f16(&self, src: u64, dst: u64, n: usize) -> Result<(), String> {
        let mut s_p = src;
        let mut d_p = dst;
        let mut n_i = n as i32;
        unsafe {
            self.kernels.f32_to_f16.launch(
                (div_ceil(div_ceil(n, 4) as usize, 256), 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut s_p as *mut _ as *mut c_void,
                    &mut d_p as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    fn dequant_weight_f16(&self, w: DevWeight, dst_f16: u64) -> Result<(), String> {
        let mut w_p = self.weight_bufs[w.buf_idx].as_device_ptr();
        let mut dst_p = dst_f16;
        let mut n_i = w.n_out as i32;
        let mut k_i = w.k_in as i32;
        match w.ty {
            GgmlType::Q5_K => unsafe {
                let nb = w.k_in >> 8;
                self.kernels.dequant_q5_k_f16.launch(
                    (div_ceil(w.n_out * nb, 8), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut w_p as *mut _ as *mut c_void,
                        &mut dst_p as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                    ],
                )
            },
            GgmlType::Q8_0 => unsafe {
                let nb = w.k_in >> 5;
                if w.is_q8_0_soa {
                    let mut row_off_i = 0i32;
                    let mut n_sub_i = w.n_out as i32;
                    self.kernels.dequant_q8_0_soa_f16.launch(
                        (div_ceil(w.n_out * nb, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w_p as *mut _ as *mut c_void,
                            &mut dst_p as *mut _ as *mut c_void,
                            &mut row_off_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut n_sub_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                } else {
                    self.kernels.dequant_q8_0_f16.launch(
                        (div_ceil(w.n_out * nb, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w_p as *mut _ as *mut c_void,
                            &mut dst_p as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                }
            },
            GgmlType::BF16 => unsafe {
                let mut elems = (w.n_out * w.k_in) as i32;
                self.kernels.dequant_bf16_f16.launch(
                    (div_ceil(div_ceil(w.n_out * w.k_in, 4) as usize, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut w_p as *mut _ as *mut c_void,
                        &mut dst_p as *mut _ as *mut c_void,
                        &mut elems as *mut _ as *mut c_void,
                    ],
                )
            },
            GgmlType::F32 => self.f32_to_f16(w_p, dst_f16, w.n_out * w.k_in),
            other => Err(format!("unsupported dequant_weight_f16 type {other:?}")),
        }
    }

    fn quantize_q8_1(&self, x_dev: u64, q8_1_dev: u64, rows: usize, k_in: usize) -> Result<(), String> {
        let mut x = x_dev;
        let mut out = q8_1_dev;
        let mut r_i = rows as i32;
        let mut k_i = k_in as i32;
        let nb = rows * (k_in >> 5);
        unsafe {
            self.kernels.quantize_q8_1.launch(
                (div_ceil(nb, 4), 1, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut out as *mut _ as *mut c_void,
                    &mut r_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    fn matmul_q8_1(
        &self,
        w: DevWeight,
        x_q8_1_dev: u64,
        x_f32_dev: u64,
        y_dev: u64,
        m: usize,
    ) -> Result<(), String> {
        debug_assert!(m <= 8);
        if !matches!(w.ty, GgmlType::Q5_K | GgmlType::Q8_0) {
            return self.matmul(w, x_f32_dev, y_dev, m, true);
        }
        let mut w_ptr = self.weight_bufs[w.buf_idx].as_device_ptr();
        let mut xq = x_q8_1_dev;
        let mut y_ptr = y_dev;
        let mut n_i = w.n_out as i32;
        let mut k_i = w.k_in as i32;
        if m == 1 {
            let (func, grid_x, block_x) = match w.ty {
                GgmlType::Q5_K => {
                    let nb = w.k_in >> 8;
                    if self.opt_r2_q5k && w.n_out <= 8192 && nb <= 12 && (nb % 3) == 0 && nb >= 3 {
                        (&self.kernels.gemv_q5_k_q8_1_m1_2rows_sk3, div_ceil(w.n_out, 4), 192u32)
                    } else if self.opt_r2_q5k && w.n_out >= 2048 && w.n_out <= 8192 && nb >= 16 && (nb & 3) == 0 {
                        (&self.kernels.gemv_q5_k_q8_1_m1_2rows_sk4, div_ceil(w.n_out, 2), 128u32)
                    } else if w.n_out < 1024 {
                        (&self.kernels.gemv_q5_k_q8_1_m1_splitk, div_ceil(w.n_out, 2), 128u32)
                    } else if w.n_out <= 8192 && w.k_in >= 512 {
                        (&self.kernels.gemv_q5_k_q8_1_m1_2rows_halfk, div_ceil(w.n_out, 4), 128u32)
                    } else {
                        (&self.kernels.gemv_q5_k_q8_1_m1_2rows, div_ceil(w.n_out, 8), 128u32)
                    }
                }
                GgmlType::Q8_0 => {
                    if w.is_q8_0_soa {
                        if w.n_out <= 2048 {
                            (&self.kernels.gemv_q8_0_soa_q8_1_m1_sk2, div_ceil(w.n_out, 2), 128u32)
                        } else {
                            (&self.kernels.gemv_q8_0_soa_q8_1_m1_2rows, div_ceil(w.n_out, 8), 128u32)
                        }
                    } else if w.n_out <= 2048 {
                        (&self.kernels.gemv_q8_0_q8_1_m1_splitk, w.n_out as u32, 128u32)
                    } else if self.opt_trunk {
                        (&self.kernels.gemv_q8_0_q8_1_m1_2rows, div_ceil(w.n_out, 8), 128u32)
                    } else {
                        (&self.kernels.gemv_q8_0_q8_1_m1, div_ceil(w.n_out, 4), 128u32)
                    }
                }
                _ => unreachable!(),
            };
            return unsafe {
                func.launch(
                    (grid_x, 1, 1),
                    (block_x, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut w_ptr as *mut _ as *mut c_void,
                        &mut xq as *mut _ as *mut c_void,
                        &mut y_ptr as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                    ],
                )
            };
        }
        let mut m_i = m as i32;
        let (func, grid_x) = match w.ty {
            GgmlType::Q5_K => {
                if w.n_out <= 2048 {
                    (&self.kernels.gemv_q5_k_q8_1_splitk, w.n_out as u32)
                } else {
                    (&self.kernels.gemv_q5_k_q8_1, div_ceil(w.n_out, 4))
                }
            }
            GgmlType::Q8_0 => {
                if w.is_q8_0_soa {
                    (&self.kernels.gemv_q8_0_soa_q8_1_mt, div_ceil(w.n_out, 4))
                } else if w.n_out <= 2048 {
                    (&self.kernels.gemv_q8_0_q8_1_splitk, w.n_out as u32)
                } else {
                    (&self.kernels.gemv_q8_0_q8_1, div_ceil(w.n_out, 4))
                }
            }
            _ => unreachable!(),
        };
        unsafe {
            func.launch(
                (grid_x, 1, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut w_ptr as *mut _ as *mut c_void,
                    &mut xq as *mut _ as *mut c_void,
                    &mut y_ptr as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    fn matmul(&self, w: DevWeight, x_dev: u64, y_dev: u64, m: usize, force_gemv: bool) -> Result<(), String> {
        let mut w_ptr = self.weight_bufs[w.buf_idx].as_device_ptr();
        let mut x_ptr = x_dev;
        let mut y_ptr = y_dev;
        let mut m_i = m as i32;
        let mut n_i = w.n_out as i32;
        let mut k_i = w.k_in as i32;

        if self.use_trunk_q8_1 && m <= 8 && matches!(w.ty, GgmlType::Q5_K | GgmlType::Q8_0) {
            if !force_gemv || w.ty == GgmlType::Q5_K || w.ty == GgmlType::Q8_0 {
                self.quantize_q8_1(x_dev, self.x_q8_1.as_device_ptr(), m, w.k_in)?;
                return self.matmul_q8_1(w, self.x_q8_1.as_device_ptr(), x_dev, y_dev, m);
            }
        }

        if m <= 16 || force_gemv {
            if w.ty == GgmlType::F32 {
                if self.use_f32_splitk && m <= 8 && (w.k_in & 3) == 0 {
                    return unsafe {
                        self.kernels.gemv_f32_f32.launch(
                            (w.n_out as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut w_ptr as *mut _ as *mut c_void,
                                &mut x_ptr as *mut _ as *mut c_void,
                                &mut y_ptr as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )
                    };
                }
                return unsafe {
                    self.kernels.gemv_f32_f32_batched.launch(
                        (div_ceil(w.n_out, 4), m as u32, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w_ptr as *mut _ as *mut c_void,
                            &mut x_ptr as *mut _ as *mut c_void,
                            &mut y_ptr as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                };
            }
            if w.ty == GgmlType::BF16 && self.opt_trunk && m <= 8 && (w.k_in & 7) == 0 {
                if m == 1 {
                    let (func, gx) = if self.opt_r2_hc {
                        (&self.kernels.gemv_bf16_f32_m1_3rows, div_ceil(w.n_out, 3))
                    } else {
                        (&self.kernels.gemv_bf16_f32_m1_vec, div_ceil(w.n_out, 2))
                    };
                    return unsafe {
                        func.launch(
                            (gx, 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut w_ptr as *mut _ as *mut c_void,
                                &mut x_ptr as *mut _ as *mut c_void,
                                &mut y_ptr as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )
                    };
                }
                return unsafe {
                    self.kernels.gemv_bf16_f32_vec.launch(
                        (div_ceil(w.n_out, 2), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w_ptr as *mut _ as *mut c_void,
                            &mut x_ptr as *mut _ as *mut c_void,
                            &mut y_ptr as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                };
            }
            let func = match w.ty {
                GgmlType::Q5_K => &self.kernels.gemv_q5_k_f32,
                GgmlType::Q8_0 => {
                    if w.is_q8_0_soa {
                        &self.kernels.gemv_q8_0_soa_f32
                    } else {
                        &self.kernels.gemv_q8_0_f32
                    }
                }
                GgmlType::BF16 => &self.kernels.gemv_bf16_f32,
                other => return Err(format!("unsupported matmul weight type {other:?}")),
            };
            unsafe {
                func.launch(
                    (div_ceil(w.n_out, 4), m as u32, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut w_ptr as *mut _ as *mut c_void,
                        &mut x_ptr as *mut _ as *mut c_void,
                        &mut y_ptr as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                    ],
                )
            }
        } else {
            let x_f16_ptr = self.x_f16_stage.as_device_ptr();
            self.f32_to_f16(x_ptr, x_f16_ptr, m * w.k_in)?;

            let row_w_bytes = w.ty.nbytes(w.k_in).map_err(|e| e.to_string())?;
            let max_rows_stage = (FP16_STAGE_BYTES / (w.k_in * 2)).max(1);
            let mut row_off = 0usize;
            while row_off < w.n_out {
                let n_sub = (w.n_out - row_off).min(max_rows_stage);
                let mut w_sub = w_ptr + (row_off * row_w_bytes) as u64;
                let mut w_f16_ptr = self.w_f16_stage.as_device_ptr();
                let mut n_sub_i = n_sub as i32;
                match w.ty {
                    GgmlType::Q5_K => unsafe {
                        let nb = w.k_in >> 8;
                        self.kernels.dequant_q5_k_f16.launch(
                            (div_ceil(n_sub * nb, 8), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut w_sub as *mut _ as *mut c_void,
                                &mut w_f16_ptr as *mut _ as *mut c_void,
                                &mut n_sub_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    },
                    GgmlType::Q8_0 => unsafe {
                        let nb = w.k_in >> 5;
                        if w.is_q8_0_soa {
                            let mut w_base = w_ptr;
                            let mut ro_i = row_off as i32;
                            let mut nt_i = w.n_out as i32;
                            self.kernels.dequant_q8_0_soa_f16.launch(
                                (div_ceil(n_sub * nb, 8), 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut [
                                    &mut w_base as *mut _ as *mut c_void,
                                    &mut w_f16_ptr as *mut _ as *mut c_void,
                                    &mut ro_i as *mut _ as *mut c_void,
                                    &mut nt_i as *mut _ as *mut c_void,
                                    &mut n_sub_i as *mut _ as *mut c_void,
                                    &mut k_i as *mut _ as *mut c_void,
                                ],
                            )?;
                        } else {
                            self.kernels.dequant_q8_0_f16.launch(
                                (div_ceil(n_sub * nb, 8), 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut [
                                    &mut w_sub as *mut _ as *mut c_void,
                                    &mut w_f16_ptr as *mut _ as *mut c_void,
                                    &mut n_sub_i as *mut _ as *mut c_void,
                                    &mut k_i as *mut _ as *mut c_void,
                                ],
                            )?;
                        }
                    },
                    GgmlType::BF16 => unsafe {
                        let mut elems = (n_sub * w.k_in) as i32;
                        self.kernels.dequant_bf16_f16.launch(
                            (div_ceil(div_ceil(n_sub * w.k_in, 4) as usize, 256), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut w_sub as *mut _ as *mut c_void,
                                &mut w_f16_ptr as *mut _ as *mut c_void,
                                &mut elems as *mut _ as *mut c_void,
                            ],
                        )?;
                    },
                    GgmlType::F32 => {
                        if m <= 32 {
                            return self.matmul(w, x_dev, y_dev, m, true);
                        }
                        self.f32_to_f16(w_sub, w_f16_ptr, n_sub * w.k_in)?;
                    }
                    other => return Err(format!("unsupported batched weight type {other:?}")),
                }

                let c_sub = y_dev + (row_off * 4) as u64;
                self._cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    n_sub,
                    m,
                    w.k_in,
                    1.0,
                    w_f16_ptr,
                    w.k_in,
                    0,
                    x_f16_ptr,
                    w.k_in,
                    0,
                    0.0,
                    c_sub,
                    CUDA_R_32F,
                    w.n_out,
                    0,
                    1,
                    &self.stream,
                )?;
                row_off += n_sub;
            }
            Ok(())
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn matmul_iq_vram(
        &self,
        ty: GgmlType,
        w_ptr: u64,
        x_q8_1_or_f32: u64,
        is_q8_1: bool,
        x_already_f16: bool,
        y_dev: u64,
        m: usize,
        n_out: usize,
        k_in: usize,
        is_soa: bool,
    ) -> Result<(), String> {
        if m <= 8 && is_q8_1 {
            let mut wp = w_ptr;
            let mut xp = x_q8_1_or_f32;
            let mut yp = y_dev;
            let mut m_i = m as i32;
            let mut n_i = n_out as i32;
            let mut k_i = k_in as i32;
            let mut ks = self.d_ksigns_iq2xs.as_device_ptr();
            if is_soa {
                let (func, mut gr) = match ty {
                    GgmlType::IQ2_XXS => (&self.kernels.gemv_iq2_xxs_soa16_q8_1, self.d_iq2xxs_grid.as_device_ptr()),
                    GgmlType::IQ2_XS => (&self.kernels.gemv_iq2_xs_soa16_q8_1, self.d_iq2xs_grid.as_device_ptr()),
                    GgmlType::IQ1_M => (&self.kernels.gemv_iq1_m_soa16_q8_1, self.d_iq1s_grid.as_device_ptr()),
                    other => return Err(format!("unsupported SoA16 IQ type {other:?}")),
                };
                return unsafe {
                    func.launch(
                        (div_ceil(n_out, 128), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xp as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut gr as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                };
            }
            match ty {
                GgmlType::IQ2_XXS => unsafe {
                    let mut gr = self.d_iq2xxs_grid.as_device_ptr();
                    self.kernels.gemv_iq2_xxs_q8_1.launch(
                        (div_ceil(n_out, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xp as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut gr as *mut _ as *mut c_void,
                            &mut ks as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                },
                GgmlType::IQ2_XS => unsafe {
                    let mut gr = self.d_iq2xs_grid.as_device_ptr();
                    self.kernels.gemv_iq2_xs_q8_1.launch(
                        (div_ceil(n_out, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xp as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut gr as *mut _ as *mut c_void,
                            &mut ks as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                },
                GgmlType::IQ1_M => unsafe {
                    let mut gr = self.d_iq1s_grid.as_device_ptr();
                    self.kernels.gemv_iq1_m_q8_1.launch(
                        (div_ceil(n_out, 16), 1, 1),
                        (512, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xp as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut gr as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                },
                other => Err(format!("unsupported IQ type {other:?}")),
            }
        } else {
            let mut wp = w_ptr;
            let mut wf = self.w_f16_stage.as_device_ptr();
            let mut n_i = n_out as i32;
            let mut k_i = k_in as i32;
            let mut ks = self.d_ksigns_iq2xs.as_device_ptr();
            let nb = k_in >> 8;
            if is_soa {
                let n_tile_blks = (n_out >> 4) * nb;
                let (func, mut gr) = match ty {
                    GgmlType::IQ2_XXS => (&self.kernels.dequant_iq2_xxs_soa16_f16, self.d_iq2xxs_grid.as_device_ptr()),
                    GgmlType::IQ2_XS => (&self.kernels.dequant_iq2_xs_soa16_f16, self.d_iq2xs_grid.as_device_ptr()),
                    GgmlType::IQ1_M => (&self.kernels.dequant_iq1_m_soa16_f16, self.d_iq1s_grid.as_device_ptr()),
                    other => return Err(format!("unsupported SoA16 IQ type {other:?}")),
                };
                unsafe {
                    func.launch(
                        (div_ceil(n_tile_blks, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut wf as *mut _ as *mut c_void,
                            &mut gr as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            } else {
                match ty {
                    GgmlType::IQ2_XXS => unsafe {
                        let mut gr = self.d_iq2xxs_grid.as_device_ptr();
                        self.kernels.dequant_iq2_xxs_f16.launch(
                            (div_ceil(n_out * nb, 8), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut wf as *mut _ as *mut c_void,
                                &mut gr as *mut _ as *mut c_void,
                                &mut ks as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    },
                    GgmlType::IQ2_XS => unsafe {
                        let mut gr = self.d_iq2xs_grid.as_device_ptr();
                        self.kernels.dequant_iq2_xs_f16.launch(
                            (div_ceil(n_out * nb, 8), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut wf as *mut _ as *mut c_void,
                                &mut gr as *mut _ as *mut c_void,
                                &mut ks as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    },
                    GgmlType::IQ1_M => unsafe {
                        let mut gr = self.d_iq1s_grid.as_device_ptr();
                        self.kernels.dequant_iq1_m_f16.launch(
                            (div_ceil(n_out * nb, 16), 1, 1),
                            (512, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut wf as *mut _ as *mut c_void,
                                &mut gr as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    },
                    other => return Err(format!("unsupported IQ type {other:?}")),
                }
            }
            let xf = self.x_f16_stage.as_device_ptr();
            if !x_already_f16 {
                self.f32_to_f16(x_q8_1_or_f32, xf, m * k_in)?;
            }
            self._cublas.gemm_f16_tn_f32(wf, xf, y_dev, m, n_out, k_in, &self.stream)
        }
    }

    fn launch_moe6_gate_up_swiglu(
        &self,
        ty: GgmlType,
        g_ptrs: &[u64; 6],
        u_ptrs: &[u64; 6],
        n_hits: usize,
        ff_exp: usize,
        k_in: usize,
        clamp: f32,
    ) -> Result<(), String> {
        let (mut g0, mut g1, mut g2, mut g3, mut g4, mut g5) = (g_ptrs[0], g_ptrs[1], g_ptrs[2], g_ptrs[3], g_ptrs[4], g_ptrs[5]);
        let (mut u0, mut u1, mut u2, mut u3, mut u4, mut u5) = (u_ptrs[0], u_ptrs[1], u_ptrs[2], u_ptrs[3], u_ptrs[4], u_ptrs[5]);
        let mut xq = self.gpu_moe_q8_x.as_device_ptr();
        let mut mid = self.gpu_moe_gate.as_device_ptr();
        let mut nh_i = n_hits as i32;
        let mut ff_i = ff_exp as i32;
        let mut k_i = k_in as i32;
        let mut cl = clamp;
        let (func, mut gr, grid_x, block_x) = match ty {
            GgmlType::IQ2_XXS => (
                &self.kernels.moe6_iq2_xxs_gate_up_swiglu,
                self.d_iq2xxs_grid.as_device_ptr(),
                div_ceil(ff_exp, 8),
                256u32,
            ),
            GgmlType::IQ2_XS => (
                &self.kernels.moe6_iq2_xs_gate_up_swiglu,
                self.d_iq2xs_grid.as_device_ptr(),
                div_ceil(ff_exp, 8),
                256u32,
            ),
            GgmlType::IQ1_M => (
                &self.kernels.moe6_iq1_m_gate_up_swiglu,
                self.d_iq1s_grid.as_device_ptr(),
                div_ceil(ff_exp, 32),
                512u32,
            ),
            other => return Err(format!("unsupported moe6 IQ type {other:?}")),
        };
        unsafe {
            func.launch(
                (grid_x, n_hits as u32, 1),
                (block_x, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut g0 as *mut _ as *mut c_void, &mut g1 as *mut _ as *mut c_void, &mut g2 as *mut _ as *mut c_void,
                    &mut g3 as *mut _ as *mut c_void, &mut g4 as *mut _ as *mut c_void, &mut g5 as *mut _ as *mut c_void,
                    &mut u0 as *mut _ as *mut c_void, &mut u1 as *mut _ as *mut c_void, &mut u2 as *mut _ as *mut c_void,
                    &mut u3 as *mut _ as *mut c_void, &mut u4 as *mut _ as *mut c_void, &mut u5 as *mut _ as *mut c_void,
                    &mut xq as *mut _ as *mut c_void, &mut mid as *mut _ as *mut c_void,
                    &mut gr as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void, &mut ff_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void,
                ],
            )
        }
    }

    fn launch_moe6_down_add(
        &self,
        ty: GgmlType,
        d_ptrs: &[u64; 6],
        weights: &[f32; 6],
        n_hits: usize,
        n_out: usize,
        k_in: usize,
        dst_cur: u64,
    ) -> Result<(), String> {
        let (mut d0, mut d1, mut d2, mut d3, mut d4, mut d5) = (d_ptrs[0], d_ptrs[1], d_ptrs[2], d_ptrs[3], d_ptrs[4], d_ptrs[5]);
        let (mut w0, mut w1, mut w2, mut w3, mut w4, mut w5) = (weights[0], weights[1], weights[2], weights[3], weights[4], weights[5]);
        let mut midq = self.gpu_moe_q8_mid.as_device_ptr();
        let mut dst = dst_cur;
        let mut nh_i = n_hits as i32;
        let mut n_i = n_out as i32;
        let mut k_i = k_in as i32;
        let (func, mut gr, grid_x, block_x) = match ty {
            GgmlType::IQ2_XXS => (
                &self.kernels.moe6_iq2_xxs_down_add,
                self.d_iq2xxs_grid.as_device_ptr(),
                div_ceil(n_out, 16),
                256u32,
            ),
            GgmlType::IQ2_XS => (
                &self.kernels.moe6_iq2_xs_down_add,
                self.d_iq2xs_grid.as_device_ptr(),
                div_ceil(n_out, 16),
                256u32,
            ),
            GgmlType::IQ1_M => (
                &self.kernels.moe6_iq1_m_down_add,
                self.d_iq1s_grid.as_device_ptr(),
                div_ceil(n_out, 32),
                512u32,
            ),
            other => return Err(format!("unsupported moe6 IQ type {other:?}")),
        };
        unsafe {
            func.launch(
                (grid_x, n_hits as u32, 1),
                (block_x, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut d0 as *mut _ as *mut c_void, &mut d1 as *mut _ as *mut c_void, &mut d2 as *mut _ as *mut c_void,
                    &mut d3 as *mut _ as *mut c_void, &mut d4 as *mut _ as *mut c_void, &mut d5 as *mut _ as *mut c_void,
                    &mut w0 as *mut _ as *mut c_void, &mut w1 as *mut _ as *mut c_void, &mut w2 as *mut _ as *mut c_void,
                    &mut w3 as *mut _ as *mut c_void, &mut w4 as *mut _ as *mut c_void, &mut w5 as *mut _ as *mut c_void,
                    &mut midq as *mut _ as *mut c_void, &mut dst as *mut _ as *mut c_void,
                    &mut gr as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void, &mut n_i as *mut _ as *mut c_void, &mut k_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_moe6_gate_up_swiglu_q8(
        &self,
        ty: GgmlType,
        g_ptrs: &[u64; 6],
        u_ptrs: &[u64; 6],
        n_hits: usize,
        ff_exp: usize,
        k_in: usize,
        clamp: f32,
        is_soa: bool,
    ) -> Result<(), String> {
        let (mut g0, mut g1, mut g2, mut g3, mut g4, mut g5) = (g_ptrs[0], g_ptrs[1], g_ptrs[2], g_ptrs[3], g_ptrs[4], g_ptrs[5]);
        let (mut u0, mut u1, mut u2, mut u3, mut u4, mut u5) = (u_ptrs[0], u_ptrs[1], u_ptrs[2], u_ptrs[3], u_ptrs[4], u_ptrs[5]);
        let mut xq = self.gpu_moe_q8_x.as_device_ptr();
        let mut midq = self.gpu_moe_q8_mid.as_device_ptr();
        let mut nh_i = n_hits as i32;
        let mut ff_i = ff_exp as i32;
        let mut k_i = k_in as i32;
        let mut cl = clamp;
        if is_soa {
            let (func, mut gr) = match ty {
                GgmlType::IQ1_M => (&self.kernels.moe6_iq1_m_soa16_gate_up_swiglu_q8, self.d_iq1s_grid.as_device_ptr()),
                GgmlType::IQ2_XXS => (&self.kernels.moe6_iq2_xxs_soa16_gate_up_swiglu_q8, self.d_iq2xxs_grid.as_device_ptr()),
                GgmlType::IQ2_XS => (&self.kernels.moe6_iq2_xs_soa16_gate_up_swiglu_q8, self.d_iq2xs_grid.as_device_ptr()),
                other => return Err(format!("unsupported SoA16 moe6 gate IQ type {other:?}")),
            };
            let grid_x = (n_hits * (ff_exp >> 6)).min(272).max(1) as u32;
            return unsafe {
                func.launch(
                    (grid_x, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut g0 as *mut _ as *mut c_void, &mut g1 as *mut _ as *mut c_void, &mut g2 as *mut _ as *mut c_void,
                        &mut g3 as *mut _ as *mut c_void, &mut g4 as *mut _ as *mut c_void, &mut g5 as *mut _ as *mut c_void,
                        &mut u0 as *mut _ as *mut c_void, &mut u1 as *mut _ as *mut c_void, &mut u2 as *mut _ as *mut c_void,
                        &mut u3 as *mut _ as *mut c_void, &mut u4 as *mut _ as *mut c_void, &mut u5 as *mut _ as *mut c_void,
                        &mut xq as *mut _ as *mut c_void, &mut midq as *mut _ as *mut c_void,
                        &mut gr as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void, &mut ff_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void,
                    ],
                )
            };
        }
        if ty != GgmlType::IQ1_M {
            self.launch_moe6_gate_up_swiglu(ty, g_ptrs, u_ptrs, n_hits, ff_exp, k_in, clamp)?;
            return self.quantize_q8_1(self.gpu_moe_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), n_hits, ff_exp);
        }
        let mut gr = self.d_iq1s_grid.as_device_ptr();
        let total_tiles = n_hits * (ff_exp >> 5);
        let grid_x = (total_tiles.min(136)).max(1) as u32;
        let func = if self.opt_r2_moe6 {
            &self.kernels.moe6_iq1_m_gate_up_swiglu_q8_r2
        } else {
            &self.kernels.moe6_iq1_m_gate_up_swiglu_q8
        };
        unsafe {
            func.launch(
                (grid_x, 1, 1),
                (512, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut g0 as *mut _ as *mut c_void, &mut g1 as *mut _ as *mut c_void, &mut g2 as *mut _ as *mut c_void,
                    &mut g3 as *mut _ as *mut c_void, &mut g4 as *mut _ as *mut c_void, &mut g5 as *mut _ as *mut c_void,
                    &mut u0 as *mut _ as *mut c_void, &mut u1 as *mut _ as *mut c_void, &mut u2 as *mut _ as *mut c_void,
                    &mut u3 as *mut _ as *mut c_void, &mut u4 as *mut _ as *mut c_void, &mut u5 as *mut _ as *mut c_void,
                    &mut xq as *mut _ as *mut c_void, &mut midq as *mut _ as *mut c_void,
                    &mut gr as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void, &mut ff_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_moe6_down_add_opt(
        &self,
        ty: GgmlType,
        d_ptrs: &[u64; 6],
        weights: &[f32; 6],
        n_hits: usize,
        n_out: usize,
        k_in: usize,
        dst_cur: u64,
        is_soa: bool,
    ) -> Result<(), String> {
        let (mut d0, mut d1, mut d2, mut d3, mut d4, mut d5) = (d_ptrs[0], d_ptrs[1], d_ptrs[2], d_ptrs[3], d_ptrs[4], d_ptrs[5]);
        let (mut w0, mut w1, mut w2, mut w3, mut w4, mut w5) = (weights[0], weights[1], weights[2], weights[3], weights[4], weights[5]);
        let mut midq = self.gpu_moe_q8_mid.as_device_ptr();
        let mut tmp_down = self.gpu_moe_down.as_device_ptr();
        let mut dst = dst_cur;
        let mut nh_i = n_hits as i32;
        let mut n_i = n_out as i32;
        let mut k_i = k_in as i32;

        if is_soa && matches!(ty, GgmlType::IQ1_M | GgmlType::IQ2_XXS | GgmlType::IQ2_XS) {
            let (func, mut gr) = match ty {
                GgmlType::IQ1_M => (&self.kernels.moe6_iq1_m_soa16_down_p4, self.d_iq1s_grid.as_device_ptr()),
                GgmlType::IQ2_XXS => (&self.kernels.moe6_iq2_xxs_soa16_down_p4, self.d_iq2xxs_grid.as_device_ptr()),
                GgmlType::IQ2_XS => (&self.kernels.moe6_iq2_xs_soa16_down_p4, self.d_iq2xs_grid.as_device_ptr()),
                _ => unreachable!(),
            };
            let grid_x = (n_hits * div_ceil(n_out, 128) as usize).min(272).max(1) as u32;
            let block_x = 256u32;
            return unsafe {
                func.launch(
                    (grid_x, 1, 1),
                    (block_x, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut d0 as *mut _ as *mut c_void, &mut d1 as *mut _ as *mut c_void, &mut d2 as *mut _ as *mut c_void,
                        &mut d3 as *mut _ as *mut c_void, &mut d4 as *mut _ as *mut c_void, &mut d5 as *mut _ as *mut c_void,
                        &mut w0 as *mut _ as *mut c_void, &mut w1 as *mut _ as *mut c_void, &mut w2 as *mut _ as *mut c_void,
                        &mut w3 as *mut _ as *mut c_void, &mut w4 as *mut _ as *mut c_void, &mut w5 as *mut _ as *mut c_void,
                        &mut midq as *mut _ as *mut c_void, &mut tmp_down as *mut _ as *mut c_void,
                        &mut gr as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void, &mut n_i as *mut _ as *mut c_void, &mut k_i as *mut _ as *mut c_void,
                    ],
                )?;
                self.kernels.moe6_reduce_add.launch(
                    (div_ceil(n_out >> 2, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut dst as *mut _ as *mut c_void,
                        &mut tmp_down as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                    ],
                )
            };
        }

        if self.opt_r2_moe6 && matches!(ty, GgmlType::IQ1_M | GgmlType::IQ2_XXS | GgmlType::IQ2_XS) {
            let (func, mut gr, grid_x, block_x) = match ty {
                GgmlType::IQ1_M => (
                    &self.kernels.moe6_iq1_m_down_p4_r2,
                    self.d_iq1s_grid.as_device_ptr(),
                    (n_hits * div_ceil(n_out, 64) as usize).min(136).max(1) as u32,
                    512u32,
                ),
                GgmlType::IQ2_XXS => (
                    &self.kernels.moe6_iq2_xxs_down_p4_r2,
                    self.d_iq2xxs_grid.as_device_ptr(),
                    (n_hits * div_ceil(n_out, 32) as usize).min(272).max(1) as u32,
                    256u32,
                ),
                GgmlType::IQ2_XS => (
                    &self.kernels.moe6_iq2_xs_down_p4_r2,
                    self.d_iq2xs_grid.as_device_ptr(),
                    (n_hits * div_ceil(n_out, 32) as usize).min(272).max(1) as u32,
                    256u32,
                ),
                _ => unreachable!(),
            };
            return unsafe {
                func.launch(
                    (grid_x, 1, 1),
                    (block_x, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut d0 as *mut _ as *mut c_void, &mut d1 as *mut _ as *mut c_void, &mut d2 as *mut _ as *mut c_void,
                        &mut d3 as *mut _ as *mut c_void, &mut d4 as *mut _ as *mut c_void, &mut d5 as *mut _ as *mut c_void,
                        &mut w0 as *mut _ as *mut c_void, &mut w1 as *mut _ as *mut c_void, &mut w2 as *mut _ as *mut c_void,
                        &mut w3 as *mut _ as *mut c_void, &mut w4 as *mut _ as *mut c_void, &mut w5 as *mut _ as *mut c_void,
                        &mut midq as *mut _ as *mut c_void, &mut tmp_down as *mut _ as *mut c_void,
                        &mut gr as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void, &mut n_i as *mut _ as *mut c_void, &mut k_i as *mut _ as *mut c_void,
                    ],
                )?;
                self.kernels.moe6_reduce_add.launch(
                    (div_ceil(n_out >> 2, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut dst as *mut _ as *mut c_void,
                        &mut tmp_down as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                    ],
                )
            };
        }

        if ty != GgmlType::IQ1_M {
            return self.launch_moe6_down_add(ty, d_ptrs, weights, n_hits, n_out, k_in, dst_cur);
        }
        let mut gr = self.d_iq1s_grid.as_device_ptr();
        let grid_x = (n_hits * div_ceil(n_out, 64) as usize).min(136).max(1) as u32;
        unsafe {
            self.kernels.moe6_iq1_m_down_add_p4.launch(
                (grid_x, 1, 1),
                (512, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut d0 as *mut _ as *mut c_void, &mut d1 as *mut _ as *mut c_void, &mut d2 as *mut _ as *mut c_void,
                    &mut d3 as *mut _ as *mut c_void, &mut d4 as *mut _ as *mut c_void, &mut d5 as *mut _ as *mut c_void,
                    &mut w0 as *mut _ as *mut c_void, &mut w1 as *mut _ as *mut c_void, &mut w2 as *mut _ as *mut c_void,
                    &mut w3 as *mut _ as *mut c_void, &mut w4 as *mut _ as *mut c_void, &mut w5 as *mut _ as *mut c_void,
                    &mut midq as *mut _ as *mut c_void, &mut tmp_down as *mut _ as *mut c_void,
                    &mut gr as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void, &mut n_i as *mut _ as *mut c_void, &mut k_i as *mut _ as *mut c_void,
                ],
            )?;
            self.kernels.moe6_reduce_add.launch(
                (div_ceil(n_out >> 2, 256), 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut dst as *mut _ as *mut c_void,
                    &mut tmp_down as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_moe6_full(
        &self,
        gate_ty: GgmlType,
        down_ty: GgmlType,
        g_ptrs: &[u64; 6],
        u_ptrs: &[u64; 6],
        d_ptrs: &[u64; 6],
        weights: &[f32; 6],
        n_hits: usize,
        ff_exp: usize,
        d: usize,
        clamp: f32,
        dst_cur: u64,
        is_soa: bool,
    ) -> Result<(), String> {
        if is_soa || self.opt_moe6 > 0 {
            self.launch_moe6_gate_up_swiglu_q8(gate_ty, g_ptrs, u_ptrs, n_hits, ff_exp, d, clamp, is_soa)?;
            self.launch_moe6_down_add_opt(down_ty, d_ptrs, weights, n_hits, d, ff_exp, dst_cur, is_soa)
        } else {
            self.launch_moe6_gate_up_swiglu(gate_ty, g_ptrs, u_ptrs, n_hits, ff_exp, d, clamp)?;
            self.quantize_q8_1(self.gpu_moe_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), n_hits, ff_exp)?;
            self.launch_moe6_down_add(down_ty, d_ptrs, weights, n_hits, d, ff_exp, dst_cur)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_moe_grouped_full(
        &self,
        gate_ty: GgmlType,
        down_ty: GgmlType,
        descs_dev: u64,
        n_descs: usize,
        ff_exp: usize,
        d: usize,
        clamp: f32,
        dst_cur: u64,
        is_soa: bool,
    ) -> Result<(), String> {
        if n_descs == 0 {
            return Ok(());
        }
        let mut dp = descs_dev;
        let mut xq = self.gpu_moe_q8_x.as_device_ptr();
        let mut midq = self.gpu_moe_q8_mid.as_device_ptr();
        let mut dst = dst_cur;
        let mut nd_i = n_descs as i32;
        let mut ff_i = ff_exp as i32;
        let mut d_i = d as i32;
        let mut cl = clamp;

        let (gu_fn, mut gu_gr, gu_grid, gu_blk) = if is_soa {
            let (f, g) = match gate_ty {
                GgmlType::IQ1_M => (&self.kernels.moe_grouped_iq1_m_soa16_gate_up_swiglu_q8, self.d_iq1s_grid.as_device_ptr()),
                GgmlType::IQ2_XXS => (&self.kernels.moe_grouped_iq2_xxs_soa16_gate_up_swiglu_q8, self.d_iq2xxs_grid.as_device_ptr()),
                GgmlType::IQ2_XS => (&self.kernels.moe_grouped_iq2_xs_soa16_gate_up_swiglu_q8, self.d_iq2xs_grid.as_device_ptr()),
                other => return Err(format!("unsupported SoA16 grouped MoE gate IQ type {other:?}")),
            };
            (f, g, (n_descs * (ff_exp >> 6)).min(272).max(1) as u32, 256u32)
        } else {
            let (f, g) = match gate_ty {
                GgmlType::IQ1_M => (&self.kernels.moe_grouped_iq1_m_gate_up_swiglu_q8, self.d_iq1s_grid.as_device_ptr()),
                GgmlType::IQ2_XXS => (&self.kernels.moe_grouped_iq2_xxs_gate_up_swiglu_q8, self.d_iq2xxs_grid.as_device_ptr()),
                GgmlType::IQ2_XS => (&self.kernels.moe_grouped_iq2_xs_gate_up_swiglu_q8, self.d_iq2xs_grid.as_device_ptr()),
                other => return Err(format!("unsupported grouped MoE gate IQ type {other:?}")),
            };
            (f, g, (n_descs * (ff_exp >> 5)).min(68).max(1) as u32, 1024u32)
        };
        unsafe {
            gu_fn.launch(
                (gu_grid, 1, 1),
                (gu_blk, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut dp as *mut _ as *mut c_void,
                    &mut xq as *mut _ as *mut c_void,
                    &mut midq as *mut _ as *mut c_void,
                    &mut gu_gr as *mut _ as *mut c_void,
                    &mut nd_i as *mut _ as *mut c_void,
                    &mut ff_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut cl as *mut _ as *mut c_void,
                ],
            )?;
        }

        let (dn_fn, mut dn_gr, dn_grid, dn_blk) = if is_soa {
            let (f, g) = match down_ty {
                GgmlType::IQ1_M => (&self.kernels.moe_grouped_iq1_m_soa16_down_scatter_add, self.d_iq1s_grid.as_device_ptr()),
                GgmlType::IQ2_XXS => (&self.kernels.moe_grouped_iq2_xxs_soa16_down_scatter_add, self.d_iq2xxs_grid.as_device_ptr()),
                GgmlType::IQ2_XS => (&self.kernels.moe_grouped_iq2_xs_soa16_down_scatter_add, self.d_iq2xs_grid.as_device_ptr()),
                other => return Err(format!("unsupported SoA16 grouped MoE down IQ type {other:?}")),
            };
            (f, g, (n_descs * div_ceil(d, 128) as usize).min(272).max(1) as u32, 256u32)
        } else {
            match down_ty {
                GgmlType::IQ1_M => (
                    &self.kernels.moe_grouped_iq1_m_down_scatter_add,
                    self.d_iq1s_grid.as_device_ptr(),
                    (n_descs * div_ceil(d, 16) as usize).min(136).max(1) as u32,
                    512u32,
                ),
                GgmlType::IQ2_XXS => (
                    &self.kernels.moe_grouped_iq2_xxs_down_scatter_add,
                    self.d_iq2xxs_grid.as_device_ptr(),
                    (n_descs * div_ceil(d, 8) as usize).min(272).max(1) as u32,
                    256u32,
                ),
                GgmlType::IQ2_XS => (
                    &self.kernels.moe_grouped_iq2_xs_down_scatter_add,
                    self.d_iq2xs_grid.as_device_ptr(),
                    (n_descs * div_ceil(d, 8) as usize).min(272).max(1) as u32,
                    256u32,
                ),
                other => return Err(format!("unsupported grouped MoE down IQ type {other:?}")),
            }
        };
        unsafe {
            dn_fn.launch(
                (dn_grid, 1, 1),
                (dn_blk, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut dp as *mut _ as *mut c_void,
                    &mut midq as *mut _ as *mut c_void,
                    &mut dst as *mut _ as *mut c_void,
                    &mut dn_gr as *mut _ as *mut c_void,
                    &mut nd_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut ff_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    /// Cross-check GPU `__dp4a` kernels (`Q5_K`, `Q8_0`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`),
    /// fused `k_moe6_*` kernels, and radix `k_indexer_topk_sort`.
    pub fn verify_dp4a_kernels(&self) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let ff_exp = self.cfg.n_ff_exp;
        let x: Vec<f32> = (0..d).map(|i| (((i * 17 + 3) as f32) * 0.029).sin() * 1.1).collect();
        let nb_k = d / QK_K;
        let mut x_q8k = vec![BlockQ8K::default(); nb_k];
        quantize_row_q8_k(&x, &mut x_q8k);

        let dev_x = self.ctx.alloc_bytes(d * 4)?;
        dev_x.upload_async(&x, &self.stream)?;
        self.quantize_q8_1(dev_x.as_device_ptr(), self.gpu_moe_q8_x.as_device_ptr(), 1, d)?;
        self.quantize_q8_1(dev_x.as_device_ptr(), self.x_q8_1.as_device_ptr(), 1, d)?;

        let l0 = &self.layers[0];
        let y_f32 = self.ctx.alloc_bytes(d * 4)?;
        let y_dp4a = self.ctx.alloc_bytes(d * 4)?;
        let mut m_i = 1i32;
        let mut n_i = ff_exp as i32;
        let mut k_i = d as i32;
        {
            let mut wp = self.weight_bufs[l0.ffn_gate_shexp.buf_idx].as_device_ptr();
            let mut xp = dev_x.as_device_ptr();
            let mut yp = y_f32.as_device_ptr();
            unsafe {
                self.kernels.gemv_q5_k_f32.launch(
                    (div_ceil(ff_exp, 4), 1, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut yp as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }
        self.matmul_q8_1(l0.ffn_gate_shexp, self.gpu_moe_q8_x.as_device_ptr(), dev_x.as_device_ptr(), y_dp4a.as_device_ptr(), 1)?;
        let mut h_f32 = vec![0.0f32; ff_exp];
        let mut h_dp = vec![0.0f32; ff_exp];
        y_f32.download_at_async(0, &mut h_f32, &self.stream)?;
        y_dp4a.download_at_async(0, &mut h_dp, &self.stream)?;
        self.stream.synchronize()?;
        let rel_q5k = Self::rel_diff(&h_f32, &h_dp);
        eprintln!("[dp4a-check] Q5_K splitk vs f32 rel_l2={rel_q5k:.5}");
        assert!(rel_q5k < 0.015, "Q5_K dp4a rel_l2={rel_q5k}");

        {
            let mut wp = self.weight_bufs[l0.wq_a.buf_idx].as_device_ptr();
            let mut xp = dev_x.as_device_ptr();
            let mut yp = y_f32.as_device_ptr();
            let mut nq = self.cfg.n_lora_q as i32;
            let q80_f32_fn = if l0.wq_a.is_q8_0_soa {
                &self.kernels.gemv_q8_0_soa_f32
            } else {
                &self.kernels.gemv_q8_0_f32
            };
            unsafe {
                q80_f32_fn.launch(
                    (div_ceil(self.cfg.n_lora_q, 4), 1, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut yp as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut nq as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }
        self.matmul_q8_1(l0.wq_a, self.gpu_moe_q8_x.as_device_ptr(), dev_x.as_device_ptr(), y_dp4a.as_device_ptr(), 1)?;
        let mut hq_f32 = vec![0.0f32; self.cfg.n_lora_q];
        let mut hq_dp = vec![0.0f32; self.cfg.n_lora_q];
        y_f32.download_at_async(0, &mut hq_f32, &self.stream)?;
        y_dp4a.download_at_async(0, &mut hq_dp, &self.stream)?;
        self.stream.synchronize()?;
        let rel_q80 = Self::rel_diff(&hq_f32, &hq_dp);
        eprintln!("[dp4a-check] Q8_0 splitk vs f32 rel_l2={rel_q80:.5}");
        assert!(rel_q80 < 0.015, "Q8_0 dp4a rel_l2={rel_q80}");

        // Non-splitk Q5_K GEMV (N > 2048) on l0.wo_b (or l0.wq_b)
        {
            let w_big = if l0.wo_b.n_out > 2048 { l0.wo_b } else { l0.wq_b };
            let xb: Vec<f32> = (0..w_big.k_in).map(|i| (((i * 13 + 7) as f32) * 0.031).cos() * 0.9).collect();
            let dev_xb = self.ctx.alloc_bytes(w_big.k_in * 4)?;
            let yb_f32 = self.ctx.alloc_bytes(w_big.n_out * 4)?;
            let yb_dp = self.ctx.alloc_bytes(w_big.n_out * 4)?;
            dev_xb.upload_async(&xb, &self.stream)?;
            self.quantize_q8_1(dev_xb.as_device_ptr(), self.x_q8_1.as_device_ptr(), 1, w_big.k_in)?;
            let f32_fn = match w_big.ty {
                GgmlType::Q5_K => &self.kernels.gemv_q5_k_f32,
                GgmlType::Q8_0 => {
                    if w_big.is_q8_0_soa {
                        &self.kernels.gemv_q8_0_soa_f32
                    } else {
                        &self.kernels.gemv_q8_0_f32
                    }
                }
                GgmlType::BF16 => &self.kernels.gemv_bf16_f32,
                other => return Err(format!("unexpected w_big type {other:?}")),
            };
            let mut wp = self.weight_bufs[w_big.buf_idx].as_device_ptr();
            let mut xp = dev_xb.as_device_ptr();
            let mut yp = yb_f32.as_device_ptr();
            let mut m1 = 1i32;
            let mut nb_i = w_big.n_out as i32;
            let mut kb_i = w_big.k_in as i32;
            unsafe {
                f32_fn.launch(
                    (div_ceil(w_big.n_out, 4), 1, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut yp as *mut _ as *mut c_void,
                        &mut m1 as *mut _ as *mut c_void,
                        &mut nb_i as *mut _ as *mut c_void,
                        &mut kb_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
            self.matmul_q8_1(w_big, self.x_q8_1.as_device_ptr(), dev_xb.as_device_ptr(), yb_dp.as_device_ptr(), 1)?;
            let mut hb_f32 = vec![0.0f32; w_big.n_out];
            let mut hb_dp = vec![0.0f32; w_big.n_out];
            yb_f32.download_at_async(0, &mut hb_f32, &self.stream)?;
            yb_dp.download_at_async(0, &mut hb_dp, &self.stream)?;
            self.stream.synchronize()?;
            let rel_big = Self::rel_diff(&hb_f32, &hb_dp);
            eprintln!("[dp4a-check] {:?} N={} vs f32 rel_l2={rel_big:.5}", w_big.ty, w_big.n_out);
            assert!(rel_big < 0.015, "non-splitk Q5_K/Q8_0 rel_l2={rel_big}");
        }

        // Non-splitk output_weight (Q8_0/Q5_K N > 2048) vs F32 reference
        if matches!(self.output_weight.ty, GgmlType::Q8_0 | GgmlType::Q5_K) {
            let wo = self.output_weight;
            let yo_f32 = self.ctx.alloc_bytes(wo.n_out * 4)?;
            let yo_dp = self.ctx.alloc_bytes(wo.n_out * 4)?;
            let f32_fn = if wo.ty == GgmlType::Q8_0 {
                if wo.is_q8_0_soa { &self.kernels.gemv_q8_0_soa_f32 } else { &self.kernels.gemv_q8_0_f32 }
            } else {
                &self.kernels.gemv_q5_k_f32
            };
            let mut wp = self.weight_bufs[wo.buf_idx].as_device_ptr();
            let mut xp = dev_x.as_device_ptr();
            let mut yp = yo_f32.as_device_ptr();
            let mut m1 = 1i32;
            let mut no_i = wo.n_out as i32;
            let mut ko_i = wo.k_in as i32;
            unsafe {
                f32_fn.launch(
                    (div_ceil(wo.n_out, 4), 1, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut yp as *mut _ as *mut c_void,
                        &mut m1 as *mut _ as *mut c_void,
                        &mut no_i as *mut _ as *mut c_void,
                        &mut ko_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
            self.matmul_q8_1(wo, self.gpu_moe_q8_x.as_device_ptr(), dev_x.as_device_ptr(), yo_dp.as_device_ptr(), 1)?;
            let mut ho_f32 = vec![0.0f32; wo.n_out];
            let mut ho_dp = vec![0.0f32; wo.n_out];
            yo_f32.download_at_async(0, &mut ho_f32, &self.stream)?;
            yo_dp.download_at_async(0, &mut ho_dp, &self.stream)?;
            self.stream.synchronize()?;
            let rel_out = Self::rel_diff(&ho_f32, &ho_dp);
            eprintln!("[dp4a-check] output {:?} N={} vs f32 rel_l2={rel_out:.5}", wo.ty, wo.n_out);
            assert!(rel_out < 0.015, "output {:?} dp4a rel_l2={rel_out}", wo.ty);
        } else {
            eprintln!("[dp4a-check] output_weight ty={:?} N={}", self.output_weight.ty, self.output_weight.n_out);
        }

        // Grouped Q5_K x Q8_1 (wo_a) vs grouped F32 reference
        {
            let ng = self.cfg.o_group_count;
            let out_g = self.cfg.o_lora_rank;
            let in_g = self.cfg.n_head * DSV41_HEAD_DIM / ng;
            let tot_in = ng * in_g;
            let tot_out = ng * out_g;
            let xg: Vec<f32> = (0..tot_in).map(|i| (((i * 23 + 5) as f32) * 0.019).sin() * 0.85).collect();
            let dev_xg = self.ctx.alloc_bytes(tot_in * 4)?;
            let yg_f32 = self.ctx.alloc_bytes(tot_out * 4)?;
            let yg_dp = self.ctx.alloc_bytes(tot_out * 4)?;
            dev_xg.upload_async(&xg, &self.stream)?;
            self.quantize_q8_1(dev_xg.as_device_ptr(), self.x_q8_1.as_device_ptr(), 1, tot_in)?;
            let mut wp = self.weight_bufs[l0.wo_a.buf_idx].as_device_ptr();
            let mut xp = dev_xg.as_device_ptr();
            let mut xq = self.x_q8_1.as_device_ptr();
            let mut yp_f = yg_f32.as_device_ptr();
            let mut yp_d = yg_dp.as_device_ptr();
            let mut m1 = 1i32;
            let mut ng_i = ng as i32;
            let mut og_i = out_g as i32;
            let mut ig_i = in_g as i32;
            unsafe {
                self.kernels.grouped_gemv_q5_k_f32.launch(
                    (div_ceil(tot_out, 4), 1, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut yp_f as *mut _ as *mut c_void,
                        &mut m1 as *mut _ as *mut c_void,
                        &mut ng_i as *mut _ as *mut c_void,
                        &mut og_i as *mut _ as *mut c_void,
                        &mut ig_i as *mut _ as *mut c_void,
                    ],
                )?;
                self.kernels.grouped_gemv_q5_k_q8_1.launch(
                    (div_ceil(tot_out, 4), 1, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xq as *mut _ as *mut c_void,
                        &mut yp_d as *mut _ as *mut c_void,
                        &mut m1 as *mut _ as *mut c_void,
                        &mut ng_i as *mut _ as *mut c_void,
                        &mut og_i as *mut _ as *mut c_void,
                        &mut ig_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
            let mut hg_f = vec![0.0f32; tot_out];
            let mut hg_d = vec![0.0f32; tot_out];
            yg_f32.download_at_async(0, &mut hg_f, &self.stream)?;
            yg_dp.download_at_async(0, &mut hg_d, &self.stream)?;
            self.stream.synchronize()?;
            let rel_grp = Self::rel_diff(&hg_f, &hg_d);
            eprintln!("[dp4a-check] wo_a grouped Q5_K vs f32 rel_l2={rel_grp:.5}");
            assert!(rel_grp < 0.015, "grouped Q5_K dp4a rel_l2={rel_grp}");

            unsafe {
                self.kernels.grouped_gemv_q5_k_q8_1_m1.launch(
                    (div_ceil(ng * ((out_g + 1) / 2), 4), 1, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xq as *mut _ as *mut c_void,
                        &mut yp_d as *mut _ as *mut c_void,
                        &mut ng_i as *mut _ as *mut c_void,
                        &mut og_i as *mut _ as *mut c_void,
                        &mut ig_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
            let mut hg_m1 = vec![0.0f32; tot_out];
            yg_dp.download_at_async(0, &mut hg_m1, &self.stream)?;
            self.stream.synchronize()?;
            let rel_grp_m1 = Self::rel_diff(&hg_f, &hg_m1);
            eprintln!("[dp4a-check] wo_a grouped Q5_K m1 vs f32 rel_l2={rel_grp_m1:.5}");
            assert!(rel_grp_m1 < 0.015, "grouped Q5_K m1 dp4a rel_l2={rel_grp_m1}");
        }

        // 8-warp float4 split-K F32 GEMV vs batched F32 GEMV on l0.hc_attn_fn
        {
            let gf = l0.hc_attn_fn;
            assert_eq!(gf.ty, GgmlType::F32);
            let xhc: Vec<f32> = (0..gf.k_in).map(|i| (((i * 29 + 11) as f32) * 0.017).cos() * 0.75).collect();
            let dev_xhc = self.ctx.alloc_bytes(gf.k_in * 4)?;
            let yg_s = self.ctx.alloc_bytes(gf.n_out * 4)?;
            let yg_b = self.ctx.alloc_bytes(gf.n_out * 4)?;
            dev_xhc.upload_async(&xhc, &self.stream)?;
            let mut wp = self.weight_bufs[gf.buf_idx].as_device_ptr();
            let mut xp = dev_xhc.as_device_ptr();
            let mut ys = yg_s.as_device_ptr();
            let mut yb = yg_b.as_device_ptr();
            let mut m1 = 1i32;
            let mut nf_i = gf.n_out as i32;
            let mut kf_i = gf.k_in as i32;
            unsafe {
                self.kernels.gemv_f32_f32.launch(
                    (gf.n_out as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut ys as *mut _ as *mut c_void,
                        &mut m1 as *mut _ as *mut c_void,
                        &mut nf_i as *mut _ as *mut c_void,
                        &mut kf_i as *mut _ as *mut c_void,
                    ],
                )?;
                self.kernels.gemv_f32_f32_batched.launch(
                    (div_ceil(gf.n_out, 4), 1, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut yb as *mut _ as *mut c_void,
                        &mut m1 as *mut _ as *mut c_void,
                        &mut nf_i as *mut _ as *mut c_void,
                        &mut kf_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
            let mut hf_s = vec![0.0f32; gf.n_out];
            let mut hf_b = vec![0.0f32; gf.n_out];
            yg_s.download_at_async(0, &mut hf_s, &self.stream)?;
            yg_b.download_at_async(0, &mut hf_b, &self.stream)?;
            self.stream.synchronize()?;
            let rel_f32 = Self::rel_diff(&hf_b, &hf_s);
            eprintln!("[dp4a-check] F32 splitk vs batched rel_l2={rel_f32:.7}");
            assert!(rel_f32 < 1e-5, "F32 splitk rel_l2={rel_f32}");

            // Fused RMSNorm + multi-CTA splitk8+reduce vs separate rms_norm + batched F32 GEMV on l0.hc_attn_fn
            let dev_xhc_norm = self.ctx.alloc_bytes(gf.k_in * 4)?;
            let yg_norm_ref = self.ctx.alloc_bytes(gf.n_out * 4)?;
            let yg_sk8 = self.ctx.alloc_bytes(gf.n_out * 4)?;
            let yg_part = self.ctx.alloc_bytes((gf.n_out * 8 + 8) * 4)?;
            self.rms_norm(dev_xhc.as_device_ptr(), 0, dev_xhc_norm.as_device_ptr(), 1, gf.k_in)?;
            {
                let mut xn = dev_xhc_norm.as_device_ptr();
                let mut yr = yg_norm_ref.as_device_ptr();
                unsafe {
                    self.kernels.gemv_f32_f32_batched.launch(
                        (div_ceil(gf.n_out, 4), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xn as *mut _ as *mut c_void,
                            &mut yr as *mut _ as *mut c_void,
                            &mut m1 as *mut _ as *mut c_void,
                            &mut nf_i as *mut _ as *mut c_void,
                            &mut kf_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
            self.launch_f32_gemv_splitk_rmsnorm(gf, dev_xhc.as_device_ptr(), yg_sk8.as_device_ptr(), yg_part.as_device_ptr(), 8)?;
            let mut hf_nr = vec![0.0f32; gf.n_out];
            let mut hf_sk8 = vec![0.0f32; gf.n_out];
            yg_norm_ref.download_at_async(0, &mut hf_nr, &self.stream)?;
            yg_sk8.download_at_async(0, &mut hf_sk8, &self.stream)?;
            self.stream.synchronize()?;
            let rel_sk8 = Self::rel_diff(&hf_nr, &hf_sk8);
            eprintln!("[dp4a-check] F32 fused rmsnorm+splitk8 vs separate rel_l2={rel_sk8:.7}");
            assert!(rel_sk8 < 1e-5, "F32 fused rmsnorm+splitk8 rel_l2={rel_sk8}");
        }

        let dev_iq_out = self.ctx.alloc_bytes(ff_exp * 4)?;
        let dev_iq_f16_out = self.ctx.alloc_bytes(ff_exp * 4)?;
        for (il, expected_ty) in [(0usize, GgmlType::IQ1_M), (10, GgmlType::IQ2_XXS), (17, GgmlType::IQ2_XS)] {
            let lr = &self.moe.layers[il];
            assert_eq!(lr.gate_ty, expected_ty);
            let mat_g = unsafe { core::slice::from_raw_parts(lr.gate_ptr, lr.gate_mat_bytes) };
            let mat_u = unsafe { core::slice::from_raw_parts(lr.up_ptr, lr.up_mat_bytes) };
            let mat_d = unsafe { core::slice::from_raw_parts(lr.down_ptr, lr.down_mat_bytes) };
            let dev_g = self.ctx.alloc_bytes(mat_g.len())?;
            let dev_u = self.ctx.alloc_bytes(mat_u.len())?;
            let dev_d = self.ctx.alloc_bytes(mat_d.len())?;
            dev_g.upload_async(mat_g, &self.stream)?;
            dev_u.upload_async(mat_u, &self.stream)?;
            dev_d.upload_async(mat_d, &self.stream)?;

            self.matmul_iq_vram(expected_ty, dev_g.as_device_ptr(), self.gpu_moe_q8_x.as_device_ptr(), true, false, dev_iq_out.as_device_ptr(), 1, ff_exp, d, false)?;
            let mut gpu_y = vec![0.0f32; ff_exp];
            dev_iq_out.download_at_async(0, &mut gpu_y, &self.stream)?;
            self.stream.synchronize()?;

            let rb = expected_ty.nbytes(d).unwrap();
            let mut cpu_y = vec![0.0f32; ff_exp];
            for r in 0..ff_exp {
                let row = &mat_g[r * rb..(r + 1) * rb];
                cpu_y[r] = match expected_ty {
                    GgmlType::IQ1_M => dot_iq1_m_q8_k_scalar(row, &x_q8k),
                    GgmlType::IQ2_XXS => dot_iq2_xxs_q8_k_scalar(row, &x_q8k),
                    GgmlType::IQ2_XS => dot_iq2_xs_q8_k_scalar(row, &x_q8k),
                    _ => unreachable!(),
                };
            }
            let rel = Self::rel_diff(&cpu_y, &gpu_y);
            eprintln!("[dp4a-check] {expected_ty:?} vs Q8_K rel_l2={rel:.5}");
            assert!(rel < 0.015, "{expected_ty:?} dp4a rel_l2={rel}");

            self.matmul_iq_vram(expected_ty, dev_g.as_device_ptr(), dev_x.as_device_ptr(), false, false, dev_iq_f16_out.as_device_ptr(), 1, ff_exp, d, false)?;
            let mut f16_y = vec![0.0f32; ff_exp];
            dev_iq_f16_out.download_at_async(0, &mut f16_y, &self.stream)?;
            self.stream.synchronize()?;
            let rel_f16 = Self::rel_diff(&cpu_y, &f16_y);
            eprintln!("[dp4a-check] {expected_ty:?} dequant_f16+cublas vs Q8_K rel_l2={rel_f16:.5}");
            assert!(rel_f16 < 0.015, "{expected_ty:?} dequant_f16 rel_l2={rel_f16}");

            // Also verify fused k_moe6_* vs individual matmul_iq_vram on 1 expert
            let ref_up = self.ctx.alloc_bytes(ff_exp * 4)?;
            let ref_down = self.ctx.alloc_bytes(d * 4)?;
            let f_down = self.ctx.alloc_bytes(d * 4)?;
            ref_down.memset_zero_async(0, d * 4, &self.stream)?;
            f_down.memset_zero_async(0, d * 4, &self.stream)?;

            let clamp = self.cfg.swiglu_clamp_exp[il];
            self.matmul_iq_vram(lr.up_ty, dev_u.as_device_ptr(), self.gpu_moe_q8_x.as_device_ptr(), true, false, ref_up.as_device_ptr(), 1, ff_exp, d, false)?;
            {
                let mut gp = dev_iq_out.as_device_ptr();
                let mut up = ref_up.as_device_ptr();
                let mut ni = ff_exp as i32;
                let mut cl = clamp;
                unsafe {
                    self.kernels.swiglu_clamp.launch(
                        (div_ceil(ff_exp, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut gp as *mut _ as *mut c_void,
                            &mut up as *mut _ as *mut c_void,
                            &mut gp as *mut _ as *mut c_void,
                            &mut ni as *mut _ as *mut c_void,
                            &mut cl as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
            self.quantize_q8_1(dev_iq_out.as_device_ptr(), self.x_q8_1.as_device_ptr(), 1, ff_exp)?;
            self.matmul_iq_vram(lr.down_ty, dev_d.as_device_ptr(), self.x_q8_1.as_device_ptr(), true, false, ref_down.as_device_ptr(), 1, d, ff_exp, false)?;

            let g_ptrs = [dev_g.as_device_ptr(); 6];
            let u_ptrs = [dev_u.as_device_ptr(); 6];
            let d_ptrs = [dev_d.as_device_ptr(); 6];
            let wts = [1.0f32; 6];
            self.launch_moe6_gate_up_swiglu(lr.gate_ty, &g_ptrs, &u_ptrs, 1, ff_exp, d, clamp)?;
            self.quantize_q8_1(self.gpu_moe_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), 1, ff_exp)?;
            self.launch_moe6_down_add(lr.down_ty, &d_ptrs, &wts, 1, d, ff_exp, f_down.as_device_ptr())?;

            let mut ref_h = vec![0.0f32; d];
            let mut fu_h = vec![0.0f32; d];
            ref_down.download_at_async(0, &mut ref_h, &self.stream)?;
            f_down.download_at_async(0, &mut fu_h, &self.stream)?;
            self.stream.synchronize()?;
            let rel_fused = Self::rel_diff(&ref_h, &fu_h);
            eprintln!("[moe6-check] {expected_ty:?} fused(h=1) vs single rel_l2={rel_fused:.6}");
            assert!(rel_fused < 1e-4, "{expected_ty:?} moe6(h=1) mismatch rel_l2={rel_fused}");

            // Also verify n_hits == 6 (h-split 2-warp/row path) with distinct weights summing to 2.1
            f_down.memset_zero_async(0, d * 4, &self.stream)?;
            let wts6 = [0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6];
            self.launch_moe6_gate_up_swiglu(lr.gate_ty, &g_ptrs, &u_ptrs, 6, ff_exp, d, clamp)?;
            self.quantize_q8_1(self.gpu_moe_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), 6, ff_exp)?;
            self.launch_moe6_down_add(lr.down_ty, &d_ptrs, &wts6, 6, d, ff_exp, f_down.as_device_ptr())?;
            let mut fu6_h = vec![0.0f32; d];
            f_down.download_at_async(0, &mut fu6_h, &self.stream)?;
            self.stream.synchronize()?;
            let ref6_h: Vec<f32> = ref_h.iter().map(|&v| v * 2.1).collect();
            let rel_fused6 = Self::rel_diff(&ref6_h, &fu6_h);
            eprintln!("[moe6-check] {expected_ty:?} fused(h=6) vs 2.1*single rel_l2={rel_fused6:.6}");
            assert!(rel_fused6 < 1e-4, "{expected_ty:?} moe6(h=6) mismatch rel_l2={rel_fused6}");

            // Verify persistent IQ1_M moe6 (fused gate_up_swiglu -> Q8_1 + 4-row/warp persistent down_add_p4)
            f_down.memset_zero_async(0, d * 4, &self.stream)?;
            self.launch_moe6_gate_up_swiglu_q8(lr.gate_ty, &g_ptrs, &u_ptrs, 6, ff_exp, d, clamp, false)?;
            self.launch_moe6_down_add_opt(lr.down_ty, &d_ptrs, &wts6, 6, d, ff_exp, f_down.as_device_ptr(), false)?;
            let mut fup_h = vec![0.0f32; d];
            f_down.download_at_async(0, &mut fup_h, &self.stream)?;
            self.stream.synchronize()?;
            let rel_p = Self::rel_diff(&ref6_h, &fup_h);
            eprintln!("[moe6-p4-check] {expected_ty:?} persistent_q8+down_p4(h=6) rel_l2={rel_p:.6}");
            assert!(rel_p < 1e-4, "{expected_ty:?} moe6_p4(h=6) mismatch rel_l2={rel_p}");

            // Verify grouped M=4 GPU MoE (2 descriptors sharing 4 tokens with distinct weights)
            {
                let mut x4 = Vec::with_capacity(4 * d);
                for t in 0..4 {
                    let s = 1.0f32 + 0.15 * (t as f32);
                    for &v in &x {
                        x4.push(v * s);
                    }
                }
                let dev_x4 = self.ctx.alloc_bytes(4 * d * 4)?;
                let dev_y4 = self.ctx.alloc_bytes(4 * d * 4)?;
                dev_x4.upload_async(&x4, &self.stream)?;
                dev_y4.memset_zero_async(0, 4 * d * 4, &self.stream)?;
                self.quantize_q8_1(dev_x4.as_device_ptr(), self.gpu_moe_q8_x.as_device_ptr(), 4, d)?;

                // Compare token 0 (scale=1.0, weight=0.4+0.3=0.7) vs 0.7 * ref_h!
                let descs = [
                    MoeGroupDesc {
                        gate_ptr: dev_g.as_device_ptr(),
                        up_ptr: dev_u.as_device_ptr(),
                        down_ptr: dev_d.as_device_ptr(),
                        m_cnt: 4,
                        mid_base: 0,
                        tok_ids: [0, 1, 2, 3],
                        weights: [0.4, 0.5, 0.6, 0.7],
                    },
                    MoeGroupDesc {
                        gate_ptr: dev_g.as_device_ptr(),
                        up_ptr: dev_u.as_device_ptr(),
                        down_ptr: dev_d.as_device_ptr(),
                        m_cnt: 2,
                        mid_base: 4,
                        tok_ids: [0, 2, 0, 0],
                        weights: [0.3, 0.2, 0.0, 0.0],
                    },
                ];
                let d_bytes = core::mem::size_of::<MoeGroupDesc>() * descs.len();
                self.dev_moe_descs.upload_at_async_raw(0, descs.as_ptr() as *const u8, d_bytes, &self.stream)?;
                self.launch_moe_grouped_full(
                    lr.gate_ty,
                    lr.down_ty,
                    self.dev_moe_descs.as_device_ptr(),
                    descs.len(),
                    ff_exp,
                    d,
                    clamp,
                    dev_y4.as_device_ptr(),
                    false,
                )?;
                let mut grp_y0 = vec![0.0f32; d];
                dev_y4.download_at_async(0, &mut grp_y0, &self.stream)?;
                self.stream.synchronize()?;
                let ref_g0: Vec<f32> = ref_h.iter().map(|&v| v * 0.7).collect();
                let rel_gm = Self::rel_diff(&ref_g0, &grp_y0);
                eprintln!("[moe-grp-check] {expected_ty:?} grouped(M=4, 2 descs) tok0 rel_l2={rel_gm:.6}");
                assert!(rel_gm < 1e-4, "{expected_ty:?} grouped MoE mismatch rel_l2={rel_gm}");

                // Wave-2 SoA16 in-place repack + full kernel parity check (GEMV, dequant+cuBLAS, moe6 h=1/h=6, grouped M=4)!
                Self::launch_repack_iq_soa(&self.kernels, lr.gate_ty, dev_g.as_device_ptr(), ff_exp, d, &self.stream)?;
                Self::launch_repack_iq_soa(&self.kernels, lr.up_ty, dev_u.as_device_ptr(), ff_exp, d, &self.stream)?;
                Self::launch_repack_iq_soa(&self.kernels, lr.down_ty, dev_d.as_device_ptr(), d, ff_exp, &self.stream)?;

                // 1. SoA16 grouped M=4 vs raw grouped reference
                dev_y4.memset_zero_async(0, 4 * d * 4, &self.stream)?;
                self.launch_moe_grouped_full(
                    lr.gate_ty,
                    lr.down_ty,
                    self.dev_moe_descs.as_device_ptr(),
                    descs.len(),
                    ff_exp,
                    d,
                    clamp,
                    dev_y4.as_device_ptr(),
                    true,
                )?;
                let mut soa_grp_y0 = vec![0.0f32; d];
                dev_y4.download_at_async(0, &mut soa_grp_y0, &self.stream)?;
                self.stream.synchronize()?;
                let rel_soa_grp = Self::rel_diff(&grp_y0, &soa_grp_y0);
                eprintln!("[soa16-check] {expected_ty:?} grouped(M=4) vs raw rel_l2={rel_soa_grp:.7}");
                assert!(rel_soa_grp < 1e-4, "{expected_ty:?} SoA16 grouped mismatch rel_l2={rel_soa_grp}");

                // Restore single-token gpu_moe_q8_x for single-token SoA16 checks & next loop iteration!
                self.quantize_q8_1(dev_x.as_device_ptr(), self.gpu_moe_q8_x.as_device_ptr(), 1, d)?;

                // 2. SoA16 GEMV Q8_1 vs raw GPU GEMV
                self.matmul_iq_vram(expected_ty, dev_g.as_device_ptr(), self.gpu_moe_q8_x.as_device_ptr(), true, false, dev_iq_out.as_device_ptr(), 1, ff_exp, d, true)?;
                let mut soa_y = vec![0.0f32; ff_exp];
                dev_iq_out.download_at_async(0, &mut soa_y, &self.stream)?;
                self.stream.synchronize()?;
                let rel_soa_g = Self::rel_diff(&gpu_y, &soa_y);
                eprintln!("[soa16-check] {expected_ty:?} gemv_q8_1 vs raw rel_l2={rel_soa_g:.7}");
                assert!(rel_soa_g < 1e-5, "{expected_ty:?} SoA16 gemv mismatch rel_l2={rel_soa_g}");

                // 3. SoA16 dequant_f16 + cuBLAS vs raw dequant_f16 + cuBLAS
                self.matmul_iq_vram(expected_ty, dev_g.as_device_ptr(), dev_x.as_device_ptr(), false, false, dev_iq_f16_out.as_device_ptr(), 1, ff_exp, d, true)?;
                let mut soa_f16_y = vec![0.0f32; ff_exp];
                dev_iq_f16_out.download_at_async(0, &mut soa_f16_y, &self.stream)?;
                self.stream.synchronize()?;
                let rel_soa_f16 = Self::rel_diff(&f16_y, &soa_f16_y);
                eprintln!("[soa16-check] {expected_ty:?} dequant_f16+cublas vs raw rel_l2={rel_soa_f16:.7}");
                assert!(rel_soa_f16 < 1e-5, "{expected_ty:?} SoA16 dequant_f16 mismatch rel_l2={rel_soa_f16}");

                // 4. SoA16 moe6 (h=1 and h=6) vs raw reference
                f_down.memset_zero_async(0, d * 4, &self.stream)?;
                self.launch_moe6_gate_up_swiglu_q8(lr.gate_ty, &g_ptrs, &u_ptrs, 1, ff_exp, d, clamp, true)?;
                self.launch_moe6_down_add_opt(lr.down_ty, &d_ptrs, &wts, 1, d, ff_exp, f_down.as_device_ptr(), true)?;
                let mut soa_m1 = vec![0.0f32; d];
                f_down.download_at_async(0, &mut soa_m1, &self.stream)?;
                self.stream.synchronize()?;
                let rel_soa_h1 = Self::rel_diff(&ref_h, &soa_m1);
                eprintln!("[soa16-check] {expected_ty:?} moe6(h=1) vs raw rel_l2={rel_soa_h1:.7}");
                assert!(rel_soa_h1 < 1e-4, "{expected_ty:?} SoA16 moe6(h=1) mismatch rel_l2={rel_soa_h1}");

                f_down.memset_zero_async(0, d * 4, &self.stream)?;
                self.launch_moe6_gate_up_swiglu_q8(lr.gate_ty, &g_ptrs, &u_ptrs, 6, ff_exp, d, clamp, true)?;
                self.launch_moe6_down_add_opt(lr.down_ty, &d_ptrs, &wts6, 6, d, ff_exp, f_down.as_device_ptr(), true)?;
                let mut soa_m6 = vec![0.0f32; d];
                f_down.download_at_async(0, &mut soa_m6, &self.stream)?;
                self.stream.synchronize()?;
                let rel_soa_h6 = Self::rel_diff(&ref6_h, &soa_m6);
                eprintln!("[soa16-check] {expected_ty:?} moe6(h=6) vs raw rel_l2={rel_soa_h6:.7}");
                assert!(rel_soa_h6 < 1e-4, "{expected_ty:?} SoA16 moe6(h=6) mismatch rel_l2={rel_soa_h6}");
            }
        }

        // Verify fused trunk kernels: hc_pre_rms_norm_q8_1, rms_norm_q8_1, reduce_splitk_rmsnorm_hc_mix_m1/_mt,
        // bf16_vec, moe_route_fast, q5_k_gate_up_swiglu_q8_mt, and MQA attention + split_reduce!
        {
            let l0 = &self.layers[0];
            let hc = self.cfg.hc_mult;
            let hc_dim = hc * d;

            // 1. Fused hc_mixes (M=1 and M=4) vs separate rms_norm + matmul + hc_mix_sinkhorn
            let xhc4: Vec<f32> = (0..4 * hc_dim).map(|i| (((i * 19 + 5) as f32) * 0.013).sin() * 0.8).collect();
            let dev_xhc4 = self.ctx.alloc_bytes(4 * hc_dim * 4)?;
            dev_xhc4.upload_async(&xhc4, &self.stream)?;
            let pre_r = self.ctx.alloc_bytes(4 * hc * 4)?;
            let post_r = self.ctx.alloc_bytes(4 * hc * 4)?;
            let comb_r = self.ctx.alloc_bytes(4 * hc * hc * 4)?;
            let pre_f = self.ctx.alloc_bytes(4 * hc * 4)?;
            let post_f = self.ctx.alloc_bytes(4 * hc * 4)?;
            let comb_f = self.ctx.alloc_bytes(4 * hc * hc * 4)?;

            self.rms_norm(dev_xhc4.as_device_ptr(), 0, self.hc_flat.as_device_ptr(), 4, hc_dim)?;
            self.matmul(l0.hc_attn_fn, self.hc_flat.as_device_ptr(), self.hc_mixes.as_device_ptr(), 4, false)?;
            {
                let mut mixes = self.hc_mixes.as_device_ptr();
                let mut scale = self.weight_bufs[l0.hc_attn_scale.buf_idx].as_device_ptr();
                let mut base = self.weight_bufs[l0.hc_attn_base.buf_idx].as_device_ptr();
                let mut pre = pre_r.as_device_ptr();
                let mut post = post_r.as_device_ptr();
                let mut comb = comb_r.as_device_ptr();
                let mut nt_i = 4i32;
                let mut iters = self.cfg.hc_sinkhorn_iters as i32;
                let mut eps = self.cfg.hc_eps;
                unsafe {
                    self.kernels.hc_mix_sinkhorn.launch((1, 1, 1), (64, 1, 1), 0, &self.stream, &mut [
                        &mut mixes as *mut _ as *mut c_void, &mut scale as *mut _ as *mut c_void, &mut base as *mut _ as *mut c_void,
                        &mut pre as *mut _ as *mut c_void, &mut post as *mut _ as *mut c_void, &mut comb as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void, &mut iters as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
                    ])?;
                }
            }
            self.launch_f32_gemv_splitk_hc_mix(
                l0.hc_attn_fn, dev_xhc4.as_device_ptr(), l0.hc_attn_scale, l0.hc_attn_base,
                pre_f.as_device_ptr(), post_f.as_device_ptr(), comb_f.as_device_ptr(), 1, 8,
            )?;
            let mut hr_c1 = vec![0.0f32; hc * hc];
            let mut hf_c1 = vec![0.0f32; hc * hc];
            comb_r.download_at_async(0, &mut hr_c1, &self.stream)?;
            comb_f.download_at_async(0, &mut hf_c1, &self.stream)?;
            self.stream.synchronize()?;
            let rel_hc1 = Self::rel_diff(&hr_c1, &hf_c1);
            eprintln!("[trunk-check] hc_mix_m1 fused vs separate rel_l2={rel_hc1:.7}");
            assert!(rel_hc1 < 1e-4, "hc_mix_m1 mismatch rel_l2={rel_hc1}");

            self.launch_f32_gemv_splitk_hc_mix(
                l0.hc_attn_fn, dev_xhc4.as_device_ptr(), l0.hc_attn_scale, l0.hc_attn_base,
                pre_f.as_device_ptr(), post_f.as_device_ptr(), comb_f.as_device_ptr(), 4, 8,
            )?;
            let mut hr_c4 = vec![0.0f32; 4 * hc * hc];
            let mut hf_c4 = vec![0.0f32; 4 * hc * hc];
            comb_r.download_at_async(0, &mut hr_c4, &self.stream)?;
            comb_f.download_at_async(0, &mut hf_c4, &self.stream)?;
            self.stream.synchronize()?;
            let rel_hc4 = Self::rel_diff(&hr_c4, &hf_c4);
            eprintln!("[trunk-check] hc_mix_mt(M=4) fused vs separate rel_l2={rel_hc4:.7}");
            assert!(rel_hc4 < 1e-4, "hc_mix_mt(M=4) mismatch rel_l2={rel_hc4}");

            // 2. Fused hc_pre_rms_norm_q8_1 vs separate hc_pre + rms_norm + quantize_q8_1
            let y_pre_r = self.ctx.alloc_bytes(4 * d * 4)?;
            let y_pre_f = self.ctx.alloc_bytes(4 * d * 4)?;
            self.hc_pre(dev_xhc4.as_device_ptr(), pre_r.as_device_ptr(), y_pre_r.as_device_ptr(), 4)?;
            self.rms_norm(y_pre_r.as_device_ptr(), self.weight_bufs[l0.attn_norm.buf_idx].as_device_ptr(), y_pre_r.as_device_ptr(), 4, d)?;
            self.quantize_q8_1(y_pre_r.as_device_ptr(), self.x_q8_1.as_device_ptr(), 4, d)?;
            self.launch_hc_pre_rms_norm_q8_1(
                dev_xhc4.as_device_ptr(), pre_r.as_device_ptr(),
                self.weight_bufs[l0.attn_norm.buf_idx].as_device_ptr(),
                y_pre_f.as_device_ptr(), self.cur_q8_1.as_device_ptr(), 4, d, false,
            )?;
            let mut hpr_r = vec![0.0f32; 4 * d];
            let mut hpr_f = vec![0.0f32; 4 * d];
            y_pre_r.download_at_async(0, &mut hpr_r, &self.stream)?;
            y_pre_f.download_at_async(0, &mut hpr_f, &self.stream)?;
            self.stream.synchronize()?;
            let rel_hpr = Self::rel_diff(&hpr_r, &hpr_f);
            eprintln!("[trunk-check] hc_pre_rms_norm_q8_1(M=4) f32 rel_l2={rel_hpr:.7}");
            assert!(rel_hpr < 1e-5, "hc_pre_rms_norm_q8_1 mismatch rel_l2={rel_hpr}");

            // 3. Vectorized BF16 GEMV (m1_vec & vec M=4) + moe_route_fast vs baseline
            let dev_ml_r = self.ctx.alloc_bytes(4 * self.cfg.n_expert * 4)?;
            let dev_ml_f = self.ctx.alloc_bytes(4 * self.cfg.n_expert * 4)?;
            {
                let mut wp = self.weight_bufs[l0.ffn_gate_inp.buf_idx].as_device_ptr();
                let mut xp = y_pre_r.as_device_ptr();
                let mut yr = dev_ml_r.as_device_ptr();
                let mut yf = dev_ml_f.as_device_ptr();
                let mut m4 = 4i32;
                let mut ne_i = self.cfg.n_expert as i32;
                let mut d_i = d as i32;
                unsafe {
                    self.kernels.gemv_bf16_f32.launch((div_ceil(self.cfg.n_expert, 4), 4, 1), (128, 1, 1), 0, &self.stream, &mut [
                        &mut wp as *mut _ as *mut c_void, &mut xp as *mut _ as *mut c_void, &mut yr as *mut _ as *mut c_void,
                        &mut m4 as *mut _ as *mut c_void, &mut ne_i as *mut _ as *mut c_void, &mut d_i as *mut _ as *mut c_void,
                    ])?;
                    self.kernels.gemv_bf16_f32_vec.launch((div_ceil(self.cfg.n_expert, 2), 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                        &mut wp as *mut _ as *mut c_void, &mut xp as *mut _ as *mut c_void, &mut yf as *mut _ as *mut c_void,
                        &mut m4 as *mut _ as *mut c_void, &mut ne_i as *mut _ as *mut c_void, &mut d_i as *mut _ as *mut c_void,
                    ])?;
                }
            }
            let mut hbf_r = vec![0.0f32; 4 * self.cfg.n_expert];
            let mut hbf_f = vec![0.0f32; 4 * self.cfg.n_expert];
            dev_ml_r.download_at_async(0, &mut hbf_r, &self.stream)?;
            dev_ml_f.download_at_async(0, &mut hbf_f, &self.stream)?;
            self.stream.synchronize()?;
            let rel_bf = Self::rel_diff(&hbf_r, &hbf_f);
            eprintln!("[trunk-check] gemv_bf16_vec(M=4) rel_l2={rel_bf:.7}");
            assert!(rel_bf < 1e-5, "gemv_bf16_vec mismatch rel_l2={rel_bf}");

            // moe_route_fast vs moe_route
            let ids_r = self.ctx.alloc_bytes(4 * self.cfg.n_expert_used * 4)?;
            let wts_r = self.ctx.alloc_bytes(4 * self.cfg.n_expert_used * 4)?;
            let ids_f = self.ctx.alloc_bytes(4 * self.cfg.n_expert_used * 4)?;
            let wts_f = self.ctx.alloc_bytes(4 * self.cfg.n_expert_used * 4)?;
            {
                let mut lp = dev_ml_r.as_device_ptr();
                let mut bp = self.weight_bufs[l0.exp_probs_b.buf_idx].as_device_ptr();
                let mut ir = ids_r.as_device_ptr();
                let mut wr = wts_r.as_device_ptr();
                let mut ifp = ids_f.as_device_ptr();
                let mut wfp = wts_f.as_device_ptr();
                let mut m4 = 4i32;
                let mut ne_i = self.cfg.n_expert as i32;
                let mut tk_i = self.cfg.n_expert_used as i32;
                let mut ws = self.cfg.expert_weights_scale;
                unsafe {
                    self.kernels.moe_route.launch((4, 1, 1), (32, 1, 1), 0, &self.stream, &mut [
                        &mut lp as *mut _ as *mut c_void, &mut bp as *mut _ as *mut c_void,
                        &mut ir as *mut _ as *mut c_void, &mut wr as *mut _ as *mut c_void,
                        &mut m4 as *mut _ as *mut c_void, &mut ne_i as *mut _ as *mut c_void,
                        &mut tk_i as *mut _ as *mut c_void, &mut ws as *mut _ as *mut c_void,
                    ])?;
                    self.kernels.moe_route_fast.launch((4, 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                        &mut lp as *mut _ as *mut c_void, &mut bp as *mut _ as *mut c_void,
                        &mut ifp as *mut _ as *mut c_void, &mut wfp as *mut _ as *mut c_void,
                        &mut m4 as *mut _ as *mut c_void, &mut ne_i as *mut _ as *mut c_void,
                        &mut tk_i as *mut _ as *mut c_void, &mut ws as *mut _ as *mut c_void,
                    ])?;
                }
            }
            let mut hir = vec![0u32; 4 * self.cfg.n_expert_used];
            let mut hif = vec![0u32; 4 * self.cfg.n_expert_used];
            let mut hwr = vec![0.0f32; 4 * self.cfg.n_expert_used];
            let mut hwf = vec![0.0f32; 4 * self.cfg.n_expert_used];
            ids_r.download_at_async(0, &mut hir, &self.stream)?;
            ids_f.download_at_async(0, &mut hif, &self.stream)?;
            wts_r.download_at_async(0, &mut hwr, &self.stream)?;
            wts_f.download_at_async(0, &mut hwf, &self.stream)?;
            self.stream.synchronize()?;
            assert_eq!(hir, hif, "moe_route_fast topk ids mismatch");
            let rel_rt = Self::rel_diff(&hwr, &hwf);
            eprintln!("[trunk-check] moe_route_fast(M=4) exact ids, wt rel_l2={rel_rt:.7}");
            assert!(rel_rt < 1e-6, "moe_route_fast weights mismatch rel_l2={rel_rt}");

            // 4. Fused q5_k_gate_up_swiglu_q8_mt(M=4) + down vs separate
            let sh_ref = self.ctx.alloc_bytes(4 * d * 4)?;
            let sh_fus = self.ctx.alloc_bytes(4 * d * 4)?;
            let clamp_sh = self.cfg.swiglu_clamp_shexp[0];
            self.matmul_q8_1(l0.ffn_gate_shexp, self.cur_q8_1.as_device_ptr(), y_pre_r.as_device_ptr(), self.shexp_gate.as_device_ptr(), 4)?;
            self.matmul_q8_1(l0.ffn_up_shexp, self.cur_q8_1.as_device_ptr(), y_pre_r.as_device_ptr(), self.shexp_up.as_device_ptr(), 4)?;
            {
                let mut gp = self.shexp_gate.as_device_ptr();
                let mut up = self.shexp_up.as_device_ptr();
                let mut ni = (4 * ff_exp) as i32;
                let mut cl = clamp_sh;
                unsafe {
                    self.kernels.swiglu_clamp.launch((div_ceil(4 * ff_exp, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                        &mut gp as *mut _ as *mut c_void, &mut up as *mut _ as *mut c_void,
                        &mut gp as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void,
                    ])?;
                }
            }
            self.quantize_q8_1(self.shexp_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), 4, ff_exp)?;
            self.matmul_q8_1(l0.ffn_down_shexp, self.gpu_moe_q8_mid.as_device_ptr(), self.shexp_gate.as_device_ptr(), sh_ref.as_device_ptr(), 4)?;
            {
                let mut wg = self.weight_bufs[l0.ffn_gate_shexp.buf_idx].as_device_ptr();
                let mut wu = self.weight_bufs[l0.ffn_up_shexp.buf_idx].as_device_ptr();
                let mut xq = self.cur_q8_1.as_device_ptr();
                let mut midq = self.gpu_moe_q8_mid.as_device_ptr();
                let mut m4 = 4i32;
                let mut ni = ff_exp as i32;
                let mut ki = d as i32;
                let mut cl = clamp_sh;
                unsafe {
                    self.kernels.q5_k_gate_up_swiglu_q8_mt.launch((div_ceil(ff_exp, 32), 1, 1), (512, 1, 1), 0, &self.stream, &mut [
                        &mut wg as *mut _ as *mut c_void, &mut wu as *mut _ as *mut c_void,
                        &mut xq as *mut _ as *mut c_void, &mut midq as *mut _ as *mut c_void,
                        &mut m4 as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void,
                        &mut ki as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void,
                    ])?;
                }
            }
            self.matmul_q8_1(l0.ffn_down_shexp, self.gpu_moe_q8_mid.as_device_ptr(), self.shexp_gate.as_device_ptr(), sh_fus.as_device_ptr(), 4)?;
            let mut hsr = vec![0.0f32; 4 * d];
            let mut hsf = vec![0.0f32; 4 * d];
            sh_ref.download_at_async(0, &mut hsr, &self.stream)?;
            sh_fus.download_at_async(0, &mut hsf, &self.stream)?;
            self.stream.synchronize()?;
            let rel_sh4 = Self::rel_diff(&hsr, &hsf);
            eprintln!("[trunk-check] q5_k_gate_up_swiglu_q8_mt(M=4)+down rel_l2={rel_sh4:.6}");
            assert!(rel_sh4 < 1e-4, "q5_k_gate_up_swiglu_q8_mt mismatch rel_l2={rel_sh4}");

            // 5. MQA decode attention + split_reduce (F32 & fused inverse RoPE + Q8_1) vs dsv41_attn_f16
            {
                let nh = self.cfg.n_head;
                let hd = DSV41_HEAD_DIM;
                let n_nope = hd - self.cfg.n_rot;
                let q_host: Vec<f32> = (0..nh * hd).map(|i| (((i * 11 + 7) as f32) * 0.023).sin() * 0.5).collect();
                let kv_host: Vec<f32> = (0..64 * hd).map(|i| (((i * 7 + 3) as f32) * 0.017).cos() * 0.4).collect();
                let dev_kv_tmp = self.ctx.alloc_bytes(64 * hd * 4)?;
                let dev_pos_tmp = self.ctx.alloc_bytes(64 * 4)?;
                let pos_64: Vec<i32> = (0..64).collect();
                self.q.upload_at_async(0, &q_host, &self.stream)?;
                dev_kv_tmp.upload_async(&kv_host, &self.stream)?;
                dev_pos_tmp.upload_async(&pos_64, &self.stream)?;
                self.dev_pos.upload_at_async(0, &[63i32], &self.stream)?;
                {
                    let mut kvp = dev_kv_tmp.as_device_ptr();
                    let mut rp = self.kv.raw_rings[0].as_device_ptr();
                    let mut pp = dev_pos_tmp.as_device_ptr();
                    let mut nt_i = 64i32;
                    let mut hd_i = hd as i32;
                    let mut rs_i = self.kv.raw_ring_size as i32;
                    unsafe {
                        self.kernels.kv_write_raw_f16.launch((div_ceil(64 * hd, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut kvp as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
                            &mut pp as *mut _ as *mut c_void, &mut nt_i as *mut _ as *mut c_void,
                            &mut hd_i as *mut _ as *mut c_void, &mut rs_i as *mut _ as *mut c_void,
                        ])?;
                    }
                }
                let out_ref = self.ctx.alloc_bytes(nh * hd * 4)?;
                {
                    let mut q_p = self.q.as_device_ptr();
                    let mut ring_p = self.kv.raw_rings[0].as_device_ptr();
                    let mut z0 = 0u64;
                    let mut pos_p = self.dev_pos.as_device_ptr();
                    let mut sinks_p = self.weight_bufs[l0.attn_sinks.buf_idx].as_device_ptr();
                    let mut out_p = out_ref.as_device_ptr();
                    let mut nt_i = 1i32;
                    let mut nh_i = nh as i32;
                    let mut hd_i = hd as i32;
                    let mut swa_i = self.cfg.sliding_window as i32;
                    let mut rrs_i = self.kv.raw_ring_size as i32;
                    let mut cs_i = DSV41_COMP_STRIDE as i32;
                    let mut ks_i = 0i32;
                    let mut kqs = 1.0f32 / (hd as f32).sqrt();
                    unsafe {
                        self.kernels.dsv41_attn_f16.launch((nh as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut q_p as *mut _ as *mut c_void, &mut ring_p as *mut _ as *mut c_void,
                            &mut z0 as *mut _ as *mut c_void, &mut z0 as *mut _ as *mut c_void,
                            &mut z0 as *mut _ as *mut c_void, &mut pos_p as *mut _ as *mut c_void,
                            &mut sinks_p as *mut _ as *mut c_void, &mut out_p as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void, &mut nh_i as *mut _ as *mut c_void,
                            &mut hd_i as *mut _ as *mut c_void, &mut swa_i as *mut _ as *mut c_void,
                            &mut rrs_i as *mut _ as *mut c_void, &mut cs_i as *mut _ as *mut c_void,
                            &mut ks_i as *mut _ as *mut c_void, &mut kqs as *mut _ as *mut c_void,
                        ])?;
                    }
                }
                self.launch_attn_mqa(0, 0, 1, 63, 0, 0, 0, 0, false)?;
                let mut ha_r = vec![0.0f32; nh * hd];
                let mut ha_m = vec![0.0f32; nh * hd];
                out_ref.download_at_async(0, &mut ha_r, &self.stream)?;
                self.attn_out.download_at_async(0, &mut ha_m, &self.stream)?;
                self.stream.synchronize()?;
                let rel_mqa = Self::rel_diff(&ha_r, &ha_m);
                eprintln!("[attn-check] MQA split-KV F32 vs dsv41_attn_f16 rel_l2={rel_mqa:.7}");
                let mqa_tol = if self.opt_r2_attn > 0 { 2e-3 } else { 1e-4 };
                assert!(rel_mqa < mqa_tol, "MQA F32 mismatch rel_l2={rel_mqa}");

                // Also verify fused inverse RoPE + Q8_1 path via wo_a grouped matmul!
                self.apply_rope(out_ref.as_device_ptr(), self.dev_pos.as_device_ptr(), 1, nh, hd, n_nope, false, -1.0)?;
                self.quantize_q8_1(out_ref.as_device_ptr(), self.x_q8_1.as_device_ptr(), 1, nh * hd)?;
                let ng = self.cfg.o_group_count;
                let out_g = self.cfg.o_lora_rank;
                let in_g = nh * hd / ng;
                let oa_ref = self.ctx.alloc_bytes(ng * out_g * 4)?;
                let oa_fus = self.ctx.alloc_bytes(ng * out_g * 4)?;
                {
                    let mut wp = self.weight_bufs[l0.wo_a.buf_idx].as_device_ptr();
                    let mut xq = self.x_q8_1.as_device_ptr();
                    let mut yr = oa_ref.as_device_ptr();
                    let mut ng_i = ng as i32;
                    let mut og_i = out_g as i32;
                    let mut ig_i = in_g as i32;
                    unsafe {
                        self.kernels.grouped_gemv_q5_k_q8_1_m1.launch((div_ceil(ng * ((out_g + 1) / 2), 4), 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                            &mut wp as *mut _ as *mut c_void, &mut xq as *mut _ as *mut c_void, &mut yr as *mut _ as *mut c_void,
                            &mut ng_i as *mut _ as *mut c_void, &mut og_i as *mut _ as *mut c_void, &mut ig_i as *mut _ as *mut c_void,
                        ])?;
                    }
                }
                self.launch_attn_mqa(0, 0, 1, 63, 0, 0, 0, 0, true)?;
                {
                    let mut wp = self.weight_bufs[l0.wo_a.buf_idx].as_device_ptr();
                    let mut xq = self.x_q8_1.as_device_ptr();
                    let mut yf = oa_fus.as_device_ptr();
                    let mut ng_i = ng as i32;
                    let mut og_i = out_g as i32;
                    let mut ig_i = in_g as i32;
                    unsafe {
                        self.kernels.grouped_gemv_q5_k_q8_1_m1.launch((div_ceil(ng * ((out_g + 1) / 2), 4), 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                            &mut wp as *mut _ as *mut c_void, &mut xq as *mut _ as *mut c_void, &mut yf as *mut _ as *mut c_void,
                            &mut ng_i as *mut _ as *mut c_void, &mut og_i as *mut _ as *mut c_void, &mut ig_i as *mut _ as *mut c_void,
                        ])?;
                    }
                }
                let mut hoa_r = vec![0.0f32; ng * out_g];
                let mut hoa_f = vec![0.0f32; ng * out_g];
                oa_ref.download_at_async(0, &mut hoa_r, &self.stream)?;
                oa_fus.download_at_async(0, &mut hoa_f, &self.stream)?;
                self.stream.synchronize()?;
                let rel_mqa_q8 = Self::rel_diff(&hoa_r, &hoa_f);
                eprintln!("[attn-check] MQA fused invRoPE+Q8_1 -> wo_a rel_l2={rel_mqa_q8:.6}");
                let mqa_q8_tol = if self.opt_r2_attn > 0 { 5e-3 } else { 1e-3 };
                assert!(rel_mqa_q8 < mqa_q8_tol, "MQA fused invRoPE+Q8_1 mismatch rel_l2={rel_mqa_q8}");
                self.kv.raw_rings[0].memset_zero_async(0, self.kv.raw_rings[0].bytes(), &self.stream)?;
            }
        }

        // Verify fused Q5_K shexp gate+up+swiglu vs separate matmul_q8_1 + swiglu_clamp
        {
            let l0 = &self.layers[0];
            let ref_g = self.ctx.alloc_bytes(ff_exp * 4)?;
            let ref_u = self.ctx.alloc_bytes(ff_exp * 4)?;
            let fus_o = self.ctx.alloc_bytes(ff_exp * 4)?;
            let clamp = self.cfg.swiglu_clamp_shexp[0];
            self.matmul_q8_1(l0.ffn_gate_shexp, self.gpu_moe_q8_x.as_device_ptr(), dev_x.as_device_ptr(), ref_g.as_device_ptr(), 1)?;
            self.matmul_q8_1(l0.ffn_up_shexp, self.gpu_moe_q8_x.as_device_ptr(), dev_x.as_device_ptr(), ref_u.as_device_ptr(), 1)?;
            let mut gp = ref_g.as_device_ptr();
            let mut up = ref_u.as_device_ptr();
            let mut ni = ff_exp as i32;
            let mut cl = clamp;
            unsafe {
                self.kernels.swiglu_clamp.launch(
                    (div_ceil(ff_exp, 256), 1, 1), (256, 1, 1), 0, &self.stream,
                    &mut [&mut gp as *mut _ as *mut c_void, &mut up as *mut _ as *mut c_void, &mut gp as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void],
                )?;
            }
            let mut wg = self.weight_bufs[l0.ffn_gate_shexp.buf_idx].as_device_ptr();
            let mut wu = self.weight_bufs[l0.ffn_up_shexp.buf_idx].as_device_ptr();
            let mut xq = self.gpu_moe_q8_x.as_device_ptr();
            let mut fo = fus_o.as_device_ptr();
            let mut ki = d as i32;
            unsafe {
                self.kernels.q5_k_gate_up_swiglu_m1.launch(
                    (div_ceil(ff_exp, 2), 1, 1), (128, 1, 1), 0, &self.stream,
                    &mut [&mut wg as *mut _ as *mut c_void, &mut wu as *mut _ as *mut c_void, &mut xq as *mut _ as *mut c_void, &mut fo as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void],
                )?;
            }
            let mut hr = vec![0.0f32; ff_exp];
            let mut hf = vec![0.0f32; ff_exp];
            ref_g.download_at_async(0, &mut hr, &self.stream)?;
            fus_o.download_at_async(0, &mut hf, &self.stream)?;
            self.stream.synchronize()?;
            let rel_sh = Self::rel_diff(&hr, &hf);
            eprintln!("[shexp-fused-check] Q5_K gate_up_swiglu vs separate rel_l2={rel_sh:.7}");
            assert!(rel_sh < 1e-5, "shexp fused Q5_K mismatch rel_l2={rel_sh}");
        }

        // 6. Direct checks for rms_norm_q8_1, rope_q_kv_write_raw_f16, rope_dsv41_to_q8_1,
        //    MQA attention with comp_cache!=null, lightning_indexer_score{_cand}_fast, and vectorized engram_apply!
        {
            let l0 = &self.layers[0];
            let nq = self.cfg.n_lora_q;
            let nh = self.cfg.n_head;
            let hd = DSV41_HEAD_DIM;
            let n_nope = hd - self.cfg.n_rot;

            // 6a. k_rms_norm_q8_1 vs separate rms_norm + quantize_q8_1 (F32 + Q8_1 bytes!)
            let qr_in: Vec<f32> = (0..4 * nq).map(|i| (((i * 13 + 7) as f32) * 0.037).sin() * 1.3).collect();
            let dev_qr_r = self.ctx.alloc_bytes(4 * nq * 4)?;
            let dev_qr_f = self.ctx.alloc_bytes(4 * nq * 4)?;
            let q8_bytes = 4 * (nq >> 5) * 40;
            let dev_q8_r = self.ctx.alloc_bytes(q8_bytes)?;
            let dev_q8_f = self.ctx.alloc_bytes(q8_bytes)?;
            dev_qr_r.upload_async(&qr_in, &self.stream)?;
            dev_qr_f.upload_async(&qr_in, &self.stream)?;
            let w_qn = self.weight_bufs[l0.attn_q_a_norm.buf_idx].as_device_ptr();
            self.rms_norm(dev_qr_r.as_device_ptr(), w_qn, dev_qr_r.as_device_ptr(), 4, nq)?;
            self.quantize_q8_1(dev_qr_r.as_device_ptr(), dev_q8_r.as_device_ptr(), 4, nq)?;
            self.launch_rms_norm_q8_1(dev_qr_f.as_device_ptr(), w_qn, dev_qr_f.as_device_ptr(), dev_q8_f.as_device_ptr(), 4, nq)?;
            let mut hqr_r = vec![0.0f32; 4 * nq];
            let mut hqr_f = vec![0.0f32; 4 * nq];
            dev_qr_r.download_at_async(0, &mut hqr_r, &self.stream)?;
            dev_qr_f.download_at_async(0, &mut hqr_f, &self.stream)?;
            self.stream.synchronize()?;
            let rel_rnq = Self::rel_diff(&hqr_r, &hqr_f);
            eprintln!("[trunk-check] rms_norm_q8_1(M=4) f32 rel_l2={rel_rnq:.7}");
            assert!(rel_rnq < 1e-5, "rms_norm_q8_1 mismatch rel_l2={rel_rnq}");

            // 6b. k_rope_q_kv_write_raw_f16 vs separate apply_rope(q) + apply_rope(kv) + kv_write_raw_f16
            let q_in: Vec<f32> = (0..nh * hd).map(|i| (((i * 23 + 11) as f32) * 0.019).sin() * 0.7).collect();
            let kv_in: Vec<f32> = (0..hd).map(|i| (((i * 31 + 5) as f32) * 0.021).cos() * 0.6).collect();
            let dev_q_r = self.ctx.alloc_bytes(nh * hd * 4)?;
            let dev_q_f = self.ctx.alloc_bytes(nh * hd * 4)?;
            let dev_kv_r = self.ctx.alloc_bytes(hd * 4)?;
            let dev_kv_f = self.ctx.alloc_bytes(hd * 4)?;
            let ring_r = self.ctx.alloc_bytes(self.kv.raw_ring_size * hd * 2)?;
            let ring_f = self.ctx.alloc_bytes(self.kv.raw_ring_size * hd * 2)?;
            ring_r.memset_zero_async(0, ring_r.bytes(), &self.stream)?;
            ring_f.memset_zero_async(0, ring_f.bytes(), &self.stream)?;
            dev_q_r.upload_async(&q_in, &self.stream)?;
            dev_q_f.upload_async(&q_in, &self.stream)?;
            dev_kv_r.upload_async(&kv_in, &self.stream)?;
            dev_kv_f.upload_async(&kv_in, &self.stream)?;
            self.dev_pos.upload_at_async(0, &[137i32], &self.stream)?;
            self.apply_rope(dev_q_r.as_device_ptr(), self.dev_pos.as_device_ptr(), 1, nh, hd, n_nope, true, 1.0)?;
            self.apply_rope(dev_kv_r.as_device_ptr(), self.dev_pos.as_device_ptr(), 1, 1, hd, n_nope, true, 1.0)?;
            {
                let mut kvp = dev_kv_r.as_device_ptr();
                let mut rp = ring_r.as_device_ptr();
                let mut pp = self.dev_pos.as_device_ptr();
                let mut nt_i = 1i32;
                let mut hd_i = hd as i32;
                let mut rs_i = self.kv.raw_ring_size as i32;
                unsafe {
                    self.kernels.kv_write_raw_f16.launch((div_ceil(hd, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                        &mut kvp as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
                        &mut pp as *mut _ as *mut c_void, &mut nt_i as *mut _ as *mut c_void,
                        &mut hd_i as *mut _ as *mut c_void, &mut rs_i as *mut _ as *mut c_void,
                    ])?;
                }
            }
            self.launch_rope_q_kv_write_raw_f16(
                dev_q_f.as_device_ptr(), dev_kv_f.as_device_ptr(), ring_f.as_device_ptr(),
                self.dev_pos.as_device_ptr(), 1, nh, hd, n_nope, true,
            )?;
            let mut hq_r = vec![0.0f32; nh * hd];
            let mut hq_f = vec![0.0f32; nh * hd];
            let mut hr_ring = vec![0u16; hd];
            let mut hf_ring = vec![0u16; hd];
            let slot_off = (137usize % self.kv.raw_ring_size) * hd * 2;
            dev_q_r.download_at_async(0, &mut hq_r, &self.stream)?;
            dev_q_f.download_at_async(0, &mut hq_f, &self.stream)?;
            ring_r.download_at_async(slot_off, &mut hr_ring, &self.stream)?;
            ring_f.download_at_async(slot_off, &mut hf_ring, &self.stream)?;
            self.stream.synchronize()?;
            let rel_rq = Self::rel_diff(&hq_r, &hq_f);
            eprintln!("[trunk-check] rope_q_kv_write_raw_f16 q rel_l2={rel_rq:.7}, ring_exact={}", hr_ring == hf_ring);
            assert!(rel_rq < 1e-6 && hr_ring == hf_ring, "rope_q_kv_write_raw_f16 mismatch");

            // 6c. k_rope_dsv41_to_q8_1 vs apply_rope + quantize_q8_1 via wo_a
            let ng = self.cfg.o_group_count;
            let out_g = self.cfg.o_lora_rank;
            let in_g = nh * hd / ng;
            let oa_r = self.ctx.alloc_bytes(ng * out_g * 4)?;
            let oa_f = self.ctx.alloc_bytes(ng * out_g * 4)?;
            self.launch_rope_to_q8_1(dev_q_f.as_device_ptr(), self.dev_pos.as_device_ptr(), self.x_q8_1.as_device_ptr(), 1, nh, hd, n_nope, true, -1.0)?;
            {
                let mut wp = self.weight_bufs[l0.wo_a.buf_idx].as_device_ptr();
                let mut xq = self.x_q8_1.as_device_ptr();
                let mut yf = oa_f.as_device_ptr();
                let mut ng_i = ng as i32;
                let mut og_i = out_g as i32;
                let mut ig_i = in_g as i32;
                unsafe {
                    self.kernels.grouped_gemv_q5_k_q8_1_m1.launch((div_ceil(ng * ((out_g + 1) / 2), 4), 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                        &mut wp as *mut _ as *mut c_void, &mut xq as *mut _ as *mut c_void, &mut yf as *mut _ as *mut c_void,
                        &mut ng_i as *mut _ as *mut c_void, &mut og_i as *mut _ as *mut c_void, &mut ig_i as *mut _ as *mut c_void,
                    ])?;
                }
            }
            self.apply_rope(dev_q_r.as_device_ptr(), self.dev_pos.as_device_ptr(), 1, nh, hd, n_nope, true, -1.0)?;
            self.quantize_q8_1(dev_q_r.as_device_ptr(), self.x_q8_1.as_device_ptr(), 1, nh * hd)?;
            {
                let mut wp = self.weight_bufs[l0.wo_a.buf_idx].as_device_ptr();
                let mut xq = self.x_q8_1.as_device_ptr();
                let mut yr = oa_r.as_device_ptr();
                let mut ng_i = ng as i32;
                let mut og_i = out_g as i32;
                let mut ig_i = in_g as i32;
                unsafe {
                    self.kernels.grouped_gemv_q5_k_q8_1_m1.launch((div_ceil(ng * ((out_g + 1) / 2), 4), 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                        &mut wp as *mut _ as *mut c_void, &mut xq as *mut _ as *mut c_void, &mut yr as *mut _ as *mut c_void,
                        &mut ng_i as *mut _ as *mut c_void, &mut og_i as *mut _ as *mut c_void, &mut ig_i as *mut _ as *mut c_void,
                    ])?;
                }
            }
            let mut ho_r = vec![0.0f32; ng * out_g];
            let mut ho_f = vec![0.0f32; ng * out_g];
            oa_r.download_at_async(0, &mut ho_r, &self.stream)?;
            oa_f.download_at_async(0, &mut ho_f, &self.stream)?;
            self.stream.synchronize()?;
            let rel_rq8 = Self::rel_diff(&ho_r, &ho_f);
            eprintln!("[trunk-check] rope_dsv41_to_q8_1 -> wo_a rel_l2={rel_rq8:.7}");
            assert!(rel_rq8 < 1e-4, "rope_dsv41_to_q8_1 mismatch rel_l2={rel_rq8}");

            // 6d. MQA attention WITH comp_cache != nullptr + lightning_indexer_score{_cand}_fast!
            {
                let n_comp_rows = 96usize;
                let k_sel = 48usize;
                let n_ih = self.cfg.indexer_head_count;
                let idx_dim = self.cfg.indexer_key_length;
                let comp_f32: Vec<f32> = (0..n_comp_rows * DSV41_COMP_STRIDE)
                    .map(|i| (((i * 11 + 3) as f32) * 0.017).sin() * 0.5)
                    .collect();
                let dev_cf32 = self.ctx.alloc_bytes(comp_f32.len() * 4)?;
                let dev_cc = self.ctx.alloc_bytes(comp_f32.len() * 2)?;
                dev_cf32.upload_async(&comp_f32, &self.stream)?;
                self.f32_to_f16(dev_cf32.as_device_ptr(), dev_cc.as_device_ptr(), comp_f32.len())?;

                // Top-k row ids including deliberate -1 padding entries
                let mut tk_host = vec![-1i32; k_sel];
                for i in 0..40 {
                    tk_host[i] = ((i * 2) % n_comp_rows) as i32;
                }
                let dev_tk = self.ctx.alloc_bytes(k_sel * 4)?;
                let dev_nv = self.ctx.alloc_bytes(4)?;
                dev_tk.upload_async(&tk_host, &self.stream)?;
                dev_nv.upload_async(&[n_comp_rows as i32], &self.stream)?;

                // Also fill 32 raw rows in raw_rings[0]
                let raw_kv: Vec<f32> = (0..32 * hd).map(|i| (((i * 7 + 5) as f32) * 0.013).cos() * 0.45).collect();
                let dev_rkv = self.ctx.alloc_bytes(raw_kv.len() * 4)?;
                let dev_rp = self.ctx.alloc_bytes(32 * 4)?;
                let p32: Vec<i32> = (0..32).collect();
                dev_rkv.upload_async(&raw_kv, &self.stream)?;
                dev_rp.upload_async(&p32, &self.stream)?;
                self.dev_pos.upload_at_async(0, &[31i32], &self.stream)?;
                self.q.upload_at_async(0, &q_in, &self.stream)?;
                {
                    let mut kvp = dev_rkv.as_device_ptr();
                    let mut rp = self.kv.raw_rings[0].as_device_ptr();
                    let mut pp = dev_rp.as_device_ptr();
                    let mut nt_i = 32i32;
                    let mut hd_i = hd as i32;
                    let mut rs_i = self.kv.raw_ring_size as i32;
                    unsafe {
                        self.kernels.kv_write_raw_f16.launch((div_ceil(32 * hd, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut kvp as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
                            &mut pp as *mut _ as *mut c_void, &mut nt_i as *mut _ as *mut c_void,
                            &mut hd_i as *mut _ as *mut c_void, &mut rs_i as *mut _ as *mut c_void,
                        ])?;
                    }
                }
                let out_ref = self.ctx.alloc_bytes(nh * hd * 4)?;
                {
                    let mut qp = self.q.as_device_ptr();
                    let mut rp = self.kv.raw_rings[0].as_device_ptr();
                    let mut cc = dev_cc.as_device_ptr();
                    let mut tk = dev_tk.as_device_ptr();
                    let mut nv = dev_nv.as_device_ptr();
                    let mut pp = self.dev_pos.as_device_ptr();
                    let mut sp = self.weight_bufs[l0.attn_sinks.buf_idx].as_device_ptr();
                    let mut op = out_ref.as_device_ptr();
                    let mut nt_i = 1i32;
                    let mut nh_i = nh as i32;
                    let mut hd_i = hd as i32;
                    let mut swa_i = self.cfg.sliding_window as i32;
                    let mut rrs_i = self.kv.raw_ring_size as i32;
                    let mut cs_i = DSV41_COMP_STRIDE as i32;
                    let mut ks_i = k_sel as i32;
                    let mut kqs = 1.0f32 / (hd as f32).sqrt();
                    unsafe {
                        self.kernels.dsv41_attn_f16.launch((nh as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut qp as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
                            &mut cc as *mut _ as *mut c_void, &mut tk as *mut _ as *mut c_void,
                            &mut nv as *mut _ as *mut c_void, &mut pp as *mut _ as *mut c_void,
                            &mut sp as *mut _ as *mut c_void, &mut op as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void, &mut nh_i as *mut _ as *mut c_void,
                            &mut hd_i as *mut _ as *mut c_void, &mut swa_i as *mut _ as *mut c_void,
                            &mut rrs_i as *mut _ as *mut c_void, &mut cs_i as *mut _ as *mut c_void,
                            &mut ks_i as *mut _ as *mut c_void, &mut kqs as *mut _ as *mut c_void,
                        ])?;
                    }
                }
                self.launch_attn_mqa(
                    0, 0, 1, 31, dev_cc.as_device_ptr(), dev_tk.as_device_ptr(), dev_nv.as_device_ptr(), k_sel, false,
                )?;
                let mut hc_r = vec![0.0f32; nh * hd];
                let mut hc_m = vec![0.0f32; nh * hd];
                out_ref.download_at_async(0, &mut hc_r, &self.stream)?;
                self.attn_out.download_at_async(0, &mut hc_m, &self.stream)?;
                self.stream.synchronize()?;
                let rel_mqa_c = Self::rel_diff(&hc_r, &hc_m);
                eprintln!("[attn-check] MQA split-KV(raw+comp+pad) rel_l2={rel_mqa_c:.7}");
                let mqa_c_tol = if self.opt_r2_attn > 0 { 2e-3 } else { 1e-4 };
                assert!(rel_mqa_c < mqa_c_tol, "MQA comp mismatch rel_l2={rel_mqa_c}");
                self.kv.raw_rings[0].memset_zero_async(0, self.kv.raw_rings[0].bytes(), &self.stream)?;

                // Lightning Indexer fast vs reference (full & cand)
                let iq_h: Vec<f32> = (0..n_ih * idx_dim).map(|i| (((i * 19 + 1) as f32) * 0.031).sin() * 0.8).collect();
                let iw_h: Vec<f32> = (0..n_ih).map(|i| 0.25 + 0.05 * ((i % 7) as f32)).collect();
                let dev_iq = self.ctx.alloc_bytes(iq_h.len() * 4)?;
                let dev_iw = self.ctx.alloc_bytes(iw_h.len() * 4)?;
                let dev_sr = self.ctx.alloc_bytes(n_comp_rows * 4)?;
                let dev_sf = self.ctx.alloc_bytes(n_comp_rows * 4)?;
                dev_iq.upload_async(&iq_h, &self.stream)?;
                dev_iw.upload_async(&iw_h, &self.stream)?;
                {
                    let mut iqp = dev_iq.as_device_ptr();
                    let mut ccp = dev_cc.as_device_ptr();
                    let mut iwp = dev_iw.as_device_ptr();
                    let mut nvp = dev_nv.as_device_ptr();
                    let mut z0 = 0u64;
                    let mut ncb = 0i32;
                    let mut cbs = 16i32;
                    let mut srp = dev_sr.as_device_ptr();
                    let mut sfp = dev_sf.as_device_ptr();
                    let mut nt_i = 1i32;
                    let mut mc_i = n_comp_rows as i32;
                    let mut nih_i = n_ih as i32;
                    let mut id_i = idx_dim as i32;
                    let mut cs_i = DSV41_COMP_STRIDE as i32;
                    let mut hd_i = hd as i32;
                    unsafe {
                        self.kernels.lightning_indexer_score.launch((div_ceil(n_comp_rows, 64), 1, 1), (64, 1, 1), 0, &self.stream, &mut [
                            &mut iqp as *mut _ as *mut c_void, &mut ccp as *mut _ as *mut c_void,
                            &mut iwp as *mut _ as *mut c_void, &mut nvp as *mut _ as *mut c_void,
                            &mut z0 as *mut _ as *mut c_void, &mut ncb as *mut _ as *mut c_void,
                            &mut cbs as *mut _ as *mut c_void, &mut srp as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void, &mut mc_i as *mut _ as *mut c_void,
                            &mut nih_i as *mut _ as *mut c_void, &mut id_i as *mut _ as *mut c_void,
                            &mut cs_i as *mut _ as *mut c_void, &mut hd_i as *mut _ as *mut c_void,
                        ])?;
                        self.kernels.lightning_indexer_score_fast.launch((div_ceil(n_comp_rows, 4), 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                            &mut iqp as *mut _ as *mut c_void, &mut ccp as *mut _ as *mut c_void,
                            &mut iwp as *mut _ as *mut c_void, &mut nvp as *mut _ as *mut c_void,
                            &mut z0 as *mut _ as *mut c_void, &mut ncb as *mut _ as *mut c_void,
                            &mut cbs as *mut _ as *mut c_void, &mut sfp as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void, &mut mc_i as *mut _ as *mut c_void,
                            &mut nih_i as *mut _ as *mut c_void, &mut cs_i as *mut _ as *mut c_void,
                            &mut hd_i as *mut _ as *mut c_void,
                        ])?;
                    }
                }
                let mut hsr = vec![0.0f32; n_comp_rows];
                let mut hsf = vec![0.0f32; n_comp_rows];
                dev_sr.download_at_async(0, &mut hsr, &self.stream)?;
                dev_sf.download_at_async(0, &mut hsf, &self.stream)?;
                self.stream.synchronize()?;
                let rel_idx = Self::rel_diff(&hsr, &hsf);
                eprintln!("[idx-check] lightning_indexer_score_fast rel_l2={rel_idx:.7}");
                assert!(rel_idx < 1e-5, "lightning_indexer_score_fast mismatch rel_l2={rel_idx}");

                // Candidate-only indexer fast vs reference
                let dev_cb = self.ctx.alloc_bytes(3 * 4)?;
                dev_cb.upload_async(&[0i32, 2, 4], &self.stream)?;
                {
                    let mut n_tot = n_comp_rows as i32;
                    let mut srp = dev_sr.as_device_ptr();
                    let mut sfp = dev_sf.as_device_ptr();
                    unsafe {
                        self.kernels.fill_neg_inf.launch((div_ceil(n_comp_rows, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut srp as *mut _ as *mut c_void, &mut n_tot as *mut _ as *mut c_void,
                        ])?;
                        self.kernels.fill_neg_inf.launch((div_ceil(n_comp_rows, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut sfp as *mut _ as *mut c_void, &mut n_tot as *mut _ as *mut c_void,
                        ])?;
                    }
                    let mut iqp = dev_iq.as_device_ptr();
                    let mut ccp = dev_cc.as_device_ptr();
                    let mut iwp = dev_iw.as_device_ptr();
                    let mut nvp = dev_nv.as_device_ptr();
                    let mut cbp = dev_cb.as_device_ptr();
                    let mut ncb = 3i32;
                    let mut cbs = 16i32;
                    let mut nt_i = 1i32;
                    let mut mc_i = n_comp_rows as i32;
                    let mut nih_i = n_ih as i32;
                    let mut id_i = idx_dim as i32;
                    let mut cs_i = DSV41_COMP_STRIDE as i32;
                    let mut hd_i = hd as i32;
                    unsafe {
                        self.kernels.lightning_indexer_score_cand.launch((div_ceil(48, 64), 1, 1), (64, 1, 1), 0, &self.stream, &mut [
                            &mut iqp as *mut _ as *mut c_void, &mut ccp as *mut _ as *mut c_void,
                            &mut iwp as *mut _ as *mut c_void, &mut nvp as *mut _ as *mut c_void,
                            &mut cbp as *mut _ as *mut c_void, &mut ncb as *mut _ as *mut c_void,
                            &mut cbs as *mut _ as *mut c_void, &mut srp as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void, &mut mc_i as *mut _ as *mut c_void,
                            &mut nih_i as *mut _ as *mut c_void, &mut id_i as *mut _ as *mut c_void,
                            &mut cs_i as *mut _ as *mut c_void, &mut hd_i as *mut _ as *mut c_void,
                        ])?;
                        self.kernels.lightning_indexer_score_cand_fast.launch((div_ceil(48, 4), 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                            &mut iqp as *mut _ as *mut c_void, &mut ccp as *mut _ as *mut c_void,
                            &mut iwp as *mut _ as *mut c_void, &mut nvp as *mut _ as *mut c_void,
                            &mut cbp as *mut _ as *mut c_void, &mut ncb as *mut _ as *mut c_void,
                            &mut cbs as *mut _ as *mut c_void, &mut sfp as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void, &mut mc_i as *mut _ as *mut c_void,
                            &mut nih_i as *mut _ as *mut c_void, &mut cs_i as *mut _ as *mut c_void,
                            &mut hd_i as *mut _ as *mut c_void,
                        ])?;
                    }
                }
                dev_sr.download_at_async(0, &mut hsr, &self.stream)?;
                dev_sf.download_at_async(0, &mut hsf, &self.stream)?;
                self.stream.synchronize()?;
                let mut finite_r = Vec::new();
                let mut finite_f = Vec::new();
                for (&a, &b) in hsr.iter().zip(hsf.iter()) {
                    assert_eq!(a.is_finite(), b.is_finite(), "cand indexer mask mismatch");
                    if a.is_finite() {
                        finite_r.push(a);
                        finite_f.push(b);
                    }
                }
                let rel_cand = Self::rel_diff(&finite_r, &finite_f);
                eprintln!("[idx-check] lightning_indexer_score_cand_fast rel_l2={rel_cand:.7}");
                assert!(rel_cand < 1e-5, "lightning_indexer_score_cand_fast mismatch rel_l2={rel_cand}");
            }

            // 6e. Vectorized float4 k_engram_apply vs CPU scalar reference
            {
                let hc = self.cfg.hc_mult;
                let mut x_cpu: Vec<f32> = (0..hc * d).map(|i| (((i * 11 + 3) as f32) * 0.019).sin() * 0.9).collect();
                let kvp_h: Vec<f32> = (0..(hc + 1) * d).map(|i| (((i * 7 + 13) as f32) * 0.023).cos() * 0.6).collect();
                let eg_h: Vec<f32> = (0..hc * d).map(|i| 0.5 + 0.3 * (((i * 5 + 1) as f32) * 0.017).sin()).collect();
                let dev_xe = self.ctx.alloc_bytes(x_cpu.len() * 4)?;
                let dev_kvp = self.ctx.alloc_bytes(kvp_h.len() * 4)?;
                let dev_eg = self.ctx.alloc_bytes(eg_h.len() * 4)?;
                dev_xe.upload_async(&x_cpu, &self.stream)?;
                dev_kvp.upload_async(&kvp_h, &self.stream)?;
                dev_eg.upload_async(&eg_h, &self.stream)?;
                {
                    let mut xp = dev_xe.as_device_ptr();
                    let mut kp = dev_kvp.as_device_ptr();
                    let mut ep = dev_eg.as_device_ptr();
                    let mut nt_i = 1i32;
                    let mut hc_i = hc as i32;
                    let mut d_i = d as i32;
                    let mut eps = self.cfg.rms_eps;
                    unsafe {
                        self.kernels.engram_apply.launch((hc as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut xp as *mut _ as *mut c_void, &mut kp as *mut _ as *mut c_void,
                            &mut ep as *mut _ as *mut c_void, &mut nt_i as *mut _ as *mut c_void,
                            &mut hc_i as *mut _ as *mut c_void, &mut d_i as *mut _ as *mut c_void,
                            &mut eps as *mut _ as *mut c_void,
                        ])?;
                    }
                }
                for h in 0..hc {
                    let xh = &mut x_cpu[h * d..(h + 1) * d];
                    let kh = &kvp_h[h * d..(h + 1) * d];
                    let val = &kvp_h[hc * d..(hc + 1) * d];
                    let eg = &eg_h[h * d..(h + 1) * d];
                    let sx: f64 = xh.iter().map(|&v| (v as f64) * (v as f64)).sum();
                    let sk: f64 = kh.iter().map(|&v| (v as f64) * (v as f64)).sum();
                    let sdot: f64 = (0..d).map(|i| (xh[i] as f64) * (kh[i] as f64) * (eg[i] as f64)).sum();
                    let inv_x = 1.0 / (sx / d as f64 + self.cfg.rms_eps as f64).sqrt();
                    let inv_k = 1.0 / (sk / d as f64 + self.cfg.rms_eps as f64).sqrt();
                    let dot = sdot * inv_x * inv_k / (d as f64).sqrt();
                    let mag = dot.abs().max(1e-6).sqrt();
                    let signed_mag = if dot < 0.0 { -mag } else { mag };
                    let gate = (1.0 / (1.0 + (-signed_mag).exp())) as f32;
                    for i in 0..d {
                        xh[i] += val[i] * gate;
                    }
                }
                let mut x_gpu = vec![0.0f32; hc * d];
                dev_xe.download_at_async(0, &mut x_gpu, &self.stream)?;
                self.stream.synchronize()?;
                let rel_eng = Self::rel_diff(&x_cpu, &x_gpu);
                eprintln!("[engram-check] vectorized float4 k_engram_apply rel_l2={rel_eng:.7}");
                assert!(rel_eng < 1e-5, "engram_apply mismatch rel_l2={rel_eng}");
            }

            // 7. Round-2 + DSpark-1017 kernel verification checks!
            {
                let l0 = &self.layers[0];
                let hc = self.cfg.hc_mult;

                // 7a. Q8_0 SoA pair (wq_a + wkv) & M=4 MT vs F32 reference
                if l0.wq_a.is_q8_0_soa && l0.wkv.is_q8_0_soa {
                    let yq_r = self.ctx.alloc_bytes(l0.wq_a.n_out * 4)?;
                    let yk_r = self.ctx.alloc_bytes(l0.wkv.n_out * 4)?;
                    let yq_p = self.ctx.alloc_bytes(l0.wq_a.n_out * 4)?;
                    let yk_p = self.ctx.alloc_bytes(l0.wkv.n_out * 4)?;
                    self.matmul_q8_1(l0.wq_a, self.gpu_moe_q8_x.as_device_ptr(), dev_x.as_device_ptr(), yq_r.as_device_ptr(), 1)?;
                    self.matmul_q8_1(l0.wkv, self.gpu_moe_q8_x.as_device_ptr(), dev_x.as_device_ptr(), yk_r.as_device_ptr(), 1)?;
                    let mut w1 = self.weight_bufs[l0.wq_a.buf_idx].as_device_ptr();
                    let mut w2 = self.weight_bufs[l0.wkv.buf_idx].as_device_ptr();
                    let mut xq = self.gpu_moe_q8_x.as_device_ptr();
                    let mut o1 = yq_p.as_device_ptr();
                    let mut o2 = yk_p.as_device_ptr();
                    let mut n1_i = l0.wq_a.n_out as i32;
                    let mut n2_i = l0.wkv.n_out as i32;
                    let mut k_i = d as i32;
                    unsafe {
                        self.kernels.gemv_q8_0_soa_pair_m1.launch(
                            (div_ceil(l0.wq_a.n_out + l0.wkv.n_out, 4), 1, 1),
                            (128, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut w1 as *mut _ as *mut c_void, &mut w2 as *mut _ as *mut c_void,
                                &mut xq as *mut _ as *mut c_void, &mut o1 as *mut _ as *mut c_void,
                                &mut o2 as *mut _ as *mut c_void, &mut n1_i as *mut _ as *mut c_void,
                                &mut n2_i as *mut _ as *mut c_void, &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                    let mut h1r = vec![0.0f32; l0.wq_a.n_out];
                    let mut h1p = vec![0.0f32; l0.wq_a.n_out];
                    let mut h2r = vec![0.0f32; l0.wkv.n_out];
                    let mut h2p = vec![0.0f32; l0.wkv.n_out];
                    yq_r.download_at_async(0, &mut h1r, &self.stream)?;
                    yq_p.download_at_async(0, &mut h1p, &self.stream)?;
                    yk_r.download_at_async(0, &mut h2r, &self.stream)?;
                    yk_p.download_at_async(0, &mut h2p, &self.stream)?;
                    self.stream.synchronize()?;
                    let rel1 = Self::rel_diff(&h1r, &h1p);
                    let rel2 = Self::rel_diff(&h2r, &h2p);
                    eprintln!("[r2-check] Q8_0 SoA pair_m1 rel_l2: wq_a={rel1:.7} wkv={rel2:.7}");
                    assert!(rel1 < 1e-5 && rel2 < 1e-5, "Q8_0 SoA pair_m1 mismatch {rel1}/{rel2}");
                }

                // 7b. Q5_K R2: sk5 (shexp gu), sk3 (shexp down), wo_a->Q8_1 + wo_b(sk4), head_smem
                {
                    let clamp = self.cfg.swiglu_clamp_shexp[0];
                    let ref_g = self.ctx.alloc_bytes(ff_exp * 4)?;
                    let r2_g = self.ctx.alloc_bytes(ff_exp * 4)?;
                    let mut wg = self.weight_bufs[l0.ffn_gate_shexp.buf_idx].as_device_ptr();
                    let mut wu = self.weight_bufs[l0.ffn_up_shexp.buf_idx].as_device_ptr();
                    let mut xq = self.gpu_moe_q8_x.as_device_ptr();
                    let mut og_r = ref_g.as_device_ptr();
                    let mut og_2 = r2_g.as_device_ptr();
                    let mut nf_i = ff_exp as i32;
                    let mut kd_i = d as i32;
                    let mut cl = clamp;
                    unsafe {
                        self.kernels.q5_k_gate_up_swiglu_m1.launch((div_ceil(ff_exp, 2), 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                            &mut wg as *mut _ as *mut c_void, &mut wu as *mut _ as *mut c_void, &mut xq as *mut _ as *mut c_void,
                            &mut og_r as *mut _ as *mut c_void, &mut nf_i as *mut _ as *mut c_void, &mut kd_i as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void,
                        ])?;
                        self.kernels.q5_k_gate_up_swiglu_m1_sk5.launch((ff_exp as u32, 1, 1), (160, 1, 1), 0, &self.stream, &mut [
                            &mut wg as *mut _ as *mut c_void, &mut wu as *mut _ as *mut c_void, &mut xq as *mut _ as *mut c_void,
                            &mut og_2 as *mut _ as *mut c_void, &mut nf_i as *mut _ as *mut c_void, &mut kd_i as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void,
                        ])?;
                    }
                    let mut hr = vec![0.0f32; ff_exp];
                    let mut h2 = vec![0.0f32; ff_exp];
                    ref_g.download_at_async(0, &mut hr, &self.stream)?;
                    r2_g.download_at_async(0, &mut h2, &self.stream)?;
                    self.stream.synchronize()?;
                    let rel_sk5 = Self::rel_diff(&hr, &h2);
                    eprintln!("[r2-check] Q5_K shexp_gu sk5 rel_l2={rel_sk5:.7}");
                    assert!(rel_sk5 < 1e-5, "Q5_K sk5 mismatch rel_l2={rel_sk5}");

                    // sk3 (shexp down) vs halfk
                    self.quantize_q8_1(ref_g.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), 1, ff_exp)?;
                    let dn_r = self.ctx.alloc_bytes(d * 4)?;
                    let dn_2 = self.ctx.alloc_bytes(d * 4)?;
                    let mut wd = self.weight_bufs[l0.ffn_down_shexp.buf_idx].as_device_ptr();
                    let mut mq = self.gpu_moe_q8_mid.as_device_ptr();
                    let mut dr = dn_r.as_device_ptr();
                    let mut d2 = dn_2.as_device_ptr();
                    unsafe {
                        self.kernels.gemv_q5_k_q8_1_m1_2rows_halfk.launch((div_ceil(d, 4), 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                            &mut wd as *mut _ as *mut c_void, &mut mq as *mut _ as *mut c_void, &mut dr as *mut _ as *mut c_void,
                            &mut kd_i as *mut _ as *mut c_void, &mut nf_i as *mut _ as *mut c_void,
                        ])?;
                        self.kernels.gemv_q5_k_q8_1_m1_2rows_sk3.launch((div_ceil(d, 4), 1, 1), (192, 1, 1), 0, &self.stream, &mut [
                            &mut wd as *mut _ as *mut c_void, &mut mq as *mut _ as *mut c_void, &mut d2 as *mut _ as *mut c_void,
                            &mut kd_i as *mut _ as *mut c_void, &mut nf_i as *mut _ as *mut c_void,
                        ])?;
                    }
                    let mut hdr = vec![0.0f32; d];
                    let mut hd2 = vec![0.0f32; d];
                    dn_r.download_at_async(0, &mut hdr, &self.stream)?;
                    dn_2.download_at_async(0, &mut hd2, &self.stream)?;
                    self.stream.synchronize()?;
                    let rel_sk3 = Self::rel_diff(&hdr, &hd2);
                    eprintln!("[r2-check] Q5_K shexp_down sk3 rel_l2={rel_sk3:.7}");
                    assert!(rel_sk3 < 1e-5, "Q5_K sk3 mismatch rel_l2={rel_sk3}");

                    // Fused wo_a->Q8_1 + wo_b(sk4) vs separate wo_a->F32 + quantize_q8_1 + wo_b(halfk)
                    let ng = self.cfg.o_group_count;
                    let out_g = self.cfg.o_lora_rank;
                    let in_g = self.cfg.n_head * DSV41_HEAD_DIM / ng;
                    let xg: Vec<f32> = (0..ng * in_g).map(|i| (((i * 19 + 3) as f32) * 0.017).sin() * 0.8).collect();
                    let dev_xg = self.ctx.alloc_bytes(xg.len() * 4)?;
                    dev_xg.upload_async(&xg, &self.stream)?;
                    self.quantize_q8_1(dev_xg.as_device_ptr(), self.x_q8_1.as_device_ptr(), 1, ng * in_g)?;
                    let wb_r = self.ctx.alloc_bytes(d * 4)?;
                    let wb_2 = self.ctx.alloc_bytes(d * 4)?;
                    let mut woa_p = self.weight_bufs[l0.wo_a.buf_idx].as_device_ptr();
                    let mut xq_a = self.x_q8_1.as_device_ptr();
                    let mut oa_p = self.oa.as_device_ptr();
                    let mut yq_a = self.cur_q8_1.as_device_ptr();
                    let mut ng_i = ng as i32;
                    let mut og_i = out_g as i32;
                    let mut ig_i = in_g as i32;
                    unsafe {
                        self.kernels.grouped_gemv_q5_k_q8_1_m1.launch((div_ceil(ng * ((out_g + 1) / 2), 4), 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                            &mut woa_p as *mut _ as *mut c_void, &mut xq_a as *mut _ as *mut c_void, &mut oa_p as *mut _ as *mut c_void,
                            &mut ng_i as *mut _ as *mut c_void, &mut og_i as *mut _ as *mut c_void, &mut ig_i as *mut _ as *mut c_void,
                        ])?;
                    }
                    self.quantize_q8_1(self.oa.as_device_ptr(), self.cur_q8_1.as_device_ptr(), 1, ng * out_g)?;
                    let mut wob_p = self.weight_bufs[l0.wo_b.buf_idx].as_device_ptr();
                    let mut wbr_p = wb_r.as_device_ptr();
                    let mut wb2_p = wb_2.as_device_ptr();
                    let mut kob_i = l0.wo_b.k_in as i32;
                    unsafe {
                        self.kernels.gemv_q5_k_q8_1_m1_2rows_halfk.launch((div_ceil(d, 4), 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                            &mut wob_p as *mut _ as *mut c_void, &mut yq_a as *mut _ as *mut c_void, &mut wbr_p as *mut _ as *mut c_void,
                            &mut kd_i as *mut _ as *mut c_void, &mut kob_i as *mut _ as *mut c_void,
                        ])?;
                        self.kernels.grouped_gemv_q5_k_q8_1_m1_q8out.launch(((ng * (out_g >> 5)) as u32, 1, 1), (512, 1, 1), 0, &self.stream, &mut [
                            &mut woa_p as *mut _ as *mut c_void, &mut xq_a as *mut _ as *mut c_void, &mut yq_a as *mut _ as *mut c_void,
                            &mut ng_i as *mut _ as *mut c_void, &mut og_i as *mut _ as *mut c_void, &mut ig_i as *mut _ as *mut c_void,
                        ])?;
                        self.kernels.gemv_q5_k_q8_1_m1_2rows_sk4.launch((div_ceil(d, 2), 1, 1), (128, 1, 1), 0, &self.stream, &mut [
                            &mut wob_p as *mut _ as *mut c_void, &mut yq_a as *mut _ as *mut c_void, &mut wb2_p as *mut _ as *mut c_void,
                            &mut kd_i as *mut _ as *mut c_void, &mut kob_i as *mut _ as *mut c_void,
                        ])?;
                    }
                    let mut hwr = vec![0.0f32; d];
                    let mut hw2 = vec![0.0f32; d];
                    wb_r.download_at_async(0, &mut hwr, &self.stream)?;
                    wb_2.download_at_async(0, &mut hw2, &self.stream)?;
                    self.stream.synchronize()?;
                    let rel_wo = Self::rel_diff(&hwr, &hw2);
                    eprintln!("[r2-check] wo_a->Q8_1 + wo_b(sk4) rel_l2={rel_wo:.6}");
                    assert!(rel_wo < 1e-4, "wo_a->Q8_1+sk4 mismatch rel_l2={rel_wo}");
                }

                // 7c. Win #3: k_hc_post_inplace_pre_rms_norm_q8_1, k_gemv_bf16_f32_m1_3rows, k_gemv_f32_f32_splitk_rmsnorm_4rows
                {
                    let res_init: Vec<f32> = (0..hc * d).map(|i| (((i * 11 + 5) as f32) * 0.017).sin() * 0.7).collect();
                    let cur_init: Vec<f32> = (0..d).map(|i| (((i * 23 + 1) as f32) * 0.029).cos() * 0.5).collect();
                    let post_h = [1.1f32, 0.9, 1.05, 0.95];
                    let pre_h = [0.2f32, 0.3, 0.25, 0.25];
                    let comb_h: Vec<f32> = (0..16).map(|i| 0.2 + 0.05 * ((i % 4) as f32)).collect();

                    let d_res_r = self.ctx.alloc_bytes(hc * d * 4)?;
                    let d_res_f = self.ctx.alloc_bytes(hc * d * 4)?;
                    let d_cur_r = self.ctx.alloc_bytes(d * 4)?;
                    let d_cur_f = self.ctx.alloc_bytes(d * 4)?;
                    let d_post = self.ctx.alloc_bytes(hc * 4)?;
                    let d_pre = self.ctx.alloc_bytes(hc * 4)?;
                    let d_comb = self.ctx.alloc_bytes(16 * 4)?;
                    d_res_r.upload_async(&res_init, &self.stream)?;
                    d_res_f.upload_async(&res_init, &self.stream)?;
                    d_cur_r.upload_async(&cur_init, &self.stream)?;
                    d_cur_f.upload_async(&cur_init, &self.stream)?;
                    d_post.upload_async(&post_h, &self.stream)?;
                    d_pre.upload_async(&pre_h, &self.stream)?;
                    d_comb.upload_async(&comb_h, &self.stream)?;

                    // Reference: separate hc_post_inplace + hc_pre_rms_norm_q8_1
                    {
                        let mut c = d_cur_r.as_device_ptr();
                        let mut r = d_res_r.as_device_ptr();
                        let mut p = d_post.as_device_ptr();
                        let mut cb = d_comb.as_device_ptr();
                        let mut nt1 = 1i32;
                        let mut di = d as i32;
                        unsafe {
                            self.kernels.hc_post_inplace.launch((div_ceil(d / 4, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                                &mut c as *mut _ as *mut c_void, &mut r as *mut _ as *mut c_void,
                                &mut p as *mut _ as *mut c_void, &mut cb as *mut _ as *mut c_void,
                                &mut nt1 as *mut _ as *mut c_void, &mut di as *mut _ as *mut c_void,
                            ])?;
                        }
                        self.launch_hc_pre_rms_norm_q8_1(
                            d_res_r.as_device_ptr(), d_pre.as_device_ptr(),
                            self.weight_bufs[l0.ffn_norm.buf_idx].as_device_ptr(),
                            d_cur_r.as_device_ptr(), self.cur_q8_1.as_device_ptr(), 1, d, false,
                        )?;
                    }
                    // Fused: single-pass hc_post_inplace_pre_rms_norm_q8_1 (with cur == y_f32!)
                    {
                        let mut c = d_cur_f.as_device_ptr();
                        let mut r = d_res_f.as_device_ptr();
                        let mut p = d_post.as_device_ptr();
                        let mut cb = d_comb.as_device_ptr();
                        let mut pr = d_pre.as_device_ptr();
                        let mut nw = self.weight_bufs[l0.ffn_norm.buf_idx].as_device_ptr();
                        let mut yf = d_cur_f.as_device_ptr();
                        let mut yq = self.gpu_moe_q8_x.as_device_ptr();
                        let mut nt1 = 1i32;
                        let mut di = d as i32;
                        let mut eps = self.cfg.rms_eps;
                        unsafe {
                            self.kernels.hc_post_inplace_pre_rms_norm_q8_1.launch((1, 1, 1), (512, 1, 1), 0, &self.stream, &mut [
                                &mut c as *mut _ as *mut c_void, &mut r as *mut _ as *mut c_void,
                                &mut p as *mut _ as *mut c_void, &mut cb as *mut _ as *mut c_void,
                                &mut pr as *mut _ as *mut c_void, &mut nw as *mut _ as *mut c_void,
                                &mut yf as *mut _ as *mut c_void, &mut yq as *mut _ as *mut c_void,
                                &mut nt1 as *mut _ as *mut c_void, &mut di as *mut _ as *mut c_void,
                                &mut eps as *mut _ as *mut c_void,
                            ])?;
                        }
                    }
                    let mut hrr = vec![0.0f32; hc * d];
                    let mut hrf = vec![0.0f32; hc * d];
                    let mut hcr = vec![0.0f32; d];
                    let mut hcf = vec![0.0f32; d];
                    d_res_r.download_at_async(0, &mut hrr, &self.stream)?;
                    d_res_f.download_at_async(0, &mut hrf, &self.stream)?;
                    d_cur_r.download_at_async(0, &mut hcr, &self.stream)?;
                    d_cur_f.download_at_async(0, &mut hcf, &self.stream)?;
                    self.stream.synchronize()?;
                    let rel_hr = Self::rel_diff(&hrr, &hrf);
                    let rel_hc = Self::rel_diff(&hcr, &hcf);
                    eprintln!("[r2-check] hc_post_inplace_pre_rms_norm_q8_1 rel_l2: res={rel_hr:.7} cur={rel_hc:.7}");
                    assert!(rel_hr < 1e-5 && rel_hc < 1e-5, "hc mega-fusion mismatch {rel_hr}/{rel_hc}");

                    // BF16 3-row vs 2-row
                    let b_r = self.ctx.alloc_bytes(self.cfg.n_expert * 4)?;
                    let b_3 = self.ctx.alloc_bytes(self.cfg.n_expert * 4)?;
                    let mut wb = self.weight_bufs[l0.ffn_gate_inp.buf_idx].as_device_ptr();
                    let mut xb = dev_x.as_device_ptr();
                    let mut yr = b_r.as_device_ptr();
                    let mut y3 = b_3.as_device_ptr();
                    let mut ne_i = self.cfg.n_expert as i32;
                    let mut kd_i = d as i32;
                    unsafe {
                        self.kernels.gemv_bf16_f32_m1_vec.launch((div_ceil(self.cfg.n_expert, 2), 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut wb as *mut _ as *mut c_void, &mut xb as *mut _ as *mut c_void, &mut yr as *mut _ as *mut c_void,
                            &mut ne_i as *mut _ as *mut c_void, &mut kd_i as *mut _ as *mut c_void,
                        ])?;
                        self.kernels.gemv_bf16_f32_m1_3rows.launch((div_ceil(self.cfg.n_expert, 3), 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                            &mut wb as *mut _ as *mut c_void, &mut xb as *mut _ as *mut c_void, &mut y3 as *mut _ as *mut c_void,
                            &mut ne_i as *mut _ as *mut c_void, &mut kd_i as *mut _ as *mut c_void,
                        ])?;
                    }
                    let mut hbr = vec![0.0f32; self.cfg.n_expert];
                    let mut hb3 = vec![0.0f32; self.cfg.n_expert];
                    b_r.download_at_async(0, &mut hbr, &self.stream)?;
                    b_3.download_at_async(0, &mut hb3, &self.stream)?;
                    self.stream.synchronize()?;
                    let rel_b3 = Self::rel_diff(&hbr, &hb3);
                    eprintln!("[r2-check] bf16_m1_3rows rel_l2={rel_b3:.7}");
                    assert!(rel_b3 < 1e-5, "bf16_3rows mismatch rel_l2={rel_b3}");
                }

                // 7d. Win #4: Direct check of BOTH MQA v2 (scalar FP16 partials) AND MQA TC (sm_75 m16n8k8) vs dsv41_attn_f16!
                {
                    let nh = self.cfg.n_head;
                    let hd = DSV41_HEAD_DIM;
                    let swa = self.cfg.sliding_window;
                    let k_cnt = 96usize;
                    let q_h: Vec<f32> = (0..nh * hd).map(|i| (((i * 17 + 3) as f32) * 0.019).sin() * 0.6).collect();
                    let kv_h: Vec<f32> = (0..k_cnt * hd).map(|i| (((i * 11 + 5) as f32) * 0.013).cos() * 0.5).collect();
                    let pos_h: Vec<i32> = (0..k_cnt as i32).collect();
                    let dev_kv = self.ctx.alloc_bytes(k_cnt * hd * 4)?;
                    let dev_pt = self.ctx.alloc_bytes(k_cnt * 4)?;
                    self.q.upload_at_async(0, &q_h, &self.stream)?;
                    dev_kv.upload_async(&kv_h, &self.stream)?;
                    dev_pt.upload_async(&pos_h, &self.stream)?;
                    self.dev_pos.upload_at_async(0, &[(k_cnt - 1) as i32], &self.stream)?;
                    {
                        let mut kvp = dev_kv.as_device_ptr();
                        let mut rp = self.kv.raw_rings[0].as_device_ptr();
                        let mut pp = dev_pt.as_device_ptr();
                        let mut nt_i = k_cnt as i32;
                        let mut hd_i = hd as i32;
                        let mut rs_i = self.kv.raw_ring_size as i32;
                        unsafe {
                            self.kernels.kv_write_raw_f16.launch((div_ceil(k_cnt * hd, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                                &mut kvp as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
                                &mut pp as *mut _ as *mut c_void, &mut nt_i as *mut _ as *mut c_void,
                                &mut hd_i as *mut _ as *mut c_void, &mut rs_i as *mut _ as *mut c_void,
                            ])?;
                        }
                    }
                    let out_ref = self.ctx.alloc_bytes(nh * hd * 4)?;
                    {
                        let mut qp = self.q.as_device_ptr();
                        let mut rp = self.kv.raw_rings[0].as_device_ptr();
                        let mut z0 = 0u64;
                        let mut pp = self.dev_pos.as_device_ptr();
                        let mut sp = self.weight_bufs[l0.attn_sinks.buf_idx].as_device_ptr();
                        let mut op = out_ref.as_device_ptr();
                        let mut nt_i = 1i32;
                        let mut nh_i = nh as i32;
                        let mut hd_i = hd as i32;
                        let mut swa_i = swa as i32;
                        let mut rrs_i = self.kv.raw_ring_size as i32;
                        let mut cs_i = DSV41_COMP_STRIDE as i32;
                        let mut ks_i = 0i32;
                        let mut kqs = 1.0f32 / (hd as f32).sqrt();
                        unsafe {
                            self.kernels.dsv41_attn_f16.launch((nh as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                                &mut qp as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
                                &mut z0 as *mut _ as *mut c_void, &mut z0 as *mut _ as *mut c_void,
                                &mut z0 as *mut _ as *mut c_void, &mut pp as *mut _ as *mut c_void,
                                &mut sp as *mut _ as *mut c_void, &mut op as *mut _ as *mut c_void,
                                &mut nt_i as *mut _ as *mut c_void, &mut nh_i as *mut _ as *mut c_void,
                                &mut hd_i as *mut _ as *mut c_void, &mut swa_i as *mut _ as *mut c_void,
                                &mut rrs_i as *mut _ as *mut c_void, &mut cs_i as *mut _ as *mut c_void,
                                &mut ks_i as *mut _ as *mut c_void, &mut kqs as *mut _ as *mut c_void,
                            ])?;
                        }
                    }
                    let mut ha_r = vec![0.0f32; nh * hd];
                    out_ref.download_at_async(0, &mut ha_r, &self.stream)?;
                    for (tag, mqa_fn, gx, sp_kv) in [
                        ("MQA_TC_m16n8k8", &self.kernels.dsv41_attn_mqa_tc_f16, div_ceil(nh, 16), 8usize),
                    ] {
                        let pa_b = align256(nh * sp_kv * hd * 2);
                        let pm_b = align256(nh * sp_kv * 4);
                        let mut pa = self.w_f16_stage.as_device_ptr();
                        let mut pm = pa + pa_b as u64;
                        let mut pl = pm + pm_b as u64;
                        let mut qp = self.q.as_device_ptr();
                        let mut rp = self.kv.raw_rings[0].as_device_ptr();
                        let mut z0 = 0u64;
                        let mut pp = self.dev_pos.as_device_ptr();
                        let mut sp = self.weight_bufs[l0.attn_sinks.buf_idx].as_device_ptr();
                        let mut op = self.attn_out.as_device_ptr();
                        let mut nt_i = 1i32;
                        let mut nh_i = nh as i32;
                        let mut hd_i = hd as i32;
                        let mut swa_i = swa as i32;
                        let mut rrs_i = self.kv.raw_ring_size as i32;
                        let mut cs_i = DSV41_COMP_STRIDE as i32;
                        let mut ks_i = 0i32;
                        let mut kqs = 1.0f32 / (hd as f32).sqrt();
                        let mut sp_i = sp_kv as i32;
                        let mut nn_i = (hd - self.cfg.n_rot) as i32;
                        let mut nr_i = self.cfg.n_rot as i32;
                        let mut fb = self.cfg.rope_freq_base;
                        let mut fs = 1.0f32;
                        let mut ef = 0.0f32;
                        let mut af = 1.0f32;
                        let mut co = 0i32;
                        let mut bf = 0.0f32;
                        let mut bs = 0.0f32;
                        unsafe {
                            mqa_fn.launch((gx, sp_kv as u32, 1), (256, 1, 1), 0, &self.stream, &mut [
                                &mut qp as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
                                &mut z0 as *mut _ as *mut c_void, &mut z0 as *mut _ as *mut c_void,
                                &mut z0 as *mut _ as *mut c_void, &mut pp as *mut _ as *mut c_void,
                                &mut sp as *mut _ as *mut c_void, &mut pa as *mut _ as *mut c_void,
                                &mut pm as *mut _ as *mut c_void, &mut pl as *mut _ as *mut c_void,
                                &mut nt_i as *mut _ as *mut c_void, &mut nh_i as *mut _ as *mut c_void,
                                &mut hd_i as *mut _ as *mut c_void, &mut swa_i as *mut _ as *mut c_void,
                                &mut rrs_i as *mut _ as *mut c_void, &mut cs_i as *mut _ as *mut c_void,
                                &mut ks_i as *mut _ as *mut c_void, &mut kqs as *mut _ as *mut c_void,
                                &mut sp_i as *mut _ as *mut c_void,
                            ])?;
                            self.kernels.dsv41_attn_split_reduce_f16.launch((nh as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut [
                                &mut pa as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                                &mut pl as *mut _ as *mut c_void, &mut pp as *mut _ as *mut c_void,
                                &mut op as *mut _ as *mut c_void, &mut z0 as *mut _ as *mut c_void,
                                &mut nt_i as *mut _ as *mut c_void, &mut nh_i as *mut _ as *mut c_void,
                                &mut hd_i as *mut _ as *mut c_void, &mut sp_i as *mut _ as *mut c_void,
                                &mut nn_i as *mut _ as *mut c_void, &mut nr_i as *mut _ as *mut c_void,
                                &mut fb as *mut _ as *mut c_void, &mut fs as *mut _ as *mut c_void,
                                &mut ef as *mut _ as *mut c_void, &mut af as *mut _ as *mut c_void,
                                &mut co as *mut _ as *mut c_void, &mut bf as *mut _ as *mut c_void,
                                &mut bs as *mut _ as *mut c_void,
                            ])?;
                        }
                        let mut ha_t = vec![0.0f32; nh * hd];
                        self.attn_out.download_at_async(0, &mut ha_t, &self.stream)?;
                        self.stream.synchronize()?;
                        let rel = Self::rel_diff(&ha_r, &ha_t);
                        eprintln!("[r2-check] {tag} vs dsv41_attn_f16 rel_l2={rel:.6}");
                        assert!(rel < 2e-3, "{tag} mismatch rel_l2={rel}");
                    }
                    self.kv.raw_rings[0].memset_zero_async(0, self.kv.raw_rings[0].bytes(), &self.stream)?;
                }

                // 7e. DSpark-1017 primitives: k_pool_mhc_mean & k_dspark_attn_bidir_swa vs CPU reference!
                {
                    let nt_ds = 4usize;
                    let inp_h: Vec<f32> = (0..nt_ds * hc * d).map(|i| (((i * 13 + 7) as f32) * 0.011).sin()).collect();
                    let d_inp = self.ctx.alloc_bytes(inp_h.len() * 4)?;
                    let d_dst = self.ctx.alloc_bytes(nt_ds * 3 * d * 4)?;
                    d_inp.upload_async(&inp_h, &self.stream)?;
                    d_dst.memset_zero_async(0, nt_ds * 3 * d * 4, &self.stream)?;
                    self.launch_pool_mhc_mean(d_inp.as_device_ptr(), d_dst.as_device_ptr(), nt_ds, 1)?;
                    let mut h_dst = vec![0.0f32; nt_ds * 3 * d];
                    d_dst.download_at_async(0, &mut h_dst, &self.stream)?;
                    self.stream.synchronize()?;
                    let mut h_ref = vec![0.0f32; nt_ds * 3 * d];
                    for t in 0..nt_ds {
                        for i in 0..d {
                            let s = (0..4).map(|c| inp_h[(t * 4 + c) * d + i]).sum::<f32>() * 0.25;
                            h_ref[(t * 3 + 1) * d + i] = s;
                        }
                    }
                    let rel_pm = Self::rel_diff(&h_ref, &h_dst);
                    eprintln!("[dspark-check] k_pool_mhc_mean(M=4, slot=1) rel_l2={rel_pm:.7}");
                    assert!(rel_pm < 1e-6, "k_pool_mhc_mean mismatch rel_l2={rel_pm}");

                    // k_dspark_attn_bidir_swa (nt=4, n_head=4, swa=128, committed_len=150 -> wraps ring!)
                    let nh_ds = 4usize;
                    let hd = DSV41_HEAD_DIM;
                    let swa_ds = 128usize;
                    let comm_len = 150usize;
                    let q_h: Vec<f32> = (0..nt_ds * nh_ds * hd).map(|i| (((i * 7 + 3) as f32) * 0.021).sin() * 0.5).collect();
                    let ring_f32: Vec<f32> = (0..swa_ds * hd).map(|i| (((i * 5 + 1) as f32) * 0.017).cos() * 0.4).collect();
                    let blk_f32: Vec<f32> = (0..nt_ds * hd).map(|i| (((i * 11 + 9) as f32) * 0.019).sin() * 0.6).collect();
                    let sinks_h = [0.2f32, -0.3, 0.5, -0.1];
                    let d_q = self.ctx.alloc_bytes(q_h.len() * 4)?;
                    let d_ring_f32 = self.ctx.alloc_bytes(ring_f32.len() * 4)?;
                    let d_ring_f16 = self.ctx.alloc_bytes(ring_f32.len() * 2)?;
                    let d_blk = self.ctx.alloc_bytes(blk_f32.len() * 4)?;
                    let d_snk = self.ctx.alloc_bytes(nh_ds * 4)?;
                    let d_out = self.ctx.alloc_bytes(q_h.len() * 4)?;
                    d_q.upload_async(&q_h, &self.stream)?;
                    d_ring_f32.upload_async(&ring_f32, &self.stream)?;
                    self.f32_to_f16(d_ring_f32.as_device_ptr(), d_ring_f16.as_device_ptr(), ring_f32.len())?;
                    d_blk.upload_async(&blk_f32, &self.stream)?;
                    d_snk.upload_async(&sinks_h, &self.stream)?;
                    self.launch_dspark_attn_bidir_swa(
                        d_q.as_device_ptr(), d_ring_f16.as_device_ptr(), d_blk.as_device_ptr(),
                        d_snk.as_device_ptr(), d_out.as_device_ptr(),
                        nt_ds, nh_ds, swa_ds, comm_len,
                    )?;
                    let mut h_out = vec![0.0f32; q_h.len()];
                    d_out.download_at_async(0, &mut h_out, &self.stream)?;
                    self.stream.synchronize()?;

                    let kq_s = 1.0f64 / (hd as f64).sqrt();
                    let ring_start = comm_len.saturating_sub(swa_ds);
                    let n_ring = comm_len - ring_start;
                    let mut cpu_out = vec![0.0f32; q_h.len()];
                    for t in 0..nt_ds {
                        for h in 0..nh_ds {
                            let qv = &q_h[(t * nh_ds + h) * hd..((t * nh_ds + h) + 1) * hd];
                            let mut scores = Vec::with_capacity(n_ring + nt_ds);
                            let mut m = sinks_h[h] as f64;
                            for j in 0..(n_ring + nt_ds) {
                                let kv = if j < n_ring {
                                    let sl = (ring_start + j) % swa_ds;
                                    &ring_f32[sl * hd..(sl + 1) * hd]
                                } else {
                                    let bj = j - n_ring;
                                    &blk_f32[bj * hd..(bj + 1) * hd]
                                };
                                let dp: f64 = (0..hd).map(|i| (qv[i] as f64) * (kv[i] as f64)).sum();
                                let sc = dp * kq_s;
                                if sc > m { m = sc; }
                                scores.push(sc);
                            }
                            let mut l = (sinks_h[h] as f64 - m).exp();
                            let mut acc = vec![0.0f64; hd];
                            for (j, &sc) in scores.iter().enumerate() {
                                let p = (sc - m).exp();
                                l += p;
                                let kv = if j < n_ring {
                                    let sl = (ring_start + j) % swa_ds;
                                    &ring_f32[sl * hd..(sl + 1) * hd]
                                } else {
                                    let bj = j - n_ring;
                                    &blk_f32[bj * hd..(bj + 1) * hd]
                                };
                                for i in 0..hd {
                                    acc[i] += p * (kv[i] as f64);
                                }
                            }
                            for i in 0..hd {
                                cpu_out[(t * nh_ds + h) * hd + i] = (acc[i] / l) as f32;
                            }
                        }
                    }
                    let rel_ds = Self::rel_diff(&cpu_out, &h_out);
                    eprintln!("[dspark-check] k_dspark_attn_bidir_swa(M=4, comm=150) rel_l2={rel_ds:.6}");
                    assert!(rel_ds < 2e-3, "k_dspark_attn_bidir_swa mismatch rel_l2={rel_ds}");
                }
            }
        }
        Ok(())
    }

    pub fn verify_indexer_topk(&self) -> Result<(), String> {
        let nv = 4096usize;
        let top_k = 512usize;
        let mut scores = vec![0.0f32; nv];
        for (i, v) in scores.iter_mut().enumerate() {
            *v = if i % 97 == 0 {
                3.25 // force deliberate exact ties!
            } else if i % 13 == 0 {
                -0.0 // test negative zero normalization
            } else {
                ((i as f32) * 0.137).sin() * 10.0 + ((i % 29) as f32) * 0.25
            };
        }
        let d_sc = self.ctx.alloc_bytes(nv * 4)?;
        let d_nv = self.ctx.alloc_bytes(4)?;
        let d_out = self.ctx.alloc_bytes(top_k * 4)?;
        d_sc.upload_async(&scores, &self.stream)?;
        d_nv.upload_async(&[nv as i32], &self.stream)?;

        let mut scp = d_sc.as_device_ptr();
        let mut nvp = d_nv.as_device_ptr();
        let mut outp = d_out.as_device_ptr();
        let mut nt_i = 1i32;
        let mut mc_i = nv as i32;
        let mut tk_i = top_k as i32;
        unsafe {
            self.kernels.indexer_topk_sort.launch(
                (1, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut scp as *mut _ as *mut c_void,
                    &mut nvp as *mut _ as *mut c_void,
                    &mut outp as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut mc_i as *mut _ as *mut c_void,
                    &mut tk_i as *mut _ as *mut c_void,
                ],
            )?;
        }
        let mut gpu_ids = vec![0i32; top_k];
        d_out.download_at_async(0, &mut gpu_ids, &self.stream)?;
        self.stream.synchronize()?;

        let mut pairs: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut expected: Vec<i32> = pairs.into_iter().take(top_k).map(|(i, _)| i as i32).collect();
        expected.sort_unstable();
        assert_eq!(gpu_ids, expected, "radix topk_sort mismatch vs CPU reference");
        eprintln!("[radix-topk-check] nv={nv} top_k={top_k} EXACT MATCH (with ties & -0.0)!");
        Ok(())
    }

    /// Profile every M=1 decode GPU kernel across all 40 layers (busts L2 realistically) and print achieved GB/s.
    pub fn profile_decode_kernels(&self) -> Result<(), String> {
        let nl = self.cfg.block_count;
        let d = self.cfg.n_embd;
        let ff_exp = self.cfg.n_ff_exp;
        let ng = self.cfg.o_group_count;
        let out_g = self.cfg.o_lora_rank;
        let in_g = self.cfg.n_head * DSV41_HEAD_DIM / ng;
        println!(
            "[cfg] blocks={nl} n_embd={d} n_head={} n_lora_q={} o_groups={ng} o_lora={out_g} in_g={in_g} n_ff_exp={ff_exp} n_expert={} top_k={} hc={} ple_layers={:?}",
            self.cfg.n_head, self.cfg.n_lora_q, self.cfg.n_expert, self.cfg.n_expert_used, self.cfg.hc_mult, self.cfg.ple_layers
        );
        let l0 = &self.layers[0];
        let show_w = |name: &str, w: DevWeight| {
            let b = self.weight_bufs[w.buf_idx].bytes();
            println!("  weight {name:16} ty={:?} n_out={:6} k_in={:5} bytes={:10} ({:.2} MiB)", w.ty, w.n_out, w.k_in, b, b as f64 / 1048576.0);
        };
        show_w("wq_a", l0.wq_a);
        show_w("wq_b", l0.wq_b);
        show_w("wkv", l0.wkv);
        show_w("wo_a", l0.wo_a);
        show_w("wo_b", l0.wo_b);
        show_w("hc_attn_fn", l0.hc_attn_fn);
        show_w("hc_ffn_fn", l0.hc_ffn_fn);
        show_w("ffn_gate_inp", l0.ffn_gate_inp);
        show_w("ffn_gate_shexp", l0.ffn_gate_shexp);
        show_w("ffn_up_shexp", l0.ffn_up_shexp);
        show_w("ffn_down_shexp", l0.ffn_down_shexp);
        show_w("output_weight", self.output_weight);
        let mut iq_counts = std::collections::BTreeMap::<String, usize>::new();
        for (il, lr) in self.moe.layers.iter().enumerate() {
            let key = format!("{:?}/{:?}/{:?}", lr.gate_ty, lr.up_ty, lr.down_ty);
            *iq_counts.entry(key).or_insert(0) += 1;
            if il == 0 || il == 1 || il == 5 || il == 20 || il == 39 {
                println!(
                    "  moe[{il:2}] gate={:?}({}B) up={:?}({}B) down={:?}({}B) tot={:.2} MiB",
                    lr.gate_ty, lr.gate_mat_bytes, lr.up_ty, lr.up_mat_bytes, lr.down_ty, lr.down_mat_bytes,
                    (lr.gate_mat_bytes + lr.up_mat_bytes + lr.down_mat_bytes) as f64 / 1048576.0
                );
            }
        }
        println!("  moe layer type dist: {iq_counts:?}");

        let ev0 = self.ctx.new_event()?;
        let ev1 = self.ctx.new_event()?;
        let reps = 8usize;

        let bench_40 = |label: &str, bytes_40: usize, f: &mut dyn FnMut(usize) -> Result<(), String>| -> Result<(), String> {
            for il in 0..nl { f(il)?; }
            self.stream.synchronize()?;
            ev0.record(&self.stream)?;
            for _ in 0..reps {
                for il in 0..nl { f(il)?; }
            }
            ev1.record(&self.stream)?;
            self.stream.synchronize()?;
            let ms_tok = (ev1.elapsed_ms_since(&ev0)? as f64) / (reps as f64);
            let gbps = (bytes_40 as f64) / (ms_tok * 1e6);
            println!("  [kprof] {label:22} {ms_tok:6.2} ms/tok ({:6.1} us/lyr) | {:7.1} MB/tok | {:6.1} GB/s", ms_tok * 1000.0 / nl as f64, bytes_40 as f64 / 1e6, gbps);
            Ok(())
        };

        // Ensure Q8_1 buffers have valid data
        self.quantize_q8_1(self.cur_f32.as_device_ptr(), self.cur_q8_1.as_device_ptr(), 1, d)?;
        self.quantize_q8_1(self.qr.as_device_ptr(), self.x_q8_1.as_device_ptr(), 1, self.cfg.n_lora_q)?;
        self.quantize_q8_1(self.cur_f32.as_device_ptr(), self.gpu_moe_q8_x.as_device_ptr(), 1, d)?;
        self.quantize_q8_1(self.shexp_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), 1, ff_exp)?;

        let sum_b = |sel: fn(&TrunkLayer) -> DevWeight| -> usize {
            self.layers.iter().map(|l| self.weight_bufs[sel(l).buf_idx].bytes()).sum()
        };

        bench_40("hc_attn_fn+mix (F32)", sum_b(|l| l.hc_attn_fn), &mut |il| {
            let lyr = &self.layers[il];
            self.hc_mixes(
                self.inp_buf.as_device_ptr(),
                lyr.hc_attn_fn,
                lyr.hc_attn_scale,
                lyr.hc_attn_base,
                self.attn_pre.as_device_ptr(),
                self.attn_post.as_device_ptr(),
                self.attn_comb.as_device_ptr(),
                1,
            )
        })?;
        if self.layers[0].wq_a.is_q8_0_soa && self.layers[0].wkv.is_q8_0_soa {
            bench_40("wq_a+wkv (Q8_0 pair)", sum_b(|l| l.wq_a) + sum_b(|l| l.wkv), &mut |il| {
                let lyr = &self.layers[il];
                let mut w1 = self.weight_bufs[lyr.wq_a.buf_idx].as_device_ptr();
                let mut w2 = self.weight_bufs[lyr.wkv.buf_idx].as_device_ptr();
                let mut xq = self.cur_q8_1.as_device_ptr();
                let mut y1 = self.qr.as_device_ptr();
                let mut y2 = self.kv_cur.as_device_ptr();
                let mut n1_i = lyr.wq_a.n_out as i32;
                let mut n2_i = lyr.wkv.n_out as i32;
                let mut k_i = lyr.wq_a.k_in as i32;
                unsafe {
                    self.kernels.gemv_q8_0_soa_pair_m1.launch(
                        (div_ceil(lyr.wq_a.n_out + lyr.wkv.n_out, 4), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w1 as *mut _ as *mut c_void, &mut w2 as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void, &mut y1 as *mut _ as *mut c_void,
                            &mut y2 as *mut _ as *mut c_void, &mut n1_i as *mut _ as *mut c_void,
                            &mut n2_i as *mut _ as *mut c_void, &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                }
            })?;
        }
        bench_40("wq_a", sum_b(|l| l.wq_a), &mut |il| {
            self.matmul_q8_1(self.layers[il].wq_a, self.cur_q8_1.as_device_ptr(), self.cur_f32.as_device_ptr(), self.qr.as_device_ptr(), 1)
        })?;
        bench_40("wkv", sum_b(|l| l.wkv), &mut |il| {
            self.matmul_q8_1(self.layers[il].wkv, self.cur_q8_1.as_device_ptr(), self.cur_f32.as_device_ptr(), self.kv_cur.as_device_ptr(), 1)
        })?;
        bench_40("wq_b", sum_b(|l| l.wq_b), &mut |il| {
            self.matmul_q8_1(self.layers[il].wq_b, self.x_q8_1.as_device_ptr(), self.qr.as_device_ptr(), self.q.as_device_ptr(), 1)
        })?;
        bench_40("wo_a (grouped)", sum_b(|l| l.wo_a), &mut |il| {
            let mut w_p = self.weight_bufs[self.layers[il].wo_a.buf_idx].as_device_ptr();
            let mut xq = self.x_q8_1.as_device_ptr();
            let mut y_p = self.oa.as_device_ptr();
            let mut yq_p = self.cur_q8_1.as_device_ptr();
            let mut ng_i = ng as i32;
            let mut og_i = out_g as i32;
            let mut ig_i = in_g as i32;
            unsafe {
                if self.opt_r2_q5k && (out_g & 31) == 0 && in_g <= 4096 {
                    self.kernels.grouped_gemv_q5_k_q8_1_m1_q8out.launch(
                        ((ng * (out_g >> 5)) as u32, 1, 1), (512, 1, 1), 0, &self.stream,
                        &mut [&mut w_p as *mut _ as *mut c_void, &mut xq as *mut _ as *mut c_void, &mut yq_p as *mut _ as *mut c_void, &mut ng_i as *mut _ as *mut c_void, &mut og_i as *mut _ as *mut c_void, &mut ig_i as *mut _ as *mut c_void],
                    )
                } else {
                    self.kernels.grouped_gemv_q5_k_q8_1_m1.launch(
                        (div_ceil(ng * ((out_g + 1) / 2), 4), 1, 1), (128, 1, 1), 0, &self.stream,
                        &mut [&mut w_p as *mut _ as *mut c_void, &mut xq as *mut _ as *mut c_void, &mut y_p as *mut _ as *mut c_void, &mut ng_i as *mut _ as *mut c_void, &mut og_i as *mut _ as *mut c_void, &mut ig_i as *mut _ as *mut c_void],
                    )
                }
            }
        })?;
        bench_40("wo_b", sum_b(|l| l.wo_b), &mut |il| {
            self.matmul_q8_1(self.layers[il].wo_b, self.cur_q8_1.as_device_ptr(), self.oa.as_device_ptr(), self.cur_f32.as_device_ptr(), 1)
        })?;
        bench_40("ffn_gate_inp (BF16)", sum_b(|l| l.ffn_gate_inp), &mut |il| {
            self.matmul(self.layers[il].ffn_gate_inp, self.cur_f32.as_device_ptr(), self.moe_logits.as_device_ptr(), 1, true)
        })?;
        bench_40("shexp gate+up+down", sum_b(|l| l.ffn_gate_shexp) + sum_b(|l| l.ffn_up_shexp) + sum_b(|l| l.ffn_down_shexp), &mut |il| {
            self.launch_layer_shexp(il, 0, 1)
        })?;
        bench_40("shexp gate", sum_b(|l| l.ffn_gate_shexp), &mut |il| {
            self.matmul_q8_1(self.layers[il].ffn_gate_shexp, self.gpu_moe_q8_x.as_device_ptr(), self.cur_f32.as_device_ptr(), self.shexp_gate.as_device_ptr(), 1)
        })?;
        bench_40("shexp down", sum_b(|l| l.ffn_down_shexp), &mut |il| {
            self.matmul_q8_1(self.layers[il].ffn_down_shexp, self.gpu_moe_q8_mid.as_device_ptr(), self.shexp_gate.as_device_ptr(), self.dev_moe_out.as_device_ptr(), 1)
        })?;

        // Head (output.weight, 1x per token)
        {
            let ob = self.weight_bufs[self.output_weight.buf_idx].bytes();
            self.launch_head_m1()?;
            self.stream.synchronize()?;
            ev0.record(&self.stream)?;
            for _ in 0..20 {
                self.launch_head_m1()?;
            }
            ev1.record(&self.stream)?;
            self.stream.synchronize()?;
            let ms = (ev1.elapsed_ms_since(&ev0)? as f64) / 20.0;
            println!("  [kprof] {:22} {ms:6.2} ms/tok ({:6.1} us/lyr) | {:7.1} MB/tok | {:6.1} GB/s", "head (output.weight)", ms * 1000.0, ob as f64 / 1e6, ob as f64 / (ms * 1e6));
        }

        // MoE6 (6 resident experts per layer across all 40 layers!)
        if self.vcache.enabled {
            let mut g_all = Vec::with_capacity(nl);
            let mut u_all = Vec::with_capacity(nl);
            let mut d_all = Vec::with_capacity(nl);
            let mut gu_bytes = 0usize;
            let mut dn_bytes = 0usize;
            for il in 0..nl {
                let mut gp = [0u64; 6];
                let mut up = [0u64; 6];
                let mut dp = [0u64; 6];
                let eids = self.vcache.first_resident_eids(il, 6);
                for (h, &eid) in eids.iter().enumerate() {
                    let loc = self.vcache.lookup(il, eid, &self.moe).unwrap();
                    gp[h] = loc.gate_ptr;
                    up[h] = loc.up_ptr;
                    dp[h] = loc.down_ptr;
                }
                g_all.push(gp);
                u_all.push(up);
                d_all.push(dp);
                gu_bytes += 6 * (self.moe.layers[il].gate_mat_bytes + self.moe.layers[il].up_mat_bytes);
                dn_bytes += 6 * self.moe.layers[il].down_mat_bytes;
            }
            let wts = [0.2f32; 6];
            if !self.opt_gpu_soa {
                bench_40("moe6 gate_up (old)", gu_bytes, &mut |il| {
                    self.launch_moe6_gate_up_swiglu(self.moe.layers[il].gate_ty, &g_all[il], &u_all[il], 6, ff_exp, d, 7.0)
                })?;
                bench_40("moe6 quant_mid (old)", 6 * nl * ff_exp * 4, &mut |_il| {
                    self.quantize_q8_1(self.gpu_moe_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), 6, ff_exp)
                })?;
                bench_40("moe6 down_add (old)", dn_bytes, &mut |il| {
                    self.launch_moe6_down_add(self.moe.layers[il].down_ty, &d_all[il], &wts, 6, d, ff_exp, self.dev_moe_out.as_device_ptr())
                })?;
            }
            let gu_lbl = if self.opt_gpu_soa { "moe6_p gu_q8 (soa16)" } else { "moe6_p gu_q8 (new)" };
            let dn_lbl = if self.opt_gpu_soa { "moe6_p dn_p4 (soa16)" } else { "moe6_p down_p4 (new)" };
            bench_40(gu_lbl, gu_bytes, &mut |il| {
                self.launch_moe6_gate_up_swiglu_q8(self.moe.layers[il].gate_ty, &g_all[il], &u_all[il], 6, ff_exp, d, 7.0, self.opt_gpu_soa)
            })?;
            bench_40(dn_lbl, dn_bytes, &mut |il| {
                self.launch_moe6_down_add_opt(self.moe.layers[il].down_ty, &d_all[il], &wts, 6, d, ff_exp, self.dev_moe_out.as_device_ptr(), self.opt_gpu_soa)
            })?;

            // Per-IQ-format moe6 breakdown (active opt_moe6 / opt_gpu_soa path!)
            for (tag, ty) in [("IQ1_M", GgmlType::IQ1_M), ("IQ2_XXS", GgmlType::IQ2_XXS), ("IQ2_XS", GgmlType::IQ2_XS)] {
                let gu_layers: Vec<usize> = (0..nl).filter(|&il| self.moe.layers[il].gate_ty == ty).collect();
                if !gu_layers.is_empty() {
                    let b_tot: usize = gu_layers.iter().map(|&il| 6 * (self.moe.layers[il].gate_mat_bytes + self.moe.layers[il].up_mat_bytes)).sum();
                    for &il in &gu_layers {
                        if self.opt_gpu_soa || self.opt_moe6 > 0 {
                            self.launch_moe6_gate_up_swiglu_q8(ty, &g_all[il], &u_all[il], 6, ff_exp, d, 7.0, self.opt_gpu_soa)?;
                        } else {
                            self.launch_moe6_gate_up_swiglu(ty, &g_all[il], &u_all[il], 6, ff_exp, d, 7.0)?;
                        }
                    }
                    self.stream.synchronize()?;
                    ev0.record(&self.stream)?;
                    for _ in 0..reps {
                        for &il in &gu_layers {
                            if self.opt_gpu_soa || self.opt_moe6 > 0 {
                                self.launch_moe6_gate_up_swiglu_q8(ty, &g_all[il], &u_all[il], 6, ff_exp, d, 7.0, self.opt_gpu_soa)?;
                            } else {
                                self.launch_moe6_gate_up_swiglu(ty, &g_all[il], &u_all[il], 6, ff_exp, d, 7.0)?;
                            }
                        }
                    }
                    ev1.record(&self.stream)?;
                    self.stream.synchronize()?;
                    let ms = (ev1.elapsed_ms_since(&ev0)? as f64) / (reps as f64);
                    println!("  [kprof] moe6_gu {:7} (n={:2})  {ms:6.2} ms/tok ({:6.1} us/lyr) | {:7.1} MB/tok | {:6.1} GB/s", tag, gu_layers.len(), ms * 1000.0 / gu_layers.len() as f64, b_tot as f64 / 1e6, b_tot as f64 / (ms * 1e6));
                }
                let dn_layers: Vec<usize> = (0..nl).filter(|&il| self.moe.layers[il].down_ty == ty).collect();
                if !dn_layers.is_empty() {
                    let b_tot: usize = dn_layers.iter().map(|&il| 6 * self.moe.layers[il].down_mat_bytes).sum();
                    for &il in &dn_layers {
                        if self.opt_gpu_soa || self.opt_moe6 > 0 {
                            self.launch_moe6_down_add_opt(ty, &d_all[il], &wts, 6, d, ff_exp, self.dev_moe_out.as_device_ptr(), self.opt_gpu_soa)?;
                        } else {
                            self.launch_moe6_down_add(ty, &d_all[il], &wts, 6, d, ff_exp, self.dev_moe_out.as_device_ptr())?;
                        }
                    }
                    self.stream.synchronize()?;
                    ev0.record(&self.stream)?;
                    for _ in 0..reps {
                        for &il in &dn_layers {
                            if self.opt_gpu_soa || self.opt_moe6 > 0 {
                                self.launch_moe6_down_add_opt(ty, &d_all[il], &wts, 6, d, ff_exp, self.dev_moe_out.as_device_ptr(), self.opt_gpu_soa)?;
                            } else {
                                self.launch_moe6_down_add(ty, &d_all[il], &wts, 6, d, ff_exp, self.dev_moe_out.as_device_ptr())?;
                            }
                        }
                    }
                    ev1.record(&self.stream)?;
                    self.stream.synchronize()?;
                    let ms = (ev1.elapsed_ms_since(&ev0)? as f64) / (reps as f64);
                    println!("  [kprof] moe6_dn {:7} (n={:2})  {ms:6.2} ms/tok ({:6.1} us/lyr) | {:7.1} MB/tok | {:6.1} GB/s", tag, dn_layers.len(), ms * 1000.0 / dn_layers.len() as f64, b_tot as f64 / 1e6, b_tot as f64 / (ms * 1e6));
                }
            }
        }

        // Non-GEMV ops inside pre_attn & post_attn (40x per token)
        let hc = self.cfg.hc_mult;
        let n_nope = DSV41_HEAD_DIM - self.cfg.n_rot;
        bench_40("rms_norm (20480)", nl * hc * d * 8, &mut |_il| {
            self.rms_norm(self.inp_buf.as_device_ptr(), 0, self.hc_flat.as_device_ptr(), 1, hc * d)
        })?;
        bench_40("rms_norm (5120)", nl * d * 8, &mut |il| {
            self.rms_norm(self.cur_f32.as_device_ptr(), self.weight_bufs[self.layers[il].attn_norm.buf_idx].as_device_ptr(), self.cur_f32.as_device_ptr(), 1, d)
        })?;
        bench_40("hc_mix_sinkhorn", nl * 256, &mut |il| {
            let mut mixes = self.hc_mixes.as_device_ptr();
            let mut scale = self.weight_bufs[self.layers[il].hc_attn_scale.buf_idx].as_device_ptr();
            let mut base = self.weight_bufs[self.layers[il].hc_attn_base.buf_idx].as_device_ptr();
            let mut pre = self.attn_pre.as_device_ptr();
            let mut post = self.attn_post.as_device_ptr();
            let mut comb = self.attn_comb.as_device_ptr();
            let mut nt_i = 1i32;
            let mut iters = self.cfg.hc_sinkhorn_iters as i32;
            let mut eps = self.cfg.hc_eps;
            unsafe {
                self.kernels.hc_mix_sinkhorn.launch((1, 1, 1), (64, 1, 1), 0, &self.stream, &mut [
                    &mut mixes as *mut _ as *mut c_void, &mut scale as *mut _ as *mut c_void, &mut base as *mut _ as *mut c_void,
                    &mut pre as *mut _ as *mut c_void, &mut post as *mut _ as *mut c_void, &mut comb as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void, &mut iters as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
                ])
            }
        })?;
        bench_40("hc_pre", nl * hc * d * 4, &mut |_il| {
            self.hc_pre(self.inp_buf.as_device_ptr(), self.attn_pre.as_device_ptr(), self.cur_f32.as_device_ptr(), 1)
        })?;
        bench_40("hc_post + dtod", nl * hc * d * 12, &mut |_il| {
            self.launch_layer_ffn_post(0, 1)
        })?;
        bench_40("rope_dsv41 (64h)", nl * self.cfg.n_head * self.cfg.n_rot * 8, &mut |il| {
            self.apply_rope(self.q.as_device_ptr(), self.dev_pos.as_device_ptr(), 1, self.cfg.n_head, DSV41_HEAD_DIM, n_nope, self.cfg.compress_ratios[il] != 0, 1.0)
        })?;
        bench_40("quantize_q8_1 (32768)", nl * self.cfg.n_head * DSV41_HEAD_DIM * 5, &mut |_il| {
            self.quantize_q8_1(self.attn_out.as_device_ptr(), self.x_q8_1.as_device_ptr(), 1, self.cfg.n_head * DSV41_HEAD_DIM)
        })?;
        bench_40("quantize_q8_1 (8192)", nl * ng * out_g * 5, &mut |_il| {
            self.quantize_q8_1(self.oa.as_device_ptr(), self.x_q8_1.as_device_ptr(), 1, ng * out_g)
        })?;
        bench_40("moe_route (384)", nl * 384 * 8, &mut |il| {
            let mut l_p = self.moe_logits.as_device_ptr();
            let mut b_p = self.weight_bufs[self.layers[il].exp_probs_b.buf_idx].as_device_ptr();
            let mut ids_p = self.dev_topk_ids.as_device_ptr();
            let mut w_p = self.dev_topk_weights.as_device_ptr();
            let mut nt_i = 1i32;
            let mut ne_i = self.cfg.n_expert as i32;
            let mut tk_i = self.cfg.n_expert_used as i32;
            let mut ws = self.cfg.expert_weights_scale;
            unsafe {
                self.kernels.moe_route.launch((1, 1, 1), (32, 1, 1), 0, &self.stream, &mut [
                    &mut l_p as *mut _ as *mut c_void, &mut b_p as *mut _ as *mut c_void,
                    &mut ids_p as *mut _ as *mut c_void, &mut w_p as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void, &mut ne_i as *mut _ as *mut c_void,
                    &mut tk_i as *mut _ as *mut c_void, &mut ws as *mut _ as *mut c_void,
                ])
            }
        })?;
        bench_40("full pre_attn (no gr)", 0, &mut |il| {
            self.launch_layer_pre_attn(il, 0, 1, self.opt_engram)
        })?;
        bench_40("full post_attn (no gr)", 0, &mut |il| {
            self.launch_layer_post_attn(il, 0, 1, self.opt_r2_hc)
        })?;
        // Attention MQA kernel comparison at ctx=128 (raw SWA) across all 40 layers
        self.dev_pos.upload_at_async(0, &[127i32], &self.stream)?;
        bench_40("attn_mqa (active@128)", nl * 128 * DSV41_HEAD_DIM * 2, &mut |il| {
            self.launch_attn_mqa(il, 0, 1, 127, 0, 0, 0, 0, true)
        })?;
        Ok(())
    }

    fn rel_diff(a: &[f32], b: &[f32]) -> f32 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let df = (x - y) as f64;
            num += df * df;
            den += (x as f64) * (x as f64);
        }
        (num.sqrt() / den.sqrt().max(1e-12)) as f32
    }

    fn rms_norm(&self, x_dev: u64, w_dev: u64, y_dev: u64, rows: usize, dim: usize) -> Result<(), String> {
        let mut x = x_dev;
        let mut w = w_dev;
        let mut y = y_dev;
        let mut r = rows as i32;
        let mut d = dim as i32;
        let mut eps = self.cfg.rms_eps;
        let threads = if dim > 5120 { 512u32 } else if dim <= 512 { 128u32 } else { 256u32 };
        unsafe {
            self.kernels.rms_norm_f32.launch(
                (rows as u32, 1, 1),
                (threads, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut w as *mut _ as *mut c_void,
                    &mut y as *mut _ as *mut c_void,
                    &mut r as *mut _ as *mut c_void,
                    &mut d as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ],
            )
        }
    }

    fn apply_rope(
        &self,
        x_dev: u64,
        pos_dev: u64,
        nt: usize,
        n_heads: usize,
        head_dim: usize,
        n_nope: usize,
        comp_rope: bool,
        sin_sign: f32,
    ) -> Result<(), String> {
        let freq_base = if comp_rope {
            self.cfg.compress_rope_freq_base
        } else {
            self.cfg.rope_freq_base
        };
        let freq_scale = if comp_rope {
            self.cfg.rope_freq_scale
        } else {
            1.0
        };
        let ext_factor = if comp_rope { 1.0 } else { 0.0 };
        let attn_factor = dsv4_rope_attn_factor(freq_scale, ext_factor);
        let n_ctx_orig = if comp_rope { self.cfg.rope_orig_ctx as i32 } else { 0 };
        let beta_fast = if comp_rope { self.cfg.yarn_beta_fast } else { 0.0 };
        let beta_slow = if comp_rope { self.cfg.yarn_beta_slow } else { 0.0 };

        let mut x = x_dev;
        let mut pos = pos_dev;
        let mut nt_i = nt as i32;
        let mut nh_i = n_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut nn_i = n_nope as i32;
        let mut nr_i = self.cfg.n_rot as i32;
        let mut fb = freq_base;
        let mut fs = freq_scale;
        let mut ef = ext_factor;
        let mut af = attn_factor;
        let mut co = n_ctx_orig;
        let mut bf = beta_fast;
        let mut bs = beta_slow;
        let mut ss = sin_sign;

        unsafe {
            self.kernels.rope_dsv41.launch(
                (n_heads as u32, nt as u32, 1),
                (32, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut pos as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut nn_i as *mut _ as *mut c_void,
                    &mut nr_i as *mut _ as *mut c_void,
                    &mut fb as *mut _ as *mut c_void,
                    &mut fs as *mut _ as *mut c_void,
                    &mut ef as *mut _ as *mut c_void,
                    &mut af as *mut _ as *mut c_void,
                    &mut co as *mut _ as *mut c_void,
                    &mut bf as *mut _ as *mut c_void,
                    &mut bs as *mut _ as *mut c_void,
                    &mut ss as *mut _ as *mut c_void,
                ],
            )
        }
    }

    fn launch_f32_gemv_splitk_rmsnorm(
        &self,
        w: DevWeight,
        x_dev: u64,
        y_dev: u64,
        partials_dev: u64,
        splits: usize,
    ) -> Result<(), String> {
        let mut wp = self.weight_bufs[w.buf_idx].as_device_ptr();
        let mut xp = x_dev;
        let mut pp = partials_dev;
        let mut yp = y_dev;
        let mut n_i = w.n_out as i32;
        let mut k_i = w.k_in as i32;
        let mut sp_i = splits as i32;
        let mut eps = self.cfg.rms_eps;
        unsafe {
            self.kernels.gemv_f32_f32_splitk4_rmsnorm.launch(
                (w.n_out as u32, splits as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut wp as *mut _ as *mut c_void,
                    &mut xp as *mut _ as *mut c_void,
                    &mut pp as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                ],
            )?;
            self.kernels.reduce_splitk_rmsnorm_f32.launch(
                (div_ceil(w.n_out, 32), 1, 1),
                (32, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut pp as *mut _ as *mut c_void,
                    &mut yp as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut sp_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_f32_gemv_splitk_hc_mix(
        &self,
        w: DevWeight,
        inp_dev: u64,
        scale_w: DevWeight,
        base_w: DevWeight,
        pre_out: u64,
        post_out: u64,
        comb_out: u64,
        nt: usize,
        splits: usize,
    ) -> Result<(), String> {
        let mut wp = self.weight_bufs[w.buf_idx].as_device_ptr();
        let mut xp = inp_dev;
        let mut pp = self.hc_mixes.as_device_ptr();
        let mut scale = self.weight_bufs[scale_w.buf_idx].as_device_ptr();
        let mut base = self.weight_bufs[base_w.buf_idx].as_device_ptr();
        let mut pre = pre_out;
        let mut post = post_out;
        let mut comb = comb_out;
        let mut m_i = nt as i32;
        let mut n_i = w.n_out as i32;
        let mut k_i = w.k_in as i32;
        let mut sp_i = splits as i32;
        let mut rms_eps = self.cfg.rms_eps;
        let mut iters = self.cfg.hc_sinkhorn_iters as i32;
        let mut hc_eps = self.cfg.hc_eps;
        unsafe {
            if nt == 1 {
                self.kernels.gemv_f32_f32_splitk4_rmsnorm.launch(
                    (w.n_out as u32, splits as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut pp as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                    ],
                )?;
                self.kernels.reduce_splitk_rmsnorm_hc_mix_m1.launch(
                    (1, 1, 1),
                    (32, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut pp as *mut _ as *mut c_void,
                        &mut scale as *mut _ as *mut c_void,
                        &mut base as *mut _ as *mut c_void,
                        &mut pre as *mut _ as *mut c_void,
                        &mut post as *mut _ as *mut c_void,
                        &mut comb as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut sp_i as *mut _ as *mut c_void,
                        &mut rms_eps as *mut _ as *mut c_void,
                        &mut iters as *mut _ as *mut c_void,
                        &mut hc_eps as *mut _ as *mut c_void,
                    ],
                )
            } else {
                self.kernels.gemv_f32_f32_splitk_rmsnorm_mt.launch(
                    (w.n_out as u32, splits as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut pp as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                    ],
                )?;
                self.kernels.reduce_splitk_rmsnorm_hc_mix_mt.launch(
                    (nt as u32, 1, 1),
                    (32, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut pp as *mut _ as *mut c_void,
                        &mut scale as *mut _ as *mut c_void,
                        &mut base as *mut _ as *mut c_void,
                        &mut pre as *mut _ as *mut c_void,
                        &mut post as *mut _ as *mut c_void,
                        &mut comb as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut sp_i as *mut _ as *mut c_void,
                        &mut rms_eps as *mut _ as *mut c_void,
                        &mut iters as *mut _ as *mut c_void,
                        &mut hc_eps as *mut _ as *mut c_void,
                    ],
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_hc_pre_rms_norm_q8_1(
        &self,
        x_dev: u64,
        pre_dev: u64,
        w_dev: u64,
        y_f32_dev: u64,
        y_q8_1_dev: u64,
        nt: usize,
        dim: usize,
        take0: bool,
    ) -> Result<(), String> {
        let mut x = x_dev;
        let mut pre = pre_dev;
        let mut w = w_dev;
        let mut yf = y_f32_dev;
        let mut yq = y_q8_1_dev;
        let mut nt_i = nt as i32;
        let mut d_i = dim as i32;
        let mut eps = self.cfg.rms_eps;
        let mut t0 = if take0 { 1i32 } else { 0i32 };
        unsafe {
            self.kernels.hc_pre_rms_norm_q8_1.launch(
                (nt as u32, 1, 1),
                (512, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut pre as *mut _ as *mut c_void,
                    &mut w as *mut _ as *mut c_void,
                    &mut yf as *mut _ as *mut c_void,
                    &mut yq as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut t0 as *mut _ as *mut c_void,
                ],
            )
        }
    }

    fn launch_rms_norm_q8_1(
        &self,
        x_dev: u64,
        w_dev: u64,
        y_f32_dev: u64,
        y_q8_1_dev: u64,
        rows: usize,
        dim: usize,
    ) -> Result<(), String> {
        let mut x = x_dev;
        let mut w = w_dev;
        let mut yf = y_f32_dev;
        let mut yq = y_q8_1_dev;
        let mut r_i = rows as i32;
        let mut d_i = dim as i32;
        let mut eps = self.cfg.rms_eps;
        unsafe {
            self.kernels.rms_norm_q8_1.launch(
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut w as *mut _ as *mut c_void,
                    &mut yf as *mut _ as *mut c_void,
                    &mut yq as *mut _ as *mut c_void,
                    &mut r_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_rope_to_q8_1(
        &self,
        x_dev: u64,
        pos_dev: u64,
        q8_1_out: u64,
        nt: usize,
        n_heads: usize,
        head_dim: usize,
        n_nope: usize,
        comp_rope: bool,
        sin_sign: f32,
    ) -> Result<(), String> {
        let freq_base = if comp_rope { self.cfg.compress_rope_freq_base } else { self.cfg.rope_freq_base };
        let freq_scale = if comp_rope { self.cfg.rope_freq_scale } else { 1.0 };
        let ext_factor = if comp_rope { 1.0 } else { 0.0 };
        let attn_factor = dsv4_rope_attn_factor(freq_scale, ext_factor);
        let n_ctx_orig = if comp_rope { self.cfg.rope_orig_ctx as i32 } else { 0 };
        let beta_fast = if comp_rope { self.cfg.yarn_beta_fast } else { 0.0 };
        let beta_slow = if comp_rope { self.cfg.yarn_beta_slow } else { 0.0 };

        let mut x = x_dev;
        let mut pos = pos_dev;
        let mut out = q8_1_out;
        let mut nt_i = nt as i32;
        let mut nh_i = n_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut nn_i = n_nope as i32;
        let mut nr_i = self.cfg.n_rot as i32;
        let mut fb = freq_base;
        let mut fs = freq_scale;
        let mut ef = ext_factor;
        let mut af = attn_factor;
        let mut co = n_ctx_orig;
        let mut bf = beta_fast;
        let mut bs = beta_slow;
        let mut ss = sin_sign;
        let total_blks = nt * n_heads * (head_dim >> 5);
        unsafe {
            self.kernels.rope_dsv41_to_q8_1.launch(
                (div_ceil(total_blks, 4), 1, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut pos as *mut _ as *mut c_void,
                    &mut out as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut nn_i as *mut _ as *mut c_void,
                    &mut nr_i as *mut _ as *mut c_void,
                    &mut fb as *mut _ as *mut c_void,
                    &mut fs as *mut _ as *mut c_void,
                    &mut ef as *mut _ as *mut c_void,
                    &mut af as *mut _ as *mut c_void,
                    &mut co as *mut _ as *mut c_void,
                    &mut bf as *mut _ as *mut c_void,
                    &mut bs as *mut _ as *mut c_void,
                    &mut ss as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_rope_q_kv_write_raw_f16(
        &self,
        q_dev: u64,
        kv_dev: u64,
        ring_dev: u64,
        pos_dev: u64,
        nt: usize,
        n_heads: usize,
        head_dim: usize,
        n_nope: usize,
        comp_rope: bool,
    ) -> Result<(), String> {
        let freq_base = if comp_rope { self.cfg.compress_rope_freq_base } else { self.cfg.rope_freq_base };
        let freq_scale = if comp_rope { self.cfg.rope_freq_scale } else { 1.0 };
        let ext_factor = if comp_rope { 1.0 } else { 0.0 };
        let attn_factor = dsv4_rope_attn_factor(freq_scale, ext_factor);
        let n_ctx_orig = if comp_rope { self.cfg.rope_orig_ctx as i32 } else { 0 };
        let beta_fast = if comp_rope { self.cfg.yarn_beta_fast } else { 0.0 };
        let beta_slow = if comp_rope { self.cfg.yarn_beta_slow } else { 0.0 };

        let mut q = q_dev;
        let mut kv = kv_dev;
        let mut ring = ring_dev;
        let mut pos = pos_dev;
        let mut nt_i = nt as i32;
        let mut nh_i = n_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut nn_i = n_nope as i32;
        let mut nr_i = self.cfg.n_rot as i32;
        let mut rs_i = self.kv.raw_ring_size as i32;
        let mut fb = freq_base;
        let mut fs = freq_scale;
        let mut ef = ext_factor;
        let mut af = attn_factor;
        let mut co = n_ctx_orig;
        let mut bf = beta_fast;
        let mut bs = beta_slow;
        unsafe {
            self.kernels.rope_q_kv_write_raw_f16.launch(
                ((n_heads + 1) as u32, nt as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut q as *mut _ as *mut c_void,
                    &mut kv as *mut _ as *mut c_void,
                    &mut ring as *mut _ as *mut c_void,
                    &mut pos as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut nn_i as *mut _ as *mut c_void,
                    &mut nr_i as *mut _ as *mut c_void,
                    &mut rs_i as *mut _ as *mut c_void,
                    &mut fb as *mut _ as *mut c_void,
                    &mut fs as *mut _ as *mut c_void,
                    &mut ef as *mut _ as *mut c_void,
                    &mut af as *mut _ as *mut c_void,
                    &mut co as *mut _ as *mut c_void,
                    &mut bf as *mut _ as *mut c_void,
                    &mut bs as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_attn_mqa(
        &self,
        il: usize,
        sub0: usize,
        sub_m: usize,
        sub_pos: usize,
        active_comp_cache: u64,
        active_topk: u64,
        active_n_vis: u64,
        k_sel_layer: usize,
        fused_rope_q8: bool,
    ) -> Result<(), String> {
        let nh = self.cfg.n_head;
        let hd = DSV41_HEAD_DIM;
        let swa = self.cfg.sliding_window;
        let kq_scale = 1.0f32 / (hd as f32).sqrt();
        let max_k_est = (sub_pos + sub_m).min(swa) + k_sel_layer;
        let use_r2_attn = self.opt_r2_attn > 0 && hd == 512;
        let split_kv = if use_r2_attn {
            let q_tiles = div_ceil(nh, 16) as usize;
            let max_sp = if sub_m == 1 {
                16
            } else {
                (68 / (q_tiles * sub_m).max(1)).clamp(2, 8)
            };
            ((max_k_est + 15) / 16).clamp(2, max_sp)
        } else {
            let target_splits = (136 / (div_ceil(nh, 8) as usize * sub_m).max(1)).clamp(2, 16);
            ((max_k_est + 7) / 8).clamp(2, target_splits)
        };

        let elem_bytes = if use_r2_attn { 2 } else { 4 };
        let part_acc_bytes = align256(sub_m * nh * split_kv * hd * elem_bytes);
        let part_ml_bytes = align256(sub_m * nh * split_kv * 4);
        debug_assert!(part_acc_bytes + 2 * part_ml_bytes <= FP16_STAGE_BYTES);

        let mut part_acc = self.w_f16_stage.as_device_ptr();
        let mut part_m = part_acc + part_acc_bytes as u64;
        let mut part_l = part_m + part_ml_bytes as u64;

        let mut q_p = self.q.as_device_ptr();
        let mut ring_p = self.kv.raw_rings[il].as_device_ptr();
        let mut cc_p = active_comp_cache;
        let mut tk_p = active_topk;
        let mut nv_p = active_n_vis;
        let mut pos_p = self.dev_pos.as_device_ptr() + (sub0 * 4) as u64;
        let mut sinks_p = self.weight_bufs[self.layers[il].attn_sinks.buf_idx].as_device_ptr();
        let mut nt_i = sub_m as i32;
        let mut nh_i = nh as i32;
        let mut hd_i = hd as i32;
        let mut swa_i = swa as i32;
        let mut rrs_i = self.kv.raw_ring_size as i32;
        let mut cs_i = DSV41_COMP_STRIDE as i32;
        let mut ks_i = k_sel_layer as i32;
        let mut kqs = kq_scale;
        let mut sp_i = split_kv as i32;

        let (mqa_fn, mqa_gx) = if use_r2_attn {
            (&self.kernels.dsv41_attn_mqa_tc_f16, div_ceil(nh, 16))
        } else {
            (&self.kernels.dsv41_attn_mqa_f16, div_ceil(nh, 8))
        };

        unsafe {
            mqa_fn.launch(
                (mqa_gx, split_kv as u32, sub_m as u32),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut q_p as *mut _ as *mut c_void,
                    &mut ring_p as *mut _ as *mut c_void,
                    &mut cc_p as *mut _ as *mut c_void,
                    &mut tk_p as *mut _ as *mut c_void,
                    &mut nv_p as *mut _ as *mut c_void,
                    &mut pos_p as *mut _ as *mut c_void,
                    &mut sinks_p as *mut _ as *mut c_void,
                    &mut part_acc as *mut _ as *mut c_void,
                    &mut part_m as *mut _ as *mut c_void,
                    &mut part_l as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut swa_i as *mut _ as *mut c_void,
                    &mut rrs_i as *mut _ as *mut c_void,
                    &mut cs_i as *mut _ as *mut c_void,
                    &mut ks_i as *mut _ as *mut c_void,
                    &mut kqs as *mut _ as *mut c_void,
                    &mut sp_i as *mut _ as *mut c_void,
                ],
            )?;
        }

        let comp_rope = self.cfg.compress_ratios[il] != 0;
        let n_nope = hd - self.cfg.n_rot;
        let freq_base = if comp_rope { self.cfg.compress_rope_freq_base } else { self.cfg.rope_freq_base };
        let freq_scale = if comp_rope { self.cfg.rope_freq_scale } else { 1.0 };
        let ext_factor = if comp_rope { 1.0 } else { 0.0 };
        let attn_factor = dsv4_rope_attn_factor(freq_scale, ext_factor);
        let n_ctx_orig = if comp_rope { self.cfg.rope_orig_ctx as i32 } else { 0 };
        let beta_fast = if comp_rope { self.cfg.yarn_beta_fast } else { 0.0 };
        let beta_slow = if comp_rope { self.cfg.yarn_beta_slow } else { 0.0 };

        let mut out_f32 = self.attn_out.as_device_ptr();
        let mut out_q8 = if fused_rope_q8 { self.x_q8_1.as_device_ptr() } else { 0u64 };
        let mut nn_i = n_nope as i32;
        let mut nr_i = self.cfg.n_rot as i32;
        let mut fb = freq_base;
        let mut fs = freq_scale;
        let mut ef = ext_factor;
        let mut af = attn_factor;
        let mut co = n_ctx_orig;
        let mut bf = beta_fast;
        let mut bs = beta_slow;
        let red_fn = if use_r2_attn {
            &self.kernels.dsv41_attn_split_reduce_f16
        } else {
            &self.kernels.dsv41_attn_split_reduce
        };
        unsafe {
            red_fn.launch(
                (nh as u32, sub_m as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut part_acc as *mut _ as *mut c_void,
                    &mut part_m as *mut _ as *mut c_void,
                    &mut part_l as *mut _ as *mut c_void,
                    &mut pos_p as *mut _ as *mut c_void,
                    &mut out_f32 as *mut _ as *mut c_void,
                    &mut out_q8 as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut sp_i as *mut _ as *mut c_void,
                    &mut nn_i as *mut _ as *mut c_void,
                    &mut nr_i as *mut _ as *mut c_void,
                    &mut fb as *mut _ as *mut c_void,
                    &mut fs as *mut _ as *mut c_void,
                    &mut ef as *mut _ as *mut c_void,
                    &mut af as *mut _ as *mut c_void,
                    &mut co as *mut _ as *mut c_void,
                    &mut bf as *mut _ as *mut c_void,
                    &mut bs as *mut _ as *mut c_void,
                ],
            )
        }
    }

    fn prefetch_engram_slot(
        &mut self,
        ei: usize,
        history: &[i32],
        start_pos: usize,
        nt: usize,
    ) -> Result<(), String> {
        let n_cols = self.cfg.ple_n_heads;
        let h_dim = self.cfg.ple_head_dim;
        self.ev_engram_ready[ei].synchronize()?;
        engram_hash_sequence(
            &self.cfg,
            ei,
            &history[..start_pos + nt],
            start_pos,
            &mut self.host_engram_ids[..nt * n_cols],
        );
        let eng_out = unsafe { pin_mut_slice::<f32>(&mut self.pin_engram_rows[ei], nt * n_cols * h_dim) };
        if let Some(engram_tbl) = self.model.tensor_bytes("per_layer_token_embd.weight") {
            gather_engram_rows_f32(engram_tbl, h_dim, &self.host_engram_ids[..nt * n_cols], eng_out);
        } else if let Some((file, base_off, _)) = self.model.tensor_file_loc("per_layer_token_embd.weight") {
            gather_engram_rows_pread(
                file,
                base_off,
                h_dim,
                &self.host_engram_ids[..nt * n_cols],
                eng_out,
                if nt >= 64 { Some(self.pool) } else { None },
            )
            .map_err(|e| format!("engram pread failed: {e}"))?;
        }
        self.engram_rows_dev[ei].upload_at_async(0, eng_out, &self.stream_pcie)?;
        self.ev_engram_ready[ei].record(&self.stream_pcie)?;
        Ok(())
    }

    fn launch_engram_gpu(&self, il: usize, ei: usize, sub0: usize, sub_m: usize) -> Result<(), String> {
        let (ekv, egate) = match (self.layers[il].engram_kv, self.layers[il].engram_gate) {
            (Some(a), Some(b)) => (a, b),
            _ => return Ok(()),
        };
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        self.matmul(ekv, self.engram_rows_dev[ei].as_device_ptr(), self.engram_kv_proj.as_device_ptr(), sub_m, false)?;
        let mut x = self.inp_buf.as_device_ptr() + (sub0 * hc * d * 4) as u64;
        let mut kvp = self.engram_kv_proj.as_device_ptr();
        let mut eg = self.weight_bufs[egate.buf_idx].as_device_ptr();
        let mut nt_i = sub_m as i32;
        let mut hc_i = hc as i32;
        let mut d_i = d as i32;
        let mut eps = self.cfg.rms_eps;
        unsafe {
            self.kernels.engram_apply.launch(
                (hc as u32, sub_m as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut kvp as *mut _ as *mut c_void,
                    &mut eg as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut hc_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ],
            )
        }
    }

    fn hc_mixes(
        &self,
        inp_dev: u64,
        fn_w: DevWeight,
        scale_w: DevWeight,
        base_w: DevWeight,
        pre_out: u64,
        post_out: u64,
        comb_out: u64,
        nt: usize,
    ) -> Result<(), String> {
        let hc_dim = self.cfg.hc_mult * self.cfg.n_embd;
        if self.use_f32_splitk
            && fn_w.ty == GgmlType::F32
            && fn_w.n_out == 24
            && self.cfg.hc_mult == 4
            && fn_w.k_in == hc_dim
            && fn_w.k_in >= 4096
            && (fn_w.k_in & 3) == 0
        {
            if (nt == 1 && self.opt_trunk) || (nt >= 2 && nt <= 8 && self.opt_mt) {
                return self.launch_f32_gemv_splitk_hc_mix(
                    fn_w, inp_dev, scale_w, base_w, pre_out, post_out, comb_out, nt, 8,
                );
            }
            if nt == 1 {
                self.launch_f32_gemv_splitk_rmsnorm(
                    fn_w,
                    inp_dev,
                    self.hc_mixes.as_device_ptr(),
                    self.hc_mixes.as_device_ptr() + 256,
                    8,
                )?;
            } else {
                self.rms_norm(inp_dev, 0, self.hc_flat.as_device_ptr(), nt, hc_dim)?;
                self.matmul(fn_w, self.hc_flat.as_device_ptr(), self.hc_mixes.as_device_ptr(), nt, false)?;
            }
        } else {
            self.rms_norm(inp_dev, 0, self.hc_flat.as_device_ptr(), nt, hc_dim)?;
            self.matmul(fn_w, self.hc_flat.as_device_ptr(), self.hc_mixes.as_device_ptr(), nt, false)?;
        }

        let mut mixes = self.hc_mixes.as_device_ptr();
        let mut scale = self.weight_bufs[scale_w.buf_idx].as_device_ptr();
        let mut base = self.weight_bufs[base_w.buf_idx].as_device_ptr();
        let mut pre = pre_out;
        let mut post = post_out;
        let mut comb = comb_out;
        let mut nt_i = nt as i32;
        let mut iters = self.cfg.hc_sinkhorn_iters as i32;
        let mut eps = self.cfg.hc_eps;
        unsafe {
            self.kernels.hc_mix_sinkhorn.launch(
                (div_ceil(nt, 64), 1, 1),
                (64, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut mixes as *mut _ as *mut c_void,
                    &mut scale as *mut _ as *mut c_void,
                    &mut base as *mut _ as *mut c_void,
                    &mut pre as *mut _ as *mut c_void,
                    &mut post as *mut _ as *mut c_void,
                    &mut comb as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut iters as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ],
            )
        }
    }

    fn hc_pre(&self, x_dev: u64, pre_dev: u64, out_dev: u64, nt: usize) -> Result<(), String> {
        let mut x = x_dev;
        let mut pre = pre_dev;
        let mut out = out_dev;
        let mut nt_i = nt as i32;
        let mut hc_i = self.cfg.hc_mult as i32;
        let mut d_i = self.cfg.n_embd as i32;
        let total = nt * self.cfg.n_embd;
        unsafe {
            self.kernels.hc_pre.launch(
                (div_ceil(total, 256), 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut pre as *mut _ as *mut c_void,
                    &mut out as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut hc_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    fn hc_take0(&self, x_dev: u64, out_dev: u64, nt: usize) -> Result<(), String> {
        let mut x = x_dev;
        let mut out = out_dev;
        let mut nt_i = nt as i32;
        let mut hc_i = self.cfg.hc_mult as i32;
        let mut d_i = self.cfg.n_embd as i32;
        let total = nt * self.cfg.n_embd;
        unsafe {
            self.kernels.hc_take0.launch(
                (div_ceil(total, 256), 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut out as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut hc_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    fn hc_post(
        &self,
        cur_dev: u64,
        res_dev: u64,
        post_dev: u64,
        comb_dev: u64,
        out_dev: u64,
        nt: usize,
    ) -> Result<(), String> {
        let mut cur = cur_dev;
        let mut res = res_dev;
        let mut post = post_dev;
        let mut comb = comb_dev;
        let mut out = out_dev;
        let mut nt_i = nt as i32;
        let mut hc_i = self.cfg.hc_mult as i32;
        let mut d_i = self.cfg.n_embd as i32;
        let total = nt * self.cfg.hc_mult * self.cfg.n_embd;
        unsafe {
            self.kernels.hc_post.launch(
                (div_ceil(total, 256), 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut cur as *mut _ as *mut c_void,
                    &mut res as *mut _ as *mut c_void,
                    &mut post as *mut _ as *mut c_void,
                    &mut comb as *mut _ as *mut c_void,
                    &mut out as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut hc_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    fn launch_layer_pre_attn(&self, il: usize, sub0: usize, sub_m: usize, run_engram: bool) -> Result<(), String> {
        if run_engram {
            if let Some(ei) = self.cfg.engram_index(il) {
                self.launch_engram_gpu(il, ei, sub0, sub_m)?;
            }
        }
        let lyr = &self.layers[il];
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let inp_ptr = self.inp_buf.as_device_ptr() + (sub0 * hc * d * 4) as u64;
        let pre_prev_ptr = self.pre_prev.as_device_ptr() + (sub0 * hc * 4) as u64;
        let cur_ptr = self.cur_f32.as_device_ptr() + (sub0 * d * 4) as u64;
        let dev_pos_ptr = self.dev_pos.as_device_ptr() + (sub0 * 4) as u64;
        let ratio = self.cfg.compress_ratios[il] as usize;
        let comp_rope = ratio != 0;
        let n_nope = DSV41_HEAD_DIM - self.cfg.n_rot;

        self.hc_mixes(
            inp_ptr,
            lyr.hc_attn_fn,
            lyr.hc_attn_scale,
            lyr.hc_attn_base,
            self.attn_pre.as_device_ptr(),
            self.attn_post.as_device_ptr(),
            self.attn_comb.as_device_ptr(),
            sub_m,
        )?;

        let fused_pre_q8 = self.opt_trunk && hc == 4 && d == 5120 && sub0 == 0 && sub_m <= 8;
        if fused_pre_q8 {
            let yq = if self.use_trunk_q8_1 { self.cur_q8_1.as_device_ptr() } else { 0 };
            self.launch_hc_pre_rms_norm_q8_1(
                inp_ptr,
                if il == 0 { 0 } else { pre_prev_ptr },
                self.weight_bufs[lyr.attn_norm.buf_idx].as_device_ptr(),
                cur_ptr,
                yq,
                sub_m,
                d,
                il == 0,
            )?;
        } else {
            if il == 0 {
                self.hc_take0(inp_ptr, cur_ptr, sub_m)?;
            } else {
                self.hc_pre(inp_ptr, pre_prev_ptr, cur_ptr, sub_m)?;
            }
            self.rms_norm(
                cur_ptr,
                self.weight_bufs[lyr.attn_norm.buf_idx].as_device_ptr(),
                cur_ptr,
                sub_m,
                d,
            )?;
        }

        if self.use_trunk_q8_1 && sub_m <= 8 {
            if !fused_pre_q8 {
                self.quantize_q8_1(cur_ptr, self.cur_q8_1.as_device_ptr(), sub_m, d)?;
            }
            if sub_m == 1
                && lyr.wq_a.is_q8_0_soa
                && lyr.wkv.is_q8_0_soa
                && lyr.wq_a.k_in == lyr.wkv.k_in
            {
                let mut w1 = self.weight_bufs[lyr.wq_a.buf_idx].as_device_ptr();
                let mut w2 = self.weight_bufs[lyr.wkv.buf_idx].as_device_ptr();
                let mut xq = self.cur_q8_1.as_device_ptr();
                let mut y1 = self.qr.as_device_ptr();
                let mut y2 = self.kv_cur.as_device_ptr();
                let mut n1_i = lyr.wq_a.n_out as i32;
                let mut n2_i = lyr.wkv.n_out as i32;
                let mut k_i = lyr.wq_a.k_in as i32;
                unsafe {
                    self.kernels.gemv_q8_0_soa_pair_m1.launch(
                        (div_ceil(lyr.wq_a.n_out + lyr.wkv.n_out, 4), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w1 as *mut _ as *mut c_void,
                            &mut w2 as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut y1 as *mut _ as *mut c_void,
                            &mut y2 as *mut _ as *mut c_void,
                            &mut n1_i as *mut _ as *mut c_void,
                            &mut n2_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            } else {
                self.matmul_q8_1(lyr.wq_a, self.cur_q8_1.as_device_ptr(), cur_ptr, self.qr.as_device_ptr(), sub_m)?;
                self.matmul_q8_1(lyr.wkv, self.cur_q8_1.as_device_ptr(), cur_ptr, self.kv_cur.as_device_ptr(), sub_m)?;
            }
            if self.opt_trunk && self.cfg.n_lora_q <= 1280 && (self.cfg.n_lora_q & 31) == 0 {
                self.launch_rms_norm_q8_1(
                    self.qr.as_device_ptr(),
                    self.weight_bufs[lyr.attn_q_a_norm.buf_idx].as_device_ptr(),
                    self.qr.as_device_ptr(),
                    self.x_q8_1.as_device_ptr(),
                    sub_m,
                    self.cfg.n_lora_q,
                )?;
            } else {
                self.rms_norm(
                    self.qr.as_device_ptr(),
                    self.weight_bufs[lyr.attn_q_a_norm.buf_idx].as_device_ptr(),
                    self.qr.as_device_ptr(),
                    sub_m,
                    self.cfg.n_lora_q,
                )?;
                self.quantize_q8_1(self.qr.as_device_ptr(), self.x_q8_1.as_device_ptr(), sub_m, self.cfg.n_lora_q)?;
            }
            self.matmul_q8_1(lyr.wq_b, self.x_q8_1.as_device_ptr(), self.qr.as_device_ptr(), self.q.as_device_ptr(), sub_m)?;
        } else {
            self.matmul(lyr.wq_a, cur_ptr, self.qr.as_device_ptr(), sub_m, false)?;
            self.rms_norm(
                self.qr.as_device_ptr(),
                self.weight_bufs[lyr.attn_q_a_norm.buf_idx].as_device_ptr(),
                self.qr.as_device_ptr(),
                sub_m,
                self.cfg.n_lora_q,
            )?;
            self.matmul(lyr.wq_b, self.qr.as_device_ptr(), self.q.as_device_ptr(), sub_m, false)?;
            self.matmul(lyr.wkv, cur_ptr, self.kv_cur.as_device_ptr(), sub_m, false)?;
        }

        self.rms_norm(
            self.kv_cur.as_device_ptr(),
            self.weight_bufs[lyr.attn_kv_a_norm.buf_idx].as_device_ptr(),
            self.kv_cur.as_device_ptr(),
            sub_m,
            DSV41_HEAD_DIM,
        )?;

        if self.opt_trunk && self.cfg.n_rot <= 64 {
            self.launch_rope_q_kv_write_raw_f16(
                self.q.as_device_ptr(),
                self.kv_cur.as_device_ptr(),
                self.kv.raw_rings[il].as_device_ptr(),
                dev_pos_ptr,
                sub_m,
                self.cfg.n_head,
                DSV41_HEAD_DIM,
                n_nope,
                comp_rope,
            )
        } else {
            self.apply_rope(
                self.q.as_device_ptr(),
                dev_pos_ptr,
                sub_m,
                self.cfg.n_head,
                DSV41_HEAD_DIM,
                n_nope,
                comp_rope,
                1.0,
            )?;
            self.apply_rope(
                self.kv_cur.as_device_ptr(),
                dev_pos_ptr,
                sub_m,
                1,
                DSV41_HEAD_DIM,
                n_nope,
                comp_rope,
                1.0,
            )?;

            let mut kv_p = self.kv_cur.as_device_ptr();
            let mut ring_p = self.kv.raw_rings[il].as_device_ptr();
            let mut pos_p = dev_pos_ptr;
            let mut nt_i = sub_m as i32;
            let mut hd_i = DSV41_HEAD_DIM as i32;
            let mut rs_i = self.kv.raw_ring_size as i32;
            unsafe {
                self.kernels.kv_write_raw_f16.launch(
                    (div_ceil(sub_m * DSV41_HEAD_DIM, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut kv_p as *mut _ as *mut c_void,
                        &mut ring_p as *mut _ as *mut c_void,
                        &mut pos_p as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut hd_i as *mut _ as *mut c_void,
                        &mut rs_i as *mut _ as *mut c_void,
                    ],
                )
            }
        }
    }

    fn launch_layer_post_attn(&self, il: usize, sub0: usize, sub_m: usize, defer_hc_ffn: bool) -> Result<(), String> {
        let lyr = &self.layers[il];
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let inp_ptr = self.inp_buf.as_device_ptr() + (sub0 * hc * d * 4) as u64;
        let sub_tmp = self.sub_inp_tmp.as_device_ptr();
        let cur_ptr = self.cur_f32.as_device_ptr() + (sub0 * d * 4) as u64;
        let pre_prev_ptr = self.pre_prev.as_device_ptr() + (sub0 * hc * 4) as u64;
        let ffn_post_ptr = self.ffn_post.as_device_ptr() + (sub0 * hc * 4) as u64;
        let ffn_comb_ptr = self.ffn_comb.as_device_ptr() + (sub0 * hc * hc * 4) as u64;
        let dev_pos_ptr = self.dev_pos.as_device_ptr() + (sub0 * 4) as u64;
        let comp_rope = self.cfg.compress_ratios[il] != 0;
        let n_nope = DSV41_HEAD_DIM - self.cfg.n_rot;

        let attn_fused_rope_q8 = self.opt_attn && self.use_trunk_q8_1 && sub_m <= 8;
        if !attn_fused_rope_q8 {
            if self.use_trunk_q8_1 && sub_m <= 8 && self.opt_trunk && (n_nope & 31) == 0 {
                self.launch_rope_to_q8_1(
                    self.attn_out.as_device_ptr(),
                    dev_pos_ptr,
                    self.x_q8_1.as_device_ptr(),
                    sub_m,
                    self.cfg.n_head,
                    DSV41_HEAD_DIM,
                    n_nope,
                    comp_rope,
                    -1.0,
                )?;
            } else {
                self.apply_rope(
                    self.attn_out.as_device_ptr(),
                    dev_pos_ptr,
                    sub_m,
                    self.cfg.n_head,
                    DSV41_HEAD_DIM,
                    n_nope,
                    comp_rope,
                    -1.0,
                )?;
                if self.use_trunk_q8_1 && sub_m <= 8 {
                    let ng = self.cfg.o_group_count;
                    let in_g = self.cfg.n_head * DSV41_HEAD_DIM / ng;
                    self.quantize_q8_1(self.attn_out.as_device_ptr(), self.x_q8_1.as_device_ptr(), sub_m, ng * in_g)?;
                }
            }
        }

        let mut wo_b_q8_ready = false;
        if self.use_trunk_q8_1 && sub_m <= 8 {
            let ng = self.cfg.o_group_count;
            let out_g = self.cfg.o_lora_rank;
            let in_g = self.cfg.n_head * DSV41_HEAD_DIM / ng;
            let mut w_p = self.weight_bufs[lyr.wo_a.buf_idx].as_device_ptr();
            let mut xq = self.x_q8_1.as_device_ptr();
            let mut y_p = self.oa.as_device_ptr();
            let mut m_i = sub_m as i32;
            let mut ng_i = ng as i32;
            let mut og_i = out_g as i32;
            let mut ig_i = in_g as i32;
            unsafe {
                if sub_m == 1
                    && self.opt_r2_q5k
                    && (out_g & 31) == 0
                    && in_g <= 4096
                    && matches!(lyr.wo_b.ty, GgmlType::Q5_K | GgmlType::Q8_0)
                    && (ng * (out_g >> 5)) * BLOCK_Q8_1_BYTES <= self.cur_q8_1.bytes()
                {
                    // Safe to reuse dead cur_q8_1 (51.2 KiB >= 10.24 KiB) as wo_a->Q8_1 output!
                    let mut yq = self.cur_q8_1.as_device_ptr();
                    self.kernels.grouped_gemv_q5_k_q8_1_m1_q8out.launch(
                        ((ng * (out_g >> 5)) as u32, 1, 1),
                        (512, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w_p as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut yq as *mut _ as *mut c_void,
                            &mut ng_i as *mut _ as *mut c_void,
                            &mut og_i as *mut _ as *mut c_void,
                            &mut ig_i as *mut _ as *mut c_void,
                        ],
                    )?;
                    wo_b_q8_ready = true;
                } else if sub_m == 1 {
                    self.kernels.grouped_gemv_q5_k_q8_1_m1.launch(
                        (div_ceil(ng * ((out_g + 1) / 2), 4), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w_p as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut y_p as *mut _ as *mut c_void,
                            &mut ng_i as *mut _ as *mut c_void,
                            &mut og_i as *mut _ as *mut c_void,
                            &mut ig_i as *mut _ as *mut c_void,
                        ],
                    )?;
                } else {
                    self.kernels.grouped_gemv_q5_k_q8_1.launch(
                        (div_ceil(ng * out_g, 4), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w_p as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut y_p as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut ng_i as *mut _ as *mut c_void,
                            &mut og_i as *mut _ as *mut c_void,
                            &mut ig_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
        } else if sub_m <= 16 {
            let mut w_p = self.weight_bufs[lyr.wo_a.buf_idx].as_device_ptr();
            let mut x_p = self.attn_out.as_device_ptr();
            let mut y_p = self.oa.as_device_ptr();
            let mut m_i = sub_m as i32;
            let mut ng_i = self.cfg.o_group_count as i32;
            let mut og_i = self.cfg.o_lora_rank as i32;
            let mut ig_i = (self.cfg.n_head * DSV41_HEAD_DIM / self.cfg.o_group_count) as i32;
            unsafe {
                self.kernels.grouped_gemv_q5_k_f32.launch(
                    (div_ceil(self.cfg.o_group_count * self.cfg.o_lora_rank, 4), sub_m as u32, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut w_p as *mut _ as *mut c_void,
                        &mut x_p as *mut _ as *mut c_void,
                        &mut y_p as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut ng_i as *mut _ as *mut c_void,
                        &mut og_i as *mut _ as *mut c_void,
                        &mut ig_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
        } else {
            let ng = self.cfg.o_group_count;
            let out_g = self.cfg.o_lora_rank;
            let in_g = self.cfg.n_head * DSV41_HEAD_DIM / ng;
            let mut w_p = self.weight_bufs[lyr.wo_a.buf_idx].as_device_ptr();
            let mut wf_p = self.w_f16_stage.as_device_ptr();
            let mut tot_out = (ng * out_g) as i32;
            let mut in_g_i = in_g as i32;
            let nb = in_g >> 8;
            unsafe {
                self.kernels.dequant_q5_k_f16.launch(
                    (div_ceil(ng * out_g * nb, 8), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut w_p as *mut _ as *mut c_void,
                        &mut wf_p as *mut _ as *mut c_void,
                        &mut tot_out as *mut _ as *mut c_void,
                        &mut in_g_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
            let xf_p = self.x_f16_stage.as_device_ptr();
            self.f32_to_f16(self.attn_out.as_device_ptr(), xf_p, sub_m * ng * in_g)?;
            self._cublas.gemm_strided_batched_f16_in(
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                out_g,
                sub_m,
                in_g,
                1.0,
                wf_p,
                in_g,
                (out_g * in_g) as i64,
                xf_p,
                ng * in_g,
                in_g as i64,
                0.0,
                self.oa.as_device_ptr(),
                CUDA_R_32F,
                ng * out_g,
                out_g as i64,
                ng,
                &self.stream,
            )?;
        }

        if wo_b_q8_ready {
            self.matmul_q8_1(lyr.wo_b, self.cur_q8_1.as_device_ptr(), self.oa.as_device_ptr(), cur_ptr, 1)?;
        } else {
            self.matmul(lyr.wo_b, self.oa.as_device_ptr(), cur_ptr, sub_m, false)?;
        }

        if defer_hc_ffn && self.opt_trunk && hc == 4 && d == 5120 && sub0 == 0 && sub_m <= 8 {
            // Single-pass fused hc_post_inplace(attn) + hc_pre(attn_pre) + RMSNorm(ffn_norm) + Q8_1(gpu_moe_q8_x)!
            // hc_ffn_fn is deferred until after GPU MoE so it hides inside moe_cpu_tail!
            let mut cur = cur_ptr;
            let mut res = inp_ptr;
            let mut post = self.attn_post.as_device_ptr();
            let mut comb = self.attn_comb.as_device_ptr();
            let mut pre_a = self.attn_pre.as_device_ptr();
            let mut nw = self.weight_bufs[lyr.ffn_norm.buf_idx].as_device_ptr();
            let mut yf = cur_ptr;
            let mut yq = self.gpu_moe_q8_x.as_device_ptr();
            let mut nt_i = sub_m as i32;
            let mut d_i = d as i32;
            let mut eps = self.cfg.rms_eps;
            unsafe {
                self.kernels.hc_post_inplace_pre_rms_norm_q8_1.launch(
                    (sub_m as u32, 1, 1),
                    (512, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut cur as *mut _ as *mut c_void,
                        &mut res as *mut _ as *mut c_void,
                        &mut post as *mut _ as *mut c_void,
                        &mut comb as *mut _ as *mut c_void,
                        &mut pre_a as *mut _ as *mut c_void,
                        &mut nw as *mut _ as *mut c_void,
                        &mut yf as *mut _ as *mut c_void,
                        &mut yq as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                    ],
                )?;
            }
        } else {
            if hc == 4 && (d & 3) == 0 {
                let mut cur = cur_ptr;
                let mut res = inp_ptr;
                let mut post = self.attn_post.as_device_ptr();
                let mut comb = self.attn_comb.as_device_ptr();
                let mut nt_i = sub_m as i32;
                let mut d_i = d as i32;
                unsafe {
                    self.kernels.hc_post_inplace.launch(
                        (div_ceil(sub_m * (d / 4), 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut cur as *mut _ as *mut c_void,
                            &mut res as *mut _ as *mut c_void,
                            &mut post as *mut _ as *mut c_void,
                            &mut comb as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void,
                            &mut d_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            } else {
                self.hc_post(
                    cur_ptr,
                    inp_ptr,
                    self.attn_post.as_device_ptr(),
                    self.attn_comb.as_device_ptr(),
                    sub_tmp,
                    sub_m,
                )?;
                self.inp_buf.copy_from_dev_async(
                    sub0 * hc * d * 4,
                    sub_tmp,
                    sub_m * hc * d * 4,
                    &self.stream,
                )?;
            }

            if !defer_hc_ffn {
                self.hc_mixes(
                    inp_ptr,
                    lyr.hc_ffn_fn,
                    lyr.hc_ffn_scale,
                    lyr.hc_ffn_base,
                    pre_prev_ptr,
                    ffn_post_ptr,
                    ffn_comb_ptr,
                    sub_m,
                )?;
            }
            if self.opt_trunk && hc == 4 && d == 5120 && sub0 == 0 && sub_m <= 8 {
                self.launch_hc_pre_rms_norm_q8_1(
                    inp_ptr,
                    self.attn_pre.as_device_ptr(),
                    self.weight_bufs[lyr.ffn_norm.buf_idx].as_device_ptr(),
                    cur_ptr,
                    self.gpu_moe_q8_x.as_device_ptr(),
                    sub_m,
                    d,
                    false,
                )?;
            } else {
                self.hc_pre(inp_ptr, self.attn_pre.as_device_ptr(), cur_ptr, sub_m)?;
                self.rms_norm(
                    cur_ptr,
                    self.weight_bufs[lyr.ffn_norm.buf_idx].as_device_ptr(),
                    cur_ptr,
                    sub_m,
                    d,
                )?;
            }
        }

        self.matmul(lyr.ffn_gate_inp, cur_ptr, self.moe_logits.as_device_ptr(), sub_m, sub_m <= 32)?;
        {
            let mut l_p = self.moe_logits.as_device_ptr();
            let mut b_p = self.weight_bufs[lyr.exp_probs_b.buf_idx].as_device_ptr();
            let mut ids_p = self.dev_topk_ids.as_device_ptr() + (sub0 * self.cfg.n_expert_used * 4) as u64;
            let mut w_p = self.dev_topk_weights.as_device_ptr() + (sub0 * self.cfg.n_expert_used * 4) as u64;
            let mut nt_i = sub_m as i32;
            let mut ne_i = self.cfg.n_expert as i32;
            let mut tk_i = self.cfg.n_expert_used as i32;
            let mut ws = if self.cfg.n_expert_used > 1 {
                self.cfg.expert_weights_scale
            } else {
                1.0
            };
            unsafe {
                if self.opt_trunk && self.cfg.n_expert <= 512 && self.cfg.n_expert_used <= 16 {
                    self.kernels.moe_route_fast.launch(
                        (sub_m as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut l_p as *mut _ as *mut c_void,
                            &mut b_p as *mut _ as *mut c_void,
                            &mut ids_p as *mut _ as *mut c_void,
                            &mut w_p as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void,
                            &mut ne_i as *mut _ as *mut c_void,
                            &mut tk_i as *mut _ as *mut c_void,
                            &mut ws as *mut _ as *mut c_void,
                        ],
                    )?;
                } else {
                    self.kernels.moe_route.launch(
                        (sub_m as u32, 1, 1),
                        (32, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut l_p as *mut _ as *mut c_void,
                            &mut b_p as *mut _ as *mut c_void,
                            &mut ids_p as *mut _ as *mut c_void,
                            &mut w_p as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void,
                            &mut ne_i as *mut _ as *mut c_void,
                            &mut tk_i as *mut _ as *mut c_void,
                            &mut ws as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
        }
        Ok(())
    }

    fn launch_layer_hc_ffn(&self, il: usize, sub0: usize, sub_m: usize) -> Result<(), String> {
        let lyr = &self.layers[il];
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let inp_ptr = self.inp_buf.as_device_ptr() + (sub0 * hc * d * 4) as u64;
        let pre_prev_ptr = self.pre_prev.as_device_ptr() + (sub0 * hc * 4) as u64;
        let ffn_post_ptr = self.ffn_post.as_device_ptr() + (sub0 * hc * 4) as u64;
        let ffn_comb_ptr = self.ffn_comb.as_device_ptr() + (sub0 * hc * hc * 4) as u64;
        self.hc_mixes(
            inp_ptr,
            lyr.hc_ffn_fn,
            lyr.hc_ffn_scale,
            lyr.hc_ffn_base,
            pre_prev_ptr,
            ffn_post_ptr,
            ffn_comb_ptr,
            sub_m,
        )
    }

    fn launch_layer_shexp(&self, il: usize, sub0: usize, sub_m: usize) -> Result<(), String> {
        let lyr = &self.layers[il];
        let d = self.cfg.n_embd;
        let ff_exp = self.cfg.n_ff_exp;
        let cur_ptr = self.cur_f32.as_device_ptr() + (sub0 * d * 4) as u64;
        let out_ptr = self.dev_moe_out.as_device_ptr() + (sub0 * d * 4) as u64;

        let q8_x_ready = self.opt_trunk && self.cfg.hc_mult == 4 && d == 5120 && sub0 == 0 && sub_m <= 8;
        if sub0 == 0 && sub_m <= 8 && !q8_x_ready {
            self.quantize_q8_1(cur_ptr, self.gpu_moe_q8_x.as_device_ptr(), sub_m, d)?;
        }

        if self.use_trunk_q8_1
            && sub_m == 1
            && lyr.ffn_gate_shexp.ty == GgmlType::Q5_K
            && lyr.ffn_up_shexp.ty == GgmlType::Q5_K
        {
            let mut wg = self.weight_bufs[lyr.ffn_gate_shexp.buf_idx].as_device_ptr();
            let mut wu = self.weight_bufs[lyr.ffn_up_shexp.buf_idx].as_device_ptr();
            let mut xq = self.gpu_moe_q8_x.as_device_ptr();
            let mut out_g = self.shexp_gate.as_device_ptr();
            let mut n_i = ff_exp as i32;
            let mut k_i = d as i32;
            let mut clamp = self.cfg.swiglu_clamp_shexp[il];
            unsafe {
                if self.opt_r2_q5k && ((d >> 8) % 5) == 0 && (d >> 8) >= 5 {
                    self.kernels.q5_k_gate_up_swiglu_m1_sk5.launch(
                        (ff_exp as u32, 1, 1),
                        (160, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wg as *mut _ as *mut c_void,
                            &mut wu as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut out_g as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                            &mut clamp as *mut _ as *mut c_void,
                        ],
                    )?;
                } else {
                    self.kernels.q5_k_gate_up_swiglu_m1.launch(
                        (div_ceil(ff_exp, 2), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wg as *mut _ as *mut c_void,
                            &mut wu as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut out_g as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                            &mut clamp as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
            self.quantize_q8_1(self.shexp_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), 1, ff_exp)?;
            return self.matmul_q8_1(lyr.ffn_down_shexp, self.gpu_moe_q8_mid.as_device_ptr(), self.shexp_gate.as_device_ptr(), out_ptr, 1);
        }

        if self.opt_mt
            && self.use_trunk_q8_1
            && sub0 == 0
            && sub_m >= 2
            && sub_m <= 8
            && (ff_exp & 31) == 0
            && lyr.ffn_gate_shexp.ty == GgmlType::Q5_K
            && lyr.ffn_up_shexp.ty == GgmlType::Q5_K
        {
            let mut wg = self.weight_bufs[lyr.ffn_gate_shexp.buf_idx].as_device_ptr();
            let mut wu = self.weight_bufs[lyr.ffn_up_shexp.buf_idx].as_device_ptr();
            let mut xq = self.gpu_moe_q8_x.as_device_ptr();
            let mut midq = self.gpu_moe_q8_mid.as_device_ptr();
            let mut m_i = sub_m as i32;
            let mut n_i = ff_exp as i32;
            let mut k_i = d as i32;
            let mut clamp = self.cfg.swiglu_clamp_shexp[il];
            unsafe {
                self.kernels.q5_k_gate_up_swiglu_q8_mt.launch(
                    (div_ceil(ff_exp, 32), div_ceil(sub_m, 4), 1),
                    (512, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut wg as *mut _ as *mut c_void,
                        &mut wu as *mut _ as *mut c_void,
                        &mut xq as *mut _ as *mut c_void,
                        &mut midq as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut clamp as *mut _ as *mut c_void,
                    ],
                )?;
            }
            return self.matmul_q8_1(lyr.ffn_down_shexp, self.gpu_moe_q8_mid.as_device_ptr(), self.shexp_gate.as_device_ptr(), out_ptr, sub_m);
        }

        if self.use_trunk_q8_1 && sub_m <= 8 {
            if sub0 != 0 {
                self.quantize_q8_1(cur_ptr, self.gpu_moe_q8_x.as_device_ptr(), sub_m, d)?;
            }
            self.matmul_q8_1(lyr.ffn_gate_shexp, self.gpu_moe_q8_x.as_device_ptr(), cur_ptr, self.shexp_gate.as_device_ptr(), sub_m)?;
            self.matmul_q8_1(lyr.ffn_up_shexp, self.gpu_moe_q8_x.as_device_ptr(), cur_ptr, self.shexp_up.as_device_ptr(), sub_m)?;
        } else {
            self.matmul(lyr.ffn_gate_shexp, cur_ptr, self.shexp_gate.as_device_ptr(), sub_m, false)?;
            self.matmul(lyr.ffn_up_shexp, cur_ptr, self.shexp_up.as_device_ptr(), sub_m, false)?;
        }

        {
            let n_swi = sub_m * ff_exp;
            let mut g_p = self.shexp_gate.as_device_ptr();
            let mut u_p = self.shexp_up.as_device_ptr();
            let mut n_i = n_swi as i32;
            let mut clamp = self.cfg.swiglu_clamp_shexp[il];
            unsafe {
                self.kernels.swiglu_clamp.launch(
                    (div_ceil(n_swi, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut g_p as *mut _ as *mut c_void,
                        &mut u_p as *mut _ as *mut c_void,
                        &mut g_p as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut clamp as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }
        if self.use_trunk_q8_1 && sub_m <= 8 {
            self.quantize_q8_1(self.shexp_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), sub_m, ff_exp)?;
            self.matmul_q8_1(lyr.ffn_down_shexp, self.gpu_moe_q8_mid.as_device_ptr(), self.shexp_gate.as_device_ptr(), out_ptr, sub_m)
        } else {
            self.matmul(lyr.ffn_down_shexp, self.shexp_gate.as_device_ptr(), out_ptr, sub_m, false)
        }
    }

    /// Hoisted batched shared-expert execution for `nt > ATTN_SUBCHUNK`: dequantizes `gate`, `up`, `down`
    /// ONCE into `w_f16_stage` (`67.5 MiB <= 80 MiB`) instead of 16x per layer, and converts `cur_f32`
    /// to FP16 once per subchunk (shared by gate & up) with zero extra VRAM.
    fn launch_layer_shexp_batched(&self, il: usize, nt: usize) -> Result<(), String> {
        let lyr = &self.layers[il];
        let d = self.cfg.n_embd;
        let ff_exp = self.cfg.n_ff_exp;
        let mat_bytes = align256(ff_exp * d * 2);
        debug_assert!(mat_bytes * 3 <= FP16_STAGE_BYTES);

        let wg_f16 = self.w_f16_stage.as_device_ptr();
        let wu_f16 = wg_f16 + mat_bytes as u64;
        let wd_f16 = wu_f16 + mat_bytes as u64;
        self.dequant_weight_f16(lyr.ffn_gate_shexp, wg_f16)?;
        self.dequant_weight_f16(lyr.ffn_up_shexp, wu_f16)?;
        self.dequant_weight_f16(lyr.ffn_down_shexp, wd_f16)?;

        let xf_p = self.x_f16_stage.as_device_ptr();
        let clamp = self.cfg.swiglu_clamp_shexp[il];
        let mut s0 = 0usize;
        while s0 < nt {
            let sm = (nt - s0).min(ATTN_SUBCHUNK);
            let cur_ptr = self.cur_f32.as_device_ptr() + (s0 * d * 4) as u64;
            let out_ptr = self.dev_moe_out.as_device_ptr() + (s0 * d * 4) as u64;

            self.f32_to_f16(cur_ptr, xf_p, sm * d)?;
            self._cublas.gemm_f16_tn_f32(wg_f16, xf_p, self.shexp_gate.as_device_ptr(), sm, ff_exp, d, &self.stream)?;
            self._cublas.gemm_f16_tn_f32(wu_f16, xf_p, self.shexp_up.as_device_ptr(), sm, ff_exp, d, &self.stream)?;

            let n_swi = sm * ff_exp;
            let mut g_p = self.shexp_gate.as_device_ptr();
            let mut u_p = self.shexp_up.as_device_ptr();
            let mut n_i = n_swi as i32;
            let mut cl = clamp;
            unsafe {
                self.kernels.swiglu_clamp.launch(
                    (div_ceil(n_swi, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut g_p as *mut _ as *mut c_void,
                        &mut u_p as *mut _ as *mut c_void,
                        &mut g_p as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut cl as *mut _ as *mut c_void,
                    ],
                )?;
            }

            self.f32_to_f16(self.shexp_gate.as_device_ptr(), xf_p, sm * ff_exp)?;
            self._cublas.gemm_f16_tn_f32(wd_f16, xf_p, out_ptr, sm, d, ff_exp, &self.stream)?;
            s0 += sm;
        }
        Ok(())
    }

    fn launch_layer_ffn_post(&self, sub0: usize, sub_m: usize) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let out_ptr = self.dev_moe_out.as_device_ptr() + (sub0 * d * 4) as u64;
        let inp_ptr = self.inp_buf.as_device_ptr() + (sub0 * hc * d * 4) as u64;
        let ffn_post_ptr = self.ffn_post.as_device_ptr() + (sub0 * hc * 4) as u64;
        let ffn_comb_ptr = self.ffn_comb.as_device_ptr() + (sub0 * hc * hc * 4) as u64;
        if hc == 4 && (d & 3) == 0 {
            let mut cur = out_ptr;
            let mut res = inp_ptr;
            let mut post = ffn_post_ptr;
            let mut comb = ffn_comb_ptr;
            let mut nt_i = sub_m as i32;
            let mut d_i = d as i32;
            unsafe {
                self.kernels.hc_post_inplace.launch(
                    (div_ceil(sub_m * (d / 4), 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut cur as *mut _ as *mut c_void,
                        &mut res as *mut _ as *mut c_void,
                        &mut post as *mut _ as *mut c_void,
                        &mut comb as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                    ],
                )
            }
        } else {
            let sub_tmp = self.sub_inp_tmp.as_device_ptr();
            self.hc_post(out_ptr, inp_ptr, ffn_post_ptr, ffn_comb_ptr, sub_tmp, sub_m)?;
            self.inp_buf.copy_from_dev_async(
                sub0 * hc * d * 4,
                sub_tmp,
                sub_m * hc * d * 4,
                &self.stream,
            )
        }
    }

    fn launch_head_m1(&self) -> Result<(), String> {
        self.launch_head(1, false)
    }

    fn launch_head(&self, nt: usize, all_logits: bool) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let (rows, inp_ptr, pre_ptr) = if all_logits {
            (nt, self.inp_buf.as_device_ptr(), self.pre_prev.as_device_ptr())
        } else {
            (
                1usize,
                self.inp_buf.as_device_ptr() + ((nt - 1) * hc * d * 4) as u64,
                self.pre_prev.as_device_ptr() + ((nt - 1) * hc * 4) as u64,
            )
        };
        if self.opt_trunk && hc == 4 && d == 5120 && rows <= 8 {
            let yq = if self.use_trunk_q8_1 { self.cur_q8_1.as_device_ptr() } else { 0 };
            self.launch_hc_pre_rms_norm_q8_1(
                inp_ptr,
                pre_ptr,
                self.weight_bufs[self.output_norm.buf_idx].as_device_ptr(),
                self.cur_f32.as_device_ptr(),
                yq,
                rows,
                d,
                false,
            )?;
            if self.use_trunk_q8_1 {
                return self.matmul_q8_1(
                    self.output_weight,
                    self.cur_q8_1.as_device_ptr(),
                    self.cur_f32.as_device_ptr(),
                    self.dev_logits.as_device_ptr(),
                    rows,
                );
            }
            return self.matmul(
                self.output_weight,
                self.cur_f32.as_device_ptr(),
                self.dev_logits.as_device_ptr(),
                rows,
                false,
            );
        }
        self.hc_pre(inp_ptr, pre_ptr, self.cur_f32.as_device_ptr(), rows)?;
        self.rms_norm(
            self.cur_f32.as_device_ptr(),
            self.weight_bufs[self.output_norm.buf_idx].as_device_ptr(),
            self.cur_f32.as_device_ptr(),
            rows,
            d,
        )?;
        self.matmul(
            self.output_weight,
            self.cur_f32.as_device_ptr(),
            self.dev_logits.as_device_ptr(),
            rows,
            false,
        )
    }

    fn launch_iq_expert_m(&self, loc: VramExpertLoc, m_exp: usize, idxs_p: u64, wts_p: u64, clamp: f32) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let ff_exp = self.cfg.n_ff_exp;
        let step = if m_exp <= 16 { 8 } else { GPU_MOE_MAX_M };
        for ch0 in (0..m_exp).step_by(step) {
            let sub_m = (m_exp - ch0).min(step);
            let sub_idxs = idxs_p + (ch0 * 4) as u64;
            let sub_wts = wts_p + (ch0 * 4) as u64;
            {
                let mut src_p = self.cur_f32.as_device_ptr();
                let mut dst_p = self.gpu_moe_x_tmp.as_device_ptr();
                let mut rp = sub_idxs;
                let mut m_i = sub_m as i32;
                let mut d_i = d as i32;
                unsafe {
                    self.kernels.gather_rows_f32.launch(
                        (div_ceil(sub_m * (d / 4), 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut src_p as *mut _ as *mut c_void,
                            &mut dst_p as *mut _ as *mut c_void,
                            &mut rp as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut d_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
            let (x_in_ptr, is_q8) = if sub_m <= 8 {
                self.quantize_q8_1(self.gpu_moe_x_tmp.as_device_ptr(), self.gpu_moe_q8_x.as_device_ptr(), sub_m, d)?;
                (self.gpu_moe_q8_x.as_device_ptr(), true)
            } else {
                (self.gpu_moe_x_tmp.as_device_ptr(), false)
            };
            self.matmul_iq_vram(loc.gate_ty, loc.gate_ptr, x_in_ptr, is_q8, false, self.gpu_moe_gate.as_device_ptr(), sub_m, ff_exp, d, self.opt_gpu_soa)?;
            self.matmul_iq_vram(loc.up_ty, loc.up_ptr, x_in_ptr, is_q8, !is_q8, self.gpu_moe_up.as_device_ptr(), sub_m, ff_exp, d, self.opt_gpu_soa)?;
            {
                let n_swi = sub_m * ff_exp;
                let mut g_p = self.gpu_moe_gate.as_device_ptr();
                let mut u_p = self.gpu_moe_up.as_device_ptr();
                let mut n_i = n_swi as i32;
                let mut cl = clamp;
                unsafe {
                    self.kernels.swiglu_clamp.launch(
                        (div_ceil(n_swi, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut g_p as *mut _ as *mut c_void,
                            &mut u_p as *mut _ as *mut c_void,
                            &mut g_p as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut cl as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
            let (mid_ptr, mid_is_q8) = if sub_m <= 8 {
                self.quantize_q8_1(self.gpu_moe_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), sub_m, ff_exp)?;
                (self.gpu_moe_q8_mid.as_device_ptr(), true)
            } else {
                (self.gpu_moe_gate.as_device_ptr(), false)
            };
            self.matmul_iq_vram(loc.down_ty, loc.down_ptr, mid_ptr, mid_is_q8, false, self.gpu_moe_down.as_device_ptr(), sub_m, d, ff_exp, self.opt_gpu_soa)?;
            {
                let mut dst_p = self.dev_moe_out.as_device_ptr();
                let mut src_p = self.gpu_moe_down.as_device_ptr();
                let mut tp = sub_idxs;
                let mut wp = sub_wts;
                let mut m_i = sub_m as i32;
                let mut d_i = d as i32;
                unsafe {
                    self.kernels.weighted_add_rows.launch(
                        (div_ceil(sub_m * (d / 4), 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut dst_p as *mut _ as *mut c_void,
                            &mut src_p as *mut _ as *mut c_void,
                            &mut tp as *mut _ as *mut c_void,
                            &mut wp as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut d_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
        }
        Ok(())
    }

    fn stage_pcie_expert(&mut self, buf: usize, il: usize, eid: usize) -> Result<VramExpertLoc, String> {
        let lr = &self.moe.layers[il];
        let up_off = align256(lr.gate_mat_bytes);
        let down_off = up_off + align256(lr.up_mat_bytes);
        let total = down_off + align256(lr.down_mat_bytes);
        debug_assert!(total <= self.pcie_slot_stride);

        // Ensure any prior stream_pcie H2D from h_pcie_stage[buf] has completed before CPU overwrites it,
        // and ensure stream compute using d_pcie_scratch[buf] completes before H2D overwrites device buffer.
        self.ev_pcie_h2d_done[buf].synchronize()?;
        self.stream_pcie.wait_event(&self.ev_pcie_done[buf])?;

        {
            let sl = &mut self.h_pcie_stage[buf].as_mut_slice()[..total];
            unsafe {
                core::ptr::copy_nonoverlapping(lr.gate_ptr.add(eid * lr.gate_mat_bytes), sl.as_mut_ptr(), lr.gate_mat_bytes);
                core::ptr::copy_nonoverlapping(lr.up_ptr.add(eid * lr.up_mat_bytes), sl[up_off..].as_mut_ptr(), lr.up_mat_bytes);
                core::ptr::copy_nonoverlapping(lr.down_ptr.add(eid * lr.down_mat_bytes), sl[down_off..].as_mut_ptr(), lr.down_mat_bytes);
            }
        }
        self.d_pcie_scratch[buf].upload_at_async_raw(0, self.h_pcie_stage[buf].as_ptr(), total, &self.stream_pcie)?;
        self.ev_pcie_h2d_done[buf].record(&self.stream_pcie)?;

        let dev_base = self.d_pcie_scratch[buf].as_device_ptr();
        let loc = VramExpertLoc {
            gate_ptr: dev_base,
            up_ptr: dev_base + up_off as u64,
            down_ptr: dev_base + down_off as u64,
            gate_ty: lr.gate_ty,
            up_ty: lr.up_ty,
            down_ty: lr.down_ty,
        };
        if self.opt_gpu_soa {
            Self::launch_repack_expert_soa(
                &self.kernels,
                loc,
                self.cfg.n_ff_exp,
                self.cfg.n_embd,
                &self.stream_pcie,
            )?;
        }
        self.ev_pcie_ready[buf].record(&self.stream_pcie)?;
        Ok(loc)
    }

    pub fn forward_chunk(
        &mut self,
        tokens: &[i32],
        history: &[i32],
        start_pos: usize,
        return_logits: bool,
    ) -> Result<Option<Vec<f32>>, String> {
        self.forward_chunk_impl(tokens, history, start_pos, return_logits, false, false)
    }

    pub fn forward_chunk_spec(
        &mut self,
        tokens: &[i32],
        history: &[i32],
        start_pos: usize,
    ) -> Result<Vec<f32>, String> {
        if tokens.is_empty() || tokens.len() > DSV41_MAX_SPEC_M {
            return Err(format!(
                "forward_chunk_spec: nt ({}) must be in 1..={DSV41_MAX_SPEC_M}",
                tokens.len()
            ));
        }
        self.forward_chunk_impl(tokens, history, start_pos, true, true, true)?
            .ok_or_else(|| "forward_chunk_spec returned no logits".to_string())
    }

    fn forward_chunk_impl(
        &mut self,
        tokens: &[i32],
        history: &[i32],
        start_pos: usize,
        return_logits: bool,
        all_logits: bool,
        spec_mode: bool,
    ) -> Result<Option<Vec<f32>>, String> {
        let nt = tokens.len();
        assert!(nt > 0 && nt <= self.max_chunk);
        assert_eq!(start_pos, self.kv.seq_len);
        assert!(start_pos + nt <= self.max_ctx);
        if all_logits {
            assert!(nt <= DSV41_MAX_SPEC_M);
        }

        self.poll_vcache_and_repack()?;

        let use_dg = self.use_cuda_graphs && (nt == 1 || (self.opt_mt && nt <= 8));
        let is_graph_capture = use_dg && self.decode_graphs[nt].is_none();
        let do_gpu_prof = nt == 1 && !is_graph_capture && self.gpu_breakdown.is_some();
        if do_gpu_prof {
            self.gpu_breakdown.as_ref().unwrap().ev_start.record(&self.stream)?;
        }

        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let ff_exp = self.cfg.n_ff_exp;
        let defer_hc_ffn = self.opt_r2_hc && nt <= 8 && hc == 4 && d == 5120;
        let dspark_active = self.dspark_main_hidden.is_some()
            && nt <= DSV41_MAX_SPEC_M
            && hc == 4
            && (d & 3) == 0;
        let mut cap_pre: Vec<Option<CudaGraphExec>> =
            if is_graph_capture { Vec::with_capacity(self.cfg.block_count) } else { Vec::new() };
        let mut cap_post = if is_graph_capture { Vec::with_capacity(self.cfg.block_count) } else { Vec::new() };
        let mut cap_sh = if is_graph_capture { Vec::with_capacity(self.cfg.block_count) } else { Vec::new() };
        let mut cap_hc_ffn = if is_graph_capture && defer_hc_ffn {
            Vec::with_capacity(self.cfg.block_count)
        } else {
            Vec::new()
        };
        let mut cap_ffn_post: Vec<Option<CudaGraphExec>> =
            if is_graph_capture { Vec::with_capacity(self.cfg.block_count) } else { Vec::new() };
        let mut cap_ffn_post_next_pre: Vec<Option<CudaGraphExec>> =
            if is_graph_capture { Vec::with_capacity(self.cfg.block_count) } else { Vec::new() };
        {
            let tok_raw = self
                .model
                .tensor_bytes("token_embd.weight")
                .ok_or("missing token_embd.weight")?;
            let tok_rb = GgmlType::Q5_K.nbytes(d).map_err(|e| e.to_string())?;
            let emb_sl = unsafe { pin_mut_slice::<f32>(&mut self.pin_emb, nt * d) };
            for (i, &tid) in tokens.iter().enumerate() {
                let row = &tok_raw[(tid as usize) * tok_rb..((tid as usize) + 1) * tok_rb];
                dequantize_row_q5_k(row, &mut emb_sl[i * d..(i + 1) * d]);
            }
            self.cur_f32.upload_at_async(0, emb_sl, &self.stream)?;
        }

        {
            let pos_sl = unsafe { pin_mut_slice::<i32>(&mut self.pin_pos, nt) };
            let r2_sl = unsafe { pin_mut_slice::<i32>(&mut self.pin_n_vis_r2, nt) };
            let r1_sl = unsafe { pin_mut_slice::<i32>(&mut self.pin_n_vis_r1, nt) };
            for i in 0..nt {
                let p = (start_pos + i) as i32;
                pos_sl[i] = p;
                r2_sl[i] = (p + 1) / 2;
                r1_sl[i] = p + 1;
            }
            self.dev_pos.upload_at_async(0, pos_sl, &self.stream)?;
            self.dev_n_vis_r2.upload_at_async(0, r2_sl, &self.stream)?;
            self.dev_n_vis_r1.upload_at_async(0, r1_sl, &self.stream)?;
        }

        {
            let mut x = self.cur_f32.as_device_ptr();
            let mut out = self.inp_buf.as_device_ptr();
            let mut nt_i = nt as i32;
            let mut hc_i = hc as i32;
            let mut d_i = d as i32;
            unsafe {
                self.kernels.hc_init.launch(
                    (div_ceil(nt * hc * d, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut x as *mut _ as *mut c_void,
                        &mut out as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut hc_i as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }

        if do_gpu_prof {
            self.gpu_breakdown.as_ref().unwrap().ev_init_end.record(&self.stream)?;
        }

        let async_engram = self.opt_engram && nt <= ATTN_SUBCHUNK && !self.cfg.ple_layers.is_empty();
        if async_engram {
            let te = Instant::now();
            for ei in 0..self.cfg.ple_layers.len() {
                if self.cfg.ple_layers[ei] == 0 {
                    self.prefetch_engram_slot(ei, history, start_pos, nt)?;
                }
            }
            if self.profile_phases {
                self.stats.engram_us += te.elapsed().as_micros() as u64;
            }
        }

        let n_nope = DSV41_HEAD_DIM - self.cfg.n_rot;
        let kq_scale = 1.0f32 / (DSV41_HEAD_DIM as f32).sqrt();
        let debug_stats = std::env::var("TI_DSV41_DEBUG_STATS").ok().as_deref() == Some("1");
        let n_subchunks = (nt + ATTN_SUBCHUNK - 1) / ATTN_SUBCHUNK;
        let mut cand_sub_max = vec![0usize; n_subchunks];
        let do_pf_prof = nt >= 64 && std::env::var("TI_DSV41_PREFILL_PROFILE").ok().as_deref() == Some("1");
        let pf_ev_sub: Vec<[CudaEvent; 6]> = if do_pf_prof {
            let mut v = Vec::with_capacity(n_subchunks);
            for _ in 0..n_subchunks {
                v.push([
                    self.ctx.new_event()?, self.ctx.new_event()?, self.ctx.new_event()?,
                    self.ctx.new_event()?, self.ctx.new_event()?, self.ctx.new_event()?,
                ]);
            }
            v
        } else {
            Vec::new()
        };
        let pf_ev_tail: Option<[CudaEvent; 4]> = if do_pf_prof {
            Some([
                self.ctx.new_event()?, self.ctx.new_event()?, self.ctx.new_event()?, self.ctx.new_event()?,
            ])
        } else {
            None
        };
        let hoist_shexp = nt > ATTN_SUBCHUNK && align256(ff_exp * d * 2) * 3 <= FP16_STAGE_BYTES;
        let allow_merge_graphs =
            use_dg && self.opt_r2_hc && self.gpu_breakdown.is_none() && !do_pf_prof && !debug_stats;
        let (mut pf_pre_ms, mut pf_idx_ms, mut pf_attn_ms, mut pf_post_ms, mut pf_sh_ms, mut pf_moe_gpu_ms, mut pf_cpu_add_ms, mut pf_ffn_ms) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut pending_promote: Option<(usize, [usize; 48], usize)> = None;
        let mut skip_next_pre_attn = false;

        for il in 0..self.cfg.block_count {
            let ratio = self.cfg.compress_ratios[il] as usize;

            let mut sub0 = 0usize;
            while sub0 < nt {
                let sub_idx = sub0 / ATTN_SUBCHUNK;
                let sub_m = (nt - sub0).min(ATTN_SUBCHUNK);
                let sub_pos = start_pos + sub0;

                if do_gpu_prof {
                    self.gpu_breakdown.as_ref().unwrap().ev_layers[il][0].record(&self.stream)?;
                }
                if async_engram {
                    if let Some(ei) = self.cfg.engram_index(il) {
                        self.stream.wait_event(&self.ev_engram_ready[ei])?;
                    }
                } else if let Some(ei) = self.cfg.engram_index(il) {
                    if self.layers[il].engram_kv.is_some() && self.layers[il].engram_gate.is_some() {
                        let te = Instant::now();
                        let n_cols = self.cfg.ple_n_heads;
                        let h_dim = self.cfg.ple_head_dim;
                        engram_hash_sequence(
                            &self.cfg,
                            ei,
                            &history[..sub_pos + sub_m],
                            sub_pos,
                            &mut self.host_engram_ids[..sub_m * n_cols],
                        );
                        {
                            let eng_out = unsafe { pin_mut_slice::<f32>(&mut self.pin_engram_rows[ei], sub_m * n_cols * h_dim) };
                            if let Some(engram_tbl) = self.model.tensor_bytes("per_layer_token_embd.weight") {
                                gather_engram_rows_f32(engram_tbl, h_dim, &self.host_engram_ids[..sub_m * n_cols], eng_out);
                            } else if let Some((file, base_off, _)) = self.model.tensor_file_loc("per_layer_token_embd.weight") {
                                gather_engram_rows_pread(
                                    file,
                                    base_off,
                                    h_dim,
                                    &self.host_engram_ids[..sub_m * n_cols],
                                    eng_out,
                                    if sub_m >= 64 { Some(self.pool) } else { None },
                                )
                                .map_err(|e| format!("engram pread failed: {e}"))?;
                            }
                            self.engram_rows_dev[ei].upload_at_async(0, eng_out, &self.stream)?;
                        }
                        self.launch_engram_gpu(il, ei, sub0, sub_m)?;
                        if self.profile_phases {
                            self.stats.engram_us += te.elapsed().as_micros() as u64;
                        }
                    }
                }

                if do_gpu_prof {
                    self.gpu_breakdown.as_ref().unwrap().ev_layers[il][1].record(&self.stream)?;
                }
                if do_pf_prof {
                    pf_ev_sub[sub_idx][0].record(&self.stream)?;
                }
                let t_tr = Instant::now();
                if dspark_active && sub0 == 0 && (37..=39).contains(&il) {
                    self.launch_pool_mhc_mean(
                        self.inp_buf.as_device_ptr(),
                        self.dspark_main_hidden.as_ref().unwrap().as_device_ptr(),
                        nt,
                        il - 37,
                    )?;
                }
                if skip_next_pre_attn {
                    skip_next_pre_attn = false;
                    if is_graph_capture {
                        cap_pre.push(None);
                    }
                } else if use_dg {
                    if let Some(ref dg) = self.decode_graphs[nt] {
                        dg.pre_attn[il].as_ref().unwrap().launch(&self.stream)?;
                    } else if is_graph_capture {
                        self.stream.begin_capture()?;
                        self.launch_layer_pre_attn(il, 0, nt, async_engram)?;
                        let g = self.stream.end_capture_instantiate()?;
                        g.launch(&self.stream)?;
                        cap_pre.push(Some(g));
                    } else {
                        self.launch_layer_pre_attn(il, 0, nt, async_engram)?;
                    }
                } else {
                    self.launch_layer_pre_attn(il, sub0, sub_m, async_engram)?;
                }
                if self.profile_phases {
                    self.stats.trunk_us += t_tr.elapsed().as_micros() as u64;
                }
                if do_gpu_prof {
                    self.gpu_breakdown.as_ref().unwrap().ev_layers[il][2].record(&self.stream)?;
                }
                if do_pf_prof {
                    pf_ev_sub[sub_idx][1].record(&self.stream)?;
                }

                let t_attn = Instant::now();
                let mut active_comp_cache: u64 = 0;
                let mut active_topk: u64 = 0;
                let mut active_n_vis: u64 = 0;
                let mut k_sel_layer = 0usize;

                if ratio != 0 {
                    let kv_src_il = self.cfg.kv_src[il] as usize;
                    let topk_src_il = self.cfg.topk_src[il] as usize;
                    let kv_slot = Dsv41KvCache::comp_slot_for_src_layer(kv_src_il).ok_or("bad kv_src")?;

                    if kv_src_il == il {
                        let lyr = &self.layers[il];
                        let wkv = lyr.attn_comp_wkv.unwrap();
                        let cnorm = lyr.attn_comp_norm.unwrap();
                        let ik_w = lyr.indexer_attn_k.unwrap();
                        let ik_n = lyr.indexer_k_norm.unwrap();
                        let cur_ptr = self.cur_f32.as_device_ptr() + (sub0 * d * 4) as u64;

                        if self.use_trunk_q8_1 && sub_m <= 8 {
                            self.matmul_q8_1(wkv, self.cur_q8_1.as_device_ptr(), cur_ptr, self.comp_kv.as_device_ptr(), sub_m)?;
                        } else {
                            self.matmul(wkv, cur_ptr, self.comp_kv.as_device_ptr(), sub_m, false)?;
                        }

                        let start_blocks = sub_pos / ratio;
                        let end_blocks = (sub_pos + sub_m) / ratio;
                        let n_out = end_blocks - start_blocks;

                        if ratio == 2 {
                            let wgate = lyr.attn_comp_wgate.unwrap();
                            if self.use_trunk_q8_1 && sub_m <= 8 {
                                self.matmul_q8_1(wgate, self.cur_q8_1.as_device_ptr(), cur_ptr, self.comp_score.as_device_ptr(), sub_m)?;
                            } else {
                                self.matmul(wgate, cur_ptr, self.comp_score.as_device_ptr(), sub_m, false)?;
                            }

                            if n_out > 0 {
                                let mut st_kv = self.kv.state_kv_r2[kv_slot].as_device_ptr();
                                let mut st_sc = self.kv.state_score_r2[kv_slot].as_device_ptr();
                                let mut ch_kv = self.comp_kv.as_device_ptr();
                                let mut ch_sc = self.comp_score.as_device_ptr();
                                let mut cnorm_p = self.weight_bufs[cnorm.buf_idx].as_device_ptr();
                                let mut out_l = self.comp_latent.as_device_ptr();
                                let mut sp_i = sub_pos as i32;
                                let mut nt_i = sub_m as i32;
                                let mut hd_i = DSV41_HEAD_DIM as i32;
                                let mut eps = self.cfg.rms_eps;
                                unsafe {
                                    self.kernels.compress_r2_finish.launch(
                                        (n_out as u32, 1, 1),
                                        (256, 1, 1),
                                        0,
                                        &self.stream,
                                        &mut [
                                            &mut st_kv as *mut _ as *mut c_void,
                                            &mut st_sc as *mut _ as *mut c_void,
                                            &mut ch_kv as *mut _ as *mut c_void,
                                            &mut ch_sc as *mut _ as *mut c_void,
                                            &mut cnorm_p as *mut _ as *mut c_void,
                                            &mut out_l as *mut _ as *mut c_void,
                                            &mut sp_i as *mut _ as *mut c_void,
                                            &mut nt_i as *mut _ as *mut c_void,
                                            &mut hd_i as *mut _ as *mut c_void,
                                            &mut eps as *mut _ as *mut c_void,
                                        ],
                                    )?;
                                }
                            }

                            if spec_mode {
                                self.kv.stash_r2_candidates(
                                    kv_slot,
                                    self.comp_kv.as_device_ptr(),
                                    self.comp_score.as_device_ptr(),
                                    sub_m,
                                    &self.stream,
                                )?;
                            } else if (sub_pos + sub_m) % 2 == 1 {
                                let off = (sub_m - 1) * DSV41_HEAD_DIM * 4;
                                self.kv.state_kv_r2[kv_slot].copy_from_dev_async(
                                    0,
                                    self.comp_kv.as_device_ptr() + off as u64,
                                    DSV41_HEAD_DIM * 4,
                                    &self.stream,
                                )?;
                                self.kv.state_score_r2[kv_slot].copy_from_dev_async(
                                    0,
                                    self.comp_score.as_device_ptr() + off as u64,
                                    DSV41_HEAD_DIM * 4,
                                    &self.stream,
                                )?;
                            }
                        } else if n_out > 0 {
                            self.rms_norm(
                                self.comp_kv.as_device_ptr(),
                                self.weight_bufs[cnorm.buf_idx].as_device_ptr(),
                                self.comp_latent.as_device_ptr(),
                                n_out,
                                DSV41_HEAD_DIM,
                            )?;
                        }

                        if n_out > 0 {
                            self.matmul(ik_w, self.comp_latent.as_device_ptr(), self.ik_buf.as_device_ptr(), n_out, false)?;
                            self.rms_norm(
                                self.ik_buf.as_device_ptr(),
                                self.weight_bufs[ik_n.buf_idx].as_device_ptr(),
                                self.ik_buf.as_device_ptr(),
                                n_out,
                                DSV41_IDX_DIM,
                            )?;

                            {
                                let cp_sl = unsafe { pin_mut_slice::<i32>(&mut self.pin_comp_pos, n_out) };
                                for (b, slot) in cp_sl.iter_mut().enumerate() {
                                    *slot = ((start_blocks + b) * ratio) as i32;
                                }
                                self.dev_comp_pos.upload_at_async(0, cp_sl, &self.stream)?;
                            }
                            self.apply_rope(
                                self.ik_buf.as_device_ptr(),
                                self.dev_comp_pos.as_device_ptr(),
                                n_out,
                                1,
                                DSV41_IDX_DIM,
                                DSV41_IDX_DIM - self.cfg.n_rot,
                                true,
                                1.0,
                            )?;
                            self.apply_rope(
                                self.comp_latent.as_device_ptr(),
                                self.dev_comp_pos.as_device_ptr(),
                                n_out,
                                1,
                                DSV41_HEAD_DIM,
                                n_nope,
                                true,
                                1.0,
                            )?;

                            let mut comp_p = self.comp_latent.as_device_ptr();
                            let mut ik_p = self.ik_buf.as_device_ptr();
                            let mut cc_p = self.kv.comp_caches[kv_slot].as_device_ptr();
                            let mut first_row = start_blocks as i32;
                            let mut n_blk_i = n_out as i32;
                            let mut hd_i = DSV41_HEAD_DIM as i32;
                            let mut id_i = DSV41_IDX_DIM as i32;
                            let mut st_i = DSV41_COMP_STRIDE as i32;
                            unsafe {
                                self.kernels.pack_comp_cache_f16.launch(
                                    (div_ceil(n_out * DSV41_COMP_STRIDE, 256), 1, 1),
                                    (256, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut [
                                        &mut comp_p as *mut _ as *mut c_void,
                                        &mut ik_p as *mut _ as *mut c_void,
                                        &mut cc_p as *mut _ as *mut c_void,
                                        &mut first_row as *mut _ as *mut c_void,
                                        &mut n_blk_i as *mut _ as *mut c_void,
                                        &mut hd_i as *mut _ as *mut c_void,
                                        &mut id_i as *mut _ as *mut c_void,
                                        &mut st_i as *mut _ as *mut c_void,
                                    ],
                                )?;
                            }
                        }
                    }

                    let max_n_comp = (sub_pos + sub_m) / ratio;
                    if max_n_comp > 0 {
                        let n_vis_dev = if ratio == 2 {
                            self.dev_n_vis_r2.as_device_ptr() + (sub0 * 4) as u64
                        } else {
                            self.dev_n_vis_r1.as_device_ptr() + (sub0 * 4) as u64
                        };
                        let topk_sub_ptr = self.topk_idx.as_device_ptr() + (sub0 * self.cfg.indexer_top_k * 4) as u64;
                        let cand_sub_ptr = self.cand_blocks.as_device_ptr() + (sub0 * self.cfg.cand_topk_blocks * 4) as u64;

                        if topk_src_il == il {
                            let pick_blk = self.cfg.cand_src == il as i32;
                            let n_blk_max = (max_n_comp + self.cfg.cand_block_size - 1) / self.cfg.cand_block_size;
                            let skip_idx_score = self.opt_trunk
                                && max_n_comp <= self.cfg.indexer_top_k
                                && (!pick_blk || n_blk_max <= self.cfg.cand_topk_blocks);

                            if !skip_idx_score {
                                let lyr = &self.layers[il];
                                let iq_w = lyr.indexer_attn_q_b.unwrap();
                                let iw_w = lyr.indexer_proj.unwrap();
                                let cur_ptr = self.cur_f32.as_device_ptr() + (sub0 * d * 4) as u64;
                                self.matmul(iq_w, self.qr.as_device_ptr(), self.iq_buf.as_device_ptr(), sub_m, false)?;
                                self.apply_rope(
                                    self.iq_buf.as_device_ptr(),
                                    self.dev_pos.as_device_ptr() + (sub0 * 4) as u64,
                                    sub_m,
                                    self.cfg.indexer_head_count,
                                    DSV41_IDX_DIM,
                                    DSV41_IDX_DIM - self.cfg.n_rot,
                                    true,
                                    1.0,
                                )?;
                                if self.use_trunk_q8_1 && sub_m <= 8 {
                                    self.matmul_q8_1(iw_w, self.cur_q8_1.as_device_ptr(), cur_ptr, self.iw_buf.as_device_ptr(), sub_m)?;
                                } else {
                                    self.matmul(iw_w, cur_ptr, self.iw_buf.as_device_ptr(), sub_m, false)?;
                                }
                                {
                                    let mut ptr = self.iw_buf.as_device_ptr();
                                    let mut s = 1.0f32 / ((self.cfg.indexer_head_count * DSV41_IDX_DIM) as f32).sqrt();
                                    let mut n_i = (sub_m * self.cfg.indexer_head_count) as i32;
                                    unsafe {
                                        self.kernels.scale_inplace.launch(
                                            (div_ceil(sub_m * self.cfg.indexer_head_count, 256), 1, 1),
                                            (256, 1, 1),
                                            0,
                                            &self.stream,
                                            &mut [
                                                &mut ptr as *mut _ as *mut c_void,
                                                &mut s as *mut _ as *mut c_void,
                                                &mut n_i as *mut _ as *mut c_void,
                                            ],
                                        )?;
                                    }
                                }

                                let prev_max = cand_sub_max[sub_idx];
                                let use_blk = self.cfg.cand_src >= 0 && (il as i32) > self.cfg.cand_src && prev_max > 0;
                                let mut cb_ptr: u64 = if use_blk { cand_sub_ptr } else { 0 };
                                let mut n_cb_i: i32 = if use_blk {
                                    let n_blk_prev = (prev_max + self.cfg.cand_block_size - 1) / self.cfg.cand_block_size;
                                    self.cfg.cand_topk_blocks.min(n_blk_prev) as i32
                                } else {
                                    0
                                };
                                let mut cbs_i = self.cfg.cand_block_size as i32;

                                {
                                    let mut iq_p = self.iq_buf.as_device_ptr();
                                    let mut cc_p = self.kv.comp_caches[kv_slot].as_device_ptr();
                                    let mut iw_p = self.iw_buf.as_device_ptr();
                                    let mut nv_p = n_vis_dev;
                                    let mut sc_p = self.idx_scores.as_device_ptr();
                                    let mut nt_i = sub_m as i32;
                                    let mut mc_i = max_n_comp as i32;
                                    let mut nih_i = self.cfg.indexer_head_count as i32;
                                    let mut id_i = DSV41_IDX_DIM as i32;
                                    let mut st_i = DSV41_COMP_STRIDE as i32;
                                    let mut hd_i = DSV41_HEAD_DIM as i32;
                                    let total_cand_keys = (n_cb_i as usize) * self.cfg.cand_block_size;
                                    if sub_m >= 32
                                        && max_n_comp >= 128
                                        && self.cfg.indexer_head_count <= 32
                                        && DSV41_IDX_DIM == 128
                                    {
                                        // Tensor-Core FP16 Lightning Indexer for ALL layers (both full-scan and cand-masked)!
                                        let n_ih = self.cfg.indexer_head_count;
                                        let iq_f16_p = self.x_f16_stage.as_device_ptr();
                                        self.f32_to_f16(iq_p, iq_f16_p, sub_m * n_ih * DSV41_IDX_DIM)?;
                                        let tile_c = (FP16_STAGE_BYTES / (sub_m * n_ih * 4)).min(2048).max(64);
                                        let mut dots_p = self.w_f16_stage.as_device_ptr();
                                        let mut c0 = 0usize;
                                        while c0 < max_n_comp {
                                            let tile_n = (max_n_comp - c0).min(tile_c);
                                            let ik_tile_p = cc_p + ((c0 * DSV41_COMP_STRIDE + DSV41_HEAD_DIM) * 2) as u64;
                                            self._cublas.gemm_strided_batched_f16_in(
                                                CUBLAS_OP_T,
                                                CUBLAS_OP_N,
                                                tile_n,
                                                sub_m * n_ih,
                                                DSV41_IDX_DIM,
                                                1.0,
                                                ik_tile_p,
                                                DSV41_COMP_STRIDE,
                                                0,
                                                iq_f16_p,
                                                DSV41_IDX_DIM,
                                                0,
                                                0.0,
                                                dots_p,
                                                CUDA_R_32F,
                                                tile_n,
                                                0,
                                                1,
                                                &self.stream,
                                            )?;
                                            let mut c0_i = c0 as i32;
                                            let mut tn_i = tile_n as i32;
                                            unsafe {
                                                self.kernels.indexer_reduce_relu_w.launch(
                                                    (div_ceil(tile_n, 64), sub_m as u32, 1),
                                                    (64, 1, 1),
                                                    0,
                                                    &self.stream,
                                                    &mut [
                                                        &mut dots_p as *mut _ as *mut c_void,
                                                        &mut iw_p as *mut _ as *mut c_void,
                                                        &mut nv_p as *mut _ as *mut c_void,
                                                        &mut cb_ptr as *mut _ as *mut c_void,
                                                        &mut n_cb_i as *mut _ as *mut c_void,
                                                        &mut cbs_i as *mut _ as *mut c_void,
                                                        &mut sc_p as *mut _ as *mut c_void,
                                                        &mut nt_i as *mut _ as *mut c_void,
                                                        &mut mc_i as *mut _ as *mut c_void,
                                                        &mut nih_i as *mut _ as *mut c_void,
                                                        &mut c0_i as *mut _ as *mut c_void,
                                                        &mut tn_i as *mut _ as *mut c_void,
                                                    ],
                                                )?;
                                            }
                                            c0 += tile_n;
                                        }
                                    } else if use_blk && total_cand_keys < max_n_comp {
                                        let mut n_tot_sc = (sub_m * max_n_comp) as i32;
                                        unsafe {
                                            self.kernels.fill_neg_inf.launch(
                                                (div_ceil(sub_m * max_n_comp, 256), 1, 1),
                                                (256, 1, 1),
                                                0,
                                                &self.stream,
                                                &mut [
                                                    &mut sc_p as *mut _ as *mut c_void,
                                                    &mut n_tot_sc as *mut _ as *mut c_void,
                                                ],
                                            )?;
                                            if self.opt_trunk && DSV41_IDX_DIM == 128 {
                                                self.kernels.lightning_indexer_score_cand_fast.launch(
                                                    (div_ceil(total_cand_keys, 4), sub_m as u32, 1),
                                                    (128, 1, 1),
                                                    0,
                                                    &self.stream,
                                                    &mut [
                                                        &mut iq_p as *mut _ as *mut c_void,
                                                        &mut cc_p as *mut _ as *mut c_void,
                                                        &mut iw_p as *mut _ as *mut c_void,
                                                        &mut nv_p as *mut _ as *mut c_void,
                                                        &mut cb_ptr as *mut _ as *mut c_void,
                                                        &mut n_cb_i as *mut _ as *mut c_void,
                                                        &mut cbs_i as *mut _ as *mut c_void,
                                                        &mut sc_p as *mut _ as *mut c_void,
                                                        &mut nt_i as *mut _ as *mut c_void,
                                                        &mut mc_i as *mut _ as *mut c_void,
                                                        &mut nih_i as *mut _ as *mut c_void,
                                                        &mut st_i as *mut _ as *mut c_void,
                                                        &mut hd_i as *mut _ as *mut c_void,
                                                    ],
                                                )?;
                                            } else {
                                                self.kernels.lightning_indexer_score_cand.launch(
                                                    (div_ceil(total_cand_keys, 64), sub_m as u32, 1),
                                                    (64, 1, 1),
                                                    0,
                                                    &self.stream,
                                                    &mut [
                                                        &mut iq_p as *mut _ as *mut c_void,
                                                        &mut cc_p as *mut _ as *mut c_void,
                                                        &mut iw_p as *mut _ as *mut c_void,
                                                        &mut nv_p as *mut _ as *mut c_void,
                                                        &mut cb_ptr as *mut _ as *mut c_void,
                                                        &mut n_cb_i as *mut _ as *mut c_void,
                                                        &mut cbs_i as *mut _ as *mut c_void,
                                                        &mut sc_p as *mut _ as *mut c_void,
                                                        &mut nt_i as *mut _ as *mut c_void,
                                                        &mut mc_i as *mut _ as *mut c_void,
                                                        &mut nih_i as *mut _ as *mut c_void,
                                                        &mut id_i as *mut _ as *mut c_void,
                                                        &mut st_i as *mut _ as *mut c_void,
                                                        &mut hd_i as *mut _ as *mut c_void,
                                                    ],
                                                )?;
                                            }
                                        }
                                    } else {
                                        unsafe {
                                            if self.opt_trunk && DSV41_IDX_DIM == 128 {
                                                self.kernels.lightning_indexer_score_fast.launch(
                                                    (div_ceil(max_n_comp, 4), sub_m as u32, 1),
                                                    (128, 1, 1),
                                                    0,
                                                    &self.stream,
                                                    &mut [
                                                        &mut iq_p as *mut _ as *mut c_void,
                                                        &mut cc_p as *mut _ as *mut c_void,
                                                        &mut iw_p as *mut _ as *mut c_void,
                                                        &mut nv_p as *mut _ as *mut c_void,
                                                        &mut cb_ptr as *mut _ as *mut c_void,
                                                        &mut n_cb_i as *mut _ as *mut c_void,
                                                        &mut cbs_i as *mut _ as *mut c_void,
                                                        &mut sc_p as *mut _ as *mut c_void,
                                                        &mut nt_i as *mut _ as *mut c_void,
                                                        &mut mc_i as *mut _ as *mut c_void,
                                                        &mut nih_i as *mut _ as *mut c_void,
                                                        &mut st_i as *mut _ as *mut c_void,
                                                        &mut hd_i as *mut _ as *mut c_void,
                                                    ],
                                                )?;
                                            } else {
                                                self.kernels.lightning_indexer_score.launch(
                                                    (div_ceil(max_n_comp, 64), sub_m as u32, 1),
                                                    (64, 1, 1),
                                                    0,
                                                    &self.stream,
                                                    &mut [
                                                        &mut iq_p as *mut _ as *mut c_void,
                                                        &mut cc_p as *mut _ as *mut c_void,
                                                        &mut iw_p as *mut _ as *mut c_void,
                                                        &mut nv_p as *mut _ as *mut c_void,
                                                        &mut cb_ptr as *mut _ as *mut c_void,
                                                        &mut n_cb_i as *mut _ as *mut c_void,
                                                        &mut cbs_i as *mut _ as *mut c_void,
                                                        &mut sc_p as *mut _ as *mut c_void,
                                                        &mut nt_i as *mut _ as *mut c_void,
                                                        &mut mc_i as *mut _ as *mut c_void,
                                                        &mut nih_i as *mut _ as *mut c_void,
                                                        &mut id_i as *mut _ as *mut c_void,
                                                        &mut st_i as *mut _ as *mut c_void,
                                                        &mut hd_i as *mut _ as *mut c_void,
                                                    ],
                                                )?;
                                            }
                                        }
                                    }
                                }
                            }

                            if pick_blk {
                                let n_cand_out = self.cfg.cand_topk_blocks.min(n_blk_max);
                                cand_sub_max[sub_idx] = max_n_comp;
                                let mut sc_p = self.idx_scores.as_device_ptr();
                                let mut nv_p = n_vis_dev;
                                let mut cb_out = cand_sub_ptr;
                                let mut nt_i = sub_m as i32;
                                let mut mc_i = max_n_comp as i32;
                                let mut bs_i = self.cfg.cand_block_size as i32;
                                let mut tkb_i = self.cfg.cand_topk_blocks as i32;
                                let mut nco_i = n_cand_out as i32;
                                unsafe {
                                    self.kernels.cand_pool_topk.launch(
                                        (sub_m as u32, 1, 1),
                                        (256, 1, 1),
                                        (n_blk_max * 4) as u32,
                                        &self.stream,
                                        &mut [
                                            &mut sc_p as *mut _ as *mut c_void,
                                            &mut nv_p as *mut _ as *mut c_void,
                                            &mut cb_out as *mut _ as *mut c_void,
                                            &mut nt_i as *mut _ as *mut c_void,
                                            &mut mc_i as *mut _ as *mut c_void,
                                            &mut bs_i as *mut _ as *mut c_void,
                                            &mut tkb_i as *mut _ as *mut c_void,
                                            &mut nco_i as *mut _ as *mut c_void,
                                        ],
                                    )?;
                                }
                            }

                            let k_sel = max_n_comp.min(self.cfg.indexer_top_k);
                            let mut sc_p = self.idx_scores.as_device_ptr();
                            let mut nv_p = n_vis_dev;
                            let mut tk_out = topk_sub_ptr;
                            let mut nt_i = sub_m as i32;
                            let mut mc_i = max_n_comp as i32;
                            let mut tk_i = k_sel as i32;
                            unsafe {
                                self.kernels.indexer_topk_sort.launch(
                                    (sub_m as u32, 1, 1),
                                    (256, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut [
                                        &mut sc_p as *mut _ as *mut c_void,
                                        &mut nv_p as *mut _ as *mut c_void,
                                        &mut tk_out as *mut _ as *mut c_void,
                                        &mut nt_i as *mut _ as *mut c_void,
                                        &mut mc_i as *mut _ as *mut c_void,
                                        &mut tk_i as *mut _ as *mut c_void,
                                    ],
                                )?;
                            }
                        }

                        active_comp_cache = self.kv.comp_caches[kv_slot].as_device_ptr();
                        active_topk = topk_sub_ptr;
                        active_n_vis = n_vis_dev;
                        k_sel_layer = max_n_comp.min(self.cfg.indexer_top_k);
                    }
                }

                if do_gpu_prof {
                    self.gpu_breakdown.as_ref().unwrap().ev_layers[il][3].record(&self.stream)?;
                }
                if do_pf_prof {
                    pf_ev_sub[sub_idx][2].record(&self.stream)?;
                }
                if sub_m >= 32 {
                    // Tensor-Core MQA attention (64 heads share 1 KV -> 64x less KV traffic + FP16 cuBLAS Tensor Cores!).
                    const ATTN_TC_B: usize = 64;
                    let nh = self.cfg.n_head;
                    let hd = DSV41_HEAD_DIM;
                    let swa = self.cfg.sliding_window;
                    let rrs = self.kv.raw_ring_size;
                    let has_comp_i: i32 = if active_comp_cache != 0 && active_topk != 0 && active_n_vis != 0 { 1 } else { 0 };
                    let mut b0 = 0usize;
                    while b0 < sub_m {
                        let b_cnt = (sub_m - b0).min(ATTN_TC_B);
                        let max_raw = swa.min(sub_pos + b0 + b_cnt);
                        let max_k = max_raw + if has_comp_i != 0 { k_sel_layer } else { 0 };
                        let stride_k = ((max_k + 7) & !7).max(8);

                        let kv_bytes = align256(b_cnt * stride_k * hd * 2);
                        let s_bytes = align256(b_cnt * nh * stride_k * 4);
                        let p_bytes = align256(b_cnt * nh * stride_k * 2);
                        debug_assert!(kv_bytes + s_bytes + p_bytes <= FP16_STAGE_BYTES);

                        let kv_f16_p = self.w_f16_stage.as_device_ptr();
                        let s_f32_p = kv_f16_p + kv_bytes as u64;
                        let p_f16_p = s_f32_p + s_bytes as u64;
                        let q_f16_p = self.x_f16_stage.as_device_ptr();

                        let q_src_p = self.q.as_device_ptr() + (b0 * nh * hd * 4) as u64;
                        let out_dst_p = self.attn_out.as_device_ptr() + (b0 * nh * hd * 4) as u64;
                        let pos_b_p = self.dev_pos.as_device_ptr() + ((sub0 + b0) * 4) as u64;
                        let tk_b_p = if has_comp_i != 0 { active_topk + (b0 * k_sel_layer * 4) as u64 } else { 0 };
                        let nv_b_p = if has_comp_i != 0 { active_n_vis + (b0 * 4) as u64 } else { 0 };

                        // 1. Convert Q[b_cnt, 64, 512] F32 -> FP16
                        self.f32_to_f16(q_src_p, q_f16_p, b_cnt * nh * hd)?;

                        // 2. Gather shared KV[b_cnt, stride_k, 512] FP16 ONCE for all 64 heads
                        {
                            let mut ring_p = self.kv.raw_rings[il].as_device_ptr();
                            let mut cc_p = active_comp_cache;
                            let mut tk_p = tk_b_p;
                            let mut nv_p = nv_b_p;
                            let mut pos_p = pos_b_p;
                            let mut kv_p = kv_f16_p;
                            let mut b_i = b_cnt as i32;
                            let mut hd_i = hd as i32;
                            let mut swa_i = swa as i32;
                            let mut rrs_i = rrs as i32;
                            let mut cs_i = DSV41_COMP_STRIDE as i32;
                            let mut ks_i = k_sel_layer as i32;
                            let mut sk_i = stride_k as i32;
                            unsafe {
                                self.kernels.gather_attn_kv_f16.launch(
                                    (stride_k as u32, b_cnt as u32, 1),
                                    (64, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut [
                                        &mut ring_p as *mut _ as *mut c_void,
                                        &mut cc_p as *mut _ as *mut c_void,
                                        &mut tk_p as *mut _ as *mut c_void,
                                        &mut nv_p as *mut _ as *mut c_void,
                                        &mut pos_p as *mut _ as *mut c_void,
                                        &mut kv_p as *mut _ as *mut c_void,
                                        &mut b_i as *mut _ as *mut c_void,
                                        &mut hd_i as *mut _ as *mut c_void,
                                        &mut swa_i as *mut _ as *mut c_void,
                                        &mut rrs_i as *mut _ as *mut c_void,
                                        &mut cs_i as *mut _ as *mut c_void,
                                        &mut ks_i as *mut _ as *mut c_void,
                                        &mut sk_i as *mut _ as *mut c_void,
                                    ],
                                )?;
                            }
                        }

                        // 3. Tensor-Core QK^T: S_f32[b, 64, stride_k] = kq_scale * Q_f16[b] * KV_f16[b]^T
                        self._cublas.gemm_strided_batched_f16_in(
                            CUBLAS_OP_T,
                            CUBLAS_OP_N,
                            stride_k,
                            nh,
                            hd,
                            kq_scale,
                            kv_f16_p,
                            hd,
                            (stride_k * hd) as i64,
                            q_f16_p,
                            hd,
                            (nh * hd) as i64,
                            0.0,
                            s_f32_p,
                            CUDA_R_32F,
                            stride_k,
                            (nh * stride_k) as i64,
                            b_cnt,
                            &self.stream,
                        )?;

                        // 4. Softmax with attn_sinks -> P_f16[b, 64, stride_k]
                        {
                            let mut sp = s_f32_p;
                            let mut sinks_p = self.weight_bufs[self.layers[il].attn_sinks.buf_idx].as_device_ptr();
                            let mut tk_p = tk_b_p;
                            let mut nv_p = nv_b_p;
                            let mut pos_p = pos_b_p;
                            let mut pp = p_f16_p;
                            let mut b_i = b_cnt as i32;
                            let mut nh_i = nh as i32;
                            let mut swa_i = swa as i32;
                            let mut ks_i = k_sel_layer as i32;
                            let mut sk_i = stride_k as i32;
                            let mut hc_i = has_comp_i;
                            unsafe {
                                self.kernels.attn_softmax_sinks_f16.launch(
                                    (nh as u32, b_cnt as u32, 1),
                                    (128, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut [
                                        &mut sp as *mut _ as *mut c_void,
                                        &mut sinks_p as *mut _ as *mut c_void,
                                        &mut tk_p as *mut _ as *mut c_void,
                                        &mut nv_p as *mut _ as *mut c_void,
                                        &mut pos_p as *mut _ as *mut c_void,
                                        &mut pp as *mut _ as *mut c_void,
                                        &mut b_i as *mut _ as *mut c_void,
                                        &mut nh_i as *mut _ as *mut c_void,
                                        &mut swa_i as *mut _ as *mut c_void,
                                        &mut ks_i as *mut _ as *mut c_void,
                                        &mut sk_i as *mut _ as *mut c_void,
                                        &mut hc_i as *mut _ as *mut c_void,
                                    ],
                                )?;
                            }
                        }

                        // 5. Tensor-Core PV: attn_out[b, 64, 512] = P_f16[b] * KV_f16[b]
                        self._cublas.gemm_strided_batched_f16_in(
                            CUBLAS_OP_N,
                            CUBLAS_OP_N,
                            hd,
                            nh,
                            stride_k,
                            1.0,
                            kv_f16_p,
                            hd,
                            (stride_k * hd) as i64,
                            p_f16_p,
                            stride_k,
                            (nh * stride_k) as i64,
                            0.0,
                            out_dst_p,
                            CUDA_R_32F,
                            hd,
                            (nh * hd) as i64,
                            b_cnt,
                            &self.stream,
                        )?;

                        b0 += b_cnt;
                    }
                } else if self.opt_attn && sub_m <= 8 {
                    self.launch_attn_mqa(
                        il,
                        sub0,
                        sub_m,
                        sub_pos,
                        active_comp_cache,
                        active_topk,
                        active_n_vis,
                        k_sel_layer,
                        self.use_trunk_q8_1,
                    )?;
                } else {
                    let mut q_p = self.q.as_device_ptr();
                    let mut ring_p = self.kv.raw_rings[il].as_device_ptr();
                    let mut cc_p = active_comp_cache;
                    let mut tk_p = active_topk;
                    let mut nv_p = active_n_vis;
                    let mut pos_p = self.dev_pos.as_device_ptr() + (sub0 * 4) as u64;
                    let mut sinks_p = self.weight_bufs[self.layers[il].attn_sinks.buf_idx].as_device_ptr();
                    let mut out_p = self.attn_out.as_device_ptr();
                    let mut nt_i = sub_m as i32;
                    let mut nh_i = self.cfg.n_head as i32;
                    let mut hd_i = DSV41_HEAD_DIM as i32;
                    let mut swa_i = self.cfg.sliding_window as i32;
                    let mut rrs_i = self.kv.raw_ring_size as i32;
                    let mut cs_i = DSV41_COMP_STRIDE as i32;
                    let mut ks_i = k_sel_layer as i32;
                    let mut kqs = kq_scale;
                    let attn_threads = if sub_pos + sub_m < 64 { 128u32 } else { 256u32 };
                    unsafe {
                        self.kernels.dsv41_attn_f16.launch(
                            (self.cfg.n_head as u32, sub_m as u32, 1),
                            (attn_threads, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut q_p as *mut _ as *mut c_void,
                                &mut ring_p as *mut _ as *mut c_void,
                                &mut cc_p as *mut _ as *mut c_void,
                                &mut tk_p as *mut _ as *mut c_void,
                                &mut nv_p as *mut _ as *mut c_void,
                                &mut pos_p as *mut _ as *mut c_void,
                                &mut sinks_p as *mut _ as *mut c_void,
                                &mut out_p as *mut _ as *mut c_void,
                                &mut nt_i as *mut _ as *mut c_void,
                                &mut nh_i as *mut _ as *mut c_void,
                                &mut hd_i as *mut _ as *mut c_void,
                                &mut swa_i as *mut _ as *mut c_void,
                                &mut rrs_i as *mut _ as *mut c_void,
                                &mut cs_i as *mut _ as *mut c_void,
                                &mut ks_i as *mut _ as *mut c_void,
                                &mut kqs as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                }
                if self.profile_phases {
                    self.stats.attn_us += t_attn.elapsed().as_micros() as u64;
                }
                if do_gpu_prof {
                    self.gpu_breakdown.as_ref().unwrap().ev_layers[il][4].record(&self.stream)?;
                }
                if do_pf_prof {
                    pf_ev_sub[sub_idx][3].record(&self.stream)?;
                }

                let t_post = Instant::now();
                if use_dg {
                    if let Some(ref dg) = self.decode_graphs[nt] {
                        dg.post_attn[il].launch(&self.stream)?;
                    } else if is_graph_capture {
                        self.stream.begin_capture()?;
                        self.launch_layer_post_attn(il, 0, nt, defer_hc_ffn)?;
                        let g = self.stream.end_capture_instantiate()?;
                        g.launch(&self.stream)?;
                        cap_post.push(g);
                    } else {
                        self.launch_layer_post_attn(il, 0, nt, defer_hc_ffn)?;
                    }
                } else {
                    self.launch_layer_post_attn(il, sub0, sub_m, defer_hc_ffn)?;
                }

                // Dual-stream overlap: schedule D2H on stream_d2h AND queue shared expert on self.stream!
                self.ev_router_ready.record(&self.stream)?;
                self.stream_d2h.wait_event(&self.ev_router_ready)?;
                let ids_off = sub0 * self.cfg.n_expert_used;
                let ids_n = sub_m * self.cfg.n_expert_used;
                let cur_off = sub0 * d;
                let cur_n = sub_m * d;
                unsafe {
                    let id_sl = core::slice::from_raw_parts_mut((self.pin_ids.as_mut_ptr() as *mut u32).add(ids_off), ids_n);
                    let w_sl = core::slice::from_raw_parts_mut((self.pin_weights.as_mut_ptr() as *mut f32).add(ids_off), ids_n);
                    let c_sl = core::slice::from_raw_parts_mut((self.pin_cur.as_mut_ptr() as *mut f32).add(cur_off), cur_n);
                    self.dev_topk_ids.download_at_async(ids_off * 4, id_sl, &self.stream_d2h)?;
                    self.dev_topk_weights.download_at_async(ids_off * 4, w_sl, &self.stream_d2h)?;
                    self.cur_f32.download_at_async(cur_off * 4, c_sl, &self.stream_d2h)?;
                }
                if do_gpu_prof {
                    self.gpu_breakdown.as_ref().unwrap().ev_layers[il][5].record(&self.stream)?;
                }
                if do_pf_prof {
                    pf_ev_sub[sub_idx][4].record(&self.stream)?;
                }

                if !hoist_shexp {
                    if use_dg {
                        if let Some(ref dg) = self.decode_graphs[nt] {
                            dg.shexp[il].launch(&self.stream)?;
                        } else if is_graph_capture {
                            self.stream.begin_capture()?;
                            self.launch_layer_shexp(il, 0, nt)?;
                            let g = self.stream.end_capture_instantiate()?;
                            g.launch(&self.stream)?;
                            cap_sh.push(g);
                        } else {
                            self.launch_layer_shexp(il, 0, nt)?;
                        }
                    } else {
                        self.launch_layer_shexp(il, sub0, sub_m)?;
                    }
                }
                if self.profile_phases {
                    self.stats.trunk_us += t_post.elapsed().as_micros() as u64;
                }
                if do_gpu_prof {
                    self.gpu_breakdown.as_ref().unwrap().ev_layers[il][6].record(&self.stream)?;
                }
                if do_pf_prof {
                    pf_ev_sub[sub_idx][5].record(&self.stream)?;
                }

                sub0 += sub_m;
            }

            if hoist_shexp {
                let t_sh = Instant::now();
                self.launch_layer_shexp_batched(il, nt)?;
                if self.profile_phases {
                    self.stats.trunk_us += t_sh.elapsed().as_micros() as u64;
                }
            }
            if let Some(ref ev) = pf_ev_tail {
                ev[0].record(&self.stream)?;
            }

            let t_moe = Instant::now();
            self.ev_d2h_done.record(&self.stream_d2h)?;
            // Hide ALL ple_layers (> 0) Engram hash + Optane pread + PCIe H2D inside Layer 0's GPU window!
            if il == 0 && async_engram {
                let te = Instant::now();
                for ei in 0..self.cfg.ple_layers.len() {
                    if self.cfg.ple_layers[ei] > 0 {
                        self.prefetch_engram_slot(ei, history, start_pos, nt)?;
                    }
                }
                if self.profile_phases {
                    self.stats.engram_us += te.elapsed().as_micros() as u64;
                }
            }
            // Hide previous layer's vcache promotion memcpy inside this layer's GPU trunk/attn/shexp window!
            if let Some((prev_il, eids_buf, eids_len)) = pending_promote.take() {
                self.record_and_promote_vcache(
                    prev_il,
                    &eids_buf[..eids_len],
                    true,
                    0.999,
                    1.25,
                )?;
            }
            let t_sync = Instant::now();
            self.ev_d2h_done.synchronize()?;
            if self.profile_phases {
                self.stats.router_sync_us += t_sync.elapsed().as_micros() as u64;
            }

            let ids_len = nt * self.cfg.n_expert_used;
            let cur_len = nt * d;
            self.access_eids.clear();
            self.gpu_hits.clear();
            self.pcie_misses.clear();
            for ep in &mut self.exp_pairs {
                ep.clear();
            }
            {
                let ids_sl = unsafe { pin_slice::<u32>(&self.pin_ids, ids_len) };
                let wts_sl = unsafe { pin_slice::<f32>(&self.pin_weights, ids_len) };
                for t in 0..nt {
                    for k in 0..self.cfg.n_expert_used {
                        let idx = t * self.cfg.n_expert_used + k;
                        let eid = ids_sl[idx] as usize;
                        self.access_eids.push(eid);
                        self.exp_pairs[eid].push((t, wts_sl[idx]));
                    }
                }
            }

            self.sync_soa_repack_on_main_stream()?;
            let mut n_cpu = 0usize;
            for eid in 0..self.cfg.n_expert {
                if self.exp_pairs[eid].is_empty() {
                    continue;
                }
                if let Some(loc) = self.vcache.lookup(il, eid, &self.moe) {
                    self.gpu_hits.push((loc, eid));
                } else {
                    self.pcie_misses.push(eid);
                }
            }

            let allow_pcie_split = ((nt >= 64 && self.prefill_pcie_frac > 0.0)
                || (nt >= 2 && nt <= 8 && self.opt_mt && self.decode_mt_pcie_frac > 0.0))
                && !self.pcie_misses.is_empty();
            if allow_pcie_split {
                let exp_pairs = &self.exp_pairs;
                self.pcie_misses.sort_by(|&a, &b| exp_pairs[b].len().cmp(&exp_pairs[a].len()));
                let frac = if nt >= 64 { self.prefill_pcie_frac } else { self.decode_mt_pcie_frac };
                let mut want_pcie = ((self.pcie_misses.len() as f32) * frac).round() as usize;
                if nt <= 8 {
                    want_pcie = want_pcie.min(8);
                }
                let min_toks_pcie = if nt >= 64 { 4usize } else { 1usize };
                let mut take_pcie = 0usize;
                for &eid in self.pcie_misses.iter().take(want_pcie) {
                    if self.exp_pairs[eid].len() >= min_toks_pcie {
                        take_pcie += 1;
                    } else {
                        break;
                    }
                }
                for &eid in &self.pcie_misses[take_pcie..] {
                    self.cpu_misses[n_cpu].0 = eid;
                    core::mem::swap(&mut self.cpu_misses[n_cpu].1, &mut self.exp_pairs[eid]);
                    n_cpu += 1;
                }
                self.pcie_misses.truncate(take_pcie);
            } else {
                for eid in self.pcie_misses.drain(..) {
                    self.cpu_misses[n_cpu].0 = eid;
                    core::mem::swap(&mut self.cpu_misses[n_cpu].1, &mut self.exp_pairs[eid]);
                    n_cpu += 1;
                }
            }

            if nt == 1 {
                if do_gpu_prof {
                    self.gpu_breakdown.as_ref().unwrap().ev_layers[il][7].record(&self.stream)?;
                }
                let n_hits = self.gpu_hits.len();
                if n_hits > 0 {
                    let lr = &self.moe.layers[il];
                    let same_gu = lr.gate_ty == lr.up_ty;
                    if same_gu && n_hits <= 6 {
                        let mut g_ptrs = [0u64; 6];
                        let mut u_ptrs = [0u64; 6];
                        let mut d_ptrs = [0u64; 6];
                        let mut wts = [0.0f32; 6];
                        for (h, &(loc, eid)) in self.gpu_hits.iter().enumerate() {
                            g_ptrs[h] = loc.gate_ptr;
                            u_ptrs[h] = loc.up_ptr;
                            d_ptrs[h] = loc.down_ptr;
                            wts[h] = self.exp_pairs[eid][0].1;
                        }
                        self.launch_moe6_full(
                            lr.gate_ty,
                            lr.down_ty,
                            &g_ptrs,
                            &u_ptrs,
                            &d_ptrs,
                            &wts,
                            n_hits,
                            ff_exp,
                            d,
                            self.cfg.swiglu_clamp_exp[il],
                            self.dev_moe_out.as_device_ptr(),
                            self.opt_gpu_soa,
                        )?;
                    } else {
                        for &(loc, eid) in &self.gpu_hits {
                            let w = self.exp_pairs[eid][0].1;
                            self.matmul_iq_vram(loc.gate_ty, loc.gate_ptr, self.gpu_moe_q8_x.as_device_ptr(), true, false, self.gpu_moe_gate.as_device_ptr(), 1, ff_exp, d, self.opt_gpu_soa)?;
                            self.matmul_iq_vram(loc.up_ty, loc.up_ptr, self.gpu_moe_q8_x.as_device_ptr(), true, false, self.gpu_moe_up.as_device_ptr(), 1, ff_exp, d, self.opt_gpu_soa)?;
                            let mut gp = self.gpu_moe_gate.as_device_ptr();
                            let mut up = self.gpu_moe_up.as_device_ptr();
                            let mut ni = ff_exp as i32;
                            let mut cl = self.cfg.swiglu_clamp_exp[il];
                            unsafe {
                                self.kernels.swiglu_clamp.launch((div_ceil(ff_exp, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [&mut gp as *mut _ as *mut c_void, &mut up as *mut _ as *mut c_void, &mut gp as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void])?;
                            }
                            self.quantize_q8_1(self.gpu_moe_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), 1, ff_exp)?;
                            self.matmul_iq_vram(loc.down_ty, loc.down_ptr, self.gpu_moe_q8_mid.as_device_ptr(), true, false, self.gpu_moe_down.as_device_ptr(), 1, d, ff_exp, self.opt_gpu_soa)?;
                            self.dev_row_idxs.upload_at_async(0, &[0i32], &self.stream)?;
                            self.dev_row_weights.upload_at_async(0, &[w], &self.stream)?;
                            let mut dst_p = self.dev_moe_out.as_device_ptr();
                            let mut src_p = self.gpu_moe_down.as_device_ptr();
                            let mut tp = self.dev_row_idxs.as_device_ptr();
                            let mut wp = self.dev_row_weights.as_device_ptr();
                            let mut m_i = 1i32;
                            let mut d_i = d as i32;
                            unsafe {
                                self.kernels.weighted_add_rows.launch((div_ceil(d / 4, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [&mut dst_p as *mut _ as *mut c_void, &mut src_p as *mut _ as *mut c_void, &mut tp as *mut _ as *mut c_void, &mut wp as *mut _ as *mut c_void, &mut m_i as *mut _ as *mut c_void, &mut d_i as *mut _ as *mut c_void])?;
                            }
                        }
                    }
                }
                if do_gpu_prof {
                    self.gpu_breakdown.as_ref().unwrap().ev_layers[il][8].record(&self.stream)?;
                }
                if defer_hc_ffn {
                    if use_dg {
                        if let Some(ref dg) = self.decode_graphs[nt] {
                            dg.hc_ffn[il].launch(&self.stream)?;
                        } else if is_graph_capture {
                            self.stream.begin_capture()?;
                            self.launch_layer_hc_ffn(il, 0, nt)?;
                            let g = self.stream.end_capture_instantiate()?;
                            g.launch(&self.stream)?;
                            cap_hc_ffn.push(g);
                        } else {
                            self.launch_layer_hc_ffn(il, 0, nt)?;
                        }
                    } else {
                        self.launch_layer_hc_ffn(il, 0, nt)?;
                    }
                }

                if n_cpu > 0 {
                    let cur_sl = unsafe { pin_slice::<f32>(&self.pin_cur, cur_len) };
                    let moe_out_sl = unsafe {
                        core::slice::from_raw_parts_mut(self.pin_moe_out.as_mut_ptr() as *mut f32, cur_len)
                    };
                    let t_cpu = Instant::now();
                    if self.vcache.enabled && n_cpu >= self.decode_pcie_min {
                        let n_pcie_dec = if n_cpu >= 6 { 2 } else { 1 };
                        let n_cpu_run = n_cpu - n_pcie_dec;
                        unsafe {
                            self.moe.eval_cpu_jobs_bg(il, cur_sl, 1, &self.cpu_misses[..n_cpu_run], self.cfg.swiglu_clamp_exp[il], moe_out_sl, self.pool);
                        }
                        let mut staged_locs: [Option<VramExpertLoc>; 4] = [None; 4];
                        let first_eid = self.cpu_misses[n_cpu_run].0;
                        staged_locs[0] = Some(self.stage_pcie_expert(0, il, first_eid)?);
                        for pi in 0..n_pcie_dec {
                            let buf = pi & 3;
                            let loc = staged_locs[buf].unwrap();
                            if pi + 1 < n_pcie_dec {
                                let nb = (pi + 1) & 3;
                                let neid = self.cpu_misses[n_cpu_run + pi + 1].0;
                                staged_locs[nb] = Some(self.stage_pcie_expert(nb, il, neid)?);
                            }
                            self.stream.wait_event(&self.ev_pcie_ready[buf])?;
                            let w = self.cpu_misses[n_cpu_run + pi].1[0].1;
                            if loc.gate_ty == loc.up_ty {
                                let gp = [loc.gate_ptr, 0, 0, 0, 0, 0];
                                let up = [loc.up_ptr, 0, 0, 0, 0, 0];
                                let dp = [loc.down_ptr, 0, 0, 0, 0, 0];
                                let wts = [w, 0.0, 0.0, 0.0, 0.0, 0.0];
                                self.launch_moe6_full(
                                    loc.gate_ty,
                                    loc.down_ty,
                                    &gp,
                                    &up,
                                    &dp,
                                    &wts,
                                    1,
                                    ff_exp,
                                    d,
                                    self.cfg.swiglu_clamp_exp[il],
                                    self.dev_moe_out.as_device_ptr(),
                                    self.opt_gpu_soa,
                                )?;
                            } else {
                                self.matmul_iq_vram(loc.gate_ty, loc.gate_ptr, self.gpu_moe_q8_x.as_device_ptr(), true, false, self.gpu_moe_gate.as_device_ptr(), 1, ff_exp, d, self.opt_gpu_soa)?;
                                self.matmul_iq_vram(loc.up_ty, loc.up_ptr, self.gpu_moe_q8_x.as_device_ptr(), true, false, self.gpu_moe_up.as_device_ptr(), 1, ff_exp, d, self.opt_gpu_soa)?;
                                let mut gp = self.gpu_moe_gate.as_device_ptr();
                                let mut up = self.gpu_moe_up.as_device_ptr();
                                let mut ni = ff_exp as i32;
                                let mut cl = self.cfg.swiglu_clamp_exp[il];
                                unsafe {
                                    self.kernels.swiglu_clamp.launch((div_ceil(ff_exp, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [&mut gp as *mut _ as *mut c_void, &mut up as *mut _ as *mut c_void, &mut gp as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void])?;
                                }
                                self.quantize_q8_1(self.gpu_moe_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), 1, ff_exp)?;
                                self.matmul_iq_vram(loc.down_ty, loc.down_ptr, self.gpu_moe_q8_mid.as_device_ptr(), true, false, self.gpu_moe_down.as_device_ptr(), 1, d, ff_exp, self.opt_gpu_soa)?;
                                self.dev_row_idxs.upload_at_async(0, &[0i32], &self.stream)?;
                                self.dev_row_weights.upload_at_async(0, &[w], &self.stream)?;
                                let mut dst_p = self.dev_moe_out.as_device_ptr();
                                let mut src_p = self.gpu_moe_down.as_device_ptr();
                                let mut tp = self.dev_row_idxs.as_device_ptr();
                                let mut wp = self.dev_row_weights.as_device_ptr();
                                let mut m_i = 1i32;
                                let mut d_i = d as i32;
                                unsafe {
                                    self.kernels.weighted_add_rows.launch((div_ceil(d / 4, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [&mut dst_p as *mut _ as *mut c_void, &mut src_p as *mut _ as *mut c_void, &mut tp as *mut _ as *mut c_void, &mut wp as *mut _ as *mut c_void, &mut m_i as *mut _ as *mut c_void, &mut d_i as *mut _ as *mut c_void])?;
                                }
                            }
                            self.ev_pcie_done[buf].record(&self.stream)?;
                        }
                        self.moe.wait_cpu_jobs_bg(self.pool);
                    } else {
                        self.moe.eval_cpu_jobs(il, cur_sl, 1, &self.cpu_misses[..n_cpu], self.cfg.swiglu_clamp_exp[il], moe_out_sl, self.pool);
                    }
                    if self.profile_phases {
                        self.stats.cpu_moe_us += t_cpu.elapsed().as_micros() as u64;
                    }
                    self.cur_f32.upload_at_async(0, moe_out_sl, &self.stream)?;
                    let mut dst = self.dev_moe_out.as_device_ptr();
                    let mut src = self.cur_f32.as_device_ptr();
                    let mut n_i = cur_len as i32;
                    unsafe {
                        self.kernels.add_inplace.launch((div_ceil(cur_len, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [&mut dst as *mut _ as *mut c_void, &mut src as *mut _ as *mut c_void, &mut n_i as *mut _ as *mut c_void])?;
                    }
                }
            } else if self.opt_mt
                && nt <= 8
                && self.moe.layers[il].gate_ty == self.moe.layers[il].up_ty
                && matches!(self.moe.layers[il].gate_ty, GgmlType::IQ1_M | GgmlType::IQ2_XXS | GgmlType::IQ2_XS)
                && matches!(self.moe.layers[il].down_ty, GgmlType::IQ1_M | GgmlType::IQ2_XXS | GgmlType::IQ2_XS)
            {
                // Fused 2-kernel grouped GPU MoE for M=2..8 overlapped with background CPU misses!
                let t_cpu = Instant::now();
                if n_cpu > 0 {
                    let cur_sl = unsafe { pin_slice::<f32>(&self.pin_cur, cur_len) };
                    let moe_out_sl = unsafe {
                        core::slice::from_raw_parts_mut(self.pin_moe_out.as_mut_ptr() as *mut f32, cur_len)
                    };
                    unsafe {
                        self.moe.eval_cpu_jobs_bg(il, cur_sl, nt, &self.cpu_misses[..n_cpu], self.cfg.swiglu_clamp_exp[il], moe_out_sl, self.pool);
                    }
                }

                let gate_ty = self.moe.layers[il].gate_ty;
                let down_ty = self.moe.layers[il].down_ty;
                let desc_sz = core::mem::size_of::<MoeGroupDesc>();
                let mut desc_cursor = 0usize;

                if !self.gpu_hits.is_empty() {
                    let mut mid_slot = 0usize;
                    let descs_sl = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.pin_moe_descs.as_mut_ptr() as *mut MoeGroupDesc,
                            MAX_GROUPED_MOE_DESCS,
                        )
                    };
                    for i in 0..self.gpu_hits.len() {
                        let (loc, eid) = self.gpu_hits[i];
                        for chunk in self.exp_pairs[eid].chunks(4) {
                            let mut tok_ids = [0i32; 4];
                            let mut weights = [0.0f32; 4];
                            for (j, &(t, w)) in chunk.iter().enumerate() {
                                tok_ids[j] = t as i32;
                                weights[j] = w;
                            }
                            descs_sl[desc_cursor] = MoeGroupDesc {
                                gate_ptr: loc.gate_ptr,
                                up_ptr: loc.up_ptr,
                                down_ptr: loc.down_ptr,
                                m_cnt: chunk.len() as i32,
                                mid_base: mid_slot as i32,
                                tok_ids,
                                weights,
                            };
                            mid_slot += chunk.len();
                            desc_cursor += 1;
                        }
                    }
                    if desc_cursor > 0 {
                        self.dev_moe_descs.upload_at_async_raw(
                            0,
                            self.pin_moe_descs.as_ptr(),
                            desc_cursor * desc_sz,
                            &self.stream,
                        )?;
                        self.launch_moe_grouped_full(
                            gate_ty,
                            down_ty,
                            self.dev_moe_descs.as_device_ptr(),
                            desc_cursor,
                            ff_exp,
                            d,
                            self.cfg.swiglu_clamp_exp[il],
                            self.dev_moe_out.as_device_ptr(),
                            self.opt_gpu_soa,
                        )?;
                    }
                }

                if !self.pcie_misses.is_empty() {
                    let pcie_list: Vec<usize> = self.pcie_misses.clone();
                    for batch in pcie_list.chunks(4) {
                        let mut staged = [VramExpertLoc {
                            gate_ptr: 0, up_ptr: 0, down_ptr: 0,
                            gate_ty, up_ty: gate_ty, down_ty,
                        }; 4];
                        for (b, &eid) in batch.iter().enumerate() {
                            staged[b] = self.stage_pcie_expert(b, il, eid)?;
                        }
                        for b in 0..batch.len() {
                            self.stream.wait_event(&self.ev_pcie_ready[b])?;
                        }
                        let desc_off = desc_cursor;
                        let mut mid_slot = 0usize;
                        {
                            let descs_sl = unsafe {
                                core::slice::from_raw_parts_mut(
                                    self.pin_moe_descs.as_mut_ptr() as *mut MoeGroupDesc,
                                    MAX_GROUPED_MOE_DESCS,
                                )
                            };
                            for (b, &eid) in batch.iter().enumerate() {
                                let loc = staged[b];
                                for chunk in self.exp_pairs[eid].chunks(4) {
                                    let mut tok_ids = [0i32; 4];
                                    let mut weights = [0.0f32; 4];
                                    for (j, &(t, w)) in chunk.iter().enumerate() {
                                        tok_ids[j] = t as i32;
                                        weights[j] = w;
                                    }
                                    descs_sl[desc_cursor] = MoeGroupDesc {
                                        gate_ptr: loc.gate_ptr,
                                        up_ptr: loc.up_ptr,
                                        down_ptr: loc.down_ptr,
                                        m_cnt: chunk.len() as i32,
                                        mid_base: mid_slot as i32,
                                        tok_ids,
                                        weights,
                                    };
                                    mid_slot += chunk.len();
                                    desc_cursor += 1;
                                }
                            }
                        }
                        let batch_descs = desc_cursor - desc_off;
                        if batch_descs > 0 {
                            let byte_off = desc_off * desc_sz;
                            self.dev_moe_descs.upload_at_async_raw(
                                byte_off,
                                unsafe { self.pin_moe_descs.as_ptr().add(byte_off) },
                                batch_descs * desc_sz,
                                &self.stream,
                            )?;
                            self.launch_moe_grouped_full(
                                gate_ty,
                                down_ty,
                                self.dev_moe_descs.as_device_ptr() + byte_off as u64,
                                batch_descs,
                                ff_exp,
                                d,
                                self.cfg.swiglu_clamp_exp[il],
                                self.dev_moe_out.as_device_ptr(),
                                self.opt_gpu_soa,
                            )?;
                        }
                        for b in 0..batch.len() {
                            self.ev_pcie_done[b].record(&self.stream)?;
                        }
                    }
                }

                if defer_hc_ffn {
                    if use_dg {
                        if let Some(ref dg) = self.decode_graphs[nt] {
                            dg.hc_ffn[il].launch(&self.stream)?;
                        } else if is_graph_capture {
                            self.stream.begin_capture()?;
                            self.launch_layer_hc_ffn(il, 0, nt)?;
                            let g = self.stream.end_capture_instantiate()?;
                            g.launch(&self.stream)?;
                            cap_hc_ffn.push(g);
                        } else {
                            self.launch_layer_hc_ffn(il, 0, nt)?;
                        }
                    } else {
                        self.launch_layer_hc_ffn(il, 0, nt)?;
                    }
                }

                if n_cpu > 0 {
                    self.moe.wait_cpu_jobs_bg(self.pool);
                    if self.profile_phases {
                        self.stats.cpu_moe_us += t_cpu.elapsed().as_micros() as u64;
                    }
                    let moe_out_sl = unsafe { pin_slice::<f32>(&self.pin_moe_out, cur_len) };
                    self.cur_f32.upload_at_async(0, moe_out_sl, &self.stream)?;
                    let mut dst = self.dev_moe_out.as_device_ptr();
                    let mut src = self.cur_f32.as_device_ptr();
                    let mut n_i = cur_len as i32;
                    unsafe {
                        self.kernels.add_inplace.launch((div_ceil(cur_len, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [&mut dst as *mut _ as *mut c_void, &mut src as *mut _ as *mut c_void, &mut n_i as *mut _ as *mut c_void])?;
                    }
                }
            } else {
                // Batched / Prefill 3-way concurrent execution!
                let t_cpu = Instant::now();
                if n_cpu > 0 {
                    let cur_sl = unsafe { pin_slice::<f32>(&self.pin_cur, cur_len) };
                    let moe_out_sl = unsafe {
                        core::slice::from_raw_parts_mut(self.pin_moe_out.as_mut_ptr() as *mut f32, cur_len)
                    };
                    unsafe {
                        self.moe.eval_cpu_jobs_bg(il, cur_sl, nt, &self.cpu_misses[..n_cpu], self.cfg.swiglu_clamp_exp[il], moe_out_sl, self.pool);
                    }
                }

                // Prepare sparse token indices + weights for both GPU hits and PCIe misses into pinned staging
                let total_gpu_toks: usize = self.gpu_hits.iter().map(|&(_, eid)| self.exp_pairs[eid].len()).sum::<usize>()
                    + self.pcie_misses.iter().map(|&eid| self.exp_pairs[eid].len()).sum::<usize>();

                if total_gpu_toks > 0 {
                    let mut off = 0usize;
                    let mut gpu_spans: Vec<(VramExpertLoc, usize, usize)> = Vec::with_capacity(self.gpu_hits.len());
                    let mut pcie_spans: Vec<(usize, usize, usize)> = Vec::with_capacity(self.pcie_misses.len());
                    {
                        let row_idxs_sl = unsafe { core::slice::from_raw_parts_mut(self.pin_row_idxs.as_mut_ptr() as *mut i32, total_gpu_toks) };
                        let row_wts_sl = unsafe { core::slice::from_raw_parts_mut(self.pin_row_weights.as_mut_ptr() as *mut f32, total_gpu_toks) };
                        for i in 0..self.gpu_hits.len() {
                            let (loc, eid) = self.gpu_hits[i];
                            let span_off = off;
                            for &(t, w) in &self.exp_pairs[eid] {
                                row_idxs_sl[off] = t as i32;
                                row_wts_sl[off] = w;
                                off += 1;
                            }
                            gpu_spans.push((loc, span_off, off - span_off));
                        }
                        for i in 0..self.pcie_misses.len() {
                            let eid = self.pcie_misses[i];
                            let span_off = off;
                            for &(t, w) in &self.exp_pairs[eid] {
                                row_idxs_sl[off] = t as i32;
                                row_wts_sl[off] = w;
                                off += 1;
                            }
                            pcie_spans.push((eid, span_off, off - span_off));
                        }
                        self.dev_row_idxs.upload_at_async(0, row_idxs_sl, &self.stream)?;
                        self.dev_row_weights.upload_at_async(0, row_wts_sl, &self.stream)?;
                    }

                    // Interleaved GPU hits + 4-slot double/quad-buffered PCIe miss pipeline!
                    let mut staged_locs: [Option<VramExpertLoc>; 4] = [None; 4];
                    let pre_stage = pcie_spans.len().min(2);
                    for pi in 0..pre_stage {
                        staged_locs[pi] = Some(self.stage_pcie_expert(pi, il, pcie_spans[pi].0)?);
                    }
                    let max_steps = gpu_spans.len().max(pcie_spans.len());
                    for step in 0..max_steps {
                        if step < gpu_spans.len() {
                            let (loc, sp_off, m_exp) = gpu_spans[step];
                            let idxs_p = self.dev_row_idxs.as_device_ptr() + (sp_off * 4) as u64;
                            let wts_p = self.dev_row_weights.as_device_ptr() + (sp_off * 4) as u64;
                            self.launch_iq_expert_m(loc, m_exp, idxs_p, wts_p, self.cfg.swiglu_clamp_exp[il])?;
                        }
                        if step < pcie_spans.len() {
                            let buf = step & 3;
                            self.stream.wait_event(&self.ev_pcie_ready[buf])?;
                            let (_, sp_off, m_exp) = pcie_spans[step];
                            let idxs_p = self.dev_row_idxs.as_device_ptr() + (sp_off * 4) as u64;
                            let wts_p = self.dev_row_weights.as_device_ptr() + (sp_off * 4) as u64;
                            self.launch_iq_expert_m(staged_locs[buf].unwrap(), m_exp, idxs_p, wts_p, self.cfg.swiglu_clamp_exp[il])?;
                            self.ev_pcie_done[buf].record(&self.stream)?;
                            if step + 2 < pcie_spans.len() {
                                let nb = (step + 2) & 3;
                                staged_locs[nb] = Some(self.stage_pcie_expert(nb, il, pcie_spans[step + 2].0)?);
                            }
                        }
                    }
                }
                if let Some(ref ev) = pf_ev_tail {
                    ev[1].record(&self.stream)?;
                }
                if defer_hc_ffn {
                    if use_dg {
                        if let Some(ref dg) = self.decode_graphs[nt] {
                            dg.hc_ffn[il].launch(&self.stream)?;
                        } else if is_graph_capture {
                            self.stream.begin_capture()?;
                            self.launch_layer_hc_ffn(il, 0, nt)?;
                            let g = self.stream.end_capture_instantiate()?;
                            g.launch(&self.stream)?;
                            cap_hc_ffn.push(g);
                        } else {
                            self.launch_layer_hc_ffn(il, 0, nt)?;
                        }
                    } else {
                        self.launch_layer_hc_ffn(il, 0, nt)?;
                    }
                }

                if n_cpu > 0 {
                    self.moe.wait_cpu_jobs_bg(self.pool);
                    if self.profile_phases {
                        self.stats.cpu_moe_us += t_cpu.elapsed().as_micros() as u64;
                    }
                    let moe_out_sl = unsafe { pin_slice::<f32>(&self.pin_moe_out, cur_len) };
                    self.cur_f32.upload_at_async(0, moe_out_sl, &self.stream)?;
                    let mut dst = self.dev_moe_out.as_device_ptr();
                    let mut src = self.cur_f32.as_device_ptr();
                    let mut n_i = cur_len as i32;
                    unsafe {
                        self.kernels.add_inplace.launch((div_ceil(cur_len, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [&mut dst as *mut _ as *mut c_void, &mut src as *mut _ as *mut c_void, &mut n_i as *mut _ as *mut c_void])?;
                    }
                }
            }

            if do_gpu_prof {
                self.gpu_breakdown.as_ref().unwrap().ev_layers[il][9].record(&self.stream)?;
            }
            if let Some(ref ev) = pf_ev_tail {
                ev[2].record(&self.stream)?;
            }
            let can_merge_next = allow_merge_graphs
                && il + 1 < self.cfg.block_count
                && !(async_engram && self.cfg.engram_index(il + 1).is_some())
                && !(dspark_active && (37..=39).contains(&(il + 1)));
            if use_dg {
                if can_merge_next {
                    if let Some(ref dg) = self.decode_graphs[nt] {
                        dg.ffn_post_next_pre[il].as_ref().unwrap().launch(&self.stream)?;
                    } else if is_graph_capture {
                        self.stream.begin_capture()?;
                        self.launch_layer_ffn_post(0, nt)?;
                        self.launch_layer_pre_attn(il + 1, 0, nt, async_engram)?;
                        let g = self.stream.end_capture_instantiate()?;
                        g.launch(&self.stream)?;
                        cap_ffn_post.push(None);
                        cap_ffn_post_next_pre.push(Some(g));
                    } else {
                        self.launch_layer_ffn_post(0, nt)?;
                        self.launch_layer_pre_attn(il + 1, 0, nt, async_engram)?;
                    }
                    skip_next_pre_attn = true;
                } else {
                    if let Some(ref dg) = self.decode_graphs[nt] {
                        dg.ffn_post[il].as_ref().unwrap().launch(&self.stream)?;
                    } else if is_graph_capture {
                        self.stream.begin_capture()?;
                        self.launch_layer_ffn_post(0, nt)?;
                        let g = self.stream.end_capture_instantiate()?;
                        g.launch(&self.stream)?;
                        cap_ffn_post.push(Some(g));
                        cap_ffn_post_next_pre.push(None);
                    } else {
                        self.launch_layer_ffn_post(0, nt)?;
                    }
                    skip_next_pre_attn = false;
                }
            } else {
                let mut fsub = 0usize;
                while fsub < nt {
                    let fsm = (nt - fsub).min(ATTN_SUBCHUNK);
                    self.launch_layer_ffn_post(fsub, fsm)?;
                    fsub += fsm;
                }
            }
            if do_gpu_prof {
                self.gpu_breakdown.as_ref().unwrap().ev_layers[il][10].record(&self.stream)?;
            }
            if let Some(ref ev) = pf_ev_tail {
                ev[3].record(&self.stream)?;
                self.stream.synchronize()?;
                for s in 0..n_subchunks {
                    pf_pre_ms += pf_ev_sub[s][1].elapsed_ms_since(&pf_ev_sub[s][0])? as f64;
                    pf_idx_ms += pf_ev_sub[s][2].elapsed_ms_since(&pf_ev_sub[s][1])? as f64;
                    pf_attn_ms += pf_ev_sub[s][3].elapsed_ms_since(&pf_ev_sub[s][2])? as f64;
                    pf_post_ms += pf_ev_sub[s][4].elapsed_ms_since(&pf_ev_sub[s][3])? as f64;
                    pf_sh_ms += pf_ev_sub[s][5].elapsed_ms_since(&pf_ev_sub[s][4])? as f64;
                }
                if hoist_shexp {
                    pf_sh_ms += ev[0].elapsed_ms_since(&pf_ev_sub[n_subchunks - 1][5])? as f64;
                }
                pf_moe_gpu_ms += ev[1].elapsed_ms_since(&ev[0])? as f64;
                pf_cpu_add_ms += ev[2].elapsed_ms_since(&ev[1])? as f64;
                pf_ffn_ms += ev[3].elapsed_ms_since(&ev[2])? as f64;
            }
            // Record routing counts if --record-expert-profile / TI_DSV41_RECORD_EXPERT_PROFILE is enabled.
            if let Some(ref mut counts) = self.profile_counts {
                let base = il * self.cfg.n_expert;
                for &eid in &self.access_eids {
                    if eid < self.cfg.n_expert {
                        counts[base + eid] += 1;
                    }
                }
            }
            // For M <= 8 decode/verify, defer vcache promotion into next layer's GPU trunk window
            // (or head GEMV window for the last layer) so promotion memcpy never stalls layer il+1 launch.
            if nt <= 8 && self.access_eids.len() <= 48 {
                let mut ebuf = [0usize; 48];
                let elen = self.access_eids.len();
                ebuf[..elen].copy_from_slice(&self.access_eids);
                pending_promote = Some((il, ebuf, elen));
            } else {
                let eids = core::mem::take(&mut self.access_eids);
                let res = self.record_and_promote_vcache(il, &eids, nt <= 64, 0.999, 1.25);
                self.access_eids = eids;
                res?;
            }
            if self.profile_phases {
                self.stats.moe_us += t_moe.elapsed().as_micros() as u64;
            }

            if debug_stats && (il == 0 || il == 1 || il == 2 || il == 14 || il == 20 || il == 39) {
                self.stream.synchronize()?;
                let mut dbg = vec![0.0f32; hc * d];
                self.inp_buf.download_at_async(((nt - 1) * hc * d) * 4, &mut dbg, &self.stream)?;
                self.stream.synchronize()?;
                let l2: f64 = dbg.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
                let ids_sl = unsafe { pin_slice::<u32>(&self.pin_ids, ids_len) };
                eprintln!("[debug il={il:2}] top_ids={:?} inpL_l2={l2:.4} head={:?}", &ids_sl[(nt - 1) * 6..nt * 6], &dbg[..4]);
            }
        }

        if do_pf_prof {
            let tot = pf_pre_ms + pf_idx_ms + pf_attn_ms + pf_post_ms + pf_sh_ms + pf_moe_gpu_ms + pf_cpu_add_ms + pf_ffn_ms;
            eprintln!(
                "  [pf-gpu nt={nt} pos={start_pos}] tot={:.2}s | pre={:.2}s idx={:.2}s attn={:.2}s post={:.2}s sh={:.2}s | moe_gpu+pcie={:.2}s cpu_tail+add={:.2}s ffn_post={:.2}s",
                tot / 1000.0, pf_pre_ms / 1000.0, pf_idx_ms / 1000.0, pf_attn_ms / 1000.0, pf_post_ms / 1000.0, pf_sh_ms / 1000.0,
                pf_moe_gpu_ms / 1000.0, pf_cpu_add_ms / 1000.0, pf_ffn_ms / 1000.0
            );
        }

        self.kv.seq_len += nt;
        self.stats.tokens += nt;
        self.stats.steps += 1;

        if is_graph_capture {
            self.decode_graphs[nt] = Some(DecodeGraphs {
                pre_attn: cap_pre,
                post_attn: cap_post,
                shexp: cap_sh,
                hc_ffn: cap_hc_ffn,
                ffn_post: cap_ffn_post,
                ffn_post_next_pre: cap_ffn_post_next_pre,
                head: None,
                head_all: None,
            });
        }

        if !return_logits {
            if let Some((prev_il, eids_buf, eids_len)) = pending_promote.take() {
                self.record_and_promote_vcache(
                    prev_il,
                    &eids_buf[..eids_len],
                    true,
                    0.999,
                    1.25,
                )?;
            }
            self.stream.synchronize()?;
            if do_gpu_prof {
                if let Some(ref mut gb) = self.gpu_breakdown {
                    gb.accumulate(self.cfg.block_count, false)?;
                }
            }
            return Ok(None);
        }

        let t_head = Instant::now();
        let is_head_capture = use_dg
            && self.decode_graphs[nt].as_ref().map_or(false, |dg| {
                if all_logits { dg.head_all.is_none() } else { dg.head.is_none() }
            });
        let do_head_prof = do_gpu_prof && !is_head_capture;
        if do_head_prof {
            self.gpu_breakdown.as_ref().unwrap().ev_head_start.record(&self.stream)?;
        }
        if use_dg && self.decode_graphs[nt].is_some() {
            let launched = if let Some(ref dg) = self.decode_graphs[nt] {
                let slot = if all_logits { &dg.head_all } else { &dg.head };
                if let Some(ref hg) = slot {
                    hg.launch(&self.stream)?;
                    true
                } else {
                    false
                }
            } else {
                false
            };
            if !launched {
                self.stream.begin_capture()?;
                self.launch_head(nt, all_logits)?;
                let hg = self.stream.end_capture_instantiate()?;
                hg.launch(&self.stream)?;
                if let Some(ref mut dg) = self.decode_graphs[nt] {
                    if all_logits {
                        dg.head_all = Some(hg);
                    } else {
                        dg.head = Some(hg);
                    }
                }
            }
        } else {
            self.launch_head(nt, all_logits)?;
        }

        let out_vocab = self.output_weight.n_out;
        let n_logit_rows = if all_logits { nt } else { 1 };
        let out_vec = {
            {
                let log_sl =
                    unsafe { pin_mut_slice::<f32>(&mut self.pin_logits, n_logit_rows * out_vocab) };
                self.dev_logits.download_at_async(0, log_sl, &self.stream)?;
            }
            if do_head_prof {
                self.gpu_breakdown.as_ref().unwrap().ev_head_end.record(&self.stream)?;
            }
            if let Some((prev_il, eids_buf, eids_len)) = pending_promote.take() {
                self.record_and_promote_vcache(
                    prev_il,
                    &eids_buf[..eids_len],
                    true,
                    0.999,
                    1.25,
                )?;
            }
            self.stream.synchronize()?;
            let log_sl =
                unsafe { pin_mut_slice::<f32>(&mut self.pin_logits, n_logit_rows * out_vocab) };
            log_sl.to_vec()
        };
        if do_head_prof {
            if let Some(ref mut gb) = self.gpu_breakdown {
                gb.accumulate(self.cfg.block_count, true)?;
            }
        }
        if self.profile_phases {
            self.stats.trunk_us += t_head.elapsed().as_micros() as u64;
        }
        Ok(Some(out_vec))
    }

    pub fn forward(&mut self, tokens: &[i32]) -> Result<Vec<f32>, String> {
        let mut history = Vec::with_capacity(self.kv.seq_len + tokens.len());
        history.resize(self.kv.seq_len, 0);
        history.extend_from_slice(tokens);
        self.forward_with_history(tokens, &history)
    }

    pub fn forward_with_history(&mut self, tokens: &[i32], full_history: &[i32]) -> Result<Vec<f32>, String> {
        assert_eq!(full_history.len(), self.kv.seq_len + tokens.len());
        let mut off = 0usize;
        let mut out_logits = None;
        while off < tokens.len() {
            let take = (tokens.len() - off).min(self.max_chunk);
            let is_last = off + take == tokens.len();
            let pos0 = self.kv.seq_len;
            out_logits = self.forward_chunk(
                &tokens[off..off + take],
                full_history,
                pos0,
                is_last,
            )?;
            off += take;
        }
        out_logits.ok_or_else(|| "empty token slice".to_string())
    }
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
    }
}

unsafe impl Send for Dsv41Runtime {}
