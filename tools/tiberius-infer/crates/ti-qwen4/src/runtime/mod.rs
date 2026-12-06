pub mod cuda_graphs;
pub mod decode;
pub mod dflash2_gpu;
pub mod init;
pub mod prefill;
pub mod telemetry;

use std::ffi::c_void;
use std::path::PathBuf;

use ti_cuda::{
    CublasHandle, CudaBuffer, CudaContext, CudaEvent, CudaFunction, CudaMappedPinnedBuffer,
    CudaModule, CudaPinnedBuffer, CudaStream, CudaVmmRange,
};
use ti_format::gguf::{GgmlType, GgufModel};

use crate::config::{Qwen4Config, Qwen4RuntimeConfig, Qwen4Variant, Qwen4VramPlan};
use crate::cpu_iq::Qwen4CpuPool;
use crate::moe::CpuMoeDispatch;
use crate::mtp::Qwen4MtpHeadDev;
use crate::ple::{PleHashConfig, PleTable};
use crate::state::{
    GdnCheckpointPool, GdnCommitLayerDesc, MtpSpecShadow, PleCommitLayerDesc, QsaCommitLayerDesc,
    Qwen4SlotState, QSA_VMM_INIT_TOKENS, SPEC_SHADOW_MAX_M,
};
use crate::vcache::{DaxDirectWindow, ExpertSlotPtrs, LayerExpertLayout, Qwen4Vcache};

use self::cuda_graphs::DecodeGraphs;
use self::dflash2_gpu::Dflash2GpuState;
use self::telemetry::{Qwen4PhaseTelemetry, Qwen4Stats};

pub const PREFILL_CHUNK_MAX: usize = 16_384;
pub const PREFILL_GPU_STATIC_MAX: usize = 4096;
pub const PREFILL_SUBCHUNK: usize = 1024;
pub const PREFILL_EXP_MAX_M: usize = 512;
pub const MOE_GROUP_MAX: usize = 256;
pub const MOE_GROUP_MID_MAX: usize = 512;
pub const DECODE_BATCH_MAX: usize = 8;
pub const QSA_TOPK_MAX_CELLS: usize = 2051;
pub const QSA_IDX_BATCH: usize = 8;
pub const GDN_WY32_CHUNK_SIZE: usize = 32;
pub const QSA_PROMPT_ATTN_SMEM_BYTES: u32 = 16_064;
pub const QSA_TOPK_SAMPLE_BATCH_SMEM_BYTES: u32 = 17_440;
pub const QSA_TOPK_SAMPLE_STEP_SMEM_BYTES: u32 = 19_488;
pub const QSA_DECODE_MAX_SPLITS: usize = 32;
pub const Q8_1_BLOCK_BYTES: usize = 40;
pub const W_F16_SCRATCH_ELEMS: usize = 33_554_432;
pub const ARGMAX_PARTS: usize = 68;
pub const COMPACT_LOGITS_TOP_K: usize = 64;
pub const COMPACT_LOGITS_PARTS: usize = 64;
pub const DFLASH2_TAP_LAYERS: [usize; 5] = [5, 15, 25, 35, 45];

pub type Qwen4Engine = Qwen4Runtime;

#[derive(Clone, Debug)]
pub struct CompactLogitsRow {
    pub max_logit: f32,
    pub sum_exp_all: f64,
    pub pairs: Vec<(usize, f32)>,
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
pub struct BatchSegDesc {
    pub slot_id: i32,
    pub row_off: i32,
    pub row_len: i32,
    pub start_pos: i32,
    pub write_back: i32,
    pub pad0: i32,
    pub pad1: i32,
    pub pad2: i32,
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
pub struct BatchStepDesc {
    pub tok_ids: [i32; 8],
    pub row_pos: [i32; 8],
    pub row_slot: [i32; 8],
    pub row_seg: [i32; 8],
    pub inv_temps: [f32; 8],
    pub n_rows: i32,
    pub n_segs: i32,
    pub top_k_req: i32,
    pub pad0: i32,
    pub segs: [BatchSegDesc; 8],
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct CompactLogitsWire {
    pub max_logit: f32,
    pub count: i32,
    pub sum_exp_all: f64,
    pub ids: [i32; COMPACT_LOGITS_TOP_K],
    pub vals: [f32; COMPACT_LOGITS_TOP_K],
}

impl Default for CompactLogitsWire {
    fn default() -> Self {
        Self {
            max_logit: f32::NEG_INFINITY,
            count: 0,
            sum_exp_all: 0.0,
            ids: [0; COMPACT_LOGITS_TOP_K],
            vals: [0.0; COMPACT_LOGITS_TOP_K],
        }
    }
}

pub struct SlotPtrTablesDev {
    pub max_slots: usize,
    pub gdn_s: Vec<CudaBuffer>,
    pub gdn_conv: Vec<CudaBuffer>,
    pub gdn_replay_qkv: Vec<CudaBuffer>,
    pub gdn_replay_beta: Vec<CudaBuffer>,
    pub gdn_replay_alpha: Vec<CudaBuffer>,
    pub ple_conv: Vec<CudaBuffer>,
    pub ple_replay_normed: Vec<CudaBuffer>,
    pub qsa_vram_kv: Vec<CudaBuffer>,
    pub qsa_host_kv: Vec<CudaBuffer>,
    pub qsa_page_table: Vec<CudaBuffer>,
    pub qsa_idx_raw: Vec<CudaBuffer>,
    pub qsa_idx_pool: Vec<CudaBuffer>,
    pub qsa_replay_k_idx: Vec<CudaBuffer>,
    pub res_hc_after: CudaBuffer,
}

impl SlotPtrTablesDev {
    pub fn alloc(ctx: &CudaContext, cfg: &Qwen4Config, max_slots: usize) -> Result<Self, String> {
        let n_slots = max_slots.max(1);
        let row_bytes = n_slots * 8;
        let n_gdn = cfg.n_gdn_trunk();
        let n_ple = cfg.ple_layers.len();
        let n_qsa = cfg.n_qsa_total();
        let alloc_vec = |n: usize| -> Result<Vec<CudaBuffer>, String> {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(ctx.alloc_bytes(row_bytes)?);
            }
            Ok(v)
        };
        Ok(Self {
            max_slots: n_slots,
            gdn_s: alloc_vec(n_gdn)?,
            gdn_conv: alloc_vec(n_gdn)?,
            gdn_replay_qkv: alloc_vec(n_gdn)?,
            gdn_replay_beta: alloc_vec(n_gdn)?,
            gdn_replay_alpha: alloc_vec(n_gdn)?,
            ple_conv: alloc_vec(n_ple)?,
            ple_replay_normed: alloc_vec(n_ple)?,
            qsa_vram_kv: alloc_vec(n_qsa)?,
            qsa_host_kv: alloc_vec(n_qsa)?,
            qsa_page_table: alloc_vec(n_qsa)?,
            qsa_idx_raw: alloc_vec(n_qsa)?,
            qsa_idx_pool: alloc_vec(n_qsa)?,
            qsa_replay_k_idx: alloc_vec(n_qsa)?,
            res_hc_after: ctx.alloc_bytes(row_bytes)?,
        })
    }

    pub fn vram_bytes(&self) -> usize {
        let sum = |v: &[CudaBuffer]| -> usize { v.iter().map(CudaBuffer::bytes).sum() };
        sum(&self.gdn_s)
            + sum(&self.gdn_conv)
            + sum(&self.gdn_replay_qkv)
            + sum(&self.gdn_replay_beta)
            + sum(&self.gdn_replay_alpha)
            + sum(&self.ple_conv)
            + sum(&self.ple_replay_normed)
            + sum(&self.qsa_vram_kv)
            + sum(&self.qsa_host_kv)
            + sum(&self.qsa_page_table)
            + sum(&self.qsa_idx_raw)
            + sum(&self.qsa_idx_pool)
            + sum(&self.qsa_replay_k_idx)
            + self.res_hc_after.bytes()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MoeTopKDesc {
    pub g_ptrs: [u64; 16],
    pub u_ptrs: [u64; 16],
    pub d_ptrs: [u64; 16],
    pub weights: [f32; 16],
    pub n_hits: i32,
    pub pad0: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MoeGroupDesc {
    pub gate_ptr: u64,
    pub up_ptr: u64,
    pub down_ptr: u64,
    pub m_cnt: i32,
    pub mid_base: i32,
    pub tok_ids: [i32; 4],
    pub weights: [f32; 4],
}

pub struct DevWeight {
    pub buf: CudaBuffer,
    pub ty: GgmlType,
    pub n_rows: usize,
    pub n_cols: usize,
    pub is_q8_soa: bool,
}

impl DevWeight {
    #[inline]
    pub fn dptr(&self) -> u64 {
        self.buf.as_device_ptr()
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.buf.bytes()
    }
}

pub enum HcDownInjectDev {
    Split { down: DevWeight, inject: DevWeight },
    Fused { down_inject: DevWeight },
}

impl HcDownInjectDev {
    pub fn bytes(&self) -> usize {
        match self {
            Self::Split { down, inject } => down.bytes() + inject.bytes(),
            Self::Fused { down_inject } => down_inject.bytes(),
        }
    }
}

pub enum GdnQkvGateDev {
    Split { qkv: DevWeight, gate: DevWeight },
    Fused { qkv_gate: DevWeight },
}

impl GdnQkvGateDev {
    pub fn bytes(&self) -> usize {
        match self {
            Self::Split { qkv, gate } => qkv.bytes() + gate.bytes(),
            Self::Fused { qkv_gate } => qkv_gate.bytes(),
        }
    }
}

pub enum GdnBetaAlphaDev {
    Split { beta: DevWeight, alpha: DevWeight },
    Fused { beta_alpha: DevWeight },
}

impl GdnBetaAlphaDev {
    pub fn bytes(&self) -> usize {
        match self {
            Self::Split { beta, alpha } => beta.bytes() + alpha.bytes(),
            Self::Fused { beta_alpha } => beta_alpha.bytes(),
        }
    }
}

pub struct GdnLayerDev {
    pub gdn_slot: usize,
    pub qkv_gate: GdnQkvGateDev,
    pub beta_alpha: GdnBetaAlphaDev,
    pub ssm_conv1d: CudaBuffer,
    pub ssm_dt_bias: CudaBuffer,
    pub ssm_a: CudaBuffer,
    pub ssm_norm: CudaBuffer,
    pub ssm_out: DevWeight,
}

impl GdnLayerDev {
    pub fn bytes(&self) -> usize {
        self.qkv_gate.bytes()
            + self.beta_alpha.bytes()
            + self.ssm_conv1d.bytes()
            + self.ssm_dt_bias.bytes()
            + self.ssm_a.bytes()
            + self.ssm_norm.bytes()
            + self.ssm_out.bytes()
    }
}

pub struct QsaLayerDev {
    pub qsa_slot: usize,
    pub attn_q: DevWeight,
    pub attn_k: DevWeight,
    pub attn_v: DevWeight,
    pub attn_output: DevWeight,
    pub attn_q_norm: CudaBuffer,
    pub attn_k_norm: CudaBuffer,
    pub idx_q_proj: DevWeight,
    pub idx_k_proj: DevWeight,
    pub idx_q_norm: CudaBuffer,
    pub idx_k_norm: CudaBuffer,
}

impl QsaLayerDev {
    pub fn bytes(&self) -> usize {
        self.attn_q.bytes()
            + self.attn_k.bytes()
            + self.attn_v.bytes()
            + self.attn_output.bytes()
            + self.attn_q_norm.bytes()
            + self.attn_k_norm.bytes()
            + self.idx_q_proj.bytes()
            + self.idx_k_proj.bytes()
            + self.idx_q_norm.bytes()
            + self.idx_k_norm.bytes()
    }
}

pub enum MixerLayerDev {
    Gdn(GdnLayerDev),
    Qsa(QsaLayerDev),
}

impl MixerLayerDev {
    pub fn bytes(&self) -> usize {
        match self {
            Self::Gdn(g) => g.bytes(),
            Self::Qsa(q) => q.bytes(),
        }
    }
}

pub struct PleLayerDev {
    pub ple_slot: usize,
    pub ple_key: DevWeight,
    pub ple_value: DevWeight,
    pub ple_norm_key: CudaBuffer,
    pub ple_norm_query: CudaBuffer,
    pub ple_norm_conv: CudaBuffer,
    pub ple_conv1d: CudaBuffer,
}

impl PleLayerDev {
    pub fn bytes(&self) -> usize {
        self.ple_key.bytes()
            + self.ple_value.bytes()
            + self.ple_norm_key.bytes()
            + self.ple_norm_query.bytes()
            + self.ple_norm_conv.bytes()
            + self.ple_conv1d.bytes()
    }
}

pub struct Qwen4LayerDev {
    pub layer: usize,
    pub hc_attn_norm: CudaBuffer,
    pub hc_attn_di: HcDownInjectDev,
    pub hc_attn_up: DevWeight,
    pub hc_ffn_norm: CudaBuffer,
    pub hc_ffn_di: HcDownInjectDev,
    pub hc_ffn_up: DevWeight,
    pub mixer: MixerLayerDev,
    pub ple: Option<PleLayerDev>,
    pub ffn_gate_inp: DevWeight,
    pub ffn_gate_inp_shexp: DevWeight,
    pub ffn_gate_shexp: DevWeight,
    pub ffn_up_shexp: DevWeight,
    pub ffn_down_shexp: DevWeight,
}

impl Qwen4LayerDev {
    pub fn bytes(&self) -> usize {
        self.hc_attn_norm.bytes()
            + self.hc_attn_di.bytes()
            + self.hc_attn_up.bytes()
            + self.hc_ffn_norm.bytes()
            + self.hc_ffn_di.bytes()
            + self.hc_ffn_up.bytes()
            + self.mixer.bytes()
            + self.ple.as_ref().map_or(0, PleLayerDev::bytes)
            + self.ffn_gate_inp.bytes()
            + self.ffn_gate_inp_shexp.bytes()
            + self.ffn_gate_shexp.bytes()
            + self.ffn_up_shexp.bytes()
            + self.ffn_down_shexp.bytes()
    }
}

pub struct DoorbellDev {
    pub m_seq: CudaMappedPinnedBuffer,
    pub m_flag: CudaMappedPinnedBuffer,
    pub m_step: CudaMappedPinnedBuffer,
    pub m_batch_desc: CudaMappedPinnedBuffer,
    pub m_compact_logits: CudaMappedPinnedBuffer,
    pub m_commit_n_keep: CudaMappedPinnedBuffer,
    pub m_ids: CudaMappedPinnedBuffer,
    pub m_wts: CudaMappedPinnedBuffer,
    pub m_x: CudaMappedPinnedBuffer,
    pub m_out: CudaMappedPinnedBuffer,
    pub d_step: CudaBuffer,
}

impl DoorbellDev {
    pub fn alloc(ctx: &CudaContext, cfg: &Qwen4Config) -> Result<Self, String> {
        let d = cfg.n_embd;
        let k = cfg.n_expert_used.max(16);
        Ok(Self {
            m_seq: ctx.alloc_mapped_pinned_bytes(64)?,
            m_flag: ctx.alloc_mapped_pinned_bytes(64)?,
            m_step: ctx.alloc_mapped_pinned_bytes(64)?,
            m_batch_desc: ctx.alloc_mapped_pinned_bytes(core::mem::size_of::<BatchStepDesc>())?,
            m_compact_logits: ctx.alloc_mapped_pinned_bytes(
                DECODE_BATCH_MAX * core::mem::size_of::<CompactLogitsWire>(),
            )?,
            m_commit_n_keep: ctx.alloc_mapped_pinned_bytes(64)?,
            m_ids: ctx.alloc_mapped_pinned_bytes(DECODE_BATCH_MAX * k * 4)?,
            m_wts: ctx.alloc_mapped_pinned_bytes(DECODE_BATCH_MAX * k * 4)?,
            m_x: ctx.alloc_mapped_pinned_bytes(DECODE_BATCH_MAX * d * 4)?,
            m_out: ctx.alloc_mapped_pinned_bytes(DECODE_BATCH_MAX * d * 4)?,
            d_step: ctx.alloc_bytes(64)?,
        })
    }

    pub fn vram_bytes(&self) -> usize {
        self.d_step.bytes()
    }
}

pub struct L2PrefetchTable {
    pub d_ptrs: Vec<CudaBuffer>,
    pub d_lens: Vec<CudaBuffer>,
    pub counts: Vec<usize>,
    pub stream_l2pf: CudaStream,
    pub ev_fork: CudaEvent,
    pub ev_join: CudaEvent,
}

impl L2PrefetchTable {
    pub fn build(
        ctx: &CudaContext,
        layers: &[Qwen4LayerDev],
        stream: &CudaStream,
    ) -> Result<Self, String> {
        const MAX_PREFETCH_BYTES: usize = 4 * 1024 * 1024;
        let n_layers = layers.len();
        let mut d_ptrs = Vec::with_capacity(n_layers);
        let mut d_lens = Vec::with_capacity(n_layers);
        let mut counts = Vec::with_capacity(n_layers);
        for il in 0..n_layers {
            let next_il = il + 1;
            let mut ptrs: Vec<u64> = Vec::new();
            let mut lens: Vec<u64> = Vec::new();
            if next_il < n_layers {
                let l = &layers[next_il];
                let mut budget = MAX_PREFETCH_BYTES;
                let mut push_w = |w: &DevWeight| {
                    if budget == 0 || w.bytes() == 0 {
                        return;
                    }
                    let take = w.bytes().min(budget);
                    ptrs.push(w.dptr());
                    lens.push(take as u64);
                    budget -= take;
                };
                match &l.hc_attn_di {
                    HcDownInjectDev::Fused { down_inject } => push_w(down_inject),
                    HcDownInjectDev::Split { down, inject } => {
                        push_w(down);
                        push_w(inject);
                    }
                }
                push_w(&l.hc_attn_up);
                match &l.mixer {
                    MixerLayerDev::Gdn(g) => {
                        match &g.qkv_gate {
                            GdnQkvGateDev::Fused { qkv_gate } => push_w(qkv_gate),
                            GdnQkvGateDev::Split { qkv, gate } => {
                                push_w(qkv);
                                push_w(gate);
                            }
                        }
                        push_w(&g.ssm_out);
                    }
                    MixerLayerDev::Qsa(q) => {
                        push_w(&q.attn_q);
                        push_w(&q.attn_k);
                        push_w(&q.attn_v);
                    }
                }
            }
            let cnt = ptrs.len();
            let p_buf = ctx.alloc_bytes((cnt.max(1)) * 8)?;
            let l_buf = ctx.alloc_bytes((cnt.max(1)) * 8)?;
            if cnt > 0 {
                p_buf.upload_async(&ptrs, stream)?;
                l_buf.upload_async(&lens, stream)?;
            }
            d_ptrs.push(p_buf);
            d_lens.push(l_buf);
            counts.push(cnt);
        }
        let stream_l2pf = ctx.new_stream_low_priority()?;
        let ev_fork = ctx.new_event()?;
        let ev_join = ctx.new_event()?;
        Ok(Self {
            d_ptrs,
            d_lens,
            counts,
            stream_l2pf,
            ev_fork,
            ev_join,
        })
    }

    pub fn vram_bytes(&self) -> usize {
        self.d_ptrs.iter().map(CudaBuffer::bytes).sum::<usize>()
            + self.d_lens.iter().map(CudaBuffer::bytes).sum::<usize>()
    }
}

pub(crate) struct PrefillMacroVmm {
    pub range: CudaVmmRange,
    pub cap_tokens: usize,
    pub res_hc_off: usize,
    pub mixed_f32_off: usize,
    pub block_out_off: usize,
    pub borrowed_from_vcache: bool,
}

pub struct Qwen4Scratch {
    pub tok_ids: CudaBuffer,
    pub tok_emb: CudaBuffer,
    pub res_hc: CudaBuffer,
    pub xn_f32: CudaBuffer,
    pub xn_q8: CudaBuffer,
    pub x_f16: CudaBuffer,
    pub hc_lo_inj: CudaBuffer,
    pub hc_lo_f32: CudaBuffer,
    pub hc_lo_q8: CudaBuffer,
    pub hc_inj: CudaBuffer,
    pub hc_gate: CudaBuffer,
    pub mixed_f32: CudaBuffer,
    pub mixed_q8: CudaBuffer,
    pub block_out: CudaBuffer,
    pub qkv_buf: CudaBuffer,
    pub qkv_silu: CudaBuffer,
    pub z_buf: CudaBuffer,
    pub gdn_o: CudaBuffer,
    pub gdn_o_q8: CudaBuffer,
    pub beta_alpha_raw: CudaBuffer,
    pub beta_raw: CudaBuffer,
    pub alpha_raw: CudaBuffer,
    pub beta: CudaBuffer,
    pub g_decay: CudaBuffer,
    pub gdn_wy32_w: CudaBuffer,
    pub gdn_wy32_u: CudaBuffer,
    pub gdn_wy32_g_cs: CudaBuffer,
    pub gdn_wy32_qk: CudaBuffer,
    pub qsa_k: CudaBuffer,
    pub qsa_v: CudaBuffer,
    pub qsa_q_rot: CudaBuffer,
    pub qsa_gate: CudaBuffer,
    pub qsa_q_idx_raw: CudaBuffer,
    pub qsa_k_idx_raw: CudaBuffer,
    pub qsa_q_idx: CudaBuffer,
    pub qsa_idx_scores_a: CudaBuffer,
    pub qsa_group_blks: CudaBuffer,
    pub qsa_cell_ids: CudaBuffer,
    pub qsa_part_o: CudaBuffer,
    pub qsa_part_ml: CudaBuffer,
    pub ple_emb: CudaBuffer,
    pub ple_emb_q8: CudaBuffer,
    pub ple_val: CudaBuffer,
    pub router_logits: CudaBuffer,
    pub topk_ids: CudaBuffer,
    pub topk_wts: CudaBuffer,
    pub moe_desc: CudaBuffer,
    pub moe_groups: CudaBuffer,
    pub moe_mid_q8: CudaBuffer,
    pub moe_tmp_down: CudaBuffer,
    pub moe_tmp_g: CudaBuffer,
    pub moe_tmp_u: CudaBuffer,
    pub shexp_gate_sc: CudaBuffer,
    pub shexp_g: CudaBuffer,
    pub shexp_u: CudaBuffer,
    pub shexp_mid_q8: CudaBuffer,
    pub shexp_out: CudaBuffer,
    pub cpu_moe_out: CudaBuffer,
    pub fetch_moe_out: CudaBuffer,
    pub prefill_exp_x_f16: CudaBuffer,
    pub prefill_exp_g: CudaBuffer,
    pub prefill_exp_u: CudaBuffer,
    pub prefill_exp_mid_f16: CudaBuffer,
    pub prefill_exp_dn: CudaBuffer,
    pub prefill_tok_ids: CudaBuffer,
    pub prefill_tok_wts: CudaBuffer,
    pub w_f16: CudaBuffer,
    pub logits: CudaBuffer,
    pub argmax_part_max: CudaBuffer,
    pub argmax_part_sum: CudaBuffer,
    pub argmax_part_idx: CudaBuffer,
    pub compact_part_max: CudaBuffer,
    pub compact_part_sum: CudaBuffer,
    pub compact_part_ids: CudaBuffer,
    pub compact_part_vals: CudaBuffer,
    pub dflash2_taps: CudaBuffer,
    pub h_router_ids: CudaPinnedBuffer,
    pub h_router_wts: CudaPinnedBuffer,
    pub h_prefill_tok_ids: CudaPinnedBuffer,
    pub h_prefill_tok_wts: CudaPinnedBuffer,
    pub h_mixed_f32: CudaPinnedBuffer,
    pub h_cpu_moe_out: CudaMappedPinnedBuffer,
    pub h_moe_desc: CudaPinnedBuffer,
    pub h_moe_groups: CudaPinnedBuffer,
    pub h_ple_emb: CudaPinnedBuffer,
    pub h_logits: CudaPinnedBuffer,
    pub host_macro_cap: usize,
    pub(crate) held_macro_vmm: Option<PrefillMacroVmm>,
    pub(crate) prefill_hist_tokens: usize,
}

impl Qwen4Scratch {
    pub fn alloc(ctx: &CudaContext, cfg: &Qwen4Config, max_ctx: usize) -> Result<Self, String> {
        let m_macro = PREFILL_GPU_STATIC_MAX;
        let m_sub = PREFILL_SUBCHUNK;
        let m_exp = PREFILL_EXP_MAX_M;
        let d = cfg.n_embd;
        let hc = cfg.hc_mult;
        let hc_dim = cfg.hc_dim();
        let hc_lr = cfg.hc_low_rank;
        let conv_ch = cfg.gdn_conv_ch();
        let val_dim = cfg.gdn_val_dim();
        let h_v = cfg.ssm_time_step_rank;
        let h_q = cfg.n_head;
        let h_kv = cfg.n_head_kv;
        let head_d = cfg.n_embd_head_k;
        let q_full_dim = h_q * 2 * head_d;
        let q_rot_dim = h_q * head_d;
        let max_o_dim = val_dim.max(q_rot_dim);
        let max_f16_k = hc_dim.max(conv_ch).max(max_o_dim);
        let ff = cfg.n_ff_exp;
        let ff_sh = cfg.n_ff_shexp;
        let max_blocks = ((max_ctx + 3) / 4).max(1024);
        let n_wy32_chunks = (m_sub + GDN_WY32_CHUNK_SIZE - 1) / GDN_WY32_CHUNK_SIZE;
        let ple_host_bytes = if cfg.ple_layers.is_empty() {
            4096
        } else {
            m_macro * d * 4
        };

        Ok(Self {
            tok_ids: ctx.alloc_bytes(PREFILL_CHUNK_MAX * 4)?,
            tok_emb: ctx.alloc_bytes(m_sub * d * 4)?,
            res_hc: ctx.alloc_bytes(m_macro * hc_dim * 4)?,
            xn_f32: ctx.alloc_bytes(m_sub * hc_dim * 4)?,
            xn_q8: ctx.alloc_bytes(m_sub * (hc_dim / 32) * Q8_1_BLOCK_BYTES)?,
            x_f16: ctx.alloc_bytes(m_sub * max_f16_k * 2)?,
            hc_lo_inj: ctx.alloc_bytes(m_sub * (hc_lr + hc) * 4)?,
            hc_lo_f32: ctx.alloc_bytes(m_sub * hc_lr * 4)?,
            hc_lo_q8: ctx.alloc_bytes(m_sub * ((hc_lr + 31) / 32) * Q8_1_BLOCK_BYTES)?,
            hc_inj: ctx.alloc_bytes(PREFILL_CHUNK_MAX * hc * 4)?,
            hc_gate: ctx.alloc_bytes(m_sub * hc_dim * 4)?,
            mixed_f32: ctx.alloc_bytes(m_macro * d * 4)?,
            mixed_q8: ctx.alloc_bytes(m_sub * (d / 32) * Q8_1_BLOCK_BYTES)?,
            block_out: ctx.alloc_bytes(m_macro * d * 4)?,
            qkv_buf: ctx.alloc_bytes(m_sub * (conv_ch + val_dim).max(q_full_dim).max(hc_dim) * 4)?,
            qkv_silu: ctx.alloc_bytes(m_sub * conv_ch * 4)?,
            z_buf: ctx.alloc_bytes(m_sub * val_dim.max(q_rot_dim) * 4)?,
            gdn_o: ctx.alloc_bytes(m_sub * max_o_dim * 4)?,
            gdn_o_q8: ctx.alloc_bytes(m_sub * (max_o_dim / 32) * Q8_1_BLOCK_BYTES)?,
            beta_alpha_raw: ctx.alloc_bytes(m_sub * 2 * h_v * 4)?,
            beta_raw: ctx.alloc_bytes(m_sub * h_v * 4)?,
            alpha_raw: ctx.alloc_bytes(m_sub * h_v * 4)?,
            beta: ctx.alloc_bytes(m_sub * h_v * 4)?,
            g_decay: ctx.alloc_bytes(m_sub * h_v * 4)?,
            gdn_wy32_w: ctx.alloc_bytes(n_wy32_chunks * h_v * 32 * 128 * 4)?,
            gdn_wy32_u: ctx.alloc_bytes(n_wy32_chunks * h_v * 32 * 128 * 4)?,
            gdn_wy32_g_cs: ctx.alloc_bytes(n_wy32_chunks * h_v * 32 * 4)?,
            gdn_wy32_qk: ctx.alloc_bytes(n_wy32_chunks * h_v * 32 * 32 * 4)?,
            qsa_k: ctx.alloc_bytes(m_sub * h_kv * head_d * 4)?,
            qsa_v: ctx.alloc_bytes(m_sub * h_kv * head_d * 4)?,
            qsa_q_rot: ctx.alloc_bytes(m_sub * q_rot_dim * 4)?,
            qsa_gate: ctx.alloc_bytes(m_sub * q_rot_dim * 4)?,
            qsa_q_idx_raw: ctx.alloc_bytes(m_sub * cfg.indexer_head_count * cfg.indexer_key_length * 4)?,
            qsa_k_idx_raw: ctx.alloc_bytes(m_sub * cfg.indexer_key_length * 4)?,
            qsa_q_idx: ctx.alloc_bytes(m_sub * cfg.indexer_head_count * cfg.indexer_key_length * 4)?,
            qsa_idx_scores_a: ctx.alloc_bytes(
                (128usize.saturating_mul(max_blocks).saturating_mul(4))
                    .min(32 * 1024 * 1024)
                    .max(QSA_IDX_BATCH * max_blocks * 4),
            )?,
            qsa_group_blks: ctx.alloc_bytes(m_sub * 512 * 4)?,
            qsa_cell_ids: ctx.alloc_bytes(DECODE_BATCH_MAX * QSA_TOPK_MAX_CELLS * 4)?,
            qsa_part_o: ctx.alloc_bytes(h_q * QSA_DECODE_MAX_SPLITS * head_d * 4)?,
            qsa_part_ml: ctx.alloc_bytes(h_q * QSA_DECODE_MAX_SPLITS * 2 * 4)?,
            ple_emb: ctx.alloc_bytes(m_sub * d * 4)?,
            ple_emb_q8: ctx.alloc_bytes(m_sub * (d / 32) * Q8_1_BLOCK_BYTES)?,
            ple_val: ctx.alloc_bytes(m_sub * d * 4)?,
            router_logits: ctx.alloc_bytes(m_sub * cfg.n_expert * 4)?,
            topk_ids: ctx.alloc_bytes(PREFILL_CHUNK_MAX * cfg.n_expert_used * 4)?,
            topk_wts: ctx.alloc_bytes(PREFILL_CHUNK_MAX * cfg.n_expert_used * 4)?,
            moe_desc: ctx.alloc_bytes(core::mem::size_of::<MoeTopKDesc>())?,
            moe_groups: ctx.alloc_bytes(MOE_GROUP_MAX * core::mem::size_of::<MoeGroupDesc>())?,
            moe_mid_q8: ctx.alloc_bytes(MOE_GROUP_MID_MAX * (ff / 32) * Q8_1_BLOCK_BYTES)?,
            moe_tmp_down: ctx.alloc_bytes(16 * d * 4)?,
            moe_tmp_g: ctx.alloc_bytes(DECODE_BATCH_MAX * ff * 4)?,
            moe_tmp_u: ctx.alloc_bytes(DECODE_BATCH_MAX * ff * 4)?,
            shexp_gate_sc: ctx.alloc_bytes(m_sub * 4)?,
            shexp_g: ctx.alloc_bytes(m_sub * ff_sh * 4)?,
            shexp_u: ctx.alloc_bytes(m_sub * ff_sh * 4)?,
            shexp_mid_q8: ctx.alloc_bytes(m_sub * (ff_sh / 32) * Q8_1_BLOCK_BYTES)?,
            shexp_out: ctx.alloc_bytes(m_sub * d * 4)?,
            cpu_moe_out: ctx.alloc_bytes(m_sub * d * 4)?,
            fetch_moe_out: ctx.alloc_bytes(DECODE_BATCH_MAX * d * 4)?,
            prefill_exp_x_f16: ctx.alloc_bytes(m_exp * d * 2)?,
            prefill_exp_g: ctx.alloc_bytes(m_exp * ff * 4)?,
            prefill_exp_u: ctx.alloc_bytes(m_exp * ff * 4)?,
            prefill_exp_mid_f16: ctx.alloc_bytes(m_exp * ff * 2)?,
            prefill_exp_dn: ctx.alloc_bytes(m_exp * d * 4)?,
            prefill_tok_ids: ctx.alloc_bytes(PREFILL_CHUNK_MAX * cfg.n_expert_used * 4)?,
            prefill_tok_wts: ctx.alloc_bytes(PREFILL_CHUNK_MAX * cfg.n_expert_used * 4)?,
            w_f16: ctx.alloc_bytes(W_F16_SCRATCH_ELEMS * 2)?,
            logits: ctx.alloc_bytes(DECODE_BATCH_MAX * cfg.vocab_size * 4)?,
            argmax_part_max: ctx.alloc_bytes(ARGMAX_PARTS * 4)?,
            argmax_part_sum: ctx.alloc_bytes(ARGMAX_PARTS * 4)?,
            argmax_part_idx: ctx.alloc_bytes(ARGMAX_PARTS * 4)?,
            compact_part_max: ctx.alloc_bytes(DECODE_BATCH_MAX * COMPACT_LOGITS_PARTS * 4)?,
            compact_part_sum: ctx.alloc_bytes(DECODE_BATCH_MAX * COMPACT_LOGITS_PARTS * 4)?,
            compact_part_ids: ctx.alloc_bytes(
                DECODE_BATCH_MAX * COMPACT_LOGITS_PARTS * COMPACT_LOGITS_TOP_K * 4,
            )?,
            compact_part_vals: ctx.alloc_bytes(
                DECODE_BATCH_MAX * COMPACT_LOGITS_PARTS * COMPACT_LOGITS_TOP_K * 4,
            )?,
            dflash2_taps: ctx.alloc_bytes(DECODE_BATCH_MAX * DFLASH2_TAP_LAYERS.len() * d * 4)?,
            h_router_ids: ctx.alloc_pinned_bytes(m_macro * cfg.n_expert_used * 4)?,
            h_router_wts: ctx.alloc_pinned_bytes(m_macro * cfg.n_expert_used * 4)?,
            h_prefill_tok_ids: ctx.alloc_pinned_bytes(m_macro * cfg.n_expert_used * 4)?,
            h_prefill_tok_wts: ctx.alloc_pinned_bytes(m_macro * cfg.n_expert_used * 4)?,
            h_mixed_f32: ctx.alloc_pinned_bytes(m_macro * d * 4)?,
            h_cpu_moe_out: ctx.alloc_mapped_pinned_bytes(m_macro * d * 4)?,
            h_moe_desc: ctx.alloc_pinned_bytes(core::mem::size_of::<MoeTopKDesc>())?,
            h_moe_groups: ctx.alloc_pinned_bytes(MOE_GROUP_MAX * core::mem::size_of::<MoeGroupDesc>())?,
            h_ple_emb: ctx.alloc_pinned_bytes(ple_host_bytes)?,
            h_logits: ctx.alloc_pinned_bytes(DECODE_BATCH_MAX * cfg.vocab_size * 4)?,
            host_macro_cap: m_macro,
            held_macro_vmm: None,
            prefill_hist_tokens: 0,
        })
    }

    pub fn ensure_host_macro_cap(
        &mut self,
        ctx: &CudaContext,
        cfg: &Qwen4Config,
        need: usize,
    ) -> Result<(), String> {
        let want = need.min(PREFILL_CHUNK_MAX);
        if want <= self.host_macro_cap {
            return Ok(());
        }
        let d = cfg.n_embd;
        let k_top = cfg.n_expert_used;
        self.h_router_ids = ctx.alloc_pinned_bytes(want * k_top * 4)?;
        self.h_router_wts = ctx.alloc_pinned_bytes(want * k_top * 4)?;
        self.h_prefill_tok_ids = ctx.alloc_pinned_bytes(want * k_top * 4)?;
        self.h_prefill_tok_wts = ctx.alloc_pinned_bytes(want * k_top * 4)?;
        self.h_mixed_f32 = ctx.alloc_pinned_bytes(want * d * 4)?;
        self.h_cpu_moe_out = ctx.alloc_mapped_pinned_bytes(want * d * 4)?;
        if !cfg.ple_layers.is_empty() {
            self.h_ple_emb = ctx.alloc_pinned_bytes(want * d * 4)?;
        }
        self.host_macro_cap = want;
        Ok(())
    }

    pub fn vram_bytes(&self) -> usize {
        self.tok_ids.bytes()
            + self.tok_emb.bytes()
            + self.res_hc.bytes()
            + self.xn_f32.bytes()
            + self.xn_q8.bytes()
            + self.x_f16.bytes()
            + self.hc_lo_inj.bytes()
            + self.hc_lo_f32.bytes()
            + self.hc_lo_q8.bytes()
            + self.hc_inj.bytes()
            + self.hc_gate.bytes()
            + self.mixed_f32.bytes()
            + self.mixed_q8.bytes()
            + self.block_out.bytes()
            + self.qkv_buf.bytes()
            + self.qkv_silu.bytes()
            + self.z_buf.bytes()
            + self.gdn_o.bytes()
            + self.gdn_o_q8.bytes()
            + self.beta_alpha_raw.bytes()
            + self.beta_raw.bytes()
            + self.alpha_raw.bytes()
            + self.beta.bytes()
            + self.g_decay.bytes()
            + self.gdn_wy32_w.bytes()
            + self.gdn_wy32_u.bytes()
            + self.gdn_wy32_g_cs.bytes()
            + self.gdn_wy32_qk.bytes()
            + self.qsa_k.bytes()
            + self.qsa_v.bytes()
            + self.qsa_q_rot.bytes()
            + self.qsa_gate.bytes()
            + self.qsa_q_idx_raw.bytes()
            + self.qsa_k_idx_raw.bytes()
            + self.qsa_q_idx.bytes()
            + self.qsa_idx_scores_a.bytes()
            + self.qsa_group_blks.bytes()
            + self.qsa_cell_ids.bytes()
            + self.qsa_part_o.bytes()
            + self.qsa_part_ml.bytes()
            + self.ple_emb.bytes()
            + self.ple_emb_q8.bytes()
            + self.ple_val.bytes()
            + self.router_logits.bytes()
            + self.topk_ids.bytes()
            + self.topk_wts.bytes()
            + self.moe_desc.bytes()
            + self.moe_groups.bytes()
            + self.moe_mid_q8.bytes()
            + self.moe_tmp_down.bytes()
            + self.moe_tmp_g.bytes()
            + self.moe_tmp_u.bytes()
            + self.shexp_gate_sc.bytes()
            + self.shexp_g.bytes()
            + self.shexp_u.bytes()
            + self.shexp_mid_q8.bytes()
            + self.shexp_out.bytes()
            + self.cpu_moe_out.bytes()
            + self.fetch_moe_out.bytes()
            + self.prefill_exp_x_f16.bytes()
            + self.prefill_exp_g.bytes()
            + self.prefill_exp_u.bytes()
            + self.prefill_exp_mid_f16.bytes()
            + self.prefill_exp_dn.bytes()
            + self.prefill_tok_ids.bytes()
            + self.prefill_tok_wts.bytes()
            + self.w_f16.bytes()
            + self.logits.bytes()
            + self.argmax_part_max.bytes()
            + self.argmax_part_sum.bytes()
            + self.argmax_part_idx.bytes()
            + self.compact_part_max.bytes()
            + self.compact_part_sum.bytes()
            + self.compact_part_ids.bytes()
            + self.compact_part_vals.bytes()
            + self.dflash2_taps.bytes()
    }
}

pub struct Kernels {
    pub quantize_q8_1: CudaFunction,
    pub f32_to_f16: CudaFunction,
    pub add_inplace: CudaFunction,
    pub scale_inplace: CudaFunction,
    pub split_rows_f32: CudaFunction,
    pub gather_rows_f32_to_f16: CudaFunction,
    pub scatter_add_rows_f32: CudaFunction,
    pub swiglu_f32: CudaFunction,
    pub swiglu_f32_to_f16: CudaFunction,
    pub swiglu_q8_1: CudaFunction,
    pub rms_norm_f32: CudaFunction,
    pub embed_repeat_hc4_f32: CudaFunction,
    pub embed_gather_rows_f32: CudaFunction,
    pub hc_grouped_rmsnorm_q8_1: CudaFunction,
    pub hc_silu_scale_split: CudaFunction,
    pub hc_mix_q8_1: CudaFunction,
    pub hc_combine_inplace: CudaFunction,
    pub hc_combine_grouped_rmsnorm_q8_1: CudaFunction,
    pub ple_norm_dot_gate: CudaFunction,
    pub ple_dilated_conv_add: CudaFunction,
    pub gdn_conv1d_silu: CudaFunction,
    pub gdn_l2norm_qk_and_gates: CudaFunction,
    pub gdn_state_update_step: CudaFunction,
    pub gdn_wy_prep_chunk: CudaFunction,
    pub gdn_wy_tri_inv_64: CudaFunction,
    pub gdn_wy_scale_for_state: CudaFunction,
    pub gdn_wy_mask_qk_decay: CudaFunction,
    pub gdn_wy_sub_to_f16: CudaFunction,
    pub gdn_wy_finish_chunk: CudaFunction,
    pub gdn_gated_rmsnorm_q8_1: CudaFunction,
    pub qsa_prep_qkv_write_q8: CudaFunction,
    pub qsa_idx_prep_q_and_pool_k: CudaFunction,
    pub qsa_idx_score_blocks: CudaFunction,
    pub qsa_idx_topk_pass1: CudaFunction,
    pub qsa_idx_topk_expand: CudaFunction,
    pub qsa_idx_score_blocks_batch: CudaFunction,
    pub qsa_idx_topk_pass1_batch: CudaFunction,
    pub qsa_idx_topk_blks_batch: CudaFunction,
    pub qsa_decode_q8_splitk: CudaFunction,
    pub qsa_split_reduce_gate_q8: CudaFunction,
    pub qsa_apply_gate_f32: CudaFunction,
    pub qsa_dequant_kv_tile_f16: CudaFunction,
    pub qsa_dequant_kv_indexed_f16: CudaFunction,
    pub qsa_prefill_softmax_tile: CudaFunction,
    pub qsa_prefill_softmax_tile_masked: CudaFunction,
    pub qsa_prefill_finish_gate: CudaFunction,
    pub mtp_prep_eh: CudaFunction,
    pub moe_route_softmax_topk: CudaFunction,
    pub moe_build_resident_topk_desc: CudaFunction,
    pub moe_reduce_add_shexp: CudaFunction,
    pub shexp_gate_add_mt: CudaFunction,
    pub gemv_f32: CudaFunction,
    pub gemv_f16: CudaFunction,
    pub gemv_bf16: CudaFunction,
    pub gemv_bf16_m1_row1: CudaFunction,
    pub gemv_bf16_m1_sub8: CudaFunction,
    pub gemv_bf16_m1_w4: CudaFunction,
    pub gemv_q8_0: CudaFunction,
    pub gemv_q8_0_soa: CudaFunction,
    pub gemv_q4_k: CudaFunction,
    pub gemv_q4_k_m1: CudaFunction,
    pub gemv_q5_k: CudaFunction,
    pub gemv_q5_k_m1: CudaFunction,
    pub gemv_q6_k: CudaFunction,
    pub gemv_q6_k_m1: CudaFunction,
    pub gemv_iq4_nl: CudaFunction,
    pub gemv_q2_0: CudaFunction,
    pub gemv_iq4_xs: CudaFunction,
    pub gemv_iq4_xs_m1: CudaFunction,
    pub gemv_iq3_s: CudaFunction,
    pub gemv_iq3_xxs: CudaFunction,
    pub gemv_iq2_s: CudaFunction,
    pub gemv_iq2_xs: CudaFunction,
    pub gemv_iq2_xxs: CudaFunction,
    pub gemv_iq1_m: CudaFunction,
    pub dequant_bf16_f16: CudaFunction,
    pub dequant_q8_0_f16: CudaFunction,
    pub dequant_q8_0_soa_f16: CudaFunction,
    pub dequant_q4_k_f16: CudaFunction,
    pub dequant_q5_k_f16: CudaFunction,
    pub dequant_q6_k_f16: CudaFunction,
    pub dequant_iq4_nl_f16: CudaFunction,
    pub dequant_q2_0_f16: CudaFunction,
    pub dequant_iq4_xs_f16: CudaFunction,
    pub dequant_iq3_s_f16: CudaFunction,
    pub dequant_iq3_xxs_f16: CudaFunction,
    pub dequant_iq2_s_f16: CudaFunction,
    pub dequant_iq2_xs_f16: CudaFunction,
    pub dequant_iq2_xxs_f16: CudaFunction,
    pub dequant_iq1_m_f16: CudaFunction,
    pub repack_iq3_s_soa16: CudaFunction,
    pub repack_iq4_xs_soa16: CudaFunction,
    pub repack_iq4_nl_soa16: CudaFunction,
    pub repack_q2_0_soa16: CudaFunction,
    pub repack_iq2_s_soa16: CudaFunction,
    pub repack_iq3_xxs_soa16: CudaFunction,
    pub repack_iq2_xs_soa16: CudaFunction,
    pub repack_iq2_xxs_soa16: CudaFunction,
    pub repack_iq1_m_soa16: CudaFunction,
    pub moe_topk_iq3_s_gu: CudaFunction,
    pub moe_topk_iq3_s_dn: CudaFunction,
    pub moe_grouped_iq3_s_gu: CudaFunction,
    pub moe_grouped_iq3_s_dn: CudaFunction,
    pub dequant_iq3_s_soa16_f16: CudaFunction,
    pub moe_topk_iq4_xs_gu: CudaFunction,
    pub moe_topk_iq4_xs_dn: CudaFunction,
    pub moe_grouped_iq4_xs_gu: CudaFunction,
    pub moe_grouped_iq4_xs_dn: CudaFunction,
    pub dequant_iq4_xs_soa16_f16: CudaFunction,
    pub moe_topk_iq4_nl_gu: CudaFunction,
    pub moe_topk_iq4_nl_dn: CudaFunction,
    pub moe_grouped_iq4_nl_gu: CudaFunction,
    pub moe_grouped_iq4_nl_dn: CudaFunction,
    pub dequant_iq4_nl_soa16_f16: CudaFunction,
    pub moe_topk_q2_0_gu: CudaFunction,
    pub moe_topk_q2_0_dn: CudaFunction,
    pub moe_grouped_q2_0_gu: CudaFunction,
    pub moe_grouped_q2_0_dn: CudaFunction,
    pub dequant_q2_0_soa16_f16: CudaFunction,
    pub moe_topk_iq2_s_gu: CudaFunction,
    pub moe_topk_iq2_s_dn: CudaFunction,
    pub moe_grouped_iq2_s_gu: CudaFunction,
    pub moe_grouped_iq2_s_dn: CudaFunction,
    pub dequant_iq2_s_soa16_f16: CudaFunction,
    pub moe_topk_iq3_xxs_gu: CudaFunction,
    pub moe_topk_iq3_xxs_dn: CudaFunction,
    pub moe_grouped_iq3_xxs_gu: CudaFunction,
    pub moe_grouped_iq3_xxs_dn: CudaFunction,
    pub dequant_iq3_xxs_soa16_f16: CudaFunction,
    pub moe_topk_iq2_xs_gu: CudaFunction,
    pub moe_topk_iq2_xs_dn: CudaFunction,
    pub moe_grouped_iq2_xs_gu: CudaFunction,
    pub moe_grouped_iq2_xs_dn: CudaFunction,
    pub dequant_iq2_xs_soa16_f16: CudaFunction,
    pub moe_topk_iq2_xxs_gu: CudaFunction,
    pub moe_topk_iq2_xxs_dn: CudaFunction,
    pub moe_grouped_iq2_xxs_gu: CudaFunction,
    pub moe_grouped_iq2_xxs_dn: CudaFunction,
    pub dequant_iq2_xxs_soa16_f16: CudaFunction,
    pub moe_topk_iq1_m_gu: CudaFunction,
    pub moe_topk_iq1_m_dn: CudaFunction,
    pub moe_grouped_iq1_m_gu: CudaFunction,
    pub moe_grouped_iq1_m_dn: CudaFunction,
    pub dequant_iq1_m_soa16_f16: CudaFunction,
    pub copy_i32_from_mapped: CudaFunction,
    pub copy_f32_from_mapped: CudaFunction,
    pub doorbell_publish_res: CudaFunction,
    pub doorbell_wait: CudaFunction,
    pub add_from_mapped_if_miss: CudaFunction,
    pub moe_reduce_add_shexp_desc: CudaFunction,
    pub l2_prefetch_ptrs: CudaFunction,
    pub hc_up_mix_bf16_q8_1_m1: CudaFunction,
    pub hc_up_mix_q8_0_q8_1_m1: CudaFunction,
    pub gdn_conv1d_silu_l2_gates_m1: CudaFunction,
    pub gdn_step_norm_gate_q8_m1: CudaFunction,
    pub gemv_q2_0_m1: CudaFunction,
    pub fwht256_inplace: CudaFunction,
    pub gdn_chunk_prep_32: CudaFunction,
    pub gdn_chunk_scan_32: CudaFunction,
    pub qsa_prep_qkv_write_q8_step: CudaFunction,
    pub qsa_idx_prep_q_and_pool_k_step: CudaFunction,
    pub qsa_idx_score_blocks_step: CudaFunction,
    pub qsa_idx_topk_sample_batch: CudaFunction,
    pub qsa_idx_topk_sample_step: CudaFunction,
    pub kv_clock_resolve: CudaFunction,
    pub kv_clock_resolve_blks: CudaFunction,
    pub kv_clock_copy: CudaFunction,
    pub qsa_decode_q8_gqa_splitk: CudaFunction,
    pub qsa_prompt_attn_tc_sm75: CudaFunction,
    pub qsa_idx_score_blocks_tc_sm75: CudaFunction,
    pub hc_up_mix_q8_0_q8_1_mt: CudaFunction,
    pub moe_build_resident_groups: CudaFunction,
    pub argmax_top1_prob_s1: CudaFunction,
    pub argmax_top1_prob_s2: CudaFunction,
    pub hc_down_inject_silu_bf16_m1: CudaFunction,
    pub hc_down_inject_silu_q8_0_soa_m1: CudaFunction,
    pub hc_mean_tap_f32: CudaFunction,
    pub doorbell_publish_res_mt: CudaFunction,
    pub add_from_mapped_if_miss_mt: CudaFunction,
    pub gather_rows_f32_to_q8_1: CudaFunction,
    pub moe_tc_i8_iq3_s_gu: CudaFunction,
    pub moe_tc_i8_iq3_s_dn: CudaFunction,
    pub moe_tc_i8_iq3_xxs_gu: CudaFunction,
    pub moe_tc_i8_iq3_xxs_dn: CudaFunction,
    pub moe_tc_i8_iq2_s_gu: CudaFunction,
    pub moe_tc_i8_iq2_s_dn: CudaFunction,
    pub moe_tc_i8_iq2_xs_gu: CudaFunction,
    pub moe_tc_i8_iq2_xs_dn: CudaFunction,
    pub moe_tc_i8_iq2_xxs_gu: CudaFunction,
    pub moe_tc_i8_iq2_xxs_dn: CudaFunction,
    pub moe_tc_i8_iq4_xs_gu: CudaFunction,
    pub moe_tc_i8_iq4_xs_dn: CudaFunction,
    pub moe_tc_i8_iq4_nl_gu: CudaFunction,
    pub moe_tc_i8_iq4_nl_dn: CudaFunction,
    pub moe_tc_i8_q2_0_gu: CudaFunction,
    pub moe_tc_i8_q2_0_dn: CudaFunction,
    pub dflash2_gemv_q4_0_soa: CudaFunction,
    pub dflash2_fc_part_q4_0_soa: CudaFunction,
    pub dflash2_fc_part_q8_0_soa: CudaFunction,
    pub dflash2_fc_part_f32: CudaFunction,
    pub dflash2_rmsnorm_q8_1: CudaFunction,
    pub dflash2_conv_prep_q8_1: CudaFunction,
    pub dflash2_conv_finish_add: CudaFunction,
    pub dflash2_ctx_kv_write_f16: CudaFunction,
    pub dflash2_qk_norm_rope: CudaFunction,
    pub dflash2_sw_gqa_attn: CudaFunction,
    pub dflash2_sw_gqa_attn_indexed: CudaFunction,
    pub dflash2_pack_log_q8_0: CudaFunction,
    pub dflash2_unpack_log_q8_0: CudaFunction,
    pub dflash2_head_subset_f32: CudaFunction,
    pub dflash2_head_subset_f16: CudaFunction,
    pub dflash2_head_subset_bf16: CudaFunction,
    pub dflash2_head_subset_q8_0: CudaFunction,
    pub dflash2_head_subset_q8_0_soa: CudaFunction,
    pub dflash2_head_subset_q4_k: CudaFunction,
    pub dflash2_head_subset_q5_k: CudaFunction,
    pub dflash2_head_subset_q6_k: CudaFunction,
    pub dflash2_head_subset_iq4_nl: CudaFunction,
    pub dflash2_head_subset_iq4_xs: CudaFunction,
    pub dflash2_topk_s1: CudaFunction,
    pub dflash2_topk_s2: CudaFunction,
    pub dflash2_select_path: CudaFunction,
    pub dflash2_select_path_shortlist: CudaFunction,
    pub ple_dilated_conv_add_segs: CudaFunction,
    pub gdn_conv1d_silu_segs: CudaFunction,
    pub gdn_save_gates_segs: CudaFunction,
    pub save_res_hc_segs: CudaFunction,
    pub gdn_window_verify_segs: CudaFunction,
    pub gdn_commit_conv_l2_layers: CudaFunction,
    pub gdn_commit_state_layers: CudaFunction,
    pub spec_commit_ple_qsa_layers: CudaFunction,
    pub qsa_prep_qkv_write_q8_segs: CudaFunction,
    pub qsa_idx_prep_q_and_pool_k_segs: CudaFunction,
    pub qsa_idx_score_blocks_segs: CudaFunction,
    pub qsa_idx_topk_sample_segs: CudaFunction,
    pub qsa_idx_topk_part_s1: CudaFunction,
    pub qsa_idx_topk_part_merge: CudaFunction,
    pub qsa_decode_q8_gqa_splitk_batched: CudaFunction,
    pub qsa_split_reduce_gate_q8_batched: CudaFunction,
    pub logits_topk64_z_s1: CudaFunction,
    pub logits_topk64_z_s2: CudaFunction,
    pub add_from_mapped_and_fetch_mt: CudaFunction,
    pub add_from_mapped_and_fetch_m1: CudaFunction,
    pub swiglu_interleaved_f32_to_f16: CudaFunction,
    pub dequant_r4_f16_iq3_s: CudaFunction,
    pub dequant_r4_f16_iq3_xxs: CudaFunction,
    pub dequant_r4_f16_iq2_s: CudaFunction,
    pub dequant_r4_f16_iq2_xs: CudaFunction,
    pub dequant_r4_f16_iq2_xxs: CudaFunction,
    pub dequant_r4_f16_iq1_m: CudaFunction,
    pub dequant_r4_f16_iq4_xs: CudaFunction,
    pub dequant_r4_f16_iq4_nl: CudaFunction,
    pub dequant_r4_f16_q2_0: CudaFunction,
    pub repack_r4_to_soa16_iq3_s: CudaFunction,
    pub repack_r4_to_soa16_iq3_xxs: CudaFunction,
    pub repack_r4_to_soa16_iq2_s: CudaFunction,
    pub repack_r4_to_soa16_iq2_xs: CudaFunction,
    pub repack_r4_to_soa16_iq2_xxs: CudaFunction,
    pub repack_r4_to_soa16_iq1_m: CudaFunction,
    pub repack_r4_to_soa16_iq4_xs: CudaFunction,
    pub repack_r4_to_soa16_iq4_nl: CudaFunction,
    pub repack_r4_to_soa16_q2_0: CudaFunction,
    pub dot_vec_f32: CudaFunction,
    pub dot_vec_bf16: CudaFunction,
    pub dot_vec_f16: CudaFunction,
    pub gather_rows_f32: CudaFunction,
    pub gdn_chunk_scan_32_v32: CudaFunction,
}

impl Kernels {
    pub fn load(m: &CudaModule) -> Result<Self, String> {
        let qsa_idx_topk_sample_batch = m.function("k_qsa_idx_topk_sample_batch")?;
        let qsa_idx_topk_sample_step = m.function("k_qsa_idx_topk_sample_step")?;
        let qsa_idx_topk_sample_segs = m.function("k_qsa_idx_topk_sample_segs")?;
        let qsa_prompt_attn_tc_sm75 = m.function("k_qsa_prompt_attn_tc_sm75")?;
        let _ = qsa_idx_topk_sample_batch.set_max_dynamic_shared_bytes(24_576);
        let _ = qsa_idx_topk_sample_step.set_max_dynamic_shared_bytes(24_576);
        let _ = qsa_idx_topk_sample_segs.set_max_dynamic_shared_bytes(24_576);
        let _ = qsa_prompt_attn_tc_sm75.set_max_dynamic_shared_bytes(24_576);
        Ok(Self {
            quantize_q8_1: m.function("k_quantize_q8_1")?,
            f32_to_f16: m.function("k_f32_to_f16")?,
            add_inplace: m.function("k_add_inplace")?,
            scale_inplace: m.function("k_scale_inplace")?,
            split_rows_f32: m.function("k_split_rows_f32")?,
            gather_rows_f32_to_f16: m.function("k_gather_rows_f32_to_f16")?,
            scatter_add_rows_f32: m.function("k_scatter_add_rows_f32")?,
            swiglu_f32: m.function("k_swiglu_f32")?,
            swiglu_f32_to_f16: m.function("k_swiglu_f32_to_f16")?,
            swiglu_q8_1: m.function("k_swiglu_q8_1")?,
            rms_norm_f32: m.function("k_rms_norm_f32")?,
            embed_repeat_hc4_f32: m.function("k_embed_repeat_hc4_f32")?,
            embed_gather_rows_f32: m.function("k_embed_gather_rows_f32")?,
            hc_grouped_rmsnorm_q8_1: m.function("k_hc_grouped_rmsnorm_q8_1")?,
            hc_silu_scale_split: m.function("k_hc_silu_scale_split")?,
            hc_mix_q8_1: m.function("k_hc_mix_q8_1")?,
            hc_combine_inplace: m.function("k_hc_combine_inplace")?,
            hc_combine_grouped_rmsnorm_q8_1: m.function("k_hc_combine_grouped_rmsnorm_q8_1")?,
            ple_norm_dot_gate: m.function("k_ple_norm_dot_gate")?,
            ple_dilated_conv_add: m.function("k_ple_dilated_conv_add")?,
            gdn_conv1d_silu: m.function("k_gdn_conv1d_silu")?,
            gdn_l2norm_qk_and_gates: m.function("k_gdn_l2norm_qk_and_gates")?,
            gdn_state_update_step: m.function("k_gdn_state_update_step")?,
            gdn_wy_prep_chunk: m.function("k_gdn_wy_prep_chunk")?,
            gdn_wy_tri_inv_64: m.function("k_gdn_wy_tri_inv_64")?,
            gdn_wy_scale_for_state: m.function("k_gdn_wy_scale_for_state")?,
            gdn_wy_mask_qk_decay: m.function("k_gdn_wy_mask_qk_decay")?,
            gdn_wy_sub_to_f16: m.function("k_gdn_wy_sub_to_f16")?,
            gdn_wy_finish_chunk: m.function("k_gdn_wy_finish_chunk")?,
            gdn_gated_rmsnorm_q8_1: m.function("k_gdn_gated_rmsnorm_q8_1")?,
            qsa_prep_qkv_write_q8: m.function("k_qsa_prep_qkv_write_q8")?,
            qsa_idx_prep_q_and_pool_k: m.function("k_qsa_idx_prep_q_and_pool_k")?,
            qsa_idx_score_blocks: m.function("k_qsa_idx_score_blocks")?,
            qsa_idx_topk_pass1: m.function("k_qsa_idx_topk_pass1")?,
            qsa_idx_topk_expand: m.function("k_qsa_idx_topk_expand")?,
            qsa_idx_score_blocks_batch: m.function("k_qsa_idx_score_blocks_batch")?,
            qsa_idx_topk_pass1_batch: m.function("k_qsa_idx_topk_pass1_batch")?,
            qsa_idx_topk_blks_batch: m.function("k_qsa_idx_topk_blks_batch")?,
            qsa_decode_q8_splitk: m.function("k_qsa_decode_q8_splitk")?,
            qsa_split_reduce_gate_q8: m.function("k_qsa_split_reduce_gate_q8")?,
            qsa_apply_gate_f32: m.function("k_qsa_apply_gate_f32")?,
            qsa_dequant_kv_tile_f16: m.function("k_qsa_dequant_kv_tile_f16")?,
            qsa_dequant_kv_indexed_f16: m.function("k_qsa_dequant_kv_indexed_f16")?,
            qsa_prefill_softmax_tile: m.function("k_qsa_prefill_softmax_tile")?,
            qsa_prefill_softmax_tile_masked: m.function("k_qsa_prefill_softmax_tile_masked")?,
            qsa_prefill_finish_gate: m.function("k_qsa_prefill_finish_gate")?,
            mtp_prep_eh: m.function("k_mtp_prep_eh")?,
            moe_route_softmax_topk: m.function("k_moe_route_softmax_topk")?,
            moe_build_resident_topk_desc: m.function("k_moe_build_resident_topk_desc")?,
            moe_reduce_add_shexp: m.function("k_moe_reduce_add_shexp")?,
            shexp_gate_add_mt: m.function("k_shexp_gate_add_mt")?,
            gemv_f32: m.function("k_gemv_f32_f32")?,
            gemv_f16: m.function("k_gemv_f16_f32")?,
            gemv_bf16: m.function("k_gemv_bf16_f32")?,
            gemv_bf16_m1_row1: m.function("k_gemv_bf16_f32_m1_row1")?,
            gemv_bf16_m1_sub8: m.function("k_gemv_bf16_f32_m1_sub8")?,
            gemv_bf16_m1_w4: m.function("k_gemv_bf16_f32_m1_w4")?,
            gemv_q8_0: m.function("k_gemv_q8_0_q8_1")?,
            gemv_q8_0_soa: m.function("k_gemv_q8_0_soa_q8_1")?,
            gemv_q4_k: m.function("k_gemv_q4_k_q8_1")?,
            gemv_q4_k_m1: m.function("k_gemv_q4_k_q8_1_m1")?,
            gemv_q5_k: m.function("k_gemv_q5_k_q8_1")?,
            gemv_q5_k_m1: m.function("k_gemv_q5_k_q8_1_m1")?,
            gemv_q6_k: m.function("k_gemv_q6_k_q8_1")?,
            gemv_q6_k_m1: m.function("k_gemv_q6_k_q8_1_m1")?,
            gemv_iq4_nl: m.function("k_gemv_iq4_nl_q8_1")?,
            gemv_q2_0: m.function("k_gemv_q2_0_q8_1")?,
            gemv_iq4_xs: m.function("k_gemv_iq4_xs_q8_1")?,
            gemv_iq4_xs_m1: m.function("k_gemv_iq4_xs_q8_1_m1")?,
            gemv_iq3_s: m.function("k_gemv_iq3_s_q8_1")?,
            gemv_iq3_xxs: m.function("k_gemv_iq3_xxs_q8_1")?,
            gemv_iq2_s: m.function("k_gemv_iq2_s_q8_1")?,
            gemv_iq2_xs: m.function("k_gemv_iq2_xs_q8_1")?,
            gemv_iq2_xxs: m.function("k_gemv_iq2_xxs_q8_1")?,
            gemv_iq1_m: m.function("k_gemv_iq1_m_q8_1")?,
            dequant_bf16_f16: m.function("k_dequant_bf16_f16")?,
            dequant_q8_0_f16: m.function("k_dequant_q8_0_f16")?,
            dequant_q8_0_soa_f16: m.function("k_dequant_q8_0_soa_f16")?,
            dequant_q4_k_f16: m.function("k_dequant_q4_k_f16")?,
            dequant_q5_k_f16: m.function("k_dequant_q5_k_f16")?,
            dequant_q6_k_f16: m.function("k_dequant_q6_k_f16")?,
            dequant_iq4_nl_f16: m.function("k_dequant_iq4_nl_f16")?,
            dequant_q2_0_f16: m.function("k_dequant_q2_0_f16")?,
            dequant_iq4_xs_f16: m.function("k_dequant_iq4_xs_f16")?,
            dequant_iq3_s_f16: m.function("k_dequant_iq3_s_f16")?,
            dequant_iq3_xxs_f16: m.function("k_dequant_iq3_xxs_f16")?,
            dequant_iq2_s_f16: m.function("k_dequant_iq2_s_f16")?,
            dequant_iq2_xs_f16: m.function("k_dequant_iq2_xs_f16")?,
            dequant_iq2_xxs_f16: m.function("k_dequant_iq2_xxs_f16")?,
            dequant_iq1_m_f16: m.function("k_dequant_iq1_m_f16")?,
            repack_iq3_s_soa16: m.function("k_repack_iq3_s_soa16")?,
            repack_iq4_xs_soa16: m.function("k_repack_iq4_xs_soa16")?,
            repack_iq4_nl_soa16: m.function("k_repack_iq4_nl_soa16")?,
            repack_q2_0_soa16: m.function("k_repack_q2_0_soa16")?,
            repack_iq2_s_soa16: m.function("k_repack_iq2_s_soa16")?,
            repack_iq3_xxs_soa16: m.function("k_repack_iq3_xxs_soa16")?,
            repack_iq2_xs_soa16: m.function("k_repack_iq2_xs_soa16")?,
            repack_iq2_xxs_soa16: m.function("k_repack_iq2_xxs_soa16")?,
            repack_iq1_m_soa16: m.function("k_repack_iq1_m_soa16")?,
            moe_topk_iq3_s_gu: m.function("k_moe_topk_iq3_s_soa16_gu_q8")?,
            moe_topk_iq3_s_dn: m.function("k_moe_topk_iq3_s_soa16_down_p4")?,
            moe_grouped_iq3_s_gu: m.function("k_moe_grouped_iq3_s_soa16_gu_q8")?,
            moe_grouped_iq3_s_dn: m.function("k_moe_grouped_iq3_s_soa16_down")?,
            dequant_iq3_s_soa16_f16: m.function("k_dequant_iq3_s_soa16_f16")?,
            moe_topk_iq4_xs_gu: m.function("k_moe_topk_iq4_xs_soa16_gu_q8")?,
            moe_topk_iq4_xs_dn: m.function("k_moe_topk_iq4_xs_soa16_down_p4")?,
            moe_grouped_iq4_xs_gu: m.function("k_moe_grouped_iq4_xs_soa16_gu_q8")?,
            moe_grouped_iq4_xs_dn: m.function("k_moe_grouped_iq4_xs_soa16_down")?,
            dequant_iq4_xs_soa16_f16: m.function("k_dequant_iq4_xs_soa16_f16")?,
            moe_topk_iq4_nl_gu: m.function("k_moe_topk_iq4_nl_soa16_gu_q8")?,
            moe_topk_iq4_nl_dn: m.function("k_moe_topk_iq4_nl_soa16_down_p4")?,
            moe_grouped_iq4_nl_gu: m.function("k_moe_grouped_iq4_nl_soa16_gu_q8")?,
            moe_grouped_iq4_nl_dn: m.function("k_moe_grouped_iq4_nl_soa16_down")?,
            dequant_iq4_nl_soa16_f16: m.function("k_dequant_iq4_nl_soa16_f16")?,
            moe_topk_q2_0_gu: m.function("k_moe_topk_q2_0_soa16_gu_q8")?,
            moe_topk_q2_0_dn: m.function("k_moe_topk_q2_0_soa16_down_p4")?,
            moe_grouped_q2_0_gu: m.function("k_moe_grouped_q2_0_soa16_gu_q8")?,
            moe_grouped_q2_0_dn: m.function("k_moe_grouped_q2_0_soa16_down")?,
            dequant_q2_0_soa16_f16: m.function("k_dequant_q2_0_soa16_f16")?,
            moe_topk_iq2_s_gu: m.function("k_moe_topk_iq2_s_soa16_gu_q8")?,
            moe_topk_iq2_s_dn: m.function("k_moe_topk_iq2_s_soa16_down_p4")?,
            moe_grouped_iq2_s_gu: m.function("k_moe_grouped_iq2_s_soa16_gu_q8")?,
            moe_grouped_iq2_s_dn: m.function("k_moe_grouped_iq2_s_soa16_down")?,
            dequant_iq2_s_soa16_f16: m.function("k_dequant_iq2_s_soa16_f16")?,
            moe_topk_iq3_xxs_gu: m.function("k_moe_topk_iq3_xxs_soa16_gu_q8")?,
            moe_topk_iq3_xxs_dn: m.function("k_moe_topk_iq3_xxs_soa16_down_p4")?,
            moe_grouped_iq3_xxs_gu: m.function("k_moe_grouped_iq3_xxs_soa16_gu_q8")?,
            moe_grouped_iq3_xxs_dn: m.function("k_moe_grouped_iq3_xxs_soa16_down")?,
            dequant_iq3_xxs_soa16_f16: m.function("k_dequant_iq3_xxs_soa16_f16")?,
            moe_topk_iq2_xs_gu: m.function("k_moe_topk_iq2_xs_soa16_gu_q8")?,
            moe_topk_iq2_xs_dn: m.function("k_moe_topk_iq2_xs_soa16_down_p4")?,
            moe_grouped_iq2_xs_gu: m.function("k_moe_grouped_iq2_xs_soa16_gu_q8")?,
            moe_grouped_iq2_xs_dn: m.function("k_moe_grouped_iq2_xs_soa16_down")?,
            dequant_iq2_xs_soa16_f16: m.function("k_dequant_iq2_xs_soa16_f16")?,
            moe_topk_iq2_xxs_gu: m.function("k_moe_topk_iq2_xxs_soa16_gu_q8")?,
            moe_topk_iq2_xxs_dn: m.function("k_moe_topk_iq2_xxs_soa16_down_p4")?,
            moe_grouped_iq2_xxs_gu: m.function("k_moe_grouped_iq2_xxs_soa16_gu_q8")?,
            moe_grouped_iq2_xxs_dn: m.function("k_moe_grouped_iq2_xxs_soa16_down")?,
            dequant_iq2_xxs_soa16_f16: m.function("k_dequant_iq2_xxs_soa16_f16")?,
            moe_topk_iq1_m_gu: m.function("k_moe_topk_iq1_m_soa16_gu_q8")?,
            moe_topk_iq1_m_dn: m.function("k_moe_topk_iq1_m_soa16_down_p4")?,
            moe_grouped_iq1_m_gu: m.function("k_moe_grouped_iq1_m_soa16_gu_q8")?,
            moe_grouped_iq1_m_dn: m.function("k_moe_grouped_iq1_m_soa16_down")?,
            dequant_iq1_m_soa16_f16: m.function("k_dequant_iq1_m_soa16_f16")?,
            copy_i32_from_mapped: m.function("k_copy_i32_from_mapped")?,
            copy_f32_from_mapped: m.function("k_copy_f32_from_mapped")?,
            doorbell_publish_res: m.function("k_doorbell_publish_res")?,
            doorbell_wait: m.function("k_doorbell_wait")?,
            add_from_mapped_if_miss: m.function("k_add_from_mapped_if_miss")?,
            moe_reduce_add_shexp_desc: m.function("k_moe_reduce_add_shexp_desc")?,
            l2_prefetch_ptrs: m.function("k_l2_prefetch_ptrs")?,
            hc_up_mix_bf16_q8_1_m1: m.function("k_hc_up_mix_bf16_q8_1_m1")?,
            hc_up_mix_q8_0_q8_1_m1: m.function("k_hc_up_mix_q8_0_q8_1_m1")?,
            gdn_conv1d_silu_l2_gates_m1: m.function("k_gdn_conv1d_silu_l2_gates_m1")?,
            gdn_step_norm_gate_q8_m1: m.function("k_gdn_step_norm_gate_q8_m1")?,
            gemv_q2_0_m1: m.function("k_gemv_q2_0_q8_1_m1")?,
            fwht256_inplace: m.function("k_fwht256_inplace")?,
            gdn_chunk_prep_32: m.function("k_gdn_chunk_prep_32")?,
            gdn_chunk_scan_32: m.function("k_gdn_chunk_scan_32")?,
            qsa_prep_qkv_write_q8_step: m.function("k_qsa_prep_qkv_write_q8_step")?,
            qsa_idx_prep_q_and_pool_k_step: m.function("k_qsa_idx_prep_q_and_pool_k_step")?,
            qsa_idx_score_blocks_step: m.function("k_qsa_idx_score_blocks_step")?,
            qsa_idx_topk_sample_batch,
            qsa_idx_topk_sample_step,
            kv_clock_resolve: m.function("k_kv_clock_resolve")?,
            kv_clock_resolve_blks: m.function("k_kv_clock_resolve_blks")?,
            kv_clock_copy: m.function("k_kv_clock_copy")?,
            qsa_decode_q8_gqa_splitk: m.function("k_qsa_decode_q8_gqa_splitk")?,
            qsa_prompt_attn_tc_sm75,
            qsa_idx_score_blocks_tc_sm75: m.function("k_qsa_idx_score_blocks_tc_sm75")?,
            hc_up_mix_q8_0_q8_1_mt: m.function("k_hc_up_mix_q8_0_q8_1_mt")?,
            moe_build_resident_groups: m.function("k_moe_build_resident_groups")?,
            argmax_top1_prob_s1: m.function("k_argmax_top1_prob_s1")?,
            argmax_top1_prob_s2: m.function("k_argmax_top1_prob_s2")?,
            hc_down_inject_silu_bf16_m1: m.function("k_hc_down_inject_silu_bf16_m1")?,
            hc_down_inject_silu_q8_0_soa_m1: m.function("k_hc_down_inject_silu_q8_0_soa_m1")?,
            hc_mean_tap_f32: m.function("k_hc_mean_tap_f32")?,
            doorbell_publish_res_mt: m.function("k_doorbell_publish_res_mt")?,
            add_from_mapped_if_miss_mt: m.function("k_add_from_mapped_if_miss_mt")?,
            gather_rows_f32_to_q8_1: m.function("k_gather_rows_f32_to_q8_1")?,
            moe_tc_i8_iq3_s_gu: m.function("k_moe_prefill_tc_i8_iq3_s_gu_q8")?,
            moe_tc_i8_iq3_s_dn: m.function("k_moe_prefill_tc_i8_iq3_s_dn_scatter")?,
            moe_tc_i8_iq3_xxs_gu: m.function("k_moe_prefill_tc_i8_iq3_xxs_gu_q8")?,
            moe_tc_i8_iq3_xxs_dn: m.function("k_moe_prefill_tc_i8_iq3_xxs_dn_scatter")?,
            moe_tc_i8_iq2_s_gu: m.function("k_moe_prefill_tc_i8_iq2_s_gu_q8")?,
            moe_tc_i8_iq2_s_dn: m.function("k_moe_prefill_tc_i8_iq2_s_dn_scatter")?,
            moe_tc_i8_iq2_xs_gu: m.function("k_moe_prefill_tc_i8_iq2_xs_gu_q8")?,
            moe_tc_i8_iq2_xs_dn: m.function("k_moe_prefill_tc_i8_iq2_xs_dn_scatter")?,
            moe_tc_i8_iq2_xxs_gu: m.function("k_moe_prefill_tc_i8_iq2_xxs_gu_q8")?,
            moe_tc_i8_iq2_xxs_dn: m.function("k_moe_prefill_tc_i8_iq2_xxs_dn_scatter")?,
            moe_tc_i8_iq4_xs_gu: m.function("k_moe_prefill_tc_i8_iq4_xs_gu_q8")?,
            moe_tc_i8_iq4_xs_dn: m.function("k_moe_prefill_tc_i8_iq4_xs_dn_scatter")?,
            moe_tc_i8_iq4_nl_gu: m.function("k_moe_prefill_tc_i8_iq4_nl_gu_q8")?,
            moe_tc_i8_iq4_nl_dn: m.function("k_moe_prefill_tc_i8_iq4_nl_dn_scatter")?,
            moe_tc_i8_q2_0_gu: m.function("k_moe_prefill_tc_i8_q2_0_gu_q8")?,
            moe_tc_i8_q2_0_dn: m.function("k_moe_prefill_tc_i8_q2_0_dn_scatter")?,
            dflash2_gemv_q4_0_soa: m.function("k_dflash2_gemv_q4_0_soa_q8_1")?,
            dflash2_fc_part_q4_0_soa: m.function("k_dflash2_fc_part_q4_0_soa")?,
            dflash2_fc_part_q8_0_soa: m.function("k_dflash2_fc_part_q8_0_soa")?,
            dflash2_fc_part_f32: m.function("k_dflash2_fc_part_f32")?,
            dflash2_rmsnorm_q8_1: m.function("k_dflash2_rmsnorm_q8_1")?,
            dflash2_conv_prep_q8_1: m.function("k_dflash2_conv_prep_q8_1")?,
            dflash2_conv_finish_add: m.function("k_dflash2_conv_finish_add")?,
            dflash2_ctx_kv_write_f16: m.function("k_dflash2_ctx_kv_write_f16")?,
            dflash2_qk_norm_rope: m.function("k_dflash2_qk_norm_rope")?,
            dflash2_sw_gqa_attn: m.function("k_dflash2_sw_gqa_attn")?,
            dflash2_sw_gqa_attn_indexed: m.function("k_dflash2_sw_gqa_attn_indexed")?,
            dflash2_pack_log_q8_0: m.function("k_dflash2_pack_log_q8_0")?,
            dflash2_unpack_log_q8_0: m.function("k_dflash2_unpack_log_q8_0")?,
            dflash2_head_subset_f32: m.function("k_dflash2_head_subset_f32")?,
            dflash2_head_subset_f16: m.function("k_dflash2_head_subset_f16")?,
            dflash2_head_subset_bf16: m.function("k_dflash2_head_subset_bf16")?,
            dflash2_head_subset_q8_0: m.function("k_dflash2_head_subset_q8_0")?,
            dflash2_head_subset_q8_0_soa: m.function("k_dflash2_head_subset_q8_0_soa")?,
            dflash2_head_subset_q4_k: m.function("k_dflash2_head_subset_q4_k")?,
            dflash2_head_subset_q5_k: m.function("k_dflash2_head_subset_q5_k")?,
            dflash2_head_subset_q6_k: m.function("k_dflash2_head_subset_q6_k")?,
            dflash2_head_subset_iq4_nl: m.function("k_dflash2_head_subset_iq4_nl")?,
            dflash2_head_subset_iq4_xs: m.function("k_dflash2_head_subset_iq4_xs")?,
            dflash2_topk_s1: m.function("k_dflash2_topk_s1")?,
            dflash2_topk_s2: m.function("k_dflash2_topk_s2")?,
            dflash2_select_path: m.function("k_dflash2_select_path")?,
            dflash2_select_path_shortlist: m.function("k_dflash2_select_path_shortlist")?,
            ple_dilated_conv_add_segs: m.function("k_ple_dilated_conv_add_segs")?,
            gdn_conv1d_silu_segs: m.function("k_gdn_conv1d_silu_segs")?,
            gdn_save_gates_segs: m.function("k_gdn_save_gates_segs")?,
            save_res_hc_segs: m.function("k_save_res_hc_segs")?,
            gdn_window_verify_segs: m.function("k_gdn_window_verify_segs")?,
            gdn_commit_conv_l2_layers: m.function("k_gdn_commit_conv_l2_layers")?,
            gdn_commit_state_layers: m.function("k_gdn_commit_state_layers")?,
            spec_commit_ple_qsa_layers: m.function("k_spec_commit_ple_qsa_layers")?,
            qsa_prep_qkv_write_q8_segs: m.function("k_qsa_prep_qkv_write_q8_segs")?,
            qsa_idx_prep_q_and_pool_k_segs: m.function("k_qsa_idx_prep_q_and_pool_k_segs")?,
            qsa_idx_score_blocks_segs: m.function("k_qsa_idx_score_blocks_segs")?,
            qsa_idx_topk_sample_segs,
            qsa_idx_topk_part_s1: m.function("k_qsa_idx_topk_part_s1")?,
            qsa_idx_topk_part_merge: m.function("k_qsa_idx_topk_part_merge")?,
            qsa_decode_q8_gqa_splitk_batched: m.function("k_qsa_decode_q8_gqa_splitk_batched")?,
            qsa_split_reduce_gate_q8_batched: m.function("k_qsa_split_reduce_gate_q8_batched")?,
            logits_topk64_z_s1: m.function("k_logits_topk64_z_s1")?,
            logits_topk64_z_s2: m.function("k_logits_topk64_z_s2")?,
            add_from_mapped_and_fetch_mt: m.function("k_add_from_mapped_and_fetch_mt")?,
            add_from_mapped_and_fetch_m1: m.function("k_add_from_mapped_and_fetch_m1")?,
            swiglu_interleaved_f32_to_f16: m.function("k_swiglu_interleaved_f32_to_f16")?,
            dequant_r4_f16_iq3_s: m.function("k_dequant_r4_f16_iq3_s")?,
            dequant_r4_f16_iq3_xxs: m.function("k_dequant_r4_f16_iq3_xxs")?,
            dequant_r4_f16_iq2_s: m.function("k_dequant_r4_f16_iq2_s")?,
            dequant_r4_f16_iq2_xs: m.function("k_dequant_r4_f16_iq2_xs")?,
            dequant_r4_f16_iq2_xxs: m.function("k_dequant_r4_f16_iq2_xxs")?,
            dequant_r4_f16_iq1_m: m.function("k_dequant_r4_f16_iq1_m")?,
            dequant_r4_f16_iq4_xs: m.function("k_dequant_r4_f16_iq4_xs")?,
            dequant_r4_f16_iq4_nl: m.function("k_dequant_r4_f16_iq4_nl")?,
            dequant_r4_f16_q2_0: m.function("k_dequant_r4_f16_q2_0")?,
            repack_r4_to_soa16_iq3_s: m.function("k_repack_r4_to_soa16_iq3_s")?,
            repack_r4_to_soa16_iq3_xxs: m.function("k_repack_r4_to_soa16_iq3_xxs")?,
            repack_r4_to_soa16_iq2_s: m.function("k_repack_r4_to_soa16_iq2_s")?,
            repack_r4_to_soa16_iq2_xs: m.function("k_repack_r4_to_soa16_iq2_xs")?,
            repack_r4_to_soa16_iq2_xxs: m.function("k_repack_r4_to_soa16_iq2_xxs")?,
            repack_r4_to_soa16_iq1_m: m.function("k_repack_r4_to_soa16_iq1_m")?,
            repack_r4_to_soa16_iq4_xs: m.function("k_repack_r4_to_soa16_iq4_xs")?,
            repack_r4_to_soa16_iq4_nl: m.function("k_repack_r4_to_soa16_iq4_nl")?,
            repack_r4_to_soa16_q2_0: m.function("k_repack_r4_to_soa16_q2_0")?,
            dot_vec_f32: m.function("k_dot_vec_f32")?,
            dot_vec_bf16: m.function("k_dot_vec_bf16")?,
            dot_vec_f16: m.function("k_dot_vec_f16")?,
            gather_rows_f32: m.function("k_gather_rows_f32")?,
            gdn_chunk_scan_32_v32: m.function("k_gdn_chunk_scan_32_v32")?,
        })
    }
}

pub struct GridTablesDev {
    pub iq3s_grid: CudaBuffer,
    pub iq3xxs_grid: CudaBuffer,
    pub iq2s_grid: CudaBuffer,
    pub iq2xs_grid: CudaBuffer,
    pub iq2xxs_grid: CudaBuffer,
    pub iq1s_grid: CudaBuffer,
}

impl GridTablesDev {
    pub fn bytes(&self) -> usize {
        self.iq3s_grid.bytes()
            + self.iq3xxs_grid.bytes()
            + self.iq2s_grid.bytes()
            + self.iq2xs_grid.bytes()
            + self.iq2xxs_grid.bytes()
            + self.iq1s_grid.bytes()
    }
}

pub struct Qwen4Runtime {
    pub graphs: DecodeGraphs,
    pub vcache: Qwen4Vcache,
    pub dax_window: DaxDirectWindow,
    pub doorbell: DoorbellDev,
    pub l2pf: L2PrefetchTable,
    pub slot_ptrs: SlotPtrTablesDev,
    pub spec_shadow: Option<MtpSpecShadow>,
    pub spec_shadows_extra: Vec<Option<MtpSpecShadow>>,
    pub slots: Vec<Qwen4SlotState>,
    pub scratch: Qwen4Scratch,
    pub mtp_block: Option<Qwen4LayerDev>,
    pub mtp_head: Option<Qwen4MtpHeadDev>,
    pub dflash2: Option<Dflash2GpuState>,
    pub dflash2_tap_layers: Vec<usize>,
    pub layers: Vec<Qwen4LayerDev>,
    pub output_weight: DevWeight,
    pub output_hc_up: DevWeight,
    pub output_hc_down: DevWeight,
    pub output_hc_norm: CudaBuffer,
    pub token_embd: DevWeight,
    pub grids: GridTablesDev,
    pub ev_compute_done: CudaEvent,
    pub ev_engram_done: CudaEvent,
    pub ev_dma_done: CudaEvent,
    pub ev_fetch_done: CudaEvent,
    pub ev_ids_done: CudaEvent,
    pub ev_x_done: CudaEvent,
    pub stream_engram: CudaStream,
    pub stream_dma: CudaStream,
    pub stream_fetch: CudaStream,
    pub stream_compute: CudaStream,
    pub cublas: CublasHandle,
    pub k: Kernels,
    pub _module: CudaModule,
    pub cpu_moe: CpuMoeDispatch,
    pub cpu_pool: &'static Qwen4CpuPool,
    pub ple_cfg: Option<PleHashConfig>,
    pub ple_table: Option<PleTable>,
    pub checkpoints: GdnCheckpointPool,
    pub _gguf: GgufModel,
    pub cfg: Qwen4Config,
    pub rt_cfg: Qwen4RuntimeConfig,
    pub variant: Qwen4Variant,
    pub vram_plan: Qwen4VramPlan,
    pub max_ctx: usize,
    pub vocab_size: usize,
    pub deterministic: bool,
    pub has_pending_promote: bool,
    pub capture_dflash2_taps: bool,
    pub last_logits_m: usize,
    pub expert_profile_path: Option<PathBuf>,
    pub(crate) dec_ids: Vec<i32>,
    pub(crate) dec_wts: Vec<f32>,
    pub(crate) dec_cpu_jobs: Vec<(usize, usize, f32)>,
    pub(crate) dec_gpu_hits_m1: Vec<(ExpertSlotPtrs, f32)>,
    pub(crate) dec_missed_eids: Vec<usize>,
    pub(crate) ple_window_buf: Vec<i32>,
    pub(crate) ple_row_ids_buf: Vec<u32>,
    pub stats: Qwen4Stats,
    pub ctx: CudaContext,
}

#[inline]
pub fn ty_to_embed_code(ty: GgmlType) -> Option<i32> {
    match ty {
        GgmlType::F32 => Some(0),
        GgmlType::F16 => Some(1),
        GgmlType::Q8_0 => Some(8),
        GgmlType::Q4_K => Some(12),
        GgmlType::Q5_K => Some(13),
        GgmlType::Q6_K => Some(14),
        GgmlType::IQ4_NL => Some(20),
        GgmlType::IQ4_XS => Some(23),
        GgmlType::BF16 => Some(30),
        GgmlType::Q2_0 => Some(42),
        _ => None,
    }
}

#[inline]
pub fn ty_uses_f32_act(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
}

#[inline]
pub(crate) fn hc_di_needs_q8(di: &HcDownInjectDev) -> bool {
    match di {
        HcDownInjectDev::Fused { down_inject } => !ty_uses_f32_act(down_inject.ty),
        HcDownInjectDev::Split { down, inject } => {
            !ty_uses_f32_act(down.ty) || !ty_uses_f32_act(inject.ty)
        }
    }
}

#[inline]
pub(crate) fn hc_di_exceeds_wf16(di: &HcDownInjectDev) -> bool {
    match di {
        HcDownInjectDev::Fused { down_inject } => {
            down_inject.n_rows * down_inject.n_cols > W_F16_SCRATCH_ELEMS
        }
        HcDownInjectDev::Split { down, inject } => {
            down.n_rows * down.n_cols > W_F16_SCRATCH_ELEMS
                || inject.n_rows * inject.n_cols > W_F16_SCRATCH_ELEMS
        }
    }
}

impl Qwen4Runtime {
    pub fn slot(&self, slot_id: usize) -> &Qwen4SlotState {
        &self.slots[slot_id]
    }

    pub fn slot_mut(&mut self, slot_id: usize) -> &mut Qwen4SlotState {
        &mut self.slots[slot_id]
    }

    pub fn num_slots(&self) -> usize {
        self.slots.len()
    }

    pub fn spec_shadow_ref(&self, slot_id: usize) -> Option<&MtpSpecShadow> {
        if slot_id == 0 {
            self.spec_shadow.as_ref()
        } else {
            self.spec_shadows_extra
                .get(slot_id - 1)
                .and_then(|o| o.as_ref())
        }
    }

    pub fn spec_shadow_mut(&mut self, slot_id: usize) -> Option<&mut MtpSpecShadow> {
        if slot_id == 0 {
            self.spec_shadow.as_mut()
        } else {
            self.spec_shadows_extra
                .get_mut(slot_id - 1)
                .and_then(|o| o.as_mut())
        }
    }

    pub(crate) fn ensure_spec_shadow_for_slot(&mut self, slot_id: usize) -> Result<(), String> {
        if slot_id >= self.slots.len() {
            return Err(format!(
                "ensure_spec_shadow_for_slot invalid slot {slot_id} >= {}",
                self.slots.len()
            ));
        }
        if self.spec_shadow_ref(slot_id).is_some() {
            return Ok(());
        }
        let sh = MtpSpecShadow::alloc(&self.ctx, &self.cfg)?;
        if slot_id == 0 {
            self.spec_shadow = Some(sh);
        } else {
            if self.spec_shadows_extra.len() < slot_id {
                self.spec_shadows_extra.resize_with(slot_id, || None);
            }
            self.spec_shadows_extra[slot_id - 1] = Some(sh);
        }
        self.sync_slot_ptr_tables(&self.stream_compute)
    }

    pub(crate) fn sync_slot_ptr_tables(&self, stream: &CudaStream) -> Result<(), String> {
        let n_slots = self.slots.len();
        let n_gdn = self.cfg.n_gdn_trunk();
        let n_ple = self.cfg.ple_layers.len();
        let n_qsa = self.cfg.n_qsa_total();
        let mut ptrs = vec![0u64; n_slots];

        for gs in 0..n_gdn {
            for (s, slot) in self.slots.iter().enumerate() {
                ptrs[s] = slot.gdn_s_dptr(gs);
            }
            self.slot_ptrs.gdn_s[gs].upload_async(&ptrs, stream)?;
            for (s, slot) in self.slots.iter().enumerate() {
                ptrs[s] = slot.gdn_conv_dptr(gs);
            }
            self.slot_ptrs.gdn_conv[gs].upload_async(&ptrs, stream)?;
            for s in 0..n_slots {
                ptrs[s] = self
                    .spec_shadow_ref(s)
                    .map_or(0, |sh| sh.gdn_replay_qkv_in[gs].as_device_ptr());
            }
            self.slot_ptrs.gdn_replay_qkv[gs].upload_async(&ptrs, stream)?;
            for s in 0..n_slots {
                ptrs[s] = self
                    .spec_shadow_ref(s)
                    .map_or(0, |sh| sh.gdn_replay_beta_raw[gs].as_device_ptr());
            }
            self.slot_ptrs.gdn_replay_beta[gs].upload_async(&ptrs, stream)?;
            for s in 0..n_slots {
                ptrs[s] = self
                    .spec_shadow_ref(s)
                    .map_or(0, |sh| sh.gdn_replay_alpha_raw[gs].as_device_ptr());
            }
            self.slot_ptrs.gdn_replay_alpha[gs].upload_async(&ptrs, stream)?;
        }

        for ps in 0..n_ple {
            for (s, slot) in self.slots.iter().enumerate() {
                ptrs[s] = if slot.ple_conv_bytes > 0 {
                    slot.ple_conv_dptr(ps)
                } else {
                    0
                };
            }
            self.slot_ptrs.ple_conv[ps].upload_async(&ptrs, stream)?;
            for s in 0..n_slots {
                ptrs[s] = self.spec_shadow_ref(s).map_or(0, |sh| {
                    sh.ple_replay_normed
                        .get(ps)
                        .map_or(0, CudaBuffer::as_device_ptr)
                });
            }
            self.slot_ptrs.ple_replay_normed[ps].upload_async(&ptrs, stream)?;
        }

        for qs in 0..n_qsa {
            for (s, slot) in self.slots.iter().enumerate() {
                ptrs[s] = if slot.qsa_kv.clock_layer(qs).is_some() {
                    slot.qsa_kv.vram_ptr(qs)
                } else {
                    slot.qsa_kv.as_device_ptr(qs)
                };
            }
            self.slot_ptrs.qsa_vram_kv[qs].upload_async(&ptrs, stream)?;
            for (s, slot) in self.slots.iter().enumerate() {
                ptrs[s] = if slot.qsa_kv.clock_layer(qs).is_some() {
                    slot.qsa_kv.host_ptr(qs)
                } else {
                    0
                };
            }
            self.slot_ptrs.qsa_host_kv[qs].upload_async(&ptrs, stream)?;
            for (s, slot) in self.slots.iter().enumerate() {
                ptrs[s] = slot
                    .qsa_kv
                    .clock_layer(qs)
                    .map_or(0, |c| c.page_table.as_device_ptr());
            }
            self.slot_ptrs.qsa_page_table[qs].upload_async(&ptrs, stream)?;
            for (s, slot) in self.slots.iter().enumerate() {
                ptrs[s] = slot.qsa_idx_raw_dptr(qs);
            }
            self.slot_ptrs.qsa_idx_raw[qs].upload_async(&ptrs, stream)?;
            for (s, slot) in self.slots.iter().enumerate() {
                ptrs[s] = slot.qsa_idx_pool.as_device_ptr(qs);
            }
            self.slot_ptrs.qsa_idx_pool[qs].upload_async(&ptrs, stream)?;
            for s in 0..n_slots {
                ptrs[s] = self.spec_shadow_ref(s).map_or(0, |sh| {
                    sh.qsa_replay_k_idx_raw
                        .get(qs)
                        .map_or(0, CudaBuffer::as_device_ptr)
                });
            }
            self.slot_ptrs.qsa_replay_k_idx[qs].upload_async(&ptrs, stream)?;
        }

        for s in 0..n_slots {
            ptrs[s] = self
                .spec_shadow_ref(s)
                .map_or(0, |sh| sh.res_hc_after.as_device_ptr());
        }
        self.slot_ptrs.res_hc_after.upload_async(&ptrs, stream)
    }

    pub fn reset_slot(&mut self, slot_id: usize) -> Result<(), String> {
        self.ctx.set_current()?;
        self.release_held_prefill_macro_vmm()?;
        self.scratch.prefill_hist_tokens = 0;
        if slot_id >= self.slots.len() {
            return Err(format!(
                "reset_slot invalid slot {slot_id} >= {}",
                self.slots.len()
            ));
        }
        if let Some(sh) = self.spec_shadow_mut(slot_id) {
            sh.verified_m = 0;
            sh.recorded_replay = false;
            sh.needs_commit = false;
            sh.valid = false;
        }
        self.slots[slot_id].reset(&self.stream_compute)?;
        if let Some(df) = self.dflash2.as_mut() {
            df.reset_slot(slot_id);
            df.release_slot_ring(slot_id, &self.stream_compute);
        }
        self.stream_compute.synchronize()?;
        let keep_toks = if slot_id == 0 {
            QSA_VMM_INIT_TOKENS.min(self.max_ctx)
        } else {
            0
        };
        let chunks = self.slots[slot_id].shrink_vmm_to(keep_toks, slot_id > 0)?;
        if !chunks.is_empty() {
            let regained = self.vcache.regrow_from_kv(chunks, &self.stream_compute)?;
            if regained > 0 {
                self.cpu_moe
                    .sync_warm_residency(|il, eid| self.vcache.peek(il, eid).is_some());
            }
            self.stream_compute.synchronize()?;
        }
        Ok(())
    }

    pub fn trim_slot_kv(&mut self, slot_id: usize, keep_tokens: usize) -> Result<usize, String> {
        self.ctx.set_current()?;
        self.release_held_prefill_macro_vmm()?;
        if keep_tokens == 0 {
            self.scratch.prefill_hist_tokens = 0;
        }
        if slot_id >= self.slots.len() {
            return Err(format!(
                "trim_slot_kv invalid slot {slot_id} >= {}",
                self.slots.len()
            ));
        }
        if keep_tokens == 0 {
            if let Some(sh) = self.spec_shadow_mut(slot_id) {
                sh.verified_m = 0;
                sh.recorded_replay = false;
                sh.needs_commit = false;
                sh.valid = false;
            }
        } else {
            self.ensure_spec_committed(slot_id)?;
        }
        self.stream_compute.synchronize()?;
        if keep_tokens == 0 {
            self.slots[slot_id].reset(&self.stream_compute)?;
            if let Some(df) = self.dflash2.as_mut() {
                df.reset_slot(slot_id);
                df.release_slot_ring(slot_id, &self.stream_compute);
            }
            self.stream_compute.synchronize()?;
        } else if keep_tokens < self.slots[slot_id].seq_len {
            let slot = &mut self.slots[slot_id];
            slot.seq_len = keep_tokens;
            slot.mtp_seq_len = slot.mtp_seq_len.min(keep_tokens);
            slot.token_history.truncate(keep_tokens);
            if let Some(df) = self.dflash2.as_mut() {
                df.on_spec_rollback(slot_id, keep_tokens);
            }
        }
        let unmap_fixed = keep_tokens == 0 && slot_id > 0;
        let chunks = self.slots[slot_id].shrink_vmm_to(keep_tokens, unmap_fixed)?;
        let reclaimed_bytes: usize = chunks.iter().map(|c| c.bytes()).sum();
        if !chunks.is_empty() {
            let regained = self.vcache.regrow_from_kv(chunks, &self.stream_compute)?;
            if regained > 0 {
                self.cpu_moe
                    .sync_warm_residency(|il, eid| self.vcache.peek(il, eid).is_some());
            }
            self.stream_compute.synchronize()?;
        }
        Ok(reclaimed_bytes)
    }

    pub fn has_prefix_checkpoint(&self, tokens: &[i32]) -> bool {
        self.checkpoints.has_checkpoint(tokens)
    }

    pub fn copy_prefix_d2d(
        &mut self,
        src_slot: usize,
        dst_slot: usize,
        cp_len: usize,
    ) -> Result<(), String> {
        self.ctx.set_current()?;
        self.release_held_prefill_macro_vmm()?;
        if src_slot >= self.slots.len() || dst_slot >= self.slots.len() || src_slot == dst_slot {
            return Err(format!(
                "copy_prefix_d2d invalid slots src={src_slot} dst={dst_slot} max={}",
                self.slots.len()
            ));
        }
        self.ensure_spec_committed(src_slot)?;
        self.ensure_spec_committed(dst_slot)?;
        if cp_len == 0 {
            return self.reset_slot(dst_slot);
        }
        let src_seq = self.slots[src_slot].seq_len;
        if cp_len > src_seq || cp_len > self.slots[dst_slot].max_ctx {
            return Err(format!(
                "copy_prefix_d2d invalid cp_len={cp_len} src_seq={src_seq} dst_max={}",
                self.slots[dst_slot].max_ctx
            ));
        }
        let prefix_tokens = self.slots[src_slot]
            .token_history
            .get(..cp_len)
            .ok_or_else(|| {
                format!(
                    "copy_prefix_d2d token_history len {} < cp_len {cp_len}",
                    self.slots[src_slot].token_history.len()
                )
            })?
            .to_vec();

        if let Some(sh) = self.spec_shadow_mut(dst_slot) {
            sh.verified_m = 0;
            sh.recorded_replay = false;
            sh.needs_commit = false;
            sh.valid = false;
        }
        self.ensure_kv_mapped(dst_slot, cp_len)?;

        if cp_len == src_seq {
            let n_gdn = self.slots[src_slot].n_gdn;
            let n_ple = self.slots[src_slot].n_ple;
            let n_qsa = self.slots[src_slot].n_qsa;
            let gdn_s_bytes = self.slots[src_slot].gdn_s_bytes;
            let gdn_conv_bytes = self.slots[src_slot].gdn_conv_bytes;
            let ple_conv_bytes = self.slots[src_slot].ple_conv_bytes;
            let qsa_idx_raw_bytes = self.slots[src_slot].qsa_idx_raw_bytes;
            for gs in 0..n_gdn {
                // SAFETY: Both slots are mapped and sized identically for GDN state.
                unsafe {
                    self.stream_compute.copy_dtod_raw_async(
                        self.slots[dst_slot].gdn_s_dptr(gs),
                        self.slots[src_slot].gdn_s_dptr(gs),
                        gdn_s_bytes,
                    )?;
                    self.stream_compute.copy_dtod_raw_async(
                        self.slots[dst_slot].gdn_conv_dptr(gs),
                        self.slots[src_slot].gdn_conv_dptr(gs),
                        gdn_conv_bytes,
                    )?;
                }
            }
            if ple_conv_bytes > 0 {
                for ps in 0..n_ple {
                    // SAFETY: Both slots are mapped and sized identically for PLE conv state.
                    unsafe {
                        self.stream_compute.copy_dtod_raw_async(
                            self.slots[dst_slot].ple_conv_dptr(ps),
                            self.slots[src_slot].ple_conv_dptr(ps),
                            ple_conv_bytes,
                        )?;
                    }
                }
            }
            for qs in 0..n_qsa {
                // SAFETY: Both slots are mapped and sized identically for QSA idx ring.
                unsafe {
                    self.stream_compute.copy_dtod_raw_async(
                        self.slots[dst_slot].qsa_idx_raw_dptr(qs),
                        self.slots[src_slot].qsa_idx_raw_dptr(qs),
                        qsa_idx_raw_bytes,
                    )?;
                }
            }
        } else {
            let ok = self.checkpoints.restore_to_slot(
                &mut self.slots[dst_slot],
                &prefix_tokens,
                &self.stream_compute,
            )?;
            if !ok {
                return Err(format!(
                    "copy_prefix_d2d cp_len={cp_len} < src_seq={src_seq} requires cached prefix checkpoint"
                ));
            }
        }

        let n_qsa = self.slots[src_slot].n_qsa;
        let kv_bytes = cp_len * self.slots[src_slot].kv_row_bytes;
        let pool_bytes = (cp_len / 4) * self.slots[src_slot].idx_block_bytes;
        for qs in 0..n_qsa {
            if let Some(dst_clk) = self.slots[dst_slot].qsa_kv.clock_layer(qs) {
                dst_clk.reset(&self.stream_compute)?;
                let src_p = if let Some(src_clk) = self.slots[src_slot].qsa_kv.clock_layer(qs) {
                    src_clk.host_kv.as_device_ptr()
                } else {
                    self.slots[src_slot].qsa_kv.as_device_ptr(qs)
                };
                // SAFETY: Both host/device KV buffers are mapped for >= kv_bytes.
                unsafe {
                    self.stream_compute.copy_dtod_raw_async(
                        dst_clk.host_kv.as_device_ptr(),
                        src_p,
                        kv_bytes,
                    )?;
                }
            } else {
                let src_p = if let Some(src_clk) = self.slots[src_slot].qsa_kv.clock_layer(qs) {
                    src_clk.host_kv.as_device_ptr()
                } else {
                    self.slots[src_slot].qsa_kv.as_device_ptr(qs)
                };
                let dst_p = self.slots[dst_slot].qsa_kv.as_device_ptr(qs);
                // SAFETY: Both QSA KV buffers are mapped for >= kv_bytes.
                unsafe {
                    self.stream_compute
                        .copy_dtod_raw_async(dst_p, src_p, kv_bytes)?;
                }
            }
            if pool_bytes > 0 {
                // SAFETY: Both QSA idx pool buffers are mapped for >= pool_bytes.
                unsafe {
                    self.stream_compute.copy_dtod_raw_async(
                        self.slots[dst_slot].qsa_idx_pool.as_device_ptr(qs),
                        self.slots[src_slot].qsa_idx_pool.as_device_ptr(qs),
                        pool_bytes,
                    )?;
                }
            }
        }

        self.slots[dst_slot].seq_len = cp_len;
        self.slots[dst_slot].mtp_seq_len = cp_len;
        self.slots[dst_slot].token_history = prefix_tokens;
        self.dflash2_clone_slot_prefix_d2d(src_slot, dst_slot, cp_len)?;
        self.stream_compute.synchronize()
    }

    pub fn snapshot_prefix_checkpoint(&mut self, slot_id: usize) -> Result<u64, String> {
        self.ctx.set_current()?;
        self.release_held_prefill_macro_vmm()?;
        self.ensure_spec_committed(slot_id)?;
        let hash = self.checkpoints.snapshot_from_slot_staged(
            &self.slots[slot_id],
            Some(&self.scratch.w_f16),
            &self.stream_compute,
        )?;
        if let Some(df) = self.dflash2.as_mut() {
            df.snapshot_checkpoint(slot_id, hash);
        }
        Ok(hash)
    }

    pub fn restore_prefix_checkpoint(
        &mut self,
        slot_id: usize,
        tokens: &[i32],
    ) -> Result<bool, String> {
        self.ctx.set_current()?;
        self.release_held_prefill_macro_vmm()?;
        if !self.checkpoints.has_checkpoint(tokens) {
            return Ok(false);
        }
        if let Some(sh) = self.spec_shadow_mut(slot_id) {
            sh.verified_m = 0;
            sh.recorded_replay = false;
            sh.needs_commit = false;
            sh.valid = false;
        }
        self.ensure_kv_mapped(slot_id, tokens.len().max(1))?;
        let ok = self
            .checkpoints
            .restore_to_slot(&mut self.slots[slot_id], tokens, &self.stream_compute)?;
        if ok {
            let hash = GdnCheckpointPool::hash_tokens(tokens);
            if let Some(df) = self.dflash2.as_mut() {
                df.restore_checkpoint(slot_id, hash, tokens)?;
            }
        }
        Ok(ok)
    }

    pub fn snapshot_spec_shadow(&mut self, slot_id: usize) -> Result<(), String> {
        self.ctx.set_current()?;
        self.release_held_prefill_macro_vmm()?;
        self.ensure_spec_committed(slot_id)?;
        self.ensure_spec_shadow_for_slot(slot_id)?;
        let saved_seq = self.slots[slot_id].seq_len;
        let saved_mtp = self.slots[slot_id].mtp_seq_len;
        let saved_tok = self.slots[slot_id].token_history.len();
        let mtp_src = self
            .mtp_head
            .as_ref()
            .map(|mh| (mh.h_flat_buf.as_device_ptr(), mh.h_flat_buf.bytes()));
        {
            let sh = self
                .spec_shadow_mut(slot_id)
                .ok_or_else(|| "snapshot_spec_shadow missing shadow".to_string())?;
            sh.saved_seq_len = saved_seq;
            sh.saved_mtp_seq_len = saved_mtp;
            sh.saved_tok_len = saved_tok;
            sh.verified_m = 0;
            sh.recorded_replay = false;
            sh.needs_commit = false;
            sh.valid = true;
        }
        if let Some((src_ptr, bytes)) = mtp_src {
            if let Some(dst) = self
                .spec_shadow_ref(slot_id)
                .and_then(|sh| sh.saved_mtp_h_flat.as_ref())
            {
                dst.copy_from_dev_async(0, src_ptr, bytes, &self.stream_compute)?;
            }
        }
        Ok(())
    }

    pub fn rollback_spec_shadow(&mut self, slot_id: usize) -> Result<(), String> {
        self.ctx.set_current()?;
        let (saved_seq, saved_mtp, saved_tok, mtp_copy) = {
            let sh = self
                .spec_shadow_mut(slot_id)
                .ok_or_else(|| "no active MtpSpecShadow".to_string())?;
            if !sh.valid {
                return Err("MtpSpecShadow::restore called without active snapshot".to_string());
            }
            let mtp_copy = sh
                .saved_mtp_h_flat
                .as_ref()
                .map(|b| (b.as_device_ptr(), b.bytes()));
            let out = (sh.saved_seq_len, sh.saved_mtp_seq_len, sh.saved_tok_len, mtp_copy);
            sh.verified_m = 0;
            sh.recorded_replay = false;
            sh.needs_commit = false;
            sh.valid = false;
            out
        };
        let slot = &mut self.slots[slot_id];
        slot.seq_len = saved_seq;
        slot.mtp_seq_len = saved_mtp;
        slot.token_history.truncate(saved_tok);
        if let (Some((src_ptr, bytes)), Some(mh)) = (mtp_copy, &self.mtp_head) {
            mh.h_flat_buf
                .copy_from_dev_async(0, src_ptr, bytes, &self.stream_compute)?;
        }
        if let Some(df) = self.dflash2.as_mut() {
            df.on_spec_rollback(slot_id, saved_seq);
        }
        self.stream_compute.synchronize()
    }

    fn ensure_commit_descs_uploaded(&mut self, slot_id: usize) -> Result<(), String> {
        let already = self
            .spec_shadow_ref(slot_id)
            .and_then(|sh| sh.commit_descs_slot_id)
            == Some(slot_id);
        if already {
            return Ok(());
        }
        let n_gdn = self.cfg.n_gdn_trunk();
        let n_ple = if self.cfg.ple_conv_history_len() > 0 {
            self.cfg.ple_layers.len()
        } else {
            0
        };
        let n_qsa = self.cfg.n_qsa_trunk();
        let mut gdn_descs = vec![GdnCommitLayerDesc::default(); n_gdn.max(1)];
        let mut ple_descs = vec![PleCommitLayerDesc::default(); n_ple.max(1)];
        let mut qsa_descs = vec![QsaCommitLayerDesc::default(); n_qsa.max(1)];

        {
            let sh = self
                .spec_shadow_ref(slot_id)
                .ok_or_else(|| "ensure_commit_descs_uploaded missing shadow".to_string())?;
            let slot = &self.slots[slot_id];
            for layer in &self.layers {
                if let Some(ple) = &layer.ple {
                    if n_ple > 0 {
                        let ps = ple.ple_slot;
                        ple_descs[ps] = PleCommitLayerDesc {
                            normed_ptr: sh.ple_replay_normed[ps].as_device_ptr(),
                            hist_state_ptr: slot.ple_conv_dptr(ps),
                        };
                    }
                }
                match &layer.mixer {
                    MixerLayerDev::Gdn(gdn) => {
                        let gs = gdn.gdn_slot;
                        gdn_descs[gs] = GdnCommitLayerDesc {
                            qkv_in_ptr: sh.gdn_replay_qkv_in[gs].as_device_ptr(),
                            conv_w_ptr: gdn.ssm_conv1d.as_device_ptr(),
                            conv_state_ptr: slot.gdn_conv_dptr(gs),
                            beta_raw_ptr: sh.gdn_replay_beta_raw[gs].as_device_ptr(),
                            alpha_raw_ptr: sh.gdn_replay_alpha_raw[gs].as_device_ptr(),
                            dt_bias_ptr: gdn.ssm_dt_bias.as_device_ptr(),
                            ssm_a_ptr: gdn.ssm_a.as_device_ptr(),
                            s_state_ptr: slot.gdn_s_dptr(gs),
                        };
                    }
                    MixerLayerDev::Qsa(qsa) => {
                        let qs = qsa.qsa_slot;
                        qsa_descs[qs] = QsaCommitLayerDesc {
                            k_idx_raw_ptr: sh.qsa_replay_k_idx_raw[qs].as_device_ptr(),
                            k_raw_ring_ptr: slot.qsa_idx_raw_dptr(qs),
                        };
                    }
                }
            }
            for (gs, gd) in gdn_descs.iter().take(n_gdn).enumerate() {
                if gd.qkv_in_ptr == 0 || gd.conv_state_ptr == 0 || gd.s_state_ptr == 0 {
                    return Err(format!(
                        "ensure_commit_descs_uploaded null gdn desc slot={slot_id} gs={gs}"
                    ));
                }
            }
            for (ps, pd) in ple_descs.iter().take(n_ple).enumerate() {
                if pd.normed_ptr == 0 || pd.hist_state_ptr == 0 {
                    return Err(format!(
                        "ensure_commit_descs_uploaded null ple desc slot={slot_id} ps={ps}"
                    ));
                }
            }
            for (qs, qd) in qsa_descs.iter().take(n_qsa).enumerate() {
                if qd.k_idx_raw_ptr == 0 || qd.k_raw_ring_ptr == 0 {
                    return Err(format!(
                        "ensure_commit_descs_uploaded null qsa desc slot={slot_id} qs={qs}"
                    ));
                }
            }
            if n_gdn > 0 {
                sh.gdn_commit_descs
                    .upload_async(&gdn_descs[..n_gdn], &self.stream_compute)?;
            }
            if n_ple > 0 {
                sh.ple_commit_descs
                    .upload_async(&ple_descs[..n_ple], &self.stream_compute)?;
            }
            if n_qsa > 0 {
                sh.qsa_commit_descs
                    .upload_async(&qsa_descs[..n_qsa], &self.stream_compute)?;
            }
        }
        if let Some(sh) = self.spec_shadow_mut(slot_id) {
            sh.commit_descs_slot_id = Some(slot_id);
        }
        Ok(())
    }

    pub(crate) fn ensure_spec_committed(&mut self, slot_id: usize) -> Result<(), String> {
        let pending = self.spec_shadow_ref(slot_id).and_then(|sh| {
            if sh.valid && sh.needs_commit && sh.verified_m > 0 {
                Some(sh.verified_m)
            } else {
                None
            }
        });
        if let Some(m) = pending {
            self.commit_spec_verify_keep(slot_id, m)?;
        }
        Ok(())
    }

    pub fn commit_spec_verify_keep(
        &mut self,
        slot_id: usize,
        n_keep: usize,
    ) -> Result<(), String> {
        self.ctx.set_current()?;
        if slot_id >= self.slots.len() {
            return Err(format!(
                "commit_spec_verify_keep invalid slot {slot_id} >= {}",
                self.slots.len()
            ));
        }
        let (saved_seq, saved_mtp_seq, saved_tok, verified_m, recorded_replay, needs_commit) = {
            let sh = self.spec_shadow_ref(slot_id).ok_or_else(|| {
                "commit_spec_verify_keep called without active MtpSpecShadow".to_string()
            })?;
            if !sh.valid {
                return Err("commit_spec_verify_keep called without active snapshot".to_string());
            }
            (
                sh.saved_seq_len,
                sh.saved_mtp_seq_len,
                sh.saved_tok_len,
                sh.verified_m,
                sh.recorded_replay,
                sh.needs_commit,
            )
        };

        if n_keep == 0 {
            return self.rollback_spec_shadow(slot_id);
        }
        if !needs_commit && verified_m > 0 && n_keep == verified_m {
            if let Some(sh) = self.spec_shadow_mut(slot_id) {
                sh.verified_m = 0;
                sh.recorded_replay = false;
                sh.needs_commit = false;
                sh.valid = false;
            }
            return Ok(());
        }
        if !recorded_replay || n_keep > verified_m || n_keep > SPEC_SHADOW_MAX_M {
            return Err(format!(
                "commit_spec_verify_keep invalid state: n_keep={n_keep} verified_m={verified_m} recorded={recorded_replay}"
            ));
        }

        self.ensure_commit_descs_uploaded(slot_id)?;

        let n_gdn = self.cfg.n_gdn_trunk();
        let n_ple = if self.cfg.ple_conv_history_len() > 0 {
            self.cfg.ple_layers.len()
        } else {
            0
        };
        let n_qsa = self.cfg.n_qsa_trunk();
        let hc_dim = self.cfg.hc_dim();
        let conv_ch = self.cfg.gdn_conv_ch();
        let h_k = self.cfg.ssm_group_count;
        let h_v = self.cfg.ssm_time_step_rank;
        let sh = self
            .spec_shadow_ref(slot_id)
            .ok_or_else(|| "commit_spec_verify_keep missing shadow".to_string())?;

        if n_gdn > 0 {
            let mut ld = sh.gdn_commit_descs.as_device_ptr();
            let mut ba = sh.commit_beta_all.as_device_ptr();
            let mut ga = sh.commit_g_all.as_device_ptr();
            let mut dnk = 0u64;
            let mut nk = n_keep as i32;
            let mut ng = n_gdn as i32;
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut cc = conv_ch as i32;
            let mut eps = self.cfg.rms_eps;
            let mut p1 = [
                &mut ld as *mut u64 as *mut c_void,
                &mut ba as *mut u64 as *mut c_void,
                &mut ga as *mut u64 as *mut c_void,
                &mut dnk as *mut u64 as *mut c_void,
                &mut nk as *mut i32 as *mut c_void,
                &mut ng as *mut i32 as *mut c_void,
                &mut hki as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
                &mut eps as *mut f32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_commit_conv_l2_layers ABI.
            unsafe {
                self.k.gdn_commit_conv_l2_layers.launch(
                    ((2 * h_k + h_v + 1) as u32, n_gdn as u32, 1),
                    (128, 1, 1),
                    0,
                    &self.stream_compute,
                    &mut p1,
                )?;
            }

            let mut rm = 0i32;
            let mut p2 = [
                &mut ld as *mut u64 as *mut c_void,
                &mut ba as *mut u64 as *mut c_void,
                &mut ga as *mut u64 as *mut c_void,
                &mut dnk as *mut u64 as *mut c_void,
                &mut nk as *mut i32 as *mut c_void,
                &mut ng as *mut i32 as *mut c_void,
                &mut hki as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
                &mut rm as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_commit_state_layers ABI.
            unsafe {
                self.k.gdn_commit_state_layers.launch(
                    ((h_v * 4) as u32, n_gdn as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream_compute,
                    &mut p2,
                )?;
            }
        }

        if n_ple + n_qsa > 0 {
            let mut pd = sh.ple_commit_descs.as_device_ptr();
            let mut qd = sh.qsa_commit_descs.as_device_ptr();
            let mut dnk = 0u64;
            let mut nk = n_keep as i32;
            let mut sp = saved_seq as i32;
            let mut np = n_ple as i32;
            let mut nq = n_qsa as i32;
            let mut ch = hc_dim as i32;
            let mut p3 = [
                &mut pd as *mut u64 as *mut c_void,
                &mut qd as *mut u64 as *mut c_void,
                &mut dnk as *mut u64 as *mut c_void,
                &mut nk as *mut i32 as *mut c_void,
                &mut sp as *mut i32 as *mut c_void,
                &mut np as *mut i32 as *mut c_void,
                &mut nq as *mut i32 as *mut c_void,
                &mut ch as *mut i32 as *mut c_void,
            ];
            let grid_x = if n_ple > 0 {
                ((hc_dim + 255) / 256) as u32
            } else {
                1u32
            };
            // SAFETY: Argument types match k_spec_commit_ple_qsa_layers ABI.
            unsafe {
                self.k.spec_commit_ple_qsa_layers.launch(
                    (grid_x, (n_ple + n_qsa) as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream_compute,
                    &mut p3,
                )?;
            }
        }

        if let Some(mh) = &self.mtp_head {
            let hc_bytes = hc_dim * 4;
            let src_ptr = sh.res_hc_after.as_device_ptr() + ((n_keep - 1) * hc_bytes) as u64;
            mh.h_flat_buf
                .copy_from_dev_async(0, src_ptr, hc_bytes, &self.stream_compute)?;
        }

        let slot = &mut self.slots[slot_id];
        slot.seq_len = saved_seq + n_keep;
        slot.mtp_seq_len = saved_mtp_seq;
        slot.token_history.truncate(saved_tok + n_keep);
        if let Some(sh) = self.spec_shadow_mut(slot_id) {
            sh.verified_m = 0;
            sh.recorded_replay = false;
            sh.needs_commit = false;
            sh.valid = false;
        }
        Ok(())
    }

    pub fn download_last_full_logits(&self, row: usize) -> Result<Vec<f32>, String> {
        if row >= self.last_logits_m {
            return Err(format!(
                "download_last_full_logits invalid row {row} >= last_logits_m {}",
                self.last_logits_m
            ));
        }
        self.ctx.set_current()?;
        let mut out = vec![0.0f32; self.vocab_size];
        let byte_off = row * self.vocab_size * 4;
        self.scratch
            .logits
            .download_at_async(byte_off, &mut out, &self.stream_compute)?;
        self.stream_compute.synchronize()?;
        Ok(out)
    }

    pub(crate) fn launch_compact_logits_topk64_z(
        &self,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let mut lg = self.scratch.logits.as_device_ptr();
        let mut desc_p = self.doorbell.m_batch_desc.as_device_ptr();
        let mut pm = self.scratch.compact_part_max.as_device_ptr();
        let mut ps = self.scratch.compact_part_sum.as_device_ptr();
        let mut pi = self.scratch.compact_part_ids.as_device_ptr();
        let mut pv = self.scratch.compact_part_vals.as_device_ptr();
        let mut mi = m as i32;
        let mut vi = self.vocab_size as i32;
        let mut p1 = [
            &mut lg as *mut u64 as *mut c_void,
            &mut desc_p as *mut u64 as *mut c_void,
            &mut pm as *mut u64 as *mut c_void,
            &mut ps as *mut u64 as *mut c_void,
            &mut pi as *mut u64 as *mut c_void,
            &mut pv as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut vi as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_logits_topk64_z_s1 ABI.
        unsafe {
            self.k.logits_topk64_z_s1.launch(
                (COMPACT_LOGITS_PARTS as u32, m as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut p1,
            )?;
        }
        let mut out_p = self.doorbell.m_compact_logits.as_device_ptr();
        let mut np = COMPACT_LOGITS_PARTS as i32;
        let mut p2 = [
            &mut pm as *mut u64 as *mut c_void,
            &mut ps as *mut u64 as *mut c_void,
            &mut pi as *mut u64 as *mut c_void,
            &mut pv as *mut u64 as *mut c_void,
            &mut desc_p as *mut u64 as *mut c_void,
            &mut out_p as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut np as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_logits_topk64_z_s2 ABI.
        unsafe {
            self.k
                .logits_topk64_z_s2
                .launch((m as u32, 1, 1), (256, 1, 1), 0, stream, &mut p2)
        }
    }

    pub(crate) fn read_compact_logits_wire(&self, m: usize) -> Vec<CompactLogitsRow> {
        let mut out = Vec::with_capacity(m);
        let base = self.doorbell.m_compact_logits.as_ptr() as *const CompactLogitsWire;
        for row in 0..m {
            // SAFETY: stream_compute has synchronized after k_logits_topk64_z_s2 wrote m rows.
            let w = unsafe { core::ptr::read_volatile(base.add(row)) };
            let cnt = (w.count.max(0) as usize).min(COMPACT_LOGITS_TOP_K);
            let mut pairs = Vec::with_capacity(cnt);
            for k in 0..cnt {
                let id = w.ids[k];
                if id >= 0 && (id as usize) < self.vocab_size {
                    pairs.push((id as usize, w.vals[k]));
                }
            }
            out.push(CompactLogitsRow {
                max_logit: w.max_logit,
                sum_exp_all: w.sum_exp_all,
                pairs,
            });
        }
        out
    }

    pub fn wait_external_event(&self, ev: &CudaEvent) -> Result<(), String> {
        self.stream_compute.wait_event(ev)
    }

    pub fn flush_expert_profile(&self) -> Result<(), String> {
        if let Some(path) = &self.expert_profile_path {
            self.vcache.flush_profile_counts(path)?;
        }
        Ok(())
    }

    pub fn vram_bytes(&self) -> usize {
        let dense: usize = self.grids.bytes()
            + self.token_embd.bytes()
            + self.output_hc_norm.bytes()
            + self.output_hc_down.bytes()
            + self.output_hc_up.bytes()
            + self.output_weight.bytes()
            + self.layers.iter().map(Qwen4LayerDev::bytes).sum::<usize>()
            + self.mtp_head.as_ref().map_or(0, Qwen4MtpHeadDev::vram_bytes)
            + self.mtp_block.as_ref().map_or(0, Qwen4LayerDev::bytes);
        let slots: usize = self.slots.iter().map(Qwen4SlotState::vram_bytes).sum();
        let shadow = self.spec_shadow.as_ref().map_or(0, MtpSpecShadow::vram_bytes)
            + self
                .spec_shadows_extra
                .iter()
                .filter_map(|o| o.as_ref())
                .map(MtpSpecShadow::vram_bytes)
                .sum::<usize>();
        let dflash2 = self.dflash2.as_ref().map_or(0, Dflash2GpuState::vram_bytes);
        dense
            + slots
            + shadow
            + dflash2
            + self.slot_ptrs.vram_bytes()
            + self.scratch.vram_bytes()
            + self.doorbell.vram_bytes()
            + self.l2pf.vram_bytes()
            + self.vcache.vram_bytes()
    }

    pub(crate) fn ensure_kv_mapped(
        &mut self,
        slot_id: usize,
        needed_tokens: usize,
    ) -> Result<(), String> {
        let need_fixed = self.slots[slot_id].needed_fixed_vmm_chunks();
        let need_kv = self.slots[slot_id].qsa_kv.needed_vmm_chunks(needed_tokens);
        let need_idx = self.slots[slot_id]
            .qsa_idx_pool
            .needed_vmm_chunks(needed_tokens);
        let need_chunks = need_fixed + need_kv + need_idx;
        if need_chunks == 0 {
            return Ok(());
        }
        let mut donors = self.vcache.shrink_for_kv(need_chunks, &self.stream_compute)?;
        if need_fixed > 0 {
            let _ = self.slots[slot_id].ensure_fixed_mapped(
                &self.ctx,
                &mut donors,
                &self.stream_compute,
            )?;
        }
        if need_kv > 0 {
            let _ = self.slots[slot_id]
                .qsa_kv
                .grow_vmm_to(&self.ctx, needed_tokens, &mut donors)?;
        }
        if need_idx > 0 {
            let _ = self.slots[slot_id].qsa_idx_pool.grow_vmm_to(
                &self.ctx,
                needed_tokens,
                &mut donors,
            )?;
        }
        if !donors.is_empty() {
            let _ = self.vcache.regrow_from_kv(donors, &self.stream_compute)?;
        }
        self.cpu_moe
            .sync_warm_residency(|il, eid| self.vcache.peek(il, eid).is_some());
        Ok(())
    }

    pub(crate) fn launch_fwht256(
        &self,
        buf_f32: u64,
        n_vecs: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_vecs == 0 {
            return Ok(());
        }
        let mut x = buf_f32;
        let mut nv = n_vecs as i32;
        let mut p = [
            &mut x as *mut u64 as *mut c_void,
            &mut nv as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_fwht256_inplace(float*, int) ABI.
        unsafe {
            self.k
                .fwht256_inplace
                .launch((n_vecs as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)
        }
    }

    pub fn phase_telemetry(&self) -> Qwen4PhaseTelemetry {
        Qwen4PhaseTelemetry::from_runtime(self)
    }

    pub fn dflash2_taps_dptr(&self) -> u64 {
        self.scratch.dflash2_taps.as_device_ptr()
    }

    pub fn download_dflash2_taps(&self, m: usize, dst: &mut [f32]) -> Result<(), String> {
        let need = m * self.dflash2_tap_layers.len() * self.cfg.n_embd;
        if m == 0 || m > DECODE_BATCH_MAX || dst.len() < need {
            return Err(format!(
                "download_dflash2_taps invalid m={m} dst_len={} need={need}",
                dst.len()
            ));
        }
        self.ctx.set_current()?;
        self.scratch
            .dflash2_taps
            .download_at_async(0, &mut dst[..need], &self.stream_compute)?;
        self.stream_compute.synchronize()
    }

    pub(crate) fn launch_hc_mean_tap_if_needed(
        &self,
        il: usize,
        res_hc: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if !self.capture_dflash2_taps {
            return Ok(());
        }
        let Some(tap_slot) = self.dflash2_tap_layers.iter().position(|&l| l == il) else {
            return Ok(());
        };
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let total = m * d;
        let grid_x = ((total + 255) / 256) as u32;
        let mut rh = res_hc;
        let mut dst = self.scratch.dflash2_taps.as_device_ptr();
        let mut mi = m as i32;
        let mut di = d as i32;
        let mut hci = hc as i32;
        let mut ts = tap_slot as i32;
        let mut nt = self.dflash2_tap_layers.len() as i32;
        let mut params = [
            &mut rh as *mut u64 as *mut c_void,
            &mut dst as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
            &mut hci as *mut i32 as *mut c_void,
            &mut ts as *mut i32 as *mut c_void,
            &mut nt as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_hc_mean_tap_f32 ABI.
        unsafe {
            self.k
                .hc_mean_tap_f32
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub(crate) fn launch_argmax_top1_prob_to_mapped(
        &self,
        logits: u64,
        out_mapped: u64,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let mut lg = logits;
        let mut pm = self.scratch.argmax_part_max.as_device_ptr();
        let mut ps = self.scratch.argmax_part_sum.as_device_ptr();
        let mut pi = self.scratch.argmax_part_idx.as_device_ptr();
        let mut vi = self.vocab_size as i32;
        let mut p1 = [
            &mut lg as *mut u64 as *mut c_void,
            &mut pm as *mut u64 as *mut c_void,
            &mut ps as *mut u64 as *mut c_void,
            &mut pi as *mut u64 as *mut c_void,
            &mut vi as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_argmax_top1_prob_s1 ABI.
        unsafe {
            self.k.argmax_top1_prob_s1.launch(
                (ARGMAX_PARTS as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut p1,
            )?;
        }
        let mut out_p = out_mapped;
        let mut np = ARGMAX_PARTS as i32;
        let mut p2 = [
            &mut pm as *mut u64 as *mut c_void,
            &mut ps as *mut u64 as *mut c_void,
            &mut pi as *mut u64 as *mut c_void,
            &mut out_p as *mut u64 as *mut c_void,
            &mut np as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_argmax_top1_prob_s2 ABI.
        unsafe {
            self.k
                .argmax_top1_prob_s2
                .launch((1, 1, 1), (128, 1, 1), 0, stream, &mut p2)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_launch_hc_down_silu_m1(
        &self,
        w_down_ptr: u64,
        w_down_ty: GgmlType,
        w_down_soa: bool,
        w_down_rows: usize,
        w_inj_opt: Option<(u64, GgmlType, bool)>,
        xn_f32: u64,
        xn_q8: u64,
        lo_out: u64,
        inject_out: u64,
        stream: &CudaStream,
    ) -> Result<bool, String> {
        let hc = self.cfg.hc_mult;
        let hc_lr = self.cfg.hc_low_rank;
        let hc_dim = self.cfg.hc_dim();
        let total_rows = if inject_out != 0 { hc_lr + hc } else { hc_lr };
        let (w_inj_ptr, inj_matches_bf16, inj_matches_q8) = match w_inj_opt {
            Some((p, ty, soa)) => (
                p,
                ty == GgmlType::BF16,
                ty == GgmlType::Q8_0 && soa,
            ),
            None => (0u64, true, true),
        };
        if w_down_ty == GgmlType::BF16 && inj_matches_bf16 {
            let mut wd = w_down_ptr;
            let mut wi = w_inj_ptr;
            let mut xf = xn_f32;
            let mut lo = lo_out;
            let mut io = inject_out;
            let mut lri = hc_lr as i32;
            let mut hci = hc as i32;
            let mut ki = hc_dim as i32;
            let mut p = [
                &mut wd as *mut u64 as *mut c_void,
                &mut wi as *mut u64 as *mut c_void,
                &mut xf as *mut u64 as *mut c_void,
                &mut lo as *mut u64 as *mut c_void,
                &mut io as *mut u64 as *mut c_void,
                &mut lri as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_hc_down_inject_silu_bf16_m1 ABI.
            unsafe {
                self.k.hc_down_inject_silu_bf16_m1.launch(
                    (total_rows as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
            return Ok(true);
        }
        if w_down_ty == GgmlType::Q8_0 && w_down_soa && inj_matches_q8 && (hc_dim & 31) == 0 {
            let mut wd = w_down_ptr;
            let mut wi = w_inj_ptr;
            let mut xq = xn_q8;
            let mut lo = lo_out;
            let mut io = inject_out;
            let mut nd = w_down_rows as i32;
            let mut lri = hc_lr as i32;
            let mut hci = hc as i32;
            let mut ki = hc_dim as i32;
            let mut p = [
                &mut wd as *mut u64 as *mut c_void,
                &mut wi as *mut u64 as *mut c_void,
                &mut xq as *mut u64 as *mut c_void,
                &mut lo as *mut u64 as *mut c_void,
                &mut io as *mut u64 as *mut c_void,
                &mut nd as *mut i32 as *mut c_void,
                &mut lri as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_hc_down_inject_silu_q8_0_soa_m1 ABI.
            unsafe {
                self.k.hc_down_inject_silu_q8_0_soa_m1.launch(
                    (total_rows as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
            return Ok(true);
        }
        Ok(false)
    }

    pub(crate) fn launch_quantize_q8_1(
        &self,
        x_f32: u64,
        q8_out: u64,
        rows: usize,
        k_cols: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        assert!(k_cols % 32 == 0);
        let total_blks = rows * (k_cols / 32);
        let grid_x = ((total_blks + 3) / 4) as u32;
        let mut x = x_f32;
        let mut q = q8_out;
        let mut r = rows as i32;
        let mut k = k_cols as i32;
        let mut params = [
            &mut x as *mut u64 as *mut c_void,
            &mut q as *mut u64 as *mut c_void,
            &mut r as *mut i32 as *mut c_void,
            &mut k as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types and pointers match k_quantize_q8_1 ABI.
        unsafe {
            self.k
                .quantize_q8_1
                .launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub(crate) fn launch_f32_to_f16(
        &self,
        src_f32: u64,
        dst_f16: u64,
        n_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_elems == 0 {
            return Ok(());
        }
        let n4 = (n_elems + 3) / 4;
        let grid_x = ((n4 + 255) / 256) as u32;
        let mut s = src_f32;
        let mut d = dst_f16;
        let mut n = n_elems as i32;
        let mut params = [
            &mut s as *mut u64 as *mut c_void,
            &mut d as *mut u64 as *mut c_void,
            &mut n as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types and pointers match k_f32_to_f16 ABI.
        unsafe {
            self.k
                .f32_to_f16
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub(crate) fn launch_swiglu_interleaved_f32_to_f16(
        &self,
        gu_f32: u64,
        dst_f16: u64,
        m: usize,
        ff: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m == 0 || ff == 0 {
            return Ok(());
        }
        assert!(ff % 4 == 0);
        let n4 = m * (ff / 4);
        let grid_x = ((n4 + 255) / 256) as u32;
        let mut gu = gu_f32;
        let mut d = dst_f16;
        let mut mi = m as i32;
        let mut ffi = ff as i32;
        let mut params = [
            &mut gu as *mut u64 as *mut c_void,
            &mut d as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut ffi as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_swiglu_interleaved_f32_to_f16 ABI.
        unsafe {
            self.k
                .swiglu_interleaved_f32_to_f16
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub(crate) fn launch_swiglu_f32_to_f16(
        &self,
        gate: u64,
        up: u64,
        dst_f16: u64,
        n_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_elems == 0 {
            return Ok(());
        }
        let n4 = (n_elems + 3) / 4;
        let grid_x = ((n4 + 255) / 256) as u32;
        let mut g = gate;
        let mut u = up;
        let mut d = dst_f16;
        let mut n = n_elems as i32;
        let mut params = [
            &mut g as *mut u64 as *mut c_void,
            &mut u as *mut u64 as *mut c_void,
            &mut d as *mut u64 as *mut c_void,
            &mut n as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types and pointers match k_swiglu_f32_to_f16 ABI.
        unsafe {
            self.k
                .swiglu_f32_to_f16
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub(crate) fn launch_add_inplace(
        &self,
        dst: u64,
        src: u64,
        n_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let grid_x = ((n_elems + 255) / 256) as u32;
        let mut d = dst;
        let mut s = src;
        let mut n = n_elems as i32;
        let mut params = [
            &mut d as *mut u64 as *mut c_void,
            &mut s as *mut u64 as *mut c_void,
            &mut n as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types and pointers match k_add_inplace ABI.
        unsafe {
            self.k
                .add_inplace
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub(crate) fn launch_split_rows_f32(
        &self,
        src: u64,
        dst_a: u64,
        dst_b: u64,
        m: usize,
        cols_a: usize,
        cols_b: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let total = m * (cols_a + cols_b);
        let grid_x = ((total + 255) / 256) as u32;
        let mut s = src;
        let mut da = dst_a;
        let mut db = dst_b;
        let mut mi = m as i32;
        let mut ca = cols_a as i32;
        let mut cb = cols_b as i32;
        let mut params = [
            &mut s as *mut u64 as *mut c_void,
            &mut da as *mut u64 as *mut c_void,
            &mut db as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut ca as *mut i32 as *mut c_void,
            &mut cb as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types and pointers match k_split_rows_f32 ABI.
        unsafe {
            self.k
                .split_rows_f32
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_gemv_raw(
        &self,
        w_ptr: u64,
        ty: GgmlType,
        is_q8_soa: bool,
        x_f32: u64,
        x_q8: u64,
        y_f32: u64,
        m: usize,
        n_rows: usize,
        k_cols: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        assert!(m > 0 && n_rows > 0 && k_cols > 0);
        let mut off = 0usize;
        while off < m {
            let chunk = (m - off).min(DECODE_BATCH_MAX);
            let x_cur = if ty_uses_f32_act(ty) {
                x_f32 + (off * k_cols * 4) as u64
            } else {
                x_q8 + (off * (k_cols / 32) * Q8_1_BLOCK_BYTES) as u64
            };
            let y_cur = y_f32 + (off * n_rows * 4) as u64;
            let mut w = w_ptr;
            let mut x = x_cur;
            let mut y = y_cur;
            let mut mi = chunk as i32;
            let mut ni = n_rows as i32;
            let mut ki = k_cols as i32;

            match ty {
                GgmlType::BF16 => {
                    if chunk == 1 {
                        let aligned16 = (k_cols & 7) == 0 && ((w_ptr | x_cur) & 15) == 0;
                        let mut params = [
                            &mut w as *mut u64 as *mut c_void,
                            &mut x as *mut u64 as *mut c_void,
                            &mut y as *mut u64 as *mut c_void,
                            &mut ni as *mut i32 as *mut c_void,
                            &mut ki as *mut i32 as *mut c_void,
                        ];
                        if aligned16 && n_rows <= 512 && k_cols >= 1024 {
                            // SAFETY: Argument types and 16B alignment match k_gemv_bf16_f32_m1_row1 ABI.
                            unsafe {
                                self.k.gemv_bf16_m1_row1.launch(
                                    (n_rows as u32, 1, 1),
                                    (128, 1, 1),
                                    0,
                                    stream,
                                    &mut params,
                                )?;
                            }
                        } else if aligned16 && k_cols <= 512 {
                            let grid_x = ((n_rows + 15) / 16) as u32;
                            // SAFETY: Argument types and 16B alignment match k_gemv_bf16_f32_m1_sub8 ABI.
                            unsafe {
                                self.k.gemv_bf16_m1_sub8.launch(
                                    (grid_x, 1, 1),
                                    (128, 1, 1),
                                    0,
                                    stream,
                                    &mut params,
                                )?;
                            }
                        } else {
                            let grid_x = ((n_rows + 3) / 4) as u32;
                            // SAFETY: Argument types match k_gemv_bf16_f32_m1_w4 ABI.
                            unsafe {
                                self.k.gemv_bf16_m1_w4.launch(
                                    (grid_x, 1, 1),
                                    (128, 1, 1),
                                    0,
                                    stream,
                                    &mut params,
                                )?;
                            }
                        }
                    } else {
                        let grid_x = ((n_rows + 3) / 4) as u32;
                        let mut params = [
                            &mut w as *mut u64 as *mut c_void,
                            &mut x as *mut u64 as *mut c_void,
                            &mut y as *mut u64 as *mut c_void,
                            &mut mi as *mut i32 as *mut c_void,
                            &mut ni as *mut i32 as *mut c_void,
                            &mut ki as *mut i32 as *mut c_void,
                        ];
                        // SAFETY: Argument types and grid match k_gemv_bf16_f32 ABI (4 warps = 4 rows/CTA).
                        unsafe {
                            self.k
                                .gemv_bf16
                                .launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)?;
                        }
                    }
                }
                GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::IQ4_XS
                    if chunk == 1
                        && ((ty == GgmlType::Q6_K && (w_ptr & 1) == 0)
                            || (ty != GgmlType::Q6_K && (w_ptr & 7) == 0)) =>
                {
                    let func = match ty {
                        GgmlType::Q4_K => &self.k.gemv_q4_k_m1,
                        GgmlType::Q5_K => &self.k.gemv_q5_k_m1,
                        GgmlType::Q6_K => &self.k.gemv_q6_k_m1,
                        GgmlType::IQ4_XS => &self.k.gemv_iq4_xs_m1,
                        _ => unreachable!(),
                    };
                    let grid_x = ((n_rows + 15) / 16) as u32;
                    let mut params = [
                        &mut w as *mut u64 as *mut c_void,
                        &mut x as *mut u64 as *mut c_void,
                        &mut y as *mut u64 as *mut c_void,
                        &mut ni as *mut i32 as *mut c_void,
                        &mut ki as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types and alignment match k_gemv_*_q8_1_m1 ABI (16 rows/CTA).
                    unsafe { func.launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)? };
                }
                GgmlType::Q2_0 if chunk == 1 && (w_ptr & 1) == 0 && (k_cols & 63) == 0 => {
                    let grid_x = ((n_rows + 15) / 16) as u32;
                    let mut params = [
                        &mut w as *mut u64 as *mut c_void,
                        &mut x as *mut u64 as *mut c_void,
                        &mut y as *mut u64 as *mut c_void,
                        &mut ni as *mut i32 as *mut c_void,
                        &mut ki as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_gemv_q2_0_q8_1_m1 ABI (16 rows/CTA).
                    unsafe {
                        self.k
                            .gemv_q2_0_m1
                            .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)?;
                    }
                }
                GgmlType::F32
                | GgmlType::F16
                | GgmlType::Q8_0
                | GgmlType::Q4_K
                | GgmlType::Q5_K
                | GgmlType::Q6_K
                | GgmlType::IQ4_NL
                | GgmlType::Q2_0
                | GgmlType::IQ4_XS => {
                    let func = match ty {
                        GgmlType::F32 => &self.k.gemv_f32,
                        GgmlType::F16 => &self.k.gemv_f16,
                        GgmlType::Q8_0 if is_q8_soa => &self.k.gemv_q8_0_soa,
                        GgmlType::Q8_0 => &self.k.gemv_q8_0,
                        GgmlType::Q4_K => &self.k.gemv_q4_k,
                        GgmlType::Q5_K => &self.k.gemv_q5_k,
                        GgmlType::Q6_K => &self.k.gemv_q6_k,
                        GgmlType::IQ4_NL => &self.k.gemv_iq4_nl,
                        GgmlType::Q2_0 => &self.k.gemv_q2_0,
                        GgmlType::IQ4_XS => &self.k.gemv_iq4_xs,
                        _ => unreachable!(),
                    };
                    let grid_x = ((n_rows + 7) / 8) as u32;
                    let mut params = [
                        &mut w as *mut u64 as *mut c_void,
                        &mut x as *mut u64 as *mut c_void,
                        &mut y as *mut u64 as *mut c_void,
                        &mut mi as *mut i32 as *mut c_void,
                        &mut ni as *mut i32 as *mut c_void,
                        &mut ki as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types and grid match k_gemv_* ABI (8 warps = 8 rows/CTA).
                    unsafe { func.launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)? };
                }
                GgmlType::IQ3_S
                | GgmlType::IQ3_XXS
                | GgmlType::IQ2_S
                | GgmlType::IQ2_XS
                | GgmlType::IQ2_XXS
                | GgmlType::IQ1_M => {
                    let (func, grid_ptr, block_x, rows_per_cta) = match ty {
                        GgmlType::IQ3_S => {
                            (&self.k.gemv_iq3_s, self.grids.iq3s_grid.as_device_ptr(), 256u32, 8usize)
                        }
                        GgmlType::IQ3_XXS => (
                            &self.k.gemv_iq3_xxs,
                            self.grids.iq3xxs_grid.as_device_ptr(),
                            256u32,
                            8usize,
                        ),
                        GgmlType::IQ2_S => {
                            (&self.k.gemv_iq2_s, self.grids.iq2s_grid.as_device_ptr(), 256u32, 8usize)
                        }
                        GgmlType::IQ2_XS => (
                            &self.k.gemv_iq2_xs,
                            self.grids.iq2xs_grid.as_device_ptr(),
                            256u32,
                            8usize,
                        ),
                        GgmlType::IQ2_XXS => (
                            &self.k.gemv_iq2_xxs,
                            self.grids.iq2xxs_grid.as_device_ptr(),
                            256u32,
                            8usize,
                        ),
                        GgmlType::IQ1_M => (
                            &self.k.gemv_iq1_m,
                            self.grids.iq1s_grid.as_device_ptr(),
                            512u32,
                            16usize,
                        ),
                        _ => unreachable!(),
                    };
                    let mut gp = grid_ptr;
                    let grid_x = ((n_rows + rows_per_cta - 1) / rows_per_cta) as u32;
                    let mut params = [
                        &mut w as *mut u64 as *mut c_void,
                        &mut x as *mut u64 as *mut c_void,
                        &mut y as *mut u64 as *mut c_void,
                        &mut gp as *mut u64 as *mut c_void,
                        &mut mi as *mut i32 as *mut c_void,
                        &mut ni as *mut i32 as *mut c_void,
                        &mut ki as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types and grid match k_gemv_iq*_q8_1(W, X, Y, grid, M, N, K) ABI.
                    unsafe { func.launch((grid_x, 1, 1), (block_x, 1, 1), 0, stream, &mut params)? };
                }
                other => {
                    return Err(format!("unsupported GEMV weight quant {other:?}"));
                }
            }
            off += chunk;
        }
        Ok(())
    }

    pub(crate) fn launch_gemv(
        &self,
        w: &DevWeight,
        x_f32: u64,
        x_q8: u64,
        y_f32: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_gemv_raw(
            w.dptr(),
            w.ty,
            w.is_q8_soa,
            x_f32,
            x_q8,
            y_f32,
            m,
            w.n_rows,
            w.n_cols,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_dequant_f16(
        &self,
        w_ptr: u64,
        ty: GgmlType,
        is_q8_soa: bool,
        is_soa16: bool,
        dst_f16: u64,
        n_rows: usize,
        k_cols: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let mut w = w_ptr;
        let mut d = dst_f16;
        let mut ni = n_rows as i32;
        let mut ki = k_cols as i32;
        if is_soa16 {
            let nb = match ty {
                GgmlType::IQ4_NL => k_cols / 32,
                GgmlType::Q2_0 => k_cols / 64,
                _ => k_cols / 256,
            };
            let total_tile_blks = (n_rows / 16) * nb;
            let grid_x = ((total_tile_blks + 7) / 8) as u32;
            match ty {
                GgmlType::IQ4_XS | GgmlType::IQ4_NL | GgmlType::Q2_0 => {
                    let func = match ty {
                        GgmlType::IQ4_XS => &self.k.dequant_iq4_xs_soa16_f16,
                        GgmlType::IQ4_NL => &self.k.dequant_iq4_nl_soa16_f16,
                        GgmlType::Q2_0 => &self.k.dequant_q2_0_soa16_f16,
                        _ => unreachable!(),
                    };
                    let mut params = [
                        &mut w as *mut u64 as *mut c_void,
                        &mut d as *mut u64 as *mut c_void,
                        &mut ni as *mut i32 as *mut c_void,
                        &mut ki as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_dequant_*_soa16_f16(W, dst, N, K) ABI.
                    return unsafe { func.launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params) };
                }
                GgmlType::IQ3_S
                | GgmlType::IQ3_XXS
                | GgmlType::IQ2_S
                | GgmlType::IQ2_XS
                | GgmlType::IQ2_XXS
                | GgmlType::IQ1_M => {
                    let (func, grid_ptr) = match ty {
                        GgmlType::IQ3_S => (&self.k.dequant_iq3_s_soa16_f16, self.grids.iq3s_grid.as_device_ptr()),
                        GgmlType::IQ3_XXS => (&self.k.dequant_iq3_xxs_soa16_f16, self.grids.iq3xxs_grid.as_device_ptr()),
                        GgmlType::IQ2_S => (&self.k.dequant_iq2_s_soa16_f16, self.grids.iq2s_grid.as_device_ptr()),
                        GgmlType::IQ2_XS => (&self.k.dequant_iq2_xs_soa16_f16, self.grids.iq2xs_grid.as_device_ptr()),
                        GgmlType::IQ2_XXS => (&self.k.dequant_iq2_xxs_soa16_f16, self.grids.iq2xxs_grid.as_device_ptr()),
                        GgmlType::IQ1_M => (&self.k.dequant_iq1_m_soa16_f16, self.grids.iq1s_grid.as_device_ptr()),
                        _ => unreachable!(),
                    };
                    let mut gp = grid_ptr;
                    let mut params = [
                        &mut w as *mut u64 as *mut c_void,
                        &mut d as *mut u64 as *mut c_void,
                        &mut gp as *mut u64 as *mut c_void,
                        &mut ni as *mut i32 as *mut c_void,
                        &mut ki as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_dequant_iq*_soa16_f16(W, dst, grid, N, K) ABI.
                    return unsafe { func.launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params) };
                }
                _ => {}
            }
        }

        match ty {
            GgmlType::F32 => self.launch_f32_to_f16(w_ptr, dst_f16, n_rows * k_cols, stream),
            GgmlType::F16 => Ok(()),
            GgmlType::BF16 => {
                let mut total = (n_rows * k_cols) as i32;
                let grid_x = ((n_rows * k_cols + 255) / 256) as u32;
                let mut params = [
                    &mut w as *mut u64 as *mut c_void,
                    &mut d as *mut u64 as *mut c_void,
                    &mut total as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_dequant_bf16_f16 ABI.
                unsafe {
                    self.k
                        .dequant_bf16_f16
                        .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
                }
            }
            GgmlType::Q8_0 | GgmlType::IQ4_NL => {
                let func = match ty {
                    GgmlType::Q8_0 if is_q8_soa => &self.k.dequant_q8_0_soa_f16,
                    GgmlType::Q8_0 => &self.k.dequant_q8_0_f16,
                    GgmlType::IQ4_NL => &self.k.dequant_iq4_nl_f16,
                    _ => unreachable!(),
                };
                let blks = n_rows * (k_cols / 32);
                let raw_gx = ((blks + 7) / 8) as u32;
                let grid_x = if ty == GgmlType::IQ4_NL {
                    raw_gx.min(272)
                } else {
                    raw_gx
                };
                let mut params = [
                    &mut w as *mut u64 as *mut c_void,
                    &mut d as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_dequant_{q8_0,iq4_nl}_f16 ABI.
                unsafe { func.launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params) }
            }
            GgmlType::Q2_0 => {
                let blks = n_rows * (k_cols / 64);
                let grid_x = (((blks + 7) / 8) as u32).min(272);
                let mut params = [
                    &mut w as *mut u64 as *mut c_void,
                    &mut d as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_dequant_q2_0_f16 ABI.
                unsafe {
                    self.k
                        .dequant_q2_0_f16
                        .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
                }
            }
            GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::IQ4_XS => {
                let func = match ty {
                    GgmlType::Q4_K => &self.k.dequant_q4_k_f16,
                    GgmlType::Q5_K => &self.k.dequant_q5_k_f16,
                    GgmlType::Q6_K => &self.k.dequant_q6_k_f16,
                    GgmlType::IQ4_XS => &self.k.dequant_iq4_xs_f16,
                    _ => unreachable!(),
                };
                let blks = n_rows * (k_cols / 256);
                let raw_gx = ((blks + 7) / 8) as u32;
                let grid_x = if ty == GgmlType::IQ4_XS {
                    raw_gx.min(272)
                } else {
                    raw_gx
                };
                let mut params = [
                    &mut w as *mut u64 as *mut c_void,
                    &mut d as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_dequant_{q4_k,q5_k,q6_k,iq4_xs}_f16 ABI.
                unsafe { func.launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params) }
            }
            GgmlType::IQ3_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ2_S
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_XXS
            | GgmlType::IQ1_M => {
                let (func, grid_ptr, block_x, warps, max_gx) = match ty {
                    GgmlType::IQ3_S => (&self.k.dequant_iq3_s_f16, self.grids.iq3s_grid.as_device_ptr(), 256u32, 8usize, 272u32),
                    GgmlType::IQ3_XXS => (&self.k.dequant_iq3_xxs_f16, self.grids.iq3xxs_grid.as_device_ptr(), 256u32, 8usize, 272u32),
                    GgmlType::IQ2_S => (&self.k.dequant_iq2_s_f16, self.grids.iq2s_grid.as_device_ptr(), 256u32, 8usize, 272u32),
                    GgmlType::IQ2_XS => (&self.k.dequant_iq2_xs_f16, self.grids.iq2xs_grid.as_device_ptr(), 256u32, 8usize, 272u32),
                    GgmlType::IQ2_XXS => (&self.k.dequant_iq2_xxs_f16, self.grids.iq2xxs_grid.as_device_ptr(), 256u32, 8usize, 272u32),
                    GgmlType::IQ1_M => (&self.k.dequant_iq1_m_f16, self.grids.iq1s_grid.as_device_ptr(), 512u32, 16usize, 136u32),
                    _ => unreachable!(),
                };
                let mut gp = grid_ptr;
                let blks = n_rows * (k_cols / 256);
                let grid_x = (((blks + warps - 1) / warps) as u32).min(max_gx);
                let mut params = [
                    &mut w as *mut u64 as *mut c_void,
                    &mut d as *mut u64 as *mut c_void,
                    &mut gp as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_dequant_iq*_f16(W, dst, grid, N, K) ABI.
                unsafe { func.launch((grid_x, 1, 1), (block_x, 1, 1), 0, stream, &mut params) }
            }
            other => Err(format!("unsupported dequant_f16 quant {other:?}")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_dequant_r4_f16(
        &self,
        w_r4_ptr: u64,
        ty: GgmlType,
        dst_f16: u64,
        n_rows: usize,
        k_cols: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        assert!(n_rows % 4 == 0);
        let mut w = w_r4_ptr;
        let mut d = dst_f16;
        let mut ni = n_rows as i32;
        let mut ki = k_cols as i32;
        match ty {
            GgmlType::IQ4_XS | GgmlType::IQ4_NL | GgmlType::Q2_0 => {
                let (func, nb) = match ty {
                    GgmlType::IQ4_XS => (&self.k.dequant_r4_f16_iq4_xs, k_cols / 256),
                    GgmlType::IQ4_NL => (&self.k.dequant_r4_f16_iq4_nl, k_cols / 64),
                    GgmlType::Q2_0 => (&self.k.dequant_r4_f16_q2_0, k_cols / 64),
                    _ => unreachable!(),
                };
                let total_r4 = (n_rows / 4) * nb;
                let grid_x = (((total_r4 + 1) / 2) as u32).min(272);
                let mut params = [
                    &mut w as *mut u64 as *mut c_void,
                    &mut d as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_dequant_r4_f16_{iq4_xs,iq4_nl,q2_0} ABI.
                unsafe { func.launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params) }
            }
            GgmlType::IQ3_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ2_S
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_XXS
            | GgmlType::IQ1_M => {
                let (func, grid_ptr, block_x, r4_per_cta, max_gx) = match ty {
                    GgmlType::IQ3_S => (&self.k.dequant_r4_f16_iq3_s, self.grids.iq3s_grid.as_device_ptr(), 256u32, 2usize, 272u32),
                    GgmlType::IQ3_XXS => (&self.k.dequant_r4_f16_iq3_xxs, self.grids.iq3xxs_grid.as_device_ptr(), 256u32, 2usize, 272u32),
                    GgmlType::IQ2_S => (&self.k.dequant_r4_f16_iq2_s, self.grids.iq2s_grid.as_device_ptr(), 256u32, 2usize, 272u32),
                    GgmlType::IQ2_XS => (&self.k.dequant_r4_f16_iq2_xs, self.grids.iq2xs_grid.as_device_ptr(), 256u32, 2usize, 272u32),
                    GgmlType::IQ2_XXS => (&self.k.dequant_r4_f16_iq2_xxs, self.grids.iq2xxs_grid.as_device_ptr(), 256u32, 2usize, 272u32),
                    GgmlType::IQ1_M => (&self.k.dequant_r4_f16_iq1_m, self.grids.iq1s_grid.as_device_ptr(), 512u32, 4usize, 136u32),
                    _ => unreachable!(),
                };
                let mut gp = grid_ptr;
                let total_r4 = (n_rows / 4) * (k_cols / 256);
                let grid_x = (((total_r4 + r4_per_cta - 1) / r4_per_cta) as u32).min(max_gx);
                let mut params = [
                    &mut w as *mut u64 as *mut c_void,
                    &mut d as *mut u64 as *mut c_void,
                    &mut gp as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_dequant_r4_f16_iq*(W, dst, grid, N, K) ABI.
                unsafe { func.launch((grid_x, 1, 1), (block_x, 1, 1), 0, stream, &mut params) }
            }
            other => Err(format!("unsupported dequant_r4_f16 quant {other:?}")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_linear_prefill_opt_f16(
        &self,
        w: &DevWeight,
        pre_f16: Option<u64>,
        x_f32: u64,
        x_q8: u64,
        x_f16: u64,
        y_f32: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if let Some(w_f16_ptr) = pre_f16 {
            return self
                .cublas
                .gemm_f16_tn_f32(w_f16_ptr, x_f16, y_f32, m, w.n_rows, w.n_cols, stream);
        }
        self.launch_linear_prefill(w, x_f32, x_q8, x_f16, y_f32, m, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_linear_prefill(
        &self,
        w: &DevWeight,
        x_f32: u64,
        x_q8: u64,
        x_f16: u64,
        y_f32: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m <= DECODE_BATCH_MAX || w.n_rows * w.n_cols > W_F16_SCRATCH_ELEMS {
            return self.launch_gemv(w, x_f32, x_q8, y_f32, m, stream);
        }
        let w_f16_ptr = if w.ty == GgmlType::F16 {
            w.dptr()
        } else {
            let dst = self.scratch.w_f16.as_device_ptr();
            self.launch_dequant_f16(
                w.dptr(),
                w.ty,
                w.is_q8_soa,
                false,
                dst,
                w.n_rows,
                w.n_cols,
                stream,
            )?;
            dst
        };
        self.cublas
            .gemm_f16_tn_f32(w_f16_ptr, x_f16, y_f32, m, w.n_rows, w.n_cols, stream)
    }

    pub(crate) fn repack_soa16_matrix(
        k: &Kernels,
        ty: GgmlType,
        w_ptr: u64,
        n_rows: usize,
        k_cols: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        assert!(n_rows % 16 == 0);
        let (func, tile_bytes) = match ty {
            GgmlType::IQ3_S => (&k.repack_iq3_s_soa16, 16 * (k_cols / 256) * 110),
            GgmlType::IQ4_XS => (&k.repack_iq4_xs_soa16, 16 * (k_cols / 256) * 136),
            GgmlType::IQ4_NL => (&k.repack_iq4_nl_soa16, 16 * (k_cols / 32) * 18),
            GgmlType::Q2_0 => (&k.repack_q2_0_soa16, 16 * (k_cols / 64) * 18),
            GgmlType::IQ2_S => (&k.repack_iq2_s_soa16, 16 * (k_cols / 256) * 82),
            GgmlType::IQ3_XXS => (&k.repack_iq3_xxs_soa16, 16 * (k_cols / 256) * 98),
            GgmlType::IQ2_XS => (&k.repack_iq2_xs_soa16, 16 * (k_cols / 256) * 74),
            GgmlType::IQ2_XXS => (&k.repack_iq2_xxs_soa16, 16 * (k_cols / 256) * 66),
            GgmlType::IQ1_M => (&k.repack_iq1_m_soa16, 16 * (k_cols / 256) * 56),
            _ => return Ok(()),
        };
        let grid_x = (n_rows / 16) as u32;
        let mut w = w_ptr;
        let mut ni = n_rows as i32;
        let mut ki = k_cols as i32;
        let mut params = [
            &mut w as *mut u64 as *mut c_void,
            &mut ni as *mut i32 as *mut c_void,
            &mut ki as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_repack_*_soa16 ABI with dynamic SMEM == tile_bytes.
        unsafe { func.launch((grid_x, 1, 1), (256, 1, 1), tile_bytes as u32, stream, &mut params) }
    }

    pub(crate) fn repack_r4_to_soa16_matrix(
        k: &Kernels,
        ty: GgmlType,
        src_r4: u64,
        dst_soa16: u64,
        n_rows: usize,
        k_cols: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        assert!(n_rows % 16 == 0);
        let func = match ty {
            GgmlType::IQ3_S => &k.repack_r4_to_soa16_iq3_s,
            GgmlType::IQ3_XXS => &k.repack_r4_to_soa16_iq3_xxs,
            GgmlType::IQ2_S => &k.repack_r4_to_soa16_iq2_s,
            GgmlType::IQ2_XS => &k.repack_r4_to_soa16_iq2_xs,
            GgmlType::IQ2_XXS => &k.repack_r4_to_soa16_iq2_xxs,
            GgmlType::IQ1_M => &k.repack_r4_to_soa16_iq1_m,
            GgmlType::IQ4_XS => &k.repack_r4_to_soa16_iq4_xs,
            GgmlType::IQ4_NL => &k.repack_r4_to_soa16_iq4_nl,
            GgmlType::Q2_0 => &k.repack_r4_to_soa16_q2_0,
            other => return Err(format!("unsupported repack_r4_to_soa16 quant {other:?}")),
        };
        let grid_x = (n_rows / 16) as u32;
        let mut s = src_r4;
        let mut d = dst_soa16;
        let mut ni = n_rows as i32;
        let mut ki = k_cols as i32;
        let mut params = [
            &mut s as *mut u64 as *mut c_void,
            &mut d as *mut u64 as *mut c_void,
            &mut ni as *mut i32 as *mut c_void,
            &mut ki as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_repack_r4_to_soa16_* ABI with 0 B SMEM.
        unsafe { func.launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params) }
    }

    pub(crate) fn repack_expert_slot_r4_to_soa16(
        k: &Kernels,
        d: usize,
        ff: usize,
        src_r4: ExpertSlotPtrs,
        dst_soa16: ExpertSlotPtrs,
        lay: &LayerExpertLayout,
        stream: &CudaStream,
    ) -> Result<(), String> {
        assert!(lay.gu_soa16 && lay.down_soa16);
        Self::repack_r4_to_soa16_matrix(
            k,
            lay.gate_ty,
            src_r4.gate_ptr,
            dst_soa16.gate_ptr,
            ff,
            d,
            stream,
        )?;
        Self::repack_r4_to_soa16_matrix(
            k,
            lay.up_ty,
            src_r4.up_ptr,
            dst_soa16.up_ptr,
            ff,
            d,
            stream,
        )?;
        Self::repack_r4_to_soa16_matrix(
            k,
            lay.down_ty,
            src_r4.down_ptr,
            dst_soa16.down_ptr,
            d,
            ff,
            stream,
        )
    }

    pub(crate) fn repack_expert_slot_soa16(
        k: &Kernels,
        d: usize,
        ff: usize,
        ptrs: ExpertSlotPtrs,
        lay: &LayerExpertLayout,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if lay.gu_soa16 {
            Self::repack_soa16_matrix(k, lay.gate_ty, ptrs.gate_ptr, ff, d, stream)?;
            Self::repack_soa16_matrix(k, lay.up_ty, ptrs.up_ptr, ff, d, stream)?;
        }
        if lay.down_soa16 {
            Self::repack_soa16_matrix(k, lay.down_ty, ptrs.down_ptr, d, ff, stream)?;
        }
        Ok(())
    }

    pub(crate) fn launch_hc_grouped_rmsnorm(
        &self,
        res_hc: u64,
        w_norm: u64,
        xn_f32: u64,
        xn_q8: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let mut r = res_hc;
        let mut w = w_norm;
        let mut yf = xn_f32;
        let mut yq = xn_q8;
        let mut mi = m as i32;
        let mut di = self.cfg.n_embd as i32;
        let mut hci = self.cfg.hc_mult as i32;
        let mut eps = self.cfg.rms_eps;
        let mut params = [
            &mut r as *mut u64 as *mut c_void,
            &mut w as *mut u64 as *mut c_void,
            &mut yf as *mut u64 as *mut c_void,
            &mut yq as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
            &mut hci as *mut i32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_hc_grouped_rmsnorm_q8_1 ABI.
        unsafe {
            self.k.hc_grouped_rmsnorm_q8_1.launch(
                ((m * self.cfg.hc_mult) as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_hc_mix_after_norm(
        &self,
        di: &HcDownInjectDev,
        up: &DevWeight,
        xn_f32: u64,
        xn_q8: u64,
        mixed_f32: u64,
        mixed_q8: u64,
        inject_out: u64,
        m: usize,
        use_prefill_tc: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_hc_mix_after_norm_predeq(
            di,
            up,
            None,
            None,
            None,
            xn_f32,
            xn_q8,
            mixed_f32,
            mixed_q8,
            inject_out,
            m,
            use_prefill_tc,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_hc_mix_after_norm_predeq(
        &self,
        di: &HcDownInjectDev,
        up: &DevWeight,
        pre_di0_f16: Option<u64>,
        pre_di1_f16: Option<u64>,
        pre_up_f16: Option<u64>,
        xn_f32: u64,
        xn_q8: u64,
        mixed_f32: u64,
        mixed_q8: u64,
        inject_out: u64,
        m: usize,
        use_prefill_tc: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let hc = self.cfg.hc_mult;
        let hc_lr = self.cfg.hc_low_rank;
        let hc_dim = self.cfg.hc_dim();
        let inv_hc = 1.0f32 / (hc as f32);

        let x_f16 = self.scratch.x_f16.as_device_ptr();
        if use_prefill_tc {
            self.launch_f32_to_f16(xn_f32, x_f16, m * hc_dim, stream)?;
        }

        let lo_f32 = self.scratch.hc_lo_f32.as_device_ptr();
        let lo_q8 = self.scratch.hc_lo_q8.as_device_ptr();
        let fused_di_done = if m == 1 && !use_prefill_tc {
            match di {
                HcDownInjectDev::Fused { down_inject } => self.try_launch_hc_down_silu_m1(
                    down_inject.dptr(),
                    down_inject.ty,
                    down_inject.is_q8_soa,
                    down_inject.n_rows,
                    None,
                    xn_f32,
                    xn_q8,
                    lo_f32,
                    inject_out,
                    stream,
                )?,
                HcDownInjectDev::Split { down, inject } => self.try_launch_hc_down_silu_m1(
                    down.dptr(),
                    down.ty,
                    down.is_q8_soa,
                    down.n_rows,
                    Some((inject.dptr(), inject.ty, inject.is_q8_soa)),
                    xn_f32,
                    xn_q8,
                    lo_f32,
                    inject_out,
                    stream,
                )?,
            }
        } else {
            false
        };
        if !fused_di_done {
            match di {
                HcDownInjectDev::Fused { down_inject } => {
                    let raw = self.scratch.hc_lo_inj.as_device_ptr();
                    if use_prefill_tc {
                        self.launch_linear_prefill_opt_f16(
                            down_inject,
                            pre_di0_f16,
                            xn_f32,
                            xn_q8,
                            x_f16,
                            raw,
                            m,
                            stream,
                        )?;
                    } else {
                        self.launch_gemv(down_inject, xn_f32, xn_q8, raw, m, stream)?;
                    }
                    let grid_x = (((hc_lr + hc) + 255) / 256) as u32;
                    let mut r_p = raw;
                    let mut l_p = lo_f32;
                    let mut i_p = inject_out;
                    let mut mi = m as i32;
                    let mut lri = hc_lr as i32;
                    let mut hci = hc as i32;
                    let mut fstride = (hc_lr + hc) as i32;
                    let mut params = [
                        &mut r_p as *mut u64 as *mut c_void,
                        &mut l_p as *mut u64 as *mut c_void,
                        &mut i_p as *mut u64 as *mut c_void,
                        &mut mi as *mut i32 as *mut c_void,
                        &mut lri as *mut i32 as *mut c_void,
                        &mut hci as *mut i32 as *mut c_void,
                        &mut fstride as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_hc_silu_scale_split ABI.
                    unsafe {
                        self.k
                            .hc_silu_scale_split
                            .launch((grid_x, m as u32, 1), (256, 1, 1), 0, stream, &mut params)?;
                    }
                }
                HcDownInjectDev::Split { down, inject } => {
                    let raw = self.scratch.hc_lo_inj.as_device_ptr();
                    if use_prefill_tc {
                        self.launch_linear_prefill_opt_f16(
                            down,
                            pre_di0_f16,
                            xn_f32,
                            xn_q8,
                            x_f16,
                            raw,
                            m,
                            stream,
                        )?;
                        self.launch_linear_prefill_opt_f16(
                            inject,
                            pre_di1_f16,
                            xn_f32,
                            xn_q8,
                            x_f16,
                            inject_out,
                            m,
                            stream,
                        )?;
                    } else {
                        self.launch_gemv(down, xn_f32, xn_q8, raw, m, stream)?;
                        self.launch_gemv(inject, xn_f32, xn_q8, inject_out, m, stream)?;
                    }
                    let grid_lo = ((hc_lr + 255) / 256) as u32;
                    let mut r_p = raw;
                    let mut l_p = lo_f32;
                    let mut zero_p = 0u64;
                    let mut mi = m as i32;
                    let mut lri = hc_lr as i32;
                    let mut hci = hc as i32;
                    let mut fstride = hc_lr as i32;
                    let mut params = [
                        &mut r_p as *mut u64 as *mut c_void,
                        &mut l_p as *mut u64 as *mut c_void,
                        &mut zero_p as *mut u64 as *mut c_void,
                        &mut mi as *mut i32 as *mut c_void,
                        &mut lri as *mut i32 as *mut c_void,
                        &mut hci as *mut i32 as *mut c_void,
                        &mut fstride as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: When inject_out==0, k_hc_silu_scale_split writes only lo_out.
                    unsafe {
                        self.k
                            .hc_silu_scale_split
                            .launch((grid_lo, m as u32, 1), (256, 1, 1), 0, stream, &mut params)?;
                    }
                    let total_inj = m * hc;
                    let grid_inj = ((total_inj + 255) / 256) as u32;
                    let mut inj_p = inject_out;
                    let mut sc = inv_hc;
                    let mut n_inj = total_inj as i32;
                    let mut p_inj = [
                        &mut inj_p as *mut u64 as *mut c_void,
                        &mut sc as *mut f32 as *mut c_void,
                        &mut n_inj as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_scale_inplace ABI.
                    unsafe {
                        self.k
                            .scale_inplace
                            .launch((grid_inj, 1, 1), (256, 1, 1), 0, stream, &mut p_inj)?;
                    }
                }
            }
        }

        if m == 1 && hc_lr <= 512 && up.ty == GgmlType::BF16 {
            let nb32 = (self.cfg.n_embd / 32) as u32;
            let mut wp = up.dptr();
            let mut lp = lo_f32;
            let mut xnp = xn_f32;
            let mut mf = mixed_f32;
            let mut mq = mixed_q8;
            let mut di_v = self.cfg.n_embd as i32;
            let mut hci = hc as i32;
            let mut lri = hc_lr as i32;
            let mut params = [
                &mut wp as *mut u64 as *mut c_void,
                &mut lp as *mut u64 as *mut c_void,
                &mut xnp as *mut u64 as *mut c_void,
                &mut mf as *mut u64 as *mut c_void,
                &mut mq as *mut u64 as *mut c_void,
                &mut di_v as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut lri as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_hc_up_mix_bf16_q8_1_m1 ABI.
            return unsafe {
                self.k
                    .hc_up_mix_bf16_q8_1_m1
                    .launch((nb32, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }

        if m == 1 && hc_lr <= 512 && up.ty == GgmlType::Q8_0 && up.is_q8_soa && (hc_lr & 31) == 0 {
            let nb32 = (self.cfg.n_embd / 32) as u32;
            let mut wp = up.dptr();
            let mut lp = lo_f32;
            let mut xnp = xn_f32;
            let mut mf = mixed_f32;
            let mut mq = mixed_q8;
            let mut di_v = self.cfg.n_embd as i32;
            let mut hci = hc as i32;
            let mut lri = hc_lr as i32;
            let mut params = [
                &mut wp as *mut u64 as *mut c_void,
                &mut lp as *mut u64 as *mut c_void,
                &mut xnp as *mut u64 as *mut c_void,
                &mut mf as *mut u64 as *mut c_void,
                &mut mq as *mut u64 as *mut c_void,
                &mut di_v as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut lri as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_hc_up_mix_q8_0_q8_1_m1 ABI.
            return unsafe {
                self.k
                    .hc_up_mix_q8_0_q8_1_m1
                    .launch((nb32, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }

        if (2..=DECODE_BATCH_MAX).contains(&m)
            && hc <= 4
            && hc_lr <= 512
            && up.ty == GgmlType::Q8_0
            && up.is_q8_soa
            && (hc_lr & 31) == 0
        {
            let nb32 = (self.cfg.n_embd / 32) as u32;
            let mut wp = up.dptr();
            let mut lp = lo_f32;
            let mut xnp = xn_f32;
            let mut mf = mixed_f32;
            let mut mq = mixed_q8;
            let mut mi = m as i32;
            let mut di_v = self.cfg.n_embd as i32;
            let mut hci = hc as i32;
            let mut lri = hc_lr as i32;
            let mut params = [
                &mut wp as *mut u64 as *mut c_void,
                &mut lp as *mut u64 as *mut c_void,
                &mut xnp as *mut u64 as *mut c_void,
                &mut mf as *mut u64 as *mut c_void,
                &mut mq as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di_v as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut lri as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_hc_up_mix_q8_0_q8_1_mt ABI.
            return unsafe {
                self.k
                    .hc_up_mix_q8_0_q8_1_mt
                    .launch((nb32, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }

        if !ty_uses_f32_act(up.ty)
            && (!use_prefill_tc
                || m <= DECODE_BATCH_MAX
                || up.n_rows * up.n_cols > W_F16_SCRATCH_ELEMS)
        {
            self.launch_quantize_q8_1(lo_f32, lo_q8, m, hc_lr, stream)?;
        }
        let gate_p = self.scratch.hc_gate.as_device_ptr();
        if use_prefill_tc {
            self.launch_f32_to_f16(lo_f32, x_f16, m * hc_lr, stream)?;
            self.launch_linear_prefill_opt_f16(
                up,
                pre_up_f16,
                lo_f32,
                lo_q8,
                x_f16,
                gate_p,
                m,
                stream,
            )?;
        } else {
            self.launch_gemv(up, lo_f32, lo_q8, gate_p, m, stream)?;
        }

        let nb32 = self.cfg.n_embd / 32;
        let grid_mix = ((m * nb32 + 3) / 4) as u32;
        let mut xnp = xn_f32;
        let mut gp = gate_p;
        let mut mf = mixed_f32;
        let mut mq = mixed_q8;
        let mut mi = m as i32;
        let mut di_v = self.cfg.n_embd as i32;
        let mut hci = hc as i32;
        let mut params = [
            &mut xnp as *mut u64 as *mut c_void,
            &mut gp as *mut u64 as *mut c_void,
            &mut mf as *mut u64 as *mut c_void,
            &mut mq as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut di_v as *mut i32 as *mut c_void,
            &mut hci as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_hc_mix_q8_1 ABI.
        unsafe {
            self.k
                .hc_mix_q8_1
                .launch((grid_mix, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub(crate) fn launch_hc_combine_inplace(
        &self,
        res_hc: u64,
        block_out: u64,
        inject: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let grid_x = (m * self.cfg.hc_mult) as u32;
        let mut r = res_hc;
        let mut b = block_out;
        let mut inj = inject;
        let mut mi = m as i32;
        let mut di = self.cfg.n_embd as i32;
        let mut hci = self.cfg.hc_mult as i32;
        let mut params = [
            &mut r as *mut u64 as *mut c_void,
            &mut b as *mut u64 as *mut c_void,
            &mut inj as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
            &mut hci as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_hc_combine_inplace ABI.
        unsafe {
            self.k
                .hc_combine_inplace
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_hc_combine_grouped_rmsnorm(
        &self,
        res_hc: u64,
        block_out: u64,
        inject: u64,
        w_norm: u64,
        xn_f32: u64,
        xn_q8: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let mut r = res_hc;
        let mut b = block_out;
        let mut inj = inject;
        let mut wn = w_norm;
        let mut yf = xn_f32;
        let mut yq = xn_q8;
        let mut mi = m as i32;
        let mut di = self.cfg.n_embd as i32;
        let mut hci = self.cfg.hc_mult as i32;
        let mut eps = self.cfg.rms_eps;
        let mut params = [
            &mut r as *mut u64 as *mut c_void,
            &mut b as *mut u64 as *mut c_void,
            &mut inj as *mut u64 as *mut c_void,
            &mut wn as *mut u64 as *mut c_void,
            &mut yf as *mut u64 as *mut c_void,
            &mut yq as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
            &mut hci as *mut i32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_hc_combine_grouped_rmsnorm_q8_1 ABI.
        unsafe {
            self.k.hc_combine_grouped_rmsnorm_q8_1.launch(
                ((m * self.cfg.hc_mult) as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    pub(crate) fn launch_hc_head_mix(
        &self,
        res_hc: u64,
        w_norm: u64,
        down: &DevWeight,
        up: &DevWeight,
        mixed_f32: u64,
        mixed_q8: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let xn_f32 = self.scratch.xn_f32.as_device_ptr();
        let xn_q8 = self.scratch.xn_q8.as_device_ptr();
        let norm_q8 = if ty_uses_f32_act(down.ty) { 0u64 } else { xn_q8 };
        self.launch_hc_grouped_rmsnorm(res_hc, w_norm, xn_f32, norm_q8, m, stream)?;

        let hc = self.cfg.hc_mult;
        let hc_lr = self.cfg.hc_low_rank;
        let raw = self.scratch.hc_lo_inj.as_device_ptr();
        let lo_f32 = self.scratch.hc_lo_f32.as_device_ptr();
        let lo_q8 = self.scratch.hc_lo_q8.as_device_ptr();
        let fused_head_done = if m == 1 {
            self.try_launch_hc_down_silu_m1(
                down.dptr(),
                down.ty,
                down.is_q8_soa,
                down.n_rows,
                None,
                xn_f32,
                xn_q8,
                lo_f32,
                0,
                stream,
            )?
        } else {
            false
        };
        if !fused_head_done {
            self.launch_gemv(down, xn_f32, xn_q8, raw, m, stream)?;

            let grid_lo = ((hc_lr + 255) / 256) as u32;
            let mut r_p = raw;
            let mut l_p = lo_f32;
            let mut zero_p = 0u64;
            let mut mi = m as i32;
            let mut lri = hc_lr as i32;
            let mut hci = hc as i32;
            let mut fstride = hc_lr as i32;
            let mut params = [
                &mut r_p as *mut u64 as *mut c_void,
                &mut l_p as *mut u64 as *mut c_void,
                &mut zero_p as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut lri as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut fstride as *mut i32 as *mut c_void,
            ];
            // SAFETY: When inject_out==0, k_hc_silu_scale_split writes only lo_out.
            unsafe {
                self.k
                    .hc_silu_scale_split
                    .launch((grid_lo, m as u32, 1), (256, 1, 1), 0, stream, &mut params)?;
            }
        }
        if m == 1 && hc_lr <= 512 && up.ty == GgmlType::BF16 {
            let nb32 = (self.cfg.n_embd / 32) as u32;
            let mut wp = up.dptr();
            let mut lp = lo_f32;
            let mut xnp = xn_f32;
            let mut mf = mixed_f32;
            let mut mq = mixed_q8;
            let mut di_v = self.cfg.n_embd as i32;
            let mut hci = hc as i32;
            let mut lri = hc_lr as i32;
            let mut params = [
                &mut wp as *mut u64 as *mut c_void,
                &mut lp as *mut u64 as *mut c_void,
                &mut xnp as *mut u64 as *mut c_void,
                &mut mf as *mut u64 as *mut c_void,
                &mut mq as *mut u64 as *mut c_void,
                &mut di_v as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut lri as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_hc_up_mix_bf16_q8_1_m1 ABI.
            return unsafe {
                self.k
                    .hc_up_mix_bf16_q8_1_m1
                    .launch((nb32, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }

        if m == 1 && hc_lr <= 512 && up.ty == GgmlType::Q8_0 && up.is_q8_soa && (hc_lr & 31) == 0 {
            let nb32 = (self.cfg.n_embd / 32) as u32;
            let mut wp = up.dptr();
            let mut lp = lo_f32;
            let mut xnp = xn_f32;
            let mut mf = mixed_f32;
            let mut mq = mixed_q8;
            let mut di_v = self.cfg.n_embd as i32;
            let mut hci = hc as i32;
            let mut lri = hc_lr as i32;
            let mut params = [
                &mut wp as *mut u64 as *mut c_void,
                &mut lp as *mut u64 as *mut c_void,
                &mut xnp as *mut u64 as *mut c_void,
                &mut mf as *mut u64 as *mut c_void,
                &mut mq as *mut u64 as *mut c_void,
                &mut di_v as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut lri as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_hc_up_mix_q8_0_q8_1_m1 ABI.
            return unsafe {
                self.k
                    .hc_up_mix_q8_0_q8_1_m1
                    .launch((nb32, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }

        if (2..=DECODE_BATCH_MAX).contains(&m)
            && hc <= 4
            && hc_lr <= 512
            && up.ty == GgmlType::Q8_0
            && up.is_q8_soa
            && (hc_lr & 31) == 0
        {
            let nb32 = (self.cfg.n_embd / 32) as u32;
            let mut wp = up.dptr();
            let mut lp = lo_f32;
            let mut xnp = xn_f32;
            let mut mf = mixed_f32;
            let mut mq = mixed_q8;
            let mut mi = m as i32;
            let mut di_v = self.cfg.n_embd as i32;
            let mut hci = hc as i32;
            let mut lri = hc_lr as i32;
            let mut params = [
                &mut wp as *mut u64 as *mut c_void,
                &mut lp as *mut u64 as *mut c_void,
                &mut xnp as *mut u64 as *mut c_void,
                &mut mf as *mut u64 as *mut c_void,
                &mut mq as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di_v as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut lri as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_hc_up_mix_q8_0_q8_1_mt ABI.
            return unsafe {
                self.k
                    .hc_up_mix_q8_0_q8_1_mt
                    .launch((nb32, 1, 1), (256, 1, 1), 0, stream, &mut params)
            };
        }

        if !ty_uses_f32_act(up.ty) {
            self.launch_quantize_q8_1(lo_f32, lo_q8, m, hc_lr, stream)?;
        }
        let gate_p = self.scratch.hc_gate.as_device_ptr();
        self.launch_gemv(up, lo_f32, lo_q8, gate_p, m, stream)?;

        let nb32 = self.cfg.n_embd / 32;
        let grid_mix = ((m * nb32 + 3) / 4) as u32;
        let mut xnp = xn_f32;
        let mut gp = gate_p;
        let mut mf = mixed_f32;
        let mut mq = mixed_q8;
        let mut mi = m as i32;
        let mut di_v = self.cfg.n_embd as i32;
        let mut hci = hc as i32;
        let mut p_mix = [
            &mut xnp as *mut u64 as *mut c_void,
            &mut gp as *mut u64 as *mut c_void,
            &mut mf as *mut u64 as *mut c_void,
            &mut mq as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut di_v as *mut i32 as *mut c_void,
            &mut hci as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_hc_mix_q8_1 ABI.
        unsafe {
            self.k
                .hc_mix_q8_1
                .launch((grid_mix, 1, 1), (128, 1, 1), 0, stream, &mut p_mix)
        }
    }
}
