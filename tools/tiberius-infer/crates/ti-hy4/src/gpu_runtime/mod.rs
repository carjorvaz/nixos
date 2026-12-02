mod decode;
mod init;
mod prefill;
mod ptx;
pub mod telemetry;
mod vcache_sync;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use ti_cpu::{ExpertMeta, SkCode, HY4_E};
use ti_cuda::{
    CublasHandle, CudaBuffer, CudaContext, CudaEvent, CudaGraphExec, CudaHostRegistration,
    CudaPinnedBuffer, CudaStream,
};
use ti_engram::ENGRAM_COLS;
use ti_format::{Hy4Config, WeightFormat};
use ti_kv::{KvDtype, PagedKvPool, SeqKvState, KV_BLOCK_SIZE};
use ti_sched::{DraftCandidate, SamplingParams};

use crate::attn::AttnPrecision;
use crate::dfly2::{DflyDevState, DraftMode, DFLY_DEFAULT_MAX_K};
use crate::engram_layer::EngramRuntime;
use crate::fast_moe::FastMoePool;
use crate::profile::{save_expert_profile, StepProfile};
use crate::vcache::{AdaptiveVcache, GpuExpertEntry, VcachePromoteCmd};
use crate::weights::Hy4Weights;

use self::ptx::Kernels;

pub use self::ptx::{audit_ptx, load_or_compile_ptx};
pub use self::telemetry::{
    Hy4PhaseTelemetry, DDR4_ROOFLINE_BPS, GDDR6_ROOFLINE_BPS, PCIE_ROOFLINE_BPS,
};

pub const MAX_BATCH: usize = 256;
pub const ATTN_SUBCHUNK: usize = MAX_BATCH;
pub const MAX_PREFILL_CHUNK: usize = 2048;
pub const MAX_LOGIT_ROWS: usize = 16;
pub const DEFAULT_PREFILL_CHUNK: usize = 2048;
pub const PREFILL_K_BLK: usize = 2048;
pub const PREFILL_S_TILE_ELEMS: usize = 32 * MAX_BATCH * 512;
pub const PREFILL_D2D_MAX_SWAPS_PER_LAYER: usize = 20;
pub const VRAM_HARD_CAP_BYTES: usize = 21_018usize * 1024 * 1024;

#[inline]
pub fn use_4w_sk_gemv(n: usize, k: usize) -> bool {
    n > 0 && n <= 3072 && k >= 2048 && (k & 255) == 0 && ((k >> 8) & 3) == 0
}

#[inline]
pub fn use_4w_f32_gemv(n: usize, k: usize) -> bool {
    n > 0 && n <= 3072 && k >= 1024 && (k & 3) == 0
}

#[derive(Clone, Copy)]
pub(super) struct PrefillAttnLayout {
    pub(super) hc: usize,
    pub(super) s_tile_cap_elems: usize,
    pub(super) q_f16_off: usize,
    pub(super) k_tile_off: usize,
    pub(super) s_tile_off: usize,
    pub(super) p_tile_off: usize,
    pub(super) ctx_tile_off: usize,
    pub(super) m_state_off: usize,
    pub(super) l_state_off: usize,
    pub(super) tile_corr_off: usize,
    pub(super) total_bytes: usize,
    pub(super) qa_scratch_bytes: usize,
}

impl PrefillAttnLayout {
    pub(super) fn new(max_nh: usize) -> Self {
        let align256 = |n: usize| (n + 255) & !255;
        let hc = max_nh.min(16).max(1);
        let s_tile_cap_elems = PREFILL_S_TILE_ELEMS;
        let q_f16_off = 0usize;
        let q_f16_sz = align256(MAX_BATCH * max_nh * 576 * 2);
        let k_tile_off = q_f16_off + q_f16_sz;
        let total_bytes = k_tile_off + align256(PREFILL_K_BLK * 576 * 2);

        let s_tile_off = 0usize;
        let p_tile_off = s_tile_off + align256(s_tile_cap_elems * 4);
        let ctx_tile_off = p_tile_off + align256(s_tile_cap_elems * 2);
        let m_state_off = ctx_tile_off + align256(hc * MAX_BATCH * 512 * 4);
        let ml_sz = align256(max_nh * MAX_BATCH * 4);
        let l_state_off = m_state_off + ml_sz;
        let tile_corr_off = l_state_off + ml_sz;
        let qa_scratch_bytes = tile_corr_off + ml_sz;
        Self {
            hc,
            s_tile_cap_elems,
            q_f16_off,
            k_tile_off,
            s_tile_off,
            p_tile_off,
            ctx_tile_off,
            m_state_off,
            l_state_off,
            tile_corr_off,
            total_bytes,
            qa_scratch_bytes,
        }
    }
}

pub fn choose_hy4_prefill_pcie_take(
    prefill_cpu_frac: f32,
    gpu_res_experts: usize,
    gpu_res_pairs: usize,
    miss_total_bytes: usize,
    miss_total_pairs: usize,
    pcie_cands: &[(usize, usize)],
) -> usize {
    if pcie_cands.is_empty() || !prefill_cpu_frac.is_finite() || prefill_cpu_frac >= 1.0 {
        return 0;
    }
    if prefill_cpu_frac <= 0.0 {
        return pcie_cands.len();
    }
    let scale = ((1.0 - prefill_cpu_frac as f64) / 0.35).clamp(0.0, 4.0);
    const GPU_BASE_MS: f64 = 0.4;
    const GPU_PER_EXP_MS: f64 = 0.045;
    const GPU_PER_PAIR_MS: f64 = 0.00016;
    const PCIE_PIPE_MS: f64 = 0.35;
    const PCIE_BPS_MS: f64 = 11.2e6;
    const CPU_BASE_MS: f64 = 1.0;
    const CPU_DDR4_BPS_MS: f64 = 34.0e6;
    const CPU_PER_PAIR_MS: f64 = 0.0016;

    let mut best_k = 0usize;
    let mut best_cost = f64::INFINITY;
    let mut pcie_bytes = 0usize;
    let mut pcie_pairs = 0usize;
    for k in 0..=pcie_cands.len() {
        if k > 0 {
            let (bb, cnt) = pcie_cands[k - 1];
            pcie_bytes = pcie_bytes.saturating_add(bb);
            pcie_pairs = pcie_pairs.saturating_add(cnt);
        }
        let rem_bytes = miss_total_bytes.saturating_sub(pcie_bytes);
        let rem_pairs = miss_total_pairs.saturating_sub(pcie_pairs);
        let t_cpu = (CPU_BASE_MS
            + (rem_bytes as f64) / CPU_DDR4_BPS_MS
            + CPU_PER_PAIR_MS * (rem_pairs as f64))
            * scale;
        let t_gpu_exec = GPU_BASE_MS
            + GPU_PER_EXP_MS * ((gpu_res_experts + k) as f64)
            + GPU_PER_PAIR_MS * ((gpu_res_pairs + pcie_pairs) as f64);
        let t_pcie = if k == 0 {
            0.0
        } else {
            PCIE_PIPE_MS + (pcie_bytes as f64) / PCIE_BPS_MS
        };
        let cost = t_gpu_exec.max(t_pcie).max(t_cpu);
        if cost < best_cost {
            best_cost = cost;
            best_k = k;
        }
    }
    best_k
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
pub(super) struct TrunkDevTensor {
    pub(super) dev_ptr: u64,
    pub(super) bytes: usize,
    pub(super) format: WeightFormat,
    pub(super) n: usize,
    pub(super) k: usize,
}

#[derive(Clone, Copy)]
pub(super) struct HcTriple {
    pub(super) fn_ptr: u64,
    pub(super) scale_ptr: u64,
    pub(super) base_ptr: u64,
    pub(super) norm_ptr: u64,
}

pub(super) struct EngramGpuConsts {
    pub(super) d_lnw: CudaBuffer,
    pub(super) d_kvb: CudaBuffer,
    pub(super) d_egate: CudaBuffer,
    pub(super) d_pre_gamma: CudaBuffer,
    pub(super) d_hcs: CudaBuffer,
}

pub(super) struct EngramDevHandles {
    pub(super) key_projs: [TrunkDevTensor; 4],
    pub(super) value_proj: TrunkDevTensor,
    pub(super) consts: EngramGpuConsts,
}

#[derive(Clone, Copy)]
pub(super) struct LayerDevHandles {
    pub(super) is_swa: bool,
    pub(super) nh: usize,
    pub(super) theta: f32,
    pub(super) kv_cache_ptr: u64,
    pub(super) attn_hc: HcTriple,
    pub(super) q_a: TrunkDevTensor,
    pub(super) q_a_norm_ptr: u64,
    pub(super) q_b: TrunkDevTensor,
    pub(super) linear_gate: TrunkDevTensor,
    pub(super) kv_a: TrunkDevTensor,
    pub(super) kv_a_norm_ptr: u64,
    pub(super) kv_b: TrunkDevTensor,
    pub(super) kv_b_code: i32,
    pub(super) sinks_ptr: u64,
    pub(super) o_proj: TrunkDevTensor,
    pub(super) post_proj_norm_ptr: u64,
    pub(super) mlp_hc: HcTriple,
    pub(super) dense_gate: Option<TrunkDevTensor>,
    pub(super) dense_up: Option<TrunkDevTensor>,
    pub(super) dense_down: Option<TrunkDevTensor>,
    pub(super) dense_post_norm_ptr: u64,
    pub(super) router_gate: Option<TrunkDevTensor>,
    pub(super) router_bias_ptr: u64,
    pub(super) routed_down: Option<TrunkDevTensor>,
    pub(super) sh_gate: Option<TrunkDevTensor>,
    pub(super) sh_up: Option<TrunkDevTensor>,
    pub(super) sh_down: Option<TrunkDevTensor>,
    pub(super) routed_up: Option<TrunkDevTensor>,
    pub(super) combine_norm_ptr: u64,
}

#[derive(Clone, Copy)]
pub(super) struct HeadDevHandles {
    pub(super) embed_ptr: u64,
    pub(super) hc_head: HcTriple,
    pub(super) lm_head: TrunkDevTensor,
}

pub(super) struct VpromSlot {
    pub(super) h_stage: Option<CudaPinnedBuffer>,
    pub(super) ev_evict_safe: CudaEvent,
    pub(super) ev_done: CudaEvent,
    pub(super) pending: Option<VcachePromoteCmd>,
}

pub struct BatchTokenStep<'a> {
    pub tokens: &'a [i32],
    pub positions: &'a [i32],
    pub tok_histories: &'a [&'a [i32]],
    pub seq_states: &'a [&'a SeqKvState],
    pub phys_slots: &'a [(usize, usize)],
    pub logit_rows: &'a [usize],
}

pub(super) struct DecodeGraphSet {
    pub(super) embed: CudaGraphExec,
    pub(super) engram: Vec<Option<CudaGraphExec>>,
    pub(super) part_a: Vec<CudaGraphExec>,
    pub(super) part_b: Vec<Option<CudaGraphExec>>,
    pub(super) part_c: Vec<Option<CudaGraphExec>>,
    pub(super) head: Option<CudaGraphExec>,
}

pub const HC_PRE_SPLITS: usize = 12;
pub const MAX_GPU_MOE_TASKS: usize = 128;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct GpuMoeTask {
    pub w_gu: u64,
    pub w_dn: u64,
    pub sq_fp16: u64,
    pub gu_code: i32,
    pub dn_code: i32,
    pub mg: i32,
    pub p_off: i32,
    pub tok_lo: u32,
    pub tok_hi: u32,
}

pub(super) struct DflyGraphSet {
    pub(super) body: CudaGraphExec,
    pub(super) hc_conf_enabled: bool,
    pub(super) hc_steps: Vec<Option<CudaGraphExec>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PreparedLinearInput {
    CublasF16,
    Q8G64,
    Raw,
}

pub struct Hy4GpuRuntime {
    pub weights: Hy4Weights,
    pub engram: Option<EngramRuntime>,
    pub moe_pool: FastMoePool,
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

    pub(super) decode_graphs: BTreeMap<usize, DecodeGraphSet>,
    pub(super) dfly_graphs: BTreeMap<usize, DflyGraphSet>,
    pub(super) cublas: Option<CublasHandle>,
    pub stream: CudaStream,
    pub(super) stream_d2h: CudaStream,
    pub(super) stream_vprom: CudaStream,
    pub(super) stream_pcie: CudaStream,
    pub(super) ev_router_ready: CudaEvent,
    pub(super) ev_d2h_done: CudaEvent,
    pub(super) ev_zcpu_ready: CudaEvent,
    pub(super) ev_tasks_ready: CudaEvent,
    kernels: Kernels,

    pub(super) _d_trunk: CudaBuffer,
    pub(super) layers: Vec<LayerDevHandles>,
    pub(super) engram_handles: Vec<Option<EngramDevHandles>>,
    pub(super) head: HeadDevHandles,
    pub(super) engram_layer_map: Vec<Option<usize>>,

    pub(super) _d_dsa_kv: CudaBuffer,
    pub(super) d_swa_kv: CudaBuffer,
    pub(super) swa_layer_stride: usize,
    pub(super) swa_slot_bytes: usize,
    pub(super) d_swa_stage: CudaBuffer,
    pub(super) d_swa_stage_slots: CudaBuffer,

    pub(super) d_vram_experts: Option<CudaBuffer>,
    pub(super) vram_experts: Vec<Option<GpuExpertEntry>>,
    pub vcache: AdaptiveVcache,
    pub(super) vprom_ring: Vec<VpromSlot>,
    pub(super) vprom_cursor: usize,
    pub(super) d_pcie_scratch: [CudaBuffer; 2],
    pub(super) h_pcie_stage: [CudaPinnedBuffer; 2],
    pub(super) ev_pcie_h2d_done: [CudaEvent; 2],
    pub(super) ev_pcie_ready: [CudaEvent; 2],
    pub(super) ev_pcie_done: [CudaEvent; 2],
    pub(super) pcie_miss_frac: f32,
    pub(super) vcache_max_swaps: usize,
    pub(super) pending_d2d_promotes: Vec<VcachePromoteCmd>,

    pub(super) max_w_f16_elems: usize,
    pub(super) prefill_layout: PrefillAttnLayout,
    pub(super) d_w_f16: CudaBuffer,
    pub(super) d_x_f16: CudaBuffer,

    pub(super) d_ids: CudaBuffer,
    pub(super) d_pos: CudaBuffer,
    pub(super) d_phys_dsa: CudaBuffer,
    pub(super) d_phys_swa: CudaBuffer,
    pub(super) d_block_tables: CudaBuffer,
    pub(super) d_swa_rings: CudaBuffer,
    pub(super) d_seq_lens: CudaBuffer,

    pub(super) d_x: CudaBuffer,
    pub(super) d_x_logits: CudaBuffer,
    pub(super) d_cur: CudaBuffer,
    pub(super) d_post: CudaBuffer,
    pub(super) d_q_a: CudaBuffer,
    pub(super) d_qr: CudaBuffer,
    pub(super) d_q_b: CudaBuffer,
    pub(super) d_gate: CudaBuffer,
    pub(super) d_kv_a: CudaBuffer,
    pub(super) d_kv_b_f32: CudaBuffer,
    pub(super) d_qa: CudaBuffer,
    pub(super) d_ctx: CudaBuffer,
    pub(super) d_o_proj: CudaBuffer,

    pub(super) d_q12: CudaBuffer,
    pub(super) d_ds4: CudaBuffer,

    pub(super) d_eng_raw: CudaBuffer,
    pub(super) d_eng_valid: CudaBuffer,
    pub(super) d_eng_er: CudaBuffer,

    pub(super) d_mlp_g: CudaBuffer,
    pub(super) d_mlp_u: CudaBuffer,
    pub(super) d_mlp_h: CudaBuffer,
    pub(super) d_router_logits: CudaBuffer,
    pub(super) d_eids: CudaBuffer,
    pub(super) d_ew: CudaBuffer,
    pub(super) d_z_in: CudaBuffer,
    pub(super) d_z_out: CudaBuffer,
    pub(super) d_z_cpu: CudaBuffer,
    pub(super) d_y_pairs: CudaBuffer,
    pub(super) d_pos_of: CudaBuffer,
    pub(super) d_f2: CudaBuffer,
    pub(super) d_f3m: CudaBuffer,
    pub(super) d_logits: CudaBuffer,
    pub(super) d_argmax: CudaBuffer,
    pub(super) d_gpu_tok_idx: CudaBuffer,
    pub(super) d_gpu_tok_w: CudaBuffer,
    pub(super) d_hc_partials: CudaBuffer,
    pub(super) d_moe_tasks: CudaBuffer,
    pub(super) d_moe_pair_task: CudaBuffer,

    pub(super) h_ids: CudaPinnedBuffer,
    pub(super) h_pos: CudaPinnedBuffer,
    pub(super) h_phys_dsa: CudaPinnedBuffer,
    pub(super) h_phys_swa: CudaPinnedBuffer,
    pub(super) h_block_tables: CudaPinnedBuffer,
    pub(super) h_swa_rings: CudaPinnedBuffer,
    pub(super) h_seq_lens: CudaPinnedBuffer,
    pub(super) h_eng_raw: CudaPinnedBuffer,
    pub(super) h_eng_valid: CudaPinnedBuffer,
    pub(super) h_eids: CudaPinnedBuffer,
    pub(super) h_ew: CudaPinnedBuffer,
    pub(super) h_z_in: CudaPinnedBuffer,
    pub(super) h_z_cpu: CudaPinnedBuffer,
    pub(super) h_pos_of: CudaPinnedBuffer,
    pub(super) h_gpu_tok_idx: CudaPinnedBuffer,
    pub(super) h_gpu_tok_w: CudaPinnedBuffer,
    pub(super) h_moe_tasks: CudaPinnedBuffer,
    pub(super) h_moe_pair_task: CudaPinnedBuffer,
    pub(super) h_logits: CudaPinnedBuffer,
    pub(super) embed_host_table: Option<Vec<u8>>,
    pub(super) embed_row_bytes: usize,
    pub(super) h_embed_stage: Option<CudaPinnedBuffer>,

    pub(super) scratch_cpu_eids: Vec<i32>,
    pub(super) scratch_pos_of: Vec<i32>,
    pub(super) scratch_gpu_tok_idx: Vec<i32>,
    pub(super) scratch_gpu_tok_w: Vec<f32>,
    pub(super) scratch_gpu_eids: Vec<usize>,
    pub(super) scratch_gpu_counts: [usize; HY4_E],
    pub(super) scratch_gpu_offsets: [usize; HY4_E],
    pub(super) scratch_gpu_cursors: [usize; HY4_E],
    pub(super) scratch_gpu_q_flat: Vec<usize>,
    pub(super) scratch_layer_misses: Vec<(usize, f32)>,
    pub(super) scratch_pcie_eids: Vec<usize>,
    pub(super) scratch_miss_counts: [usize; HY4_E],
    pub(super) scratch_pcie_scores: Vec<(usize, f32)>,
    pub(super) scratch_pcie_cands: Vec<(usize, usize)>,
    pub(super) scratch_row_ids: [u64; ENGRAM_COLS],
    pub(super) scratch_cpu_seen: [u8; HY4_E],
    pub(super) scratch_cpu_unique_eids: Vec<usize>,
    pub(super) scratch_m1_eids: Vec<(usize, usize, usize)>,
    pub(super) scratch_m2_eids: Vec<(usize, usize, usize)>,
    pub(super) dfly_cand_ids: Vec<i32>,
    pub(super) dfly_cand_scores: Vec<f32>,

    pub(super) expert_counts: Vec<u64>,
    pub(super) record_profile_path: Option<PathBuf>,
    pub(super) recorded_steps: u64,
    pub(super) telemetry: Hy4PhaseTelemetry,
    pub(super) trunk_layer_bytes: Vec<u64>,
    pub(super) engram_layer_bytes: Vec<u64>,
    pub(super) dfly_weight_bytes: u64,

    pub dfly: Option<DflyDevState>,
    pub dfly_conf_threshold: f32,

    pub(super) arena_pinned: bool,
    pub(super) pinned_ranges: Vec<(usize, usize)>,
    pub(super) _arena_pins: Vec<CudaHostRegistration>,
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

impl Hy4GpuRuntime {
    pub fn cfg(&self) -> &Hy4Config {
        self.weights.cfg()
    }

    pub fn set_precision(&mut self, prec: AttnPrecision) {
        if self.prec != prec {
            self.prec = prec;
            self.decode_graphs.clear();
            self.dfly_graphs.clear();
        }
    }

    pub fn flush_expert_profile(&self) -> Result<(), String> {
        if let Some(ref p) = self.record_profile_path {
            save_expert_profile(p, &self.expert_counts)?;
        }
        Ok(())
    }

    #[inline]
    pub fn phase_telemetry(&self) -> Hy4PhaseTelemetry {
        self.telemetry
    }

    #[inline]
    pub fn reset_phase_telemetry(&mut self) {
        self.telemetry = Hy4PhaseTelemetry::default();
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
        Hy4GpuRuntime::finish_spec_verify(
            self,
            seq,
            new_len,
            accepted_row,
            all_swa_slots,
            rollback_from,
        )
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

pub(super) fn sk_code_to_weight_fmt(c: SkCode) -> Result<WeightFormat, String> {
    match c {
        SkCode::S3K => Ok(WeightFormat::S3K),
        SkCode::S4K => Ok(WeightFormat::S4K),
        SkCode::S5K => Ok(WeightFormat::S5K),
        SkCode::S6K => Ok(WeightFormat::S6K),
        SkCode::S8K => Ok(WeightFormat::S8K),
        other => Err(format!("unsupported VRAM expert format {:?}", other)),
    }
}

pub fn _expert_meta_size() -> usize {
    core::mem::size_of::<ExpertMeta>()
}
