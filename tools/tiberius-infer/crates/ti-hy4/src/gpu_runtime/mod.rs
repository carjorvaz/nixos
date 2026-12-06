mod decode;
mod init;
mod prefill;
mod ptx;
mod self_test;
pub mod telemetry;
mod vcache_sync;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use ti_cpu::{ExpertArenaLayout, ExpertMeta, SkCode, HY4_E};
use ti_cuda::{
    CublasHandle, CudaBuffer, CudaContext, CudaEvent, CudaGraphExec, CudaHostRegistration,
    CudaPinnedBuffer, CudaStream, HostMappedMmap, MappedHostBuf,
};
use ti_engram::ENGRAM_COLS;
use ti_format::{Hy4Config, WeightFormat};
use ti_kv::{KvDtype, PagedKvPool, SeqKvState, KV_BLOCK_SIZE};
use ti_sched::{BatchedSpecDraftReq, DraftCandidate, LogitRow, SamplingParams, SuffixDrafter};

use crate::attn::AttnPrecision;
use crate::dfly2::{
    DflyAdaptiveController, DflyDevState, DraftMode, DFLY_DEFAULT_MAX_K, DFLY_KMAX,
};
use crate::engram_layer::EngramRuntime;
use crate::fast_moe::FastMoePool;
use crate::profile::{save_expert_profile, StepProfile};
use crate::vcache::{AdaptiveVcache, GpuExpertEntry, VcachePromoteCmd};
use crate::weights::Hy4Weights;

use self::ptx::Kernels;

pub use self::ptx::{audit_ptx, load_or_compile_ptx};
pub use self::self_test::run_wave10_gpu_kernel_self_tests;
pub use self::telemetry::{
    Hy4PhaseTelemetry, DDR4_ROOFLINE_BPS, GDDR6_ROOFLINE_BPS, PCIE_ROOFLINE_BPS,
};

pub const MAX_BATCH: usize = 256;
pub const ATTN_SUBCHUNK: usize = MAX_BATCH;
pub const MAX_PREFILL_CHUNK: usize = 2048;
pub const MAX_LOGIT_ROWS: usize = 16;
pub const DEFAULT_PREFILL_CHUNK: usize = 2048;
pub const PREFILL_K_BLK: usize = 2048;
pub const SPARSE_PREFILL_MIN_POS: i32 = 6144;
pub const PREFILL_S_TILE_ELEMS: usize = 32 * MAX_BATCH * 512;
pub const PREFILL_D2D_MAX_SWAPS_PER_LAYER: usize = 20;
pub const VRAM_HARD_CAP_BYTES: usize = 21_018usize * 1024 * 1024;
pub const VRAM_WATCHDOG_CAP_BYTES: usize = 21_504usize * 1024 * 1024;
pub const VRAM_SAFE_PEAK_TARGET_BYTES: usize = 21_432usize * 1024 * 1024;
pub const VRAM_DEFAULT_PEAK_CAP_BYTES: usize = VRAM_SAFE_PEAK_TARGET_BYTES;
pub const VRAM_RESERVE_OFF_BYTES: usize = 436usize * 1024 * 1024;
pub const VRAM_RESERVE_DFLY2_BYTES: usize = 496usize * 1024 * 1024;
pub const VRAM_RESERVE_OFF_EXTRA_BYTES: usize = 20usize * 1024 * 1024;
pub const VRAM_PINNED_ARENA_BASE_GIB: usize = 92;
pub const VRAM_PINNED_ARENA_PER_GIB_BYTES: usize = 1_600_000;
pub const VRAM_DEFAULT_SPLIT_W_F16: bool = true;

#[inline]
pub fn compute_hy4_runtime_reserve_bytes(has_dfly: bool, pinned_arena_bytes: usize) -> usize {
    let base = if has_dfly {
        VRAM_RESERVE_DFLY2_BYTES
    } else {
        VRAM_RESERVE_OFF_BYTES.saturating_add(VRAM_RESERVE_OFF_EXTRA_BYTES)
    };
    let arena_gib = pinned_arena_bytes >> 30;
    let extra_arena = arena_gib
        .saturating_sub(VRAM_PINNED_ARENA_BASE_GIB)
        .saturating_mul(VRAM_PINNED_ARENA_PER_GIB_BYTES);
    base.saturating_add(extra_arena)
}
pub const PREFILL_PCIE_MIN_CNT: usize = 8;
pub const PREFILL_CPU_BW_SOLO_BPS_MS: f64 = 44.0e6;
pub const PREFILL_CPU_BW_CONTENDED_BPS_MS: f64 = 37.0e6;
pub const PREFILL_CPU_PER_PAIR_MS: f64 = 0.0040;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hy4VramBudgetInput {
    pub trunk_bytes: usize,
    pub dsa_kv_bytes: usize,
    pub swa_kv_bytes: usize,
    pub scratch_bytes: usize,
    pub dfly_bytes: usize,
    pub pcie_scratch_bytes: usize,
    pub cuda_runtime_reserve_bytes: usize,
    pub requested_experts_mib: usize,
    pub peak_cap_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hy4VramBudgetPlan {
    pub base_bytes: usize,
    pub expert_budget_bytes: usize,
    pub projected_peak_bytes: usize,
    pub watchdog_headroom_bytes: usize,
}

pub fn plan_hy4_vram_budget(input: &Hy4VramBudgetInput) -> Result<Hy4VramBudgetPlan, String> {
    let effective_cap = input
        .peak_cap_bytes
        .min(VRAM_SAFE_PEAK_TARGET_BYTES)
        .min(VRAM_WATCHDOG_CAP_BYTES);
    let base_bytes = input
        .trunk_bytes
        .saturating_add(input.dsa_kv_bytes)
        .saturating_add(input.swa_kv_bytes)
        .saturating_add(input.scratch_bytes)
        .saturating_add(input.dfly_bytes)
        .saturating_add(input.pcie_scratch_bytes);
    let fixed_peak = base_bytes.saturating_add(input.cuda_runtime_reserve_bytes);
    if fixed_peak > effective_cap {
        return Err(format!(
            "projected fixed VRAM {:.2} MiB exceeds safe cap {:.2} MiB",
            fixed_peak as f64 / (1024.0 * 1024.0),
            effective_cap as f64 / (1024.0 * 1024.0)
        ));
    }
    let max_expert_budget = effective_cap - fixed_peak;
    let req_bytes = input.requested_experts_mib.saturating_mul(1024 * 1024);
    let expert_budget_bytes = req_bytes.min(max_expert_budget);
    let projected_peak_bytes = fixed_peak.saturating_add(expert_budget_bytes);
    let watchdog_headroom_bytes = VRAM_WATCHDOG_CAP_BYTES.saturating_sub(projected_peak_bytes);
    Ok(Hy4VramBudgetPlan {
        base_bytes,
        expert_budget_bytes,
        projected_peak_bytes,
        watchdog_headroom_bytes,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hy4ScratchPoolId {
    Qa,
    KvBF32,
    Ctx,
    QB,
    WF16,
    ZIn,
    Dedicated,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchSlice {
    pub pool: Hy4ScratchPoolId,
    pub offset: usize,
    pub bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hy4ScratchAliasLayout {
    pub w_f16_bytes: usize,
    pub qa_bytes: usize,
    pub kv_b_f32_bytes: usize,
    pub ctx_bytes: usize,
    pub q_b_bytes: usize,
    pub y_pairs_bytes: usize,
    pub kv_a_hoist_bytes: usize,
    pub z_in_bytes: usize,
    pub mlp_g: ScratchSlice,
    pub mlp_u: ScratchSlice,
    pub mlp_h: ScratchSlice,
    pub logits: ScratchSlice,
    pub pcie_scratch_0: ScratchSlice,
    pub pcie_scratch_1: ScratchSlice,
    pub f2: ScratchSlice,
    pub router_logits: ScratchSlice,
    pub idx_top_g: ScratchSlice,
    pub idx_u_groups: ScratchSlice,
    pub idx_u_masks: ScratchSlice,
    pub idx_u_stride: usize,
    pub pcie_aliased_in_qb: bool,
    pub idx_aliased_in_zin: bool,
    pub unaliased_total_bytes: usize,
    pub aliased_total_bytes: usize,
    pub saved_bytes: usize,
}

impl Hy4ScratchAliasLayout {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        max_chunk: usize,
        hidden: usize,
        max_nh: usize,
        inter0: usize,
        vocab: usize,
        max_w_f16_elems: usize,
        pcie_slot_bytes: usize,
        split_w_f16: bool,
    ) -> Self {
        let align256 = |n: usize| (n + 255) & !255;
        let pl = PrefillAttnLayout::new(max_nh);
        let qa_bytes = (ATTN_SUBCHUNK * max_nh * 576 * 4)
            .max(5 * ATTN_SUBCHUNK * hidden * 4)
            .max(pl.qa_scratch_bytes);
        let kv_b_f32_bytes = pl.total_bytes;
        let ctx_bytes = ATTN_SUBCHUNK * max_nh * 512 * 4;
        let q_b_bytes = ATTN_SUBCHUNK * max_nh * 256 * 4;
        let full_w_f16_bytes = max_w_f16_elems * 2;
        let w_f16_bytes = if split_w_f16 {
            let kv_b_bytes = align256(max_nh * 448 * 512 * 2);
            let q_b_w_bytes = align256(max_nh * 256 * crate::dfly2::DFLY_Q_LORA * 2);
            let half_max = align256((max_w_f16_elems / 2) * 2);
            kv_b_bytes.saturating_add(q_b_w_bytes).max(half_max).min(full_w_f16_bytes)
        } else {
            full_w_f16_bytes
        };

        let mlp_elems = (ATTN_SUBCHUNK * inter0.max(ti_cpu::HY4_D).max(crate::dfly2::DFLY_MLP_INTER))
            .max(max_chunk * ti_cpu::HY4_D);
        let mlp_bytes = mlp_elems * 4;
        let logits_bytes = MAX_LOGIT_ROWS * vocab * 4;
        let f2_bytes = ATTN_SUBCHUNK * hidden * 4;
        let router_logits_bytes = ATTN_SUBCHUNK * HY4_E * 4;
        let kv_a_orig_bytes = ATTN_SUBCHUNK * 576 * 4;
        let kv_a_hoist_bytes = max_chunk * 576 * 4;

        let orig_y_pairs_bytes =
            (ATTN_SUBCHUNK * ti_cpu::HY4_TOPK).max(max_chunk) * ti_cpu::HY4_D * 4;
        let dsa8_y_need = 2 * ATTN_SUBCHUNK * 32 * 256 * 4;
        let swa4_y_need = ATTN_SUBCHUNK * max_nh * 256 * 4;
        let prefill_moe_y_need = max_chunk * ti_cpu::HY4_D * 4;
        let decode_moe_y_need = MAX_LOGIT_ROWS * ti_cpu::HY4_TOPK * ti_cpu::HY4_D * 4;
        let y_pairs_bytes = dsa8_y_need
            .max(swa4_y_need)
            .max(prefill_moe_y_need)
            .max(decode_moe_y_need)
            .min(orig_y_pairs_bytes);

        let mlp_g = if mlp_bytes <= qa_bytes {
            ScratchSlice {
                pool: Hy4ScratchPoolId::Qa,
                offset: 0,
                bytes: mlp_bytes,
            }
        } else {
            ScratchSlice {
                pool: Hy4ScratchPoolId::Dedicated,
                offset: 0,
                bytes: mlp_bytes,
            }
        };
        let mlp_u = if mlp_bytes <= kv_b_f32_bytes {
            ScratchSlice {
                pool: Hy4ScratchPoolId::KvBF32,
                offset: 0,
                bytes: mlp_bytes,
            }
        } else {
            ScratchSlice {
                pool: Hy4ScratchPoolId::Dedicated,
                offset: 0,
                bytes: mlp_bytes,
            }
        };
        let mlp_h = if mlp_bytes <= ctx_bytes {
            ScratchSlice {
                pool: Hy4ScratchPoolId::Ctx,
                offset: 0,
                bytes: mlp_bytes,
            }
        } else {
            ScratchSlice {
                pool: Hy4ScratchPoolId::Dedicated,
                offset: 0,
                bytes: mlp_bytes,
            }
        };
        let logits = if logits_bytes <= w_f16_bytes {
            ScratchSlice {
                pool: Hy4ScratchPoolId::WF16,
                offset: 0,
                bytes: logits_bytes,
            }
        } else {
            ScratchSlice {
                pool: Hy4ScratchPoolId::Dedicated,
                offset: 0,
                bytes: logits_bytes,
            }
        };
        let pcie_aligned = align256(pcie_slot_bytes);
        let pcie_aliased_in_qb = pcie_aligned.saturating_mul(2) <= q_b_bytes;
        let (pcie_scratch_0, pcie_scratch_1) = if pcie_aliased_in_qb {
            (
                ScratchSlice {
                    pool: Hy4ScratchPoolId::QB,
                    offset: 0,
                    bytes: pcie_slot_bytes,
                },
                ScratchSlice {
                    pool: Hy4ScratchPoolId::QB,
                    offset: pcie_aligned,
                    bytes: pcie_slot_bytes,
                },
            )
        } else {
            (
                ScratchSlice {
                    pool: Hy4ScratchPoolId::Dedicated,
                    offset: 0,
                    bytes: pcie_slot_bytes,
                },
                ScratchSlice {
                    pool: Hy4ScratchPoolId::Dedicated,
                    offset: 0,
                    bytes: pcie_slot_bytes,
                },
            )
        };
        let f2 = if f2_bytes <= q_b_bytes {
            ScratchSlice {
                pool: Hy4ScratchPoolId::QB,
                offset: 0,
                bytes: f2_bytes,
            }
        } else {
            ScratchSlice {
                pool: Hy4ScratchPoolId::Dedicated,
                offset: 0,
                bytes: f2_bytes,
            }
        };
        let router_logits = if router_logits_bytes <= q_b_bytes {
            ScratchSlice {
                pool: Hy4ScratchPoolId::QB,
                offset: 0,
                bytes: router_logits_bytes,
            }
        } else {
            ScratchSlice {
                pool: Hy4ScratchPoolId::Dedicated,
                offset: 0,
                bytes: router_logits_bytes,
            }
        };

        let unaliased_total_bytes = full_w_f16_bytes
            + qa_bytes
            + kv_b_f32_bytes
            + ctx_bytes
            + q_b_bytes
            + orig_y_pairs_bytes
            + kv_a_orig_bytes
            + 3 * mlp_bytes
            + logits_bytes
            + 2 * pcie_slot_bytes
            + f2_bytes
            + router_logits_bytes;

        let mut ded_extra = 0usize;
        for sl in [
            mlp_g,
            mlp_u,
            mlp_h,
            logits,
            pcie_scratch_0,
            pcie_scratch_1,
            f2,
            router_logits,
        ] {
            if sl.pool == Hy4ScratchPoolId::Dedicated {
                ded_extra = ded_extra.saturating_add(sl.bytes);
            }
        }
        let aliased_total_bytes = w_f16_bytes
            + qa_bytes
            + kv_b_f32_bytes
            + ctx_bytes
            + q_b_bytes
            + y_pairs_bytes
            + kv_a_hoist_bytes
            + ded_extra;
        let z_in_bytes = max_chunk * ti_cpu::HY4_D * 4;
        let zero_idx = ScratchSlice {
            pool: Hy4ScratchPoolId::Dedicated,
            offset: 0,
            bytes: 0,
        };
        let saved_bytes = unaliased_total_bytes.saturating_sub(aliased_total_bytes);

        Self {
            w_f16_bytes,
            qa_bytes,
            kv_b_f32_bytes,
            ctx_bytes,
            q_b_bytes,
            y_pairs_bytes,
            kv_a_hoist_bytes,
            z_in_bytes,
            mlp_g,
            mlp_u,
            mlp_h,
            logits,
            pcie_scratch_0,
            pcie_scratch_1,
            f2,
            router_logits,
            idx_top_g: zero_idx,
            idx_u_groups: zero_idx,
            idx_u_masks: zero_idx,
            idx_u_stride: 0,
            pcie_aliased_in_qb,
            idx_aliased_in_zin: false,
            unaliased_total_bytes,
            aliased_total_bytes,
            saved_bytes,
        }
    }

    pub fn with_indexer_scratch(
        mut self,
        max_chunk: usize,
        idx_n_top: usize,
        idx_max_g: usize,
    ) -> Self {
        let align256 = |n: usize| (n + 255) & !255;
        let top_g_bytes = (max_chunk.saturating_mul(idx_n_top).saturating_mul(4)).max(64);
        let idx_n_blks = (max_chunk + 31) / 32;
        let u_cap_per_blk = 32usize
            .saturating_mul(idx_n_top.saturating_add(1))
            .min(16_384);
        let idx_u_stride = idx_max_g.min(u_cap_per_blk).max(1);
        let u_groups_bytes = (idx_n_blks.saturating_mul(idx_u_stride).saturating_mul(4)).max(64);
        let u_masks_bytes = u_groups_bytes;
        self.idx_u_stride = idx_u_stride;
        let total_idx = top_g_bytes
            .saturating_add(u_groups_bytes)
            .saturating_add(u_masks_bytes);
        let off_ug = align256(top_g_bytes);
        let off_um = off_ug.saturating_add(align256(u_groups_bytes));
        let packed_end = off_um.saturating_add(u_masks_bytes);
        self.unaliased_total_bytes = self.unaliased_total_bytes.saturating_add(total_idx);
        if packed_end <= self.z_in_bytes {
            self.idx_top_g = ScratchSlice {
                pool: Hy4ScratchPoolId::ZIn,
                offset: 0,
                bytes: top_g_bytes,
            };
            self.idx_u_groups = ScratchSlice {
                pool: Hy4ScratchPoolId::ZIn,
                offset: off_ug,
                bytes: u_groups_bytes,
            };
            self.idx_u_masks = ScratchSlice {
                pool: Hy4ScratchPoolId::ZIn,
                offset: off_um,
                bytes: u_masks_bytes,
            };
            self.idx_aliased_in_zin = true;
        } else {
            self.idx_top_g = ScratchSlice {
                pool: Hy4ScratchPoolId::Dedicated,
                offset: 0,
                bytes: top_g_bytes,
            };
            self.idx_u_groups = ScratchSlice {
                pool: Hy4ScratchPoolId::Dedicated,
                offset: 0,
                bytes: u_groups_bytes,
            };
            self.idx_u_masks = ScratchSlice {
                pool: Hy4ScratchPoolId::Dedicated,
                offset: 0,
                bytes: u_masks_bytes,
            };
            self.idx_aliased_in_zin = false;
            self.aliased_total_bytes = self.aliased_total_bytes.saturating_add(total_idx);
        }
        self.saved_bytes = self
            .unaliased_total_bytes
            .saturating_sub(self.aliased_total_bytes);
        self
    }

    #[inline]
    fn pool_capacity(&self, pool: Hy4ScratchPoolId) -> usize {
        match pool {
            Hy4ScratchPoolId::Qa => self.qa_bytes,
            Hy4ScratchPoolId::KvBF32 => self.kv_b_f32_bytes,
            Hy4ScratchPoolId::Ctx => self.ctx_bytes,
            Hy4ScratchPoolId::QB => self.q_b_bytes,
            Hy4ScratchPoolId::WF16 => self.w_f16_bytes,
            Hy4ScratchPoolId::ZIn => self.z_in_bytes,
            Hy4ScratchPoolId::Dedicated => usize::MAX,
        }
    }

    pub fn verify_disjoint_lifetimes(&self) -> Result<(), String> {
        let full = |pool: Hy4ScratchPoolId| ScratchSlice {
            pool,
            offset: 0,
            bytes: self.pool_capacity(pool),
        };
        let check_phase = |phase: &str, items: &[(&str, ScratchSlice)]| -> Result<(), String> {
            for i in 0..items.len() {
                let (ni, si) = items[i];
                if si.pool != Hy4ScratchPoolId::Dedicated {
                    let cap = self.pool_capacity(si.pool);
                    if si.offset.checked_add(si.bytes).map_or(true, |end| end > cap) {
                        return Err(format!(
                            "phase {phase}: {ni} [{}..+{}) exceeds {:?} cap {}",
                            si.offset, si.bytes, si.pool, cap
                        ));
                    }
                }
                for &(nj, sj) in &items[i + 1..] {
                    if si.pool == Hy4ScratchPoolId::Dedicated || si.pool != sj.pool {
                        continue;
                    }
                    let i_end = si.offset.saturating_add(si.bytes);
                    let j_end = sj.offset.saturating_add(sj.bytes);
                    if si.offset < j_end && sj.offset < i_end {
                        return Err(format!(
                            "phase {phase}: overlap between {ni} [{}..{i_end}) and {nj} [{}..{j_end}) in {:?}",
                            si.offset, sj.offset, si.pool
                        ));
                    }
                }
            }
            Ok(())
        };

        check_phase(
            "PartAHoistedPreLoop",
            &[
                ("w_f16", full(Hy4ScratchPoolId::WF16)),
                ("mlp_g", self.mlp_g),
                ("mlp_u", self.mlp_u),
            ],
        )?;
        check_phase(
            "PartAHoistedAttnLoop",
            &[
                ("w_f16", full(Hy4ScratchPoolId::WF16)),
                ("qa", full(Hy4ScratchPoolId::Qa)),
                ("kv_b_f32", full(Hy4ScratchPoolId::KvBF32)),
                ("ctx", full(Hy4ScratchPoolId::Ctx)),
                ("q_b", full(Hy4ScratchPoolId::QB)),
                ("idx_top_g", self.idx_top_g),
                ("idx_u_groups", self.idx_u_groups),
                ("idx_u_masks", self.idx_u_masks),
            ],
        )?;
        check_phase(
            "PartANonHoisted",
            &[
                ("qa", full(Hy4ScratchPoolId::Qa)),
                ("ctx", full(Hy4ScratchPoolId::Ctx)),
                ("q_b", full(Hy4ScratchPoolId::QB)),
                ("idx_top_g", self.idx_top_g),
                ("idx_u_groups", self.idx_u_groups),
                ("idx_u_masks", self.idx_u_masks),
            ],
        )?;
        check_phase(
            "Layer0DenseMlp",
            &[
                ("mlp_g", self.mlp_g),
                ("mlp_u", self.mlp_u),
                ("mlp_h", self.mlp_h),
                ("f2", self.f2),
            ],
        )?;
        check_phase(
            "PartBRoute",
            &[
                ("w_f16", full(Hy4ScratchPoolId::WF16)),
                ("mlp_g", self.mlp_g),
                ("router_logits", self.router_logits),
                ("z_in", full(Hy4ScratchPoolId::ZIn)),
            ],
        )?;
        check_phase(
            "PartBSharedAndPcie",
            &[
                ("w_f16", full(Hy4ScratchPoolId::WF16)),
                ("mlp_g", self.mlp_g),
                ("mlp_u", self.mlp_u),
                ("mlp_h", self.mlp_h),
                ("pcie_0", self.pcie_scratch_0),
                ("pcie_1", self.pcie_scratch_1),
                ("z_in", full(Hy4ScratchPoolId::ZIn)),
            ],
        )?;
        check_phase(
            "GpuMoeAndPcie",
            &[
                ("w_f16", full(Hy4ScratchPoolId::WF16)),
                ("pcie_0", self.pcie_scratch_0),
                ("pcie_1", self.pcie_scratch_1),
                ("z_in", full(Hy4ScratchPoolId::ZIn)),
            ],
        )?;
        check_phase(
            "PartC",
            &[
                ("w_f16", full(Hy4ScratchPoolId::WF16)),
                ("f2", self.f2),
            ],
        )?;
        check_phase("HeadLogits", &[("logits", self.logits)])?;
        check_phase(
            "DflyBodyAttn",
            &[
                ("qa", full(Hy4ScratchPoolId::Qa)),
                ("ctx", full(Hy4ScratchPoolId::Ctx)),
                ("q_b", full(Hy4ScratchPoolId::QB)),
            ],
        )?;
        check_phase(
            "DflyBodyMlpAndFinal",
            &[
                ("mlp_g", self.mlp_g),
                ("mlp_u", self.mlp_u),
                ("mlp_h", self.mlp_h),
                ("logits", self.logits),
            ],
        )?;
        Ok(())
    }
}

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
        let cpu_bw = if k == 0 {
            PREFILL_CPU_BW_SOLO_BPS_MS
        } else {
            PREFILL_CPU_BW_CONTENDED_BPS_MS
        };
        let t_cpu_bw = (rem_bytes as f64) / cpu_bw;
        let t_cpu_compute = PREFILL_CPU_PER_PAIR_MS * (rem_pairs as f64);
        let t_cpu = (CPU_BASE_MS + t_cpu_bw.max(t_cpu_compute)) * scale;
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
    pub dsa_kv_host: bool,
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
            dsa_kv_host: false,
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
pub(super) struct IdxLayerHandles {
    pub(super) q_proj: TrunkDevTensor,
    pub(super) tk_proj: TrunkDevTensor,
    pub(super) hw_proj: TrunkDevTensor,
    pub(super) kv_proj_ptr: u64,
    pub(super) kg_proj_ptr: u64,
    pub(super) ape_ptr: u64,
    pub(super) knw_ptr: u64,
    pub(super) tknw_ptr: u64,
    pub(super) kpool_ptr: u64,
    pub(super) ivg_tail_ptr: u64,
}

#[derive(Clone, Copy)]
pub(super) struct LayerDevHandles {
    pub(super) is_swa: bool,
    pub(super) nh: usize,
    pub(super) theta: f32,
    pub(super) kv_cache_ptr: u64,
    pub(super) idx: Option<IdxLayerHandles>,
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
    pub(super) body_j1: CudaGraphExec,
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
    pub arena_layout: ExpertArenaLayout,
    pub dfly_max_k: usize,
    pub dsa_kv_host: bool,
    pub dsa_kv_host_numa_bound: bool,
    pub total_vram_bytes: usize,
    pub vram_experts_loaded: usize,
    pub last_profile: StepProfile,
    pub total_profile: StepProfile,

    pub(super) decode_graphs: BTreeMap<usize, DecodeGraphSet>,
    pub(super) dfly_graphs: BTreeMap<usize, DflyGraphSet>,
    pub(super) dfly_topn_graphs: BTreeMap<usize, CudaGraphExec>,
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

    pub(super) _d_dsa_kv: Option<CudaBuffer>,
    pub(super) _d_dsa_kv_host: Option<HostMappedMmap>,
    pub(super) d_swa_kv: CudaBuffer,
    pub(super) swa_layer_stride: usize,
    pub(super) swa_slot_bytes: usize,
    pub(super) d_swa_stage: CudaBuffer,
    pub(super) d_swa_stage_slots: CudaBuffer,
    pub(super) gpu_indexer_enabled: bool,
    pub(super) idx_kpool_q8: bool,
    pub(super) idx_max_g: usize,
    pub(super) idx_u_stride: usize,
    pub(super) _d_idx_kpool: CudaBuffer,
    pub(super) _d_idx_ivg_tail: CudaBuffer,
    pub(super) d_idx_top_g: CudaBuffer,
    pub(super) d_idx_u_groups: CudaBuffer,
    pub(super) d_idx_u_masks: CudaBuffer,
    pub(super) d_idx_u_counts: CudaBuffer,
    pub(super) h_idx_u_counts: CudaPinnedBuffer,
    pub(super) d_idx_topk_part_scores: CudaBuffer,
    pub(super) d_idx_topk_part_idx: CudaBuffer,
    pub(super) bt_cap_rows: usize,
    pub(super) bt_shadow: Vec<Vec<u32>>,
    pub(super) d_dfly_top_g: CudaBuffer,
    pub(super) d_dfly_top_g_step: CudaBuffer,
    pub(super) d_dfly_active_top_g: CudaBuffer,
    pub(super) d_dfly_active_top_g_pos: CudaBuffer,
    pub(super) h_dfly_active_top_g_pos: CudaPinnedBuffer,
    pub(super) dfly_top_g_pos: Vec<i32>,
    pub(super) dfly_top_g_stride: usize,
    pub(super) last_step_had_dfly_top_g: bool,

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
    pub(super) alias_layout: Hy4ScratchAliasLayout,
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
    pub(super) d_logits_sum_exp: CudaBuffer,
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
    pub(super) _embed_host_map: Option<MappedHostBuf>,
    pub(super) embed_host_uva_ptr: u64,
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
    pub(super) dfly_ctrl: Option<DflyAdaptiveController>,
    pub(super) batched_suffix: Vec<SuffixDrafter>,
    pub(super) dfly_last_confs: [f32; DFLY_KMAX],
    pub(super) dfly_last_n_confs: usize,
    pub(super) dfly_last_used_suffix: bool,
    pub(super) dfly_last_draft_ms: f32,
    pub(super) last_spec_was_batched: bool,
    pub(super) swa_snap_active: bool,
    pub(super) swa_snap_n_slots: usize,
    pub(super) batched_spec_base_c: usize,
    pub(super) batched_spec_acc_mask: u32,
    pub(super) batched_slot_meta: [(bool, usize, f32); 4],
    pub(super) batched_dfly_drafted_count: usize,
    pub(super) batched_dfly_accepted_count: usize,
    pub(super) batched_dfly_zero_streak: u32,
    pub(super) batched_dfly_cooldown: u32,
    pub(super) last_step_m: usize,
    pub(super) last_step_ms: f32,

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
            self.dfly_topn_graphs.clear();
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
        self.ctx.set_current()?;
        let _ = ti_cpu::pin_current_thread_to_free_physical_core(self.moe_pool.pinned_cpus());
        Ok(())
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
        if let Some(ref mut ctrl) = self.dfly_ctrl {
            ctrl.reset_slot(seq.swa_ring_id);
        }
        if seq.swa_ring_id < self.dfly_top_g_pos.len() {
            self.dfly_top_g_pos[seq.swa_ring_id] = -1;
        }
        if let Some(suf) = self.batched_suffix.get_mut(seq.swa_ring_id) {
            suf.reset();
        }
        self.batched_dfly_cooldown = 0;
        self.batched_dfly_zero_streak = 0;
        if seq.cached_tokens > 0 && !swa_blocks.is_empty() {
            let win = self.kv_pool.window.max(1);
            let sb = self.kv_pool.dtype.slot_bytes();
            let ring_bytes = win * sb;
            let blk_layer_bytes = KV_BLOCK_SIZE * sb;
            let n_swa = self.kv_pool.n_swa_layers;
            let blk_total_bytes = n_swa * blk_layer_bytes;
            let valid_blocks: Vec<(usize, &Arc<Vec<u8>>)> = swa_blocks
                .iter()
                .filter_map(|(b, blob)| {
                    if blob.len() == blk_total_bytes {
                        Some((*b, blob))
                    } else {
                        None
                    }
                })
                .collect();
            let max_batch_blks = if blk_total_bytes > 0 {
                self.h_z_cpu.bytes() / blk_total_bytes
            } else {
                0
            };
            if max_batch_blks > 0 {
                for chunk in valid_blocks.chunks(max_batch_blks) {
                    let pinned = self.h_z_cpu.as_mut_slice();
                    for (ci, &(_, blob)) in chunk.iter().enumerate() {
                        let base = ci * blk_total_bytes;
                        pinned[base..base + blk_total_bytes].copy_from_slice(blob.as_slice());
                    }
                    let pinned_ro = self.h_z_cpu.as_slice();
                    for (ci, &(b, _)) in chunk.iter().enumerate() {
                        let ring_off = ((b * KV_BLOCK_SIZE) % win) * sb;
                        let base = ci * blk_total_bytes;
                        for swa_i in 0..n_swa {
                            let dev_off = swa_i * self.swa_layer_stride
                                + seq.swa_ring_id * ring_bytes
                                + ring_off;
                            let src = &pinned_ro
                                [base + swa_i * blk_layer_bytes..base + (swa_i + 1) * blk_layer_bytes];
                            self.d_swa_kv.upload_at_async(dev_off, src, &self.stream)?;
                        }
                    }
                    self.stream.synchronize()?;
                }
            } else {
                for &(b, blob) in &valid_blocks {
                    let ring_off = ((b * KV_BLOCK_SIZE) % win) * sb;
                    for swa_i in 0..n_swa {
                        let dev_off =
                            swa_i * self.swa_layer_stride + seq.swa_ring_id * ring_bytes + ring_off;
                        let src = &blob[swa_i * blk_layer_bytes..(swa_i + 1) * blk_layer_bytes];
                        self.d_swa_kv.upload_at_async(dev_off, src, &self.stream)?;
                    }
                }
                self.stream.synchronize()?;
            }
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

    fn rollback_reserved_positions(&mut self, seq: &mut SeqKvState, orig_len: usize) {
        self.kv_pool.rollback_seq(seq, orig_len);
        if seq.swa_ring_id < self.dfly_top_g_pos.len()
            && self.dfly_top_g_pos[seq.swa_ring_id] >= orig_len as i32
        {
            self.dfly_top_g_pos[seq.swa_ring_id] = -1;
        }
        if self.swa_snap_active {
            self.swa_snap_active = false;
            self.swa_snap_n_slots = 0;
            self.vcache.abort_spec_verify();
        }
    }

    fn commit_prefix_dsa_only(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.kv_pool.commit_prefix(seq, full_tokens, &[]);
    }

    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        let win = self.kv_pool.window.max(1);
        let sb = self.kv_pool.dtype.slot_bytes();
        let ring_bytes = win * sb;
        let blk_layer_bytes = KV_BLOCK_SIZE * sb;
        let n_swa = self.kv_pool.n_swa_layers;
        let blk_total_bytes = n_swa * blk_layer_bytes;
        let in_window = self.kv_pool.missing_swa_blocks_in_window(seq, full_tokens);
        if in_window.is_empty() || blk_total_bytes == 0 {
            self.kv_pool.commit_prefix(seq, full_tokens, &[]);
            return;
        }
        let mut captured: Vec<(usize, Arc<Vec<u8>>)> = Vec::with_capacity(in_window.len());
        let max_batch_blks = self.h_z_cpu.bytes() / blk_total_bytes;
        if max_batch_blks > 0 {
            for chunk in in_window.chunks(max_batch_blks) {
                let mut ok = true;
                {
                    let pinned = self.h_z_cpu.as_mut_slice();
                    'outer: for (ci, &b) in chunk.iter().enumerate() {
                        let ring_off = ((b * KV_BLOCK_SIZE) % win) * sb;
                        let base = ci * blk_total_bytes;
                        for swa_i in 0..n_swa {
                            let dev_off = swa_i * self.swa_layer_stride
                                + seq.swa_ring_id * ring_bytes
                                + ring_off;
                            let dst = &mut pinned
                                [base + swa_i * blk_layer_bytes..base + (swa_i + 1) * blk_layer_bytes];
                            if self
                                .d_swa_kv
                                .download_at_async(dev_off, dst, &self.stream)
                                .is_err()
                            {
                                ok = false;
                                break 'outer;
                            }
                        }
                    }
                }
                if ok && self.stream.synchronize().is_ok() {
                    let pinned_ro = self.h_z_cpu.as_slice();
                    for (ci, &b) in chunk.iter().enumerate() {
                        let base = ci * blk_total_bytes;
                        let mut blob = Vec::with_capacity(blk_total_bytes);
                        blob.extend_from_slice(&pinned_ro[base..base + blk_total_bytes]);
                        captured.push((b, Arc::new(blob)));
                    }
                }
            }
        } else {
            let mut staged: Vec<(usize, Vec<u8>)> = Vec::with_capacity(in_window.len());
            let mut ok = true;
            for &b in &in_window {
                let ring_off = ((b * KV_BLOCK_SIZE) % win) * sb;
                let mut blob = vec![0u8; blk_total_bytes];
                for swa_i in 0..n_swa {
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
                if !ok {
                    break;
                }
                staged.push((b, blob));
            }
            if ok && self.stream.synchronize().is_ok() {
                for (b, blob) in staged {
                    captured.push((b, Arc::new(blob)));
                }
            }
        }
        self.kv_pool.commit_prefix(seq, full_tokens, &captured);
    }

    fn free_seq(&mut self, seq: SeqKvState) {
        let ring = seq.swa_ring_id;
        if let Some(ref mut dfly) = self.dfly {
            if ring < dfly.has_hidden.len() {
                dfly.has_hidden[ring] = false;
            }
        }
        if let Some(ref mut ctrl) = self.dfly_ctrl {
            ctrl.reset_slot(ring);
        }
        if ring < self.dfly_top_g_pos.len() {
            self.dfly_top_g_pos[ring] = -1;
        }
        if let Some(suf) = self.batched_suffix.get_mut(ring) {
            suf.reset();
        }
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

    fn draft_tokens_with_history(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        seq: &SeqKvState,
        history: &[i32],
        max_draft: usize,
        sampling: &SamplingParams,
        rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        self.dfly_draft_tokens_with_history(
            anchor_tok, anchor_pos, seq, history, max_draft, sampling, rng_state,
        )
    }

    fn supports_batched_spec(&self) -> bool {
        self.dfly.is_some() && !self.vcache.deterministic
    }

    fn draft_batch_k1(
        &mut self,
        reqs: &[BatchedSpecDraftReq<'_>],
        max_drafted_slots: usize,
    ) -> Result<Vec<(Option<DraftCandidate>, u64)>, String> {
        self.dfly_draft_batch_k1(reqs, max_drafted_slots)
    }

    fn draft_batch_multi_k(
        &mut self,
        reqs: &[BatchedSpecDraftReq<'_>],
        max_drafted_slots: usize,
    ) -> Result<Vec<(Vec<DraftCandidate>, u64)>, String> {
        self.dfly_draft_batch_multi_k(reqs, max_drafted_slots)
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

    fn finish_batched_spec_slot(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        accepted_row: usize,
        swa_slot: usize,
        backup_idx: usize,
        rejected: bool,
    ) -> Result<(), String> {
        Hy4GpuRuntime::finish_batched_spec_slot(
            self,
            seq,
            new_len,
            accepted_row,
            swa_slot,
            backup_idx,
            rejected,
        )
    }

    fn finish_batched_spec_slot_multi(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        accepted_row: usize,
        swa_slots: &[usize],
        backup_start: usize,
        accepted_k: usize,
        drafted_k: usize,
    ) -> Result<(), String> {
        Hy4GpuRuntime::finish_batched_spec_slot_multi(
            self,
            seq,
            new_len,
            accepted_row,
            swa_slots,
            backup_start,
            accepted_k,
            drafted_k,
        )
    }

    fn notify_spec_outcome(&mut self, drafted: usize, accepted: usize, entropy_nats: f32) {
        self.on_spec_outcome(drafted, accepted, entropy_nats);
    }

    fn notify_decode_entropy(&mut self, batch_m: usize, entropy_nats: f32) {
        self.on_decode_entropy(batch_m, entropy_nats);
    }

    fn supports_compact_logits(&self) -> bool {
        true
    }

    fn supports_compact_logits_with_z(&self) -> bool {
        true
    }

    fn step_batch_compact_with_z(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
        row_margins: &[f32],
        row_min_counts: &[usize],
        row_sampling: &[&SamplingParams],
    ) -> Result<Vec<LogitRow>, String> {
        let batch = BatchTokenStep {
            tokens,
            positions,
            tok_histories,
            seq_states,
            phys_slots,
            logit_rows,
        };
        Hy4GpuRuntime::step_batch_compact_with_z(
            self,
            &batch,
            row_margins,
            row_min_counts,
            row_sampling,
        )
    }

    fn step_batch_compact(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
        row_margins: &[f32],
        row_min_counts: &[usize],
    ) -> Result<Vec<LogitRow>, String> {
        let batch = BatchTokenStep {
            tokens,
            positions,
            tok_histories,
            seq_states,
            phys_slots,
            logit_rows,
        };
        Hy4GpuRuntime::step_batch_compact(self, &batch, row_margins, row_min_counts)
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
