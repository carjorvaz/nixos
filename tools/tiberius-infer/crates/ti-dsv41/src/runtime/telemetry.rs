use std::ffi::c_void;

use ti_cuda::{CudaContext, CudaEvent};
use ti_format::gguf::GgmlType;

use crate::kv::{DSV41_COMP_STRIDE, DSV41_HEAD_DIM};
use crate::profile::save_expert_profile;
use crate::quants::{
    dot_iq1_m_q8_k_scalar, dot_iq2_s_q8_k_scalar, dot_iq2_xs_q8_k_scalar, dot_iq2_xxs_q8_k_scalar,
    dot_iq3_xxs_q8_k_scalar, quantize_row_q8_k, BlockQ8K, QK_K,
};

use super::{align256, div_ceil, DevWeight, Dsv41Runtime, MoeGroupDesc, TrunkLayer};

pub const GDDR6_ROOFLINE_BPS: f64 = 706.9e9;
pub const DDR4_ROOFLINE_BPS: f64 = 70.7e9;
pub const PCIE_ROOFLINE_BPS: f64 = 12.26e9;
pub const OPTANE_DAX_ROOFLINE_BPS: f64 = 17.53e9;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dsv41PhaseTelemetry {
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub steps: u64,
    pub gpu_trunk_us: u64,
    pub cpu_moe_us: u64,
    pub pcie_dma_us: u64,
    pub kv_attn_us: u64,
    pub engram_us: u64,
    pub spec_draft_us: u64,
    pub spec_verify_us: u64,
    pub other_us: u64,
    pub vcache_hits: u64,
    pub vcache_misses: u64,
    pub vram_bytes_moved: u64,
    pub ddr4_bytes_moved: u64,
    pub pcie_bytes_moved: u64,
    pub optane_dax_bytes_moved: u64,
    pub r4_hits: u64,
    pub r4_misses: u64,
    pub r4_cold_bypasses: u64,
    pub r4_evictions: u64,
}

impl Dsv41PhaseTelemetry {
    pub fn total_us(&self) -> u64 {
        self.gpu_trunk_us
            .saturating_add(self.cpu_moe_us)
            .saturating_add(self.pcie_dma_us)
            .saturating_add(self.kv_attn_us)
            .saturating_add(self.engram_us)
            .saturating_add(self.spec_draft_us)
            .saturating_add(self.spec_verify_us)
            .saturating_add(self.other_us)
    }

    pub fn add_assign(&mut self, other: &Self) {
        self.prefill_tokens = self.prefill_tokens.saturating_add(other.prefill_tokens);
        self.decode_tokens = self.decode_tokens.saturating_add(other.decode_tokens);
        self.steps = self.steps.saturating_add(other.steps);
        self.gpu_trunk_us = self.gpu_trunk_us.saturating_add(other.gpu_trunk_us);
        self.cpu_moe_us = self.cpu_moe_us.saturating_add(other.cpu_moe_us);
        self.pcie_dma_us = self.pcie_dma_us.saturating_add(other.pcie_dma_us);
        self.kv_attn_us = self.kv_attn_us.saturating_add(other.kv_attn_us);
        self.engram_us = self.engram_us.saturating_add(other.engram_us);
        self.spec_draft_us = self.spec_draft_us.saturating_add(other.spec_draft_us);
        self.spec_verify_us = self.spec_verify_us.saturating_add(other.spec_verify_us);
        self.other_us = self.other_us.saturating_add(other.other_us);
        self.vcache_hits = self.vcache_hits.saturating_add(other.vcache_hits);
        self.vcache_misses = self.vcache_misses.saturating_add(other.vcache_misses);
        self.vram_bytes_moved = self.vram_bytes_moved.saturating_add(other.vram_bytes_moved);
        self.ddr4_bytes_moved = self.ddr4_bytes_moved.saturating_add(other.ddr4_bytes_moved);
        self.pcie_bytes_moved = self.pcie_bytes_moved.saturating_add(other.pcie_bytes_moved);
        self.optane_dax_bytes_moved = self
            .optane_dax_bytes_moved
            .saturating_add(other.optane_dax_bytes_moved);
        self.r4_hits = self.r4_hits.saturating_add(other.r4_hits);
        self.r4_misses = self.r4_misses.saturating_add(other.r4_misses);
        self.r4_cold_bypasses = self
            .r4_cold_bypasses
            .saturating_add(other.r4_cold_bypasses);
        self.r4_evictions = self.r4_evictions.saturating_add(other.r4_evictions);
    }

    pub fn vcache_hit_ratio(&self) -> f64 {
        let total = self.vcache_hits.saturating_add(self.vcache_misses);
        if total == 0 {
            0.0
        } else {
            (self.vcache_hits as f64) / (total as f64)
        }
    }

    pub fn r4_hit_ratio(&self) -> f64 {
        let total = self.r4_hits.saturating_add(self.r4_misses);
        if total == 0 {
            0.0
        } else {
            (self.r4_hits as f64) / (total as f64)
        }
    }

    pub fn gddr6_roofline_util(&self) -> f64 {
        let gpu_us = self.gpu_trunk_us.saturating_add(self.kv_attn_us);
        if gpu_us == 0 || self.vram_bytes_moved == 0 {
            0.0
        } else {
            let bps = (self.vram_bytes_moved as f64) / ((gpu_us as f64) * 1e-6);
            bps / GDDR6_ROOFLINE_BPS
        }
    }

    pub fn ddr4_roofline_util(&self) -> f64 {
        if self.cpu_moe_us == 0 || self.ddr4_bytes_moved == 0 {
            0.0
        } else {
            let bps = (self.ddr4_bytes_moved as f64) / ((self.cpu_moe_us as f64) * 1e-6);
            bps / DDR4_ROOFLINE_BPS
        }
    }

    pub fn pcie_roofline_util(&self) -> f64 {
        if self.pcie_dma_us == 0 || self.pcie_bytes_moved == 0 {
            0.0
        } else {
            let bps = (self.pcie_bytes_moved as f64) / ((self.pcie_dma_us as f64) * 1e-6);
            bps / PCIE_ROOFLINE_BPS
        }
    }

    pub fn optane_dax_roofline_util(&self) -> f64 {
        let dax_us = self.cpu_moe_us.saturating_add(self.engram_us);
        if dax_us == 0 || self.optane_dax_bytes_moved == 0 {
            0.0
        } else {
            let bps = (self.optane_dax_bytes_moved as f64) / ((dax_us as f64) * 1e-6);
            bps / OPTANE_DAX_ROOFLINE_BPS
        }
    }
}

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

pub(super) struct GpuBreakdown {
    pub(super) ev_start: CudaEvent,
    pub(super) ev_init_end: CudaEvent,
    pub(super) ev_layers: Vec<[CudaEvent; 11]>,
    pub(super) ev_head_start: CudaEvent,
    pub(super) ev_head_end: CudaEvent,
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
    pub(super) fn new(ctx: &CudaContext, n_layers: usize) -> Result<Self, String> {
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

    pub(super) fn reset(&mut self) {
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

    pub(super) fn accumulate(&mut self, n_layers: usize, has_head: bool) -> Result<(), String> {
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

    pub(super) fn summary(&self) -> Option<String> {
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

impl Dsv41Runtime {
    pub fn phase_telemetry(&self) -> Dsv41PhaseTelemetry {
        self.phase_telemetry
    }

    pub fn reset_phase_telemetry(&mut self) {
        self.phase_telemetry = Dsv41PhaseTelemetry::default();
    }

    pub fn record_spec_draft_us(&mut self, elapsed_us: u64) {
        self.phase_telemetry.spec_draft_us = self
            .phase_telemetry
            .spec_draft_us
            .saturating_add(elapsed_us);
    }

    pub(super) fn record_cpu_moe_tier_telemetry(
        &mut self,
        il: usize,
        n_cpu_exec: usize,
        before: crate::cpu_iq::repack_r4::R4CacheSnapshot,
    ) {
        let after = self.moe.r4_stats_snapshot();
        let raw_exp_bytes = (self.moe.layers[il].gate_mat_bytes
            + self.moe.layers[il].up_mat_bytes
            + self.moe.layers[il].down_mat_bytes) as u64;
        let r4_exp_bytes = self
            .moe
            .r4_expert_bytes(il)
            .map(|b| b as u64)
            .unwrap_or(raw_exp_bytes);
        let (r4_h, r4_m, r4_cb, r4_ev, raw_repack) =
            if self.moe.use_r4() && self.moe.layers[il].supports_r4() {
                let h = after.hits.saturating_sub(before.hits) as u64;
                let raw_after = after.cold_raw.saturating_add(after.budget_raw);
                let raw_before = before.cold_raw.saturating_add(before.budget_raw);
                let m = raw_after.saturating_sub(raw_before) as u64;
                let cb = after.cold_bypasses.saturating_sub(before.cold_bypasses) as u64;
                let ev = after.evictions.saturating_sub(before.evictions) as u64;
                let rp = after.raw_repack_reads.saturating_sub(before.raw_repack_reads) as u64;
                (h, m, cb, ev, rp)
            } else {
                (0u64, n_cpu_exec as u64, 0u64, 0u64, 0u64)
            };
        self.phase_telemetry.r4_hits = self.phase_telemetry.r4_hits.saturating_add(r4_h);
        self.phase_telemetry.r4_misses = self.phase_telemetry.r4_misses.saturating_add(r4_m);
        self.phase_telemetry.r4_cold_bypasses = self
            .phase_telemetry
            .r4_cold_bypasses
            .saturating_add(r4_cb);
        self.phase_telemetry.r4_evictions =
            self.phase_telemetry.r4_evictions.saturating_add(r4_ev);
        if self.moe.backing_is_dax() {
            self.phase_telemetry.ddr4_bytes_moved = self
                .phase_telemetry
                .ddr4_bytes_moved
                .saturating_add(r4_h.saturating_mul(r4_exp_bytes));
            self.phase_telemetry.optane_dax_bytes_moved = self
                .phase_telemetry
                .optane_dax_bytes_moved
                .saturating_add(r4_m.saturating_add(raw_repack).saturating_mul(raw_exp_bytes));
        } else {
            self.phase_telemetry.ddr4_bytes_moved = self
                .phase_telemetry
                .ddr4_bytes_moved
                .saturating_add((n_cpu_exec as u64).saturating_mul(raw_exp_bytes));
        }
    }

    pub(super) fn record_engram_dax_bytes(&mut self, n_rows: usize, head_dim: usize) {
        if self.model.tensor_is_dax("per_layer_token_embd.weight") {
            let row_bytes = (head_dim / 32) * 18;
            self.phase_telemetry.optane_dax_bytes_moved = self
                .phase_telemetry
                .optane_dax_bytes_moved
                .saturating_add((n_rows.saturating_mul(row_bytes)) as u64);
        }
    }

    pub(super) fn record_step_other_us(&mut self, prev: &Dsv41PhaseTelemetry, step_total_us: u64) {
        let accounted = self
            .phase_telemetry
            .gpu_trunk_us
            .saturating_sub(prev.gpu_trunk_us)
            .saturating_add(
                self.phase_telemetry
                    .kv_attn_us
                    .saturating_sub(prev.kv_attn_us),
            )
            .saturating_add(
                self.phase_telemetry
                    .cpu_moe_us
                    .saturating_sub(prev.cpu_moe_us),
            )
            .saturating_add(
                self.phase_telemetry
                    .pcie_dma_us
                    .saturating_sub(prev.pcie_dma_us),
            )
            .saturating_add(
                self.phase_telemetry
                    .engram_us
                    .saturating_sub(prev.engram_us),
            );
        self.phase_telemetry.other_us = self
            .phase_telemetry
            .other_us
            .saturating_add(step_total_us.saturating_sub(accounted));
    }

    pub fn flush_expert_profile(&self) -> Result<(), String> {
        if let (Some(ref path), Some(ref counts)) = (&self.record_profile_path, &self.profile_counts) {
            save_expert_profile(path, self.cfg.block_count, self.cfg.n_expert, counts)?;
            eprintln!("[ti-dsv41] saved expert profile to {}", path.display());
        }
        Ok(())
    }

    pub fn reset_stats(&mut self) {
        self.stats = RuntimeStats::default();
        self.phase_telemetry = Dsv41PhaseTelemetry::default();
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
        let mut iq_probe_layers: Vec<(usize, GgmlType)> = Vec::new();
        let mut seen_gate: Vec<GgmlType> = Vec::new();
        let mut seen_down: Vec<GgmlType> = Vec::new();
        for (il, lr) in self.moe.layers.iter().enumerate() {
            if lr.gate_ty != lr.up_ty {
                continue;
            }
            let new_gate = !seen_gate.contains(&lr.gate_ty);
            let new_down = !seen_down.contains(&lr.down_ty);
            if new_gate || new_down {
                if new_gate {
                    seen_gate.push(lr.gate_ty);
                }
                if new_down {
                    seen_down.push(lr.down_ty);
                }
                iq_probe_layers.push((il, lr.gate_ty));
            }
        }
        for (il, expected_ty) in iq_probe_layers {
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
                    GgmlType::IQ2_S => dot_iq2_s_q8_k_scalar(row, &x_q8k),
                    GgmlType::IQ3_XXS => dot_iq3_xxs_q8_k_scalar(row, &x_q8k),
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

            let mut down_f16_h = Vec::new();
            if lr.down_ty != lr.gate_ty {
                let mut mid_cpu = vec![0.0f32; ff_exp];
                dev_iq_out.download_at_async(0, &mut mid_cpu, &self.stream)?;
                self.stream.synchronize()?;
                let mut mid_q8k = vec![BlockQ8K::default(); ff_exp / QK_K];
                quantize_row_q8_k(&mid_cpu, &mut mid_q8k);
                let rb_d = lr.down_ty.nbytes(ff_exp).unwrap();
                let mut cpu_d = vec![0.0f32; d];
                for r in 0..d {
                    let row = &mat_d[r * rb_d..(r + 1) * rb_d];
                    cpu_d[r] = match lr.down_ty {
                        GgmlType::IQ1_M => dot_iq1_m_q8_k_scalar(row, &mid_q8k),
                        GgmlType::IQ2_XXS => dot_iq2_xxs_q8_k_scalar(row, &mid_q8k),
                        GgmlType::IQ2_XS => dot_iq2_xs_q8_k_scalar(row, &mid_q8k),
                        GgmlType::IQ2_S => dot_iq2_s_q8_k_scalar(row, &mid_q8k),
                        GgmlType::IQ3_XXS => dot_iq3_xxs_q8_k_scalar(row, &mid_q8k),
                        _ => unreachable!(),
                    };
                }
                let rel_d = Self::rel_diff(&cpu_d, &ref_h);
                eprintln!("[dp4a-check] down {:?} vs Q8_K rel_l2={rel_d:.5}", lr.down_ty);
                assert!(rel_d < 0.015, "down {:?} dp4a rel_l2={rel_d}", lr.down_ty);

                self.matmul_iq_vram(lr.down_ty, dev_d.as_device_ptr(), dev_iq_out.as_device_ptr(), false, false, f_down.as_device_ptr(), 1, d, ff_exp, false)?;
                down_f16_h.resize(d, 0.0f32);
                f_down.download_at_async(0, &mut down_f16_h, &self.stream)?;
                self.stream.synchronize()?;
                let rel_df16 = Self::rel_diff(&cpu_d, &down_f16_h);
                eprintln!("[dp4a-check] down {:?} dequant_f16+cublas vs Q8_K rel_l2={rel_df16:.5}", lr.down_ty);
                assert!(rel_df16 < 0.015, "down {:?} dequant_f16 rel_l2={rel_df16}", lr.down_ty);
            }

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

            f_down.memset_zero_async(0, d * 4, &self.stream)?;
            self.launch_moe6_gate_up_swiglu_q8(lr.gate_ty, &g_ptrs, &u_ptrs, 6, ff_exp, d, clamp, false)?;
            self.launch_moe6_down_add_opt(lr.down_ty, &d_ptrs, &wts6, 6, d, ff_exp, f_down.as_device_ptr(), false)?;
            let mut fup_h = vec![0.0f32; d];
            f_down.download_at_async(0, &mut fup_h, &self.stream)?;
            self.stream.synchronize()?;
            let rel_p = Self::rel_diff(&ref6_h, &fup_h);
            eprintln!("[moe6-p4-check] {expected_ty:?} persistent_q8+down_p4(h=6) rel_l2={rel_p:.6}");
            assert!(rel_p < 1e-4, "{expected_ty:?} moe6_p4(h=6) mismatch rel_l2={rel_p}");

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

                Self::launch_repack_iq_soa(&self.kernels, lr.gate_ty, dev_g.as_device_ptr(), ff_exp, d, &self.stream)?;
                Self::launch_repack_iq_soa(&self.kernels, lr.up_ty, dev_u.as_device_ptr(), ff_exp, d, &self.stream)?;
                Self::launch_repack_iq_soa(&self.kernels, lr.down_ty, dev_d.as_device_ptr(), d, ff_exp, &self.stream)?;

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

                self.quantize_q8_1(dev_x.as_device_ptr(), self.gpu_moe_q8_x.as_device_ptr(), 1, d)?;

                self.matmul_iq_vram(expected_ty, dev_g.as_device_ptr(), self.gpu_moe_q8_x.as_device_ptr(), true, false, dev_iq_out.as_device_ptr(), 1, ff_exp, d, true)?;
                let mut soa_y = vec![0.0f32; ff_exp];
                dev_iq_out.download_at_async(0, &mut soa_y, &self.stream)?;
                self.stream.synchronize()?;
                let rel_soa_g = Self::rel_diff(&gpu_y, &soa_y);
                eprintln!("[soa16-check] {expected_ty:?} gemv_q8_1 vs raw rel_l2={rel_soa_g:.7}");
                assert!(rel_soa_g < 1e-5, "{expected_ty:?} SoA16 gemv mismatch rel_l2={rel_soa_g}");

                self.matmul_iq_vram(expected_ty, dev_g.as_device_ptr(), dev_x.as_device_ptr(), false, false, dev_iq_f16_out.as_device_ptr(), 1, ff_exp, d, true)?;
                let mut soa_f16_y = vec![0.0f32; ff_exp];
                dev_iq_f16_out.download_at_async(0, &mut soa_f16_y, &self.stream)?;
                self.stream.synchronize()?;
                let rel_soa_f16 = Self::rel_diff(&f16_y, &soa_f16_y);
                eprintln!("[soa16-check] {expected_ty:?} dequant_f16+cublas vs raw rel_l2={rel_soa_f16:.7}");
                assert!(rel_soa_f16 < 1e-5, "{expected_ty:?} SoA16 dequant_f16 mismatch rel_l2={rel_soa_f16}");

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

                if lr.down_ty != lr.gate_ty {
                    self.matmul_iq_vram(lr.down_ty, dev_d.as_device_ptr(), self.x_q8_1.as_device_ptr(), true, false, f_down.as_device_ptr(), 1, d, ff_exp, true)?;
                    let mut soa_dg = vec![0.0f32; d];
                    f_down.download_at_async(0, &mut soa_dg, &self.stream)?;
                    self.stream.synchronize()?;
                    let rel_soa_dg = Self::rel_diff(&ref_h, &soa_dg);
                    eprintln!("[soa16-check] down {:?} gemv_q8_1 vs raw rel_l2={rel_soa_dg:.7}", lr.down_ty);
                    assert!(rel_soa_dg < 1e-5, "down {:?} SoA16 gemv mismatch rel_l2={rel_soa_dg}", lr.down_ty);

                    self.matmul_iq_vram(lr.down_ty, dev_d.as_device_ptr(), self.gpu_moe_gate.as_device_ptr(), false, false, f_down.as_device_ptr(), 1, d, ff_exp, true)?;
                    let mut soa_df16 = vec![0.0f32; d];
                    f_down.download_at_async(0, &mut soa_df16, &self.stream)?;
                    self.stream.synchronize()?;
                    let rel_soa_df16 = Self::rel_diff(&down_f16_h, &soa_df16);
                    eprintln!("[soa16-check] down {:?} dequant_f16+cublas vs raw rel_l2={rel_soa_df16:.7}", lr.down_ty);
                    assert!(rel_soa_df16 < 1e-5, "down {:?} SoA16 dequant_f16 mismatch rel_l2={rel_soa_df16}", lr.down_ty);
                }
            }
        }

        {
            let l0 = &self.layers[0];
            let hc = self.cfg.hc_mult;
            let hc_dim = hc * d;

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
                self.launch_attn_mqa(0, 0, 0, 0, 1, 63, 0, 0, 0, 0, false)?;
                let mut ha_r = vec![0.0f32; nh * hd];
                let mut ha_m = vec![0.0f32; nh * hd];
                out_ref.download_at_async(0, &mut ha_r, &self.stream)?;
                self.attn_out.download_at_async(0, &mut ha_m, &self.stream)?;
                self.stream.synchronize()?;
                let rel_mqa = Self::rel_diff(&ha_r, &ha_m);
                eprintln!("[attn-check] MQA split-KV F32 vs dsv41_attn_f16 rel_l2={rel_mqa:.7}");
                let mqa_tol = if self.opt_r2_attn > 0 { 2e-3 } else { 1e-4 };
                assert!(rel_mqa < mqa_tol, "MQA F32 mismatch rel_l2={rel_mqa}");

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
                self.launch_attn_mqa(0, 0, 0, 0, 1, 63, 0, 0, 0, 0, true)?;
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

        {
            let l0 = &self.layers[0];
            let nq = self.cfg.n_lora_q;
            let nh = self.cfg.n_head;
            let hd = DSV41_HEAD_DIM;
            let n_nope = hd - self.cfg.n_rot;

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

                let mut tk_host = vec![-1i32; k_sel];
                for i in 0..40 {
                    tk_host[i] = ((i * 2) % n_comp_rows) as i32;
                }
                let dev_tk = self.ctx.alloc_bytes(k_sel * 4)?;
                let dev_nv = self.ctx.alloc_bytes(4)?;
                dev_tk.upload_async(&tk_host, &self.stream)?;
                dev_nv.upload_async(&[n_comp_rows as i32], &self.stream)?;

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
                    0, 0, 0, 0, 1, 31, dev_cc.as_device_ptr(), dev_tk.as_device_ptr(), dev_nv.as_device_ptr(), k_sel, false,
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

            {
                let l0 = &self.layers[0];
                let hc = self.cfg.hc_mult;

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
                3.25
            } else if i % 13 == 0 {
                -0.0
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

            for (tag, ty) in [
                ("IQ1_M", GgmlType::IQ1_M),
                ("IQ2_XXS", GgmlType::IQ2_XXS),
                ("IQ2_XS", GgmlType::IQ2_XS),
                ("IQ2_S", GgmlType::IQ2_S),
                ("IQ3_XXS", GgmlType::IQ3_XXS),
            ] {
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
        self.dev_pos.upload_at_async(0, &[127i32], &self.stream)?;
        bench_40("attn_mqa (active@128)", nl * 128 * DSV41_HEAD_DIM * 2, &mut |il| {
            self.launch_attn_mqa(il, 0, 0, 0, 1, 127, 0, 0, 0, 0, true)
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
}
