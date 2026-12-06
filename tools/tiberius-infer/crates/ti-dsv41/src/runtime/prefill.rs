use std::ffi::c_void;
use std::time::Instant;

use ti_cuda::{CudaContext, CudaEvent, CudaStream, CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_16F, CUDA_R_32F};
use ti_format::gguf::GgmlType;

use crate::dspark::DSPARK_CAPTURE_MAX_M;
use crate::engram::{engram_hash_sequence, gather_engram_rows_f32, gather_engram_rows_pread};
use crate::kv::{Dsv41KvCache, DSV41_COMP_STRIDE, DSV41_HEAD_DIM, DSV41_IDX_DIM};
use crate::vcache::VramExpertLoc;

use super::cuda_graphs::GraphCaptureState;
use super::{
    align256, div_ceil, pin_mut_slice, pin_slice, DevWeight, Dsv41Runtime, ATTN_SUBCHUNK,
    BLOCK_Q8_1_BYTES, FP16_STAGE_BYTES, GPU_MOE_MAX_M,
};

pub(super) struct PrefillProfileState {
    ev_sub: Vec<[CudaEvent; 6]>,
    ev_tail: Option<[CudaEvent; 4]>,
    ev_pool: Vec<CudaEvent>,
    spans: Vec<(u8, usize, usize)>,
    spans_used: usize,
    pre_ms: f64,
    idx_ms: f64,
    attn_ms: f64,
    post_ms: f64,
    sh_ms: f64,
    moe_gpu_ms: f64,
    cpu_add_ms: f64,
    ffn_ms: f64,
}

impl PrefillProfileState {
    pub(super) fn new(ctx: &CudaContext, enabled: bool, n_subchunks: usize) -> Result<Self, String> {
        let ev_sub = if enabled {
            let mut v = Vec::with_capacity(n_subchunks);
            for _ in 0..n_subchunks {
                v.push([
                    ctx.new_event()?,
                    ctx.new_event()?,
                    ctx.new_event()?,
                    ctx.new_event()?,
                    ctx.new_event()?,
                    ctx.new_event()?,
                ]);
            }
            v
        } else {
            Vec::new()
        };
        let ev_tail = if enabled {
            Some([
                ctx.new_event()?,
                ctx.new_event()?,
                ctx.new_event()?,
                ctx.new_event()?,
            ])
        } else {
            None
        };
        Ok(Self {
            ev_sub,
            ev_tail,
            ev_pool: Vec::new(),
            spans: Vec::new(),
            spans_used: 0,
            pre_ms: 0.0,
            idx_ms: 0.0,
            attn_ms: 0.0,
            post_ms: 0.0,
            sh_ms: 0.0,
            moe_gpu_ms: 0.0,
            cpu_add_ms: 0.0,
            ffn_ms: 0.0,
        })
    }

    pub(super) fn is_enabled(&self) -> bool {
        self.ev_tail.is_some()
    }

    pub(super) fn begin_span(
        &mut self,
        phase: u8,
        ctx: &CudaContext,
        stream: &CudaStream,
    ) -> Result<Option<usize>, String> {
        if self.ev_tail.is_none() {
            return Ok(None);
        }
        let sidx = self.spans_used;
        let e0 = sidx * 2;
        let e1 = e0 + 1;
        while self.ev_pool.len() <= e1 {
            self.ev_pool.push(ctx.new_event()?);
        }
        if sidx < self.spans.len() {
            self.spans[sidx] = (phase, e0, e1);
        } else {
            self.spans.push((phase, e0, e1));
        }
        self.spans_used = sidx + 1;
        self.ev_pool[e0].record(stream)?;
        Ok(Some(sidx))
    }

    pub(super) fn end_span(&self, token: Option<usize>, stream: &CudaStream) -> Result<(), String> {
        if let Some(sidx) = token {
            let (_, _, e1) = self.spans[sidx];
            self.ev_pool[e1].record(stream)?;
        }
        Ok(())
    }

    pub(super) fn record_sub(&self, sub_idx: usize, slot: usize, stream: &CudaStream) -> Result<(), String> {
        if !self.ev_sub.is_empty() {
            self.ev_sub[sub_idx][slot].record(stream)?;
        }
        Ok(())
    }

    pub(super) fn record_tail(&self, slot: usize, stream: &CudaStream) -> Result<(), String> {
        if let Some(ref ev) = self.ev_tail {
            ev[slot].record(stream)?;
        }
        Ok(())
    }

    pub(super) fn finish_layer(
        &mut self,
        n_subchunks: usize,
        hoist_shexp: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if let Some(ref ev) = self.ev_tail {
            ev[3].record(stream)?;
            stream.synchronize()?;
            if self.spans_used > 0 {
                for &(phase, e0, e1) in &self.spans[..self.spans_used] {
                    let ms = self.ev_pool[e1].elapsed_ms_since(&self.ev_pool[e0])? as f64;
                    match phase {
                        0 => self.pre_ms += ms,
                        1 => self.idx_ms += ms,
                        2 => self.attn_ms += ms,
                        3 => self.post_ms += ms,
                        4 => self.sh_ms += ms,
                        _ => {}
                    }
                }
                self.spans_used = 0;
            } else {
                for s in 0..n_subchunks {
                    self.pre_ms += self.ev_sub[s][1].elapsed_ms_since(&self.ev_sub[s][0])? as f64;
                    self.idx_ms += self.ev_sub[s][2].elapsed_ms_since(&self.ev_sub[s][1])? as f64;
                    self.attn_ms += self.ev_sub[s][3].elapsed_ms_since(&self.ev_sub[s][2])? as f64;
                    self.post_ms += self.ev_sub[s][4].elapsed_ms_since(&self.ev_sub[s][3])? as f64;
                    self.sh_ms += self.ev_sub[s][5].elapsed_ms_since(&self.ev_sub[s][4])? as f64;
                }
                if hoist_shexp {
                    self.sh_ms += ev[0].elapsed_ms_since(&self.ev_sub[n_subchunks - 1][5])? as f64;
                }
            }
            self.moe_gpu_ms += ev[1].elapsed_ms_since(&ev[0])? as f64;
            self.cpu_add_ms += ev[2].elapsed_ms_since(&ev[1])? as f64;
            self.ffn_ms += ev[3].elapsed_ms_since(&ev[2])? as f64;
        }
        Ok(())
    }

    pub(super) fn report(&self, nt: usize, start_pos: usize) {
        if self.ev_tail.is_some() {
            let tot = self.pre_ms
                + self.idx_ms
                + self.attn_ms
                + self.post_ms
                + self.sh_ms
                + self.moe_gpu_ms
                + self.cpu_add_ms
                + self.ffn_ms;
            eprintln!(
                "  [pf-gpu nt={nt} pos={start_pos}] tot={:.2}s | pre={:.2}s idx={:.2}s attn={:.2}s post={:.2}s sh={:.2}s | moe_gpu+pcie={:.2}s cpu_tail+add={:.2}s ffn_post={:.2}s",
                tot / 1000.0,
                self.pre_ms / 1000.0,
                self.idx_ms / 1000.0,
                self.attn_ms / 1000.0,
                self.post_ms / 1000.0,
                self.sh_ms / 1000.0,
                self.moe_gpu_ms / 1000.0,
                self.cpu_add_ms / 1000.0,
                self.ffn_ms / 1000.0
            );
        }
    }
}

impl Dsv41Runtime {
    pub(super) fn prefetch_engram_slot(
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
        self.record_engram_dax_bytes(nt * n_cols, h_dim);
        self.phase_telemetry.pcie_bytes_moved = self
            .phase_telemetry
            .pcie_bytes_moved
            .saturating_add((nt * n_cols * h_dim * 4) as u64);
        self.ev_engram_ready[ei].record(&self.stream_pcie)?;
        Ok(())
    }

    pub(super) fn launch_engram_gpu(&self, il: usize, ei: usize, sub0: usize, sub_m: usize) -> Result<(), String> {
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

    pub(super) fn launch_layer_shexp_batched(&self, il: usize, nt: usize) -> Result<(), String> {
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
            let mut o_p = xf_p;
            let mut n_i = n_swi as i32;
            let mut cl = clamp;
            // SAFETY: shexp_gate/shexp_up hold >= n_swi f32s and xf_p holds >= n_swi f16s.
            unsafe {
                self.kernels.swiglu_clamp_f16.launch(
                    (div_ceil((n_swi + 3) / 4, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut g_p as *mut _ as *mut c_void,
                        &mut u_p as *mut _ as *mut c_void,
                        &mut o_p as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut cl as *mut _ as *mut c_void,
                    ],
                )?;
            }

            self._cublas.gemm_f16_tn_f32(wd_f16, xf_p, out_ptr, sm, d, ff_exp, &self.stream)?;
            s0 += sm;
        }
        Ok(())
    }

    pub(super) fn launch_iq_expert_m(
        &self,
        loc: VramExpertLoc,
        m_exp: usize,
        idxs_p: u64,
        wts_p: u64,
        clamp: f32,
        is_soa: bool,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let ff_exp = self.cfg.n_ff_exp;
        let step = if m_exp <= 16 { 8 } else { GPU_MOE_MAX_M };
        for ch0 in (0..m_exp).step_by(step) {
            let sub_m = (m_exp - ch0).min(step);
            let sub_idxs = idxs_p + (ch0 * 4) as u64;
            let sub_wts = wts_p + (ch0 * 4) as u64;
            let (x_in_ptr, is_q8, x_pre_f16) = if sub_m <= 8 {
                let mut src_p = self.cur_f32.as_device_ptr();
                let mut dst_p = self.gpu_moe_x_tmp.as_device_ptr();
                let mut rp = sub_idxs;
                let mut m_i = sub_m as i32;
                let mut d_i = d as i32;
                // SAFETY: cur_f32, gpu_moe_x_tmp, and sub_idxs satisfy k_gather_rows_f32 ABI.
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
                self.quantize_q8_1(self.gpu_moe_x_tmp.as_device_ptr(), self.gpu_moe_q8_x.as_device_ptr(), sub_m, d)?;
                (self.gpu_moe_q8_x.as_device_ptr(), true, false)
            } else {
                let mut src_p = self.cur_f32.as_device_ptr();
                let mut dst_p = self.x_f16_stage.as_device_ptr();
                let mut rp = sub_idxs;
                let mut m_i = sub_m as i32;
                let mut d_i = d as i32;
                // SAFETY: cur_f32, x_f16_stage (>= GPU_MOE_MAX_M * d f16s), and sub_idxs match k_gather_rows_f16 ABI.
                unsafe {
                    self.kernels.gather_rows_f16.launch(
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
                (self.x_f16_stage.as_device_ptr(), false, true)
            };
            self.matmul_iq_vram(loc.gate_ty, loc.gate_ptr, x_in_ptr, is_q8, x_pre_f16, self.gpu_moe_gate.as_device_ptr(), sub_m, ff_exp, d, is_soa)?;
            self.matmul_iq_vram(loc.up_ty, loc.up_ptr, x_in_ptr, is_q8, x_pre_f16, self.gpu_moe_up.as_device_ptr(), sub_m, ff_exp, d, is_soa)?;
            let (mid_ptr, mid_is_q8, mid_pre_f16) = if sub_m <= 8 {
                let n_swi = sub_m * ff_exp;
                let mut g_p = self.gpu_moe_gate.as_device_ptr();
                let mut u_p = self.gpu_moe_up.as_device_ptr();
                let mut n_i = n_swi as i32;
                let mut cl = clamp;
                // SAFETY: gpu_moe_gate and gpu_moe_up hold >= n_swi f32 elements.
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
                self.quantize_q8_1(self.gpu_moe_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), sub_m, ff_exp)?;
                (self.gpu_moe_q8_mid.as_device_ptr(), true, false)
            } else {
                let n_swi = sub_m * ff_exp;
                let mut g_p = self.gpu_moe_gate.as_device_ptr();
                let mut u_p = self.gpu_moe_up.as_device_ptr();
                let mut o_p = self.x_f16_stage.as_device_ptr();
                let mut n_i = n_swi as i32;
                let mut cl = clamp;
                // SAFETY: gpu_moe_gate/up hold >= n_swi f32s and x_f16_stage holds >= n_swi f16s.
                unsafe {
                    self.kernels.swiglu_clamp_f16.launch(
                        (div_ceil((n_swi + 3) / 4, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut g_p as *mut _ as *mut c_void,
                            &mut u_p as *mut _ as *mut c_void,
                            &mut o_p as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut cl as *mut _ as *mut c_void,
                        ],
                    )?;
                }
                (self.x_f16_stage.as_device_ptr(), false, true)
            };
            self.matmul_iq_vram(loc.down_ty, loc.down_ptr, mid_ptr, mid_is_q8, mid_pre_f16, self.gpu_moe_down.as_device_ptr(), sub_m, d, ff_exp, is_soa)?;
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

    pub(super) fn stage_pcie_expert(
        &mut self,
        buf: usize,
        il: usize,
        eid: usize,
        repack_soa: bool,
    ) -> Result<VramExpertLoc, String> {
        let t_pcie = Instant::now();
        let lr = &self.moe.layers[il];
        let expert_bytes = (lr.gate_mat_bytes + lr.up_mat_bytes + lr.down_mat_bytes) as u64;
        let up_off = align256(lr.gate_mat_bytes);
        let down_off = up_off + align256(lr.up_mat_bytes);
        let total = down_off + align256(lr.down_mat_bytes);
        debug_assert!(total <= self.pcie_slot_stride);

        self.ev_pcie_h2d_done[buf].synchronize()?;
        self.stream_pcie.wait_event(&self.ev_pcie_done[buf])?;

        {
            let sl = &mut self.h_pcie_stage[buf].as_mut_slice()[..total];
            // SAFETY: pinned staging buffer holds gate_mat_bytes <= total and eid lies within gate tensor.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    lr.gate_ptr.add(eid * lr.gate_mat_bytes),
                    sl.as_mut_ptr(),
                    lr.gate_mat_bytes,
                );
            }
        }
        self.d_pcie_scratch[buf].upload_at_async_raw(
            0,
            self.h_pcie_stage[buf].as_ptr(),
            lr.gate_mat_bytes,
            &self.stream_pcie,
        )?;
        {
            let sl = &mut self.h_pcie_stage[buf].as_mut_slice()[..total];
            // SAFETY: pinned staging buffer holds up_off + up_mat_bytes <= total and eid lies within up tensor.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    lr.up_ptr.add(eid * lr.up_mat_bytes),
                    sl[up_off..].as_mut_ptr(),
                    lr.up_mat_bytes,
                );
            }
        }
        // SAFETY: up_off + up_mat_bytes lies within h_pcie_stage[buf] and d_pcie_scratch[buf].
        let up_h_ptr = unsafe { self.h_pcie_stage[buf].as_ptr().add(up_off) };
        self.d_pcie_scratch[buf].upload_at_async_raw(
            up_off,
            up_h_ptr,
            lr.up_mat_bytes,
            &self.stream_pcie,
        )?;
        {
            let sl = &mut self.h_pcie_stage[buf].as_mut_slice()[..total];
            // SAFETY: pinned staging buffer holds down_off + down_mat_bytes <= total and eid lies within down tensor.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    lr.down_ptr.add(eid * lr.down_mat_bytes),
                    sl[down_off..].as_mut_ptr(),
                    lr.down_mat_bytes,
                );
            }
        }
        // SAFETY: down_off + down_mat_bytes lies within h_pcie_stage[buf] and d_pcie_scratch[buf].
        let down_h_ptr = unsafe { self.h_pcie_stage[buf].as_ptr().add(down_off) };
        self.d_pcie_scratch[buf].upload_at_async_raw(
            down_off,
            down_h_ptr,
            lr.down_mat_bytes,
            &self.stream_pcie,
        )?;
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
        if repack_soa && self.opt_gpu_soa {
            Self::launch_repack_expert_soa(
                &self.kernels,
                loc,
                self.cfg.n_ff_exp,
                self.cfg.n_embd,
                &self.stream_pcie,
            )?;
        }
        self.ev_pcie_ready[buf].record(&self.stream_pcie)?;
        self.phase_telemetry.pcie_dma_us = self
            .phase_telemetry
            .pcie_dma_us
            .saturating_add(t_pcie.elapsed().as_micros() as u64);
        self.phase_telemetry.pcie_bytes_moved = self
            .phase_telemetry
            .pcie_bytes_moved
            .saturating_add(total as u64);
        self.phase_telemetry.vram_bytes_moved = self
            .phase_telemetry
            .vram_bytes_moved
            .saturating_add(expert_bytes);
        if self.moe.backing_is_dax() {
            self.phase_telemetry.optane_dax_bytes_moved = self
                .phase_telemetry
                .optane_dax_bytes_moved
                .saturating_add(expert_bytes);
        }
        Ok(loc)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_layer_comp_and_indexer(
        &mut self,
        il: usize,
        kv_slot_idx: usize,
        sub0: usize,
        local_off: usize,
        sub_m: usize,
        sub_pos: usize,
        sub_idx: usize,
        ratio: usize,
        n_nope: usize,
        spec_mode: bool,
        cand_sub_max: &mut [usize],
        cur_q8_ready: bool,
    ) -> Result<(u64, u64, u64, usize), String> {
        let d = self.cfg.n_embd;
        let cur_q8_ptr =
            self.cur_q8_1.as_device_ptr() + (local_off * (d >> 5) * BLOCK_Q8_1_BYTES) as u64;
        let qr_ptr = self.qr.as_device_ptr() + (local_off * self.cfg.n_lora_q * 4) as u64;
        let use_q8 = cur_q8_ready && sub_m <= 8;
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

                if use_q8 {
                    self.matmul_q8_1(wkv, cur_q8_ptr, cur_ptr, self.comp_kv.as_device_ptr(), sub_m)?;
                } else {
                    self.matmul(wkv, cur_ptr, self.comp_kv.as_device_ptr(), sub_m, false)?;
                }

                let start_blocks = sub_pos / ratio;
                let end_blocks = (sub_pos + sub_m) / ratio;
                let n_out = end_blocks - start_blocks;

                if ratio == 2 {
                    let wgate = lyr.attn_comp_wgate.unwrap();
                    if use_q8 {
                        self.matmul_q8_1(wgate, cur_q8_ptr, cur_ptr, self.comp_score.as_device_ptr(), sub_m)?;
                    } else {
                        self.matmul(wgate, cur_ptr, self.comp_score.as_device_ptr(), sub_m, false)?;
                    }

                    if n_out > 0 {
                        let kv_ref = self.kv_slot(kv_slot_idx);
                        let mut st_kv = kv_ref.state_kv_r2[kv_slot].as_device_ptr();
                        let mut st_sc = kv_ref.state_score_r2[kv_slot].as_device_ptr();
                        let mut ch_kv = self.comp_kv.as_device_ptr();
                        let mut ch_sc = self.comp_score.as_device_ptr();
                        let mut cnorm_p = self.weight_bufs[cnorm.buf_idx].as_device_ptr();
                        let mut out_l = self.comp_latent.as_device_ptr();
                        let mut sp_i = sub_pos as i32;
                        let mut nt_i = sub_m as i32;
                        let mut hd_i = DSV41_HEAD_DIM as i32;
                        let mut eps = self.cfg.rms_eps;
                        // SAFETY: device pointers and dimensions match k_compress_r2_finish kernel ABI.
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
                        let ckv_p = self.comp_kv.as_device_ptr();
                        let csc_p = self.comp_score.as_device_ptr();
                        if kv_slot_idx == 0 {
                            self.kv.stash_r2_candidates(kv_slot, ckv_p, csc_p, sub_m, &self.stream)?;
                        } else {
                            self.extra_kv[kv_slot_idx - 1].stash_r2_candidates(kv_slot, ckv_p, csc_p, sub_m, &self.stream)?;
                        }
                    } else if (sub_pos + sub_m) % 2 == 1 {
                        let off = (sub_m - 1) * DSV41_HEAD_DIM * 4;
                        let kv_ref = self.kv_slot(kv_slot_idx);
                        kv_ref.state_kv_r2[kv_slot].copy_from_dev_async(
                            0,
                            self.comp_kv.as_device_ptr() + off as u64,
                            DSV41_HEAD_DIM * 4,
                            &self.stream,
                        )?;
                        kv_ref.state_score_r2[kv_slot].copy_from_dev_async(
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

                    let comp_pos_dev = self.dev_comp_pos.as_device_ptr() + (sub0 * 4) as u64;
                    {
                        // SAFETY: sub0 + n_out <= max_chunk fits in pin_comp_pos and is disjoint across subchunks and runs.
                        let cp_sl = unsafe {
                            core::slice::from_raw_parts_mut(
                                (self.pin_comp_pos.as_mut_ptr() as *mut i32).add(sub0),
                                n_out,
                            )
                        };
                        for (b, slot) in cp_sl.iter_mut().enumerate() {
                            *slot = ((start_blocks + b) * ratio) as i32;
                        }
                        self.dev_comp_pos.upload_at_async(sub0 * 4, cp_sl, &self.stream)?;
                    }
                    self.apply_rope(
                        self.ik_buf.as_device_ptr(),
                        comp_pos_dev,
                        n_out,
                        1,
                        DSV41_IDX_DIM,
                        DSV41_IDX_DIM - self.cfg.n_rot,
                        true,
                        1.0,
                    )?;
                    self.apply_rope(
                        self.comp_latent.as_device_ptr(),
                        comp_pos_dev,
                        n_out,
                        1,
                        DSV41_HEAD_DIM,
                        n_nope,
                        true,
                        1.0,
                    )?;

                    let mut comp_p = self.comp_latent.as_device_ptr();
                    let mut ik_p = self.ik_buf.as_device_ptr();
                    let mut cc_p = self.kv_slot(kv_slot_idx).comp_caches[kv_slot].as_device_ptr();
                    let mut first_row = start_blocks as i32;
                    let mut n_blk_i = n_out as i32;
                    let mut hd_i = DSV41_HEAD_DIM as i32;
                    let mut id_i = DSV41_IDX_DIM as i32;
                    let mut st_i = DSV41_COMP_STRIDE as i32;
                    // SAFETY: device pointers and strides match k_pack_comp_cache_f16 kernel ABI.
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
                        self.matmul(iq_w, qr_ptr, self.iq_buf.as_device_ptr(), sub_m, false)?;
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
                        if use_q8 {
                            self.matmul_q8_1(iw_w, cur_q8_ptr, cur_ptr, self.iw_buf.as_device_ptr(), sub_m)?;
                        } else {
                            self.matmul(iw_w, cur_ptr, self.iw_buf.as_device_ptr(), sub_m, false)?;
                        }
                        {
                            let mut ptr = self.iw_buf.as_device_ptr();
                            let mut s = 1.0f32 / ((self.cfg.indexer_head_count * DSV41_IDX_DIM) as f32).sqrt();
                            let mut n_i = (sub_m * self.cfg.indexer_head_count) as i32;
                            // SAFETY: iw_buf holds at least sub_m * indexer_head_count f32 elements.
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
                            let mut cc_p = self.kv_slot(kv_slot_idx).comp_caches[kv_slot].as_device_ptr();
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
                        let bmax_row_bytes = n_blk_max.max(1) * 4;
                        assert!(bmax_row_bytes <= FP16_STAGE_BYTES);
                        let max_batch = (FP16_STAGE_BYTES / bmax_row_bytes).max(1);
                        let mut bmax_p = self.w_f16_stage.as_device_ptr();
                        let mut mc_i = max_n_comp as i32;
                        let mut bs_i = self.cfg.cand_block_size as i32;
                        let mut tkb_i = self.cfg.cand_topk_blocks as i32;
                        let mut nco_i = n_cand_out as i32;
                        let mut t0 = 0usize;
                        while t0 < sub_m {
                            let bm = (sub_m - t0).min(max_batch);
                            let mut sc_p = self.idx_scores.as_device_ptr() + (t0 * max_n_comp * 4) as u64;
                            let mut nv_p = n_vis_dev + (t0 * 4) as u64;
                            let mut cb_out = cand_sub_ptr + (t0 * n_cand_out * 4) as u64;
                            let mut nt_i = bm as i32;
                            // SAFETY: bmax_p aliases w_f16_stage (unused here) with >= bm * n_blk_max f32 elements.
                            unsafe {
                                self.kernels.cand_pool_topk.launch(
                                    (bm as u32, 1, 1),
                                    (256, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut [
                                        &mut sc_p as *mut _ as *mut c_void,
                                        &mut nv_p as *mut _ as *mut c_void,
                                        &mut bmax_p as *mut _ as *mut c_void,
                                        &mut cb_out as *mut _ as *mut c_void,
                                        &mut nt_i as *mut _ as *mut c_void,
                                        &mut mc_i as *mut _ as *mut c_void,
                                        &mut bs_i as *mut _ as *mut c_void,
                                        &mut tkb_i as *mut _ as *mut c_void,
                                        &mut nco_i as *mut _ as *mut c_void,
                                    ],
                                )?;
                            }
                            t0 += bm;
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

                active_comp_cache = self.kv_slot(kv_slot_idx).comp_caches[kv_slot].as_device_ptr();
                active_topk = topk_sub_ptr;
                active_n_vis = n_vis_dev;
                k_sel_layer = max_n_comp.min(self.cfg.indexer_top_k);
            }
        }
        Ok((active_comp_cache, active_topk, active_n_vis, k_sel_layer))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_layer_attn_prefill_tc(
        &self,
        il: usize,
        kv_slot_idx: usize,
        sub0: usize,
        local_off: usize,
        sub_m: usize,
        sub_pos: usize,
        active_comp_cache: u64,
        active_topk: u64,
        active_n_vis: u64,
        k_sel_layer: usize,
        kq_scale: f32,
    ) -> Result<(), String> {
        self.run_layer_attn_prefill_tc_impl(
            il,
            kv_slot_idx,
            sub0,
            local_off,
            sub_m,
            sub_pos,
            active_comp_cache,
            active_topk,
            active_n_vis,
            k_sel_layer,
            kq_scale,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_layer_attn_prefill_tc_impl(
        &self,
        il: usize,
        kv_slot_idx: usize,
        sub0: usize,
        local_off: usize,
        sub_m: usize,
        sub_pos: usize,
        active_comp_cache: u64,
        active_topk: u64,
        active_n_vis: u64,
        k_sel_layer: usize,
        kq_scale: f32,
        q_f16_base: Option<u64>,
    ) -> Result<(), String> {
        const ATTN_TC_B: usize = 64;
        let nh = self.cfg.n_head;
        let hd = DSV41_HEAD_DIM;
        let swa = self.cfg.sliding_window;
        let kv_ref = self.kv_slot(kv_slot_idx);
        let rrs = kv_ref.raw_ring_size;
        let has_comp_i: i32 = if active_comp_cache != 0 && active_topk != 0 && active_n_vis != 0 { 1 } else { 0 };
        let mut b0 = 0usize;
        while b0 < sub_m {
            let b_cnt = (sub_m - b0).min(ATTN_TC_B);
            let q_f16_p = if let Some(qf_base) = q_f16_base {
                qf_base + (b0 * nh * hd * 2) as u64
            } else {
                let dst_p = self.x_f16_stage.as_device_ptr();
                let q_src_p = self.q.as_device_ptr() + ((local_off + b0) * nh * hd * 4) as u64;
                self.f32_to_f16(q_src_p, dst_p, b_cnt * nh * hd)?;
                dst_p
            };
            let out_dst_p = self.attn_out.as_device_ptr() + ((local_off + b0) * nh * hd * 4) as u64;
            let pos_b_p = self.dev_pos.as_device_ptr() + ((sub0 + b0) * 4) as u64;

            let span_start = (sub_pos + b0).saturating_sub(swa.saturating_sub(1));
            let span_end = sub_pos + b0 + b_cnt;
            let span_len = span_end - span_start;
            let span_stride_k = ((span_len + 7) & !7).max(8);
            let swa_kv_bytes = align256(span_stride_k * hd * 2);
            let swa_s_bytes = align256(b_cnt * nh * span_stride_k * 4);
            let swa_p_bytes = align256(b_cnt * nh * span_stride_k * 2);
            let use_shared_swa = has_comp_i == 0
                && b_cnt >= 2
                && (hd & 7) == 0
                && swa_kv_bytes + swa_s_bytes + swa_p_bytes <= FP16_STAGE_BYTES;

            if use_shared_swa {
                let kv_f16_p = self.w_f16_stage.as_device_ptr();
                let s_f32_p = kv_f16_p + swa_kv_bytes as u64;
                let p_f16_p = s_f32_p + swa_s_bytes as u64;
                {
                    let mut ring_p = kv_ref.raw_rings[il].as_device_ptr();
                    let mut kv_p = kv_f16_p;
                    let mut ss_i = span_start as i32;
                    let mut sl_i = span_len as i32;
                    let mut sk_i = span_stride_k as i32;
                    let mut hd_i = hd as i32;
                    let mut rrs_i = rrs as i32;
                    // SAFETY: raw_rings and w_f16_stage bounds match k_gather_raw_span_f16 ABI.
                    unsafe {
                        self.kernels.gather_raw_span_f16.launch(
                            (span_stride_k as u32, 1, 1),
                            (64, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut ring_p as *mut _ as *mut c_void,
                                &mut kv_p as *mut _ as *mut c_void,
                                &mut ss_i as *mut _ as *mut c_void,
                                &mut sl_i as *mut _ as *mut c_void,
                                &mut sk_i as *mut _ as *mut c_void,
                                &mut hd_i as *mut _ as *mut c_void,
                                &mut rrs_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                }
                self._cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    span_stride_k,
                    b_cnt * nh,
                    hd,
                    kq_scale,
                    kv_f16_p,
                    hd,
                    0,
                    q_f16_p,
                    hd,
                    0,
                    0.0,
                    s_f32_p,
                    CUDA_R_32F,
                    span_stride_k,
                    0,
                    1,
                    &self.stream,
                )?;
                {
                    let mut sp = s_f32_p;
                    let mut sinks_p = self.weight_bufs[self.layers[il].attn_sinks.buf_idx].as_device_ptr();
                    let mut pos_p = pos_b_p;
                    let mut pp = p_f16_p;
                    let mut b_i = b_cnt as i32;
                    let mut nh_i = nh as i32;
                    let mut swa_i = swa as i32;
                    let mut ss_i = span_start as i32;
                    let mut sl_i = span_len as i32;
                    let mut sk_i = span_stride_k as i32;
                    // SAFETY: score and prob slices inside w_f16_stage match k_attn_softmax_sinks_swa_f16 ABI.
                    unsafe {
                        self.kernels.attn_softmax_sinks_swa_f16.launch(
                            (nh as u32, b_cnt as u32, 1),
                            (128, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut sp as *mut _ as *mut c_void,
                                &mut sinks_p as *mut _ as *mut c_void,
                                &mut pos_p as *mut _ as *mut c_void,
                                &mut pp as *mut _ as *mut c_void,
                                &mut b_i as *mut _ as *mut c_void,
                                &mut nh_i as *mut _ as *mut c_void,
                                &mut swa_i as *mut _ as *mut c_void,
                                &mut ss_i as *mut _ as *mut c_void,
                                &mut sl_i as *mut _ as *mut c_void,
                                &mut sk_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                }
                self._cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_N,
                    CUBLAS_OP_N,
                    hd,
                    b_cnt * nh,
                    span_stride_k,
                    1.0,
                    kv_f16_p,
                    hd,
                    0,
                    p_f16_p,
                    span_stride_k,
                    0,
                    0.0,
                    out_dst_p,
                    CUDA_R_32F,
                    hd,
                    0,
                    1,
                    &self.stream,
                )?;
                b0 += b_cnt;
                continue;
            }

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

            let tk_b_p = if has_comp_i != 0 { active_topk + (b0 * k_sel_layer * 4) as u64 } else { 0 };
            let nv_b_p = if has_comp_i != 0 { active_n_vis + (b0 * 4) as u64 } else { 0 };

            {
                let mut ring_p = kv_ref.raw_rings[il].as_device_ptr();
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
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_layer_attn_f16_fallback(
        &self,
        il: usize,
        kv_slot_idx: usize,
        sub0: usize,
        local_off: usize,
        sub_m: usize,
        sub_pos: usize,
        active_comp_cache: u64,
        active_topk: u64,
        active_n_vis: u64,
        k_sel_layer: usize,
        kq_scale: f32,
    ) -> Result<(), String> {
        let nh = self.cfg.n_head;
        let hd = DSV41_HEAD_DIM;
        let kv_ref = self.kv_slot(kv_slot_idx);
        let mut q_p = self.q.as_device_ptr() + (local_off * nh * hd * 4) as u64;
        let mut ring_p = kv_ref.raw_rings[il].as_device_ptr();
        let mut cc_p = active_comp_cache;
        let mut tk_p = active_topk;
        let mut nv_p = active_n_vis;
        let mut pos_p = self.dev_pos.as_device_ptr() + (sub0 * 4) as u64;
        let mut sinks_p = self.weight_bufs[self.layers[il].attn_sinks.buf_idx].as_device_ptr();
        let mut out_p = self.attn_out.as_device_ptr() + (local_off * nh * hd * 4) as u64;
        let mut nt_i = sub_m as i32;
        let mut nh_i = nh as i32;
        let mut hd_i = hd as i32;
        let mut swa_i = self.cfg.sliding_window as i32;
        let mut rrs_i = kv_ref.raw_ring_size as i32;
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
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_moe_batched_general(
        &mut self,
        il: usize,
        nt: usize,
        n_cpu: usize,
        cur_len: usize,
        defer_hc_ffn: bool,
        use_dg: bool,
        cap: &mut GraphCaptureState,
        pf_prof: &PrefillProfileState,
    ) -> Result<(), String> {
        let expert_bytes = (self.moe.layers[il].gate_mat_bytes
            + self.moe.layers[il].up_mat_bytes
            + self.moe.layers[il].down_mat_bytes) as u64;
        let run_cpu_bg = n_cpu > 0 && !self.pcie_misses.is_empty();
        let r4_before = self.moe.r4_stats_snapshot();
        let t_cpu = Instant::now();
        if run_cpu_bg {
            let cur_sl = unsafe { pin_slice::<f32>(&self.pin_cur, cur_len) };
            let moe_out_sl = unsafe {
                core::slice::from_raw_parts_mut(self.pin_moe_out.as_mut_ptr() as *mut f32, cur_len)
            };
            unsafe {
                self.moe.eval_cpu_jobs_bg(il, cur_sl, nt, &self.cpu_misses[..n_cpu], self.cfg.swiglu_clamp_exp[il], moe_out_sl, self.pool);
            }
        }

        let total_gpu_toks: usize = self.gpu_hits.iter().map(|&(_, eid)| self.exp_pairs[eid].len()).sum::<usize>()
            + self.pcie_misses.iter().map(|&eid| self.exp_pairs[eid].len()).sum::<usize>();

        let t_gpu_loop = Instant::now();
        let pcie_us_before = self.phase_telemetry.pcie_dma_us;
        self.phase_telemetry.vram_bytes_moved = self
            .phase_telemetry
            .vram_bytes_moved
            .saturating_add((self.gpu_hits.len() as u64).saturating_mul(expert_bytes));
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
                self.phase_telemetry.pcie_bytes_moved = self
                    .phase_telemetry
                    .pcie_bytes_moved
                    .saturating_add((total_gpu_toks * 8) as u64);
            }

            const PCIE_PREFETCH_DEPTH: usize = 3;
            let clamp = self.cfg.swiglu_clamp_exp[il];
            if pcie_spans.is_empty() {
                for &(loc, sp_off, m_exp) in &gpu_spans {
                    let idxs_p = self.dev_row_idxs.as_device_ptr() + (sp_off * 4) as u64;
                    let wts_p = self.dev_row_weights.as_device_ptr() + (sp_off * 4) as u64;
                    self.launch_iq_expert_m(loc, m_exp, idxs_p, wts_p, clamp, self.opt_gpu_soa)?;
                }
            } else {
                let initial_gpu = gpu_spans.len().min(4);
                for &(loc, sp_off, m_exp) in &gpu_spans[..initial_gpu] {
                    let idxs_p = self.dev_row_idxs.as_device_ptr() + (sp_off * 4) as u64;
                    let wts_p = self.dev_row_weights.as_device_ptr() + (sp_off * 4) as u64;
                    self.launch_iq_expert_m(loc, m_exp, idxs_p, wts_p, clamp, self.opt_gpu_soa)?;
                }

                let mut staged_locs: [Option<(VramExpertLoc, bool)>; 4] = [None; 4];
                let pre_stage = pcie_spans.len().min(PCIE_PREFETCH_DEPTH);
                for pi in 0..pre_stage {
                    let want_soa = self.opt_gpu_soa && pcie_spans[pi].2 <= 16;
                    let loc = self.stage_pcie_expert(pi, il, pcie_spans[pi].0, want_soa)?;
                    staged_locs[pi] = Some((loc, want_soa));
                }
                let rem_gpu = gpu_spans.len() - initial_gpu;
                let n_pcie = pcie_spans.len();
                let mut gpu_cursor = 0usize;
                for step in 0..n_pcie {
                    while gpu_cursor * n_pcie < (step + 1) * rem_gpu {
                        let (loc, sp_off, m_exp) = gpu_spans[initial_gpu + gpu_cursor];
                        let idxs_p = self.dev_row_idxs.as_device_ptr() + (sp_off * 4) as u64;
                        let wts_p = self.dev_row_weights.as_device_ptr() + (sp_off * 4) as u64;
                        self.launch_iq_expert_m(loc, m_exp, idxs_p, wts_p, clamp, self.opt_gpu_soa)?;
                        gpu_cursor += 1;
                    }
                    let buf = step & 3;
                    self.stream.wait_event(&self.ev_pcie_ready[buf])?;
                    let (_, sp_off, m_exp) = pcie_spans[step];
                    let idxs_p = self.dev_row_idxs.as_device_ptr() + (sp_off * 4) as u64;
                    let wts_p = self.dev_row_weights.as_device_ptr() + (sp_off * 4) as u64;
                    if let Some((loc, is_soa)) = staged_locs[buf] {
                        self.launch_iq_expert_m(loc, m_exp, idxs_p, wts_p, clamp, is_soa)?;
                    }
                    self.ev_pcie_done[buf].record(&self.stream)?;
                    if step + PCIE_PREFETCH_DEPTH < n_pcie {
                        let nb = (step + PCIE_PREFETCH_DEPTH) & 3;
                        let next_idx = step + PCIE_PREFETCH_DEPTH;
                        let want_soa = self.opt_gpu_soa && pcie_spans[next_idx].2 <= 16;
                        let loc = self.stage_pcie_expert(nb, il, pcie_spans[next_idx].0, want_soa)?;
                        staged_locs[nb] = Some((loc, want_soa));
                    }
                }
                debug_assert_eq!(gpu_cursor, rem_gpu);
            }
        }
        let pcie_delta = self.phase_telemetry.pcie_dma_us.saturating_sub(pcie_us_before);
        let gpu_us = (t_gpu_loop.elapsed().as_micros() as u64).saturating_sub(pcie_delta);
        self.phase_telemetry.gpu_trunk_us = self
            .phase_telemetry
            .gpu_trunk_us
            .saturating_add(gpu_us);
        pf_prof.record_tail(1, &self.stream)?;
        if defer_hc_ffn {
            let t_hc = Instant::now();
            self.run_or_capture_hc_ffn(nt, il, use_dg, cap)?;
            self.phase_telemetry.gpu_trunk_us = self
                .phase_telemetry
                .gpu_trunk_us
                .saturating_add(t_hc.elapsed().as_micros() as u64);
        }

        if n_cpu > 0 {
            let cpu_us = if run_cpu_bg {
                self.moe.wait_cpu_jobs_bg(self.pool);
                t_cpu.elapsed().as_micros() as u64
            } else {
                let t_fg = Instant::now();
                // SAFETY: pin_cur and pin_moe_out hold >= cur_len f32s and are disjoint pinned host buffers.
                let cur_sl = unsafe { pin_slice::<f32>(&self.pin_cur, cur_len) };
                // SAFETY: pin_moe_out holds >= cur_len f32s and is uniquely borrowed here.
                let moe_out_sl = unsafe {
                    core::slice::from_raw_parts_mut(
                        self.pin_moe_out.as_mut_ptr() as *mut f32,
                        cur_len,
                    )
                };
                self.moe.eval_cpu_jobs(
                    il,
                    cur_sl,
                    nt,
                    &self.cpu_misses[..n_cpu],
                    self.cfg.swiglu_clamp_exp[il],
                    moe_out_sl,
                    self.pool,
                );
                t_fg.elapsed().as_micros() as u64
            };
            if self.profile_phases {
                self.stats.cpu_moe_us += cpu_us;
            }
            self.phase_telemetry.cpu_moe_us = self
                .phase_telemetry
                .cpu_moe_us
                .saturating_add(cpu_us);
            self.record_cpu_moe_tier_telemetry(il, n_cpu, r4_before);
            let t_h2d = Instant::now();
            let moe_out_sl = unsafe { pin_slice::<f32>(&self.pin_moe_out, cur_len) };
            self.cur_f32.upload_at_async(0, moe_out_sl, &self.stream)?;
            self.phase_telemetry.pcie_dma_us = self
                .phase_telemetry
                .pcie_dma_us
                .saturating_add(t_h2d.elapsed().as_micros() as u64);
            self.phase_telemetry.pcie_bytes_moved = self
                .phase_telemetry
                .pcie_bytes_moved
                .saturating_add((cur_len * 4) as u64);
            let mut dst = self.dev_moe_out.as_device_ptr();
            let mut src = self.cur_f32.as_device_ptr();
            let mut n_i = cur_len as i32;
            unsafe {
                self.kernels.add_inplace.launch((div_ceil(cur_len, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [&mut dst as *mut _ as *mut c_void, &mut src as *mut _ as *mut c_void, &mut n_i as *mut _ as *mut c_void])?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_mixes_hoisted(
        &self,
        inp_base: u64,
        fn_f16_ptr: u64,
        scale_w: DevWeight,
        base_w: DevWeight,
        pre_out: u64,
        post_out: u64,
        comb_out: u64,
        nt: usize,
    ) -> Result<(), String> {
        let hc = self.cfg.hc_mult;
        let hc_dim = hc * self.cfg.n_embd;
        let mut s0 = 0usize;
        while s0 < nt {
            let sm = (nt - s0).min(ATTN_SUBCHUNK);
            let inp_s = inp_base + (s0 * hc_dim * 4) as u64;
            self.rms_norm(inp_s, 0, self.hc_flat.as_device_ptr(), sm, hc_dim)?;
            self.f32_to_f16(
                self.hc_flat.as_device_ptr(),
                self.x_f16_stage.as_device_ptr(),
                sm * hc_dim,
            )?;
            self._cublas.gemm_f16_tn_f32(
                fn_f16_ptr,
                self.x_f16_stage.as_device_ptr(),
                self.hc_mixes.as_device_ptr(),
                sm,
                24,
                hc_dim,
                &self.stream,
            )?;
            let mut mixes = self.hc_mixes.as_device_ptr();
            let mut scale = self.weight_bufs[scale_w.buf_idx].as_device_ptr();
            let mut base = self.weight_bufs[base_w.buf_idx].as_device_ptr();
            let mut pre = pre_out + (s0 * hc * 4) as u64;
            let mut post = post_out + (s0 * hc * 4) as u64;
            let mut comb = comb_out + (s0 * hc * hc * 4) as u64;
            let mut nt_i = sm as i32;
            let mut iters = self.cfg.hc_sinkhorn_iters as i32;
            let mut eps = self.cfg.hc_eps;
            // SAFETY: device pointers and shapes match k_hc_mix_sinkhorn kernel ABI.
            unsafe {
                self.kernels.hc_mix_sinkhorn.launch(
                    (div_ceil(sm, 64), 1, 1),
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
                )?;
            }
            s0 += sm;
        }
        Ok(())
    }

    pub(super) fn can_hoist_prefill_layer(&self, il: usize, nt: usize) -> bool {
        if nt <= ATTN_SUBCHUNK || self.cfg.hc_mult != 4 || (self.cfg.n_embd & 3) != 0 {
            return false;
        }
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let nh = self.cfg.n_head;
        let hd = DSV41_HEAD_DIM;
        let n_lora_q = self.cfg.n_lora_q;
        let n_ih = self.cfg.indexer_head_count;
        let idx_dim = DSV41_IDX_DIM;
        let ng = self.cfg.o_group_count;
        let out_g = self.cfg.o_lora_rank;
        let in_g = nh * hd / ng;
        let ff_exp = self.cfg.n_ff_exp;
        let n_exp = self.cfg.n_expert;
        let hc_dim = hc * d;
        let lyr = &self.layers[il];

        if lyr.hc_attn_fn.n_out != 24
            || lyr.hc_attn_fn.k_in != hc_dim
            || lyr.hc_ffn_fn.n_out != 24
            || lyr.hc_ffn_fn.k_in != hc_dim
            || lyr.wo_a.ty != GgmlType::Q5_K
        {
            return false;
        }
        if ATTN_SUBCHUNK * hc_dim * 2 > self.x_f16_stage.bytes()
            || nt * hc * 4 > self.attn_pre.bytes()
            || nt * hc * 4 > self.attn_post.bytes()
            || nt * hc * hc * 4 > self.attn_comb.bytes()
            || align256(lyr.hc_attn_fn.n_out * lyr.hc_attn_fn.k_in * 2) > FP16_STAGE_BYTES
        {
            return false;
        }

        let stage1_w_bytes = align256(n_lora_q * d * 2)
            + align256(hd * d * 2)
            + 2 * align256(hd * d * 2)
            + align256(n_ih * d * 2);
        if stage1_w_bytes > FP16_STAGE_BYTES {
            return false;
        }

        let stage1_moe_bytes = align256(nt * n_lora_q * 4)
            + align256(nt * hd * 4)
            + align256(nt * n_ih * 4)
            + 3 * align256(nt * hd * 4)
            + align256(nt * idx_dim * 4);
        if stage1_moe_bytes > self.dev_moe_out.bytes() {
            return false;
        }

        let ratio = self.cfg.compress_ratios[il] as usize;
        if ratio != 0 && self.cfg.topk_src[il] as usize == il {
            let iq_w = match lyr.indexer_attn_q_b {
                Some(w) => w,
                None => return false,
            };
            if align256(iq_w.n_out * iq_w.k_in * 2) > FP16_STAGE_BYTES
                || nt * n_lora_q * 2 > self.x_f16_stage.bytes()
                || nt * n_ih * idx_dim * 4 > self.cur_f32.bytes()
            {
                return false;
            }
        }

        let f16_sub_bytes = ATTN_SUBCHUNK * nh * hd * 2;
        if (f16_sub_bytes & 255) != 0
            || align256(lyr.wq_b.n_out * lyr.wq_b.k_in * 2) > FP16_STAGE_BYTES
            || align256(ng * out_g * in_g * 2) > FP16_STAGE_BYTES
            || self.q.bytes() < 2 * f16_sub_bytes
            || self.attn_out.bytes() < (2 * ATTN_SUBCHUNK * ng * out_g * 4).max(ATTN_SUBCHUNK * nh * hd * 4)
            || nt * ng * out_g * 2 > self.cur_f32.bytes()
            || 4 * ATTN_SUBCHUNK * n_lora_q * 2 > self.x_f16_stage.bytes()
        {
            return false;
        }

        let stage3_w_bytes = align256(lyr.hc_ffn_fn.n_out * lyr.hc_ffn_fn.k_in * 2)
            + align256(n_exp * d * 2)
            + 3 * align256(ff_exp * d * 2);
        if align256(lyr.wo_b.n_out * lyr.wo_b.k_in * 2) > FP16_STAGE_BYTES
            || stage3_w_bytes > FP16_STAGE_BYTES
            || nt * hd * 2 > self.x_f16_stage.bytes()
            || self.x_f16_stage.bytes() < d * 2
            || self.x_f16_stage.bytes() < ff_exp * 2
            || self.q.bytes() < ff_exp * 4
            || self.attn_out.bytes() < ff_exp * 4
            || self.oa.bytes() < n_exp * 4
        {
            return false;
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_hoisted_prefill_layer(
        &mut self,
        il: usize,
        kv_slot_idx: usize,
        nt: usize,
        history: &[i32],
        start_pos: usize,
        dspark_active: bool,
        cand_sub_max: &mut [usize],
        pf_prof: &mut PrefillProfileState,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let nh = self.cfg.n_head;
        let hd = DSV41_HEAD_DIM;
        let n_lora_q = self.cfg.n_lora_q;
        let n_ih = self.cfg.indexer_head_count;
        let idx_dim = DSV41_IDX_DIM;
        let ng = self.cfg.o_group_count;
        let out_g = self.cfg.o_lora_rank;
        let in_g = nh * hd / ng;
        let ff_exp = self.cfg.n_ff_exp;
        let n_exp = self.cfg.n_expert;
        let n_nope = hd - self.cfg.n_rot;
        let kq_scale = 1.0f32 / (hd as f32).sqrt();
        let ratio = self.cfg.compress_ratios[il] as usize;
        let comp_rope = ratio != 0;
        let has_kv_src = ratio != 0 && self.cfg.kv_src[il] as usize == il;
        let has_topk_src = ratio != 0 && self.cfg.topk_src[il] as usize == il;
        let pick_blk = has_topk_src && self.cfg.cand_src == il as i32;
        let total_comp_end = if ratio != 0 { (start_pos + nt) / ratio } else { 0 };
        let total_blk_end = if ratio != 0 {
            (total_comp_end + self.cfg.cand_block_size - 1) / self.cfg.cand_block_size
        } else {
            0
        };
        let need_idx = has_topk_src
            && total_comp_end > 0
            && !(self.opt_trunk
                && total_comp_end <= self.cfg.indexer_top_k
                && (!pick_blk || total_blk_end <= self.cfg.cand_topk_blocks));

        if let Some(ei) = self.cfg.engram_index(il) {
            if let (Some(ekv), Some(egate)) = (self.layers[il].engram_kv, self.layers[il].engram_gate) {
                let te = Instant::now();
                let n_cols = self.cfg.ple_n_heads;
                let h_dim = self.cfg.ple_head_dim;
                let hoist_ekv = align256(ekv.n_out * ekv.k_in * 2) <= FP16_STAGE_BYTES
                    && ATTN_SUBCHUNK * ekv.k_in * 2 <= self.x_f16_stage.bytes();
                if hoist_ekv {
                    self.dequant_weight_f16(ekv, self.w_f16_stage.as_device_ptr())?;
                }
                let mut sub0 = 0usize;
                while sub0 < nt {
                    let sub_m = (nt - sub0).min(ATTN_SUBCHUNK);
                    let sub_pos = start_pos + sub0;
                    engram_hash_sequence(
                        &self.cfg,
                        ei,
                        &history[..sub_pos + sub_m],
                        sub_pos,
                        &mut self.host_engram_ids[..sub_m * n_cols],
                    );
                    // SAFETY: pin_engram_rows[ei] holds max_chunk * n_cols * h_dim f32 values; subchunks are disjoint.
                    let eng_out = unsafe {
                        core::slice::from_raw_parts_mut(
                            (self.pin_engram_rows[ei].as_mut_ptr() as *mut f32)
                                .add(sub0 * n_cols * h_dim),
                            sub_m * n_cols * h_dim,
                        )
                    };
                    if let Some(engram_tbl) = self.model.tensor_bytes("per_layer_token_embd.weight") {
                        gather_engram_rows_f32(
                            engram_tbl,
                            h_dim,
                            &self.host_engram_ids[..sub_m * n_cols],
                            eng_out,
                        );
                    } else if let Some((file, base_off, _)) =
                        self.model.tensor_file_loc("per_layer_token_embd.weight")
                    {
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
                    self.record_engram_dax_bytes(sub_m * n_cols, h_dim);
                    self.phase_telemetry.pcie_bytes_moved = self
                        .phase_telemetry
                        .pcie_bytes_moved
                        .saturating_add((sub_m * n_cols * h_dim * 4) as u64);
                    if hoist_ekv {
                        self.f32_to_f16(
                            self.engram_rows_dev[ei].as_device_ptr(),
                            self.x_f16_stage.as_device_ptr(),
                            sub_m * ekv.k_in,
                        )?;
                        self._cublas.gemm_f16_tn_f32(
                            self.w_f16_stage.as_device_ptr(),
                            self.x_f16_stage.as_device_ptr(),
                            self.engram_kv_proj.as_device_ptr(),
                            sub_m,
                            ekv.n_out,
                            ekv.k_in,
                            &self.stream,
                        )?;
                        let mut x = self.inp_buf.as_device_ptr() + (sub0 * hc * d * 4) as u64;
                        let mut kvp = self.engram_kv_proj.as_device_ptr();
                        let mut eg = self.weight_bufs[egate.buf_idx].as_device_ptr();
                        let mut nt_i = sub_m as i32;
                        let mut hc_i = hc as i32;
                        let mut d_i = d as i32;
                        let mut eps = self.cfg.rms_eps;
                        // SAFETY: device pointers and dimensions match k_engram_apply ABI.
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
                            )?;
                        }
                    } else {
                        self.launch_engram_gpu(il, ei, sub0, sub_m)?;
                    }
                    sub0 += sub_m;
                }
                let eng_us = te.elapsed().as_micros() as u64;
                if self.profile_phases {
                    self.stats.engram_us += eng_us;
                }
                self.phase_telemetry.engram_us = self.phase_telemetry.engram_us.saturating_add(eng_us);
            }
        }

        let sp_pre1 = pf_prof.begin_span(0, &self.ctx, &self.stream)?;
        let t_pre1 = Instant::now();
        if dspark_active && (37..=39).contains(&il) {
            let cap_n = nt.min(DSPARK_CAPTURE_MAX_M);
            let cap_off = nt - cap_n;
            self.launch_pool_mhc_mean(
                self.inp_buf.as_device_ptr() + (cap_off * hc * d * 4) as u64,
                self.dspark_main_hidden.as_ref().unwrap().as_device_ptr(),
                cap_n,
                il - 37,
            )?;
        }

        let lyr = &self.layers[il];
        let hc_attn_fn = lyr.hc_attn_fn;
        let hc_attn_scale = lyr.hc_attn_scale;
        let hc_attn_base = lyr.hc_attn_base;
        let attn_norm_ptr = self.weight_bufs[lyr.attn_norm.buf_idx].as_device_ptr();
        let wq_a = lyr.wq_a;
        let wq_b = lyr.wq_b;
        let wkv = lyr.wkv;
        let attn_q_a_norm_ptr = self.weight_bufs[lyr.attn_q_a_norm.buf_idx].as_device_ptr();
        let attn_kv_a_norm_ptr = self.weight_bufs[lyr.attn_kv_a_norm.buf_idx].as_device_ptr();
        let wo_a = lyr.wo_a;
        let wo_b = lyr.wo_b;
        let hc_ffn_fn = lyr.hc_ffn_fn;
        let hc_ffn_scale = lyr.hc_ffn_scale;
        let hc_ffn_base = lyr.hc_ffn_base;
        let ffn_norm_ptr = self.weight_bufs[lyr.ffn_norm.buf_idx].as_device_ptr();
        let ffn_gate_inp = lyr.ffn_gate_inp;
        let exp_probs_b_ptr = self.weight_bufs[lyr.exp_probs_b.buf_idx].as_device_ptr();
        let wg_sh = lyr.ffn_gate_shexp;
        let wu_sh = lyr.ffn_up_shexp;
        let wd_sh = lyr.ffn_down_shexp;
        let comp_wkv = lyr.attn_comp_wkv;
        let comp_wgate = lyr.attn_comp_wgate;
        let comp_norm = lyr.attn_comp_norm;
        let ik_w_opt = lyr.indexer_attn_k;
        let ik_n_opt = lyr.indexer_k_norm;
        let iq_w_opt = lyr.indexer_attn_q_b;
        let iw_w_opt = lyr.indexer_proj;

        let qr_all_p = self.dev_moe_out.as_device_ptr();
        let kv_cur_all_p = qr_all_p + align256(nt * n_lora_q * 4) as u64;
        let iw_all_p = kv_cur_all_p + align256(nt * hd * 4) as u64;
        let comp_kv_all_p = iw_all_p + align256(nt * n_ih * 4) as u64;
        let comp_score_all_p = comp_kv_all_p + align256(nt * hd * 4) as u64;
        let comp_latent_all_p = comp_score_all_p + align256(nt * hd * 4) as u64;
        let ik_all_p = comp_latent_all_p + align256(nt * hd * 4) as u64;

        self.dequant_weight_f16(hc_attn_fn, self.w_f16_stage.as_device_ptr())?;
        self.hc_mixes_hoisted(
            self.inp_buf.as_device_ptr(),
            self.w_f16_stage.as_device_ptr(),
            hc_attn_scale,
            hc_attn_base,
            self.attn_pre.as_device_ptr(),
            self.attn_post.as_device_ptr(),
            self.attn_comb.as_device_ptr(),
            nt,
        )?;
        if il == 0 {
            self.hc_take0(self.inp_buf.as_device_ptr(), self.cur_f32.as_device_ptr(), nt)?;
        } else {
            self.hc_pre(
                self.inp_buf.as_device_ptr(),
                self.pre_prev.as_device_ptr(),
                self.cur_f32.as_device_ptr(),
                nt,
            )?;
        }
        self.rms_norm(
            self.cur_f32.as_device_ptr(),
            attn_norm_ptr,
            self.cur_f32.as_device_ptr(),
            nt,
            d,
        )?;

        let wq_a_f16 = self.w_f16_stage.as_device_ptr();
        let wkv_f16 = wq_a_f16 + align256(n_lora_q * d * 2) as u64;
        let comp_wkv_f16 = wkv_f16 + align256(hd * d * 2) as u64;
        let comp_wgate_f16 = comp_wkv_f16 + align256(hd * d * 2) as u64;
        let iw_f16 = comp_wgate_f16 + align256(hd * d * 2) as u64;

        self.dequant_weight_f16(wq_a, wq_a_f16)?;
        self.dequant_weight_f16(wkv, wkv_f16)?;
        if has_kv_src {
            self.dequant_weight_f16(comp_wkv.unwrap(), comp_wkv_f16)?;
            if ratio == 2 {
                self.dequant_weight_f16(comp_wgate.unwrap(), comp_wgate_f16)?;
            }
        }
        if need_idx {
            self.dequant_weight_f16(iw_w_opt.unwrap(), iw_f16)?;
        }

        let s1_tile_m = (self.x_f16_stage.bytes() / (d * 2)).min(nt).min(1024).max(1);
        let mut t0 = 0usize;
        while t0 < nt {
            let tm = (nt - t0).min(s1_tile_m);
            let cur_t = self.cur_f32.as_device_ptr() + (t0 * d * 4) as u64;
            let xf_p = self.x_f16_stage.as_device_ptr();
            self.f32_to_f16(cur_t, xf_p, tm * d)?;
            self._cublas.gemm_f16_tn_f32(
                wq_a_f16,
                xf_p,
                qr_all_p + (t0 * n_lora_q * 4) as u64,
                tm,
                n_lora_q,
                d,
                &self.stream,
            )?;
            self._cublas.gemm_f16_tn_f32(
                wkv_f16,
                xf_p,
                kv_cur_all_p + (t0 * hd * 4) as u64,
                tm,
                hd,
                d,
                &self.stream,
            )?;
            if has_kv_src {
                self._cublas.gemm_f16_tn_f32(
                    comp_wkv_f16,
                    xf_p,
                    comp_kv_all_p + (t0 * hd * 4) as u64,
                    tm,
                    hd,
                    d,
                    &self.stream,
                )?;
                if ratio == 2 {
                    self._cublas.gemm_f16_tn_f32(
                        comp_wgate_f16,
                        xf_p,
                        comp_score_all_p + (t0 * hd * 4) as u64,
                        tm,
                        hd,
                        d,
                        &self.stream,
                    )?;
                }
            }
            if need_idx {
                self._cublas.gemm_f16_tn_f32(
                    iw_f16,
                    xf_p,
                    iw_all_p + (t0 * n_ih * 4) as u64,
                    tm,
                    n_ih,
                    d,
                    &self.stream,
                )?;
            }
            t0 += tm;
        }

        self.rms_norm(qr_all_p, attn_q_a_norm_ptr, qr_all_p, nt, n_lora_q)?;
        self.rms_norm(kv_cur_all_p, attn_kv_a_norm_ptr, kv_cur_all_p, nt, hd)?;
        self.apply_rope(
            kv_cur_all_p,
            self.dev_pos.as_device_ptr(),
            nt,
            1,
            hd,
            n_nope,
            comp_rope,
            1.0,
        )?;
        if need_idx {
            let mut ptr = iw_all_p;
            let mut s = 1.0f32 / ((n_ih * idx_dim) as f32).sqrt();
            let mut n_i = (nt * n_ih) as i32;
            // SAFETY: iw_all_p holds nt * n_ih f32 elements inside dev_moe_out.
            unsafe {
                self.kernels.scale_inplace.launch(
                    (div_ceil(nt * n_ih, 256), 1, 1),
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
        let pre1_us = t_pre1.elapsed().as_micros() as u64;
        if self.profile_phases {
            self.stats.trunk_us += pre1_us;
        }
        self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(pre1_us);
        pf_prof.end_span(sp_pre1, &self.stream)?;

        let sp_idx = pf_prof.begin_span(1, &self.ctx, &self.stream)?;
        let t_idx = Instant::now();
        if has_kv_src {
            let kv_slot = Dsv41KvCache::comp_slot_for_src_layer(il).ok_or("bad kv_src")?;
            let cnorm = comp_norm.unwrap();
            let ik_w = ik_w_opt.unwrap();
            let ik_n = ik_n_opt.unwrap();
            let start_blocks = start_pos / ratio;
            let end_blocks = (start_pos + nt) / ratio;
            let n_out = end_blocks - start_blocks;

            if ratio == 2 {
                if n_out > 0 {
                    let kv_ref = self.kv_slot(kv_slot_idx);
                    let mut st_kv = kv_ref.state_kv_r2[kv_slot].as_device_ptr();
                    let mut st_sc = kv_ref.state_score_r2[kv_slot].as_device_ptr();
                    let mut ch_kv = comp_kv_all_p;
                    let mut ch_sc = comp_score_all_p;
                    let mut cnorm_p = self.weight_bufs[cnorm.buf_idx].as_device_ptr();
                    let mut out_l = comp_latent_all_p;
                    let mut sp_i = start_pos as i32;
                    let mut nt_i = nt as i32;
                    let mut hd_i = hd as i32;
                    let mut eps = self.cfg.rms_eps;
                    // SAFETY: device pointers and shapes match k_compress_r2_finish kernel ABI.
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
                if (start_pos + nt) % 2 == 1 {
                    let off = (nt - 1) * hd * 4;
                    let kv_ref = self.kv_slot(kv_slot_idx);
                    kv_ref.state_kv_r2[kv_slot].copy_from_dev_async(
                        0,
                        comp_kv_all_p + off as u64,
                        hd * 4,
                        &self.stream,
                    )?;
                    kv_ref.state_score_r2[kv_slot].copy_from_dev_async(
                        0,
                        comp_score_all_p + off as u64,
                        hd * 4,
                        &self.stream,
                    )?;
                }
            } else if n_out > 0 {
                self.rms_norm(
                    comp_kv_all_p,
                    self.weight_bufs[cnorm.buf_idx].as_device_ptr(),
                    comp_latent_all_p,
                    n_out,
                    hd,
                )?;
            }

            if n_out > 0 {
                self.matmul(ik_w, comp_latent_all_p, ik_all_p, n_out, false)?;
                self.rms_norm(
                    ik_all_p,
                    self.weight_bufs[ik_n.buf_idx].as_device_ptr(),
                    ik_all_p,
                    n_out,
                    idx_dim,
                )?;
                {
                    // SAFETY: pin_comp_pos holds max_chunk i32 values and n_out <= nt <= max_chunk.
                    let cp_sl = unsafe { pin_mut_slice::<i32>(&mut self.pin_comp_pos, n_out) };
                    for (b, slot) in cp_sl.iter_mut().enumerate() {
                        *slot = ((start_blocks + b) * ratio) as i32;
                    }
                    self.dev_comp_pos.upload_at_async(0, cp_sl, &self.stream)?;
                }
                self.apply_rope(
                    ik_all_p,
                    self.dev_comp_pos.as_device_ptr(),
                    n_out,
                    1,
                    idx_dim,
                    idx_dim - self.cfg.n_rot,
                    true,
                    1.0,
                )?;
                self.apply_rope(
                    comp_latent_all_p,
                    self.dev_comp_pos.as_device_ptr(),
                    n_out,
                    1,
                    hd,
                    n_nope,
                    true,
                    1.0,
                )?;
                let mut comp_p = comp_latent_all_p;
                let mut ik_p = ik_all_p;
                let mut cc_p = self.kv_slot(kv_slot_idx).comp_caches[kv_slot].as_device_ptr();
                let mut first_row = start_blocks as i32;
                let mut n_blk_i = n_out as i32;
                let mut hd_i = hd as i32;
                let mut id_i = idx_dim as i32;
                let mut st_i = DSV41_COMP_STRIDE as i32;
                // SAFETY: device pointers and strides match k_pack_comp_cache_f16 ABI.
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

        if has_topk_src && total_comp_end > 0 {
            let kv_src_il = self.cfg.kv_src[il] as usize;
            let kv_slot = Dsv41KvCache::comp_slot_for_src_layer(kv_src_il).ok_or("bad kv_src")?;
            let iq_all_p = self.cur_f32.as_device_ptr();
            if need_idx {
                self.dequant_weight_f16(iq_w_opt.unwrap(), self.w_f16_stage.as_device_ptr())?;
                self.f32_to_f16(qr_all_p, self.x_f16_stage.as_device_ptr(), nt * n_lora_q)?;
                self._cublas.gemm_f16_tn_f32(
                    self.w_f16_stage.as_device_ptr(),
                    self.x_f16_stage.as_device_ptr(),
                    iq_all_p,
                    nt,
                    n_ih * idx_dim,
                    n_lora_q,
                    &self.stream,
                )?;
                self.apply_rope(
                    iq_all_p,
                    self.dev_pos.as_device_ptr(),
                    nt,
                    n_ih,
                    idx_dim,
                    idx_dim - self.cfg.n_rot,
                    true,
                    1.0,
                )?;
            }

            let mut sub0 = 0usize;
            while sub0 < nt {
                let sub_idx = sub0 / ATTN_SUBCHUNK;
                let sub_m = (nt - sub0).min(ATTN_SUBCHUNK);
                let sub_pos = start_pos + sub0;
                let max_n_comp = (sub_pos + sub_m) / ratio;
                if max_n_comp > 0 {
                    let n_vis_dev = if ratio == 2 {
                        self.dev_n_vis_r2.as_device_ptr() + (sub0 * 4) as u64
                    } else {
                        self.dev_n_vis_r1.as_device_ptr() + (sub0 * 4) as u64
                    };
                    let topk_sub_ptr =
                        self.topk_idx.as_device_ptr() + (sub0 * self.cfg.indexer_top_k * 4) as u64;
                    let cand_sub_ptr = self.cand_blocks.as_device_ptr()
                        + (sub0 * self.cfg.cand_topk_blocks * 4) as u64;
                    let n_blk_max =
                        (max_n_comp + self.cfg.cand_block_size - 1) / self.cfg.cand_block_size;
                    let skip_idx_score = self.opt_trunk
                        && max_n_comp <= self.cfg.indexer_top_k
                        && (!pick_blk || n_blk_max <= self.cfg.cand_topk_blocks);

                    if !skip_idx_score {
                        let prev_max = cand_sub_max[sub_idx];
                        let use_blk =
                            self.cfg.cand_src >= 0 && (il as i32) > self.cfg.cand_src && prev_max > 0;
                        let mut cb_ptr: u64 = if use_blk { cand_sub_ptr } else { 0 };
                        let mut n_cb_i: i32 = if use_blk {
                            let n_blk_prev = (prev_max + self.cfg.cand_block_size - 1)
                                / self.cfg.cand_block_size;
                            self.cfg.cand_topk_blocks.min(n_blk_prev) as i32
                        } else {
                            0
                        };
                        let mut cbs_i = self.cfg.cand_block_size as i32;
                        let mut iq_p = iq_all_p + (sub0 * n_ih * idx_dim * 4) as u64;
                        let mut cc_p =
                            self.kv_slot(kv_slot_idx).comp_caches[kv_slot].as_device_ptr();
                        let mut iw_p = iw_all_p + (sub0 * n_ih * 4) as u64;
                        let mut nv_p = n_vis_dev;
                        let mut sc_p = self.idx_scores.as_device_ptr();
                        let mut nt_i = sub_m as i32;
                        let mut mc_i = max_n_comp as i32;
                        let mut nih_i = n_ih as i32;
                        let mut id_i = idx_dim as i32;
                        let mut st_i = DSV41_COMP_STRIDE as i32;
                        let mut hd_i = hd as i32;
                        let total_cand_keys = (n_cb_i as usize) * self.cfg.cand_block_size;
                        if sub_m >= 32 && max_n_comp >= 128 && n_ih <= 32 && idx_dim == 128 {
                            let iq_f16_p = self.x_f16_stage.as_device_ptr();
                            self.f32_to_f16(iq_p, iq_f16_p, sub_m * n_ih * idx_dim)?;
                            let tile_c = (FP16_STAGE_BYTES / (sub_m * n_ih * 4)).min(2048).max(64);
                            let mut dots_p = self.w_f16_stage.as_device_ptr();
                            let mut c0 = 0usize;
                            while c0 < max_n_comp {
                                let tile_n = (max_n_comp - c0).min(tile_c);
                                let ik_tile_p =
                                    cc_p + ((c0 * DSV41_COMP_STRIDE + hd) * 2) as u64;
                                self._cublas.gemm_strided_batched_f16_in(
                                    CUBLAS_OP_T,
                                    CUBLAS_OP_N,
                                    tile_n,
                                    sub_m * n_ih,
                                    idx_dim,
                                    1.0,
                                    ik_tile_p,
                                    DSV41_COMP_STRIDE,
                                    0,
                                    iq_f16_p,
                                    idx_dim,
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
                                // SAFETY: dots_p aliases w_f16_stage with >= sub_m * n_ih * tile_n f32 elements.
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
                            // SAFETY: sc_p holds sub_m * max_n_comp f32 elements; kernel ABI matches.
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
                                if self.opt_trunk && idx_dim == 128 {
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
                            // SAFETY: sc_p holds sub_m * max_n_comp f32 elements; kernel ABI matches.
                            unsafe {
                                if self.opt_trunk && idx_dim == 128 {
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

                    if pick_blk {
                        let n_cand_out = self.cfg.cand_topk_blocks.min(n_blk_max);
                        cand_sub_max[sub_idx] = max_n_comp;
                        let bmax_row_bytes = n_blk_max.max(1) * 4;
                        assert!(bmax_row_bytes <= FP16_STAGE_BYTES);
                        let max_batch = (FP16_STAGE_BYTES / bmax_row_bytes).max(1);
                        let mut bmax_p = self.w_f16_stage.as_device_ptr();
                        let mut mc_i = max_n_comp as i32;
                        let mut bs_i = self.cfg.cand_block_size as i32;
                        let mut tkb_i = self.cfg.cand_topk_blocks as i32;
                        let mut nco_i = n_cand_out as i32;
                        let mut b_t0 = 0usize;
                        while b_t0 < sub_m {
                            let bm = (sub_m - b_t0).min(max_batch);
                            let mut sc_p =
                                self.idx_scores.as_device_ptr() + (b_t0 * max_n_comp * 4) as u64;
                            let mut nv_p = n_vis_dev + (b_t0 * 4) as u64;
                            let mut cb_out = cand_sub_ptr + (b_t0 * n_cand_out * 4) as u64;
                            let mut nt_i = bm as i32;
                            // SAFETY: bmax_p aliases w_f16_stage with >= bm * n_blk_max f32 elements.
                            unsafe {
                                self.kernels.cand_pool_topk.launch(
                                    (bm as u32, 1, 1),
                                    (256, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut [
                                        &mut sc_p as *mut _ as *mut c_void,
                                        &mut nv_p as *mut _ as *mut c_void,
                                        &mut bmax_p as *mut _ as *mut c_void,
                                        &mut cb_out as *mut _ as *mut c_void,
                                        &mut nt_i as *mut _ as *mut c_void,
                                        &mut mc_i as *mut _ as *mut c_void,
                                        &mut bs_i as *mut _ as *mut c_void,
                                        &mut tkb_i as *mut _ as *mut c_void,
                                        &mut nco_i as *mut _ as *mut c_void,
                                    ],
                                )?;
                            }
                            b_t0 += bm;
                        }
                    }

                    let k_sel = max_n_comp.min(self.cfg.indexer_top_k);
                    let mut sc_p = self.idx_scores.as_device_ptr();
                    let mut nv_p = n_vis_dev;
                    let mut tk_out = topk_sub_ptr;
                    let mut nt_i = sub_m as i32;
                    let mut mc_i = max_n_comp as i32;
                    let mut tk_i = k_sel as i32;
                    // SAFETY: idx_scores and topk_idx bounds match k_indexer_topk_sort ABI.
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
                sub0 += sub_m;
            }
        }
        let idx_us = t_idx.elapsed().as_micros() as u64;
        if self.profile_phases {
            self.stats.attn_us += idx_us;
        }
        self.phase_telemetry.kv_attn_us = self.phase_telemetry.kv_attn_us.saturating_add(idx_us);
        pf_prof.end_span(sp_idx, &self.stream)?;

        let f16_sub_bytes = ATTN_SUBCHUNK * nh * hd * 2;
        let mut slot_ptrs = [0u64; 4];
        slot_ptrs[0] = self.q.as_device_ptr();
        slot_ptrs[1] = slot_ptrs[0] + f16_sub_bytes as u64;
        let mut macro_subs = 2usize;
        if self.idx_scores.bytes() >= f16_sub_bytes {
            slot_ptrs[2] = self.idx_scores.as_device_ptr();
            macro_subs = 3;
            if self.idx_scores.bytes() >= 2 * f16_sub_bytes {
                slot_ptrs[3] = slot_ptrs[2] + f16_sub_bytes as u64;
                macro_subs = 4;
            }
        }

        let oa_f16_all_p = self.cur_f32.as_device_ptr();
        let n_subchunks = (nt + ATTN_SUBCHUNK - 1) / ATTN_SUBCHUNK;
        let kv_slot_opt = if ratio != 0 {
            Some(Dsv41KvCache::comp_slot_for_src_layer(self.cfg.kv_src[il] as usize).ok_or("bad kv_src")?)
        } else {
            None
        };
        let raw_ring_ptr = self.kv_slot(kv_slot_idx).raw_rings[il].as_device_ptr();
        let raw_ring_size = self.kv_slot(kv_slot_idx).raw_ring_size;
        let comp_cache_ptr = kv_slot_opt
            .map(|ks| self.kv_slot(kv_slot_idx).comp_caches[ks].as_device_ptr())
            .unwrap_or(0);

        let mut macro_sub0 = 0usize;
        while macro_sub0 < n_subchunks {
            let m_subs = (n_subchunks - macro_sub0).min(macro_subs);
            let macro_tok0 = macro_sub0 * ATTN_SUBCHUNK;
            let macro_toks = (nt - macro_tok0).min(m_subs * ATTN_SUBCHUNK);

            let sp_wqb = pf_prof.begin_span(0, &self.ctx, &self.stream)?;
            let t_wqb = Instant::now();
            self.dequant_weight_f16(wq_b, self.w_f16_stage.as_device_ptr())?;
            self.f32_to_f16(
                qr_all_p + (macro_tok0 * n_lora_q * 4) as u64,
                self.x_f16_stage.as_device_ptr(),
                macro_toks * n_lora_q,
            )?;
            for s in 0..m_subs {
                let sub0 = (macro_sub0 + s) * ATTN_SUBCHUNK;
                let sub_m = (nt - sub0).min(ATTN_SUBCHUNK);
                let qr_f16_s =
                    self.x_f16_stage.as_device_ptr() + (s * ATTN_SUBCHUNK * n_lora_q * 2) as u64;
                self._cublas.gemm_f16_tn_f32(
                    self.w_f16_stage.as_device_ptr(),
                    qr_f16_s,
                    self.attn_out.as_device_ptr(),
                    sub_m,
                    nh * hd,
                    n_lora_q,
                    &self.stream,
                )?;
                self.apply_rope_to_f16(
                    self.attn_out.as_device_ptr(),
                    slot_ptrs[s],
                    self.dev_pos.as_device_ptr() + (sub0 * 4) as u64,
                    sub_m,
                    nh,
                    hd,
                    n_nope,
                    comp_rope,
                    1.0,
                )?;
            }
            let wqb_us = t_wqb.elapsed().as_micros() as u64;
            if self.profile_phases {
                self.stats.trunk_us += wqb_us;
            }
            self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(wqb_us);
            pf_prof.end_span(sp_wqb, &self.stream)?;

            for s in 0..m_subs {
                let sub0 = (macro_sub0 + s) * ATTN_SUBCHUNK;
                let sub_m = (nt - sub0).min(ATTN_SUBCHUNK);
                let sub_pos = start_pos + sub0;

                let sp_at = pf_prof.begin_span(2, &self.ctx, &self.stream)?;
                let t_at = Instant::now();
                {
                    let mut kv_p = kv_cur_all_p + (sub0 * hd * 4) as u64;
                    let mut ring_p = raw_ring_ptr;
                    let mut pos_p = self.dev_pos.as_device_ptr() + (sub0 * 4) as u64;
                    let mut nt_i = sub_m as i32;
                    let mut hd_i = hd as i32;
                    let mut rs_i = raw_ring_size as i32;
                    // SAFETY: kv_cur_all_p and raw_rings bounds match k_kv_write_raw_f16 ABI.
                    unsafe {
                        self.kernels.kv_write_raw_f16.launch(
                            (div_ceil(sub_m * hd, 256), 1, 1),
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
                        )?;
                    }
                }
                let max_n_comp = if ratio != 0 { (sub_pos + sub_m) / ratio } else { 0 };
                let (active_cc, active_tk, active_nv, k_sel_layer) = if max_n_comp > 0 {
                    let nv_dev = if ratio == 2 {
                        self.dev_n_vis_r2.as_device_ptr() + (sub0 * 4) as u64
                    } else {
                        self.dev_n_vis_r1.as_device_ptr() + (sub0 * 4) as u64
                    };
                    (
                        comp_cache_ptr,
                        self.topk_idx.as_device_ptr() + (sub0 * self.cfg.indexer_top_k * 4) as u64,
                        nv_dev,
                        max_n_comp.min(self.cfg.indexer_top_k),
                    )
                } else {
                    (0u64, 0u64, 0u64, 0usize)
                };

                self.run_layer_attn_prefill_tc_impl(
                    il,
                    kv_slot_idx,
                    sub0,
                    0,
                    sub_m,
                    sub_pos,
                    active_cc,
                    active_tk,
                    active_nv,
                    k_sel_layer,
                    kq_scale,
                    Some(slot_ptrs[s]),
                )?;
                let raw_kv_rows = (sub_pos + sub_m).min(self.cfg.sliding_window) as u64;
                let kv_read_bytes = raw_kv_rows
                    .saturating_mul((hd * 2) as u64)
                    .saturating_add((k_sel_layer as u64).saturating_mul((DSV41_COMP_STRIDE * 2) as u64));
                self.phase_telemetry.vram_bytes_moved = self
                    .phase_telemetry
                    .vram_bytes_moved
                    .saturating_add(kv_read_bytes);
                let at_us = t_at.elapsed().as_micros() as u64;
                if self.profile_phases {
                    self.stats.attn_us += at_us;
                }
                self.phase_telemetry.kv_attn_us = self.phase_telemetry.kv_attn_us.saturating_add(at_us);
                pf_prof.end_span(sp_at, &self.stream)?;

                let sp_ir = pf_prof.begin_span(3, &self.ctx, &self.stream)?;
                let t_ir = Instant::now();
                self.apply_rope_to_f16(
                    self.attn_out.as_device_ptr(),
                    slot_ptrs[s],
                    self.dev_pos.as_device_ptr() + (sub0 * 4) as u64,
                    sub_m,
                    nh,
                    hd,
                    n_nope,
                    comp_rope,
                    -1.0,
                )?;
                let ir_us = t_ir.elapsed().as_micros() as u64;
                if self.profile_phases {
                    self.stats.trunk_us += ir_us;
                }
                self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(ir_us);
                pf_prof.end_span(sp_ir, &self.stream)?;
            }

            let sp_woa = pf_prof.begin_span(3, &self.ctx, &self.stream)?;
            let t_woa = Instant::now();
            {
                let mut w_p = self.weight_bufs[wo_a.buf_idx].as_device_ptr();
                let mut wf_p = self.w_f16_stage.as_device_ptr();
                let mut tot_out = (ng * out_g) as i32;
                let mut in_g_i = in_g as i32;
                let nb = in_g >> 8;
                // SAFETY: wo_a is Q5_K of shape (ng * out_g, in_g) and fits in w_f16_stage.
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
            }
            for pair in 0..2 {
                let s_start = pair * 2;
                if s_start >= m_subs {
                    break;
                }
                let s_end = (s_start + 2).min(m_subs);
                let pair_tok0 = (macro_sub0 + s_start) * ATTN_SUBCHUNK;
                let pair_m = (nt - pair_tok0).min((s_end - s_start) * ATTN_SUBCHUNK);
                self._cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    out_g,
                    pair_m,
                    in_g,
                    1.0,
                    self.w_f16_stage.as_device_ptr(),
                    in_g,
                    (out_g * in_g) as i64,
                    slot_ptrs[s_start],
                    ng * in_g,
                    in_g as i64,
                    0.0,
                    oa_f16_all_p + (pair_tok0 * ng * out_g * 2) as u64,
                    CUDA_R_16F,
                    ng * out_g,
                    out_g as i64,
                    ng,
                    &self.stream,
                )?;
            }
            let woa_us = t_woa.elapsed().as_micros() as u64;
            if self.profile_phases {
                self.stats.trunk_us += woa_us;
            }
            self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(woa_us);
            pf_prof.end_span(sp_woa, &self.stream)?;

            macro_sub0 += m_subs;
        }

        let sp_wob = pf_prof.begin_span(3, &self.ctx, &self.stream)?;
        let t_wob = Instant::now();
        self.dequant_weight_f16(wo_b, self.w_f16_stage.as_device_ptr())?;
        self._cublas.gemm_f16_tn_f32(
            self.w_f16_stage.as_device_ptr(),
            oa_f16_all_p,
            self.dev_moe_out.as_device_ptr(),
            nt,
            d,
            ng * out_g,
            &self.stream,
        )?;

        let hc_ffn_f16_p = self.w_f16_stage.as_device_ptr();
        let gate_inp_f16_p = hc_ffn_f16_p + align256(hc_ffn_fn.n_out * hc_ffn_fn.k_in * 2) as u64;
        let wg_sh_f16_p = gate_inp_f16_p + align256(n_exp * d * 2) as u64;
        let wu_sh_f16_p = wg_sh_f16_p + align256(ff_exp * d * 2) as u64;
        let wd_sh_f16_p = wu_sh_f16_p + align256(ff_exp * d * 2) as u64;
        self.dequant_weight_f16(hc_ffn_fn, hc_ffn_f16_p)?;
        self.dequant_weight_f16(ffn_gate_inp, gate_inp_f16_p)?;
        let wob_us = t_wob.elapsed().as_micros() as u64;
        if self.profile_phases {
            self.stats.trunk_us += wob_us;
        }
        self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(wob_us);
        pf_prof.end_span(sp_wob, &self.stream)?;

        let sp_shw = pf_prof.begin_span(4, &self.ctx, &self.stream)?;
        let t_shw = Instant::now();
        self.dequant_weight_f16(wg_sh, wg_sh_f16_p)?;
        self.dequant_weight_f16(wu_sh, wu_sh_f16_p)?;
        self.dequant_weight_f16(wd_sh, wd_sh_f16_p)?;
        let shw_us = t_shw.elapsed().as_micros() as u64;
        if self.profile_phases {
            self.stats.trunk_us += shw_us;
        }
        self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(shw_us);
        pf_prof.end_span(sp_shw, &self.stream)?;

        let s3_tile_m = 1024usize
            .min(self.x_f16_stage.bytes() / (d * 2))
            .min(self.x_f16_stage.bytes() / (ff_exp * 2))
            .min(self.q.bytes() / (ff_exp * 4))
            .min(self.attn_out.bytes() / (ff_exp * 4))
            .min(self.oa.bytes() / (n_exp * 4))
            .max(1);
        let clamp_sh = self.cfg.swiglu_clamp_shexp[il];
        let mut s3_t0 = 0usize;
        while s3_t0 < nt {
            let tm = (nt - s3_t0).min(s3_tile_m);
            let inp_t = self.inp_buf.as_device_ptr() + (s3_t0 * hc * d * 4) as u64;
            let cur_t = self.cur_f32.as_device_ptr() + (s3_t0 * d * 4) as u64;
            let out_t = self.dev_moe_out.as_device_ptr() + (s3_t0 * d * 4) as u64;
            let attn_pre_t = self.attn_pre.as_device_ptr() + (s3_t0 * hc * 4) as u64;
            let attn_post_t = self.attn_post.as_device_ptr() + (s3_t0 * hc * 4) as u64;
            let attn_comb_t = self.attn_comb.as_device_ptr() + (s3_t0 * hc * hc * 4) as u64;
            let pre_prev_t = self.pre_prev.as_device_ptr() + (s3_t0 * hc * 4) as u64;
            let ffn_post_t = self.ffn_post.as_device_ptr() + (s3_t0 * hc * 4) as u64;
            let ffn_comb_t = self.ffn_comb.as_device_ptr() + (s3_t0 * hc * hc * 4) as u64;

            let sp_post = pf_prof.begin_span(3, &self.ctx, &self.stream)?;
            let t_post = Instant::now();
            {
                let mut cur = out_t;
                let mut res = inp_t;
                let mut post = attn_post_t;
                let mut comb = attn_comb_t;
                let mut nt_i = tm as i32;
                let mut d_i = d as i32;
                // SAFETY: device pointers and shapes match k_hc_post_inplace ABI.
                unsafe {
                    self.kernels.hc_post_inplace.launch(
                        (div_ceil(tm * (d / 4), 256), 1, 1),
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
            }
            self.hc_mixes_hoisted(
                inp_t,
                hc_ffn_f16_p,
                hc_ffn_scale,
                hc_ffn_base,
                pre_prev_t,
                ffn_post_t,
                ffn_comb_t,
                tm,
            )?;
            self.hc_pre(inp_t, attn_pre_t, cur_t, tm)?;
            self.rms_norm(cur_t, ffn_norm_ptr, cur_t, tm, d)?;

            let xf_p = self.x_f16_stage.as_device_ptr();
            self.f32_to_f16(cur_t, xf_p, tm * d)?;
            self._cublas.gemm_f16_tn_f32(
                gate_inp_f16_p,
                xf_p,
                self.oa.as_device_ptr(),
                tm,
                n_exp,
                d,
                &self.stream,
            )?;
            {
                let mut l_p = self.oa.as_device_ptr();
                let mut b_p = exp_probs_b_ptr;
                let mut ids_p =
                    self.dev_topk_ids.as_device_ptr() + (s3_t0 * self.cfg.n_expert_used * 4) as u64;
                let mut w_p = self.dev_topk_weights.as_device_ptr()
                    + (s3_t0 * self.cfg.n_expert_used * 4) as u64;
                let mut nt_i = tm as i32;
                let mut ne_i = n_exp as i32;
                let mut tk_i = self.cfg.n_expert_used as i32;
                let mut ws = if self.cfg.n_expert_used > 1 {
                    self.cfg.expert_weights_scale
                } else {
                    1.0
                };
                // SAFETY: oa holds tm * n_exp logits and topk buffers hold nt * n_expert_used entries.
                unsafe {
                    if self.opt_trunk && n_exp <= 512 && self.cfg.n_expert_used <= 16 {
                        self.kernels.moe_route_fast.launch(
                            (tm as u32, 1, 1),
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
                            (tm as u32, 1, 1),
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
            self.ev_router_ready.record(&self.stream)?;
            self.stream_d2h.wait_event(&self.ev_router_ready)?;
            let ids_off = s3_t0 * self.cfg.n_expert_used;
            let ids_n = tm * self.cfg.n_expert_used;
            let cur_off = s3_t0 * d;
            let cur_n = tm * d;
            // SAFETY: pinned host slices cover disjoint [s3_t0..s3_t0+tm] ranges within allocated buffers.
            unsafe {
                let id_sl = core::slice::from_raw_parts_mut(
                    (self.pin_ids.as_mut_ptr() as *mut u32).add(ids_off),
                    ids_n,
                );
                let w_sl = core::slice::from_raw_parts_mut(
                    (self.pin_weights.as_mut_ptr() as *mut f32).add(ids_off),
                    ids_n,
                );
                let c_sl = core::slice::from_raw_parts_mut(
                    (self.pin_cur.as_mut_ptr() as *mut f32).add(cur_off),
                    cur_n,
                );
                self.dev_topk_ids.download_at_async(ids_off * 4, id_sl, &self.stream_d2h)?;
                self.dev_topk_weights.download_at_async(ids_off * 4, w_sl, &self.stream_d2h)?;
                self.cur_f32.download_at_async(cur_off * 4, c_sl, &self.stream_d2h)?;
            }
            self.phase_telemetry.pcie_bytes_moved = self
                .phase_telemetry
                .pcie_bytes_moved
                .saturating_add((ids_n * 8 + cur_n * 4) as u64);
            let post_us = t_post.elapsed().as_micros() as u64;
            if self.profile_phases {
                self.stats.trunk_us += post_us;
            }
            self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(post_us);
            pf_prof.end_span(sp_post, &self.stream)?;

            let sp_sh = pf_prof.begin_span(4, &self.ctx, &self.stream)?;
            let t_sh = Instant::now();
            let sh_g_p = self.q.as_device_ptr();
            let sh_u_p = self.attn_out.as_device_ptr();
            self._cublas.gemm_f16_tn_f32(wg_sh_f16_p, xf_p, sh_g_p, tm, ff_exp, d, &self.stream)?;
            self._cublas.gemm_f16_tn_f32(wu_sh_f16_p, xf_p, sh_u_p, tm, ff_exp, d, &self.stream)?;
            {
                let n_swi = tm * ff_exp;
                let mut g_p = sh_g_p;
                let mut u_p = sh_u_p;
                let mut o_p = xf_p;
                let mut n_i = n_swi as i32;
                let mut cl = clamp_sh;
                // SAFETY: q/attn_out hold >= n_swi f32s and x_f16_stage holds >= n_swi f16s.
                unsafe {
                    self.kernels.swiglu_clamp_f16.launch(
                        (div_ceil((n_swi + 3) / 4, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut g_p as *mut _ as *mut c_void,
                            &mut u_p as *mut _ as *mut c_void,
                            &mut o_p as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut cl as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
            self._cublas.gemm_f16_tn_f32(wd_sh_f16_p, xf_p, out_t, tm, d, ff_exp, &self.stream)?;
            let sh_us = t_sh.elapsed().as_micros() as u64;
            if self.profile_phases {
                self.stats.trunk_us += sh_us;
            }
            self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(sh_us);
            pf_prof.end_span(sp_sh, &self.stream)?;

            s3_t0 += tm;
        }
        Ok(())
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
