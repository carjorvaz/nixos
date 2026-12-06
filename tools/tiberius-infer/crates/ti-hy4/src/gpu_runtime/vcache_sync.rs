use std::ffi::c_void;

use ti_cpu::{ExpertArenaLayout, SkCode, HY4_D, HY4_E};
use ti_cuda::CudaBuffer;

use crate::vcache::VcachePromoteCmd;

use super::{sk_code_to_weight_fmt, GpuMoeTask, Hy4GpuRuntime, ATTN_SUBCHUNK, MAX_GPU_MOE_TASKS};

fn sk_code_to_id(c: SkCode) -> Result<i32, String> {
    match c {
        SkCode::S3K => Ok(3),
        SkCode::S4K => Ok(4),
        SkCode::S5K => Ok(5),
        SkCode::S6K => Ok(6),
        SkCode::S8K => Ok(8),
        other => Err(format!("unsupported VRAM expert format {:?}", other)),
    }
}

impl Hy4GpuRuntime {
    pub(super) fn poll_vcache_completions(&mut self) -> Result<(), String> {
        for slot in &mut self.vprom_ring {
            if slot.pending.is_some() && slot.ev_done.query()? {
                if let Some(cmd) = slot.pending.take() {
                    self.vcache.complete_promotion(&cmd, &mut self.vram_experts);
                }
            }
        }
        for cmd in self.pending_d2d_promotes.drain(..) {
            self.vcache.complete_promotion(&cmd, &mut self.vram_experts);
        }
        Ok(())
    }

    pub(super) fn free_vprom_slots(&self) -> usize {
        self.vprom_ring
            .iter()
            .filter(|s| s.pending.is_none())
            .count()
    }

    #[inline]
    pub(super) fn is_host_pinned(&self, ptr: *const u8, len: usize) -> bool {
        if !self.arena_pinned || len == 0 {
            return false;
        }
        let addr = ptr as usize;
        self.pinned_ranges
            .iter()
            .any(|&(s, e)| addr >= s && addr + len <= e)
    }

    #[inline]
    pub(super) fn pcie_scratch_ptr(&self, buf: usize) -> u64 {
        if self.d_pcie_scratch[buf].bytes() <= 64 {
            let pcie_aligned = (self.h_pcie_stage[0].bytes() + 255) & !255;
            self.d_q_b.as_device_ptr() + (buf * pcie_aligned) as u64
        } else {
            self.d_pcie_scratch[buf].as_device_ptr()
        }
    }

    #[inline]
    pub(super) fn can_use_fp16_expert(&self, mg: usize, allow_fp16: bool) -> bool {
        allow_fp16
            && mg >= 16
            && self.cublas.is_some()
            && 2 * HY4_D * HY4_D <= self.max_w_f16_elems
            && mg * HY4_D * 4 <= self.mlp_g_bytes()
            && mg * HY4_D * 4 <= self.mlp_u_bytes()
            && mg * HY4_D * 2 <= self.d_x_f16.bytes()
    }

    #[inline]
    pub(super) fn can_skip_pcie_repack(&self, mg: usize, allow_fp16: bool) -> bool {
        self.arena_layout == ExpertArenaLayout::InterleavedR4
            && self.can_use_fp16_expert(mg, allow_fp16)
    }

    pub(super) fn enqueue_pcie_upload(
        &mut self,
        buf: usize,
        ml: usize,
        eid: usize,
        skip_repack: bool,
    ) -> Result<u64, String> {
        let Some((meta, body)) = self.weights.arena.expert(ml, eid) else {
            return Ok(0);
        };
        let (dn_off, gu_code, dn_code) = (meta.dn_off, meta.gu_code, meta.dn_code);
        self.stream_pcie.wait_event(&self.ev_pcie_done[buf])?;
        let aliased = self.d_pcie_scratch[buf].bytes() <= 64;
        let dst_off = if aliased {
            buf * ((self.h_pcie_stage[0].bytes() + 255) & !255)
        } else {
            0
        };
        let uploaded = if self.is_host_pinned(body.as_ptr(), body.len()) {
            if aliased {
                self.d_q_b.upload_at_async_raw(
                    dst_off,
                    body.as_ptr(),
                    body.len(),
                    &self.stream_pcie,
                )?;
            } else {
                self.d_pcie_scratch[buf].upload_at_async_raw(
                    0,
                    body.as_ptr(),
                    body.len(),
                    &self.stream_pcie,
                )?;
            }
            body.len()
        } else {
            self.ev_pcie_h2d_done[buf].synchronize()?;
            let n = {
                let stage = self.h_pcie_stage[buf].as_mut_slice();
                let copy_n = body.len().min(stage.len());
                stage[..copy_n].copy_from_slice(&body[..copy_n]);
                copy_n
            };
            if aliased {
                self.d_q_b.upload_at_async(
                    dst_off,
                    &self.h_pcie_stage[buf].as_slice()[..n],
                    &self.stream_pcie,
                )?;
            } else {
                self.d_pcie_scratch[buf].upload_at_async(
                    0,
                    &self.h_pcie_stage[buf].as_slice()[..n],
                    &self.stream_pcie,
                )?;
            }
            self.ev_pcie_h2d_done[buf].record(&self.stream_pcie)?;
            n
        };
        if !skip_repack {
            let dst_base = self.pcie_scratch_ptr(buf);
            self.repack_expert_soa8_inplace_on_stream_ref(
                dst_base,
                0,
                dn_off,
                gu_code,
                dn_code,
                &self.stream_pcie,
            )?;
        }
        self.ev_pcie_ready[buf].record(&self.stream_pcie)?;
        Ok(uploaded as u64)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn promote_r4_expert_to_vram_soa8(
        &self,
        vram_buf: &CudaBuffer,
        dev_offset: usize,
        src_scratch_ptr: u64,
        dn_off: usize,
        gu_code: SkCode,
        dn_code: SkCode,
    ) -> Result<(), String> {
        vram_buf.copy_from_dev_async(dev_offset, src_scratch_ptr, 3072, &self.stream)?;
        let vram_base = vram_buf.as_device_ptr();
        let (mut src_gu, mut dst_gu) = (
            src_scratch_ptr + 3072,
            vram_base + (dev_offset + 3072) as u64,
        );
        let (mut n_gu, mut k_gu, mut gc) = ((2 * HY4_D) as i32, HY4_D as i32, sk_code_to_id(gu_code)?);
        // SAFETY: src_gu holds S_K_R4 gate+up weights and dst_gu holds disjoint SoA8 destination inside vram_buf.
        unsafe {
            let mut a: [*mut c_void; 5] = [
                &mut src_gu as *mut _ as *mut c_void,
                &mut dst_gu as *mut _ as *mut c_void,
                &mut n_gu as *mut _ as *mut c_void,
                &mut k_gu as *mut _ as *mut c_void,
                &mut gc as *mut _ as *mut c_void,
            ];
            self.kernels.k_repack_sk_r4_to_soa8_oop.launch(
                (((2 * HY4_D) >> 3) as u32, (HY4_D >> 8) as u32, 1),
                (64, 1, 1),
                0,
                &self.stream,
                &mut a,
            )?;
        }
        let (mut src_dn, mut dst_dn) = (
            src_scratch_ptr + dn_off as u64,
            vram_base + (dev_offset + dn_off) as u64,
        );
        let (mut n_dn, mut k_dn, mut dc) = (HY4_D as i32, HY4_D as i32, sk_code_to_id(dn_code)?);
        // SAFETY: src_dn holds S_K_R4 down weights and dst_dn holds disjoint SoA8 destination inside vram_buf.
        unsafe {
            let mut a: [*mut c_void; 5] = [
                &mut src_dn as *mut _ as *mut c_void,
                &mut dst_dn as *mut _ as *mut c_void,
                &mut n_dn as *mut _ as *mut c_void,
                &mut k_dn as *mut _ as *mut c_void,
                &mut dc as *mut _ as *mut c_void,
            ];
            self.kernels.k_repack_sk_r4_to_soa8_oop.launch(
                ((HY4_D >> 3) as u32, (HY4_D >> 8) as u32, 1),
                (64, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_one_gpu_expert(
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
        allow_fp16: bool,
    ) -> Result<(), String> {
        self.launch_one_gpu_expert_with_layout(
            base,
            dev_offset,
            dn_off,
            gu_code,
            dn_code,
            mg,
            p_off,
            y_out_dptr,
            swiglu_limit,
            allow_fp16,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_one_gpu_expert_with_layout(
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
        allow_fp16: bool,
        is_r4: bool,
    ) -> Result<(), String> {
        let gu_fmt = sk_code_to_weight_fmt(gu_code)?;
        let dn_fmt = sk_code_to_weight_fmt(dn_code)?;
        let rbytes_gu = 6 * gu_code.superblock_bytes();
        let wg_ptr = base + (dev_offset + 3072) as u64;
        let wu_ptr = wg_ptr + (HY4_D * rbytes_gu) as u64;
        let wd_ptr = base + (dev_offset + dn_off) as u64;
        let sq_ptr = base + dev_offset as u64;

        if allow_fp16 && mg >= 16 {
            if let Some(ref cb) = self.cublas {
                let fused_w_ok = 2 * HY4_D * HY4_D <= self.max_w_f16_elems;
                let c_ok = mg * HY4_D * 4 <= self.mlp_g_bytes()
                    && mg * HY4_D * 4 <= self.mlp_u_bytes();
                let x_ok = mg * HY4_D * 2 <= self.d_x_f16.bytes();
                if fused_w_ok && c_ok && x_ok {
                    {
                        let (mut psrc, mut pidx, mut pdst) = (
                            self.d_z_in.as_device_ptr(),
                            self.d_gpu_tok_idx.as_device_ptr() + (p_off * 4) as u64,
                            self.d_x_f16.as_device_ptr(),
                        );
                        let (mut m_out, mut d_i) = (mg as i32, HY4_D as i32);
                        let total4 = mg * (HY4_D >> 2);
                        // SAFETY: d_z_in, d_gpu_tok_idx, and d_x_f16 hold mg rows of HY4_D elements.
                        unsafe {
                            let mut a: [*mut c_void; 5] = [
                                &mut psrc as *mut _ as *mut c_void,
                                &mut pidx as *mut _ as *mut c_void,
                                &mut pdst as *mut _ as *mut c_void,
                                &mut m_out as *mut _ as *mut c_void,
                                &mut d_i as *mut _ as *mut c_void,
                            ];
                            self.kernels.k_gather_rows_f16.launch(
                                (((total4 + 255) / 256) as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut a,
                            )?;
                        }
                    }
                    if is_r4 {
                        self.dequant_weight_r4_to_f16_at(
                            wg_ptr,
                            gu_fmt,
                            2 * HY4_D,
                            HY4_D,
                            self.d_w_f16.as_device_ptr(),
                        )?;
                    } else {
                        self.dequant_weight_soa8_to_f16_at(
                            wg_ptr,
                            gu_fmt,
                            2 * HY4_D,
                            HY4_D,
                            self.d_w_f16.as_device_ptr(),
                        )?;
                    }
                    if mg * 2 * HY4_D * 4 <= self.mlp_g_bytes() {
                        cb.gemm_f16_tn_f32(
                            self.d_w_f16.as_device_ptr(),
                            self.d_x_f16.as_device_ptr(),
                            self.mlp_g_ptr(),
                            mg,
                            2 * HY4_D,
                            HY4_D,
                            &self.stream,
                        )?;
                        let (mut pygu, mut psq, mut po) = (
                            self.mlp_g_ptr(),
                            sq_ptr,
                            self.d_x_f16.as_device_ptr(),
                        );
                        let (mut m_i, mut d_i, mut lim) = (mg as i32, HY4_D as i32, swiglu_limit);
                        let total4 = mg * (HY4_D >> 2);
                        // SAFETY: mlp_g holds mg * 2 * HY4_D f32s and d_x_f16 holds mg * HY4_D f16s.
                        unsafe {
                            let mut a: [*mut c_void; 6] = [
                                &mut pygu as *mut _ as *mut c_void,
                                &mut psq as *mut _ as *mut c_void,
                                &mut po as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                                &mut d_i as *mut _ as *mut c_void,
                                &mut lim as *mut _ as *mut c_void,
                            ];
                            self.kernels.k_swiglu_clamp_gu_f16.launch(
                                (((total4 + 255) / 256) as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut a,
                            )?;
                        }
                    } else {
                        cb.gemm_f16_tn_f32(
                            self.d_w_f16.as_device_ptr(),
                            self.d_x_f16.as_device_ptr(),
                            self.mlp_g_ptr(),
                            mg,
                            HY4_D,
                            HY4_D,
                            &self.stream,
                        )?;
                        cb.gemm_f16_tn_f32(
                            self.d_w_f16.as_device_ptr() + (HY4_D * HY4_D * 2) as u64,
                            self.d_x_f16.as_device_ptr(),
                            self.mlp_u_ptr(),
                            mg,
                            HY4_D,
                            HY4_D,
                            &self.stream,
                        )?;
                        {
                            let (mut pg, mut pu, mut psq, mut po) = (
                                self.mlp_g_ptr(),
                                self.mlp_u_ptr(),
                                sq_ptr,
                                self.mlp_h_ptr(),
                            );
                            let (mut n_i, mut dm, mut lim) =
                                ((mg * HY4_D) as i32, HY4_D as i32, swiglu_limit);
                            // SAFETY: mlp_g, mlp_u, and mlp_h hold at least mg * HY4_D f32s.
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
                        self.f32_to_f16_range(
                            self.mlp_h_ptr(),
                            self.d_x_f16.as_device_ptr(),
                            mg * HY4_D,
                        )?;
                    }
                    if is_r4 {
                        self.dequant_weight_r4_to_f16_at(
                            wd_ptr,
                            dn_fmt,
                            HY4_D,
                            HY4_D,
                            self.d_w_f16.as_device_ptr(),
                        )?;
                    } else {
                        self.dequant_weight_soa8_to_f16_at(
                            wd_ptr,
                            dn_fmt,
                            HY4_D,
                            HY4_D,
                            self.d_w_f16.as_device_ptr(),
                        )?;
                    }
                    return cb.gemm_f16_tn_f32(
                        self.d_w_f16.as_device_ptr(),
                        self.d_x_f16.as_device_ptr(),
                        y_out_dptr,
                        mg,
                        HY4_D,
                        HY4_D,
                        &self.stream,
                    );
                }
            }
        }
        assert!(!is_r4, "non-FP16 GPU expert path requires SoA8 layout");

        {
            let (mut psrc, mut pidx, mut pdst) = (
                self.d_z_in.as_device_ptr(),
                self.d_gpu_tok_idx.as_device_ptr() + (p_off * 4) as u64,
                self.mlp_h_ptr(),
            );
            let (mut m_out, mut d_i) = (mg as i32, HY4_D as i32);
            // SAFETY: device pointers and grid dims match pre-allocated d_z_in, d_gpu_tok_idx, and mlp_h buffers.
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

        if mg > 8 {
            if mg <= ATTN_SUBCHUNK {
                self.quantize_q8_chunk(self.mlp_h_ptr(), HY4_D, mg, self.moe_hi)?;
                let mut m0 = 0usize;
                while m0 < mg {
                    let mc = (mg - m0).min(8);
                    self.launch_gemv_soa8_prepared_at(
                        wg_ptr,
                        gu_fmt,
                        HY4_D,
                        HY4_D,
                        self.mlp_g_ptr() + (m0 * HY4_D * 4) as u64,
                        mc,
                        self.moe_hi,
                        m0,
                    )?;
                    self.launch_gemv_soa8_prepared_at(
                        wu_ptr,
                        gu_fmt,
                        HY4_D,
                        HY4_D,
                        self.mlp_u_ptr() + (m0 * HY4_D * 4) as u64,
                        mc,
                        self.moe_hi,
                        m0,
                    )?;
                    m0 += mc;
                }
            } else {
                let mut m0 = 0usize;
                while m0 < mg {
                    let mc = (mg - m0).min(8);
                    let x_off = self.mlp_h_ptr() + (m0 * HY4_D * 4) as u64;
                    self.quantize_q8_chunk(x_off, HY4_D, mc, self.moe_hi)?;
                    self.launch_gemv_soa8_prepared_at(
                        wg_ptr,
                        gu_fmt,
                        HY4_D,
                        HY4_D,
                        self.mlp_g_ptr() + (m0 * HY4_D * 4) as u64,
                        mc,
                        self.moe_hi,
                        0,
                    )?;
                    self.launch_gemv_soa8_prepared_at(
                        wu_ptr,
                        gu_fmt,
                        HY4_D,
                        HY4_D,
                        self.mlp_u_ptr() + (m0 * HY4_D * 4) as u64,
                        mc,
                        self.moe_hi,
                        0,
                    )?;
                    m0 += mc;
                }
            }
        } else {
            self.quantize_q8_chunk(self.mlp_h_ptr(), HY4_D, mg, self.moe_hi)?;
            self.launch_gemv_soa8_prepared_at(
                wg_ptr,
                gu_fmt,
                HY4_D,
                HY4_D,
                self.mlp_g_ptr(),
                mg,
                self.moe_hi,
                0,
            )?;
            self.launch_gemv_soa8_prepared_at(
                wu_ptr,
                gu_fmt,
                HY4_D,
                HY4_D,
                self.mlp_u_ptr(),
                mg,
                self.moe_hi,
                0,
            )?;
        }
        {
            let (mut pg, mut pu, mut psq, mut po) = (
                self.mlp_g_ptr(),
                self.mlp_u_ptr(),
                sq_ptr,
                self.mlp_h_ptr(),
            );
            let (mut n_i, mut dm, mut lim) = ((mg * HY4_D) as i32, HY4_D as i32, swiglu_limit);
            // SAFETY: device pointers and mg * HY4_D length stay within pre-allocated MLP scratch and expert scales.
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
        if !allow_fp16 && mg > 8 {
            if mg <= ATTN_SUBCHUNK {
                self.quantize_q8_chunk(self.mlp_h_ptr(), HY4_D, mg, self.moe_hi)?;
                let mut m0 = 0usize;
                while m0 < mg {
                    let mc = (mg - m0).min(8);
                    self.launch_gemv_soa8_prepared_at(
                        wd_ptr,
                        dn_fmt,
                        HY4_D,
                        HY4_D,
                        y_out_dptr + (m0 * HY4_D * 4) as u64,
                        mc,
                        self.moe_hi,
                        m0,
                    )?;
                    m0 += mc;
                }
            } else {
                let mut m0 = 0usize;
                while m0 < mg {
                    let mc = (mg - m0).min(8);
                    let x_off = self.mlp_h_ptr() + (m0 * HY4_D * 4) as u64;
                    self.quantize_q8_chunk(x_off, HY4_D, mc, self.moe_hi)?;
                    self.launch_gemv_soa8_prepared_at(
                        wd_ptr,
                        dn_fmt,
                        HY4_D,
                        HY4_D,
                        y_out_dptr + (m0 * HY4_D * 4) as u64,
                        mc,
                        self.moe_hi,
                        0,
                    )?;
                    m0 += mc;
                }
            }
            return Ok(());
        }
        self.quantize_and_linear_raw(
            wd_ptr,
            dn_fmt,
            HY4_D,
            HY4_D,
            self.mlp_h_ptr(),
            y_out_dptr,
            mg,
            self.moe_hi,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_one_gpu_expert_m1_direct(
        &self,
        base: u64,
        dev_offset: usize,
        dn_off: usize,
        gu_code: SkCode,
        dn_code: SkCode,
        tok: usize,
        y_out_dptr: u64,
        swiglu_limit: f32,
    ) -> Result<(), String> {
        let gu_fmt = sk_code_to_weight_fmt(gu_code)?;
        let dn_fmt = sk_code_to_weight_fmt(dn_code)?;
        let wg_ptr = base + (dev_offset + 3072) as u64;
        let wd_ptr = base + (dev_offset + dn_off) as u64;
        let sq_ptr = base + dev_offset as u64;
        let g_ptr = self.mlp_g_ptr();
        let u_ptr = g_ptr + (HY4_D * 4) as u64;
        let x_ptr = self.d_z_in.as_device_ptr() + (tok * HY4_D * 4) as u64;

        self.quantize_q8_chunk(x_ptr, HY4_D, 1, self.moe_hi)?;
        self.launch_gemv_soa8_prepared_at(wg_ptr, gu_fmt, 2 * HY4_D, HY4_D, g_ptr, 1, self.moe_hi, 0)?;
        {
            let (mut pg, mut pu, mut psq, mut po) = (g_ptr, u_ptr, sq_ptr, self.mlp_h_ptr());
            let (mut n_i, mut dm, mut lim) = (HY4_D as i32, HY4_D as i32, swiglu_limit);
            // SAFETY: mlp_g holds 2 * HY4_D f32s and mlp_h holds HY4_D f32s within allocated buffers.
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
                    (((HY4_D + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }
        self.quantize_q8_chunk(self.mlp_h_ptr(), HY4_D, 1, self.moe_hi)?;
        self.launch_gemv_soa8_prepared_at(wd_ptr, dn_fmt, HY4_D, HY4_D, y_out_dptr, 1, self.moe_hi, 0)
    }

    pub(super) fn launch_m1_gpu_experts_batched(
        &self,
        base: u64,
        ml: usize,
        m: usize,
        swiglu_limit: f32,
    ) -> Result<(), String> {
        let n_m1 = self.scratch_m1_eids.len();
        if n_m1 == 0 {
            return Ok(());
        }
        let base_ml = ml * HY4_E;
        let y_base = self.d_y_pairs.as_device_ptr();
        if m > ATTN_SUBCHUNK || n_m1 > ATTN_SUBCHUNK {
            for &(eid, tok, p_off) in &self.scratch_m1_eids {
                let ge = self.vram_experts[base_ml + eid]
                    .ok_or_else(|| format!("missing vram expert entry ml={ml} eid={eid}"))?;
                self.launch_one_gpu_expert_m1_direct(
                    base,
                    ge.dev_offset,
                    ge.dn_off,
                    ge.gu_code,
                    ge.dn_code,
                    tok,
                    y_base + (p_off * HY4_D * 4) as u64,
                    swiglu_limit,
                )?;
            }
            return Ok(());
        }

        self.quantize_q8_chunk(self.d_z_in.as_device_ptr(), HY4_D, m, self.moe_hi)?;
        let g_base = self.mlp_g_ptr();
        let h_base = self.mlp_h_ptr();
        let disjoint_g = 2 * n_m1 * HY4_D * 4 <= self.mlp_g_bytes();

        if disjoint_g {
            for (idx, &(eid, tok, _)) in self.scratch_m1_eids.iter().enumerate() {
                let ge = self.vram_experts[base_ml + eid]
                    .ok_or_else(|| format!("missing vram expert entry ml={ml} eid={eid}"))?;
                let gu_fmt = sk_code_to_weight_fmt(ge.gu_code)?;
                let wg_ptr = base + (ge.dev_offset + 3072) as u64;
                let g_ptr = g_base + (idx * 2 * HY4_D * 4) as u64;
                self.launch_gemv_soa8_prepared_at(
                    wg_ptr,
                    gu_fmt,
                    2 * HY4_D,
                    HY4_D,
                    g_ptr,
                    1,
                    self.moe_hi,
                    tok,
                )?;
            }
            for (idx, &(eid, _, _)) in self.scratch_m1_eids.iter().enumerate() {
                let ge = self.vram_experts[base_ml + eid]
                    .ok_or_else(|| format!("missing vram expert entry ml={ml} eid={eid}"))?;
                let g_ptr = g_base + (idx * 2 * HY4_D * 4) as u64;
                let (mut pg, mut pu, mut psq, mut po) = (
                    g_ptr,
                    g_ptr + (HY4_D * 4) as u64,
                    base + ge.dev_offset as u64,
                    h_base + (idx * HY4_D * 4) as u64,
                );
                let (mut n_i, mut dm, mut lim) = (HY4_D as i32, HY4_D as i32, swiglu_limit);
                // SAFETY: disjoint g/u slices in mlp_g and idx row in mlp_h stay within allocated buffers.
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
                        (((HY4_D + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
        } else {
            let u_ptr = g_base + (HY4_D * 4) as u64;
            for (idx, &(eid, tok, _)) in self.scratch_m1_eids.iter().enumerate() {
                let ge = self.vram_experts[base_ml + eid]
                    .ok_or_else(|| format!("missing vram expert entry ml={ml} eid={eid}"))?;
                let gu_fmt = sk_code_to_weight_fmt(ge.gu_code)?;
                let wg_ptr = base + (ge.dev_offset + 3072) as u64;
                self.launch_gemv_soa8_prepared_at(
                    wg_ptr,
                    gu_fmt,
                    2 * HY4_D,
                    HY4_D,
                    g_base,
                    1,
                    self.moe_hi,
                    tok,
                )?;
                let (mut pg, mut pu, mut psq, mut po) = (
                    g_base,
                    u_ptr,
                    base + ge.dev_offset as u64,
                    h_base + (idx * HY4_D * 4) as u64,
                );
                let (mut n_i, mut dm, mut lim) = (HY4_D as i32, HY4_D as i32, swiglu_limit);
                // SAFETY: mlp_g holds 2 * HY4_D f32s and mlp_h holds n_m1 * HY4_D f32s.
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
                        (((HY4_D + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
        }

        self.quantize_q8_chunk(h_base, HY4_D, n_m1, self.moe_hi)?;
        for (idx, &(eid, _, p_off)) in self.scratch_m1_eids.iter().enumerate() {
            let ge = self.vram_experts[base_ml + eid]
                .ok_or_else(|| format!("missing vram expert entry ml={ml} eid={eid}"))?;
            let dn_fmt = sk_code_to_weight_fmt(ge.dn_code)?;
            let wd_ptr = base + (ge.dev_offset + ge.dn_off) as u64;
            let y_out = y_base + (p_off * HY4_D * 4) as u64;
            self.launch_gemv_soa8_prepared_at(
                wd_ptr,
                dn_fmt,
                HY4_D,
                HY4_D,
                y_out,
                1,
                self.moe_hi,
                idx,
            )?;
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub(super) fn launch_decode_gpu_experts_batched(
        &mut self,
        base: u64,
        ml: usize,
        m: usize,
        swiglu_limit: f32,
        z_in_prequantized: bool,
    ) -> Result<(), String> {
        let n_m1 = self.scratch_m1_eids.len();
        let n_m2 = self.scratch_m2_eids.len();
        let n_tasks = n_m1 + n_m2;
        let total_m2_pairs: usize = self.scratch_m2_eids.iter().map(|&(_, mg, _)| mg).sum();
        let total_res_pairs = n_m1 + total_m2_pairs;
        if total_res_pairs == 0 {
            return Ok(());
        }
        assert!(
            m <= 8
                && n_tasks <= MAX_GPU_MOE_TASKS
                && total_res_pairs <= ATTN_SUBCHUNK
                && 2 * total_res_pairs * HY4_D * 4 <= self.mlp_g_bytes(),
            "batched decode gpu moe bounds exceeded m={m} tasks={n_tasks} pairs={total_res_pairs}"
        );
        let base_ml = ml * HY4_E;
        if n_m2 > 1 {
            self.scratch_m2_eids
                .sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        }

        {
            // SAFETY: h_moe_tasks holds MAX_GPU_MOE_TASKS >= n_tasks GpuMoeTask structs exclusively for this layer.
            let tasks_host = unsafe {
                core::slice::from_raw_parts_mut(
                    self.h_moe_tasks.as_mut_ptr() as *mut GpuMoeTask,
                    n_tasks,
                )
            };
            // SAFETY: h_moe_pair_task holds ATTN_SUBCHUNK >= total_res_pairs i32 elements exclusively for this layer.
            let pt_host = unsafe {
                core::slice::from_raw_parts_mut(
                    self.h_moe_pair_task.as_mut_ptr() as *mut i32,
                    total_res_pairs,
                )
            };
            let mut ti = 0usize;
            for &(eid, mg, p_off) in &self.scratch_m2_eids {
                let ge = self.vram_experts[base_ml + eid]
                    .ok_or_else(|| format!("missing vram expert entry ml={ml} eid={eid}"))?;
                let mut tok_lo = 0u32;
                let mut tok_hi = 0u32;
                for j in 0..mg {
                    let t_u = (self.scratch_gpu_tok_idx[p_off + j] as u32) & 0xFF;
                    if j < 4 {
                        tok_lo |= t_u << (j * 8);
                    } else {
                        tok_hi |= t_u << ((j - 4) * 8);
                    }
                    pt_host[p_off + j] = ti as i32;
                }
                tasks_host[ti] = GpuMoeTask {
                    w_gu: base + (ge.dev_offset + 3072) as u64,
                    w_dn: base + (ge.dev_offset + ge.dn_off) as u64,
                    sq_fp16: base + ge.dev_offset as u64,
                    gu_code: sk_code_to_id(ge.gu_code)?,
                    dn_code: sk_code_to_id(ge.dn_code)?,
                    mg: mg as i32,
                    p_off: p_off as i32,
                    tok_lo,
                    tok_hi,
                };
                ti += 1;
            }
            for &(eid, tok, p_off) in &self.scratch_m1_eids {
                let ge = self.vram_experts[base_ml + eid]
                    .ok_or_else(|| format!("missing vram expert entry ml={ml} eid={eid}"))?;
                tasks_host[ti] = GpuMoeTask {
                    w_gu: base + (ge.dev_offset + 3072) as u64,
                    w_dn: base + (ge.dev_offset + ge.dn_off) as u64,
                    sq_fp16: base + ge.dev_offset as u64,
                    gu_code: sk_code_to_id(ge.gu_code)?,
                    dn_code: sk_code_to_id(ge.dn_code)?,
                    mg: 1,
                    p_off: p_off as i32,
                    tok_lo: (tok as u32) & 0xFF,
                    tok_hi: 0,
                };
                pt_host[p_off] = ti as i32;
                ti += 1;
            }
            self.d_moe_tasks.upload_async(tasks_host, &self.stream_d2h)?;
            self.d_moe_pair_task.upload_async(pt_host, &self.stream_d2h)?;
            self.ev_tasks_ready.record(&self.stream_d2h)?;
            self.stream.wait_event(&self.ev_tasks_ready)?;
        }

        if !z_in_prequantized {
            self.quantize_q8_chunk(self.d_z_in.as_device_ptr(), HY4_D, m, self.moe_hi)?;
        }

        let mut p_tasks = self.d_moe_tasks.as_device_ptr();
        let mut p_pt = self.d_moe_pair_task.as_device_ptr();
        let mut pq12 = self.d_q12.as_device_ptr();
        let mut pds4 = self.d_ds4.as_device_ptr();
        let mut p_ygu = self.mlp_g_ptr();
        let mut p_ypairs = self.d_y_pairs.as_device_ptr();
        let mut d_i = HY4_D as i32;
        let mut nt_i = n_tasks as i32;
        let mut tp_i = total_res_pairs as i32;
        let mut lim = swiglu_limit;
        let mut hi_i = if self.moe_hi { 1i32 } else { 0i32 };

        // SAFETY: d_moe_tasks, d_moe_pair_task, packed Q8 scratch, d_mlp_g, and d_y_pairs cover n_tasks and total_res_pairs.
        unsafe {
            let mut a_gu: [*mut c_void; 7] = [
                &mut p_tasks as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut p_ygu as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut nt_i as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_moe_batched_gu.launch(
                (((2 * HY4_D + 3) / 4) as u32, n_tasks as u32, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut a_gu,
            )?;

            let mut a_sw: [*mut c_void; 9] = [
                &mut p_ygu as *mut _ as *mut c_void,
                &mut p_pt as *mut _ as *mut c_void,
                &mut p_tasks as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut tp_i as *mut _ as *mut c_void,
                &mut lim as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_moe_batched_swiglu_q8.launch(
                ((((HY4_D / 64) + 3) / 4) as u32, total_res_pairs as u32, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut a_sw,
            )?;

            let mut a_dn: [*mut c_void; 7] = [
                &mut p_tasks as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut p_ypairs as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut nt_i as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_moe_batched_dn.launch(
                (((HY4_D + 3) / 4) as u32, n_tasks as u32, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut a_dn,
            )?;
        }
        Ok(())
    }

    pub(super) fn scatter_add_gpu_expert(&self, mg: usize, p_off: usize) -> Result<(), String> {
        let (mut py, mut pidx, mut pw, mut pz) = (
            self.d_y_pairs.as_device_ptr(),
            self.d_gpu_tok_idx.as_device_ptr() + (p_off * 4) as u64,
            self.d_gpu_tok_w.as_device_ptr() + (p_off * 4) as u64,
            self.d_z_out.as_device_ptr(),
        );
        let (mut mg_i, mut d_i) = (mg as i32, HY4_D as i32);
        // SAFETY: device pointers and mg count stay within pre-allocated d_y_pairs, d_gpu_tok_*, and d_z_out buffers.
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

    pub(super) fn dispatch_vcache_cmd(
        &mut self,
        cmd: VcachePromoteCmd,
        max_grid: u32,
    ) -> Result<u64, String> {
        let Some(ref vram_buf) = self.d_vram_experts else {
            return Ok(0);
        };
        let n_ring = self.vprom_ring.len();
        if n_ring == 0 {
            return Ok(0);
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
            return Ok(0);
        };
        let Some((_, body)) = self.weights.arena.expert(cmd.ml, cmd.eid) else {
            return Ok(0);
        };
        let can_zero_copy = self.is_host_pinned(body.as_ptr(), body.len());
        let slot = &mut self.vprom_ring[ridx];
        slot.ev_evict_safe.record(&self.stream)?;
        self.stream_vprom.wait_event(&slot.ev_evict_safe)?;
        let vram_base = vram_buf.as_device_ptr();
        let uploaded = if can_zero_copy {
            vram_buf.upload_at_async_raw(
                cmd.dev_offset,
                body.as_ptr(),
                body.len(),
                &self.stream_vprom,
            )?;
            body.len()
        } else if let Some(ref mut h_stage) = slot.h_stage {
            let copy_len = {
                let stage = h_stage.as_mut_slice();
                let n = body.len().min(stage.len());
                stage[..n].copy_from_slice(&body[..n]);
                n
            };
            vram_buf.upload_at_async(
                cmd.dev_offset,
                &h_stage.as_slice()[..copy_len],
                &self.stream_vprom,
            )?;
            copy_len
        } else {
            vram_buf.upload_at_async(cmd.dev_offset, body, &self.stream_vprom)?;
            body.len()
        };
        let mut w_gu = vram_base + (cmd.dev_offset + 3072) as u64;
        let mut w_dn = vram_base + (cmd.dev_offset + cmd.dn_off) as u64;
        let mut d_i = HY4_D as i32;
        let mut gc = sk_code_to_id(cmd.gu_code)?;
        let mut dc = sk_code_to_id(cmd.dn_code)?;
        if self.arena_layout == ExpertArenaLayout::InterleavedR4
            && cmd.gu_code.supports_r4()
            && cmd.dn_code.supports_r4()
        {
            let total_sbs = ((((2 * HY4_D) >> 3) + (HY4_D >> 3)) * (HY4_D >> 8)) as u32;
            let grid_x = total_sbs.min(max_grid.max(1));
            // SAFETY: promoted R4 expert gate+up and down fit in-place at cmd.dev_offset inside vram_buf on stream_vprom.
            unsafe {
                let mut a: [*mut c_void; 5] = [
                    &mut w_gu as *mut _ as *mut c_void,
                    &mut w_dn as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut gc as *mut _ as *mut c_void,
                    &mut dc as *mut _ as *mut c_void,
                ];
                self.kernels.k_repack_expert_r4_to_soa8_inplace.launch(
                    (grid_x, 1, 1),
                    (64, 1, 1),
                    0,
                    &self.stream_vprom,
                    &mut a,
                )?;
            }
        } else {
            let smem = (8
                * (HY4_D >> 8)
                * cmd.gu_code.superblock_bytes().max(cmd.dn_code.superblock_bytes())) as u32;
            let total_tiles = (((2 * HY4_D) >> 3) + (HY4_D >> 3)) as u32;
            let grid_x = total_tiles.min(max_grid.max(1));
            // SAFETY: promoted expert gate+up and down fit in-place at cmd.dev_offset inside vram_buf on stream_vprom before ev_done.
            unsafe {
                let mut a: [*mut c_void; 5] = [
                    &mut w_gu as *mut _ as *mut c_void,
                    &mut w_dn as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut gc as *mut _ as *mut c_void,
                    &mut dc as *mut _ as *mut c_void,
                ];
                self.kernels.k_repack_expert_soa8_inplace.launch(
                    (grid_x, 1, 1),
                    (128, 1, 1),
                    smem,
                    &self.stream_vprom,
                    &mut a,
                )?;
            }
        }
        slot.ev_done.record(&self.stream_vprom)?;
        slot.pending = Some(cmd);
        Ok(uploaded as u64)
    }

    pub(super) fn schedule_vcache_decode_promotes_with_active(
        &mut self,
        ml: usize,
        max_swaps: usize,
        active_mask: &[u64; 8],
    ) -> Result<u64, String> {
        self.poll_vcache_completions()?;
        let avail = self.free_vprom_slots().min(max_swaps);
        if avail == 0 {
            return Ok(0);
        }
        let cmds = {
            let arena = &self.weights.arena;
            self.vcache.plan_layer_promotions_with_active(
                ml,
                &self.scratch_layer_misses,
                &mut self.vram_experts,
                |l, e| {
                    arena
                        .expert(l, e)
                        .map(|(m, _)| (m.body_bytes, m.dn_off, m.gu_code, m.dn_code))
                },
                avail,
                Some(active_mask),
            )
        };
        let mut bytes = 0u64;
        for cmd in cmds {
            bytes = bytes.saturating_add(self.dispatch_vcache_cmd(cmd, 136)?);
        }
        Ok(bytes)
    }

    pub(super) fn rebalance_vcache_prefill(&mut self, for_prefill: bool) -> Result<u64, String> {
        self.poll_vcache_completions()?;
        let avail = self.free_vprom_slots();
        if avail == 0 {
            return Ok(0);
        }
        let cmds = {
            let arena = &self.weights.arena;
            let meta_fn = |l: usize, e: usize| {
                arena
                    .expert(l, e)
                    .map(|(m, _)| (m.body_bytes, m.dn_off, m.gu_code, m.dn_code))
            };
            if for_prefill {
                self.vcache
                    .plan_prefill_global_rebalance(&mut self.vram_experts, meta_fn, avail)
            } else {
                self.vcache
                    .plan_global_rebalance(&mut self.vram_experts, meta_fn, avail)
            }
        };
        let mut bytes = 0u64;
        for cmd in cmds {
            bytes = bytes.saturating_add(self.dispatch_vcache_cmd(cmd, u32::MAX)?);
        }
        Ok(bytes)
    }

    #[allow(clippy::too_many_arguments)]
    fn repack_expert_soa8_inplace_on_stream_ref(
        &self,
        base_ptr: u64,
        dev_offset: usize,
        dn_off: usize,
        gu_code: SkCode,
        dn_code: SkCode,
        stream: &ti_cuda::CudaStream,
    ) -> Result<(), String> {
        let mut w_gu = base_ptr + (dev_offset + 3072) as u64;
        let mut w_dn = base_ptr + (dev_offset + dn_off) as u64;
        let mut d_i = HY4_D as i32;
        let mut gc = sk_code_to_id(gu_code)?;
        let mut dc = sk_code_to_id(dn_code)?;
        if self.arena_layout == ExpertArenaLayout::InterleavedR4
            && gu_code.supports_r4()
            && dn_code.supports_r4()
        {
            let grid_x = ((((2 * HY4_D) >> 3) + (HY4_D >> 3)) * (HY4_D >> 8)) as u32;
            // SAFETY: R4 expert gate+up (2*HY4_D x HY4_D) and down (HY4_D x HY4_D) weights fit in-place inside dev_offset.
            unsafe {
                let mut a: [*mut c_void; 5] = [
                    &mut w_gu as *mut _ as *mut c_void,
                    &mut w_dn as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut gc as *mut _ as *mut c_void,
                    &mut dc as *mut _ as *mut c_void,
                ];
                return self.kernels.k_repack_expert_r4_to_soa8_inplace.launch(
                    (grid_x, 1, 1),
                    (64, 1, 1),
                    0,
                    stream,
                    &mut a,
                );
            }
        }
        let smem = (8
            * (HY4_D >> 8)
            * gu_code.superblock_bytes().max(dn_code.superblock_bytes())) as u32;
        let grid_x = (((2 * HY4_D) >> 3) + (HY4_D >> 3)) as u32;
        // SAFETY: expert gate+up (2*HY4_D x HY4_D) and down (HY4_D x HY4_D) weights fit in-place inside dev_offset.
        unsafe {
            let mut a: [*mut c_void; 5] = [
                &mut w_gu as *mut _ as *mut c_void,
                &mut w_dn as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut gc as *mut _ as *mut c_void,
                &mut dc as *mut _ as *mut c_void,
            ];
            self.kernels.k_repack_expert_soa8_inplace.launch(
                (grid_x, 1, 1),
                (128, 1, 1),
                smem,
                stream,
                &mut a,
            )
        }
    }

    pub(super) fn launch_decode_gpu_experts_batched_soa8(
        &mut self,
        base: u64,
        ml: usize,
        m: usize,
        swiglu_limit: f32,
        z_in_prequantized: bool,
    ) -> Result<(), String> {
        let n_m1 = self.scratch_m1_eids.len();
        let n_m2 = self.scratch_m2_eids.len();
        let n_tasks = n_m1 + n_m2;
        let total_m2_pairs: usize = self.scratch_m2_eids.iter().map(|&(_, mg, _)| mg).sum();
        let total_res_pairs = n_m1 + total_m2_pairs;
        if total_res_pairs == 0 {
            return Ok(());
        }
        let mid_row_off = 8usize;
        assert!(
            m <= 8
                && n_tasks <= MAX_GPU_MOE_TASKS
                && mid_row_off + total_res_pairs <= ATTN_SUBCHUNK
                && (mid_row_off + total_res_pairs) * HY4_D * 2 <= self.d_q12.bytes(),
            "batched decode gpu moe soa8 bounds exceeded m={m} tasks={n_tasks} pairs={total_res_pairs}"
        );
        let base_ml = ml * HY4_E;
        if n_m2 > 1 {
            self.scratch_m2_eids
                .sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        }

        {
            // SAFETY: h_moe_tasks holds MAX_GPU_MOE_TASKS >= n_tasks GpuMoeTask structs exclusively for this layer.
            let tasks_host = unsafe {
                core::slice::from_raw_parts_mut(
                    self.h_moe_tasks.as_mut_ptr() as *mut GpuMoeTask,
                    n_tasks,
                )
            };
            let mut ti = 0usize;
            for &(eid, mg, p_off) in &self.scratch_m2_eids {
                let ge = self.vram_experts[base_ml + eid]
                    .ok_or_else(|| format!("missing vram expert entry ml={ml} eid={eid}"))?;
                let mut tok_lo = 0u32;
                let mut tok_hi = 0u32;
                for j in 0..mg {
                    let t_u = (self.scratch_gpu_tok_idx[p_off + j] as u32) & 0xFF;
                    if j < 4 {
                        tok_lo |= t_u << (j * 8);
                    } else {
                        tok_hi |= t_u << ((j - 4) * 8);
                    }
                }
                tasks_host[ti] = GpuMoeTask {
                    w_gu: base + (ge.dev_offset + 3072) as u64,
                    w_dn: base + (ge.dev_offset + ge.dn_off) as u64,
                    sq_fp16: base + ge.dev_offset as u64,
                    gu_code: sk_code_to_id(ge.gu_code)?,
                    dn_code: sk_code_to_id(ge.dn_code)?,
                    mg: mg as i32,
                    p_off: p_off as i32,
                    tok_lo,
                    tok_hi,
                };
                ti += 1;
            }
            for &(eid, tok, p_off) in &self.scratch_m1_eids {
                let ge = self.vram_experts[base_ml + eid]
                    .ok_or_else(|| format!("missing vram expert entry ml={ml} eid={eid}"))?;
                tasks_host[ti] = GpuMoeTask {
                    w_gu: base + (ge.dev_offset + 3072) as u64,
                    w_dn: base + (ge.dev_offset + ge.dn_off) as u64,
                    sq_fp16: base + ge.dev_offset as u64,
                    gu_code: sk_code_to_id(ge.gu_code)?,
                    dn_code: sk_code_to_id(ge.dn_code)?,
                    mg: 1,
                    p_off: p_off as i32,
                    tok_lo: (tok as u32) & 0xFF,
                    tok_hi: 0,
                };
                ti += 1;
            }
            self.d_moe_tasks.upload_async(tasks_host, &self.stream_d2h)?;
            self.ev_tasks_ready.record(&self.stream_d2h)?;
            self.stream.wait_event(&self.ev_tasks_ready)?;
        }

        if !z_in_prequantized {
            self.quantize_q8_chunk(self.d_z_in.as_device_ptr(), HY4_D, m, self.moe_hi)?;
        }

        let mut p_tasks = self.d_moe_tasks.as_device_ptr();
        let mut pq12_in = self.d_q12.as_device_ptr();
        let mut pds4_in = self.d_ds4.as_device_ptr();
        let mut pq12_mid = pq12_in + (mid_row_off * HY4_D * 2) as u64;
        let mut pds4_mid = pds4_in + (mid_row_off * (HY4_D / 64) * 16) as u64;
        let mut p_ypairs = self.d_y_pairs.as_device_ptr();
        let mut d_i = HY4_D as i32;
        let mut nt_i = n_tasks as i32;
        let mut lim = swiglu_limit;
        let mut hi_i = if self.moe_hi { 1i32 } else { 0i32 };

        // SAFETY: d_moe_tasks, disjoint Q8 input/mid slices in d_q12/d_ds4, and d_y_pairs cover n_tasks and total_res_pairs.
        unsafe {
            let mut a_gu: [*mut c_void; 9] = [
                &mut p_tasks as *mut _ as *mut c_void,
                &mut pq12_in as *mut _ as *mut c_void,
                &mut pds4_in as *mut _ as *mut c_void,
                &mut pq12_mid as *mut _ as *mut c_void,
                &mut pds4_mid as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut nt_i as *mut _ as *mut c_void,
                &mut lim as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_moe_batched_gu_swiglu_q8_soa8.launch(
                ((HY4_D / 64) as u32, n_tasks as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a_gu,
            )?;

            let mut a_dn: [*mut c_void; 7] = [
                &mut p_tasks as *mut _ as *mut c_void,
                &mut pq12_mid as *mut _ as *mut c_void,
                &mut pds4_mid as *mut _ as *mut c_void,
                &mut p_ypairs as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut nt_i as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_moe_batched_dn_soa8.launch(
                ((HY4_D / 16) as u32, n_tasks as u32, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut a_dn,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_expert_accum_q8(
        &self,
        cpu_add_opt: u64,
        has_cpu_flag_opt: u64,
        z_out_opt: u64,
        m: usize,
        top_k: usize,
        hi: bool,
    ) -> Result<(), String> {
        let (mut pyp, mut ppos, mut pw, mut pcpu, mut pflag, mut pz, mut pq12, mut pds4) = (
            self.d_y_pairs.as_device_ptr(),
            self.d_pos_of.as_device_ptr(),
            self.d_ew.as_device_ptr(),
            cpu_add_opt,
            has_cpu_flag_opt,
            z_out_opt,
            self.d_q12.as_device_ptr(),
            self.d_ds4.as_device_ptr(),
        );
        let (mut m_i, mut k_i, mut d_i, mut hi_i) = (
            m as i32,
            top_k as i32,
            HY4_D as i32,
            if hi { 1i32 } else { 0i32 },
        );
        let grid_x = ((((HY4_D / 64) + 3) / 4) as u32).max(1);
        // SAFETY: d_y_pairs, d_pos_of, d_ew, optional CPU/z_out pointers, and packed Q8 scratch cover m tokens.
        unsafe {
            let mut a: [*mut c_void; 12] = [
                &mut pyp as *mut _ as *mut c_void,
                &mut ppos as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut pcpu as *mut _ as *mut c_void,
                &mut pflag as *mut _ as *mut c_void,
                &mut pz as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_expert_accum_q8.launch(
                (grid_x, m as u32, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }
}
