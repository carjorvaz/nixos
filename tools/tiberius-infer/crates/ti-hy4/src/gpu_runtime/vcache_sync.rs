use std::ffi::c_void;

use ti_cpu::{SkCode, HY4_D, HY4_E};

use crate::vcache::VcachePromoteCmd;

use super::{sk_code_to_weight_fmt, Hy4GpuRuntime, ATTN_SUBCHUNK};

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

    pub(super) fn enqueue_pcie_upload(
        &mut self,
        buf: usize,
        ml: usize,
        eid: usize,
    ) -> Result<u64, String> {
        let Some((_, body)) = self.weights.arena.expert(ml, eid) else {
            return Ok(0);
        };
        self.stream_pcie.wait_event(&self.ev_pcie_done[buf])?;
        let uploaded = if self.is_host_pinned(body.as_ptr(), body.len()) {
            self.d_pcie_scratch[buf].upload_at_async_raw(
                0,
                body.as_ptr(),
                body.len(),
                &self.stream_pcie,
            )?;
            body.len()
        } else {
            self.ev_pcie_h2d_done[buf].synchronize()?;
            let n = {
                let stage = self.h_pcie_stage[buf].as_mut_slice();
                let copy_n = body.len().min(stage.len());
                stage[..copy_n].copy_from_slice(&body[..copy_n]);
                copy_n
            };
            self.d_pcie_scratch[buf].upload_at_async(
                0,
                &self.h_pcie_stage[buf].as_slice()[..n],
                &self.stream_pcie,
            )?;
            self.ev_pcie_h2d_done[buf].record(&self.stream_pcie)?;
            n
        };
        self.ev_pcie_ready[buf].record(&self.stream_pcie)?;
        Ok(uploaded as u64)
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
        {
            let (mut psrc, mut pidx, mut pdst) = (
                self.d_z_in.as_device_ptr(),
                self.d_gpu_tok_idx.as_device_ptr() + (p_off * 4) as u64,
                self.d_mlp_h.as_device_ptr(),
            );
            let (mut m_out, mut d_i) = (mg as i32, HY4_D as i32);
            // SAFETY: device pointers and grid dims match pre-allocated d_z_in, d_gpu_tok_idx, and d_mlp_h buffers.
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
                let c_ok = mg * HY4_D * 4 <= self.d_mlp_g.bytes()
                    && mg * HY4_D * 4 <= self.d_mlp_u.bytes();
                let x_ok = mg * HY4_D * 2 <= self.d_x_f16.bytes();
                if fused_w_ok && c_ok && x_ok {
                    self.f32_to_f16_range(
                        self.d_mlp_h.as_device_ptr(),
                        self.d_x_f16.as_device_ptr(),
                        mg * HY4_D,
                    )?;
                    self.dequant_weight_to_f16(wg_ptr, gu_fmt, 2 * HY4_D, HY4_D)?;
                    cb.gemm_f16_tn_f32(
                        self.d_w_f16.as_device_ptr(),
                        self.d_x_f16.as_device_ptr(),
                        self.d_mlp_g.as_device_ptr(),
                        mg,
                        HY4_D,
                        HY4_D,
                        &self.stream,
                    )?;
                    cb.gemm_f16_tn_f32(
                        self.d_w_f16.as_device_ptr() + (HY4_D * HY4_D * 2) as u64,
                        self.d_x_f16.as_device_ptr(),
                        self.d_mlp_u.as_device_ptr(),
                        mg,
                        HY4_D,
                        HY4_D,
                        &self.stream,
                    )?;
                    {
                        let (mut pg, mut pu, mut psq, mut po) = (
                            self.d_mlp_g.as_device_ptr(),
                            self.d_mlp_u.as_device_ptr(),
                            sq_ptr,
                            self.d_mlp_h.as_device_ptr(),
                        );
                        let (mut n_i, mut dm, mut lim) =
                            ((mg * HY4_D) as i32, HY4_D as i32, swiglu_limit);
                        // SAFETY: d_mlp_g, d_mlp_u, and d_mlp_h hold at least mg * HY4_D f32s.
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
                        self.d_mlp_h.as_device_ptr(),
                        self.d_x_f16.as_device_ptr(),
                        mg * HY4_D,
                    )?;
                    self.dequant_weight_to_f16(wd_ptr, dn_fmt, HY4_D, HY4_D)?;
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

        if mg > 8 {
            if mg <= ATTN_SUBCHUNK {
                self.quantize_q8_chunk(self.d_mlp_h.as_device_ptr(), HY4_D, mg, self.moe_hi)?;
                let mut m0 = 0usize;
                while m0 < mg {
                    let mc = (mg - m0).min(8);
                    self.launch_gemv_q8_prepared_at(
                        wg_ptr,
                        gu_fmt,
                        HY4_D,
                        HY4_D,
                        self.d_mlp_g.as_device_ptr() + (m0 * HY4_D * 4) as u64,
                        mc,
                        self.moe_hi,
                        m0,
                    )?;
                    self.launch_gemv_q8_prepared_at(
                        wu_ptr,
                        gu_fmt,
                        HY4_D,
                        HY4_D,
                        self.d_mlp_u.as_device_ptr() + (m0 * HY4_D * 4) as u64,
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
                    let x_off = self.d_mlp_h.as_device_ptr() + (m0 * HY4_D * 4) as u64;
                    self.quantize_q8_chunk(x_off, HY4_D, mc, self.moe_hi)?;
                    self.launch_gemv_q8_prepared(
                        wg_ptr,
                        gu_fmt,
                        HY4_D,
                        HY4_D,
                        self.d_mlp_g.as_device_ptr() + (m0 * HY4_D * 4) as u64,
                        mc,
                        self.moe_hi,
                    )?;
                    self.launch_gemv_q8_prepared(
                        wu_ptr,
                        gu_fmt,
                        HY4_D,
                        HY4_D,
                        self.d_mlp_u.as_device_ptr() + (m0 * HY4_D * 4) as u64,
                        mc,
                        self.moe_hi,
                    )?;
                    m0 += mc;
                }
            }
        } else {
            let prep_exp =
                self.prepare_linear_input(self.d_mlp_h.as_device_ptr(), mg, HY4_D, self.moe_hi)?;
            self.linear_prepared_raw(
                prep_exp,
                wg_ptr,
                gu_fmt,
                HY4_D,
                HY4_D,
                self.d_mlp_h.as_device_ptr(),
                self.d_mlp_g.as_device_ptr(),
                mg,
                self.moe_hi,
            )?;
            self.linear_prepared_raw(
                prep_exp,
                wu_ptr,
                gu_fmt,
                HY4_D,
                HY4_D,
                self.d_mlp_h.as_device_ptr(),
                self.d_mlp_u.as_device_ptr(),
                mg,
                self.moe_hi,
            )?;
        }
        {
            let (mut pg, mut pu, mut psq, mut po) = (
                self.d_mlp_g.as_device_ptr(),
                self.d_mlp_u.as_device_ptr(),
                sq_ptr,
                self.d_mlp_h.as_device_ptr(),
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
                self.quantize_q8_chunk(self.d_mlp_h.as_device_ptr(), HY4_D, mg, self.moe_hi)?;
                let mut m0 = 0usize;
                while m0 < mg {
                    let mc = (mg - m0).min(8);
                    self.launch_gemv_q8_prepared_at(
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
                    let x_off = self.d_mlp_h.as_device_ptr() + (m0 * HY4_D * 4) as u64;
                    self.quantize_q8_chunk(x_off, HY4_D, mc, self.moe_hi)?;
                    self.launch_gemv_q8_prepared(
                        wd_ptr,
                        dn_fmt,
                        HY4_D,
                        HY4_D,
                        y_out_dptr + (m0 * HY4_D * 4) as u64,
                        mc,
                        self.moe_hi,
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
            self.d_mlp_h.as_device_ptr(),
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
        let g_ptr = self.d_mlp_g.as_device_ptr();
        let u_ptr = g_ptr + (HY4_D * 4) as u64;
        let x_ptr = self.d_z_in.as_device_ptr() + (tok * HY4_D * 4) as u64;

        self.quantize_q8_chunk(x_ptr, HY4_D, 1, self.moe_hi)?;
        self.launch_gemv_q8_prepared(wg_ptr, gu_fmt, 2 * HY4_D, HY4_D, g_ptr, 1, self.moe_hi)?;
        {
            let (mut pg, mut pu, mut psq, mut po) =
                (g_ptr, u_ptr, sq_ptr, self.d_mlp_h.as_device_ptr());
            let (mut n_i, mut dm, mut lim) = (HY4_D as i32, HY4_D as i32, swiglu_limit);
            // SAFETY: d_mlp_g holds 2 * HY4_D f32s and d_mlp_h holds HY4_D f32s within allocated buffers.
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
        self.quantize_q8_chunk(self.d_mlp_h.as_device_ptr(), HY4_D, 1, self.moe_hi)?;
        self.launch_gemv_q8_prepared(wd_ptr, dn_fmt, HY4_D, HY4_D, y_out_dptr, 1, self.moe_hi)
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
        let g_base = self.d_mlp_g.as_device_ptr();
        let h_base = self.d_mlp_h.as_device_ptr();
        let disjoint_g = 2 * n_m1 * HY4_D * 4 <= self.d_mlp_g.bytes();

        if disjoint_g {
            for (idx, &(eid, tok, _)) in self.scratch_m1_eids.iter().enumerate() {
                let ge = self.vram_experts[base_ml + eid]
                    .ok_or_else(|| format!("missing vram expert entry ml={ml} eid={eid}"))?;
                let gu_fmt = sk_code_to_weight_fmt(ge.gu_code)?;
                let wg_ptr = base + (ge.dev_offset + 3072) as u64;
                let g_ptr = g_base + (idx * 2 * HY4_D * 4) as u64;
                self.launch_gemv_q8_prepared_at(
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
                // SAFETY: disjoint g/u slices in d_mlp_g and idx row in d_mlp_h stay within allocated buffers.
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
                self.launch_gemv_q8_prepared_at(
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
                // SAFETY: d_mlp_g holds 2 * HY4_D f32s and d_mlp_h holds n_m1 * HY4_D f32s.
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
            self.launch_gemv_q8_prepared_at(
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

    pub(super) fn launch_decode_gpu_experts_batched(
        &self,
        base: u64,
        ml: usize,
        m: usize,
        swiglu_limit: f32,
    ) -> Result<(), String> {
        let n_m1 = self.scratch_m1_eids.len();
        let total_m2_pairs: usize = self.scratch_m2_eids.iter().map(|&(_, mg, _)| mg).sum();
        let total_res_pairs = n_m1 + total_m2_pairs;
        if total_res_pairs == 0 {
            return Ok(());
        }
        assert!(
            m <= 8 && total_res_pairs <= ATTN_SUBCHUNK,
            "batched decode gpu moe bounds exceeded m={m} pairs={total_res_pairs}"
        );
        let base_ml = ml * HY4_E;
        let g_base = self.d_mlp_g.as_device_ptr();
        let u_base = self.d_mlp_u.as_device_ptr();
        let h_base = self.d_mlp_h.as_device_ptr();
        let y_base = self.d_y_pairs.as_device_ptr();

        if n_m1 > 0 {
            self.quantize_q8_chunk(self.d_z_in.as_device_ptr(), HY4_D, m, self.moe_hi)?;
            assert!(
                2 * n_m1 * HY4_D * 4 <= self.d_mlp_g.bytes(),
                "d_mlp_g overflow for batched m1 n_m1={n_m1}"
            );
            for (idx, &(eid, tok, p_off)) in self.scratch_m1_eids.iter().enumerate() {
                debug_assert_eq!(p_off, idx);
                let ge = self.vram_experts[base_ml + eid]
                    .ok_or_else(|| format!("missing vram expert entry ml={ml} eid={eid}"))?;
                let gu_fmt = sk_code_to_weight_fmt(ge.gu_code)?;
                let wg_ptr = base + (ge.dev_offset + 3072) as u64;
                let g_ptr = g_base + (idx * 2 * HY4_D * 4) as u64;
                self.launch_gemv_q8_prepared_at(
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
                // SAFETY: disjoint g/u slices in d_mlp_g and idx row in d_mlp_h stay within allocated buffers.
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

        if total_m2_pairs > 0 {
            {
                let (mut psrc, mut pidx, mut pdst) = (
                    self.d_z_in.as_device_ptr(),
                    self.d_gpu_tok_idx.as_device_ptr() + (n_m1 * 4) as u64,
                    y_base,
                );
                let (mut m_out, mut d_i) = (total_m2_pairs as i32, HY4_D as i32);
                // SAFETY: d_z_in, d_gpu_tok_idx[n_m1..], and d_y_pairs hold total_m2_pairs <= ATTN_SUBCHUNK rows.
                unsafe {
                    let mut a: [*mut c_void; 5] = [
                        &mut psrc as *mut _ as *mut c_void,
                        &mut pidx as *mut _ as *mut c_void,
                        &mut pdst as *mut _ as *mut c_void,
                        &mut m_out as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_gather_rows.launch(
                        (total_m2_pairs as u32, ((HY4_D + 255) / 256) as u32, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            self.quantize_q8_chunk(y_base, HY4_D, total_m2_pairs, self.moe_hi)?;
            for &(eid, mg, p_off) in &self.scratch_m2_eids {
                let local_off = p_off - n_m1;
                let ge = self.vram_experts[base_ml + eid]
                    .ok_or_else(|| format!("missing vram expert entry ml={ml} eid={eid}"))?;
                let gu_fmt = sk_code_to_weight_fmt(ge.gu_code)?;
                let rbytes_gu = 6 * ge.gu_code.superblock_bytes();
                let wg_ptr = base + (ge.dev_offset + 3072) as u64;
                let wu_ptr = wg_ptr + (HY4_D * rbytes_gu) as u64;
                let g_ptr = g_base + (local_off * HY4_D * 4) as u64;
                let u_ptr = u_base + (local_off * HY4_D * 4) as u64;
                self.launch_gemv_q8_prepared_at(
                    wg_ptr,
                    gu_fmt,
                    HY4_D,
                    HY4_D,
                    g_ptr,
                    mg,
                    self.moe_hi,
                    local_off,
                )?;
                self.launch_gemv_q8_prepared_at(
                    wu_ptr,
                    gu_fmt,
                    HY4_D,
                    HY4_D,
                    u_ptr,
                    mg,
                    self.moe_hi,
                    local_off,
                )?;
            }
            for &(eid, mg, p_off) in &self.scratch_m2_eids {
                let local_off = p_off - n_m1;
                let ge = self.vram_experts[base_ml + eid]
                    .ok_or_else(|| format!("missing vram expert entry ml={ml} eid={eid}"))?;
                let (mut pg, mut pu, mut psq, mut po) = (
                    g_base + (local_off * HY4_D * 4) as u64,
                    u_base + (local_off * HY4_D * 4) as u64,
                    base + ge.dev_offset as u64,
                    h_base + (p_off * HY4_D * 4) as u64,
                );
                let (mut n_i, mut dm, mut lim) =
                    ((mg * HY4_D) as i32, HY4_D as i32, swiglu_limit);
                // SAFETY: disjoint g/u slices and p_off..p_off+mg rows in d_mlp_h stay within allocated buffers.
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
        }

        self.quantize_q8_chunk(h_base, HY4_D, total_res_pairs, self.moe_hi)?;
        for &(eid, _, p_off) in &self.scratch_m1_eids {
            let ge = self.vram_experts[base_ml + eid]
                .ok_or_else(|| format!("missing vram expert entry ml={ml} eid={eid}"))?;
            let dn_fmt = sk_code_to_weight_fmt(ge.dn_code)?;
            let wd_ptr = base + (ge.dev_offset + ge.dn_off) as u64;
            let y_out = y_base + (p_off * HY4_D * 4) as u64;
            self.launch_gemv_q8_prepared_at(
                wd_ptr,
                dn_fmt,
                HY4_D,
                HY4_D,
                y_out,
                1,
                self.moe_hi,
                p_off,
            )?;
        }
        for &(eid, mg, p_off) in &self.scratch_m2_eids {
            let ge = self.vram_experts[base_ml + eid]
                .ok_or_else(|| format!("missing vram expert entry ml={ml} eid={eid}"))?;
            let dn_fmt = sk_code_to_weight_fmt(ge.dn_code)?;
            let wd_ptr = base + (ge.dev_offset + ge.dn_off) as u64;
            let y_out = y_base + (p_off * HY4_D * 4) as u64;
            self.launch_gemv_q8_prepared_at(
                wd_ptr,
                dn_fmt,
                HY4_D,
                HY4_D,
                y_out,
                mg,
                self.moe_hi,
                p_off,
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

    pub(super) fn dispatch_vcache_cmd(&mut self, cmd: VcachePromoteCmd) -> Result<u64, String> {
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
            bytes = bytes.saturating_add(self.dispatch_vcache_cmd(cmd)?);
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
            bytes = bytes.saturating_add(self.dispatch_vcache_cmd(cmd)?);
        }
        Ok(bytes)
    }
}
