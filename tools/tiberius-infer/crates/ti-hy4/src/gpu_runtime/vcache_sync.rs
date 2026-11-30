use std::ffi::c_void;

use ti_cpu::{SkCode, HY4_D};

use crate::vcache::VcachePromoteCmd;

use super::{sk_code_to_weight_fmt, Hy4GpuRuntime};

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
        } else {
            let copy_len = {
                let stage = slot.h_stage.as_mut_slice();
                let n = body.len().min(stage.len());
                stage[..n].copy_from_slice(&body[..n]);
                n
            };
            vram_buf.upload_at_async(
                cmd.dev_offset,
                &slot.h_stage.as_slice()[..copy_len],
                &self.stream_vprom,
            )?;
            copy_len
        };
        slot.ev_done.record(&self.stream_vprom)?;
        slot.pending = Some(cmd);
        Ok(uploaded as u64)
    }

    pub(super) fn schedule_vcache_decode_promotes(
        &mut self,
        ml: usize,
        max_swaps: usize,
    ) -> Result<u64, String> {
        self.poll_vcache_completions()?;
        let avail = self.free_vprom_slots().min(max_swaps);
        if avail == 0 {
            return Ok(0);
        }
        let cmds = {
            let arena = &self.weights.arena;
            self.vcache.plan_layer_promotions(
                ml,
                &self.scratch_layer_misses,
                &mut self.vram_experts,
                |l, e| {
                    arena
                        .expert(l, e)
                        .map(|(m, _)| (m.body_bytes, m.dn_off, m.gu_code, m.dn_code))
                },
                avail,
            )
        };
        let mut bytes = 0u64;
        for cmd in cmds {
            bytes = bytes.saturating_add(self.dispatch_vcache_cmd(cmd)?);
        }
        Ok(bytes)
    }

    pub(super) fn rebalance_vcache_prefill(&mut self) -> Result<u64, String> {
        self.poll_vcache_completions()?;
        let avail = self.free_vprom_slots();
        if avail == 0 {
            return Ok(0);
        }
        let cmds = {
            let arena = &self.weights.arena;
            self.vcache.plan_global_rebalance(
                &mut self.vram_experts,
                |l, e| {
                    arena
                        .expert(l, e)
                        .map(|(m, _)| (m.body_bytes, m.dn_off, m.gu_code, m.dn_code))
                },
                avail,
            )
        };
        let mut bytes = 0u64;
        for cmd in cmds {
            bytes = bytes.saturating_add(self.dispatch_vcache_cmd(cmd)?);
        }
        Ok(bytes)
    }
}
