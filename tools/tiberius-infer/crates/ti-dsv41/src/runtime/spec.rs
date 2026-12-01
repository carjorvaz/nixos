use std::ffi::c_void;
use std::time::Instant;

use ti_cuda::CudaEvent;
use ti_format::gguf::GgmlType;

use crate::dspark::DSPARK_CAPTURE_MAX_M;
use crate::kv::{DSV41_HEAD_DIM, DSV41_MAX_SPEC_M};

use super::{div_ceil, Dsv41Runtime};

impl Dsv41Runtime {
    pub fn forward_chunk_spec(
        &mut self,
        tokens: &[i32],
        history: &[i32],
        start_pos: usize,
    ) -> Result<Vec<f32>, String> {
        self.forward_chunk_spec_for_slot(0, tokens, history, start_pos)
    }

    pub fn forward_chunk_spec_for_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
        history: &[i32],
        start_pos: usize,
    ) -> Result<Vec<f32>, String> {
        if slot >= self.max_slots() {
            return Err(format!(
                "forward_chunk_spec_for_slot: slot {slot} out of range 0..{}",
                self.max_slots()
            ));
        }
        if tokens.is_empty() || tokens.len() > DSV41_MAX_SPEC_M {
            return Err(format!(
                "forward_chunk_spec: nt ({}) must be in 1..={DSV41_MAX_SPEC_M}",
                tokens.len()
            ));
        }
        let t_sv = Instant::now();
        let res = self
            .forward_chunk_impl_slot(slot, tokens, history, start_pos, true, true, true)?
            .ok_or_else(|| "forward_chunk_spec returned no logits".to_string());
        self.phase_telemetry.spec_verify_us = self
            .phase_telemetry
            .spec_verify_us
            .saturating_add(t_sv.elapsed().as_micros() as u64);
        res
    }

    pub fn rewind_kv_even(&mut self, new_seq_len: usize) -> Result<(), String> {
        self.rewind_kv_even_slot(0, new_seq_len)
    }

    pub fn rewind_kv_even_slot(&mut self, slot: usize, new_seq_len: usize) -> Result<(), String> {
        if slot >= self.max_slots() {
            return Err(format!(
                "rewind_kv_even_slot: slot {slot} out of range 0..{}",
                self.max_slots()
            ));
        }
        let cur_len = self.kv_slot(slot).seq_len;
        if new_seq_len > cur_len || (new_seq_len & 1) != 0 {
            return Err(format!(
                "invalid rewind_kv_even({new_seq_len}) for slot={slot} seq_len={cur_len}"
            ));
        }
        self.vcache.sync_copy_stream()?;
        self.poll_vcache_and_repack()?;
        let kv = if slot == 0 {
            &mut self.kv
        } else {
            &mut self.extra_kv[slot - 1]
        };
        kv.seq_len = new_seq_len;
        for b in &kv.state_kv_r2 {
            b.memset_zero_async(0, b.bytes(), &self.stream)?;
        }
        for b in &kv.state_score_r2 {
            b.memset_zero_async(0, b.bytes(), &self.stream)?;
        }
        Ok(())
    }

    pub fn commit_spec_kv(&mut self, start_pos: usize, new_seq_len: usize) -> Result<(), String> {
        self.commit_spec_kv_slot(0, start_pos, new_seq_len)
    }

    pub fn commit_spec_kv_slot(
        &mut self,
        slot: usize,
        start_pos: usize,
        new_seq_len: usize,
    ) -> Result<(), String> {
        if slot >= self.max_slots() {
            return Err(format!(
                "commit_spec_kv_slot: slot {slot} out of range 0..{}",
                self.max_slots()
            ));
        }
        let t_sv = Instant::now();
        let res = if slot == 0 {
            self.kv.commit_spec_kv(start_pos, new_seq_len, &self.stream)
        } else {
            self.extra_kv[slot - 1].commit_spec_kv(start_pos, new_seq_len, &self.stream)
        };
        self.phase_telemetry.spec_verify_us = self
            .phase_telemetry
            .spec_verify_us
            .saturating_add(t_sv.elapsed().as_micros() as u64);
        res
    }

    #[inline]
    pub fn output_weight_device_ptr(&self) -> u64 {
        self.weight_bufs[self.output_weight.buf_idx].as_device_ptr()
    }

    #[inline]
    pub fn output_weight_ty(&self) -> GgmlType {
        self.output_weight.ty
    }

    #[inline]
    pub fn output_weight_is_q8_0_soa(&self) -> bool {
        self.output_weight.is_q8_0_soa
    }

    pub fn enable_dspark_main_hidden_capture(&mut self, enable: bool) -> Result<(), String> {
        let was_enabled = self.dspark_main_hidden.is_some();
        if enable && !was_enabled {
            let bytes = DSPARK_CAPTURE_MAX_M * 3 * self.cfg.n_embd * 4;
            self.dspark_main_hidden = Some(self.ctx.alloc_bytes(bytes)?);
            self.invalidate_decode_graphs();
        } else if !enable && was_enabled {
            self.dspark_main_hidden = None;
            self.invalidate_decode_graphs();
        }
        Ok(())
    }

    pub fn dspark_main_hidden_device_ptr(&self) -> Option<u64> {
        self.dspark_main_hidden.as_ref().map(|b| b.as_device_ptr())
    }

    pub fn wait_external_event(&self, ev: &CudaEvent) -> Result<(), String> {
        self.stream.wait_event(ev)
    }

    pub(crate) fn take_preloaded_dspark_r4(
        &mut self,
        gguf_path: &std::path::Path,
    ) -> Option<crate::dspark::DsparkPreloadBundle> {
        let handle = self.dspark_r4_preload.take()?;
        let (loaded_path, bundle) = handle.join().ok()??;
        if loaded_path == gguf_path {
            Some(bundle)
        } else {
            None
        }
    }

    pub(crate) fn dspark_inject_scratch(&self) -> (u64, usize, u64, usize, u64, usize, u64, usize) {
        (
            self.w_f16_stage.as_device_ptr(),
            self.w_f16_stage.bytes(),
            self.x_f16_stage.as_device_ptr(),
            self.x_f16_stage.bytes(),
            self.cur_f32.as_device_ptr(),
            self.cur_f32.bytes(),
            self.dev_moe_out.as_device_ptr(),
            self.dev_moe_out.bytes(),
        )
    }

    pub fn download_dspark_main_hidden(&self, nt: usize) -> Result<Vec<f32>, String> {
        let buf = self
            .dspark_main_hidden
            .as_ref()
            .ok_or_else(|| "dspark_main_hidden capture is not enabled".to_string())?;
        if nt == 0 || nt > DSPARK_CAPTURE_MAX_M {
            return Err(format!(
                "download_dspark_main_hidden: nt={nt} out of range 1..={DSPARK_CAPTURE_MAX_M}"
            ));
        }
        let mut out = vec![0.0f32; nt * 3 * self.cfg.n_embd];
        buf.download_at_async(0, &mut out, &self.stream)?;
        self.stream.synchronize()?;
        Ok(out)
    }

    pub(super) fn launch_pool_mhc_mean(
        &self,
        inp_dev: u64,
        dst_dev: u64,
        nt: usize,
        slot_idx: usize,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let mut inp = inp_dev;
        let mut dst = dst_dev;
        let mut nt_i = nt as i32;
        let mut d_i = d as i32;
        let mut sl_i = slot_idx as i32;
        // SAFETY: device pointers and grid/block geometry match k_pool_mhc_mean kernel signature and allocated buffers.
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
        // SAFETY: caller supplies valid device pointers matching k_dspark_attn_bidir_swa kernel ABI and dimensions.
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
}
