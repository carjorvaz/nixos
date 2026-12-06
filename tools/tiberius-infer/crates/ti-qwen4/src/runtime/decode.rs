use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{fence, Ordering};
use std::time::Instant;

use ti_cuda::CudaStream;
use ti_format::gguf::GgmlType;

use crate::moe::DoorbellLayerSlot;
use crate::mtp::{argmax_and_top1_prob, MtpDraftResult};
use crate::ple::{ple_hash_histories, ple_hash_sequence};
use crate::runtime::cuda_graphs::{
    DecodeGraphKey, PHASE_BATCH_SEGS_DOORBELL, PHASE_BATCH_SEGS_FULL_RES, PHASE_FLAG_DFLASH2_TAPS,
    PHASE_FULL_RESIDENT_STEP, PHASE_GDN_AND_ROUTE, PHASE_MTP_DRAFT, PHASE_OUTPUT_HEAD,
    PHASE_QSA_POST, PHASE_QSA_PRE, PHASE_SHEXP, PHASE_WHOLE_TOKEN_DOORBELL,
};
use crate::runtime::{
    hc_di_needs_q8, ty_to_embed_code, ty_uses_f32_act, BatchSegDesc, BatchStepDesc,
    CompactLogitsRow, GdnBetaAlphaDev, GdnLayerDev, GdnQkvGateDev, MixerLayerDev, MoeGroupDesc,
    MoeTopKDesc, PleLayerDev, QsaLayerDev, Qwen4LayerDev, Qwen4Runtime, COMPACT_LOGITS_TOP_K,
    DECODE_BATCH_MAX, Q8_1_BLOCK_BYTES, QSA_DECODE_MAX_SPLITS, QSA_TOPK_MAX_CELLS,
    QSA_TOPK_SAMPLE_STEP_SMEM_BYTES,
};
use crate::state::SPEC_SHADOW_MAX_M;
use crate::vcache::{ExpertSlotPtrs, LayerExpertLayout, PcieAutoTracker};

enum LogitsOutput {
    Full(Vec<f32>),
    Compact(Vec<CompactLogitsRow>),
}

impl Qwen4Runtime {
    pub(crate) fn embed_tok_ids_dev_to_hc4(
        &self,
        m: usize,
        dst_res_hc: u64,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let ty_code = ty_to_embed_code(self.token_embd.ty)
            .ok_or_else(|| format!("unsupported token_embd quant {:?}", self.token_embd.ty))?;

        let tok_emb = self.scratch.tok_emb.as_device_ptr();
        {
            let mut tbl = self.token_embd.dptr();
            let mut ids = self.scratch.tok_ids.as_device_ptr();
            let mut out = tok_emb;
            let mut mi = m as i32;
            let mut di = d as i32;
            let mut tc = ty_code;
            let mut params = [
                &mut tbl as *mut u64 as *mut c_void,
                &mut ids as *mut u64 as *mut c_void,
                &mut out as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
                &mut tc as *mut i32 as *mut c_void,
            ];
            let grid_x = ((d + 255) / 256) as u32;
            // SAFETY: Argument types match k_embed_gather_rows_f32(W, tok_ids, out, M, D, ggml_ty) ABI.
            unsafe {
                self.k.embed_gather_rows_f32.launch(
                    (grid_x, m as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )?;
            }
        }
        let total = m * hc * d;
        let grid_x = ((total + 255) / 256) as u32;
        let mut src = tok_emb;
        let mut dst = dst_res_hc;
        let mut mi = m as i32;
        let mut di = d as i32;
        let mut hci = hc as i32;
        let mut params = [
            &mut src as *mut u64 as *mut c_void,
            &mut dst as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
            &mut hci as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_embed_repeat_hc4_f32 ABI.
        unsafe {
            self.k
                .embed_repeat_hc4_f32
                .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub(crate) fn embed_tokens_to_hc4(
        &self,
        tokens: &[i32],
        dst_res_hc: u64,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.scratch.tok_ids.upload_async(tokens, stream)?;
        self.embed_tok_ids_dev_to_hc4(tokens.len(), dst_res_hc, stream)
    }

    pub(crate) fn launch_ple_prefetch_seq(
        &mut self,
        slot_id: usize,
        new_tokens: &[i32],
    ) -> Result<bool, String> {
        let (Some(pcfg), Some(ptbl)) = (self.ple_cfg.as_ref(), self.ple_table.as_ref()) else {
            return Ok(false);
        };
        let t0 = Instant::now();
        let m = new_tokens.len();
        let d = self.cfg.n_embd;
        let hist = &self.slots[slot_id].token_history;
        let keep = pcfg.ngram_size.saturating_sub(1).min(hist.len());
        self.ple_window_buf.clear();
        self.ple_window_buf
            .extend_from_slice(&hist[hist.len() - keep..]);
        self.ple_window_buf.extend_from_slice(new_tokens);
        self.ple_row_ids_buf.resize(m * pcfg.n_heads, 0);
        ple_hash_sequence(pcfg, &self.ple_window_buf, keep, &mut self.ple_row_ids_buf);

        let host_bytes = self.scratch.h_ple_emb.as_mut_slice();
        // SAFETY: h_ple_emb is pinned host memory aligned to page boundary with len >= m * d * 4.
        let host_f32 = unsafe {
            core::slice::from_raw_parts_mut(host_bytes.as_mut_ptr() as *mut f32, m * d)
        };
        ptbl.gather_f32(&self.ple_row_ids_buf, host_f32, Some(self.cpu_pool))
            .map_err(|e| e.to_string())?;
        self.scratch.ple_emb.upload_at_async_raw(
            0,
            self.scratch.h_ple_emb.as_ptr(),
            m * d * 4,
            &self.stream_engram,
        )?;
        self.ev_engram_done.record(&self.stream_engram)?;
        self.stats.ple_us += t0.elapsed().as_micros() as u64;
        Ok(true)
    }

    pub(crate) fn prepare_ple_macro_host(
        &mut self,
        slot_id: usize,
        chunk: &[i32],
    ) -> Result<bool, String> {
        let (Some(pcfg), Some(ptbl)) = (self.ple_cfg.as_ref(), self.ple_table.as_ref()) else {
            return Ok(false);
        };
        let t0 = Instant::now();
        let m = chunk.len();
        let d = self.cfg.n_embd;
        let hist = &self.slots[slot_id].token_history;
        let keep = pcfg.ngram_size.saturating_sub(1).min(hist.len());
        self.ple_window_buf.clear();
        self.ple_window_buf
            .extend_from_slice(&hist[hist.len() - keep..]);
        self.ple_window_buf.extend_from_slice(chunk);
        self.ple_row_ids_buf.resize(m * pcfg.n_heads, 0);
        ple_hash_sequence(pcfg, &self.ple_window_buf, keep, &mut self.ple_row_ids_buf);

        let host_bytes = self.scratch.h_ple_emb.as_mut_slice();
        // SAFETY: h_ple_emb is pinned host memory aligned to page boundary with len >= m * d * 4.
        let host_f32 = unsafe {
            core::slice::from_raw_parts_mut(host_bytes.as_mut_ptr() as *mut f32, m * d)
        };
        ptbl.gather_f32(&self.ple_row_ids_buf, host_f32, Some(self.cpu_pool))
            .map_err(|e| e.to_string())?;
        self.stats.ple_us += t0.elapsed().as_micros() as u64;
        Ok(true)
    }

    pub(crate) fn upload_ple_subchunk(
        &self,
        sub0: usize,
        sub_m: usize,
        wait_compute: bool,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        if wait_compute {
            self.stream_engram.wait_event(&self.ev_compute_done)?;
        }
        // SAFETY: sub0 + sub_m <= PREFILL_CHUNK_MAX and h_ple_emb holds PREFILL_CHUNK_MAX * d * 4 bytes.
        let src_ptr = unsafe { self.scratch.h_ple_emb.as_ptr().add(sub0 * d * 4) };
        self.scratch.ple_emb.upload_at_async_raw(
            0,
            src_ptr,
            sub_m * d * 4,
            &self.stream_engram,
        )?;
        self.ev_engram_done.record(&self.stream_engram)
    }

    pub(crate) fn launch_ple_prefetch_batch(
        &mut self,
        slot_ids: &[usize],
        tokens: &[i32],
    ) -> Result<bool, String> {
        let (Some(pcfg), Some(ptbl)) = (self.ple_cfg.as_ref(), self.ple_table.as_ref()) else {
            return Ok(false);
        };
        let t0 = Instant::now();
        let m = tokens.len();
        let d = self.cfg.n_embd;
        let mut owned_hists: Vec<Vec<i32>> = Vec::with_capacity(m);
        let mut prior_by_slot: BTreeMap<usize, Vec<i32>> = BTreeMap::new();
        for (&sid, &tok) in slot_ids.iter().zip(tokens.iter()) {
            let hist = &self.slots[sid].token_history;
            let extra = prior_by_slot.entry(sid).or_default();
            let keep = pcfg.ngram_size.saturating_sub(1);
            let total_prev = hist.len() + extra.len();
            let take_prev = keep.min(total_prev);
            let mut v = Vec::with_capacity(take_prev + 1);
            let take_from_extra = take_prev.min(extra.len());
            let take_from_hist = take_prev - take_from_extra;
            if take_from_hist > 0 {
                v.extend_from_slice(&hist[hist.len() - take_from_hist..]);
            }
            if take_from_extra > 0 {
                v.extend_from_slice(&extra[extra.len() - take_from_extra..]);
            }
            v.push(tok);
            extra.push(tok);
            owned_hists.push(v);
        }
        let refs: Vec<&[i32]> = owned_hists.iter().map(Vec::as_slice).collect();
        let mut row_ids = vec![0u32; m * pcfg.n_heads];
        ple_hash_histories(pcfg, &refs, &mut row_ids);

        let host_bytes = self.scratch.h_ple_emb.as_mut_slice();
        // SAFETY: h_ple_emb is page-aligned pinned host memory with len >= m * d * 4.
        let host_f32 = unsafe {
            core::slice::from_raw_parts_mut(host_bytes.as_mut_ptr() as *mut f32, m * d)
        };
        ptbl.gather_f32(&row_ids, host_f32, Some(self.cpu_pool))
            .map_err(|e| e.to_string())?;
        self.scratch.ple_emb.upload_at_async_raw(
            0,
            self.scratch.h_ple_emb.as_ptr(),
            m * d * 4,
            &self.stream_engram,
        )?;
        self.ev_engram_done.record(&self.stream_engram)?;
        self.stats.ple_us += t0.elapsed().as_micros() as u64;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_ple_layer_inner(
        &self,
        ple: &PleLayerDev,
        slot_ids: &[usize],
        same_slot_seq: bool,
        res_hc: u64,
        m: usize,
        use_prefill_tc: bool,
        wait_engram: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let hc_dim = self.cfg.hc_dim();

        if wait_engram {
            stream.wait_event(&self.ev_engram_done)?;
        }
        let emb_f32 = self.scratch.ple_emb.as_device_ptr();
        let emb_q8 = self.scratch.ple_emb_q8.as_device_ptr();
        let x_f16 = self.scratch.x_f16.as_device_ptr();
        if !ty_uses_f32_act(ple.ple_key.ty) || !ty_uses_f32_act(ple.ple_value.ty) {
            self.launch_quantize_q8_1(emb_f32, emb_q8, m, d, stream)?;
        }
        if use_prefill_tc {
            self.launch_f32_to_f16(emb_f32, x_f16, m * d, stream)?;
            self.launch_linear_prefill(
                &ple.ple_key,
                emb_f32,
                emb_q8,
                x_f16,
                self.scratch.qkv_buf.as_device_ptr(),
                m,
                stream,
            )?;
            self.launch_linear_prefill(
                &ple.ple_value,
                emb_f32,
                emb_q8,
                x_f16,
                self.scratch.ple_val.as_device_ptr(),
                m,
                stream,
            )?;
        } else {
            self.launch_gemv(
                &ple.ple_key,
                emb_f32,
                emb_q8,
                self.scratch.qkv_buf.as_device_ptr(),
                m,
                stream,
            )?;
            self.launch_gemv(
                &ple.ple_value,
                emb_f32,
                emb_q8,
                self.scratch.ple_val.as_device_ptr(),
                m,
                stream,
            )?;
        }

        let gated = self.scratch.xn_f32.as_device_ptr();
        let normed = self.scratch.hc_gate.as_device_ptr();
        {
            let mut kr = self.scratch.qkv_buf.as_device_ptr();
            let mut rh = res_hc;
            let mut pv = self.scratch.ple_val.as_device_ptr();
            let mut wk = ple.ple_norm_key.as_device_ptr();
            let mut wq = ple.ple_norm_query.as_device_ptr();
            let mut wc = ple.ple_norm_conv.as_device_ptr();
            let mut go = gated;
            let mut no = normed;
            let mut mi = m as i32;
            let mut di = d as i32;
            let mut hci = hc as i32;
            let mut eps = self.cfg.rms_eps;
            let mut params = [
                &mut kr as *mut u64 as *mut c_void,
                &mut rh as *mut u64 as *mut c_void,
                &mut pv as *mut u64 as *mut c_void,
                &mut wk as *mut u64 as *mut c_void,
                &mut wq as *mut u64 as *mut c_void,
                &mut wc as *mut u64 as *mut c_void,
                &mut go as *mut u64 as *mut c_void,
                &mut no as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut eps as *mut f32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_ple_norm_dot_gate ABI.
            unsafe {
                self.k.ple_norm_dot_gate.launch(
                    ((m * hc) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )?;
            }
        }

        let grid_c = ((hc_dim + 255) / 256) as u32;
        if same_slot_seq {
            let sid = slot_ids[0];
            if m > 1 && m <= SPEC_SHADOW_MAX_M && !use_prefill_tc {
                if let Some(sh) = self.spec_shadow_ref(sid) {
                    if let Some(buf) = sh.ple_replay_normed.get(ple.ple_slot) {
                        buf.copy_from_dev_async(0, normed, m * hc_dim * 4, stream)?;
                    }
                }
            }
            let mut no = normed;
            let mut go = gated;
            let mut cw = ple.ple_conv1d.as_device_ptr();
            let mut hs = self.slots[sid].ple_conv_dptr(ple.ple_slot);
            let mut rh = res_hc;
            let mut mi = m as i32;
            let mut ch = hc_dim as i32;
            let mut params = [
                &mut no as *mut u64 as *mut c_void,
                &mut go as *mut u64 as *mut c_void,
                &mut cw as *mut u64 as *mut c_void,
                &mut hs as *mut u64 as *mut c_void,
                &mut rh as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ch as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_ple_dilated_conv_add ABI.
            unsafe {
                self.k
                    .ple_dilated_conv_add
                    .launch((grid_c, 1, 1), (256, 1, 1), 0, stream, &mut params)?;
            }
        } else {
            for (t, &sid) in slot_ids.iter().enumerate() {
                let off = (t * hc_dim * 4) as u64;
                let mut no = normed + off;
                let mut go = gated + off;
                let mut cw = ple.ple_conv1d.as_device_ptr();
                let mut hs = self.slots[sid].ple_conv_dptr(ple.ple_slot);
                let mut rh = res_hc + off;
                let mut mi = 1i32;
                let mut ch = hc_dim as i32;
                let mut params = [
                    &mut no as *mut u64 as *mut c_void,
                    &mut go as *mut u64 as *mut c_void,
                    &mut cw as *mut u64 as *mut c_void,
                    &mut hs as *mut u64 as *mut c_void,
                    &mut rh as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut ch as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_ple_dilated_conv_add ABI.
                unsafe {
                    self.k
                        .ple_dilated_conv_add
                        .launch((grid_c, 1, 1), (256, 1, 1), 0, stream, &mut params)?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn run_ple_layer(
        &self,
        ple: &PleLayerDev,
        slot_ids: &[usize],
        same_slot_seq: bool,
        res_hc: u64,
        m: usize,
        use_prefill_tc: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.run_ple_layer_inner(
            ple,
            slot_ids,
            same_slot_seq,
            res_hc,
            m,
            use_prefill_tc,
            true,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_gdn_decode(
        &self,
        gdn: &GdnLayerDev,
        slot_ids: &[usize],
        same_slot_seq: bool,
        x_f32: u64,
        x_q8: u64,
        out_f32: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let conv_ch = self.cfg.gdn_conv_ch();
        let val_dim = self.cfg.gdn_val_dim();
        let h_k = self.cfg.ssm_group_count;
        let h_v = self.cfg.ssm_time_step_rank;

        let (qkv_in_ptr, z_ptr) = match &gdn.qkv_gate {
            GdnQkvGateDev::Split { qkv, gate } => {
                let qp = self.scratch.qkv_buf.as_device_ptr();
                let zp = self.scratch.z_buf.as_device_ptr();
                self.launch_gemv(qkv, x_f32, x_q8, qp, m, stream)?;
                self.launch_gemv(gate, x_f32, x_q8, zp, m, stream)?;
                (qp, zp)
            }
            GdnQkvGateDev::Fused { qkv_gate } => {
                let raw = self.scratch.qkv_buf.as_device_ptr();
                self.launch_gemv(qkv_gate, x_f32, x_q8, raw, m, stream)?;
                if m == 1 {
                    (raw, raw + (conv_ch * 4) as u64)
                } else {
                    let q_dst = self.scratch.hc_gate.as_device_ptr();
                    let z_dst = self.scratch.z_buf.as_device_ptr();
                    self.launch_split_rows_f32(raw, q_dst, z_dst, m, conv_ch, val_dim, stream)?;
                    (q_dst, z_dst)
                }
            }
        };

        let (beta_raw_ptr, alpha_raw_ptr) = match &gdn.beta_alpha {
            GdnBetaAlphaDev::Split { beta, alpha } => {
                let bp = self.scratch.beta_raw.as_device_ptr();
                let ap = self.scratch.alpha_raw.as_device_ptr();
                self.launch_gemv(beta, x_f32, x_q8, bp, m, stream)?;
                self.launch_gemv(alpha, x_f32, x_q8, ap, m, stream)?;
                (bp, ap)
            }
            GdnBetaAlphaDev::Fused { beta_alpha } => {
                let raw = self.scratch.beta_alpha_raw.as_device_ptr();
                self.launch_gemv(beta_alpha, x_f32, x_q8, raw, m, stream)?;
                if m == 1 {
                    (raw, raw + (h_v * 4) as u64)
                } else {
                    let bp = self.scratch.beta_raw.as_device_ptr();
                    let ap = self.scratch.alpha_raw.as_device_ptr();
                    self.launch_split_rows_f32(raw, bp, ap, m, h_v, h_v, stream)?;
                    (bp, ap)
                }
            }
        };

        let qkv_silu = self.scratch.qkv_silu.as_device_ptr();
        let beta_p = self.scratch.beta.as_device_ptr();
        let g_p = self.scratch.g_decay.as_device_ptr();
        let gdn_o = self.scratch.gdn_o.as_device_ptr();
        let gdn_o_q8 = self.scratch.gdn_o_q8.as_device_ptr();

        if m == 1 && same_slot_seq {
            let sid = slot_ids[0];
            {
                let mut qi = qkv_in_ptr;
                let mut cw = gdn.ssm_conv1d.as_device_ptr();
                let mut cs = self.slots[sid].gdn_conv_dptr(gdn.gdn_slot);
                let mut qo = qkv_silu;
                let mut br = beta_raw_ptr;
                let mut ar = alpha_raw_ptr;
                let mut db = gdn.ssm_dt_bias.as_device_ptr();
                let mut sa = gdn.ssm_a.as_device_ptr();
                let mut bo = beta_p;
                let mut go = g_p;
                let mut hki = h_k as i32;
                let mut hvi = h_v as i32;
                let mut cc = conv_ch as i32;
                let mut eps = self.cfg.rms_eps;
                let mut p = [
                    &mut qi as *mut u64 as *mut c_void,
                    &mut cw as *mut u64 as *mut c_void,
                    &mut cs as *mut u64 as *mut c_void,
                    &mut qo as *mut u64 as *mut c_void,
                    &mut br as *mut u64 as *mut c_void,
                    &mut ar as *mut u64 as *mut c_void,
                    &mut db as *mut u64 as *mut c_void,
                    &mut sa as *mut u64 as *mut c_void,
                    &mut bo as *mut u64 as *mut c_void,
                    &mut go as *mut u64 as *mut c_void,
                    &mut hki as *mut i32 as *mut c_void,
                    &mut hvi as *mut i32 as *mut c_void,
                    &mut cc as *mut i32 as *mut c_void,
                    &mut eps as *mut f32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_gdn_conv1d_silu_l2_gates_m1 ABI.
                unsafe {
                    self.k.gdn_conv1d_silu_l2_gates_m1.launch(
                        ((2 * h_k + h_v + 1) as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            }
            {
                let mut qs = qkv_silu;
                let mut bo = beta_p;
                let mut go = g_p;
                let mut zi = z_ptr;
                let mut sn = gdn.ssm_norm.as_device_ptr();
                let mut sp = self.slots[sid].gdn_s_dptr(gdn.gdn_slot);
                let mut yf = gdn_o;
                let mut yq = gdn_o_q8;
                let mut hki = h_k as i32;
                let mut hvi = h_v as i32;
                let mut cc = conv_ch as i32;
                let mut eps = self.cfg.rms_eps;
                let mut p = [
                    &mut qs as *mut u64 as *mut c_void,
                    &mut bo as *mut u64 as *mut c_void,
                    &mut go as *mut u64 as *mut c_void,
                    &mut zi as *mut u64 as *mut c_void,
                    &mut sn as *mut u64 as *mut c_void,
                    &mut sp as *mut u64 as *mut c_void,
                    &mut yf as *mut u64 as *mut c_void,
                    &mut yq as *mut u64 as *mut c_void,
                    &mut hki as *mut i32 as *mut c_void,
                    &mut hvi as *mut i32 as *mut c_void,
                    &mut cc as *mut i32 as *mut c_void,
                    &mut eps as *mut f32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_gdn_step_norm_gate_q8_m1 ABI.
                unsafe {
                    self.k.gdn_step_norm_gate_q8_m1.launch(
                        (h_v as u32, 1, 1),
                        (512, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            }
            return self.launch_gemv(&gdn.ssm_out, gdn_o, gdn_o_q8, out_f32, 1, stream);
        }

        let grid_conv = ((conv_ch + 255) / 256) as u32;
        if same_slot_seq {
            let sid = slot_ids[0];
            if m > 1 && m <= SPEC_SHADOW_MAX_M {
                if let Some(sh) = self.spec_shadow_ref(sid) {
                    sh.gdn_replay_qkv_in[gdn.gdn_slot].copy_from_dev_async(
                        0,
                        qkv_in_ptr,
                        m * conv_ch * 4,
                        stream,
                    )?;
                    sh.gdn_replay_beta_raw[gdn.gdn_slot].copy_from_dev_async(
                        0,
                        beta_raw_ptr,
                        m * h_v * 4,
                        stream,
                    )?;
                    sh.gdn_replay_alpha_raw[gdn.gdn_slot].copy_from_dev_async(
                        0,
                        alpha_raw_ptr,
                        m * h_v * 4,
                        stream,
                    )?;
                }
            }
            let mut qi = qkv_in_ptr;
            let mut cw = gdn.ssm_conv1d.as_device_ptr();
            let mut cs = self.slots[sid].gdn_conv_dptr(gdn.gdn_slot);
            let mut qo = qkv_silu;
            let mut mi = m as i32;
            let mut cc = conv_ch as i32;
            let mut params = [
                &mut qi as *mut u64 as *mut c_void,
                &mut cw as *mut u64 as *mut c_void,
                &mut cs as *mut u64 as *mut c_void,
                &mut qo as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_conv1d_silu ABI.
            unsafe {
                self.k
                    .gdn_conv1d_silu
                    .launch((grid_conv, 1, 1), (256, 1, 1), 0, stream, &mut params)?;
            }
        } else {
            for (t, &sid) in slot_ids.iter().enumerate() {
                let off = (t * conv_ch * 4) as u64;
                let mut qi = qkv_in_ptr + off;
                let mut cw = gdn.ssm_conv1d.as_device_ptr();
                let mut cs = self.slots[sid].gdn_conv_dptr(gdn.gdn_slot);
                let mut qo = qkv_silu + off;
                let mut mi = 1i32;
                let mut cc = conv_ch as i32;
                let mut params = [
                    &mut qi as *mut u64 as *mut c_void,
                    &mut cw as *mut u64 as *mut c_void,
                    &mut cs as *mut u64 as *mut c_void,
                    &mut qo as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut cc as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_gdn_conv1d_silu ABI.
                unsafe {
                    self.k
                        .gdn_conv1d_silu
                        .launch((grid_conv, 1, 1), (256, 1, 1), 0, stream, &mut params)?;
                }
            }
        }

        {
            let mut qs = qkv_silu;
            let mut br = beta_raw_ptr;
            let mut ar = alpha_raw_ptr;
            let mut db = gdn.ssm_dt_bias.as_device_ptr();
            let mut sa = gdn.ssm_a.as_device_ptr();
            let mut bo = beta_p;
            let mut go = g_p;
            let mut mi = m as i32;
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut cc = conv_ch as i32;
            let mut eps = self.cfg.rms_eps;
            let mut params = [
                &mut qs as *mut u64 as *mut c_void,
                &mut br as *mut u64 as *mut c_void,
                &mut ar as *mut u64 as *mut c_void,
                &mut db as *mut u64 as *mut c_void,
                &mut sa as *mut u64 as *mut c_void,
                &mut bo as *mut u64 as *mut c_void,
                &mut go as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hki as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
                &mut eps as *mut f32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_l2norm_qk_and_gates ABI.
            unsafe {
                self.k.gdn_l2norm_qk_and_gates.launch(
                    ((2 * h_k + 1) as u32, m as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut params,
                )?;
            }
        }

        for t in 0..m {
            let sid = if same_slot_seq { slot_ids[0] } else { slot_ids[t] };
            let mut qs = qkv_silu;
            let mut bo = beta_p;
            let mut go = g_p;
            let mut sp = self.slots[sid].gdn_s_dptr(gdn.gdn_slot);
            let mut oo = gdn_o;
            let mut ti = t as i32;
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut cc = conv_ch as i32;
            let mut rm = 0i32;
            let mut params = [
                &mut qs as *mut u64 as *mut c_void,
                &mut bo as *mut u64 as *mut c_void,
                &mut go as *mut u64 as *mut c_void,
                &mut sp as *mut u64 as *mut c_void,
                &mut oo as *mut u64 as *mut c_void,
                &mut ti as *mut i32 as *mut c_void,
                &mut hki as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
                &mut rm as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_state_update_step ABI.
            unsafe {
                self.k.gdn_state_update_step.launch(
                    ((h_v * 4) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )?;
            }
        }

        {
            let mut oi = gdn_o;
            let mut zi = z_ptr;
            let mut sn = gdn.ssm_norm.as_device_ptr();
            let mut yf = gdn_o;
            let mut yq = gdn_o_q8;
            let mut mi = m as i32;
            let mut hvi = h_v as i32;
            let mut eps = self.cfg.rms_eps;
            let mut params = [
                &mut oi as *mut u64 as *mut c_void,
                &mut zi as *mut u64 as *mut c_void,
                &mut sn as *mut u64 as *mut c_void,
                &mut yf as *mut u64 as *mut c_void,
                &mut yq as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut eps as *mut f32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_gated_rmsnorm_q8_1 ABI.
            unsafe {
                self.k.gdn_gated_rmsnorm_q8_1.launch(
                    ((m * h_v) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut params,
                )?;
            }
        }

        self.launch_gemv(&gdn.ssm_out, gdn_o, gdn_o_q8, out_f32, m, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_qsa_prep_step(
        &self,
        qsa: &QsaLayerDev,
        slot_id: usize,
        d_step_ptr: u64,
        start_pos_fb: usize,
        q_full: u64,
        k_in: u64,
        v_in: u64,
        q_rot: u64,
        gate: u64,
        q_idx_raw: u64,
        k_idx_raw: u64,
        q_idx: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let h_q = self.cfg.n_head;
        let h_kv = self.cfg.n_head_kv;
        let head_d = self.cfg.n_embd_head_k;
        let kv_st = &self.slots[slot_id].qsa_kv;
        let mut qf = q_full;
        let mut ki = k_in;
        let mut vi = v_in;
        let mut qnw = qsa.attn_q_norm.as_device_ptr();
        let mut knw = qsa.attn_k_norm.as_device_ptr();
        let mut qo = q_rot;
        let mut go = gate;
        let mut vkv = kv_st.vram_ptr(qsa.qsa_slot);
        let mut hkv = kv_st.host_ptr(qsa.qsa_slot);
        let mut ptbl = kv_st
            .clock_layer(qsa.qsa_slot)
            .map_or(0u64, |c| c.page_table.as_device_ptr());
        let mut dsp = d_step_ptr;
        let mut mi = m as i32;
        let mut sp = start_pos_fb as i32;
        let mut hqi = h_q as i32;
        let mut hkvi = h_kv as i32;
        let mut hdi = head_d as i32;
        let mut nrot = self.cfg.n_rot as i32;
        let mut theta = self.cfg.rope_freq_base;
        let mut eps = self.cfg.rms_eps;
        let mut neox = 1i32;
        let mut kv_rot_i = if self.rt_cfg.kv_rot { 1i32 } else { 0i32 };
        let mut p1 = [
            &mut qf as *mut u64 as *mut c_void,
            &mut ki as *mut u64 as *mut c_void,
            &mut vi as *mut u64 as *mut c_void,
            &mut qnw as *mut u64 as *mut c_void,
            &mut knw as *mut u64 as *mut c_void,
            &mut qo as *mut u64 as *mut c_void,
            &mut go as *mut u64 as *mut c_void,
            &mut vkv as *mut u64 as *mut c_void,
            &mut hkv as *mut u64 as *mut c_void,
            &mut ptbl as *mut u64 as *mut c_void,
            &mut dsp as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut sp as *mut i32 as *mut c_void,
            &mut hqi as *mut i32 as *mut c_void,
            &mut hkvi as *mut i32 as *mut c_void,
            &mut hdi as *mut i32 as *mut c_void,
            &mut nrot as *mut i32 as *mut c_void,
            &mut theta as *mut f32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
            &mut neox as *mut i32 as *mut c_void,
            &mut kv_rot_i as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_qsa_prep_qkv_write_q8_step ABI.
        unsafe {
            self.k.qsa_prep_qkv_write_q8_step.launch(
                ((h_q + h_kv) as u32, m as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut p1,
            )?;
        }

        let mut qir = q_idx_raw;
        let mut kir = k_idx_raw;
        let mut iqn = qsa.idx_q_norm.as_device_ptr();
        let mut ikn = qsa.idx_k_norm.as_device_ptr();
        let mut ring = self.slots[slot_id].qsa_idx_raw_dptr(qsa.qsa_slot);
        let mut pool = self.slots[slot_id].qsa_idx_pool.as_device_ptr(qsa.qsa_slot);
        let mut qio = q_idx;
        let mut p2 = [
            &mut qir as *mut u64 as *mut c_void,
            &mut kir as *mut u64 as *mut c_void,
            &mut iqn as *mut u64 as *mut c_void,
            &mut ikn as *mut u64 as *mut c_void,
            &mut ring as *mut u64 as *mut c_void,
            &mut pool as *mut u64 as *mut c_void,
            &mut qio as *mut u64 as *mut c_void,
            &mut dsp as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut sp as *mut i32 as *mut c_void,
            &mut nrot as *mut i32 as *mut c_void,
            &mut theta as *mut f32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
            &mut neox as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_qsa_idx_prep_q_and_pool_k_step ABI.
        unsafe {
            self.k.qsa_idx_prep_q_and_pool_k_step.launch(
                (5, m as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut p2,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_qsa_clock_resolve_and_copy(
        &self,
        qsa_slot: usize,
        slot_id: usize,
        cell_ids_ptr: u64,
        d_step_ptr: u64,
        n_cells_in: usize,
        start_pos_fb: usize,
        n_q: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let Some(clk) = self.slots[slot_id].qsa_kv.clock_layer(qsa_slot) else {
            return Ok(());
        };
        {
            let mut pt = clk.page_table.as_device_ptr();
            let mut sb = clk.slot_block.as_device_ptr();
            let mut ss = clk.slot_stamp.as_device_ptr();
            let mut sr = clk.slot_ref.as_device_ptr();
            let mut mb = clk.miss_block.as_device_ptr();
            let mut ms = clk.miss_slot.as_device_ptr();
            let mut ctl = clk.ctl.as_device_ptr();
            let mut cid = cell_ids_ptr;
            let mut dsp = d_step_ptr;
            let mut ns = clk.n_slots as i32;
            let mut nci = n_cells_in as i32;
            let mut sp = start_pos_fb as i32;
            let mut nqi = n_q as i32;
            let mut p = [
                &mut pt as *mut u64 as *mut c_void,
                &mut sb as *mut u64 as *mut c_void,
                &mut ss as *mut u64 as *mut c_void,
                &mut sr as *mut u64 as *mut c_void,
                &mut mb as *mut u64 as *mut c_void,
                &mut ms as *mut u64 as *mut c_void,
                &mut ctl as *mut u64 as *mut c_void,
                &mut cid as *mut u64 as *mut c_void,
                &mut dsp as *mut u64 as *mut c_void,
                &mut ns as *mut i32 as *mut c_void,
                &mut nci as *mut i32 as *mut c_void,
                &mut sp as *mut i32 as *mut c_void,
                &mut nqi as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_kv_clock_resolve ABI.
            unsafe {
                self.k
                    .kv_clock_resolve
                    .launch((1, 1, 1), (1024, 1, 1), 0, stream, &mut p)?;
            }
        }
        {
            let mut hkv = clk.host_kv.as_device_ptr();
            let mut vkv = clk.vram_kv.as_device_ptr();
            let mut mb = clk.miss_block.as_device_ptr();
            let mut ms = clk.miss_slot.as_device_ptr();
            let mut ctl = clk.ctl.as_device_ptr();
            let mut pb = clk.page_bytes as i32;
            let mut p = [
                &mut hkv as *mut u64 as *mut c_void,
                &mut vkv as *mut u64 as *mut c_void,
                &mut mb as *mut u64 as *mut c_void,
                &mut ms as *mut u64 as *mut c_void,
                &mut ctl as *mut u64 as *mut c_void,
                &mut pb as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_kv_clock_copy ABI.
            unsafe {
                self.k
                    .kv_clock_copy
                    .launch((68, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_qsa_decode_reduce(
        &self,
        part_o: u64,
        part_ml: u64,
        gate_ptr: u64,
        out_f32_ptr: u64,
        out_q8_ptr: u64,
        n_splits: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let h_q = self.cfg.n_head;
        let q_rot_dim = h_q * self.cfg.n_embd_head_k;
        if !self.rt_cfg.kv_rot {
            let mut po = part_o;
            let mut pml = part_ml;
            let mut gp = gate_ptr;
            let mut of = out_f32_ptr;
            let mut oq = out_q8_ptr;
            let mut hqi = h_q as i32;
            let mut ns = n_splits as i32;
            let mut params = [
                &mut po as *mut u64 as *mut c_void,
                &mut pml as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut of as *mut u64 as *mut c_void,
                &mut oq as *mut u64 as *mut c_void,
                &mut hqi as *mut i32 as *mut c_void,
                &mut ns as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_split_reduce_gate_q8 ABI.
            return unsafe {
                self.k.qsa_split_reduce_gate_q8.launch(
                    (h_q as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )
            };
        }
        {
            let mut po = part_o;
            let mut pml = part_ml;
            let mut gp = 0u64;
            let mut of = out_f32_ptr;
            let mut oq = 0u64;
            let mut hqi = h_q as i32;
            let mut ns = n_splits as i32;
            let mut params = [
                &mut po as *mut u64 as *mut c_void,
                &mut pml as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut of as *mut u64 as *mut c_void,
                &mut oq as *mut u64 as *mut c_void,
                &mut hqi as *mut i32 as *mut c_void,
                &mut ns as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_split_reduce_gate_q8(gate=0, out_q8=0) ABI.
            unsafe {
                self.k.qsa_split_reduce_gate_q8.launch(
                    (h_q as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )?;
            }
        }
        self.launch_fwht256(out_f32_ptr, h_q, stream)?;
        {
            let mut of = out_f32_ptr;
            let mut gp = gate_ptr;
            let mut n = q_rot_dim as i32;
            let mut params = [
                &mut of as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut n as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_apply_gate_f32 ABI.
            unsafe {
                self.k.qsa_apply_gate_f32.launch(
                    (((q_rot_dim + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )?;
            }
        }
        if out_q8_ptr != 0 {
            self.launch_quantize_q8_1(out_f32_ptr, out_q8_ptr, 1, q_rot_dim, stream)?;
        }
        Ok(())
    }

    pub(crate) fn run_qsa_pos_attn_step_one(
        &self,
        qsa: &QsaLayerDev,
        slot_id: usize,
        d_step_ptr: u64,
        tok_idx: usize,
        record_spec: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let h_q = self.cfg.n_head;
        let h_kv = self.cfg.n_head_kv;
        let head_d = self.cfg.n_embd_head_k;
        let q_rot_dim = h_q * head_d;
        let q_full = self.scratch.qkv_buf.as_device_ptr() + (tok_idx * h_q * 2 * head_d * 4) as u64;
        let k_in = self.scratch.qsa_k.as_device_ptr() + (tok_idx * h_kv * head_d * 4) as u64;
        let v_in = self.scratch.qsa_v.as_device_ptr() + (tok_idx * h_kv * head_d * 4) as u64;
        let q_rot = self.scratch.qsa_q_rot.as_device_ptr();
        let gate = self.scratch.qsa_gate.as_device_ptr();
        let q_idx_raw = self.scratch.qsa_q_idx_raw.as_device_ptr() + (tok_idx * 512 * 4) as u64;
        let k_idx_raw = self.scratch.qsa_k_idx_raw.as_device_ptr() + (tok_idx * 128 * 4) as u64;
        let q_idx = self.scratch.qsa_q_idx.as_device_ptr();

        self.launch_qsa_prep_step(
            qsa,
            slot_id,
            d_step_ptr,
            0,
            q_full,
            k_in,
            v_in,
            q_rot,
            gate,
            q_idx_raw,
            k_idx_raw,
            q_idx,
            1,
            stream,
        )?;
        if record_spec && tok_idx < SPEC_SHADOW_MAX_M {
            if let Some(sh) = self.spec_shadow_ref(slot_id) {
                let k_bytes = self.cfg.indexer_key_length * 4;
                sh.qsa_replay_k_idx_raw[qsa.qsa_slot].copy_from_dev_async(
                    tok_idx * k_bytes,
                    k_idx_raw,
                    k_bytes,
                    stream,
                )?;
            }
        }

        let k_blk = (self.cfg.indexer_top_k / 4).min(512);
        let max_cells = k_blk * 4 + 3;
        let sc_a = self.scratch.qsa_idx_scores_a.as_device_ptr();
        let cells_p = self.scratch.qsa_cell_ids.as_device_ptr();
        let k_pool = self.slots[slot_id].qsa_idx_pool.as_device_ptr(qsa.qsa_slot);
        {
            let mut qp = q_idx;
            let mut kp = k_pool;
            let mut so = sc_a;
            let mut dsp = d_step_ptr;
            let mut p = [
                &mut qp as *mut u64 as *mut c_void,
                &mut kp as *mut u64 as *mut c_void,
                &mut so as *mut u64 as *mut c_void,
                &mut dsp as *mut u64 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_score_blocks_step ABI.
            unsafe {
                self.k
                    .qsa_idx_score_blocks_step
                    .launch((128, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }
        {
            let mut sc = sc_a;
            let mut oc = cells_p;
            let mut dsp = d_step_ptr;
            let mut kb = k_blk as i32;
            let mut qfb = 0i32;
            let mut p = [
                &mut sc as *mut u64 as *mut c_void,
                &mut oc as *mut u64 as *mut c_void,
                &mut dsp as *mut u64 as *mut c_void,
                &mut kb as *mut i32 as *mut c_void,
                &mut qfb as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_topk_sample_step ABI.
            unsafe {
                self.k.qsa_idx_topk_sample_step.launch(
                    (1, 1, 1),
                    (256, 1, 1),
                    QSA_TOPK_SAMPLE_STEP_SMEM_BYTES,
                    stream,
                    &mut p,
                )?;
            }
        }

        self.launch_qsa_clock_resolve_and_copy(
            qsa.qsa_slot,
            slot_id,
            cells_p,
            d_step_ptr,
            max_cells,
            0,
            1,
            stream,
        )?;

        let n_splits = QSA_DECODE_MAX_SPLITS;
        let part_o = self.scratch.qsa_part_o.as_device_ptr();
        let part_ml = self.scratch.qsa_part_ml.as_device_ptr();
        let kv_base = self.slots[slot_id].qsa_kv.as_device_ptr(qsa.qsa_slot);
        let host_kv = self.slots[slot_id].qsa_kv.host_ptr(qsa.qsa_slot);
        let ptbl = self.slots[slot_id]
            .qsa_kv
            .clock_layer(qsa.qsa_slot)
            .map_or(0u64, |c| c.page_table.as_device_ptr());
        {
            let mut qp = q_rot;
            let mut kvp = kv_base;
            let mut hkvp = host_kv;
            let mut ptp = ptbl;
            let mut cp = cells_p;
            let mut dsp = d_step_ptr;
            let mut po = part_o;
            let mut pml = part_ml;
            let mut hqi = h_q as i32;
            let mut hkvi = h_kv as i32;
            let mut nc = max_cells as i32;
            let mut ns = n_splits as i32;
            let mut p = [
                &mut qp as *mut u64 as *mut c_void,
                &mut kvp as *mut u64 as *mut c_void,
                &mut hkvp as *mut u64 as *mut c_void,
                &mut ptp as *mut u64 as *mut c_void,
                &mut cp as *mut u64 as *mut c_void,
                &mut dsp as *mut u64 as *mut c_void,
                &mut po as *mut u64 as *mut c_void,
                &mut pml as *mut u64 as *mut c_void,
                &mut hqi as *mut i32 as *mut c_void,
                &mut hkvi as *mut i32 as *mut c_void,
                &mut nc as *mut i32 as *mut c_void,
                &mut ns as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_decode_q8_gqa_splitk ABI.
            unsafe {
                self.k.qsa_decode_q8_gqa_splitk.launch(
                    (h_kv as u32, n_splits as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        let attn_o = self.scratch.gdn_o.as_device_ptr() + (tok_idx * q_rot_dim * 4) as u64;
        let attn_o_q8 = if ty_uses_f32_act(qsa.attn_output.ty) {
            0u64
        } else {
            self.scratch.gdn_o_q8.as_device_ptr()
                + (tok_idx * (q_rot_dim / 32) * Q8_1_BLOCK_BYTES) as u64
        };
        self.finish_qsa_decode_reduce(part_o, part_ml, gate, attn_o, attn_o_q8, n_splits, stream)
    }

    pub(crate) fn run_qsa_pos_attn_step(
        &self,
        qsa: &QsaLayerDev,
        slot_id: usize,
        d_step_ptr: u64,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.run_qsa_pos_attn_step_one(qsa, slot_id, d_step_ptr, 0, false, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_qsa_sparse_decode_one(
        &self,
        qsa: &QsaLayerDev,
        slot_id: usize,
        q_rot_ptr: u64,
        gate_ptr: u64,
        q_idx_ptr: u64,
        out_f32_ptr: u64,
        out_q8_ptr: u64,
        q_pos: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let h_q = self.cfg.n_head;
        let h_kv = self.cfg.n_head_kv;
        let kv_base = self.slots[slot_id].qsa_kv.as_device_ptr(qsa.qsa_slot);
        let host_kv = self.slots[slot_id].qsa_kv.host_ptr(qsa.qsa_slot);
        let ptbl = self.slots[slot_id]
            .qsa_kv
            .clock_layer(qsa.qsa_slot)
            .map_or(0u64, |c| c.page_table.as_device_ptr());
        let k_pool = self.slots[slot_id].qsa_idx_pool.as_device_ptr(qsa.qsa_slot);
        let n_kv = q_pos + 1;

        let (cell_ids_ptr, n_cells) = if n_kv <= QSA_TOPK_MAX_CELLS {
            self.launch_qsa_clock_resolve_and_copy(
                qsa.qsa_slot,
                slot_id,
                0,
                0,
                0,
                q_pos,
                1,
                stream,
            )?;
            (0u64, n_kv)
        } else {
            let n_blocks = n_kv / 4;
            let k_blk = (self.cfg.indexer_top_k / 4).min(512);
            let sc_a = self.scratch.qsa_idx_scores_a.as_device_ptr();
            let cells_p = self.scratch.qsa_cell_ids.as_device_ptr();
            {
                let mut qp = q_idx_ptr;
                let mut kp = k_pool;
                let mut so = sc_a;
                let mut nb = n_blocks as i32;
                let mut qp_i = q_pos as i32;
                let mut params = [
                    &mut qp as *mut u64 as *mut c_void,
                    &mut kp as *mut u64 as *mut c_void,
                    &mut so as *mut u64 as *mut c_void,
                    &mut nb as *mut i32 as *mut c_void,
                    &mut qp_i as *mut i32 as *mut c_void,
                ];
                let grid_x = ((n_blocks + 7) / 8) as u32;
                // SAFETY: Argument types match k_qsa_idx_score_blocks ABI.
                unsafe {
                    self.k.qsa_idx_score_blocks.launch(
                        (grid_x, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut params,
                    )?;
                }
            }
            {
                let mut sc = sc_a;
                let mut oc = cells_p;
                let mut dsp = 0u64;
                let mut kb = k_blk as i32;
                let mut qfb = q_pos as i32;
                let mut p = [
                    &mut sc as *mut u64 as *mut c_void,
                    &mut oc as *mut u64 as *mut c_void,
                    &mut dsp as *mut u64 as *mut c_void,
                    &mut kb as *mut i32 as *mut c_void,
                    &mut qfb as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_idx_topk_sample_step ABI.
                unsafe {
                    self.k.qsa_idx_topk_sample_step.launch(
                        (1, 1, 1),
                        (256, 1, 1),
                        QSA_TOPK_SAMPLE_STEP_SMEM_BYTES,
                        stream,
                        &mut p,
                    )?;
                }
            }
            let max_c = k_blk * 4 + 3;
            self.launch_qsa_clock_resolve_and_copy(
                qsa.qsa_slot,
                slot_id,
                cells_p,
                0,
                max_c,
                q_pos,
                1,
                stream,
            )?;
            (cells_p, max_c)
        };

        let n_splits = if n_cells >= 1024 {
            QSA_DECODE_MAX_SPLITS
        } else if n_cells >= 256 {
            16usize
        } else if n_cells >= 64 {
            4usize
        } else {
            1usize
        };
        let part_o = self.scratch.qsa_part_o.as_device_ptr();
        let part_ml = self.scratch.qsa_part_ml.as_device_ptr();
        if h_q / h_kv <= 16 {
            let mut qp = q_rot_ptr;
            let mut kvp = kv_base;
            let mut hkvp = host_kv;
            let mut ptp = ptbl;
            let mut cp = cell_ids_ptr;
            let mut dsp = 0u64;
            let mut po = part_o;
            let mut pml = part_ml;
            let mut hqi = h_q as i32;
            let mut hkvi = h_kv as i32;
            let mut nc = n_cells as i32;
            let mut ns = n_splits as i32;
            let mut params = [
                &mut qp as *mut u64 as *mut c_void,
                &mut kvp as *mut u64 as *mut c_void,
                &mut hkvp as *mut u64 as *mut c_void,
                &mut ptp as *mut u64 as *mut c_void,
                &mut cp as *mut u64 as *mut c_void,
                &mut dsp as *mut u64 as *mut c_void,
                &mut po as *mut u64 as *mut c_void,
                &mut pml as *mut u64 as *mut c_void,
                &mut hqi as *mut i32 as *mut c_void,
                &mut hkvi as *mut i32 as *mut c_void,
                &mut nc as *mut i32 as *mut c_void,
                &mut ns as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_decode_q8_gqa_splitk ABI.
            unsafe {
                self.k.qsa_decode_q8_gqa_splitk.launch(
                    (h_kv as u32, n_splits as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )?;
            }
        } else {
            let mut qp = q_rot_ptr;
            let mut kvp = kv_base;
            let mut cp = cell_ids_ptr;
            let mut po = part_o;
            let mut pml = part_ml;
            let mut hqi = h_q as i32;
            let mut hkvi = h_kv as i32;
            let mut nc = n_cells as i32;
            let mut ns = n_splits as i32;
            let mut params = [
                &mut qp as *mut u64 as *mut c_void,
                &mut kvp as *mut u64 as *mut c_void,
                &mut cp as *mut u64 as *mut c_void,
                &mut po as *mut u64 as *mut c_void,
                &mut pml as *mut u64 as *mut c_void,
                &mut hqi as *mut i32 as *mut c_void,
                &mut hkvi as *mut i32 as *mut c_void,
                &mut nc as *mut i32 as *mut c_void,
                &mut ns as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_decode_q8_splitk ABI.
            unsafe {
                self.k.qsa_decode_q8_splitk.launch(
                    (h_q as u32, n_splits as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )?;
            }
        }
        self.finish_qsa_decode_reduce(
            part_o,
            part_ml,
            gate_ptr,
            out_f32_ptr,
            out_q8_ptr,
            n_splits,
            stream,
        )
    }

    pub(crate) fn launch_qsa_qkv_proj(
        &self,
        qsa: &QsaLayerDev,
        x_f32: u64,
        x_q8: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let q_full = self.scratch.qkv_buf.as_device_ptr();
        let k_in = self.scratch.qsa_k.as_device_ptr();
        let v_in = self.scratch.qsa_v.as_device_ptr();
        let q_idx_raw = self.scratch.qsa_q_idx_raw.as_device_ptr();
        let k_idx_raw = self.scratch.qsa_k_idx_raw.as_device_ptr();
        self.launch_gemv(&qsa.attn_q, x_f32, x_q8, q_full, m, stream)?;
        self.launch_gemv(&qsa.attn_k, x_f32, x_q8, k_in, m, stream)?;
        self.launch_gemv(&qsa.attn_v, x_f32, x_q8, v_in, m, stream)?;
        self.launch_gemv(&qsa.idx_q_proj, x_f32, x_q8, q_idx_raw, m, stream)?;
        self.launch_gemv(&qsa.idx_k_proj, x_f32, x_q8, k_idx_raw, m, stream)
    }

    pub(crate) fn run_qsa_pos_attn(
        &self,
        qsa: &QsaLayerDev,
        slot_ids: &[usize],
        positions: &[usize],
        same_slot_seq: bool,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let h_q = self.cfg.n_head;
        let h_kv = self.cfg.n_head_kv;
        let head_d = self.cfg.n_embd_head_k;
        let q_rot_dim = h_q * head_d;
        let q_full = self.scratch.qkv_buf.as_device_ptr();
        let k_in = self.scratch.qsa_k.as_device_ptr();
        let v_in = self.scratch.qsa_v.as_device_ptr();
        let q_rot = self.scratch.qsa_q_rot.as_device_ptr();
        let gate = self.scratch.qsa_gate.as_device_ptr();
        let q_idx_raw = self.scratch.qsa_q_idx_raw.as_device_ptr();
        let k_idx_raw = self.scratch.qsa_k_idx_raw.as_device_ptr();
        let q_idx = self.scratch.qsa_q_idx.as_device_ptr();

        let launch_prep_for = |t0: usize, cnt: usize, sid: usize, start_pos: usize| -> Result<(), String> {
            self.launch_qsa_prep_step(
                qsa,
                sid,
                0,
                start_pos,
                q_full + (t0 * h_q * 2 * head_d * 4) as u64,
                k_in + (t0 * h_kv * head_d * 4) as u64,
                v_in + (t0 * h_kv * head_d * 4) as u64,
                q_rot + (t0 * q_rot_dim * 4) as u64,
                gate + (t0 * q_rot_dim * 4) as u64,
                q_idx_raw + (t0 * 512 * 4) as u64,
                k_idx_raw + (t0 * 128 * 4) as u64,
                q_idx + (t0 * 512 * 4) as u64,
                cnt,
                stream,
            )
        };

        if same_slot_seq && m > 1 && m <= SPEC_SHADOW_MAX_M && self.spec_shadow_ref(slot_ids[0]).is_some() {
            let sid = slot_ids[0];
            let sh = self.spec_shadow_ref(sid).unwrap();
            let k_bytes = self.cfg.indexer_key_length * 4;
            sh.qsa_replay_k_idx_raw[qsa.qsa_slot].copy_from_dev_async(
                0,
                k_idx_raw,
                m * k_bytes,
                stream,
            )?;
            launch_prep_for(0, m, sid, positions[0])?;
        } else if same_slot_seq {
            launch_prep_for(0, m, slot_ids[0], positions[0])?;
        } else {
            for t in 0..m {
                launch_prep_for(t, 1, slot_ids[t], positions[t])?;
            }
        }

        let attn_o = self.scratch.gdn_o.as_device_ptr();
        let attn_o_q8 = self.scratch.gdn_o_q8.as_device_ptr();
        let o_q8_row_bytes = (q_rot_dim / 32) * Q8_1_BLOCK_BYTES;
        for t in 0..m {
            let sid = if same_slot_seq { slot_ids[0] } else { slot_ids[t] };
            let q_pos = positions[t];
            self.launch_qsa_sparse_decode_one(
                qsa,
                sid,
                q_rot + (t * q_rot_dim * 4) as u64,
                gate + (t * q_rot_dim * 4) as u64,
                q_idx + (t * 512 * 4) as u64,
                attn_o + (t * q_rot_dim * 4) as u64,
                attn_o_q8 + (t * o_q8_row_bytes) as u64,
                q_pos,
                stream,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_qsa_decode(
        &self,
        qsa: &QsaLayerDev,
        slot_ids: &[usize],
        positions: &[usize],
        same_slot_seq: bool,
        x_f32: u64,
        x_q8: u64,
        out_f32: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_qsa_qkv_proj(qsa, x_f32, x_q8, m, stream)?;
        self.run_qsa_pos_attn(qsa, slot_ids, positions, same_slot_seq, m, stream)?;
        let attn_o = self.scratch.gdn_o.as_device_ptr();
        let attn_o_q8 = self.scratch.gdn_o_q8.as_device_ptr();
        self.launch_gemv(&qsa.attn_output, attn_o, attn_o_q8, out_f32, m, stream)
    }

    pub(crate) fn launch_shexp(
        &self,
        layer: &Qwen4LayerDev,
        x_f32: u64,
        x_q8: u64,
        m: usize,
        use_prefill_tc: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_shexp_predeq(layer, x_f32, x_q8, m, use_prefill_tc, None, None, None, false, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_shexp_predeq(
        &self,
        layer: &Qwen4LayerDev,
        x_f32: u64,
        x_q8: u64,
        m: usize,
        use_prefill_tc: bool,
        pre_gate_f16: Option<u64>,
        pre_up_f16: Option<u64>,
        pre_down_f16: Option<u64>,
        x_f16_ready: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let ff_sh = self.cfg.n_ff_shexp;
        let x_f16 = self.scratch.x_f16.as_device_ptr();
        let sc = self.scratch.shexp_gate_sc.as_device_ptr();
        let sg = self.scratch.shexp_g.as_device_ptr();
        let su = self.scratch.shexp_u.as_device_ptr();
        let sm_q8 = self.scratch.shexp_mid_q8.as_device_ptr();
        let sout = self.scratch.shexp_out.as_device_ptr();

        if m > DECODE_BATCH_MAX
            && layer.ffn_gate_inp_shexp.n_rows == 1
            && matches!(
                layer.ffn_gate_inp_shexp.ty,
                GgmlType::F32 | GgmlType::BF16 | GgmlType::F16
            )
        {
            let func = match layer.ffn_gate_inp_shexp.ty {
                GgmlType::F32 => &self.k.dot_vec_f32,
                GgmlType::BF16 => &self.k.dot_vec_bf16,
                GgmlType::F16 => &self.k.dot_vec_f16,
                _ => unreachable!(),
            };
            let mut w = layer.ffn_gate_inp_shexp.dptr();
            let mut x = x_f32;
            let mut y = sc;
            let mut mi = m as i32;
            let mut ki = d as i32;
            let mut params = [
                &mut w as *mut u64 as *mut c_void,
                &mut x as *mut u64 as *mut c_void,
                &mut y as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_dot_vec_{f32,bf16,f16} ABI (8 tokens/CTA).
            unsafe {
                func.launch(
                    (((m + 7) / 8) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )?;
            }
        } else {
            self.launch_gemv(&layer.ffn_gate_inp_shexp, x_f32, x_q8, sc, m, stream)?;
        }
        if use_prefill_tc {
            if !x_f16_ready {
                self.launch_f32_to_f16(x_f32, x_f16, m * d, stream)?;
            }
            self.launch_linear_prefill_opt_f16(
                &layer.ffn_gate_shexp,
                pre_gate_f16,
                x_f32,
                x_q8,
                x_f16,
                sg,
                m,
                stream,
            )?;
            self.launch_linear_prefill_opt_f16(
                &layer.ffn_up_shexp,
                pre_up_f16,
                x_f32,
                x_q8,
                x_f16,
                su,
                m,
                stream,
            )?;
        } else {
            self.launch_gemv(&layer.ffn_gate_shexp, x_f32, x_q8, sg, m, stream)?;
            self.launch_gemv(&layer.ffn_up_shexp, x_f32, x_q8, su, m, stream)?;
        }

        if use_prefill_tc && m > DECODE_BATCH_MAX {
            self.launch_swiglu_f32_to_f16(sg, su, x_f16, m * ff_sh, stream)?;
            self.launch_linear_prefill_opt_f16(
                &layer.ffn_down_shexp,
                pre_down_f16,
                sg,
                sm_q8,
                x_f16,
                sout,
                m,
                stream,
            )
        } else {
            if ty_uses_f32_act(layer.ffn_down_shexp.ty) {
                let mut g_p = sg;
                let mut u_p = su;
                let mut o_p = sg;
                let mut n = (m * ff_sh) as i32;
                let mut p = [
                    &mut g_p as *mut u64 as *mut c_void,
                    &mut u_p as *mut u64 as *mut c_void,
                    &mut o_p as *mut u64 as *mut c_void,
                    &mut n as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_swiglu_f32 ABI.
                unsafe {
                    self.k.swiglu_f32.launch(
                        (((m * ff_sh + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            } else {
                let nb32 = ff_sh / 32;
                let grid_x = ((m * nb32 + 3) / 4) as u32;
                let mut g_p = sg;
                let mut u_p = su;
                let mut q_p = sm_q8;
                let mut mi = m as i32;
                let mut ffi = ff_sh as i32;
                let mut p = [
                    &mut g_p as *mut u64 as *mut c_void,
                    &mut u_p as *mut u64 as *mut c_void,
                    &mut q_p as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut ffi as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_swiglu_q8_1(gate, up, out_q8, rows, K) ABI.
                unsafe {
                    self.k
                        .swiglu_q8_1
                        .launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut p)?;
                }
            }
            self.launch_gemv(&layer.ffn_down_shexp, sg, sm_q8, sout, m, stream)
        }
    }

    pub(crate) fn launch_moe_topk_soa16(
        &self,
        lay: &LayerExpertLayout,
        desc_ptr: u64,
        x_q8: u64,
        mid_q8: u64,
        tmp_down: u64,
        n_hits: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if n_hits == 0 {
            return Ok(());
        }
        let d = self.cfg.n_embd;
        let ff = self.cfg.n_ff_exp;
        let gu_tiles = (n_hits * (ff / 64)).min(256) as u32;
        let mut dp = desc_ptr;
        let mut xp = x_q8;
        let mut mp = mid_q8;
        let mut ffi = ff as i32;
        let mut di = d as i32;

        match lay.gate_ty {
            GgmlType::IQ4_XS | GgmlType::IQ4_NL | GgmlType::Q2_0 => {
                let func = match lay.gate_ty {
                    GgmlType::IQ4_XS => &self.k.moe_topk_iq4_xs_gu,
                    GgmlType::IQ4_NL => &self.k.moe_topk_iq4_nl_gu,
                    GgmlType::Q2_0 => &self.k.moe_topk_q2_0_gu,
                    _ => unreachable!(),
                };
                let mut p = [
                    &mut dp as *mut u64 as *mut c_void,
                    &mut xp as *mut u64 as *mut c_void,
                    &mut mp as *mut u64 as *mut c_void,
                    &mut ffi as *mut i32 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_topk_*_soa16_gu_q8 ABI.
                unsafe {
                    func.launch((gu_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }
            GgmlType::IQ3_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ2_S
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_XXS
            | GgmlType::IQ1_M => {
                let (func, gp_val) = match lay.gate_ty {
                    GgmlType::IQ3_S => (&self.k.moe_topk_iq3_s_gu, self.grids.iq3s_grid.as_device_ptr()),
                    GgmlType::IQ3_XXS => (&self.k.moe_topk_iq3_xxs_gu, self.grids.iq3xxs_grid.as_device_ptr()),
                    GgmlType::IQ2_S => (&self.k.moe_topk_iq2_s_gu, self.grids.iq2s_grid.as_device_ptr()),
                    GgmlType::IQ2_XS => (&self.k.moe_topk_iq2_xs_gu, self.grids.iq2xs_grid.as_device_ptr()),
                    GgmlType::IQ2_XXS => (&self.k.moe_topk_iq2_xxs_gu, self.grids.iq2xxs_grid.as_device_ptr()),
                    GgmlType::IQ1_M => (&self.k.moe_topk_iq1_m_gu, self.grids.iq1s_grid.as_device_ptr()),
                    _ => unreachable!(),
                };
                let mut gp = gp_val;
                let mut p = [
                    &mut dp as *mut u64 as *mut c_void,
                    &mut xp as *mut u64 as *mut c_void,
                    &mut mp as *mut u64 as *mut c_void,
                    &mut gp as *mut u64 as *mut c_void,
                    &mut ffi as *mut i32 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_topk_iq*_soa16_gu_q8(desc, X, mid, grid, ff, K) ABI.
                unsafe {
                    func.launch((gu_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }
            other => return Err(format!("unsupported SoA16 topk gate/up quant {other:?}")),
        }

        let dn_tiles = (n_hits * ((d + 127) / 128)).min(256) as u32;
        let mut tdp = tmp_down;
        match lay.down_ty {
            GgmlType::IQ4_XS | GgmlType::IQ4_NL | GgmlType::Q2_0 => {
                let func = match lay.down_ty {
                    GgmlType::IQ4_XS => &self.k.moe_topk_iq4_xs_dn,
                    GgmlType::IQ4_NL => &self.k.moe_topk_iq4_nl_dn,
                    GgmlType::Q2_0 => &self.k.moe_topk_q2_0_dn,
                    _ => unreachable!(),
                };
                let mut p = [
                    &mut dp as *mut u64 as *mut c_void,
                    &mut mp as *mut u64 as *mut c_void,
                    &mut tdp as *mut u64 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                    &mut ffi as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_topk_*_soa16_down_p4 ABI.
                unsafe {
                    func.launch((dn_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }
            GgmlType::IQ3_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ2_S
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_XXS
            | GgmlType::IQ1_M => {
                let (func, gp_val) = match lay.down_ty {
                    GgmlType::IQ3_S => (&self.k.moe_topk_iq3_s_dn, self.grids.iq3s_grid.as_device_ptr()),
                    GgmlType::IQ3_XXS => (&self.k.moe_topk_iq3_xxs_dn, self.grids.iq3xxs_grid.as_device_ptr()),
                    GgmlType::IQ2_S => (&self.k.moe_topk_iq2_s_dn, self.grids.iq2s_grid.as_device_ptr()),
                    GgmlType::IQ2_XS => (&self.k.moe_topk_iq2_xs_dn, self.grids.iq2xs_grid.as_device_ptr()),
                    GgmlType::IQ2_XXS => (&self.k.moe_topk_iq2_xxs_dn, self.grids.iq2xxs_grid.as_device_ptr()),
                    GgmlType::IQ1_M => (&self.k.moe_topk_iq1_m_dn, self.grids.iq1s_grid.as_device_ptr()),
                    _ => unreachable!(),
                };
                let mut gp = gp_val;
                let mut p = [
                    &mut dp as *mut u64 as *mut c_void,
                    &mut mp as *mut u64 as *mut c_void,
                    &mut tdp as *mut u64 as *mut c_void,
                    &mut gp as *mut u64 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                    &mut ffi as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_topk_iq*_soa16_down_p4(desc, mid, out, grid, N, K) ABI.
                unsafe {
                    func.launch((dn_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }
            other => return Err(format!("unsupported SoA16 topk down quant {other:?}")),
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_moe_grouped_soa16_raw(
        &self,
        lay: &LayerExpertLayout,
        groups_ptr: u64,
        x_q8: u64,
        mid_q8: u64,
        dst_out: u64,
        grid_groups: usize,
        nd_arg: i32,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if grid_groups == 0 {
            return Ok(());
        }
        let d = self.cfg.n_embd;
        let ff = self.cfg.n_ff_exp;
        let gu_tiles = (grid_groups * (ff / 64)).min(256) as u32;
        let mut gp_d = groups_ptr;
        let mut xp = x_q8;
        let mut mp = mid_q8;
        let mut nd = nd_arg;
        let mut ffi = ff as i32;
        let mut di = d as i32;

        match lay.gate_ty {
            GgmlType::IQ4_XS | GgmlType::IQ4_NL | GgmlType::Q2_0 => {
                let func = match lay.gate_ty {
                    GgmlType::IQ4_XS => &self.k.moe_grouped_iq4_xs_gu,
                    GgmlType::IQ4_NL => &self.k.moe_grouped_iq4_nl_gu,
                    GgmlType::Q2_0 => &self.k.moe_grouped_q2_0_gu,
                    _ => unreachable!(),
                };
                let mut p = [
                    &mut gp_d as *mut u64 as *mut c_void,
                    &mut xp as *mut u64 as *mut c_void,
                    &mut mp as *mut u64 as *mut c_void,
                    &mut nd as *mut i32 as *mut c_void,
                    &mut ffi as *mut i32 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_grouped_*_soa16_gu_q8(descs, X, mid, n_descs, ff, K) ABI.
                unsafe {
                    func.launch((gu_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }
            GgmlType::IQ3_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ2_S
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_XXS
            | GgmlType::IQ1_M => {
                let (func, grid_val) = match lay.gate_ty {
                    GgmlType::IQ3_S => (&self.k.moe_grouped_iq3_s_gu, self.grids.iq3s_grid.as_device_ptr()),
                    GgmlType::IQ3_XXS => (&self.k.moe_grouped_iq3_xxs_gu, self.grids.iq3xxs_grid.as_device_ptr()),
                    GgmlType::IQ2_S => (&self.k.moe_grouped_iq2_s_gu, self.grids.iq2s_grid.as_device_ptr()),
                    GgmlType::IQ2_XS => (&self.k.moe_grouped_iq2_xs_gu, self.grids.iq2xs_grid.as_device_ptr()),
                    GgmlType::IQ2_XXS => (&self.k.moe_grouped_iq2_xxs_gu, self.grids.iq2xxs_grid.as_device_ptr()),
                    GgmlType::IQ1_M => (&self.k.moe_grouped_iq1_m_gu, self.grids.iq1s_grid.as_device_ptr()),
                    _ => unreachable!(),
                };
                let mut gtp = grid_val;
                let mut p = [
                    &mut gp_d as *mut u64 as *mut c_void,
                    &mut xp as *mut u64 as *mut c_void,
                    &mut mp as *mut u64 as *mut c_void,
                    &mut gtp as *mut u64 as *mut c_void,
                    &mut nd as *mut i32 as *mut c_void,
                    &mut ffi as *mut i32 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_grouped_iq*_soa16_gu_q8(descs, X, mid, grid, n_descs, ff, K) ABI.
                unsafe {
                    func.launch((gu_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }
            other => return Err(format!("unsupported SoA16 grouped gate/up quant {other:?}")),
        }

        let dn_tiles = (grid_groups * ((d + 127) / 128)).min(256) as u32;
        let mut dstp = dst_out;
        match lay.down_ty {
            GgmlType::IQ4_XS | GgmlType::IQ4_NL | GgmlType::Q2_0 => {
                let func = match lay.down_ty {
                    GgmlType::IQ4_XS => &self.k.moe_grouped_iq4_xs_dn,
                    GgmlType::IQ4_NL => &self.k.moe_grouped_iq4_nl_dn,
                    GgmlType::Q2_0 => &self.k.moe_grouped_q2_0_dn,
                    _ => unreachable!(),
                };
                let mut p = [
                    &mut gp_d as *mut u64 as *mut c_void,
                    &mut mp as *mut u64 as *mut c_void,
                    &mut dstp as *mut u64 as *mut c_void,
                    &mut nd as *mut i32 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                    &mut ffi as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_grouped_*_soa16_down(descs, mid, dst, n_descs, N, K) ABI.
                unsafe {
                    func.launch((dn_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }
            GgmlType::IQ3_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ2_S
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_XXS
            | GgmlType::IQ1_M => {
                let (func, grid_val) = match lay.down_ty {
                    GgmlType::IQ3_S => (&self.k.moe_grouped_iq3_s_dn, self.grids.iq3s_grid.as_device_ptr()),
                    GgmlType::IQ3_XXS => (&self.k.moe_grouped_iq3_xxs_dn, self.grids.iq3xxs_grid.as_device_ptr()),
                    GgmlType::IQ2_S => (&self.k.moe_grouped_iq2_s_dn, self.grids.iq2s_grid.as_device_ptr()),
                    GgmlType::IQ2_XS => (&self.k.moe_grouped_iq2_xs_dn, self.grids.iq2xs_grid.as_device_ptr()),
                    GgmlType::IQ2_XXS => (&self.k.moe_grouped_iq2_xxs_dn, self.grids.iq2xxs_grid.as_device_ptr()),
                    GgmlType::IQ1_M => (&self.k.moe_grouped_iq1_m_dn, self.grids.iq1s_grid.as_device_ptr()),
                    _ => unreachable!(),
                };
                let mut gtp = grid_val;
                let mut p = [
                    &mut gp_d as *mut u64 as *mut c_void,
                    &mut mp as *mut u64 as *mut c_void,
                    &mut dstp as *mut u64 as *mut c_void,
                    &mut gtp as *mut u64 as *mut c_void,
                    &mut nd as *mut i32 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                    &mut ffi as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_grouped_iq*_soa16_down(descs, mid, dst, grid, n_descs, N, K) ABI.
                unsafe {
                    func.launch((dn_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }
            other => return Err(format!("unsupported SoA16 grouped down quant {other:?}")),
        }
        Ok(())
    }

    pub(crate) fn launch_moe_grouped_soa16(
        &self,
        lay: &LayerExpertLayout,
        groups_ptr: u64,
        x_q8: u64,
        mid_q8: u64,
        dst_out: u64,
        n_groups: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_moe_grouped_soa16_raw(
            lay,
            groups_ptr,
            x_q8,
            mid_q8,
            dst_out,
            n_groups,
            n_groups as i32,
            stream,
        )
    }

    pub(crate) fn launch_moe_raw_single_expert_add(
        &self,
        lay: &LayerExpertLayout,
        ptrs: ExpertSlotPtrs,
        weight: f32,
        x_f32: u64,
        x_q8: u64,
        dst_out: u64,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let ff = self.cfg.n_ff_exp;
        let g_p = self.scratch.moe_tmp_g.as_device_ptr();
        let u_p = self.scratch.moe_tmp_u.as_device_ptr();
        let m_q8 = self.scratch.moe_mid_q8.as_device_ptr();
        let dn_p = self.scratch.moe_tmp_down.as_device_ptr();

        self.launch_gemv_raw(ptrs.gate_ptr, lay.gate_ty, false, x_f32, x_q8, g_p, 1, ff, d, stream)?;
        self.launch_gemv_raw(ptrs.up_ptr, lay.up_ty, false, x_f32, x_q8, u_p, 1, ff, d, stream)?;
        if ty_uses_f32_act(lay.down_ty) {
            let mut gp = g_p;
            let mut up = u_p;
            let mut op = g_p;
            let mut n = ff as i32;
            let mut p = [
                &mut gp as *mut u64 as *mut c_void,
                &mut up as *mut u64 as *mut c_void,
                &mut op as *mut u64 as *mut c_void,
                &mut n as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_swiglu_f32 ABI.
            unsafe {
                self.k
                    .swiglu_f32
                    .launch((((ff + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        } else {
            let nb32 = ff / 32;
            let mut gp = g_p;
            let mut up = u_p;
            let mut qp = m_q8;
            let mut mi = 1i32;
            let mut ffi = ff as i32;
            let mut p = [
                &mut gp as *mut u64 as *mut c_void,
                &mut up as *mut u64 as *mut c_void,
                &mut qp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ffi as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_swiglu_q8_1(gate, up, out_q8, rows, K) ABI.
            unsafe {
                self.k.swiglu_q8_1.launch(
                    (((nb32 + 3) / 4) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        self.launch_gemv_raw(ptrs.down_ptr, lay.down_ty, false, g_p, m_q8, dn_p, 1, d, ff, stream)?;
        {
            let mut dp = dn_p;
            let mut w = weight;
            let mut n = d as i32;
            let mut p = [
                &mut dp as *mut u64 as *mut c_void,
                &mut w as *mut f32 as *mut c_void,
                &mut n as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_scale_inplace ABI.
            unsafe {
                self.k
                    .scale_inplace
                    .launch((((d + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }
        self.launch_add_inplace(dst_out, dn_p, d, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_moe_raw_fetch_single_add(
        &self,
        lay: &LayerExpertLayout,
        ptrs: ExpertSlotPtrs,
        weight: f32,
        x_f32: u64,
        x_q8: u64,
        dst_out: u64,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let ff = self.cfg.n_ff_exp;
        let g_p = self.scratch.prefill_exp_g.as_device_ptr();
        let u_p = self.scratch.prefill_exp_u.as_device_ptr();
        let m_q8 = self.scratch.prefill_exp_mid_f16.as_device_ptr();
        let dn_p = self.scratch.prefill_exp_dn.as_device_ptr();

        self.launch_gemv_raw(ptrs.gate_ptr, lay.gate_ty, false, x_f32, x_q8, g_p, 1, ff, d, stream)?;
        self.launch_gemv_raw(ptrs.up_ptr, lay.up_ty, false, x_f32, x_q8, u_p, 1, ff, d, stream)?;
        if ty_uses_f32_act(lay.down_ty) {
            let mut gp = g_p;
            let mut up = u_p;
            let mut op = g_p;
            let mut n = ff as i32;
            let mut p = [
                &mut gp as *mut u64 as *mut c_void,
                &mut up as *mut u64 as *mut c_void,
                &mut op as *mut u64 as *mut c_void,
                &mut n as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_swiglu_f32 ABI.
            unsafe {
                self.k
                    .swiglu_f32
                    .launch((((ff + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        } else {
            let nb32 = ff / 32;
            let mut gp = g_p;
            let mut up = u_p;
            let mut qp = m_q8;
            let mut mi = 1i32;
            let mut ffi = ff as i32;
            let mut p = [
                &mut gp as *mut u64 as *mut c_void,
                &mut up as *mut u64 as *mut c_void,
                &mut qp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ffi as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_swiglu_q8_1(gate, up, out_q8, rows, K) ABI.
            unsafe {
                self.k.swiglu_q8_1.launch(
                    (((nb32 + 3) / 4) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        self.launch_gemv_raw(ptrs.down_ptr, lay.down_ty, false, g_p, m_q8, dn_p, 1, d, ff, stream)?;
        {
            let mut dp = dn_p;
            let mut w = weight;
            let mut n = d as i32;
            let mut p = [
                &mut dp as *mut u64 as *mut c_void,
                &mut w as *mut f32 as *mut c_void,
                &mut n as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_scale_inplace ABI.
            unsafe {
                self.k
                    .scale_inplace
                    .launch((((d + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }
        self.launch_add_inplace(dst_out, dn_p, d, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_moe_route_to(
        &self,
        layer: &Qwen4LayerDev,
        x_f32: u64,
        x_q8: u64,
        dst_ids: u64,
        dst_wts: u64,
        m: usize,
        use_prefill_tc: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_moe_route_to_predeq(
            layer,
            x_f32,
            x_q8,
            dst_ids,
            dst_wts,
            m,
            use_prefill_tc,
            None,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_moe_route_to_predeq(
        &self,
        layer: &Qwen4LayerDev,
        x_f32: u64,
        x_q8: u64,
        dst_ids: u64,
        dst_wts: u64,
        m: usize,
        use_prefill_tc: bool,
        pre_gate_inp_f16: Option<u64>,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let rl = self.scratch.router_logits.as_device_ptr();
        if use_prefill_tc && m > DECODE_BATCH_MAX {
            let x_f16 = self.scratch.x_f16.as_device_ptr();
            self.launch_f32_to_f16(x_f32, x_f16, m * self.cfg.n_embd, stream)?;
            self.launch_linear_prefill_opt_f16(
                &layer.ffn_gate_inp,
                pre_gate_inp_f16,
                x_f32,
                x_q8,
                x_f16,
                rl,
                m,
                stream,
            )?;
        } else {
            self.launch_gemv(&layer.ffn_gate_inp, x_f32, x_q8, rl, m, stream)?;
        }
        let mut rlp = rl;
        let mut ids = dst_ids;
        let mut wts = dst_wts;
        let mut mi = m as i32;
        let mut ei = self.cfg.n_expert as i32;
        let mut ki = self.cfg.n_expert_used as i32;
        let mut params = [
            &mut rlp as *mut u64 as *mut c_void,
            &mut ids as *mut u64 as *mut c_void,
            &mut wts as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut ei as *mut i32 as *mut c_void,
            &mut ki as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_moe_route_softmax_topk ABI.
        unsafe {
            self.k
                .moe_route_softmax_topk
                .launch((m as u32, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub(crate) fn launch_moe_route(
        &self,
        layer: &Qwen4LayerDev,
        x_f32: u64,
        x_q8: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        self.launch_moe_route_to(
            layer,
            x_f32,
            x_q8,
            self.scratch.topk_ids.as_device_ptr(),
            self.scratch.topk_wts.as_device_ptr(),
            m,
            false,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_moe_full_resident_m1_gpu(
        &self,
        il: usize,
        layer: &Qwen4LayerDev,
        x_f32: u64,
        x_q8: u64,
        out_f32: u64,
        route_already_launched: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let k_top = self.cfg.n_expert_used;
        let lay = self.vcache.layouts[il];
        if !route_already_launched {
            self.launch_moe_route(layer, x_f32, x_q8, 1, stream)?;
        }
        self.launch_shexp(layer, x_f32, x_q8, 1, false, stream)?;

        let desc_p = self.scratch.moe_desc.as_device_ptr();
        {
            let mut ids = self.scratch.topk_ids.as_device_ptr();
            let mut wts = self.scratch.topk_wts.as_device_ptr();
            let mut gt = self.vcache.d_g_tables[il].as_device_ptr();
            let mut ut = self.vcache.d_u_tables[il].as_device_ptr();
            let mut dt = self.vcache.d_d_tables[il].as_device_ptr();
            let mut dp = desc_p;
            let mut ki = k_top as i32;
            let mut p = [
                &mut ids as *mut u64 as *mut c_void,
                &mut wts as *mut u64 as *mut c_void,
                &mut gt as *mut u64 as *mut c_void,
                &mut ut as *mut u64 as *mut c_void,
                &mut dt as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_moe_build_resident_topk_desc ABI.
            unsafe {
                self.k
                    .moe_build_resident_topk_desc
                    .launch((1, 1, 1), (32, 1, 1), 0, stream, &mut p)?;
            }
        }

        self.launch_moe_topk_soa16(
            &lay,
            desc_p,
            x_q8,
            self.scratch.moe_mid_q8.as_device_ptr(),
            self.scratch.moe_tmp_down.as_device_ptr(),
            k_top,
            stream,
        )?;
        self.scratch.block_out.memset_zero_async(0, d * 4, stream)?;
        {
            let mut dst = out_f32;
            let mut td = self.scratch.moe_tmp_down.as_device_ptr();
            let mut sh = self.scratch.shexp_out.as_device_ptr();
            let mut sc = self.scratch.shexp_gate_sc.as_device_ptr();
            let mut nh = k_top as i32;
            let mut n = d as i32;
            let mut p = [
                &mut dst as *mut u64 as *mut c_void,
                &mut td as *mut u64 as *mut c_void,
                &mut sh as *mut u64 as *mut c_void,
                &mut sc as *mut u64 as *mut c_void,
                &mut nh as *mut i32 as *mut c_void,
                &mut n as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_moe_reduce_add_shexp ABI.
            unsafe {
                self.k.moe_reduce_add_shexp.launch(
                    (((d + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_moe_full_resident_mt_gpu(
        &self,
        il: usize,
        layer: &Qwen4LayerDev,
        x_f32: u64,
        x_q8: u64,
        out_f32: u64,
        m: usize,
        route_already_launched: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let k_top = self.cfg.n_expert_used;
        let lay = self.vcache.layouts[il];
        if !route_already_launched {
            self.launch_moe_route(layer, x_f32, x_q8, m, stream)?;
        }
        self.launch_shexp(layer, x_f32, x_q8, m, false, stream)?;
        self.scratch
            .block_out
            .memset_zero_async(0, m * d * 4, stream)?;

        let groups_p = self.scratch.moe_groups.as_device_ptr();
        {
            let mut ids = self.scratch.topk_ids.as_device_ptr();
            let mut wts = self.scratch.topk_wts.as_device_ptr();
            let mut gt = self.vcache.d_g_tables[il].as_device_ptr();
            let mut ut = self.vcache.d_u_tables[il].as_device_ptr();
            let mut dt = self.vcache.d_d_tables[il].as_device_ptr();
            let mut gp = groups_p;
            let mut mi = m as i32;
            let mut ki = k_top as i32;
            let mut p = [
                &mut ids as *mut u64 as *mut c_void,
                &mut wts as *mut u64 as *mut c_void,
                &mut gt as *mut u64 as *mut c_void,
                &mut ut as *mut u64 as *mut c_void,
                &mut dt as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_moe_build_resident_groups ABI (256T parallel).
            unsafe {
                self.k
                    .moe_build_resident_groups
                    .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }
        self.launch_moe_grouped_soa16_raw(
            &lay,
            groups_p,
            x_q8,
            self.scratch.moe_mid_q8.as_device_ptr(),
            out_f32,
            m * k_top,
            -((m * k_top) as i32),
            stream,
        )?;
        let mut dst = out_f32;
        let mut sh = self.scratch.shexp_out.as_device_ptr();
        let mut sc = self.scratch.shexp_gate_sc.as_device_ptr();
        let mut mi = m as i32;
        let mut di = d as i32;
        let mut p = [
            &mut dst as *mut u64 as *mut c_void,
            &mut sh as *mut u64 as *mut c_void,
            &mut sc as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_shexp_gate_add_mt ABI.
        unsafe {
            self.k.shexp_gate_add_mt.launch(
                (((m * d + 255) / 256) as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut p,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_moe_hybrid_decode(
        &mut self,
        il: usize,
        x_f32: u64,
        x_q8: u64,
        out_f32: u64,
        m: usize,
        is_mtp: bool,
        route_already_launched: bool,
        use_shexp_graph: bool,
        slot_id: usize,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let k_top = self.cfg.n_expert_used;
        let lay = self.vcache.layouts[il];

        if self.vcache.full_resident && lay.gu_soa16 && lay.down_soa16 {
            let layer_ref = if is_mtp {
                self.mtp_block.as_ref().unwrap()
            } else {
                &self.layers[il]
            };
            if m == 1 {
                return self.run_moe_full_resident_m1_gpu(
                    il,
                    layer_ref,
                    x_f32,
                    x_q8,
                    out_f32,
                    route_already_launched,
                    &self.stream_compute,
                );
            }
            if m <= DECODE_BATCH_MAX && m * k_top <= 128 {
                return self.run_moe_full_resident_mt_gpu(
                    il,
                    layer_ref,
                    x_f32,
                    x_q8,
                    out_f32,
                    m,
                    route_already_launched,
                    &self.stream_compute,
                );
            }
        }

        if !route_already_launched {
            let layer_ref = if is_mtp {
                self.mtp_block.as_ref().unwrap()
            } else {
                &self.layers[il]
            };
            self.launch_moe_route(layer_ref, x_f32, x_q8, m, &self.stream_compute)?;
        }
        self.ev_compute_done.record(&self.stream_compute)?;
        self.stream_dma.wait_event(&self.ev_compute_done)?;

        {
            let ids_slice = self.scratch.h_router_ids.as_mut_slice();
            // SAFETY: h_router_ids is pinned and holds >= m * k_top i32 elements.
            let ids_i32 = unsafe {
                core::slice::from_raw_parts_mut(ids_slice.as_mut_ptr() as *mut i32, m * k_top)
            };
            self.scratch
                .topk_ids
                .download_at_async(0, ids_i32, &self.stream_dma)?;
            let wts_slice = self.scratch.h_router_wts.as_mut_slice();
            // SAFETY: h_router_wts is pinned and holds >= m * k_top f32 elements.
            let wts_f32 = unsafe {
                core::slice::from_raw_parts_mut(wts_slice.as_mut_ptr() as *mut f32, m * k_top)
            };
            self.scratch
                .topk_wts
                .download_at_async(0, wts_f32, &self.stream_dma)?;
            let x_slice = self.scratch.h_mixed_f32.as_mut_slice();
            // SAFETY: h_mixed_f32 is pinned and holds >= m * d f32 elements.
            let x_host = unsafe {
                core::slice::from_raw_parts_mut(x_slice.as_mut_ptr() as *mut f32, m * d)
            };
            self.scratch
                .mixed_f32
                .download_at_async(0, x_host, &self.stream_dma)?;
        }

        if use_shexp_graph && m == 1 && !is_mtp {
            let key = DecodeGraphKey {
                slot_id,
                layer: il,
                phase: PHASE_SHEXP,
                batch_m: 1,
            };
            if let Some(exec) = self.graphs.get(&key) {
                exec.launch(&self.stream_compute)?;
                self.stats.graph_launches += 1;
            } else {
                self.stream_compute.begin_capture()?;
                let cap_res = (|| -> Result<(), String> {
                    self.launch_shexp(
                        &self.layers[il],
                        x_f32,
                        x_q8,
                        1,
                        false,
                        &self.stream_compute,
                    )?;
                    self.scratch
                        .block_out
                        .memset_zero_async(0, d * 4, &self.stream_compute)
                })();
                if let Err(e) = cap_res {
                    let _ = self.stream_compute.end_capture_instantiate();
                    return Err(e);
                }
                let exec = self.stream_compute.end_capture_instantiate()?;
                exec.launch(&self.stream_compute)?;
                self.graphs.insert(key, exec);
                self.stats.graph_launches += 1;
            }
        } else {
            let layer_ref = if is_mtp {
                self.mtp_block.as_ref().unwrap()
            } else {
                &self.layers[il]
            };
            self.launch_shexp(layer_ref, x_f32, x_q8, m, false, &self.stream_compute)?;
            self.scratch
                .block_out
                .memset_zero_async(0, m * d * 4, &self.stream_compute)?;
        }

        self.stream_dma.synchronize()?;

        self.dec_ids.clear();
        {
            let s = self.scratch.h_router_ids.as_slice();
            // SAFETY: h_router_ids contains m * k_top valid i32 entries after sync.
            let src = unsafe { core::slice::from_raw_parts(s.as_ptr() as *const i32, m * k_top) };
            self.dec_ids.extend_from_slice(src);
        }
        self.dec_wts.clear();
        {
            let s = self.scratch.h_router_wts.as_slice();
            // SAFETY: h_router_wts contains m * k_top valid f32 entries after sync.
            let src = unsafe { core::slice::from_raw_parts(s.as_ptr() as *const f32, m * k_top) };
            self.dec_wts.extend_from_slice(src);
        }

        self.dec_cpu_jobs.clear();
        self.dec_gpu_hits_m1.clear();
        self.dec_missed_eids.clear();
        let mut gpu_hits_grouped: BTreeMap<usize, (ExpertSlotPtrs, Vec<(usize, f32)>)> =
            BTreeMap::new();

        for t in 0..m {
            for k in 0..k_top {
                let eid = self.dec_ids[t * k_top + k] as usize;
                let w = self.dec_wts[t * k_top + k];
                if let Some(ptrs) = self.vcache.lookup(il, eid) {
                    if m == 1 {
                        self.dec_gpu_hits_m1.push((ptrs, w));
                    } else {
                        gpu_hits_grouped
                            .entry(eid)
                            .or_insert_with(|| (ptrs, Vec::new()))
                            .1
                            .push((t, w));
                    }
                    continue;
                }
                self.dec_cpu_jobs.push((t, eid, w));
                if !self.dec_missed_eids.contains(&eid) {
                    self.dec_missed_eids.push(eid);
                }
            }
        }

        let mut pcie_jobs: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
        if !self.dec_cpu_jobs.is_empty() {
            let mut miss_groups: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
            for &(t, eid, w) in &self.dec_cpu_jobs {
                if let Some(entry) = miss_groups.iter_mut().find(|(e, _)| *e == eid) {
                    entry.1.push((t, w));
                } else {
                    miss_groups.push((eid, vec![(t, w)]));
                }
            }
            miss_groups.sort_unstable_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));
            let r4_active = self.cpu_moe.r4_store().is_some();
            let shared_cnt = if m >= 2 {
                miss_groups.iter().take_while(|(_, toks)| toks.len() >= 2).count()
            } else {
                miss_groups.len()
            };
            let n_pcie = if m == 1 && r4_active {
                0
            } else {
                self.vcache.pcie_auto.pcie_miss_count_for_m(
                    m,
                    shared_cnt,
                    self.rt_cfg.decode_pcie_auto && !self.deterministic,
                )
            };
            if n_pcie > 0 && n_pcie < miss_groups.len() {
                self.dec_cpu_jobs.clear();
                for (i, (eid, toks)) in miss_groups.into_iter().enumerate() {
                    if i < n_pcie {
                        pcie_jobs.push((eid, toks));
                    } else {
                        for (t, w) in toks {
                            self.dec_cpu_jobs.push((t, eid, w));
                        }
                    }
                }
            }
        }

        let has_cpu = !self.dec_cpu_jobs.is_empty();
        let cpu_miss_bytes = self.dec_cpu_jobs.len().saturating_mul(lay.slot_stride);
        let t_cpu0 = Instant::now();
        if has_cpu {
            let x_ptr = self.scratch.h_mixed_f32.as_ptr() as *const f32;
            let out_ptr = self.scratch.h_cpu_moe_out.as_mut_ptr() as *mut f32;
            let jobs_ptr = self.dec_cpu_jobs.as_ptr();
            let jobs_len = self.dec_cpu_jobs.len();
            // SAFETY: h_mixed_f32, dec_cpu_jobs, and h_cpu_moe_out remain live and untouched until finish_bg.
            let (x_slice, jobs_slice, out_slice) = unsafe {
                (
                    core::slice::from_raw_parts(x_ptr, m * d),
                    core::slice::from_raw_parts(jobs_ptr, jobs_len),
                    core::slice::from_raw_parts_mut(out_ptr, m * d),
                )
            };
            // SAFETY: jobs_slice, x_slice, and out_slice remain live until finish_bg below.
            unsafe {
                self.cpu_moe
                    .launch_layer_batch_bg(self.cpu_pool, il, x_slice, m, jobs_slice, out_slice);
            }
        }

        let mut pcie_staged: Vec<(usize, ExpertSlotPtrs, usize, Vec<(usize, f32)>)> = Vec::new();
        let t_pcie0 = Instant::now();
        if !pcie_jobs.is_empty() {
            let lyr = self.cpu_moe.layers[il];
            let r4_store = self.cpu_moe.r4_store();
            let dax_ok = self.rt_cfg.dax_dma
                && r4_store.is_none()
                && self
                    .dax_window
                    .ensure_layer_pinned(&self.ctx, &lyr, self.cfg.n_expert);
            let mut batch_buf: Vec<(usize, ExpertSlotPtrs)> = Vec::with_capacity(3);
            let mut idx = 0usize;
            while idx < pcie_jobs.len() {
                if dax_ok {
                    let eid = pcie_jobs[idx].0;
                    let toks = core::mem::take(&mut pcie_jobs[idx].1);
                    let (si, ptrs) = self.vcache.dma_ring.stage_expert_direct_dax(
                        &lyr,
                        &lay,
                        eid,
                        &self.stream_dma,
                    )?;
                    pcie_staged.push((si, ptrs, eid, toks));
                    idx += 1;
                } else {
                    let take = (pcie_jobs.len() - idx).min(3);
                    let mut eids = [0usize; 3];
                    for j in 0..take {
                        eids[j] = pcie_jobs[idx + j].0;
                    }
                    batch_buf.clear();
                    self.vcache.dma_ring.stage_experts_batch_r4(
                        il,
                        &lyr,
                        &lay,
                        &eids[..take],
                        &self.stream_dma,
                        r4_store.as_ref(),
                        None,
                        &mut batch_buf,
                    )?;
                    for j in 0..take {
                        let (si, ptrs) = batch_buf[j];
                        let eid = pcie_jobs[idx + j].0;
                        let toks = core::mem::take(&mut pcie_jobs[idx + j].1);
                        pcie_staged.push((si, ptrs, eid, toks));
                    }
                    idx += take;
                }
            }
            self.stats.pcie_dma_us += t_pcie0.elapsed().as_micros() as u64;
        }

        let t_gpu0 = Instant::now();
        if m == 1 {
            if !self.dec_gpu_hits_m1.is_empty() && lay.gu_soa16 && lay.down_soa16 {
                let mut desc = MoeTopKDesc::default();
                let n_hits = self.dec_gpu_hits_m1.len();
                desc.n_hits = n_hits as i32;
                for (i, &(ptrs, w)) in self.dec_gpu_hits_m1.iter().enumerate() {
                    desc.g_ptrs[i] = ptrs.gate_ptr;
                    desc.u_ptrs[i] = ptrs.up_ptr;
                    desc.d_ptrs[i] = ptrs.down_ptr;
                    desc.weights[i] = w;
                }
                let db = core::mem::size_of::<MoeTopKDesc>();
                // SAFETY: MoeTopKDesc is repr(C) POD matching device struct layout.
                let src_bytes = unsafe {
                    core::slice::from_raw_parts(&desc as *const MoeTopKDesc as *const u8, db)
                };
                self.scratch.h_moe_desc.as_mut_slice()[..db].copy_from_slice(src_bytes);
                self.scratch.moe_desc.upload_at_async_raw(
                    0,
                    self.scratch.h_moe_desc.as_ptr(),
                    db,
                    &self.stream_compute,
                )?;
                self.launch_moe_topk_soa16(
                    &lay,
                    self.scratch.moe_desc.as_device_ptr(),
                    x_q8,
                    self.scratch.moe_mid_q8.as_device_ptr(),
                    self.scratch.moe_tmp_down.as_device_ptr(),
                    n_hits,
                    &self.stream_compute,
                )?;
                let mut dst = out_f32;
                let mut td = self.scratch.moe_tmp_down.as_device_ptr();
                let mut sh = self.scratch.shexp_out.as_device_ptr();
                let mut sc = self.scratch.shexp_gate_sc.as_device_ptr();
                let mut nh = n_hits as i32;
                let mut n = d as i32;
                let mut p = [
                    &mut dst as *mut u64 as *mut c_void,
                    &mut td as *mut u64 as *mut c_void,
                    &mut sh as *mut u64 as *mut c_void,
                    &mut sc as *mut u64 as *mut c_void,
                    &mut nh as *mut i32 as *mut c_void,
                    &mut n as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_reduce_add_shexp ABI.
                unsafe {
                    self.k.moe_reduce_add_shexp.launch(
                        (((d + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream_compute,
                        &mut p,
                    )?;
                }
            } else {
                for i in 0..self.dec_gpu_hits_m1.len() {
                    let (ptrs, w) = self.dec_gpu_hits_m1[i];
                    self.launch_moe_raw_single_expert_add(
                        &lay,
                        ptrs,
                        w,
                        x_f32,
                        x_q8,
                        out_f32,
                        &self.stream_compute,
                    )?;
                }
                let mut dst = out_f32;
                let mut td = self.scratch.moe_tmp_down.as_device_ptr();
                let mut sh = self.scratch.shexp_out.as_device_ptr();
                let mut sc = self.scratch.shexp_gate_sc.as_device_ptr();
                let mut nh = 0i32;
                let mut n = d as i32;
                let mut p = [
                    &mut dst as *mut u64 as *mut c_void,
                    &mut td as *mut u64 as *mut c_void,
                    &mut sh as *mut u64 as *mut c_void,
                    &mut sc as *mut u64 as *mut c_void,
                    &mut nh as *mut i32 as *mut c_void,
                    &mut n as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_reduce_add_shexp ABI.
                unsafe {
                    self.k.moe_reduce_add_shexp.launch(
                        (((d + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream_compute,
                        &mut p,
                    )?;
                }
            }
        } else {
            if !gpu_hits_grouped.is_empty() && lay.gu_soa16 && lay.down_soa16 {
                let mut groups: Vec<MoeGroupDesc> = Vec::new();
                let mut mid_cur = 0i32;
                for (_, (ptrs, toks)) in &gpu_hits_grouped {
                    for chunk in toks.chunks(4) {
                        let mut gd = MoeGroupDesc {
                            gate_ptr: ptrs.gate_ptr,
                            up_ptr: ptrs.up_ptr,
                            down_ptr: ptrs.down_ptr,
                            m_cnt: chunk.len() as i32,
                            mid_base: mid_cur,
                            tok_ids: [0; 4],
                            weights: [0.0; 4],
                        };
                        for (i, &(t, w)) in chunk.iter().enumerate() {
                            gd.tok_ids[i] = t as i32;
                            gd.weights[i] = w;
                        }
                        mid_cur += chunk.len() as i32;
                        groups.push(gd);
                    }
                }
                let gbytes = groups.len() * core::mem::size_of::<MoeGroupDesc>();
                // SAFETY: MoeGroupDesc is repr(C) POD matching device struct layout.
                let src_b = unsafe {
                    core::slice::from_raw_parts(groups.as_ptr() as *const u8, gbytes)
                };
                self.scratch.h_moe_groups.as_mut_slice()[..gbytes].copy_from_slice(src_b);
                self.scratch.moe_groups.upload_at_async_raw(
                    0,
                    self.scratch.h_moe_groups.as_ptr(),
                    gbytes,
                    &self.stream_compute,
                )?;
                self.launch_moe_grouped_soa16(
                    &lay,
                    self.scratch.moe_groups.as_device_ptr(),
                    x_q8,
                    self.scratch.moe_mid_q8.as_device_ptr(),
                    out_f32,
                    groups.len(),
                    &self.stream_compute,
                )?;
            } else {
                let x_q8_stride = (d / 32) * Q8_1_BLOCK_BYTES;
                for (_, (ptrs, toks)) in &gpu_hits_grouped {
                    for &(t, w) in toks {
                        self.launch_moe_raw_single_expert_add(
                            &lay,
                            *ptrs,
                            w,
                            x_f32 + (t * d * 4) as u64,
                            x_q8 + (t * x_q8_stride) as u64,
                            out_f32 + (t * d * 4) as u64,
                            &self.stream_compute,
                        )?;
                    }
                }
            }
            let mut dst = out_f32;
            let mut sh = self.scratch.shexp_out.as_device_ptr();
            let mut sc = self.scratch.shexp_gate_sc.as_device_ptr();
            let mut mi = m as i32;
            let mut di = d as i32;
            let mut p = [
                &mut dst as *mut u64 as *mut c_void,
                &mut sh as *mut u64 as *mut c_void,
                &mut sc as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_shexp_gate_add_mt ABI.
            unsafe {
                self.k.shexp_gate_add_mt.launch(
                    (((m * d + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream_compute,
                    &mut p,
                )?;
            }
        }
        if !pcie_staged.is_empty() {
            let k_ref = &self.k;
            let ff_dim = self.cfg.n_ff_exp;
            let x_q8_stride = (d / 32) * Q8_1_BLOCK_BYTES;
            for &(si, ring_ptrs, eid, ref toks) in &pcie_staged {
                self.stream_compute
                    .wait_event(&self.vcache.dma_ring.dma_done_events[si])?;
                for &(t, w) in toks {
                    self.launch_moe_raw_single_expert_add(
                        &lay,
                        ring_ptrs,
                        w,
                        x_f32 + (t * d * 4) as u64,
                        x_q8 + (t * x_q8_stride) as u64,
                        out_f32 + (t * d * 4) as u64,
                        &self.stream_compute,
                    )?;
                }
                if self.vcache.can_promote_this_token() {
                    let _ = self.vcache.maybe_admit_from_ring_d2d(
                        il,
                        eid,
                        ring_ptrs.gate_ptr,
                        &self.stream_compute,
                        |_il, ptrs, l, st| {
                            Self::repack_expert_slot_soa16(k_ref, d, ff_dim, ptrs, l, st)
                        },
                    )?;
                }
                self.vcache
                    .dma_ring
                    .mark_ring_slot_done(si, &self.stream_compute)?;
            }
            let pcie_us = t_pcie0.elapsed().as_micros() as u64;
            self.vcache
                .pcie_auto
                .observe_pcie(pcie_staged.len().saturating_mul(lay.slot_stride), pcie_us);
        }
        self.stats.moe_gpu_us += t_gpu0.elapsed().as_micros() as u64;

        if has_cpu {
            self.cpu_moe.finish_bg(self.cpu_pool);
            let cpu_us = t_cpu0.elapsed().as_micros() as u64;
            self.stats.moe_cpu_us += cpu_us;
            self.vcache.pcie_auto.observe_cpu(cpu_miss_bytes, cpu_us);
            self.launch_add_inplace(
                out_f32,
                self.scratch.h_cpu_moe_out.as_device_ptr(),
                m * d,
                &self.stream_compute,
            )?;
        }

        if self.vcache.can_h2d_promote_this_token() && !self.dec_missed_eids.is_empty() {
            let lyr = self.cpu_moe.layers[il];
            let r4_store = self.cpu_moe.r4_store();
            let k_ref = &self.k;
            let ff_dim = self.cfg.n_ff_exp;
            for i in 0..self.dec_missed_eids.len() {
                if !self.vcache.can_h2d_promote_this_token() {
                    break;
                }
                let eid = self.dec_missed_eids[i];
                let _ = self.vcache.maybe_promote_r4(
                    il,
                    eid,
                    &lyr,
                    r4_store.as_deref(),
                    &self.stream_dma,
                    |_il, ptrs, l, st| Self::repack_expert_slot_soa16(k_ref, d, ff_dim, ptrs, l, st),
                    |_il, src_r4, dst_soa, l, st| {
                        Self::repack_expert_slot_r4_to_soa16(k_ref, d, ff_dim, src_r4, dst_soa, l, st)
                    },
                )?;
            }
            self.has_pending_promote = self.vcache.has_pending_promotes();
        }
        Ok(())
    }

    pub(crate) fn compute_final_logits(
        &mut self,
        res_hc: u64,
        m: usize,
    ) -> Result<Vec<f32>, String> {
        let vocab = self.vocab_size;
        let mf = self.scratch.mixed_f32.as_device_ptr();
        let mq = self.scratch.mixed_q8.as_device_ptr();
        let lp = self.scratch.logits.as_device_ptr();
        let can_graph = self.rt_cfg.use_cuda_graphs
            && m == 1
            && res_hc == self.scratch.res_hc.as_device_ptr();
        if can_graph {
            let key = DecodeGraphKey {
                slot_id: 0,
                layer: 0,
                phase: PHASE_OUTPUT_HEAD,
                batch_m: 1,
            };
            if let Some(exec) = self.graphs.get(&key) {
                exec.launch(&self.stream_compute)?;
                self.stats.graph_launches += 1;
            } else {
                self.stream_compute.begin_capture()?;
                let cap_res = (|| -> Result<(), String> {
                    self.launch_hc_head_mix(
                        res_hc,
                        self.output_hc_norm.as_device_ptr(),
                        &self.output_hc_down,
                        &self.output_hc_up,
                        mf,
                        mq,
                        1,
                        &self.stream_compute,
                    )?;
                    self.launch_gemv(&self.output_weight, mf, mq, lp, 1, &self.stream_compute)
                })();
                if let Err(e) = cap_res {
                    let _ = self.stream_compute.end_capture_instantiate();
                    return Err(e);
                }
                let exec = self.stream_compute.end_capture_instantiate()?;
                exec.launch(&self.stream_compute)?;
                self.graphs.insert(key, exec);
                self.stats.graph_launches += 1;
            }
        } else {
            self.launch_hc_head_mix(
                res_hc,
                self.output_hc_norm.as_device_ptr(),
                &self.output_hc_down,
                &self.output_hc_up,
                mf,
                mq,
                m,
                &self.stream_compute,
            )?;
            self.launch_gemv(&self.output_weight, mf, mq, lp, m, &self.stream_compute)?;
        }

        self.last_logits_m = m;
        let n = m * vocab;
        {
            let h_sl = self.scratch.h_logits.as_mut_slice();
            // SAFETY: h_logits is page-aligned pinned memory holding >= DECODE_BATCH_MAX * vocab f32 elements.
            let dst = unsafe { core::slice::from_raw_parts_mut(h_sl.as_mut_ptr() as *mut f32, n) };
            self.scratch
                .logits
                .download_at_async(0, dst, &self.stream_compute)?;
        }
        self.stream_compute.synchronize()?;
        let h_sl = self.scratch.h_logits.as_slice();
        // SAFETY: h_logits holds n valid f32 logits after stream_compute synchronization.
        let src = unsafe { core::slice::from_raw_parts(h_sl.as_ptr() as *const f32, n) };
        Ok(src.to_vec())
    }

    pub(crate) fn compute_final_logits_compact(
        &mut self,
        res_hc: u64,
        m: usize,
        inv_temps: &[f32],
    ) -> Result<Vec<CompactLogitsRow>, String> {
        let mf = self.scratch.mixed_f32.as_device_ptr();
        let mq = self.scratch.mixed_q8.as_device_ptr();
        let lp = self.scratch.logits.as_device_ptr();
        self.launch_hc_head_mix(
            res_hc,
            self.output_hc_norm.as_device_ptr(),
            &self.output_hc_down,
            &self.output_hc_up,
            mf,
            mq,
            m,
            &self.stream_compute,
        )?;
        self.launch_gemv(&self.output_weight, mf, mq, lp, m, &self.stream_compute)?;
        let mut desc = BatchStepDesc::default();
        desc.n_rows = m as i32;
        let mut need_k = 1i32;
        for (i, &it) in inv_temps.iter().take(m).enumerate() {
            desc.inv_temps[i] = it;
            if it > 0.0 {
                need_k = COMPACT_LOGITS_TOP_K as i32;
            }
        }
        desc.top_k_req = need_k;
        // SAFETY: m_batch_desc is page-aligned mapped-pinned memory sized for BatchStepDesc.
        unsafe {
            core::ptr::write_volatile(
                self.doorbell.m_batch_desc.as_mut_ptr() as *mut BatchStepDesc,
                desc,
            );
        }
        fence(Ordering::SeqCst);
        self.launch_compact_logits_topk64_z(m, &self.stream_compute)?;
        self.stream_compute.synchronize()?;
        self.last_logits_m = m;
        Ok(self.read_compact_logits_wire(m))
    }

    fn run_trunk_layers_decode(
        &mut self,
        slot_ids: &[usize],
        positions: &[usize],
        same_slot_seq: bool,
        m: usize,
        use_layer_graphs: bool,
    ) -> Result<(), String> {
        let n_layer = self.layers.len();
        let res_hc = self.scratch.res_hc.as_device_ptr();
        let xn_f32 = self.scratch.xn_f32.as_device_ptr();
        let xn_q8 = self.scratch.xn_q8.as_device_ptr();
        let mixed_f32 = self.scratch.mixed_f32.as_device_ptr();
        let mixed_q8 = self.scratch.mixed_q8.as_device_ptr();
        let hc_inj = self.scratch.hc_inj.as_device_ptr();
        let block_out = self.scratch.block_out.as_device_ptr();
        let sid0 = slot_ids[0];

        for il in 0..n_layer {
            if let Some(ple) = &self.layers[il].ple {
                self.run_ple_layer(
                    ple,
                    slot_ids,
                    same_slot_seq,
                    res_hc,
                    m,
                    false,
                    &self.stream_compute,
                )?;
            }

            let attn_q8 = if hc_di_needs_q8(&self.layers[il].hc_attn_di) {
                xn_q8
            } else {
                0u64
            };
            let ffn_q8 = if hc_di_needs_q8(&self.layers[il].hc_ffn_di) {
                xn_q8
            } else {
                0u64
            };
            if use_layer_graphs && m == 1 && same_slot_seq {
                let is_gdn = matches!(&self.layers[il].mixer, MixerLayerDev::Gdn(_));
                let fuse_prev_combine = il > 0 && self.layers[il].ple.is_none();
                let tap_flag = if self.capture_dflash2_taps {
                    PHASE_FLAG_DFLASH2_TAPS
                } else {
                    0
                };
                if is_gdn {
                    let key = DecodeGraphKey {
                        slot_id: sid0,
                        layer: il,
                        phase: PHASE_GDN_AND_ROUTE | tap_flag,
                        batch_m: 1,
                    };
                    if let Some(exec) = self.graphs.get(&key) {
                        exec.launch(&self.stream_compute)?;
                        self.stats.graph_launches += 1;
                    } else {
                        self.stream_compute.begin_capture()?;
                        let cap_res = (|| -> Result<(), String> {
                            if fuse_prev_combine {
                                self.launch_hc_combine_grouped_rmsnorm(
                                    res_hc,
                                    block_out,
                                    hc_inj,
                                    self.layers[il].hc_attn_norm.as_device_ptr(),
                                    xn_f32,
                                    attn_q8,
                                    1,
                                    &self.stream_compute,
                                )?;
                                self.launch_hc_mean_tap_if_needed(
                                    il - 1,
                                    res_hc,
                                    1,
                                    &self.stream_compute,
                                )?;
                            } else {
                                self.launch_hc_grouped_rmsnorm(
                                    res_hc,
                                    self.layers[il].hc_attn_norm.as_device_ptr(),
                                    xn_f32,
                                    attn_q8,
                                    1,
                                    &self.stream_compute,
                                )?;
                            }
                            self.launch_hc_mix_after_norm(
                                &self.layers[il].hc_attn_di,
                                &self.layers[il].hc_attn_up,
                                xn_f32,
                                xn_q8,
                                mixed_f32,
                                mixed_q8,
                                hc_inj,
                                1,
                                false,
                                &self.stream_compute,
                            )?;
                            if let MixerLayerDev::Gdn(gdn) = &self.layers[il].mixer {
                                self.run_gdn_decode(
                                    gdn,
                                    &[sid0],
                                    true,
                                    mixed_f32,
                                    mixed_q8,
                                    block_out,
                                    1,
                                    &self.stream_compute,
                                )?;
                            }
                            self.launch_hc_combine_grouped_rmsnorm(
                                res_hc,
                                block_out,
                                hc_inj,
                                self.layers[il].hc_ffn_norm.as_device_ptr(),
                                xn_f32,
                                ffn_q8,
                                1,
                                &self.stream_compute,
                            )?;
                            self.launch_hc_mix_after_norm(
                                &self.layers[il].hc_ffn_di,
                                &self.layers[il].hc_ffn_up,
                                xn_f32,
                                xn_q8,
                                mixed_f32,
                                mixed_q8,
                                hc_inj,
                                1,
                                false,
                                &self.stream_compute,
                            )?;
                            self.launch_moe_route(
                                &self.layers[il],
                                mixed_f32,
                                mixed_q8,
                                1,
                                &self.stream_compute,
                            )
                        })();
                        if let Err(e) = cap_res {
                            let _ = self.stream_compute.end_capture_instantiate();
                            return Err(e);
                        }
                        let exec = self.stream_compute.end_capture_instantiate()?;
                        exec.launch(&self.stream_compute)?;
                        self.graphs.insert(key, exec);
                        self.stats.graph_launches += 1;
                    }
                } else {
                    let key_pre = DecodeGraphKey {
                        slot_id: sid0,
                        layer: il,
                        phase: PHASE_QSA_PRE | tap_flag,
                        batch_m: 1,
                    };
                    if let Some(exec) = self.graphs.get(&key_pre) {
                        exec.launch(&self.stream_compute)?;
                        self.stats.graph_launches += 1;
                    } else {
                        self.stream_compute.begin_capture()?;
                        let cap_res = (|| -> Result<(), String> {
                            if fuse_prev_combine {
                                self.launch_hc_combine_grouped_rmsnorm(
                                    res_hc,
                                    block_out,
                                    hc_inj,
                                    self.layers[il].hc_attn_norm.as_device_ptr(),
                                    xn_f32,
                                    attn_q8,
                                    1,
                                    &self.stream_compute,
                                )?;
                                self.launch_hc_mean_tap_if_needed(
                                    il - 1,
                                    res_hc,
                                    1,
                                    &self.stream_compute,
                                )?;
                            } else {
                                self.launch_hc_grouped_rmsnorm(
                                    res_hc,
                                    self.layers[il].hc_attn_norm.as_device_ptr(),
                                    xn_f32,
                                    attn_q8,
                                    1,
                                    &self.stream_compute,
                                )?;
                            }
                            self.launch_hc_mix_after_norm(
                                &self.layers[il].hc_attn_di,
                                &self.layers[il].hc_attn_up,
                                xn_f32,
                                xn_q8,
                                mixed_f32,
                                mixed_q8,
                                hc_inj,
                                1,
                                false,
                                &self.stream_compute,
                            )?;
                            if let MixerLayerDev::Qsa(qsa) = &self.layers[il].mixer {
                                self.launch_qsa_qkv_proj(
                                    qsa,
                                    mixed_f32,
                                    mixed_q8,
                                    1,
                                    &self.stream_compute,
                                )?;
                            }
                            Ok(())
                        })();
                        if let Err(e) = cap_res {
                            let _ = self.stream_compute.end_capture_instantiate();
                            return Err(e);
                        }
                        let exec = self.stream_compute.end_capture_instantiate()?;
                        exec.launch(&self.stream_compute)?;
                        self.graphs.insert(key_pre, exec);
                        self.stats.graph_launches += 1;
                    }

                    if let MixerLayerDev::Qsa(qsa) = &self.layers[il].mixer {
                        self.run_qsa_pos_attn(
                            qsa,
                            slot_ids,
                            positions,
                            true,
                            1,
                            &self.stream_compute,
                        )?;
                    }

                    let key_post = DecodeGraphKey {
                        slot_id: sid0,
                        layer: il,
                        phase: PHASE_QSA_POST,
                        batch_m: 1,
                    };
                    if let Some(exec) = self.graphs.get(&key_post) {
                        exec.launch(&self.stream_compute)?;
                        self.stats.graph_launches += 1;
                    } else {
                        self.stream_compute.begin_capture()?;
                        let cap_res = (|| -> Result<(), String> {
                            if let MixerLayerDev::Qsa(qsa) = &self.layers[il].mixer {
                                let attn_o = self.scratch.gdn_o.as_device_ptr();
                                let attn_o_q8 = self.scratch.gdn_o_q8.as_device_ptr();
                                self.launch_gemv(
                                    &qsa.attn_output,
                                    attn_o,
                                    attn_o_q8,
                                    block_out,
                                    1,
                                    &self.stream_compute,
                                )?;
                            }
                            self.launch_hc_combine_grouped_rmsnorm(
                                res_hc,
                                block_out,
                                hc_inj,
                                self.layers[il].hc_ffn_norm.as_device_ptr(),
                                xn_f32,
                                ffn_q8,
                                1,
                                &self.stream_compute,
                            )?;
                            self.launch_hc_mix_after_norm(
                                &self.layers[il].hc_ffn_di,
                                &self.layers[il].hc_ffn_up,
                                xn_f32,
                                xn_q8,
                                mixed_f32,
                                mixed_q8,
                                hc_inj,
                                1,
                                false,
                                &self.stream_compute,
                            )?;
                            self.launch_moe_route(
                                &self.layers[il],
                                mixed_f32,
                                mixed_q8,
                                1,
                                &self.stream_compute,
                            )
                        })();
                        if let Err(e) = cap_res {
                            let _ = self.stream_compute.end_capture_instantiate();
                            return Err(e);
                        }
                        let exec = self.stream_compute.end_capture_instantiate()?;
                        exec.launch(&self.stream_compute)?;
                        self.graphs.insert(key_post, exec);
                        self.stats.graph_launches += 1;
                    }
                }

                self.run_moe_hybrid_decode(
                    il,
                    mixed_f32,
                    mixed_q8,
                    block_out,
                    1,
                    false,
                    true,
                    true,
                    sid0,
                )?;

                if il + 1 == n_layer || self.layers[il + 1].ple.is_some() {
                    self.launch_hc_combine_inplace(
                        res_hc,
                        block_out,
                        hc_inj,
                        1,
                        &self.stream_compute,
                    )?;
                    self.launch_hc_mean_tap_if_needed(il, res_hc, 1, &self.stream_compute)?;
                }
                continue;
            }

            if il == 0 || self.layers[il].ple.is_some() {
                self.launch_hc_grouped_rmsnorm(
                    res_hc,
                    self.layers[il].hc_attn_norm.as_device_ptr(),
                    xn_f32,
                    attn_q8,
                    m,
                    &self.stream_compute,
                )?;
            }
            self.launch_hc_mix_after_norm(
                &self.layers[il].hc_attn_di,
                &self.layers[il].hc_attn_up,
                xn_f32,
                xn_q8,
                mixed_f32,
                mixed_q8,
                hc_inj,
                m,
                false,
                &self.stream_compute,
            )?;

            match &self.layers[il].mixer {
                MixerLayerDev::Gdn(gdn) => {
                    self.run_gdn_decode(
                        gdn,
                        slot_ids,
                        same_slot_seq,
                        mixed_f32,
                        mixed_q8,
                        block_out,
                        m,
                        &self.stream_compute,
                    )?;
                }
                MixerLayerDev::Qsa(qsa) => {
                    self.run_qsa_decode(
                        qsa,
                        slot_ids,
                        positions,
                        same_slot_seq,
                        mixed_f32,
                        mixed_q8,
                        block_out,
                        m,
                        &self.stream_compute,
                    )?;
                }
            }

            self.launch_hc_combine_grouped_rmsnorm(
                res_hc,
                block_out,
                hc_inj,
                self.layers[il].hc_ffn_norm.as_device_ptr(),
                xn_f32,
                ffn_q8,
                m,
                &self.stream_compute,
            )?;
            self.launch_hc_mix_after_norm(
                &self.layers[il].hc_ffn_di,
                &self.layers[il].hc_ffn_up,
                xn_f32,
                xn_q8,
                mixed_f32,
                mixed_q8,
                hc_inj,
                m,
                false,
                &self.stream_compute,
            )?;

            self.run_moe_hybrid_decode(
                il,
                mixed_f32,
                mixed_q8,
                block_out,
                m,
                false,
                false,
                false,
                sid0,
            )?;

            if il + 1 < n_layer && self.layers[il + 1].ple.is_none() {
                let next_attn_q8 = if hc_di_needs_q8(&self.layers[il + 1].hc_attn_di) {
                    xn_q8
                } else {
                    0u64
                };
                self.launch_hc_combine_grouped_rmsnorm(
                    res_hc,
                    block_out,
                    hc_inj,
                    self.layers[il + 1].hc_attn_norm.as_device_ptr(),
                    xn_f32,
                    next_attn_q8,
                    m,
                    &self.stream_compute,
                )?;
                self.launch_hc_mean_tap_if_needed(il, res_hc, m, &self.stream_compute)?;
            } else {
                self.launch_hc_combine_inplace(
                    res_hc,
                    block_out,
                    hc_inj,
                    m,
                    &self.stream_compute,
                )?;
                self.launch_hc_mean_tap_if_needed(il, res_hc, m, &self.stream_compute)?;
            }
        }

        if same_slot_seq && m > 1 && m <= SPEC_SHADOW_MAX_M {
            if let Some(sh) = self.spec_shadow_ref(sid0) {
                sh.res_hc_after.copy_from_dev_async(
                    0,
                    res_hc,
                    m * self.cfg.hc_dim() * 4,
                    &self.stream_compute,
                )?;
            }
        }
        if let Some(mtp_head) = &self.mtp_head {
            let last_off = ((m - 1) * self.cfg.hc_dim() * 4) as u64;
            mtp_head.h_flat_buf.copy_from_dev_async(
                0,
                res_hc + last_off,
                self.cfg.hc_dim() * 4,
                &self.stream_compute,
            )?;
        }
        Ok(())
    }

    fn launch_whole_token_graph_body(
        &self,
        slot_id: usize,
        doorbell_mode: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let n_layer = self.layers.len();
        let d = self.cfg.n_embd;
        let hc_dim = self.cfg.hc_dim();
        let k_top = self.cfg.n_expert_used;
        let res_hc = self.scratch.res_hc.as_device_ptr();
        let xn_f32 = self.scratch.xn_f32.as_device_ptr();
        let xn_q8 = self.scratch.xn_q8.as_device_ptr();
        let mixed_f32 = self.scratch.mixed_f32.as_device_ptr();
        let mixed_q8 = self.scratch.mixed_q8.as_device_ptr();
        let hc_inj = self.scratch.hc_inj.as_device_ptr();
        let block_out = self.scratch.block_out.as_device_ptr();
        let d_step = self.doorbell.d_step.as_device_ptr();
        let m_step = self.doorbell.m_step.as_device_ptr();

        {
            let mut dst = self.scratch.tok_ids.as_device_ptr();
            let mut src = m_step;
            let mut n = 1i32;
            let mut p = [
                &mut dst as *mut u64 as *mut c_void,
                &mut src as *mut u64 as *mut c_void,
                &mut n as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_copy_i32_from_mapped ABI.
            unsafe {
                self.k
                    .copy_i32_from_mapped
                    .launch((1, 1, 1), (32, 1, 1), 0, stream, &mut p)?;
            }
        }
        {
            let mut dst = d_step;
            let mut src = m_step + 4;
            let mut n = 1i32;
            let mut p = [
                &mut dst as *mut u64 as *mut c_void,
                &mut src as *mut u64 as *mut c_void,
                &mut n as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_copy_i32_from_mapped ABI.
            unsafe {
                self.k
                    .copy_i32_from_mapped
                    .launch((1, 1, 1), (32, 1, 1), 0, stream, &mut p)?;
            }
        }

        self.embed_tok_ids_dev_to_hc4(1, res_hc, stream)?;

        for il in 0..n_layer {
            let attn_q8 = if hc_di_needs_q8(&self.layers[il].hc_attn_di) {
                xn_q8
            } else {
                0u64
            };
            let ffn_q8 = if hc_di_needs_q8(&self.layers[il].hc_ffn_di) {
                xn_q8
            } else {
                0u64
            };
            if let Some(ple) = &self.layers[il].ple {
                if il > 0 {
                    self.launch_hc_combine_inplace(res_hc, block_out, hc_inj, 1, stream)?;
                    self.launch_hc_mean_tap_if_needed(il - 1, res_hc, 1, stream)?;
                }
                self.run_ple_layer_inner(ple, &[slot_id], true, res_hc, 1, false, false, stream)?;
                self.launch_hc_grouped_rmsnorm(
                    res_hc,
                    self.layers[il].hc_attn_norm.as_device_ptr(),
                    xn_f32,
                    attn_q8,
                    1,
                    stream,
                )?;
            } else if il == 0 {
                self.launch_hc_grouped_rmsnorm(
                    res_hc,
                    self.layers[il].hc_attn_norm.as_device_ptr(),
                    xn_f32,
                    attn_q8,
                    1,
                    stream,
                )?;
            } else {
                self.launch_hc_combine_grouped_rmsnorm(
                    res_hc,
                    block_out,
                    hc_inj,
                    self.layers[il].hc_attn_norm.as_device_ptr(),
                    xn_f32,
                    attn_q8,
                    1,
                    stream,
                )?;
                self.launch_hc_mean_tap_if_needed(il - 1, res_hc, 1, stream)?;
            }
            self.launch_hc_mix_after_norm(
                &self.layers[il].hc_attn_di,
                &self.layers[il].hc_attn_up,
                xn_f32,
                xn_q8,
                mixed_f32,
                mixed_q8,
                hc_inj,
                1,
                false,
                stream,
            )?;

            match &self.layers[il].mixer {
                MixerLayerDev::Gdn(gdn) => {
                    self.run_gdn_decode(
                        gdn,
                        &[slot_id],
                        true,
                        mixed_f32,
                        mixed_q8,
                        block_out,
                        1,
                        stream,
                    )?;
                }
                MixerLayerDev::Qsa(qsa) => {
                    self.launch_qsa_qkv_proj(qsa, mixed_f32, mixed_q8, 1, stream)?;
                    self.run_qsa_pos_attn_step(qsa, slot_id, d_step, stream)?;
                    let attn_o = self.scratch.gdn_o.as_device_ptr();
                    let attn_o_q8 = self.scratch.gdn_o_q8.as_device_ptr();
                    self.launch_gemv(&qsa.attn_output, attn_o, attn_o_q8, block_out, 1, stream)?;
                }
            }

            self.launch_hc_combine_grouped_rmsnorm(
                res_hc,
                block_out,
                hc_inj,
                self.layers[il].hc_ffn_norm.as_device_ptr(),
                xn_f32,
                ffn_q8,
                1,
                stream,
            )?;
            self.launch_hc_mix_after_norm(
                &self.layers[il].hc_ffn_di,
                &self.layers[il].hc_ffn_up,
                xn_f32,
                xn_q8,
                mixed_f32,
                mixed_q8,
                hc_inj,
                1,
                false,
                stream,
            )?;

            if !doorbell_mode {
                self.run_moe_full_resident_m1_gpu(
                    il,
                    &self.layers[il],
                    mixed_f32,
                    mixed_q8,
                    block_out,
                    false,
                    stream,
                )?;
                continue;
            }

            self.launch_moe_route(&self.layers[il], mixed_f32, mixed_q8, 1, stream)?;

            let desc_p = self.scratch.moe_desc.as_device_ptr();
            {
                let mut xp = mixed_f32;
                let mut ids = self.scratch.topk_ids.as_device_ptr();
                let mut wts = self.scratch.topk_wts.as_device_ptr();
                let mut gt = self.vcache.d_g_tables[il].as_device_ptr();
                let mut ut = self.vcache.d_u_tables[il].as_device_ptr();
                let mut dt = self.vcache.d_d_tables[il].as_device_ptr();
                let mut dp = desc_p;
                let mut xo = self.doorbell.m_x.as_device_ptr();
                let mut io = self.doorbell.m_ids.as_device_ptr();
                let mut wo = self.doorbell.m_wts.as_device_ptr();
                let mut seq = self.doorbell.m_seq.as_device_ptr();
                let mut di = d as i32;
                let mut ki = k_top as i32;
                let mut p = [
                    &mut xp as *mut u64 as *mut c_void,
                    &mut ids as *mut u64 as *mut c_void,
                    &mut wts as *mut u64 as *mut c_void,
                    &mut gt as *mut u64 as *mut c_void,
                    &mut ut as *mut u64 as *mut c_void,
                    &mut dt as *mut u64 as *mut c_void,
                    &mut dp as *mut u64 as *mut c_void,
                    &mut xo as *mut u64 as *mut c_void,
                    &mut io as *mut u64 as *mut c_void,
                    &mut wo as *mut u64 as *mut c_void,
                    &mut seq as *mut u64 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_doorbell_publish_res ABI.
                unsafe {
                    self.k
                        .doorbell_publish_res
                        .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }

            self.launch_shexp(&self.layers[il], mixed_f32, mixed_q8, 1, false, stream)?;
            self.scratch.block_out.memset_zero_async(0, d * 4, stream)?;

            let lay = self.vcache.layouts[il];
            self.launch_moe_topk_soa16(
                &lay,
                desc_p,
                mixed_q8,
                self.scratch.moe_mid_q8.as_device_ptr(),
                self.scratch.moe_tmp_down.as_device_ptr(),
                k_top,
                stream,
            )?;

            {
                let mut dst = block_out;
                let mut td = self.scratch.moe_tmp_down.as_device_ptr();
                let mut sh = self.scratch.shexp_out.as_device_ptr();
                let mut sc = self.scratch.shexp_gate_sc.as_device_ptr();
                let mut dp = desc_p;
                let mut n = d as i32;
                let mut p = [
                    &mut dst as *mut u64 as *mut c_void,
                    &mut td as *mut u64 as *mut c_void,
                    &mut sh as *mut u64 as *mut c_void,
                    &mut sc as *mut u64 as *mut c_void,
                    &mut dp as *mut u64 as *mut c_void,
                    &mut n as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_reduce_add_shexp_desc ABI.
                unsafe {
                    self.k.moe_reduce_add_shexp_desc.launch(
                        (((d + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            }

            {
                let mut flg = self.doorbell.m_flag.as_device_ptr();
                let mut seq = self.doorbell.m_seq.as_device_ptr();
                let mut p = [
                    &mut flg as *mut u64 as *mut c_void,
                    &mut seq as *mut u64 as *mut c_void,
                ];
                // SAFETY: Argument types match k_doorbell_wait ABI.
                unsafe {
                    self.k
                        .doorbell_wait
                        .launch((1, 1, 1), (1, 1, 1), 0, stream, &mut p)?;
                }
            }
            {
                let mut dst = block_out;
                let mut src_cpu = self.doorbell.m_out.as_device_ptr();
                let mut src_fetch = self.scratch.fetch_moe_out.as_device_ptr();
                let mut flg = self.doorbell.m_flag.as_device_ptr();
                let mut dp = desc_p;
                let mut di = d as i32;
                let mut ki = k_top as i32;
                let mut p = [
                    &mut dst as *mut u64 as *mut c_void,
                    &mut src_cpu as *mut u64 as *mut c_void,
                    &mut src_fetch as *mut u64 as *mut c_void,
                    &mut flg as *mut u64 as *mut c_void,
                    &mut dp as *mut u64 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_add_from_mapped_and_fetch_m1 ABI.
                unsafe {
                    self.k.add_from_mapped_and_fetch_m1.launch(
                        ((((d / 4) + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            }
        }

        self.launch_hc_combine_inplace(res_hc, block_out, hc_inj, 1, stream)?;
        if n_layer > 0 {
            self.launch_hc_mean_tap_if_needed(n_layer - 1, res_hc, 1, stream)?;
        }

        if let Some(mtp_head) = &self.mtp_head {
            mtp_head
                .h_flat_buf
                .copy_from_dev_async(0, res_hc, hc_dim * 4, stream)?;
        }

        self.launch_hc_head_mix(
            res_hc,
            self.output_hc_norm.as_device_ptr(),
            &self.output_hc_down,
            &self.output_hc_up,
            mixed_f32,
            mixed_q8,
            1,
            stream,
        )?;
        self.launch_gemv(
            &self.output_weight,
            mixed_f32,
            mixed_q8,
            self.scratch.logits.as_device_ptr(),
            1,
            stream,
        )
    }

    fn run_ple_layer_segs(
        &self,
        ple: &PleLayerDev,
        res_hc: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let hc_dim = self.cfg.hc_dim();
        let emb_f32 = self.scratch.ple_emb.as_device_ptr();
        let emb_q8 = self.scratch.ple_emb_q8.as_device_ptr();
        if !ty_uses_f32_act(ple.ple_key.ty) || !ty_uses_f32_act(ple.ple_value.ty) {
            self.launch_quantize_q8_1(emb_f32, emb_q8, m, d, stream)?;
        }
        self.launch_gemv(
            &ple.ple_key,
            emb_f32,
            emb_q8,
            self.scratch.qkv_buf.as_device_ptr(),
            m,
            stream,
        )?;
        self.launch_gemv(
            &ple.ple_value,
            emb_f32,
            emb_q8,
            self.scratch.ple_val.as_device_ptr(),
            m,
            stream,
        )?;
        let gated = self.scratch.xn_f32.as_device_ptr();
        let normed = self.scratch.hc_gate.as_device_ptr();
        {
            let mut kr = self.scratch.qkv_buf.as_device_ptr();
            let mut rh = res_hc;
            let mut pv = self.scratch.ple_val.as_device_ptr();
            let mut wk = ple.ple_norm_key.as_device_ptr();
            let mut wq = ple.ple_norm_query.as_device_ptr();
            let mut wc = ple.ple_norm_conv.as_device_ptr();
            let mut go = gated;
            let mut no = normed;
            let mut mi = m as i32;
            let mut di = d as i32;
            let mut hci = hc as i32;
            let mut eps = self.cfg.rms_eps;
            let mut params = [
                &mut kr as *mut u64 as *mut c_void,
                &mut rh as *mut u64 as *mut c_void,
                &mut pv as *mut u64 as *mut c_void,
                &mut wk as *mut u64 as *mut c_void,
                &mut wq as *mut u64 as *mut c_void,
                &mut wc as *mut u64 as *mut c_void,
                &mut go as *mut u64 as *mut c_void,
                &mut no as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut eps as *mut f32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_ple_norm_dot_gate ABI.
            unsafe {
                self.k.ple_norm_dot_gate.launch(
                    ((m * hc) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )?;
            }
        }
        let ps = ple.ple_slot;
        let grid_c = ((hc_dim + 255) / 256) as u32;
        let mut no = normed;
        let mut go = gated;
        let mut cw = ple.ple_conv1d.as_device_ptr();
        let mut sh = self.slot_ptrs.ple_conv[ps].as_device_ptr();
        let mut sr = self.slot_ptrs.ple_replay_normed[ps].as_device_ptr();
        let mut rh = res_hc;
        let mut desc = self.doorbell.m_batch_desc.as_device_ptr();
        let mut ch = hc_dim as i32;
        let mut params = [
            &mut no as *mut u64 as *mut c_void,
            &mut go as *mut u64 as *mut c_void,
            &mut cw as *mut u64 as *mut c_void,
            &mut sh as *mut u64 as *mut c_void,
            &mut sr as *mut u64 as *mut c_void,
            &mut rh as *mut u64 as *mut c_void,
            &mut desc as *mut u64 as *mut c_void,
            &mut ch as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_ple_dilated_conv_add_segs ABI.
        unsafe {
            self.k.ple_dilated_conv_add_segs.launch(
                (grid_c, m as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_gdn_segs(
        &self,
        gdn: &GdnLayerDev,
        x_f32: u64,
        x_q8: u64,
        out_f32: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let conv_ch = self.cfg.gdn_conv_ch();
        let val_dim = self.cfg.gdn_val_dim();
        let h_k = self.cfg.ssm_group_count;
        let h_v = self.cfg.ssm_time_step_rank;
        let gs = gdn.gdn_slot;
        let desc_p = self.doorbell.m_batch_desc.as_device_ptr();

        let (qkv_in_ptr, z_ptr) = match &gdn.qkv_gate {
            GdnQkvGateDev::Split { qkv, gate } => {
                let qp = self.scratch.qkv_buf.as_device_ptr();
                let zp = self.scratch.z_buf.as_device_ptr();
                self.launch_gemv(qkv, x_f32, x_q8, qp, m, stream)?;
                self.launch_gemv(gate, x_f32, x_q8, zp, m, stream)?;
                (qp, zp)
            }
            GdnQkvGateDev::Fused { qkv_gate } => {
                let raw = self.scratch.qkv_buf.as_device_ptr();
                self.launch_gemv(qkv_gate, x_f32, x_q8, raw, m, stream)?;
                if m == 1 {
                    (raw, raw + (conv_ch * 4) as u64)
                } else {
                    let q_dst = self.scratch.hc_gate.as_device_ptr();
                    let z_dst = self.scratch.z_buf.as_device_ptr();
                    self.launch_split_rows_f32(raw, q_dst, z_dst, m, conv_ch, val_dim, stream)?;
                    (q_dst, z_dst)
                }
            }
        };

        let (beta_raw_ptr, alpha_raw_ptr) = match &gdn.beta_alpha {
            GdnBetaAlphaDev::Split { beta, alpha } => {
                let bp = self.scratch.beta_raw.as_device_ptr();
                let ap = self.scratch.alpha_raw.as_device_ptr();
                self.launch_gemv(beta, x_f32, x_q8, bp, m, stream)?;
                self.launch_gemv(alpha, x_f32, x_q8, ap, m, stream)?;
                (bp, ap)
            }
            GdnBetaAlphaDev::Fused { beta_alpha } => {
                let raw = self.scratch.beta_alpha_raw.as_device_ptr();
                self.launch_gemv(beta_alpha, x_f32, x_q8, raw, m, stream)?;
                if m == 1 {
                    (raw, raw + (h_v * 4) as u64)
                } else {
                    let bp = self.scratch.beta_raw.as_device_ptr();
                    let ap = self.scratch.alpha_raw.as_device_ptr();
                    self.launch_split_rows_f32(raw, bp, ap, m, h_v, h_v, stream)?;
                    (bp, ap)
                }
            }
        };

        let qkv_silu = self.scratch.qkv_silu.as_device_ptr();
        let beta_p = self.scratch.beta.as_device_ptr();
        let g_p = self.scratch.g_decay.as_device_ptr();
        let gdn_o = self.scratch.gdn_o.as_device_ptr();
        let gdn_o_q8 = self.scratch.gdn_o_q8.as_device_ptr();

        {
            let grid_conv = ((conv_ch + 255) / 256) as u32;
            let mut qi = qkv_in_ptr;
            let mut cw = gdn.ssm_conv1d.as_device_ptr();
            let mut sc = self.slot_ptrs.gdn_conv[gs].as_device_ptr();
            let mut sr = self.slot_ptrs.gdn_replay_qkv[gs].as_device_ptr();
            let mut qo = qkv_silu;
            let mut dp = desc_p;
            let mut cc = conv_ch as i32;
            let mut p = [
                &mut qi as *mut u64 as *mut c_void,
                &mut cw as *mut u64 as *mut c_void,
                &mut sc as *mut u64 as *mut c_void,
                &mut sr as *mut u64 as *mut c_void,
                &mut qo as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_conv1d_silu_segs ABI.
            unsafe {
                self.k.gdn_conv1d_silu_segs.launch(
                    (grid_conv, m as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut br = beta_raw_ptr;
            let mut ar = alpha_raw_ptr;
            let mut sb = self.slot_ptrs.gdn_replay_beta[gs].as_device_ptr();
            let mut sa = self.slot_ptrs.gdn_replay_alpha[gs].as_device_ptr();
            let mut dp = desc_p;
            let mut hvi = h_v as i32;
            let mut p = [
                &mut br as *mut u64 as *mut c_void,
                &mut ar as *mut u64 as *mut c_void,
                &mut sb as *mut u64 as *mut c_void,
                &mut sa as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_save_gates_segs ABI.
            unsafe {
                self.k.gdn_save_gates_segs.launch(
                    (m as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut qs = qkv_silu;
            let mut br = beta_raw_ptr;
            let mut ar = alpha_raw_ptr;
            let mut db = gdn.ssm_dt_bias.as_device_ptr();
            let mut sa = gdn.ssm_a.as_device_ptr();
            let mut bo = beta_p;
            let mut go = g_p;
            let mut mi = m as i32;
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut cc = conv_ch as i32;
            let mut eps = self.cfg.rms_eps;
            let mut p = [
                &mut qs as *mut u64 as *mut c_void,
                &mut br as *mut u64 as *mut c_void,
                &mut ar as *mut u64 as *mut c_void,
                &mut db as *mut u64 as *mut c_void,
                &mut sa as *mut u64 as *mut c_void,
                &mut bo as *mut u64 as *mut c_void,
                &mut go as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hki as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
                &mut eps as *mut f32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_l2norm_qk_and_gates ABI.
            unsafe {
                self.k.gdn_l2norm_qk_and_gates.launch(
                    ((2 * h_k + 1) as u32, m as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut qs = qkv_silu;
            let mut bo = beta_p;
            let mut go = g_p;
            let mut ss = self.slot_ptrs.gdn_s[gs].as_device_ptr();
            let mut oo = gdn_o;
            let mut dp = desc_p;
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut cc = conv_ch as i32;
            let mut rm = 0i32;
            let mut p = [
                &mut qs as *mut u64 as *mut c_void,
                &mut bo as *mut u64 as *mut c_void,
                &mut go as *mut u64 as *mut c_void,
                &mut ss as *mut u64 as *mut c_void,
                &mut oo as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut hki as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
                &mut rm as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_window_verify_segs ABI.
            unsafe {
                self.k.gdn_window_verify_segs.launch(
                    ((h_v * 4) as u32, m as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut oi = gdn_o;
            let mut zi = z_ptr;
            let mut sn = gdn.ssm_norm.as_device_ptr();
            let mut yf = gdn_o;
            let mut yq = gdn_o_q8;
            let mut mi = m as i32;
            let mut hvi = h_v as i32;
            let mut eps = self.cfg.rms_eps;
            let mut p = [
                &mut oi as *mut u64 as *mut c_void,
                &mut zi as *mut u64 as *mut c_void,
                &mut sn as *mut u64 as *mut c_void,
                &mut yf as *mut u64 as *mut c_void,
                &mut yq as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut eps as *mut f32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_gated_rmsnorm_q8_1 ABI.
            unsafe {
                self.k.gdn_gated_rmsnorm_q8_1.launch(
                    ((m * h_v) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        self.launch_gemv(&gdn.ssm_out, gdn_o, gdn_o_q8, out_f32, m, stream)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_qsa_topk_part_segs(
        &self,
        scores_ptr: u64,
        out_cells_ptr: u64,
        desc_ptr: u64,
        m: usize,
        score_stride: usize,
        k_blk: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let max_blocks = ((self.max_ctx + 3) / 4).max(1024);
        let n_parts = ((max_blocks + 4095) / 4096).max(1);
        let half_wf16 = self.scratch.w_f16.bytes() / 2;
        let need_a = m * n_parts * k_blk * 8;
        if n_parts > 64 || need_a > half_wf16 {
            let mut sc = scores_ptr;
            let mut oc = out_cells_ptr;
            let mut dp = desc_ptr;
            let mut mi = m as i32;
            let mut ss = score_stride as i32;
            let mut kb = k_blk as i32;
            let mut p = [
                &mut sc as *mut u64 as *mut c_void,
                &mut oc as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ss as *mut i32 as *mut c_void,
                &mut kb as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_topk_sample_segs ABI.
            return unsafe {
                self.k.qsa_idx_topk_sample_segs.launch(
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    QSA_TOPK_SAMPLE_STEP_SMEM_BYTES,
                    stream,
                    &mut p,
                )
            };
        }
        let keys_a = self.scratch.w_f16.as_device_ptr();
        let keys_b = keys_a + half_wf16 as u64;
        {
            let mut sc = scores_ptr;
            let mut ck = keys_a;
            let mut dp = desc_ptr;
            let mut nq = m as i32;
            let mut nbf = 0i32;
            let mut ss = score_stride as i32;
            let mut np = n_parts as i32;
            let mut kb = k_blk as i32;
            let mut p = [
                &mut sc as *mut u64 as *mut c_void,
                &mut ck as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut nq as *mut i32 as *mut c_void,
                &mut nbf as *mut i32 as *mut c_void,
                &mut ss as *mut i32 as *mut c_void,
                &mut np as *mut i32 as *mut c_void,
                &mut kb as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_topk_part_s1 ABI.
            unsafe {
                self.k.qsa_idx_topk_part_s1.launch(
                    (n_parts as u32, m as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        if n_parts <= 8 {
            let mut ik = keys_a;
            let mut ok = 0u64;
            let mut ob = 0u64;
            let mut oc = out_cells_ptr;
            let mut dp = desc_ptr;
            let mut nq = m as i32;
            let mut nin = n_parts as i32;
            let mut nout = 1i32;
            let mut kb = k_blk as i32;
            let mut qfb = 4096i32;
            let mut p = [
                &mut ik as *mut u64 as *mut c_void,
                &mut ok as *mut u64 as *mut c_void,
                &mut ob as *mut u64 as *mut c_void,
                &mut oc as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut nq as *mut i32 as *mut c_void,
                &mut nin as *mut i32 as *mut c_void,
                &mut nout as *mut i32 as *mut c_void,
                &mut kb as *mut i32 as *mut c_void,
                &mut qfb as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_topk_part_merge ABI.
            unsafe {
                self.k.qsa_idx_topk_part_merge.launch(
                    (1, m as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )
            }
        } else {
            let n_g1 = (n_parts + 7) / 8;
            {
                let mut ik = keys_a;
                let mut ok = keys_b;
                let mut ob = 0u64;
                let mut oc = 0u64;
                let mut dp = desc_ptr;
                let mut nq = m as i32;
                let mut nin = n_parts as i32;
                let mut nout = n_g1 as i32;
                let mut kb = k_blk as i32;
                let mut qfb = 4096i32;
                let mut p = [
                    &mut ik as *mut u64 as *mut c_void,
                    &mut ok as *mut u64 as *mut c_void,
                    &mut ob as *mut u64 as *mut c_void,
                    &mut oc as *mut u64 as *mut c_void,
                    &mut dp as *mut u64 as *mut c_void,
                    &mut nq as *mut i32 as *mut c_void,
                    &mut nin as *mut i32 as *mut c_void,
                    &mut nout as *mut i32 as *mut c_void,
                    &mut kb as *mut i32 as *mut c_void,
                    &mut qfb as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_idx_topk_part_merge ABI.
                unsafe {
                    self.k.qsa_idx_topk_part_merge.launch(
                        (n_g1 as u32, m as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            }
            let mut ik = keys_b;
            let mut ok = 0u64;
            let mut ob = 0u64;
            let mut oc = out_cells_ptr;
            let mut dp = desc_ptr;
            let mut nq = m as i32;
            let mut nin = n_g1 as i32;
            let mut nout = 1i32;
            let mut kb = k_blk as i32;
            let mut qfb = 32_768i32;
            let mut p = [
                &mut ik as *mut u64 as *mut c_void,
                &mut ok as *mut u64 as *mut c_void,
                &mut ob as *mut u64 as *mut c_void,
                &mut oc as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut nq as *mut i32 as *mut c_void,
                &mut nin as *mut i32 as *mut c_void,
                &mut nout as *mut i32 as *mut c_void,
                &mut kb as *mut i32 as *mut c_void,
                &mut qfb as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_topk_part_merge ABI.
            unsafe {
                self.k.qsa_idx_topk_part_merge.launch(
                    (1, m as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_qsa_segs(
        &self,
        qsa: &QsaLayerDev,
        x_f32: u64,
        x_q8: u64,
        out_f32: u64,
        m: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let h_q = self.cfg.n_head;
        let h_kv = self.cfg.n_head_kv;
        let head_d = self.cfg.n_embd_head_k;
        let qs = qsa.qsa_slot;
        let desc_p = self.doorbell.m_batch_desc.as_device_ptr();

        self.launch_qsa_qkv_proj(qsa, x_f32, x_q8, m, stream)?;

        let q_full = self.scratch.qkv_buf.as_device_ptr();
        let k_in = self.scratch.qsa_k.as_device_ptr();
        let v_in = self.scratch.qsa_v.as_device_ptr();
        let q_rot = self.scratch.qsa_q_rot.as_device_ptr();
        let gate = self.scratch.qsa_gate.as_device_ptr();
        let q_idx_raw = self.scratch.qsa_q_idx_raw.as_device_ptr();
        let k_idx_raw = self.scratch.qsa_k_idx_raw.as_device_ptr();
        let q_idx = self.scratch.qsa_q_idx.as_device_ptr();
        let kv_rot_i = if self.rt_cfg.kv_rot { 1i32 } else { 0i32 };

        {
            let mut qf = q_full;
            let mut ki = k_in;
            let mut vi = v_in;
            let mut qnw = qsa.attn_q_norm.as_device_ptr();
            let mut knw = qsa.attn_k_norm.as_device_ptr();
            let mut qo = q_rot;
            let mut go = gate;
            let mut sv = self.slot_ptrs.qsa_vram_kv[qs].as_device_ptr();
            let mut sh = self.slot_ptrs.qsa_host_kv[qs].as_device_ptr();
            let mut sp = self.slot_ptrs.qsa_page_table[qs].as_device_ptr();
            let mut dp = desc_p;
            let mut mi = m as i32;
            let mut hqi = h_q as i32;
            let mut hkvi = h_kv as i32;
            let mut hdi = head_d as i32;
            let mut nrot = self.cfg.n_rot as i32;
            let mut theta = self.cfg.rope_freq_base;
            let mut eps = self.cfg.rms_eps;
            let mut neox = 1i32;
            let mut kvr = kv_rot_i;
            let mut p = [
                &mut qf as *mut u64 as *mut c_void,
                &mut ki as *mut u64 as *mut c_void,
                &mut vi as *mut u64 as *mut c_void,
                &mut qnw as *mut u64 as *mut c_void,
                &mut knw as *mut u64 as *mut c_void,
                &mut qo as *mut u64 as *mut c_void,
                &mut go as *mut u64 as *mut c_void,
                &mut sv as *mut u64 as *mut c_void,
                &mut sh as *mut u64 as *mut c_void,
                &mut sp as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hqi as *mut i32 as *mut c_void,
                &mut hkvi as *mut i32 as *mut c_void,
                &mut hdi as *mut i32 as *mut c_void,
                &mut nrot as *mut i32 as *mut c_void,
                &mut theta as *mut f32 as *mut c_void,
                &mut eps as *mut f32 as *mut c_void,
                &mut neox as *mut i32 as *mut c_void,
                &mut kvr as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_prep_qkv_write_q8_segs ABI.
            unsafe {
                self.k.qsa_prep_qkv_write_q8_segs.launch(
                    ((h_q + h_kv) as u32, m as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut qir = q_idx_raw;
            let mut kir = k_idx_raw;
            let mut iqn = qsa.idx_q_norm.as_device_ptr();
            let mut ikn = qsa.idx_k_norm.as_device_ptr();
            let mut sring = self.slot_ptrs.qsa_idx_raw[qs].as_device_ptr();
            let mut spool = self.slot_ptrs.qsa_idx_pool[qs].as_device_ptr();
            let mut srep = self.slot_ptrs.qsa_replay_k_idx[qs].as_device_ptr();
            let mut qio = q_idx;
            let mut dp = desc_p;
            let mut mi = m as i32;
            let mut nrot = self.cfg.n_rot as i32;
            let mut theta = self.cfg.rope_freq_base;
            let mut eps = self.cfg.rms_eps;
            let mut neox = 1i32;
            let mut p = [
                &mut qir as *mut u64 as *mut c_void,
                &mut kir as *mut u64 as *mut c_void,
                &mut iqn as *mut u64 as *mut c_void,
                &mut ikn as *mut u64 as *mut c_void,
                &mut sring as *mut u64 as *mut c_void,
                &mut spool as *mut u64 as *mut c_void,
                &mut srep as *mut u64 as *mut c_void,
                &mut qio as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut nrot as *mut i32 as *mut c_void,
                &mut theta as *mut f32 as *mut c_void,
                &mut eps as *mut f32 as *mut c_void,
                &mut neox as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_prep_q_and_pool_k_segs ABI.
            unsafe {
                self.k.qsa_idx_prep_q_and_pool_k_segs.launch(
                    (5, m as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }

        let k_blk = (self.cfg.indexer_top_k / 4).min(512);
        let max_cells = k_blk * 4 + 3;
        let score_stride = ((self.max_ctx + 3) / 4).max(1024);
        let sc_a = self.scratch.qsa_idx_scores_a.as_device_ptr();
        let cells_p = self.scratch.qsa_cell_ids.as_device_ptr();
        {
            let mut qp = q_idx;
            let mut spool = self.slot_ptrs.qsa_idx_pool[qs].as_device_ptr();
            let mut so = sc_a;
            let mut dp = desc_p;
            let mut mi = m as i32;
            let mut ss = score_stride as i32;
            let mut p = [
                &mut qp as *mut u64 as *mut c_void,
                &mut spool as *mut u64 as *mut c_void,
                &mut so as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ss as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_score_blocks_segs ABI.
            unsafe {
                self.k.qsa_idx_score_blocks_segs.launch(
                    (128, m as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }

        self.launch_qsa_topk_part_segs(sc_a, cells_p, desc_p, m, score_stride, k_blk, stream)?;

        let n_splits = (QSA_DECODE_MAX_SPLITS / m).max(1);
        let part_o = self.scratch.qsa_part_o.as_device_ptr();
        let part_ml = self.scratch.qsa_part_ml.as_device_ptr();
        {
            let mut qp = q_rot;
            let mut sv = self.slot_ptrs.qsa_vram_kv[qs].as_device_ptr();
            let mut sh = self.slot_ptrs.qsa_host_kv[qs].as_device_ptr();
            let mut sp = self.slot_ptrs.qsa_page_table[qs].as_device_ptr();
            let mut cp = cells_p;
            let mut dp = desc_p;
            let mut po = part_o;
            let mut pml = part_ml;
            let mut mi = m as i32;
            let mut hqi = h_q as i32;
            let mut hkvi = h_kv as i32;
            let mut nc = max_cells as i32;
            let mut ns = n_splits as i32;
            let mut p = [
                &mut qp as *mut u64 as *mut c_void,
                &mut sv as *mut u64 as *mut c_void,
                &mut sh as *mut u64 as *mut c_void,
                &mut sp as *mut u64 as *mut c_void,
                &mut cp as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut po as *mut u64 as *mut c_void,
                &mut pml as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hqi as *mut i32 as *mut c_void,
                &mut hkvi as *mut i32 as *mut c_void,
                &mut nc as *mut i32 as *mut c_void,
                &mut ns as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_decode_q8_gqa_splitk_batched ABI.
            unsafe {
                self.k.qsa_decode_q8_gqa_splitk_batched.launch(
                    (h_kv as u32, n_splits as u32, m as u32),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        let attn_o = self.scratch.gdn_o.as_device_ptr();
        let attn_o_q8 = if ty_uses_f32_act(qsa.attn_output.ty) {
            0u64
        } else {
            self.scratch.gdn_o_q8.as_device_ptr()
        };
        {
            let mut po = part_o;
            let mut pml = part_ml;
            let mut gp = gate;
            let mut of = attn_o;
            let mut oq = attn_o_q8;
            let mut mi = m as i32;
            let mut hqi = h_q as i32;
            let mut ns = n_splits as i32;
            let mut kvr = kv_rot_i;
            let mut p = [
                &mut po as *mut u64 as *mut c_void,
                &mut pml as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut of as *mut u64 as *mut c_void,
                &mut oq as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hqi as *mut i32 as *mut c_void,
                &mut ns as *mut i32 as *mut c_void,
                &mut kvr as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_split_reduce_gate_q8_batched ABI.
            unsafe {
                self.k.qsa_split_reduce_gate_q8_batched.launch(
                    (h_q as u32, m as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        self.launch_gemv(&qsa.attn_output, attn_o, attn_o_q8, out_f32, m, stream)
    }

    fn launch_batch_segs_graph_body(
        &self,
        m: usize,
        doorbell_mode: bool,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let n_layer = self.layers.len();
        let d = self.cfg.n_embd;
        let hc_dim = self.cfg.hc_dim();
        let k_top = self.cfg.n_expert_used;
        let res_hc = self.scratch.res_hc.as_device_ptr();
        let xn_f32 = self.scratch.xn_f32.as_device_ptr();
        let xn_q8 = self.scratch.xn_q8.as_device_ptr();
        let mixed_f32 = self.scratch.mixed_f32.as_device_ptr();
        let mixed_q8 = self.scratch.mixed_q8.as_device_ptr();
        let hc_inj = self.scratch.hc_inj.as_device_ptr();
        let block_out = self.scratch.block_out.as_device_ptr();
        let desc_p = self.doorbell.m_batch_desc.as_device_ptr();

        {
            let mut dst = self.scratch.tok_ids.as_device_ptr();
            let mut src = desc_p;
            let mut n = m as i32;
            let mut p = [
                &mut dst as *mut u64 as *mut c_void,
                &mut src as *mut u64 as *mut c_void,
                &mut n as *mut i32 as *mut c_void,
            ];
            // SAFETY: BatchStepDesc begins with tok_ids: [i32; 8]; matches k_copy_i32_from_mapped ABI.
            unsafe {
                self.k
                    .copy_i32_from_mapped
                    .launch((1, 1, 1), (32, 1, 1), 0, stream, &mut p)?;
            }
        }

        self.embed_tok_ids_dev_to_hc4(m, res_hc, stream)?;

        for il in 0..n_layer {
            let attn_q8 = if hc_di_needs_q8(&self.layers[il].hc_attn_di) {
                xn_q8
            } else {
                0u64
            };
            let ffn_q8 = if hc_di_needs_q8(&self.layers[il].hc_ffn_di) {
                xn_q8
            } else {
                0u64
            };
            if let Some(ple) = &self.layers[il].ple {
                if il > 0 {
                    self.launch_hc_combine_inplace(res_hc, block_out, hc_inj, m, stream)?;
                    self.launch_hc_mean_tap_if_needed(il - 1, res_hc, m, stream)?;
                }
                self.run_ple_layer_segs(ple, res_hc, m, stream)?;
                self.launch_hc_grouped_rmsnorm(
                    res_hc,
                    self.layers[il].hc_attn_norm.as_device_ptr(),
                    xn_f32,
                    attn_q8,
                    m,
                    stream,
                )?;
            } else if il == 0 {
                self.launch_hc_grouped_rmsnorm(
                    res_hc,
                    self.layers[il].hc_attn_norm.as_device_ptr(),
                    xn_f32,
                    attn_q8,
                    m,
                    stream,
                )?;
            } else {
                self.launch_hc_combine_grouped_rmsnorm(
                    res_hc,
                    block_out,
                    hc_inj,
                    self.layers[il].hc_attn_norm.as_device_ptr(),
                    xn_f32,
                    attn_q8,
                    m,
                    stream,
                )?;
                self.launch_hc_mean_tap_if_needed(il - 1, res_hc, m, stream)?;
            }
            self.launch_hc_mix_after_norm(
                &self.layers[il].hc_attn_di,
                &self.layers[il].hc_attn_up,
                xn_f32,
                xn_q8,
                mixed_f32,
                mixed_q8,
                hc_inj,
                m,
                false,
                stream,
            )?;

            match &self.layers[il].mixer {
                MixerLayerDev::Gdn(gdn) => {
                    self.run_gdn_segs(gdn, mixed_f32, mixed_q8, block_out, m, stream)?;
                }
                MixerLayerDev::Qsa(qsa) => {
                    self.run_qsa_segs(qsa, mixed_f32, mixed_q8, block_out, m, stream)?;
                }
            }

            self.launch_hc_combine_grouped_rmsnorm(
                res_hc,
                block_out,
                hc_inj,
                self.layers[il].hc_ffn_norm.as_device_ptr(),
                xn_f32,
                ffn_q8,
                m,
                stream,
            )?;
            self.launch_hc_mix_after_norm(
                &self.layers[il].hc_ffn_di,
                &self.layers[il].hc_ffn_up,
                xn_f32,
                xn_q8,
                mixed_f32,
                mixed_q8,
                hc_inj,
                m,
                false,
                stream,
            )?;

            if !doorbell_mode {
                self.run_moe_full_resident_mt_gpu(
                    il,
                    &self.layers[il],
                    mixed_f32,
                    mixed_q8,
                    block_out,
                    m,
                    false,
                    stream,
                )?;
                continue;
            }

            self.launch_moe_route(&self.layers[il], mixed_f32, mixed_q8, m, stream)?;
            let groups_p = self.scratch.moe_groups.as_device_ptr();
            {
                let mut xp = mixed_f32;
                let mut ids = self.scratch.topk_ids.as_device_ptr();
                let mut wts = self.scratch.topk_wts.as_device_ptr();
                let mut gt = self.vcache.d_g_tables[il].as_device_ptr();
                let mut ut = self.vcache.d_u_tables[il].as_device_ptr();
                let mut dt = self.vcache.d_d_tables[il].as_device_ptr();
                let mut gp = groups_p;
                let mut xo = self.doorbell.m_x.as_device_ptr();
                let mut io = self.doorbell.m_ids.as_device_ptr();
                let mut wo = self.doorbell.m_wts.as_device_ptr();
                let mut seq = self.doorbell.m_seq.as_device_ptr();
                let mut mi = m as i32;
                let mut di = d as i32;
                let mut ki = k_top as i32;
                let mut p = [
                    &mut xp as *mut u64 as *mut c_void,
                    &mut ids as *mut u64 as *mut c_void,
                    &mut wts as *mut u64 as *mut c_void,
                    &mut gt as *mut u64 as *mut c_void,
                    &mut ut as *mut u64 as *mut c_void,
                    &mut dt as *mut u64 as *mut c_void,
                    &mut gp as *mut u64 as *mut c_void,
                    &mut xo as *mut u64 as *mut c_void,
                    &mut io as *mut u64 as *mut c_void,
                    &mut wo as *mut u64 as *mut c_void,
                    &mut seq as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_doorbell_publish_res_mt ABI.
                unsafe {
                    self.k
                        .doorbell_publish_res_mt
                        .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }

            self.launch_shexp(&self.layers[il], mixed_f32, mixed_q8, m, false, stream)?;
            self.scratch
                .block_out
                .memset_zero_async(0, m * d * 4, stream)?;

            let lay = self.vcache.layouts[il];
            self.launch_moe_grouped_soa16_raw(
                &lay,
                groups_p,
                mixed_q8,
                self.scratch.moe_mid_q8.as_device_ptr(),
                block_out,
                m * k_top,
                -((m * k_top) as i32),
                stream,
            )?;

            {
                let mut dst = block_out;
                let mut sh = self.scratch.shexp_out.as_device_ptr();
                let mut sc = self.scratch.shexp_gate_sc.as_device_ptr();
                let mut mi = m as i32;
                let mut di = d as i32;
                let mut p = [
                    &mut dst as *mut u64 as *mut c_void,
                    &mut sh as *mut u64 as *mut c_void,
                    &mut sc as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_shexp_gate_add_mt ABI.
                unsafe {
                    self.k.shexp_gate_add_mt.launch(
                        (((m * d + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            }

            {
                let mut flg = self.doorbell.m_flag.as_device_ptr();
                let mut seq = self.doorbell.m_seq.as_device_ptr();
                let mut p = [
                    &mut flg as *mut u64 as *mut c_void,
                    &mut seq as *mut u64 as *mut c_void,
                ];
                // SAFETY: Argument types match k_doorbell_wait ABI.
                unsafe {
                    self.k
                        .doorbell_wait
                        .launch((1, 1, 1), (1, 1, 1), 0, stream, &mut p)?;
                }
            }
            {
                let mut dst = block_out;
                let mut src_cpu = self.doorbell.m_out.as_device_ptr();
                let mut src_fetch = self.scratch.fetch_moe_out.as_device_ptr();
                let mut flg = self.doorbell.m_flag.as_device_ptr();
                let mut gp = groups_p;
                let mut si = (m * k_top) as i32;
                let mut tot = (m * d) as i32;
                let mut p = [
                    &mut dst as *mut u64 as *mut c_void,
                    &mut src_cpu as *mut u64 as *mut c_void,
                    &mut src_fetch as *mut u64 as *mut c_void,
                    &mut flg as *mut u64 as *mut c_void,
                    &mut gp as *mut u64 as *mut c_void,
                    &mut si as *mut i32 as *mut c_void,
                    &mut tot as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_add_from_mapped_and_fetch_mt ABI.
                unsafe {
                    self.k.add_from_mapped_and_fetch_mt.launch(
                        ((((m * d / 4) + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            }
        }

        self.launch_hc_combine_inplace(res_hc, block_out, hc_inj, m, stream)?;
        if n_layer > 0 {
            self.launch_hc_mean_tap_if_needed(n_layer - 1, res_hc, m, stream)?;
        }

        {
            let mut rh = res_hc;
            let mut sr = self.slot_ptrs.res_hc_after.as_device_ptr();
            let mut dp = desc_p;
            let mut hd = hc_dim as i32;
            let mut p = [
                &mut rh as *mut u64 as *mut c_void,
                &mut sr as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut hd as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_save_res_hc_segs ABI.
            unsafe {
                self.k.save_res_hc_segs.launch(
                    (((hc_dim + 255) / 256) as u32, m as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }

        if let Some(mtp_head) = &self.mtp_head {
            let last_off = ((m - 1) * hc_dim * 4) as u64;
            mtp_head
                .h_flat_buf
                .copy_from_dev_async(0, res_hc + last_off, hc_dim * 4, stream)?;
        }

        self.launch_hc_head_mix(
            res_hc,
            self.output_hc_norm.as_device_ptr(),
            &self.output_hc_down,
            &self.output_hc_up,
            mixed_f32,
            mixed_q8,
            m,
            stream,
        )?;
        self.launch_gemv(
            &self.output_weight,
            mixed_f32,
            mixed_q8,
            self.scratch.logits.as_device_ptr(),
            m,
            stream,
        )
    }

    fn reset_doorbell_flags(&mut self) {
        let h_seq = self.doorbell.m_seq.as_mut_ptr() as *mut u32;
        let h_flag = self.doorbell.m_flag.as_mut_ptr() as *mut u32;
        // SAFETY: m_seq and m_flag are 64-byte mapped-pinned buffers idle before graph launch.
        unsafe {
            core::ptr::write_volatile(h_seq, 0);
            core::ptr::write_volatile(h_flag, 0);
            core::ptr::write_volatile(h_flag.add(1), 0);
            core::ptr::write_volatile(h_flag.add(2), 0);
            core::ptr::write_volatile(h_flag.add(3), 0);
        }
        fence(Ordering::SeqCst);
    }

    fn run_doorbell_host_loop(&mut self, m: usize) -> Result<(), String> {
        let n_layer = self.layers.len();
        let d = self.cfg.n_embd;
        let k_top = self.cfg.n_expert_used;
        let k_len = m * k_top;
        let x_len = m * d;
        let x_q8_stride = (d / 32) * Q8_1_BLOCK_BYTES;
        let h_seq = self.doorbell.m_seq.as_ptr() as *const u32;
        let h_flag = self.doorbell.m_flag.as_mut_ptr() as *mut u32;
        let h_x = self.doorbell.m_x.as_ptr() as *const f32;
        let h_ids = self.doorbell.m_ids.as_ptr() as *const i32;
        let h_wts = self.doorbell.m_wts.as_ptr() as *const f32;
        let h_out = self.doorbell.m_out.as_mut_ptr() as *mut f32;

        let r4_active = self.cpu_moe.r4_store().is_some();
        let regime = PcieAutoTracker::regime_for_m(m);
        let allow_pcie_fetch = self.rt_cfg.decode_pcie_auto
            && !self.deterministic
            && m >= 2
            && !(m == 1 && r4_active)
            && self.vcache.pcie_auto.bus_share[regime] >= 0.05;

        let mut missed_by_layer: Vec<(usize, usize)> = Vec::with_capacity(n_layer * 8);
        let mut any_fetch = false;

        let loop_res: Result<(), String> = if !allow_pcie_fetch {
            let slot = DoorbellLayerSlot {
                h_seq,
                h_flag,
                h_x,
                h_ids,
                h_weights: h_wts,
                h_out,
                k_top,
                m_tokens: m,
            };
            let vcache = &mut self.vcache;
            let missed = &mut missed_by_layer;
            // SAFETY: Doorbell mapped-pinned buffers stay live until graph completes.
            let db_res = unsafe {
                self.cpu_moe.run_doorbell_token_loop(
                    self.cpu_pool,
                    n_layer,
                    &slot,
                    50_000,
                    |il, ids, wts, jobs| {
                        for t in 0..m {
                            for k in 0..k_top {
                                let idx = t * k_top + k;
                                let eid_i32 = ids[idx];
                                if eid_i32 < 0 {
                                    continue;
                                }
                                let eid = eid_i32 as usize;
                                if vcache.lookup(il, eid).is_none() {
                                    let w = if idx < wts.len() { wts[idx] } else { 1.0 };
                                    jobs.push((t, eid, w));
                                    if !missed
                                        .iter()
                                        .rev()
                                        .take(k_len)
                                        .any(|&(l, e)| l == il && e == eid)
                                    {
                                        missed.push((il, eid));
                                    }
                                }
                            }
                        }
                        Ok(false)
                    },
                    |il| {
                        // SAFETY: h_flag[2] is set by GPU k_doorbell_wait on 30s timeout.
                        if core::ptr::read_volatile(h_flag.add(2)) != 0 {
                            return Err(format!("doorbell GPU watchdog timeout at layer {il}"));
                        }
                        Ok(())
                    },
                )
            };
            match db_res {
                Ok(db_stats) => {
                    self.stats.moe_cpu_us += db_stats.cpu_moe_us;
                    Ok(())
                }
                Err(e) => Err(e),
            }
        } else {
            let mixed_f32 = self.scratch.mixed_f32.as_device_ptr();
            let mixed_q8 = self.scratch.mixed_q8.as_device_ptr();
            let fetch_out = self.scratch.fetch_moe_out.as_device_ptr();
            let mut cpu_jobs: Vec<(usize, usize, f32)> = Vec::with_capacity(k_len);
            let mut miss_groups: Vec<(usize, Vec<(usize, f32)>)> = Vec::with_capacity(k_len);
            let mut batch_buf: Vec<(usize, ExpertSlotPtrs)> = Vec::with_capacity(3);

            (|| -> Result<(), String> {
                for il in 0..n_layer {
                    let want = (il as u32).wrapping_add(1);
                    loop {
                        // SAFETY: h_seq and h_flag are live mapped-pinned doorbell buffers.
                        let cur = unsafe { core::ptr::read_volatile(h_seq) };
                        if cur >= want {
                            break;
                        }
                        // SAFETY: h_flag[2] is set by GPU k_doorbell_wait on 30s timeout.
                        if unsafe { core::ptr::read_volatile(h_flag.add(2)) } != 0 {
                            return Err(format!("doorbell GPU watchdog timeout at layer {il}"));
                        }
                        core::hint::spin_loop();
                    }
                    fence(Ordering::Acquire);

                    // SAFETY: GPU published k_len entries before incrementing m_seq >= want.
                    let ids = unsafe { core::slice::from_raw_parts(h_ids, k_len) };
                    // SAFETY: GPU published k_len entries before incrementing m_seq >= want.
                    let wts = unsafe { core::slice::from_raw_parts(h_wts, k_len) };

                    miss_groups.clear();
                    for t in 0..m {
                        for k in 0..k_top {
                            let idx = t * k_top + k;
                            let eid_i32 = ids[idx];
                            if eid_i32 < 0 {
                                continue;
                            }
                            let eid = eid_i32 as usize;
                            if self.vcache.lookup(il, eid).is_none() {
                                if let Some(entry) = miss_groups.iter_mut().find(|(e, _)| *e == eid) {
                                    entry.1.push((t, wts[idx]));
                                } else {
                                    miss_groups.push((eid, vec![(t, wts[idx])]));
                                    missed_by_layer.push((il, eid));
                                }
                            }
                        }
                    }

                    let mut fetch_used = false;
                    if !miss_groups.is_empty() {
                        miss_groups.sort_unstable_by(|a, b| {
                            b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0))
                        });
                        let shared_cnt = miss_groups
                            .iter()
                            .take_while(|(_, toks)| toks.len() >= 2)
                            .count();
                        let n_pcie = self.vcache.pcie_auto.pcie_miss_count_for_m(
                            m,
                            shared_cnt,
                            true,
                        );
                        let take_pcie = if n_pcie > 0 && n_pcie < miss_groups.len() {
                            n_pcie.min(shared_cnt)
                        } else {
                            0
                        };

                        cpu_jobs.clear();
                        for (eid, toks) in &miss_groups[take_pcie..] {
                            for &(t, w) in toks {
                                cpu_jobs.push((t, *eid, w));
                            }
                        }

                        // SAFETY: h_out is exclusively owned by host until m_flag[0] = want.
                        let out = unsafe { core::slice::from_raw_parts_mut(h_out, x_len) };
                        // SAFETY: GPU wrote h_x before publishing m_seq >= want.
                        let x = unsafe { core::slice::from_raw_parts(h_x, x_len) };

                        if take_pcie > 0 && !cpu_jobs.is_empty() {
                            fetch_used = true;
                            any_fetch = true;
                            let lay = self.vcache.layouts[il];
                            let lyr = self.cpu_moe.layers[il];
                            let r4_store = self.cpu_moe.r4_store();
                            let t_cpu = Instant::now();
                            // SAFETY: x, cpu_jobs, and out remain live until finish_bg below.
                            unsafe {
                                self.cpu_moe.launch_layer_batch_bg(
                                    self.cpu_pool,
                                    il,
                                    x,
                                    m,
                                    &cpu_jobs,
                                    out,
                                );
                            }
                            let stage_res: Result<(), String> = (|| {
                                let dax_ok = self.rt_cfg.dax_dma
                                    && r4_store.is_none()
                                    && self.dax_window.ensure_layer_pinned(
                                        &self.ctx,
                                        &lyr,
                                        self.cfg.n_expert,
                                    );
                                self.scratch.fetch_moe_out.memset_zero_async(
                                    0,
                                    m * d * 4,
                                    &self.stream_fetch,
                                )?;
                                let mut idx = 0usize;
                                while idx < take_pcie {
                                    if dax_ok {
                                        let eid = miss_groups[idx].0;
                                        let (si, ring_ptrs) =
                                            self.vcache.dma_ring.stage_expert_direct_dax(
                                                &lyr,
                                                &lay,
                                                eid,
                                                &self.stream_dma,
                                            )?;
                                        self.stream_fetch.wait_event(
                                            &self.vcache.dma_ring.dma_done_events[si],
                                        )?;
                                        for &(t, w) in &miss_groups[idx].1 {
                                            self.launch_moe_raw_fetch_single_add(
                                                &lay,
                                                ring_ptrs,
                                                w,
                                                mixed_f32 + (t * d * 4) as u64,
                                                mixed_q8 + (t * x_q8_stride) as u64,
                                                fetch_out + (t * d * 4) as u64,
                                                &self.stream_fetch,
                                            )?;
                                        }
                                        self.vcache
                                            .dma_ring
                                            .mark_ring_slot_done(si, &self.stream_fetch)?;
                                        idx += 1;
                                    } else {
                                        let take = (take_pcie - idx).min(3);
                                        let mut eids = [0usize; 3];
                                        for j in 0..take {
                                            eids[j] = miss_groups[idx + j].0;
                                        }
                                        batch_buf.clear();
                                        self.vcache.dma_ring.stage_experts_batch_r4(
                                            il,
                                            &lyr,
                                            &lay,
                                            &eids[..take],
                                            &self.stream_dma,
                                            r4_store.as_ref(),
                                            None,
                                            &mut batch_buf,
                                        )?;
                                        for j in 0..take {
                                            let (si, ring_ptrs) = batch_buf[j];
                                            self.stream_fetch.wait_event(
                                                &self.vcache.dma_ring.dma_done_events[si],
                                            )?;
                                            for &(t, w) in &miss_groups[idx + j].1 {
                                                self.launch_moe_raw_fetch_single_add(
                                                    &lay,
                                                    ring_ptrs,
                                                    w,
                                                    mixed_f32 + (t * d * 4) as u64,
                                                    mixed_q8 + (t * x_q8_stride) as u64,
                                                    fetch_out + (t * d * 4) as u64,
                                                    &self.stream_fetch,
                                                )?;
                                            }
                                            self.vcache
                                                .dma_ring
                                                .mark_ring_slot_done(si, &self.stream_fetch)?;
                                        }
                                        idx += take;
                                    }
                                }
                                self.ev_fetch_done.record(&self.stream_fetch)
                            })();
                            self.cpu_moe.finish_bg(self.cpu_pool);
                            self.stats.moe_cpu_us += t_cpu.elapsed().as_micros() as u64;
                            stage_res?;

                            let fetch_first = self.ev_fetch_done.query()?;
                            self.vcache.pcie_auto.observe_fetch_race(m, fetch_first);
                            if !fetch_first {
                                self.ev_fetch_done.synchronize()?;
                            }
                        } else if !cpu_jobs.is_empty() {
                            let t_cpu = Instant::now();
                            self.cpu_moe
                                .eval_layer_batch(self.cpu_pool, il, x, m, &cpu_jobs, out);
                            self.stats.moe_cpu_us += t_cpu.elapsed().as_micros() as u64;
                        }
                    }

                    // SAFETY: h_flag[3] signals fetch_moe_out participation before releasing h_flag[0].
                    unsafe {
                        core::ptr::write_volatile(
                            h_flag.add(3),
                            if fetch_used { 1u32 } else { 0u32 },
                        );
                    }
                    fence(Ordering::Release);
                    // SAFETY: h_flag[0] wakes GPU k_doorbell_wait for layer il.
                    unsafe {
                        core::ptr::write_volatile(h_flag, want);
                    }
                }
                Ok(())
            })()
        };

        if let Err(e) = loop_res {
            // SAFETY: h_flag[1] = 1 aborts GPU k_doorbell_wait cleanly on host error.
            unsafe {
                core::ptr::write_volatile(h_flag.add(1), 1u32);
            }
            fence(Ordering::Release);
            let _ = self.stream_compute.synchronize();
            return Err(e);
        }

        if self.vcache.can_h2d_promote_this_token() && !missed_by_layer.is_empty() {
            self.stream_dma.wait_event(&self.ev_compute_done)?;
            if any_fetch {
                self.stream_dma.wait_event(&self.ev_fetch_done)?;
            }
            let r4_store = self.cpu_moe.r4_store();
            let k_ref = &self.k;
            let d_dim = self.cfg.n_embd;
            let ff_dim = self.cfg.n_ff_exp;
            for &(il, eid) in &missed_by_layer {
                if !self.vcache.can_h2d_promote_this_token() {
                    break;
                }
                let lyr = self.cpu_moe.layers[il];
                let _ = self.vcache.maybe_promote_r4(
                    il,
                    eid,
                    &lyr,
                    r4_store.as_deref(),
                    &self.stream_dma,
                    |_il, ptrs, l, st| {
                        Self::repack_expert_slot_soa16(k_ref, d_dim, ff_dim, ptrs, l, st)
                    },
                    |_il, src_r4, dst_soa, l, st| {
                        Self::repack_expert_slot_r4_to_soa16(
                            k_ref, d_dim, ff_dim, src_r4, dst_soa, l, st,
                        )
                    },
                )?;
            }
            self.has_pending_promote = self.vcache.has_pending_promotes();
        }
        Ok(())
    }

    fn launch_mtp_draft_graph_body(
        &self,
        slot_id: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let mh = self
            .mtp_head
            .as_ref()
            .ok_or_else(|| "launch_mtp_draft_graph_body requires mtp_head".to_string())?;
        let blk = self
            .mtp_block
            .as_ref()
            .ok_or_else(|| "launch_mtp_draft_graph_body requires mtp_block".to_string())?;
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let hc_dim = self.cfg.hc_dim();
        let hc_lr = self.cfg.hc_low_rank;
        let ty_code = ty_to_embed_code(self.token_embd.ty)
            .ok_or_else(|| format!("unsupported token_embd quant {:?}", self.token_embd.ty))?;

        let m_step = self.doorbell.m_step.as_device_ptr();
        let d_step = self.doorbell.d_step.as_device_ptr();
        {
            let mut dst = self.scratch.tok_ids.as_device_ptr();
            let mut src = m_step;
            let mut n = 1i32;
            let mut p = [
                &mut dst as *mut u64 as *mut c_void,
                &mut src as *mut u64 as *mut c_void,
                &mut n as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_copy_i32_from_mapped ABI.
            unsafe {
                self.k
                    .copy_i32_from_mapped
                    .launch((1, 1, 1), (32, 1, 1), 0, stream, &mut p)?;
            }
        }
        {
            let mut dst = d_step;
            let mut src = m_step + 4;
            let mut n = 1i32;
            let mut p = [
                &mut dst as *mut u64 as *mut c_void,
                &mut src as *mut u64 as *mut c_void,
                &mut n as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_copy_i32_from_mapped ABI.
            unsafe {
                self.k
                    .copy_i32_from_mapped
                    .launch((1, 1, 1), (32, 1, 1), 0, stream, &mut p)?;
            }
        }

        let h_cur_ptr = self.scratch.res_hc.as_device_ptr();
        let mtp_res_p = mh.mtp_res_hc.as_device_ptr();
        let mtp_emb_p = mh.mtp_tok_emb.as_device_ptr();
        let eh_p = mh.eh_buf.as_device_ptr();
        let eh_q8_p = mh.eh_q8_buf.as_device_ptr();
        {
            let mut tbl = self.token_embd.dptr();
            let mut ids = self.scratch.tok_ids.as_device_ptr();
            let mut out = mtp_emb_p;
            let mut mi = 1i32;
            let mut di = d as i32;
            let mut tc = ty_code;
            let mut p = [
                &mut tbl as *mut u64 as *mut c_void,
                &mut ids as *mut u64 as *mut c_void,
                &mut out as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
                &mut tc as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_embed_gather_rows_f32 ABI.
            unsafe {
                self.k.embed_gather_rows_f32.launch(
                    (((d + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut hf = h_cur_ptr;
            let mut te = mtp_emb_p;
            let mut wh = mh.hnorm.as_device_ptr();
            let mut we = mh.enorm.as_device_ptr();
            let mut eo = eh_p;
            let mut di = d as i32;
            let mut hci = hc as i32;
            let mut eps = self.cfg.rms_eps;
            let mut p = [
                &mut hf as *mut u64 as *mut c_void,
                &mut te as *mut u64 as *mut c_void,
                &mut wh as *mut u64 as *mut c_void,
                &mut we as *mut u64 as *mut c_void,
                &mut eo as *mut u64 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut eps as *mut f32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_mtp_prep_eh ABI.
            unsafe {
                self.k
                    .mtp_prep_eh
                    .launch((2, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }
        if !ty_uses_f32_act(mh.eh_proj_ty) {
            self.launch_quantize_q8_1(eh_p, eh_q8_p, hc, 2 * d, stream)?;
        }
        self.launch_gemv_raw(
            mh.eh_proj_buf.as_device_ptr(),
            mh.eh_proj_ty,
            mh.eh_proj_soa,
            eh_p,
            eh_q8_p,
            mtp_res_p,
            hc,
            d,
            2 * d,
            stream,
        )?;

        let xn_f32 = self.scratch.xn_f32.as_device_ptr();
        let xn_q8 = self.scratch.xn_q8.as_device_ptr();
        let mixed_f32 = self.scratch.mixed_f32.as_device_ptr();
        let mixed_q8 = self.scratch.mixed_q8.as_device_ptr();
        let hc_inj = self.scratch.hc_inj.as_device_ptr();
        let block_out = self.scratch.block_out.as_device_ptr();
        let attn_q8 = if hc_di_needs_q8(&blk.hc_attn_di) {
            xn_q8
        } else {
            0u64
        };
        let ffn_q8 = if hc_di_needs_q8(&blk.hc_ffn_di) {
            xn_q8
        } else {
            0u64
        };

        self.launch_hc_grouped_rmsnorm(
            mtp_res_p,
            blk.hc_attn_norm.as_device_ptr(),
            xn_f32,
            attn_q8,
            1,
            stream,
        )?;
        self.launch_hc_mix_after_norm(
            &blk.hc_attn_di,
            &blk.hc_attn_up,
            xn_f32,
            xn_q8,
            mixed_f32,
            mixed_q8,
            hc_inj,
            1,
            false,
            stream,
        )?;
        match &blk.mixer {
            MixerLayerDev::Qsa(qsa) => {
                self.launch_qsa_qkv_proj(qsa, mixed_f32, mixed_q8, 1, stream)?;
                self.run_qsa_pos_attn_step(qsa, slot_id, d_step, stream)?;
                let attn_o = self.scratch.gdn_o.as_device_ptr();
                let attn_o_q8 = self.scratch.gdn_o_q8.as_device_ptr();
                self.launch_gemv(&qsa.attn_output, attn_o, attn_o_q8, block_out, 1, stream)?;
            }
            MixerLayerDev::Gdn(gdn) => {
                self.run_gdn_decode(
                    gdn,
                    &[slot_id],
                    true,
                    mixed_f32,
                    mixed_q8,
                    block_out,
                    1,
                    stream,
                )?;
            }
        }
        self.launch_hc_combine_grouped_rmsnorm(
            mtp_res_p,
            block_out,
            hc_inj,
            blk.hc_ffn_norm.as_device_ptr(),
            xn_f32,
            ffn_q8,
            1,
            stream,
        )?;
        self.launch_hc_mix_after_norm(
            &blk.hc_ffn_di,
            &blk.hc_ffn_up,
            xn_f32,
            xn_q8,
            mixed_f32,
            mixed_q8,
            hc_inj,
            1,
            false,
            stream,
        )?;
        self.run_moe_full_resident_m1_gpu(
            mh.layer,
            blk,
            mixed_f32,
            mixed_q8,
            block_out,
            false,
            stream,
        )?;
        self.launch_hc_combine_inplace(mtp_res_p, block_out, hc_inj, 1, stream)?;
        self.scratch
            .res_hc
            .copy_from_dev_async(0, mtp_res_p, hc_dim * 4, stream)?;

        let head_norm_q8 = if ty_uses_f32_act(mh.hc_head_down_ty) {
            0u64
        } else {
            xn_q8
        };
        self.launch_hc_grouped_rmsnorm(
            mtp_res_p,
            mh.hc_head_norm.as_device_ptr(),
            xn_f32,
            head_norm_q8,
            1,
            stream,
        )?;
        let raw_lo = self.scratch.hc_lo_inj.as_device_ptr();
        let lo_f32 = self.scratch.hc_lo_f32.as_device_ptr();
        let lo_q8 = self.scratch.hc_lo_q8.as_device_ptr();
        let fused_head_done = self.try_launch_hc_down_silu_m1(
            mh.hc_head_down_buf.as_device_ptr(),
            mh.hc_head_down_ty,
            mh.hc_head_down_soa,
            hc_lr,
            None,
            xn_f32,
            xn_q8,
            lo_f32,
            0,
            stream,
        )?;
        if !fused_head_done {
            self.launch_gemv_raw(
                mh.hc_head_down_buf.as_device_ptr(),
                mh.hc_head_down_ty,
                mh.hc_head_down_soa,
                xn_f32,
                xn_q8,
                raw_lo,
                1,
                hc_lr,
                hc_dim,
                stream,
            )?;
            let mut rp = raw_lo;
            let mut lp = lo_f32;
            let mut zp = 0u64;
            let mut mi = 1i32;
            let mut lri = hc_lr as i32;
            let mut hci = hc as i32;
            let mut fstride = hc_lr as i32;
            let mut p = [
                &mut rp as *mut u64 as *mut c_void,
                &mut lp as *mut u64 as *mut c_void,
                &mut zp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut lri as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut fstride as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_hc_silu_scale_split ABI.
            unsafe {
                self.k.hc_silu_scale_split.launch(
                    (((hc_lr + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        if hc_lr <= 512 && mh.hc_head_up_ty == GgmlType::BF16 {
            let nb32 = (d / 32) as u32;
            let mut wp = mh.hc_head_up_buf.as_device_ptr();
            let mut lp = lo_f32;
            let mut xnp = xn_f32;
            let mut mf = mixed_f32;
            let mut mq = mixed_q8;
            let mut di = d as i32;
            let mut hci = hc as i32;
            let mut lri = hc_lr as i32;
            let mut p = [
                &mut wp as *mut u64 as *mut c_void,
                &mut lp as *mut u64 as *mut c_void,
                &mut xnp as *mut u64 as *mut c_void,
                &mut mf as *mut u64 as *mut c_void,
                &mut mq as *mut u64 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut lri as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_hc_up_mix_bf16_q8_1_m1 ABI.
            unsafe {
                self.k
                    .hc_up_mix_bf16_q8_1_m1
                    .launch((nb32, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        } else if hc_lr <= 512
            && mh.hc_head_up_ty == GgmlType::Q8_0
            && mh.hc_head_up_soa
            && (hc_lr & 31) == 0
        {
            let nb32 = (d / 32) as u32;
            let mut wp = mh.hc_head_up_buf.as_device_ptr();
            let mut lp = lo_f32;
            let mut xnp = xn_f32;
            let mut mf = mixed_f32;
            let mut mq = mixed_q8;
            let mut di = d as i32;
            let mut hci = hc as i32;
            let mut lri = hc_lr as i32;
            let mut p = [
                &mut wp as *mut u64 as *mut c_void,
                &mut lp as *mut u64 as *mut c_void,
                &mut xnp as *mut u64 as *mut c_void,
                &mut mf as *mut u64 as *mut c_void,
                &mut mq as *mut u64 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut lri as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_hc_up_mix_q8_0_q8_1_m1 ABI.
            unsafe {
                self.k
                    .hc_up_mix_q8_0_q8_1_m1
                    .launch((nb32, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        } else {
            if !ty_uses_f32_act(mh.hc_head_up_ty) {
                self.launch_quantize_q8_1(lo_f32, lo_q8, 1, hc_lr, stream)?;
            }
            let gate_p = self.scratch.hc_gate.as_device_ptr();
            self.launch_gemv_raw(
                mh.hc_head_up_buf.as_device_ptr(),
                mh.hc_head_up_ty,
                mh.hc_head_up_soa,
                lo_f32,
                lo_q8,
                gate_p,
                1,
                hc_dim,
                hc_lr,
                stream,
            )?;
            let mut xnp = xn_f32;
            let mut gp = gate_p;
            let mut mf = mixed_f32;
            let mut mq = mixed_q8;
            let mut mi = 1i32;
            let mut di = d as i32;
            let mut hci = hc as i32;
            let mut p = [
                &mut xnp as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut mf as *mut u64 as *mut c_void,
                &mut mq as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_hc_mix_q8_1 ABI.
            unsafe {
                self.k.hc_mix_q8_1.launch(
                    (((d / 32 + 3) / 4) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        let lp = self.scratch.logits.as_device_ptr();
        self.launch_gemv(&self.output_weight, mixed_f32, mixed_q8, lp, 1, stream)?;
        self.launch_argmax_top1_prob_to_mapped(lp, m_step + 56, stream)
    }

    fn write_batch_step_desc(&mut self, desc: BatchStepDesc) {
        // SAFETY: m_batch_desc is page-aligned mapped-pinned memory sized for BatchStepDesc.
        unsafe {
            core::ptr::write_volatile(
                self.doorbell.m_batch_desc.as_mut_ptr() as *mut BatchStepDesc,
                desc,
            );
        }
        fence(Ordering::SeqCst);
    }

    fn run_batch_segs_forward(
        &mut self,
        desc: BatchStepDesc,
        m: usize,
        has_ple_prefetched: bool,
        compact: bool,
    ) -> Result<LogitsOutput, String> {
        let doorbell_mode = !self.vcache.full_resident;
        self.vcache.sync_device_tables(&self.stream_compute)?;
        if has_ple_prefetched {
            self.stream_compute.wait_event(&self.ev_engram_done)?;
        }
        self.write_batch_step_desc(desc);
        if doorbell_mode {
            self.reset_doorbell_flags();
        }

        if self.rt_cfg.use_cuda_graphs {
            let base_phase = if doorbell_mode {
                PHASE_BATCH_SEGS_DOORBELL
            } else {
                PHASE_BATCH_SEGS_FULL_RES
            };
            let phase = base_phase
                | if self.capture_dflash2_taps {
                    PHASE_FLAG_DFLASH2_TAPS
                } else {
                    0
                };
            let key = DecodeGraphKey {
                slot_id: 0,
                layer: 0,
                phase,
                batch_m: m,
            };
            if let Some(exec) = self.graphs.get(&key) {
                exec.launch(&self.stream_compute)?;
                self.stats.graph_launches += 1;
            } else {
                self.stream_compute.begin_capture()?;
                let cap_res =
                    self.launch_batch_segs_graph_body(m, doorbell_mode, &self.stream_compute);
                if let Err(e) = cap_res {
                    let _ = self.stream_compute.end_capture_instantiate();
                    return Err(e);
                }
                let exec = self.stream_compute.end_capture_instantiate()?;
                exec.launch(&self.stream_compute)?;
                self.graphs.insert(key, exec);
                self.stats.graph_launches += 1;
            }
        } else {
            self.launch_batch_segs_graph_body(m, doorbell_mode, &self.stream_compute)?;
        }

        self.ev_compute_done.record(&self.stream_compute)?;
        let n_logits = m * self.vocab_size;
        if compact {
            self.launch_compact_logits_topk64_z(m, &self.stream_compute)?;
        } else {
            let h_sl = self.scratch.h_logits.as_mut_slice();
            // SAFETY: h_logits is page-aligned pinned memory holding >= DECODE_BATCH_MAX * vocab_size f32 elements.
            let dst = unsafe {
                core::slice::from_raw_parts_mut(h_sl.as_mut_ptr() as *mut f32, n_logits)
            };
            self.scratch
                .logits
                .download_at_async(0, dst, &self.stream_compute)?;
        }

        if doorbell_mode {
            self.run_doorbell_host_loop(m)?;
        }

        self.stream_compute.synchronize()?;
        self.last_logits_m = m;
        if compact {
            Ok(LogitsOutput::Compact(self.read_compact_logits_wire(m)))
        } else {
            let h_sl = self.scratch.h_logits.as_slice();
            // SAFETY: h_logits holds n_logits valid f32 logits after stream_compute synchronization.
            let src = unsafe { core::slice::from_raw_parts(h_sl.as_ptr() as *const f32, n_logits) };
            Ok(LogitsOutput::Full(src.to_vec()))
        }
    }

    fn forward_token_slot_inner(
        &mut self,
        slot_id: usize,
        tok: i32,
        compact_inv_temp: Option<f32>,
    ) -> Result<LogitsOutput, String> {
        self.ctx.set_current()?;
        self.release_held_prefill_macro_vmm()?;
        if let Some(df) = self.dflash2.as_ref() {
            if df.tap_inflight {
                self.stream_compute.wait_event(&df.ev_tap_done)?;
            }
        }
        if slot_id >= self.slots.len() {
            return Err(format!(
                "forward_token_slot invalid slot {slot_id} >= {}",
                self.slots.len()
            ));
        }
        self.ensure_spec_committed(slot_id)?;
        if self.slots[slot_id].seq_len >= self.max_ctx {
            return Err(format!(
                "slot {slot_id} reached max_ctx {}",
                self.max_ctx
            ));
        }
        let pos = self.slots[slot_id].seq_len;
        let t0 = Instant::now();
        self.ensure_kv_mapped(slot_id, pos + 1)?;
        let _ = self.vcache.begin_token()?;
        self.has_pending_promote = self.vcache.has_pending_promotes();
        let has_ple_prefetched = self.launch_ple_prefetch_seq(slot_id, &[tok])?;
        let res_hc = self.scratch.res_hc.as_device_ptr();

        let all_soa16 = self.vcache.layouts[..self.layers.len()]
            .iter()
            .all(|l| l.gu_soa16 && l.down_soa16);
        let gqa_ok = self.cfg.n_head / self.cfg.n_head_kv <= 16;

        let can_full_graph =
            self.rt_cfg.use_cuda_graphs && self.vcache.full_resident && all_soa16 && gqa_ok;
        let can_doorbell_graph = self.rt_cfg.doorbell_graph
            && self.rt_cfg.use_cuda_graphs
            && !self.vcache.full_resident
            && all_soa16
            && gqa_ok;

        let out = if can_full_graph || can_doorbell_graph {
            self.vcache.sync_device_tables(&self.stream_compute)?;
            if has_ple_prefetched {
                self.stream_compute.wait_event(&self.ev_engram_done)?;
            }
            {
                let step_ptr = self.doorbell.m_step.as_mut_ptr() as *mut i32;
                // SAFETY: m_step is 64-byte mapped-pinned host buffer aligned to page boundary.
                unsafe {
                    core::ptr::write_volatile(step_ptr, tok);
                    core::ptr::write_volatile(step_ptr.add(1), pos as i32);
                }
                fence(Ordering::SeqCst);
            }
            if let Some(inv_t) = compact_inv_temp {
                let mut desc = BatchStepDesc::default();
                desc.n_rows = 1;
                desc.inv_temps[0] = inv_t;
                desc.top_k_req = if inv_t <= 0.0 {
                    1
                } else {
                    COMPACT_LOGITS_TOP_K as i32
                };
                self.write_batch_step_desc(desc);
            }
            if can_doorbell_graph {
                self.reset_doorbell_flags();
            }

            let base_phase = if can_doorbell_graph {
                PHASE_WHOLE_TOKEN_DOORBELL
            } else {
                PHASE_FULL_RESIDENT_STEP
            };
            let phase = base_phase
                | if self.capture_dflash2_taps {
                    PHASE_FLAG_DFLASH2_TAPS
                } else {
                    0
                };
            let key = DecodeGraphKey {
                slot_id,
                layer: 0,
                phase,
                batch_m: 1,
            };
            if let Some(exec) = self.graphs.get(&key) {
                exec.launch(&self.stream_compute)?;
                self.stats.graph_launches += 1;
            } else {
                self.stream_compute.begin_capture()?;
                let cap_res = self.launch_whole_token_graph_body(
                    slot_id,
                    can_doorbell_graph,
                    &self.stream_compute,
                );
                if let Err(e) = cap_res {
                    let _ = self.stream_compute.end_capture_instantiate();
                    return Err(e);
                }
                let exec = self.stream_compute.end_capture_instantiate()?;
                exec.launch(&self.stream_compute)?;
                self.graphs.insert(key, exec);
                self.stats.graph_launches += 1;
            }

            self.ev_compute_done.record(&self.stream_compute)?;
            if compact_inv_temp.is_some() {
                self.launch_compact_logits_topk64_z(1, &self.stream_compute)?;
            } else {
                let h_sl = self.scratch.h_logits.as_mut_slice();
                // SAFETY: h_logits is page-aligned pinned memory holding >= vocab_size f32 elements.
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(h_sl.as_mut_ptr() as *mut f32, self.vocab_size)
                };
                self.scratch
                    .logits
                    .download_at_async(0, dst, &self.stream_compute)?;
            }

            if can_doorbell_graph {
                self.run_doorbell_host_loop(1)?;
            }

            self.stream_compute.synchronize()?;
            self.last_logits_m = 1;
            if compact_inv_temp.is_some() {
                LogitsOutput::Compact(self.read_compact_logits_wire(1))
            } else {
                let h_sl = self.scratch.h_logits.as_slice();
                // SAFETY: h_logits holds vocab_size valid f32 logits after stream_compute synchronization.
                let src = unsafe {
                    core::slice::from_raw_parts(h_sl.as_ptr() as *const f32, self.vocab_size)
                };
                LogitsOutput::Full(src.to_vec())
            }
        } else {
            self.embed_tokens_to_hc4(&[tok], res_hc, &self.stream_compute)?;
            self.run_trunk_layers_decode(
                &[slot_id],
                &[pos],
                true,
                1,
                self.rt_cfg.use_cuda_graphs,
            )?;
            if let Some(inv_t) = compact_inv_temp {
                LogitsOutput::Compact(self.compute_final_logits_compact(res_hc, 1, &[inv_t])?)
            } else {
                LogitsOutput::Full(self.compute_final_logits(res_hc, 1)?)
            }
        };

        self.slots[slot_id].seq_len += 1;
        self.slots[slot_id].token_history.push(tok);
        if self.dflash2.is_some() {
            self.dflash2_ingest_taps_small(slot_id, pos, &[tok])?;
        }
        self.stats.decode_tokens += 1;
        self.stats.trunk_us += t0.elapsed().as_micros() as u64;
        Ok(out)
    }

    pub fn forward_token_slot(&mut self, slot_id: usize, tok: i32) -> Result<Vec<f32>, String> {
        match self.forward_token_slot_inner(slot_id, tok, None)? {
            LogitsOutput::Full(v) => Ok(v),
            LogitsOutput::Compact(_) => unreachable!(),
        }
    }

    pub fn forward_token_slot_compact(
        &mut self,
        slot_id: usize,
        tok: i32,
        inv_temp: f32,
    ) -> Result<CompactLogitsRow, String> {
        match self.forward_token_slot_inner(slot_id, tok, Some(inv_temp))? {
            LogitsOutput::Compact(mut v) => Ok(v.remove(0)),
            LogitsOutput::Full(_) => unreachable!(),
        }
    }

    fn forward_batch_slots_inner(
        &mut self,
        slot_ids: &[usize],
        tokens: &[i32],
        compact_inv_temps: Option<&[f32]>,
    ) -> Result<LogitsOutput, String> {
        self.ctx.set_current()?;
        self.release_held_prefill_macro_vmm()?;
        if let Some(df) = self.dflash2.as_ref() {
            if df.tap_inflight {
                self.stream_compute.wait_event(&df.ev_tap_done)?;
            }
        }
        let m = tokens.len();
        if m == 0 || m != slot_ids.len() {
            return Err("forward_batch_slots requires non-empty equal slot_ids/tokens".to_string());
        }
        if let Some(its) = compact_inv_temps {
            if its.len() != m {
                return Err(format!(
                    "forward_batch_slots_compact inv_temps len {} != {m}",
                    its.len()
                ));
            }
        }
        if m == 1 {
            return self.forward_token_slot_inner(
                slot_ids[0],
                tokens[0],
                compact_inv_temps.map(|its| its[0]),
            );
        }
        if m > DECODE_BATCH_MAX {
            return Err(format!("forward_batch_slots m={m} > {DECODE_BATCH_MAX}"));
        }

        let mut seen_commit: Vec<usize> = Vec::with_capacity(m);
        for &sid in slot_ids {
            if sid >= self.slots.len() {
                return Err(format!(
                    "forward_batch_slots invalid slot {sid} >= {}",
                    self.slots.len()
                ));
            }
            if !seen_commit.contains(&sid) {
                seen_commit.push(sid);
                self.ensure_spec_committed(sid)?;
            }
        }

        let mut per_slot_cnt: BTreeMap<usize, usize> = BTreeMap::new();
        let mut positions = Vec::with_capacity(m);
        for &sid in slot_ids {
            let cnt = per_slot_cnt.entry(sid).or_insert(0);
            let p = self.slots[sid].seq_len + *cnt;
            if p >= self.max_ctx {
                return Err(format!("slot {sid} reached max_ctx {}", self.max_ctx));
            }
            positions.push(p);
            *cnt += 1;
        }
        for (&sid, &cnt) in &per_slot_cnt {
            let needed = self.slots[sid].seq_len + cnt;
            self.ensure_kv_mapped(sid, needed)?;
        }

        let mut desc = BatchStepDesc::default();
        desc.n_rows = m as i32;
        let mut contiguous_segs = true;
        let mut closed_slots: Vec<usize> = Vec::with_capacity(m);
        let mut cur_seg: Option<usize> = None;
        let mut n_segs = 0usize;
        let mut need_k = 1i32;

        for t in 0..m {
            let sid = slot_ids[t];
            desc.tok_ids[t] = tokens[t];
            desc.row_pos[t] = positions[t] as i32;
            desc.row_slot[t] = sid as i32;
            if let Some(its) = compact_inv_temps {
                desc.inv_temps[t] = its[t];
                if its[t] > 0.0 {
                    need_k = COMPACT_LOGITS_TOP_K as i32;
                }
            }
            let same_as_cur = cur_seg
                .map(|si| desc.segs[si].slot_id as usize == sid)
                .unwrap_or(false);
            if same_as_cur {
                let si = cur_seg.unwrap();
                desc.segs[si].row_len += 1;
                desc.row_seg[t] = si as i32;
            } else {
                if let Some(prev_si) = cur_seg {
                    closed_slots.push(desc.segs[prev_si].slot_id as usize);
                }
                if closed_slots.contains(&sid) {
                    contiguous_segs = false;
                }
                let si = n_segs;
                let seg_shadowed = self.spec_shadow_ref(sid).is_some_and(|sh| sh.valid);
                desc.segs[si] = BatchSegDesc {
                    slot_id: sid as i32,
                    row_off: t as i32,
                    row_len: 1,
                    start_pos: positions[t] as i32,
                    write_back: if seg_shadowed { 0 } else { 1 },
                    pad0: 0,
                    pad1: 0,
                    pad2: 0,
                };
                desc.row_seg[t] = si as i32;
                cur_seg = Some(si);
                n_segs += 1;
            }
        }
        desc.n_segs = n_segs as i32;
        desc.top_k_req = need_k;

        let t0 = Instant::now();
        let _ = self.vcache.begin_token()?;
        self.has_pending_promote = self.vcache.has_pending_promotes();
        let has_ple_prefetched = self.launch_ple_prefetch_batch(slot_ids, tokens)?;
        let res_hc = self.scratch.res_hc.as_device_ptr();

        let all_soa16 = self.vcache.layouts[..self.layers.len()]
            .iter()
            .all(|l| l.gu_soa16 && l.down_soa16);
        let gqa_ok = self.cfg.n_head / self.cfg.n_head_kv <= 16;
        let mt_ok = m * self.cfg.n_expert_used <= 128;
        let can_batch_segs = contiguous_segs
            && !self.rt_cfg.qsa_kv_host
            && all_soa16
            && gqa_ok
            && mt_ok
            && (self.vcache.full_resident || self.rt_cfg.doorbell_graph);

        let out = if can_batch_segs {
            self.run_batch_segs_forward(
                desc,
                m,
                has_ple_prefetched,
                compact_inv_temps.is_some(),
            )?
        } else {
            self.embed_tokens_to_hc4(tokens, res_hc, &self.stream_compute)?;
            self.run_trunk_layers_decode(slot_ids, &positions, false, m, false)?;
            if let Some(its) = compact_inv_temps {
                LogitsOutput::Compact(self.compute_final_logits_compact(res_hc, m, its)?)
            } else {
                LogitsOutput::Full(self.compute_final_logits(res_hc, m)?)
            }
        };

        for (&sid, &tok) in slot_ids.iter().zip(tokens.iter()) {
            self.slots[sid].seq_len += 1;
            self.slots[sid].token_history.push(tok);
        }
        let mut any_shadowed = false;
        for si in 0..n_segs {
            let seg = desc.segs[si];
            if seg.write_back == 0 {
                any_shadowed = true;
                let sid = seg.slot_id as usize;
                let cnt = seg.row_len as usize;
                if let Some(sh) = self.spec_shadow_mut(sid) {
                    if sh.valid {
                        sh.verified_m = cnt;
                        sh.recorded_replay = cnt <= SPEC_SHADOW_MAX_M;
                        sh.needs_commit = can_batch_segs;
                    }
                }
            }
        }
        if self.dflash2.is_some() {
            if !any_shadowed {
                self.dflash2_ingest_taps_batch(slot_ids, &positions, tokens)?;
            } else {
                for si in 0..n_segs {
                    let seg = desc.segs[si];
                    let sid = seg.slot_id as usize;
                    let off = seg.row_off as usize;
                    let len = seg.row_len as usize;
                    let sp = seg.start_pos as usize;
                    if seg.write_back == 0 {
                        self.dflash2_record_pending_spec_at(
                            sid,
                            sp,
                            &tokens[off..off + len],
                            off,
                        );
                    } else {
                        self.dflash2_ingest_taps_small_at(
                            sid,
                            sp,
                            &tokens[off..off + len],
                            off,
                        )?;
                    }
                }
            }
        }
        self.stats.decode_tokens += m as u64;
        self.stats.trunk_us += t0.elapsed().as_micros() as u64;
        Ok(out)
    }

    pub fn forward_batch_slots(
        &mut self,
        slot_ids: &[usize],
        tokens: &[i32],
    ) -> Result<Vec<f32>, String> {
        match self.forward_batch_slots_inner(slot_ids, tokens, None)? {
            LogitsOutput::Full(v) => Ok(v),
            LogitsOutput::Compact(_) => unreachable!(),
        }
    }

    pub fn forward_batch_slots_compact(
        &mut self,
        slot_ids: &[usize],
        tokens: &[i32],
        inv_temps: &[f32],
    ) -> Result<Vec<CompactLogitsRow>, String> {
        match self.forward_batch_slots_inner(slot_ids, tokens, Some(inv_temps))? {
            LogitsOutput::Compact(v) => Ok(v),
            LogitsOutput::Full(_) => unreachable!(),
        }
    }

    fn forward_chunk_spec_for_slot_inner(
        &mut self,
        slot_id: usize,
        tokens: &[i32],
        compact_inv_temp: Option<f32>,
    ) -> Result<LogitsOutput, String> {
        self.ctx.set_current()?;
        self.release_held_prefill_macro_vmm()?;
        if let Some(df) = self.dflash2.as_ref() {
            if df.tap_inflight {
                self.stream_compute.wait_event(&df.ev_tap_done)?;
            }
        }
        if slot_id >= self.slots.len() {
            return Err(format!(
                "forward_chunk_spec_for_slot invalid slot {slot_id} >= {}",
                self.slots.len()
            ));
        }
        let m = tokens.len();
        if m == 0 {
            return Ok(if compact_inv_temp.is_some() {
                LogitsOutput::Compact(Vec::new())
            } else {
                LogitsOutput::Full(Vec::new())
            });
        }
        self.ensure_spec_committed(slot_id)?;
        let has_active_shadow = self.spec_shadow_ref(slot_id).is_some_and(|sh| sh.valid);
        if m == 1 && !has_active_shadow {
            return self.forward_token_slot_inner(slot_id, tokens[0], compact_inv_temp);
        }
        if m > DECODE_BATCH_MAX {
            return Err(format!(
                "forward_chunk_spec_for_slot m={m} exceeds max spec {DECODE_BATCH_MAX}"
            ));
        }
        let start_pos = self.slots[slot_id].seq_len;
        if start_pos + m > self.max_ctx {
            return Err(format!(
                "slot {slot_id} spec chunk {start_pos}+{m} > max_ctx {}",
                self.max_ctx
            ));
        }
        self.ensure_kv_mapped(slot_id, start_pos + m)?;
        let t0 = Instant::now();
        let _ = self.vcache.begin_token()?;
        self.has_pending_promote = self.vcache.has_pending_promotes();
        let has_ple_prefetched = self.launch_ple_prefetch_seq(slot_id, tokens)?;
        let res_hc = self.scratch.res_hc.as_device_ptr();

        let all_soa16 = self.vcache.layouts[..self.layers.len()]
            .iter()
            .all(|l| l.gu_soa16 && l.down_soa16);
        let gqa_ok = self.cfg.n_head / self.cfg.n_head_kv <= 16;
        let mt_ok = m * self.cfg.n_expert_used <= 128;
        let can_batch_segs = !self.rt_cfg.qsa_kv_host
            && all_soa16
            && gqa_ok
            && mt_ok
            && (self.vcache.full_resident || self.rt_cfg.doorbell_graph);

        let inv_t = compact_inv_temp.unwrap_or(0.0);
        let mut desc = BatchStepDesc::default();
        desc.n_rows = m as i32;
        desc.n_segs = 1;
        desc.top_k_req = if compact_inv_temp.is_some() && inv_t > 0.0 {
            COMPACT_LOGITS_TOP_K as i32
        } else {
            1
        };
        desc.segs[0] = BatchSegDesc {
            slot_id: slot_id as i32,
            row_off: 0,
            row_len: m as i32,
            start_pos: start_pos as i32,
            write_back: if has_active_shadow { 0 } else { 1 },
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        for i in 0..m {
            desc.tok_ids[i] = tokens[i];
            desc.row_pos[i] = (start_pos + i) as i32;
            desc.row_slot[i] = slot_id as i32;
            desc.row_seg[i] = 0;
            desc.inv_temps[i] = inv_t;
        }

        let used_non_mutating = can_batch_segs && has_active_shadow;
        let out = if can_batch_segs {
            self.run_batch_segs_forward(
                desc,
                m,
                has_ple_prefetched,
                compact_inv_temp.is_some(),
            )?
        } else {
            let positions: Vec<usize> = (0..m).map(|i| start_pos + i).collect();
            self.embed_tokens_to_hc4(tokens, res_hc, &self.stream_compute)?;
            self.run_trunk_layers_decode(&[slot_id], &positions, true, m, false)?;
            if let Some(it) = compact_inv_temp {
                let its = vec![it; m];
                LogitsOutput::Compact(self.compute_final_logits_compact(res_hc, m, &its)?)
            } else {
                LogitsOutput::Full(self.compute_final_logits(res_hc, m)?)
            }
        };

        self.slots[slot_id].seq_len += m;
        self.slots[slot_id].token_history.extend_from_slice(tokens);
        if let Some(sh) = self.spec_shadow_mut(slot_id) {
            if sh.valid {
                sh.verified_m = m;
                sh.recorded_replay = m <= SPEC_SHADOW_MAX_M;
                sh.needs_commit = used_non_mutating;
            }
        }
        if self.dflash2.is_some() {
            self.dflash2_record_pending_spec(slot_id, start_pos, tokens);
        }
        self.stats.decode_tokens += m as u64;
        self.stats.trunk_us += t0.elapsed().as_micros() as u64;
        Ok(out)
    }

    pub fn forward_chunk_spec_for_slot(
        &mut self,
        slot_id: usize,
        tokens: &[i32],
    ) -> Result<Vec<f32>, String> {
        match self.forward_chunk_spec_for_slot_inner(slot_id, tokens, None)? {
            LogitsOutput::Full(v) => Ok(v),
            LogitsOutput::Compact(_) => unreachable!(),
        }
    }

    pub fn forward_chunk_spec_for_slot_compact(
        &mut self,
        slot_id: usize,
        tokens: &[i32],
        inv_temp: f32,
    ) -> Result<Vec<CompactLogitsRow>, String> {
        match self.forward_chunk_spec_for_slot_inner(slot_id, tokens, Some(inv_temp))? {
            LogitsOutput::Compact(v) => Ok(v),
            LogitsOutput::Full(_) => unreachable!(),
        }
    }

    pub fn mtp_draft_k(
        &mut self,
        slot_id: usize,
        seed_token: i32,
        k_steps: usize,
    ) -> Result<MtpDraftResult, String> {
        self.ctx.set_current()?;
        if !self.cfg.has_mtp() || self.mtp_head.is_none() || self.mtp_block.is_none() || k_steps == 0 {
            return Ok(MtpDraftResult::default());
        }
        self.ensure_spec_committed(slot_id)?;
        self.ensure_kv_mapped(slot_id, self.slots[slot_id].seq_len + k_steps)?;
        let t0 = Instant::now();
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let hc_dim = self.cfg.hc_dim();
        let mtp_layer_idx = self.mtp_head.as_ref().unwrap().layer;
        let ty_code = ty_to_embed_code(self.token_embd.ty)
            .ok_or_else(|| format!("unsupported token_embd quant {:?}", self.token_embd.ty))?;

        let mut draft_tokens = Vec::with_capacity(k_steps);
        let mut draft_probs = Vec::with_capacity(k_steps);
        let mut cur_tok = seed_token;
        let mut mtp_pos = self.slots[slot_id].seq_len.saturating_sub(1);

        let h_cur_ptr = self.scratch.res_hc.as_device_ptr();
        {
            let mtp_h = self.mtp_head.as_ref().unwrap();
            self.scratch.res_hc.copy_from_dev_async(
                0,
                mtp_h.h_flat_buf.as_device_ptr(),
                hc_dim * 4,
                &self.stream_compute,
            )?;
        }

        let mtp_lay = self.vcache.layouts[mtp_layer_idx];
        let gqa_ok = self.cfg.n_head / self.cfg.n_head_kv <= 16;
        let can_mtp_graph = self.rt_cfg.use_cuda_graphs
            && self.vcache.full_resident
            && mtp_lay.gu_soa16
            && mtp_lay.down_soa16
            && gqa_ok;

        if can_mtp_graph {
            self.vcache.sync_device_tables(&self.stream_compute)?;
            let key = DecodeGraphKey {
                slot_id,
                layer: 0,
                phase: PHASE_MTP_DRAFT,
                batch_m: 1,
            };
            for _ in 0..k_steps {
                if mtp_pos >= self.max_ctx {
                    break;
                }
                {
                    let step_ptr = self.doorbell.m_step.as_mut_ptr() as *mut i32;
                    // SAFETY: m_step is 64-byte mapped-pinned host buffer aligned to page boundary.
                    unsafe {
                        core::ptr::write_volatile(step_ptr, cur_tok);
                        core::ptr::write_volatile(step_ptr.add(1), mtp_pos as i32);
                    }
                    fence(Ordering::SeqCst);
                }
                if let Some(exec) = self.graphs.get(&key) {
                    exec.launch(&self.stream_compute)?;
                    self.stats.graph_launches += 1;
                } else {
                    self.stream_compute.begin_capture()?;
                    let cap_res = self.launch_mtp_draft_graph_body(slot_id, &self.stream_compute);
                    if let Err(e) = cap_res {
                        let _ = self.stream_compute.end_capture_instantiate();
                        return Err(e);
                    }
                    let exec = self.stream_compute.end_capture_instantiate()?;
                    exec.launch(&self.stream_compute)?;
                    self.graphs.insert(key, exec);
                    self.stats.graph_launches += 1;
                }
                self.stream_compute.synchronize()?;
                let (next_tok, prob) = {
                    let step_ptr = self.doorbell.m_step.as_ptr() as *const i32;
                    // SAFETY: GPU k_argmax_top1_prob_s2 wrote m_step[14..16] before stream sync.
                    unsafe {
                        let tok = core::ptr::read_volatile(step_ptr.add(14));
                        let p_bits = core::ptr::read_volatile(step_ptr.add(15)) as u32;
                        (tok, f32::from_bits(p_bits))
                    }
                };
                draft_tokens.push(next_tok);
                draft_probs.push(prob);
                cur_tok = next_tok;
                mtp_pos += 1;
            }
            let elapsed_us = t0.elapsed().as_micros() as u64;
            self.stats.mtp_us += elapsed_us;
            self.stats.mtp_drafted += draft_tokens.len() as u64;
            return Ok(MtpDraftResult {
                draft_tokens,
                draft_probs,
                elapsed_us,
            });
        }

        for _ in 0..k_steps {
            if mtp_pos >= self.max_ctx {
                break;
            }
            let (enorm_p, hnorm_p, eh_p, eh_q8_p, eh_w_p, eh_w_ty, eh_w_soa, mtp_res_p, mtp_emb_p, head_norm_p, head_dn_p, head_dn_ty, head_dn_soa, head_up_p, head_up_ty, head_up_soa) = {
                let mh = self.mtp_head.as_ref().unwrap();
                (
                    mh.enorm.as_device_ptr(),
                    mh.hnorm.as_device_ptr(),
                    mh.eh_buf.as_device_ptr(),
                    mh.eh_q8_buf.as_device_ptr(),
                    mh.eh_proj_buf.as_device_ptr(),
                    mh.eh_proj_ty,
                    mh.eh_proj_soa,
                    mh.mtp_res_hc.as_device_ptr(),
                    mh.mtp_tok_emb.as_device_ptr(),
                    mh.hc_head_norm.as_device_ptr(),
                    mh.hc_head_down_buf.as_device_ptr(),
                    mh.hc_head_down_ty,
                    mh.hc_head_down_soa,
                    mh.hc_head_up_buf.as_device_ptr(),
                    mh.hc_head_up_ty,
                    mh.hc_head_up_soa,
                )
            };

            self.scratch
                .tok_ids
                .upload_async(&[cur_tok], &self.stream_compute)?;
            {
                let mut tbl = self.token_embd.dptr();
                let mut ids = self.scratch.tok_ids.as_device_ptr();
                let mut out = mtp_emb_p;
                let mut mi = 1i32;
                let mut di = d as i32;
                let mut tc = ty_code;
                let mut p = [
                    &mut tbl as *mut u64 as *mut c_void,
                    &mut ids as *mut u64 as *mut c_void,
                    &mut out as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                    &mut tc as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_embed_gather_rows_f32(W, tok_ids, out, M, D, ggml_ty) ABI.
                unsafe {
                    self.k.embed_gather_rows_f32.launch(
                        (((d + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream_compute,
                        &mut p,
                    )?;
                }
            }
            {
                let mut hf = h_cur_ptr;
                let mut te = mtp_emb_p;
                let mut wh = hnorm_p;
                let mut we = enorm_p;
                let mut eo = eh_p;
                let mut di = d as i32;
                let mut hci = hc as i32;
                let mut eps = self.cfg.rms_eps;
                let mut p = [
                    &mut hf as *mut u64 as *mut c_void,
                    &mut te as *mut u64 as *mut c_void,
                    &mut wh as *mut u64 as *mut c_void,
                    &mut we as *mut u64 as *mut c_void,
                    &mut eo as *mut u64 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                    &mut hci as *mut i32 as *mut c_void,
                    &mut eps as *mut f32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_mtp_prep_eh ABI.
                unsafe {
                    self.k.mtp_prep_eh.launch(
                        (2, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream_compute,
                        &mut p,
                    )?;
                }
            }
            if !ty_uses_f32_act(eh_w_ty) {
                self.launch_quantize_q8_1(eh_p, eh_q8_p, hc, 2 * d, &self.stream_compute)?;
            }
            self.launch_gemv_raw(
                eh_w_p,
                eh_w_ty,
                eh_w_soa,
                eh_p,
                eh_q8_p,
                mtp_res_p,
                hc,
                d,
                2 * d,
                &self.stream_compute,
            )?;

            let xn_f32 = self.scratch.xn_f32.as_device_ptr();
            let xn_q8 = self.scratch.xn_q8.as_device_ptr();
            let mixed_f32 = self.scratch.mixed_f32.as_device_ptr();
            let mixed_q8 = self.scratch.mixed_q8.as_device_ptr();
            let hc_inj = self.scratch.hc_inj.as_device_ptr();
            let block_out = self.scratch.block_out.as_device_ptr();

            {
                let blk = self.mtp_block.as_ref().unwrap();
                self.launch_hc_grouped_rmsnorm(
                    mtp_res_p,
                    blk.hc_attn_norm.as_device_ptr(),
                    xn_f32,
                    xn_q8,
                    1,
                    &self.stream_compute,
                )?;
                self.launch_hc_mix_after_norm(
                    &blk.hc_attn_di,
                    &blk.hc_attn_up,
                    xn_f32,
                    xn_q8,
                    mixed_f32,
                    mixed_q8,
                    hc_inj,
                    1,
                    false,
                    &self.stream_compute,
                )?;
                match &blk.mixer {
                    MixerLayerDev::Qsa(qsa) => {
                        self.run_qsa_decode(
                            qsa,
                            &[slot_id],
                            &[mtp_pos],
                            true,
                            mixed_f32,
                            mixed_q8,
                            block_out,
                            1,
                            &self.stream_compute,
                        )?;
                    }
                    MixerLayerDev::Gdn(gdn) => {
                        self.run_gdn_decode(
                            gdn,
                            &[slot_id],
                            true,
                            mixed_f32,
                            mixed_q8,
                            block_out,
                            1,
                            &self.stream_compute,
                        )?;
                    }
                }
                self.launch_hc_combine_grouped_rmsnorm(
                    mtp_res_p,
                    block_out,
                    hc_inj,
                    blk.hc_ffn_norm.as_device_ptr(),
                    xn_f32,
                    xn_q8,
                    1,
                    &self.stream_compute,
                )?;
                self.launch_hc_mix_after_norm(
                    &blk.hc_ffn_di,
                    &blk.hc_ffn_up,
                    xn_f32,
                    xn_q8,
                    mixed_f32,
                    mixed_q8,
                    hc_inj,
                    1,
                    false,
                    &self.stream_compute,
                )?;
            }

            let _ = self.vcache.begin_token()?;
            self.has_pending_promote = self.vcache.has_pending_promotes();
            self.run_moe_hybrid_decode(
                mtp_layer_idx,
                mixed_f32,
                mixed_q8,
                block_out,
                1,
                true,
                false,
                false,
                slot_id,
            )?;
            self.launch_hc_combine_inplace(mtp_res_p, block_out, hc_inj, 1, &self.stream_compute)?;

            self.scratch.res_hc.copy_from_dev_async(
                0,
                mtp_res_p,
                hc_dim * 4,
                &self.stream_compute,
            )?;

            self.launch_hc_grouped_rmsnorm(
                mtp_res_p,
                head_norm_p,
                xn_f32,
                xn_q8,
                1,
                &self.stream_compute,
            )?;
            let raw_lo = self.scratch.hc_lo_inj.as_device_ptr();
            let lo_f32 = self.scratch.hc_lo_f32.as_device_ptr();
            let lo_q8 = self.scratch.hc_lo_q8.as_device_ptr();
            let hc_lr = self.cfg.hc_low_rank;
            self.launch_gemv_raw(
                head_dn_p,
                head_dn_ty,
                head_dn_soa,
                xn_f32,
                xn_q8,
                raw_lo,
                1,
                hc_lr,
                hc_dim,
                &self.stream_compute,
            )?;
            {
                let mut rp = raw_lo;
                let mut lp = lo_f32;
                let mut zp = 0u64;
                let mut mi = 1i32;
                let mut lri = hc_lr as i32;
                let mut hci = hc as i32;
                let mut fstride = hc_lr as i32;
                let mut p = [
                    &mut rp as *mut u64 as *mut c_void,
                    &mut lp as *mut u64 as *mut c_void,
                    &mut zp as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut lri as *mut i32 as *mut c_void,
                    &mut hci as *mut i32 as *mut c_void,
                    &mut fstride as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_hc_silu_scale_split ABI.
                unsafe {
                    self.k.hc_silu_scale_split.launch(
                        (((hc_lr + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream_compute,
                        &mut p,
                    )?;
                }
            }
            if hc_lr <= 512
                && head_up_ty == GgmlType::Q8_0
                && head_up_soa
                && (hc_lr & 31) == 0
            {
                let nb32 = (d / 32) as u32;
                let mut wp = head_up_p;
                let mut lp = lo_f32;
                let mut xnp = xn_f32;
                let mut mf = mixed_f32;
                let mut mq = mixed_q8;
                let mut di = d as i32;
                let mut hci = hc as i32;
                let mut lri = hc_lr as i32;
                let mut p = [
                    &mut wp as *mut u64 as *mut c_void,
                    &mut lp as *mut u64 as *mut c_void,
                    &mut xnp as *mut u64 as *mut c_void,
                    &mut mf as *mut u64 as *mut c_void,
                    &mut mq as *mut u64 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                    &mut hci as *mut i32 as *mut c_void,
                    &mut lri as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_hc_up_mix_q8_0_q8_1_m1 ABI.
                unsafe {
                    self.k.hc_up_mix_q8_0_q8_1_m1.launch(
                        (nb32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream_compute,
                        &mut p,
                    )?;
                }
            } else {
                if !ty_uses_f32_act(head_up_ty) {
                    self.launch_quantize_q8_1(lo_f32, lo_q8, 1, hc_lr, &self.stream_compute)?;
                }
                let gate_p = self.scratch.hc_gate.as_device_ptr();
                self.launch_gemv_raw(
                    head_up_p,
                    head_up_ty,
                    head_up_soa,
                    lo_f32,
                    lo_q8,
                    gate_p,
                    1,
                    hc_dim,
                    hc_lr,
                    &self.stream_compute,
                )?;
                let mut xnp = xn_f32;
                let mut gp = gate_p;
                let mut mf = mixed_f32;
                let mut mq = mixed_q8;
                let mut mi = 1i32;
                let mut di = d as i32;
                let mut hci = hc as i32;
                let mut p = [
                    &mut xnp as *mut u64 as *mut c_void,
                    &mut gp as *mut u64 as *mut c_void,
                    &mut mf as *mut u64 as *mut c_void,
                    &mut mq as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                    &mut hci as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_hc_mix_q8_1 ABI.
                unsafe {
                    self.k.hc_mix_q8_1.launch(
                        (((d / 32 + 3) / 4) as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream_compute,
                        &mut p,
                    )?;
                }
            }
            let lp = self.scratch.logits.as_device_ptr();
            self.launch_gemv(
                &self.output_weight,
                mixed_f32,
                mixed_q8,
                lp,
                1,
                &self.stream_compute,
            )?;
            {
                let h_sl = self.scratch.h_logits.as_mut_slice();
                // SAFETY: h_logits is page-aligned pinned memory holding >= vocab_size f32 elements.
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(h_sl.as_mut_ptr() as *mut f32, self.vocab_size)
                };
                self.scratch
                    .logits
                    .download_at_async(0, dst, &self.stream_compute)?;
            }
            self.stream_compute.synchronize()?;
            let h_sl = self.scratch.h_logits.as_slice();
            // SAFETY: h_logits holds vocab_size valid f32 logits after stream_compute synchronization.
            let logits = unsafe {
                core::slice::from_raw_parts(h_sl.as_ptr() as *const f32, self.vocab_size)
            };
            let (next_tok, prob) = argmax_and_top1_prob(logits);
            draft_tokens.push(next_tok);
            draft_probs.push(prob);
            cur_tok = next_tok;
            mtp_pos += 1;
        }

        let elapsed_us = t0.elapsed().as_micros() as u64;
        self.stats.mtp_us += elapsed_us;
        self.stats.mtp_drafted += draft_tokens.len() as u64;
        Ok(MtpDraftResult {
            draft_tokens,
            draft_probs,
            elapsed_us,
        })
    }
}
