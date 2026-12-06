use std::ffi::c_void;
use std::sync::OnceLock;
use std::time::Instant;

use ti_cuda::{CudaStream, CudaVmmChunk};
use ti_format::gguf::GgmlType;

use crate::moe::{
    plan_minimax_cpu_prefill_split, plan_sparse_cpu_prefill_offload, PrefillSplitRates,
};
use crate::runtime::{
    hc_di_exceeds_wf16, hc_di_needs_q8, ty_uses_f32_act, DevWeight, GdnBetaAlphaDev, GdnLayerDev,
    GdnQkvGateDev, HcDownInjectDev, MixerLayerDev, MoeGroupDesc, PrefillMacroVmm, Qwen4Runtime,
    DECODE_BATCH_MAX, GDN_WY32_CHUNK_SIZE, MOE_GROUP_MAX, MOE_GROUP_MID_MAX, PREFILL_CHUNK_MAX,
    PREFILL_EXP_MAX_M, PREFILL_GPU_STATIC_MAX, PREFILL_SUBCHUNK, Q8_1_BLOCK_BYTES,
    QSA_PROMPT_ATTN_SMEM_BYTES, QSA_TOPK_MAX_CELLS, QSA_TOPK_SAMPLE_BATCH_SMEM_BYTES,
    W_F16_SCRATCH_ELEMS,
};
use crate::vcache::ExpertSlotPtrs;

struct F16Arena {
    arenas: [(u64, usize); 2],
    cur: [usize; 2],
}

impl F16Arena {
    fn new(a0: (u64, usize), a1: (u64, usize)) -> Self {
        Self {
            arenas: [a0, a1],
            cur: [0, 0],
        }
    }

    fn alloc(&mut self, bytes: usize) -> Option<u64> {
        let aligned = (bytes + 255) & !255;
        for i in 0..2 {
            let (base, cap) = self.arenas[i];
            if base != 0 && self.cur[i].saturating_add(aligned) <= cap {
                let ptr = base + self.cur[i] as u64;
                self.cur[i] += aligned;
                return Some(ptr);
            }
        }
        None
    }
}

#[derive(Default)]
struct GdnPredeq {
    qkv0: Option<u64>,
    qkv1: Option<u64>,
    ba0: Option<u64>,
    ba1: Option<u64>,
    ssm_out: Option<u64>,
}

#[derive(Default)]
struct QsaPredeq {
    attn_q: Option<u64>,
    attn_k: Option<u64>,
    attn_v: Option<u64>,
    idx_q: Option<u64>,
    idx_k: Option<u64>,
    attn_o: Option<u64>,
}

fn prefill_prof_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("TI_QWEN4_PROFILE_PREFILL").ok().as_deref() == Some("1")
    })
}

fn prefill_sparse_cpu_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("TI_QWEN4_PREFILL_SPARSE_CPU").ok().as_deref() != Some("0")
    })
}

fn prefill_tc_i8_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("TI_QWEN4_PREFILL_TC_I8")
            .ok()
            .as_deref()
            == Some("1")
    })
}

#[derive(Default)]
struct PrefillProf {
    embed_us: u64,
    ple_us: u64,
    hc_attn_us: u64,
    gdn_proj_us: u64,
    gdn_wy_us: u64,
    qsa_proj_us: u64,
    qsa_idx_us: u64,
    qsa_attn_us: u64,
    hc_ffn_shexp_us: u64,
    moe_route_host_us: u64,
    moe_hot_gpu_us: u64,
    moe_pcie_stage_wait_us: u64,
    moe_pcie_gpu_us: u64,
    dflash2_tap_us: u64,
    vcache_warmup_us: u64,
    total_us: u64,
}

impl Qwen4Runtime {
    fn is_in_range(ptr: Option<u64>, base: u64, len: usize) -> bool {
        ptr.is_some_and(|p| p >= base && p < base.saturating_add(len as u64))
    }

    fn clear_if_in(ptr: &mut Option<u64>, base: u64, len: usize) {
        if Self::is_in_range(*ptr, base, len) {
            *ptr = None;
        }
    }

    fn pre_dequant_weight(
        &self,
        w: &DevWeight,
        arena: &mut F16Arena,
        stream: &CudaStream,
    ) -> Result<Option<u64>, String> {
        if w.ty == GgmlType::F16 {
            return Ok(Some(w.dptr()));
        }
        let bytes = w.n_rows.saturating_mul(w.n_cols).saturating_mul(2);
        let Some(dst) = arena.alloc(bytes) else {
            return Ok(None);
        };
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
        Ok(Some(dst))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_gdn_prefill_wy(
        &self,
        gdn: &GdnLayerDev,
        pre: &GdnPredeq,
        slot_id: usize,
        x_f32: u64,
        x_q8: u64,
        out_f32: u64,
        m: usize,
        mut prof: Option<&mut PrefillProf>,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let conv_ch = self.cfg.gdn_conv_ch();
        let val_dim = self.cfg.gdn_val_dim();
        let h_k = self.cfg.ssm_group_count;
        let h_v = self.cfg.ssm_time_step_rank;
        let x_f16 = self.scratch.x_f16.as_device_ptr();

        let tp0 = if prof.is_some() {
            stream.synchronize()?;
            Some(Instant::now())
        } else {
            None
        };
        self.launch_f32_to_f16(x_f32, x_f16, m * d, stream)?;
        let (qkv_in_ptr, z_ptr) = match &gdn.qkv_gate {
            GdnQkvGateDev::Split { qkv, gate } => {
                let qp = self.scratch.qkv_buf.as_device_ptr();
                let zp = self.scratch.z_buf.as_device_ptr();
                self.launch_linear_prefill_opt_f16(qkv, pre.qkv0, x_f32, x_q8, x_f16, qp, m, stream)?;
                self.launch_linear_prefill_opt_f16(gate, pre.qkv1, x_f32, x_q8, x_f16, zp, m, stream)?;
                (qp, zp)
            }
            GdnQkvGateDev::Fused { qkv_gate } => {
                let raw = self.scratch.qkv_buf.as_device_ptr();
                self.launch_linear_prefill_opt_f16(qkv_gate, pre.qkv0, x_f32, x_q8, x_f16, raw, m, stream)?;
                let q_dst = self.scratch.hc_gate.as_device_ptr();
                let z_dst = self.scratch.z_buf.as_device_ptr();
                self.launch_split_rows_f32(raw, q_dst, z_dst, m, conv_ch, val_dim, stream)?;
                (q_dst, z_dst)
            }
        };

        let (beta_raw_ptr, alpha_raw_ptr) = match &gdn.beta_alpha {
            GdnBetaAlphaDev::Split { beta, alpha } => {
                let bp = self.scratch.beta_raw.as_device_ptr();
                let ap = self.scratch.alpha_raw.as_device_ptr();
                self.launch_linear_prefill_opt_f16(beta, pre.ba0, x_f32, x_q8, x_f16, bp, m, stream)?;
                self.launch_linear_prefill_opt_f16(alpha, pre.ba1, x_f32, x_q8, x_f16, ap, m, stream)?;
                (bp, ap)
            }
            GdnBetaAlphaDev::Fused { beta_alpha } => {
                let raw = self.scratch.beta_alpha_raw.as_device_ptr();
                self.launch_linear_prefill_opt_f16(beta_alpha, pre.ba0, x_f32, x_q8, x_f16, raw, m, stream)?;
                let bp = self.scratch.beta_raw.as_device_ptr();
                let ap = self.scratch.alpha_raw.as_device_ptr();
                self.launch_split_rows_f32(raw, bp, ap, m, h_v, h_v, stream)?;
                (bp, ap)
            }
        };
        let twy0 = if let (Some(p), Some(t)) = (prof.as_deref_mut(), tp0) {
            stream.synchronize()?;
            p.gdn_proj_us += t.elapsed().as_micros() as u64;
            Some(Instant::now())
        } else {
            None
        };

        let qkv_silu = self.scratch.qkv_silu.as_device_ptr();
        {
            let mut qi = qkv_in_ptr;
            let mut cw = gdn.ssm_conv1d.as_device_ptr();
            let mut cs = self.slots[slot_id].gdn_conv_dptr(gdn.gdn_slot);
            let mut qo = qkv_silu;
            let mut mi = m as i32;
            let mut cc = conv_ch as i32;
            let mut p = [
                &mut qi as *mut u64 as *mut c_void,
                &mut cw as *mut u64 as *mut c_void,
                &mut cs as *mut u64 as *mut c_void,
                &mut qo as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_conv1d_silu ABI.
            unsafe {
                self.k.gdn_conv1d_silu.launch(
                    (((conv_ch + 127) / 128) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }

        let beta_p = self.scratch.beta.as_device_ptr();
        let g_p = self.scratch.g_decay.as_device_ptr();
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

        let s_state = self.slots[slot_id].gdn_s_dptr(gdn.gdn_slot);
        let gdn_o = self.scratch.gdn_o.as_device_ptr();
        let n_chunks = (m + GDN_WY32_CHUNK_SIZE - 1) / GDN_WY32_CHUNK_SIZE;
        let d_w = self.scratch.gdn_wy32_w.as_device_ptr();
        let d_u = self.scratch.gdn_wy32_u.as_device_ptr();
        let d_gcs = self.scratch.gdn_wy32_g_cs.as_device_ptr();
        let d_qk = self.scratch.gdn_wy32_qk.as_device_ptr();
        {
            let mut pq = qkv_silu;
            let mut pb = beta_p;
            let mut pg = g_p;
            let mut pw = d_w;
            let mut pu = d_u;
            let mut pgc = d_gcs;
            let mut pqk = d_qk;
            let mut mi = m as i32;
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut cc = conv_ch as i32;
            let mut p = [
                &mut pq as *mut u64 as *mut c_void,
                &mut pb as *mut u64 as *mut c_void,
                &mut pg as *mut u64 as *mut c_void,
                &mut pw as *mut u64 as *mut c_void,
                &mut pu as *mut u64 as *mut c_void,
                &mut pgc as *mut u64 as *mut c_void,
                &mut pqk as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hki as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_chunk_prep_32 ABI.
            unsafe {
                self.k.gdn_chunk_prep_32.launch(
                    (n_chunks as u32, h_v as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut pq = qkv_silu;
            let mut pw = d_w;
            let mut pu = d_u;
            let mut pgc = d_gcs;
            let mut pqk = d_qk;
            let mut ps = s_state;
            let mut po = gdn_o;
            let mut mi = m as i32;
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut cc = conv_ch as i32;
            let mut p = [
                &mut pq as *mut u64 as *mut c_void,
                &mut pw as *mut u64 as *mut c_void,
                &mut pu as *mut u64 as *mut c_void,
                &mut pgc as *mut u64 as *mut c_void,
                &mut pqk as *mut u64 as *mut c_void,
                &mut ps as *mut u64 as *mut c_void,
                &mut po as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hki as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_chunk_scan_32_v32 ABI.
            unsafe {
                self.k.gdn_chunk_scan_32_v32.launch(
                    (h_v as u32, 4, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }

        let gdn_o_q8 = self.scratch.gdn_o_q8.as_device_ptr();
        {
            let mut oi = gdn_o;
            let mut zi = z_ptr;
            let mut sn = gdn.ssm_norm.as_device_ptr();
            let mut yf = gdn_o;
            let mut yq = 0u64;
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
            // SAFETY: Argument types match k_gdn_gated_rmsnorm_q8_1 ABI (y_q8==nullptr skipped).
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
        let tp1 = if let (Some(p), Some(t)) = (prof.as_deref_mut(), twy0) {
            stream.synchronize()?;
            p.gdn_wy_us += t.elapsed().as_micros() as u64;
            Some(Instant::now())
        } else {
            None
        };
        self.launch_f32_to_f16(gdn_o, x_f16, m * val_dim, stream)?;
        self.launch_linear_prefill_opt_f16(
            &gdn.ssm_out,
            pre.ssm_out,
            gdn_o,
            gdn_o_q8,
            x_f16,
            out_f32,
            m,
            stream,
        )?;
        if let (Some(p), Some(t)) = (prof, tp1) {
            stream.synchronize()?;
            p.gdn_proj_us += t.elapsed().as_micros() as u64;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_qsa_prefill(
        &mut self,
        il: usize,
        pre: &QsaPredeq,
        slot_id: usize,
        start_pos: usize,
        x_f32: u64,
        x_q8: u64,
        out_f32: u64,
        m: usize,
        mut prof: Option<&mut PrefillProf>,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let h_q = self.cfg.n_head;
        let h_kv = self.cfg.n_head_kv;
        let head_d = self.cfg.n_embd_head_k;
        let q_rot_dim = h_q * head_d;
        let x_f16 = self.scratch.x_f16.as_device_ptr();
        let q_full = self.scratch.qkv_buf.as_device_ptr();
        let k_in = self.scratch.qsa_k.as_device_ptr();
        let v_in = self.scratch.qsa_v.as_device_ptr();
        let q_rot = self.scratch.qsa_q_rot.as_device_ptr();
        let gate = self.scratch.qsa_gate.as_device_ptr();
        let q_idx_raw = self.scratch.qsa_q_idx_raw.as_device_ptr();
        let k_idx_raw = self.scratch.qsa_k_idx_raw.as_device_ptr();
        let q_idx = self.scratch.qsa_q_idx.as_device_ptr();

        let tp0 = if prof.is_some() {
            self.stream_compute.synchronize()?;
            Some(Instant::now())
        } else {
            None
        };
        let qsa_slot = {
            let stream = &self.stream_compute;
            let qsa = match &self.layers[il].mixer {
                MixerLayerDev::Qsa(q) => q,
                _ => unreachable!(),
            };
            self.launch_f32_to_f16(x_f32, x_f16, m * d, stream)?;
            self.launch_linear_prefill_opt_f16(&qsa.attn_q, pre.attn_q, x_f32, x_q8, x_f16, q_full, m, stream)?;
            self.launch_linear_prefill_opt_f16(&qsa.attn_k, pre.attn_k, x_f32, x_q8, x_f16, k_in, m, stream)?;
            self.launch_linear_prefill_opt_f16(&qsa.attn_v, pre.attn_v, x_f32, x_q8, x_f16, v_in, m, stream)?;
            self.launch_linear_prefill_opt_f16(&qsa.idx_q_proj, pre.idx_q, x_f32, x_q8, x_f16, q_idx_raw, m, stream)?;
            self.launch_linear_prefill_opt_f16(&qsa.idx_k_proj, pre.idx_k, x_f32, x_q8, x_f16, k_idx_raw, m, stream)?;

            self.launch_qsa_prep_step(
                qsa,
                slot_id,
                0,
                start_pos,
                q_full,
                k_in,
                v_in,
                q_rot,
                gate,
                q_idx_raw,
                k_idx_raw,
                q_idx,
                m,
                stream,
            )?;
            qsa.qsa_slot
        };
        let tidx0 = if let (Some(p), Some(t)) = (prof.as_deref_mut(), tp0) {
            self.stream_compute.synchronize()?;
            p.qsa_proj_us += t.elapsed().as_micros() as u64;
            Some(Instant::now())
        } else {
            None
        };

        let attn_o = self.scratch.gdn_o.as_device_ptr();
        let attn_o_q8 = self.scratch.gdn_o_q8.as_device_ptr();
        let end_pos = start_pos + m;
        let k_blk = (self.cfg.indexer_top_k / 4).min(512);
        let group_blks_d = self.scratch.qsa_group_blks.as_device_ptr();
        let kv_base = self.slots[slot_id].qsa_kv.as_device_ptr(qsa_slot);
        let host_kv = self.slots[slot_id].qsa_kv.host_ptr(qsa_slot);
        let ptbl = self.slots[slot_id]
            .qsa_kv
            .clock_layer(qsa_slot)
            .map_or(0u64, |c| c.page_table.as_device_ptr());

        if end_pos > QSA_TOPK_MAX_CELLS {
            let k_pool = self.slots[slot_id].qsa_idx_pool.as_device_ptr(qsa_slot);
            let sc_a = self.scratch.qsa_idx_scores_a.as_device_ptr();
            let scores_cap_floats = self.scratch.qsa_idx_scores_a.bytes() / 4;
            let max_blks_est = (end_pos / 4).max(1);
            let batch_cap = (scores_cap_floats / max_blks_est).clamp(1, 128);
            let mut sub_q = 0usize;
            while sub_q < m {
                let sub_m = (m - sub_q).min(batch_cap);
                let sub_end = start_pos + sub_q + sub_m;
                if sub_end > QSA_TOPK_MAX_CELLS {
                    let q_blocks = sub_end / 4;
                    {
                        let mut qp = q_idx + (sub_q * 512 * 4) as u64;
                        let mut kp = k_pool;
                        let mut so = sc_a;
                        let mut nqi = sub_m as i32;
                        let mut nbi = q_blocks as i32;
                        let mut sqp = (start_pos + sub_q) as i32;
                        let mut p = [
                            &mut qp as *mut u64 as *mut c_void,
                            &mut kp as *mut u64 as *mut c_void,
                            &mut so as *mut u64 as *mut c_void,
                            &mut nqi as *mut i32 as *mut c_void,
                            &mut nbi as *mut i32 as *mut c_void,
                            &mut sqp as *mut i32 as *mut c_void,
                        ];
                        let gx = ((q_blocks + 31) / 32) as u32;
                        let gy = ((sub_m + 3) / 4) as u32;
                        // SAFETY: Argument types match k_qsa_idx_score_blocks_tc_sm75 ABI.
                        unsafe {
                            self.k.qsa_idx_score_blocks_tc_sm75.launch(
                                (gx, gy, 1),
                                (128, 1, 1),
                                0,
                                &self.stream_compute,
                                &mut p,
                            )?;
                        }
                    }
                    let n_parts = ((q_blocks + 4095) / 4096).max(1);
                    let half_wf16 = self.scratch.w_f16.bytes() / 2;
                    let use_part_topk = q_blocks > k_blk
                        && n_parts <= 64
                        && sub_m * n_parts * k_blk * 8 <= half_wf16;
                    if use_part_topk {
                        let keys_a = self.scratch.w_f16.as_device_ptr();
                        let keys_b = keys_a + half_wf16 as u64;
                        let ob_dst = group_blks_d + (sub_q * k_blk * 4) as u64;
                        {
                            let mut sc = sc_a;
                            let mut ck = keys_a;
                            let mut dp = 0u64;
                            let mut nqi = sub_m as i32;
                            let mut nbi = q_blocks as i32;
                            let mut st = q_blocks as i32;
                            let mut np = n_parts as i32;
                            let mut kb = k_blk as i32;
                            let mut p = [
                                &mut sc as *mut u64 as *mut c_void,
                                &mut ck as *mut u64 as *mut c_void,
                                &mut dp as *mut u64 as *mut c_void,
                                &mut nqi as *mut i32 as *mut c_void,
                                &mut nbi as *mut i32 as *mut c_void,
                                &mut st as *mut i32 as *mut c_void,
                                &mut np as *mut i32 as *mut c_void,
                                &mut kb as *mut i32 as *mut c_void,
                            ];
                            // SAFETY: Argument types match k_qsa_idx_topk_part_s1 ABI.
                            unsafe {
                                self.k.qsa_idx_topk_part_s1.launch(
                                    (n_parts as u32, sub_m as u32, 1),
                                    (256, 1, 1),
                                    0,
                                    &self.stream_compute,
                                    &mut p,
                                )?;
                            }
                        }
                        if n_parts <= 8 {
                            let mut ik = keys_a;
                            let mut ok = 0u64;
                            let mut ob = ob_dst;
                            let mut oc = 0u64;
                            let mut dp = 0u64;
                            let mut nqi = sub_m as i32;
                            let mut nin = n_parts as i32;
                            let mut nout = 1i32;
                            let mut kb = k_blk as i32;
                            let mut qfb = (start_pos + sub_q) as i32;
                            let mut p = [
                                &mut ik as *mut u64 as *mut c_void,
                                &mut ok as *mut u64 as *mut c_void,
                                &mut ob as *mut u64 as *mut c_void,
                                &mut oc as *mut u64 as *mut c_void,
                                &mut dp as *mut u64 as *mut c_void,
                                &mut nqi as *mut i32 as *mut c_void,
                                &mut nin as *mut i32 as *mut c_void,
                                &mut nout as *mut i32 as *mut c_void,
                                &mut kb as *mut i32 as *mut c_void,
                                &mut qfb as *mut i32 as *mut c_void,
                            ];
                            // SAFETY: Argument types match k_qsa_idx_topk_part_merge ABI.
                            unsafe {
                                self.k.qsa_idx_topk_part_merge.launch(
                                    (1, sub_m as u32, 1),
                                    (256, 1, 1),
                                    0,
                                    &self.stream_compute,
                                    &mut p,
                                )?;
                            }
                        } else {
                            let n_g1 = (n_parts + 7) / 8;
                            {
                                let mut ik = keys_a;
                                let mut ok = keys_b;
                                let mut ob = 0u64;
                                let mut oc = 0u64;
                                let mut dp = 0u64;
                                let mut nqi = sub_m as i32;
                                let mut nin = n_parts as i32;
                                let mut nout = n_g1 as i32;
                                let mut kb = k_blk as i32;
                                let mut qfb = (start_pos + sub_q) as i32;
                                let mut p = [
                                    &mut ik as *mut u64 as *mut c_void,
                                    &mut ok as *mut u64 as *mut c_void,
                                    &mut ob as *mut u64 as *mut c_void,
                                    &mut oc as *mut u64 as *mut c_void,
                                    &mut dp as *mut u64 as *mut c_void,
                                    &mut nqi as *mut i32 as *mut c_void,
                                    &mut nin as *mut i32 as *mut c_void,
                                    &mut nout as *mut i32 as *mut c_void,
                                    &mut kb as *mut i32 as *mut c_void,
                                    &mut qfb as *mut i32 as *mut c_void,
                                ];
                                // SAFETY: Argument types match k_qsa_idx_topk_part_merge ABI.
                                unsafe {
                                    self.k.qsa_idx_topk_part_merge.launch(
                                        (n_g1 as u32, sub_m as u32, 1),
                                        (256, 1, 1),
                                        0,
                                        &self.stream_compute,
                                        &mut p,
                                    )?;
                                }
                            }
                            let mut ik = keys_b;
                            let mut ok = 0u64;
                            let mut ob = ob_dst;
                            let mut oc = 0u64;
                            let mut dp = 0u64;
                            let mut nqi = sub_m as i32;
                            let mut nin = n_g1 as i32;
                            let mut nout = 1i32;
                            let mut kb = k_blk as i32;
                            let mut qfb = (start_pos + sub_q) as i32;
                            let mut p = [
                                &mut ik as *mut u64 as *mut c_void,
                                &mut ok as *mut u64 as *mut c_void,
                                &mut ob as *mut u64 as *mut c_void,
                                &mut oc as *mut u64 as *mut c_void,
                                &mut dp as *mut u64 as *mut c_void,
                                &mut nqi as *mut i32 as *mut c_void,
                                &mut nin as *mut i32 as *mut c_void,
                                &mut nout as *mut i32 as *mut c_void,
                                &mut kb as *mut i32 as *mut c_void,
                                &mut qfb as *mut i32 as *mut c_void,
                            ];
                            // SAFETY: Argument types match k_qsa_idx_topk_part_merge ABI.
                            unsafe {
                                self.k.qsa_idx_topk_part_merge.launch(
                                    (1, sub_m as u32, 1),
                                    (256, 1, 1),
                                    0,
                                    &self.stream_compute,
                                    &mut p,
                                )?;
                            }
                        }
                    } else {
                        let mut sc = sc_a;
                        let mut ob = group_blks_d + (sub_q * k_blk * 4) as u64;
                        let mut nqi = sub_m as i32;
                        let mut nbi = q_blocks as i32;
                        let mut st = q_blocks as i32;
                        let mut kb = k_blk as i32;
                        let mut p = [
                            &mut sc as *mut u64 as *mut c_void,
                            &mut ob as *mut u64 as *mut c_void,
                            &mut nqi as *mut i32 as *mut c_void,
                            &mut nbi as *mut i32 as *mut c_void,
                            &mut st as *mut i32 as *mut c_void,
                            &mut kb as *mut i32 as *mut c_void,
                        ];
                        // SAFETY: Argument types match k_qsa_idx_topk_sample_batch ABI.
                        unsafe {
                            self.k.qsa_idx_topk_sample_batch.launch(
                                (sub_m as u32, 1, 1),
                                (256, 1, 1),
                                QSA_TOPK_SAMPLE_BATCH_SMEM_BYTES,
                                &self.stream_compute,
                                &mut p,
                            )?;
                        }
                    }
                }
                sub_q += sub_m;
            }
        }

        let gate_arg = if self.rt_cfg.kv_rot { 0u64 } else { gate };
        let tattn0 = if let (Some(p), Some(t)) = (prof.as_deref_mut(), tidx0) {
            self.stream_compute.synchronize()?;
            p.qsa_idx_us += t.elapsed().as_micros() as u64;
            Some(Instant::now())
        } else {
            None
        };
        let grp_arg = if end_pos > QSA_TOPK_MAX_CELLS {
            group_blks_d
        } else {
            0u64
        };

        if let Some(clk) = self.slots[slot_id].qsa_kv.clock_layer(qsa_slot) {
            let mut g0 = 0usize;
            while g0 < m {
                let q_pos0 = start_pos + g0;
                let is_dense = q_pos0 + 1 <= QSA_TOPK_MAX_CELLS;
                let g_m = if is_dense {
                    let until_sparse = QSA_TOPK_MAX_CELLS - q_pos0;
                    (m - g0).min(until_sparse)
                } else {
                    let cc_batch = (clk.n_slots / 16).clamp(16, 32);
                    (m - g0).min(cc_batch)
                };
                if is_dense {
                    self.launch_qsa_clock_resolve_and_copy(
                        qsa_slot,
                        slot_id,
                        0,
                        0,
                        0,
                        q_pos0,
                        g_m,
                        &self.stream_compute,
                    )?;
                } else {
                    {
                        let mut pt = clk.page_table.as_device_ptr();
                        let mut sb = clk.slot_block.as_device_ptr();
                        let mut ss = clk.slot_stamp.as_device_ptr();
                        let mut sr = clk.slot_ref.as_device_ptr();
                        let mut mb = clk.miss_block.as_device_ptr();
                        let mut ms = clk.miss_slot.as_device_ptr();
                        let mut ctl = clk.ctl.as_device_ptr();
                        let mut gb = group_blks_d + (g0 * k_blk * 4) as u64;
                        let mut ns = clk.n_slots as i32;
                        let mut kb = k_blk as i32;
                        let mut sp = q_pos0 as i32;
                        let mut nqi = g_m as i32;
                        let mut p = [
                            &mut pt as *mut u64 as *mut c_void,
                            &mut sb as *mut u64 as *mut c_void,
                            &mut ss as *mut u64 as *mut c_void,
                            &mut sr as *mut u64 as *mut c_void,
                            &mut mb as *mut u64 as *mut c_void,
                            &mut ms as *mut u64 as *mut c_void,
                            &mut ctl as *mut u64 as *mut c_void,
                            &mut gb as *mut u64 as *mut c_void,
                            &mut ns as *mut i32 as *mut c_void,
                            &mut kb as *mut i32 as *mut c_void,
                            &mut sp as *mut i32 as *mut c_void,
                            &mut nqi as *mut i32 as *mut c_void,
                        ];
                        // SAFETY: Argument types match k_kv_clock_resolve_blks ABI.
                        unsafe {
                            self.k.kv_clock_resolve_blks.launch(
                                (1, 1, 1),
                                (1024, 1, 1),
                                0,
                                &self.stream_compute,
                                &mut p,
                            )?;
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
                            self.k.kv_clock_copy.launch(
                                (68, 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream_compute,
                                &mut p,
                            )?;
                        }
                    }
                }
                {
                    let mut qp = q_rot + (g0 * q_rot_dim * 4) as u64;
                    let mut gp = if gate_arg != 0 {
                        gate_arg + (g0 * q_rot_dim * 4) as u64
                    } else {
                        0u64
                    };
                    let mut kvp = kv_base;
                    let mut hkvp = host_kv;
                    let mut ptp = ptbl;
                    let mut gbp = if is_dense {
                        0u64
                    } else {
                        group_blks_d + (g0 * k_blk * 4) as u64
                    };
                    let mut ao = attn_o + (g0 * q_rot_dim * 4) as u64;
                    let mut mi = g_m as i32;
                    let mut sp = q_pos0 as i32;
                    let mut hqi = h_q as i32;
                    let mut hkvi = h_kv as i32;
                    let mut kb = k_blk as i32;
                    let mut p = [
                        &mut qp as *mut u64 as *mut c_void,
                        &mut gp as *mut u64 as *mut c_void,
                        &mut kvp as *mut u64 as *mut c_void,
                        &mut hkvp as *mut u64 as *mut c_void,
                        &mut ptp as *mut u64 as *mut c_void,
                        &mut gbp as *mut u64 as *mut c_void,
                        &mut ao as *mut u64 as *mut c_void,
                        &mut mi as *mut i32 as *mut c_void,
                        &mut sp as *mut i32 as *mut c_void,
                        &mut hqi as *mut i32 as *mut c_void,
                        &mut hkvi as *mut i32 as *mut c_void,
                        &mut kb as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_qsa_prompt_attn_tc_sm75 ABI.
                    unsafe {
                        self.k.qsa_prompt_attn_tc_sm75.launch(
                            (g_m as u32, h_kv as u32, 1),
                            (128, 1, 1),
                            QSA_PROMPT_ATTN_SMEM_BYTES,
                            &self.stream_compute,
                            &mut p,
                        )?;
                    }
                }
                g0 += g_m;
            }
        } else {
            let mut qp = q_rot;
            let mut gp = gate_arg;
            let mut kvp = kv_base;
            let mut hkvp = host_kv;
            let mut ptp = ptbl;
            let mut gbp = grp_arg;
            let mut ao = attn_o;
            let mut mi = m as i32;
            let mut sp = start_pos as i32;
            let mut hqi = h_q as i32;
            let mut hkvi = h_kv as i32;
            let mut kb = k_blk as i32;
            let mut p = [
                &mut qp as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut kvp as *mut u64 as *mut c_void,
                &mut hkvp as *mut u64 as *mut c_void,
                &mut ptp as *mut u64 as *mut c_void,
                &mut gbp as *mut u64 as *mut c_void,
                &mut ao as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut sp as *mut i32 as *mut c_void,
                &mut hqi as *mut i32 as *mut c_void,
                &mut hkvi as *mut i32 as *mut c_void,
                &mut kb as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_prompt_attn_tc_sm75 ABI.
            unsafe {
                self.k.qsa_prompt_attn_tc_sm75.launch(
                    (m as u32, h_kv as u32, 1),
                    (128, 1, 1),
                    QSA_PROMPT_ATTN_SMEM_BYTES,
                    &self.stream_compute,
                    &mut p,
                )?;
            }
        }

        let tp1 = if let (Some(p), Some(t)) = (prof.as_deref_mut(), tattn0) {
            self.stream_compute.synchronize()?;
            p.qsa_attn_us += t.elapsed().as_micros() as u64;
            Some(Instant::now())
        } else {
            None
        };
        let stream = &self.stream_compute;
        if self.rt_cfg.kv_rot {
            self.launch_fwht256(attn_o, m * h_q, stream)?;
            let mut ao = attn_o;
            let mut gp = gate;
            let mut n = (m * q_rot_dim) as i32;
            let mut p = [
                &mut ao as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut n as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_apply_gate_f32 ABI.
            unsafe {
                self.k.qsa_apply_gate_f32.launch(
                    (((m * q_rot_dim + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        self.launch_f32_to_f16(attn_o, x_f16, m * q_rot_dim, stream)?;
        let qsa = match &self.layers[il].mixer {
            MixerLayerDev::Qsa(q) => q,
            _ => unreachable!(),
        };
        self.launch_linear_prefill_opt_f16(
            &qsa.attn_output,
            pre.attn_o,
            attn_o,
            attn_o_q8,
            x_f16,
            out_f32,
            m,
            stream,
        )?;
        if let (Some(p), Some(t)) = (prof, tp1) {
            stream.synchronize()?;
            p.qsa_proj_us += t.elapsed().as_micros() as u64;
        }
        Ok(())
    }

    #[inline]
    fn is_tc_i8_quant(ty: GgmlType) -> bool {
        matches!(
            ty,
            GgmlType::IQ3_S
                | GgmlType::IQ3_XXS
                | GgmlType::IQ2_S
                | GgmlType::IQ2_XS
                | GgmlType::IQ2_XXS
                | GgmlType::IQ4_XS
                | GgmlType::IQ4_NL
                | GgmlType::Q2_0
        )
    }

    #[inline]
    fn tc_i8_k_align_ok(ty: GgmlType, k_cols: usize, is_r4: bool) -> bool {
        match ty {
            GgmlType::IQ4_NL => {
                if is_r4 {
                    k_cols % 64 == 0
                } else {
                    k_cols % 32 == 0
                }
            }
            GgmlType::Q2_0 => k_cols % 64 == 0,
            GgmlType::IQ3_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ2_S
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_XXS
            | GgmlType::IQ4_XS => k_cols % 256 == 0,
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_moe_tc_i8_gu_q8(
        &self,
        ty: GgmlType,
        w_gate: u64,
        w_up: u64,
        x_q8: u64,
        mid_q8: u64,
        layout_mode: u8,
        m_e: usize,
        ff_exp: usize,
        k_cols: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let mut wg = w_gate;
        let mut wu = w_up;
        let mut xq = x_q8;
        let mut mq = mid_q8;
        let mut soa = layout_mode as i32;
        let mut mi = m_e as i32;
        let mut ffi = ff_exp as i32;
        let mut ki = k_cols as i32;
        let gx = ((ff_exp + 31) / 32) as u32;
        let gy = ((m_e + 31) / 32) as u32;
        match ty {
            GgmlType::IQ4_XS | GgmlType::IQ4_NL | GgmlType::Q2_0 => {
                let func = match ty {
                    GgmlType::IQ4_XS => &self.k.moe_tc_i8_iq4_xs_gu,
                    GgmlType::IQ4_NL => &self.k.moe_tc_i8_iq4_nl_gu,
                    GgmlType::Q2_0 => &self.k.moe_tc_i8_q2_0_gu,
                    _ => unreachable!(),
                };
                let mut p = [
                    &mut wg as *mut u64 as *mut c_void,
                    &mut wu as *mut u64 as *mut c_void,
                    &mut xq as *mut u64 as *mut c_void,
                    &mut mq as *mut u64 as *mut c_void,
                    &mut soa as *mut i32 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut ffi as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_prefill_tc_i8_{iq4_xs,iq4_nl,q2_0}_gu_q8 ABI.
                unsafe { func.launch((gx, gy, 1), (128, 1, 1), 0, stream, &mut p) }
            }
            GgmlType::IQ3_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ2_S
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_XXS => {
                let (func, gp_val) = match ty {
                    GgmlType::IQ3_S => (&self.k.moe_tc_i8_iq3_s_gu, self.grids.iq3s_grid.as_device_ptr()),
                    GgmlType::IQ3_XXS => (&self.k.moe_tc_i8_iq3_xxs_gu, self.grids.iq3xxs_grid.as_device_ptr()),
                    GgmlType::IQ2_S => (&self.k.moe_tc_i8_iq2_s_gu, self.grids.iq2s_grid.as_device_ptr()),
                    GgmlType::IQ2_XS => (&self.k.moe_tc_i8_iq2_xs_gu, self.grids.iq2xs_grid.as_device_ptr()),
                    GgmlType::IQ2_XXS => (&self.k.moe_tc_i8_iq2_xxs_gu, self.grids.iq2xxs_grid.as_device_ptr()),
                    _ => unreachable!(),
                };
                let mut gp = gp_val;
                let mut p = [
                    &mut wg as *mut u64 as *mut c_void,
                    &mut wu as *mut u64 as *mut c_void,
                    &mut xq as *mut u64 as *mut c_void,
                    &mut mq as *mut u64 as *mut c_void,
                    &mut gp as *mut u64 as *mut c_void,
                    &mut soa as *mut i32 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut ffi as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_prefill_tc_i8_iq*_gu_q8 ABI.
                unsafe { func.launch((gx, gy, 1), (128, 1, 1), 0, stream, &mut p) }
            }
            other => Err(format!("unsupported tc_i8 gu quant {other:?}")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_moe_tc_i8_dn_scatter(
        &self,
        ty: GgmlType,
        w_dn: u64,
        mid_q8: u64,
        tok_ids: u64,
        tok_wts: u64,
        out_f32: u64,
        layout_mode: u8,
        m_e: usize,
        n_rows: usize,
        k_cols: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let mut wd = w_dn;
        let mut mq = mid_q8;
        let mut ids = tok_ids;
        let mut wts = tok_wts;
        let mut out = out_f32;
        let mut soa = layout_mode as i32;
        let mut mi = m_e as i32;
        let mut ni = n_rows as i32;
        let mut ki = k_cols as i32;
        let gx = ((n_rows + 31) / 32) as u32;
        let gy = ((m_e + 31) / 32) as u32;
        match ty {
            GgmlType::IQ4_XS | GgmlType::IQ4_NL | GgmlType::Q2_0 => {
                let func = match ty {
                    GgmlType::IQ4_XS => &self.k.moe_tc_i8_iq4_xs_dn,
                    GgmlType::IQ4_NL => &self.k.moe_tc_i8_iq4_nl_dn,
                    GgmlType::Q2_0 => &self.k.moe_tc_i8_q2_0_dn,
                    _ => unreachable!(),
                };
                let mut p = [
                    &mut wd as *mut u64 as *mut c_void,
                    &mut mq as *mut u64 as *mut c_void,
                    &mut ids as *mut u64 as *mut c_void,
                    &mut wts as *mut u64 as *mut c_void,
                    &mut out as *mut u64 as *mut c_void,
                    &mut soa as *mut i32 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_prefill_tc_i8_{iq4_xs,iq4_nl,q2_0}_dn_scatter ABI.
                unsafe { func.launch((gx, gy, 1), (128, 1, 1), 0, stream, &mut p) }
            }
            GgmlType::IQ3_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ2_S
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_XXS => {
                let (func, gp_val) = match ty {
                    GgmlType::IQ3_S => (&self.k.moe_tc_i8_iq3_s_dn, self.grids.iq3s_grid.as_device_ptr()),
                    GgmlType::IQ3_XXS => (&self.k.moe_tc_i8_iq3_xxs_dn, self.grids.iq3xxs_grid.as_device_ptr()),
                    GgmlType::IQ2_S => (&self.k.moe_tc_i8_iq2_s_dn, self.grids.iq2s_grid.as_device_ptr()),
                    GgmlType::IQ2_XS => (&self.k.moe_tc_i8_iq2_xs_dn, self.grids.iq2xs_grid.as_device_ptr()),
                    GgmlType::IQ2_XXS => (&self.k.moe_tc_i8_iq2_xxs_dn, self.grids.iq2xxs_grid.as_device_ptr()),
                    _ => unreachable!(),
                };
                let mut gp = gp_val;
                let mut p = [
                    &mut wd as *mut u64 as *mut c_void,
                    &mut mq as *mut u64 as *mut c_void,
                    &mut ids as *mut u64 as *mut c_void,
                    &mut wts as *mut u64 as *mut c_void,
                    &mut out as *mut u64 as *mut c_void,
                    &mut gp as *mut u64 as *mut c_void,
                    &mut soa as *mut i32 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_moe_prefill_tc_i8_iq*_dn_scatter ABI.
                unsafe { func.launch((gx, gy, 1), (128, 1, 1), 0, stream, &mut p) }
            }
            other => Err(format!("unsupported tc_i8 dn quant {other:?}")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dequant_expert_matrix_f16(
        &self,
        w_ptr: u64,
        ty: GgmlType,
        layout_mode: u8,
        dst_f16: u64,
        n_rows: usize,
        k_cols: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if layout_mode == 2 {
            self.launch_dequant_r4_f16(w_ptr, ty, dst_f16, n_rows, k_cols, stream)
        } else {
            self.launch_dequant_f16(
                w_ptr,
                ty,
                false,
                layout_mode == 1,
                dst_f16,
                n_rows,
                k_cols,
                stream,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_gpu_tc_expert_prefill(
        &self,
        il: usize,
        ptrs: ExpertSlotPtrs,
        layout_gu: u8,
        layout_dn: u8,
        w_buf_slot: usize,
        x_f32: u64,
        tok_ids_ptr: u64,
        tok_wts_ptr: u64,
        m_e: usize,
        out_f32: u64,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if m_e == 0 {
            return Ok(());
        }
        let d = self.cfg.n_embd;
        let ff = self.cfg.n_ff_exp;
        assert!(d % 4 == 0);
        let lay = self.vcache.layouts[il];

        let tc_i8_enabled = prefill_tc_i8_enabled();
        let can_tc_i8 = tc_i8_enabled
            && lay.gate_ty == lay.up_ty
            && Self::is_tc_i8_quant(lay.gate_ty)
            && Self::is_tc_i8_quant(lay.down_ty)
            && Self::tc_i8_k_align_ok(lay.gate_ty, d, layout_gu == 2)
            && Self::tc_i8_k_align_ok(lay.down_ty, ff, layout_dn == 2)
            && (ff % 32 == 0)
            && (d % 32 == 0)
            && (layout_gu != 1 || (ff % 16 == 0))
            && (layout_dn != 1 || (d % 16 == 0))
            && self.scratch.prefill_exp_x_f16.bytes()
                >= PREFILL_EXP_MAX_M * (d / 32) * Q8_1_BLOCK_BYTES
            && self.scratch.prefill_exp_mid_f16.bytes()
                >= PREFILL_EXP_MAX_M * (ff / 32) * Q8_1_BLOCK_BYTES;

        if can_tc_i8 {
            let x_q8 = self.scratch.prefill_exp_x_f16.as_device_ptr();
            let mid_q8 = self.scratch.prefill_exp_mid_f16.as_device_ptr();
            let mut s0 = 0usize;
            while s0 < m_e {
                let sm = (m_e - s0).min(PREFILL_EXP_MAX_M);
                let cur_ids = tok_ids_ptr + (s0 * 4) as u64;
                let cur_wts = tok_wts_ptr + (s0 * 4) as u64;
                {
                    let mut src = x_f32;
                    let mut ids = cur_ids;
                    let mut dst = x_q8;
                    let mut mi = sm as i32;
                    let mut di = d as i32;
                    let mut p = [
                        &mut src as *mut u64 as *mut c_void,
                        &mut ids as *mut u64 as *mut c_void,
                        &mut dst as *mut u64 as *mut c_void,
                        &mut mi as *mut i32 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                    ];
                    let grid_x = (((sm * (d / 32)) + 3) / 4) as u32;
                    // SAFETY: Argument types match k_gather_rows_f32_to_q8_1 ABI.
                    unsafe {
                        self.k
                            .gather_rows_f32_to_q8_1
                            .launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut p)?;
                    }
                }
                self.launch_moe_tc_i8_gu_q8(
                    lay.gate_ty,
                    ptrs.gate_ptr,
                    ptrs.up_ptr,
                    x_q8,
                    mid_q8,
                    layout_gu,
                    sm,
                    ff,
                    d,
                    stream,
                )?;
                self.launch_moe_tc_i8_dn_scatter(
                    lay.down_ty,
                    ptrs.down_ptr,
                    mid_q8,
                    cur_ids,
                    cur_wts,
                    out_f32,
                    layout_dn,
                    sm,
                    d,
                    ff,
                    stream,
                )?;
                s0 += sm;
            }
            return Ok(());
        }

        let x_f16 = self.scratch.prefill_exp_x_f16.as_device_ptr();
        let w_f16 = self.scratch.w_f16.as_device_ptr();
        let g_p = self.scratch.prefill_exp_g.as_device_ptr();
        let u_p = self.scratch.prefill_exp_u.as_device_ptr();
        let mid_f16 = self.scratch.prefill_exp_mid_f16.as_device_ptr();
        let dn_p = self.scratch.prefill_exp_dn.as_device_ptr();

        let mat_elems = ff * d;
        let mat_bytes = mat_elems * 2;
        let can_fused_gu_hoist =
            2 * ff <= d && ff % 4 == 0 && 3 * mat_elems <= W_F16_SCRATCH_ELEMS;

        if can_fused_gu_hoist {
            let dbl_off = if (w_buf_slot & 1) != 0 && 6 * mat_elems <= W_F16_SCRATCH_ELEMS {
                3 * mat_bytes
            } else {
                0
            };
            let w_g_dst = w_f16 + dbl_off as u64;
            let w_u_dst = w_g_dst + mat_bytes as u64;
            let w_d_dst = w_g_dst + (2 * mat_bytes) as u64;
            if lay.gate_ty == GgmlType::F16 && layout_gu == 0 {
                // SAFETY: w_g_dst has capacity >= mat_bytes inside scratch.w_f16.
                unsafe {
                    stream.copy_dtod_raw_async(w_g_dst, ptrs.gate_ptr, mat_bytes)?;
                }
            } else {
                self.dequant_expert_matrix_f16(
                    ptrs.gate_ptr,
                    lay.gate_ty,
                    layout_gu,
                    w_g_dst,
                    ff,
                    d,
                    stream,
                )?;
            }
            if lay.up_ty == GgmlType::F16 && layout_gu == 0 {
                // SAFETY: w_u_dst has capacity >= mat_bytes inside scratch.w_f16.
                unsafe {
                    stream.copy_dtod_raw_async(w_u_dst, ptrs.up_ptr, mat_bytes)?;
                }
            } else {
                self.dequant_expert_matrix_f16(
                    ptrs.up_ptr,
                    lay.up_ty,
                    layout_gu,
                    w_u_dst,
                    ff,
                    d,
                    stream,
                )?;
            }
            let d_w_ptr = if lay.down_ty == GgmlType::F16 && layout_dn == 0 {
                ptrs.down_ptr
            } else {
                self.dequant_expert_matrix_f16(
                    ptrs.down_ptr,
                    lay.down_ty,
                    layout_dn,
                    w_d_dst,
                    d,
                    ff,
                    stream,
                )?;
                w_d_dst
            };

            let mut s0 = 0usize;
            while s0 < m_e {
                let sm = (m_e - s0).min(PREFILL_EXP_MAX_M);
                let cur_ids = tok_ids_ptr + (s0 * 4) as u64;
                let cur_wts = tok_wts_ptr + (s0 * 4) as u64;
                {
                    let mut src = x_f32;
                    let mut ids = cur_ids;
                    let mut dst = x_f16;
                    let mut mi = sm as i32;
                    let mut di = d as i32;
                    let mut p = [
                        &mut src as *mut u64 as *mut c_void,
                        &mut ids as *mut u64 as *mut c_void,
                        &mut dst as *mut u64 as *mut c_void,
                        &mut mi as *mut i32 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                    ];
                    let grid_x = (((sm * (d / 4)) + 255) / 256) as u32;
                    // SAFETY: Argument types match k_gather_rows_f32_to_f16 ABI.
                    unsafe {
                        self.k
                            .gather_rows_f32_to_f16
                            .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                    }
                }
                self.cublas
                    .gemm_f16_tn_f32(w_g_dst, x_f16, dn_p, sm, 2 * ff, d, stream)?;
                self.launch_swiglu_interleaved_f32_to_f16(dn_p, mid_f16, sm, ff, stream)?;
                self.cublas
                    .gemm_f16_tn_f32(d_w_ptr, mid_f16, dn_p, sm, d, ff, stream)?;
                {
                    let mut src = dn_p;
                    let mut ids = cur_ids;
                    let mut wts = cur_wts;
                    let mut dst = out_f32;
                    let mut mi = sm as i32;
                    let mut di = d as i32;
                    let mut p = [
                        &mut src as *mut u64 as *mut c_void,
                        &mut ids as *mut u64 as *mut c_void,
                        &mut wts as *mut u64 as *mut c_void,
                        &mut dst as *mut u64 as *mut c_void,
                        &mut mi as *mut i32 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                    ];
                    let grid_x = (((sm * (d / 4)) + 255) / 256) as u32;
                    // SAFETY: Argument types match k_scatter_add_rows_f32 ABI.
                    unsafe {
                        self.k
                            .scatter_add_rows_f32
                            .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                    }
                }
                s0 += sm;
            }
            return Ok(());
        }

        let mut s0 = 0usize;
        while s0 < m_e {
            let sm = (m_e - s0).min(PREFILL_EXP_MAX_M);
            let cur_ids = tok_ids_ptr + (s0 * 4) as u64;
            let cur_wts = tok_wts_ptr + (s0 * 4) as u64;
            {
                let mut src = x_f32;
                let mut ids = cur_ids;
                let mut dst = x_f16;
                let mut mi = sm as i32;
                let mut di = d as i32;
                let mut p = [
                    &mut src as *mut u64 as *mut c_void,
                    &mut ids as *mut u64 as *mut c_void,
                    &mut dst as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                ];
                let grid_x = (((sm * (d / 4)) + 255) / 256) as u32;
                // SAFETY: Argument types match k_gather_rows_f32_to_f16 ABI.
                unsafe {
                    self.k
                        .gather_rows_f32_to_f16
                        .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }

            let g_w_ptr = if lay.gate_ty == GgmlType::F16 && layout_gu == 0 {
                ptrs.gate_ptr
            } else {
                self.dequant_expert_matrix_f16(
                    ptrs.gate_ptr,
                    lay.gate_ty,
                    layout_gu,
                    w_f16,
                    ff,
                    d,
                    stream,
                )?;
                w_f16
            };
            self.cublas
                .gemm_f16_tn_f32(g_w_ptr, x_f16, g_p, sm, ff, d, stream)?;

            let u_w_ptr = if lay.up_ty == GgmlType::F16 && layout_gu == 0 {
                ptrs.up_ptr
            } else {
                self.dequant_expert_matrix_f16(
                    ptrs.up_ptr,
                    lay.up_ty,
                    layout_gu,
                    w_f16,
                    ff,
                    d,
                    stream,
                )?;
                w_f16
            };
            self.cublas
                .gemm_f16_tn_f32(u_w_ptr, x_f16, u_p, sm, ff, d, stream)?;

            self.launch_swiglu_f32_to_f16(g_p, u_p, mid_f16, sm * ff, stream)?;

            let d_w_ptr = if lay.down_ty == GgmlType::F16 && layout_dn == 0 {
                ptrs.down_ptr
            } else {
                self.dequant_expert_matrix_f16(
                    ptrs.down_ptr,
                    lay.down_ty,
                    layout_dn,
                    w_f16,
                    d,
                    ff,
                    stream,
                )?;
                w_f16
            };
            self.cublas
                .gemm_f16_tn_f32(d_w_ptr, mid_f16, dn_p, sm, d, ff, stream)?;

            {
                let mut src = dn_p;
                let mut ids = cur_ids;
                let mut wts = cur_wts;
                let mut dst = out_f32;
                let mut mi = sm as i32;
                let mut di = d as i32;
                let mut p = [
                    &mut src as *mut u64 as *mut c_void,
                    &mut ids as *mut u64 as *mut c_void,
                    &mut wts as *mut u64 as *mut c_void,
                    &mut dst as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                ];
                let grid_x = (((sm * (d / 4)) + 255) / 256) as u32;
                // SAFETY: Argument types match k_scatter_add_rows_f32 ABI.
                unsafe {
                    self.k
                        .scatter_add_rows_f32
                        .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }
            s0 += sm;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_moe_prefill_layer(
        &mut self,
        il: usize,
        x_f32: u64,
        x_q8_opt: Option<u64>,
        out_f32: u64,
        m: usize,
        is_macro_vmm: bool,
        mut prof: Option<&mut PrefillProf>,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let k_top = self.cfg.n_expert_used;
        let lay = self.vcache.layouts[il];

        let tr0 = if prof.is_some() {
            Some(Instant::now())
        } else {
            None
        };
        self.ev_compute_done.record(&self.stream_compute)?;
        self.stream_dma.wait_event(&self.ev_compute_done)?;

        {
            let ids_s = self.scratch.h_router_ids.as_mut_slice();
            // SAFETY: h_router_ids holds >= m * k_top i32 elements.
            let ids_i32 = unsafe {
                core::slice::from_raw_parts_mut(ids_s.as_mut_ptr() as *mut i32, m * k_top)
            };
            self.scratch
                .topk_ids
                .download_at_async(0, ids_i32, &self.stream_dma)?;
            let wts_s = self.scratch.h_router_wts.as_mut_slice();
            // SAFETY: h_router_wts holds >= m * k_top f32 elements.
            let wts_f32 = unsafe {
                core::slice::from_raw_parts_mut(wts_s.as_mut_ptr() as *mut f32, m * k_top)
            };
            self.scratch
                .topk_wts
                .download_at_async(0, wts_f32, &self.stream_dma)?;
        }
        self.ev_ids_done.record(&self.stream_dma)?;
        self.ev_ids_done.synchronize()?;

        let n_expert = self.cfg.n_expert;
        let mut by_exp: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_expert];
        {
            let ids_b = self.scratch.h_router_ids.as_slice();
            let wts_b = self.scratch.h_router_wts.as_slice();
            // SAFETY: h_router_{ids,wts} contain m * k_top valid entries after ev_ids_done sync.
            let (ids_sl, wts_sl) = unsafe {
                (
                    core::slice::from_raw_parts(ids_b.as_ptr() as *const i32, m * k_top),
                    core::slice::from_raw_parts(wts_b.as_ptr() as *const f32, m * k_top),
                )
            };
            for t in 0..m {
                let row_base = t * k_top;
                for k in 0..k_top {
                    let eid = ids_sl[row_base + k] as usize;
                    let w = wts_sl[row_base + k];
                    by_exp[eid].push((t, w));
                }
            }
        }

        let mut hot_gpu_raw: Vec<(ExpertSlotPtrs, Vec<(usize, f32)>)> = Vec::with_capacity(n_expert);
        let mut cold_slots: Vec<Option<Vec<(usize, f32)>>> = vec![None; n_expert];
        let mut cold_eids: Vec<usize> = Vec::with_capacity(n_expert);
        for (eid, toks) in by_exp.into_iter().enumerate() {
            if toks.is_empty() {
                continue;
            }
            self.vcache
                .record_prefill_expert_hits(il, eid, toks.len() as u64);
            if let Some(ptrs) = self.vcache.lookup(il, eid) {
                hot_gpu_raw.push((ptrs, toks));
                continue;
            }
            cold_slots[eid] = Some(toks);
            cold_eids.push(eid);
        }

        let r4_store = self.cpu_moe.r4_store();
        let r4_zero_copy = r4_store.as_ref().is_some_and(|st| {
            st.is_cuda_host_registered() && st.expert_r4_ptrs(il, 0).is_some_and(|s| s.pinned)
        });
        let frac = self.rt_cfg.prefill_pcie_frac.clamp(0.0, 1.0);
        let mut pcie_gpu_raw: Vec<(usize, Vec<(usize, f32)>)> = Vec::with_capacity(cold_eids.len());
        let mut cpu_jobs: Vec<(usize, usize, f32)> = Vec::new();
        let mut sparse_unique_tokens: Vec<i32> = Vec::new();
        if self.vcache.full_resident || frac >= 1.0 {
            for &eid in &cold_eids {
                if let Some(toks) = cold_slots[eid].take() {
                    pcie_gpu_raw.push((eid, toks));
                }
            }
        } else if frac <= 0.0 {
            for &eid in &cold_eids {
                if let Some(toks) = cold_slots[eid].take() {
                    for (t, w) in toks {
                        cpu_jobs.push((t, eid, w));
                    }
                }
            }
        } else if !cold_eids.is_empty() {
            let mut rates = PrefillSplitRates::for_prefill_layer(
                self.cpu_pool.n_threads(),
                12.26,
                m,
                d,
                r4_zero_copy,
            );
            if rates.disable_cpu {
                if is_macro_vmm && prefill_sparse_cpu_enabled() {
                    let cold_refs: Vec<(usize, &[(usize, f32)])> = cold_eids
                        .iter()
                        .filter_map(|&eid| cold_slots[eid].as_deref().map(|toks| (eid, toks)))
                        .collect();
                    let plan = plan_sparse_cpu_prefill_offload(
                        &cold_refs,
                        m,
                        PREFILL_GPU_STATIC_MAX,
                        lay.slot_stride,
                        d,
                        self.cpu_pool.n_threads(),
                        12.26,
                    );
                    let mut is_cpu = vec![false; cold_refs.len()];
                    for &ci in &plan.cpu_cold_indices {
                        is_cpu[ci] = true;
                    }
                    let mut keep_eids: Vec<usize> = Vec::with_capacity(cold_refs.len());
                    for (ci, &(eid, _)) in cold_refs.iter().enumerate() {
                        if !is_cpu[ci] {
                            keep_eids.push(eid);
                        }
                    }
                    for eid in keep_eids {
                        if let Some(toks) = cold_slots[eid].take() {
                            pcie_gpu_raw.push((eid, toks));
                        }
                    }
                    sparse_unique_tokens = plan.unique_tokens;
                    cpu_jobs = plan.remapped_jobs;
                } else {
                    for &eid in &cold_eids {
                        if let Some(toks) = cold_slots[eid].take() {
                            pcie_gpu_raw.push((eid, toks));
                        }
                    }
                }
            } else {
                let cold_counts: Vec<(usize, usize)> = cold_eids
                    .iter()
                    .filter_map(|&eid| cold_slots[eid].as_ref().map(|toks| (eid, toks.len())))
                    .collect();
                let avg_cold = cold_counts.iter().map(|&(_, r)| r).sum::<usize>()
                    / cold_counts.len().max(1);
                rates.max_rows_per_expert = (avg_cold * 2).max(64);
                rates.max_total_cpu_rows = (m * k_top / 2).max(1024);
                let (cpu_eids, pcie_eids) =
                    plan_minimax_cpu_prefill_split(&cold_counts, lay.slot_stride, rates);
                for eid in pcie_eids {
                    if let Some(toks) = cold_slots[eid].take() {
                        pcie_gpu_raw.push((eid, toks));
                    }
                }
                for eid in cpu_eids {
                    if let Some(toks) = cold_slots[eid].take() {
                        for (t, w) in toks {
                            cpu_jobs.push((t, eid, w));
                        }
                    }
                }
                for &eid in &cold_eids {
                    if let Some(toks) = cold_slots[eid].take() {
                        pcie_gpu_raw.push((eid, toks));
                    }
                }
            }
        }
        pcie_gpu_raw.sort_unstable_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));

        let t_gpu0 = Instant::now();
        let mut small_soa_groups: Vec<MoeGroupDesc> = Vec::new();
        let mut small_mid_cur = 0usize;
        let allow_small_soa = x_q8_opt.is_some() && lay.gu_soa16 && lay.down_soa16;

        let mut hot_gpu: Vec<(ExpertSlotPtrs, usize, usize)> = Vec::with_capacity(hot_gpu_raw.len());
        let mut pcie_gpu: Vec<(usize, usize, usize)> = Vec::with_capacity(pcie_gpu_raw.len());
        let mut packed_n = 0usize;
        {
            let h_ids_b = self.scratch.h_prefill_tok_ids.as_mut_slice();
            let h_wts_b = self.scratch.h_prefill_tok_wts.as_mut_slice();
            // SAFETY: h_prefill_tok_{ids,wts} are pinned with capacity >= m * k_top elements.
            let (h_ids, h_wts) = unsafe {
                (
                    core::slice::from_raw_parts_mut(h_ids_b.as_mut_ptr() as *mut i32, m * k_top),
                    core::slice::from_raw_parts_mut(h_wts_b.as_mut_ptr() as *mut f32, m * k_top),
                )
            };
            for (ptrs, toks) in hot_gpu_raw {
                if allow_small_soa && toks.len() <= 8 {
                    let need_g = (toks.len() + 3) / 4;
                    if small_soa_groups.len() + need_g <= MOE_GROUP_MAX
                        && small_mid_cur + toks.len() <= MOE_GROUP_MID_MAX
                    {
                        for chunk in toks.chunks(4) {
                            let mut gd = MoeGroupDesc {
                                gate_ptr: ptrs.gate_ptr,
                                up_ptr: ptrs.up_ptr,
                                down_ptr: ptrs.down_ptr,
                                m_cnt: chunk.len() as i32,
                                mid_base: small_mid_cur as i32,
                                tok_ids: [0; 4],
                                weights: [0.0; 4],
                            };
                            for (i, &(t, w)) in chunk.iter().enumerate() {
                                gd.tok_ids[i] = t as i32;
                                gd.weights[i] = w;
                            }
                            small_mid_cur += chunk.len();
                            small_soa_groups.push(gd);
                        }
                        continue;
                    }
                }
                let off_e = packed_n;
                for (t, w) in toks {
                    h_ids[packed_n] = t as i32;
                    h_wts[packed_n] = w;
                    packed_n += 1;
                }
                hot_gpu.push((ptrs, off_e, packed_n - off_e));
            }
            for (eid, toks) in pcie_gpu_raw {
                let off_e = packed_n;
                for (t, w) in toks {
                    h_ids[packed_n] = t as i32;
                    h_wts[packed_n] = w;
                    packed_n += 1;
                }
                pcie_gpu.push((eid, off_e, packed_n - off_e));
            }
            if !sparse_unique_tokens.is_empty() {
                let n_u = sparse_unique_tokens.len();
                debug_assert!(packed_n + n_u <= m * k_top);
                h_ids[packed_n..packed_n + n_u].copy_from_slice(&sparse_unique_tokens);
            }
        }

        if let Some(x_q8) = x_q8_opt {
            if !small_soa_groups.is_empty() {
                let gbytes = small_soa_groups.len() * core::mem::size_of::<MoeGroupDesc>();
                // SAFETY: MoeGroupDesc is repr(C) POD matching device struct layout.
                let src_b = unsafe {
                    core::slice::from_raw_parts(small_soa_groups.as_ptr() as *const u8, gbytes)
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
                    small_soa_groups.len(),
                    &self.stream_compute,
                )?;
            }
        }

        if packed_n > 0 {
            self.scratch.prefill_tok_ids.upload_at_async_raw(
                0,
                self.scratch.h_prefill_tok_ids.as_ptr(),
                packed_n * 4,
                &self.stream_compute,
            )?;
            self.scratch.prefill_tok_wts.upload_at_async_raw(
                0,
                self.scratch.h_prefill_tok_wts.as_ptr(),
                packed_n * 4,
                &self.stream_compute,
            )?;
        }

        let tok_ids_base = self.scratch.prefill_tok_ids.as_device_ptr();
        let tok_wts_base = self.scratch.prefill_tok_wts.as_device_ptr();
        let has_cpu = !cpu_jobs.is_empty();
        let is_sparse_cpu = has_cpu && !sparse_unique_tokens.is_empty();
        let cpu_m = if is_sparse_cpu {
            sparse_unique_tokens.len()
        } else {
            m
        };
        let sparse_ids_dev = tok_ids_base + (packed_n * 4) as u64;

        if has_cpu {
            self.stream_fetch.wait_event(&self.ev_compute_done)?;
            let x_s = self.scratch.h_mixed_f32.as_mut_slice();
            // SAFETY: h_mixed_f32 holds >= cpu_m * d f32 elements.
            let x_host = unsafe {
                core::slice::from_raw_parts_mut(x_s.as_mut_ptr() as *mut f32, cpu_m * d)
            };
            if is_sparse_cpu {
                // SAFETY: h_prefill_tok_ids has capacity >= (packed_n + cpu_m) * 4 bytes.
                let src_ids_ptr = unsafe { self.scratch.h_prefill_tok_ids.as_ptr().add(packed_n * 4) };
                self.scratch.prefill_tok_ids.upload_at_async_raw(
                    packed_n * 4,
                    src_ids_ptr,
                    cpu_m * 4,
                    &self.stream_fetch,
                )?;
                {
                    let mut src = x_f32;
                    let mut ids = sparse_ids_dev;
                    let mut dst = self.scratch.mixed_f32.as_device_ptr();
                    let mut nr = cpu_m as i32;
                    let mut di = d as i32;
                    let mut p = [
                        &mut src as *mut u64 as *mut c_void,
                        &mut ids as *mut u64 as *mut c_void,
                        &mut dst as *mut u64 as *mut c_void,
                        &mut nr as *mut i32 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                    ];
                    let grid_x = (((cpu_m * (d / 4)) + 255) / 256) as u32;
                    // SAFETY: Argument types match k_gather_rows_f32 ABI.
                    unsafe {
                        self.k.gather_rows_f32.launch(
                            (grid_x, 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream_fetch,
                            &mut p,
                        )?;
                    }
                }
                self.scratch
                    .mixed_f32
                    .download_at_async(0, x_host, &self.stream_fetch)?;
            } else if !is_macro_vmm {
                self.scratch
                    .mixed_f32
                    .download_at_async(0, x_host, &self.stream_fetch)?;
            } else {
                let mut s0 = 0usize;
                while s0 < m {
                    let sm = (m - s0).min(PREFILL_GPU_STATIC_MAX);
                    self.scratch.mixed_f32.copy_from_dev_async(
                        0,
                        x_f32 + (s0 * d * 4) as u64,
                        sm * d * 4,
                        &self.stream_fetch,
                    )?;
                    self.scratch.mixed_f32.download_at_async(
                        0,
                        &mut x_host[s0 * d..(s0 + sm) * d],
                        &self.stream_fetch,
                    )?;
                    s0 += sm;
                }
            }
            self.ev_x_done.record(&self.stream_fetch)?;
        }

        if let (Some(p), Some(t)) = (prof.as_deref_mut(), tr0) {
            self.stream_compute.synchronize()?;
            p.moe_route_host_us += t.elapsed().as_micros() as u64;
        }
        let lyr = self.cpu_moe.layers[il];
        let dax_direct = !r4_zero_copy
            && self.rt_cfg.dax_dma
            && r4_store.is_none()
            && self
                .dax_window
                .ensure_layer_pinned(&self.ctx, &lyr, self.cfg.n_expert);
        let dma_pool = if has_cpu { None } else { Some(self.cpu_pool) };
        let n_ring = self.vcache.dma_ring.n_slots();
        let batch_max = if r4_zero_copy || dax_direct {
            1usize
        } else {
            (n_ring / 2).clamp(1, 3)
        };
        let target_ahead = if r4_zero_copy {
            n_ring.saturating_sub(2).clamp(1, 28)
        } else {
            n_ring.saturating_sub(batch_max).max(1)
        };
        let n_pcie = pcie_gpu.len();
        let mut staged: Vec<(usize, ExpertSlotPtrs, bool)> = Vec::with_capacity(n_pcie);
        let mut next_stage = 0usize;
        let mut raw_tmp: Vec<(usize, ExpertSlotPtrs)> = Vec::with_capacity(3);

        if n_pcie > 0 {
            let prefetch = target_ahead.min(n_pcie);
            let t_dma = Instant::now();
            while next_stage < prefetch {
                if r4_zero_copy {
                    let eid = pcie_gpu[next_stage].0;
                    if let Some((si, ptrs)) = self.vcache.dma_ring.stage_expert_direct_r4(
                        il,
                        eid,
                        r4_store.as_deref().unwrap(),
                        &self.stream_dma,
                    )? {
                        staged.push((si, ptrs, true));
                        next_stage += 1;
                        continue;
                    }
                }
                if dax_direct {
                    let eid = pcie_gpu[next_stage].0;
                    let (si, ptrs) = self.vcache.dma_ring.stage_expert_direct_dax(
                        &lyr,
                        &lay,
                        eid,
                        &self.stream_dma,
                    )?;
                    staged.push((si, ptrs, false));
                    next_stage += 1;
                } else {
                    let take = (prefetch - next_stage).min(batch_max);
                    let mut eids = [0usize; 3];
                    for j in 0..take {
                        eids[j] = pcie_gpu[next_stage + j].0;
                    }
                    raw_tmp.clear();
                    self.vcache.dma_ring.stage_experts_batch_r4(
                        il,
                        &lyr,
                        &lay,
                        &eids[..take],
                        &self.stream_dma,
                        r4_store.as_ref(),
                        dma_pool,
                        &mut raw_tmp,
                    )?;
                    for &(si, ptrs) in &raw_tmp {
                        staged.push((si, ptrs, false));
                    }
                    next_stage += take;
                }
            }
            let d_us = t_dma.elapsed().as_micros() as u64;
            self.stats.pcie_dma_us += d_us;
            if let Some(p) = prof.as_deref_mut() {
                p.moe_pcie_stage_wait_us += d_us;
            }
        }

        let thot0 = if prof.is_some() {
            Some(Instant::now())
        } else {
            None
        };
        let hot_gu_layout = if lay.gu_soa16 { 1u8 } else { 0u8 };
        let hot_dn_layout = if lay.down_soa16 { 1u8 } else { 0u8 };
        let mut exp_seq = 0usize;
        let head_gpu = if pcie_gpu.is_empty() {
            hot_gpu.len()
        } else {
            hot_gpu.len().min(target_ahead.min(20))
        };
        for &(ptrs, off_e, m_e) in &hot_gpu[..head_gpu] {
            self.run_gpu_tc_expert_prefill(
                il,
                ptrs,
                hot_gu_layout,
                hot_dn_layout,
                exp_seq,
                x_f32,
                tok_ids_base + (off_e * 4) as u64,
                tok_wts_base + (off_e * 4) as u64,
                m_e,
                out_f32,
                &self.stream_compute,
            )?;
            exp_seq += 1;
        }
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), thot0) {
            self.stream_compute.synchronize()?;
            p.moe_hot_gpu_us += t.elapsed().as_micros() as u64;
        }

        if has_cpu {
            self.ev_x_done.synchronize()?;
            let x_ptr = self.scratch.h_mixed_f32.as_ptr() as *const f32;
            let out_ptr = self.scratch.h_cpu_moe_out.as_mut_ptr() as *mut f32;
            // SAFETY: h_mixed_f32 and h_cpu_moe_out are pinned and stay live until finish_bg below.
            let (x_slice, out_slice) = unsafe {
                (
                    core::slice::from_raw_parts(x_ptr, cpu_m * d),
                    core::slice::from_raw_parts_mut(out_ptr, cpu_m * d),
                )
            };
            // SAFETY: x_slice, cpu_jobs, and out_slice stay live until finish_bg below.
            unsafe {
                self.cpu_moe
                    .launch_layer_batch_bg(self.cpu_pool, il, x_slice, cpu_m, &cpu_jobs, out_slice);
            }
        }

        if n_pcie > 0 {
            let rem_gpu = hot_gpu.len() - head_gpu;
            let refill_trigger = if r4_zero_copy {
                target_ahead.saturating_sub(4)
            } else {
                target_ahead.saturating_sub(batch_max)
            };
            let mut gpu_cursor = 0usize;
            for step in 0..n_pcie {
                let th_rem = if prof.is_some() && gpu_cursor * n_pcie < (step + 1) * rem_gpu {
                    Some(Instant::now())
                } else {
                    None
                };
                while gpu_cursor * n_pcie < (step + 1) * rem_gpu {
                    let (ptrs, off_e, m_e) = hot_gpu[head_gpu + gpu_cursor];
                    self.run_gpu_tc_expert_prefill(
                        il,
                        ptrs,
                        hot_gu_layout,
                        hot_dn_layout,
                        exp_seq,
                        x_f32,
                        tok_ids_base + (off_e * 4) as u64,
                        tok_wts_base + (off_e * 4) as u64,
                        m_e,
                        out_f32,
                        &self.stream_compute,
                    )?;
                    exp_seq += 1;
                    gpu_cursor += 1;
                }
                if let (Some(p), Some(t)) = (prof.as_deref_mut(), th_rem) {
                    self.stream_compute.synchronize()?;
                    p.moe_hot_gpu_us += t.elapsed().as_micros() as u64;
                }
                let (_, off_e, m_e) = pcie_gpu[step];
                let (si, ring_ptrs, is_r4) = staged[step];
                let ring_layout = if is_r4 { 2u8 } else { 0u8 };
                if let Some(p) = prof.as_deref_mut() {
                    let tw = Instant::now();
                    self.vcache.dma_ring.dma_done_events[si].synchronize()?;
                    p.moe_pcie_stage_wait_us += tw.elapsed().as_micros() as u64;
                } else {
                    self.stream_compute
                        .wait_event(&self.vcache.dma_ring.dma_done_events[si])?;
                }
                let tpg = if prof.is_some() {
                    Some(Instant::now())
                } else {
                    None
                };
                self.run_gpu_tc_expert_prefill(
                    il,
                    ring_ptrs,
                    ring_layout,
                    ring_layout,
                    exp_seq,
                    x_f32,
                    tok_ids_base + (off_e * 4) as u64,
                    tok_wts_base + (off_e * 4) as u64,
                    m_e,
                    out_f32,
                    &self.stream_compute,
                )?;
                exp_seq += 1;
                self.vcache
                    .dma_ring
                    .mark_ring_slot_done(si, &self.stream_compute)?;
                if let (Some(p), Some(t)) = (prof.as_deref_mut(), tpg) {
                    self.stream_compute.synchronize()?;
                    p.moe_pcie_gpu_us += t.elapsed().as_micros() as u64;
                }
                if next_stage < n_pcie && (next_stage - (step + 1)) <= refill_trigger {
                    let t_dma = Instant::now();
                    if r4_zero_copy {
                        let want = (n_pcie - next_stage).min(4);
                        for _ in 0..want {
                            let eid = pcie_gpu[next_stage].0;
                            if let Some((nsi, nptrs)) = self.vcache.dma_ring.stage_expert_direct_r4(
                                il,
                                eid,
                                r4_store.as_deref().unwrap(),
                                &self.stream_dma,
                            )? {
                                staged.push((nsi, nptrs, true));
                                next_stage += 1;
                            } else {
                                raw_tmp.clear();
                                self.vcache.dma_ring.stage_experts_batch_r4(
                                    il,
                                    &lyr,
                                    &lay,
                                    &[eid],
                                    &self.stream_dma,
                                    r4_store.as_ref(),
                                    dma_pool,
                                    &mut raw_tmp,
                                )?;
                                for &(nsi, nptrs) in &raw_tmp {
                                    staged.push((nsi, nptrs, false));
                                }
                                next_stage += 1;
                            }
                        }
                    } else if dax_direct {
                        let eid = pcie_gpu[next_stage].0;
                        let (nsi, nptrs) = self.vcache.dma_ring.stage_expert_direct_dax(
                            &lyr,
                            &lay,
                            eid,
                            &self.stream_dma,
                        )?;
                        staged.push((nsi, nptrs, false));
                        next_stage += 1;
                    } else {
                        let take = (n_pcie - next_stage).min(batch_max);
                        let mut eids = [0usize; 3];
                        for j in 0..take {
                            eids[j] = pcie_gpu[next_stage + j].0;
                        }
                        raw_tmp.clear();
                        self.vcache.dma_ring.stage_experts_batch_r4(
                            il,
                            &lyr,
                            &lay,
                            &eids[..take],
                            &self.stream_dma,
                            r4_store.as_ref(),
                            dma_pool,
                            &mut raw_tmp,
                        )?;
                        for &(nsi, nptrs) in &raw_tmp {
                            staged.push((nsi, nptrs, false));
                        }
                        next_stage += take;
                    }
                    let d_us = t_dma.elapsed().as_micros() as u64;
                    self.stats.pcie_dma_us += d_us;
                    if let Some(p) = prof.as_deref_mut() {
                        p.moe_pcie_stage_wait_us += d_us;
                    }
                }
            }
        }
        self.stats.moe_gpu_us += t_gpu0.elapsed().as_micros() as u64;

        if has_cpu {
            let t_cpu_wait = Instant::now();
            self.cpu_moe.finish_bg(self.cpu_pool);
            self.stats.moe_cpu_us += t_cpu_wait.elapsed().as_micros() as u64;
            if is_sparse_cpu {
                let mut src = self.scratch.h_cpu_moe_out.as_device_ptr();
                let mut ids = sparse_ids_dev;
                let mut wts = 0u64;
                let mut dst = out_f32;
                let mut mi = cpu_m as i32;
                let mut di = d as i32;
                let mut p = [
                    &mut src as *mut u64 as *mut c_void,
                    &mut ids as *mut u64 as *mut c_void,
                    &mut wts as *mut u64 as *mut c_void,
                    &mut dst as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                ];
                let grid_x = (((cpu_m * (d / 4)) + 255) / 256) as u32;
                // SAFETY: Argument types match k_scatter_add_rows_f32 ABI with null weights for unweighted add.
                unsafe {
                    self.k.scatter_add_rows_f32.launch(
                        (grid_x, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream_compute,
                        &mut p,
                    )?;
                }
            } else {
                self.launch_add_inplace(
                    out_f32,
                    self.scratch.h_cpu_moe_out.as_device_ptr(),
                    m * d,
                    &self.stream_compute,
                )?;
            }
        }
        Ok(())
    }

    fn ensure_prefill_macro_vmm(&mut self, rem_tokens: usize) -> Result<usize, String> {
        if rem_tokens <= PREFILL_GPU_STATIC_MAX {
            return Ok(rem_tokens);
        }
        if let Some(ref mv) = self.scratch.held_macro_vmm {
            let cap = mv.cap_tokens;
            if cap >= rem_tokens.min(PREFILL_CHUNK_MAX) || cap >= 8192 {
                return Ok(rem_tokens.min(cap));
            }
            self.release_held_prefill_macro_vmm()?;
        }
        let Ok(Some(gran)) = self.ctx.vmm_granularity() else {
            return Ok(rem_tokens.min(PREFILL_GPU_STATIC_MAX));
        };
        let d = self.cfg.n_embd;
        let hc_dim = self.cfg.hc_dim();
        let candidates = [rem_tokens.min(PREFILL_CHUNK_MAX), rem_tokens.min(8192)];
        for &cand in &candidates {
            if cand <= PREFILL_GPU_STATIC_MAX {
                continue;
            }
            let res_hc_bytes = (cand * hc_dim * 4 + 255) & !255;
            let mixed_bytes = (cand * d * 4 + 255) & !255;
            let block_bytes = mixed_bytes;
            let total_bytes = res_hc_bytes + mixed_bytes + block_bytes;
            let need_chunks = total_bytes.div_ceil(gran);

            if !self.vcache.full_resident {
                if self.vcache.available_vmm_shrink_chunks() < need_chunks {
                    continue;
                }
                let Ok(mut range) = self.ctx.reserve_vmm_range(total_bytes) else {
                    continue;
                };
                self.stream_compute.synchronize()?;
                let mut donors = self.vcache.shrink_for_kv(need_chunks, &self.stream_compute)?;
                if donors.len() < need_chunks {
                    let _ = self.vcache.regrow_from_kv(donors, &self.stream_compute);
                    continue;
                }
                let mut mapped_ok = true;
                while range.mapped_chunks() < need_chunks {
                    if let Some(ch) = donors.pop() {
                        if let Err((c, _)) = range.map_chunk(ch) {
                            donors.push(c);
                            mapped_ok = false;
                            break;
                        }
                    } else {
                        mapped_ok = false;
                        break;
                    }
                }
                if !mapped_ok {
                    while let Ok(Some(c)) = range.unmap_pop() {
                        donors.push(c);
                    }
                    let _ = self.vcache.regrow_from_kv(donors, &self.stream_compute);
                    continue;
                }
                if !donors.is_empty() {
                    let _ = self.vcache.regrow_from_kv(donors, &self.stream_compute);
                }
                if self
                    .scratch
                    .ensure_host_macro_cap(&self.ctx, &self.cfg, cand)
                    .is_err()
                {
                    let mut back: Vec<CudaVmmChunk> = Vec::with_capacity(range.mapped_chunks());
                    while let Ok(Some(c)) = range.unmap_pop() {
                        back.push(c);
                    }
                    let _ = self.vcache.regrow_from_kv(back, &self.stream_compute);
                    continue;
                }
                self.cpu_moe
                    .sync_warm_residency(|il, eid| self.vcache.peek(il, eid).is_some());
                self.scratch.held_macro_vmm = Some(PrefillMacroVmm {
                    range,
                    cap_tokens: cand,
                    res_hc_off: 0,
                    mixed_f32_off: res_hc_bytes,
                    block_out_off: res_hc_bytes + mixed_bytes,
                    borrowed_from_vcache: true,
                });
                return Ok(cand);
            } else {
                let Ok((free_bytes, _)) = self.ctx.mem_info() else {
                    continue;
                };
                if free_bytes < total_bytes.saturating_add(768 * 1024 * 1024) {
                    continue;
                }
                let Ok(mut range) = self.ctx.reserve_vmm_range(total_bytes) else {
                    continue;
                };
                let mut mapped_ok = true;
                for _ in 0..need_chunks {
                    match self.ctx.create_vmm_chunk(gran) {
                        Ok(ch) => {
                            if range.map_chunk(ch).is_err() {
                                mapped_ok = false;
                                break;
                            }
                        }
                        Err(_) => {
                            mapped_ok = false;
                            break;
                        }
                    }
                }
                if !mapped_ok {
                    continue;
                }
                if self
                    .scratch
                    .ensure_host_macro_cap(&self.ctx, &self.cfg, cand)
                    .is_err()
                {
                    continue;
                }
                self.scratch.held_macro_vmm = Some(PrefillMacroVmm {
                    range,
                    cap_tokens: cand,
                    res_hc_off: 0,
                    mixed_f32_off: res_hc_bytes,
                    block_out_off: res_hc_bytes + mixed_bytes,
                    borrowed_from_vcache: false,
                });
                return Ok(cand);
            }
        }
        Ok(rem_tokens.min(PREFILL_GPU_STATIC_MAX))
    }

    pub fn release_held_prefill_macro_vmm(&mut self) -> Result<(), String> {
        let Some(mut mv) = self.scratch.held_macro_vmm.take() else {
            return Ok(());
        };
        self.stream_compute.synchronize()?;
        self.stream_dma.synchronize()?;
        if mv.borrowed_from_vcache {
            let mut chunks: Vec<CudaVmmChunk> = Vec::with_capacity(mv.range.mapped_chunks());
            while let Some(ch) = mv.range.unmap_pop()? {
                chunks.push(ch);
            }
            let regained = self.vcache.regrow_from_kv(chunks, &self.stream_compute)?;
            if regained > 0 {
                self.cpu_moe
                    .sync_warm_residency(|il, eid| self.vcache.peek(il, eid).is_some());
            }
            self.stream_compute.synchronize()?;
        }
        Ok(())
    }

    pub fn forward_chunk_for_slot(
        &mut self,
        slot_id: usize,
        tokens: &[i32],
    ) -> Result<Vec<f32>, String> {
        self.forward_chunk_for_slot_ex(slot_id, tokens, false)
    }

    pub fn forward_chunk_for_slot_ex(
        &mut self,
        slot_id: usize,
        tokens: &[i32],
        hold_macro_vmm: bool,
    ) -> Result<Vec<f32>, String> {
        self.ctx.set_current()?;
        if tokens.is_empty() {
            return Err("forward_chunk_for_slot requires non-empty tokens".to_string());
        }
        self.ensure_spec_committed(slot_id)?;
        if self.slots[slot_id].seq_len + tokens.len() > self.max_ctx {
            return Err(format!(
                "slot {slot_id} prefill {}+{} > max_ctx {}",
                self.slots[slot_id].seq_len,
                tokens.len(),
                self.max_ctx
            ));
        }

        if let Err(e) = self.ensure_kv_mapped(slot_id, self.slots[slot_id].seq_len + tokens.len()) {
            let _ = self.release_held_prefill_macro_vmm();
            return Err(e);
        }
        self.vcache.flush_pending_promotes()?;
        self.vcache.sync_device_tables(&self.stream_compute)?;
        self.has_pending_promote = false;
        if let Some(df) = self.dflash2.as_mut() {
            df.drain_pending_tap_log()?;
        }
        if self.scratch.prefill_hist_tokens == 0 && !self.vcache.full_resident {
            self.vcache.begin_prefill_histogram();
        }
        let t0 = Instant::now();
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let hc_dim = self.cfg.hc_dim();
        let k_top = self.cfg.n_expert_used;
        let mut off = 0usize;
        let mut last_logits = Vec::new();
        let prof_on = prefill_prof_enabled();
        let mut prof_opt = if prof_on {
            Some(PrefillProf::default())
        } else {
            None
        };

        let all_res: Result<(), String> = (|| {
            while off < tokens.len() {
                let rem = tokens.len() - off;
                let chunk_len = self.ensure_prefill_macro_vmm(rem)?;
                let chunk = &tokens[off..off + chunk_len];
                let is_last = off + chunk_len == tokens.len();

                if chunk_len <= DECODE_BATCH_MAX {
                    self.release_held_prefill_macro_vmm()?;
                    let all_lg = self.forward_chunk_spec_for_slot(slot_id, chunk)?;
                    if self.dflash2.is_some() {
                        self.dflash2_commit_accepted(slot_id, chunk_len)?;
                    }
                    if is_last && !hold_macro_vmm {
                        let v = self.vocab_size;
                        last_logits = all_lg[(chunk_len - 1) * v..chunk_len * v].to_vec();
                    }
                    off += chunk_len;
                    continue;
                }

                let is_macro_vmm = chunk_len > PREFILL_GPU_STATIC_MAX
                    && self.scratch.held_macro_vmm.is_some();
                let (res_hc, mixed_f32, block_out) = if is_macro_vmm {
                    let mv = self.scratch.held_macro_vmm.as_ref().unwrap();
                    let base = mv.range.as_device_ptr();
                    (
                        base + mv.res_hc_off as u64,
                        base + mv.mixed_f32_off as u64,
                        base + mv.block_out_off as u64,
                    )
                } else {
                    (
                        self.scratch.res_hc.as_device_ptr(),
                        self.scratch.mixed_f32.as_device_ptr(),
                        self.scratch.block_out.as_device_ptr(),
                    )
                };

                let start_pos = self.slots[slot_id].seq_len;
                let temb0 = if prof_opt.is_some() {
                    self.stream_compute.synchronize()?;
                    Some(Instant::now())
                } else {
                    None
                };
                let has_ple_host = self.prepare_ple_macro_host(slot_id, chunk)?;
                let xn_f32 = self.scratch.xn_f32.as_device_ptr();
                let xn_q8 = self.scratch.xn_q8.as_device_ptr();
                let mixed_q8 = self.scratch.mixed_q8.as_device_ptr();
                let hc_inj = self.scratch.hc_inj.as_device_ptr();
                let mixer_tmp = self.scratch.cpu_moe_out.as_device_ptr();
                let topk_ids_base = self.scratch.topk_ids.as_device_ptr();
                let topk_wts_base = self.scratch.topk_wts.as_device_ptr();

                let mut emb_off = 0usize;
                while emb_off < chunk_len {
                    let sub_m = (chunk_len - emb_off).min(PREFILL_SUBCHUNK);
                    self.embed_tokens_to_hc4(
                        &chunk[emb_off..emb_off + sub_m],
                        res_hc + (emb_off * hc_dim * 4) as u64,
                        &self.stream_compute,
                    )?;
                    emb_off += sub_m;
                }
                if let (Some(p), Some(t)) = (prof_opt.as_mut(), temb0) {
                    self.stream_compute.synchronize()?;
                    p.embed_us += t.elapsed().as_micros() as u64;
                }

                let n_layer = self.layers.len();
                let wf16_base = self.scratch.w_f16.as_device_ptr();
                let wf16_bytes = self.scratch.w_f16.bytes();
                let block_out_bytes = chunk_len * d * 4;
                let multi_sub = chunk_len > PREFILL_SUBCHUNK;
                for il in 0..n_layer {
                    if multi_sub {
                        if has_ple_host && self.layers[il].ple.is_some() {
                            let tple = if prof_opt.is_some() {
                                self.stream_compute.synchronize()?;
                                Some(Instant::now())
                            } else {
                                None
                            };
                            let mut ple_sub_idx = 0usize;
                            let mut sub0 = 0usize;
                            while sub0 < chunk_len {
                                let sub_m = (chunk_len - sub0).min(PREFILL_SUBCHUNK);
                                let sub_res_hc = res_hc + (sub0 * hc_dim * 4) as u64;
                                self.upload_ple_subchunk(sub0, sub_m, ple_sub_idx > 0)?;
                                if let Some(ple) = &self.layers[il].ple {
                                    self.run_ple_layer(
                                        ple,
                                        &[slot_id],
                                        true,
                                        sub_res_hc,
                                        sub_m,
                                        true,
                                        &self.stream_compute,
                                    )?;
                                }
                                self.ev_compute_done.record(&self.stream_compute)?;
                                ple_sub_idx += 1;
                                sub0 += sub_m;
                            }
                            if let (Some(p), Some(t)) = (prof_opt.as_mut(), tple) {
                                self.stream_compute.synchronize()?;
                                p.ple_us += t.elapsed().as_micros() as u64;
                            }
                        }

                        {
                            let thca = if prof_opt.is_some() {
                                self.stream_compute.synchronize()?;
                                Some(Instant::now())
                            } else {
                                None
                            };
                            let mut arena = F16Arena::new((wf16_base, wf16_bytes), (0, 0));
                            let (mut pre_di0, mut pre_di1, need_di1) = match &self.layers[il].hc_attn_di {
                                HcDownInjectDev::Fused { down_inject } => (
                                    self.pre_dequant_weight(
                                        down_inject,
                                        &mut arena,
                                        &self.stream_compute,
                                    )?,
                                    None,
                                    false,
                                ),
                                HcDownInjectDev::Split { down, inject } => (
                                    self.pre_dequant_weight(
                                        down,
                                        &mut arena,
                                        &self.stream_compute,
                                    )?,
                                    self.pre_dequant_weight(
                                        inject,
                                        &mut arena,
                                        &self.stream_compute,
                                    )?,
                                    true,
                                ),
                            };
                            let mut pre_up = self.pre_dequant_weight(
                                &self.layers[il].hc_attn_up,
                                &mut arena,
                                &self.stream_compute,
                            )?;
                            if pre_di0.is_none() || (need_di1 && pre_di1.is_none()) || pre_up.is_none() {
                                pre_di0 = None;
                                pre_di1 = None;
                                pre_up = None;
                            }
                            let mut sub0 = 0usize;
                            while sub0 < chunk_len {
                                let sub_m = (chunk_len - sub0).min(PREFILL_SUBCHUNK);
                                let sub_res_hc = res_hc + (sub0 * hc_dim * 4) as u64;
                                let sub_mixed_f32 = mixed_f32 + (sub0 * d * 4) as u64;
                                let sub_hc_inj = hc_inj + (sub0 * hc * 4) as u64;
                                let need_attn_q8 = hc_di_needs_q8(&self.layers[il].hc_attn_di)
                                    && (sub_m <= DECODE_BATCH_MAX
                                        || hc_di_exceeds_wf16(&self.layers[il].hc_attn_di));
                                self.launch_hc_grouped_rmsnorm(
                                    sub_res_hc,
                                    self.layers[il].hc_attn_norm.as_device_ptr(),
                                    xn_f32,
                                    if need_attn_q8 { xn_q8 } else { 0u64 },
                                    sub_m,
                                    &self.stream_compute,
                                )?;
                                self.launch_hc_mix_after_norm_predeq(
                                    &self.layers[il].hc_attn_di,
                                    &self.layers[il].hc_attn_up,
                                    pre_di0,
                                    pre_di1,
                                    pre_up,
                                    xn_f32,
                                    xn_q8,
                                    sub_mixed_f32,
                                    0u64,
                                    sub_hc_inj,
                                    sub_m,
                                    true,
                                    &self.stream_compute,
                                )?;
                                sub0 += sub_m;
                            }
                            if let (Some(p), Some(t)) = (prof_opt.as_mut(), thca) {
                                self.stream_compute.synchronize()?;
                                p.hc_attn_us += t.elapsed().as_micros() as u64;
                            }
                        }

                        if matches!(self.layers[il].mixer, MixerLayerDev::Gdn(_)) {
                            let tgp0 = if prof_opt.is_some() {
                                self.stream_compute.synchronize()?;
                                Some(Instant::now())
                            } else {
                                None
                            };
                            let mut arena =
                                F16Arena::new((block_out, block_out_bytes), (wf16_base, wf16_bytes));
                            let mut pre_gdn = match &self.layers[il].mixer {
                                MixerLayerDev::Gdn(gdn) => {
                                    let (qkv0, qkv1, need_qkv1) = match &gdn.qkv_gate {
                                        GdnQkvGateDev::Split { qkv, gate } => (
                                            self.pre_dequant_weight(
                                                qkv,
                                                &mut arena,
                                                &self.stream_compute,
                                            )?,
                                            self.pre_dequant_weight(
                                                gate,
                                                &mut arena,
                                                &self.stream_compute,
                                            )?,
                                            true,
                                        ),
                                        GdnQkvGateDev::Fused { qkv_gate } => (
                                            self.pre_dequant_weight(
                                                qkv_gate,
                                                &mut arena,
                                                &self.stream_compute,
                                            )?,
                                            None,
                                            false,
                                        ),
                                    };
                                    let ssm_out = self.pre_dequant_weight(
                                        &gdn.ssm_out,
                                        &mut arena,
                                        &self.stream_compute,
                                    )?;
                                    let (ba0, ba1, need_ba1) = match &gdn.beta_alpha {
                                        GdnBetaAlphaDev::Split { beta, alpha } => (
                                            self.pre_dequant_weight(
                                                beta,
                                                &mut arena,
                                                &self.stream_compute,
                                            )?,
                                            self.pre_dequant_weight(
                                                alpha,
                                                &mut arena,
                                                &self.stream_compute,
                                            )?,
                                            true,
                                        ),
                                        GdnBetaAlphaDev::Fused { beta_alpha } => (
                                            self.pre_dequant_weight(
                                                beta_alpha,
                                                &mut arena,
                                                &self.stream_compute,
                                            )?,
                                            None,
                                            false,
                                        ),
                                    };
                                    let mut pg = GdnPredeq {
                                        qkv0,
                                        qkv1,
                                        ba0,
                                        ba1,
                                        ssm_out,
                                    };
                                    let all_fit = pg.qkv0.is_some()
                                        && (!need_qkv1 || pg.qkv1.is_some())
                                        && pg.ba0.is_some()
                                        && (!need_ba1 || pg.ba1.is_some())
                                        && pg.ssm_out.is_some();
                                    if !all_fit {
                                        Self::clear_if_in(&mut pg.qkv0, wf16_base, wf16_bytes);
                                        Self::clear_if_in(&mut pg.qkv1, wf16_base, wf16_bytes);
                                        Self::clear_if_in(&mut pg.ba0, wf16_base, wf16_bytes);
                                        Self::clear_if_in(&mut pg.ba1, wf16_base, wf16_bytes);
                                        Self::clear_if_in(&mut pg.ssm_out, wf16_base, wf16_bytes);
                                    }
                                    pg
                                }
                                _ => unreachable!(),
                            };
                            let _ = &mut pre_gdn;
                            if let (Some(p), Some(t)) = (prof_opt.as_mut(), tgp0) {
                                self.stream_compute.synchronize()?;
                                p.gdn_proj_us += t.elapsed().as_micros() as u64;
                            }
                            let mut sub0 = 0usize;
                            while sub0 < chunk_len {
                                let sub_m = (chunk_len - sub0).min(PREFILL_SUBCHUNK);
                                let sub_res_hc = res_hc + (sub0 * hc_dim * 4) as u64;
                                let sub_mixed_f32 = mixed_f32 + (sub0 * d * 4) as u64;
                                let sub_hc_inj = hc_inj + (sub0 * hc * 4) as u64;
                                if sub_m <= DECODE_BATCH_MAX {
                                    self.launch_quantize_q8_1(
                                        sub_mixed_f32,
                                        mixed_q8,
                                        sub_m,
                                        d,
                                        &self.stream_compute,
                                    )?;
                                }
                                if let MixerLayerDev::Gdn(gdn) = &self.layers[il].mixer {
                                    self.run_gdn_prefill_wy(
                                        gdn,
                                        &pre_gdn,
                                        slot_id,
                                        sub_mixed_f32,
                                        mixed_q8,
                                        mixer_tmp,
                                        sub_m,
                                        prof_opt.as_mut(),
                                        &self.stream_compute,
                                    )?;
                                }
                                self.launch_hc_combine_inplace(
                                    sub_res_hc,
                                    mixer_tmp,
                                    sub_hc_inj,
                                    sub_m,
                                    &self.stream_compute,
                                )?;
                                sub0 += sub_m;
                            }
                        } else {
                            let tqp0 = if prof_opt.is_some() {
                                self.stream_compute.synchronize()?;
                                Some(Instant::now())
                            } else {
                                None
                            };
                            let mut arena = F16Arena::new((block_out, block_out_bytes), (0, 0));
                            let pre_qsa = match &self.layers[il].mixer {
                                MixerLayerDev::Qsa(qsa) => QsaPredeq {
                                    attn_q: self.pre_dequant_weight(
                                        &qsa.attn_q,
                                        &mut arena,
                                        &self.stream_compute,
                                    )?,
                                    attn_o: self.pre_dequant_weight(
                                        &qsa.attn_output,
                                        &mut arena,
                                        &self.stream_compute,
                                    )?,
                                    attn_k: self.pre_dequant_weight(
                                        &qsa.attn_k,
                                        &mut arena,
                                        &self.stream_compute,
                                    )?,
                                    attn_v: self.pre_dequant_weight(
                                        &qsa.attn_v,
                                        &mut arena,
                                        &self.stream_compute,
                                    )?,
                                    idx_q: self.pre_dequant_weight(
                                        &qsa.idx_q_proj,
                                        &mut arena,
                                        &self.stream_compute,
                                    )?,
                                    idx_k: self.pre_dequant_weight(
                                        &qsa.idx_k_proj,
                                        &mut arena,
                                        &self.stream_compute,
                                    )?,
                                },
                                _ => unreachable!(),
                            };
                            if let (Some(p), Some(t)) = (prof_opt.as_mut(), tqp0) {
                                self.stream_compute.synchronize()?;
                                p.qsa_proj_us += t.elapsed().as_micros() as u64;
                            }
                            let mut sub0 = 0usize;
                            while sub0 < chunk_len {
                                let sub_m = (chunk_len - sub0).min(PREFILL_SUBCHUNK);
                                let sub_res_hc = res_hc + (sub0 * hc_dim * 4) as u64;
                                let sub_mixed_f32 = mixed_f32 + (sub0 * d * 4) as u64;
                                let sub_hc_inj = hc_inj + (sub0 * hc * 4) as u64;
                                if sub_m <= DECODE_BATCH_MAX {
                                    self.launch_quantize_q8_1(
                                        sub_mixed_f32,
                                        mixed_q8,
                                        sub_m,
                                        d,
                                        &self.stream_compute,
                                    )?;
                                }
                                self.run_qsa_prefill(
                                    il,
                                    &pre_qsa,
                                    slot_id,
                                    start_pos + sub0,
                                    sub_mixed_f32,
                                    mixed_q8,
                                    mixer_tmp,
                                    sub_m,
                                    prof_opt.as_mut(),
                                )?;
                                self.launch_hc_combine_inplace(
                                    sub_res_hc,
                                    mixer_tmp,
                                    sub_hc_inj,
                                    sub_m,
                                    &self.stream_compute,
                                )?;
                                sub0 += sub_m;
                            }
                        }

                        let thcf = if prof_opt.is_some() {
                            self.stream_compute.synchronize()?;
                            Some(Instant::now())
                        } else {
                            None
                        };
                        // SAFETY: block_out is mapped for >= chunk_len * d * 4 bytes.
                        unsafe {
                            self.stream_compute
                                .memset_d8_raw_async(block_out, 0, block_out_bytes)?;
                        }
                        {
                            let mut arena = F16Arena::new((wf16_base, wf16_bytes), (0, 0));
                            let (mut pre_fdi0, mut pre_fdi1, need_fdi1) =
                                match &self.layers[il].hc_ffn_di {
                                    HcDownInjectDev::Fused { down_inject } => (
                                        self.pre_dequant_weight(
                                            down_inject,
                                            &mut arena,
                                            &self.stream_compute,
                                        )?,
                                        None,
                                        false,
                                    ),
                                    HcDownInjectDev::Split { down, inject } => (
                                        self.pre_dequant_weight(
                                            down,
                                            &mut arena,
                                            &self.stream_compute,
                                        )?,
                                        self.pre_dequant_weight(
                                            inject,
                                            &mut arena,
                                            &self.stream_compute,
                                        )?,
                                        true,
                                    ),
                                };
                            let mut pre_fup = self.pre_dequant_weight(
                                &self.layers[il].hc_ffn_up,
                                &mut arena,
                                &self.stream_compute,
                            )?;
                            let mut pre_router = self.pre_dequant_weight(
                                &self.layers[il].ffn_gate_inp,
                                &mut arena,
                                &self.stream_compute,
                            )?;
                            let mut pre_sh_g = self.pre_dequant_weight(
                                &self.layers[il].ffn_gate_shexp,
                                &mut arena,
                                &self.stream_compute,
                            )?;
                            let mut pre_sh_u = self.pre_dequant_weight(
                                &self.layers[il].ffn_up_shexp,
                                &mut arena,
                                &self.stream_compute,
                            )?;
                            let mut pre_sh_d = self.pre_dequant_weight(
                                &self.layers[il].ffn_down_shexp,
                                &mut arena,
                                &self.stream_compute,
                            )?;
                            let stage3_all_fit = pre_fdi0.is_some()
                                && (!need_fdi1 || pre_fdi1.is_some())
                                && pre_fup.is_some()
                                && pre_router.is_some()
                                && pre_sh_g.is_some()
                                && pre_sh_u.is_some()
                                && pre_sh_d.is_some();
                            if !stage3_all_fit {
                                pre_fdi0 = None;
                                pre_fdi1 = None;
                                pre_fup = None;
                                pre_router = None;
                                pre_sh_g = None;
                                pre_sh_u = None;
                                pre_sh_d = None;
                            }
                            let mut sub0 = 0usize;
                            while sub0 < chunk_len {
                                let sub_m = (chunk_len - sub0).min(PREFILL_SUBCHUNK);
                                let sub_res_hc = res_hc + (sub0 * hc_dim * 4) as u64;
                                let sub_mixed_f32 = mixed_f32 + (sub0 * d * 4) as u64;
                                let sub_hc_inj = hc_inj + (sub0 * hc * 4) as u64;
                                let sub_block_out = block_out + (sub0 * d * 4) as u64;
                                let sub_topk_ids = topk_ids_base + (sub0 * k_top * 4) as u64;
                                let sub_topk_wts = topk_wts_base + (sub0 * k_top * 4) as u64;
                                let need_ffn_q8 = hc_di_needs_q8(&self.layers[il].hc_ffn_di)
                                    && (sub_m <= DECODE_BATCH_MAX
                                        || hc_di_exceeds_wf16(&self.layers[il].hc_ffn_di));
                                let ffn_mix_q8 = if sub_m > DECODE_BATCH_MAX
                                    && ty_uses_f32_act(self.layers[il].ffn_gate_inp_shexp.ty)
                                {
                                    0u64
                                } else {
                                    mixed_q8
                                };
                                self.launch_hc_grouped_rmsnorm(
                                    sub_res_hc,
                                    self.layers[il].hc_ffn_norm.as_device_ptr(),
                                    xn_f32,
                                    if need_ffn_q8 { xn_q8 } else { 0u64 },
                                    sub_m,
                                    &self.stream_compute,
                                )?;
                                self.launch_hc_mix_after_norm_predeq(
                                    &self.layers[il].hc_ffn_di,
                                    &self.layers[il].hc_ffn_up,
                                    pre_fdi0,
                                    pre_fdi1,
                                    pre_fup,
                                    xn_f32,
                                    xn_q8,
                                    sub_mixed_f32,
                                    ffn_mix_q8,
                                    sub_hc_inj,
                                    sub_m,
                                    true,
                                    &self.stream_compute,
                                )?;
                                self.launch_moe_route_to_predeq(
                                    &self.layers[il],
                                    sub_mixed_f32,
                                    mixed_q8,
                                    sub_topk_ids,
                                    sub_topk_wts,
                                    sub_m,
                                    true,
                                    pre_router,
                                    &self.stream_compute,
                                )?;
                                self.launch_shexp_predeq(
                                    &self.layers[il],
                                    sub_mixed_f32,
                                    mixed_q8,
                                    sub_m,
                                    true,
                                    pre_sh_g,
                                    pre_sh_u,
                                    pre_sh_d,
                                    sub_m > DECODE_BATCH_MAX,
                                    &self.stream_compute,
                                )?;
                                {
                                    let mut dst = sub_block_out;
                                    let mut sh = self.scratch.shexp_out.as_device_ptr();
                                    let mut sc = self.scratch.shexp_gate_sc.as_device_ptr();
                                    let mut mi = sub_m as i32;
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
                                            (((sub_m * d + 255) / 256) as u32, 1, 1),
                                            (256, 1, 1),
                                            0,
                                            &self.stream_compute,
                                            &mut p,
                                        )?;
                                    }
                                }
                                sub0 += sub_m;
                            }
                            if let (Some(p), Some(t)) = (prof_opt.as_mut(), thcf) {
                                self.stream_compute.synchronize()?;
                                p.hc_ffn_shexp_us += t.elapsed().as_micros() as u64;
                            }
                        }
                    } else {
                        // SAFETY: block_out is mapped for >= chunk_len * d * 4 bytes.
                        unsafe {
                            self.stream_compute
                                .memset_d8_raw_async(block_out, 0, block_out_bytes)?;
                        }
                        let mut ple_sub_idx = 0usize;
                        let mut sub0 = 0usize;
                        let empty_gdn = GdnPredeq::default();
                        let empty_qsa = QsaPredeq::default();
                        while sub0 < chunk_len {
                            let sub_m = (chunk_len - sub0).min(PREFILL_SUBCHUNK);
                            let sub_res_hc = res_hc + (sub0 * hc_dim * 4) as u64;
                            let sub_mixed_f32 = mixed_f32 + (sub0 * d * 4) as u64;
                            let sub_hc_inj = hc_inj + (sub0 * hc * 4) as u64;
                            let sub_block_out = block_out + (sub0 * d * 4) as u64;
                            let sub_topk_ids = topk_ids_base + (sub0 * k_top * 4) as u64;
                            let sub_topk_wts = topk_wts_base + (sub0 * k_top * 4) as u64;

                            if has_ple_host {
                                if let Some(ple) = &self.layers[il].ple {
                                    self.upload_ple_subchunk(sub0, sub_m, ple_sub_idx > 0)?;
                                    self.run_ple_layer(
                                        ple,
                                        &[slot_id],
                                        true,
                                        sub_res_hc,
                                        sub_m,
                                        true,
                                        &self.stream_compute,
                                    )?;
                                    self.ev_compute_done.record(&self.stream_compute)?;
                                    ple_sub_idx += 1;
                                }
                            }

                            let need_attn_q8 = hc_di_needs_q8(&self.layers[il].hc_attn_di)
                                && (sub_m <= DECODE_BATCH_MAX
                                    || hc_di_exceeds_wf16(&self.layers[il].hc_attn_di));
                            let need_ffn_q8 = hc_di_needs_q8(&self.layers[il].hc_ffn_di)
                                && (sub_m <= DECODE_BATCH_MAX
                                    || hc_di_exceeds_wf16(&self.layers[il].hc_ffn_di));
                            let attn_mix_q8 = if sub_m > DECODE_BATCH_MAX {
                                0u64
                            } else {
                                mixed_q8
                            };
                            self.launch_hc_grouped_rmsnorm(
                                sub_res_hc,
                                self.layers[il].hc_attn_norm.as_device_ptr(),
                                xn_f32,
                                if need_attn_q8 { xn_q8 } else { 0u64 },
                                sub_m,
                                &self.stream_compute,
                            )?;
                            self.launch_hc_mix_after_norm(
                                &self.layers[il].hc_attn_di,
                                &self.layers[il].hc_attn_up,
                                xn_f32,
                                xn_q8,
                                sub_mixed_f32,
                                attn_mix_q8,
                                sub_hc_inj,
                                sub_m,
                                true,
                                &self.stream_compute,
                            )?;

                            if matches!(self.layers[il].mixer, MixerLayerDev::Gdn(_)) {
                                if let MixerLayerDev::Gdn(gdn) = &self.layers[il].mixer {
                                    self.run_gdn_prefill_wy(
                                        gdn,
                                        &empty_gdn,
                                        slot_id,
                                        sub_mixed_f32,
                                        mixed_q8,
                                        mixer_tmp,
                                        sub_m,
                                        prof_opt.as_mut(),
                                        &self.stream_compute,
                                    )?;
                                }
                            } else {
                                self.run_qsa_prefill(
                                    il,
                                    &empty_qsa,
                                    slot_id,
                                    start_pos + sub0,
                                    sub_mixed_f32,
                                    mixed_q8,
                                    mixer_tmp,
                                    sub_m,
                                    prof_opt.as_mut(),
                                )?;
                            }

                            self.launch_hc_combine_grouped_rmsnorm(
                                sub_res_hc,
                                mixer_tmp,
                                sub_hc_inj,
                                self.layers[il].hc_ffn_norm.as_device_ptr(),
                                xn_f32,
                                if need_ffn_q8 { xn_q8 } else { 0u64 },
                                sub_m,
                                &self.stream_compute,
                            )?;
                            self.launch_hc_mix_after_norm(
                                &self.layers[il].hc_ffn_di,
                                &self.layers[il].hc_ffn_up,
                                xn_f32,
                                xn_q8,
                                sub_mixed_f32,
                                mixed_q8,
                                sub_hc_inj,
                                sub_m,
                                true,
                                &self.stream_compute,
                            )?;

                            self.launch_moe_route_to(
                                &self.layers[il],
                                sub_mixed_f32,
                                mixed_q8,
                                sub_topk_ids,
                                sub_topk_wts,
                                sub_m,
                                true,
                                &self.stream_compute,
                            )?;
                            self.launch_shexp(
                                &self.layers[il],
                                sub_mixed_f32,
                                mixed_q8,
                                sub_m,
                                true,
                                &self.stream_compute,
                            )?;
                            {
                                let mut dst = sub_block_out;
                                let mut sh = self.scratch.shexp_out.as_device_ptr();
                                let mut sc = self.scratch.shexp_gate_sc.as_device_ptr();
                                let mut mi = sub_m as i32;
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
                                        (((sub_m * d + 255) / 256) as u32, 1, 1),
                                        (256, 1, 1),
                                        0,
                                        &self.stream_compute,
                                        &mut p,
                                    )?;
                                }
                            }

                            sub0 += sub_m;
                        }
                    }

                    let x_q8_opt = if chunk_len <= PREFILL_SUBCHUNK {
                        Some(mixed_q8)
                    } else {
                        None
                    };
                    self.run_moe_prefill_layer(
                        il,
                        mixed_f32,
                        x_q8_opt,
                        block_out,
                        chunk_len,
                        is_macro_vmm,
                        prof_opt.as_mut(),
                    )?;

                    self.launch_hc_combine_inplace(
                        res_hc,
                        block_out,
                        hc_inj,
                        chunk_len,
                        &self.stream_compute,
                    )?;
                    if self.dflash2.is_some() {
                        if let Some(ts) = self.dflash2_tap_layers.iter().position(|&l| l == il) {
                            let tdf = if prof_opt.is_some() {
                                self.stream_compute.synchronize()?;
                                Some(Instant::now())
                            } else {
                                None
                            };
                            self.dflash2_accum_prefill_tap(ts, res_hc, chunk_len)?;
                            if let (Some(p), Some(t)) = (prof_opt.as_mut(), tdf) {
                                self.stream_compute.synchronize()?;
                                p.dflash2_tap_us += t.elapsed().as_micros() as u64;
                            }
                        }
                    } else if is_last && !hold_macro_vmm {
                        let last_off = ((chunk_len - 1) * hc_dim * 4) as u64;
                        self.launch_hc_mean_tap_if_needed(
                            il,
                            res_hc + last_off,
                            1,
                            &self.stream_compute,
                        )?;
                    }
                }

                if self.dflash2.is_some() {
                    let tdf = if prof_opt.is_some() {
                        self.stream_compute.synchronize()?;
                        Some(Instant::now())
                    } else {
                        None
                    };
                    self.dflash2_ingest_prefill_fc_accum(slot_id, start_pos, chunk)?;
                    if let (Some(p), Some(t)) = (prof_opt.as_mut(), tdf) {
                        self.stream_compute.synchronize()?;
                        p.dflash2_tap_us += t.elapsed().as_micros() as u64;
                    }
                }

                if is_last && !hold_macro_vmm {
                    let last_off = ((chunk_len - 1) * hc_dim * 4) as u64;
                    if let Some(mtp_head) = &self.mtp_head {
                        mtp_head.h_flat_buf.copy_from_dev_async(
                            0,
                            res_hc + last_off,
                            hc_dim * 4,
                            &self.stream_compute,
                        )?;
                    }
                    last_logits = self.compute_final_logits(res_hc + last_off, 1)?;
                } else {
                    self.stream_compute.synchronize()?;
                }

                self.slots[slot_id].seq_len += chunk_len;
                self.slots[slot_id].token_history.extend_from_slice(chunk);
                self.stats.prefill_tokens += chunk_len as u64;
                self.scratch.prefill_hist_tokens += chunk_len;
                off += chunk_len;
            }
            Ok(())
        })();

        if all_res.is_err() {
            self.scratch.prefill_hist_tokens = 0;
            let _ = self.release_held_prefill_macro_vmm();
            all_res?;
        } else if !hold_macro_vmm {
            let twu = if prof_opt.is_some() {
                Some(Instant::now())
            } else {
                None
            };
            self.release_held_prefill_macro_vmm()?;
            let hist_tokens = core::mem::take(&mut self.scratch.prefill_hist_tokens);
            if hist_tokens > 0 && !self.vcache.full_resident {
                let r4_store = self.cpu_moe.r4_store();
                let k_ref = &self.k;
                let d_dim = self.cfg.n_embd;
                let ff_dim = self.cfg.n_ff_exp;
                let promoted = self.vcache.promote_recorded_prefill_hot_experts(
                    hist_tokens,
                    &self.cpu_moe.layers,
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
                if promoted > 0 {
                    self.cpu_moe
                        .sync_warm_residency(|il, eid| self.vcache.peek(il, eid).is_some());
                }
            }
            if let (Some(p), Some(t)) = (prof_opt.as_mut(), twu) {
                p.vcache_warmup_us += t.elapsed().as_micros() as u64;
            }
        }

        let _ = Q8_1_BLOCK_BYTES;
        let elapsed_us = t0.elapsed().as_micros() as u64;
        self.stats.trunk_us += elapsed_us;
        if let Some(mut p) = prof_opt {
            p.total_us = elapsed_us;
            eprintln!(
                "[TI_PREFILL_PROF] tokens={} hold={} embed_ms={:.2} ple_ms={:.2} hc_attn_ms={:.2} gdn_proj_ms={:.2} gdn_wy_ms={:.2} qsa_proj_ms={:.2} qsa_idx_ms={:.2} qsa_attn_ms={:.2} hc_ffn_shexp_ms={:.2} moe_route_host_ms={:.2} moe_hot_gpu_ms={:.2} moe_pcie_stage_wait_ms={:.2} moe_pcie_gpu_ms={:.2} dflash2_tap_ms={:.2} vcache_warmup_ms={:.2} total_ms={:.2}",
                tokens.len(),
                hold_macro_vmm,
                p.embed_us as f64 / 1000.0,
                p.ple_us as f64 / 1000.0,
                p.hc_attn_us as f64 / 1000.0,
                p.gdn_proj_us as f64 / 1000.0,
                p.gdn_wy_us as f64 / 1000.0,
                p.qsa_proj_us as f64 / 1000.0,
                p.qsa_idx_us as f64 / 1000.0,
                p.qsa_attn_us as f64 / 1000.0,
                p.hc_ffn_shexp_us as f64 / 1000.0,
                p.moe_route_host_us as f64 / 1000.0,
                p.moe_hot_gpu_us as f64 / 1000.0,
                p.moe_pcie_stage_wait_us as f64 / 1000.0,
                p.moe_pcie_gpu_us as f64 / 1000.0,
                p.dflash2_tap_us as f64 / 1000.0,
                p.vcache_warmup_us as f64 / 1000.0,
                p.total_us as f64 / 1000.0,
            );
        }
        Ok(last_logits)
    }
}
