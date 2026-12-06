use std::ffi::c_void;

use ti_cuda::cublas::{CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_16F, CUDA_R_32F};
use ti_cuda::{CudaContext, CudaStream};
use ti_format::gguf::GgmlType;

use crate::dflash2::{
    dflash2_build_context_f64, dflash2_build_context_with_mode, dflash2_forward_f64,
    dflash2_forward_with_mode, encode_df2p_pack, quant_q4_0_matrix, quant_q8_0_matrix,
    Dflash2Config, Dflash2DraftVocab, Dflash2Dtype, Dflash2OracleMode, Dflash2Pack,
    Dflash2RingLog,
};
use crate::mtp::argmax_and_top1_prob;
use crate::quants::{dequantize_row_f32_any, f16_to_f32, f32_to_f16, QK8_1};
use crate::runtime::dflash2_gpu::{
    dflash2_cb_dtype_code, launch_dflash2_draft_graph_body, launch_dflash2_fc_part,
    launch_dflash2_ingest_h_ctx, launch_dflash2_linear, launch_dflash2_rmsnorm_q8_1,
    Dflash2GpuState, Dflash2StepParams,
};
use crate::runtime::{
    ty_to_embed_code, BatchSegDesc, BatchStepDesc, CompactLogitsWire, DevWeight, Kernels,
    MoeGroupDesc, MoeTopKDesc, Qwen4Runtime, ARGMAX_PARTS, Q8_1_BLOCK_BYTES,
    QSA_PROMPT_ATTN_SMEM_BYTES, QSA_TOPK_SAMPLE_BATCH_SMEM_BYTES,
    QSA_TOPK_SAMPLE_STEP_SMEM_BYTES,
};
use crate::state::{GdnCommitLayerDesc, PleCommitLayerDesc, QsaCommitLayerDesc};
use crate::tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID,
};

#[derive(Clone, Debug, Default)]
pub struct Qwen4Stats {
    pub decode_tokens: u64,
    pub prefill_tokens: u64,
    pub ple_us: u64,
    pub gdn_us: u64,
    pub qsa_us: u64,
    pub moe_gpu_us: u64,
    pub moe_cpu_us: u64,
    pub pcie_dma_us: u64,
    pub trunk_us: u64,
    pub mtp_us: u64,
    pub mtp_drafted: u64,
    pub graph_launches: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Qwen4PhaseTelemetry {
    pub decode_tokens: u64,
    pub prefill_tokens: u64,
    pub ple_us: u64,
    pub gdn_us: u64,
    pub qsa_us: u64,
    pub moe_gpu_us: u64,
    pub moe_cpu_us: u64,
    pub pcie_dma_us: u64,
    pub trunk_us: u64,
    pub mtp_us: u64,
    pub mtp_drafted: u64,
    pub graph_launches: u64,
    pub vcache_full_resident: bool,
    pub vcache_resident_experts: usize,
    pub vcache_total_slots: usize,
    pub vcache_hits: u64,
    pub vcache_misses: u64,
    pub vcache_swaps: u64,
    pub vram_bytes: usize,
    pub checkpoint_count: usize,
    pub checkpoint_bytes: usize,
}

impl Qwen4PhaseTelemetry {
    pub fn from_runtime(rt: &Qwen4Runtime) -> Self {
        Self {
            decode_tokens: rt.stats.decode_tokens,
            prefill_tokens: rt.stats.prefill_tokens,
            ple_us: rt.stats.ple_us,
            gdn_us: rt.stats.gdn_us,
            qsa_us: rt.stats.qsa_us,
            moe_gpu_us: rt.stats.moe_gpu_us,
            moe_cpu_us: rt.stats.moe_cpu_us,
            pcie_dma_us: rt.stats.pcie_dma_us,
            trunk_us: rt.stats.trunk_us,
            mtp_us: rt.stats.mtp_us,
            mtp_drafted: rt.stats.mtp_drafted,
            graph_launches: rt.stats.graph_launches,
            vcache_full_resident: rt.vcache.full_resident,
            vcache_resident_experts: rt.vcache.resident_experts,
            vcache_total_slots: rt.vcache.total_slots,
            vcache_hits: rt.vcache.hits,
            vcache_misses: rt.vcache.misses,
            vcache_swaps: rt.vcache.swaps,
            vram_bytes: rt.vram_bytes(),
            checkpoint_count: rt.checkpoints.len(),
            checkpoint_bytes: rt.checkpoints.total_bytes(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct KernelParityReport {
    pub checked_quants: usize,
    pub max_gemv_rel_err: f32,
    pub max_soa16_rel_err: f32,
    pub max_gdn_wy_err: f32,
}

fn fill_pseudo_random_bytes(seed: u64, buf: &mut [u8]) {
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    for b in buf.iter_mut() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *b = (s & 0xff) as u8;
    }
}

fn sanitize_fp16_scales(ty: GgmlType, raw: &mut [u8], k_cols: usize) {
    let row_bytes = ty.nbytes(k_cols).unwrap();
    let mut seq = 1usize;
    let mut next_f16 = || -> [u8; 2] {
        let sign = if (seq & 3) == 0 { -1.0f32 } else { 1.0f32 };
        let val = sign * (0.0625f32 + 0.03125f32 * ((seq * 7) % 13) as f32);
        seq += 1;
        f32_to_f16(val).to_le_bytes()
    };
    for row in raw.chunks_exact_mut(row_bytes) {
        match ty {
            GgmlType::Q2_0 => {
                for blk in row.chunks_exact_mut(18) {
                    blk[0..2].copy_from_slice(&next_f16());
                }
            }
            GgmlType::IQ4_NL => {
                for blk in row.chunks_exact_mut(18) {
                    blk[0..2].copy_from_slice(&next_f16());
                }
            }
            GgmlType::Q8_0 => {
                for blk in row.chunks_exact_mut(34) {
                    blk[0..2].copy_from_slice(&next_f16());
                }
            }
            GgmlType::Q4_K | GgmlType::Q5_K => {
                let sz = if ty == GgmlType::Q4_K { 144 } else { 176 };
                for blk in row.chunks_exact_mut(sz) {
                    blk[0..2].copy_from_slice(&next_f16());
                    blk[2..4].copy_from_slice(&next_f16());
                }
            }
            GgmlType::Q6_K => {
                for blk in row.chunks_exact_mut(210) {
                    blk[208..210].copy_from_slice(&next_f16());
                }
            }
            GgmlType::IQ4_XS => {
                for blk in row.chunks_exact_mut(136) {
                    blk[0..2].copy_from_slice(&next_f16());
                }
            }
            GgmlType::IQ3_S => {
                for blk in row.chunks_exact_mut(110) {
                    blk[0..2].copy_from_slice(&next_f16());
                }
            }
            GgmlType::IQ3_XXS => {
                for blk in row.chunks_exact_mut(98) {
                    blk[0..2].copy_from_slice(&next_f16());
                }
            }
            GgmlType::IQ2_S => {
                for blk in row.chunks_exact_mut(82) {
                    blk[0..2].copy_from_slice(&next_f16());
                }
            }
            GgmlType::IQ2_XS => {
                for blk in row.chunks_exact_mut(74) {
                    blk[0..2].copy_from_slice(&next_f16());
                }
            }
            GgmlType::IQ2_XXS => {
                for blk in row.chunks_exact_mut(66) {
                    blk[0..2].copy_from_slice(&next_f16());
                }
            }
            GgmlType::IQ1_M => {
                for blk in row.chunks_exact_mut(56) {
                    let bits = u16::from_le_bytes(next_f16());
                    for s in 0..4 {
                        let o = 48 + s * 2;
                        let cur = u16::from_le_bytes([blk[o], blk[o + 1]]) & 0x0fff;
                        let hi = ((bits >> (s * 4)) & 0x0f) << 12;
                        blk[o..o + 2].copy_from_slice(&(cur | hi).to_le_bytes());
                    }
                }
            }
            _ => {}
        }
    }
}

pub fn verify_qwen4_sm75_kernels(device_id: i32) -> Result<KernelParityReport, String> {
    let ctx = CudaContext::new(device_id)?;
    let ptx = crate::ptx::load_or_compile_qwen4_ptx()?;
    let module = ctx.load_ptx(&ptx)?;
    let k = Kernels::load(&module)?;
    let cublas = ti_cuda::CublasHandle::new()?;
    let stream = ctx.new_stream()?;

    let d_iq3s = ctx.alloc_bytes(core::mem::size_of_val(&IQ3S_GRID))?;
    d_iq3s.upload_async(&IQ3S_GRID, &stream)?;
    let d_iq3xxs = ctx.alloc_bytes(core::mem::size_of_val(&IQ3XXS_GRID))?;
    d_iq3xxs.upload_async(&IQ3XXS_GRID, &stream)?;
    let d_iq2s = ctx.alloc_bytes(core::mem::size_of_val(&IQ2S_GRID))?;
    d_iq2s.upload_async(&IQ2S_GRID, &stream)?;
    let d_iq2xs = ctx.alloc_bytes(core::mem::size_of_val(&IQ2XS_GRID))?;
    d_iq2xs.upload_async(&IQ2XS_GRID, &stream)?;
    let d_iq2xxs = ctx.alloc_bytes(core::mem::size_of_val(&IQ2XXS_GRID))?;
    d_iq2xxs.upload_async(&IQ2XXS_GRID, &stream)?;
    let d_iq1s = ctx.alloc_bytes(core::mem::size_of_val(&IQ1S_GRID))?;
    d_iq1s.upload_async(&IQ1S_GRID, &stream)?;

    let n_rows = 32usize;
    let k_cols = 256usize;
    let mut x_host = vec![0.0f32; k_cols];
    for (i, v) in x_host.iter_mut().enumerate() {
        *v = (((i * 37 + 11) % 97) as f32 - 48.0) * 0.025;
    }
    let d_x = ctx.alloc_bytes(k_cols * 4)?;
    d_x.upload_async(&x_host, &stream)?;
    let d_xq8 = ctx.alloc_bytes((k_cols / QK8_1) * Q8_1_BLOCK_BYTES)?;
    {
        let mut xp = d_x.as_device_ptr();
        let mut qp = d_xq8.as_device_ptr();
        let mut r = 1i32;
        let mut ki = k_cols as i32;
        let mut p = [
            &mut xp as *mut u64 as *mut c_void,
            &mut qp as *mut u64 as *mut c_void,
            &mut r as *mut i32 as *mut c_void,
            &mut ki as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_quantize_q8_1 ABI.
        unsafe { k.quantize_q8_1.launch((2, 1, 1), (128, 1, 1), 0, &stream, &mut p)? };
    }
    let d_y = ctx.alloc_bytes(n_rows * 4)?;

    let mut report = KernelParityReport::default();
    let test_tys = [
        GgmlType::Q8_0,
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::IQ4_NL,
        GgmlType::Q2_0,
        GgmlType::IQ4_XS,
        GgmlType::IQ3_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ2_S,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_XXS,
        GgmlType::IQ1_M,
    ];
    for (ti, &ty) in test_tys.iter().enumerate() {
        let rb = ty.nbytes(k_cols).map_err(|e| e.to_string())?;
        let mut raw = vec![0u8; n_rows * rb];
        fill_pseudo_random_bytes(0x1000 + ti as u64, &mut raw);
        sanitize_fp16_scales(ty, &mut raw, k_cols);

        let mut ref_y = vec![0.0f32; n_rows];
        let mut row_f32 = vec![0.0f32; k_cols];
        for r in 0..n_rows {
            dequantize_row_f32_any(ty, &raw[r * rb..(r + 1) * rb], &mut row_f32);
            let mut acc = 0.0f64;
            for c in 0..k_cols {
                acc += (row_f32[c] as f64) * (x_host[c] as f64);
            }
            ref_y[r] = acc as f32;
        }

        let d_w = ctx.alloc_bytes(raw.len())?;
        d_w.upload_async(&raw, &stream)?;
        let mut wp = d_w.as_device_ptr();
        let mut xp = d_xq8.as_device_ptr();
        let mut yp = d_y.as_device_ptr();
        let mut mi = 1i32;
        let mut ni = n_rows as i32;
        let mut ki = k_cols as i32;

        match ty {
            GgmlType::Q8_0
            | GgmlType::Q4_K
            | GgmlType::Q5_K
            | GgmlType::Q6_K
            | GgmlType::IQ4_NL
            | GgmlType::Q2_0
            | GgmlType::IQ4_XS => {
                let func = match ty {
                    GgmlType::Q8_0 => &k.gemv_q8_0,
                    GgmlType::Q4_K => &k.gemv_q4_k,
                    GgmlType::Q5_K => &k.gemv_q5_k,
                    GgmlType::Q6_K => &k.gemv_q6_k,
                    GgmlType::IQ4_NL => &k.gemv_iq4_nl,
                    GgmlType::Q2_0 => &k.gemv_q2_0,
                    GgmlType::IQ4_XS => &k.gemv_iq4_xs,
                    _ => unreachable!(),
                };
                let mut p = [
                    &mut wp as *mut u64 as *mut c_void,
                    &mut xp as *mut u64 as *mut c_void,
                    &mut yp as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_gemv_*_q8_1 ABI (8 warps = 8 rows/CTA).
                unsafe {
                    func.launch(
                        (((n_rows + 7) / 8) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &stream,
                        &mut p,
                    )?;
                }
            }
            _ => {
                let (func, gp_val, bx, rpc) = match ty {
                    GgmlType::IQ3_S => (&k.gemv_iq3_s, d_iq3s.as_device_ptr(), 256u32, 8usize),
                    GgmlType::IQ3_XXS => (&k.gemv_iq3_xxs, d_iq3xxs.as_device_ptr(), 256u32, 8usize),
                    GgmlType::IQ2_S => (&k.gemv_iq2_s, d_iq2s.as_device_ptr(), 256u32, 8usize),
                    GgmlType::IQ2_XS => (&k.gemv_iq2_xs, d_iq2xs.as_device_ptr(), 256u32, 8usize),
                    GgmlType::IQ2_XXS => (&k.gemv_iq2_xxs, d_iq2xxs.as_device_ptr(), 256u32, 8usize),
                    GgmlType::IQ1_M => (&k.gemv_iq1_m, d_iq1s.as_device_ptr(), 512u32, 16usize),
                    _ => unreachable!(),
                };
                let mut gp = gp_val;
                let mut p = [
                    &mut wp as *mut u64 as *mut c_void,
                    &mut xp as *mut u64 as *mut c_void,
                    &mut yp as *mut u64 as *mut c_void,
                    &mut gp as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_gemv_iq*_q8_1(W, X, Y, grid, M, N, K) ABI.
                unsafe {
                    func.launch(
                        (((n_rows + rpc - 1) / rpc) as u32, 1, 1),
                        (bx, 1, 1),
                        0,
                        &stream,
                        &mut p,
                    )?;
                }
            }
        }

        let mut gpu_y = vec![0.0f32; n_rows];
        d_y.download_async(&mut gpu_y, &stream)?;
        stream.synchronize()?;

        let mut err_num = 0.0f64;
        let mut err_den = 1e-6f64;
        for r in 0..n_rows {
            let diff = (gpu_y[r] - ref_y[r]) as f64;
            err_num += diff * diff;
            err_den += (ref_y[r] as f64) * (ref_y[r] as f64);
        }
        let rel = (err_num / err_den).sqrt() as f32;
        if rel > report.max_gemv_rel_err {
            report.max_gemv_rel_err = rel;
        }
        if rel > 0.03 {
            return Err(format!("GEMV parity failed for {ty:?}: rel_err={rel:.5}"));
        }

        let d_dq = ctx.alloc_bytes(n_rows * k_cols * 2)?;
        let mut dqp = d_dq.as_device_ptr();
        match ty {
            GgmlType::Q8_0 | GgmlType::IQ4_NL => {
                let func = if ty == GgmlType::Q8_0 {
                    &k.dequant_q8_0_f16
                } else {
                    &k.dequant_iq4_nl_f16
                };
                let blks = n_rows * (k_cols / 32);
                let mut p = [
                    &mut wp as *mut u64 as *mut c_void,
                    &mut dqp as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_dequant_{q8_0,iq4_nl}_f16 ABI.
                unsafe {
                    func.launch((((blks + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, &stream, &mut p)?;
                }
            }
            GgmlType::Q2_0 => {
                let blks = n_rows * (k_cols / 64);
                let mut p = [
                    &mut wp as *mut u64 as *mut c_void,
                    &mut dqp as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_dequant_q2_0_f16 ABI.
                unsafe {
                    k.dequant_q2_0_f16.launch(
                        (((blks + 7) / 8) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &stream,
                        &mut p,
                    )?;
                }
            }
            GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::IQ4_XS => {
                let func = match ty {
                    GgmlType::Q4_K => &k.dequant_q4_k_f16,
                    GgmlType::Q5_K => &k.dequant_q5_k_f16,
                    GgmlType::Q6_K => &k.dequant_q6_k_f16,
                    GgmlType::IQ4_XS => &k.dequant_iq4_xs_f16,
                    _ => unreachable!(),
                };
                let blks = n_rows * (k_cols / 256);
                let mut p = [
                    &mut wp as *mut u64 as *mut c_void,
                    &mut dqp as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_dequant_*_f16 ABI.
                unsafe {
                    func.launch((((blks + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, &stream, &mut p)?;
                }
            }
            _ => {
                let (func, gp_val, bx, warps) = match ty {
                    GgmlType::IQ3_S => (&k.dequant_iq3_s_f16, d_iq3s.as_device_ptr(), 256u32, 8usize),
                    GgmlType::IQ3_XXS => (&k.dequant_iq3_xxs_f16, d_iq3xxs.as_device_ptr(), 256u32, 8usize),
                    GgmlType::IQ2_S => (&k.dequant_iq2_s_f16, d_iq2s.as_device_ptr(), 256u32, 8usize),
                    GgmlType::IQ2_XS => (&k.dequant_iq2_xs_f16, d_iq2xs.as_device_ptr(), 256u32, 8usize),
                    GgmlType::IQ2_XXS => (&k.dequant_iq2_xxs_f16, d_iq2xxs.as_device_ptr(), 256u32, 8usize),
                    GgmlType::IQ1_M => (&k.dequant_iq1_m_f16, d_iq1s.as_device_ptr(), 512u32, 16usize),
                    _ => unreachable!(),
                };
                let mut gp = gp_val;
                let blks = n_rows * (k_cols / 256);
                let mut p = [
                    &mut wp as *mut u64 as *mut c_void,
                    &mut dqp as *mut u64 as *mut c_void,
                    &mut gp as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_dequant_iq*_f16 ABI.
                unsafe {
                    func.launch(
                        (((blks + warps - 1) / warps) as u32, 1, 1),
                        (bx, 1, 1),
                        0,
                        &stream,
                        &mut p,
                    )?;
                }
            }
        }
        let mut dq_f16 = vec![0u16; n_rows * k_cols];
        d_dq.download_async(&mut dq_f16, &stream)?;
        stream.synchronize()?;
        let mut max_dq_rel = 0.0f32;
        for r in 0..n_rows {
            dequantize_row_f32_any(ty, &raw[r * rb..(r + 1) * rb], &mut row_f32);
            for c in 0..k_cols {
                let g = f16_to_f32(dq_f16[r * k_cols + c]);
                let ref_v = f16_to_f32(f32_to_f16(row_f32[c]));
                let denom = ref_v.abs().max(1.0f32);
                let rel_e = (g - ref_v).abs() / denom;
                if rel_e > max_dq_rel {
                    max_dq_rel = rel_e;
                }
            }
        }
        if max_dq_rel > 5e-3 {
            return Err(format!("dequant_f16 parity failed for {ty:?}: max_rel_err={max_dq_rel:.5}"));
        }

        if let Some(code) = ty_to_embed_code(ty) {
            let tok_ids = [0i32, 7, 19, 31];
            let d_ids = ctx.alloc_bytes(tok_ids.len() * 4)?;
            d_ids.upload_async(&tok_ids, &stream)?;
            let d_emb = ctx.alloc_bytes(tok_ids.len() * k_cols * 4)?;
            let mut ep_w = wp;
            let mut ep_i = d_ids.as_device_ptr();
            let mut ep_o = d_emb.as_device_ptr();
            let mut em = tok_ids.len() as i32;
            let mut ed = k_cols as i32;
            let mut ec = code;
            let mut p = [
                &mut ep_w as *mut u64 as *mut c_void,
                &mut ep_i as *mut u64 as *mut c_void,
                &mut ep_o as *mut u64 as *mut c_void,
                &mut em as *mut i32 as *mut c_void,
                &mut ed as *mut i32 as *mut c_void,
                &mut ec as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_embed_gather_rows_f32 ABI.
            unsafe {
                k.embed_gather_rows_f32.launch(
                    (((k_cols + 255) / 256) as u32, tok_ids.len() as u32, 1),
                    (256, 1, 1),
                    0,
                    &stream,
                    &mut p,
                )?;
            }
            let mut emb_gpu = vec![0.0f32; tok_ids.len() * k_cols];
            d_emb.download_async(&mut emb_gpu, &stream)?;
            stream.synchronize()?;
            let mut max_emb_err = 0.0f32;
            for (ti_row, &tok) in tok_ids.iter().enumerate() {
                let r = tok as usize;
                dequantize_row_f32_any(ty, &raw[r * rb..(r + 1) * rb], &mut row_f32);
                for c in 0..k_cols {
                    let diff = (emb_gpu[ti_row * k_cols + c] - row_f32[c]).abs();
                    if diff > max_emb_err {
                        max_emb_err = diff;
                    }
                }
            }
            if max_emb_err > 1e-3 {
                return Err(format!("embed_gather parity failed for {ty:?}: max_abs_err={max_emb_err:.5}"));
            }
        }
        report.checked_quants += 1;
    }

    report.max_soa16_rel_err = verify_soa16_kernels(
        &ctx,
        &k,
        &stream,
        d_iq3s.as_device_ptr(),
        d_iq3xxs.as_device_ptr(),
        d_iq2s.as_device_ptr(),
        d_iq2xs.as_device_ptr(),
        d_iq2xxs.as_device_ptr(),
        d_iq1s.as_device_ptr(),
    )?;
    report.max_gdn_wy_err = verify_gdn_wy_parity(&ctx, &k, &cublas, &stream)?;
    verify_arch_kernels(&ctx, &k, &cublas, &stream)?;
    Ok(report)
}

#[allow(clippy::too_many_arguments)]
fn verify_soa16_kernels(
    ctx: &CudaContext,
    k: &Kernels,
    stream: &CudaStream,
    g_iq3s: u64,
    g_iq3xxs: u64,
    g_iq2s: u64,
    g_iq2xs: u64,
    g_iq2xxs: u64,
    g_iq1s: u64,
) -> Result<f32, String> {
    let soa_tys = [
        GgmlType::IQ3_S,
        GgmlType::IQ4_XS,
        GgmlType::IQ4_NL,
        GgmlType::Q2_0,
        GgmlType::IQ2_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_XXS,
        GgmlType::IQ1_M,
    ];
    let mut max_rel = 0.0f32;
    for (ti, &ty) in soa_tys.iter().enumerate() {
        let d_dim = 256usize;
        let ff_dim = match ty {
            GgmlType::IQ4_NL | GgmlType::Q2_0 => 640usize,
            _ => 256usize,
        };
        let rb_gu = ty.nbytes(d_dim).map_err(|e| e.to_string())?;
        let rb_dn = ty.nbytes(ff_dim).map_err(|e| e.to_string())?;
        let mut raw_g = vec![0u8; ff_dim * rb_gu];
        let mut raw_u = vec![0u8; ff_dim * rb_gu];
        let mut raw_d = vec![0u8; d_dim * rb_dn];
        fill_pseudo_random_bytes(0x3100 + (ti as u64) * 3, &mut raw_g);
        fill_pseudo_random_bytes(0x3101 + (ti as u64) * 3, &mut raw_u);
        fill_pseudo_random_bytes(0x3102 + (ti as u64) * 3, &mut raw_d);
        sanitize_fp16_scales(ty, &mut raw_g, d_dim);
        sanitize_fp16_scales(ty, &mut raw_u, d_dim);
        sanitize_fp16_scales(ty, &mut raw_d, ff_dim);

        let d_wg = ctx.alloc_bytes(raw_g.len())?;
        let d_wu = ctx.alloc_bytes(raw_u.len())?;
        let d_wd = ctx.alloc_bytes(raw_d.len())?;
        d_wg.upload_async(&raw_g, stream)?;
        d_wu.upload_async(&raw_u, stream)?;
        d_wd.upload_async(&raw_d, stream)?;

        Qwen4Runtime::repack_soa16_matrix(k, ty, d_wg.as_device_ptr(), ff_dim, d_dim, stream)?;
        Qwen4Runtime::repack_soa16_matrix(k, ty, d_wu.as_device_ptr(), ff_dim, d_dim, stream)?;
        Qwen4Runtime::repack_soa16_matrix(k, ty, d_wd.as_device_ptr(), d_dim, ff_dim, stream)?;

        let d_dq = ctx.alloc_bytes(d_dim * ff_dim * 2)?;
        {
            let nb = match ty {
                GgmlType::IQ4_NL => ff_dim / 32,
                GgmlType::Q2_0 => ff_dim / 64,
                _ => ff_dim / 256,
            };
            let grid_x = (((d_dim / 16) * nb + 7) / 8) as u32;
            let mut wp = d_wd.as_device_ptr();
            let mut dp = d_dq.as_device_ptr();
            let mut ni = d_dim as i32;
            let mut ki = ff_dim as i32;
            match ty {
                GgmlType::IQ4_XS | GgmlType::IQ4_NL | GgmlType::Q2_0 => {
                    let func = match ty {
                        GgmlType::IQ4_XS => &k.dequant_iq4_xs_soa16_f16,
                        GgmlType::IQ4_NL => &k.dequant_iq4_nl_soa16_f16,
                        GgmlType::Q2_0 => &k.dequant_q2_0_soa16_f16,
                        _ => unreachable!(),
                    };
                    let mut p = [
                        &mut wp as *mut u64 as *mut c_void,
                        &mut dp as *mut u64 as *mut c_void,
                        &mut ni as *mut i32 as *mut c_void,
                        &mut ki as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_dequant_*_soa16_f16 ABI.
                    unsafe { func.launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut p)? };
                }
                _ => {
                    let (func, gp_val) = match ty {
                        GgmlType::IQ3_S => (&k.dequant_iq3_s_soa16_f16, g_iq3s),
                        GgmlType::IQ3_XXS => (&k.dequant_iq3_xxs_soa16_f16, g_iq3xxs),
                        GgmlType::IQ2_S => (&k.dequant_iq2_s_soa16_f16, g_iq2s),
                        GgmlType::IQ2_XS => (&k.dequant_iq2_xs_soa16_f16, g_iq2xs),
                        GgmlType::IQ2_XXS => (&k.dequant_iq2_xxs_soa16_f16, g_iq2xxs),
                        GgmlType::IQ1_M => (&k.dequant_iq1_m_soa16_f16, g_iq1s),
                        _ => unreachable!(),
                    };
                    let mut gp = gp_val;
                    let mut p = [
                        &mut wp as *mut u64 as *mut c_void,
                        &mut dp as *mut u64 as *mut c_void,
                        &mut gp as *mut u64 as *mut c_void,
                        &mut ni as *mut i32 as *mut c_void,
                        &mut ki as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_dequant_iq*_soa16_f16 ABI.
                    unsafe { func.launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut p)? };
                }
            }
        }
        let mut dq_f16 = vec![0u16; d_dim * ff_dim];
        d_dq.download_async(&mut dq_f16, stream)?;
        stream.synchronize()?;
        let mut row_tmp = vec![0.0f32; ff_dim];
        let mut max_dq_rel = 0.0f32;
        for r in 0..d_dim {
            dequantize_row_f32_any(ty, &raw_d[r * rb_dn..(r + 1) * rb_dn], &mut row_tmp);
            for c in 0..ff_dim {
                let g = f16_to_f32(dq_f16[r * ff_dim + c]);
                let ref_v = f16_to_f32(f32_to_f16(row_tmp[c]));
                let denom = ref_v.abs().max(1.0f32);
                let rel_e = (g - ref_v).abs() / denom;
                if rel_e > max_dq_rel {
                    max_dq_rel = rel_e;
                }
            }
        }
        if max_dq_rel > 5e-3 {
            return Err(format!("SoA16 dequant parity failed for {ty:?}: max_rel_err={max_dq_rel:.5}"));
        }

        let m_batch = 3usize;
        let mut x_host = vec![0.0f32; m_batch * d_dim];
        for (i, v) in x_host.iter_mut().enumerate() {
            *v = (((i * 29 + ti * 13 + 7) % 89) as f32 - 44.0) * 0.02;
        }
        let d_x = ctx.alloc_bytes(x_host.len() * 4)?;
        d_x.upload_async(&x_host, stream)?;
        let d_xq8 = ctx.alloc_bytes(m_batch * (d_dim / QK8_1) * Q8_1_BLOCK_BYTES)?;
        {
            let mut xp = d_x.as_device_ptr();
            let mut qp = d_xq8.as_device_ptr();
            let mut r = m_batch as i32;
            let mut ki = d_dim as i32;
            let mut p = [
                &mut xp as *mut u64 as *mut c_void,
                &mut qp as *mut u64 as *mut c_void,
                &mut r as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            let grid_x = ((m_batch * (d_dim / 32) + 3) / 4) as u32;
            // SAFETY: Argument types match k_quantize_q8_1 ABI.
            unsafe { k.quantize_q8_1.launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut p)? };
        }

        let wt = 0.37f32;
        let mut ref_out = vec![0.0f32; m_batch * d_dim];
        let mut row_g = vec![0.0f32; d_dim];
        let mut row_u = vec![0.0f32; d_dim];
        for t in 0..m_batch {
            let xt = &x_host[t * d_dim..(t + 1) * d_dim];
            let mut mid = vec![0.0f32; ff_dim];
            for r in 0..ff_dim {
                dequantize_row_f32_any(ty, &raw_g[r * rb_gu..(r + 1) * rb_gu], &mut row_g);
                dequantize_row_f32_any(ty, &raw_u[r * rb_gu..(r + 1) * rb_gu], &mut row_u);
                let mut g_acc = 0.0f64;
                let mut u_acc = 0.0f64;
                for c in 0..d_dim {
                    g_acc += (row_g[c] as f64) * (xt[c] as f64);
                    u_acc += (row_u[c] as f64) * (xt[c] as f64);
                }
                let gv = g_acc as f32;
                let silu = gv / (1.0f32 + (-gv).exp());
                mid[r] = silu * (u_acc as f32);
            }
            for r in 0..d_dim {
                dequantize_row_f32_any(ty, &raw_d[r * rb_dn..(r + 1) * rb_dn], &mut row_tmp);
                let mut acc = 0.0f64;
                for c in 0..ff_dim {
                    acc += (row_tmp[c] as f64) * (mid[c] as f64);
                }
                ref_out[t * d_dim + r] = (acc as f32) * wt;
            }
        }

        let mut desc = MoeTopKDesc::default();
        desc.n_hits = 1;
        desc.g_ptrs[0] = d_wg.as_device_ptr();
        desc.u_ptrs[0] = d_wu.as_device_ptr();
        desc.d_ptrs[0] = d_wd.as_device_ptr();
        desc.weights[0] = wt;
        let db = core::mem::size_of::<MoeTopKDesc>();
        let d_desc = ctx.alloc_bytes(db)?;
        // SAFETY: MoeTopKDesc is repr(C) POD matching device struct layout.
        let desc_bytes = unsafe { core::slice::from_raw_parts(&desc as *const MoeTopKDesc as *const u8, db) };
        d_desc.upload_async(desc_bytes, stream)?;
        let d_mid = ctx.alloc_bytes(4 * (ff_dim / 32) * Q8_1_BLOCK_BYTES)?;
        let d_tmp = ctx.alloc_bytes(d_dim * 4)?;
        {
            let mut dp = d_desc.as_device_ptr();
            let mut xp = d_xq8.as_device_ptr();
            let mut mp = d_mid.as_device_ptr();
            let mut tdp = d_tmp.as_device_ptr();
            let mut ffi = ff_dim as i32;
            let mut di = d_dim as i32;
            let gu_tiles = (ff_dim / 64) as u32;
            let dn_tiles = ((d_dim + 127) / 128) as u32;
            match ty {
                GgmlType::IQ4_XS | GgmlType::IQ4_NL | GgmlType::Q2_0 => {
                    let (f_gu, f_dn) = match ty {
                        GgmlType::IQ4_XS => (&k.moe_topk_iq4_xs_gu, &k.moe_topk_iq4_xs_dn),
                        GgmlType::IQ4_NL => (&k.moe_topk_iq4_nl_gu, &k.moe_topk_iq4_nl_dn),
                        GgmlType::Q2_0 => (&k.moe_topk_q2_0_gu, &k.moe_topk_q2_0_dn),
                        _ => unreachable!(),
                    };
                    let mut p1 = [
                        &mut dp as *mut u64 as *mut c_void,
                        &mut xp as *mut u64 as *mut c_void,
                        &mut mp as *mut u64 as *mut c_void,
                        &mut ffi as *mut i32 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                    ];
                    let mut p2 = [
                        &mut dp as *mut u64 as *mut c_void,
                        &mut mp as *mut u64 as *mut c_void,
                        &mut tdp as *mut u64 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                        &mut ffi as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_moe_topk_*_soa16_{gu_q8,down_p4} ABI.
                    unsafe {
                        f_gu.launch((gu_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p1)?;
                        f_dn.launch((dn_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p2)?;
                    }
                }
                _ => {
                    let (f_gu, f_dn, g_val) = match ty {
                        GgmlType::IQ3_S => (&k.moe_topk_iq3_s_gu, &k.moe_topk_iq3_s_dn, g_iq3s),
                        GgmlType::IQ3_XXS => (&k.moe_topk_iq3_xxs_gu, &k.moe_topk_iq3_xxs_dn, g_iq3xxs),
                        GgmlType::IQ2_S => (&k.moe_topk_iq2_s_gu, &k.moe_topk_iq2_s_dn, g_iq2s),
                        GgmlType::IQ2_XS => (&k.moe_topk_iq2_xs_gu, &k.moe_topk_iq2_xs_dn, g_iq2xs),
                        GgmlType::IQ2_XXS => (&k.moe_topk_iq2_xxs_gu, &k.moe_topk_iq2_xxs_dn, g_iq2xxs),
                        GgmlType::IQ1_M => (&k.moe_topk_iq1_m_gu, &k.moe_topk_iq1_m_dn, g_iq1s),
                        _ => unreachable!(),
                    };
                    let mut gp = g_val;
                    let mut p1 = [
                        &mut dp as *mut u64 as *mut c_void,
                        &mut xp as *mut u64 as *mut c_void,
                        &mut mp as *mut u64 as *mut c_void,
                        &mut gp as *mut u64 as *mut c_void,
                        &mut ffi as *mut i32 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                    ];
                    let mut p2 = [
                        &mut dp as *mut u64 as *mut c_void,
                        &mut mp as *mut u64 as *mut c_void,
                        &mut tdp as *mut u64 as *mut c_void,
                        &mut gp as *mut u64 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                        &mut ffi as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_moe_topk_iq*_soa16_{gu_q8,down_p4} ABI.
                    unsafe {
                        f_gu.launch((gu_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p1)?;
                        f_dn.launch((dn_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p2)?;
                    }
                }
            }
        }
        let mut topk_out = vec![0.0f32; d_dim];
        d_tmp.download_async(&mut topk_out, stream)?;
        stream.synchronize()?;
        let mut en = 0.0f64;
        let mut ed = 1e-6f64;
        for i in 0..d_dim {
            let diff = (topk_out[i] - ref_out[i]) as f64;
            en += diff * diff;
            ed += (ref_out[i] as f64) * (ref_out[i] as f64);
        }
        let rel_topk = (en / ed).sqrt() as f32;
        if rel_topk > max_rel {
            max_rel = rel_topk;
        }
        if rel_topk > 0.04 {
            return Err(format!("SoA16 topk MoE parity failed for {ty:?}: rel_err={rel_topk:.5}"));
        }

        let gd = MoeGroupDesc {
            gate_ptr: d_wg.as_device_ptr(),
            up_ptr: d_wu.as_device_ptr(),
            down_ptr: d_wd.as_device_ptr(),
            m_cnt: m_batch as i32,
            mid_base: 0,
            tok_ids: [0, 1, 2, 0],
            weights: [wt, wt, wt, 0.0],
        };
        let gb = core::mem::size_of::<MoeGroupDesc>();
        let d_grp = ctx.alloc_bytes(gb)?;
        // SAFETY: MoeGroupDesc is repr(C) POD matching device struct layout.
        let grp_bytes = unsafe { core::slice::from_raw_parts(&gd as *const MoeGroupDesc as *const u8, gb) };
        d_grp.upload_async(grp_bytes, stream)?;
        let d_gout = ctx.alloc_bytes(m_batch * d_dim * 4)?;
        d_gout.memset_zero_async(0, d_gout.bytes(), stream)?;
        {
            let mut dp = d_grp.as_device_ptr();
            let mut xp = d_xq8.as_device_ptr();
            let mut mp = d_mid.as_device_ptr();
            let mut op = d_gout.as_device_ptr();
            let mut nd = 1i32;
            let mut ffi = ff_dim as i32;
            let mut di = d_dim as i32;
            let gu_tiles = (ff_dim / 64) as u32;
            let dn_tiles = ((d_dim + 127) / 128) as u32;
            match ty {
                GgmlType::IQ4_XS | GgmlType::IQ4_NL | GgmlType::Q2_0 => {
                    let (f_gu, f_dn) = match ty {
                        GgmlType::IQ4_XS => (&k.moe_grouped_iq4_xs_gu, &k.moe_grouped_iq4_xs_dn),
                        GgmlType::IQ4_NL => (&k.moe_grouped_iq4_nl_gu, &k.moe_grouped_iq4_nl_dn),
                        GgmlType::Q2_0 => (&k.moe_grouped_q2_0_gu, &k.moe_grouped_q2_0_dn),
                        _ => unreachable!(),
                    };
                    let mut p1 = [
                        &mut dp as *mut u64 as *mut c_void,
                        &mut xp as *mut u64 as *mut c_void,
                        &mut mp as *mut u64 as *mut c_void,
                        &mut nd as *mut i32 as *mut c_void,
                        &mut ffi as *mut i32 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                    ];
                    let mut p2 = [
                        &mut dp as *mut u64 as *mut c_void,
                        &mut mp as *mut u64 as *mut c_void,
                        &mut op as *mut u64 as *mut c_void,
                        &mut nd as *mut i32 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                        &mut ffi as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_moe_grouped_*_soa16_{gu_q8,down} ABI.
                    unsafe {
                        f_gu.launch((gu_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p1)?;
                        f_dn.launch((dn_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p2)?;
                    }
                }
                _ => {
                    let (f_gu, f_dn, g_val) = match ty {
                        GgmlType::IQ3_S => (&k.moe_grouped_iq3_s_gu, &k.moe_grouped_iq3_s_dn, g_iq3s),
                        GgmlType::IQ3_XXS => (&k.moe_grouped_iq3_xxs_gu, &k.moe_grouped_iq3_xxs_dn, g_iq3xxs),
                        GgmlType::IQ2_S => (&k.moe_grouped_iq2_s_gu, &k.moe_grouped_iq2_s_dn, g_iq2s),
                        GgmlType::IQ2_XS => (&k.moe_grouped_iq2_xs_gu, &k.moe_grouped_iq2_xs_dn, g_iq2xs),
                        GgmlType::IQ2_XXS => (&k.moe_grouped_iq2_xxs_gu, &k.moe_grouped_iq2_xxs_dn, g_iq2xxs),
                        GgmlType::IQ1_M => (&k.moe_grouped_iq1_m_gu, &k.moe_grouped_iq1_m_dn, g_iq1s),
                        _ => unreachable!(),
                    };
                    let mut gp = g_val;
                    let mut p1 = [
                        &mut dp as *mut u64 as *mut c_void,
                        &mut xp as *mut u64 as *mut c_void,
                        &mut mp as *mut u64 as *mut c_void,
                        &mut gp as *mut u64 as *mut c_void,
                        &mut nd as *mut i32 as *mut c_void,
                        &mut ffi as *mut i32 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                    ];
                    let mut p2 = [
                        &mut dp as *mut u64 as *mut c_void,
                        &mut mp as *mut u64 as *mut c_void,
                        &mut op as *mut u64 as *mut c_void,
                        &mut gp as *mut u64 as *mut c_void,
                        &mut nd as *mut i32 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                        &mut ffi as *mut i32 as *mut c_void,
                    ];
                    // SAFETY: Argument types match k_moe_grouped_iq*_soa16_{gu_q8,down} ABI.
                    unsafe {
                        f_gu.launch((gu_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p1)?;
                        f_dn.launch((dn_tiles, 1, 1), (256, 1, 1), 0, stream, &mut p2)?;
                    }
                }
            }
        }
        let mut grp_out = vec![0.0f32; m_batch * d_dim];
        d_gout.download_async(&mut grp_out, stream)?;
        stream.synchronize()?;
        let mut gen = 0.0f64;
        let mut ged = 1e-6f64;
        for i in 0..m_batch * d_dim {
            let diff = (grp_out[i] - ref_out[i]) as f64;
            gen += diff * diff;
            ged += (ref_out[i] as f64) * (ref_out[i] as f64);
        }
        let rel_grp = (gen / ged).sqrt() as f32;
        if rel_grp > max_rel {
            max_rel = rel_grp;
        }
        if rel_grp > 0.04 {
            return Err(format!("SoA16 grouped MoE parity failed for {ty:?}: rel_err={rel_grp:.5}"));
        }
    }
    Ok(max_rel)
}

fn verify_gdn_wy_parity(
    ctx: &CudaContext,
    k: &Kernels,
    cublas: &ti_cuda::CublasHandle,
    stream: &CudaStream,
) -> Result<f32, String> {
    let m = 64usize;
    let h_k = 2usize;
    let h_v = 4usize;
    let conv_ch = (2 * h_k + h_v) * 128;
    let mut qkv = vec![0.0f32; m * conv_ch];
    let mut beta = vec![0.0f32; m * h_v];
    let mut g_arr = vec![0.0f32; m * h_v];
    for t in 0..m {
        for h in 0..h_k {
            let mut nq = 0.0f32;
            let mut nk = 0.0f32;
            for d in 0..128 {
                let qv = (((t * 17 + h * 31 + d * 13) % 53) as f32 - 26.0) * 0.02;
                let kv = (((t * 23 + h * 19 + d * 7) % 53) as f32 - 26.0) * 0.02;
                qkv[t * conv_ch + h * 128 + d] = qv;
                qkv[t * conv_ch + (h_k + h) * 128 + d] = kv;
                nq += qv * qv;
                nk += kv * kv;
            }
            let iq = (nq + 1e-6).sqrt().recip();
            let ik = (nk + 1e-6).sqrt().recip();
            for d in 0..128 {
                qkv[t * conv_ch + h * 128 + d] *= iq;
                qkv[t * conv_ch + (h_k + h) * 128 + d] *= ik;
            }
        }
        for hv in 0..h_v {
            for d in 0..128 {
                qkv[t * conv_ch + (2 * h_k + hv) * 128 + d] =
                    (((t * 11 + hv * 29 + d * 5) % 41) as f32 - 20.0) * 0.03;
            }
            beta[t * h_v + hv] = 0.15 + 0.05 * ((t + hv) % 5) as f32;
            g_arr[t * h_v + hv] = -0.02 - 0.01 * ((t + hv) % 4) as f32;
        }
    }

    let d_qkv = ctx.alloc_bytes(qkv.len() * 4)?;
    d_qkv.upload_async(&qkv, stream)?;
    let d_beta = ctx.alloc_bytes(beta.len() * 4)?;
    d_beta.upload_async(&beta, stream)?;
    let d_g = ctx.alloc_bytes(g_arr.len() * 4)?;
    d_g.upload_async(&g_arr, stream)?;
    let d_s_step = ctx.alloc_bytes(h_v * 16384 * 4)?;
    d_s_step.memset_zero_async(0, d_s_step.bytes(), stream)?;
    let d_o_step = ctx.alloc_bytes(m * h_v * 128 * 4)?;

    for t in 0..m {
        let mut p_qkv = d_qkv.as_device_ptr();
        let mut p_b = d_beta.as_device_ptr();
        let mut p_g = d_g.as_device_ptr();
        let mut p_s = d_s_step.as_device_ptr();
        let mut p_o = d_o_step.as_device_ptr();
        let mut ti = t as i32;
        let mut hki = h_k as i32;
        let mut hvi = h_v as i32;
        let mut cci = conv_ch as i32;
        let mut rmode = 0i32;
        let mut params = [
            &mut p_qkv as *mut u64 as *mut c_void,
            &mut p_b as *mut u64 as *mut c_void,
            &mut p_g as *mut u64 as *mut c_void,
            &mut p_s as *mut u64 as *mut c_void,
            &mut p_o as *mut u64 as *mut c_void,
            &mut ti as *mut i32 as *mut c_void,
            &mut hki as *mut i32 as *mut c_void,
            &mut hvi as *mut i32 as *mut c_void,
            &mut cci as *mut i32 as *mut c_void,
            &mut rmode as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_gdn_state_update_step ABI.
        unsafe {
            k.gdn_state_update_step.launch(
                ((h_v * 4) as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )?;
        }
    }

    let d_s_wy = ctx.alloc_bytes(h_v * 16384 * 4)?;
    d_s_wy.memset_zero_async(0, d_s_wy.bytes(), stream)?;
    let d_o_wy = ctx.alloc_bytes(m * h_v * 128 * 4)?;
    let d_g_cs = ctx.alloc_bytes(h_v * 64 * 4)?;
    let d_kb = ctx.alloc_bytes(h_v * 64 * 128 * 2)?;
    let d_k = ctx.alloc_bytes(h_v * 64 * 128 * 2)?;
    let d_q = ctx.alloc_bytes(h_v * 64 * 128 * 2)?;
    let d_vb = ctx.alloc_bytes(h_v * 64 * 128 * 2)?;
    let d_kk = ctx.alloc_bytes(h_v * 64 * 64 * 4)?;
    let d_t = ctx.alloc_bytes(h_v * 64 * 64 * 2)?;
    let d_kbe = ctx.alloc_bytes(h_v * 64 * 128 * 2)?;
    let d_kte = ctx.alloc_bytes(h_v * 64 * 128 * 2)?;
    let d_qe = ctx.alloc_bytes(h_v * 64 * 128 * 2)?;
    let d_w = ctx.alloc_bytes(h_v * 64 * 128 * 2)?;
    let d_u = ctx.alloc_bytes(h_v * 64 * 128 * 4)?;
    let d_sf16 = ctx.alloc_bytes(h_v * 128 * 128 * 2)?;
    d_sf16.memset_zero_async(0, d_sf16.bytes(), stream)?;
    let d_ws = ctx.alloc_bytes(h_v * 64 * 128 * 4)?;
    let d_vn = ctx.alloc_bytes(h_v * 64 * 128 * 2)?;
    let d_oi = ctx.alloc_bytes(h_v * 64 * 128 * 4)?;
    let d_qk = ctx.alloc_bytes(h_v * 64 * 64 * 4)?;
    let d_qkm = ctx.alloc_bytes(h_v * 64 * 64 * 2)?;
    let d_oa = ctx.alloc_bytes(h_v * 64 * 128 * 4)?;
    let d_ds = ctx.alloc_bytes(h_v * 128 * 128 * 4)?;

    {
        let mut p_qkv = d_qkv.as_device_ptr();
        let mut p_b = d_beta.as_device_ptr();
        let mut p_g = d_g.as_device_ptr();
        let mut p_gc = d_g_cs.as_device_ptr();
        let mut p_kb = d_kb.as_device_ptr();
        let mut p_k = d_k.as_device_ptr();
        let mut p_q = d_q.as_device_ptr();
        let mut p_vb = d_vb.as_device_ptr();
        let mut mi = m as i32;
        let mut cs = 0i32;
        let mut cl = 64i32;
        let mut hki = h_k as i32;
        let mut hvi = h_v as i32;
        let mut cci = conv_ch as i32;
        let mut rm = 0i32;
        let mut p = [
            &mut p_qkv as *mut u64 as *mut c_void,
            &mut p_b as *mut u64 as *mut c_void,
            &mut p_g as *mut u64 as *mut c_void,
            &mut p_gc as *mut u64 as *mut c_void,
            &mut p_kb as *mut u64 as *mut c_void,
            &mut p_k as *mut u64 as *mut c_void,
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_vb as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut cs as *mut i32 as *mut c_void,
            &mut cl as *mut i32 as *mut c_void,
            &mut hki as *mut i32 as *mut c_void,
            &mut hvi as *mut i32 as *mut c_void,
            &mut cci as *mut i32 as *mut c_void,
            &mut rm as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_gdn_wy_prep_chunk ABI.
        unsafe { k.gdn_wy_prep_chunk.launch((h_v as u32, 1, 1), (128, 1, 1), 0, stream, &mut p)? };
    }
    cublas.gemm_strided_batched_f16_in(
        CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, 128, 1.0,
        d_k.as_device_ptr(), 128, 8192,
        d_kb.as_device_ptr(), 128, 8192,
        0.0, d_kk.as_device_ptr(), CUDA_R_32F, 64, 4096, h_v, stream,
    )?;
    {
        let mut a = d_kk.as_device_ptr();
        let mut b = d_g_cs.as_device_ptr();
        let mut c = d_t.as_device_ptr();
        let mut hvi = h_v as i32;
        let mut p = [
            &mut a as *mut u64 as *mut c_void,
            &mut b as *mut u64 as *mut c_void,
            &mut c as *mut u64 as *mut c_void,
            &mut hvi as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_gdn_wy_tri_inv_64 ABI.
        unsafe { k.gdn_wy_tri_inv_64.launch((h_v as u32, 1, 1), (64, 1, 1), 0, stream, &mut p)? };
    }
    {
        let mut a = d_kb.as_device_ptr();
        let mut b = d_k.as_device_ptr();
        let mut c = d_q.as_device_ptr();
        let mut d = d_g_cs.as_device_ptr();
        let mut e = d_kbe.as_device_ptr();
        let mut f = d_kte.as_device_ptr();
        let mut g = d_qe.as_device_ptr();
        let mut hvi = h_v as i32;
        let mut p = [
            &mut a as *mut u64 as *mut c_void,
            &mut b as *mut u64 as *mut c_void,
            &mut c as *mut u64 as *mut c_void,
            &mut d as *mut u64 as *mut c_void,
            &mut e as *mut u64 as *mut c_void,
            &mut f as *mut u64 as *mut c_void,
            &mut g as *mut u64 as *mut c_void,
            &mut hvi as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_gdn_wy_scale_for_state ABI.
        unsafe { k.gdn_wy_scale_for_state.launch((h_v as u32, 1, 1), (128, 1, 1), 0, stream, &mut p)? };
    }
    cublas.gemm_strided_batched_f16_in(
        CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 64, 1.0,
        d_kbe.as_device_ptr(), 128, 8192,
        d_t.as_device_ptr(), 64, 4096,
        0.0, d_w.as_device_ptr(), CUDA_R_16F, 128, 8192, h_v, stream,
    )?;
    cublas.gemm_strided_batched_f16_in(
        CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 64, 1.0,
        d_vb.as_device_ptr(), 128, 8192,
        d_t.as_device_ptr(), 64, 4096,
        0.0, d_u.as_device_ptr(), CUDA_R_32F, 128, 8192, h_v, stream,
    )?;
    cublas.gemm_strided_batched_f16_in(
        CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 128, 1.0,
        d_sf16.as_device_ptr(), 128, 16384,
        d_w.as_device_ptr(), 128, 8192,
        0.0, d_ws.as_device_ptr(), CUDA_R_32F, 128, 8192, h_v, stream,
    )?;
    {
        let mut a = d_u.as_device_ptr();
        let mut b = d_ws.as_device_ptr();
        let mut c = d_vn.as_device_ptr();
        let mut n = (h_v * 64 * 128) as i32;
        let mut p = [
            &mut a as *mut u64 as *mut c_void,
            &mut b as *mut u64 as *mut c_void,
            &mut c as *mut u64 as *mut c_void,
            &mut n as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_gdn_wy_sub_to_f16 ABI.
        unsafe {
            k.gdn_wy_sub_to_f16.launch(
                (((h_v * 64 * 128 + 255) / 256) as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut p,
            )?;
        }
    }
    cublas.gemm_strided_batched_f16_in(
        CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 128, 1.0,
        d_sf16.as_device_ptr(), 128, 16384,
        d_qe.as_device_ptr(), 128, 8192,
        0.0, d_oi.as_device_ptr(), CUDA_R_32F, 128, 8192, h_v, stream,
    )?;
    cublas.gemm_strided_batched_f16_in(
        CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, 128, 1.0,
        d_k.as_device_ptr(), 128, 8192,
        d_q.as_device_ptr(), 128, 8192,
        0.0, d_qk.as_device_ptr(), CUDA_R_32F, 64, 4096, h_v, stream,
    )?;
    {
        let mut a = d_qk.as_device_ptr();
        let mut b = d_g_cs.as_device_ptr();
        let mut c = d_qkm.as_device_ptr();
        let mut hvi = h_v as i32;
        let mut p = [
            &mut a as *mut u64 as *mut c_void,
            &mut b as *mut u64 as *mut c_void,
            &mut c as *mut u64 as *mut c_void,
            &mut hvi as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_gdn_wy_mask_qk_decay ABI.
        unsafe { k.gdn_wy_mask_qk_decay.launch((h_v as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)? };
    }
    cublas.gemm_strided_batched_f16_in(
        CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 64, 1.0,
        d_vn.as_device_ptr(), 128, 8192,
        d_qkm.as_device_ptr(), 64, 4096,
        0.0, d_oa.as_device_ptr(), CUDA_R_32F, 128, 8192, h_v, stream,
    )?;
    cublas.gemm_strided_batched_f16_in(
        CUBLAS_OP_N, CUBLAS_OP_T, 128, 128, 64, 1.0,
        d_vn.as_device_ptr(), 128, 8192,
        d_kte.as_device_ptr(), 128, 8192,
        0.0, d_ds.as_device_ptr(), CUDA_R_32F, 128, 16384, h_v, stream,
    )?;
    {
        let mut a = d_oi.as_device_ptr();
        let mut b = d_oa.as_device_ptr();
        let mut c = d_o_wy.as_device_ptr();
        let mut d = d_ds.as_device_ptr();
        let mut e = d_g_cs.as_device_ptr();
        let mut f = d_s_wy.as_device_ptr();
        let mut mi = m as i32;
        let mut cs = 0i32;
        let mut cl = 64i32;
        let mut hvi = h_v as i32;
        let mut p = [
            &mut a as *mut u64 as *mut c_void,
            &mut b as *mut u64 as *mut c_void,
            &mut c as *mut u64 as *mut c_void,
            &mut d as *mut u64 as *mut c_void,
            &mut e as *mut u64 as *mut c_void,
            &mut f as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut cs as *mut i32 as *mut c_void,
            &mut cl as *mut i32 as *mut c_void,
            &mut hvi as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_gdn_wy_finish_chunk ABI.
        unsafe { k.gdn_wy_finish_chunk.launch((h_v as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)? };
    }

    let mut o_step = vec![0.0f32; m * h_v * 128];
    let mut o_wy = vec![0.0f32; m * h_v * 128];
    let mut s_step = vec![0.0f32; h_v * 16384];
    let mut s_wy = vec![0.0f32; h_v * 16384];
    d_o_step.download_async(&mut o_step, stream)?;
    d_o_wy.download_async(&mut o_wy, stream)?;
    d_s_step.download_async(&mut s_step, stream)?;
    d_s_wy.download_async(&mut s_wy, stream)?;
    stream.synchronize()?;

    let mut max_err = 0.0f32;
    for (&a, &b) in o_step.iter().zip(o_wy.iter()) {
        let e = (a - b).abs();
        if e > max_err {
            max_err = e;
        }
    }
    let mut max_s_err = 0.0f32;
    for (&a, &b) in s_step.iter().zip(s_wy.iter()) {
        let e = (a - b).abs();
        if e > max_s_err {
            max_s_err = e;
        }
    }
    if max_s_err > max_err {
        max_err = max_s_err;
    }
    if max_err > 5e-3 {
        return Err(format!(
            "GDN WY vs step max abs err {max_err:.6} (s_err={max_s_err:.6}) > 5e-3"
        ));
    }
    Ok(max_err)
}

fn verify_arch_kernels(
    ctx: &CudaContext,
    k: &Kernels,
    cublas: &ti_cuda::CublasHandle,
    stream: &CudaStream,
) -> Result<(), String> {
    let n_rows = 32usize;
    let k_cols = 320usize;
    let mut x_host = vec![0.0f32; k_cols];
    for (i, v) in x_host.iter_mut().enumerate() {
        *v = (((i * 23 + 17) % 83) as f32 - 41.0) * 0.03;
    }
    let mut w_bf16 = vec![0u16; n_rows * k_cols];
    let mut w_f32 = vec![0.0f32; n_rows * k_cols];
    for i in 0..n_rows * k_cols {
        let fv = (((i * 31 + 7) % 101) as f32 - 50.0) * 0.02;
        let bits = fv.to_bits() & 0xffff_0000;
        w_bf16[i] = (bits >> 16) as u16;
        w_f32[i] = f32::from_bits(bits);
    }
    let d_x = ctx.alloc_bytes(k_cols * 4)?;
    d_x.upload_async(&x_host, stream)?;
    let d_w = ctx.alloc_bytes(w_bf16.len() * 2)?;
    d_w.upload_async(&w_bf16, stream)?;
    let d_y = ctx.alloc_bytes(n_rows * 4)?;
    {
        let mut wp = d_w.as_device_ptr();
        let mut xp = d_x.as_device_ptr();
        let mut yp = d_y.as_device_ptr();
        let mut mi = 1i32;
        let mut ni = n_rows as i32;
        let mut ki = k_cols as i32;
        let mut p = [
            &mut wp as *mut u64 as *mut c_void,
            &mut xp as *mut u64 as *mut c_void,
            &mut yp as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut ni as *mut i32 as *mut c_void,
            &mut ki as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_gemv_bf16_f32 ABI (4 warps = 4 rows/CTA).
        unsafe { k.gemv_bf16.launch((((n_rows + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, stream, &mut p)? };
    }
    let mut y_gpu = vec![0.0f32; n_rows];
    d_y.download_async(&mut y_gpu, stream)?;
    stream.synchronize()?;
    for r in 0..n_rows {
        let mut ref_v = 0.0f64;
        for c in 0..k_cols {
            ref_v += (w_f32[r * k_cols + c] as f64) * (x_host[c] as f64);
        }
        let err = (y_gpu[r] as f64 - ref_v).abs();
        if err > 1e-3 {
            return Err(format!("BF16 GEMV parity failed row={r} gpu={} ref={ref_v}", y_gpu[r]));
        }
    }

    let d_dim = 256usize;
    let hc = 4usize;
    let hc_dim = d_dim * hc;
    let eps = 1e-6f32;
    let mut res_hc = vec![0.0f32; hc_dim];
    let mut w_norm = vec![0.0f32; hc_dim];
    let mut gate = vec![0.0f32; hc_dim];
    let mut block_out = vec![0.0f32; d_dim];
    let inject = [0.25f32, -0.5f32, 0.75f32, 0.0f32];
    for i in 0..hc_dim {
        res_hc[i] = (((i * 19 + 5) % 71) as f32 - 35.0) * 0.04;
        w_norm[i] = 0.8 + 0.05 * ((i * 7) % 13) as f32;
        gate[i] = (((i * 13 + 3) % 59) as f32 - 29.0) * 0.06;
    }
    for i in 0..d_dim {
        block_out[i] = (((i * 11 + 9) % 47) as f32 - 23.0) * 0.05;
    }
    let d_res = ctx.alloc_bytes(hc_dim * 4)?;
    let d_wn = ctx.alloc_bytes(hc_dim * 4)?;
    let d_xn = ctx.alloc_bytes(hc_dim * 4)?;
    let d_xnq = ctx.alloc_bytes((hc_dim / 32) * Q8_1_BLOCK_BYTES)?;
    let d_gt = ctx.alloc_bytes(hc_dim * 4)?;
    let d_mf = ctx.alloc_bytes(d_dim * 4)?;
    let d_mq = ctx.alloc_bytes((d_dim / 32) * Q8_1_BLOCK_BYTES)?;
    let d_bo = ctx.alloc_bytes(d_dim * 4)?;
    let d_inj = ctx.alloc_bytes(hc * 4)?;
    d_res.upload_async(&res_hc, stream)?;
    d_wn.upload_async(&w_norm, stream)?;
    d_gt.upload_async(&gate, stream)?;
    d_bo.upload_async(&block_out, stream)?;
    d_inj.upload_async(&inject, stream)?;
    {
        let mut r = d_res.as_device_ptr();
        let mut w = d_wn.as_device_ptr();
        let mut yf = d_xn.as_device_ptr();
        let mut yq = d_xnq.as_device_ptr();
        let mut mi = 1i32;
        let mut di = d_dim as i32;
        let mut hci = hc as i32;
        let mut ep = eps;
        let mut p = [
            &mut r as *mut u64 as *mut c_void,
            &mut w as *mut u64 as *mut c_void,
            &mut yf as *mut u64 as *mut c_void,
            &mut yq as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
            &mut hci as *mut i32 as *mut c_void,
            &mut ep as *mut f32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_hc_grouped_rmsnorm_q8_1 ABI.
        unsafe { k.hc_grouped_rmsnorm_q8_1.launch((hc as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)? };
        let mut gp = d_gt.as_device_ptr();
        let mut mf = d_mf.as_device_ptr();
        let mut mq = d_mq.as_device_ptr();
        let mut p2 = [
            &mut yf as *mut u64 as *mut c_void,
            &mut gp as *mut u64 as *mut c_void,
            &mut mf as *mut u64 as *mut c_void,
            &mut mq as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
            &mut hci as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_hc_mix_q8_1 ABI.
        unsafe { k.hc_mix_q8_1.launch((((d_dim / 32 + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, stream, &mut p2)? };
        let mut bo = d_bo.as_device_ptr();
        let mut inj = d_inj.as_device_ptr();
        let mut p3 = [
            &mut r as *mut u64 as *mut c_void,
            &mut bo as *mut u64 as *mut c_void,
            &mut inj as *mut u64 as *mut c_void,
            &mut w as *mut u64 as *mut c_void,
            &mut yf as *mut u64 as *mut c_void,
            &mut yq as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
            &mut hci as *mut i32 as *mut c_void,
            &mut ep as *mut f32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_hc_combine_grouped_rmsnorm_q8_1 ABI.
        unsafe { k.hc_combine_grouped_rmsnorm_q8_1.launch((hc as u32, 1, 1), (256, 1, 1), 0, stream, &mut p3)? };
    }
    let mut mf_gpu = vec![0.0f32; d_dim];
    let mut xn2_gpu = vec![0.0f32; hc_dim];
    d_mf.download_async(&mut mf_gpu, stream)?;
    d_xn.download_async(&mut xn2_gpu, stream)?;
    stream.synchronize()?;
    let mut xn_ref = vec![0.0f64; hc_dim];
    for c in 0..hc {
        let mut ss = 0.0f64;
        for j in 0..d_dim {
            let v = res_hc[c * d_dim + j] as f64;
            ss += v * v;
        }
        let inv = (ss / d_dim as f64 + eps as f64).sqrt().recip();
        for j in 0..d_dim {
            xn_ref[c * d_dim + j] = (res_hc[c * d_dim + j] as f64) * inv * (w_norm[c * d_dim + j] as f64);
        }
    }
    for j in 0..d_dim {
        let mut acc = 0.0f64;
        for c in 0..hc {
            let g = gate[c * d_dim + j] as f64;
            let sig = 1.0 / (1.0 + (-g).exp());
            acc += xn_ref[c * d_dim + j] * sig;
        }
        let ref_m = acc / hc as f64;
        if (mf_gpu[j] as f64 - ref_m).abs() > 1e-4 {
            return Err(format!("HC mix parity failed j={j} gpu={} ref={ref_m}", mf_gpu[j]));
        }
    }
    for c in 0..hc {
        let w_inj = 2.0 / (1.0 + (-(inject[c] as f64)).exp());
        let mut ss = 0.0f64;
        let mut comb = vec![0.0f64; d_dim];
        for j in 0..d_dim {
            let v = res_hc[c * d_dim + j] as f64 + w_inj * block_out[j] as f64;
            comb[j] = v;
            ss += v * v;
        }
        let inv = (ss / d_dim as f64 + eps as f64).sqrt().recip();
        for j in 0..d_dim {
            let ref_x = comb[j] * inv * w_norm[c * d_dim + j] as f64;
            if (xn2_gpu[c * d_dim + j] as f64 - ref_x).abs() > 1e-4 {
                return Err(format!("HC combine_norm parity failed c={c} j={j}"));
            }
        }
    }

    let m_ple = 12usize;
    let mut ple_kr = vec![0.0f32; m_ple * hc_dim];
    let mut ple_rh = vec![0.0f32; m_ple * hc_dim];
    let mut ple_v = vec![0.0f32; m_ple * d_dim];
    let mut ple_cw = vec![0.0f32; hc_dim * 4];
    for i in 0..m_ple * hc_dim {
        ple_kr[i] = (((i * 17 + 3) % 67) as f32 - 33.0) * 0.03;
        ple_rh[i] = (((i * 13 + 7) % 61) as f32 - 30.0) * 0.03;
    }
    for i in 0..m_ple * d_dim {
        ple_v[i] = (((i * 29 + 11) % 53) as f32 - 26.0) * 0.03;
    }
    for i in 0..hc_dim * 4 {
        ple_cw[i] = (((i * 7 + 5) % 43) as f32 - 21.0) * 0.04;
    }
    let d_pkr = ctx.alloc_bytes(ple_kr.len() * 4)?;
    let d_prh = ctx.alloc_bytes(ple_rh.len() * 4)?;
    let d_pv = ctx.alloc_bytes(ple_v.len() * 4)?;
    let d_pgo = ctx.alloc_bytes(ple_rh.len() * 4)?;
    let d_pno = ctx.alloc_bytes(ple_rh.len() * 4)?;
    let d_pcw = ctx.alloc_bytes(ple_cw.len() * 4)?;
    let d_phs = ctx.alloc_bytes(9 * hc_dim * 4)?;
    d_pkr.upload_async(&ple_kr, stream)?;
    d_prh.upload_async(&ple_rh, stream)?;
    d_pv.upload_async(&ple_v, stream)?;
    d_pcw.upload_async(&ple_cw, stream)?;
    d_phs.memset_zero_async(0, 9 * hc_dim * 4, stream)?;
    {
        let mut kr = d_pkr.as_device_ptr();
        let mut rh = d_prh.as_device_ptr();
        let mut pv = d_pv.as_device_ptr();
        let mut wk = d_wn.as_device_ptr();
        let mut wq = d_wn.as_device_ptr();
        let mut wc = d_wn.as_device_ptr();
        let mut go = d_pgo.as_device_ptr();
        let mut no = d_pno.as_device_ptr();
        let mut mi = m_ple as i32;
        let mut di = d_dim as i32;
        let mut hci = hc as i32;
        let mut ep = eps;
        let mut p1 = [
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
            &mut ep as *mut f32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_ple_norm_dot_gate ABI.
        unsafe { k.ple_norm_dot_gate.launch(((m_ple * hc) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p1)? };
        let mut cw = d_pcw.as_device_ptr();
        let mut hs = d_phs.as_device_ptr();
        let mut ch = hc_dim as i32;
        let mut p2 = [
            &mut no as *mut u64 as *mut c_void,
            &mut go as *mut u64 as *mut c_void,
            &mut cw as *mut u64 as *mut c_void,
            &mut hs as *mut u64 as *mut c_void,
            &mut rh as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut ch as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_ple_dilated_conv_add ABI.
        unsafe { k.ple_dilated_conv_add.launch((((hc_dim + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p2)? };
    }
    let mut prh_gpu = vec![0.0f32; m_ple * hc_dim];
    d_prh.download_async(&mut prh_gpu, stream)?;
    stream.synchronize()?;
    let mut gated_cpu = vec![0.0f64; m_ple * hc_dim];
    let mut norm_cpu = vec![0.0f64; m_ple * hc_dim];
    for t in 0..m_ple {
        for c in 0..hc {
            let base = (t * hc + c) * d_dim;
            let (mut sk, mut sq) = (0.0f64, 0.0f64);
            for j in 0..d_dim {
                let kv = ple_kr[base + j] as f64;
                let qv = ple_rh[base + j] as f64;
                sk += kv * kv;
                sq += qv * qv;
            }
            let ik = (sk / d_dim as f64 + eps as f64).sqrt().recip();
            let iq = (sq / d_dim as f64 + eps as f64).sqrt().recip();
            let mut dot = 0.0f64;
            for j in 0..d_dim {
                let w = w_norm[c * d_dim + j] as f64;
                dot += (ple_kr[base + j] as f64 * ik * w) * (ple_rh[base + j] as f64 * iq * w);
            }
            let s = dot / (d_dim as f64).sqrt();
            let sgn = if s > 0.0 { 1.0 } else if s < 0.0 { -1.0 } else { 0.0 };
            let g = 1.0 / (1.0 + (-(sgn * s.abs().max(1e-6).sqrt())).exp());
            let mut sg = 0.0f64;
            for j in 0..d_dim {
                let gv = ple_v[t * d_dim + j] as f64 * g;
                gated_cpu[base + j] = gv;
                sg += gv * gv;
            }
            let ig = (sg / d_dim as f64 + eps as f64).sqrt().recip();
            for j in 0..d_dim {
                norm_cpu[base + j] = gated_cpu[base + j] * ig * w_norm[c * d_dim + j] as f64;
            }
        }
    }
    for t in 0..m_ple {
        for ch in 0..hc_dim {
            let x0 = if t >= 9 { norm_cpu[(t - 9) * hc_dim + ch] } else { 0.0 };
            let x1 = if t >= 6 { norm_cpu[(t - 6) * hc_dim + ch] } else { 0.0 };
            let x2 = if t >= 3 { norm_cpu[(t - 3) * hc_dim + ch] } else { 0.0 };
            let x3 = norm_cpu[t * hc_dim + ch];
            let conv = ple_cw[ch * 4] as f64 * x0
                + ple_cw[ch * 4 + 1] as f64 * x1
                + ple_cw[ch * 4 + 2] as f64 * x2
                + ple_cw[ch * 4 + 3] as f64 * x3;
            let silu = conv / (1.0 + (-conv).exp());
            let ref_out = ple_rh[t * hc_dim + ch] as f64 + gated_cpu[t * hc_dim + ch] + silu;
            if (prh_gpu[t * hc_dim + ch] as f64 - ref_out).abs() > 2e-4 {
                return Err(format!("PLE parity failed t={t} ch={ch} gpu={} ref={ref_out}", prh_gpu[t * hc_dim + ch]));
            }
        }
    }

    let m_qsa = 16usize;
    let h_q = 4usize;
    let h_kv = 2usize;
    let hd = 256usize;
    let n_rot = 64usize;
    let theta = 10_000_000.0f32;
    let mut q_full = vec![0.0f32; m_qsa * h_q * 2 * hd];
    let mut k_in = vec![0.0f32; m_qsa * h_kv * hd];
    let mut v_in = vec![0.0f32; m_qsa * h_kv * hd];
    let mut qnw = vec![0.0f32; hd];
    let mut knw = vec![0.0f32; hd];
    for i in 0..q_full.len() { q_full[i] = (((i * 19 + 3) % 73) as f32 - 36.0) * 0.03; }
    for i in 0..k_in.len() { k_in[i] = (((i * 23 + 7) % 67) as f32 - 33.0) * 0.03; }
    for i in 0..v_in.len() { v_in[i] = (((i * 29 + 11) % 61) as f32 - 30.0) * 0.03; }
    for i in 0..hd { qnw[i] = 0.9 + 0.02 * (i % 11) as f32; knw[i] = 1.1 - 0.02 * (i % 9) as f32; }
    let d_qf = ctx.alloc_bytes(q_full.len() * 4)?;
    let d_ki = ctx.alloc_bytes(k_in.len() * 4)?;
    let d_vi = ctx.alloc_bytes(v_in.len() * 4)?;
    let d_qnw = ctx.alloc_bytes(hd * 4)?;
    let d_knw = ctx.alloc_bytes(hd * 4)?;
    let d_qo = ctx.alloc_bytes(m_qsa * h_q * hd * 4)?;
    let d_go = ctx.alloc_bytes(m_qsa * h_q * hd * 4)?;
    let d_kv = ctx.alloc_bytes(m_qsa * h_kv * 2 * 272)?;
    let d_po = ctx.alloc_bytes(h_q * 4 * hd * 4)?;
    let d_pml = ctx.alloc_bytes(h_q * 4 * 2 * 4)?;
    let d_ao = ctx.alloc_bytes(h_q * hd * 4)?;
    d_qf.upload_async(&q_full, stream)?;
    d_ki.upload_async(&k_in, stream)?;
    d_vi.upload_async(&v_in, stream)?;
    d_qnw.upload_async(&qnw, stream)?;
    d_knw.upload_async(&knw, stream)?;
    {
        let mut qf = d_qf.as_device_ptr();
        let mut ki = d_ki.as_device_ptr();
        let mut vi = d_vi.as_device_ptr();
        let mut qn = d_qnw.as_device_ptr();
        let mut kn = d_knw.as_device_ptr();
        let mut qo = d_qo.as_device_ptr();
        let mut go = d_go.as_device_ptr();
        let mut kv = d_kv.as_device_ptr();
        let mut mi = m_qsa as i32;
        let mut sp = 0i32;
        let mut hqi = h_q as i32;
        let mut hkvi = h_kv as i32;
        let mut hdi = hd as i32;
        let mut nr = n_rot as i32;
        let mut th = theta;
        let mut ep = eps;
        let mut neox = 1i32;
        let mut p1 = [
            &mut qf as *mut u64 as *mut c_void,
            &mut ki as *mut u64 as *mut c_void,
            &mut vi as *mut u64 as *mut c_void,
            &mut qn as *mut u64 as *mut c_void,
            &mut kn as *mut u64 as *mut c_void,
            &mut qo as *mut u64 as *mut c_void,
            &mut go as *mut u64 as *mut c_void,
            &mut kv as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut sp as *mut i32 as *mut c_void,
            &mut hqi as *mut i32 as *mut c_void,
            &mut hkvi as *mut i32 as *mut c_void,
            &mut hdi as *mut i32 as *mut c_void,
            &mut nr as *mut i32 as *mut c_void,
            &mut th as *mut f32 as *mut c_void,
            &mut ep as *mut f32 as *mut c_void,
            &mut neox as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_qsa_prep_qkv_write_q8 ABI.
        unsafe { k.qsa_prep_qkv_write_q8.launch(((h_q + h_kv) as u32, m_qsa as u32, 1), (256, 1, 1), 0, stream, &mut p1)? };

        let last_t = m_qsa - 1;
        let mut qlast = qo + (last_t * h_q * hd * 4) as u64;
        let mut glast = go + (last_t * h_q * hd * 4) as u64;
        let mut cp = 0u64;
        let mut po = d_po.as_device_ptr();
        let mut pml = d_pml.as_device_ptr();
        let mut nc = m_qsa as i32;
        let mut ns = 2i32;
        let mut p2 = [
            &mut qlast as *mut u64 as *mut c_void,
            &mut kv as *mut u64 as *mut c_void,
            &mut cp as *mut u64 as *mut c_void,
            &mut po as *mut u64 as *mut c_void,
            &mut pml as *mut u64 as *mut c_void,
            &mut hqi as *mut i32 as *mut c_void,
            &mut hkvi as *mut i32 as *mut c_void,
            &mut nc as *mut i32 as *mut c_void,
            &mut ns as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_qsa_decode_q8_splitk ABI.
        unsafe { k.qsa_decode_q8_splitk.launch((h_q as u32, 2, 1), (256, 1, 1), 0, stream, &mut p2)? };
        let mut ao = d_ao.as_device_ptr();
        let mut oq = 0u64;
        let mut p3 = [
            &mut po as *mut u64 as *mut c_void,
            &mut pml as *mut u64 as *mut c_void,
            &mut glast as *mut u64 as *mut c_void,
            &mut ao as *mut u64 as *mut c_void,
            &mut oq as *mut u64 as *mut c_void,
            &mut hqi as *mut i32 as *mut c_void,
            &mut ns as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_qsa_split_reduce_gate_q8 ABI.
        unsafe { k.qsa_split_reduce_gate_q8.launch((h_q as u32, 1, 1), (256, 1, 1), 0, stream, &mut p3)? };
    }
    let mut ao_gpu = vec![0.0f32; h_q * hd];
    d_ao.download_async(&mut ao_gpu, stream)?;
    stream.synchronize()?;
    let norm_rope = |vec: &[f32], nw: &[f32], pos: usize| -> Vec<f64> {
        let mut ss = 0.0f64;
        for &v in vec { ss += (v as f64) * (v as f64); }
        let inv = (ss / hd as f64 + eps as f64).sqrt().recip();
        let mut tmp = vec![0.0f64; hd];
        for i in 0..hd { tmp[i] = (vec[i] as f64) * inv * (nw[i] as f64); }
        let mut out = tmp.clone();
        let half = n_rot / 2;
        for p in 0..half {
            let freq = (theta as f64).powf(-2.0 * (p as f64) / (n_rot as f64));
            let ang = (pos as f64) * freq;
            let (s, c) = ang.sin_cos();
            out[p] = tmp[p] * c - tmp[p + half] * s;
            out[p + half] = tmp[p] * s + tmp[p + half] * c;
        }
        out
    };
    let mut k_rot_all = vec![Vec::new(); m_qsa * h_kv];
    for t in 0..m_qsa {
        for hkv in 0..h_kv {
            let ks = &k_in[(t * h_kv + hkv) * hd..(t * h_kv + hkv + 1) * hd];
            k_rot_all[t * h_kv + hkv] = norm_rope(ks, &knw, t);
        }
    }
    let last_t = m_qsa - 1;
    let grp = h_q / h_kv;
    for hq in 0..h_q {
        let hkv = hq / grp;
        let qsrc = &q_full[(last_t * h_q + hq) * 2 * hd..];
        let qv = norm_rope(&qsrc[..hd], &qnw, last_t);
        let gv = &qsrc[hd..2 * hd];
        let mut scores = vec![0.0f64; m_qsa];
        let mut mx = f64::NEG_INFINITY;
        for t in 0..m_qsa {
            let mut dot = 0.0f64;
            for i in 0..hd { dot += qv[i] * k_rot_all[t * h_kv + hkv][i]; }
            scores[t] = dot * 0.0625;
            if scores[t] > mx { mx = scores[t]; }
        }
        let mut sum_p = 0.0f64;
        for t in 0..m_qsa { scores[t] = (scores[t] - mx).exp(); sum_p += scores[t]; }
        for i in 0..hd {
            let mut acc = 0.0f64;
            for t in 0..m_qsa {
                acc += (scores[t] / sum_p) * v_in[(t * h_kv + hkv) * hd + i] as f64;
            }
            let sig = 1.0 / (1.0 + (-(gv[i] as f64)).exp());
            let ref_o = acc * sig;
            if (ao_gpu[hq * hd + i] as f64 - ref_o).abs() > 2e-2 {
                return Err(format!("QSA decode parity failed hq={hq} i={i} gpu={} ref={ref_o}", ao_gpu[hq * hd + i]));
            }
        }
    }

    {
        let d_qf16 = ctx.alloc_bytes(m_qsa * h_q * hd * 2)?;
        let n4 = (m_qsa * h_q * hd + 3) / 4;
        let mut s_p = d_qo.as_device_ptr();
        let mut d_p = d_qf16.as_device_ptr();
        let mut n_p = (m_qsa * h_q * hd) as i32;
        let mut pf = [
            &mut s_p as *mut u64 as *mut c_void,
            &mut d_p as *mut u64 as *mut c_void,
            &mut n_p as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_f32_to_f16 ABI.
        unsafe { k.f32_to_f16.launch((((n4 + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut pf)? };

        let kv_tile = 8usize;
        let d_kt = ctx.alloc_bytes(h_kv * kv_tile * hd * 2)?;
        let d_vt = ctx.alloc_bytes(h_kv * kv_tile * hd * 2)?;
        let d_st = ctx.alloc_bytes(h_q * m_qsa * kv_tile * 4)?;
        let d_pt = ctx.alloc_bytes(h_q * m_qsa * kv_tile * 2)?;
        let d_oa = ctx.alloc_bytes(h_q * m_qsa * hd * 4)?;
        let d_ma = ctx.alloc_bytes(h_q * m_qsa * 4)?;
        let d_la = ctx.alloc_bytes(h_q * m_qsa * 4)?;
        let d_pout = ctx.alloc_bytes(m_qsa * h_q * hd * 4)?;
        d_oa.memset_zero_async(0, h_q * m_qsa * hd * 4, stream)?;
        d_la.memset_zero_async(0, h_q * m_qsa * 4, stream)?;
        let neg = vec![-1e30f32; h_q * m_qsa];
        d_ma.upload_async(&neg, stream)?;

        let q_rot_dim = h_q * hd;
        for ks in (0..m_qsa).step_by(kv_tile) {
            let nt = (m_qsa - ks).min(kv_tile);
            let mut kvp = d_kv.as_device_ptr();
            let mut kf = d_kt.as_device_ptr();
            let mut vf = d_vt.as_device_ptr();
            let mut sc = ks as i32;
            let mut nti = nt as i32;
            let mut hkvi = h_kv as i32;
            let mut p1 = [
                &mut kvp as *mut u64 as *mut c_void,
                &mut kf as *mut u64 as *mut c_void,
                &mut vf as *mut u64 as *mut c_void,
                &mut sc as *mut i32 as *mut c_void,
                &mut nti as *mut i32 as *mut c_void,
                &mut hkvi as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_dequant_kv_tile_f16 ABI.
            unsafe { k.qsa_dequant_kv_tile_f16.launch((nt as u32, h_kv as u32, 1), (256, 1, 1), 0, stream, &mut p1)? };

            for hkv in 0..h_kv {
                let hq0 = hkv * grp;
                cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_T, CUBLAS_OP_N, nt, m_qsa, hd, 0.0625,
                    d_kt.as_device_ptr() + (hkv * nt * hd * 2) as u64, hd, 0,
                    d_qf16.as_device_ptr() + (hq0 * hd * 2) as u64, q_rot_dim, hd as i64,
                    0.0, d_st.as_device_ptr() + (hq0 * m_qsa * nt * 4) as u64, CUDA_R_32F, nt, (m_qsa * nt) as i64, grp, stream,
                )?;
            }
            let mut stp = d_st.as_device_ptr();
            let mut ptp = d_pt.as_device_ptr();
            let mut oap = d_oa.as_device_ptr();
            let mut map = d_ma.as_device_ptr();
            let mut lap = d_la.as_device_ptr();
            let mut aop = 0u64;
            let mut mi = m_qsa as i32;
            let mut hqi = h_q as i32;
            let mut sqp = 0i32;
            let mut skp = ks as i32;
            let mut nki = nt as i32;
            let mut p2 = [
                &mut stp as *mut u64 as *mut c_void,
                &mut ptp as *mut u64 as *mut c_void,
                &mut oap as *mut u64 as *mut c_void,
                &mut map as *mut u64 as *mut c_void,
                &mut lap as *mut u64 as *mut c_void,
                &mut aop as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hqi as *mut i32 as *mut c_void,
                &mut sqp as *mut i32 as *mut c_void,
                &mut skp as *mut i32 as *mut c_void,
                &mut nki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_prefill_softmax_tile ABI.
            unsafe { k.qsa_prefill_softmax_tile.launch((m_qsa as u32, h_q as u32, 1), (256, 1, 1), 0, stream, &mut p2)? };

            for hkv in 0..h_kv {
                let hq0 = hkv * grp;
                cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_N, CUBLAS_OP_N, hd, m_qsa, nt, 1.0,
                    d_vt.as_device_ptr() + (hkv * nt * hd * 2) as u64, hd, 0,
                    d_pt.as_device_ptr() + (hq0 * m_qsa * nt * 2) as u64, nt, (m_qsa * nt) as i64,
                    1.0, d_oa.as_device_ptr() + (hq0 * m_qsa * hd * 4) as u64, CUDA_R_32F, hd, (m_qsa * hd) as i64, grp, stream,
                )?;
            }
        }
        let mut oap = d_oa.as_device_ptr();
        let mut lap = d_la.as_device_ptr();
        let mut gp = d_go.as_device_ptr();
        let mut ofp = d_pout.as_device_ptr();
        let mut mi = m_qsa as i32;
        let mut hqi = h_q as i32;
        let mut p3 = [
            &mut oap as *mut u64 as *mut c_void,
            &mut lap as *mut u64 as *mut c_void,
            &mut gp as *mut u64 as *mut c_void,
            &mut ofp as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut hqi as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_qsa_prefill_finish_gate ABI.
        unsafe { k.qsa_prefill_finish_gate.launch((m_qsa as u32, h_q as u32, 1), (256, 1, 1), 0, stream, &mut p3)? };

        let mut pout = vec![0.0f32; m_qsa * h_q * hd];
        d_pout.download_async(&mut pout, stream)?;
        stream.synchronize()?;
        for hq in 0..h_q {
            for i in 0..hd {
                let a = pout[(last_t * h_q + hq) * hd + i];
                let b = ao_gpu[hq * hd + i];
                if (a - b).abs() > 1e-2 {
                    return Err(format!("QSA prefill vs decode parity failed hq={hq} i={i} prefill={a} decode={b}"));
                }
            }
        }
    }

    verify_arch_kernels_extra(ctx, k, cublas, stream)
}

fn verify_arch_kernels_extra(
    ctx: &CudaContext,
    k: &Kernels,
    cublas: &ti_cuda::CublasHandle,
    stream: &CudaStream,
) -> Result<(), String> {
    let eps = 1e-6f32;
    {
        let n_rows = 32usize;
        let k_cols = 256usize;
        let rb = GgmlType::Q8_0.nbytes(k_cols).map_err(|e| e.to_string())?;
        let mut raw = vec![0u8; n_rows * rb];
        fill_pseudo_random_bytes(0x5050, &mut raw);
        sanitize_fp16_scales(GgmlType::Q8_0, &mut raw, k_cols);
        let n_blks = raw.len() / 34;
        let mut soa = vec![0u8; raw.len()];
        let (qs_all, d_all) = soa.split_at_mut(n_blks * 32);
        for b in 0..n_blks {
            let src = &raw[b * 34..(b + 1) * 34];
            d_all[b * 2..b * 2 + 2].copy_from_slice(&src[0..2]);
            qs_all[b * 32..(b + 1) * 32].copy_from_slice(&src[2..34]);
        }
        let mut x = vec![0.0f32; k_cols];
        for (i, v) in x.iter_mut().enumerate() {
            *v = (((i * 17 + 5) % 89) as f32 - 44.0) * 0.03;
        }
        let d_w = ctx.alloc_bytes(soa.len())?;
        d_w.upload_async(&soa, stream)?;
        let d_x = ctx.alloc_bytes(k_cols * 4)?;
        d_x.upload_async(&x, stream)?;
        let d_xq = ctx.alloc_bytes((k_cols / QK8_1) * Q8_1_BLOCK_BYTES)?;
        let d_y = ctx.alloc_bytes(n_rows * 4)?;
        let d_f16 = ctx.alloc_bytes(n_rows * k_cols * 2)?;
        {
            let mut xp = d_x.as_device_ptr();
            let mut qp = d_xq.as_device_ptr();
            let mut r = 1i32;
            let mut ki = k_cols as i32;
            let mut p0 = [
                &mut xp as *mut u64 as *mut c_void,
                &mut qp as *mut u64 as *mut c_void,
                &mut r as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            let mut wp = d_w.as_device_ptr();
            let mut yp = d_y.as_device_ptr();
            let mut ni = n_rows as i32;
            let mut p1 = [
                &mut wp as *mut u64 as *mut c_void,
                &mut qp as *mut u64 as *mut c_void,
                &mut yp as *mut u64 as *mut c_void,
                &mut r as *mut i32 as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            let mut dp = d_f16.as_device_ptr();
            let mut p2 = [
                &mut wp as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_quantize_q8_1, k_gemv_q8_0_soa_q8_1, k_dequant_q8_0_soa_f16 ABIs.
            unsafe {
                k.quantize_q8_1.launch((2, 1, 1), (128, 1, 1), 0, stream, &mut p0)?;
                k.gemv_q8_0_soa.launch((((n_rows + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p1)?;
                k.dequant_q8_0_soa_f16.launch((((n_blks + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p2)?;
            }
        }
        let mut y_gpu = vec![0.0f32; n_rows];
        let mut f16_gpu = vec![0u16; n_rows * k_cols];
        d_y.download_async(&mut y_gpu, stream)?;
        d_f16.download_async(&mut f16_gpu, stream)?;
        stream.synchronize()?;
        let mut row_f32 = vec![0.0f32; k_cols];
        let (mut en, mut ed) = (0.0f64, 1e-6f64);
        for r in 0..n_rows {
            dequantize_row_f32_any(GgmlType::Q8_0, &raw[r * rb..(r + 1) * rb], &mut row_f32);
            let mut acc = 0.0f64;
            for c in 0..k_cols {
                acc += row_f32[c] as f64 * x[c] as f64;
                let dq = f16_to_f32(f16_gpu[r * k_cols + c]);
                if (dq - row_f32[c]).abs() > 1e-2 * row_f32[c].abs().max(1.0) {
                    return Err(format!("Q8_0 SoA dequant parity failed r={r} c={c} gpu={dq} ref={}", row_f32[c]));
                }
            }
            let diff = y_gpu[r] as f64 - acc;
            en += diff * diff;
            ed += acc * acc;
        }
        if (en / ed).sqrt() > 0.02 {
            return Err(format!("Q8_0 SoA GEMV parity failed rel_err={:.5}", (en / ed).sqrt()));
        }
    }

    {
        let m = 6usize;
        let h_k = 2usize;
        let h_v = 4usize;
        let conv_ch = (2 * h_k + h_v) * 128;
        let mut qkv_in = vec![0.0f32; m * conv_ch];
        let mut conv_w = vec![0.0f32; conv_ch * 4];
        let mut beta_raw = vec![0.0f32; m * h_v];
        let mut alpha_raw = vec![0.0f32; m * h_v];
        let mut dt_bias = vec![0.0f32; h_v];
        let mut ssm_a = vec![0.0f32; h_v];
        let mut z_in = vec![0.0f32; m * h_v * 128];
        let mut ssm_norm = vec![0.0f32; 128];
        for i in 0..qkv_in.len() { qkv_in[i] = (((i * 19 + 3) % 59) as f32 - 29.0) * 0.04; }
        for i in 0..conv_w.len() { conv_w[i] = (((i * 13 + 7) % 41) as f32 - 20.0) * 0.03; }
        for i in 0..m * h_v {
            beta_raw[i] = (((i * 11 + 5) % 31) as f32 - 15.0) * 0.1;
            alpha_raw[i] = (((i * 7 + 3) % 29) as f32 - 14.0) * 0.1;
        }
        for h in 0..h_v { dt_bias[h] = -0.3 + 0.2 * h as f32; ssm_a[h] = -1.5 - 0.5 * h as f32; }
        for i in 0..z_in.len() { z_in[i] = (((i * 23 + 11) % 67) as f32 - 33.0) * 0.05; }
        for i in 0..128 { ssm_norm[i] = 0.8 + 0.03 * (i % 13) as f32; }

        let d_qi = ctx.alloc_bytes(qkv_in.len() * 4)?;
        let d_cw = ctx.alloc_bytes(conv_w.len() * 4)?;
        let d_cs = ctx.alloc_bytes(3 * conv_ch * 4)?;
        let d_qo = ctx.alloc_bytes(qkv_in.len() * 4)?;
        let d_br = ctx.alloc_bytes(beta_raw.len() * 4)?;
        let d_ar = ctx.alloc_bytes(alpha_raw.len() * 4)?;
        let d_db = ctx.alloc_bytes(dt_bias.len() * 4)?;
        let d_sa = ctx.alloc_bytes(ssm_a.len() * 4)?;
        let d_bo = ctx.alloc_bytes(beta_raw.len() * 4)?;
        let d_go = ctx.alloc_bytes(alpha_raw.len() * 4)?;
        let d_z = ctx.alloc_bytes(z_in.len() * 4)?;
        let d_sn = ctx.alloc_bytes(128 * 4)?;
        let d_gn = ctx.alloc_bytes(z_in.len() * 4)?;
        let d_gnq = ctx.alloc_bytes((z_in.len() / 32) * Q8_1_BLOCK_BYTES)?;
        d_qi.upload_async(&qkv_in, stream)?;
        d_cw.upload_async(&conv_w, stream)?;
        d_cs.memset_zero_async(0, 3 * conv_ch * 4, stream)?;
        d_br.upload_async(&beta_raw, stream)?;
        d_ar.upload_async(&alpha_raw, stream)?;
        d_db.upload_async(&dt_bias, stream)?;
        d_sa.upload_async(&ssm_a, stream)?;
        d_z.upload_async(&z_in, stream)?;
        d_sn.upload_async(&ssm_norm, stream)?;
        {
            let mut qi = d_qi.as_device_ptr();
            let mut cw = d_cw.as_device_ptr();
            let mut cs = d_cs.as_device_ptr();
            let mut qo = d_qo.as_device_ptr();
            let mut mi = m as i32;
            let mut cc = conv_ch as i32;
            let mut p1 = [
                &mut qi as *mut u64 as *mut c_void,
                &mut cw as *mut u64 as *mut c_void,
                &mut cs as *mut u64 as *mut c_void,
                &mut qo as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
            ];
            let mut br = d_br.as_device_ptr();
            let mut ar = d_ar.as_device_ptr();
            let mut db = d_db.as_device_ptr();
            let mut sa = d_sa.as_device_ptr();
            let mut bo = d_bo.as_device_ptr();
            let mut go = d_go.as_device_ptr();
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut ep = eps;
            let mut p2 = [
                &mut qo as *mut u64 as *mut c_void,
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
                &mut ep as *mut f32 as *mut c_void,
            ];
            let mut oi = d_z.as_device_ptr();
            let mut zi = d_z.as_device_ptr();
            let mut sn = d_sn.as_device_ptr();
            let mut yf = d_gn.as_device_ptr();
            let mut yq = d_gnq.as_device_ptr();
            let mut p3 = [
                &mut oi as *mut u64 as *mut c_void,
                &mut zi as *mut u64 as *mut c_void,
                &mut sn as *mut u64 as *mut c_void,
                &mut yf as *mut u64 as *mut c_void,
                &mut yq as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut ep as *mut f32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_{conv1d_silu,l2norm_qk_and_gates,gated_rmsnorm_q8_1} ABIs.
            unsafe {
                k.gdn_conv1d_silu.launch((((conv_ch + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p1)?;
                k.gdn_l2norm_qk_and_gates.launch(((2 * h_k + 1) as u32, m as u32, 1), (128, 1, 1), 0, stream, &mut p2)?;
                k.gdn_gated_rmsnorm_q8_1.launch(((m * h_v) as u32, 1, 1), (128, 1, 1), 0, stream, &mut p3)?;
            }
        }
        let mut qo_gpu = vec![0.0f32; m * conv_ch];
        let mut bo_gpu = vec![0.0f32; m * h_v];
        let mut go_gpu = vec![0.0f32; m * h_v];
        let mut gn_gpu = vec![0.0f32; m * h_v * 128];
        d_qo.download_async(&mut qo_gpu, stream)?;
        d_bo.download_async(&mut bo_gpu, stream)?;
        d_go.download_async(&mut go_gpu, stream)?;
        d_gn.download_async(&mut gn_gpu, stream)?;
        stream.synchronize()?;

        let mut qo_ref = vec![0.0f64; m * conv_ch];
        for ch in 0..conv_ch {
            let (mut s0, mut s1, mut s2) = (0.0f64, 0.0f64, 0.0f64);
            let w0 = conv_w[ch * 4] as f64;
            let w1 = conv_w[ch * 4 + 1] as f64;
            let w2 = conv_w[ch * 4 + 2] as f64;
            let w3 = conv_w[ch * 4 + 3] as f64;
            for t in 0..m {
                let x = qkv_in[t * conv_ch + ch] as f64;
                let c = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
                qo_ref[t * conv_ch + ch] = c / (1.0 + (-c).exp());
                s0 = s1;
                s1 = s2;
                s2 = x;
            }
        }
        for t in 0..m {
            for item in 0..2 * h_k {
                let base = t * conv_ch + item * 128;
                let mut ss = 0.0f64;
                for j in 0..128 { ss += qo_ref[base + j] * qo_ref[base + j]; }
                let inv = (ss + eps as f64).sqrt().recip();
                for j in 0..128 { qo_ref[base + j] *= inv; }
            }
            for hv in 0..h_v {
                let idx = t * h_v + hv;
                let b_ref = 1.0 / (1.0 + (-(beta_raw[idx] as f64)).exp());
                let a = alpha_raw[idx] as f64 + dt_bias[hv] as f64;
                let sp = if a > 20.0 { a } else { (1.0 + a.exp()).ln() };
                let g_ref = sp * ssm_a[hv] as f64;
                if (bo_gpu[idx] as f64 - b_ref).abs() > 1e-4 || (go_gpu[idx] as f64 - g_ref).abs() > 1e-4 {
                    return Err(format!("GDN gates parity failed idx={idx}"));
                }
            }
        }
        for i in 0..m * conv_ch {
            if (qo_gpu[i] as f64 - qo_ref[i]).abs() > 2e-4 {
                return Err(format!("GDN conv1d+l2norm parity failed i={i} gpu={} ref={}", qo_gpu[i], qo_ref[i]));
            }
        }
        for th in 0..m * h_v {
            let mut ss = 0.0f64;
            for j in 0..128 { let v = z_in[th * 128 + j] as f64; ss += v * v; }
            let inv = (ss / 128.0 + eps as f64).sqrt().recip();
            for j in 0..128 {
                let v = z_in[th * 128 + j] as f64;
                let sig = 1.0 / (1.0 + (-v).exp());
                let r = v * inv * ssm_norm[j] as f64 * sig;
                if (gn_gpu[th * 128 + j] as f64 - r).abs() > 2e-4 {
                    return Err(format!("GDN gated_rmsnorm parity failed th={th} j={j}"));
                }
            }
        }
    }

    {
        let m = 4usize;
        let d_dim = 256usize;
        let e_cnt = 512usize;
        let k_top = 10usize;
        let mut logits = vec![0.0f32; m * e_cnt];
        for t in 0..m {
            for e in 0..e_cnt {
                logits[t * e_cnt + e] = (((t * 131 + e * 37 + 17) % 1009) as f32 - 504.0) * 0.015;
            }
        }
        let d_lg = ctx.alloc_bytes(logits.len() * 4)?;
        let d_ids = ctx.alloc_bytes(m * k_top * 4)?;
        let d_wts = ctx.alloc_bytes(m * k_top * 4)?;
        d_lg.upload_async(&logits, stream)?;
        {
            let mut lp = d_lg.as_device_ptr();
            let mut ip = d_ids.as_device_ptr();
            let mut wp = d_wts.as_device_ptr();
            let mut mi = m as i32;
            let mut ei = e_cnt as i32;
            let mut ki = k_top as i32;
            let mut p = [
                &mut lp as *mut u64 as *mut c_void,
                &mut ip as *mut u64 as *mut c_void,
                &mut wp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ei as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_moe_route_softmax_topk ABI.
            unsafe { k.moe_route_softmax_topk.launch((m as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)? };
        }
        let mut ids_gpu = vec![0i32; m * k_top];
        let mut wts_gpu = vec![0.0f32; m * k_top];
        d_ids.download_async(&mut ids_gpu, stream)?;
        d_wts.download_async(&mut wts_gpu, stream)?;
        stream.synchronize()?;
        for t in 0..m {
            let row = &logits[t * e_cnt..(t + 1) * e_cnt];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let mut probs: Vec<(usize, f64)> = row.iter().enumerate().map(|(e, &v)| (e, (v as f64 - mx).exp())).collect();
            let s: f64 = probs.iter().map(|&(_, v)| v).sum();
            for p in &mut probs { p.1 /= s; }
            probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let wsum: f64 = probs[..k_top].iter().map(|&(_, v)| v).sum();
            for ki in 0..k_top {
                if ids_gpu[t * k_top + ki] as usize != probs[ki].0 {
                    return Err(format!("MoE route topk id mismatch t={t} k={ki}"));
                }
                let wr = probs[ki].1 / wsum;
                if (wts_gpu[t * k_top + ki] as f64 - wr).abs() > 1e-4 {
                    return Err(format!("MoE route topk wt mismatch t={t} k={ki}"));
                }
            }
        }

        let mut src_f32 = vec![0.0f32; m * d_dim];
        let mut dst_acc = vec![0.0f32; m * d_dim];
        for i in 0..m * d_dim {
            src_f32[i] = (((i * 17 + 3) % 79) as f32 - 39.0) * 0.04;
            dst_acc[i] = (((i * 29 + 11) % 61) as f32 - 30.0) * 0.02;
        }
        let g_ids = [2i32, 0i32, 3i32];
        let g_wts = [0.4f32, 0.25f32, 0.35f32];
        let d_src = ctx.alloc_bytes(m * d_dim * 4)?;
        let d_gid = ctx.alloc_bytes(g_ids.len() * 4)?;
        let d_gwt = ctx.alloc_bytes(g_wts.len() * 4)?;
        let d_gf16 = ctx.alloc_bytes(g_ids.len() * d_dim * 2)?;
        let d_dn = ctx.alloc_bytes(g_ids.len() * d_dim * 4)?;
        let d_acc = ctx.alloc_bytes(m * d_dim * 4)?;
        d_src.upload_async(&src_f32, stream)?;
        d_gid.upload_async(&g_ids, stream)?;
        d_gwt.upload_async(&g_wts, stream)?;
        d_acc.upload_async(&dst_acc, stream)?;
        let mut dn_vals = vec![0.0f32; g_ids.len() * d_dim];
        for i in 0..dn_vals.len() { dn_vals[i] = (((i * 13 + 7) % 53) as f32 - 26.0) * 0.05; }
        d_dn.upload_async(&dn_vals, stream)?;
        {
            let mut sp = d_src.as_device_ptr();
            let mut ip = d_gid.as_device_ptr();
            let mut fp = d_gf16.as_device_ptr();
            let mut mi = g_ids.len() as i32;
            let mut di = d_dim as i32;
            let mut p1 = [
                &mut sp as *mut u64 as *mut c_void,
                &mut ip as *mut u64 as *mut c_void,
                &mut fp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
            ];
            let mut dp = d_dn.as_device_ptr();
            let mut wp = d_gwt.as_device_ptr();
            let mut ap = d_acc.as_device_ptr();
            let mut p2 = [
                &mut dp as *mut u64 as *mut c_void,
                &mut ip as *mut u64 as *mut c_void,
                &mut wp as *mut u64 as *mut c_void,
                &mut ap as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
            ];
            let gx = (((g_ids.len() * (d_dim / 4)) + 255) / 256) as u32;
            // SAFETY: Argument types match k_gather_rows_f32_to_f16 and k_scatter_add_rows_f32 ABIs.
            unsafe {
                k.gather_rows_f32_to_f16.launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut p1)?;
                k.scatter_add_rows_f32.launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut p2)?;
            }
        }
        let mut gf16_gpu = vec![0u16; g_ids.len() * d_dim];
        let mut acc_gpu = vec![0.0f32; m * d_dim];
        d_gf16.download_async(&mut gf16_gpu, stream)?;
        d_acc.download_async(&mut acc_gpu, stream)?;
        stream.synchronize()?;
        let mut acc_ref = dst_acc.clone();
        for (r, &t) in g_ids.iter().enumerate() {
            let tu = t as usize;
            for j in 0..d_dim {
                let got = f16_to_f32(gf16_gpu[r * d_dim + j]);
                let exp = f16_to_f32(f32_to_f16(src_f32[tu * d_dim + j]));
                if (got - exp).abs() > 1e-4 {
                    return Err(format!("gather_rows_f32_to_f16 mismatch r={r} j={j}"));
                }
                acc_ref[tu * d_dim + j] += dn_vals[r * d_dim + j] * g_wts[r];
            }
        }
        for i in 0..m * d_dim {
            if (acc_gpu[i] - acc_ref[i]).abs() > 1e-4 {
                return Err(format!("scatter_add_rows_f32 mismatch i={i} gpu={} ref={}", acc_gpu[i], acc_ref[i]));
            }
        }
    }

    {
        let m_idx = 12usize;
        let n_rot = 64usize;
        let theta = 10_000_000.0f32;
        let mut qi_raw = vec![0.0f32; m_idx * 512];
        let mut ki_raw = vec![0.0f32; m_idx * 128];
        let mut iqn = vec![0.0f32; 128];
        let mut ikn = vec![0.0f32; 128];
        for i in 0..qi_raw.len() { qi_raw[i] = (((i * 23 + 5) % 67) as f32 - 33.0) * 0.04; }
        for i in 0..ki_raw.len() { ki_raw[i] = (((i * 19 + 11) % 61) as f32 - 30.0) * 0.04; }
        for i in 0..128 { iqn[i] = 0.85 + 0.02 * (i % 13) as f32; ikn[i] = 1.05 - 0.015 * (i % 11) as f32; }
        let d_qir = ctx.alloc_bytes(qi_raw.len() * 4)?;
        let d_kir = ctx.alloc_bytes(ki_raw.len() * 4)?;
        let d_iqn = ctx.alloc_bytes(128 * 4)?;
        let d_ikn = ctx.alloc_bytes(128 * 4)?;
        let d_ring = ctx.alloc_bytes(4 * 128 * 4)?;
        let d_pool = ctx.alloc_bytes((m_idx / 4) * 128 * 2)?;
        let d_qio = ctx.alloc_bytes(qi_raw.len() * 4)?;
        let d_sc = ctx.alloc_bytes((m_idx / 4) * 4)?;
        d_qir.upload_async(&qi_raw, stream)?;
        d_kir.upload_async(&ki_raw, stream)?;
        d_iqn.upload_async(&iqn, stream)?;
        d_ikn.upload_async(&ikn, stream)?;
        d_ring.memset_zero_async(0, 4 * 128 * 4, stream)?;
        {
            let mut qir = d_qir.as_device_ptr();
            let mut kir = d_kir.as_device_ptr();
            let mut qn = d_iqn.as_device_ptr();
            let mut kn = d_ikn.as_device_ptr();
            let mut rg = d_ring.as_device_ptr();
            let mut pl = d_pool.as_device_ptr();
            let mut qo = d_qio.as_device_ptr();
            let mut mi = m_idx as i32;
            let mut sp = 0i32;
            let mut nr = n_rot as i32;
            let mut th = theta;
            let mut ep = eps;
            let mut neox = 1i32;
            let mut p1 = [
                &mut qir as *mut u64 as *mut c_void,
                &mut kir as *mut u64 as *mut c_void,
                &mut qn as *mut u64 as *mut c_void,
                &mut kn as *mut u64 as *mut c_void,
                &mut rg as *mut u64 as *mut c_void,
                &mut pl as *mut u64 as *mut c_void,
                &mut qo as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut sp as *mut i32 as *mut c_void,
                &mut nr as *mut i32 as *mut c_void,
                &mut th as *mut f32 as *mut c_void,
                &mut ep as *mut f32 as *mut c_void,
                &mut neox as *mut i32 as *mut c_void,
            ];
            let mut qlast = qo + ((m_idx - 1) * 512 * 4) as u64;
            let mut sc = d_sc.as_device_ptr();
            let mut nb = (m_idx / 4) as i32;
            let mut qp = (m_idx - 1) as i32;
            let mut p2 = [
                &mut qlast as *mut u64 as *mut c_void,
                &mut pl as *mut u64 as *mut c_void,
                &mut sc as *mut u64 as *mut c_void,
                &mut nb as *mut i32 as *mut c_void,
                &mut qp as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_prep_q_and_pool_k and k_qsa_idx_score_blocks ABIs.
            unsafe {
                k.qsa_idx_prep_q_and_pool_k.launch((5, m_idx as u32, 1), (128, 1, 1), 0, stream, &mut p1)?;
                k.qsa_idx_score_blocks.launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p2)?;
            }
        }
        let mut sc_gpu = vec![0.0f32; m_idx / 4];
        d_sc.download_async(&mut sc_gpu, stream)?;
        stream.synchronize()?;
        let norm_rope128 = |v: &[f64], nw: &[f32], pos: usize| -> Vec<f64> {
            let ss: f64 = v.iter().map(|&x| x * x).sum();
            let inv = (ss / 128.0 + eps as f64).sqrt().recip();
            let mut tmp = vec![0.0f64; 128];
            for i in 0..128 { tmp[i] = v[i] * inv * nw[i] as f64; }
            let mut out = tmp.clone();
            let half = n_rot / 2;
            for p in 0..half {
                let freq = (theta as f64).powf(-2.0 * p as f64 / n_rot as f64);
                let (s, c) = ((pos as f64) * freq).sin_cos();
                out[p] = tmp[p] * c - tmp[p + half] * s;
                out[p + half] = tmp[p] * s + tmp[p + half] * c;
            }
            out
        };
        let mut q_heads = Vec::with_capacity(4);
        for h in 0..4 {
            let v: Vec<f64> = qi_raw[(m_idx - 1) * 512 + h * 128..(m_idx - 1) * 512 + (h + 1) * 128]
                .iter().map(|&x| x as f64).collect();
            q_heads.push(norm_rope128(&v, &iqn, m_idx - 1));
        }
        for b in 0..m_idx / 4 {
            let mut mean_k = vec![0.0f64; 128];
            for s in 0..4 {
                for j in 0..128 { mean_k[j] += 0.25 * ki_raw[(b * 4 + s) * 128 + j] as f64; }
            }
            let kp = norm_rope128(&mean_k, &ikn, b * 4);
            let mut ref_sc = 0.0f64;
            for qh in &q_heads {
                let d: f64 = qh.iter().zip(kp.iter()).map(|(&a, &b)| a * b).sum();
                if d > 0.0 { ref_sc += d; }
            }
            if (sc_gpu[b] as f64 - ref_sc).abs() > 2e-2 * ref_sc.abs().max(1.0) {
                return Err(format!("QSA idx score_blocks mismatch b={b} gpu={} ref={ref_sc}", sc_gpu[b]));
            }
        }

        let n_kv = 5003usize;
        let q_pos = n_kv - 1;
        let n_blocks = n_kv / 4;
        let k_blk = 512usize;
        let mut scores = vec![0.0f32; n_blocks];
        for b in 0..n_blocks {
            scores[b] = (((b * 7919 + 104729) % 10007) as f32) * 0.001;
        }
        let d_sa = ctx.alloc_bytes(n_blocks * 4)?;
        let d_sb = ctx.alloc_bytes(n_blocks * 4)?;
        let d_ia = ctx.alloc_bytes(n_blocks * 4)?;
        let d_ib = ctx.alloc_bytes(n_blocks * 4)?;
        let d_cells = ctx.alloc_bytes((k_blk * 4 + 3) * 4)?;
        d_sa.upload_async(&scores, stream)?;
        {
            let n_segs = (n_blocks + 1023) / 1024;
            let mut isc = d_sa.as_device_ptr();
            let mut iid = 0u64;
            let mut osc = d_sb.as_device_ptr();
            let mut oid = d_ib.as_device_ptr();
            let mut ni = n_blocks as i32;
            let mut kpc = k_blk as i32;
            let mut p1 = [
                &mut isc as *mut u64 as *mut c_void,
                &mut iid as *mut u64 as *mut c_void,
                &mut osc as *mut u64 as *mut c_void,
                &mut oid as *mut u64 as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
                &mut kpc as *mut i32 as *mut c_void,
            ];
            let mut ni2 = (n_segs * k_blk) as i32;
            let mut oc = d_cells.as_device_ptr();
            let mut qp = q_pos as i32;
            let mut p2 = [
                &mut osc as *mut u64 as *mut c_void,
                &mut oid as *mut u64 as *mut c_void,
                &mut oc as *mut u64 as *mut c_void,
                &mut ni2 as *mut i32 as *mut c_void,
                &mut kpc as *mut i32 as *mut c_void,
                &mut qp as *mut i32 as *mut c_void,
            ];
            let _ = d_ia.as_device_ptr();
            // SAFETY: Argument types match k_qsa_idx_topk_pass1 and k_qsa_idx_topk_expand ABIs.
            unsafe {
                k.qsa_idx_topk_pass1.launch((n_segs as u32, 1, 1), (256, 1, 1), 0, stream, &mut p1)?;
                k.qsa_idx_topk_expand.launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p2)?;
            }
        }
        let mut cells_gpu = vec![0i32; k_blk * 4 + 3];
        d_cells.download_async(&mut cells_gpu, stream)?;
        stream.synchronize()?;
        let mut ref_blks: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
        ref_blks.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for i in 0..k_blk {
            let b = ref_blks[i].0 as i32;
            for j in 0..4 {
                if cells_gpu[i * 4 + j] != b * 4 + j as i32 {
                    return Err(format!("QSA idx topk mismatch i={i} j={j} got={} exp={}", cells_gpu[i * 4 + j], b * 4 + j as i32));
                }
            }
        }
        if cells_gpu[k_blk * 4] != 5000 || cells_gpu[k_blk * 4 + 1] != 5001 || cells_gpu[k_blk * 4 + 2] != 5002 {
            return Err(format!("QSA idx tail cells mismatch: {:?}", &cells_gpu[k_blk * 4..]));
        }
    }

    {
        for &(n_rows, k_cols, m_batch) in &[(320usize, 256usize, 1usize), (48usize, 260usize, 3usize)] {
            let mut w_bf16 = vec![0u16; n_rows * k_cols];
            let mut x_f32 = vec![0.0f32; m_batch * k_cols];
            for (i, w) in w_bf16.iter_mut().enumerate() {
                let v = (((i * 29 + 7) % 97) as f32 - 48.0) * 0.025;
                *w = (v.to_bits() >> 16) as u16;
            }
            for (i, v) in x_f32.iter_mut().enumerate() {
                *v = (((i * 19 + 3) % 73) as f32 - 36.0) * 0.03;
            }
            let d_w = ctx.alloc_bytes(w_bf16.len() * 2)?;
            let d_x = ctx.alloc_bytes(x_f32.len() * 4)?;
            let d_y = ctx.alloc_bytes(m_batch * n_rows * 4)?;
            d_w.upload_async(&w_bf16, stream)?;
            d_x.upload_async(&x_f32, stream)?;
            {
                let mut wp = d_w.as_device_ptr();
                let mut xp = d_x.as_device_ptr();
                let mut yp = d_y.as_device_ptr();
                let mut mi = m_batch as i32;
                let mut ni = n_rows as i32;
                let mut ki = k_cols as i32;
                let mut p = [
                    &mut wp as *mut u64 as *mut c_void,
                    &mut xp as *mut u64 as *mut c_void,
                    &mut yp as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                let gx = ((n_rows + 3) / 4) as u32;
                // SAFETY: Argument types and grid match k_gemv_bf16_f32 ABI (4 warps = 4 rows/CTA).
                unsafe { k.gemv_bf16.launch((gx, 1, 1), (128, 1, 1), 0, stream, &mut p)? };
            }
            let mut y_gpu = vec![0.0f32; m_batch * n_rows];
            d_y.download_async(&mut y_gpu, stream)?;
            stream.synchronize()?;
            for t in 0..m_batch {
                for r in 0..n_rows {
                    let mut acc = 0.0f64;
                    for c in 0..k_cols {
                        let wv = f32::from_bits((w_bf16[r * k_cols + c] as u32) << 16) as f64;
                        acc += wv * x_f32[t * k_cols + c] as f64;
                    }
                    let got = y_gpu[t * n_rows + r] as f64;
                    if (got - acc).abs() > 1e-3 * acc.abs().max(1.0) {
                        return Err(format!("BF16 GEMV parity failed N={n_rows} K={k_cols} M={m_batch} t={t} r={r} gpu={got} ref={acc}"));
                    }
                }
            }
        }

        let n_sw = 643usize;
        let mut g_in = vec![0.0f32; n_sw];
        let mut u_in = vec![0.0f32; n_sw];
        for i in 0..n_sw {
            g_in[i] = (((i * 31 + 5) % 83) as f32 - 41.0) * 0.08;
            u_in[i] = (((i * 17 + 13) % 71) as f32 - 35.0) * 0.05;
        }
        let d_g = ctx.alloc_bytes(n_sw * 4)?;
        let d_u = ctx.alloc_bytes(n_sw * 4)?;
        let d_o = ctx.alloc_bytes(n_sw * 2)?;
        d_g.upload_async(&g_in, stream)?;
        d_u.upload_async(&u_in, stream)?;
        {
            let mut gp = d_g.as_device_ptr();
            let mut up = d_u.as_device_ptr();
            let mut op = d_o.as_device_ptr();
            let mut ni = n_sw as i32;
            let mut p = [
                &mut gp as *mut u64 as *mut c_void,
                &mut up as *mut u64 as *mut c_void,
                &mut op as *mut u64 as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
            ];
            let gx = ((((n_sw + 3) / 4) + 255) / 256) as u32;
            // SAFETY: Argument types match k_swiglu_f32_to_f16 ABI.
            unsafe { k.swiglu_f32_to_f16.launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut p)? };
        }
        let mut out_f16 = vec![0u16; n_sw];
        d_o.download_async(&mut out_f16, stream)?;
        stream.synchronize()?;
        for i in 0..n_sw {
            let g = g_in[i] as f64;
            let exp = ((g / (1.0 + (-g).exp())) * u_in[i] as f64) as f32;
            let ref_h = f16_to_f32(f32_to_f16(exp));
            let got = f16_to_f32(out_f16[i]);
            if (got - ref_h).abs() > 2e-3 * ref_h.abs().max(1.0) {
                return Err(format!("swiglu_f32_to_f16 parity failed i={i} gpu={got} ref={ref_h}"));
            }
        }
    }

    {
        for &(case_id, n_rows, k_cols) in &[(0usize, 320usize, 1024usize), (1, 256, 320), (2, 48, 260)] {
            let mut w_bf16 = vec![0u16; n_rows * k_cols];
            let mut x_f32 = vec![0.0f32; k_cols];
            for (i, w) in w_bf16.iter_mut().enumerate() {
                let v = (((i * 31 + 11) % 97) as f32 - 48.0) * 0.02;
                *w = (v.to_bits() >> 16) as u16;
            }
            for (i, v) in x_f32.iter_mut().enumerate() {
                *v = (((i * 19 + 5) % 79) as f32 - 39.0) * 0.025;
            }
            let d_w = ctx.alloc_bytes(w_bf16.len() * 2)?;
            let d_x = ctx.alloc_bytes(x_f32.len() * 4)?;
            let d_y = ctx.alloc_bytes(n_rows * 4)?;
            d_w.upload_async(&w_bf16, stream)?;
            d_x.upload_async(&x_f32, stream)?;
            let mut wp = d_w.as_device_ptr();
            let mut xp = d_x.as_device_ptr();
            let mut yp = d_y.as_device_ptr();
            let mut ni = n_rows as i32;
            let mut ki = k_cols as i32;
            let mut p = [
                &mut wp as *mut u64 as *mut c_void,
                &mut xp as *mut u64 as *mut c_void,
                &mut yp as *mut u64 as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            match case_id {
                0 => {
                    // SAFETY: Argument types and alignment match k_gemv_bf16_f32_m1_row1 ABI.
                    unsafe { k.gemv_bf16_m1_row1.launch((n_rows as u32, 1, 1), (128, 1, 1), 0, stream, &mut p)? };
                }
                1 => {
                    // SAFETY: Argument types and alignment match k_gemv_bf16_f32_m1_sub8 ABI.
                    unsafe { k.gemv_bf16_m1_sub8.launch((((n_rows + 15) / 16) as u32, 1, 1), (128, 1, 1), 0, stream, &mut p)? };
                }
                _ => {
                    // SAFETY: Argument types match k_gemv_bf16_f32_m1_w4 ABI.
                    unsafe { k.gemv_bf16_m1_w4.launch((((n_rows + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, stream, &mut p)? };
                }
            }
            let mut y_gpu = vec![0.0f32; n_rows];
            d_y.download_async(&mut y_gpu, stream)?;
            stream.synchronize()?;
            for r in 0..n_rows {
                let mut acc = 0.0f64;
                for c in 0..k_cols {
                    let wv = f32::from_bits((w_bf16[r * k_cols + c] as u32) << 16) as f64;
                    acc += wv * x_f32[c] as f64;
                }
                let got = y_gpu[r] as f64;
                if (got - acc).abs() > 1e-3 * acc.abs().max(1.0) {
                    return Err(format!("BF16 m1 case={case_id} parity failed r={r} gpu={got} ref={acc}"));
                }
            }
        }

        let n_rows = 35usize;
        let k_cols = 512usize;
        let mut x_f32 = vec![0.0f32; k_cols];
        for (i, v) in x_f32.iter_mut().enumerate() {
            *v = (((i * 23 + 7) % 83) as f32 - 41.0) * 0.03;
        }
        let d_x = ctx.alloc_bytes(k_cols * 4)?;
        let d_xq8 = ctx.alloc_bytes((k_cols / 32) * Q8_1_BLOCK_BYTES)?;
        d_x.upload_async(&x_f32, stream)?;
        {
            let mut xp = d_x.as_device_ptr();
            let mut qp = d_xq8.as_device_ptr();
            let mut ri = 1i32;
            let mut ki = k_cols as i32;
            let mut p = [
                &mut xp as *mut u64 as *mut c_void,
                &mut qp as *mut u64 as *mut c_void,
                &mut ri as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_quantize_q8_1 ABI.
            unsafe { k.quantize_q8_1.launch((((k_cols / 32 + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, stream, &mut p)? };
        }
        let d_y_ref = ctx.alloc_bytes(n_rows * 4)?;
        let d_y_m1 = ctx.alloc_bytes(n_rows * 4)?;
        for &(ty, seed) in &[
            (GgmlType::Q6_K, 0x6101u64),
            (GgmlType::Q5_K, 0x5101u64),
            (GgmlType::Q4_K, 0x4101u64),
            (GgmlType::IQ4_XS, 0x4201u64),
            (GgmlType::Q2_0, 0x2201u64),
        ] {
            let rb = ty.nbytes(k_cols).map_err(|e| e.to_string())?;
            let mut raw = vec![0u8; n_rows * rb];
            fill_pseudo_random_bytes(seed, &mut raw);
            sanitize_fp16_scales(ty, &mut raw, k_cols);
            let d_w = ctx.alloc_bytes(raw.len())?;
            d_w.upload_async(&raw, stream)?;
            let mut wp = d_w.as_device_ptr();
            let mut qp = d_xq8.as_device_ptr();
            let mut yrp = d_y_ref.as_device_ptr();
            let mut ymp = d_y_m1.as_device_ptr();
            let mut mi = 1i32;
            let mut ni = n_rows as i32;
            let mut ki = k_cols as i32;
            let mut p_ref = [
                &mut wp as *mut u64 as *mut c_void,
                &mut qp as *mut u64 as *mut c_void,
                &mut yrp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            let (f_ref, f_m1) = match ty {
                GgmlType::Q6_K => (&k.gemv_q6_k, &k.gemv_q6_k_m1),
                GgmlType::Q5_K => (&k.gemv_q5_k, &k.gemv_q5_k_m1),
                GgmlType::Q4_K => (&k.gemv_q4_k, &k.gemv_q4_k_m1),
                GgmlType::IQ4_XS => (&k.gemv_iq4_xs, &k.gemv_iq4_xs_m1),
                GgmlType::Q2_0 => (&k.gemv_q2_0, &k.gemv_q2_0_m1),
                _ => unreachable!(),
            };
            // SAFETY: Argument types match k_gemv_*_q8_1 ABI.
            unsafe { f_ref.launch((((n_rows + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p_ref)? };
            let mut p_m1 = [
                &mut wp as *mut u64 as *mut c_void,
                &mut qp as *mut u64 as *mut c_void,
                &mut ymp as *mut u64 as *mut c_void,
                &mut ni as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gemv_*_q8_1_m1 ABI.
            unsafe { f_m1.launch((((n_rows + 15) / 16) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p_m1)? };
            let mut y_ref = vec![0.0f32; n_rows];
            let mut y_m1 = vec![0.0f32; n_rows];
            d_y_ref.download_async(&mut y_ref, stream)?;
            d_y_m1.download_async(&mut y_m1, stream)?;
            stream.synchronize()?;
            for r in 0..n_rows {
                let diff = (y_ref[r] - y_m1[r]).abs();
                if diff > 1e-4 * y_ref[r].abs().max(1.0) {
                    return Err(format!("{ty:?} m1 parity failed r={r} m1={} ref={}", y_m1[r], y_ref[r]));
                }
            }
        }
    }

    {
        let e_n = 512usize;
        let k_top = 10usize;
        let m_r = 2usize;
        let mut r_logits = vec![0.0f32; m_r * e_n];
        for t in 0..m_r {
            for e in 0..e_n {
                r_logits[t * e_n + e] = (((t * 53 + e * 37 + 13) % 97) as f32 - 48.0) * 0.05;
            }
        }
        let d_rl = ctx.alloc_bytes(r_logits.len() * 4)?;
        let d_ids = ctx.alloc_bytes(m_r * k_top * 4)?;
        let d_wts = ctx.alloc_bytes(m_r * k_top * 4)?;
        d_rl.upload_async(&r_logits, stream)?;
        {
            let mut lp = d_rl.as_device_ptr();
            let mut ip = d_ids.as_device_ptr();
            let mut wp = d_wts.as_device_ptr();
            let mut mi = m_r as i32;
            let mut ei = e_n as i32;
            let mut ki = k_top as i32;
            let mut p = [
                &mut lp as *mut u64 as *mut c_void,
                &mut ip as *mut u64 as *mut c_void,
                &mut wp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ei as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_moe_route_softmax_topk ABI.
            unsafe { k.moe_route_softmax_topk.launch((m_r as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)? };
        }
        let mut g_ids = vec![0i32; m_r * k_top];
        let mut g_wts = vec![0.0f32; m_r * k_top];
        d_ids.download_async(&mut g_ids, stream)?;
        d_wts.download_async(&mut g_wts, stream)?;
        stream.synchronize()?;
        for t in 0..m_r {
            let row = &r_logits[t * e_n..(t + 1) * e_n];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|&x| (x - mx).exp()).collect();
            let esum: f32 = exps.iter().sum();
            let mut pairs: Vec<(f32, usize)> = exps.iter().enumerate().map(|(i, &v)| (v / esum, i)).collect();
            pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let wsum: f32 = pairs[..k_top].iter().map(|p| p.0).sum();
            for j in 0..k_top {
                if g_ids[t * k_top + j] != pairs[j].1 as i32 {
                    return Err(format!("moe_route topk id mismatch t={t} j={j} gpu={} ref={}", g_ids[t * k_top + j], pairs[j].1));
                }
                let ref_w = pairs[j].0 / wsum;
                if (g_wts[t * k_top + j] - ref_w).abs() > 1e-4 {
                    return Err(format!("moe_route topk wt mismatch t={t} j={j} gpu={} ref={ref_w}", g_wts[t * k_top + j]));
                }
            }
        }
    }

    {
        let n_kv = 5003usize;
        let g_m = 16usize;
        let start_pos = n_kv - g_m;
        let n_blocks = n_kv / 4;
        let k_blk = 512usize;
        let h_q = 8usize;
        let h_kv = 2usize;
        let hd = 256usize;
        let grp = h_q / h_kv;
        let q_rot_dim = h_q * hd;

        let mut k_pool_h = vec![0u16; n_blocks * 128];
        for (i, v) in k_pool_h.iter_mut().enumerate() {
            let f = (((i * 29 + 7) % 101) as f32 - 50.0) * 0.015;
            *v = f32_to_f16(f);
        }
        let mut q_idx_h = vec![0.0f32; g_m * 512];
        for (i, v) in q_idx_h.iter_mut().enumerate() {
            *v = (((i * 19 + 11) % 89) as f32 - 44.0) * 0.02;
        }
        let mut q_rot_h = vec![0.0f32; g_m * q_rot_dim];
        let mut gate_h = vec![0.0f32; g_m * q_rot_dim];
        for i in 0..q_rot_h.len() {
            q_rot_h[i] = (((i * 17 + 3) % 73) as f32 - 36.0) * 0.008;
            gate_h[i] = (((i * 23 + 9) % 67) as f32 - 33.0) * 0.04;
        }
        let row_stride = h_kv * 2 * 272;
        let mut kv_raw = vec![0u8; n_kv * row_stride];
        for pos in 0..n_kv {
            for hkv in 0..h_kv {
                for is_v in 0..2usize {
                    let base = pos * row_stride + (is_v * h_kv + hkv) * 272;
                    for b in 0..8usize {
                        let scale = 0.002f32 * (1.0 + ((pos * 7 + hkv * 13 + is_v * 5 + b) % 9) as f32 * 0.1);
                        let dh = f32_to_f16(scale).to_le_bytes();
                        kv_raw[base + b * 34] = dh[0];
                        kv_raw[base + b * 34 + 1] = dh[1];
                        for j in 0..32usize {
                            let qv = (((pos * 31 + hkv * 17 + is_v * 11 + b * 19 + j * 13) % 199) as i32 - 99) as i8;
                            kv_raw[base + b * 34 + 2 + j] = qv as u8;
                        }
                    }
                }
            }
        }

        let d_kv = ctx.alloc_bytes(kv_raw.len())?;
        let d_kpool = ctx.alloc_bytes(k_pool_h.len() * 2)?;
        let d_qidx = ctx.alloc_bytes(q_idx_h.len() * 4)?;
        let d_qrot = ctx.alloc_bytes(q_rot_h.len() * 4)?;
        let d_gate = ctx.alloc_bytes(gate_h.len() * 4)?;
        d_kv.upload_async(&kv_raw, stream)?;
        d_kpool.upload_async(&k_pool_h, stream)?;
        d_qidx.upload_async(&q_idx_h, stream)?;
        d_qrot.upload_async(&q_rot_h, stream)?;
        d_gate.upload_async(&gate_h, stream)?;

        let max_pass1 = (((n_blocks + 1023) / 1024) * k_blk).max(1024);
        let d_sc_a = ctx.alloc_bytes(8 * n_blocks * 4)?;
        let d_sc_b = ctx.alloc_bytes(8 * max_pass1 * 4)?;
        let d_id_a = ctx.alloc_bytes(8 * max_pass1 * 4)?;
        let d_id_b = ctx.alloc_bytes(8 * max_pass1 * 4)?;
        let d_gblks = ctx.alloc_bytes(g_m * k_blk * 4)?;

        for sub_q in (0..g_m).step_by(8) {
            let sub_m = (g_m - sub_q).min(8);
            {
                let mut qp = d_qidx.as_device_ptr() + (sub_q * 512 * 4) as u64;
                let mut kp = d_kpool.as_device_ptr();
                let mut so = d_sc_a.as_device_ptr();
                let mut nqi = sub_m as i32;
                let mut nbi = n_blocks as i32;
                let mut sqp = (start_pos + sub_q) as i32;
                let mut p = [
                    &mut qp as *mut u64 as *mut c_void,
                    &mut kp as *mut u64 as *mut c_void,
                    &mut so as *mut u64 as *mut c_void,
                    &mut nqi as *mut i32 as *mut c_void,
                    &mut nbi as *mut i32 as *mut c_void,
                    &mut sqp as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_idx_score_blocks_batch ABI.
                unsafe { k.qsa_idx_score_blocks_batch.launch((((n_blocks + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)? };
            }
            let mut cur_n = n_blocks;
            let mut cur_stride = n_blocks;
            let mut cur_sc = d_sc_a.as_device_ptr();
            let mut cur_id = 0u64;
            let mut next_sc = d_sc_b.as_device_ptr();
            let mut next_id = d_id_b.as_device_ptr();
            while cur_n > 1024 {
                let n_segs = (cur_n + 1023) / 1024;
                let next_n = n_segs * k_blk;
                let mut isc = cur_sc;
                let mut iid = cur_id;
                let mut osc = next_sc;
                let mut oid = next_id;
                let mut ni = cur_n as i32;
                let mut ist = cur_stride as i32;
                let mut kpc = k_blk as i32;
                let mut ost = next_n as i32;
                let mut p = [
                    &mut isc as *mut u64 as *mut c_void,
                    &mut iid as *mut u64 as *mut c_void,
                    &mut osc as *mut u64 as *mut c_void,
                    &mut oid as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ist as *mut i32 as *mut c_void,
                    &mut kpc as *mut i32 as *mut c_void,
                    &mut ost as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_idx_topk_pass1_batch ABI.
                unsafe { k.qsa_idx_topk_pass1_batch.launch((n_segs as u32, sub_m as u32, 1), (256, 1, 1), 0, stream, &mut p)? };
                cur_n = next_n;
                cur_stride = next_n;
                let prev_sc = cur_sc;
                let prev_id = if cur_id == 0 { d_id_a.as_device_ptr() } else { cur_id };
                cur_sc = next_sc;
                cur_id = next_id;
                next_sc = prev_sc;
                next_id = prev_id;
            }
            {
                let mut isc = cur_sc;
                let mut iid = cur_id;
                let mut ob = d_gblks.as_device_ptr() + (sub_q * k_blk * 4) as u64;
                let mut ni = cur_n as i32;
                let mut ist = cur_stride as i32;
                let mut kb = k_blk as i32;
                let mut p = [
                    &mut isc as *mut u64 as *mut c_void,
                    &mut iid as *mut u64 as *mut c_void,
                    &mut ob as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut ist as *mut i32 as *mut c_void,
                    &mut kb as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_idx_topk_blks_batch ABI.
                unsafe { k.qsa_idx_topk_blks_batch.launch((1, sub_m as u32, 1), (256, 1, 1), 0, stream, &mut p)? };
            }
        }
        let mut gblks_h = vec![0i32; g_m * k_blk];
        d_gblks.download_async(&mut gblks_h, stream)?;
        stream.synchronize()?;

        let mut stamp = vec![0u32; n_blocks + 2];
        let mut pos_map = vec![0usize; n_blocks + 2];
        let mut union_blks: Vec<i32> = Vec::new();
        let mut union_masks: Vec<u32> = Vec::new();
        for qi in 0..g_m {
            let qbit = 1u32 << qi;
            for &b_raw in &gblks_h[qi * k_blk..(qi + 1) * k_blk] {
                if b_raw < 0 {
                    continue;
                }
                let b = b_raw as usize;
                if stamp[b] == 0 {
                    stamp[b] = 1;
                    pos_map[b] = union_blks.len();
                    union_blks.push(b_raw);
                    union_masks.extend_from_slice(&[0u32; 4]);
                }
                let base = pos_map[b] * 4;
                for sub in 0..4 {
                    union_masks[base + sub] |= qbit;
                }
            }
            let q_pos = start_pos + qi;
            let tail_start = (q_pos + 1) & !3;
            if tail_start <= q_pos {
                let tb = tail_start >> 2;
                if stamp[tb] == 0 {
                    stamp[tb] = 1;
                    pos_map[tb] = union_blks.len();
                    union_blks.push(tb as i32);
                    union_masks.extend_from_slice(&[0u32; 4]);
                }
                let base = pos_map[tb] * 4;
                for c in tail_start..=q_pos {
                    union_masks[base + (c & 3)] |= qbit;
                }
            }
        }
        let u_cnt = union_blks.len();
        let d_ub = ctx.alloc_bytes(u_cnt * 4)?;
        let d_um = ctx.alloc_bytes(u_cnt * 16)?;
        d_ub.upload_async(&union_blks, stream)?;
        d_um.upload_async(&union_masks, stream)?;

        let d_qf16 = ctx.alloc_bytes(g_m * q_rot_dim * 2)?;
        {
            let mut s_p = d_qrot.as_device_ptr();
            let mut d_p = d_qf16.as_device_ptr();
            let mut n_p = (g_m * q_rot_dim) as i32;
            let mut pf = [
                &mut s_p as *mut u64 as *mut c_void,
                &mut d_p as *mut u64 as *mut c_void,
                &mut n_p as *mut i32 as *mut c_void,
            ];
            let gx = ((((g_m * q_rot_dim + 3) / 4) + 255) / 256) as u32;
            // SAFETY: Argument types match k_f32_to_f16 ABI.
            unsafe { k.f32_to_f16.launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut pf)? };
        }
        let d_kt = ctx.alloc_bytes(h_kv * 256 * hd * 2)?;
        let d_vt = ctx.alloc_bytes(h_kv * 256 * hd * 2)?;
        let d_st = ctx.alloc_bytes(h_q * g_m * 256 * 4)?;
        let d_pt = ctx.alloc_bytes(h_q * g_m * 256 * 2)?;
        let d_oa = ctx.alloc_bytes(h_q * g_m * hd * 4)?;
        let d_ma = ctx.alloc_bytes(h_q * g_m * 4)?;
        let d_la = ctx.alloc_bytes(h_q * g_m * 4)?;
        let d_bout = ctx.alloc_bytes(g_m * q_rot_dim * 4)?;
        d_oa.memset_zero_async(0, h_q * g_m * hd * 4, stream)?;
        d_la.memset_zero_async(0, h_q * g_m * 4, stream)?;
        d_ma.upload_async(&vec![-1e30f32; h_q * g_m], stream)?;

        let mut u0 = 0usize;
        while u0 < u_cnt {
            let u_tile = (u_cnt - u0).min(64);
            let n_tile = u_tile * 4;
            {
                let mut kvp = d_kv.as_device_ptr();
                let mut ubp = d_ub.as_device_ptr();
                let mut kf = d_kt.as_device_ptr();
                let mut vf = d_vt.as_device_ptr();
                let mut u0i = u0 as i32;
                let mut nti = n_tile as i32;
                let mut hkvi = h_kv as i32;
                let mut maxp = n_kv as i32;
                let mut p = [
                    &mut kvp as *mut u64 as *mut c_void,
                    &mut ubp as *mut u64 as *mut c_void,
                    &mut kf as *mut u64 as *mut c_void,
                    &mut vf as *mut u64 as *mut c_void,
                    &mut u0i as *mut i32 as *mut c_void,
                    &mut nti as *mut i32 as *mut c_void,
                    &mut hkvi as *mut i32 as *mut c_void,
                    &mut maxp as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_dequant_kv_indexed_f16 ABI.
                unsafe { k.qsa_dequant_kv_indexed_f16.launch((n_tile as u32, h_kv as u32, 1), (256, 1, 1), 0, stream, &mut p)? };
            }
            for hkv in 0..h_kv {
                let hq0 = hkv * grp;
                cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_T, CUBLAS_OP_N, n_tile, g_m, hd, 0.0625,
                    d_kt.as_device_ptr() + (hkv * n_tile * hd * 2) as u64, hd, 0,
                    d_qf16.as_device_ptr() + (hq0 * hd * 2) as u64, q_rot_dim, hd as i64,
                    0.0, d_st.as_device_ptr() + (hq0 * g_m * n_tile * 4) as u64, CUDA_R_32F, n_tile, (g_m * n_tile) as i64, grp, stream,
                )?;
            }
            {
                let mut stp = d_st.as_device_ptr();
                let mut cmp = d_um.as_device_ptr() + (u0 * 16) as u64;
                let mut ptp = d_pt.as_device_ptr();
                let mut oap = d_oa.as_device_ptr();
                let mut map = d_ma.as_device_ptr();
                let mut lap = d_la.as_device_ptr();
                let mut mi = g_m as i32;
                let mut hqi = h_q as i32;
                let mut nki = n_tile as i32;
                let mut p = [
                    &mut stp as *mut u64 as *mut c_void,
                    &mut cmp as *mut u64 as *mut c_void,
                    &mut ptp as *mut u64 as *mut c_void,
                    &mut oap as *mut u64 as *mut c_void,
                    &mut map as *mut u64 as *mut c_void,
                    &mut lap as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut hqi as *mut i32 as *mut c_void,
                    &mut nki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_prefill_softmax_tile_masked ABI.
                unsafe { k.qsa_prefill_softmax_tile_masked.launch((g_m as u32, h_q as u32, 1), (256, 1, 1), 0, stream, &mut p)? };
            }
            for hkv in 0..h_kv {
                let hq0 = hkv * grp;
                cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_N, CUBLAS_OP_N, hd, g_m, n_tile, 1.0,
                    d_vt.as_device_ptr() + (hkv * n_tile * hd * 2) as u64, hd, 0,
                    d_pt.as_device_ptr() + (hq0 * g_m * n_tile * 2) as u64, n_tile, (g_m * n_tile) as i64,
                    1.0, d_oa.as_device_ptr() + (hq0 * g_m * hd * 4) as u64, CUDA_R_32F, hd, (g_m * hd) as i64, grp, stream,
                )?;
            }
            u0 += u_tile;
        }
        {
            let mut oap = d_oa.as_device_ptr();
            let mut lap = d_la.as_device_ptr();
            let mut gp = d_gate.as_device_ptr();
            let mut ofp = d_bout.as_device_ptr();
            let mut mi = g_m as i32;
            let mut hqi = h_q as i32;
            let mut p = [
                &mut oap as *mut u64 as *mut c_void,
                &mut lap as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut ofp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hqi as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_prefill_finish_gate ABI.
            unsafe { k.qsa_prefill_finish_gate.launch((g_m as u32, h_q as u32, 1), (256, 1, 1), 0, stream, &mut p)? };
        }
        let mut batch_out = vec![0.0f32; g_m * q_rot_dim];
        d_bout.download_async(&mut batch_out, stream)?;

        let d_cells = ctx.alloc_bytes((k_blk * 4 + 3) * 4)?;
        let d_po = ctx.alloc_bytes(h_q * 8 * hd * 4)?;
        let d_pml = ctx.alloc_bytes(h_q * 8 * 2 * 4)?;
        let d_sout = ctx.alloc_bytes(q_rot_dim * 4)?;
        let mut single_out = vec![0.0f32; q_rot_dim];
        for qi in 0..g_m {
            let q_pos = start_pos + qi;
            let nb_q = (q_pos + 1) / 4;
            {
                let mut qp = d_qidx.as_device_ptr() + (qi * 512 * 4) as u64;
                let mut kp = d_kpool.as_device_ptr();
                let mut so = d_sc_a.as_device_ptr();
                let mut nbi = nb_q as i32;
                let mut qpi = q_pos as i32;
                let mut p = [
                    &mut qp as *mut u64 as *mut c_void,
                    &mut kp as *mut u64 as *mut c_void,
                    &mut so as *mut u64 as *mut c_void,
                    &mut nbi as *mut i32 as *mut c_void,
                    &mut qpi as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_idx_score_blocks ABI.
                unsafe { k.qsa_idx_score_blocks.launch((((nb_q + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)? };
            }
            let n_segs = (nb_q + 1023) / 1024;
            {
                let mut isc = d_sc_a.as_device_ptr();
                let mut iid = 0u64;
                let mut osc = d_sc_b.as_device_ptr();
                let mut oid = d_id_b.as_device_ptr();
                let mut ni = nb_q as i32;
                let mut kpc = k_blk as i32;
                let mut p = [
                    &mut isc as *mut u64 as *mut c_void,
                    &mut iid as *mut u64 as *mut c_void,
                    &mut osc as *mut u64 as *mut c_void,
                    &mut oid as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut kpc as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_idx_topk_pass1 ABI.
                unsafe { k.qsa_idx_topk_pass1.launch((n_segs as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)? };
            }
            {
                let mut isc = d_sc_b.as_device_ptr();
                let mut iid = d_id_b.as_device_ptr();
                let mut oc = d_cells.as_device_ptr();
                let mut ni = (n_segs * k_blk) as i32;
                let mut kb = k_blk as i32;
                let mut qpi = q_pos as i32;
                let mut p = [
                    &mut isc as *mut u64 as *mut c_void,
                    &mut iid as *mut u64 as *mut c_void,
                    &mut oc as *mut u64 as *mut c_void,
                    &mut ni as *mut i32 as *mut c_void,
                    &mut kb as *mut i32 as *mut c_void,
                    &mut qpi as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_idx_topk_expand ABI.
                unsafe { k.qsa_idx_topk_expand.launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p)? };
            }
            let n_cells = k_blk * 4 + 3;
            {
                let mut qp = d_qrot.as_device_ptr() + (qi * q_rot_dim * 4) as u64;
                let mut kvp = d_kv.as_device_ptr();
                let mut cp = d_cells.as_device_ptr();
                let mut po = d_po.as_device_ptr();
                let mut pml = d_pml.as_device_ptr();
                let mut hqi = h_q as i32;
                let mut hkvi = h_kv as i32;
                let mut nci = n_cells as i32;
                let mut nsi = 8i32;
                let mut sc = 0.0625f32;
                let mut p = [
                    &mut qp as *mut u64 as *mut c_void,
                    &mut kvp as *mut u64 as *mut c_void,
                    &mut cp as *mut u64 as *mut c_void,
                    &mut po as *mut u64 as *mut c_void,
                    &mut pml as *mut u64 as *mut c_void,
                    &mut hqi as *mut i32 as *mut c_void,
                    &mut hkvi as *mut i32 as *mut c_void,
                    &mut nci as *mut i32 as *mut c_void,
                    &mut nsi as *mut i32 as *mut c_void,
                    &mut sc as *mut f32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_decode_q8_splitk ABI.
                unsafe { k.qsa_decode_q8_splitk.launch((h_q as u32, 8, 1), (256, 1, 1), 0, stream, &mut p)? };
            }
            {
                let mut po = d_po.as_device_ptr();
                let mut pml = d_pml.as_device_ptr();
                let mut gp = d_gate.as_device_ptr() + (qi * q_rot_dim * 4) as u64;
                let mut of = d_sout.as_device_ptr();
                let mut oq = 0u64;
                let mut hqi = h_q as i32;
                let mut nsi = 8i32;
                let mut p = [
                    &mut po as *mut u64 as *mut c_void,
                    &mut pml as *mut u64 as *mut c_void,
                    &mut gp as *mut u64 as *mut c_void,
                    &mut of as *mut u64 as *mut c_void,
                    &mut oq as *mut u64 as *mut c_void,
                    &mut hqi as *mut i32 as *mut c_void,
                    &mut nsi as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_split_reduce_gate_q8 ABI.
                unsafe { k.qsa_split_reduce_gate_q8.launch((h_q as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)? };
            }
            d_sout.download_async(&mut single_out, stream)?;
            stream.synchronize()?;
            for idx in 0..q_rot_dim {
                let got = batch_out[qi * q_rot_dim + idx];
                let expected = single_out[idx];
                if (got - expected).abs() > 1e-3 {
                    return Err(format!(
                        "BUG-4 batched sparse QSA parity failed qi={qi} idx={idx} batch={got} single={expected}"
                    ));
                }
            }
        }
    }

    verify_wave12_sm75_kernels(ctx, k, stream)?;
    Ok(())
}

fn verify_wave12_sm75_kernels(
    ctx: &CudaContext,
    k: &Kernels,
    stream: &CudaStream,
) -> Result<(), String> {
    {
        let n_vecs = 6usize;
        let mut x0 = vec![0.0f32; n_vecs * 256];
        for (i, v) in x0.iter_mut().enumerate() {
            *v = (((i * 41 + 17) % 101) as f32 - 50.0) * 0.03;
        }
        let d_x = ctx.alloc_bytes(x0.len() * 4)?;
        d_x.upload_async(&x0, stream)?;
        let mut xp = d_x.as_device_ptr();
        let mut nv = n_vecs as i32;
        let mut p = [
            &mut xp as *mut u64 as *mut c_void,
            &mut nv as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_fwht256_inplace ABI.
        unsafe {
            k.fwht256_inplace.launch((n_vecs as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            k.fwht256_inplace.launch((n_vecs as u32, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
        }
        let mut x2 = vec![0.0f32; x0.len()];
        d_x.download_async(&mut x2, stream)?;
        stream.synchronize()?;
        for i in 0..x0.len() {
            if (x2[i] - x0[i]).abs() > 1e-4 {
                return Err(format!("fwht256 involution failed i={i} got={} ref={}", x2[i], x0[i]));
            }
        }
    }

    {
        let d_dim = 128usize;
        let hc = 4usize;
        let hc_lr = 64usize;
        let mut w_bf16 = vec![0u16; hc * d_dim * hc_lr];
        let mut lo_f32 = vec![0.0f32; hc_lr];
        let mut xn_f32 = vec![0.0f32; hc * d_dim];
        for (i, w) in w_bf16.iter_mut().enumerate() {
            let v = (((i * 29 + 7) % 89) as f32 - 44.0) * 0.025;
            *w = (v.to_bits() >> 16) as u16;
        }
        for (i, v) in lo_f32.iter_mut().enumerate() {
            *v = (((i * 19 + 3) % 67) as f32 - 33.0) * 0.04;
        }
        for (i, v) in xn_f32.iter_mut().enumerate() {
            *v = (((i * 37 + 13) % 97) as f32 - 48.0) * 0.03;
        }
        let d_w = ctx.alloc_bytes(w_bf16.len() * 2)?;
        let d_lo = ctx.alloc_bytes(lo_f32.len() * 4)?;
        let d_xn = ctx.alloc_bytes(xn_f32.len() * 4)?;
        let d_mf = ctx.alloc_bytes(d_dim * 4)?;
        let d_mq = ctx.alloc_bytes((d_dim / 32) * Q8_1_BLOCK_BYTES)?;
        d_w.upload_async(&w_bf16, stream)?;
        d_lo.upload_async(&lo_f32, stream)?;
        d_xn.upload_async(&xn_f32, stream)?;
        {
            let mut wp = d_w.as_device_ptr();
            let mut lp = d_lo.as_device_ptr();
            let mut xnp = d_xn.as_device_ptr();
            let mut mfp = d_mf.as_device_ptr();
            let mut mqp = d_mq.as_device_ptr();
            let mut di = d_dim as i32;
            let mut hci = hc as i32;
            let mut lri = hc_lr as i32;
            let mut p = [
                &mut wp as *mut u64 as *mut c_void,
                &mut lp as *mut u64 as *mut c_void,
                &mut xnp as *mut u64 as *mut c_void,
                &mut mfp as *mut u64 as *mut c_void,
                &mut mqp as *mut u64 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut lri as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_hc_up_mix_bf16_q8_1_m1 ABI.
            unsafe {
                k.hc_up_mix_bf16_q8_1_m1.launch(
                    ((d_dim / 32) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        let mut got = vec![0.0f32; d_dim];
        d_mf.download_async(&mut got, stream)?;
        stream.synchronize()?;
        for j in 0..d_dim {
            let mut sum = 0.0f64;
            for c in 0..hc {
                let row = c * d_dim + j;
                let mut g = 0.0f64;
                for kk in 0..hc_lr {
                    let wv = f32::from_bits((w_bf16[row * hc_lr + kk] as u32) << 16) as f64;
                    g += wv * lo_f32[kk] as f64;
                }
                let sg = 1.0 / (1.0 + (-g).exp());
                sum += xn_f32[row] as f64 * sg;
            }
            let r_val = (sum / hc as f64) as f32;
            if (got[j] - r_val).abs() > 1e-3 * r_val.abs().max(1.0) {
                return Err(format!("hc_up_mix_bf16 parity failed j={j} gpu={} ref={r_val}", got[j]));
            }
        }
    }

    {
        let h_k = 2usize;
        let h_v = 4usize;
        let conv_ch = (2 * h_k + h_v) * 128;
        let eps = 1e-6f32;
        let mut qkv_in = vec![0.0f32; conv_ch];
        let mut conv_w = vec![0.0f32; conv_ch * 4];
        let mut conv_s = vec![0.0f32; 3 * conv_ch];
        let mut beta_raw = vec![0.0f32; h_v];
        let mut alpha_raw = vec![0.0f32; h_v];
        let mut dt_bias = vec![0.0f32; h_v];
        let mut ssm_a = vec![0.0f32; h_v];
        let mut z_in = vec![0.0f32; h_v * 128];
        let mut ssm_norm = vec![0.0f32; 128];
        let mut s_init = vec![0.0f32; h_v * 16384];
        for (i, v) in qkv_in.iter_mut().enumerate() {
            *v = (((i * 23 + 5) % 83) as f32 - 41.0) * 0.02;
        }
        for (i, v) in conv_w.iter_mut().enumerate() {
            *v = (((i * 17 + 11) % 71) as f32 - 35.0) * 0.015;
        }
        for (i, v) in conv_s.iter_mut().enumerate() {
            *v = (((i * 13 + 3) % 61) as f32 - 30.0) * 0.02;
        }
        for i in 0..h_v {
            beta_raw[i] = -0.3 + 0.25 * i as f32;
            alpha_raw[i] = -0.5 + 0.2 * i as f32;
            dt_bias[i] = 0.1 * (i as f32 + 1.0);
            ssm_a[i] = -0.15 - 0.05 * i as f32;
        }
        for (i, v) in z_in.iter_mut().enumerate() {
            *v = (((i * 31 + 9) % 73) as f32 - 36.0) * 0.04;
        }
        for (i, v) in ssm_norm.iter_mut().enumerate() {
            *v = 0.8 + 0.004 * i as f32;
        }
        for (i, v) in s_init.iter_mut().enumerate() {
            *v = (((i * 43 + 7) % 101) as f32 - 50.0) * 0.005;
        }

        let d_qi = ctx.alloc_bytes(qkv_in.len() * 4)?;
        let d_cw = ctx.alloc_bytes(conv_w.len() * 4)?;
        let d_cs1 = ctx.alloc_bytes(conv_s.len() * 4)?;
        let d_cs2 = ctx.alloc_bytes(conv_s.len() * 4)?;
        let d_qo1 = ctx.alloc_bytes(conv_ch * 4)?;
        let d_qo2 = ctx.alloc_bytes(conv_ch * 4)?;
        let d_br = ctx.alloc_bytes(h_v * 4)?;
        let d_ar = ctx.alloc_bytes(h_v * 4)?;
        let d_db = ctx.alloc_bytes(h_v * 4)?;
        let d_sa = ctx.alloc_bytes(h_v * 4)?;
        let d_b1 = ctx.alloc_bytes(h_v * 4)?;
        let d_g1 = ctx.alloc_bytes(h_v * 4)?;
        let d_b2 = ctx.alloc_bytes(h_v * 4)?;
        let d_g2 = ctx.alloc_bytes(h_v * 4)?;
        let d_z = ctx.alloc_bytes(z_in.len() * 4)?;
        let d_sn = ctx.alloc_bytes(ssm_norm.len() * 4)?;
        let d_s1 = ctx.alloc_bytes(s_init.len() * 4)?;
        let d_s2 = ctx.alloc_bytes(s_init.len() * 4)?;
        let d_y1 = ctx.alloc_bytes(h_v * 128 * 4)?;
        let d_y2 = ctx.alloc_bytes(h_v * 128 * 4)?;
        let d_yq = ctx.alloc_bytes((h_v * 4) * Q8_1_BLOCK_BYTES)?;

        d_qi.upload_async(&qkv_in, stream)?;
        d_cw.upload_async(&conv_w, stream)?;
        d_cs1.upload_async(&conv_s, stream)?;
        d_cs2.upload_async(&conv_s, stream)?;
        d_br.upload_async(&beta_raw, stream)?;
        d_ar.upload_async(&alpha_raw, stream)?;
        d_db.upload_async(&dt_bias, stream)?;
        d_sa.upload_async(&ssm_a, stream)?;
        d_z.upload_async(&z_in, stream)?;
        d_sn.upload_async(&ssm_norm, stream)?;
        d_s1.upload_async(&s_init, stream)?;
        d_s2.upload_async(&s_init, stream)?;

        {
            let mut qi = d_qi.as_device_ptr();
            let mut cw = d_cw.as_device_ptr();
            let mut cs = d_cs1.as_device_ptr();
            let mut qo = d_qo1.as_device_ptr();
            let mut mi = 1i32;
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
                k.gdn_conv1d_silu.launch(
                    (((conv_ch + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
            let mut br = d_br.as_device_ptr();
            let mut ar = d_ar.as_device_ptr();
            let mut db = d_db.as_device_ptr();
            let mut sa = d_sa.as_device_ptr();
            let mut bo = d_b1.as_device_ptr();
            let mut go = d_g1.as_device_ptr();
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut e = eps;
            let mut p2 = [
                &mut qo as *mut u64 as *mut c_void,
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
                &mut e as *mut f32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_l2norm_qk_and_gates ABI.
            unsafe {
                k.gdn_l2norm_qk_and_gates.launch(
                    ((2 * h_k + 1) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p2,
                )?;
            }
            let mut sp = d_s1.as_device_ptr();
            let mut oo = d_y1.as_device_ptr();
            let mut ti = 0i32;
            let mut rm = 0i32;
            let mut p3 = [
                &mut qo as *mut u64 as *mut c_void,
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
                k.gdn_state_update_step.launch(
                    ((h_v * 4) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p3,
                )?;
            }
            let mut zi = d_z.as_device_ptr();
            let mut sn = d_sn.as_device_ptr();
            let mut yq = 0u64;
            let mut p4 = [
                &mut oo as *mut u64 as *mut c_void,
                &mut zi as *mut u64 as *mut c_void,
                &mut sn as *mut u64 as *mut c_void,
                &mut oo as *mut u64 as *mut c_void,
                &mut yq as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut e as *mut f32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_gated_rmsnorm_q8_1 ABI.
            unsafe {
                k.gdn_gated_rmsnorm_q8_1.launch((h_v as u32, 1, 1), (128, 1, 1), 0, stream, &mut p4)?;
            }
        }

        {
            let mut qi = d_qi.as_device_ptr();
            let mut cw = d_cw.as_device_ptr();
            let mut cs = d_cs2.as_device_ptr();
            let mut qo = d_qo2.as_device_ptr();
            let mut br = d_br.as_device_ptr();
            let mut ar = d_ar.as_device_ptr();
            let mut db = d_db.as_device_ptr();
            let mut sa = d_sa.as_device_ptr();
            let mut bo = d_b2.as_device_ptr();
            let mut go = d_g2.as_device_ptr();
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut cc = conv_ch as i32;
            let mut e = eps;
            let mut p1 = [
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
                &mut e as *mut f32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_conv1d_silu_l2_gates_m1 ABI.
            unsafe {
                k.gdn_conv1d_silu_l2_gates_m1.launch(
                    ((2 * h_k + h_v + 1) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p1,
                )?;
            }
            let mut zi = d_z.as_device_ptr();
            let mut sn = d_sn.as_device_ptr();
            let mut sp = d_s2.as_device_ptr();
            let mut yf = d_y2.as_device_ptr();
            let mut yq = d_yq.as_device_ptr();
            let mut p2 = [
                &mut qo as *mut u64 as *mut c_void,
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
                &mut e as *mut f32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_step_norm_gate_q8_m1 ABI.
            unsafe {
                k.gdn_step_norm_gate_q8_m1.launch(
                    (h_v as u32, 1, 1),
                    (512, 1, 1),
                    0,
                    stream,
                    &mut p2,
                )?;
            }
        }
        let mut y1 = vec![0.0f32; h_v * 128];
        let mut y2 = vec![0.0f32; h_v * 128];
        d_y1.download_async(&mut y1, stream)?;
        d_y2.download_async(&mut y2, stream)?;
        stream.synchronize()?;
        for i in 0..y1.len() {
            if (y1[i] - y2[i]).abs() > 1e-4 * y1[i].abs().max(1.0) {
                return Err(format!("fused GDN m1 parity failed i={i} fused={} ref={}", y2[i], y1[i]));
            }
        }
    }

    {
        let m_len = 77usize;
        let h_k = 2usize;
        let h_v = 4usize;
        let conv_ch = (2 * h_k + h_v) * 128;
        let n_chunks = (m_len + 31) / 32;
        let mut qkv = vec![0.0f32; m_len * conv_ch];
        let mut beta = vec![0.0f32; m_len * h_v];
        let mut g_dec = vec![0.0f32; m_len * h_v];
        let mut s_init = vec![0.0f32; h_v * 16384];
        for t in 0..m_len {
            for hk in 0..h_k {
                let mut nq = 0.0f32;
                let mut nk = 0.0f32;
                for d_i in 0..128 {
                    let qv = ((((t * 17 + hk * 31 + d_i * 7) % 61) as f32) - 30.0) * 0.03;
                    let kv = ((((t * 13 + hk * 29 + d_i * 11) % 67) as f32) - 33.0) * 0.03;
                    qkv[t * conv_ch + hk * 128 + d_i] = qv;
                    qkv[t * conv_ch + (h_k + hk) * 128 + d_i] = kv;
                    nq += qv * qv;
                    nk += kv * kv;
                }
                let iq = (nq + 1e-6).sqrt().recip();
                let ik = (nk + 1e-6).sqrt().recip();
                for d_i in 0..128 {
                    qkv[t * conv_ch + hk * 128 + d_i] *= iq;
                    qkv[t * conv_ch + (h_k + hk) * 128 + d_i] *= ik;
                }
            }
            for hv in 0..h_v {
                for d_i in 0..128 {
                    qkv[t * conv_ch + (2 * h_k + hv) * 128 + d_i] =
                        ((((t * 19 + hv * 23 + d_i * 5) % 53) as f32) - 26.0) * 0.025;
                }
                beta[t * h_v + hv] = 0.15 + 0.07 * ((t + hv) % 5) as f32;
                g_dec[t * h_v + hv] = -0.02 - 0.015 * ((t * 3 + hv) % 7) as f32;
            }
        }
        for (i, v) in s_init.iter_mut().enumerate() {
            *v = (((i * 19 + 5) % 79) as f32 - 39.0) * 0.004;
        }

        let d_qkv = ctx.alloc_bytes(qkv.len() * 4)?;
        let d_b = ctx.alloc_bytes(beta.len() * 4)?;
        let d_g = ctx.alloc_bytes(g_dec.len() * 4)?;
        let d_s_ref = ctx.alloc_bytes(s_init.len() * 4)?;
        let d_s_wy = ctx.alloc_bytes(s_init.len() * 4)?;
        let d_o_ref = ctx.alloc_bytes(m_len * h_v * 128 * 4)?;
        let d_o_wy = ctx.alloc_bytes(m_len * h_v * 128 * 4)?;
        let d_w = ctx.alloc_bytes(n_chunks * h_v * 32 * 128 * 4)?;
        let d_u = ctx.alloc_bytes(n_chunks * h_v * 32 * 128 * 4)?;
        let d_gcs = ctx.alloc_bytes(n_chunks * h_v * 32 * 4)?;
        let d_qk = ctx.alloc_bytes(n_chunks * h_v * 32 * 32 * 4)?;

        d_qkv.upload_async(&qkv, stream)?;
        d_b.upload_async(&beta, stream)?;
        d_g.upload_async(&g_dec, stream)?;
        d_s_ref.upload_async(&s_init, stream)?;
        d_s_wy.upload_async(&s_init, stream)?;

        for t in 0..m_len {
            let mut qs = d_qkv.as_device_ptr();
            let mut bo = d_b.as_device_ptr();
            let mut go = d_g.as_device_ptr();
            let mut sp = d_s_ref.as_device_ptr();
            let mut oo = d_o_ref.as_device_ptr();
            let mut ti = t as i32;
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut cc = conv_ch as i32;
            let mut rm = 0i32;
            let mut p = [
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
                k.gdn_state_update_step.launch(
                    ((h_v * 4) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut pq = d_qkv.as_device_ptr();
            let mut pb = d_b.as_device_ptr();
            let mut pg = d_g.as_device_ptr();
            let mut pw = d_w.as_device_ptr();
            let mut pu = d_u.as_device_ptr();
            let mut pgc = d_gcs.as_device_ptr();
            let mut pqk = d_qk.as_device_ptr();
            let mut mi = m_len as i32;
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut cc = conv_ch as i32;
            let mut p1 = [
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
                k.gdn_chunk_prep_32.launch(
                    (n_chunks as u32, h_v as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p1,
                )?;
            }
            let mut ps = d_s_wy.as_device_ptr();
            let mut po = d_o_wy.as_device_ptr();
            let mut p2 = [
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
            // SAFETY: Argument types match k_gdn_chunk_scan_32 ABI.
            unsafe {
                k.gdn_chunk_scan_32.launch(
                    (h_v as u32, 8, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p2,
                )?;
            }
        }
        let mut o_ref = vec![0.0f32; m_len * h_v * 128];
        let mut o_wy = vec![0.0f32; m_len * h_v * 128];
        let mut s_ref = vec![0.0f32; s_init.len()];
        let mut s_wy = vec![0.0f32; s_init.len()];
        d_o_ref.download_async(&mut o_ref, stream)?;
        d_o_wy.download_async(&mut o_wy, stream)?;
        d_s_ref.download_async(&mut s_ref, stream)?;
        d_s_wy.download_async(&mut s_wy, stream)?;
        stream.synchronize()?;
        for i in 0..o_ref.len() {
            if (o_ref[i] - o_wy[i]).abs() > 2e-4 * o_ref[i].abs().max(1.0) {
                return Err(format!("gdn_chunk_32 o parity failed i={i} wy={} ref={}", o_wy[i], o_ref[i]));
            }
        }
        for i in 0..s_ref.len() {
            if (s_ref[i] - s_wy[i]).abs() > 2e-4 * s_ref[i].abs().max(1.0) {
                return Err(format!("gdn_chunk_32 S parity failed i={i} wy={} ref={}", s_wy[i], s_ref[i]));
            }
        }
    }

    {
        let n_kv = 137usize;
        let m_q = 4usize;
        let start_pos = n_kv - m_q;
        let h_q = 12usize;
        let h_kv = 1usize;
        let hd = 256usize;
        let row_bytes = h_kv * 2 * 272;
        let mut kv_raw = vec![0u8; n_kv * row_bytes];
        fill_pseudo_random_bytes(0x9123, &mut kv_raw);
        for row in kv_raw.chunks_exact_mut(row_bytes) {
            for b in 0..(h_kv * 2 * 8) {
                let off = b * 34;
                row[off..off + 2].copy_from_slice(&f32_to_f16(0.015).to_le_bytes());
            }
        }
        let mut q_host = vec![0.0f32; m_q * h_q * hd];
        let mut g_host = vec![0.0f32; m_q * h_q * hd];
        for i in 0..q_host.len() {
            q_host[i] = (((i * 29 + 11) % 79) as f32 - 39.0) * 0.03;
            g_host[i] = (((i * 17 + 7) % 67) as f32 - 33.0) * 0.04;
        }
        let d_kv = ctx.alloc_bytes(kv_raw.len())?;
        let d_q = ctx.alloc_bytes(q_host.len() * 4)?;
        let d_g = ctx.alloc_bytes(g_host.len() * 4)?;
        let d_tc_out = ctx.alloc_bytes(q_host.len() * 4)?;
        let d_gqa_po = ctx.alloc_bytes(h_q * 8 * hd * 4)?;
        let d_gqa_pml = ctx.alloc_bytes(h_q * 8 * 2 * 4)?;
        let d_gqa_out = ctx.alloc_bytes(h_q * hd * 4)?;
        let d_ref_out = ctx.alloc_bytes(h_q * hd * 4)?;
        d_kv.upload_async(&kv_raw, stream)?;
        d_q.upload_async(&q_host, stream)?;
        d_g.upload_async(&g_host, stream)?;

        {
            let mut qp = d_q.as_device_ptr();
            let mut gp = d_g.as_device_ptr();
            let mut kvp = d_kv.as_device_ptr();
            let mut hkvp = 0u64;
            let mut ptp = 0u64;
            let mut gbp = 0u64;
            let mut ao = d_tc_out.as_device_ptr();
            let mut mi = m_q as i32;
            let mut sp = start_pos as i32;
            let mut hqi = h_q as i32;
            let mut hkvi = h_kv as i32;
            let mut kb = 512i32;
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
                k.qsa_prompt_attn_tc_sm75.launch(
                    (m_q as u32, h_kv as u32, 1),
                    (128, 1, 1),
                    QSA_PROMPT_ATTN_SMEM_BYTES,
                    stream,
                    &mut p,
                )?;
            }
        }
        let mut tc_out = vec![0.0f32; q_host.len()];
        d_tc_out.download_async(&mut tc_out, stream)?;

        let qi_last = m_q - 1;
        {
            let mut qp = d_q.as_device_ptr() + (qi_last * h_q * hd * 4) as u64;
            let mut kvp = d_kv.as_device_ptr();
            let mut hkvp = 0u64;
            let mut ptp = 0u64;
            let mut cp = 0u64;
            let mut dsp = 0u64;
            let mut po = d_gqa_po.as_device_ptr();
            let mut pml = d_gqa_pml.as_device_ptr();
            let mut hqi = h_q as i32;
            let mut hkvi = h_kv as i32;
            let mut nc = n_kv as i32;
            let mut ns = 8i32;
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
                k.qsa_decode_q8_gqa_splitk.launch(
                    (h_kv as u32, 8, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
            let mut gp = d_g.as_device_ptr() + (qi_last * h_q * hd * 4) as u64;
            let mut of = d_gqa_out.as_device_ptr();
            let mut oq = 0u64;
            let mut p2 = [
                &mut po as *mut u64 as *mut c_void,
                &mut pml as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut of as *mut u64 as *mut c_void,
                &mut oq as *mut u64 as *mut c_void,
                &mut hqi as *mut i32 as *mut c_void,
                &mut ns as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_split_reduce_gate_q8 ABI.
            unsafe {
                k.qsa_split_reduce_gate_q8.launch((h_q as u32, 1, 1), (256, 1, 1), 0, stream, &mut p2)?;
            }

            let mut p3 = [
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
                k.qsa_decode_q8_splitk.launch((h_q as u32, 8, 1), (256, 1, 1), 0, stream, &mut p3)?;
            }
            let mut of_r = d_ref_out.as_device_ptr();
            let mut p4 = [
                &mut po as *mut u64 as *mut c_void,
                &mut pml as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut of_r as *mut u64 as *mut c_void,
                &mut oq as *mut u64 as *mut c_void,
                &mut hqi as *mut i32 as *mut c_void,
                &mut ns as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_split_reduce_gate_q8 ABI.
            unsafe {
                k.qsa_split_reduce_gate_q8.launch((h_q as u32, 1, 1), (256, 1, 1), 0, stream, &mut p4)?;
            }
        }
        let mut gqa_out = vec![0.0f32; h_q * hd];
        let mut ref_out = vec![0.0f32; h_q * hd];
        d_gqa_out.download_async(&mut gqa_out, stream)?;
        d_ref_out.download_async(&mut ref_out, stream)?;
        stream.synchronize()?;
        for i in 0..(h_q * hd) {
            if (gqa_out[i] - ref_out[i]).abs() > 1e-4 {
                return Err(format!("qsa_decode_gqa parity failed i={i} gqa={} ref={}", gqa_out[i], ref_out[i]));
            }
            let tc_v = tc_out[qi_last * h_q * hd + i];
            if (tc_v - ref_out[i]).abs() > 3e-3 * ref_out[i].abs().max(1.0) {
                return Err(format!("qsa_prompt_attn_tc parity failed i={i} tc={tc_v} ref={}", ref_out[i]));
            }
        }
    }

    {
        let n_blocks = 2300usize;
        let k_blk = 512usize;
        let mut scores = vec![0.0f32; n_blocks];
        for (i, s) in scores.iter_mut().enumerate() {
            *s = (((i * 199 + 37) % 2309) as f32) * 0.01 - 5.0;
        }
        let d_sc = ctx.alloc_bytes(n_blocks * 4)?;
        let d_blks = ctx.alloc_bytes(k_blk * 4)?;
        let d_cells = ctx.alloc_bytes((k_blk * 4 + 3) * 4)?;
        d_sc.upload_async(&scores, stream)?;
        {
            let mut sc = d_sc.as_device_ptr();
            let mut ob = d_blks.as_device_ptr();
            let mut nq = 1i32;
            let mut nb = n_blocks as i32;
            let mut st = n_blocks as i32;
            let mut kb = k_blk as i32;
            let mut p = [
                &mut sc as *mut u64 as *mut c_void,
                &mut ob as *mut u64 as *mut c_void,
                &mut nq as *mut i32 as *mut c_void,
                &mut nb as *mut i32 as *mut c_void,
                &mut st as *mut i32 as *mut c_void,
                &mut kb as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_topk_sample_batch ABI.
            unsafe {
                k.qsa_idx_topk_sample_batch.launch(
                    (1, 1, 1),
                    (256, 1, 1),
                    QSA_TOPK_SAMPLE_BATCH_SMEM_BYTES,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut sc = d_sc.as_device_ptr();
            let mut oc = d_cells.as_device_ptr();
            let mut dsp = 0u64;
            let mut kb = k_blk as i32;
            let mut qfb = (n_blocks * 4 + 1) as i32;
            let mut p = [
                &mut sc as *mut u64 as *mut c_void,
                &mut oc as *mut u64 as *mut c_void,
                &mut dsp as *mut u64 as *mut c_void,
                &mut kb as *mut i32 as *mut c_void,
                &mut qfb as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_topk_sample_step ABI.
            unsafe {
                k.qsa_idx_topk_sample_step.launch(
                    (1, 1, 1),
                    (256, 1, 1),
                    QSA_TOPK_SAMPLE_STEP_SMEM_BYTES,
                    stream,
                    &mut p,
                )?;
            }
        }
        let mut got_blks = vec![0i32; k_blk];
        let mut got_cells = vec![0i32; k_blk * 4 + 3];
        d_blks.download_async(&mut got_blks, stream)?;
        d_cells.download_async(&mut got_cells, stream)?;
        stream.synchronize()?;
        let mut sorted = scores.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let kth = sorted[k_blk - 1];
        let mut seen = vec![false; n_blocks];
        for &b in &got_blks {
            if b < 0 || (b as usize) >= n_blocks || seen[b as usize] || scores[b as usize] < kth {
                return Err(format!("topk_sample_batch invalid blk={b} kth={kth}"));
            }
            seen[b as usize] = true;
        }
        if got_cells[k_blk * 4] != (n_blocks * 4) as i32
            || got_cells[k_blk * 4 + 1] != (n_blocks * 4 + 1) as i32
            || got_cells[k_blk * 4 + 2] != -1
        {
            return Err("topk_sample_step tail cell mismatch".to_string());
        }
    }

    {
        let n_blocks = 62_500usize;
        let k_blk = 512usize;
        let mut scores = vec![0.0f32; n_blocks];
        for (i, s) in scores.iter_mut().enumerate() {
            *s = (((i * 2654435761usize) >> 12) % 100_003) as f32 * 0.001 - 25.0;
        }
        let d_sc = ctx.alloc_bytes(n_blocks * 4)?;
        let d_blks = ctx.alloc_bytes(k_blk * 4)?;
        d_sc.upload_async(&scores, stream)?;
        let mut sc = d_sc.as_device_ptr();
        let mut ob = d_blks.as_device_ptr();
        let mut nq = 1i32;
        let mut nb = n_blocks as i32;
        let mut st = n_blocks as i32;
        let mut kb = k_blk as i32;
        let mut p = [
            &mut sc as *mut u64 as *mut c_void,
            &mut ob as *mut u64 as *mut c_void,
            &mut nq as *mut i32 as *mut c_void,
            &mut nb as *mut i32 as *mut c_void,
            &mut st as *mut i32 as *mut c_void,
            &mut kb as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_qsa_idx_topk_sample_batch ABI.
        unsafe {
            k.qsa_idx_topk_sample_batch.launch(
                (1, 1, 1),
                (256, 1, 1),
                QSA_TOPK_SAMPLE_BATCH_SMEM_BYTES,
                stream,
                &mut p,
            )?;
        }
        let mut got_blks = vec![0i32; k_blk];
        d_blks.download_async(&mut got_blks, stream)?;
        stream.synchronize()?;
        let mut sorted = scores.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let kth = sorted[k_blk - 1];
        let mut seen = vec![false; n_blocks];
        for &b in &got_blks {
            if b < 0 || (b as usize) >= n_blocks || seen[b as usize] || scores[b as usize] < kth {
                return Err(format!("topk_sample_batch_250k invalid blk={b} kth={kth}"));
            }
            seen[b as usize] = true;
        }
    }

    {
        let n_q = 7usize;
        let n_blocks = 131usize;
        let start_q_pos = (n_blocks - 3) * 4;
        let mut q_idx = vec![0.0f32; n_q * 512];
        for (i, v) in q_idx.iter_mut().enumerate() {
            *v = (((i * 43 + 17) % 101) as f32 - 50.0) * 0.03;
        }
        let mut k_pool = vec![0u16; n_blocks * 128];
        for (i, v) in k_pool.iter_mut().enumerate() {
            let f = (((i * 29 + 13) % 89) as f32 - 44.0) * 0.03;
            *v = f32_to_f16(f);
        }
        let d_q = ctx.alloc_bytes(q_idx.len() * 4)?;
        let d_k = ctx.alloc_bytes(k_pool.len() * 2)?;
        let d_sc_ref = ctx.alloc_bytes(n_q * n_blocks * 4)?;
        let d_sc_tc = ctx.alloc_bytes(n_q * n_blocks * 4)?;
        d_q.upload_async(&q_idx, stream)?;
        d_k.upload_async(&k_pool, stream)?;
        {
            let mut qp = d_q.as_device_ptr();
            let mut kp = d_k.as_device_ptr();
            let mut so = d_sc_ref.as_device_ptr();
            let mut nqi = n_q as i32;
            let mut nbi = n_blocks as i32;
            let mut sqp = start_q_pos as i32;
            let mut p = [
                &mut qp as *mut u64 as *mut c_void,
                &mut kp as *mut u64 as *mut c_void,
                &mut so as *mut u64 as *mut c_void,
                &mut nqi as *mut i32 as *mut c_void,
                &mut nbi as *mut i32 as *mut c_void,
                &mut sqp as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_score_blocks_batch ABI.
            unsafe {
                k.qsa_idx_score_blocks_batch.launch(
                    (((n_blocks + 7) / 8) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut qp = d_q.as_device_ptr();
            let mut kp = d_k.as_device_ptr();
            let mut so = d_sc_tc.as_device_ptr();
            let mut nqi = n_q as i32;
            let mut nbi = n_blocks as i32;
            let mut sqp = start_q_pos as i32;
            let mut p = [
                &mut qp as *mut u64 as *mut c_void,
                &mut kp as *mut u64 as *mut c_void,
                &mut so as *mut u64 as *mut c_void,
                &mut nqi as *mut i32 as *mut c_void,
                &mut nbi as *mut i32 as *mut c_void,
                &mut sqp as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_score_blocks_tc_sm75 ABI.
            unsafe {
                k.qsa_idx_score_blocks_tc_sm75.launch(
                    (((n_blocks + 31) / 32) as u32, ((n_q + 3) / 4) as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        let mut ref_sc = vec![0.0f32; n_q * n_blocks];
        let mut tc_sc = vec![0.0f32; n_q * n_blocks];
        d_sc_ref.download_async(&mut ref_sc, stream)?;
        d_sc_tc.download_async(&mut tc_sc, stream)?;
        stream.synchronize()?;
        for i in 0..ref_sc.len() {
            if ref_sc[i] < -1e29f32 {
                if tc_sc[i] > -1e29f32 {
                    return Err(format!("qsa_idx_score_tc mask mismatch i={i} tc={}", tc_sc[i]));
                }
            } else {
                let tol = 3e-3f32 * ref_sc[i].abs().max(1.0);
                if (tc_sc[i] - ref_sc[i]).abs() > tol {
                    return Err(format!(
                        "qsa_idx_score_tc parity failed i={i} tc={} ref={}",
                        tc_sc[i], ref_sc[i]
                    ));
                }
            }
        }
    }

    {
        let d_dim = 256usize;
        let hc = 4usize;
        let hc_lr = 128usize;
        let n_rows = hc * d_dim;
        let nb = hc_lr / 32;
        let mut raw_q8 = vec![0u8; n_rows * nb * 34];
        fill_pseudo_random_bytes(0x5a5a, &mut raw_q8);
        sanitize_fp16_scales(GgmlType::Q8_0, &mut raw_q8, hc_lr);
        let n_blks = n_rows * nb;
        let mut soa_q8 = vec![0u8; raw_q8.len()];
        let (qs_all, d_all) = soa_q8.split_at_mut(n_blks * 32);
        for b in 0..n_blks {
            let src = &raw_q8[b * 34..(b + 1) * 34];
            d_all[b * 2..b * 2 + 2].copy_from_slice(&src[0..2]);
            qs_all[b * 32..(b + 1) * 32].copy_from_slice(&src[2..34]);
        }
        let mut lo_h = vec![0.0f32; hc_lr];
        for (i, v) in lo_h.iter_mut().enumerate() {
            *v = (((i * 23 + 7) % 67) as f32 - 33.0) * 0.04;
        }
        let mut lo_q_f32 = vec![0.0f32; hc_lr];
        for b in 0..nb {
            let blk = &lo_h[b * 32..(b + 1) * 32];
            let amax = blk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let d_s = amax / 127.0f32;
            let id_s = if d_s > 0.0f32 { 127.0f32 / amax } else { 0.0f32 };
            for j in 0..32 {
                let q = (blk[j] * id_s).round_ties_even().clamp(-127.0, 127.0) as i32;
                lo_q_f32[b * 32 + j] = (q as f32) * d_s;
            }
        }
        let mut xn_h = vec![0.0f32; hc * d_dim];
        for (i, v) in xn_h.iter_mut().enumerate() {
            *v = (((i * 31 + 5) % 83) as f32 - 41.0) * 0.03;
        }
        let mut ref_mix = vec![0.0f32; d_dim];
        let mut w_row = vec![0.0f32; hc_lr];
        for j in 0..d_dim {
            let mut sum = 0.0f32;
            for c in 0..hc {
                let r = c * d_dim + j;
                dequantize_row_f32_any(
                    GgmlType::Q8_0,
                    &raw_q8[r * nb * 34..(r + 1) * nb * 34],
                    &mut w_row,
                );
                let mut dot = 0.0f64;
                for kk in 0..hc_lr {
                    dot += (w_row[kk] as f64) * (lo_q_f32[kk] as f64);
                }
                let sig = 1.0f32 / (1.0f32 + (-(dot as f32)).exp());
                sum += xn_h[c * d_dim + j] * sig;
            }
            ref_mix[j] = sum / (hc as f32);
        }
        let d_w = ctx.alloc_bytes(soa_q8.len())?;
        let d_lo = ctx.alloc_bytes(lo_h.len() * 4)?;
        let d_xn = ctx.alloc_bytes(xn_h.len() * 4)?;
        let d_mf = ctx.alloc_bytes(d_dim * 4)?;
        let d_mq = ctx.alloc_bytes((d_dim / 32) * Q8_1_BLOCK_BYTES)?;
        d_w.upload_async(&soa_q8, stream)?;
        d_lo.upload_async(&lo_h, stream)?;
        d_xn.upload_async(&xn_h, stream)?;
        let mut wp = d_w.as_device_ptr();
        let mut lp = d_lo.as_device_ptr();
        let mut xnp = d_xn.as_device_ptr();
        let mut mf = d_mf.as_device_ptr();
        let mut mq = d_mq.as_device_ptr();
        let mut di_v = d_dim as i32;
        let mut hci = hc as i32;
        let mut lri = hc_lr as i32;
        let mut p = [
            &mut wp as *mut u64 as *mut c_void,
            &mut lp as *mut u64 as *mut c_void,
            &mut xnp as *mut u64 as *mut c_void,
            &mut mf as *mut u64 as *mut c_void,
            &mut mq as *mut u64 as *mut c_void,
            &mut di_v as *mut i32 as *mut c_void,
            &mut hci as *mut i32 as *mut c_void,
            &mut lri as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_hc_up_mix_q8_0_q8_1_m1 ABI.
        unsafe {
            k.hc_up_mix_q8_0_q8_1_m1.launch(
                ((d_dim / 32) as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut p,
            )?;
        }
        let mut got_mix = vec![0.0f32; d_dim];
        d_mf.download_async(&mut got_mix, stream)?;
        stream.synchronize()?;
        for j in 0..d_dim {
            if (got_mix[j] - ref_mix[j]).abs() > 1e-4 * ref_mix[j].abs().max(1.0) {
                return Err(format!(
                    "hc_up_mix_q8_0_soa parity failed j={j} got={} ref={}",
                    got_mix[j], ref_mix[j]
                ));
            }
        }

        let m_mt = 4usize;
        let mut lo_mt = vec![0.0f32; m_mt * hc_lr];
        let mut lo_mt_q = vec![0.0f32; m_mt * hc_lr];
        for tm in 0..m_mt {
            for i in 0..hc_lr {
                lo_mt[tm * hc_lr + i] = (((tm * 53 + i * 23 + 7) % 67) as f32 - 33.0) * 0.04;
            }
            for b in 0..nb {
                let blk = &lo_mt[tm * hc_lr + b * 32..tm * hc_lr + (b + 1) * 32];
                let amax = blk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                let d_s = amax / 127.0f32;
                let id_s = if d_s > 0.0f32 { 127.0f32 / amax } else { 0.0f32 };
                for j in 0..32 {
                    let q = (blk[j] * id_s).round_ties_even().clamp(-127.0, 127.0) as i32;
                    lo_mt_q[tm * hc_lr + b * 32 + j] = (q as f32) * d_s;
                }
            }
        }
        let mut xn_mt = vec![0.0f32; m_mt * hc * d_dim];
        for (i, v) in xn_mt.iter_mut().enumerate() {
            *v = (((i * 31 + 17) % 83) as f32 - 41.0) * 0.03;
        }
        let mut ref_mt = vec![0.0f32; m_mt * d_dim];
        for tm in 0..m_mt {
            for j in 0..d_dim {
                let mut sum = 0.0f32;
                for c in 0..hc {
                    let r = c * d_dim + j;
                    dequantize_row_f32_any(
                        GgmlType::Q8_0,
                        &raw_q8[r * nb * 34..(r + 1) * nb * 34],
                        &mut w_row,
                    );
                    let mut dot = 0.0f64;
                    for kk in 0..hc_lr {
                        dot += (w_row[kk] as f64) * (lo_mt_q[tm * hc_lr + kk] as f64);
                    }
                    let sig = 1.0f32 / (1.0f32 + (-(dot as f32)).exp());
                    sum += xn_mt[(tm * hc + c) * d_dim + j] * sig;
                }
                ref_mt[tm * d_dim + j] = sum / (hc as f32);
            }
        }
        let d_lo_mt = ctx.alloc_bytes(lo_mt.len() * 4)?;
        let d_xn_mt = ctx.alloc_bytes(xn_mt.len() * 4)?;
        let d_mf_mt = ctx.alloc_bytes(m_mt * d_dim * 4)?;
        let d_mq_mt = ctx.alloc_bytes(m_mt * (d_dim / 32) * Q8_1_BLOCK_BYTES)?;
        d_lo_mt.upload_async(&lo_mt, stream)?;
        d_xn_mt.upload_async(&xn_mt, stream)?;
        let mut wp2 = d_w.as_device_ptr();
        let mut lp2 = d_lo_mt.as_device_ptr();
        let mut xnp2 = d_xn_mt.as_device_ptr();
        let mut mf2 = d_mf_mt.as_device_ptr();
        let mut mq2 = d_mq_mt.as_device_ptr();
        let mut mi2 = m_mt as i32;
        let mut p2 = [
            &mut wp2 as *mut u64 as *mut c_void,
            &mut lp2 as *mut u64 as *mut c_void,
            &mut xnp2 as *mut u64 as *mut c_void,
            &mut mf2 as *mut u64 as *mut c_void,
            &mut mq2 as *mut u64 as *mut c_void,
            &mut mi2 as *mut i32 as *mut c_void,
            &mut di_v as *mut i32 as *mut c_void,
            &mut hci as *mut i32 as *mut c_void,
            &mut lri as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_hc_up_mix_q8_0_q8_1_mt ABI.
        unsafe {
            k.hc_up_mix_q8_0_q8_1_mt.launch(
                ((d_dim / 32) as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut p2,
            )?;
        }
        let mut got_mt = vec![0.0f32; m_mt * d_dim];
        d_mf_mt.download_async(&mut got_mt, stream)?;
        stream.synchronize()?;
        for idx in 0..ref_mt.len() {
            if (got_mt[idx] - ref_mt[idx]).abs() > 1e-4 * ref_mt[idx].abs().max(1.0) {
                return Err(format!(
                    "hc_up_mix_q8_0_mt(m=4) parity failed idx={idx} got={} ref={}",
                    got_mt[idx], ref_mt[idx]
                ));
            }
        }
    }

    {
        let m_g = 4usize;
        let k_top = 4usize;
        let n_exp = 16usize;
        let topk_ids: [i32; 16] = [1, 3, 5, 7, 1, 3, 2, 9, 1, 5, 2, 11, 1, 3, 5, 1];
        let mut topk_wts = [0.0f32; 16];
        for (i, w) in topk_wts.iter_mut().enumerate() {
            *w = 0.1 + 0.05 * (i as f32);
        }
        let g_tab: Vec<u64> = (0..n_exp).map(|e| 0x10000 + (e as u64) * 0x100).collect();
        let u_tab: Vec<u64> = (0..n_exp).map(|e| 0x20000 + (e as u64) * 0x100).collect();
        let d_tab: Vec<u64> = (0..n_exp).map(|e| 0x30000 + (e as u64) * 0x100).collect();
        let d_ids = ctx.alloc_bytes(topk_ids.len() * 4)?;
        let d_wts = ctx.alloc_bytes(topk_wts.len() * 4)?;
        let d_gt = ctx.alloc_bytes(n_exp * 8)?;
        let d_ut = ctx.alloc_bytes(n_exp * 8)?;
        let d_dt = ctx.alloc_bytes(n_exp * 8)?;
        let total = m_g * k_top;
        let d_grps = ctx.alloc_bytes((total + 1) * core::mem::size_of::<MoeGroupDesc>())?;
        d_ids.upload_async(&topk_ids, stream)?;
        d_wts.upload_async(&topk_wts, stream)?;
        d_gt.upload_async(&g_tab, stream)?;
        d_ut.upload_async(&u_tab, stream)?;
        d_dt.upload_async(&d_tab, stream)?;
        let mut idp = d_ids.as_device_ptr();
        let mut wtp = d_wts.as_device_ptr();
        let mut gtp = d_gt.as_device_ptr();
        let mut utp = d_ut.as_device_ptr();
        let mut dtp = d_dt.as_device_ptr();
        let mut grp = d_grps.as_device_ptr();
        let mut mi = m_g as i32;
        let mut ki = k_top as i32;
        let mut p = [
            &mut idp as *mut u64 as *mut c_void,
            &mut wtp as *mut u64 as *mut c_void,
            &mut gtp as *mut u64 as *mut c_void,
            &mut utp as *mut u64 as *mut c_void,
            &mut dtp as *mut u64 as *mut c_void,
            &mut grp as *mut u64 as *mut c_void,
            &mut mi as *mut i32 as *mut c_void,
            &mut ki as *mut i32 as *mut c_void,
        ];
        // SAFETY: Argument types match k_moe_build_resident_groups ABI.
        unsafe {
            k.moe_build_resident_groups
                .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
        }
        let mut got_grps = vec![MoeGroupDesc::default(); total + 1];
        let gbytes = (total + 1) * core::mem::size_of::<MoeGroupDesc>();
        // SAFETY: MoeGroupDesc is repr(C) POD matching device struct layout.
        let got_bytes = unsafe {
            core::slice::from_raw_parts_mut(got_grps.as_mut_ptr() as *mut u8, gbytes)
        };
        d_grps.download_async(got_bytes, stream)?;
        stream.synchronize()?;
        let n_g_got = got_grps[total].m_cnt;
        let mut tot_cnt = 0i32;
        let mut w_sum = 0.0f32;
        let mut active_g = 0i32;
        for g in &got_grps[..total] {
            if g.m_cnt == 0 {
                continue;
            }
            if g.m_cnt < 0 || g.m_cnt > 4 || g.mid_base != tot_cnt {
                return Err(format!("moe_build_resident_groups invalid group m_cnt={} mid_base={}", g.m_cnt, g.mid_base));
            }
            for j in 0..(g.m_cnt as usize) {
                w_sum += g.weights[j];
            }
            tot_cnt += g.m_cnt;
            active_g += 1;
        }
        let ref_wsum: f32 = topk_wts.iter().sum();
        if n_g_got != active_g || tot_cnt != total as i32 || (w_sum - ref_wsum).abs() > 1e-5 {
            return Err(format!("moe_build_resident_groups mismatch n_g={n_g_got}/{active_g} tot={tot_cnt} wsum={w_sum} ref={ref_wsum}"));
        }
    }
    verify_wave13_phase13a_kernels(ctx, k, stream)?;
    verify_wave13_phase13b_dflash2_gpu(ctx, k, stream)?;
    verify_wave13b_zero_replay_and_mt80(ctx, k, stream)?;
    verify_wave14a_kernels(ctx, k, stream)?;
    Ok(())
}

fn quantize_f32_q8_1_sim(src: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; src.len()];
    for b in 0..(src.len() / 32) {
        let blk = &src[b * 32..(b + 1) * 32];
        let amax = blk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let d_s = amax / 127.0f32;
        let id_s = if d_s > 0.0f32 { 127.0f32 / amax } else { 0.0f32 };
        for j in 0..32 {
            let q = (blk[j] * id_s).round_ties_even().clamp(-127.0, 127.0) as i32;
            out[b * 32 + j] = (q as f32) * d_s;
        }
    }
    out
}

fn verify_wave13_phase13a_kernels(
    ctx: &CudaContext,
    k: &Kernels,
    stream: &CudaStream,
) -> Result<(), String> {
    {
        let vocab = 248_320usize;
        let mut logits = vec![0.0f32; vocab];
        for (i, v) in logits.iter_mut().enumerate() {
            *v = (((i * 2654435761usize) >> 16) as i32 % 4001 - 2000) as f32 * 0.004;
        }
        logits[123_456] = 11.25;
        logits[200_000] = 11.25;
        logits[42_000] = 10.75;
        let (ref_tok, ref_prob) = argmax_and_top1_prob(&logits);

        let d_lg = ctx.alloc_bytes(vocab * 4)?;
        let d_pm = ctx.alloc_bytes(ARGMAX_PARTS * 4)?;
        let d_ps = ctx.alloc_bytes(ARGMAX_PARTS * 4)?;
        let d_pi = ctx.alloc_bytes(ARGMAX_PARTS * 4)?;
        let m_out = ctx.alloc_mapped_pinned_bytes(64)?;
        d_lg.upload_async(&logits, stream)?;
        {
            let mut lg = d_lg.as_device_ptr();
            let mut pm = d_pm.as_device_ptr();
            let mut ps = d_ps.as_device_ptr();
            let mut pi = d_pi.as_device_ptr();
            let mut vi = vocab as i32;
            let mut p1 = [
                &mut lg as *mut u64 as *mut c_void,
                &mut pm as *mut u64 as *mut c_void,
                &mut ps as *mut u64 as *mut c_void,
                &mut pi as *mut u64 as *mut c_void,
                &mut vi as *mut i32 as *mut c_void,
            ];
            let mut out_p = m_out.as_device_ptr();
            let mut np = ARGMAX_PARTS as i32;
            let mut p2 = [
                &mut pm as *mut u64 as *mut c_void,
                &mut ps as *mut u64 as *mut c_void,
                &mut pi as *mut u64 as *mut c_void,
                &mut out_p as *mut u64 as *mut c_void,
                &mut np as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_argmax_top1_prob_s1 and k_argmax_top1_prob_s2 ABIs.
            unsafe {
                k.argmax_top1_prob_s1.launch((ARGMAX_PARTS as u32, 1, 1), (256, 1, 1), 0, stream, &mut p1)?;
                k.argmax_top1_prob_s2.launch((1, 1, 1), (128, 1, 1), 0, stream, &mut p2)?;
            }
        }
        stream.synchronize()?;
        // SAFETY: m_out is 64-byte mapped-pinned buffer populated before stream sync.
        let (got_tok, got_prob) = unsafe {
            let p = m_out.as_ptr() as *const i32;
            (
                core::ptr::read_volatile(p),
                f32::from_bits(core::ptr::read_volatile(p.add(1)) as u32),
            )
        };
        if got_tok != ref_tok || (got_prob - ref_prob).abs() > 1e-4 {
            return Err(format!(
                "argmax_top1_prob mismatch got=({got_tok}, {got_prob}) ref=({ref_tok}, {ref_prob})"
            ));
        }
    }

    {
        let d_dim = 256usize;
        let hc = 4usize;
        let hc_dim = hc * d_dim;
        let hc_lr = 128usize;
        let mut x_h = vec![0.0f32; hc_dim];
        for (i, v) in x_h.iter_mut().enumerate() {
            *v = (((i * 29 + 11) % 97) as f32 - 48.0) * 0.03;
        }
        let mut w_fused_bf16 = vec![0u16; (hc_lr + hc) * hc_dim];
        for (i, w) in w_fused_bf16.iter_mut().enumerate() {
            let v = (((i * 19 + 5) % 89) as f32 - 44.0) * 0.02;
            *w = (v.to_bits() >> 16) as u16;
        }
        let d_x = ctx.alloc_bytes(hc_dim * 4)?;
        let d_wf = ctx.alloc_bytes(w_fused_bf16.len() * 2)?;
        let d_wd = ctx.alloc_bytes(hc_lr * hc_dim * 2)?;
        let d_wi = ctx.alloc_bytes(hc * hc_dim * 2)?;
        let d_lo = ctx.alloc_bytes(hc_lr * 4)?;
        let d_inj = ctx.alloc_bytes(hc * 4)?;
        d_x.upload_async(&x_h, stream)?;
        d_wf.upload_async(&w_fused_bf16, stream)?;
        d_wd.upload_async(&w_fused_bf16[..hc_lr * hc_dim], stream)?;
        d_wi.upload_async(&w_fused_bf16[hc_lr * hc_dim..], stream)?;
        let mut ref_lo = vec![0.0f32; hc_lr];
        let mut ref_inj = vec![0.0f32; hc];
        for r in 0..(hc_lr + hc) {
            let mut dot = 0.0f64;
            for c in 0..hc_dim {
                let wv = f32::from_bits((w_fused_bf16[r * hc_dim + c] as u32) << 16) as f64;
                dot += wv * x_h[c] as f64;
            }
            let v = (dot / hc as f64) as f32;
            if r < hc_lr {
                ref_lo[r] = v / (1.0f32 + (-v).exp());
            } else {
                ref_inj[r - hc_lr] = v;
            }
        }
        for &(is_split, has_inj) in &[(false, true), (true, true), (false, false)] {
            let mut wd = if is_split { d_wd.as_device_ptr() } else { d_wf.as_device_ptr() };
            let mut wi = if is_split { d_wi.as_device_ptr() } else { 0u64 };
            let mut xp = d_x.as_device_ptr();
            let mut lo = d_lo.as_device_ptr();
            let mut io = if has_inj { d_inj.as_device_ptr() } else { 0u64 };
            let mut lri = hc_lr as i32;
            let mut hci = hc as i32;
            let mut ki = hc_dim as i32;
            let mut p = [
                &mut wd as *mut u64 as *mut c_void,
                &mut wi as *mut u64 as *mut c_void,
                &mut xp as *mut u64 as *mut c_void,
                &mut lo as *mut u64 as *mut c_void,
                &mut io as *mut u64 as *mut c_void,
                &mut lri as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            let grid_x = if has_inj { (hc_lr + hc) as u32 } else { hc_lr as u32 };
            // SAFETY: Argument types match k_hc_down_inject_silu_bf16_m1 ABI.
            unsafe {
                k.hc_down_inject_silu_bf16_m1.launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut p)?;
            }
            let mut got_lo = vec![0.0f32; hc_lr];
            let mut got_inj = vec![0.0f32; hc];
            d_lo.download_async(&mut got_lo, stream)?;
            if has_inj {
                d_inj.download_async(&mut got_inj, stream)?;
            }
            stream.synchronize()?;
            for r in 0..hc_lr {
                if (got_lo[r] - ref_lo[r]).abs() > 2e-4 * ref_lo[r].abs().max(1.0) {
                    return Err(format!(
                        "hc_down_inject_silu_bf16 split={is_split} inj={has_inj} lo[{r}] got={} ref={}",
                        got_lo[r], ref_lo[r]
                    ));
                }
            }
            if has_inj {
                for r in 0..hc {
                    if (got_inj[r] - ref_inj[r]).abs() > 2e-4 * ref_inj[r].abs().max(1.0) {
                        return Err(format!(
                            "hc_down_inject_silu_bf16 split={is_split} inj[{r}] got={} ref={}",
                            got_inj[r], ref_inj[r]
                        ));
                    }
                }
            }
        }

        let nb = hc_dim / 32;
        let to_soa = |raw: &[u8], n_r: usize| -> Vec<u8> {
            let n_b = n_r * nb;
            let mut soa = vec![0u8; raw.len()];
            let (qs, ds) = soa.split_at_mut(n_b * 32);
            for b in 0..n_b {
                let s = &raw[b * 34..(b + 1) * 34];
                ds[b * 2..b * 2 + 2].copy_from_slice(&s[0..2]);
                qs[b * 32..(b + 1) * 32].copy_from_slice(&s[2..34]);
            }
            soa
        };
        let mut raw_q8 = vec![0u8; (hc_lr + hc) * nb * 34];
        fill_pseudo_random_bytes(0x7331, &mut raw_q8);
        sanitize_fp16_scales(GgmlType::Q8_0, &mut raw_q8, hc_dim);
        let soa_fused = to_soa(&raw_q8, hc_lr + hc);
        let soa_down = to_soa(&raw_q8[..hc_lr * nb * 34], hc_lr);
        let soa_inj = to_soa(&raw_q8[hc_lr * nb * 34..], hc);
        let x_q_sim = quantize_f32_q8_1_sim(&x_h);
        let mut w_row = vec![0.0f32; hc_dim];
        for r in 0..(hc_lr + hc) {
            dequantize_row_f32_any(GgmlType::Q8_0, &raw_q8[r * nb * 34..(r + 1) * nb * 34], &mut w_row);
            let mut dot = 0.0f64;
            for c in 0..hc_dim {
                dot += (w_row[c] as f64) * (x_q_sim[c] as f64);
            }
            let v = (dot / hc as f64) as f32;
            if r < hc_lr {
                ref_lo[r] = v / (1.0f32 + (-v).exp());
            } else {
                ref_inj[r - hc_lr] = v;
            }
        }
        let d_xq = ctx.alloc_bytes(nb * Q8_1_BLOCK_BYTES)?;
        {
            let mut xp = d_x.as_device_ptr();
            let mut qp = d_xq.as_device_ptr();
            let mut rows = 1i32;
            let mut ki = hc_dim as i32;
            let mut p0 = [
                &mut xp as *mut u64 as *mut c_void,
                &mut qp as *mut u64 as *mut c_void,
                &mut rows as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_quantize_q8_1 ABI.
            unsafe {
                k.quantize_q8_1.launch((((nb + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, stream, &mut p0)?;
            }
        }
        let d_qwf = ctx.alloc_bytes(soa_fused.len())?;
        let d_qwd = ctx.alloc_bytes(soa_down.len())?;
        let d_qwi = ctx.alloc_bytes(soa_inj.len())?;
        d_qwf.upload_async(&soa_fused, stream)?;
        d_qwd.upload_async(&soa_down, stream)?;
        d_qwi.upload_async(&soa_inj, stream)?;
        for &(is_split, has_inj) in &[(false, true), (true, true), (false, false)] {
            let mut wd = if is_split { d_qwd.as_device_ptr() } else { d_qwf.as_device_ptr() };
            let mut wi = if is_split { d_qwi.as_device_ptr() } else { 0u64 };
            let mut xq = d_xq.as_device_ptr();
            let mut lo = d_lo.as_device_ptr();
            let mut io = if has_inj { d_inj.as_device_ptr() } else { 0u64 };
            let mut nd = if is_split || !has_inj { hc_lr as i32 } else { (hc_lr + hc) as i32 };
            if !is_split && !has_inj {
                wd = d_qwd.as_device_ptr();
            }
            let mut lri = hc_lr as i32;
            let mut hci = hc as i32;
            let mut ki = hc_dim as i32;
            let mut p = [
                &mut wd as *mut u64 as *mut c_void,
                &mut wi as *mut u64 as *mut c_void,
                &mut xq as *mut u64 as *mut c_void,
                &mut lo as *mut u64 as *mut c_void,
                &mut io as *mut u64 as *mut c_void,
                &mut nd as *mut i32 as *mut c_void,
                &mut lri as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            let grid_x = if has_inj { (hc_lr + hc) as u32 } else { hc_lr as u32 };
            // SAFETY: Argument types match k_hc_down_inject_silu_q8_0_soa_m1 ABI.
            unsafe {
                k.hc_down_inject_silu_q8_0_soa_m1.launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut p)?;
            }
            let mut got_lo = vec![0.0f32; hc_lr];
            let mut got_inj = vec![0.0f32; hc];
            d_lo.download_async(&mut got_lo, stream)?;
            if has_inj {
                d_inj.download_async(&mut got_inj, stream)?;
            }
            stream.synchronize()?;
            for r in 0..hc_lr {
                if (got_lo[r] - ref_lo[r]).abs() > 2e-4 * ref_lo[r].abs().max(1.0) {
                    return Err(format!(
                        "hc_down_inject_silu_q8_0_soa split={is_split} inj={has_inj} lo[{r}] got={} ref={}",
                        got_lo[r], ref_lo[r]
                    ));
                }
            }
            if has_inj {
                for r in 0..hc {
                    if (got_inj[r] - ref_inj[r]).abs() > 2e-4 * ref_inj[r].abs().max(1.0) {
                        return Err(format!(
                            "hc_down_inject_silu_q8_0_soa split={is_split} inj[{r}] got={} ref={}",
                            got_inj[r], ref_inj[r]
                        ));
                    }
                }
            }
        }

        let m_tap = 4usize;
        let n_taps = 5usize;
        let tap_slot = 2usize;
        let mut res_hc = vec![0.0f32; m_tap * hc_dim];
        for (i, v) in res_hc.iter_mut().enumerate() {
            *v = (((i * 17 + 3) % 73) as f32 - 36.0) * 0.05;
        }
        let d_rh = ctx.alloc_bytes(res_hc.len() * 4)?;
        let d_wn = ctx.alloc_bytes(hc_dim * 4)?;
        let d_yf = ctx.alloc_bytes(hc_dim * 4)?;
        let d_taps = ctx.alloc_bytes(m_tap * n_taps * d_dim * 4)?;
        d_rh.upload_async(&res_hc, stream)?;
        d_wn.upload_async(&vec![1.0f32; hc_dim], stream)?;
        d_taps.memset_zero_async(0, m_tap * n_taps * d_dim * 4, stream)?;
        {
            let mut rh = d_rh.as_device_ptr();
            let mut wn = d_wn.as_device_ptr();
            let mut yf = d_yf.as_device_ptr();
            let mut yq = 0u64;
            let mut mi = 1i32;
            let mut di = d_dim as i32;
            let mut hci = hc as i32;
            let mut eps = 1e-6f32;
            let mut p_norm = [
                &mut rh as *mut u64 as *mut c_void,
                &mut wn as *mut u64 as *mut c_void,
                &mut yf as *mut u64 as *mut c_void,
                &mut yq as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut eps as *mut f32 as *mut c_void,
            ];
            let mut dt = d_taps.as_device_ptr();
            let mut mt = m_tap as i32;
            let mut ts = tap_slot as i32;
            let mut nt = n_taps as i32;
            let mut p_tap = [
                &mut rh as *mut u64 as *mut c_void,
                &mut dt as *mut u64 as *mut c_void,
                &mut mt as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
                &mut hci as *mut i32 as *mut c_void,
                &mut ts as *mut i32 as *mut c_void,
                &mut nt as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_hc_grouped_rmsnorm_q8_1(xn_q8=0) and k_hc_mean_tap_f32 ABIs.
            unsafe {
                k.hc_grouped_rmsnorm_q8_1.launch((hc as u32, 1, 1), (256, 1, 1), 0, stream, &mut p_norm)?;
                k.hc_mean_tap_f32.launch((((m_tap * d_dim + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p_tap)?;
            }
        }
        let mut got_taps = vec![0.0f32; m_tap * n_taps * d_dim];
        d_taps.download_async(&mut got_taps, stream)?;
        stream.synchronize()?;
        for t in 0..m_tap {
            for j in 0..d_dim {
                let mut s = 0.0f32;
                for c in 0..hc {
                    s += res_hc[(t * hc + c) * d_dim + j];
                }
                let exp = s / (hc as f32);
                let got = got_taps[t * n_taps * d_dim + tap_slot * d_dim + j];
                if (got - exp).abs() > 1e-5 {
                    return Err(format!("hc_mean_tap_f32 mismatch t={t} j={j} got={got} ref={exp}"));
                }
            }
        }
    }

    {
        let m_db = 4usize;
        let k_top = 4usize;
        let d_dim = 256usize;
        let n_exp = 16usize;
        let total = m_db * k_top;
        let ids_h: [i32; 16] = [1, 2, 3, 4, 1, 5, 3, 6, 1, 2, 7, 8, 1, 3, 9, 10];
        let mut wts_h = [0.0f32; 16];
        for (i, w) in wts_h.iter_mut().enumerate() {
            *w = 0.1 + 0.02 * (i as f32);
        }
        let mut x_h = vec![0.0f32; m_db * d_dim];
        let mut out_init = vec![0.0f32; m_db * d_dim];
        let mut cpu_add = vec![0.0f32; m_db * d_dim];
        for i in 0..(m_db * d_dim) {
            x_h[i] = ((i % 41) as f32 - 20.0) * 0.05;
            out_init[i] = ((i % 29) as f32 - 14.0) * 0.04;
            cpu_add[i] = ((i % 37) as f32 - 18.0) * 0.03;
        }
        let mut g_tab = vec![0u64; n_exp];
        let mut u_tab = vec![0u64; n_exp];
        let mut d_tab = vec![0u64; n_exp];
        for e in [1usize, 2, 3, 5] {
            g_tab[e] = 0x10000 + (e as u64) * 0x100;
            u_tab[e] = 0x20000 + (e as u64) * 0x100;
            d_tab[e] = 0x30000 + (e as u64) * 0x100;
        }
        let d_x = ctx.alloc_bytes(m_db * d_dim * 4)?;
        let d_ids = ctx.alloc_bytes(total * 4)?;
        let d_wts = ctx.alloc_bytes(total * 4)?;
        let d_gt = ctx.alloc_bytes(n_exp * 8)?;
        let d_ut = ctx.alloc_bytes(n_exp * 8)?;
        let d_dt = ctx.alloc_bytes(n_exp * 8)?;
        let d_grps = ctx.alloc_bytes((total + 1) * core::mem::size_of::<MoeGroupDesc>())?;
        let d_dst = ctx.alloc_bytes(m_db * d_dim * 4)?;
        let m_x = ctx.alloc_mapped_pinned_bytes(m_db * d_dim * 4)?;
        let m_ids = ctx.alloc_mapped_pinned_bytes(total * 4)?;
        let m_wts = ctx.alloc_mapped_pinned_bytes(total * 4)?;
        let mut m_out = ctx.alloc_mapped_pinned_bytes(m_db * d_dim * 4)?;
        let mut m_seq = ctx.alloc_mapped_pinned_bytes(64)?;
        d_x.upload_async(&x_h, stream)?;
        d_ids.upload_async(&ids_h, stream)?;
        d_wts.upload_async(&wts_h, stream)?;
        d_gt.upload_async(&g_tab, stream)?;
        d_ut.upload_async(&u_tab, stream)?;
        d_dt.upload_async(&d_tab, stream)?;
        d_dst.upload_async(&out_init, stream)?;
        // SAFETY: m_seq and m_out are page-aligned mapped-pinned buffers idle before launch.
        unsafe {
            core::ptr::write_volatile(m_seq.as_mut_ptr() as *mut u32, 0);
            core::ptr::copy_nonoverlapping(
                cpu_add.as_ptr(),
                m_out.as_mut_ptr() as *mut f32,
                cpu_add.len(),
            );
        }
        {
            let mut xp = d_x.as_device_ptr();
            let mut idp = d_ids.as_device_ptr();
            let mut wtp = d_wts.as_device_ptr();
            let mut gtp = d_gt.as_device_ptr();
            let mut utp = d_ut.as_device_ptr();
            let mut dtp = d_dt.as_device_ptr();
            let mut gp = d_grps.as_device_ptr();
            let mut xo = m_x.as_device_ptr();
            let mut io = m_ids.as_device_ptr();
            let mut wo = m_wts.as_device_ptr();
            let mut seq = m_seq.as_device_ptr();
            let mut mi = m_db as i32;
            let mut di = d_dim as i32;
            let mut ki = k_top as i32;
            let mut p1 = [
                &mut xp as *mut u64 as *mut c_void,
                &mut idp as *mut u64 as *mut c_void,
                &mut wtp as *mut u64 as *mut c_void,
                &mut gtp as *mut u64 as *mut c_void,
                &mut utp as *mut u64 as *mut c_void,
                &mut dtp as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut xo as *mut u64 as *mut c_void,
                &mut io as *mut u64 as *mut c_void,
                &mut wo as *mut u64 as *mut c_void,
                &mut seq as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            let mut dstp = d_dst.as_device_ptr();
            let mut srcp = m_out.as_device_ptr();
            let mut si = total as i32;
            let mut tot = (m_db * d_dim) as i32;
            let mut p2 = [
                &mut dstp as *mut u64 as *mut c_void,
                &mut srcp as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut si as *mut i32 as *mut c_void,
                &mut tot as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_doorbell_publish_res_mt and k_add_from_mapped_if_miss_mt ABIs.
            unsafe {
                k.doorbell_publish_res_mt.launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p1)?;
                k.add_from_mapped_if_miss_mt.launch(
                    ((((m_db * d_dim / 4) + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p2,
                )?;
            }
        }
        let mut got_dst = vec![0.0f32; m_db * d_dim];
        d_dst.download_async(&mut got_dst, stream)?;
        stream.synchronize()?;
        // SAFETY: m_seq and m_x are valid after stream sync.
        let seq_val = unsafe { core::ptr::read_volatile(m_seq.as_ptr() as *const u32) };
        if seq_val != 1 {
            return Err(format!("doorbell_publish_res_mt seq mismatch got={seq_val} exp=1"));
        }
        // SAFETY: m_x holds m_db * d_dim floats written by GPU before stream sync.
        let got_mx = unsafe { core::slice::from_raw_parts(m_x.as_ptr() as *const f32, m_db * d_dim) };
        for i in 0..(m_db * d_dim) {
            if (got_mx[i] - x_h[i]).abs() > 1e-6 {
                return Err(format!("doorbell_publish_res_mt x copy mismatch i={i}"));
            }
            let exp = out_init[i] + cpu_add[i];
            if (got_dst[i] - exp).abs() > 1e-5 {
                return Err(format!(
                    "add_from_mapped_if_miss_mt mismatch i={i} got={} ref={exp}",
                    got_dst[i]
                ));
            }
        }
    }

    {
        let d_iq3s = ctx.alloc_bytes(IQ3S_GRID.len() * 4)?;
        let d_iq3xxs = ctx.alloc_bytes(IQ3XXS_GRID.len() * 4)?;
        let d_iq2s = ctx.alloc_bytes(IQ2S_GRID.len() * 8)?;
        let d_iq2xs = ctx.alloc_bytes(IQ2XS_GRID.len() * 8)?;
        let d_iq2xxs = ctx.alloc_bytes(IQ2XXS_GRID.len() * 8)?;
        d_iq3s.upload_async(&IQ3S_GRID, stream)?;
        d_iq3xxs.upload_async(&IQ3XXS_GRID, stream)?;
        d_iq2s.upload_async(&IQ2S_GRID, stream)?;
        d_iq2xs.upload_async(&IQ2XS_GRID, stream)?;
        d_iq2xxs.upload_async(&IQ2XXS_GRID, stream)?;

        let n_toks = 48usize;
        let m_e = 37usize;
        let d_dim = 256usize;
        let ff_exp = 256usize;
        let mut x_all = vec![0.0f32; n_toks * d_dim];
        for (i, v) in x_all.iter_mut().enumerate() {
            *v = (((i * 37 + 13) % 101) as f32 - 50.0) * 0.025;
        }
        let mut tok_ids = Vec::with_capacity(m_e);
        let mut tok_wts = Vec::with_capacity(m_e);
        for i in 0..m_e {
            tok_ids.push(((i * 7 + 3) % n_toks) as i32);
            tok_wts.push(0.15 + 0.02 * (i % 9) as f32);
        }
        let d_x_all = ctx.alloc_bytes(x_all.len() * 4)?;
        let d_tids = ctx.alloc_bytes(m_e * 4)?;
        let d_twts = ctx.alloc_bytes(m_e * 4)?;
        let d_xq8 = ctx.alloc_bytes(m_e * (d_dim / 32) * Q8_1_BLOCK_BYTES)?;
        let d_midq8 = ctx.alloc_bytes(m_e * (ff_exp / 32) * Q8_1_BLOCK_BYTES)?;
        let d_out = ctx.alloc_bytes(n_toks * d_dim * 4)?;
        d_x_all.upload_async(&x_all, stream)?;
        d_tids.upload_async(&tok_ids, stream)?;
        d_twts.upload_async(&tok_wts, stream)?;

        let mut x_gath_q = vec![0.0f32; m_e * d_dim];
        for r in 0..m_e {
            let t = tok_ids[r] as usize;
            let q = quantize_f32_q8_1_sim(&x_all[t * d_dim..(t + 1) * d_dim]);
            x_gath_q[r * d_dim..(r + 1) * d_dim].copy_from_slice(&q);
        }
        {
            let mut src = d_x_all.as_device_ptr();
            let mut ids = d_tids.as_device_ptr();
            let mut dst = d_xq8.as_device_ptr();
            let mut mi = m_e as i32;
            let mut di = d_dim as i32;
            let mut p = [
                &mut src as *mut u64 as *mut c_void,
                &mut ids as *mut u64 as *mut c_void,
                &mut dst as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
            ];
            let gx = (((m_e * (d_dim / 32)) + 3) / 4) as u32;
            // SAFETY: Argument types match k_gather_rows_f32_to_q8_1 ABI.
            unsafe {
                k.gather_rows_f32_to_q8_1.launch((gx, 1, 1), (128, 1, 1), 0, stream, &mut p)?;
            }
        }

        let tc_tys = [
            GgmlType::IQ3_S,
            GgmlType::IQ3_XXS,
            GgmlType::IQ2_S,
            GgmlType::IQ2_XS,
            GgmlType::IQ2_XXS,
            GgmlType::IQ4_XS,
            GgmlType::IQ4_NL,
            GgmlType::Q2_0,
        ];
        for (ti, &ty) in tc_tys.iter().enumerate() {
            let rb_gu = ty.nbytes(d_dim).map_err(|e| e.to_string())?;
            let rb_dn = ty.nbytes(ff_exp).map_err(|e| e.to_string())?;
            let mut raw_g = vec![0u8; ff_exp * rb_gu];
            let mut raw_u = vec![0u8; ff_exp * rb_gu];
            let mut raw_d = vec![0u8; d_dim * rb_dn];
            fill_pseudo_random_bytes(0x3100 + ti as u64 * 3, &mut raw_g);
            fill_pseudo_random_bytes(0x3101 + ti as u64 * 3, &mut raw_u);
            fill_pseudo_random_bytes(0x3102 + ti as u64 * 3, &mut raw_d);
            sanitize_fp16_scales(ty, &mut raw_g, d_dim);
            sanitize_fp16_scales(ty, &mut raw_u, d_dim);
            sanitize_fp16_scales(ty, &mut raw_d, ff_exp);

            let mut wg_f = vec![0.0f32; ff_exp * d_dim];
            let mut wu_f = vec![0.0f32; ff_exp * d_dim];
            let mut wd_f = vec![0.0f32; d_dim * ff_exp];
            for r in 0..ff_exp {
                dequantize_row_f32_any(ty, &raw_g[r * rb_gu..(r + 1) * rb_gu], &mut wg_f[r * d_dim..(r + 1) * d_dim]);
                dequantize_row_f32_any(ty, &raw_u[r * rb_gu..(r + 1) * rb_gu], &mut wu_f[r * d_dim..(r + 1) * d_dim]);
            }
            for r in 0..d_dim {
                dequantize_row_f32_any(ty, &raw_d[r * rb_dn..(r + 1) * rb_dn], &mut wd_f[r * ff_exp..(r + 1) * ff_exp]);
            }

            let mut ref_out = vec![0.0f64; n_toks * d_dim];
            let mut mid_row = vec![0.0f32; ff_exp];
            for r in 0..m_e {
                let x_r = &x_gath_q[r * d_dim..(r + 1) * d_dim];
                for j in 0..ff_exp {
                    let mut g_acc = 0.0f64;
                    let mut u_acc = 0.0f64;
                    for c in 0..d_dim {
                        g_acc += (wg_f[j * d_dim + c] as f64) * (x_r[c] as f64);
                        u_acc += (wu_f[j * d_dim + c] as f64) * (x_r[c] as f64);
                    }
                    let gf = g_acc as f32;
                    mid_row[j] = (gf / (1.0f32 + (-gf).exp())) * (u_acc as f32);
                }
                let mid_q = quantize_f32_q8_1_sim(&mid_row);
                let tid = tok_ids[r] as usize;
                let wt = tok_wts[r] as f64;
                for n in 0..d_dim {
                    let mut d_acc = 0.0f64;
                    for c in 0..ff_exp {
                        d_acc += (wd_f[n * ff_exp + c] as f64) * (mid_q[c] as f64);
                    }
                    ref_out[tid * d_dim + n] += d_acc * wt;
                }
            }

            let d_wg = ctx.alloc_bytes(raw_g.len())?;
            let d_wu = ctx.alloc_bytes(raw_u.len())?;
            let d_wd = ctx.alloc_bytes(raw_d.len())?;
            for &is_soa16 in &[false, true] {
                d_wg.upload_async(&raw_g, stream)?;
                d_wu.upload_async(&raw_u, stream)?;
                d_wd.upload_async(&raw_d, stream)?;
                if is_soa16 {
                    Qwen4Runtime::repack_soa16_matrix(k, ty, d_wg.as_device_ptr(), ff_exp, d_dim, stream)?;
                    Qwen4Runtime::repack_soa16_matrix(k, ty, d_wu.as_device_ptr(), ff_exp, d_dim, stream)?;
                    Qwen4Runtime::repack_soa16_matrix(k, ty, d_wd.as_device_ptr(), d_dim, ff_exp, stream)?;
                }
                d_out.memset_zero_async(0, n_toks * d_dim * 4, stream)?;

                let mut wg = d_wg.as_device_ptr();
                let mut wu = d_wu.as_device_ptr();
                let mut wd = d_wd.as_device_ptr();
                let mut xq = d_xq8.as_device_ptr();
                let mut mq = d_midq8.as_device_ptr();
                let mut ids = d_tids.as_device_ptr();
                let mut wts = d_twts.as_device_ptr();
                let mut outp = d_out.as_device_ptr();
                let mut soa = if is_soa16 { 1i32 } else { 0i32 };
                let mut mi = m_e as i32;
                let mut ffi = ff_exp as i32;
                let mut di = d_dim as i32;
                let gx_gu = ((ff_exp + 31) / 32) as u32;
                let gx_dn = ((d_dim + 31) / 32) as u32;
                let gy = ((m_e + 31) / 32) as u32;

                match ty {
                    GgmlType::IQ4_XS | GgmlType::IQ4_NL | GgmlType::Q2_0 => {
                        let (f_gu, f_dn) = match ty {
                            GgmlType::IQ4_XS => (&k.moe_tc_i8_iq4_xs_gu, &k.moe_tc_i8_iq4_xs_dn),
                            GgmlType::IQ4_NL => (&k.moe_tc_i8_iq4_nl_gu, &k.moe_tc_i8_iq4_nl_dn),
                            GgmlType::Q2_0 => (&k.moe_tc_i8_q2_0_gu, &k.moe_tc_i8_q2_0_dn),
                            _ => unreachable!(),
                        };
                        let mut p_gu = [
                            &mut wg as *mut u64 as *mut c_void,
                            &mut wu as *mut u64 as *mut c_void,
                            &mut xq as *mut u64 as *mut c_void,
                            &mut mq as *mut u64 as *mut c_void,
                            &mut soa as *mut i32 as *mut c_void,
                            &mut mi as *mut i32 as *mut c_void,
                            &mut ffi as *mut i32 as *mut c_void,
                            &mut di as *mut i32 as *mut c_void,
                        ];
                        let mut p_dn = [
                            &mut wd as *mut u64 as *mut c_void,
                            &mut mq as *mut u64 as *mut c_void,
                            &mut ids as *mut u64 as *mut c_void,
                            &mut wts as *mut u64 as *mut c_void,
                            &mut outp as *mut u64 as *mut c_void,
                            &mut soa as *mut i32 as *mut c_void,
                            &mut mi as *mut i32 as *mut c_void,
                            &mut di as *mut i32 as *mut c_void,
                            &mut ffi as *mut i32 as *mut c_void,
                        ];
                        // SAFETY: Argument types match k_moe_prefill_tc_i8_*_{gu_q8,dn_scatter} ABIs.
                        unsafe {
                            f_gu.launch((gx_gu, gy, 1), (128, 1, 1), 0, stream, &mut p_gu)?;
                            f_dn.launch((gx_dn, gy, 1), (128, 1, 1), 0, stream, &mut p_dn)?;
                        }
                    }
                    _ => {
                        let (f_gu, f_dn, mut gp) = match ty {
                            GgmlType::IQ3_S => (&k.moe_tc_i8_iq3_s_gu, &k.moe_tc_i8_iq3_s_dn, d_iq3s.as_device_ptr()),
                            GgmlType::IQ3_XXS => (&k.moe_tc_i8_iq3_xxs_gu, &k.moe_tc_i8_iq3_xxs_dn, d_iq3xxs.as_device_ptr()),
                            GgmlType::IQ2_S => (&k.moe_tc_i8_iq2_s_gu, &k.moe_tc_i8_iq2_s_dn, d_iq2s.as_device_ptr()),
                            GgmlType::IQ2_XS => (&k.moe_tc_i8_iq2_xs_gu, &k.moe_tc_i8_iq2_xs_dn, d_iq2xs.as_device_ptr()),
                            GgmlType::IQ2_XXS => (&k.moe_tc_i8_iq2_xxs_gu, &k.moe_tc_i8_iq2_xxs_dn, d_iq2xxs.as_device_ptr()),
                            _ => unreachable!(),
                        };
                        let mut p_gu = [
                            &mut wg as *mut u64 as *mut c_void,
                            &mut wu as *mut u64 as *mut c_void,
                            &mut xq as *mut u64 as *mut c_void,
                            &mut mq as *mut u64 as *mut c_void,
                            &mut gp as *mut u64 as *mut c_void,
                            &mut soa as *mut i32 as *mut c_void,
                            &mut mi as *mut i32 as *mut c_void,
                            &mut ffi as *mut i32 as *mut c_void,
                            &mut di as *mut i32 as *mut c_void,
                        ];
                        let mut p_dn = [
                            &mut wd as *mut u64 as *mut c_void,
                            &mut mq as *mut u64 as *mut c_void,
                            &mut ids as *mut u64 as *mut c_void,
                            &mut wts as *mut u64 as *mut c_void,
                            &mut outp as *mut u64 as *mut c_void,
                            &mut gp as *mut u64 as *mut c_void,
                            &mut soa as *mut i32 as *mut c_void,
                            &mut mi as *mut i32 as *mut c_void,
                            &mut di as *mut i32 as *mut c_void,
                            &mut ffi as *mut i32 as *mut c_void,
                        ];
                        // SAFETY: Argument types match k_moe_prefill_tc_i8_iq*_{gu_q8,dn_scatter} ABIs.
                        unsafe {
                            f_gu.launch((gx_gu, gy, 1), (128, 1, 1), 0, stream, &mut p_gu)?;
                            f_dn.launch((gx_dn, gy, 1), (128, 1, 1), 0, stream, &mut p_dn)?;
                        }
                    }
                }
                let mut got_out = vec![0.0f32; n_toks * d_dim];
                d_out.download_async(&mut got_out, stream)?;
                stream.synchronize()?;
                let mut sum_sq_err = 0.0f64;
                let mut sum_sq_ref = 0.0f64;
                for i in 0..got_out.len() {
                    let e = got_out[i] as f64 - ref_out[i];
                    sum_sq_err += e * e;
                    sum_sq_ref += ref_out[i] * ref_out[i];
                }
                let rel_l2 = (sum_sq_err / sum_sq_ref.max(1e-12)).sqrt();
                if rel_l2 > 1e-3 {
                    return Err(format!(
                        "moe_prefill_tc_i8 {ty:?} soa16={is_soa16} parity failed rel_l2={rel_l2:.3e}"
                    ));
                }
            }
        }
    }
    Ok(())
}

fn df2_synth_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15u64;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let u = s.wrapping_mul(0x2545_f491_4f6c_dd1du64);
        let f = (((u >> 40) as f32) / 16_777_216.0f32) * 2.0f32 - 1.0f32;
        out.push(f * scale);
    }
    out
}

fn df2_encode_f32_le(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn df2_encode_mat(dt: Dflash2Dtype, vals: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    match dt {
        Dflash2Dtype::Q4_0 => quant_q4_0_matrix(vals, rows, cols),
        Dflash2Dtype::Q8_0 => quant_q8_0_matrix(vals, rows, cols),
        Dflash2Dtype::F32 => df2_encode_f32_le(vals),
        Dflash2Dtype::Bf16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                let u = (v.to_bits() >> 16) as u16;
                out.extend_from_slice(&u.to_le_bytes());
            }
            out
        }
    }
}

fn df2_repack_q8_0_soa(raw: &[u8]) -> Vec<u8> {
    let n_blks = raw.len() / 34;
    let mut out = vec![0u8; raw.len()];
    let (qs_all, d_all) = out.split_at_mut(n_blks * 32);
    for b in 0..n_blks {
        let src = &raw[b * 34..(b + 1) * 34];
        d_all[b * 2..b * 2 + 2].copy_from_slice(&src[0..2]);
        qs_all[b * 32..(b + 1) * 32].copy_from_slice(&src[2..34]);
    }
    out
}

fn verify_wave13_phase13b_dflash2_gpu(
    ctx: &CudaContext,
    k: &Kernels,
    stream: &CudaStream,
) -> Result<(), String> {
    let cases = [
        (Dflash2Dtype::Q4_0, Dflash2Dtype::Q4_0, true, true, false),
        (Dflash2Dtype::Q8_0, Dflash2Dtype::F32, false, true, false),
        (Dflash2Dtype::F32, Dflash2Dtype::F32, false, false, false),
        (Dflash2Dtype::Q4_0, Dflash2Dtype::Q4_0, true, false, true),
    ];
    for (ci, &(mat_dt, cb_dt, use_pruned, do_log_roundtrip, causal)) in cases.iter().enumerate() {
        let cfg = Dflash2Config {
            hidden: 64,
            layers: 2,
            heads: 4,
            kv_heads: 2,
            head_dim: 32,
            inter: 128,
            window: 16,
            rope_theta: 10000.0,
            eps: 1e-6,
            block: 8,
            conv_group: 16,
            conv_kernel: 2,
            mask_token: 7,
            rank: 32,
            top_k: 8,
            taps: vec![0, 1],
            vocab: 64,
            causal,
            source: Some("self-test".to_string()),
        };
        let n = cfg.hidden;
        let q_dim = cfg.heads * cfg.head_dim;
        let kv_dim = cfg.kv_heads * cfg.head_dim;
        let cpr = cfg.conv_proj_rows();
        let cbr = 2 * cfg.conv_kernel;
        let s0 = 0x51a7_0000u64 + (ci as u64) * 1009;

        let mut owned: Vec<(String, Dflash2Dtype, usize, usize, Vec<u8>)> = Vec::new();
        owned.push((
            "fc.weight".to_string(),
            mat_dt,
            n,
            cfg.tap_dim(),
            df2_encode_mat(mat_dt, &df2_synth_vec(s0 + 1, n * cfg.tap_dim(), 0.25), n, cfg.tap_dim()),
        ));
        let mut ones_n = vec![1.0f32; n];
        for (i, v) in ones_n.iter_mut().enumerate() {
            *v = 0.85 + 0.005 * (i as f32);
        }
        owned.push(("hidden_norm.weight".to_string(), Dflash2Dtype::F32, n, 1, df2_encode_f32_le(&ones_n)));
        owned.push(("norm.weight".to_string(), Dflash2Dtype::F32, n, 1, df2_encode_f32_le(&ones_n)));

        for l in 0..cfg.layers {
            let p = format!("layers.{l}.");
            let ls = s0 + 100 + (l as u64) * 37;
            owned.push((format!("{p}self_attn.q_proj.weight"), mat_dt, q_dim, n, df2_encode_mat(mat_dt, &df2_synth_vec(ls + 1, q_dim * n, 0.2), q_dim, n)));
            owned.push((format!("{p}self_attn.k_proj.weight"), mat_dt, kv_dim, n, df2_encode_mat(mat_dt, &df2_synth_vec(ls + 2, kv_dim * n, 0.2), kv_dim, n)));
            owned.push((format!("{p}self_attn.v_proj.weight"), mat_dt, kv_dim, n, df2_encode_mat(mat_dt, &df2_synth_vec(ls + 3, kv_dim * n, 0.2), kv_dim, n)));
            owned.push((format!("{p}self_attn.o_proj.weight"), mat_dt, n, q_dim, df2_encode_mat(mat_dt, &df2_synth_vec(ls + 4, n * q_dim, 0.2), n, q_dim)));
            let qn_v: Vec<f32> = (0..cfg.head_dim).map(|i| 0.9 + 0.004 * (i as f32)).collect();
            owned.push((format!("{p}self_attn.q_norm.weight"), Dflash2Dtype::F32, cfg.head_dim, 1, df2_encode_f32_le(&qn_v)));
            owned.push((format!("{p}self_attn.k_norm.weight"), Dflash2Dtype::F32, cfg.head_dim, 1, df2_encode_f32_le(&qn_v)));
            owned.push((format!("{p}mlp.gate_proj.weight"), mat_dt, cfg.inter, n, df2_encode_mat(mat_dt, &df2_synth_vec(ls + 5, cfg.inter * n, 0.2), cfg.inter, n)));
            owned.push((format!("{p}mlp.up_proj.weight"), mat_dt, cfg.inter, n, df2_encode_mat(mat_dt, &df2_synth_vec(ls + 6, cfg.inter * n, 0.2), cfg.inter, n)));
            owned.push((format!("{p}mlp.down_proj.weight"), mat_dt, n, cfg.inter, df2_encode_mat(mat_dt, &df2_synth_vec(ls + 7, n * cfg.inter, 0.2), n, cfg.inter)));
            owned.push((format!("{p}attention_conv.kernel_projection.weight"), mat_dt, cpr, n, df2_encode_mat(mat_dt, &df2_synth_vec(ls + 8, cpr * n, 0.15), cpr, n)));
            owned.push((format!("{p}attention_conv.base_kernel"), Dflash2Dtype::F32, cbr, n, df2_encode_f32_le(&df2_synth_vec(ls + 9, cbr * n, 0.35))));
            owned.push((format!("{p}mlp_conv.kernel_projection.weight"), mat_dt, cpr, n, df2_encode_mat(mat_dt, &df2_synth_vec(ls + 10, cpr * n, 0.15), cpr, n)));
            owned.push((format!("{p}mlp_conv.base_kernel"), Dflash2Dtype::F32, cbr, n, df2_encode_f32_le(&df2_synth_vec(ls + 11, cbr * n, 0.35))));
            owned.push((format!("{p}input_layernorm.weight"), Dflash2Dtype::F32, n, 1, df2_encode_f32_le(&ones_n)));
            owned.push((format!("{p}post_attention_layernorm.weight"), Dflash2Dtype::F32, n, 1, df2_encode_f32_le(&ones_n)));
        }

        owned.push((
            "candidate_selector.hidden_projection.weight".to_string(),
            mat_dt,
            cfg.rank,
            n,
            df2_encode_mat(mat_dt, &df2_synth_vec(s0 + 501, cfg.rank * n, 0.4), cfg.rank, n),
        ));
        owned.push((
            "candidate_selector.predecessor_codebook".to_string(),
            cb_dt,
            cfg.vocab,
            cfg.rank,
            df2_encode_mat(cb_dt, &df2_synth_vec(s0 + 502, cfg.vocab * cfg.rank, 0.6), cfg.vocab, cfg.rank),
        ));
        owned.push((
            "candidate_selector.successor_codebook".to_string(),
            cb_dt,
            cfg.vocab,
            cfg.rank,
            df2_encode_mat(cb_dt, &df2_synth_vec(s0 + 503, cfg.vocab * cfg.rank, 0.6), cfg.vocab, cfg.rank),
        ));

        let refs: Vec<(&str, Dflash2Dtype, usize, usize, &[u8])> = owned
            .iter()
            .map(|(nm, dt, r, c, b)| (nm.as_str(), *dt, *r, *c, b.as_slice()))
            .collect();
        let pack_bytes = encode_df2p_pack(&cfg, &refs)?;
        let pack = Dflash2Pack::from_bytes(&pack_bytes)?;

        let dv = if use_pruned {
            let ids: Vec<i32> = (0..40).map(|i| ((i * 3 + 1) % cfg.vocab) as i32).collect();
            Some(Dflash2DraftVocab { ids })
        } else {
            None
        };

        let df_gpu = Dflash2GpuState::from_pack(ctx, &pack, dv.as_ref(), 1, 64, stream)?;

        let emb_f32 = df2_synth_vec(s0 + 601, cfg.vocab * n, 0.5);
        let emb_buf = ctx.alloc_bytes(emb_f32.len() * 4)?;
        emb_buf.upload_async(&emb_f32, stream)?;
        let token_embd = DevWeight {
            buf: emb_buf,
            ty: GgmlType::F32,
            is_q8_soa: false,
            n_rows: cfg.vocab,
            n_cols: n,
        };

        let head_raw_f32 = df2_synth_vec(s0 + 602, cfg.vocab * n, 0.9);
        let (output_weight, head_ref_f64): (DevWeight, Vec<f64>) = if use_pruned {
            let q8_raw = quant_q8_0_matrix(&head_raw_f32, cfg.vocab, n);
            let mut ref_f64 = vec![0.0f64; cfg.vocab * n];
            let rb = (n / 32) * 34;
            for r in 0..cfg.vocab {
                let mut row_f32 = vec![0.0f32; n];
                dequantize_row_f32_any(GgmlType::Q8_0, &q8_raw[r * rb..(r + 1) * rb], &mut row_f32);
                for c in 0..n {
                    ref_f64[r * n + c] = row_f32[c] as f64;
                }
            }
            let q8_soa = df2_repack_q8_0_soa(&q8_raw);
            let wbuf = ctx.alloc_bytes(q8_soa.len())?;
            wbuf.upload_async(&q8_soa, stream)?;
            (
                DevWeight {
                    buf: wbuf,
                    ty: GgmlType::Q8_0,
                    is_q8_soa: true,
                    n_rows: cfg.vocab,
                    n_cols: n,
                },
                ref_f64,
            )
        } else {
            let wbuf = ctx.alloc_bytes(head_raw_f32.len() * 4)?;
            wbuf.upload_async(&head_raw_f32, stream)?;
            (
                DevWeight {
                    buf: wbuf,
                    ty: GgmlType::F32,
                    is_q8_soa: false,
                    n_rows: cfg.vocab,
                    n_cols: n,
                },
                head_raw_f32.iter().map(|&v| v as f64).collect(),
            )
        };

        let n_ctx = 18usize;
        let taps_f32 = df2_synth_vec(s0 + 701, n_ctx * cfg.tap_dim(), 0.45);
        let taps_f64: Vec<f64> = taps_f32.iter().map(|&v| v as f64).collect();
        let ctx_f64 = dflash2_build_context_f64(&pack, &taps_f64, n_ctx)?;

        let pre_m = 12usize;
        let d_tap_part = ctx.alloc_bytes(pre_m * n * 4)?;
        let d_tap_part_q8 = ctx.alloc_bytes(pre_m * (n / 32) * Q8_1_BLOCK_BYTES)?;
        for ts in 0..cfg.taps.len() {
            let mut slice_ts = vec![0.0f32; pre_m * n];
            for t in 0..pre_m {
                let src_off = t * cfg.tap_dim() + ts * n;
                slice_ts[t * n..(t + 1) * n].copy_from_slice(&taps_f32[src_off..src_off + n]);
            }
            d_tap_part.upload_async(&slice_ts, stream)?;
            if df_gpu.layout.fc.dtype != Dflash2Dtype::F32 {
                let n_blks = (pre_m * n) / 32;
                let mut src = d_tap_part.as_device_ptr();
                let mut dst = d_tap_part_q8.as_device_ptr();
                let mut rows_i = pre_m as i32;
                let mut ki = n as i32;
                let mut p = [
                    &mut src as *mut u64 as *mut c_void,
                    &mut dst as *mut u64 as *mut c_void,
                    &mut rows_i as *mut i32 as *mut c_void,
                    &mut ki as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_quantize_q8_1(x, dst, rows, K) ABI.
                unsafe {
                    k.quantize_q8_1.launch(
                        (((n_blks + 3) / 4) as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            }
            launch_dflash2_fc_part(
                k,
                df_gpu.blob.as_device_ptr(),
                df_gpu.layout.fc,
                d_tap_part.as_device_ptr(),
                d_tap_part_q8.as_device_ptr(),
                df_gpu.fc_accum_f32.as_device_ptr(),
                pre_m,
                ts * n,
                n,
                ts > 0,
                stream,
            )?;
        }
        launch_dflash2_rmsnorm_q8_1(
            k,
            df_gpu.fc_accum_f32.as_device_ptr(),
            df_gpu.tensor_ptr(df_gpu.layout.hidden_norm),
            df_gpu.h_buf.as_device_ptr(),
            df_gpu.xn_q8.as_device_ptr(),
            pre_m,
            n,
            cfg.eps as f32,
            stream,
        )?;
        let nb = n / 32;
        if do_log_roundtrip {
            {
                let mut hf = df_gpu.h_buf.as_device_ptr();
                let mut oq = df_gpu.log_q_dev.as_device_ptr();
                let mut od = df_gpu.log_d_dev.as_device_ptr();
                let mut mi = pre_m as i32;
                let mut hi = n as i32;
                let mut p = [
                    &mut hf as *mut u64 as *mut c_void,
                    &mut oq as *mut u64 as *mut c_void,
                    &mut od as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut hi as *mut i32 as *mut c_void,
                ];
                let gx = (((pre_m * nb) + 3) / 4) as u32;
                // SAFETY: Argument types match k_dflash2_pack_log_q8_0 ABI.
                unsafe {
                    k.dflash2_pack_log_q8_0
                        .launch((gx, 1, 1), (128, 1, 1), 0, stream, &mut p)?;
                }
            }
            let mut h_q = vec![0i8; pre_m * n];
            let mut h_d = vec![0.0f32; pre_m * nb];
            df_gpu.log_q_dev.download_at_async(0, &mut h_q, stream)?;
            df_gpu.log_d_dev.download_at_async(0, &mut h_d, stream)?;
            stream.synchronize()?;

            let mut log = Dflash2RingLog::new(n, cfg.window, 1 << 20);
            let pre_toks: Vec<i32> = (0..pre_m as i32).collect();
            log.append_committed_tokens(&pre_toks, 0);
            for r in 0..pre_m {
                log.record_logged_row(
                    r as i64,
                    &h_q[r * n..(r + 1) * n],
                    &h_d[r * nb..(r + 1) * nb],
                );
            }
            let rebuild_pos: Vec<i32> = (0..pre_m as i32).collect();
            let (rq, rd) = log.gather_rebuild_rows(&rebuild_pos)?;
            df_gpu.log_q_dev.upload_at_async(0, &rq, stream)?;
            df_gpu.log_d_dev.upload_at_async(0, &rd, stream)?;
            df_gpu.rebuild_pos_dev.upload_at_async(0, &rebuild_pos, stream)?;
            {
                let mut iq = df_gpu.log_q_dev.as_device_ptr();
                let mut id = df_gpu.log_d_dev.as_device_ptr();
                let mut of = df_gpu.h_buf.as_device_ptr();
                let mut oq = df_gpu.xn_q8.as_device_ptr();
                let mut mi = pre_m as i32;
                let mut hi = n as i32;
                let mut p = [
                    &mut iq as *mut u64 as *mut c_void,
                    &mut id as *mut u64 as *mut c_void,
                    &mut of as *mut u64 as *mut c_void,
                    &mut oq as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut hi as *mut i32 as *mut c_void,
                ];
                let gx = (((pre_m * nb) + 3) / 4) as u32;
                // SAFETY: Argument types match k_dflash2_unpack_log_q8_0 ABI.
                unsafe {
                    k.dflash2_unpack_log_q8_0
                        .launch((gx, 1, 1), (128, 1, 1), 0, stream, &mut p)?;
                }
            }
            launch_dflash2_ingest_h_ctx(
                &df_gpu,
                k,
                df_gpu.h_buf.as_device_ptr(),
                df_gpu.xn_q8.as_device_ptr(),
                pre_m,
                df_gpu.rebuild_pos_dev.as_device_ptr(),
                0,
                stream,
            )?;
        } else {
            launch_dflash2_ingest_h_ctx(
                &df_gpu,
                k,
                df_gpu.h_buf.as_device_ptr(),
                df_gpu.xn_q8.as_device_ptr(),
                pre_m,
                0,
                0,
                stream,
            )?;
        }

        let rem_m = n_ctx - pre_m;
        let d_rem_taps = ctx.alloc_bytes(rem_m * cfg.tap_dim() * 4)?;
        d_rem_taps.upload_async(&taps_f32[pre_m * cfg.tap_dim()..], stream)?;
        if df_gpu.layout.fc.dtype != Dflash2Dtype::F32 {
            let tap_dim = cfg.tap_dim();
            let n_blks = (rem_m * tap_dim) / 32;
            let mut src = d_rem_taps.as_device_ptr();
            let mut dst = df_gpu.taps_q8_tmp.as_device_ptr();
            let mut rows_i = rem_m as i32;
            let mut ki = tap_dim as i32;
            let mut p = [
                &mut src as *mut u64 as *mut c_void,
                &mut dst as *mut u64 as *mut c_void,
                &mut rows_i as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_quantize_q8_1(x, dst, rows, K) ABI.
            unsafe {
                k.quantize_q8_1.launch(
                    (((n_blks + 3) / 4) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        launch_dflash2_linear(
            k,
            df_gpu.blob.as_device_ptr(),
            df_gpu.layout.fc,
            d_rem_taps.as_device_ptr(),
            df_gpu.taps_q8_tmp.as_device_ptr(),
            df_gpu.xn_f32.as_device_ptr(),
            rem_m,
            stream,
        )?;
        launch_dflash2_rmsnorm_q8_1(
            k,
            df_gpu.xn_f32.as_device_ptr(),
            df_gpu.tensor_ptr(df_gpu.layout.hidden_norm),
            df_gpu.h_buf.as_device_ptr(),
            df_gpu.xn_q8.as_device_ptr(),
            rem_m,
            n,
            cfg.eps as f32,
            stream,
        )?;
        launch_dflash2_ingest_h_ctx(
            &df_gpu,
            k,
            df_gpu.h_buf.as_device_ptr(),
            df_gpu.xn_q8.as_device_ptr(),
            rem_m,
            0,
            pre_m,
            stream,
        )?;

        let anchor_tok = 3i32;
        let block_size = 8usize;
        let draft_rows = block_size - 1;
        let c_lo = n_ctx.saturating_sub(cfg.window.saturating_sub(1));
        let c_len = n_ctx - c_lo;
        let mut step = Dflash2StepParams {
            tok_ids: [cfg.mask_token; 8],
            start_pos: n_ctx as i32,
            c_lo: c_lo as i32,
            c_len: c_len as i32,
            anchor_tok,
            pad: [0, if causal { 1 } else { 0 }, 0, 0],
        };
        step.tok_ids[0] = anchor_tok;
        df_gpu.step_params.upload_async(&[step], stream)?;

        let fallback_logits = ctx.alloc_bytes(draft_rows * cfg.vocab * 4)?;
        stream.begin_capture()?;
        let cap_res = launch_dflash2_draft_graph_body(
            &df_gpu,
            k,
            &token_embd,
            &output_weight,
            block_size,
            fallback_logits.as_device_ptr(),
            stream,
        );
        if let Err(e) = cap_res {
            let _ = stream.end_capture_instantiate();
            return Err(e);
        }
        let exec = stream.end_capture_instantiate()?;
        exec.launch(stream)?;

        let mut got_h = vec![0.0f32; block_size * n];
        let mut got_path = vec![0i32; draft_rows];
        let mut got_top1 = vec![0i32; draft_rows];
        let mut got_probs = vec![0.0f32; draft_rows];
        df_gpu.final_h_f32.download_async(&mut got_h, stream)?;
        df_gpu.out_path.download_async(&mut got_path, stream)?;
        df_gpu.out_top1.download_async(&mut got_top1, stream)?;
        df_gpu.out_probs.download_async(&mut got_probs, stream)?;
        stream.synchronize()?;

        let embed_fn = |tok: i32| -> Vec<f64> {
            let r = tok as usize;
            emb_f32[r * n..(r + 1) * n]
                .iter()
                .map(|&v| v as f64)
                .collect()
        };
        let head_fn = |h_row: &[f64]| -> Vec<f64> {
            let mut lg = vec![0.0f64; cfg.vocab];
            for v in 0..cfg.vocab {
                let mut acc = 0.0f64;
                for c in 0..n {
                    acc += h_row[c] * head_ref_f64[v * n + c];
                }
                lg[v] = acc;
            }
            lg
        };

        let oracle_f64 = dflash2_forward_f64(
            &pack,
            &ctx_f64,
            n_ctx,
            anchor_tok,
            block_size,
            embed_fn,
            head_fn,
            dv.as_ref().map(|d| d.ids.as_slice()),
        )?;

        let oracle_strict = if mat_dt == Dflash2Dtype::F32 && !do_log_roundtrip {
            oracle_f64.clone()
        } else {
            let q8_mode = Dflash2OracleMode::GpuQ8_1 {
                log_roundtrip_prefix: if do_log_roundtrip { pre_m } else { 0 },
                quantize_head_act: use_pruned,
            };
            let ctx_q8 = dflash2_build_context_with_mode(&pack, &taps_f64, n_ctx, q8_mode)?;
            dflash2_forward_with_mode(
                &pack,
                &ctx_q8,
                n_ctx,
                anchor_tok,
                block_size,
                embed_fn,
                head_fn,
                dv.as_ref().map(|d| d.ids.as_slice()),
                q8_mode,
            )?
        };

        let mut sq_err_strict = 0.0f64;
        let mut sq_ref_strict = 0.0f64;
        let mut sq_err_f64 = 0.0f64;
        let mut sq_ref_f64 = 0.0f64;
        for i in 0..got_h.len() {
            let es = got_h[i] as f64 - oracle_strict.final_hidden[i];
            sq_err_strict += es * es;
            sq_ref_strict += oracle_strict.final_hidden[i] * oracle_strict.final_hidden[i];
            let ef = got_h[i] as f64 - oracle_f64.final_hidden[i];
            sq_err_f64 += ef * ef;
            sq_ref_f64 += oracle_f64.final_hidden[i] * oracle_f64.final_hidden[i];
        }
        let rel_l2_strict = (sq_err_strict / sq_ref_strict.max(1e-12)).sqrt();
        let rel_l2_f64 = (sq_err_f64 / sq_ref_f64.max(1e-12)).sqrt();
        if rel_l2_strict > 1e-3 {
            return Err(format!(
                "dflash2_gpu case={ci} ({mat_dt:?}/{cb_dt:?} pruned={use_pruned}) strict rel_l2={rel_l2_strict:.3e} > 1e-3"
            ));
        }
        if rel_l2_f64 > 6e-2 {
            return Err(format!(
                "dflash2_gpu case={ci} ({mat_dt:?}/{cb_dt:?} pruned={use_pruned}) f64 sanity rel_l2={rel_l2_f64:.3e} > 6e-2"
            ));
        }
        if got_top1 != oracle_strict.top1 || got_path != oracle_strict.path {
            return Err(format!(
                "dflash2_gpu case={ci} token mismatch got_top1={got_top1:?} ref_top1={:?} got_path={got_path:?} ref_path={:?}",
                oracle_strict.top1, oracle_strict.path
            ));
        }
        for i in 0..draft_rows {
            let dp = ((got_probs[i] as f64) - oracle_strict.probs[i]).abs();
            if dp > 2e-3 {
                return Err(format!(
                    "dflash2_gpu case={ci} prob[{i}] mismatch got={} ref={}",
                    got_probs[i], oracle_strict.probs[i]
                ));
            }
        }
    }
    Ok(())
}

fn verify_wave13b_zero_replay_and_mt80(
    ctx: &CudaContext,
    k: &Kernels,
    stream: &CudaStream,
) -> Result<(), String> {
    {
        let h_k = 2usize;
        let h_v = 4usize;
        let conv_ch = (2 * h_k + h_v) * 128;
        let m_full = 7usize;
        let n_keep = 3usize;
        let eps = 1e-6f32;
        let s_elems = h_v * 128 * 128;
        let c_elems = 3 * conv_ch;

        let s_init = df2_synth_vec(0x7101, s_elems, 0.25);
        let c_init = df2_synth_vec(0x7102, c_elems, 0.35);
        let qkv_in = df2_synth_vec(0x7103, m_full * conv_ch, 0.4);
        let beta_raw = df2_synth_vec(0x7104, m_full * h_v, 0.8);
        let alpha_raw = df2_synth_vec(0x7105, m_full * h_v, 0.6);
        let conv_w = df2_synth_vec(0x7106, conv_ch * 4, 0.3);
        let dt_bias = df2_synth_vec(0x7107, h_v, 0.2);
        let ssm_a: Vec<f32> = (0..h_v).map(|i| -0.15 - 0.07 * i as f32).collect();

        let d_s_live = ctx.alloc_bytes(s_elems * 4)?;
        let d_c_live = ctx.alloc_bytes(c_elems * 4)?;
        let d_s_sh = ctx.alloc_bytes(s_elems * 4)?;
        let d_c_sh = ctx.alloc_bytes(c_elems * 4)?;
        let d_qkv_in = ctx.alloc_bytes(m_full * conv_ch * 4)?;
        let d_beta_raw = ctx.alloc_bytes(m_full * h_v * 4)?;
        let d_alpha_raw = ctx.alloc_bytes(m_full * h_v * 4)?;
        let d_cw = ctx.alloc_bytes(conv_ch * 4 * 4)?;
        let d_db = ctx.alloc_bytes(h_v * 4)?;
        let d_sa = ctx.alloc_bytes(h_v * 4)?;
        let d_qkv_silu = ctx.alloc_bytes(m_full * conv_ch * 4)?;
        let d_beta = ctx.alloc_bytes(m_full * h_v * 4)?;
        let d_g = ctx.alloc_bytes(m_full * h_v * 4)?;
        let d_o = ctx.alloc_bytes(m_full * h_v * 128 * 4)?;

        d_qkv_in.upload_async(&qkv_in, stream)?;
        d_beta_raw.upload_async(&beta_raw, stream)?;
        d_alpha_raw.upload_async(&alpha_raw, stream)?;
        d_cw.upload_async(&conv_w, stream)?;
        d_db.upload_async(&dt_bias, stream)?;
        d_sa.upload_async(&ssm_a, stream)?;

        let run_gdn_steps = |steps: usize, st: &CudaStream| -> Result<(), String> {
            let grid_conv = ((conv_ch + 255) / 256) as u32;
            {
                let mut qi = d_qkv_in.as_device_ptr();
                let mut cw = d_cw.as_device_ptr();
                let mut cs = d_c_live.as_device_ptr();
                let mut qo = d_qkv_silu.as_device_ptr();
                let mut mi = steps as i32;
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
                    k.gdn_conv1d_silu
                        .launch((grid_conv, 1, 1), (256, 1, 1), 0, st, &mut p)?;
                }
            }
            {
                let mut qs = d_qkv_silu.as_device_ptr();
                let mut br = d_beta_raw.as_device_ptr();
                let mut ar = d_alpha_raw.as_device_ptr();
                let mut db = d_db.as_device_ptr();
                let mut sa = d_sa.as_device_ptr();
                let mut bo = d_beta.as_device_ptr();
                let mut go = d_g.as_device_ptr();
                let mut mi = steps as i32;
                let mut hki = h_k as i32;
                let mut hvi = h_v as i32;
                let mut cc = conv_ch as i32;
                let mut ep = eps;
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
                    &mut ep as *mut f32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_gdn_l2norm_qk_and_gates ABI.
                unsafe {
                    k.gdn_l2norm_qk_and_gates.launch(
                        ((2 * h_k + 1) as u32, steps as u32, 1),
                        (128, 1, 1),
                        0,
                        st,
                        &mut p,
                    )?;
                }
            }
            for t in 0..steps {
                let mut qs = d_qkv_silu.as_device_ptr();
                let mut bo = d_beta.as_device_ptr();
                let mut go = d_g.as_device_ptr();
                let mut sp = d_s_live.as_device_ptr();
                let mut oo = d_o.as_device_ptr();
                let mut ti = t as i32;
                let mut hki = h_k as i32;
                let mut hvi = h_v as i32;
                let mut cc = conv_ch as i32;
                let mut rm = 0i32;
                let mut p = [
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
                    k.gdn_state_update_step.launch(
                        ((h_v * 4) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        st,
                        &mut p,
                    )?;
                }
            }
            Ok(())
        };

        d_s_live.upload_async(&s_init, stream)?;
        d_c_live.upload_async(&c_init, stream)?;
        run_gdn_steps(n_keep, stream)?;
        let mut ref_s = vec![0.0f32; s_elems];
        let mut ref_c = vec![0.0f32; c_elems];
        d_s_live.download_async(&mut ref_s, stream)?;
        d_c_live.download_async(&mut ref_c, stream)?;
        stream.synchronize()?;

        d_s_live.upload_async(&s_init, stream)?;
        d_c_live.upload_async(&c_init, stream)?;
        d_s_sh.copy_from_dev_async(0, d_s_live.as_device_ptr(), s_elems * 4, stream)?;
        d_c_sh.copy_from_dev_async(0, d_c_live.as_device_ptr(), c_elems * 4, stream)?;
        run_gdn_steps(m_full, stream)?;

        let mut dirty_s = vec![0.0f32; s_elems];
        d_s_live.download_async(&mut dirty_s, stream)?;
        stream.synchronize()?;
        let dirty_diff = dirty_s
            .iter()
            .zip(ref_s.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        if dirty_diff <= 1e-4 {
            return Err(format!(
                "wave13b gdn_replay precondition failed: dirty_diff={dirty_diff}"
            ));
        }

        stream.begin_capture()?;
        let cap_res = (|| -> Result<(), String> {
            d_s_live.copy_from_dev_async(0, d_s_sh.as_device_ptr(), s_elems * 4, stream)?;
            d_c_live.copy_from_dev_async(0, d_c_sh.as_device_ptr(), c_elems * 4, stream)?;
            run_gdn_steps(n_keep, stream)
        })();
        if let Err(e) = cap_res {
            let _ = stream.end_capture_instantiate();
            return Err(e);
        }
        let exec = stream.end_capture_instantiate()?;
        exec.launch(stream)?;

        let mut got_s = vec![0.0f32; s_elems];
        let mut got_c = vec![0.0f32; c_elems];
        d_s_live.download_async(&mut got_s, stream)?;
        d_c_live.download_async(&mut got_c, stream)?;
        stream.synchronize()?;

        let max_s_diff = got_s
            .iter()
            .zip(ref_s.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        let max_c_diff = got_c
            .iter()
            .zip(ref_c.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        if max_s_diff > 1e-5 || max_c_diff > 1e-5 {
            return Err(format!(
                "wave13b gdn_replay parity failed max_s_diff={max_s_diff:.3e} max_c_diff={max_c_diff:.3e}"
            ));
        }
    }

    {
        let hc_dim = 512usize;
        let m_full = 7usize;
        let n_keep = 3usize;
        let h_elems = 9 * hc_dim;
        let hist_init = df2_synth_vec(0x7201, h_elems, 0.3);
        let normed = df2_synth_vec(0x7202, m_full * hc_dim, 0.4);
        let gated = df2_synth_vec(0x7203, m_full * hc_dim, 0.25);
        let conv_w = df2_synth_vec(0x7204, hc_dim * 4, 0.2);

        let d_h_live = ctx.alloc_bytes(h_elems * 4)?;
        let d_h_sh = ctx.alloc_bytes(h_elems * 4)?;
        let d_norm = ctx.alloc_bytes(m_full * hc_dim * 4)?;
        let d_gate = ctx.alloc_bytes(m_full * hc_dim * 4)?;
        let d_cw = ctx.alloc_bytes(hc_dim * 4 * 4)?;
        let d_rh = ctx.alloc_bytes(m_full * hc_dim * 4)?;

        d_norm.upload_async(&normed, stream)?;
        d_gate.upload_async(&gated, stream)?;
        d_cw.upload_async(&conv_w, stream)?;
        d_rh.memset_zero_async(0, m_full * hc_dim * 4, stream)?;

        let run_ple = |steps: usize, g_ptr: u64| -> Result<(), String> {
            let mut no = d_norm.as_device_ptr();
            let mut go = g_ptr;
            let mut cw = d_cw.as_device_ptr();
            let mut hs = d_h_live.as_device_ptr();
            let mut rh = d_rh.as_device_ptr();
            let mut mi = steps as i32;
            let mut ch = hc_dim as i32;
            let mut p = [
                &mut no as *mut u64 as *mut c_void,
                &mut go as *mut u64 as *mut c_void,
                &mut cw as *mut u64 as *mut c_void,
                &mut hs as *mut u64 as *mut c_void,
                &mut rh as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ch as *mut i32 as *mut c_void,
            ];
            let gx = ((hc_dim + 255) / 256) as u32;
            // SAFETY: Argument types match k_ple_dilated_conv_add ABI.
            unsafe {
                k.ple_dilated_conv_add
                    .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut p)
            }
        };

        d_h_live.upload_async(&hist_init, stream)?;
        run_ple(n_keep, d_gate.as_device_ptr())?;
        let mut ref_h = vec![0.0f32; h_elems];
        d_h_live.download_async(&mut ref_h, stream)?;
        stream.synchronize()?;

        d_h_live.upload_async(&hist_init, stream)?;
        d_h_sh.copy_from_dev_async(0, d_h_live.as_device_ptr(), h_elems * 4, stream)?;
        run_ple(m_full, d_gate.as_device_ptr())?;
        d_h_live.copy_from_dev_async(0, d_h_sh.as_device_ptr(), h_elems * 4, stream)?;
        run_ple(n_keep, d_norm.as_device_ptr())?;

        let mut got_h = vec![0.0f32; h_elems];
        d_h_live.download_async(&mut got_h, stream)?;
        stream.synchronize()?;
        let max_ple_diff = got_h
            .iter()
            .zip(ref_h.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        if max_ple_diff > 1e-5 {
            return Err(format!(
                "wave13b ple_replay parity failed max_ple_diff={max_ple_diff:.3e}"
            ));
        }
    }

    {
        let m_mt = 8usize;
        let k_top = 10usize;
        let total = m_mt * k_top;
        let d_dim = 256usize;
        let n_exp = 128usize;

        let mut ids = vec![0i32; total];
        let mut wts = vec![0.0f32; total];
        for i in 0..total {
            ids[i] = if i < 70 {
                i as i32
            } else if i < 77 {
                (i - 70) as i32
            } else {
                (100 + (i - 77)) as i32
            };
            wts[i] = 0.05 + 0.003 * (i as f32);
        }
        let mut g_tbl = vec![0u64; n_exp];
        let mut u_tbl = vec![0u64; n_exp];
        let mut d_tbl = vec![0u64; n_exp];
        for e in 0..80 {
            g_tbl[e] = 0x1000_0000 + (e as u64) * 64;
            u_tbl[e] = 0x2000_0000 + (e as u64) * 64;
            d_tbl[e] = 0x3000_0000 + (e as u64) * 64;
        }
        let x_in = df2_synth_vec(0x7301, m_mt * d_dim, 0.5);

        let d_x = ctx.alloc_bytes(m_mt * d_dim * 4)?;
        let d_ids = ctx.alloc_bytes(total * 4)?;
        let d_wts = ctx.alloc_bytes(total * 4)?;
        let d_gt = ctx.alloc_bytes(n_exp * 8)?;
        let d_ut = ctx.alloc_bytes(n_exp * 8)?;
        let d_dt = ctx.alloc_bytes(n_exp * 8)?;
        let d_grps = ctx.alloc_bytes((total + 1) * core::mem::size_of::<MoeGroupDesc>())?;
        let d_xo = ctx.alloc_bytes(m_mt * d_dim * 4)?;
        let d_io = ctx.alloc_bytes(total * 4)?;
        let d_wo = ctx.alloc_bytes(total * 4)?;
        let d_seq = ctx.alloc_bytes(4)?;

        d_x.upload_async(&x_in, stream)?;
        d_ids.upload_async(&ids, stream)?;
        d_wts.upload_async(&wts, stream)?;
        d_gt.upload_async(&g_tbl, stream)?;
        d_ut.upload_async(&u_tbl, stream)?;
        d_dt.upload_async(&d_tbl, stream)?;
        d_seq.upload_async(&[5u32], stream)?;
        d_xo.memset_zero_async(0, m_mt * d_dim * 4, stream)?;

        {
            let mut xp = d_x.as_device_ptr();
            let mut ip = d_ids.as_device_ptr();
            let mut wp = d_wts.as_device_ptr();
            let mut gt = d_gt.as_device_ptr();
            let mut ut = d_ut.as_device_ptr();
            let mut dt = d_dt.as_device_ptr();
            let mut gp = d_grps.as_device_ptr();
            let mut xo = d_xo.as_device_ptr();
            let mut io = d_io.as_device_ptr();
            let mut wo = d_wo.as_device_ptr();
            let mut sq = d_seq.as_device_ptr();
            let mut mi = m_mt as i32;
            let mut di = d_dim as i32;
            let mut ki = k_top as i32;
            let mut p = [
                &mut xp as *mut u64 as *mut c_void,
                &mut ip as *mut u64 as *mut c_void,
                &mut wp as *mut u64 as *mut c_void,
                &mut gt as *mut u64 as *mut c_void,
                &mut ut as *mut u64 as *mut c_void,
                &mut dt as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut xo as *mut u64 as *mut c_void,
                &mut io as *mut u64 as *mut c_void,
                &mut wo as *mut u64 as *mut c_void,
                &mut sq as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut di as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_doorbell_publish_res_mt ABI.
            unsafe {
                k.doorbell_publish_res_mt
                    .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }

        let mut got_grps = vec![MoeGroupDesc::default(); total + 1];
        let gbytes = (total + 1) * core::mem::size_of::<MoeGroupDesc>();
        // SAFETY: MoeGroupDesc is repr(C) POD matching device struct layout.
        let gslice =
            unsafe { core::slice::from_raw_parts_mut(got_grps.as_mut_ptr() as *mut u8, gbytes) };
        d_grps.download_async(gslice, stream)?;
        let mut got_xo = vec![0.0f32; m_mt * d_dim];
        let mut got_io = vec![0i32; total];
        let mut got_wo = vec![0.0f32; total];
        let mut got_seq = [0u32; 1];
        d_xo.download_async(&mut got_xo, stream)?;
        d_io.download_async(&mut got_io, stream)?;
        d_wo.download_async(&mut got_wo, stream)?;
        d_seq.download_async(&mut got_seq, stream)?;
        stream.synchronize()?;

        if got_seq[0] != 6
            || got_grps[total].m_cnt != 70
            || got_grps[total].mid_base != 1
            || got_io != ids
            || got_wo != wts
            || got_xo != x_in
        {
            return Err(format!(
                "wave13b doorbell_publish_res_mt M=8 K=10 mismatch seq={} n_g={} miss={}",
                got_seq[0], got_grps[total].m_cnt, got_grps[total].mid_base
            ));
        }
        let mut tot_cnt = 0i32;
        for gi in 0..70 {
            if got_grps[gi].mid_base != tot_cnt {
                return Err(format!(
                    "wave13b doorbell_publish_res_mt mid_base mismatch gi={gi} got={} exp={tot_cnt}",
                    got_grps[gi].mid_base
                ));
            }
            tot_cnt += got_grps[gi].m_cnt;
        }
        if tot_cnt != 77 {
            return Err(format!(
                "wave13b doorbell_publish_res_mt resident count={tot_cnt} != 77"
            ));
        }

        let ids_all_res: Vec<i32> = (0..total as i32).collect();
        d_ids.upload_async(&ids_all_res, stream)?;
        {
            let mut ip = d_ids.as_device_ptr();
            let mut wp = d_wts.as_device_ptr();
            let mut gt = d_gt.as_device_ptr();
            let mut ut = d_ut.as_device_ptr();
            let mut dt = d_dt.as_device_ptr();
            let mut gp = d_grps.as_device_ptr();
            let mut mi = m_mt as i32;
            let mut ki = k_top as i32;
            let mut p = [
                &mut ip as *mut u64 as *mut c_void,
                &mut wp as *mut u64 as *mut c_void,
                &mut gt as *mut u64 as *mut c_void,
                &mut ut as *mut u64 as *mut c_void,
                &mut dt as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut ki as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_moe_build_resident_groups ABI.
            unsafe {
                k.moe_build_resident_groups
                    .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }
        // SAFETY: MoeGroupDesc is repr(C) POD matching device struct layout.
        let gslice2 =
            unsafe { core::slice::from_raw_parts_mut(got_grps.as_mut_ptr() as *mut u8, gbytes) };
        d_grps.download_async(gslice2, stream)?;
        stream.synchronize()?;
        if got_grps[total].m_cnt != 80 || got_grps[79].mid_base != 79 || got_grps[79].m_cnt != 1 {
            return Err(format!(
                "wave13b moe_build_resident_groups M=8 K=10 mismatch n_g={} last=({},{})",
                got_grps[total].m_cnt, got_grps[79].mid_base, got_grps[79].m_cnt
            ));
        }
    }
    Ok(())
}

fn verify_wave14a_kernels(
    ctx: &CudaContext,
    k: &Kernels,
    stream: &CudaStream,
) -> Result<(), String> {
    {
        let h_k = 2usize;
        let h_v = 4usize;
        let conv_ch = (2 * h_k + h_v) * 128;
        let m_full = 4usize;
        let n_keep = 2usize;
        let eps = 1e-6f32;
        let s_elems = h_v * 128 * 128;
        let c_elems = 3 * conv_ch;
        let hc_dim = 256usize;
        let ple_hist_elems = 9 * hc_dim;
        let start_pos = 3i32;

        let s_init = df2_synth_vec(0x1401, s_elems, 0.25);
        let c_init = df2_synth_vec(0x1402, c_elems, 0.35);
        let qkv_in = df2_synth_vec(0x1403, m_full * conv_ch, 0.4);
        let beta_raw = df2_synth_vec(0x1404, m_full * h_v, 0.8);
        let alpha_raw = df2_synth_vec(0x1405, m_full * h_v, 0.6);
        let conv_w = df2_synth_vec(0x1406, conv_ch * 4, 0.3);
        let dt_bias = df2_synth_vec(0x1407, h_v, 0.2);
        let ssm_a: Vec<f32> = (0..h_v).map(|i| -0.15 - 0.07 * i as f32).collect();
        let ple_hist_init = df2_synth_vec(0x1408, ple_hist_elems, 0.3);
        let ple_normed = df2_synth_vec(0x1409, m_full * hc_dim, 0.4);
        let qsa_ring_init = df2_synth_vec(0x140a, 4 * 128, 0.25);
        let qsa_k_raw = df2_synth_vec(0x140b, m_full * 128, 0.35);

        let d_s_live = ctx.alloc_bytes(s_elems * 4)?;
        let d_c_live = ctx.alloc_bytes(c_elems * 4)?;
        let d_qkv_in = ctx.alloc_bytes(m_full * conv_ch * 4)?;
        let d_beta_raw = ctx.alloc_bytes(m_full * h_v * 4)?;
        let d_alpha_raw = ctx.alloc_bytes(m_full * h_v * 4)?;
        let d_cw = ctx.alloc_bytes(conv_ch * 4 * 4)?;
        let d_db = ctx.alloc_bytes(h_v * 4)?;
        let d_sa = ctx.alloc_bytes(h_v * 4)?;
        let d_qkv_silu = ctx.alloc_bytes(m_full * conv_ch * 4)?;
        let d_beta = ctx.alloc_bytes(m_full * h_v * 4)?;
        let d_g = ctx.alloc_bytes(m_full * h_v * 4)?;
        let d_o = ctx.alloc_bytes(m_full * h_v * 128 * 4)?;

        let d_rep_qkv = ctx.alloc_bytes(8 * conv_ch * 4)?;
        let d_rep_beta = ctx.alloc_bytes(8 * h_v * 4)?;
        let d_rep_alpha = ctx.alloc_bytes(8 * h_v * 4)?;
        let d_beta_all = ctx.alloc_bytes(8 * h_v * 4)?;
        let d_g_all = ctx.alloc_bytes(8 * h_v * 4)?;

        let d_ple_hist = ctx.alloc_bytes(ple_hist_elems * 4)?;
        let d_ple_norm = ctx.alloc_bytes(m_full * hc_dim * 4)?;
        let d_qsa_ring = ctx.alloc_bytes(4 * 128 * 4)?;
        let d_qsa_k_raw = ctx.alloc_bytes(m_full * 128 * 4)?;

        d_qkv_in.upload_async(&qkv_in, stream)?;
        d_beta_raw.upload_async(&beta_raw, stream)?;
        d_alpha_raw.upload_async(&alpha_raw, stream)?;
        d_cw.upload_async(&conv_w, stream)?;
        d_db.upload_async(&dt_bias, stream)?;
        d_sa.upload_async(&ssm_a, stream)?;
        d_ple_hist.upload_async(&ple_hist_init, stream)?;
        d_ple_norm.upload_async(&ple_normed, stream)?;
        d_qsa_ring.upload_async(&qsa_ring_init, stream)?;
        d_qsa_k_raw.upload_async(&qsa_k_raw, stream)?;

        let run_ref_mut = |steps: usize| -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
            d_s_live.upload_async(&s_init, stream)?;
            d_c_live.upload_async(&c_init, stream)?;
            let grid_conv = ((conv_ch + 255) / 256) as u32;
            {
                let mut qi = d_qkv_in.as_device_ptr();
                let mut cw = d_cw.as_device_ptr();
                let mut cs = d_c_live.as_device_ptr();
                let mut qo = d_qkv_silu.as_device_ptr();
                let mut mi = steps as i32;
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
                    k.gdn_conv1d_silu
                        .launch((grid_conv, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }
            {
                let mut qs = d_qkv_silu.as_device_ptr();
                let mut br = d_beta_raw.as_device_ptr();
                let mut ar = d_alpha_raw.as_device_ptr();
                let mut db = d_db.as_device_ptr();
                let mut sa = d_sa.as_device_ptr();
                let mut bo = d_beta.as_device_ptr();
                let mut go = d_g.as_device_ptr();
                let mut mi = steps as i32;
                let mut hki = h_k as i32;
                let mut hvi = h_v as i32;
                let mut cc = conv_ch as i32;
                let mut ep = eps;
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
                    &mut ep as *mut f32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_gdn_l2norm_qk_and_gates ABI.
                unsafe {
                    k.gdn_l2norm_qk_and_gates.launch(
                        ((2 * h_k + 1) as u32, steps as u32, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            }
            for t in 0..steps {
                let mut qs = d_qkv_silu.as_device_ptr();
                let mut bo = d_beta.as_device_ptr();
                let mut go = d_g.as_device_ptr();
                let mut sp = d_s_live.as_device_ptr();
                let mut oo = d_o.as_device_ptr();
                let mut ti = t as i32;
                let mut hki = h_k as i32;
                let mut hvi = h_v as i32;
                let mut cc = conv_ch as i32;
                let mut rm = 0i32;
                let mut p = [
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
                    k.gdn_state_update_step.launch(
                        ((h_v * 4) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            }
            let mut out_s = vec![0.0f32; s_elems];
            let mut out_c = vec![0.0f32; c_elems];
            let mut out_o = vec![0.0f32; steps * h_v * 128];
            d_s_live.download_async(&mut out_s, stream)?;
            d_c_live.download_async(&mut out_c, stream)?;
            d_o.download_at_async(0, &mut out_o, stream)?;
            stream.synchronize()?;
            Ok((out_s, out_c, out_o))
        };

        let (_, _, ref_o_4) = run_ref_mut(m_full)?;
        let (ref_s_2, ref_c_2, _) = run_ref_mut(n_keep)?;

        d_s_live.upload_async(&s_init, stream)?;
        d_c_live.upload_async(&c_init, stream)?;
        let mut desc = BatchStepDesc::default();
        desc.n_segs = 1;
        desc.segs[0] = BatchSegDesc {
            slot_id: 0,
            row_off: 0,
            row_len: m_full as i32,
            start_pos,
            write_back: 0,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        let d_desc = ctx.alloc_bytes(core::mem::size_of::<BatchStepDesc>())?;
        d_desc.upload_async(&[desc], stream)?;
        let d_s_ptrs = ctx.alloc_bytes(8)?;
        let d_c_ptrs = ctx.alloc_bytes(8)?;
        let d_rq_ptrs = ctx.alloc_bytes(8)?;
        let d_rb_ptrs = ctx.alloc_bytes(8)?;
        let d_ra_ptrs = ctx.alloc_bytes(8)?;
        d_s_ptrs.upload_async(&[d_s_live.as_device_ptr()], stream)?;
        d_c_ptrs.upload_async(&[d_c_live.as_device_ptr()], stream)?;
        d_rq_ptrs.upload_async(&[d_rep_qkv.as_device_ptr()], stream)?;
        d_rb_ptrs.upload_async(&[d_rep_beta.as_device_ptr()], stream)?;
        d_ra_ptrs.upload_async(&[d_rep_alpha.as_device_ptr()], stream)?;

        {
            let mut qi = d_qkv_in.as_device_ptr();
            let mut cw = d_cw.as_device_ptr();
            let mut cp = d_c_ptrs.as_device_ptr();
            let mut rp = d_rq_ptrs.as_device_ptr();
            let mut qo = d_qkv_silu.as_device_ptr();
            let mut dp = d_desc.as_device_ptr();
            let mut cc = conv_ch as i32;
            let mut p = [
                &mut qi as *mut u64 as *mut c_void,
                &mut cw as *mut u64 as *mut c_void,
                &mut cp as *mut u64 as *mut c_void,
                &mut rp as *mut u64 as *mut c_void,
                &mut qo as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
            ];
            let gx = ((conv_ch + 255) / 256) as u32;
            // SAFETY: Argument types match k_gdn_conv1d_silu_segs ABI.
            unsafe {
                k.gdn_conv1d_silu_segs
                    .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }
        {
            let mut br = d_beta_raw.as_device_ptr();
            let mut ar = d_alpha_raw.as_device_ptr();
            let mut bp = d_rb_ptrs.as_device_ptr();
            let mut ap = d_ra_ptrs.as_device_ptr();
            let mut dp = d_desc.as_device_ptr();
            let mut hvi = h_v as i32;
            let mut p = [
                &mut br as *mut u64 as *mut c_void,
                &mut ar as *mut u64 as *mut c_void,
                &mut bp as *mut u64 as *mut c_void,
                &mut ap as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_save_gates_segs ABI.
            unsafe {
                k.gdn_save_gates_segs
                    .launch((1, 1, 1), (128, 1, 1), 0, stream, &mut p)?;
            }
        }
        {
            let mut qs = d_qkv_silu.as_device_ptr();
            let mut br = d_beta_raw.as_device_ptr();
            let mut ar = d_alpha_raw.as_device_ptr();
            let mut db = d_db.as_device_ptr();
            let mut sa = d_sa.as_device_ptr();
            let mut bo = d_beta.as_device_ptr();
            let mut go = d_g.as_device_ptr();
            let mut mi = m_full as i32;
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut cc = conv_ch as i32;
            let mut ep = eps;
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
                &mut ep as *mut f32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_l2norm_qk_and_gates ABI.
            unsafe {
                k.gdn_l2norm_qk_and_gates.launch(
                    ((2 * h_k + 1) as u32, m_full as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut qs = d_qkv_silu.as_device_ptr();
            let mut bo = d_beta.as_device_ptr();
            let mut go = d_g.as_device_ptr();
            let mut sp = d_s_ptrs.as_device_ptr();
            let mut oo = d_o.as_device_ptr();
            let mut dp = d_desc.as_device_ptr();
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut cc = conv_ch as i32;
            let mut rm = 0i32;
            let mut p = [
                &mut qs as *mut u64 as *mut c_void,
                &mut bo as *mut u64 as *mut c_void,
                &mut go as *mut u64 as *mut c_void,
                &mut sp as *mut u64 as *mut c_void,
                &mut oo as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut hki as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
                &mut rm as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_window_verify_segs ABI.
            unsafe {
                k.gdn_window_verify_segs.launch(
                    ((h_v * 4) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        let mut s_after_verify = vec![0.0f32; s_elems];
        let mut c_after_verify = vec![0.0f32; c_elems];
        let mut got_o_4 = vec![0.0f32; m_full * h_v * 128];
        d_s_live.download_async(&mut s_after_verify, stream)?;
        d_c_live.download_async(&mut c_after_verify, stream)?;
        d_o.download_async(&mut got_o_4, stream)?;
        stream.synchronize()?;
        if s_after_verify != s_init || c_after_verify != c_init {
            return Err("wave14a non-mutating gdn_window_verify mutated live state".to_string());
        }
        let max_o_diff = got_o_4
            .iter()
            .zip(ref_o_4.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        if max_o_diff > 1e-5 {
            return Err(format!(
                "wave14a gdn_window_verify_segs parity failed max_diff={max_o_diff:.3e}"
            ));
        }

        let gdn_desc = GdnCommitLayerDesc {
            qkv_in_ptr: d_rep_qkv.as_device_ptr(),
            conv_w_ptr: d_cw.as_device_ptr(),
            conv_state_ptr: d_c_live.as_device_ptr(),
            beta_raw_ptr: d_rep_beta.as_device_ptr(),
            alpha_raw_ptr: d_rep_alpha.as_device_ptr(),
            dt_bias_ptr: d_db.as_device_ptr(),
            ssm_a_ptr: d_sa.as_device_ptr(),
            s_state_ptr: d_s_live.as_device_ptr(),
        };
        let ple_desc = PleCommitLayerDesc {
            normed_ptr: d_ple_norm.as_device_ptr(),
            hist_state_ptr: d_ple_hist.as_device_ptr(),
        };
        let qsa_desc = QsaCommitLayerDesc {
            k_idx_raw_ptr: d_qsa_k_raw.as_device_ptr(),
            k_raw_ring_ptr: d_qsa_ring.as_device_ptr(),
        };
        let qsa_null = QsaCommitLayerDesc::default();
        let d_gdn_descs = ctx.alloc_bytes(core::mem::size_of::<GdnCommitLayerDesc>())?;
        let d_ple_descs = ctx.alloc_bytes(core::mem::size_of::<PleCommitLayerDesc>())?;
        let d_qsa_descs = ctx.alloc_bytes(2 * core::mem::size_of::<QsaCommitLayerDesc>())?;
        d_gdn_descs.upload_async(&[gdn_desc], stream)?;
        d_ple_descs.upload_async(&[ple_desc], stream)?;
        d_qsa_descs.upload_async(&[qsa_desc, qsa_null], stream)?;

        {
            let mut lp = d_gdn_descs.as_device_ptr();
            let mut bp = d_beta_all.as_device_ptr();
            let mut gp = d_g_all.as_device_ptr();
            let mut dk = 0u64;
            let mut nk = n_keep as i32;
            let mut ng = 1i32;
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut cc = conv_ch as i32;
            let mut ep = eps;
            let mut p = [
                &mut lp as *mut u64 as *mut c_void,
                &mut bp as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut dk as *mut u64 as *mut c_void,
                &mut nk as *mut i32 as *mut c_void,
                &mut ng as *mut i32 as *mut c_void,
                &mut hki as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
                &mut ep as *mut f32 as *mut c_void,
            ];
            let gx = (2 * h_k + h_v + 1) as u32;
            // SAFETY: Argument types match k_gdn_commit_conv_l2_layers ABI.
            unsafe {
                k.gdn_commit_conv_l2_layers
                    .launch((gx, 1, 1), (128, 1, 1), 0, stream, &mut p)?;
            }
        }
        {
            let mut lp = d_gdn_descs.as_device_ptr();
            let mut bp = d_beta_all.as_device_ptr();
            let mut gp = d_g_all.as_device_ptr();
            let mut dk = 0u64;
            let mut nk = n_keep as i32;
            let mut ng = 1i32;
            let mut hki = h_k as i32;
            let mut hvi = h_v as i32;
            let mut cc = conv_ch as i32;
            let mut rm = 0i32;
            let mut p = [
                &mut lp as *mut u64 as *mut c_void,
                &mut bp as *mut u64 as *mut c_void,
                &mut gp as *mut u64 as *mut c_void,
                &mut dk as *mut u64 as *mut c_void,
                &mut nk as *mut i32 as *mut c_void,
                &mut ng as *mut i32 as *mut c_void,
                &mut hki as *mut i32 as *mut c_void,
                &mut hvi as *mut i32 as *mut c_void,
                &mut cc as *mut i32 as *mut c_void,
                &mut rm as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_gdn_commit_state_layers ABI.
            unsafe {
                k.gdn_commit_state_layers.launch(
                    ((h_v * 4) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut pp = d_ple_descs.as_device_ptr();
            let mut qp = d_qsa_descs.as_device_ptr();
            let mut dk = 0u64;
            let mut nk = n_keep as i32;
            let mut sp = start_pos;
            let mut np = 1i32;
            let mut nq = 2i32;
            let mut ch = hc_dim as i32;
            let mut p = [
                &mut pp as *mut u64 as *mut c_void,
                &mut qp as *mut u64 as *mut c_void,
                &mut dk as *mut u64 as *mut c_void,
                &mut nk as *mut i32 as *mut c_void,
                &mut sp as *mut i32 as *mut c_void,
                &mut np as *mut i32 as *mut c_void,
                &mut nq as *mut i32 as *mut c_void,
                &mut ch as *mut i32 as *mut c_void,
            ];
            let gx = ((hc_dim + 255) / 256) as u32;
            // SAFETY: Argument types match k_spec_commit_ple_qsa_layers ABI.
            unsafe {
                k.spec_commit_ple_qsa_layers
                    .launch((gx, 3, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }

        let mut got_s_2 = vec![0.0f32; s_elems];
        let mut got_c_2 = vec![0.0f32; c_elems];
        let mut got_ple = vec![0.0f32; ple_hist_elems];
        let mut got_qsa = vec![0.0f32; 4 * 128];
        d_s_live.download_async(&mut got_s_2, stream)?;
        d_c_live.download_async(&mut got_c_2, stream)?;
        d_ple_hist.download_async(&mut got_ple, stream)?;
        d_qsa_ring.download_async(&mut got_qsa, stream)?;
        stream.synchronize()?;

        let max_s_diff = got_s_2
            .iter()
            .zip(ref_s_2.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        let max_c_diff = got_c_2
            .iter()
            .zip(ref_c_2.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        if max_s_diff > 1e-5 || max_c_diff > 1e-6 {
            return Err(format!(
                "wave14a 3-launch GDN commit mismatch max_s={max_s_diff:.3e} max_c={max_c_diff:.3e}"
            ));
        }
        let mut ref_ple = ple_hist_init.clone();
        for t in 0..n_keep {
            for k_i in 0..8 {
                let src0 = (k_i + 1) * hc_dim;
                let dst0 = k_i * hc_dim;
                ref_ple.copy_within(src0..src0 + hc_dim, dst0);
            }
            ref_ple[8 * hc_dim..9 * hc_dim]
                .copy_from_slice(&ple_normed[t * hc_dim..(t + 1) * hc_dim]);
        }
        if got_ple != ref_ple {
            return Err("wave14a spec_commit_ple_qsa PLE history mismatch".to_string());
        }
        let mut ref_qsa = qsa_ring_init.clone();
        for t in 0..n_keep {
            let sl = ((start_pos as usize) + t) & 3;
            ref_qsa[sl * 128..(sl + 1) * 128]
                .copy_from_slice(&qsa_k_raw[t * 128..(t + 1) * 128]);
        }
        if got_qsa != ref_qsa {
            return Err("wave14a spec_commit_ple_qsa QSA k_ring mismatch".to_string());
        }
    }

    {
        let n_q = 2usize;
        let n_blocks = 40_000usize;
        let k_blk = 512usize;
        let n_parts = (n_blocks + 4095) / 4096;
        let n_g1 = (n_parts + 7) / 8;
        let mut scores = vec![0.0f32; n_q * n_blocks];
        let mut st = 0x142a_9913_5577_1123u64;
        for (i, v) in scores.iter_mut().enumerate() {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((st >> 33) as f32) / (u32::MAX as f32);
            *v = if i % 97 == 0 { 0.5 } else { (u - 0.1) * 12.0 };
        }
        let d_scores = ctx.alloc_bytes(scores.len() * 4)?;
        let d_k0 = ctx.alloc_bytes(n_q * n_parts * k_blk * 8)?;
        let d_k1 = ctx.alloc_bytes(n_q * n_g1 * k_blk * 8)?;
        let d_blks = ctx.alloc_bytes(n_q * k_blk * 4)?;
        d_scores.upload_async(&scores, stream)?;

        {
            let mut sp = d_scores.as_device_ptr();
            let mut kp = d_k0.as_device_ptr();
            let mut dp = 0u64;
            let mut nqi = n_q as i32;
            let mut nbi = n_blocks as i32;
            let mut ssi = n_blocks as i32;
            let mut npi = n_parts as i32;
            let mut kbi = k_blk as i32;
            let mut p = [
                &mut sp as *mut u64 as *mut c_void,
                &mut kp as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut nqi as *mut i32 as *mut c_void,
                &mut nbi as *mut i32 as *mut c_void,
                &mut ssi as *mut i32 as *mut c_void,
                &mut npi as *mut i32 as *mut c_void,
                &mut kbi as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_topk_part_s1 ABI.
            unsafe {
                k.qsa_idx_topk_part_s1.launch(
                    (n_parts as u32, n_q as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut ip = d_k0.as_device_ptr();
            let mut op = d_k1.as_device_ptr();
            let mut bp = 0u64;
            let mut cp = 0u64;
            let mut dp = 0u64;
            let mut nqi = n_q as i32;
            let mut nii = n_parts as i32;
            let mut noi = n_g1 as i32;
            let mut kbi = k_blk as i32;
            let mut qpf = 0i32;
            let mut p = [
                &mut ip as *mut u64 as *mut c_void,
                &mut op as *mut u64 as *mut c_void,
                &mut bp as *mut u64 as *mut c_void,
                &mut cp as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut nqi as *mut i32 as *mut c_void,
                &mut nii as *mut i32 as *mut c_void,
                &mut noi as *mut i32 as *mut c_void,
                &mut kbi as *mut i32 as *mut c_void,
                &mut qpf as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_topk_part_merge ABI.
            unsafe {
                k.qsa_idx_topk_part_merge.launch(
                    (n_g1 as u32, n_q as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut ip = d_k1.as_device_ptr();
            let mut op = 0u64;
            let mut bp = d_blks.as_device_ptr();
            let mut cp = 0u64;
            let mut dp = 0u64;
            let mut nqi = n_q as i32;
            let mut nii = n_g1 as i32;
            let mut noi = 1i32;
            let mut kbi = k_blk as i32;
            let mut qpf = 0i32;
            let mut p = [
                &mut ip as *mut u64 as *mut c_void,
                &mut op as *mut u64 as *mut c_void,
                &mut bp as *mut u64 as *mut c_void,
                &mut cp as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut nqi as *mut i32 as *mut c_void,
                &mut nii as *mut i32 as *mut c_void,
                &mut noi as *mut i32 as *mut c_void,
                &mut kbi as *mut i32 as *mut c_void,
                &mut qpf as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_topk_part_merge ABI.
            unsafe {
                k.qsa_idx_topk_part_merge.launch(
                    (1, n_q as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        let mut got_blks = vec![0i32; n_q * k_blk];
        d_blks.download_async(&mut got_blks, stream)?;
        stream.synchronize()?;

        for q in 0..n_q {
            let row = &scores[q * n_blocks..(q + 1) * n_blocks];
            let mut ref_idx: Vec<usize> = (0..n_blocks).collect();
            ref_idx.sort_unstable_by(|&a, &b| {
                row[b].total_cmp(&row[a]).then_with(|| a.cmp(&b))
            });
            let mut ref_set: Vec<i32> = ref_idx[..k_blk].iter().map(|&x| x as i32).collect();
            let mut got_set: Vec<i32> = got_blks[q * k_blk..(q + 1) * k_blk].to_vec();
            ref_set.sort_unstable();
            got_set.sort_unstable();
            if got_set != ref_set {
                return Err(format!(
                    "wave14a qsa_idx_topk_part exact top-512 mismatch for query {q}"
                ));
            }
        }

        let n_b_cell = 12_000usize;
        let q_pos_cell = (n_b_cell * 4 + 2) as i32;
        let n_p_cell = (n_b_cell + 4095) / 4096;
        let mut desc_c = BatchStepDesc::default();
        desc_c.row_pos[0] = q_pos_cell;
        let d_desc_c = ctx.alloc_bytes(core::mem::size_of::<BatchStepDesc>())?;
        d_desc_c.upload_async(&[desc_c], stream)?;
        let d_cells = ctx.alloc_bytes(2051 * 4)?;
        {
            let mut sp = d_scores.as_device_ptr();
            let mut kp = d_k0.as_device_ptr();
            let mut dp = d_desc_c.as_device_ptr();
            let mut nqi = 1i32;
            let mut nbi = 0i32;
            let mut ssi = n_blocks as i32;
            let mut npi = n_p_cell as i32;
            let mut kbi = k_blk as i32;
            let mut p = [
                &mut sp as *mut u64 as *mut c_void,
                &mut kp as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut nqi as *mut i32 as *mut c_void,
                &mut nbi as *mut i32 as *mut c_void,
                &mut ssi as *mut i32 as *mut c_void,
                &mut npi as *mut i32 as *mut c_void,
                &mut kbi as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_topk_part_s1 ABI.
            unsafe {
                k.qsa_idx_topk_part_s1.launch(
                    (n_p_cell as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut ip = d_k0.as_device_ptr();
            let mut op = 0u64;
            let mut bp = 0u64;
            let mut cp = d_cells.as_device_ptr();
            let mut dp = d_desc_c.as_device_ptr();
            let mut nqi = 1i32;
            let mut nii = n_p_cell as i32;
            let mut noi = 1i32;
            let mut kbi = k_blk as i32;
            let mut qpf = 0i32;
            let mut p = [
                &mut ip as *mut u64 as *mut c_void,
                &mut op as *mut u64 as *mut c_void,
                &mut bp as *mut u64 as *mut c_void,
                &mut cp as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut nqi as *mut i32 as *mut c_void,
                &mut nii as *mut i32 as *mut c_void,
                &mut noi as *mut i32 as *mut c_void,
                &mut kbi as *mut i32 as *mut c_void,
                &mut qpf as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_qsa_idx_topk_part_merge ABI.
            unsafe {
                k.qsa_idx_topk_part_merge
                    .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }
        let mut got_cells = vec![0i32; 2051];
        d_cells.download_async(&mut got_cells, stream)?;
        stream.synchronize()?;
        if got_cells[2048] != 48_000 || got_cells[2049] != 48_001 || got_cells[2050] != 48_002 {
            return Err(format!(
                "wave14a qsa_idx_topk_part tail cells mismatch: {:?}",
                &got_cells[2048..2051]
            ));
        }
    }

    {
        let m_rows = 3usize;
        let vocab = 8192usize;
        let n_parts = 32usize;
        let logits = df2_synth_vec(0x1431, m_rows * vocab, 5.5);
        let d_logits = ctx.alloc_bytes(logits.len() * 4)?;
        d_logits.upload_async(&logits, stream)?;

        let mut desc = BatchStepDesc::default();
        desc.inv_temps[0] = 0.0;
        desc.inv_temps[1] = 1.25;
        desc.inv_temps[2] = 0.7;
        desc.top_k_req = 64;
        let d_desc = ctx.alloc_bytes(core::mem::size_of::<BatchStepDesc>())?;
        d_desc.upload_async(&[desc], stream)?;

        let d_pmax = ctx.alloc_bytes(m_rows * n_parts * 4)?;
        let d_psum = ctx.alloc_bytes(m_rows * n_parts * 4)?;
        let d_pids = ctx.alloc_bytes(m_rows * n_parts * 64 * 4)?;
        let d_pvals = ctx.alloc_bytes(m_rows * n_parts * 64 * 4)?;
        let mut h_wire = ctx.alloc_mapped_pinned_bytes(
            m_rows * core::mem::size_of::<CompactLogitsWire>(),
        )?;
        h_wire.as_mut_slice().fill(0);

        {
            let mut lp = d_logits.as_device_ptr();
            let mut dp = d_desc.as_device_ptr();
            let mut pm = d_pmax.as_device_ptr();
            let mut ps = d_psum.as_device_ptr();
            let mut pi = d_pids.as_device_ptr();
            let mut pv = d_pvals.as_device_ptr();
            let mut mi = m_rows as i32;
            let mut vi = vocab as i32;
            let mut p = [
                &mut lp as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut pm as *mut u64 as *mut c_void,
                &mut ps as *mut u64 as *mut c_void,
                &mut pi as *mut u64 as *mut c_void,
                &mut pv as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut vi as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_logits_topk64_z_s1 ABI.
            unsafe {
                k.logits_topk64_z_s1.launch(
                    (n_parts as u32, m_rows as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut pm = d_pmax.as_device_ptr();
            let mut ps = d_psum.as_device_ptr();
            let mut pi = d_pids.as_device_ptr();
            let mut pv = d_pvals.as_device_ptr();
            let mut dp = d_desc.as_device_ptr();
            let mut op = h_wire.as_device_ptr();
            let mut mi = m_rows as i32;
            let mut np = n_parts as i32;
            let mut p = [
                &mut pm as *mut u64 as *mut c_void,
                &mut ps as *mut u64 as *mut c_void,
                &mut pi as *mut u64 as *mut c_void,
                &mut pv as *mut u64 as *mut c_void,
                &mut dp as *mut u64 as *mut c_void,
                &mut op as *mut u64 as *mut c_void,
                &mut mi as *mut i32 as *mut c_void,
                &mut np as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_logits_topk64_z_s2 ABI.
            unsafe {
                k.logits_topk64_z_s2.launch(
                    (m_rows as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut p,
                )?;
            }
        }
        stream.synchronize()?;

        for r in 0..m_rows {
            // SAFETY: h_wire holds m_rows aligned CompactLogitsWire structs after synchronize.
            let w = unsafe { &*(h_wire.as_slice().as_ptr() as *const CompactLogitsWire).add(r) };
            let row = &logits[r * vocab..(r + 1) * vocab];
            let mut order: Vec<usize> = (0..vocab).collect();
            order.sort_unstable_by(|&a, &b| {
                row[b].total_cmp(&row[a]).then_with(|| a.cmp(&b))
            });
            let inv_t = desc.inv_temps[r];
            if inv_t <= 0.0 {
                if w.count != 1 || w.ids[0] != order[0] as i32 || (w.max_logit - row[order[0]]).abs() > 1e-6 {
                    return Err(format!(
                        "wave14a logits_topk64 greedy row {r} mismatch got=({},{},{}) ref=({},{})",
                        w.count, w.ids[0], w.max_logit, order[0], row[order[0]]
                    ));
                }
            } else {
                if w.count != 64 {
                    return Err(format!("wave14a logits_topk64 row {r} count={} != 64", w.count));
                }
                for i in 0..64 {
                    if w.ids[i] != order[i] as i32 || (w.vals[i] - row[order[i]]).abs() > 1e-6 {
                        return Err(format!(
                            "wave14a logits_topk64 row {r} rank {i} mismatch got=({},{}) ref=({},{})",
                            w.ids[i], w.vals[i], order[i], row[order[i]]
                        ));
                    }
                }
                let max_l = row[order[0]] as f64;
                let mut z_ref = 0.0f64;
                for &v in row {
                    z_ref += (((v as f64) - max_l) * (inv_t as f64)).exp();
                }
                let rel_z = (w.sum_exp_all - z_ref).abs() / z_ref.max(1e-12);
                if rel_z > 5e-4 {
                    return Err(format!(
                        "wave14a logits_topk64 row {r} sum_exp_all rel_err={rel_z:.3e} got={} ref={z_ref}",
                        w.sum_exp_all
                    ));
                }
            }
        }
    }

    {
        let m_b = 2usize;
        let h_q = 8usize;
        let h_kv = 2usize;
        let hd = 256usize;
        let n_rot = 64usize;
        let n_splits = 4usize;
        let max_len = 16usize;
        let row_stride = h_kv * 2 * 272;
        let kv_bytes = max_len * row_stride;

        let q_full = df2_synth_vec(0x1441, m_b * h_q * 2 * hd, 0.5);
        let k_in = df2_synth_vec(0x1442, m_b * h_kv * hd, 0.5);
        let v_in = df2_synth_vec(0x1443, m_b * h_kv * hd, 0.5);
        let q_nw = df2_synth_vec(0x1444, hd, 0.8);
        let k_nw = df2_synth_vec(0x1445, hd, 0.8);

        let d_qfull = ctx.alloc_bytes(q_full.len() * 4)?;
        let d_kin = ctx.alloc_bytes(k_in.len() * 4)?;
        let d_vin = ctx.alloc_bytes(v_in.len() * 4)?;
        let d_qnw = ctx.alloc_bytes(hd * 4)?;
        let d_knw = ctx.alloc_bytes(hd * 4)?;
        let d_qout = ctx.alloc_bytes(m_b * h_q * hd * 4)?;
        let d_gate = ctx.alloc_bytes(m_b * h_q * hd * 4)?;
        let d_kv0 = ctx.alloc_bytes(kv_bytes)?;
        let d_kv1 = ctx.alloc_bytes(kv_bytes)?;
        let d_part_o = ctx.alloc_bytes(m_b * h_q * n_splits * hd * 4)?;
        let d_part_ml = ctx.alloc_bytes(m_b * h_q * n_splits * 2 * 4)?;
        let d_out_b = ctx.alloc_bytes(m_b * h_q * hd * 4)?;
        let d_out_s = ctx.alloc_bytes(h_q * hd * 4)?;
        let d_step = ctx.alloc_bytes(4)?;

        d_qfull.upload_async(&q_full, stream)?;
        d_kin.upload_async(&k_in, stream)?;
        d_vin.upload_async(&v_in, stream)?;
        d_qnw.upload_async(&q_nw, stream)?;
        d_knw.upload_async(&k_nw, stream)?;

        let d_vram_ptrs = ctx.alloc_bytes(2 * 8)?;
        let d_zero_ptrs = ctx.alloc_bytes(2 * 8)?;
        d_vram_ptrs.upload_async(&[d_kv0.as_device_ptr(), d_kv1.as_device_ptr()], stream)?;
        d_zero_ptrs.upload_async(&[0u64, 0u64], stream)?;

        let mut out_rot0 = vec![0.0f32; m_b * h_q * hd];
        let mut out_rot1 = vec![0.0f32; m_b * h_q * hd];
        for kv_rot in [0i32, 1i32] {
            d_kv0.memset_zero_async(0, kv_bytes, stream)?;
            d_kv1.memset_zero_async(0, kv_bytes, stream)?;
            for fill_p in 0..9i32 {
                let mut desc_f = BatchStepDesc::default();
                desc_f.row_slot[0] = 0;
                desc_f.row_pos[0] = fill_p.min(4);
                desc_f.row_slot[1] = 1;
                desc_f.row_pos[1] = fill_p;
                let d_df = ctx.alloc_bytes(core::mem::size_of::<BatchStepDesc>())?;
                d_df.upload_async(&[desc_f], stream)?;
                let mut qf = d_qfull.as_device_ptr();
                let mut ki = d_kin.as_device_ptr();
                let mut vi = d_vin.as_device_ptr();
                let mut qn = d_qnw.as_device_ptr();
                let mut kn = d_knw.as_device_ptr();
                let mut qo = d_qout.as_device_ptr();
                let mut go = d_gate.as_device_ptr();
                let mut vp = d_vram_ptrs.as_device_ptr();
                let mut hp = d_zero_ptrs.as_device_ptr();
                let mut pp = d_zero_ptrs.as_device_ptr();
                let mut dp = d_df.as_device_ptr();
                let mut mi = m_b as i32;
                let mut hqi = h_q as i32;
                let mut hkvi = h_kv as i32;
                let mut hdi = hd as i32;
                let mut nri = n_rot as i32;
                let mut th = 10000.0f32;
                let mut ep = 1e-6f32;
                let mut rn = 1i32;
                let mut kr = kv_rot;
                let mut p = [
                    &mut qf as *mut u64 as *mut c_void,
                    &mut ki as *mut u64 as *mut c_void,
                    &mut vi as *mut u64 as *mut c_void,
                    &mut qn as *mut u64 as *mut c_void,
                    &mut kn as *mut u64 as *mut c_void,
                    &mut qo as *mut u64 as *mut c_void,
                    &mut go as *mut u64 as *mut c_void,
                    &mut vp as *mut u64 as *mut c_void,
                    &mut hp as *mut u64 as *mut c_void,
                    &mut pp as *mut u64 as *mut c_void,
                    &mut dp as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut hqi as *mut i32 as *mut c_void,
                    &mut hkvi as *mut i32 as *mut c_void,
                    &mut hdi as *mut i32 as *mut c_void,
                    &mut nri as *mut i32 as *mut c_void,
                    &mut th as *mut f32 as *mut c_void,
                    &mut ep as *mut f32 as *mut c_void,
                    &mut rn as *mut i32 as *mut c_void,
                    &mut kr as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_prep_qkv_write_q8_segs ABI.
                unsafe {
                    k.qsa_prep_qkv_write_q8_segs.launch(
                        ((h_q + h_kv) as u32, m_b as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            }
            let mut desc_d = BatchStepDesc::default();
            desc_d.row_slot[0] = 0;
            desc_d.row_pos[0] = 5;
            desc_d.row_slot[1] = 1;
            desc_d.row_pos[1] = 9;
            let d_dd = ctx.alloc_bytes(core::mem::size_of::<BatchStepDesc>())?;
            d_dd.upload_async(&[desc_d], stream)?;

            {
                let mut qf = d_qfull.as_device_ptr();
                let mut ki = d_kin.as_device_ptr();
                let mut vi = d_vin.as_device_ptr();
                let mut qn = d_qnw.as_device_ptr();
                let mut kn = d_knw.as_device_ptr();
                let mut qo = d_qout.as_device_ptr();
                let mut go = d_gate.as_device_ptr();
                let mut vp = d_vram_ptrs.as_device_ptr();
                let mut hp = d_zero_ptrs.as_device_ptr();
                let mut pp = d_zero_ptrs.as_device_ptr();
                let mut dp = d_dd.as_device_ptr();
                let mut mi = m_b as i32;
                let mut hqi = h_q as i32;
                let mut hkvi = h_kv as i32;
                let mut hdi = hd as i32;
                let mut nri = n_rot as i32;
                let mut th = 10000.0f32;
                let mut ep = 1e-6f32;
                let mut rn = 1i32;
                let mut kr = kv_rot;
                let mut p = [
                    &mut qf as *mut u64 as *mut c_void,
                    &mut ki as *mut u64 as *mut c_void,
                    &mut vi as *mut u64 as *mut c_void,
                    &mut qn as *mut u64 as *mut c_void,
                    &mut kn as *mut u64 as *mut c_void,
                    &mut qo as *mut u64 as *mut c_void,
                    &mut go as *mut u64 as *mut c_void,
                    &mut vp as *mut u64 as *mut c_void,
                    &mut hp as *mut u64 as *mut c_void,
                    &mut pp as *mut u64 as *mut c_void,
                    &mut dp as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut hqi as *mut i32 as *mut c_void,
                    &mut hkvi as *mut i32 as *mut c_void,
                    &mut hdi as *mut i32 as *mut c_void,
                    &mut nri as *mut i32 as *mut c_void,
                    &mut th as *mut f32 as *mut c_void,
                    &mut ep as *mut f32 as *mut c_void,
                    &mut rn as *mut i32 as *mut c_void,
                    &mut kr as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_prep_qkv_write_q8_segs ABI.
                unsafe {
                    k.qsa_prep_qkv_write_q8_segs.launch(
                        ((h_q + h_kv) as u32, m_b as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            }
            {
                let mut qp = d_qout.as_device_ptr();
                let mut vp = d_vram_ptrs.as_device_ptr();
                let mut hp = d_zero_ptrs.as_device_ptr();
                let mut pp = d_zero_ptrs.as_device_ptr();
                let mut cp = 0u64;
                let mut dp = d_dd.as_device_ptr();
                let mut po = d_part_o.as_device_ptr();
                let mut pml = d_part_ml.as_device_ptr();
                let mut mi = m_b as i32;
                let mut hqi = h_q as i32;
                let mut hkvi = h_kv as i32;
                let mut nc = 2051i32;
                let mut ns = n_splits as i32;
                let mut p = [
                    &mut qp as *mut u64 as *mut c_void,
                    &mut vp as *mut u64 as *mut c_void,
                    &mut hp as *mut u64 as *mut c_void,
                    &mut pp as *mut u64 as *mut c_void,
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
                    k.qsa_decode_q8_gqa_splitk_batched.launch(
                        (h_kv as u32, n_splits as u32, m_b as u32),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            }
            {
                let mut po = d_part_o.as_device_ptr();
                let mut pml = d_part_ml.as_device_ptr();
                let mut gp = d_gate.as_device_ptr();
                let mut of = d_out_b.as_device_ptr();
                let mut oq = 0u64;
                let mut mi = m_b as i32;
                let mut hqi = h_q as i32;
                let mut ns = n_splits as i32;
                let mut kr = kv_rot;
                let mut p = [
                    &mut po as *mut u64 as *mut c_void,
                    &mut pml as *mut u64 as *mut c_void,
                    &mut gp as *mut u64 as *mut c_void,
                    &mut of as *mut u64 as *mut c_void,
                    &mut oq as *mut u64 as *mut c_void,
                    &mut mi as *mut i32 as *mut c_void,
                    &mut hqi as *mut i32 as *mut c_void,
                    &mut ns as *mut i32 as *mut c_void,
                    &mut kr as *mut i32 as *mut c_void,
                ];
                // SAFETY: Argument types match k_qsa_split_reduce_gate_q8_batched ABI.
                unsafe {
                    k.qsa_split_reduce_gate_q8_batched.launch(
                        (h_q as u32, m_b as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut p,
                    )?;
                }
            }
            if kv_rot == 0 {
                d_out_b.download_async(&mut out_rot0, stream)?;
                stream.synchronize()?;
                for t in 0..m_b {
                    let kv_ptr = if t == 0 {
                        d_kv0.as_device_ptr()
                    } else {
                        d_kv1.as_device_ptr()
                    };
                    let step_v = if t == 0 { 5i32 } else { 9i32 };
                    d_step.upload_async(&[step_v], stream)?;
                    {
                        let mut qp = d_qout.as_device_ptr() + (t * h_q * hd * 4) as u64;
                        let mut kp = kv_ptr;
                        let mut hp = 0u64;
                        let mut pp = 0u64;
                        let mut cp = 0u64;
                        let mut sp = d_step.as_device_ptr();
                        let mut po = d_part_o.as_device_ptr();
                        let mut pml = d_part_ml.as_device_ptr();
                        let mut hqi = h_q as i32;
                        let mut hkvi = h_kv as i32;
                        let mut nc = 2051i32;
                        let mut ns = n_splits as i32;
                        let mut p = [
                            &mut qp as *mut u64 as *mut c_void,
                            &mut kp as *mut u64 as *mut c_void,
                            &mut hp as *mut u64 as *mut c_void,
                            &mut pp as *mut u64 as *mut c_void,
                            &mut cp as *mut u64 as *mut c_void,
                            &mut sp as *mut u64 as *mut c_void,
                            &mut po as *mut u64 as *mut c_void,
                            &mut pml as *mut u64 as *mut c_void,
                            &mut hqi as *mut i32 as *mut c_void,
                            &mut hkvi as *mut i32 as *mut c_void,
                            &mut nc as *mut i32 as *mut c_void,
                            &mut ns as *mut i32 as *mut c_void,
                        ];
                        // SAFETY: Argument types match k_qsa_decode_q8_gqa_splitk ABI.
                        unsafe {
                            k.qsa_decode_q8_gqa_splitk.launch(
                                (h_kv as u32, n_splits as u32, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut p,
                            )?;
                        }
                    }
                    {
                        let mut po = d_part_o.as_device_ptr();
                        let mut pml = d_part_ml.as_device_ptr();
                        let mut gp = d_gate.as_device_ptr() + (t * h_q * hd * 4) as u64;
                        let mut of = d_out_s.as_device_ptr();
                        let mut oq = 0u64;
                        let mut hqi = h_q as i32;
                        let mut ns = n_splits as i32;
                        let mut p = [
                            &mut po as *mut u64 as *mut c_void,
                            &mut pml as *mut u64 as *mut c_void,
                            &mut gp as *mut u64 as *mut c_void,
                            &mut of as *mut u64 as *mut c_void,
                            &mut oq as *mut u64 as *mut c_void,
                            &mut hqi as *mut i32 as *mut c_void,
                            &mut ns as *mut i32 as *mut c_void,
                        ];
                        // SAFETY: Argument types match k_qsa_split_reduce_gate_q8 ABI.
                        unsafe {
                            k.qsa_split_reduce_gate_q8.launch(
                                (h_q as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut p,
                            )?;
                        }
                    }
                    let mut ref_t = vec![0.0f32; h_q * hd];
                    d_out_s.download_async(&mut ref_t, stream)?;
                    stream.synchronize()?;
                    let got_t = &out_rot0[t * h_q * hd..(t + 1) * h_q * hd];
                    let md = got_t
                        .iter()
                        .zip(ref_t.iter())
                        .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
                    if md > 1e-5 {
                        return Err(format!(
                            "wave14a qsa_decode_batched slot {t} parity failed max_diff={md:.3e}"
                        ));
                    }
                }
            } else {
                d_out_b.download_async(&mut out_rot1, stream)?;
                stream.synchronize()?;
            }
        }
        let mut sq_e = 0.0f64;
        let mut sq_r = 0.0f64;
        for (&a, &b) in out_rot1.iter().zip(out_rot0.iter()) {
            let d = (a - b) as f64;
            sq_e += d * d;
            sq_r += (b as f64) * (b as f64);
        }
        let rel_rot = (sq_e / sq_r.max(1e-12)).sqrt();
        if rel_rot > 3e-2 {
            return Err(format!(
                "wave14a qsa_decode_batched kv_rot=1 FWHT identity failed rel_l2={rel_rot:.3e}"
            ));
        }
    }

    {
        let vocab = 64usize;
        let rank = 32usize;
        let k_sel = 8usize;
        let draft_rows = 4usize;
        let pred_f32 = df2_synth_vec(0x1451, vocab * rank, 0.7);
        let succ_f32 = df2_synth_vec(0x1452, vocab * rank, 0.7);
        let pred_q4 = quant_q4_0_matrix(&pred_f32, vocab, rank);
        let succ_q4 = quant_q4_0_matrix(&succ_f32, vocab, rank);
        let rb = Dflash2Dtype::Q4_0.row_bytes(rank)?;
        let mut tok_to_short = vec![-1i32; vocab];
        let mut short_pred = Vec::<u8>::with_capacity((vocab / 2) * rb);
        let mut short_succ = Vec::<u8>::with_capacity((vocab / 2) * rb);
        for v in (0..vocab).step_by(2) {
            tok_to_short[v] = (v / 2) as i32;
            short_pred.extend_from_slice(&pred_q4[v * rb..(v + 1) * rb]);
            short_succ.extend_from_slice(&succ_q4[v * rb..(v + 1) * rb]);
        }

        let sel_hp = df2_synth_vec(0x1453, draft_rows * rank, 0.5);
        let mut top_ids = vec![0i32; draft_rows * k_sel];
        let mut top_vals = vec![0.0f32; draft_rows * k_sel];
        for i in 0..draft_rows {
            for j in 0..k_sel {
                top_ids[i * k_sel + j] = ((i * 7 + j * 3 + 1) % vocab) as i32;
                top_vals[i * k_sel + j] = 2.0 - 0.15 * (j as f32) + 0.03 * (i as f32);
            }
        }
        let step = Dflash2StepParams {
            tok_ids: [3; 8],
            start_pos: 10,
            c_lo: 0,
            c_len: 10,
            anchor_tok: 3,
            pad: [0; 4],
        };

        let d_step = ctx.alloc_bytes(core::mem::size_of::<Dflash2StepParams>())?;
        let d_pred_full = ctx.alloc_bytes(pred_q4.len())?;
        let d_succ_full = ctx.alloc_bytes(succ_q4.len())?;
        let d_pred_sh = ctx.alloc_bytes(short_pred.len())?;
        let d_succ_sh = ctx.alloc_bytes(short_succ.len())?;
        let mut h_pred = ctx.alloc_mapped_pinned_bytes(pred_q4.len())?;
        let mut h_succ = ctx.alloc_mapped_pinned_bytes(succ_q4.len())?;
        h_pred.as_mut_slice().copy_from_slice(&pred_q4);
        h_succ.as_mut_slice().copy_from_slice(&succ_q4);
        let d_t2s = ctx.alloc_bytes(vocab * 4)?;
        let d_hp = ctx.alloc_bytes(sel_hp.len() * 4)?;
        let d_tids = ctx.alloc_bytes(top_ids.len() * 4)?;
        let d_tvals = ctx.alloc_bytes(top_vals.len() * 4)?;
        let d_p_ref = ctx.alloc_bytes(draft_rows * 4)?;
        let d_t1_ref = ctx.alloc_bytes(draft_rows * 4)?;
        let d_pr_ref = ctx.alloc_bytes(draft_rows * 4)?;
        let d_p_sh = ctx.alloc_bytes(draft_rows * 4)?;
        let d_t1_sh = ctx.alloc_bytes(draft_rows * 4)?;
        let d_pr_sh = ctx.alloc_bytes(draft_rows * 4)?;

        d_step.upload_async(&[step], stream)?;
        d_pred_full.upload_async(&pred_q4, stream)?;
        d_succ_full.upload_async(&succ_q4, stream)?;
        d_pred_sh.upload_async(&short_pred, stream)?;
        d_succ_sh.upload_async(&short_succ, stream)?;
        d_t2s.upload_async(&tok_to_short, stream)?;
        d_hp.upload_async(&sel_hp, stream)?;
        d_tids.upload_async(&top_ids, stream)?;
        d_tvals.upload_async(&top_vals, stream)?;

        let cb_code = dflash2_cb_dtype_code(Dflash2Dtype::Q4_0);
        {
            let mut sp = d_step.as_device_ptr();
            let mut pc = d_pred_full.as_device_ptr();
            let mut sc = d_succ_full.as_device_ptr();
            let mut hp = d_hp.as_device_ptr();
            let mut ti = d_tids.as_device_ptr();
            let mut tv = d_tvals.as_device_ptr();
            let mut op = d_p_ref.as_device_ptr();
            let mut ot = d_t1_ref.as_device_ptr();
            let mut or = d_pr_ref.as_device_ptr();
            let mut dr = draft_rows as i32;
            let mut rk = rank as i32;
            let mut ks = k_sel as i32;
            let mut cd = cb_code;
            let mut p = [
                &mut sp as *mut u64 as *mut c_void,
                &mut pc as *mut u64 as *mut c_void,
                &mut sc as *mut u64 as *mut c_void,
                &mut hp as *mut u64 as *mut c_void,
                &mut ti as *mut u64 as *mut c_void,
                &mut tv as *mut u64 as *mut c_void,
                &mut op as *mut u64 as *mut c_void,
                &mut ot as *mut u64 as *mut c_void,
                &mut or as *mut u64 as *mut c_void,
                &mut dr as *mut i32 as *mut c_void,
                &mut rk as *mut i32 as *mut c_void,
                &mut ks as *mut i32 as *mut c_void,
                &mut cd as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_dflash2_select_path ABI.
            unsafe {
                k.dflash2_select_path
                    .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }
        {
            let mut sp = d_step.as_device_ptr();
            let mut spc = d_pred_sh.as_device_ptr();
            let mut ssc = d_succ_sh.as_device_ptr();
            let mut hpc = h_pred.as_device_ptr();
            let mut hsc = h_succ.as_device_ptr();
            let mut t2s = d_t2s.as_device_ptr();
            let mut hp = d_hp.as_device_ptr();
            let mut ti = d_tids.as_device_ptr();
            let mut tv = d_tvals.as_device_ptr();
            let mut op = d_p_sh.as_device_ptr();
            let mut ot = d_t1_sh.as_device_ptr();
            let mut or = d_pr_sh.as_device_ptr();
            let mut dr = draft_rows as i32;
            let mut rk = rank as i32;
            let mut ks = k_sel as i32;
            let mut cd = cb_code;
            let mut p = [
                &mut sp as *mut u64 as *mut c_void,
                &mut spc as *mut u64 as *mut c_void,
                &mut ssc as *mut u64 as *mut c_void,
                &mut hpc as *mut u64 as *mut c_void,
                &mut hsc as *mut u64 as *mut c_void,
                &mut t2s as *mut u64 as *mut c_void,
                &mut hp as *mut u64 as *mut c_void,
                &mut ti as *mut u64 as *mut c_void,
                &mut tv as *mut u64 as *mut c_void,
                &mut op as *mut u64 as *mut c_void,
                &mut ot as *mut u64 as *mut c_void,
                &mut or as *mut u64 as *mut c_void,
                &mut dr as *mut i32 as *mut c_void,
                &mut rk as *mut i32 as *mut c_void,
                &mut ks as *mut i32 as *mut c_void,
                &mut cd as *mut i32 as *mut c_void,
            ];
            // SAFETY: Argument types match k_dflash2_select_path_shortlist ABI.
            unsafe {
                k.dflash2_select_path_shortlist
                    .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
            }
        }
        let mut p_ref = vec![0i32; draft_rows];
        let mut t1_ref = vec![0i32; draft_rows];
        let mut pr_ref = vec![0.0f32; draft_rows];
        let mut p_sh = vec![0i32; draft_rows];
        let mut t1_sh = vec![0i32; draft_rows];
        let mut pr_sh = vec![0.0f32; draft_rows];
        d_p_ref.download_async(&mut p_ref, stream)?;
        d_t1_ref.download_async(&mut t1_ref, stream)?;
        d_pr_ref.download_async(&mut pr_ref, stream)?;
        d_p_sh.download_async(&mut p_sh, stream)?;
        d_t1_sh.download_async(&mut t1_sh, stream)?;
        d_pr_sh.download_async(&mut pr_sh, stream)?;
        stream.synchronize()?;
        let max_pr = pr_sh
            .iter()
            .zip(pr_ref.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        if p_sh != p_ref || t1_sh != t1_ref || max_pr > 1e-6 {
            return Err(format!(
                "wave14a dflash2_select_path_shortlist mismatch path={p_sh:?}/{p_ref:?} max_pr={max_pr:.3e}"
            ));
        }
    }

    {
        let d_dim = 512usize;
        let m_mt = 3usize;
        let total = m_mt * d_dim;
        let base_v = df2_synth_vec(0x1461, total, 1.0);
        let cpu_v = df2_synth_vec(0x1462, total, 0.5);
        let fetch_v = df2_synth_vec(0x1463, total, 0.25);

        let d_dst = ctx.alloc_bytes(total * 4)?;
        let d_fetch = ctx.alloc_bytes(total * 4)?;
        let mut h_cpu = ctx.alloc_mapped_pinned_bytes(total * 4)?;
        // SAFETY: h_cpu is 4-byte aligned with length total * 4.
        unsafe {
            core::ptr::copy_nonoverlapping(
                cpu_v.as_ptr() as *const u8,
                h_cpu.as_mut_slice().as_mut_ptr(),
                total * 4,
            );
        }
        d_fetch.upload_async(&fetch_v, stream)?;
        let mut h_flag = ctx.alloc_mapped_pinned_bytes(16)?;
        let d_desc_m1 = ctx.alloc_bytes(core::mem::size_of::<MoeTopKDesc>())?;
        let mut topk_desc = MoeTopKDesc::default();
        topk_desc.n_hits = 6;
        d_desc_m1.upload_async(&[topk_desc], stream)?;
        let d_grps = ctx.alloc_bytes(2 * core::mem::size_of::<MoeGroupDesc>())?;
        let mut g_sent = [MoeGroupDesc::default(); 2];
        g_sent[1].mid_base = 1;
        // SAFETY: MoeGroupDesc is repr(C) POD.
        let g_bytes = unsafe {
            core::slice::from_raw_parts(
                g_sent.as_ptr() as *const u8,
                2 * core::mem::size_of::<MoeGroupDesc>(),
            )
        };
        d_grps.upload_async(g_bytes, stream)?;

        for fetch_active in [0u32, 1u32] {
            let flags = [0u32, 0u32, 0u32, fetch_active];
            // SAFETY: h_flag holds 4 u32 words.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    flags.as_ptr() as *const u8,
                    h_flag.as_mut_slice().as_mut_ptr(),
                    16,
                );
            }
            d_dst.upload_async(&base_v, stream)?;
            {
                let mut dst = d_dst.as_device_ptr();
                let mut sc = h_cpu.as_device_ptr();
                let mut sf = d_fetch.as_device_ptr();
                let mut fl = h_flag.as_device_ptr();
                let mut dp = d_desc_m1.as_device_ptr();
                let mut di = d_dim as i32;
                let mut kt = 8i32;
                let mut p = [
                    &mut dst as *mut u64 as *mut c_void,
                    &mut sc as *mut u64 as *mut c_void,
                    &mut sf as *mut u64 as *mut c_void,
                    &mut fl as *mut u64 as *mut c_void,
                    &mut dp as *mut u64 as *mut c_void,
                    &mut di as *mut i32 as *mut c_void,
                    &mut kt as *mut i32 as *mut c_void,
                ];
                let gx = (((d_dim / 4) + 255) / 256) as u32;
                // SAFETY: Argument types match k_add_from_mapped_and_fetch_m1 ABI.
                unsafe {
                    k.add_from_mapped_and_fetch_m1
                        .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }
            let mut got1 = vec![0.0f32; d_dim];
            d_dst.download_at_async(0, &mut got1, stream)?;
            stream.synchronize()?;
            for i in 0..d_dim {
                let exp = base_v[i] + cpu_v[i] + if fetch_active != 0 { fetch_v[i] } else { 0.0 };
                if (got1[i] - exp).abs() > 1e-6 {
                    return Err(format!(
                        "wave14a add_from_mapped_and_fetch_m1 flag={fetch_active} i={i} got={} exp={exp}",
                        got1[i]
                    ));
                }
            }

            d_dst.upload_async(&base_v, stream)?;
            {
                let mut dst = d_dst.as_device_ptr();
                let mut sc = h_cpu.as_device_ptr();
                let mut sf = d_fetch.as_device_ptr();
                let mut fl = h_flag.as_device_ptr();
                let mut gp = d_grps.as_device_ptr();
                let mut si = 1i32;
                let mut tf = total as i32;
                let mut p = [
                    &mut dst as *mut u64 as *mut c_void,
                    &mut sc as *mut u64 as *mut c_void,
                    &mut sf as *mut u64 as *mut c_void,
                    &mut fl as *mut u64 as *mut c_void,
                    &mut gp as *mut u64 as *mut c_void,
                    &mut si as *mut i32 as *mut c_void,
                    &mut tf as *mut i32 as *mut c_void,
                ];
                let gx = (((total / 4) + 255) / 256) as u32;
                // SAFETY: Argument types match k_add_from_mapped_and_fetch_mt ABI.
                unsafe {
                    k.add_from_mapped_and_fetch_mt
                        .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut p)?;
                }
            }
            let mut got_mt = vec![0.0f32; total];
            d_dst.download_async(&mut got_mt, stream)?;
            stream.synchronize()?;
            for i in 0..total {
                let exp = base_v[i] + cpu_v[i] + if fetch_active != 0 { fetch_v[i] } else { 0.0 };
                if (got_mt[i] - exp).abs() > 1e-6 {
                    return Err(format!(
                        "wave14a add_from_mapped_and_fetch_mt flag={fetch_active} i={i} got={} exp={exp}",
                        got_mt[i]
                    ));
                }
            }
        }
    }
    Ok(())
}
