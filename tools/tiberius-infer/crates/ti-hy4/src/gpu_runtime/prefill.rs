use std::ffi::c_void;

use ti_cpu::{HY4_D, HY4_E, HY4_TOPK};
use ti_cuda::{CublasHandle, CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_16F, CUDA_R_32F};
use ti_format::WeightFormat;
use ti_kv::{SeqKvState, KV_BLOCK_SIZE};

use crate::dfly2::{DevTensorDesc, DFLY_NUM_LAYERS, DFLY_TARGET_KV_LAYERS};
use crate::weights::weight_fmt_to_sk;

use super::{
    use_4w_f32_gemv, use_4w_sk_gemv, BatchTokenStep, HcTriple, Hy4GpuRuntime, IdxLayerHandles,
    LayerDevHandles, PreparedLinearInput, TrunkDevTensor, ATTN_SUBCHUNK, HC_PRE_SPLITS,
    MAX_LOGIT_ROWS, PREFILL_K_BLK, SPARSE_PREFILL_MIN_POS,
};

#[inline]
pub(super) fn is_soa8_eligible(format: WeightFormat, n: usize, k: usize) -> bool {
    matches!(
        format,
        WeightFormat::S3K
            | WeightFormat::S4K
            | WeightFormat::S5K
            | WeightFormat::S6K
            | WeightFormat::S8K
    ) && n > 0
        && k > 0
        && (n & 7) == 0
        && (k & 255) == 0
}

#[inline]
fn weight_n_chunk_row_bytes(format: WeightFormat, k: usize) -> Option<usize> {
    let sb_bytes = match format {
        WeightFormat::S3K => 102usize,
        WeightFormat::S4K => 134usize,
        WeightFormat::S5K => 166usize,
        WeightFormat::S6K => 198usize,
        WeightFormat::S8K => 262usize,
        WeightFormat::F32 => return Some(k * 4),
        _ => return None,
    };
    if (k & 255) == 0 {
        Some((k >> 8) * sb_bytes)
    } else {
        None
    }
}

impl Hy4GpuRuntime {
    #[inline]
    pub(super) fn mlp_g_ptr(&self) -> u64 {
        if self.d_mlp_g.bytes() <= 64 {
            self.d_qa.as_device_ptr()
        } else {
            self.d_mlp_g.as_device_ptr()
        }
    }

    #[inline]
    pub(super) fn mlp_g_bytes(&self) -> usize {
        if self.d_mlp_g.bytes() <= 64 {
            self.d_qa.bytes()
        } else {
            self.d_mlp_g.bytes()
        }
    }

    #[inline]
    pub(super) fn mlp_u_ptr(&self) -> u64 {
        if self.d_mlp_u.bytes() <= 64 {
            self.d_kv_b_f32.as_device_ptr()
        } else {
            self.d_mlp_u.as_device_ptr()
        }
    }

    #[inline]
    pub(super) fn mlp_u_bytes(&self) -> usize {
        if self.d_mlp_u.bytes() <= 64 {
            self.d_kv_b_f32.bytes()
        } else {
            self.d_mlp_u.bytes()
        }
    }

    #[inline]
    pub(super) fn mlp_h_ptr(&self) -> u64 {
        if self.d_mlp_h.bytes() <= 64 {
            self.d_ctx.as_device_ptr()
        } else {
            self.d_mlp_h.as_device_ptr()
        }
    }

    #[inline]
    pub(super) fn mlp_h_bytes(&self) -> usize {
        if self.d_mlp_h.bytes() <= 64 {
            self.d_ctx.bytes()
        } else {
            self.d_mlp_h.bytes()
        }
    }

    #[inline]
    pub(super) fn f2_ptr(&self) -> u64 {
        if self.d_f2.bytes() <= 64 {
            self.d_q_b.as_device_ptr()
        } else {
            self.d_f2.as_device_ptr()
        }
    }

    #[inline]
    pub(super) fn router_logits_ptr(&self) -> u64 {
        if self.d_router_logits.bytes() <= 64 {
            self.d_q_b.as_device_ptr()
        } else {
            self.d_router_logits.as_device_ptr()
        }
    }

    #[inline]
    pub(super) fn logits_ptr(&self) -> u64 {
        if self.d_logits.bytes() <= 64 {
            self.d_w_f16.as_device_ptr()
        } else {
            self.d_logits.as_device_ptr()
        }
    }

    #[inline]
    pub(super) fn idx_top_g_ptr_base(&self, zin_pool_base: u64) -> u64 {
        if self.alias_layout.idx_aliased_in_zin {
            zin_pool_base + self.alias_layout.idx_top_g.offset as u64
        } else {
            self.d_idx_top_g.as_device_ptr()
        }
    }

    #[inline]
    pub(super) fn idx_u_groups_ptr_base(&self, zin_pool_base: u64) -> u64 {
        if self.alias_layout.idx_aliased_in_zin {
            zin_pool_base + self.alias_layout.idx_u_groups.offset as u64
        } else {
            self.d_idx_u_groups.as_device_ptr()
        }
    }

    #[inline]
    pub(super) fn idx_u_masks_ptr_base(&self, zin_pool_base: u64) -> u64 {
        if self.alias_layout.idx_aliased_in_zin {
            zin_pool_base + self.alias_layout.idx_u_masks.offset as u64
        } else {
            self.d_idx_u_masks.as_device_ptr()
        }
    }

    #[inline]
    pub(super) fn download_logits_at_async(
        &self,
        byte_off: usize,
        dst: &mut [f32],
    ) -> Result<(), String> {
        if self.d_logits.bytes() <= 64 {
            self.d_w_f16.download_at_async(byte_off, dst, &self.stream)
        } else {
            self.d_logits.download_at_async(byte_off, dst, &self.stream)
        }
    }

    pub(super) fn f32_to_f16_range(
        &self,
        src_dptr: u64,
        dst_dptr: u64,
        n_elems: usize,
    ) -> Result<(), String> {
        let (mut ps, mut pd) = (src_dptr, dst_dptr);
        if (n_elems & 3) == 0 && (src_dptr & 15) == 0 && (dst_dptr & 7) == 0 {
            let n4 = n_elems >> 2;
            let mut n4_i = n4 as i32;
            let grid = (((n4 + 255) / 256) as u32).max(1);
            // SAFETY: src_dptr is 16-byte aligned, dst_dptr is 8-byte aligned, and both hold n4*4 elements.
            unsafe {
                let mut a: [*mut c_void; 3] = [
                    &mut ps as *mut _ as *mut c_void,
                    &mut pd as *mut _ as *mut c_void,
                    &mut n4_i as *mut _ as *mut c_void,
                ];
                return self.kernels.k_f32_to_f16_v4.launch(
                    (grid, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                );
            }
        }
        let mut tot_i = n_elems as i32;
        let grid = (((n_elems + 255) / 256) as u32).max(1);
        // SAFETY: src_dptr and dst_dptr hold at least n_elems elements within allocated device buffers.
        unsafe {
            let mut a: [*mut c_void; 3] = [
                &mut ps as *mut _ as *mut c_void,
                &mut pd as *mut _ as *mut c_void,
                &mut tot_i as *mut _ as *mut c_void,
            ];
            self.kernels
                .k_f32_to_f16
                .launch((grid, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)
        }
    }

    pub(super) fn dequant_weight_to_f16(
        &self,
        w_dptr: u64,
        format: WeightFormat,
        n: usize,
        k: usize,
    ) -> Result<(), String> {
        self.dequant_weight_to_f16_at(w_dptr, format, n, k, self.d_w_f16.as_device_ptr())
    }

    pub(super) fn dequant_weight_to_f16_at(
        &self,
        w_dptr: u64,
        format: WeightFormat,
        n: usize,
        k: usize,
        dst_dptr: u64,
    ) -> Result<(), String> {
        match format {
            WeightFormat::S3K
            | WeightFormat::S4K
            | WeightFormat::S5K
            | WeightFormat::S6K
            | WeightFormat::S8K => {
                if is_soa8_eligible(format, n, k) {
                    return self.dequant_weight_soa8_to_f16_at(w_dptr, format, n, k, dst_dptr);
                }
                let cid = weight_fmt_to_sk(format)? as i32;
                let (mut pw, mut po) = (w_dptr, dst_dptr);
                let (mut n_i, mut k_i, mut cid_i) = (n as i32, k as i32, cid);
                // SAFETY: w_dptr and dst_dptr hold n*k weight elements within allocated device buffers.
                unsafe {
                    let mut a: [*mut c_void; 5] = [
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut cid_i as *mut _ as *mut c_void,
                    ];
                    if (dst_dptr & 15) == 0 && (k & 255) == 0 {
                        let grid = (((n * (k >> 8) + 7) / 8) as u32).max(1);
                        self.kernels.k_dequant_sk_f16_v4.launch(
                            (grid, 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut a,
                        )?;
                    } else {
                        self.kernels.k_dequant_sk_f16.launch(
                            (n as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut a,
                        )?;
                    }
                }
            }
            WeightFormat::Q8Row => {
                let (mut pw, mut po) = (w_dptr, dst_dptr);
                let (mut n_i, mut k_i) = (n as i32, k as i32);
                let grid = (((n * k + 255) / 256) as u32).max(1);
                // SAFETY: w_dptr and dst_dptr hold n*k weight elements within allocated device buffers.
                unsafe {
                    let mut a: [*mut c_void; 4] = [
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_dequant_q8row_f16.launch(
                        (grid, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            WeightFormat::F32 => {
                self.f32_to_f16_range(w_dptr, dst_dptr, n * k)?;
            }
            other => return Err(format!("unsupported cuBLAS weight format {:?}", other)),
        }
        Ok(())
    }

    #[inline]
    pub(super) fn w_f16_cap_elems(&self) -> usize {
        self.max_w_f16_elems.min(self.d_w_f16.bytes() / 2)
    }

    #[inline]
    pub(super) fn can_f16_gemm_w(&self, format: WeightFormat, n: usize, k: usize) -> bool {
        let cap = self.w_f16_cap_elems();
        if n * k <= cap {
            return true;
        }
        (n & 7) == 0 && 8 * k <= cap && weight_n_chunk_row_bytes(format, k).is_some()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_f16_tn_f32_slices(
        &self,
        cb: &CublasHandle,
        w_dptr: u64,
        format: WeightFormat,
        n: usize,
        k: usize,
        slices: &[(u64, u64, usize)],
    ) -> Result<(), String> {
        let cap = self.w_f16_cap_elems();
        if n * k <= cap {
            self.dequant_weight_to_f16(w_dptr, format, n, k)?;
            for &(x_f16, y_f32, m_s) in slices {
                if m_s > 0 {
                    cb.gemm_f16_tn_f32(
                        self.d_w_f16.as_device_ptr(),
                        x_f16,
                        y_f32,
                        m_s,
                        n,
                        k,
                        &self.stream,
                    )?;
                }
            }
            return Ok(());
        }
        let row_bytes = weight_n_chunk_row_bytes(format, k).ok_or_else(|| {
            format!("weight format {:?} k={k} cannot N-split for split_w_f16", format)
        })?;
        let n_chunk = ((cap / k) & !7).max(8);
        assert!(
            (n & 7) == 0 && n_chunk * k <= cap,
            "split_w_f16 N-chunk invalid: n={n} k={k} n_chunk={n_chunk} cap={cap}"
        );
        let mut n0 = 0usize;
        while n0 < n {
            let n_sub = (n - n0).min(n_chunk);
            self.dequant_weight_to_f16(
                w_dptr + (n0 * row_bytes) as u64,
                format,
                n_sub,
                k,
            )?;
            for &(x_f16, y_f32, m_s) in slices {
                if m_s > 0 {
                    cb.gemm_strided_batched_f16_in(
                        CUBLAS_OP_T,
                        CUBLAS_OP_N,
                        n_sub,
                        m_s,
                        k,
                        1.0,
                        self.d_w_f16.as_device_ptr(),
                        k,
                        0,
                        x_f16,
                        k,
                        0,
                        0.0,
                        y_f32 + (n0 * 4) as u64,
                        CUDA_R_32F,
                        n,
                        0,
                        1,
                        &self.stream,
                    )?;
                }
            }
            n0 += n_sub;
        }
        Ok(())
    }

    pub(super) fn quantize_q8_chunk(
        &self,
        x_dptr: u64,
        k: usize,
        mc: usize,
        hi: bool,
    ) -> Result<(), String> {
        assert!(
            mc.saturating_mul(k).saturating_mul(2) <= self.d_q12.bytes(),
            "q8 quant scratch overflow: mc={mc} k={k} cap={}",
            self.d_q12.bytes()
        );
        let (mut px, mut pq12, mut pds4) = (
            x_dptr,
            self.d_q12.as_device_ptr(),
            self.d_ds4.as_device_ptr(),
        );
        let (mut k_i, mut m_i, mut hi_arg) = (k as i32, mc as i32, if hi { 1i32 } else { 0i32 });
        let grid_x = ((((k / 64) + 3) / 4) as u32).max(1);
        // SAFETY: x_dptr, d_q12, and d_ds4 cover mc rows of k elements (k divisible by 64).
        unsafe {
            let mut qp: [*mut c_void; 6] = [
                &mut px as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut hi_arg as *mut _ as *mut c_void,
            ];
            self.kernels.k_quant.launch(
                (grid_x, mc as u32, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut qp,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_gemv_q8_prepared(
        &self,
        w_dptr: u64,
        format: WeightFormat,
        n: usize,
        k: usize,
        y_dptr: u64,
        mc: usize,
        hi: bool,
    ) -> Result<(), String> {
        self.launch_gemv_q8_prepared_at(w_dptr, format, n, k, y_dptr, mc, hi, 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_gemv_q8_prepared_at(
        &self,
        w_dptr: u64,
        format: WeightFormat,
        n: usize,
        k: usize,
        y_dptr: u64,
        mc: usize,
        hi: bool,
        row_off: usize,
    ) -> Result<(), String> {
        if is_soa8_eligible(format, n, k) && mc >= 1 && mc <= 8 {
            return self.launch_gemv_soa8_prepared_at(
                w_dptr, format, n, k, y_dptr, mc, hi, row_off,
            );
        }
        let q12_byte_off = (row_off * k * 2) as u64;
        let ds4_byte_off = (row_off * (k / 64) * 16) as u64;
        let (mut pw, mut pq12, mut pds4, mut py) = (
            w_dptr,
            self.d_q12.as_device_ptr() + q12_byte_off,
            self.d_ds4.as_device_ptr() + ds4_byte_off,
            y_dptr,
        );
        let (mut n_i, mut k_i, mut m_i, mut hi_arg) = (
            n as i32,
            k as i32,
            mc as i32,
            if hi { 1i32 } else { 0i32 },
        );
        if format == WeightFormat::Q8Row {
            // SAFETY: weight, packed Q8 scratch, and y_dptr cover mc x n output for Q8Row GEMV.
            unsafe {
                let mut gp: [*mut c_void; 8] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut pq12 as *mut _ as *mut c_void,
                    &mut pds4 as *mut _ as *mut c_void,
                    &mut py as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut hi_arg as *mut _ as *mut c_void,
                ];
                self.kernels.k_q8row.launch(
                    (((n + 3) / 4) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut gp,
                )?;
            }
        } else {
            let use_4w = use_4w_sk_gemv(n, k);
            let (func, grid_x) = if use_4w {
                if mc >= 2 && n >= 2048 && (n & 3) == 0 {
                    let f = match format {
                        WeightFormat::S3K => &self.kernels.k_s3k_4w_r4,
                        WeightFormat::S4K => &self.kernels.k_s4k_4w_r4,
                        WeightFormat::S5K => &self.kernels.k_s5k_4w_r4,
                        WeightFormat::S6K => &self.kernels.k_s6k_4w_r4,
                        WeightFormat::S8K => &self.kernels.k_s8k_4w_r4,
                        other => return Err(format!("unsupported GPU linear format {:?}", other)),
                    };
                    (f, (n / 4) as u32)
                } else if mc >= 2 && n >= 512 && (n & 1) == 0 {
                    let f = match format {
                        WeightFormat::S3K => &self.kernels.k_s3k_4w_r2,
                        WeightFormat::S4K => &self.kernels.k_s4k_4w_r2,
                        WeightFormat::S5K => &self.kernels.k_s5k_4w_r2,
                        WeightFormat::S6K => &self.kernels.k_s6k_4w_r2,
                        WeightFormat::S8K => &self.kernels.k_s8k_4w_r2,
                        other => return Err(format!("unsupported GPU linear format {:?}", other)),
                    };
                    (f, (n / 2) as u32)
                } else {
                    let f = match format {
                        WeightFormat::S3K => &self.kernels.k_s3k_4w,
                        WeightFormat::S4K => &self.kernels.k_s4k_4w,
                        WeightFormat::S5K => &self.kernels.k_s5k_4w,
                        WeightFormat::S6K => &self.kernels.k_s6k_4w,
                        WeightFormat::S8K => &self.kernels.k_s8k_4w,
                        other => return Err(format!("unsupported GPU linear format {:?}", other)),
                    };
                    (f, n as u32)
                }
            } else if mc >= 2 && n >= 8192 && (n & 15) == 0 {
                let f = match format {
                    WeightFormat::S3K => &self.kernels.k_s3k_r4,
                    WeightFormat::S4K => &self.kernels.k_s4k_r4,
                    WeightFormat::S5K => &self.kernels.k_s5k_r4,
                    WeightFormat::S6K => &self.kernels.k_s6k_r4,
                    WeightFormat::S8K => &self.kernels.k_s8k_r4,
                    other => return Err(format!("unsupported GPU linear format {:?}", other)),
                };
                (f, (n / 16) as u32)
            } else if ((mc >= 2 && n >= 1024) || n >= 65536) && (n & 7) == 0 {
                let f = match format {
                    WeightFormat::S3K => &self.kernels.k_s3k_r2,
                    WeightFormat::S4K => &self.kernels.k_s4k_r2,
                    WeightFormat::S5K => &self.kernels.k_s5k_r2,
                    WeightFormat::S6K => &self.kernels.k_s6k_r2,
                    WeightFormat::S8K => &self.kernels.k_s8k_r2,
                    other => return Err(format!("unsupported GPU linear format {:?}", other)),
                };
                (f, (n / 8) as u32)
            } else {
                let f = match format {
                    WeightFormat::S3K => &self.kernels.k_s3k,
                    WeightFormat::S4K => &self.kernels.k_s4k,
                    WeightFormat::S5K => &self.kernels.k_s5k,
                    WeightFormat::S6K => &self.kernels.k_s6k,
                    WeightFormat::S8K => &self.kernels.k_s8k,
                    other => return Err(format!("unsupported GPU linear format {:?}", other)),
                };
                (f, ((n + 3) / 4) as u32)
            };
            // SAFETY: weight, packed Q8 scratch, and y_dptr cover mc x n output for S_K GEMV.
            unsafe {
                let mut gp: [*mut c_void; 8] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut pq12 as *mut _ as *mut c_void,
                    &mut pds4 as *mut _ as *mut c_void,
                    &mut py as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut hi_arg as *mut _ as *mut c_void,
                ];
                func.launch(
                    (grid_x, 1, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut gp,
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn prepare_linear_input(
        &self,
        x_dptr: u64,
        m: usize,
        k: usize,
        hi: bool,
    ) -> Result<PreparedLinearInput, String> {
        if m >= 16 && self.cublas.is_some() {
            self.f32_to_f16_range(x_dptr, self.d_x_f16.as_device_ptr(), m * k)?;
            return Ok(PreparedLinearInput::CublasF16);
        }
        if m <= 8 {
            self.quantize_q8_chunk(x_dptr, k, m, hi)?;
            return Ok(PreparedLinearInput::Q8G64);
        }
        Ok(PreparedLinearInput::Raw)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn linear_prepared_raw(
        &self,
        prep: PreparedLinearInput,
        w_dptr: u64,
        format: WeightFormat,
        n: usize,
        k: usize,
        x_dptr: u64,
        y_dptr: u64,
        m: usize,
        hi: bool,
    ) -> Result<(), String> {
        if prep == PreparedLinearInput::CublasF16
            && m >= 16
            && self.can_f16_gemm_w(format, n, k)
            && y_dptr != self.d_w_f16.as_device_ptr()
        {
            if let Some(ref cb) = self.cublas {
                return self.gemm_f16_tn_f32_slices(
                    cb,
                    w_dptr,
                    format,
                    n,
                    k,
                    &[(self.d_x_f16.as_device_ptr(), y_dptr, m)],
                );
            }
        }
        if prep == PreparedLinearInput::Q8G64 && m <= 8 && format != WeightFormat::F32 {
            return self.launch_gemv_q8_prepared(w_dptr, format, n, k, y_dptr, m, hi);
        }
        self.quantize_and_linear_raw(w_dptr, format, n, k, x_dptr, y_dptr, m, hi)
    }

    #[inline]
    pub(super) fn trunk_linear_prepared_t(
        &self,
        prep: PreparedLinearInput,
        t: &TrunkDevTensor,
        x_dptr: u64,
        y_dptr: u64,
        m: usize,
        hi: bool,
    ) -> Result<(), String> {
        self.linear_prepared_raw(prep, t.dev_ptr, t.format, t.n, t.k, x_dptr, y_dptr, m, hi)
    }

    #[inline]
    pub(super) fn desc_linear_prepared_t(
        &self,
        prep: PreparedLinearInput,
        t: &DevTensorDesc,
        x_dptr: u64,
        y_dptr: u64,
        m: usize,
        hi: bool,
    ) -> Result<(), String> {
        self.linear_prepared_raw(prep, t.dev_ptr, t.format, t.n, t.k, x_dptr, y_dptr, m, hi)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn quantize_and_linear_raw(
        &self,
        w_dptr: u64,
        format: WeightFormat,
        n: usize,
        k: usize,
        x_dptr: u64,
        y_dptr: u64,
        m: usize,
        hi: bool,
    ) -> Result<(), String> {
        if m >= 16 && self.can_f16_gemm_w(format, n, k) && y_dptr != self.d_w_f16.as_device_ptr() {
            if let Some(ref cb) = self.cublas {
                self.f32_to_f16_range(x_dptr, self.d_x_f16.as_device_ptr(), m * k)?;
                return self.gemm_f16_tn_f32_slices(
                    cb,
                    w_dptr,
                    format,
                    n,
                    k,
                    &[(self.d_x_f16.as_device_ptr(), y_dptr, m)],
                );
            }
        }

        if format == WeightFormat::F32 {
            let use_4w = use_4w_f32_gemv(n, k);
            let mut m0 = 0usize;
            while m0 < m {
                let mc = (m - m0).min(8);
                let (f32_fn, grid_x) = if use_4w && mc >= 2 && n >= 256 && (n & 1) == 0 {
                    (&self.kernels.k_f32_row_4w_r2, (n / 2) as u32)
                } else if use_4w {
                    (&self.kernels.k_f32_row_4w, n as u32)
                } else {
                    (&self.kernels.k_f32_row, ((n + 3) / 4) as u32)
                };
                let xp = x_dptr + (m0 * k * 4) as u64;
                let yp = y_dptr + (m0 * n * 4) as u64;
                let (mut pw, mut px, mut py) = (w_dptr, xp, yp);
                let (mut n_i, mut k_i, mut m_i) = (n as i32, k as i32, mc as i32);
                // SAFETY: w_dptr, xp, and yp cover mc rows for F32 GEMV within allocated device memory.
                unsafe {
                    let mut gp: [*mut c_void; 6] = [
                        &mut pw as *mut _ as *mut c_void,
                        &mut px as *mut _ as *mut c_void,
                        &mut py as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                    ];
                    f32_fn.launch(
                        (grid_x, 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut gp,
                    )?;
                }
                m0 += mc;
            }
            return Ok(());
        }

        let mut m0 = 0usize;
        while m0 < m {
            let mc = (m - m0).min(8);
            let xp = x_dptr + (m0 * k * 4) as u64;
            let yp = y_dptr + (m0 * n * 4) as u64;
            self.quantize_q8_chunk(xp, k, mc, hi)?;
            self.launch_gemv_q8_prepared(w_dptr, format, n, k, yp, mc, hi)?;
            m0 += mc;
        }
        Ok(())
    }

    #[inline]
    pub(super) fn trunk_linear_t(
        &self,
        t: &TrunkDevTensor,
        x_dptr: u64,
        y_dptr: u64,
        m: usize,
        hi: bool,
    ) -> Result<(), String> {
        self.quantize_and_linear_raw(t.dev_ptr, t.format, t.n, t.k, x_dptr, y_dptr, m, hi)
    }

    #[inline]
    pub(super) fn desc_linear_t(
        &self,
        t: &DevTensorDesc,
        x_dptr: u64,
        y_dptr: u64,
        m: usize,
        hi: bool,
    ) -> Result<(), String> {
        self.quantize_and_linear_raw(t.dev_ptr, t.format, t.n, t.k, x_dptr, y_dptr, m, hi)
    }

    pub(super) fn launch_hc_pre_t(
        &self,
        hc: &HcTriple,
        x_dptr: u64,
        nout: usize,
        m: usize,
    ) -> Result<(), String> {
        self.launch_hc_pre_slice(hc, x_dptr, nout, 0, m)
    }

    pub(super) fn launch_hc_pre_slice(
        &self,
        hc: &HcTriple,
        x_base_dptr: u64,
        nout: usize,
        sub0: usize,
        sub_m: usize,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let px_off = (sub0 * cfg.hc_mult * cfg.hidden * 4) as u64;
        let (mut px, mut pfn, mut psc, mut pbs, mut pnw) = (
            x_base_dptr + px_off,
            hc.fn_ptr,
            hc.scale_ptr,
            hc.base_ptr,
            hc.norm_ptr,
        );
        let (mut pcur, mut ppost) = (
            self.d_cur.as_device_ptr() + (sub0 * cfg.hidden * 4) as u64,
            self.d_post.as_device_ptr() + (sub0 * cfg.hc_mult * 4) as u64,
        );
        let (mut hid_i, mut nout_i) = (cfg.hidden as i32, nout as i32);
        let (mut re, mut he, mut hm) = (cfg.rms_eps, cfg.hc_eps, cfg.hc_mag);
        if sub_m <= MAX_LOGIT_ROWS && cfg.hidden == 3072 && (nout == 4 || nout == 8) {
            let (want_splits, cap_m) = if sub_m <= 8 {
                (24usize, 8usize)
            } else {
                (HC_PRE_SPLITS, MAX_LOGIT_ROWS)
            };
            let max_splits = self.d_hc_partials.bytes() / (cap_m * 9 * 4);
            let splits = want_splits.min(max_splits).max(1);
            let mut ppart = self.d_hc_partials.as_device_ptr();
            let mut splits_i = splits as i32;
            // SAFETY: HC weight pointers, d_hc_partials, and sub0..sub0+sub_m slices stay within allocated device buffers.
            unsafe {
                let mut a_dot: [*mut c_void; 6] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pfn as *mut _ as *mut c_void,
                    &mut ppart as *mut _ as *mut c_void,
                    &mut hid_i as *mut _ as *mut c_void,
                    &mut nout_i as *mut _ as *mut c_void,
                    &mut splits_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_hc_pre_dot_split.launch(
                    (splits as u32, sub_m as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a_dot,
                )?;
                let mut a_fin: [*mut c_void; 13] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut ppart as *mut _ as *mut c_void,
                    &mut psc as *mut _ as *mut c_void,
                    &mut pbs as *mut _ as *mut c_void,
                    &mut pnw as *mut _ as *mut c_void,
                    &mut pcur as *mut _ as *mut c_void,
                    &mut ppost as *mut _ as *mut c_void,
                    &mut hid_i as *mut _ as *mut c_void,
                    &mut nout_i as *mut _ as *mut c_void,
                    &mut splits_i as *mut _ as *mut c_void,
                    &mut re as *mut _ as *mut c_void,
                    &mut he as *mut _ as *mut c_void,
                    &mut hm as *mut _ as *mut c_void,
                ];
                self.kernels.k_hc_pre_finish.launch(
                    (sub_m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a_fin,
                )?;
            }
            return Ok(());
        }
        // SAFETY: HC weight pointers and sub0..sub0+sub_m slices stay within allocated device buffers.
        unsafe {
            let mut args: [*mut c_void; 12] = [
                &mut px as *mut _ as *mut c_void,
                &mut pfn as *mut _ as *mut c_void,
                &mut psc as *mut _ as *mut c_void,
                &mut pbs as *mut _ as *mut c_void,
                &mut pnw as *mut _ as *mut c_void,
                &mut pcur as *mut _ as *mut c_void,
                &mut ppost as *mut _ as *mut c_void,
                &mut hid_i as *mut _ as *mut c_void,
                &mut nout_i as *mut _ as *mut c_void,
                &mut re as *mut _ as *mut c_void,
                &mut he as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.kernels.k_hc_pre.launch(
                (sub_m as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut args,
            )?;
        }
        Ok(())
    }

    pub(super) fn launch_hc_post_slice(
        &self,
        a_dptr: u64,
        b_dptr_opt: u64,
        norm_ptr: u64,
        sub0: usize,
        sub_m: usize,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let (mut pa, mut pb, mut pnw, mut px, mut ppost) = (
            a_dptr,
            b_dptr_opt,
            norm_ptr,
            self.d_x.as_device_ptr() + (sub0 * cfg.hc_mult * cfg.hidden * 4) as u64,
            self.d_post.as_device_ptr() + (sub0 * cfg.hc_mult * 4) as u64,
        );
        let (mut hid_i, mut re) = (cfg.hidden as i32, cfg.rms_eps);
        // SAFETY: HC post-residual pointers and sub_m slices stay within allocated device buffers.
        unsafe {
            let mut args: [*mut c_void; 7] = [
                &mut pa as *mut _ as *mut c_void,
                &mut pb as *mut _ as *mut c_void,
                &mut pnw as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut ppost as *mut _ as *mut c_void,
                &mut hid_i as *mut _ as *mut c_void,
                &mut re as *mut _ as *mut c_void,
            ];
            self.kernels.k_hc_post.launch(
                (sub_m as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut args,
            )?;
        }
        Ok(())
    }

    pub(super) fn launch_embed(&self, m: usize) -> Result<(), String> {
        let cfg = self.cfg();
        let (mut pw, mut pid, mut px) = (
            self.head.embed_ptr,
            self.d_ids.as_device_ptr(),
            self.d_x.as_device_ptr(),
        );
        let (mut m_i, mut hid_i) = (m as i32, cfg.hidden as i32);
        // SAFETY: embed_ptr, d_ids, and d_x hold m tokens within pre-allocated buffers.
        unsafe {
            let mut args: [*mut c_void; 5] = [
                &mut pw as *mut _ as *mut c_void,
                &mut pid as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut hid_i as *mut _ as *mut c_void,
            ];
            self.kernels
                .k_embed
                .launch((m as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut args)
        }
    }

    pub(super) fn launch_engram_gpu(&self, il: usize, m: usize, hi: bool) -> Result<(), String> {
        self.launch_engram_gpu_slice(il, 0, m, hi)
    }

    pub(super) fn launch_engram_gpu_slice(
        &self,
        il: usize,
        sub0: usize,
        sub_m: usize,
        hi: bool,
    ) -> Result<(), String> {
        let eh = self.engram_handles[il]
            .as_ref()
            .ok_or_else(|| format!("missing engram handles for layer {il}"))?;
        let ec = &eh.consts;
        let cfg = self.cfg();
        let (mut pr, mut pl, mut pv, mut pe) = (
            self.d_eng_raw.as_device_ptr(),
            ec.d_lnw.as_device_ptr(),
            self.d_eng_valid.as_device_ptr(),
            self.d_eng_er.as_device_ptr(),
        );
        let mut m_i = sub_m as i32;
        // SAFETY: engram raw/valid/norm/er buffers hold at least sub_m tokens within ATTN_SUBCHUNK.
        unsafe {
            let mut a: [*mut c_void; 5] = [
                &mut pr as *mut _ as *mut c_void,
                &mut pl as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void,
                &mut pe as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_engram_rows.launch(
                (sub_m as u32, 1, 1),
                (512, 1, 1),
                0,
                &self.stream,
                &mut a,
            )?;
        }
        let prep_eng = self.prepare_linear_input(
            self.d_eng_er.as_device_ptr(),
            sub_m,
            eh.value_proj.k,
            hi,
        )?;
        for j in 0..4 {
            self.trunk_linear_prepared_t(
                prep_eng,
                &eh.key_projs[j],
                self.d_eng_er.as_device_ptr(),
                self.d_qa.as_device_ptr() + (j * sub_m * cfg.hidden * 4) as u64,
                sub_m,
                hi,
            )?;
        }
        self.trunk_linear_prepared_t(
            prep_eng,
            &eh.value_proj,
            self.d_eng_er.as_device_ptr(),
            self.d_qa.as_device_ptr() + (4 * sub_m * cfg.hidden * 4) as u64,
            sub_m,
            hi,
        )?;
        let (mut px, mut pkv, mut pkvb, mut peg, mut ppg, mut phcs) = (
            self.d_x.as_device_ptr() + (sub0 * cfg.hc_mult * cfg.hidden * 4) as u64,
            self.d_qa.as_device_ptr(),
            ec.d_kvb.as_device_ptr(),
            ec.d_egate.as_device_ptr(),
            ec.d_pre_gamma.as_device_ptr(),
            ec.d_hcs.as_device_ptr(),
        );
        let mut hid_i = cfg.hidden as i32;
        // SAFETY: d_x slice and engram KV/gate constants stay within allocated device buffers.
        unsafe {
            let mut a: [*mut c_void; 9] = [
                &mut px as *mut _ as *mut c_void,
                &mut pkv as *mut _ as *mut c_void,
                &mut pkvb as *mut _ as *mut c_void,
                &mut peg as *mut _ as *mut c_void,
                &mut ppg as *mut _ as *mut c_void,
                &mut phcs as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut hid_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_engram_apply.launch(
                (sub_m as u32, 4, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_layer_part_a(
        &self,
        il: usize,
        m: usize,
        max_blocks: usize,
        hi: bool,
        fp16_i: i32,
        kv_q8_i: i32,
        contig_prefill: Option<(i32, i32)>,
        sparse_decode: bool,
    ) -> Result<(), String> {
        self.launch_layer_part_a_slice(
            il,
            0,
            m,
            m,
            max_blocks,
            hi,
            fp16_i,
            kv_q8_i,
            contig_prefill,
            sparse_decode,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_layer_part_a_slice(
        &self,
        il: usize,
        sub0: usize,
        sub_m: usize,
        total_m: usize,
        max_blocks: usize,
        hi: bool,
        fp16_i: i32,
        kv_q8_i: i32,
        sub_contig_prefill: Option<(i32, i32)>,
        sparse_decode: bool,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let l = &self.layers[il];
        let idx_pool_base = if total_m > ATTN_SUBCHUNK {
            self.d_z_out.as_device_ptr()
        } else {
            self.d_z_in.as_device_ptr()
        };
        let x_cur = self.d_cur.as_device_ptr() + (sub0 * cfg.hidden * 4) as u64;
        let pos_ptr = self.d_pos.as_device_ptr() + (sub0 * 4) as u64;
        let phys_dsa_ptr = self.d_phys_dsa.as_device_ptr() + (sub0 * 4) as u64;
        let phys_swa_ptr = self.d_phys_swa.as_device_ptr() + (sub0 * 4) as u64;
        let swa_rings_ptr = self.d_swa_rings.as_device_ptr() + (sub0 * 4) as u64;
        let seq_lens_ptr = self.d_seq_lens.as_device_ptr() + (sub0 * 4) as u64;

        let need_sparse_idx = !l.is_swa
            && l.idx.is_some()
            && match sub_contig_prefill {
                Some((p0, _)) => p0 + sub_m as i32 > SPARSE_PREFILL_MIN_POS,
                None => sparse_decode,
            };
        let fused_attn_hc = sub_m <= 8
            && cfg.hidden == 3072
            && l.q_a.k == 3072
            && sub_m * 3072 * 2 <= self.d_q12.bytes();
        let prep_cur = if fused_attn_hc {
            let need_cur = l.q_a.format == WeightFormat::F32
                || l.linear_gate.format == WeightFormat::F32
                || l.kv_a.format == WeightFormat::F32
                || l.idx.is_some_and(|idx| {
                    idx.tk_proj.format == WeightFormat::F32
                        || (need_sparse_idx && idx.hw_proj.format == WeightFormat::F32)
                });
            self.launch_hc_pre_q8_slice(
                &l.attn_hc,
                self.d_x.as_device_ptr(),
                8,
                sub0,
                sub_m,
                if need_cur { x_cur } else { 0u64 },
                hi,
            )?;
            PreparedLinearInput::Q8G64
        } else {
            self.launch_hc_pre_slice(&l.attn_hc, self.d_x.as_device_ptr(), 8, sub0, sub_m)?;
            self.prepare_linear_input(x_cur, sub_m, l.q_a.k, hi)?
        };
        let use_fused_qkvg = prep_cur == PreparedLinearInput::Q8G64
            && sub_m >= 1
            && sub_m <= 8
            && l.q_a.k == l.kv_a.k
            && l.q_a.k == l.linear_gate.k
            && ((l.q_a.k >> 8) & 3) == 0
            && l.q_a.n <= 3072
            && l.kv_a.n <= 3072
            && (l.linear_gate.n & 15) == 0
            && is_soa8_eligible(l.q_a.format, l.q_a.n, l.q_a.k)
            && is_soa8_eligible(l.kv_a.format, l.kv_a.n, l.kv_a.k)
            && is_soa8_eligible(l.linear_gate.format, l.linear_gate.n, l.linear_gate.k);
        if use_fused_qkvg {
            self.launch_attn_qkvg_soa8(
                l.q_a.dev_ptr,
                self.d_q_a.as_device_ptr(),
                l.q_a.n,
                l.q_a.format,
                l.kv_a.dev_ptr,
                self.d_kv_a.as_device_ptr(),
                l.kv_a.n,
                l.kv_a.format,
                l.linear_gate.dev_ptr,
                self.d_gate.as_device_ptr(),
                l.linear_gate.n,
                l.linear_gate.format,
                l.q_a.k,
                sub_m,
                hi,
            )?;
        } else {
            self.trunk_linear_prepared_t(
                prep_cur,
                &l.q_a,
                x_cur,
                self.d_q_a.as_device_ptr(),
                sub_m,
                hi,
            )?;
            self.trunk_linear_prepared_t(
                prep_cur,
                &l.linear_gate,
                x_cur,
                self.d_gate.as_device_ptr(),
                sub_m,
                false,
            )?;
            self.trunk_linear_prepared_t(
                prep_cur,
                &l.kv_a,
                x_cur,
                self.d_kv_a.as_device_ptr(),
                sub_m,
                hi,
            )?;
        }
        if let Some(idx) = l.idx.filter(|_| !l.is_swa) {
            let ik_f_ptr = self.d_qa.as_device_ptr();
            self.trunk_linear_prepared_t(prep_cur, &idx.tk_proj, x_cur, ik_f_ptr, sub_m, hi)?;
            if let Some((p0, _)) = sub_contig_prefill.filter(|_| sub_m >= 4) {
                self.write_idx_kpool_contig(
                    &idx,
                    ik_f_ptr,
                    sub0,
                    sub_m,
                    p0,
                    l.theta,
                    cfg.rms_eps,
                )?;
            } else {
                self.launch_idx_ivg_write(
                    &idx,
                    ik_f_ptr,
                    pos_ptr,
                    swa_rings_ptr,
                    sub_m,
                    cfg.rms_eps,
                )?;
                self.launch_idx_pool_from_tail(
                    &idx,
                    pos_ptr,
                    swa_rings_ptr,
                    phys_dsa_ptr,
                    sub_m,
                    l.theta,
                    cfg.rms_eps,
                )?;
            }
            if need_sparse_idx {
                self.trunk_linear_prepared_t(
                    prep_cur,
                    &idx.hw_proj,
                    x_cur,
                    self.d_o_proj.as_device_ptr(),
                    sub_m,
                    hi,
                )?;
            }
        }
        let q8_qb_fast = sub_m <= 8
            && l.q_b.format != WeightFormat::F32
            && (cfg.q_lora & 63) == 0
            && l.q_b.k == cfg.q_lora
            && sub_m * cfg.q_lora * 2 <= self.d_q12.bytes();
        if q8_qb_fast {
            let need_qr = need_sparse_idx
                && l.idx
                    .is_some_and(|idx| idx.q_proj.format == WeightFormat::F32 || idx.q_proj.k != cfg.q_lora);
            self.launch_rmsnorm_q8(
                self.d_q_a.as_device_ptr(),
                l.q_a_norm_ptr,
                if need_qr {
                    self.d_qr.as_device_ptr()
                } else {
                    0u64
                },
                cfg.q_lora,
                sub_m,
                cfg.rms_eps,
                fp16_i,
                hi,
            )?;
            self.launch_gemv_q8_prepared(
                l.q_b.dev_ptr,
                l.q_b.format,
                l.q_b.n,
                l.q_b.k,
                self.d_q_b.as_device_ptr(),
                sub_m,
                hi,
            )?;
        } else {
            {
                let (mut px, mut pw, mut py) = (
                    self.d_q_a.as_device_ptr(),
                    l.q_a_norm_ptr,
                    self.d_qr.as_device_ptr(),
                );
                let (mut d_i, mut m_i, mut eps, mut fr) =
                    (cfg.q_lora as i32, sub_m as i32, cfg.rms_eps, fp16_i);
                // SAFETY: d_q_a, q_a_norm_ptr, and d_qr hold sub_m rows of q_lora elements.
                unsafe {
                    let mut a: [*mut c_void; 7] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut py as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_rmsnorm.launch(
                        (sub_m as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            self.trunk_linear_t(
                &l.q_b,
                self.d_qr.as_device_ptr(),
                self.d_q_b.as_device_ptr(),
                sub_m,
                hi,
            )?;
        }
        if let Some(idx) = l.idx.filter(|_| !l.is_swa && need_sparse_idx) {
            if q8_qb_fast && idx.q_proj.format != WeightFormat::F32 && idx.q_proj.k == cfg.q_lora {
                self.launch_gemv_q8_prepared(
                    idx.q_proj.dev_ptr,
                    idx.q_proj.format,
                    idx.q_proj.n,
                    idx.q_proj.k,
                    self.d_ctx.as_device_ptr(),
                    sub_m,
                    hi,
                )?;
            } else {
                self.trunk_linear_t(
                    &idx.q_proj,
                    self.d_qr.as_device_ptr(),
                    self.d_ctx.as_device_ptr(),
                    sub_m,
                    hi,
                )?;
            }
            self.launch_idx_q_rope_f16(
                self.d_ctx.as_device_ptr(),
                self.d_x_f16.as_device_ptr(),
                pos_ptr,
                cfg.n_idx_head,
                sub_m,
                l.theta,
            )?;
            let bt_ptr = if sub_contig_prefill.is_some() {
                self.d_block_tables.as_device_ptr()
            } else {
                self.d_block_tables.as_device_ptr() + (sub0 * max_blocks * 4) as u64
            };
            let bt_stride = if sub_contig_prefill.is_some() {
                0usize
            } else {
                max_blocks
            };
            let n_top = cfg.index_topk / cfg.kpool - 1;
            let scores_max_g = match sub_contig_prefill {
                Some((p0, _)) => (((p0 + sub_m as i32 - 1).max(0) as usize) / cfg.kpool + 1)
                    .min(self.idx_max_g)
                    .max(1),
                None => self.idx_max_g.max(1),
            };
            let max_s_m = (self.d_qa.bytes() / (scores_max_g * 4))
                .min(sub_m)
                .max(1);
            let grid_y = if sub_m <= 16 {
                ((scores_max_g + 31) / 32).min(136).max(1)
            } else {
                ((scores_max_g + 31) / 32).min(16).max(1)
            };
            let mut s0 = 0usize;
            while s0 < sub_m {
                let sm = (sub_m - s0).min(max_s_m);
                self.launch_idx_score_and_topk(
                    &idx,
                    self.d_x_f16.as_device_ptr() + (s0 * cfg.n_idx_head * cfg.idx_dim * 2) as u64,
                    self.d_o_proj.as_device_ptr() + (s0 * cfg.n_idx_head * 4) as u64,
                    bt_ptr + (s0 * bt_stride * 4) as u64,
                    pos_ptr + (s0 * 4) as u64,
                    self.d_qa.as_device_ptr(),
                    self.idx_top_g_ptr_base(idx_pool_base) + (s0 * n_top * 4) as u64,
                    max_blocks,
                    bt_stride,
                    scores_max_g,
                    sm,
                    grid_y,
                )?;
                s0 += sm;
            }
            if self.dfly.is_some() {
                if let Some(dfly_d) = DFLY_TARGET_KV_LAYERS.iter().position(|&x| x == il) {
                    let top_g_base = self.idx_top_g_ptr_base(idx_pool_base);
                    if sub_contig_prefill.is_none() && total_m <= MAX_LOGIT_ROWS {
                        let dst_off = (dfly_d * MAX_LOGIT_ROWS * self.dfly_top_g_stride
                            + sub0 * self.dfly_top_g_stride)
                            * 4;
                        self.d_dfly_top_g_step.copy_from_dev_async(
                            dst_off,
                            top_g_base,
                            sub_m * n_top * 4,
                            &self.stream,
                        )?;
                    } else if let Some((_, swa_ring)) = sub_contig_prefill {
                        let ring = swa_ring as usize;
                        if sub0 + sub_m == total_m
                            && swa_ring >= 0
                            && ring < self.dfly_top_g_pos.len()
                        {
                            let dst_off =
                                (ring * DFLY_NUM_LAYERS + dfly_d) * self.dfly_top_g_stride * 4;
                            let src_ptr = top_g_base + ((sub_m - 1) * n_top * 4) as u64;
                            self.d_dfly_top_g.copy_from_dev_async(
                                dst_off,
                                src_ptr,
                                n_top * 4,
                                &self.stream,
                            )?;
                        }
                    }
                }
            }
        }

        let swa_wrap_conflict = l.is_swa
            && sub_m > 1
            && sub_contig_prefill.is_some_and(|(p0, _)| p0 + sub_m as i32 > cfg.window as i32);
        let use_fused_sk = total_m <= 8 && !swa_wrap_conflict;
        let stage_swa = l.is_swa
            && sub_contig_prefill.is_some_and(|(p0, _)| p0 + sub_m as i32 > cfg.window as i32)
            && !use_fused_sk
            && self.cublas.is_some();
        let kvb_repacked = l.kv_b_code != 0
            && self.cublas.is_some()
            && l.kv_b.k == 512
            && (l.kv_b.n % 448) == 0
            && is_soa8_eligible(l.kv_b.format, l.kv_b.n, l.kv_b.k);

        {
            let (mut pkva, mut pnw, mut pc, mut psl, mut ppos) = (
                self.d_kv_a.as_device_ptr(),
                l.kv_a_norm_ptr,
                if stage_swa {
                    self.d_swa_stage.as_device_ptr()
                } else {
                    l.kv_cache_ptr
                },
                if stage_swa {
                    self.d_swa_stage_slots.as_device_ptr()
                } else if l.is_swa {
                    phys_swa_ptr
                } else {
                    phys_dsa_ptr
                },
                pos_ptr,
            );
            let (mut m_i, mut th, mut eps) = (sub_m as i32, l.theta, cfg.rms_eps);
            // SAFETY: KV write pointers and slot indices are bounded by reserved KV pool slots or stage buffer.
            unsafe {
                let mut a: [*mut c_void; 8] = [
                    &mut pkva as *mut _ as *mut c_void,
                    &mut pnw as *mut _ as *mut c_void,
                    &mut pc as *mut _ as *mut c_void,
                    &mut psl as *mut _ as *mut c_void,
                    &mut ppos as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut th as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                let f = if kv_q8_i != 0 {
                    &self.kernels.k_kv_write_q8
                } else {
                    &self.kernels.k_kv_write_f16
                };
                f.launch((sub_m as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)?;
            }
        }

        let mut o_proj_q8_ready = false;
        if use_fused_sk {
            if kvb_repacked {
                self.launch_mla_prep_q_sk_v2(
                    self.d_q_b.as_device_ptr(),
                    l.kv_b.dev_ptr,
                    pos_ptr,
                    self.d_qa.as_device_ptr(),
                    sub_m,
                    l.nh,
                    l.theta,
                    fp16_i,
                    l.kv_b_code,
                )?;
            } else {
                let (mut pqb, mut pkvb, mut ppos, mut pqa) = (
                    self.d_q_b.as_device_ptr(),
                    l.kv_b.dev_ptr,
                    pos_ptr,
                    self.d_qa.as_device_ptr(),
                );
                let (mut m_i, mut nh_i, mut th, mut fr, mut cid) =
                    (sub_m as i32, l.nh as i32, l.theta, fp16_i, l.kv_b_code);
                // SAFETY: d_q_b, kv_b, pos_ptr, and d_qa hold sub_m x l.nh MLA query buffers.
                unsafe {
                    let mut a: [*mut c_void; 9] = [
                        &mut pqb as *mut _ as *mut c_void,
                        &mut pkvb as *mut _ as *mut c_void,
                        &mut ppos as *mut _ as *mut c_void,
                        &mut pqa as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut th as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                        &mut cid as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_mla_prep_q_sk.launch(
                        (l.nh as u32, 8, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }

            if l.nh >= 16 && (l.nh & 15) == 0 && (kv_q8_i != 0 || fp16_i != 0) {
                let want_splits = if !l.is_swa { 8usize } else { 4usize };
                let bt_ptr = if l.is_swa {
                    swa_rings_ptr
                } else {
                    self.d_block_tables.as_device_ptr() + (sub0 * max_blocks * 4) as u64
                };
                if !l.is_swa && need_sparse_idx && l.idx.is_some() {
                    self.launch_mla_paged_attn_sparse_tc(
                        self.d_qa.as_device_ptr(),
                        l.kv_cache_ptr,
                        l.sinks_ptr,
                        self.d_ctx.as_device_ptr(),
                        bt_ptr,
                        seq_lens_ptr,
                        self.idx_top_g_ptr_base(idx_pool_base),
                        max_blocks,
                        kv_q8_i,
                        fp16_i,
                        l.nh,
                        sub_m,
                        want_splits,
                    )?;
                } else {
                    self.launch_mla_paged_attn_tc(
                        self.d_qa.as_device_ptr(),
                        l.kv_cache_ptr,
                        l.sinks_ptr,
                        self.d_ctx.as_device_ptr(),
                        bt_ptr,
                        seq_lens_ptr,
                        if l.is_swa { 1 } else { max_blocks },
                        l.is_swa,
                        cfg.window,
                        kv_q8_i,
                        fp16_i,
                        l.nh,
                        sub_m,
                        want_splits,
                    )?;
                }
            } else {
                let (mut pqa, mut pc, mut ps, mut pctx, mut pbt, mut psl) = (
                    self.d_qa.as_device_ptr(),
                    l.kv_cache_ptr,
                    l.sinks_ptr,
                    self.d_ctx.as_device_ptr(),
                    if l.is_swa {
                        swa_rings_ptr
                    } else {
                        self.d_block_tables.as_device_ptr()
                    },
                    seq_lens_ptr,
                );
                let (mut mb_i, mut bs_i, mut swa_i, mut win_i, mut kq8_i, mut fr, mut nh_i, mut m_i) = (
                    if l.is_swa { 1i32 } else { max_blocks as i32 },
                    KV_BLOCK_SIZE as i32,
                    if l.is_swa { 1i32 } else { 0i32 },
                    cfg.window as i32,
                    kv_q8_i,
                    fp16_i,
                    l.nh as i32,
                    sub_m as i32,
                );
                // SAFETY: paged attention pointers and block tables match allocated KV cache and sub_m heads.
                unsafe {
                    let mut a: [*mut c_void; 14] = [
                        &mut pqa as *mut _ as *mut c_void,
                        &mut pc as *mut _ as *mut c_void,
                        &mut ps as *mut _ as *mut c_void,
                        &mut pctx as *mut _ as *mut c_void,
                        &mut pbt as *mut _ as *mut c_void,
                        &mut psl as *mut _ as *mut c_void,
                        &mut mb_i as *mut _ as *mut c_void,
                        &mut bs_i as *mut _ as *mut c_void,
                        &mut swa_i as *mut _ as *mut c_void,
                        &mut win_i as *mut _ as *mut c_void,
                        &mut kq8_i as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_mla_paged_attn.launch(
                        (l.nh as u32, sub_m as u32, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }

            if l.o_proj.format != WeightFormat::F32
                && l.o_proj.k == l.nh * 256
                && sub_m * l.o_proj.k * 2 <= self.d_q12.bytes()
            {
                self.launch_mla_vup_gate_sk_dp4a(
                    self.d_ctx.as_device_ptr(),
                    l.kv_b.dev_ptr,
                    self.d_gate.as_device_ptr(),
                    0u64,
                    self.d_q12.as_device_ptr(),
                    self.d_ds4.as_device_ptr(),
                    l.nh,
                    sub_m,
                    fp16_i,
                    l.kv_b_code,
                    kvb_repacked,
                    hi,
                    false,
                )?;
                o_proj_q8_ready = true;
            } else if kvb_repacked {
                self.launch_mla_vup_gate_sk_dp4a(
                    self.d_ctx.as_device_ptr(),
                    l.kv_b.dev_ptr,
                    self.d_gate.as_device_ptr(),
                    self.d_q_b.as_device_ptr(),
                    0u64,
                    0u64,
                    l.nh,
                    sub_m,
                    fp16_i,
                    l.kv_b_code,
                    true,
                    hi,
                    false,
                )?;
            } else {
                let (mut pctx, mut pkvb, mut pgate, mut po) = (
                    self.d_ctx.as_device_ptr(),
                    l.kv_b.dev_ptr,
                    self.d_gate.as_device_ptr(),
                    self.d_q_b.as_device_ptr(),
                );
                let (mut nh_i, mut m_i, mut fr, mut cid) =
                    (l.nh as i32, sub_m as i32, fp16_i, l.kv_b_code);
                // SAFETY: d_ctx, kv_b, d_gate, and d_q_b cover sub_m x l.nh outputs.
                unsafe {
                    let mut a: [*mut c_void; 8] = [
                        &mut pctx as *mut _ as *mut c_void,
                        &mut pkvb as *mut _ as *mut c_void,
                        &mut pgate as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                        &mut cid as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_mla_vup_gate_sk.launch(
                        (16, l.nh as u32, 1),
                        (128, 1, 1),
                        (sub_m * 512 * 4) as u32,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
        } else if let Some(ref cb) = self.cublas {
            let pl = self.prefill_layout;
            let ws = self.d_kv_b_f32.as_device_ptr();
            let q_f16_ptr = ws + pl.q_f16_off as u64;
            let qb_f16_ptr = self.d_ctx.as_device_ptr();
            let kv_b_f16_ptr = self.d_w_f16.as_device_ptr();

            if l.kv_b_code == 0 {
                self.f32_to_f16_range(l.kv_b.dev_ptr, kv_b_f16_ptr, l.kv_b.n * l.kv_b.k)?;
            } else if kvb_repacked {
                self.dequant_kvb_repacked_to_f16(
                    l.kv_b.dev_ptr,
                    kv_b_f16_ptr,
                    l.nh,
                    l.kv_b_code,
                )?;
            } else {
                let (mut pw, mut po) = (l.kv_b.dev_ptr, kv_b_f16_ptr);
                let (mut n_i, mut k_i, mut cid) =
                    (l.kv_b.n as i32, l.kv_b.k as i32, l.kv_b_code);
                let grid = (((l.kv_b.n * (l.kv_b.k >> 8) + 7) / 8) as u32).max(1);
                // SAFETY: kv_b and d_w_f16 hold l.kv_b.n * l.kv_b.k elements.
                unsafe {
                    let mut a: [*mut c_void; 5] = [
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut cid as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_dequant_sk_f16_v4.launch(
                        (grid, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }

            self.f32_to_f16_range(self.d_q_b.as_device_ptr(), qb_f16_ptr, sub_m * l.nh * 256)?;

            cb.gemm_strided_batched_f16_in(
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                512,
                sub_m,
                192,
                1.0,
                kv_b_f16_ptr,
                512,
                (448 * 512) as i64,
                qb_f16_ptr,
                l.nh * 256,
                256,
                0.0,
                self.d_qa.as_device_ptr(),
                CUDA_R_32F,
                l.nh * 576,
                576,
                l.nh,
                &self.stream,
            )?;

            {
                let (mut pqa, mut pqb, mut ppos, mut pqhm) = (
                    self.d_qa.as_device_ptr(),
                    self.d_q_b.as_device_ptr(),
                    pos_ptr,
                    if sub_contig_prefill.is_some() {
                        q_f16_ptr
                    } else {
                        0u64
                    },
                );
                let (mut m_i, mut nh_i, mut th, mut fr) =
                    (sub_m as i32, l.nh as i32, l.theta, fp16_i);
                // SAFETY: d_qa, d_q_b, pos_ptr, and optional q_f16_ptr cover sub_m x l.nh queries.
                unsafe {
                    let mut a: [*mut c_void; 8] = [
                        &mut pqa as *mut _ as *mut c_void,
                        &mut pqb as *mut _ as *mut c_void,
                        &mut ppos as *mut _ as *mut c_void,
                        &mut pqhm as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut th as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_mla_pack_q_rope_f16.launch(
                        (l.nh as u32, sub_m as u32, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }

            let mut ctx_f16_ptr = q_f16_ptr;
            if let Some((p0, swa_ring)) = sub_contig_prefill {
                let use_dsa_sparse =
                    !l.is_swa && l.idx.is_some() && p0 + sub_m as i32 > SPARSE_PREFILL_MIN_POS;
                let use_fa2_q16 = !use_dsa_sparse
                    && sub_m >= 8
                    && (l.is_swa || p0 + sub_m as i32 <= 1024)
                    && (kv_q8_i != 0 || fp16_i != 0);
                let use_fa2_tc = !use_dsa_sparse
                    && !use_fa2_q16
                    && (l.is_swa || p0 + sub_m as i32 <= 512)
                    && l.nh >= 16
                    && (l.nh & 15) == 0
                    && (kv_q8_i != 0 || fp16_i != 0);
                if use_dsa_sparse {
                    let qa_ws = self.d_qa.as_device_ptr();
                    self.launch_dsa_sparse_prefill_subchunk(
                        cb,
                        l,
                        q_f16_ptr,
                        ws + pl.k_tile_off as u64,
                        qa_ws + pl.s_tile_off as u64,
                        qa_ws + pl.p_tile_off as u64,
                        qa_ws + pl.ctx_tile_off as u64,
                        qa_ws + pl.m_state_off as u64,
                        qa_ws + pl.l_state_off as u64,
                        qa_ws + pl.tile_corr_off as u64,
                        self.d_ctx.as_device_ptr(),
                        ctx_f16_ptr,
                        self.idx_top_g_ptr_base(idx_pool_base),
                        idx_pool_base,
                        p0,
                        sub_m,
                        kv_q8_i,
                        fp16_i,
                    )?;
                } else if use_fa2_q16 || use_fa2_tc {
                    ctx_f16_ptr = self.d_ctx.as_device_ptr();
                    let stage_opt_ptr = if stage_swa {
                        self.d_swa_stage.as_device_ptr()
                    } else {
                        0u64
                    };
                    let stage_p0_i = if stage_swa { p0 } else { i32::MAX };
                    if use_fa2_q16 {
                        self.launch_mla_prefill_fa2_tc_q16(
                            q_f16_ptr,
                            l.kv_cache_ptr,
                            stage_opt_ptr,
                            l.sinks_ptr,
                            ctx_f16_ptr,
                            self.d_block_tables.as_device_ptr(),
                            p0,
                            stage_p0_i,
                            swa_ring,
                            l.is_swa,
                            cfg.window,
                            kv_q8_i,
                            fp16_i,
                            l.nh,
                            sub_m,
                        )?;
                    } else {
                        self.launch_mla_prefill_fa2_tc(
                            q_f16_ptr,
                            l.kv_cache_ptr,
                            stage_opt_ptr,
                            l.sinks_ptr,
                            ctx_f16_ptr,
                            self.d_block_tables.as_device_ptr(),
                            p0,
                            stage_p0_i,
                            swa_ring,
                            l.is_swa,
                            cfg.window,
                            kv_q8_i,
                            fp16_i,
                            l.nh,
                            sub_m,
                        )?;
                    }
                    if stage_swa {
                        let (mut pstg, mut pcache, mut pswa) = (
                            self.d_swa_stage.as_device_ptr(),
                            l.kv_cache_ptr,
                            phys_swa_ptr,
                        );
                        let (mut sm_i, mut sb_i) = (sub_m as i32, self.swa_slot_bytes as i32);
                        // SAFETY: d_swa_stage and target SWA KV slots cover sub_m * swa_slot_bytes.
                        unsafe {
                            let mut a: [*mut c_void; 5] = [
                                &mut pstg as *mut _ as *mut c_void,
                                &mut pcache as *mut _ as *mut c_void,
                                &mut pswa as *mut _ as *mut c_void,
                                &mut sm_i as *mut _ as *mut c_void,
                                &mut sb_i as *mut _ as *mut c_void,
                            ];
                            self.kernels.k_swa_commit_stage.launch(
                                (sub_m as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut a,
                            )?;
                        }
                    }
                } else {
                    let k_tile_ptr = ws + pl.k_tile_off as u64;
                    let qa_ws = self.d_qa.as_device_ptr();
                    let s_tile_ptr = qa_ws + pl.s_tile_off as u64;
                    let p_tile_ptr = qa_ws + pl.p_tile_off as u64;
                    let ctx_tile_ptr = qa_ws + pl.ctx_tile_off as u64;
                    let m_state_ptr = qa_ws + pl.m_state_off as u64;
                    let l_state_ptr = qa_ws + pl.l_state_off as u64;
                    let tile_corr_ptr = qa_ws + pl.tile_corr_off as u64;

                    {
                        let (mut ps, mut pm, mut plst, mut pctx) = (
                            l.sinks_ptr,
                            m_state_ptr,
                            l_state_ptr,
                            self.d_ctx.as_device_ptr(),
                        );
                        let (mut nh_i, mut m_i) = (l.nh as i32, sub_m as i32);
                        // SAFETY: sinks, workspace m/l states, and d_ctx cover l.nh x sub_m elements.
                        unsafe {
                            let mut a: [*mut c_void; 6] = [
                                &mut ps as *mut _ as *mut c_void,
                                &mut pm as *mut _ as *mut c_void,
                                &mut plst as *mut _ as *mut c_void,
                                &mut pctx as *mut _ as *mut c_void,
                                &mut nh_i as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                            ];
                            self.kernels.k_mla_init_state.launch(
                                (l.nh as u32, sub_m as u32, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut a,
                            )?;
                        }
                    }

                    let pos_max = p0 + sub_m as i32 - 1;
                    let lo_min = if l.is_swa {
                        (p0 + 1 - cfg.window as i32).max(0)
                    } else {
                        0
                    };
                    let is_swa_i = if l.is_swa { 1i32 } else { 0i32 };
                    let stage_opt_ptr = if stage_swa {
                        self.d_swa_stage.as_device_ptr()
                    } else {
                        0u64
                    };
                    let stage_p0_i = if stage_swa { p0 } else { i32::MAX };
                    let mut tile_start = lo_min;
                    while tile_start <= pos_max {
                        let k_len = ((pos_max - tile_start + 1) as usize).min(PREFILL_K_BLK);
                        {
                            let (mut pc, mut pkt, mut pbt, mut pstg) = (
                                l.kv_cache_ptr,
                                k_tile_ptr,
                                self.d_block_tables.as_device_ptr(),
                                stage_opt_ptr,
                            );
                            let (
                                mut stg_p0,
                                mut sr_i,
                                mut mb_i,
                                mut bs_i,
                                mut swa_i,
                                mut win_i,
                                mut kq8_i,
                                mut ts_i,
                                mut kl_i,
                            ) = (
                                stage_p0_i,
                                swa_ring,
                                max_blocks as i32,
                                KV_BLOCK_SIZE as i32,
                                is_swa_i,
                                cfg.window as i32,
                                kv_q8_i,
                                tile_start,
                                k_len as i32,
                            );
                            // SAFETY: k_len <= PREFILL_K_BLK stays within k_tile_ptr and reserved KV slots.
                            unsafe {
                                let mut a: [*mut c_void; 13] = [
                                    &mut pc as *mut _ as *mut c_void,
                                    &mut pkt as *mut _ as *mut c_void,
                                    &mut pbt as *mut _ as *mut c_void,
                                    &mut pstg as *mut _ as *mut c_void,
                                    &mut stg_p0 as *mut _ as *mut c_void,
                                    &mut sr_i as *mut _ as *mut c_void,
                                    &mut mb_i as *mut _ as *mut c_void,
                                    &mut bs_i as *mut _ as *mut c_void,
                                    &mut swa_i as *mut _ as *mut c_void,
                                    &mut win_i as *mut _ as *mut c_void,
                                    &mut kq8_i as *mut _ as *mut c_void,
                                    &mut ts_i as *mut _ as *mut c_void,
                                    &mut kl_i as *mut _ as *mut c_void,
                                ];
                                self.kernels.k_kv_gather_f16.launch(
                                    (k_len as u32, 1, 1),
                                    (256, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut a,
                                )?;
                            }
                        }

                        let max_hc_tile = (pl.s_tile_cap_elems / (sub_m * k_len).max(1))
                            .min(pl.hc)
                            .max(1);
                        let mut h0 = 0usize;
                        while h0 < l.nh {
                            let hc = max_hc_tile.min(l.nh - h0);
                            cb.gemm_strided_batched_f16_in(
                                CUBLAS_OP_T,
                                CUBLAS_OP_N,
                                k_len,
                                hc * sub_m,
                                576,
                                0.0625,
                                k_tile_ptr,
                                576,
                                0,
                                q_f16_ptr + (h0 * sub_m * 576 * 2) as u64,
                                576,
                                0,
                                0.0,
                                s_tile_ptr,
                                CUDA_R_32F,
                                k_len,
                                0,
                                1,
                                &self.stream,
                            )?;

                            {
                                let (mut pst, mut ppt, mut pm, mut plst, mut ptc) = (
                                    s_tile_ptr,
                                    p_tile_ptr,
                                    m_state_ptr,
                                    l_state_ptr,
                                    tile_corr_ptr,
                                );
                                let (
                                    mut h0_i,
                                    mut hc_i,
                                    mut m_i,
                                    mut kl_i,
                                    mut ts_i,
                                    mut p0_i,
                                    mut swa_i,
                                    mut win_i,
                                ) = (
                                    h0 as i32,
                                    hc as i32,
                                    sub_m as i32,
                                    k_len as i32,
                                    tile_start,
                                    p0,
                                    is_swa_i,
                                    cfg.window as i32,
                                );
                                // SAFETY: tile softmax pointers cover hc x sub_m x k_len within PrefillAttnLayout.
                                unsafe {
                                    let mut a: [*mut c_void; 13] = [
                                        &mut pst as *mut _ as *mut c_void,
                                        &mut ppt as *mut _ as *mut c_void,
                                        &mut pm as *mut _ as *mut c_void,
                                        &mut plst as *mut _ as *mut c_void,
                                        &mut ptc as *mut _ as *mut c_void,
                                        &mut h0_i as *mut _ as *mut c_void,
                                        &mut hc_i as *mut _ as *mut c_void,
                                        &mut m_i as *mut _ as *mut c_void,
                                        &mut kl_i as *mut _ as *mut c_void,
                                        &mut ts_i as *mut _ as *mut c_void,
                                        &mut p0_i as *mut _ as *mut c_void,
                                        &mut swa_i as *mut _ as *mut c_void,
                                        &mut win_i as *mut _ as *mut c_void,
                                    ];
                                    self.kernels.k_mla_tile_softmax.launch(
                                        (hc as u32, sub_m as u32, 1),
                                        (256, 1, 1),
                                        0,
                                        &self.stream,
                                        &mut a,
                                    )?;
                                }
                            }

                            cb.gemm_strided_batched_f16_in(
                                CUBLAS_OP_N,
                                CUBLAS_OP_N,
                                512,
                                hc * sub_m,
                                k_len,
                                1.0,
                                k_tile_ptr,
                                576,
                                0,
                                p_tile_ptr,
                                k_len,
                                0,
                                0.0,
                                ctx_tile_ptr,
                                CUDA_R_32F,
                                512,
                                0,
                                1,
                                &self.stream,
                            )?;

                            {
                                let (mut pctx, mut pct, mut ptc) =
                                    (self.d_ctx.as_device_ptr(), ctx_tile_ptr, tile_corr_ptr);
                                let (mut h0_i, mut hc_i, mut nh_i, mut m_i) =
                                    (h0 as i32, hc as i32, l.nh as i32, sub_m as i32);
                                // SAFETY: d_ctx, ctx_tile_ptr, and tile_corr_ptr cover hc x sub_m x 512 elements.
                                unsafe {
                                    let mut a: [*mut c_void; 7] = [
                                        &mut pctx as *mut _ as *mut c_void,
                                        &mut pct as *mut _ as *mut c_void,
                                        &mut ptc as *mut _ as *mut c_void,
                                        &mut h0_i as *mut _ as *mut c_void,
                                        &mut hc_i as *mut _ as *mut c_void,
                                        &mut nh_i as *mut _ as *mut c_void,
                                        &mut m_i as *mut _ as *mut c_void,
                                    ];
                                    self.kernels.k_mla_accum_ctx_tile.launch(
                                        (hc as u32, sub_m as u32, 1),
                                        (256, 1, 1),
                                        0,
                                        &self.stream,
                                        &mut a,
                                    )?;
                                }
                            }

                            h0 += hc;
                        }
                        tile_start += PREFILL_K_BLK as i32;
                    }

                    if stage_swa {
                        let (mut pstg, mut pcache, mut pswa) = (
                            self.d_swa_stage.as_device_ptr(),
                            l.kv_cache_ptr,
                            phys_swa_ptr,
                        );
                        let (mut sm_i, mut sb_i) = (sub_m as i32, self.swa_slot_bytes as i32);
                        // SAFETY: d_swa_stage and target SWA KV slots cover sub_m * swa_slot_bytes.
                        unsafe {
                            let mut a: [*mut c_void; 5] = [
                                &mut pstg as *mut _ as *mut c_void,
                                &mut pcache as *mut _ as *mut c_void,
                                &mut pswa as *mut _ as *mut c_void,
                                &mut sm_i as *mut _ as *mut c_void,
                                &mut sb_i as *mut _ as *mut c_void,
                            ];
                            self.kernels.k_swa_commit_stage.launch(
                                (sub_m as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut a,
                            )?;
                        }
                    }

                    {
                        let (mut pctx, mut plst, mut pcf) =
                            (self.d_ctx.as_device_ptr(), l_state_ptr, ctx_f16_ptr);
                        let (mut nh_i, mut m_i, mut fr) = (l.nh as i32, sub_m as i32, fp16_i);
                        // SAFETY: d_ctx, l_state_ptr, and ctx_f16_ptr cover l.nh x sub_m x 512 elements.
                        unsafe {
                            let mut a: [*mut c_void; 6] = [
                                &mut pctx as *mut _ as *mut c_void,
                                &mut plst as *mut _ as *mut c_void,
                                &mut pcf as *mut _ as *mut c_void,
                                &mut nh_i as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                                &mut fr as *mut _ as *mut c_void,
                            ];
                            self.kernels.k_mla_finalize_ctx_f16.launch(
                                (l.nh as u32, sub_m as u32, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut a,
                            )?;
                        }
                    }
                }
            } else {
                if !l.is_swa
                    && need_sparse_idx
                    && l.idx.is_some()
                    && l.nh >= 16
                    && (l.nh & 15) == 0
                    && (kv_q8_i != 0 || fp16_i != 0)
                {
                    self.launch_mla_paged_attn_sparse_tc(
                        self.d_qa.as_device_ptr(),
                        l.kv_cache_ptr,
                        l.sinks_ptr,
                        self.d_ctx.as_device_ptr(),
                        self.d_block_tables.as_device_ptr() + (sub0 * max_blocks * 4) as u64,
                        seq_lens_ptr,
                        self.idx_top_g_ptr_base(idx_pool_base),
                        max_blocks,
                        kv_q8_i,
                        fp16_i,
                        l.nh,
                        sub_m,
                        1,
                    )?;
                } else {
                    let (mut pqa, mut pc, mut ps, mut pctx, mut pbt, mut psl) = (
                        self.d_qa.as_device_ptr(),
                        l.kv_cache_ptr,
                        l.sinks_ptr,
                        self.d_ctx.as_device_ptr(),
                        if l.is_swa {
                            swa_rings_ptr
                        } else {
                            self.d_block_tables.as_device_ptr() + (sub0 * max_blocks * 4) as u64
                        },
                        seq_lens_ptr,
                    );
                    let (
                        mut mb_i,
                        mut bs_i,
                        mut swa_i,
                        mut win_i,
                        mut kq8_i,
                        mut fr,
                        mut nh_i,
                        mut m_i,
                    ) = (
                        if l.is_swa { 1i32 } else { max_blocks as i32 },
                        KV_BLOCK_SIZE as i32,
                        if l.is_swa { 1i32 } else { 0i32 },
                        cfg.window as i32,
                        kv_q8_i,
                        fp16_i,
                        l.nh as i32,
                        sub_m as i32,
                    );
                    // SAFETY: paged attention pointers and block tables match allocated KV cache and sub_m heads.
                    unsafe {
                        let mut a: [*mut c_void; 14] = [
                            &mut pqa as *mut _ as *mut c_void,
                            &mut pc as *mut _ as *mut c_void,
                            &mut ps as *mut _ as *mut c_void,
                            &mut pctx as *mut _ as *mut c_void,
                            &mut pbt as *mut _ as *mut c_void,
                            &mut psl as *mut _ as *mut c_void,
                            &mut mb_i as *mut _ as *mut c_void,
                            &mut bs_i as *mut _ as *mut c_void,
                            &mut swa_i as *mut _ as *mut c_void,
                            &mut win_i as *mut _ as *mut c_void,
                            &mut kq8_i as *mut _ as *mut c_void,
                            &mut fr as *mut _ as *mut c_void,
                            &mut nh_i as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                        ];
                        self.kernels.k_mla_paged_attn.launch(
                            (l.nh as u32, sub_m as u32, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut a,
                        )?;
                    }
                }
                self.f32_to_f16_range(self.d_ctx.as_device_ptr(), ctx_f16_ptr, sub_m * l.nh * 512)?;
            }

            let wv_ptr = kv_b_f16_ptr + (192 * 512 * 2) as u64;
            cb.gemm_strided_batched_f16_in(
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                256,
                sub_m,
                512,
                1.0,
                wv_ptr,
                512,
                (448 * 512) as i64,
                ctx_f16_ptr,
                l.nh * 512,
                512,
                0.0,
                self.d_q_b.as_device_ptr(),
                CUDA_R_32F,
                l.nh * 256,
                256,
                l.nh,
                &self.stream,
            )?;

            {
                let (mut po, mut pg) = (self.d_q_b.as_device_ptr(), self.d_gate.as_device_ptr());
                let (mut n_el, mut fr) = ((sub_m * l.nh * 256) as i32, fp16_i);
                // SAFETY: d_q_b and d_gate hold sub_m * l.nh * 256 elements within allocated buffers.
                unsafe {
                    let mut a: [*mut c_void; 4] = [
                        &mut po as *mut _ as *mut c_void,
                        &mut pg as *mut _ as *mut c_void,
                        &mut n_el as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_mul_sigmoid_gate.launch(
                        (((n_el as usize + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
        } else {
            if l.kv_b_code == 0 {
                self.d_kv_b_f32
                    .copy_from_dev_async(0, l.kv_b.dev_ptr, l.kv_b.bytes, &self.stream)?;
            } else {
                let (mut pw, mut po) = (l.kv_b.dev_ptr, self.d_kv_b_f32.as_device_ptr());
                let (mut n_i, mut k_i, mut cid) =
                    (l.kv_b.n as i32, l.kv_b.k as i32, l.kv_b_code);
                // SAFETY: kv_b and d_kv_b_f32 hold l.kv_b.n * l.kv_b.k elements.
                unsafe {
                    let mut a: [*mut c_void; 5] = [
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut cid as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_dequant_sk.launch(
                        (l.kv_b.n as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            let (mut pqb, mut pkvb, mut ppos, mut pqa) = (
                self.d_q_b.as_device_ptr(),
                self.d_kv_b_f32.as_device_ptr(),
                pos_ptr,
                self.d_qa.as_device_ptr(),
            );
            let (mut m_i, mut nh_i, mut th, mut fr) = (sub_m as i32, l.nh as i32, l.theta, fp16_i);
            // SAFETY: d_q_b, d_kv_b_f32, pos_ptr, and d_qa hold sub_m x l.nh MLA query elements.
            unsafe {
                let mut a: [*mut c_void; 8] = [
                    &mut pqb as *mut _ as *mut c_void,
                    &mut pkvb as *mut _ as *mut c_void,
                    &mut ppos as *mut _ as *mut c_void,
                    &mut pqa as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut th as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels.k_mla_prep_q.launch(
                    (l.nh as u32, sub_m as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
            {
                let (mut pqa, mut pc, mut ps, mut pctx, mut pbt, mut psl) = (
                    self.d_qa.as_device_ptr(),
                    l.kv_cache_ptr,
                    l.sinks_ptr,
                    self.d_ctx.as_device_ptr(),
                    if l.is_swa {
                        swa_rings_ptr
                    } else {
                        self.d_block_tables.as_device_ptr()
                    },
                    seq_lens_ptr,
                );
                let (mut mb_i, mut bs_i, mut swa_i, mut win_i, mut kq8_i, mut fr, mut nh_i, mut m_i) = (
                    if l.is_swa { 1i32 } else { max_blocks as i32 },
                    KV_BLOCK_SIZE as i32,
                    if l.is_swa { 1i32 } else { 0i32 },
                    cfg.window as i32,
                    kv_q8_i,
                    fp16_i,
                    l.nh as i32,
                    sub_m as i32,
                );
                // SAFETY: paged attention pointers and block tables match allocated KV cache and sub_m heads.
                unsafe {
                    let mut a: [*mut c_void; 14] = [
                        &mut pqa as *mut _ as *mut c_void,
                        &mut pc as *mut _ as *mut c_void,
                        &mut ps as *mut _ as *mut c_void,
                        &mut pctx as *mut _ as *mut c_void,
                        &mut pbt as *mut _ as *mut c_void,
                        &mut psl as *mut _ as *mut c_void,
                        &mut mb_i as *mut _ as *mut c_void,
                        &mut bs_i as *mut _ as *mut c_void,
                        &mut swa_i as *mut _ as *mut c_void,
                        &mut win_i as *mut _ as *mut c_void,
                        &mut kq8_i as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_mla_paged_attn.launch(
                        (l.nh as u32, sub_m as u32, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            let (mut pctx, mut pkvb, mut pgate, mut po) = (
                self.d_ctx.as_device_ptr(),
                self.d_kv_b_f32.as_device_ptr(),
                self.d_gate.as_device_ptr(),
                self.d_q_b.as_device_ptr(),
            );
            let (mut nh_i, mut m_i, mut fr) = (l.nh as i32, sub_m as i32, fp16_i);
            // SAFETY: d_ctx, d_kv_b_f32, d_gate, and d_q_b cover sub_m x l.nh outputs.
            unsafe {
                let mut a: [*mut c_void; 7] = [
                    &mut pctx as *mut _ as *mut c_void,
                    &mut pkvb as *mut _ as *mut c_void,
                    &mut pgate as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels.k_mla_vup_gate.launch(
                    (l.nh as u32, sub_m as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }

        if o_proj_q8_ready {
            self.launch_gemv_q8_prepared(
                l.o_proj.dev_ptr,
                l.o_proj.format,
                l.o_proj.n,
                l.o_proj.k,
                self.d_o_proj.as_device_ptr(),
                sub_m,
                false,
            )?;
        } else {
            self.trunk_linear_t(
                &l.o_proj,
                self.d_q_b.as_device_ptr(),
                self.d_o_proj.as_device_ptr(),
                sub_m,
                false,
            )?;
        }
        self.launch_hc_post_slice(
            self.d_o_proj.as_device_ptr(),
            0,
            l.post_proj_norm_ptr,
            sub0,
            sub_m,
        )?;
        let fused_mlp_hc =
            sub_m <= 8 && cfg.hidden == 3072 && sub_m * 3072 * 2 <= self.d_q12.bytes();
        let mlp_need_cur = if il == 0 {
            l.dense_gate.is_some_and(|t| t.format == WeightFormat::F32)
                || l.dense_up.is_some_and(|t| t.format == WeightFormat::F32)
        } else {
            l.router_gate.is_some_and(|t| t.format == WeightFormat::F32)
                || l.routed_down.is_some_and(|t| t.format == WeightFormat::F32)
                || l.sh_gate.is_some_and(|t| t.format == WeightFormat::F32)
                || l.sh_up.is_some_and(|t| t.format == WeightFormat::F32)
        };
        let prep_mlp_fused = if fused_mlp_hc {
            self.launch_hc_pre_q8_slice(
                &l.mlp_hc,
                self.d_x.as_device_ptr(),
                8,
                sub0,
                sub_m,
                if mlp_need_cur { x_cur } else { 0u64 },
                hi,
            )?;
            Some(PreparedLinearInput::Q8G64)
        } else {
            self.launch_hc_pre_slice(&l.mlp_hc, self.d_x.as_device_ptr(), 8, sub0, sub_m)?;
            None
        };

        if il == 0 {
            let g_t = l
                .dense_gate
                .as_ref()
                .ok_or_else(|| "missing layer 0 dense_gate".to_string())?;
            let u_t = l
                .dense_up
                .as_ref()
                .ok_or_else(|| "missing layer 0 dense_up".to_string())?;
            let d_t = l
                .dense_down
                .as_ref()
                .ok_or_else(|| "missing layer 0 dense_down".to_string())?;
            let inter0 = g_t.n;
            let prep_mlp = match prep_mlp_fused {
                Some(p) if g_t.k == 3072 => p,
                _ => self.prepare_linear_input(x_cur, sub_m, g_t.k, hi)?,
            };
            let out_row_off = if inter0 > 0 {
                (sub_m * g_t.k + inter0 - 1) / inter0
            } else {
                0
            };
            let use_fused_dense_soa8 = sub_m <= 8
                && prep_mlp == PreparedLinearInput::Q8G64
                && (inter0 & 63) == 0
                && is_soa8_eligible(g_t.format, g_t.n, g_t.k)
                && is_soa8_eligible(u_t.format, u_t.n, u_t.k)
                && is_soa8_eligible(d_t.format, d_t.n, d_t.k)
                && out_row_off * inter0 >= sub_m * g_t.k
                && (out_row_off + sub_m) * inter0 * 2 <= self.d_q12.bytes()
                && (out_row_off + sub_m) * (inter0 / 64) * 16 <= self.d_ds4.bytes();
            if use_fused_dense_soa8 {
                self.launch_sh_gate_up_swiglu_q8_soa8_mode(
                    g_t.dev_ptr,
                    u_t.dev_ptr,
                    g_t.format,
                    u_t.format,
                    g_t.n,
                    g_t.k,
                    sub_m,
                    out_row_off,
                    hi,
                    false,
                )?;
                self.launch_gemv_soa8_prepared_at(
                    d_t.dev_ptr,
                    d_t.format,
                    d_t.n,
                    d_t.k,
                    self.f2_ptr(),
                    sub_m,
                    hi,
                    out_row_off,
                )?;
            } else {
                self.trunk_linear_prepared_t(
                    prep_mlp,
                    g_t,
                    x_cur,
                    self.mlp_g_ptr(),
                    sub_m,
                    hi,
                )?;
                self.trunk_linear_prepared_t(
                    prep_mlp,
                    u_t,
                    x_cur,
                    self.mlp_u_ptr(),
                    sub_m,
                    hi,
                )?;
                let mut n_sw = (sub_m * inter0) as i32;
                let (mut pg, mut pu, mut ph) =
                    (self.mlp_g_ptr(), self.mlp_u_ptr(), self.mlp_h_ptr());
                // SAFETY: aliased mlp_{g,u,h} buffers hold at least sub_m * inter0 elements.
                unsafe {
                    let mut a: [*mut c_void; 4] = [
                        &mut pg as *mut _ as *mut c_void,
                        &mut pu as *mut _ as *mut c_void,
                        &mut ph as *mut _ as *mut c_void,
                        &mut n_sw as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_swiglu_unclamped.launch(
                        (((sub_m * inter0 + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
                self.trunk_linear_t(d_t, self.mlp_h_ptr(), self.f2_ptr(), sub_m, hi)?;
            }
            self.launch_hc_post_slice(
                self.f2_ptr(),
                0,
                l.dense_post_norm_ptr,
                sub0,
                sub_m,
            )?;
        } else {
            let rg_t = l
                .router_gate
                .as_ref()
                .ok_or_else(|| format!("missing router_gate on layer {il}"))?;
            let rd_t = l
                .routed_down
                .as_ref()
                .ok_or_else(|| format!("missing routed_down on layer {il}"))?;
            let prep_mlp = match prep_mlp_fused {
                Some(p) if rg_t.k == 3072 => p,
                _ => self.prepare_linear_input(x_cur, sub_m, rg_t.k, hi)?,
            };
            let z_in_dst = self.d_z_in.as_device_ptr() + (sub0 * HY4_D * 4) as u64;
            let use_fused_rgrd = prep_mlp == PreparedLinearInput::Q8G64
                && sub_m >= 1
                && sub_m <= 8
                && rg_t.k == rd_t.k
                && ((rg_t.k >> 8) & 3) == 0
                && rg_t.n <= 3072
                && rd_t.n <= 3072
                && is_soa8_eligible(rg_t.format, rg_t.n, rg_t.k)
                && is_soa8_eligible(rd_t.format, rd_t.n, rd_t.k);
            if use_fused_rgrd {
                let (mut w_rg, mut y_rg, mut n_rg, mut c_rg) = (
                    rg_t.dev_ptr,
                    self.router_logits_ptr(),
                    rg_t.n as i32,
                    weight_fmt_to_sk(rg_t.format)? as i32,
                );
                let (mut w_rd, mut y_rd, mut n_rd, mut c_rd) = (
                    rd_t.dev_ptr,
                    z_in_dst,
                    rd_t.n as i32,
                    weight_fmt_to_sk(rd_t.format)? as i32,
                );
                let (mut pq12, mut pds4, mut k_i, mut m_i, mut hi_i) = (
                    self.d_q12.as_device_ptr(),
                    self.d_ds4.as_device_ptr(),
                    rg_t.k as i32,
                    sub_m as i32,
                    if hi { 1i32 } else { 0i32 },
                );
                let (func, grid_x) = if sub_m <= 4 {
                    (
                        &self.kernels.k_mlp_rg_rd_soa8_m4,
                        (rg_t.n / 4 + rd_t.n / 4) as u32,
                    )
                } else {
                    (
                        &self.kernels.k_mlp_rg_rd_soa8_r4_m8,
                        (rg_t.n / 4 + rd_t.n / 4) as u32,
                    )
                };
                // SAFETY: SoA8 router_gate/routed_down weights, Q8 scratch, and output slices cover sub_m rows.
                unsafe {
                    let mut gp: [*mut c_void; 13] = [
                        &mut w_rg as *mut _ as *mut c_void,
                        &mut y_rg as *mut _ as *mut c_void,
                        &mut n_rg as *mut _ as *mut c_void,
                        &mut c_rg as *mut _ as *mut c_void,
                        &mut w_rd as *mut _ as *mut c_void,
                        &mut y_rd as *mut _ as *mut c_void,
                        &mut n_rd as *mut _ as *mut c_void,
                        &mut c_rd as *mut _ as *mut c_void,
                        &mut pq12 as *mut _ as *mut c_void,
                        &mut pds4 as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut hi_i as *mut _ as *mut c_void,
                    ];
                    func.launch((grid_x, 1, 1), (128, 1, 1), 0, &self.stream, &mut gp)?;
                }
            } else {
                self.trunk_linear_prepared_t(
                    prep_mlp,
                    rg_t,
                    x_cur,
                    self.router_logits_ptr(),
                    sub_m,
                    hi,
                )?;
                self.trunk_linear_prepared_t(
                    prep_mlp,
                    rd_t,
                    x_cur,
                    z_in_dst,
                    sub_m,
                    hi,
                )?;
            }
            {
                let (mut plg, mut pb, mut pidx, mut pw) = (
                    self.router_logits_ptr(),
                    l.router_bias_ptr,
                    self.d_eids.as_device_ptr() + (sub0 * HY4_TOPK * 4) as u64,
                    self.d_ew.as_device_ptr() + (sub0 * HY4_TOPK * 4) as u64,
                );
                let (mut e_i, mut k_i, mut sc, mut m_i) =
                    (HY4_E as i32, HY4_TOPK as i32, cfg.routed_scale, sub_m as i32);
                // SAFETY: router logits, bias, d_eids, and d_ew cover sub_m tokens within allocated buffers.
                unsafe {
                    let mut a: [*mut c_void; 8] = [
                        &mut plg as *mut _ as *mut c_void,
                        &mut pb as *mut _ as *mut c_void,
                        &mut pidx as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut e_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut sc as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_router_topk.launch(
                        (sub_m as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn launch_layer_part_b_shared(
        &self,
        il: usize,
        m: usize,
        hi: bool,
    ) -> Result<(), String> {
        self.launch_layer_part_b_shared_slice(il, 0, m, hi)
    }

    pub(super) fn launch_layer_part_b_shared_slice(
        &self,
        il: usize,
        sub0: usize,
        sub_m: usize,
        hi: bool,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let l = &self.layers[il];
        let sg = l
            .sh_gate
            .as_ref()
            .ok_or_else(|| format!("missing sh_gate on layer {il}"))?;
        let su = l
            .sh_up
            .as_ref()
            .ok_or_else(|| format!("missing sh_up on layer {il}"))?;
        let sd = l
            .sh_down
            .as_ref()
            .ok_or_else(|| format!("missing sh_down on layer {il}"))?;
        let x_cur = self.d_cur.as_device_ptr() + (sub0 * cfg.hidden * 4) as u64;
        let prep_sh = if sub0 == 0
            && sub_m <= 8
            && l.router_gate.is_some_and(|rg| rg.k == sg.k)
        {
            PreparedLinearInput::Q8G64
        } else {
            self.prepare_linear_input(x_cur, sub_m, sg.k, hi)?
        };
        let out_row_off = if sg.n > 0 {
            (sub_m * sg.k + sg.n - 1) / sg.n
        } else {
            0
        };
        let use_fused_sh_soa8 = sub_m <= 8
            && prep_sh == PreparedLinearInput::Q8G64
            && (sg.n & 63) == 0
            && is_soa8_eligible(sg.format, sg.n, sg.k)
            && is_soa8_eligible(su.format, su.n, su.k)
            && is_soa8_eligible(sd.format, sd.n, sd.k)
            && out_row_off * sg.n >= sub_m * sg.k
            && (out_row_off + sub_m) * sg.n * 2 <= self.d_q12.bytes()
            && (out_row_off + sub_m) * (sg.n / 64) * 16 <= self.d_ds4.bytes();
        if use_fused_sh_soa8 {
            self.launch_sh_gate_up_swiglu_q8_soa8(
                sg.dev_ptr,
                su.dev_ptr,
                sg.format,
                su.format,
                sg.n,
                sg.k,
                sub_m,
                out_row_off,
                hi,
            )?;
            self.launch_gemv_soa8_prepared_at(
                sd.dev_ptr,
                sd.format,
                sd.n,
                sd.k,
                self.d_f3m.as_device_ptr() + (sub0 * cfg.hidden * 4) as u64,
                sub_m,
                hi,
                out_row_off,
            )?;
        } else {
            self.trunk_linear_prepared_t(prep_sh, sg, x_cur, self.mlp_g_ptr(), sub_m, hi)?;
            self.trunk_linear_prepared_t(prep_sh, su, x_cur, self.mlp_u_ptr(), sub_m, hi)?;
            {
                let mut n_sw = (sub_m * HY4_D) as i32;
                let (mut pg, mut pu, mut ph) =
                    (self.mlp_g_ptr(), self.mlp_u_ptr(), self.mlp_h_ptr());
                // SAFETY: aliased mlp_{g,u,h} buffers hold at least sub_m * HY4_D elements.
                unsafe {
                    let mut a: [*mut c_void; 4] = [
                        &mut pg as *mut _ as *mut c_void,
                        &mut pu as *mut _ as *mut c_void,
                        &mut ph as *mut _ as *mut c_void,
                        &mut n_sw as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_swiglu_unclamped.launch(
                        (((sub_m * HY4_D + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            self.trunk_linear_t(
                sd,
                self.mlp_h_ptr(),
                self.d_f3m.as_device_ptr() + (sub0 * cfg.hidden * 4) as u64,
                sub_m,
                hi,
            )?;
        }
        if sub0 == 0 && sub_m <= 8 {
            self.quantize_q8_chunk(self.d_z_in.as_device_ptr(), HY4_D, sub_m, self.moe_hi)?;
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub(super) fn launch_layer_part_c(
        &self,
        il: usize,
        m: usize,
        hi: bool,
    ) -> Result<(), String> {
        let l_routed_up = self.layers[il]
            .routed_up
            .ok_or_else(|| format!("missing routed_up on layer {il}"))?;
        let l_comb_norm = self.layers[il].combine_norm_ptr;
        self.trunk_linear_t(
            &l_routed_up,
            self.d_z_out.as_device_ptr(),
            self.f2_ptr(),
            m,
            hi,
        )?;
        self.launch_hc_post_slice(
            self.f2_ptr(),
            self.d_f3m.as_device_ptr(),
            l_comb_norm,
            0,
            m,
        )
    }

    pub(super) fn launch_layer_part_c_decode_graph(
        &self,
        il: usize,
        m: usize,
        hi: bool,
    ) -> Result<(), String> {
        let l_routed_up = self.layers[il]
            .routed_up
            .ok_or_else(|| format!("missing routed_up on layer {il}"))?;
        let l_comb_norm = self.layers[il].combine_norm_ptr;
        let use_q8 = m <= 8
            && l_routed_up.format != WeightFormat::F32
            && l_routed_up.k == HY4_D
            && m * HY4_D * 2 <= self.d_q12.bytes();
        self.launch_expert_accum_q8(
            self.d_z_cpu.as_device_ptr(),
            self.d_moe_pair_task.as_device_ptr(),
            if use_q8 {
                0u64
            } else {
                self.d_z_out.as_device_ptr()
            },
            m,
            HY4_TOPK,
            hi,
        )?;
        if use_q8 {
            self.launch_gemv_q8_prepared(
                l_routed_up.dev_ptr,
                l_routed_up.format,
                l_routed_up.n,
                l_routed_up.k,
                self.f2_ptr(),
                m,
                hi,
            )?;
        } else {
            self.trunk_linear_t(
                &l_routed_up,
                self.d_z_out.as_device_ptr(),
                self.f2_ptr(),
                m,
                hi,
            )?;
        }
        self.launch_hc_post_slice(
            self.f2_ptr(),
            self.d_f3m.as_device_ptr(),
            l_comb_norm,
            0,
            m,
        )
    }

    pub(super) fn can_hoist_prefill_layer(&self, il: usize, m: usize) -> bool {
        if m <= ATTN_SUBCHUNK || self.cublas.is_none() {
            return false;
        }
        let f16_ok = |f: WeightFormat| {
            matches!(
                f,
                WeightFormat::S3K
                    | WeightFormat::S4K
                    | WeightFormat::S5K
                    | WeightFormat::S6K
                    | WeightFormat::S8K
                    | WeightFormat::Q8Row
                    | WeightFormat::F32
            )
        };
        let cfg = self.cfg();
        let l = &self.layers[il];
        let kv_b_bytes = (l.kv_b.n * l.kv_b.k * 2 + 255) & !255;
        let q_b_bytes = (l.q_b.n * l.q_b.k * 2 + 255) & !255;
        let basic = m * cfg.hidden * 2 <= self.d_z_cpu.bytes()
            && m * cfg.q_lora * 2 <= self.d_x_f16.bytes()
            && m * HY4_D * 2 <= self.d_x_f16.bytes()
            && m * cfg.q_lora * 4 <= self.mlp_g_bytes()
            && m * cfg.q_lora * 4 <= self.mlp_u_bytes()
            && m * 576 * 4 <= self.d_kv_a.bytes()
            && m * HY4_E * 4 <= self.mlp_g_bytes()
            && m * HY4_D * 4 <= self.d_z_in.bytes()
            && m * HY4_D * 4 <= self.mlp_g_bytes()
            && m * HY4_D * 4 <= self.mlp_u_bytes()
            && m * HY4_D * 4 <= self.mlp_h_bytes()
            && m * cfg.hidden * 4 <= self.d_f3m.bytes()
            && m * cfg.hidden * 4 <= self.d_cur.bytes()
            && f16_ok(l.q_a.format)
            && f16_ok(l.q_b.format)
            && f16_ok(l.kv_a.format)
            && f16_ok(l.linear_gate.format)
            && f16_ok(l.o_proj.format)
            && self.can_f16_gemm_w(l.q_a.format, l.q_a.n, l.q_a.k)
            && self.can_f16_gemm_w(l.kv_a.format, l.kv_a.n, l.kv_a.k)
            && self.can_f16_gemm_w(l.linear_gate.format, l.linear_gate.n, l.linear_gate.k)
            && self.can_f16_gemm_w(l.o_proj.format, l.o_proj.n, l.o_proj.k)
            && kv_b_bytes + q_b_bytes <= self.d_w_f16.bytes()
            && l.idx.map_or(true, |idx| {
                f16_ok(idx.q_proj.format)
                    && f16_ok(idx.tk_proj.format)
                    && f16_ok(idx.hw_proj.format)
                    && self.can_f16_gemm_w(idx.q_proj.format, idx.q_proj.n, idx.q_proj.k)
                    && self.can_f16_gemm_w(idx.tk_proj.format, idx.tk_proj.n, idx.tk_proj.k)
                    && self.can_f16_gemm_w(idx.hw_proj.format, idx.hw_proj.n, idx.hw_proj.k)
                    && m * cfg.idx_dim * 4 <= self.d_qa.bytes()
                    && self.idx_max_g * 4 <= self.d_qa.bytes()
                    && ((m + 31) / 32) <= 64
                    && m * cfg.n_idx_head * 4 <= self.d_cur.bytes()
                    && ATTN_SUBCHUNK * cfg.n_idx_head * cfg.idx_dim * 4 <= self.d_ctx.bytes()
                    && ATTN_SUBCHUNK * cfg.n_idx_head * cfg.idx_dim * 2 <= self.d_q_b.bytes()
            });
        if !basic {
            return false;
        }
        if il >= 1 {
            let moe_ok = l
                .router_gate
                .is_some_and(|t| f16_ok(t.format) && self.can_f16_gemm_w(t.format, t.n, t.k))
                && l.routed_down
                    .is_some_and(|t| f16_ok(t.format) && self.can_f16_gemm_w(t.format, t.n, t.k))
                && l.sh_gate
                    .is_some_and(|t| f16_ok(t.format) && self.can_f16_gemm_w(t.format, t.n, t.k))
                && l.sh_up
                    .is_some_and(|t| f16_ok(t.format) && self.can_f16_gemm_w(t.format, t.n, t.k))
                && l.sh_down
                    .is_some_and(|t| f16_ok(t.format) && self.can_f16_gemm_w(t.format, t.n, t.k))
                && l.routed_up
                    .is_some_and(|t| f16_ok(t.format) && self.can_f16_gemm_w(t.format, t.n, t.k));
            if !moe_ok {
                return false;
            }
        }
        let sub_f32 = ATTN_SUBCHUNK * l.nh * 256 * 4;
        let sub_f16 = ATTN_SUBCHUNK * l.nh * 256 * 2;
        let dsa8_ok = 2 * sub_f32 <= self.d_gate.bytes()
            && 3 * sub_f32 <= self.d_f3m.bytes()
            && 2 * sub_f32 <= self.d_y_pairs.bytes()
            && sub_f32 <= self.d_z_out.bytes()
            && 6 * sub_f16 <= self.d_cur.bytes()
            && 2 * sub_f16 <= self.d_gate.bytes();
        let swa4_ok = sub_f32 <= self.d_gate.bytes()
            && sub_f32 <= self.d_f3m.bytes()
            && sub_f32 <= self.d_y_pairs.bytes()
            && sub_f32 <= self.d_cur.bytes()
            && 2 * sub_f16 <= self.d_gate.bytes()
            && 2 * sub_f16 <= self.d_y_pairs.bytes();
        dsa8_ok || swa4_ok
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_layer_part_a_hoisted(
        &mut self,
        il: usize,
        m: usize,
        max_blocks: usize,
        hi: bool,
        fp16_i: i32,
        kv_q8_i: i32,
        p0_all: i32,
        swa_ring: i32,
    ) -> Result<(), String> {
        if self.cublas.is_none() {
            return Err("cublas required for hoisted prefill".to_string());
        }
        let cfg = self.cfg().clone();
        let l = self.layers[il];

        let cur_f16_ptr = self.d_z_cpu.as_device_ptr();
        if (cfg.hidden & 3) == 0 {
            self.launch_hc_pre_f16(&l.attn_hc, self.d_x.as_device_ptr(), 8, cur_f16_ptr, m)?;
        } else {
            self.launch_hc_pre_slice(&l.attn_hc, self.d_x.as_device_ptr(), 8, 0, m)?;
            self.f32_to_f16_range(self.d_cur.as_device_ptr(), cur_f16_ptr, m * cfg.hidden)?;
        }

        self.dequant_weight_to_f16(l.q_a.dev_ptr, l.q_a.format, l.q_a.n, l.q_a.k)?;
        if let Some(ref cb) = self.cublas {
            cb.gemm_f16_tn_f32(
                self.d_w_f16.as_device_ptr(),
                cur_f16_ptr,
                self.mlp_g_ptr(),
                m,
                l.q_a.n,
                l.q_a.k,
                &self.stream,
            )?;
        }
        let qr_f16_ptr = self.d_x_f16.as_device_ptr();
        if (cfg.q_lora & 3) == 0 {
            let (mut px, mut pw, mut py) = (self.mlp_g_ptr(), l.q_a_norm_ptr, qr_f16_ptr);
            let (mut d_i, mut m_i, mut eps, mut fr) =
                (cfg.q_lora as i32, m as i32, cfg.rms_eps, fp16_i);
            // SAFETY: aliased mlp_g, q_a_norm_ptr, and qr_f16_ptr hold m rows of q_lora elements.
            unsafe {
                let mut a: [*mut c_void; 7] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut py as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels.k_rmsnorm_f16.launch(
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        } else {
            let (mut px, mut pw, mut py) = (self.mlp_g_ptr(), l.q_a_norm_ptr, self.mlp_u_ptr());
            let (mut d_i, mut m_i, mut eps, mut fr) =
                (cfg.q_lora as i32, m as i32, cfg.rms_eps, fp16_i);
            // SAFETY: aliased mlp_g, q_a_norm_ptr, and mlp_u hold m rows of q_lora elements.
            unsafe {
                let mut a: [*mut c_void; 7] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut py as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels.k_rmsnorm.launch(
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
            self.f32_to_f16_range(self.mlp_u_ptr(), qr_f16_ptr, m * cfg.q_lora)?;
        }

        self.dequant_weight_to_f16(l.kv_a.dev_ptr, l.kv_a.format, l.kv_a.n, l.kv_a.k)?;
        if let Some(ref cb) = self.cublas {
            cb.gemm_f16_tn_f32(
                self.d_w_f16.as_device_ptr(),
                cur_f16_ptr,
                self.d_kv_a.as_device_ptr(),
                m,
                l.kv_a.n,
                l.kv_a.k,
                &self.stream,
            )?;
        }
        let hoisted_sparse_ready = if !l.is_swa && l.idx.is_some() {
            self.launch_dsa_indexer_hoisted_prefill(
                il,
                cur_f16_ptr,
                qr_f16_ptr,
                m,
                max_blocks,
                p0_all,
                swa_ring,
            )?
        } else {
            false
        };
        let cb = self
            .cublas
            .as_ref()
            .ok_or_else(|| "cublas required for hoisted prefill".to_string())?;
        let mut hoisted_u_counts = [0i32; 64];
        let mut hoisted_u_counts_synced = false;

        let sub_f32 = ATTN_SUBCHUNK * l.nh * 256 * 4;
        let sub_f16 = ATTN_SUBCHUNK * l.nh * 256 * 2;
        let use_dsa8 = 2 * sub_f32 <= self.d_gate.bytes()
            && 3 * sub_f32 <= self.d_f3m.bytes()
            && 2 * sub_f32 <= self.d_y_pairs.bytes()
            && sub_f32 <= self.d_z_out.bytes()
            && 6 * sub_f16 <= self.d_cur.bytes()
            && 2 * sub_f16 <= self.d_gate.bytes();
        let super_subs = if use_dsa8 { 8usize } else { 4usize };
        let super_m = super_subs * ATTN_SUBCHUNK;

        let gate_ptrs: [u64; 8] = if use_dsa8 {
            [
                self.d_gate.as_device_ptr(),
                self.d_gate.as_device_ptr() + sub_f32 as u64,
                self.d_f3m.as_device_ptr(),
                self.d_f3m.as_device_ptr() + sub_f32 as u64,
                self.d_f3m.as_device_ptr() + (2 * sub_f32) as u64,
                self.d_y_pairs.as_device_ptr(),
                self.d_y_pairs.as_device_ptr() + sub_f32 as u64,
                self.d_z_out.as_device_ptr(),
            ]
        } else {
            [
                self.d_gate.as_device_ptr(),
                self.d_f3m.as_device_ptr(),
                self.d_y_pairs.as_device_ptr(),
                self.d_cur.as_device_ptr(),
                0,
                0,
                0,
                0,
            ]
        };
        let o_f16_ptrs: [u64; 8] = if use_dsa8 {
            [
                self.d_cur.as_device_ptr(),
                self.d_cur.as_device_ptr() + sub_f16 as u64,
                self.d_cur.as_device_ptr() + (2 * sub_f16) as u64,
                self.d_cur.as_device_ptr() + (3 * sub_f16) as u64,
                self.d_cur.as_device_ptr() + (4 * sub_f16) as u64,
                self.d_cur.as_device_ptr() + (5 * sub_f16) as u64,
                self.d_gate.as_device_ptr(),
                self.d_gate.as_device_ptr() + sub_f16 as u64,
            ]
        } else {
            [
                self.d_gate.as_device_ptr(),
                self.d_gate.as_device_ptr() + sub_f16 as u64,
                self.d_y_pairs.as_device_ptr(),
                self.d_y_pairs.as_device_ptr() + sub_f16 as u64,
                0,
                0,
                0,
                0,
            ]
        };

        let kv_b_f16_ptr = self.d_w_f16.as_device_ptr();
        let kv_b_f16_bytes = (l.kv_b.n * l.kv_b.k * 2 + 255) & !255;
        let q_b_f16_ptr = kv_b_f16_ptr + kv_b_f16_bytes as u64;
        let pl = self.prefill_layout;
        let ws = self.d_kv_b_f32.as_device_ptr();
        let qa_ws = self.d_qa.as_device_ptr();
        let q_f16_ptr = ws + pl.q_f16_off as u64;
        let qb_f16_ptr = self.d_ctx.as_device_ptr();
        let k_tile_ptr = ws + pl.k_tile_off as u64;
        let s_tile_ptr = qa_ws + pl.s_tile_off as u64;
        let p_tile_ptr = qa_ws + pl.p_tile_off as u64;
        let ctx_tile_ptr = qa_ws + pl.ctx_tile_off as u64;
        let m_state_ptr = qa_ws + pl.m_state_off as u64;
        let l_state_ptr = qa_ws + pl.l_state_off as u64;
        let tile_corr_ptr = qa_ws + pl.tile_corr_off as u64;
        let ctx_f16_ptr = q_f16_ptr;
        let wv_ptr = kv_b_f16_ptr + (192 * 512 * 2) as u64;
        let is_swa_i = if l.is_swa { 1i32 } else { 0i32 };

        let mut g0 = 0usize;
        while g0 < m {
            let gm = (m - g0).min(super_m);
            let n_subs = (gm + ATTN_SUBCHUNK - 1) / ATTN_SUBCHUNK;

            let mut gate_slices = [(0u64, 0u64, 0usize); 4];
            let mut n_gate_slices = 0usize;
            if use_dsa8 {
                let m_g0 = gm.min(2 * ATTN_SUBCHUNK);
                gate_slices[n_gate_slices] = (
                    cur_f16_ptr + (g0 * cfg.hidden * 2) as u64,
                    self.d_gate.as_device_ptr(),
                    m_g0,
                );
                n_gate_slices += 1;
                let m_g1 = gm.saturating_sub(2 * ATTN_SUBCHUNK).min(3 * ATTN_SUBCHUNK);
                if m_g1 > 0 {
                    gate_slices[n_gate_slices] = (
                        cur_f16_ptr + ((g0 + 2 * ATTN_SUBCHUNK) * cfg.hidden * 2) as u64,
                        self.d_f3m.as_device_ptr(),
                        m_g1,
                    );
                    n_gate_slices += 1;
                }
                let m_g2 = gm.saturating_sub(5 * ATTN_SUBCHUNK).min(2 * ATTN_SUBCHUNK);
                if m_g2 > 0 {
                    gate_slices[n_gate_slices] = (
                        cur_f16_ptr + ((g0 + 5 * ATTN_SUBCHUNK) * cfg.hidden * 2) as u64,
                        self.d_y_pairs.as_device_ptr(),
                        m_g2,
                    );
                    n_gate_slices += 1;
                }
                let m_g3 = gm.saturating_sub(7 * ATTN_SUBCHUNK);
                if m_g3 > 0 {
                    gate_slices[n_gate_slices] = (
                        cur_f16_ptr + ((g0 + 7 * ATTN_SUBCHUNK) * cfg.hidden * 2) as u64,
                        self.d_z_out.as_device_ptr(),
                        m_g3,
                    );
                    n_gate_slices += 1;
                }
            } else {
                for s in 0..n_subs {
                    let sub0 = g0 + s * ATTN_SUBCHUNK;
                    let sub_m = (g0 + gm - sub0).min(ATTN_SUBCHUNK);
                    gate_slices[n_gate_slices] = (
                        cur_f16_ptr + (sub0 * cfg.hidden * 2) as u64,
                        gate_ptrs[s],
                        sub_m,
                    );
                    n_gate_slices += 1;
                }
            }
            self.gemm_f16_tn_f32_slices(
                cb,
                l.linear_gate.dev_ptr,
                l.linear_gate.format,
                l.linear_gate.n,
                l.linear_gate.k,
                &gate_slices[..n_gate_slices],
            )?;

            let kvb_repacked = l.kv_b_code != 0
                && l.kv_b.k == 512
                && (l.kv_b.n % 448) == 0
                && is_soa8_eligible(l.kv_b.format, l.kv_b.n, l.kv_b.k);
            if l.kv_b_code == 0 {
                self.f32_to_f16_range(l.kv_b.dev_ptr, kv_b_f16_ptr, l.kv_b.n * l.kv_b.k)?;
            } else if kvb_repacked {
                self.dequant_kvb_repacked_to_f16(
                    l.kv_b.dev_ptr,
                    kv_b_f16_ptr,
                    l.nh,
                    l.kv_b_code,
                )?;
            } else {
                let (mut pw, mut po) = (l.kv_b.dev_ptr, kv_b_f16_ptr);
                let (mut n_i, mut k_i, mut cid) =
                    (l.kv_b.n as i32, l.kv_b.k as i32, l.kv_b_code);
                let grid = (((l.kv_b.n * (l.kv_b.k >> 8) + 7) / 8) as u32).max(1);
                // SAFETY: kv_b and kv_b_f16_ptr hold l.kv_b.n * l.kv_b.k elements within d_w_f16.
                unsafe {
                    let mut a: [*mut c_void; 5] = [
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut cid as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_dequant_sk_f16_v4.launch(
                        (grid, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
            self.dequant_weight_to_f16_at(
                l.q_b.dev_ptr,
                l.q_b.format,
                l.q_b.n,
                l.q_b.k,
                q_b_f16_ptr,
            )?;

            if hoisted_sparse_ready && !hoisted_u_counts_synced {
                let n_blks_all = (m + 31) / 32;
                self.ev_d2h_done.synchronize()?;
                // SAFETY: ev_d2h_done synchronized; h_idx_u_counts holds n_blks_all valid i32s.
                let u_src = unsafe {
                    core::slice::from_raw_parts(
                        self.h_idx_u_counts.as_ptr() as *const i32,
                        n_blks_all,
                    )
                };
                hoisted_u_counts[..n_blks_all].copy_from_slice(u_src);
                hoisted_u_counts_synced = true;
            }

            let q_sub_bytes = (ATTN_SUBCHUNK * l.nh * 576 * 2 + 255) & !255;
            let ctx_sub_bytes = (ATTN_SUBCHUNK * l.nh * 512 * 4 + 255) & !255;
            let ml_sub_bytes = (l.nh * ATTN_SUBCHUNK * 4 + 255) & !255;
            let ml_gap = pl
                .l_state_off
                .saturating_sub(pl.m_state_off)
                .min(pl.tile_corr_off.saturating_sub(pl.l_state_off));
            let can_pair_dsa_cap = use_dsa8
                && !l.is_swa
                && 2 * q_sub_bytes <= pl.k_tile_off.saturating_sub(pl.q_f16_off)
                && 2 * ctx_sub_bytes <= self.d_ctx.bytes()
                && 2 * ml_sub_bytes <= ml_gap;

            let mut s = 0usize;
            while s < n_subs {
                let sub0 = g0 + s * ATTN_SUBCHUNK;
                let sub_m = (g0 + gm - sub0).min(ATTN_SUBCHUNK);
                let p0 = p0_all + sub0 as i32;
                let use_dsa_sparse =
                    hoisted_sparse_ready && p0 + sub_m as i32 > SPARSE_PREFILL_MIN_POS;
                let use_fa2_q16 = !use_dsa_sparse
                    && sub_m >= 8
                    && (l.is_swa || p0 + sub_m as i32 <= 1024)
                    && (kv_q8_i != 0 || fp16_i != 0);
                let use_fa2_tc = !use_dsa_sparse
                    && !use_fa2_q16
                    && (l.is_swa || p0 + sub_m as i32 <= 512)
                    && l.nh >= 16
                    && (l.nh & 15) == 0
                    && (kv_q8_i != 0 || fp16_i != 0);

                let pair_dsa = if can_pair_dsa_cap
                    && s + 1 < n_subs
                    && !use_dsa_sparse
                    && !use_fa2_q16
                    && !use_fa2_tc
                {
                    let sub0_1 = g0 + (s + 1) * ATTN_SUBCHUNK;
                    let sub_m_1 = (g0 + gm - sub0_1).min(ATTN_SUBCHUNK);
                    let p0_1 = p0_all + sub0_1 as i32;
                    let sparse_1 =
                        hoisted_sparse_ready && p0_1 + sub_m_1 as i32 > SPARSE_PREFILL_MIN_POS;
                    let q16_1 = sub_m_1 >= 8
                        && p0_1 + sub_m_1 as i32 <= 1024
                        && (kv_q8_i != 0 || fp16_i != 0);
                    let tc_1 = !q16_1
                        && p0_1 + sub_m_1 as i32 <= 512
                        && l.nh >= 16
                        && (l.nh & 15) == 0
                        && (kv_q8_i != 0 || fp16_i != 0);
                    !sparse_1 && !q16_1 && !tc_1
                } else {
                    false
                };

                if pair_dsa {
                    let sub0_1 = g0 + (s + 1) * ATTN_SUBCHUNK;
                    let sub_m_1 = (g0 + gm - sub0_1).min(ATTN_SUBCHUNK);
                    let p0_1 = p0_all + sub0_1 as i32;
                    let pair_meta: [(usize, usize, i32, u64, u64, u64, u64); 2] = [
                        (
                            sub0,
                            sub_m,
                            p0,
                            q_f16_ptr,
                            m_state_ptr,
                            l_state_ptr,
                            self.d_ctx.as_device_ptr(),
                        ),
                        (
                            sub0_1,
                            sub_m_1,
                            p0_1,
                            q_f16_ptr + q_sub_bytes as u64,
                            m_state_ptr + ml_sub_bytes as u64,
                            l_state_ptr + ml_sub_bytes as u64,
                            self.d_ctx.as_device_ptr() + ctx_sub_bytes as u64,
                        ),
                    ];
                    for &(psub0, psub_m, _pp0, pq_out, _, _, _) in &pair_meta {
                        let pos_ptr = self.d_pos.as_device_ptr() + (psub0 * 4) as u64;
                        let phys_dsa_ptr = self.d_phys_dsa.as_device_ptr() + (psub0 * 4) as u64;
                        cb.gemm_strided_batched_f16_in(
                            CUBLAS_OP_T,
                            CUBLAS_OP_N,
                            l.q_b.n,
                            psub_m,
                            l.q_b.k,
                            1.0,
                            q_b_f16_ptr,
                            l.q_b.k,
                            0,
                            qr_f16_ptr + (psub0 * cfg.q_lora * 2) as u64,
                            l.q_b.k,
                            0,
                            0.0,
                            qb_f16_ptr,
                            CUDA_R_16F,
                            l.q_b.n,
                            0,
                            1,
                            &self.stream,
                        )?;
                        {
                            let (mut pkva, mut pnw, mut pc, mut psl, mut ppos) = (
                                self.d_kv_a.as_device_ptr() + (psub0 * 576 * 4) as u64,
                                l.kv_a_norm_ptr,
                                l.kv_cache_ptr,
                                phys_dsa_ptr,
                                pos_ptr,
                            );
                            let (mut m_i, mut th, mut eps) = (psub_m as i32, l.theta, cfg.rms_eps);
                            // SAFETY: kv_a slice and DSA KV cache slots stay within pre-allocated buffers.
                            unsafe {
                                let mut a: [*mut c_void; 8] = [
                                    &mut pkva as *mut _ as *mut c_void,
                                    &mut pnw as *mut _ as *mut c_void,
                                    &mut pc as *mut _ as *mut c_void,
                                    &mut psl as *mut _ as *mut c_void,
                                    &mut ppos as *mut _ as *mut c_void,
                                    &mut m_i as *mut _ as *mut c_void,
                                    &mut th as *mut _ as *mut c_void,
                                    &mut eps as *mut _ as *mut c_void,
                                ];
                                let f = if kv_q8_i != 0 {
                                    &self.kernels.k_kv_write_q8
                                } else {
                                    &self.kernels.k_kv_write_f16
                                };
                                f.launch(
                                    (psub_m as u32, 1, 1),
                                    (256, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut a,
                                )?;
                            }
                        }
                        cb.gemm_strided_batched_f16_in(
                            CUBLAS_OP_N,
                            CUBLAS_OP_N,
                            512,
                            psub_m,
                            192,
                            1.0,
                            kv_b_f16_ptr,
                            512,
                            (448 * 512) as i64,
                            qb_f16_ptr,
                            l.nh * 256,
                            256,
                            0.0,
                            self.d_qa.as_device_ptr(),
                            CUDA_R_32F,
                            l.nh * 576,
                            576,
                            l.nh,
                            &self.stream,
                        )?;
                        {
                            let (mut pqa, mut pqb, mut ppos, mut pqhm) =
                                (self.d_qa.as_device_ptr(), qb_f16_ptr, pos_ptr, pq_out);
                            let (mut m_i, mut nh_i, mut th, mut fr) =
                                (psub_m as i32, l.nh as i32, l.theta, fp16_i);
                            // SAFETY: d_qa, qb_f16_ptr, pos_ptr, and disjoint pq_out cover psub_m x l.nh queries.
                            unsafe {
                                let mut a: [*mut c_void; 8] = [
                                    &mut pqa as *mut _ as *mut c_void,
                                    &mut pqb as *mut _ as *mut c_void,
                                    &mut ppos as *mut _ as *mut c_void,
                                    &mut pqhm as *mut _ as *mut c_void,
                                    &mut m_i as *mut _ as *mut c_void,
                                    &mut nh_i as *mut _ as *mut c_void,
                                    &mut th as *mut _ as *mut c_void,
                                    &mut fr as *mut _ as *mut c_void,
                                ];
                                self.kernels.k_mla_pack_q_rope_from_f16.launch(
                                    (l.nh as u32, psub_m as u32, 1),
                                    (256, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut a,
                                )?;
                            }
                        }
                    }

                    for &(_, psub_m, _, _, pm_s, pl_s, pctx_s) in &pair_meta {
                        let (mut ps, mut pm, mut plst, mut pctx) =
                            (l.sinks_ptr, pm_s, pl_s, pctx_s);
                        let (mut nh_i, mut m_i) = (l.nh as i32, psub_m as i32);
                        // SAFETY: sinks and disjoint m/l/ctx halves cover l.nh x psub_m elements.
                        unsafe {
                            let mut a: [*mut c_void; 6] = [
                                &mut ps as *mut _ as *mut c_void,
                                &mut pm as *mut _ as *mut c_void,
                                &mut plst as *mut _ as *mut c_void,
                                &mut pctx as *mut _ as *mut c_void,
                                &mut nh_i as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                            ];
                            self.kernels.k_mla_init_state.launch(
                                (l.nh as u32, psub_m as u32, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut a,
                            )?;
                        }
                    }

                    let pos_max_1 = p0_1 + sub_m_1 as i32 - 1;
                    let mut tile_start = 0i32;
                    while tile_start <= pos_max_1 {
                        let k_len = ((pos_max_1 - tile_start + 1) as usize).min(PREFILL_K_BLK);
                        {
                            let (mut pc, mut pkt, mut pbt, mut pstg) = (
                                l.kv_cache_ptr,
                                k_tile_ptr,
                                self.d_block_tables.as_device_ptr(),
                                0u64,
                            );
                            let (
                                mut stg_p0,
                                mut sr_i,
                                mut mb_i,
                                mut bs_i,
                                mut swa_i,
                                mut win_i,
                                mut kq8_i,
                                mut ts_i,
                                mut kl_i,
                            ) = (
                                i32::MAX,
                                swa_ring,
                                max_blocks as i32,
                                KV_BLOCK_SIZE as i32,
                                0i32,
                                cfg.window as i32,
                                kv_q8_i,
                                tile_start,
                                k_len as i32,
                            );
                            // SAFETY: k_len <= PREFILL_K_BLK stays within k_tile_ptr and reserved DSA KV slots.
                            unsafe {
                                let mut a: [*mut c_void; 13] = [
                                    &mut pc as *mut _ as *mut c_void,
                                    &mut pkt as *mut _ as *mut c_void,
                                    &mut pbt as *mut _ as *mut c_void,
                                    &mut pstg as *mut _ as *mut c_void,
                                    &mut stg_p0 as *mut _ as *mut c_void,
                                    &mut sr_i as *mut _ as *mut c_void,
                                    &mut mb_i as *mut _ as *mut c_void,
                                    &mut bs_i as *mut _ as *mut c_void,
                                    &mut swa_i as *mut _ as *mut c_void,
                                    &mut win_i as *mut _ as *mut c_void,
                                    &mut kq8_i as *mut _ as *mut c_void,
                                    &mut ts_i as *mut _ as *mut c_void,
                                    &mut kl_i as *mut _ as *mut c_void,
                                ];
                                self.kernels.k_kv_gather_f16.launch(
                                    (k_len as u32, 1, 1),
                                    (256, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut a,
                                )?;
                            }
                        }

                        for &(_, psub_m, pp0, pq_s, pm_s, pl_s, pctx_s) in &pair_meta {
                            let p_pos_max = pp0 + psub_m as i32 - 1;
                            if tile_start > p_pos_max {
                                continue;
                            }
                            let k_len_s = ((p_pos_max - tile_start + 1) as usize).min(k_len);
                            let max_hc_tile = (pl.s_tile_cap_elems / (psub_m * k_len_s).max(1))
                                .min(pl.hc)
                                .max(1);
                            let mut h0 = 0usize;
                            while h0 < l.nh {
                                let hc = max_hc_tile.min(l.nh - h0);
                                cb.gemm_strided_batched_f16_in(
                                    CUBLAS_OP_T,
                                    CUBLAS_OP_N,
                                    k_len_s,
                                    hc * psub_m,
                                    576,
                                    0.0625,
                                    k_tile_ptr,
                                    576,
                                    0,
                                    pq_s + (h0 * psub_m * 576 * 2) as u64,
                                    576,
                                    0,
                                    0.0,
                                    s_tile_ptr,
                                    CUDA_R_32F,
                                    k_len_s,
                                    0,
                                    1,
                                    &self.stream,
                                )?;
                                {
                                    let (mut pst, mut ppt, mut pm, mut plst, mut ptc) = (
                                        s_tile_ptr,
                                        p_tile_ptr,
                                        pm_s,
                                        pl_s,
                                        tile_corr_ptr,
                                    );
                                    let (
                                        mut h0_i,
                                        mut hc_i,
                                        mut m_i,
                                        mut kl_i,
                                        mut ts_i,
                                        mut p0_i,
                                        mut swa_i,
                                        mut win_i,
                                    ) = (
                                        h0 as i32,
                                        hc as i32,
                                        psub_m as i32,
                                        k_len_s as i32,
                                        tile_start,
                                        pp0,
                                        0i32,
                                        cfg.window as i32,
                                    );
                                    // SAFETY: tile softmax pointers cover hc x psub_m x k_len_s within PrefillAttnLayout.
                                    unsafe {
                                        let mut a: [*mut c_void; 13] = [
                                            &mut pst as *mut _ as *mut c_void,
                                            &mut ppt as *mut _ as *mut c_void,
                                            &mut pm as *mut _ as *mut c_void,
                                            &mut plst as *mut _ as *mut c_void,
                                            &mut ptc as *mut _ as *mut c_void,
                                            &mut h0_i as *mut _ as *mut c_void,
                                            &mut hc_i as *mut _ as *mut c_void,
                                            &mut m_i as *mut _ as *mut c_void,
                                            &mut kl_i as *mut _ as *mut c_void,
                                            &mut ts_i as *mut _ as *mut c_void,
                                            &mut p0_i as *mut _ as *mut c_void,
                                            &mut swa_i as *mut _ as *mut c_void,
                                            &mut win_i as *mut _ as *mut c_void,
                                        ];
                                        self.kernels.k_mla_tile_softmax.launch(
                                            (hc as u32, psub_m as u32, 1),
                                            (256, 1, 1),
                                            0,
                                            &self.stream,
                                            &mut a,
                                        )?;
                                    }
                                }
                                cb.gemm_strided_batched_f16_in(
                                    CUBLAS_OP_N,
                                    CUBLAS_OP_N,
                                    512,
                                    hc * psub_m,
                                    k_len_s,
                                    1.0,
                                    k_tile_ptr,
                                    576,
                                    0,
                                    p_tile_ptr,
                                    k_len_s,
                                    0,
                                    0.0,
                                    ctx_tile_ptr,
                                    CUDA_R_32F,
                                    512,
                                    0,
                                    1,
                                    &self.stream,
                                )?;
                                {
                                    let (mut pctx, mut pct, mut ptc) =
                                        (pctx_s, ctx_tile_ptr, tile_corr_ptr);
                                    let (mut h0_i, mut hc_i, mut nh_i, mut m_i) =
                                        (h0 as i32, hc as i32, l.nh as i32, psub_m as i32);
                                    // SAFETY: disjoint pctx_s, ctx_tile_ptr, and tile_corr_ptr cover hc x psub_m x 512 elements.
                                    unsafe {
                                        let mut a: [*mut c_void; 7] = [
                                            &mut pctx as *mut _ as *mut c_void,
                                            &mut pct as *mut _ as *mut c_void,
                                            &mut ptc as *mut _ as *mut c_void,
                                            &mut h0_i as *mut _ as *mut c_void,
                                            &mut hc_i as *mut _ as *mut c_void,
                                            &mut nh_i as *mut _ as *mut c_void,
                                            &mut m_i as *mut _ as *mut c_void,
                                        ];
                                        self.kernels.k_mla_accum_ctx_tile.launch(
                                            (hc as u32, psub_m as u32, 1),
                                            (256, 1, 1),
                                            0,
                                            &self.stream,
                                            &mut a,
                                        )?;
                                    }
                                }
                                h0 += hc;
                            }
                        }
                        tile_start += PREFILL_K_BLK as i32;
                    }

                    for (k_idx, &(_, psub_m, _, pq_s, _, pl_s, pctx_s)) in
                        pair_meta.iter().enumerate()
                    {
                        {
                            let (mut pctx, mut plst, mut pcf) = (pctx_s, pl_s, pq_s);
                            let (mut nh_i, mut m_i, mut fr) = (l.nh as i32, psub_m as i32, fp16_i);
                            // SAFETY: disjoint pctx_s, pl_s, and pq_s cover l.nh x psub_m x 512 elements.
                            unsafe {
                                let mut a: [*mut c_void; 6] = [
                                    &mut pctx as *mut _ as *mut c_void,
                                    &mut plst as *mut _ as *mut c_void,
                                    &mut pcf as *mut _ as *mut c_void,
                                    &mut nh_i as *mut _ as *mut c_void,
                                    &mut m_i as *mut _ as *mut c_void,
                                    &mut fr as *mut _ as *mut c_void,
                                ];
                                self.kernels.k_mla_finalize_ctx_f16.launch(
                                    (l.nh as u32, psub_m as u32, 1),
                                    (256, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut a,
                                )?;
                            }
                        }
                        cb.gemm_strided_batched_f16_in(
                            CUBLAS_OP_T,
                            CUBLAS_OP_N,
                            256,
                            psub_m,
                            512,
                            1.0,
                            wv_ptr,
                            512,
                            (448 * 512) as i64,
                            pq_s,
                            l.nh * 512,
                            512,
                            0.0,
                            self.d_q_b.as_device_ptr(),
                            CUDA_R_32F,
                            l.nh * 256,
                            256,
                            l.nh,
                            &self.stream,
                        )?;
                        let s_cur = s + k_idx;
                        let (mut po, mut pg, mut pd) = (
                            self.d_q_b.as_device_ptr(),
                            gate_ptrs[s_cur],
                            o_f16_ptrs[s_cur],
                        );
                        let n4 = (psub_m * l.nh * 256) >> 2;
                        let (mut n4_i, mut fr) = (n4 as i32, fp16_i);
                        // SAFETY: d_q_b, gate_ptrs[s_cur], and disjoint o_f16_ptrs[s_cur] hold psub_m * l.nh * 256 elements.
                        unsafe {
                            let mut a: [*mut c_void; 5] = [
                                &mut po as *mut _ as *mut c_void,
                                &mut pg as *mut _ as *mut c_void,
                                &mut pd as *mut _ as *mut c_void,
                                &mut n4_i as *mut _ as *mut c_void,
                                &mut fr as *mut _ as *mut c_void,
                            ];
                            self.kernels.k_mul_sigmoid_gate_f16.launch(
                                (((n4 + 255) / 256) as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut a,
                            )?;
                        }
                    }
                    s += 2;
                    continue;
                }

                let pos_ptr = self.d_pos.as_device_ptr() + (sub0 * 4) as u64;
                let phys_dsa_ptr = self.d_phys_dsa.as_device_ptr() + (sub0 * 4) as u64;
                let phys_swa_ptr = self.d_phys_swa.as_device_ptr() + (sub0 * 4) as u64;
                let stage_swa = l.is_swa && (p0 + sub_m as i32 > cfg.window as i32);

                cb.gemm_strided_batched_f16_in(
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    l.q_b.n,
                    sub_m,
                    l.q_b.k,
                    1.0,
                    q_b_f16_ptr,
                    l.q_b.k,
                    0,
                    qr_f16_ptr + (sub0 * cfg.q_lora * 2) as u64,
                    l.q_b.k,
                    0,
                    0.0,
                    qb_f16_ptr,
                    CUDA_R_16F,
                    l.q_b.n,
                    0,
                    1,
                    &self.stream,
                )?;

                {
                    let (mut pkva, mut pnw, mut pc, mut psl, mut ppos) = (
                        self.d_kv_a.as_device_ptr() + (sub0 * 576 * 4) as u64,
                        l.kv_a_norm_ptr,
                        if stage_swa {
                            self.d_swa_stage.as_device_ptr()
                        } else {
                            l.kv_cache_ptr
                        },
                        if stage_swa {
                            self.d_swa_stage_slots.as_device_ptr()
                        } else if l.is_swa {
                            phys_swa_ptr
                        } else {
                            phys_dsa_ptr
                        },
                        pos_ptr,
                    );
                    let (mut m_i, mut th, mut eps) = (sub_m as i32, l.theta, cfg.rms_eps);
                    // SAFETY: kv_a slice and KV cache/stage slots stay within pre-allocated buffers.
                    unsafe {
                        let mut a: [*mut c_void; 8] = [
                            &mut pkva as *mut _ as *mut c_void,
                            &mut pnw as *mut _ as *mut c_void,
                            &mut pc as *mut _ as *mut c_void,
                            &mut psl as *mut _ as *mut c_void,
                            &mut ppos as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut th as *mut _ as *mut c_void,
                            &mut eps as *mut _ as *mut c_void,
                        ];
                        let f = if kv_q8_i != 0 {
                            &self.kernels.k_kv_write_q8
                        } else {
                            &self.kernels.k_kv_write_f16
                        };
                        f.launch((sub_m as u32, 1, 1), (256, 1, 1), 0, &self.stream, &mut a)?;
                    }
                }

                cb.gemm_strided_batched_f16_in(
                    CUBLAS_OP_N,
                    CUBLAS_OP_N,
                    512,
                    sub_m,
                    192,
                    1.0,
                    kv_b_f16_ptr,
                    512,
                    (448 * 512) as i64,
                    qb_f16_ptr,
                    l.nh * 256,
                    256,
                    0.0,
                    self.d_qa.as_device_ptr(),
                    CUDA_R_32F,
                    l.nh * 576,
                    576,
                    l.nh,
                    &self.stream,
                )?;

                {
                    let (mut pqa, mut pqb, mut ppos, mut pqhm) = (
                        self.d_qa.as_device_ptr(),
                        qb_f16_ptr,
                        pos_ptr,
                        q_f16_ptr,
                    );
                    let (mut m_i, mut nh_i, mut th, mut fr) =
                        (sub_m as i32, l.nh as i32, l.theta, fp16_i);
                    // SAFETY: d_qa, qb_f16_ptr, pos_ptr, and q_f16_ptr cover sub_m x l.nh queries.
                    unsafe {
                        let mut a: [*mut c_void; 8] = [
                            &mut pqa as *mut _ as *mut c_void,
                            &mut pqb as *mut _ as *mut c_void,
                            &mut ppos as *mut _ as *mut c_void,
                            &mut pqhm as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut nh_i as *mut _ as *mut c_void,
                            &mut th as *mut _ as *mut c_void,
                            &mut fr as *mut _ as *mut c_void,
                        ];
                        self.kernels.k_mla_pack_q_rope_from_f16.launch(
                            (l.nh as u32, sub_m as u32, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut a,
                        )?;
                    }
                }

                let sub_ctx_f16_ptr = if use_fa2_q16 || use_fa2_tc {
                    self.d_ctx.as_device_ptr()
                } else {
                    ctx_f16_ptr
                };
                let stage_opt_ptr = if stage_swa {
                    self.d_swa_stage.as_device_ptr()
                } else {
                    0u64
                };
                let stage_p0_i = if stage_swa { p0 } else { i32::MAX };
                if use_dsa_sparse {
                    let b0 = sub0 / 32;
                    let n_blks = (sub_m + 31) / 32;
                    self.launch_dsa_sparse_prefill_blocks(
                        cb,
                        &l,
                        q_f16_ptr,
                        k_tile_ptr,
                        s_tile_ptr,
                        p_tile_ptr,
                        ctx_tile_ptr,
                        m_state_ptr,
                        l_state_ptr,
                        tile_corr_ptr,
                        self.d_ctx.as_device_ptr(),
                        ctx_f16_ptr,
                        self.d_z_in.as_device_ptr(),
                        b0,
                        &hoisted_u_counts[b0..b0 + n_blks],
                        p0,
                        sub_m,
                        kv_q8_i,
                        fp16_i,
                    )?;
                } else if use_fa2_q16 || use_fa2_tc {
                    if use_fa2_q16 {
                        self.launch_mla_prefill_fa2_tc_q16(
                            q_f16_ptr,
                            l.kv_cache_ptr,
                            stage_opt_ptr,
                            l.sinks_ptr,
                            sub_ctx_f16_ptr,
                            self.d_block_tables.as_device_ptr(),
                            p0,
                            stage_p0_i,
                            swa_ring,
                            l.is_swa,
                            cfg.window,
                            kv_q8_i,
                            fp16_i,
                            l.nh,
                            sub_m,
                        )?;
                    } else {
                        self.launch_mla_prefill_fa2_tc(
                            q_f16_ptr,
                            l.kv_cache_ptr,
                            stage_opt_ptr,
                            l.sinks_ptr,
                            sub_ctx_f16_ptr,
                            self.d_block_tables.as_device_ptr(),
                            p0,
                            stage_p0_i,
                            swa_ring,
                            l.is_swa,
                            cfg.window,
                            kv_q8_i,
                            fp16_i,
                            l.nh,
                            sub_m,
                        )?;
                    }
                    if stage_swa {
                        let (mut pstg, mut pcache, mut pswa) = (
                            self.d_swa_stage.as_device_ptr(),
                            l.kv_cache_ptr,
                            phys_swa_ptr,
                        );
                        let (mut sm_i, mut sb_i) = (sub_m as i32, self.swa_slot_bytes as i32);
                        // SAFETY: d_swa_stage and target SWA KV slots cover sub_m * swa_slot_bytes.
                        unsafe {
                            let mut a: [*mut c_void; 5] = [
                                &mut pstg as *mut _ as *mut c_void,
                                &mut pcache as *mut _ as *mut c_void,
                                &mut pswa as *mut _ as *mut c_void,
                                &mut sm_i as *mut _ as *mut c_void,
                                &mut sb_i as *mut _ as *mut c_void,
                            ];
                            self.kernels.k_swa_commit_stage.launch(
                                (sub_m as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut a,
                            )?;
                        }
                    }
                } else {
                    {
                        let (mut ps, mut pm, mut plst, mut pctx) = (
                            l.sinks_ptr,
                            m_state_ptr,
                            l_state_ptr,
                            self.d_ctx.as_device_ptr(),
                        );
                        let (mut nh_i, mut m_i) = (l.nh as i32, sub_m as i32);
                        // SAFETY: sinks, workspace m/l states, and d_ctx cover l.nh x sub_m elements.
                        unsafe {
                            let mut a: [*mut c_void; 6] = [
                                &mut ps as *mut _ as *mut c_void,
                                &mut pm as *mut _ as *mut c_void,
                                &mut plst as *mut _ as *mut c_void,
                                &mut pctx as *mut _ as *mut c_void,
                                &mut nh_i as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                            ];
                            self.kernels.k_mla_init_state.launch(
                                (l.nh as u32, sub_m as u32, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut a,
                            )?;
                        }
                    }

                    let pos_max = p0 + sub_m as i32 - 1;
                    let lo_min = if l.is_swa {
                        (p0 + 1 - cfg.window as i32).max(0)
                    } else {
                        0
                    };
                    let mut tile_start = lo_min;
                    while tile_start <= pos_max {
                        let k_len = ((pos_max - tile_start + 1) as usize).min(PREFILL_K_BLK);
                        {
                            let (mut pc, mut pkt, mut pbt, mut pstg) = (
                                l.kv_cache_ptr,
                                k_tile_ptr,
                                self.d_block_tables.as_device_ptr(),
                                stage_opt_ptr,
                            );
                            let (
                                mut stg_p0,
                                mut sr_i,
                                mut mb_i,
                                mut bs_i,
                                mut swa_i,
                                mut win_i,
                                mut kq8_i,
                                mut ts_i,
                                mut kl_i,
                            ) = (
                                stage_p0_i,
                                swa_ring,
                                max_blocks as i32,
                                KV_BLOCK_SIZE as i32,
                                is_swa_i,
                                cfg.window as i32,
                                kv_q8_i,
                                tile_start,
                                k_len as i32,
                            );
                            // SAFETY: k_len <= PREFILL_K_BLK stays within k_tile_ptr and reserved KV slots.
                            unsafe {
                                let mut a: [*mut c_void; 13] = [
                                    &mut pc as *mut _ as *mut c_void,
                                    &mut pkt as *mut _ as *mut c_void,
                                    &mut pbt as *mut _ as *mut c_void,
                                    &mut pstg as *mut _ as *mut c_void,
                                    &mut stg_p0 as *mut _ as *mut c_void,
                                    &mut sr_i as *mut _ as *mut c_void,
                                    &mut mb_i as *mut _ as *mut c_void,
                                    &mut bs_i as *mut _ as *mut c_void,
                                    &mut swa_i as *mut _ as *mut c_void,
                                    &mut win_i as *mut _ as *mut c_void,
                                    &mut kq8_i as *mut _ as *mut c_void,
                                    &mut ts_i as *mut _ as *mut c_void,
                                    &mut kl_i as *mut _ as *mut c_void,
                                ];
                                self.kernels.k_kv_gather_f16.launch(
                                    (k_len as u32, 1, 1),
                                    (256, 1, 1),
                                    0,
                                    &self.stream,
                                    &mut a,
                                )?;
                            }
                        }

                        let max_hc_tile = (pl.s_tile_cap_elems / (sub_m * k_len).max(1))
                            .min(pl.hc)
                            .max(1);
                        let mut h0 = 0usize;
                        while h0 < l.nh {
                            let hc = max_hc_tile.min(l.nh - h0);
                            cb.gemm_strided_batched_f16_in(
                                CUBLAS_OP_T,
                                CUBLAS_OP_N,
                                k_len,
                                hc * sub_m,
                                576,
                                0.0625,
                                k_tile_ptr,
                                576,
                                0,
                                q_f16_ptr + (h0 * sub_m * 576 * 2) as u64,
                                576,
                                0,
                                0.0,
                                s_tile_ptr,
                                CUDA_R_32F,
                                k_len,
                                0,
                                1,
                                &self.stream,
                            )?;

                            {
                                let (mut pst, mut ppt, mut pm, mut plst, mut ptc) = (
                                    s_tile_ptr,
                                    p_tile_ptr,
                                    m_state_ptr,
                                    l_state_ptr,
                                    tile_corr_ptr,
                                );
                                let (
                                    mut h0_i,
                                    mut hc_i,
                                    mut m_i,
                                    mut kl_i,
                                    mut ts_i,
                                    mut p0_i,
                                    mut swa_i,
                                    mut win_i,
                                ) = (
                                    h0 as i32,
                                    hc as i32,
                                    sub_m as i32,
                                    k_len as i32,
                                    tile_start,
                                    p0,
                                    is_swa_i,
                                    cfg.window as i32,
                                );
                                // SAFETY: tile softmax pointers cover hc x sub_m x k_len within PrefillAttnLayout.
                                unsafe {
                                    let mut a: [*mut c_void; 13] = [
                                        &mut pst as *mut _ as *mut c_void,
                                        &mut ppt as *mut _ as *mut c_void,
                                        &mut pm as *mut _ as *mut c_void,
                                        &mut plst as *mut _ as *mut c_void,
                                        &mut ptc as *mut _ as *mut c_void,
                                        &mut h0_i as *mut _ as *mut c_void,
                                        &mut hc_i as *mut _ as *mut c_void,
                                        &mut m_i as *mut _ as *mut c_void,
                                        &mut kl_i as *mut _ as *mut c_void,
                                        &mut ts_i as *mut _ as *mut c_void,
                                        &mut p0_i as *mut _ as *mut c_void,
                                        &mut swa_i as *mut _ as *mut c_void,
                                        &mut win_i as *mut _ as *mut c_void,
                                    ];
                                    self.kernels.k_mla_tile_softmax.launch(
                                        (hc as u32, sub_m as u32, 1),
                                        (256, 1, 1),
                                        0,
                                        &self.stream,
                                        &mut a,
                                    )?;
                                }
                            }

                            cb.gemm_strided_batched_f16_in(
                                CUBLAS_OP_N,
                                CUBLAS_OP_N,
                                512,
                                hc * sub_m,
                                k_len,
                                1.0,
                                k_tile_ptr,
                                576,
                                0,
                                p_tile_ptr,
                                k_len,
                                0,
                                0.0,
                                ctx_tile_ptr,
                                CUDA_R_32F,
                                512,
                                0,
                                1,
                                &self.stream,
                            )?;

                            {
                                let (mut pctx, mut pct, mut ptc) =
                                    (self.d_ctx.as_device_ptr(), ctx_tile_ptr, tile_corr_ptr);
                                let (mut h0_i, mut hc_i, mut nh_i, mut m_i) =
                                    (h0 as i32, hc as i32, l.nh as i32, sub_m as i32);
                                // SAFETY: d_ctx, ctx_tile_ptr, and tile_corr_ptr cover hc x sub_m x 512 elements.
                                unsafe {
                                    let mut a: [*mut c_void; 7] = [
                                        &mut pctx as *mut _ as *mut c_void,
                                        &mut pct as *mut _ as *mut c_void,
                                        &mut ptc as *mut _ as *mut c_void,
                                        &mut h0_i as *mut _ as *mut c_void,
                                        &mut hc_i as *mut _ as *mut c_void,
                                        &mut nh_i as *mut _ as *mut c_void,
                                        &mut m_i as *mut _ as *mut c_void,
                                    ];
                                    self.kernels.k_mla_accum_ctx_tile.launch(
                                        (hc as u32, sub_m as u32, 1),
                                        (256, 1, 1),
                                        0,
                                        &self.stream,
                                        &mut a,
                                    )?;
                                }
                            }

                            h0 += hc;
                        }
                        tile_start += PREFILL_K_BLK as i32;
                    }

                    if stage_swa {
                        let (mut pstg, mut pcache, mut pswa) = (
                            self.d_swa_stage.as_device_ptr(),
                            l.kv_cache_ptr,
                            phys_swa_ptr,
                        );
                        let (mut sm_i, mut sb_i) = (sub_m as i32, self.swa_slot_bytes as i32);
                        // SAFETY: d_swa_stage and target SWA KV slots cover sub_m * swa_slot_bytes.
                        unsafe {
                            let mut a: [*mut c_void; 5] = [
                                &mut pstg as *mut _ as *mut c_void,
                                &mut pcache as *mut _ as *mut c_void,
                                &mut pswa as *mut _ as *mut c_void,
                                &mut sm_i as *mut _ as *mut c_void,
                                &mut sb_i as *mut _ as *mut c_void,
                            ];
                            self.kernels.k_swa_commit_stage.launch(
                                (sub_m as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut a,
                            )?;
                        }
                    }

                    {
                        let (mut pctx, mut plst, mut pcf) =
                            (self.d_ctx.as_device_ptr(), l_state_ptr, ctx_f16_ptr);
                        let (mut nh_i, mut m_i, mut fr) = (l.nh as i32, sub_m as i32, fp16_i);
                        // SAFETY: d_ctx, l_state_ptr, and ctx_f16_ptr cover l.nh x sub_m x 512 elements.
                        unsafe {
                            let mut a: [*mut c_void; 6] = [
                                &mut pctx as *mut _ as *mut c_void,
                                &mut plst as *mut _ as *mut c_void,
                                &mut pcf as *mut _ as *mut c_void,
                                &mut nh_i as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                                &mut fr as *mut _ as *mut c_void,
                            ];
                            self.kernels.k_mla_finalize_ctx_f16.launch(
                                (l.nh as u32, sub_m as u32, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut a,
                            )?;
                        }
                    }
                }

                cb.gemm_strided_batched_f16_in(
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    256,
                    sub_m,
                    512,
                    1.0,
                    wv_ptr,
                    512,
                    (448 * 512) as i64,
                    sub_ctx_f16_ptr,
                    l.nh * 512,
                    512,
                    0.0,
                    self.d_q_b.as_device_ptr(),
                    CUDA_R_32F,
                    l.nh * 256,
                    256,
                    l.nh,
                    &self.stream,
                )?;

                if use_dsa8 || (s & 1) == 1 {
                    let (mut po, mut pg, mut pd) =
                        (self.d_q_b.as_device_ptr(), gate_ptrs[s], o_f16_ptrs[s]);
                    let n4 = (sub_m * l.nh * 256) >> 2;
                    let (mut n4_i, mut fr) = (n4 as i32, fp16_i);
                    // SAFETY: d_q_b, gate_ptrs[s], and disjoint o_f16_ptrs[s] hold sub_m * l.nh * 256 elements.
                    unsafe {
                        let mut a: [*mut c_void; 5] = [
                            &mut po as *mut _ as *mut c_void,
                            &mut pg as *mut _ as *mut c_void,
                            &mut pd as *mut _ as *mut c_void,
                            &mut n4_i as *mut _ as *mut c_void,
                            &mut fr as *mut _ as *mut c_void,
                        ];
                        self.kernels.k_mul_sigmoid_gate_f16.launch(
                            (((n4 + 255) / 256) as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut a,
                        )?;
                    }
                } else {
                    {
                        let (mut po, mut pg) = (self.d_q_b.as_device_ptr(), gate_ptrs[s]);
                        let (mut n_el, mut fr) = ((sub_m * l.nh * 256) as i32, fp16_i);
                        // SAFETY: d_q_b and gate_ptrs[s] hold sub_m * l.nh * 256 elements within allocated buffers.
                        unsafe {
                            let mut a: [*mut c_void; 4] = [
                                &mut po as *mut _ as *mut c_void,
                                &mut pg as *mut _ as *mut c_void,
                                &mut n_el as *mut _ as *mut c_void,
                                &mut fr as *mut _ as *mut c_void,
                            ];
                            self.kernels.k_mul_sigmoid_gate.launch(
                                (((n_el as usize + 255) / 256) as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut a,
                            )?;
                        }
                    }
                    self.f32_to_f16_range(
                        self.d_q_b.as_device_ptr(),
                        o_f16_ptrs[s],
                        sub_m * l.nh * 256,
                    )?;
                }
                s += 1;
            }

            let mut o_slices = [(0u64, 0u64, 0usize); 2];
            let mut n_o_slices = 0usize;
            if use_dsa8 {
                let m_o0 = gm.min(6 * ATTN_SUBCHUNK);
                o_slices[n_o_slices] = (
                    self.d_cur.as_device_ptr(),
                    self.d_f3m.as_device_ptr(),
                    m_o0,
                );
                n_o_slices += 1;
                let m_o1 = gm.saturating_sub(6 * ATTN_SUBCHUNK);
                if m_o1 > 0 {
                    o_slices[n_o_slices] = (
                        self.d_gate.as_device_ptr(),
                        self.d_f3m.as_device_ptr()
                            + (6 * ATTN_SUBCHUNK * cfg.hidden * 4) as u64,
                        m_o1,
                    );
                    n_o_slices += 1;
                }
            } else {
                let m01 = gm.min(2 * ATTN_SUBCHUNK);
                o_slices[n_o_slices] = (
                    self.d_gate.as_device_ptr(),
                    self.d_f3m.as_device_ptr(),
                    m01,
                );
                n_o_slices += 1;
                let m23 = gm.saturating_sub(2 * ATTN_SUBCHUNK);
                if m23 > 0 {
                    o_slices[n_o_slices] = (
                        self.d_y_pairs.as_device_ptr(),
                        self.d_f3m.as_device_ptr()
                            + (2 * ATTN_SUBCHUNK * cfg.hidden * 4) as u64,
                        m23,
                    );
                    n_o_slices += 1;
                }
            }
            self.gemm_f16_tn_f32_slices(
                cb,
                l.o_proj.dev_ptr,
                l.o_proj.format,
                l.o_proj.n,
                l.o_proj.k,
                &o_slices[..n_o_slices],
            )?;
            self.launch_hc_post_slice(
                self.d_f3m.as_device_ptr(),
                0,
                l.post_proj_norm_ptr,
                g0,
                gm,
            )?;

            g0 += gm;
        }

        if il == 0 {
            self.launch_hc_pre_slice(&l.mlp_hc, self.d_x.as_device_ptr(), 8, 0, m)?;
            let g_t = l
                .dense_gate
                .as_ref()
                .ok_or_else(|| "missing layer 0 dense_gate".to_string())?;
            let u_t = l
                .dense_up
                .as_ref()
                .ok_or_else(|| "missing layer 0 dense_up".to_string())?;
            let d_t = l
                .dense_down
                .as_ref()
                .ok_or_else(|| "missing layer 0 dense_down".to_string())?;
            let inter0 = g_t.n;
            let mut sub0 = 0usize;
            while sub0 < m {
                let sub_m = (m - sub0).min(ATTN_SUBCHUNK);
                let x_cur = self.d_cur.as_device_ptr() + (sub0 * cfg.hidden * 4) as u64;
                let prep_mlp = self.prepare_linear_input(x_cur, sub_m, g_t.k, hi)?;
                self.trunk_linear_prepared_t(
                    prep_mlp,
                    g_t,
                    x_cur,
                    self.mlp_g_ptr(),
                    sub_m,
                    hi,
                )?;
                self.trunk_linear_prepared_t(
                    prep_mlp,
                    u_t,
                    x_cur,
                    self.mlp_u_ptr(),
                    sub_m,
                    hi,
                )?;
                let mut n_sw = (sub_m * inter0) as i32;
                let (mut pg, mut pu, mut ph) =
                    (self.mlp_g_ptr(), self.mlp_u_ptr(), self.mlp_h_ptr());
                // SAFETY: aliased mlp_{g,u,h} buffers hold at least sub_m * inter0 elements.
                unsafe {
                    let mut a: [*mut c_void; 4] = [
                        &mut pg as *mut _ as *mut c_void,
                        &mut pu as *mut _ as *mut c_void,
                        &mut ph as *mut _ as *mut c_void,
                        &mut n_sw as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_swiglu_unclamped.launch(
                        (((sub_m * inter0 + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
                self.trunk_linear_t(d_t, self.mlp_h_ptr(), self.f2_ptr(), sub_m, hi)?;
                self.launch_hc_post_slice(
                    self.f2_ptr(),
                    0,
                    l.dense_post_norm_ptr,
                    sub0,
                    sub_m,
                )?;
                sub0 += sub_m;
            }
        } else {
            if (cfg.hidden & 3) == 0 {
                self.launch_hc_pre_f16(&l.mlp_hc, self.d_x.as_device_ptr(), 8, cur_f16_ptr, m)?;
            } else {
                self.launch_hc_pre_slice(&l.mlp_hc, self.d_x.as_device_ptr(), 8, 0, m)?;
                self.f32_to_f16_range(self.d_cur.as_device_ptr(), cur_f16_ptr, m * cfg.hidden)?;
            }
            let rg_t = l
                .router_gate
                .as_ref()
                .ok_or_else(|| format!("missing router_gate on layer {il}"))?;
            let rd_t = l
                .routed_down
                .as_ref()
                .ok_or_else(|| format!("missing routed_down on layer {il}"))?;
            self.dequant_weight_to_f16(rg_t.dev_ptr, rg_t.format, rg_t.n, rg_t.k)?;
            cb.gemm_f16_tn_f32(
                self.d_w_f16.as_device_ptr(),
                cur_f16_ptr,
                self.mlp_g_ptr(),
                m,
                rg_t.n,
                rg_t.k,
                &self.stream,
            )?;
            self.dequant_weight_to_f16(rd_t.dev_ptr, rd_t.format, rd_t.n, rd_t.k)?;
            cb.gemm_f16_tn_f32(
                self.d_w_f16.as_device_ptr(),
                cur_f16_ptr,
                self.d_z_in.as_device_ptr(),
                m,
                rd_t.n,
                rd_t.k,
                &self.stream,
            )?;
            {
                let (mut plg, mut pb, mut pidx, mut pw) = (
                    self.mlp_g_ptr(),
                    l.router_bias_ptr,
                    self.d_eids.as_device_ptr(),
                    self.d_ew.as_device_ptr(),
                );
                let (mut e_i, mut k_i, mut sc, mut m_i) =
                    (HY4_E as i32, HY4_TOPK as i32, cfg.routed_scale, m as i32);
                // SAFETY: d_mlp_g, router_bias, d_eids, and d_ew cover m tokens within allocated buffers.
                unsafe {
                    let mut a: [*mut c_void; 8] = [
                        &mut plg as *mut _ as *mut c_void,
                        &mut pb as *mut _ as *mut c_void,
                        &mut pidx as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut e_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut sc as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_router_topk.launch(
                        (m as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn launch_layer_part_b_shared_hoisted(
        &self,
        il: usize,
        m: usize,
    ) -> Result<(), String> {
        let cb = self
            .cublas
            .as_ref()
            .ok_or_else(|| "cublas required for hoisted shared MLP".to_string())?;
        let l = &self.layers[il];
        let sg = l
            .sh_gate
            .as_ref()
            .ok_or_else(|| format!("missing sh_gate on layer {il}"))?;
        let su = l
            .sh_up
            .as_ref()
            .ok_or_else(|| format!("missing sh_up on layer {il}"))?;
        let sd = l
            .sh_down
            .as_ref()
            .ok_or_else(|| format!("missing sh_down on layer {il}"))?;
        let cur_f16_ptr = self.d_z_cpu.as_device_ptr();
        self.dequant_weight_to_f16(sg.dev_ptr, sg.format, sg.n, sg.k)?;
        cb.gemm_f16_tn_f32(
            self.d_w_f16.as_device_ptr(),
            cur_f16_ptr,
            self.mlp_g_ptr(),
            m,
            sg.n,
            sg.k,
            &self.stream,
        )?;
        self.dequant_weight_to_f16(su.dev_ptr, su.format, su.n, su.k)?;
        cb.gemm_f16_tn_f32(
            self.d_w_f16.as_device_ptr(),
            cur_f16_ptr,
            self.mlp_u_ptr(),
            m,
            su.n,
            su.k,
            &self.stream,
        )?;
        {
            let n4 = (m * HY4_D) >> 2;
            let mut n4_i = n4 as i32;
            let (mut pg, mut pu, mut ph) =
                (self.mlp_g_ptr(), self.mlp_u_ptr(), self.d_x_f16.as_device_ptr());
            // SAFETY: d_mlp_g, d_mlp_u, and d_x_f16 hold at least m * HY4_D elements.
            unsafe {
                let mut a: [*mut c_void; 4] = [
                    &mut pg as *mut _ as *mut c_void,
                    &mut pu as *mut _ as *mut c_void,
                    &mut ph as *mut _ as *mut c_void,
                    &mut n4_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_swiglu_unclamped_f16.launch(
                    (((n4 + 255) / 256) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }
        self.dequant_weight_to_f16(sd.dev_ptr, sd.format, sd.n, sd.k)?;
        cb.gemm_f16_tn_f32(
            self.d_w_f16.as_device_ptr(),
            self.d_x_f16.as_device_ptr(),
            self.d_f3m.as_device_ptr(),
            m,
            sd.n,
            sd.k,
            &self.stream,
        )
    }

    pub(super) fn launch_layer_part_c_hoisted(
        &self,
        il: usize,
        m: usize,
    ) -> Result<(), String> {
        let cb = self
            .cublas
            .as_ref()
            .ok_or_else(|| "cublas required for hoisted routed_up".to_string())?;
        let l_routed_up = self.layers[il]
            .routed_up
            .ok_or_else(|| format!("missing routed_up on layer {il}"))?;
        let l_comb_norm = self.layers[il].combine_norm_ptr;
        self.f32_to_f16_range(
            self.d_z_out.as_device_ptr(),
            self.d_x_f16.as_device_ptr(),
            m * HY4_D,
        )?;
        self.dequant_weight_to_f16(
            l_routed_up.dev_ptr,
            l_routed_up.format,
            l_routed_up.n,
            l_routed_up.k,
        )?;
        cb.gemm_f16_tn_f32(
            self.d_w_f16.as_device_ptr(),
            self.d_x_f16.as_device_ptr(),
            self.d_cur.as_device_ptr(),
            m,
            l_routed_up.n,
            l_routed_up.k,
            &self.stream,
        )?;
        self.launch_hc_post_slice(
            self.d_cur.as_device_ptr(),
            self.d_f3m.as_device_ptr(),
            l_comb_norm,
            0,
            m,
        )
    }

    pub(super) fn launch_head_full(
        &self,
        x_dptr: u64,
        n_rows: usize,
        hi: bool,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        if n_rows <= 8
            && cfg.hidden == 3072
            && self.head.lm_head.format != WeightFormat::F32
            && self.head.lm_head.k == 3072
            && n_rows * 3072 * 2 <= self.d_q12.bytes()
        {
            let cur_out_opt = if self.dfly.is_some() {
                self.d_cur.as_device_ptr()
            } else {
                0u64
            };
            self.launch_hc_pre_q8_slice(
                &self.head.hc_head,
                x_dptr,
                4,
                0,
                n_rows,
                cur_out_opt,
                hi,
            )?;
            return self.launch_gemv_q8_prepared(
                self.head.lm_head.dev_ptr,
                self.head.lm_head.format,
                self.head.lm_head.n,
                self.head.lm_head.k,
                self.logits_ptr(),
                n_rows,
                hi,
            );
        }
        self.launch_hc_pre_t(&self.head.hc_head, x_dptr, 4, n_rows)?;
        self.trunk_linear_t(
            &self.head.lm_head,
            self.d_cur.as_device_ptr(),
            self.logits_ptr(),
            n_rows,
            hi,
        )
    }

    pub fn forward_sequence_parity(
        &mut self,
        tokens: &[i32],
        seq_state: &mut SeqKvState,
        tok_history: &mut Vec<i32>,
    ) -> Result<Vec<f32>, String> {
        let mut last_logits = Vec::new();
        let mut off = 0usize;
        while off < tokens.len() {
            let p0 = tok_history.len();
            let chunk = (tokens.len() - off).min(self.prefill_chunk).max(1);
            let tok_slice = &tokens[off..off + chunk];
            let slots = self.kv_pool.reserve_positions(seq_state, chunk)?;
            let mut positions = Vec::with_capacity(chunk);
            let mut histories_owned = Vec::with_capacity(chunk);
            for i in 0..chunk {
                tok_history.push(tok_slice[i]);
                positions.push((p0 + i) as i32);
                histories_owned.push(tok_history.clone());
            }
            let hist_refs: Vec<&[i32]> = histories_owned.iter().map(|v| v.as_slice()).collect();
            let seq_refs = vec![&*seq_state; chunk];
            let emit_last = [chunk - 1];
            let logit_rows: &[usize] = if off + chunk == tokens.len() {
                &emit_last
            } else {
                &[]
            };
            let step = BatchTokenStep {
                tokens: tok_slice,
                positions: &positions,
                tok_histories: &hist_refs,
                seq_states: &seq_refs,
                phys_slots: &slots,
                logit_rows,
            };
            last_logits = self.step_batch(&step)?;
            off += chunk;
        }
        Ok(last_logits)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_hc_pre_q8_slice(
        &self,
        hc: &HcTriple,
        x_base_dptr: u64,
        nout: usize,
        sub0: usize,
        sub_m: usize,
        cur_out_opt: u64,
        hi: bool,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        assert!(
            sub_m <= MAX_LOGIT_ROWS
                && cfg.hidden == 3072
                && (nout == 4 || nout == 8)
                && sub_m * cfg.hidden * 2 <= self.d_q12.bytes(),
            "hc_pre_q8 bounds exceeded sub_m={sub_m} hid={} nout={nout}",
            cfg.hidden
        );
        let (want_splits, cap_m) = if sub_m <= 8 {
            (24usize, 8usize)
        } else {
            (HC_PRE_SPLITS, MAX_LOGIT_ROWS)
        };
        let max_splits = self.d_hc_partials.bytes() / (cap_m * 9 * 4);
        let splits = want_splits.min(max_splits).max(1);
        let px_off = (sub0 * cfg.hc_mult * cfg.hidden * 4) as u64;
        let (mut px, mut pfn, mut psc, mut pbs, mut pnw) = (
            x_base_dptr + px_off,
            hc.fn_ptr,
            hc.scale_ptr,
            hc.base_ptr,
            hc.norm_ptr,
        );
        let (mut ppart, mut pcur_opt, mut ppost, mut pq12, mut pds4) = (
            self.d_hc_partials.as_device_ptr(),
            cur_out_opt,
            self.d_post.as_device_ptr() + (sub0 * cfg.hc_mult * 4) as u64,
            self.d_q12.as_device_ptr(),
            self.d_ds4.as_device_ptr(),
        );
        let (mut hid_i, mut nout_i, mut splits_i) = (cfg.hidden as i32, nout as i32, splits as i32);
        let (mut re, mut he, mut hm) = (cfg.rms_eps, cfg.hc_eps, cfg.hc_mag);
        let mut hi_i = if hi { 1i32 } else { 0i32 };
        // SAFETY: HC weight pointers, d_hc_partials, d_q12, d_ds4, and sub0..sub0+sub_m slices stay within allocated device buffers.
        unsafe {
            let mut a_dot: [*mut c_void; 6] = [
                &mut px as *mut _ as *mut c_void,
                &mut pfn as *mut _ as *mut c_void,
                &mut ppart as *mut _ as *mut c_void,
                &mut hid_i as *mut _ as *mut c_void,
                &mut nout_i as *mut _ as *mut c_void,
                &mut splits_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_hc_pre_dot_split.launch(
                (splits as u32, sub_m as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a_dot,
            )?;
            let mut a_fin: [*mut c_void; 16] = [
                &mut px as *mut _ as *mut c_void,
                &mut ppart as *mut _ as *mut c_void,
                &mut psc as *mut _ as *mut c_void,
                &mut pbs as *mut _ as *mut c_void,
                &mut pnw as *mut _ as *mut c_void,
                &mut pcur_opt as *mut _ as *mut c_void,
                &mut ppost as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut hid_i as *mut _ as *mut c_void,
                &mut nout_i as *mut _ as *mut c_void,
                &mut splits_i as *mut _ as *mut c_void,
                &mut re as *mut _ as *mut c_void,
                &mut he as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_hc_pre_finish_q8.launch(
                (sub_m as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a_fin,
            )
        }
    }

    pub(super) fn launch_hc_pre_f16(
        &self,
        hc: &HcTriple,
        x_base_dptr: u64,
        nout: usize,
        cur_f16_dptr: u64,
        m: usize,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let (mut px, mut pfn, mut psc, mut pbs, mut pnw) = (
            x_base_dptr,
            hc.fn_ptr,
            hc.scale_ptr,
            hc.base_ptr,
            hc.norm_ptr,
        );
        let (mut pcur, mut ppost) = (cur_f16_dptr, self.d_post.as_device_ptr());
        let (mut hid_i, mut nout_i) = (cfg.hidden as i32, nout as i32);
        let (mut re, mut he, mut hm) = (cfg.rms_eps, cfg.hc_eps, cfg.hc_mag);
        // SAFETY: HC weight pointers, cur_f16_dptr, and d_post cover m tokens within allocated device buffers.
        unsafe {
            let mut a: [*mut c_void; 12] = [
                &mut px as *mut _ as *mut c_void,
                &mut pfn as *mut _ as *mut c_void,
                &mut psc as *mut _ as *mut c_void,
                &mut pbs as *mut _ as *mut c_void,
                &mut pnw as *mut _ as *mut c_void,
                &mut pcur as *mut _ as *mut c_void,
                &mut ppost as *mut _ as *mut c_void,
                &mut hid_i as *mut _ as *mut c_void,
                &mut nout_i as *mut _ as *mut c_void,
                &mut re as *mut _ as *mut c_void,
                &mut he as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.kernels.k_hc_pre_f16.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_rmsnorm_q8(
        &self,
        x_dptr: u64,
        w_opt: u64,
        out_f32_opt: u64,
        d: usize,
        m: usize,
        eps: f32,
        fp16_i: i32,
        hi: bool,
    ) -> Result<(), String> {
        let (mut px, mut pw, mut pout, mut pq12, mut pds4) = (
            x_dptr,
            w_opt,
            out_f32_opt,
            self.d_q12.as_device_ptr(),
            self.d_ds4.as_device_ptr(),
        );
        let (mut d_i, mut m_i, mut eps_v, mut fr, mut hi_i) = (
            d as i32,
            m as i32,
            eps,
            fp16_i,
            if hi { 1i32 } else { 0i32 },
        );
        // SAFETY: x_dptr, optional w/out, and packed Q8 scratch cover m rows of d elements (d divisible by 64).
        unsafe {
            let mut a: [*mut c_void; 10] = [
                &mut px as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut pout as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut eps_v as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_rmsnorm_q8.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_mla_paged_attn_tc(
        &self,
        qa_dptr: u64,
        cache_dptr: u64,
        sinks_dptr: u64,
        ctx_dptr: u64,
        bt_dptr: u64,
        seq_lens_dptr: u64,
        max_blocks: usize,
        is_swa: bool,
        window: usize,
        kv_q8_i: i32,
        fp16_i: i32,
        nh: usize,
        m: usize,
        want_splits: usize,
    ) -> Result<(), String> {
        let align256 = |n: usize| (n + 255) & !255;
        let mut split_kv = want_splits.clamp(1, 32);
        let mut part_acc_ptr = 0u64;
        let mut part_m_ptr = 0u64;
        let mut part_l_ptr = 0u64;
        if split_kv > 1 {
            let cap_slots = 8usize.max(m) * nh * split_kv;
            let cap_need = align256(cap_slots * 512 * 4) + 2 * align256(cap_slots * 4);
            let slots = m * nh * split_kv;
            let acc_bytes = align256(slots * 512 * 4);
            let ml_bytes = align256(slots * 4);
            if cap_need <= self.d_kv_b_f32.bytes() {
                let base = self.d_kv_b_f32.as_device_ptr();
                part_acc_ptr = base;
                part_m_ptr = base + acc_bytes as u64;
                part_l_ptr = part_m_ptr + ml_bytes as u64;
            } else {
                split_kv = 1;
            }
        }
        let (mut pqa, mut pc, mut ps, mut pctx) = (qa_dptr, cache_dptr, sinks_dptr, ctx_dptr);
        let (mut pacc, mut pm, mut pl) = (part_acc_ptr, part_m_ptr, part_l_ptr);
        let (mut pbt, mut psl) = (bt_dptr, seq_lens_dptr);
        let (
            mut mb_i,
            mut bs_i,
            mut swa_i,
            mut win_i,
            mut kq8_i,
            mut fr,
            mut nh_i,
            mut m_i,
            mut skv_i,
        ) = (
            max_blocks as i32,
            KV_BLOCK_SIZE as i32,
            if is_swa { 1i32 } else { 0i32 },
            window as i32,
            kv_q8_i,
            fp16_i,
            nh as i32,
            m as i32,
            split_kv as i32,
        );
        // SAFETY: paged attention inputs, outputs, and optional split-KV partial buffers stay within allocated device memory.
        unsafe {
            let mut a: [*mut c_void; 18] = [
                &mut pqa as *mut _ as *mut c_void,
                &mut pc as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut pctx as *mut _ as *mut c_void,
                &mut pacc as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut pl as *mut _ as *mut c_void,
                &mut pbt as *mut _ as *mut c_void,
                &mut psl as *mut _ as *mut c_void,
                &mut mb_i as *mut _ as *mut c_void,
                &mut bs_i as *mut _ as *mut c_void,
                &mut swa_i as *mut _ as *mut c_void,
                &mut win_i as *mut _ as *mut c_void,
                &mut kq8_i as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut skv_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_mla_paged_attn_tc_split.launch(
                (((nh + 15) / 16) as u32, split_kv as u32, m as u32),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )?;
            if split_kv > 1 {
                let mut ar: [*mut c_void; 8] = [
                    &mut pacc as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pl as *mut _ as *mut c_void,
                    &mut pctx as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut skv_i as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels.k_mla_paged_attn_tc_reduce.launch(
                    (nh as u32, m as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut ar,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_mla_vup_gate_sk_dp4a(
        &self,
        ctx_dptr: u64,
        kv_b_dptr: u64,
        gate_dptr: u64,
        o_out_opt: u64,
        q12_out_opt: u64,
        ds4_out_opt: u64,
        nh: usize,
        m: usize,
        fp16_i: i32,
        code_id: i32,
        is_soa8: bool,
        hi_in: bool,
        hi_out: bool,
    ) -> Result<(), String> {
        let (mut pctx, mut pkvb, mut pgate, mut pout, mut pq12, mut pds4) = (
            ctx_dptr,
            kv_b_dptr,
            gate_dptr,
            o_out_opt,
            q12_out_opt,
            ds4_out_opt,
        );
        let (mut nh_i, mut m_i, mut fr, mut cid, mut soa_i, mut hi_in_i, mut hi_out_i) = (
            nh as i32,
            m as i32,
            fp16_i,
            code_id,
            if is_soa8 { 1i32 } else { 0i32 },
            if hi_in { 1i32 } else { 0i32 },
            if hi_out { 1i32 } else { 0i32 },
        );
        // SAFETY: ctx, kv_b, gate, and optional o_out / Q8 outputs stay within allocated device buffers for m <= 8.
        unsafe {
            let mut a: [*mut c_void; 13] = [
                &mut pctx as *mut _ as *mut c_void,
                &mut pkvb as *mut _ as *mut c_void,
                &mut pgate as *mut _ as *mut c_void,
                &mut pout as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut cid as *mut _ as *mut c_void,
                &mut soa_i as *mut _ as *mut c_void,
                &mut hi_in_i as *mut _ as *mut c_void,
                &mut hi_out_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_mla_vup_gate_sk_dp4a.launch(
                (4, nh as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(dead_code)]
    pub(super) fn repack_sk_soa8_oop(
        &self,
        src_dptr: u64,
        dst_dptr: u64,
        format: WeightFormat,
        n: usize,
        k: usize,
    ) -> Result<(), String> {
        assert!((n & 7) == 0 && (k & 255) == 0, "SoA8 requires N%8==0 and K%256==0");
        let cid = weight_fmt_to_sk(format)? as i32;
        let (mut ps, mut pd) = (src_dptr, dst_dptr);
        let (mut n_i, mut k_i, mut cid_i) = (n as i32, k as i32, cid);
        // SAFETY: src_dptr and disjoint dst_dptr hold N x K S_K weights.
        unsafe {
            let mut a: [*mut c_void; 5] = [
                &mut ps as *mut _ as *mut c_void,
                &mut pd as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut cid_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_repack_sk_soa8_oop.launch(
                ((n / 8) as u32, (k / 256) as u32, 1),
                (64, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(dead_code)]
    pub(super) fn repack_kvb_oop(
        &self,
        src_dptr: u64,
        dst_dptr: u64,
        nh: usize,
        code_id: i32,
    ) -> Result<(), String> {
        let (mut ps, mut pd) = (src_dptr, dst_dptr);
        let (mut nh_i, mut cid_i) = (nh as i32, code_id);
        // SAFETY: src_dptr and disjoint dst_dptr hold NH x 448 x 512 S_K kv_b weights.
        unsafe {
            let mut a: [*mut c_void; 4] = [
                &mut ps as *mut _ as *mut c_void,
                &mut pd as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void,
                &mut cid_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_repack_kvb_oop.launch(
                (nh as u32, 34, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(dead_code)]
    pub(super) fn dequant_weight_soa8_to_f16_at(
        &self,
        w_dptr: u64,
        format: WeightFormat,
        n: usize,
        k: usize,
        dst_dptr: u64,
    ) -> Result<(), String> {
        assert!((n & 7) == 0 && (k & 255) == 0);
        let cid = weight_fmt_to_sk(format)? as i32;
        let (mut pw, mut po) = (w_dptr, dst_dptr);
        let (mut n_i, mut k_i, mut cid_i) = (n as i32, k as i32, cid);
        let grid = (((n >> 3) * (k >> 8)) as u32).max(1);
        // SAFETY: w_dptr (SoA8) and dst_dptr (FP16) hold N x K weight elements.
        unsafe {
            let mut a: [*mut c_void; 5] = [
                &mut pw as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut cid_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dequant_sk_soa8_f16.launch(
                (grid, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    pub(super) fn dequant_weight_r4_to_f16_at(
        &self,
        w_dptr: u64,
        format: WeightFormat,
        n: usize,
        k: usize,
        dst_dptr: u64,
    ) -> Result<(), String> {
        assert!((n & 7) == 0 && (k & 255) == 0);
        let cid = weight_fmt_to_sk(format)? as i32;
        let (mut pw, mut po) = (w_dptr, dst_dptr);
        let (mut n_i, mut k_i, mut cid_i) = (n as i32, k as i32, cid);
        let grid = (((n >> 3) * (k >> 8)) as u32).max(1);
        // SAFETY: w_dptr (S_K_R4) and dst_dptr (FP16) hold N x K weight elements.
        unsafe {
            let mut a: [*mut c_void; 5] = [
                &mut pw as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut cid_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dequant_sk_r4_f16.launch(
                (grid, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_attn_qkvg_soa8(
        &self,
        w_qa_dptr: u64,
        y_qa_dptr: u64,
        n_qa: usize,
        qa_fmt: WeightFormat,
        w_kva_dptr: u64,
        y_kva_dptr: u64,
        n_kva: usize,
        kva_fmt: WeightFormat,
        w_g_dptr: u64,
        y_g_dptr: u64,
        n_g: usize,
        g_fmt: WeightFormat,
        k: usize,
        m: usize,
        hi: bool,
    ) -> Result<(), String> {
        let (mut w_qa, mut y_qa, mut n_qa_i, mut c_qa) = (
            w_qa_dptr,
            y_qa_dptr,
            n_qa as i32,
            weight_fmt_to_sk(qa_fmt)? as i32,
        );
        let (mut w_kva, mut y_kva, mut n_kva_i, mut c_kva) = (
            w_kva_dptr,
            y_kva_dptr,
            n_kva as i32,
            weight_fmt_to_sk(kva_fmt)? as i32,
        );
        let (mut w_g, mut y_g, mut n_g_i, mut c_g) = (
            w_g_dptr,
            y_g_dptr,
            n_g as i32,
            weight_fmt_to_sk(g_fmt)? as i32,
        );
        let (mut pq12, mut pds4, mut k_i, mut m_i, mut hi_i) = (
            self.d_q12.as_device_ptr(),
            self.d_ds4.as_device_ptr(),
            k as i32,
            m as i32,
            if hi { 1i32 } else { 0i32 },
        );
        let grid_x = (n_qa / 4 + n_kva / 4 + n_g / 16) as u32;
        let func = if m <= 4 {
            &self.kernels.k_attn_qkvg_soa8_m4
        } else {
            &self.kernels.k_attn_qkvg_soa8_r4_m8
        };
        // SAFETY: SoA8 q_a/kv_a/linear_gate weights, Q8 scratch, and output buffers cover m rows.
        unsafe {
            let mut gp: [*mut c_void; 17] = [
                &mut w_qa as *mut _ as *mut c_void,
                &mut y_qa as *mut _ as *mut c_void,
                &mut n_qa_i as *mut _ as *mut c_void,
                &mut c_qa as *mut _ as *mut c_void,
                &mut w_kva as *mut _ as *mut c_void,
                &mut y_kva as *mut _ as *mut c_void,
                &mut n_kva_i as *mut _ as *mut c_void,
                &mut c_kva as *mut _ as *mut c_void,
                &mut w_g as *mut _ as *mut c_void,
                &mut y_g as *mut _ as *mut c_void,
                &mut n_g_i as *mut _ as *mut c_void,
                &mut c_g as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            func.launch((grid_x, 1, 1), (128, 1, 1), 0, &self.stream, &mut gp)
        }
    }

    #[allow(dead_code)]
    pub(super) fn dequant_kvb_repacked_to_f16(
        &self,
        kv_b_repacked_dptr: u64,
        dst_f16_dptr: u64,
        nh: usize,
        code_id: i32,
    ) -> Result<(), String> {
        let (mut pw, mut po) = (kv_b_repacked_dptr, dst_f16_dptr);
        let (mut nh_i, mut cid_i) = (nh as i32, code_id);
        // SAFETY: kv_b_repacked_dptr and dst_f16_dptr hold NH x 448 x 512 elements.
        unsafe {
            let mut a: [*mut c_void; 4] = [
                &mut pw as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void,
                &mut cid_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dequant_kvb_repacked_f16.launch(
                (nh as u32, 88, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn launch_gemv_soa8_prepared_at(
        &self,
        w_dptr: u64,
        format: WeightFormat,
        n: usize,
        k: usize,
        y_dptr: u64,
        mc: usize,
        hi: bool,
        row_off: usize,
    ) -> Result<(), String> {
        assert!((n & 7) == 0 && (k & 255) == 0 && mc >= 1 && mc <= 8);
        let (mut pw, mut n_i, mut k_i, mut hi_arg) = (
            w_dptr,
            n as i32,
            k as i32,
            if hi { 1i32 } else { 0i32 },
        );
        let q12_byte_off = (row_off * k * 2) as u64;
        let ds4_byte_off = (row_off * (k / 64) * 16) as u64;
        let (mut pq12, mut pds4, mut py, mut m_i) = (
            self.d_q12.as_device_ptr() + q12_byte_off,
            self.d_ds4.as_device_ptr() + ds4_byte_off,
            y_dptr,
            mc as i32,
        );
        let n_sb = k >> 8;
        let (func, grid_x) = if (n_sb & 3) == 0 && n <= 3072 {
            if mc <= 4 {
                let f = match format {
                    WeightFormat::S3K => &self.kernels.k_s3k_soa8_sk4,
                    WeightFormat::S4K => &self.kernels.k_s4k_soa8_sk4,
                    WeightFormat::S5K => &self.kernels.k_s5k_soa8_sk4,
                    WeightFormat::S6K => &self.kernels.k_s6k_soa8_sk4,
                    WeightFormat::S8K => &self.kernels.k_s8k_soa8_sk4,
                    other => return Err(format!("unsupported SoA8 format {:?}", other)),
                };
                (f, (n / 4) as u32)
            } else {
                let f = match format {
                    WeightFormat::S3K => &self.kernels.k_s3k_soa8_sk4_m8,
                    WeightFormat::S4K => &self.kernels.k_s4k_soa8_sk4_m8,
                    WeightFormat::S5K => &self.kernels.k_s5k_soa8_sk4_m8,
                    WeightFormat::S6K => &self.kernels.k_s6k_soa8_sk4_m8,
                    WeightFormat::S8K => &self.kernels.k_s8k_soa8_sk4_m8,
                    other => return Err(format!("unsupported SoA8 format {:?}", other)),
                };
                (f, (n / 4) as u32)
            }
        } else if (n & 15) == 0 {
            if mc <= 4 {
                let f = match format {
                    WeightFormat::S3K => &self.kernels.k_s3k_soa8_r4,
                    WeightFormat::S4K => &self.kernels.k_s4k_soa8_r4,
                    WeightFormat::S5K => &self.kernels.k_s5k_soa8_r4,
                    WeightFormat::S6K => &self.kernels.k_s6k_soa8_r4,
                    WeightFormat::S8K => &self.kernels.k_s8k_soa8_r4,
                    other => return Err(format!("unsupported SoA8 format {:?}", other)),
                };
                (f, (n / 16) as u32)
            } else {
                let f = match format {
                    WeightFormat::S3K => &self.kernels.k_s3k_soa8_r4_m8,
                    WeightFormat::S4K => &self.kernels.k_s4k_soa8_r4_m8,
                    WeightFormat::S5K => &self.kernels.k_s5k_soa8_r4_m8,
                    WeightFormat::S6K => &self.kernels.k_s6k_soa8_r4_m8,
                    WeightFormat::S8K => &self.kernels.k_s8k_soa8_r4_m8,
                    other => return Err(format!("unsupported SoA8 format {:?}", other)),
                };
                (f, (n / 16) as u32)
            }
        } else {
            let f = match format {
                WeightFormat::S3K => &self.kernels.k_s3k_soa8_r2,
                WeightFormat::S4K => &self.kernels.k_s4k_soa8_r2,
                WeightFormat::S5K => &self.kernels.k_s5k_soa8_r2,
                WeightFormat::S6K => &self.kernels.k_s6k_soa8_r2,
                WeightFormat::S8K => &self.kernels.k_s8k_soa8_r2,
                other => return Err(format!("unsupported SoA8 format {:?}", other)),
            };
            (f, (n / 8) as u32)
        };
        // SAFETY: SoA8 weight, Q8 scratch, and y_dptr cover mc x N output for S_K SoA8 GEMV.
        unsafe {
            let mut gp: [*mut c_void; 8] = [
                &mut pw as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut hi_arg as *mut _ as *mut c_void,
            ];
            func.launch((grid_x, 1, 1), (128, 1, 1), 0, &self.stream, &mut gp)
        }
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn launch_sh_gate_up_swiglu_q8_soa8(
        &self,
        wg_dptr: u64,
        wu_dptr: u64,
        g_format: WeightFormat,
        u_format: WeightFormat,
        n: usize,
        k: usize,
        m: usize,
        out_row_off: usize,
        hi: bool,
    ) -> Result<(), String> {
        self.launch_sh_gate_up_swiglu_q8_soa8_mode(
            wg_dptr,
            wu_dptr,
            g_format,
            u_format,
            n,
            k,
            m,
            out_row_off,
            hi,
            true,
        )
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn launch_sh_gate_up_swiglu_q8_soa8_mode(
        &self,
        wg_dptr: u64,
        wu_dptr: u64,
        g_format: WeightFormat,
        u_format: WeightFormat,
        n: usize,
        k: usize,
        m: usize,
        out_row_off: usize,
        hi: bool,
        allow_large_sk4: bool,
    ) -> Result<(), String> {
        assert!((n & 63) == 0 && (k & 255) == 0 && m >= 1 && m <= 8);
        let q12_out_off = (out_row_off * n * 2) as u64;
        let ds4_out_off = (out_row_off * (n / 64) * 16) as u64;
        assert!(
            q12_out_off as usize >= m * k * 2
                && (q12_out_off as usize) + m * n * 2 <= self.d_q12.bytes(),
            "sh_gate_up_swiglu_q8_soa8 Q8 output aliases input or overflows d_q12"
        );
        let (mut pwg, mut pwu, mut pq_in, mut pd_in, mut pq_out, mut pd_out) = (
            wg_dptr,
            wu_dptr,
            self.d_q12.as_device_ptr(),
            self.d_ds4.as_device_ptr(),
            self.d_q12.as_device_ptr() + q12_out_off,
            self.d_ds4.as_device_ptr() + ds4_out_off,
        );
        let (mut n_i, mut k_i, mut m_i, mut gc, mut uc, mut hi_i) = (
            n as i32,
            k as i32,
            m as i32,
            weight_fmt_to_sk(g_format)? as i32,
            weight_fmt_to_sk(u_format)? as i32,
            if hi { 1i32 } else { 0i32 },
        );
        let max_sk4_n = if allow_large_sk4 { 9216usize } else { 2048usize };
        let part_cap_need = 2 * 4 * 8usize.max(m) * n * 4;
        if ((k >> 8) & 3) == 0 && n <= max_sk4_n && part_cap_need <= self.d_kv_b_f32.bytes() {
            let mut ppart = self.d_kv_b_f32.as_device_ptr();
            // SAFETY: SoA8 shared MLP weights, Q8 input/output slices, and split-K4 partial scratch stay within allocated device buffers.
            unsafe {
                let mut ap: [*mut c_void; 11] = [
                    &mut pwg as *mut _ as *mut c_void,
                    &mut pwu as *mut _ as *mut c_void,
                    &mut pq_in as *mut _ as *mut c_void,
                    &mut pd_in as *mut _ as *mut c_void,
                    &mut ppart as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut gc as *mut _ as *mut c_void,
                    &mut uc as *mut _ as *mut c_void,
                    &mut hi_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_sh_gate_up_sk4_part_soa8.launch(
                    ((n / 64) as u32, 4, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut ap,
                )?;
                let mut af: [*mut c_void; 6] = [
                    &mut ppart as *mut _ as *mut c_void,
                    &mut pq_out as *mut _ as *mut c_void,
                    &mut pd_out as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut hi_i as *mut _ as *mut c_void,
                ];
                return self.kernels.k_sh_gate_up_sk4_finish_q8.launch(
                    ((n / 64) as u32, m as u32, 1),
                    (32, 1, 1),
                    0,
                    &self.stream,
                    &mut af,
                );
            }
        }
        // SAFETY: SoA8 shared MLP weights and disjoint Q8 input/output slices stay within allocated device buffers.
        unsafe {
            let mut a: [*mut c_void; 12] = [
                &mut pwg as *mut _ as *mut c_void,
                &mut pwu as *mut _ as *mut c_void,
                &mut pq_in as *mut _ as *mut c_void,
                &mut pd_in as *mut _ as *mut c_void,
                &mut pq_out as *mut _ as *mut c_void,
                &mut pd_out as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut gc as *mut _ as *mut c_void,
                &mut uc as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_sh_gate_up_swiglu_q8_soa8.launch(
                ((n / 64) as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn launch_mla_prep_q_sk_v2(
        &self,
        q_b_dptr: u64,
        kv_b_repacked_dptr: u64,
        pos_dptr: u64,
        qa_dptr: u64,
        m: usize,
        nh: usize,
        theta: f32,
        fp16_i: i32,
        code_id: i32,
    ) -> Result<(), String> {
        let (mut pqb, mut pkvb, mut ppos, mut pqa) =
            (q_b_dptr, kv_b_repacked_dptr, pos_dptr, qa_dptr);
        let (mut m_i, mut nh_i, mut th, mut fr, mut cid) =
            (m as i32, nh as i32, theta, fp16_i, code_id);
        // SAFETY: q_b, repacked kv_b, pos, and qa cover m x nh MLA query heads.
        unsafe {
            let mut a: [*mut c_void; 9] = [
                &mut pqb as *mut _ as *mut c_void,
                &mut pkvb as *mut _ as *mut c_void,
                &mut ppos as *mut _ as *mut c_void,
                &mut pqa as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void,
                &mut th as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut cid as *mut _ as *mut c_void,
            ];
            self.kernels.k_mla_prep_q_sk_v2.launch(
                (nh as u32, 8, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn launch_dfly_paged_attn_tc(
        &self,
        qa_dptr: u64,
        target_cache_dptr: u64,
        draft_cache_dptr: u64,
        sinks_dptr: u64,
        ctx_dptr: u64,
        block_table_dptr: u64,
        anchor_pos_dptr: u64,
        kv_q8_i: i32,
        fp16_i: i32,
        nh: usize,
        b: usize,
        want_splits: usize,
    ) -> Result<(), String> {
        let align256 = |n: usize| (n + 255) & !255;
        let mut split_kv = want_splits.clamp(1, 32);
        let mut part_acc_ptr = 0u64;
        let mut part_m_ptr = 0u64;
        let mut part_l_ptr = 0u64;
        if split_kv > 1 {
            let cap_slots = 8usize.max(b) * nh * split_kv;
            let cap_need = align256(cap_slots * 512 * 4) + 2 * align256(cap_slots * 4);
            let slots = b * nh * split_kv;
            let acc_bytes = align256(slots * 512 * 4);
            let ml_bytes = align256(slots * 4);
            if cap_need <= self.d_kv_b_f32.bytes() {
                let base = self.d_kv_b_f32.as_device_ptr();
                part_acc_ptr = base;
                part_m_ptr = base + acc_bytes as u64;
                part_l_ptr = part_m_ptr + ml_bytes as u64;
            } else {
                split_kv = 1;
            }
        }
        let (mut pqa, mut ptc, mut pdc, mut ps, mut pctx) = (
            qa_dptr,
            target_cache_dptr,
            draft_cache_dptr,
            sinks_dptr,
            ctx_dptr,
        );
        let (mut pacc, mut pm, mut pl, mut pbt, mut panc) = (
            part_acc_ptr,
            part_m_ptr,
            part_l_ptr,
            block_table_dptr,
            anchor_pos_dptr,
        );
        let (mut bs_i, mut kq8_i, mut fr, mut nh_i, mut b_i, mut skv_i) = (
            KV_BLOCK_SIZE as i32,
            kv_q8_i,
            fp16_i,
            nh as i32,
            b as i32,
            split_kv as i32,
        );
        // SAFETY: dfly2 paged attention buffers and optional split-KV partials stay within allocated device memory.
        unsafe {
            let mut a: [*mut c_void; 16] = [
                &mut pqa as *mut _ as *mut c_void,
                &mut ptc as *mut _ as *mut c_void,
                &mut pdc as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut pctx as *mut _ as *mut c_void,
                &mut pacc as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut pl as *mut _ as *mut c_void,
                &mut pbt as *mut _ as *mut c_void,
                &mut bs_i as *mut _ as *mut c_void,
                &mut panc as *mut _ as *mut c_void,
                &mut kq8_i as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void,
                &mut b_i as *mut _ as *mut c_void,
                &mut skv_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_paged_attn_tc_split.launch(
                (((nh + 15) / 16) as u32, split_kv as u32, b as u32),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )?;
            if split_kv > 1 {
                let mut ar: [*mut c_void; 8] = [
                    &mut pacc as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pl as *mut _ as *mut c_void,
                    &mut pctx as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut skv_i as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels.k_mla_paged_attn_tc_reduce.launch(
                    (nh as u32, b as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut ar,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_dfly_paged_attn_sparse_tc(
        &self,
        qa_dptr: u64,
        target_cache_dptr: u64,
        draft_cache_dptr: u64,
        sinks_dptr: u64,
        ctx_dptr: u64,
        block_table_dptr: u64,
        top_g_dptr: u64,
        top_g_pos_dptr: u64,
        anchor_pos_dptr: u64,
        kv_q8_i: i32,
        fp16_i: i32,
        nh: usize,
        b: usize,
        want_splits: usize,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let n_top = cfg.index_topk / cfg.kpool - 1;
        let align256 = |n: usize| (n + 255) & !255;
        let mut split_kv = want_splits.clamp(1, 32);
        let mut part_acc_ptr = 0u64;
        let mut part_m_ptr = 0u64;
        let mut part_l_ptr = 0u64;
        if split_kv > 1 {
            let cap_slots = 8usize.max(b) * nh * split_kv;
            let cap_need = align256(cap_slots * 512 * 4) + 2 * align256(cap_slots * 4);
            let slots = b * nh * split_kv;
            let acc_bytes = align256(slots * 512 * 4);
            let ml_bytes = align256(slots * 4);
            if cap_need <= self.d_kv_b_f32.bytes() {
                let base = self.d_kv_b_f32.as_device_ptr();
                part_acc_ptr = base;
                part_m_ptr = base + acc_bytes as u64;
                part_l_ptr = part_m_ptr + ml_bytes as u64;
            } else {
                split_kv = 1;
            }
        }
        let (mut pqa, mut ptc, mut pdc, mut ps, mut pctx) = (
            qa_dptr,
            target_cache_dptr,
            draft_cache_dptr,
            sinks_dptr,
            ctx_dptr,
        );
        let (mut pacc, mut pm, mut pl, mut pbt, mut ptg, mut ptgp, mut panc) = (
            part_acc_ptr,
            part_m_ptr,
            part_l_ptr,
            block_table_dptr,
            top_g_dptr,
            top_g_pos_dptr,
            anchor_pos_dptr,
        );
        let (
            mut bs_i,
            mut nt_i,
            mut itk_i,
            mut kp_i,
            mut kq8_i,
            mut fr,
            mut nh_i,
            mut b_i,
            mut skv_i,
        ) = (
            KV_BLOCK_SIZE as i32,
            n_top as i32,
            cfg.index_topk as i32,
            cfg.kpool as i32,
            kv_q8_i,
            fp16_i,
            nh as i32,
            b as i32,
            split_kv as i32,
        );
        // SAFETY: sparse dfly2 paged attention buffers, top_g, and split-KV partials stay within allocated device memory.
        unsafe {
            let mut a: [*mut c_void; 21] = [
                &mut pqa as *mut _ as *mut c_void,
                &mut ptc as *mut _ as *mut c_void,
                &mut pdc as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut pctx as *mut _ as *mut c_void,
                &mut pacc as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut pl as *mut _ as *mut c_void,
                &mut pbt as *mut _ as *mut c_void,
                &mut ptg as *mut _ as *mut c_void,
                &mut ptgp as *mut _ as *mut c_void,
                &mut bs_i as *mut _ as *mut c_void,
                &mut panc as *mut _ as *mut c_void,
                &mut nt_i as *mut _ as *mut c_void,
                &mut itk_i as *mut _ as *mut c_void,
                &mut kp_i as *mut _ as *mut c_void,
                &mut kq8_i as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void,
                &mut b_i as *mut _ as *mut c_void,
                &mut skv_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_paged_attn_sparse_tc_split.launch(
                (((nh + 15) / 16) as u32, split_kv as u32, b as u32),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )?;
            if split_kv > 1 {
                let mut ar: [*mut c_void; 8] = [
                    &mut pacc as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pl as *mut _ as *mut c_void,
                    &mut pctx as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut skv_i as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels.k_mla_paged_attn_tc_reduce.launch(
                    (nh as u32, b as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut ar,
                )?;
            }
        }
        Ok(())
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn launch_mla_prefill_fa2_tc(
        &self,
        q_f16_hm_dptr: u64,
        cache_dptr: u64,
        stage_opt_dptr: u64,
        sinks_dptr: u64,
        ctx_f16_out_dptr: u64,
        block_table_dptr: u64,
        p0: i32,
        stage_p0: i32,
        swa_ring: i32,
        is_swa: bool,
        window: usize,
        kv_q8_i: i32,
        fp16_i: i32,
        nh: usize,
        m: usize,
    ) -> Result<(), String> {
        let (mut pq, mut pc, mut pstg, mut ps, mut pout, mut pbt) = (
            q_f16_hm_dptr,
            cache_dptr,
            stage_opt_dptr,
            sinks_dptr,
            ctx_f16_out_dptr,
            block_table_dptr,
        );
        let (
            mut p0_i,
            mut sp0_i,
            mut sr_i,
            mut bs_i,
            mut swa_i,
            mut win_i,
            mut kq8_i,
            mut fr,
            mut nh_i,
            mut m_i,
        ) = (
            p0,
            stage_p0,
            swa_ring,
            KV_BLOCK_SIZE as i32,
            if is_swa { 1i32 } else { 0i32 },
            window as i32,
            kv_q8_i,
            fp16_i,
            nh as i32,
            m as i32,
        );
        // SAFETY: FlashAttn-2 prefill Q/KV/stage/out pointers cover m x nh heads within allocated device buffers.
        unsafe {
            let mut a: [*mut c_void; 16] = [
                &mut pq as *mut _ as *mut c_void,
                &mut pc as *mut _ as *mut c_void,
                &mut pstg as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut pout as *mut _ as *mut c_void,
                &mut pbt as *mut _ as *mut c_void,
                &mut p0_i as *mut _ as *mut c_void,
                &mut sp0_i as *mut _ as *mut c_void,
                &mut sr_i as *mut _ as *mut c_void,
                &mut bs_i as *mut _ as *mut c_void,
                &mut swa_i as *mut _ as *mut c_void,
                &mut win_i as *mut _ as *mut c_void,
                &mut kq8_i as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_mla_prefill_fa2_tc.launch(
                (((nh + 15) / 16) as u32, m as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn launch_mla_prefill_fa2_tc_q16(
        &self,
        q_f16_hm_dptr: u64,
        cache_dptr: u64,
        stage_opt_dptr: u64,
        sinks_dptr: u64,
        ctx_f16_out_dptr: u64,
        block_table_dptr: u64,
        p0: i32,
        stage_p0: i32,
        swa_ring: i32,
        is_swa: bool,
        window: usize,
        kv_q8_i: i32,
        fp16_i: i32,
        nh: usize,
        m: usize,
    ) -> Result<(), String> {
        let (mut pq, mut pc, mut pstg, mut ps, mut pout, mut pbt) = (
            q_f16_hm_dptr,
            cache_dptr,
            stage_opt_dptr,
            sinks_dptr,
            ctx_f16_out_dptr,
            block_table_dptr,
        );
        let (
            mut p0_i,
            mut sp0_i,
            mut sr_i,
            mut bs_i,
            mut swa_i,
            mut win_i,
            mut kq8_i,
            mut fr,
            mut nh_i,
            mut m_i,
        ) = (
            p0,
            stage_p0,
            swa_ring,
            KV_BLOCK_SIZE as i32,
            if is_swa { 1i32 } else { 0i32 },
            window as i32,
            kv_q8_i,
            fp16_i,
            nh as i32,
            m as i32,
        );
        // SAFETY: FlashAttn-2 Q16 prefill Q/KV/stage/out pointers cover m x nh heads within allocated device buffers.
        unsafe {
            let mut a: [*mut c_void; 16] = [
                &mut pq as *mut _ as *mut c_void,
                &mut pc as *mut _ as *mut c_void,
                &mut pstg as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut pout as *mut _ as *mut c_void,
                &mut pbt as *mut _ as *mut c_void,
                &mut p0_i as *mut _ as *mut c_void,
                &mut sp0_i as *mut _ as *mut c_void,
                &mut sr_i as *mut _ as *mut c_void,
                &mut bs_i as *mut _ as *mut c_void,
                &mut swa_i as *mut _ as *mut c_void,
                &mut win_i as *mut _ as *mut c_void,
                &mut kq8_i as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_mla_prefill_fa2_tc_q16.launch(
                (nh as u32, ((m + 15) / 16) as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(dead_code)]
    pub(super) fn launch_add_vec_f16_to_f32(
        &self,
        dst_dptr: u64,
        src_f16_dptr: u64,
        n: usize,
    ) -> Result<(), String> {
        let (mut pd, mut ps, mut n_i) = (dst_dptr, src_f16_dptr, n as i32);
        // SAFETY: dst_dptr (f32) and src_f16_dptr (f16) cover n elements within allocated device buffers.
        unsafe {
            let mut a: [*mut c_void; 3] = [
                &mut pd as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_add_vec_f16_to_f32.launch(
                ((((n + 255) / 256) as u32).max(1), 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn launch_dfly_batch_k1_paged_attn_tc(
        &self,
        qa_dptr: u64,
        target_cache_dptr: u64,
        draft_cache_dptr: u64,
        sinks_dptr: u64,
        ctx_dptr: u64,
        block_tables_dptr: u64,
        max_blocks: usize,
        anchor_pos_arr_dptr: u64,
        kv_q8_i: i32,
        fp16_i: i32,
        nh: usize,
        b: usize,
        want_splits: usize,
    ) -> Result<(), String> {
        let align256 = |n: usize| (n + 255) & !255;
        let mut split_kv = want_splits.clamp(1, 32);
        let mut part_acc_ptr = 0u64;
        let mut part_m_ptr = 0u64;
        let mut part_l_ptr = 0u64;
        if split_kv > 1 {
            let cap_slots = 8usize.max(b) * nh * split_kv;
            let cap_need = align256(cap_slots * 512 * 4) + 2 * align256(cap_slots * 4);
            let slots = b * nh * split_kv;
            let acc_bytes = align256(slots * 512 * 4);
            let ml_bytes = align256(slots * 4);
            if cap_need <= self.d_kv_b_f32.bytes() {
                let base = self.d_kv_b_f32.as_device_ptr();
                part_acc_ptr = base;
                part_m_ptr = base + acc_bytes as u64;
                part_l_ptr = part_m_ptr + ml_bytes as u64;
            } else {
                split_kv = 1;
            }
        }
        let (mut pqa, mut ptc, mut pdc, mut ps, mut pctx) = (
            qa_dptr,
            target_cache_dptr,
            draft_cache_dptr,
            sinks_dptr,
            ctx_dptr,
        );
        let (mut pacc, mut pm, mut pl, mut pbt, mut panc) = (
            part_acc_ptr,
            part_m_ptr,
            part_l_ptr,
            block_tables_dptr,
            anchor_pos_arr_dptr,
        );
        let (mut mb_i, mut bs_i, mut kq8_i, mut fr, mut nh_i, mut b_i, mut skv_i) = (
            max_blocks as i32,
            KV_BLOCK_SIZE as i32,
            kv_q8_i,
            fp16_i,
            nh as i32,
            b as i32,
            split_kv as i32,
        );
        // SAFETY: batched dfly2 K=1 paged attention buffers and split-KV partials stay within allocated device memory.
        unsafe {
            let mut a: [*mut c_void; 17] = [
                &mut pqa as *mut _ as *mut c_void,
                &mut ptc as *mut _ as *mut c_void,
                &mut pdc as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut pctx as *mut _ as *mut c_void,
                &mut pacc as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut pl as *mut _ as *mut c_void,
                &mut pbt as *mut _ as *mut c_void,
                &mut mb_i as *mut _ as *mut c_void,
                &mut bs_i as *mut _ as *mut c_void,
                &mut panc as *mut _ as *mut c_void,
                &mut kq8_i as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void,
                &mut b_i as *mut _ as *mut c_void,
                &mut skv_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_batch_k1_attn_tc_split.launch(
                (((nh + 15) / 16) as u32, split_kv as u32, b as u32),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )?;
            if split_kv > 1 {
                let mut ar: [*mut c_void; 8] = [
                    &mut pacc as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pl as *mut _ as *mut c_void,
                    &mut pctx as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut skv_i as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels.k_mla_paged_attn_tc_reduce.launch(
                    (nh as u32, b as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut ar,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_dfly_batch_k1_paged_attn_sparse_tc(
        &self,
        qa_dptr: u64,
        target_cache_dptr: u64,
        draft_cache_dptr: u64,
        sinks_dptr: u64,
        ctx_dptr: u64,
        block_tables_dptr: u64,
        top_g_dptr: u64,
        top_g_pos_arr_dptr: u64,
        max_blocks: usize,
        anchor_pos_arr_dptr: u64,
        kv_q8_i: i32,
        fp16_i: i32,
        nh: usize,
        b: usize,
        want_splits: usize,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let n_top = cfg.index_topk / cfg.kpool - 1;
        let align256 = |n: usize| (n + 255) & !255;
        let mut split_kv = want_splits.clamp(1, 32);
        let mut part_acc_ptr = 0u64;
        let mut part_m_ptr = 0u64;
        let mut part_l_ptr = 0u64;
        if split_kv > 1 {
            let cap_slots = 8usize.max(b) * nh * split_kv;
            let cap_need = align256(cap_slots * 512 * 4) + 2 * align256(cap_slots * 4);
            let slots = b * nh * split_kv;
            let acc_bytes = align256(slots * 512 * 4);
            let ml_bytes = align256(slots * 4);
            if cap_need <= self.d_kv_b_f32.bytes() {
                let base = self.d_kv_b_f32.as_device_ptr();
                part_acc_ptr = base;
                part_m_ptr = base + acc_bytes as u64;
                part_l_ptr = part_m_ptr + ml_bytes as u64;
            } else {
                split_kv = 1;
            }
        }
        let (mut pqa, mut ptc, mut pdc, mut ps, mut pctx) = (
            qa_dptr,
            target_cache_dptr,
            draft_cache_dptr,
            sinks_dptr,
            ctx_dptr,
        );
        let (mut pacc, mut pm, mut pl, mut pbt, mut ptg, mut ptgp, mut panc) = (
            part_acc_ptr,
            part_m_ptr,
            part_l_ptr,
            block_tables_dptr,
            top_g_dptr,
            top_g_pos_arr_dptr,
            anchor_pos_arr_dptr,
        );
        let (
            mut mb_i,
            mut bs_i,
            mut nt_i,
            mut itk_i,
            mut kp_i,
            mut kq8_i,
            mut fr,
            mut nh_i,
            mut b_i,
            mut skv_i,
        ) = (
            max_blocks as i32,
            KV_BLOCK_SIZE as i32,
            n_top as i32,
            cfg.index_topk as i32,
            cfg.kpool as i32,
            kv_q8_i,
            fp16_i,
            nh as i32,
            b as i32,
            split_kv as i32,
        );
        // SAFETY: batched sparse dfly2 paged attention buffers, top_g, and split-KV partials stay within device memory.
        unsafe {
            let mut a: [*mut c_void; 22] = [
                &mut pqa as *mut _ as *mut c_void,
                &mut ptc as *mut _ as *mut c_void,
                &mut pdc as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut pctx as *mut _ as *mut c_void,
                &mut pacc as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut pl as *mut _ as *mut c_void,
                &mut pbt as *mut _ as *mut c_void,
                &mut ptg as *mut _ as *mut c_void,
                &mut ptgp as *mut _ as *mut c_void,
                &mut mb_i as *mut _ as *mut c_void,
                &mut bs_i as *mut _ as *mut c_void,
                &mut panc as *mut _ as *mut c_void,
                &mut nt_i as *mut _ as *mut c_void,
                &mut itk_i as *mut _ as *mut c_void,
                &mut kp_i as *mut _ as *mut c_void,
                &mut kq8_i as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void,
                &mut b_i as *mut _ as *mut c_void,
                &mut skv_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_batch_k1_attn_sparse_tc_split.launch(
                (((nh + 15) / 16) as u32, split_kv as u32, b as u32),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )?;
            if split_kv > 1 {
                let mut ar: [*mut c_void; 8] = [
                    &mut pacc as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pl as *mut _ as *mut c_void,
                    &mut pctx as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut skv_i as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels.k_mla_paged_attn_tc_reduce.launch(
                    (nh as u32, b as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut ar,
                )?;
            }
        }
        Ok(())
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn launch_dfly_mtp_prep_q8_batched(
        &self,
        d_h_dptr: u64,
        h_slots_dptr: u64,
        ring_ids_dptr: u64,
        mtp_enorm_dptr: u64,
        mtp_hnorm_dptr: u64,
        hcin_opt_dptr: u64,
        d: usize,
        h_row_stride: usize,
        n_req: usize,
        eps: f32,
        fp16_i: i32,
        hi: bool,
    ) -> Result<(), String> {
        let (mut ph, mut psl, mut pring, mut pen, mut phn, mut phcin, mut pq12, mut pds4) = (
            d_h_dptr,
            h_slots_dptr,
            ring_ids_dptr,
            mtp_enorm_dptr,
            mtp_hnorm_dptr,
            hcin_opt_dptr,
            self.d_q12.as_device_ptr(),
            self.d_ds4.as_device_ptr(),
        );
        let (mut d_i, mut st_i, mut nr_i, mut eps_f, mut fr, mut hi_i) = (
            d as i32,
            h_row_stride as i32,
            n_req as i32,
            eps,
            fp16_i,
            if hi { 1i32 } else { 0i32 },
        );
        // SAFETY: batched dfly2 MTP prep inputs and Q8 scratch cover n_req x (2*d) elements.
        unsafe {
            let mut a: [*mut c_void; 14] = [
                &mut ph as *mut _ as *mut c_void,
                &mut psl as *mut _ as *mut c_void,
                &mut pring as *mut _ as *mut c_void,
                &mut pen as *mut _ as *mut c_void,
                &mut phn as *mut _ as *mut c_void,
                &mut phcin as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut st_i as *mut _ as *mut c_void,
                &mut nr_i as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_mtp_prep_q8_batched.launch(
                (n_req as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn launch_dfly_mtp_add_batched(
        &self,
        d_h_dptr: u64,
        gate_dptr: u64,
        delta_dptr: u64,
        d: usize,
        h_row_stride: usize,
        n_req: usize,
    ) -> Result<(), String> {
        let (mut ph, mut pg, mut pdel) = (d_h_dptr, gate_dptr, delta_dptr);
        let (mut d_i, mut st_i, mut nr_i) = (d as i32, h_row_stride as i32, n_req as i32);
        // SAFETY: d_h, gate, and delta cover n_req strided rows of d elements.
        unsafe {
            let mut a: [*mut c_void; 6] = [
                &mut ph as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut pdel as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut st_i as *mut _ as *mut c_void,
                &mut nr_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_mtp_add_batched.launch(
                (((d + 255) / 256) as u32, n_req as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn launch_dfly_hc_prep_q8(
        &self,
        embed_w_s8k_dptr: u64,
        ids_dptr: u64,
        hf_base_dptr: u64,
        hf_row_stride: usize,
        hf_row_off: usize,
        hc_hidden_norm_dptr: u64,
        hc_embed_norm_dptr: u64,
        hcin_opt_dptr: u64,
        d: usize,
        m: usize,
        eps: f32,
        fp16_i: i32,
        hi: bool,
    ) -> Result<(), String> {
        let (mut pew, mut pids, mut phf, mut phn, mut pen, mut phcin, mut pq12, mut pds4) = (
            embed_w_s8k_dptr,
            ids_dptr,
            hf_base_dptr,
            hc_hidden_norm_dptr,
            hc_embed_norm_dptr,
            hcin_opt_dptr,
            self.d_q12.as_device_ptr(),
            self.d_ds4.as_device_ptr(),
        );
        let (mut st_i, mut off_i, mut d_i, mut m_i, mut eps_f, mut fr, mut hi_i) = (
            hf_row_stride as i32,
            hf_row_off as i32,
            d as i32,
            m as i32,
            eps,
            fp16_i,
            if hi { 1i32 } else { 0i32 },
        );
        // SAFETY: embed_w_s8k, ids, hf_base, norm weights, and Q8 scratch cover m x (2*d) elements.
        unsafe {
            let mut a: [*mut c_void; 15] = [
                &mut pew as *mut _ as *mut c_void,
                &mut pids as *mut _ as *mut c_void,
                &mut phf as *mut _ as *mut c_void,
                &mut st_i as *mut _ as *mut c_void,
                &mut off_i as *mut _ as *mut c_void,
                &mut phn as *mut _ as *mut c_void,
                &mut pen as *mut _ as *mut c_void,
                &mut phcin as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_hc_prep_q8.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn launch_dfly_hcorr_conf(
        &self,
        hf_base_dptr: u64,
        hf_row_stride: usize,
        hf_row_off: usize,
        delta_dptr: u64,
        conf_w_dptr: u64,
        conf_b_dptr: u64,
        hcorr_out_dptr: u64,
        conf_out_dptr: u64,
        d: usize,
        m: usize,
        compute_conf: bool,
    ) -> Result<(), String> {
        let (mut phf, mut pdel, mut pcw, mut pcb, mut phc, mut pco) = (
            hf_base_dptr,
            delta_dptr,
            conf_w_dptr,
            conf_b_dptr,
            hcorr_out_dptr,
            conf_out_dptr,
        );
        let (mut st_i, mut off_i, mut d_i, mut m_i, mut cc_i) = (
            hf_row_stride as i32,
            hf_row_off as i32,
            d as i32,
            m as i32,
            if compute_conf { 1i32 } else { 0i32 },
        );
        // SAFETY: hf_base, delta, conf weights, hcorr_out, and conf_out cover m rows within allocated device memory.
        unsafe {
            let mut a: [*mut c_void; 11] = [
                &mut phf as *mut _ as *mut c_void,
                &mut st_i as *mut _ as *mut c_void,
                &mut off_i as *mut _ as *mut c_void,
                &mut pdel as *mut _ as *mut c_void,
                &mut pcw as *mut _ as *mut c_void,
                &mut pcb as *mut _ as *mut c_void,
                &mut phc as *mut _ as *mut c_void,
                &mut pco as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut cc_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_hcorr_conf.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn launch_dfly_topn_v2(
        &self,
        logits_dptr: u64,
        out_ids_dptr: u64,
        g_hist_zeroed_dptr: u64,
        g_meta_dptr: u64,
        eq_ords_dptr: u64,
        eq_ids_dptr: u64,
        v: usize,
        k: usize,
        n: usize,
        eq_cap: usize,
        n_parts: usize,
    ) -> Result<(), String> {
        let parts = n_parts.clamp(1, 64);
        let (mut plg, mut pgh, mut pgm, mut pout, mut peo, mut pei) = (
            logits_dptr,
            g_hist_zeroed_dptr,
            g_meta_dptr,
            out_ids_dptr,
            eq_ords_dptr,
            eq_ids_dptr,
        );
        let (mut v_i, mut k_i, mut n_i, mut np_i, mut cap_i) = (
            v as i32,
            k as i32,
            n as i32,
            parts as i32,
            eq_cap as i32,
        );
        // SAFETY: logits, pre-zeroed g_hist, g_meta, eq scratch, and out_ids cover K rows of V logits.
        unsafe {
            let mut ah: [*mut c_void; 5] = [
                &mut plg as *mut _ as *mut c_void,
                &mut pgh as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_topn_v2_hist.launch(
                (parts as u32, k as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut ah,
            )?;
            let mut ap: [*mut c_void; 5] = [
                &mut pgh as *mut _ as *mut c_void,
                &mut pgm as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_topn_v2_prefix.launch(
                (k as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut ap,
            )?;
            let mut ag: [*mut c_void; 10] = [
                &mut plg as *mut _ as *mut c_void,
                &mut pgm as *mut _ as *mut c_void,
                &mut pout as *mut _ as *mut c_void,
                &mut peo as *mut _ as *mut c_void,
                &mut pei as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
                &mut cap_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_topn_v2_gather.launch(
                (parts as u32, k as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut ag,
            )?;
            let mut af: [*mut c_void; 9] = [
                &mut plg as *mut _ as *mut c_void,
                &mut pgm as *mut _ as *mut c_void,
                &mut pout as *mut _ as *mut c_void,
                &mut peo as *mut _ as *mut c_void,
                &mut pei as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut cap_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_topn_v2_finish.launch(
                (k as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut af,
            )
        }
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn launch_dfly_cand_score_dp4a(
        &self,
        w_dptr: u64,
        cand_ids_dptr: u64,
        x_dptr: u64,
        out_scores_dptr: u64,
        n: usize,
        hid: usize,
        code_id: i32,
        is_soa8: bool,
        hi: bool,
    ) -> Result<(), String> {
        assert!(hid <= 3072 && (hid & 255) == 0);
        let (mut pw, mut pc, mut px, mut po) = (w_dptr, cand_ids_dptr, x_dptr, out_scores_dptr);
        let (mut n_i, mut hid_i, mut cid_i, mut soa_i, mut hi_i) = (
            n as i32,
            hid as i32,
            code_id,
            if is_soa8 { 1i32 } else { 0i32 },
            if hi { 1i32 } else { 0i32 },
        );
        // SAFETY: lm_head, cand_ids, x, and out_scores cover N candidate rows of hid elements.
        unsafe {
            let mut a: [*mut c_void; 9] = [
                &mut pw as *mut _ as *mut c_void,
                &mut pc as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut hid_i as *mut _ as *mut c_void,
                &mut cid_i as *mut _ as *mut c_void,
                &mut soa_i as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_cand_score_dp4a.launch(
                (((n + 1) / 2) as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn launch_hy4_logits_compact(
        &self,
        logits_dptr: u64,
        part_max_dptr: u64,
        out_max_dptr: u64,
        out_ids_dptr: u64,
        out_vals_dptr: u64,
        out_counts_dptr: u64,
        v: usize,
        m: usize,
        margin: f32,
        cap: usize,
        n_parts: usize,
    ) -> Result<(), String> {
        let parts = n_parts.clamp(1, 64);
        let (mut plg, mut ppm, mut pom, mut pids, mut pvals, mut pcnt) = (
            logits_dptr,
            part_max_dptr,
            out_max_dptr,
            out_ids_dptr,
            out_vals_dptr,
            out_counts_dptr,
        );
        let (mut v_i, mut m_i, mut mg_f, mut cap_i, mut np_i) =
            (v as i32, m as i32, margin, cap as i32, parts as i32);
        // SAFETY: logits, partial max scratch, and compact output buffers cover M rows within allocated device memory.
        unsafe {
            let mut am: [*mut c_void; 5] = [
                &mut plg as *mut _ as *mut c_void,
                &mut ppm as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_hy4_logits_max_part.launch(
                (parts as u32, m as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut am,
            )?;
            let mut af: [*mut c_void; 5] = [
                &mut ppm as *mut _ as *mut c_void,
                &mut pom as *mut _ as *mut c_void,
                &mut pcnt as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_hy4_logits_max_finish.launch(
                (m as u32, 1, 1),
                (32, 1, 1),
                0,
                &self.stream,
                &mut af,
            )?;
            let mut ac: [*mut c_void; 10] = [
                &mut plg as *mut _ as *mut c_void,
                &mut pom as *mut _ as *mut c_void,
                &mut pids as *mut _ as *mut c_void,
                &mut pvals as *mut _ as *mut c_void,
                &mut pcnt as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut mg_f as *mut _ as *mut c_void,
                &mut cap_i as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_hy4_logits_compact_filter.launch(
                (parts as u32, m as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut ac,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_hy4_logits_compact_v2(
        &self,
        logits_dptr: u64,
        part_max_dptr: u64,
        out_max_dptr: u64,
        out_ids_dptr: u64,
        out_vals_dptr: u64,
        out_counts_dptr: u64,
        out_sum_exp_dptr: u64,
        row_margins_opt_dptr: u64,
        row_inv_temps_opt_dptr: u64,
        v: usize,
        m: usize,
        margin: f32,
        inv_temp: f32,
        cap: usize,
        n_parts: usize,
    ) -> Result<(), String> {
        let parts = n_parts.clamp(1, 64);
        let (mut plg, mut ppm, mut pom, mut pids, mut pvals, mut pcnt, mut pse, mut prm, mut prit) = (
            logits_dptr,
            part_max_dptr,
            out_max_dptr,
            out_ids_dptr,
            out_vals_dptr,
            out_counts_dptr,
            out_sum_exp_dptr,
            row_margins_opt_dptr,
            row_inv_temps_opt_dptr,
        );
        let (mut v_i, mut m_i, mut mg_f, mut it_f, mut cap_i, mut np_i) = (
            v as i32,
            m as i32,
            margin,
            inv_temp,
            cap as i32,
            parts as i32,
        );
        // SAFETY: logits, partial max scratch, sum_exp, and compact output buffers cover M rows.
        unsafe {
            let mut am: [*mut c_void; 5] = [
                &mut plg as *mut _ as *mut c_void,
                &mut ppm as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_hy4_logits_max_part.launch(
                (parts as u32, m as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut am,
            )?;
            let mut af: [*mut c_void; 6] = [
                &mut ppm as *mut _ as *mut c_void,
                &mut pom as *mut _ as *mut c_void,
                &mut pcnt as *mut _ as *mut c_void,
                &mut pse as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_hy4_logits_max_finish_v2.launch(
                (m as u32, 1, 1),
                (32, 1, 1),
                0,
                &self.stream,
                &mut af,
            )?;
            let mut ac: [*mut c_void; 14] = [
                &mut plg as *mut _ as *mut c_void,
                &mut pom as *mut _ as *mut c_void,
                &mut pids as *mut _ as *mut c_void,
                &mut pvals as *mut _ as *mut c_void,
                &mut pcnt as *mut _ as *mut c_void,
                &mut pse as *mut _ as *mut c_void,
                &mut prm as *mut _ as *mut c_void,
                &mut prit as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut mg_f as *mut _ as *mut c_void,
                &mut it_f as *mut _ as *mut c_void,
                &mut cap_i as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_hy4_logits_compact_filter_v2.launch(
                (parts as u32, m as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut ac,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_dfly_rms_resid_norm_q8(
        &self,
        x_dptr: u64,
        o_dptr: u64,
        post_proj_norm_dptr: u64,
        post_attn_norm_dptr: u64,
        out_f32_opt_dptr: u64,
        d: usize,
        m: usize,
        eps: f32,
        fp16_i: i32,
        hi: bool,
    ) -> Result<(), String> {
        let (mut px, mut po, mut pwp, mut pwa, mut py, mut pq12, mut pds4) = (
            x_dptr,
            o_dptr,
            post_proj_norm_dptr,
            post_attn_norm_dptr,
            out_f32_opt_dptr,
            self.d_q12.as_device_ptr(),
            self.d_ds4.as_device_ptr(),
        );
        let (mut d_i, mut m_i, mut eps_f, mut fr, mut hi_i) = (
            d as i32,
            m as i32,
            eps,
            fp16_i,
            if hi { 1i32 } else { 0i32 },
        );
        // SAFETY: x, o, norm weights, optional f32 output, and Q8 scratch cover m rows of d elements.
        unsafe {
            let mut a: [*mut c_void; 12] = [
                &mut px as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut pwp as *mut _ as *mut c_void,
                &mut pwa as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_rms_resid_norm_q8.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_dfly_add_norm_q8(
        &self,
        x_dptr: u64,
        add_dptr: u64,
        norm_w_opt_dptr: u64,
        out_f32_opt_dptr: u64,
        d: usize,
        m: usize,
        eps: f32,
        fp16_i: i32,
        hi: bool,
    ) -> Result<(), String> {
        let (mut px, mut padd, mut pnw, mut py, mut pq12, mut pds4) = (
            x_dptr,
            add_dptr,
            norm_w_opt_dptr,
            out_f32_opt_dptr,
            self.d_q12.as_device_ptr(),
            self.d_ds4.as_device_ptr(),
        );
        let (mut d_i, mut m_i, mut eps_f, mut fr, mut hi_i) = (
            d as i32,
            m as i32,
            eps,
            fp16_i,
            if hi { 1i32 } else { 0i32 },
        );
        // SAFETY: x, add, norm weight, optional f32 output, and Q8 scratch cover m rows of d elements.
        unsafe {
            let mut a: [*mut c_void; 11] = [
                &mut px as *mut _ as *mut c_void,
                &mut padd as *mut _ as *mut c_void,
                &mut pnw as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_add_norm_q8.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_dfly_add_final_norm(
        &self,
        x_dptr: u64,
        add_dptr: u64,
        norm_w_opt_dptr: u64,
        out_f32_dptr: u64,
        d: usize,
        m: usize,
        eps: f32,
        fp16_i: i32,
    ) -> Result<(), String> {
        let (mut px, mut padd, mut pnw, mut py) =
            (x_dptr, add_dptr, norm_w_opt_dptr, out_f32_dptr);
        let (mut d_i, mut m_i, mut eps_f, mut fr) = (d as i32, m as i32, eps, fp16_i);
        // SAFETY: x, add, norm weight, and out_f32 cover m rows of d elements.
        unsafe {
            let mut a: [*mut c_void; 8] = [
                &mut px as *mut _ as *mut c_void,
                &mut padd as *mut _ as *mut c_void,
                &mut pnw as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_add_final_norm.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_dfly_hc_prep_q8_guarded(
        &self,
        embed_w_s8k_dptr: u64,
        ids_dptr: u64,
        hf_base_dptr: u64,
        hf_row_stride: usize,
        hf_row_off: usize,
        hc_hidden_norm_dptr: u64,
        hc_embed_norm_dptr: u64,
        hcin_opt_dptr: u64,
        stop_flag_opt_dptr: u64,
        d: usize,
        m: usize,
        eps: f32,
        fp16_i: i32,
        hi: bool,
    ) -> Result<(), String> {
        let (
            mut pew,
            mut pids,
            mut phf,
            mut phn,
            mut pen,
            mut phcin,
            mut pq12,
            mut pds4,
            mut pstop,
        ) = (
            embed_w_s8k_dptr,
            ids_dptr,
            hf_base_dptr,
            hc_hidden_norm_dptr,
            hc_embed_norm_dptr,
            hcin_opt_dptr,
            self.d_q12.as_device_ptr(),
            self.d_ds4.as_device_ptr(),
            stop_flag_opt_dptr,
        );
        let (mut st_i, mut off_i, mut d_i, mut m_i, mut eps_f, mut fr, mut hi_i) = (
            hf_row_stride as i32,
            hf_row_off as i32,
            d as i32,
            m as i32,
            eps,
            fp16_i,
            if hi { 1i32 } else { 0i32 },
        );
        // SAFETY: embed_w_s8k (device or UVA mapped), ids, hf_base, norms, stop_flag, and Q8 scratch are valid.
        unsafe {
            let mut a: [*mut c_void; 16] = [
                &mut pew as *mut _ as *mut c_void,
                &mut pids as *mut _ as *mut c_void,
                &mut phf as *mut _ as *mut c_void,
                &mut st_i as *mut _ as *mut c_void,
                &mut off_i as *mut _ as *mut c_void,
                &mut phn as *mut _ as *mut c_void,
                &mut pen as *mut _ as *mut c_void,
                &mut phcin as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut pstop as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_hc_prep_q8_guarded.launch(
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_dfly_hc_mlp_m1_guarded(
        &self,
        wg_dptr: u64,
        wu_dptr: u64,
        wd_dptr: u64,
        g_format: WeightFormat,
        u_format: WeightFormat,
        d_format: WeightFormat,
        n: usize,
        k: usize,
        dn_n: usize,
        dn_k: usize,
        out_row_off: usize,
        y_dptr: u64,
        stop_flag_opt_dptr: u64,
        hi: bool,
    ) -> Result<(), String> {
        assert!((n & 63) == 0 && (k & 255) == 0 && (dn_n & 15) == 0 && (dn_k & 255) == 0);
        let q12_out_off = (out_row_off * n * 2) as u64;
        let ds4_out_off = (out_row_off * (n / 64) * 16) as u64;
        assert!(
            q12_out_off as usize >= k * 2 && (q12_out_off as usize) + n * 2 <= self.d_q12.bytes(),
            "guarded hc_mlp Q8 output aliases input or overflows d_q12"
        );
        let (mut pwg, mut pwu, mut pq_in, mut pd_in, mut pq_out, mut pd_out, mut pstop) = (
            wg_dptr,
            wu_dptr,
            self.d_q12.as_device_ptr(),
            self.d_ds4.as_device_ptr(),
            self.d_q12.as_device_ptr() + q12_out_off,
            self.d_ds4.as_device_ptr() + ds4_out_off,
            stop_flag_opt_dptr,
        );
        let (mut n_i, mut k_i, mut m_i, mut gc, mut uc, mut hi_i) = (
            n as i32,
            k as i32,
            1i32,
            weight_fmt_to_sk(g_format)? as i32,
            weight_fmt_to_sk(u_format)? as i32,
            if hi { 1i32 } else { 0i32 },
        );
        let part_cap_need = 2 * 4 * 8 * n * 4;
        if ((k >> 8) & 3) == 0 && n <= 9216 && part_cap_need <= self.d_kv_b_f32.bytes() {
            let mut ppart = self.d_kv_b_f32.as_device_ptr();
            // SAFETY: SoA8 hc_gate/up weights, Q8 scratch, stop_flag, and split-K4 partials stay within device buffers.
            unsafe {
                let mut ap: [*mut c_void; 12] = [
                    &mut pwg as *mut _ as *mut c_void,
                    &mut pwu as *mut _ as *mut c_void,
                    &mut pq_in as *mut _ as *mut c_void,
                    &mut pd_in as *mut _ as *mut c_void,
                    &mut ppart as *mut _ as *mut c_void,
                    &mut pstop as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut gc as *mut _ as *mut c_void,
                    &mut uc as *mut _ as *mut c_void,
                    &mut hi_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_sh_gate_up_sk4_part_soa8_guarded.launch(
                    ((n / 64) as u32, 4, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut ap,
                )?;
                let mut af: [*mut c_void; 7] = [
                    &mut ppart as *mut _ as *mut c_void,
                    &mut pq_out as *mut _ as *mut c_void,
                    &mut pd_out as *mut _ as *mut c_void,
                    &mut pstop as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut hi_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_sh_gate_up_sk4_finish_q8_guarded.launch(
                    ((n / 64) as u32, 1, 1),
                    (32, 1, 1),
                    0,
                    &self.stream,
                    &mut af,
                )?;
            }
        } else {
            // SAFETY: SoA8 hc_gate/up weights, Q8 input/output slices, and stop_flag stay within device buffers.
            unsafe {
                let mut a: [*mut c_void; 13] = [
                    &mut pwg as *mut _ as *mut c_void,
                    &mut pwu as *mut _ as *mut c_void,
                    &mut pq_in as *mut _ as *mut c_void,
                    &mut pd_in as *mut _ as *mut c_void,
                    &mut pq_out as *mut _ as *mut c_void,
                    &mut pd_out as *mut _ as *mut c_void,
                    &mut pstop as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut gc as *mut _ as *mut c_void,
                    &mut uc as *mut _ as *mut c_void,
                    &mut hi_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_sh_gate_up_swiglu_q8_soa8_guarded.launch(
                    ((n / 64) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }

        let (mut pwd, mut py, mut dn_n_i, mut dn_k_i, mut dc) = (
            wd_dptr,
            y_dptr,
            dn_n as i32,
            dn_k as i32,
            weight_fmt_to_sk(d_format)? as i32,
        );
        let use_sk4 = ((dn_k >> 8) & 3) == 0 && dn_n <= 3072;
        let (func, grid_x) = if use_sk4 {
            (&self.kernels.k_gemv_soa8_m1_sk4_guarded, (dn_n / 4) as u32)
        } else {
            (&self.kernels.k_gemv_soa8_m1_r4_guarded, (dn_n / 16) as u32)
        };
        // SAFETY: SoA8 hc_down weight, packed Q8 slice, output y_dptr, and stop_flag stay within device buffers.
        unsafe {
            let mut ad: [*mut c_void; 9] = [
                &mut pwd as *mut _ as *mut c_void,
                &mut pq_out as *mut _ as *mut c_void,
                &mut pd_out as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut pstop as *mut _ as *mut c_void,
                &mut dn_n_i as *mut _ as *mut c_void,
                &mut dn_k_i as *mut _ as *mut c_void,
                &mut dc as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            func.launch((grid_x, 1, 1), (128, 1, 1), 0, &self.stream, &mut ad)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_dfly_hcorr_conf_guarded(
        &self,
        hf_base_dptr: u64,
        hf_row_off: usize,
        delta_dptr: u64,
        conf_w_dptr: u64,
        conf_b_dptr: u64,
        hcorr_out_dptr: u64,
        ctrl_dptr: u64,
        loop_out_dptr: u64,
        d: usize,
        step_idx: usize,
        check_conf: bool,
    ) -> Result<(), String> {
        let (mut phf, mut pdel, mut pcw, mut pcb, mut phc, mut pctrl, mut plout) = (
            hf_base_dptr,
            delta_dptr,
            conf_w_dptr,
            conf_b_dptr,
            hcorr_out_dptr,
            ctrl_dptr,
            loop_out_dptr,
        );
        let (mut off_i, mut d_i, mut s_i, mut cc_i) = (
            hf_row_off as i32,
            d as i32,
            step_idx as i32,
            if check_conf { 1i32 } else { 0i32 },
        );
        // SAFETY: hf_base, delta, conf weights, hcorr_out, DflyLoopCtrl, and DflyLoopOut are valid device buffers.
        unsafe {
            let mut a: [*mut c_void; 11] = [
                &mut phf as *mut _ as *mut c_void,
                &mut off_i as *mut _ as *mut c_void,
                &mut pdel as *mut _ as *mut c_void,
                &mut pcw as *mut _ as *mut c_void,
                &mut pcb as *mut _ as *mut c_void,
                &mut phc as *mut _ as *mut c_void,
                &mut pctrl as *mut _ as *mut c_void,
                &mut plout as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut s_i as *mut _ as *mut c_void,
                &mut cc_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_hcorr_conf_guarded.launch(
                (1, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_dfly_cand_score_dp4a_guarded(
        &self,
        w_dptr: u64,
        cand_ids_dptr: u64,
        x_dptr: u64,
        out_scores_dptr: u64,
        stop_flag_opt_dptr: u64,
        n: usize,
        hid: usize,
        code_id: i32,
        is_soa8: bool,
        hi: bool,
    ) -> Result<(), String> {
        assert!(hid <= 3072 && (hid & 255) == 0);
        let (mut pw, mut pc, mut px, mut po, mut pstop) = (
            w_dptr,
            cand_ids_dptr,
            x_dptr,
            out_scores_dptr,
            stop_flag_opt_dptr,
        );
        let (mut n_i, mut hid_i, mut cid_i, mut soa_i, mut hi_i) = (
            n as i32,
            hid as i32,
            code_id,
            if is_soa8 { 1i32 } else { 0i32 },
            if hi { 1i32 } else { 0i32 },
        );
        // SAFETY: lm_head, cand_ids, x, out_scores, and stop_flag cover N candidate rows of hid elements.
        unsafe {
            let mut a: [*mut c_void; 10] = [
                &mut pw as *mut _ as *mut c_void,
                &mut pc as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut pstop as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut hid_i as *mut _ as *mut c_void,
                &mut cid_i as *mut _ as *mut c_void,
                &mut soa_i as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_cand_score_dp4a_guarded.launch(
                (((n + 1) / 2) as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    pub(super) fn launch_dfly_pick_cand_step(
        &self,
        cand_ids_dptr: u64,
        cand_scores_dptr: u64,
        ctrl_dptr: u64,
        loop_out_dptr: u64,
        n: usize,
        step_idx: usize,
    ) -> Result<(), String> {
        let (mut pc, mut ps, mut pctrl, mut plout) =
            (cand_ids_dptr, cand_scores_dptr, ctrl_dptr, loop_out_dptr);
        let (mut n_i, mut s_i) = (n as i32, step_idx as i32);
        // SAFETY: cand_ids, cand_scores, DflyLoopCtrl, and DflyLoopOut hold n <= 64 candidates.
        unsafe {
            let mut a: [*mut c_void; 6] = [
                &mut pc as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut pctrl as *mut _ as *mut c_void,
                &mut plout as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut s_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_pick_cand_step.launch(
                (1, 1, 1),
                (64, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    pub(super) fn launch_dfly_compact_hcorr_rows(
        &self,
        src_dptr: u64,
        dst_dptr: u64,
        src_rows_dptr: u64,
        n_pass: usize,
        d: usize,
    ) -> Result<(), String> {
        let (mut ps, mut pd, mut pr) = (src_dptr, dst_dptr, src_rows_dptr);
        let (mut np_i, mut d_i) = (n_pass as i32, d as i32);
        // SAFETY: src, dst, and src_rows cover n_pass rows of d elements.
        unsafe {
            let mut a: [*mut c_void; 5] = [
                &mut ps as *mut _ as *mut c_void,
                &mut pd as *mut _ as *mut c_void,
                &mut pr as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_compact_hcorr_rows.launch(
                (n_pass as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    pub(super) fn launch_dfly_gather_topn_scores(
        &self,
        logits_dptr: u64,
        cand_ids_dptr: u64,
        out_scores_dptr: u64,
        v: usize,
        k: usize,
        n: usize,
    ) -> Result<(), String> {
        let (mut pl, mut pc, mut po) = (logits_dptr, cand_ids_dptr, out_scores_dptr);
        let (mut v_i, mut k_i, mut n_i) = (v as i32, k as i32, n as i32);
        // SAFETY: logits, cand_ids, and out_scores cover k rows of n candidate ids in 0..v.
        unsafe {
            let mut a: [*mut c_void; 6] = [
                &mut pl as *mut _ as *mut c_void,
                &mut pc as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_dfly_gather_topn_scores.launch(
                (k as u32, 1, 1),
                (64, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_idx_kvg_pool_write(
        &self,
        idx: &IdxLayerHandles,
        ik_f_dptr: u64,
        phys_dsa_dptr: u64,
        g_tok0: usize,
        n_grp: usize,
        p0: i32,
        theta: f32,
        eps: f32,
    ) -> Result<(), String> {
        let (mut pik, mut ptknw, mut pkv, mut pkg, mut pape, mut pknw, mut pphys, mut pkpool) = (
            ik_f_dptr,
            idx.tknw_ptr,
            idx.kv_proj_ptr,
            idx.kg_proj_ptr,
            idx.ape_ptr,
            idx.knw_ptr,
            phys_dsa_dptr,
            idx.kpool_ptr,
        );
        let (mut gt0_i, mut ngrp_i, mut p0_i, mut th_f, mut eps_f) =
            (g_tok0 as i32, n_grp as i32, p0, theta, eps);
        // SAFETY: indexer token keys, Q8_ROW weights, phys_dsa, and paged kpool cover n_grp aligned groups.
        unsafe {
            let mut a: [*mut c_void; 13] = [
                &mut pik as *mut _ as *mut c_void,
                &mut ptknw as *mut _ as *mut c_void,
                &mut pkv as *mut _ as *mut c_void,
                &mut pkg as *mut _ as *mut c_void,
                &mut pape as *mut _ as *mut c_void,
                &mut pknw as *mut _ as *mut c_void,
                &mut pphys as *mut _ as *mut c_void,
                &mut pkpool as *mut _ as *mut c_void,
                &mut gt0_i as *mut _ as *mut c_void,
                &mut ngrp_i as *mut _ as *mut c_void,
                &mut p0_i as *mut _ as *mut c_void,
                &mut th_f as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
            ];
            let k = if self.idx_kpool_q8 {
                &self.kernels.k_idx_kvg_pool_write_q8
            } else {
                &self.kernels.k_idx_kvg_pool_write
            };
            k.launch(
                (n_grp as u32, 1, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_idx_ivg_write(
        &self,
        idx: &IdxLayerHandles,
        ik_f_dptr: u64,
        pos_dptr: u64,
        swa_rings_dptr: u64,
        m: usize,
        eps: f32,
    ) -> Result<(), String> {
        let (mut pik, mut ptknw, mut pkv, mut pkg, mut ppos, mut pring, mut ptail) = (
            ik_f_dptr,
            idx.tknw_ptr,
            idx.kv_proj_ptr,
            idx.kg_proj_ptr,
            pos_dptr,
            swa_rings_dptr,
            idx.ivg_tail_ptr,
        );
        let (mut m_i, mut eps_f) = (m as i32, eps);
        // SAFETY: indexer token keys, Q8_ROW weights, positions, rings, and 16-slot ivg_tail stay within device buffers.
        unsafe {
            let mut a: [*mut c_void; 9] = [
                &mut pik as *mut _ as *mut c_void,
                &mut ptknw as *mut _ as *mut c_void,
                &mut pkv as *mut _ as *mut c_void,
                &mut pkg as *mut _ as *mut c_void,
                &mut ppos as *mut _ as *mut c_void,
                &mut pring as *mut _ as *mut c_void,
                &mut ptail as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
            ];
            self.kernels.k_idx_ivg_write.launch(
                (m as u32, 1, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_idx_pool_from_tail(
        &self,
        idx: &IdxLayerHandles,
        pos_dptr: u64,
        swa_rings_dptr: u64,
        phys_dsa_dptr: u64,
        m: usize,
        theta: f32,
        eps: f32,
    ) -> Result<(), String> {
        let (mut ptail, mut pape, mut pknw, mut ppos, mut pring, mut pphys, mut pkpool) = (
            idx.ivg_tail_ptr,
            idx.ape_ptr,
            idx.knw_ptr,
            pos_dptr,
            swa_rings_dptr,
            phys_dsa_dptr,
            idx.kpool_ptr,
        );
        let (mut m_i, mut th_f, mut eps_f) = (m as i32, theta, eps);
        // SAFETY: 16-slot ivg_tail, ape, key_norm, positions, rings, phys_dsa, and paged kpool stay within allocated memory.
        unsafe {
            let mut a: [*mut c_void; 10] = [
                &mut ptail as *mut _ as *mut c_void,
                &mut pape as *mut _ as *mut c_void,
                &mut pknw as *mut _ as *mut c_void,
                &mut ppos as *mut _ as *mut c_void,
                &mut pring as *mut _ as *mut c_void,
                &mut pphys as *mut _ as *mut c_void,
                &mut pkpool as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut th_f as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
            ];
            let k = if self.idx_kpool_q8 {
                &self.kernels.k_idx_pool_from_tail_q8
            } else {
                &self.kernels.k_idx_pool_from_tail
            };
            k.launch(
                (m as u32, 1, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn write_idx_kpool_contig(
        &self,
        idx: &IdxLayerHandles,
        ik_f_dptr: u64,
        sub0: usize,
        m: usize,
        p0: i32,
        theta: f32,
        eps: f32,
    ) -> Result<(), String> {
        let pos_base = self.d_pos.as_device_ptr() + (sub0 * 4) as u64;
        let ring_base = self.d_swa_rings.as_device_ptr() + (sub0 * 4) as u64;
        let phys_base = self.d_phys_dsa.as_device_ptr() + (sub0 * 4) as u64;
        let prefix_n = if (p0 & 3) == 0 {
            0usize
        } else {
            ((4 - (p0 & 3)) as usize).min(m)
        };
        if prefix_n > 0 {
            self.launch_idx_ivg_write(idx, ik_f_dptr, pos_base, ring_base, prefix_n, eps)?;
            self.launch_idx_pool_from_tail(
                idx,
                pos_base,
                ring_base,
                phys_base,
                prefix_n,
                theta,
                eps,
            )?;
        }
        let rem = m - prefix_n;
        let n_grp = rem / 4;
        if n_grp > 0 {
            self.launch_idx_kvg_pool_write(
                idx,
                ik_f_dptr,
                phys_base,
                prefix_n,
                n_grp,
                p0,
                theta,
                eps,
            )?;
        }
        let suf_n = rem & 3;
        if suf_n > 0 {
            let suf_off = prefix_n + n_grp * 4;
            self.launch_idx_ivg_write(
                idx,
                ik_f_dptr + (suf_off * 128 * 4) as u64,
                pos_base + (suf_off * 4) as u64,
                ring_base + (suf_off * 4) as u64,
                suf_n,
                eps,
            )?;
        }
        Ok(())
    }

    fn launch_idx_q_rope_f16(
        &self,
        iq_f32_dptr: u64,
        iq_f16_dptr: u64,
        pos_dptr: u64,
        n_ih: usize,
        m: usize,
        theta: f32,
    ) -> Result<(), String> {
        let (mut pq32, mut pq16, mut ppos) = (iq_f32_dptr, iq_f16_dptr, pos_dptr);
        let (mut nih_i, mut m_i, mut th_f) = (n_ih as i32, m as i32, theta);
        // SAFETY: iq_f32, iq_f16, and pos_arr cover m x n_ih x 128 indexer queries.
        unsafe {
            let mut a: [*mut c_void; 6] = [
                &mut pq32 as *mut _ as *mut c_void,
                &mut pq16 as *mut _ as *mut c_void,
                &mut ppos as *mut _ as *mut c_void,
                &mut nih_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut th_f as *mut _ as *mut c_void,
            ];
            self.kernels.k_idx_q_rope_f16.launch(
                (n_ih as u32, m as u32, 1),
                (64, 1, 1),
                0,
                &self.stream,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_idx_score_and_topk(
        &self,
        idx: &IdxLayerHandles,
        iq_f16_dptr: u64,
        hw_f32_dptr: u64,
        bt_dptr: u64,
        pos_dptr: u64,
        scores_dptr: u64,
        top_g_dptr: u64,
        max_blocks: usize,
        bt_stride: usize,
        scores_max_g: usize,
        m: usize,
        grid_y: usize,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let n_top = cfg.index_topk / cfg.kpool - 1;
        let (mut piq, mut phw, mut pkpool, mut pbt, mut ppos, mut psc, mut ptop) = (
            iq_f16_dptr,
            hw_f32_dptr,
            idx.kpool_ptr,
            bt_dptr,
            pos_dptr,
            scores_dptr,
            top_g_dptr,
        );
        let (
            mut mb_i,
            mut bts_i,
            mut bs_i,
            mut mg_i,
            mut itk_i,
            mut kp_i,
            mut m_i,
            mut ntop_i,
        ) = (
            max_blocks as i32,
            bt_stride as i32,
            KV_BLOCK_SIZE as i32,
            scores_max_g as i32,
            cfg.index_topk as i32,
            cfg.kpool as i32,
            m as i32,
            n_top as i32,
        );
        // SAFETY: indexer query/head-weight/kpool/block-table/scores/top_g buffers cover m queries and scores_max_g groups.
        unsafe {
            let mut a_sc: [*mut c_void; 13] = [
                &mut piq as *mut _ as *mut c_void,
                &mut phw as *mut _ as *mut c_void,
                &mut pkpool as *mut _ as *mut c_void,
                &mut pbt as *mut _ as *mut c_void,
                &mut ppos as *mut _ as *mut c_void,
                &mut psc as *mut _ as *mut c_void,
                &mut mb_i as *mut _ as *mut c_void,
                &mut bts_i as *mut _ as *mut c_void,
                &mut bs_i as *mut _ as *mut c_void,
                &mut mg_i as *mut _ as *mut c_void,
                &mut itk_i as *mut _ as *mut c_void,
                &mut kp_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
            ];
            let q_tile = if bt_stride == 0 && m >= 8 {
                if self.idx_kpool_q8 { 16usize } else { 8usize }
            } else {
                1usize
            };
            let grid_x = (m + q_tile - 1) / q_tile;
            let score_k = if self.idx_kpool_q8 {
                &self.kernels.k_idx_score_tc_q8
            } else {
                &self.kernels.k_idx_score_tc
            };
            score_k.launch(
                (grid_x as u32, grid_y as u32, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut a_sc,
            )?;
            let max_parts_cap = if m > 0 && n_top > 0 {
                (self.d_idx_topk_part_scores.bytes() / (m * n_top * 4))
                    .min(self.d_idx_topk_part_idx.bytes() / (m * n_top * 4))
                    .min(32)
            } else {
                0
            };
            let n_parts = if scores_max_g > 16_384 && max_parts_cap >= 2 {
                ((scores_max_g + 2047) / 2048)
                    .clamp(2, 32)
                    .min(max_parts_cap)
            } else {
                1usize
            };
            if n_parts >= 2 {
                let (mut pps, mut ppi) = (
                    self.d_idx_topk_part_scores.as_device_ptr(),
                    self.d_idx_topk_part_idx.as_device_ptr(),
                );
                let mut np_i = n_parts as i32;
                let mut a_p: [*mut c_void; 10] = [
                    &mut psc as *mut _ as *mut c_void,
                    &mut ppos as *mut _ as *mut c_void,
                    &mut pps as *mut _ as *mut c_void,
                    &mut ppi as *mut _ as *mut c_void,
                    &mut mg_i as *mut _ as *mut c_void,
                    &mut ntop_i as *mut _ as *mut c_void,
                    &mut itk_i as *mut _ as *mut c_void,
                    &mut kp_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut np_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_idx_topk511_part.launch(
                    (n_parts as u32, m as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a_p,
                )?;
                let mut a_m: [*mut c_void; 9] = [
                    &mut pps as *mut _ as *mut c_void,
                    &mut ppi as *mut _ as *mut c_void,
                    &mut ppos as *mut _ as *mut c_void,
                    &mut ptop as *mut _ as *mut c_void,
                    &mut ntop_i as *mut _ as *mut c_void,
                    &mut itk_i as *mut _ as *mut c_void,
                    &mut kp_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut np_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_idx_topk511_merge.launch(
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a_m,
                )
            } else {
                let mut a_tk: [*mut c_void; 8] = [
                    &mut psc as *mut _ as *mut c_void,
                    &mut ppos as *mut _ as *mut c_void,
                    &mut ptop as *mut _ as *mut c_void,
                    &mut mg_i as *mut _ as *mut c_void,
                    &mut ntop_i as *mut _ as *mut c_void,
                    &mut itk_i as *mut _ as *mut c_void,
                    &mut kp_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_idx_topk511.launch(
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a_tk,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dsa_indexer_hoisted_prefill(
        &mut self,
        il: usize,
        cur_f16_ptr: u64,
        qr_f16_ptr: u64,
        m: usize,
        max_blocks: usize,
        p0_all: i32,
        swa_ring: i32,
    ) -> Result<bool, String> {
        let cfg = self.cfg().clone();
        let l = self.layers[il];
        let Some(idx) = l.idx else {
            return Ok(false);
        };
        let ik_f_ptr = self.d_qa.as_device_ptr();
        self.dequant_weight_to_f16(
            idx.tk_proj.dev_ptr,
            idx.tk_proj.format,
            idx.tk_proj.n,
            idx.tk_proj.k,
        )?;
        if let Some(ref cb) = self.cublas {
            cb.gemm_f16_tn_f32(
                self.d_w_f16.as_device_ptr(),
                cur_f16_ptr,
                ik_f_ptr,
                m,
                idx.tk_proj.n,
                idx.tk_proj.k,
                &self.stream,
            )?;
        }
        self.write_idx_kpool_contig(&idx, ik_f_ptr, 0, m, p0_all, l.theta, cfg.rms_eps)?;

        if p0_all + m as i32 <= SPARSE_PREFILL_MIN_POS {
            return Ok(false);
        }
        let hw_f32_ptr = self.d_cur.as_device_ptr();
        self.dequant_weight_to_f16(
            idx.hw_proj.dev_ptr,
            idx.hw_proj.format,
            idx.hw_proj.n,
            idx.hw_proj.k,
        )?;
        if let Some(ref cb) = self.cublas {
            cb.gemm_f16_tn_f32(
                self.d_w_f16.as_device_ptr(),
                cur_f16_ptr,
                hw_f32_ptr,
                m,
                idx.hw_proj.n,
                idx.hw_proj.k,
                &self.stream,
            )?;
        }

        self.dequant_weight_to_f16(
            idx.q_proj.dev_ptr,
            idx.q_proj.format,
            idx.q_proj.n,
            idx.q_proj.k,
        )?;
        let n_top = cfg.index_topk / cfg.kpool - 1;
        let cur_max_g = (((p0_all + m as i32 - 1).max(0) as usize) / cfg.kpool + 1)
            .min(self.idx_max_g)
            .max(1);
        let max_s_m = (self.d_qa.bytes() / (cur_max_g * 4))
            .min(ATTN_SUBCHUNK)
            .max(1);
        let iq_f32_ptr = self.d_ctx.as_device_ptr();
        let iq_f16_ptr = self.d_q_b.as_device_ptr();
        let mut s0 = 0usize;
        while s0 < m {
            let sm = (m - s0).min(max_s_m);
            if p0_all + (s0 + sm) as i32 > cfg.index_topk as i32 {
                if let Some(ref cb) = self.cublas {
                    cb.gemm_f16_tn_f32(
                        self.d_w_f16.as_device_ptr(),
                        qr_f16_ptr + (s0 * cfg.q_lora * 2) as u64,
                        iq_f32_ptr,
                        sm,
                        idx.q_proj.n,
                        idx.q_proj.k,
                        &self.stream,
                    )?;
                }
                self.launch_idx_q_rope_f16(
                    iq_f32_ptr,
                    iq_f16_ptr,
                    self.d_pos.as_device_ptr() + (s0 * 4) as u64,
                    cfg.n_idx_head,
                    sm,
                    l.theta,
                )?;
                let max_grp =
                    (((p0_all + (s0 + sm) as i32 - 1).max(0) as usize) / cfg.kpool).max(1);
                let grid_y = ((max_grp + 31) / 32).min(16).max(1);
                self.launch_idx_score_and_topk(
                    &idx,
                    iq_f16_ptr,
                    hw_f32_ptr + (s0 * cfg.n_idx_head * 4) as u64,
                    self.d_block_tables.as_device_ptr(),
                    self.d_pos.as_device_ptr() + (s0 * 4) as u64,
                    self.d_qa.as_device_ptr(),
                    self.idx_top_g_ptr_base(self.d_z_in.as_device_ptr()) + (s0 * n_top * 4) as u64,
                    max_blocks,
                    0,
                    cur_max_g,
                    sm,
                    grid_y,
                )?;
            }
            s0 += sm;
        }
        if self.dfly.is_some() && p0_all + m as i32 > cfg.index_topk as i32 && swa_ring >= 0 {
            let ring = swa_ring as usize;
            if ring < self.dfly_top_g_pos.len() {
                if let Some(dfly_d) = DFLY_TARGET_KV_LAYERS.iter().position(|&x| x == il) {
                    let dst_off =
                        (ring * DFLY_NUM_LAYERS + dfly_d) * self.dfly_top_g_stride * 4;
                    let src_ptr = self.idx_top_g_ptr_base(self.d_z_in.as_device_ptr())
                        + ((m - 1) * n_top * 4) as u64;
                    self.d_dfly_top_g.copy_from_dev_async(
                        dst_off,
                        src_ptr,
                        n_top * 4,
                        &self.stream,
                    )?;
                    if dfly_d + 1 == DFLY_NUM_LAYERS {
                        self.dfly_top_g_pos[ring] = p0_all + m as i32 - 1;
                    }
                }
            }
        }

        let n_blks_all = (m + 31) / 32;
        assert!(
            n_blks_all <= 64 && cur_max_g * 4 <= self.d_qa.bytes(),
            "hoisted sparse union workspace exceeds d_qa"
        );
        let blks_per_pass = (self.d_qa.bytes() / (cur_max_g * 4)).clamp(1, 64);
        {
            let idx_pool_base = self.d_z_in.as_device_ptr();
            let (mut ptg, mut pws, mut pug, mut pum, mut puc) = (
                self.idx_top_g_ptr_base(idx_pool_base),
                self.d_qa.as_device_ptr(),
                self.idx_u_groups_ptr_base(idx_pool_base),
                self.idx_u_masks_ptr_base(idx_pool_base),
                self.d_idx_u_counts.as_device_ptr(),
            );
            let (mut p0_i, mut m_i, mut mg_i, mut us_i, mut nt_i, mut kp_i) = (
                p0_all,
                m as i32,
                cur_max_g as i32,
                self.idx_u_stride as i32,
                n_top as i32,
                cfg.kpool as i32,
            );
            let mut blk_off = 0usize;
            while blk_off < n_blks_all {
                let nb_pass = (n_blks_all - blk_off).min(blks_per_pass);
                let (mut bo_i, mut nbp_i) = (blk_off as i32, nb_pass as i32);
                // SAFETY: top_g, d_qa g_bits scratch, and capped union buffers cover nb_pass x cur_max_g and idx_u_stride.
                unsafe {
                    let mut a: [*mut c_void; 13] = [
                        &mut ptg as *mut _ as *mut c_void,
                        &mut pws as *mut _ as *mut c_void,
                        &mut pug as *mut _ as *mut c_void,
                        &mut pum as *mut _ as *mut c_void,
                        &mut puc as *mut _ as *mut c_void,
                        &mut p0_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut mg_i as *mut _ as *mut c_void,
                        &mut us_i as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut kp_i as *mut _ as *mut c_void,
                        &mut bo_i as *mut _ as *mut c_void,
                        &mut nbp_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_idx_build_union_mask_v2.launch(
                        (nb_pass as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
                blk_off += nb_pass;
            }
        }
        self.ev_router_ready.record(&self.stream)?;
        self.stream_d2h.wait_event(&self.ev_router_ready)?;
        // SAFETY: h_idx_u_counts holds at least n_blks_all pinned i32 elements.
        let u_dst = unsafe {
            core::slice::from_raw_parts_mut(
                self.h_idx_u_counts.as_mut_ptr() as *mut i32,
                n_blks_all,
            )
        };
        self.d_idx_u_counts
            .download_async(u_dst, &self.stream_d2h)?;
        self.ev_d2h_done.record(&self.stream_d2h)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dsa_sparse_prefill_subchunk(
        &self,
        cb: &CublasHandle,
        l: &LayerDevHandles,
        q_f16_ptr: u64,
        k_tile_ptr: u64,
        s_tile_ptr: u64,
        p_tile_ptr: u64,
        ctx_tile_ptr: u64,
        m_state_ptr: u64,
        l_state_ptr: u64,
        tile_corr_ptr: u64,
        ctx_ptr: u64,
        ctx_f16_ptr: u64,
        top_g_ptr: u64,
        idx_pool_base: u64,
        p0: i32,
        sub_m: usize,
        kv_q8_i: i32,
        fp16_i: i32,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let pl = self.prefill_layout;
        let n_top = cfg.index_topk / cfg.kpool - 1;
        let n_blks = (sub_m + 31) / 32;
        let cur_max_g = (((p0 + sub_m as i32 - 1).max(0) as usize) / cfg.kpool + 1)
            .min(self.idx_max_g)
            .max(1);
        let ws_bytes = pl.p_tile_off - pl.s_tile_off;
        assert!(
            n_blks <= 8 && cur_max_g * 4 <= ws_bytes,
            "sparse union workspace exceeds s_tile scratch"
        );
        let blks_per_pass = (ws_bytes / (cur_max_g * 4)).clamp(1, n_blks);
        {
            let (mut ptg, mut pws, mut pug, mut pum, mut puc) = (
                top_g_ptr,
                s_tile_ptr,
                self.idx_u_groups_ptr_base(idx_pool_base),
                self.idx_u_masks_ptr_base(idx_pool_base),
                self.d_idx_u_counts.as_device_ptr(),
            );
            let (mut p0_i, mut sm_i, mut mg_i, mut us_i, mut nt_i, mut kp_i) = (
                p0,
                sub_m as i32,
                cur_max_g as i32,
                self.idx_u_stride as i32,
                n_top as i32,
                cfg.kpool as i32,
            );
            let mut blk_off = 0usize;
            while blk_off < n_blks {
                let nb_pass = (n_blks - blk_off).min(blks_per_pass);
                let (mut bo_i, mut nbp_i) = (blk_off as i32, nb_pass as i32);
                // SAFETY: top_g, s_tile g_bits scratch, and capped union buffers cover nb_pass x cur_max_g and idx_u_stride.
                unsafe {
                    let mut a: [*mut c_void; 13] = [
                        &mut ptg as *mut _ as *mut c_void,
                        &mut pws as *mut _ as *mut c_void,
                        &mut pug as *mut _ as *mut c_void,
                        &mut pum as *mut _ as *mut c_void,
                        &mut puc as *mut _ as *mut c_void,
                        &mut p0_i as *mut _ as *mut c_void,
                        &mut sm_i as *mut _ as *mut c_void,
                        &mut mg_i as *mut _ as *mut c_void,
                        &mut us_i as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut kp_i as *mut _ as *mut c_void,
                        &mut bo_i as *mut _ as *mut c_void,
                        &mut nbp_i as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_idx_build_union_mask_v2.launch(
                        (nb_pass as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
                }
                blk_off += nb_pass;
            }
        }
        let mut u_counts = [0i32; 8];
        self.d_idx_u_counts
            .download_async(&mut u_counts[..n_blks], &self.stream)?;
        self.stream.synchronize()?;
        self.launch_dsa_sparse_prefill_blocks(
            cb,
            l,
            q_f16_ptr,
            k_tile_ptr,
            s_tile_ptr,
            p_tile_ptr,
            ctx_tile_ptr,
            m_state_ptr,
            l_state_ptr,
            tile_corr_ptr,
            ctx_ptr,
            ctx_f16_ptr,
            idx_pool_base,
            0,
            &u_counts[..n_blks],
            p0,
            sub_m,
            kv_q8_i,
            fp16_i,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dsa_sparse_prefill_blocks(
        &self,
        cb: &CublasHandle,
        l: &LayerDevHandles,
        q_f16_ptr: u64,
        k_tile_ptr: u64,
        s_tile_ptr: u64,
        p_tile_ptr: u64,
        ctx_tile_ptr: u64,
        m_state_ptr: u64,
        l_state_ptr: u64,
        tile_corr_ptr: u64,
        ctx_ptr: u64,
        ctx_f16_ptr: u64,
        idx_pool_base: u64,
        b_base: usize,
        u_counts: &[i32],
        p0: i32,
        sub_m: usize,
        kv_q8_i: i32,
        fp16_i: i32,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let pl = self.prefill_layout;
        {
            let (mut ps, mut pm, mut plst, mut pctx) =
                (l.sinks_ptr, m_state_ptr, l_state_ptr, ctx_ptr);
            let (mut nh_i, mut m_i) = (l.nh as i32, sub_m as i32);
            // SAFETY: sinks, m/l states, and ctx_ptr cover l.nh x sub_m elements.
            unsafe {
                let mut a: [*mut c_void; 6] = [
                    &mut ps as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut plst as *mut _ as *mut c_void,
                    &mut pctx as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                ];
                self.kernels.k_mla_init_state.launch(
                    (l.nh as u32, sub_m as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }

        let max_u_tile = (PREFILL_K_BLK / cfg.kpool).max(1);
        for (b_loc, &cnt) in u_counts.iter().enumerate() {
            let n_u = cnt.max(0) as usize;
            let q0 = b_loc * 32;
            let bq = (sub_m - q0).min(32);
            if n_u == 0 || bq == 0 {
                continue;
            }
            let b = b_base + b_loc;
            let p0_blk = p0 + q0 as i32;
            let pos_max_blk = p0_blk + bq as i32 - 1;
            let ug_b =
                self.idx_u_groups_ptr_base(idx_pool_base) + (b * self.idx_u_stride * 4) as u64;
            let um_b =
                self.idx_u_masks_ptr_base(idx_pool_base) + (b * self.idx_u_stride * 4) as u64;
            let ctx_blk = ctx_ptr + (q0 * l.nh * 512 * 4) as u64;

            let mut u0 = 0usize;
            while u0 < n_u {
                let n_u_tile = (n_u - u0).min(max_u_tile);
                let k_len = n_u_tile * cfg.kpool;
                {
                    let (mut pc, mut pkt, mut pbt, mut pug) = (
                        l.kv_cache_ptr,
                        k_tile_ptr,
                        self.d_block_tables.as_device_ptr(),
                        ug_b,
                    );
                    let (mut bs_i, mut kq8_i, mut kp_i, mut u0_i, mut nut_i, mut pmx_i) = (
                        KV_BLOCK_SIZE as i32,
                        kv_q8_i,
                        cfg.kpool as i32,
                        u0 as i32,
                        n_u_tile as i32,
                        pos_max_blk,
                    );
                    // SAFETY: k_len <= PREFILL_K_BLK stays within k_tile_ptr and reserved DSA KV slots.
                    unsafe {
                        let mut a: [*mut c_void; 10] = [
                            &mut pc as *mut _ as *mut c_void,
                            &mut pkt as *mut _ as *mut c_void,
                            &mut pbt as *mut _ as *mut c_void,
                            &mut pug as *mut _ as *mut c_void,
                            &mut bs_i as *mut _ as *mut c_void,
                            &mut kq8_i as *mut _ as *mut c_void,
                            &mut kp_i as *mut _ as *mut c_void,
                            &mut u0_i as *mut _ as *mut c_void,
                            &mut nut_i as *mut _ as *mut c_void,
                            &mut pmx_i as *mut _ as *mut c_void,
                        ];
                        self.kernels.k_kv_gather_sparse_f16.launch(
                            (k_len as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut a,
                        )?;
                    }
                }

                let max_hc_s = pl.s_tile_cap_elems / (bq * k_len).max(1);
                let max_hc_ctx = (pl.hc * ATTN_SUBCHUNK) / bq.max(1);
                let max_hc = max_hc_s.min(max_hc_ctx).max(1);
                let mut h0 = 0usize;
                while h0 < l.nh {
                    let hc = max_hc.min(l.nh - h0);
                    cb.gemm_strided_batched_f16_in(
                        CUBLAS_OP_T,
                        CUBLAS_OP_N,
                        k_len,
                        bq,
                        576,
                        0.0625,
                        k_tile_ptr,
                        576,
                        0,
                        q_f16_ptr + ((h0 * sub_m + q0) * 576 * 2) as u64,
                        576,
                        (sub_m * 576) as i64,
                        0.0,
                        s_tile_ptr,
                        CUDA_R_32F,
                        k_len,
                        (bq * k_len) as i64,
                        hc,
                        &self.stream,
                    )?;

                    {
                        let (mut pst, mut ppt, mut pm, mut plst, mut ptc, mut pug, mut pum) = (
                            s_tile_ptr,
                            p_tile_ptr,
                            m_state_ptr,
                            l_state_ptr,
                            tile_corr_ptr,
                            ug_b,
                            um_b,
                        );
                        let (
                            mut h0_i,
                            mut hc_i,
                            mut q0_i,
                            mut bq_i,
                            mut ms_i,
                            mut kl_i,
                            mut u0_i,
                            mut p0b_i,
                            mut kp_i,
                        ) = (
                            h0 as i32,
                            hc as i32,
                            q0 as i32,
                            bq as i32,
                            sub_m as i32,
                            k_len as i32,
                            u0 as i32,
                            p0_blk,
                            cfg.kpool as i32,
                        );
                        // SAFETY: sparse tile softmax pointers cover hc x bq x k_len within PrefillAttnLayout.
                        unsafe {
                            let mut a: [*mut c_void; 16] = [
                                &mut pst as *mut _ as *mut c_void,
                                &mut ppt as *mut _ as *mut c_void,
                                &mut pm as *mut _ as *mut c_void,
                                &mut plst as *mut _ as *mut c_void,
                                &mut ptc as *mut _ as *mut c_void,
                                &mut pug as *mut _ as *mut c_void,
                                &mut pum as *mut _ as *mut c_void,
                                &mut h0_i as *mut _ as *mut c_void,
                                &mut hc_i as *mut _ as *mut c_void,
                                &mut q0_i as *mut _ as *mut c_void,
                                &mut bq_i as *mut _ as *mut c_void,
                                &mut ms_i as *mut _ as *mut c_void,
                                &mut kl_i as *mut _ as *mut c_void,
                                &mut u0_i as *mut _ as *mut c_void,
                                &mut p0b_i as *mut _ as *mut c_void,
                                &mut kp_i as *mut _ as *mut c_void,
                            ];
                            self.kernels.k_mla_tile_softmax_sparse_f32_f16.launch(
                                (hc as u32, bq as u32, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut a,
                            )?;
                        }
                    }

                    cb.gemm_strided_batched_f16_in(
                        CUBLAS_OP_N,
                        CUBLAS_OP_N,
                        512,
                        hc * bq,
                        k_len,
                        1.0,
                        k_tile_ptr,
                        576,
                        0,
                        p_tile_ptr,
                        k_len,
                        0,
                        0.0,
                        ctx_tile_ptr,
                        CUDA_R_32F,
                        512,
                        0,
                        1,
                        &self.stream,
                    )?;

                    {
                        let (mut pctx, mut pct, mut ptc) = (ctx_blk, ctx_tile_ptr, tile_corr_ptr);
                        let (mut h0_i, mut hc_i, mut nh_i, mut m_i) =
                            (h0 as i32, hc as i32, l.nh as i32, bq as i32);
                        // SAFETY: ctx_blk, ctx_tile_ptr, and tile_corr_ptr cover hc x bq x 512 elements.
                        unsafe {
                            let mut a: [*mut c_void; 7] = [
                                &mut pctx as *mut _ as *mut c_void,
                                &mut pct as *mut _ as *mut c_void,
                                &mut ptc as *mut _ as *mut c_void,
                                &mut h0_i as *mut _ as *mut c_void,
                                &mut hc_i as *mut _ as *mut c_void,
                                &mut nh_i as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                            ];
                            self.kernels.k_mla_accum_ctx_tile.launch(
                                (hc as u32, bq as u32, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut a,
                            )?;
                        }
                    }
                    h0 += hc;
                }
                u0 += n_u_tile;
            }
        }

        {
            let (mut pctx, mut plst, mut pcf) = (ctx_ptr, l_state_ptr, ctx_f16_ptr);
            let (mut nh_i, mut m_i, mut fr) = (l.nh as i32, sub_m as i32, fp16_i);
            // SAFETY: ctx_ptr, l_state_ptr, and ctx_f16_ptr cover l.nh x sub_m x 512 elements.
            unsafe {
                let mut a: [*mut c_void; 6] = [
                    &mut pctx as *mut _ as *mut c_void,
                    &mut plst as *mut _ as *mut c_void,
                    &mut pcf as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels.k_mla_finalize_ctx_f16.launch(
                    (l.nh as u32, sub_m as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut a,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_mla_paged_attn_sparse_tc(
        &self,
        qa_dptr: u64,
        cache_dptr: u64,
        sinks_dptr: u64,
        ctx_dptr: u64,
        bt_dptr: u64,
        seq_lens_dptr: u64,
        top_g_dptr: u64,
        max_blocks: usize,
        kv_q8_i: i32,
        fp16_i: i32,
        nh: usize,
        m: usize,
        want_splits: usize,
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let n_top = cfg.index_topk / cfg.kpool - 1;
        let align256 = |n: usize| (n + 255) & !255;
        let mut split_kv = want_splits.clamp(1, 32);
        let mut part_acc_ptr = 0u64;
        let mut part_m_ptr = 0u64;
        let mut part_l_ptr = 0u64;
        if split_kv > 1 {
            let cap_slots = 8usize.max(m) * nh * split_kv;
            let cap_need = align256(cap_slots * 512 * 4) + 2 * align256(cap_slots * 4);
            let slots = m * nh * split_kv;
            let acc_bytes = align256(slots * 512 * 4);
            let ml_bytes = align256(slots * 4);
            if cap_need <= self.d_kv_b_f32.bytes() {
                let base = self.d_kv_b_f32.as_device_ptr();
                part_acc_ptr = base;
                part_m_ptr = base + acc_bytes as u64;
                part_l_ptr = part_m_ptr + ml_bytes as u64;
            } else {
                split_kv = 1;
            }
        }
        let (mut pqa, mut pc, mut ps, mut pctx) = (qa_dptr, cache_dptr, sinks_dptr, ctx_dptr);
        let (mut pacc, mut pm, mut pl) = (part_acc_ptr, part_m_ptr, part_l_ptr);
        let (mut pbt, mut psl, mut ptg) = (bt_dptr, seq_lens_dptr, top_g_dptr);
        let (
            mut mb_i,
            mut bs_i,
            mut nt_i,
            mut itk_i,
            mut kp_i,
            mut kq8_i,
            mut fr,
            mut nh_i,
            mut m_i,
            mut skv_i,
        ) = (
            max_blocks as i32,
            KV_BLOCK_SIZE as i32,
            n_top as i32,
            cfg.index_topk as i32,
            cfg.kpool as i32,
            kv_q8_i,
            fp16_i,
            nh as i32,
            m as i32,
            split_kv as i32,
        );
        // SAFETY: sparse paged attention inputs, top_g, outputs, and split-KV partial scratch stay within device buffers.
        unsafe {
            let mut a: [*mut c_void; 20] = [
                &mut pqa as *mut _ as *mut c_void,
                &mut pc as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut pctx as *mut _ as *mut c_void,
                &mut pacc as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut pl as *mut _ as *mut c_void,
                &mut pbt as *mut _ as *mut c_void,
                &mut psl as *mut _ as *mut c_void,
                &mut ptg as *mut _ as *mut c_void,
                &mut mb_i as *mut _ as *mut c_void,
                &mut bs_i as *mut _ as *mut c_void,
                &mut nt_i as *mut _ as *mut c_void,
                &mut itk_i as *mut _ as *mut c_void,
                &mut kp_i as *mut _ as *mut c_void,
                &mut kq8_i as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut skv_i as *mut _ as *mut c_void,
            ];
            self.kernels.k_mla_paged_attn_sparse_tc_split.launch(
                (((nh + 15) / 16) as u32, split_kv as u32, m as u32),
                (256, 1, 1),
                0,
                &self.stream,
                &mut a,
            )?;
            if split_kv > 1 {
                let mut ar: [*mut c_void; 8] = [
                    &mut pacc as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pl as *mut _ as *mut c_void,
                    &mut pctx as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut skv_i as *mut _ as *mut c_void,
                    &mut fr as *mut _ as *mut c_void,
                ];
                self.kernels.k_mla_paged_attn_tc_reduce.launch(
                    (nh as u32, m as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut ar,
                )?;
            }
        }
        Ok(())
    }
}
