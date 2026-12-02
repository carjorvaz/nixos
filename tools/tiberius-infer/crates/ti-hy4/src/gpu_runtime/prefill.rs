use std::ffi::c_void;

use ti_cpu::{HY4_D, HY4_E, HY4_TOPK};
use ti_cuda::{CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_32F};
use ti_format::WeightFormat;
use ti_kv::{SeqKvState, KV_BLOCK_SIZE};

use crate::dfly2::DevTensorDesc;
use crate::weights::weight_fmt_to_sk;

use super::{
    use_4w_f32_gemv, use_4w_sk_gemv, BatchTokenStep, HcTriple, Hy4GpuRuntime, PreparedLinearInput,
    TrunkDevTensor, ATTN_SUBCHUNK, HC_PRE_SPLITS, MAX_LOGIT_ROWS, PREFILL_K_BLK,
};

impl Hy4GpuRuntime {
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
                    self.kernels.k_dequant_sk_f16.launch(
                        (n as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut a,
                    )?;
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
        if prep == PreparedLinearInput::CublasF16 && m >= 16 && n * k <= self.max_w_f16_elems {
            if let Some(ref cb) = self.cublas {
                self.dequant_weight_to_f16(w_dptr, format, n, k)?;
                return cb.gemm_f16_tn_f32(
                    self.d_w_f16.as_device_ptr(),
                    self.d_x_f16.as_device_ptr(),
                    y_dptr,
                    m,
                    n,
                    k,
                    &self.stream,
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
        if m >= 16 && n * k <= self.max_w_f16_elems {
            if let Some(ref cb) = self.cublas {
                self.dequant_weight_to_f16(w_dptr, format, n, k)?;
                self.f32_to_f16_range(x_dptr, self.d_x_f16.as_device_ptr(), m * k)?;
                return cb.gemm_f16_tn_f32(
                    self.d_w_f16.as_device_ptr(),
                    self.d_x_f16.as_device_ptr(),
                    y_dptr,
                    m,
                    n,
                    k,
                    &self.stream,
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
            let mut ppart = self.d_hc_partials.as_device_ptr();
            let mut splits_i = HC_PRE_SPLITS as i32;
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
                    (HC_PRE_SPLITS as u32, sub_m as u32, 1),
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
    ) -> Result<(), String> {
        let cfg = self.cfg();
        let l = &self.layers[il];
        let x_cur = self.d_cur.as_device_ptr() + (sub0 * cfg.hidden * 4) as u64;
        let pos_ptr = self.d_pos.as_device_ptr() + (sub0 * 4) as u64;
        let phys_dsa_ptr = self.d_phys_dsa.as_device_ptr() + (sub0 * 4) as u64;
        let phys_swa_ptr = self.d_phys_swa.as_device_ptr() + (sub0 * 4) as u64;
        let swa_rings_ptr = self.d_swa_rings.as_device_ptr() + (sub0 * 4) as u64;
        let seq_lens_ptr = self.d_seq_lens.as_device_ptr() + (sub0 * 4) as u64;

        self.launch_hc_pre_slice(&l.attn_hc, self.d_x.as_device_ptr(), 8, sub0, sub_m)?;
        let prep_cur = self.prepare_linear_input(x_cur, sub_m, l.q_a.k, hi)?;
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

        let use_fused_sk = total_m <= 8;
        let stage_swa = l.is_swa
            && sub_contig_prefill.is_some_and(|(p0, _)| p0 + sub_m as i32 > cfg.window as i32)
            && !use_fused_sk
            && self.cublas.is_some();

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

        if use_fused_sk {
            {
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

            {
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
            } else {
                let (mut pw, mut po) = (l.kv_b.dev_ptr, kv_b_f16_ptr);
                let (mut n_i, mut k_i, mut cid) =
                    (l.kv_b.n as i32, l.kv_b.k as i32, l.kv_b_code);
                // SAFETY: kv_b and d_w_f16 hold l.kv_b.n * l.kv_b.k elements.
                unsafe {
                    let mut a: [*mut c_void; 5] = [
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut cid as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_dequant_sk_f16.launch(
                        (l.kv_b.n as u32, 1, 1),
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

            let ctx_f16_ptr = q_f16_ptr;
            if let Some((p0, swa_ring)) = sub_contig_prefill {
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
            } else {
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

        self.trunk_linear_t(
            &l.o_proj,
            self.d_q_b.as_device_ptr(),
            self.d_o_proj.as_device_ptr(),
            sub_m,
            false,
        )?;
        self.launch_hc_post_slice(
            self.d_o_proj.as_device_ptr(),
            0,
            l.post_proj_norm_ptr,
            sub0,
            sub_m,
        )?;
        self.launch_hc_pre_slice(&l.mlp_hc, self.d_x.as_device_ptr(), 8, sub0, sub_m)?;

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
            let prep_mlp = self.prepare_linear_input(x_cur, sub_m, g_t.k, hi)?;
            self.trunk_linear_prepared_t(
                prep_mlp,
                g_t,
                x_cur,
                self.d_mlp_g.as_device_ptr(),
                sub_m,
                hi,
            )?;
            self.trunk_linear_prepared_t(
                prep_mlp,
                u_t,
                x_cur,
                self.d_mlp_u.as_device_ptr(),
                sub_m,
                hi,
            )?;
            let mut n_sw = (sub_m * inter0) as i32;
            let (mut pg, mut pu, mut ph) = (
                self.d_mlp_g.as_device_ptr(),
                self.d_mlp_u.as_device_ptr(),
                self.d_mlp_h.as_device_ptr(),
            );
            // SAFETY: d_mlp_{g,u,h} hold at least sub_m * inter0 elements.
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
            self.trunk_linear_t(
                d_t,
                self.d_mlp_h.as_device_ptr(),
                self.d_f2.as_device_ptr(),
                sub_m,
                hi,
            )?;
            self.launch_hc_post_slice(
                self.d_f2.as_device_ptr(),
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
            let prep_mlp = self.prepare_linear_input(x_cur, sub_m, rg_t.k, hi)?;
            self.trunk_linear_prepared_t(
                prep_mlp,
                rg_t,
                x_cur,
                self.d_router_logits.as_device_ptr(),
                sub_m,
                hi,
            )?;
            self.trunk_linear_prepared_t(
                prep_mlp,
                rd_t,
                x_cur,
                self.d_z_in.as_device_ptr() + (sub0 * HY4_D * 4) as u64,
                sub_m,
                hi,
            )?;
            {
                let (mut plg, mut pb, mut pidx, mut pw) = (
                    self.d_router_logits.as_device_ptr(),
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
        self.trunk_linear_prepared_t(
            prep_sh,
            sg,
            x_cur,
            self.d_mlp_g.as_device_ptr(),
            sub_m,
            hi,
        )?;
        self.trunk_linear_prepared_t(
            prep_sh,
            su,
            x_cur,
            self.d_mlp_u.as_device_ptr(),
            sub_m,
            hi,
        )?;
        {
            let mut n_sw = (sub_m * HY4_D) as i32;
            let (mut pg, mut pu, mut ph) = (
                self.d_mlp_g.as_device_ptr(),
                self.d_mlp_u.as_device_ptr(),
                self.d_mlp_h.as_device_ptr(),
            );
            // SAFETY: d_mlp_{g,u,h} hold at least sub_m * HY4_D elements.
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
            self.d_mlp_h.as_device_ptr(),
            self.d_f3m.as_device_ptr() + (sub0 * cfg.hidden * 4) as u64,
            sub_m,
            hi,
        )?;
        if sub0 == 0 && sub_m <= 8 {
            self.quantize_q8_chunk(self.d_z_in.as_device_ptr(), HY4_D, sub_m, self.moe_hi)?;
        }
        Ok(())
    }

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
            self.d_f2.as_device_ptr(),
            m,
            hi,
        )?;
        self.launch_hc_post_slice(
            self.d_f2.as_device_ptr(),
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
            && m * cfg.q_lora * 4 <= self.d_mlp_g.bytes()
            && m * cfg.q_lora * 4 <= self.d_mlp_u.bytes()
            && m * 576 * 4 <= self.d_mlp_h.bytes()
            && m * HY4_E * 4 <= self.d_mlp_g.bytes()
            && m * HY4_D * 4 <= self.d_z_in.bytes()
            && m * HY4_D * 4 <= self.d_mlp_g.bytes()
            && m * HY4_D * 4 <= self.d_mlp_u.bytes()
            && m * HY4_D * 4 <= self.d_mlp_h.bytes()
            && m * cfg.hidden * 4 <= self.d_f3m.bytes()
            && m * cfg.hidden * 4 <= self.d_cur.bytes()
            && f16_ok(l.q_a.format)
            && f16_ok(l.q_b.format)
            && f16_ok(l.kv_a.format)
            && f16_ok(l.linear_gate.format)
            && f16_ok(l.o_proj.format)
            && l.q_a.n * l.q_a.k <= self.max_w_f16_elems
            && l.kv_a.n * l.kv_a.k <= self.max_w_f16_elems
            && l.linear_gate.n * l.linear_gate.k <= self.max_w_f16_elems
            && l.o_proj.n * l.o_proj.k <= self.max_w_f16_elems
            && kv_b_bytes + q_b_bytes <= self.d_w_f16.bytes();
        if !basic {
            return false;
        }
        if il >= 1 {
            let moe_ok = l
                .router_gate
                .is_some_and(|t| f16_ok(t.format) && t.n * t.k <= self.max_w_f16_elems)
                && l.routed_down
                    .is_some_and(|t| f16_ok(t.format) && t.n * t.k <= self.max_w_f16_elems)
                && l.sh_gate
                    .is_some_and(|t| f16_ok(t.format) && t.n * t.k <= self.max_w_f16_elems)
                && l.sh_up
                    .is_some_and(|t| f16_ok(t.format) && t.n * t.k <= self.max_w_f16_elems)
                && l.sh_down
                    .is_some_and(|t| f16_ok(t.format) && t.n * t.k <= self.max_w_f16_elems)
                && l.routed_up
                    .is_some_and(|t| f16_ok(t.format) && t.n * t.k <= self.max_w_f16_elems);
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
            && 2 * sub_f16 <= self.d_z_in.bytes();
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
        &self,
        il: usize,
        m: usize,
        max_blocks: usize,
        hi: bool,
        fp16_i: i32,
        kv_q8_i: i32,
        p0_all: i32,
        swa_ring: i32,
    ) -> Result<(), String> {
        let cb = self
            .cublas
            .as_ref()
            .ok_or_else(|| "cublas required for hoisted prefill".to_string())?;
        let cfg = self.cfg();
        let l = &self.layers[il];

        self.launch_hc_pre_slice(&l.attn_hc, self.d_x.as_device_ptr(), 8, 0, m)?;
        let cur_f16_ptr = self.d_z_cpu.as_device_ptr();
        self.f32_to_f16_range(self.d_cur.as_device_ptr(), cur_f16_ptr, m * cfg.hidden)?;

        self.dequant_weight_to_f16(l.q_a.dev_ptr, l.q_a.format, l.q_a.n, l.q_a.k)?;
        cb.gemm_f16_tn_f32(
            self.d_w_f16.as_device_ptr(),
            cur_f16_ptr,
            self.d_mlp_g.as_device_ptr(),
            m,
            l.q_a.n,
            l.q_a.k,
            &self.stream,
        )?;
        {
            let (mut px, mut pw, mut py) = (
                self.d_mlp_g.as_device_ptr(),
                l.q_a_norm_ptr,
                self.d_mlp_u.as_device_ptr(),
            );
            let (mut d_i, mut m_i, mut eps, mut fr) =
                (cfg.q_lora as i32, m as i32, cfg.rms_eps, fp16_i);
            // SAFETY: d_mlp_g, q_a_norm_ptr, and d_mlp_u hold m rows of q_lora elements.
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
        }
        let qr_f16_ptr = self.d_x_f16.as_device_ptr();
        self.f32_to_f16_range(self.d_mlp_u.as_device_ptr(), qr_f16_ptr, m * cfg.q_lora)?;

        self.dequant_weight_to_f16(l.kv_a.dev_ptr, l.kv_a.format, l.kv_a.n, l.kv_a.k)?;
        cb.gemm_f16_tn_f32(
            self.d_w_f16.as_device_ptr(),
            cur_f16_ptr,
            self.d_mlp_h.as_device_ptr(),
            m,
            l.kv_a.n,
            l.kv_a.k,
            &self.stream,
        )?;

        let sub_f32 = ATTN_SUBCHUNK * l.nh * 256 * 4;
        let sub_f16 = ATTN_SUBCHUNK * l.nh * 256 * 2;
        let use_dsa8 = 2 * sub_f32 <= self.d_gate.bytes()
            && 3 * sub_f32 <= self.d_f3m.bytes()
            && 2 * sub_f32 <= self.d_y_pairs.bytes()
            && sub_f32 <= self.d_z_out.bytes()
            && 6 * sub_f16 <= self.d_cur.bytes()
            && 2 * sub_f16 <= self.d_z_in.bytes();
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
                self.d_z_in.as_device_ptr(),
                self.d_z_in.as_device_ptr() + sub_f16 as u64,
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

            self.dequant_weight_to_f16(
                l.linear_gate.dev_ptr,
                l.linear_gate.format,
                l.linear_gate.n,
                l.linear_gate.k,
            )?;
            if use_dsa8 {
                let m_g0 = gm.min(2 * ATTN_SUBCHUNK);
                cb.gemm_f16_tn_f32(
                    self.d_w_f16.as_device_ptr(),
                    cur_f16_ptr + (g0 * cfg.hidden * 2) as u64,
                    self.d_gate.as_device_ptr(),
                    m_g0,
                    l.linear_gate.n,
                    l.linear_gate.k,
                    &self.stream,
                )?;
                let m_g1 = gm.saturating_sub(2 * ATTN_SUBCHUNK).min(3 * ATTN_SUBCHUNK);
                if m_g1 > 0 {
                    cb.gemm_f16_tn_f32(
                        self.d_w_f16.as_device_ptr(),
                        cur_f16_ptr + ((g0 + 2 * ATTN_SUBCHUNK) * cfg.hidden * 2) as u64,
                        self.d_f3m.as_device_ptr(),
                        m_g1,
                        l.linear_gate.n,
                        l.linear_gate.k,
                        &self.stream,
                    )?;
                }
                let m_g2 = gm.saturating_sub(5 * ATTN_SUBCHUNK).min(2 * ATTN_SUBCHUNK);
                if m_g2 > 0 {
                    cb.gemm_f16_tn_f32(
                        self.d_w_f16.as_device_ptr(),
                        cur_f16_ptr + ((g0 + 5 * ATTN_SUBCHUNK) * cfg.hidden * 2) as u64,
                        self.d_y_pairs.as_device_ptr(),
                        m_g2,
                        l.linear_gate.n,
                        l.linear_gate.k,
                        &self.stream,
                    )?;
                }
                let m_g3 = gm.saturating_sub(7 * ATTN_SUBCHUNK);
                if m_g3 > 0 {
                    cb.gemm_f16_tn_f32(
                        self.d_w_f16.as_device_ptr(),
                        cur_f16_ptr + ((g0 + 7 * ATTN_SUBCHUNK) * cfg.hidden * 2) as u64,
                        self.d_z_out.as_device_ptr(),
                        m_g3,
                        l.linear_gate.n,
                        l.linear_gate.k,
                        &self.stream,
                    )?;
                }
            } else {
                for s in 0..n_subs {
                    let sub0 = g0 + s * ATTN_SUBCHUNK;
                    let sub_m = (g0 + gm - sub0).min(ATTN_SUBCHUNK);
                    cb.gemm_f16_tn_f32(
                        self.d_w_f16.as_device_ptr(),
                        cur_f16_ptr + (sub0 * cfg.hidden * 2) as u64,
                        gate_ptrs[s],
                        sub_m,
                        l.linear_gate.n,
                        l.linear_gate.k,
                        &self.stream,
                    )?;
                }
            }

            if l.kv_b_code == 0 {
                self.f32_to_f16_range(l.kv_b.dev_ptr, kv_b_f16_ptr, l.kv_b.n * l.kv_b.k)?;
            } else {
                let (mut pw, mut po) = (l.kv_b.dev_ptr, kv_b_f16_ptr);
                let (mut n_i, mut k_i, mut cid) =
                    (l.kv_b.n as i32, l.kv_b.k as i32, l.kv_b_code);
                // SAFETY: kv_b and kv_b_f16_ptr hold l.kv_b.n * l.kv_b.k elements within d_w_f16.
                unsafe {
                    let mut a: [*mut c_void; 5] = [
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut cid as *mut _ as *mut c_void,
                    ];
                    self.kernels.k_dequant_sk_f16.launch(
                        (l.kv_b.n as u32, 1, 1),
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

            for s in 0..n_subs {
                let sub0 = g0 + s * ATTN_SUBCHUNK;
                let sub_m = (g0 + gm - sub0).min(ATTN_SUBCHUNK);
                let p0 = p0_all + sub0 as i32;
                let pos_ptr = self.d_pos.as_device_ptr() + (sub0 * 4) as u64;
                let phys_dsa_ptr = self.d_phys_dsa.as_device_ptr() + (sub0 * 4) as u64;
                let phys_swa_ptr = self.d_phys_swa.as_device_ptr() + (sub0 * 4) as u64;
                let stage_swa = l.is_swa && (p0 + sub_m as i32 > cfg.window as i32);

                cb.gemm_f16_tn_f32(
                    q_b_f16_ptr,
                    qr_f16_ptr + (sub0 * cfg.q_lora * 2) as u64,
                    self.d_q_b.as_device_ptr(),
                    sub_m,
                    l.q_b.n,
                    l.q_b.k,
                    &self.stream,
                )?;

                {
                    let (mut pkva, mut pnw, mut pc, mut psl, mut ppos) = (
                        self.d_mlp_h.as_device_ptr() + (sub0 * 576 * 4) as u64,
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
                        q_f16_ptr,
                    );
                    let (mut m_i, mut nh_i, mut th, mut fr) =
                        (sub_m as i32, l.nh as i32, l.theta, fp16_i);
                    // SAFETY: d_qa, d_q_b, pos_ptr, and q_f16_ptr cover sub_m x l.nh queries.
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

            self.dequant_weight_to_f16(l.o_proj.dev_ptr, l.o_proj.format, l.o_proj.n, l.o_proj.k)?;
            if use_dsa8 {
                let m_o0 = gm.min(6 * ATTN_SUBCHUNK);
                cb.gemm_f16_tn_f32(
                    self.d_w_f16.as_device_ptr(),
                    self.d_cur.as_device_ptr(),
                    self.d_f3m.as_device_ptr(),
                    m_o0,
                    l.o_proj.n,
                    l.o_proj.k,
                    &self.stream,
                )?;
                let m_o1 = gm.saturating_sub(6 * ATTN_SUBCHUNK);
                if m_o1 > 0 {
                    cb.gemm_f16_tn_f32(
                        self.d_w_f16.as_device_ptr(),
                        self.d_z_in.as_device_ptr(),
                        self.d_f3m.as_device_ptr() + (6 * ATTN_SUBCHUNK * cfg.hidden * 4) as u64,
                        m_o1,
                        l.o_proj.n,
                        l.o_proj.k,
                        &self.stream,
                    )?;
                }
            } else {
                let m01 = gm.min(2 * ATTN_SUBCHUNK);
                cb.gemm_f16_tn_f32(
                    self.d_w_f16.as_device_ptr(),
                    self.d_gate.as_device_ptr(),
                    self.d_f3m.as_device_ptr(),
                    m01,
                    l.o_proj.n,
                    l.o_proj.k,
                    &self.stream,
                )?;
                let m23 = gm.saturating_sub(2 * ATTN_SUBCHUNK);
                if m23 > 0 {
                    cb.gemm_f16_tn_f32(
                        self.d_w_f16.as_device_ptr(),
                        self.d_y_pairs.as_device_ptr(),
                        self.d_f3m.as_device_ptr() + (2 * ATTN_SUBCHUNK * cfg.hidden * 4) as u64,
                        m23,
                        l.o_proj.n,
                        l.o_proj.k,
                        &self.stream,
                    )?;
                }
            }
            self.launch_hc_post_slice(
                self.d_f3m.as_device_ptr(),
                0,
                l.post_proj_norm_ptr,
                g0,
                gm,
            )?;

            g0 += gm;
        }

        self.launch_hc_pre_slice(&l.mlp_hc, self.d_x.as_device_ptr(), 8, 0, m)?;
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
            let mut sub0 = 0usize;
            while sub0 < m {
                let sub_m = (m - sub0).min(ATTN_SUBCHUNK);
                let x_cur = self.d_cur.as_device_ptr() + (sub0 * cfg.hidden * 4) as u64;
                let prep_mlp = self.prepare_linear_input(x_cur, sub_m, g_t.k, hi)?;
                self.trunk_linear_prepared_t(
                    prep_mlp,
                    g_t,
                    x_cur,
                    self.d_mlp_g.as_device_ptr(),
                    sub_m,
                    hi,
                )?;
                self.trunk_linear_prepared_t(
                    prep_mlp,
                    u_t,
                    x_cur,
                    self.d_mlp_u.as_device_ptr(),
                    sub_m,
                    hi,
                )?;
                let mut n_sw = (sub_m * inter0) as i32;
                let (mut pg, mut pu, mut ph) = (
                    self.d_mlp_g.as_device_ptr(),
                    self.d_mlp_u.as_device_ptr(),
                    self.d_mlp_h.as_device_ptr(),
                );
                // SAFETY: d_mlp_{g,u,h} hold at least sub_m * inter0 elements.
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
                self.trunk_linear_t(
                    d_t,
                    self.d_mlp_h.as_device_ptr(),
                    self.d_f2.as_device_ptr(),
                    sub_m,
                    hi,
                )?;
                self.launch_hc_post_slice(
                    self.d_f2.as_device_ptr(),
                    0,
                    l.dense_post_norm_ptr,
                    sub0,
                    sub_m,
                )?;
                sub0 += sub_m;
            }
        } else {
            let rg_t = l
                .router_gate
                .as_ref()
                .ok_or_else(|| format!("missing router_gate on layer {il}"))?;
            let rd_t = l
                .routed_down
                .as_ref()
                .ok_or_else(|| format!("missing routed_down on layer {il}"))?;
            self.f32_to_f16_range(self.d_cur.as_device_ptr(), cur_f16_ptr, m * cfg.hidden)?;
            self.dequant_weight_to_f16(rg_t.dev_ptr, rg_t.format, rg_t.n, rg_t.k)?;
            cb.gemm_f16_tn_f32(
                self.d_w_f16.as_device_ptr(),
                cur_f16_ptr,
                self.d_mlp_g.as_device_ptr(),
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
                    self.d_mlp_g.as_device_ptr(),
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
            self.d_mlp_g.as_device_ptr(),
            m,
            sg.n,
            sg.k,
            &self.stream,
        )?;
        self.dequant_weight_to_f16(su.dev_ptr, su.format, su.n, su.k)?;
        cb.gemm_f16_tn_f32(
            self.d_w_f16.as_device_ptr(),
            cur_f16_ptr,
            self.d_mlp_u.as_device_ptr(),
            m,
            su.n,
            su.k,
            &self.stream,
        )?;
        {
            let mut n_sw = (m * HY4_D) as i32;
            let (mut pg, mut pu, mut ph) = (
                self.d_mlp_g.as_device_ptr(),
                self.d_mlp_u.as_device_ptr(),
                self.d_mlp_h.as_device_ptr(),
            );
            // SAFETY: d_mlp_{g,u,h} hold at least m * HY4_D elements.
            unsafe {
                let mut a: [*mut c_void; 4] = [
                    &mut pg as *mut _ as *mut c_void,
                    &mut pu as *mut _ as *mut c_void,
                    &mut ph as *mut _ as *mut c_void,
                    &mut n_sw as *mut _ as *mut c_void,
                ];
                self.kernels.k_swiglu_unclamped.launch(
                    (((m * HY4_D + 255) / 256) as u32, 1, 1),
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
            m * HY4_D,
        )?;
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
        self.launch_hc_pre_t(&self.head.hc_head, x_dptr, 4, n_rows)?;
        self.trunk_linear_t(
            &self.head.lm_head,
            self.d_cur.as_device_ptr(),
            self.d_logits.as_device_ptr(),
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
}
