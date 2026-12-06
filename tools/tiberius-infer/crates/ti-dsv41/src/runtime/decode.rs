use std::ffi::c_void;
use std::time::Instant;

use ti_cuda::{CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_32F};
use ti_format::gguf::GgmlType;

use crate::dspark::DSPARK_CAPTURE_MAX_M;
use crate::engram::{
    engram_hash_histories, engram_hash_sequence, gather_engram_rows_f32, gather_engram_rows_pread,
};
use crate::kv::{DSV41_COMP_STRIDE, DSV41_HEAD_DIM, DSV41_MAX_SPEC_M};
use crate::quants::dequantize_row_q5_k;
use crate::vcache::VramExpertLoc;

use super::cuda_graphs::GraphCaptureState;
use super::prefill::PrefillProfileState;
use super::{
    align256, div_ceil, dsv4_rope_attn_factor, pin_mut_slice, pin_slice, DevWeight, Dsv41Runtime,
    MoeGroupDesc, ATTN_SUBCHUNK, BLOCK_Q8_1_BYTES, FP16_STAGE_BYTES, MAX_GROUPED_MOE_DESCS,
};

impl Dsv41Runtime {
    pub(super) fn f32_to_f16(&self, src: u64, dst: u64, n: usize) -> Result<(), String> {
        let mut s_p = src;
        let mut d_p = dst;
        let mut n_i = n as i32;
        unsafe {
            self.kernels.f32_to_f16.launch(
                (div_ceil(div_ceil(n, 4) as usize, 256), 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut s_p as *mut _ as *mut c_void,
                    &mut d_p as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub(super) fn dequant_weight_f16(&self, w: DevWeight, dst_f16: u64) -> Result<(), String> {
        let mut w_p = self.weight_bufs[w.buf_idx].as_device_ptr();
        let mut dst_p = dst_f16;
        let mut n_i = w.n_out as i32;
        let mut k_i = w.k_in as i32;
        match w.ty {
            GgmlType::Q5_K => unsafe {
                let nb = w.k_in >> 8;
                self.kernels.dequant_q5_k_f16.launch(
                    (div_ceil(w.n_out * nb, 8), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut w_p as *mut _ as *mut c_void,
                        &mut dst_p as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                    ],
                )
            },
            GgmlType::Q8_0 => unsafe {
                let nb = w.k_in >> 5;
                if w.is_q8_0_soa {
                    let mut row_off_i = 0i32;
                    let mut n_sub_i = w.n_out as i32;
                    self.kernels.dequant_q8_0_soa_f16.launch(
                        (div_ceil(w.n_out * nb, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w_p as *mut _ as *mut c_void,
                            &mut dst_p as *mut _ as *mut c_void,
                            &mut row_off_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut n_sub_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                } else {
                    self.kernels.dequant_q8_0_f16.launch(
                        (div_ceil(w.n_out * nb, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w_p as *mut _ as *mut c_void,
                            &mut dst_p as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                }
            },
            GgmlType::BF16 => unsafe {
                let mut elems = (w.n_out * w.k_in) as i32;
                self.kernels.dequant_bf16_f16.launch(
                    (div_ceil(div_ceil(w.n_out * w.k_in, 4) as usize, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut w_p as *mut _ as *mut c_void,
                        &mut dst_p as *mut _ as *mut c_void,
                        &mut elems as *mut _ as *mut c_void,
                    ],
                )
            },
            GgmlType::F32 => self.f32_to_f16(w_p, dst_f16, w.n_out * w.k_in),
            other => Err(format!("unsupported dequant_weight_f16 type {other:?}")),
        }
    }

    pub(super) fn quantize_q8_1(&self, x_dev: u64, q8_1_dev: u64, rows: usize, k_in: usize) -> Result<(), String> {
        let mut x = x_dev;
        let mut out = q8_1_dev;
        let mut r_i = rows as i32;
        let mut k_i = k_in as i32;
        let nb = rows * (k_in >> 5);
        unsafe {
            self.kernels.quantize_q8_1.launch(
                (div_ceil(nb, 4), 1, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut out as *mut _ as *mut c_void,
                    &mut r_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub(super) fn matmul_q8_1(
        &self,
        w: DevWeight,
        x_q8_1_dev: u64,
        x_f32_dev: u64,
        y_dev: u64,
        m: usize,
    ) -> Result<(), String> {
        debug_assert!(m <= 8);
        if !matches!(w.ty, GgmlType::Q5_K | GgmlType::Q8_0) {
            return self.matmul(w, x_f32_dev, y_dev, m, true);
        }
        let mut w_ptr = self.weight_bufs[w.buf_idx].as_device_ptr();
        let mut xq = x_q8_1_dev;
        let mut y_ptr = y_dev;
        let mut n_i = w.n_out as i32;
        let mut k_i = w.k_in as i32;
        if m == 1 {
            let (func, grid_x, block_x) = match w.ty {
                GgmlType::Q5_K => {
                    let nb = w.k_in >> 8;
                    if self.opt_r2_q5k && w.n_out <= 8192 && nb <= 12 && (nb % 3) == 0 && nb >= 3 {
                        (&self.kernels.gemv_q5_k_q8_1_m1_2rows_sk3, div_ceil(w.n_out, 4), 192u32)
                    } else if self.opt_r2_q5k && w.n_out >= 2048 && w.n_out <= 8192 && nb >= 16 && (nb & 3) == 0 {
                        (&self.kernels.gemv_q5_k_q8_1_m1_2rows_sk4, div_ceil(w.n_out, 2), 128u32)
                    } else if w.n_out < 1024 {
                        (&self.kernels.gemv_q5_k_q8_1_m1_splitk, div_ceil(w.n_out, 2), 128u32)
                    } else if w.n_out <= 8192 && w.k_in >= 512 {
                        (&self.kernels.gemv_q5_k_q8_1_m1_2rows_halfk, div_ceil(w.n_out, 4), 128u32)
                    } else {
                        (&self.kernels.gemv_q5_k_q8_1_m1_2rows, div_ceil(w.n_out, 8), 128u32)
                    }
                }
                GgmlType::Q8_0 => {
                    if w.is_q8_0_soa {
                        if w.n_out <= 2048 {
                            (&self.kernels.gemv_q8_0_soa_q8_1_m1_sk2, div_ceil(w.n_out, 2), 128u32)
                        } else {
                            (&self.kernels.gemv_q8_0_soa_q8_1_m1_2rows, div_ceil(w.n_out, 8), 128u32)
                        }
                    } else if w.n_out <= 2048 {
                        (&self.kernels.gemv_q8_0_q8_1_m1_splitk, w.n_out as u32, 128u32)
                    } else if self.opt_trunk {
                        (&self.kernels.gemv_q8_0_q8_1_m1_2rows, div_ceil(w.n_out, 8), 128u32)
                    } else {
                        (&self.kernels.gemv_q8_0_q8_1_m1, div_ceil(w.n_out, 4), 128u32)
                    }
                }
                _ => unreachable!(),
            };
            return unsafe {
                func.launch(
                    (grid_x, 1, 1),
                    (block_x, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut w_ptr as *mut _ as *mut c_void,
                        &mut xq as *mut _ as *mut c_void,
                        &mut y_ptr as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                    ],
                )
            };
        }
        let mut m_i = m as i32;
        let (func, grid_x) = match w.ty {
            GgmlType::Q5_K => {
                if w.n_out <= 2048 {
                    (&self.kernels.gemv_q5_k_q8_1_splitk, w.n_out as u32)
                } else if (2..=5).contains(&m) {
                    (&self.kernels.gemv_q5_k_q8_1_mt_2rows, div_ceil(w.n_out, 8))
                } else {
                    (&self.kernels.gemv_q5_k_q8_1, div_ceil(w.n_out, 4))
                }
            }
            GgmlType::Q8_0 => {
                if w.is_q8_0_soa {
                    if (2..=5).contains(&m) && w.n_out >= 2048 {
                        (&self.kernels.gemv_q8_0_soa_q8_1_mt_2rows, div_ceil(w.n_out, 8))
                    } else {
                        (&self.kernels.gemv_q8_0_soa_q8_1_mt, div_ceil(w.n_out, 4))
                    }
                } else if w.n_out <= 2048 {
                    (&self.kernels.gemv_q8_0_q8_1_splitk, w.n_out as u32)
                } else {
                    (&self.kernels.gemv_q8_0_q8_1, div_ceil(w.n_out, 4))
                }
            }
            _ => unreachable!(),
        };
        unsafe {
            func.launch(
                (grid_x, 1, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut w_ptr as *mut _ as *mut c_void,
                    &mut xq as *mut _ as *mut c_void,
                    &mut y_ptr as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub(super) fn matmul(&self, w: DevWeight, x_dev: u64, y_dev: u64, m: usize, force_gemv: bool) -> Result<(), String> {
        let mut w_ptr = self.weight_bufs[w.buf_idx].as_device_ptr();
        let mut x_ptr = x_dev;
        let mut y_ptr = y_dev;
        let mut m_i = m as i32;
        let mut n_i = w.n_out as i32;
        let mut k_i = w.k_in as i32;

        if self.use_trunk_q8_1 && m <= 8 && matches!(w.ty, GgmlType::Q5_K | GgmlType::Q8_0) {
            if !force_gemv || w.ty == GgmlType::Q5_K || w.ty == GgmlType::Q8_0 {
                self.quantize_q8_1(x_dev, self.x_q8_1.as_device_ptr(), m, w.k_in)?;
                return self.matmul_q8_1(w, self.x_q8_1.as_device_ptr(), x_dev, y_dev, m);
            }
        }

        if m <= 16 || force_gemv {
            if w.ty == GgmlType::F32 {
                if self.use_f32_splitk && m <= 8 && (w.k_in & 3) == 0 {
                    return unsafe {
                        self.kernels.gemv_f32_f32.launch(
                            (w.n_out as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut w_ptr as *mut _ as *mut c_void,
                                &mut x_ptr as *mut _ as *mut c_void,
                                &mut y_ptr as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )
                    };
                }
                return unsafe {
                    self.kernels.gemv_f32_f32_batched.launch(
                        (div_ceil(w.n_out, 4), m as u32, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w_ptr as *mut _ as *mut c_void,
                            &mut x_ptr as *mut _ as *mut c_void,
                            &mut y_ptr as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                };
            }
            if w.ty == GgmlType::BF16 && self.opt_trunk && m <= 8 && (w.k_in & 7) == 0 {
                if m == 1 {
                    let (func, gx) = if self.opt_r2_hc {
                        (&self.kernels.gemv_bf16_f32_m1_3rows, div_ceil(w.n_out, 3))
                    } else {
                        (&self.kernels.gemv_bf16_f32_m1_vec, div_ceil(w.n_out, 2))
                    };
                    return unsafe {
                        func.launch(
                            (gx, 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut w_ptr as *mut _ as *mut c_void,
                                &mut x_ptr as *mut _ as *mut c_void,
                                &mut y_ptr as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )
                    };
                }
                return unsafe {
                    self.kernels.gemv_bf16_f32_vec.launch(
                        (div_ceil(w.n_out, 2), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w_ptr as *mut _ as *mut c_void,
                            &mut x_ptr as *mut _ as *mut c_void,
                            &mut y_ptr as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                };
            }
            let func = match w.ty {
                GgmlType::Q5_K => &self.kernels.gemv_q5_k_f32,
                GgmlType::Q8_0 => {
                    if w.is_q8_0_soa {
                        &self.kernels.gemv_q8_0_soa_f32
                    } else {
                        &self.kernels.gemv_q8_0_f32
                    }
                }
                GgmlType::BF16 => &self.kernels.gemv_bf16_f32,
                other => return Err(format!("unsupported matmul weight type {other:?}")),
            };
            unsafe {
                func.launch(
                    (div_ceil(w.n_out, 4), m as u32, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut w_ptr as *mut _ as *mut c_void,
                        &mut x_ptr as *mut _ as *mut c_void,
                        &mut y_ptr as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                    ],
                )
            }
        } else {
            let x_f16_ptr = self.x_f16_stage.as_device_ptr();
            self.f32_to_f16(x_ptr, x_f16_ptr, m * w.k_in)?;

            let row_w_bytes = w.ty.nbytes(w.k_in).map_err(|e| e.to_string())?;
            let max_rows_stage = (FP16_STAGE_BYTES / (w.k_in * 2)).max(1);
            let mut row_off = 0usize;
            while row_off < w.n_out {
                let n_sub = (w.n_out - row_off).min(max_rows_stage);
                let mut w_sub = w_ptr + (row_off * row_w_bytes) as u64;
                let mut w_f16_ptr = self.w_f16_stage.as_device_ptr();
                let mut n_sub_i = n_sub as i32;
                match w.ty {
                    GgmlType::Q5_K => unsafe {
                        let nb = w.k_in >> 8;
                        self.kernels.dequant_q5_k_f16.launch(
                            (div_ceil(n_sub * nb, 8), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut w_sub as *mut _ as *mut c_void,
                                &mut w_f16_ptr as *mut _ as *mut c_void,
                                &mut n_sub_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    },
                    GgmlType::Q8_0 => unsafe {
                        let nb = w.k_in >> 5;
                        if w.is_q8_0_soa {
                            let mut w_base = w_ptr;
                            let mut ro_i = row_off as i32;
                            let mut nt_i = w.n_out as i32;
                            self.kernels.dequant_q8_0_soa_f16.launch(
                                (div_ceil(n_sub * nb, 8), 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut [
                                    &mut w_base as *mut _ as *mut c_void,
                                    &mut w_f16_ptr as *mut _ as *mut c_void,
                                    &mut ro_i as *mut _ as *mut c_void,
                                    &mut nt_i as *mut _ as *mut c_void,
                                    &mut n_sub_i as *mut _ as *mut c_void,
                                    &mut k_i as *mut _ as *mut c_void,
                                ],
                            )?;
                        } else {
                            self.kernels.dequant_q8_0_f16.launch(
                                (div_ceil(n_sub * nb, 8), 1, 1),
                                (256, 1, 1),
                                0,
                                &self.stream,
                                &mut [
                                    &mut w_sub as *mut _ as *mut c_void,
                                    &mut w_f16_ptr as *mut _ as *mut c_void,
                                    &mut n_sub_i as *mut _ as *mut c_void,
                                    &mut k_i as *mut _ as *mut c_void,
                                ],
                            )?;
                        }
                    },
                    GgmlType::BF16 => unsafe {
                        let mut elems = (n_sub * w.k_in) as i32;
                        self.kernels.dequant_bf16_f16.launch(
                            (div_ceil(div_ceil(n_sub * w.k_in, 4) as usize, 256), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut w_sub as *mut _ as *mut c_void,
                                &mut w_f16_ptr as *mut _ as *mut c_void,
                                &mut elems as *mut _ as *mut c_void,
                            ],
                        )?;
                    },
                    GgmlType::F32 => {
                        if m <= 32 {
                            return self.matmul(w, x_dev, y_dev, m, true);
                        }
                        self.f32_to_f16(w_sub, w_f16_ptr, n_sub * w.k_in)?;
                    }
                    other => return Err(format!("unsupported batched weight type {other:?}")),
                }

                let c_sub = y_dev + (row_off * 4) as u64;
                self._cublas.gemm_strided_batched_f16_in(
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    n_sub,
                    m,
                    w.k_in,
                    1.0,
                    w_f16_ptr,
                    w.k_in,
                    0,
                    x_f16_ptr,
                    w.k_in,
                    0,
                    0.0,
                    c_sub,
                    CUDA_R_32F,
                    w.n_out,
                    0,
                    1,
                    &self.stream,
                )?;
                row_off += n_sub;
            }
            Ok(())
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn matmul_iq_vram(
        &self,
        ty: GgmlType,
        w_ptr: u64,
        x_q8_1_or_f32: u64,
        is_q8_1: bool,
        x_already_f16: bool,
        y_dev: u64,
        m: usize,
        n_out: usize,
        k_in: usize,
        is_soa: bool,
    ) -> Result<(), String> {
        if m <= 8 && is_q8_1 {
            let mut wp = w_ptr;
            let mut xp = x_q8_1_or_f32;
            let mut yp = y_dev;
            let mut m_i = m as i32;
            let mut n_i = n_out as i32;
            let mut k_i = k_in as i32;
            let mut ks = self.d_ksigns_iq2xs.as_device_ptr();
            if is_soa {
                let (func, mut gr) = match ty {
                    GgmlType::IQ2_XXS => (&self.kernels.gemv_iq2_xxs_soa16_q8_1, self.d_iq2xxs_grid.as_device_ptr()),
                    GgmlType::IQ2_XS => (&self.kernels.gemv_iq2_xs_soa16_q8_1, self.d_iq2xs_grid.as_device_ptr()),
                    GgmlType::IQ2_S => (&self.kernels.gemv_iq2_s_soa16_q8_1, self.d_iq2s_grid.as_device_ptr()),
                    GgmlType::IQ3_XXS => (&self.kernels.gemv_iq3_xxs_soa16_q8_1, self.d_iq3xxs_grid.as_device_ptr()),
                    GgmlType::IQ1_M => (&self.kernels.gemv_iq1_m_soa16_q8_1, self.d_iq1s_grid.as_device_ptr()),
                    other => return Err(format!("unsupported SoA16 IQ type {other:?}")),
                };
                return unsafe {
                    func.launch(
                        (div_ceil(n_out, 128), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xp as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut gr as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                };
            }
            match ty {
                GgmlType::IQ2_XXS => unsafe {
                    let mut gr = self.d_iq2xxs_grid.as_device_ptr();
                    self.kernels.gemv_iq2_xxs_q8_1.launch(
                        (div_ceil(n_out, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xp as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut gr as *mut _ as *mut c_void,
                            &mut ks as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                },
                GgmlType::IQ2_XS => unsafe {
                    let mut gr = self.d_iq2xs_grid.as_device_ptr();
                    self.kernels.gemv_iq2_xs_q8_1.launch(
                        (div_ceil(n_out, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xp as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut gr as *mut _ as *mut c_void,
                            &mut ks as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                },
                GgmlType::IQ2_S => unsafe {
                    let mut gr = self.d_iq2s_grid.as_device_ptr();
                    self.kernels.gemv_iq2_s_q8_1.launch(
                        (div_ceil(n_out, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xp as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut gr as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                },
                GgmlType::IQ3_XXS => unsafe {
                    let mut gr = self.d_iq3xxs_grid.as_device_ptr();
                    self.kernels.gemv_iq3_xxs_q8_1.launch(
                        (div_ceil(n_out, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xp as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut gr as *mut _ as *mut c_void,
                            &mut ks as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                },
                GgmlType::IQ1_M => unsafe {
                    let mut gr = self.d_iq1s_grid.as_device_ptr();
                    self.kernels.gemv_iq1_m_q8_1.launch(
                        (div_ceil(n_out, 16), 1, 1),
                        (512, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xp as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut gr as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                },
                other => Err(format!("unsupported IQ type {other:?}")),
            }
        } else {
            let mut wp = w_ptr;
            let mut wf = self.w_f16_stage.as_device_ptr();
            let mut n_i = n_out as i32;
            let mut k_i = k_in as i32;
            let mut ks = self.d_ksigns_iq2xs.as_device_ptr();
            let nb = k_in >> 8;
            if is_soa {
                let n_tile_blks = (n_out >> 4) * nb;
                let (func, mut gr) = match ty {
                    GgmlType::IQ2_XXS => (&self.kernels.dequant_iq2_xxs_soa16_f16, self.d_iq2xxs_grid.as_device_ptr()),
                    GgmlType::IQ2_XS => (&self.kernels.dequant_iq2_xs_soa16_f16, self.d_iq2xs_grid.as_device_ptr()),
                    GgmlType::IQ2_S => (&self.kernels.dequant_iq2_s_soa16_f16, self.d_iq2s_grid.as_device_ptr()),
                    GgmlType::IQ3_XXS => (&self.kernels.dequant_iq3_xxs_soa16_f16, self.d_iq3xxs_grid.as_device_ptr()),
                    GgmlType::IQ1_M => (&self.kernels.dequant_iq1_m_soa16_f16, self.d_iq1s_grid.as_device_ptr()),
                    other => return Err(format!("unsupported SoA16 IQ type {other:?}")),
                };
                unsafe {
                    func.launch(
                        (div_ceil(n_tile_blks, 8), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut wf as *mut _ as *mut c_void,
                            &mut gr as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            } else {
                match ty {
                    GgmlType::IQ2_XXS => unsafe {
                        let mut gr = self.d_iq2xxs_grid.as_device_ptr();
                        self.kernels.dequant_iq2_xxs_f16.launch(
                            (div_ceil(n_out * nb, 8), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut wf as *mut _ as *mut c_void,
                                &mut gr as *mut _ as *mut c_void,
                                &mut ks as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    },
                    GgmlType::IQ2_XS => unsafe {
                        let mut gr = self.d_iq2xs_grid.as_device_ptr();
                        self.kernels.dequant_iq2_xs_f16.launch(
                            (div_ceil(n_out * nb, 8), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut wf as *mut _ as *mut c_void,
                                &mut gr as *mut _ as *mut c_void,
                                &mut ks as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    },
                    GgmlType::IQ2_S => unsafe {
                        let mut gr = self.d_iq2s_grid.as_device_ptr();
                        self.kernels.dequant_iq2_s_f16.launch(
                            (div_ceil(n_out * nb, 8), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut wf as *mut _ as *mut c_void,
                                &mut gr as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    },
                    GgmlType::IQ3_XXS => unsafe {
                        let mut gr = self.d_iq3xxs_grid.as_device_ptr();
                        self.kernels.dequant_iq3_xxs_f16.launch(
                            (div_ceil(n_out * nb, 8), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut wf as *mut _ as *mut c_void,
                                &mut gr as *mut _ as *mut c_void,
                                &mut ks as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    },
                    GgmlType::IQ1_M => unsafe {
                        let mut gr = self.d_iq1s_grid.as_device_ptr();
                        self.kernels.dequant_iq1_m_f16.launch(
                            (div_ceil(n_out * nb, 16), 1, 1),
                            (512, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut wf as *mut _ as *mut c_void,
                                &mut gr as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    },
                    other => return Err(format!("unsupported IQ type {other:?}")),
                }
            }
            let xf = self.x_f16_stage.as_device_ptr();
            if !x_already_f16 {
                self.f32_to_f16(x_q8_1_or_f32, xf, m * k_in)?;
            }
            self._cublas.gemm_f16_tn_f32(wf, xf, y_dev, m, n_out, k_in, &self.stream)
        }
    }

    pub(super) fn launch_moe6_gate_up_swiglu(
        &self,
        ty: GgmlType,
        g_ptrs: &[u64; 6],
        u_ptrs: &[u64; 6],
        n_hits: usize,
        ff_exp: usize,
        k_in: usize,
        clamp: f32,
    ) -> Result<(), String> {
        let (mut g0, mut g1, mut g2, mut g3, mut g4, mut g5) = (g_ptrs[0], g_ptrs[1], g_ptrs[2], g_ptrs[3], g_ptrs[4], g_ptrs[5]);
        let (mut u0, mut u1, mut u2, mut u3, mut u4, mut u5) = (u_ptrs[0], u_ptrs[1], u_ptrs[2], u_ptrs[3], u_ptrs[4], u_ptrs[5]);
        let mut xq = self.gpu_moe_q8_x.as_device_ptr();
        let mut mid = self.gpu_moe_gate.as_device_ptr();
        let mut nh_i = n_hits as i32;
        let mut ff_i = ff_exp as i32;
        let mut k_i = k_in as i32;
        let mut cl = clamp;
        let (func, mut gr, grid_x, block_x) = match ty {
            GgmlType::IQ2_XXS => (
                &self.kernels.moe6_iq2_xxs_gate_up_swiglu,
                self.d_iq2xxs_grid.as_device_ptr(),
                div_ceil(ff_exp, 8),
                256u32,
            ),
            GgmlType::IQ2_XS => (
                &self.kernels.moe6_iq2_xs_gate_up_swiglu,
                self.d_iq2xs_grid.as_device_ptr(),
                div_ceil(ff_exp, 8),
                256u32,
            ),
            GgmlType::IQ2_S => (
                &self.kernels.moe6_iq2_s_gate_up_swiglu,
                self.d_iq2s_grid.as_device_ptr(),
                div_ceil(ff_exp, 8),
                256u32,
            ),
            GgmlType::IQ3_XXS => (
                &self.kernels.moe6_iq3_xxs_gate_up_swiglu,
                self.d_iq3xxs_grid.as_device_ptr(),
                div_ceil(ff_exp, 8),
                256u32,
            ),
            GgmlType::IQ1_M => (
                &self.kernels.moe6_iq1_m_gate_up_swiglu,
                self.d_iq1s_grid.as_device_ptr(),
                div_ceil(ff_exp, 32),
                512u32,
            ),
            other => return Err(format!("unsupported moe6 IQ type {other:?}")),
        };
        unsafe {
            func.launch(
                (grid_x, n_hits as u32, 1),
                (block_x, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut g0 as *mut _ as *mut c_void, &mut g1 as *mut _ as *mut c_void, &mut g2 as *mut _ as *mut c_void,
                    &mut g3 as *mut _ as *mut c_void, &mut g4 as *mut _ as *mut c_void, &mut g5 as *mut _ as *mut c_void,
                    &mut u0 as *mut _ as *mut c_void, &mut u1 as *mut _ as *mut c_void, &mut u2 as *mut _ as *mut c_void,
                    &mut u3 as *mut _ as *mut c_void, &mut u4 as *mut _ as *mut c_void, &mut u5 as *mut _ as *mut c_void,
                    &mut xq as *mut _ as *mut c_void, &mut mid as *mut _ as *mut c_void,
                    &mut gr as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void, &mut ff_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub(super) fn launch_moe6_down_add(
        &self,
        ty: GgmlType,
        d_ptrs: &[u64; 6],
        weights: &[f32; 6],
        n_hits: usize,
        n_out: usize,
        k_in: usize,
        dst_cur: u64,
    ) -> Result<(), String> {
        let (mut d0, mut d1, mut d2, mut d3, mut d4, mut d5) = (d_ptrs[0], d_ptrs[1], d_ptrs[2], d_ptrs[3], d_ptrs[4], d_ptrs[5]);
        let (mut w0, mut w1, mut w2, mut w3, mut w4, mut w5) = (weights[0], weights[1], weights[2], weights[3], weights[4], weights[5]);
        let mut midq = self.gpu_moe_q8_mid.as_device_ptr();
        let mut dst = dst_cur;
        let mut nh_i = n_hits as i32;
        let mut n_i = n_out as i32;
        let mut k_i = k_in as i32;
        let (func, mut gr, grid_x, block_x) = match ty {
            GgmlType::IQ2_XXS => (
                &self.kernels.moe6_iq2_xxs_down_add,
                self.d_iq2xxs_grid.as_device_ptr(),
                div_ceil(n_out, 16),
                256u32,
            ),
            GgmlType::IQ2_XS => (
                &self.kernels.moe6_iq2_xs_down_add,
                self.d_iq2xs_grid.as_device_ptr(),
                div_ceil(n_out, 16),
                256u32,
            ),
            GgmlType::IQ2_S => (
                &self.kernels.moe6_iq2_s_down_add,
                self.d_iq2s_grid.as_device_ptr(),
                div_ceil(n_out, 16),
                256u32,
            ),
            GgmlType::IQ3_XXS => (
                &self.kernels.moe6_iq3_xxs_down_add,
                self.d_iq3xxs_grid.as_device_ptr(),
                div_ceil(n_out, 16),
                256u32,
            ),
            GgmlType::IQ1_M => (
                &self.kernels.moe6_iq1_m_down_add,
                self.d_iq1s_grid.as_device_ptr(),
                div_ceil(n_out, 32),
                512u32,
            ),
            other => return Err(format!("unsupported moe6 IQ type {other:?}")),
        };
        unsafe {
            func.launch(
                (grid_x, n_hits as u32, 1),
                (block_x, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut d0 as *mut _ as *mut c_void, &mut d1 as *mut _ as *mut c_void, &mut d2 as *mut _ as *mut c_void,
                    &mut d3 as *mut _ as *mut c_void, &mut d4 as *mut _ as *mut c_void, &mut d5 as *mut _ as *mut c_void,
                    &mut w0 as *mut _ as *mut c_void, &mut w1 as *mut _ as *mut c_void, &mut w2 as *mut _ as *mut c_void,
                    &mut w3 as *mut _ as *mut c_void, &mut w4 as *mut _ as *mut c_void, &mut w5 as *mut _ as *mut c_void,
                    &mut midq as *mut _ as *mut c_void, &mut dst as *mut _ as *mut c_void,
                    &mut gr as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void, &mut n_i as *mut _ as *mut c_void, &mut k_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_moe6_gate_up_swiglu_q8(
        &self,
        ty: GgmlType,
        g_ptrs: &[u64; 6],
        u_ptrs: &[u64; 6],
        n_hits: usize,
        ff_exp: usize,
        k_in: usize,
        clamp: f32,
        is_soa: bool,
    ) -> Result<(), String> {
        let (mut g0, mut g1, mut g2, mut g3, mut g4, mut g5) = (g_ptrs[0], g_ptrs[1], g_ptrs[2], g_ptrs[3], g_ptrs[4], g_ptrs[5]);
        let (mut u0, mut u1, mut u2, mut u3, mut u4, mut u5) = (u_ptrs[0], u_ptrs[1], u_ptrs[2], u_ptrs[3], u_ptrs[4], u_ptrs[5]);
        let mut xq = self.gpu_moe_q8_x.as_device_ptr();
        let mut midq = self.gpu_moe_q8_mid.as_device_ptr();
        let mut nh_i = n_hits as i32;
        let mut ff_i = ff_exp as i32;
        let mut k_i = k_in as i32;
        let mut cl = clamp;
        if is_soa {
            let (func, mut gr) = match ty {
                GgmlType::IQ1_M => (&self.kernels.moe6_iq1_m_soa16_gate_up_swiglu_q8, self.d_iq1s_grid.as_device_ptr()),
                GgmlType::IQ2_XXS => (&self.kernels.moe6_iq2_xxs_soa16_gate_up_swiglu_q8, self.d_iq2xxs_grid.as_device_ptr()),
                GgmlType::IQ2_XS => (&self.kernels.moe6_iq2_xs_soa16_gate_up_swiglu_q8, self.d_iq2xs_grid.as_device_ptr()),
                GgmlType::IQ2_S => (&self.kernels.moe6_iq2_s_soa16_gate_up_swiglu_q8, self.d_iq2s_grid.as_device_ptr()),
                GgmlType::IQ3_XXS => (&self.kernels.moe6_iq3_xxs_soa16_gate_up_swiglu_q8, self.d_iq3xxs_grid.as_device_ptr()),
                other => return Err(format!("unsupported SoA16 moe6 gate IQ type {other:?}")),
            };
            let grid_x = (n_hits * (ff_exp >> 6)).min(272).max(1) as u32;
            return unsafe {
                func.launch(
                    (grid_x, 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut g0 as *mut _ as *mut c_void, &mut g1 as *mut _ as *mut c_void, &mut g2 as *mut _ as *mut c_void,
                        &mut g3 as *mut _ as *mut c_void, &mut g4 as *mut _ as *mut c_void, &mut g5 as *mut _ as *mut c_void,
                        &mut u0 as *mut _ as *mut c_void, &mut u1 as *mut _ as *mut c_void, &mut u2 as *mut _ as *mut c_void,
                        &mut u3 as *mut _ as *mut c_void, &mut u4 as *mut _ as *mut c_void, &mut u5 as *mut _ as *mut c_void,
                        &mut xq as *mut _ as *mut c_void, &mut midq as *mut _ as *mut c_void,
                        &mut gr as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void, &mut ff_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void,
                    ],
                )
            };
        }
        if ty != GgmlType::IQ1_M {
            self.launch_moe6_gate_up_swiglu(ty, g_ptrs, u_ptrs, n_hits, ff_exp, k_in, clamp)?;
            return self.quantize_q8_1(self.gpu_moe_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), n_hits, ff_exp);
        }
        let mut gr = self.d_iq1s_grid.as_device_ptr();
        let total_tiles = n_hits * (ff_exp >> 5);
        let grid_x = (total_tiles.min(136)).max(1) as u32;
        let func = if self.opt_r2_moe6 {
            &self.kernels.moe6_iq1_m_gate_up_swiglu_q8_r2
        } else {
            &self.kernels.moe6_iq1_m_gate_up_swiglu_q8
        };
        unsafe {
            func.launch(
                (grid_x, 1, 1),
                (512, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut g0 as *mut _ as *mut c_void, &mut g1 as *mut _ as *mut c_void, &mut g2 as *mut _ as *mut c_void,
                    &mut g3 as *mut _ as *mut c_void, &mut g4 as *mut _ as *mut c_void, &mut g5 as *mut _ as *mut c_void,
                    &mut u0 as *mut _ as *mut c_void, &mut u1 as *mut _ as *mut c_void, &mut u2 as *mut _ as *mut c_void,
                    &mut u3 as *mut _ as *mut c_void, &mut u4 as *mut _ as *mut c_void, &mut u5 as *mut _ as *mut c_void,
                    &mut xq as *mut _ as *mut c_void, &mut midq as *mut _ as *mut c_void,
                    &mut gr as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void, &mut ff_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_moe6_down_add_opt(
        &self,
        ty: GgmlType,
        d_ptrs: &[u64; 6],
        weights: &[f32; 6],
        n_hits: usize,
        n_out: usize,
        k_in: usize,
        dst_cur: u64,
        is_soa: bool,
    ) -> Result<(), String> {
        let (mut d0, mut d1, mut d2, mut d3, mut d4, mut d5) = (d_ptrs[0], d_ptrs[1], d_ptrs[2], d_ptrs[3], d_ptrs[4], d_ptrs[5]);
        let (mut w0, mut w1, mut w2, mut w3, mut w4, mut w5) = (weights[0], weights[1], weights[2], weights[3], weights[4], weights[5]);
        let mut midq = self.gpu_moe_q8_mid.as_device_ptr();
        let mut tmp_down = self.gpu_moe_down.as_device_ptr();
        let mut dst = dst_cur;
        let mut nh_i = n_hits as i32;
        let mut n_i = n_out as i32;
        let mut k_i = k_in as i32;

        if is_soa
            && matches!(
                ty,
                GgmlType::IQ1_M
                    | GgmlType::IQ2_XXS
                    | GgmlType::IQ2_XS
                    | GgmlType::IQ2_S
                    | GgmlType::IQ3_XXS
            )
        {
            let (func, mut gr) = match ty {
                GgmlType::IQ1_M => (&self.kernels.moe6_iq1_m_soa16_down_p4, self.d_iq1s_grid.as_device_ptr()),
                GgmlType::IQ2_XXS => (&self.kernels.moe6_iq2_xxs_soa16_down_p4, self.d_iq2xxs_grid.as_device_ptr()),
                GgmlType::IQ2_XS => (&self.kernels.moe6_iq2_xs_soa16_down_p4, self.d_iq2xs_grid.as_device_ptr()),
                GgmlType::IQ2_S => (&self.kernels.moe6_iq2_s_soa16_down_p4, self.d_iq2s_grid.as_device_ptr()),
                GgmlType::IQ3_XXS => (&self.kernels.moe6_iq3_xxs_soa16_down_p4, self.d_iq3xxs_grid.as_device_ptr()),
                _ => unreachable!(),
            };
            let grid_x = (n_hits * div_ceil(n_out, 128) as usize).min(272).max(1) as u32;
            let block_x = 256u32;
            return unsafe {
                func.launch(
                    (grid_x, 1, 1),
                    (block_x, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut d0 as *mut _ as *mut c_void, &mut d1 as *mut _ as *mut c_void, &mut d2 as *mut _ as *mut c_void,
                        &mut d3 as *mut _ as *mut c_void, &mut d4 as *mut _ as *mut c_void, &mut d5 as *mut _ as *mut c_void,
                        &mut w0 as *mut _ as *mut c_void, &mut w1 as *mut _ as *mut c_void, &mut w2 as *mut _ as *mut c_void,
                        &mut w3 as *mut _ as *mut c_void, &mut w4 as *mut _ as *mut c_void, &mut w5 as *mut _ as *mut c_void,
                        &mut midq as *mut _ as *mut c_void, &mut tmp_down as *mut _ as *mut c_void,
                        &mut gr as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void, &mut n_i as *mut _ as *mut c_void, &mut k_i as *mut _ as *mut c_void,
                    ],
                )?;
                self.kernels.moe6_reduce_add.launch(
                    (div_ceil(n_out >> 2, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut dst as *mut _ as *mut c_void,
                        &mut tmp_down as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                    ],
                )
            };
        }

        if self.opt_r2_moe6 && matches!(ty, GgmlType::IQ1_M | GgmlType::IQ2_XXS | GgmlType::IQ2_XS) {
            let (func, mut gr, grid_x, block_x) = match ty {
                GgmlType::IQ1_M => (
                    &self.kernels.moe6_iq1_m_down_p4_r2,
                    self.d_iq1s_grid.as_device_ptr(),
                    (n_hits * div_ceil(n_out, 64) as usize).min(136).max(1) as u32,
                    512u32,
                ),
                GgmlType::IQ2_XXS => (
                    &self.kernels.moe6_iq2_xxs_down_p4_r2,
                    self.d_iq2xxs_grid.as_device_ptr(),
                    (n_hits * div_ceil(n_out, 32) as usize).min(272).max(1) as u32,
                    256u32,
                ),
                GgmlType::IQ2_XS => (
                    &self.kernels.moe6_iq2_xs_down_p4_r2,
                    self.d_iq2xs_grid.as_device_ptr(),
                    (n_hits * div_ceil(n_out, 32) as usize).min(272).max(1) as u32,
                    256u32,
                ),
                _ => unreachable!(),
            };
            return unsafe {
                func.launch(
                    (grid_x, 1, 1),
                    (block_x, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut d0 as *mut _ as *mut c_void, &mut d1 as *mut _ as *mut c_void, &mut d2 as *mut _ as *mut c_void,
                        &mut d3 as *mut _ as *mut c_void, &mut d4 as *mut _ as *mut c_void, &mut d5 as *mut _ as *mut c_void,
                        &mut w0 as *mut _ as *mut c_void, &mut w1 as *mut _ as *mut c_void, &mut w2 as *mut _ as *mut c_void,
                        &mut w3 as *mut _ as *mut c_void, &mut w4 as *mut _ as *mut c_void, &mut w5 as *mut _ as *mut c_void,
                        &mut midq as *mut _ as *mut c_void, &mut tmp_down as *mut _ as *mut c_void,
                        &mut gr as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void, &mut n_i as *mut _ as *mut c_void, &mut k_i as *mut _ as *mut c_void,
                    ],
                )?;
                self.kernels.moe6_reduce_add.launch(
                    (div_ceil(n_out >> 2, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut dst as *mut _ as *mut c_void,
                        &mut tmp_down as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                    ],
                )
            };
        }

        if ty != GgmlType::IQ1_M {
            return self.launch_moe6_down_add(ty, d_ptrs, weights, n_hits, n_out, k_in, dst_cur);
        }
        let mut gr = self.d_iq1s_grid.as_device_ptr();
        let grid_x = (n_hits * div_ceil(n_out, 64) as usize).min(136).max(1) as u32;
        unsafe {
            self.kernels.moe6_iq1_m_down_add_p4.launch(
                (grid_x, 1, 1),
                (512, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut d0 as *mut _ as *mut c_void, &mut d1 as *mut _ as *mut c_void, &mut d2 as *mut _ as *mut c_void,
                    &mut d3 as *mut _ as *mut c_void, &mut d4 as *mut _ as *mut c_void, &mut d5 as *mut _ as *mut c_void,
                    &mut w0 as *mut _ as *mut c_void, &mut w1 as *mut _ as *mut c_void, &mut w2 as *mut _ as *mut c_void,
                    &mut w3 as *mut _ as *mut c_void, &mut w4 as *mut _ as *mut c_void, &mut w5 as *mut _ as *mut c_void,
                    &mut midq as *mut _ as *mut c_void, &mut tmp_down as *mut _ as *mut c_void,
                    &mut gr as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void, &mut n_i as *mut _ as *mut c_void, &mut k_i as *mut _ as *mut c_void,
                ],
            )?;
            self.kernels.moe6_reduce_add.launch(
                (div_ceil(n_out >> 2, 256), 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut dst as *mut _ as *mut c_void,
                    &mut tmp_down as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_moe6_full(
        &self,
        gate_ty: GgmlType,
        down_ty: GgmlType,
        g_ptrs: &[u64; 6],
        u_ptrs: &[u64; 6],
        d_ptrs: &[u64; 6],
        weights: &[f32; 6],
        n_hits: usize,
        ff_exp: usize,
        d: usize,
        clamp: f32,
        dst_cur: u64,
        is_soa: bool,
    ) -> Result<(), String> {
        if is_soa || self.opt_moe6 > 0 {
            self.launch_moe6_gate_up_swiglu_q8(gate_ty, g_ptrs, u_ptrs, n_hits, ff_exp, d, clamp, is_soa)?;
            self.launch_moe6_down_add_opt(down_ty, d_ptrs, weights, n_hits, d, ff_exp, dst_cur, is_soa)
        } else {
            self.launch_moe6_gate_up_swiglu(gate_ty, g_ptrs, u_ptrs, n_hits, ff_exp, d, clamp)?;
            self.quantize_q8_1(self.gpu_moe_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), n_hits, ff_exp)?;
            self.launch_moe6_down_add(down_ty, d_ptrs, weights, n_hits, d, ff_exp, dst_cur)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_moe_grouped_full(
        &self,
        gate_ty: GgmlType,
        down_ty: GgmlType,
        descs_dev: u64,
        n_descs: usize,
        ff_exp: usize,
        d: usize,
        clamp: f32,
        dst_cur: u64,
        is_soa: bool,
    ) -> Result<(), String> {
        if n_descs == 0 {
            return Ok(());
        }
        let mut dp = descs_dev;
        let mut xq = self.gpu_moe_q8_x.as_device_ptr();
        let mut midq = self.gpu_moe_q8_mid.as_device_ptr();
        let mut dst = dst_cur;
        let mut nd_i = n_descs as i32;
        let mut ff_i = ff_exp as i32;
        let mut d_i = d as i32;
        let mut cl = clamp;

        let (gu_fn, mut gu_gr, gu_grid, gu_blk) = if is_soa {
            let (f, g) = match gate_ty {
                GgmlType::IQ1_M => (&self.kernels.moe_grouped_iq1_m_soa16_gate_up_swiglu_q8, self.d_iq1s_grid.as_device_ptr()),
                GgmlType::IQ2_XXS => (&self.kernels.moe_grouped_iq2_xxs_soa16_gate_up_swiglu_q8, self.d_iq2xxs_grid.as_device_ptr()),
                GgmlType::IQ2_XS => (&self.kernels.moe_grouped_iq2_xs_soa16_gate_up_swiglu_q8, self.d_iq2xs_grid.as_device_ptr()),
                GgmlType::IQ2_S => (&self.kernels.moe_grouped_iq2_s_soa16_gate_up_swiglu_q8, self.d_iq2s_grid.as_device_ptr()),
                GgmlType::IQ3_XXS => (&self.kernels.moe_grouped_iq3_xxs_soa16_gate_up_swiglu_q8, self.d_iq3xxs_grid.as_device_ptr()),
                other => return Err(format!("unsupported SoA16 grouped MoE gate IQ type {other:?}")),
            };
            (f, g, (n_descs * (ff_exp >> 6)).min(272).max(1) as u32, 256u32)
        } else {
            let (f, g) = match gate_ty {
                GgmlType::IQ1_M => (&self.kernels.moe_grouped_iq1_m_gate_up_swiglu_q8, self.d_iq1s_grid.as_device_ptr()),
                GgmlType::IQ2_XXS => (&self.kernels.moe_grouped_iq2_xxs_gate_up_swiglu_q8, self.d_iq2xxs_grid.as_device_ptr()),
                GgmlType::IQ2_XS => (&self.kernels.moe_grouped_iq2_xs_gate_up_swiglu_q8, self.d_iq2xs_grid.as_device_ptr()),
                GgmlType::IQ2_S => (&self.kernels.moe_grouped_iq2_s_gate_up_swiglu_q8, self.d_iq2s_grid.as_device_ptr()),
                GgmlType::IQ3_XXS => (&self.kernels.moe_grouped_iq3_xxs_gate_up_swiglu_q8, self.d_iq3xxs_grid.as_device_ptr()),
                other => return Err(format!("unsupported grouped MoE gate IQ type {other:?}")),
            };
            (f, g, (n_descs * (ff_exp >> 5)).min(68).max(1) as u32, 1024u32)
        };
        unsafe {
            gu_fn.launch(
                (gu_grid, 1, 1),
                (gu_blk, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut dp as *mut _ as *mut c_void,
                    &mut xq as *mut _ as *mut c_void,
                    &mut midq as *mut _ as *mut c_void,
                    &mut gu_gr as *mut _ as *mut c_void,
                    &mut nd_i as *mut _ as *mut c_void,
                    &mut ff_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut cl as *mut _ as *mut c_void,
                ],
            )?;
        }

        let (dn_fn, mut dn_gr, dn_grid, dn_blk) = if is_soa {
            let (f, g) = match down_ty {
                GgmlType::IQ1_M => (&self.kernels.moe_grouped_iq1_m_soa16_down_scatter_add, self.d_iq1s_grid.as_device_ptr()),
                GgmlType::IQ2_XXS => (&self.kernels.moe_grouped_iq2_xxs_soa16_down_scatter_add, self.d_iq2xxs_grid.as_device_ptr()),
                GgmlType::IQ2_XS => (&self.kernels.moe_grouped_iq2_xs_soa16_down_scatter_add, self.d_iq2xs_grid.as_device_ptr()),
                GgmlType::IQ2_S => (&self.kernels.moe_grouped_iq2_s_soa16_down_scatter_add, self.d_iq2s_grid.as_device_ptr()),
                GgmlType::IQ3_XXS => (&self.kernels.moe_grouped_iq3_xxs_soa16_down_scatter_add, self.d_iq3xxs_grid.as_device_ptr()),
                other => return Err(format!("unsupported SoA16 grouped MoE down IQ type {other:?}")),
            };
            (f, g, (n_descs * div_ceil(d, 128) as usize).min(272).max(1) as u32, 256u32)
        } else {
            match down_ty {
                GgmlType::IQ1_M => (
                    &self.kernels.moe_grouped_iq1_m_down_scatter_add,
                    self.d_iq1s_grid.as_device_ptr(),
                    (n_descs * div_ceil(d, 16) as usize).min(136).max(1) as u32,
                    512u32,
                ),
                GgmlType::IQ2_XXS => (
                    &self.kernels.moe_grouped_iq2_xxs_down_scatter_add,
                    self.d_iq2xxs_grid.as_device_ptr(),
                    (n_descs * div_ceil(d, 8) as usize).min(272).max(1) as u32,
                    256u32,
                ),
                GgmlType::IQ2_XS => (
                    &self.kernels.moe_grouped_iq2_xs_down_scatter_add,
                    self.d_iq2xs_grid.as_device_ptr(),
                    (n_descs * div_ceil(d, 8) as usize).min(272).max(1) as u32,
                    256u32,
                ),
                GgmlType::IQ2_S => (
                    &self.kernels.moe_grouped_iq2_s_down_scatter_add,
                    self.d_iq2s_grid.as_device_ptr(),
                    (n_descs * div_ceil(d, 8) as usize).min(272).max(1) as u32,
                    256u32,
                ),
                GgmlType::IQ3_XXS => (
                    &self.kernels.moe_grouped_iq3_xxs_down_scatter_add,
                    self.d_iq3xxs_grid.as_device_ptr(),
                    (n_descs * div_ceil(d, 8) as usize).min(272).max(1) as u32,
                    256u32,
                ),
                other => return Err(format!("unsupported grouped MoE down IQ type {other:?}")),
            }
        };
        unsafe {
            dn_fn.launch(
                (dn_grid, 1, 1),
                (dn_blk, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut dp as *mut _ as *mut c_void,
                    &mut midq as *mut _ as *mut c_void,
                    &mut dst as *mut _ as *mut c_void,
                    &mut dn_gr as *mut _ as *mut c_void,
                    &mut nd_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut ff_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub(super) fn rms_norm(&self, x_dev: u64, w_dev: u64, y_dev: u64, rows: usize, dim: usize) -> Result<(), String> {
        let mut x = x_dev;
        let mut w = w_dev;
        let mut y = y_dev;
        let mut r = rows as i32;
        let mut d = dim as i32;
        let mut eps = self.cfg.rms_eps;
        let threads = if dim > 5120 { 512u32 } else if dim <= 512 { 128u32 } else { 256u32 };
        unsafe {
            self.kernels.rms_norm_f32.launch(
                (rows as u32, 1, 1),
                (threads, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut w as *mut _ as *mut c_void,
                    &mut y as *mut _ as *mut c_void,
                    &mut r as *mut _ as *mut c_void,
                    &mut d as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub(super) fn apply_rope(
        &self,
        x_dev: u64,
        pos_dev: u64,
        nt: usize,
        n_heads: usize,
        head_dim: usize,
        n_nope: usize,
        comp_rope: bool,
        sin_sign: f32,
    ) -> Result<(), String> {
        let freq_base = if comp_rope {
            self.cfg.compress_rope_freq_base
        } else {
            self.cfg.rope_freq_base
        };
        let freq_scale = if comp_rope {
            self.cfg.rope_freq_scale
        } else {
            1.0
        };
        let ext_factor = if comp_rope { 1.0 } else { 0.0 };
        let attn_factor = dsv4_rope_attn_factor(freq_scale, ext_factor);
        let n_ctx_orig = if comp_rope { self.cfg.rope_orig_ctx as i32 } else { 0 };
        let beta_fast = if comp_rope { self.cfg.yarn_beta_fast } else { 0.0 };
        let beta_slow = if comp_rope { self.cfg.yarn_beta_slow } else { 0.0 };

        let mut x = x_dev;
        let mut pos = pos_dev;
        let mut nt_i = nt as i32;
        let mut nh_i = n_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut nn_i = n_nope as i32;
        let mut nr_i = self.cfg.n_rot as i32;
        let mut fb = freq_base;
        let mut fs = freq_scale;
        let mut ef = ext_factor;
        let mut af = attn_factor;
        let mut co = n_ctx_orig;
        let mut bf = beta_fast;
        let mut bs = beta_slow;
        let mut ss = sin_sign;

        unsafe {
            self.kernels.rope_dsv41.launch(
                (n_heads as u32, nt as u32, 1),
                (32, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut pos as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut nn_i as *mut _ as *mut c_void,
                    &mut nr_i as *mut _ as *mut c_void,
                    &mut fb as *mut _ as *mut c_void,
                    &mut fs as *mut _ as *mut c_void,
                    &mut ef as *mut _ as *mut c_void,
                    &mut af as *mut _ as *mut c_void,
                    &mut co as *mut _ as *mut c_void,
                    &mut bf as *mut _ as *mut c_void,
                    &mut bs as *mut _ as *mut c_void,
                    &mut ss as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_rope_to_f16(
        &self,
        src_dev: u64,
        dst_f16_dev: u64,
        pos_dev: u64,
        nt: usize,
        n_heads: usize,
        head_dim: usize,
        n_nope: usize,
        comp_rope: bool,
        sin_sign: f32,
    ) -> Result<(), String> {
        if (head_dim & 3) != 0 || (n_nope & 3) != 0 || (self.cfg.n_rot & 3) != 0 {
            self.apply_rope(src_dev, pos_dev, nt, n_heads, head_dim, n_nope, comp_rope, sin_sign)?;
            return self.f32_to_f16(src_dev, dst_f16_dev, nt * n_heads * head_dim);
        }
        let freq_base = if comp_rope {
            self.cfg.compress_rope_freq_base
        } else {
            self.cfg.rope_freq_base
        };
        let freq_scale = if comp_rope {
            self.cfg.rope_freq_scale
        } else {
            1.0
        };
        let ext_factor = if comp_rope { 1.0 } else { 0.0 };
        let attn_factor = dsv4_rope_attn_factor(freq_scale, ext_factor);
        let n_ctx_orig = if comp_rope { self.cfg.rope_orig_ctx as i32 } else { 0 };
        let beta_fast = if comp_rope { self.cfg.yarn_beta_fast } else { 0.0 };
        let beta_slow = if comp_rope { self.cfg.yarn_beta_slow } else { 0.0 };

        let mut src = src_dev;
        let mut dst = dst_f16_dev;
        let mut pos = pos_dev;
        let mut nt_i = nt as i32;
        let mut nh_i = n_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut nn_i = n_nope as i32;
        let mut nr_i = self.cfg.n_rot as i32;
        let mut fb = freq_base;
        let mut fs = freq_scale;
        let mut ef = ext_factor;
        let mut af = attn_factor;
        let mut co = n_ctx_orig;
        let mut bf = beta_fast;
        let mut bs = beta_slow;
        let mut ss = sin_sign;

        // SAFETY: src_dev holds nt * n_heads * head_dim f32s and dst_f16_dev holds equal f16s.
        unsafe {
            self.kernels.rope_dsv41_to_f16.launch(
                (n_heads as u32, nt as u32, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut src as *mut _ as *mut c_void,
                    &mut dst as *mut _ as *mut c_void,
                    &mut pos as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut nn_i as *mut _ as *mut c_void,
                    &mut nr_i as *mut _ as *mut c_void,
                    &mut fb as *mut _ as *mut c_void,
                    &mut fs as *mut _ as *mut c_void,
                    &mut ef as *mut _ as *mut c_void,
                    &mut af as *mut _ as *mut c_void,
                    &mut co as *mut _ as *mut c_void,
                    &mut bf as *mut _ as *mut c_void,
                    &mut bs as *mut _ as *mut c_void,
                    &mut ss as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub(super) fn launch_f32_gemv_splitk_rmsnorm(
        &self,
        w: DevWeight,
        x_dev: u64,
        y_dev: u64,
        partials_dev: u64,
        splits: usize,
    ) -> Result<(), String> {
        let mut wp = self.weight_bufs[w.buf_idx].as_device_ptr();
        let mut xp = x_dev;
        let mut pp = partials_dev;
        let mut yp = y_dev;
        let mut n_i = w.n_out as i32;
        let mut k_i = w.k_in as i32;
        let mut sp_i = splits as i32;
        let mut eps = self.cfg.rms_eps;
        unsafe {
            self.kernels.gemv_f32_f32_splitk4_rmsnorm.launch(
                (w.n_out as u32, splits as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut wp as *mut _ as *mut c_void,
                    &mut xp as *mut _ as *mut c_void,
                    &mut pp as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                ],
            )?;
            self.kernels.reduce_splitk_rmsnorm_f32.launch(
                (div_ceil(w.n_out, 32), 1, 1),
                (32, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut pp as *mut _ as *mut c_void,
                    &mut yp as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut sp_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_f32_gemv_splitk_hc_mix(
        &self,
        w: DevWeight,
        inp_dev: u64,
        scale_w: DevWeight,
        base_w: DevWeight,
        pre_out: u64,
        post_out: u64,
        comb_out: u64,
        nt: usize,
        splits: usize,
    ) -> Result<(), String> {
        let mut wp = self.weight_bufs[w.buf_idx].as_device_ptr();
        let mut xp = inp_dev;
        let mut pp = self.hc_mixes.as_device_ptr();
        let mut scale = self.weight_bufs[scale_w.buf_idx].as_device_ptr();
        let mut base = self.weight_bufs[base_w.buf_idx].as_device_ptr();
        let mut pre = pre_out;
        let mut post = post_out;
        let mut comb = comb_out;
        let mut m_i = nt as i32;
        let mut n_i = w.n_out as i32;
        let mut k_i = w.k_in as i32;
        let mut sp_i = splits as i32;
        let mut rms_eps = self.cfg.rms_eps;
        let mut iters = self.cfg.hc_sinkhorn_iters as i32;
        let mut hc_eps = self.cfg.hc_eps;
        unsafe {
            if nt == 1 {
                self.kernels.gemv_f32_f32_splitk4_rmsnorm.launch(
                    (w.n_out as u32, splits as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut pp as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                    ],
                )?;
                self.kernels.reduce_splitk_rmsnorm_hc_mix_m1.launch(
                    (1, 1, 1),
                    (32, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut pp as *mut _ as *mut c_void,
                        &mut scale as *mut _ as *mut c_void,
                        &mut base as *mut _ as *mut c_void,
                        &mut pre as *mut _ as *mut c_void,
                        &mut post as *mut _ as *mut c_void,
                        &mut comb as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut sp_i as *mut _ as *mut c_void,
                        &mut rms_eps as *mut _ as *mut c_void,
                        &mut iters as *mut _ as *mut c_void,
                        &mut hc_eps as *mut _ as *mut c_void,
                    ],
                )
            } else {
                self.kernels.gemv_f32_f32_splitk_rmsnorm_mt.launch(
                    (w.n_out as u32, splits as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut pp as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                    ],
                )?;
                self.kernels.reduce_splitk_rmsnorm_hc_mix_mt.launch(
                    (nt as u32, 1, 1),
                    (32, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut pp as *mut _ as *mut c_void,
                        &mut scale as *mut _ as *mut c_void,
                        &mut base as *mut _ as *mut c_void,
                        &mut pre as *mut _ as *mut c_void,
                        &mut post as *mut _ as *mut c_void,
                        &mut comb as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut sp_i as *mut _ as *mut c_void,
                        &mut rms_eps as *mut _ as *mut c_void,
                        &mut iters as *mut _ as *mut c_void,
                        &mut hc_eps as *mut _ as *mut c_void,
                    ],
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_hc_pre_rms_norm_q8_1(
        &self,
        x_dev: u64,
        pre_dev: u64,
        w_dev: u64,
        y_f32_dev: u64,
        y_q8_1_dev: u64,
        nt: usize,
        dim: usize,
        take0: bool,
    ) -> Result<(), String> {
        let mut x = x_dev;
        let mut pre = pre_dev;
        let mut w = w_dev;
        let mut yf = y_f32_dev;
        let mut yq = y_q8_1_dev;
        let mut nt_i = nt as i32;
        let mut d_i = dim as i32;
        let mut eps = self.cfg.rms_eps;
        let mut t0 = if take0 { 1i32 } else { 0i32 };
        unsafe {
            self.kernels.hc_pre_rms_norm_q8_1.launch(
                (nt as u32, 1, 1),
                (512, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut pre as *mut _ as *mut c_void,
                    &mut w as *mut _ as *mut c_void,
                    &mut yf as *mut _ as *mut c_void,
                    &mut yq as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut t0 as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub(super) fn launch_rms_norm_q8_1(
        &self,
        x_dev: u64,
        w_dev: u64,
        y_f32_dev: u64,
        y_q8_1_dev: u64,
        rows: usize,
        dim: usize,
    ) -> Result<(), String> {
        let mut x = x_dev;
        let mut w = w_dev;
        let mut yf = y_f32_dev;
        let mut yq = y_q8_1_dev;
        let mut r_i = rows as i32;
        let mut d_i = dim as i32;
        let mut eps = self.cfg.rms_eps;
        unsafe {
            self.kernels.rms_norm_q8_1.launch(
                (rows as u32, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut w as *mut _ as *mut c_void,
                    &mut yf as *mut _ as *mut c_void,
                    &mut yq as *mut _ as *mut c_void,
                    &mut r_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_rope_to_q8_1(
        &self,
        x_dev: u64,
        pos_dev: u64,
        q8_1_out: u64,
        nt: usize,
        n_heads: usize,
        head_dim: usize,
        n_nope: usize,
        comp_rope: bool,
        sin_sign: f32,
    ) -> Result<(), String> {
        let freq_base = if comp_rope { self.cfg.compress_rope_freq_base } else { self.cfg.rope_freq_base };
        let freq_scale = if comp_rope { self.cfg.rope_freq_scale } else { 1.0 };
        let ext_factor = if comp_rope { 1.0 } else { 0.0 };
        let attn_factor = dsv4_rope_attn_factor(freq_scale, ext_factor);
        let n_ctx_orig = if comp_rope { self.cfg.rope_orig_ctx as i32 } else { 0 };
        let beta_fast = if comp_rope { self.cfg.yarn_beta_fast } else { 0.0 };
        let beta_slow = if comp_rope { self.cfg.yarn_beta_slow } else { 0.0 };

        let mut x = x_dev;
        let mut pos = pos_dev;
        let mut out = q8_1_out;
        let mut nt_i = nt as i32;
        let mut nh_i = n_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut nn_i = n_nope as i32;
        let mut nr_i = self.cfg.n_rot as i32;
        let mut fb = freq_base;
        let mut fs = freq_scale;
        let mut ef = ext_factor;
        let mut af = attn_factor;
        let mut co = n_ctx_orig;
        let mut bf = beta_fast;
        let mut bs = beta_slow;
        let mut ss = sin_sign;
        let total_blks = nt * n_heads * (head_dim >> 5);
        unsafe {
            self.kernels.rope_dsv41_to_q8_1.launch(
                (div_ceil(total_blks, 4), 1, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut pos as *mut _ as *mut c_void,
                    &mut out as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut nn_i as *mut _ as *mut c_void,
                    &mut nr_i as *mut _ as *mut c_void,
                    &mut fb as *mut _ as *mut c_void,
                    &mut fs as *mut _ as *mut c_void,
                    &mut ef as *mut _ as *mut c_void,
                    &mut af as *mut _ as *mut c_void,
                    &mut co as *mut _ as *mut c_void,
                    &mut bf as *mut _ as *mut c_void,
                    &mut bs as *mut _ as *mut c_void,
                    &mut ss as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_rope_q_kv_write_raw_f16(
        &self,
        q_dev: u64,
        kv_dev: u64,
        ring_dev: u64,
        pos_dev: u64,
        nt: usize,
        n_heads: usize,
        head_dim: usize,
        n_nope: usize,
        comp_rope: bool,
    ) -> Result<(), String> {
        let freq_base = if comp_rope { self.cfg.compress_rope_freq_base } else { self.cfg.rope_freq_base };
        let freq_scale = if comp_rope { self.cfg.rope_freq_scale } else { 1.0 };
        let ext_factor = if comp_rope { 1.0 } else { 0.0 };
        let attn_factor = dsv4_rope_attn_factor(freq_scale, ext_factor);
        let n_ctx_orig = if comp_rope { self.cfg.rope_orig_ctx as i32 } else { 0 };
        let beta_fast = if comp_rope { self.cfg.yarn_beta_fast } else { 0.0 };
        let beta_slow = if comp_rope { self.cfg.yarn_beta_slow } else { 0.0 };

        let mut q = q_dev;
        let mut kv = kv_dev;
        let mut ring = ring_dev;
        let mut pos = pos_dev;
        let mut nt_i = nt as i32;
        let mut nh_i = n_heads as i32;
        let mut hd_i = head_dim as i32;
        let mut nn_i = n_nope as i32;
        let mut nr_i = self.cfg.n_rot as i32;
        let mut rs_i = self.kv.raw_ring_size as i32;
        let mut fb = freq_base;
        let mut fs = freq_scale;
        let mut ef = ext_factor;
        let mut af = attn_factor;
        let mut co = n_ctx_orig;
        let mut bf = beta_fast;
        let mut bs = beta_slow;
        unsafe {
            self.kernels.rope_q_kv_write_raw_f16.launch(
                ((n_heads + 1) as u32, nt as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut q as *mut _ as *mut c_void,
                    &mut kv as *mut _ as *mut c_void,
                    &mut ring as *mut _ as *mut c_void,
                    &mut pos as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut nn_i as *mut _ as *mut c_void,
                    &mut nr_i as *mut _ as *mut c_void,
                    &mut rs_i as *mut _ as *mut c_void,
                    &mut fb as *mut _ as *mut c_void,
                    &mut fs as *mut _ as *mut c_void,
                    &mut ef as *mut _ as *mut c_void,
                    &mut af as *mut _ as *mut c_void,
                    &mut co as *mut _ as *mut c_void,
                    &mut bf as *mut _ as *mut c_void,
                    &mut bs as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_attn_mqa(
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
        fused_rope_q8: bool,
    ) -> Result<(), String> {
        let nh = self.cfg.n_head;
        let hd = DSV41_HEAD_DIM;
        let swa = self.cfg.sliding_window;
        let kv_ref = self.kv_slot(kv_slot_idx);
        let kq_scale = 1.0f32 / (hd as f32).sqrt();
        let max_k_est = (sub_pos + sub_m).min(swa) + k_sel_layer;
        let use_r2_attn = self.opt_r2_attn > 0 && hd == 512;
        let split_kv = if use_r2_attn {
            let q_tiles = div_ceil(nh, 16) as usize;
            let max_sp = if sub_m == 1 {
                16
            } else {
                (68 / (q_tiles * sub_m).max(1)).clamp(2, 8)
            };
            ((max_k_est + 15) / 16).clamp(2, max_sp)
        } else {
            let target_splits = (136 / (div_ceil(nh, 8) as usize * sub_m).max(1)).clamp(2, 16);
            ((max_k_est + 7) / 8).clamp(2, target_splits)
        };

        let elem_bytes = if use_r2_attn { 2 } else { 4 };
        let part_acc_bytes = align256(sub_m * nh * split_kv * hd * elem_bytes);
        let part_ml_bytes = align256(sub_m * nh * split_kv * 4);
        debug_assert!(part_acc_bytes + 2 * part_ml_bytes <= FP16_STAGE_BYTES);

        let mut part_acc = self.w_f16_stage.as_device_ptr();
        let mut part_m = part_acc + part_acc_bytes as u64;
        let mut part_l = part_m + part_ml_bytes as u64;

        let mut q_p = self.q.as_device_ptr() + (local_off * nh * hd * 4) as u64;
        let mut ring_p = kv_ref.raw_rings[il].as_device_ptr();
        let mut cc_p = active_comp_cache;
        let mut tk_p = active_topk;
        let mut nv_p = active_n_vis;
        let mut pos_p = self.dev_pos.as_device_ptr() + (sub0 * 4) as u64;
        let mut sinks_p = self.weight_bufs[self.layers[il].attn_sinks.buf_idx].as_device_ptr();
        let mut nt_i = sub_m as i32;
        let mut nh_i = nh as i32;
        let mut hd_i = hd as i32;
        let mut swa_i = swa as i32;
        let mut rrs_i = kv_ref.raw_ring_size as i32;
        let mut cs_i = DSV41_COMP_STRIDE as i32;
        let mut ks_i = k_sel_layer as i32;
        let mut kqs = kq_scale;
        let mut sp_i = split_kv as i32;

        let (mqa_fn, mqa_gx) = if use_r2_attn {
            (&self.kernels.dsv41_attn_mqa_tc_f16, div_ceil(nh, 16))
        } else {
            (&self.kernels.dsv41_attn_mqa_f16, div_ceil(nh, 8))
        };

        // SAFETY: device pointers, strides, and split buffers match k_dsv41_attn_mqa* ABI.
        unsafe {
            mqa_fn.launch(
                (mqa_gx, split_kv as u32, sub_m as u32),
                (256, 1, 1),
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
                    &mut part_acc as *mut _ as *mut c_void,
                    &mut part_m as *mut _ as *mut c_void,
                    &mut part_l as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut swa_i as *mut _ as *mut c_void,
                    &mut rrs_i as *mut _ as *mut c_void,
                    &mut cs_i as *mut _ as *mut c_void,
                    &mut ks_i as *mut _ as *mut c_void,
                    &mut kqs as *mut _ as *mut c_void,
                    &mut sp_i as *mut _ as *mut c_void,
                ],
            )?;
        }

        let comp_rope = self.cfg.compress_ratios[il] != 0;
        let n_nope = hd - self.cfg.n_rot;
        let freq_base = if comp_rope { self.cfg.compress_rope_freq_base } else { self.cfg.rope_freq_base };
        let freq_scale = if comp_rope { self.cfg.rope_freq_scale } else { 1.0 };
        let ext_factor = if comp_rope { 1.0 } else { 0.0 };
        let attn_factor = dsv4_rope_attn_factor(freq_scale, ext_factor);
        let n_ctx_orig = if comp_rope { self.cfg.rope_orig_ctx as i32 } else { 0 };
        let beta_fast = if comp_rope { self.cfg.yarn_beta_fast } else { 0.0 };
        let beta_slow = if comp_rope { self.cfg.yarn_beta_slow } else { 0.0 };

        let mut out_f32 = self.attn_out.as_device_ptr() + (local_off * nh * hd * 4) as u64;
        let mut out_q8 = if fused_rope_q8 {
            self.x_q8_1.as_device_ptr() + (local_off * ((nh * hd) >> 5) * BLOCK_Q8_1_BYTES) as u64
        } else {
            0u64
        };
        let mut nn_i = n_nope as i32;
        let mut nr_i = self.cfg.n_rot as i32;
        let mut fb = freq_base;
        let mut fs = freq_scale;
        let mut ef = ext_factor;
        let mut af = attn_factor;
        let mut co = n_ctx_orig;
        let mut bf = beta_fast;
        let mut bs = beta_slow;
        let red_fn = if use_r2_attn {
            &self.kernels.dsv41_attn_split_reduce_f16
        } else {
            &self.kernels.dsv41_attn_split_reduce
        };
        unsafe {
            red_fn.launch(
                (nh as u32, sub_m as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut part_acc as *mut _ as *mut c_void,
                    &mut part_m as *mut _ as *mut c_void,
                    &mut part_l as *mut _ as *mut c_void,
                    &mut pos_p as *mut _ as *mut c_void,
                    &mut out_f32 as *mut _ as *mut c_void,
                    &mut out_q8 as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut sp_i as *mut _ as *mut c_void,
                    &mut nn_i as *mut _ as *mut c_void,
                    &mut nr_i as *mut _ as *mut c_void,
                    &mut fb as *mut _ as *mut c_void,
                    &mut fs as *mut _ as *mut c_void,
                    &mut ef as *mut _ as *mut c_void,
                    &mut af as *mut _ as *mut c_void,
                    &mut co as *mut _ as *mut c_void,
                    &mut bf as *mut _ as *mut c_void,
                    &mut bs as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub(super) fn hc_mixes(
        &self,
        inp_dev: u64,
        fn_w: DevWeight,
        scale_w: DevWeight,
        base_w: DevWeight,
        pre_out: u64,
        post_out: u64,
        comb_out: u64,
        nt: usize,
    ) -> Result<(), String> {
        let hc_dim = self.cfg.hc_mult * self.cfg.n_embd;
        if self.use_f32_splitk
            && fn_w.ty == GgmlType::F32
            && fn_w.n_out == 24
            && self.cfg.hc_mult == 4
            && fn_w.k_in == hc_dim
            && fn_w.k_in >= 4096
            && (fn_w.k_in & 3) == 0
        {
            if (nt == 1 && self.opt_trunk) || (nt >= 2 && nt <= 8 && self.opt_mt) {
                return self.launch_f32_gemv_splitk_hc_mix(
                    fn_w, inp_dev, scale_w, base_w, pre_out, post_out, comb_out, nt, 8,
                );
            }
            if nt == 1 {
                self.launch_f32_gemv_splitk_rmsnorm(
                    fn_w,
                    inp_dev,
                    self.hc_mixes.as_device_ptr(),
                    self.hc_mixes.as_device_ptr() + 256,
                    8,
                )?;
            } else {
                self.rms_norm(inp_dev, 0, self.hc_flat.as_device_ptr(), nt, hc_dim)?;
                self.matmul(fn_w, self.hc_flat.as_device_ptr(), self.hc_mixes.as_device_ptr(), nt, false)?;
            }
        } else {
            self.rms_norm(inp_dev, 0, self.hc_flat.as_device_ptr(), nt, hc_dim)?;
            self.matmul(fn_w, self.hc_flat.as_device_ptr(), self.hc_mixes.as_device_ptr(), nt, false)?;
        }

        let mut mixes = self.hc_mixes.as_device_ptr();
        let mut scale = self.weight_bufs[scale_w.buf_idx].as_device_ptr();
        let mut base = self.weight_bufs[base_w.buf_idx].as_device_ptr();
        let mut pre = pre_out;
        let mut post = post_out;
        let mut comb = comb_out;
        let mut nt_i = nt as i32;
        let mut iters = self.cfg.hc_sinkhorn_iters as i32;
        let mut eps = self.cfg.hc_eps;
        unsafe {
            self.kernels.hc_mix_sinkhorn.launch(
                (div_ceil(nt, 64), 1, 1),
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
            )
        }
    }

    pub(super) fn hc_pre(&self, x_dev: u64, pre_dev: u64, out_dev: u64, nt: usize) -> Result<(), String> {
        let mut x = x_dev;
        let mut pre = pre_dev;
        let mut out = out_dev;
        let mut nt_i = nt as i32;
        let mut hc_i = self.cfg.hc_mult as i32;
        let mut d_i = self.cfg.n_embd as i32;
        let total = nt * self.cfg.n_embd;
        unsafe {
            self.kernels.hc_pre.launch(
                (div_ceil(total, 256), 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut pre as *mut _ as *mut c_void,
                    &mut out as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut hc_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub(super) fn hc_take0(&self, x_dev: u64, out_dev: u64, nt: usize) -> Result<(), String> {
        let mut x = x_dev;
        let mut out = out_dev;
        let mut nt_i = nt as i32;
        let mut hc_i = self.cfg.hc_mult as i32;
        let mut d_i = self.cfg.n_embd as i32;
        let total = nt * self.cfg.n_embd;
        unsafe {
            self.kernels.hc_take0.launch(
                (div_ceil(total, 256), 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut out as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut hc_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub(super) fn hc_post(
        &self,
        cur_dev: u64,
        res_dev: u64,
        post_dev: u64,
        comb_dev: u64,
        out_dev: u64,
        nt: usize,
    ) -> Result<(), String> {
        let mut cur = cur_dev;
        let mut res = res_dev;
        let mut post = post_dev;
        let mut comb = comb_dev;
        let mut out = out_dev;
        let mut nt_i = nt as i32;
        let mut hc_i = self.cfg.hc_mult as i32;
        let mut d_i = self.cfg.n_embd as i32;
        let total = nt * self.cfg.hc_mult * self.cfg.n_embd;
        unsafe {
            self.kernels.hc_post.launch(
                (div_ceil(total, 256), 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut cur as *mut _ as *mut c_void,
                    &mut res as *mut _ as *mut c_void,
                    &mut post as *mut _ as *mut c_void,
                    &mut comb as *mut _ as *mut c_void,
                    &mut out as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut hc_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    pub(super) fn launch_layer_pre_attn(&self, il: usize, sub0: usize, sub_m: usize, run_engram: bool) -> Result<(), String> {
        self.launch_layer_pre_attn_proj(il, sub0, sub_m, run_engram)?;
        self.launch_layer_rope_kv_write_slot(il, 0, sub0, 0, sub_m)
    }

    pub(super) fn launch_layer_pre_attn_proj(&self, il: usize, sub0: usize, sub_m: usize, run_engram: bool) -> Result<(), String> {
        if run_engram {
            if let Some(ei) = self.cfg.engram_index(il) {
                self.launch_engram_gpu(il, ei, sub0, sub_m)?;
            }
        }
        let lyr = &self.layers[il];
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let inp_ptr = self.inp_buf.as_device_ptr() + (sub0 * hc * d * 4) as u64;
        let pre_prev_ptr = self.pre_prev.as_device_ptr() + (sub0 * hc * 4) as u64;
        let cur_ptr = self.cur_f32.as_device_ptr() + (sub0 * d * 4) as u64;

        self.hc_mixes(
            inp_ptr,
            lyr.hc_attn_fn,
            lyr.hc_attn_scale,
            lyr.hc_attn_base,
            self.attn_pre.as_device_ptr(),
            self.attn_post.as_device_ptr(),
            self.attn_comb.as_device_ptr(),
            sub_m,
        )?;

        let fused_pre_q8 = self.opt_trunk && hc == 4 && d == 5120 && sub0 == 0 && sub_m <= 8;
        if fused_pre_q8 {
            let yq = if self.use_trunk_q8_1 { self.cur_q8_1.as_device_ptr() } else { 0 };
            self.launch_hc_pre_rms_norm_q8_1(
                inp_ptr,
                if il == 0 { 0 } else { pre_prev_ptr },
                self.weight_bufs[lyr.attn_norm.buf_idx].as_device_ptr(),
                cur_ptr,
                yq,
                sub_m,
                d,
                il == 0,
            )?;
        } else {
            if il == 0 {
                self.hc_take0(inp_ptr, cur_ptr, sub_m)?;
            } else {
                self.hc_pre(inp_ptr, pre_prev_ptr, cur_ptr, sub_m)?;
            }
            self.rms_norm(
                cur_ptr,
                self.weight_bufs[lyr.attn_norm.buf_idx].as_device_ptr(),
                cur_ptr,
                sub_m,
                d,
            )?;
        }

        if self.use_trunk_q8_1 && sub_m <= 8 {
            if !fused_pre_q8 {
                self.quantize_q8_1(cur_ptr, self.cur_q8_1.as_device_ptr(), sub_m, d)?;
            }
            if sub_m == 1
                && lyr.wq_a.is_q8_0_soa
                && lyr.wkv.is_q8_0_soa
                && lyr.wq_a.k_in == lyr.wkv.k_in
            {
                let mut w1 = self.weight_bufs[lyr.wq_a.buf_idx].as_device_ptr();
                let mut w2 = self.weight_bufs[lyr.wkv.buf_idx].as_device_ptr();
                let mut xq = self.cur_q8_1.as_device_ptr();
                let mut y1 = self.qr.as_device_ptr();
                let mut y2 = self.kv_cur.as_device_ptr();
                let mut n1_i = lyr.wq_a.n_out as i32;
                let mut n2_i = lyr.wkv.n_out as i32;
                let mut k_i = lyr.wq_a.k_in as i32;
                // SAFETY: device pointers and shapes match k_gemv_q8_0_soa_pair_m1 ABI.
                unsafe {
                    self.kernels.gemv_q8_0_soa_pair_m1.launch(
                        (div_ceil(lyr.wq_a.n_out + lyr.wkv.n_out, 4), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w1 as *mut _ as *mut c_void,
                            &mut w2 as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut y1 as *mut _ as *mut c_void,
                            &mut y2 as *mut _ as *mut c_void,
                            &mut n1_i as *mut _ as *mut c_void,
                            &mut n2_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            } else {
                self.matmul_q8_1(lyr.wq_a, self.cur_q8_1.as_device_ptr(), cur_ptr, self.qr.as_device_ptr(), sub_m)?;
                self.matmul_q8_1(lyr.wkv, self.cur_q8_1.as_device_ptr(), cur_ptr, self.kv_cur.as_device_ptr(), sub_m)?;
            }
            if self.opt_trunk && self.cfg.n_lora_q <= 1280 && (self.cfg.n_lora_q & 31) == 0 {
                self.launch_rms_norm_q8_1(
                    self.qr.as_device_ptr(),
                    self.weight_bufs[lyr.attn_q_a_norm.buf_idx].as_device_ptr(),
                    self.qr.as_device_ptr(),
                    self.x_q8_1.as_device_ptr(),
                    sub_m,
                    self.cfg.n_lora_q,
                )?;
            } else {
                self.rms_norm(
                    self.qr.as_device_ptr(),
                    self.weight_bufs[lyr.attn_q_a_norm.buf_idx].as_device_ptr(),
                    self.qr.as_device_ptr(),
                    sub_m,
                    self.cfg.n_lora_q,
                )?;
                self.quantize_q8_1(self.qr.as_device_ptr(), self.x_q8_1.as_device_ptr(), sub_m, self.cfg.n_lora_q)?;
            }
            self.matmul_q8_1(lyr.wq_b, self.x_q8_1.as_device_ptr(), self.qr.as_device_ptr(), self.q.as_device_ptr(), sub_m)?;
        } else {
            self.matmul(lyr.wq_a, cur_ptr, self.qr.as_device_ptr(), sub_m, false)?;
            self.rms_norm(
                self.qr.as_device_ptr(),
                self.weight_bufs[lyr.attn_q_a_norm.buf_idx].as_device_ptr(),
                self.qr.as_device_ptr(),
                sub_m,
                self.cfg.n_lora_q,
            )?;
            self.matmul(lyr.wq_b, self.qr.as_device_ptr(), self.q.as_device_ptr(), sub_m, false)?;
            self.matmul(lyr.wkv, cur_ptr, self.kv_cur.as_device_ptr(), sub_m, false)?;
        }

        self.rms_norm(
            self.kv_cur.as_device_ptr(),
            self.weight_bufs[lyr.attn_kv_a_norm.buf_idx].as_device_ptr(),
            self.kv_cur.as_device_ptr(),
            sub_m,
            DSV41_HEAD_DIM,
        )
    }

    pub(super) fn launch_layer_rope_kv_write_slot(
        &self,
        il: usize,
        kv_slot_idx: usize,
        tok_off: usize,
        local_off: usize,
        run_m: usize,
    ) -> Result<(), String> {
        let nh = self.cfg.n_head;
        let hd = DSV41_HEAD_DIM;
        let kv_ref = self.kv_slot(kv_slot_idx);
        let q_ptr = self.q.as_device_ptr() + (local_off * nh * hd * 4) as u64;
        let kv_ptr = self.kv_cur.as_device_ptr() + (local_off * hd * 4) as u64;
        let ring_ptr = kv_ref.raw_rings[il].as_device_ptr();
        let dev_pos_ptr = self.dev_pos.as_device_ptr() + (tok_off * 4) as u64;
        let comp_rope = self.cfg.compress_ratios[il] != 0;
        let n_nope = hd - self.cfg.n_rot;

        if self.opt_trunk && self.cfg.n_rot <= 64 {
            self.launch_rope_q_kv_write_raw_f16(
                q_ptr,
                kv_ptr,
                ring_ptr,
                dev_pos_ptr,
                run_m,
                nh,
                hd,
                n_nope,
                comp_rope,
            )
        } else {
            self.apply_rope(q_ptr, dev_pos_ptr, run_m, nh, hd, n_nope, comp_rope, 1.0)?;
            self.apply_rope(kv_ptr, dev_pos_ptr, run_m, 1, hd, n_nope, comp_rope, 1.0)?;

            let mut kv_p = kv_ptr;
            let mut ring_p = ring_ptr;
            let mut pos_p = dev_pos_ptr;
            let mut nt_i = run_m as i32;
            let mut hd_i = hd as i32;
            let mut rs_i = kv_ref.raw_ring_size as i32;
            // SAFETY: device pointers and ring dimensions match k_kv_write_raw_f16 ABI.
            unsafe {
                self.kernels.kv_write_raw_f16.launch(
                    (div_ceil(run_m * hd, 256), 1, 1),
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
                )
            }
        }
    }

    pub(super) fn launch_layer_post_attn(&self, il: usize, sub0: usize, sub_m: usize, defer_hc_ffn: bool) -> Result<(), String> {
        let lyr = &self.layers[il];
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let inp_ptr = self.inp_buf.as_device_ptr() + (sub0 * hc * d * 4) as u64;
        let sub_tmp = self.sub_inp_tmp.as_device_ptr();
        let cur_ptr = self.cur_f32.as_device_ptr() + (sub0 * d * 4) as u64;
        let pre_prev_ptr = self.pre_prev.as_device_ptr() + (sub0 * hc * 4) as u64;
        let ffn_post_ptr = self.ffn_post.as_device_ptr() + (sub0 * hc * 4) as u64;
        let ffn_comb_ptr = self.ffn_comb.as_device_ptr() + (sub0 * hc * hc * 4) as u64;
        let dev_pos_ptr = self.dev_pos.as_device_ptr() + (sub0 * 4) as u64;
        let comp_rope = self.cfg.compress_ratios[il] != 0;
        let n_nope = DSV41_HEAD_DIM - self.cfg.n_rot;

        let attn_fused_rope_q8 = self.opt_attn && self.use_trunk_q8_1 && sub_m <= 8;
        if !attn_fused_rope_q8 {
            if self.use_trunk_q8_1 && sub_m <= 8 && self.opt_trunk && (n_nope & 31) == 0 {
                self.launch_rope_to_q8_1(
                    self.attn_out.as_device_ptr(),
                    dev_pos_ptr,
                    self.x_q8_1.as_device_ptr(),
                    sub_m,
                    self.cfg.n_head,
                    DSV41_HEAD_DIM,
                    n_nope,
                    comp_rope,
                    -1.0,
                )?;
            } else {
                self.apply_rope(
                    self.attn_out.as_device_ptr(),
                    dev_pos_ptr,
                    sub_m,
                    self.cfg.n_head,
                    DSV41_HEAD_DIM,
                    n_nope,
                    comp_rope,
                    -1.0,
                )?;
                if self.use_trunk_q8_1 && sub_m <= 8 {
                    let ng = self.cfg.o_group_count;
                    let in_g = self.cfg.n_head * DSV41_HEAD_DIM / ng;
                    self.quantize_q8_1(self.attn_out.as_device_ptr(), self.x_q8_1.as_device_ptr(), sub_m, ng * in_g)?;
                }
            }
        }

        let mut wo_b_q8_ready = false;
        if self.use_trunk_q8_1 && sub_m <= 8 {
            let ng = self.cfg.o_group_count;
            let out_g = self.cfg.o_lora_rank;
            let in_g = self.cfg.n_head * DSV41_HEAD_DIM / ng;
            let mut w_p = self.weight_bufs[lyr.wo_a.buf_idx].as_device_ptr();
            let mut xq = self.x_q8_1.as_device_ptr();
            let mut y_p = self.oa.as_device_ptr();
            let mut m_i = sub_m as i32;
            let mut ng_i = ng as i32;
            let mut og_i = out_g as i32;
            let mut ig_i = in_g as i32;
            unsafe {
                if sub_m == 1
                    && self.opt_r2_q5k
                    && (out_g & 31) == 0
                    && in_g <= 4096
                    && matches!(lyr.wo_b.ty, GgmlType::Q5_K | GgmlType::Q8_0)
                    && (ng * (out_g >> 5)) * BLOCK_Q8_1_BYTES <= self.cur_q8_1.bytes()
                {
                    let mut yq = self.cur_q8_1.as_device_ptr();
                    self.kernels.grouped_gemv_q5_k_q8_1_m1_q8out.launch(
                        ((ng * (out_g >> 5)) as u32, 1, 1),
                        (512, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w_p as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut yq as *mut _ as *mut c_void,
                            &mut ng_i as *mut _ as *mut c_void,
                            &mut og_i as *mut _ as *mut c_void,
                            &mut ig_i as *mut _ as *mut c_void,
                        ],
                    )?;
                    wo_b_q8_ready = true;
                } else if sub_m == 1 {
                    self.kernels.grouped_gemv_q5_k_q8_1_m1.launch(
                        (div_ceil(ng * ((out_g + 1) / 2), 4), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w_p as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut y_p as *mut _ as *mut c_void,
                            &mut ng_i as *mut _ as *mut c_void,
                            &mut og_i as *mut _ as *mut c_void,
                            &mut ig_i as *mut _ as *mut c_void,
                        ],
                    )?;
                } else if (2..=5).contains(&sub_m) && (out_g & 1) == 0 {
                    self.kernels.grouped_gemv_q5_k_q8_1_mt_2rows.launch(
                        (div_ceil(ng * out_g, 8), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w_p as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut y_p as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut ng_i as *mut _ as *mut c_void,
                            &mut og_i as *mut _ as *mut c_void,
                            &mut ig_i as *mut _ as *mut c_void,
                        ],
                    )?;
                } else {
                    self.kernels.grouped_gemv_q5_k_q8_1.launch(
                        (div_ceil(ng * out_g, 4), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut w_p as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut y_p as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut ng_i as *mut _ as *mut c_void,
                            &mut og_i as *mut _ as *mut c_void,
                            &mut ig_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
        } else if sub_m <= 16 {
            let mut w_p = self.weight_bufs[lyr.wo_a.buf_idx].as_device_ptr();
            let mut x_p = self.attn_out.as_device_ptr();
            let mut y_p = self.oa.as_device_ptr();
            let mut m_i = sub_m as i32;
            let mut ng_i = self.cfg.o_group_count as i32;
            let mut og_i = self.cfg.o_lora_rank as i32;
            let mut ig_i = (self.cfg.n_head * DSV41_HEAD_DIM / self.cfg.o_group_count) as i32;
            unsafe {
                self.kernels.grouped_gemv_q5_k_f32.launch(
                    (div_ceil(self.cfg.o_group_count * self.cfg.o_lora_rank, 4), sub_m as u32, 1),
                    (128, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut w_p as *mut _ as *mut c_void,
                        &mut x_p as *mut _ as *mut c_void,
                        &mut y_p as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut ng_i as *mut _ as *mut c_void,
                        &mut og_i as *mut _ as *mut c_void,
                        &mut ig_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
        } else {
            let ng = self.cfg.o_group_count;
            let out_g = self.cfg.o_lora_rank;
            let in_g = self.cfg.n_head * DSV41_HEAD_DIM / ng;
            let mut w_p = self.weight_bufs[lyr.wo_a.buf_idx].as_device_ptr();
            let mut wf_p = self.w_f16_stage.as_device_ptr();
            let mut tot_out = (ng * out_g) as i32;
            let mut in_g_i = in_g as i32;
            let nb = in_g >> 8;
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
            let xf_p = self.x_f16_stage.as_device_ptr();
            self.f32_to_f16(self.attn_out.as_device_ptr(), xf_p, sub_m * ng * in_g)?;
            self._cublas.gemm_strided_batched_f16_in(
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                out_g,
                sub_m,
                in_g,
                1.0,
                wf_p,
                in_g,
                (out_g * in_g) as i64,
                xf_p,
                ng * in_g,
                in_g as i64,
                0.0,
                self.oa.as_device_ptr(),
                CUDA_R_32F,
                ng * out_g,
                out_g as i64,
                ng,
                &self.stream,
            )?;
        }

        if wo_b_q8_ready {
            self.matmul_q8_1(lyr.wo_b, self.cur_q8_1.as_device_ptr(), self.oa.as_device_ptr(), cur_ptr, 1)?;
        } else {
            self.matmul(lyr.wo_b, self.oa.as_device_ptr(), cur_ptr, sub_m, false)?;
        }

        if defer_hc_ffn && self.opt_trunk && hc == 4 && d == 5120 && sub0 == 0 && sub_m <= 8 {
            let mut cur = cur_ptr;
            let mut res = inp_ptr;
            let mut post = self.attn_post.as_device_ptr();
            let mut comb = self.attn_comb.as_device_ptr();
            let mut pre_a = self.attn_pre.as_device_ptr();
            let mut nw = self.weight_bufs[lyr.ffn_norm.buf_idx].as_device_ptr();
            let mut yf = cur_ptr;
            let mut yq = self.gpu_moe_q8_x.as_device_ptr();
            let mut nt_i = sub_m as i32;
            let mut d_i = d as i32;
            let mut eps = self.cfg.rms_eps;
            unsafe {
                self.kernels.hc_post_inplace_pre_rms_norm_q8_1.launch(
                    (sub_m as u32, 1, 1),
                    (512, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut cur as *mut _ as *mut c_void,
                        &mut res as *mut _ as *mut c_void,
                        &mut post as *mut _ as *mut c_void,
                        &mut comb as *mut _ as *mut c_void,
                        &mut pre_a as *mut _ as *mut c_void,
                        &mut nw as *mut _ as *mut c_void,
                        &mut yf as *mut _ as *mut c_void,
                        &mut yq as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                    ],
                )?;
            }
        } else {
            if hc == 4 && (d & 3) == 0 {
                let mut cur = cur_ptr;
                let mut res = inp_ptr;
                let mut post = self.attn_post.as_device_ptr();
                let mut comb = self.attn_comb.as_device_ptr();
                let mut nt_i = sub_m as i32;
                let mut d_i = d as i32;
                unsafe {
                    self.kernels.hc_post_inplace.launch(
                        (div_ceil(sub_m * (d / 4), 256), 1, 1),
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
            } else {
                self.hc_post(
                    cur_ptr,
                    inp_ptr,
                    self.attn_post.as_device_ptr(),
                    self.attn_comb.as_device_ptr(),
                    sub_tmp,
                    sub_m,
                )?;
                self.inp_buf.copy_from_dev_async(
                    sub0 * hc * d * 4,
                    sub_tmp,
                    sub_m * hc * d * 4,
                    &self.stream,
                )?;
            }

            if !defer_hc_ffn {
                self.hc_mixes(
                    inp_ptr,
                    lyr.hc_ffn_fn,
                    lyr.hc_ffn_scale,
                    lyr.hc_ffn_base,
                    pre_prev_ptr,
                    ffn_post_ptr,
                    ffn_comb_ptr,
                    sub_m,
                )?;
            }
            if self.opt_trunk && hc == 4 && d == 5120 && sub0 == 0 && sub_m <= 8 {
                self.launch_hc_pre_rms_norm_q8_1(
                    inp_ptr,
                    self.attn_pre.as_device_ptr(),
                    self.weight_bufs[lyr.ffn_norm.buf_idx].as_device_ptr(),
                    cur_ptr,
                    self.gpu_moe_q8_x.as_device_ptr(),
                    sub_m,
                    d,
                    false,
                )?;
            } else {
                self.hc_pre(inp_ptr, self.attn_pre.as_device_ptr(), cur_ptr, sub_m)?;
                self.rms_norm(
                    cur_ptr,
                    self.weight_bufs[lyr.ffn_norm.buf_idx].as_device_ptr(),
                    cur_ptr,
                    sub_m,
                    d,
                )?;
            }
        }

        self.matmul(lyr.ffn_gate_inp, cur_ptr, self.moe_logits.as_device_ptr(), sub_m, sub_m <= 32)?;
        {
            let mut l_p = self.moe_logits.as_device_ptr();
            let mut b_p = self.weight_bufs[lyr.exp_probs_b.buf_idx].as_device_ptr();
            let mut ids_p = self.dev_topk_ids.as_device_ptr() + (sub0 * self.cfg.n_expert_used * 4) as u64;
            let mut w_p = self.dev_topk_weights.as_device_ptr() + (sub0 * self.cfg.n_expert_used * 4) as u64;
            let mut nt_i = sub_m as i32;
            let mut ne_i = self.cfg.n_expert as i32;
            let mut tk_i = self.cfg.n_expert_used as i32;
            let mut ws = if self.cfg.n_expert_used > 1 {
                self.cfg.expert_weights_scale
            } else {
                1.0
            };
            unsafe {
                if self.opt_trunk && self.cfg.n_expert <= 512 && self.cfg.n_expert_used <= 16 {
                    self.kernels.moe_route_fast.launch(
                        (sub_m as u32, 1, 1),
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
                        (sub_m as u32, 1, 1),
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
        Ok(())
    }

    pub(super) fn launch_layer_hc_ffn(&self, il: usize, sub0: usize, sub_m: usize) -> Result<(), String> {
        let lyr = &self.layers[il];
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let inp_ptr = self.inp_buf.as_device_ptr() + (sub0 * hc * d * 4) as u64;
        let pre_prev_ptr = self.pre_prev.as_device_ptr() + (sub0 * hc * 4) as u64;
        let ffn_post_ptr = self.ffn_post.as_device_ptr() + (sub0 * hc * 4) as u64;
        let ffn_comb_ptr = self.ffn_comb.as_device_ptr() + (sub0 * hc * hc * 4) as u64;
        self.hc_mixes(
            inp_ptr,
            lyr.hc_ffn_fn,
            lyr.hc_ffn_scale,
            lyr.hc_ffn_base,
            pre_prev_ptr,
            ffn_post_ptr,
            ffn_comb_ptr,
            sub_m,
        )
    }

    pub(super) fn launch_layer_shexp(&self, il: usize, sub0: usize, sub_m: usize) -> Result<(), String> {
        let lyr = &self.layers[il];
        let d = self.cfg.n_embd;
        let ff_exp = self.cfg.n_ff_exp;
        let cur_ptr = self.cur_f32.as_device_ptr() + (sub0 * d * 4) as u64;
        let out_ptr = self.dev_moe_out.as_device_ptr() + (sub0 * d * 4) as u64;

        let q8_x_ready = self.opt_trunk && self.cfg.hc_mult == 4 && d == 5120 && sub0 == 0 && sub_m <= 8;
        if sub0 == 0 && sub_m <= 8 && !q8_x_ready {
            self.quantize_q8_1(cur_ptr, self.gpu_moe_q8_x.as_device_ptr(), sub_m, d)?;
        }

        if self.use_trunk_q8_1
            && sub_m == 1
            && lyr.ffn_gate_shexp.ty == GgmlType::Q5_K
            && lyr.ffn_up_shexp.ty == GgmlType::Q5_K
        {
            let mut wg = self.weight_bufs[lyr.ffn_gate_shexp.buf_idx].as_device_ptr();
            let mut wu = self.weight_bufs[lyr.ffn_up_shexp.buf_idx].as_device_ptr();
            let mut xq = self.gpu_moe_q8_x.as_device_ptr();
            let mut out_g = self.shexp_gate.as_device_ptr();
            let mut n_i = ff_exp as i32;
            let mut k_i = d as i32;
            let mut clamp = self.cfg.swiglu_clamp_shexp[il];
            unsafe {
                if self.opt_r2_q5k && ((d >> 8) % 5) == 0 && (d >> 8) >= 5 {
                    self.kernels.q5_k_gate_up_swiglu_m1_sk5.launch(
                        (ff_exp as u32, 1, 1),
                        (160, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wg as *mut _ as *mut c_void,
                            &mut wu as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut out_g as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                            &mut clamp as *mut _ as *mut c_void,
                        ],
                    )?;
                } else {
                    self.kernels.q5_k_gate_up_swiglu_m1.launch(
                        (div_ceil(ff_exp, 2), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wg as *mut _ as *mut c_void,
                            &mut wu as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut out_g as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                            &mut clamp as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
            self.quantize_q8_1(self.shexp_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), 1, ff_exp)?;
            return self.matmul_q8_1(lyr.ffn_down_shexp, self.gpu_moe_q8_mid.as_device_ptr(), self.shexp_gate.as_device_ptr(), out_ptr, 1);
        }

        if self.opt_mt
            && self.use_trunk_q8_1
            && sub0 == 0
            && sub_m >= 2
            && sub_m <= 8
            && (ff_exp & 31) == 0
            && lyr.ffn_gate_shexp.ty == GgmlType::Q5_K
            && lyr.ffn_up_shexp.ty == GgmlType::Q5_K
        {
            let mut wg = self.weight_bufs[lyr.ffn_gate_shexp.buf_idx].as_device_ptr();
            let mut wu = self.weight_bufs[lyr.ffn_up_shexp.buf_idx].as_device_ptr();
            let mut xq = self.gpu_moe_q8_x.as_device_ptr();
            let mut midq = self.gpu_moe_q8_mid.as_device_ptr();
            let mut m_i = sub_m as i32;
            let mut n_i = ff_exp as i32;
            let mut k_i = d as i32;
            let mut clamp = self.cfg.swiglu_clamp_shexp[il];
            unsafe {
                self.kernels.q5_k_gate_up_swiglu_q8_mt.launch(
                    (div_ceil(ff_exp, 32), div_ceil(sub_m, 4), 1),
                    (512, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut wg as *mut _ as *mut c_void,
                        &mut wu as *mut _ as *mut c_void,
                        &mut xq as *mut _ as *mut c_void,
                        &mut midq as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut clamp as *mut _ as *mut c_void,
                    ],
                )?;
            }
            return self.matmul_q8_1(lyr.ffn_down_shexp, self.gpu_moe_q8_mid.as_device_ptr(), self.shexp_gate.as_device_ptr(), out_ptr, sub_m);
        }

        if self.use_trunk_q8_1 && sub_m <= 8 {
            if sub0 != 0 {
                self.quantize_q8_1(cur_ptr, self.gpu_moe_q8_x.as_device_ptr(), sub_m, d)?;
            }
            self.matmul_q8_1(lyr.ffn_gate_shexp, self.gpu_moe_q8_x.as_device_ptr(), cur_ptr, self.shexp_gate.as_device_ptr(), sub_m)?;
            self.matmul_q8_1(lyr.ffn_up_shexp, self.gpu_moe_q8_x.as_device_ptr(), cur_ptr, self.shexp_up.as_device_ptr(), sub_m)?;
        } else {
            self.matmul(lyr.ffn_gate_shexp, cur_ptr, self.shexp_gate.as_device_ptr(), sub_m, false)?;
            self.matmul(lyr.ffn_up_shexp, cur_ptr, self.shexp_up.as_device_ptr(), sub_m, false)?;
        }

        {
            let n_swi = sub_m * ff_exp;
            let mut g_p = self.shexp_gate.as_device_ptr();
            let mut u_p = self.shexp_up.as_device_ptr();
            let mut n_i = n_swi as i32;
            let mut clamp = self.cfg.swiglu_clamp_shexp[il];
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
                        &mut clamp as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }
        if self.use_trunk_q8_1 && sub_m <= 8 {
            self.quantize_q8_1(self.shexp_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), sub_m, ff_exp)?;
            self.matmul_q8_1(lyr.ffn_down_shexp, self.gpu_moe_q8_mid.as_device_ptr(), self.shexp_gate.as_device_ptr(), out_ptr, sub_m)
        } else {
            self.matmul(lyr.ffn_down_shexp, self.shexp_gate.as_device_ptr(), out_ptr, sub_m, false)
        }
    }

    pub(super) fn launch_layer_ffn_post(&self, sub0: usize, sub_m: usize) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let out_ptr = self.dev_moe_out.as_device_ptr() + (sub0 * d * 4) as u64;
        let inp_ptr = self.inp_buf.as_device_ptr() + (sub0 * hc * d * 4) as u64;
        let ffn_post_ptr = self.ffn_post.as_device_ptr() + (sub0 * hc * 4) as u64;
        let ffn_comb_ptr = self.ffn_comb.as_device_ptr() + (sub0 * hc * hc * 4) as u64;
        if hc == 4 && (d & 3) == 0 {
            let mut cur = out_ptr;
            let mut res = inp_ptr;
            let mut post = ffn_post_ptr;
            let mut comb = ffn_comb_ptr;
            let mut nt_i = sub_m as i32;
            let mut d_i = d as i32;
            unsafe {
                self.kernels.hc_post_inplace.launch(
                    (div_ceil(sub_m * (d / 4), 256), 1, 1),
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
                )
            }
        } else {
            let sub_tmp = self.sub_inp_tmp.as_device_ptr();
            self.hc_post(out_ptr, inp_ptr, ffn_post_ptr, ffn_comb_ptr, sub_tmp, sub_m)?;
            self.inp_buf.copy_from_dev_async(
                sub0 * hc * d * 4,
                sub_tmp,
                sub_m * hc * d * 4,
                &self.stream,
            )
        }
    }

    pub(super) fn launch_head_m1(&self) -> Result<(), String> {
        self.launch_head(1, false)
    }

    pub(super) fn launch_head(&self, nt: usize, all_logits: bool) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let (rows, inp_ptr, pre_ptr) = if all_logits {
            (nt, self.inp_buf.as_device_ptr(), self.pre_prev.as_device_ptr())
        } else {
            (
                1usize,
                self.inp_buf.as_device_ptr() + ((nt - 1) * hc * d * 4) as u64,
                self.pre_prev.as_device_ptr() + ((nt - 1) * hc * 4) as u64,
            )
        };
        if self.opt_trunk && hc == 4 && d == 5120 && rows <= 8 {
            let yq = if self.use_trunk_q8_1 { self.cur_q8_1.as_device_ptr() } else { 0 };
            self.launch_hc_pre_rms_norm_q8_1(
                inp_ptr,
                pre_ptr,
                self.weight_bufs[self.output_norm.buf_idx].as_device_ptr(),
                self.cur_f32.as_device_ptr(),
                yq,
                rows,
                d,
                false,
            )?;
            if self.use_trunk_q8_1 {
                return self.matmul_q8_1(
                    self.output_weight,
                    self.cur_q8_1.as_device_ptr(),
                    self.cur_f32.as_device_ptr(),
                    self.dev_logits.as_device_ptr(),
                    rows,
                );
            }
            return self.matmul(
                self.output_weight,
                self.cur_f32.as_device_ptr(),
                self.dev_logits.as_device_ptr(),
                rows,
                false,
            );
        }
        self.hc_pre(inp_ptr, pre_ptr, self.cur_f32.as_device_ptr(), rows)?;
        self.rms_norm(
            self.cur_f32.as_device_ptr(),
            self.weight_bufs[self.output_norm.buf_idx].as_device_ptr(),
            self.cur_f32.as_device_ptr(),
            rows,
            d,
        )?;
        self.matmul(
            self.output_weight,
            self.cur_f32.as_device_ptr(),
            self.dev_logits.as_device_ptr(),
            rows,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_moe_decode_m1(
        &mut self,
        il: usize,
        n_cpu: usize,
        cur_len: usize,
        defer_hc_ffn: bool,
        use_dg: bool,
        do_gpu_prof: bool,
        cap: &mut GraphCaptureState,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let ff_exp = self.cfg.n_ff_exp;
        let expert_bytes = (self.moe.layers[il].gate_mat_bytes
            + self.moe.layers[il].up_mat_bytes
            + self.moe.layers[il].down_mat_bytes) as u64;
        if do_gpu_prof {
            self.gpu_breakdown.as_ref().unwrap().ev_layers[il][7].record(&self.stream)?;
        }
        let t_gpu_hits = Instant::now();
        let n_hits = self.gpu_hits.len();
        self.phase_telemetry.vram_bytes_moved = self
            .phase_telemetry
            .vram_bytes_moved
            .saturating_add((n_hits as u64).saturating_mul(expert_bytes));
        if n_hits > 0 {
            let lr = &self.moe.layers[il];
            let same_gu = lr.gate_ty == lr.up_ty;
            if same_gu && n_hits <= 6 {
                let mut g_ptrs = [0u64; 6];
                let mut u_ptrs = [0u64; 6];
                let mut d_ptrs = [0u64; 6];
                let mut wts = [0.0f32; 6];
                for (h, &(loc, eid)) in self.gpu_hits.iter().enumerate() {
                    g_ptrs[h] = loc.gate_ptr;
                    u_ptrs[h] = loc.up_ptr;
                    d_ptrs[h] = loc.down_ptr;
                    wts[h] = self.exp_pairs[eid][0].1;
                }
                self.launch_moe6_full(
                    lr.gate_ty,
                    lr.down_ty,
                    &g_ptrs,
                    &u_ptrs,
                    &d_ptrs,
                    &wts,
                    n_hits,
                    ff_exp,
                    d,
                    self.cfg.swiglu_clamp_exp[il],
                    self.dev_moe_out.as_device_ptr(),
                    self.opt_gpu_soa,
                )?;
            } else {
                for &(loc, eid) in &self.gpu_hits {
                    let w = self.exp_pairs[eid][0].1;
                    self.matmul_iq_vram(loc.gate_ty, loc.gate_ptr, self.gpu_moe_q8_x.as_device_ptr(), true, false, self.gpu_moe_gate.as_device_ptr(), 1, ff_exp, d, self.opt_gpu_soa)?;
                    self.matmul_iq_vram(loc.up_ty, loc.up_ptr, self.gpu_moe_q8_x.as_device_ptr(), true, false, self.gpu_moe_up.as_device_ptr(), 1, ff_exp, d, self.opt_gpu_soa)?;
                    let mut gp = self.gpu_moe_gate.as_device_ptr();
                    let mut up = self.gpu_moe_up.as_device_ptr();
                    let mut ni = ff_exp as i32;
                    let mut cl = self.cfg.swiglu_clamp_exp[il];
                    unsafe {
                        self.kernels.swiglu_clamp.launch((div_ceil(ff_exp, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [&mut gp as *mut _ as *mut c_void, &mut up as *mut _ as *mut c_void, &mut gp as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void])?;
                    }
                    self.quantize_q8_1(self.gpu_moe_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), 1, ff_exp)?;
                    self.matmul_iq_vram(loc.down_ty, loc.down_ptr, self.gpu_moe_q8_mid.as_device_ptr(), true, false, self.gpu_moe_down.as_device_ptr(), 1, d, ff_exp, self.opt_gpu_soa)?;
                    self.dev_row_idxs.upload_at_async(0, &[0i32], &self.stream)?;
                    self.dev_row_weights.upload_at_async(0, &[w], &self.stream)?;
                    let mut dst_p = self.dev_moe_out.as_device_ptr();
                    let mut src_p = self.gpu_moe_down.as_device_ptr();
                    let mut tp = self.dev_row_idxs.as_device_ptr();
                    let mut wp = self.dev_row_weights.as_device_ptr();
                    let mut m_i = 1i32;
                    let mut d_i = d as i32;
                    unsafe {
                        self.kernels.weighted_add_rows.launch((div_ceil(d / 4, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [&mut dst_p as *mut _ as *mut c_void, &mut src_p as *mut _ as *mut c_void, &mut tp as *mut _ as *mut c_void, &mut wp as *mut _ as *mut c_void, &mut m_i as *mut _ as *mut c_void, &mut d_i as *mut _ as *mut c_void])?;
                    }
                }
            }
        }
        self.phase_telemetry.gpu_trunk_us = self
            .phase_telemetry
            .gpu_trunk_us
            .saturating_add(t_gpu_hits.elapsed().as_micros() as u64);
        if do_gpu_prof {
            self.gpu_breakdown.as_ref().unwrap().ev_layers[il][8].record(&self.stream)?;
        }
        if defer_hc_ffn {
            let t_hc = Instant::now();
            self.run_or_capture_hc_ffn(1, il, use_dg, cap)?;
            self.phase_telemetry.gpu_trunk_us = self
                .phase_telemetry
                .gpu_trunk_us
                .saturating_add(t_hc.elapsed().as_micros() as u64);
        }

        if n_cpu > 0 {
            let cur_sl = unsafe { pin_slice::<f32>(&self.pin_cur, cur_len) };
            let moe_out_sl = unsafe {
                core::slice::from_raw_parts_mut(self.pin_moe_out.as_mut_ptr() as *mut f32, cur_len)
            };
            let t_cpu = Instant::now();
            let r4_before = self.moe.r4_stats_snapshot();
            let mut n_cpu_exec = n_cpu;
            if self.vcache.enabled && n_cpu >= self.decode_pcie_min {
                let n_pcie_dec = if n_cpu >= 6 { 2 } else { 1 };
                n_cpu_exec = n_cpu - n_pcie_dec;
                let n_cpu_run = n_cpu_exec;
                unsafe {
                    self.moe.eval_cpu_jobs_bg(il, cur_sl, 1, &self.cpu_misses[..n_cpu_run], self.cfg.swiglu_clamp_exp[il], moe_out_sl, self.pool);
                }
                let mut staged_locs: [Option<VramExpertLoc>; 4] = [None; 4];
                let first_eid = self.cpu_misses[n_cpu_run].0;
                staged_locs[0] = Some(self.stage_pcie_expert(0, il, first_eid, self.opt_gpu_soa)?);
                for pi in 0..n_pcie_dec {
                    let buf = pi & 3;
                    let loc = staged_locs[buf].unwrap();
                    if pi + 1 < n_pcie_dec {
                        let nb = (pi + 1) & 3;
                        let neid = self.cpu_misses[n_cpu_run + pi + 1].0;
                        staged_locs[nb] = Some(self.stage_pcie_expert(nb, il, neid, self.opt_gpu_soa)?);
                    }
                    self.stream.wait_event(&self.ev_pcie_ready[buf])?;
                    let w = self.cpu_misses[n_cpu_run + pi].1[0].1;
                    if loc.gate_ty == loc.up_ty {
                        let gp = [loc.gate_ptr, 0, 0, 0, 0, 0];
                        let up = [loc.up_ptr, 0, 0, 0, 0, 0];
                        let dp = [loc.down_ptr, 0, 0, 0, 0, 0];
                        let wts = [w, 0.0, 0.0, 0.0, 0.0, 0.0];
                        self.launch_moe6_full(
                            loc.gate_ty,
                            loc.down_ty,
                            &gp,
                            &up,
                            &dp,
                            &wts,
                            1,
                            ff_exp,
                            d,
                            self.cfg.swiglu_clamp_exp[il],
                            self.dev_moe_out.as_device_ptr(),
                            self.opt_gpu_soa,
                        )?;
                    } else {
                        self.matmul_iq_vram(loc.gate_ty, loc.gate_ptr, self.gpu_moe_q8_x.as_device_ptr(), true, false, self.gpu_moe_gate.as_device_ptr(), 1, ff_exp, d, self.opt_gpu_soa)?;
                        self.matmul_iq_vram(loc.up_ty, loc.up_ptr, self.gpu_moe_q8_x.as_device_ptr(), true, false, self.gpu_moe_up.as_device_ptr(), 1, ff_exp, d, self.opt_gpu_soa)?;
                        let mut gp = self.gpu_moe_gate.as_device_ptr();
                        let mut up = self.gpu_moe_up.as_device_ptr();
                        let mut ni = ff_exp as i32;
                        let mut cl = self.cfg.swiglu_clamp_exp[il];
                        unsafe {
                            self.kernels.swiglu_clamp.launch((div_ceil(ff_exp, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [&mut gp as *mut _ as *mut c_void, &mut up as *mut _ as *mut c_void, &mut gp as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void])?;
                        }
                        self.quantize_q8_1(self.gpu_moe_gate.as_device_ptr(), self.gpu_moe_q8_mid.as_device_ptr(), 1, ff_exp)?;
                        self.matmul_iq_vram(loc.down_ty, loc.down_ptr, self.gpu_moe_q8_mid.as_device_ptr(), true, false, self.gpu_moe_down.as_device_ptr(), 1, d, ff_exp, self.opt_gpu_soa)?;
                        self.dev_row_idxs.upload_at_async(0, &[0i32], &self.stream)?;
                        self.dev_row_weights.upload_at_async(0, &[w], &self.stream)?;
                        let mut dst_p = self.dev_moe_out.as_device_ptr();
                        let mut src_p = self.gpu_moe_down.as_device_ptr();
                        let mut tp = self.dev_row_idxs.as_device_ptr();
                        let mut wp = self.dev_row_weights.as_device_ptr();
                        let mut m_i = 1i32;
                        let mut d_i = d as i32;
                        unsafe {
                            self.kernels.weighted_add_rows.launch((div_ceil(d / 4, 256), 1, 1), (256, 1, 1), 0, &self.stream, &mut [&mut dst_p as *mut _ as *mut c_void, &mut src_p as *mut _ as *mut c_void, &mut tp as *mut _ as *mut c_void, &mut wp as *mut _ as *mut c_void, &mut m_i as *mut _ as *mut c_void, &mut d_i as *mut _ as *mut c_void])?;
                        }
                    }
                    self.ev_pcie_done[buf].record(&self.stream)?;
                }
                self.moe.wait_cpu_jobs_bg(self.pool);
            } else {
                self.moe.eval_cpu_jobs(il, cur_sl, 1, &self.cpu_misses[..n_cpu], self.cfg.swiglu_clamp_exp[il], moe_out_sl, self.pool);
            }
            let cpu_us = t_cpu.elapsed().as_micros() as u64;
            if self.profile_phases {
                self.stats.cpu_moe_us += cpu_us;
            }
            self.phase_telemetry.cpu_moe_us = self
                .phase_telemetry
                .cpu_moe_us
                .saturating_add(cpu_us);
            self.record_cpu_moe_tier_telemetry(il, n_cpu_exec, r4_before);
            let t_h2d = Instant::now();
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
    fn run_moe_decode_mt_grouped(
        &mut self,
        il: usize,
        nt: usize,
        n_cpu: usize,
        cur_len: usize,
        defer_hc_ffn: bool,
        use_dg: bool,
        cap: &mut GraphCaptureState,
    ) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let ff_exp = self.cfg.n_ff_exp;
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

        let gate_ty = self.moe.layers[il].gate_ty;
        let up_ty = self.moe.layers[il].up_ty;
        debug_assert_eq!(gate_ty, up_ty);
        let down_ty = self.moe.layers[il].down_ty;
        let desc_sz = core::mem::size_of::<MoeGroupDesc>();
        let mut desc_cursor = 0usize;

        let t_gpu_grp = Instant::now();
        let pcie_us_before = self.phase_telemetry.pcie_dma_us;
        self.phase_telemetry.vram_bytes_moved = self
            .phase_telemetry
            .vram_bytes_moved
            .saturating_add((self.gpu_hits.len() as u64).saturating_mul(expert_bytes));
        if !self.gpu_hits.is_empty() {
            let mut mid_slot = 0usize;
            let descs_sl = unsafe {
                core::slice::from_raw_parts_mut(
                    self.pin_moe_descs.as_mut_ptr() as *mut MoeGroupDesc,
                    MAX_GROUPED_MOE_DESCS,
                )
            };
            for i in 0..self.gpu_hits.len() {
                let (loc, eid) = self.gpu_hits[i];
                for chunk in self.exp_pairs[eid].chunks(4) {
                    let mut tok_ids = [0i32; 4];
                    let mut weights = [0.0f32; 4];
                    for (j, &(t, w)) in chunk.iter().enumerate() {
                        tok_ids[j] = t as i32;
                        weights[j] = w;
                    }
                    descs_sl[desc_cursor] = MoeGroupDesc {
                        gate_ptr: loc.gate_ptr,
                        up_ptr: loc.up_ptr,
                        down_ptr: loc.down_ptr,
                        m_cnt: chunk.len() as i32,
                        mid_base: mid_slot as i32,
                        tok_ids,
                        weights,
                    };
                    mid_slot += chunk.len();
                    desc_cursor += 1;
                }
            }
            if desc_cursor > 0 {
                self.dev_moe_descs.upload_at_async_raw(
                    0,
                    self.pin_moe_descs.as_ptr(),
                    desc_cursor * desc_sz,
                    &self.stream,
                )?;
                self.phase_telemetry.pcie_bytes_moved = self
                    .phase_telemetry
                    .pcie_bytes_moved
                    .saturating_add((desc_cursor * desc_sz) as u64);
                self.launch_moe_grouped_full(
                    gate_ty,
                    down_ty,
                    self.dev_moe_descs.as_device_ptr(),
                    desc_cursor,
                    ff_exp,
                    d,
                    self.cfg.swiglu_clamp_exp[il],
                    self.dev_moe_out.as_device_ptr(),
                    self.opt_gpu_soa,
                )?;
            }
        }

        if !self.pcie_misses.is_empty() {
            let pcie_list: Vec<usize> = self.pcie_misses.clone();
            for batch in pcie_list.chunks(4) {
                let mut staged = [VramExpertLoc {
                    gate_ptr: 0, up_ptr: 0, down_ptr: 0,
                    gate_ty, up_ty, down_ty,
                }; 4];
                for (b, &eid) in batch.iter().enumerate() {
                    staged[b] = self.stage_pcie_expert(b, il, eid, self.opt_gpu_soa)?;
                }
                for b in 0..batch.len() {
                    self.stream.wait_event(&self.ev_pcie_ready[b])?;
                }
                let desc_off = desc_cursor;
                let mut mid_slot = 0usize;
                {
                    let descs_sl = unsafe {
                        core::slice::from_raw_parts_mut(
                            self.pin_moe_descs.as_mut_ptr() as *mut MoeGroupDesc,
                            MAX_GROUPED_MOE_DESCS,
                        )
                    };
                    for (b, &eid) in batch.iter().enumerate() {
                        let loc = staged[b];
                        for chunk in self.exp_pairs[eid].chunks(4) {
                            let mut tok_ids = [0i32; 4];
                            let mut weights = [0.0f32; 4];
                            for (j, &(t, w)) in chunk.iter().enumerate() {
                                tok_ids[j] = t as i32;
                                weights[j] = w;
                            }
                            descs_sl[desc_cursor] = MoeGroupDesc {
                                gate_ptr: loc.gate_ptr,
                                up_ptr: loc.up_ptr,
                                down_ptr: loc.down_ptr,
                                m_cnt: chunk.len() as i32,
                                mid_base: mid_slot as i32,
                                tok_ids,
                                weights,
                            };
                            mid_slot += chunk.len();
                            desc_cursor += 1;
                        }
                    }
                }
                let batch_descs = desc_cursor - desc_off;
                if batch_descs > 0 {
                    let byte_off = desc_off * desc_sz;
                    self.dev_moe_descs.upload_at_async_raw(
                        byte_off,
                        unsafe { self.pin_moe_descs.as_ptr().add(byte_off) },
                        batch_descs * desc_sz,
                        &self.stream,
                    )?;
                    self.phase_telemetry.pcie_bytes_moved = self
                        .phase_telemetry
                        .pcie_bytes_moved
                        .saturating_add((batch_descs * desc_sz) as u64);
                    self.launch_moe_grouped_full(
                        gate_ty,
                        down_ty,
                        self.dev_moe_descs.as_device_ptr() + byte_off as u64,
                        batch_descs,
                        ff_exp,
                        d,
                        self.cfg.swiglu_clamp_exp[il],
                        self.dev_moe_out.as_device_ptr(),
                        self.opt_gpu_soa,
                    )?;
                }
                for b in 0..batch.len() {
                    self.ev_pcie_done[b].record(&self.stream)?;
                }
            }
        }

        let pcie_delta = self.phase_telemetry.pcie_dma_us.saturating_sub(pcie_us_before);
        let gpu_us = (t_gpu_grp.elapsed().as_micros() as u64).saturating_sub(pcie_delta);
        self.phase_telemetry.gpu_trunk_us = self
            .phase_telemetry
            .gpu_trunk_us
            .saturating_add(gpu_us);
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

    fn choose_prefill_pcie_take(&self, min_toks_pcie: usize) -> usize {
        let n_gpu = self.gpu_hits.len();
        let n_miss = self.pcie_misses.len();
        if n_gpu <= 512 && n_miss <= 512 {
            let mut gpu_lens = [0usize; 512];
            let mut miss_lens = [0usize; 512];
            for (i, &(_, eid)) in self.gpu_hits.iter().enumerate() {
                gpu_lens[i] = self.exp_pairs[eid].len();
            }
            for (i, &eid) in self.pcie_misses.iter().enumerate() {
                miss_lens[i] = self.exp_pairs[eid].len();
            }
            choose_prefill_pcie_take(
                self.prefill_pcie_frac,
                &gpu_lens[..n_gpu],
                &miss_lens[..n_miss],
                min_toks_pcie,
            )
        } else {
            let gpu_lens: Vec<usize> = self
                .gpu_hits
                .iter()
                .map(|&(_, eid)| self.exp_pairs[eid].len())
                .collect();
            let miss_lens: Vec<usize> = self
                .pcie_misses
                .iter()
                .map(|&eid| self.exp_pairs[eid].len())
                .collect();
            choose_prefill_pcie_take(
                self.prefill_pcie_frac,
                &gpu_lens,
                &miss_lens,
                min_toks_pcie,
            )
        }
    }

    pub fn forward_chunk(
        &mut self,
        tokens: &[i32],
        history: &[i32],
        start_pos: usize,
        return_logits: bool,
    ) -> Result<Option<Vec<f32>>, String> {
        self.forward_chunk_impl_slot(0, tokens, history, start_pos, return_logits, false, false)
    }

    pub fn forward_chunk_for_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
        history: &[i32],
        start_pos: usize,
        return_logits: bool,
    ) -> Result<Option<Vec<f32>>, String> {
        if slot >= self.max_slots() {
            return Err(format!(
                "forward_chunk_for_slot: slot {slot} out of range 0..{}",
                self.max_slots()
            ));
        }
        self.forward_chunk_impl_slot(slot, tokens, history, start_pos, return_logits, false, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_chunk_impl_slot(
        &mut self,
        kv_slot_idx: usize,
        tokens: &[i32],
        history: &[i32],
        start_pos: usize,
        return_logits: bool,
        all_logits: bool,
        spec_mode: bool,
    ) -> Result<Option<Vec<f32>>, String> {
        let nt = tokens.len();
        assert!(nt > 0 && nt <= self.max_chunk);
        assert_eq!(start_pos, self.kv_slot(kv_slot_idx).seq_len);
        assert!(start_pos + nt <= self.max_ctx);
        assert!(history.len() >= start_pos + nt);
        for &tid in tokens {
            if tid < 0 || (tid as usize) >= self.vocab_size {
                return Err(format!(
                    "forward_chunk_impl: token_id {tid} out of range 0..{}",
                    self.vocab_size
                ));
            }
        }
        if all_logits {
            assert!(nt <= DSV41_MAX_SPEC_M);
        }

        let t_step = Instant::now();
        let prev_telem = self.phase_telemetry;

        self.poll_vcache_and_repack()?;

        let use_dg = kv_slot_idx == 0 && self.can_use_decode_graphs(nt);
        let is_graph_capture = use_dg && self.decode_graphs[nt].is_none();
        let do_gpu_prof = nt == 1 && !is_graph_capture && self.gpu_breakdown.is_some();
        if do_gpu_prof {
            self.gpu_breakdown.as_ref().unwrap().ev_start.record(&self.stream)?;
        }

        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let ff_exp = self.cfg.n_ff_exp;
        let defer_hc_ffn = self.opt_r2_hc && nt <= 8 && hc == 4 && d == 5120;
        let dspark_active = kv_slot_idx == 0
            && self.dspark_main_hidden.is_some()
            && hc == 4
            && (d & 3) == 0;
        let mut cap = GraphCaptureState::new(is_graph_capture, self.cfg.block_count, defer_hc_ffn);

        {
            let tok_raw = self
                .model
                .tensor_bytes("token_embd.weight")
                .ok_or("missing token_embd.weight")?;
            let tok_rb = GgmlType::Q5_K.nbytes(d).map_err(|e| e.to_string())?;
            let emb_sl = unsafe { pin_mut_slice::<f32>(&mut self.pin_emb, nt * d) };
            for (i, &tid) in tokens.iter().enumerate() {
                let row = &tok_raw[(tid as usize) * tok_rb..((tid as usize) + 1) * tok_rb];
                dequantize_row_q5_k(row, &mut emb_sl[i * d..(i + 1) * d]);
            }
            let t_emb_h2d = Instant::now();
            self.cur_f32.upload_at_async(0, emb_sl, &self.stream)?;
            self.phase_telemetry.pcie_dma_us = self
                .phase_telemetry
                .pcie_dma_us
                .saturating_add(t_emb_h2d.elapsed().as_micros() as u64);
            self.phase_telemetry.pcie_bytes_moved = self
                .phase_telemetry
                .pcie_bytes_moved
                .saturating_add((nt * d * 4) as u64);
        }

        {
            let pos_sl = unsafe { pin_mut_slice::<i32>(&mut self.pin_pos, nt) };
            let r2_sl = unsafe { pin_mut_slice::<i32>(&mut self.pin_n_vis_r2, nt) };
            let r1_sl = unsafe { pin_mut_slice::<i32>(&mut self.pin_n_vis_r1, nt) };
            for i in 0..nt {
                let p = (start_pos + i) as i32;
                pos_sl[i] = p;
                r2_sl[i] = (p + 1) / 2;
                r1_sl[i] = p + 1;
            }
            self.dev_pos.upload_at_async(0, pos_sl, &self.stream)?;
            self.dev_n_vis_r2.upload_at_async(0, r2_sl, &self.stream)?;
            self.dev_n_vis_r1.upload_at_async(0, r1_sl, &self.stream)?;
        }

        {
            let mut x = self.cur_f32.as_device_ptr();
            let mut out = self.inp_buf.as_device_ptr();
            let mut nt_i = nt as i32;
            let mut hc_i = hc as i32;
            let mut d_i = d as i32;
            unsafe {
                self.kernels.hc_init.launch(
                    (div_ceil(nt * hc * d, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut x as *mut _ as *mut c_void,
                        &mut out as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut hc_i as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }

        if do_gpu_prof {
            self.gpu_breakdown.as_ref().unwrap().ev_init_end.record(&self.stream)?;
        }

        let async_engram = self.opt_engram && nt <= ATTN_SUBCHUNK && !self.cfg.ple_layers.is_empty();
        if async_engram {
            let te = Instant::now();
            for ei in 0..self.cfg.ple_layers.len() {
                if self.cfg.ple_layers[ei] == 0 {
                    self.prefetch_engram_slot(ei, history, start_pos, nt)?;
                }
            }
            let eng_us = te.elapsed().as_micros() as u64;
            if self.profile_phases {
                self.stats.engram_us += eng_us;
            }
            self.phase_telemetry.engram_us = self.phase_telemetry.engram_us.saturating_add(eng_us);
        }

        let n_nope = DSV41_HEAD_DIM - self.cfg.n_rot;
        let kq_scale = 1.0f32 / (DSV41_HEAD_DIM as f32).sqrt();
        let debug_stats = self.debug_stats;
        let n_subchunks = (nt + ATTN_SUBCHUNK - 1) / ATTN_SUBCHUNK;
        let mut cand_sub_max = vec![0usize; n_subchunks];
        let mut pf_prof = PrefillProfileState::new(&self.ctx, nt >= 64 && self.prefill_profile, n_subchunks)?;
        let hoist_shexp = nt > ATTN_SUBCHUNK && align256(ff_exp * d * 2) * 3 <= FP16_STAGE_BYTES;
        let can_hoist_all = !use_dg
            && !spec_mode
            && !debug_stats
            && !do_gpu_prof
            && (0..self.cfg.block_count).all(|il| self.can_hoist_prefill_layer(il, nt));
        let allow_merge_graphs =
            use_dg && self.opt_r2_hc && self.gpu_breakdown.is_none() && !pf_prof.is_enabled() && !debug_stats;

        let trunk_step_bytes = if can_hoist_all {
            let macro_passes = div_ceil(n_subchunks, 4) as u64;
            let n_layers = self.cfg.block_count as u64;
            let approx_wqb_woa = n_layers.saturating_mul(144 * 1024 * 1024);
            let hoisted_once = self.trunk_non_shexp_vram_bytes.saturating_sub(approx_wqb_woa);
            hoisted_once
                .saturating_add(approx_wqb_woa.saturating_mul(macro_passes))
                .saturating_add(self.trunk_shexp_vram_bytes)
        } else {
            self.trunk_non_shexp_vram_bytes
                .saturating_mul(n_subchunks as u64)
                .saturating_add(if hoist_shexp {
                    self.trunk_shexp_vram_bytes
                } else {
                    self.trunk_shexp_vram_bytes.saturating_mul(n_subchunks as u64)
                })
        };
        self.phase_telemetry.vram_bytes_moved = self
            .phase_telemetry
            .vram_bytes_moved
            .saturating_add(trunk_step_bytes);

        let mut pending_promote: Option<(usize, [usize; 48], usize)> = None;
        let mut skip_next_pre_attn = false;

        for il in 0..self.cfg.block_count {
            let ratio = self.cfg.compress_ratios[il] as usize;

            if !use_dg && !spec_mode && !debug_stats && !do_gpu_prof && self.can_hoist_prefill_layer(il, nt) {
                self.run_hoisted_prefill_layer(
                    il,
                    kv_slot_idx,
                    nt,
                    history,
                    start_pos,
                    dspark_active,
                    &mut cand_sub_max,
                    &mut pf_prof,
                )?;
            } else {
                let mut sub0 = 0usize;
                while sub0 < nt {
                    let sub_idx = sub0 / ATTN_SUBCHUNK;
                    let sub_m = (nt - sub0).min(ATTN_SUBCHUNK);
                    let sub_pos = start_pos + sub0;

                    if do_gpu_prof {
                        self.gpu_breakdown.as_ref().unwrap().ev_layers[il][0].record(&self.stream)?;
                    }
                    if async_engram {
                        if let Some(ei) = self.cfg.engram_index(il) {
                            self.stream.wait_event(&self.ev_engram_ready[ei])?;
                        }
                    } else if let Some(ei) = self.cfg.engram_index(il) {
                        if self.layers[il].engram_kv.is_some() && self.layers[il].engram_gate.is_some() {
                            let te = Instant::now();
                            let n_cols = self.cfg.ple_n_heads;
                            let h_dim = self.cfg.ple_head_dim;
                            engram_hash_sequence(
                                &self.cfg,
                                ei,
                                &history[..sub_pos + sub_m],
                                sub_pos,
                                &mut self.host_engram_ids[..sub_m * n_cols],
                            );
                            {
                                let eng_out = unsafe {
                                    pin_mut_slice::<f32>(&mut self.pin_engram_rows[ei], sub_m * n_cols * h_dim)
                                };
                                if let Some(engram_tbl) = self.model.tensor_bytes("per_layer_token_embd.weight") {
                                    gather_engram_rows_f32(engram_tbl, h_dim, &self.host_engram_ids[..sub_m * n_cols], eng_out);
                                } else if let Some((file, base_off, _)) = self.model.tensor_file_loc("per_layer_token_embd.weight") {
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
                            }
                            self.launch_engram_gpu(il, ei, sub0, sub_m)?;
                            let eng_us = te.elapsed().as_micros() as u64;
                            if self.profile_phases {
                                self.stats.engram_us += eng_us;
                            }
                            self.phase_telemetry.engram_us = self.phase_telemetry.engram_us.saturating_add(eng_us);
                        }
                    }

                    if do_gpu_prof {
                        self.gpu_breakdown.as_ref().unwrap().ev_layers[il][1].record(&self.stream)?;
                    }
                    pf_prof.record_sub(sub_idx, 0, &self.stream)?;

                    let t_tr = Instant::now();
                    if dspark_active && sub0 == 0 && (37..=39).contains(&il) {
                        let cap_n = nt.min(DSPARK_CAPTURE_MAX_M);
                        let cap_off = nt - cap_n;
                        self.launch_pool_mhc_mean(
                            self.inp_buf.as_device_ptr() + (cap_off * hc * d * 4) as u64,
                            self.dspark_main_hidden.as_ref().unwrap().as_device_ptr(),
                            cap_n,
                            il - 37,
                        )?;
                    }
                    if skip_next_pre_attn {
                        skip_next_pre_attn = false;
                        cap.push_skipped_pre();
                    } else if kv_slot_idx == 0 {
                        self.run_or_capture_pre_attn(nt, il, sub0, sub_m, async_engram, use_dg, &mut cap)?;
                    } else {
                        self.launch_layer_pre_attn_proj(il, sub0, sub_m, async_engram)?;
                        self.launch_layer_rope_kv_write_slot(il, kv_slot_idx, sub0, 0, sub_m)?;
                    }
                    let tr_us = t_tr.elapsed().as_micros() as u64;
                    if self.profile_phases {
                        self.stats.trunk_us += tr_us;
                    }
                    self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(tr_us);
                    if do_gpu_prof {
                        self.gpu_breakdown.as_ref().unwrap().ev_layers[il][2].record(&self.stream)?;
                    }
                    pf_prof.record_sub(sub_idx, 1, &self.stream)?;

                    let t_attn = Instant::now();
                    let (active_comp_cache, active_topk, active_n_vis, k_sel_layer) = self
                        .run_layer_comp_and_indexer(
                            il,
                            kv_slot_idx,
                            sub0,
                            0,
                            sub_m,
                            sub_pos,
                            sub_idx,
                            ratio,
                            n_nope,
                            spec_mode,
                            &mut cand_sub_max,
                            self.use_trunk_q8_1 && sub_m <= 8,
                        )?;

                    if do_gpu_prof {
                        self.gpu_breakdown.as_ref().unwrap().ev_layers[il][3].record(&self.stream)?;
                    }
                    pf_prof.record_sub(sub_idx, 2, &self.stream)?;

                    if sub_m >= 32 {
                        self.run_layer_attn_prefill_tc(
                            il,
                            kv_slot_idx,
                            sub0,
                            0,
                            sub_m,
                            sub_pos,
                            active_comp_cache,
                            active_topk,
                            active_n_vis,
                            k_sel_layer,
                            kq_scale,
                        )?;
                    } else if self.opt_attn && sub_m <= 8 {
                        self.launch_attn_mqa(
                            il,
                            kv_slot_idx,
                            sub0,
                            0,
                            sub_m,
                            sub_pos,
                            active_comp_cache,
                            active_topk,
                            active_n_vis,
                            k_sel_layer,
                            self.use_trunk_q8_1,
                        )?;
                    } else {
                        self.run_layer_attn_f16_fallback(
                            il,
                            kv_slot_idx,
                            sub0,
                            0,
                            sub_m,
                            sub_pos,
                            active_comp_cache,
                            active_topk,
                            active_n_vis,
                            k_sel_layer,
                            kq_scale,
                        )?;
                    }
                    let raw_kv_rows = (sub_pos + sub_m).min(self.cfg.sliding_window) as u64;
                    let kv_read_bytes = raw_kv_rows
                        .saturating_mul((DSV41_HEAD_DIM * 2) as u64)
                        .saturating_add((k_sel_layer as u64).saturating_mul((DSV41_COMP_STRIDE * 2) as u64));
                    self.phase_telemetry.vram_bytes_moved = self
                        .phase_telemetry
                        .vram_bytes_moved
                        .saturating_add(kv_read_bytes);
                    let attn_us = t_attn.elapsed().as_micros() as u64;
                    if self.profile_phases {
                        self.stats.attn_us += attn_us;
                    }
                    self.phase_telemetry.kv_attn_us = self.phase_telemetry.kv_attn_us.saturating_add(attn_us);
                    if do_gpu_prof {
                        self.gpu_breakdown.as_ref().unwrap().ev_layers[il][4].record(&self.stream)?;
                    }
                    pf_prof.record_sub(sub_idx, 3, &self.stream)?;

                    let t_post = Instant::now();
                    self.run_or_capture_post_attn(nt, il, sub0, sub_m, defer_hc_ffn, use_dg, &mut cap)?;

                    self.ev_router_ready.record(&self.stream)?;
                    self.stream_d2h.wait_event(&self.ev_router_ready)?;
                    let ids_off = sub0 * self.cfg.n_expert_used;
                    let ids_n = sub_m * self.cfg.n_expert_used;
                    let cur_off = sub0 * d;
                    let cur_n = sub_m * d;
                    unsafe {
                        let id_sl = core::slice::from_raw_parts_mut((self.pin_ids.as_mut_ptr() as *mut u32).add(ids_off), ids_n);
                        let w_sl = core::slice::from_raw_parts_mut((self.pin_weights.as_mut_ptr() as *mut f32).add(ids_off), ids_n);
                        let c_sl = core::slice::from_raw_parts_mut((self.pin_cur.as_mut_ptr() as *mut f32).add(cur_off), cur_n);
                        self.dev_topk_ids.download_at_async(ids_off * 4, id_sl, &self.stream_d2h)?;
                        self.dev_topk_weights.download_at_async(ids_off * 4, w_sl, &self.stream_d2h)?;
                        self.cur_f32.download_at_async(cur_off * 4, c_sl, &self.stream_d2h)?;
                    }
                    self.phase_telemetry.pcie_bytes_moved = self
                        .phase_telemetry
                        .pcie_bytes_moved
                        .saturating_add((ids_n * 8 + cur_n * 4) as u64);
                    if do_gpu_prof {
                        self.gpu_breakdown.as_ref().unwrap().ev_layers[il][5].record(&self.stream)?;
                    }
                    pf_prof.record_sub(sub_idx, 4, &self.stream)?;

                    if !hoist_shexp {
                        self.run_or_capture_shexp(nt, il, sub0, sub_m, use_dg, &mut cap)?;
                    }
                    let post_us = t_post.elapsed().as_micros() as u64;
                    if self.profile_phases {
                        self.stats.trunk_us += post_us;
                    }
                    self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(post_us);
                    if do_gpu_prof {
                        self.gpu_breakdown.as_ref().unwrap().ev_layers[il][6].record(&self.stream)?;
                    }
                    pf_prof.record_sub(sub_idx, 5, &self.stream)?;

                    sub0 += sub_m;
                }

                if hoist_shexp {
                    let t_sh = Instant::now();
                    self.launch_layer_shexp_batched(il, nt)?;
                    let sh_us = t_sh.elapsed().as_micros() as u64;
                    if self.profile_phases {
                        self.stats.trunk_us += sh_us;
                    }
                    self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(sh_us);
                }
            }
            pf_prof.record_tail(0, &self.stream)?;

            let t_moe = Instant::now();
            self.ev_d2h_done.record(&self.stream_d2h)?;
            if il == 0 && async_engram {
                let te = Instant::now();
                for ei in 0..self.cfg.ple_layers.len() {
                    if self.cfg.ple_layers[ei] > 0 {
                        self.prefetch_engram_slot(ei, history, start_pos, nt)?;
                    }
                }
                let eng_us = te.elapsed().as_micros() as u64;
                if self.profile_phases {
                    self.stats.engram_us += eng_us;
                }
                self.phase_telemetry.engram_us = self.phase_telemetry.engram_us.saturating_add(eng_us);
            }
            if let Some((prev_il, eids_buf, eids_len)) = pending_promote.take() {
                self.record_and_promote_vcache(
                    prev_il,
                    &eids_buf[..eids_len],
                    true,
                    0.999,
                    1.25,
                )?;
            }
            let t_sync = Instant::now();
            self.ev_d2h_done.synchronize()?;
            let sync_us = t_sync.elapsed().as_micros() as u64;
            if self.profile_phases {
                self.stats.router_sync_us += sync_us;
            }
            self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(sync_us);

            let ids_len = nt * self.cfg.n_expert_used;
            let cur_len = nt * d;
            self.access_eids.clear();
            self.gpu_hits.clear();
            self.pcie_misses.clear();
            for ep in &mut self.exp_pairs {
                ep.clear();
            }
            {
                let ids_sl = unsafe { pin_slice::<u32>(&self.pin_ids, ids_len) };
                let wts_sl = unsafe { pin_slice::<f32>(&self.pin_weights, ids_len) };
                for t in 0..nt {
                    for k in 0..self.cfg.n_expert_used {
                        let idx = t * self.cfg.n_expert_used + k;
                        let eid = ids_sl[idx] as usize;
                        self.access_eids.push(eid);
                        self.exp_pairs[eid].push((t, wts_sl[idx]));
                    }
                }
            }

            self.sync_soa_repack_on_main_stream()?;
            let mut n_cpu = 0usize;
            let mut layer_vcache_hits = 0u64;
            let mut layer_vcache_misses = 0u64;
            for eid in 0..self.cfg.n_expert {
                if self.exp_pairs[eid].is_empty() {
                    continue;
                }
                let pair_cnt = self.exp_pairs[eid].len() as u64;
                if let Some(loc) = self.vcache.lookup(il, eid, &self.moe) {
                    self.gpu_hits.push((loc, eid));
                    layer_vcache_hits = layer_vcache_hits.saturating_add(pair_cnt);
                } else {
                    self.pcie_misses.push(eid);
                    layer_vcache_misses = layer_vcache_misses.saturating_add(pair_cnt);
                }
            }
            self.phase_telemetry.vcache_hits = self.phase_telemetry.vcache_hits.saturating_add(layer_vcache_hits);
            self.phase_telemetry.vcache_misses = self.phase_telemetry.vcache_misses.saturating_add(layer_vcache_misses);

            let allow_pcie_split = ((nt >= 16 && self.prefill_pcie_frac > 0.0)
                || (nt >= 2
                    && nt <= 8
                    && self.opt_mt
                    && self.decode_mt_pcie_frac > 0.0
                    && self.pcie_misses.len() >= 3))
                && !self.pcie_misses.is_empty();
            if allow_pcie_split {
                let exp_pairs = &self.exp_pairs;
                self.pcie_misses.sort_by(|&a, &b| exp_pairs[b].len().cmp(&exp_pairs[a].len()));
                let take_pcie = if nt >= 16 {
                    self.choose_prefill_pcie_take(4)
                } else {
                    let want_pcie =
                        (((self.pcie_misses.len() as f32) * self.decode_mt_pcie_frac).round()
                            as usize)
                            .min(8);
                    self.pcie_misses
                        .iter()
                        .take(want_pcie)
                        .take_while(|&&eid| !self.exp_pairs[eid].is_empty())
                        .count()
                };
                for &eid in &self.pcie_misses[take_pcie..] {
                    self.cpu_misses[n_cpu].0 = eid;
                    core::mem::swap(&mut self.cpu_misses[n_cpu].1, &mut self.exp_pairs[eid]);
                    n_cpu += 1;
                }
                self.pcie_misses.truncate(take_pcie);
            } else {
                for eid in self.pcie_misses.drain(..) {
                    self.cpu_misses[n_cpu].0 = eid;
                    core::mem::swap(&mut self.cpu_misses[n_cpu].1, &mut self.exp_pairs[eid]);
                    n_cpu += 1;
                }
            }

            if nt == 1 {
                self.run_moe_decode_m1(il, n_cpu, cur_len, defer_hc_ffn, use_dg, do_gpu_prof, &mut cap)?;
            } else if self.opt_mt
                && nt <= 8
                && self.moe.layers[il].gate_ty == self.moe.layers[il].up_ty
                && matches!(
                    self.moe.layers[il].gate_ty,
                    GgmlType::IQ1_M
                        | GgmlType::IQ2_XXS
                        | GgmlType::IQ2_XS
                        | GgmlType::IQ2_S
                        | GgmlType::IQ3_XXS
                )
                && matches!(
                    self.moe.layers[il].down_ty,
                    GgmlType::IQ1_M
                        | GgmlType::IQ2_XXS
                        | GgmlType::IQ2_XS
                        | GgmlType::IQ2_S
                        | GgmlType::IQ3_XXS
                )
            {
                self.run_moe_decode_mt_grouped(il, nt, n_cpu, cur_len, defer_hc_ffn, use_dg, &mut cap)?;
            } else {
                self.run_moe_batched_general(il, nt, n_cpu, cur_len, defer_hc_ffn, use_dg, &mut cap, &pf_prof)?;
            }

            if do_gpu_prof {
                self.gpu_breakdown.as_ref().unwrap().ev_layers[il][9].record(&self.stream)?;
            }
            pf_prof.record_tail(2, &self.stream)?;
            let can_merge_next = allow_merge_graphs
                && il + 1 < self.cfg.block_count
                && !(async_engram && self.cfg.engram_index(il + 1).is_some())
                && !(dspark_active && (37..=39).contains(&(il + 1)));
            let t_ffn = Instant::now();
            skip_next_pre_attn = self.run_or_capture_ffn_post(
                nt,
                il,
                can_merge_next,
                async_engram,
                use_dg,
                &mut cap,
            )?;
            self.phase_telemetry.gpu_trunk_us = self
                .phase_telemetry
                .gpu_trunk_us
                .saturating_add(t_ffn.elapsed().as_micros() as u64);
            if do_gpu_prof {
                self.gpu_breakdown.as_ref().unwrap().ev_layers[il][10].record(&self.stream)?;
            }
            pf_prof.finish_layer(n_subchunks, hoist_shexp, &self.stream)?;

            if let Some(ref mut counts) = self.profile_counts {
                let base = il * self.cfg.n_expert;
                for &eid in &self.access_eids {
                    if eid < self.cfg.n_expert {
                        counts[base + eid] = counts[base + eid].saturating_add(1);
                    }
                }
            }
            if nt <= 8 && self.access_eids.len() <= 48 {
                let mut ebuf = [0usize; 48];
                let elen = self.access_eids.len();
                ebuf[..elen].copy_from_slice(&self.access_eids);
                pending_promote = Some((il, ebuf, elen));
            } else {
                let eids = core::mem::take(&mut self.access_eids);
                let res = self.record_and_promote_vcache(il, &eids, nt <= 64, 0.999, 1.25);
                self.access_eids = eids;
                res?;
            }
            if self.profile_phases {
                self.stats.moe_us += t_moe.elapsed().as_micros() as u64;
            }

            if debug_stats && (il == 0 || il == 1 || il == 2 || il == 14 || il == 20 || il == 39) {
                self.stream.synchronize()?;
                let mut dbg = vec![0.0f32; hc * d];
                self.inp_buf.download_at_async(((nt - 1) * hc * d) * 4, &mut dbg, &self.stream)?;
                self.stream.synchronize()?;
                let l2: f64 = dbg.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
                let ids_sl = unsafe { pin_slice::<u32>(&self.pin_ids, ids_len) };
                eprintln!("[debug il={il:2}] top_ids={:?} inpL_l2={l2:.4} head={:?}", &ids_sl[(nt - 1) * 6..nt * 6], &dbg[..4]);
            }
        }

        pf_prof.report(nt, start_pos);

        self.kv_slot_mut(kv_slot_idx).seq_len += nt;
        self.stats.tokens += nt;
        self.stats.steps += 1;
        if self.profile_counts.is_some() && (self.stats.steps % 256 == 0) {
            let _ = self.flush_expert_profile();
        }
        self.phase_telemetry.steps = self.phase_telemetry.steps.saturating_add(1);
        if spec_mode || nt == 1 {
            self.phase_telemetry.decode_tokens = self.phase_telemetry.decode_tokens.saturating_add(nt as u64);
        } else {
            self.phase_telemetry.prefill_tokens = self.phase_telemetry.prefill_tokens.saturating_add(nt as u64);
        }

        self.commit_captured_graphs(nt, cap);

        if !return_logits {
            if let Some((prev_il, eids_buf, eids_len)) = pending_promote.take() {
                self.record_and_promote_vcache(
                    prev_il,
                    &eids_buf[..eids_len],
                    true,
                    0.999,
                    1.25,
                )?;
            }
            let t_tail = Instant::now();
            self.stream.synchronize()?;
            self.phase_telemetry.gpu_trunk_us = self
                .phase_telemetry
                .gpu_trunk_us
                .saturating_add(t_tail.elapsed().as_micros() as u64);
            if do_gpu_prof {
                if let Some(ref mut gb) = self.gpu_breakdown {
                    gb.accumulate(self.cfg.block_count, false)?;
                }
            }
            self.record_step_other_us(&prev_telem, t_step.elapsed().as_micros() as u64);
            return Ok(None);
        }

        let t_head = Instant::now();
        let is_head_capture = self.is_head_graph_capture(nt, use_dg, all_logits);
        let do_head_prof = do_gpu_prof && !is_head_capture;
        if do_head_prof {
            self.gpu_breakdown.as_ref().unwrap().ev_head_start.record(&self.stream)?;
        }
        self.run_or_capture_head(nt, all_logits, use_dg)?;

        let out_vocab = self.output_weight.n_out;
        let n_logit_rows = if all_logits { nt } else { 1 };
        let out_vec = {
            {
                let log_sl =
                    unsafe { pin_mut_slice::<f32>(&mut self.pin_logits, n_logit_rows * out_vocab) };
                self.dev_logits.download_at_async(0, log_sl, &self.stream)?;
            }
            if do_head_prof {
                self.gpu_breakdown.as_ref().unwrap().ev_head_end.record(&self.stream)?;
            }
            if let Some((prev_il, eids_buf, eids_len)) = pending_promote.take() {
                self.record_and_promote_vcache(
                    prev_il,
                    &eids_buf[..eids_len],
                    true,
                    0.999,
                    1.25,
                )?;
            }
            self.stream.synchronize()?;
            let log_sl =
                unsafe { pin_mut_slice::<f32>(&mut self.pin_logits, n_logit_rows * out_vocab) };
            log_sl.to_vec()
        };
        if do_head_prof {
            if let Some(ref mut gb) = self.gpu_breakdown {
                gb.accumulate(self.cfg.block_count, true)?;
            }
        }
        let head_us = t_head.elapsed().as_micros() as u64;
        if self.profile_phases {
            self.stats.trunk_us += head_us;
        }
        self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(head_us);
        self.phase_telemetry.vram_bytes_moved = self
            .phase_telemetry
            .vram_bytes_moved
            .saturating_add(self.output_head_vram_bytes);
        self.phase_telemetry.pcie_bytes_moved = self
            .phase_telemetry
            .pcie_bytes_moved
            .saturating_add((n_logit_rows * out_vocab * 4) as u64);
        self.record_step_other_us(&prev_telem, t_step.elapsed().as_micros() as u64);
        Ok(Some(out_vec))
    }

    fn prefetch_engram_histories_slot(
        &mut self,
        ei: usize,
        tok_histories: &[&[i32]],
    ) -> Result<(), String> {
        let nt = tok_histories.len();
        let n_cols = self.cfg.ple_n_heads;
        let h_dim = self.cfg.ple_head_dim;
        self.ev_engram_ready[ei].synchronize()?;
        engram_hash_histories(
            &self.cfg,
            ei,
            tok_histories,
            &mut self.host_engram_ids[..nt * n_cols],
        );
        // SAFETY: pin_engram_rows[ei] holds ATTN_SUBCHUNK * n_cols * h_dim f32 values and nt <= ATTN_SUBCHUNK.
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

    pub fn forward_batch_slots(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        slot_ids: &[usize],
        tok_histories: &[&[i32]],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        let nt = tokens.len();
        if nt == 0 {
            return Ok(Vec::new());
        }
        if nt > self.max_chunk {
            return Err(format!(
                "forward_batch_slots: nt ({nt}) exceeds max_chunk ({})",
                self.max_chunk
            ));
        }
        if positions.len() != nt || slot_ids.len() != nt || tok_histories.len() != nt {
            return Err("forward_batch_slots: mismatched input slice lengths".to_string());
        }
        if logit_rows.len() > DSV41_MAX_SPEC_M {
            return Err(format!(
                "forward_batch_slots: logit_rows ({}) exceeds max ({DSV41_MAX_SPEC_M})",
                logit_rows.len()
            ));
        }
        for &r in logit_rows {
            if r >= nt {
                return Err(format!("forward_batch_slots: logit_row {r} >= nt {nt}"));
            }
        }
        for &tid in tokens {
            if tid < 0 || (tid as usize) >= self.vocab_size {
                return Err(format!(
                    "forward_batch_slots: token_id {tid} out of range 0..{}",
                    self.vocab_size
                ));
            }
        }

        let n_slots = self.max_slots();
        let mut expected_pos = [0usize; DSV41_MAX_SPEC_M];
        for s in 0..n_slots {
            expected_pos[s] = self.kv_slot(s).seq_len;
        }

        #[derive(Clone, Copy)]
        struct SlotSubRun {
            tok_off: usize,
            local_off: usize,
            len: usize,
            slot: usize,
            pos0: usize,
        }

        let n_subchunks = (nt + ATTN_SUBCHUNK - 1) / ATTN_SUBCHUNK;
        let mut sub_runs: Vec<Vec<SlotSubRun>> = Vec::with_capacity(n_subchunks);
        let mut total_runs = 0usize;
        let mut slot_added = [0usize; DSV41_MAX_SPEC_M];
        let mut decode_tok_cnt = 0u64;
        let mut prefill_tok_cnt = 0u64;

        let mut sub0 = 0usize;
        while sub0 < nt {
            let sub_m = (nt - sub0).min(ATTN_SUBCHUNK);
            let mut runs_in_sub: Vec<SlotSubRun> = Vec::new();
            let mut k = 0usize;
            while k < sub_m {
                let g0 = sub0 + k;
                let s = slot_ids[g0];
                if s >= n_slots {
                    return Err(format!("forward_batch_slots: slot {s} out of range 0..{n_slots}"));
                }
                let p0 = positions[g0];
                if p0 < 0 {
                    return Err(format!("forward_batch_slots: negative position {p0}"));
                }
                let p0u = p0 as usize;
                if p0u != expected_pos[s] {
                    return Err(format!(
                        "forward_batch_slots: slot {s} position mismatch: expected {}, got {p0u}",
                        expected_pos[s]
                    ));
                }
                let mut len = 1usize;
                while k + len < sub_m
                    && slot_ids[g0 + len] == s
                    && positions[g0 + len] == p0 + len as i32
                {
                    len += 1;
                }
                if p0u + len > self.max_ctx {
                    return Err(format!(
                        "forward_batch_slots: slot {s} ctx overflow {} + {} > {}",
                        p0u, len, self.max_ctx
                    ));
                }
                expected_pos[s] += len;
                slot_added[s] += len;
                if len == 1 {
                    decode_tok_cnt += 1;
                } else {
                    prefill_tok_cnt += len as u64;
                }
                runs_in_sub.push(SlotSubRun {
                    tok_off: g0,
                    local_off: k,
                    len,
                    slot: s,
                    pos0: p0u,
                });
                total_runs += 1;
                k += len;
            }
            sub_runs.push(runs_in_sub);
            sub0 += sub_m;
        }

        let t_step = Instant::now();
        let prev_telem = self.phase_telemetry;
        self.poll_vcache_and_repack()?;

        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let ff_exp = self.cfg.n_ff_exp;
        let defer_hc_ffn = self.opt_r2_hc && nt <= 8 && hc == 4 && d == 5120;
        let mut cap = GraphCaptureState::new(false, self.cfg.block_count, defer_hc_ffn);

        {
            let tok_raw = self
                .model
                .tensor_bytes("token_embd.weight")
                .ok_or("missing token_embd.weight")?;
            let tok_rb = GgmlType::Q5_K.nbytes(d).map_err(|e| e.to_string())?;
            // SAFETY: pin_emb holds max_chunk * d f32 elements and nt <= max_chunk.
            let emb_sl = unsafe { pin_mut_slice::<f32>(&mut self.pin_emb, nt * d) };
            for (i, &tid) in tokens.iter().enumerate() {
                let row = &tok_raw[(tid as usize) * tok_rb..((tid as usize) + 1) * tok_rb];
                dequantize_row_q5_k(row, &mut emb_sl[i * d..(i + 1) * d]);
            }
            let t_emb_h2d = Instant::now();
            self.cur_f32.upload_at_async(0, emb_sl, &self.stream)?;
            self.phase_telemetry.pcie_dma_us = self
                .phase_telemetry
                .pcie_dma_us
                .saturating_add(t_emb_h2d.elapsed().as_micros() as u64);
            self.phase_telemetry.pcie_bytes_moved = self
                .phase_telemetry
                .pcie_bytes_moved
                .saturating_add((nt * d * 4) as u64);
        }

        {
            // SAFETY: pin_pos / pin_n_vis_* hold max_chunk i32 elements and nt <= max_chunk.
            let pos_sl = unsafe { pin_mut_slice::<i32>(&mut self.pin_pos, nt) };
            let r2_sl = unsafe { pin_mut_slice::<i32>(&mut self.pin_n_vis_r2, nt) };
            let r1_sl = unsafe { pin_mut_slice::<i32>(&mut self.pin_n_vis_r1, nt) };
            for i in 0..nt {
                let p = positions[i];
                pos_sl[i] = p;
                r2_sl[i] = (p + 1) / 2;
                r1_sl[i] = p + 1;
            }
            self.dev_pos.upload_at_async(0, pos_sl, &self.stream)?;
            self.dev_n_vis_r2.upload_at_async(0, r2_sl, &self.stream)?;
            self.dev_n_vis_r1.upload_at_async(0, r1_sl, &self.stream)?;
        }

        {
            let mut x = self.cur_f32.as_device_ptr();
            let mut out = self.inp_buf.as_device_ptr();
            let mut nt_i = nt as i32;
            let mut hc_i = hc as i32;
            let mut d_i = d as i32;
            // SAFETY: cur_f32 and inp_buf device buffers cover nt tokens of hc * d floats.
            unsafe {
                self.kernels.hc_init.launch(
                    (div_ceil(nt * hc * d, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut x as *mut _ as *mut c_void,
                        &mut out as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut hc_i as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }

        let async_engram = self.opt_engram && nt <= ATTN_SUBCHUNK && !self.cfg.ple_layers.is_empty();
        if async_engram {
            let te = Instant::now();
            for ei in 0..self.cfg.ple_layers.len() {
                if self.cfg.ple_layers[ei] == 0 {
                    self.prefetch_engram_histories_slot(ei, tok_histories)?;
                }
            }
            let eng_us = te.elapsed().as_micros() as u64;
            if self.profile_phases {
                self.stats.engram_us += eng_us;
            }
            self.phase_telemetry.engram_us = self.phase_telemetry.engram_us.saturating_add(eng_us);
        }

        let n_nope = DSV41_HEAD_DIM - self.cfg.n_rot;
        let kq_scale = 1.0f32 / (DSV41_HEAD_DIM as f32).sqrt();
        let mut cand_run_max = vec![0usize; total_runs];
        let pf_prof = PrefillProfileState::new(&self.ctx, false, n_subchunks)?;
        let hoist_shexp = nt > ATTN_SUBCHUNK && align256(ff_exp * d * 2) * 3 <= FP16_STAGE_BYTES;

        let trunk_step_bytes = self
            .trunk_non_shexp_vram_bytes
            .saturating_mul(n_subchunks as u64)
            .saturating_add(if hoist_shexp {
                self.trunk_shexp_vram_bytes
            } else {
                self.trunk_shexp_vram_bytes.saturating_mul(n_subchunks as u64)
            });
        self.phase_telemetry.vram_bytes_moved = self
            .phase_telemetry
            .vram_bytes_moved
            .saturating_add(trunk_step_bytes);

        let mut pending_promote: Option<(usize, [usize; 48], usize)> = None;

        for il in 0..self.cfg.block_count {
            let ratio = self.cfg.compress_ratios[il] as usize;
            let mut global_run_idx = 0usize;
            let mut sub0 = 0usize;
            for runs_in_sub in &sub_runs {
                let sub_m = (nt - sub0).min(ATTN_SUBCHUNK);

                if async_engram {
                    if let Some(ei) = self.cfg.engram_index(il) {
                        self.stream.wait_event(&self.ev_engram_ready[ei])?;
                    }
                } else if let Some(ei) = self.cfg.engram_index(il) {
                    if self.layers[il].engram_kv.is_some() && self.layers[il].engram_gate.is_some() {
                        let te = Instant::now();
                        let n_cols = self.cfg.ple_n_heads;
                        let h_dim = self.cfg.ple_head_dim;
                        engram_hash_histories(
                            &self.cfg,
                            ei,
                            &tok_histories[sub0..sub0 + sub_m],
                            &mut self.host_engram_ids[..sub_m * n_cols],
                        );
                        {
                            // SAFETY: sub_m <= ATTN_SUBCHUNK fits in pin_engram_rows[ei].
                            let eng_out = unsafe {
                                pin_mut_slice::<f32>(&mut self.pin_engram_rows[ei], sub_m * n_cols * h_dim)
                            };
                            if let Some(engram_tbl) = self.model.tensor_bytes("per_layer_token_embd.weight") {
                                gather_engram_rows_f32(engram_tbl, h_dim, &self.host_engram_ids[..sub_m * n_cols], eng_out);
                            } else if let Some((file, base_off, _)) = self.model.tensor_file_loc("per_layer_token_embd.weight") {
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
                        }
                        self.launch_engram_gpu(il, ei, sub0, sub_m)?;
                        let eng_us = te.elapsed().as_micros() as u64;
                        if self.profile_phases {
                            self.stats.engram_us += eng_us;
                        }
                        self.phase_telemetry.engram_us = self.phase_telemetry.engram_us.saturating_add(eng_us);
                    }
                }

                let t_tr = Instant::now();
                self.launch_layer_pre_attn_proj(il, sub0, sub_m, async_engram)?;
                let tr_us = t_tr.elapsed().as_micros() as u64;
                if self.profile_phases {
                    self.stats.trunk_us += tr_us;
                }
                self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(tr_us);

                let t_attn = Instant::now();
                let cur_q8_ready = self.use_trunk_q8_1 && sub_m <= 8;
                let fused_rope_q8 = self.opt_attn && self.use_trunk_q8_1 && sub_m <= 8;
                for run in runs_in_sub {
                    self.launch_layer_rope_kv_write_slot(il, run.slot, run.tok_off, run.local_off, run.len)?;
                    let (active_comp_cache, active_topk, active_n_vis, k_sel_layer) = self
                        .run_layer_comp_and_indexer(
                            il,
                            run.slot,
                            run.tok_off,
                            run.local_off,
                            run.len,
                            run.pos0,
                            global_run_idx,
                            ratio,
                            n_nope,
                            false,
                            &mut cand_run_max,
                            cur_q8_ready,
                        )?;
                    if run.len >= 32 {
                        self.run_layer_attn_prefill_tc(
                            il,
                            run.slot,
                            run.tok_off,
                            run.local_off,
                            run.len,
                            run.pos0,
                            active_comp_cache,
                            active_topk,
                            active_n_vis,
                            k_sel_layer,
                            kq_scale,
                        )?;
                    } else if self.opt_attn && run.len <= 8 {
                        self.launch_attn_mqa(
                            il,
                            run.slot,
                            run.tok_off,
                            run.local_off,
                            run.len,
                            run.pos0,
                            active_comp_cache,
                            active_topk,
                            active_n_vis,
                            k_sel_layer,
                            fused_rope_q8,
                        )?;
                    } else {
                        self.run_layer_attn_f16_fallback(
                            il,
                            run.slot,
                            run.tok_off,
                            run.local_off,
                            run.len,
                            run.pos0,
                            active_comp_cache,
                            active_topk,
                            active_n_vis,
                            k_sel_layer,
                            kq_scale,
                        )?;
                    }
                    let raw_kv_rows = (run.pos0 + run.len).min(self.cfg.sliding_window) as u64;
                    let kv_read_bytes = raw_kv_rows
                        .saturating_mul((DSV41_HEAD_DIM * 2) as u64)
                        .saturating_add((k_sel_layer as u64).saturating_mul((DSV41_COMP_STRIDE * 2) as u64));
                    self.phase_telemetry.vram_bytes_moved = self
                        .phase_telemetry
                        .vram_bytes_moved
                        .saturating_add(kv_read_bytes);
                    global_run_idx += 1;
                }
                let attn_us = t_attn.elapsed().as_micros() as u64;
                if self.profile_phases {
                    self.stats.attn_us += attn_us;
                }
                self.phase_telemetry.kv_attn_us = self.phase_telemetry.kv_attn_us.saturating_add(attn_us);

                let t_post = Instant::now();
                self.launch_layer_post_attn(il, sub0, sub_m, defer_hc_ffn)?;
                self.ev_router_ready.record(&self.stream)?;
                self.stream_d2h.wait_event(&self.ev_router_ready)?;
                let ids_off = sub0 * self.cfg.n_expert_used;
                let ids_n = sub_m * self.cfg.n_expert_used;
                let cur_off = sub0 * d;
                let cur_n = sub_m * d;
                // SAFETY: pinned D2H buffers are sized for max_chunk tokens and slices are disjoint per subchunk.
                unsafe {
                    let id_sl = core::slice::from_raw_parts_mut((self.pin_ids.as_mut_ptr() as *mut u32).add(ids_off), ids_n);
                    let w_sl = core::slice::from_raw_parts_mut((self.pin_weights.as_mut_ptr() as *mut f32).add(ids_off), ids_n);
                    let c_sl = core::slice::from_raw_parts_mut((self.pin_cur.as_mut_ptr() as *mut f32).add(cur_off), cur_n);
                    self.dev_topk_ids.download_at_async(ids_off * 4, id_sl, &self.stream_d2h)?;
                    self.dev_topk_weights.download_at_async(ids_off * 4, w_sl, &self.stream_d2h)?;
                    self.cur_f32.download_at_async(cur_off * 4, c_sl, &self.stream_d2h)?;
                }
                self.phase_telemetry.pcie_bytes_moved = self
                    .phase_telemetry
                    .pcie_bytes_moved
                    .saturating_add((ids_n * 8 + cur_n * 4) as u64);

                if !hoist_shexp {
                    self.launch_layer_shexp(il, sub0, sub_m)?;
                }
                let post_us = t_post.elapsed().as_micros() as u64;
                if self.profile_phases {
                    self.stats.trunk_us += post_us;
                }
                self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(post_us);
                sub0 += sub_m;
            }

            if hoist_shexp {
                let t_sh = Instant::now();
                self.launch_layer_shexp_batched(il, nt)?;
                let sh_us = t_sh.elapsed().as_micros() as u64;
                if self.profile_phases {
                    self.stats.trunk_us += sh_us;
                }
                self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(sh_us);
            }

            let t_moe = Instant::now();
            self.ev_d2h_done.record(&self.stream_d2h)?;
            if il == 0 && async_engram {
                let te = Instant::now();
                for ei in 0..self.cfg.ple_layers.len() {
                    if self.cfg.ple_layers[ei] > 0 {
                        self.prefetch_engram_histories_slot(ei, tok_histories)?;
                    }
                }
                let eng_us = te.elapsed().as_micros() as u64;
                if self.profile_phases {
                    self.stats.engram_us += eng_us;
                }
                self.phase_telemetry.engram_us = self.phase_telemetry.engram_us.saturating_add(eng_us);
            }
            if let Some((prev_il, eids_buf, eids_len)) = pending_promote.take() {
                self.record_and_promote_vcache(
                    prev_il,
                    &eids_buf[..eids_len],
                    true,
                    0.999,
                    1.25,
                )?;
            }
            let t_sync = Instant::now();
            self.ev_d2h_done.synchronize()?;
            let sync_us = t_sync.elapsed().as_micros() as u64;
            if self.profile_phases {
                self.stats.router_sync_us += sync_us;
            }
            self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(sync_us);

            let ids_len = nt * self.cfg.n_expert_used;
            let cur_len = nt * d;
            self.access_eids.clear();
            self.gpu_hits.clear();
            self.pcie_misses.clear();
            for ep in &mut self.exp_pairs {
                ep.clear();
            }
            {
                // SAFETY: ev_d2h_done.synchronize() completed DMA into pin_ids and pin_weights.
                let ids_sl = unsafe { pin_slice::<u32>(&self.pin_ids, ids_len) };
                let wts_sl = unsafe { pin_slice::<f32>(&self.pin_weights, ids_len) };
                for t in 0..nt {
                    for k in 0..self.cfg.n_expert_used {
                        let idx = t * self.cfg.n_expert_used + k;
                        let eid = ids_sl[idx] as usize;
                        self.access_eids.push(eid);
                        self.exp_pairs[eid].push((t, wts_sl[idx]));
                    }
                }
            }

            self.sync_soa_repack_on_main_stream()?;
            let mut n_cpu = 0usize;
            let mut layer_vcache_hits = 0u64;
            let mut layer_vcache_misses = 0u64;
            for eid in 0..self.cfg.n_expert {
                if self.exp_pairs[eid].is_empty() {
                    continue;
                }
                let pair_cnt = self.exp_pairs[eid].len() as u64;
                if let Some(loc) = self.vcache.lookup(il, eid, &self.moe) {
                    self.gpu_hits.push((loc, eid));
                    layer_vcache_hits = layer_vcache_hits.saturating_add(pair_cnt);
                } else {
                    self.pcie_misses.push(eid);
                    layer_vcache_misses = layer_vcache_misses.saturating_add(pair_cnt);
                }
            }
            self.phase_telemetry.vcache_hits = self.phase_telemetry.vcache_hits.saturating_add(layer_vcache_hits);
            self.phase_telemetry.vcache_misses = self.phase_telemetry.vcache_misses.saturating_add(layer_vcache_misses);

            let allow_pcie_split = ((nt >= 16 && self.prefill_pcie_frac > 0.0)
                || (nt >= 2
                    && nt <= 8
                    && self.opt_mt
                    && self.decode_mt_pcie_frac > 0.0
                    && self.pcie_misses.len() >= 3))
                && !self.pcie_misses.is_empty();
            if allow_pcie_split {
                let exp_pairs = &self.exp_pairs;
                self.pcie_misses.sort_by(|&a, &b| exp_pairs[b].len().cmp(&exp_pairs[a].len()));
                let take_pcie = if nt >= 16 {
                    self.choose_prefill_pcie_take(4)
                } else {
                    let want_pcie =
                        (((self.pcie_misses.len() as f32) * self.decode_mt_pcie_frac).round()
                            as usize)
                            .min(8);
                    self.pcie_misses
                        .iter()
                        .take(want_pcie)
                        .take_while(|&&eid| !self.exp_pairs[eid].is_empty())
                        .count()
                };
                for &eid in &self.pcie_misses[take_pcie..] {
                    self.cpu_misses[n_cpu].0 = eid;
                    core::mem::swap(&mut self.cpu_misses[n_cpu].1, &mut self.exp_pairs[eid]);
                    n_cpu += 1;
                }
                self.pcie_misses.truncate(take_pcie);
            } else {
                for eid in self.pcie_misses.drain(..) {
                    self.cpu_misses[n_cpu].0 = eid;
                    core::mem::swap(&mut self.cpu_misses[n_cpu].1, &mut self.exp_pairs[eid]);
                    n_cpu += 1;
                }
            }

            if nt == 1 {
                self.run_moe_decode_m1(il, n_cpu, cur_len, defer_hc_ffn, false, false, &mut cap)?;
            } else if self.opt_mt
                && nt <= 8
                && self.moe.layers[il].gate_ty == self.moe.layers[il].up_ty
                && matches!(
                    self.moe.layers[il].gate_ty,
                    GgmlType::IQ1_M
                        | GgmlType::IQ2_XXS
                        | GgmlType::IQ2_XS
                        | GgmlType::IQ2_S
                        | GgmlType::IQ3_XXS
                )
                && matches!(
                    self.moe.layers[il].down_ty,
                    GgmlType::IQ1_M
                        | GgmlType::IQ2_XXS
                        | GgmlType::IQ2_XS
                        | GgmlType::IQ2_S
                        | GgmlType::IQ3_XXS
                )
            {
                self.run_moe_decode_mt_grouped(il, nt, n_cpu, cur_len, defer_hc_ffn, false, &mut cap)?;
            } else {
                self.run_moe_batched_general(il, nt, n_cpu, cur_len, defer_hc_ffn, false, &mut cap, &pf_prof)?;
            }

            let t_ffn = Instant::now();
            let mut f0 = 0usize;
            while f0 < nt {
                let fm = (nt - f0).min(ATTN_SUBCHUNK);
                self.launch_layer_ffn_post(f0, fm)?;
                f0 += fm;
            }
            self.phase_telemetry.gpu_trunk_us = self
                .phase_telemetry
                .gpu_trunk_us
                .saturating_add(t_ffn.elapsed().as_micros() as u64);

            if let Some(ref mut counts) = self.profile_counts {
                let base = il * self.cfg.n_expert;
                for &eid in &self.access_eids {
                    if eid < self.cfg.n_expert {
                        counts[base + eid] = counts[base + eid].saturating_add(1);
                    }
                }
            }
            if nt <= 8 && self.access_eids.len() <= 48 {
                let mut ebuf = [0usize; 48];
                let elen = self.access_eids.len();
                ebuf[..elen].copy_from_slice(&self.access_eids);
                pending_promote = Some((il, ebuf, elen));
            } else {
                let eids = core::mem::take(&mut self.access_eids);
                let res = self.record_and_promote_vcache(il, &eids, nt <= 64, 0.999, 1.25);
                self.access_eids = eids;
                res?;
            }
            if self.profile_phases {
                self.stats.moe_us += t_moe.elapsed().as_micros() as u64;
            }
        }

        for s in 0..n_slots {
            if slot_added[s] > 0 {
                self.kv_slot_mut(s).seq_len += slot_added[s];
            }
        }
        self.stats.tokens += nt;
        self.stats.steps += 1;
        self.phase_telemetry.steps = self.phase_telemetry.steps.saturating_add(1);
        self.phase_telemetry.decode_tokens = self.phase_telemetry.decode_tokens.saturating_add(decode_tok_cnt);
        self.phase_telemetry.prefill_tokens = self.phase_telemetry.prefill_tokens.saturating_add(prefill_tok_cnt);

        if logit_rows.is_empty() {
            if let Some((prev_il, eids_buf, eids_len)) = pending_promote.take() {
                self.record_and_promote_vcache(
                    prev_il,
                    &eids_buf[..eids_len],
                    true,
                    0.999,
                    1.25,
                )?;
            }
            let t_tail = Instant::now();
            self.stream.synchronize()?;
            self.phase_telemetry.gpu_trunk_us = self
                .phase_telemetry
                .gpu_trunk_us
                .saturating_add(t_tail.elapsed().as_micros() as u64);
            self.record_step_other_us(&prev_telem, t_step.elapsed().as_micros() as u64);
            return Ok(Vec::new());
        }

        let t_head = Instant::now();
        let out_vocab = self.output_weight.n_out;
        let n_logit_rows = logit_rows.len();
        let all_contiguous = n_logit_rows == nt && logit_rows.iter().enumerate().all(|(i, &r)| r == i);
        if all_contiguous {
            self.launch_head(nt, true)?;
        } else if logit_rows.windows(2).all(|w| w[0] < w[1]) {
            let inp_row_bytes = hc * d * 4;
            let pre_row_bytes = hc * 4;
            let inp_base = self.inp_buf.as_device_ptr();
            let pre_base = self.pre_prev.as_device_ptr();
            for (out_i, &r) in logit_rows.iter().enumerate() {
                if r != out_i {
                    self.inp_buf.copy_from_dev_async(
                        out_i * inp_row_bytes,
                        inp_base + (r * inp_row_bytes) as u64,
                        inp_row_bytes,
                        &self.stream,
                    )?;
                    self.pre_prev.copy_from_dev_async(
                        out_i * pre_row_bytes,
                        pre_base + (r * pre_row_bytes) as u64,
                        pre_row_bytes,
                        &self.stream,
                    )?;
                }
            }
            self.launch_head(n_logit_rows, true)?;
        } else {
            for (out_i, &r) in logit_rows.iter().enumerate() {
                let inp_p = self.inp_buf.as_device_ptr() + (r * hc * d * 4) as u64;
                let pre_p = self.pre_prev.as_device_ptr() + (r * hc * 4) as u64;
                let dst_p = self.dev_logits.as_device_ptr() + (out_i * out_vocab * 4) as u64;
                self.hc_pre(inp_p, pre_p, self.cur_f32.as_device_ptr(), 1)?;
                self.rms_norm(
                    self.cur_f32.as_device_ptr(),
                    self.weight_bufs[self.output_norm.buf_idx].as_device_ptr(),
                    self.cur_f32.as_device_ptr(),
                    1,
                    d,
                )?;
                self.matmul(self.output_weight, self.cur_f32.as_device_ptr(), dst_p, 1, false)?;
            }
        }

        let out_vec = {
            {
                // SAFETY: pin_logits holds DSV41_MAX_SPEC_M * out_vocab f32 elements and n_logit_rows <= DSV41_MAX_SPEC_M.
                let log_sl = unsafe { pin_mut_slice::<f32>(&mut self.pin_logits, n_logit_rows * out_vocab) };
                self.dev_logits.download_at_async(0, log_sl, &self.stream)?;
            }
            if let Some((prev_il, eids_buf, eids_len)) = pending_promote.take() {
                self.record_and_promote_vcache(
                    prev_il,
                    &eids_buf[..eids_len],
                    true,
                    0.999,
                    1.25,
                )?;
            }
            self.stream.synchronize()?;
            // SAFETY: stream.synchronize() completed DMA into pin_logits.
            let log_sl = unsafe { pin_mut_slice::<f32>(&mut self.pin_logits, n_logit_rows * out_vocab) };
            log_sl.to_vec()
        };
        let head_us = t_head.elapsed().as_micros() as u64;
        if self.profile_phases {
            self.stats.trunk_us += head_us;
        }
        self.phase_telemetry.gpu_trunk_us = self.phase_telemetry.gpu_trunk_us.saturating_add(head_us);
        self.phase_telemetry.vram_bytes_moved = self
            .phase_telemetry
            .vram_bytes_moved
            .saturating_add(self.output_head_vram_bytes);
        self.phase_telemetry.pcie_bytes_moved = self
            .phase_telemetry
            .pcie_bytes_moved
            .saturating_add((n_logit_rows * out_vocab * 4) as u64);
        self.record_step_other_us(&prev_telem, t_step.elapsed().as_micros() as u64);
        Ok(out_vec)
    }
}

pub fn choose_prefill_pcie_take(
    frac: f32,
    gpu_hit_lens: &[usize],
    pcie_miss_lens: &[usize],
    min_toks_pcie: usize,
) -> usize {
    const C_VRAM: f32 = 0.16;
    const C_PCIE: f32 = 0.72;
    const C_GPU_TOK: f32 = 0.0012;
    const C_CPU: f32 = 0.33;
    const C_CPU_TOK: f32 = 0.0465;

    if !frac.is_finite() || frac <= 0.0 || pcie_miss_lens.is_empty() {
        return 0;
    }
    if frac >= 0.9999 {
        return pcie_miss_lens
            .iter()
            .take_while(|&&m| m >= min_toks_pcie)
            .count();
    }
    let scale = (1.5 * frac) / (1.0 - frac);
    let mut gpu_load = 0.0f32;
    for &m in gpu_hit_lens {
        gpu_load += C_VRAM + C_GPU_TOK * (m as f32);
    }
    let mut cpu_load = 0.0f32;
    for &m in pcie_miss_lens {
        cpu_load += C_CPU + C_CPU_TOK * (m as f32);
    }
    let mut take_pcie = 0usize;
    for &m in pcie_miss_lens {
        if m < min_toks_pcie {
            break;
        }
        let mf = m as f32;
        let dg = C_PCIE + C_GPU_TOK * mf;
        let dc = C_CPU + C_CPU_TOK * mf;
        let cur_max = gpu_load.max(scale * cpu_load);
        let nxt_cpu = (cpu_load - dc).max(0.0);
        let nxt_max = (gpu_load + dg).max(scale * nxt_cpu);
        if nxt_max < cur_max {
            gpu_load += dg;
            cpu_load = nxt_cpu;
            take_pcie += 1;
        } else {
            break;
        }
    }
    take_pcie
}
