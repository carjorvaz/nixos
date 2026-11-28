//! Cascade Lake AVX-512 BW+VNNI (`_mm512_dpbusd_epi32`, **zero VBMI**) `IQ1_M` / `IQ2_XXS` /
//! `IQ2_XS` single-token (`M=1`) and multi-token (`M=2..8`) kernels plus 12-core worker pool.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::{self, JoinHandle};

use ti_format::gguf::GgmlType;

use crate::quants::{
    dot_iq1_m_q8_k_scalar, dot_iq2_xs_q8_k_scalar, dot_iq2_xxs_q8_k_scalar, BlockQ8K, IQ1M_DELTA,
    QK_K,
};
use crate::tables::{IQ1S_GRID, IQ2XS_GRID, IQ2XXS_GRID, KSIGNS_IQ2XS};

/// Compile-time **16 KiB** pre-scaled grid (`8 × u8` of `(grid[j] + 1) * 8`), allowing direct
/// `vmovq (mem), %xmm` loads into ZMM without scalar `pdep` or GPR-to-XMM transfers.
const IQ1S_GRID_8X8: [u64; 2048] = {
    let mut t = [0u64; 2048];
    let mut i = 0usize;
    while i < 2048 {
        let b = IQ1S_GRID[i].to_le_bytes();
        let mut out = [0u8; 8];
        let mut j = 0usize;
        while j < 8 {
            out[j] = (((b[j] as i8) + 1) as u8) * 8;
            j += 1;
        }
        t[i] = u64::from_le_bytes(out);
        i += 1;
    }
    t
};

#[inline]
pub fn has_cascadelake_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("avx512vnni")
            && std::is_x86_feature_detected!("f16c")
            && std::is_x86_feature_detected!("bmi2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
pub fn active_isa_label() -> &'static str {
    if has_cascadelake_vnni() {
        "avx512bw+vnni (0 VBMI)"
    } else {
        "scalar-portable"
    }
}

/// Dispatch `M` token dot products against one quantized weight row (`IQ1_M`, `IQ2_XXS`, `IQ2_XS`).
/// `y_blocks` contains `M` slices each of length `nb = cols / 256`.
#[inline]
pub fn dot_row_mt(
    ty: GgmlType,
    raw_row: &[u8],
    y_rows: &[&[BlockQ8K]],
    out: &mut [f32],
) {
    debug_assert_eq!(y_rows.len(), out.len());
    #[cfg(target_arch = "x86_64")]
    if has_cascadelake_vnni() {
        unsafe {
            match (ty, y_rows.len()) {
                (GgmlType::IQ2_XXS, 1) => {
                    out[0] = avx512::dot_iq2_xxs_m1(raw_row, y_rows[0]);
                    return;
                }
                (GgmlType::IQ2_XXS, _) => {
                    avx512::dot_iq2_xxs_mt(raw_row, y_rows, out);
                    return;
                }
                (GgmlType::IQ2_XS, 1) => {
                    out[0] = avx512::dot_iq2_xs_m1(raw_row, y_rows[0]);
                    return;
                }
                (GgmlType::IQ2_XS, _) => {
                    avx512::dot_iq2_xs_mt(raw_row, y_rows, out);
                    return;
                }
                (GgmlType::IQ1_M, 1) => {
                    out[0] = avx512::dot_iq1_m_m1(raw_row, y_rows[0]);
                    return;
                }
                (GgmlType::IQ1_M, _) => {
                    avx512::dot_iq1_m_mt(raw_row, y_rows, out);
                    return;
                }
                _ => {}
            }
        }
    }

    for (m, &y) in y_rows.iter().enumerate() {
        out[m] = match ty {
            GgmlType::IQ2_XXS => dot_iq2_xxs_q8_k_scalar(raw_row, y),
            GgmlType::IQ2_XS => dot_iq2_xs_q8_k_scalar(raw_row, y),
            GgmlType::IQ1_M => dot_iq1_m_q8_k_scalar(raw_row, y),
            _ => panic!("unsupported routed expert quant type {ty:?}"),
        };
    }
}

/// Evaluate a slice of rows `row_start..row_end` for `M` tokens (`1..=8`) writing column-major
/// into `out_ptr[m * out_stride + row]` across disjoint row slices without aliasing `&mut`.
///
/// # Safety
/// Caller must ensure `out_ptr` is valid for writes at `[m * out_stride + r]` for all `m in 0..y_rows.len()`,
/// `r in row_start..row_end`, and no two concurrent threads write to the same `(m, r)`.
pub unsafe fn matmul_rows_mt_ptr(
    ty: GgmlType,
    mat_bytes: &[u8],
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    y_rows: &[&[BlockQ8K]],
    out_ptr: *mut f32,
    out_stride: usize,
) {
    let m = y_rows.len();
    assert!(m >= 1 && m <= 8);
    #[cfg(target_arch = "x86_64")]
    if has_cascadelake_vnni() {
        match ty {
            GgmlType::IQ1_M if m == 1 => {
                avx512::matmul_iq1_m_m1_2rows(mat_bytes, row_bytes, row_start, row_end, y_rows[0], out_ptr);
                return;
            }
            GgmlType::IQ1_M => {
                avx512::matmul_iq1_m_mt(mat_bytes, row_bytes, row_start, row_end, y_rows, out_ptr, out_stride);
                return;
            }
            GgmlType::IQ2_XXS if m == 1 => {
                avx512::matmul_iq2_xxs_m1_2rows(mat_bytes, row_bytes, row_start, row_end, y_rows[0], out_ptr);
                return;
            }
            GgmlType::IQ2_XXS => {
                avx512::matmul_iq2_xxs_mt(mat_bytes, row_bytes, row_start, row_end, y_rows, out_ptr, out_stride);
                return;
            }
            GgmlType::IQ2_XS if m == 1 => {
                avx512::matmul_iq2_xs_m1_2rows(mat_bytes, row_bytes, row_start, row_end, y_rows[0], out_ptr);
                return;
            }
            GgmlType::IQ2_XS => {
                avx512::matmul_iq2_xs_mt(mat_bytes, row_bytes, row_start, row_end, y_rows, out_ptr, out_stride);
                return;
            }
            _ => {}
        }
    }

    let mut tmp = [0.0f32; 8];
    for r in row_start..row_end {
        let raw_row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
        dot_row_mt(ty, raw_row, y_rows, &mut tmp[..m]);
        for tok in 0..m {
            *out_ptr.add(tok * out_stride + r) = tmp[tok];
        }
    }
}

/// Safe single-slice convenience wrapper around [`matmul_rows_mt_ptr`].
pub fn matmul_rows_mt(
    ty: GgmlType,
    mat_bytes: &[u8],
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    y_rows: &[&[BlockQ8K]],
    out: &mut [f32],
    out_stride: usize,
) {
    let m = y_rows.len();
    assert!(out.len() >= (m.saturating_sub(1)) * out_stride + row_end);
    unsafe {
        matmul_rows_mt_ptr(
            ty,
            mat_bytes,
            row_bytes,
            row_start,
            row_end,
            y_rows,
            out.as_mut_ptr(),
            out_stride,
        );
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::*;
    use core::arch::x86_64::*;

    #[inline(always)]
    unsafe fn f16_to_f32_hw(h: u16) -> f32 {
        let v = _mm_cvtsi32_si128(h as i32);
        let f = _mm_cvtph_ps(v);
        _mm_cvtss_f32(f)
    }

    #[inline(always)]
    unsafe fn hsum_epi32(v: __m512i) -> i32 {
        let lo = _mm512_castsi512_si256(v);
        let hi = _mm512_extracti64x4_epi64(v, 1);
        let s256 = _mm256_add_epi32(lo, hi);
        let s128 = _mm_add_epi32(_mm256_castsi256_si128(s256), _mm256_extracti128_si256(s256, 1));
        let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
        let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
        _mm_cvtsi128_si32(s32)
    }

    #[inline(always)]
    unsafe fn decode_iq2_xxs_pair(ptr: *const u8) -> (__m512i, u64, __m512i) {
        let aux0_a = (ptr as *const u32).read_unaligned();
        let aux1_a = (ptr.add(4) as *const u32).read_unaligned();
        let aux0_b = (ptr.add(8) as *const u32).read_unaligned();
        let aux1_b = (ptr.add(12) as *const u32).read_unaligned();

        let a8 = aux0_a.to_le_bytes();
        let b8 = aux0_b.to_le_bytes();
        let g = _mm512_set_epi64(
            *IQ2XXS_GRID.get_unchecked(b8[3] as usize) as i64,
            *IQ2XXS_GRID.get_unchecked(b8[2] as usize) as i64,
            *IQ2XXS_GRID.get_unchecked(b8[1] as usize) as i64,
            *IQ2XXS_GRID.get_unchecked(b8[0] as usize) as i64,
            *IQ2XXS_GRID.get_unchecked(a8[3] as usize) as i64,
            *IQ2XXS_GRID.get_unchecked(a8[2] as usize) as i64,
            *IQ2XXS_GRID.get_unchecked(a8[1] as usize) as i64,
            *IQ2XXS_GRID.get_unchecked(a8[0] as usize) as i64,
        );
        let mask64 = u64::from_le_bytes([
            *KSIGNS_IQ2XS.get_unchecked((aux1_a & 127) as usize),
            *KSIGNS_IQ2XS.get_unchecked(((aux1_a >> 7) & 127) as usize),
            *KSIGNS_IQ2XS.get_unchecked(((aux1_a >> 14) & 127) as usize),
            *KSIGNS_IQ2XS.get_unchecked(((aux1_a >> 21) & 127) as usize),
            *KSIGNS_IQ2XS.get_unchecked((aux1_b & 127) as usize),
            *KSIGNS_IQ2XS.get_unchecked(((aux1_b >> 7) & 127) as usize),
            *KSIGNS_IQ2XS.get_unchecked(((aux1_b >> 14) & 127) as usize),
            *KSIGNS_IQ2XS.get_unchecked(((aux1_b >> 21) & 127) as usize),
        ]);
        let ls_a = (2 * (aux1_a >> 28) + 1) as i32;
        let ls_b = (2 * (aux1_b >> 28) + 1) as i32;
        let sc = _mm512_mask_set1_epi32(_mm512_set1_epi32(ls_a), 0xff00, ls_b);
        (g, mask64, sc)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c")]
    pub unsafe fn dot_iq2_xxs_m1(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
        let nb = y.len();
        debug_assert_eq!(raw_w.len(), nb * 66);
        let zero = _mm512_setzero_si512();
        let mut sumf = 0.0f32;
        let w_ptr = raw_w.as_ptr();

        for i in 0..nb {
            let blk = w_ptr.add(i * 66);
            let d = f16_to_f32_hw((blk as *const u16).read_unaligned()) * y.get_unchecked(i).d * 0.125f32;
            let q8_ptr = y.get_unchecked(i).qs.as_ptr();
            let mut acc_i32 = zero;

            for p in 0..4 {
                let (w, s_mask, sc) = decode_iq2_xxs_pair(blk.add(2 + p * 16));
                let q8 = _mm512_loadu_si512(q8_ptr.add(p * 64) as *const __m512i);
                let q8s = _mm512_mask_sub_epi8(q8, s_mask, zero, q8);
                let dp = _mm512_dpbusd_epi32(zero, w, q8s);
                acc_i32 = _mm512_add_epi32(acc_i32, _mm512_mullo_epi32(dp, sc));
            }
            sumf += d * (hsum_epi32(acc_i32) as f32);
        }
        sumf
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c")]
    pub unsafe fn matmul_iq2_xxs_m1_2rows(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        y: &[BlockQ8K],
        out: *mut f32,
    ) {
        let nb = y.len();
        let zero = _mm512_setzero_si512();
        let mut r = row_start;
        while r + 1 < row_end {
            let r0 = mat_bytes.as_ptr().add(r * row_bytes);
            let r1 = mat_bytes.as_ptr().add((r + 1) * row_bytes);
            let mut sum0 = 0.0f32;
            let mut sum1 = 0.0f32;
            for i in 0..nb {
                let b0 = r0.add(i * 66);
                let b1 = r1.add(i * 66);
                if i + 2 < nb {
                    _mm_prefetch(r0.add((i + 2) * 66) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(r1.add((i + 2) * 66) as *const i8, _MM_HINT_T0);
                }
                let yd = y.get_unchecked(i).d * 0.125f32;
                let d0 = f16_to_f32_hw((b0 as *const u16).read_unaligned()) * yd;
                let d1 = f16_to_f32_hw((b1 as *const u16).read_unaligned()) * yd;
                let q8_ptr = y.get_unchecked(i).qs.as_ptr();
                let mut acc0 = zero;
                let mut acc1 = zero;

                for p in 0..4 {
                    let q8 = _mm512_loadu_si512(q8_ptr.add(p * 64) as *const __m512i);
                    let (w0, m0, s0) = decode_iq2_xxs_pair(b0.add(2 + p * 16));
                    let (w1, m1, s1) = decode_iq2_xxs_pair(b1.add(2 + p * 16));
                    let q8s0 = _mm512_mask_sub_epi8(q8, m0, zero, q8);
                    let q8s1 = _mm512_mask_sub_epi8(q8, m1, zero, q8);
                    let dp0 = _mm512_dpbusd_epi32(zero, w0, q8s0);
                    let dp1 = _mm512_dpbusd_epi32(zero, w1, q8s1);
                    acc0 = _mm512_add_epi32(acc0, _mm512_mullo_epi32(dp0, s0));
                    acc1 = _mm512_add_epi32(acc1, _mm512_mullo_epi32(dp1, s1));
                }
                sum0 += d0 * (hsum_epi32(acc0) as f32);
                sum1 += d1 * (hsum_epi32(acc1) as f32);
            }
            *out.add(r) = sum0;
            *out.add(r + 1) = sum1;
            r += 2;
        }
        while r < row_end {
            let row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
            *out.add(r) = dot_iq2_xxs_m1(row, y);
            r += 1;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c")]
    pub unsafe fn dot_iq2_xxs_mt(raw_w: &[u8], y_rows: &[&[BlockQ8K]], out: &mut [f32]) {
        let m_tok = y_rows.len();
        let nb = y_rows[0].len();
        let zero = _mm512_setzero_si512();
        let w_ptr = raw_w.as_ptr();
        let mut sumf = [0.0f32; 8];

        for i in 0..nb {
            let blk = w_ptr.add(i * 66);
            let wd = f16_to_f32_hw((blk as *const u16).read_unaligned()) * 0.125f32;
            let mut w_arr = [zero; 4];
            let mut m_arr = [0u64; 4];
            let mut s_arr = [zero; 4];
            for p in 0..4 {
                let (w, m, s) = decode_iq2_xxs_pair(blk.add(2 + p * 16));
                w_arr[p] = w;
                m_arr[p] = m;
                s_arr[p] = s;
            }
            for t in 0..m_tok {
                let yb = y_rows.get_unchecked(t).get_unchecked(i);
                let q8_ptr = yb.qs.as_ptr();
                let mut acc = zero;
                for p in 0..4 {
                    let q8 = _mm512_loadu_si512(q8_ptr.add(p * 64) as *const __m512i);
                    let q8s = _mm512_mask_sub_epi8(q8, m_arr[p], zero, q8);
                    let dp = _mm512_dpbusd_epi32(zero, w_arr[p], q8s);
                    acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(dp, s_arr[p]));
                }
                sumf[t] += wd * yb.d * (hsum_epi32(acc) as f32);
            }
        }
        for t in 0..m_tok {
            *out.get_unchecked_mut(t) = sumf[t];
        }
    }

    #[inline(always)]
    unsafe fn decode_iq2_xs_pair(q_ptr: *const u16, sc_pair: u16) -> (__m512i, u64, __m512i) {
        let mut qs = [0u16; 8];
        core::ptr::copy_nonoverlapping(q_ptr, qs.as_mut_ptr(), 8);
        let g = _mm512_set_epi64(
            *IQ2XS_GRID.get_unchecked((qs[7] & 511) as usize) as i64,
            *IQ2XS_GRID.get_unchecked((qs[6] & 511) as usize) as i64,
            *IQ2XS_GRID.get_unchecked((qs[5] & 511) as usize) as i64,
            *IQ2XS_GRID.get_unchecked((qs[4] & 511) as usize) as i64,
            *IQ2XS_GRID.get_unchecked((qs[3] & 511) as usize) as i64,
            *IQ2XS_GRID.get_unchecked((qs[2] & 511) as usize) as i64,
            *IQ2XS_GRID.get_unchecked((qs[1] & 511) as usize) as i64,
            *IQ2XS_GRID.get_unchecked((qs[0] & 511) as usize) as i64,
        );
        let mask64 = u64::from_le_bytes([
            *KSIGNS_IQ2XS.get_unchecked((qs[0] >> 9) as usize),
            *KSIGNS_IQ2XS.get_unchecked((qs[1] >> 9) as usize),
            *KSIGNS_IQ2XS.get_unchecked((qs[2] >> 9) as usize),
            *KSIGNS_IQ2XS.get_unchecked((qs[3] >> 9) as usize),
            *KSIGNS_IQ2XS.get_unchecked((qs[4] >> 9) as usize),
            *KSIGNS_IQ2XS.get_unchecked((qs[5] >> 9) as usize),
            *KSIGNS_IQ2XS.get_unchecked((qs[6] >> 9) as usize),
            *KSIGNS_IQ2XS.get_unchecked((qs[7] >> 9) as usize),
        ]);
        let ls0 = (2 * (sc_pair & 0x0f) + 1) as i32;
        let ls1 = (2 * ((sc_pair >> 4) & 0x0f) + 1) as i32;
        let ls2 = (2 * ((sc_pair >> 8) & 0x0f) + 1) as i32;
        let ls3 = (2 * ((sc_pair >> 12) & 0x0f) + 1) as i32;
        let sc = _mm512_set_epi32(
            ls3, ls3, ls3, ls3, ls2, ls2, ls2, ls2, ls1, ls1, ls1, ls1, ls0, ls0, ls0, ls0,
        );
        (g, mask64, sc)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c")]
    pub unsafe fn dot_iq2_xs_m1(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
        let nb = y.len();
        debug_assert_eq!(raw_w.len(), nb * 74);
        let zero = _mm512_setzero_si512();
        let w_ptr = raw_w.as_ptr();
        let mut sumf = 0.0f32;

        for i in 0..nb {
            let blk = w_ptr.add(i * 74);
            let d = f16_to_f32_hw((blk as *const u16).read_unaligned()) * y.get_unchecked(i).d * 0.125f32;
            let q8_ptr = y.get_unchecked(i).qs.as_ptr();
            let mut acc_i32 = zero;

            for p in 0..4 {
                let sc_pair = (blk.add(66 + p * 2) as *const u16).read_unaligned();
                let (w, s_mask, sc) = decode_iq2_xs_pair(blk.add(2 + p * 16) as *const u16, sc_pair);
                let q8 = _mm512_loadu_si512(q8_ptr.add(p * 64) as *const __m512i);
                let q8s = _mm512_mask_sub_epi8(q8, s_mask, zero, q8);
                let dp = _mm512_dpbusd_epi32(zero, w, q8s);
                acc_i32 = _mm512_add_epi32(acc_i32, _mm512_mullo_epi32(dp, sc));
            }
            sumf += d * (hsum_epi32(acc_i32) as f32);
        }
        sumf
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c")]
    pub unsafe fn matmul_iq2_xs_m1_2rows(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        y: &[BlockQ8K],
        out: *mut f32,
    ) {
        let nb = y.len();
        let zero = _mm512_setzero_si512();
        let mut r = row_start;
        while r + 1 < row_end {
            let r0 = mat_bytes.as_ptr().add(r * row_bytes);
            let r1 = mat_bytes.as_ptr().add((r + 1) * row_bytes);
            let mut sum0 = 0.0f32;
            let mut sum1 = 0.0f32;
            for i in 0..nb {
                let b0 = r0.add(i * 74);
                let b1 = r1.add(i * 74);
                if i + 2 < nb {
                    _mm_prefetch(r0.add((i + 2) * 74) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(r1.add((i + 2) * 74) as *const i8, _MM_HINT_T0);
                }
                let yd = y.get_unchecked(i).d * 0.125f32;
                let d0 = f16_to_f32_hw((b0 as *const u16).read_unaligned()) * yd;
                let d1 = f16_to_f32_hw((b1 as *const u16).read_unaligned()) * yd;
                let q8_ptr = y.get_unchecked(i).qs.as_ptr();
                let mut acc0 = zero;
                let mut acc1 = zero;

                for p in 0..4 {
                    let q8 = _mm512_loadu_si512(q8_ptr.add(p * 64) as *const __m512i);
                    let sc0 = (b0.add(66 + p * 2) as *const u16).read_unaligned();
                    let sc1 = (b1.add(66 + p * 2) as *const u16).read_unaligned();
                    let (w0, m0, s0) = decode_iq2_xs_pair(b0.add(2 + p * 16) as *const u16, sc0);
                    let (w1, m1, s1) = decode_iq2_xs_pair(b1.add(2 + p * 16) as *const u16, sc1);
                    let q8s0 = _mm512_mask_sub_epi8(q8, m0, zero, q8);
                    let q8s1 = _mm512_mask_sub_epi8(q8, m1, zero, q8);
                    let dp0 = _mm512_dpbusd_epi32(zero, w0, q8s0);
                    let dp1 = _mm512_dpbusd_epi32(zero, w1, q8s1);
                    acc0 = _mm512_add_epi32(acc0, _mm512_mullo_epi32(dp0, s0));
                    acc1 = _mm512_add_epi32(acc1, _mm512_mullo_epi32(dp1, s1));
                }
                sum0 += d0 * (hsum_epi32(acc0) as f32);
                sum1 += d1 * (hsum_epi32(acc1) as f32);
            }
            *out.add(r) = sum0;
            *out.add(r + 1) = sum1;
            r += 2;
        }
        while r < row_end {
            let row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
            *out.add(r) = dot_iq2_xs_m1(row, y);
            r += 1;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c")]
    pub unsafe fn dot_iq2_xs_mt(raw_w: &[u8], y_rows: &[&[BlockQ8K]], out: &mut [f32]) {
        let m_tok = y_rows.len();
        let nb = y_rows[0].len();
        let zero = _mm512_setzero_si512();
        let w_ptr = raw_w.as_ptr();
        let mut sumf = [0.0f32; 8];

        for i in 0..nb {
            let blk = w_ptr.add(i * 74);
            let wd = f16_to_f32_hw((blk as *const u16).read_unaligned()) * 0.125f32;
            let mut w_arr = [zero; 4];
            let mut m_arr = [0u64; 4];
            let mut s_arr = [zero; 4];
            for p in 0..4 {
                let sc_pair = (blk.add(66 + p * 2) as *const u16).read_unaligned();
                let (w, m, s) = decode_iq2_xs_pair(blk.add(2 + p * 16) as *const u16, sc_pair);
                w_arr[p] = w;
                m_arr[p] = m;
                s_arr[p] = s;
            }
            for t in 0..m_tok {
                let yb = y_rows.get_unchecked(t).get_unchecked(i);
                let q8_ptr = yb.qs.as_ptr();
                let mut acc = zero;
                for p in 0..4 {
                    let q8 = _mm512_loadu_si512(q8_ptr.add(p * 64) as *const __m512i);
                    let q8s = _mm512_mask_sub_epi8(q8, m_arr[p], zero, q8);
                    let dp = _mm512_dpbusd_epi32(zero, w_arr[p], q8s);
                    acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(dp, s_arr[p]));
                }
                sumf[t] += wd * yb.d * (hsum_epi32(acc) as f32);
            }
        }
        for t in 0..m_tok {
            *out.get_unchecked_mut(t) = sumf[t];
        }
    }

    #[inline(always)]
    unsafe fn iq1m_decode_pair(qs: *const u8, qh: *const u8, sc16: u16, p: usize) -> (__m512i, __m512i) {
        const ADD_POS_DELTA: i64 = 0x0202_0202_0202_0202;

        let q = (qs.add(p * 8) as *const u64).read_unaligned() as usize;
        let qh32 = (qh.add(p * 4) as *const u32).read_unaligned();
        let h0 = qh32 as usize;
        let h1 = (qh32 >> 8) as usize;
        let h2 = (qh32 >> 16) as usize;
        let h3 = (qh32 >> 24) as usize;

        let g0 = *IQ1S_GRID_8X8.get_unchecked((q & 0xff) | ((h0 << 8) & 0x700)) as i64;
        let g1 = *IQ1S_GRID_8X8.get_unchecked(((q >> 8) & 0xff) | ((h0 << 4) & 0x700)) as i64;
        let g2 = *IQ1S_GRID_8X8.get_unchecked(((q >> 16) & 0xff) | ((h1 << 8) & 0x700)) as i64;
        let g3 = *IQ1S_GRID_8X8.get_unchecked(((q >> 24) & 0xff) | ((h1 << 4) & 0x700)) as i64;
        let g4 = *IQ1S_GRID_8X8.get_unchecked(((q >> 32) & 0xff) | ((h2 << 8) & 0x700)) as i64;
        let g5 = *IQ1S_GRID_8X8.get_unchecked(((q >> 40) & 0xff) | ((h2 << 4) & 0x700)) as i64;
        let g6 = *IQ1S_GRID_8X8.get_unchecked(((q >> 48) & 0xff) | ((h3 << 8) & 0x700)) as i64;
        let g7 = *IQ1S_GRID_8X8.get_unchecked(((q >> 56) & 0xff) | ((h3 << 4) & 0x700)) as i64;

        let w0 = _mm512_set_epi64(g7, g6, g5, g4, g3, g2, g1, g0);
        // Extract the 8 delta bits (bits 3,7 of each qh byte). Bit==0 -> delta=+1 -> OR +2 into each weight byte.
        let delta_bits = _pext_u32(qh32, 0x8888_8888) as u8;
        let w = _mm512_mask_or_epi64(w0, !delta_bits, w0, _mm512_set1_epi64(ADD_POS_DELTA));

        let l0 = (2 * (sc16 & 0x7) + 1) as i32;
        let l1 = (2 * ((sc16 >> 3) & 0x7) + 1) as i32;
        let l2 = (2 * ((sc16 >> 6) & 0x7) + 1) as i32;
        let l3 = (2 * ((sc16 >> 9) & 0x7) + 1) as i32;
        let sc = _mm512_set_epi32(
            l3, l3, l3, l3, l2, l2, l2, l2, l1, l1, l1, l1, l0, l0, l0, l0,
        );
        (w, sc)
    }

    #[inline(always)]
    unsafe fn iq1m_bias_p(v: u16, base: usize, bsums: &[i16; 16]) -> i32 {
        let l0 = (2 * (v & 0x7) + 1) as i32;
        let l1 = (2 * ((v >> 3) & 0x7) + 1) as i32;
        let l2 = (2 * ((v >> 6) & 0x7) + 1) as i32;
        let l3 = (2 * ((v >> 9) & 0x7) + 1) as i32;
        l0 * (*bsums.get_unchecked(base) as i32)
            + l1 * (*bsums.get_unchecked(base + 1) as i32)
            + l2 * (*bsums.get_unchecked(base + 2) as i32)
            + l3 * (*bsums.get_unchecked(base + 3) as i32)
    }

    #[inline(always)]
    unsafe fn iq1m_bias_sum(sc0: u16, sc1: u16, sc2: u16, sc3: u16, bsums: &[i16; 16]) -> i32 {
        9 * (iq1m_bias_p(sc0, 0, bsums)
            + iq1m_bias_p(sc1, 4, bsums)
            + iq1m_bias_p(sc2, 8, bsums)
            + iq1m_bias_p(sc3, 12, bsums))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,bmi2")]
    pub unsafe fn dot_iq1_m_m1(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
        let nb = y.len();
        debug_assert_eq!(raw_w.len(), nb * 56);
        let zero = _mm512_setzero_si512();
        let w_ptr = raw_w.as_ptr();
        let mut sumf = 0.0f32;

        for i in 0..nb {
            let blk = w_ptr.add(i * 56);
            if i + 2 < nb {
                _mm_prefetch(w_ptr.add((i + 2) * 56) as *const i8, _MM_HINT_T0);
            }
            let sc_ptr = blk.add(48) as *const u16;
            let sc0 = sc_ptr.read_unaligned();
            let sc1 = sc_ptr.add(1).read_unaligned();
            let sc2 = sc_ptr.add(2).read_unaligned();
            let sc3 = sc_ptr.add(3).read_unaligned();
            let scale_u16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
            let yb = y.get_unchecked(i);
            let d = f16_to_f32_hw(scale_u16) * yb.d * IQ1M_DELTA;
            let qs = blk;
            let qh = blk.add(32);
            let q8_ptr = yb.qs.as_ptr();

            let (w0, sv0) = iq1m_decode_pair(qs, qh, sc0, 0);
            let dp0 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(q8_ptr as *const __m512i));
            let acc0 = _mm512_mullo_epi32(dp0, sv0);

            let (w1, sv1) = iq1m_decode_pair(qs, qh, sc1, 1);
            let dp1 = _mm512_dpbusd_epi32(zero, w1, _mm512_loadu_si512(q8_ptr.add(64) as *const __m512i));
            let acc1 = _mm512_add_epi32(acc0, _mm512_mullo_epi32(dp1, sv1));

            let (w2, sv2) = iq1m_decode_pair(qs, qh, sc2, 2);
            let dp2 = _mm512_dpbusd_epi32(zero, w2, _mm512_loadu_si512(q8_ptr.add(128) as *const __m512i));
            let acc2 = _mm512_add_epi32(acc1, _mm512_mullo_epi32(dp2, sv2));

            let (w3, sv3) = iq1m_decode_pair(qs, qh, sc3, 3);
            let dp3 = _mm512_dpbusd_epi32(zero, w3, _mm512_loadu_si512(q8_ptr.add(192) as *const __m512i));
            let acc3 = _mm512_add_epi32(acc2, _mm512_mullo_epi32(dp3, sv3));

            let total = hsum_epi32(acc3) - iq1m_bias_sum(sc0, sc1, sc2, sc3, &yb.bsums);
            sumf += d * (total as f32);
        }
        sumf
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,bmi2")]
    pub unsafe fn matmul_iq1_m_m1_2rows(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        y: &[BlockQ8K],
        out: *mut f32,
    ) {
        let nb = y.len();
        let zero = _mm512_setzero_si512();
        let mut r = row_start;
        while r + 1 < row_end {
            let r0 = mat_bytes.as_ptr().add(r * row_bytes);
            let r1 = mat_bytes.as_ptr().add((r + 1) * row_bytes);
            let mut sum0 = 0.0f32;
            let mut sum1 = 0.0f32;
            for i in 0..nb {
                let b0 = r0.add(i * 56);
                let b1 = r1.add(i * 56);
                if i + 2 < nb {
                    _mm_prefetch(r0.add((i + 2) * 56) as *const i8, _MM_HINT_T1);
                    _mm_prefetch(r1.add((i + 2) * 56) as *const i8, _MM_HINT_T1);
                }
                let yb = y.get_unchecked(i);
                let yd = yb.d * IQ1M_DELTA;
                let q8_ptr = yb.qs.as_ptr();
                let q8_0 = _mm512_loadu_si512(q8_ptr as *const __m512i);
                let q8_1 = _mm512_loadu_si512(q8_ptr.add(64) as *const __m512i);
                let q8_2 = _mm512_loadu_si512(q8_ptr.add(128) as *const __m512i);
                let q8_3 = _mm512_loadu_si512(q8_ptr.add(192) as *const __m512i);

                // Row 0
                let s0p = b0.add(48) as *const u16;
                let (s00, s01, s02, s03) = (
                    s0p.read_unaligned(),
                    s0p.add(1).read_unaligned(),
                    s0p.add(2).read_unaligned(),
                    s0p.add(3).read_unaligned(),
                );
                let su0 = (s00 >> 12) | ((s01 >> 8) & 0x00f0) | ((s02 >> 4) & 0x0f00) | (s03 & 0xf000);
                let d0 = f16_to_f32_hw(su0) * yd;
                let (w00, sv00) = iq1m_decode_pair(b0, b0.add(32), s00, 0);
                let a0 = _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w00, q8_0), sv00);
                let (w01, sv01) = iq1m_decode_pair(b0, b0.add(32), s01, 1);
                let a0 = _mm512_add_epi32(a0, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w01, q8_1), sv01));
                let (w02, sv02) = iq1m_decode_pair(b0, b0.add(32), s02, 2);
                let a0 = _mm512_add_epi32(a0, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w02, q8_2), sv02));
                let (w03, sv03) = iq1m_decode_pair(b0, b0.add(32), s03, 3);
                let a0 = _mm512_add_epi32(a0, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w03, q8_3), sv03));
                sum0 += d0 * ((hsum_epi32(a0) - iq1m_bias_sum(s00, s01, s02, s03, &yb.bsums)) as f32);

                // Row 1 (reuses q8_0..q8_3 in ZMM registers, no simultaneous GPR live-range explosion)
                let s1p = b1.add(48) as *const u16;
                let (s10, s11, s12, s13) = (
                    s1p.read_unaligned(),
                    s1p.add(1).read_unaligned(),
                    s1p.add(2).read_unaligned(),
                    s1p.add(3).read_unaligned(),
                );
                let su1 = (s10 >> 12) | ((s11 >> 8) & 0x00f0) | ((s12 >> 4) & 0x0f00) | (s13 & 0xf000);
                let d1 = f16_to_f32_hw(su1) * yd;
                let (w10, sv10) = iq1m_decode_pair(b1, b1.add(32), s10, 0);
                let a1 = _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w10, q8_0), sv10);
                let (w11, sv11) = iq1m_decode_pair(b1, b1.add(32), s11, 1);
                let a1 = _mm512_add_epi32(a1, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w11, q8_1), sv11));
                let (w12, sv12) = iq1m_decode_pair(b1, b1.add(32), s12, 2);
                let a1 = _mm512_add_epi32(a1, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w12, q8_2), sv12));
                let (w13, sv13) = iq1m_decode_pair(b1, b1.add(32), s13, 3);
                let a1 = _mm512_add_epi32(a1, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w13, q8_3), sv13));
                sum1 += d1 * ((hsum_epi32(a1) - iq1m_bias_sum(s10, s11, s12, s13, &yb.bsums)) as f32);
            }
            *out.add(r) = sum0;
            *out.add(r + 1) = sum1;
            r += 2;
        }
        while r < row_end {
            let row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
            *out.add(r) = dot_iq1_m_m1(row, y);
            r += 1;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,bmi2")]
    pub unsafe fn dot_iq1_m_mt(raw_w: &[u8], y_rows: &[&[BlockQ8K]], out: &mut [f32]) {
        let m_tok = y_rows.len();
        let nb = y_rows[0].len();
        let zero = _mm512_setzero_si512();
        let w_ptr = raw_w.as_ptr();
        let mut sumf = [0.0f32; 8];

        for i in 0..nb {
            let blk = w_ptr.add(i * 56);
            if i + 2 < nb {
                _mm_prefetch(w_ptr.add((i + 2) * 56) as *const i8, _MM_HINT_T0);
            }
            let sc_ptr = blk.add(48) as *const u16;
            let (sc0, sc1, sc2, sc3) = (sc_ptr.read_unaligned(), sc_ptr.add(1).read_unaligned(), sc_ptr.add(2).read_unaligned(), sc_ptr.add(3).read_unaligned());
            let scale_u16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
            let wd = f16_to_f32_hw(scale_u16) * IQ1M_DELTA;
            let qs = blk;
            let qh = blk.add(32);

            let (w0, s0) = iq1m_decode_pair(qs, qh, sc0, 0);
            let (w1, s1) = iq1m_decode_pair(qs, qh, sc1, 1);
            let (w2, s2) = iq1m_decode_pair(qs, qh, sc2, 2);
            let (w3, s3) = iq1m_decode_pair(qs, qh, sc3, 3);

            for t in 0..m_tok {
                let yb = y_rows.get_unchecked(t).get_unchecked(i);
                let q8_ptr = yb.qs.as_ptr();
                let dp0 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(q8_ptr as *const __m512i));
                let dp1 = _mm512_dpbusd_epi32(zero, w1, _mm512_loadu_si512(q8_ptr.add(64) as *const __m512i));
                let dp2 = _mm512_dpbusd_epi32(zero, w2, _mm512_loadu_si512(q8_ptr.add(128) as *const __m512i));
                let dp3 = _mm512_dpbusd_epi32(zero, w3, _mm512_loadu_si512(q8_ptr.add(192) as *const __m512i));
                let acc = _mm512_add_epi32(
                    _mm512_add_epi32(_mm512_mullo_epi32(dp0, s0), _mm512_mullo_epi32(dp1, s1)),
                    _mm512_add_epi32(_mm512_mullo_epi32(dp2, s2), _mm512_mullo_epi32(dp3, s3)),
                );
                let total = hsum_epi32(acc) - iq1m_bias_sum(sc0, sc1, sc2, sc3, &yb.bsums);
                sumf[t] += wd * yb.d * (total as f32);
            }
        }
        for t in 0..m_tok {
            *out.get_unchecked_mut(t) = sumf[t];
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c")]
    pub unsafe fn matmul_iq2_xxs_mt(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        y_rows: &[&[BlockQ8K]],
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        let m = y_rows.len();
        let mut tmp = [0.0f32; 8];
        for r in row_start..row_end {
            let row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
            dot_iq2_xxs_mt(row, y_rows, &mut tmp[..m]);
            for t in 0..m {
                *out_ptr.add(t * out_stride + r) = tmp[t];
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c")]
    pub unsafe fn matmul_iq2_xs_mt(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        y_rows: &[&[BlockQ8K]],
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        let m = y_rows.len();
        let mut tmp = [0.0f32; 8];
        for r in row_start..row_end {
            let row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
            dot_iq2_xs_mt(row, y_rows, &mut tmp[..m]);
            for t in 0..m {
                *out_ptr.add(t * out_stride + r) = tmp[t];
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,bmi2")]
    pub unsafe fn matmul_iq1_m_mt(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        y_rows: &[&[BlockQ8K]],
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        let m = y_rows.len();
        let mut tmp = [0.0f32; 8];
        for r in row_start..row_end {
            let row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
            dot_iq1_m_mt(row, y_rows, &mut tmp[..m]);
            for t in 0..m {
                *out_ptr.add(t * out_stride + r) = tmp[t];
            }
        }
    }
}

/// Lock-free generation-counter worker pool for parallel MoE CPU execution across `N` physical cores.
#[cfg(target_os = "linux")]
unsafe fn pin_to_core(core_id: usize) {
    let mut set: [u64; 16] = [0; 16];
    let word = core_id / 64;
    let bit = core_id % 64;
    if word < set.len() {
        set[word] = 1u64 << bit;
        extern "C" {
            fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
        }
        let _ = sched_setaffinity(0, core::mem::size_of_val(&set), set.as_ptr());
    }
}

#[cfg(not(target_os = "linux"))]
unsafe fn pin_to_core(_core_id: usize) {}

pub struct Dsv41CpuPool {
    n_threads: usize,
    stop: Arc<AtomicBool>,
    gen: Arc<AtomicU64>,
    done: Arc<AtomicUsize>,
    next_item: Arc<AtomicUsize>,
    total_items: Arc<AtomicUsize>,
    task_fn: Arc<AtomicUsize>,
    task_ctx: Arc<AtomicUsize>,
    handles: Vec<JoinHandle<()>>,
}

impl Dsv41CpuPool {
    pub fn global(n_threads: usize) -> &'static Self {
        static POOL: OnceLock<Dsv41CpuPool> = OnceLock::new();
        POOL.get_or_init(|| Self::new(n_threads))
    }

    pub fn new(n_threads: usize) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let gen = Arc::new(AtomicU64::new(0));
        let done = Arc::new(AtomicUsize::new(0));
        let next_item = Arc::new(AtomicUsize::new(0));
        let total_items = Arc::new(AtomicUsize::new(0));
        let task_fn = Arc::new(AtomicUsize::new(0));
        let task_ctx = Arc::new(AtomicUsize::new(0));
        let workers = n_threads.saturating_sub(1);
        let mut handles = Vec::with_capacity(workers);

        for tid in 1..=workers {
            let stop_c = Arc::clone(&stop);
            let gen_c = Arc::clone(&gen);
            let done_c = Arc::clone(&done);
            let next_c = Arc::clone(&next_item);
            let tot_c = Arc::clone(&total_items);
            let fn_c = Arc::clone(&task_fn);
            let ctx_c = Arc::clone(&task_ctx);
            handles.push(thread::spawn(move || {
                unsafe { pin_to_core(tid) };
                let mut seen = 0u64;
                loop {
                    while gen_c.load(Ordering::Acquire) == seen {
                        if stop_c.load(Ordering::Relaxed) {
                            return;
                        }
                        core::hint::spin_loop();
                    }
                    seen = gen_c.load(Ordering::Acquire);
                    let f_addr = fn_c.load(Ordering::Relaxed);
                    let c_addr = ctx_c.load(Ordering::Relaxed);
                    let f: fn(usize, usize) = unsafe { core::mem::transmute(f_addr) };
                    let tot = tot_c.load(Ordering::Relaxed);
                    loop {
                        let idx = next_c.fetch_add(1, Ordering::Relaxed);
                        if idx >= tot {
                            break;
                        }
                        f(c_addr, idx);
                    }
                    done_c.fetch_add(1, Ordering::Release);
                }
            }));
        }
        unsafe { pin_to_core(0) };
        Self {
            n_threads,
            stop,
            gen,
            done,
            next_item,
            total_items,
            task_fn,
            task_ctx,
            handles,
        }
    }

    pub fn parallel_for<C: Sync>(&self, items: usize, ctx: &C, func: fn(&C, usize)) {
        if items == 0 {
            return;
        }
        if self.n_threads <= 1 {
            for i in 0..items {
                func(ctx, i);
            }
            return;
        }
        let f_addr = func as usize;
        let c_addr = (ctx as *const C) as usize;
        let shim: fn(usize, usize) = |ca, idx| {
            let c = unsafe { &*(ca as *const C) };
            // Transmuted per-call via outer closure isn't needed; capture func in ctx instead.
            let _ = (c, idx);
        };
        let _ = (f_addr, c_addr, shim);

        struct Call<'a, C> {
            ctx: &'a C,
            func: fn(&C, usize),
        }
        fn invoke<C>(ca: usize, idx: usize) {
            let call = unsafe { &*(ca as *const Call<'_, C>) };
            (call.func)(call.ctx, idx);
        }
        let call = Call { ctx, func };
        self.done.store(0, Ordering::Relaxed);
        self.next_item.store(0, Ordering::Relaxed);
        self.total_items.store(items, Ordering::Relaxed);
        self.task_fn.store(invoke::<C> as *const () as usize, Ordering::Relaxed);
        self.task_ctx.store((&call as *const Call<'_, C>) as usize, Ordering::Relaxed);
        self.gen.fetch_add(1, Ordering::Release);

        loop {
            let idx = self.next_item.fetch_add(1, Ordering::Relaxed);
            if idx >= items {
                break;
            }
            func(ctx, idx);
        }
        let workers = self.n_threads - 1;
        while self.done.load(Ordering::Acquire) < workers {
            core::hint::spin_loop();
        }
    }

    #[inline]
    pub fn n_threads(&self) -> usize {
        self.n_threads
    }
}

impl Drop for Dsv41CpuPool {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.gen.fetch_add(1, Ordering::Release);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Evaluate one routed expert (`gate + up -> clamped SwiGLU -> down`) across `M=1..8` tokens
/// (`inputs[m]`: slice of `n_embd` f32s; `out[m]` accumulates `weights[m] * expert_out[m]`).
pub fn eval_routed_expert_mt(
    pool: &Dsv41CpuPool,
    n_embd: usize,
    n_ff: usize,
    gate_ty: GgmlType,
    gate_exp_bytes: &[u8],
    up_ty: GgmlType,
    up_exp_bytes: &[u8],
    down_ty: GgmlType,
    down_exp_bytes: &[u8],
    clamp_limit: f32,
    y_in: &[Vec<BlockQ8K>],
    out_down: &mut [f32],
) {
    let m = y_in.len();
    assert!(m >= 1 && m <= 8);
    assert_eq!(out_down.len(), m * n_embd);

    let nb_in = n_embd / QK_K;
    let nb_ff = n_ff / QK_K;
    let gate_rb = gate_ty.nbytes(n_embd).unwrap();
    let up_rb = up_ty.nbytes(n_embd).unwrap();
    let down_rb = down_ty.nbytes(n_ff).unwrap();
    let y_refs: Vec<&[BlockQ8K]> = y_in.iter().map(|v| v.as_slice()).collect();

    let mut hidden = vec![0.0f32; m * n_ff];
    const RB: usize = 64;
    let n_gu_chunks = (n_ff + RB - 1) / RB;

    struct GuCtx<'a> {
        n_ff: usize,
        gate_ty: GgmlType,
        gate_bytes: &'a [u8],
        gate_rb: usize,
        up_ty: GgmlType,
        up_bytes: &'a [u8],
        up_rb: usize,
        y_refs: &'a [&'a [BlockQ8K]],
        clamp: f32,
        hidden_ptr: usize,
    }
    let gu_ctx = GuCtx {
        n_ff,
        gate_ty,
        gate_bytes: gate_exp_bytes,
        gate_rb,
        up_ty,
        up_bytes: up_exp_bytes,
        up_rb,
        y_refs: &y_refs,
        clamp: clamp_limit,
        hidden_ptr: hidden.as_mut_ptr() as usize,
    };

    pool.parallel_for(n_gu_chunks, &gu_ctx, |ctx, chunk_idx| {
        let r0 = chunk_idx * RB;
        let r1 = (r0 + RB).min(ctx.n_ff);
        let m = ctx.y_refs.len();
        let mut g_buf = [0.0f32; 8 * RB];
        let mut u_buf = [0.0f32; 8 * RB];
        for (i, r) in (r0..r1).enumerate() {
            let mut g_tmp = [0.0f32; 8];
            let mut u_tmp = [0.0f32; 8];
            dot_row_mt(
                ctx.gate_ty,
                &ctx.gate_bytes[r * ctx.gate_rb..(r + 1) * ctx.gate_rb],
                ctx.y_refs,
                &mut g_tmp[..m],
            );
            dot_row_mt(
                ctx.up_ty,
                &ctx.up_bytes[r * ctx.up_rb..(r + 1) * ctx.up_rb],
                ctx.y_refs,
                &mut u_tmp[..m],
            );
            for t in 0..m {
                g_buf[t * RB + i] = g_tmp[t];
                u_buf[t * RB + i] = u_tmp[t];
            }
        }
        let hid_base = ctx.hidden_ptr as *mut f32;
        for t in 0..m {
            for (i, r) in (r0..r1).enumerate() {
                let gv = g_buf[t * RB + i];
                let uv = u_buf[t * RB + i].clamp(-ctx.clamp, ctx.clamp);
                let sig = 1.0f32 / (1.0f32 + (-gv).exp());
                let silu = (gv * sig).min(ctx.clamp);
                unsafe {
                    *hid_base.add(t * ctx.n_ff + r) = silu * uv;
                }
            }
        }
    });

    let mut q_hid = vec![vec![BlockQ8K::default(); nb_ff]; m];
    for t in 0..m {
        crate::quants::quantize_row_q8_k(&hidden[t * n_ff..(t + 1) * n_ff], &mut q_hid[t]);
    }
    let yh_refs: Vec<&[BlockQ8K]> = q_hid.iter().map(|v| v.as_slice()).collect();

    struct DownCtx<'a> {
        n_embd: usize,
        down_ty: GgmlType,
        down_bytes: &'a [u8],
        down_rb: usize,
        yh_refs: &'a [&'a [BlockQ8K]],
        out_ptr: usize,
    }
    let d_ctx = DownCtx {
        n_embd,
        down_ty,
        down_bytes: down_exp_bytes,
        down_rb,
        yh_refs: &yh_refs,
        out_ptr: out_down.as_mut_ptr() as usize,
    };
    let n_d_chunks = (n_embd + RB - 1) / RB;
    pool.parallel_for(n_d_chunks, &d_ctx, |ctx, chunk_idx| {
        let r0 = chunk_idx * RB;
        let r1 = (r0 + RB).min(ctx.n_embd);
        let m = ctx.yh_refs.len();
        let out_base = ctx.out_ptr as *mut f32;
        let mut tmp = [0.0f32; 8];
        for r in r0..r1 {
            dot_row_mt(
                ctx.down_ty,
                &ctx.down_bytes[r * ctx.down_rb..(r + 1) * ctx.down_rb],
                ctx.yh_refs,
                &mut tmp[..m],
            );
            for t in 0..m {
                unsafe {
                    *out_base.add(t * ctx.n_embd + r) = tmp[t];
                }
            }
        }
    });
    let _ = (nb_in, QK_K);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quants::quantize_row_q8_k;

    #[test]
    fn avx512_matches_scalar_if_available() {
        let nb = 4usize; // 1024 cols
        let n = nb * QK_K;
        let mut y_vecs = Vec::new();
        for t in 0..4 {
            let mut x = vec![0.0f32; n];
            for (i, v) in x.iter_mut().enumerate() {
                *v = (((i + t * 17) as f32) * 0.073).sin() * 1.3;
            }
            let mut q = vec![BlockQ8K::default(); nb];
            quantize_row_q8_k(&x, &mut q);
            y_vecs.push(q);
        }
        let y_refs: Vec<&[BlockQ8K]> = y_vecs.iter().map(|v| v.as_slice()).collect();

        // Test IQ2_XXS
        let mut w_xxs = vec![0u8; nb * 66];
        for i in 0..nb {
            w_xxs[i * 66..i * 66 + 2].copy_from_slice(&0x3a00u16.to_le_bytes());
            for k in 2..66 {
                w_xxs[i * 66 + k] = ((i * 19 + k * 41) & 0xff) as u8;
            }
        }
        let mut mt_out = [0.0f32; 4];
        dot_row_mt(GgmlType::IQ2_XXS, &w_xxs, &y_refs, &mut mt_out);
        for t in 0..4 {
            let sc = dot_iq2_xxs_q8_k_scalar(&w_xxs, y_refs[t]);
            assert!((mt_out[t] - sc).abs() < 1e-3, "iq2_xxs tok {t}: {} vs {sc}", mt_out[t]);
        }

        // Test IQ2_XS
        let mut w_xs = vec![0u8; nb * 74];
        for i in 0..nb {
            w_xs[i * 74..i * 74 + 2].copy_from_slice(&0x3b00u16.to_le_bytes());
            for k in 2..74 {
                w_xs[i * 74 + k] = ((i * 23 + k * 37) & 0xff) as u8;
            }
        }
        dot_row_mt(GgmlType::IQ2_XS, &w_xs, &y_refs, &mut mt_out);
        for t in 0..4 {
            let sc = dot_iq2_xs_q8_k_scalar(&w_xs, y_refs[t]);
            assert!((mt_out[t] - sc).abs() < 1e-3, "iq2_xs tok {t}: {} vs {sc}", mt_out[t]);
        }

        // Test IQ1_M
        let mut w_iq1 = vec![0u8; nb * 56];
        for i in 0..nb {
            for k in 0..56 {
                w_iq1[i * 56 + k] = ((i * 31 + k * 59) & 0xff) as u8;
            }
            for s in 0..4 {
                w_iq1[i * 56 + 48 + s * 2 + 1] = 0x3c;
            }
        }
        dot_row_mt(GgmlType::IQ1_M, &w_iq1, &y_refs, &mut mt_out);
        for t in 0..4 {
            let sc = dot_iq1_m_q8_k_scalar(&w_iq1, y_refs[t]);
            assert!((mt_out[t] - sc).abs() < 1e-3, "iq1_m tok {t}: {} vs {sc}", mt_out[t]);
        }
    }
}
