use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use ti_format::gguf::GgmlType;

use crate::quants::{
    dot_row_q8_1_scalar, dot_row_q8_k_scalar, BlockQ8K, BlockQ8_1, QK2_0, QK4_NL, QK8_1, QK_K,
};
use crate::repack_r4::{
    matmul_iq1_m_r4_scalar, matmul_iq2_s_r4_scalar, matmul_iq2_xs_r4_scalar,
    matmul_iq2_xxs_r4_scalar, matmul_iq3_s_r4_scalar, matmul_iq3_xxs_r4_scalar,
    matmul_iq4_nl_r4_scalar, matmul_iq4_xs_r4_scalar, matmul_q2_0_r4_scalar, BlockIq1MR4,
    BlockIq2SR4, BlockIq2XsR4, BlockIq2XxsR4, BlockIq3SR4, BlockIq3XxsR4, BlockIq4NlR4,
    BlockIq4XsR4, BlockQ20R4,
};

pub const MAX_PACKED_M: usize = 8;

#[inline]
pub fn has_cascadelake_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static DETECTED: OnceLock<bool> = OnceLock::new();
        *DETECTED.get_or_init(|| {
            std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512vl")
                && std::is_x86_feature_detected!("avx512dq")
                && std::is_x86_feature_detected!("avx512vnni")
                && std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("bmi2")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("f16c")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
pub fn use_cpu_gather() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static USE_GATHER: OnceLock<bool> = OnceLock::new();
        *USE_GATHER.get_or_init(|| {
            if let Some(v) = crate::config::Qwen4RuntimeConfig::from_env_or_default().cpu_gather {
                return v;
            }
            if !has_cascadelake_vnni() {
                return false;
            }
            // SAFETY: has_cascadelake_vnni() verified AVX-512 F/BW/VL/DQ/VNNI/F16C.
            unsafe { avx512::probe_vpgather_faster() }
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
pub fn active_isa_label() -> &'static str {
    if has_cascadelake_vnni() {
        if use_cpu_gather() {
            "avx512bw+vnni+dpwssd+gather+f16c+r4 (0 VBMI)"
        } else {
            "avx512bw+vnni+dpwssd+scalar-lut+f16c+r4 (0 VBMI)"
        }
    } else {
        "scalar-portable+r4"
    }
}

#[inline]
pub fn swiglu_inplace(gate: &mut [f32], up: &[f32]) {
    debug_assert_eq!(gate.len(), up.len());
    #[cfg(target_arch = "x86_64")]
    if gate.len() >= 16 && has_cascadelake_vnni() {
        // SAFETY: AVX-512F/DQ verified by has_cascadelake_vnni() and slice lengths match.
        unsafe { avx512::swiglu_inplace_avx512(gate, up) };
        return;
    }
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let gv = *g;
        *g = (gv / (1.0f32 + (-gv).exp())) * u;
    }
}

#[inline]
pub fn scale_copy_f32(dst: &mut [f32], src: &[f32], scale: f32) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    if dst.len() >= 16 && has_cascadelake_vnni() {
        // SAFETY: AVX-512F verified by has_cascadelake_vnni() and slice lengths match.
        unsafe { avx512::scale_copy_f32_avx512(dst, src, scale) };
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = s * scale;
    }
}

#[inline]
pub fn scale_inplace_f32(dst: &mut [f32], scale: f32) {
    #[cfg(target_arch = "x86_64")]
    if dst.len() >= 16 && has_cascadelake_vnni() {
        // SAFETY: AVX-512F verified by has_cascadelake_vnni() and dst is valid for dst.len() floats.
        unsafe { avx512::scale_inplace_f32_avx512(dst, scale) };
        return;
    }
    for d in dst.iter_mut() {
        *d *= scale;
    }
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn router_q4_dot_q8_1_range(
    rq: &[u8],
    rs: &[f32],
    x_q8: &[BlockQ8_1],
    n_embd: usize,
    n_expert: usize,
    n_tok: usize,
    e0: usize,
    e1: usize,
    logits_out: *mut f32,
    stop: &AtomicBool,
) {
    if e0 >= e1 || n_tok == 0 || n_embd < 32 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if n_embd % 64 == 0 && has_cascadelake_vnni() {
        // SAFETY: has_cascadelake_vnni() verified AVX-512 F/BW/VL/DQ/VNNI/FMA and n_embd % 64 == 0.
        avx512::router_q4_dot_q8_1_range_vnni(
            rq, rs, x_q8, n_embd, n_expert, n_tok, e0, e1, logits_out, stop,
        );
        return;
    }
    let nb = n_embd / QK8_1;
    let row_bytes = n_embd / 2;
    for e in e0..e1 {
        if stop.load(Ordering::Relaxed) {
            return;
        }
        let r_q = &rq[e * row_bytes..(e + 1) * row_bytes];
        let r_s = &rs[e * nb..(e + 1) * nb];
        for t in 0..n_tok {
            let x_row = &x_q8[t * nb..(t + 1) * nb];
            let mut sum = 0.0f32;
            for b in 0..nb {
                let sw = r_s[b];
                let q16 = &r_q[b * 16..b * 16 + 16];
                let xb = &x_row[b];
                let mut isum = 0i32;
                for j in 0..16 {
                    let byte = q16[j];
                    isum += (byte & 0x0f) as i32 * xb.qs[j] as i32;
                    isum += (byte >> 4) as i32 * xb.qs[j + 16] as i32;
                }
                sum += sw * (xb.d * isum as f32 - 8.0 * xb.hx);
            }
            *logits_out.add(t * n_expert + e) = sum;
        }
    }
}

#[inline]
pub fn fmadd_scaled_f32(dst: &mut [f32], src: &[f32], scale: f32) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    if dst.len() >= 16 && has_cascadelake_vnni() {
        // SAFETY: AVX-512F verified by has_cascadelake_vnni() and slice lengths match.
        unsafe { avx512::fmadd_scaled_f32_avx512(dst, src, scale) };
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = s.mul_add(scale, *d);
    }
}

pub fn matmul_q8k_raw_m1_slice(
    ty: GgmlType,
    raw_mat: &[u8],
    k_cols: usize,
    r0: usize,
    r1: usize,
    y: &[BlockQ8K],
    out: &mut [f32],
) {
    assert_eq!(out.len(), r1 - r0);
    assert_eq!(k_cols, y.len() * QK_K);
    let row_bytes = ty.nbytes(k_cols).unwrap();
    for (i, r) in (r0..r1).enumerate() {
        let row = &raw_mat[r * row_bytes..(r + 1) * row_bytes];
        out[i] = dot_row_q8_k_scalar(ty, row, y);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_q8k_raw_packed_ptr(
    ty: GgmlType,
    raw_mat: &[u8],
    k_cols: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8K,
    m: usize,
    out: *mut f32,
    out_stride: usize,
) {
    let nb = k_cols / QK_K;
    let row_bytes = ty.nbytes(k_cols).unwrap();
    for (ri, r) in (r0..r1).enumerate() {
        let row = &raw_mat[r * row_bytes..(r + 1) * row_bytes];
        for t in 0..m {
            // SAFETY: y_packed holds m * nb contiguous BlockQ8K entries.
            let y = unsafe { core::slice::from_raw_parts(y_packed.add(t * nb), nb) };
            let v = dot_row_q8_k_scalar(ty, row, y);
            // SAFETY: out has stride >= r1 - r0 across m tokens.
            unsafe {
                *out.add(t * out_stride + ri) = v;
            }
        }
    }
}

pub fn matmul_q8_1_raw_m1_slice(
    ty: GgmlType,
    raw_mat: &[u8],
    k_cols: usize,
    r0: usize,
    r1: usize,
    y: &[BlockQ8_1],
    out: &mut [f32],
) {
    assert_eq!(out.len(), r1 - r0);
    assert_eq!(k_cols, y.len() * QK8_1);
    let row_bytes = ty.nbytes(k_cols).unwrap();
    for (i, r) in (r0..r1).enumerate() {
        let row = &raw_mat[r * row_bytes..(r + 1) * row_bytes];
        out[i] = dot_row_q8_1_scalar(ty, row, y);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_q8_1_raw_packed_ptr(
    ty: GgmlType,
    raw_mat: &[u8],
    k_cols: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8_1,
    m: usize,
    out: *mut f32,
    out_stride: usize,
) {
    let nb = k_cols / QK8_1;
    let row_bytes = ty.nbytes(k_cols).unwrap();
    for (ri, r) in (r0..r1).enumerate() {
        let row = &raw_mat[r * row_bytes..(r + 1) * row_bytes];
        for t in 0..m {
            // SAFETY: y_packed holds m * nb contiguous BlockQ8_1 entries.
            let y = unsafe { core::slice::from_raw_parts(y_packed.add(t * nb), nb) };
            let v = dot_row_q8_1_scalar(ty, row, y);
            // SAFETY: out has stride >= r1 - r0 across m tokens.
            unsafe {
                *out.add(t * out_stride + ri) = v;
            }
        }
    }
}

pub fn matmul_q8k_r4_m1_slice(
    ty: GgmlType,
    r4_ptr: *const u8,
    k_cols: usize,
    r0: usize,
    r1: usize,
    y: &[BlockQ8K],
    out: &mut [f32],
) {
    assert_eq!(out.len(), r1 - r0);
    matmul_q8k_r4_packed_ptr(
        ty,
        r4_ptr,
        k_cols,
        r0,
        r1,
        y.as_ptr(),
        1,
        out.as_mut_ptr(),
        out.len(),
    );
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_q8k_r4_packed_ptr(
    ty: GgmlType,
    r4_ptr: *const u8,
    k_cols: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8K,
    m: usize,
    out: *mut f32,
    out_stride: usize,
) {
    assert_eq!(k_cols % QK_K, 0);
    assert_eq!(r0 % 4, 0);
    assert_eq!(r1 % 4, 0);
    assert!(m >= 1 && m <= MAX_PACKED_M);
    let nb = k_cols / QK_K;

    #[cfg(target_arch = "x86_64")]
    if has_cascadelake_vnni() {
        // SAFETY: AVX-512 F/BW/VL/DQ/VNNI/F16C verified at runtime; pointers valid for r0..r1 and m*nb.
        unsafe {
            match ty {
                GgmlType::IQ3_S => {
                    avx512::dispatch_iq3_s_r4_vnni(
                        r4_ptr as *const BlockIq3SR4,
                        nb,
                        r0,
                        r1,
                        y_packed,
                        m,
                        out,
                        out_stride,
                    );
                    return;
                }
                GgmlType::IQ4_XS => {
                    avx512::dispatch_iq4_xs_r4_vnni(
                        r4_ptr as *const BlockIq4XsR4,
                        nb,
                        r0,
                        r1,
                        y_packed,
                        m,
                        out,
                        out_stride,
                    );
                    return;
                }
                GgmlType::IQ3_XXS => {
                    avx512::dispatch_iq3_xxs_r4_vnni(
                        r4_ptr as *const BlockIq3XxsR4,
                        nb,
                        r0,
                        r1,
                        y_packed,
                        m,
                        out,
                        out_stride,
                    );
                    return;
                }
                GgmlType::IQ2_S => {
                    avx512::dispatch_iq2_s_r4_vnni(
                        r4_ptr as *const BlockIq2SR4,
                        nb,
                        r0,
                        r1,
                        y_packed,
                        m,
                        out,
                        out_stride,
                    );
                    return;
                }
                GgmlType::IQ2_XS => {
                    avx512::dispatch_iq2_xs_r4_vnni(
                        r4_ptr as *const BlockIq2XsR4,
                        nb,
                        r0,
                        r1,
                        y_packed,
                        m,
                        out,
                        out_stride,
                    );
                    return;
                }
                GgmlType::IQ2_XXS => {
                    avx512::dispatch_iq2_xxs_r4_vnni(
                        r4_ptr as *const BlockIq2XxsR4,
                        nb,
                        r0,
                        r1,
                        y_packed,
                        m,
                        out,
                        out_stride,
                    );
                    return;
                }
                GgmlType::IQ1_M => {
                    avx512::dispatch_iq1_m_r4_vnni(
                        r4_ptr as *const BlockIq1MR4,
                        nb,
                        r0,
                        r1,
                        y_packed,
                        m,
                        out,
                        out_stride,
                    );
                    return;
                }
                _ => {}
            }
        }
    }

    match ty {
        GgmlType::IQ1_M => {
            matmul_iq1_m_r4_scalar(r4_ptr as *const BlockIq1MR4, nb, r0, r1, y_packed, m, out, out_stride)
        }
        GgmlType::IQ2_XXS => {
            matmul_iq2_xxs_r4_scalar(r4_ptr as *const BlockIq2XxsR4, nb, r0, r1, y_packed, m, out, out_stride)
        }
        GgmlType::IQ2_XS => {
            matmul_iq2_xs_r4_scalar(r4_ptr as *const BlockIq2XsR4, nb, r0, r1, y_packed, m, out, out_stride)
        }
        GgmlType::IQ2_S => {
            matmul_iq2_s_r4_scalar(r4_ptr as *const BlockIq2SR4, nb, r0, r1, y_packed, m, out, out_stride)
        }
        GgmlType::IQ3_XXS => {
            matmul_iq3_xxs_r4_scalar(r4_ptr as *const BlockIq3XxsR4, nb, r0, r1, y_packed, m, out, out_stride)
        }
        GgmlType::IQ3_S => {
            matmul_iq3_s_r4_scalar(r4_ptr as *const BlockIq3SR4, nb, r0, r1, y_packed, m, out, out_stride)
        }
        GgmlType::IQ4_XS => {
            matmul_iq4_xs_r4_scalar(r4_ptr as *const BlockIq4XsR4, nb, r0, r1, y_packed, m, out, out_stride)
        }
        other => panic!("matmul_q8k_r4 unsupported type {other:?}"),
    }
}

pub fn matmul_q8_1_r4_m1_slice(
    ty: GgmlType,
    r4_ptr: *const u8,
    k_cols: usize,
    r0: usize,
    r1: usize,
    y: &[BlockQ8_1],
    out: &mut [f32],
) {
    assert_eq!(out.len(), r1 - r0);
    matmul_q8_1_r4_packed_ptr(
        ty,
        r4_ptr,
        k_cols,
        r0,
        r1,
        y.as_ptr(),
        1,
        out.as_mut_ptr(),
        out.len(),
    );
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_q8_1_r4_packed_ptr(
    ty: GgmlType,
    r4_ptr: *const u8,
    k_cols: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8_1,
    m: usize,
    out: *mut f32,
    out_stride: usize,
) {
    assert_eq!(r0 % 4, 0);
    assert_eq!(r1 % 4, 0);
    assert!(m >= 1 && m <= MAX_PACKED_M);

    #[cfg(target_arch = "x86_64")]
    if has_cascadelake_vnni() {
        // SAFETY: AVX-512 F/BW/VL/DQ/VNNI/F16C verified at runtime; pointers valid for r0..r1 and m.
        unsafe {
            match ty {
                GgmlType::IQ4_NL => {
                    assert_eq!(k_cols % (QK4_NL * 2), 0);
                    let nb_pair = k_cols / (QK4_NL * 2);
                    avx512::dispatch_iq4_nl_r4_vnni(
                        r4_ptr as *const BlockIq4NlR4,
                        nb_pair,
                        r0,
                        r1,
                        y_packed,
                        m,
                        out,
                        out_stride,
                    );
                    return;
                }
                GgmlType::Q2_0 => {
                    assert_eq!(k_cols % QK2_0, 0);
                    let nb = k_cols / QK2_0;
                    avx512::dispatch_q2_0_r4_vnni(
                        r4_ptr as *const BlockQ20R4,
                        nb,
                        r0,
                        r1,
                        y_packed,
                        m,
                        out,
                        out_stride,
                    );
                    return;
                }
                _ => {}
            }
        }
    }

    match ty {
        GgmlType::IQ4_NL => {
            assert_eq!(k_cols % (QK4_NL * 2), 0);
            let nb_pair = k_cols / (QK4_NL * 2);
            matmul_iq4_nl_r4_scalar(r4_ptr as *const BlockIq4NlR4, nb_pair, r0, r1, y_packed, m, out, out_stride);
        }
        GgmlType::Q2_0 => {
            assert_eq!(k_cols % QK2_0, 0);
            let nb = k_cols / QK2_0;
            matmul_q2_0_r4_scalar(r4_ptr as *const BlockQ20R4, nb, r0, r1, y_packed, m, out, out_stride);
        }
        other => panic!("matmul_q8_1_r4 unsupported type {other:?}"),
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use core::arch::asm;
    use core::arch::x86_64::*;
    use core::sync::atomic::{AtomicBool, Ordering};

    use crate::quants::{BlockQ8K, BlockQ8_1, IQ1M_DELTA, QK8_1};
    use crate::repack_r4::{
        BlockIq1MR4, BlockIq2SR4, BlockIq2XsR4, BlockIq2XxsR4, BlockIq3SR4, BlockIq3XxsR4,
        BlockIq4NlR4, BlockIq4XsR4, BlockQ20R4,
    };
    use crate::tables::{
        IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KVALUES_IQ4NL_ABS,
    };

    const KVALUES_IQ4NL_P128: [u8; 16] = [
        1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241,
    ];

    #[inline]
    #[target_feature(enable = "bmi2")]
    unsafe fn ksigns8(v: u64) -> u64 {
        let b = _pdep_u64(v, 0x7f7f_7f7f_7f7f_7f7f);
        let mut p = b ^ (b >> 4);
        p ^= p >> 2;
        p ^= p >> 1;
        b | ((p & 0x0101_0101_0101_0101) << 7)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn sc4_u8_shuf_mask() -> __m512i {
        const M: [u8; 64] = [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
            3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
        ];
        _mm512_loadu_si512(M.as_ptr() as *const __m512i)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn pack_sc4_u8(s0: u8, s1: u8, s2: u8, s3: u8, shuf: __m512i) -> __m512i {
        let packed =
            (s0 as u32) | ((s1 as u32) << 8) | ((s2 as u32) << 16) | ((s3 as u32) << 24);
        _mm512_shuffle_epi8(_mm512_set1_epi32(packed as i32), shuf)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma")]
    pub unsafe fn router_q4_dot_q8_1_range_vnni(
        rq: &[u8],
        rs: &[f32],
        x_q8: &[BlockQ8_1],
        n_embd: usize,
        n_expert: usize,
        n_tok: usize,
        e0: usize,
        e1: usize,
        logits_out: *mut f32,
        stop: &AtomicBool,
    ) {
        let nb = n_embd / QK8_1;
        let nb_pair = nb / 2;
        let row_bytes = n_embd / 2;
        let zero = _mm512_setzero_si512();
        let mask0f = _mm_set1_epi8(0x0f);
        let rq_ptr = rq.as_ptr();
        let rs_ptr = rs.as_ptr();
        let xq_ptr = x_q8.as_ptr();
        let mut t0 = 0usize;
        while t0 < n_tok {
            let m = (n_tok - t0).min(8);
            for e in e0..e1 {
                if stop.load(Ordering::Relaxed) {
                    return;
                }
                let r_q = rq_ptr.add(e * row_bytes);
                let r_s = rs_ptr.add(e * nb);
                let mut acc = [_mm256_setzero_ps(); 8];
                let mut corr = [0.0f32; 8];
                for bp in 0..nb_pair {
                    let w_u8 = unpack64_iq4_nibbles(r_q.add(bp * 32), r_q.add(bp * 32 + 16), mask0f);
                    let sw0 = *r_s.add(bp * 2);
                    let sw1 = *r_s.add(bp * 2 + 1);
                    for lt in 0..m {
                        let y0 = &*xq_ptr.add((t0 + lt) * nb + bp * 2);
                        let y1 = &*xq_ptr.add((t0 + lt) * nb + bp * 2 + 1);
                        let lo = _mm256_loadu_si256(y0.qs.as_ptr() as *const __m256i);
                        let hi = _mm256_loadu_si256(y1.qs.as_ptr() as *const __m256i);
                        let q64 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
                        let dp = dpbusd_epi32(zero, w_u8, q64);
                        let d_lo = _mm512_castsi512_si256(dp);
                        let d_hi = _mm512_extracti64x4_epi64::<1>(dp);
                        acc[lt] = _mm256_fmadd_ps(
                            _mm256_set1_ps(sw0 * y0.d),
                            _mm256_cvtepi32_ps(d_lo),
                            acc[lt],
                        );
                        acc[lt] = _mm256_fmadd_ps(
                            _mm256_set1_ps(sw1 * y1.d),
                            _mm256_cvtepi32_ps(d_hi),
                            acc[lt],
                        );
                        corr[lt] += sw0 * y0.hx + sw1 * y1.hx;
                    }
                }
                for lt in 0..m {
                    *logits_out.add((t0 + lt) * n_expert + e) =
                        hsum_ps_256(acc[lt]) - 8.0 * corr[lt];
                }
            }
            t0 += m;
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vnni")]
    unsafe fn dpbusd_epi32(mut acc: __m512i, u8_w: __m512i, i8_x: __m512i) -> __m512i {
        asm!(
            "vpdpbusd {acc}, {a}, {b}",
            acc = inout(zmm_reg) acc,
            a = in(zmm_reg) u8_w,
            b = in(zmm_reg) i8_x,
            options(pure, nomem, nostack, preserves_flags)
        );
        acc
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vnni")]
    unsafe fn dpwssd_epi32(mut acc: __m512i, p16: __m512i, sc16: __m512i) -> __m512i {
        asm!(
            "vpdpwssd {acc}, {a}, {b}",
            acc = inout(zmm_reg) acc,
            a = in(zmm_reg) p16,
            b = in(zmm_reg) sc16,
            options(pure, nomem, nostack, preserves_flags)
        );
        acc
    }

    #[inline]
    #[target_feature(enable = "avx,f16c")]
    unsafe fn cvt_f16x4_m128(d: &[u16; 4]) -> __m128 {
        let raw = core::ptr::read_unaligned(d.as_ptr() as *const i64);
        _mm_cvtph_ps(_mm_cvtsi64_si128(raw))
    }

    #[inline]
    #[target_feature(enable = "avx,f16c")]
    unsafe fn cvt_f16x4_f32(d: &[u16; 4]) -> [f32; 4] {
        let vf = cvt_f16x4_m128(d);
        let mut out = [0.0f32; 4];
        _mm_storeu_ps(out.as_mut_ptr(), vf);
        out
    }

    #[inline]
    #[target_feature(enable = "avx,f16c")]
    unsafe fn cvt_f16_scalar(h: u16) -> f32 {
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)))
    }

    #[inline]
    #[target_feature(enable = "sse")]
    unsafe fn prefetch_blk<const BYTES: usize>(ptr: *const u8) {
        let mut off = 0usize;
        while off < BYTES {
            _mm_prefetch(ptr.add(off) as *const i8, _MM_HINT_T1);
            off += 64;
        }
    }

    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn hsum_ps_256(v: __m256) -> f32 {
        let s128 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s64 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
        let s32 = _mm_add_ss(s64, _mm_shuffle_ps::<1>(s64, s64));
        _mm_cvtss_f32(s32)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx2,ssse3")]
    unsafe fn hsum_4x_epi32_128_to_m128(
        a0: __m128i,
        a1: __m128i,
        a2: __m128i,
        a3: __m128i,
    ) -> __m128i {
        let c01 = _mm_hadd_epi32(a0, a1);
        let c23 = _mm_hadd_epi32(a2, a3);
        _mm_hadd_epi32(c01, c23)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx2,ssse3")]
    unsafe fn hsum_4x_epi32_256_to_m128(
        v0: __m256i,
        v1: __m256i,
        v2: __m256i,
        v3: __m256i,
    ) -> __m128i {
        let b0 = _mm_add_epi32(_mm256_castsi256_si128(v0), _mm256_extracti128_si256::<1>(v0));
        let b1 = _mm_add_epi32(_mm256_castsi256_si128(v1), _mm256_extracti128_si256::<1>(v1));
        let b2 = _mm_add_epi32(_mm256_castsi256_si128(v2), _mm256_extracti128_si256::<1>(v2));
        let b3 = _mm_add_epi32(_mm256_castsi256_si128(v3), _mm256_extracti128_si256::<1>(v3));
        hsum_4x_epi32_128_to_m128(b0, b1, b2, b3)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx2,ssse3")]
    unsafe fn hsum_4x_epi32_to_m128(
        s0: __m512i,
        s1: __m512i,
        s2: __m512i,
        s3: __m512i,
    ) -> __m128i {
        let a0 = _mm256_add_epi32(_mm512_castsi512_si256(s0), _mm512_extracti64x4_epi64::<1>(s0));
        let a1 = _mm256_add_epi32(_mm512_castsi512_si256(s1), _mm512_extracti64x4_epi64::<1>(s1));
        let a2 = _mm256_add_epi32(_mm512_castsi512_si256(s2), _mm512_extracti64x4_epi64::<1>(s2));
        let a3 = _mm256_add_epi32(_mm512_castsi512_si256(s3), _mm512_extracti64x4_epi64::<1>(s3));
        let b0 = _mm_add_epi32(_mm256_castsi256_si128(a0), _mm256_extracti128_si256::<1>(a0));
        let b1 = _mm_add_epi32(_mm256_castsi256_si128(a1), _mm256_extracti128_si256::<1>(a1));
        let b2 = _mm_add_epi32(_mm256_castsi256_si128(a2), _mm256_extracti128_si256::<1>(a2));
        let b3 = _mm_add_epi32(_mm256_castsi256_si128(a3), _mm256_extracti128_si256::<1>(a3));
        let c01 = _mm_hadd_epi32(b0, b1);
        let c23 = _mm_hadd_epi32(b2, b3);
        _mm_hadd_epi32(c01, c23)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn sc4_perm_idx() -> __m512i {
        _mm512_set_epi16(
            3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0,
            0, 0, 0,
        )
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn pack_sc2_i16(s0: i16, s1: i16) -> __m512i {
        _mm512_mask_set1_epi16(_mm512_set1_epi16(s0), 0xffff_0000, s1)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn pack_sc4_i16(s0: i16, s1: i16, s2: i16, s3: i16, sc_idx: __m512i) -> __m512i {
        let packed = (s0 as u16 as u64)
            | ((s1 as u16 as u64) << 16)
            | ((s2 as u16 as u64) << 32)
            | ((s3 as u16 as u64) << 48);
        _mm512_permutexvar_epi16(sc_idx, _mm512_set1_epi64(packed as i64))
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn unpack64_iq4_nibbles(qs0: *const u8, qs1: *const u8, mask0f: __m128i) -> __m512i {
        let q0 = _mm_loadu_si128(qs0 as *const __m128i);
        let q1 = _mm_loadu_si128(qs1 as *const __m128i);
        let lo0 = _mm_and_si128(q0, mask0f);
        let hi0 = _mm_and_si128(_mm_srli_epi16(q0, 4), mask0f);
        let lo1 = _mm_and_si128(q1, mask0f);
        let hi1 = _mm_and_si128(_mm_srli_epi16(q1, 4), mask0f);
        let z0 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo0), hi0);
        let z1 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo1), hi1);
        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(z0), z1)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn unpack64_q2_0(
        qs: *const u8,
        idx_lo: __m512i,
        idx_hi: __m512i,
        sh: __m512i,
        m3: __m512i,
    ) -> __m512i {
        let packed = _mm_loadu_si128(qs as *const __m128i);
        let q = _mm512_cvtepu16_epi64(packed);
        let lo32 = _mm512_cvtepi16_epi8(_mm512_and_si512(
            _mm512_srlv_epi16(_mm512_permutexvar_epi16(idx_lo, q), sh),
            m3,
        ));
        let hi32 = _mm512_cvtepi16_epi8(_mm512_and_si512(
            _mm512_srlv_epi16(_mm512_permutexvar_epi16(idx_hi, q), sh),
            m3,
        ));
        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo32), hi32)
    }

    #[target_feature(enable = "avx512f,avx512dq,fma")]
    pub unsafe fn swiglu_inplace_avx512(gate: &mut [f32], up: &[f32]) {
        let n = gate.len();
        let gp = gate.as_mut_ptr();
        let up_p = up.as_ptr();
        let zero = _mm512_setzero_ps();
        let one = _mm512_set1_ps(1.0f32);
        let neg_zero = _mm512_set1_ps(-0.0f32);
        let log2e = _mm512_set1_ps(1.4426950408889634f32);
        let ln2_hi = _mm512_set1_ps(0.693359375f32);
        let ln2_lo = _mm512_set1_ps(-2.12194440e-4f32);
        let c2 = _mm512_set1_ps(0.5f32);
        let c3 = _mm512_set1_ps(0.16666667f32);
        let c4 = _mm512_set1_ps(0.041666668f32);
        let c5 = _mm512_set1_ps(0.008333334f32);
        let c6 = _mm512_set1_ps(0.0013888889f32);
        let lo_clamp = _mm512_set1_ps(-88.0f32);
        let hi_clamp = _mm512_set1_ps(88.0f32);

        let mut i = 0usize;
        while i + 16 <= n {
            let x = _mm512_loadu_ps(gp.add(i));
            let u = _mm512_loadu_ps(up_p.add(i));
            let nx = _mm512_xor_ps(x, neg_zero);
            let z = _mm512_min_ps(_mm512_max_ps(nx, lo_clamp), hi_clamp);
            let k = _mm512_roundscale_ps::<0x08>(_mm512_mul_ps(z, log2e));
            let r = _mm512_fnmadd_ps(k, ln2_lo, _mm512_fnmadd_ps(k, ln2_hi, z));
            let mut p = _mm512_fmadd_ps(c6, r, c5);
            p = _mm512_fmadd_ps(p, r, c4);
            p = _mm512_fmadd_ps(p, r, c3);
            p = _mm512_fmadd_ps(p, r, c2);
            p = _mm512_fmadd_ps(p, r, one);
            p = _mm512_fmadd_ps(p, r, one);
            let exp_nx = _mm512_scalef_ps(p, k);
            let denom = _mm512_add_ps(one, exp_nx);
            let xu = _mm512_mul_ps(x, u);
            let mut y = _mm512_div_ps(xu, denom);
            let tiny_m = _mm512_cmp_ps_mask(x, lo_clamp, _CMP_LT_OQ);
            y = _mm512_mask_blend_ps(tiny_m, y, zero);
            let big_m = _mm512_cmp_ps_mask(x, hi_clamp, _CMP_GT_OQ);
            y = _mm512_mask_blend_ps(big_m, y, xu);
            _mm512_storeu_ps(gp.add(i), y);
            i += 16;
        }
        while i < n {
            let gv = *gp.add(i);
            *gp.add(i) = (gv / (1.0f32 + (-gv).exp())) * *up_p.add(i);
            i += 1;
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn scale_copy_f32_avx512(dst: &mut [f32], src: &[f32], scale: f32) {
        let n = dst.len();
        let vs = _mm512_set1_ps(scale);
        let mut i = 0usize;
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        while i + 16 <= n {
            _mm512_storeu_ps(dp.add(i), _mm512_mul_ps(_mm512_loadu_ps(sp.add(i)), vs));
            i += 16;
        }
        while i < n {
            *dp.add(i) = *sp.add(i) * scale;
            i += 1;
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn scale_inplace_f32_avx512(dst: &mut [f32], scale: f32) {
        let n = dst.len();
        let vs = _mm512_set1_ps(scale);
        let mut i = 0usize;
        let dp = dst.as_mut_ptr();
        while i + 16 <= n {
            _mm512_storeu_ps(dp.add(i), _mm512_mul_ps(_mm512_loadu_ps(dp.add(i)), vs));
            i += 16;
        }
        while i < n {
            *dp.add(i) *= scale;
            i += 1;
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn fmadd_scaled_f32_avx512(dst: &mut [f32], src: &[f32], scale: f32) {
        let n = dst.len();
        let vs = _mm512_set1_ps(scale);
        let mut i = 0usize;
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        while i + 16 <= n {
            let vd = _mm512_loadu_ps(dp.add(i));
            let vsrc = _mm512_loadu_ps(sp.add(i));
            _mm512_storeu_ps(dp.add(i), _mm512_fmadd_ps(vsrc, vs, vd));
            i += 16;
        }
        while i < n {
            let d = dp.add(i);
            *d = (*sp.add(i)).mul_add(scale, *d);
            i += 1;
        }
    }

    macro_rules! fence_row_ptr {
        (@128 $prev:expr, $ptr:expr) => {{
            let mut p = $ptr;
            core::arch::asm!(
                "/* {0} {1} */",
                in(zmm_reg) _mm512_castps128_ps512($prev),
                inout(reg) p,
                options(nomem, nostack, preserves_flags),
            );
            p
        }};
        ($prev:expr, $ptr:expr) => {{
            let mut p = $ptr;
            core::arch::asm!(
                "/* {0} {1} */",
                in(zmm_reg) _mm512_castps256_ps512($prev),
                inout(reg) p,
                options(nomem, nostack, preserves_flags),
            );
            p
        }};
        ($prev:expr, $ptr:expr, $qp:expr) => {{
            let mut p = $ptr;
            let mut q = $qp;
            core::arch::asm!(
                "/* {0} {1} {2} */",
                in(zmm_reg) _mm512_castps256_ps512($prev),
                inout(reg) p,
                inout(reg) q,
                options(nomem, nostack, preserves_flags),
            );
            (p, q)
        }};
    }

    macro_rules! dispatch_q8k_p2_gather {
        ($fn_name:ident, $blk:ty, $m1:ident, $m2:ident, $m3:ident, $m4:ident, $m6:ident, $m8:ident) => {
            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,bmi2,ssse3,fma,f16c")]
            pub unsafe fn $fn_name(
                r4: *const $blk,
                nb: usize,
                r0: usize,
                r1: usize,
                y_packed: *const BlockQ8K,
                m: usize,
                out: *mut f32,
                out_stride: usize,
            ) {
                if super::use_cpu_gather() {
                    dispatch_q8k_p2_gather!(@inner true, r4, nb, r0, r1, y_packed, m, out, out_stride, $m1, $m2, $m3, $m4, $m6, $m8);
                } else {
                    dispatch_q8k_p2_gather!(@inner false, r4, nb, r0, r1, y_packed, m, out, out_stride, $m1, $m2, $m3, $m4, $m6, $m8);
                }
            }
        };
        (@inner $g:expr, $r4:expr, $nb:expr, $r0:expr, $r1:expr, $yp:expr, $m:expr, $out:expr, $ost:expr, $m1:ident, $m2:ident, $m3:ident, $m4:ident, $m6:ident, $m8:ident) => {
            match $m {
                1 => $m1::<$g>($r4, $nb, $r0, $r1, $yp, $out, $ost),
                2 => $m2::<$g>($r4, $nb, $r0, $r1, $yp, $out, $ost),
                3 => $m3::<$g>($r4, $nb, $r0, $r1, $yp, $out, $ost),
                4 => $m4::<$g>($r4, $nb, $r0, $r1, $yp, $out, $ost),
                6 => $m6::<$g>($r4, $nb, $r0, $r1, $yp, $out, $ost),
                8 => $m8::<$g>($r4, $nb, $r0, $r1, $yp, $out, $ost),
                _ => {
                    let mut rb = $r0;
                    while rb < $r1 {
                        let re = (rb + 64).min($r1);
                        let mut to = 0usize;
                        while to < $m {
                            let rem = $m - to;
                            let yp = $yp.add(to * $nb);
                            let op = $out.add(to * $ost + (rb - $r0));
                            if rem >= 8 {
                                $m8::<$g>($r4, $nb, rb, re, yp, op, $ost);
                                to += 8;
                            } else if rem == 6 {
                                $m6::<$g>($r4, $nb, rb, re, yp, op, $ost);
                                to += 6;
                            } else if rem >= 4 {
                                $m4::<$g>($r4, $nb, rb, re, yp, op, $ost);
                                to += 4;
                            } else if rem == 3 {
                                $m3::<$g>($r4, $nb, rb, re, yp, op, $ost);
                                to += 3;
                            } else if rem >= 2 {
                                $m2::<$g>($r4, $nb, rb, re, yp, op, $ost);
                                to += 2;
                            } else {
                                $m1::<$g>($r4, $nb, rb, re, yp, op, $ost);
                                to += 1;
                            }
                        }
                        rb = re;
                    }
                }
            }
        };
    }

    macro_rules! dispatch_q8k_p2 {
        ($fn_name:ident, $blk:ty, $m1:ident, $m2:ident, $m3:ident, $m4:ident, $m6:ident, $m8:ident) => {
            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
            pub unsafe fn $fn_name(
                r4: *const $blk,
                nb: usize,
                r0: usize,
                r1: usize,
                y_packed: *const BlockQ8K,
                m: usize,
                out: *mut f32,
                out_stride: usize,
            ) {
                match m {
                    1 => $m1(r4, nb, r0, r1, y_packed, out, out_stride),
                    2 => $m2(r4, nb, r0, r1, y_packed, out, out_stride),
                    3 => $m3(r4, nb, r0, r1, y_packed, out, out_stride),
                    4 => $m4(r4, nb, r0, r1, y_packed, out, out_stride),
                    6 => $m6(r4, nb, r0, r1, y_packed, out, out_stride),
                    8 => $m8(r4, nb, r0, r1, y_packed, out, out_stride),
                    _ => {
                        let mut rb = r0;
                        while rb < r1 {
                            let re = (rb + 64).min(r1);
                            let mut to = 0usize;
                            while to < m {
                                let rem = m - to;
                                let yp = y_packed.add(to * nb);
                                let op = out.add(to * out_stride + (rb - r0));
                                if rem >= 8 {
                                    $m8(r4, nb, rb, re, yp, op, out_stride);
                                    to += 8;
                                } else if rem == 6 {
                                    $m6(r4, nb, rb, re, yp, op, out_stride);
                                    to += 6;
                                } else if rem >= 4 {
                                    $m4(r4, nb, rb, re, yp, op, out_stride);
                                    to += 4;
                                } else if rem == 3 {
                                    $m3(r4, nb, rb, re, yp, op, out_stride);
                                    to += 3;
                                } else if rem >= 2 {
                                    $m2(r4, nb, rb, re, yp, op, out_stride);
                                    to += 2;
                                } else {
                                    $m1(r4, nb, rb, re, yp, op, out_stride);
                                    to += 1;
                                }
                            }
                            rb = re;
                        }
                    }
                }
            }
        };
    }

    macro_rules! impl_signed_grid_q8k {
        ($disp:ident, $blk:ty, $pf_dist:expr, $scale_mul:expr, $decode_qtr:ident, $m1:ident, $m2:ident, $m3:ident, $m4:ident, $m6:ident, $m8:ident) => {
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,bmi2,ssse3,fma,f16c")]
            unsafe fn $m1<const GATHER: bool>(
                r4: *const $blk,
                nb: usize,
                r0: usize,
                r1: usize,
                y_packed: *const BlockQ8K,
                out: *mut f32,
                _out_stride: usize,
            ) {
                if nb == 0 {
                    return;
                }
                const BLK_BYTES: usize = core::mem::size_of::<$blk>();
                let zero = _mm512_setzero_si512();
                let sc_idx = sc4_perm_idx();
                let end_blk = (r1 / 4) * nb;

                for rg in (r0 / 4)..(r1 / 4) {
                    let mut acc0 = _mm256_setzero_ps();
                    let mut acc1 = _mm256_setzero_ps();
                    let mut acc2 = _mm256_setzero_ps();
                    let mut acc3 = _mm256_setzero_ps();
                    let rg_base = rg * nb;
                    for b in 0..nb {
                        let idx = rg_base + b;
                        if idx + $pf_dist < end_blk {
                            prefetch_blk::<BLK_BYTES>(r4.add(idx + $pf_dist) as *const u8);
                        }
                        let blk = &*r4.add(idx);
                        let d_arr = cvt_f16x4_f32(&blk.d);
                        let yb = &*y_packed.add(b);
                        let dy = yb.d * ($scale_mul);
                        let qp = yb.qs.as_ptr() as *const __m512i;
                        macro_rules! row_step {
                            ($blk_r:expr, $qp_r:expr, $r:expr, $acc:ident) => {
                                let (w0, m0, sc0) = $decode_qtr::<GATHER>($blk_r, $r, 0, sc_idx);
                                let q0 = _mm512_loadu_si512($qp_r);
                                let p0 = _mm512_maddubs_epi16(w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                                let mut sumi0 = dpwssd_epi32(zero, p0, sc0);

                                let mut bq1 = $blk_r as *const $blk;
                                let mut qq1 = $qp_r;
                                if !GATHER {
                                    core::arch::asm!("/* {0} {1} */", inout(reg) bq1, inout(reg) qq1, options(nomem, nostack, preserves_flags));
                                }
                                let (w1, m1, sc1) = $decode_qtr::<GATHER>(&*bq1, $r, 1, sc_idx);
                                let q1 = _mm512_loadu_si512(qq1.add(1));
                                let p1 = _mm512_maddubs_epi16(w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                                let mut sumi1 = dpwssd_epi32(zero, p1, sc1);

                                let mut bq2 = bq1;
                                let mut qq2 = qq1;
                                if !GATHER {
                                    core::arch::asm!("/* {0} {1} */", inout(reg) bq2, inout(reg) qq2, options(nomem, nostack, preserves_flags));
                                }
                                let (w2, m2, sc2) = $decode_qtr::<GATHER>(&*bq2, $r, 2, sc_idx);
                                let q2 = _mm512_loadu_si512(qq2.add(2));
                                let p2 = _mm512_maddubs_epi16(w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                                sumi0 = dpwssd_epi32(sumi0, p2, sc2);

                                let mut bq3 = bq2;
                                let mut qq3 = qq2;
                                if !GATHER {
                                    core::arch::asm!("/* {0} {1} */", inout(reg) bq3, inout(reg) qq3, options(nomem, nostack, preserves_flags));
                                }
                                let (w3, m3, sc3) = $decode_qtr::<GATHER>(&*bq3, $r, 3, sc_idx);
                                let q3 = _mm512_loadu_si512(qq3.add(3));
                                let p3 = _mm512_maddubs_epi16(w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                                sumi1 = dpwssd_epi32(sumi1, p3, sc3);

                                let s512 = _mm512_add_epi32(sumi0, sumi1);
                                let s256 = _mm256_add_epi32(
                                    _mm512_castsi512_si256(s512),
                                    _mm512_extracti64x4_epi64::<1>(s512),
                                );
                                $acc = _mm256_fmadd_ps(
                                    _mm256_set1_ps(d_arr[$r] * dy),
                                    _mm256_cvtepi32_ps(s256),
                                    $acc,
                                );
                            };
                        }
                        row_step!(blk, qp, 0, acc0);
                        let (blk1, qp1) = fence_row_ptr!(acc0, blk as *const $blk, qp);
                        row_step!(&*blk1, qp1, 1, acc1);
                        let (blk2, qp2) = fence_row_ptr!(acc1, blk as *const $blk, qp);
                        row_step!(&*blk2, qp2, 2, acc2);
                        let (blk3, qp3) = fence_row_ptr!(acc2, blk as *const $blk, qp);
                        row_step!(&*blk3, qp3, 3, acc3);
                    }
                    let row_base = rg * 4 - r0;
                    *out.add(row_base) = hsum_ps_256(acc0);
                    *out.add(row_base + 1) = hsum_ps_256(acc1);
                    *out.add(row_base + 2) = hsum_ps_256(acc2);
                    *out.add(row_base + 3) = hsum_ps_256(acc3);
                }
            }

            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,bmi2,ssse3,fma,f16c")]
            unsafe fn $m2<const GATHER: bool>(
                r4: *const $blk,
                nb: usize,
                r0: usize,
                r1: usize,
                y_packed: *const BlockQ8K,
                out: *mut f32,
                out_stride: usize,
            ) {
                if nb == 0 {
                    return;
                }
                const BLK_BYTES: usize = core::mem::size_of::<$blk>();
                let zero = _mm512_setzero_si512();
                let sc_idx = sc4_perm_idx();
                let end_blk = (r1 / 4) * nb;

                for rg in (r0 / 4)..(r1 / 4) {
                    let mut a00 = _mm256_setzero_ps();
                    let mut a01 = _mm256_setzero_ps();
                    let mut a02 = _mm256_setzero_ps();
                    let mut a03 = _mm256_setzero_ps();
                    let mut a10 = _mm256_setzero_ps();
                    let mut a11 = _mm256_setzero_ps();
                    let mut a12 = _mm256_setzero_ps();
                    let mut a13 = _mm256_setzero_ps();
                    let rg_base = rg * nb;
                    for b in 0..nb {
                        let idx = rg_base + b;
                        if idx + $pf_dist < end_blk {
                            prefetch_blk::<BLK_BYTES>(r4.add(idx + $pf_dist) as *const u8);
                        }
                        let blk = &*r4.add(idx);
                        let d_arr = cvt_f16x4_f32(&blk.d);
                        let y0 = &*y_packed.add(b);
                        let y1 = &*y_packed.add(nb + b);
                        let dy0 = y0.d * ($scale_mul);
                        let dy1 = y1.d * ($scale_mul);
                        let p0 = y0.qs.as_ptr() as *const __m512i;
                        let p1 = y1.qs.as_ptr() as *const __m512i;
                        macro_rules! row_step_m2 {
                            ($r:expr, $x0:ident, $x1:ident) => {
                                let mut s0a = zero;
                                let mut s0b = zero;
                                let mut s1a = zero;
                                let mut s1b = zero;
                                macro_rules! step_p {
                                    ($p:expr, $sa:ident, $sb:ident) => {
                                        let (w, m, sc16) = $decode_qtr::<GATHER>(blk, $r, $p, sc_idx);
                                        let q0 = _mm512_loadu_si512(p0.add($p));
                                        let q1 = _mm512_loadu_si512(p1.add($p));
                                        let t0 = _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q0, m, zero, q0));
                                        let t1 = _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q1, m, zero, q1));
                                        $sa = dpwssd_epi32($sa, t0, sc16);
                                        $sb = dpwssd_epi32($sb, t1, sc16);
                                    };
                                }
                                step_p!(0, s0a, s1a);
                                step_p!(1, s0b, s1b);
                                step_p!(2, s0a, s1a);
                                step_p!(3, s0b, s1b);
                                let u0 = _mm512_add_epi32(s0a, s0b);
                                let u1 = _mm512_add_epi32(s1a, s1b);
                                let v0 = _mm256_add_epi32(
                                    _mm512_castsi512_si256(u0),
                                    _mm512_extracti64x4_epi64::<1>(u0),
                                );
                                let v1 = _mm256_add_epi32(
                                    _mm512_castsi512_si256(u1),
                                    _mm512_extracti64x4_epi64::<1>(u1),
                                );
                                let dr = d_arr[$r];
                                $x0 = _mm256_fmadd_ps(_mm256_set1_ps(dr * dy0), _mm256_cvtepi32_ps(v0), $x0);
                                $x1 = _mm256_fmadd_ps(_mm256_set1_ps(dr * dy1), _mm256_cvtepi32_ps(v1), $x1);
                            };
                        }
                        row_step_m2!(0, a00, a10);
                        row_step_m2!(1, a01, a11);
                        row_step_m2!(2, a02, a12);
                        row_step_m2!(3, a03, a13);
                    }
                    let row_base = rg * 4 - r0;
                    *out.add(row_base) = hsum_ps_256(a00);
                    *out.add(row_base + 1) = hsum_ps_256(a01);
                    *out.add(row_base + 2) = hsum_ps_256(a02);
                    *out.add(row_base + 3) = hsum_ps_256(a03);
                    *out.add(out_stride + row_base) = hsum_ps_256(a10);
                    *out.add(out_stride + row_base + 1) = hsum_ps_256(a11);
                    *out.add(out_stride + row_base + 2) = hsum_ps_256(a12);
                    *out.add(out_stride + row_base + 3) = hsum_ps_256(a13);
                }
            }

            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,bmi2,ssse3,fma,f16c")]
            unsafe fn $m3<const GATHER: bool>(
                r4: *const $blk,
                nb: usize,
                r0: usize,
                r1: usize,
                y_packed: *const BlockQ8K,
                out: *mut f32,
                out_stride: usize,
            ) {
                if nb == 0 {
                    return;
                }
                const BLK_BYTES: usize = core::mem::size_of::<$blk>();
                let zero = _mm512_setzero_si512();
                let sc_idx = sc4_perm_idx();
                let end_blk = (r1 / 4) * nb;

                for rg in (r0 / 4)..(r1 / 4) {
                    let mut acc0 = _mm_setzero_ps();
                    let mut acc1 = _mm_setzero_ps();
                    let mut acc2 = _mm_setzero_ps();
                    let mut acc3 = _mm_setzero_ps();
                    let rg_base = rg * nb;
                    for b in 0..nb {
                        let idx = rg_base + b;
                        if idx + $pf_dist < end_blk {
                            prefetch_blk::<BLK_BYTES>(r4.add(idx + $pf_dist) as *const u8);
                        }
                        let blk = &*r4.add(idx);
                        let d_arr = cvt_f16x4_f32(&blk.d);
                        let y0 = &*y_packed.add(b);
                        let y1 = &*y_packed.add(nb + b);
                        let y2 = &*y_packed.add(2 * nb + b);
                        let dy = _mm_mul_ps(
                            _mm_set1_ps($scale_mul),
                            _mm_setr_ps(y0.d, y1.d, y2.d, 0.0),
                        );
                        let p0 = y0.qs.as_ptr() as *const __m512i;
                        let p1 = y1.qs.as_ptr() as *const __m512i;
                        let p2 = y2.qs.as_ptr() as *const __m512i;
                        macro_rules! row_step_m3 {
                            ($blk_r:expr, $r:expr, $acc:ident) => {
                                let mut s0 = zero;
                                let mut s1 = zero;
                                let mut s2 = zero;
                                for p in 0..4 {
                                    let (w, m, sc16) = $decode_qtr::<GATHER>($blk_r, $r, p, sc_idx);
                                    let q0 = _mm512_loadu_si512(p0.add(p));
                                    s0 = dpwssd_epi32(s0, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q0, m, zero, q0)), sc16);
                                    let q1 = _mm512_loadu_si512(p1.add(p));
                                    s1 = dpwssd_epi32(s1, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q1, m, zero, q1)), sc16);
                                    let q2 = _mm512_loadu_si512(p2.add(p));
                                    s2 = dpwssd_epi32(s2, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q2, m, zero, q2)), sc16);
                                }
                                let sum_v = hsum_4x_epi32_to_m128(s0, s1, s2, zero);
                                $acc = _mm_fmadd_ps(
                                    _mm_mul_ps(_mm_set1_ps(d_arr[$r]), dy),
                                    _mm_cvtepi32_ps(sum_v),
                                    $acc,
                                );
                            };
                        }
                        row_step_m3!(blk, 0, acc0);
                        let blk1 = &*fence_row_ptr!(@128 acc0, blk as *const $blk);
                        row_step_m3!(blk1, 1, acc1);
                        let blk2 = &*fence_row_ptr!(@128 acc1, blk as *const $blk);
                        row_step_m3!(blk2, 2, acc2);
                        let blk3 = &*fence_row_ptr!(@128 acc2, blk as *const $blk);
                        row_step_m3!(blk3, 3, acc3);
                    }
                    let row_base = rg * 4 - r0;
                    let mut v0 = [0.0f32; 4];
                    let mut v1 = [0.0f32; 4];
                    let mut v2 = [0.0f32; 4];
                    let mut v3 = [0.0f32; 4];
                    _mm_storeu_ps(v0.as_mut_ptr(), acc0);
                    _mm_storeu_ps(v1.as_mut_ptr(), acc1);
                    _mm_storeu_ps(v2.as_mut_ptr(), acc2);
                    _mm_storeu_ps(v3.as_mut_ptr(), acc3);
                    for t in 0..3 {
                        *out.add(t * out_stride + row_base) = v0[t];
                        *out.add(t * out_stride + row_base + 1) = v1[t];
                        *out.add(t * out_stride + row_base + 2) = v2[t];
                        *out.add(t * out_stride + row_base + 3) = v3[t];
                    }
                }
            }

            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,bmi2,ssse3,fma,f16c")]
            unsafe fn $m4<const GATHER: bool>(
                r4: *const $blk,
                nb: usize,
                r0: usize,
                r1: usize,
                y_packed: *const BlockQ8K,
                out: *mut f32,
                out_stride: usize,
            ) {
                if nb == 0 {
                    return;
                }
                const BLK_BYTES: usize = core::mem::size_of::<$blk>();
                let zero = _mm512_setzero_si512();
                let sc_idx = sc4_perm_idx();
                let end_blk = (r1 / 4) * nb;

                for rg in (r0 / 4)..(r1 / 4) {
                    let mut acc0 = _mm_setzero_ps();
                    let mut acc1 = _mm_setzero_ps();
                    let mut acc2 = _mm_setzero_ps();
                    let mut acc3 = _mm_setzero_ps();
                    let rg_base = rg * nb;
                    for b in 0..nb {
                        let idx = rg_base + b;
                        if idx + $pf_dist < end_blk {
                            prefetch_blk::<BLK_BYTES>(r4.add(idx + $pf_dist) as *const u8);
                        }
                        let blk = &*r4.add(idx);
                        let d_arr = cvt_f16x4_f32(&blk.d);
                        let y0 = &*y_packed.add(b);
                        let y1 = &*y_packed.add(nb + b);
                        let y2 = &*y_packed.add(2 * nb + b);
                        let y3 = &*y_packed.add(3 * nb + b);
                        let dy = _mm_mul_ps(
                            _mm_set1_ps($scale_mul),
                            _mm_setr_ps(y0.d, y1.d, y2.d, y3.d),
                        );
                        let p0 = y0.qs.as_ptr() as *const __m512i;
                        let p1 = y1.qs.as_ptr() as *const __m512i;
                        let p2 = y2.qs.as_ptr() as *const __m512i;
                        let p3 = y3.qs.as_ptr() as *const __m512i;
                        macro_rules! row_step_m4 {
                            ($blk_r:expr, $r:expr, $acc:ident) => {
                                let mut s0 = zero;
                                let mut s1 = zero;
                                let mut s2 = zero;
                                let mut s3 = zero;
                                for p in 0..4 {
                                    let (w, m, sc16) = $decode_qtr::<GATHER>($blk_r, $r, p, sc_idx);
                                    let q0 = _mm512_loadu_si512(p0.add(p));
                                    s0 = dpwssd_epi32(s0, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q0, m, zero, q0)), sc16);
                                    let q1 = _mm512_loadu_si512(p1.add(p));
                                    s1 = dpwssd_epi32(s1, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q1, m, zero, q1)), sc16);
                                    let q2 = _mm512_loadu_si512(p2.add(p));
                                    s2 = dpwssd_epi32(s2, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q2, m, zero, q2)), sc16);
                                    let q3 = _mm512_loadu_si512(p3.add(p));
                                    s3 = dpwssd_epi32(s3, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q3, m, zero, q3)), sc16);
                                }
                                let sum_v = hsum_4x_epi32_to_m128(s0, s1, s2, s3);
                                $acc = _mm_fmadd_ps(
                                    _mm_mul_ps(_mm_set1_ps(d_arr[$r]), dy),
                                    _mm_cvtepi32_ps(sum_v),
                                    $acc,
                                );
                            };
                        }
                        row_step_m4!(blk, 0, acc0);
                        let blk1 = &*fence_row_ptr!(@128 acc0, blk as *const $blk);
                        row_step_m4!(blk1, 1, acc1);
                        let blk2 = &*fence_row_ptr!(@128 acc1, blk as *const $blk);
                        row_step_m4!(blk2, 2, acc2);
                        let blk3 = &*fence_row_ptr!(@128 acc2, blk as *const $blk);
                        row_step_m4!(blk3, 3, acc3);
                    }
                    let row_base = rg * 4 - r0;
                    let mut v0 = [0.0f32; 4];
                    let mut v1 = [0.0f32; 4];
                    let mut v2 = [0.0f32; 4];
                    let mut v3 = [0.0f32; 4];
                    _mm_storeu_ps(v0.as_mut_ptr(), acc0);
                    _mm_storeu_ps(v1.as_mut_ptr(), acc1);
                    _mm_storeu_ps(v2.as_mut_ptr(), acc2);
                    _mm_storeu_ps(v3.as_mut_ptr(), acc3);
                    for t in 0..4 {
                        *out.add(t * out_stride + row_base) = v0[t];
                        *out.add(t * out_stride + row_base + 1) = v1[t];
                        *out.add(t * out_stride + row_base + 2) = v2[t];
                        *out.add(t * out_stride + row_base + 3) = v3[t];
                    }
                }
            }

            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,bmi2,ssse3,fma,f16c")]
            unsafe fn $m6<const GATHER: bool>(
                r4: *const $blk,
                nb: usize,
                r0: usize,
                r1: usize,
                y_packed: *const BlockQ8K,
                out: *mut f32,
                out_stride: usize,
            ) {
                if nb == 0 {
                    return;
                }
                const BLK_BYTES: usize = core::mem::size_of::<$blk>();
                let zero = _mm512_setzero_si512();
                let sc_idx = sc4_perm_idx();
                let end_blk = (r1 / 4) * nb;

                for rg in (r0 / 4)..(r1 / 4) {
                    let mut acc0 = _mm256_setzero_ps();
                    let mut acc1 = _mm256_setzero_ps();
                    let mut acc2 = _mm256_setzero_ps();
                    let mut acc3 = _mm256_setzero_ps();
                    let rg_base = rg * nb;
                    for b in 0..nb {
                        let idx = rg_base + b;
                        if idx + $pf_dist < end_blk {
                            prefetch_blk::<BLK_BYTES>(r4.add(idx + $pf_dist) as *const u8);
                        }
                        let blk = &*r4.add(idx);
                        let d_arr = cvt_f16x4_f32(&blk.d);
                        let dy = _mm256_mul_ps(
                            _mm256_set1_ps($scale_mul),
                            _mm256_setr_ps(
                                (*y_packed.add(b)).d,
                                (*y_packed.add(nb + b)).d,
                                (*y_packed.add(2 * nb + b)).d,
                                (*y_packed.add(3 * nb + b)).d,
                                (*y_packed.add(4 * nb + b)).d,
                                (*y_packed.add(5 * nb + b)).d,
                                0.0,
                                0.0,
                            ),
                        );
                        let ps = [
                            (*y_packed.add(b)).qs.as_ptr() as *const __m512i,
                            (*y_packed.add(nb + b)).qs.as_ptr() as *const __m512i,
                            (*y_packed.add(2 * nb + b)).qs.as_ptr() as *const __m512i,
                            (*y_packed.add(3 * nb + b)).qs.as_ptr() as *const __m512i,
                            (*y_packed.add(4 * nb + b)).qs.as_ptr() as *const __m512i,
                            (*y_packed.add(5 * nb + b)).qs.as_ptr() as *const __m512i,
                        ];
                        macro_rules! row_step_m6 {
                            ($blk_r:expr, $r:expr, $acc:ident) => {
                                let mut s0 = zero;
                                let mut s1 = zero;
                                let mut s2 = zero;
                                let mut s3 = zero;
                                let mut s4 = zero;
                                let mut s5 = zero;
                                for p in 0..4 {
                                    let (w, m, sc16) = $decode_qtr::<GATHER>($blk_r, $r, p, sc_idx);
                                    let q0 = _mm512_loadu_si512(ps[0].add(p));
                                    s0 = dpwssd_epi32(s0, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q0, m, zero, q0)), sc16);
                                    let q1 = _mm512_loadu_si512(ps[1].add(p));
                                    s1 = dpwssd_epi32(s1, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q1, m, zero, q1)), sc16);
                                    let q2 = _mm512_loadu_si512(ps[2].add(p));
                                    s2 = dpwssd_epi32(s2, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q2, m, zero, q2)), sc16);
                                    let q3 = _mm512_loadu_si512(ps[3].add(p));
                                    s3 = dpwssd_epi32(s3, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q3, m, zero, q3)), sc16);
                                    let q4 = _mm512_loadu_si512(ps[4].add(p));
                                    s4 = dpwssd_epi32(s4, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q4, m, zero, q4)), sc16);
                                    let q5 = _mm512_loadu_si512(ps[5].add(p));
                                    s5 = dpwssd_epi32(s5, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q5, m, zero, q5)), sc16);
                                }
                                let lo = hsum_4x_epi32_to_m128(s0, s1, s2, s3);
                                let hi = hsum_4x_epi32_to_m128(s4, s5, zero, zero);
                                let sum_v = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
                                $acc = _mm256_fmadd_ps(
                                    _mm256_mul_ps(_mm256_set1_ps(d_arr[$r]), dy),
                                    _mm256_cvtepi32_ps(sum_v),
                                    $acc,
                                );
                            };
                        }
                        row_step_m6!(blk, 0, acc0);
                        let blk1 = &*fence_row_ptr!(acc0, blk as *const $blk);
                        row_step_m6!(blk1, 1, acc1);
                        let blk2 = &*fence_row_ptr!(acc1, blk as *const $blk);
                        row_step_m6!(blk2, 2, acc2);
                        let blk3 = &*fence_row_ptr!(acc2, blk as *const $blk);
                        row_step_m6!(blk3, 3, acc3);
                    }
                    let row_base = rg * 4 - r0;
                    let mut v0 = [0.0f32; 8];
                    let mut v1 = [0.0f32; 8];
                    let mut v2 = [0.0f32; 8];
                    let mut v3 = [0.0f32; 8];
                    _mm256_storeu_ps(v0.as_mut_ptr(), acc0);
                    _mm256_storeu_ps(v1.as_mut_ptr(), acc1);
                    _mm256_storeu_ps(v2.as_mut_ptr(), acc2);
                    _mm256_storeu_ps(v3.as_mut_ptr(), acc3);
                    for t in 0..6 {
                        *out.add(t * out_stride + row_base) = v0[t];
                        *out.add(t * out_stride + row_base + 1) = v1[t];
                        *out.add(t * out_stride + row_base + 2) = v2[t];
                        *out.add(t * out_stride + row_base + 3) = v3[t];
                    }
                }
            }

            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,bmi2,ssse3,fma,f16c")]
            unsafe fn $m8<const GATHER: bool>(
                r4: *const $blk,
                nb: usize,
                r0: usize,
                r1: usize,
                y_packed: *const BlockQ8K,
                out: *mut f32,
                out_stride: usize,
            ) {
                if nb == 0 {
                    return;
                }
                const BLK_BYTES: usize = core::mem::size_of::<$blk>();
                let zero = _mm512_setzero_si512();
                let sc_idx = sc4_perm_idx();
                let end_blk = (r1 / 4) * nb;

                for rg in (r0 / 4)..(r1 / 4) {
                    let mut acc0 = _mm256_setzero_ps();
                    let mut acc1 = _mm256_setzero_ps();
                    let mut acc2 = _mm256_setzero_ps();
                    let mut acc3 = _mm256_setzero_ps();
                    let rg_base = rg * nb;
                    for b in 0..nb {
                        let idx = rg_base + b;
                        if idx + $pf_dist < end_blk {
                            prefetch_blk::<BLK_BYTES>(r4.add(idx + $pf_dist) as *const u8);
                        }
                        let blk = &*r4.add(idx);
                        let d_arr = cvt_f16x4_f32(&blk.d);
                        let dy = _mm256_mul_ps(
                            _mm256_set1_ps($scale_mul),
                            _mm256_setr_ps(
                                (*y_packed.add(b)).d,
                                (*y_packed.add(nb + b)).d,
                                (*y_packed.add(2 * nb + b)).d,
                                (*y_packed.add(3 * nb + b)).d,
                                (*y_packed.add(4 * nb + b)).d,
                                (*y_packed.add(5 * nb + b)).d,
                                (*y_packed.add(6 * nb + b)).d,
                                (*y_packed.add(7 * nb + b)).d,
                            ),
                        );
                        let ps = [
                            (*y_packed.add(b)).qs.as_ptr() as *const __m512i,
                            (*y_packed.add(nb + b)).qs.as_ptr() as *const __m512i,
                            (*y_packed.add(2 * nb + b)).qs.as_ptr() as *const __m512i,
                            (*y_packed.add(3 * nb + b)).qs.as_ptr() as *const __m512i,
                            (*y_packed.add(4 * nb + b)).qs.as_ptr() as *const __m512i,
                            (*y_packed.add(5 * nb + b)).qs.as_ptr() as *const __m512i,
                            (*y_packed.add(6 * nb + b)).qs.as_ptr() as *const __m512i,
                            (*y_packed.add(7 * nb + b)).qs.as_ptr() as *const __m512i,
                        ];
                        macro_rules! row_step_m8 {
                            ($blk_r:expr, $r:expr, $acc:ident) => {
                                let mut s0 = zero;
                                let mut s1 = zero;
                                let mut s2 = zero;
                                let mut s3 = zero;
                                let mut s4 = zero;
                                let mut s5 = zero;
                                let mut s6 = zero;
                                let mut s7 = zero;
                                for p in 0..4 {
                                    let (w, m, sc16) = $decode_qtr::<GATHER>($blk_r, $r, p, sc_idx);
                                    let q0 = _mm512_loadu_si512(ps[0].add(p));
                                    s0 = dpwssd_epi32(s0, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q0, m, zero, q0)), sc16);
                                    let q1 = _mm512_loadu_si512(ps[1].add(p));
                                    s1 = dpwssd_epi32(s1, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q1, m, zero, q1)), sc16);
                                    let q2 = _mm512_loadu_si512(ps[2].add(p));
                                    s2 = dpwssd_epi32(s2, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q2, m, zero, q2)), sc16);
                                    let q3 = _mm512_loadu_si512(ps[3].add(p));
                                    s3 = dpwssd_epi32(s3, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q3, m, zero, q3)), sc16);
                                    let q4 = _mm512_loadu_si512(ps[4].add(p));
                                    s4 = dpwssd_epi32(s4, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q4, m, zero, q4)), sc16);
                                    let q5 = _mm512_loadu_si512(ps[5].add(p));
                                    s5 = dpwssd_epi32(s5, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q5, m, zero, q5)), sc16);
                                    let q6 = _mm512_loadu_si512(ps[6].add(p));
                                    s6 = dpwssd_epi32(s6, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q6, m, zero, q6)), sc16);
                                    let q7 = _mm512_loadu_si512(ps[7].add(p));
                                    s7 = dpwssd_epi32(s7, _mm512_maddubs_epi16(w, _mm512_mask_sub_epi8(q7, m, zero, q7)), sc16);
                                }
                                let lo = hsum_4x_epi32_to_m128(s0, s1, s2, s3);
                                let hi = hsum_4x_epi32_to_m128(s4, s5, s6, s7);
                                let sum_v = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
                                $acc = _mm256_fmadd_ps(
                                    _mm256_mul_ps(_mm256_set1_ps(d_arr[$r]), dy),
                                    _mm256_cvtepi32_ps(sum_v),
                                    $acc,
                                );
                            };
                        }
                        row_step_m8!(blk, 0, acc0);
                        let blk1 = &*fence_row_ptr!(acc0, blk as *const $blk);
                        row_step_m8!(blk1, 1, acc1);
                        let blk2 = &*fence_row_ptr!(acc1, blk as *const $blk);
                        row_step_m8!(blk2, 2, acc2);
                        let blk3 = &*fence_row_ptr!(acc2, blk as *const $blk);
                        row_step_m8!(blk3, 3, acc3);
                    }
                    let row_base = rg * 4 - r0;
                    let mut v0 = [0.0f32; 8];
                    let mut v1 = [0.0f32; 8];
                    let mut v2 = [0.0f32; 8];
                    let mut v3 = [0.0f32; 8];
                    _mm256_storeu_ps(v0.as_mut_ptr(), acc0);
                    _mm256_storeu_ps(v1.as_mut_ptr(), acc1);
                    _mm256_storeu_ps(v2.as_mut_ptr(), acc2);
                    _mm256_storeu_ps(v3.as_mut_ptr(), acc3);
                    for t in 0..8 {
                        *out.add(t * out_stride + row_base) = v0[t];
                        *out.add(t * out_stride + row_base + 1) = v1[t];
                        *out.add(t * out_stride + row_base + 2) = v2[t];
                        *out.add(t * out_stride + row_base + 3) = v3[t];
                    }
                }
            }

            dispatch_q8k_p2_gather!($disp, $blk, $m1, $m2, $m3, $m4, $m6, $m8);
        };
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    unsafe fn decode_iq3_s_qtr<const GATHER: bool>(
        blk: &BlockIq3SR4,
        r: usize,
        p: usize,
        _sc_idx: __m512i,
    ) -> (__m512i, u64, __m512i) {
        let qs = blk.qs[r].as_ptr().add(p * 16);
        let qh = &blk.qh[r];
        let sg = blk.signs[r].as_ptr().add(p * 8);
        let sc_b = blk.sc[r][p];
        let w = if GATHER {
            let v_256 = _mm512_set1_epi32(256);
            let grid_ptr = IQ3S_GRID.as_ptr() as *const i32;
            let i0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(qs as *const __m128i));
            let h0 = u16::from_le_bytes([qh[p * 2], qh[p * 2 + 1]]);
            _mm512_i32gather_epi32::<4>(_mm512_mask_add_epi32(i0, h0, i0, v_256), grid_ptr)
        } else {
            let h0 = qh[p * 2] as usize;
            let h1 = qh[p * 2 + 1] as usize;
            let lo = _mm256_setr_epi32(
                IQ3S_GRID[*qs.add(0) as usize | ((h0 << 8) & 256)] as i32,
                IQ3S_GRID[*qs.add(1) as usize | ((h0 << 7) & 256)] as i32,
                IQ3S_GRID[*qs.add(2) as usize | ((h0 << 6) & 256)] as i32,
                IQ3S_GRID[*qs.add(3) as usize | ((h0 << 5) & 256)] as i32,
                IQ3S_GRID[*qs.add(4) as usize | ((h0 << 4) & 256)] as i32,
                IQ3S_GRID[*qs.add(5) as usize | ((h0 << 3) & 256)] as i32,
                IQ3S_GRID[*qs.add(6) as usize | ((h0 << 2) & 256)] as i32,
                IQ3S_GRID[*qs.add(7) as usize | ((h0 << 1) & 256)] as i32,
            );
            let hi = _mm256_setr_epi32(
                IQ3S_GRID[*qs.add(8) as usize | ((h1 << 8) & 256)] as i32,
                IQ3S_GRID[*qs.add(9) as usize | ((h1 << 7) & 256)] as i32,
                IQ3S_GRID[*qs.add(10) as usize | ((h1 << 6) & 256)] as i32,
                IQ3S_GRID[*qs.add(11) as usize | ((h1 << 5) & 256)] as i32,
                IQ3S_GRID[*qs.add(12) as usize | ((h1 << 4) & 256)] as i32,
                IQ3S_GRID[*qs.add(13) as usize | ((h1 << 3) & 256)] as i32,
                IQ3S_GRID[*qs.add(14) as usize | ((h1 << 2) & 256)] as i32,
                IQ3S_GRID[*qs.add(15) as usize | ((h1 << 1) & 256)] as i32,
            );
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
        };
        let m = core::ptr::read_unaligned(sg as *const u64);
        let sc16 = pack_sc2_i16((1 + 2 * (sc_b & 15)) as i16, (1 + 2 * (sc_b >> 4)) as i16);
        (w, m, sc16)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    unsafe fn decode_iq3_xxs_qtr<const GATHER: bool>(
        blk: &BlockIq3XxsR4,
        r: usize,
        p: usize,
        _sc_idx: __m512i,
    ) -> (__m512i, u64, __m512i) {
        let qs = blk.qs[r].as_ptr().add(p * 16);
        let sg = blk.signs[r].as_ptr().add(p * 8);
        let sc_b = blk.sc[r][p];
        let w = if GATHER {
            let grid_ptr = IQ3XXS_GRID.as_ptr() as *const i32;
            _mm512_i32gather_epi32::<4>(
                _mm512_cvtepu8_epi32(_mm_loadu_si128(qs as *const __m128i)),
                grid_ptr,
            )
        } else {
            let lo = _mm256_setr_epi32(
                IQ3XXS_GRID[*qs.add(0) as usize] as i32,
                IQ3XXS_GRID[*qs.add(1) as usize] as i32,
                IQ3XXS_GRID[*qs.add(2) as usize] as i32,
                IQ3XXS_GRID[*qs.add(3) as usize] as i32,
                IQ3XXS_GRID[*qs.add(4) as usize] as i32,
                IQ3XXS_GRID[*qs.add(5) as usize] as i32,
                IQ3XXS_GRID[*qs.add(6) as usize] as i32,
                IQ3XXS_GRID[*qs.add(7) as usize] as i32,
            );
            let hi = _mm256_setr_epi32(
                IQ3XXS_GRID[*qs.add(8) as usize] as i32,
                IQ3XXS_GRID[*qs.add(9) as usize] as i32,
                IQ3XXS_GRID[*qs.add(10) as usize] as i32,
                IQ3XXS_GRID[*qs.add(11) as usize] as i32,
                IQ3XXS_GRID[*qs.add(12) as usize] as i32,
                IQ3XXS_GRID[*qs.add(13) as usize] as i32,
                IQ3XXS_GRID[*qs.add(14) as usize] as i32,
                IQ3XXS_GRID[*qs.add(15) as usize] as i32,
            );
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
        };
        let m = core::ptr::read_unaligned(sg as *const u64);
        let sc16 = pack_sc2_i16((1 + 2 * (sc_b & 15)) as i16, (1 + 2 * (sc_b >> 4)) as i16);
        (w, m, sc16)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,bmi2")]
    unsafe fn decode_iq2_s_qtr<const GATHER: bool>(
        blk: &BlockIq2SR4,
        r: usize,
        p: usize,
        sc_idx: __m512i,
    ) -> (__m512i, u64, __m512i) {
        let qs = blk.qs[r].as_ptr().add(8 * p);
        let qh = &blk.qh[r];
        let sg = blk.signs[r].as_ptr().add(8 * p);
        let q0 = core::ptr::read_unaligned(qs as *const u32) as u64;
        let q1 = core::ptr::read_unaligned(qs.add(4) as *const u32) as u64;
        let h0 = qh[2 * p] as u64;
        let h1 = qh[2 * p + 1] as u64;
        let i_lo = _pdep_u64(q0, 0x00ff_00ff_00ff_00ff) | _pdep_u64(h0, 0x0300_0300_0300_0300);
        let i_hi = _pdep_u64(q1, 0x00ff_00ff_00ff_00ff) | _pdep_u64(h1, 0x0300_0300_0300_0300);
        let w = if GATHER {
            let grid_ptr = IQ2S_GRID.as_ptr() as *const i64;
            let idx = _mm256_cvtepu16_epi32(_mm_set_epi64x(i_hi as i64, i_lo as i64));
            _mm512_i32gather_epi64::<8>(idx, grid_ptr)
        } else {
            let lo = _mm256_setr_epi64x(
                IQ2S_GRID[(i_lo & 0x3ff) as usize] as i64,
                IQ2S_GRID[((i_lo >> 16) & 0x3ff) as usize] as i64,
                IQ2S_GRID[((i_lo >> 32) & 0x3ff) as usize] as i64,
                IQ2S_GRID[((i_lo >> 48) & 0x3ff) as usize] as i64,
            );
            let hi = _mm256_setr_epi64x(
                IQ2S_GRID[(i_hi & 0x3ff) as usize] as i64,
                IQ2S_GRID[((i_hi >> 16) & 0x3ff) as usize] as i64,
                IQ2S_GRID[((i_hi >> 32) & 0x3ff) as usize] as i64,
                IQ2S_GRID[((i_hi >> 48) & 0x3ff) as usize] as i64,
            );
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
        };
        let m = core::ptr::read_unaligned(sg as *const u64);
        let sc0 = blk.sc[r][2 * p];
        let sc1 = blk.sc[r][2 * p + 1];
        let sc16 = pack_sc4_i16(
            (2 * (sc0 & 15) + 1) as i16,
            (2 * (sc0 >> 4) + 1) as i16,
            (2 * (sc1 & 15) + 1) as i16,
            (2 * (sc1 >> 4) + 1) as i16,
            sc_idx,
        );
        (w, m, sc16)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,bmi2")]
    unsafe fn decode_iq2_xs_qtr<const GATHER: bool>(
        blk: &BlockIq2XsR4,
        r: usize,
        p: usize,
        sc_idx: __m512i,
    ) -> (__m512i, u64, __m512i) {
        let ptr = blk.qs[r].as_ptr().add(16 * p);
        let w0 = core::ptr::read_unaligned(ptr as *const u64);
        let w1 = core::ptr::read_unaligned(ptr.add(8) as *const u64);
        let w = if GATHER {
            let grid_ptr = IQ2XS_GRID.as_ptr() as *const i64;
            let m511 = _mm256_set1_epi32(511);
            let raw = _mm_loadu_si128(ptr as *const __m128i);
            let idx = _mm256_and_si256(_mm256_cvtepu16_epi32(raw), m511);
            _mm512_i32gather_epi64::<8>(idx, grid_ptr)
        } else {
            let lo = _mm256_setr_epi64x(
                IQ2XS_GRID[(w0 & 511) as usize] as i64,
                IQ2XS_GRID[((w0 >> 16) & 511) as usize] as i64,
                IQ2XS_GRID[((w0 >> 32) & 511) as usize] as i64,
                IQ2XS_GRID[((w0 >> 48) & 511) as usize] as i64,
            );
            let hi = _mm256_setr_epi64x(
                IQ2XS_GRID[(w1 & 511) as usize] as i64,
                IQ2XS_GRID[((w1 >> 16) & 511) as usize] as i64,
                IQ2XS_GRID[((w1 >> 32) & 511) as usize] as i64,
                IQ2XS_GRID[((w1 >> 48) & 511) as usize] as i64,
            );
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
        };
        let s_lo = _pext_u64(w0, 0xfe00_fe00_fe00_fe00);
        let s_hi = _pext_u64(w1, 0xfe00_fe00_fe00_fe00);
        let s64 = ksigns8(s_lo | (s_hi << 28));
        let sc0 = blk.sc[r][2 * p];
        let sc1 = blk.sc[r][2 * p + 1];
        let sc16 = pack_sc4_i16(
            (2 * (sc0 & 15) + 1) as i16,
            (2 * (sc0 >> 4) + 1) as i16,
            (2 * (sc1 & 15) + 1) as i16,
            (2 * (sc1 >> 4) + 1) as i16,
            sc_idx,
        );
        (w, s64, sc16)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,bmi2")]
    unsafe fn decode_iq2_xxs_qtr<const GATHER: bool>(
        blk: &BlockIq2XxsR4,
        r: usize,
        p: usize,
        _sc_idx: __m512i,
    ) -> (__m512i, u64, __m512i) {
        let ptr = blk.qs[r].as_ptr().add(16 * p);
        let a0 = core::ptr::read_unaligned(ptr as *const u32);
        let a1 = core::ptr::read_unaligned(ptr.add(4) as *const u32);
        let b0 = core::ptr::read_unaligned(ptr.add(8) as *const u32);
        let b1 = core::ptr::read_unaligned(ptr.add(12) as *const u32);
        let w = if GATHER {
            let grid_ptr = IQ2XXS_GRID.as_ptr() as *const i64;
            let packed = (a0 as u64) | ((b0 as u64) << 32);
            let idx = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(packed as i64));
            _mm512_i32gather_epi64::<8>(idx, grid_ptr)
        } else {
            let lo = _mm256_setr_epi64x(
                IQ2XXS_GRID[(a0 & 255) as usize] as i64,
                IQ2XXS_GRID[((a0 >> 8) & 255) as usize] as i64,
                IQ2XXS_GRID[((a0 >> 16) & 255) as usize] as i64,
                IQ2XXS_GRID[(a0 >> 24) as usize] as i64,
            );
            let hi = _mm256_setr_epi64x(
                IQ2XXS_GRID[(b0 & 255) as usize] as i64,
                IQ2XXS_GRID[((b0 >> 8) & 255) as usize] as i64,
                IQ2XXS_GRID[((b0 >> 16) & 255) as usize] as i64,
                IQ2XXS_GRID[(b0 >> 24) as usize] as i64,
            );
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
        };
        let s64 = ksigns8(((a1 & 0x0fff_ffff) as u64) | (((b1 & 0x0fff_ffff) as u64) << 28));
        let sc16 = pack_sc2_i16((2 * (a1 >> 28) + 1) as i16, (2 * (b1 >> 28) + 1) as i16);
        (w, s64, sc16)
    }

    impl_signed_grid_q8k!(
        dispatch_iq3_s_r4_vnni,
        BlockIq3SR4,
        4,
        1.0f32,
        decode_iq3_s_qtr,
        iq3_s_m1,
        iq3_s_m2,
        iq3_s_m3,
        iq3_s_m4,
        iq3_s_m6,
        iq3_s_m8
    );
    impl_signed_grid_q8k!(
        dispatch_iq3_xxs_r4_vnni,
        BlockIq3XxsR4,
        5,
        0.25f32,
        decode_iq3_xxs_qtr,
        iq3_xxs_m1,
        iq3_xxs_m2,
        iq3_xxs_m3,
        iq3_xxs_m4,
        iq3_xxs_m6,
        iq3_xxs_m8
    );
    impl_signed_grid_q8k!(
        dispatch_iq2_s_r4_vnni,
        BlockIq2SR4,
        6,
        0.125f32,
        decode_iq2_s_qtr,
        iq2_s_m1,
        iq2_s_m2,
        iq2_s_m3,
        iq2_s_m4,
        iq2_s_m6,
        iq2_s_m8
    );
    impl_signed_grid_q8k!(
        dispatch_iq2_xs_r4_vnni,
        BlockIq2XsR4,
        7,
        0.125f32,
        decode_iq2_xs_qtr,
        iq2_xs_m1,
        iq2_xs_m2,
        iq2_xs_m3,
        iq2_xs_m4,
        iq2_xs_m6,
        iq2_xs_m8
    );
    impl_signed_grid_q8k!(
        dispatch_iq2_xxs_r4_vnni,
        BlockIq2XxsR4,
        7,
        0.125f32,
        decode_iq2_xxs_qtr,
        iq2_xxs_m1,
        iq2_xxs_m2,
        iq2_xxs_m3,
        iq2_xxs_m4,
        iq2_xxs_m6,
        iq2_xxs_m8
    );

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,bmi2,ssse3,fma,f16c")]
    pub unsafe fn probe_vpgather_faster() -> bool {
        const NB: usize = 16;
        const RG: usize = 4;
        let mut blks = vec![
            BlockIq3SR4 {
                qs: [[0; 64]; 4],
                signs: [[0; 32]; 4],
                qh: [[0; 8]; 4],
                sc: [[0; 4]; 4],
                d: [0x3c00; 4],
            };
            RG * NB
        ];
        for (i, b) in blks.iter_mut().enumerate() {
            for r in 0..4 {
                for j in 0..64 {
                    b.qs[r][j] = ((i * 13 + r * 31 + j * 7) & 0xff) as u8;
                }
                for j in 0..8 {
                    b.qh[r][j] = ((i + r + j) * 53) as u8;
                }
                for j in 0..32 {
                    b.signs[r][j] = ((i * 3 + r * 11 + j * 17) & 0xff) as u8;
                }
                b.sc[r] = [0x31, 0x52, 0x73, 0x94];
            }
        }
        let mut y = vec![BlockQ8K::default(); NB];
        for (i, yb) in y.iter_mut().enumerate() {
            yb.d = 0.01;
            for j in 0..256 {
                yb.qs[j] = (((i + j) % 251) as i32 - 125) as i8;
            }
        }
        let mut out = [0.0f32; RG * 4];
        for _ in 0..4 {
            iq3_s_m1::<true>(blks.as_ptr(), NB, 0, RG * 4, y.as_ptr(), out.as_mut_ptr(), RG * 4);
            iq3_s_m1::<false>(blks.as_ptr(), NB, 0, RG * 4, y.as_ptr(), out.as_mut_ptr(), RG * 4);
        }
        let iters = 24usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            iq3_s_m1::<true>(
                core::hint::black_box(blks.as_ptr()),
                NB,
                0,
                RG * 4,
                core::hint::black_box(y.as_ptr()),
                out.as_mut_ptr(),
                RG * 4,
            );
        }
        let dt_gather = t0.elapsed();
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            iq3_s_m1::<false>(
                core::hint::black_box(blks.as_ptr()),
                NB,
                0,
                RG * 4,
                core::hint::black_box(y.as_ptr()),
                out.as_mut_ptr(),
                RG * 4,
            );
        }
        let dt_scalar = t1.elapsed();
        let _ = core::hint::black_box(out[0]);
        dt_gather < dt_scalar
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
    unsafe fn iq4_xs_m1(
        r4: *const BlockIq4XsR4,
        nb: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8K,
        out: *mut f32,
        _out_stride: usize,
    ) {
        if nb == 0 {
            return;
        }
        const BLK_BYTES: usize = core::mem::size_of::<BlockIq4XsR4>();
        let zero = _mm512_setzero_si512();
        let mask0f = _mm_set1_epi8(0x0f);
        let v_8 = _mm512_set1_epi8(8);
        let lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL_ABS.as_ptr() as *const __m128i));
        let end_blk = (r1 / 4) * nb;

        for rg in (r0 / 4)..(r1 / 4) {
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            let rg_base = rg * nb;
            for b in 0..nb {
                let idx = rg_base + b;
                if idx + 4 < end_blk {
                    prefetch_blk::<BLK_BYTES>(r4.add(idx + 4) as *const u8);
                }
                let blk = &*r4.add(idx);
                let d_arr = cvt_f16x4_f32(&blk.d);
                let yb = &*y_packed.add(b);
                let dy = yb.d;
                let qp = yb.qs.as_ptr() as *const __m512i;
                let q0 = _mm512_loadu_si512(qp);
                let q1 = _mm512_loadu_si512(qp.add(1));
                let q2 = _mm512_loadu_si512(qp.add(2));
                let q3 = _mm512_loadu_si512(qp.add(3));
                macro_rules! row_step {
                    ($r:expr, $acc:ident) => {
                        let qs = blk.qs[$r].as_ptr();
                        let sc = &blk.sc_i8[$r];
                        let mut sumi0 = zero;
                        let mut sumi1 = zero;
                        macro_rules! step_p {
                            ($p:expr, $qv:expr, $sum:ident) => {
                                let nibs = unpack64_iq4_nibbles(qs.add($p * 32), qs.add($p * 32 + 16), mask0f);
                                let neg_m = _mm512_testn_epi8_mask(nibs, v_8);
                                let w_u8 = _mm512_shuffle_epi8(lut512, nibs);
                                let p16 = _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8($qv, neg_m, zero, $qv));
                                let sc16 = pack_sc2_i16(sc[$p * 2] as i16, sc[$p * 2 + 1] as i16);
                                $sum = dpwssd_epi32($sum, p16, sc16);
                            };
                        }
                        step_p!(0, q0, sumi0);
                        step_p!(1, q1, sumi1);
                        step_p!(2, q2, sumi0);
                        step_p!(3, q3, sumi1);
                        let s512 = _mm512_add_epi32(sumi0, sumi1);
                        let s256 = _mm256_add_epi32(
                            _mm512_castsi512_si256(s512),
                            _mm512_extracti64x4_epi64::<1>(s512),
                        );
                        $acc = _mm256_fmadd_ps(
                            _mm256_set1_ps(d_arr[$r] * dy),
                            _mm256_cvtepi32_ps(s256),
                            $acc,
                        );
                    };
                }
                row_step!(0, acc0);
                row_step!(1, acc1);
                row_step!(2, acc2);
                row_step!(3, acc3);
            }
            let row_base = rg * 4 - r0;
            *out.add(row_base) = hsum_ps_256(acc0);
            *out.add(row_base + 1) = hsum_ps_256(acc1);
            *out.add(row_base + 2) = hsum_ps_256(acc2);
            *out.add(row_base + 3) = hsum_ps_256(acc3);
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
    unsafe fn iq4_xs_m2(
        r4: *const BlockIq4XsR4,
        nb: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8K,
        out: *mut f32,
        out_stride: usize,
    ) {
        if nb == 0 {
            return;
        }
        const BLK_BYTES: usize = core::mem::size_of::<BlockIq4XsR4>();
        let zero = _mm512_setzero_si512();
        let mask0f = _mm_set1_epi8(0x0f);
        let v_8 = _mm512_set1_epi8(8);
        let lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL_ABS.as_ptr() as *const __m128i));
        let end_blk = (r1 / 4) * nb;

        for rg in (r0 / 4)..(r1 / 4) {
            let mut a00 = _mm256_setzero_ps();
            let mut a01 = _mm256_setzero_ps();
            let mut a02 = _mm256_setzero_ps();
            let mut a03 = _mm256_setzero_ps();
            let mut a10 = _mm256_setzero_ps();
            let mut a11 = _mm256_setzero_ps();
            let mut a12 = _mm256_setzero_ps();
            let mut a13 = _mm256_setzero_ps();
            let rg_base = rg * nb;
            for b in 0..nb {
                let idx = rg_base + b;
                if idx + 4 < end_blk {
                    prefetch_blk::<BLK_BYTES>(r4.add(idx + 4) as *const u8);
                }
                let blk = &*r4.add(idx);
                let d_arr = cvt_f16x4_f32(&blk.d);
                let y0 = &*y_packed.add(b);
                let y1 = &*y_packed.add(nb + b);
                let p0 = y0.qs.as_ptr() as *const __m512i;
                let p1 = y1.qs.as_ptr() as *const __m512i;
                macro_rules! row_step_m2 {
                    ($r:expr, $x0:ident, $x1:ident) => {
                        let qs = blk.qs[$r].as_ptr();
                        let sc = &blk.sc_i8[$r];
                        let mut s0a = zero;
                        let mut s0b = zero;
                        let mut s1a = zero;
                        let mut s1b = zero;
                        macro_rules! step_p {
                            ($p:expr, $sa:ident, $sb:ident) => {
                                let nibs = unpack64_iq4_nibbles(qs.add($p * 32), qs.add($p * 32 + 16), mask0f);
                                let neg_m = _mm512_testn_epi8_mask(nibs, v_8);
                                let w_u8 = _mm512_shuffle_epi8(lut512, nibs);
                                let sc16 = pack_sc2_i16(sc[$p * 2] as i16, sc[$p * 2 + 1] as i16);
                                let q0 = _mm512_loadu_si512(p0.add($p));
                                let q1 = _mm512_loadu_si512(p1.add($p));
                                $sa = dpwssd_epi32($sa, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q0, neg_m, zero, q0)), sc16);
                                $sb = dpwssd_epi32($sb, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q1, neg_m, zero, q1)), sc16);
                            };
                        }
                        step_p!(0, s0a, s1a);
                        step_p!(1, s0b, s1b);
                        step_p!(2, s0a, s1a);
                        step_p!(3, s0b, s1b);
                        let u0 = _mm512_add_epi32(s0a, s0b);
                        let u1 = _mm512_add_epi32(s1a, s1b);
                        let v0 = _mm256_add_epi32(_mm512_castsi512_si256(u0), _mm512_extracti64x4_epi64::<1>(u0));
                        let v1 = _mm256_add_epi32(_mm512_castsi512_si256(u1), _mm512_extracti64x4_epi64::<1>(u1));
                        let dr = d_arr[$r];
                        $x0 = _mm256_fmadd_ps(_mm256_set1_ps(dr * y0.d), _mm256_cvtepi32_ps(v0), $x0);
                        $x1 = _mm256_fmadd_ps(_mm256_set1_ps(dr * y1.d), _mm256_cvtepi32_ps(v1), $x1);
                    };
                }
                row_step_m2!(0, a00, a10);
                row_step_m2!(1, a01, a11);
                row_step_m2!(2, a02, a12);
                row_step_m2!(3, a03, a13);
            }
            let row_base = rg * 4 - r0;
            *out.add(row_base) = hsum_ps_256(a00);
            *out.add(row_base + 1) = hsum_ps_256(a01);
            *out.add(row_base + 2) = hsum_ps_256(a02);
            *out.add(row_base + 3) = hsum_ps_256(a03);
            *out.add(out_stride + row_base) = hsum_ps_256(a10);
            *out.add(out_stride + row_base + 1) = hsum_ps_256(a11);
            *out.add(out_stride + row_base + 2) = hsum_ps_256(a12);
            *out.add(out_stride + row_base + 3) = hsum_ps_256(a13);
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
    unsafe fn iq4_xs_m3(
        r4: *const BlockIq4XsR4,
        nb: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8K,
        out: *mut f32,
        out_stride: usize,
    ) {
        if nb == 0 {
            return;
        }
        const BLK_BYTES: usize = core::mem::size_of::<BlockIq4XsR4>();
        let zero = _mm512_setzero_si512();
        let mask0f = _mm_set1_epi8(0x0f);
        let v_8 = _mm512_set1_epi8(8);
        let lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL_ABS.as_ptr() as *const __m128i));
        let end_blk = (r1 / 4) * nb;

        for rg in (r0 / 4)..(r1 / 4) {
            let mut acc0 = _mm_setzero_ps();
            let mut acc1 = _mm_setzero_ps();
            let mut acc2 = _mm_setzero_ps();
            let mut acc3 = _mm_setzero_ps();
            let rg_base = rg * nb;
            for b in 0..nb {
                let idx = rg_base + b;
                if idx + 4 < end_blk {
                    prefetch_blk::<BLK_BYTES>(r4.add(idx + 4) as *const u8);
                }
                let blk = &*r4.add(idx);
                let d_arr = cvt_f16x4_f32(&blk.d);
                let y0 = &*y_packed.add(b);
                let y1 = &*y_packed.add(nb + b);
                let y2 = &*y_packed.add(2 * nb + b);
                let dy = _mm_setr_ps(y0.d, y1.d, y2.d, 0.0);
                let p0 = y0.qs.as_ptr() as *const __m512i;
                let p1 = y1.qs.as_ptr() as *const __m512i;
                let p2 = y2.qs.as_ptr() as *const __m512i;
                macro_rules! row_step_m3 {
                    ($blk_r:expr, $r:expr, $acc:ident) => {
                        let mut qs = $blk_r.qs[$r].as_ptr();
                        let sc = &$blk_r.sc_i8[$r];
                        let mut s0 = zero;
                        let mut s1 = zero;
                        let mut s2 = zero;
                        for p in 0..4 {
                            if p > 0 {
                                core::arch::asm!("/* {0} */", inout(reg) qs, options(nomem, nostack, preserves_flags));
                            }
                            let nibs = unpack64_iq4_nibbles(qs.add(p * 32), qs.add(p * 32 + 16), mask0f);
                            let neg_m = _mm512_testn_epi8_mask(nibs, v_8);
                            let w_u8 = _mm512_shuffle_epi8(lut512, nibs);
                            let sc16 = pack_sc2_i16(sc[p * 2] as i16, sc[p * 2 + 1] as i16);
                            let q0 = _mm512_loadu_si512(p0.add(p));
                            s0 = dpwssd_epi32(s0, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q0, neg_m, zero, q0)), sc16);
                            let q1 = _mm512_loadu_si512(p1.add(p));
                            s1 = dpwssd_epi32(s1, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q1, neg_m, zero, q1)), sc16);
                            let q2 = _mm512_loadu_si512(p2.add(p));
                            s2 = dpwssd_epi32(s2, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q2, neg_m, zero, q2)), sc16);
                        }
                        let sum_v = hsum_4x_epi32_to_m128(s0, s1, s2, zero);
                        $acc = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(d_arr[$r]), dy), _mm_cvtepi32_ps(sum_v), $acc);
                    };
                }
                row_step_m3!(blk, 0, acc0);
                let blk1 = &*fence_row_ptr!(@128 acc0, blk as *const BlockIq4XsR4);
                row_step_m3!(blk1, 1, acc1);
                let blk2 = &*fence_row_ptr!(@128 acc1, blk as *const BlockIq4XsR4);
                row_step_m3!(blk2, 2, acc2);
                let blk3 = &*fence_row_ptr!(@128 acc2, blk as *const BlockIq4XsR4);
                row_step_m3!(blk3, 3, acc3);
            }
            let row_base = rg * 4 - r0;
            let mut v0 = [0.0f32; 4];
            let mut v1 = [0.0f32; 4];
            let mut v2 = [0.0f32; 4];
            let mut v3 = [0.0f32; 4];
            _mm_storeu_ps(v0.as_mut_ptr(), acc0);
            _mm_storeu_ps(v1.as_mut_ptr(), acc1);
            _mm_storeu_ps(v2.as_mut_ptr(), acc2);
            _mm_storeu_ps(v3.as_mut_ptr(), acc3);
            for t in 0..3 {
                *out.add(t * out_stride + row_base) = v0[t];
                *out.add(t * out_stride + row_base + 1) = v1[t];
                *out.add(t * out_stride + row_base + 2) = v2[t];
                *out.add(t * out_stride + row_base + 3) = v3[t];
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
    unsafe fn iq4_xs_m4(
        r4: *const BlockIq4XsR4,
        nb: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8K,
        out: *mut f32,
        out_stride: usize,
    ) {
        if nb == 0 {
            return;
        }
        const BLK_BYTES: usize = core::mem::size_of::<BlockIq4XsR4>();
        let zero = _mm512_setzero_si512();
        let mask0f = _mm_set1_epi8(0x0f);
        let v_8 = _mm512_set1_epi8(8);
        let lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL_ABS.as_ptr() as *const __m128i));
        let end_blk = (r1 / 4) * nb;

        for rg in (r0 / 4)..(r1 / 4) {
            let mut acc0 = _mm_setzero_ps();
            let mut acc1 = _mm_setzero_ps();
            let mut acc2 = _mm_setzero_ps();
            let mut acc3 = _mm_setzero_ps();
            let rg_base = rg * nb;
            for b in 0..nb {
                let idx = rg_base + b;
                if idx + 4 < end_blk {
                    prefetch_blk::<BLK_BYTES>(r4.add(idx + 4) as *const u8);
                }
                let blk = &*r4.add(idx);
                let d_arr = cvt_f16x4_f32(&blk.d);
                let y0 = &*y_packed.add(b);
                let y1 = &*y_packed.add(nb + b);
                let y2 = &*y_packed.add(2 * nb + b);
                let y3 = &*y_packed.add(3 * nb + b);
                let dy = _mm_setr_ps(y0.d, y1.d, y2.d, y3.d);
                let p0 = y0.qs.as_ptr() as *const __m512i;
                let p1 = y1.qs.as_ptr() as *const __m512i;
                let p2 = y2.qs.as_ptr() as *const __m512i;
                let p3 = y3.qs.as_ptr() as *const __m512i;
                macro_rules! row_step_m4 {
                    ($blk_r:expr, $r:expr, $acc:ident) => {
                        let mut qs = $blk_r.qs[$r].as_ptr();
                        let sc = &$blk_r.sc_i8[$r];
                        let mut s0 = zero;
                        let mut s1 = zero;
                        let mut s2 = zero;
                        let mut s3 = zero;
                        for p in 0..4 {
                            if p > 0 {
                                core::arch::asm!("/* {0} */", inout(reg) qs, options(nomem, nostack, preserves_flags));
                            }
                            let nibs = unpack64_iq4_nibbles(qs.add(p * 32), qs.add(p * 32 + 16), mask0f);
                            let neg_m = _mm512_testn_epi8_mask(nibs, v_8);
                            let w_u8 = _mm512_shuffle_epi8(lut512, nibs);
                            let sc16 = pack_sc2_i16(sc[p * 2] as i16, sc[p * 2 + 1] as i16);
                            let q0 = _mm512_loadu_si512(p0.add(p));
                            s0 = dpwssd_epi32(s0, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q0, neg_m, zero, q0)), sc16);
                            let q1 = _mm512_loadu_si512(p1.add(p));
                            s1 = dpwssd_epi32(s1, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q1, neg_m, zero, q1)), sc16);
                            let q2 = _mm512_loadu_si512(p2.add(p));
                            s2 = dpwssd_epi32(s2, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q2, neg_m, zero, q2)), sc16);
                            let q3 = _mm512_loadu_si512(p3.add(p));
                            s3 = dpwssd_epi32(s3, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q3, neg_m, zero, q3)), sc16);
                        }
                        let sum_v = hsum_4x_epi32_to_m128(s0, s1, s2, s3);
                        $acc = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(d_arr[$r]), dy), _mm_cvtepi32_ps(sum_v), $acc);
                    };
                }
                row_step_m4!(blk, 0, acc0);
                let blk1 = &*fence_row_ptr!(@128 acc0, blk as *const BlockIq4XsR4);
                row_step_m4!(blk1, 1, acc1);
                let blk2 = &*fence_row_ptr!(@128 acc1, blk as *const BlockIq4XsR4);
                row_step_m4!(blk2, 2, acc2);
                let blk3 = &*fence_row_ptr!(@128 acc2, blk as *const BlockIq4XsR4);
                row_step_m4!(blk3, 3, acc3);
            }
            let row_base = rg * 4 - r0;
            let mut v0 = [0.0f32; 4];
            let mut v1 = [0.0f32; 4];
            let mut v2 = [0.0f32; 4];
            let mut v3 = [0.0f32; 4];
            _mm_storeu_ps(v0.as_mut_ptr(), acc0);
            _mm_storeu_ps(v1.as_mut_ptr(), acc1);
            _mm_storeu_ps(v2.as_mut_ptr(), acc2);
            _mm_storeu_ps(v3.as_mut_ptr(), acc3);
            for t in 0..4 {
                *out.add(t * out_stride + row_base) = v0[t];
                *out.add(t * out_stride + row_base + 1) = v1[t];
                *out.add(t * out_stride + row_base + 2) = v2[t];
                *out.add(t * out_stride + row_base + 3) = v3[t];
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
    unsafe fn iq4_xs_m6(
        r4: *const BlockIq4XsR4,
        nb: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8K,
        out: *mut f32,
        out_stride: usize,
    ) {
        if nb == 0 {
            return;
        }
        const BLK_BYTES: usize = core::mem::size_of::<BlockIq4XsR4>();
        let zero = _mm512_setzero_si512();
        let mask0f = _mm_set1_epi8(0x0f);
        let v_8 = _mm512_set1_epi8(8);
        let lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL_ABS.as_ptr() as *const __m128i));
        let end_blk = (r1 / 4) * nb;

        for rg in (r0 / 4)..(r1 / 4) {
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            let rg_base = rg * nb;
            for b in 0..nb {
                let idx = rg_base + b;
                if idx + 4 < end_blk {
                    prefetch_blk::<BLK_BYTES>(r4.add(idx + 4) as *const u8);
                }
                let blk = &*r4.add(idx);
                let d_arr = cvt_f16x4_f32(&blk.d);
                let dy = _mm256_setr_ps(
                    (*y_packed.add(b)).d,
                    (*y_packed.add(nb + b)).d,
                    (*y_packed.add(2 * nb + b)).d,
                    (*y_packed.add(3 * nb + b)).d,
                    (*y_packed.add(4 * nb + b)).d,
                    (*y_packed.add(5 * nb + b)).d,
                    0.0,
                    0.0,
                );
                let ps = [
                    (*y_packed.add(b)).qs.as_ptr() as *const __m512i,
                    (*y_packed.add(nb + b)).qs.as_ptr() as *const __m512i,
                    (*y_packed.add(2 * nb + b)).qs.as_ptr() as *const __m512i,
                    (*y_packed.add(3 * nb + b)).qs.as_ptr() as *const __m512i,
                    (*y_packed.add(4 * nb + b)).qs.as_ptr() as *const __m512i,
                    (*y_packed.add(5 * nb + b)).qs.as_ptr() as *const __m512i,
                ];
                macro_rules! row_step_m6 {
                    ($blk_r:expr, $r:expr, $acc:ident) => {
                        let qs = $blk_r.qs[$r].as_ptr();
                        let sc = &$blk_r.sc_i8[$r];
                        let mut s0 = zero;
                        let mut s1 = zero;
                        let mut s2 = zero;
                        let mut s3 = zero;
                        let mut s4 = zero;
                        let mut s5 = zero;
                        for p in 0..4 {
                            let nibs = unpack64_iq4_nibbles(qs.add(p * 32), qs.add(p * 32 + 16), mask0f);
                            let neg_m = _mm512_testn_epi8_mask(nibs, v_8);
                            let w_u8 = _mm512_shuffle_epi8(lut512, nibs);
                            let sc16 = pack_sc2_i16(sc[p * 2] as i16, sc[p * 2 + 1] as i16);
                            let q0 = _mm512_loadu_si512(ps[0].add(p));
                            s0 = dpwssd_epi32(s0, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q0, neg_m, zero, q0)), sc16);
                            let q1 = _mm512_loadu_si512(ps[1].add(p));
                            s1 = dpwssd_epi32(s1, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q1, neg_m, zero, q1)), sc16);
                            let q2 = _mm512_loadu_si512(ps[2].add(p));
                            s2 = dpwssd_epi32(s2, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q2, neg_m, zero, q2)), sc16);
                            let q3 = _mm512_loadu_si512(ps[3].add(p));
                            s3 = dpwssd_epi32(s3, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q3, neg_m, zero, q3)), sc16);
                            let q4 = _mm512_loadu_si512(ps[4].add(p));
                            s4 = dpwssd_epi32(s4, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q4, neg_m, zero, q4)), sc16);
                            let q5 = _mm512_loadu_si512(ps[5].add(p));
                            s5 = dpwssd_epi32(s5, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q5, neg_m, zero, q5)), sc16);
                        }
                        let lo = hsum_4x_epi32_to_m128(s0, s1, s2, s3);
                        let hi = hsum_4x_epi32_to_m128(s4, s5, zero, zero);
                        let sum_v = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
                        $acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(d_arr[$r]), dy), _mm256_cvtepi32_ps(sum_v), $acc);
                    };
                }
                row_step_m6!(blk, 0, acc0);
                let blk1 = &*fence_row_ptr!(acc0, blk as *const BlockIq4XsR4);
                row_step_m6!(blk1, 1, acc1);
                let blk2 = &*fence_row_ptr!(acc1, blk as *const BlockIq4XsR4);
                row_step_m6!(blk2, 2, acc2);
                let blk3 = &*fence_row_ptr!(acc2, blk as *const BlockIq4XsR4);
                row_step_m6!(blk3, 3, acc3);
            }
            let row_base = rg * 4 - r0;
            let mut v0 = [0.0f32; 8];
            let mut v1 = [0.0f32; 8];
            let mut v2 = [0.0f32; 8];
            let mut v3 = [0.0f32; 8];
            _mm256_storeu_ps(v0.as_mut_ptr(), acc0);
            _mm256_storeu_ps(v1.as_mut_ptr(), acc1);
            _mm256_storeu_ps(v2.as_mut_ptr(), acc2);
            _mm256_storeu_ps(v3.as_mut_ptr(), acc3);
            for t in 0..6 {
                *out.add(t * out_stride + row_base) = v0[t];
                *out.add(t * out_stride + row_base + 1) = v1[t];
                *out.add(t * out_stride + row_base + 2) = v2[t];
                *out.add(t * out_stride + row_base + 3) = v3[t];
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
    unsafe fn iq4_xs_m8(
        r4: *const BlockIq4XsR4,
        nb: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8K,
        out: *mut f32,
        out_stride: usize,
    ) {
        if nb == 0 {
            return;
        }
        const BLK_BYTES: usize = core::mem::size_of::<BlockIq4XsR4>();
        let zero = _mm512_setzero_si512();
        let mask0f = _mm_set1_epi8(0x0f);
        let v_8 = _mm512_set1_epi8(8);
        let lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL_ABS.as_ptr() as *const __m128i));
        let end_blk = (r1 / 4) * nb;

        for rg in (r0 / 4)..(r1 / 4) {
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            let rg_base = rg * nb;
            for b in 0..nb {
                let idx = rg_base + b;
                if idx + 4 < end_blk {
                    prefetch_blk::<BLK_BYTES>(r4.add(idx + 4) as *const u8);
                }
                let blk = &*r4.add(idx);
                let d_arr = cvt_f16x4_f32(&blk.d);
                let dy = _mm256_setr_ps(
                    (*y_packed.add(b)).d,
                    (*y_packed.add(nb + b)).d,
                    (*y_packed.add(2 * nb + b)).d,
                    (*y_packed.add(3 * nb + b)).d,
                    (*y_packed.add(4 * nb + b)).d,
                    (*y_packed.add(5 * nb + b)).d,
                    (*y_packed.add(6 * nb + b)).d,
                    (*y_packed.add(7 * nb + b)).d,
                );
                let ps = [
                    (*y_packed.add(b)).qs.as_ptr() as *const __m512i,
                    (*y_packed.add(nb + b)).qs.as_ptr() as *const __m512i,
                    (*y_packed.add(2 * nb + b)).qs.as_ptr() as *const __m512i,
                    (*y_packed.add(3 * nb + b)).qs.as_ptr() as *const __m512i,
                    (*y_packed.add(4 * nb + b)).qs.as_ptr() as *const __m512i,
                    (*y_packed.add(5 * nb + b)).qs.as_ptr() as *const __m512i,
                    (*y_packed.add(6 * nb + b)).qs.as_ptr() as *const __m512i,
                    (*y_packed.add(7 * nb + b)).qs.as_ptr() as *const __m512i,
                ];
                macro_rules! row_step_m8 {
                    ($blk_r:expr, $r:expr, $acc:ident) => {
                        let qs = $blk_r.qs[$r].as_ptr();
                        let sc = &$blk_r.sc_i8[$r];
                        let mut s0 = zero;
                        let mut s1 = zero;
                        let mut s2 = zero;
                        let mut s3 = zero;
                        let mut s4 = zero;
                        let mut s5 = zero;
                        let mut s6 = zero;
                        let mut s7 = zero;
                        for p in 0..4 {
                            let nibs = unpack64_iq4_nibbles(qs.add(p * 32), qs.add(p * 32 + 16), mask0f);
                            let neg_m = _mm512_testn_epi8_mask(nibs, v_8);
                            let w_u8 = _mm512_shuffle_epi8(lut512, nibs);
                            let sc16 = pack_sc2_i16(sc[p * 2] as i16, sc[p * 2 + 1] as i16);
                            let q0 = _mm512_loadu_si512(ps[0].add(p));
                            s0 = dpwssd_epi32(s0, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q0, neg_m, zero, q0)), sc16);
                            let q1 = _mm512_loadu_si512(ps[1].add(p));
                            s1 = dpwssd_epi32(s1, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q1, neg_m, zero, q1)), sc16);
                            let q2 = _mm512_loadu_si512(ps[2].add(p));
                            s2 = dpwssd_epi32(s2, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q2, neg_m, zero, q2)), sc16);
                            let q3 = _mm512_loadu_si512(ps[3].add(p));
                            s3 = dpwssd_epi32(s3, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q3, neg_m, zero, q3)), sc16);
                            let q4 = _mm512_loadu_si512(ps[4].add(p));
                            s4 = dpwssd_epi32(s4, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q4, neg_m, zero, q4)), sc16);
                            let q5 = _mm512_loadu_si512(ps[5].add(p));
                            s5 = dpwssd_epi32(s5, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q5, neg_m, zero, q5)), sc16);
                            let q6 = _mm512_loadu_si512(ps[6].add(p));
                            s6 = dpwssd_epi32(s6, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q6, neg_m, zero, q6)), sc16);
                            let q7 = _mm512_loadu_si512(ps[7].add(p));
                            s7 = dpwssd_epi32(s7, _mm512_maddubs_epi16(w_u8, _mm512_mask_sub_epi8(q7, neg_m, zero, q7)), sc16);
                        }
                        let lo = hsum_4x_epi32_to_m128(s0, s1, s2, s3);
                        let hi = hsum_4x_epi32_to_m128(s4, s5, s6, s7);
                        let sum_v = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
                        $acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(d_arr[$r]), dy), _mm256_cvtepi32_ps(sum_v), $acc);
                    };
                }
                row_step_m8!(blk, 0, acc0);
                let blk1 = &*fence_row_ptr!(acc0, blk as *const BlockIq4XsR4);
                row_step_m8!(blk1, 1, acc1);
                let blk2 = &*fence_row_ptr!(acc1, blk as *const BlockIq4XsR4);
                row_step_m8!(blk2, 2, acc2);
                let blk3 = &*fence_row_ptr!(acc2, blk as *const BlockIq4XsR4);
                row_step_m8!(blk3, 3, acc3);
            }
            let row_base = rg * 4 - r0;
            let mut v0 = [0.0f32; 8];
            let mut v1 = [0.0f32; 8];
            let mut v2 = [0.0f32; 8];
            let mut v3 = [0.0f32; 8];
            _mm256_storeu_ps(v0.as_mut_ptr(), acc0);
            _mm256_storeu_ps(v1.as_mut_ptr(), acc1);
            _mm256_storeu_ps(v2.as_mut_ptr(), acc2);
            _mm256_storeu_ps(v3.as_mut_ptr(), acc3);
            for t in 0..8 {
                *out.add(t * out_stride + row_base) = v0[t];
                *out.add(t * out_stride + row_base + 1) = v1[t];
                *out.add(t * out_stride + row_base + 2) = v2[t];
                *out.add(t * out_stride + row_base + 3) = v3[t];
            }
        }
    }

    dispatch_q8k_p2!(
        dispatch_iq4_xs_r4_vnni,
        BlockIq4XsR4,
        iq4_xs_m1,
        iq4_xs_m2,
        iq4_xs_m3,
        iq4_xs_m4,
        iq4_xs_m6,
        iq4_xs_m8
    );

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,bmi2")]
    unsafe fn decode_iq1_m_part<const GATHER: bool>(
        qs: &[u8; 32],
        qh: &[u8; 16],
        sc_p: u16,
        p: usize,
        grid_ptr: *const i64,
        sc_shuf: __m512i,
    ) -> (__m512i, u64) {
        let qp = qs.as_ptr().add(p * 8);
        let hp = qh.as_ptr().add(p * 4);
        let q0 = core::ptr::read_unaligned(qp as *const u32) as u64;
        let q1 = core::ptr::read_unaligned(qp.add(4) as *const u32) as u64;
        let h = core::ptr::read_unaligned(hp as *const u32);
        let i_lo = _pdep_u64(q0, 0x00ff_00ff_00ff_00ff)
            | _pdep_u64((h & 0x7777) as u64, 0x0f00_0f00_0f00_0f00);
        let i_hi = _pdep_u64(q1, 0x00ff_00ff_00ff_00ff)
            | _pdep_u64(((h >> 16) & 0x7777) as u64, 0x0f00_0f00_0f00_0f00);
        let g = if GATHER {
            let v_idx = _mm256_cvtepu16_epi32(_mm_set_epi64x(i_hi as i64, i_lo as i64));
            _mm512_i32gather_epi64::<8>(v_idx, grid_ptr)
        } else {
            let lo = _mm256_setr_epi64x(
                *grid_ptr.add((i_lo & 0x7ff) as usize),
                *grid_ptr.add(((i_lo >> 16) & 0x7ff) as usize),
                *grid_ptr.add(((i_lo >> 32) & 0x7ff) as usize),
                *grid_ptr.add(((i_lo >> 48) & 0x7ff) as usize),
            );
            let hi = _mm256_setr_epi64x(
                *grid_ptr.add((i_hi & 0x7ff) as usize),
                *grid_ptr.add(((i_hi >> 16) & 0x7ff) as usize),
                *grid_ptr.add(((i_hi >> 32) & 0x7ff) as usize),
                *grid_ptr.add(((i_hi >> 48) & 0x7ff) as usize),
            );
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
        };
        let ds = _pdep_u64(_pext_u32(h, 0x8888_8888) as u64, 0x0101_0101_0101_0101)
            .wrapping_mul(0xff);
        let s0 = (2 * (sc_p & 7) + 1) as u8;
        let s1 = (2 * ((sc_p >> 3) & 7) + 1) as u8;
        let s2 = (2 * ((sc_p >> 6) & 7) + 1) as u8;
        let s3 = (2 * ((sc_p >> 9) & 7) + 1) as u8;
        let ls8 = pack_sc4_u8(s0, s1, s2, s3, sc_shuf);
        let ls8x8 = _mm512_slli_epi16(ls8, 3);
        let gm = _mm512_movepi8_mask(g);
        let nz = _mm512_test_epi8_mask(g, g);
        let neg_m = gm | (!nz & ds);
        let same_m = nz & !(gm ^ ds);
        let opp_m = nz & (gm ^ ds);
        let mag_u8 = _mm512_mask_sub_epi8(
            _mm512_mask_add_epi8(ls8, same_m, ls8x8, ls8),
            opp_m,
            ls8x8,
            ls8,
        );
        (mag_u8, neg_m)
    }

    #[inline]
    #[target_feature(enable = "avx,f16c")]
    unsafe fn iq1_m_row_scale(sc: &[u16; 4]) -> f32 {
        let scale_u16 = (sc[0] >> 12)
            | ((sc[1] >> 8) & 0x00f0)
            | ((sc[2] >> 4) & 0x0f00)
            | (sc[3] & 0xf000);
        cvt_f16_scalar(scale_u16) * IQ1M_DELTA
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,bmi2,ssse3,fma,f16c")]
    unsafe fn iq1_m_m1<const GATHER: bool>(
        r4: *const BlockIq1MR4,
        nb: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8K,
        out: *mut f32,
        _out_stride: usize,
    ) {
        if nb == 0 {
            return;
        }
        const BLK_BYTES: usize = core::mem::size_of::<BlockIq1MR4>();
        let zero = _mm512_setzero_si512();
        let sc_shuf = sc4_u8_shuf_mask();
        let grid_ptr = IQ1S_GRID.as_ptr() as *const i64;
        let end_blk = (r1 / 4) * nb;

        for rg in (r0 / 4)..(r1 / 4) {
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            let rg_base = rg * nb;
            for b in 0..nb {
                let idx = rg_base + b;
                if idx + 8 < end_blk {
                    prefetch_blk::<BLK_BYTES>(r4.add(idx + 8) as *const u8);
                }
                let blk = &*r4.add(idx);
                let yb = &*y_packed.add(b);
                let dy = yb.d;
                let qp = yb.qs.as_ptr() as *const __m512i;
                macro_rules! row_step {
                    ($blk_r:expr, $qp_r:expr, $r:expr, $acc:ident) => {
                        let d_w = iq1_m_row_scale(&$blk_r.sc[$r]);
                        let mut sumi0 = zero;
                        let mut sumi1 = zero;
                        let mut bp = $blk_r as *const BlockIq1MR4;
                        let mut qq = $qp_r;
                        macro_rules! step_p {
                            ($p:expr, $sum:ident) => {
                                if $p > 0 && !GATHER {
                                    core::arch::asm!("/* {0} {1} */", inout(reg) bp, inout(reg) qq, options(nomem, nostack, preserves_flags));
                                }
                                let br = &*bp;
                                let (mag_u8, neg_m) = decode_iq1_m_part::<GATHER>(
                                    &br.qs[$r],
                                    &br.qh[$r],
                                    br.sc[$r][$p],
                                    $p,
                                    grid_ptr,
                                    sc_shuf,
                                );
                                let qv = _mm512_loadu_si512(qq.add($p));
                                $sum = dpbusd_epi32($sum, mag_u8, _mm512_mask_sub_epi8(qv, neg_m, zero, qv));
                            };
                        }
                        step_p!(0, sumi0);
                        step_p!(1, sumi1);
                        step_p!(2, sumi0);
                        step_p!(3, sumi1);
                        let s512 = _mm512_add_epi32(sumi0, sumi1);
                        let s256 = _mm256_add_epi32(
                            _mm512_castsi512_si256(s512),
                            _mm512_extracti64x4_epi64::<1>(s512),
                        );
                        $acc = _mm256_fmadd_ps(_mm256_set1_ps(d_w * dy), _mm256_cvtepi32_ps(s256), $acc);
                    };
                }
                row_step!(blk, qp, 0, acc0);
                let (blk1, qp1) = fence_row_ptr!(acc0, blk as *const BlockIq1MR4, qp);
                row_step!(&*blk1, qp1, 1, acc1);
                let (blk2, qp2) = fence_row_ptr!(acc1, blk as *const BlockIq1MR4, qp);
                row_step!(&*blk2, qp2, 2, acc2);
                let (blk3, qp3) = fence_row_ptr!(acc2, blk as *const BlockIq1MR4, qp);
                row_step!(&*blk3, qp3, 3, acc3);
            }
            let row_base = rg * 4 - r0;
            *out.add(row_base) = hsum_ps_256(acc0);
            *out.add(row_base + 1) = hsum_ps_256(acc1);
            *out.add(row_base + 2) = hsum_ps_256(acc2);
            *out.add(row_base + 3) = hsum_ps_256(acc3);
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,bmi2,ssse3,fma,f16c")]
    unsafe fn iq1_m_m2<const GATHER: bool>(
        r4: *const BlockIq1MR4,
        nb: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8K,
        out: *mut f32,
        out_stride: usize,
    ) {
        if nb == 0 {
            return;
        }
        const BLK_BYTES: usize = core::mem::size_of::<BlockIq1MR4>();
        let zero = _mm512_setzero_si512();
        let sc_shuf = sc4_u8_shuf_mask();
        let grid_ptr = IQ1S_GRID.as_ptr() as *const i64;
        let end_blk = (r1 / 4) * nb;

        for rg in (r0 / 4)..(r1 / 4) {
            let mut a00 = _mm256_setzero_ps();
            let mut a01 = _mm256_setzero_ps();
            let mut a02 = _mm256_setzero_ps();
            let mut a03 = _mm256_setzero_ps();
            let mut a10 = _mm256_setzero_ps();
            let mut a11 = _mm256_setzero_ps();
            let mut a12 = _mm256_setzero_ps();
            let mut a13 = _mm256_setzero_ps();
            let rg_base = rg * nb;
            for b in 0..nb {
                let idx = rg_base + b;
                if idx + 8 < end_blk {
                    prefetch_blk::<BLK_BYTES>(r4.add(idx + 8) as *const u8);
                }
                let blk = &*r4.add(idx);
                let y0 = &*y_packed.add(b);
                let y1 = &*y_packed.add(nb + b);
                let p0 = y0.qs.as_ptr() as *const __m512i;
                let p1 = y1.qs.as_ptr() as *const __m512i;
                macro_rules! row_step_m2 {
                    ($blk_r:expr, $r:expr, $x0:ident, $x1:ident) => {
                        let sc = &$blk_r.sc[$r];
                        let d_w = iq1_m_row_scale(sc);
                        let mut s0 = zero;
                        let mut s1 = zero;
                        for p in 0..4 {
                            let (mag_u8, neg_m) = decode_iq1_m_part::<GATHER>(
                                &$blk_r.qs[$r],
                                &$blk_r.qh[$r],
                                sc[p],
                                p,
                                grid_ptr,
                                sc_shuf,
                            );
                            let q0 = _mm512_loadu_si512(p0.add(p));
                            s0 = dpbusd_epi32(s0, mag_u8, _mm512_mask_sub_epi8(q0, neg_m, zero, q0));
                            let q1 = _mm512_loadu_si512(p1.add(p));
                            s1 = dpbusd_epi32(s1, mag_u8, _mm512_mask_sub_epi8(q1, neg_m, zero, q1));
                        }
                        let v0 = _mm256_add_epi32(_mm512_castsi512_si256(s0), _mm512_extracti64x4_epi64::<1>(s0));
                        let v1 = _mm256_add_epi32(_mm512_castsi512_si256(s1), _mm512_extracti64x4_epi64::<1>(s1));
                        $x0 = _mm256_fmadd_ps(_mm256_set1_ps(d_w * y0.d), _mm256_cvtepi32_ps(v0), $x0);
                        $x1 = _mm256_fmadd_ps(_mm256_set1_ps(d_w * y1.d), _mm256_cvtepi32_ps(v1), $x1);
                    };
                }
                row_step_m2!(blk, 0, a00, a10);
                let blk1 = &*fence_row_ptr!(a00, blk as *const BlockIq1MR4);
                row_step_m2!(blk1, 1, a01, a11);
                let blk2 = &*fence_row_ptr!(a01, blk as *const BlockIq1MR4);
                row_step_m2!(blk2, 2, a02, a12);
                let blk3 = &*fence_row_ptr!(a02, blk as *const BlockIq1MR4);
                row_step_m2!(blk3, 3, a03, a13);
            }
            let row_base = rg * 4 - r0;
            *out.add(row_base) = hsum_ps_256(a00);
            *out.add(row_base + 1) = hsum_ps_256(a01);
            *out.add(row_base + 2) = hsum_ps_256(a02);
            *out.add(row_base + 3) = hsum_ps_256(a03);
            *out.add(out_stride + row_base) = hsum_ps_256(a10);
            *out.add(out_stride + row_base + 1) = hsum_ps_256(a11);
            *out.add(out_stride + row_base + 2) = hsum_ps_256(a12);
            *out.add(out_stride + row_base + 3) = hsum_ps_256(a13);
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,bmi2,ssse3,fma,f16c")]
    unsafe fn iq1_m_m3<const GATHER: bool>(
        r4: *const BlockIq1MR4,
        nb: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8K,
        out: *mut f32,
        out_stride: usize,
    ) {
        if nb == 0 {
            return;
        }
        const BLK_BYTES: usize = core::mem::size_of::<BlockIq1MR4>();
        let zero = _mm512_setzero_si512();
        let sc_shuf = sc4_u8_shuf_mask();
        let grid_ptr = IQ1S_GRID.as_ptr() as *const i64;
        let end_blk = (r1 / 4) * nb;

        for rg in (r0 / 4)..(r1 / 4) {
            let mut acc0 = _mm_setzero_ps();
            let mut acc1 = _mm_setzero_ps();
            let mut acc2 = _mm_setzero_ps();
            let mut acc3 = _mm_setzero_ps();
            let rg_base = rg * nb;
            for b in 0..nb {
                let idx = rg_base + b;
                if idx + 8 < end_blk {
                    prefetch_blk::<BLK_BYTES>(r4.add(idx + 8) as *const u8);
                }
                let blk = &*r4.add(idx);
                let y0 = &*y_packed.add(b);
                let y1 = &*y_packed.add(nb + b);
                let y2 = &*y_packed.add(2 * nb + b);
                let dy = _mm_setr_ps(y0.d, y1.d, y2.d, 0.0);
                let p0 = y0.qs.as_ptr() as *const __m512i;
                let p1 = y1.qs.as_ptr() as *const __m512i;
                let p2 = y2.qs.as_ptr() as *const __m512i;
                macro_rules! row_step_m3 {
                    ($blk_r:expr, $r:expr, $acc:ident) => {
                        let sc = &$blk_r.sc[$r];
                        let d_w = iq1_m_row_scale(sc);
                        let mut s0 = zero;
                        let mut s1 = zero;
                        let mut s2 = zero;
                        for p in 0..4 {
                            let (mag_u8, neg_m) = decode_iq1_m_part::<GATHER>(
                                &$blk_r.qs[$r],
                                &$blk_r.qh[$r],
                                sc[p],
                                p,
                                grid_ptr,
                                sc_shuf,
                            );
                            let q0 = _mm512_loadu_si512(p0.add(p));
                            s0 = dpbusd_epi32(s0, mag_u8, _mm512_mask_sub_epi8(q0, neg_m, zero, q0));
                            let q1 = _mm512_loadu_si512(p1.add(p));
                            s1 = dpbusd_epi32(s1, mag_u8, _mm512_mask_sub_epi8(q1, neg_m, zero, q1));
                            let q2 = _mm512_loadu_si512(p2.add(p));
                            s2 = dpbusd_epi32(s2, mag_u8, _mm512_mask_sub_epi8(q2, neg_m, zero, q2));
                        }
                        let sum_v = hsum_4x_epi32_to_m128(s0, s1, s2, zero);
                        $acc = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(d_w), dy), _mm_cvtepi32_ps(sum_v), $acc);
                    };
                }
                row_step_m3!(blk, 0, acc0);
                let blk1 = &*fence_row_ptr!(@128 acc0, blk as *const BlockIq1MR4);
                row_step_m3!(blk1, 1, acc1);
                let blk2 = &*fence_row_ptr!(@128 acc1, blk as *const BlockIq1MR4);
                row_step_m3!(blk2, 2, acc2);
                let blk3 = &*fence_row_ptr!(@128 acc2, blk as *const BlockIq1MR4);
                row_step_m3!(blk3, 3, acc3);
            }
            let row_base = rg * 4 - r0;
            let mut v0 = [0.0f32; 4];
            let mut v1 = [0.0f32; 4];
            let mut v2 = [0.0f32; 4];
            let mut v3 = [0.0f32; 4];
            _mm_storeu_ps(v0.as_mut_ptr(), acc0);
            _mm_storeu_ps(v1.as_mut_ptr(), acc1);
            _mm_storeu_ps(v2.as_mut_ptr(), acc2);
            _mm_storeu_ps(v3.as_mut_ptr(), acc3);
            for t in 0..3 {
                *out.add(t * out_stride + row_base) = v0[t];
                *out.add(t * out_stride + row_base + 1) = v1[t];
                *out.add(t * out_stride + row_base + 2) = v2[t];
                *out.add(t * out_stride + row_base + 3) = v3[t];
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,bmi2,ssse3,fma,f16c")]
    unsafe fn iq1_m_m4<const GATHER: bool>(
        r4: *const BlockIq1MR4,
        nb: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8K,
        out: *mut f32,
        out_stride: usize,
    ) {
        if nb == 0 {
            return;
        }
        const BLK_BYTES: usize = core::mem::size_of::<BlockIq1MR4>();
        let zero = _mm512_setzero_si512();
        let sc_shuf = sc4_u8_shuf_mask();
        let grid_ptr = IQ1S_GRID.as_ptr() as *const i64;
        let end_blk = (r1 / 4) * nb;

        for rg in (r0 / 4)..(r1 / 4) {
            let mut acc0 = _mm_setzero_ps();
            let mut acc1 = _mm_setzero_ps();
            let mut acc2 = _mm_setzero_ps();
            let mut acc3 = _mm_setzero_ps();
            let rg_base = rg * nb;
            for b in 0..nb {
                let idx = rg_base + b;
                if idx + 8 < end_blk {
                    prefetch_blk::<BLK_BYTES>(r4.add(idx + 8) as *const u8);
                }
                let blk = &*r4.add(idx);
                let ys = [
                    &*y_packed.add(b),
                    &*y_packed.add(nb + b),
                    &*y_packed.add(2 * nb + b),
                    &*y_packed.add(3 * nb + b),
                ];
                let dy = _mm_setr_ps(ys[0].d, ys[1].d, ys[2].d, ys[3].d);
                let ps = [
                    ys[0].qs.as_ptr() as *const __m512i,
                    ys[1].qs.as_ptr() as *const __m512i,
                    ys[2].qs.as_ptr() as *const __m512i,
                    ys[3].qs.as_ptr() as *const __m512i,
                ];
                macro_rules! row_step_m4 {
                    ($blk_r:expr, $r:expr, $acc:ident) => {
                        let sc = &$blk_r.sc[$r];
                        let d_w = iq1_m_row_scale(sc);
                        let mut s0 = zero;
                        let mut s1 = zero;
                        let mut s2 = zero;
                        let mut s3 = zero;
                        for p in 0..4 {
                            let (mag_u8, neg_m) = decode_iq1_m_part::<GATHER>(
                                &$blk_r.qs[$r],
                                &$blk_r.qh[$r],
                                sc[p],
                                p,
                                grid_ptr,
                                sc_shuf,
                            );
                            let q0 = _mm512_loadu_si512(ps[0].add(p));
                            s0 = dpbusd_epi32(s0, mag_u8, _mm512_mask_sub_epi8(q0, neg_m, zero, q0));
                            let q1 = _mm512_loadu_si512(ps[1].add(p));
                            s1 = dpbusd_epi32(s1, mag_u8, _mm512_mask_sub_epi8(q1, neg_m, zero, q1));
                            let q2 = _mm512_loadu_si512(ps[2].add(p));
                            s2 = dpbusd_epi32(s2, mag_u8, _mm512_mask_sub_epi8(q2, neg_m, zero, q2));
                            let q3 = _mm512_loadu_si512(ps[3].add(p));
                            s3 = dpbusd_epi32(s3, mag_u8, _mm512_mask_sub_epi8(q3, neg_m, zero, q3));
                        }
                        let sum_v = hsum_4x_epi32_to_m128(s0, s1, s2, s3);
                        $acc = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(d_w), dy), _mm_cvtepi32_ps(sum_v), $acc);
                    };
                }
                row_step_m4!(blk, 0, acc0);
                let blk1 = &*fence_row_ptr!(@128 acc0, blk as *const BlockIq1MR4);
                row_step_m4!(blk1, 1, acc1);
                let blk2 = &*fence_row_ptr!(@128 acc1, blk as *const BlockIq1MR4);
                row_step_m4!(blk2, 2, acc2);
                let blk3 = &*fence_row_ptr!(@128 acc2, blk as *const BlockIq1MR4);
                row_step_m4!(blk3, 3, acc3);
            }
            let row_base = rg * 4 - r0;
            let mut v0 = [0.0f32; 4];
            let mut v1 = [0.0f32; 4];
            let mut v2 = [0.0f32; 4];
            let mut v3 = [0.0f32; 4];
            _mm_storeu_ps(v0.as_mut_ptr(), acc0);
            _mm_storeu_ps(v1.as_mut_ptr(), acc1);
            _mm_storeu_ps(v2.as_mut_ptr(), acc2);
            _mm_storeu_ps(v3.as_mut_ptr(), acc3);
            for t in 0..4 {
                *out.add(t * out_stride + row_base) = v0[t];
                *out.add(t * out_stride + row_base + 1) = v1[t];
                *out.add(t * out_stride + row_base + 2) = v2[t];
                *out.add(t * out_stride + row_base + 3) = v3[t];
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,bmi2,ssse3,fma,f16c")]
    unsafe fn iq1_m_m6<const GATHER: bool>(
        r4: *const BlockIq1MR4,
        nb: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8K,
        out: *mut f32,
        out_stride: usize,
    ) {
        if nb == 0 {
            return;
        }
        const BLK_BYTES: usize = core::mem::size_of::<BlockIq1MR4>();
        let zero = _mm512_setzero_si512();
        let sc_shuf = sc4_u8_shuf_mask();
        let grid_ptr = IQ1S_GRID.as_ptr() as *const i64;
        let end_blk = (r1 / 4) * nb;

        for rg in (r0 / 4)..(r1 / 4) {
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            let rg_base = rg * nb;
            for b in 0..nb {
                let idx = rg_base + b;
                if idx + 8 < end_blk {
                    prefetch_blk::<BLK_BYTES>(r4.add(idx + 8) as *const u8);
                }
                let blk = &*r4.add(idx);
                let ys = [
                    &*y_packed.add(b),
                    &*y_packed.add(nb + b),
                    &*y_packed.add(2 * nb + b),
                    &*y_packed.add(3 * nb + b),
                    &*y_packed.add(4 * nb + b),
                    &*y_packed.add(5 * nb + b),
                ];
                let dy = _mm256_setr_ps(
                    ys[0].d, ys[1].d, ys[2].d, ys[3].d, ys[4].d, ys[5].d, 0.0, 0.0,
                );
                let ps = [
                    ys[0].qs.as_ptr() as *const __m512i,
                    ys[1].qs.as_ptr() as *const __m512i,
                    ys[2].qs.as_ptr() as *const __m512i,
                    ys[3].qs.as_ptr() as *const __m512i,
                    ys[4].qs.as_ptr() as *const __m512i,
                    ys[5].qs.as_ptr() as *const __m512i,
                ];
                macro_rules! row_step_m6 {
                    ($blk_r:expr, $r:expr, $acc:ident) => {
                        let sc = &$blk_r.sc[$r];
                        let d_w = iq1_m_row_scale(sc);
                        let mut s0 = zero;
                        let mut s1 = zero;
                        let mut s2 = zero;
                        let mut s3 = zero;
                        let mut s4 = zero;
                        let mut s5 = zero;
                        for p in 0..4 {
                            let (mag_u8, neg_m) = decode_iq1_m_part::<GATHER>(
                                &$blk_r.qs[$r],
                                &$blk_r.qh[$r],
                                sc[p],
                                p,
                                grid_ptr,
                                sc_shuf,
                            );
                            let q0 = _mm512_loadu_si512(ps[0].add(p));
                            s0 = dpbusd_epi32(s0, mag_u8, _mm512_mask_sub_epi8(q0, neg_m, zero, q0));
                            let q1 = _mm512_loadu_si512(ps[1].add(p));
                            s1 = dpbusd_epi32(s1, mag_u8, _mm512_mask_sub_epi8(q1, neg_m, zero, q1));
                            let q2 = _mm512_loadu_si512(ps[2].add(p));
                            s2 = dpbusd_epi32(s2, mag_u8, _mm512_mask_sub_epi8(q2, neg_m, zero, q2));
                            let q3 = _mm512_loadu_si512(ps[3].add(p));
                            s3 = dpbusd_epi32(s3, mag_u8, _mm512_mask_sub_epi8(q3, neg_m, zero, q3));
                            let q4 = _mm512_loadu_si512(ps[4].add(p));
                            s4 = dpbusd_epi32(s4, mag_u8, _mm512_mask_sub_epi8(q4, neg_m, zero, q4));
                            let q5 = _mm512_loadu_si512(ps[5].add(p));
                            s5 = dpbusd_epi32(s5, mag_u8, _mm512_mask_sub_epi8(q5, neg_m, zero, q5));
                        }
                        let lo = hsum_4x_epi32_to_m128(s0, s1, s2, s3);
                        let hi = hsum_4x_epi32_to_m128(s4, s5, zero, zero);
                        let sum_v = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
                        $acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(d_w), dy), _mm256_cvtepi32_ps(sum_v), $acc);
                    };
                }
                row_step_m6!(blk, 0, acc0);
                let blk1 = &*fence_row_ptr!(acc0, blk as *const BlockIq1MR4);
                row_step_m6!(blk1, 1, acc1);
                let blk2 = &*fence_row_ptr!(acc1, blk as *const BlockIq1MR4);
                row_step_m6!(blk2, 2, acc2);
                let blk3 = &*fence_row_ptr!(acc2, blk as *const BlockIq1MR4);
                row_step_m6!(blk3, 3, acc3);
            }
            let row_base = rg * 4 - r0;
            let mut v0 = [0.0f32; 8];
            let mut v1 = [0.0f32; 8];
            let mut v2 = [0.0f32; 8];
            let mut v3 = [0.0f32; 8];
            _mm256_storeu_ps(v0.as_mut_ptr(), acc0);
            _mm256_storeu_ps(v1.as_mut_ptr(), acc1);
            _mm256_storeu_ps(v2.as_mut_ptr(), acc2);
            _mm256_storeu_ps(v3.as_mut_ptr(), acc3);
            for t in 0..6 {
                *out.add(t * out_stride + row_base) = v0[t];
                *out.add(t * out_stride + row_base + 1) = v1[t];
                *out.add(t * out_stride + row_base + 2) = v2[t];
                *out.add(t * out_stride + row_base + 3) = v3[t];
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,bmi2,ssse3,fma,f16c")]
    unsafe fn iq1_m_m8<const GATHER: bool>(
        r4: *const BlockIq1MR4,
        nb: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8K,
        out: *mut f32,
        out_stride: usize,
    ) {
        if nb == 0 {
            return;
        }
        const BLK_BYTES: usize = core::mem::size_of::<BlockIq1MR4>();
        let zero = _mm512_setzero_si512();
        let sc_shuf = sc4_u8_shuf_mask();
        let grid_ptr = IQ1S_GRID.as_ptr() as *const i64;
        let end_blk = (r1 / 4) * nb;

        for rg in (r0 / 4)..(r1 / 4) {
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            let rg_base = rg * nb;
            for b in 0..nb {
                let idx = rg_base + b;
                if idx + 8 < end_blk {
                    prefetch_blk::<BLK_BYTES>(r4.add(idx + 8) as *const u8);
                }
                let blk = &*r4.add(idx);
                let ys = [
                    &*y_packed.add(b),
                    &*y_packed.add(nb + b),
                    &*y_packed.add(2 * nb + b),
                    &*y_packed.add(3 * nb + b),
                    &*y_packed.add(4 * nb + b),
                    &*y_packed.add(5 * nb + b),
                    &*y_packed.add(6 * nb + b),
                    &*y_packed.add(7 * nb + b),
                ];
                let dy = _mm256_setr_ps(
                    ys[0].d, ys[1].d, ys[2].d, ys[3].d, ys[4].d, ys[5].d, ys[6].d, ys[7].d,
                );
                let ps = [
                    ys[0].qs.as_ptr() as *const __m512i,
                    ys[1].qs.as_ptr() as *const __m512i,
                    ys[2].qs.as_ptr() as *const __m512i,
                    ys[3].qs.as_ptr() as *const __m512i,
                    ys[4].qs.as_ptr() as *const __m512i,
                    ys[5].qs.as_ptr() as *const __m512i,
                    ys[6].qs.as_ptr() as *const __m512i,
                    ys[7].qs.as_ptr() as *const __m512i,
                ];
                macro_rules! row_step_m8 {
                    ($blk_r:expr, $r:expr, $acc:ident) => {
                        let sc = &$blk_r.sc[$r];
                        let d_w = iq1_m_row_scale(sc);
                        let mut s0 = zero;
                        let mut s1 = zero;
                        let mut s2 = zero;
                        let mut s3 = zero;
                        let mut s4 = zero;
                        let mut s5 = zero;
                        let mut s6 = zero;
                        let mut s7 = zero;
                        for p in 0..4 {
                            let (mag_u8, neg_m) = decode_iq1_m_part::<GATHER>(
                                &$blk_r.qs[$r],
                                &$blk_r.qh[$r],
                                sc[p],
                                p,
                                grid_ptr,
                                sc_shuf,
                            );
                            let q0 = _mm512_loadu_si512(ps[0].add(p));
                            s0 = dpbusd_epi32(s0, mag_u8, _mm512_mask_sub_epi8(q0, neg_m, zero, q0));
                            let q1 = _mm512_loadu_si512(ps[1].add(p));
                            s1 = dpbusd_epi32(s1, mag_u8, _mm512_mask_sub_epi8(q1, neg_m, zero, q1));
                            let q2 = _mm512_loadu_si512(ps[2].add(p));
                            s2 = dpbusd_epi32(s2, mag_u8, _mm512_mask_sub_epi8(q2, neg_m, zero, q2));
                            let q3 = _mm512_loadu_si512(ps[3].add(p));
                            s3 = dpbusd_epi32(s3, mag_u8, _mm512_mask_sub_epi8(q3, neg_m, zero, q3));
                            let q4 = _mm512_loadu_si512(ps[4].add(p));
                            s4 = dpbusd_epi32(s4, mag_u8, _mm512_mask_sub_epi8(q4, neg_m, zero, q4));
                            let q5 = _mm512_loadu_si512(ps[5].add(p));
                            s5 = dpbusd_epi32(s5, mag_u8, _mm512_mask_sub_epi8(q5, neg_m, zero, q5));
                            let q6 = _mm512_loadu_si512(ps[6].add(p));
                            s6 = dpbusd_epi32(s6, mag_u8, _mm512_mask_sub_epi8(q6, neg_m, zero, q6));
                            let q7 = _mm512_loadu_si512(ps[7].add(p));
                            s7 = dpbusd_epi32(s7, mag_u8, _mm512_mask_sub_epi8(q7, neg_m, zero, q7));
                        }
                        let lo = hsum_4x_epi32_to_m128(s0, s1, s2, s3);
                        let hi = hsum_4x_epi32_to_m128(s4, s5, s6, s7);
                        let sum_v = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
                        $acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(d_w), dy), _mm256_cvtepi32_ps(sum_v), $acc);
                    };
                }
                row_step_m8!(blk, 0, acc0);
                let blk1 = &*fence_row_ptr!(acc0, blk as *const BlockIq1MR4);
                row_step_m8!(blk1, 1, acc1);
                let blk2 = &*fence_row_ptr!(acc1, blk as *const BlockIq1MR4);
                row_step_m8!(blk2, 2, acc2);
                let blk3 = &*fence_row_ptr!(acc2, blk as *const BlockIq1MR4);
                row_step_m8!(blk3, 3, acc3);
            }
            let row_base = rg * 4 - r0;
            let mut v0 = [0.0f32; 8];
            let mut v1 = [0.0f32; 8];
            let mut v2 = [0.0f32; 8];
            let mut v3 = [0.0f32; 8];
            _mm256_storeu_ps(v0.as_mut_ptr(), acc0);
            _mm256_storeu_ps(v1.as_mut_ptr(), acc1);
            _mm256_storeu_ps(v2.as_mut_ptr(), acc2);
            _mm256_storeu_ps(v3.as_mut_ptr(), acc3);
            for t in 0..8 {
                *out.add(t * out_stride + row_base) = v0[t];
                *out.add(t * out_stride + row_base + 1) = v1[t];
                *out.add(t * out_stride + row_base + 2) = v2[t];
                *out.add(t * out_stride + row_base + 3) = v3[t];
            }
        }
    }

    dispatch_q8k_p2_gather!(
        dispatch_iq1_m_r4_vnni,
        BlockIq1MR4,
        iq1_m_m1,
        iq1_m_m2,
        iq1_m_m3,
        iq1_m_m4,
        iq1_m_m6,
        iq1_m_m8
    );

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl")]
    unsafe fn load_q8_1_pair(y_packed: *const BlockQ8_1, off: usize) -> (__m512i, f32, f32, f32) {
        let y0 = &*y_packed.add(off);
        let y1 = &*y_packed.add(off + 1);
        let lo = _mm256_loadu_si256(y0.qs.as_ptr() as *const __m256i);
        let hi = _mm256_loadu_si256(y1.qs.as_ptr() as *const __m256i);
        let q64 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
        (q64, y0.d, y1.d, y0.hx + y1.hx)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl")]
    unsafe fn load_q8_1_pair_perm(y_packed: *const BlockQ8_1, off: usize) -> (__m512i, f32, f32) {
        let y0 = &*y_packed.add(off);
        let y1 = &*y_packed.add(off + 1);
        let p0 = y0.qs.as_ptr() as *const __m128i;
        let p1 = y1.qs.as_ptr() as *const __m128i;
        let lo = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_loadu_si128(p0)),
            _mm_loadu_si128(p1),
        );
        let hi = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_loadu_si128(p0.add(1))),
            _mm_loadu_si128(p1.add(1)),
        );
        (_mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi), y0.d, y1.d)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
    unsafe fn iq4_nl_m1(
        r4: *const BlockIq4NlR4,
        nb_pair: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8_1,
        out: *mut f32,
        _out_stride: usize,
    ) {
        if nb_pair == 0 {
            return;
        }
        const BLK_BYTES: usize = core::mem::size_of::<BlockIq4NlR4>();
        let zero = _mm512_setzero_si512();
        let zf = _mm256_setzero_ps();
        let mask0f = _mm256_set1_epi8(0x0f);
        let v_128 = _mm512_set1_epi8(-128i8);
        let lut_p128 = _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL_P128.as_ptr() as *const __m128i));
        let end_blk = (r1 / 4) * nb_pair;

        for rg in (r0 / 4)..(r1 / 4) {
            let mut acc0 = zf;
            let mut acc1 = zf;
            let mut acc2 = zf;
            let mut acc3 = zf;
            let rg_base = rg * nb_pair;
            for bp in 0..nb_pair {
                let idx = rg_base + bp;
                if idx + 14 < end_blk {
                    prefetch_blk::<BLK_BYTES>(r4.add(idx + 14) as *const u8);
                }
                let blk = &*r4.add(idx);
                let (q64, yd0, yd1) = load_q8_1_pair_perm(y_packed, bp * 2);
                let bias_dp = dpbusd_epi32(zero, v_128, q64);
                let bias_256 = _mm256_add_epi32(
                    _mm512_castsi512_si256(bias_dp),
                    _mm512_extracti64x4_epi64::<1>(bias_dp),
                );
                let s0_v = _mm_mul_ps(cvt_f16x4_m128(&blk.d0), _mm_set1_ps(yd0));
                let s1_v = _mm_mul_ps(cvt_f16x4_m128(&blk.d1), _mm_set1_ps(yd1));

                macro_rules! row_step {
                    ($r:expr, $shuf:expr, $acc:ident) => {
                        let q01 = _mm256_inserti128_si256::<1>(
                            _mm256_castsi128_si256(_mm_loadu_si128(blk.qs0[$r].as_ptr() as *const __m128i)),
                            _mm_loadu_si128(blk.qs1[$r].as_ptr() as *const __m128i),
                        );
                        let lo = _mm256_and_si256(q01, mask0f);
                        let hi = _mm256_and_si256(_mm256_srli_epi16(q01, 4), mask0f);
                        let nibs = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
                        let w_u8 = _mm512_shuffle_epi8(lut_p128, nibs);
                        let dp = dpbusd_epi32(zero, w_u8, q64);
                        let s256 = _mm256_sub_epi32(
                            _mm256_add_epi32(
                                _mm512_castsi512_si256(dp),
                                _mm512_extracti64x4_epi64::<1>(dp),
                            ),
                            bias_256,
                        );
                        let scale = _mm256_insertf128_ps::<1>(
                            _mm256_castps128_ps256(_mm_permute_ps::<$shuf>(s0_v)),
                            _mm_permute_ps::<$shuf>(s1_v),
                        );
                        $acc = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(s256), $acc);
                    };
                }
                row_step!(0, 0x00, acc0);
                row_step!(1, 0x55, acc1);
                row_step!(2, 0xaa, acc2);
                row_step!(3, 0xff, acc3);
            }
            let row_base = rg * 4 - r0;
            *out.add(row_base) = hsum_ps_256(acc0);
            *out.add(row_base + 1) = hsum_ps_256(acc1);
            *out.add(row_base + 2) = hsum_ps_256(acc2);
            *out.add(row_base + 3) = hsum_ps_256(acc3);
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
    unsafe fn iq4_nl_m2(
        r4: *const BlockIq4NlR4,
        nb_pair: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8_1,
        out: *mut f32,
        out_stride: usize,
    ) {
        if nb_pair == 0 {
            return;
        }
        const BLK_BYTES: usize = core::mem::size_of::<BlockIq4NlR4>();
        let zero = _mm512_setzero_si512();
        let zf = _mm256_setzero_ps();
        let mask0f = _mm256_set1_epi8(0x0f);
        let v_128 = _mm512_set1_epi8(-128i8);
        let lut_p128 = _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL_P128.as_ptr() as *const __m128i));
        let nb_q8 = nb_pair * 2;
        let end_blk = (r1 / 4) * nb_pair;

        for rg in (r0 / 4)..(r1 / 4) {
            let mut a00 = zf;
            let mut a01 = zf;
            let mut a02 = zf;
            let mut a03 = zf;
            let mut a10 = zf;
            let mut a11 = zf;
            let mut a12 = zf;
            let mut a13 = zf;
            let rg_base = rg * nb_pair;
            for bp in 0..nb_pair {
                let idx = rg_base + bp;
                if idx + 14 < end_blk {
                    prefetch_blk::<BLK_BYTES>(r4.add(idx + 14) as *const u8);
                }
                let blk = &*r4.add(idx);
                let (q0, y0d0, y0d1) = load_q8_1_pair_perm(y_packed, bp * 2);
                let (q1, y1d0, y1d1) = load_q8_1_pair_perm(y_packed, nb_q8 + bp * 2);
                let b0_dp = dpbusd_epi32(zero, v_128, q0);
                let b1_dp = dpbusd_epi32(zero, v_128, q1);
                let b0_256 = _mm256_add_epi32(
                    _mm512_castsi512_si256(b0_dp),
                    _mm512_extracti64x4_epi64::<1>(b0_dp),
                );
                let b1_256 = _mm256_add_epi32(
                    _mm512_castsi512_si256(b1_dp),
                    _mm512_extracti64x4_epi64::<1>(b1_dp),
                );
                let d0_v = cvt_f16x4_m128(&blk.d0);
                let d1_v = cvt_f16x4_m128(&blk.d1);
                let s00_v = _mm_mul_ps(d0_v, _mm_set1_ps(y0d0));
                let s01_v = _mm_mul_ps(d1_v, _mm_set1_ps(y0d1));
                let s10_v = _mm_mul_ps(d0_v, _mm_set1_ps(y1d0));
                let s11_v = _mm_mul_ps(d1_v, _mm_set1_ps(y1d1));

                macro_rules! row_step {
                    ($r:expr, $shuf:expr, $x0:ident, $x1:ident) => {
                        let q01 = _mm256_inserti128_si256::<1>(
                            _mm256_castsi128_si256(_mm_loadu_si128(blk.qs0[$r].as_ptr() as *const __m128i)),
                            _mm_loadu_si128(blk.qs1[$r].as_ptr() as *const __m128i),
                        );
                        let lo = _mm256_and_si256(q01, mask0f);
                        let hi = _mm256_and_si256(_mm256_srli_epi16(q01, 4), mask0f);
                        let nibs = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
                        let w_u8 = _mm512_shuffle_epi8(lut_p128, nibs);
                        let dp0 = dpbusd_epi32(zero, w_u8, q0);
                        let dp1 = dpbusd_epi32(zero, w_u8, q1);
                        let u0 = _mm256_sub_epi32(
                            _mm256_add_epi32(
                                _mm512_castsi512_si256(dp0),
                                _mm512_extracti64x4_epi64::<1>(dp0),
                            ),
                            b0_256,
                        );
                        let u1 = _mm256_sub_epi32(
                            _mm256_add_epi32(
                                _mm512_castsi512_si256(dp1),
                                _mm512_extracti64x4_epi64::<1>(dp1),
                            ),
                            b1_256,
                        );
                        let sc0 = _mm256_insertf128_ps::<1>(
                            _mm256_castps128_ps256(_mm_permute_ps::<$shuf>(s00_v)),
                            _mm_permute_ps::<$shuf>(s01_v),
                        );
                        let sc1 = _mm256_insertf128_ps::<1>(
                            _mm256_castps128_ps256(_mm_permute_ps::<$shuf>(s10_v)),
                            _mm_permute_ps::<$shuf>(s11_v),
                        );
                        $x0 = _mm256_fmadd_ps(sc0, _mm256_cvtepi32_ps(u0), $x0);
                        $x1 = _mm256_fmadd_ps(sc1, _mm256_cvtepi32_ps(u1), $x1);
                    };
                }
                row_step!(0, 0x00, a00, a10);
                row_step!(1, 0x55, a01, a11);
                row_step!(2, 0xaa, a02, a12);
                row_step!(3, 0xff, a03, a13);
            }
            let row_base = rg * 4 - r0;
            *out.add(row_base) = hsum_ps_256(a00);
            *out.add(row_base + 1) = hsum_ps_256(a01);
            *out.add(row_base + 2) = hsum_ps_256(a02);
            *out.add(row_base + 3) = hsum_ps_256(a03);
            *out.add(out_stride + row_base) = hsum_ps_256(a10);
            *out.add(out_stride + row_base + 1) = hsum_ps_256(a11);
            *out.add(out_stride + row_base + 2) = hsum_ps_256(a12);
            *out.add(out_stride + row_base + 3) = hsum_ps_256(a13);
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
    unsafe fn iq4_nl_m3(
        r4: *const BlockIq4NlR4,
        nb_pair: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8_1,
        out: *mut f32,
        out_stride: usize,
    ) {
        if nb_pair == 0 {
            return;
        }
        const BLK_BYTES: usize = core::mem::size_of::<BlockIq4NlR4>();
        let zero = _mm512_setzero_si512();
        let z128 = _mm_setzero_si128();
        let zf = _mm_setzero_ps();
        let mask0f = _mm256_set1_epi8(0x0f);
        let v_128 = _mm512_set1_epi8(-128i8);
        let lut_p128 =
            _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL_P128.as_ptr() as *const __m128i));
        let nb_q8 = nb_pair * 2;
        let end_blk = (r1 / 4) * nb_pair;

        for rg in (r0 / 4)..(r1 / 4) {
            let mut acc0 = zf;
            let mut acc1 = zf;
            let mut acc2 = zf;
            let mut acc3 = zf;
            let rg_base = rg * nb_pair;
            for bp in 0..nb_pair {
                let idx = rg_base + bp;
                if idx + 14 < end_blk {
                    prefetch_blk::<BLK_BYTES>(r4.add(idx + 14) as *const u8);
                }
                let blk = &*r4.add(idx);
                let (q0, y0d0, y0d1) = load_q8_1_pair_perm(y_packed, bp * 2);
                let (q1, y1d0, y1d1) = load_q8_1_pair_perm(y_packed, nb_q8 + bp * 2);
                let (q2, y2d0, y2d1) = load_q8_1_pair_perm(y_packed, 2 * nb_q8 + bp * 2);
                let b0_dp = dpbusd_epi32(zero, v_128, q0);
                let b1_dp = dpbusd_epi32(zero, v_128, q1);
                let b2_dp = dpbusd_epi32(zero, v_128, q2);
                let b0 = _mm256_add_epi32(_mm512_castsi512_si256(b0_dp), _mm512_extracti64x4_epi64::<1>(b0_dp));
                let b1 = _mm256_add_epi32(_mm512_castsi512_si256(b1_dp), _mm512_extracti64x4_epi64::<1>(b1_dp));
                let b2 = _mm256_add_epi32(_mm512_castsi512_si256(b2_dp), _mm512_extracti64x4_epi64::<1>(b2_dp));
                let yd0_v = _mm_setr_ps(y0d0, y1d0, y2d0, 0.0);
                let yd1_v = _mm_setr_ps(y0d1, y1d1, y2d1, 0.0);
                let d0_arr = cvt_f16x4_f32(&blk.d0);
                let d1_arr = cvt_f16x4_f32(&blk.d1);

                macro_rules! row_step {
                    ($r:expr, $acc:ident) => {
                        let q01 = _mm256_inserti128_si256::<1>(
                            _mm256_castsi128_si256(_mm_loadu_si128(blk.qs0[$r].as_ptr() as *const __m128i)),
                            _mm_loadu_si128(blk.qs1[$r].as_ptr() as *const __m128i),
                        );
                        let lo = _mm256_and_si256(q01, mask0f);
                        let hi = _mm256_and_si256(_mm256_srli_epi16(q01, 4), mask0f);
                        let nibs = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
                        let w_u8 = _mm512_shuffle_epi8(lut_p128, nibs);
                        let dp0 = dpbusd_epi32(zero, w_u8, q0);
                        let dp1 = dpbusd_epi32(zero, w_u8, q1);
                        let dp2 = dpbusd_epi32(zero, w_u8, q2);
                        let s0 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp0), _mm512_extracti64x4_epi64::<1>(dp0)), b0);
                        let s1 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp1), _mm512_extracti64x4_epi64::<1>(dp1)), b1);
                        let s2 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp2), _mm512_extracti64x4_epi64::<1>(dp2)), b2);
                        let sum0 = hsum_4x_epi32_128_to_m128(
                            _mm256_castsi256_si128(s0),
                            _mm256_castsi256_si128(s1),
                            _mm256_castsi256_si128(s2),
                            z128,
                        );
                        let sum1 = hsum_4x_epi32_128_to_m128(
                            _mm256_extracti128_si256::<1>(s0),
                            _mm256_extracti128_si256::<1>(s1),
                            _mm256_extracti128_si256::<1>(s2),
                            z128,
                        );
                        $acc = _mm_fmadd_ps(
                            _mm_mul_ps(_mm_set1_ps(d0_arr[$r]), yd0_v),
                            _mm_cvtepi32_ps(sum0),
                            $acc,
                        );
                        $acc = _mm_fmadd_ps(
                            _mm_mul_ps(_mm_set1_ps(d1_arr[$r]), yd1_v),
                            _mm_cvtepi32_ps(sum1),
                            $acc,
                        );
                    };
                }
                row_step!(0, acc0);
                row_step!(1, acc1);
                row_step!(2, acc2);
                row_step!(3, acc3);
            }
            let row_base = rg * 4 - r0;
            let mut v0 = [0.0f32; 4];
            let mut v1 = [0.0f32; 4];
            let mut v2 = [0.0f32; 4];
            let mut v3 = [0.0f32; 4];
            _mm_storeu_ps(v0.as_mut_ptr(), acc0);
            _mm_storeu_ps(v1.as_mut_ptr(), acc1);
            _mm_storeu_ps(v2.as_mut_ptr(), acc2);
            _mm_storeu_ps(v3.as_mut_ptr(), acc3);
            for t in 0..3 {
                *out.add(t * out_stride + row_base) = v0[t];
                *out.add(t * out_stride + row_base + 1) = v1[t];
                *out.add(t * out_stride + row_base + 2) = v2[t];
                *out.add(t * out_stride + row_base + 3) = v3[t];
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
    unsafe fn iq4_nl_m4(
        r4: *const BlockIq4NlR4,
        nb_pair: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8_1,
        out: *mut f32,
        out_stride: usize,
    ) {
        if nb_pair == 0 {
            return;
        }
        const BLK_BYTES: usize = core::mem::size_of::<BlockIq4NlR4>();
        let zero = _mm512_setzero_si512();
        let zf = _mm_setzero_ps();
        let mask0f = _mm256_set1_epi8(0x0f);
        let v_128 = _mm512_set1_epi8(-128i8);
        let lut_p128 =
            _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL_P128.as_ptr() as *const __m128i));
        let nb_q8 = nb_pair * 2;
        let end_blk = (r1 / 4) * nb_pair;

        for rg in (r0 / 4)..(r1 / 4) {
            let mut acc0 = zf;
            let mut acc1 = zf;
            let mut acc2 = zf;
            let mut acc3 = zf;
            let rg_base = rg * nb_pair;
            for bp in 0..nb_pair {
                let idx = rg_base + bp;
                if idx + 14 < end_blk {
                    prefetch_blk::<BLK_BYTES>(r4.add(idx + 14) as *const u8);
                }
                let blk = &*r4.add(idx);
                let (q0, y0d0, y0d1) = load_q8_1_pair_perm(y_packed, bp * 2);
                let (q1, y1d0, y1d1) = load_q8_1_pair_perm(y_packed, nb_q8 + bp * 2);
                let (q2, y2d0, y2d1) = load_q8_1_pair_perm(y_packed, 2 * nb_q8 + bp * 2);
                let (q3, y3d0, y3d1) = load_q8_1_pair_perm(y_packed, 3 * nb_q8 + bp * 2);
                let b0_dp = dpbusd_epi32(zero, v_128, q0);
                let b1_dp = dpbusd_epi32(zero, v_128, q1);
                let b2_dp = dpbusd_epi32(zero, v_128, q2);
                let b3_dp = dpbusd_epi32(zero, v_128, q3);
                let b0 = _mm256_add_epi32(_mm512_castsi512_si256(b0_dp), _mm512_extracti64x4_epi64::<1>(b0_dp));
                let b1 = _mm256_add_epi32(_mm512_castsi512_si256(b1_dp), _mm512_extracti64x4_epi64::<1>(b1_dp));
                let b2 = _mm256_add_epi32(_mm512_castsi512_si256(b2_dp), _mm512_extracti64x4_epi64::<1>(b2_dp));
                let b3 = _mm256_add_epi32(_mm512_castsi512_si256(b3_dp), _mm512_extracti64x4_epi64::<1>(b3_dp));
                let yd0_v = _mm_setr_ps(y0d0, y1d0, y2d0, y3d0);
                let yd1_v = _mm_setr_ps(y0d1, y1d1, y2d1, y3d1);
                let d0_arr = cvt_f16x4_f32(&blk.d0);
                let d1_arr = cvt_f16x4_f32(&blk.d1);

                macro_rules! row_step {
                    ($r:expr, $acc:ident) => {
                        let q01 = _mm256_inserti128_si256::<1>(
                            _mm256_castsi128_si256(_mm_loadu_si128(blk.qs0[$r].as_ptr() as *const __m128i)),
                            _mm_loadu_si128(blk.qs1[$r].as_ptr() as *const __m128i),
                        );
                        let lo = _mm256_and_si256(q01, mask0f);
                        let hi = _mm256_and_si256(_mm256_srli_epi16(q01, 4), mask0f);
                        let nibs = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
                        let w_u8 = _mm512_shuffle_epi8(lut_p128, nibs);
                        let dp0 = dpbusd_epi32(zero, w_u8, q0);
                        let dp1 = dpbusd_epi32(zero, w_u8, q1);
                        let dp2 = dpbusd_epi32(zero, w_u8, q2);
                        let dp3 = dpbusd_epi32(zero, w_u8, q3);
                        let s0 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp0), _mm512_extracti64x4_epi64::<1>(dp0)), b0);
                        let s1 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp1), _mm512_extracti64x4_epi64::<1>(dp1)), b1);
                        let s2 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp2), _mm512_extracti64x4_epi64::<1>(dp2)), b2);
                        let s3 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp3), _mm512_extracti64x4_epi64::<1>(dp3)), b3);
                        let sum0 = hsum_4x_epi32_128_to_m128(
                            _mm256_castsi256_si128(s0),
                            _mm256_castsi256_si128(s1),
                            _mm256_castsi256_si128(s2),
                            _mm256_castsi256_si128(s3),
                        );
                        let sum1 = hsum_4x_epi32_128_to_m128(
                            _mm256_extracti128_si256::<1>(s0),
                            _mm256_extracti128_si256::<1>(s1),
                            _mm256_extracti128_si256::<1>(s2),
                            _mm256_extracti128_si256::<1>(s3),
                        );
                        $acc = _mm_fmadd_ps(
                            _mm_mul_ps(_mm_set1_ps(d0_arr[$r]), yd0_v),
                            _mm_cvtepi32_ps(sum0),
                            $acc,
                        );
                        $acc = _mm_fmadd_ps(
                            _mm_mul_ps(_mm_set1_ps(d1_arr[$r]), yd1_v),
                            _mm_cvtepi32_ps(sum1),
                            $acc,
                        );
                    };
                }
                row_step!(0, acc0);
                row_step!(1, acc1);
                row_step!(2, acc2);
                row_step!(3, acc3);
            }
            let row_base = rg * 4 - r0;
            let mut v0 = [0.0f32; 4];
            let mut v1 = [0.0f32; 4];
            let mut v2 = [0.0f32; 4];
            let mut v3 = [0.0f32; 4];
            _mm_storeu_ps(v0.as_mut_ptr(), acc0);
            _mm_storeu_ps(v1.as_mut_ptr(), acc1);
            _mm_storeu_ps(v2.as_mut_ptr(), acc2);
            _mm_storeu_ps(v3.as_mut_ptr(), acc3);
            for t in 0..4 {
                *out.add(t * out_stride + row_base) = v0[t];
                *out.add(t * out_stride + row_base + 1) = v1[t];
                *out.add(t * out_stride + row_base + 2) = v2[t];
                *out.add(t * out_stride + row_base + 3) = v3[t];
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
    unsafe fn iq4_nl_m6(
        r4: *const BlockIq4NlR4,
        nb_pair: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8_1,
        out: *mut f32,
        out_stride: usize,
    ) {
        if nb_pair == 0 {
            return;
        }
        const BLK_BYTES: usize = core::mem::size_of::<BlockIq4NlR4>();
        let zero = _mm512_setzero_si512();
        let z128 = _mm_setzero_si128();
        let zf = _mm_setzero_ps();
        let mask0f = _mm256_set1_epi8(0x0f);
        let v_128 = _mm512_set1_epi8(-128i8);
        let lut_p128 =
            _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL_P128.as_ptr() as *const __m128i));
        let nb_q8 = nb_pair * 2;
        let end_blk = (r1 / 4) * nb_pair;

        for rg in (r0 / 4)..(r1 / 4) {
            let mut a00 = zf;
            let mut a01 = zf;
            let mut a02 = zf;
            let mut a03 = zf;
            let mut a10 = zf;
            let mut a11 = zf;
            let mut a12 = zf;
            let mut a13 = zf;
            let rg_base = rg * nb_pair;
            for bp in 0..nb_pair {
                let idx = rg_base + bp;
                if idx + 14 < end_blk {
                    prefetch_blk::<BLK_BYTES>(r4.add(idx + 14) as *const u8);
                }
                let blk = &*r4.add(idx);
                let d0_arr = cvt_f16x4_f32(&blk.d0);
                let d1_arr = cvt_f16x4_f32(&blk.d1);

                macro_rules! unpack_w {
                    ($r:expr) => {{
                        let q01 = _mm256_inserti128_si256::<1>(
                            _mm256_castsi128_si256(_mm_loadu_si128(blk.qs0[$r].as_ptr() as *const __m128i)),
                            _mm_loadu_si128(blk.qs1[$r].as_ptr() as *const __m128i),
                        );
                        let lo = _mm256_and_si256(q01, mask0f);
                        let hi = _mm256_and_si256(_mm256_srli_epi16(q01, 4), mask0f);
                        let nibs = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
                        _mm512_shuffle_epi8(lut_p128, nibs)
                    }};
                }
                let w0 = unpack_w!(0);
                let w1 = unpack_w!(1);
                let w2 = unpack_w!(2);
                let w3 = unpack_w!(3);

                {
                    let (q0, y0d0, y0d1) = load_q8_1_pair_perm(y_packed, bp * 2);
                    let (q1, y1d0, y1d1) = load_q8_1_pair_perm(y_packed, nb_q8 + bp * 2);
                    let (q2, y2d0, y2d1) = load_q8_1_pair_perm(y_packed, 2 * nb_q8 + bp * 2);
                    let (q3, y3d0, y3d1) = load_q8_1_pair_perm(y_packed, 3 * nb_q8 + bp * 2);
                    let b0_dp = dpbusd_epi32(zero, v_128, q0);
                    let b1_dp = dpbusd_epi32(zero, v_128, q1);
                    let b2_dp = dpbusd_epi32(zero, v_128, q2);
                    let b3_dp = dpbusd_epi32(zero, v_128, q3);
                    let b0 = _mm256_add_epi32(_mm512_castsi512_si256(b0_dp), _mm512_extracti64x4_epi64::<1>(b0_dp));
                    let b1 = _mm256_add_epi32(_mm512_castsi512_si256(b1_dp), _mm512_extracti64x4_epi64::<1>(b1_dp));
                    let b2 = _mm256_add_epi32(_mm512_castsi512_si256(b2_dp), _mm512_extracti64x4_epi64::<1>(b2_dp));
                    let b3 = _mm256_add_epi32(_mm512_castsi512_si256(b3_dp), _mm512_extracti64x4_epi64::<1>(b3_dp));
                    let yd0_v = _mm_setr_ps(y0d0, y1d0, y2d0, y3d0);
                    let yd1_v = _mm_setr_ps(y0d1, y1d1, y2d1, y3d1);

                    macro_rules! acc_row4 {
                        ($w:expr, $r:expr, $acc:ident) => {
                            let dp0 = dpbusd_epi32(zero, $w, q0);
                            let dp1 = dpbusd_epi32(zero, $w, q1);
                            let dp2 = dpbusd_epi32(zero, $w, q2);
                            let dp3 = dpbusd_epi32(zero, $w, q3);
                            let s0 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp0), _mm512_extracti64x4_epi64::<1>(dp0)), b0);
                            let s1 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp1), _mm512_extracti64x4_epi64::<1>(dp1)), b1);
                            let s2 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp2), _mm512_extracti64x4_epi64::<1>(dp2)), b2);
                            let s3 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp3), _mm512_extracti64x4_epi64::<1>(dp3)), b3);
                            let sum0 = hsum_4x_epi32_128_to_m128(
                                _mm256_castsi256_si128(s0),
                                _mm256_castsi256_si128(s1),
                                _mm256_castsi256_si128(s2),
                                _mm256_castsi256_si128(s3),
                            );
                            let sum1 = hsum_4x_epi32_128_to_m128(
                                _mm256_extracti128_si256::<1>(s0),
                                _mm256_extracti128_si256::<1>(s1),
                                _mm256_extracti128_si256::<1>(s2),
                                _mm256_extracti128_si256::<1>(s3),
                            );
                            $acc = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(d0_arr[$r]), yd0_v), _mm_cvtepi32_ps(sum0), $acc);
                            $acc = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(d1_arr[$r]), yd1_v), _mm_cvtepi32_ps(sum1), $acc);
                        };
                    }
                    acc_row4!(w0, 0, a00);
                    acc_row4!(w1, 1, a01);
                    acc_row4!(w2, 2, a02);
                    acc_row4!(w3, 3, a03);
                }
                {
                    let (q4, y4d0, y4d1) = load_q8_1_pair_perm(y_packed, 4 * nb_q8 + bp * 2);
                    let (q5, y5d0, y5d1) = load_q8_1_pair_perm(y_packed, 5 * nb_q8 + bp * 2);
                    let b4_dp = dpbusd_epi32(zero, v_128, q4);
                    let b5_dp = dpbusd_epi32(zero, v_128, q5);
                    let b4 = _mm256_add_epi32(_mm512_castsi512_si256(b4_dp), _mm512_extracti64x4_epi64::<1>(b4_dp));
                    let b5 = _mm256_add_epi32(_mm512_castsi512_si256(b5_dp), _mm512_extracti64x4_epi64::<1>(b5_dp));
                    let yd0_v = _mm_setr_ps(y4d0, y5d0, 0.0, 0.0);
                    let yd1_v = _mm_setr_ps(y4d1, y5d1, 0.0, 0.0);

                    macro_rules! acc_row2 {
                        ($w:expr, $r:expr, $acc:ident) => {
                            let dp4 = dpbusd_epi32(zero, $w, q4);
                            let dp5 = dpbusd_epi32(zero, $w, q5);
                            let s4 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp4), _mm512_extracti64x4_epi64::<1>(dp4)), b4);
                            let s5 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp5), _mm512_extracti64x4_epi64::<1>(dp5)), b5);
                            let sum0 = hsum_4x_epi32_128_to_m128(
                                _mm256_castsi256_si128(s4),
                                _mm256_castsi256_si128(s5),
                                z128,
                                z128,
                            );
                            let sum1 = hsum_4x_epi32_128_to_m128(
                                _mm256_extracti128_si256::<1>(s4),
                                _mm256_extracti128_si256::<1>(s5),
                                z128,
                                z128,
                            );
                            $acc = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(d0_arr[$r]), yd0_v), _mm_cvtepi32_ps(sum0), $acc);
                            $acc = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(d1_arr[$r]), yd1_v), _mm_cvtepi32_ps(sum1), $acc);
                        };
                    }
                    acc_row2!(w0, 0, a10);
                    acc_row2!(w1, 1, a11);
                    acc_row2!(w2, 2, a12);
                    acc_row2!(w3, 3, a13);
                }
            }
            let row_base = rg * 4 - r0;
            let mut lo = [[0.0f32; 4]; 4];
            let mut hi = [[0.0f32; 4]; 4];
            _mm_storeu_ps(lo[0].as_mut_ptr(), a00);
            _mm_storeu_ps(lo[1].as_mut_ptr(), a01);
            _mm_storeu_ps(lo[2].as_mut_ptr(), a02);
            _mm_storeu_ps(lo[3].as_mut_ptr(), a03);
            _mm_storeu_ps(hi[0].as_mut_ptr(), a10);
            _mm_storeu_ps(hi[1].as_mut_ptr(), a11);
            _mm_storeu_ps(hi[2].as_mut_ptr(), a12);
            _mm_storeu_ps(hi[3].as_mut_ptr(), a13);
            for t in 0..4 {
                *out.add(t * out_stride + row_base) = lo[0][t];
                *out.add(t * out_stride + row_base + 1) = lo[1][t];
                *out.add(t * out_stride + row_base + 2) = lo[2][t];
                *out.add(t * out_stride + row_base + 3) = lo[3][t];
            }
            for t in 0..2 {
                *out.add((t + 4) * out_stride + row_base) = hi[0][t];
                *out.add((t + 4) * out_stride + row_base + 1) = hi[1][t];
                *out.add((t + 4) * out_stride + row_base + 2) = hi[2][t];
                *out.add((t + 4) * out_stride + row_base + 3) = hi[3][t];
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
    unsafe fn iq4_nl_m8(
        r4: *const BlockIq4NlR4,
        nb_pair: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8_1,
        out: *mut f32,
        out_stride: usize,
    ) {
        if nb_pair == 0 {
            return;
        }
        const BLK_BYTES: usize = core::mem::size_of::<BlockIq4NlR4>();
        let zero = _mm512_setzero_si512();
        let zf = _mm_setzero_ps();
        let mask0f = _mm256_set1_epi8(0x0f);
        let v_128 = _mm512_set1_epi8(-128i8);
        let lut_p128 =
            _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL_P128.as_ptr() as *const __m128i));
        let nb_q8 = nb_pair * 2;
        let end_blk = (r1 / 4) * nb_pair;

        for rg in (r0 / 4)..(r1 / 4) {
            let mut a00 = zf;
            let mut a01 = zf;
            let mut a02 = zf;
            let mut a03 = zf;
            let mut a10 = zf;
            let mut a11 = zf;
            let mut a12 = zf;
            let mut a13 = zf;
            let rg_base = rg * nb_pair;
            for bp in 0..nb_pair {
                let idx = rg_base + bp;
                if idx + 14 < end_blk {
                    prefetch_blk::<BLK_BYTES>(r4.add(idx + 14) as *const u8);
                }
                let blk = &*r4.add(idx);
                let d0_arr = cvt_f16x4_f32(&blk.d0);
                let d1_arr = cvt_f16x4_f32(&blk.d1);

                macro_rules! unpack_w {
                    ($r:expr) => {{
                        let q01 = _mm256_inserti128_si256::<1>(
                            _mm256_castsi128_si256(_mm_loadu_si128(blk.qs0[$r].as_ptr() as *const __m128i)),
                            _mm_loadu_si128(blk.qs1[$r].as_ptr() as *const __m128i),
                        );
                        let lo = _mm256_and_si256(q01, mask0f);
                        let hi = _mm256_and_si256(_mm256_srli_epi16(q01, 4), mask0f);
                        let nibs = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
                        _mm512_shuffle_epi8(lut_p128, nibs)
                    }};
                }
                let w0 = unpack_w!(0);
                let w1 = unpack_w!(1);
                let w2 = unpack_w!(2);
                let w3 = unpack_w!(3);

                macro_rules! half_step {
                    ($t_off:expr, $x0:ident, $x1:ident, $x2:ident, $x3:ident) => {
                        let (q0, y0d0, y0d1) = load_q8_1_pair_perm(y_packed, ($t_off) * nb_q8 + bp * 2);
                        let (q1, y1d0, y1d1) = load_q8_1_pair_perm(y_packed, ($t_off + 1) * nb_q8 + bp * 2);
                        let (q2, y2d0, y2d1) = load_q8_1_pair_perm(y_packed, ($t_off + 2) * nb_q8 + bp * 2);
                        let (q3, y3d0, y3d1) = load_q8_1_pair_perm(y_packed, ($t_off + 3) * nb_q8 + bp * 2);
                        let b0_dp = dpbusd_epi32(zero, v_128, q0);
                        let b1_dp = dpbusd_epi32(zero, v_128, q1);
                        let b2_dp = dpbusd_epi32(zero, v_128, q2);
                        let b3_dp = dpbusd_epi32(zero, v_128, q3);
                        let b0 = _mm256_add_epi32(_mm512_castsi512_si256(b0_dp), _mm512_extracti64x4_epi64::<1>(b0_dp));
                        let b1 = _mm256_add_epi32(_mm512_castsi512_si256(b1_dp), _mm512_extracti64x4_epi64::<1>(b1_dp));
                        let b2 = _mm256_add_epi32(_mm512_castsi512_si256(b2_dp), _mm512_extracti64x4_epi64::<1>(b2_dp));
                        let b3 = _mm256_add_epi32(_mm512_castsi512_si256(b3_dp), _mm512_extracti64x4_epi64::<1>(b3_dp));
                        let yd0_v = _mm_setr_ps(y0d0, y1d0, y2d0, y3d0);
                        let yd1_v = _mm_setr_ps(y0d1, y1d1, y2d1, y3d1);

                        macro_rules! acc_row {
                            ($w:expr, $r:expr, $acc:ident) => {
                                let dp0 = dpbusd_epi32(zero, $w, q0);
                                let dp1 = dpbusd_epi32(zero, $w, q1);
                                let dp2 = dpbusd_epi32(zero, $w, q2);
                                let dp3 = dpbusd_epi32(zero, $w, q3);
                                let s0 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp0), _mm512_extracti64x4_epi64::<1>(dp0)), b0);
                                let s1 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp1), _mm512_extracti64x4_epi64::<1>(dp1)), b1);
                                let s2 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp2), _mm512_extracti64x4_epi64::<1>(dp2)), b2);
                                let s3 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(dp3), _mm512_extracti64x4_epi64::<1>(dp3)), b3);
                                let sum0 = hsum_4x_epi32_128_to_m128(
                                    _mm256_castsi256_si128(s0),
                                    _mm256_castsi256_si128(s1),
                                    _mm256_castsi256_si128(s2),
                                    _mm256_castsi256_si128(s3),
                                );
                                let sum1 = hsum_4x_epi32_128_to_m128(
                                    _mm256_extracti128_si256::<1>(s0),
                                    _mm256_extracti128_si256::<1>(s1),
                                    _mm256_extracti128_si256::<1>(s2),
                                    _mm256_extracti128_si256::<1>(s3),
                                );
                                $acc = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(d0_arr[$r]), yd0_v), _mm_cvtepi32_ps(sum0), $acc);
                                $acc = _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(d1_arr[$r]), yd1_v), _mm_cvtepi32_ps(sum1), $acc);
                            };
                        }
                        acc_row!(w0, 0, $x0);
                        acc_row!(w1, 1, $x1);
                        acc_row!(w2, 2, $x2);
                        acc_row!(w3, 3, $x3);
                    };
                }
                half_step!(0, a00, a01, a02, a03);
                half_step!(4, a10, a11, a12, a13);
            }
            let row_base = rg * 4 - r0;
            let mut lo = [[0.0f32; 4]; 4];
            let mut hi = [[0.0f32; 4]; 4];
            _mm_storeu_ps(lo[0].as_mut_ptr(), a00);
            _mm_storeu_ps(lo[1].as_mut_ptr(), a01);
            _mm_storeu_ps(lo[2].as_mut_ptr(), a02);
            _mm_storeu_ps(lo[3].as_mut_ptr(), a03);
            _mm_storeu_ps(hi[0].as_mut_ptr(), a10);
            _mm_storeu_ps(hi[1].as_mut_ptr(), a11);
            _mm_storeu_ps(hi[2].as_mut_ptr(), a12);
            _mm_storeu_ps(hi[3].as_mut_ptr(), a13);
            for t in 0..4 {
                *out.add(t * out_stride + row_base) = lo[0][t];
                *out.add(t * out_stride + row_base + 1) = lo[1][t];
                *out.add(t * out_stride + row_base + 2) = lo[2][t];
                *out.add(t * out_stride + row_base + 3) = lo[3][t];
                *out.add((t + 4) * out_stride + row_base) = hi[0][t];
                *out.add((t + 4) * out_stride + row_base + 1) = hi[1][t];
                *out.add((t + 4) * out_stride + row_base + 2) = hi[2][t];
                *out.add((t + 4) * out_stride + row_base + 3) = hi[3][t];
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
    pub unsafe fn dispatch_iq4_nl_r4_vnni(
        r4: *const BlockIq4NlR4,
        nb_pair: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8_1,
        m: usize,
        out: *mut f32,
        out_stride: usize,
    ) {
        if nb_pair == 0 {
            return;
        }
        let nb_q8 = nb_pair * 2;
        match m {
            1 => iq4_nl_m1(r4, nb_pair, r0, r1, y_packed, out, out_stride),
            2 => iq4_nl_m2(r4, nb_pair, r0, r1, y_packed, out, out_stride),
            3 => iq4_nl_m3(r4, nb_pair, r0, r1, y_packed, out, out_stride),
            4 => iq4_nl_m4(r4, nb_pair, r0, r1, y_packed, out, out_stride),
            6 => iq4_nl_m6(r4, nb_pair, r0, r1, y_packed, out, out_stride),
            8 => iq4_nl_m8(r4, nb_pair, r0, r1, y_packed, out, out_stride),
            _ => {
                let mut rb = r0;
                while rb < r1 {
                    let re = (rb + 64).min(r1);
                    let mut to = 0usize;
                    while to < m {
                        let rem = m - to;
                        let yp = y_packed.add(to * nb_q8);
                        let op = out.add(to * out_stride + (rb - r0));
                        if rem >= 8 {
                            iq4_nl_m8(r4, nb_pair, rb, re, yp, op, out_stride);
                            to += 8;
                        } else if rem == 6 {
                            iq4_nl_m6(r4, nb_pair, rb, re, yp, op, out_stride);
                            to += 6;
                        } else if rem >= 4 {
                            iq4_nl_m4(r4, nb_pair, rb, re, yp, op, out_stride);
                            to += 4;
                        } else if rem == 3 {
                            iq4_nl_m3(r4, nb_pair, rb, re, yp, op, out_stride);
                            to += 3;
                        } else if rem >= 2 {
                            iq4_nl_m2(r4, nb_pair, rb, re, yp, op, out_stride);
                            to += 2;
                        } else {
                            iq4_nl_m1(r4, nb_pair, rb, re, yp, op, out_stride);
                            to += 1;
                        }
                    }
                    rb = re;
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn q2_0_consts() -> (__m512i, __m512i, __m512i, __m512i) {
        const IDX_LO: [u16; 32] = [
            0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4, 8, 8, 8, 8, 8, 8, 8, 8, 12, 12, 12,
            12, 12, 12, 12, 12,
        ];
        const IDX_HI: [u16; 32] = [
            16, 16, 16, 16, 16, 16, 16, 16, 20, 20, 20, 20, 20, 20, 20, 20, 24, 24, 24, 24, 24,
            24, 24, 24, 28, 28, 28, 28, 28, 28, 28, 28,
        ];
        const SH: [u16; 32] = [
            0, 2, 4, 6, 8, 10, 12, 14, 0, 2, 4, 6, 8, 10, 12, 14, 0, 2, 4, 6, 8, 10, 12, 14, 0, 2,
            4, 6, 8, 10, 12, 14,
        ];
        (
            _mm512_loadu_si512(IDX_LO.as_ptr() as *const __m512i),
            _mm512_loadu_si512(IDX_HI.as_ptr() as *const __m512i),
            _mm512_loadu_si512(SH.as_ptr() as *const __m512i),
            _mm512_set1_epi16(3),
        )
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
    unsafe fn q2_0_m1(
        r4: *const BlockQ20R4,
        nb: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8_1,
        out: *mut f32,
        _out_stride: usize,
    ) {
        if nb == 0 {
            return;
        }
        const BLK_BYTES: usize = core::mem::size_of::<BlockQ20R4>();
        let zero = _mm512_setzero_si512();
        let zf = _mm512_setzero_ps();
        let (idx_lo, idx_hi, sh, m3) = q2_0_consts();
        let end_blk = (r1 / 4) * nb;

        for rg in (r0 / 4)..(r1 / 4) {
            let mut acc0 = zf;
            let mut acc1 = zf;
            let mut acc2 = zf;
            let mut acc3 = zf;
            let mut corr = _mm_setzero_ps();
            let rg_base = rg * nb;
            for b in 0..nb {
                let idx = rg_base + b;
                if idx + 24 < end_blk {
                    prefetch_blk::<BLK_BYTES>(r4.add(idx + 24) as *const u8);
                }
                let blk = &*r4.add(idx);
                let d_v = cvt_f16x4_m128(&blk.d);
                let (q64, yd0, yd1, hx01) = load_q8_1_pair(y_packed, b * 2);
                corr = _mm_fmadd_ps(d_v, _mm_set1_ps(hx01), corr);
                let s0_v = _mm_mul_ps(d_v, _mm_set1_ps(yd0));
                let s1_v = _mm_mul_ps(d_v, _mm_set1_ps(yd1));

                macro_rules! row_step {
                    ($r:expr, $shuf:expr, $acc:ident) => {
                        let w_u8 = unpack64_q2_0(blk.qs[$r].as_ptr(), idx_lo, idx_hi, sh, m3);
                        let dp = dpbusd_epi32(zero, w_u8, q64);
                        let scale = _mm512_insertf32x8::<1>(
                            _mm512_castps256_ps512(_mm256_broadcastss_ps(_mm_permute_ps::<$shuf>(s0_v))),
                            _mm256_broadcastss_ps(_mm_permute_ps::<$shuf>(s1_v)),
                        );
                        $acc = _mm512_fmadd_ps(scale, _mm512_cvtepi32_ps(dp), $acc);
                    };
                }
                row_step!(0, 0x00, acc0);
                row_step!(1, 0x55, acc1);
                row_step!(2, 0xaa, acc2);
                row_step!(3, 0xff, acc3);
            }
            let row_base = rg * 4 - r0;
            let sums = _mm_setr_ps(
                hsum_ps_256(_mm256_add_ps(
                    _mm512_castps512_ps256(acc0),
                    _mm512_extractf32x8_ps::<1>(acc0),
                )),
                hsum_ps_256(_mm256_add_ps(
                    _mm512_castps512_ps256(acc1),
                    _mm512_extractf32x8_ps::<1>(acc1),
                )),
                hsum_ps_256(_mm256_add_ps(
                    _mm512_castps512_ps256(acc2),
                    _mm512_extractf32x8_ps::<1>(acc2),
                )),
                hsum_ps_256(_mm256_add_ps(
                    _mm512_castps512_ps256(acc3),
                    _mm512_extractf32x8_ps::<1>(acc3),
                )),
            );
            _mm_storeu_ps(out.add(row_base), _mm_sub_ps(sums, corr));
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
    unsafe fn q2_0_m2(
        r4: *const BlockQ20R4,
        nb: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8_1,
        out: *mut f32,
        out_stride: usize,
    ) {
        if nb == 0 {
            return;
        }
        const BLK_BYTES: usize = core::mem::size_of::<BlockQ20R4>();
        let zero = _mm512_setzero_si512();
        let zf = _mm512_setzero_ps();
        let (idx_lo, idx_hi, sh, m3) = q2_0_consts();
        let nb_q8 = nb * 2;
        let end_blk = (r1 / 4) * nb;

        for rg in (r0 / 4)..(r1 / 4) {
            let mut a00 = zf;
            let mut a01 = zf;
            let mut a02 = zf;
            let mut a03 = zf;
            let mut a10 = zf;
            let mut a11 = zf;
            let mut a12 = zf;
            let mut a13 = zf;
            let mut corr0 = _mm_setzero_ps();
            let mut corr1 = _mm_setzero_ps();
            let rg_base = rg * nb;
            for b in 0..nb {
                let idx = rg_base + b;
                if idx + 24 < end_blk {
                    prefetch_blk::<BLK_BYTES>(r4.add(idx + 24) as *const u8);
                }
                let blk = &*r4.add(idx);
                let d_v = cvt_f16x4_m128(&blk.d);
                let (q0, y0d0, y0d1, hx0) = load_q8_1_pair(y_packed, b * 2);
                let (q1, y1d0, y1d1, hx1) = load_q8_1_pair(y_packed, nb_q8 + b * 2);
                corr0 = _mm_fmadd_ps(d_v, _mm_set1_ps(hx0), corr0);
                corr1 = _mm_fmadd_ps(d_v, _mm_set1_ps(hx1), corr1);
                let s00_v = _mm_mul_ps(d_v, _mm_set1_ps(y0d0));
                let s01_v = _mm_mul_ps(d_v, _mm_set1_ps(y0d1));
                let s10_v = _mm_mul_ps(d_v, _mm_set1_ps(y1d0));
                let s11_v = _mm_mul_ps(d_v, _mm_set1_ps(y1d1));

                macro_rules! row_step {
                    ($r:expr, $shuf:expr, $x0:ident, $x1:ident) => {
                        let w_u8 = unpack64_q2_0(blk.qs[$r].as_ptr(), idx_lo, idx_hi, sh, m3);
                        let dp0 = dpbusd_epi32(zero, w_u8, q0);
                        let dp1 = dpbusd_epi32(zero, w_u8, q1);
                        let sc0 = _mm512_insertf32x8::<1>(
                            _mm512_castps256_ps512(_mm256_broadcastss_ps(_mm_permute_ps::<$shuf>(s00_v))),
                            _mm256_broadcastss_ps(_mm_permute_ps::<$shuf>(s01_v)),
                        );
                        let sc1 = _mm512_insertf32x8::<1>(
                            _mm512_castps256_ps512(_mm256_broadcastss_ps(_mm_permute_ps::<$shuf>(s10_v))),
                            _mm256_broadcastss_ps(_mm_permute_ps::<$shuf>(s11_v)),
                        );
                        $x0 = _mm512_fmadd_ps(sc0, _mm512_cvtepi32_ps(dp0), $x0);
                        $x1 = _mm512_fmadd_ps(sc1, _mm512_cvtepi32_ps(dp1), $x1);
                    };
                }
                row_step!(0, 0x00, a00, a10);
                row_step!(1, 0x55, a01, a11);
                row_step!(2, 0xaa, a02, a12);
                row_step!(3, 0xff, a03, a13);
            }
            let row_base = rg * 4 - r0;
            let s0 = _mm_setr_ps(
                hsum_ps_256(_mm256_add_ps(
                    _mm512_castps512_ps256(a00),
                    _mm512_extractf32x8_ps::<1>(a00),
                )),
                hsum_ps_256(_mm256_add_ps(
                    _mm512_castps512_ps256(a01),
                    _mm512_extractf32x8_ps::<1>(a01),
                )),
                hsum_ps_256(_mm256_add_ps(
                    _mm512_castps512_ps256(a02),
                    _mm512_extractf32x8_ps::<1>(a02),
                )),
                hsum_ps_256(_mm256_add_ps(
                    _mm512_castps512_ps256(a03),
                    _mm512_extractf32x8_ps::<1>(a03),
                )),
            );
            let s1 = _mm_setr_ps(
                hsum_ps_256(_mm256_add_ps(
                    _mm512_castps512_ps256(a10),
                    _mm512_extractf32x8_ps::<1>(a10),
                )),
                hsum_ps_256(_mm256_add_ps(
                    _mm512_castps512_ps256(a11),
                    _mm512_extractf32x8_ps::<1>(a11),
                )),
                hsum_ps_256(_mm256_add_ps(
                    _mm512_castps512_ps256(a12),
                    _mm512_extractf32x8_ps::<1>(a12),
                )),
                hsum_ps_256(_mm256_add_ps(
                    _mm512_castps512_ps256(a13),
                    _mm512_extractf32x8_ps::<1>(a13),
                )),
            );
            _mm_storeu_ps(out.add(row_base), _mm_sub_ps(s0, corr0));
            _mm_storeu_ps(out.add(out_stride + row_base), _mm_sub_ps(s1, corr1));
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
    unsafe fn q2_0_m3(
        r4: *const BlockQ20R4,
        nb: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8_1,
        out: *mut f32,
        out_stride: usize,
    ) {
        if nb == 0 {
            return;
        }
        const BLK_BYTES: usize = core::mem::size_of::<BlockQ20R4>();
        let zero = _mm512_setzero_si512();
        let z256 = _mm256_setzero_si256();
        let zf = _mm_setzero_ps();
        let (idx_lo, idx_hi, sh, m3) = q2_0_consts();
        let nb_q8 = nb * 2;
        let end_blk = (r1 / 4) * nb;

        for rg in (r0 / 4)..(r1 / 4) {
            let mut acc0 = zf;
            let mut acc1 = zf;
            let mut acc2 = zf;
            let mut acc3 = zf;
            let rg_base = rg * nb;
            for b in 0..nb {
                let idx = rg_base + b;
                if idx + 24 < end_blk {
                    prefetch_blk::<BLK_BYTES>(r4.add(idx + 24) as *const u8);
                }
                let blk = &*r4.add(idx);
                let d_arr = cvt_f16x4_f32(&blk.d);
                let (q0, y0d0, y0d1, hx0) = load_q8_1_pair(y_packed, b * 2);
                let (q1, y1d0, y1d1, hx1) = load_q8_1_pair(y_packed, nb_q8 + b * 2);
                let (q2, y2d0, y2d1, hx2) = load_q8_1_pair(y_packed, 2 * nb_q8 + b * 2);
                let yd0_v = _mm_setr_ps(y0d0, y1d0, y2d0, 0.0);
                let yd1_v = _mm_setr_ps(y0d1, y1d1, y2d1, 0.0);
                let hx_v = _mm_setr_ps(hx0, hx1, hx2, 0.0);

                macro_rules! row_step {
                    ($r:expr, $acc:ident) => {
                        let w_u8 = unpack64_q2_0(blk.qs[$r].as_ptr(), idx_lo, idx_hi, sh, m3);
                        let dp0 = dpbusd_epi32(zero, w_u8, q0);
                        let dp1 = dpbusd_epi32(zero, w_u8, q1);
                        let dp2 = dpbusd_epi32(zero, w_u8, q2);
                        let sum0 = hsum_4x_epi32_256_to_m128(
                            _mm512_castsi512_si256(dp0),
                            _mm512_castsi512_si256(dp1),
                            _mm512_castsi512_si256(dp2),
                            z256,
                        );
                        let sum1 = hsum_4x_epi32_256_to_m128(
                            _mm512_extracti64x4_epi64::<1>(dp0),
                            _mm512_extracti64x4_epi64::<1>(dp1),
                            _mm512_extracti64x4_epi64::<1>(dp2),
                            z256,
                        );
                        let term = _mm_sub_ps(
                            _mm_fmadd_ps(
                                yd0_v,
                                _mm_cvtepi32_ps(sum0),
                                _mm_mul_ps(yd1_v, _mm_cvtepi32_ps(sum1)),
                            ),
                            hx_v,
                        );
                        $acc = _mm_fmadd_ps(_mm_set1_ps(d_arr[$r]), term, $acc);
                    };
                }
                row_step!(0, acc0);
                row_step!(1, acc1);
                row_step!(2, acc2);
                row_step!(3, acc3);
            }
            let row_base = rg * 4 - r0;
            let mut v0 = [0.0f32; 4];
            let mut v1 = [0.0f32; 4];
            let mut v2 = [0.0f32; 4];
            let mut v3 = [0.0f32; 4];
            _mm_storeu_ps(v0.as_mut_ptr(), acc0);
            _mm_storeu_ps(v1.as_mut_ptr(), acc1);
            _mm_storeu_ps(v2.as_mut_ptr(), acc2);
            _mm_storeu_ps(v3.as_mut_ptr(), acc3);
            for t in 0..3 {
                *out.add(t * out_stride + row_base) = v0[t];
                *out.add(t * out_stride + row_base + 1) = v1[t];
                *out.add(t * out_stride + row_base + 2) = v2[t];
                *out.add(t * out_stride + row_base + 3) = v3[t];
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
    unsafe fn q2_0_m4(
        r4: *const BlockQ20R4,
        nb: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8_1,
        out: *mut f32,
        out_stride: usize,
    ) {
        if nb == 0 {
            return;
        }
        const BLK_BYTES: usize = core::mem::size_of::<BlockQ20R4>();
        let zero = _mm512_setzero_si512();
        let zf = _mm_setzero_ps();
        let (idx_lo, idx_hi, sh, m3) = q2_0_consts();
        let nb_q8 = nb * 2;
        let end_blk = (r1 / 4) * nb;

        for rg in (r0 / 4)..(r1 / 4) {
            let mut acc0 = zf;
            let mut acc1 = zf;
            let mut acc2 = zf;
            let mut acc3 = zf;
            let rg_base = rg * nb;
            for b in 0..nb {
                let idx = rg_base + b;
                if idx + 24 < end_blk {
                    prefetch_blk::<BLK_BYTES>(r4.add(idx + 24) as *const u8);
                }
                let blk = &*r4.add(idx);
                let d_arr = cvt_f16x4_f32(&blk.d);
                let (q0, y0d0, y0d1, hx0) = load_q8_1_pair(y_packed, b * 2);
                let (q1, y1d0, y1d1, hx1) = load_q8_1_pair(y_packed, nb_q8 + b * 2);
                let (q2, y2d0, y2d1, hx2) = load_q8_1_pair(y_packed, 2 * nb_q8 + b * 2);
                let (q3, y3d0, y3d1, hx3) = load_q8_1_pair(y_packed, 3 * nb_q8 + b * 2);
                let yd0_v = _mm_setr_ps(y0d0, y1d0, y2d0, y3d0);
                let yd1_v = _mm_setr_ps(y0d1, y1d1, y2d1, y3d1);
                let hx_v = _mm_setr_ps(hx0, hx1, hx2, hx3);

                macro_rules! row_step {
                    ($r:expr, $acc:ident) => {
                        let w_u8 = unpack64_q2_0(blk.qs[$r].as_ptr(), idx_lo, idx_hi, sh, m3);
                        let dp0 = dpbusd_epi32(zero, w_u8, q0);
                        let dp1 = dpbusd_epi32(zero, w_u8, q1);
                        let dp2 = dpbusd_epi32(zero, w_u8, q2);
                        let dp3 = dpbusd_epi32(zero, w_u8, q3);
                        let sum0 = hsum_4x_epi32_256_to_m128(
                            _mm512_castsi512_si256(dp0),
                            _mm512_castsi512_si256(dp1),
                            _mm512_castsi512_si256(dp2),
                            _mm512_castsi512_si256(dp3),
                        );
                        let sum1 = hsum_4x_epi32_256_to_m128(
                            _mm512_extracti64x4_epi64::<1>(dp0),
                            _mm512_extracti64x4_epi64::<1>(dp1),
                            _mm512_extracti64x4_epi64::<1>(dp2),
                            _mm512_extracti64x4_epi64::<1>(dp3),
                        );
                        let term = _mm_sub_ps(
                            _mm_fmadd_ps(
                                yd0_v,
                                _mm_cvtepi32_ps(sum0),
                                _mm_mul_ps(yd1_v, _mm_cvtepi32_ps(sum1)),
                            ),
                            hx_v,
                        );
                        $acc = _mm_fmadd_ps(_mm_set1_ps(d_arr[$r]), term, $acc);
                    };
                }
                row_step!(0, acc0);
                row_step!(1, acc1);
                row_step!(2, acc2);
                row_step!(3, acc3);
            }
            let row_base = rg * 4 - r0;
            let mut v0 = [0.0f32; 4];
            let mut v1 = [0.0f32; 4];
            let mut v2 = [0.0f32; 4];
            let mut v3 = [0.0f32; 4];
            _mm_storeu_ps(v0.as_mut_ptr(), acc0);
            _mm_storeu_ps(v1.as_mut_ptr(), acc1);
            _mm_storeu_ps(v2.as_mut_ptr(), acc2);
            _mm_storeu_ps(v3.as_mut_ptr(), acc3);
            for t in 0..4 {
                *out.add(t * out_stride + row_base) = v0[t];
                *out.add(t * out_stride + row_base + 1) = v1[t];
                *out.add(t * out_stride + row_base + 2) = v2[t];
                *out.add(t * out_stride + row_base + 3) = v3[t];
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
    unsafe fn q2_0_m6(
        r4: *const BlockQ20R4,
        nb: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8_1,
        out: *mut f32,
        out_stride: usize,
    ) {
        if nb == 0 {
            return;
        }
        const BLK_BYTES: usize = core::mem::size_of::<BlockQ20R4>();
        let zero = _mm512_setzero_si512();
        let z256 = _mm256_setzero_si256();
        let zf = _mm_setzero_ps();
        let (idx_lo, idx_hi, sh, m3) = q2_0_consts();
        let nb_q8 = nb * 2;
        let end_blk = (r1 / 4) * nb;

        for rg in (r0 / 4)..(r1 / 4) {
            let mut a00 = zf;
            let mut a01 = zf;
            let mut a02 = zf;
            let mut a03 = zf;
            let mut a10 = zf;
            let mut a11 = zf;
            let mut a12 = zf;
            let mut a13 = zf;
            let rg_base = rg * nb;
            for b in 0..nb {
                let idx = rg_base + b;
                if idx + 24 < end_blk {
                    prefetch_blk::<BLK_BYTES>(r4.add(idx + 24) as *const u8);
                }
                let blk = &*r4.add(idx);
                let d_arr = cvt_f16x4_f32(&blk.d);
                let w0 = unpack64_q2_0(blk.qs[0].as_ptr(), idx_lo, idx_hi, sh, m3);
                let w1 = unpack64_q2_0(blk.qs[1].as_ptr(), idx_lo, idx_hi, sh, m3);
                let w2 = unpack64_q2_0(blk.qs[2].as_ptr(), idx_lo, idx_hi, sh, m3);
                let w3 = unpack64_q2_0(blk.qs[3].as_ptr(), idx_lo, idx_hi, sh, m3);

                {
                    let (q0, y0d0, y0d1, hx0) = load_q8_1_pair(y_packed, b * 2);
                    let (q1, y1d0, y1d1, hx1) = load_q8_1_pair(y_packed, nb_q8 + b * 2);
                    let (q2, y2d0, y2d1, hx2) = load_q8_1_pair(y_packed, 2 * nb_q8 + b * 2);
                    let (q3, y3d0, y3d1, hx3) = load_q8_1_pair(y_packed, 3 * nb_q8 + b * 2);
                    let yd0_v = _mm_setr_ps(y0d0, y1d0, y2d0, y3d0);
                    let yd1_v = _mm_setr_ps(y0d1, y1d1, y2d1, y3d1);
                    let hx_v = _mm_setr_ps(hx0, hx1, hx2, hx3);

                    macro_rules! acc_row4 {
                        ($w:expr, $r:expr, $acc:ident) => {
                            let dp0 = dpbusd_epi32(zero, $w, q0);
                            let dp1 = dpbusd_epi32(zero, $w, q1);
                            let dp2 = dpbusd_epi32(zero, $w, q2);
                            let dp3 = dpbusd_epi32(zero, $w, q3);
                            let sum0 = hsum_4x_epi32_256_to_m128(
                                _mm512_castsi512_si256(dp0),
                                _mm512_castsi512_si256(dp1),
                                _mm512_castsi512_si256(dp2),
                                _mm512_castsi512_si256(dp3),
                            );
                            let sum1 = hsum_4x_epi32_256_to_m128(
                                _mm512_extracti64x4_epi64::<1>(dp0),
                                _mm512_extracti64x4_epi64::<1>(dp1),
                                _mm512_extracti64x4_epi64::<1>(dp2),
                                _mm512_extracti64x4_epi64::<1>(dp3),
                            );
                            let term = _mm_sub_ps(
                                _mm_fmadd_ps(
                                    yd0_v,
                                    _mm_cvtepi32_ps(sum0),
                                    _mm_mul_ps(yd1_v, _mm_cvtepi32_ps(sum1)),
                                ),
                                hx_v,
                            );
                            $acc = _mm_fmadd_ps(_mm_set1_ps(d_arr[$r]), term, $acc);
                        };
                    }
                    acc_row4!(w0, 0, a00);
                    acc_row4!(w1, 1, a01);
                    acc_row4!(w2, 2, a02);
                    acc_row4!(w3, 3, a03);
                }
                {
                    let (q4, y4d0, y4d1, hx4) = load_q8_1_pair(y_packed, 4 * nb_q8 + b * 2);
                    let (q5, y5d0, y5d1, hx5) = load_q8_1_pair(y_packed, 5 * nb_q8 + b * 2);
                    let yd0_v = _mm_setr_ps(y4d0, y5d0, 0.0, 0.0);
                    let yd1_v = _mm_setr_ps(y4d1, y5d1, 0.0, 0.0);
                    let hx_v = _mm_setr_ps(hx4, hx5, 0.0, 0.0);

                    macro_rules! acc_row2 {
                        ($w:expr, $r:expr, $acc:ident) => {
                            let dp4 = dpbusd_epi32(zero, $w, q4);
                            let dp5 = dpbusd_epi32(zero, $w, q5);
                            let sum0 = hsum_4x_epi32_256_to_m128(
                                _mm512_castsi512_si256(dp4),
                                _mm512_castsi512_si256(dp5),
                                z256,
                                z256,
                            );
                            let sum1 = hsum_4x_epi32_256_to_m128(
                                _mm512_extracti64x4_epi64::<1>(dp4),
                                _mm512_extracti64x4_epi64::<1>(dp5),
                                z256,
                                z256,
                            );
                            let term = _mm_sub_ps(
                                _mm_fmadd_ps(
                                    yd0_v,
                                    _mm_cvtepi32_ps(sum0),
                                    _mm_mul_ps(yd1_v, _mm_cvtepi32_ps(sum1)),
                                ),
                                hx_v,
                            );
                            $acc = _mm_fmadd_ps(_mm_set1_ps(d_arr[$r]), term, $acc);
                        };
                    }
                    acc_row2!(w0, 0, a10);
                    acc_row2!(w1, 1, a11);
                    acc_row2!(w2, 2, a12);
                    acc_row2!(w3, 3, a13);
                }
            }
            let row_base = rg * 4 - r0;
            let mut lo = [[0.0f32; 4]; 4];
            let mut hi = [[0.0f32; 4]; 4];
            _mm_storeu_ps(lo[0].as_mut_ptr(), a00);
            _mm_storeu_ps(lo[1].as_mut_ptr(), a01);
            _mm_storeu_ps(lo[2].as_mut_ptr(), a02);
            _mm_storeu_ps(lo[3].as_mut_ptr(), a03);
            _mm_storeu_ps(hi[0].as_mut_ptr(), a10);
            _mm_storeu_ps(hi[1].as_mut_ptr(), a11);
            _mm_storeu_ps(hi[2].as_mut_ptr(), a12);
            _mm_storeu_ps(hi[3].as_mut_ptr(), a13);
            for t in 0..4 {
                *out.add(t * out_stride + row_base) = lo[0][t];
                *out.add(t * out_stride + row_base + 1) = lo[1][t];
                *out.add(t * out_stride + row_base + 2) = lo[2][t];
                *out.add(t * out_stride + row_base + 3) = lo[3][t];
            }
            for t in 0..2 {
                *out.add((t + 4) * out_stride + row_base) = hi[0][t];
                *out.add((t + 4) * out_stride + row_base + 1) = hi[1][t];
                *out.add((t + 4) * out_stride + row_base + 2) = hi[2][t];
                *out.add((t + 4) * out_stride + row_base + 3) = hi[3][t];
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
    unsafe fn q2_0_m8(
        r4: *const BlockQ20R4,
        nb: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8_1,
        out: *mut f32,
        out_stride: usize,
    ) {
        if nb == 0 {
            return;
        }
        const BLK_BYTES: usize = core::mem::size_of::<BlockQ20R4>();
        let zero = _mm512_setzero_si512();
        let zf = _mm_setzero_ps();
        let (idx_lo, idx_hi, sh, m3) = q2_0_consts();
        let nb_q8 = nb * 2;
        let end_blk = (r1 / 4) * nb;

        for rg in (r0 / 4)..(r1 / 4) {
            let mut a00 = zf;
            let mut a01 = zf;
            let mut a02 = zf;
            let mut a03 = zf;
            let mut a10 = zf;
            let mut a11 = zf;
            let mut a12 = zf;
            let mut a13 = zf;
            let rg_base = rg * nb;
            for b in 0..nb {
                let idx = rg_base + b;
                if idx + 24 < end_blk {
                    prefetch_blk::<BLK_BYTES>(r4.add(idx + 24) as *const u8);
                }
                let blk = &*r4.add(idx);
                let d_arr = cvt_f16x4_f32(&blk.d);
                let w0 = unpack64_q2_0(blk.qs[0].as_ptr(), idx_lo, idx_hi, sh, m3);
                let w1 = unpack64_q2_0(blk.qs[1].as_ptr(), idx_lo, idx_hi, sh, m3);
                let w2 = unpack64_q2_0(blk.qs[2].as_ptr(), idx_lo, idx_hi, sh, m3);
                let w3 = unpack64_q2_0(blk.qs[3].as_ptr(), idx_lo, idx_hi, sh, m3);

                macro_rules! half_step {
                    ($t_off:expr, $x0:ident, $x1:ident, $x2:ident, $x3:ident) => {
                        let (q0, y0d0, y0d1, hx0) = load_q8_1_pair(y_packed, ($t_off) * nb_q8 + b * 2);
                        let (q1, y1d0, y1d1, hx1) = load_q8_1_pair(y_packed, ($t_off + 1) * nb_q8 + b * 2);
                        let (q2, y2d0, y2d1, hx2) = load_q8_1_pair(y_packed, ($t_off + 2) * nb_q8 + b * 2);
                        let (q3, y3d0, y3d1, hx3) = load_q8_1_pair(y_packed, ($t_off + 3) * nb_q8 + b * 2);
                        let yd0_v = _mm_setr_ps(y0d0, y1d0, y2d0, y3d0);
                        let yd1_v = _mm_setr_ps(y0d1, y1d1, y2d1, y3d1);
                        let hx_v = _mm_setr_ps(hx0, hx1, hx2, hx3);

                        macro_rules! acc_row {
                            ($w:expr, $r:expr, $acc:ident) => {
                                let dp0 = dpbusd_epi32(zero, $w, q0);
                                let dp1 = dpbusd_epi32(zero, $w, q1);
                                let dp2 = dpbusd_epi32(zero, $w, q2);
                                let dp3 = dpbusd_epi32(zero, $w, q3);
                                let sum0 = hsum_4x_epi32_256_to_m128(
                                    _mm512_castsi512_si256(dp0),
                                    _mm512_castsi512_si256(dp1),
                                    _mm512_castsi512_si256(dp2),
                                    _mm512_castsi512_si256(dp3),
                                );
                                let sum1 = hsum_4x_epi32_256_to_m128(
                                    _mm512_extracti64x4_epi64::<1>(dp0),
                                    _mm512_extracti64x4_epi64::<1>(dp1),
                                    _mm512_extracti64x4_epi64::<1>(dp2),
                                    _mm512_extracti64x4_epi64::<1>(dp3),
                                );
                                let term = _mm_sub_ps(
                                    _mm_fmadd_ps(
                                        yd0_v,
                                        _mm_cvtepi32_ps(sum0),
                                        _mm_mul_ps(yd1_v, _mm_cvtepi32_ps(sum1)),
                                    ),
                                    hx_v,
                                );
                                $acc = _mm_fmadd_ps(_mm_set1_ps(d_arr[$r]), term, $acc);
                            };
                        }
                        acc_row!(w0, 0, $x0);
                        acc_row!(w1, 1, $x1);
                        acc_row!(w2, 2, $x2);
                        acc_row!(w3, 3, $x3);
                    };
                }
                half_step!(0, a00, a01, a02, a03);
                half_step!(4, a10, a11, a12, a13);
            }
            let row_base = rg * 4 - r0;
            let mut lo = [[0.0f32; 4]; 4];
            let mut hi = [[0.0f32; 4]; 4];
            _mm_storeu_ps(lo[0].as_mut_ptr(), a00);
            _mm_storeu_ps(lo[1].as_mut_ptr(), a01);
            _mm_storeu_ps(lo[2].as_mut_ptr(), a02);
            _mm_storeu_ps(lo[3].as_mut_ptr(), a03);
            _mm_storeu_ps(hi[0].as_mut_ptr(), a10);
            _mm_storeu_ps(hi[1].as_mut_ptr(), a11);
            _mm_storeu_ps(hi[2].as_mut_ptr(), a12);
            _mm_storeu_ps(hi[3].as_mut_ptr(), a13);
            for t in 0..4 {
                *out.add(t * out_stride + row_base) = lo[0][t];
                *out.add(t * out_stride + row_base + 1) = lo[1][t];
                *out.add(t * out_stride + row_base + 2) = lo[2][t];
                *out.add(t * out_stride + row_base + 3) = lo[3][t];
                *out.add((t + 4) * out_stride + row_base) = hi[0][t];
                *out.add((t + 4) * out_stride + row_base + 1) = hi[1][t];
                *out.add((t + 4) * out_stride + row_base + 2) = hi[2][t];
                *out.add((t + 4) * out_stride + row_base + 3) = hi[3][t];
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,ssse3,fma,f16c")]
    pub unsafe fn dispatch_q2_0_r4_vnni(
        r4: *const BlockQ20R4,
        nb: usize,
        r0: usize,
        r1: usize,
        y_packed: *const BlockQ8_1,
        m: usize,
        out: *mut f32,
        out_stride: usize,
    ) {
        if nb == 0 {
            return;
        }
        let nb_q8 = nb * 2;
        match m {
            1 => q2_0_m1(r4, nb, r0, r1, y_packed, out, out_stride),
            2 => q2_0_m2(r4, nb, r0, r1, y_packed, out, out_stride),
            3 => q2_0_m3(r4, nb, r0, r1, y_packed, out, out_stride),
            4 => q2_0_m4(r4, nb, r0, r1, y_packed, out, out_stride),
            6 => q2_0_m6(r4, nb, r0, r1, y_packed, out, out_stride),
            8 => q2_0_m8(r4, nb, r0, r1, y_packed, out, out_stride),
            _ => {
                let mut rb = r0;
                while rb < r1 {
                    let re = (rb + 64).min(r1);
                    let mut to = 0usize;
                    while to < m {
                        let rem = m - to;
                        let yp = y_packed.add(to * nb_q8);
                        let op = out.add(to * out_stride + (rb - r0));
                        if rem >= 8 {
                            q2_0_m8(r4, nb, rb, re, yp, op, out_stride);
                            to += 8;
                        } else if rem == 6 {
                            q2_0_m6(r4, nb, rb, re, yp, op, out_stride);
                            to += 6;
                        } else if rem >= 4 {
                            q2_0_m4(r4, nb, rb, re, yp, op, out_stride);
                            to += 4;
                        } else if rem == 3 {
                            q2_0_m3(r4, nb, rb, re, yp, op, out_stride);
                            to += 3;
                        } else if rem >= 2 {
                            q2_0_m2(r4, nb, rb, re, yp, op, out_stride);
                            to += 2;
                        } else {
                            q2_0_m1(r4, nb, rb, re, yp, op, out_stride);
                            to += 1;
                        }
                    }
                    rb = re;
                }
            }
        }
    }
}

#[repr(align(64))]
struct CachePadded<T>(T);

pub struct SpinBarrier {
    arrived: CachePadded<AtomicUsize>,
    sense: CachePadded<AtomicUsize>,
    n: AtomicUsize,
}

impl SpinBarrier {
    pub fn new(n: usize) -> Self {
        Self {
            arrived: CachePadded(AtomicUsize::new(0)),
            sense: CachePadded(AtomicUsize::new(0)),
            n: AtomicUsize::new(n.max(1)),
        }
    }

    #[inline]
    pub fn reset(&self, n: usize) {
        self.arrived.0.store(0, Ordering::Relaxed);
        self.sense.0.store(0, Ordering::Relaxed);
        self.n.store(n.max(1), Ordering::Release);
    }

    #[inline]
    pub fn wait(&self, local_sense: &mut usize) {
        let total = self.n.load(Ordering::Relaxed);
        if total <= 1 {
            return;
        }
        let next_sense = *local_sense ^ 1;
        *local_sense = next_sense;
        if self.arrived.0.fetch_add(1, Ordering::AcqRel) + 1 == total {
            self.arrived.0.store(0, Ordering::Relaxed);
            self.sense.0.store(next_sense, Ordering::Release);
        } else {
            while self.sense.0.load(Ordering::Acquire) != next_sense {
                core::hint::spin_loop();
            }
        }
    }
}

struct PoolShared {
    n_threads: usize,
    spin_us: u64,
    stop: AtomicBool,
    gen: AtomicU64,
    skip_leader: AtomicBool,
    task_mode: AtomicUsize,
    team_size: AtomicUsize,
    total_items: AtomicUsize,
    task_fn: AtomicUsize,
    task_ctx: AtomicUsize,
    parked_workers: AtomicUsize,
    next_item: CachePadded<AtomicUsize>,
    done: CachePadded<AtomicUsize>,
    help_state: CachePadded<AtomicUsize>,
    bar: SpinBarrier,
    mu: Mutex<()>,
    cv_work: Condvar,
    bg_gen: AtomicU64,
    bg_done: AtomicBool,
    main_sleeping: AtomicBool,
    bg_fn: AtomicUsize,
    bg_ctx: AtomicUsize,
    bg_mu: Mutex<()>,
    bg_cv: Condvar,
    idle_gen: AtomicU64,
    idle_armed: AtomicBool,
    idle_stop: AtomicBool,
    idle_active: CachePadded<AtomicUsize>,
    idle_fn: AtomicUsize,
    idle_ctx: AtomicUsize,
}

impl PoolShared {
    #[inline]
    fn wake_workers_if_parked(&self) {
        if self.parked_workers.load(Ordering::Acquire) > 0 {
            let _lk = self.mu.lock().unwrap();
            self.cv_work.notify_all();
        }
    }

    #[inline]
    fn stop_idle(&self) {
        if !self.idle_armed.load(Ordering::Acquire)
            && self.idle_active.0.load(Ordering::Acquire) == 0
        {
            return;
        }
        self.idle_armed.store(false, Ordering::SeqCst);
        self.idle_stop.store(true, Ordering::SeqCst);
        while self.idle_active.0.load(Ordering::SeqCst) > 0 {
            core::hint::spin_loop();
        }
    }

    fn start_idle(&self, fn_addr: usize, ctx_addr: usize) {
        self.stop_idle();
        if self.n_threads <= 1 {
            return;
        }
        self.idle_fn.store(fn_addr, Ordering::Release);
        self.idle_ctx.store(ctx_addr, Ordering::Release);
        self.idle_stop.store(false, Ordering::Release);
        self.idle_armed.store(true, Ordering::SeqCst);
        self.idle_gen.fetch_add(1, Ordering::SeqCst);
        self.wake_workers_if_parked();
    }

    fn dispatch_range(&self, items: usize, ctx_addr: usize, fn_addr: usize, skip_leader: bool) {
        self.stop_idle();
        let workers = self.n_threads.saturating_sub(1);
        let expected_workers = if skip_leader {
            workers.saturating_sub(1)
        } else {
            workers
        };
        self.skip_leader.store(skip_leader, Ordering::Relaxed);
        self.task_mode.store(0, Ordering::Relaxed);
        self.task_fn.store(fn_addr, Ordering::Relaxed);
        self.task_ctx.store(ctx_addr, Ordering::Relaxed);
        self.total_items.store(items, Ordering::Relaxed);
        self.next_item.0.store(0, Ordering::Relaxed);
        self.done.0.store(0, Ordering::Relaxed);
        self.gen.fetch_add(1, Ordering::SeqCst);
        self.wake_workers_if_parked();
        if skip_leader {
            self.help_state.0.store(1, Ordering::Release);
        }

        // SAFETY: fn_addr was cast from fn(usize, usize) in caller.
        let f: fn(usize, usize) = unsafe { core::mem::transmute(fn_addr) };
        loop {
            let idx = self.next_item.0.fetch_add(1, Ordering::Relaxed);
            if idx >= items {
                break;
            }
            f(ctx_addr, idx);
        }

        while self.done.0.load(Ordering::Acquire) < expected_workers {
            core::hint::spin_loop();
        }
        if skip_leader
            && self
                .help_state
                .0
                .compare_exchange(1, 0, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
        {
            while self.help_state.0.load(Ordering::Acquire) != 0 {
                core::hint::spin_loop();
            }
        }
    }

    fn dispatch_team(&self, ctx_addr: usize, fn_addr: usize, skip_leader: bool) {
        self.stop_idle();
        let workers = self.n_threads.saturating_sub(1);
        let expected_workers = if skip_leader {
            workers.saturating_sub(1)
        } else {
            workers
        };
        let team_size = expected_workers + 1;
        self.skip_leader.store(skip_leader, Ordering::Relaxed);
        self.task_mode.store(1, Ordering::Relaxed);
        self.team_size.store(team_size, Ordering::Relaxed);
        self.task_fn.store(fn_addr, Ordering::Relaxed);
        self.task_ctx.store(ctx_addr, Ordering::Relaxed);
        self.done.0.store(0, Ordering::Relaxed);
        self.bar.reset(team_size);
        self.gen.fetch_add(1, Ordering::SeqCst);
        self.wake_workers_if_parked();

        // SAFETY: fn_addr was cast from fn(usize, usize, usize, &SpinBarrier) in caller.
        let f: fn(usize, usize, usize, &SpinBarrier) = unsafe { core::mem::transmute(fn_addr) };
        f(ctx_addr, 0, team_size, &self.bar);

        while self.done.0.load(Ordering::Acquire) < expected_workers {
            core::hint::spin_loop();
        }
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn online_cpu_count() -> usize {
    static N_CPUS: OnceLock<usize> = OnceLock::new();
    *N_CPUS.get_or_init(|| {
        const SC_NPROCESSORS_ONLN: i32 = 84;
        extern "C" {
            fn sysconf(name: i32) -> i64;
        }
        // SAFETY: sysconf(_SC_NPROCESSORS_ONLN) is thread-safe with no pointer arguments.
        let n = unsafe { sysconf(SC_NPROCESSORS_ONLN) };
        if n > 0 { n as usize } else { 1 }
    })
}

#[cfg(target_os = "linux")]
pub(crate) unsafe fn pin_to_core(core_id: usize) {
    extern "C" {
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const core::ffi::c_void) -> i32;
    }
    let n_cpus = online_cpu_count();
    let cid = core_id % n_cpus;
    let mut bits = [0usize; 16];
    let word = cid / (usize::BITS as usize);
    let bit = cid % (usize::BITS as usize);
    if word < bits.len() {
        bits[word] = 1usize << bit;
        let _ = sched_setaffinity(0, core::mem::size_of_val(&bits), bits.as_ptr() as *const core::ffi::c_void);
    }
}

#[cfg(not(target_os = "linux"))]
pub(crate) unsafe fn pin_to_core(_core_id: usize) {}

pub struct Qwen4CpuPool {
    sh: Arc<PoolShared>,
    handles: Vec<JoinHandle<()>>,
}

impl Qwen4CpuPool {
    pub fn global(n_threads: usize) -> &'static Self {
        static POOL: OnceLock<Qwen4CpuPool> = OnceLock::new();
        POOL.get_or_init(|| Self::new(n_threads))
    }

    pub fn new(n_threads: usize) -> Self {
        let n_threads = n_threads.max(1);
        let spin_us = std::env::var("TI_CPU_SPIN_US")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(20_000)
            .min(60_000_000);
        let sh = Arc::new(PoolShared {
            n_threads,
            spin_us,
            stop: AtomicBool::new(false),
            gen: AtomicU64::new(0),
            skip_leader: AtomicBool::new(false),
            task_mode: AtomicUsize::new(0),
            team_size: AtomicUsize::new(1),
            total_items: AtomicUsize::new(0),
            task_fn: AtomicUsize::new(0),
            task_ctx: AtomicUsize::new(0),
            parked_workers: AtomicUsize::new(0),
            next_item: CachePadded(AtomicUsize::new(0)),
            done: CachePadded(AtomicUsize::new(0)),
            help_state: CachePadded(AtomicUsize::new(0)),
            bar: SpinBarrier::new(n_threads),
            mu: Mutex::new(()),
            cv_work: Condvar::new(),
            bg_gen: AtomicU64::new(0),
            bg_done: AtomicBool::new(true),
            main_sleeping: AtomicBool::new(false),
            bg_fn: AtomicUsize::new(0),
            bg_ctx: AtomicUsize::new(0),
            bg_mu: Mutex::new(()),
            bg_cv: Condvar::new(),
            idle_gen: AtomicU64::new(0),
            idle_armed: AtomicBool::new(false),
            idle_stop: AtomicBool::new(true),
            idle_active: CachePadded(AtomicUsize::new(0)),
            idle_fn: AtomicUsize::new(0),
            idle_ctx: AtomicUsize::new(0),
        });
        let workers = n_threads.saturating_sub(1);
        let leader_tid = workers;
        let mut handles = Vec::with_capacity(workers);

        for tid in 1..=workers {
            let s = Arc::clone(&sh);
            let worker_pool = PoolRef { sh: Arc::clone(&sh) };
            handles.push(thread::spawn(move || {
                // SAFETY: pin_to_core sets affinity for the calling worker thread only.
                unsafe { pin_to_core(tid) };
                let mut seen_g = 0u64;
                let mut seen_bg = 0u64;
                let mut seen_idle = 0u64;
                loop {
                    if s.stop.load(Ordering::Relaxed) {
                        return;
                    }
                    let mut g_ready = s.gen.load(Ordering::Acquire) != seen_g;
                    let mut bg_ready =
                        tid == leader_tid && s.bg_gen.load(Ordering::Acquire) != seen_bg;
                    let mut idle_ready = s.idle_gen.load(Ordering::Acquire) != seen_idle
                        && s.idle_armed.load(Ordering::Acquire);
                    if !g_ready && !bg_ready && !idle_ready {
                        let t0 = Instant::now();
                        let mut spins = 0u32;
                        while !s.stop.load(Ordering::Relaxed) {
                            g_ready = s.gen.load(Ordering::Acquire) != seen_g;
                            bg_ready = tid == leader_tid
                                && s.bg_gen.load(Ordering::Acquire) != seen_bg;
                            idle_ready = s.idle_gen.load(Ordering::Acquire) != seen_idle
                                && s.idle_armed.load(Ordering::Acquire);
                            if g_ready || bg_ready || idle_ready {
                                break;
                            }
                            core::hint::spin_loop();
                            spins = spins.wrapping_add(1);
                            if (spins & 2047) == 0
                                && (t0.elapsed().as_micros() as u64) >= s.spin_us
                            {
                                s.parked_workers.fetch_add(1, Ordering::SeqCst);
                                let mut lk = s.mu.lock().unwrap();
                                while !s.stop.load(Ordering::SeqCst)
                                    && s.gen.load(Ordering::SeqCst) == seen_g
                                    && (tid != leader_tid
                                        || s.bg_gen.load(Ordering::SeqCst) == seen_bg)
                                    && (s.idle_gen.load(Ordering::SeqCst) == seen_idle
                                        || !s.idle_armed.load(Ordering::SeqCst))
                                {
                                    lk = s.cv_work.wait(lk).unwrap();
                                }
                                drop(lk);
                                s.parked_workers.fetch_sub(1, Ordering::SeqCst);
                                break;
                            }
                        }
                        if s.stop.load(Ordering::Acquire) {
                            return;
                        }
                    }

                    if tid == leader_tid {
                        let bg_now = s.bg_gen.load(Ordering::Acquire);
                        if bg_now != seen_bg {
                            seen_bg = bg_now;
                            let bf_addr = s.bg_fn.load(Ordering::Relaxed);
                            let bc_addr = s.bg_ctx.load(Ordering::Relaxed);
                            // SAFETY: bf_addr was cast from fn(&PoolRef, usize) in spawn_bg.
                            let bf: fn(&PoolRef, usize) = unsafe { core::mem::transmute(bf_addr) };
                            bf(&worker_pool, bc_addr);
                            seen_g = s.gen.load(Ordering::Acquire);
                            s.bg_done.store(true, Ordering::SeqCst);
                            if s.main_sleeping.load(Ordering::SeqCst) {
                                let _lk = s.bg_mu.lock().unwrap();
                                s.bg_cv.notify_all();
                            }
                            continue;
                        }
                    }

                    let g_now = s.gen.load(Ordering::Acquire);
                    if g_now != seen_g {
                        seen_g = g_now;
                        if !(tid == leader_tid && s.skip_leader.load(Ordering::Acquire)) {
                            let mode = s.task_mode.load(Ordering::Relaxed);
                            let f_addr = s.task_fn.load(Ordering::Relaxed);
                            let c_addr = s.task_ctx.load(Ordering::Relaxed);
                            if mode == 0 {
                                // SAFETY: f_addr was cast from fn(usize, usize) in dispatch_range.
                                let f: fn(usize, usize) = unsafe { core::mem::transmute(f_addr) };
                                let tot = s.total_items.load(Ordering::Relaxed);
                                loop {
                                    let idx = s.next_item.0.fetch_add(1, Ordering::Relaxed);
                                    if idx >= tot {
                                        break;
                                    }
                                    f(c_addr, idx);
                                }
                            } else {
                                // SAFETY: f_addr was cast from fn(usize, usize, usize, &SpinBarrier) in dispatch_team.
                                let f: fn(usize, usize, usize, &SpinBarrier) =
                                    unsafe { core::mem::transmute(f_addr) };
                                let ts = s.team_size.load(Ordering::Relaxed);
                                f(c_addr, tid, ts, &s.bar);
                            }
                            s.done.0.fetch_add(1, Ordering::Release);
                        }
                        continue;
                    }

                    let idle_now = s.idle_gen.load(Ordering::Acquire);
                    if idle_now != seen_idle {
                        seen_idle = idle_now;
                        s.idle_active.0.fetch_add(1, Ordering::SeqCst);
                        if s.idle_armed.load(Ordering::SeqCst)
                            && !s.idle_stop.load(Ordering::SeqCst)
                            && s.idle_gen.load(Ordering::SeqCst) == idle_now
                        {
                            let f_addr = s.idle_fn.load(Ordering::Acquire);
                            let c_addr = s.idle_ctx.load(Ordering::Acquire);
                            // SAFETY: f_addr was cast from fn(usize, usize, usize, &AtomicBool) and ctx lives until stop_idle drains idle_active.
                            let f: fn(usize, usize, usize, &AtomicBool) =
                                unsafe { core::mem::transmute(f_addr) };
                            f(c_addr, tid - 1, workers, &s.idle_stop);
                        }
                        s.idle_active.0.fetch_sub(1, Ordering::SeqCst);
                    }
                }
            }));
        }
        Self { sh, handles }
    }

    pub fn parallel_for<C: Sync>(&self, items: usize, ctx: &C, func: fn(&C, usize)) {
        if items == 0 {
            return;
        }
        if self.sh.n_threads <= 1 {
            for i in 0..items {
                func(ctx, i);
            }
            return;
        }
        struct Call<'a, C> {
            ctx: &'a C,
            func: fn(&C, usize),
        }
        fn invoke<C>(ca: usize, idx: usize) {
            // SAFETY: Call lives on caller's stack for the entire duration of dispatch_range.
            let call = unsafe { &*(ca as *const Call<'_, C>) };
            (call.func)(call.ctx, idx);
        }
        let call = Call { ctx, func };
        self.sh.dispatch_range(
            items,
            (&call as *const Call<'_, C>) as usize,
            invoke::<C> as *const () as usize,
            false,
        );
    }

    pub fn run_team<C: Sync>(
        &self,
        ctx: &C,
        func: fn(&C, usize, usize, &SpinBarrier),
    ) {
        if self.sh.n_threads <= 1 {
            let b = SpinBarrier::new(1);
            func(ctx, 0, 1, &b);
            return;
        }
        struct Call<'a, C> {
            ctx: &'a C,
            func: fn(&C, usize, usize, &SpinBarrier),
        }
        fn invoke<C>(ca: usize, tid: usize, team: usize, bar: &SpinBarrier) {
            // SAFETY: Call lives on caller's stack for the entire duration of dispatch_team.
            let call = unsafe { &*(ca as *const Call<'_, C>) };
            (call.func)(call.ctx, tid, team, bar);
        }
        let call = Call { ctx, func };
        self.sh.dispatch_team(
            (&call as *const Call<'_, C>) as usize,
            invoke::<C> as *const () as usize,
            false,
        );
    }

    pub unsafe fn spawn_bg(&self, func: fn(&PoolRef, usize), ctx_addr: usize) {
        self.sh.stop_idle();
        if self.sh.n_threads <= 1 {
            let r = PoolRef {
                sh: Arc::clone(&self.sh),
            };
            self.sh.bg_done.store(false, Ordering::SeqCst);
            func(&r, ctx_addr);
            self.sh.bg_done.store(true, Ordering::SeqCst);
            return;
        }
        debug_assert!(self.sh.bg_done.load(Ordering::Acquire));
        self.sh.bg_done.store(false, Ordering::SeqCst);
        self.sh.bg_fn.store(func as *const () as usize, Ordering::Relaxed);
        self.sh.bg_ctx.store(ctx_addr, Ordering::Relaxed);
        self.sh.bg_gen.fetch_add(1, Ordering::SeqCst);
        self.sh.wake_workers_if_parked();
    }

    pub unsafe fn start_idle(
        &self,
        func: fn(usize, usize, usize, &AtomicBool),
        ctx_addr: usize,
    ) {
        self.sh.start_idle(func as *const () as usize, ctx_addr);
    }

    #[inline]
    pub fn stop_idle(&self) {
        self.sh.stop_idle();
    }

    pub fn wait_bg(&self) {
        if self.sh.bg_done.load(Ordering::Acquire) {
            return;
        }
        let mut t0 = Instant::now();
        let mut spins = 0u32;
        while !self.sh.bg_done.load(Ordering::Acquire) {
            if self.sh.help_state.0.load(Ordering::Relaxed) == 1
                && self
                    .sh
                    .help_state
                    .0
                    .compare_exchange(1, 2, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
            {
                let f_addr = self.sh.task_fn.load(Ordering::Relaxed);
                let c_addr = self.sh.task_ctx.load(Ordering::Relaxed);
                let tot = self.sh.total_items.load(Ordering::Relaxed);
                // SAFETY: help_state == 2 holds an exclusive lease pinning dispatch_range's stack ctx until we store 0.
                let f: fn(usize, usize) = unsafe { core::mem::transmute(f_addr) };
                loop {
                    let idx = self.sh.next_item.0.fetch_add(1, Ordering::Relaxed);
                    if idx >= tot {
                        break;
                    }
                    f(c_addr, idx);
                }
                self.sh.help_state.0.store(0, Ordering::Release);
                t0 = Instant::now();
                spins = 0;
                continue;
            }
            core::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if (spins & 2047) == 0 && (t0.elapsed().as_micros() as u64) >= self.sh.spin_us {
                self.sh.main_sleeping.store(true, Ordering::SeqCst);
                let mut lk = self.sh.bg_mu.lock().unwrap();
                while !self.sh.bg_done.load(Ordering::SeqCst) {
                    lk = self.sh.bg_cv.wait(lk).unwrap();
                }
                drop(lk);
                self.sh.main_sleeping.store(false, Ordering::Release);
                break;
            }
        }
    }

    #[inline]
    pub fn n_threads(&self) -> usize {
        self.sh.n_threads
    }
}

impl Drop for Qwen4CpuPool {
    fn drop(&mut self) {
        self.sh.stop_idle();
        self.sh.stop.store(true, Ordering::SeqCst);
        {
            let _lk = self.sh.mu.lock().unwrap();
            self.sh.cv_work.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[derive(Clone)]
pub struct PoolRef {
    sh: Arc<PoolShared>,
}

impl PoolRef {
    #[inline]
    pub fn n_threads(&self) -> usize {
        self.sh.n_threads
    }

    pub fn parallel_for_workers<C: Sync>(&self, items: usize, ctx: &C, func: fn(&C, usize)) {
        if items == 0 {
            return;
        }
        if self.sh.n_threads <= 1 {
            for i in 0..items {
                func(ctx, i);
            }
            return;
        }
        struct Call<'a, C> {
            ctx: &'a C,
            func: fn(&C, usize),
        }
        fn invoke<C>(ca: usize, idx: usize) {
            // SAFETY: Call lives on caller's stack for the entire duration of dispatch_range.
            let call = unsafe { &*(ca as *const Call<'_, C>) };
            (call.func)(call.ctx, idx);
        }
        let call = Call { ctx, func };
        self.sh.dispatch_range(
            items,
            (&call as *const Call<'_, C>) as usize,
            invoke::<C> as *const () as usize,
            true,
        );
    }

    pub fn run_team_workers<C: Sync>(
        &self,
        ctx: &C,
        func: fn(&C, usize, usize, &SpinBarrier),
    ) {
        if self.sh.n_threads <= 2 {
            let b = SpinBarrier::new(1);
            func(ctx, 0, 1, &b);
            return;
        }
        struct Call<'a, C> {
            ctx: &'a C,
            func: fn(&C, usize, usize, &SpinBarrier),
        }
        fn invoke<C>(ca: usize, tid: usize, team: usize, bar: &SpinBarrier) {
            // SAFETY: Call lives on caller's stack for the entire duration of dispatch_team.
            let call = unsafe { &*(ca as *const Call<'_, C>) };
            (call.func)(call.ctx, tid, team, bar);
        }
        let call = Call { ctx, func };
        self.sh.dispatch_team(
            (&call as *const Call<'_, C>) as usize,
            invoke::<C> as *const () as usize,
            true,
        );
    }
}
