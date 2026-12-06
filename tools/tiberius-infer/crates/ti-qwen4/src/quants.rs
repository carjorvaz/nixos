use ti_format::gguf::GgmlType;

use crate::tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS,
    KSIGNS_IQ2XS, KVALUES_IQ4NL,
};

pub const QK_K: usize = 256;
pub const QK2_0: usize = 64;
pub const QK4_NL: usize = 32;
pub const QK8_0: usize = 32;
pub const QK8_1: usize = 32;
pub const IQ1M_DELTA: f32 = 0.125;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; QK_K],
    pub bsums: [i16; QK_K / 16],
}

impl Default for BlockQ8K {
    fn default() -> Self {
        Self {
            d: 0.0,
            qs: [0; QK_K],
            bsums: [0; QK_K / 16],
        }
    }
}

const _: () = assert!(core::mem::size_of::<BlockQ8K>() == 292);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ8_1 {
    pub d: f32,
    pub hx: f32,
    pub qs: [i8; QK8_1],
}

impl Default for BlockQ8_1 {
    fn default() -> Self {
        Self {
            d: 0.0,
            hx: 0.0,
            qs: [0; QK8_1],
        }
    }
}

const _: () = assert!(core::mem::size_of::<BlockQ8_1>() == 40);

#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = (h >> 10) & 0x1f;
    let frac = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = -14i32;
            let mut m = frac;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | (((exp as u32) + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

#[inline(always)]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = frac | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        return sign | ((m + half) >> shift) as u16;
    }
    let rounded = frac + 0x0000_1000;
    if rounded >= 0x0080_0000 {
        let e2 = e + 1;
        if e2 >= 31 {
            sign | 0x7c00
        } else {
            sign | ((e2 as u16) << 10)
        }
    } else {
        sign | ((e as u16) << 10) | ((rounded >> 13) as u16)
    }
}

#[inline(always)]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline(always)]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
}

pub fn quantize_row_q8_k_scalar(x: &[f32], out: &mut [BlockQ8K]) {
    assert_eq!(x.len() % QK_K, 0);
    let nb = x.len() / QK_K;
    assert_eq!(out.len(), nb);

    for (blk_idx, blk) in out.iter_mut().enumerate() {
        let src = &x[blk_idx * QK_K..(blk_idx + 1) * QK_K];
        let mut max = 0.0f32;
        let mut amax = 0.0f32;
        for &v in src {
            let av = v.abs();
            if av > amax {
                amax = av;
                max = v;
            }
        }
        if amax == 0.0 {
            blk.d = 0.0;
            blk.qs.fill(0);
            blk.bsums.fill(0);
            continue;
        }
        let iscale = -127.0f32 / max;
        for (j, &v) in src.iter().enumerate() {
            let q = (iscale * v).round_ties_even() as i32;
            blk.qs[j] = q.clamp(-127, 127) as i8;
        }
        for j in 0..(QK_K / 16) {
            let mut sum = 0i32;
            for ii in 0..16 {
                sum += blk.qs[j * 16 + ii] as i32;
            }
            blk.bsums[j] = sum as i16;
        }
        blk.d = 1.0 / iscale;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
unsafe fn quantize_row_q8_k_avx512(x: &[f32], out: &mut [BlockQ8K]) {
    use core::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hmax_ps(v: __m512) -> f32 {
        let lo = _mm512_castps512_ps256(v);
        let hi = _mm512_extractf32x8_ps(v, 1);
        let m256 = _mm256_max_ps(lo, hi);
        let m128 = _mm_max_ps(_mm256_castps256_ps128(m256), _mm256_extractf128_ps(m256, 1));
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let m32 = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
        _mm_cvtss_f32(m32)
    }

    #[inline(always)]
    unsafe fn hsum_epi32_512(v: __m512i) -> i32 {
        let lo = _mm512_castsi512_si256(v);
        let hi = _mm512_extracti64x4_epi64(v, 1);
        let s256 = _mm256_add_epi32(lo, hi);
        let s128 = _mm_add_epi32(_mm256_castsi256_si128(s256), _mm256_extracti128_si256(s256, 1));
        let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
        let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
        _mm_cvtsi128_si32(s32)
    }

    let nb = x.len() / QK_K;
    let sign_mask = _mm512_set1_ps(-0.0f32);
    let v_neg127 = _mm512_set1_epi32(-127);
    let v_pos127 = _mm512_set1_epi32(127);

    for blk_idx in 0..nb {
        let src_ptr = x.as_ptr().add(blk_idx * QK_K);
        let blk = out.get_unchecked_mut(blk_idx);

        let mut amax_v0 = _mm512_setzero_ps();
        let mut amax_v1 = _mm512_setzero_ps();
        let mut c = 0usize;
        while c < 16 {
            let a0 = _mm512_andnot_ps(sign_mask, _mm512_loadu_ps(src_ptr.add(c * 16)));
            let a1 = _mm512_andnot_ps(sign_mask, _mm512_loadu_ps(src_ptr.add((c + 1) * 16)));
            amax_v0 = _mm512_max_ps(amax_v0, a0);
            amax_v1 = _mm512_max_ps(amax_v1, a1);
            c += 2;
        }
        let amax = hmax_ps(_mm512_max_ps(amax_v0, amax_v1));
        if amax == 0.0 {
            blk.d = 0.0;
            blk.qs.fill(0);
            blk.bsums.fill(0);
            continue;
        }

        let v_amax = _mm512_set1_ps(amax);
        let mut max_val = amax;
        for c in 0..16 {
            let v = _mm512_loadu_ps(src_ptr.add(c * 16));
            let av = _mm512_andnot_ps(sign_mask, v);
            let m = _mm512_cmp_ps_mask(av, v_amax, _CMP_EQ_OQ);
            if m != 0 {
                max_val = *src_ptr.add(c * 16 + m.trailing_zeros() as usize);
                break;
            }
        }

        let iscale = -127.0f32 / max_val;
        let v_iscale = _mm512_set1_ps(iscale);
        let qs_ptr = blk.qs.as_mut_ptr();
        for c in 0..16 {
            let v = _mm512_loadu_ps(src_ptr.add(c * 16));
            let q_i32 = _mm512_cvtps_epi32(_mm512_mul_ps(v, v_iscale));
            let q_cl = _mm512_min_epi32(_mm512_max_epi32(q_i32, v_neg127), v_pos127);
            let q_i8 = _mm512_cvtepi32_epi8(q_cl);
            _mm_storeu_si128(qs_ptr.add(c * 16) as *mut __m128i, q_i8);
            *blk.bsums.get_unchecked_mut(c) = hsum_epi32_512(q_cl) as i16;
        }
        blk.d = 1.0 / iscale;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx512_quant() -> bool {
    static DETECTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DETECTED.get_or_init(|| {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512dq")
    })
}

pub fn quantize_row_q8_k(x: &[f32], out: &mut [BlockQ8K]) {
    assert_eq!(x.len() % QK_K, 0);
    let nb = x.len() / QK_K;
    assert_eq!(out.len(), nb);

    #[cfg(target_arch = "x86_64")]
    if has_avx512_quant() {
        // SAFETY: AVX-512 F/BW/VL/DQ verified at runtime above.
        unsafe { quantize_row_q8_k_avx512(x, out) };
        return;
    }

    quantize_row_q8_k_scalar(x, out);
}

pub fn quantize_row_q8_1_scalar(x: &[f32], out: &mut [BlockQ8_1]) {
    assert_eq!(x.len() % QK8_1, 0);
    let nb = x.len() / QK8_1;
    assert_eq!(out.len(), nb);

    for (blk_idx, blk) in out.iter_mut().enumerate() {
        let src = &x[blk_idx * QK8_1..(blk_idx + 1) * QK8_1];
        let mut amax = 0.0f32;
        for &v in src {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        if amax == 0.0 {
            blk.d = 0.0;
            blk.hx = 0.0;
            blk.qs.fill(0);
            continue;
        }
        let d = amax / 127.0f32;
        let id = 127.0f32 / amax;
        let mut sum_q = 0i32;
        for (j, &v) in src.iter().enumerate() {
            let q = (v * id).round_ties_even() as i32;
            let qc = q.clamp(-127, 127) as i8;
            blk.qs[j] = qc;
            sum_q += qc as i32;
        }
        blk.d = d;
        blk.hx = d * (sum_q as f32);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
unsafe fn quantize_row_q8_1_avx512(x: &[f32], out: &mut [BlockQ8_1]) {
    use core::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hmax_ps(v: __m512) -> f32 {
        let lo = _mm512_castps512_ps256(v);
        let hi = _mm512_extractf32x8_ps(v, 1);
        let m256 = _mm256_max_ps(lo, hi);
        let m128 = _mm_max_ps(_mm256_castps256_ps128(m256), _mm256_extractf128_ps(m256, 1));
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let m32 = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
        _mm_cvtss_f32(m32)
    }

    #[inline(always)]
    unsafe fn hsum_epi32_512(v: __m512i) -> i32 {
        let lo = _mm512_castsi512_si256(v);
        let hi = _mm512_extracti64x4_epi64(v, 1);
        let s256 = _mm256_add_epi32(lo, hi);
        let s128 = _mm_add_epi32(_mm256_castsi256_si128(s256), _mm256_extracti128_si256(s256, 1));
        let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
        let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
        _mm_cvtsi128_si32(s32)
    }

    let nb = x.len() / QK8_1;
    let sign_mask = _mm512_set1_ps(-0.0f32);
    let v_neg127 = _mm512_set1_epi32(-127);
    let v_pos127 = _mm512_set1_epi32(127);

    for blk_idx in 0..nb {
        let src_ptr = x.as_ptr().add(blk_idx * QK8_1);
        let blk = out.get_unchecked_mut(blk_idx);
        let v0 = _mm512_loadu_ps(src_ptr);
        let v1 = _mm512_loadu_ps(src_ptr.add(16));
        let a0 = _mm512_andnot_ps(sign_mask, v0);
        let a1 = _mm512_andnot_ps(sign_mask, v1);
        let amax = hmax_ps(_mm512_max_ps(a0, a1));
        if amax == 0.0 {
            blk.d = 0.0;
            blk.hx = 0.0;
            blk.qs.fill(0);
            continue;
        }
        let d = amax / 127.0f32;
        let id = 127.0f32 / amax;
        let v_id = _mm512_set1_ps(id);
        let q0 = _mm512_min_epi32(
            _mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v0, v_id)), v_neg127),
            v_pos127,
        );
        let q1 = _mm512_min_epi32(
            _mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v1, v_id)), v_neg127),
            v_pos127,
        );
        let qs_ptr = blk.qs.as_mut_ptr();
        _mm_storeu_si128(qs_ptr as *mut __m128i, _mm512_cvtepi32_epi8(q0));
        _mm_storeu_si128(qs_ptr.add(16) as *mut __m128i, _mm512_cvtepi32_epi8(q1));
        let sum_q = hsum_epi32_512(_mm512_add_epi32(q0, q1));
        blk.d = d;
        blk.hx = d * (sum_q as f32);
    }
}

pub fn quantize_row_q8_1(x: &[f32], out: &mut [BlockQ8_1]) {
    assert_eq!(x.len() % QK8_1, 0);
    let nb = x.len() / QK8_1;
    assert_eq!(out.len(), nb);

    #[cfg(target_arch = "x86_64")]
    if has_avx512_quant() {
        // SAFETY: AVX-512 F/BW/VL/DQ verified at runtime above.
        unsafe { quantize_row_q8_1_avx512(x, out) };
        return;
    }

    quantize_row_q8_1_scalar(x, out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn dequantize_row_bf16_avx512(raw: &[u8], out: &mut [f32]) {
    use core::arch::x86_64::*;
    let n = out.len();
    let mut i = 0usize;
    let src = raw.as_ptr();
    let dst = out.as_mut_ptr();
    while i + 16 <= n {
        let v16 = _mm256_loadu_si256(src.add(i * 2) as *const __m256i);
        let v32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(v16), 16);
        _mm512_storeu_ps(dst.add(i), _mm512_castsi512_ps(v32));
        i += 16;
    }
    while i < n {
        let b = u16::from_le_bytes([*src.add(i * 2), *src.add(i * 2 + 1)]);
        *dst.add(i) = bf16_to_f32(b);
        i += 1;
    }
}

pub fn dequantize_row_bf16(raw: &[u8], out: &mut [f32]) {
    assert_eq!(raw.len(), out.len() * 2);
    #[cfg(target_arch = "x86_64")]
    if out.len() >= 16
        && std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vl")
    {
        // SAFETY: AVX-512 F/BW/VL verified at runtime above.
        unsafe { dequantize_row_bf16_avx512(raw, out) };
        return;
    }
    for (i, dst) in out.iter_mut().enumerate() {
        *dst = bf16_to_f32(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]));
    }
}

pub fn dequantize_row_f16(raw: &[u8], out: &mut [f32]) {
    assert_eq!(raw.len(), out.len() * 2);
    for (i, dst) in out.iter_mut().enumerate() {
        *dst = f16_to_f32(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]));
    }
}

pub fn dequantize_row_f32(raw: &[u8], out: &mut [f32]) {
    assert_eq!(raw.len(), out.len() * 4);
    for (i, dst) in out.iter_mut().enumerate() {
        *dst = f32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn dequantize_row_iq4_nl_avx512(raw: &[u8], out: &mut [f32]) {
    use core::arch::x86_64::*;
    let nb = out.len() / QK4_NL;
    let lut128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
    let mask0f = _mm_set1_epi8(0x0f);
    let src = raw.as_ptr();
    let dst = out.as_mut_ptr();
    for i in 0..nb {
        let blk = src.add(i * 18);
        let d = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let vd = _mm512_set1_ps(d);
        let q = _mm_loadu_si128(blk.add(2) as *const __m128i);
        let lo_i8 = _mm_shuffle_epi8(lut128, _mm_and_si128(q, mask0f));
        let hi_i8 = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q, 4), mask0f));
        let lo_f = _mm512_mul_ps(vd, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8)));
        let hi_f = _mm512_mul_ps(vd, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8)));
        _mm512_storeu_ps(dst.add(i * 32), lo_f);
        _mm512_storeu_ps(dst.add(i * 32 + 16), hi_f);
    }
}

pub fn dequantize_row_iq4_nl(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK4_NL, 0);
    let nb = out.len() / QK4_NL;
    assert_eq!(raw.len(), nb * 18);

    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vl")
    {
        // SAFETY: AVX-512 F/BW/VL verified at runtime above.
        unsafe { dequantize_row_iq4_nl_avx512(raw, out) };
        return;
    }

    for (i, dst) in out.chunks_exact_mut(QK4_NL).enumerate() {
        let blk = &raw[i * 18..(i + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        for j in 0..16 {
            dst[j] = d * (KVALUES_IQ4NL[(qs[j] & 0x0f) as usize] as f32);
            dst[j + 16] = d * (KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32);
        }
    }
}

pub fn dequantize_row_q2_0(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK2_0, 0);
    let nb = out.len() / QK2_0;
    assert_eq!(raw.len(), nb * 18);
    for (i, dst) in out.chunks_exact_mut(QK2_0).enumerate() {
        let blk = &raw[i * 18..(i + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        for b in 0..16 {
            let byte = qs[b];
            dst[b * 4] = d * (((byte & 3) as i32 - 1) as f32);
            dst[b * 4 + 1] = d * ((((byte >> 2) & 3) as i32 - 1) as f32);
            dst[b * 4 + 2] = d * ((((byte >> 4) & 3) as i32 - 1) as f32);
            dst[b * 4 + 3] = d * ((((byte >> 6) & 3) as i32 - 1) as f32);
        }
    }
}

pub fn dequantize_row_q8_0(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK8_0, 0);
    let nb = out.len() / QK8_0;
    assert_eq!(raw.len(), nb * 34);
    for (i, dst) in out.chunks_exact_mut(QK8_0).enumerate() {
        let blk = &raw[i * 34..(i + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for j in 0..QK8_0 {
            dst[j] = d * (blk[2 + j] as i8 as f32);
        }
    }
}

#[inline(always)]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

pub fn dequantize_row_q4_k(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    let nb = out.len() / QK_K;
    assert_eq!(raw.len(), nb * 144);
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * 144..(i + 1) * 144];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let mut q = &blk[16..144];
        let mut is = 0usize;
        let mut pos = 0usize;
        for _ in 0..4 {
            let (sc0, m0) = get_scale_min_k4(is, scales);
            let d1 = d * (sc0 as f32);
            let m1 = dmin * (m0 as f32);
            let (sc1, m_1) = get_scale_min_k4(is + 1, scales);
            let d2 = d * (sc1 as f32);
            let m2 = dmin * (m_1 as f32);
            for l in 0..32 {
                dst[pos + l] = d1 * ((q[l] & 0x0f) as f32) - m1;
            }
            for l in 0..32 {
                dst[pos + 32 + l] = d2 * ((q[l] >> 4) as f32) - m2;
            }
            pos += 64;
            q = &q[32..];
            is += 2;
        }
    }
}

pub fn dequantize_row_q5_k(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    let nb = out.len() / QK_K;
    assert_eq!(raw.len(), nb * 176);
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * 176..(i + 1) * 176];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let mut ql = &blk[48..176];
        let mut is = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        let mut pos = 0usize;
        for _ in 0..4 {
            let (sc0, m0) = get_scale_min_k4(is, scales);
            let d1 = d * (sc0 as f32);
            let m1 = dmin * (m0 as f32);
            let (sc1, m_1) = get_scale_min_k4(is + 1, scales);
            let d2 = d * (sc1 as f32);
            let m2 = dmin * (m_1 as f32);
            for l in 0..32 {
                let q = (ql[l] & 0x0f) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                dst[pos + l] = d1 * (q as f32) - m1;
            }
            for l in 0..32 {
                let q = (ql[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                dst[pos + 32 + l] = d2 * (q as f32) - m2;
            }
            pos += 64;
            ql = &ql[32..];
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

pub fn dequantize_row_q6_k(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    let nb = out.len() / QK_K;
    assert_eq!(raw.len(), nb * 210);
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * 210..(i + 1) * 210];
        let ql_all = &blk[0..128];
        let qh_all = &blk[128..192];
        let sc_all = &blk[192..208];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        for half in 0..2 {
            let ql = &ql_all[half * 64..];
            let qh = &qh_all[half * 32..];
            let sc = &sc_all[half * 8..];
            let yb = half * 128;
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql[l] & 0x0f) | (((qh[l] >> 0) & 3) << 4)) as i32) - 32;
                let q2 = (((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i32) - 32;
                let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32) - 32;
                let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32) - 32;
                dst[yb + l] = d * (sc[is] as i8 as f32) * (q1 as f32);
                dst[yb + l + 32] = d * (sc[is + 2] as i8 as f32) * (q2 as f32);
                dst[yb + l + 64] = d * (sc[is + 4] as i8 as f32) * (q3 as f32);
                dst[yb + l + 96] = d * (sc[is + 6] as i8 as f32) * (q4 as f32);
            }
        }
    }
}

pub fn dequantize_row_iq2_xxs(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    let nb = out.len() / QK_K;
    assert_eq!(raw.len(), nb * 66);
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * 66..(i + 1) * 66];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let mut y = 0usize;
        for ib32 in 0..(QK_K / 32) {
            let off = 2 + ib32 * 8;
            let aux0 = u32::from_le_bytes(blk[off..off + 4].try_into().unwrap());
            let aux1 = u32::from_le_bytes(blk[off + 4..off + 8].try_into().unwrap());
            let aux8 = aux0.to_le_bytes();
            let db = d * (0.5f32 + ((aux1 >> 28) as f32)) * 0.25f32;
            for l in 0..4 {
                let grid = IQ2XXS_GRID[aux8[l] as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                for j in 0..8 {
                    let s = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                    dst[y + j] = db * (grid[j] as f32) * s;
                }
                y += 8;
            }
        }
    }
}

pub fn dequantize_row_iq2_xs(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    let nb = out.len() / QK_K;
    assert_eq!(raw.len(), nb * 74);
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * 74..(i + 1) * 74];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let scales = &blk[66..74];
        let mut y = 0usize;
        for ib32 in 0..(QK_K / 32) {
            let db = [
                d * (0.5f32 + ((scales[ib32] & 0x0f) as f32)) * 0.25f32,
                d * (0.5f32 + ((scales[ib32] >> 4) as f32)) * 0.25f32,
            ];
            for l in 0..4 {
                let qoff = 2 + (4 * ib32 + l) * 2;
                let q = u16::from_le_bytes([blk[qoff], blk[qoff + 1]]);
                let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                for j in 0..8 {
                    let s = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                    dst[y + j] = db[l / 2] * (grid[j] as f32) * s;
                }
                y += 8;
            }
        }
    }
}

pub fn dequantize_row_iq1_m(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    let nb = out.len() / QK_K;
    assert_eq!(raw.len(), nb * 56);
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * 56..(i + 1) * 56];
        let qs_all = &blk[0..32];
        let qh_all = &blk[32..48];
        let sc = [
            u16::from_le_bytes([blk[48], blk[49]]),
            u16::from_le_bytes([blk[50], blk[51]]),
            u16::from_le_bytes([blk[52], blk[53]]),
            u16::from_le_bytes([blk[54], blk[55]]),
        ];
        let scale_u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        let d = f16_to_f32(scale_u16);
        let mut y = 0usize;
        for ib in 0..(QK_K / 32) {
            let qs = &qs_all[ib * 4..ib * 4 + 4];
            let qh = &qh_all[ib * 2..ib * 2 + 2];
            let shift_base = 6 * (ib % 2);
            let dl1 = d * (2 * ((sc[ib / 2] >> shift_base) & 0x7) + 1) as f32;
            let dl2 = d * (2 * ((sc[ib / 2] >> (shift_base + 3)) & 0x7) + 1) as f32;
            let idx = [
                (qs[0] as usize) | (((qh[0] as usize) << 8) & 0x700),
                (qs[1] as usize) | (((qh[0] as usize) << 4) & 0x700),
                (qs[2] as usize) | (((qh[1] as usize) << 8) & 0x700),
                (qs[3] as usize) | (((qh[1] as usize) << 4) & 0x700),
            ];
            let delta = [
                if (qh[0] & 0x08) != 0 { -IQ1M_DELTA } else { IQ1M_DELTA },
                if (qh[0] & 0x80) != 0 { -IQ1M_DELTA } else { IQ1M_DELTA },
                if (qh[1] & 0x08) != 0 { -IQ1M_DELTA } else { IQ1M_DELTA },
                if (qh[1] & 0x80) != 0 { -IQ1M_DELTA } else { IQ1M_DELTA },
            ];
            for l in 0..4 {
                let grid = IQ1S_GRID[idx[l]].to_le_bytes();
                let dl = if l < 2 { dl1 } else { dl2 };
                let del = delta[l];
                for j in 0..8 {
                    dst[y + j] = dl * ((grid[j] as i8 as f32) + del);
                }
                y += 8;
            }
        }
    }
}

pub fn dequantize_row_iq2_s(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    let nb = out.len() / QK_K;
    assert_eq!(raw.len(), nb * 82);
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * 82..(i + 1) * 82];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..34];
        let signs = &blk[34..66];
        let qh = &blk[66..74];
        let scales = &blk[74..82];
        let mut y = 0usize;
        for ib32 in 0..(QK_K / 32) {
            let db = [
                d * (0.5f32 + ((scales[ib32] & 0x0f) as f32)) * 0.25f32,
                d * (0.5f32 + ((scales[ib32] >> 4) as f32)) * 0.25f32,
            ];
            let qh_b = qh[ib32] as usize;
            for l in 0..4 {
                let idx = (qs[4 * ib32 + l] as usize) | ((qh_b << (8 - 2 * l)) & 0x300);
                let grid = IQ2S_GRID[idx].to_le_bytes();
                let sbyte = signs[4 * ib32 + l];
                let dl = db[l / 2];
                for j in 0..8 {
                    let s = if (sbyte & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                    dst[y + j] = dl * (grid[j] as f32) * s;
                }
                y += 8;
            }
        }
    }
}

pub fn dequantize_row_iq3_xxs(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    let nb = out.len() / QK_K;
    assert_eq!(raw.len(), nb * 98);
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * 98..(i + 1) * 98];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..66];
        let scales_and_signs = &blk[66..98];
        let mut y = 0usize;
        for ib32 in 0..(QK_K / 32) {
            let aux32 = u32::from_le_bytes(
                scales_and_signs[4 * ib32..4 * ib32 + 4].try_into().unwrap(),
            );
            let db = d * (0.5f32 + ((aux32 >> 28) as f32)) * 0.5f32;
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                let grid1 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l] as usize].to_le_bytes();
                let grid2 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l + 1] as usize].to_le_bytes();
                for j in 0..4 {
                    let s1 = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                    let s2 = if (signs & KMASK_IQ2XS[j + 4]) != 0 { -1.0f32 } else { 1.0f32 };
                    dst[y + j] = db * (grid1[j] as f32) * s1;
                    dst[y + j + 4] = db * (grid2[j] as f32) * s2;
                }
                y += 8;
            }
        }
    }
}

pub fn dequantize_row_iq3_s(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    let nb = out.len() / QK_K;
    assert_eq!(raw.len(), nb * 110);
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * 110..(i + 1) * 110];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..66];
        let qh = &blk[66..74];
        let signs = &blk[74..106];
        let scales = &blk[106..110];
        let mut y = 0usize;
        for ib32 in 0..(QK_K / 32) {
            let s_nib = if (ib32 & 1) == 0 {
                scales[ib32 / 2] & 0x0f
            } else {
                scales[ib32 / 2] >> 4
            };
            let db = d * (1 + 2 * (s_nib as i32)) as f32;
            let qh_b = qh[ib32] as usize;
            for l in 0..4 {
                let idx1 = (qs[8 * ib32 + 2 * l] as usize) | ((qh_b << (8 - 2 * l)) & 256);
                let idx2 = (qs[8 * ib32 + 2 * l + 1] as usize) | ((qh_b << (7 - 2 * l)) & 256);
                let g1 = IQ3S_GRID[idx1].to_le_bytes();
                let g2 = IQ3S_GRID[idx2].to_le_bytes();
                let sbyte = signs[4 * ib32 + l];
                for j in 0..4 {
                    let s1 = if (sbyte & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                    let s2 = if (sbyte & KMASK_IQ2XS[j + 4]) != 0 { -1.0f32 } else { 1.0f32 };
                    dst[y + j] = db * (g1[j] as f32) * s1;
                    dst[y + j + 4] = db * (g2[j] as f32) * s2;
                }
                y += 8;
            }
        }
    }
}

pub fn dequantize_row_iq4_xs(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    let nb = out.len() / QK_K;
    assert_eq!(raw.len(), nb * 136);
    for (i, dst) in out.chunks_exact_mut(QK_K).enumerate() {
        let blk = &raw[i * 136..(i + 1) * 136];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        for ib in 0..(QK_K / 32) {
            let ls = (((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0f) as u16)
                | (((scales_h >> (2 * ib)) & 3) << 4);
            let dl = d * ((ls as i32) - 32) as f32;
            let q = &qs[ib * 16..(ib + 1) * 16];
            for j in 0..16 {
                dst[ib * 32 + j] = dl * (KVALUES_IQ4NL[(q[j] & 0x0f) as usize] as f32);
                dst[ib * 32 + 16 + j] = dl * (KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32);
            }
        }
    }
}

pub fn dequantize_row_f32_any(ty: GgmlType, raw: &[u8], out: &mut [f32]) {
    match ty {
        GgmlType::F32 => dequantize_row_f32(raw, out),
        GgmlType::F16 => dequantize_row_f16(raw, out),
        GgmlType::BF16 => dequantize_row_bf16(raw, out),
        GgmlType::Q8_0 => dequantize_row_q8_0(raw, out),
        GgmlType::Q2_0 => dequantize_row_q2_0(raw, out),
        GgmlType::IQ4_NL => dequantize_row_iq4_nl(raw, out),
        GgmlType::Q4_K => dequantize_row_q4_k(raw, out),
        GgmlType::Q5_K => dequantize_row_q5_k(raw, out),
        GgmlType::Q6_K => dequantize_row_q6_k(raw, out),
        GgmlType::IQ1_M => dequantize_row_iq1_m(raw, out),
        GgmlType::IQ2_XXS => dequantize_row_iq2_xxs(raw, out),
        GgmlType::IQ2_XS => dequantize_row_iq2_xs(raw, out),
        GgmlType::IQ2_S => dequantize_row_iq2_s(raw, out),
        GgmlType::IQ3_XXS => dequantize_row_iq3_xxs(raw, out),
        GgmlType::IQ3_S => dequantize_row_iq3_s(raw, out),
        GgmlType::IQ4_XS => dequantize_row_iq4_xs(raw, out),
        other => panic!("unsupported dequantize_row_f32_any type {other:?}"),
    }
}

pub fn dequantize_row_f64(ty: GgmlType, raw: &[u8], out: &mut [f64]) {
    let n = out.len();
    match ty {
        GgmlType::F32 => {
            assert_eq!(raw.len(), n * 4);
            for i in 0..n {
                out[i] = f32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap()) as f64;
            }
        }
        GgmlType::F16 => {
            assert_eq!(raw.len(), n * 2);
            for i in 0..n {
                out[i] = f16_to_f32(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]])) as f64;
            }
        }
        GgmlType::BF16 => {
            assert_eq!(raw.len(), n * 2);
            for i in 0..n {
                out[i] = bf16_to_f32(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]])) as f64;
            }
        }
        GgmlType::Q8_0 => {
            assert_eq!(n % QK8_0, 0);
            let nb = n / QK8_0;
            assert_eq!(raw.len(), nb * 34);
            for i in 0..nb {
                let blk = &raw[i * 34..(i + 1) * 34];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
                for j in 0..QK8_0 {
                    out[i * QK8_0 + j] = d * (blk[2 + j] as i8 as f64);
                }
            }
        }
        GgmlType::Q2_0 => {
            assert_eq!(n % QK2_0, 0);
            let nb = n / QK2_0;
            assert_eq!(raw.len(), nb * 18);
            for i in 0..nb {
                let blk = &raw[i * 18..(i + 1) * 18];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
                let qs = &blk[2..18];
                for b in 0..16 {
                    let byte = qs[b];
                    for k in 0..4 {
                        let q = (((byte >> (2 * k)) & 3) as i32) - 1;
                        out[i * QK2_0 + b * 4 + k] = d * (q as f64);
                    }
                }
            }
        }
        GgmlType::IQ4_NL => {
            assert_eq!(n % QK4_NL, 0);
            let nb = n / QK4_NL;
            assert_eq!(raw.len(), nb * 18);
            for i in 0..nb {
                let blk = &raw[i * 18..(i + 1) * 18];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
                let qs = &blk[2..18];
                for j in 0..16 {
                    out[i * QK4_NL + j] = d * (KVALUES_IQ4NL[(qs[j] & 0x0f) as usize] as f64);
                    out[i * QK4_NL + 16 + j] = d * (KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f64);
                }
            }
        }
        GgmlType::IQ3_S => {
            assert_eq!(n % QK_K, 0);
            let nb = n / QK_K;
            assert_eq!(raw.len(), nb * 110);
            for i in 0..nb {
                let blk = &raw[i * 110..(i + 1) * 110];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
                let qs = &blk[2..66];
                let qh = &blk[66..74];
                let signs = &blk[74..106];
                let scales = &blk[106..110];
                let mut y = i * QK_K;
                for ib32 in 0..8 {
                    let s_nib = if (ib32 & 1) == 0 {
                        scales[ib32 / 2] & 0x0f
                    } else {
                        scales[ib32 / 2] >> 4
                    };
                    let db = d * (1 + 2 * (s_nib as i32)) as f64;
                    let qh_b = qh[ib32] as usize;
                    for l in 0..4 {
                        let idx1 = (qs[8 * ib32 + 2 * l] as usize) | ((qh_b << (8 - 2 * l)) & 256);
                        let idx2 = (qs[8 * ib32 + 2 * l + 1] as usize) | ((qh_b << (7 - 2 * l)) & 256);
                        let g1 = IQ3S_GRID[idx1].to_le_bytes();
                        let g2 = IQ3S_GRID[idx2].to_le_bytes();
                        let sbyte = signs[4 * ib32 + l];
                        for j in 0..4 {
                            let s1 = if (sbyte & KMASK_IQ2XS[j]) != 0 { -1.0f64 } else { 1.0f64 };
                            let s2 = if (sbyte & KMASK_IQ2XS[j + 4]) != 0 { -1.0f64 } else { 1.0f64 };
                            out[y + j] = db * (g1[j] as f64) * s1;
                            out[y + j + 4] = db * (g2[j] as f64) * s2;
                        }
                        y += 8;
                    }
                }
            }
        }
        GgmlType::IQ4_XS => {
            assert_eq!(n % QK_K, 0);
            let nb = n / QK_K;
            assert_eq!(raw.len(), nb * 136);
            for i in 0..nb {
                let blk = &raw[i * 136..(i + 1) * 136];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
                let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
                let scales_l = &blk[4..8];
                let qs = &blk[8..136];
                for ib in 0..8 {
                    let ls = (((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0f) as u16)
                        | (((scales_h >> (2 * ib)) & 3) << 4);
                    let dl = d * ((ls as i32) - 32) as f64;
                    let q = &qs[ib * 16..(ib + 1) * 16];
                    for j in 0..16 {
                        out[i * QK_K + ib * 32 + j] = dl * (KVALUES_IQ4NL[(q[j] & 0x0f) as usize] as f64);
                        out[i * QK_K + ib * 32 + 16 + j] = dl * (KVALUES_IQ4NL[(q[j] >> 4) as usize] as f64);
                    }
                }
            }
        }
        other => {
            let mut tmp = vec![0.0f32; n];
            dequantize_row_f32_any(other, raw, &mut tmp);
            for i in 0..n {
                out[i] = tmp[i] as f64;
            }
        }
    }
}

pub fn dot_row_f64(ty: GgmlType, raw: &[u8], x: &[f64]) -> f64 {
    let mut w = vec![0.0f64; x.len()];
    dequantize_row_f64(ty, raw, &mut w);
    let mut acc = 0.0f64;
    for i in 0..x.len() {
        acc += w[i] * x[i];
    }
    acc
}

pub fn dot_iq2_xxs_q8_k_scalar(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
    let nb = y.len();
    assert_eq!(raw_w.len(), nb * 66);
    let mut sumf = 0.0f32;
    for (i, yb) in y.iter().enumerate() {
        let blk = &raw_w[i * 66..(i + 1) * 66];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * yb.d * 0.25f32;
        let mut q8_off = 0usize;
        for ib32 in 0..8 {
            let off = 2 + ib32 * 8;
            let aux0 = u32::from_le_bytes(blk[off..off + 4].try_into().unwrap());
            let aux1 = u32::from_le_bytes(blk[off + 4..off + 8].try_into().unwrap());
            let aux8 = aux0.to_le_bytes();
            let ls = (2 * (aux1 >> 28) + 1) as i32;
            let mut sumi = 0i32;
            for l in 0..4 {
                let grid = IQ2XXS_GRID[aux8[l] as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                for j in 0..8 {
                    let g = grid[j] as i32;
                    let q = yb.qs[q8_off + j] as i32;
                    sumi += if (signs & KMASK_IQ2XS[j]) != 0 { -g * q } else { g * q };
                }
                q8_off += 8;
            }
            sumf += d * (sumi as f32) * (ls as f32) * 0.5f32;
        }
    }
    sumf
}

pub fn dot_iq2_xs_q8_k_scalar(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
    let nb = y.len();
    assert_eq!(raw_w.len(), nb * 74);
    let mut sumf = 0.0f32;
    for (i, yb) in y.iter().enumerate() {
        let blk = &raw_w[i * 74..(i + 1) * 74];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * yb.d * 0.25f32;
        let scales = &blk[66..74];
        let mut q8_off = 0usize;
        let mut bsum = 0i32;
        for ib32 in 0..8 {
            let ls1 = (2 * (scales[ib32] & 0x0f) + 1) as i32;
            let ls2 = (2 * (scales[ib32] >> 4) + 1) as i32;
            let mut sumi1 = 0i32;
            for l in 0..2 {
                let qoff = 2 + (4 * ib32 + l) * 2;
                let q = u16::from_le_bytes([blk[qoff], blk[qoff + 1]]);
                let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                for j in 0..8 {
                    let g = grid[j] as i32;
                    let v = yb.qs[q8_off + j] as i32;
                    sumi1 += if (signs & KMASK_IQ2XS[j]) != 0 { -g * v } else { g * v };
                }
                q8_off += 8;
            }
            let mut sumi2 = 0i32;
            for l in 2..4 {
                let qoff = 2 + (4 * ib32 + l) * 2;
                let q = u16::from_le_bytes([blk[qoff], blk[qoff + 1]]);
                let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                for j in 0..8 {
                    let g = grid[j] as i32;
                    let v = yb.qs[q8_off + j] as i32;
                    sumi2 += if (signs & KMASK_IQ2XS[j]) != 0 { -g * v } else { g * v };
                }
                q8_off += 8;
            }
            bsum += sumi1 * ls1 + sumi2 * ls2;
        }
        sumf += d * (bsum as f32) * 0.5f32;
    }
    sumf
}

pub fn dot_iq1_m_q8_k_scalar(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
    let nb = y.len();
    assert_eq!(raw_w.len(), nb * 56);
    let mut sumf = 0.0f32;
    for (i, yb) in y.iter().enumerate() {
        let blk = &raw_w[i * 56..(i + 1) * 56];
        let qs_all = &blk[0..32];
        let qh_all = &blk[32..48];
        let sc = [
            u16::from_le_bytes([blk[48], blk[49]]),
            u16::from_le_bytes([blk[50], blk[51]]),
            u16::from_le_bytes([blk[52], blk[53]]),
            u16::from_le_bytes([blk[54], blk[55]]),
        ];
        let scale_u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        let d = f16_to_f32(scale_u16);
        let mut sumi1 = 0i32;
        let mut sumi2 = 0i32;
        let mut q8_off = 0usize;
        for ib in 0..8 {
            let qs = &qs_all[ib * 4..ib * 4 + 4];
            let qh = &qh_all[ib * 2..ib * 2 + 2];
            let delta = [
                if (qh[0] & 0x08) != 0 { -1i32 } else { 1i32 },
                if (qh[0] & 0x80) != 0 { -1i32 } else { 1i32 },
                if (qh[1] & 0x08) != 0 { -1i32 } else { 1i32 },
                if (qh[1] & 0x80) != 0 { -1i32 } else { 1i32 },
            ];
            let mut sum1 = [0i32; 2];
            let mut sum2 = [0i32; 2];
            for l in 0..4 {
                let idx = (qs[l] as usize) | (((qh[l / 2] as usize) << (8 - 4 * (l % 2))) & 0x700);
                let grid = IQ1S_GRID[idx].to_le_bytes();
                let mut lsum1 = 0i32;
                let mut lsum2 = 0i32;
                for j in 0..8 {
                    let qv = yb.qs[q8_off + j] as i32;
                    lsum1 += qv * (grid[j] as i8 as i32);
                    lsum2 += qv;
                }
                q8_off += 8;
                sum1[l / 2] += lsum1;
                sum2[l / 2] += lsum2 * delta[l];
            }
            let shift_base = 6 * (ib % 2);
            let ls1 = (2 * ((sc[ib / 2] >> shift_base) & 0x7) + 1) as i32;
            let ls2 = (2 * ((sc[ib / 2] >> (shift_base + 3)) & 0x7) + 1) as i32;
            sumi1 += sum1[0] * ls1 + sum1[1] * ls2;
            sumi2 += sum2[0] * ls1 + sum2[1] * ls2;
        }
        sumf += d * yb.d * ((sumi1 as f32) + IQ1M_DELTA * (sumi2 as f32));
    }
    sumf
}

pub fn dot_iq2_s_q8_k_scalar(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
    let nb = y.len();
    assert_eq!(raw_w.len(), nb * 82);
    let mut sumf = 0.0f32;
    for (i, yb) in y.iter().enumerate() {
        let blk = &raw_w[i * 82..(i + 1) * 82];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * yb.d * 0.125f32;
        let qs = &blk[2..34];
        let signs = &blk[34..66];
        let qh = &blk[66..74];
        let scales = &blk[74..82];
        let mut q8_off = 0usize;
        let mut bsum = 0i32;
        for ib32 in 0..8 {
            let ls1 = (2 * (scales[ib32] & 0x0f) + 1) as i32;
            let ls2 = (2 * (scales[ib32] >> 4) + 1) as i32;
            let qh_b = qh[ib32] as usize;
            let mut sumi1 = 0i32;
            for l in 0..2 {
                let idx = (qs[4 * ib32 + l] as usize) | ((qh_b << (8 - 2 * l)) & 0x300);
                let grid = IQ2S_GRID[idx].to_le_bytes();
                let sbyte = signs[4 * ib32 + l];
                for j in 0..8 {
                    let g = grid[j] as i32;
                    let v = yb.qs[q8_off + j] as i32;
                    sumi1 += if (sbyte & KMASK_IQ2XS[j]) != 0 { -g * v } else { g * v };
                }
                q8_off += 8;
            }
            let mut sumi2 = 0i32;
            for l in 2..4 {
                let idx = (qs[4 * ib32 + l] as usize) | ((qh_b << (8 - 2 * l)) & 0x300);
                let grid = IQ2S_GRID[idx].to_le_bytes();
                let sbyte = signs[4 * ib32 + l];
                for j in 0..8 {
                    let g = grid[j] as i32;
                    let v = yb.qs[q8_off + j] as i32;
                    sumi2 += if (sbyte & KMASK_IQ2XS[j]) != 0 { -g * v } else { g * v };
                }
                q8_off += 8;
            }
            bsum += sumi1 * ls1 + sumi2 * ls2;
        }
        sumf += d * (bsum as f32);
    }
    sumf
}

pub fn dot_iq3_xxs_q8_k_scalar(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
    let nb = y.len();
    assert_eq!(raw_w.len(), nb * 98);
    let mut sumf = 0.0f32;
    for (i, yb) in y.iter().enumerate() {
        let blk = &raw_w[i * 98..(i + 1) * 98];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * yb.d * 0.25f32;
        let qs = &blk[2..66];
        let scales_and_signs = &blk[66..98];
        let mut q8_off = 0usize;
        let mut bsum = 0i32;
        for ib32 in 0..8 {
            let aux32 = u32::from_le_bytes(
                scales_and_signs[4 * ib32..4 * ib32 + 4].try_into().unwrap(),
            );
            let ls = (2 * (aux32 >> 28) + 1) as i32;
            let mut sumi = 0i32;
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                let grid1 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l] as usize].to_le_bytes();
                let grid2 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l + 1] as usize].to_le_bytes();
                for j in 0..4 {
                    let g1 = grid1[j] as i32;
                    let q1 = yb.qs[q8_off + j] as i32;
                    sumi += if (signs & KMASK_IQ2XS[j]) != 0 { -g1 * q1 } else { g1 * q1 };
                    let g2 = grid2[j] as i32;
                    let q2 = yb.qs[q8_off + j + 4] as i32;
                    sumi += if (signs & KMASK_IQ2XS[j + 4]) != 0 { -g2 * q2 } else { g2 * q2 };
                }
                q8_off += 8;
            }
            bsum += sumi * ls;
        }
        sumf += d * (bsum as f32);
    }
    sumf
}

pub fn dot_iq3_s_q8_k_scalar(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
    let nb = y.len();
    assert_eq!(raw_w.len(), nb * 110);
    let mut sumf = 0.0f32;
    for (i, yb) in y.iter().enumerate() {
        let blk = &raw_w[i * 110..(i + 1) * 110];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * yb.d;
        let qs = &blk[2..66];
        let qh = &blk[66..74];
        let signs = &blk[74..106];
        let scales = &blk[106..110];
        let mut q8_off = 0usize;
        let mut bsum = 0i32;
        for ib32 in 0..8 {
            let s_nib = if (ib32 & 1) == 0 {
                scales[ib32 / 2] & 0x0f
            } else {
                scales[ib32 / 2] >> 4
            };
            let ls = (1 + 2 * (s_nib as i32)) as i32;
            let qh_b = qh[ib32] as usize;
            let mut sumi = 0i32;
            for l in 0..4 {
                let idx1 = (qs[8 * ib32 + 2 * l] as usize) | ((qh_b << (8 - 2 * l)) & 256);
                let idx2 = (qs[8 * ib32 + 2 * l + 1] as usize) | ((qh_b << (7 - 2 * l)) & 256);
                let g1 = IQ3S_GRID[idx1].to_le_bytes();
                let g2 = IQ3S_GRID[idx2].to_le_bytes();
                let sbyte = signs[4 * ib32 + l];
                for j in 0..4 {
                    let v1 = g1[j] as i32;
                    let q1 = yb.qs[q8_off + j] as i32;
                    sumi += if (sbyte & KMASK_IQ2XS[j]) != 0 { -v1 * q1 } else { v1 * q1 };
                    let v2 = g2[j] as i32;
                    let q2 = yb.qs[q8_off + j + 4] as i32;
                    sumi += if (sbyte & KMASK_IQ2XS[j + 4]) != 0 { -v2 * q2 } else { v2 * q2 };
                }
                q8_off += 8;
            }
            bsum += sumi * ls;
        }
        sumf += d * (bsum as f32);
    }
    sumf
}

pub fn dot_iq4_xs_q8_k_scalar(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
    let nb = y.len();
    assert_eq!(raw_w.len(), nb * 136);
    let mut sumf = 0.0f32;
    for (i, yb) in y.iter().enumerate() {
        let blk = &raw_w[i * 136..(i + 1) * 136];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * yb.d;
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        let mut bsum = 0i32;
        for ib in 0..8 {
            let ls = (((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0f) as u16)
                | (((scales_h >> (2 * ib)) & 3) << 4);
            let dl = (ls as i32) - 32;
            let q = &qs[ib * 16..(ib + 1) * 16];
            let y_base = ib * 32;
            let mut sumi = 0i32;
            for j in 0..16 {
                sumi += (KVALUES_IQ4NL[(q[j] & 0x0f) as usize] as i32) * (yb.qs[y_base + j] as i32);
                sumi += (KVALUES_IQ4NL[(q[j] >> 4) as usize] as i32) * (yb.qs[y_base + 16 + j] as i32);
            }
            bsum += sumi * dl;
        }
        sumf += d * (bsum as f32);
    }
    sumf
}

pub fn dot_iq4_nl_q8_1_scalar(raw_w: &[u8], y: &[BlockQ8_1]) -> f32 {
    let nb = y.len();
    assert_eq!(raw_w.len(), nb * 18);
    let mut sumf = 0.0f32;
    for (i, yb) in y.iter().enumerate() {
        let blk = &raw_w[i * 18..(i + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * yb.d;
        let qs = &blk[2..18];
        let mut sumi = 0i32;
        for j in 0..16 {
            sumi += (KVALUES_IQ4NL[(qs[j] & 0x0f) as usize] as i32) * (yb.qs[j] as i32);
            sumi += (KVALUES_IQ4NL[(qs[j] >> 4) as usize] as i32) * (yb.qs[16 + j] as i32);
        }
        sumf += d * (sumi as f32);
    }
    sumf
}

pub fn dot_q2_0_q8_1_scalar(raw_w: &[u8], y: &[BlockQ8_1]) -> f32 {
    assert_eq!(y.len() % 2, 0);
    let nb = y.len() / 2;
    assert_eq!(raw_w.len(), nb * 18);
    let mut sumf = 0.0f32;
    for i in 0..nb {
        let blk = &raw_w[i * 18..(i + 1) * 18];
        let d0 = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let mut sumi = 0.0f32;
        for k in 0..2 {
            let yb = &y[i * 2 + k];
            let qs = &blk[2 + k * 8..2 + (k + 1) * 8];
            let mut sb = 0i32;
            for b in 0..8 {
                let byte = qs[b];
                sb += (((byte & 3) as i32) - 1) * (yb.qs[b * 4] as i32);
                sb += ((((byte >> 2) & 3) as i32) - 1) * (yb.qs[b * 4 + 1] as i32);
                sb += ((((byte >> 4) & 3) as i32) - 1) * (yb.qs[b * 4 + 2] as i32);
                sb += ((((byte >> 6) & 3) as i32) - 1) * (yb.qs[b * 4 + 3] as i32);
            }
            sumi += yb.d * (sb as f32);
        }
        sumf += d0 * sumi;
    }
    sumf
}

pub fn dot_row_q8_k_scalar(ty: GgmlType, raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
    match ty {
        GgmlType::IQ1_M => dot_iq1_m_q8_k_scalar(raw_w, y),
        GgmlType::IQ2_XXS => dot_iq2_xxs_q8_k_scalar(raw_w, y),
        GgmlType::IQ2_XS => dot_iq2_xs_q8_k_scalar(raw_w, y),
        GgmlType::IQ2_S => dot_iq2_s_q8_k_scalar(raw_w, y),
        GgmlType::IQ3_XXS => dot_iq3_xxs_q8_k_scalar(raw_w, y),
        GgmlType::IQ3_S => dot_iq3_s_q8_k_scalar(raw_w, y),
        GgmlType::IQ4_XS => dot_iq4_xs_q8_k_scalar(raw_w, y),
        other => {
            let n = y.len() * QK_K;
            let mut w = vec![0.0f32; n];
            dequantize_row_f32_any(other, raw_w, &mut w);
            let mut acc = 0.0f32;
            for (bi, yb) in y.iter().enumerate() {
                let base = bi * QK_K;
                let mut b_acc = 0.0f32;
                for j in 0..QK_K {
                    b_acc += w[base + j] * (yb.qs[j] as f32);
                }
                acc += b_acc * yb.d;
            }
            acc
        }
    }
}

pub fn dot_row_q8_1_scalar(ty: GgmlType, raw_w: &[u8], y: &[BlockQ8_1]) -> f32 {
    match ty {
        GgmlType::IQ4_NL => dot_iq4_nl_q8_1_scalar(raw_w, y),
        GgmlType::Q2_0 => dot_q2_0_q8_1_scalar(raw_w, y),
        GgmlType::Q8_0 => {
            let nb = y.len();
            assert_eq!(raw_w.len(), nb * 34);
            let mut sumf = 0.0f32;
            for (i, yb) in y.iter().enumerate() {
                let blk = &raw_w[i * 34..(i + 1) * 34];
                let d0 = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let mut sumi = 0i32;
                for j in 0..QK8_0 {
                    sumi += (blk[2 + j] as i8 as i32) * (yb.qs[j] as i32);
                }
                sumf += (d0 * yb.d) * (sumi as f32);
            }
            sumf
        }
        other => {
            let n = y.len() * QK8_1;
            let mut w = vec![0.0f32; n];
            dequantize_row_f32_any(other, raw_w, &mut w);
            let mut acc = 0.0f32;
            for (bi, yb) in y.iter().enumerate() {
                let base = bi * QK8_1;
                let mut b_acc = 0.0f32;
                for j in 0..QK8_1 {
                    b_acc += w[base + j] * (yb.qs[j] as f32);
                }
                acc += b_acc * yb.d;
            }
            acc
        }
    }
}
