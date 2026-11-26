//! Cascade Lake-SP AVX-512 BW + VL + VNNI (`vpdpbusd`) quantized dot-product kernels.
//!
//! Hardware constraint on `tiberius` (Intel Xeon Gold 6246):
//! - Supported: `avx512f`, `avx512dq`, `avx512bw`, `avx512vl`, `avx512vnni`.
//! - **NOT supported**: `avx512vbmi` (`vpermb`, `vpermi2b`, `vpmultishiftqb`) or `avxvnni` (VEX).
//!
//! Therefore this module MUST NEVER request `avx512vbmi` or emit any VBMI intrinsic.
//! INT4 unpacking uses `_mm512_cvtepu8_epi16` (`vpmovzxbw`, AVX-512 BW) + `_mm512_slli_epi16`
//! (`vpsllw`, AVX-512 BW) + bitwise mask/or (`AVX-512 F`), producing 64 linear bytes in ZMM,
//! followed directly by `_mm512_dpbusd_epi32` (`vpdpbusd`, AVX-512 VNNI).

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// 64-element Q8_1 activation block (`qs` aligned to 64 bytes for `_mm512_load_si512`).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct BlockQ8_1G64 {
    pub qs: [i8; 64],
    pub d: f32,
    pub s: f32, // d * sum(qs[0..64])
}

/// 64-element INT4 weight block (symmetric offset -8: `w = d * ((q as f32) - 8.0)`).
/// Low nibble = even weight `2k`, high nibble = odd weight `2k + 1`.
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug)]
pub struct BlockQ4G64 {
    pub d: f32,
    pub qs: [u8; 32],
}

/// 64-element INT8 weight block (`w = d * (qs as f32)`).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct BlockQ8G64 {
    pub d: f32,
    pub qs: [i8; 64],
}

/// Unpack 32 packed INT4 nibble bytes into 64 unsigned bytes `0..15` in exact linear order
/// using ONLY AVX-512 F + BW (zero VBMI).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
pub unsafe fn unpack_int4_64_no_vbmi(packed: *const u8) -> __m512i {
    // Load 32 bytes = 64 nibbles [b0, b1, ..., b31] where b_k = (q_{2k+1} << 4) | q_{2k}
    let raw256 = _mm256_loadu_si256(packed as *const __m256i);
    // Widen 32 x u8 -> 32 x u16: lane k = 0x0000 | (q_{2k+1} << 4) | q_{2k}
    let w16 = _mm512_cvtepu8_epi16(raw256);
    // Shift left by 4 inside each 16-bit lane: high byte now holds q_{2k+1} in its low nibble
    let hi16 = _mm512_slli_epi16(w16, 4);
    let lo_mask = _mm512_set1_epi16(0x000F);
    let hi_mask = _mm512_set1_epi16(0x0F00u16 as i16);
    let lo = _mm512_and_si512(w16, lo_mask);
    let hi = _mm512_and_si512(hi16, hi_mask);
    _mm512_or_si512(lo, hi)
}

/// Cascade Lake AVX-512 BW + VNNI dot product of `Q8_1_G64` activations and `Q4_G64` weights.
///
/// Computes `sum_b [ w[b].d * x[b].d * sum_i(q_i * x[b].qs[i]) - 8.0 * w[b].d * x[b].s ]`.
///
/// # Safety
/// Caller must ensure `avx512f`, `avx512bw`, `avx512vl`, `avx512vnni` are supported by the CPU
/// and `w.len() == x.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn dot_q8_1_int4_avx512_vnni(w: &[BlockQ4G64], x: &[BlockQ8_1G64]) -> f32 {
    debug_assert_eq!(w.len(), x.len());
    let mut facc = _mm512_setzero_ps();
    let mut bias_sum = 0.0f32;
    let zero_off = -8.0f32;

    for i in 0..w.len() {
        let wb = &*w.as_ptr().add(i);
        let xb = &*x.as_ptr().add(i);
        let q_u8 = unpack_int4_64_no_vbmi(wb.qs.as_ptr());
        let x_i8 = _mm512_load_si512(xb.qs.as_ptr() as *const __m512i);
        let ip = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q_u8, x_i8);
        let scale = _mm512_set1_ps(wb.d * xb.d);
        facc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ip), scale, facc);
        bias_sum += zero_off * wb.d * xb.s;
    }

    _mm512_reduce_add_ps(facc) + bias_sum
}

/// Exact integer-sum verification helper for `Q8_1 x INT4` (returns `sum_b sum_i q_i * x_i` as `i32`).
///
/// # Safety
/// Requires `avx512f,avx512bw,avx512vl,avx512vnni` and `w.len() == x.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn dot_q8_1_int4_raw_i32_avx512_vnni(w: &[BlockQ4G64], x: &[BlockQ8_1G64]) -> i32 {
    debug_assert_eq!(w.len(), x.len());
    let mut acc = _mm512_setzero_si512();
    for i in 0..w.len() {
        let wb = &*w.as_ptr().add(i);
        let xb = &*x.as_ptr().add(i);
        let q_u8 = unpack_int4_64_no_vbmi(wb.qs.as_ptr());
        let x_i8 = _mm512_load_si512(xb.qs.as_ptr() as *const __m512i);
        acc = _mm512_dpbusd_epi32(acc, q_u8, x_i8);
    }
    _mm512_reduce_add_epi32(acc)
}

/// Cascade Lake AVX-512 BW + VNNI dot product of `Q8_1_G64` activations and `Q8_G64` (INT8) weights.
///
/// Biases signed `i8` weights to unsigned `u8` via `^ 0x80` (`+128`) for `vpdpbusd(u8, i8)` and
/// compensates with `-128.0 * w[b].d * x[b].s`.
///
/// # Safety
/// Requires `avx512f,avx512bw,avx512vl,avx512vnni` and `w.len() == x.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn dot_q8_1_int8_avx512_vnni(w: &[BlockQ8G64], x: &[BlockQ8_1G64]) -> f32 {
    debug_assert_eq!(w.len(), x.len());
    let mut facc = _mm512_setzero_ps();
    let mut bias_sum = 0.0f32;
    let xor80 = _mm512_set1_epi8(-128i8);
    let zero_off = -128.0f32;

    for i in 0..w.len() {
        let wb = &*w.as_ptr().add(i);
        let xb = &*x.as_ptr().add(i);
        let w_i8 = _mm512_loadu_si512(wb.qs.as_ptr() as *const __m512i);
        let w_u8 = _mm512_xor_si512(w_i8, xor80);
        let x_i8 = _mm512_load_si512(xb.qs.as_ptr() as *const __m512i);
        let ip = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_u8, x_i8);
        let scale = _mm512_set1_ps(wb.d * xb.d);
        facc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ip), scale, facc);
        bias_sum += zero_off * wb.d * xb.s;
    }

    _mm512_reduce_add_ps(facc) + bias_sum
}

/// Exact integer-sum verification helper for `Q8_1 x INT8` (biased `+128` `u8` sum).
///
/// # Safety
/// Requires `avx512f,avx512bw,avx512vl,avx512vnni` and `w.len() == x.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn dot_q8_1_int8_biased_raw_i32_avx512_vnni(
    w: &[BlockQ8G64],
    x: &[BlockQ8_1G64],
) -> i32 {
    debug_assert_eq!(w.len(), x.len());
    let mut acc = _mm512_setzero_si512();
    let xor80 = _mm512_set1_epi8(-128i8);
    for i in 0..w.len() {
        let wb = &*w.as_ptr().add(i);
        let xb = &*x.as_ptr().add(i);
        let w_i8 = _mm512_loadu_si512(wb.qs.as_ptr() as *const __m512i);
        let w_u8 = _mm512_xor_si512(w_i8, xor80);
        let x_i8 = _mm512_load_si512(xb.qs.as_ptr() as *const __m512i);
        acc = _mm512_dpbusd_epi32(acc, w_u8, x_i8);
    }
    _mm512_reduce_add_epi32(acc)
}
