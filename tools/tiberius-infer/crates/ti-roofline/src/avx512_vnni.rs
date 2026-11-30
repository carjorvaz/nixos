#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct BlockQ8_1G64 {
    pub qs: [i8; 64],
    pub d: f32,
    pub s: f32,
}

#[repr(C, align(32))]
#[derive(Clone, Copy, Debug)]
pub struct BlockQ4G64 {
    pub d: f32,
    pub qs: [u8; 32],
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct BlockQ8G64 {
    pub d: f32,
    pub qs: [i8; 64],
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
// SAFETY: Caller must guarantee avx512f+bw+vl+vnni support and 32 readable bytes at packed.
pub unsafe fn unpack_int4_64_no_vbmi(packed: *const u8) -> __m512i {
    let raw256 = _mm256_loadu_si256(packed as *const __m256i);
    let w16 = _mm512_cvtepu8_epi16(raw256);
    let hi16 = _mm512_slli_epi16(w16, 4);
    let lo_mask = _mm512_set1_epi16(0x000F);
    let hi_mask = _mm512_set1_epi16(0x0F00u16 as i16);
    let lo = _mm512_and_si512(w16, lo_mask);
    let hi = _mm512_and_si512(hi16, hi_mask);
    _mm512_or_si512(lo, hi)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
// SAFETY: Caller must guarantee avx512f+bw+vl+vnni support and w.len() == x.len().
pub unsafe fn dot_q8_1_int4_avx512_vnni(w: &[BlockQ4G64], x: &[BlockQ8_1G64]) -> f32 {
    debug_assert_eq!(w.len(), x.len());
    let mut facc = _mm512_setzero_ps();
    let zero = _mm512_setzero_si512();
    let ones = _mm512_set1_epi8(1);

    for i in 0..w.len() {
        let wb = &*w.as_ptr().add(i);
        let xb = &*x.as_ptr().add(i);
        let q_u8 = unpack_int4_64_no_vbmi(wb.qs.as_ptr());
        let x_i8 = _mm512_load_si512(xb.qs.as_ptr() as *const __m512i);
        let mut ip = _mm512_dpbusd_epi32(zero, q_u8, x_i8);
        let sumx = _mm512_dpbusd_epi32(zero, ones, x_i8);
        ip = _mm512_sub_epi32(ip, _mm512_slli_epi32::<3>(sumx));
        let scale = _mm512_set1_ps(wb.d * xb.d);
        facc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ip), scale, facc);
    }

    _mm512_reduce_add_ps(facc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
// SAFETY: Caller must guarantee avx512f+bw+vl+vnni support and w.len() == x.len().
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
// SAFETY: Caller must guarantee avx512f+bw+vl+vnni support and w.len() == x.len().
pub unsafe fn dot_q8_1_int8_avx512_vnni(w: &[BlockQ8G64], x: &[BlockQ8_1G64]) -> f32 {
    debug_assert_eq!(w.len(), x.len());
    let mut facc = _mm512_setzero_ps();
    let zero = _mm512_setzero_si512();
    let ones = _mm512_set1_epi8(1);
    let xor80 = _mm512_set1_epi8(-128i8);

    for i in 0..w.len() {
        let wb = &*w.as_ptr().add(i);
        let xb = &*x.as_ptr().add(i);
        let w_i8 = _mm512_loadu_si512(wb.qs.as_ptr() as *const __m512i);
        let w_u8 = _mm512_xor_si512(w_i8, xor80);
        let x_i8 = _mm512_load_si512(xb.qs.as_ptr() as *const __m512i);
        let mut ip = _mm512_dpbusd_epi32(zero, w_u8, x_i8);
        let sumx = _mm512_dpbusd_epi32(zero, ones, x_i8);
        ip = _mm512_sub_epi32(ip, _mm512_slli_epi32::<7>(sumx));
        let scale = _mm512_set1_ps(wb.d * xb.d);
        facc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ip), scale, facc);
    }

    _mm512_reduce_add_ps(facc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
// SAFETY: Caller must guarantee avx512f+bw+vl+vnni support and w.len() == x.len().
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
