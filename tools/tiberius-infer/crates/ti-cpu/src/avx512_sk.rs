use core::arch::x86_64::*;

use crate::q8_act::{ActPtrs, ActRow, BlockQ8_1G64, HY4_NSB};
use crate::sk_formats::{SkCode, S125_CODEBOOK, TRIT5_TABLE};

const TR_LANE_MASK: [u8; 64] = [
    0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
    0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
    0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
    0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
];

const TR_DWORD_PERM: [i32; 16] = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];

const DUP_HALF_MASK: [u8; 64] = [
    0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7,
    0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7,
    0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7,
    0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7,
];

const NIB_DEINT_MASK: [u8; 64] = [
    0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
    0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
    0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
    0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
];

const QIDX_DUP: [i64; 8] = [0, 0, 1, 1, 2, 2, 3, 3];
const QIDX_EVEN: [i64; 8] = [0, 2, 4, 6, 8, 10, 12, 14];
const QIDX_ODD: [i64; 8] = [1, 3, 5, 7, 9, 11, 13, 15];
const EFF_IDX: [i32; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];

const fn make_cb125_lane(col: usize, hi_half: bool) -> [u8; 64] {
    let mut out = [0u8; 64];
    let base = if hi_half { 16 } else { 0 };
    let mut lane = 0;
    while lane < 4 {
        let mut e = 0;
        while e < 16 {
            out[lane * 16 + e] = (S125_CODEBOOK[base + e][col] + 2) as u8;
            e += 1;
        }
        lane += 1;
    }
    out
}

const CB125_LO: [[u8; 64]; 4] = [
    make_cb125_lane(0, false),
    make_cb125_lane(1, false),
    make_cb125_lane(2, false),
    make_cb125_lane(3, false),
];
const CB125_HI: [[u8; 64]; 4] = [
    make_cb125_lane(0, true),
    make_cb125_lane(1, true),
    make_cb125_lane(2, true),
    make_cb125_lane(3, true),
];

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn transpose4x16_no_vbmi(v: __m512i) -> __m512i {
    let lane_mask = _mm512_loadu_si512(TR_LANE_MASK.as_ptr() as *const __m512i);
    let perm_d = _mm512_loadu_si512(TR_DWORD_PERM.as_ptr() as *const __m512i);
    let t = _mm512_shuffle_epi8(v, lane_mask);
    _mm512_permutexvar_epi32(perm_d, t)
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn store_block_avx512(a: &mut ActRow, b: usize, blk: &BlockQ8_1G64) {
    let sb = b >> 2;
    let l = b & 3;
    let r = transpose4x16_no_vbmi(_mm512_load_si512(blk.qs.as_ptr() as *const __m512i));
    _mm_store_si128(
        a.xj[sb][0].as_mut_ptr().add(l * 16) as *mut __m128i,
        _mm512_castsi512_si128(r),
    );
    _mm_store_si128(
        a.xj[sb][1].as_mut_ptr().add(l * 16) as *mut __m128i,
        _mm512_extracti32x4_epi32(r, 1),
    );
    _mm_store_si128(
        a.xj[sb][2].as_mut_ptr().add(l * 16) as *mut __m128i,
        _mm512_extracti32x4_epi32(r, 2),
    );
    _mm_store_si128(
        a.xj[sb][3].as_mut_ptr().add(l * 16) as *mut __m128i,
        _mm512_extracti32x4_epi32(r, 3),
    );
    _mm_store_ps(a.xd[sb].as_mut_ptr().add(l * 4), _mm_set1_ps(blk.d));
    _mm_store_ps(a.xs4[sb].as_mut_ptr().add(l * 4), _mm_set1_ps(0.25 * blk.s));
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn store_block_hi_avx512(
    a: &mut ActRow,
    b: usize,
    blk: &BlockQ8_1G64,
    blk2: &BlockQ8_1G64,
) {
    let sb = b >> 2;
    let l = b & 3;
    let r = transpose4x16_no_vbmi(_mm512_load_si512(blk.qs.as_ptr() as *const __m512i));
    let r2 = transpose4x16_no_vbmi(_mm512_load_si512(blk2.qs.as_ptr() as *const __m512i));
    _mm_store_si128(
        a.xj[sb][0].as_mut_ptr().add(l * 16) as *mut __m128i,
        _mm512_castsi512_si128(r),
    );
    _mm_store_si128(
        a.xj[sb][1].as_mut_ptr().add(l * 16) as *mut __m128i,
        _mm512_extracti32x4_epi32(r, 1),
    );
    _mm_store_si128(
        a.xj[sb][2].as_mut_ptr().add(l * 16) as *mut __m128i,
        _mm512_extracti32x4_epi32(r, 2),
    );
    _mm_store_si128(
        a.xj[sb][3].as_mut_ptr().add(l * 16) as *mut __m128i,
        _mm512_extracti32x4_epi32(r, 3),
    );
    _mm_store_si128(
        a.xjb[sb][0].as_mut_ptr().add(l * 16) as *mut __m128i,
        _mm512_castsi512_si128(r2),
    );
    _mm_store_si128(
        a.xjb[sb][1].as_mut_ptr().add(l * 16) as *mut __m128i,
        _mm512_extracti32x4_epi32(r2, 1),
    );
    _mm_store_si128(
        a.xjb[sb][2].as_mut_ptr().add(l * 16) as *mut __m128i,
        _mm512_extracti32x4_epi32(r2, 2),
    );
    _mm_store_si128(
        a.xjb[sb][3].as_mut_ptr().add(l * 16) as *mut __m128i,
        _mm512_extracti32x4_epi32(r2, 3),
    );
    _mm_store_ps(a.xd[sb].as_mut_ptr().add(l * 4), _mm_set1_ps(blk.d));
    _mm_store_ps(a.xdb[sb].as_mut_ptr().add(l * 4), _mm_set1_ps(blk2.d));
    _mm_store_ps(
        a.xs4[sb].as_mut_ptr().add(l * 4),
        _mm_set1_ps(0.25 * (blk.s + blk2.s)),
    );
}

const CODE_S1_25: u8 = 0;
const CODE_S1_5: u8 = 1;
const CODE_S2K: u8 = 2;
const CODE_S3K: u8 = 3;
const CODE_S4K: u8 = 4;
const CODE_S5K: u8 = 5;
const CODE_S6K: u8 = 6;
const CODE_S8K: u8 = 8;

#[inline(always)]
const fn sk_sb_bytes_c(code: u8) -> usize {
    match code {
        CODE_S1_25 => 48,
        CODE_S1_5 => 58,
        CODE_S2K => 70,
        CODE_S3K => 102,
        CODE_S4K => 134,
        CODE_S5K => 166,
        CODE_S6K => 198,
        CODE_S8K => 262,
        _ => 134,
    }
}

#[inline(always)]
const fn sk_half_bias_c(code: u8) -> f32 {
    match code {
        CODE_S1_25 => 2.0,
        CODE_S2K => 1.5,
        CODE_S3K => 3.5,
        CODE_S4K => 7.5,
        CODE_S5K => 15.5,
        CODE_S6K => 31.5,
        _ => 0.0,
    }
}

struct UnpackConsts {
    effidx: __m512i,
    inv255: __m128,
    halfv: __m512,
    ones: __m512i,
    tr_lane: __m512i,
    tr_perm: __m512i,
    dup_half: __m512i,
    qidx_dup: __m512i,
    deint: __m512i,
    qidx_even: __m512i,
    qidx_odd: __m512i,
    m3: __m512i,
    m15: __m512i,
    m30: __m512i,
    x80: __m512i,
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
#[inline]
unsafe fn load_unpack_consts<const CODE: u8>() -> UnpackConsts {
    UnpackConsts {
        effidx: _mm512_loadu_si512(EFF_IDX.as_ptr() as *const __m512i),
        inv255: _mm_set1_ps(1.0f32 / 255.0f32),
        halfv: _mm512_set1_ps(sk_half_bias_c(CODE)),
        ones: _mm512_set1_epi8(1),
        tr_lane: _mm512_loadu_si512(TR_LANE_MASK.as_ptr() as *const __m512i),
        tr_perm: _mm512_loadu_si512(TR_DWORD_PERM.as_ptr() as *const __m512i),
        dup_half: _mm512_loadu_si512(DUP_HALF_MASK.as_ptr() as *const __m512i),
        qidx_dup: _mm512_loadu_si512(QIDX_DUP.as_ptr() as *const __m512i),
        deint: _mm512_loadu_si512(NIB_DEINT_MASK.as_ptr() as *const __m512i),
        qidx_even: _mm512_loadu_si512(QIDX_EVEN.as_ptr() as *const __m512i),
        qidx_odd: _mm512_loadu_si512(QIDX_ODD.as_ptr() as *const __m512i),
        m3: _mm512_set1_epi8(3),
        m15: _mm512_set1_epi8(15),
        m30: _mm512_set1_epi8(0x30),
        x80: _mm512_set1_epi8(-128i8),
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
#[inline]
unsafe fn transpose4x16_c(v: __m512i, tr_lane: __m512i, tr_perm: __m512i) -> __m512i {
    let t = _mm512_shuffle_epi8(v, tr_lane);
    _mm512_permutexvar_epi32(tr_perm, t)
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
#[inline]
unsafe fn unpack_high_bit_planes_c(
    p_hi: *const u8,
    hi_val: i8,
    c: &UnpackConsts,
    planes: &mut [__m512i; 4],
) {
    let h256 = _mm256_loadu_si256(p_hi as *const __m256i);
    let h512 = _mm512_permutexvar_epi64(c.qidx_dup, _mm512_castsi256_si512(h256));
    let dup = _mm512_shuffle_epi8(h512, c.dup_half);
    let hi_v = _mm512_set1_epi8(hi_val);
    let m0 = _mm512_test_epi8_mask(dup, _mm512_set1_epi16(0x1001u16 as i16));
    planes[0] = _mm512_mask_add_epi8(planes[0], m0, planes[0], hi_v);
    let m1 = _mm512_test_epi8_mask(dup, _mm512_set1_epi16(0x2002u16 as i16));
    planes[1] = _mm512_mask_add_epi8(planes[1], m1, planes[1], hi_v);
    let m2 = _mm512_test_epi8_mask(dup, _mm512_set1_epi16(0x4004u16 as i16));
    planes[2] = _mm512_mask_add_epi8(planes[2], m2, planes[2], hi_v);
    let m3 = _mm512_test_epi8_mask(dup, _mm512_set1_epi16(0x8008u16 as i16));
    planes[3] = _mm512_mask_add_epi8(planes[3], m3, planes[3], hi_v);
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
#[inline]
unsafe fn unpack_planes_no_vbmi<const CODE: u8>(pl: *const u8, c: &UnpackConsts) -> [__m512i; 4] {
    match CODE {
        CODE_S1_25 => {
            let mut idx_arr = [0u8; 64];
            for g in 0..8 {
                let p = pl.add(g * 5);
                let b40 = (core::ptr::read_unaligned(p as *const u32) as u64)
                    | ((*p.add(4) as u64) << 32);
                for j in 0..8 {
                    idx_arr[g * 8 + j] = ((b40 >> (5 * j)) & 0x1F) as u8;
                }
            }
            let idx = _mm512_loadu_si512(idx_arr.as_ptr() as *const __m512i);
            let idx_lo = _mm512_and_si512(idx, c.m15);
            let hi_mask = _mm512_test_epi8_mask(idx, _mm512_set1_epi8(0x10));
            let mut planes = [_mm512_setzero_si512(); 4];
            for j in 0..4 {
                let lo = _mm512_shuffle_epi8(
                    _mm512_loadu_si512(CB125_LO[j].as_ptr() as *const __m512i),
                    idx_lo,
                );
                let hi = _mm512_shuffle_epi8(
                    _mm512_loadu_si512(CB125_HI[j].as_ptr() as *const __m512i),
                    idx_lo,
                );
                planes[j] = _mm512_mask_blend_epi8(hi_mask, lo, hi);
            }
            planes
        }
        CODE_S1_5 => {
            let mut q = [0u8; 256];
            for i in 0..51 {
                let t = TRIT5_TABLE[*pl.add(i) as usize];
                q[5 * i] = (t[0] as u8) ^ 0x80;
                q[5 * i + 1] = (t[1] as u8) ^ 0x80;
                q[5 * i + 2] = (t[2] as u8) ^ 0x80;
                q[5 * i + 3] = (t[3] as u8) ^ 0x80;
                q[5 * i + 4] = (t[4] as u8) ^ 0x80;
            }
            q[255] = (TRIT5_TABLE[*pl.add(51) as usize][0] as u8) ^ 0x80;
            let q0 = transpose4x16_c(_mm512_loadu_si512(q.as_ptr() as *const __m512i), c.tr_lane, c.tr_perm);
            let q1 = transpose4x16_c(_mm512_loadu_si512(q.as_ptr().add(64) as *const __m512i), c.tr_lane, c.tr_perm);
            let q2 = transpose4x16_c(_mm512_loadu_si512(q.as_ptr().add(128) as *const __m512i), c.tr_lane, c.tr_perm);
            let q3 = transpose4x16_c(_mm512_loadu_si512(q.as_ptr().add(192) as *const __m512i), c.tr_lane, c.tr_perm);
            let t0 = _mm512_shuffle_i32x4::<0x44>(q0, q1);
            let t1 = _mm512_shuffle_i32x4::<0xEE>(q0, q1);
            let t2 = _mm512_shuffle_i32x4::<0x44>(q2, q3);
            let t3 = _mm512_shuffle_i32x4::<0xEE>(q2, q3);
            [
                _mm512_shuffle_i32x4::<0x88>(t0, t2),
                _mm512_shuffle_i32x4::<0xDD>(t0, t2),
                _mm512_shuffle_i32x4::<0x88>(t1, t3),
                _mm512_shuffle_i32x4::<0xDD>(t1, t3),
            ]
        }
        CODE_S2K | CODE_S3K => {
            let w = _mm512_loadu_si512(pl as *const __m512i);
            let mut planes = [
                _mm512_and_si512(w, c.m3),
                _mm512_and_si512(_mm512_srli_epi16::<2>(w), c.m3),
                _mm512_and_si512(_mm512_srli_epi16::<4>(w), c.m3),
                _mm512_and_si512(_mm512_srli_epi16::<6>(w), c.m3),
            ];
            if CODE == CODE_S3K {
                unpack_high_bit_planes_c(pl.add(64), 4, c, &mut planes);
            }
            planes
        }
        CODE_S4K | CODE_S5K | CODE_S6K => {
            let n0 = _mm512_shuffle_epi8(_mm512_loadu_si512(pl as *const __m512i), c.deint);
            let n1 = _mm512_shuffle_epi8(_mm512_loadu_si512(pl.add(64) as *const __m512i), c.deint);
            let v01 = _mm512_permutex2var_epi64(n0, c.qidx_even, n1);
            let v23 = _mm512_permutex2var_epi64(n0, c.qidx_odd, n1);
            let mut planes = [
                _mm512_and_si512(v01, c.m15),
                _mm512_and_si512(_mm512_srli_epi16::<4>(v01), c.m15),
                _mm512_and_si512(v23, c.m15),
                _mm512_and_si512(_mm512_srli_epi16::<4>(v23), c.m15),
            ];
            if CODE == CODE_S5K {
                unpack_high_bit_planes_c(pl.add(128), 16, c, &mut planes);
            } else if CODE == CODE_S6K {
                let w6 = _mm512_loadu_si512(pl.add(128) as *const __m512i);
                planes[0] =
                    _mm512_ternarylogic_epi32::<0xF8>(planes[0], _mm512_slli_epi16::<4>(w6), c.m30);
                planes[1] =
                    _mm512_ternarylogic_epi32::<0xF8>(planes[1], _mm512_slli_epi16::<2>(w6), c.m30);
                planes[2] = _mm512_ternarylogic_epi32::<0xF8>(planes[2], w6, c.m30);
                planes[3] =
                    _mm512_ternarylogic_epi32::<0xF8>(planes[3], _mm512_srli_epi16::<2>(w6), c.m30);
            }
            planes
        }
        _ => {
            let q0 = transpose4x16_c(_mm512_loadu_si512(pl as *const __m512i), c.tr_lane, c.tr_perm);
            let q1 = transpose4x16_c(_mm512_loadu_si512(pl.add(64) as *const __m512i), c.tr_lane, c.tr_perm);
            let q2 = transpose4x16_c(_mm512_loadu_si512(pl.add(128) as *const __m512i), c.tr_lane, c.tr_perm);
            let q3 = transpose4x16_c(_mm512_loadu_si512(pl.add(192) as *const __m512i), c.tr_lane, c.tr_perm);
            let t0 = _mm512_shuffle_i32x4::<0x44>(q0, q1);
            let t1 = _mm512_shuffle_i32x4::<0xEE>(q0, q1);
            let t2 = _mm512_shuffle_i32x4::<0x44>(q2, q3);
            let t3 = _mm512_shuffle_i32x4::<0xEE>(q2, q3);
            [
                _mm512_xor_si512(_mm512_shuffle_i32x4::<0x88>(t0, t2), c.x80),
                _mm512_xor_si512(_mm512_shuffle_i32x4::<0xDD>(t0, t2), c.x80),
                _mm512_xor_si512(_mm512_shuffle_i32x4::<0x88>(t1, t3), c.x80),
                _mm512_xor_si512(_mm512_shuffle_i32x4::<0xDD>(t1, t3), c.x80),
            ]
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
#[inline]
unsafe fn decode_blk_scales<const CODE: u8>(blk: *const u8, c: &UnpackConsts) -> (__m512, __m512) {
    let dh = core::ptr::read_unaligned(blk as *const u16) as i32;
    let d4 = _mm_permute_ps::<0>(_mm_cvtph_ps(_mm_cvtsi32_si128(dh)));
    let u32v = core::ptr::read_unaligned(blk.add(2) as *const u32);
    let u_i32 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(u32v as i32));
    let mut u4 = _mm_mul_ps(_mm_mul_ps(_mm_cvtepi32_ps(u_i32), c.inv255), d4);
    if CODE == CODE_S1_25 {
        let fn16 = core::ptr::read_unaligned(blk.add(46) as *const u16) as i32;
        let fv = _mm_and_si128(
            _mm_srlv_epi32(_mm_set1_epi32(fn16), _mm_set_epi32(12, 8, 4, 0)),
            _mm_set1_epi32(15),
        );
        let fmul = _mm_add_ps(
            _mm_mul_ps(_mm_cvtepi32_ps(fv), _mm_set1_ps(1.0f32 / 15.0f32)),
            _mm_set1_ps(0.5),
        );
        u4 = _mm_mul_ps(u4, fmul);
    }
    let effv = _mm512_permutexvar_ps(c.effidx, _mm512_castps128_ps512(u4));
    let effh = _mm512_mul_ps(effv, c.halfv);
    (effv, effh)
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
#[inline]
unsafe fn prefetch_sb_lines(p: *const u8, sb: usize) {
    _mm_prefetch(p as *const i8, _MM_HINT_T0);
    if sb > 96 {
        _mm_prefetch(p.add(64) as *const i8, _MM_HINT_T0);
    }
    if sb > 160 {
        _mm_prefetch(p.add(128) as *const i8, _MM_HINT_T0);
    }
    if sb > 224 {
        _mm_prefetch(p.add(192) as *const i8, _MM_HINT_T0);
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn row_dot_1r<const CODE: u8, const M: usize, const HI: bool, const DO_PF: bool>(
    n_sb: usize,
    row: *const u8,
    xs: &[ActPtrs; M],
    out: &mut [f32; M],
    c: &UnpackConsts,
    pf0: *const u8,
    inner_pf: bool,
) {
    let sb = sk_sb_bytes_c(CODE);
    let signed_u8_bias = CODE == CODE_S8K || CODE == CODE_S1_5;
    let mut facc = [_mm512_setzero_ps(); M];

    for s in 0..n_sb {
        if DO_PF {
            prefetch_sb_lines(pf0.add(s * sb), sb);
        } else if inner_pf && s + 2 < n_sb {
            prefetch_sb_lines(row.add((s + 2) * sb), sb);
        }
        let blk = row.add(s * sb);
        let (effv, effh) = decode_blk_scales::<CODE>(blk, c);
        let p = unpack_planes_no_vbmi::<CODE>(blk.add(6), c);

        for t in 0..M {
            let a = &xs[t];
            let xj_s = &*a.xj.add(s);
            let x0 = _mm512_load_si512(xj_s[0].as_ptr() as *const __m512i);
            let x1 = _mm512_load_si512(xj_s[1].as_ptr() as *const __m512i);
            let x2 = _mm512_load_si512(xj_s[2].as_ptr() as *const __m512i);
            let x3 = _mm512_load_si512(xj_s[3].as_ptr() as *const __m512i);
            let mut acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p[0], x0);
            acc = _mm512_dpbusd_epi32(acc, p[1], x1);
            acc = _mm512_dpbusd_epi32(acc, p[2], x2);
            acc = _mm512_dpbusd_epi32(acc, p[3], x3);
            if signed_u8_bias {
                let mut sumx = _mm512_dpbusd_epi32(_mm512_setzero_si512(), c.ones, x0);
                sumx = _mm512_dpbusd_epi32(sumx, c.ones, x1);
                sumx = _mm512_dpbusd_epi32(sumx, c.ones, x2);
                sumx = _mm512_dpbusd_epi32(sumx, c.ones, x3);
                acc = _mm512_sub_epi32(acc, _mm512_slli_epi32::<7>(sumx));
            }
            let sc = _mm512_mul_ps(effv, _mm512_load_ps((*a.xd.add(s)).as_ptr()));
            facc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), sc, facc[t]);
            if HI {
                let xjb_s = &*a.xjb.add(s);
                let xb0 = _mm512_load_si512(xjb_s[0].as_ptr() as *const __m512i);
                let xb1 = _mm512_load_si512(xjb_s[1].as_ptr() as *const __m512i);
                let xb2 = _mm512_load_si512(xjb_s[2].as_ptr() as *const __m512i);
                let xb3 = _mm512_load_si512(xjb_s[3].as_ptr() as *const __m512i);
                let mut accb = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p[0], xb0);
                accb = _mm512_dpbusd_epi32(accb, p[1], xb1);
                accb = _mm512_dpbusd_epi32(accb, p[2], xb2);
                accb = _mm512_dpbusd_epi32(accb, p[3], xb3);
                if signed_u8_bias {
                    let mut sumxb = _mm512_dpbusd_epi32(_mm512_setzero_si512(), c.ones, xb0);
                    sumxb = _mm512_dpbusd_epi32(sumxb, c.ones, xb1);
                    sumxb = _mm512_dpbusd_epi32(sumxb, c.ones, xb2);
                    sumxb = _mm512_dpbusd_epi32(sumxb, c.ones, xb3);
                    accb = _mm512_sub_epi32(accb, _mm512_slli_epi32::<7>(sumxb));
                }
                let scb = _mm512_mul_ps(effv, _mm512_load_ps((*a.xdb.add(s)).as_ptr()));
                facc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(accb), scb, facc[t]);
            }
            if !signed_u8_bias {
                facc[t] = _mm512_fnmadd_ps(effh, _mm512_load_ps((*a.xs4.add(s)).as_ptr()), facc[t]);
            }
        }
    }

    for t in 0..M {
        out[t] = _mm512_reduce_add_ps(facc[t]);
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn row_dot_2r<const CODE: u8, const M: usize, const HI: bool, const DO_PF: bool>(
    n_sb: usize,
    row0: *const u8,
    row1: *const u8,
    xs: &[ActPtrs; M],
    out0: &mut [f32; M],
    out1: &mut [f32; M],
    c: &UnpackConsts,
    pf0: *const u8,
    pf1: *const u8,
) {
    let sb = sk_sb_bytes_c(CODE);
    let signed_u8_bias = CODE == CODE_S8K || CODE == CODE_S1_5;
    let mut facc0 = [_mm512_setzero_ps(); M];
    let mut facc1 = [_mm512_setzero_ps(); M];

    for s in 0..n_sb {
        if DO_PF {
            prefetch_sb_lines(pf0.add(s * sb), sb);
            prefetch_sb_lines(pf1.add(s * sb), sb);
        }
        let b0 = row0.add(s * sb);
        let b1 = row1.add(s * sb);
        let (effv0, effh0) = decode_blk_scales::<CODE>(b0, c);
        let (effv1, effh1) = decode_blk_scales::<CODE>(b1, c);
        let p0 = unpack_planes_no_vbmi::<CODE>(b0.add(6), c);
        let p1 = unpack_planes_no_vbmi::<CODE>(b1.add(6), c);

        for t in 0..M {
            let a = &xs[t];
            let xj_s = &*a.xj.add(s);
            let x0 = _mm512_load_si512(xj_s[0].as_ptr() as *const __m512i);
            let x1 = _mm512_load_si512(xj_s[1].as_ptr() as *const __m512i);
            let x2 = _mm512_load_si512(xj_s[2].as_ptr() as *const __m512i);
            let x3 = _mm512_load_si512(xj_s[3].as_ptr() as *const __m512i);
            let xd_s = _mm512_load_ps((*a.xd.add(s)).as_ptr());

            let mut a0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p0[0], x0);
            a0 = _mm512_dpbusd_epi32(a0, p0[1], x1);
            a0 = _mm512_dpbusd_epi32(a0, p0[2], x2);
            a0 = _mm512_dpbusd_epi32(a0, p0[3], x3);

            let mut a1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p1[0], x0);
            a1 = _mm512_dpbusd_epi32(a1, p1[1], x1);
            a1 = _mm512_dpbusd_epi32(a1, p1[2], x2);
            a1 = _mm512_dpbusd_epi32(a1, p1[3], x3);

            if signed_u8_bias {
                let mut sumx = _mm512_dpbusd_epi32(_mm512_setzero_si512(), c.ones, x0);
                sumx = _mm512_dpbusd_epi32(sumx, c.ones, x1);
                sumx = _mm512_dpbusd_epi32(sumx, c.ones, x2);
                sumx = _mm512_dpbusd_epi32(sumx, c.ones, x3);
                let sbias = _mm512_slli_epi32::<7>(sumx);
                a0 = _mm512_sub_epi32(a0, sbias);
                a1 = _mm512_sub_epi32(a1, sbias);
            }

            facc0[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), _mm512_mul_ps(effv0, xd_s), facc0[t]);
            facc1[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), _mm512_mul_ps(effv1, xd_s), facc1[t]);

            if HI {
                let xjb_s = &*a.xjb.add(s);
                let xb0 = _mm512_load_si512(xjb_s[0].as_ptr() as *const __m512i);
                let xb1 = _mm512_load_si512(xjb_s[1].as_ptr() as *const __m512i);
                let xb2 = _mm512_load_si512(xjb_s[2].as_ptr() as *const __m512i);
                let xb3 = _mm512_load_si512(xjb_s[3].as_ptr() as *const __m512i);
                let xdb_s = _mm512_load_ps((*a.xdb.add(s)).as_ptr());

                let mut b0acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p0[0], xb0);
                b0acc = _mm512_dpbusd_epi32(b0acc, p0[1], xb1);
                b0acc = _mm512_dpbusd_epi32(b0acc, p0[2], xb2);
                b0acc = _mm512_dpbusd_epi32(b0acc, p0[3], xb3);

                let mut b1acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p1[0], xb0);
                b1acc = _mm512_dpbusd_epi32(b1acc, p1[1], xb1);
                b1acc = _mm512_dpbusd_epi32(b1acc, p1[2], xb2);
                b1acc = _mm512_dpbusd_epi32(b1acc, p1[3], xb3);

                if signed_u8_bias {
                    let mut sumxb = _mm512_dpbusd_epi32(_mm512_setzero_si512(), c.ones, xb0);
                    sumxb = _mm512_dpbusd_epi32(sumxb, c.ones, xb1);
                    sumxb = _mm512_dpbusd_epi32(sumxb, c.ones, xb2);
                    sumxb = _mm512_dpbusd_epi32(sumxb, c.ones, xb3);
                    let sbb = _mm512_slli_epi32::<7>(sumxb);
                    b0acc = _mm512_sub_epi32(b0acc, sbb);
                    b1acc = _mm512_sub_epi32(b1acc, sbb);
                }

                facc0[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(b0acc), _mm512_mul_ps(effv0, xdb_s), facc0[t]);
                facc1[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(b1acc), _mm512_mul_ps(effv1, xdb_s), facc1[t]);
            }
            if !signed_u8_bias {
                let xs4_s = _mm512_load_ps((*a.xs4.add(s)).as_ptr());
                facc0[t] = _mm512_fnmadd_ps(effh0, xs4_s, facc0[t]);
                facc1[t] = _mm512_fnmadd_ps(effh1, xs4_s, facc1[t]);
            }
        }
    }

    for t in 0..M {
        out0[t] = _mm512_reduce_add_ps(facc0[t]);
        out1[t] = _mm512_reduce_add_ps(facc1[t]);
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn row_dot_4r_m1<const CODE: u8, const HI: bool, const DO_PF: bool>(
    n_sb: usize,
    row0: *const u8,
    row1: *const u8,
    row2: *const u8,
    row3: *const u8,
    a: &ActPtrs,
    c: &UnpackConsts,
    pf0: *const u8,
    rbytes: usize,
) -> [f32; 4] {
    let sb = sk_sb_bytes_c(CODE);
    let signed_u8_bias = CODE == CODE_S8K || CODE == CODE_S1_5;
    let mut facc0 = _mm512_setzero_ps();
    let mut facc1 = _mm512_setzero_ps();
    let mut facc2 = _mm512_setzero_ps();
    let mut facc3 = _mm512_setzero_ps();

    for s in 0..n_sb {
        if DO_PF {
            prefetch_sb_lines(pf0.add(s * sb), sb);
            prefetch_sb_lines(pf0.add(rbytes + s * sb), sb);
            prefetch_sb_lines(pf0.add(2 * rbytes + s * sb), sb);
            prefetch_sb_lines(pf0.add(3 * rbytes + s * sb), sb);
        }
        let xj_s = &*a.xj.add(s);
        let x0 = _mm512_load_si512(xj_s[0].as_ptr() as *const __m512i);
        let x1 = _mm512_load_si512(xj_s[1].as_ptr() as *const __m512i);
        let x2 = _mm512_load_si512(xj_s[2].as_ptr() as *const __m512i);
        let x3 = _mm512_load_si512(xj_s[3].as_ptr() as *const __m512i);
        let xd_s = _mm512_load_ps((*a.xd.add(s)).as_ptr());
        let sbias = if signed_u8_bias {
            let mut sumx = _mm512_dpbusd_epi32(_mm512_setzero_si512(), c.ones, x0);
            sumx = _mm512_dpbusd_epi32(sumx, c.ones, x1);
            sumx = _mm512_dpbusd_epi32(sumx, c.ones, x2);
            sumx = _mm512_dpbusd_epi32(sumx, c.ones, x3);
            _mm512_slli_epi32::<7>(sumx)
        } else {
            _mm512_setzero_si512()
        };
        let (xb0, xb1, xb2, xb3, xdb_s, sbb) = if HI {
            let xjb_s = &*a.xjb.add(s);
            let b0 = _mm512_load_si512(xjb_s[0].as_ptr() as *const __m512i);
            let b1 = _mm512_load_si512(xjb_s[1].as_ptr() as *const __m512i);
            let b2 = _mm512_load_si512(xjb_s[2].as_ptr() as *const __m512i);
            let b3 = _mm512_load_si512(xjb_s[3].as_ptr() as *const __m512i);
            let db = _mm512_load_ps((*a.xdb.add(s)).as_ptr());
            let bb = if signed_u8_bias {
                let mut sumxb = _mm512_dpbusd_epi32(_mm512_setzero_si512(), c.ones, b0);
                sumxb = _mm512_dpbusd_epi32(sumxb, c.ones, b1);
                sumxb = _mm512_dpbusd_epi32(sumxb, c.ones, b2);
                sumxb = _mm512_dpbusd_epi32(sumxb, c.ones, b3);
                _mm512_slli_epi32::<7>(sumxb)
            } else {
                _mm512_setzero_si512()
            };
            (b0, b1, b2, b3, db, bb)
        } else {
            (
                _mm512_setzero_si512(),
                _mm512_setzero_si512(),
                _mm512_setzero_si512(),
                _mm512_setzero_si512(),
                _mm512_setzero_ps(),
                _mm512_setzero_si512(),
            )
        };
        let xs4_s = if !signed_u8_bias {
            _mm512_load_ps((*a.xs4.add(s)).as_ptr())
        } else {
            _mm512_setzero_ps()
        };

        macro_rules! accum_row_m1 {
            ($rptr:expr, $facc:expr) => {{
                let blk = $rptr.add(s * sb);
                let (effv, effh) = decode_blk_scales::<CODE>(blk, c);
                let p = unpack_planes_no_vbmi::<CODE>(blk.add(6), c);
                let mut acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p[0], x0);
                acc = _mm512_dpbusd_epi32(acc, p[1], x1);
                acc = _mm512_dpbusd_epi32(acc, p[2], x2);
                acc = _mm512_dpbusd_epi32(acc, p[3], x3);
                if signed_u8_bias {
                    acc = _mm512_sub_epi32(acc, sbias);
                }
                $facc = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(acc),
                    _mm512_mul_ps(effv, xd_s),
                    $facc,
                );
                if HI {
                    let mut accb = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p[0], xb0);
                    accb = _mm512_dpbusd_epi32(accb, p[1], xb1);
                    accb = _mm512_dpbusd_epi32(accb, p[2], xb2);
                    accb = _mm512_dpbusd_epi32(accb, p[3], xb3);
                    if signed_u8_bias {
                        accb = _mm512_sub_epi32(accb, sbb);
                    }
                    $facc = _mm512_fmadd_ps(
                        _mm512_cvtepi32_ps(accb),
                        _mm512_mul_ps(effv, xdb_s),
                        $facc,
                    );
                }
                if !signed_u8_bias {
                    $facc = _mm512_fnmadd_ps(effh, xs4_s, $facc);
                }
            }};
        }

        accum_row_m1!(row0, facc0);
        accum_row_m1!(row1, facc1);
        accum_row_m1!(row2, facc2);
        accum_row_m1!(row3, facc3);
    }

    [
        _mm512_reduce_add_ps(facc0),
        _mm512_reduce_add_ps(facc1),
        _mm512_reduce_add_ps(facc2),
        _mm512_reduce_add_ps(facc3),
    ]
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
unsafe fn rows_m<const CODE: u8, const M: usize, const HI: bool>(
    n_sb: usize,
    w: *const u8,
    nrows: usize,
    out_stride: usize,
    xs: &[ActPtrs; M],
    out: *mut f32,
    pf_rows: usize,
) {
    let rbytes = n_sb * sk_sb_bytes_c(CODE);
    let c = load_unpack_consts::<CODE>();
    let inner_pf = pf_rows == 0;
    let pf_dist = if pf_rows > 0 { pf_rows.max(4) } else { 0 };
    let use_2r = matches!(
        CODE,
        CODE_S2K | CODE_S3K | CODE_S4K | CODE_S5K | CODE_S6K | CODE_S8K
    );

    let mut r = 0usize;
    if use_2r && M == 1 {
        while r + 3 < nrows {
            let vals = if pf_dist > 0 && r + pf_dist + 3 < nrows {
                row_dot_4r_m1::<CODE, HI, true>(
                    n_sb,
                    w.add(r * rbytes),
                    w.add((r + 1) * rbytes),
                    w.add((r + 2) * rbytes),
                    w.add((r + 3) * rbytes),
                    &xs[0],
                    &c,
                    w.add((r + pf_dist) * rbytes),
                    rbytes,
                )
            } else {
                row_dot_4r_m1::<CODE, HI, false>(
                    n_sb,
                    w.add(r * rbytes),
                    w.add((r + 1) * rbytes),
                    w.add((r + 2) * rbytes),
                    w.add((r + 3) * rbytes),
                    &xs[0],
                    &c,
                    core::ptr::null(),
                    rbytes,
                )
            };
            *out.add(r) = vals[0];
            *out.add(r + 1) = vals[1];
            *out.add(r + 2) = vals[2];
            *out.add(r + 3) = vals[3];
            r += 4;
        }
    }
    if use_2r && M <= 4 {
        while r + 1 < nrows {
            let mut o0 = [0.0f32; M];
            let mut o1 = [0.0f32; M];
            if pf_dist > 0 && r + pf_dist + 1 < nrows {
                row_dot_2r::<CODE, M, HI, true>(
                    n_sb,
                    w.add(r * rbytes),
                    w.add((r + 1) * rbytes),
                    xs,
                    &mut o0,
                    &mut o1,
                    &c,
                    w.add((r + pf_dist) * rbytes),
                    w.add((r + pf_dist + 1) * rbytes),
                );
            } else {
                row_dot_2r::<CODE, M, HI, false>(
                    n_sb,
                    w.add(r * rbytes),
                    w.add((r + 1) * rbytes),
                    xs,
                    &mut o0,
                    &mut o1,
                    &c,
                    core::ptr::null(),
                    core::ptr::null(),
                );
            }
            for i in 0..M {
                *out.add(i * out_stride + r) = o0[i];
                *out.add(i * out_stride + r + 1) = o1[i];
            }
            r += 2;
        }
    }
    while r < nrows {
        let mut o = [0.0f32; M];
        if pf_dist > 0 && r + pf_dist < nrows {
            row_dot_1r::<CODE, M, HI, true>(
                n_sb,
                w.add(r * rbytes),
                xs,
                &mut o,
                &c,
                w.add((r + pf_dist) * rbytes),
                false,
            );
        } else {
            row_dot_1r::<CODE, M, HI, false>(
                n_sb,
                w.add(r * rbytes),
                xs,
                &mut o,
                &c,
                core::ptr::null(),
                inner_pf,
            );
        }
        for i in 0..M {
            *out.add(i * out_stride + r) = o[i];
        }
        r += 1;
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn rows_gemm_ptrs_raw_avx512(
    code: SkCode,
    n_sb: usize,
    w: &[u8],
    nrows: usize,
    out_stride: usize,
    xs: &[ActPtrs],
    out: *mut f32,
    hi: bool,
    pf_rows: usize,
) {
    let m = xs.len();
    debug_assert!(w.len() >= nrows * n_sb * code.superblock_bytes());
    let mut g0 = 0;
    while g0 < m {
        let mg = (m - g0).min(8);
        let op = out.add(g0 * out_stride);
        macro_rules! disp_cm {
            ($code:expr, $n:expr, $hi:expr) => {{
                let mut arr = [xs[g0]; $n];
                let mut i = 1;
                while i < $n {
                    arr[i] = xs[g0 + i];
                    i += 1;
                }
                rows_m::<$code, $n, $hi>(n_sb, w.as_ptr(), nrows, out_stride, &arr, op, pf_rows);
            }};
        }
        macro_rules! disp_code {
            ($code:expr) => {
                if hi {
                    match mg {
                        1 => disp_cm!($code, 1, true),
                        2 => disp_cm!($code, 2, true),
                        3 => disp_cm!($code, 3, true),
                        4 => disp_cm!($code, 4, true),
                        5 => disp_cm!($code, 5, true),
                        6 => disp_cm!($code, 6, true),
                        7 => disp_cm!($code, 7, true),
                        _ => disp_cm!($code, 8, true),
                    }
                } else {
                    match mg {
                        1 => disp_cm!($code, 1, false),
                        2 => disp_cm!($code, 2, false),
                        3 => disp_cm!($code, 3, false),
                        4 => disp_cm!($code, 4, false),
                        5 => disp_cm!($code, 5, false),
                        6 => disp_cm!($code, 6, false),
                        7 => disp_cm!($code, 7, false),
                        _ => disp_cm!($code, 8, false),
                    }
                }
            };
        }
        match code {
            SkCode::S1_25 => disp_code!(CODE_S1_25),
            SkCode::S1_5 => disp_code!(CODE_S1_5),
            SkCode::S2K => disp_code!(CODE_S2K),
            SkCode::S3K => disp_code!(CODE_S3K),
            SkCode::S4K => disp_code!(CODE_S4K),
            SkCode::S5K => disp_code!(CODE_S5K),
            SkCode::S6K => disp_code!(CODE_S6K),
            SkCode::S8K => disp_code!(CODE_S8K),
        }
        g0 += mg;
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn rows_gemm_ptrs_avx512(
    code: SkCode,
    n_sb: usize,
    w: &[u8],
    nrows: usize,
    out_stride: usize,
    xs: &[ActPtrs],
    out: &mut [f32],
    hi: bool,
    pf_rows: usize,
) {
    rows_gemm_ptrs_raw_avx512(
        code,
        n_sb,
        w,
        nrows,
        out_stride,
        xs,
        out.as_mut_ptr(),
        hi,
        pf_rows,
    );
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
pub unsafe fn rows_gemm_avx512(
    code: SkCode,
    w: &[u8],
    nrows: usize,
    xs: &[*const ActRow],
    out: &mut [f32],
    hi: bool,
    pf_rows: usize,
) {
    let mut g0 = 0usize;
    while g0 < xs.len() {
        let mg = (xs.len() - g0).min(32);
        let mut ptrs = [ActPtrs {
            xj: core::ptr::null(),
            xd: core::ptr::null(),
            xs4: core::ptr::null(),
            xjb: core::ptr::null(),
            xdb: core::ptr::null(),
        }; 32];
        for i in 0..mg {
            ptrs[i] = (*xs[g0 + i]).as_ptrs();
        }
        rows_gemm_ptrs_avx512(
            code,
            HY4_NSB,
            w,
            nrows,
            nrows,
            &ptrs[..mg],
            &mut out[g0 * nrows..(g0 + mg) * nrows],
            hi,
            pf_rows,
        );
        g0 += mg;
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
pub unsafe fn quantize_q8_1_g64_avx512(x: &[f32], out: &mut [BlockQ8_1G64]) {
    let abs_mask = _mm512_set1_epi32(0x7FFF_FFFF);
    let vp127 = _mm512_set1_ps(127.0f32);
    let vm127 = _mm512_set1_ps(-127.0f32);
    let xp = x.as_ptr();
    for (b, blk) in out.iter_mut().enumerate() {
        let p = xp.add(b * 64);
        let v0 = _mm512_loadu_ps(p);
        let v1 = _mm512_loadu_ps(p.add(16));
        let v2 = _mm512_loadu_ps(p.add(32));
        let v3 = _mm512_loadu_ps(p.add(48));

        let a0 = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(v0), abs_mask));
        let a1 = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(v1), abs_mask));
        let a2 = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(v2), abs_mask));
        let a3 = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(v3), abs_mask));
        let m01 = _mm512_max_ps(a0, a1);
        let m23 = _mm512_max_ps(a2, a3);
        let amax = _mm512_reduce_max_ps(_mm512_max_ps(m01, m23));

        let d = amax / 127.0f32;
        let inv = if d > 0.0 { 1.0f32 / d } else { 0.0 };
        let vinv = _mm512_set1_ps(inv);

        let q0 = _mm512_cvtps_epi32(_mm512_min_ps(vp127, _mm512_max_ps(vm127, _mm512_mul_ps(v0, vinv))));
        let q1 = _mm512_cvtps_epi32(_mm512_min_ps(vp127, _mm512_max_ps(vm127, _mm512_mul_ps(v1, vinv))));
        let q2 = _mm512_cvtps_epi32(_mm512_min_ps(vp127, _mm512_max_ps(vm127, _mm512_mul_ps(v2, vinv))));
        let q3 = _mm512_cvtps_epi32(_mm512_min_ps(vp127, _mm512_max_ps(vm127, _mm512_mul_ps(v3, vinv))));

        let qp = blk.qs.as_mut_ptr();
        _mm_store_si128(qp as *mut __m128i, _mm512_cvtepi32_epi8(q0));
        _mm_store_si128(qp.add(16) as *mut __m128i, _mm512_cvtepi32_epi8(q1));
        _mm_store_si128(qp.add(32) as *mut __m128i, _mm512_cvtepi32_epi8(q2));
        _mm_store_si128(qp.add(48) as *mut __m128i, _mm512_cvtepi32_epi8(q3));

        let sum_v = _mm512_add_epi32(_mm512_add_epi32(q0, q1), _mm512_add_epi32(q2, q3));
        let sum = _mm512_reduce_add_epi32(sum_v);
        blk.d = d;
        blk.s = d * (sum as f32);
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
pub unsafe fn swiglu_limit_64_avx512(
    g: &[f32; 64],
    u: &[f32; 64],
    sq: &[f32; 64],
    limit: f32,
    out: &mut [f32; 64],
) {
    let lim_hi = _mm512_set1_ps(limit);
    let lim_lo = _mm512_set1_ps(-limit);
    let one = _mm512_set1_ps(1.0);
    let exp_lo = _mm512_set1_ps(-88.0);
    let exp_hi = _mm512_set1_ps(88.0);
    let log2e = _mm512_set1_ps(1.4426950408889634);
    let ln2_hi = _mm512_set1_ps(0.693145751953125);
    let ln2_lo = _mm512_set1_ps(1.4286068203094172e-6);
    let c5 = _mm512_set1_ps(1.9875691500e-4);
    let c4 = _mm512_set1_ps(1.3981999507e-3);
    let c3 = _mm512_set1_ps(8.3334519073e-3);
    let c2 = _mm512_set1_ps(4.1665795894e-2);
    let c1 = _mm512_set1_ps(1.6666665459e-1);
    let c0 = _mm512_set1_ps(0.5);

    for off in [0usize, 16, 32, 48] {
        let gv = _mm512_loadu_ps(g.as_ptr().add(off));
        let uv = _mm512_loadu_ps(u.as_ptr().add(off));
        let sqv = _mm512_loadu_ps(sq.as_ptr().add(off));

        let neg_g = _mm512_sub_ps(_mm512_setzero_ps(), gv);
        let t = _mm512_min_ps(exp_hi, _mm512_max_ps(exp_lo, neg_g));
        let k = _mm512_roundscale_ps::<0x08>(_mm512_mul_ps(t, log2e));
        let f = _mm512_fnmadd_ps(k, ln2_lo, _mm512_fnmadd_ps(k, ln2_hi, t));

        let mut p = _mm512_fmadd_ps(c5, f, c4);
        p = _mm512_fmadd_ps(p, f, c3);
        p = _mm512_fmadd_ps(p, f, c2);
        p = _mm512_fmadd_ps(p, f, c1);
        p = _mm512_fmadd_ps(p, f, c0);
        p = _mm512_fmadd_ps(p, _mm512_mul_ps(f, f), _mm512_add_ps(one, f));
        let exp_neg_g = _mm512_scalef_ps(p, k);

        let si = _mm512_div_ps(gv, _mm512_add_ps(one, exp_neg_g));
        let sc = _mm512_min_ps(si, lim_hi);
        let uc = _mm512_min_ps(lim_hi, _mm512_max_ps(lim_lo, uv));
        let res = _mm512_div_ps(_mm512_mul_ps(sc, uc), sqv);
        _mm512_storeu_ps(out.as_mut_ptr().add(off), res);
    }
}
