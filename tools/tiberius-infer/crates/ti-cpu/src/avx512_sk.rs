use core::arch::x86_64::*;

use crate::q8_act::{
    ActPtrs, ActRow, BlockQ8_1G64, ACT_SB_XD_OFF, ACT_SB_XDB_OFF, ACT_SB_XJ_OFF, ACT_SB_XJB_OFF,
    ACT_SB_XS4_OFF, HY4_NSB,
};
use crate::sk_formats::{SkCode, S125_CODEBOOK, TRIT5_TABLE};

const TR_LANE_128: [u8; 16] = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];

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
unsafe fn transpose_4x16_xmm(
    b0: __m128i,
    b1: __m128i,
    b2: __m128i,
    b3: __m128i,
    lane128: __m128i,
) -> [__m128i; 4] {
    let s0 = _mm_shuffle_epi8(b0, lane128);
    let s1 = _mm_shuffle_epi8(b1, lane128);
    let s2 = _mm_shuffle_epi8(b2, lane128);
    let s3 = _mm_shuffle_epi8(b3, lane128);
    let t0 = _mm_unpacklo_epi32(s0, s1);
    let t1 = _mm_unpackhi_epi32(s0, s1);
    let t2 = _mm_unpacklo_epi32(s2, s3);
    let t3 = _mm_unpackhi_epi32(s2, s3);
    [
        _mm_unpacklo_epi64(t0, t2),
        _mm_unpackhi_epi64(t0, t2),
        _mm_unpacklo_epi64(t1, t3),
        _mm_unpackhi_epi64(t1, t3),
    ]
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn store_block_avx512(a: &mut ActRow, b: usize, blk: &BlockQ8_1G64) {
    let sb = b >> 2;
    let l = b & 3;
    let lane128 = _mm_loadu_si128(TR_LANE_128.as_ptr() as *const __m128i);
    let qp = blk.qs.as_ptr();
    let r = transpose_4x16_xmm(
        _mm_load_si128(qp as *const __m128i),
        _mm_load_si128(qp.add(16) as *const __m128i),
        _mm_load_si128(qp.add(32) as *const __m128i),
        _mm_load_si128(qp.add(48) as *const __m128i),
        lane128,
    );
    let dst = &mut a.sb[sb];
    _mm_store_si128(dst.xj[0].as_mut_ptr().add(l * 16) as *mut __m128i, r[0]);
    _mm_store_si128(dst.xj[1].as_mut_ptr().add(l * 16) as *mut __m128i, r[1]);
    _mm_store_si128(dst.xj[2].as_mut_ptr().add(l * 16) as *mut __m128i, r[2]);
    _mm_store_si128(dst.xj[3].as_mut_ptr().add(l * 16) as *mut __m128i, r[3]);
    _mm_store_ps(dst.xd.as_mut_ptr().add(l * 4), _mm_set1_ps(blk.d));
    _mm_store_ps(dst.xs4.as_mut_ptr().add(l * 4), _mm_set1_ps(0.25 * blk.s));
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
    let lane128 = _mm_loadu_si128(TR_LANE_128.as_ptr() as *const __m128i);
    let qp1 = blk.qs.as_ptr();
    let r = transpose_4x16_xmm(
        _mm_load_si128(qp1 as *const __m128i),
        _mm_load_si128(qp1.add(16) as *const __m128i),
        _mm_load_si128(qp1.add(32) as *const __m128i),
        _mm_load_si128(qp1.add(48) as *const __m128i),
        lane128,
    );
    let qp2 = blk2.qs.as_ptr();
    let r2 = transpose_4x16_xmm(
        _mm_load_si128(qp2 as *const __m128i),
        _mm_load_si128(qp2.add(16) as *const __m128i),
        _mm_load_si128(qp2.add(32) as *const __m128i),
        _mm_load_si128(qp2.add(48) as *const __m128i),
        lane128,
    );
    let dst = &mut a.sb[sb];
    _mm_store_si128(dst.xj[0].as_mut_ptr().add(l * 16) as *mut __m128i, r[0]);
    _mm_store_si128(dst.xj[1].as_mut_ptr().add(l * 16) as *mut __m128i, r[1]);
    _mm_store_si128(dst.xj[2].as_mut_ptr().add(l * 16) as *mut __m128i, r[2]);
    _mm_store_si128(dst.xj[3].as_mut_ptr().add(l * 16) as *mut __m128i, r[3]);
    _mm_store_si128(dst.xjb[0].as_mut_ptr().add(l * 16) as *mut __m128i, r2[0]);
    _mm_store_si128(dst.xjb[1].as_mut_ptr().add(l * 16) as *mut __m128i, r2[1]);
    _mm_store_si128(dst.xjb[2].as_mut_ptr().add(l * 16) as *mut __m128i, r2[2]);
    _mm_store_si128(dst.xjb[3].as_mut_ptr().add(l * 16) as *mut __m128i, r2[3]);
    _mm_store_ps(dst.xd.as_mut_ptr().add(l * 4), _mm_set1_ps(blk.d));
    _mm_store_ps(dst.xdb.as_mut_ptr().add(l * 4), _mm_set1_ps(blk2.d));
    _mm_store_ps(
        dst.xs4.as_mut_ptr().add(l * 4),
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
        CODE_S1_5 => 1.0,
        CODE_S2K => 1.5,
        CODE_S3K => 3.5,
        CODE_S4K => 7.5,
        CODE_S5K => 15.5,
        CODE_S6K => 31.5,
        CODE_S8K => 128.0,
        _ => 0.0,
    }
}

struct UnpackConsts {
    effidx: __m512i,
    inv255: __m128,
    halfv: __m512,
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

#[cfg_attr(
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    )),
    target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c"),
    inline
)]
#[cfg_attr(
    all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    ),
    inline(always)
)]
unsafe fn transpose4x16_c(v: __m512i, tr_lane: __m512i, tr_perm: __m512i) -> __m512i {
    let t = _mm512_shuffle_epi8(v, tr_lane);
    _mm512_permutexvar_epi32(tr_perm, t)
}

#[cfg_attr(
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    )),
    target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c"),
    inline
)]
#[cfg_attr(
    all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    ),
    inline(always)
)]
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

#[cfg_attr(
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    )),
    target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c"),
    inline
)]
#[cfg_attr(
    all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    ),
    inline(always)
)]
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
                q[5 * i] = (t[0] + 1) as u8;
                q[5 * i + 1] = (t[1] + 1) as u8;
                q[5 * i + 2] = (t[2] + 1) as u8;
                q[5 * i + 3] = (t[3] + 1) as u8;
                q[5 * i + 4] = (t[4] + 1) as u8;
            }
            q[255] = (TRIT5_TABLE[*pl.add(51) as usize][0] + 1) as u8;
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

#[cfg_attr(
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    )),
    target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c"),
    inline
)]
#[cfg_attr(
    all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    ),
    inline(always)
)]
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

#[cfg_attr(
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    )),
    target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c"),
    inline
)]
#[cfg_attr(
    all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    ),
    inline(always)
)]
unsafe fn prefetch_sb_exact<const CODE: u8, const T0: bool>(p: *const u8) {
    let sb = sk_sb_bytes_c(CODE);
    if T0 {
        _mm_prefetch(p as *const i8, _MM_HINT_T0);
        if sb > 64 {
            _mm_prefetch(p.add(64) as *const i8, _MM_HINT_T0);
        }
        if sb > 128 {
            _mm_prefetch(p.add(128) as *const i8, _MM_HINT_T0);
        }
        if sb > 192 {
            _mm_prefetch(p.add(192) as *const i8, _MM_HINT_T0);
        }
        if sb > 256 {
            _mm_prefetch(p.add(256) as *const i8, _MM_HINT_T0);
        }
    } else {
        _mm_prefetch(p as *const i8, _MM_HINT_T1);
        if sb > 64 {
            _mm_prefetch(p.add(64) as *const i8, _MM_HINT_T1);
        }
        if sb > 128 {
            _mm_prefetch(p.add(128) as *const i8, _MM_HINT_T1);
        }
        if sb > 192 {
            _mm_prefetch(p.add(192) as *const i8, _MM_HINT_T1);
        }
        if sb > 256 {
            _mm_prefetch(p.add(256) as *const i8, _MM_HINT_T1);
        }
    }
}

#[cfg_attr(
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    )),
    target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c"),
    inline
)]
#[cfg_attr(
    all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    ),
    inline(always)
)]
unsafe fn hsum4_ps(v0: __m512, v1: __m512, v2: __m512, v3: __m512) -> __m128 {
    let a0 = _mm256_add_ps(_mm512_castps512_ps256(v0), _mm512_extractf32x8_ps::<1>(v0));
    let a1 = _mm256_add_ps(_mm512_castps512_ps256(v1), _mm512_extractf32x8_ps::<1>(v1));
    let a2 = _mm256_add_ps(_mm512_castps512_ps256(v2), _mm512_extractf32x8_ps::<1>(v2));
    let a3 = _mm256_add_ps(_mm512_castps512_ps256(v3), _mm512_extractf32x8_ps::<1>(v3));
    let b0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps::<1>(a0));
    let b1 = _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps::<1>(a1));
    let b2 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps::<1>(a2));
    let b3 = _mm_add_ps(_mm256_castps256_ps128(a3), _mm256_extractf128_ps::<1>(a3));
    let t0 = _mm_hadd_ps(b0, b1);
    let t1 = _mm_hadd_ps(b2, b3);
    _mm_hadd_ps(t0, t1)
}

#[cfg_attr(
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    )),
    target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c"),
    inline
)]
#[cfg_attr(
    all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    ),
    inline(always)
)]
unsafe fn hsum1_ps(v0: __m512) -> f32 {
    let a0 = _mm256_add_ps(_mm512_castps512_ps256(v0), _mm512_extractf32x8_ps::<1>(v0));
    let b0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps::<1>(a0));
    let t0 = _mm_hadd_ps(b0, b0);
    let t1 = _mm_hadd_ps(t0, t0);
    _mm_cvtss_f32(t1)
}

#[cfg_attr(
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    )),
    target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c"),
    inline
)]
#[cfg_attr(
    all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    ),
    inline(always)
)]
unsafe fn dpbusd4_tree_reg(
    p: [__m512i; 4],
    x0: __m512i,
    x1: __m512i,
    x2: __m512i,
    x3: __m512i,
) -> __m512i {
    let mut lo = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p[0], x0);
    let mut hi = _mm512_dpbusd_epi32(_mm512_setzero_si512(), p[2], x2);
    lo = _mm512_dpbusd_epi32(lo, p[1], x1);
    hi = _mm512_dpbusd_epi32(hi, p[3], x3);
    _mm512_add_epi32(lo, hi)
}

#[cfg_attr(
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    )),
    target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c"),
    inline
)]
#[cfg_attr(
    all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    ),
    inline(always)
)]
unsafe fn dpbusd4_tree_ptr(p: [__m512i; 4], xj_ptr: *const u8) -> __m512i {
    let mut lo = _mm512_dpbusd_epi32(
        _mm512_setzero_si512(),
        p[0],
        _mm512_load_si512(xj_ptr as *const __m512i),
    );
    let mut hi = _mm512_dpbusd_epi32(
        _mm512_setzero_si512(),
        p[2],
        _mm512_load_si512(xj_ptr.add(128) as *const __m512i),
    );
    lo = _mm512_dpbusd_epi32(
        lo,
        p[1],
        _mm512_load_si512(xj_ptr.add(64) as *const __m512i),
    );
    hi = _mm512_dpbusd_epi32(
        hi,
        p[3],
        _mm512_load_si512(xj_ptr.add(192) as *const __m512i),
    );
    _mm512_add_epi32(lo, hi)
}

#[cfg_attr(
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    )),
    target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c"),
    inline
)]
#[cfg_attr(
    all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    ),
    inline(always)
)]
unsafe fn accum_planes_aos<const M: usize, const HI: bool>(
    p: [__m512i; 4],
    effv: __m512,
    effh: __m512,
    xs: &[ActPtrs; M],
    s_off: usize,
    facc: &mut [__m512; M],
) {
    for t in 0..M {
        let base = xs[t].base.add(s_off);
        let acc = dpbusd4_tree_ptr(p, base.add(ACT_SB_XJ_OFF));
        let sc = _mm512_mul_ps(effv, _mm512_load_ps(base.add(ACT_SB_XD_OFF) as *const f32));
        facc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), sc, facc[t]);
        if HI {
            let accb = dpbusd4_tree_ptr(p, base.add(ACT_SB_XJB_OFF));
            let scb = _mm512_mul_ps(effv, _mm512_load_ps(base.add(ACT_SB_XDB_OFF) as *const f32));
            facc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(accb), scb, facc[t]);
        }
        facc[t] = _mm512_fnmadd_ps(
            effh,
            _mm512_load_ps(base.add(ACT_SB_XS4_OFF) as *const f32),
            facc[t],
        );
    }
}

#[cfg_attr(
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    )),
    target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c"),
    inline
)]
#[cfg_attr(
    all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    ),
    inline(always)
)]
#[allow(clippy::too_many_arguments)]
unsafe fn row_dot_1r_m<const CODE: u8, const M: usize, const HI: bool, const DO_PF: bool>(
    n_sb: usize,
    row: *const u8,
    xs: &[ActPtrs; M],
    out: *mut f32,
    out_stride: usize,
    c: &UnpackConsts,
    pf0: *const u8,
    inner_pf: bool,
) {
    let sb = sk_sb_bytes_c(CODE);
    let stride = xs[0].sb_stride;
    let mut facc = [_mm512_setzero_ps(); M];
    let mut s_off = 0usize;

    for s in 0..n_sb {
        if DO_PF {
            prefetch_sb_exact::<CODE, true>(pf0.add(s * sb));
        } else if inner_pf && s + 2 < n_sb {
            prefetch_sb_exact::<CODE, true>(row.add((s + 2) * sb));
        }
        let blk = row.add(s * sb);
        let (effv, effh) = decode_blk_scales::<CODE>(blk, c);
        let p = unpack_planes_no_vbmi::<CODE>(blk.add(6), c);
        accum_planes_aos::<M, HI>(p, effv, effh, xs, s_off, &mut facc);
        s_off += stride;
    }

    for t in 0..M {
        *out.add(t * out_stride) = hsum1_ps(facc[t]);
    }
}

#[cfg_attr(
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    )),
    target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c"),
    inline
)]
#[cfg_attr(
    all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    ),
    inline(always)
)]
#[allow(clippy::too_many_arguments)]
unsafe fn row_dot_2r_m<const CODE: u8, const M: usize, const HI: bool, const DO_PF: bool>(
    n_sb: usize,
    row0: *const u8,
    row1: *const u8,
    xs: &[ActPtrs; M],
    out: *mut f32,
    out_stride: usize,
    c: &UnpackConsts,
    pf0: *const u8,
    rbytes: usize,
    inner_pf: bool,
) {
    let sb = sk_sb_bytes_c(CODE);
    let stride = xs[0].sb_stride;
    let mut facc0 = [_mm512_setzero_ps(); M];
    let mut facc1 = [_mm512_setzero_ps(); M];
    let mut s_off = 0usize;

    for s in 0..n_sb {
        if DO_PF {
            prefetch_sb_exact::<CODE, true>(pf0.add(s * sb));
            prefetch_sb_exact::<CODE, true>(pf0.add(rbytes + s * sb));
        } else if inner_pf && s + 2 < n_sb {
            prefetch_sb_exact::<CODE, true>(row0.add((s + 2) * sb));
            prefetch_sb_exact::<CODE, true>(row1.add((s + 2) * sb));
        }
        let b0 = row0.add(s * sb);
        let (effv0, effh0) = decode_blk_scales::<CODE>(b0, c);
        let p0 = unpack_planes_no_vbmi::<CODE>(b0.add(6), c);
        let b1 = row1.add(s * sb);
        let (effv1, effh1) = decode_blk_scales::<CODE>(b1, c);
        let p1 = unpack_planes_no_vbmi::<CODE>(b1.add(6), c);

        for t in 0..M {
            let base = xs[t].base.add(s_off);
            let (acc0, acc1) = if M <= 4 {
                let x0 = _mm512_load_si512(base.add(ACT_SB_XJ_OFF) as *const __m512i);
                let x1 = _mm512_load_si512(base.add(ACT_SB_XJ_OFF + 64) as *const __m512i);
                let x2 = _mm512_load_si512(base.add(ACT_SB_XJ_OFF + 128) as *const __m512i);
                let x3 = _mm512_load_si512(base.add(ACT_SB_XJ_OFF + 192) as *const __m512i);
                (
                    dpbusd4_tree_reg(p0, x0, x1, x2, x3),
                    dpbusd4_tree_reg(p1, x0, x1, x2, x3),
                )
            } else {
                let mut a0 = _mm512_setzero_si512();
                let mut a1 = _mm512_setzero_si512();
                for j in 0..4 {
                    let xj = _mm512_load_si512(base.add(ACT_SB_XJ_OFF + j * 64) as *const __m512i);
                    a0 = _mm512_dpbusd_epi32(a0, p0[j], xj);
                    a1 = _mm512_dpbusd_epi32(a1, p1[j], xj);
                }
                (a0, a1)
            };
            let xd = _mm512_load_ps(base.add(ACT_SB_XD_OFF) as *const f32);
            facc0[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc0), _mm512_mul_ps(effv0, xd), facc0[t]);
            facc1[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc1), _mm512_mul_ps(effv1, xd), facc1[t]);
            if HI {
                let (accb0, accb1) = if M <= 4 {
                    let xb0 = _mm512_load_si512(base.add(ACT_SB_XJB_OFF) as *const __m512i);
                    let xb1 = _mm512_load_si512(base.add(ACT_SB_XJB_OFF + 64) as *const __m512i);
                    let xb2 = _mm512_load_si512(base.add(ACT_SB_XJB_OFF + 128) as *const __m512i);
                    let xb3 = _mm512_load_si512(base.add(ACT_SB_XJB_OFF + 192) as *const __m512i);
                    (
                        dpbusd4_tree_reg(p0, xb0, xb1, xb2, xb3),
                        dpbusd4_tree_reg(p1, xb0, xb1, xb2, xb3),
                    )
                } else {
                    let mut a0 = _mm512_setzero_si512();
                    let mut a1 = _mm512_setzero_si512();
                    for j in 0..4 {
                        let xjb =
                            _mm512_load_si512(base.add(ACT_SB_XJB_OFF + j * 64) as *const __m512i);
                        a0 = _mm512_dpbusd_epi32(a0, p0[j], xjb);
                        a1 = _mm512_dpbusd_epi32(a1, p1[j], xjb);
                    }
                    (a0, a1)
                };
                let xdb = _mm512_load_ps(base.add(ACT_SB_XDB_OFF) as *const f32);
                facc0[t] =
                    _mm512_fmadd_ps(_mm512_cvtepi32_ps(accb0), _mm512_mul_ps(effv0, xdb), facc0[t]);
                facc1[t] =
                    _mm512_fmadd_ps(_mm512_cvtepi32_ps(accb1), _mm512_mul_ps(effv1, xdb), facc1[t]);
            }
            let xs4 = _mm512_load_ps(base.add(ACT_SB_XS4_OFF) as *const f32);
            facc0[t] = _mm512_fnmadd_ps(effh0, xs4, facc0[t]);
            facc1[t] = _mm512_fnmadd_ps(effh1, xs4, facc1[t]);
        }
        s_off += stride;
    }

    let mut t = 0usize;
    while t + 1 < M {
        let v = hsum4_ps(facc0[t], facc1[t], facc0[t + 1], facc1[t + 1]);
        let mut tmp = [0.0f32; 4];
        _mm_storeu_ps(tmp.as_mut_ptr(), v);
        *out.add(t * out_stride) = tmp[0];
        *out.add(t * out_stride + 1) = tmp[1];
        *out.add((t + 1) * out_stride) = tmp[2];
        *out.add((t + 1) * out_stride + 1) = tmp[3];
        t += 2;
    }
    if t < M {
        let v = hsum4_ps(facc0[t], facc1[t], facc0[t], facc1[t]);
        let mut tmp = [0.0f32; 4];
        _mm_storeu_ps(tmp.as_mut_ptr(), v);
        *out.add(t * out_stride) = tmp[0];
        *out.add(t * out_stride + 1) = tmp[1];
    }
}

#[cfg_attr(
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    )),
    target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c"),
    inline
)]
#[cfg_attr(
    all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    ),
    inline(always)
)]
#[allow(clippy::too_many_arguments)]
unsafe fn row_dot_4r_m1<const CODE: u8, const HI: bool, const DO_PF: bool>(
    n_sb: usize,
    row0: *const u8,
    row1: *const u8,
    row2: *const u8,
    row3: *const u8,
    a: ActPtrs,
    out: *mut f32,
    c: &UnpackConsts,
    pf0: *const u8,
    rbytes: usize,
    inner_pf: bool,
) {
    let sb = sk_sb_bytes_c(CODE);
    let mut facc0 = _mm512_setzero_ps();
    let mut facc1 = _mm512_setzero_ps();
    let mut facc2 = _mm512_setzero_ps();
    let mut facc3 = _mm512_setzero_ps();
    let mut base = a.base;

    for s in 0..n_sb {
        let x0 = _mm512_load_si512(base.add(ACT_SB_XJ_OFF) as *const __m512i);
        let x1 = _mm512_load_si512(base.add(ACT_SB_XJ_OFF + 64) as *const __m512i);
        let x2 = _mm512_load_si512(base.add(ACT_SB_XJ_OFF + 128) as *const __m512i);
        let x3 = _mm512_load_si512(base.add(ACT_SB_XJ_OFF + 192) as *const __m512i);
        let xd_s = _mm512_load_ps(base.add(ACT_SB_XD_OFF) as *const f32);
        let xs4_s = _mm512_load_ps(base.add(ACT_SB_XS4_OFF) as *const f32);
        let xdb_s = if HI {
            _mm512_load_ps(base.add(ACT_SB_XDB_OFF) as *const f32)
        } else {
            _mm512_setzero_ps()
        };
        let xjb_ptr = base.add(ACT_SB_XJB_OFF);

        macro_rules! accum_row_m1 {
            ($rptr:expr, $pf_off:expr, $facc:expr) => {{
                if DO_PF {
                    prefetch_sb_exact::<CODE, true>(pf0.add($pf_off + s * sb));
                } else if inner_pf && s + 2 < n_sb {
                    prefetch_sb_exact::<CODE, true>($rptr.add((s + 2) * sb));
                }
                let blk = $rptr.add(s * sb);
                let (effv, effh) = decode_blk_scales::<CODE>(blk, c);
                let p = unpack_planes_no_vbmi::<CODE>(blk.add(6), c);
                let acc = dpbusd4_tree_reg(p, x0, x1, x2, x3);
                $facc = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(acc),
                    _mm512_mul_ps(effv, xd_s),
                    $facc,
                );
                if HI {
                    let accb = dpbusd4_tree_ptr(p, xjb_ptr);
                    $facc = _mm512_fmadd_ps(
                        _mm512_cvtepi32_ps(accb),
                        _mm512_mul_ps(effv, xdb_s),
                        $facc,
                    );
                }
                $facc = _mm512_fnmadd_ps(effh, xs4_s, $facc);
            }};
        }

        accum_row_m1!(row0, 0, facc0);
        accum_row_m1!(row1, rbytes, facc1);
        accum_row_m1!(row2, 2 * rbytes, facc2);
        accum_row_m1!(row3, 3 * rbytes, facc3);
        base = base.add(a.sb_stride);
    }

    _mm_storeu_ps(out, hsum4_ps(facc0, facc1, facc2, facc3));
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
#[inline(never)]
unsafe fn rows_m<const CODE: u8, const M: usize, const HI: bool>(
    n_sb: usize,
    w: *const u8,
    nrows: usize,
    out_stride: usize,
    xs: &[ActPtrs; M],
    out: *mut f32,
    pf_rows: usize,
) {
    let sb = sk_sb_bytes_c(CODE);
    let rbytes = n_sb * sb;
    let c = load_unpack_consts::<CODE>();
    let pf_dist = if pf_rows > 0 { pf_rows.max(4) } else { 0 };
    let use_multi = matches!(
        CODE,
        CODE_S2K | CODE_S3K | CODE_S4K | CODE_S5K | CODE_S6K | CODE_S8K
    );

    let cold_r = nrows.min(4);
    for cr in 0..cold_r {
        if cr < 2 {
            prefetch_sb_exact::<CODE, true>(w.add(cr * rbytes));
        } else {
            prefetch_sb_exact::<CODE, false>(w.add(cr * rbytes));
        }
    }

    let mut r = 0usize;
    if use_multi && M == 1 {
        while r + 7 < nrows {
            let pf_r = if pf_dist > 0 && r + pf_dist + 3 < nrows {
                r + pf_dist
            } else {
                r + 4
            };
            row_dot_4r_m1::<CODE, HI, true>(
                n_sb,
                w.add(r * rbytes),
                w.add((r + 1) * rbytes),
                w.add((r + 2) * rbytes),
                w.add((r + 3) * rbytes),
                xs[0],
                out.add(r),
                &c,
                w.add(pf_r * rbytes),
                rbytes,
                false,
            );
            r += 4;
        }
        if r + 3 < nrows {
            row_dot_4r_m1::<CODE, HI, false>(
                n_sb,
                w.add(r * rbytes),
                w.add((r + 1) * rbytes),
                w.add((r + 2) * rbytes),
                w.add((r + 3) * rbytes),
                xs[0],
                out.add(r),
                &c,
                core::ptr::null(),
                rbytes,
                true,
            );
            r += 4;
        }
    }
    if use_multi {
        while r + 3 < nrows {
            let pf_r = if pf_dist > 0 && r + pf_dist + 1 < nrows {
                r + pf_dist
            } else {
                r + 2
            };
            row_dot_2r_m::<CODE, M, HI, true>(
                n_sb,
                w.add(r * rbytes),
                w.add((r + 1) * rbytes),
                xs,
                out.add(r),
                out_stride,
                &c,
                w.add(pf_r * rbytes),
                rbytes,
                false,
            );
            r += 2;
        }
        if r + 1 < nrows {
            row_dot_2r_m::<CODE, M, HI, false>(
                n_sb,
                w.add(r * rbytes),
                w.add((r + 1) * rbytes),
                xs,
                out.add(r),
                out_stride,
                &c,
                core::ptr::null(),
                rbytes,
                true,
            );
            r += 2;
        }
    }
    while r < nrows {
        let op = out.add(r);
        if pf_dist > 0 && r + pf_dist < nrows {
            row_dot_1r_m::<CODE, M, HI, true>(
                n_sb,
                w.add(r * rbytes),
                xs,
                op,
                out_stride,
                &c,
                w.add((r + pf_dist) * rbytes),
                false,
            );
        } else {
            row_dot_1r_m::<CODE, M, HI, false>(
                n_sb,
                w.add(r * rbytes),
                xs,
                op,
                out_stride,
                &c,
                core::ptr::null(),
                true,
            );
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
        let mut ptrs = [ActPtrs::null(); 32];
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

struct R4Consts {
    inv255_512: __m512,
    halfv: __m512,
    m3: __m512i,
    m15: __m512i,
    m30: __m512i,
    hi4: __m512i,
    hi16: __m512i,
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
#[inline]
unsafe fn load_r4_consts<const CODE: u8>() -> R4Consts {
    R4Consts {
        inv255_512: _mm512_set1_ps(1.0f32 / 255.0f32),
        halfv: _mm512_set1_ps(sk_half_bias_c(CODE)),
        m3: _mm512_set1_epi8(3),
        m15: _mm512_set1_epi8(15),
        m30: _mm512_set1_epi8(0x30),
        hi4: _mm512_set1_epi8(4),
        hi16: _mm512_set1_epi8(16),
    }
}

#[cfg_attr(
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    )),
    target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c"),
    inline
)]
#[cfg_attr(
    all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    ),
    inline(always)
)]
unsafe fn decode_r4_ev4(quad: *const u8, inv255_512: __m512) -> __m512 {
    let d4 = _mm_cvtph_ps(_mm_loadl_epi64(quad as *const __m128i));
    let d16 = _mm512_broadcast_f32x4(d4);
    let u16 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
        quad.add(8) as *const __m128i,
    )));
    _mm512_mul_ps(_mm512_mul_ps(u16, inv255_512), d16)
}

#[cfg_attr(
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    )),
    target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c"),
    inline
)]
#[cfg_attr(
    all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    ),
    inline(always)
)]
unsafe fn extract_r4_row_scale<const K: usize>(ev4: __m512, halfv: __m512) -> (__m512, __m512) {
    let effv = match K {
        0 => _mm512_permute_ps::<0x00>(ev4),
        1 => _mm512_permute_ps::<0x55>(ev4),
        2 => _mm512_permute_ps::<0xAA>(ev4),
        _ => _mm512_permute_ps::<0xFF>(ev4),
    };
    let effh = _mm512_mul_ps(effv, halfv);
    (effv, effh)
}

#[cfg_attr(
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    )),
    target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c"),
    inline
)]
#[cfg_attr(
    all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    ),
    inline(always)
)]
unsafe fn unpack_r4_row_planes_dyn<const CODE: u8>(
    quad: *const u8,
    k: usize,
    rc: &R4Consts,
) -> [__m512i; 4] {
    match CODE {
        CODE_S2K => {
            let w = _mm512_loadu_si512(quad.add(24 + k * 64) as *const __m512i);
            [
                _mm512_and_si512(w, rc.m3),
                _mm512_and_si512(_mm512_srli_epi16::<2>(w), rc.m3),
                _mm512_and_si512(_mm512_srli_epi16::<4>(w), rc.m3),
                _mm512_and_si512(_mm512_srli_epi16::<6>(w), rc.m3),
            ]
        }
        CODE_S3K => {
            let w = _mm512_loadu_si512(quad.add(24 + k * 64) as *const __m512i);
            let mp = quad.add(280 + k * 32) as *const u64;
            let m0 = core::ptr::read_unaligned(mp);
            let m1 = core::ptr::read_unaligned(mp.add(1));
            let m2 = core::ptr::read_unaligned(mp.add(2));
            let m3k = core::ptr::read_unaligned(mp.add(3));
            let p0 = _mm512_and_si512(w, rc.m3);
            let p1 = _mm512_and_si512(_mm512_srli_epi16::<2>(w), rc.m3);
            let p2 = _mm512_and_si512(_mm512_srli_epi16::<4>(w), rc.m3);
            let p3 = _mm512_and_si512(_mm512_srli_epi16::<6>(w), rc.m3);
            [
                _mm512_mask_add_epi8(p0, m0, p0, rc.hi4),
                _mm512_mask_add_epi8(p1, m1, p1, rc.hi4),
                _mm512_mask_add_epi8(p2, m2, p2, rc.hi4),
                _mm512_mask_add_epi8(p3, m3k, p3, rc.hi4),
            ]
        }
        CODE_S4K => {
            let v01 = _mm512_loadu_si512(quad.add(24 + k * 128) as *const __m512i);
            let v23 = _mm512_loadu_si512(quad.add(24 + k * 128 + 64) as *const __m512i);
            [
                _mm512_and_si512(v01, rc.m15),
                _mm512_and_si512(_mm512_srli_epi16::<4>(v01), rc.m15),
                _mm512_and_si512(v23, rc.m15),
                _mm512_and_si512(_mm512_srli_epi16::<4>(v23), rc.m15),
            ]
        }
        CODE_S5K => {
            let v01 = _mm512_loadu_si512(quad.add(24 + k * 128) as *const __m512i);
            let v23 = _mm512_loadu_si512(quad.add(24 + k * 128 + 64) as *const __m512i);
            let mp = quad.add(536 + k * 32) as *const u64;
            let m0 = core::ptr::read_unaligned(mp);
            let m1 = core::ptr::read_unaligned(mp.add(1));
            let m2 = core::ptr::read_unaligned(mp.add(2));
            let m3k = core::ptr::read_unaligned(mp.add(3));
            let p0 = _mm512_and_si512(v01, rc.m15);
            let p1 = _mm512_and_si512(_mm512_srli_epi16::<4>(v01), rc.m15);
            let p2 = _mm512_and_si512(v23, rc.m15);
            let p3 = _mm512_and_si512(_mm512_srli_epi16::<4>(v23), rc.m15);
            [
                _mm512_mask_add_epi8(p0, m0, p0, rc.hi16),
                _mm512_mask_add_epi8(p1, m1, p1, rc.hi16),
                _mm512_mask_add_epi8(p2, m2, p2, rc.hi16),
                _mm512_mask_add_epi8(p3, m3k, p3, rc.hi16),
            ]
        }
        CODE_S6K => {
            let v01 = _mm512_loadu_si512(quad.add(24 + k * 128) as *const __m512i);
            let v23 = _mm512_loadu_si512(quad.add(24 + k * 128 + 64) as *const __m512i);
            let w6 = _mm512_loadu_si512(quad.add(536 + k * 64) as *const __m512i);
            let p0 = _mm512_and_si512(v01, rc.m15);
            let p1 = _mm512_and_si512(_mm512_srli_epi16::<4>(v01), rc.m15);
            let p2 = _mm512_and_si512(v23, rc.m15);
            let p3 = _mm512_and_si512(_mm512_srli_epi16::<4>(v23), rc.m15);
            [
                _mm512_ternarylogic_epi32::<0xF8>(p0, _mm512_slli_epi16::<4>(w6), rc.m30),
                _mm512_ternarylogic_epi32::<0xF8>(p1, _mm512_slli_epi16::<2>(w6), rc.m30),
                _mm512_ternarylogic_epi32::<0xF8>(p2, w6, rc.m30),
                _mm512_ternarylogic_epi32::<0xF8>(p3, _mm512_srli_epi16::<2>(w6), rc.m30),
            ]
        }
        _ => [
            _mm512_loadu_si512(quad.add(24 + k * 64) as *const __m512i),
            _mm512_loadu_si512(quad.add(24 + (4 + k) * 64) as *const __m512i),
            _mm512_loadu_si512(quad.add(24 + (8 + k) * 64) as *const __m512i),
            _mm512_loadu_si512(quad.add(24 + (12 + k) * 64) as *const __m512i),
        ],
    }
}

#[cfg_attr(
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    )),
    target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c"),
    inline
)]
#[cfg_attr(
    all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    ),
    inline(always)
)]
unsafe fn unpack_r4_row_planes<const CODE: u8, const K: usize>(
    quad: *const u8,
    rc: &R4Consts,
) -> [__m512i; 4] {
    unpack_r4_row_planes_dyn::<CODE>(quad, K, rc)
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
#[inline]
unsafe fn pack_qh_mask_avx512(p_hi: *const u8, dst_masks: *mut u8, c: &UnpackConsts) {
    let h256 = _mm256_loadu_si256(p_hi as *const __m256i);
    let h512 = _mm512_permutexvar_epi64(c.qidx_dup, _mm512_castsi256_si512(h256));
    let dup = _mm512_shuffle_epi8(h512, c.dup_half);
    let m0 = _mm512_test_epi8_mask(dup, _mm512_set1_epi16(0x1001u16 as i16));
    let m1 = _mm512_test_epi8_mask(dup, _mm512_set1_epi16(0x2002u16 as i16));
    let m2 = _mm512_test_epi8_mask(dup, _mm512_set1_epi16(0x4004u16 as i16));
    let m3 = _mm512_test_epi8_mask(dup, _mm512_set1_epi16(0x8008u16 as i16));
    let mp = dst_masks as *mut u64;
    core::ptr::write_unaligned(mp, m0);
    core::ptr::write_unaligned(mp.add(1), m1);
    core::ptr::write_unaligned(mp.add(2), m2);
    core::ptr::write_unaligned(mp.add(3), m3);
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
unsafe fn repack_tile8_row_to_r4_c<const CODE: u8>(
    n_sb: usize,
    src_tile: *const u8,
    dst_tile: *mut u8,
) {
    let sb = sk_sb_bytes_c(CODE);
    let row_b = n_sb * sb;
    let quad_b = 4 * sb;
    let sb8_b = 8 * sb;
    let c = load_unpack_consts::<CODE>();
    let lane128 = _mm_loadu_si128(TR_LANE_128.as_ptr() as *const __m128i);

    for s in 0..n_sb {
        let s_off = s * sb;
        let dst_sb = dst_tile.add(s * sb8_b);
        for q in 0..2usize {
            let quad = dst_sb.add(q * quad_b);
            let r_base = q * 4;
            let rs = [
                src_tile.add(r_base * row_b + s_off),
                src_tile.add((r_base + 1) * row_b + s_off),
                src_tile.add((r_base + 2) * row_b + s_off),
                src_tile.add((r_base + 3) * row_b + s_off),
            ];
            for (k, &rp) in rs.iter().enumerate() {
                let d = core::ptr::read_unaligned(rp as *const u16);
                core::ptr::write_unaligned((quad as *mut u16).add(k), d);
            }
            let u0 = core::ptr::read_unaligned(rs[0].add(2) as *const i32);
            let u1 = core::ptr::read_unaligned(rs[1].add(2) as *const i32);
            let u2 = core::ptr::read_unaligned(rs[2].add(2) as *const i32);
            let u3 = core::ptr::read_unaligned(rs[3].add(2) as *const i32);
            let u_tr = _mm_shuffle_epi8(_mm_set_epi32(u3, u2, u1, u0), lane128);
            _mm_storeu_si128(quad.add(8) as *mut __m128i, u_tr);

            match CODE {
                CODE_S2K => {
                    for (k, &rp) in rs.iter().enumerate() {
                        let w = _mm512_loadu_si512(rp.add(6) as *const __m512i);
                        _mm512_storeu_si512(quad.add(24 + k * 64) as *mut __m512i, w);
                    }
                }
                CODE_S3K => {
                    for (k, &rp) in rs.iter().enumerate() {
                        let w = _mm512_loadu_si512(rp.add(6) as *const __m512i);
                        _mm512_storeu_si512(quad.add(24 + k * 64) as *mut __m512i, w);
                        pack_qh_mask_avx512(rp.add(70), quad.add(280 + k * 32), &c);
                    }
                }
                CODE_S4K | CODE_S5K | CODE_S6K => {
                    for (k, &rp) in rs.iter().enumerate() {
                        let pl = rp.add(6);
                        let n0 = _mm512_shuffle_epi8(
                            _mm512_loadu_si512(pl as *const __m512i),
                            c.deint,
                        );
                        let n1 = _mm512_shuffle_epi8(
                            _mm512_loadu_si512(pl.add(64) as *const __m512i),
                            c.deint,
                        );
                        let v01 = _mm512_permutex2var_epi64(n0, c.qidx_even, n1);
                        let v23 = _mm512_permutex2var_epi64(n0, c.qidx_odd, n1);
                        _mm512_storeu_si512(quad.add(24 + k * 128) as *mut __m512i, v01);
                        _mm512_storeu_si512(quad.add(24 + k * 128 + 64) as *mut __m512i, v23);
                        if CODE == CODE_S5K {
                            pack_qh_mask_avx512(pl.add(128), quad.add(536 + k * 32), &c);
                        } else if CODE == CODE_S6K {
                            let w6 = _mm512_loadu_si512(pl.add(128) as *const __m512i);
                            _mm512_storeu_si512(quad.add(536 + k * 64) as *mut __m512i, w6);
                        }
                    }
                }
                _ => {
                    for (k, &rp) in rs.iter().enumerate() {
                        let pl = rp.add(6);
                        let q0 = transpose4x16_c(
                            _mm512_loadu_si512(pl as *const __m512i),
                            c.tr_lane,
                            c.tr_perm,
                        );
                        let q1 = transpose4x16_c(
                            _mm512_loadu_si512(pl.add(64) as *const __m512i),
                            c.tr_lane,
                            c.tr_perm,
                        );
                        let q2 = transpose4x16_c(
                            _mm512_loadu_si512(pl.add(128) as *const __m512i),
                            c.tr_lane,
                            c.tr_perm,
                        );
                        let q3 = transpose4x16_c(
                            _mm512_loadu_si512(pl.add(192) as *const __m512i),
                            c.tr_lane,
                            c.tr_perm,
                        );
                        let t0 = _mm512_shuffle_i32x4::<0x44>(q0, q1);
                        let t1 = _mm512_shuffle_i32x4::<0xEE>(q0, q1);
                        let t2 = _mm512_shuffle_i32x4::<0x44>(q2, q3);
                        let t3 = _mm512_shuffle_i32x4::<0xEE>(q2, q3);
                        let p0 = _mm512_xor_si512(_mm512_shuffle_i32x4::<0x88>(t0, t2), c.x80);
                        let p1 = _mm512_xor_si512(_mm512_shuffle_i32x4::<0xDD>(t0, t2), c.x80);
                        let p2 = _mm512_xor_si512(_mm512_shuffle_i32x4::<0x88>(t1, t3), c.x80);
                        let p3 = _mm512_xor_si512(_mm512_shuffle_i32x4::<0xDD>(t1, t3), c.x80);
                        _mm512_storeu_si512(quad.add(24 + k * 64) as *mut __m512i, p0);
                        _mm512_storeu_si512(quad.add(24 + (4 + k) * 64) as *mut __m512i, p1);
                        _mm512_storeu_si512(quad.add(24 + (8 + k) * 64) as *mut __m512i, p2);
                        _mm512_storeu_si512(quad.add(24 + (12 + k) * 64) as *mut __m512i, p3);
                    }
                }
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
pub unsafe fn repack_tile8_row_to_r4_avx512(
    code: SkCode,
    n_sb: usize,
    src_tile: *const u8,
    dst_tile: *mut u8,
) {
    match code {
        SkCode::S2K => repack_tile8_row_to_r4_c::<CODE_S2K>(n_sb, src_tile, dst_tile),
        SkCode::S3K => repack_tile8_row_to_r4_c::<CODE_S3K>(n_sb, src_tile, dst_tile),
        SkCode::S4K => repack_tile8_row_to_r4_c::<CODE_S4K>(n_sb, src_tile, dst_tile),
        SkCode::S5K => repack_tile8_row_to_r4_c::<CODE_S5K>(n_sb, src_tile, dst_tile),
        SkCode::S6K => repack_tile8_row_to_r4_c::<CODE_S6K>(n_sb, src_tile, dst_tile),
        SkCode::S8K => repack_tile8_row_to_r4_c::<CODE_S8K>(n_sb, src_tile, dst_tile),
        SkCode::S1_25 | SkCode::S1_5 => unreachable!(),
    }
}

#[cfg_attr(
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    )),
    target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c"),
    inline
)]
#[cfg_attr(
    all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    ),
    inline(always)
)]
#[allow(clippy::too_many_arguments)]
unsafe fn row_dot_8r_m1_r4<const CODE: u8, const HI: bool, const DO_PF: bool>(
    n_sb: usize,
    tile: *const u8,
    a: ActPtrs,
    out: *mut f32,
    rc: &R4Consts,
    pf_tile: *const u8,
    inner_pf: bool,
) {
    let sb = sk_sb_bytes_c(CODE);
    let quad_b = 4 * sb;
    let sb8_b = 8 * sb;
    let mut f0 = _mm512_setzero_ps();
    let mut f1 = _mm512_setzero_ps();
    let mut f2 = _mm512_setzero_ps();
    let mut f3 = _mm512_setzero_ps();
    let mut f4 = _mm512_setzero_ps();
    let mut f5 = _mm512_setzero_ps();
    let mut f6 = _mm512_setzero_ps();
    let mut f7 = _mm512_setzero_ps();
    let mut base = a.base;

    for s in 0..n_sb {
        let x0 = _mm512_load_si512(base.add(ACT_SB_XJ_OFF) as *const __m512i);
        let x1 = _mm512_load_si512(base.add(ACT_SB_XJ_OFF + 64) as *const __m512i);
        let x2 = _mm512_load_si512(base.add(ACT_SB_XJ_OFF + 128) as *const __m512i);
        let x3 = _mm512_load_si512(base.add(ACT_SB_XJ_OFF + 192) as *const __m512i);
        let xd_ptr = base.add(ACT_SB_XD_OFF) as *const f32;
        let xs4_ptr = base.add(ACT_SB_XS4_OFF) as *const f32;
        let xdb_ptr = base.add(ACT_SB_XDB_OFF) as *const f32;
        let xjb_ptr = base.add(ACT_SB_XJB_OFF);
        let sb_ptr = tile.add(s * sb8_b);

        macro_rules! accum_quad_m1 {
            ($q_off:expr, $a0:expr, $a1:expr, $a2:expr, $a3:expr) => {{
                let quad = sb_ptr.add($q_off);
                let ev4 = decode_r4_ev4(quad, rc.inv255_512);
                macro_rules! accum_k {
                    ($k:expr, $facc:expr) => {{
                        if DO_PF {
                            prefetch_sb_exact::<CODE, true>(
                                pf_tile.add(s * sb8_b + $q_off + $k * sb),
                            );
                        } else if inner_pf && s + 1 < n_sb {
                            prefetch_sb_exact::<CODE, true>(
                                tile.add((s + 1) * sb8_b + $q_off + $k * sb),
                            );
                        }
                        let (effv, effh) = extract_r4_row_scale::<$k>(ev4, rc.halfv);
                        let p = unpack_r4_row_planes::<CODE, $k>(quad, rc);
                        let acc = dpbusd4_tree_reg(p, x0, x1, x2, x3);
                        $facc = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(acc),
                            _mm512_mul_ps(effv, _mm512_load_ps(xd_ptr)),
                            $facc,
                        );
                        if HI {
                            let accb = dpbusd4_tree_ptr(p, xjb_ptr);
                            $facc = _mm512_fmadd_ps(
                                _mm512_cvtepi32_ps(accb),
                                _mm512_mul_ps(effv, _mm512_load_ps(xdb_ptr)),
                                $facc,
                            );
                        }
                        $facc = _mm512_fnmadd_ps(effh, _mm512_load_ps(xs4_ptr), $facc);
                    }};
                }
                accum_k!(0, $a0);
                accum_k!(1, $a1);
                accum_k!(2, $a2);
                accum_k!(3, $a3);
            }};
        }

        accum_quad_m1!(0, f0, f1, f2, f3);
        accum_quad_m1!(quad_b, f4, f5, f6, f7);
        base = base.add(a.sb_stride);
    }

    _mm_storeu_ps(out, hsum4_ps(f0, f1, f2, f3));
    _mm_storeu_ps(out.add(4), hsum4_ps(f4, f5, f6, f7));
}

#[cfg_attr(
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    )),
    target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c"),
    inline
)]
#[cfg_attr(
    all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    ),
    inline(always)
)]
#[allow(clippy::too_many_arguments)]
unsafe fn row_dot_8r_m_r4<const CODE: u8, const M: usize, const HI: bool, const DO_PF: bool>(
    n_sb: usize,
    tile: *const u8,
    xs: &[ActPtrs; M],
    out: *mut f32,
    out_stride: usize,
    rc: &R4Consts,
    pf_tile: *const u8,
    inner_pf: bool,
) {
    let sb = sk_sb_bytes_c(CODE);
    let quad_b = 4 * sb;
    let sb8_b = 8 * sb;
    let stride = xs[0].sb_stride;
    let mut facc = [[_mm512_setzero_ps(); M]; 8];
    let mut s_off = 0usize;

    for s in 0..n_sb {
        let sb_ptr = tile.add(s * sb8_b);

        macro_rules! accum_pair {
            ($quad:expr, $ev4:expr, $q_off:expr, $r_base:expr, $k0:expr, $k1:expr) => {{
                if DO_PF {
                    prefetch_sb_exact::<CODE, true>(pf_tile.add(s * sb8_b + $q_off + $k0 * sb));
                    prefetch_sb_exact::<CODE, true>(pf_tile.add(s * sb8_b + $q_off + $k1 * sb));
                } else if inner_pf && s + 1 < n_sb {
                    prefetch_sb_exact::<CODE, true>(tile.add((s + 1) * sb8_b + $q_off + $k0 * sb));
                    prefetch_sb_exact::<CODE, true>(tile.add((s + 1) * sb8_b + $q_off + $k1 * sb));
                }
                let (effv0, effh0) = extract_r4_row_scale::<$k0>($ev4, rc.halfv);
                let (effv1, effh1) = extract_r4_row_scale::<$k1>($ev4, rc.halfv);
                let p0 = unpack_r4_row_planes::<CODE, $k0>($quad, rc);
                let p1 = unpack_r4_row_planes::<CODE, $k1>($quad, rc);
                let f0_ptr = facc[$r_base + $k0].as_mut_ptr();
                let f1_ptr = facc[$r_base + $k1].as_mut_ptr();

                for t in 0..M {
                    let base = xs[t].base.add(s_off);
                    let x0 = _mm512_load_si512(base.add(ACT_SB_XJ_OFF) as *const __m512i);
                    let x1 = _mm512_load_si512(base.add(ACT_SB_XJ_OFF + 64) as *const __m512i);
                    let x2 = _mm512_load_si512(base.add(ACT_SB_XJ_OFF + 128) as *const __m512i);
                    let x3 = _mm512_load_si512(base.add(ACT_SB_XJ_OFF + 192) as *const __m512i);
                    let acc0 = dpbusd4_tree_reg(p0, x0, x1, x2, x3);
                    let acc1 = dpbusd4_tree_reg(p1, x0, x1, x2, x3);
                    let xd = _mm512_load_ps(base.add(ACT_SB_XD_OFF) as *const f32);
                    let mut v0 = _mm512_fmadd_ps(
                        _mm512_cvtepi32_ps(acc0),
                        _mm512_mul_ps(effv0, xd),
                        *f0_ptr.add(t),
                    );
                    let mut v1 = _mm512_fmadd_ps(
                        _mm512_cvtepi32_ps(acc1),
                        _mm512_mul_ps(effv1, xd),
                        *f1_ptr.add(t),
                    );
                    if HI {
                        let xb0 = _mm512_load_si512(base.add(ACT_SB_XJB_OFF) as *const __m512i);
                        let xb1 =
                            _mm512_load_si512(base.add(ACT_SB_XJB_OFF + 64) as *const __m512i);
                        let xb2 =
                            _mm512_load_si512(base.add(ACT_SB_XJB_OFF + 128) as *const __m512i);
                        let xb3 =
                            _mm512_load_si512(base.add(ACT_SB_XJB_OFF + 192) as *const __m512i);
                        let accb0 = dpbusd4_tree_reg(p0, xb0, xb1, xb2, xb3);
                        let accb1 = dpbusd4_tree_reg(p1, xb0, xb1, xb2, xb3);
                        let xdb = _mm512_load_ps(base.add(ACT_SB_XDB_OFF) as *const f32);
                        v0 = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(accb0),
                            _mm512_mul_ps(effv0, xdb),
                            v0,
                        );
                        v1 = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(accb1),
                            _mm512_mul_ps(effv1, xdb),
                            v1,
                        );
                    }
                    let xs4 = _mm512_load_ps(base.add(ACT_SB_XS4_OFF) as *const f32);
                    *f0_ptr.add(t) = _mm512_fnmadd_ps(effh0, xs4, v0);
                    *f1_ptr.add(t) = _mm512_fnmadd_ps(effh1, xs4, v1);
                }
            }};
        }

        let q0 = sb_ptr;
        let ev4_0 = decode_r4_ev4(q0, rc.inv255_512);
        accum_pair!(q0, ev4_0, 0, 0, 0, 1);
        accum_pair!(q0, ev4_0, 0, 0, 2, 3);

        let q1 = sb_ptr.add(quad_b);
        let ev4_1 = decode_r4_ev4(q1, rc.inv255_512);
        accum_pair!(q1, ev4_1, quad_b, 4, 0, 1);
        accum_pair!(q1, ev4_1, quad_b, 4, 2, 3);

        s_off += stride;
    }

    for t in 0..M {
        let op = out.add(t * out_stride);
        _mm_storeu_ps(op, hsum4_ps(facc[0][t], facc[1][t], facc[2][t], facc[3][t]));
        _mm_storeu_ps(
            op.add(4),
            hsum4_ps(facc[4][t], facc[5][t], facc[6][t], facc[7][t]),
        );
    }
}

#[cfg_attr(
    not(all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    )),
    target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c"),
    inline
)]
#[cfg_attr(
    all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "f16c"
    ),
    inline(always)
)]
#[allow(clippy::too_many_arguments)]
unsafe fn row_dot_2r_m34_r4<
    const CODE: u8,
    const M: usize,
    const HI: bool,
    const DO_PF: bool,
    const K0: usize,
    const K1: usize,
>(
    n_sb: usize,
    quad0: *const u8,
    xs: &[ActPtrs; M],
    out: *mut f32,
    out_stride: usize,
    rc: &R4Consts,
    pf_quad0: *const u8,
    inner_pf: bool,
) {
    let sb = sk_sb_bytes_c(CODE);
    let sb8_b = 8 * sb;
    let stride = xs[0].sb_stride;
    let mut facc0 = [_mm512_setzero_ps(); M];
    let mut facc1 = [_mm512_setzero_ps(); M];
    let mut s_off = 0usize;

    for s in 0..n_sb {
        if DO_PF {
            prefetch_sb_exact::<CODE, true>(pf_quad0.add(s * sb8_b + K0 * sb));
            prefetch_sb_exact::<CODE, true>(pf_quad0.add(s * sb8_b + K1 * sb));
        } else if inner_pf && s + 1 < n_sb {
            prefetch_sb_exact::<CODE, true>(quad0.add((s + 1) * sb8_b + K0 * sb));
            prefetch_sb_exact::<CODE, true>(quad0.add((s + 1) * sb8_b + K1 * sb));
        }
        let quad = quad0.add(s * sb8_b);
        let ev4 = decode_r4_ev4(quad, rc.inv255_512);
        let (effv0, effh0) = extract_r4_row_scale::<K0>(ev4, rc.halfv);
        let (effv1, effh1) = extract_r4_row_scale::<K1>(ev4, rc.halfv);
        let p0 = unpack_r4_row_planes::<CODE, K0>(quad, rc);
        let p1 = unpack_r4_row_planes::<CODE, K1>(quad, rc);

        for t in 0..M {
            let base = xs[t].base.add(s_off);
            let x0 = _mm512_load_si512(base.add(ACT_SB_XJ_OFF) as *const __m512i);
            let x1 = _mm512_load_si512(base.add(ACT_SB_XJ_OFF + 64) as *const __m512i);
            let x2 = _mm512_load_si512(base.add(ACT_SB_XJ_OFF + 128) as *const __m512i);
            let x3 = _mm512_load_si512(base.add(ACT_SB_XJ_OFF + 192) as *const __m512i);
            let acc0 = dpbusd4_tree_reg(p0, x0, x1, x2, x3);
            let acc1 = dpbusd4_tree_reg(p1, x0, x1, x2, x3);
            let xd = _mm512_load_ps(base.add(ACT_SB_XD_OFF) as *const f32);
            facc0[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc0), _mm512_mul_ps(effv0, xd), facc0[t]);
            facc1[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc1), _mm512_mul_ps(effv1, xd), facc1[t]);
            if HI {
                let xb0 = _mm512_load_si512(base.add(ACT_SB_XJB_OFF) as *const __m512i);
                let xb1 = _mm512_load_si512(base.add(ACT_SB_XJB_OFF + 64) as *const __m512i);
                let xb2 = _mm512_load_si512(base.add(ACT_SB_XJB_OFF + 128) as *const __m512i);
                let xb3 = _mm512_load_si512(base.add(ACT_SB_XJB_OFF + 192) as *const __m512i);
                let accb0 = dpbusd4_tree_reg(p0, xb0, xb1, xb2, xb3);
                let accb1 = dpbusd4_tree_reg(p1, xb0, xb1, xb2, xb3);
                let xdb = _mm512_load_ps(base.add(ACT_SB_XDB_OFF) as *const f32);
                facc0[t] =
                    _mm512_fmadd_ps(_mm512_cvtepi32_ps(accb0), _mm512_mul_ps(effv0, xdb), facc0[t]);
                facc1[t] =
                    _mm512_fmadd_ps(_mm512_cvtepi32_ps(accb1), _mm512_mul_ps(effv1, xdb), facc1[t]);
            }
            let xs4 = _mm512_load_ps(base.add(ACT_SB_XS4_OFF) as *const f32);
            facc0[t] = _mm512_fnmadd_ps(effh0, xs4, facc0[t]);
            facc1[t] = _mm512_fnmadd_ps(effh1, xs4, facc1[t]);
        }
        s_off += stride;
    }

    let mut t = 0usize;
    while t + 1 < M {
        let v = hsum4_ps(facc0[t], facc1[t], facc0[t + 1], facc1[t + 1]);
        let mut tmp = [0.0f32; 4];
        _mm_storeu_ps(tmp.as_mut_ptr(), v);
        *out.add(t * out_stride) = tmp[0];
        *out.add(t * out_stride + 1) = tmp[1];
        *out.add((t + 1) * out_stride) = tmp[2];
        *out.add((t + 1) * out_stride + 1) = tmp[3];
        t += 2;
    }
    if t < M {
        let v = hsum4_ps(facc0[t], facc1[t], facc0[t], facc1[t]);
        let mut tmp = [0.0f32; 4];
        _mm_storeu_ps(tmp.as_mut_ptr(), v);
        *out.add(t * out_stride) = tmp[0];
        *out.add(t * out_stride + 1) = tmp[1];
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
#[inline(never)]
unsafe fn rows_m_r4<const CODE: u8, const M: usize, const HI: bool>(
    n_sb: usize,
    w: *const u8,
    nrows: usize,
    out_stride: usize,
    xs: &[ActPtrs; M],
    out: *mut f32,
    pf_rows: usize,
) {
    let sb = sk_sb_bytes_c(CODE);
    let quad_b = 4 * sb;
    let sb8_b = 8 * sb;
    let tile_b = n_sb * sb8_b;
    let n_tiles = nrows / 8;
    let rc = load_r4_consts::<CODE>();
    let pf_tiles = if pf_rows > 0 {
        pf_rows.div_ceil(8).max(1)
    } else {
        0
    };

    if n_tiles > 0 {
        for k in 0..4 {
            prefetch_sb_exact::<CODE, true>(w.add(k * sb));
        }
        if n_sb > 1 {
            for k in 0..4 {
                prefetch_sb_exact::<CODE, false>(w.add(sb8_b + k * sb));
            }
        }
        if n_tiles > 1 {
            for k in 0..4 {
                prefetch_sb_exact::<CODE, false>(w.add(tile_b + k * sb));
            }
        }
    }

    let pf_end = if pf_tiles > 0 {
        n_tiles.saturating_sub(pf_tiles)
    } else {
        0
    };

    if M == 1 {
        for t8 in 0..pf_end {
            let tile = w.add(t8 * tile_b);
            let pf_tile = w.add((t8 + pf_tiles) * tile_b);
            row_dot_8r_m1_r4::<CODE, HI, true>(
                n_sb,
                tile,
                xs[0],
                out.add(t8 * 8),
                &rc,
                pf_tile,
                false,
            );
        }
        for t8 in pf_end..n_tiles {
            let tile = w.add(t8 * tile_b);
            row_dot_8r_m1_r4::<CODE, HI, false>(
                n_sb,
                tile,
                xs[0],
                out.add(t8 * 8),
                &rc,
                core::ptr::null(),
                true,
            );
        }
    } else if (M == 3 || M == 4) && CODE != CODE_S8K {
        for t8 in 0..pf_end {
            let tile = w.add(t8 * tile_b);
            let pf_tile = w.add((t8 + pf_tiles) * tile_b);
            let r = t8 * 8;
            for q in 0..2usize {
                let qp = tile.add(q * quad_b);
                let pqp = pf_tile.add(q * quad_b);
                row_dot_2r_m34_r4::<CODE, M, HI, true, 0, 1>(
                    n_sb,
                    qp,
                    xs,
                    out.add(r + q * 4),
                    out_stride,
                    &rc,
                    pqp,
                    false,
                );
                row_dot_2r_m34_r4::<CODE, M, HI, true, 2, 3>(
                    n_sb,
                    qp,
                    xs,
                    out.add(r + q * 4 + 2),
                    out_stride,
                    &rc,
                    pqp,
                    false,
                );
            }
        }
        for t8 in pf_end..n_tiles {
            let tile = w.add(t8 * tile_b);
            let r = t8 * 8;
            for q in 0..2usize {
                let qp = tile.add(q * quad_b);
                row_dot_2r_m34_r4::<CODE, M, HI, false, 0, 1>(
                    n_sb,
                    qp,
                    xs,
                    out.add(r + q * 4),
                    out_stride,
                    &rc,
                    core::ptr::null(),
                    true,
                );
                row_dot_2r_m34_r4::<CODE, M, HI, false, 2, 3>(
                    n_sb,
                    qp,
                    xs,
                    out.add(r + q * 4 + 2),
                    out_stride,
                    &rc,
                    core::ptr::null(),
                    true,
                );
            }
        }
    } else {
        for t8 in 0..pf_end {
            let tile = w.add(t8 * tile_b);
            let pf_tile = w.add((t8 + pf_tiles) * tile_b);
            row_dot_8r_m_r4::<CODE, M, HI, true>(
                n_sb,
                tile,
                xs,
                out.add(t8 * 8),
                out_stride,
                &rc,
                pf_tile,
                false,
            );
        }
        for t8 in pf_end..n_tiles {
            let tile = w.add(t8 * tile_b);
            row_dot_8r_m_r4::<CODE, M, HI, false>(
                n_sb,
                tile,
                xs,
                out.add(t8 * 8),
                out_stride,
                &rc,
                core::ptr::null(),
                true,
            );
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn rows_gemm_ptrs_raw_r4_avx512(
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
    if !code.supports_r4() {
        rows_gemm_ptrs_raw_avx512(code, n_sb, w, nrows, out_stride, xs, out, hi, pf_rows);
        return;
    }
    assert_eq!(nrows % 8, 0);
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
                rows_m_r4::<$code, $n, $hi>(n_sb, w.as_ptr(), nrows, out_stride, &arr, op, pf_rows);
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
            SkCode::S2K => disp_code!(CODE_S2K),
            SkCode::S3K => disp_code!(CODE_S3K),
            SkCode::S4K => disp_code!(CODE_S4K),
            SkCode::S5K => disp_code!(CODE_S5K),
            SkCode::S6K => disp_code!(CODE_S6K),
            SkCode::S8K => disp_code!(CODE_S8K),
            SkCode::S1_25 | SkCode::S1_5 => unreachable!(),
        }
        g0 += mg;
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
pub unsafe fn rows_gemm_r4_avx512(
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
        let mut ptrs = [ActPtrs::null(); 32];
        for i in 0..mg {
            ptrs[i] = (*xs[g0 + i]).as_ptrs();
        }
        rows_gemm_ptrs_raw_r4_avx512(
            code,
            HY4_NSB,
            w,
            nrows,
            nrows,
            &ptrs[..mg],
            out.as_mut_ptr().add(g0 * nrows),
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
#[inline]
unsafe fn rcp14_nr1_ps(a: __m512, one: __m512) -> __m512 {
    let y0 = _mm512_rcp14_ps(a);
    let r = _mm512_fnmadd_ps(a, y0, one);
    _mm512_fmadd_ps(r, y0, y0)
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
    let exp_hi = _mm512_set1_ps(87.0);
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

        let si = _mm512_mul_ps(gv, rcp14_nr1_ps(_mm512_add_ps(one, exp_neg_g), one));
        let sc = _mm512_min_ps(si, lim_hi);
        let uc = _mm512_min_ps(lim_hi, _mm512_max_ps(lim_lo, uv));
        let res = _mm512_div_ps(_mm512_mul_ps(sc, uc), sqv);
        _mm512_storeu_ps(out.as_mut_ptr().add(off), res);
    }
}
