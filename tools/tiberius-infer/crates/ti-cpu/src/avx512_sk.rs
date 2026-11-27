//! Cascade Lake-SP `AVX-512 F + DQ + BW + VL + VNNI` (`vpdpbusd`) `S_K` MoE kernels.
//!
//! Hardware constraint on `tiberius` (Intel Xeon Gold 6246):
//! - Supported: `avx512f`, `avx512dq`, `avx512bw`, `avx512vl`, `avx512vnni`.
//! - **NOT supported**: `avx512vbmi` (`vpermb`, `vpermi2b`, `vpmultishiftqb`).
//!
//! Every function here uses `#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni")]`
//! and replaces all VBMI instructions (`vpermb`/`vpermi2b`/`vpmultishiftqb`) with AVX-512 BW/F
//! equivalents (`vpshufb`, `vpermd`, `vpermq`, `vpermi2q`, `vptestmb`, `vpbroadcastb`, `vpblendmb`).

use core::arch::x86_64::*;

use crate::q8_act::{ActPtrs, ActRow, BlockQ8_1G64, HY4_NSB};
use crate::sk_formats::{fp16_to_fp32, SkCode, S125_CODEBOOK, TRIT5_TABLE};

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

/// Transpose 64 bytes `src[4*k + j]` into 4 × 16-byte planes using ONLY AVX-512 BW+F (zero VBMI).
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn transpose4x16_no_vbmi(v: __m512i) -> __m512i {
    let lane_mask = _mm512_loadu_si512(TR_LANE_MASK.as_ptr() as *const __m512i);
    let perm_d = _mm512_loadu_si512(TR_DWORD_PERM.as_ptr() as *const __m512i);
    let t = _mm512_shuffle_epi8(v, lane_mask);
    _mm512_permutexvar_epi32(perm_d, t)
}

/// Store one `BlockQ8_1G64` into `ActRow` using zero-VBMI AVX-512 BW+F.
///
/// # Safety
/// Caller must ensure `avx512f,avx512dq,avx512bw,avx512vl,avx512vnni` and `b < 24`.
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

/// Store two-term `BlockQ8_1G64` (`blk` + residual `blk2`) into `ActRow` using zero-VBMI AVX-512 BW+F.
///
/// # Safety
/// Caller must ensure `avx512f,avx512dq,avx512bw,avx512vl,avx512vnni` and `b < 24`.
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

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn unpack_high_bit_planes(p_hi: *const u8, hi_val: i8, planes: &mut [__m512i; 4]) {
    let qidx = _mm512_loadu_si512(QIDX_DUP.as_ptr() as *const __m512i);
    let h256 = _mm256_loadu_si256(p_hi as *const __m256i);
    let h512 = _mm512_permutexvar_epi64(qidx, _mm512_castsi256_si512(h256));
    let dup = _mm512_shuffle_epi8(h512, _mm512_loadu_si512(DUP_HALF_MASK.as_ptr() as *const __m512i));
    for (j, p) in planes.iter_mut().enumerate() {
        let tm = ((((0x10u16 << j) << 8) | (0x01u16 << j)) as u16) as i16;
        let m64 = _mm512_test_epi8_mask(dup, _mm512_set1_epi16(tm));
        let hi_b = _mm512_maskz_set1_epi8(m64, hi_val);
        *p = _mm512_or_si512(*p, hi_b);
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn unpack_planes_no_vbmi(code: SkCode, pl: *const u8) -> [__m512i; 4] {
    match code {
        SkCode::S1_25 => {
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
            let idx_lo = _mm512_and_si512(idx, _mm512_set1_epi8(0x0F));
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
        SkCode::S1_5 => {
            // Rare base-3 ternary fallback: unpack 256 signed trits (+128 bias for vpdpbusd u8) -> 4 planes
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
            let q0 = transpose4x16_no_vbmi(_mm512_loadu_si512(q.as_ptr() as *const __m512i));
            let q1 = transpose4x16_no_vbmi(_mm512_loadu_si512(q.as_ptr().add(64) as *const __m512i));
            let q2 = transpose4x16_no_vbmi(_mm512_loadu_si512(q.as_ptr().add(128) as *const __m512i));
            let q3 = transpose4x16_no_vbmi(_mm512_loadu_si512(q.as_ptr().add(192) as *const __m512i));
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
        SkCode::S2K | SkCode::S3K => {
            let m3 = _mm512_set1_epi8(3);
            let w = _mm512_loadu_si512(pl as *const __m512i);
            let mut planes = [
                _mm512_and_si512(w, m3),
                _mm512_and_si512(_mm512_srli_epi16::<2>(w), m3),
                _mm512_and_si512(_mm512_srli_epi16::<4>(w), m3),
                _mm512_and_si512(_mm512_srli_epi16::<6>(w), m3),
            ];
            if code == SkCode::S3K {
                unpack_high_bit_planes(pl.add(64), 4, &mut planes);
            }
            planes
        }
        SkCode::S4K | SkCode::S5K | SkCode::S6K => {
            let deint = _mm512_loadu_si512(NIB_DEINT_MASK.as_ptr() as *const __m512i);
            let n0 = _mm512_shuffle_epi8(_mm512_loadu_si512(pl as *const __m512i), deint);
            let n1 = _mm512_shuffle_epi8(_mm512_loadu_si512(pl.add(64) as *const __m512i), deint);
            let v01 = _mm512_permutex2var_epi64(
                n0,
                _mm512_loadu_si512(QIDX_EVEN.as_ptr() as *const __m512i),
                n1,
            );
            let v23 = _mm512_permutex2var_epi64(
                n0,
                _mm512_loadu_si512(QIDX_ODD.as_ptr() as *const __m512i),
                n1,
            );
            let m15 = _mm512_set1_epi8(15);
            let mut planes = [
                _mm512_and_si512(v01, m15),
                _mm512_and_si512(_mm512_srli_epi16::<4>(v01), m15),
                _mm512_and_si512(v23, m15),
                _mm512_and_si512(_mm512_srli_epi16::<4>(v23), m15),
            ];
            if code == SkCode::S5K {
                unpack_high_bit_planes(pl.add(128), 16, &mut planes);
            } else if code == SkCode::S6K {
                let w6 = _mm512_loadu_si512(pl.add(128) as *const __m512i);
                let m30 = _mm512_set1_epi8(0x30);
                planes[0] = _mm512_or_si512(planes[0], _mm512_and_si512(_mm512_slli_epi16::<4>(w6), m30));
                planes[1] = _mm512_or_si512(planes[1], _mm512_and_si512(_mm512_slli_epi16::<2>(w6), m30));
                planes[2] = _mm512_or_si512(planes[2], _mm512_and_si512(w6, m30));
                planes[3] = _mm512_or_si512(planes[3], _mm512_and_si512(_mm512_srli_epi16::<2>(w6), m30));
            }
            planes
        }
        SkCode::S8K => {
            let x80 = _mm512_set1_epi8(-128i8);
            let q0 = transpose4x16_no_vbmi(_mm512_loadu_si512(pl as *const __m512i));
            let q1 = transpose4x16_no_vbmi(_mm512_loadu_si512(pl.add(64) as *const __m512i));
            let q2 = transpose4x16_no_vbmi(_mm512_loadu_si512(pl.add(128) as *const __m512i));
            let q3 = transpose4x16_no_vbmi(_mm512_loadu_si512(pl.add(192) as *const __m512i));
            let t0 = _mm512_shuffle_i32x4::<0x44>(q0, q1);
            let t1 = _mm512_shuffle_i32x4::<0xEE>(q0, q1);
            let t2 = _mm512_shuffle_i32x4::<0x44>(q2, q3);
            let t3 = _mm512_shuffle_i32x4::<0xEE>(q2, q3);
            [
                _mm512_xor_si512(_mm512_shuffle_i32x4::<0x88>(t0, t2), x80),
                _mm512_xor_si512(_mm512_shuffle_i32x4::<0xDD>(t0, t2), x80),
                _mm512_xor_si512(_mm512_shuffle_i32x4::<0x88>(t1, t3), x80),
                _mm512_xor_si512(_mm512_shuffle_i32x4::<0xDD>(t1, t3), x80),
            ]
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn row_dot_m<const M: usize, const HI: bool>(
    code: SkCode,
    n_sb: usize,
    row: *const u8,
    xs: &[ActPtrs; M],
    out: &mut [f32; M],
) {
    let sb = code.superblock_bytes();
    let mut facc = [_mm512_setzero_ps(); M];
    let inv255 = _mm_set1_ps(255.0);
    let signed_u8_bias = matches!(code, SkCode::S8K | SkCode::S1_5);
    let halfv = _mm512_set1_ps(code.half_bias());
    let ones = _mm512_set1_epi8(1);
    let effidx = _mm512_loadu_si512(EFF_IDX.as_ptr() as *const __m512i);

    for s in 0..n_sb {
        if s + 2 < n_sb {
            let pf_blk = row.add((s + 2) * sb);
            _mm_prefetch(pf_blk as *const i8, _MM_HINT_T0);
            if sb > 64 {
                _mm_prefetch(pf_blk.add(64) as *const i8, _MM_HINT_T0);
            }
            if sb > 128 {
                _mm_prefetch(pf_blk.add(128) as *const i8, _MM_HINT_T0);
            }
            if sb > 192 {
                _mm_prefetch(pf_blk.add(192) as *const i8, _MM_HINT_T0);
            }
        }
        let blk = row.add(s * sb);
        let dh = core::ptr::read_unaligned(blk as *const u16);
        let u32v = core::ptr::read_unaligned(blk.add(2) as *const u32);
        let u_i32 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(u32v as i32));
        let mut u4 = _mm_div_ps(_mm_cvtepi32_ps(u_i32), inv255);
        u4 = _mm_mul_ps(u4, _mm_set1_ps(fp16_to_fp32(dh)));
        if code == SkCode::S1_25 {
            let fn16 = core::ptr::read_unaligned(blk.add(46) as *const u16) as i32;
            let fv = _mm_and_si128(
                _mm_srlv_epi32(_mm_set1_epi32(fn16), _mm_set_epi32(12, 8, 4, 0)),
                _mm_set1_epi32(15),
            );
            let fmul = _mm_add_ps(
                _mm_div_ps(_mm_cvtepi32_ps(fv), _mm_set1_ps(15.0)),
                _mm_set1_ps(0.5),
            );
            u4 = _mm_mul_ps(u4, fmul);
        }
        let effv = _mm512_permutexvar_ps(effidx, _mm512_castps128_ps512(u4));
        let effh = _mm512_mul_ps(effv, halfv);
        let p = unpack_planes_no_vbmi(code, blk.add(6));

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
                // Subtract 128 * sum(x) in integer domain before float conversion to avoid cancellation.
                let mut sumx = _mm512_dpbusd_epi32(_mm512_setzero_si512(), ones, x0);
                sumx = _mm512_dpbusd_epi32(sumx, ones, x1);
                sumx = _mm512_dpbusd_epi32(sumx, ones, x2);
                sumx = _mm512_dpbusd_epi32(sumx, ones, x3);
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
                    let mut sumxb = _mm512_dpbusd_epi32(_mm512_setzero_si512(), ones, xb0);
                    sumxb = _mm512_dpbusd_epi32(sumxb, ones, xb1);
                    sumxb = _mm512_dpbusd_epi32(sumxb, ones, xb2);
                    sumxb = _mm512_dpbusd_epi32(sumxb, ones, xb3);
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

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni")]
unsafe fn rows_m<const M: usize, const HI: bool>(
    code: SkCode,
    n_sb: usize,
    w: *const u8,
    nrows: usize,
    out_stride: usize,
    xs: &[ActPtrs; M],
    out: *mut f32,
    pf_rows: usize,
) {
    let rbytes = n_sb * code.superblock_bytes();
    for r in 0..nrows {
        if pf_rows > 0 && r + pf_rows < nrows {
            let pp = w.add((r + pf_rows) * rbytes);
            let mut o = 0;
            while o < rbytes {
                _mm_prefetch(pp.add(o) as *const i8, _MM_HINT_T0);
                o += 64;
            }
        }
        let mut o = [0.0f32; M];
        row_dot_m::<M, HI>(code, n_sb, w.add(r * rbytes), xs, &mut o);
        for i in 0..M {
            *out.add(i * out_stride + r) = o[i];
        }
    }
}

/// Batched `S_K` GEMM across `xs.len()` activation rows (`K = n_sb * 256`, `nrows` output rows)
/// using Cascade Lake AVX-512 BW + VL + VNNI with zero VBMI instructions.
///
/// # Safety
/// Caller must ensure `avx512f,avx512dq,avx512bw,avx512vl,avx512vnni` support,
/// `w.len() >= nrows * n_sb * code.superblock_bytes()`, and valid `out` stride.
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni")]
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
    let m = xs.len();
    debug_assert!(w.len() >= nrows * n_sb * code.superblock_bytes());
    let mut g0 = 0;
    while g0 < m {
        let mg = (m - g0).min(8);
        let op = out.as_mut_ptr().add(g0 * out_stride);
        macro_rules! disp {
            ($n:expr, $hi:expr) => {{
                let mut arr = [xs[g0]; $n];
                let mut i = 1;
                while i < $n {
                    arr[i] = xs[g0 + i];
                    i += 1;
                }
                rows_m::<$n, $hi>(code, n_sb, w.as_ptr(), nrows, out_stride, &arr, op, pf_rows);
            }};
        }
        if hi {
            match mg {
                1 => disp!(1, true),
                2 => disp!(2, true),
                3 => disp!(3, true),
                4 => disp!(4, true),
                5 => disp!(5, true),
                6 => disp!(6, true),
                7 => disp!(7, true),
                _ => disp!(8, true),
            }
        } else {
            match mg {
                1 => disp!(1, false),
                2 => disp!(2, false),
                3 => disp!(3, false),
                4 => disp!(4, false),
                5 => disp!(5, false),
                6 => disp!(6, false),
                7 => disp!(7, false),
                _ => disp!(8, false),
            }
        }
        g0 += mg;
    }
}

/// Convenience wrapper for `ActRow` (`K = 1536`, `n_sb = 6`, `out_stride = nrows`).
///
/// # Safety
/// Caller must verify Cascade Lake VNNI support and buffer bounds.
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn rows_gemm_avx512(
    code: SkCode,
    w: &[u8],
    nrows: usize,
    xs: &[*const ActRow],
    out: &mut [f32],
    hi: bool,
    pf_rows: usize,
) {
    let mut ptrs = Vec::with_capacity(xs.len());
    for &xp in xs {
        ptrs.push((*xp).as_ptrs());
    }
    rows_gemm_ptrs_avx512(code, HY4_NSB, w, nrows, nrows, &ptrs, out, hi, pf_rows);
}
