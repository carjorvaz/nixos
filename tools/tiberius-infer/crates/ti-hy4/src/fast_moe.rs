use std::cell::UnsafeCell;
use std::sync::atomic::{fence, AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use ti_cpu::{
    detect_physical_cores, dot_sk_q8_1_row_scalar, fp16_to_fp32, quantize_q8_1_g64_scalar,
    residual_blocks_q8_1, ActPtrs, ActRow, BlockQ8_1G64, Hy4ExpertArena, SkCode, HY4_D, HY4_E,
    HY4_NB, HY4_TOPK,
};

const HY4_RB: usize = 64;
const HY4_RB4: usize = HY4_RB / 4;
const HY4_NUNIT: usize = HY4_D / HY4_RB;
const HY4_NSB: usize = HY4_D / 256;
const SWIGLU_LIMIT: f32 = 10.0;
const PREFILL_FUSED_MIN_TOKENS: usize = 257;
const EARLY_QUANT_MAX_TOKENS: usize = 64;
const DEC_TOK_ACT_CAP: usize = 256;
const TOK_LOCK_BUCKETS: usize = 256;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct UnpackedSb4 {
    planes: [[[u8; 64]; 4]; 4],
    effv: [[f32; 16]; 4],
    effh: [[f32; 16]; 4],
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct UnpackedBlock4 {
    sb: [UnpackedSb4; HY4_NSB],
}

impl Default for UnpackedBlock4 {
    fn default() -> Self {
        Self {
            sb: [UnpackedSb4 {
                planes: [[[0; 64]; 4]; 4],
                effv: [[0.0; 16]; 4],
                effh: [[0.0; 16]; 4],
            }; HY4_NSB],
        }
    }
}

#[inline]
pub fn has_fast_avx512() -> bool {
    ti_cpu::has_cascadelake_vnni()
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct FastActRowLo {
    xj: [[[i8; 64]; 4]; HY4_NSB],
    xd: [[f32; 16]; HY4_NSB],
    xs4: [[f32; 16]; HY4_NSB],
}

impl Default for FastActRowLo {
    fn default() -> Self {
        Self {
            xj: [[[0; 64]; 4]; HY4_NSB],
            xd: [[0.0; 16]; HY4_NSB],
            xs4: [[0.0; 16]; HY4_NSB],
        }
    }
}

impl FastActRowLo {
    #[inline]
    fn as_ptrs(&self) -> ActPtrs {
        ActPtrs {
            xj: self.xj.as_ptr(),
            xd: self.xd.as_ptr(),
            xs4: self.xs4.as_ptr(),
            xjb: core::ptr::null(),
            xdb: core::ptr::null(),
        }
    }
}

#[inline]
fn null_act_ptrs() -> ActPtrs {
    ActPtrs {
        xj: core::ptr::null(),
        xd: core::ptr::null(),
        xs4: core::ptr::null(),
        xjb: core::ptr::null(),
        xdb: core::ptr::null(),
    }
}

#[inline]
unsafe fn store_block_scalar_hi_ptr(
    act: *mut ActRow,
    b: usize,
    b1: &BlockQ8_1G64,
    b2: Option<&BlockQ8_1G64>,
) {
    let sb = b >> 2;
    let l = b & 3;
    let xj_base = core::ptr::addr_of_mut!((*act).xj[sb]) as *mut i8;
    let xd_base = core::ptr::addr_of_mut!((*act).xd[sb]) as *mut f32;
    let xs4_base = core::ptr::addr_of_mut!((*act).xs4[sb]) as *mut f32;
    for k in 0..16 {
        for j in 0..4 {
            *xj_base.add(j * 64 + l * 16 + k) = b1.qs[4 * k + j];
        }
    }
    for o in 0..4 {
        *xd_base.add(l * 4 + o) = b1.d;
    }
    if let Some(q2) = b2 {
        let xjb_base = core::ptr::addr_of_mut!((*act).xjb[sb]) as *mut i8;
        let xdb_base = core::ptr::addr_of_mut!((*act).xdb[sb]) as *mut f32;
        for k in 0..16 {
            for j in 0..4 {
                *xjb_base.add(j * 64 + l * 16 + k) = q2.qs[4 * k + j];
            }
        }
        for o in 0..4 {
            *xdb_base.add(l * 4 + o) = q2.d;
            *xs4_base.add(l * 4 + o) = 0.25 * (b1.s + q2.s);
        }
    } else {
        for o in 0..4 {
            *xs4_base.add(l * 4 + o) = 0.25 * b1.s;
        }
    }
}

#[inline]
fn store_block_scalar_lo(act: &mut FastActRowLo, b: usize, b1: &BlockQ8_1G64) {
    let sb = b >> 2;
    let l = b & 3;
    for k in 0..16 {
        for j in 0..4 {
            act.xj[sb][j][l * 16 + k] = b1.qs[4 * k + j];
        }
    }
    for o in 0..4 {
        act.xd[sb][l * 4 + o] = b1.d;
        act.xs4[sb][l * 4 + o] = 0.25 * b1.s;
    }
}

#[inline]
fn unpack_ptrs_to_blocks(
    a: ActPtrs,
    hi: bool,
    q1: &mut [BlockQ8_1G64; HY4_NB],
    q2: &mut [BlockQ8_1G64; HY4_NB],
) {
    for b in 0..HY4_NB {
        let sb = b >> 2;
        let l = b & 3;
        let mut s1 = 0i32;
        let mut s2 = 0i32;
        // SAFETY: ActPtrs points to valid HY4_NSB-element activation arrays.
        unsafe {
            let xj_s = &*a.xj.add(sb);
            let xd_s = &*a.xd.add(sb);
            for k in 0..16 {
                for j in 0..4 {
                    let v1 = xj_s[j][l * 16 + k];
                    q1[b].qs[4 * k + j] = v1;
                    s1 += v1 as i32;
                }
            }
            q1[b].d = xd_s[l * 4];
            q1[b].s = q1[b].d * (s1 as f32);
            if hi {
                let xjb_s = &*a.xjb.add(sb);
                let xdb_s = &*a.xdb.add(sb);
                for k in 0..16 {
                    for j in 0..4 {
                        let v2 = xjb_s[j][l * 16 + k];
                        q2[b].qs[4 * k + j] = v2;
                        s2 += v2 as i32;
                    }
                }
                q2[b].d = xdb_s[l * 4];
                q2[b].s = q2[b].d * (s2 as f32);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use core::arch::x86_64::*;

    use ti_cpu::{ActPtrs, ActRow, SkCode, HY4_D, HY4_NB};

    use super::{FastActRowLo, UnpackedBlock4, HY4_NSB, SWIGLU_LIMIT};

    const CODE_S2K: u8 = 2;
    const CODE_S3K: u8 = 3;
    const CODE_S4K: u8 = 4;
    const CODE_S5K: u8 = 5;
    const CODE_S6K: u8 = 6;
    const CODE_S8K: u8 = 8;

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

    #[inline(always)]
    const fn sb_bytes_c(code: u8) -> usize {
        match code {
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
    const fn half_bias_c(code: u8) -> f32 {
        match code {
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
            halfv: _mm512_set1_ps(half_bias_c(CODE)),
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
        _mm512_permutexvar_epi32(tr_perm, _mm512_shuffle_epi8(v, tr_lane))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    #[inline]
    unsafe fn quant_store_64_vecs_hi_ptr(
        v0: __m512,
        v1: __m512,
        v2: __m512,
        v3: __m512,
        act: *mut ActRow,
        b: usize,
        hi: bool,
        tr_lane: __m512i,
        tr_perm: __m512i,
    ) {
        let abs_mask = _mm512_set1_epi32(0x7FFF_FFFF);
        let vp127 = _mm512_set1_ps(127.0f32);
        let vm127 = _mm512_set1_ps(-127.0f32);

        let a0 = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(v0), abs_mask));
        let a1 = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(v1), abs_mask));
        let a2 = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(v2), abs_mask));
        let a3 = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(v3), abs_mask));
        let amax1 =
            _mm512_reduce_max_ps(_mm512_max_ps(_mm512_max_ps(a0, a1), _mm512_max_ps(a2, a3)));
        let d1 = amax1 / 127.0f32;
        let inv1 = if d1 > 0.0 { 1.0f32 / d1 } else { 0.0 };
        let vinv1 = _mm512_set1_ps(inv1);

        let q0 = _mm512_cvtps_epi32(_mm512_min_ps(
            vp127,
            _mm512_max_ps(vm127, _mm512_mul_ps(v0, vinv1)),
        ));
        let q1 = _mm512_cvtps_epi32(_mm512_min_ps(
            vp127,
            _mm512_max_ps(vm127, _mm512_mul_ps(v1, vinv1)),
        ));
        let q2 = _mm512_cvtps_epi32(_mm512_min_ps(
            vp127,
            _mm512_max_ps(vm127, _mm512_mul_ps(v2, vinv1)),
        ));
        let q3 = _mm512_cvtps_epi32(_mm512_min_ps(
            vp127,
            _mm512_max_ps(vm127, _mm512_mul_ps(v3, vinv1)),
        ));

        let sum1 = _mm512_reduce_add_epi32(_mm512_add_epi32(
            _mm512_add_epi32(q0, q1),
            _mm512_add_epi32(q2, q3),
        ));
        let s1 = d1 * (sum1 as f32);

        let mut p1 = _mm512_castsi128_si512(_mm512_cvtepi32_epi8(q0));
        p1 = _mm512_inserti32x4::<1>(p1, _mm512_cvtepi32_epi8(q1));
        p1 = _mm512_inserti32x4::<2>(p1, _mm512_cvtepi32_epi8(q2));
        p1 = _mm512_inserti32x4::<3>(p1, _mm512_cvtepi32_epi8(q3));
        let r = transpose4x16_c(p1, tr_lane, tr_perm);

        let sb = b >> 2;
        let l = b & 3;
        let xj_base = core::ptr::addr_of_mut!((*act).xj[sb]) as *mut i8;
        let xd_base = core::ptr::addr_of_mut!((*act).xd[sb]) as *mut f32;
        let xs4_base = core::ptr::addr_of_mut!((*act).xs4[sb]) as *mut f32;
        _mm_store_si128(
            xj_base.add(l * 16) as *mut __m128i,
            _mm512_castsi512_si128(r),
        );
        _mm_store_si128(
            xj_base.add(64 + l * 16) as *mut __m128i,
            _mm512_extracti32x4_epi32::<1>(r),
        );
        _mm_store_si128(
            xj_base.add(128 + l * 16) as *mut __m128i,
            _mm512_extracti32x4_epi32::<2>(r),
        );
        _mm_store_si128(
            xj_base.add(192 + l * 16) as *mut __m128i,
            _mm512_extracti32x4_epi32::<3>(r),
        );
        _mm_store_ps(xd_base.add(l * 4), _mm_set1_ps(d1));

        if hi {
            let vd1 = _mm512_set1_ps(d1);
            let e0 = _mm512_sub_ps(v0, _mm512_mul_ps(vd1, _mm512_cvtepi32_ps(q0)));
            let e1 = _mm512_sub_ps(v1, _mm512_mul_ps(vd1, _mm512_cvtepi32_ps(q1)));
            let e2 = _mm512_sub_ps(v2, _mm512_mul_ps(vd1, _mm512_cvtepi32_ps(q2)));
            let e3 = _mm512_sub_ps(v3, _mm512_mul_ps(vd1, _mm512_cvtepi32_ps(q3)));

            let ea0 = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(e0), abs_mask));
            let ea1 = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(e1), abs_mask));
            let ea2 = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(e2), abs_mask));
            let ea3 = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(e3), abs_mask));
            let amax2 = _mm512_reduce_max_ps(_mm512_max_ps(
                _mm512_max_ps(ea0, ea1),
                _mm512_max_ps(ea2, ea3),
            ));
            let d2 = amax2 / 127.0f32;
            let inv2 = if d2 > 0.0 { 1.0f32 / d2 } else { 0.0 };
            let vinv2 = _mm512_set1_ps(inv2);

            let qb0 = _mm512_cvtps_epi32(_mm512_min_ps(
                vp127,
                _mm512_max_ps(vm127, _mm512_mul_ps(e0, vinv2)),
            ));
            let qb1 = _mm512_cvtps_epi32(_mm512_min_ps(
                vp127,
                _mm512_max_ps(vm127, _mm512_mul_ps(e1, vinv2)),
            ));
            let qb2 = _mm512_cvtps_epi32(_mm512_min_ps(
                vp127,
                _mm512_max_ps(vm127, _mm512_mul_ps(e2, vinv2)),
            ));
            let qb3 = _mm512_cvtps_epi32(_mm512_min_ps(
                vp127,
                _mm512_max_ps(vm127, _mm512_mul_ps(e3, vinv2)),
            ));

            let sum2 = _mm512_reduce_add_epi32(_mm512_add_epi32(
                _mm512_add_epi32(qb0, qb1),
                _mm512_add_epi32(qb2, qb3),
            ));
            let s2 = d2 * (sum2 as f32);

            let mut p2 = _mm512_castsi128_si512(_mm512_cvtepi32_epi8(qb0));
            p2 = _mm512_inserti32x4::<1>(p2, _mm512_cvtepi32_epi8(qb1));
            p2 = _mm512_inserti32x4::<2>(p2, _mm512_cvtepi32_epi8(qb2));
            p2 = _mm512_inserti32x4::<3>(p2, _mm512_cvtepi32_epi8(qb3));
            let rb = transpose4x16_c(p2, tr_lane, tr_perm);

            let xjb_base = core::ptr::addr_of_mut!((*act).xjb[sb]) as *mut i8;
            let xdb_base = core::ptr::addr_of_mut!((*act).xdb[sb]) as *mut f32;
            _mm_store_si128(
                xjb_base.add(l * 16) as *mut __m128i,
                _mm512_castsi512_si128(rb),
            );
            _mm_store_si128(
                xjb_base.add(64 + l * 16) as *mut __m128i,
                _mm512_extracti32x4_epi32::<1>(rb),
            );
            _mm_store_si128(
                xjb_base.add(128 + l * 16) as *mut __m128i,
                _mm512_extracti32x4_epi32::<2>(rb),
            );
            _mm_store_si128(
                xjb_base.add(192 + l * 16) as *mut __m128i,
                _mm512_extracti32x4_epi32::<3>(rb),
            );
            _mm_store_ps(xdb_base.add(l * 4), _mm_set1_ps(d2));
            _mm_store_ps(xs4_base.add(l * 4), _mm_set1_ps(0.25 * (s1 + s2)));
        } else {
            _mm_store_ps(xs4_base.add(l * 4), _mm_set1_ps(0.25 * s1));
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    #[inline]
    unsafe fn quant_store_64_vecs_lo(
        v0: __m512,
        v1: __m512,
        v2: __m512,
        v3: __m512,
        act: &mut FastActRowLo,
        b: usize,
        tr_lane: __m512i,
        tr_perm: __m512i,
    ) {
        let abs_mask = _mm512_set1_epi32(0x7FFF_FFFF);
        let vp127 = _mm512_set1_ps(127.0f32);
        let vm127 = _mm512_set1_ps(-127.0f32);

        let a0 = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(v0), abs_mask));
        let a1 = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(v1), abs_mask));
        let a2 = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(v2), abs_mask));
        let a3 = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(v3), abs_mask));
        let amax1 =
            _mm512_reduce_max_ps(_mm512_max_ps(_mm512_max_ps(a0, a1), _mm512_max_ps(a2, a3)));
        let d1 = amax1 / 127.0f32;
        let inv1 = if d1 > 0.0 { 1.0f32 / d1 } else { 0.0 };
        let vinv1 = _mm512_set1_ps(inv1);

        let q0 = _mm512_cvtps_epi32(_mm512_min_ps(
            vp127,
            _mm512_max_ps(vm127, _mm512_mul_ps(v0, vinv1)),
        ));
        let q1 = _mm512_cvtps_epi32(_mm512_min_ps(
            vp127,
            _mm512_max_ps(vm127, _mm512_mul_ps(v1, vinv1)),
        ));
        let q2 = _mm512_cvtps_epi32(_mm512_min_ps(
            vp127,
            _mm512_max_ps(vm127, _mm512_mul_ps(v2, vinv1)),
        ));
        let q3 = _mm512_cvtps_epi32(_mm512_min_ps(
            vp127,
            _mm512_max_ps(vm127, _mm512_mul_ps(v3, vinv1)),
        ));

        let sum1 = _mm512_reduce_add_epi32(_mm512_add_epi32(
            _mm512_add_epi32(q0, q1),
            _mm512_add_epi32(q2, q3),
        ));
        let s1 = d1 * (sum1 as f32);

        let mut p1 = _mm512_castsi128_si512(_mm512_cvtepi32_epi8(q0));
        p1 = _mm512_inserti32x4::<1>(p1, _mm512_cvtepi32_epi8(q1));
        p1 = _mm512_inserti32x4::<2>(p1, _mm512_cvtepi32_epi8(q2));
        p1 = _mm512_inserti32x4::<3>(p1, _mm512_cvtepi32_epi8(q3));
        let r = transpose4x16_c(p1, tr_lane, tr_perm);

        let sb = b >> 2;
        let l = b & 3;
        _mm_store_si128(
            act.xj[sb][0].as_mut_ptr().add(l * 16) as *mut __m128i,
            _mm512_castsi512_si128(r),
        );
        _mm_store_si128(
            act.xj[sb][1].as_mut_ptr().add(l * 16) as *mut __m128i,
            _mm512_extracti32x4_epi32::<1>(r),
        );
        _mm_store_si128(
            act.xj[sb][2].as_mut_ptr().add(l * 16) as *mut __m128i,
            _mm512_extracti32x4_epi32::<2>(r),
        );
        _mm_store_si128(
            act.xj[sb][3].as_mut_ptr().add(l * 16) as *mut __m128i,
            _mm512_extracti32x4_epi32::<3>(r),
        );
        _mm_store_ps(act.xd[sb].as_mut_ptr().add(l * 4), _mm_set1_ps(d1));
        _mm_store_ps(act.xs4[sb].as_mut_ptr().add(l * 4), _mm_set1_ps(0.25 * s1));
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    pub(super) unsafe fn quantize_blocks_f32_hi(
        x: *const f32,
        b_start: usize,
        b_end: usize,
        hi: bool,
        out: *mut ActRow,
    ) {
        let tr_lane = _mm512_loadu_si512(TR_LANE_MASK.as_ptr() as *const __m512i);
        let tr_perm = _mm512_loadu_si512(TR_DWORD_PERM.as_ptr() as *const __m512i);
        for b in b_start..b_end {
            let p = x.add(b * 64);
            let v0 = _mm512_loadu_ps(p);
            let v1 = _mm512_loadu_ps(p.add(16));
            let v2 = _mm512_loadu_ps(p.add(32));
            let v3 = _mm512_loadu_ps(p.add(48));
            quant_store_64_vecs_hi_ptr(v0, v1, v2, v3, out, b, hi, tr_lane, tr_perm);
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    pub(super) unsafe fn quantize_blocks_f16_hi(
        x: *const u16,
        b_start: usize,
        b_end: usize,
        hi: bool,
        out: *mut ActRow,
    ) {
        let tr_lane = _mm512_loadu_si512(TR_LANE_MASK.as_ptr() as *const __m512i);
        let tr_perm = _mm512_loadu_si512(TR_DWORD_PERM.as_ptr() as *const __m512i);
        for b in b_start..b_end {
            let p = x.add(b * 64);
            let v0 = _mm512_cvtph_ps(_mm256_loadu_si256(p as *const __m256i));
            let v1 = _mm512_cvtph_ps(_mm256_loadu_si256(p.add(16) as *const __m256i));
            let v2 = _mm512_cvtph_ps(_mm256_loadu_si256(p.add(32) as *const __m256i));
            let v3 = _mm512_cvtph_ps(_mm256_loadu_si256(p.add(48) as *const __m256i));
            quant_store_64_vecs_hi_ptr(v0, v1, v2, v3, out, b, hi, tr_lane, tr_perm);
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    pub(super) unsafe fn quantize_row_f32_lo(x: *const f32, out: &mut FastActRowLo) {
        let tr_lane = _mm512_loadu_si512(TR_LANE_MASK.as_ptr() as *const __m512i);
        let tr_perm = _mm512_loadu_si512(TR_DWORD_PERM.as_ptr() as *const __m512i);
        for b in 0..HY4_NB {
            let p = x.add(b * 64);
            let v0 = _mm512_loadu_ps(p);
            let v1 = _mm512_loadu_ps(p.add(16));
            let v2 = _mm512_loadu_ps(p.add(32));
            let v3 = _mm512_loadu_ps(p.add(48));
            quant_store_64_vecs_lo(v0, v1, v2, v3, out, b, tr_lane, tr_perm);
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    pub(super) unsafe fn quantize_row_f16_lo(x: *const u16, out: &mut FastActRowLo) {
        let tr_lane = _mm512_loadu_si512(TR_LANE_MASK.as_ptr() as *const __m512i);
        let tr_perm = _mm512_loadu_si512(TR_DWORD_PERM.as_ptr() as *const __m512i);
        for b in 0..HY4_NB {
            let p = x.add(b * 64);
            let v0 = _mm512_cvtph_ps(_mm256_loadu_si256(p as *const __m256i));
            let v1 = _mm512_cvtph_ps(_mm256_loadu_si256(p.add(16) as *const __m256i));
            let v2 = _mm512_cvtph_ps(_mm256_loadu_si256(p.add(32) as *const __m256i));
            let v3 = _mm512_cvtph_ps(_mm256_loadu_si256(p.add(48) as *const __m256i));
            quant_store_64_vecs_lo(v0, v1, v2, v3, out, b, tr_lane, tr_perm);
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    #[inline]
    unsafe fn swiglu_16_core(gv: __m512, uv: __m512) -> __m512 {
        let lim_hi = _mm512_set1_ps(SWIGLU_LIMIT);
        let lim_lo = _mm512_set1_ps(-SWIGLU_LIMIT);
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
        _mm512_mul_ps(sc, uc)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    pub(super) unsafe fn load_sq_64_f16(sq_f16: *const u16) -> [__m512; 4] {
        [
            _mm512_cvtph_ps(_mm256_loadu_si256(sq_f16 as *const __m256i)),
            _mm512_cvtph_ps(_mm256_loadu_si256(sq_f16.add(16) as *const __m256i)),
            _mm512_cvtph_ps(_mm256_loadu_si256(sq_f16.add(32) as *const __m256i)),
            _mm512_cvtph_ps(_mm256_loadu_si256(sq_f16.add(48) as *const __m256i)),
        ]
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    pub(super) unsafe fn load_inv_sq_64_f16(sq_f16: *const u16) -> [__m512; 4] {
        let one = _mm512_set1_ps(1.0);
        let sq = load_sq_64_f16(sq_f16);
        [
            _mm512_div_ps(one, sq[0]),
            _mm512_div_ps(one, sq[1]),
            _mm512_div_ps(one, sq[2]),
            _mm512_div_ps(one, sq[3]),
        ]
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn swiglu_quant_store_exact_batch_hi_strided(
        g_base: *const f32,
        u_base: *const f32,
        row_stride: usize,
        sq_f16: *const u16,
        h2_base: *mut ActRow,
        mg: usize,
        b_start: usize,
        n_blocks: usize,
        hi: bool,
    ) {
        let tr_lane = _mm512_loadu_si512(TR_LANE_MASK.as_ptr() as *const __m512i);
        let tr_perm = _mm512_loadu_si512(TR_DWORD_PERM.as_ptr() as *const __m512i);
        for sub in 0..n_blocks {
            let b = b_start + sub;
            let col_off = sub * 64;
            let sq = load_sq_64_f16(sq_f16.add(b * 64));
            for i in 0..mg {
                let g = g_base.add(i * row_stride + col_off);
                let u = u_base.add(i * row_stride + col_off);
                let h0 =
                    _mm512_div_ps(swiglu_16_core(_mm512_loadu_ps(g), _mm512_loadu_ps(u)), sq[0]);
                let h1 = _mm512_div_ps(
                    swiglu_16_core(_mm512_loadu_ps(g.add(16)), _mm512_loadu_ps(u.add(16))),
                    sq[1],
                );
                let h2 = _mm512_div_ps(
                    swiglu_16_core(_mm512_loadu_ps(g.add(32)), _mm512_loadu_ps(u.add(32))),
                    sq[2],
                );
                let h3 = _mm512_div_ps(
                    swiglu_16_core(_mm512_loadu_ps(g.add(48)), _mm512_loadu_ps(u.add(48))),
                    sq[3],
                );
                quant_store_64_vecs_hi_ptr(h0, h1, h2, h3, h2_base.add(i), b, hi, tr_lane, tr_perm);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    pub(super) unsafe fn swiglu_quant_store_hi_ptr(
        g: *const f32,
        u: *const f32,
        inv_sq: &[__m512; 4],
        act: *mut ActRow,
        b: usize,
        hi: bool,
    ) {
        let tr_lane = _mm512_loadu_si512(TR_LANE_MASK.as_ptr() as *const __m512i);
        let tr_perm = _mm512_loadu_si512(TR_DWORD_PERM.as_ptr() as *const __m512i);
        let h0 = _mm512_mul_ps(swiglu_16_core(_mm512_loadu_ps(g), _mm512_loadu_ps(u)), inv_sq[0]);
        let h1 = _mm512_mul_ps(
            swiglu_16_core(_mm512_loadu_ps(g.add(16)), _mm512_loadu_ps(u.add(16))),
            inv_sq[1],
        );
        let h2 = _mm512_mul_ps(
            swiglu_16_core(_mm512_loadu_ps(g.add(32)), _mm512_loadu_ps(u.add(32))),
            inv_sq[2],
        );
        let h3 = _mm512_mul_ps(
            swiglu_16_core(_mm512_loadu_ps(g.add(48)), _mm512_loadu_ps(u.add(48))),
            inv_sq[3],
        );
        quant_store_64_vecs_hi_ptr(h0, h1, h2, h3, act, b, hi, tr_lane, tr_perm);
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    pub(super) unsafe fn swiglu_quant_store_lo(
        g: *const f32,
        u: *const f32,
        inv_sq: &[__m512; 4],
        act: &mut FastActRowLo,
        b: usize,
    ) {
        let tr_lane = _mm512_loadu_si512(TR_LANE_MASK.as_ptr() as *const __m512i);
        let tr_perm = _mm512_loadu_si512(TR_DWORD_PERM.as_ptr() as *const __m512i);
        let h0 = _mm512_mul_ps(swiglu_16_core(_mm512_loadu_ps(g), _mm512_loadu_ps(u)), inv_sq[0]);
        let h1 = _mm512_mul_ps(
            swiglu_16_core(_mm512_loadu_ps(g.add(16)), _mm512_loadu_ps(u.add(16))),
            inv_sq[1],
        );
        let h2 = _mm512_mul_ps(
            swiglu_16_core(_mm512_loadu_ps(g.add(32)), _mm512_loadu_ps(u.add(32))),
            inv_sq[2],
        );
        let h3 = _mm512_mul_ps(
            swiglu_16_core(_mm512_loadu_ps(g.add(48)), _mm512_loadu_ps(u.add(48))),
            inv_sq[3],
        );
        quant_store_64_vecs_lo(h0, h1, h2, h3, act, b, tr_lane, tr_perm);
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    #[inline]
    unsafe fn unpack_high_bits_avx512(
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
        let m1 = _mm512_test_epi8_mask(dup, _mm512_set1_epi16(0x2002u16 as i16));
        let m2 = _mm512_test_epi8_mask(dup, _mm512_set1_epi16(0x4004u16 as i16));
        let m3 = _mm512_test_epi8_mask(dup, _mm512_set1_epi16(0x8008u16 as i16));
        planes[0] = _mm512_mask_add_epi8(planes[0], m0, planes[0], hi_v);
        planes[1] = _mm512_mask_add_epi8(planes[1], m1, planes[1], hi_v);
        planes[2] = _mm512_mask_add_epi8(planes[2], m2, planes[2], hi_v);
        planes[3] = _mm512_mask_add_epi8(planes[3], m3, planes[3], hi_v);
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    #[inline]
    unsafe fn unpack_planes_fast<const CODE: u8>(
        pl: *const u8,
        c: &UnpackConsts,
    ) -> [__m512i; 4] {
        match CODE {
            CODE_S2K | CODE_S3K => {
                let w = _mm512_loadu_si512(pl as *const __m512i);
                let mut planes = [
                    _mm512_and_si512(w, c.m3),
                    _mm512_and_si512(_mm512_srli_epi16::<2>(w), c.m3),
                    _mm512_and_si512(_mm512_srli_epi16::<4>(w), c.m3),
                    _mm512_and_si512(_mm512_srli_epi16::<6>(w), c.m3),
                ];
                if CODE == CODE_S3K {
                    unpack_high_bits_avx512(pl.add(64), 4, c, &mut planes);
                }
                planes
            }
            CODE_S4K | CODE_S5K | CODE_S6K => {
                let n0 = _mm512_shuffle_epi8(_mm512_loadu_si512(pl as *const __m512i), c.deint);
                let n1 =
                    _mm512_shuffle_epi8(_mm512_loadu_si512(pl.add(64) as *const __m512i), c.deint);
                let v01 = _mm512_permutex2var_epi64(n0, c.qidx_even, n1);
                let v23 = _mm512_permutex2var_epi64(n0, c.qidx_odd, n1);
                let mut planes = [
                    _mm512_and_si512(v01, c.m15),
                    _mm512_and_si512(_mm512_srli_epi16::<4>(v01), c.m15),
                    _mm512_and_si512(v23, c.m15),
                    _mm512_and_si512(_mm512_srli_epi16::<4>(v23), c.m15),
                ];
                if CODE == CODE_S5K {
                    unpack_high_bits_avx512(pl.add(128), 16, c, &mut planes);
                } else if CODE == CODE_S6K {
                    let w6 = _mm512_loadu_si512(pl.add(128) as *const __m512i);
                    planes[0] = _mm512_ternarylogic_epi32::<0xF8>(
                        planes[0],
                        _mm512_slli_epi16::<4>(w6),
                        c.m30,
                    );
                    planes[1] = _mm512_ternarylogic_epi32::<0xF8>(
                        planes[1],
                        _mm512_slli_epi16::<2>(w6),
                        c.m30,
                    );
                    planes[2] = _mm512_ternarylogic_epi32::<0xF8>(planes[2], w6, c.m30);
                    planes[3] = _mm512_ternarylogic_epi32::<0xF8>(
                        planes[3],
                        _mm512_srli_epi16::<2>(w6),
                        c.m30,
                    );
                }
                planes
            }
            _ => {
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
    unsafe fn decode_blk_scales_fast<const CODE: u8>(
        blk: *const u8,
        c: &UnpackConsts,
    ) -> (__m512, __m512) {
        let dh = core::ptr::read_unaligned(blk as *const u16) as i32;
        let d4 = _mm_permute_ps::<0>(_mm_cvtph_ps(_mm_cvtsi32_si128(dh)));
        let u32v = core::ptr::read_unaligned(blk.add(2) as *const u32);
        let u_i32 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(u32v as i32));
        let u4 = _mm_mul_ps(_mm_mul_ps(_mm_cvtepi32_ps(u_i32), c.inv255), d4);
        let effv = _mm512_permutexvar_ps(c.effidx, _mm512_castps128_ps512(u4));
        if CODE == CODE_S8K {
            (effv, _mm512_setzero_ps())
        } else {
            (effv, _mm512_mul_ps(effv, c.halfv))
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    #[inline]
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

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    #[inline]
    unsafe fn unpack_4rows_to_l2<const CODE: u8>(
        row0: *const u8,
        rbytes: usize,
        ub: &mut UnpackedBlock4,
        c: &UnpackConsts,
    ) {
        let sb = sb_bytes_c(CODE);
        let signed_u8 = CODE == CODE_S8K;
        for s in 0..HY4_NSB {
            let dst = &mut ub.sb[s];
            for r in 0..4 {
                let blk = row0.add(r * rbytes + s * sb);
                let (ev, eh) = decode_blk_scales_fast::<CODE>(blk, c);
                let p = unpack_planes_fast::<CODE>(blk.add(6), c);
                _mm512_store_si512(dst.planes[0][r].as_mut_ptr() as *mut __m512i, p[0]);
                _mm512_store_si512(dst.planes[1][r].as_mut_ptr() as *mut __m512i, p[1]);
                _mm512_store_si512(dst.planes[2][r].as_mut_ptr() as *mut __m512i, p[2]);
                _mm512_store_si512(dst.planes[3][r].as_mut_ptr() as *mut __m512i, p[3]);
                _mm512_store_ps(dst.effv[r].as_mut_ptr(), ev);
                if !signed_u8 {
                    _mm512_store_ps(dst.effh[r].as_mut_ptr(), eh);
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    #[inline]
    unsafe fn dot_unpacked_4r_m<const SIGNED_U8: bool, const M: usize, const HI: bool>(
        ub: &UnpackedBlock4,
        xs: &[ActPtrs; M],
        out_base: *mut f32,
        out_stride: usize,
        ones: __m512i,
    ) {
        let mut facc = [[_mm512_setzero_ps(); M]; 4];
        for s in 0..HY4_NSB {
            let sb = &ub.sb[s];
            let mut acc = [[_mm512_setzero_si512(); M]; 4];
            let mut sumx = [_mm512_setzero_si512(); M];
            for j in 0..4 {
                let mut xv = [_mm512_setzero_si512(); M];
                for t in 0..M {
                    let xj_s = &*xs[t].xj.add(s);
                    xv[t] = _mm512_load_si512(xj_s[j].as_ptr() as *const __m512i);
                    if SIGNED_U8 {
                        sumx[t] = _mm512_dpbusd_epi32(sumx[t], ones, xv[t]);
                    }
                }
                for r in 0..4 {
                    let pr = _mm512_load_si512(sb.planes[j][r].as_ptr() as *const __m512i);
                    for t in 0..M {
                        acc[r][t] = _mm512_dpbusd_epi32(acc[r][t], pr, xv[t]);
                    }
                }
            }
            if SIGNED_U8 {
                for t in 0..M {
                    let sbias = _mm512_slli_epi32::<7>(sumx[t]);
                    for r in 0..4 {
                        acc[r][t] = _mm512_sub_epi32(acc[r][t], sbias);
                    }
                }
            }
            let mut xd_t = [_mm512_setzero_ps(); M];
            for t in 0..M {
                xd_t[t] = _mm512_load_ps((*xs[t].xd.add(s)).as_ptr());
            }
            for r in 0..4 {
                let effv = _mm512_load_ps(sb.effv[r].as_ptr());
                for t in 0..M {
                    let sc = _mm512_mul_ps(effv, xd_t[t]);
                    facc[r][t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[r][t]), sc, facc[r][t]);
                }
            }
            if HI {
                acc = [[_mm512_setzero_si512(); M]; 4];
                let mut sumxb = [_mm512_setzero_si512(); M];
                for j in 0..4 {
                    let mut xbv = [_mm512_setzero_si512(); M];
                    for t in 0..M {
                        let xjb_s = &*xs[t].xjb.add(s);
                        xbv[t] = _mm512_load_si512(xjb_s[j].as_ptr() as *const __m512i);
                        if SIGNED_U8 {
                            sumxb[t] = _mm512_dpbusd_epi32(sumxb[t], ones, xbv[t]);
                        }
                    }
                    for r in 0..4 {
                        let pr = _mm512_load_si512(sb.planes[j][r].as_ptr() as *const __m512i);
                        for t in 0..M {
                            acc[r][t] = _mm512_dpbusd_epi32(acc[r][t], pr, xbv[t]);
                        }
                    }
                }
                if SIGNED_U8 {
                    for t in 0..M {
                        let sbb = _mm512_slli_epi32::<7>(sumxb[t]);
                        for r in 0..4 {
                            acc[r][t] = _mm512_sub_epi32(acc[r][t], sbb);
                        }
                    }
                }
                let mut xdb_t = [_mm512_setzero_ps(); M];
                for t in 0..M {
                    xdb_t[t] = _mm512_load_ps((*xs[t].xdb.add(s)).as_ptr());
                }
                for r in 0..4 {
                    let effv = _mm512_load_ps(sb.effv[r].as_ptr());
                    for t in 0..M {
                        let scb = _mm512_mul_ps(effv, xdb_t[t]);
                        facc[r][t] =
                            _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[r][t]), scb, facc[r][t]);
                    }
                }
            }
            if !SIGNED_U8 {
                let mut xs4_t = [_mm512_setzero_ps(); M];
                for t in 0..M {
                    xs4_t[t] = _mm512_load_ps((*xs[t].xs4.add(s)).as_ptr());
                }
                for r in 0..4 {
                    let effh = _mm512_load_ps(sb.effh[r].as_ptr());
                    for t in 0..M {
                        facc[r][t] = _mm512_fnmadd_ps(effh, xs4_t[t], facc[r][t]);
                    }
                }
            }
        }
        for t in 0..M {
            let v = hsum4_ps(facc[0][t], facc[1][t], facc[2][t], facc[3][t]);
            _mm_storeu_ps(out_base.add(t * out_stride), v);
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    unsafe fn rows_unpacked_many<const CODE: u8, const HI: bool>(
        w: *const u8,
        nrows: usize,
        xs: &[ActPtrs],
        out: *mut f32,
        pf_rows: usize,
        unpacked: &mut [UnpackedBlock4],
    ) {
        let rbytes = HY4_NSB * sb_bytes_c(CODE);
        let c = load_unpack_consts::<CODE>();
        let signed_u8 = CODE == CODE_S8K;
        let m = xs.len();
        let n4 = nrows / 4;
        debug_assert!(unpacked.len() >= n4);

        let pf_step = pf_rows.max(4);
        for b4 in 0..n4 {
            let r = b4 * 4;
            if pf_rows > 0 && r + pf_step < nrows {
                let pf_r = r + pf_step;
                let pp = w.add(pf_r * rbytes);
                let pf_end = ((nrows - pf_r).min(4)) * rbytes;
                let mut o = 0usize;
                while o < pf_end {
                    _mm_prefetch(pp.add(o) as *const i8, _MM_HINT_T0);
                    o += 64;
                }
            }
            unpack_4rows_to_l2::<CODE>(w.add(r * rbytes), rbytes, &mut unpacked[b4], &c);
        }

        let mut g0 = 0usize;
        while g0 + 3 <= m {
            let arr = [xs[g0], xs[g0 + 1], xs[g0 + 2]];
            let row_out = out.add(g0 * nrows);
            if signed_u8 {
                for b4 in 0..n4 {
                    dot_unpacked_4r_m::<true, 3, HI>(
                        &unpacked[b4],
                        &arr,
                        row_out.add(b4 * 4),
                        nrows,
                        c.ones,
                    );
                }
            } else {
                for b4 in 0..n4 {
                    dot_unpacked_4r_m::<false, 3, HI>(
                        &unpacked[b4],
                        &arr,
                        row_out.add(b4 * 4),
                        nrows,
                        c.ones,
                    );
                }
            }
            g0 += 3;
        }
        let rem = m - g0;
        if rem == 2 {
            let arr = [xs[g0], xs[g0 + 1]];
            let row_out = out.add(g0 * nrows);
            if signed_u8 {
                for b4 in 0..n4 {
                    dot_unpacked_4r_m::<true, 2, HI>(
                        &unpacked[b4],
                        &arr,
                        row_out.add(b4 * 4),
                        nrows,
                        c.ones,
                    );
                }
            } else {
                for b4 in 0..n4 {
                    dot_unpacked_4r_m::<false, 2, HI>(
                        &unpacked[b4],
                        &arr,
                        row_out.add(b4 * 4),
                        nrows,
                        c.ones,
                    );
                }
            }
        } else if rem == 1 {
            let arr = [xs[g0]];
            let row_out = out.add(g0 * nrows);
            if signed_u8 {
                for b4 in 0..n4 {
                    dot_unpacked_4r_m::<true, 1, HI>(
                        &unpacked[b4],
                        &arr,
                        row_out.add(b4 * 4),
                        nrows,
                        c.ones,
                    );
                }
            } else {
                for b4 in 0..n4 {
                    dot_unpacked_4r_m::<false, 1, HI>(
                        &unpacked[b4],
                        &arr,
                        row_out.add(b4 * 4),
                        nrows,
                        c.ones,
                    );
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn rows_gemm_unpacked_avx512(
        code: SkCode,
        w: &[u8],
        nrows: usize,
        xs: &[ActPtrs],
        out: &mut [f32],
        hi: bool,
        pf_rows: usize,
        unpacked: &mut [UnpackedBlock4],
    ) {
        let m = xs.len();
        if m == 0 || nrows == 0 {
            return;
        }
        macro_rules! disp_code {
            ($code:expr) => {
                if hi {
                    rows_unpacked_many::<$code, true>(
                        w.as_ptr(),
                        nrows,
                        xs,
                        out.as_mut_ptr(),
                        pf_rows,
                        unpacked,
                    );
                } else {
                    rows_unpacked_many::<$code, false>(
                        w.as_ptr(),
                        nrows,
                        xs,
                        out.as_mut_ptr(),
                        pf_rows,
                        unpacked,
                    );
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
            _ => unreachable!(),
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    pub(super) unsafe fn fma_accum_64(dst: *mut f32, src: *const f32, wt: f32) {
        let vw = _mm512_set1_ps(wt);
        let d0 = _mm512_loadu_ps(dst);
        let d1 = _mm512_loadu_ps(dst.add(16));
        let d2 = _mm512_loadu_ps(dst.add(32));
        let d3 = _mm512_loadu_ps(dst.add(48));
        let s0 = _mm512_loadu_ps(src);
        let s1 = _mm512_loadu_ps(src.add(16));
        let s2 = _mm512_loadu_ps(src.add(32));
        let s3 = _mm512_loadu_ps(src.add(48));
        _mm512_storeu_ps(dst, _mm512_fmadd_ps(vw, s0, d0));
        _mm512_storeu_ps(dst.add(16), _mm512_fmadd_ps(vw, s1, d1));
        _mm512_storeu_ps(dst.add(32), _mm512_fmadd_ps(vw, s2, d2));
        _mm512_storeu_ps(dst.add(48), _mm512_fmadd_ps(vw, s3, d3));
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    pub(super) unsafe fn reduce_topk_64_avx512(
        pos_row: *const i32,
        w_row: *const f32,
        y_base: *const f32,
        c_off: usize,
        dst: *mut f32,
        topk: usize,
    ) {
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        for s in 0..topk {
            let p = *pos_row.add(s);
            if p < 0 {
                continue;
            }
            let vw = _mm512_set1_ps(*w_row.add(s));
            let yp = y_base.add((p as usize) * HY4_D + c_off);
            a0 = _mm512_add_ps(a0, _mm512_mul_ps(vw, _mm512_loadu_ps(yp)));
            a1 = _mm512_add_ps(a1, _mm512_mul_ps(vw, _mm512_loadu_ps(yp.add(16))));
            a2 = _mm512_add_ps(a2, _mm512_mul_ps(vw, _mm512_loadu_ps(yp.add(32))));
            a3 = _mm512_add_ps(a3, _mm512_mul_ps(vw, _mm512_loadu_ps(yp.add(48))));
        }
        _mm512_storeu_ps(dst, a0);
        _mm512_storeu_ps(dst.add(16), a1);
        _mm512_storeu_ps(dst.add(32), a2);
        _mm512_storeu_ps(dst.add(48), a3);
    }
}

#[inline]
fn swiglu_scalar(g: f32, u: f32, sq: f32) -> f32 {
    let si = g / (1.0 + (-g).exp());
    let sc = si.min(SWIGLU_LIMIT);
    let uc = u.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT);
    (sc * uc) / sq
}

unsafe fn quantize_blocks_f32_hi_dispatch(
    x: *const f32,
    b_start: usize,
    b_end: usize,
    hi: bool,
    out: *mut ActRow,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_fast_avx512() {
            avx512::quantize_blocks_f32_hi(x, b_start, b_end, hi, out);
            return;
        }
    }
    let nb = b_end - b_start;
    let xs = core::slice::from_raw_parts(x.add(b_start * 64), nb * 64);
    let mut q1 = [BlockQ8_1G64::default(); HY4_NB];
    quantize_q8_1_g64_scalar(xs, &mut q1[..nb]);
    if hi {
        let mut q2 = [BlockQ8_1G64::default(); HY4_NB];
        residual_blocks_q8_1(xs, &q1[..nb], &mut q2[..nb]);
        for i in 0..nb {
            store_block_scalar_hi_ptr(out, b_start + i, &q1[i], Some(&q2[i]));
        }
    } else {
        for i in 0..nb {
            store_block_scalar_hi_ptr(out, b_start + i, &q1[i], None);
        }
    }
}

unsafe fn quantize_blocks_f16_hi_dispatch(
    x: *const u16,
    b_start: usize,
    b_end: usize,
    hi: bool,
    out: *mut ActRow,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_fast_avx512() {
            avx512::quantize_blocks_f16_hi(x, b_start, b_end, hi, out);
            return;
        }
    }
    let nb = b_end - b_start;
    let raw = core::slice::from_raw_parts(x.add(b_start * 64), nb * 64);
    let mut buf = [0.0f32; HY4_D];
    for (d, &h) in buf[b_start * 64..b_end * 64].iter_mut().zip(raw.iter()) {
        *d = fp16_to_fp32(h);
    }
    quantize_blocks_f32_hi_dispatch(buf.as_ptr(), b_start, b_end, hi, out);
}

fn quantize_row_f32_lo_dispatch(x: *const f32, out: &mut FastActRowLo) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_fast_avx512() {
            // SAFETY: has_fast_avx512 verified and x covers HY4_D f32s.
            unsafe {
                avx512::quantize_row_f32_lo(x, out);
            }
            return;
        }
    }
    // SAFETY: caller guarantees x points to HY4_D valid f32 elements.
    let xs = unsafe { core::slice::from_raw_parts(x, HY4_D) };
    let mut q1 = [BlockQ8_1G64::default(); HY4_NB];
    quantize_q8_1_g64_scalar(xs, &mut q1);
    for b in 0..HY4_NB {
        store_block_scalar_lo(out, b, &q1[b]);
    }
}

fn quantize_row_f16_lo_dispatch(x: *const u16, out: &mut FastActRowLo) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_fast_avx512() {
            // SAFETY: has_fast_avx512 verified and x covers HY4_D u16 fp16 values.
            unsafe {
                avx512::quantize_row_f16_lo(x, out);
            }
            return;
        }
    }
    // SAFETY: caller guarantees x points to HY4_D valid u16 fp16 values.
    let raw = unsafe { core::slice::from_raw_parts(x, HY4_D) };
    let mut buf = [0.0f32; HY4_D];
    for (d, &h) in buf.iter_mut().zip(raw.iter()) {
        *d = fp16_to_fp32(h);
    }
    let mut q1 = [BlockQ8_1G64::default(); HY4_NB];
    quantize_q8_1_g64_scalar(&buf, &mut q1);
    for b in 0..HY4_NB {
        store_block_scalar_lo(out, b, &q1[b]);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeScheduleMode {
    WholeExpert,
    SuperblockAligned,
}

#[inline]
pub fn decode_schedule_mode(nact: usize, n_threads: usize) -> DecodeScheduleMode {
    if nact >= n_threads.max(1).saturating_mul(3) {
        DecodeScheduleMode::WholeExpert
    } else {
        DecodeScheduleMode::SuperblockAligned
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn rows_gemm_decode_strided_ptr_dispatch(
    code: SkCode,
    w: &[u8],
    nrows: usize,
    out_stride: usize,
    xs: &[ActPtrs],
    out: *mut f32,
    hi: bool,
    pf_rows: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_fast_avx512() {
            ti_cpu::avx512_sk::rows_gemm_ptrs_raw_avx512(
                code,
                HY4_NSB,
                w,
                nrows,
                out_stride,
                xs,
                out,
                hi,
                pf_rows,
            );
            return;
        }
    }
    let _ = pf_rows;
    let rbytes = HY4_NSB * code.superblock_bytes();
    let mut q1 = [BlockQ8_1G64::default(); HY4_NB];
    let mut q2 = [BlockQ8_1G64::default(); HY4_NB];
    for (ti, &ap) in xs.iter().enumerate() {
        unpack_ptrs_to_blocks(ap, hi, &mut q1, &mut q2);
        for r in 0..nrows {
            let row = &w[r * rbytes..(r + 1) * rbytes];
            *out.add(ti * out_stride + r) =
                dot_sk_q8_1_row_scalar(row, code, &q1, if hi { Some(&q2) } else { None });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn rows_gemm_decode_dispatch(
    code: SkCode,
    w: &[u8],
    nrows: usize,
    xs: &[ActPtrs],
    out: &mut [f32],
    hi: bool,
    pf_rows: usize,
) {
    // SAFETY: out holds at least xs.len() * nrows elements exclusively.
    unsafe {
        rows_gemm_decode_strided_ptr_dispatch(
            code,
            w,
            nrows,
            nrows,
            xs,
            out.as_mut_ptr(),
            hi,
            pf_rows,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn rows_gemm_fast_dispatch(
    code: SkCode,
    w: &[u8],
    nrows: usize,
    xs: &[ActPtrs],
    out: &mut [f32],
    hi: bool,
    pf_rows: usize,
    unpacked: &mut [UnpackedBlock4],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_fast_avx512() {
            if !hi
                && xs.len() > 8
                && (nrows & 3) == 0
                && matches!(
                    code,
                    SkCode::S2K
                        | SkCode::S3K
                        | SkCode::S4K
                        | SkCode::S5K
                        | SkCode::S6K
                        | SkCode::S8K
                )
            {
                // SAFETY: has_fast_avx512 verified, w covers nrows*HY4_NSB*sb, and out covers xs.len()*nrows.
                unsafe {
                    avx512::rows_gemm_unpacked_avx512(code, w, nrows, xs, out, hi, pf_rows, unpacked);
                }
                return;
            }
            // SAFETY: has_fast_avx512 verified, w covers nrows*HY4_NSB*sb, and out covers xs.len()*nrows.
            unsafe {
                ti_cpu::avx512_sk::rows_gemm_ptrs_avx512(
                    code,
                    HY4_NSB,
                    w,
                    nrows,
                    nrows,
                    xs,
                    out,
                    hi,
                    pf_rows,
                );
            }
            return;
        }
    }
    let _ = unpacked;
    rows_gemm_decode_dispatch(code, w, nrows, xs, out, hi, pf_rows);
}

#[inline]
fn fma_accum_64_dispatch(dst: *mut f32, src: *const f32, wt: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_fast_avx512() {
            // SAFETY: has_fast_avx512 verified and dst/src cover 64 valid f32 elements.
            unsafe {
                avx512::fma_accum_64(dst, src, wt);
            }
            return;
        }
    }
    // SAFETY: caller guarantees dst and src point to 64 valid f32 elements.
    unsafe {
        for i in 0..HY4_RB {
            *dst.add(i) += wt * *src.add(i);
        }
    }
}

#[repr(align(64))]
struct PadCounter(AtomicUsize);

#[repr(align(64))]
struct PadU64(AtomicU64);

#[repr(align(64))]
struct PadBool(AtomicBool);

#[repr(align(64))]
struct PadLock(AtomicU8);

impl PadLock {
    #[inline]
    fn lock(&self) {
        while self
            .0
            .compare_exchange_weak(0, 1, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            while self.0.load(Ordering::Relaxed) != 0 {
                core::hint::spin_loop();
            }
        }
    }

    #[inline]
    fn unlock(&self) {
        self.0.store(0, Ordering::Release);
    }
}

struct SpinBarrier {
    count: PadCounter,
    sense: PadCounter,
    n: usize,
}

impl SpinBarrier {
    fn new(n: usize) -> Self {
        Self {
            count: PadCounter(AtomicUsize::new(0)),
            sense: PadCounter(AtomicUsize::new(0)),
            n: n.max(1),
        }
    }

    fn wait(&self, local_sense: &mut usize) {
        *local_sense ^= 1;
        if self.n <= 1 {
            return;
        }
        if self.count.0.fetch_add(1, Ordering::AcqRel) == self.n - 1 {
            self.count.0.store(0, Ordering::Relaxed);
            self.sense.0.store(*local_sense, Ordering::Release);
        } else {
            let mut spins = 0u32;
            while self.sense.0.load(Ordering::Acquire) != *local_sense {
                core::hint::spin_loop();
                spins = spins.wrapping_add(1);
                if (spins & 0xFFFF) == 0 {
                    thread::yield_now();
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
enum ZPtr {
    F32(*const f32),
    F16(*const u16),
}

// SAFETY: pointers in ZPtr are read-only host buffers synchronized by submit/wait_layer.
unsafe impl Send for ZPtr {}
// SAFETY: pointers in ZPtr are read-only host buffers synchronized by submit/wait_layer.
unsafe impl Sync for ZPtr {}

#[derive(Clone, Copy)]
struct FastJob {
    arena: *const Hy4ExpertArena,
    layer: usize,
    tokens: usize,
    z: ZPtr,
    idx: *const i32,
    w: *const f32,
    z_out: *mut f32,
    hi: bool,
    pf_rows: usize,
}

// SAFETY: FastJob is written by submitter before gen release and read-only across workers until done_gen.
unsafe impl Send for FastJob {}
// SAFETY: FastJob is written by submitter before gen release and read-only across workers until done_gen.
unsafe impl Sync for FastJob {}

#[derive(Clone, Copy)]
struct FastPlanPtrs {
    job: FastJob,
    fused_prefill: bool,
    early_quant: bool,
    tok_used: *const bool,
    tok_act_hi: *mut ActRow,
    tok_act_lo: *mut FastActRowLo,
    h2_act: *mut ActRow,
    y_buf: *mut f32,
    nact: usize,
    act_e: *const usize,
    act_o: *const usize,
    act_n: *const usize,
    pair_tok: *const usize,
    pair_w: *const f32,
    pos_of: *const i32,
}

impl Default for FastPlanPtrs {
    fn default() -> Self {
        Self {
            job: FastJob {
                arena: core::ptr::null(),
                layer: 0,
                tokens: 0,
                z: ZPtr::F32(core::ptr::null()),
                idx: core::ptr::null(),
                w: core::ptr::null(),
                z_out: core::ptr::null_mut(),
                hi: false,
                pf_rows: 2,
            },
            fused_prefill: false,
            early_quant: false,
            tok_used: core::ptr::null(),
            tok_act_hi: core::ptr::null_mut(),
            tok_act_lo: core::ptr::null_mut(),
            h2_act: core::ptr::null_mut(),
            y_buf: core::ptr::null_mut(),
            nact: 0,
            act_e: core::ptr::null(),
            act_o: core::ptr::null(),
            act_n: core::ptr::null(),
            pair_tok: core::ptr::null(),
            pair_w: core::ptr::null(),
            pos_of: core::ptr::null(),
        }
    }
}

struct FastPlanScratch {
    tok_used: Vec<bool>,
    tok_act_hi: Vec<ActRow>,
    tok_act_lo: Vec<FastActRowLo>,
    h2_act: Vec<ActRow>,
    y_buf: Vec<f32>,
    act_e: Vec<usize>,
    act_o: Vec<usize>,
    act_n: Vec<usize>,
    pair_tok: Vec<usize>,
    pair_w: Vec<f32>,
    pos_of: Vec<i32>,
    cnt: [usize; HY4_E],
    fill: [usize; HY4_E],
    touched: Vec<usize>,
    order: Vec<(usize, usize)>,
}

impl FastPlanScratch {
    fn new() -> Self {
        let dec_tokens = DEC_TOK_ACT_CAP;
        let dec_pairs = dec_tokens * HY4_TOPK;
        Self {
            tok_used: vec![false; dec_tokens],
            tok_act_hi: vec![ActRow::default(); dec_tokens],
            tok_act_lo: Vec::new(),
            h2_act: vec![ActRow::default(); dec_pairs],
            y_buf: vec![0.0; dec_pairs * HY4_D],
            act_e: vec![0; HY4_E],
            act_o: vec![0; HY4_E],
            act_n: vec![0; HY4_E],
            pair_tok: vec![0; dec_pairs],
            pair_w: vec![0.0; dec_pairs],
            pos_of: vec![-1; dec_pairs],
            cnt: [0; HY4_E],
            fill: [0; HY4_E],
            touched: Vec::with_capacity(HY4_E),
            order: Vec::with_capacity(HY4_E),
        }
    }

    fn ensure_capacity(&mut self, tokens: usize, fused_prefill: bool, hi: bool) {
        let max_pairs = tokens * HY4_TOPK;
        if self.tok_used.len() < tokens {
            self.tok_used.resize(tokens, false);
        }
        if fused_prefill {
            if hi {
                if self.tok_act_hi.len() < tokens {
                    self.tok_act_hi.resize(tokens, ActRow::default());
                }
            } else if self.tok_act_lo.len() < tokens {
                self.tok_act_lo.resize(tokens, FastActRowLo::default());
            }
            if self.pair_tok.len() < max_pairs {
                self.pair_tok.resize(max_pairs, 0);
                self.pair_w.resize(max_pairs, 0.0);
            }
        } else {
            if self.tok_act_hi.len() < tokens {
                self.tok_act_hi.resize(tokens, ActRow::default());
            }
            if self.h2_act.len() < max_pairs {
                self.h2_act.resize(max_pairs, ActRow::default());
                self.y_buf.resize(max_pairs * HY4_D, 0.0);
                self.pair_tok.resize(max_pairs, 0);
                self.pos_of.resize(max_pairs, -1);
            }
        }
    }
}

struct WorkerScratch {
    dec_tg: Vec<f32>,
    dec_tu: Vec<f32>,
    dec_xptrs: [ActPtrs; 32],
    h2_lo: Vec<FastActRowLo>,
    h2_hi: Vec<ActRow>,
    tg: Vec<f32>,
    tu: Vec<f32>,
    ptrs: Vec<ActPtrs>,
    unpacked: Vec<UnpackedBlock4>,
}

impl WorkerScratch {
    fn new() -> Self {
        Self {
            dec_tg: vec![0.0; 32 * HY4_RB],
            dec_tu: vec![0.0; 32 * HY4_RB],
            dec_xptrs: [null_act_ptrs(); 32],
            h2_lo: Vec::new(),
            h2_hi: Vec::new(),
            tg: Vec::new(),
            tu: Vec::new(),
            ptrs: Vec::with_capacity(64),
            unpacked: vec![UnpackedBlock4::default(); HY4_RB4],
        }
    }
}

struct FastPoolShared {
    mu: Mutex<(u64, u64)>,
    cv_work: Condvar,
    cv_done: Condvar,
    submitted_gen: PadU64,
    gen: PadU64,
    done_gen: PadU64,
    sleeping_workers: PadCounter,
    main_sleeping: PadBool,
    spin_us: u64,
    stop: PadBool,
    n_threads: usize,
    bar: SpinBarrier,
    job: UnsafeCell<FastJob>,
    dec_tok_act: UnsafeCell<Box<[ActRow]>>,
    plan_scratch: UnsafeCell<FastPlanScratch>,
    plan_ptrs: UnsafeCell<FastPlanPtrs>,
    q_ctr: PadCounter,
    flow_ctr: PadCounter,
    exp_ctr: PadCounter,
    gdone: Vec<PadCounter>,
    dn_cc: Vec<PadCounter>,
    tok_locks: Vec<PadLock>,
}

impl FastPoolShared {
    #[inline]
    unsafe fn dec_tok_act_ptr(&self) -> *mut ActRow {
        (*self.dec_tok_act.get()).as_mut_ptr()
    }
}

// SAFETY: job is written by submitter before gen release; plan_scratch is mutated solely by worker 0 before bar.wait; dec_tok_act superblocks are disjoint per (t, part).
unsafe impl Send for FastPoolShared {}
// SAFETY: job is written by submitter before gen release; plan_scratch is mutated solely by worker 0 before bar.wait; dec_tok_act superblocks are disjoint per (t, part).
unsafe impl Sync for FastPoolShared {}

pub struct FastMoePool {
    shared: Arc<FastPoolShared>,
    threads: Vec<JoinHandle<()>>,
    pinned_cpus: Vec<usize>,
}

impl Drop for FastMoePool {
    fn drop(&mut self) {
        self.shared.stop.0.store(true, Ordering::SeqCst);
        {
            let _lk = self.shared.mu.lock().unwrap();
            self.shared.cv_work.notify_all();
        }
        for h in self.threads.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(target_os = "linux")]
fn pin_current_thread_linux(cpu: usize) {
    #[repr(C)]
    struct CpuSet([u64; 16]);
    extern "C" {
        fn pthread_self() -> usize;
        fn pthread_setaffinity_np(thread: usize, cpusetsize: usize, cpuset: *const CpuSet) -> i32;
    }
    if cpu < 1024 {
        let mut set = CpuSet([0u64; 16]);
        set.0[cpu / 64] |= 1u64 << (cpu % 64);
        // SAFETY: CpuSet size matches pthread_setaffinity_np signature and cpu < 1024.
        unsafe {
            pthread_setaffinity_np(pthread_self(), core::mem::size_of::<CpuSet>(), &set);
        }
    }
}

impl FastMoePool {
    pub fn new(requested_threads: usize) -> Self {
        assert!(
            requested_threads <= 256,
            "requested_threads {requested_threads} exceeds 256"
        );
        let phys = detect_physical_cores();
        let n_threads = requested_threads.max(1);
        let pinned_cpus: Vec<usize> = if !phys.is_empty() && n_threads <= phys.len() {
            phys.into_iter().take(n_threads).collect()
        } else {
            Vec::new()
        };
        let spin_us = std::env::var("TI_CPU_SPIN_US")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(2500)
            .min(60_000_000);

        let mut gdone = Vec::with_capacity(HY4_E);
        for _ in 0..HY4_E {
            gdone.push(PadCounter(AtomicUsize::new(0)));
        }
        let mut dn_cc = Vec::with_capacity(HY4_NUNIT);
        for _ in 0..HY4_NUNIT {
            dn_cc.push(PadCounter(AtomicUsize::new(0)));
        }
        let mut tok_locks = Vec::with_capacity(TOK_LOCK_BUCKETS);
        for _ in 0..TOK_LOCK_BUCKETS {
            tok_locks.push(PadLock(AtomicU8::new(0)));
        }

        let shared = Arc::new(FastPoolShared {
            mu: Mutex::new((0, 0)),
            cv_work: Condvar::new(),
            cv_done: Condvar::new(),
            submitted_gen: PadU64(AtomicU64::new(0)),
            gen: PadU64(AtomicU64::new(0)),
            done_gen: PadU64(AtomicU64::new(0)),
            sleeping_workers: PadCounter(AtomicUsize::new(0)),
            main_sleeping: PadBool(AtomicBool::new(false)),
            spin_us,
            stop: PadBool(AtomicBool::new(false)),
            n_threads,
            bar: SpinBarrier::new(n_threads),
            job: UnsafeCell::new(FastPlanPtrs::default().job),
            dec_tok_act: UnsafeCell::new(vec![ActRow::default(); DEC_TOK_ACT_CAP].into_boxed_slice()),
            plan_scratch: UnsafeCell::new(FastPlanScratch::new()),
            plan_ptrs: UnsafeCell::new(FastPlanPtrs::default()),
            q_ctr: PadCounter(AtomicUsize::new(0)),
            flow_ctr: PadCounter(AtomicUsize::new(0)),
            exp_ctr: PadCounter(AtomicUsize::new(0)),
            gdone,
            dn_cc,
            tok_locks,
        });

        let mut threads = Vec::with_capacity(n_threads);
        for tid in 0..n_threads {
            let sh = Arc::clone(&shared);
            let pin_cpu = pinned_cpus.get(tid).copied();
            threads.push(thread::spawn(move || {
                #[cfg(target_os = "linux")]
                if let Some(c) = pin_cpu {
                    pin_current_thread_linux(c);
                }
                #[cfg(not(target_os = "linux"))]
                let _ = pin_cpu;
                worker_loop(tid, &sh);
            }));
        }

        Self {
            shared,
            threads,
            pinned_cpus,
        }
    }

    #[inline]
    pub fn n_threads(&self) -> usize {
        self.shared.n_threads
    }

    #[inline]
    pub fn pinned_cpus(&self) -> &[usize] {
        &self.pinned_cpus
    }

    #[allow(clippy::too_many_arguments)]
    pub fn submit_layer_f32_async(
        &self,
        arena: &Hy4ExpertArena,
        layer: usize,
        tokens: usize,
        z: &[f32],
        expert_ids: &[i32],
        weights: &[f32],
        z_out: &mut [f32],
        hi: bool,
        pf_rows: usize,
    ) -> u64 {
        assert_eq!(z.len(), tokens * HY4_D);
        self.submit_layer_inner(
            arena,
            layer,
            tokens,
            ZPtr::F32(z.as_ptr()),
            expert_ids,
            weights,
            z_out,
            hi,
            pf_rows,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn submit_layer_f16_async(
        &self,
        arena: &Hy4ExpertArena,
        layer: usize,
        tokens: usize,
        z_f16: &[u16],
        expert_ids: &[i32],
        weights: &[f32],
        z_out: &mut [f32],
        hi: bool,
        pf_rows: usize,
    ) -> u64 {
        assert_eq!(z_f16.len(), tokens * HY4_D);
        self.submit_layer_inner(
            arena,
            layer,
            tokens,
            ZPtr::F16(z_f16.as_ptr()),
            expert_ids,
            weights,
            z_out,
            hi,
            pf_rows,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_layer_inner(
        &self,
        arena: &Hy4ExpertArena,
        layer: usize,
        tokens: usize,
        z: ZPtr,
        expert_ids: &[i32],
        weights: &[f32],
        z_out: &mut [f32],
        hi: bool,
        pf_rows: usize,
    ) -> u64 {
        assert!(
            layer < arena.n_layers(),
            "layer {layer} >= arena.n_layers() ({})",
            arena.n_layers()
        );
        assert!(tokens <= 4096, "tokens {tokens} exceeds 4096");
        assert_eq!(expert_ids.len(), tokens * HY4_TOPK);
        assert_eq!(weights.len(), tokens * HY4_TOPK);
        assert_eq!(z_out.len(), tokens * HY4_D);

        static PF_OVERRIDE: OnceLock<Option<usize>> = OnceLock::new();
        let pf_rows = (*PF_OVERRIDE.get_or_init(|| {
            std::env::var("TI_CPU_PF_ROWS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&v| v > 0)
        }))
        .unwrap_or(pf_rows);

        let cur = self.shared.submitted_gen.0.load(Ordering::Acquire);
        while self.shared.done_gen.0.load(Ordering::Acquire) < cur {
            core::hint::spin_loop();
        }

        // SAFETY: previous job completed (done_gen == cur), so job is exclusively owned here.
        unsafe {
            *self.shared.job.get() = FastJob {
                arena: arena as *const Hy4ExpertArena,
                layer,
                tokens,
                z,
                idx: expert_ids.as_ptr(),
                w: weights.as_ptr(),
                z_out: z_out.as_mut_ptr(),
                hi,
                pf_rows,
            };
        }
        self.shared.q_ctr.0.store(0, Ordering::Relaxed);
        self.shared.flow_ctr.0.store(0, Ordering::Relaxed);
        self.shared.exp_ctr.0.store(0, Ordering::Relaxed);

        let target_gen = cur + 1;
        self.shared.submitted_gen.0.store(target_gen, Ordering::Release);
        self.shared.gen.0.store(target_gen, Ordering::SeqCst);
        if self.shared.sleeping_workers.0.load(Ordering::SeqCst) > 0 {
            let _lk = self.shared.mu.lock().unwrap();
            self.shared.cv_work.notify_all();
        }
        target_gen
    }

    pub fn wait_layer(&self, target_gen: u64) {
        let mut spin = 0u32;
        let t0 = Instant::now();
        while self.shared.done_gen.0.load(Ordering::Acquire) < target_gen {
            core::hint::spin_loop();
            spin = spin.wrapping_add(1);
            if (spin & 2047) == 0 && (t0.elapsed().as_micros() as u64) >= self.shared.spin_us {
                self.shared.main_sleeping.0.store(true, Ordering::SeqCst);
                let mut st = self.shared.mu.lock().unwrap();
                while self.shared.done_gen.0.load(Ordering::Acquire) < target_gen {
                    st = self.shared.cv_done.wait(st).unwrap();
                }
                self.shared.main_sleeping.0.store(false, Ordering::Release);
                break;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer_f32(
        &self,
        arena: &Hy4ExpertArena,
        layer: usize,
        tokens: usize,
        z: &[f32],
        expert_ids: &[i32],
        weights: &[f32],
        z_out: &mut [f32],
        hi: bool,
        pf_rows: usize,
    ) {
        let g = self.submit_layer_f32_async(
            arena, layer, tokens, z, expert_ids, weights, z_out, hi, pf_rows,
        );
        self.wait_layer(g);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer_f16(
        &self,
        arena: &Hy4ExpertArena,
        layer: usize,
        tokens: usize,
        z_f16: &[u16],
        expert_ids: &[i32],
        weights: &[f32],
        z_out: &mut [f32],
        hi: bool,
        pf_rows: usize,
    ) {
        let g = self.submit_layer_f16_async(
            arena, layer, tokens, z_f16, expert_ids, weights, z_out, hi, pf_rows,
        );
        self.wait_layer(g);
    }
}

#[inline]
fn drain_early_quant(sh: &FastPoolShared, job: &FastJob) {
    let q_total = job.tokens * 3;
    let hi = job.hi;
    // SAFETY: dec_tok_act has fixed capacity DEC_TOK_ACT_CAP >= EARLY_QUANT_MAX_TOKENS and each (t, part) owns disjoint superblocks.
    let dst_base = unsafe { sh.dec_tok_act_ptr() };
    loop {
        let u = sh.q_ctr.0.fetch_add(1, Ordering::Relaxed);
        if u >= q_total {
            break;
        }
        let t = u / 3;
        let part = u % 3;
        let b_start = part * 8;
        let b_end = b_start + 8;
        // SAFETY: t < job.tokens <= EARLY_QUANT_MAX_TOKENS <= DEC_TOK_ACT_CAP and part < 3 selects disjoint 8-block ranges.
        unsafe {
            let dst = dst_base.add(t);
            match job.z {
                ZPtr::F32(zp) => {
                    quantize_blocks_f32_hi_dispatch(zp.add(t * HY4_D), b_start, b_end, hi, dst);
                }
                ZPtr::F16(zp) => {
                    quantize_blocks_f16_hi_dispatch(zp.add(t * HY4_D), b_start, b_end, hi, dst);
                }
            }
        }
    }
}

fn worker_loop(tid: usize, sh: &FastPoolShared) {
    let mut seen = 0u64;
    let mut sense = 0usize;
    let mut ws = WorkerScratch::new();

    loop {
        let mut spin = 0u32;
        let t0 = Instant::now();
        while sh.gen.0.load(Ordering::Acquire) == seen && !sh.stop.0.load(Ordering::Acquire) {
            core::hint::spin_loop();
            spin = spin.wrapping_add(1);
            if (spin & 2047) == 0 && (t0.elapsed().as_micros() as u64) >= sh.spin_us {
                sh.sleeping_workers.0.fetch_add(1, Ordering::SeqCst);
                let mut lk = sh.mu.lock().unwrap();
                while sh.gen.0.load(Ordering::Acquire) == seen && !sh.stop.0.load(Ordering::Acquire)
                {
                    lk = sh.cv_work.wait(lk).unwrap();
                }
                drop(lk);
                sh.sleeping_workers.0.fetch_sub(1, Ordering::Release);
                break;
            }
        }
        if sh.stop.0.load(Ordering::Acquire) {
            return;
        }
        seen = sh.gen.0.load(Ordering::Acquire);

        // SAFETY: submit_layer_inner wrote job before releasing gen.
        let job = unsafe { *sh.job.get() };
        let early_quant = job.tokens <= EARLY_QUANT_MAX_TOKENS;
        if early_quant {
            if tid == 0 {
                build_plan_on_worker0(sh, true);
            }
            drain_early_quant(sh, &job);
        } else if tid == 0 {
            build_plan_on_worker0(sh, false);
        }
        sh.bar.wait(&mut sense);

        // SAFETY: bar.wait synchronizes with worker 0's plan_ptrs store and early_quant writes.
        let ptrs = unsafe { *sh.plan_ptrs.get() };
        if ptrs.fused_prefill {
            run_fused_prefill(tid, sh, &ptrs, &mut ws, &mut sense);
        } else {
            run_decode_deterministic(tid, sh, &ptrs, &mut ws, &mut sense);
        }

        if tid == 0 {
            sh.done_gen.0.store(seen, Ordering::Release);
            fence(Ordering::SeqCst);
            if sh.main_sleeping.0.load(Ordering::Acquire) {
                let _lk = sh.mu.lock().unwrap();
                sh.cv_done.notify_all();
            }
        }
    }
}

fn build_plan_on_worker0(sh: &FastPoolShared, early_quant: bool) {
    // SAFETY: worker 0 owns plan_scratch and plan_ptrs exclusively before bar.wait; job buffers live until wait_layer.
    unsafe {
        let job = *sh.job.get();
        let arena = &*job.arena;
        let tokens = job.tokens;
        let layer = job.layer;
        let hi = job.hi;
        let n_pairs = tokens * HY4_TOPK;
        let expert_ids = core::slice::from_raw_parts(job.idx, n_pairs);
        let weights = core::slice::from_raw_parts(job.w, n_pairs);

        let ps = &mut *sh.plan_scratch.get();
        if ps.tok_used.len() < tokens {
            ps.tok_used.resize(tokens, false);
        }
        ps.tok_used[..tokens].fill(false);
        ps.touched.clear();
        let mut total_pairs = 0usize;
        for t in 0..tokens {
            let base = t * HY4_TOPK;
            for s in 0..HY4_TOPK {
                let e = expert_ids[base + s];
                if e >= 0 && (e as usize) < HY4_E && arena.expert(layer, e as usize).is_some() {
                    let eu = e as usize;
                    if ps.cnt[eu] == 0 {
                        ps.touched.push(eu);
                    }
                    ps.cnt[eu] += 1;
                    ps.tok_used[t] = true;
                    total_pairs += 1;
                }
            }
        }
        let nact = ps.touched.len();
        let fused_prefill = !early_quant
            && tokens >= PREFILL_FUSED_MIN_TOKENS
            && (nact >= sh.n_threads * 2 || total_pairs > 8192);
        ps.ensure_capacity(tokens, fused_prefill, hi);

        let mut off = 0usize;
        if fused_prefill {
            ps.order.clear();
            for &eu in &ps.touched {
                ps.order.push((eu, ps.cnt[eu]));
            }
            ps.order
                .sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for (a, &(eu, c)) in ps.order.iter().enumerate() {
                ps.fill[eu] = off;
                ps.act_e[a] = eu;
                ps.act_o[a] = off;
                ps.act_n[a] = c;
                off += c;
            }
            for t in 0..tokens {
                let base = t * HY4_TOPK;
                for s in 0..HY4_TOPK {
                    let q = base + s;
                    let e = expert_ids[q];
                    if e >= 0 && (e as usize) < HY4_E && ps.cnt[e as usize] > 0 {
                        let eu = e as usize;
                        let p = ps.fill[eu];
                        ps.fill[eu] = p + 1;
                        ps.pair_tok[p] = t;
                        ps.pair_w[p] = weights[q];
                    }
                }
            }
        } else {
            ps.order.clear();
            for &eu in &ps.touched {
                ps.order.push((eu, ps.cnt[eu]));
            }
            ps.order
                .sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for (a, &(eu, c)) in ps.order.iter().enumerate() {
                ps.fill[eu] = off;
                ps.act_e[a] = eu;
                ps.act_o[a] = off;
                ps.act_n[a] = c;
                off += c;
            }
            ps.pos_of[..n_pairs].fill(-1);
            for t in 0..tokens {
                let base = t * HY4_TOPK;
                for s in 0..HY4_TOPK {
                    let q = base + s;
                    let e = expert_ids[q];
                    if e >= 0 && (e as usize) < HY4_E && ps.cnt[e as usize] > 0 {
                        let eu = e as usize;
                        let p = ps.fill[eu];
                        ps.fill[eu] = p + 1;
                        ps.pair_tok[p] = t;
                        ps.pos_of[q] = p as i32;
                    }
                }
            }
        }
        for &eu in &ps.touched {
            ps.cnt[eu] = 0;
            ps.fill[eu] = 0;
        }

        if !fused_prefill {
            for a in 0..nact {
                sh.gdone[a].0.store(0, Ordering::Relaxed);
            }
            for c in 0..HY4_NUNIT {
                sh.dn_cc[c].0.store(0, Ordering::Relaxed);
            }
        }

        let tok_act_hi = if early_quant {
            sh.dec_tok_act_ptr()
        } else {
            ps.tok_act_hi.as_mut_ptr()
        };

        *sh.plan_ptrs.get() = FastPlanPtrs {
            job,
            fused_prefill,
            early_quant,
            tok_used: ps.tok_used.as_ptr(),
            tok_act_hi,
            tok_act_lo: ps.tok_act_lo.as_mut_ptr(),
            h2_act: ps.h2_act.as_mut_ptr(),
            y_buf: ps.y_buf.as_mut_ptr(),
            nact,
            act_e: ps.act_e.as_ptr(),
            act_o: ps.act_o.as_ptr(),
            act_n: ps.act_n.as_ptr(),
            pair_tok: ps.pair_tok.as_ptr(),
            pair_w: ps.pair_w.as_ptr(),
            pos_of: ps.pos_of.as_ptr(),
        };
    }
}

fn run_decode_deterministic(
    tid: usize,
    sh: &FastPoolShared,
    ptrs: &FastPlanPtrs,
    ws: &mut WorkerScratch,
    sense: &mut usize,
) {
    let job = ptrs.job;
    // SAFETY: job.arena stays valid for the duration of submit..wait_layer.
    let arena = unsafe { &*job.arena };
    let tokens = job.tokens;
    let layer = job.layer;
    let hi = job.hi;
    let pf_rows = job.pf_rows;
    let nact = ptrs.nact;

    if nact == 0 {
        for c in (tid..HY4_NUNIT).step_by(sh.n_threads) {
            for tl in 0..tokens {
                // SAFETY: each (tl, c) slice of HY4_RB floats is disjoint across threads.
                unsafe {
                    core::slice::from_raw_parts_mut(
                        job.z_out.add(tl * HY4_D + c * HY4_RB),
                        HY4_RB,
                    )
                    .fill(0.0);
                }
            }
        }
        sh.bar.wait(sense);
        return;
    }

    if !ptrs.early_quant {
        let q_total = tokens * 3;
        loop {
            let u = sh.q_ctr.0.fetch_add(1, Ordering::Relaxed);
            if u >= q_total {
                break;
            }
            let t = u / 3;
            let part = u % 3;
            // SAFETY: each (t, part) owns disjoint superblocks [part*2..part*2+2) in tok_act_hi[t].
            unsafe {
                if *ptrs.tok_used.add(t) {
                    let b_start = part * 8;
                    let b_end = b_start + 8;
                    let dst = ptrs.tok_act_hi.add(t);
                    match job.z {
                        ZPtr::F32(zp) => {
                            quantize_blocks_f32_hi_dispatch(
                                zp.add(t * HY4_D),
                                b_start,
                                b_end,
                                hi,
                                dst,
                            );
                        }
                        ZPtr::F16(zp) => {
                            quantize_blocks_f16_hi_dispatch(
                                zp.add(t * HY4_D),
                                b_start,
                                b_end,
                                hi,
                                dst,
                            );
                        }
                    }
                }
            }
        }
        sh.bar.wait(sense);
    }

    if decode_schedule_mode(nact, sh.n_threads) == DecodeScheduleMode::WholeExpert {
        if ws.h2_hi.len() < 8 {
            ws.h2_hi.resize(8, ActRow::default());
        }
        let tg = &mut ws.dec_tg[..];
        let tu = &mut ws.dec_tu[..];
        let xptrs = &mut ws.dec_xptrs;

        loop {
            let a = sh.flow_ctr.0.fetch_add(1, Ordering::Relaxed);
            if a >= nact {
                break;
            }
            // SAFETY: a < nact bounds act_e/act_o/act_n slices.
            let (eid, p0, m) = unsafe {
                (
                    *ptrs.act_e.add(a),
                    *ptrs.act_o.add(a),
                    *ptrs.act_n.add(a),
                )
            };
            let (meta, body) = arena.expert(layer, eid).unwrap();
            let row_b_gu = HY4_NSB * meta.gu_code.superblock_bytes();
            let row_b_dn = HY4_NSB * meta.dn_code.superblock_bytes();
            let wgu = &body[3072..];
            let wd = &body[meta.dn_off..meta.dn_off + HY4_D * row_b_dn];

            let mut g0 = 0usize;
            while g0 < m {
                let mg = (m - g0).min(8);
                for (i, xp) in xptrs[..mg].iter_mut().enumerate() {
                    // SAFETY: p0 + g0 + i < total_pairs and pair_tok points to valid token index < tokens.
                    let pt = unsafe { *ptrs.pair_tok.add(p0 + g0 + i) };
                    // SAFETY: tok_act_hi[pt] was quantized before the barrier.
                    *xp = unsafe { (*ptrs.tok_act_hi.add(pt)).as_ptrs() };
                }
                let sb_rows = 4 * HY4_RB;
                for sb in 0..HY4_NSB {
                    let b_base = sb * 4;
                    let wg = &wgu[sb * sb_rows * row_b_gu..(sb + 1) * sb_rows * row_b_gu];
                    let wu = &wgu[(HY4_D + sb * sb_rows) * row_b_gu
                        ..(HY4_D + (sb + 1) * sb_rows) * row_b_gu];
                    rows_gemm_decode_dispatch(
                        meta.gu_code,
                        wg,
                        sb_rows,
                        &xptrs[..mg],
                        &mut tg[..mg * sb_rows],
                        hi,
                        pf_rows,
                    );
                    rows_gemm_decode_dispatch(
                        meta.gu_code,
                        wu,
                        sb_rows,
                        &xptrs[..mg],
                        &mut tu[..mg * sb_rows],
                        hi,
                        pf_rows,
                    );

                    #[cfg(target_arch = "x86_64")]
                    if has_fast_avx512() {
                        // SAFETY: body starts with HY4_D fp16 scales and ws.h2_hi[..mg] is thread-local.
                        unsafe {
                            avx512::swiglu_quant_store_exact_batch_hi_strided(
                                tg.as_ptr(),
                                tu.as_ptr(),
                                sb_rows,
                                body.as_ptr() as *const u16,
                                ws.h2_hi.as_mut_ptr(),
                                mg,
                                b_base,
                                4,
                                hi,
                            );
                        }
                        continue;
                    }

                    for sub in 0..4 {
                        let b = b_base + sub;
                        let col_off = sub * HY4_RB;
                        let mut sq = [0.0f32; HY4_RB];
                        for i in 0..HY4_RB {
                            let off = (b * HY4_RB + i) * 2;
                            sq[i] = fp16_to_fp32(u16::from_le_bytes([body[off], body[off + 1]]));
                        }
                        for i in 0..mg {
                            let mut h = [0.0f32; HY4_RB];
                            let g_sl = &tg[i * sb_rows + col_off..i * sb_rows + col_off + HY4_RB];
                            let u_sl = &tu[i * sb_rows + col_off..i * sb_rows + col_off + HY4_RB];
                            for d in 0..HY4_RB {
                                h[d] = swiglu_scalar(g_sl[d], u_sl[d], sq[d]);
                            }
                            let mut blk = BlockQ8_1G64::default();
                            quantize_q8_1_g64_scalar(&h, core::slice::from_mut(&mut blk));
                            // SAFETY: ws.h2_hi[i] is thread-local.
                            unsafe {
                                let h2 = ws.h2_hi.as_mut_ptr().add(i);
                                if hi {
                                    let mut blk2 = BlockQ8_1G64::default();
                                    residual_blocks_q8_1(
                                        &h,
                                        core::slice::from_ref(&blk),
                                        core::slice::from_mut(&mut blk2),
                                    );
                                    store_block_scalar_hi_ptr(h2, b, &blk, Some(&blk2));
                                } else {
                                    store_block_scalar_hi_ptr(h2, b, &blk, None);
                                }
                            }
                        }
                    }
                }

                for (i, xp) in xptrs[..mg].iter_mut().enumerate() {
                    *xp = ws.h2_hi[i].as_ptrs();
                }
                // SAFETY: y_buf[(p0+g0)*HY4_D .. (p0+g0+mg)*HY4_D] is exclusively owned by expert a.
                unsafe {
                    rows_gemm_decode_strided_ptr_dispatch(
                        meta.dn_code,
                        wd,
                        HY4_D,
                        HY4_D,
                        &xptrs[..mg],
                        ptrs.y_buf.add((p0 + g0) * HY4_D),
                        hi,
                        pf_rows,
                    );
                }
                g0 += mg;
            }
        }
        sh.bar.wait(sense);

        for c in (tid..HY4_NUNIT).step_by(sh.n_threads) {
            let c_off = c * HY4_RB;
            for tl in 0..tokens {
                #[cfg(target_arch = "x86_64")]
                if has_fast_avx512() {
                    // SAFETY: bar.wait ensures all y_buf entries are written; z_out[tl*HY4_D + c_off .. +64] is exclusive to c.
                    unsafe {
                        avx512::reduce_topk_64_avx512(
                            ptrs.pos_of.add(tl * HY4_TOPK),
                            job.w.add(tl * HY4_TOPK),
                            ptrs.y_buf,
                            c_off,
                            job.z_out.add(tl * HY4_D + c_off),
                            HY4_TOPK,
                        );
                    }
                    continue;
                }
                let mut acc = [0.0f32; HY4_RB];
                for s in 0..HY4_TOPK {
                    // SAFETY: tl < tokens and s < HY4_TOPK stay within pos_of and w buffers.
                    let p = unsafe { *ptrs.pos_of.add(tl * HY4_TOPK + s) };
                    if p < 0 {
                        continue;
                    }
                    // SAFETY: w and y_buf indices are valid by construction.
                    unsafe {
                        let wt = *job.w.add(tl * HY4_TOPK + s);
                        let yp = ptrs.y_buf.add((p as usize) * HY4_D + c_off);
                        for i in 0..HY4_RB {
                            acc[i] += wt * *yp.add(i);
                        }
                    }
                }
                // SAFETY: z_out[tl*HY4_D + c_off .. +64] is exclusive to c.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        acc.as_ptr(),
                        job.z_out.add(tl * HY4_D + c_off),
                        HY4_RB,
                    );
                }
            }
        }
        sh.bar.wait(sense);
        return;
    }

    let (units_per_exp, blocks_per_unit) = if nact <= 5 && sh.n_threads >= 8 {
        (12usize, 2usize)
    } else {
        (HY4_NSB, 4usize)
    };
    let unit_rows = blocks_per_unit * HY4_RB;
    let g_units = nact * units_per_exp;
    let total_units = 2 * g_units;
    let tg = &mut ws.dec_tg[..];
    let tu = &mut ws.dec_tu[..];
    let xptrs = &mut ws.dec_xptrs;

    loop {
        let u = sh.flow_ctr.0.fetch_add(1, Ordering::Relaxed);
        if u >= total_units {
            break;
        }
        if u < g_units {
            let a = u / units_per_exp;
            let su = u % units_per_exp;
            let b_base = su * blocks_per_unit;
            // SAFETY: a < nact bounds act_e/act_o/act_n slices.
            let (eid, p0, m) = unsafe {
                (
                    *ptrs.act_e.add(a),
                    *ptrs.act_o.add(a),
                    *ptrs.act_n.add(a),
                )
            };
            let (meta, body) = arena.expert(layer, eid).unwrap();
            let row_b = HY4_NSB * meta.gu_code.superblock_bytes();
            let wgu = &body[3072..];
            let wg = &wgu[su * unit_rows * row_b..(su + 1) * unit_rows * row_b];
            let wu =
                &wgu[(HY4_D + su * unit_rows) * row_b..(HY4_D + (su + 1) * unit_rows) * row_b];

            let mut g0 = 0usize;
            while g0 < m {
                let mg = (m - g0).min(8);
                for (i, xp) in xptrs[..mg].iter_mut().enumerate() {
                    // SAFETY: p0 + g0 + i < total_pairs and pair_tok points to valid token index < tokens.
                    let pt = unsafe { *ptrs.pair_tok.add(p0 + g0 + i) };
                    // SAFETY: tok_act_hi[pt] was quantized before the barrier.
                    *xp = unsafe { (*ptrs.tok_act_hi.add(pt)).as_ptrs() };
                }
                rows_gemm_decode_dispatch(
                    meta.gu_code,
                    wg,
                    unit_rows,
                    &xptrs[..mg],
                    &mut tg[..mg * unit_rows],
                    hi,
                    pf_rows,
                );
                rows_gemm_decode_dispatch(
                    meta.gu_code,
                    wu,
                    unit_rows,
                    &xptrs[..mg],
                    &mut tu[..mg * unit_rows],
                    hi,
                    pf_rows,
                );

                #[cfg(target_arch = "x86_64")]
                if has_fast_avx512() {
                    // SAFETY: body starts with HY4_D fp16 scales and each (a, su) owns disjoint block ranges in h2_act[p0+g0..+mg].
                    unsafe {
                        avx512::swiglu_quant_store_exact_batch_hi_strided(
                            tg.as_ptr(),
                            tu.as_ptr(),
                            unit_rows,
                            body.as_ptr() as *const u16,
                            ptrs.h2_act.add(p0 + g0),
                            mg,
                            b_base,
                            blocks_per_unit,
                            hi,
                        );
                    }
                    g0 += mg;
                    continue;
                }

                for sub in 0..blocks_per_unit {
                    let b = b_base + sub;
                    let col_off = sub * HY4_RB;
                    let mut sq = [0.0f32; HY4_RB];
                    for i in 0..HY4_RB {
                        let off = (b * HY4_RB + i) * 2;
                        sq[i] = fp16_to_fp32(u16::from_le_bytes([body[off], body[off + 1]]));
                    }
                    for i in 0..mg {
                        let mut h = [0.0f32; HY4_RB];
                        let g_sl = &tg[i * unit_rows + col_off..i * unit_rows + col_off + HY4_RB];
                        let u_sl = &tu[i * unit_rows + col_off..i * unit_rows + col_off + HY4_RB];
                        for d in 0..HY4_RB {
                            h[d] = swiglu_scalar(g_sl[d], u_sl[d], sq[d]);
                        }
                        let mut blk = BlockQ8_1G64::default();
                        quantize_q8_1_g64_scalar(&h, core::slice::from_mut(&mut blk));
                        // SAFETY: h2_act[p0 + g0 + i] blocks [b_base..b_base+blocks_per_unit) are disjoint across all (a, su) units.
                        unsafe {
                            let h2 = ptrs.h2_act.add(p0 + g0 + i);
                            if hi {
                                let mut blk2 = BlockQ8_1G64::default();
                                residual_blocks_q8_1(
                                    &h,
                                    core::slice::from_ref(&blk),
                                    core::slice::from_mut(&mut blk2),
                                );
                                store_block_scalar_hi_ptr(h2, b, &blk, Some(&blk2));
                            } else {
                                store_block_scalar_hi_ptr(h2, b, &blk, None);
                            }
                        }
                    }
                }
                g0 += mg;
            }
            sh.gdone[a].0.fetch_add(1, Ordering::Release);
        } else {
            let v = u - g_units;
            let a = v / units_per_exp;
            let su = v % units_per_exp;
            let c_base = su * blocks_per_unit;
            let mut spins = 0u32;
            while sh.gdone[a].0.load(Ordering::Acquire) < units_per_exp {
                core::hint::spin_loop();
                spins = spins.wrapping_add(1);
                if (spins & 0xFFFF) == 0 {
                    thread::yield_now();
                }
            }
            // SAFETY: a < nact bounds act_e/act_o/act_n slices.
            let (eid, p0, m) = unsafe {
                (
                    *ptrs.act_e.add(a),
                    *ptrs.act_o.add(a),
                    *ptrs.act_n.add(a),
                )
            };
            let (meta, body) = arena.expert(layer, eid).unwrap();
            let row_b = HY4_NSB * meta.dn_code.superblock_bytes();
            let wd = &body
                [meta.dn_off + su * unit_rows * row_b..meta.dn_off + (su + 1) * unit_rows * row_b];

            let mut g0 = 0usize;
            while g0 < m {
                let mg = (m - g0).min(32);
                for (i, xp) in xptrs[..mg].iter_mut().enumerate() {
                    // SAFETY: gdone[a] Acquire ensures h2_act[p0+g0+i] is fully written.
                    *xp = unsafe { (*ptrs.h2_act.add(p0 + g0 + i)).as_ptrs() };
                }
                // SAFETY: y_buf columns [su*unit_rows .. (su+1)*unit_rows) for pairs [p0+g0 .. +mg) are exclusively owned by (a, su).
                unsafe {
                    rows_gemm_decode_strided_ptr_dispatch(
                        meta.dn_code,
                        wd,
                        unit_rows,
                        HY4_D,
                        &xptrs[..mg],
                        ptrs.y_buf.add((p0 + g0) * HY4_D + su * unit_rows),
                        hi,
                        pf_rows,
                    );
                }
                g0 += mg;
            }

            if sh.dn_cc[su].0.fetch_add(1, Ordering::AcqRel) == nact - 1 {
                for c in c_base..(c_base + blocks_per_unit) {
                    let c_off = c * HY4_RB;
                    for tl in 0..tokens {
                        #[cfg(target_arch = "x86_64")]
                        if has_fast_avx512() {
                            // SAFETY: dn_cc[su] AcqRel ensures all y_buf[*][c_off..c_off+64] are written; z_out slice is exclusive to su.
                            unsafe {
                                avx512::reduce_topk_64_avx512(
                                    ptrs.pos_of.add(tl * HY4_TOPK),
                                    job.w.add(tl * HY4_TOPK),
                                    ptrs.y_buf,
                                    c_off,
                                    job.z_out.add(tl * HY4_D + c_off),
                                    HY4_TOPK,
                                );
                            }
                            continue;
                        }
                        let mut acc = [0.0f32; HY4_RB];
                        for s in 0..HY4_TOPK {
                            // SAFETY: tl < tokens and s < HY4_TOPK stay within pos_of and w buffers.
                            let p = unsafe { *ptrs.pos_of.add(tl * HY4_TOPK + s) };
                            if p < 0 {
                                continue;
                            }
                            // SAFETY: w and y_buf indices are valid by construction.
                            unsafe {
                                let wt = *job.w.add(tl * HY4_TOPK + s);
                                let yp = ptrs.y_buf.add((p as usize) * HY4_D + c_off);
                                for i in 0..HY4_RB {
                                    acc[i] += wt * *yp.add(i);
                                }
                            }
                        }
                        // SAFETY: z_out[tl*HY4_D + c_off .. +64] is exclusively written by the thread completing dn_cc[su].
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                acc.as_ptr(),
                                job.z_out.add(tl * HY4_D + c_off),
                                HY4_RB,
                            );
                        }
                    }
                }
            }
        }
    }
    sh.bar.wait(sense);
}

fn run_fused_prefill(
    _tid: usize,
    sh: &FastPoolShared,
    ptrs: &FastPlanPtrs,
    ws: &mut WorkerScratch,
    sense: &mut usize,
) {
    let job = ptrs.job;
    // SAFETY: job.arena stays valid for the duration of submit..wait_layer.
    let arena = unsafe { &*job.arena };
    let tokens = job.tokens;
    let layer = job.layer;
    let hi = job.hi;
    let pf_rows = job.pf_rows;
    let nact = ptrs.nact;

    loop {
        let t0 = sh.q_ctr.0.fetch_add(8, Ordering::Relaxed);
        if t0 >= tokens {
            break;
        }
        let t1 = (t0 + 8).min(tokens);
        for t in t0..t1 {
            // SAFETY: each token range [t0..t1) is claimed by at most one worker.
            unsafe {
                core::slice::from_raw_parts_mut(job.z_out.add(t * HY4_D), HY4_D).fill(0.0);
                if *ptrs.tok_used.add(t) {
                    if hi {
                        let dst = ptrs.tok_act_hi.add(t);
                        match job.z {
                            ZPtr::F32(zp) => {
                                quantize_blocks_f32_hi_dispatch(
                                    zp.add(t * HY4_D),
                                    0,
                                    HY4_NB,
                                    true,
                                    dst,
                                );
                            }
                            ZPtr::F16(zp) => {
                                quantize_blocks_f16_hi_dispatch(
                                    zp.add(t * HY4_D),
                                    0,
                                    HY4_NB,
                                    true,
                                    dst,
                                );
                            }
                        }
                    } else {
                        let dst = &mut *ptrs.tok_act_lo.add(t);
                        match job.z {
                            ZPtr::F32(zp) => {
                                quantize_row_f32_lo_dispatch(zp.add(t * HY4_D), dst);
                            }
                            ZPtr::F16(zp) => {
                                quantize_row_f16_lo_dispatch(zp.add(t * HY4_D), dst);
                            }
                        }
                    }
                }
            }
        }
    }
    sh.bar.wait(sense);

    if nact == 0 {
        return;
    }

    loop {
        let a = sh.exp_ctr.0.fetch_add(1, Ordering::Relaxed);
        if a >= nact {
            break;
        }
        // SAFETY: a < nact bounds act_e/act_o/act_n slices.
        let (eid, p0, m) = unsafe {
            (
                *ptrs.act_e.add(a),
                *ptrs.act_o.add(a),
                *ptrs.act_n.add(a),
            )
        };
        let (meta, body) = arena.expert(layer, eid).unwrap();
        let gu_row_b = HY4_NSB * meta.gu_code.superblock_bytes();
        let dn_row_b = HY4_NSB * meta.dn_code.superblock_bytes();
        let wgu = &body[3072..];

        if ws.tg.len() < m * HY4_RB {
            ws.tg.resize(m * HY4_RB, 0.0);
            ws.tu.resize(m * HY4_RB, 0.0);
        }
        ws.ptrs.clear();
        ws.ptrs.reserve(m);
        for i in 0..m {
            // SAFETY: p0 + i < total_pairs and tok_act_*[pt] was quantized before the barrier.
            unsafe {
                let pt = *ptrs.pair_tok.add(p0 + i);
                if hi {
                    ws.ptrs.push((*ptrs.tok_act_hi.add(pt)).as_ptrs());
                } else {
                    ws.ptrs.push((*ptrs.tok_act_lo.add(pt)).as_ptrs());
                }
            }
        }

        if hi {
            if ws.h2_hi.len() < m {
                ws.h2_hi.resize(m, ActRow::default());
            }
        } else if ws.h2_lo.len() < m {
            ws.h2_lo.resize(m, FastActRowLo::default());
        }

        for b in 0..HY4_NUNIT {
            let wg = &wgu[b * HY4_RB * gu_row_b..(b + 1) * HY4_RB * gu_row_b];
            let wu = &wgu[(HY4_D + b * HY4_RB) * gu_row_b..(HY4_D + (b + 1) * HY4_RB) * gu_row_b];
            rows_gemm_fast_dispatch(
                meta.gu_code,
                wg,
                HY4_RB,
                &ws.ptrs[..m],
                &mut ws.tg[..m * HY4_RB],
                hi,
                pf_rows,
                &mut ws.unpacked,
            );
            rows_gemm_fast_dispatch(
                meta.gu_code,
                wu,
                HY4_RB,
                &ws.ptrs[..m],
                &mut ws.tu[..m * HY4_RB],
                hi,
                pf_rows,
                &mut ws.unpacked,
            );

            #[cfg(target_arch = "x86_64")]
            if has_fast_avx512() {
                // SAFETY: body[0..3072] holds HY4_D fp16 scales and ws.tg/ws.tu/ws.h2_* cover m items.
                unsafe {
                    let inv_sq = avx512::load_inv_sq_64_f16(
                        (body.as_ptr() as *const u16).add(b * HY4_RB),
                    );
                    if hi {
                        for i in 0..m {
                            avx512::swiglu_quant_store_hi_ptr(
                                ws.tg.as_ptr().add(i * HY4_RB),
                                ws.tu.as_ptr().add(i * HY4_RB),
                                &inv_sq,
                                &mut ws.h2_hi[i] as *mut ActRow,
                                b,
                                true,
                            );
                        }
                    } else {
                        for i in 0..m {
                            avx512::swiglu_quant_store_lo(
                                ws.tg.as_ptr().add(i * HY4_RB),
                                ws.tu.as_ptr().add(i * HY4_RB),
                                &inv_sq,
                                &mut ws.h2_lo[i],
                                b,
                            );
                        }
                    }
                }
                continue;
            }

            let mut sq = [0.0f32; HY4_RB];
            for i in 0..HY4_RB {
                let off = (b * HY4_RB + i) * 2;
                sq[i] = fp16_to_fp32(u16::from_le_bytes([body[off], body[off + 1]]));
            }
            for i in 0..m {
                let mut h = [0.0f32; HY4_RB];
                let g_sl = &ws.tg[i * HY4_RB..(i + 1) * HY4_RB];
                let u_sl = &ws.tu[i * HY4_RB..(i + 1) * HY4_RB];
                for d in 0..HY4_RB {
                    h[d] = swiglu_scalar(g_sl[d], u_sl[d], sq[d]);
                }
                let mut blk = BlockQ8_1G64::default();
                quantize_q8_1_g64_scalar(&h, core::slice::from_mut(&mut blk));
                if hi {
                    let mut blk2 = BlockQ8_1G64::default();
                    residual_blocks_q8_1(
                        &h,
                        core::slice::from_ref(&blk),
                        core::slice::from_mut(&mut blk2),
                    );
                    // SAFETY: ws.h2_hi[i] is exclusively owned by this worker.
                    unsafe {
                        store_block_scalar_hi_ptr(
                            &mut ws.h2_hi[i] as *mut ActRow,
                            b,
                            &blk,
                            Some(&blk2),
                        );
                    }
                } else {
                    store_block_scalar_lo(&mut ws.h2_lo[i], b, &blk);
                }
            }
        }

        ws.ptrs.clear();
        if hi {
            for row in &ws.h2_hi[..m] {
                ws.ptrs.push(row.as_ptrs());
            }
        } else {
            for row in &ws.h2_lo[..m] {
                ws.ptrs.push(row.as_ptrs());
            }
        }

        for c in 0..HY4_NUNIT {
            let wd = &body[meta.dn_off + c * HY4_RB * dn_row_b
                ..meta.dn_off + (c + 1) * HY4_RB * dn_row_b];
            rows_gemm_fast_dispatch(
                meta.dn_code,
                wd,
                HY4_RB,
                &ws.ptrs[..m],
                &mut ws.tg[..m * HY4_RB],
                hi,
                pf_rows,
                &mut ws.unpacked,
            );
            let c_off = c * HY4_RB;
            for i in 0..m {
                // SAFETY: p0 + i < total_pairs; tok < tokens; PadLock serializes writers to z_out[tok].
                unsafe {
                    let tok = *ptrs.pair_tok.add(p0 + i);
                    let wt = *ptrs.pair_w.add(p0 + i);
                    let lk = &sh.tok_locks[tok & (TOK_LOCK_BUCKETS - 1)];
                    lk.lock();
                    fma_accum_64_dispatch(
                        job.z_out.add(tok * HY4_D + c_off),
                        ws.tg.as_ptr().add(i * HY4_RB),
                        wt,
                    );
                    lk.unlock();
                }
            }
        }
    }
    sh.bar.wait(sense);
}
