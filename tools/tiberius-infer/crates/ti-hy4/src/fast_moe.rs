use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use ti_cpu::{
    build_pinned_cpu_mask, current_cpu_in_mask, detect_logical_cpus_ordered, detect_physical_cores,
    dot_sk_q8_1_row_scalar, dot_sk_r4_q8_1_row_scalar, fp16_to_fp32, fp32_to_fp16_bits,
    quantize_q8_1_g64_scalar, repack_sk_r4_to_row, repack_sk_row_to_r4, residual_blocks_q8_1,
    restore_pre_pin_affinity_for_helper_thread, ActPtrs, ActRow, ActSbLo, BlockQ8_1G64,
    ExpertArenaLayout, Hy4ExpertArena, MoePool, SkCode, ACT_SB_LO_STRIDE, ACT_SB_XD_OFF,
    ACT_SB_XDB_OFF, ACT_SB_XJ_OFF, ACT_SB_XJB_OFF, HY4_D, HY4_E, HY4_NB, HY4_TOPK,
};

const HY4_RB: usize = 64;
const HY4_NUNIT: usize = HY4_D / HY4_RB;
const HY4_NSB: usize = HY4_D / 256;
const DN_CHUNK: usize = 128;
const DN_CHUNKS: usize = HY4_D / DN_CHUNK;
const SWIGLU_LIMIT: f32 = 10.0;
const PREFILL_FUSED_MIN_TOKENS: usize = 257;
const COOP_DECODE_MIN_TOKENS: usize = 1;
const EARLY_QUANT_MAX_TOKENS: usize = 64;
const DEC_TOK_ACT_CAP: usize = 256;
const TOK_LOCK_BUCKETS: usize = 2048;
const ACT_SB_LO_TILE4_STRIDE: usize = 4 * ACT_SB_LO_STRIDE;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct ActSbLoTile4 {
    sb: [[ActSbLo; 4]; HY4_NSB],
}

impl Default for ActSbLoTile4 {
    fn default() -> Self {
        Self {
            sb: [[ActSbLo::default(); 4]; HY4_NSB],
        }
    }
}

const _: () = {
    assert!(core::mem::size_of::<ActSbLoTile4>() == HY4_NSB * ACT_SB_LO_TILE4_STRIDE);
};

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct UnpackedSb4 {
    planes: [[[u8; 64]; 4]; 4],
    effv4: [f32; 16],
    effh4: [f32; 16],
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
                effv4: [0.0; 16],
                effh4: [0.0; 16],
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
    sb: [ActSbLo; HY4_NSB],
}

impl Default for FastActRowLo {
    fn default() -> Self {
        Self {
            sb: [ActSbLo::default(); HY4_NSB],
        }
    }
}

#[inline]
fn null_act_ptrs() -> ActPtrs {
    ActPtrs::null()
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
    let dst = core::ptr::addr_of_mut!((*act).sb[sb]);
    let xj_base = core::ptr::addr_of_mut!((*dst).xj) as *mut i8;
    let xd_base = core::ptr::addr_of_mut!((*dst).xd) as *mut f32;
    let xs4_base = core::ptr::addr_of_mut!((*dst).xs4) as *mut f32;
    for k in 0..16 {
        for j in 0..4 {
            *xj_base.add(j * 64 + l * 16 + k) = b1.qs[4 * k + j];
        }
    }
    for o in 0..4 {
        *xd_base.add(l * 4 + o) = b1.d;
    }
    if let Some(q2) = b2 {
        let xjb_base = core::ptr::addr_of_mut!((*dst).xjb) as *mut i8;
        let xdb_base = core::ptr::addr_of_mut!((*dst).xdb) as *mut f32;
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
fn store_block_scalar_lo_sb(dst: &mut ActSbLo, l: usize, b1: &BlockQ8_1G64) {
    for k in 0..16 {
        for j in 0..4 {
            dst.xj[j][l * 16 + k] = b1.qs[4 * k + j];
        }
    }
    for o in 0..4 {
        dst.xd[l * 4 + o] = b1.d;
        dst.xs4[l * 4 + o] = 0.25 * b1.s;
    }
}

#[inline]
fn store_block_scalar_lo(act: &mut FastActRowLo, b: usize, b1: &BlockQ8_1G64) {
    store_block_scalar_lo_sb(&mut act.sb[b >> 2], b & 3, b1);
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
        // SAFETY: ActPtrs points to valid HY4_NSB-element AoS superblock activation arrays.
        unsafe {
            let base = a.sb_ptr(sb);
            let xj_s = &*(base.add(ACT_SB_XJ_OFF) as *const [[i8; 64]; 4]);
            let xd_s = &*(base.add(ACT_SB_XD_OFF) as *const [f32; 16]);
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
                let xjb_s = &*(base.add(ACT_SB_XJB_OFF) as *const [[i8; 64]; 4]);
                let xdb_s = &*(base.add(ACT_SB_XDB_OFF) as *const [f32; 16]);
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

    use ti_cpu::{
        fp32_to_fp16_bits, ActPtrs, ActRow, ActSbLo, SkCode, ACT_SB_XD_OFF, ACT_SB_XJ_OFF,
        ACT_SB_XS4_OFF, HY4_D, HY4_NB,
    };

    use super::{
        ActSbLoTile4, FastActRowLo, UnpackedBlock4, ACT_SB_LO_TILE4_STRIDE, HY4_NSB, SWIGLU_LIMIT,
    };

    const CODE_S2K: u8 = 2;
    const CODE_S3K: u8 = 3;
    const CODE_S4K: u8 = 4;
    const CODE_S5K: u8 = 5;
    const CODE_S6K: u8 = 6;
    const CODE_S8K: u8 = 8;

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
            CODE_S8K => 128.0,
            _ => 0.0,
        }
    }

    struct UnpackConsts {
        inv255: __m128,
        halfv4: __m512,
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
            inv255: _mm_set1_ps(1.0f32 / 255.0f32),
            halfv4: _mm512_set1_ps(4.0 * half_bias_c(CODE)),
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

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    #[inline]
    unsafe fn rcp14_nr1_ps(a: __m512, one: __m512) -> __m512 {
        let y0 = _mm512_rcp14_ps(a);
        let r = _mm512_fnmadd_ps(a, y0, one);
        _mm512_fmadd_ps(r, y0, y0)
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
        lane128: __m128i,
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

        let r = transpose_4x16_xmm(
            _mm512_cvtepi32_epi8(q0),
            _mm512_cvtepi32_epi8(q1),
            _mm512_cvtepi32_epi8(q2),
            _mm512_cvtepi32_epi8(q3),
            lane128,
        );

        let sb = b >> 2;
        let l = b & 3;
        let dst = core::ptr::addr_of_mut!((*act).sb[sb]);
        let xj_base = core::ptr::addr_of_mut!((*dst).xj) as *mut i8;
        let xd_base = core::ptr::addr_of_mut!((*dst).xd) as *mut f32;
        let xs4_base = core::ptr::addr_of_mut!((*dst).xs4) as *mut f32;
        _mm_store_si128(xj_base.add(l * 16) as *mut __m128i, r[0]);
        _mm_store_si128(xj_base.add(64 + l * 16) as *mut __m128i, r[1]);
        _mm_store_si128(xj_base.add(128 + l * 16) as *mut __m128i, r[2]);
        _mm_store_si128(xj_base.add(192 + l * 16) as *mut __m128i, r[3]);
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

            let rb = transpose_4x16_xmm(
                _mm512_cvtepi32_epi8(qb0),
                _mm512_cvtepi32_epi8(qb1),
                _mm512_cvtepi32_epi8(qb2),
                _mm512_cvtepi32_epi8(qb3),
                lane128,
            );

            let xjb_base = core::ptr::addr_of_mut!((*dst).xjb) as *mut i8;
            let xdb_base = core::ptr::addr_of_mut!((*dst).xdb) as *mut f32;
            _mm_store_si128(xjb_base.add(l * 16) as *mut __m128i, rb[0]);
            _mm_store_si128(xjb_base.add(64 + l * 16) as *mut __m128i, rb[1]);
            _mm_store_si128(xjb_base.add(128 + l * 16) as *mut __m128i, rb[2]);
            _mm_store_si128(xjb_base.add(192 + l * 16) as *mut __m128i, rb[3]);
            _mm_store_ps(xdb_base.add(l * 4), _mm_set1_ps(d2));
            _mm_store_ps(xs4_base.add(l * 4), _mm_set1_ps(0.25 * (s1 + s2)));
        } else {
            _mm_store_ps(xs4_base.add(l * 4), _mm_set1_ps(0.25 * s1));
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    #[inline]
    unsafe fn quant_store_64_vecs_lo_sb(
        v0: __m512,
        v1: __m512,
        v2: __m512,
        v3: __m512,
        dst: &mut ActSbLo,
        l: usize,
        lane128: __m128i,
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

        let r = transpose_4x16_xmm(
            _mm512_cvtepi32_epi8(q0),
            _mm512_cvtepi32_epi8(q1),
            _mm512_cvtepi32_epi8(q2),
            _mm512_cvtepi32_epi8(q3),
            lane128,
        );

        _mm_store_si128(dst.xj[0].as_mut_ptr().add(l * 16) as *mut __m128i, r[0]);
        _mm_store_si128(dst.xj[1].as_mut_ptr().add(l * 16) as *mut __m128i, r[1]);
        _mm_store_si128(dst.xj[2].as_mut_ptr().add(l * 16) as *mut __m128i, r[2]);
        _mm_store_si128(dst.xj[3].as_mut_ptr().add(l * 16) as *mut __m128i, r[3]);
        _mm_store_ps(dst.xd.as_mut_ptr().add(l * 4), _mm_set1_ps(d1));
        _mm_store_ps(dst.xs4.as_mut_ptr().add(l * 4), _mm_set1_ps(0.25 * s1));
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    pub(super) unsafe fn quantize_blocks_f32_hi(
        x: *const f32,
        b_start: usize,
        b_end: usize,
        hi: bool,
        out: *mut ActRow,
    ) {
        let lane128 = _mm_loadu_si128(TR_LANE_128.as_ptr() as *const __m128i);
        for b in b_start..b_end {
            let p = x.add(b * 64);
            let v0 = _mm512_loadu_ps(p);
            let v1 = _mm512_loadu_ps(p.add(16));
            let v2 = _mm512_loadu_ps(p.add(32));
            let v3 = _mm512_loadu_ps(p.add(48));
            quant_store_64_vecs_hi_ptr(v0, v1, v2, v3, out, b, hi, lane128);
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
        let lane128 = _mm_loadu_si128(TR_LANE_128.as_ptr() as *const __m128i);
        for b in b_start..b_end {
            let p = x.add(b * 64);
            let v0 = _mm512_cvtph_ps(_mm256_loadu_si256(p as *const __m256i));
            let v1 = _mm512_cvtph_ps(_mm256_loadu_si256(p.add(16) as *const __m256i));
            let v2 = _mm512_cvtph_ps(_mm256_loadu_si256(p.add(32) as *const __m256i));
            let v3 = _mm512_cvtph_ps(_mm256_loadu_si256(p.add(48) as *const __m256i));
            quant_store_64_vecs_hi_ptr(v0, v1, v2, v3, out, b, hi, lane128);
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    pub(super) unsafe fn quantize_row_f32_lo(x: *const f32, out: &mut FastActRowLo) {
        let lane128 = _mm_loadu_si128(TR_LANE_128.as_ptr() as *const __m128i);
        for b in 0..HY4_NB {
            let p = x.add(b * 64);
            let v0 = _mm512_loadu_ps(p);
            let v1 = _mm512_loadu_ps(p.add(16));
            let v2 = _mm512_loadu_ps(p.add(32));
            let v3 = _mm512_loadu_ps(p.add(48));
            quant_store_64_vecs_lo_sb(v0, v1, v2, v3, &mut out.sb[b >> 2], b & 3, lane128);
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    pub(super) unsafe fn quantize_row_f16_lo(x: *const u16, out: &mut FastActRowLo) {
        let lane128 = _mm_loadu_si128(TR_LANE_128.as_ptr() as *const __m128i);
        for b in 0..HY4_NB {
            let p = x.add(b * 64);
            let v0 = _mm512_cvtph_ps(_mm256_loadu_si256(p as *const __m256i));
            let v1 = _mm512_cvtph_ps(_mm256_loadu_si256(p.add(16) as *const __m256i));
            let v2 = _mm512_cvtph_ps(_mm256_loadu_si256(p.add(32) as *const __m256i));
            let v3 = _mm512_cvtph_ps(_mm256_loadu_si256(p.add(48) as *const __m256i));
            quant_store_64_vecs_lo_sb(v0, v1, v2, v3, &mut out.sb[b >> 2], b & 3, lane128);
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    #[inline]
    unsafe fn swiglu_16_core(gv: __m512, uv: __m512) -> __m512 {
        let lim_hi = _mm512_set1_ps(SWIGLU_LIMIT);
        let lim_lo = _mm512_set1_ps(-SWIGLU_LIMIT);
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
            rcp14_nr1_ps(sq[0], one),
            rcp14_nr1_ps(sq[1], one),
            rcp14_nr1_ps(sq[2], one),
            rcp14_nr1_ps(sq[3], one),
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
        let lane128 = _mm_loadu_si128(TR_LANE_128.as_ptr() as *const __m128i);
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
                quant_store_64_vecs_hi_ptr(h0, h1, h2, h3, h2_base.add(i), b, hi, lane128);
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
        let lane128 = _mm_loadu_si128(TR_LANE_128.as_ptr() as *const __m128i);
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
        quant_store_64_vecs_hi_ptr(h0, h1, h2, h3, act, b, hi, lane128);
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    pub(super) unsafe fn swiglu_quant_store_lo_sb(
        g: *const f32,
        u: *const f32,
        inv_sq: &[__m512; 4],
        dst: &mut ActSbLo,
        l: usize,
    ) {
        let lane128 = _mm_loadu_si128(TR_LANE_128.as_ptr() as *const __m128i);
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
        quant_store_64_vecs_lo_sb(h0, h1, h2, h3, dst, l, lane128);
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
    unsafe fn decode_blk_u4_fast(blk: *const u8, c: &UnpackConsts) -> __m128 {
        let dh = core::ptr::read_unaligned(blk as *const u16) as i32;
        let d4 = _mm_permute_ps::<0>(_mm_cvtph_ps(_mm_cvtsi32_si128(dh)));
        let u32v = core::ptr::read_unaligned(blk.add(2) as *const u32);
        let u_i32 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(u32v as i32));
        _mm_mul_ps(_mm_mul_ps(_mm_cvtepi32_ps(u_i32), c.inv255), d4)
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
    unsafe fn hsum4_i32_lanes(
        a0: __m512i,
        a1: __m512i,
        a2: __m512i,
        a3: __m512i,
    ) -> __m512i {
        let s01 = _mm512_add_epi32(
            _mm512_unpacklo_epi32(a0, a1),
            _mm512_unpackhi_epi32(a0, a1),
        );
        let s23 = _mm512_add_epi32(
            _mm512_unpacklo_epi32(a2, a3),
            _mm512_unpackhi_epi32(a2, a3),
        );
        _mm512_add_epi32(
            _mm512_unpacklo_epi64(s01, s23),
            _mm512_unpackhi_epi64(s01, s23),
        )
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
        for s in 0..HY4_NSB {
            let dst = &mut ub.sb[s];
            let mut u = [_mm_setzero_ps(); 4];
            for r in 0..4 {
                let blk = row0.add(r * rbytes + s * sb);
                u[r] = decode_blk_u4_fast(blk, c);
                let p = unpack_planes_fast::<CODE>(blk.add(6), c);
                _mm512_store_si512(dst.planes[0][r].as_mut_ptr() as *mut __m512i, p[0]);
                _mm512_store_si512(dst.planes[1][r].as_mut_ptr() as *mut __m512i, p[1]);
                _mm512_store_si512(dst.planes[2][r].as_mut_ptr() as *mut __m512i, p[2]);
                _mm512_store_si512(dst.planes[3][r].as_mut_ptr() as *mut __m512i, p[3]);
            }
            let t0 = _mm_unpacklo_ps(u[0], u[1]);
            let t1 = _mm_unpackhi_ps(u[0], u[1]);
            let t2 = _mm_unpacklo_ps(u[2], u[3]);
            let t3 = _mm_unpackhi_ps(u[2], u[3]);
            let c0 = _mm_movelh_ps(t0, t2);
            let c1 = _mm_movehl_ps(t2, t0);
            let c2 = _mm_movelh_ps(t1, t3);
            let c3 = _mm_movehl_ps(t3, t1);
            let lo256 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(c0), c1);
            let hi256 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(c2), c3);
            let ev4 = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(lo256), hi256);
            let eh4 = _mm512_mul_ps(ev4, c.halfv4);
            _mm512_store_ps(dst.effv4.as_mut_ptr(), ev4);
            _mm512_store_ps(dst.effh4.as_mut_ptr(), eh4);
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
    unsafe fn dot_unpacked_4r_m4_tiled_lo(
        ub: &UnpackedBlock4,
        tile: &ActSbLoTile4,
        out_base: *mut f32,
        out_stride: usize,
    ) {
        let mut facc = [_mm512_setzero_ps(); 4];
        for s in 0..HY4_NSB {
            let sb = &ub.sb[s];
            let tsb = &tile.sb[s];
            let mut acc = [[_mm512_setzero_si512(); 4]; 4];
            for j in 0..4 {
                let xv = [
                    _mm512_load_si512(tsb[0].xj[j].as_ptr() as *const __m512i),
                    _mm512_load_si512(tsb[1].xj[j].as_ptr() as *const __m512i),
                    _mm512_load_si512(tsb[2].xj[j].as_ptr() as *const __m512i),
                    _mm512_load_si512(tsb[3].xj[j].as_ptr() as *const __m512i),
                ];
                for r in 0..4 {
                    let pr = _mm512_load_si512(sb.planes[j][r].as_ptr() as *const __m512i);
                    for t in 0..4 {
                        acc[r][t] = _mm512_dpbusd_epi32(acc[r][t], pr, xv[t]);
                    }
                }
            }
            let effv4 = _mm512_load_ps(sb.effv4.as_ptr());
            for t in 0..4 {
                let sum4 = hsum4_i32_lanes(acc[0][t], acc[1][t], acc[2][t], acc[3][t]);
                let xd = _mm512_load_ps(tsb[t].xd.as_ptr());
                facc[t] =
                    _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum4), _mm512_mul_ps(effv4, xd), facc[t]);
            }
            let effh4 = _mm512_load_ps(sb.effh4.as_ptr());
            for t in 0..4 {
                let xs4 = _mm512_load_ps(tsb[t].xs4.as_ptr());
                facc[t] = _mm512_fnmadd_ps(effh4, xs4, facc[t]);
            }
        }
        for t in 0..4 {
            let a256 = _mm256_add_ps(
                _mm512_castps512_ps256(facc[t]),
                _mm512_extractf32x8_ps::<1>(facc[t]),
            );
            let v = _mm_add_ps(_mm256_castps256_ps128(a256), _mm256_extractf128_ps::<1>(a256));
            _mm_storeu_ps(out_base.add(t * out_stride), v);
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
    unsafe fn dot_unpacked_4r_m_lo<const M: usize>(
        ub: &UnpackedBlock4,
        xs: &[ActPtrs; M],
        out_base: *mut f32,
        out_stride: usize,
    ) {
        let stride = xs[0].sb_stride;
        let mut facc = [_mm512_setzero_ps(); M];
        let mut sb_ptrs = [core::ptr::null::<u8>(); M];
        for t in 0..M {
            sb_ptrs[t] = xs[t].base;
        }
        for s in 0..HY4_NSB {
            let sb = &ub.sb[s];
            let mut acc = [[_mm512_setzero_si512(); M]; 4];
            for j in 0..4 {
                let mut xv = [_mm512_setzero_si512(); M];
                for t in 0..M {
                    xv[t] = _mm512_load_si512(
                        sb_ptrs[t].add(ACT_SB_XJ_OFF + j * 64) as *const __m512i,
                    );
                }
                for r in 0..4 {
                    let pr = _mm512_load_si512(sb.planes[j][r].as_ptr() as *const __m512i);
                    for t in 0..M {
                        acc[r][t] = _mm512_dpbusd_epi32(acc[r][t], pr, xv[t]);
                    }
                }
            }
            let effv4 = _mm512_load_ps(sb.effv4.as_ptr());
            for t in 0..M {
                let sum4 = hsum4_i32_lanes(acc[0][t], acc[1][t], acc[2][t], acc[3][t]);
                let xd = _mm512_load_ps(sb_ptrs[t].add(ACT_SB_XD_OFF) as *const f32);
                facc[t] =
                    _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum4), _mm512_mul_ps(effv4, xd), facc[t]);
            }
            let effh4 = _mm512_load_ps(sb.effh4.as_ptr());
            for t in 0..M {
                let xs4 = _mm512_load_ps(sb_ptrs[t].add(ACT_SB_XS4_OFF) as *const f32);
                facc[t] = _mm512_fnmadd_ps(effh4, xs4, facc[t]);
            }
            for t in 0..M {
                sb_ptrs[t] = sb_ptrs[t].add(stride);
            }
        }
        for t in 0..M {
            let a256 = _mm256_add_ps(
                _mm512_castps512_ps256(facc[t]),
                _mm512_extractf32x8_ps::<1>(facc[t]),
            );
            let v = _mm_add_ps(_mm256_castps256_ps128(a256), _mm256_extractf128_ps::<1>(a256));
            _mm_storeu_ps(out_base.add(t * out_stride), v);
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    unsafe fn rows_unpacked_tiled_lo<const CODE: u8>(
        w: *const u8,
        nrows: usize,
        tiles: &[ActSbLoTile4],
        m: usize,
        out: *mut f32,
        pf_rows: usize,
        unpacked: &mut [UnpackedBlock4],
    ) {
        let rbytes = HY4_NSB * sb_bytes_c(CODE);
        let c = load_unpack_consts::<CODE>();
        let n4 = nrows / 4;
        let full_tiles = m >> 2;
        let rem = m & 3;
        debug_assert!(!unpacked.is_empty());

        let pf_step = pf_rows.max(4);
        let ub = &mut unpacked[0];
        for b4 in 0..n4 {
            let r = b4 * 4;
            unpack_4rows_to_l2::<CODE>(w.add(r * rbytes), rbytes, ub, &c);
            if pf_rows > 0 && r + pf_step < nrows {
                let pf_r = r + pf_step;
                let pp = w.add(pf_r * rbytes);
                let pf_end = ((nrows - pf_r).min(4)) * rbytes;
                let mut o = 0usize;
                while o < pf_end {
                    _mm_prefetch(pp.add(o) as *const i8, _MM_HINT_T1);
                    o += 64;
                }
            }
            let out_col = out.add(r);
            for tile_idx in 0..full_tiles {
                dot_unpacked_4r_m4_tiled_lo(
                    ub,
                    &tiles[tile_idx],
                    out_col.add((tile_idx << 2) * nrows),
                    nrows,
                );
            }
            if rem > 0 {
                let tail_tile = &tiles[full_tiles];
                let g0 = full_tiles << 2;
                match rem {
                    3 => {
                        let arr = [
                            ActPtrs {
                                base: &tail_tile.sb[0][0] as *const ActSbLo as *const u8,
                                sb_stride: ACT_SB_LO_TILE4_STRIDE,
                            },
                            ActPtrs {
                                base: &tail_tile.sb[0][1] as *const ActSbLo as *const u8,
                                sb_stride: ACT_SB_LO_TILE4_STRIDE,
                            },
                            ActPtrs {
                                base: &tail_tile.sb[0][2] as *const ActSbLo as *const u8,
                                sb_stride: ACT_SB_LO_TILE4_STRIDE,
                            },
                        ];
                        dot_unpacked_4r_m_lo::<3>(ub, &arr, out_col.add(g0 * nrows), nrows);
                    }
                    2 => {
                        let arr = [
                            ActPtrs {
                                base: &tail_tile.sb[0][0] as *const ActSbLo as *const u8,
                                sb_stride: ACT_SB_LO_TILE4_STRIDE,
                            },
                            ActPtrs {
                                base: &tail_tile.sb[0][1] as *const ActSbLo as *const u8,
                                sb_stride: ACT_SB_LO_TILE4_STRIDE,
                            },
                        ];
                        dot_unpacked_4r_m_lo::<2>(ub, &arr, out_col.add(g0 * nrows), nrows);
                    }
                    1 => {
                        let arr = [ActPtrs {
                            base: &tail_tile.sb[0][0] as *const ActSbLo as *const u8,
                            sb_stride: ACT_SB_LO_TILE4_STRIDE,
                        }];
                        dot_unpacked_4r_m_lo::<1>(ub, &arr, out_col.add(g0 * nrows), nrows);
                    }
                    _ => {}
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn rows_gemm_unpacked_tiled_lo_avx512(
        code: SkCode,
        w: &[u8],
        nrows: usize,
        tiles: &[ActSbLoTile4],
        m: usize,
        out: &mut [f32],
        pf_rows: usize,
        unpacked: &mut [UnpackedBlock4],
    ) {
        if m == 0 || nrows == 0 {
            return;
        }
        macro_rules! disp_code {
            ($code:expr) => {
                rows_unpacked_tiled_lo::<$code>(
                    w.as_ptr(),
                    nrows,
                    tiles,
                    m,
                    out.as_mut_ptr(),
                    pf_rows,
                    unpacked,
                )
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
    unsafe fn decode_r4_ev4_fast(quad: *const u8, inv255_512: __m512) -> __m512 {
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
    unsafe fn unpack_r4_row_planes_fast<const CODE: u8, const K: usize>(
        quad: *const u8,
        c: &UnpackConsts,
    ) -> [__m512i; 4] {
        match CODE {
            CODE_S2K => {
                let w = _mm512_loadu_si512(quad.add(24 + K * 64) as *const __m512i);
                [
                    _mm512_and_si512(w, c.m3),
                    _mm512_and_si512(_mm512_srli_epi16::<2>(w), c.m3),
                    _mm512_and_si512(_mm512_srli_epi16::<4>(w), c.m3),
                    _mm512_and_si512(_mm512_srli_epi16::<6>(w), c.m3),
                ]
            }
            CODE_S3K => {
                let w = _mm512_loadu_si512(quad.add(24 + K * 64) as *const __m512i);
                let hi_v = _mm512_set1_epi8(4);
                let mp = quad.add(280 + K * 32) as *const u64;
                let m0 = core::ptr::read_unaligned(mp);
                let m1 = core::ptr::read_unaligned(mp.add(1));
                let m2 = core::ptr::read_unaligned(mp.add(2));
                let m3k = core::ptr::read_unaligned(mp.add(3));
                let p0 = _mm512_and_si512(w, c.m3);
                let p1 = _mm512_and_si512(_mm512_srli_epi16::<2>(w), c.m3);
                let p2 = _mm512_and_si512(_mm512_srli_epi16::<4>(w), c.m3);
                let p3 = _mm512_and_si512(_mm512_srli_epi16::<6>(w), c.m3);
                [
                    _mm512_mask_add_epi8(p0, m0, p0, hi_v),
                    _mm512_mask_add_epi8(p1, m1, p1, hi_v),
                    _mm512_mask_add_epi8(p2, m2, p2, hi_v),
                    _mm512_mask_add_epi8(p3, m3k, p3, hi_v),
                ]
            }
            CODE_S4K => {
                let v01 = _mm512_loadu_si512(quad.add(24 + K * 128) as *const __m512i);
                let v23 = _mm512_loadu_si512(quad.add(24 + K * 128 + 64) as *const __m512i);
                [
                    _mm512_and_si512(v01, c.m15),
                    _mm512_and_si512(_mm512_srli_epi16::<4>(v01), c.m15),
                    _mm512_and_si512(v23, c.m15),
                    _mm512_and_si512(_mm512_srli_epi16::<4>(v23), c.m15),
                ]
            }
            CODE_S5K => {
                let v01 = _mm512_loadu_si512(quad.add(24 + K * 128) as *const __m512i);
                let v23 = _mm512_loadu_si512(quad.add(24 + K * 128 + 64) as *const __m512i);
                let hi_v = _mm512_set1_epi8(16);
                let mp = quad.add(536 + K * 32) as *const u64;
                let m0 = core::ptr::read_unaligned(mp);
                let m1 = core::ptr::read_unaligned(mp.add(1));
                let m2 = core::ptr::read_unaligned(mp.add(2));
                let m3k = core::ptr::read_unaligned(mp.add(3));
                let p0 = _mm512_and_si512(v01, c.m15);
                let p1 = _mm512_and_si512(_mm512_srli_epi16::<4>(v01), c.m15);
                let p2 = _mm512_and_si512(v23, c.m15);
                let p3 = _mm512_and_si512(_mm512_srli_epi16::<4>(v23), c.m15);
                [
                    _mm512_mask_add_epi8(p0, m0, p0, hi_v),
                    _mm512_mask_add_epi8(p1, m1, p1, hi_v),
                    _mm512_mask_add_epi8(p2, m2, p2, hi_v),
                    _mm512_mask_add_epi8(p3, m3k, p3, hi_v),
                ]
            }
            CODE_S6K => {
                let v01 = _mm512_loadu_si512(quad.add(24 + K * 128) as *const __m512i);
                let v23 = _mm512_loadu_si512(quad.add(24 + K * 128 + 64) as *const __m512i);
                let w6 = _mm512_loadu_si512(quad.add(536 + K * 64) as *const __m512i);
                let p0 = _mm512_and_si512(v01, c.m15);
                let p1 = _mm512_and_si512(_mm512_srli_epi16::<4>(v01), c.m15);
                let p2 = _mm512_and_si512(v23, c.m15);
                let p3 = _mm512_and_si512(_mm512_srli_epi16::<4>(v23), c.m15);
                [
                    _mm512_ternarylogic_epi32::<0xF8>(p0, _mm512_slli_epi16::<4>(w6), c.m30),
                    _mm512_ternarylogic_epi32::<0xF8>(p1, _mm512_slli_epi16::<2>(w6), c.m30),
                    _mm512_ternarylogic_epi32::<0xF8>(p2, w6, c.m30),
                    _mm512_ternarylogic_epi32::<0xF8>(p3, _mm512_srli_epi16::<2>(w6), c.m30),
                ]
            }
            _ => [
                _mm512_loadu_si512(quad.add(24 + K * 64) as *const __m512i),
                _mm512_loadu_si512(quad.add(24 + (4 + K) * 64) as *const __m512i),
                _mm512_loadu_si512(quad.add(24 + (8 + K) * 64) as *const __m512i),
                _mm512_loadu_si512(quad.add(24 + (12 + K) * 64) as *const __m512i),
            ],
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    #[inline]
    unsafe fn unpack_4rows_to_l2_r4<const CODE: u8>(
        quad0: *const u8,
        ub: &mut UnpackedBlock4,
        c: &UnpackConsts,
    ) {
        let sb8_b = 8 * sb_bytes_c(CODE);
        let inv255_512 = _mm512_set1_ps(1.0f32 / 255.0f32);
        for s in 0..HY4_NSB {
            let quad = quad0.add(s * sb8_b);
            let dst = &mut ub.sb[s];
            let ev4 = decode_r4_ev4_fast(quad, inv255_512);
            let eh4 = _mm512_mul_ps(ev4, c.halfv4);
            _mm512_store_ps(dst.effv4.as_mut_ptr(), ev4);
            _mm512_store_ps(dst.effh4.as_mut_ptr(), eh4);
            macro_rules! store_k {
                ($k:expr) => {{
                    let p = unpack_r4_row_planes_fast::<CODE, $k>(quad, c);
                    _mm512_store_si512(dst.planes[0][$k].as_mut_ptr() as *mut __m512i, p[0]);
                    _mm512_store_si512(dst.planes[1][$k].as_mut_ptr() as *mut __m512i, p[1]);
                    _mm512_store_si512(dst.planes[2][$k].as_mut_ptr() as *mut __m512i, p[2]);
                    _mm512_store_si512(dst.planes[3][$k].as_mut_ptr() as *mut __m512i, p[3]);
                }};
            }
            store_k!(0);
            store_k!(1);
            store_k!(2);
            store_k!(3);
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    unsafe fn rows_unpacked_tiled_lo_r4<const CODE: u8>(
        w: *const u8,
        nrows: usize,
        tiles: &[ActSbLoTile4],
        m: usize,
        out: *mut f32,
        pf_rows: usize,
        unpacked: &mut [UnpackedBlock4],
    ) {
        let sb_b = sb_bytes_c(CODE);
        let quad_b = 4 * sb_b;
        let sb8_b = 8 * sb_b;
        let tile_b = HY4_NSB * sb8_b;
        let c = load_unpack_consts::<CODE>();
        let n_tiles = nrows / 8;
        let full_tiles = m >> 2;
        let rem = m & 3;
        debug_assert!(!unpacked.is_empty());

        let pf_tiles = if pf_rows > 0 {
            pf_rows.div_ceil(8).max(1)
        } else {
            0
        };
        let ub = &mut unpacked[0];

        for t8 in 0..n_tiles {
            let tile_ptr = w.add(t8 * tile_b);
            let has_pf = pf_tiles > 0 && t8 + pf_tiles < n_tiles;
            let pf_base = if has_pf {
                w.add((t8 + pf_tiles) * tile_b)
            } else {
                core::ptr::null()
            };
            for q in 0..2usize {
                let r = t8 * 8 + q * 4;
                let quad0 = tile_ptr.add(q * quad_b);
                unpack_4rows_to_l2_r4::<CODE>(quad0, ub, &c);
                if has_pf {
                    let half = tile_b >> 1;
                    let pp = pf_base.add(q * half);
                    let mut o = 0usize;
                    while o < half {
                        _mm_prefetch(pp.add(o) as *const i8, _MM_HINT_T1);
                        o += 64;
                    }
                }
                let out_col = out.add(r);
                for tile_idx in 0..full_tiles {
                    dot_unpacked_4r_m4_tiled_lo(
                        ub,
                        &tiles[tile_idx],
                        out_col.add((tile_idx << 2) * nrows),
                        nrows,
                    );
                }
                if rem > 0 {
                    let tail_tile = &tiles[full_tiles];
                    let g0 = full_tiles << 2;
                    match rem {
                        3 => {
                            let arr = [
                                ActPtrs {
                                    base: &tail_tile.sb[0][0] as *const ActSbLo as *const u8,
                                    sb_stride: ACT_SB_LO_TILE4_STRIDE,
                                },
                                ActPtrs {
                                    base: &tail_tile.sb[0][1] as *const ActSbLo as *const u8,
                                    sb_stride: ACT_SB_LO_TILE4_STRIDE,
                                },
                                ActPtrs {
                                    base: &tail_tile.sb[0][2] as *const ActSbLo as *const u8,
                                    sb_stride: ACT_SB_LO_TILE4_STRIDE,
                                },
                            ];
                            dot_unpacked_4r_m_lo::<3>(ub, &arr, out_col.add(g0 * nrows), nrows);
                        }
                        2 => {
                            let arr = [
                                ActPtrs {
                                    base: &tail_tile.sb[0][0] as *const ActSbLo as *const u8,
                                    sb_stride: ACT_SB_LO_TILE4_STRIDE,
                                },
                                ActPtrs {
                                    base: &tail_tile.sb[0][1] as *const ActSbLo as *const u8,
                                    sb_stride: ACT_SB_LO_TILE4_STRIDE,
                                },
                            ];
                            dot_unpacked_4r_m_lo::<2>(ub, &arr, out_col.add(g0 * nrows), nrows);
                        }
                        1 => {
                            let arr = [ActPtrs {
                                base: &tail_tile.sb[0][0] as *const ActSbLo as *const u8,
                                sb_stride: ACT_SB_LO_TILE4_STRIDE,
                            }];
                            dot_unpacked_4r_m_lo::<1>(ub, &arr, out_col.add(g0 * nrows), nrows);
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn rows_gemm_unpacked_tiled_lo_r4_avx512(
        code: SkCode,
        w: &[u8],
        nrows: usize,
        tiles: &[ActSbLoTile4],
        m: usize,
        out: &mut [f32],
        pf_rows: usize,
        unpacked: &mut [UnpackedBlock4],
    ) {
        if m == 0 || nrows == 0 {
            return;
        }
        macro_rules! disp_code {
            ($code:expr) => {
                rows_unpacked_tiled_lo_r4::<$code>(
                    w.as_ptr(),
                    nrows,
                    tiles,
                    m,
                    out.as_mut_ptr(),
                    pf_rows,
                    unpacked,
                )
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
    pub(super) unsafe fn convert_f32_to_f16_row(src: *const f32, dst: *mut u16, n: usize) {
        let mut off = 0usize;
        while off + 64 <= n {
            let h0 = _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm512_loadu_ps(src.add(off)));
            let h1 =
                _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm512_loadu_ps(src.add(off + 16)));
            let h2 =
                _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm512_loadu_ps(src.add(off + 32)));
            let h3 =
                _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm512_loadu_ps(src.add(off + 48)));
            _mm256_storeu_si256(dst.add(off) as *mut __m256i, h0);
            _mm256_storeu_si256(dst.add(off + 16) as *mut __m256i, h1);
            _mm256_storeu_si256(dst.add(off + 32) as *mut __m256i, h2);
            _mm256_storeu_si256(dst.add(off + 48) as *mut __m256i, h3);
            off += 64;
        }
        while off < n {
            *dst.add(off) = fp32_to_fp16_bits(*src.add(off));
            off += 1;
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    #[inline]
    pub(super) unsafe fn prefetch_l2_range(p: *const u8, bytes: usize) {
        let lim = bytes.min(2048);
        let mut o = 0usize;
        while o < lim {
            _mm_prefetch(p.add(o) as *const i8, _MM_HINT_T1);
            o += 64;
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    pub(super) unsafe fn fma_accum_chunk(dst: *mut f32, src: *const f32, n: usize, wt: f32) {
        let vw = _mm512_set1_ps(wt);
        let mut off = 0usize;
        while off < n {
            let d0 = _mm512_loadu_ps(dst.add(off));
            let d1 = _mm512_loadu_ps(dst.add(off + 16));
            let d2 = _mm512_loadu_ps(dst.add(off + 32));
            let d3 = _mm512_loadu_ps(dst.add(off + 48));
            let s0 = _mm512_loadu_ps(src.add(off));
            let s1 = _mm512_loadu_ps(src.add(off + 16));
            let s2 = _mm512_loadu_ps(src.add(off + 32));
            let s3 = _mm512_loadu_ps(src.add(off + 48));
            _mm512_storeu_ps(dst.add(off), _mm512_fmadd_ps(vw, s0, d0));
            _mm512_storeu_ps(dst.add(off + 16), _mm512_fmadd_ps(vw, s1, d1));
            _mm512_storeu_ps(dst.add(off + 32), _mm512_fmadd_ps(vw, s2, d2));
            _mm512_storeu_ps(dst.add(off + 48), _mm512_fmadd_ps(vw, s3, d3));
            off += 64;
        }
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

    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,f16c")]
    pub(super) unsafe fn reduce_topk_128_avx512(
        pos_row: *const i32,
        w_row: *const f32,
        y_base: *const f32,
        y_stride: usize,
        dst: *mut f32,
        topk: usize,
    ) {
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        let mut a4 = _mm512_setzero_ps();
        let mut a5 = _mm512_setzero_ps();
        let mut a6 = _mm512_setzero_ps();
        let mut a7 = _mm512_setzero_ps();
        for s in 0..topk {
            let p = *pos_row.add(s);
            if p < 0 {
                continue;
            }
            let vw = _mm512_set1_ps(*w_row.add(s));
            let yp = y_base.add((p as usize) * y_stride);
            a0 = _mm512_add_ps(a0, _mm512_mul_ps(vw, _mm512_loadu_ps(yp)));
            a1 = _mm512_add_ps(a1, _mm512_mul_ps(vw, _mm512_loadu_ps(yp.add(16))));
            a2 = _mm512_add_ps(a2, _mm512_mul_ps(vw, _mm512_loadu_ps(yp.add(32))));
            a3 = _mm512_add_ps(a3, _mm512_mul_ps(vw, _mm512_loadu_ps(yp.add(48))));
            a4 = _mm512_add_ps(a4, _mm512_mul_ps(vw, _mm512_loadu_ps(yp.add(64))));
            a5 = _mm512_add_ps(a5, _mm512_mul_ps(vw, _mm512_loadu_ps(yp.add(80))));
            a6 = _mm512_add_ps(a6, _mm512_mul_ps(vw, _mm512_loadu_ps(yp.add(96))));
            a7 = _mm512_add_ps(a7, _mm512_mul_ps(vw, _mm512_loadu_ps(yp.add(112))));
        }
        _mm512_storeu_ps(dst, a0);
        _mm512_storeu_ps(dst.add(16), a1);
        _mm512_storeu_ps(dst.add(32), a2);
        _mm512_storeu_ps(dst.add(48), a3);
        _mm512_storeu_ps(dst.add(64), a4);
        _mm512_storeu_ps(dst.add(80), a5);
        _mm512_storeu_ps(dst.add(96), a6);
        _mm512_storeu_ps(dst.add(112), a7);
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
    layout: ExpertArenaLayout,
    w: &[u8],
    nrows: usize,
    out_stride: usize,
    xs: &[ActPtrs],
    out: *mut f32,
    hi: bool,
    pf_rows: usize,
) {
    let eff_layout = code.effective_layout(layout);
    #[cfg(target_arch = "x86_64")]
    {
        if has_fast_avx512() {
            if eff_layout == ExpertArenaLayout::InterleavedR4 {
                ti_cpu::avx512_sk::rows_gemm_ptrs_raw_r4_avx512(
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
            } else {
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
            }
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
            *out.add(ti * out_stride + r) = if eff_layout == ExpertArenaLayout::InterleavedR4 {
                dot_sk_r4_q8_1_row_scalar(w, code, HY4_NSB, r, &q1, if hi { Some(&q2) } else { None })
            } else {
                let row = &w[r * rbytes..(r + 1) * rbytes];
                dot_sk_q8_1_row_scalar(row, code, &q1, if hi { Some(&q2) } else { None })
            };
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn rows_gemm_decode_dispatch(
    code: SkCode,
    layout: ExpertArenaLayout,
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
            layout,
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
fn rows_gemm_fast_tiled_lo_dispatch(
    code: SkCode,
    layout: ExpertArenaLayout,
    w: &[u8],
    nrows: usize,
    tiles: &[ActSbLoTile4],
    m: usize,
    out: &mut [f32],
    pf_rows: usize,
    unpacked: &mut [UnpackedBlock4],
    fallback_ptrs: &mut Vec<ActPtrs>,
) {
    let eff_layout = code.effective_layout(layout);
    #[cfg(target_arch = "x86_64")]
    {
        if has_fast_avx512() && m >= 5 && code.supports_r4() {
            if eff_layout == ExpertArenaLayout::InterleavedR4 && (nrows & 7) == 0 {
                // SAFETY: has_fast_avx512 verified, w covers nrows*HY4_NSB*sb in R4, tiles covers m.div_ceil(4), out covers m*nrows.
                unsafe {
                    avx512::rows_gemm_unpacked_tiled_lo_r4_avx512(
                        code, w, nrows, tiles, m, out, pf_rows, unpacked,
                    );
                }
                return;
            } else if eff_layout == ExpertArenaLayout::RowMajor && (nrows & 3) == 0 {
                // SAFETY: has_fast_avx512 verified, w covers nrows*HY4_NSB*sb, tiles covers m.div_ceil(4) tiles, and out covers m*nrows.
                unsafe {
                    avx512::rows_gemm_unpacked_tiled_lo_avx512(
                        code, w, nrows, tiles, m, out, pf_rows, unpacked,
                    );
                }
                return;
            }
        }
    }
    let _ = unpacked;
    fallback_ptrs.clear();
    fallback_ptrs.reserve(m);
    for i in 0..m {
        fallback_ptrs.push(ActPtrs {
            base: &tiles[i >> 2].sb[0][i & 3] as *const ActSbLo as *const u8,
            sb_stride: ACT_SB_LO_TILE4_STRIDE,
        });
    }
    rows_gemm_decode_dispatch(
        code,
        eff_layout,
        w,
        nrows,
        &fallback_ptrs[..m],
        out,
        false,
        pf_rows,
    );
}

#[inline]
unsafe fn convert_f32_to_f16_row_dispatch(src: *const f32, dst: *mut u16, n: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_fast_avx512() {
            avx512::convert_f32_to_f16_row(src, dst, n);
            return;
        }
    }
    for i in 0..n {
        *dst.add(i) = fp32_to_fp16_bits(*src.add(i));
    }
}

#[inline]
fn prefetch_l2_dispatch(p: *const u8, bytes: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_fast_avx512() {
            // SAFETY: has_fast_avx512 verified and x86 _mm_prefetch is a non-faulting hint bounded by bytes.
            unsafe {
                avx512::prefetch_l2_range(p, bytes);
            }
            return;
        }
    }
    let _ = (p, bytes);
}

#[inline]
fn fma_accum_chunk_dispatch(dst: *mut f32, src: *const f32, n: usize, wt: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_fast_avx512() {
            // SAFETY: has_fast_avx512 verified and dst/src cover n (multiple of 64) valid f32 elements.
            unsafe {
                avx512::fma_accum_chunk(dst, src, n, wt);
            }
            return;
        }
    }
    // SAFETY: caller guarantees dst and src point to n valid f32 elements.
    unsafe {
        for i in 0..n {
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
enum ZOutPtr {
    F32(*mut f32),
    F16(*mut u16),
}

// SAFETY: pointers in ZOutPtr are exclusively owned output buffers synchronized by submit/wait_layer.
unsafe impl Send for ZOutPtr {}
// SAFETY: pointers in ZOutPtr are exclusively owned output buffers synchronized by submit/wait_layer.
unsafe impl Sync for ZOutPtr {}

#[derive(Clone, Copy)]
struct FastJob {
    arena: *const Hy4ExpertArena,
    layer: usize,
    tokens: usize,
    z: ZPtr,
    idx: *const i32,
    w: *const f32,
    z_out: ZOutPtr,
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
    z_out_f32: *mut f32,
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
                z_out: ZOutPtr::F32(core::ptr::null_mut()),
                hi: false,
                pf_rows: 2,
            },
            z_out_f32: core::ptr::null_mut(),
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
    z_out_f32: Vec<f32>,
    act_e: Vec<usize>,
    act_o: Vec<usize>,
    act_n: Vec<usize>,
    pair_tok: Vec<usize>,
    pair_w: Vec<f32>,
    pos_of: Vec<i32>,
    cnt: [usize; HY4_E],
    fill: [usize; HY4_E],
    touched: Vec<usize>,
    order: Vec<(usize, usize, usize)>,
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
            z_out_f32: Vec::new(),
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

    fn ensure_capacity(&mut self, tokens: usize, fused_prefill: bool, hi: bool, f16_out: bool) {
        let max_pairs = tokens * HY4_TOPK;
        if self.tok_used.len() < tokens {
            self.tok_used.resize(tokens, false);
        }
        if f16_out {
            let need = tokens * HY4_D;
            if self.z_out_f32.len() < need {
                self.z_out_f32.resize(need, 0.0);
            }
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
    x_tiled: Vec<ActSbLoTile4>,
    h2_tiled: Vec<ActSbLoTile4>,
    h2_hi: Vec<ActRow>,
    tg: Vec<f32>,
    tu: Vec<f32>,
    ptrs: Vec<ActPtrs>,
    unpacked: Vec<UnpackedBlock4>,
}

impl WorkerScratch {
    fn new() -> Self {
        Self {
            dec_tg: vec![0.0; 32 * 4 * HY4_RB],
            dec_tu: vec![0.0; 32 * 4 * HY4_RB],
            dec_xptrs: [null_act_ptrs(); 32],
            x_tiled: Vec::new(),
            h2_tiled: Vec::new(),
            h2_hi: Vec::new(),
            tg: Vec::new(),
            tu: Vec::new(),
            ptrs: Vec::with_capacity(64),
            unpacked: vec![UnpackedBlock4::default(); 1],
        }
    }
}

// SAFETY: WorkerScratch raw pointers are transient per-expert scratch cleared before use and access is serialized by Mutex.
unsafe impl Send for WorkerScratch {}

#[inline]
fn claim_unit_below(ctr: &AtomicUsize, limit: usize) -> Option<usize> {
    let mut cur = ctr.load(Ordering::Relaxed);
    while cur < limit {
        match ctr.compare_exchange_weak(cur, cur + 1, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Some(cur),
            Err(next) => cur = next,
        }
    }
    None
}

#[inline]
fn superblock_decode_plan(nact: usize, n_threads: usize) -> (usize, usize, usize) {
    let (s1_units, s1_blocks) = if nact <= 12 && n_threads >= 8 {
        (12usize, 2usize)
    } else {
        (HY4_NSB, 4usize)
    };
    let s2_units = if n_threads >= 8 && s1_units == DN_CHUNKS {
        DN_CHUNKS
    } else {
        HY4_NSB
    };
    (s1_units, s1_blocks, s2_units)
}

struct CoopActiveGuard<'a>(&'a PadCounter);

impl Drop for CoopActiveGuard<'_> {
    fn drop(&mut self) {
        self.0.0.fetch_sub(1, Ordering::SeqCst);
    }
}

struct FastPoolShared {
    mu: Mutex<(u64, u64)>,
    cv_work: Condvar,
    cv_done: Condvar,
    submitted_gen: PadU64,
    gen: PadU64,
    done_gen: PadU64,
    coop_ready_gen: PadU64,
    coop_closed_gen: PadU64,
    coop_active: PadCounter,
    done_workers: PadCounter,
    sleeping_workers: PadCounter,
    main_sleeping: PadBool,
    spin_us: u64,
    stop: PadBool,
    n_threads: usize,
    pinned_mask: [u64; 16],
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
    main_ws: Mutex<Option<Box<WorkerScratch>>>,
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
            let ordered = detect_logical_cpus_ordered();
            if !ordered.is_empty() && n_threads <= ordered.len() {
                ordered.into_iter().take(n_threads).collect()
            } else {
                Vec::new()
            }
        };
        let spin_us = std::env::var("TI_CPU_SPIN_US")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(20_000)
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

        let pinned_mask = build_pinned_cpu_mask(&pinned_cpus);
        let shared = Arc::new(FastPoolShared {
            mu: Mutex::new((0, 0)),
            cv_work: Condvar::new(),
            cv_done: Condvar::new(),
            submitted_gen: PadU64(AtomicU64::new(0)),
            gen: PadU64(AtomicU64::new(0)),
            done_gen: PadU64(AtomicU64::new(0)),
            coop_ready_gen: PadU64(AtomicU64::new(0)),
            coop_closed_gen: PadU64(AtomicU64::new(0)),
            coop_active: PadCounter(AtomicUsize::new(0)),
            done_workers: PadCounter(AtomicUsize::new(0)),
            sleeping_workers: PadCounter(AtomicUsize::new(0)),
            main_sleeping: PadBool(AtomicBool::new(false)),
            spin_us,
            stop: PadBool(AtomicBool::new(false)),
            n_threads,
            pinned_mask,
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
            main_ws: Mutex::new(None),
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
            ZOutPtr::F32(z_out.as_mut_ptr()),
            z_out.len(),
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
            ZOutPtr::F32(z_out.as_mut_ptr()),
            z_out.len(),
            hi,
            pf_rows,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn submit_layer_f16_out_f16_async(
        &self,
        arena: &Hy4ExpertArena,
        layer: usize,
        tokens: usize,
        z_f16: &[u16],
        expert_ids: &[i32],
        weights: &[f32],
        z_out_f16: &mut [u16],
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
            ZOutPtr::F16(z_out_f16.as_mut_ptr()),
            z_out_f16.len(),
            hi,
            pf_rows,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn submit_layer_f32_out_f16_async(
        &self,
        arena: &Hy4ExpertArena,
        layer: usize,
        tokens: usize,
        z: &[f32],
        expert_ids: &[i32],
        weights: &[f32],
        z_out_f16: &mut [u16],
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
            ZOutPtr::F16(z_out_f16.as_mut_ptr()),
            z_out_f16.len(),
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
        z_out: ZOutPtr,
        z_out_len: usize,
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
        assert_eq!(z_out_len, tokens * HY4_D);

        static PF_OVERRIDE: OnceLock<Option<usize>> = OnceLock::new();
        let pf_rows = (*PF_OVERRIDE.get_or_init(|| {
            std::env::var("TI_CPU_PF_ROWS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&v| v > 0)
        }))
        .unwrap_or(pf_rows);

        let cur = self.shared.submitted_gen.0.load(Ordering::Acquire);
        if self.shared.done_gen.0.load(Ordering::Acquire) < cur {
            self.wait_layer(cur);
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
                z_out,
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
        if self.shared.done_gen.0.load(Ordering::Acquire) >= target_gen {
            return;
        }
        if current_cpu_in_mask(&self.shared.pinned_mask) {
            self.wait_layer_sleep(target_gen);
            return;
        }
        let mut helped = false;
        let mut spin = 0u32;
        let mut t0 = Instant::now();
        while self.shared.done_gen.0.load(Ordering::Acquire) < target_gen {
            if !helped
                && self.shared.coop_ready_gen.0.load(Ordering::Acquire) == target_gen
                && self.shared.coop_closed_gen.0.load(Ordering::Acquire) < target_gen
            {
                helped = true;
                if !current_cpu_in_mask(&self.shared.pinned_mask) {
                    self.try_help_cooperative(target_gen);
                    t0 = Instant::now();
                    continue;
                }
            }
            core::hint::spin_loop();
            spin = spin.wrapping_add(1);
            if (spin & 255) == 0 && current_cpu_in_mask(&self.shared.pinned_mask) {
                self.wait_layer_sleep(target_gen);
                return;
            }
            if (spin & 2047) == 0 && (t0.elapsed().as_micros() as u64) >= self.shared.spin_us {
                self.wait_layer_sleep(target_gen);
                break;
            }
        }
    }

    fn try_help_cooperative(&self, target_gen: u64) {
        let Ok(mut guard) = self.main_ws.try_lock() else {
            return;
        };
        self.shared.coop_active.0.fetch_add(1, Ordering::SeqCst);
        let _active = CoopActiveGuard(&self.shared.coop_active);
        if self.shared.coop_closed_gen.0.load(Ordering::SeqCst) < target_gen {
            // SAFETY: coop_ready_gen == target_gen synchronized with quantize bar.wait and coop_active > 0 prevents workers from closing, reducing, or converting z_out_f32 until drop.
            let ptrs = unsafe { *self.shared.plan_ptrs.get() };
            if ptrs.nact > 0 {
                let ws = guard.get_or_insert_with(|| Box::new(WorkerScratch::new()));
                if ptrs.fused_prefill {
                    let tail = if ptrs.nact >= self.shared.n_threads * 2 { 2 } else { 1 };
                    let limit = ptrs.nact.saturating_sub(tail);
                    if limit > 0 {
                        run_fused_prefill_experts_loop(&self.shared, &ptrs, ws, Some(limit));
                    }
                } else if ptrs.job.tokens >= COOP_DECODE_MIN_TOKENS {
                    if decode_schedule_mode(ptrs.nact, self.shared.n_threads)
                        == DecodeScheduleMode::WholeExpert
                    {
                        let tail = if ptrs.nact >= self.shared.n_threads * 2 { 2 } else { 1 };
                        let limit = ptrs.nact.saturating_sub(tail);
                        if limit > 0 {
                            run_decode_whole_expert_loop(&self.shared, &ptrs, ws, Some(limit));
                        }
                    } else {
                        let (s1_units, _, s2_units) =
                            superblock_decode_plan(ptrs.nact, self.shared.n_threads);
                        let total_units = ptrs.nact * (s1_units + s2_units);
                        let limit = total_units.saturating_sub(s2_units.min(6));
                        if limit > 0 {
                            run_decode_superblock_loop(&self.shared, &ptrs, ws, Some(limit));
                        }
                    }
                }
            }
        }
    }

    fn wait_layer_sleep(&self, target_gen: u64) {
        self.shared.main_sleeping.0.store(true, Ordering::SeqCst);
        let mut st = self.shared.mu.lock().unwrap();
        while self.shared.done_gen.0.load(Ordering::SeqCst) < target_gen {
            st = self.shared.cv_done.wait(st).unwrap();
        }
        self.shared.main_sleeping.0.store(false, Ordering::Release);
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

    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer_f16_out_f16(
        &self,
        arena: &Hy4ExpertArena,
        layer: usize,
        tokens: usize,
        z_f16: &[u16],
        expert_ids: &[i32],
        weights: &[f32],
        z_out_f16: &mut [u16],
        hi: bool,
        pf_rows: usize,
    ) {
        let g = self.submit_layer_f16_out_f16_async(
            arena, layer, tokens, z_f16, expert_ids, weights, z_out_f16, hi, pf_rows,
        );
        self.wait_layer(g);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer_f32_out_f16(
        &self,
        arena: &Hy4ExpertArena,
        layer: usize,
        tokens: usize,
        z: &[f32],
        expert_ids: &[i32],
        weights: &[f32],
        z_out_f16: &mut [u16],
        hi: bool,
        pf_rows: usize,
    ) {
        let g = self.submit_layer_f32_out_f16_async(
            arena, layer, tokens, z, expert_ids, weights, z_out_f16, hi, pf_rows,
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
            run_fused_prefill(tid, seen, sh, &ptrs, &mut ws, &mut sense);
        } else {
            run_decode_deterministic(tid, seen, sh, &ptrs, &mut ws, &mut sense);
        }

        if let ZOutPtr::F16(dst_f16) = job.z_out {
            sh.bar.wait(&mut sense);
            for t in (tid..job.tokens).step_by(sh.n_threads) {
                // SAFETY: bar.wait guarantees all z_out_f32 writes completed and each token t is exclusive to one worker.
                unsafe {
                    convert_f32_to_f16_row_dispatch(
                        ptrs.z_out_f32.add(t * HY4_D),
                        dst_f16.add(t * HY4_D),
                        HY4_D,
                    );
                }
            }
        }

        if sh.done_workers.0.fetch_add(1, Ordering::AcqRel) == sh.n_threads - 1 {
            sh.done_workers.0.store(0, Ordering::Relaxed);
            sh.done_gen.0.store(seen, Ordering::SeqCst);
            if sh.main_sleeping.0.load(Ordering::SeqCst) {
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
        let f16_out = matches!(job.z_out, ZOutPtr::F16(_));
        ps.ensure_capacity(tokens, fused_prefill, hi, f16_out);

        let mut off = 0usize;
        ps.order.clear();
        for &eu in &ps.touched {
            let body_bytes = arena.expert(layer, eu).map_or(0, |(meta, _)| meta.body_bytes);
            ps.order.push((eu, ps.cnt[eu], body_bytes));
        }
        ps.order.sort_unstable_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| a.0.cmp(&b.0))
        });
        for (a, &(eu, c, _)) in ps.order.iter().enumerate() {
            ps.fill[eu] = off;
            ps.act_e[a] = eu;
            ps.act_o[a] = off;
            ps.act_n[a] = c;
            off += c;
        }
        if fused_prefill {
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
            for c in 0..DN_CHUNKS {
                sh.dn_cc[c].0.store(0, Ordering::Relaxed);
            }
        }

        let tok_act_hi = if early_quant {
            sh.dec_tok_act_ptr()
        } else {
            ps.tok_act_hi.as_mut_ptr()
        };
        let z_out_f32 = match job.z_out {
            ZOutPtr::F32(p) => p,
            ZOutPtr::F16(_) => ps.z_out_f32.as_mut_ptr(),
        };

        *sh.plan_ptrs.get() = FastPlanPtrs {
            job,
            z_out_f32,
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

fn run_decode_whole_expert_loop(
    sh: &FastPoolShared,
    ptrs: &FastPlanPtrs,
    ws: &mut WorkerScratch,
    coop_limit: Option<usize>,
) {
    let job = ptrs.job;
    // SAFETY: job.arena stays valid for the duration of submit..wait_layer.
    let arena = unsafe { &*job.arena };
    let layer = job.layer;
    let hi = job.hi;
    let pf_rows = job.pf_rows;
    let nact = ptrs.nact;

    if ws.h2_hi.len() < 32 {
        ws.h2_hi.resize(32, ActRow::default());
    }
    let tg = &mut ws.dec_tg[..];
    let tu = &mut ws.dec_tu[..];
    let xptrs = &mut ws.dec_xptrs;

    loop {
        let a = match coop_limit {
            Some(limit) => match claim_unit_below(&sh.flow_ctr.0, limit) {
                Some(u) => u,
                None => break,
            },
            None => {
                let u = sh.flow_ctr.0.fetch_add(1, Ordering::Relaxed);
                if u >= nact {
                    break;
                }
                u
            }
        };
        // SAFETY: a < nact bounds act_e/act_o/act_n slices.
        let (eid, p0, m) = unsafe {
            (
                *ptrs.act_e.add(a),
                *ptrs.act_o.add(a),
                *ptrs.act_n.add(a),
            )
        };
        let (meta, body) = arena.expert(layer, eid).unwrap();
        let gu_layout = arena.expert_layout(meta.gu_code);
        let dn_layout = arena.expert_layout(meta.dn_code);
        let row_b_gu = HY4_NSB * meta.gu_code.superblock_bytes();
        let row_b_dn = HY4_NSB * meta.dn_code.superblock_bytes();
        let wgu = &body[3072..];
        let wd = &body[meta.dn_off..meta.dn_off + HY4_D * row_b_dn];

        let mut g0 = 0usize;
        while g0 < m {
            let mg = (m - g0).min(32);
            for (i, xp) in xptrs[..mg].iter_mut().enumerate() {
                // SAFETY: p0 + g0 + i < total_pairs and pair_tok points to valid token index < tokens.
                let pt = unsafe { *ptrs.pair_tok.add(p0 + g0 + i) };
                // SAFETY: tok_act_hi[pt] was quantized before the barrier.
                *xp = unsafe { (*ptrs.tok_act_hi.add(pt)).as_ptrs() };
            }
            let sb_rows = 4 * HY4_RB;
            for sb in 0..HY4_NSB {
                if sb + 1 == HY4_NSB {
                    prefetch_l2_dispatch(wd.as_ptr(), wd.len());
                }
                let b_base = sb * 4;
                let wg = &wgu[sb * sb_rows * row_b_gu..(sb + 1) * sb_rows * row_b_gu];
                let wu = &wgu[(HY4_D + sb * sb_rows) * row_b_gu
                    ..(HY4_D + (sb + 1) * sb_rows) * row_b_gu];
                rows_gemm_decode_dispatch(
                    meta.gu_code,
                    gu_layout,
                    wg,
                    sb_rows,
                    &xptrs[..mg],
                    &mut tg[..mg * sb_rows],
                    hi,
                    pf_rows,
                );
                rows_gemm_decode_dispatch(
                    meta.gu_code,
                    gu_layout,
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
                    dn_layout,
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
}

fn run_decode_superblock_loop(
    sh: &FastPoolShared,
    ptrs: &FastPlanPtrs,
    ws: &mut WorkerScratch,
    coop_limit: Option<usize>,
) {
    let job = ptrs.job;
    // SAFETY: job.arena stays valid for the duration of submit..wait_layer.
    let arena = unsafe { &*job.arena };
    let tokens = job.tokens;
    let layer = job.layer;
    let hi = job.hi;
    let pf_rows = job.pf_rows;
    let nact = ptrs.nact;

    let (s1_units, s1_blocks, s2_units) = superblock_decode_plan(nact, sh.n_threads);
    let s1_rows = s1_blocks * HY4_RB;
    let s2_blocks = HY4_NUNIT / s2_units;
    let s2_rows = s2_blocks * HY4_RB;
    let g_units = nact * s1_units;
    let total_units = g_units + nact * s2_units;
    let tg = &mut ws.dec_tg[..];
    let tu = &mut ws.dec_tu[..];
    let xptrs = &mut ws.dec_xptrs;

    loop {
        let u = match coop_limit {
            Some(limit) => match claim_unit_below(&sh.flow_ctr.0, limit) {
                Some(v) => v,
                None => break,
            },
            None => {
                let v = sh.flow_ctr.0.fetch_add(1, Ordering::Relaxed);
                if v >= total_units {
                    break;
                }
                v
            }
        };
        if u < g_units {
            let a = u / s1_units;
            let su = u % s1_units;
            let b_base = su * s1_blocks;
            // SAFETY: a < nact bounds act_e/act_o/act_n slices.
            let (eid, p0, m) = unsafe {
                (
                    *ptrs.act_e.add(a),
                    *ptrs.act_o.add(a),
                    *ptrs.act_n.add(a),
                )
            };
            let (meta, body) = arena.expert(layer, eid).unwrap();
            let gu_layout = arena.expert_layout(meta.gu_code);
            let row_b = HY4_NSB * meta.gu_code.superblock_bytes();
            let wgu = &body[3072..];
            let wg = &wgu[su * s1_rows * row_b..(su + 1) * s1_rows * row_b];
            let wu = &wgu[(HY4_D + su * s1_rows) * row_b..(HY4_D + (su + 1) * s1_rows) * row_b];

            let mut g0 = 0usize;
            while g0 < m {
                let mg = (m - g0).min(32);
                for (i, xp) in xptrs[..mg].iter_mut().enumerate() {
                    // SAFETY: p0 + g0 + i < total_pairs and pair_tok points to valid token index < tokens.
                    let pt = unsafe { *ptrs.pair_tok.add(p0 + g0 + i) };
                    // SAFETY: tok_act_hi[pt] was quantized before the barrier.
                    *xp = unsafe { (*ptrs.tok_act_hi.add(pt)).as_ptrs() };
                }
                rows_gemm_decode_dispatch(
                    meta.gu_code,
                    gu_layout,
                    wg,
                    s1_rows,
                    &xptrs[..mg],
                    &mut tg[..mg * s1_rows],
                    hi,
                    pf_rows,
                );
                rows_gemm_decode_dispatch(
                    meta.gu_code,
                    gu_layout,
                    wu,
                    s1_rows,
                    &xptrs[..mg],
                    &mut tu[..mg * s1_rows],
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
                            s1_rows,
                            body.as_ptr() as *const u16,
                            ptrs.h2_act.add(p0 + g0),
                            mg,
                            b_base,
                            s1_blocks,
                            hi,
                        );
                    }
                    g0 += mg;
                    continue;
                }

                for sub in 0..s1_blocks {
                    let b = b_base + sub;
                    let col_off = sub * HY4_RB;
                    let mut sq = [0.0f32; HY4_RB];
                    for i in 0..HY4_RB {
                        let off = (b * HY4_RB + i) * 2;
                        sq[i] = fp16_to_fp32(u16::from_le_bytes([body[off], body[off + 1]]));
                    }
                    for i in 0..mg {
                        let mut h = [0.0f32; HY4_RB];
                        let g_sl = &tg[i * s1_rows + col_off..i * s1_rows + col_off + HY4_RB];
                        let u_sl = &tu[i * s1_rows + col_off..i * s1_rows + col_off + HY4_RB];
                        for d in 0..HY4_RB {
                            h[d] = swiglu_scalar(g_sl[d], u_sl[d], sq[d]);
                        }
                        let mut blk = BlockQ8_1G64::default();
                        quantize_q8_1_g64_scalar(&h, core::slice::from_mut(&mut blk));
                        // SAFETY: h2_act[p0 + g0 + i] blocks [b_base..b_base+s1_blocks) are disjoint across all (a, su) units.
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
            let a = v / s2_units;
            let su = v % s2_units;
            let c_off_unit = su * s2_rows;
            // SAFETY: a < nact bounds act_e/act_o/act_n slices (immutable for this job).
            let (eid, p0, m) = unsafe {
                (
                    *ptrs.act_e.add(a),
                    *ptrs.act_o.add(a),
                    *ptrs.act_n.add(a),
                )
            };
            let (meta, body) = arena.expert(layer, eid).unwrap();
            let dn_layout = arena.expert_layout(meta.dn_code);
            let row_b = HY4_NSB * meta.dn_code.superblock_bytes();
            let wd = &body
                [meta.dn_off + c_off_unit * row_b..meta.dn_off + (c_off_unit + s2_rows) * row_b];

            if sh.gdone[a].0.load(Ordering::Acquire) < s1_units {
                let mut off = 0usize;
                let mut sink = 0u64;
                let wd_ptr = wd.as_ptr();
                let wd_len = wd.len();
                while off < wd_len {
                    if (off & 4095) == 0 && sh.gdone[a].0.load(Ordering::Acquire) >= s1_units {
                        break;
                    }
                    // SAFETY: off < wd_len stays strictly within read-only slice wd.
                    sink ^= unsafe { core::ptr::read_volatile(wd_ptr.add(off)) as u64 };
                    off += 64;
                }
                core::hint::black_box(sink);
                let mut spins = 0u32;
                while sh.gdone[a].0.load(Ordering::Acquire) < s1_units {
                    core::hint::spin_loop();
                    spins = spins.wrapping_add(1);
                    if (spins & 0xFFFF) == 0 {
                        thread::yield_now();
                    }
                }
            }

            let mut g0 = 0usize;
            while g0 < m {
                let mg = (m - g0).min(32);
                for (i, xp) in xptrs[..mg].iter_mut().enumerate() {
                    // SAFETY: gdone[a] Acquire ensures h2_act[p0+g0+i] is fully written.
                    *xp = unsafe { (*ptrs.h2_act.add(p0 + g0 + i)).as_ptrs() };
                }
                // SAFETY: y_buf columns [c_off_unit..c_off_unit+s2_rows) for pairs [p0+g0..+mg) are exclusively owned by (a, su).
                unsafe {
                    rows_gemm_decode_strided_ptr_dispatch(
                        meta.dn_code,
                        dn_layout,
                        wd,
                        s2_rows,
                        HY4_D,
                        &xptrs[..mg],
                        ptrs.y_buf.add((p0 + g0) * HY4_D + c_off_unit),
                        hi,
                        pf_rows,
                    );
                }
                g0 += mg;
            }

            if sh.dn_cc[su].0.fetch_add(1, Ordering::AcqRel) == nact - 1 {
                let c_base = su * s2_blocks;
                for tl in 0..tokens {
                    #[cfg(target_arch = "x86_64")]
                    if has_fast_avx512() && s2_rows == DN_CHUNK {
                        // SAFETY: dn_cc[su] AcqRel ensures all y_buf[*][c_off_unit..+128] are written; z_out slice is exclusive to su.
                        unsafe {
                            avx512::reduce_topk_128_avx512(
                                ptrs.pos_of.add(tl * HY4_TOPK),
                                job.w.add(tl * HY4_TOPK),
                                ptrs.y_buf.add(c_off_unit),
                                HY4_D,
                                ptrs.z_out_f32.add(tl * HY4_D + c_off_unit),
                                HY4_TOPK,
                            );
                        }
                        continue;
                    }
                    for c in c_base..(c_base + s2_blocks) {
                        let c_off = c * HY4_RB;
                        #[cfg(target_arch = "x86_64")]
                        if has_fast_avx512() {
                            // SAFETY: dn_cc[su] AcqRel ensures all y_buf[*][c_off..+64] are written; z_out_f32 slice is exclusive to su.
                            unsafe {
                                avx512::reduce_topk_64_avx512(
                                    ptrs.pos_of.add(tl * HY4_TOPK),
                                    job.w.add(tl * HY4_TOPK),
                                    ptrs.y_buf,
                                    c_off,
                                    ptrs.z_out_f32.add(tl * HY4_D + c_off),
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
                        // SAFETY: z_out_f32[tl*HY4_D + c_off .. +64] is exclusively written by the thread completing dn_cc[su].
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                acc.as_ptr(),
                                ptrs.z_out_f32.add(tl * HY4_D + c_off),
                                HY4_RB,
                            );
                        }
                    }
                }
            }
        }
    }
}

fn run_decode_deterministic(
    tid: usize,
    seen: u64,
    sh: &FastPoolShared,
    ptrs: &FastPlanPtrs,
    ws: &mut WorkerScratch,
    sense: &mut usize,
) {
    let job = ptrs.job;
    let tokens = job.tokens;
    let hi = job.hi;
    let nact = ptrs.nact;

    if nact == 0 {
        for c in (tid..HY4_NUNIT).step_by(sh.n_threads) {
            for tl in 0..tokens {
                // SAFETY: each (tl, c) slice of HY4_RB floats is disjoint across threads.
                unsafe {
                    core::slice::from_raw_parts_mut(
                        ptrs.z_out_f32.add(tl * HY4_D + c * HY4_RB),
                        HY4_RB,
                    )
                    .fill(0.0);
                }
            }
        }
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

    let coop_dec = tokens >= COOP_DECODE_MIN_TOKENS && sh.n_threads > 1;
    if decode_schedule_mode(nact, sh.n_threads) == DecodeScheduleMode::WholeExpert {
        if coop_dec && tid == 0 {
            sh.coop_ready_gen.0.store(seen, Ordering::Release);
        }
        run_decode_whole_expert_loop(sh, ptrs, ws, None);
        if coop_dec {
            sh.coop_closed_gen.0.store(seen, Ordering::SeqCst);
            let mut spins = 0u32;
            while sh.coop_active.0.load(Ordering::SeqCst) != 0 {
                core::hint::spin_loop();
                spins = spins.wrapping_add(1);
                if (spins & 0xFFFF) == 0 {
                    thread::yield_now();
                }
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
                            ptrs.z_out_f32.add(tl * HY4_D + c_off),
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
                // SAFETY: z_out_f32[tl*HY4_D + c_off .. +64] is exclusive to c.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        acc.as_ptr(),
                        ptrs.z_out_f32.add(tl * HY4_D + c_off),
                        HY4_RB,
                    );
                }
            }
        }
        return;
    }

    if coop_dec && tid == 0 {
        sh.coop_ready_gen.0.store(seen, Ordering::Release);
    }
    run_decode_superblock_loop(sh, ptrs, ws, None);
    if coop_dec {
        sh.coop_closed_gen.0.store(seen, Ordering::SeqCst);
        let mut spins = 0u32;
        while sh.coop_active.0.load(Ordering::SeqCst) != 0 {
            core::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if (spins & 0xFFFF) == 0 {
                thread::yield_now();
            }
        }
    }
}

fn run_fused_prefill(
    tid: usize,
    seen: u64,
    sh: &FastPoolShared,
    ptrs: &FastPlanPtrs,
    ws: &mut WorkerScratch,
    sense: &mut usize,
) {
    let job = ptrs.job;
    let tokens = job.tokens;
    let hi = job.hi;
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
                core::slice::from_raw_parts_mut(ptrs.z_out_f32.add(t * HY4_D), HY4_D).fill(0.0);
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

    if tid == 0 && sh.n_threads > 1 {
        sh.coop_ready_gen.0.store(seen, Ordering::Release);
    }
    run_fused_prefill_experts_loop(sh, ptrs, ws, None);
    if sh.n_threads > 1 {
        sh.coop_closed_gen.0.store(seen, Ordering::SeqCst);
        let mut spins = 0u32;
        while sh.coop_active.0.load(Ordering::SeqCst) != 0 {
            core::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if (spins & 0xFFFF) == 0 {
                thread::yield_now();
            }
        }
    }
}

fn run_fused_prefill_experts_loop(
    sh: &FastPoolShared,
    ptrs: &FastPlanPtrs,
    ws: &mut WorkerScratch,
    coop_limit: Option<usize>,
) {
    let job = ptrs.job;
    // SAFETY: job.arena stays valid for the duration of submit..wait_layer.
    let arena = unsafe { &*job.arena };
    let layer = job.layer;
    let hi = job.hi;
    let pf_rows = job.pf_rows;
    let nact = ptrs.nact;

    loop {
        let a = match coop_limit {
            Some(limit) => match claim_unit_below(&sh.exp_ctr.0, limit) {
                Some(u) => u,
                None => break,
            },
            None => {
                let u = sh.exp_ctr.0.fetch_add(1, Ordering::Relaxed);
                if u >= nact {
                    break;
                }
                u
            }
        };
        // SAFETY: a < nact bounds act_e/act_o/act_n slices.
        let (eid, p0, m) = unsafe {
            (
                *ptrs.act_e.add(a),
                *ptrs.act_o.add(a),
                *ptrs.act_n.add(a),
            )
        };
        let (meta, body) = arena.expert(layer, eid).unwrap();
        let gu_layout = arena.expert_layout(meta.gu_code);
        let dn_layout = arena.expert_layout(meta.dn_code);
        let gu_row_b = HY4_NSB * meta.gu_code.superblock_bytes();
        let dn_row_b = HY4_NSB * meta.dn_code.superblock_bytes();
        let wgu = &body[3072..];

        let dn_chunk = if m <= 64 {
            HY4_D
        } else if m <= 128 {
            512
        } else {
            256
        };
        if ws.tg.len() < m * dn_chunk {
            ws.tg.resize(m * dn_chunk, 0.0);
        }
        if ws.tu.len() < m * HY4_RB {
            ws.tu.resize(m * HY4_RB, 0.0);
        }
        let n_tiles = m.div_ceil(4);
        if hi {
            ws.ptrs.clear();
            ws.ptrs.reserve(m);
            for i in 0..m {
                // SAFETY: p0 + i < total_pairs and tok_act_hi[pt] was quantized before the barrier.
                unsafe {
                    let pt = *ptrs.pair_tok.add(p0 + i);
                    ws.ptrs.push((*ptrs.tok_act_hi.add(pt)).as_ptrs());
                }
            }
            if ws.h2_hi.len() < m {
                ws.h2_hi.resize(m, ActRow::default());
            }
        } else {
            if ws.x_tiled.len() < n_tiles {
                ws.x_tiled.resize(n_tiles, ActSbLoTile4::default());
            }
            if ws.h2_tiled.len() < n_tiles {
                ws.h2_tiled.resize(n_tiles, ActSbLoTile4::default());
            }
            for i in 0..m {
                // SAFETY: p0 + i < total_pairs and tok_act_lo[pt] was quantized before the barrier.
                let src = unsafe { &*ptrs.tok_act_lo.add(*ptrs.pair_tok.add(p0 + i)) };
                let tile = &mut ws.x_tiled[i >> 2];
                let slot = i & 3;
                for s in 0..HY4_NSB {
                    tile.sb[s][slot] = src.sb[s];
                }
            }
        }

        for b in 0..HY4_NUNIT {
            let wg = &wgu[b * HY4_RB * gu_row_b..(b + 1) * HY4_RB * gu_row_b];
            let wu = &wgu[(HY4_D + b * HY4_RB) * gu_row_b..(HY4_D + (b + 1) * HY4_RB) * gu_row_b];
            if hi {
                rows_gemm_decode_dispatch(
                    meta.gu_code,
                    gu_layout,
                    wg,
                    HY4_RB,
                    &ws.ptrs[..m],
                    &mut ws.tg[..m * HY4_RB],
                    true,
                    pf_rows,
                );
                rows_gemm_decode_dispatch(
                    meta.gu_code,
                    gu_layout,
                    wu,
                    HY4_RB,
                    &ws.ptrs[..m],
                    &mut ws.tu[..m * HY4_RB],
                    true,
                    pf_rows,
                );
            } else {
                rows_gemm_fast_tiled_lo_dispatch(
                    meta.gu_code,
                    gu_layout,
                    wg,
                    HY4_RB,
                    &ws.x_tiled[..n_tiles],
                    m,
                    &mut ws.tg[..m * HY4_RB],
                    pf_rows,
                    &mut ws.unpacked,
                    &mut ws.ptrs,
                );
                rows_gemm_fast_tiled_lo_dispatch(
                    meta.gu_code,
                    gu_layout,
                    wu,
                    HY4_RB,
                    &ws.x_tiled[..n_tiles],
                    m,
                    &mut ws.tu[..m * HY4_RB],
                    pf_rows,
                    &mut ws.unpacked,
                    &mut ws.ptrs,
                );
            }

            let sb = b >> 2;
            let lane = b & 3;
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
                            avx512::swiglu_quant_store_lo_sb(
                                ws.tg.as_ptr().add(i * HY4_RB),
                                ws.tu.as_ptr().add(i * HY4_RB),
                                &inv_sq,
                                &mut ws.h2_tiled[i >> 2].sb[sb][i & 3],
                                lane,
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
                    store_block_scalar_lo_sb(&mut ws.h2_tiled[i >> 2].sb[sb][i & 3], lane, &blk);
                }
            }
        }

        if hi {
            ws.ptrs.clear();
            for row in &ws.h2_hi[..m] {
                ws.ptrs.push(row.as_ptrs());
            }
        }

        let mut c_off = 0usize;
        while c_off < HY4_D {
            let wd = &body[meta.dn_off + c_off * dn_row_b..meta.dn_off + (c_off + dn_chunk) * dn_row_b];
            if hi {
                rows_gemm_decode_dispatch(
                    meta.dn_code,
                    dn_layout,
                    wd,
                    dn_chunk,
                    &ws.ptrs[..m],
                    &mut ws.tg[..m * dn_chunk],
                    true,
                    pf_rows,
                );
            } else {
                rows_gemm_fast_tiled_lo_dispatch(
                    meta.dn_code,
                    dn_layout,
                    wd,
                    dn_chunk,
                    &ws.h2_tiled[..n_tiles],
                    m,
                    &mut ws.tg[..m * dn_chunk],
                    pf_rows,
                    &mut ws.unpacked,
                    &mut ws.ptrs,
                );
            }
            for i in 0..m {
                // SAFETY: p0 + i < total_pairs; tok < tokens; PadLock serializes writers to z_out_f32[tok].
                unsafe {
                    let tok = *ptrs.pair_tok.add(p0 + i);
                    let wt = *ptrs.pair_w.add(p0 + i);
                    let lk = &sh.tok_locks[tok & (TOK_LOCK_BUCKETS - 1)];
                    let src_base = ws.tg.as_ptr().add(i * dn_chunk);
                    let dst_base = ptrs.z_out_f32.add(tok * HY4_D + c_off);
                    lk.lock();
                    fma_accum_chunk_dispatch(dst_base, src_base, dn_chunk, wt);
                    lk.unlock();
                }
            }
            c_off += dn_chunk;
        }
    }
}

#[derive(Clone, Copy)]
struct EngramFetchJob {
    reader: *const ti_engram::EngramReader,
    row_ids: *const u64,
    out: *mut u8,
    n_rows: usize,
    active_workers: usize,
}

// SAFETY: EngramFetchJob pointers stay valid and disjoint across workers under exec_mu until done_workers completes.
unsafe impl Send for EngramFetchJob {}
// SAFETY: EngramFetchJob pointers stay valid and disjoint across workers under exec_mu until done_workers completes.
unsafe impl Sync for EngramFetchJob {}

struct EngramFetchShared {
    mu: Mutex<()>,
    cv_work: Condvar,
    cv_done: Condvar,
    gen: AtomicU64,
    stop: AtomicBool,
    done_workers: AtomicUsize,
    job: UnsafeCell<EngramFetchJob>,
    results: [UnsafeCell<Option<Result<ti_engram::FetchStats, String>>>; ti_engram::ENGRAM_MAX_WORKERS],
}

// SAFETY: job is written under exec_mu before gen release; each results[tid] slot is exclusively written by worker tid before done_workers release.
unsafe impl Send for EngramFetchShared {}
// SAFETY: job is written under exec_mu before gen release; each results[tid] slot is exclusively written by worker tid before done_workers release.
unsafe impl Sync for EngramFetchShared {}

struct EngramFetchPoolInner {
    shared: Arc<EngramFetchShared>,
    threads: Vec<JoinHandle<()>>,
    exec_mu: Mutex<()>,
}

impl Drop for EngramFetchPoolInner {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        {
            let _lk = self.shared.mu.lock().unwrap();
            self.shared.cv_work.notify_all();
        }
        for h in self.threads.drain(..) {
            let _ = h.join();
        }
    }
}

impl EngramFetchPoolInner {
    fn spawn() -> Self {
        let shared = Arc::new(EngramFetchShared {
            mu: Mutex::new(()),
            cv_work: Condvar::new(),
            cv_done: Condvar::new(),
            gen: AtomicU64::new(0),
            stop: AtomicBool::new(false),
            done_workers: AtomicUsize::new(0),
            job: UnsafeCell::new(EngramFetchJob {
                reader: core::ptr::null(),
                row_ids: core::ptr::null(),
                out: core::ptr::null_mut(),
                n_rows: 0,
                active_workers: 0,
            }),
            results: core::array::from_fn(|_| UnsafeCell::new(None)),
        });
        let mut threads = Vec::with_capacity(ti_engram::ENGRAM_MAX_WORKERS);
        for tid in 0..ti_engram::ENGRAM_MAX_WORKERS {
            let sh = Arc::clone(&shared);
            threads.push(thread::spawn(move || engram_fetch_worker(tid, &sh)));
        }
        Self {
            shared,
            threads,
            exec_mu: Mutex::new(()),
        }
    }

    fn run(
        &self,
        reader: &ti_engram::EngramReader,
        row_ids: &[u64],
        out: &mut [u8],
        nt: usize,
    ) -> Result<ti_engram::FetchStats, String> {
        let _guard = self.exec_mu.lock().unwrap();
        let sh = &self.shared;
        // SAFETY: exec_mu serializes callers and previous batch completed before returning.
        unsafe {
            *sh.job.get() = EngramFetchJob {
                reader: reader as *const ti_engram::EngramReader,
                row_ids: row_ids.as_ptr(),
                out: out.as_mut_ptr(),
                n_rows: row_ids.len(),
                active_workers: nt,
            };
        }
        sh.done_workers.store(0, Ordering::Release);
        let next_gen = sh.gen.load(Ordering::Relaxed) + 1;
        {
            let _lk = sh.mu.lock().unwrap();
            sh.gen.store(next_gen, Ordering::Release);
            sh.cv_work.notify_all();
        }
        let mut spins = 0u32;
        while sh.done_workers.load(Ordering::Acquire) < ti_engram::ENGRAM_MAX_WORKERS {
            core::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if spins >= 8192 {
                let mut lk = sh.mu.lock().unwrap();
                while sh.done_workers.load(Ordering::Acquire) < ti_engram::ENGRAM_MAX_WORKERS {
                    lk = sh.cv_done.wait(lk).unwrap();
                }
                break;
            }
        }
        let mut total = ti_engram::FetchStats::default();
        let mut first_err: Option<String> = None;
        for tid in 0..nt {
            // SAFETY: done_workers Acquire ensures worker tid finished writing results[tid].
            let slot = unsafe { (*sh.results[tid].get()).take() };
            match slot {
                Some(Ok(st)) => {
                    total.lookups += st.lookups;
                    total.seed_hits += st.seed_hits;
                    total.fsdax_misses += st.fsdax_misses;
                }
                Some(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                None => {}
            }
        }
        if let Some(e) = first_err {
            Err(e)
        } else {
            Ok(total)
        }
    }
}

fn engram_fetch_worker(tid: usize, sh: &EngramFetchShared) {
    restore_pre_pin_affinity_for_helper_thread();
    let mut seen = 0u64;
    loop {
        let mut spins = 0u32;
        while sh.gen.load(Ordering::Acquire) == seen && !sh.stop.load(Ordering::Acquire) {
            core::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if spins >= 2048 {
                let mut lk = sh.mu.lock().unwrap();
                while sh.gen.load(Ordering::Acquire) == seen && !sh.stop.load(Ordering::Acquire) {
                    lk = sh.cv_work.wait(lk).unwrap();
                }
                break;
            }
        }
        if sh.stop.load(Ordering::Acquire) {
            return;
        }
        seen = sh.gen.load(Ordering::Acquire);
        // SAFETY: job was initialized before gen Release and stays valid until all workers complete.
        let job = unsafe { *sh.job.get() };
        if tid < job.active_workers {
            let (start, end) = ti_engram::engram_partition_range(job.n_rows, tid, job.active_workers);
            // SAFETY: disjoint [start..end) ranges across workers within caller slices.
            let res = unsafe {
                let reader = &*job.reader;
                let ids = core::slice::from_raw_parts(job.row_ids.add(start), end - start);
                let dst = core::slice::from_raw_parts_mut(
                    job.out.add(start * ti_engram::ENGRAM_ROW_BYTES),
                    (end - start) * ti_engram::ENGRAM_ROW_BYTES,
                );
                reader.fetch_raw(ids, dst)
            };
            // SAFETY: results[tid] is exclusively owned by worker tid until done_workers Release.
            unsafe {
                *sh.results[tid].get() = Some(res);
            }
        }
        if sh.done_workers.fetch_add(1, Ordering::AcqRel) == ti_engram::ENGRAM_MAX_WORKERS - 1 {
            let _lk = sh.mu.lock().unwrap();
            sh.cv_done.notify_all();
        }
    }
}

pub struct EngramFetchPool {
    inner: OnceLock<EngramFetchPoolInner>,
}

impl Default for EngramFetchPool {
    fn default() -> Self {
        Self::new()
    }
}

impl EngramFetchPool {
    pub fn new() -> Self {
        Self {
            inner: OnceLock::new(),
        }
    }

    pub fn fetch_raw_parallel(
        &self,
        reader: &ti_engram::EngramReader,
        row_ids: &[u64],
        out: &mut [u8],
        max_threads: usize,
    ) -> Result<ti_engram::FetchStats, String> {
        assert_eq!(out.len(), row_ids.len() * ti_engram::ENGRAM_ROW_BYTES);
        let nt = max_threads.clamp(1, ti_engram::ENGRAM_MAX_WORKERS);
        if row_ids.len() < ti_engram::ENGRAM_PARALLEL_MIN_ROWS || nt <= 1 {
            return reader.fetch_raw(row_ids, out);
        }
        let inner = self.inner.get_or_init(EngramFetchPoolInner::spawn);
        inner.run(reader, row_ids, out, nt)
    }
}

pub fn fetch_engram_raw_parallel(
    reader: &ti_engram::EngramReader,
    row_ids: &[u64],
    out: &mut [u8],
    max_threads: usize,
) -> Result<ti_engram::FetchStats, String> {
    static SHARED_POOL: OnceLock<EngramFetchPool> = OnceLock::new();
    SHARED_POOL
        .get_or_init(EngramFetchPool::new)
        .fetch_raw_parallel(reader, row_ids, out, max_threads)
}

pub fn verify_r4_vs_row_parity(threads: usize) -> Result<String, String> {
    let mut prng = 0x9E37_79B9_7F4A_7C15u64;
    let codes = [
        SkCode::S2K,
        SkCode::S3K,
        SkCode::S4K,
        SkCode::S5K,
        SkCode::S6K,
        SkCode::S8K,
    ];
    for (ci, &code) in codes.iter().enumerate() {
        let nrows = 16usize;
        let n_sb = HY4_NSB;
        let total = nrows * n_sb * code.superblock_bytes();
        let mut raw = vec![0u8; total];
        for (idx, b) in raw.iter_mut().enumerate() {
            prng = prng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407 ^ (ci as u64) ^ (idx as u64));
            *b = (prng >> 32) as u8;
        }
        let mut r4 = vec![0u8; total];
        let mut back = vec![0u8; total];
        repack_sk_row_to_r4(code, nrows, n_sb, &raw, &mut r4);
        repack_sk_r4_to_row(code, nrows, n_sb, &r4, &mut back);
        if raw != back {
            return Err(format!("S_K_R4 bijective roundtrip mismatch for {code:?}"));
        }
    }

    let mut next_f32 = |scale: f32| -> f32 {
        prng = prng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((prng >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    };

    let fast_pool = FastMoePool::new(threads);
    let ref_pool = MoePool::new(threads);
    let combos = [
        (SkCode::S2K, SkCode::S3K),
        (SkCode::S4K, SkCode::S5K),
        (SkCode::S6K, SkCode::S8K),
        (SkCode::S1_5, SkCode::S4K),
    ];
    let mut checked = 0usize;
    for (ci, &(gu, dn)) in combos.iter().enumerate() {
        let pop = 36usize;
        let arena_row = Hy4ExpertArena::from_synthetic_limit_with_layout(
            1,
            pop,
            gu,
            dn,
            0x2000 + ci as u64,
            ExpertArenaLayout::RowMajor,
        )?;
        let arena_r4 = Hy4ExpertArena::from_synthetic_limit_with_layout(
            1,
            pop,
            gu,
            dn,
            0x2000 + ci as u64,
            ExpertArenaLayout::InterleavedR4,
        )?;

        for &(m, hi, active_pop) in &[
            (1usize, true, 12usize),
            (2, true, 12),
            (3, true, 12),
            (4, true, 36),
            (5, false, 12),
            (6, true, 36),
            (8, false, 12),
            (16, true, 36),
            (48, false, 12),
            (300, false, 36),
        ] {
            let mut z = vec![0.0f32; m * HY4_D];
            for v in &mut z {
                *v = next_f32(1.1);
            }
            let z_f16: Vec<u16> = z.iter().map(|&v| fp32_to_fp16_bits(v)).collect();
            let mut eids = vec![-1i32; m * HY4_TOPK];
            let mut ew = vec![0.0f32; m * HY4_TOPK];
            for t in 0..m {
                for s in 0..HY4_TOPK {
                    eids[t * HY4_TOPK + s] = ((t * 5 + s * 3 + ci) % active_pop) as i32;
                    ew[t * HY4_TOPK + s] = 0.04 + (s as f32) * 0.015;
                }
            }
            let mut out_row = vec![0.0f32; m * HY4_D];
            let mut out_r4 = vec![0.0f32; m * HY4_D];
            fast_pool.forward_layer_f32(&arena_row, 0, m, &z, &eids, &ew, &mut out_row, hi, 2);
            fast_pool.forward_layer_f32(&arena_r4, 0, m, &z, &eids, &ew, &mut out_r4, hi, 2);
            if m <= 256 {
                if out_row != out_r4 {
                    return Err(format!(
                        "FastMoePool R4 vs RowMajor decode bit mismatch {gu:?}/{dn:?} m={m} hi={hi} pop={active_pop}"
                    ));
                }
                let mut ref_row = vec![0.0f32; m * HY4_D];
                let mut ref_r4 = vec![0.0f32; m * HY4_D];
                ref_pool.forward_layer(&arena_row, 0, m, &z, &eids, &ew, &mut ref_row, hi, 2);
                ref_pool.forward_layer(&arena_r4, 0, m, &z, &eids, &ew, &mut ref_r4, hi, 2);
                if ref_row != ref_r4 {
                    return Err(format!(
                        "MoePool R4 vs RowMajor decode bit mismatch {gu:?}/{dn:?} m={m} hi={hi}"
                    ));
                }
                let mut f16_row = vec![0u16; m * HY4_D];
                let mut f16_r4 = vec![0u16; m * HY4_D];
                fast_pool.forward_layer_f16_out_f16(
                    &arena_row,
                    0,
                    m,
                    &z_f16,
                    &eids,
                    &ew,
                    &mut f16_row,
                    hi,
                    2,
                );
                fast_pool.forward_layer_f16_out_f16(
                    &arena_r4,
                    0,
                    m,
                    &z_f16,
                    &eids,
                    &ew,
                    &mut f16_r4,
                    hi,
                    2,
                );
                if f16_row != f16_r4 {
                    return Err(format!(
                        "FastMoePool R4 vs RowMajor f16_out bit mismatch {gu:?}/{dn:?} m={m} hi={hi}"
                    ));
                }
            } else {
                let mut num = 0.0f64;
                let mut den = 0.0f64;
                for (&a, &b) in out_r4.iter().zip(out_row.iter()) {
                    let d = (a - b) as f64;
                    num += d * d;
                    den += (b as f64) * (b as f64);
                }
                let rel = (num / den.max(1e-30)).sqrt();
                if rel > 1e-4 {
                    return Err(format!(
                        "FastMoePool R4 vs RowMajor prefill rel_l2={rel:.3e} > 1e-4 for {gu:?}/{dn:?} m={m}"
                    ));
                }
                if threads == 1 && out_row != out_r4 {
                    return Err(format!(
                        "FastMoePool 1T R4 vs RowMajor prefill bit mismatch {gu:?}/{dn:?} m={m}"
                    ));
                }
            }
            checked += 1;
        }
    }
    Ok(format!(
        "PASS S_K_R4 parity ({checked} cases across S2K..S8K+S1_5, decode 0-bit exact + prefill rel_l2<1e-4)"
    ))
}
