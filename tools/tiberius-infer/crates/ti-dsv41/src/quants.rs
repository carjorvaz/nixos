use crate::tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS,
    KVALUES_IQ4NL,
};

pub const QK_K: usize = 256;
pub const QK4_NL: usize = 32;
pub const QK8_0: usize = 32;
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
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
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

pub fn quantize_row_q8_k(x: &[f32], out: &mut [BlockQ8K]) {
    assert_eq!(x.len() % QK_K, 0);
    let nb = x.len() / QK_K;
    assert_eq!(out.len(), nb);

    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vl")
        && std::is_x86_feature_detected!("avx512dq")
    {
        unsafe { quantize_row_q8_k_avx512(x, out) };
        return;
    }

    quantize_row_q8_k_scalar(x, out);
}

pub fn dequantize_row_iq4_nl(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK4_NL, 0);
    let nb = out.len() / QK4_NL;
    assert_eq!(raw.len(), nb * 18);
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

pub fn dot_iq2_xxs_q8_k_scalar(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
    let nb = y.len();
    assert_eq!(raw_w.len(), nb * 66);
    let mut sumf = 0.0f32;
    for (i, yb) in y.iter().enumerate() {
        let blk = &raw_w[i * 66..(i + 1) * 66];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * yb.d * 0.25f32;
        let mut q8_off = 0usize;
        for ib32 in 0..(QK_K / 32) {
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
        for ib32 in 0..(QK_K / 32) {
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
        for ib in 0..(QK_K / 32) {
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
        for ib32 in 0..(QK_K / 32) {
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
        for ib32 in 0..(QK_K / 32) {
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
