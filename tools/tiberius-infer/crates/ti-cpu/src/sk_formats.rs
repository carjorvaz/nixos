//! Exact `.strata` v1.0 `S_K` codecs (`S1_25`, `S1_5`, `S2_K..S8_K`) and `f64`/`f32` oracles.
//!
//! Matches `Niko1221/Strata/engine/src/quant/sk_codecs.cpp` bit-for-bit.

use crate::q8_act::BlockQ8_1G64;

pub const QK_S: usize = 256;
pub const SUB_G: usize = 64;
pub const NUM_SUB: usize = 4;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SkCode {
    S1_25 = 0,
    S1_5 = 1,
    S2K = 2,
    S3K = 3,
    S4K = 4,
    S5K = 5,
    S6K = 6,
    S8K = 8,
}

impl SkCode {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::S1_25),
            1 => Ok(Self::S1_5),
            2 => Ok(Self::S2K),
            3 => Ok(Self::S3K),
            4 => Ok(Self::S4K),
            5 => Ok(Self::S5K),
            6 => Ok(Self::S6K),
            8 => Ok(Self::S8K),
            other => Err(format!("unsupported S_K code id {other}")),
        }
    }

    #[inline]
    pub const fn superblock_bytes(self) -> usize {
        match self {
            Self::S1_25 => 48,
            Self::S1_5 => 58,
            Self::S2K => 70,
            Self::S3K => 102,
            Self::S4K => 134,
            Self::S5K => 166,
            Self::S6K => 198,
            Self::S8K => 262,
        }
    }

    #[inline]
    pub const fn half_bias(self) -> f32 {
        match self {
            Self::S1_25 => 2.0, // in fast SIMD plane path (+2 biased codebook); scalar uses signed i8
            Self::S1_5 => 0.0,
            Self::S2K => 1.5,
            Self::S3K => 3.5,
            Self::S4K => 7.5,
            Self::S5K => 15.5,
            Self::S6K => 31.5,
            Self::S8K => 0.0,
        }
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::S1_25 => "S1_25",
            Self::S1_5 => "S1_5",
            Self::S2K => "S2_K",
            Self::S3K => "S3_K",
            Self::S4K => "S4_K",
            Self::S5K => "S5_K",
            Self::S6K => "S6_K",
            Self::S8K => "S8_K",
        }
    }
}

/// Exact IEEE 754 binary16 -> binary32 conversion matching `sk_codecs.cpp:52-78`.
#[inline]
pub fn fp16_to_fp32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let f = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut e = 127 - 14;
            let mut m = mant;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f)
}

/// Exact IEEE 754 binary32 -> binary16 (round-to-nearest-even) returning raw `u16` bits.
#[inline]
pub fn fp32_to_fp16_bits(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let abs = x & 0x7FFF_FFFF;
    if abs >= 0x4780_0000 {
        // Overflow to inf, or NaN
        if abs > 0x7F80_0000 {
            return sign | 0x7E00 | (((abs >> 13) as u16) & 0x01FF).max(1);
        }
        return sign | 0x7C00;
    }
    if abs < 0x3880_0000 {
        // Subnormal or underflow to 0 (2^-25 = 0x3300_0000 is exact tie to even 0)
        if abs <= 0x3300_0000 {
            return sign;
        }
        let exp = (abs >> 23) as i32;
        let shift = (126 - exp) as u32; // 14..=24
        let mant = (abs & 0x007F_FFFF) | 0x0080_0000;
        let round_bit = 1u32 << (shift - 1);
        let sticky = mant & (round_bit - 1);
        let mut frac = mant >> shift;
        if (mant & round_bit) != 0 && (sticky != 0 || (frac & 1) != 0) {
            frac += 1;
        }
        return sign | (frac as u16);
    }
    let exp = ((abs >> 23) as i32) - (127 - 15);
    let mant = abs & 0x007F_FFFF;
    let round_bit = 0x1000u32;
    let sticky = mant & 0x0FFFu32;
    let mut frac = mant >> 13;
    if (mant & round_bit) != 0 && (sticky != 0 || (frac & 1) != 0) {
        frac += 1;
    }
    if frac >= 0x0400 {
        let new_exp = exp + 1;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((new_exp as u16) << 10);
    }
    sign | ((exp as u16) << 10) | (frac as u16)
}

/// Round an `f32` through IEEE 754 `binary16` (`round-to-nearest-even`).
#[inline]
pub fn round_f16(v: f32) -> f32 {
    fp16_to_fp32(fp32_to_fp16_bits(v))
}

/// Exact match to `kS125Codebook` (`sk_codecs.cpp:81-90`).
pub const S125_CODEBOOK: [[i8; 4]; 32] = [
    [-1, -1, -1, -1], [-1, -1, -1,  1], [-1, -1,  1, -1], [-1, -1,  1,  1],
    [-1,  1, -1, -1], [-1,  1, -1,  1], [-1,  1,  1, -1], [-1,  1,  1,  1],
    [ 1, -1, -1, -1], [ 1, -1, -1,  1], [ 1, -1,  1, -1], [ 1, -1,  1,  1],
    [ 1,  1, -1, -1], [ 1,  1, -1,  1], [ 1,  1,  1, -1], [ 1,  1,  1,  1],
    [ 2,  0,  0,  0], [-2,  0,  0,  0], [ 0,  2,  0,  0], [ 0, -2,  0,  0],
    [ 0,  0,  2,  0], [ 0,  0, -2,  0], [ 0,  0,  0,  2], [ 0,  0,  0, -2],
    [ 0,  0,  0,  0], [ 2,  2,  0,  0], [-2, -2,  0,  0], [ 0,  0,  2,  2],
    [ 0,  0, -2, -2], [ 2, -2,  0,  0], [ 0,  0,  2, -2], [ 2,  0,  2,  0],
];

pub const fn build_trit5_table() -> [[i8; 5]; 256] {
    let mut t = [[0i8; 5]; 256];
    let mut b = 0usize;
    while b < 243 {
        let mut x = b;
        let mut j = 0usize;
        while j < 5 {
            t[b][j] = ((x % 3) as i8) - 1;
            x /= 3;
            j += 1;
        }
        b += 1;
    }
    t
}

pub const TRIT5_TABLE: [[i8; 5]; 256] = build_trit5_table();

#[inline]
pub fn unpack_s2k_sb(pl: &[u8], q: &mut [u8; 256]) {
    for i in 0..64 {
        let b = pl[i];
        q[4 * i] = b & 0x03;
        q[4 * i + 1] = (b >> 2) & 0x03;
        q[4 * i + 2] = (b >> 4) & 0x03;
        q[4 * i + 3] = (b >> 6) & 0x03;
    }
}

#[inline]
pub fn unpack_s3k_sb(pl: &[u8], q: &mut [u8; 256]) {
    unpack_s2k_sb(&pl[..64], q);
    let p_hi = &pl[64..96];
    for (i, &h) in p_hi.iter().enumerate() {
        for b in 0..8 {
            q[8 * i + b] |= ((h >> b) & 1) << 2;
        }
    }
}

#[inline]
pub fn unpack_s4k_sb(pl: &[u8], q: &mut [u8; 256]) {
    for i in 0..128 {
        let b = pl[i];
        q[2 * i] = b & 0x0F;
        q[2 * i + 1] = (b >> 4) & 0x0F;
    }
}

#[inline]
pub fn unpack_s5k_sb(pl: &[u8], q: &mut [u8; 256]) {
    unpack_s4k_sb(&pl[..128], q);
    let p_hi = &pl[128..160];
    for (i, &h) in p_hi.iter().enumerate() {
        for b in 0..8 {
            q[8 * i + b] |= ((h >> b) & 1) << 4;
        }
    }
}

#[inline]
pub fn unpack_s6k_sb(pl: &[u8], q: &mut [u8; 256]) {
    unpack_s4k_sb(&pl[..128], q);
    let p_hi = &pl[128..192];
    for (i, &h) in p_hi.iter().enumerate() {
        q[4 * i] |= (h & 0x03) << 4;
        q[4 * i + 1] |= ((h >> 2) & 0x03) << 4;
        q[4 * i + 2] |= ((h >> 4) & 0x03) << 4;
        q[4 * i + 3] |= ((h >> 6) & 0x03) << 4;
    }
}

#[inline]
pub fn unpack_s15_sb(pl: &[u8], q: &mut [i8; 256]) {
    for i in 0..51 {
        let t = TRIT5_TABLE[pl[i] as usize];
        q[5 * i..5 * i + 5].copy_from_slice(&t);
    }
    q[255] = TRIT5_TABLE[pl[51] as usize][0];
}

#[inline]
pub fn unpack_s125_sb(pl: &[u8], q: &mut [i8; 256], fine: &mut [f32; 4]) {
    for g in 0..8 {
        let p = &pl[g * 5..g * 5 + 5];
        let bits40 = (p[0] as u64)
            | ((p[1] as u64) << 8)
            | ((p[2] as u64) << 16)
            | ((p[3] as u64) << 24)
            | ((p[4] as u64) << 32);
        for j in 0..8 {
            let idx = ((bits40 >> (5 * j)) & 0x1F) as usize;
            let c = S125_CODEBOOK[idx];
            let base = (g * 8 + j) * 4;
            q[base..base + 4].copy_from_slice(&c);
        }
    }
    let f0 = pl[40];
    let f1 = pl[41];
    fine[0] = 0.5 + ((f0 & 0x0F) as f32) / 15.0;
    fine[1] = 0.5 + (((f0 >> 4) & 0x0F) as f32) / 15.0;
    fine[2] = 0.5 + ((f1 & 0x0F) as f32) / 15.0;
    fine[3] = 0.5 + (((f1 >> 4) & 0x0F) as f32) / 15.0;
}

/// Exact dequantization of one `S_K` row (`ncols % 256 == 0`) to `f32`.
pub fn dequant_sk_row(raw: &[u8], code: SkCode, out: &mut [f32]) {
    assert_eq!(out.len() % QK_S, 0);
    let n_sb = out.len() / QK_S;
    let sb_b = code.superblock_bytes();
    assert!(raw.len() >= n_sb * sb_b);

    for s in 0..n_sb {
        let blk = &raw[s * sb_b..(s + 1) * sb_b];
        let d_bits = u16::from_le_bytes([blk[0], blk[1]]);
        let d = fp16_to_fp32(d_bits);
        let u = &blk[2..6];
        let pl = &blk[6..];
        let dst = &mut out[s * QK_S..(s + 1) * QK_S];

        match code {
            SkCode::S8K => {
                for g in 0..NUM_SUB {
                    let eff = d * ((u[g] as f32) / 255.0);
                    for i in 0..SUB_G {
                        dst[g * SUB_G + i] = ((pl[g * SUB_G + i] as i8) as f32) * eff;
                    }
                }
            }
            SkCode::S1_5 => {
                let mut q = [0i8; 256];
                unpack_s15_sb(pl, &mut q);
                for g in 0..NUM_SUB {
                    let eff = d * ((u[g] as f32) / 255.0);
                    for i in 0..SUB_G {
                        dst[g * SUB_G + i] = (q[g * SUB_G + i] as f32) * eff;
                    }
                }
            }
            SkCode::S1_25 => {
                let mut q = [0i8; 256];
                let mut fine = [0.0f32; 4];
                unpack_s125_sb(pl, &mut q, &mut fine);
                for g in 0..NUM_SUB {
                    let eff = d * ((u[g] as f32) / 255.0) * fine[g];
                    for i in 0..SUB_G {
                        dst[g * SUB_G + i] = (q[g * SUB_G + i] as f32) * eff;
                    }
                }
            }
            SkCode::S2K | SkCode::S3K | SkCode::S4K | SkCode::S5K | SkCode::S6K => {
                let mut q = [0u8; 256];
                match code {
                    SkCode::S2K => unpack_s2k_sb(pl, &mut q),
                    SkCode::S3K => unpack_s3k_sb(pl, &mut q),
                    SkCode::S4K => unpack_s4k_sb(pl, &mut q),
                    SkCode::S5K => unpack_s5k_sb(pl, &mut q),
                    SkCode::S6K => unpack_s6k_sb(pl, &mut q),
                    _ => unreachable!(),
                }
                let half = code.half_bias();
                for g in 0..NUM_SUB {
                    let eff = d * ((u[g] as f32) / 255.0);
                    for i in 0..SUB_G {
                        dst[g * SUB_G + i] = ((q[g * SUB_G + i] as f32) - half) * eff;
                    }
                }
            }
        }
    }
}

/// Scalar `f64` oracle: dequantizes weights to `f32` and dots in `f64` against `f32` activations.
pub fn dot_sk_f64_oracle(raw: &[u8], code: SkCode, x_f32: &[f32]) -> f64 {
    let mut w = vec![0.0f32; x_f32.len()];
    dequant_sk_row(raw, code, &mut w);
    let mut acc = 0.0f64;
    for (&wi, &xi) in w.iter().zip(x_f32.iter()) {
        acc += (wi as f64) * (xi as f64);
    }
    acc
}

/// Scalar `S_K x Q8_1_G64` row dot product (single-term or two-term `hi` mode).
pub fn dot_sk_q8_1_row_scalar(
    raw: &[u8],
    code: SkCode,
    x1: &[BlockQ8_1G64],
    x2: Option<&[BlockQ8_1G64]>,
) -> f32 {
    let ncols = x1.len() * SUB_G;
    assert_eq!(ncols % QK_S, 0);
    if let Some(b2) = x2 {
        assert_eq!(b2.len(), x1.len());
    }
    let n_sb = ncols / QK_S;
    let sb_b = code.superblock_bytes();
    let mut total = 0.0f32;

    for s in 0..n_sb {
        let blk = &raw[s * sb_b..(s + 1) * sb_b];
        let d = fp16_to_fp32(u16::from_le_bytes([blk[0], blk[1]]));
        let u = &blk[2..6];
        let pl = &blk[6..];
        let xb1 = &x1[s * NUM_SUB..(s + 1) * NUM_SUB];
        let xb2 = x2.map(|b2| &b2[s * NUM_SUB..(s + 1) * NUM_SUB]);

        match code {
            SkCode::S8K => {
                for g in 0..NUM_SUB {
                    let eff = d * ((u[g] as f32) / 255.0);
                    let mut isum1 = 0i32;
                    let mut isum2 = 0i32;
                    for i in 0..SUB_G {
                        let wq = pl[g * SUB_G + i] as i8 as i32;
                        isum1 += wq * (xb1[g].qs[i] as i32);
                        if let Some(b2) = xb2 {
                            isum2 += wq * (b2[g].qs[i] as i32);
                        }
                    }
                    total += eff * xb1[g].d * (isum1 as f32);
                    if let Some(b2) = xb2 {
                        total += eff * b2[g].d * (isum2 as f32);
                    }
                }
            }
            SkCode::S1_5 | SkCode::S1_25 => {
                let mut q = [0i8; 256];
                let mut fine = [1.0f32; 4];
                if code == SkCode::S1_5 {
                    unpack_s15_sb(pl, &mut q);
                } else {
                    unpack_s125_sb(pl, &mut q, &mut fine);
                }
                for g in 0..NUM_SUB {
                    let eff = d * ((u[g] as f32) / 255.0) * fine[g];
                    let mut isum1 = 0i32;
                    let mut isum2 = 0i32;
                    for i in 0..SUB_G {
                        let wq = q[g * SUB_G + i] as i32;
                        isum1 += wq * (xb1[g].qs[i] as i32);
                        if let Some(b2) = xb2 {
                            isum2 += wq * (b2[g].qs[i] as i32);
                        }
                    }
                    total += eff * xb1[g].d * (isum1 as f32);
                    if let Some(b2) = xb2 {
                        total += eff * b2[g].d * (isum2 as f32);
                    }
                }
            }
            SkCode::S2K | SkCode::S3K | SkCode::S4K | SkCode::S5K | SkCode::S6K => {
                let mut q = [0u8; 256];
                match code {
                    SkCode::S2K => unpack_s2k_sb(pl, &mut q),
                    SkCode::S3K => unpack_s3k_sb(pl, &mut q),
                    SkCode::S4K => unpack_s4k_sb(pl, &mut q),
                    SkCode::S5K => unpack_s5k_sb(pl, &mut q),
                    SkCode::S6K => unpack_s6k_sb(pl, &mut q),
                    _ => unreachable!(),
                }
                let half = code.half_bias();
                for g in 0..NUM_SUB {
                    let eff = d * ((u[g] as f32) / 255.0);
                    let mut isum1 = 0i32;
                    let mut isum2 = 0i32;
                    for i in 0..SUB_G {
                        let wq = q[g * SUB_G + i] as i32;
                        isum1 += wq * (xb1[g].qs[i] as i32);
                        if let Some(b2) = xb2 {
                            isum2 += wq * (b2[g].qs[i] as i32);
                        }
                    }
                    let mut dot = eff * (xb1[g].d * (isum1 as f32) - half * xb1[g].s);
                    if let Some(b2) = xb2 {
                        dot += eff * (b2[g].d * (isum2 as f32) - half * b2[g].s);
                    }
                    total += dot;
                }
            }
        }
    }
    total
}
