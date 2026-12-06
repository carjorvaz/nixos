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
            Self::S1_25 => 2.0,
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

    #[inline]
    pub const fn supports_r4(self) -> bool {
        matches!(
            self,
            Self::S2K | Self::S3K | Self::S4K | Self::S5K | Self::S6K | Self::S8K
        )
    }

    #[inline]
    pub const fn effective_layout(self, arena_layout: ExpertArenaLayout) -> ExpertArenaLayout {
        if self.supports_r4() {
            arena_layout
        } else {
            ExpertArenaLayout::RowMajor
        }
    }

    #[inline]
    pub const fn r4_quad_bytes(self) -> usize {
        4 * self.superblock_bytes()
    }

    #[inline]
    pub const fn r4_sb8_bytes(self) -> usize {
        8 * self.superblock_bytes()
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExpertArenaLayout {
    RowMajor = 0,
    InterleavedR4 = 1,
}

impl ExpertArenaLayout {
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::RowMajor => "row",
            Self::InterleavedR4 => "r4",
        }
    }

    pub fn parse_env_value(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "row" | "rowmajor" | "row_major" | "0" => Some(Self::RowMajor),
            "r4" | "interleaved_r4" | "interleaved-r4" | "1" => Some(Self::InterleavedR4),
            _ => None,
        }
    }
}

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

#[inline]
pub fn fp32_to_fp16_bits(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let abs = x & 0x7FFF_FFFF;
    if abs >= 0x4780_0000 {
        if abs > 0x7F80_0000 {
            return sign | 0x7E00 | (((abs >> 13) as u16) & 0x01FF).max(1);
        }
        return sign | 0x7C00;
    }
    if abs < 0x3880_0000 {
        if abs <= 0x3300_0000 {
            return sign;
        }
        let exp = (abs >> 23) as i32;
        let shift = (126 - exp) as u32;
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

#[inline]
pub fn round_f16(v: f32) -> f32 {
    fp16_to_fp32(fp32_to_fp16_bits(v))
}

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

pub fn dot_sk_f64_oracle(raw: &[u8], code: SkCode, x_f32: &[f32]) -> f64 {
    let mut w = vec![0.0f32; x_f32.len()];
    dequant_sk_row(raw, code, &mut w);
    let mut acc = 0.0f64;
    for (&wi, &xi) in w.iter().zip(x_f32.iter()) {
        acc += (wi as f64) * (xi as f64);
    }
    acc
}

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

#[inline]
fn pack_qh_mask_scalar(raw_qh: &[u8], dst_masks: &mut [u8]) {
    let mut masks = [0u64; 4];
    for m in 0..64usize {
        let hb = raw_qh[m >> 1];
        let sh = 4 * (m & 1);
        for (j, mask) in masks.iter_mut().enumerate() {
            if ((hb >> (sh + j)) & 1) != 0 {
                *mask |= 1u64 << m;
            }
        }
    }
    for (j, &mask) in masks.iter().enumerate() {
        dst_masks[j * 8..(j + 1) * 8].copy_from_slice(&mask.to_le_bytes());
    }
}

#[inline]
fn unpack_qh_mask_scalar(src_masks: &[u8], raw_qh: &mut [u8]) {
    let mut masks = [0u64; 4];
    for (j, mask) in masks.iter_mut().enumerate() {
        let mut b = [0u8; 8];
        b.copy_from_slice(&src_masks[j * 8..(j + 1) * 8]);
        *mask = u64::from_le_bytes(b);
    }
    for (i, out_b) in raw_qh.iter_mut().take(32).enumerate() {
        let m_lo = 2 * i;
        let m_hi = m_lo + 1;
        let mut hb = 0u8;
        for (j, &mask) in masks.iter().enumerate() {
            if ((mask >> m_lo) & 1) != 0 {
                hb |= 1u8 << j;
            }
            if ((mask >> m_hi) & 1) != 0 {
                hb |= 1u8 << (4 + j);
            }
        }
        *out_b = hb;
    }
}

#[inline]
fn pack_ql_eo_scalar(raw_ql: &[u8], dst_eo: &mut [u8]) {
    for m in 0..64usize {
        dst_eo[m] = raw_ql[2 * m];
        dst_eo[64 + m] = raw_ql[2 * m + 1];
    }
}

#[inline]
fn unpack_ql_eo_scalar(src_eo: &[u8], raw_ql: &mut [u8]) {
    for m in 0..64usize {
        raw_ql[2 * m] = src_eo[m];
        raw_ql[2 * m + 1] = src_eo[64 + m];
    }
}

pub fn repack_sk_quad_row_to_r4(code: SkCode, rows: [&[u8]; 4], dst: &mut [u8]) {
    assert!(code.supports_r4());
    let sb_b = code.superblock_bytes();
    assert!(dst.len() >= 4 * sb_b);
    for r in rows {
        assert!(r.len() >= sb_b);
    }
    for k in 0..4usize {
        dst[2 * k] = rows[k][0];
        dst[2 * k + 1] = rows[k][1];
    }
    for g in 0..4usize {
        for k in 0..4usize {
            dst[8 + g * 4 + k] = rows[k][2 + g];
        }
    }
    match code {
        SkCode::S2K => {
            for k in 0..4usize {
                dst[24 + k * 64..24 + (k + 1) * 64].copy_from_slice(&rows[k][6..70]);
            }
        }
        SkCode::S3K => {
            for k in 0..4usize {
                dst[24 + k * 64..24 + (k + 1) * 64].copy_from_slice(&rows[k][6..70]);
                pack_qh_mask_scalar(&rows[k][70..102], &mut dst[280 + k * 32..280 + (k + 1) * 32]);
            }
        }
        SkCode::S4K => {
            for k in 0..4usize {
                pack_ql_eo_scalar(&rows[k][6..134], &mut dst[24 + k * 128..24 + (k + 1) * 128]);
            }
        }
        SkCode::S5K => {
            for k in 0..4usize {
                pack_ql_eo_scalar(&rows[k][6..134], &mut dst[24 + k * 128..24 + (k + 1) * 128]);
                pack_qh_mask_scalar(&rows[k][134..166], &mut dst[536 + k * 32..536 + (k + 1) * 32]);
            }
        }
        SkCode::S6K => {
            for k in 0..4usize {
                pack_ql_eo_scalar(&rows[k][6..134], &mut dst[24 + k * 128..24 + (k + 1) * 128]);
                dst[536 + k * 64..536 + (k + 1) * 64].copy_from_slice(&rows[k][134..198]);
            }
        }
        SkCode::S8K => {
            for k in 0..4usize {
                let pl = &rows[k][6..262];
                for j in 0..4usize {
                    let dst_p = &mut dst[24 + (j * 4 + k) * 64..24 + (j * 4 + k + 1) * 64];
                    for m in 0..64usize {
                        dst_p[m] = pl[4 * m + j] ^ 0x80;
                    }
                }
            }
        }
        SkCode::S1_25 | SkCode::S1_5 => unreachable!(),
    }
}

pub fn extract_sk_r4_quad_row(code: SkCode, quad: &[u8], k: usize, dst_blk: &mut [u8]) {
    assert!(code.supports_r4());
    assert!(k < 4);
    let sb_b = code.superblock_bytes();
    assert!(quad.len() >= 4 * sb_b && dst_blk.len() >= sb_b);
    dst_blk[0] = quad[2 * k];
    dst_blk[1] = quad[2 * k + 1];
    for g in 0..4usize {
        dst_blk[2 + g] = quad[8 + g * 4 + k];
    }
    match code {
        SkCode::S2K => {
            dst_blk[6..70].copy_from_slice(&quad[24 + k * 64..24 + (k + 1) * 64]);
        }
        SkCode::S3K => {
            dst_blk[6..70].copy_from_slice(&quad[24 + k * 64..24 + (k + 1) * 64]);
            unpack_qh_mask_scalar(&quad[280 + k * 32..280 + (k + 1) * 32], &mut dst_blk[70..102]);
        }
        SkCode::S4K => {
            unpack_ql_eo_scalar(&quad[24 + k * 128..24 + (k + 1) * 128], &mut dst_blk[6..134]);
        }
        SkCode::S5K => {
            unpack_ql_eo_scalar(&quad[24 + k * 128..24 + (k + 1) * 128], &mut dst_blk[6..134]);
            unpack_qh_mask_scalar(&quad[536 + k * 32..536 + (k + 1) * 32], &mut dst_blk[134..166]);
        }
        SkCode::S6K => {
            unpack_ql_eo_scalar(&quad[24 + k * 128..24 + (k + 1) * 128], &mut dst_blk[6..134]);
            dst_blk[134..198].copy_from_slice(&quad[536 + k * 64..536 + (k + 1) * 64]);
        }
        SkCode::S8K => {
            let pl = &mut dst_blk[6..262];
            for j in 0..4usize {
                let src_p = &quad[24 + (j * 4 + k) * 64..24 + (j * 4 + k + 1) * 64];
                for m in 0..64usize {
                    pl[4 * m + j] = src_p[m] ^ 0x80;
                }
            }
        }
        SkCode::S1_25 | SkCode::S1_5 => unreachable!(),
    }
}

pub fn repack_sk_quad_r4_to_row(code: SkCode, src: &[u8], rows: [&mut [u8]; 4]) {
    for (k, row) in rows.into_iter().enumerate() {
        extract_sk_r4_quad_row(code, src, k, row);
    }
}

pub fn repack_sk_tile8_row_to_r4_scalar(
    code: SkCode,
    n_sb: usize,
    src_tile: &[u8],
    dst_tile: &mut [u8],
) {
    assert!(code.supports_r4());
    let sb_b = code.superblock_bytes();
    let row_b = n_sb * sb_b;
    let quad_b = 4 * sb_b;
    let sb8_b = 8 * sb_b;
    assert!(src_tile.len() >= 8 * row_b && dst_tile.len() >= 8 * row_b);
    for s in 0..n_sb {
        let s_off = s * sb_b;
        let dst_sb = &mut dst_tile[s * sb8_b..(s + 1) * sb8_b];
        for q in 0..2usize {
            let r_base = q * 4;
            let r0 = &src_tile[r_base * row_b + s_off..r_base * row_b + s_off + sb_b];
            let r1 = &src_tile[(r_base + 1) * row_b + s_off..(r_base + 1) * row_b + s_off + sb_b];
            let r2 = &src_tile[(r_base + 2) * row_b + s_off..(r_base + 2) * row_b + s_off + sb_b];
            let r3 = &src_tile[(r_base + 3) * row_b + s_off..(r_base + 3) * row_b + s_off + sb_b];
            repack_sk_quad_row_to_r4(code, [r0, r1, r2, r3], &mut dst_sb[q * quad_b..(q + 1) * quad_b]);
        }
    }
}

pub fn repack_sk_tile8_r4_to_row_scalar(
    code: SkCode,
    n_sb: usize,
    src_tile: &[u8],
    dst_tile: &mut [u8],
) {
    assert!(code.supports_r4());
    let sb_b = code.superblock_bytes();
    let row_b = n_sb * sb_b;
    let quad_b = 4 * sb_b;
    let sb8_b = 8 * sb_b;
    assert!(src_tile.len() >= 8 * row_b && dst_tile.len() >= 8 * row_b);
    for s in 0..n_sb {
        let s_off = s * sb_b;
        let src_sb = &src_tile[s * sb8_b..(s + 1) * sb8_b];
        for q in 0..2usize {
            let quad = &src_sb[q * quad_b..(q + 1) * quad_b];
            for k in 0..4usize {
                let r = q * 4 + k;
                extract_sk_r4_quad_row(
                    code,
                    quad,
                    k,
                    &mut dst_tile[r * row_b + s_off..r * row_b + s_off + sb_b],
                );
            }
        }
    }
}

pub fn repack_sk_row_to_r4(
    code: SkCode,
    nrows: usize,
    n_sb: usize,
    src: &[u8],
    dst: &mut [u8],
) {
    let sb_b = code.superblock_bytes();
    let total = nrows * n_sb * sb_b;
    assert!(src.len() >= total && dst.len() >= total);
    if !code.supports_r4() {
        dst[..total].copy_from_slice(&src[..total]);
        return;
    }
    assert_eq!(nrows % 8, 0);
    let tile_b = 8 * n_sb * sb_b;
    let n_tiles = nrows / 8;
    #[cfg(target_arch = "x86_64")]
    let use_avx = crate::moe_pool::has_cascadelake_vnni();
    for t in 0..n_tiles {
        let off = t * tile_b;
        #[cfg(target_arch = "x86_64")]
        if use_avx {
            // SAFETY: has_cascadelake_vnni verified and src/dst tile slices have length tile_b.
            unsafe {
                crate::avx512_sk::repack_tile8_row_to_r4_avx512(
                    code,
                    n_sb,
                    src.as_ptr().add(off),
                    dst.as_mut_ptr().add(off),
                );
            }
            continue;
        }
        repack_sk_tile8_row_to_r4_scalar(
            code,
            n_sb,
            &src[off..off + tile_b],
            &mut dst[off..off + tile_b],
        );
    }
}

pub fn repack_sk_r4_to_row(
    code: SkCode,
    nrows: usize,
    n_sb: usize,
    src: &[u8],
    dst: &mut [u8],
) {
    let sb_b = code.superblock_bytes();
    let total = nrows * n_sb * sb_b;
    assert!(src.len() >= total && dst.len() >= total);
    if !code.supports_r4() {
        dst[..total].copy_from_slice(&src[..total]);
        return;
    }
    assert_eq!(nrows % 8, 0);
    let tile_b = 8 * n_sb * sb_b;
    let n_tiles = nrows / 8;
    for t in 0..n_tiles {
        let off = t * tile_b;
        repack_sk_tile8_r4_to_row_scalar(
            code,
            n_sb,
            &src[off..off + tile_b],
            &mut dst[off..off + tile_b],
        );
    }
}

pub fn repack_sk_matrix_row_to_r4_inplace(
    code: SkCode,
    nrows: usize,
    n_sb: usize,
    data: &mut [u8],
) {
    if !code.supports_r4() || nrows == 0 {
        return;
    }
    assert_eq!(nrows % 8, 0);
    let sb_b = code.superblock_bytes();
    let tile_b = 8 * n_sb * sb_b;
    assert!(data.len() >= nrows * n_sb * sb_b);
    let n_tiles = nrows / 8;
    let mut stack_tmp = [0u8; 8 * 6 * 262];
    let mut heap_tmp = if tile_b > stack_tmp.len() {
        vec![0u8; tile_b]
    } else {
        Vec::new()
    };
    let tmp: &mut [u8] = if tile_b <= stack_tmp.len() {
        &mut stack_tmp[..tile_b]
    } else {
        &mut heap_tmp[..tile_b]
    };
    #[cfg(target_arch = "x86_64")]
    let use_avx = crate::moe_pool::has_cascadelake_vnni();
    for t in 0..n_tiles {
        let off = t * tile_b;
        let tile = &mut data[off..off + tile_b];
        tmp.copy_from_slice(tile);
        #[cfg(target_arch = "x86_64")]
        if use_avx {
            // SAFETY: has_cascadelake_vnni verified and tmp/tile slices have length tile_b.
            unsafe {
                crate::avx512_sk::repack_tile8_row_to_r4_avx512(
                    code,
                    n_sb,
                    tmp.as_ptr(),
                    tile.as_mut_ptr(),
                );
            }
            continue;
        }
        repack_sk_tile8_row_to_r4_scalar(code, n_sb, tmp, tile);
    }
}

pub fn repack_sk_matrix_r4_to_row_inplace(
    code: SkCode,
    nrows: usize,
    n_sb: usize,
    data: &mut [u8],
) {
    if !code.supports_r4() || nrows == 0 {
        return;
    }
    assert_eq!(nrows % 8, 0);
    let sb_b = code.superblock_bytes();
    let tile_b = 8 * n_sb * sb_b;
    assert!(data.len() >= nrows * n_sb * sb_b);
    let n_tiles = nrows / 8;
    let mut stack_tmp = [0u8; 8 * 6 * 262];
    let mut heap_tmp = if tile_b > stack_tmp.len() {
        vec![0u8; tile_b]
    } else {
        Vec::new()
    };
    let tmp: &mut [u8] = if tile_b <= stack_tmp.len() {
        &mut stack_tmp[..tile_b]
    } else {
        &mut heap_tmp[..tile_b]
    };
    for t in 0..n_tiles {
        let off = t * tile_b;
        let tile = &mut data[off..off + tile_b];
        tmp.copy_from_slice(tile);
        repack_sk_tile8_r4_to_row_scalar(code, n_sb, tmp, tile);
    }
}

pub fn extract_sk_r4_row(
    r4_mat: &[u8],
    code: SkCode,
    n_sb: usize,
    row: usize,
    out_row: &mut [u8],
) {
    let sb_b = code.superblock_bytes();
    let row_b = n_sb * sb_b;
    assert!(out_row.len() >= row_b);
    if !code.supports_r4() {
        out_row[..row_b].copy_from_slice(&r4_mat[row * row_b..(row + 1) * row_b]);
        return;
    }
    let tile8 = row >> 3;
    let q = (row >> 2) & 1;
    let k = row & 3;
    let quad_b = 4 * sb_b;
    let sb8_b = 8 * sb_b;
    let tile_off = tile8 * n_sb * sb8_b;
    assert!(r4_mat.len() >= tile_off + n_sb * sb8_b);
    for s in 0..n_sb {
        let q_off = tile_off + s * sb8_b + q * quad_b;
        extract_sk_r4_quad_row(
            code,
            &r4_mat[q_off..q_off + quad_b],
            k,
            &mut out_row[s * sb_b..(s + 1) * sb_b],
        );
    }
}

pub fn dequant_sk_r4_row(r4_mat: &[u8], code: SkCode, row: usize, out: &mut [f32]) {
    assert_eq!(out.len() % QK_S, 0);
    let n_sb = out.len() / QK_S;
    let row_b = n_sb * code.superblock_bytes();
    let mut stack_row = [0u8; 6 * 262];
    let mut heap_row = if row_b > stack_row.len() {
        vec![0u8; row_b]
    } else {
        Vec::new()
    };
    let tmp: &mut [u8] = if row_b <= stack_row.len() {
        &mut stack_row[..row_b]
    } else {
        &mut heap_row[..row_b]
    };
    extract_sk_r4_row(r4_mat, code, n_sb, row, tmp);
    dequant_sk_row(tmp, code, out);
}

pub fn dot_sk_r4_f64_oracle(r4_mat: &[u8], code: SkCode, row: usize, x_f32: &[f32]) -> f64 {
    let mut w = vec![0.0f32; x_f32.len()];
    dequant_sk_r4_row(r4_mat, code, row, &mut w);
    let mut acc = 0.0f64;
    for (&wi, &xi) in w.iter().zip(x_f32.iter()) {
        acc += (wi as f64) * (xi as f64);
    }
    acc
}

pub fn dot_sk_r4_q8_1_row_scalar(
    r4_mat: &[u8],
    code: SkCode,
    n_sb: usize,
    row: usize,
    x1: &[BlockQ8_1G64],
    x2: Option<&[BlockQ8_1G64]>,
) -> f32 {
    let row_b = n_sb * code.superblock_bytes();
    let mut stack_row = [0u8; 6 * 262];
    let mut heap_row = if row_b > stack_row.len() {
        vec![0u8; row_b]
    } else {
        Vec::new()
    };
    let tmp: &mut [u8] = if row_b <= stack_row.len() {
        &mut stack_row[..row_b]
    } else {
        &mut heap_row[..row_b]
    };
    extract_sk_r4_row(r4_mat, code, n_sb, row, tmp);
    dot_sk_q8_1_row_scalar(tmp, code, x1, x2)
}
