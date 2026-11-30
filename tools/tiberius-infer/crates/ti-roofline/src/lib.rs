#[cfg(target_arch = "x86_64")]
pub mod avx512_vnni;

pub mod io_bench;

#[cfg(not(target_arch = "x86_64"))]
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct BlockQ8_1G64 {
    pub qs: [i8; 64],
    pub d: f32,
    pub s: f32,
}

#[cfg(not(target_arch = "x86_64"))]
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug)]
pub struct BlockQ4G64 {
    pub d: f32,
    pub qs: [u8; 32],
}

#[cfg(not(target_arch = "x86_64"))]
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct BlockQ8G64 {
    pub d: f32,
    pub qs: [i8; 64],
}

#[cfg(target_arch = "x86_64")]
pub use avx512_vnni::{BlockQ4G64, BlockQ8G64, BlockQ8_1G64};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuKernelTier {
    Avx512BwVnniNoVbmi,
    PortableTiled,
}

#[inline]
pub fn has_cascadelake_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
pub fn active_cpu_tier() -> CpuKernelTier {
    if has_cascadelake_vnni() {
        CpuKernelTier::Avx512BwVnniNoVbmi
    } else {
        CpuKernelTier::PortableTiled
    }
}

pub fn quantize_q8_1_g64(src: &[f32], dst: &mut [BlockQ8_1G64]) {
    assert_eq!(src.len(), dst.len() * 64);
    for (chunk, blk) in src.chunks_exact(64).zip(dst.iter_mut()) {
        let mut amax = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax * (1.0 / 127.0);
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        let mut sum_q = 0i32;
        for (i, &v) in chunk.iter().enumerate() {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            blk.qs[i] = q;
            sum_q += q as i32;
        }
        blk.d = d;
        blk.s = d * (sum_q as f32);
    }
}

pub fn quantize_q4_g64(src: &[f32], dst: &mut [BlockQ4G64]) {
    assert_eq!(src.len(), dst.len() * 64);
    for (chunk, blk) in src.chunks_exact(64).zip(dst.iter_mut()) {
        let mut amax = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax * (1.0 / 7.0);
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        for k in 0..32 {
            let q0 = ((chunk[2 * k] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
            let q1 = ((chunk[2 * k + 1] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
            blk.qs[k] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
        }
        blk.d = d;
    }
}

pub fn quantize_q8_g64(src: &[f32], dst: &mut [BlockQ8G64]) {
    assert_eq!(src.len(), dst.len() * 64);
    for (chunk, blk) in src.chunks_exact(64).zip(dst.iter_mut()) {
        let mut amax = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax * (1.0 / 127.0);
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        for i in 0..64 {
            blk.qs[i] = (chunk[i] * inv).round().clamp(-127.0, 127.0) as i8;
        }
        blk.d = d;
    }
}

pub fn dot_q8_1_int4_scalar(w: &[BlockQ4G64], x: &[BlockQ8_1G64]) -> f32 {
    assert_eq!(w.len(), x.len());
    let mut sum = 0.0f64;
    for (wb, xb) in w.iter().zip(x.iter()) {
        let mut block_ip = 0i32;
        for k in 0..32 {
            let b = wb.qs[k];
            let q0 = (b & 0x0F) as i32;
            let q1 = (b >> 4) as i32;
            block_ip += q0 * (xb.qs[2 * k] as i32) + q1 * (xb.qs[2 * k + 1] as i32);
        }
        sum += (wb.d as f64) * (xb.d as f64) * (block_ip as f64)
            - 8.0f64 * (wb.d as f64) * (xb.s as f64);
    }
    sum as f32
}

pub fn dot_q8_1_int4_raw_i32_scalar(w: &[BlockQ4G64], x: &[BlockQ8_1G64]) -> i32 {
    assert_eq!(w.len(), x.len());
    let mut total = 0i32;
    for (wb, xb) in w.iter().zip(x.iter()) {
        for k in 0..32 {
            let b = wb.qs[k];
            let q0 = (b & 0x0F) as i32;
            let q1 = (b >> 4) as i32;
            total += q0 * (xb.qs[2 * k] as i32) + q1 * (xb.qs[2 * k + 1] as i32);
        }
    }
    total
}

pub fn dot_q8_1_int8_scalar(w: &[BlockQ8G64], x: &[BlockQ8_1G64]) -> f32 {
    assert_eq!(w.len(), x.len());
    let mut sum = 0.0f64;
    for (wb, xb) in w.iter().zip(x.iter()) {
        let mut block_ip = 0i32;
        for i in 0..64 {
            block_ip += (wb.qs[i] as i32) * (xb.qs[i] as i32);
        }
        sum += (wb.d as f64) * (xb.d as f64) * (block_ip as f64);
    }
    sum as f32
}

pub fn dot_q8_1_int8_biased_raw_i32_scalar(w: &[BlockQ8G64], x: &[BlockQ8_1G64]) -> i32 {
    assert_eq!(w.len(), x.len());
    let mut total = 0i32;
    for (wb, xb) in w.iter().zip(x.iter()) {
        for i in 0..64 {
            let wu = (wb.qs[i] as u8 ^ 0x80) as i32;
            total += wu * (xb.qs[i] as i32);
        }
    }
    total
}

pub fn dot_q8_1_int4_portable(w: &[BlockQ4G64], x: &[BlockQ8_1G64]) -> f32 {
    assert_eq!(w.len(), x.len());
    let mut acc = [0.0f32; 4];
    let mut bias = 0.0f32;
    for (wb, xb) in w.iter().zip(x.iter()) {
        let mut ip = [0i32; 4];
        for k in 0..32 {
            let b = wb.qs[k];
            let q0 = (b & 0x0F) as i32;
            let q1 = (b >> 4) as i32;
            let lane = (k >> 1) & 3;
            ip[lane] += q0 * (xb.qs[2 * k] as i32) + q1 * (xb.qs[2 * k + 1] as i32);
        }
        let scale = wb.d * xb.d;
        for l in 0..4 {
            acc[l] += (ip[l] as f32) * scale;
        }
        bias += -8.0f32 * wb.d * xb.s;
    }
    acc[0] + acc[1] + acc[2] + acc[3] + bias
}

pub fn dot_q8_1_int8_portable(w: &[BlockQ8G64], x: &[BlockQ8_1G64]) -> f32 {
    assert_eq!(w.len(), x.len());
    let mut acc = [0.0f32; 4];
    let mut bias = 0.0f32;
    for (wb, xb) in w.iter().zip(x.iter()) {
        let mut ip = [0i32; 4];
        for i in 0..64 {
            let wu = (wb.qs[i] as u8 ^ 0x80) as i32;
            ip[i & 3] += wu * (xb.qs[i] as i32);
        }
        let scale = wb.d * xb.d;
        for l in 0..4 {
            acc[l] += (ip[l] as f32) * scale;
        }
        bias += -128.0f32 * wb.d * xb.s;
    }
    acc[0] + acc[1] + acc[2] + acc[3] + bias
}

#[inline]
pub fn dot_q8_1_int4(w: &[BlockQ4G64], x: &[BlockQ8_1G64]) -> f32 {
    assert_eq!(w.len(), x.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_cascadelake_vnni() {
            // SAFETY: feature support verified above; lengths match.
            return unsafe { avx512_vnni::dot_q8_1_int4_avx512_vnni(w, x) };
        }
    }
    dot_q8_1_int4_portable(w, x)
}

#[inline]
pub fn dot_q8_1_int8(w: &[BlockQ8G64], x: &[BlockQ8_1G64]) -> f32 {
    assert_eq!(w.len(), x.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_cascadelake_vnni() {
            // SAFETY: feature support verified above; lengths match.
            return unsafe { avx512_vnni::dot_q8_1_int8_avx512_vnni(w, x) };
        }
    }
    dot_q8_1_int8_portable(w, x)
}

#[inline]
pub fn dot_q8_1_int4_raw_i32_vnni(w: &[BlockQ4G64], x: &[BlockQ8_1G64]) -> Option<i32> {
    assert_eq!(w.len(), x.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_cascadelake_vnni() {
            // SAFETY: feature support verified above; lengths match.
            return Some(unsafe { avx512_vnni::dot_q8_1_int4_raw_i32_avx512_vnni(w, x) });
        }
    }
    None
}

#[inline]
pub fn dot_q8_1_int8_biased_raw_i32_vnni(w: &[BlockQ8G64], x: &[BlockQ8_1G64]) -> Option<i32> {
    assert_eq!(w.len(), x.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_cascadelake_vnni() {
            // SAFETY: feature support verified above; lengths match.
            return Some(unsafe { avx512_vnni::dot_q8_1_int8_biased_raw_i32_avx512_vnni(w, x) });
        }
    }
    None
}
