//! `ti-roofline`: Phase 0 hardware roofline library & microbenchmarks for `tiberius`.
//!
//! Covers:
//! - Quantized `Q8_1 x INT4` and `Q8_1 x INT8` dot products with:
//!   - Scalar oracle (exact integer sum + f32 scaled dot product),
//!   - Portable tiled fallback (for macOS ARM64 dev/test parity and non-VNNI CPUs),
//!   - Cascade Lake `AVX-512 BW + VL + VNNI` (`vpdpbusd`) path with **zero VBMI instructions**.
//! - Optane `fsdax` `MAP_SHARED` `mmap` vs `O_DIRECT` `pread` random 4 KiB / 100 B gather benchmark.

#[cfg(target_arch = "x86_64")]
pub mod avx512_vnni;

pub mod io_bench;

/// 64-element Q8_1 activation block (`qs` aligned to 64 bytes).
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

/// Active CPU ISA tier selected at runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuKernelTier {
    Avx512BwVnniNoVbmi,
    PortableTiled,
}

/// Detect whether the host CPU supports Cascade Lake `AVX-512 F + BW + VL + VNNI`.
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

/// Quantize a slice of `f32` activations (length must be a multiple of 64) into `BlockQ8_1G64`.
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

/// Pack 64 `f32` weights into `BlockQ4G64` (`q in 0..15`, symmetric offset -8).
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

/// Pack 64 `f32` weights into `BlockQ8G64` (`qs in -127..127`).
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

/// Scalar oracle for `Q8_1 x INT4` (`BlockQ4G64`).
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

/// Scalar oracle raw `i32` inner product for `Q8_1 x INT4` (`sum_b sum_i q_i * x_i`).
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

/// Scalar oracle for `Q8_1 x INT8` (`BlockQ8G64`).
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

/// Scalar oracle raw `i32` inner product for `Q8_1 x INT8` with `+128` bias (`sum_b sum_i (w_i + 128) * x_i`).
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

/// Portable 4-way tiled fallback matching the block-wise f32 accumulation order.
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

/// Portable 4-way tiled fallback for `Q8_1 x INT8`.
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

/// Runtime-dispatched `Q8_1 x INT4` dot product (AVX-512 BW+VNNI on Cascade Lake, portable fallback otherwise).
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

/// Runtime-dispatched `Q8_1 x INT8` dot product (AVX-512 BW+VNNI on Cascade Lake, portable fallback otherwise).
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

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_f32(seed: u64, n: usize, scale: f32) -> Vec<f32> {
        let mut s = seed;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 32) as u32) as f32 / (u32::MAX as f32);
            out.push((u * 2.0 - 1.0) * scale);
        }
        out
    }

    #[test]
    fn q8_1_int4_and_int8_match_scalar_oracle() {
        let dim = 1536; // Hy4-Flash LatentMoE hidden/intermediate dimension (24 x 64-element blocks)
        let nb = dim / 64;

        let x_f32 = pseudo_f32(0xDEAD_BEEF_CAFE_BABEu64, dim, 3.5);
        let w4_f32 = pseudo_f32(0x1234_5678_9ABC_DEF0u64, dim, 0.75);
        let w8_f32 = pseudo_f32(0x0F1E_2D3C_4B5A_6978u64, dim, 0.75);

        let mut x_q8 = vec![
            BlockQ8_1G64 {
                qs: [0; 64],
                d: 0.0,
                s: 0.0,
            };
            nb
        ];
        let mut w_q4 = vec![
            BlockQ4G64 {
                d: 0.0,
                qs: [0; 32],
            };
            nb
        ];
        let mut w_q8 = vec![
            BlockQ8G64 {
                d: 0.0,
                qs: [0; 64],
            };
            nb
        ];

        quantize_q8_1_g64(&x_f32, &mut x_q8);
        quantize_q4_g64(&w4_f32, &mut w_q4);
        quantize_q8_g64(&w8_f32, &mut w_q8);

        let oracle_q4 = dot_q8_1_int4_scalar(&w_q4, &x_q8);
        let fast_q4 = dot_q8_1_int4(&w_q4, &x_q8);
        let rel_q4 = (fast_q4 - oracle_q4).abs() / (oracle_q4.abs() + 1e-6);
        assert!(
            rel_q4 < 1e-5,
            "Q8_1 x INT4 mismatch: fast={fast_q4}, oracle={oracle_q4}, rel={rel_q4}"
        );

        let oracle_q8 = dot_q8_1_int8_scalar(&w_q8, &x_q8);
        let fast_q8 = dot_q8_1_int8(&w_q8, &x_q8);
        let rel_q8 = (fast_q8 - oracle_q8).abs() / (oracle_q8.abs() + 1e-6);
        assert!(
            rel_q8 < 1e-5,
            "Q8_1 x INT8 mismatch: fast={fast_q8}, oracle={oracle_q8}, rel={rel_q8}"
        );

        #[cfg(target_arch = "x86_64")]
        if has_cascadelake_vnni() {
            unsafe {
                let raw4_simd = avx512_vnni::dot_q8_1_int4_raw_i32_avx512_vnni(&w_q4, &x_q8);
                let raw4_ref = dot_q8_1_int4_raw_i32_scalar(&w_q4, &x_q8);
                assert_eq!(raw4_simd, raw4_ref, "INT4 raw vpdpbusd sum must be bit-exact");

                let raw8_simd =
                    avx512_vnni::dot_q8_1_int8_biased_raw_i32_avx512_vnni(&w_q8, &x_q8);
                let raw8_ref = dot_q8_1_int8_biased_raw_i32_scalar(&w_q8, &x_q8);
                assert_eq!(raw8_simd, raw8_ref, "INT8 raw vpdpbusd sum must be bit-exact");
            }
        }
    }

    #[test]
    fn q8_1_int4_edge_cases_zero_and_extremes() {
        let x_f32 = vec![0.0f32; 128];
        let mut x_q8 = vec![
            BlockQ8_1G64 {
                qs: [0; 64],
                d: 0.0,
                s: 0.0,
            };
            2
        ];
        quantize_q8_1_g64(&x_f32, &mut x_q8);

        let w_q4 = vec![
            BlockQ4G64 {
                d: 1.5,
                qs: [0xF0; 32],
            };
            2
        ];
        assert_eq!(dot_q8_1_int4(&w_q4, &x_q8), 0.0);
        assert_eq!(dot_q8_1_int4_raw_i32_scalar(&w_q4, &x_q8), 0);

        // Non-zero constant extremes (+7 / -8 nibbles)
        let x_const = vec![1.0f32; 64];
        quantize_q8_1_g64(&x_const, &mut x_q8[..1]);
        let w_const = vec![BlockQ4G64 {
            d: 0.25,
            qs: [0xF0; 32], // even = 0 (represents -8), odd = 15 (represents +7)
        }];
        let got = dot_q8_1_int4(&w_const, &x_q8[..1]);
        let ref_val = dot_q8_1_int4_scalar(&w_const, &x_q8[..1]);
        assert!((got - ref_val).abs() < 1e-5);
    }
}
