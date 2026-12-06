use std::ffi::c_void;

use ti_cpu::{repack_sk_row_to_r4, SkCode, HY4_D};
use ti_cuda::CudaContext;

use crate::dfly2::{DflyLoopCtrl, DflyLoopOut, DFLY_TOPN_CANDS};

use super::ptx::Kernels;

struct TestRng(u64);

impl TestRng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    let u = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 127u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03FF) << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(u)
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = frac | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = (m >> shift) as u16;
        let round_bit = (m >> (shift - 1)) & 1;
        let rem = m & ((1u32 << (shift - 1)) - 1);
        let inc = if round_bit != 0 && (rem != 0 || (half & 1) != 0) {
            1
        } else {
            0
        };
        return sign | (half + inc);
    }
    let half = ((e as u16) << 10) | ((frac >> 13) as u16);
    let round_bit = (frac >> 12) & 1;
    let rem = frac & 0x0FFF;
    let inc = if round_bit != 0 && (rem != 0 || (half & 1) != 0) {
        1
    } else {
        0
    };
    sign | (half + inc)
}

fn rel_l2_f32(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x as f64) - (y as f64);
        num += d * d;
        den += (y as f64) * (y as f64);
    }
    (num / den.max(1e-30)).sqrt()
}

fn sk_code_id(code: SkCode) -> i32 {
    match code {
        SkCode::S3K => 3,
        SkCode::S4K => 4,
        SkCode::S5K => 5,
        SkCode::S6K => 6,
        SkCode::S8K => 8,
        other => panic!("unsupported GPU S_K code {:?}", other),
    }
}

fn gen_sk_row_matrix(rng: &mut TestRng, code: SkCode, n: usize, k: usize) -> Vec<u8> {
    let n_sb = k >> 8;
    let sb_b = code.superblock_bytes();
    let mut out = vec![0u8; n * n_sb * sb_b];
    let f16_scales: [u16; 4] = [0x3400, 0x3555, 0x3600, 0x3800];
    for r in 0..n {
        for s in 0..n_sb {
            let off = (r * n_sb + s) * sb_b;
            let dh = f16_scales[(rng.next_u64() as usize) & 3];
            out[off] = (dh & 0xFF) as u8;
            out[off + 1] = (dh >> 8) as u8;
            for g in 0..4 {
                out[off + 2 + g] = ((rng.next_u64() % 200) + 32) as u8;
            }
            for b in 6..sb_b {
                out[off + b] = (rng.next_u64() & 0xFF) as u8;
            }
        }
    }
    out
}

pub fn run_wave10_gpu_kernel_self_tests() -> Result<(), String> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.new_stream()?;
    let kernels = Kernels::load(&ctx)?;
    let mut rng = TestRng(0x5741_5645_3130_5F54);
    let sk_codes = [
        SkCode::S3K,
        SkCode::S4K,
        SkCode::S5K,
        SkCode::S6K,
        SkCode::S8K,
    ];

    {
        let n = 64usize;
        let k = 1024usize;
        let n_sb = k >> 8;
        let d_f16_ref = ctx.alloc_bytes(n * k * 2)?;
        let d_f16_soa = ctx.alloc_bytes(n * k * 2)?;
        let d_f16_r4 = ctx.alloc_bytes(n * k * 2)?;
        for &code in &sk_codes {
            let cid = sk_code_id(code);
            let row_w = gen_sk_row_matrix(&mut rng, code, n, k);
            let mut r4_w = vec![0u8; row_w.len()];
            repack_sk_row_to_r4(code, n, n_sb, &row_w, &mut r4_w);

            let d_row = ctx.alloc_bytes(row_w.len())?;
            let d_r4 = ctx.alloc_bytes(r4_w.len())?;
            let d_ref_soa = ctx.alloc_bytes(row_w.len())?;
            let d_oop_soa = ctx.alloc_bytes(row_w.len())?;
            let d_inp_soa = ctx.alloc_bytes(row_w.len())?;
            d_row.upload_async(&row_w, &stream)?;
            d_r4.upload_async(&r4_w, &stream)?;
            d_inp_soa.upload_async(&r4_w, &stream)?;

            let (mut n_i, mut k_i, mut cid_i) = (n as i32, k as i32, cid);
            {
                let (mut ps, mut pd) = (d_row.as_device_ptr(), d_ref_soa.as_device_ptr());
                // SAFETY: d_row and d_ref_soa hold n x k weights for RowMajor->SoA8 repack.
                unsafe {
                    let mut a: [*mut c_void; 5] = [
                        &mut ps as *mut _ as *mut c_void,
                        &mut pd as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut cid_i as *mut _ as *mut c_void,
                    ];
                    kernels.k_repack_sk_soa8_oop.launch(
                        ((n >> 3) as u32, n_sb as u32, 1),
                        (64, 1, 1),
                        0,
                        &stream,
                        &mut a,
                    )?;
                }
            }
            {
                let (mut ps, mut pd) = (d_r4.as_device_ptr(), d_oop_soa.as_device_ptr());
                // SAFETY: d_r4 and d_oop_soa hold n x k weights for R4->SoA8 OOP repack.
                unsafe {
                    let mut a: [*mut c_void; 5] = [
                        &mut ps as *mut _ as *mut c_void,
                        &mut pd as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut cid_i as *mut _ as *mut c_void,
                    ];
                    kernels.k_repack_sk_r4_to_soa8_oop.launch(
                        ((n >> 3) as u32, n_sb as u32, 1),
                        (64, 1, 1),
                        0,
                        &stream,
                        &mut a,
                    )?;
                }
            }
            {
                let mut pw = d_inp_soa.as_device_ptr();
                // SAFETY: d_inp_soa holds n x k R4 weights for in-place R4->SoA8 repack.
                unsafe {
                    let mut a: [*mut c_void; 4] = [
                        &mut pw as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut cid_i as *mut _ as *mut c_void,
                    ];
                    kernels.k_repack_sk_r4_to_soa8_inplace.launch(
                        ((n >> 3) as u32, n_sb as u32, 1),
                        (64, 1, 1),
                        0,
                        &stream,
                        &mut a,
                    )?;
                }
            }

            {
                let (mut pw, mut po) = (d_row.as_device_ptr(), d_f16_ref.as_device_ptr());
                // SAFETY: d_row and d_f16_ref hold n x k elements for v4 FP16 dequant.
                unsafe {
                    let mut a: [*mut c_void; 5] = [
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut cid_i as *mut _ as *mut c_void,
                    ];
                    kernels.k_dequant_sk_f16_v4.launch(
                        (((n * n_sb + 7) / 8) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &stream,
                        &mut a,
                    )?;
                }
            }
            {
                let (mut pw, mut po) = (d_ref_soa.as_device_ptr(), d_f16_soa.as_device_ptr());
                // SAFETY: d_ref_soa and d_f16_soa hold n x k elements for SoA8 FP16 dequant.
                unsafe {
                    let mut a: [*mut c_void; 5] = [
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut cid_i as *mut _ as *mut c_void,
                    ];
                    kernels.k_dequant_sk_soa8_f16.launch(
                        (((n >> 3) * n_sb) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &stream,
                        &mut a,
                    )?;
                }
            }
            {
                let (mut pw, mut po) = (d_r4.as_device_ptr(), d_f16_r4.as_device_ptr());
                // SAFETY: d_r4 and d_f16_r4 hold n x k elements for R4 FP16 dequant.
                unsafe {
                    let mut a: [*mut c_void; 5] = [
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut cid_i as *mut _ as *mut c_void,
                    ];
                    kernels.k_dequant_sk_r4_f16.launch(
                        (((n >> 3) * n_sb) as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &stream,
                        &mut a,
                    )?;
                }
            }

            let mut ref_soa = vec![0u8; row_w.len()];
            let mut oop_soa = vec![0u8; row_w.len()];
            let mut inp_soa = vec![0u8; row_w.len()];
            let mut f16_ref = vec![0u16; n * k];
            let mut f16_soa = vec![0u16; n * k];
            let mut f16_r4 = vec![0u16; n * k];
            d_ref_soa.download_at_async(0, &mut ref_soa, &stream)?;
            d_oop_soa.download_at_async(0, &mut oop_soa, &stream)?;
            d_inp_soa.download_at_async(0, &mut inp_soa, &stream)?;
            d_f16_ref.download_at_async(0, &mut f16_ref, &stream)?;
            d_f16_soa.download_at_async(0, &mut f16_soa, &stream)?;
            d_f16_r4.download_at_async(0, &mut f16_r4, &stream)?;
            stream.synchronize()?;

            if oop_soa != ref_soa {
                return Err(format!("k_repack_sk_r4_to_soa8_oop mismatch for {:?}", code));
            }
            if inp_soa != ref_soa {
                return Err(format!(
                    "k_repack_sk_r4_to_soa8_inplace mismatch for {:?}",
                    code
                ));
            }
            if f16_r4 != f16_ref || f16_r4 != f16_soa {
                return Err(format!("k_dequant_sk_r4_f16 mismatch for {:?}", code));
            }
        }
    }

    {
        let gu_code = SkCode::S4K;
        let dn_code = SkCode::S5K;
        let gu_row = gen_sk_row_matrix(&mut rng, gu_code, 2 * HY4_D, HY4_D);
        let dn_row = gen_sk_row_matrix(&mut rng, dn_code, HY4_D, HY4_D);
        let mut gu_r4 = vec![0u8; gu_row.len()];
        let mut dn_r4 = vec![0u8; dn_row.len()];
        repack_sk_row_to_r4(gu_code, 2 * HY4_D, HY4_D >> 8, &gu_row, &mut gu_r4);
        repack_sk_row_to_r4(dn_code, HY4_D, HY4_D >> 8, &dn_row, &mut dn_r4);

        let d_gu_ref = ctx.alloc_bytes(gu_row.len())?;
        let d_dn_ref = ctx.alloc_bytes(dn_row.len())?;
        let d_gu_r4 = ctx.alloc_bytes(gu_r4.len())?;
        let d_dn_r4 = ctx.alloc_bytes(dn_r4.len())?;
        d_gu_ref.upload_async(&gu_row, &stream)?;
        d_dn_ref.upload_async(&dn_row, &stream)?;
        d_gu_r4.upload_async(&gu_r4, &stream)?;
        d_dn_r4.upload_async(&dn_r4, &stream)?;

        let (mut d_i, mut gc, mut dc) = (
            HY4_D as i32,
            sk_code_id(gu_code),
            sk_code_id(dn_code),
        );
        {
            let (mut pgu, mut pdn) = (d_gu_ref.as_device_ptr(), d_dn_ref.as_device_ptr());
            let smem = (8
                * (HY4_D >> 8)
                * gu_code.superblock_bytes().max(dn_code.superblock_bytes())) as u32;
            let grid_x = (((2 * HY4_D) >> 3) + (HY4_D >> 3)) as u32;
            // SAFETY: d_gu_ref and d_dn_ref hold expert RowMajor matrices for in-place repack.
            unsafe {
                let mut a: [*mut c_void; 5] = [
                    &mut pgu as *mut _ as *mut c_void,
                    &mut pdn as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut gc as *mut _ as *mut c_void,
                    &mut dc as *mut _ as *mut c_void,
                ];
                kernels.k_repack_expert_soa8_inplace.launch(
                    (grid_x, 1, 1),
                    (128, 1, 1),
                    smem,
                    &stream,
                    &mut a,
                )?;
            }
        }
        {
            let (mut pgu, mut pdn) = (d_gu_r4.as_device_ptr(), d_dn_r4.as_device_ptr());
            let grid_x = ((((2 * HY4_D) >> 3) + (HY4_D >> 3)) * (HY4_D >> 8)) as u32;
            // SAFETY: d_gu_r4 and d_dn_r4 hold expert R4 matrices for 0-SMEM in-place repack.
            unsafe {
                let mut a: [*mut c_void; 5] = [
                    &mut pgu as *mut _ as *mut c_void,
                    &mut pdn as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut gc as *mut _ as *mut c_void,
                    &mut dc as *mut _ as *mut c_void,
                ];
                kernels.k_repack_expert_r4_to_soa8_inplace.launch(
                    (grid_x.min(136), 1, 1),
                    (64, 1, 1),
                    0,
                    &stream,
                    &mut a,
                )?;
            }
        }
        let mut h_gu_ref = vec![0u8; gu_row.len()];
        let mut h_dn_ref = vec![0u8; dn_row.len()];
        let mut h_gu_r4 = vec![0u8; gu_r4.len()];
        let mut h_dn_r4 = vec![0u8; dn_r4.len()];
        d_gu_ref.download_at_async(0, &mut h_gu_ref, &stream)?;
        d_dn_ref.download_at_async(0, &mut h_dn_ref, &stream)?;
        d_gu_r4.download_at_async(0, &mut h_gu_r4, &stream)?;
        d_dn_r4.download_at_async(0, &mut h_dn_r4, &stream)?;
        stream.synchronize()?;
        if h_gu_r4 != h_gu_ref || h_dn_r4 != h_dn_ref {
            return Err("k_repack_expert_r4_to_soa8_inplace mismatch vs RowMajor".to_string());
        }
    }

    {
        let n = 128usize;
        let k = 1024usize;
        let max_m = 8usize;
        let x_host: Vec<f32> = (0..max_m * k).map(|_| rng.next_f32(1.0)).collect();
        let d_x = ctx.alloc_bytes(x_host.len() * 4)?;
        let d_q12 = ctx.alloc_bytes(max_m * k * 2)?;
        let d_ds4 = ctx.alloc_bytes(max_m * (k / 64) * 16)?;
        let d_y_ref = ctx.alloc_bytes(max_m * n * 4)?;
        let d_y_test = ctx.alloc_bytes(max_m * n * 4)?;
        d_x.upload_async(&x_host, &stream)?;

        let mut soa_bufs = Vec::with_capacity(sk_codes.len());
        for &code in &sk_codes {
            let cid = sk_code_id(code);
            let row_w = gen_sk_row_matrix(&mut rng, code, n, k);
            let d_row = ctx.alloc_bytes(row_w.len())?;
            let d_soa = ctx.alloc_bytes(row_w.len())?;
            d_row.upload_async(&row_w, &stream)?;
            let (mut ps, mut pd, mut n_i, mut k_i, mut cid_i) = (
                d_row.as_device_ptr(),
                d_soa.as_device_ptr(),
                n as i32,
                k as i32,
                cid,
            );
            // SAFETY: d_row and d_soa hold n x k weights for SoA8 repack.
            unsafe {
                let mut a: [*mut c_void; 5] = [
                    &mut ps as *mut _ as *mut c_void,
                    &mut pd as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut cid_i as *mut _ as *mut c_void,
                ];
                kernels.k_repack_sk_soa8_oop.launch(
                    ((n >> 3) as u32, (k >> 8) as u32, 1),
                    (64, 1, 1),
                    0,
                    &stream,
                    &mut a,
                )?;
            }
            soa_bufs.push((code, d_soa));
        }

        for hi in [0i32, 1i32] {
            for m in 5usize..=8 {
                let (mut px, mut pq12, mut pds4, mut k_i, mut m_i, mut hi_i) = (
                    d_x.as_device_ptr(),
                    d_q12.as_device_ptr(),
                    d_ds4.as_device_ptr(),
                    k as i32,
                    m as i32,
                    hi,
                );
                // SAFETY: d_x, d_q12, and d_ds4 hold m rows of k elements.
                unsafe {
                    let mut qa: [*mut c_void; 6] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pq12 as *mut _ as *mut c_void,
                        &mut pds4 as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut hi_i as *mut _ as *mut c_void,
                    ];
                    kernels.k_quant.launch(
                        ((((k / 64) + 3) / 4) as u32, m as u32, 1),
                        (128, 1, 1),
                        0,
                        &stream,
                        &mut qa,
                    )?;
                }

                for (code, d_soa) in &soa_bufs {
                    let (f_r2, f_r4_m8, f_sk4_r2, f_sk4_m8) = match *code {
                        SkCode::S3K => (
                            &kernels.k_s3k_soa8_r2,
                            &kernels.k_s3k_soa8_r4_m8,
                            &kernels.k_s3k_soa8_sk4_r2,
                            &kernels.k_s3k_soa8_sk4_m8,
                        ),
                        SkCode::S4K => (
                            &kernels.k_s4k_soa8_r2,
                            &kernels.k_s4k_soa8_r4_m8,
                            &kernels.k_s4k_soa8_sk4_r2,
                            &kernels.k_s4k_soa8_sk4_m8,
                        ),
                        SkCode::S5K => (
                            &kernels.k_s5k_soa8_r2,
                            &kernels.k_s5k_soa8_r4_m8,
                            &kernels.k_s5k_soa8_sk4_r2,
                            &kernels.k_s5k_soa8_sk4_m8,
                        ),
                        SkCode::S6K => (
                            &kernels.k_s6k_soa8_r2,
                            &kernels.k_s6k_soa8_r4_m8,
                            &kernels.k_s6k_soa8_sk4_r2,
                            &kernels.k_s6k_soa8_sk4_m8,
                        ),
                        SkCode::S8K => (
                            &kernels.k_s8k_soa8_r2,
                            &kernels.k_s8k_soa8_r4_m8,
                            &kernels.k_s8k_soa8_sk4_r2,
                            &kernels.k_s8k_soa8_sk4_m8,
                        ),
                        _ => unreachable!(),
                    };
                    let mut pw = d_soa.as_device_ptr();
                    let mut py_ref = d_y_ref.as_device_ptr();
                    let mut py_test = d_y_test.as_device_ptr();
                    let mut n_i = n as i32;
                    // SAFETY: SoA8 weight, Q8 scratch, and y outputs hold m x n elements.
                    unsafe {
                        let mut a_ref: [*mut c_void; 8] = [
                            &mut pw as *mut _ as *mut c_void,
                            &mut pq12 as *mut _ as *mut c_void,
                            &mut pds4 as *mut _ as *mut c_void,
                            &mut py_ref as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut hi_i as *mut _ as *mut c_void,
                        ];
                        f_r2.launch(((n / 8) as u32, 1, 1), (128, 1, 1), 0, &stream, &mut a_ref)?;
                        let mut a_tst: [*mut c_void; 8] = [
                            &mut pw as *mut _ as *mut c_void,
                            &mut pq12 as *mut _ as *mut c_void,
                            &mut pds4 as *mut _ as *mut c_void,
                            &mut py_test as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut hi_i as *mut _ as *mut c_void,
                        ];
                        f_r4_m8.launch(
                            ((n / 16) as u32, 1, 1),
                            (128, 1, 1),
                            0,
                            &stream,
                            &mut a_tst,
                        )?;
                    }
                    let mut y_ref = vec![0.0f32; m * n];
                    let mut y_tst = vec![0.0f32; m * n];
                    d_y_ref.download_at_async(0, &mut y_ref, &stream)?;
                    d_y_test.download_at_async(0, &mut y_tst, &stream)?;
                    stream.synchronize()?;
                    let err_r4 = rel_l2_f32(&y_tst, &y_ref);
                    if err_r4 > 1e-5 {
                        return Err(format!(
                            "r4_m8 parity fail {:?} m={m} hi={hi}: rel_l2={err_r4:.3e}",
                            code
                        ));
                    }

                    // SAFETY: SoA8 weight, Q8 scratch, and y outputs hold m x n elements for sk4 comparison.
                    unsafe {
                        let mut a_ref: [*mut c_void; 8] = [
                            &mut pw as *mut _ as *mut c_void,
                            &mut pq12 as *mut _ as *mut c_void,
                            &mut pds4 as *mut _ as *mut c_void,
                            &mut py_ref as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut hi_i as *mut _ as *mut c_void,
                        ];
                        f_sk4_r2.launch(
                            ((n / 2) as u32, 1, 1),
                            (128, 1, 1),
                            0,
                            &stream,
                            &mut a_ref,
                        )?;
                        let mut a_tst: [*mut c_void; 8] = [
                            &mut pw as *mut _ as *mut c_void,
                            &mut pq12 as *mut _ as *mut c_void,
                            &mut pds4 as *mut _ as *mut c_void,
                            &mut py_test as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut hi_i as *mut _ as *mut c_void,
                        ];
                        f_sk4_m8.launch(
                            ((n / 4) as u32, 1, 1),
                            (128, 1, 1),
                            0,
                            &stream,
                            &mut a_tst,
                        )?;
                    }
                    d_y_ref.download_at_async(0, &mut y_ref, &stream)?;
                    d_y_test.download_at_async(0, &mut y_tst, &stream)?;
                    stream.synchronize()?;
                    let err_sk4 = rel_l2_f32(&y_tst, &y_ref);
                    if err_sk4 > 1e-5 {
                        return Err(format!(
                            "sk4_m8 parity fail {:?} m={m} hi={hi}: rel_l2={err_sk4:.3e}",
                            code
                        ));
                    }
                }

                let (n_qa, n_kva, n_g) = (64usize, 64usize, 128usize);
                let d_yqa_r = ctx.alloc_bytes(m * n_qa * 4)?;
                let d_ykva_r = ctx.alloc_bytes(m * n_kva * 4)?;
                let d_yg_r = ctx.alloc_bytes(m * n_g * 4)?;
                let d_yqa_t = ctx.alloc_bytes(m * n_qa * 4)?;
                let d_ykva_t = ctx.alloc_bytes(m * n_kva * 4)?;
                let d_yg_t = ctx.alloc_bytes(m * n_g * 4)?;
                let (mut w_qa, mut c_qa) = (soa_bufs[1].1.as_device_ptr(), 4i32);
                let (mut w_kva, mut c_kva) = (soa_bufs[2].1.as_device_ptr(), 5i32);
                let (mut w_g, mut c_g) = (soa_bufs[0].1.as_device_ptr(), 3i32);
                let (mut n_qa_i, mut n_kva_i, mut n_g_i) = (n_qa as i32, n_kva as i32, n_g as i32);
                let (mut y_qa_r, mut y_kva_r, mut y_g_r) = (
                    d_yqa_r.as_device_ptr(),
                    d_ykva_r.as_device_ptr(),
                    d_yg_r.as_device_ptr(),
                );
                let (mut y_qa_t, mut y_kva_t, mut y_g_t) = (
                    d_yqa_t.as_device_ptr(),
                    d_ykva_t.as_device_ptr(),
                    d_yg_t.as_device_ptr(),
                );
                // SAFETY: SoA8 weights and output slices cover m rows for QKVG and RGRD fused kernels.
                unsafe {
                    let mut ar: [*mut c_void; 17] = [
                        &mut w_qa as *mut _ as *mut c_void,
                        &mut y_qa_r as *mut _ as *mut c_void,
                        &mut n_qa_i as *mut _ as *mut c_void,
                        &mut c_qa as *mut _ as *mut c_void,
                        &mut w_kva as *mut _ as *mut c_void,
                        &mut y_kva_r as *mut _ as *mut c_void,
                        &mut n_kva_i as *mut _ as *mut c_void,
                        &mut c_kva as *mut _ as *mut c_void,
                        &mut w_g as *mut _ as *mut c_void,
                        &mut y_g_r as *mut _ as *mut c_void,
                        &mut n_g_i as *mut _ as *mut c_void,
                        &mut c_g as *mut _ as *mut c_void,
                        &mut pq12 as *mut _ as *mut c_void,
                        &mut pds4 as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut hi_i as *mut _ as *mut c_void,
                    ];
                    kernels.k_attn_qkvg_soa8_m8.launch(
                        ((n_qa / 2 + n_kva / 2 + n_g / 8) as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        &stream,
                        &mut ar,
                    )?;
                    let mut at: [*mut c_void; 17] = [
                        &mut w_qa as *mut _ as *mut c_void,
                        &mut y_qa_t as *mut _ as *mut c_void,
                        &mut n_qa_i as *mut _ as *mut c_void,
                        &mut c_qa as *mut _ as *mut c_void,
                        &mut w_kva as *mut _ as *mut c_void,
                        &mut y_kva_t as *mut _ as *mut c_void,
                        &mut n_kva_i as *mut _ as *mut c_void,
                        &mut c_kva as *mut _ as *mut c_void,
                        &mut w_g as *mut _ as *mut c_void,
                        &mut y_g_t as *mut _ as *mut c_void,
                        &mut n_g_i as *mut _ as *mut c_void,
                        &mut c_g as *mut _ as *mut c_void,
                        &mut pq12 as *mut _ as *mut c_void,
                        &mut pds4 as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut hi_i as *mut _ as *mut c_void,
                    ];
                    kernels.k_attn_qkvg_soa8_r4_m8.launch(
                        ((n_qa / 4 + n_kva / 4 + n_g / 16) as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        &stream,
                        &mut at,
                    )?;
                }
                let mut h_qa_r = vec![0.0f32; m * n_qa];
                let mut h_qa_t = vec![0.0f32; m * n_qa];
                let mut h_kva_r = vec![0.0f32; m * n_kva];
                let mut h_kva_t = vec![0.0f32; m * n_kva];
                let mut h_g_r = vec![0.0f32; m * n_g];
                let mut h_g_t = vec![0.0f32; m * n_g];
                d_yqa_r.download_at_async(0, &mut h_qa_r, &stream)?;
                d_yqa_t.download_at_async(0, &mut h_qa_t, &stream)?;
                d_ykva_r.download_at_async(0, &mut h_kva_r, &stream)?;
                d_ykva_t.download_at_async(0, &mut h_kva_t, &stream)?;
                d_yg_r.download_at_async(0, &mut h_g_r, &stream)?;
                d_yg_t.download_at_async(0, &mut h_g_t, &stream)?;
                stream.synchronize()?;
                if rel_l2_f32(&h_qa_t, &h_qa_r) > 1e-5
                    || rel_l2_f32(&h_kva_t, &h_kva_r) > 1e-5
                    || rel_l2_f32(&h_g_t, &h_g_r) > 1e-5
                {
                    return Err(format!("k_attn_qkvg_soa8_r4_m8 parity fail m={m} hi={hi}"));
                }

                // SAFETY: SoA8 weights and output slices cover m rows for rg_rd_r4_m8 vs rg_rd_m8.
                unsafe {
                    let mut ar: [*mut c_void; 13] = [
                        &mut w_qa as *mut _ as *mut c_void,
                        &mut y_qa_r as *mut _ as *mut c_void,
                        &mut n_qa_i as *mut _ as *mut c_void,
                        &mut c_qa as *mut _ as *mut c_void,
                        &mut w_kva as *mut _ as *mut c_void,
                        &mut y_kva_r as *mut _ as *mut c_void,
                        &mut n_kva_i as *mut _ as *mut c_void,
                        &mut c_kva as *mut _ as *mut c_void,
                        &mut pq12 as *mut _ as *mut c_void,
                        &mut pds4 as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut hi_i as *mut _ as *mut c_void,
                    ];
                    kernels.k_mlp_rg_rd_soa8_m8.launch(
                        ((n_qa / 2 + n_kva / 2) as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        &stream,
                        &mut ar,
                    )?;
                    let mut at: [*mut c_void; 13] = [
                        &mut w_qa as *mut _ as *mut c_void,
                        &mut y_qa_t as *mut _ as *mut c_void,
                        &mut n_qa_i as *mut _ as *mut c_void,
                        &mut c_qa as *mut _ as *mut c_void,
                        &mut w_kva as *mut _ as *mut c_void,
                        &mut y_kva_t as *mut _ as *mut c_void,
                        &mut n_kva_i as *mut _ as *mut c_void,
                        &mut c_kva as *mut _ as *mut c_void,
                        &mut pq12 as *mut _ as *mut c_void,
                        &mut pds4 as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut hi_i as *mut _ as *mut c_void,
                    ];
                    kernels.k_mlp_rg_rd_soa8_r4_m8.launch(
                        ((n_qa / 4 + n_kva / 4) as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        &stream,
                        &mut at,
                    )?;
                }
                d_yqa_r.download_at_async(0, &mut h_qa_r, &stream)?;
                d_yqa_t.download_at_async(0, &mut h_qa_t, &stream)?;
                d_ykva_r.download_at_async(0, &mut h_kva_r, &stream)?;
                d_ykva_t.download_at_async(0, &mut h_kva_t, &stream)?;
                stream.synchronize()?;
                if rel_l2_f32(&h_qa_t, &h_qa_r) > 1e-5 || rel_l2_f32(&h_kva_t, &h_kva_r) > 1e-5 {
                    return Err(format!("k_mlp_rg_rd_soa8_r4_m8 parity fail m={m} hi={hi}"));
                }
            }
        }
    }

    {
        let n_cands = DFLY_TOPN_CANDS;
        let cand_ids: Vec<i32> = (0..n_cands as i32).map(|i| 1000 + i * 7).collect();
        let cand_scores: Vec<f32> = (0..n_cands).map(|_| rng.next_f32(5.0)).collect();
        let mut best_i = 0usize;
        for i in 1..n_cands {
            if cand_scores[i] > cand_scores[best_i] {
                best_i = i;
            }
        }
        let d_cids = ctx.alloc_bytes(n_cands * 4)?;
        let d_csc = ctx.alloc_bytes(n_cands * 4)?;
        let d_ctrl = ctx.alloc_bytes(core::mem::size_of::<DflyLoopCtrl>().max(64))?;
        let d_out = ctx.alloc_bytes(core::mem::size_of::<DflyLoopOut>().max(64))?;
        d_cids.upload_async(&cand_ids, &stream)?;
        d_csc.upload_async(&cand_scores, &stream)?;

        let ctrl_greedy = DflyLoopCtrl {
            u_draws: [-1.0; 8],
            inv_temp: 0.0,
            top_p: 1.0,
            top_k: 1,
            cont_thr: 0.25,
        };
        // SAFETY: DflyLoopCtrl is #[repr(C)] POD.
        let ctrl_bytes = unsafe {
            core::slice::from_raw_parts(
                &ctrl_greedy as *const DflyLoopCtrl as *const u8,
                core::mem::size_of::<DflyLoopCtrl>(),
            )
        };
        d_ctrl.upload_at_async(0, ctrl_bytes, &stream)?;
        let (mut pc, mut ps, mut pctrl, mut pout) = (
            d_cids.as_device_ptr(),
            d_csc.as_device_ptr(),
            d_ctrl.as_device_ptr(),
            d_out.as_device_ptr(),
        );
        let (mut n_i, mut step0) = (n_cands as i32, 0i32);
        // SAFETY: cand_ids, cand_scores, DflyLoopCtrl, and DflyLoopOut are valid device buffers.
        unsafe {
            let mut a: [*mut c_void; 6] = [
                &mut pc as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut pctrl as *mut _ as *mut c_void,
                &mut pout as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut step0 as *mut _ as *mut c_void,
            ];
            kernels
                .k_dfly_pick_cand_step
                .launch((1, 1, 1), (64, 1, 1), 0, &stream, &mut a)?;
        }
        let mut h_out = DflyLoopOut::default();
        // SAFETY: DflyLoopOut is #[repr(C)] POD.
        let out_mut = unsafe {
            core::slice::from_raw_parts_mut(
                &mut h_out as *mut DflyLoopOut as *mut u8,
                core::mem::size_of::<DflyLoopOut>(),
            )
        };
        d_out.download_at_async(0, out_mut, &stream)?;
        stream.synchronize()?;
        if h_out.draft_n != 1
            || h_out.stop_flag != 0
            || h_out.toks[0] != cand_ids[best_i]
            || h_out.q_counts[0] != 0
        {
            return Err(format!(
                "k_dfly_pick_cand_step greedy fail got tok={} expected={}",
                h_out.toks[0], cand_ids[best_i]
            ));
        }

        let ctrl_stoch = DflyLoopCtrl {
            u_draws: [0.37, 0.51, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0],
            inv_temp: 1.25,
            top_p: 0.90,
            top_k: 32,
            cont_thr: 0.25,
        };
        // SAFETY: DflyLoopCtrl is #[repr(C)] POD.
        let ctrl_s_bytes = unsafe {
            core::slice::from_raw_parts(
                &ctrl_stoch as *const DflyLoopCtrl as *const u8,
                core::mem::size_of::<DflyLoopCtrl>(),
            )
        };
        d_ctrl.upload_at_async(0, ctrl_s_bytes, &stream)?;
        // SAFETY: stochastic k_dfly_pick_cand_step buffers are valid.
        unsafe {
            let mut a: [*mut c_void; 6] = [
                &mut pc as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut pctrl as *mut _ as *mut c_void,
                &mut pout as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut step0 as *mut _ as *mut c_void,
            ];
            kernels
                .k_dfly_pick_cand_step
                .launch((1, 1, 1), (64, 1, 1), 0, &stream, &mut a)?;
        }
        // SAFETY: DflyLoopOut is #[repr(C)] POD.
        let out_mut2 = unsafe {
            core::slice::from_raw_parts_mut(
                &mut h_out as *mut DflyLoopOut as *mut u8,
                core::mem::size_of::<DflyLoopOut>(),
            )
        };
        d_out.download_at_async(0, out_mut2, &stream)?;
        stream.synchronize()?;
        let qc = h_out.q_counts[0] as usize;
        if h_out.draft_n != 1 || qc == 0 || qc > 32 {
            return Err(format!("k_dfly_pick_cand_step stochastic bad count={qc}"));
        }
        let sum_q: f64 = h_out.q_probs[0][..qc].iter().map(|&p| p as f64).sum();
        let tok_in_q = h_out.q_ids[0][..qc].contains(&h_out.toks[0]);
        if (sum_q - 1.0).abs() > 1e-4 || !tok_in_q {
            return Err(format!(
                "k_dfly_pick_cand_step stochastic fail sum_q={sum_q} tok_in_q={tok_in_q}"
            ));
        }
        h_out.stop_flag = 1;
        // SAFETY: DflyLoopOut is #[repr(C)] POD.
        let out_ro = unsafe {
            core::slice::from_raw_parts(
                &h_out as *const DflyLoopOut as *const u8,
                core::mem::size_of::<DflyLoopOut>(),
            )
        };
        d_out.upload_at_async(0, out_ro, &stream)?;
        let mut step1 = 1i32;
        // SAFETY: stop_flag guard check on step_idx=1.
        unsafe {
            let mut a: [*mut c_void; 6] = [
                &mut pc as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut pctrl as *mut _ as *mut c_void,
                &mut pout as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut step1 as *mut _ as *mut c_void,
            ];
            kernels
                .k_dfly_pick_cand_step
                .launch((1, 1, 1), (64, 1, 1), 0, &stream, &mut a)?;
        }
        // SAFETY: DflyLoopOut is #[repr(C)] POD.
        let out_mut3 = unsafe {
            core::slice::from_raw_parts_mut(
                &mut h_out as *mut DflyLoopOut as *mut u8,
                core::mem::size_of::<DflyLoopOut>(),
            )
        };
        d_out.download_at_async(0, out_mut3, &stream)?;
        stream.synchronize()?;
        if h_out.draft_n != 1 {
            return Err(format!(
                "k_dfly_pick_cand_step stop_flag guard failed draft_n={}",
                h_out.draft_n
            ));
        }
    }

    {
        let m = 4usize;
        let v = 16_384usize;
        let cap = 4096usize;
        let n_parts = 32usize;
        let logits: Vec<f32> = (0..m * v)
            .map(|i| {
                let row = i / v;
                let col = i % v;
                let base = rng.next_f32(3.5);
                if col == 17 + row * 111 {
                    base + 14.0
                } else {
                    base
                }
            })
            .collect();
        let row_margins = [0.0f32, 8.0, 12.0, 16.0];
        let row_inv_temps = [0.0f32, 1.0, 1.25, 0.8];

        let d_lg = ctx.alloc_bytes(logits.len() * 4)?;
        let d_pm = ctx.alloc_bytes(m * n_parts * 4)?;
        let d_om = ctx.alloc_bytes(m * 4)?;
        let d_cnt = ctx.alloc_bytes(m * 4)?;
        let d_se = ctx.alloc_bytes(m * 4)?;
        let d_rm = ctx.alloc_bytes(m * 4)?;
        let d_rit = ctx.alloc_bytes(m * 4)?;
        let d_ids = ctx.alloc_bytes(m * cap * 4)?;
        let d_vals = ctx.alloc_bytes(m * cap * 4)?;
        d_lg.upload_async(&logits, &stream)?;
        d_rm.upload_async(&row_margins, &stream)?;
        d_rit.upload_async(&row_inv_temps, &stream)?;

        let (mut plg, mut ppm, mut pom, mut pids, mut pvals, mut pcnt, mut pse, mut prm, mut prit) = (
            d_lg.as_device_ptr(),
            d_pm.as_device_ptr(),
            d_om.as_device_ptr(),
            d_ids.as_device_ptr(),
            d_vals.as_device_ptr(),
            d_cnt.as_device_ptr(),
            d_se.as_device_ptr(),
            d_rm.as_device_ptr(),
            d_rit.as_device_ptr(),
        );
        let (mut v_i, mut m_i, mut mg_f, mut it_f, mut cap_i, mut np_i) = (
            v as i32,
            m as i32,
            0.0f32,
            0.0f32,
            cap as i32,
            n_parts as i32,
        );
        // SAFETY: logits, partial max, sum_exp, and compact filter buffers cover m rows of v logits.
        unsafe {
            let mut am: [*mut c_void; 5] = [
                &mut plg as *mut _ as *mut c_void,
                &mut ppm as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
            ];
            kernels.k_hy4_logits_max_part.launch(
                (n_parts as u32, m as u32, 1),
                (256, 1, 1),
                0,
                &stream,
                &mut am,
            )?;
            let mut af: [*mut c_void; 6] = [
                &mut ppm as *mut _ as *mut c_void,
                &mut pom as *mut _ as *mut c_void,
                &mut pcnt as *mut _ as *mut c_void,
                &mut pse as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
            ];
            kernels.k_hy4_logits_max_finish_v2.launch(
                (m as u32, 1, 1),
                (32, 1, 1),
                0,
                &stream,
                &mut af,
            )?;
            let mut ac: [*mut c_void; 14] = [
                &mut plg as *mut _ as *mut c_void,
                &mut pom as *mut _ as *mut c_void,
                &mut pids as *mut _ as *mut c_void,
                &mut pvals as *mut _ as *mut c_void,
                &mut pcnt as *mut _ as *mut c_void,
                &mut pse as *mut _ as *mut c_void,
                &mut prm as *mut _ as *mut c_void,
                &mut prit as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut mg_f as *mut _ as *mut c_void,
                &mut it_f as *mut _ as *mut c_void,
                &mut cap_i as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
            ];
            kernels.k_hy4_logits_compact_filter_v2.launch(
                (n_parts as u32, m as u32, 1),
                (256, 1, 1),
                0,
                &stream,
                &mut ac,
            )?;
        }
        let mut h_cnt = vec![0u32; m];
        let mut h_se = vec![0.0f32; m];
        let mut h_ids = vec![0i32; m * cap];
        let mut h_vals = vec![0.0f32; m * cap];
        d_cnt.download_at_async(0, &mut h_cnt, &stream)?;
        d_se.download_at_async(0, &mut h_se, &stream)?;
        d_ids.download_at_async(0, &mut h_ids, &stream)?;
        d_vals.download_at_async(0, &mut h_vals, &stream)?;
        stream.synchronize()?;

        for row in 0..m {
            let slice = &logits[row * v..(row + 1) * v];
            let max_v = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let cutoff = max_v - row_margins[row];
            let mut cpu_cnt = 0usize;
            let mut cpu_se = 0.0f64;
            let inv_t = row_inv_temps[row] as f64;
            for &val in slice {
                if val >= cutoff {
                    cpu_cnt += 1;
                }
                if inv_t > 0.0 {
                    let z = ((val as f64) - (max_v as f64)) * inv_t;
                    if z > -80.0 {
                        cpu_se += z.exp();
                    }
                }
            }
            if row_inv_temps[row] <= 0.0 {
                if h_se[row] != 0.0 {
                    return Err(format!("compact_filter_v2 greedy sum_exp={}", h_se[row]));
                }
            } else {
                let rel_err = ((h_se[row] as f64) - cpu_se).abs() / cpu_se.max(1e-30);
                if rel_err > 1e-5 {
                    return Err(format!(
                        "compact_filter_v2 row={row} sum_exp rel_err={rel_err:.3e}"
                    ));
                }
            }
            if (h_cnt[row] as usize) != cpu_cnt {
                return Err(format!(
                    "compact_filter_v2 row={row} count={} expected={cpu_cnt}",
                    h_cnt[row]
                ));
            }
            let emit_n = (h_cnt[row] as usize).min(cap);
            for j in 0..emit_n {
                let id = h_ids[row * cap + j] as usize;
                let val = h_vals[row * cap + j];
                if id >= v || val != slice[id] || val < cutoff {
                    return Err(format!(
                        "compact_filter_v2 row={row} bad pair ({id}, {val})"
                    ));
                }
            }
        }
    }

    {
        let m = 4usize;
        let d = 256usize;
        let eps = 1e-6f32;
        let x0: Vec<f32> = (0..m * d).map(|_| rng.next_f32(1.0)).collect();
        let o0: Vec<f32> = (0..m * d).map(|_| rng.next_f32(1.0)).collect();
        let wp: Vec<f32> = (0..d).map(|_| 0.8 + rng.next_f32(0.2)).collect();
        let wa: Vec<f32> = (0..d).map(|_| 0.9 + rng.next_f32(0.2)).collect();
        let d_x = ctx.alloc_bytes(x0.len() * 4)?;
        let d_o = ctx.alloc_bytes(o0.len() * 4)?;
        let d_wp = ctx.alloc_bytes(wp.len() * 4)?;
        let d_wa = ctx.alloc_bytes(wa.len() * 4)?;
        let d_y = ctx.alloc_bytes(x0.len() * 4)?;
        let d_q12 = ctx.alloc_bytes(m * d * 2)?;
        let d_ds4 = ctx.alloc_bytes(m * (d / 64) * 16)?;
        d_x.upload_async(&x0, &stream)?;
        d_o.upload_async(&o0, &stream)?;
        d_wp.upload_async(&wp, &stream)?;
        d_wa.upload_async(&wa, &stream)?;

        let (mut px, mut po, mut pwp, mut pwa, mut py, mut pq12, mut pds4) = (
            d_x.as_device_ptr(),
            d_o.as_device_ptr(),
            d_wp.as_device_ptr(),
            d_wa.as_device_ptr(),
            d_y.as_device_ptr(),
            d_q12.as_device_ptr(),
            d_ds4.as_device_ptr(),
        );
        let (mut d_i, mut m_i, mut eps_f, mut fr, mut hi_i) = (d as i32, m as i32, eps, 0i32, 0i32);
        // SAFETY: buffers cover m rows of d elements for fused dfly norm parity checks.
        unsafe {
            let mut a: [*mut c_void; 12] = [
                &mut px as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut pwp as *mut _ as *mut c_void,
                &mut pwa as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            kernels
                .k_dfly_rms_resid_norm_q8
                .launch((m as u32, 1, 1), (256, 1, 1), 0, &stream, &mut a)?;
        }
        let mut y_gpu = vec![0.0f32; m * d];
        let mut x_gpu = vec![0.0f32; m * d];
        d_y.download_at_async(0, &mut y_gpu, &stream)?;
        d_x.download_at_async(0, &mut x_gpu, &stream)?;
        stream.synchronize()?;

        let mut x_cpu = vec![0.0f32; m * d];
        let mut y_cpu = vec![0.0f32; m * d];
        for r in 0..m {
            let ss_o: f64 = o0[r * d..(r + 1) * d]
                .iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum();
            let inv_o = 1.0 / (ss_o / (d as f64) + eps as f64).sqrt();
            let mut ss_x = 0.0f64;
            for c in 0..d {
                let xv = (x0[r * d + c] as f64) + (o0[r * d + c] as f64) * inv_o * (wp[c] as f64);
                x_cpu[r * d + c] = xv as f32;
                ss_x += xv * xv;
            }
            let inv_x = 1.0 / (ss_x / (d as f64) + eps as f64).sqrt();
            for c in 0..d {
                y_cpu[r * d + c] = ((x_cpu[r * d + c] as f64) * inv_x * (wa[c] as f64)) as f32;
            }
        }
        if rel_l2_f32(&x_gpu, &x_cpu) > 1e-5 || rel_l2_f32(&y_gpu, &y_cpu) > 1e-5 {
            return Err("k_dfly_rms_resid_norm_q8 parity fail".to_string());
        }

        // SAFETY: buffers cover m rows of d elements for k_dfly_add_norm_q8 and k_dfly_add_final_norm.
        unsafe {
            let mut a1: [*mut c_void; 11] = [
                &mut px as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut pwa as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            kernels
                .k_dfly_add_norm_q8
                .launch((m as u32, 1, 1), (256, 1, 1), 0, &stream, &mut a1)?;
        }
        let mut y_add_q8 = vec![0.0f32; m * d];
        d_y.download_at_async(0, &mut y_add_q8, &stream)?;
        d_x.upload_async(&x_cpu, &stream)?;
        // SAFETY: buffers cover m rows of d elements for k_dfly_add_final_norm.
        unsafe {
            let mut a2: [*mut c_void; 8] = [
                &mut px as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut pwa as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
                &mut fr as *mut _ as *mut c_void,
            ];
            kernels
                .k_dfly_add_final_norm
                .launch((m as u32, 1, 1), (256, 1, 1), 0, &stream, &mut a2)?;
        }
        let mut y_add_fin = vec![0.0f32; m * d];
        d_y.download_at_async(0, &mut y_add_fin, &stream)?;
        stream.synchronize()?;
        if rel_l2_f32(&y_add_q8, &y_add_fin) > 1e-5 {
            return Err("k_dfly_add_norm_q8 vs k_dfly_add_final_norm mismatch".to_string());
        }

        let src_rows: [i32; 2] = [3, 1];
        let d_sr = ctx.alloc_bytes(src_rows.len() * 4)?;
        let d_cmp = ctx.alloc_bytes(src_rows.len() * d * 4)?;
        d_sr.upload_async(&src_rows, &stream)?;
        let (mut ps, mut pd, mut pr, mut np_i) = (
            d_o.as_device_ptr(),
            d_cmp.as_device_ptr(),
            d_sr.as_device_ptr(),
            src_rows.len() as i32,
        );
        // SAFETY: d_o, d_cmp, and d_sr hold src_rows.len() rows of d f32 elements.
        unsafe {
            let mut ac: [*mut c_void; 5] = [
                &mut ps as *mut _ as *mut c_void,
                &mut pd as *mut _ as *mut c_void,
                &mut pr as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
            ];
            kernels.k_dfly_compact_hcorr_rows.launch(
                (src_rows.len() as u32, 1, 1),
                (256, 1, 1),
                0,
                &stream,
                &mut ac,
            )?;
        }
        let mut h_cmp = vec![0.0f32; src_rows.len() * d];
        d_cmp.download_at_async(0, &mut h_cmp, &stream)?;
        stream.synchronize()?;
        for (p, &r) in src_rows.iter().enumerate() {
            let ru = r as usize;
            if h_cmp[p * d..(p + 1) * d] != o0[ru * d..(ru + 1) * d] {
                return Err(format!("k_dfly_compact_hcorr_rows mismatch p={p} r={r}"));
            }
        }

        let k_g = 2usize;
        let v_g = 512usize;
        let n_g = DFLY_TOPN_CANDS;
        let lg_g: Vec<f32> = (0..k_g * v_g).map(|_| rng.next_f32(4.0)).collect();
        let ids_g: Vec<i32> = (0..k_g * n_g)
            .map(|i| ((i * 7 + 3) % v_g) as i32)
            .collect();
        let d_lg_g = ctx.alloc_bytes(lg_g.len() * 4)?;
        let d_ids_g = ctx.alloc_bytes(ids_g.len() * 4)?;
        let d_sc_g = ctx.alloc_bytes(ids_g.len() * 4)?;
        d_lg_g.upload_async(&lg_g, &stream)?;
        d_ids_g.upload_async(&ids_g, &stream)?;
        let (mut pl_g, mut pi_g, mut po_g) = (
            d_lg_g.as_device_ptr(),
            d_ids_g.as_device_ptr(),
            d_sc_g.as_device_ptr(),
        );
        let (mut vg_i, mut kg_i, mut ng_i) = (v_g as i32, k_g as i32, n_g as i32);
        // SAFETY: d_lg_g, d_ids_g, and d_sc_g hold k_g rows of n_g candidate ids in 0..v_g.
        unsafe {
            let mut ag: [*mut c_void; 6] = [
                &mut pl_g as *mut _ as *mut c_void,
                &mut pi_g as *mut _ as *mut c_void,
                &mut po_g as *mut _ as *mut c_void,
                &mut vg_i as *mut _ as *mut c_void,
                &mut kg_i as *mut _ as *mut c_void,
                &mut ng_i as *mut _ as *mut c_void,
            ];
            kernels.k_dfly_gather_topn_scores.launch(
                (k_g as u32, 1, 1),
                (64, 1, 1),
                0,
                &stream,
                &mut ag,
            )?;
        }
        let mut h_sc_g = vec![0.0f32; k_g * n_g];
        d_sc_g.download_at_async(0, &mut h_sc_g, &stream)?;
        stream.synchronize()?;
        for kk in 0..k_g {
            for nn in 0..n_g {
                let id = ids_g[kk * n_g + nn] as usize;
                if h_sc_g[kk * n_g + nn] != lg_g[kk * v_g + id] {
                    return Err(format!(
                        "k_dfly_gather_topn_scores mismatch k={kk} n={nn}"
                    ));
                }
            }
        }
    }

    {
        let positions = [262_144i32, 524_288i32, 1_048_576i32];
        let thetas = [10_000.0f32, 10_000_000.0f32];
        let m_r = positions.len();
        let n_ih = 2usize;
        let iq_in: Vec<f32> = (0..m_r * n_ih * 128).map(|_| rng.next_f32(0.5)).collect();
        let kv_in: Vec<f32> = (0..m_r * 576).map(|_| rng.next_f32(0.5)).collect();
        let norm_w: Vec<f32> = vec![1.0f32; 512];
        let phys: Vec<i32> = (0..m_r as i32).collect();
        let d_pos_r = ctx.alloc_bytes(m_r * 4)?;
        let d_phys_r = ctx.alloc_bytes(m_r * 4)?;
        let d_iq_in = ctx.alloc_bytes(iq_in.len() * 4)?;
        let d_iq_out = ctx.alloc_bytes(iq_in.len() * 2)?;
        let d_kv_in = ctx.alloc_bytes(kv_in.len() * 4)?;
        let d_nw_r = ctx.alloc_bytes(512 * 4)?;
        let d_kv_q8 = ctx.alloc_bytes(m_r * 656)?;
        d_pos_r.upload_async(&positions, &stream)?;
        d_phys_r.upload_async(&phys, &stream)?;
        d_iq_in.upload_async(&iq_in, &stream)?;
        d_kv_in.upload_async(&kv_in, &stream)?;
        d_nw_r.upload_async(&norm_w, &stream)?;

        for &theta in &thetas {
            let (mut piq_in, mut piq_out, mut ppos) = (
                d_iq_in.as_device_ptr(),
                d_iq_out.as_device_ptr(),
                d_pos_r.as_device_ptr(),
            );
            let (mut nih_i, mut m_i, mut th_f) = (n_ih as i32, m_r as i32, theta);
            // SAFETY: d_iq_in, d_iq_out, and d_pos_r hold m_r x n_ih x 128 elements.
            unsafe {
                let mut a: [*mut c_void; 6] = [
                    &mut piq_in as *mut _ as *mut c_void,
                    &mut piq_out as *mut _ as *mut c_void,
                    &mut ppos as *mut _ as *mut c_void,
                    &mut nih_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut th_f as *mut _ as *mut c_void,
                ];
                kernels.k_idx_q_rope_f16.launch(
                    (n_ih as u32, m_r as u32, 1),
                    (64, 1, 1),
                    0,
                    &stream,
                    &mut a,
                )?;
            }
            let (mut pkv_in, mut pnw, mut pcq8, mut pph) = (
                d_kv_in.as_device_ptr(),
                d_nw_r.as_device_ptr(),
                d_kv_q8.as_device_ptr(),
                d_phys_r.as_device_ptr(),
            );
            let mut eps_f = 1e-6f32;
            // SAFETY: d_kv_in, d_nw_r, d_kv_q8, d_phys_r, and d_pos_r cover m_r slots of 656 bytes.
            unsafe {
                let mut a: [*mut c_void; 8] = [
                    &mut pkv_in as *mut _ as *mut c_void,
                    &mut pnw as *mut _ as *mut c_void,
                    &mut pcq8 as *mut _ as *mut c_void,
                    &mut pph as *mut _ as *mut c_void,
                    &mut ppos as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut th_f as *mut _ as *mut c_void,
                    &mut eps_f as *mut _ as *mut c_void,
                ];
                kernels.k_kv_write_q8.launch(
                    (m_r as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &stream,
                    &mut a,
                )?;
            }
            let mut iq_gpu = vec![0u16; iq_in.len()];
            let mut kv_gpu = vec![0u8; m_r * 656];
            d_iq_out.download_at_async(0, &mut iq_gpu, &stream)?;
            d_kv_q8.download_at_async(0, &mut kv_gpu, &stream)?;
            stream.synchronize()?;

            let mut max_iq_err = 0.0f64;
            let mut max_kv_err = 0.0f64;
            for (mi, &pos) in positions.iter().enumerate() {
                for pair in 0..32usize {
                    let freq = (-((2 * pair) as f64 / 64.0) * (theta as f64).ln()).exp();
                    let ang = (pos as f64) * freq;
                    let (sn, cs) = ang.sin_cos();
                    for h in 0..n_ih {
                        let base = (mi * n_ih + h) * 128 + 64 + 2 * pair;
                        let x0 = iq_in[base] as f64;
                        let x1 = iq_in[base + 1] as f64;
                        let r0 = x0 * cs - x1 * sn;
                        let r1 = x0 * sn + x1 * cs;
                        let g0 = f16_bits_to_f32(iq_gpu[base]) as f64;
                        let g1 = f16_bits_to_f32(iq_gpu[base + 1]) as f64;
                        max_iq_err = max_iq_err.max((g0 - r0).abs()).max((g1 - r1).abs());
                    }
                    let kbase = mi * 576 + 512 + 2 * pair;
                    let k0 = kv_in[kbase] as f64;
                    let k1 = kv_in[kbase + 1] as f64;
                    let kr0 = k0 * cs - k1 * sn;
                    let kr1 = k0 * sn + k1 * cs;
                    let boff = mi * 656 + 528 + 4 * pair;
                    let b0 = u16::from_le_bytes([kv_gpu[boff], kv_gpu[boff + 1]]);
                    let b1 = u16::from_le_bytes([kv_gpu[boff + 2], kv_gpu[boff + 3]]);
                    let gk0 = f16_bits_to_f32(b0) as f64;
                    let gk1 = f16_bits_to_f32(b1) as f64;
                    max_kv_err = max_kv_err.max((gk0 - kr0).abs()).max((gk1 - kr1).abs());
                }
            }
            if max_iq_err > 1.5e-3 || max_kv_err > 1.5e-3 {
                return Err(format!(
                    "Wave-11 FP64 RoPE parity fail theta={theta} max_iq_err={max_iq_err:.3e} max_kv_err={max_kv_err:.3e}"
                ));
            }
        }
    }

    {
        let n_grp = 1024usize;
        let kpool = 4usize;
        let n_tok = n_grp * kpool;
        let block_size = 16usize;
        let max_blocks = n_tok / block_size;
        let index_topk = 2048usize;
        let n_top = index_topk / kpool - 1;

        let mut ik_f = vec![0.0f32; n_tok * 128];
        for g in 0..n_grp {
            let g_scale = 0.25 + 1.5 * (((g * 73 + 17) % 100) as f32 / 100.0);
            for j in 0..kpool {
                let t = g * kpool + j;
                for d in 0..128 {
                    ik_f[t * 128 + d] = rng.next_f32(g_scale);
                }
            }
        }
        let tk_nw: Vec<f32> = (0..128).map(|i| 0.8 + 0.4 * ((i % 7) as f32 / 7.0)).collect();
        let ape: Vec<f32> = (0..4 * 128).map(|_| rng.next_f32(0.1)).collect();
        let knw: Vec<f32> = vec![1.0f32; 128];
        let mut w_kv_q8 = vec![0u8; 512 + 128 * 128];
        let mut w_kg_q8 = vec![0u8; 512 + 128 * 128];
        for r in 0..128 {
            let sv = 0.015f32.to_le_bytes();
            let sg = 0.012f32.to_le_bytes();
            w_kv_q8[r * 4..(r + 1) * 4].copy_from_slice(&sv);
            w_kg_q8[r * 4..(r + 1) * 4].copy_from_slice(&sg);
            for c in 0..128 {
                w_kv_q8[512 + r * 128 + c] = (((rng.next_u64() % 201) as i32) - 100) as i8 as u8;
                w_kg_q8[512 + r * 128 + c] = (((rng.next_u64() % 201) as i32) - 100) as i8 as u8;
            }
        }
        let phys_dsa: Vec<i32> = (0..n_tok as i32).collect();
        let bt_single: Vec<i32> = (0..max_blocks as i32).collect();

        let d_ik_f = ctx.alloc_bytes(ik_f.len() * 4)?;
        let d_tk_nw = ctx.alloc_bytes(tk_nw.len() * 4)?;
        let d_w_kv = ctx.alloc_bytes(w_kv_q8.len())?;
        let d_w_kg = ctx.alloc_bytes(w_kg_q8.len())?;
        let d_ape = ctx.alloc_bytes(ape.len() * 4)?;
        let d_knw = ctx.alloc_bytes(knw.len() * 4)?;
        let d_phys_k = ctx.alloc_bytes(phys_dsa.len() * 4)?;
        let d_kp_f16 = ctx.alloc_bytes(n_grp * 128 * 2)?;
        let d_kp_q8 = ctx.alloc_bytes(n_grp * 136)?;
        d_ik_f.upload_async(&ik_f, &stream)?;
        d_tk_nw.upload_async(&tk_nw, &stream)?;
        d_w_kv.upload_async(&w_kv_q8, &stream)?;
        d_w_kg.upload_async(&w_kg_q8, &stream)?;
        d_ape.upload_async(&ape, &stream)?;
        d_knw.upload_async(&knw, &stream)?;
        d_phys_k.upload_async(&phys_dsa, &stream)?;

        {
            let (mut pik, mut ptn, mut pwv, mut pwg, mut pape, mut pknw, mut pph) = (
                d_ik_f.as_device_ptr(),
                d_tk_nw.as_device_ptr(),
                d_w_kv.as_device_ptr(),
                d_w_kg.as_device_ptr(),
                d_ape.as_device_ptr(),
                d_knw.as_device_ptr(),
                d_phys_k.as_device_ptr(),
            );
            let mut pkpf = d_kp_f16.as_device_ptr();
            let mut pkpq = d_kp_q8.as_device_ptr();
            let (mut gt0, mut ng_i, mut p0_i, mut th_f, mut eps_f) =
                (0i32, n_grp as i32, 0i32, 10_000_000.0f32, 1e-6f32);
            // SAFETY: indexer kpool write buffers hold n_grp groups of 4 tokens x 128 dims.
            unsafe {
                let mut af: [*mut c_void; 13] = [
                    &mut pik as *mut _ as *mut c_void,
                    &mut ptn as *mut _ as *mut c_void,
                    &mut pwv as *mut _ as *mut c_void,
                    &mut pwg as *mut _ as *mut c_void,
                    &mut pape as *mut _ as *mut c_void,
                    &mut pknw as *mut _ as *mut c_void,
                    &mut pph as *mut _ as *mut c_void,
                    &mut pkpf as *mut _ as *mut c_void,
                    &mut gt0 as *mut _ as *mut c_void,
                    &mut ng_i as *mut _ as *mut c_void,
                    &mut p0_i as *mut _ as *mut c_void,
                    &mut th_f as *mut _ as *mut c_void,
                    &mut eps_f as *mut _ as *mut c_void,
                ];
                kernels.k_idx_kvg_pool_write.launch(
                    (n_grp as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    &stream,
                    &mut af,
                )?;
                let mut aq: [*mut c_void; 13] = [
                    &mut pik as *mut _ as *mut c_void,
                    &mut ptn as *mut _ as *mut c_void,
                    &mut pwv as *mut _ as *mut c_void,
                    &mut pwg as *mut _ as *mut c_void,
                    &mut pape as *mut _ as *mut c_void,
                    &mut pknw as *mut _ as *mut c_void,
                    &mut pph as *mut _ as *mut c_void,
                    &mut pkpq as *mut _ as *mut c_void,
                    &mut gt0 as *mut _ as *mut c_void,
                    &mut ng_i as *mut _ as *mut c_void,
                    &mut p0_i as *mut _ as *mut c_void,
                    &mut th_f as *mut _ as *mut c_void,
                    &mut eps_f as *mut _ as *mut c_void,
                ];
                kernels.k_idx_kvg_pool_write_q8.launch(
                    (n_grp as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    &stream,
                    &mut aq,
                )?;
            }
        }

        for &(m_q, bt_stride_q, mode_name) in
            &[(16usize, 0usize, "prefill_q16"), (4usize, max_blocks, "decode")]
        {
            let iq_f32: Vec<f32> = (0..m_q * 16 * 128).map(|_| rng.next_f32(1.0)).collect();
            let hw_f32: Vec<f32> = (0..m_q * 16).map(|_| 0.2 + rng.next_f32(0.8).abs()).collect();
            let pos_q: Vec<i32> = (0..m_q).map(|i| (n_tok - 16 + i) as i32).collect();
            let mut bt_q = Vec::with_capacity(if bt_stride_q == 0 {
                max_blocks
            } else {
                m_q * max_blocks
            });
            if bt_stride_q == 0 {
                bt_q.extend_from_slice(&bt_single);
            } else {
                for _ in 0..m_q {
                    bt_q.extend_from_slice(&bt_single);
                }
            }
            let d_iq32 = ctx.alloc_bytes(iq_f32.len() * 4)?;
            let d_iq16 = ctx.alloc_bytes(iq_f32.len() * 2)?;
            let d_hw = ctx.alloc_bytes(hw_f32.len() * 4)?;
            let d_pos_q = ctx.alloc_bytes(m_q * 4)?;
            let d_bt_q = ctx.alloc_bytes(bt_q.len() * 4)?;
            let d_sc_f16 = ctx.alloc_bytes(m_q * n_grp * 4)?;
            let d_sc_q8 = ctx.alloc_bytes(m_q * n_grp * 4)?;
            let d_tg_f16 = ctx.alloc_bytes(m_q * n_top * 4)?;
            let d_tg_q8 = ctx.alloc_bytes(m_q * n_top * 4)?;
            d_iq32.upload_async(&iq_f32, &stream)?;
            d_hw.upload_async(&hw_f32, &stream)?;
            d_pos_q.upload_async(&pos_q, &stream)?;
            d_bt_q.upload_async(&bt_q, &stream)?;

            let (mut pi32, mut pi16, mut ppos) = (
                d_iq32.as_device_ptr(),
                d_iq16.as_device_ptr(),
                d_pos_q.as_device_ptr(),
            );
            let (mut nih_i, mut mq_i, mut th_f) = (16i32, m_q as i32, 10_000_000.0f32);
            // SAFETY: d_iq32 and d_iq16 hold m_q x 16 x 128 elements.
            unsafe {
                let mut ar: [*mut c_void; 6] = [
                    &mut pi32 as *mut _ as *mut c_void,
                    &mut pi16 as *mut _ as *mut c_void,
                    &mut ppos as *mut _ as *mut c_void,
                    &mut nih_i as *mut _ as *mut c_void,
                    &mut mq_i as *mut _ as *mut c_void,
                    &mut th_f as *mut _ as *mut c_void,
                ];
                kernels.k_idx_q_rope_f16.launch(
                    (16, m_q as u32, 1),
                    (64, 1, 1),
                    0,
                    &stream,
                    &mut ar,
                )?;
            }

            let (mut phw, mut pbt) = (d_hw.as_device_ptr(), d_bt_q.as_device_ptr());
            let (mut pkf, mut pkq, mut psf, mut psq) = (
                d_kp_f16.as_device_ptr(),
                d_kp_q8.as_device_ptr(),
                d_sc_f16.as_device_ptr(),
                d_sc_q8.as_device_ptr(),
            );
            let (mut mb_i, mut bts_i, mut bs_i, mut mg_i, mut itk_i, mut kp_i) = (
                max_blocks as i32,
                bt_stride_q as i32,
                block_size as i32,
                n_grp as i32,
                index_topk as i32,
                kpool as i32,
            );
            let gy = ((n_grp + 31) / 32).min(16) as u32;
            let gx_f16 = if bt_stride_q == 0 && m_q >= 8 {
                ((m_q + 7) / 8) as u32
            } else {
                m_q as u32
            };
            let gx_q8 = if bt_stride_q == 0 && m_q >= 8 {
                ((m_q + 15) / 16) as u32
            } else {
                m_q as u32
            };
            // SAFETY: indexer score buffers cover m_q x n_grp floats and kpool holds n_grp groups.
            unsafe {
                let mut af: [*mut c_void; 13] = [
                    &mut pi16 as *mut _ as *mut c_void,
                    &mut phw as *mut _ as *mut c_void,
                    &mut pkf as *mut _ as *mut c_void,
                    &mut pbt as *mut _ as *mut c_void,
                    &mut ppos as *mut _ as *mut c_void,
                    &mut psf as *mut _ as *mut c_void,
                    &mut mb_i as *mut _ as *mut c_void,
                    &mut bts_i as *mut _ as *mut c_void,
                    &mut bs_i as *mut _ as *mut c_void,
                    &mut mg_i as *mut _ as *mut c_void,
                    &mut itk_i as *mut _ as *mut c_void,
                    &mut kp_i as *mut _ as *mut c_void,
                    &mut mq_i as *mut _ as *mut c_void,
                ];
                kernels.k_idx_score_tc.launch(
                    (gx_f16, gy, 1),
                    (128, 1, 1),
                    0,
                    &stream,
                    &mut af,
                )?;
                let mut aq: [*mut c_void; 13] = [
                    &mut pi16 as *mut _ as *mut c_void,
                    &mut phw as *mut _ as *mut c_void,
                    &mut pkq as *mut _ as *mut c_void,
                    &mut pbt as *mut _ as *mut c_void,
                    &mut ppos as *mut _ as *mut c_void,
                    &mut psq as *mut _ as *mut c_void,
                    &mut mb_i as *mut _ as *mut c_void,
                    &mut bts_i as *mut _ as *mut c_void,
                    &mut bs_i as *mut _ as *mut c_void,
                    &mut mg_i as *mut _ as *mut c_void,
                    &mut itk_i as *mut _ as *mut c_void,
                    &mut kp_i as *mut _ as *mut c_void,
                    &mut mq_i as *mut _ as *mut c_void,
                ];
                kernels.k_idx_score_tc_q8.launch(
                    (gx_q8, gy, 1),
                    (128, 1, 1),
                    0,
                    &stream,
                    &mut aq,
                )?;
            }

            let mut nt_i = n_top as i32;
            let mut ptgf = d_tg_f16.as_device_ptr();
            let mut ptgq = d_tg_q8.as_device_ptr();
            // SAFETY: d_sc_* and d_tg_* hold m_q rows of n_grp scores and n_top indices.
            unsafe {
                let mut atf: [*mut c_void; 8] = [
                    &mut psf as *mut _ as *mut c_void,
                    &mut ppos as *mut _ as *mut c_void,
                    &mut ptgf as *mut _ as *mut c_void,
                    &mut mg_i as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut itk_i as *mut _ as *mut c_void,
                    &mut kp_i as *mut _ as *mut c_void,
                    &mut mq_i as *mut _ as *mut c_void,
                ];
                kernels.k_idx_topk511.launch(
                    (m_q as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &stream,
                    &mut atf,
                )?;
                let mut atq: [*mut c_void; 8] = [
                    &mut psq as *mut _ as *mut c_void,
                    &mut ppos as *mut _ as *mut c_void,
                    &mut ptgq as *mut _ as *mut c_void,
                    &mut mg_i as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut itk_i as *mut _ as *mut c_void,
                    &mut kp_i as *mut _ as *mut c_void,
                    &mut mq_i as *mut _ as *mut c_void,
                ];
                kernels.k_idx_topk511.launch(
                    (m_q as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &stream,
                    &mut atq,
                )?;
            }

            let mut h_sc_f = vec![0.0f32; m_q * n_grp];
            let mut h_sc_q = vec![0.0f32; m_q * n_grp];
            let mut h_tg_f = vec![0i32; m_q * n_top];
            let mut h_tg_q = vec![0i32; m_q * n_top];
            d_sc_f16.download_at_async(0, &mut h_sc_f, &stream)?;
            d_sc_q8.download_at_async(0, &mut h_sc_q, &stream)?;
            d_tg_f16.download_at_async(0, &mut h_tg_f, &stream)?;
            d_tg_q8.download_at_async(0, &mut h_tg_q, &stream)?;
            stream.synchronize()?;

            for r in 0..m_q {
                let grp_r = (pos_q[r] as usize) / kpool;
                let err = rel_l2_f32(
                    &h_sc_q[r * n_grp..r * n_grp + grp_r],
                    &h_sc_f[r * n_grp..r * n_grp + grp_r],
                );
                let mut a = h_tg_f[r * n_top..(r + 1) * n_top].to_vec();
                let mut b = h_tg_q[r * n_top..(r + 1) * n_top].to_vec();
                a.sort_unstable();
                b.sort_unstable();
                let (mut ia, mut ib, mut overlap) = (0usize, 0usize, 0usize);
                while ia < a.len() && ib < b.len() {
                    if a[ia] == b[ib] {
                        overlap += 1;
                        ia += 1;
                        ib += 1;
                    } else if a[ia] < b[ib] {
                        ia += 1;
                    } else {
                        ib += 1;
                    }
                }
                let recall = overlap as f64 / n_top as f64;
                if err > 2e-2 || recall < 0.99 {
                    return Err(format!(
                        "Wave-11 Q8 kpool parity fail mode={mode_name} row={r} rel_l2={err:.4e} recall={recall:.4}"
                    ));
                }
            }
        }
    }

    {
        let max_g = 65_536usize;
        let m_tk = 2usize;
        let n_top = 511usize;
        let index_topk = 2048usize;
        let kpool = 4usize;
        let n_parts = 32usize;
        let pos_tk = [262_143i32, 250_000i32];
        let scores_tk: Vec<f32> = (0..m_tk * max_g)
            .map(|i| rng.next_f32(8.0) + ((i % max_g) as f32) * 1e-6)
            .collect();
        let d_sc = ctx.alloc_bytes(scores_tk.len() * 4)?;
        let d_pos = ctx.alloc_bytes(m_tk * 4)?;
        let d_tg_1 = ctx.alloc_bytes(m_tk * n_top * 4)?;
        let d_tg_2 = ctx.alloc_bytes(m_tk * n_top * 4)?;
        let d_ps = ctx.alloc_bytes(m_tk * n_parts * n_top * 4)?;
        let d_pi = ctx.alloc_bytes(m_tk * n_parts * n_top * 4)?;
        d_sc.upload_async(&scores_tk, &stream)?;
        d_pos.upload_async(&pos_tk, &stream)?;

        let (mut psc, mut ppos, mut ptg1, mut ptg2, mut pps, mut ppi) = (
            d_sc.as_device_ptr(),
            d_pos.as_device_ptr(),
            d_tg_1.as_device_ptr(),
            d_tg_2.as_device_ptr(),
            d_ps.as_device_ptr(),
            d_pi.as_device_ptr(),
        );
        let (mut mg_i, mut nt_i, mut itk_i, mut kp_i, mut m_i, mut np_i) = (
            max_g as i32,
            n_top as i32,
            index_topk as i32,
            kpool as i32,
            m_tk as i32,
            n_parts as i32,
        );
        // SAFETY: topk score and partial buffers hold m_tk rows x 65536 groups and n_parts=32 partitions.
        unsafe {
            let mut a1: [*mut c_void; 8] = [
                &mut psc as *mut _ as *mut c_void,
                &mut ppos as *mut _ as *mut c_void,
                &mut ptg1 as *mut _ as *mut c_void,
                &mut mg_i as *mut _ as *mut c_void,
                &mut nt_i as *mut _ as *mut c_void,
                &mut itk_i as *mut _ as *mut c_void,
                &mut kp_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
            ];
            kernels.k_idx_topk511.launch(
                (m_tk as u32, 1, 1),
                (256, 1, 1),
                0,
                &stream,
                &mut a1,
            )?;
            let mut ap: [*mut c_void; 10] = [
                &mut psc as *mut _ as *mut c_void,
                &mut ppos as *mut _ as *mut c_void,
                &mut pps as *mut _ as *mut c_void,
                &mut ppi as *mut _ as *mut c_void,
                &mut mg_i as *mut _ as *mut c_void,
                &mut nt_i as *mut _ as *mut c_void,
                &mut itk_i as *mut _ as *mut c_void,
                &mut kp_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
            ];
            kernels.k_idx_topk511_part.launch(
                (n_parts as u32, m_tk as u32, 1),
                (256, 1, 1),
                0,
                &stream,
                &mut ap,
            )?;
            let mut am: [*mut c_void; 9] = [
                &mut pps as *mut _ as *mut c_void,
                &mut ppi as *mut _ as *mut c_void,
                &mut ppos as *mut _ as *mut c_void,
                &mut ptg2 as *mut _ as *mut c_void,
                &mut nt_i as *mut _ as *mut c_void,
                &mut itk_i as *mut _ as *mut c_void,
                &mut kp_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
            ];
            kernels.k_idx_topk511_merge.launch(
                (m_tk as u32, 1, 1),
                (256, 1, 1),
                0,
                &stream,
                &mut am,
            )?;
        }
        let mut h_tg1 = vec![0i32; m_tk * n_top];
        let mut h_tg2 = vec![0i32; m_tk * n_top];
        d_tg_1.download_at_async(0, &mut h_tg1, &stream)?;
        d_tg_2.download_at_async(0, &mut h_tg2, &stream)?;
        stream.synchronize()?;
        for r in 0..m_tk {
            let mut s1 = h_tg1[r * n_top..(r + 1) * n_top].to_vec();
            let mut s2 = h_tg2[r * n_top..(r + 1) * n_top].to_vec();
            s1.sort_unstable();
            s2.sort_unstable();
            if s1 != s2 {
                return Err(format!("Wave-11 2-pass topk511 multiset mismatch row={r}"));
            }
        }
    }

    {
        let max_g = 131_072usize;
        let u_stride = 16_384usize;
        let sub_m = 128usize;
        let n_blks = 4usize;
        let blks_per_pass = 2usize;
        let n_top = 511usize;
        let kpool = 4usize;
        let p0 = 524_160i32;

        let mut top_g = vec![0i32; sub_m * n_top];
        for q in 0..sub_m {
            let base = ((q / 32) * 20_000 + (q % 8) * 113) % (max_g - 2000);
            for k in 0..n_top {
                top_g[q * n_top + k] = (base + k * 2) as i32;
            }
        }
        let d_tg = ctx.alloc_bytes(top_g.len() * 4)?;
        let d_ws = ctx.alloc_bytes(blks_per_pass * max_g * 4)?;
        let d_ug = ctx.alloc_bytes(n_blks * u_stride * 4)?;
        let d_um = ctx.alloc_bytes(n_blks * u_stride * 4)?;
        let d_uc = ctx.alloc_bytes(n_blks * 4)?;
        d_tg.upload_async(&top_g, &stream)?;

        let (mut ptg, mut pws, mut pug, mut pum, mut puc) = (
            d_tg.as_device_ptr(),
            d_ws.as_device_ptr(),
            d_ug.as_device_ptr(),
            d_um.as_device_ptr(),
            d_uc.as_device_ptr(),
        );
        let (mut p0_i, mut sm_i, mut mg_i, mut us_i, mut nt_i, mut kp_i) = (
            p0,
            sub_m as i32,
            max_g as i32,
            u_stride as i32,
            n_top as i32,
            kpool as i32,
        );
        let mut bo = 0usize;
        while bo < n_blks {
            let np = (n_blks - bo).min(blks_per_pass);
            let (mut bo_i, mut np_i) = (bo as i32, np as i32);
            // SAFETY: d_ws holds blks_per_pass * max_g u32s and d_ug/d_um hold n_blks * u_stride elements.
            unsafe {
                let mut a: [*mut c_void; 13] = [
                    &mut ptg as *mut _ as *mut c_void,
                    &mut pws as *mut _ as *mut c_void,
                    &mut pug as *mut _ as *mut c_void,
                    &mut pum as *mut _ as *mut c_void,
                    &mut puc as *mut _ as *mut c_void,
                    &mut p0_i as *mut _ as *mut c_void,
                    &mut sm_i as *mut _ as *mut c_void,
                    &mut mg_i as *mut _ as *mut c_void,
                    &mut us_i as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut kp_i as *mut _ as *mut c_void,
                    &mut bo_i as *mut _ as *mut c_void,
                    &mut np_i as *mut _ as *mut c_void,
                ];
                kernels.k_idx_build_union_mask_v2.launch(
                    (np as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &stream,
                    &mut a,
                )?;
            }
            bo += np;
        }
        let mut h_uc = vec![0i32; n_blks];
        let mut h_ug = vec![0i32; n_blks * u_stride];
        let mut h_um = vec![0u32; n_blks * u_stride];
        d_uc.download_at_async(0, &mut h_uc, &stream)?;
        d_ug.download_at_async(0, &mut h_ug, &stream)?;
        d_um.download_at_async(0, &mut h_um, &stream)?;
        stream.synchronize()?;

        for b in 0..n_blks {
            let q0 = b * 32;
            let bq = (sub_m - q0).min(32);
            let pos_max_blk = p0 + (q0 + bq - 1) as i32;
            let n_grp_blk = ((pos_max_blk / kpool as i32) as usize + 1).min(max_g);
            let mut bits = vec![0u32; n_grp_blk];
            for q in 0..bq {
                let grp_q = ((p0 + (q0 + q) as i32) / kpool as i32) as usize;
                for k in 0..n_top {
                    let g = top_g[(q0 + q) * n_top + k] as usize;
                    if g < n_grp_blk {
                        bits[g] |= 1u32 << q;
                    }
                }
                if grp_q < n_grp_blk {
                    bits[grp_q] |= 1u32 << q;
                }
            }
            let mut ref_g = Vec::new();
            let mut ref_m = Vec::new();
            for (g, &m) in bits.iter().enumerate() {
                if m != 0 && ref_g.len() < u_stride {
                    ref_g.push(g as i32);
                    ref_m.push(m);
                }
            }
            let uc = h_uc[b] as usize;
            if uc != ref_g.len()
                || h_ug[b * u_stride..b * u_stride + uc] != ref_g[..]
                || h_um[b * u_stride..b * u_stride + uc] != ref_m[..]
            {
                return Err(format!(
                    "Wave-11 chunked k_idx_build_union_mask_v2 mismatch blk={b} gpu_cnt={uc} ref_cnt={}",
                    ref_g.len()
                ));
            }
        }
    }

    {
        let nh = 16usize;
        let split_kv = 4usize;
        let block_size = 16usize;
        let n_top = 511usize;
        let index_topk = 2048usize;
        let kpool = 4usize;

        let n_phys_blks = 528usize;
        let n_phys_slots = n_phys_blks * block_size;
        let mut target_kv_f32 = vec![0.0f32; n_phys_slots * 576];
        for s in block_size..n_phys_slots {
            for d in 0..576 {
                target_kv_f32[s * 576 + d] = rng.next_f32(0.4);
            }
        }
        let mut draft_kv_f32 = vec![0.0f32; 4 * 576];
        for v in &mut draft_kv_f32 {
            *v = rng.next_f32(0.4);
        }
        let encode_kv_q8 = |src: &[f32]| -> (Vec<u8>, Vec<f32>) {
            let n = src.len() / 576;
            let mut out = vec![0u8; n * 656];
            let mut dec = vec![0.0f32; n * 576];
            for r in 0..n {
                for g in 0..8 {
                    let mut amax = 0.0f32;
                    for j in 0..64 {
                        amax = amax.max(src[r * 576 + g * 64 + j].abs());
                    }
                    let sc = if amax > 1e-12 { amax / 127.0 } else { 1.0 };
                    let inv_sc = if amax > 1e-12 { 127.0 / amax } else { 0.0 };
                    let sc_h = f32_to_f16_bits(sc);
                    let sc_d = f16_bits_to_f32(sc_h);
                    out[r * 656 + 512 + g * 2..r * 656 + 512 + g * 2 + 2]
                        .copy_from_slice(&sc_h.to_le_bytes());
                    for j in 0..64 {
                        let q = (src[r * 576 + g * 64 + j] * inv_sc)
                            .round()
                            .clamp(-127.0, 127.0) as i8;
                        out[r * 656 + g * 64 + j] = q as u8;
                        dec[r * 576 + g * 64 + j] = (q as f32) * sc_d;
                    }
                }
                for j in 0..64 {
                    let bh = f32_to_f16_bits(src[r * 576 + 512 + j]);
                    out[r * 656 + 528 + j * 2..r * 656 + 528 + j * 2 + 2]
                        .copy_from_slice(&bh.to_le_bytes());
                    dec[r * 576 + 512 + j] = f16_bits_to_f32(bh);
                }
            }
            (out, dec)
        };
        let (target_q8, target_dec) = encode_kv_q8(&target_kv_f32);
        let (draft_q8, draft_dec) = encode_kv_q8(&draft_kv_f32);
        let sinks: Vec<f32> = (0..nh).map(|i| -0.5 + (i as f32) * 0.05).collect();
        let qa: Vec<f32> = (0..4 * nh * 576).map(|_| rng.next_f32(0.5)).collect();

        let d_tcache = ctx.alloc_bytes(target_q8.len())?;
        let d_dcache = ctx.alloc_bytes(draft_q8.len())?;
        let d_sinks = ctx.alloc_bytes(nh * 4)?;
        let d_qa_df = ctx.alloc_bytes(qa.len() * 4)?;
        let d_ctx_ref = ctx.alloc_bytes(4 * nh * 512 * 4)?;
        let d_ctx_sp = ctx.alloc_bytes(4 * nh * 512 * 4)?;
        let d_pacc = ctx.alloc_bytes(4 * nh * split_kv * 512 * 4)?;
        let d_pm = ctx.alloc_bytes(4 * nh * split_kv * 4)?;
        let d_pl = ctx.alloc_bytes(4 * nh * split_kv * 4)?;
        d_tcache.upload_async(&target_q8, &stream)?;
        d_dcache.upload_async(&draft_q8, &stream)?;
        d_sinks.upload_async(&sinks, &stream)?;
        d_qa_df.upload_async(&qa, &stream)?;

        {
            let max_blks_fb = 16usize;
            let bt_fb: Vec<i32> = (0..2 * max_blks_fb)
                .map(|i| (1 + (i % (n_phys_blks - 1))) as i32)
                .collect();
            let anc_fb = [128i32, 96i32];
            let tgp_fb = [-1i32, -1i32];
            let topg_fb = vec![0i32; 2 * n_top];
            let d_bt = ctx.alloc_bytes(bt_fb.len() * 4)?;
            let d_anc = ctx.alloc_bytes(8)?;
            let d_tgp = ctx.alloc_bytes(8)?;
            let d_topg = ctx.alloc_bytes(topg_fb.len() * 4)?;
            d_bt.upload_async(&bt_fb, &stream)?;
            d_anc.upload_async(&anc_fb, &stream)?;
            d_tgp.upload_async(&tgp_fb, &stream)?;
            d_topg.upload_async(&topg_fb, &stream)?;

            let (mut pqa, mut ptc, mut pdc, mut ps, mut pcr, mut pcs) = (
                d_qa_df.as_device_ptr(),
                d_tcache.as_device_ptr(),
                d_dcache.as_device_ptr(),
                d_sinks.as_device_ptr(),
                d_ctx_ref.as_device_ptr(),
                d_ctx_sp.as_device_ptr(),
            );
            let (mut pacc, mut pm, mut pl, mut pbt, mut ptg, mut ptgp, mut panc) = (
                d_pacc.as_device_ptr(),
                d_pm.as_device_ptr(),
                d_pl.as_device_ptr(),
                d_bt.as_device_ptr(),
                d_topg.as_device_ptr(),
                d_tgp.as_device_ptr(),
                d_anc.as_device_ptr(),
            );
            let (
                mut mb_i,
                mut bs_i,
                mut nt_i,
                mut itk_i,
                mut kp_i,
                mut kq8_i,
                mut fr_i,
                mut nh_i,
                mut b_i,
                mut skv_i,
            ) = (
                max_blks_fb as i32,
                block_size as i32,
                n_top as i32,
                index_topk as i32,
                kpool as i32,
                1i32,
                1i32,
                nh as i32,
                4i32,
                split_kv as i32,
            );
            // SAFETY: dense fallback dfly test buffers hold 4 rows x nh=16 heads x split_kv=4.
            unsafe {
                let mut a_ref: [*mut c_void; 16] = [
                    &mut pqa as *mut _ as *mut c_void,
                    &mut ptc as *mut _ as *mut c_void,
                    &mut pdc as *mut _ as *mut c_void,
                    &mut ps as *mut _ as *mut c_void,
                    &mut pcr as *mut _ as *mut c_void,
                    &mut pacc as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pl as *mut _ as *mut c_void,
                    &mut pbt as *mut _ as *mut c_void,
                    &mut bs_i as *mut _ as *mut c_void,
                    &mut panc as *mut _ as *mut c_void,
                    &mut kq8_i as *mut _ as *mut c_void,
                    &mut fr_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut skv_i as *mut _ as *mut c_void,
                ];
                kernels.k_dfly_paged_attn_tc_split.launch(
                    (1, split_kv as u32, 4),
                    (256, 1, 1),
                    0,
                    &stream,
                    &mut a_ref,
                )?;
                let mut ar_ref: [*mut c_void; 8] = [
                    &mut pacc as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pl as *mut _ as *mut c_void,
                    &mut pcr as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut skv_i as *mut _ as *mut c_void,
                    &mut fr_i as *mut _ as *mut c_void,
                ];
                kernels.k_mla_paged_attn_tc_reduce.launch(
                    (nh as u32, 4, 1),
                    (256, 1, 1),
                    0,
                    &stream,
                    &mut ar_ref,
                )?;
                let mut a_sp: [*mut c_void; 21] = [
                    &mut pqa as *mut _ as *mut c_void,
                    &mut ptc as *mut _ as *mut c_void,
                    &mut pdc as *mut _ as *mut c_void,
                    &mut ps as *mut _ as *mut c_void,
                    &mut pcs as *mut _ as *mut c_void,
                    &mut pacc as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pl as *mut _ as *mut c_void,
                    &mut pbt as *mut _ as *mut c_void,
                    &mut ptg as *mut _ as *mut c_void,
                    &mut ptgp as *mut _ as *mut c_void,
                    &mut bs_i as *mut _ as *mut c_void,
                    &mut panc as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut itk_i as *mut _ as *mut c_void,
                    &mut kp_i as *mut _ as *mut c_void,
                    &mut kq8_i as *mut _ as *mut c_void,
                    &mut fr_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut skv_i as *mut _ as *mut c_void,
                ];
                kernels.k_dfly_paged_attn_sparse_tc_split.launch(
                    (1, split_kv as u32, 4),
                    (256, 1, 1),
                    0,
                    &stream,
                    &mut a_sp,
                )?;
                let mut ar_sp: [*mut c_void; 8] = [
                    &mut pacc as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pl as *mut _ as *mut c_void,
                    &mut pcs as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut skv_i as *mut _ as *mut c_void,
                    &mut fr_i as *mut _ as *mut c_void,
                ];
                kernels.k_mla_paged_attn_tc_reduce.launch(
                    (nh as u32, 4, 1),
                    (256, 1, 1),
                    0,
                    &stream,
                    &mut ar_sp,
                )?;
            }
            let mut h_cr = vec![0.0f32; 4 * nh * 512];
            let mut h_cs = vec![0.0f32; 4 * nh * 512];
            d_ctx_ref.download_at_async(0, &mut h_cr, &stream)?;
            d_ctx_sp.download_at_async(0, &mut h_cs, &stream)?;
            stream.synchronize()?;
            if h_cr != h_cs {
                return Err("Wave-11 dfly sparse single dense-fallback not bit-exact".to_string());
            }

            // SAFETY: dense fallback batch-k1 dfly buffers hold 2 reqs (B=4) x nh=16 x split_kv=4.
            unsafe {
                let mut ab_ref: [*mut c_void; 17] = [
                    &mut pqa as *mut _ as *mut c_void,
                    &mut ptc as *mut _ as *mut c_void,
                    &mut pdc as *mut _ as *mut c_void,
                    &mut ps as *mut _ as *mut c_void,
                    &mut pcr as *mut _ as *mut c_void,
                    &mut pacc as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pl as *mut _ as *mut c_void,
                    &mut pbt as *mut _ as *mut c_void,
                    &mut mb_i as *mut _ as *mut c_void,
                    &mut bs_i as *mut _ as *mut c_void,
                    &mut panc as *mut _ as *mut c_void,
                    &mut kq8_i as *mut _ as *mut c_void,
                    &mut fr_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut skv_i as *mut _ as *mut c_void,
                ];
                kernels.k_dfly_batch_k1_attn_tc_split.launch(
                    (1, split_kv as u32, 4),
                    (256, 1, 1),
                    0,
                    &stream,
                    &mut ab_ref,
                )?;
                let mut ar_ref: [*mut c_void; 8] = [
                    &mut pacc as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pl as *mut _ as *mut c_void,
                    &mut pcr as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut skv_i as *mut _ as *mut c_void,
                    &mut fr_i as *mut _ as *mut c_void,
                ];
                kernels.k_mla_paged_attn_tc_reduce.launch(
                    (nh as u32, 4, 1),
                    (256, 1, 1),
                    0,
                    &stream,
                    &mut ar_ref,
                )?;
                let mut ab_sp: [*mut c_void; 22] = [
                    &mut pqa as *mut _ as *mut c_void,
                    &mut ptc as *mut _ as *mut c_void,
                    &mut pdc as *mut _ as *mut c_void,
                    &mut ps as *mut _ as *mut c_void,
                    &mut pcs as *mut _ as *mut c_void,
                    &mut pacc as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pl as *mut _ as *mut c_void,
                    &mut pbt as *mut _ as *mut c_void,
                    &mut ptg as *mut _ as *mut c_void,
                    &mut ptgp as *mut _ as *mut c_void,
                    &mut mb_i as *mut _ as *mut c_void,
                    &mut bs_i as *mut _ as *mut c_void,
                    &mut panc as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut itk_i as *mut _ as *mut c_void,
                    &mut kp_i as *mut _ as *mut c_void,
                    &mut kq8_i as *mut _ as *mut c_void,
                    &mut fr_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut skv_i as *mut _ as *mut c_void,
                ];
                kernels.k_dfly_batch_k1_attn_sparse_tc_split.launch(
                    (1, split_kv as u32, 4),
                    (256, 1, 1),
                    0,
                    &stream,
                    &mut ab_sp,
                )?;
                let mut ar_sp: [*mut c_void; 8] = [
                    &mut pacc as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pl as *mut _ as *mut c_void,
                    &mut pcs as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut skv_i as *mut _ as *mut c_void,
                    &mut fr_i as *mut _ as *mut c_void,
                ];
                kernels.k_mla_paged_attn_tc_reduce.launch(
                    (nh as u32, 4, 1),
                    (256, 1, 1),
                    0,
                    &stream,
                    &mut ar_sp,
                )?;
            }
            d_ctx_ref.download_at_async(0, &mut h_cr, &stream)?;
            d_ctx_sp.download_at_async(0, &mut h_cs, &stream)?;
            stream.synchronize()?;
            if h_cr != h_cs {
                return Err("Wave-11 dfly sparse batch_k1 dense-fallback not bit-exact".to_string());
            }
        }

        {
            let anchor_pos = 65_536usize;
            let idx_pos = 65_535i32;
            let max_blks_sp = anchor_pos / block_size + 1;
            let mut bt_sp = vec![0i32; 2 * max_blks_sp];
            let mut topg_sp = vec![0i32; 2 * n_top];
            for req_i in 0..2 {
                let mut next_phys = 1i32;
                for k in 0..n_top {
                    let g = (k * 31 + req_i * 7 + 1) as i32;
                    topg_sp[req_i * n_top + k] = g;
                    let lb = (g as usize * kpool) / block_size;
                    if bt_sp[req_i * max_blks_sp + lb] == 0 {
                        bt_sp[req_i * max_blks_sp + lb] = next_phys;
                        next_phys = (next_phys % (n_phys_blks as i32 - 2)) + 1;
                    }
                }
                let tail_lb = (anchor_pos - 4) / block_size;
                bt_sp[req_i * max_blks_sp + tail_lb] = (n_phys_blks - 1) as i32;
            }
            let anc_sp = [anchor_pos as i32, anchor_pos as i32];
            let tgp_sp = [idx_pos, idx_pos];
            let d_bt = ctx.alloc_bytes(bt_sp.len() * 4)?;
            let d_anc = ctx.alloc_bytes(8)?;
            let d_tgp = ctx.alloc_bytes(8)?;
            let d_topg = ctx.alloc_bytes(topg_sp.len() * 4)?;
            d_bt.upload_async(&bt_sp, &stream)?;
            d_anc.upload_async(&anc_sp, &stream)?;
            d_tgp.upload_async(&tgp_sp, &stream)?;
            d_topg.upload_async(&topg_sp, &stream)?;

            let (mut pqa, mut ptc, mut pdc, mut ps, mut pcs) = (
                d_qa_df.as_device_ptr(),
                d_tcache.as_device_ptr(),
                d_dcache.as_device_ptr(),
                d_sinks.as_device_ptr(),
                d_ctx_sp.as_device_ptr(),
            );
            let (mut pacc, mut pm, mut pl, mut pbt, mut ptg, mut ptgp, mut panc) = (
                d_pacc.as_device_ptr(),
                d_pm.as_device_ptr(),
                d_pl.as_device_ptr(),
                d_bt.as_device_ptr(),
                d_topg.as_device_ptr(),
                d_tgp.as_device_ptr(),
                d_anc.as_device_ptr(),
            );
            let (
                mut mb_i,
                mut bs_i,
                mut nt_i,
                mut itk_i,
                mut kp_i,
                mut kq8_i,
                mut fr_i,
                mut nh_i,
                mut b_i,
                mut skv_i,
            ) = (
                max_blks_sp as i32,
                block_size as i32,
                n_top as i32,
                index_topk as i32,
                kpool as i32,
                1i32,
                1i32,
                nh as i32,
                4i32,
                split_kv as i32,
            );
            // SAFETY: sparse dfly attention buffers hold B=4 rows x nh=16 heads at anchor_pos=65536.
            unsafe {
                let mut a_sp: [*mut c_void; 21] = [
                    &mut pqa as *mut _ as *mut c_void,
                    &mut ptc as *mut _ as *mut c_void,
                    &mut pdc as *mut _ as *mut c_void,
                    &mut ps as *mut _ as *mut c_void,
                    &mut pcs as *mut _ as *mut c_void,
                    &mut pacc as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pl as *mut _ as *mut c_void,
                    &mut pbt as *mut _ as *mut c_void,
                    &mut ptg as *mut _ as *mut c_void,
                    &mut ptgp as *mut _ as *mut c_void,
                    &mut bs_i as *mut _ as *mut c_void,
                    &mut panc as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut itk_i as *mut _ as *mut c_void,
                    &mut kp_i as *mut _ as *mut c_void,
                    &mut kq8_i as *mut _ as *mut c_void,
                    &mut fr_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut skv_i as *mut _ as *mut c_void,
                ];
                kernels.k_dfly_paged_attn_sparse_tc_split.launch(
                    (1, split_kv as u32, 4),
                    (256, 1, 1),
                    0,
                    &stream,
                    &mut a_sp,
                )?;
                let mut ar_sp: [*mut c_void; 8] = [
                    &mut pacc as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pl as *mut _ as *mut c_void,
                    &mut pcs as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut skv_i as *mut _ as *mut c_void,
                    &mut fr_i as *mut _ as *mut c_void,
                ];
                kernels.k_mla_paged_attn_tc_reduce.launch(
                    (nh as u32, 4, 1),
                    (256, 1, 1),
                    0,
                    &stream,
                    &mut ar_sp,
                )?;
            }
            let mut h_single = vec![0.0f32; 4 * nh * 512];
            d_ctx_sp.download_at_async(0, &mut h_single, &stream)?;
            stream.synchronize()?;

            // SAFETY: sparse batch-k1 dfly attention buffers hold 2 reqs (B=4) x nh=16 at anchor_pos=65536.
            unsafe {
                let mut ab_sp: [*mut c_void; 22] = [
                    &mut pqa as *mut _ as *mut c_void,
                    &mut ptc as *mut _ as *mut c_void,
                    &mut pdc as *mut _ as *mut c_void,
                    &mut ps as *mut _ as *mut c_void,
                    &mut pcs as *mut _ as *mut c_void,
                    &mut pacc as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pl as *mut _ as *mut c_void,
                    &mut pbt as *mut _ as *mut c_void,
                    &mut ptg as *mut _ as *mut c_void,
                    &mut ptgp as *mut _ as *mut c_void,
                    &mut mb_i as *mut _ as *mut c_void,
                    &mut bs_i as *mut _ as *mut c_void,
                    &mut panc as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut itk_i as *mut _ as *mut c_void,
                    &mut kp_i as *mut _ as *mut c_void,
                    &mut kq8_i as *mut _ as *mut c_void,
                    &mut fr_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut skv_i as *mut _ as *mut c_void,
                ];
                kernels.k_dfly_batch_k1_attn_sparse_tc_split.launch(
                    (1, split_kv as u32, 4),
                    (256, 1, 1),
                    0,
                    &stream,
                    &mut ab_sp,
                )?;
                let mut ar_sp: [*mut c_void; 8] = [
                    &mut pacc as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pl as *mut _ as *mut c_void,
                    &mut pcs as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut skv_i as *mut _ as *mut c_void,
                    &mut fr_i as *mut _ as *mut c_void,
                ];
                kernels.k_mla_paged_attn_tc_reduce.launch(
                    (nh as u32, 4, 1),
                    (256, 1, 1),
                    0,
                    &stream,
                    &mut ar_sp,
                )?;
            }
            let mut h_batch = vec![0.0f32; 4 * nh * 512];
            d_ctx_sp.download_at_async(0, &mut h_batch, &stream)?;
            stream.synchronize()?;

            let cpu_sparse_row = |req_i: usize, m_row: usize, n_draft: usize, draft_base: usize| -> Vec<f32> {
                let mut out = vec![0.0f32; nh * 512];
                let bt_row = &bt_sp[req_i * max_blks_sp..(req_i + 1) * max_blks_sp];
                let tg_row = &topg_sp[req_i * n_top..(req_i + 1) * n_top];
                let mut key_slices: Vec<&[f32]> = Vec::with_capacity(n_top * kpool + 4 + n_draft);
                for &g in tg_row {
                    for sub in 0..kpool {
                        let kp = (g as usize) * kpool + sub;
                        let slot = (bt_row[kp / block_size] as usize) * block_size + (kp % block_size);
                        key_slices.push(&target_dec[slot * 576..(slot + 1) * 576]);
                    }
                }
                for kp in (anchor_pos - 4)..anchor_pos {
                    let slot = (bt_row[kp / block_size] as usize) * block_size + (kp % block_size);
                    key_slices.push(&target_dec[slot * 576..(slot + 1) * 576]);
                }
                for d_i in 0..n_draft {
                    let ds = draft_base + d_i;
                    key_slices.push(&draft_dec[ds * 576..(ds + 1) * 576]);
                }
                for h in 0..nh {
                    let q_h = &qa[(m_row * nh + h) * 576..(m_row * nh + h + 1) * 576];
                    let mut m_max = sinks[h] as f64;
                    let mut scores = Vec::with_capacity(key_slices.len());
                    for k_row in &key_slices {
                        let mut dot = 0.0f64;
                        for d in 0..576 {
                            dot += (q_h[d] as f64) * (k_row[d] as f64);
                        }
                        let s = dot * 0.0625;
                        m_max = m_max.max(s);
                        scores.push(s);
                    }
                    let mut l_sum = ((sinks[h] as f64) - m_max).exp();
                    let mut acc = [0.0f64; 512];
                    for (k_row, &s) in key_slices.iter().zip(scores.iter()) {
                        let w = (s - m_max).exp();
                        l_sum += w;
                        for d in 0..512 {
                            acc[d] += w * (k_row[d] as f64);
                        }
                    }
                    let inv = 1.0 / l_sum;
                    for d in 0..512 {
                        out[h * 512 + d] = (acc[d] * inv) as f32;
                    }
                }
                out
            };

            for m_row in 0..4usize {
                let ref_s = cpu_sparse_row(0, m_row, m_row + 1, 0);
                let err_s = rel_l2_f32(&h_single[m_row * nh * 512..(m_row + 1) * nh * 512], &ref_s);
                if err_s > 1e-2 {
                    return Err(format!(
                        "Wave-11 dfly sparse single parity fail m={m_row} rel_l2={err_s:.4e}"
                    ));
                }
                let req_i = m_row >> 1;
                let ref_b = cpu_sparse_row(req_i, m_row, (m_row & 1) + 1, req_i * 2);
                let err_b = rel_l2_f32(&h_batch[m_row * nh * 512..(m_row + 1) * nh * 512], &ref_b);
                if err_b > 1e-2 {
                    return Err(format!(
                        "Wave-11 dfly sparse batch_k1 parity fail m={m_row} rel_l2={err_b:.4e}"
                    ));
                }
            }
        }
    }

    {
        let m_u = 16usize;
        let kv_in: Vec<f32> = (0..m_u * 576).map(|_| rng.next_f32(0.75)).collect();
        let norm_w: Vec<f32> = (0..512).map(|i| 0.5 + (i % 13) as f32 * 0.05).collect();
        let phys_u: Vec<i32> = (0..m_u as i32).collect();
        let pos_u: Vec<i32> = (0..m_u).map(|i| 262_144 + i as i32).collect();
        let d_kv_in = ctx.alloc_bytes(kv_in.len() * 4)?;
        let d_nw_u = ctx.alloc_bytes(512 * 4)?;
        let d_phys_u = ctx.alloc_bytes(m_u * 4)?;
        let d_pos_u = ctx.alloc_bytes(m_u * 4)?;
        let d_vram_u = ctx.alloc_bytes(m_u * 656)?;
        let mut uva_buf = ctx.alloc_host_mapped_numa_preferred(1 << 20, Some(1))?;
        // SAFETY: uva_buf holds 1 MiB >= m_u * 656 bytes of writable host-mapped memory before GPU launch.
        unsafe {
            core::slice::from_raw_parts_mut(uva_buf.as_mut_ptr(), m_u * 656).fill(0);
        }
        d_kv_in.upload_async(&kv_in, &stream)?;
        d_nw_u.upload_async(&norm_w, &stream)?;
        d_phys_u.upload_async(&phys_u, &stream)?;
        d_pos_u.upload_async(&pos_u, &stream)?;

        let (mut pkv, mut pnw, mut pvram, mut puva, mut pph, mut ppos) = (
            d_kv_in.as_device_ptr(),
            d_nw_u.as_device_ptr(),
            d_vram_u.as_device_ptr(),
            uva_buf.as_device_ptr(),
            d_phys_u.as_device_ptr(),
            d_pos_u.as_device_ptr(),
        );
        let (mut m_i, mut th_f, mut eps_f) = (m_u as i32, 10_000_000.0f32, 1e-6f32);
        // SAFETY: d_vram_u and uva_buf hold at least m_u x 656 bytes mapped to GPU device memory.
        unsafe {
            let mut av: [*mut c_void; 8] = [
                &mut pkv as *mut _ as *mut c_void,
                &mut pnw as *mut _ as *mut c_void,
                &mut pvram as *mut _ as *mut c_void,
                &mut pph as *mut _ as *mut c_void,
                &mut ppos as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut th_f as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
            ];
            kernels.k_kv_write_q8.launch(
                (m_u as u32, 1, 1),
                (256, 1, 1),
                0,
                &stream,
                &mut av,
            )?;
            let mut au: [*mut c_void; 8] = [
                &mut pkv as *mut _ as *mut c_void,
                &mut pnw as *mut _ as *mut c_void,
                &mut puva as *mut _ as *mut c_void,
                &mut pph as *mut _ as *mut c_void,
                &mut ppos as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut th_f as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
            ];
            kernels.k_kv_write_q8.launch(
                (m_u as u32, 1, 1),
                (256, 1, 1),
                0,
                &stream,
                &mut au,
            )?;
        }
        let mut h_vram = vec![0u8; m_u * 656];
        d_vram_u.download_at_async(0, &mut h_vram, &stream)?;
        stream.synchronize()?;
        // SAFETY: stream synchronized after GPU write; uva_buf holds 1 MiB >= m_u * 656 bytes.
        let uva_read = unsafe { core::slice::from_raw_parts(uva_buf.as_ptr(), m_u * 656) };
        if uva_read != h_vram.as_slice() {
            return Err("Wave-11 HostMappedMmap UVA k_kv_write_paged_q8 roundtrip mismatch".to_string());
        }
    }

    println!("Wave-10+11 GPU kernel parity self-tests: PASS (R4 repack/dequant, M=5..8, pick_cand_step, compact_filter_v2, dfly fused norms/gather, FP64 RoPE 256K-1M, Q8 kpool prefill/decode, 2-pass topk511 65K, chunked union_mask_v2 131K, sparse dfly2 single+batch_k1, NUMA UVA host-mapped KV)");
    Ok(())
}
