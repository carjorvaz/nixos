//! Two-term `Q8_1` activation quantization, `fwht64_f32`, and `4224`-byte transposed `ActRow`.
//!
//! Matches `Niko1221/Strata/engine/src/hy4flash/run/hy4_cpu_k512.h` and `sk_codecs.cpp`.

use crate::sk_formats::{NUM_SUB, SUB_G};

pub const HY4_D: usize = 1536;
pub const HY4_NB: usize = HY4_D / SUB_G; // 24
pub const HY4_NSB: usize = HY4_NB / NUM_SUB; // 6 super-blocks of 256

/// 64-element Q8_1 activation block (`qs` aligned to 64 bytes).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct BlockQ8_1G64 {
    pub qs: [i8; 64],
    pub d: f32,
    pub s: f32, // d * sum(qs[0..64])
}

impl Default for BlockQ8_1G64 {
    fn default() -> Self {
        Self {
            qs: [0; 64],
            d: 0.0,
            s: 0.0,
        }
    }
}

/// Transposed 4-plane activation row for `K = 1536` (`6` superblocks of `256`).
/// Exact match to `hy4::ActRow` (`4224` bytes, 64-byte aligned).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct ActRow {
    pub xj: [[[i8; 64]; 4]; HY4_NSB],
    pub xd: [[f32; 16]; HY4_NSB],
    pub xs4: [[f32; 16]; HY4_NSB],
    pub xjb: [[[i8; 64]; 4]; HY4_NSB],
    pub xdb: [[f32; 16]; HY4_NSB],
}

impl Default for ActRow {
    fn default() -> Self {
        Self {
            xj: [[[0; 64]; 4]; HY4_NSB],
            xd: [[0.0; 16]; HY4_NSB],
            xs4: [[0.0; 16]; HY4_NSB],
            xjb: [[[0; 64]; 4]; HY4_NSB],
            xdb: [[0.0; 16]; HY4_NSB],
        }
    }
}

/// Quantize `x` (`x.len() == out.len() * 64`) into `BlockQ8_1G64` (`sk_codecs.cpp:475-495`).
pub fn quantize_q8_1_g64(x: &[f32], out: &mut [BlockQ8_1G64]) {
    assert_eq!(x.len(), out.len() * SUB_G);
    #[cfg(target_arch = "x86_64")]
    {
        if crate::moe_pool::has_cascadelake_vnni() {
            unsafe {
                crate::avx512_sk::quantize_q8_1_g64_avx512(x, out);
            }
            return;
        }
    }
    quantize_q8_1_g64_scalar(x, out);
}

/// Scalar `Q8_1` 64-element quantization (used on non-AVX512 hosts & oracle parity checks).
pub fn quantize_q8_1_g64_scalar(x: &[f32], out: &mut [BlockQ8_1G64]) {
    assert_eq!(x.len(), out.len() * SUB_G);
    for (chunk, blk) in x.chunks_exact(SUB_G).zip(out.iter_mut()) {
        let mut amax = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax / 127.0f32;
        let inv = if d > 0.0 { 1.0f32 / d } else { 0.0 };
        let mut sum = 0i32;
        for (i, &v) in chunk.iter().enumerate() {
            // round_ties_even matches C++ std::nearbyintf under default IEEE rounding
            let q = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i32;
            blk.qs[i] = q as i8;
            sum += q;
        }
        blk.d = d;
        blk.s = d * (sum as f32);
    }
}

/// Compute second-term residual `Q8_1` blocks: `r = x - q1.d * q1.qs` (`hy4_cpu_experts.cpp:1286`).
pub fn residual_blocks_q8_1(x: &[f32], q1: &[BlockQ8_1G64], q2: &mut [BlockQ8_1G64]) {
    assert_eq!(x.len(), q1.len() * SUB_G);
    assert_eq!(q1.len(), q2.len());
    let mut r = [0.0f32; SUB_G];
    for (b, (b1, b2)) in q1.iter().zip(q2.iter_mut()).enumerate() {
        let xb = &x[b * SUB_G..(b + 1) * SUB_G];
        let d = b1.d;
        for i in 0..SUB_G {
            r[i] = xb[i] - d * (b1.qs[i] as f32);
        }
        quantize_q8_1_g64(&r, core::slice::from_mut(b2));
    }
}

/// Normalized 64-wide Block-Hadamard transform (`sk_codecs.cpp:497-516`).
pub fn fwht64_f32(input: &[f32], output: &mut [f32]) {
    assert_eq!(input.len(), output.len());
    assert_eq!(input.len() % 64, 0);
    const INV8: f32 = 0.125;
    let mut tmp = [0.0f32; 64];
    for (src, dst) in input.chunks_exact(64).zip(output.chunks_exact_mut(64)) {
        tmp.copy_from_slice(src);
        let mut len = 1usize;
        while len < 64 {
            let step = len << 1;
            let mut i = 0;
            while i < 64 {
                for j in 0..len {
                    let u = tmp[i + j];
                    let v = tmp[i + j + len];
                    tmp[i + j] = u + v;
                    tmp[i + j + len] = u - v;
                }
                i += step;
            }
            len <<= 1;
        }
        for (d, &t) in dst.iter_mut().zip(tmp.iter()) {
            *d = t * INV8;
        }
    }
}

/// 64-byte aligned wrapper for elements stored in `DynActRow` vectors.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct Align64<T>(pub T);

/// Raw 64-byte aligned pointers to transposed superblock activation buffers (`n_sb` entries each).
#[derive(Clone, Copy)]
pub struct ActPtrs {
    pub xj: *const [[i8; 64]; 4],
    pub xd: *const [f32; 16],
    pub xs4: *const [f32; 16],
    pub xjb: *const [[i8; 64]; 4],
    pub xdb: *const [f32; 16],
}

unsafe impl Send for ActPtrs {}
unsafe impl Sync for ActPtrs {}

/// Arbitrary-width (`K % 256 == 0`) transposed 4-plane activation row (`64`-byte aligned per element).
#[derive(Clone)]
pub struct DynActRow {
    pub n_sb: usize,
    pub xj: Vec<Align64<[[i8; 64]; 4]>>,
    pub xd: Vec<Align64<[f32; 16]>>,
    pub xs4: Vec<Align64<[f32; 16]>>,
    pub xjb: Vec<Align64<[[i8; 64]; 4]>>,
    pub xdb: Vec<Align64<[f32; 16]>>,
}

impl DynActRow {
    pub fn new(ncols: usize) -> Self {
        assert_eq!(ncols % 256, 0, "DynActRow width {ncols} must be multiple of 256");
        let n_sb = ncols / 256;
        Self {
            n_sb,
            xj: vec![Align64([[0; 64]; 4]); n_sb],
            xd: vec![Align64([0.0; 16]); n_sb],
            xs4: vec![Align64([0.0; 16]); n_sb],
            xjb: vec![Align64([[0; 64]; 4]); n_sb],
            xdb: vec![Align64([0.0; 16]); n_sb],
        }
    }

    #[inline]
    pub fn as_ptrs(&self) -> ActPtrs {
        ActPtrs {
            xj: self.xj.as_ptr() as *const [[i8; 64]; 4],
            xd: self.xd.as_ptr() as *const [f32; 16],
            xs4: self.xs4.as_ptr() as *const [f32; 16],
            xjb: self.xjb.as_ptr() as *const [[i8; 64]; 4],
            xdb: self.xdb.as_ptr() as *const [f32; 16],
        }
    }
}

impl ActRow {
    #[inline]
    pub fn as_ptrs(&self) -> ActPtrs {
        ActPtrs {
            xj: self.xj.as_ptr(),
            xd: self.xd.as_ptr(),
            xs4: self.xs4.as_ptr(),
            xjb: self.xjb.as_ptr(),
            xdb: self.xdb.as_ptr(),
        }
    }
}

/// Portable scalar store of one `BlockQ8_1G64` into raw `ActPtrs` (`b < n_sb * 4`).
#[inline]
pub fn store_block_ptrs_scalar(
    xj: &mut [[[i8; 64]; 4]],
    xd: &mut [[f32; 16]],
    xs4: &mut [[f32; 16]],
    xjb: &mut [[[i8; 64]; 4]],
    xdb: &mut [[f32; 16]],
    b: usize,
    blk: &BlockQ8_1G64,
    blk2: Option<&BlockQ8_1G64>,
) {
    let sb = b >> 2;
    let l = b & 3;
    for k in 0..16 {
        for j in 0..4 {
            xj[sb][j][l * 16 + k] = blk.qs[4 * k + j];
        }
    }
    for o in 0..4 {
        xd[sb][l * 4 + o] = blk.d;
    }
    if let Some(b2) = blk2 {
        for k in 0..16 {
            for j in 0..4 {
                xjb[sb][j][l * 16 + k] = b2.qs[4 * k + j];
            }
        }
        for o in 0..4 {
            xdb[sb][l * 4 + o] = b2.d;
            xs4[sb][l * 4 + o] = 0.25 * (blk.s + b2.s);
        }
    } else {
        for o in 0..4 {
            xs4[sb][l * 4 + o] = 0.25 * blk.s;
        }
    }
}

/// Portable scalar store of one `BlockQ8_1G64` (and optional residual `blk2`) into `ActRow`.
#[inline]
pub fn store_block_scalar(
    a: &mut ActRow,
    b: usize,
    blk: &BlockQ8_1G64,
    blk2: Option<&BlockQ8_1G64>,
) {
    store_block_ptrs_scalar(
        &mut a.xj, &mut a.xd, &mut a.xs4, &mut a.xjb, &mut a.xdb, b, blk, blk2,
    );
}

/// Store quantized `x` (`x.len() == out.n_sb * 256`) into `DynActRow` (portable path).
pub fn quantize_dyn_act_row_scalar(x: &[f32], hi: bool, out: &mut DynActRow) {
    assert_eq!(x.len(), out.n_sb * 256);
    let nb = out.n_sb * 4;
    let mut q1 = vec![BlockQ8_1G64::default(); nb];
    quantize_q8_1_g64(x, &mut q1);
    let q2 = if hi {
        let mut r = vec![BlockQ8_1G64::default(); nb];
        residual_blocks_q8_1(x, &q1, &mut r);
        Some(r)
    } else {
        None
    };
    let xj = unsafe { core::slice::from_raw_parts_mut(out.xj.as_mut_ptr() as *mut [[i8; 64]; 4], out.n_sb) };
    let xd = unsafe { core::slice::from_raw_parts_mut(out.xd.as_mut_ptr() as *mut [f32; 16], out.n_sb) };
    let xs4 = unsafe { core::slice::from_raw_parts_mut(out.xs4.as_mut_ptr() as *mut [f32; 16], out.n_sb) };
    let xjb = unsafe { core::slice::from_raw_parts_mut(out.xjb.as_mut_ptr() as *mut [[i8; 64]; 4], out.n_sb) };
    let xdb = unsafe { core::slice::from_raw_parts_mut(out.xdb.as_mut_ptr() as *mut [f32; 16], out.n_sb) };
    for b in 0..nb {
        store_block_ptrs_scalar(xj, xd, xs4, xjb, xdb, b, &q1[b], q2.as_ref().map(|v| &v[b]));
    }
}
