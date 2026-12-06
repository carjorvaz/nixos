use crate::sk_formats::{NUM_SUB, SUB_G};

pub const HY4_D: usize = 1536;
pub const HY4_NB: usize = HY4_D / SUB_G;
pub const HY4_NSB: usize = HY4_NB / NUM_SUB;

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct BlockQ8_1G64 {
    pub qs: [i8; 64],
    pub d: f32,
    pub s: f32,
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

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct ActSb {
    pub xj: [[i8; 64]; 4],
    pub xd: [f32; 16],
    pub xs4: [f32; 16],
    pub xjb: [[i8; 64]; 4],
    pub xdb: [f32; 16],
}

impl Default for ActSb {
    fn default() -> Self {
        Self {
            xj: [[0; 64]; 4],
            xd: [0.0; 16],
            xs4: [0.0; 16],
            xjb: [[0; 64]; 4],
            xdb: [0.0; 16],
        }
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct ActSbLo {
    pub xj: [[i8; 64]; 4],
    pub xd: [f32; 16],
    pub xs4: [f32; 16],
}

impl Default for ActSbLo {
    fn default() -> Self {
        Self {
            xj: [[0; 64]; 4],
            xd: [0.0; 16],
            xs4: [0.0; 16],
        }
    }
}

pub const ACT_SB_HI_STRIDE: usize = core::mem::size_of::<ActSb>();
pub const ACT_SB_LO_STRIDE: usize = core::mem::size_of::<ActSbLo>();
pub const ACT_SB_XJ_OFF: usize = 0;
pub const ACT_SB_XD_OFF: usize = 256;
pub const ACT_SB_XS4_OFF: usize = 320;
pub const ACT_SB_XJB_OFF: usize = 384;
pub const ACT_SB_XDB_OFF: usize = 640;

const _: () = {
    assert!(ACT_SB_HI_STRIDE == 704);
    assert!(ACT_SB_LO_STRIDE == 384);
    assert!(core::mem::offset_of!(ActSb, xj) == ACT_SB_XJ_OFF);
    assert!(core::mem::offset_of!(ActSb, xd) == ACT_SB_XD_OFF);
    assert!(core::mem::offset_of!(ActSb, xs4) == ACT_SB_XS4_OFF);
    assert!(core::mem::offset_of!(ActSb, xjb) == ACT_SB_XJB_OFF);
    assert!(core::mem::offset_of!(ActSb, xdb) == ACT_SB_XDB_OFF);
    assert!(core::mem::offset_of!(ActSbLo, xj) == ACT_SB_XJ_OFF);
    assert!(core::mem::offset_of!(ActSbLo, xd) == ACT_SB_XD_OFF);
    assert!(core::mem::offset_of!(ActSbLo, xs4) == ACT_SB_XS4_OFF);
};

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct ActRow {
    pub sb: [ActSb; HY4_NSB],
}

impl Default for ActRow {
    fn default() -> Self {
        Self {
            sb: [ActSb::default(); HY4_NSB],
        }
    }
}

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
            let q = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i32;
            blk.qs[i] = q as i8;
            sum += q;
        }
        blk.d = d;
        blk.s = d * (sum as f32);
    }
}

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

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct Align64<T>(pub T);

#[derive(Clone, Copy)]
pub struct ActPtrs {
    pub base: *const u8,
    pub sb_stride: usize,
}

impl ActPtrs {
    #[inline]
    pub const fn null() -> Self {
        Self {
            base: core::ptr::null(),
            sb_stride: 0,
        }
    }

    #[inline]
    pub unsafe fn sb_ptr(self, s: usize) -> *const u8 {
        self.base.add(s * self.sb_stride)
    }
}

// SAFETY: ActPtrs is a read-only pointer view into activation slabs synchronized by callers.
unsafe impl Send for ActPtrs {}
// SAFETY: ActPtrs is a read-only pointer view into activation slabs synchronized by callers.
unsafe impl Sync for ActPtrs {}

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

    pub fn pack_aos(&self, hi: bool, dst: &mut [ActSb]) {
        assert!(dst.len() >= self.n_sb);
        for s in 0..self.n_sb {
            dst[s].xj = self.xj[s].0;
            dst[s].xd = self.xd[s].0;
            dst[s].xs4 = self.xs4[s].0;
            if hi {
                dst[s].xjb = self.xjb[s].0;
                dst[s].xdb = self.xdb[s].0;
            }
        }
    }
}

impl ActRow {
    #[inline]
    pub fn as_ptrs(&self) -> ActPtrs {
        ActPtrs {
            base: self.sb.as_ptr() as *const u8,
            sb_stride: ACT_SB_HI_STRIDE,
        }
    }
}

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

#[inline]
pub fn store_block_scalar(
    a: &mut ActRow,
    b: usize,
    blk: &BlockQ8_1G64,
    blk2: Option<&BlockQ8_1G64>,
) {
    let sb = b >> 2;
    let l = b & 3;
    let dst = &mut a.sb[sb];
    for k in 0..16 {
        for j in 0..4 {
            dst.xj[j][l * 16 + k] = blk.qs[4 * k + j];
        }
    }
    for o in 0..4 {
        dst.xd[l * 4 + o] = blk.d;
    }
    if let Some(b2) = blk2 {
        for k in 0..16 {
            for j in 0..4 {
                dst.xjb[j][l * 16 + k] = b2.qs[4 * k + j];
            }
        }
        for o in 0..4 {
            dst.xdb[l * 4 + o] = b2.d;
            dst.xs4[l * 4 + o] = 0.25 * (blk.s + b2.s);
        }
    } else {
        for o in 0..4 {
            dst.xs4[l * 4 + o] = 0.25 * blk.s;
        }
    }
}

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
