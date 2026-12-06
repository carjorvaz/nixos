use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;
#[cfg(target_os = "linux")]
use std::collections::{BTreeMap, BTreeSet};
#[cfg(target_os = "linux")]
use std::fs::File;
#[cfg(target_os = "linux")]
use std::os::unix::fs::FileExt;
#[cfg(target_os = "linux")]
use std::sync::Barrier;
#[cfg(target_os = "linux")]
use std::thread;

use ti_cuda::ffi::OS_PAGE_SIZE;
use ti_cuda::{CudaContext, CudaHostRegistration};
use ti_format::gguf::GgmlType;

use crate::config::{align_up, NumaNode0Policy, Qwen4RuntimeConfig};
use crate::cpu_iq::Qwen4CpuPool;
use crate::quants::{f16_to_f32, BlockQ8K, BlockQ8_1, IQ1M_DELTA, QK2_0, QK4_NL, QK_K};
use crate::tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS,
    KSIGNS_IQ2XS, KVALUES_IQ4NL,
};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockIq1MR4 {
    pub qs: [[u8; 32]; 4],
    pub qh: [[u8; 16]; 4],
    pub sc: [[u16; 4]; 4],
}
const _: () = assert!(core::mem::size_of::<BlockIq1MR4>() == 224);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockIq2XxsR4 {
    pub qs: [[u8; 64]; 4],
    pub d: [u16; 4],
}
const _: () = assert!(core::mem::size_of::<BlockIq2XxsR4>() == 264);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockIq2XsR4 {
    pub qs: [[u8; 64]; 4],
    pub sc: [[u8; 8]; 4],
    pub d: [u16; 4],
}
const _: () = assert!(core::mem::size_of::<BlockIq2XsR4>() == 296);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockIq2SR4 {
    pub qs: [[u8; 32]; 4],
    pub signs: [[u8; 32]; 4],
    pub qh: [[u8; 8]; 4],
    pub sc: [[u8; 8]; 4],
    pub d: [u16; 4],
}
const _: () = assert!(core::mem::size_of::<BlockIq2SR4>() == 328);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockIq3XxsR4 {
    pub qs: [[u8; 64]; 4],
    pub signs: [[u8; 32]; 4],
    pub sc: [[u8; 4]; 4],
    pub d: [u16; 4],
}
const _: () = assert!(core::mem::size_of::<BlockIq3XxsR4>() == 408);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockIq3SR4 {
    pub qs: [[u8; 64]; 4],
    pub signs: [[u8; 32]; 4],
    pub qh: [[u8; 8]; 4],
    pub sc: [[u8; 4]; 4],
    pub d: [u16; 4],
}
const _: () = assert!(core::mem::size_of::<BlockIq3SR4>() == 440);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockIq4XsR4 {
    pub qs: [[u8; 128]; 4],
    pub sc_i8: [[i8; 8]; 4],
    pub d: [u16; 4],
}
const _: () = assert!(core::mem::size_of::<BlockIq4XsR4>() == 552);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockIq4NlR4 {
    pub qs0: [[u8; 16]; 4],
    pub qs1: [[u8; 16]; 4],
    pub d0: [u16; 4],
    pub d1: [u16; 4],
}
const _: () = assert!(core::mem::size_of::<BlockIq4NlR4>() == 144);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ20R4 {
    pub qs: [[u8; 16]; 4],
    pub d: [u16; 4],
}
const _: () = assert!(core::mem::size_of::<BlockQ20R4>() == 72);

#[inline]
pub const fn r4_supported(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::IQ1_M
            | GgmlType::IQ2_XXS
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ3_S
            | GgmlType::IQ4_XS
            | GgmlType::IQ4_NL
            | GgmlType::Q2_0
    )
}

#[inline]
pub const fn r4_block_bytes(ty: GgmlType) -> Option<usize> {
    match ty {
        GgmlType::IQ1_M => Some(core::mem::size_of::<BlockIq1MR4>()),
        GgmlType::IQ2_XXS => Some(core::mem::size_of::<BlockIq2XxsR4>()),
        GgmlType::IQ2_XS => Some(core::mem::size_of::<BlockIq2XsR4>()),
        GgmlType::IQ2_S => Some(core::mem::size_of::<BlockIq2SR4>()),
        GgmlType::IQ3_XXS => Some(core::mem::size_of::<BlockIq3XxsR4>()),
        GgmlType::IQ3_S => Some(core::mem::size_of::<BlockIq3SR4>()),
        GgmlType::IQ4_XS => Some(core::mem::size_of::<BlockIq4XsR4>()),
        GgmlType::IQ4_NL => Some(core::mem::size_of::<BlockIq4NlR4>()),
        GgmlType::Q2_0 => Some(core::mem::size_of::<BlockQ20R4>()),
        _ => None,
    }
}

#[inline]
pub const fn r4_k_step(ty: GgmlType) -> Option<usize> {
    match ty {
        GgmlType::IQ1_M
        | GgmlType::IQ2_XXS
        | GgmlType::IQ2_XS
        | GgmlType::IQ2_S
        | GgmlType::IQ3_XXS
        | GgmlType::IQ3_S
        | GgmlType::IQ4_XS => Some(QK_K),
        GgmlType::IQ4_NL => Some(QK4_NL * 2),
        GgmlType::Q2_0 => Some(QK2_0),
        _ => None,
    }
}

#[inline]
pub const fn r4_matrix_bytes(ty: GgmlType, n_rows: usize, k_cols: usize) -> Option<usize> {
    if n_rows % 4 != 0 {
        return None;
    }
    let Some(k_step) = r4_k_step(ty) else {
        return None;
    };
    if k_cols % k_step != 0 {
        return None;
    }
    let Some(bb) = r4_block_bytes(ty) else {
        return None;
    };
    let n_rg = n_rows / 4;
    let n_kb = k_cols / k_step;
    match n_rg.checked_mul(n_kb) {
        Some(v) => v.checked_mul(bb),
        None => None,
    }
}

pub fn repack_iq1_m_to_r4(raw: &[u8], n_rows: usize, k_cols: usize, dst: &mut [u8]) {
    assert_eq!(n_rows % 4, 0);
    assert_eq!(k_cols % QK_K, 0);
    let nb = k_cols / QK_K;
    let row_bytes = nb * 56;
    let n_rg = n_rows / 4;
    let blk_sz = core::mem::size_of::<BlockIq1MR4>();
    assert_eq!(raw.len(), n_rows * row_bytes);
    assert_eq!(dst.len(), n_rg * nb * blk_sz);
    for rg in 0..n_rg {
        for b in 0..nb {
            let mut out = BlockIq1MR4 {
                qs: [[0; 32]; 4],
                qh: [[0; 16]; 4],
                sc: [[0; 4]; 4],
            };
            for r in 0..4 {
                let off = (rg * 4 + r) * row_bytes + b * 56;
                out.qs[r].copy_from_slice(&raw[off..off + 32]);
                out.qh[r].copy_from_slice(&raw[off + 32..off + 48]);
                for k in 0..4 {
                    out.sc[r][k] = u16::from_le_bytes([raw[off + 48 + k * 2], raw[off + 49 + k * 2]]);
                }
            }
            let doff = (rg * nb + b) * blk_sz;
            // SAFETY: BlockIq1MR4 is #[repr(C)] POD and dst[doff..doff+blk_sz] has exact size.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (&out as *const BlockIq1MR4) as *const u8,
                    dst.as_mut_ptr().add(doff),
                    blk_sz,
                );
            }
        }
    }
}

pub fn repack_iq2_xxs_to_r4(raw: &[u8], n_rows: usize, k_cols: usize, dst: &mut [u8]) {
    assert_eq!(n_rows % 4, 0);
    assert_eq!(k_cols % QK_K, 0);
    let nb = k_cols / QK_K;
    let row_bytes = nb * 66;
    let n_rg = n_rows / 4;
    let blk_sz = core::mem::size_of::<BlockIq2XxsR4>();
    assert_eq!(raw.len(), n_rows * row_bytes);
    assert_eq!(dst.len(), n_rg * nb * blk_sz);
    for rg in 0..n_rg {
        for b in 0..nb {
            let mut out = BlockIq2XxsR4 {
                qs: [[0; 64]; 4],
                d: [0; 4],
            };
            for r in 0..4 {
                let off = (rg * 4 + r) * row_bytes + b * 66;
                out.d[r] = u16::from_le_bytes([raw[off], raw[off + 1]]);
                out.qs[r].copy_from_slice(&raw[off + 2..off + 66]);
            }
            let doff = (rg * nb + b) * blk_sz;
            // SAFETY: BlockIq2XxsR4 is #[repr(C)] POD and dst[doff..doff+blk_sz] has exact size.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (&out as *const BlockIq2XxsR4) as *const u8,
                    dst.as_mut_ptr().add(doff),
                    blk_sz,
                );
            }
        }
    }
}

pub fn repack_iq2_xs_to_r4(raw: &[u8], n_rows: usize, k_cols: usize, dst: &mut [u8]) {
    assert_eq!(n_rows % 4, 0);
    assert_eq!(k_cols % QK_K, 0);
    let nb = k_cols / QK_K;
    let row_bytes = nb * 74;
    let n_rg = n_rows / 4;
    let blk_sz = core::mem::size_of::<BlockIq2XsR4>();
    assert_eq!(raw.len(), n_rows * row_bytes);
    assert_eq!(dst.len(), n_rg * nb * blk_sz);
    for rg in 0..n_rg {
        for b in 0..nb {
            let mut out = BlockIq2XsR4 {
                qs: [[0; 64]; 4],
                sc: [[0; 8]; 4],
                d: [0; 4],
            };
            for r in 0..4 {
                let off = (rg * 4 + r) * row_bytes + b * 74;
                out.d[r] = u16::from_le_bytes([raw[off], raw[off + 1]]);
                out.qs[r].copy_from_slice(&raw[off + 2..off + 66]);
                out.sc[r].copy_from_slice(&raw[off + 66..off + 74]);
            }
            let doff = (rg * nb + b) * blk_sz;
            // SAFETY: BlockIq2XsR4 is #[repr(C)] POD and dst[doff..doff+blk_sz] has exact size.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (&out as *const BlockIq2XsR4) as *const u8,
                    dst.as_mut_ptr().add(doff),
                    blk_sz,
                );
            }
        }
    }
}

pub fn repack_iq2_s_to_r4(raw: &[u8], n_rows: usize, k_cols: usize, dst: &mut [u8]) {
    assert_eq!(n_rows % 4, 0);
    assert_eq!(k_cols % QK_K, 0);
    let nb = k_cols / QK_K;
    let row_bytes = nb * 82;
    let n_rg = n_rows / 4;
    let blk_sz = core::mem::size_of::<BlockIq2SR4>();
    assert_eq!(raw.len(), n_rows * row_bytes);
    assert_eq!(dst.len(), n_rg * nb * blk_sz);
    for rg in 0..n_rg {
        for b in 0..nb {
            let mut out = BlockIq2SR4 {
                qs: [[0; 32]; 4],
                signs: [[0; 32]; 4],
                qh: [[0; 8]; 4],
                sc: [[0; 8]; 4],
                d: [0; 4],
            };
            for r in 0..4 {
                let off = (rg * 4 + r) * row_bytes + b * 82;
                out.d[r] = u16::from_le_bytes([raw[off], raw[off + 1]]);
                out.qs[r].copy_from_slice(&raw[off + 2..off + 34]);
                out.signs[r].copy_from_slice(&raw[off + 34..off + 66]);
                out.qh[r].copy_from_slice(&raw[off + 66..off + 74]);
                out.sc[r].copy_from_slice(&raw[off + 74..off + 82]);
            }
            let doff = (rg * nb + b) * blk_sz;
            // SAFETY: BlockIq2SR4 is #[repr(C)] POD and dst[doff..doff+blk_sz] has exact size.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (&out as *const BlockIq2SR4) as *const u8,
                    dst.as_mut_ptr().add(doff),
                    blk_sz,
                );
            }
        }
    }
}

pub fn repack_iq3_xxs_to_r4(raw: &[u8], n_rows: usize, k_cols: usize, dst: &mut [u8]) {
    assert_eq!(n_rows % 4, 0);
    assert_eq!(k_cols % QK_K, 0);
    let nb = k_cols / QK_K;
    let row_bytes = nb * 98;
    let n_rg = n_rows / 4;
    let blk_sz = core::mem::size_of::<BlockIq3XxsR4>();
    assert_eq!(raw.len(), n_rows * row_bytes);
    assert_eq!(dst.len(), n_rg * nb * blk_sz);
    for rg in 0..n_rg {
        for b in 0..nb {
            let mut out = BlockIq3XxsR4 {
                qs: [[0; 64]; 4],
                signs: [[0; 32]; 4],
                sc: [[0; 4]; 4],
                d: [0; 4],
            };
            for r in 0..4 {
                let off = (rg * 4 + r) * row_bytes + b * 98;
                out.d[r] = u16::from_le_bytes([raw[off], raw[off + 1]]);
                out.qs[r].copy_from_slice(&raw[off + 2..off + 66]);
                let sas = &raw[off + 66..off + 98];
                for p in 0..4 {
                    let a0 = u32::from_le_bytes(sas[p * 8..p * 8 + 4].try_into().unwrap());
                    let a1 = u32::from_le_bytes(sas[p * 8 + 4..p * 8 + 8].try_into().unwrap());
                    for l in 0..4 {
                        out.signs[r][p * 8 + l] = KSIGNS_IQ2XS[((a0 >> (7 * l)) & 127) as usize];
                        out.signs[r][p * 8 + 4 + l] = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                    }
                    out.sc[r][p] = ((a0 >> 28) as u8) | (((a1 >> 28) as u8) << 4);
                }
            }
            let doff = (rg * nb + b) * blk_sz;
            // SAFETY: BlockIq3XxsR4 is #[repr(C)] POD and dst[doff..doff+blk_sz] has exact size.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (&out as *const BlockIq3XxsR4) as *const u8,
                    dst.as_mut_ptr().add(doff),
                    blk_sz,
                );
            }
        }
    }
}

pub fn repack_iq3_s_to_r4(raw: &[u8], n_rows: usize, k_cols: usize, dst: &mut [u8]) {
    assert_eq!(n_rows % 4, 0);
    assert_eq!(k_cols % QK_K, 0);
    let nb = k_cols / QK_K;
    let row_bytes = nb * 110;
    let n_rg = n_rows / 4;
    let blk_sz = core::mem::size_of::<BlockIq3SR4>();
    assert_eq!(raw.len(), n_rows * row_bytes);
    assert_eq!(dst.len(), n_rg * nb * blk_sz);
    for rg in 0..n_rg {
        for b in 0..nb {
            let mut out = BlockIq3SR4 {
                qs: [[0; 64]; 4],
                signs: [[0; 32]; 4],
                qh: [[0; 8]; 4],
                sc: [[0; 4]; 4],
                d: [0; 4],
            };
            for r in 0..4 {
                let off = (rg * 4 + r) * row_bytes + b * 110;
                out.d[r] = u16::from_le_bytes([raw[off], raw[off + 1]]);
                out.qs[r].copy_from_slice(&raw[off + 2..off + 66]);
                out.qh[r].copy_from_slice(&raw[off + 66..off + 74]);
                out.signs[r].copy_from_slice(&raw[off + 74..off + 106]);
                out.sc[r].copy_from_slice(&raw[off + 106..off + 110]);
            }
            let doff = (rg * nb + b) * blk_sz;
            // SAFETY: BlockIq3SR4 is #[repr(C)] POD and dst[doff..doff+blk_sz] has exact size.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (&out as *const BlockIq3SR4) as *const u8,
                    dst.as_mut_ptr().add(doff),
                    blk_sz,
                );
            }
        }
    }
}

pub fn repack_iq4_xs_to_r4(raw: &[u8], n_rows: usize, k_cols: usize, dst: &mut [u8]) {
    assert_eq!(n_rows % 4, 0);
    assert_eq!(k_cols % QK_K, 0);
    let nb = k_cols / QK_K;
    let row_bytes = nb * 136;
    let n_rg = n_rows / 4;
    let blk_sz = core::mem::size_of::<BlockIq4XsR4>();
    assert_eq!(raw.len(), n_rows * row_bytes);
    assert_eq!(dst.len(), n_rg * nb * blk_sz);
    for rg in 0..n_rg {
        for b in 0..nb {
            let mut out = BlockIq4XsR4 {
                qs: [[0; 128]; 4],
                sc_i8: [[0; 8]; 4],
                d: [0; 4],
            };
            for r in 0..4 {
                let off = (rg * 4 + r) * row_bytes + b * 136;
                out.d[r] = u16::from_le_bytes([raw[off], raw[off + 1]]);
                let scales_h = u16::from_le_bytes([raw[off + 2], raw[off + 3]]);
                let scales_l = &raw[off + 4..off + 8];
                for ib in 0..8 {
                    let ls = (((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0f) as u16)
                        | (((scales_h >> (2 * ib)) & 3) << 4);
                    out.sc_i8[r][ib] = ((ls as i32) - 32) as i8;
                }
                out.qs[r].copy_from_slice(&raw[off + 8..off + 136]);
            }
            let doff = (rg * nb + b) * blk_sz;
            // SAFETY: BlockIq4XsR4 is #[repr(C)] POD and dst[doff..doff+blk_sz] has exact size.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (&out as *const BlockIq4XsR4) as *const u8,
                    dst.as_mut_ptr().add(doff),
                    blk_sz,
                );
            }
        }
    }
}

pub fn repack_iq4_nl_to_r4(raw: &[u8], n_rows: usize, k_cols: usize, dst: &mut [u8]) {
    assert_eq!(n_rows % 4, 0);
    assert_eq!(k_cols % (QK4_NL * 2), 0);
    let nb_pair = k_cols / (QK4_NL * 2);
    let row_bytes = (k_cols / QK4_NL) * 18;
    let n_rg = n_rows / 4;
    let blk_sz = core::mem::size_of::<BlockIq4NlR4>();
    assert_eq!(raw.len(), n_rows * row_bytes);
    assert_eq!(dst.len(), n_rg * nb_pair * blk_sz);
    for rg in 0..n_rg {
        for bp in 0..nb_pair {
            let mut out = BlockIq4NlR4 {
                qs0: [[0; 16]; 4],
                qs1: [[0; 16]; 4],
                d0: [0; 4],
                d1: [0; 4],
            };
            for r in 0..4 {
                let off0 = (rg * 4 + r) * row_bytes + (bp * 2) * 18;
                let off1 = off0 + 18;
                out.d0[r] = u16::from_le_bytes([raw[off0], raw[off0 + 1]]);
                out.qs0[r].copy_from_slice(&raw[off0 + 2..off0 + 18]);
                out.d1[r] = u16::from_le_bytes([raw[off1], raw[off1 + 1]]);
                out.qs1[r].copy_from_slice(&raw[off1 + 2..off1 + 18]);
            }
            let doff = (rg * nb_pair + bp) * blk_sz;
            // SAFETY: BlockIq4NlR4 is #[repr(C)] POD and dst[doff..doff+blk_sz] has exact size.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (&out as *const BlockIq4NlR4) as *const u8,
                    dst.as_mut_ptr().add(doff),
                    blk_sz,
                );
            }
        }
    }
}

pub fn repack_q2_0_to_r4(raw: &[u8], n_rows: usize, k_cols: usize, dst: &mut [u8]) {
    assert_eq!(n_rows % 4, 0);
    assert_eq!(k_cols % QK2_0, 0);
    let nb = k_cols / QK2_0;
    let row_bytes = nb * 18;
    let n_rg = n_rows / 4;
    let blk_sz = core::mem::size_of::<BlockQ20R4>();
    assert_eq!(raw.len(), n_rows * row_bytes);
    assert_eq!(dst.len(), n_rg * nb * blk_sz);
    for rg in 0..n_rg {
        for b in 0..nb {
            let mut out = BlockQ20R4 {
                qs: [[0; 16]; 4],
                d: [0; 4],
            };
            for r in 0..4 {
                let off = (rg * 4 + r) * row_bytes + b * 18;
                out.d[r] = u16::from_le_bytes([raw[off], raw[off + 1]]);
                out.qs[r].copy_from_slice(&raw[off + 2..off + 18]);
            }
            let doff = (rg * nb + b) * blk_sz;
            // SAFETY: BlockQ20R4 is #[repr(C)] POD and dst[doff..doff+blk_sz] has exact size.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (&out as *const BlockQ20R4) as *const u8,
                    dst.as_mut_ptr().add(doff),
                    blk_sz,
                );
            }
        }
    }
}

pub fn repack_matrix_to_r4(ty: GgmlType, raw: &[u8], n_rows: usize, k_cols: usize, dst: &mut [u8]) {
    match ty {
        GgmlType::IQ1_M => repack_iq1_m_to_r4(raw, n_rows, k_cols, dst),
        GgmlType::IQ2_XXS => repack_iq2_xxs_to_r4(raw, n_rows, k_cols, dst),
        GgmlType::IQ2_XS => repack_iq2_xs_to_r4(raw, n_rows, k_cols, dst),
        GgmlType::IQ2_S => repack_iq2_s_to_r4(raw, n_rows, k_cols, dst),
        GgmlType::IQ3_XXS => repack_iq3_xxs_to_r4(raw, n_rows, k_cols, dst),
        GgmlType::IQ3_S => repack_iq3_s_to_r4(raw, n_rows, k_cols, dst),
        GgmlType::IQ4_XS => repack_iq4_xs_to_r4(raw, n_rows, k_cols, dst),
        GgmlType::IQ4_NL => repack_iq4_nl_to_r4(raw, n_rows, k_cols, dst),
        GgmlType::Q2_0 => repack_q2_0_to_r4(raw, n_rows, k_cols, dst),
        other => panic!("repack_matrix_to_r4 unsupported type {other:?}"),
    }
}

unsafe fn unrepack_iq1_m_from_r4_ptr(
    r4_ptr: *const u8,
    n_rows: usize,
    k_cols: usize,
    dst: &mut [u8],
) {
    assert_eq!(n_rows % 4, 0);
    assert_eq!(k_cols % QK_K, 0);
    let nb = k_cols / QK_K;
    let row_bytes = nb * 56;
    assert_eq!(dst.len(), n_rows * row_bytes);
    let blks = r4_ptr as *const BlockIq1MR4;
    let dst_base = dst.as_mut_ptr();
    for rg in 0..(n_rows / 4) {
        let mut row_ptrs = [
            dst_base.add((rg * 4) * row_bytes),
            dst_base.add((rg * 4 + 1) * row_bytes),
            dst_base.add((rg * 4 + 2) * row_bytes),
            dst_base.add((rg * 4 + 3) * row_bytes),
        ];
        for b in 0..nb {
            let blk = &*blks.add(rg * nb + b);
            for r in 0..4 {
                let p = row_ptrs[r];
                core::ptr::copy_nonoverlapping(blk.qs[r].as_ptr(), p, 32);
                core::ptr::copy_nonoverlapping(blk.qh[r].as_ptr(), p.add(32), 16);
                for k in 0..4 {
                    let sb = blk.sc[r][k].to_le_bytes();
                    *p.add(48 + k * 2) = sb[0];
                    *p.add(49 + k * 2) = sb[1];
                }
                row_ptrs[r] = p.add(56);
            }
        }
    }
}

unsafe fn unrepack_iq2_xxs_from_r4_ptr(
    r4_ptr: *const u8,
    n_rows: usize,
    k_cols: usize,
    dst: &mut [u8],
) {
    assert_eq!(n_rows % 4, 0);
    assert_eq!(k_cols % QK_K, 0);
    let nb = k_cols / QK_K;
    let row_bytes = nb * 66;
    assert_eq!(dst.len(), n_rows * row_bytes);
    let blks = r4_ptr as *const BlockIq2XxsR4;
    let dst_base = dst.as_mut_ptr();
    for rg in 0..(n_rows / 4) {
        let mut row_ptrs = [
            dst_base.add((rg * 4) * row_bytes),
            dst_base.add((rg * 4 + 1) * row_bytes),
            dst_base.add((rg * 4 + 2) * row_bytes),
            dst_base.add((rg * 4 + 3) * row_bytes),
        ];
        for b in 0..nb {
            let blk = &*blks.add(rg * nb + b);
            for r in 0..4 {
                let p = row_ptrs[r];
                let db = blk.d[r].to_le_bytes();
                *p = db[0];
                *p.add(1) = db[1];
                core::ptr::copy_nonoverlapping(blk.qs[r].as_ptr(), p.add(2), 64);
                row_ptrs[r] = p.add(66);
            }
        }
    }
}

unsafe fn unrepack_iq2_xs_from_r4_ptr(
    r4_ptr: *const u8,
    n_rows: usize,
    k_cols: usize,
    dst: &mut [u8],
) {
    assert_eq!(n_rows % 4, 0);
    assert_eq!(k_cols % QK_K, 0);
    let nb = k_cols / QK_K;
    let row_bytes = nb * 74;
    assert_eq!(dst.len(), n_rows * row_bytes);
    let blks = r4_ptr as *const BlockIq2XsR4;
    let dst_base = dst.as_mut_ptr();
    for rg in 0..(n_rows / 4) {
        let mut row_ptrs = [
            dst_base.add((rg * 4) * row_bytes),
            dst_base.add((rg * 4 + 1) * row_bytes),
            dst_base.add((rg * 4 + 2) * row_bytes),
            dst_base.add((rg * 4 + 3) * row_bytes),
        ];
        for b in 0..nb {
            let blk = &*blks.add(rg * nb + b);
            for r in 0..4 {
                let p = row_ptrs[r];
                let db = blk.d[r].to_le_bytes();
                *p = db[0];
                *p.add(1) = db[1];
                core::ptr::copy_nonoverlapping(blk.qs[r].as_ptr(), p.add(2), 64);
                core::ptr::copy_nonoverlapping(blk.sc[r].as_ptr(), p.add(66), 8);
                row_ptrs[r] = p.add(74);
            }
        }
    }
}

unsafe fn unrepack_iq2_s_from_r4_ptr(
    r4_ptr: *const u8,
    n_rows: usize,
    k_cols: usize,
    dst: &mut [u8],
) {
    assert_eq!(n_rows % 4, 0);
    assert_eq!(k_cols % QK_K, 0);
    let nb = k_cols / QK_K;
    let row_bytes = nb * 82;
    assert_eq!(dst.len(), n_rows * row_bytes);
    let blks = r4_ptr as *const BlockIq2SR4;
    let dst_base = dst.as_mut_ptr();
    for rg in 0..(n_rows / 4) {
        let mut row_ptrs = [
            dst_base.add((rg * 4) * row_bytes),
            dst_base.add((rg * 4 + 1) * row_bytes),
            dst_base.add((rg * 4 + 2) * row_bytes),
            dst_base.add((rg * 4 + 3) * row_bytes),
        ];
        for b in 0..nb {
            let blk = &*blks.add(rg * nb + b);
            for r in 0..4 {
                let p = row_ptrs[r];
                let db = blk.d[r].to_le_bytes();
                *p = db[0];
                *p.add(1) = db[1];
                core::ptr::copy_nonoverlapping(blk.qs[r].as_ptr(), p.add(2), 32);
                core::ptr::copy_nonoverlapping(blk.signs[r].as_ptr(), p.add(34), 32);
                core::ptr::copy_nonoverlapping(blk.qh[r].as_ptr(), p.add(66), 8);
                core::ptr::copy_nonoverlapping(blk.sc[r].as_ptr(), p.add(74), 8);
                row_ptrs[r] = p.add(82);
            }
        }
    }
}

unsafe fn unrepack_iq3_xxs_from_r4_ptr(
    r4_ptr: *const u8,
    n_rows: usize,
    k_cols: usize,
    dst: &mut [u8],
) {
    assert_eq!(n_rows % 4, 0);
    assert_eq!(k_cols % QK_K, 0);
    let nb = k_cols / QK_K;
    let row_bytes = nb * 98;
    assert_eq!(dst.len(), n_rows * row_bytes);
    let blks = r4_ptr as *const BlockIq3XxsR4;
    let dst_base = dst.as_mut_ptr();
    for rg in 0..(n_rows / 4) {
        let mut row_ptrs = [
            dst_base.add((rg * 4) * row_bytes),
            dst_base.add((rg * 4 + 1) * row_bytes),
            dst_base.add((rg * 4 + 2) * row_bytes),
            dst_base.add((rg * 4 + 3) * row_bytes),
        ];
        for b in 0..nb {
            let blk = &*blks.add(rg * nb + b);
            for r in 0..4 {
                let p = row_ptrs[r];
                let db = blk.d[r].to_le_bytes();
                *p = db[0];
                *p.add(1) = db[1];
                core::ptr::copy_nonoverlapping(blk.qs[r].as_ptr(), p.add(2), 64);
                let sg = &blk.signs[r];
                let sc = &blk.sc[r];
                for q in 0..4 {
                    let s0 = (sg[q * 8] & 0x7f) as u32;
                    let s1 = (sg[q * 8 + 1] & 0x7f) as u32;
                    let s2 = (sg[q * 8 + 2] & 0x7f) as u32;
                    let s3 = (sg[q * 8 + 3] & 0x7f) as u32;
                    let s4 = (sg[q * 8 + 4] & 0x7f) as u32;
                    let s5 = (sg[q * 8 + 5] & 0x7f) as u32;
                    let s6 = (sg[q * 8 + 6] & 0x7f) as u32;
                    let s7 = (sg[q * 8 + 7] & 0x7f) as u32;
                    let a0 = s0 | (s1 << 7) | (s2 << 14) | (s3 << 21) | (((sc[q] & 0x0f) as u32) << 28);
                    let a1 = s4 | (s5 << 7) | (s6 << 14) | (s7 << 21) | (((sc[q] >> 4) as u32) << 28);
                    core::ptr::copy_nonoverlapping(a0.to_le_bytes().as_ptr(), p.add(66 + q * 8), 4);
                    core::ptr::copy_nonoverlapping(a1.to_le_bytes().as_ptr(), p.add(70 + q * 8), 4);
                }
                row_ptrs[r] = p.add(98);
            }
        }
    }
}

unsafe fn unrepack_iq3_s_from_r4_ptr(
    r4_ptr: *const u8,
    n_rows: usize,
    k_cols: usize,
    dst: &mut [u8],
) {
    assert_eq!(n_rows % 4, 0);
    assert_eq!(k_cols % QK_K, 0);
    let nb = k_cols / QK_K;
    let row_bytes = nb * 110;
    assert_eq!(dst.len(), n_rows * row_bytes);
    let blks = r4_ptr as *const BlockIq3SR4;
    let dst_base = dst.as_mut_ptr();
    for rg in 0..(n_rows / 4) {
        let mut row_ptrs = [
            dst_base.add((rg * 4) * row_bytes),
            dst_base.add((rg * 4 + 1) * row_bytes),
            dst_base.add((rg * 4 + 2) * row_bytes),
            dst_base.add((rg * 4 + 3) * row_bytes),
        ];
        for b in 0..nb {
            let blk = &*blks.add(rg * nb + b);
            for r in 0..4 {
                let p = row_ptrs[r];
                let db = blk.d[r].to_le_bytes();
                *p = db[0];
                *p.add(1) = db[1];
                core::ptr::copy_nonoverlapping(blk.qs[r].as_ptr(), p.add(2), 64);
                core::ptr::copy_nonoverlapping(blk.qh[r].as_ptr(), p.add(66), 8);
                core::ptr::copy_nonoverlapping(blk.signs[r].as_ptr(), p.add(74), 32);
                core::ptr::copy_nonoverlapping(blk.sc[r].as_ptr(), p.add(106), 4);
                row_ptrs[r] = p.add(110);
            }
        }
    }
}

unsafe fn unrepack_iq4_xs_from_r4_ptr(
    r4_ptr: *const u8,
    n_rows: usize,
    k_cols: usize,
    dst: &mut [u8],
) {
    assert_eq!(n_rows % 4, 0);
    assert_eq!(k_cols % QK_K, 0);
    let nb = k_cols / QK_K;
    let row_bytes = nb * 136;
    assert_eq!(dst.len(), n_rows * row_bytes);
    let blks = r4_ptr as *const BlockIq4XsR4;
    let dst_base = dst.as_mut_ptr();
    for rg in 0..(n_rows / 4) {
        let mut row_ptrs = [
            dst_base.add((rg * 4) * row_bytes),
            dst_base.add((rg * 4 + 1) * row_bytes),
            dst_base.add((rg * 4 + 2) * row_bytes),
            dst_base.add((rg * 4 + 3) * row_bytes),
        ];
        for b in 0..nb {
            let blk = &*blks.add(rg * nb + b);
            for r in 0..4 {
                let p = row_ptrs[r];
                let db = blk.d[r].to_le_bytes();
                *p = db[0];
                *p.add(1) = db[1];
                let mut scales_h = 0u16;
                let mut scales_l = [0u8; 4];
                for ib in 0..8 {
                    let ls = ((blk.sc_i8[r][ib] as i32) + 32) as u16;
                    scales_l[ib / 2] |= ((ls & 0x0f) as u8) << (4 * (ib & 1));
                    scales_h |= ((ls >> 4) & 3) << (2 * ib);
                }
                let shb = scales_h.to_le_bytes();
                *p.add(2) = shb[0];
                *p.add(3) = shb[1];
                core::ptr::copy_nonoverlapping(scales_l.as_ptr(), p.add(4), 4);
                core::ptr::copy_nonoverlapping(blk.qs[r].as_ptr(), p.add(8), 128);
                row_ptrs[r] = p.add(136);
            }
        }
    }
}

unsafe fn unrepack_iq4_nl_from_r4_ptr(
    r4_ptr: *const u8,
    n_rows: usize,
    k_cols: usize,
    dst: &mut [u8],
) {
    assert_eq!(n_rows % 4, 0);
    assert_eq!(k_cols % (QK4_NL * 2), 0);
    let nb_pair = k_cols / (QK4_NL * 2);
    let row_bytes = nb_pair * 36;
    assert_eq!(dst.len(), n_rows * row_bytes);
    let blks = r4_ptr as *const BlockIq4NlR4;
    let dst_base = dst.as_mut_ptr();
    for rg in 0..(n_rows / 4) {
        let mut row_ptrs = [
            dst_base.add((rg * 4) * row_bytes),
            dst_base.add((rg * 4 + 1) * row_bytes),
            dst_base.add((rg * 4 + 2) * row_bytes),
            dst_base.add((rg * 4 + 3) * row_bytes),
        ];
        for bp in 0..nb_pair {
            let blk = &*blks.add(rg * nb_pair + bp);
            for r in 0..4 {
                let p = row_ptrs[r];
                let d0 = blk.d0[r].to_le_bytes();
                *p = d0[0];
                *p.add(1) = d0[1];
                core::ptr::copy_nonoverlapping(blk.qs0[r].as_ptr(), p.add(2), 16);
                let d1 = blk.d1[r].to_le_bytes();
                *p.add(18) = d1[0];
                *p.add(19) = d1[1];
                core::ptr::copy_nonoverlapping(blk.qs1[r].as_ptr(), p.add(20), 16);
                row_ptrs[r] = p.add(36);
            }
        }
    }
}

unsafe fn unrepack_q2_0_from_r4_ptr(
    r4_ptr: *const u8,
    n_rows: usize,
    k_cols: usize,
    dst: &mut [u8],
) {
    assert_eq!(n_rows % 4, 0);
    assert_eq!(k_cols % QK2_0, 0);
    let nb = k_cols / QK2_0;
    let row_bytes = nb * 18;
    assert_eq!(dst.len(), n_rows * row_bytes);
    let blks = r4_ptr as *const BlockQ20R4;
    let dst_base = dst.as_mut_ptr();
    for rg in 0..(n_rows / 4) {
        let mut row_ptrs = [
            dst_base.add((rg * 4) * row_bytes),
            dst_base.add((rg * 4 + 1) * row_bytes),
            dst_base.add((rg * 4 + 2) * row_bytes),
            dst_base.add((rg * 4 + 3) * row_bytes),
        ];
        for b in 0..nb {
            let blk = &*blks.add(rg * nb + b);
            for r in 0..4 {
                let p = row_ptrs[r];
                let db = blk.d[r].to_le_bytes();
                *p = db[0];
                *p.add(1) = db[1];
                core::ptr::copy_nonoverlapping(blk.qs[r].as_ptr(), p.add(2), 16);
                row_ptrs[r] = p.add(18);
            }
        }
    }
}

pub unsafe fn unrepack_matrix_from_r4_ptr(
    ty: GgmlType,
    r4_ptr: *const u8,
    n_rows: usize,
    k_cols: usize,
    dst: &mut [u8],
) {
    match ty {
        GgmlType::IQ1_M => unrepack_iq1_m_from_r4_ptr(r4_ptr, n_rows, k_cols, dst),
        GgmlType::IQ2_XXS => unrepack_iq2_xxs_from_r4_ptr(r4_ptr, n_rows, k_cols, dst),
        GgmlType::IQ2_XS => unrepack_iq2_xs_from_r4_ptr(r4_ptr, n_rows, k_cols, dst),
        GgmlType::IQ2_S => unrepack_iq2_s_from_r4_ptr(r4_ptr, n_rows, k_cols, dst),
        GgmlType::IQ3_XXS => unrepack_iq3_xxs_from_r4_ptr(r4_ptr, n_rows, k_cols, dst),
        GgmlType::IQ3_S => unrepack_iq3_s_from_r4_ptr(r4_ptr, n_rows, k_cols, dst),
        GgmlType::IQ4_XS => unrepack_iq4_xs_from_r4_ptr(r4_ptr, n_rows, k_cols, dst),
        GgmlType::IQ4_NL => unrepack_iq4_nl_from_r4_ptr(r4_ptr, n_rows, k_cols, dst),
        GgmlType::Q2_0 => unrepack_q2_0_from_r4_ptr(r4_ptr, n_rows, k_cols, dst),
        other => panic!("unrepack_matrix_from_r4 unsupported type {other:?}"),
    }
}

pub fn unrepack_matrix_from_r4(
    ty: GgmlType,
    r4: &[u8],
    n_rows: usize,
    k_cols: usize,
    dst: &mut [u8],
) {
    let expected = r4_matrix_bytes(ty, n_rows, k_cols)
        .expect("unrepack_matrix_from_r4 invalid shape or type");
    assert_eq!(r4.len(), expected);
    // SAFETY: r4.len() == expected covers all n_rows/4 * nb R4 blocks.
    unsafe { unrepack_matrix_from_r4_ptr(ty, r4.as_ptr(), n_rows, k_cols, dst) };
}

pub fn matmul_iq1_m_r4_scalar(
    r4: *const BlockIq1MR4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8K,
    m: usize,
    out: *mut f32,
    out_stride: usize,
) {
    assert_eq!(r0 % 4, 0);
    assert_eq!(r1 % 4, 0);
    for rg in (r0 / 4)..(r1 / 4) {
        let mut acc = [[0.0f32; 4]; 32];
        for b in 0..nb {
            // SAFETY: rg*nb + b lies inside repacked R4 matrix.
            let blk = unsafe { &*r4.add(rg * nb + b) };
            for r in 0..4 {
                let sc = blk.sc[r];
                let scale_u16 = (sc[0] >> 12)
                    | ((sc[1] >> 8) & 0x00f0)
                    | ((sc[2] >> 4) & 0x0f00)
                    | (sc[3] & 0xf000);
                let d_w = f16_to_f32(scale_u16);
                for t in 0..m {
                    // SAFETY: t*nb + b lies inside packed activation array of length m*nb.
                    let yb = unsafe { &*y_packed.add(t * nb + b) };
                    let mut sumi1 = 0i32;
                    let mut sumi2 = 0i32;
                    let mut q8_off = 0usize;
                    for ib in 0..8 {
                        let qs = &blk.qs[r][ib * 4..ib * 4 + 4];
                        let qh = &blk.qh[r][ib * 2..ib * 2 + 2];
                        let delta = [
                            if (qh[0] & 0x08) != 0 { -1i32 } else { 1i32 },
                            if (qh[0] & 0x80) != 0 { -1i32 } else { 1i32 },
                            if (qh[1] & 0x08) != 0 { -1i32 } else { 1i32 },
                            if (qh[1] & 0x80) != 0 { -1i32 } else { 1i32 },
                        ];
                        let mut s1 = [0i32; 2];
                        let mut s2 = [0i32; 2];
                        for l in 0..4 {
                            let idx = (qs[l] as usize) | (((qh[l / 2] as usize) << (8 - 4 * (l % 2))) & 0x700);
                            let grid = IQ1S_GRID[idx].to_le_bytes();
                            let mut ls1 = 0i32;
                            let mut ls2 = 0i32;
                            for j in 0..8 {
                                let qv = yb.qs[q8_off + j] as i32;
                                ls1 += qv * (grid[j] as i8 as i32);
                                ls2 += qv;
                            }
                            q8_off += 8;
                            s1[l / 2] += ls1;
                            s2[l / 2] += ls2 * delta[l];
                        }
                        let sb = 6 * (ib % 2);
                        let l0 = (2 * ((sc[ib / 2] >> sb) & 7) + 1) as i32;
                        let l1 = (2 * ((sc[ib / 2] >> (sb + 3)) & 7) + 1) as i32;
                        sumi1 += s1[0] * l0 + s1[1] * l1;
                        sumi2 += s2[0] * l0 + s2[1] * l1;
                    }
                    acc[t][r] += d_w * yb.d * ((sumi1 as f32) + IQ1M_DELTA * (sumi2 as f32));
                }
            }
        }
        let row_base = rg * 4 - r0;
        for t in 0..m {
            for r in 0..4 {
                // SAFETY: caller provides out with stride >= r1 - r0 for m tokens.
                unsafe {
                    *out.add(t * out_stride + row_base + r) = acc[t][r];
                }
            }
        }
    }
}

pub fn matmul_iq2_xxs_r4_scalar(
    r4: *const BlockIq2XxsR4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8K,
    m: usize,
    out: *mut f32,
    out_stride: usize,
) {
    assert_eq!(r0 % 4, 0);
    assert_eq!(r1 % 4, 0);
    for rg in (r0 / 4)..(r1 / 4) {
        let mut acc = [[0.0f32; 4]; 32];
        for b in 0..nb {
            // SAFETY: rg*nb + b lies inside repacked R4 matrix.
            let blk = unsafe { &*r4.add(rg * nb + b) };
            for r in 0..4 {
                let d_w = f16_to_f32(blk.d[r]) * 0.125f32;
                for t in 0..m {
                    // SAFETY: t*nb + b lies inside packed activation array of length m*nb.
                    let yb = unsafe { &*y_packed.add(t * nb + b) };
                    let mut bsum = 0i32;
                    let mut q8_off = 0usize;
                    for ib32 in 0..8 {
                        let off = ib32 * 8;
                        let a0 = u32::from_le_bytes(blk.qs[r][off..off + 4].try_into().unwrap());
                        let a1 = u32::from_le_bytes(blk.qs[r][off + 4..off + 8].try_into().unwrap());
                        let aux8 = a0.to_le_bytes();
                        let ls = (2 * (a1 >> 28) + 1) as i32;
                        let mut sumi = 0i32;
                        for l in 0..4 {
                            let grid = IQ2XXS_GRID[aux8[l] as usize].to_le_bytes();
                            let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                            for j in 0..8 {
                                let g = grid[j] as i32;
                                let q = yb.qs[q8_off + j] as i32;
                                sumi += if (signs & KMASK_IQ2XS[j]) != 0 { -g * q } else { g * q };
                            }
                            q8_off += 8;
                        }
                        bsum += sumi * ls;
                    }
                    acc[t][r] += d_w * yb.d * (bsum as f32);
                }
            }
        }
        let row_base = rg * 4 - r0;
        for t in 0..m {
            for r in 0..4 {
                // SAFETY: caller provides out with stride >= r1 - r0 for m tokens.
                unsafe {
                    *out.add(t * out_stride + row_base + r) = acc[t][r];
                }
            }
        }
    }
}

pub fn matmul_iq2_xs_r4_scalar(
    r4: *const BlockIq2XsR4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8K,
    m: usize,
    out: *mut f32,
    out_stride: usize,
) {
    assert_eq!(r0 % 4, 0);
    assert_eq!(r1 % 4, 0);
    for rg in (r0 / 4)..(r1 / 4) {
        let mut acc = [[0.0f32; 4]; 32];
        for b in 0..nb {
            // SAFETY: rg*nb + b lies inside repacked R4 matrix.
            let blk = unsafe { &*r4.add(rg * nb + b) };
            for r in 0..4 {
                let d_w = f16_to_f32(blk.d[r]) * 0.125f32;
                for t in 0..m {
                    // SAFETY: t*nb + b lies inside packed activation array of length m*nb.
                    let yb = unsafe { &*y_packed.add(t * nb + b) };
                    let mut bsum = 0i32;
                    let mut q8_off = 0usize;
                    for ib32 in 0..8 {
                        let ls1 = (2 * (blk.sc[r][ib32] & 0x0f) + 1) as i32;
                        let ls2 = (2 * (blk.sc[r][ib32] >> 4) + 1) as i32;
                        let mut s1 = 0i32;
                        let mut s2 = 0i32;
                        for l in 0..4 {
                            let qoff = (4 * ib32 + l) * 2;
                            let q = u16::from_le_bytes([blk.qs[r][qoff], blk.qs[r][qoff + 1]]);
                            let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                            let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                            let mut sl = 0i32;
                            for j in 0..8 {
                                let g = grid[j] as i32;
                                let v = yb.qs[q8_off + j] as i32;
                                sl += if (signs & KMASK_IQ2XS[j]) != 0 { -g * v } else { g * v };
                            }
                            if l < 2 {
                                s1 += sl;
                            } else {
                                s2 += sl;
                            }
                            q8_off += 8;
                        }
                        bsum += s1 * ls1 + s2 * ls2;
                    }
                    acc[t][r] += d_w * yb.d * (bsum as f32);
                }
            }
        }
        let row_base = rg * 4 - r0;
        for t in 0..m {
            for r in 0..4 {
                // SAFETY: caller provides out with stride >= r1 - r0 for m tokens.
                unsafe {
                    *out.add(t * out_stride + row_base + r) = acc[t][r];
                }
            }
        }
    }
}

pub fn matmul_iq2_s_r4_scalar(
    r4: *const BlockIq2SR4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8K,
    m: usize,
    out: *mut f32,
    out_stride: usize,
) {
    assert_eq!(r0 % 4, 0);
    assert_eq!(r1 % 4, 0);
    for rg in (r0 / 4)..(r1 / 4) {
        let mut acc = [[0.0f32; 4]; 32];
        for b in 0..nb {
            // SAFETY: rg*nb + b lies inside repacked R4 matrix.
            let blk = unsafe { &*r4.add(rg * nb + b) };
            for r in 0..4 {
                let d_w = f16_to_f32(blk.d[r]) * 0.125f32;
                for t in 0..m {
                    // SAFETY: t*nb + b lies inside packed activation array of length m*nb.
                    let yb = unsafe { &*y_packed.add(t * nb + b) };
                    let mut bsum = 0i32;
                    let mut q8_off = 0usize;
                    for ib32 in 0..8 {
                        let ls1 = (2 * (blk.sc[r][ib32] & 0x0f) + 1) as i32;
                        let ls2 = (2 * (blk.sc[r][ib32] >> 4) + 1) as i32;
                        let qh_b = blk.qh[r][ib32] as usize;
                        let mut s1 = 0i32;
                        let mut s2 = 0i32;
                        for l in 0..4 {
                            let idx = (blk.qs[r][4 * ib32 + l] as usize) | ((qh_b << (8 - 2 * l)) & 0x300);
                            let grid = IQ2S_GRID[idx].to_le_bytes();
                            let sbyte = blk.signs[r][4 * ib32 + l];
                            let mut sl = 0i32;
                            for j in 0..8 {
                                let g = grid[j] as i32;
                                let v = yb.qs[q8_off + j] as i32;
                                sl += if (sbyte & KMASK_IQ2XS[j]) != 0 { -g * v } else { g * v };
                            }
                            if l < 2 {
                                s1 += sl;
                            } else {
                                s2 += sl;
                            }
                            q8_off += 8;
                        }
                        bsum += s1 * ls1 + s2 * ls2;
                    }
                    acc[t][r] += d_w * yb.d * (bsum as f32);
                }
            }
        }
        let row_base = rg * 4 - r0;
        for t in 0..m {
            for r in 0..4 {
                // SAFETY: caller provides out with stride >= r1 - r0 for m tokens.
                unsafe {
                    *out.add(t * out_stride + row_base + r) = acc[t][r];
                }
            }
        }
    }
}

pub fn matmul_iq3_xxs_r4_scalar(
    r4: *const BlockIq3XxsR4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8K,
    m: usize,
    out: *mut f32,
    out_stride: usize,
) {
    assert_eq!(r0 % 4, 0);
    assert_eq!(r1 % 4, 0);
    for rg in (r0 / 4)..(r1 / 4) {
        let mut acc = [[0.0f32; 4]; 32];
        for b in 0..nb {
            // SAFETY: rg*nb + b lies inside repacked R4 matrix.
            let blk = unsafe { &*r4.add(rg * nb + b) };
            for r in 0..4 {
                let d_w = f16_to_f32(blk.d[r]) * 0.25f32;
                for t in 0..m {
                    // SAFETY: t*nb + b lies inside packed activation array of length m*nb.
                    let yb = unsafe { &*y_packed.add(t * nb + b) };
                    let mut bsum = 0i32;
                    let mut q8_off = 0usize;
                    for ib32 in 0..8 {
                        let s_nib = if (ib32 & 1) == 0 {
                            blk.sc[r][ib32 / 2] & 0x0f
                        } else {
                            blk.sc[r][ib32 / 2] >> 4
                        };
                        let ls = (2 * (s_nib as i32) + 1) as i32;
                        let mut sumi = 0i32;
                        for l in 0..4 {
                            let sbyte = blk.signs[r][4 * ib32 + l];
                            let g1 = IQ3XXS_GRID[blk.qs[r][8 * ib32 + 2 * l] as usize].to_le_bytes();
                            let g2 = IQ3XXS_GRID[blk.qs[r][8 * ib32 + 2 * l + 1] as usize].to_le_bytes();
                            for j in 0..4 {
                                let v1 = g1[j] as i32;
                                let q1 = yb.qs[q8_off + j] as i32;
                                sumi += if (sbyte & KMASK_IQ2XS[j]) != 0 { -v1 * q1 } else { v1 * q1 };
                                let v2 = g2[j] as i32;
                                let q2 = yb.qs[q8_off + j + 4] as i32;
                                sumi += if (sbyte & KMASK_IQ2XS[j + 4]) != 0 { -v2 * q2 } else { v2 * q2 };
                            }
                            q8_off += 8;
                        }
                        bsum += sumi * ls;
                    }
                    acc[t][r] += d_w * yb.d * (bsum as f32);
                }
            }
        }
        let row_base = rg * 4 - r0;
        for t in 0..m {
            for r in 0..4 {
                // SAFETY: caller provides out with stride >= r1 - r0 for m tokens.
                unsafe {
                    *out.add(t * out_stride + row_base + r) = acc[t][r];
                }
            }
        }
    }
}

pub fn matmul_iq3_s_r4_scalar(
    r4: *const BlockIq3SR4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8K,
    m: usize,
    out: *mut f32,
    out_stride: usize,
) {
    assert_eq!(r0 % 4, 0);
    assert_eq!(r1 % 4, 0);
    for rg in (r0 / 4)..(r1 / 4) {
        let mut acc = [[0.0f32; 4]; 32];
        for b in 0..nb {
            // SAFETY: rg*nb + b lies inside repacked R4 matrix.
            let blk = unsafe { &*r4.add(rg * nb + b) };
            for r in 0..4 {
                let d_w = f16_to_f32(blk.d[r]);
                for t in 0..m {
                    // SAFETY: t*nb + b lies inside packed activation array of length m*nb.
                    let yb = unsafe { &*y_packed.add(t * nb + b) };
                    let mut bsum = 0i32;
                    let mut q8_off = 0usize;
                    for ib32 in 0..8 {
                        let s_nib = if (ib32 & 1) == 0 {
                            blk.sc[r][ib32 / 2] & 0x0f
                        } else {
                            blk.sc[r][ib32 / 2] >> 4
                        };
                        let ls = 1 + 2 * (s_nib as i32);
                        let qh_b = blk.qh[r][ib32] as usize;
                        let mut sumi = 0i32;
                        for l in 0..4 {
                            let idx1 = (blk.qs[r][8 * ib32 + 2 * l] as usize) | ((qh_b << (8 - 2 * l)) & 256);
                            let idx2 = (blk.qs[r][8 * ib32 + 2 * l + 1] as usize) | ((qh_b << (7 - 2 * l)) & 256);
                            let g1 = IQ3S_GRID[idx1].to_le_bytes();
                            let g2 = IQ3S_GRID[idx2].to_le_bytes();
                            let sbyte = blk.signs[r][4 * ib32 + l];
                            for j in 0..4 {
                                let v1 = g1[j] as i32;
                                let q1 = yb.qs[q8_off + j] as i32;
                                sumi += if (sbyte & KMASK_IQ2XS[j]) != 0 { -v1 * q1 } else { v1 * q1 };
                                let v2 = g2[j] as i32;
                                let q2 = yb.qs[q8_off + j + 4] as i32;
                                sumi += if (sbyte & KMASK_IQ2XS[j + 4]) != 0 { -v2 * q2 } else { v2 * q2 };
                            }
                            q8_off += 8;
                        }
                        bsum += sumi * ls;
                    }
                    acc[t][r] += d_w * yb.d * (bsum as f32);
                }
            }
        }
        let row_base = rg * 4 - r0;
        for t in 0..m {
            for r in 0..4 {
                // SAFETY: caller provides out with stride >= r1 - r0 for m tokens.
                unsafe {
                    *out.add(t * out_stride + row_base + r) = acc[t][r];
                }
            }
        }
    }
}

pub fn matmul_iq4_xs_r4_scalar(
    r4: *const BlockIq4XsR4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8K,
    m: usize,
    out: *mut f32,
    out_stride: usize,
) {
    assert_eq!(r0 % 4, 0);
    assert_eq!(r1 % 4, 0);
    for rg in (r0 / 4)..(r1 / 4) {
        let mut acc = [[0.0f32; 4]; 32];
        for b in 0..nb {
            // SAFETY: rg*nb + b lies inside repacked R4 matrix.
            let blk = unsafe { &*r4.add(rg * nb + b) };
            for r in 0..4 {
                let d_w = f16_to_f32(blk.d[r]);
                for t in 0..m {
                    // SAFETY: t*nb + b lies inside packed activation array of length m*nb.
                    let yb = unsafe { &*y_packed.add(t * nb + b) };
                    let mut bsum = 0i32;
                    for ib in 0..8 {
                        let dl = blk.sc_i8[r][ib] as i32;
                        let q = &blk.qs[r][ib * 16..(ib + 1) * 16];
                        let y_base = ib * 32;
                        let mut sumi = 0i32;
                        for j in 0..16 {
                            sumi += (KVALUES_IQ4NL[(q[j] & 0x0f) as usize] as i32) * (yb.qs[y_base + j] as i32);
                            sumi += (KVALUES_IQ4NL[(q[j] >> 4) as usize] as i32) * (yb.qs[y_base + 16 + j] as i32);
                        }
                        bsum += sumi * dl;
                    }
                    acc[t][r] += d_w * yb.d * (bsum as f32);
                }
            }
        }
        let row_base = rg * 4 - r0;
        for t in 0..m {
            for r in 0..4 {
                // SAFETY: caller provides out with stride >= r1 - r0 for m tokens.
                unsafe {
                    *out.add(t * out_stride + row_base + r) = acc[t][r];
                }
            }
        }
    }
}

pub fn matmul_iq4_nl_r4_scalar(
    r4: *const BlockIq4NlR4,
    nb_pair: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8_1,
    m: usize,
    out: *mut f32,
    out_stride: usize,
) {
    assert_eq!(r0 % 4, 0);
    assert_eq!(r1 % 4, 0);
    let nb_q8 = nb_pair * 2;
    for rg in (r0 / 4)..(r1 / 4) {
        let mut acc = [[0.0f32; 4]; 32];
        for bp in 0..nb_pair {
            // SAFETY: rg*nb_pair + bp lies inside repacked R4 matrix.
            let blk = unsafe { &*r4.add(rg * nb_pair + bp) };
            for r in 0..4 {
                let d0 = f16_to_f32(blk.d0[r]);
                let d1 = f16_to_f32(blk.d1[r]);
                for t in 0..m {
                    // SAFETY: t*nb_q8 + bp*2 + {0,1} lies inside packed Q8_1 activations.
                    let y0 = unsafe { &*y_packed.add(t * nb_q8 + bp * 2) };
                    // SAFETY: t*nb_q8 + bp*2 + 1 lies inside packed Q8_1 activations.
                    let y1 = unsafe { &*y_packed.add(t * nb_q8 + bp * 2 + 1) };
                    let mut s0 = 0i32;
                    let mut s1 = 0i32;
                    for j in 0..16 {
                        s0 += (KVALUES_IQ4NL[(blk.qs0[r][j] & 0x0f) as usize] as i32) * (y0.qs[j] as i32);
                        s0 += (KVALUES_IQ4NL[(blk.qs0[r][j] >> 4) as usize] as i32) * (y0.qs[16 + j] as i32);
                        s1 += (KVALUES_IQ4NL[(blk.qs1[r][j] & 0x0f) as usize] as i32) * (y1.qs[j] as i32);
                        s1 += (KVALUES_IQ4NL[(blk.qs1[r][j] >> 4) as usize] as i32) * (y1.qs[16 + j] as i32);
                    }
                    acc[t][r] += (d0 * y0.d) * (s0 as f32) + (d1 * y1.d) * (s1 as f32);
                }
            }
        }
        let row_base = rg * 4 - r0;
        for t in 0..m {
            for r in 0..4 {
                // SAFETY: caller provides out with stride >= r1 - r0 for m tokens.
                unsafe {
                    *out.add(t * out_stride + row_base + r) = acc[t][r];
                }
            }
        }
    }
}

pub fn matmul_q2_0_r4_scalar(
    r4: *const BlockQ20R4,
    nb: usize,
    r0: usize,
    r1: usize,
    y_packed: *const BlockQ8_1,
    m: usize,
    out: *mut f32,
    out_stride: usize,
) {
    assert_eq!(r0 % 4, 0);
    assert_eq!(r1 % 4, 0);
    let nb_q8 = nb * 2;
    for rg in (r0 / 4)..(r1 / 4) {
        let mut acc = [[0.0f32; 4]; 32];
        for b in 0..nb {
            // SAFETY: rg*nb + b lies inside repacked R4 matrix.
            let blk = unsafe { &*r4.add(rg * nb + b) };
            for r in 0..4 {
                let d_w = f16_to_f32(blk.d[r]);
                for t in 0..m {
                    // SAFETY: t*nb_q8 + b*2 + {0,1} lies inside packed Q8_1 activations.
                    let y0 = unsafe { &*y_packed.add(t * nb_q8 + b * 2) };
                    // SAFETY: t*nb_q8 + b*2 + 1 lies inside packed Q8_1 activations.
                    let y1 = unsafe { &*y_packed.add(t * nb_q8 + b * 2 + 1) };
                    let mut s0 = 0i32;
                    let mut s1 = 0i32;
                    for j in 0..8 {
                        let b0 = blk.qs[r][j];
                        s0 += (((b0 & 3) as i32) - 1) * (y0.qs[j * 4] as i32);
                        s0 += ((((b0 >> 2) & 3) as i32) - 1) * (y0.qs[j * 4 + 1] as i32);
                        s0 += ((((b0 >> 4) & 3) as i32) - 1) * (y0.qs[j * 4 + 2] as i32);
                        s0 += ((((b0 >> 6) & 3) as i32) - 1) * (y0.qs[j * 4 + 3] as i32);
                        let b1 = blk.qs[r][8 + j];
                        s1 += (((b1 & 3) as i32) - 1) * (y1.qs[j * 4] as i32);
                        s1 += ((((b1 >> 2) & 3) as i32) - 1) * (y1.qs[j * 4 + 1] as i32);
                        s1 += ((((b1 >> 4) & 3) as i32) - 1) * (y1.qs[j * 4 + 2] as i32);
                        s1 += ((((b1 >> 6) & 3) as i32) - 1) * (y1.qs[j * 4 + 3] as i32);
                    }
                    acc[t][r] += d_w * (y0.d * (s0 as f32) + y1.d * (s1 as f32));
                }
            }
        }
        let row_base = rg * 4 - r0;
        for t in 0..m {
            for r in 0..4 {
                // SAFETY: caller provides out with stride >= r1 - r0 for m tokens.
                unsafe {
                    *out.add(t * out_stride + row_base + r) = acc[t][r];
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
pub struct RawLayerDesc {
    pub gate_ptr: *const u8,
    pub gate_ty: GgmlType,
    pub gate_mat_bytes: usize,
    pub up_ptr: *const u8,
    pub up_ty: GgmlType,
    pub up_mat_bytes: usize,
    pub down_ptr: *const u8,
    pub down_ty: GgmlType,
    pub down_mat_bytes: usize,
}

// SAFETY: RawLayerDesc holds read-only weight pointers backed by immutable GGUF mmaps or owned buffers.
unsafe impl Send for RawLayerDesc {}
// SAFETY: RawLayerDesc pointers are immutable and safe to share across repack worker threads.
unsafe impl Sync for RawLayerDesc {}

#[derive(Clone, Copy, Debug)]
pub struct R4ExpertPtrs {
    pub gate: *const u8,
    pub up: *const u8,
    pub down: *const u8,
}

// SAFETY: R4ExpertPtrs point into immutable arena regions owned by R4ExpertStore.
unsafe impl Send for R4ExpertPtrs {}
// SAFETY: R4ExpertPtrs are strictly read-only after repacking completes.
unsafe impl Sync for R4ExpertPtrs {}

#[derive(Clone, Copy, Debug)]
pub struct R4ExpertSpan {
    pub base: *const u8,
    pub total_bytes: usize,
    pub gate: *const u8,
    pub gate_bytes: usize,
    pub up: *const u8,
    pub up_bytes: usize,
    pub up_off: usize,
    pub down: *const u8,
    pub down_bytes: usize,
    pub down_off: usize,
    pub gate_ty: GgmlType,
    pub up_ty: GgmlType,
    pub down_ty: GgmlType,
    pub pinned: bool,
}

// SAFETY: R4ExpertSpan holds read-only pointers into the immutable arena owned by R4ExpertStore.
unsafe impl Send for R4ExpertSpan {}
// SAFETY: R4ExpertSpan pointers are strictly read-only after repacking completes.
unsafe impl Sync for R4ExpertSpan {}

#[derive(Clone, Copy, Debug)]
struct R4LayerSpanMeta {
    gate_ty: GgmlType,
    up_ty: GgmlType,
    down_ty: GgmlType,
    gate_bytes: usize,
    up_bytes: usize,
    down_bytes: usize,
    up_off: usize,
    down_off: usize,
    total_bytes: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct R4StoreStats {
    pub repacked_experts: usize,
    pub arena_bytes: usize,
    pub budget_bytes: usize,
    pub numa_node0_bound: bool,
    pub cuda_host_registered: bool,
}

struct ArenaBacking {
    cuda_regs: Mutex<Vec<CudaHostRegistration>>,
    cuda_registered: AtomicBool,
    base_ptr: *mut u8,
    map_size: usize,
    ptr: *mut u8,
    len: usize,
    is_mmap: bool,
    numa_bound: bool,
}

// SAFETY: ArenaBacking owns an exclusive heap or anonymous mmap region freed on Drop.
unsafe impl Send for ArenaBacking {}
// SAFETY: ArenaBacking is only read concurrently once initialization/repacking completes.
unsafe impl Sync for ArenaBacking {}

#[cfg(target_os = "linux")]
mod linux_mem {
    use super::*;
    use core::ffi::c_void;

    pub const HP: usize = 2usize << 20;
    const PROT_NONE: i32 = 0;
    const PROT_RW: i32 = 1 | 2;
    const MAP_PRIVATE_ANON: i32 = 0x02 | 0x20;
    const MADV_DONTNEED: i32 = 4;
    const MADV_HUGEPAGE: i32 = 14;
    const MADV_COLLAPSE: i32 = 25;
    const MREMAP_MAYMOVE: i32 = 1;
    const MREMAP_FIXED: i32 = 2;
    const MPOL_PREFERRED: i32 = 1;
    const MPOL_BIND: i32 = 2;
    #[cfg(target_arch = "x86_64")]
    const SYS_MBIND: isize = 237;
    #[cfg(target_arch = "aarch64")]
    const SYS_MBIND: isize = 235;

    extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            off: isize,
        ) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
        fn mremap(
            old_addr: *mut c_void,
            old_size: usize,
            new_size: usize,
            flags: i32,
            ...
        ) -> *mut c_void;
        fn syscall(num: isize, ...) -> isize;
    }

    fn is_map_failed(p: *mut c_void) -> bool {
        p.is_null() || p == (!0usize as *mut c_void)
    }

    fn pin_cpu(cpu: usize) {
        // SAFETY: pin_to_core sets affinity for the calling thread only.
        unsafe { crate::cpu_iq::pin_to_core(cpu) };
    }

    fn detect_physical_cpus() -> Vec<usize> {
        let mut seen_core: BTreeSet<usize> = BTreeSet::new();
        if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") {
            for ent in entries.flatten() {
                let name = ent.file_name();
                let Some(s) = name.to_str() else {
                    continue;
                };
                if !s.starts_with("cpu") || !s[3..].bytes().all(|b| b.is_ascii_digit()) {
                    continue;
                }
                let p = ent.path().join("topology/thread_siblings_list");
                let Ok(txt) = std::fs::read_to_string(p) else {
                    continue;
                };
                let first_tok = txt.trim().split([',', '-']).next().unwrap_or("");
                if let Ok(cid) = first_tok.parse::<usize>() {
                    seen_core.insert(cid);
                }
            }
        }
        if !seen_core.is_empty() {
            return seen_core.into_iter().collect();
        }
        let n = crate::cpu_iq::online_cpu_count().min(12);
        (0..n).collect()
    }

    fn linux_mem_available_bytes() -> Option<usize> {
        let s = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                let kb = rest.split_whitespace().next()?.parse::<usize>().ok()?;
                return Some(kb.saturating_mul(1024));
            }
        }
        None
    }

    fn node_mem_total_bytes(node: usize) -> usize {
        let path = format!("/sys/devices/system/node/node{node}/meminfo");
        let Ok(s) = std::fs::read_to_string(path) else {
            return 0;
        };
        for line in s.lines() {
            if let Some((_, rest)) = line.split_once("MemTotal:") {
                if let Some(kb) = rest.split_whitespace().next().and_then(|v| v.parse::<usize>().ok()) {
                    return kb.saturating_mul(1024);
                }
            }
        }
        0
    }

    fn alloc_huge_mmap(size: usize) -> Option<ArenaBacking> {
        let need_2m = align_up(size.max(HP), HP);
        let map_size = need_2m.checked_add(HP)?;
        // SAFETY: Anonymous private RW mmap with fd=-1, off=0 is valid on Linux.
        let p = unsafe { mmap(core::ptr::null_mut(), map_size, PROT_RW, MAP_PRIVATE_ANON, -1, 0) };
        if is_map_failed(p) {
            return None;
        }
        let aligned = align_up(p as usize, HP) as *mut u8;
        // SAFETY: aligned..aligned+need_2m lies inside the live mmap p..p+map_size.
        unsafe {
            let _ = madvise(aligned as *mut c_void, need_2m, MADV_HUGEPAGE);
        }
        Some(ArenaBacking {
            cuda_regs: Mutex::new(Vec::new()),
            cuda_registered: AtomicBool::new(false),
            base_ptr: p as *mut u8,
            map_size,
            ptr: aligned,
            len: need_2m,
            is_mmap: true,
            numa_bound: false,
        })
    }

    fn bench_2m_pages_gbps(pages: &[usize], cpus: &[usize]) -> f64 {
        if pages.is_empty() || cpus.is_empty() {
            return 0.0;
        }
        let n_thr = cpus.len().clamp(1, 12);
        let total_bytes = pages.len() * HP;
        let mut best_gbps = 0.0f64;
        for pass in 0..2 {
            let bar = Barrier::new(n_thr);
            let mut ns_elapsed = 0u128;
            thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_thr);
                for tid in 0..n_thr {
                    let cpu = cpus[tid % cpus.len()];
                    let bar_r = &bar;
                    handles.push(s.spawn(move || -> u128 {
                        pin_cpu(cpu);
                        bar_r.wait();
                        let t0 = Instant::now();
                        let mut acc = 0u64;
                        let n_u64 = HP / 8;
                        let per_thr = (n_u64 / n_thr) & !7usize;
                        let start_idx = tid * per_thr;
                        let end_idx = if tid + 1 == n_thr {
                            n_u64 & !7usize
                        } else {
                            start_idx + per_thr
                        };
                        let count = end_idx.saturating_sub(start_idx);
                        for &pg in pages {
                            if count == 0 {
                                continue;
                            }
                            // SAFETY: pg is a 2 MiB-aligned readable mapping and start_idx+count <= HP/8.
                            let ptr = unsafe { (pg as *const u64).add(start_idx) };
                            let mut k = 0usize;
                            let (mut s0, mut s1, mut s2, mut s3) = (0u64, 0u64, 0u64, 0u64);
                            while k + 8 <= count {
                                // SAFETY: k + 8 <= count stays strictly within the 2 MiB page.
                                unsafe {
                                    s0 = s0.wrapping_add(*ptr.add(k));
                                    s1 = s1.wrapping_add(*ptr.add(k + 1));
                                    s2 = s2.wrapping_add(*ptr.add(k + 2));
                                    s3 = s3.wrapping_add(*ptr.add(k + 3));
                                    s0 = s0.wrapping_add(*ptr.add(k + 4));
                                    s1 = s1.wrapping_add(*ptr.add(k + 5));
                                    s2 = s2.wrapping_add(*ptr.add(k + 6));
                                    s3 = s3.wrapping_add(*ptr.add(k + 7));
                                }
                                k += 8;
                            }
                            acc = acc.wrapping_add(s0 ^ s1 ^ s2 ^ s3);
                        }
                        core::hint::black_box(acc);
                        bar_r.wait();
                        t0.elapsed().as_nanos()
                    }));
                }
                for h in handles {
                    let t = h.join().unwrap_or(0);
                    if t > ns_elapsed {
                        ns_elapsed = t;
                    }
                }
            });
            if pass > 0 && ns_elapsed > 0 {
                let gbps = (total_bytes as f64) / (ns_elapsed as f64);
                if gbps > best_gbps {
                    best_gbps = gbps;
                }
            }
        }
        best_gbps
    }

    fn alloc_zone_a_numa0(size: usize, policy: NumaNode0Policy) -> Option<ArenaBacking> {
        if policy == NumaNode0Policy::Off || size < (64usize << 20) || node_mem_total_bytes(1) == 0 {
            return None;
        }
        let mut backing = alloc_huge_mmap(size)?;
        let mode = match policy {
            NumaNode0Policy::Preferred => MPOL_PREFERRED,
            _ => MPOL_BIND,
        };
        let nodemask: usize = 1usize;
        // SAFETY: backing.ptr..backing.ptr+backing.len is a live 2 MiB-aligned anonymous mapping.
        let mut rc = unsafe {
            syscall(
                SYS_MBIND,
                backing.ptr as *mut c_void,
                backing.len,
                mode,
                &nodemask as *const usize,
                64usize,
                0u32,
            )
        };
        if rc != 0 && mode == MPOL_BIND {
            // SAFETY: fallback to MPOL_PREFERRED on the same live anonymous mapping.
            rc = unsafe {
                syscall(
                    SYS_MBIND,
                    backing.ptr as *mut c_void,
                    backing.len,
                    MPOL_PREFERRED,
                    &nodemask as *const usize,
                    64usize,
                    0u32,
                )
            };
        }
        if rc != 0 {
            return None;
        }
        backing.numa_bound = true;
        Some(backing)
    }

    fn alloc_fast_mremap_arena(size: usize) -> Option<ArenaBacking> {
        let need_2m = align_up(size.max(HP), HP);
        if need_2m < (8usize << 30) {
            return alloc_huge_mmap(size);
        }
        let avail_2m = linux_mem_available_bytes()
            .map(|b| b.saturating_sub(10usize << 30) & !(HP - 1))
            .unwrap_or(136usize << 30);
        let cap_probe = avail_2m.min(136usize << 30).min(need_2m.saturating_add(64usize << 30));
        if cap_probe <= need_2m.saturating_add(4usize << 30) {
            return alloc_huge_mmap(size);
        }
        let Ok(pm) = File::open("/proc/self/pagemap") else {
            return alloc_huge_mmap(size);
        };
        let probe_slab = alloc_huge_mmap(cap_probe)?;
        let sp = probe_slab.ptr;
        let n_pg = cap_probe / HP;
        let cpus = detect_physical_cpus();
        let fault_thr = cpus.len().clamp(1, 8).min(n_pg.max(1));
        let sp_addr = sp as usize;
        thread::scope(|s| {
            let per = (n_pg + fault_thr - 1) / fault_thr;
            for tid in 0..fault_thr {
                let p0 = tid * per;
                let p1 = (p0 + per).min(n_pg);
                if p0 >= p1 {
                    continue;
                }
                let cpu = cpus[tid % cpus.len()];
                s.spawn(move || {
                    pin_cpu(cpu);
                    for pg in p0..p1 {
                        // SAFETY: sp_addr + pg*HP lies within probe_slab.ptr..+cap_probe.
                        unsafe {
                            core::ptr::write_volatile((sp_addr + pg * HP) as *mut u8, 1u8);
                        }
                    }
                });
            }
        });

        let mut band_of_pg = vec![usize::MAX; n_pg];
        let mut band_samples: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut buf = [0u8; 8];
        let mut nonzero_pfns = 0usize;
        for (i, band_slot) in band_of_pg.iter_mut().enumerate() {
            let va = sp_addr + i * HP;
            let pm_off = ((va / 4096) as u64) * 8;
            if pm.read_exact_at(&mut buf, pm_off).is_ok() {
                let entry = u64::from_le_bytes(buf);
                let present = (entry & (1u64 << 63)) != 0;
                let pfn = entry & ((1u64 << 55) - 1);
                if present && pfn != 0 {
                    nonzero_pfns += 1;
                    let pa = pfn * 4096;
                    let band = (pa >> 34) as usize;
                    *band_slot = band;
                    let svec = band_samples.entry(band).or_default();
                    if svec.len() < 128 {
                        svec.push(va);
                    }
                }
            }
        }
        drop(pm);

        if nonzero_pfns * 2 < n_pg || band_samples.is_empty() {
            drop(probe_slab);
            return alloc_huge_mmap(size);
        }

        let mut band_bw: BTreeMap<usize, f64> = BTreeMap::new();
        for (b, sample_pages) in &band_samples {
            let gbps = bench_2m_pages_gbps(sample_pages, &cpus);
            band_bw.insert(*b, gbps);
        }
        let max_bw = band_bw.values().copied().fold(0.0f64, f64::max);
        let thresh = max_bw * 0.70;
        let is_fast: Vec<bool> = band_of_pg
            .iter()
            .map(|b| band_bw.get(b).copied().unwrap_or(0.0) >= thresh)
            .collect();

        let dst_map_size = need_2m.checked_add(HP)?;
        // SAFETY: PROT_NONE anonymous reservation receives MREMAP_FIXED huge pages below.
        let dst_base = unsafe {
            mmap(
                core::ptr::null_mut(),
                dst_map_size,
                PROT_NONE,
                MAP_PRIVATE_ANON,
                -1,
                0,
            )
        };
        if is_map_failed(dst_base) {
            drop(probe_slab);
            return alloc_huge_mmap(size);
        }
        let dp = align_up(dst_base as usize, HP) as *mut u8;
        let mut dst_slab = ArenaBacking {
            cuda_regs: Mutex::new(Vec::new()),
            cuda_registered: AtomicBool::new(false),
            base_ptr: dst_base as *mut u8,
            map_size: dst_map_size,
            ptr: dp,
            len: need_2m,
            is_mmap: true,
            numa_bound: false,
        };

        let t_mr = Instant::now();
        let mut moved = 0usize;
        let mut fast_moved = 0usize;
        let mut n_runs = 0usize;
        for want_fast in [true, false] {
            let mut i = 0usize;
            while i < n_pg && moved < need_2m {
                if is_fast[i] != want_fast {
                    i += 1;
                    continue;
                }
                let mut j = i + 1;
                let max_pg = (need_2m - moved) / HP;
                while j < n_pg && (j - i) < max_pg && is_fast[j] == want_fast {
                    j += 1;
                }
                let len = (j - i) * HP;
                let old_va = (sp_addr + i * HP) as *mut c_void;
                let new_va = (dp as usize + moved) as *mut c_void;
                // SAFETY: old_va..+len is live in probe_slab and new_va..+len is disjoint in dst_slab.
                let r = unsafe { mremap(old_va, len, len, MREMAP_MAYMOVE | MREMAP_FIXED, new_va) };
                if is_map_failed(r) {
                    drop(dst_slab);
                    drop(probe_slab);
                    return alloc_huge_mmap(size);
                }
                moved += len;
                n_runs += 1;
                if want_fast {
                    fast_moved += len;
                }
                i = j;
            }
        }
        let mr_ms = t_mr.elapsed().as_secs_f64() * 1000.0;
        drop(probe_slab);

        let fast_pct = 100.0 * (fast_moved as f64) / (moved.max(1) as f64);
        dst_slab.numa_bound = fast_pct >= 95.0;
        eprintln!(
            "[ti-qwen4] mremap fast-page R4 arena: {:.2} GiB ({:.1}% fast >= {:.1} GB/s, peak={:.1} GB/s, bands={}) in {} runs ({:.1} ms)",
            moved as f64 / (1024.0 * 1024.0 * 1024.0),
            fast_pct,
            thresh,
            max_bw,
            band_bw.len(),
            n_runs,
            mr_ms
        );
        Some(dst_slab)
    }

    pub fn alloc_zone_a(size: usize) -> Option<ArenaBacking> {
        let policy = Qwen4RuntimeConfig::from_env_or_default().numa_node0;
        if let Some(a) = alloc_zone_a_numa0(size, policy) {
            return Some(a);
        }
        if policy != NumaNode0Policy::Off {
            if let Some(a) = alloc_fast_mremap_arena(size) {
                return Some(a);
            }
        }
        alloc_huge_mmap(size)
    }

    pub unsafe fn collapse_hugepages(ptr: *mut u8, len: usize) -> usize {
        if ptr.is_null() || len < HP {
            return 0;
        }
        let start = align_up(ptr as usize, HP);
        let end = (ptr as usize).saturating_add(len) & !(HP - 1);
        if end <= start {
            return 0;
        }
        const CHUNK: usize = 16 * HP;
        let mut cur = start;
        let mut ok_bytes = 0usize;
        while cur < end {
            let n = (end - cur).min(CHUNK);
            // SAFETY: cur..cur+n is 2 MiB-aligned and lies strictly inside the live anonymous arena mmap.
            let rc = madvise(cur as *mut c_void, n, MADV_COLLAPSE);
            if rc == 0 {
                ok_bytes += n;
            } else if std::io::Error::last_os_error().raw_os_error() == Some(22) {
                break;
            }
            cur += n;
        }
        ok_bytes
    }

    pub unsafe fn madvise_dontneed_range(ptr: *const u8, len: usize) {
        if ptr.is_null() || len < 4096 {
            return;
        }
        let start = align_up(ptr as usize, 4096);
        let end = (ptr as usize).saturating_add(len) & !4095usize;
        if end > start {
            // SAFETY: start..end lies strictly inside the caller's read-only file-backed GGUF mmap.
            let _ = madvise(start as *mut c_void, end - start, MADV_DONTNEED);
        }
    }
}

impl ArenaBacking {
    fn alloc_zone_a_thp(size: usize) -> Option<Self> {
        if size == 0 {
            return None;
        }
        #[cfg(target_os = "linux")]
        if let Some(a) = linux_mem::alloc_zone_a(size) {
            return Some(a);
        }
        let layout = std::alloc::Layout::from_size_align(size, 64).ok()?;
        // SAFETY: size > 0 and alignment 64 is a valid power-of-two layout.
        let p = unsafe { std::alloc::alloc_zeroed(layout) };
        if p.is_null() {
            return None;
        }
        Some(Self {
            cuda_regs: Mutex::new(Vec::new()),
            cuda_registered: AtomicBool::new(false),
            base_ptr: p,
            map_size: size,
            ptr: p,
            len: size,
            is_mmap: false,
            numa_bound: false,
        })
    }
}

impl Drop for ArenaBacking {
    fn drop(&mut self) {
        self.cuda_registered.store(false, Ordering::Release);
        if let Ok(regs) = self.cuda_regs.get_mut() {
            regs.clear();
        }
        if self.base_ptr.is_null() || self.map_size == 0 {
            return;
        }
        #[cfg(target_os = "linux")]
        if self.is_mmap {
            // SAFETY: base_ptr and map_size were returned by mmap in alloc_huge_mmap or alloc_fast_mremap_arena.
            unsafe {
                let _ = linux_mem::munmap(self.base_ptr as *mut std::ffi::c_void, self.map_size);
            }
            return;
        }
        if !self.is_mmap {
            if let Ok(layout) = std::alloc::Layout::from_size_align(self.map_size, 64) {
                // SAFETY: base_ptr and layout match alloc_zeroed in alloc_zone_a_thp.
                unsafe { std::alloc::dealloc(self.base_ptr, layout) };
            }
        }
    }
}

fn r4_pin_host_enabled_from_env() -> bool {
    match std::env::var("TI_QWEN4_R4_PIN_HOST") {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Err(_) => true,
    }
}

pub struct R4ExpertStore {
    n_layers: usize,
    n_expert: usize,
    d: usize,
    ff: usize,
    budget_bytes: usize,
    arena: Option<ArenaBacking>,
    ptrs: Vec<Option<R4ExpertPtrs>>,
    layer_types: Vec<Option<(GgmlType, GgmlType, GgmlType)>>,
    layer_spans: Vec<Option<R4LayerSpanMeta>>,
    chunk_bounds: Vec<(usize, usize)>,
    max_expert_span_bytes: usize,
    repacked_experts: AtomicUsize,
}

impl R4ExpertStore {
    pub fn new(
        n_layers: usize,
        n_expert: usize,
        d: usize,
        ff: usize,
        budget_bytes: usize,
    ) -> Self {
        Self {
            n_layers,
            n_expert,
            d,
            ff,
            budget_bytes,
            arena: None,
            ptrs: vec![None; n_layers.saturating_mul(n_expert)],
            layer_types: vec![None; n_layers],
            layer_spans: vec![None; n_layers],
            chunk_bounds: Vec::new(),
            max_expert_span_bytes: 0,
            repacked_experts: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub fn get(&self, il: usize, eid: usize) -> Option<R4ExpertPtrs> {
        self.ptrs.get(il * self.n_expert + eid).copied().flatten()
    }

    #[inline]
    pub fn is_cuda_host_registered(&self) -> bool {
        self.arena
            .as_ref()
            .is_some_and(|a| a.cuda_registered.load(Ordering::Acquire))
    }

    #[inline]
    pub fn max_expert_r4_span_bytes(&self) -> usize {
        self.max_expert_span_bytes
    }

    #[inline]
    pub fn expert_r4_ptrs(&self, il: usize, eid: usize) -> Option<R4ExpertSpan> {
        let p = self.get(il, eid)?;
        let meta = self.layer_spans.get(il).copied().flatten()?;
        Some(R4ExpertSpan {
            base: p.gate,
            total_bytes: meta.total_bytes,
            gate: p.gate,
            gate_bytes: meta.gate_bytes,
            up: p.up,
            up_bytes: meta.up_bytes,
            up_off: meta.up_off,
            down: p.down,
            down_bytes: meta.down_bytes,
            down_off: meta.down_off,
            gate_ty: meta.gate_ty,
            up_ty: meta.up_ty,
            down_ty: meta.down_ty,
            pinned: self.is_cuda_host_registered(),
        })
    }

    pub fn register_cuda_host(&self, ctx: &CudaContext) -> Result<bool, String> {
        if !r4_pin_host_enabled_from_env() {
            return Ok(false);
        }
        let Some(arena) = self.arena.as_ref() else {
            return Ok(false);
        };
        if arena.cuda_registered.load(Ordering::Acquire) {
            return Ok(true);
        }
        if !arena.is_mmap
            || arena.ptr.is_null()
            || arena.len == 0
            || (arena.ptr as usize) % OS_PAGE_SIZE != 0
            || arena.len % OS_PAGE_SIZE != 0
        {
            return Ok(false);
        }
        let mut regs = arena
            .cuda_regs
            .lock()
            .map_err(|_| "R4ExpertStore cuda_regs mutex poisoned".to_string())?;
        if arena.cuda_registered.load(Ordering::Acquire) {
            return Ok(true);
        }
        let t0 = Instant::now();
        match ctx.register_host_memory_portable(arena.ptr, arena.len, true) {
            Ok(reg) => {
                regs.push(reg);
                arena.cuda_registered.store(true, Ordering::Release);
                eprintln!(
                    "[ti-qwen4] R4 arena cudaHostRegister(PORTABLE): {:.2} GiB (1 span, {:.1} ms)",
                    arena.len as f64 / (1024.0 * 1024.0 * 1024.0),
                    t0.elapsed().as_secs_f64() * 1000.0
                );
                return Ok(true);
            }
            Err(single_err) => {
                if !self.chunk_bounds.is_empty() {
                    let mut tmp: Vec<CudaHostRegistration> =
                        Vec::with_capacity(self.chunk_bounds.len());
                    let mut all_ok = true;
                    for &(s0, s1) in &self.chunk_bounds {
                        let start = s0.min(arena.len);
                        let end = s1.min(arena.len);
                        if end <= start {
                            continue;
                        }
                        // SAFETY: start..end is page-aligned and lies strictly within arena.ptr..+arena.len.
                        let p = unsafe { arena.ptr.add(start) };
                        match ctx.register_host_memory_portable(p, end - start, true) {
                            Ok(reg) => tmp.push(reg),
                            Err(_) => {
                                all_ok = false;
                                break;
                            }
                        }
                    }
                    if all_ok && !tmp.is_empty() {
                        let n_spans = tmp.len();
                        regs.extend(tmp);
                        arena.cuda_registered.store(true, Ordering::Release);
                        eprintln!(
                            "[ti-qwen4] R4 arena cudaHostRegister(PORTABLE): {:.2} GiB ({} spans, {:.1} ms)",
                            arena.len as f64 / (1024.0 * 1024.0 * 1024.0),
                            n_spans,
                            t0.elapsed().as_secs_f64() * 1000.0
                        );
                        return Ok(true);
                    }
                }
                eprintln!(
                    "[ti-qwen4] R4 arena cudaHostRegister(PORTABLE) skipped (fallback to bounce): {single_err}"
                );
            }
        }
        Ok(false)
    }

    pub fn unrepack_expert_to_raw(
        &self,
        il: usize,
        eid: usize,
        dst_g: &mut [u8],
        dst_u: &mut [u8],
        dst_d: &mut [u8],
    ) -> bool {
        let Some(p) = self.get(il, eid) else {
            return false;
        };
        let Some((g_ty, u_ty, d_ty)) = self.layer_types.get(il).copied().flatten() else {
            return false;
        };
        let (Ok(g_rb), Ok(u_rb), Ok(d_rb)) = (
            g_ty.nbytes(self.d),
            u_ty.nbytes(self.d),
            d_ty.nbytes(self.ff),
        ) else {
            return false;
        };
        let g_bytes = self.ff * g_rb;
        let u_bytes = self.ff * u_rb;
        let d_bytes = self.d * d_rb;
        if dst_g.len() < g_bytes || dst_u.len() < u_bytes || dst_d.len() < d_bytes {
            return false;
        }
        // SAFETY: R4ExpertPtrs stays live for the lifetime of &self and sizes match repacked matrices.
        unsafe {
            unrepack_matrix_from_r4_ptr(g_ty, p.gate, self.ff, self.d, &mut dst_g[..g_bytes]);
            unrepack_matrix_from_r4_ptr(u_ty, p.up, self.ff, self.d, &mut dst_u[..u_bytes]);
            unrepack_matrix_from_r4_ptr(d_ty, p.down, self.d, self.ff, &mut dst_d[..d_bytes]);
        }
        true
    }

    pub fn stats(&self) -> R4StoreStats {
        R4StoreStats {
            repacked_experts: self.repacked_experts.load(Ordering::Relaxed),
            arena_bytes: self.arena.as_ref().map(|a| a.len).unwrap_or(0),
            budget_bytes: self.budget_bytes,
            numa_node0_bound: self.arena.as_ref().map(|a| a.numa_bound).unwrap_or(false),
            cuda_host_registered: self.is_cuda_host_registered(),
        }
    }

    pub unsafe fn repack_all_eager(
        &mut self,
        descs: &[RawLayerDesc],
        pool: Option<&Qwen4CpuPool>,
    ) {
        // SAFETY: caller upholds RawLayerDesc lifetime; release_src=false preserves non-file buffers.
        unsafe { self.repack_all_eager_inner(descs, pool, false) };
    }

    pub unsafe fn repack_all_eager_file_backed(
        &mut self,
        descs: &[RawLayerDesc],
        pool: Option<&Qwen4CpuPool>,
    ) {
        // SAFETY: caller guarantees RawLayerDesc pointers belong to a read-only file-backed mmap.
        unsafe { self.repack_all_eager_inner(descs, pool, true) };
    }

    unsafe fn repack_all_eager_inner(
        &mut self,
        descs: &[RawLayerDesc],
        pool: Option<&Qwen4CpuPool>,
        release_src: bool,
    ) {
        const FALLBACK_REG_CHUNK_MAX: usize = 2usize << 30;
        let mut total_bytes = 0usize;
        let mut cur_chunk_start = 0usize;
        let mut cur_chunk_bytes = 0usize;
        let mut chunk_bounds: Vec<(usize, usize)> = Vec::new();
        let mut max_span = 0usize;
        let mut layer_ranges: Vec<(usize, usize, usize)> = Vec::new();
        let mut plan: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
        for (il, desc) in descs.iter().enumerate().take(self.n_layers) {
            let Some(gb) = r4_matrix_bytes(desc.gate_ty, self.ff, self.d) else {
                continue;
            };
            let Some(ub) = r4_matrix_bytes(desc.up_ty, self.ff, self.d) else {
                continue;
            };
            let Some(db) = r4_matrix_bytes(desc.down_ty, self.d, self.ff) else {
                continue;
            };
            let g_al = align_up(gb, 256);
            let u_al = align_up(ub, 256);
            let d_al = align_up(db, 256);
            let per_exp = g_al + u_al + d_al;
            let p_start = plan.len();
            for eid in 0..self.n_expert {
                if cur_chunk_bytes > 0
                    && cur_chunk_bytes.saturating_add(per_exp) > FALLBACK_REG_CHUNK_MAX
                {
                    let next_start = align_up(total_bytes, OS_PAGE_SIZE);
                    if next_start.saturating_add(per_exp) > self.budget_bytes {
                        break;
                    }
                    chunk_bounds.push((cur_chunk_start, next_start));
                    total_bytes = next_start;
                    cur_chunk_start = total_bytes;
                    cur_chunk_bytes = 0;
                }
                if total_bytes.saturating_add(per_exp) > self.budget_bytes {
                    break;
                }
                plan.push((il, eid, total_bytes, g_al, u_al));
                total_bytes += per_exp;
                cur_chunk_bytes += per_exp;
            }
            let p_end = plan.len();
            if p_end > p_start {
                self.layer_types[il] = Some((desc.gate_ty, desc.up_ty, desc.down_ty));
                self.layer_spans[il] = Some(R4LayerSpanMeta {
                    gate_ty: desc.gate_ty,
                    up_ty: desc.up_ty,
                    down_ty: desc.down_ty,
                    gate_bytes: gb,
                    up_bytes: ub,
                    down_bytes: db,
                    up_off: g_al,
                    down_off: g_al + u_al,
                    total_bytes: per_exp,
                });
                max_span = max_span.max(per_exp);
                layer_ranges.push((il, p_start, p_end));
            }
        }
        if total_bytes > cur_chunk_start {
            chunk_bounds.push((cur_chunk_start, align_up(total_bytes, OS_PAGE_SIZE)));
        }
        if plan.is_empty() || total_bytes == 0 {
            return;
        }
        let Some(arena) = ArenaBacking::alloc_zone_a_thp(total_bytes) else {
            return;
        };
        self.chunk_bounds = chunk_bounds;
        self.max_expert_span_bytes = max_span;
        let base = arena.ptr as usize;
        for &(il, eid, off, g_al, u_al) in &plan {
            let g_ptr = (base + off) as *const u8;
            let u_ptr = (base + off + g_al) as *const u8;
            let d_ptr = (base + off + g_al + u_al) as *const u8;
            self.ptrs[il * self.n_expert + eid] = Some(R4ExpertPtrs {
                gate: g_ptr,
                up: u_ptr,
                down: d_ptr,
            });
        }

        struct RepackCtx<'a> {
            descs: &'a [RawLayerDesc],
            plan: &'a [(usize, usize, usize, usize, usize)],
            base: usize,
            d: usize,
            ff: usize,
        }
        let work = |c: &RepackCtx<'_>, idx: usize| {
            let (il, eid, off, g_al, u_al) = c.plan[idx];
            let desc = &c.descs[il];
            let gb = r4_matrix_bytes(desc.gate_ty, c.ff, c.d).unwrap();
            let ub = r4_matrix_bytes(desc.up_ty, c.ff, c.d).unwrap();
            let db = r4_matrix_bytes(desc.down_ty, c.d, c.ff).unwrap();
            // SAFETY: eid < n_expert and desc raw pointers cover n_expert * mat_bytes.
            let g_raw = unsafe {
                core::slice::from_raw_parts(
                    desc.gate_ptr.add(eid * desc.gate_mat_bytes),
                    desc.gate_mat_bytes,
                )
            };
            // SAFETY: eid < n_expert and desc raw pointers cover n_expert * mat_bytes.
            let u_raw = unsafe {
                core::slice::from_raw_parts(
                    desc.up_ptr.add(eid * desc.up_mat_bytes),
                    desc.up_mat_bytes,
                )
            };
            // SAFETY: eid < n_expert and desc raw pointers cover n_expert * mat_bytes.
            let d_raw = unsafe {
                core::slice::from_raw_parts(
                    desc.down_ptr.add(eid * desc.down_mat_bytes),
                    desc.down_mat_bytes,
                )
            };
            // SAFETY: Each plan entry owns a strictly disjoint byte span in the arena.
            let g_dst = unsafe { core::slice::from_raw_parts_mut((c.base + off) as *mut u8, gb) };
            // SAFETY: Each plan entry owns a strictly disjoint byte span in the arena.
            let u_dst =
                unsafe { core::slice::from_raw_parts_mut((c.base + off + g_al) as *mut u8, ub) };
            // SAFETY: Each plan entry owns a strictly disjoint byte span in the arena.
            let d_dst = unsafe {
                core::slice::from_raw_parts_mut((c.base + off + g_al + u_al) as *mut u8, db)
            };
            repack_matrix_to_r4(desc.gate_ty, g_raw, c.ff, c.d, g_dst);
            repack_matrix_to_r4(desc.up_ty, u_raw, c.ff, c.d, u_dst);
            repack_matrix_to_r4(desc.down_ty, d_raw, c.d, c.ff, d_dst);
        };

        for &(il, p_start, p_end) in &layer_ranges {
            let ctx = RepackCtx {
                descs,
                plan: &plan[p_start..p_end],
                base,
                d: self.d,
                ff: self.ff,
            };
            if let Some(p) = pool {
                p.parallel_for(ctx.plan.len(), &ctx, work);
            } else {
                for idx in 0..ctx.plan.len() {
                    work(&ctx, idx);
                }
            }
            #[cfg(target_os = "linux")]
            if release_src {
                let desc = &descs[il];
                let count = p_end - p_start;
                // SAFETY: desc pointers belong to a read-only file-backed GGUF mmap spanning n_expert matrices.
                unsafe {
                    linux_mem::madvise_dontneed_range(desc.gate_ptr, count * desc.gate_mat_bytes);
                    linux_mem::madvise_dontneed_range(desc.up_ptr, count * desc.up_mat_bytes);
                    linux_mem::madvise_dontneed_range(desc.down_ptr, count * desc.down_mat_bytes);
                }
            }
            #[cfg(not(target_os = "linux"))]
            let _ = (il, release_src);
        }
        #[cfg(target_os = "linux")]
        if arena.is_mmap && arena.len >= linux_mem::HP {
            // SAFETY: arena.ptr..arena.ptr+arena.len is a live 2 MiB-aligned anonymous mapping fully populated above.
            let _ = unsafe { linux_mem::collapse_hugepages(arena.ptr, arena.len) };
        }
        self.repacked_experts.store(plan.len(), Ordering::Relaxed);
        self.arena = Some(arena);
    }
}
