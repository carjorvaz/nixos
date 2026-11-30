//! Cascade Lake AVX-512 BW+VNNI (`_mm512_dpbusd_epi32`, **zero VBMI**) `IQ1_M` / `IQ2_XXS` /
//! `IQ2_XS` single-token (`M=1`) and multi-token (`M=2..8`, `M=9..32`) kernels (raw and compact
//! `_R4` 4-row interleaved SoA) plus 12-core worker pool.

#[path = "repack_r4.rs"]
pub mod repack_r4;

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};

use ti_format::gguf::GgmlType;

use crate::quants::{
    dot_iq1_m_q8_k_scalar, dot_iq2_xs_q8_k_scalar, dot_iq2_xxs_q8_k_scalar, BlockQ8K, QK_K,
};
#[cfg(target_arch = "x86_64")]
use crate::quants::IQ1M_DELTA;
#[cfg(target_arch = "x86_64")]
use crate::tables::{IQ1S_GRID, IQ2XS_GRID, IQ2XXS_GRID};
use repack_r4::{BlockIq1MR4, BlockIq1MR4Nolut, BlockIq2XsR4, BlockIq2XxsR4};

/// Compile-time **16 KiB** pre-scaled grid (`8 × u8` of `(grid[j] + 1) * 8`), allowing direct
/// `vpgatherqq` loads into ZMM without scalar `pdep` or GPR-to-XMM Port-5 transfers.
#[cfg(target_arch = "x86_64")]
const IQ1S_GRID_8X8: [u64; 2048] = {
    let mut t = [0u64; 2048];
    let mut i = 0usize;
    while i < 2048 {
        let b = IQ1S_GRID[i].to_le_bytes();
        let mut out = [0u8; 8];
        let mut j = 0usize;
        while j < 8 {
            out[j] = (((b[j] as i8) + 1) as u8) * 8;
            j += 1;
        }
        t[i] = u64::from_le_bytes(out);
        i += 1;
    }
    t
};

/// Compile-time **2 KiB** scale-pair LUT (`[l0,l0,l0,l0, l1,l1,l1,l1]` for 6-bit `(s0, s1)`)
/// eliminating Port-5 `_mm512_set_epi32` packing in `IQ1_M`.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
#[repr(align(32))]
struct Align32I32x8([i32; 8]);

#[cfg(target_arch = "x86_64")]
const IQ1M_SC8_LUT: [Align32I32x8; 64] = {
    let mut t = [Align32I32x8([0; 8]); 64];
    let mut k = 0usize;
    while k < 64 {
        let l0 = (2 * (k & 7) + 1) as i32;
        let l1 = (2 * ((k >> 3) & 7) + 1) as i32;
        t[k] = Align32I32x8([l0, l0, l0, l0, l1, l1, l1, l1]);
        k += 1;
    }
    t
};

/// Compile-time **256 B** packed `(l0: i16, l1: i16)` LUT for SIMD `_mm256_madd_epi16` `IQ1_M` bias sum.
#[cfg(target_arch = "x86_64")]
const IQ1M_SC2_I16_LUT: [i32; 64] = {
    let mut t = [0i32; 64];
    let mut k = 0usize;
    while k < 64 {
        let l0 = (2 * (k & 7) + 1) as u32;
        let l1 = (2 * ((k >> 3) & 7) + 1) as u32;
        t[k] = (l0 | (l1 << 16)) as i32;
        k += 1;
    }
    t
};

/// Compile-time **8 KiB** scale-pair LUT (`[l0,l0,l0,l0, l1,l1,l1,l1]` for 8-bit `(s0, s1)`)
/// eliminating Port-5 `_mm512_set_epi32` packing in `IQ2_XS`.
#[cfg(target_arch = "x86_64")]
const IQ2XS_SC8_LUT: [Align32I32x8; 256] = {
    let mut t = [Align32I32x8([0; 8]); 256];
    let mut k = 0usize;
    while k < 256 {
        let l0 = (2 * (k & 15) + 1) as i32;
        let l1 = (2 * ((k >> 4) & 15) + 1) as i32;
        t[k] = Align32I32x8([l0, l0, l0, l0, l1, l1, l1, l1]);
        k += 1;
    }
    t
};

#[inline]
pub fn has_cascadelake_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("avx512vnni")
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
            && std::is_x86_feature_detected!("bmi2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
pub fn active_isa_label() -> &'static str {
    let r4 = repack_r4::use_cpu_r4();
    let nolut = repack_r4::use_r4_iq1m_nolut();
    if has_cascadelake_vnni() {
        #[cfg(target_arch = "x86_64")]
        if use_vpgather() {
            return match (r4, nolut) {
                (true, true) => "avx512bw+vnni+vpgather+r4-nolut (0 VBMI)",
                (true, false) => "avx512bw+vnni+vpgather+r4 (0 VBMI)",
                (false, _) => "avx512bw+vnni+vpgather (0 VBMI)",
            };
        }
        match (r4, nolut) {
            (true, true) => "avx512bw+vnni+r4-nolut (0 VBMI)",
            (true, false) => "avx512bw+vnni+r4 (0 VBMI)",
            (false, _) => "avx512bw+vnni (0 VBMI)",
        }
    } else if r4 {
        if nolut {
            "scalar-portable+r4-nolut"
        } else {
            "scalar-portable+r4"
        }
    } else {
        "scalar-portable"
    }
}

/// Returns true if hardware AVX-512 `vpgatherqq` is faster than scalar LUT loads + `_mm512_set_epi64`
/// (i.e. Cascade Lake GDS microcode mitigation is disabled via `mitigations=off` / `GDS_MITG_DIS=1`).
/// Override with `TI_DSV41_CPU_GATHER=1` or `0`.
#[cfg(target_arch = "x86_64")]
pub fn use_vpgather() -> bool {
    static USE_GATHER: OnceLock<bool> = OnceLock::new();
    *USE_GATHER.get_or_init(|| {
        if let Ok(v) = std::env::var("TI_DSV41_CPU_GATHER") {
            match v.as_str() {
                "1" | "true" | "on" => return true,
                "0" | "false" | "off" => return false,
                _ => {}
            }
        }
        if !has_cascadelake_vnni() {
            return false;
        }
        unsafe { avx512::probe_vpgather_faster() }
    })
}

/// Dispatch `M` token dot products against one quantized weight row (`IQ1_M`, `IQ2_XXS`, `IQ2_XS`).
/// `y_blocks` contains `M` slices each of length `nb = cols / 256`.
#[inline]
pub fn dot_row_mt(
    ty: GgmlType,
    raw_row: &[u8],
    y_rows: &[&[BlockQ8K]],
    out: &mut [f32],
) {
    debug_assert_eq!(y_rows.len(), out.len());
    #[cfg(target_arch = "x86_64")]
    if has_cascadelake_vnni() {
        unsafe {
            match (ty, y_rows.len()) {
                (GgmlType::IQ2_XXS, 1) => {
                    out[0] = avx512::dot_iq2_xxs_m1(raw_row, y_rows[0]);
                    return;
                }
                (GgmlType::IQ2_XXS, _) => {
                    avx512::dot_iq2_xxs_mt(raw_row, y_rows, out);
                    return;
                }
                (GgmlType::IQ2_XS, 1) => {
                    out[0] = avx512::dot_iq2_xs_m1(raw_row, y_rows[0]);
                    return;
                }
                (GgmlType::IQ2_XS, _) => {
                    avx512::dot_iq2_xs_mt(raw_row, y_rows, out);
                    return;
                }
                (GgmlType::IQ1_M, 1) => {
                    out[0] = avx512::dot_iq1_m_m1(raw_row, y_rows[0]);
                    return;
                }
                (GgmlType::IQ1_M, _) => {
                    avx512::dot_iq1_m_mt(raw_row, y_rows, out);
                    return;
                }
                _ => {}
            }
        }
    }

    for (m, &y) in y_rows.iter().enumerate() {
        out[m] = match ty {
            GgmlType::IQ2_XXS => dot_iq2_xxs_q8_k_scalar(raw_row, y),
            GgmlType::IQ2_XS => dot_iq2_xs_q8_k_scalar(raw_row, y),
            GgmlType::IQ1_M => dot_iq1_m_q8_k_scalar(raw_row, y),
            _ => panic!("unsupported routed expert quant type {ty:?}"),
        };
    }
}

/// Evaluate a slice of rows `row_start..row_end` for `M` tokens (`1..=32`) writing column-major
/// into `out_ptr[m * out_stride + row]` across disjoint row slices without aliasing `&mut`.
///
/// # Safety
/// Caller must ensure `out_ptr` is valid for writes at `[m * out_stride + r]` for all `m in 0..y_rows.len()`,
/// `r in row_start..row_end`, and no two concurrent threads write to the same `(m, r)`.
pub unsafe fn matmul_rows_mt_ptr(
    ty: GgmlType,
    mat_bytes: &[u8],
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    y_rows: &[&[BlockQ8K]],
    out_ptr: *mut f32,
    out_stride: usize,
) {
    let m = y_rows.len();
    assert!(m >= 1 && m <= 32);
    #[cfg(target_arch = "x86_64")]
    if has_cascadelake_vnni() {
        let g = use_vpgather();
        match (ty, g) {
            (GgmlType::IQ1_M, true) if m == 1 => {
                avx512::matmul_iq1_m_m1_2rows::<true>(mat_bytes, row_bytes, row_start, row_end, y_rows[0], out_ptr.add(row_start));
                return;
            }
            (GgmlType::IQ1_M, false) if m == 1 => {
                avx512::matmul_iq1_m_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, y_rows[0], out_ptr.add(row_start));
                return;
            }
            (GgmlType::IQ1_M, _) => {
                avx512::matmul_iq1_m_mt(mat_bytes, row_bytes, row_start, row_end, y_rows, out_ptr, out_stride);
                return;
            }
            (GgmlType::IQ2_XXS, true) if m == 1 => {
                avx512::matmul_iq2_xxs_m1_2rows::<true>(mat_bytes, row_bytes, row_start, row_end, y_rows[0], out_ptr.add(row_start));
                return;
            }
            (GgmlType::IQ2_XXS, false) if m == 1 => {
                avx512::matmul_iq2_xxs_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, y_rows[0], out_ptr.add(row_start));
                return;
            }
            (GgmlType::IQ2_XXS, _) => {
                avx512::matmul_iq2_xxs_mt(mat_bytes, row_bytes, row_start, row_end, y_rows, out_ptr, out_stride);
                return;
            }
            (GgmlType::IQ2_XS, true) if m == 1 => {
                avx512::matmul_iq2_xs_m1_2rows::<true>(mat_bytes, row_bytes, row_start, row_end, y_rows[0], out_ptr.add(row_start));
                return;
            }
            (GgmlType::IQ2_XS, false) if m == 1 => {
                avx512::matmul_iq2_xs_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, y_rows[0], out_ptr.add(row_start));
                return;
            }
            (GgmlType::IQ2_XS, _) => {
                avx512::matmul_iq2_xs_mt(mat_bytes, row_bytes, row_start, row_end, y_rows, out_ptr, out_stride);
                return;
            }
            _ => {}
        }
    }

    let mut tmp = [0.0f32; 32];
    for r in row_start..row_end {
        let raw_row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
        dot_row_mt(ty, raw_row, y_rows, &mut tmp[..m]);
        for tok in 0..m {
            *out_ptr.add(tok * out_stride + r) = tmp[tok];
        }
    }
}

/// Evaluate rows `row_start..row_end` for `m` tokens (`1..=32`) using block-major L1-contiguous
/// `packed` blocks of layout `packed[i * m + t]` (`i in 0..nb, t in 0..m`), writing column-major
/// into `out_ptr[t * out_stride + r]`.
///
/// # Safety
/// Caller guarantees `packed` points to `nb * m` valid `BlockQ8K` blocks, `out_ptr` is valid for
/// writes at `[t * out_stride + r]` for `t in 0..m`, `r in row_start..row_end`, without aliasing.
pub unsafe fn matmul_rows_packed_ptr(
    ty: GgmlType,
    mat_bytes: &[u8],
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    packed: *const BlockQ8K,
    nb: usize,
    m: usize,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    assert!(m >= 1 && m <= 32);
    #[cfg(target_arch = "x86_64")]
    if has_cascadelake_vnni() {
        let g = use_vpgather();
        match (ty, g) {
            (GgmlType::IQ1_M, true) if m == 1 => {
                let y0 = core::slice::from_raw_parts(packed, nb);
                avx512::matmul_iq1_m_m1_2rows::<true>(mat_bytes, row_bytes, row_start, row_end, y0, out_ptr.add(row_start));
                return;
            }
            (GgmlType::IQ1_M, false) if m == 1 => {
                let y0 = core::slice::from_raw_parts(packed, nb);
                avx512::matmul_iq1_m_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, y0, out_ptr.add(row_start));
                return;
            }
            (GgmlType::IQ1_M, true) => {
                avx512::matmul_iq1_m_packed::<true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, m, out_ptr, out_stride);
                return;
            }
            (GgmlType::IQ1_M, false) => {
                avx512::matmul_iq1_m_packed::<false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, m, out_ptr, out_stride);
                return;
            }
            (GgmlType::IQ2_XXS, true) if m == 1 => {
                let y0 = core::slice::from_raw_parts(packed, nb);
                avx512::matmul_iq2_xxs_m1_2rows::<true>(mat_bytes, row_bytes, row_start, row_end, y0, out_ptr.add(row_start));
                return;
            }
            (GgmlType::IQ2_XXS, false) if m == 1 => {
                let y0 = core::slice::from_raw_parts(packed, nb);
                avx512::matmul_iq2_xxs_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, y0, out_ptr.add(row_start));
                return;
            }
            (GgmlType::IQ2_XXS, true) => {
                avx512::matmul_iq2_xxs_packed::<true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, m, out_ptr, out_stride);
                return;
            }
            (GgmlType::IQ2_XXS, false) => {
                avx512::matmul_iq2_xxs_packed::<false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, m, out_ptr, out_stride);
                return;
            }
            (GgmlType::IQ2_XS, true) if m == 1 => {
                let y0 = core::slice::from_raw_parts(packed, nb);
                avx512::matmul_iq2_xs_m1_2rows::<true>(mat_bytes, row_bytes, row_start, row_end, y0, out_ptr.add(row_start));
                return;
            }
            (GgmlType::IQ2_XS, false) if m == 1 => {
                let y0 = core::slice::from_raw_parts(packed, nb);
                avx512::matmul_iq2_xs_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, y0, out_ptr.add(row_start));
                return;
            }
            (GgmlType::IQ2_XS, true) => {
                avx512::matmul_iq2_xs_packed::<true>(mat_bytes, row_bytes, row_start, row_end, packed, nb, m, out_ptr, out_stride);
                return;
            }
            (GgmlType::IQ2_XS, false) => {
                avx512::matmul_iq2_xs_packed::<false>(mat_bytes, row_bytes, row_start, row_end, packed, nb, m, out_ptr, out_stride);
                return;
            }
            _ => {}
        }
    }

    // Portable fallback: unpack token-major once per tile
    let mut unpacked = vec![BlockQ8K::default(); m * nb];
    for t in 0..m {
        for i in 0..nb {
            unpacked[t * nb + i] = *packed.add(i * m + t);
        }
    }
    let y_refs: Vec<&[BlockQ8K]> = (0..m).map(|t| &unpacked[t * nb..(t + 1) * nb]).collect();
    let mut tmp = [0.0f32; 32];
    for r in row_start..row_end {
        let raw_row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
        dot_row_mt(ty, raw_row, &y_refs, &mut tmp[..m]);
        for tok in 0..m {
            *out_ptr.add(tok * out_stride + r) = tmp[tok];
        }
    }
}

/// Evaluate single-token (`M == 1`) rows `row_start..row_end` writing sequentially into
/// `out[0..(row_end - row_start)]` (used by the fused `M == 1` CPU MoE path with stack tiles).
#[inline]
pub fn matmul_rows_m1_slice(
    ty: GgmlType,
    mat_bytes: &[u8],
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    y: &[BlockQ8K],
    out: &mut [f32],
) {
    debug_assert_eq!(out.len(), row_end - row_start);
    #[cfg(target_arch = "x86_64")]
    if has_cascadelake_vnni() {
        let g = use_vpgather();
        unsafe {
            match (ty, g) {
                (GgmlType::IQ1_M, true) => {
                    avx512::matmul_iq1_m_m1_2rows::<true>(mat_bytes, row_bytes, row_start, row_end, y, out.as_mut_ptr());
                    return;
                }
                (GgmlType::IQ1_M, false) => {
                    avx512::matmul_iq1_m_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, y, out.as_mut_ptr());
                    return;
                }
                (GgmlType::IQ2_XXS, true) => {
                    avx512::matmul_iq2_xxs_m1_2rows::<true>(mat_bytes, row_bytes, row_start, row_end, y, out.as_mut_ptr());
                    return;
                }
                (GgmlType::IQ2_XXS, false) => {
                    avx512::matmul_iq2_xxs_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, y, out.as_mut_ptr());
                    return;
                }
                (GgmlType::IQ2_XS, true) => {
                    avx512::matmul_iq2_xs_m1_2rows::<true>(mat_bytes, row_bytes, row_start, row_end, y, out.as_mut_ptr());
                    return;
                }
                (GgmlType::IQ2_XS, false) => {
                    avx512::matmul_iq2_xs_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, y, out.as_mut_ptr());
                    return;
                }
                _ => {}
            }
        }
    }
    let y_rows = [y];
    let mut tmp = [0.0f32; 1];
    for (k, r) in (row_start..row_end).enumerate() {
        let raw_row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
        dot_row_mt(ty, raw_row, &y_rows, &mut tmp);
        out[k] = tmp[0];
    }
}

/// Safe single-slice convenience wrapper around [`matmul_rows_mt_ptr`].
pub fn matmul_rows_mt(
    ty: GgmlType,
    mat_bytes: &[u8],
    row_bytes: usize,
    row_start: usize,
    row_end: usize,
    y_rows: &[&[BlockQ8K]],
    out: &mut [f32],
    out_stride: usize,
) {
    let m = y_rows.len();
    assert!(out.len() >= (m.saturating_sub(1)) * out_stride + row_end);
    unsafe {
        matmul_rows_mt_ptr(
            ty,
            mat_bytes,
            row_bytes,
            row_start,
            row_end,
            y_rows,
            out.as_mut_ptr(),
            out_stride,
        );
    }
}

/// Evaluate single-token (`M == 1`) rows `row_start..row_end` against an `_R4` weight matrix
/// (selecting `BlockIq1MR4Nolut` when `ty == IQ1_M && iq1m_nolut`), writing sequentially into
/// `out[0..(row_end - row_start)]`.
///
/// # Safety
/// `r4_ptr` must point to a valid repacked `_R4` matrix of type `ty` (matching `iq1m_nolut`)
/// covering at least `repack_r4::r4_n_groups(row_end) * nb` blocks; `y.len() == nb`;
/// `out.len() == row_end - row_start`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn matmul_r4_m1_slice_ext(
    ty: GgmlType,
    r4_ptr: *const u8,
    nb: usize,
    row_start: usize,
    row_end: usize,
    y: &[BlockQ8K],
    out: &mut [f32],
    iq1m_nolut: bool,
) {
    debug_assert_eq!(y.len(), nb);
    debug_assert_eq!(out.len(), row_end.saturating_sub(row_start));
    if row_start >= row_end {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_cascadelake_vnni() {
        if ty == GgmlType::IQ1_M && iq1m_nolut {
            avx512::matmul_iq1_m_r4_nolut_m1(
                r4_ptr as *const BlockIq1MR4Nolut,
                nb,
                row_start,
                row_end,
                y.as_ptr(),
                out.as_mut_ptr(),
            );
            return;
        }
        let g = use_vpgather();
        match (ty, g) {
            (GgmlType::IQ1_M, true) => {
                avx512::matmul_iq1_m_r4_m1::<true>(r4_ptr as *const BlockIq1MR4, nb, row_start, row_end, y.as_ptr(), out.as_mut_ptr());
                return;
            }
            (GgmlType::IQ1_M, false) => {
                avx512::matmul_iq1_m_r4_m1::<false>(r4_ptr as *const BlockIq1MR4, nb, row_start, row_end, y.as_ptr(), out.as_mut_ptr());
                return;
            }
            (GgmlType::IQ2_XXS, true) => {
                avx512::matmul_iq2_xxs_r4_m1::<true>(r4_ptr as *const BlockIq2XxsR4, nb, row_start, row_end, y.as_ptr(), out.as_mut_ptr());
                return;
            }
            (GgmlType::IQ2_XXS, false) => {
                avx512::matmul_iq2_xxs_r4_m1::<false>(r4_ptr as *const BlockIq2XxsR4, nb, row_start, row_end, y.as_ptr(), out.as_mut_ptr());
                return;
            }
            (GgmlType::IQ2_XS, true) => {
                avx512::matmul_iq2_xs_r4_m1::<true>(r4_ptr as *const BlockIq2XsR4, nb, row_start, row_end, y.as_ptr(), out.as_mut_ptr());
                return;
            }
            (GgmlType::IQ2_XS, false) => {
                avx512::matmul_iq2_xs_r4_m1::<false>(r4_ptr as *const BlockIq2XsR4, nb, row_start, row_end, y.as_ptr(), out.as_mut_ptr());
                return;
            }
            _ => panic!("matmul_r4_m1_slice_ext: unsupported type {ty:?}"),
        }
    }

    let mut tmp = vec![0.0f32; row_end];
    match ty {
        GgmlType::IQ1_M if iq1m_nolut => repack_r4::matmul_iq1_m_r4_nolut_scalar(
            r4_ptr as *const BlockIq1MR4Nolut,
            nb,
            row_start,
            row_end,
            y.as_ptr(),
            1,
            tmp.as_mut_ptr(),
            row_end,
        ),
        GgmlType::IQ1_M => repack_r4::matmul_iq1_m_r4_scalar(r4_ptr as *const BlockIq1MR4, nb, row_start, row_end, y.as_ptr(), 1, tmp.as_mut_ptr(), row_end),
        GgmlType::IQ2_XXS => repack_r4::matmul_iq2_xxs_r4_scalar(r4_ptr as *const BlockIq2XxsR4, nb, row_start, row_end, y.as_ptr(), 1, tmp.as_mut_ptr(), row_end),
        GgmlType::IQ2_XS => repack_r4::matmul_iq2_xs_r4_scalar(r4_ptr as *const BlockIq2XsR4, nb, row_start, row_end, y.as_ptr(), 1, tmp.as_mut_ptr(), row_end),
        _ => panic!("matmul_r4_m1_slice_ext: unsupported type {ty:?}"),
    }
    out.copy_from_slice(&tmp[row_start..row_end]);
}

/// Evaluate single-token (`M == 1`) rows `row_start..row_end` against a compact `_R4` weight matrix,
/// writing sequentially into `out[0..(row_end - row_start)]`.
///
/// # Safety
/// Same invariants as [`matmul_r4_m1_slice_ext`] with `iq1m_nolut = false`.
#[inline]
pub unsafe fn matmul_r4_m1_slice(
    ty: GgmlType,
    r4_ptr: *const u8,
    nb: usize,
    row_start: usize,
    row_end: usize,
    y: &[BlockQ8K],
    out: &mut [f32],
) {
    matmul_r4_m1_slice_ext(ty, r4_ptr, nb, row_start, row_end, y, out, false);
}

/// Evaluate rows `row_start..row_end` for `m` tokens (`1..=32`) against an `_R4` weight matrix
/// (selecting `BlockIq1MR4Nolut` when `ty == IQ1_M && iq1m_nolut`) using block-major
/// `packed[i * m + t]` (`i in 0..nb, t in 0..m`), writing column-major into `out_ptr[t * out_stride + r]`.
///
/// # Safety
/// Caller guarantees `r4_ptr` covers at least `repack_r4::r4_n_groups(row_end) * nb` blocks
/// matching `iq1m_nolut`, `packed` points to `nb * m` valid `BlockQ8K` blocks, and `out_ptr` is
/// valid and unaliased for writes at `[t * out_stride + r]` for `t in 0..m`, `r in row_start..row_end`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn matmul_r4_packed_ptr_ext(
    ty: GgmlType,
    r4_ptr: *const u8,
    nb: usize,
    row_start: usize,
    row_end: usize,
    packed: *const BlockQ8K,
    m: usize,
    out_ptr: *mut f32,
    out_stride: usize,
    iq1m_nolut: bool,
) {
    assert!(m >= 1 && m <= 32);
    if row_start >= row_end {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_cascadelake_vnni() {
        if ty == GgmlType::IQ1_M && iq1m_nolut {
            avx512::dispatch_iq1_m_r4_nolut(
                r4_ptr as *const BlockIq1MR4Nolut,
                nb,
                row_start,
                row_end,
                packed,
                m,
                out_ptr,
                out_stride,
            );
            return;
        }
        let g = use_vpgather();
        match (ty, g) {
            (GgmlType::IQ1_M, true) => {
                avx512::dispatch_iq1_m_r4::<true>(r4_ptr as *const BlockIq1MR4, nb, row_start, row_end, packed, m, out_ptr, out_stride);
                return;
            }
            (GgmlType::IQ1_M, false) => {
                avx512::dispatch_iq1_m_r4::<false>(r4_ptr as *const BlockIq1MR4, nb, row_start, row_end, packed, m, out_ptr, out_stride);
                return;
            }
            (GgmlType::IQ2_XXS, true) => {
                avx512::dispatch_iq2_xxs_r4::<true>(r4_ptr as *const BlockIq2XxsR4, nb, row_start, row_end, packed, m, out_ptr, out_stride);
                return;
            }
            (GgmlType::IQ2_XXS, false) => {
                avx512::dispatch_iq2_xxs_r4::<false>(r4_ptr as *const BlockIq2XxsR4, nb, row_start, row_end, packed, m, out_ptr, out_stride);
                return;
            }
            (GgmlType::IQ2_XS, true) => {
                avx512::dispatch_iq2_xs_r4::<true>(r4_ptr as *const BlockIq2XsR4, nb, row_start, row_end, packed, m, out_ptr, out_stride);
                return;
            }
            (GgmlType::IQ2_XS, false) => {
                avx512::dispatch_iq2_xs_r4::<false>(r4_ptr as *const BlockIq2XsR4, nb, row_start, row_end, packed, m, out_ptr, out_stride);
                return;
            }
            _ => panic!("matmul_r4_packed_ptr_ext: unsupported type {ty:?}"),
        }
    }

    match ty {
        GgmlType::IQ1_M if iq1m_nolut => repack_r4::matmul_iq1_m_r4_nolut_scalar(
            r4_ptr as *const BlockIq1MR4Nolut,
            nb,
            row_start,
            row_end,
            packed,
            m,
            out_ptr,
            out_stride,
        ),
        GgmlType::IQ1_M => repack_r4::matmul_iq1_m_r4_scalar(r4_ptr as *const BlockIq1MR4, nb, row_start, row_end, packed, m, out_ptr, out_stride),
        GgmlType::IQ2_XXS => repack_r4::matmul_iq2_xxs_r4_scalar(r4_ptr as *const BlockIq2XxsR4, nb, row_start, row_end, packed, m, out_ptr, out_stride),
        GgmlType::IQ2_XS => repack_r4::matmul_iq2_xs_r4_scalar(r4_ptr as *const BlockIq2XsR4, nb, row_start, row_end, packed, m, out_ptr, out_stride),
        _ => panic!("matmul_r4_packed_ptr_ext: unsupported type {ty:?}"),
    }
}

/// Evaluate rows `row_start..row_end` for `m` tokens (`1..=32`) against a compact `_R4` weight
/// matrix using block-major `packed[i * m + t]` (`i in 0..nb, t in 0..m`), writing column-major
/// into `out_ptr[t * out_stride + r]`.
///
/// # Safety
/// Same invariants as [`matmul_r4_packed_ptr_ext`] with `iq1m_nolut = false`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn matmul_r4_packed_ptr(
    ty: GgmlType,
    r4_ptr: *const u8,
    nb: usize,
    row_start: usize,
    row_end: usize,
    packed: *const BlockQ8K,
    m: usize,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    matmul_r4_packed_ptr_ext(ty, r4_ptr, nb, row_start, row_end, packed, m, out_ptr, out_stride, false);
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::*;
    use core::arch::x86_64::*;

    /// Micro-probe (~30 us at startup) comparing `vpgatherqq` vs scalar `_mm512_set_epi64` on `IQ1S_GRID_8X8`.
    /// When GDS microcode mitigation is active on Cascade Lake, `vpgatherqq` is ~1.6-2x slower; when disabled
    /// (`mitigations=off` or `IA32_MCU_OPT_CTRL` bit 4), `vpgatherqq` is substantially faster.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,bmi2")]
    pub unsafe fn probe_vpgather_faster() -> bool {
        let base = IQ1S_GRID_8X8.as_ptr() as *const i64;
        let idx = _mm256_setr_epi32(13, 217, 509, 1021, 1337, 1777, 1999, 77);
        let step = _mm256_set1_epi32(19);
        let mask = _mm256_set1_epi32(2047);

        // Warmup
        let mut acc_g = _mm512_setzero_si512();
        let mut cur = idx;
        for _ in 0..64 {
            acc_g = _mm512_xor_si512(acc_g, _mm512_i32gather_epi64::<8>(cur, base));
            cur = _mm256_and_si256(_mm256_add_epi32(cur, step), mask);
        }
        std::hint::black_box(acc_g);

        let t0 = std::time::Instant::now();
        for _ in 0..2048 {
            acc_g = _mm512_xor_si512(acc_g, _mm512_i32gather_epi64::<8>(cur, base));
            cur = _mm256_and_si256(_mm256_add_epi32(cur, step), mask);
        }
        std::hint::black_box(acc_g);
        let dt_gather = t0.elapsed().as_nanos();

        let mut acc_s = _mm512_setzero_si512();
        let mut s_idx = [13usize, 217, 509, 1021, 1337, 1777, 1999, 77];
        let t1 = std::time::Instant::now();
        for _ in 0..2048 {
            let v = _mm512_set_epi64(
                *IQ1S_GRID_8X8.get_unchecked(s_idx[7]) as i64,
                *IQ1S_GRID_8X8.get_unchecked(s_idx[6]) as i64,
                *IQ1S_GRID_8X8.get_unchecked(s_idx[5]) as i64,
                *IQ1S_GRID_8X8.get_unchecked(s_idx[4]) as i64,
                *IQ1S_GRID_8X8.get_unchecked(s_idx[3]) as i64,
                *IQ1S_GRID_8X8.get_unchecked(s_idx[2]) as i64,
                *IQ1S_GRID_8X8.get_unchecked(s_idx[1]) as i64,
                *IQ1S_GRID_8X8.get_unchecked(s_idx[0]) as i64,
            );
            acc_s = _mm512_xor_si512(acc_s, v);
            for k in 0..8 {
                s_idx[k] = (s_idx[k] + 19) & 2047;
            }
        }
        std::hint::black_box(acc_s);
        let dt_scalar = t1.elapsed().as_nanos();

        // Pick gather only if clearly faster (at least 10% win)
        dt_gather * 10 < dt_scalar * 9
    }

    #[inline(always)]
    unsafe fn f16_to_f32_hw(h: u16) -> f32 {
        let v = _mm_cvtsi32_si128(h as i32);
        let f = _mm_cvtph_ps(v);
        _mm_cvtss_f32(f)
    }

    #[inline(always)]
    unsafe fn hsum_epi32(v: __m512i) -> i32 {
        let lo = _mm512_castsi512_si256(v);
        let hi = _mm512_extracti64x4_epi64(v, 1);
        let s256 = _mm256_add_epi32(lo, hi);
        let s128 = _mm_add_epi32(_mm256_castsi256_si128(s256), _mm256_extracti128_si256(s256, 1));
        let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
        let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
        _mm_cvtsi128_si32(s32)
    }

    /// Compute 8-byte even-parity sign masks (`KSIGNS_IQ2XS[x] == x | ((popcnt(x) & 1) << 7)`)
    /// in parallel across all 8 bytes of a `u64` whose byte MSBs are 0 — zero L1D LUT loads.
    #[inline(always)]
    pub(super) fn parity_signs_u64(lo7: u64) -> u64 {
        let mut p = lo7 ^ (lo7 >> 4);
        p ^= p >> 2;
        p ^= p >> 1;
        lo7 | ((p & 0x0101_0101_0101_0101_u64) << 7)
    }

    #[inline(always)]
    unsafe fn decode_iq2_xxs_pair<const GATHER: bool>(ptr: *const u8) -> (__m512i, u64, __m512i) {
        let aux0_a = (ptr as *const u32).read_unaligned();
        let aux1_a = (ptr.add(4) as *const u32).read_unaligned();
        let aux0_b = (ptr.add(8) as *const u32).read_unaligned();
        let aux1_b = (ptr.add(12) as *const u32).read_unaligned();

        let g = if GATHER {
            let idx8 = _mm256_cvtepu8_epi32(_mm_set_epi32(0, 0, aux0_b as i32, aux0_a as i32));
            _mm512_i32gather_epi64::<8>(idx8, IQ2XXS_GRID.as_ptr() as *const i64)
        } else {
            let a8 = aux0_a.to_le_bytes();
            let b8 = aux0_b.to_le_bytes();
            _mm512_set_epi64(
                *IQ2XXS_GRID.get_unchecked(b8[3] as usize) as i64,
                *IQ2XXS_GRID.get_unchecked(b8[2] as usize) as i64,
                *IQ2XXS_GRID.get_unchecked(b8[1] as usize) as i64,
                *IQ2XXS_GRID.get_unchecked(b8[0] as usize) as i64,
                *IQ2XXS_GRID.get_unchecked(a8[3] as usize) as i64,
                *IQ2XXS_GRID.get_unchecked(a8[2] as usize) as i64,
                *IQ2XXS_GRID.get_unchecked(a8[1] as usize) as i64,
                *IQ2XXS_GRID.get_unchecked(a8[0] as usize) as i64,
            )
        };
        let packed56 = ((aux1_a & 0x0fff_ffff) as u64) | (((aux1_b & 0x0fff_ffff) as u64) << 28);
        let mask64 = parity_signs_u64(_pdep_u64(packed56, 0x7f7f_7f7f_7f7f_7f7f_u64));
        let ls_a = (2 * (aux1_a >> 28) + 1) as i32;
        let ls_b = (2 * (aux1_b >> 28) + 1) as i32;
        let sc = _mm512_mask_set1_epi32(_mm512_set1_epi32(ls_a), 0xff00, ls_b);
        (g, mask64, sc)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,bmi2")]
    pub unsafe fn dot_iq2_xxs_m1(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
        let nb = y.len();
        debug_assert_eq!(raw_w.len(), nb * 66);
        let zero = _mm512_setzero_si512();
        let mut sumf = 0.0f32;
        let w_ptr = raw_w.as_ptr();

        for i in 0..nb {
            let blk = w_ptr.add(i * 66);
            if i + 6 < nb {
                _mm_prefetch(w_ptr.add((i + 6) * 66) as *const i8, _MM_HINT_T0);
            }
            let d = f16_to_f32_hw((blk as *const u16).read_unaligned()) * y.get_unchecked(i).d * 0.125f32;
            let q8_ptr = y.get_unchecked(i).qs.as_ptr();
            let mut acc_i32 = zero;

            for p in 0..4 {
                let (w, s_mask, sc) = decode_iq2_xxs_pair::<false>(blk.add(2 + p * 16));
                let q8 = _mm512_loadu_si512(q8_ptr.add(p * 64) as *const __m512i);
                let q8s = _mm512_mask_sub_epi8(q8, s_mask, zero, q8);
                let dp = _mm512_dpbusd_epi32(zero, w, q8s);
                acc_i32 = _mm512_add_epi32(acc_i32, _mm512_mullo_epi32(dp, sc));
            }
            sumf += d * (hsum_epi32(acc_i32) as f32);
        }
        sumf
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,bmi2")]
    pub unsafe fn matmul_iq2_xxs_m1_2rows<const GATHER: bool>(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        y: &[BlockQ8K],
        out: *mut f32,
    ) {
        let nb = y.len();
        let zero = _mm512_setzero_si512();
        let mut r = row_start;
        while r + 1 < row_end {
            let r0 = mat_bytes.as_ptr().add(r * row_bytes);
            let r1 = mat_bytes.as_ptr().add((r + 1) * row_bytes);
            let mut sum0 = 0.0f32;
            let mut sum1 = 0.0f32;
            for i in 0..nb {
                let b0 = r0.add(i * 66);
                let b1 = r1.add(i * 66);
                if i + 6 < nb {
                    _mm_prefetch(r0.add((i + 6) * 66) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(r1.add((i + 6) * 66) as *const i8, _MM_HINT_T0);
                }
                let yd = y.get_unchecked(i).d * 0.125f32;
                let d0 = f16_to_f32_hw((b0 as *const u16).read_unaligned()) * yd;
                let d1 = f16_to_f32_hw((b1 as *const u16).read_unaligned()) * yd;
                let q8_ptr = y.get_unchecked(i).qs.as_ptr();
                let mut acc0 = zero;
                let mut acc1 = zero;

                for p in 0..4 {
                    let q8 = _mm512_loadu_si512(q8_ptr.add(p * 64) as *const __m512i);
                    let (w0, m0, s0) = decode_iq2_xxs_pair::<GATHER>(b0.add(2 + p * 16));
                    let (w1, m1, s1) = decode_iq2_xxs_pair::<GATHER>(b1.add(2 + p * 16));
                    let q8s0 = _mm512_mask_sub_epi8(q8, m0, zero, q8);
                    let q8s1 = _mm512_mask_sub_epi8(q8, m1, zero, q8);
                    let dp0 = _mm512_dpbusd_epi32(zero, w0, q8s0);
                    let dp1 = _mm512_dpbusd_epi32(zero, w1, q8s1);
                    acc0 = _mm512_add_epi32(acc0, _mm512_mullo_epi32(dp0, s0));
                    acc1 = _mm512_add_epi32(acc1, _mm512_mullo_epi32(dp1, s1));
                }
                sum0 += d0 * (hsum_epi32(acc0) as f32);
                sum1 += d1 * (hsum_epi32(acc1) as f32);
            }
            *out.add(r - row_start) = sum0;
            *out.add(r - row_start + 1) = sum1;
            r += 2;
        }
        while r < row_end {
            let row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
            *out.add(r - row_start) = dot_iq2_xxs_m1(row, y);
            r += 1;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,bmi2")]
    pub unsafe fn dot_iq2_xxs_mt(raw_w: &[u8], y_rows: &[&[BlockQ8K]], out: &mut [f32]) {
        let m_tok = y_rows.len();
        let nb = y_rows[0].len();
        let zero = _mm512_setzero_si512();
        let w_ptr = raw_w.as_ptr();
        let mut sumf = [0.0f32; 32];

        for i in 0..nb {
            let blk = w_ptr.add(i * 66);
            let wd = f16_to_f32_hw((blk as *const u16).read_unaligned()) * 0.125f32;
            let mut w_arr = [zero; 4];
            let mut m_arr = [0u64; 4];
            let mut s_arr = [zero; 4];
            for p in 0..4 {
                let (w, m, s) = decode_iq2_xxs_pair::<false>(blk.add(2 + p * 16));
                w_arr[p] = w;
                m_arr[p] = m;
                s_arr[p] = s;
            }
            for t in 0..m_tok {
                let yb = y_rows.get_unchecked(t).get_unchecked(i);
                let q8_ptr = yb.qs.as_ptr();
                let mut acc = zero;
                for p in 0..4 {
                    let q8 = _mm512_loadu_si512(q8_ptr.add(p * 64) as *const __m512i);
                    let q8s = _mm512_mask_sub_epi8(q8, m_arr[p], zero, q8);
                    let dp = _mm512_dpbusd_epi32(zero, w_arr[p], q8s);
                    acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(dp, s_arr[p]));
                }
                sumf[t] += wd * yb.d * (hsum_epi32(acc) as f32);
            }
        }
        for t in 0..m_tok {
            *out.get_unchecked_mut(t) = sumf[t];
        }
    }

    #[inline(always)]
    unsafe fn decode_iq2_xs_pair<const GATHER: bool>(q_ptr: *const u16, sc_pair: u16) -> (__m512i, u64, __m512i) {
        let q128 = _mm_loadu_si128(q_ptr as *const __m128i);
        let g = if GATHER {
            let idx8 = _mm256_and_si256(_mm256_cvtepu16_epi32(q128), _mm256_set1_epi32(511));
            _mm512_i32gather_epi64::<8>(idx8, IQ2XS_GRID.as_ptr() as *const i64)
        } else {
            let mut qs = [0u16; 8];
            core::ptr::copy_nonoverlapping(q_ptr, qs.as_mut_ptr(), 8);
            _mm512_set_epi64(
                *IQ2XS_GRID.get_unchecked((qs[7] & 511) as usize) as i64,
                *IQ2XS_GRID.get_unchecked((qs[6] & 511) as usize) as i64,
                *IQ2XS_GRID.get_unchecked((qs[5] & 511) as usize) as i64,
                *IQ2XS_GRID.get_unchecked((qs[4] & 511) as usize) as i64,
                *IQ2XS_GRID.get_unchecked((qs[3] & 511) as usize) as i64,
                *IQ2XS_GRID.get_unchecked((qs[2] & 511) as usize) as i64,
                *IQ2XS_GRID.get_unchecked((qs[1] & 511) as usize) as i64,
                *IQ2XS_GRID.get_unchecked((qs[0] & 511) as usize) as i64,
            )
        };
        let s16 = _mm_srli_epi16(q128, 9);
        let lo7 = _mm_cvtsi128_si64(_mm_packus_epi16(s16, s16)) as u64;
        let mask64 = parity_signs_u64(lo7);
        let sc_lo = _mm256_load_si256(IQ2XS_SC8_LUT.get_unchecked((sc_pair & 0xff) as usize).0.as_ptr() as *const __m256i);
        let sc_hi = _mm256_load_si256(IQ2XS_SC8_LUT.get_unchecked((sc_pair >> 8) as usize).0.as_ptr() as *const __m256i);
        let sc = _mm512_inserti64x4(_mm512_castsi256_si512(sc_lo), sc_hi, 1);
        (g, mask64, sc)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,bmi2")]
    pub unsafe fn dot_iq2_xs_m1(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
        let nb = y.len();
        debug_assert_eq!(raw_w.len(), nb * 74);
        let zero = _mm512_setzero_si512();
        let w_ptr = raw_w.as_ptr();
        let mut sumf = 0.0f32;

        for i in 0..nb {
            let blk = w_ptr.add(i * 74);
            if i + 6 < nb {
                _mm_prefetch(w_ptr.add((i + 6) * 74) as *const i8, _MM_HINT_T0);
            }
            let d = f16_to_f32_hw((blk as *const u16).read_unaligned()) * y.get_unchecked(i).d * 0.125f32;
            let q8_ptr = y.get_unchecked(i).qs.as_ptr();
            let mut acc_i32 = zero;

            for p in 0..4 {
                let sc_pair = (blk.add(66 + p * 2) as *const u16).read_unaligned();
                let (w, s_mask, sc) = decode_iq2_xs_pair::<false>(blk.add(2 + p * 16) as *const u16, sc_pair);
                let q8 = _mm512_loadu_si512(q8_ptr.add(p * 64) as *const __m512i);
                let q8s = _mm512_mask_sub_epi8(q8, s_mask, zero, q8);
                let dp = _mm512_dpbusd_epi32(zero, w, q8s);
                acc_i32 = _mm512_add_epi32(acc_i32, _mm512_mullo_epi32(dp, sc));
            }
            sumf += d * (hsum_epi32(acc_i32) as f32);
        }
        sumf
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,bmi2")]
    pub unsafe fn matmul_iq2_xs_m1_2rows<const GATHER: bool>(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        y: &[BlockQ8K],
        out: *mut f32,
    ) {
        let nb = y.len();
        let zero = _mm512_setzero_si512();
        let mut r = row_start;
        while r + 1 < row_end {
            let r0 = mat_bytes.as_ptr().add(r * row_bytes);
            let r1 = mat_bytes.as_ptr().add((r + 1) * row_bytes);
            let mut sum0 = 0.0f32;
            let mut sum1 = 0.0f32;
            for i in 0..nb {
                let b0 = r0.add(i * 74);
                let b1 = r1.add(i * 74);
                if i + 6 < nb {
                    _mm_prefetch(r0.add((i + 6) * 74) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(r1.add((i + 6) * 74) as *const i8, _MM_HINT_T0);
                }
                let yd = y.get_unchecked(i).d * 0.125f32;
                let d0 = f16_to_f32_hw((b0 as *const u16).read_unaligned()) * yd;
                let d1 = f16_to_f32_hw((b1 as *const u16).read_unaligned()) * yd;
                let q8_ptr = y.get_unchecked(i).qs.as_ptr();
                let mut acc0 = zero;
                let mut acc1 = zero;

                for p in 0..4 {
                    let q8 = _mm512_loadu_si512(q8_ptr.add(p * 64) as *const __m512i);
                    let sc0 = (b0.add(66 + p * 2) as *const u16).read_unaligned();
                    let sc1 = (b1.add(66 + p * 2) as *const u16).read_unaligned();
                    let (w0, m0, s0) = decode_iq2_xs_pair::<GATHER>(b0.add(2 + p * 16) as *const u16, sc0);
                    let (w1, m1, s1) = decode_iq2_xs_pair::<GATHER>(b1.add(2 + p * 16) as *const u16, sc1);
                    let q8s0 = _mm512_mask_sub_epi8(q8, m0, zero, q8);
                    let q8s1 = _mm512_mask_sub_epi8(q8, m1, zero, q8);
                    let dp0 = _mm512_dpbusd_epi32(zero, w0, q8s0);
                    let dp1 = _mm512_dpbusd_epi32(zero, w1, q8s1);
                    acc0 = _mm512_add_epi32(acc0, _mm512_mullo_epi32(dp0, s0));
                    acc1 = _mm512_add_epi32(acc1, _mm512_mullo_epi32(dp1, s1));
                }
                sum0 += d0 * (hsum_epi32(acc0) as f32);
                sum1 += d1 * (hsum_epi32(acc1) as f32);
            }
            *out.add(r - row_start) = sum0;
            *out.add(r - row_start + 1) = sum1;
            r += 2;
        }
        while r < row_end {
            let row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
            *out.add(r - row_start) = dot_iq2_xs_m1(row, y);
            r += 1;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,bmi2")]
    pub unsafe fn dot_iq2_xs_mt(raw_w: &[u8], y_rows: &[&[BlockQ8K]], out: &mut [f32]) {
        let m_tok = y_rows.len();
        let nb = y_rows[0].len();
        let zero = _mm512_setzero_si512();
        let w_ptr = raw_w.as_ptr();
        let mut sumf = [0.0f32; 32];

        for i in 0..nb {
            let blk = w_ptr.add(i * 74);
            let wd = f16_to_f32_hw((blk as *const u16).read_unaligned()) * 0.125f32;
            let mut w_arr = [zero; 4];
            let mut m_arr = [0u64; 4];
            let mut s_arr = [zero; 4];
            for p in 0..4 {
                let sc_pair = (blk.add(66 + p * 2) as *const u16).read_unaligned();
                let (w, m, s) = decode_iq2_xs_pair::<false>(blk.add(2 + p * 16) as *const u16, sc_pair);
                w_arr[p] = w;
                m_arr[p] = m;
                s_arr[p] = s;
            }
            for t in 0..m_tok {
                let yb = y_rows.get_unchecked(t).get_unchecked(i);
                let q8_ptr = yb.qs.as_ptr();
                let mut acc = zero;
                for p in 0..4 {
                    let q8 = _mm512_loadu_si512(q8_ptr.add(p * 64) as *const __m512i);
                    let q8s = _mm512_mask_sub_epi8(q8, m_arr[p], zero, q8);
                    let dp = _mm512_dpbusd_epi32(zero, w_arr[p], q8s);
                    acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(dp, s_arr[p]));
                }
                sumf[t] += wd * yb.d * (hsum_epi32(acc) as f32);
            }
        }
        for t in 0..m_tok {
            *out.get_unchecked_mut(t) = sumf[t];
        }
    }

    #[inline(always)]
    unsafe fn iq1m_decode_pair<const GATHER: bool>(qs: *const u8, qh: *const u8, sc16: u16, p: usize) -> (__m512i, __m512i) {
        const ADD_POS_DELTA: i64 = 0x0202_0202_0202_0202;

        let qh32 = (qh.add(p * 4) as *const u32).read_unaligned();
        let w0 = if GATHER {
            let q_lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qs.add(p * 8) as *const __m128i));
            let h_dup = _mm256_shuffle_epi8(
                _mm256_set1_epi32(qh32 as i32),
                _mm256_setr_epi8(
                    0, -1, -1, -1, 0, -1, -1, -1, 1, -1, -1, -1, 1, -1, -1, -1,
                    2, -1, -1, -1, 2, -1, -1, -1, 3, -1, -1, -1, 3, -1, -1, -1,
                ),
            );
            let h_sh = _mm256_sllv_epi32(h_dup, _mm256_setr_epi32(8, 4, 8, 4, 8, 4, 8, 4));
            let idx8 = _mm256_or_si256(q_lo, _mm256_and_si256(h_sh, _mm256_set1_epi32(0x700)));
            _mm512_i32gather_epi64::<8>(idx8, IQ1S_GRID_8X8.as_ptr() as *const i64)
        } else {
            let q = (qs.add(p * 8) as *const u64).read_unaligned() as usize;
            let h0 = qh32 as usize;
            let h1 = (qh32 >> 8) as usize;
            let h2 = (qh32 >> 16) as usize;
            let h3 = (qh32 >> 24) as usize;

            let g0 = *IQ1S_GRID_8X8.get_unchecked((q & 0xff) | ((h0 << 8) & 0x700)) as i64;
            let g1 = *IQ1S_GRID_8X8.get_unchecked(((q >> 8) & 0xff) | ((h0 << 4) & 0x700)) as i64;
            let g2 = *IQ1S_GRID_8X8.get_unchecked(((q >> 16) & 0xff) | ((h1 << 8) & 0x700)) as i64;
            let g3 = *IQ1S_GRID_8X8.get_unchecked(((q >> 24) & 0xff) | ((h1 << 4) & 0x700)) as i64;
            let g4 = *IQ1S_GRID_8X8.get_unchecked(((q >> 32) & 0xff) | ((h2 << 8) & 0x700)) as i64;
            let g5 = *IQ1S_GRID_8X8.get_unchecked(((q >> 40) & 0xff) | ((h2 << 4) & 0x700)) as i64;
            let g6 = *IQ1S_GRID_8X8.get_unchecked(((q >> 48) & 0xff) | ((h3 << 8) & 0x700)) as i64;
            let g7 = *IQ1S_GRID_8X8.get_unchecked(((q >> 56) & 0xff) | ((h3 << 4) & 0x700)) as i64;

            _mm512_set_epi64(g7, g6, g5, g4, g3, g2, g1, g0)
        };
        // Extract the 8 delta bits (bits 3,7 of each qh byte). Bit==0 -> delta=+1 -> OR +2 into each weight byte.
        let delta_bits = _pext_u32(qh32, 0x8888_8888) as u8;
        let w = _mm512_mask_or_epi64(w0, !delta_bits, w0, _mm512_set1_epi64(ADD_POS_DELTA));

        let sc_lo = _mm256_load_si256(IQ1M_SC8_LUT.get_unchecked((sc16 & 63) as usize).0.as_ptr() as *const __m256i);
        let sc_hi = _mm256_load_si256(IQ1M_SC8_LUT.get_unchecked(((sc16 >> 6) & 63) as usize).0.as_ptr() as *const __m256i);
        let sc = _mm512_inserti64x4(_mm512_castsi256_si512(sc_lo), sc_hi, 1);
        (w, sc)
    }

    #[inline(always)]
    unsafe fn iq1m_bias_sc_vec(sc0: u16, sc1: u16, sc2: u16, sc3: u16) -> __m256i {
        _mm256_set_epi32(
            *IQ1M_SC2_I16_LUT.get_unchecked(((sc3 >> 6) & 63) as usize),
            *IQ1M_SC2_I16_LUT.get_unchecked((sc3 & 63) as usize),
            *IQ1M_SC2_I16_LUT.get_unchecked(((sc2 >> 6) & 63) as usize),
            *IQ1M_SC2_I16_LUT.get_unchecked((sc2 & 63) as usize),
            *IQ1M_SC2_I16_LUT.get_unchecked(((sc1 >> 6) & 63) as usize),
            *IQ1M_SC2_I16_LUT.get_unchecked((sc1 & 63) as usize),
            *IQ1M_SC2_I16_LUT.get_unchecked(((sc0 >> 6) & 63) as usize),
            *IQ1M_SC2_I16_LUT.get_unchecked((sc0 & 63) as usize),
        )
    }

    #[inline(always)]
    unsafe fn iq1m_bias_prod9_256(sc_v: __m256i, bsums: &[i16; 16]) -> __m256i {
        let bs_v = _mm256_loadu_si256(bsums.as_ptr() as *const __m256i);
        let prod = _mm256_madd_epi16(sc_v, bs_v);
        _mm256_add_epi32(prod, _mm256_slli_epi32(prod, 3))
    }

    #[inline(always)]
    unsafe fn hsum256_epi32(s256: __m256i) -> i32 {
        let s128 = _mm_add_epi32(_mm256_castsi256_si128(s256), _mm256_extracti128_si256(s256, 1));
        let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
        let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
        _mm_cvtsi128_si32(s32)
    }

    #[inline(always)]
    unsafe fn hsum256_4x_epi32(a0: __m256i, a1: __m256i, a2: __m256i, a3: __m256i) -> __m128i {
        let h01 = _mm256_hadd_epi32(a0, a1);
        let h23 = _mm256_hadd_epi32(a2, a3);
        let h0123 = _mm256_hadd_epi32(h01, h23);
        _mm_add_epi32(
            _mm256_castsi256_si128(h0123),
            _mm256_extracti128_si256(h0123, 1),
        )
    }

    #[inline(always)]
    unsafe fn fold512_to_256(v: __m512i) -> __m256i {
        _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1))
    }

    #[inline(always)]
    unsafe fn iq1m_bias_sum(sc0: u16, sc1: u16, sc2: u16, sc3: u16, bsums: &[i16; 16]) -> i32 {
        hsum256_epi32(iq1m_bias_prod9_256(iq1m_bias_sc_vec(sc0, sc1, sc2, sc3), bsums))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,bmi2")]
    pub unsafe fn dot_iq1_m_m1(raw_w: &[u8], y: &[BlockQ8K]) -> f32 {
        let nb = y.len();
        debug_assert_eq!(raw_w.len(), nb * 56);
        let zero = _mm512_setzero_si512();
        let w_ptr = raw_w.as_ptr();
        let mut sumf = 0.0f32;

        for i in 0..nb {
            let blk = w_ptr.add(i * 56);
            if i + 6 < nb {
                _mm_prefetch(w_ptr.add((i + 6) * 56) as *const i8, _MM_HINT_T0);
            }
            let sc_ptr = blk.add(48) as *const u16;
            let sc0 = sc_ptr.read_unaligned();
            let sc1 = sc_ptr.add(1).read_unaligned();
            let sc2 = sc_ptr.add(2).read_unaligned();
            let sc3 = sc_ptr.add(3).read_unaligned();
            let scale_u16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
            let yb = y.get_unchecked(i);
            let d = f16_to_f32_hw(scale_u16) * yb.d * IQ1M_DELTA;
            let qs = blk;
            let qh = blk.add(32);
            let q8_ptr = yb.qs.as_ptr();

            let (w0, sv0) = iq1m_decode_pair::<false>(qs, qh, sc0, 0);
            let dp0 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(q8_ptr as *const __m512i));
            let acc0 = _mm512_mullo_epi32(dp0, sv0);

            let (w1, sv1) = iq1m_decode_pair::<false>(qs, qh, sc1, 1);
            let dp1 = _mm512_dpbusd_epi32(zero, w1, _mm512_loadu_si512(q8_ptr.add(64) as *const __m512i));
            let acc1 = _mm512_add_epi32(acc0, _mm512_mullo_epi32(dp1, sv1));

            let (w2, sv2) = iq1m_decode_pair::<false>(qs, qh, sc2, 2);
            let dp2 = _mm512_dpbusd_epi32(zero, w2, _mm512_loadu_si512(q8_ptr.add(128) as *const __m512i));
            let acc2 = _mm512_add_epi32(acc1, _mm512_mullo_epi32(dp2, sv2));

            let (w3, sv3) = iq1m_decode_pair::<false>(qs, qh, sc3, 3);
            let dp3 = _mm512_dpbusd_epi32(zero, w3, _mm512_loadu_si512(q8_ptr.add(192) as *const __m512i));
            let acc3 = _mm512_add_epi32(acc2, _mm512_mullo_epi32(dp3, sv3));

            let total = hsum_epi32(acc3) - iq1m_bias_sum(sc0, sc1, sc2, sc3, &yb.bsums);
            sumf += d * (total as f32);
        }
        sumf
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,bmi2")]
    pub unsafe fn matmul_iq1_m_m1_2rows<const GATHER: bool>(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        y: &[BlockQ8K],
        out: *mut f32,
    ) {
        let nb = y.len();
        let zero = _mm512_setzero_si512();
        let mut r = row_start;
        while r + 1 < row_end {
            let r0 = mat_bytes.as_ptr().add(r * row_bytes);
            let r1 = mat_bytes.as_ptr().add((r + 1) * row_bytes);
            let mut sum0 = 0.0f32;
            let mut sum1 = 0.0f32;
            for i in 0..nb {
                let b0 = r0.add(i * 56);
                let b1 = r1.add(i * 56);
                if i + 6 < nb {
                    _mm_prefetch(r0.add((i + 6) * 56) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(r1.add((i + 6) * 56) as *const i8, _MM_HINT_T0);
                }
                let yb = y.get_unchecked(i);
                let yd = yb.d * IQ1M_DELTA;
                let q8_ptr = yb.qs.as_ptr();

                let s0p = b0.add(48) as *const u16;
                let s0 = [
                    s0p.read_unaligned(),
                    s0p.add(1).read_unaligned(),
                    s0p.add(2).read_unaligned(),
                    s0p.add(3).read_unaligned(),
                ];
                let su0 = (s0[0] >> 12) | ((s0[1] >> 8) & 0x00f0) | ((s0[2] >> 4) & 0x0f00) | (s0[3] & 0xf000);
                let d0 = f16_to_f32_hw(su0) * yd;

                let s1p = b1.add(48) as *const u16;
                let s1 = [
                    s1p.read_unaligned(),
                    s1p.add(1).read_unaligned(),
                    s1p.add(2).read_unaligned(),
                    s1p.add(3).read_unaligned(),
                ];
                let su1 = (s1[0] >> 12) | ((s1[1] >> 8) & 0x00f0) | ((s1[2] >> 4) & 0x0f00) | (s1[3] & 0xf000);
                let d1 = f16_to_f32_hw(su1) * yd;

                // Fully unrolled p=0..3 streaming 1 ZMM (64 i8) at a time for both rows -> zero ZMM spills.
                let q8_0 = _mm512_loadu_si512(q8_ptr as *const __m512i);
                let (w00, sv00) = iq1m_decode_pair::<GATHER>(b0, b0.add(32), s0[0], 0);
                let (w10, sv10) = iq1m_decode_pair::<GATHER>(b1, b1.add(32), s1[0], 0);
                let mut acc0 = _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w00, q8_0), sv00);
                let mut acc1 = _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w10, q8_0), sv10);

                let q8_1 = _mm512_loadu_si512(q8_ptr.add(64) as *const __m512i);
                let (w01, sv01) = iq1m_decode_pair::<GATHER>(b0, b0.add(32), s0[1], 1);
                let (w11, sv11) = iq1m_decode_pair::<GATHER>(b1, b1.add(32), s1[1], 1);
                acc0 = _mm512_add_epi32(acc0, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w01, q8_1), sv01));
                acc1 = _mm512_add_epi32(acc1, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w11, q8_1), sv11));

                let q8_2 = _mm512_loadu_si512(q8_ptr.add(128) as *const __m512i);
                let (w02, sv02) = iq1m_decode_pair::<GATHER>(b0, b0.add(32), s0[2], 2);
                let (w12, sv12) = iq1m_decode_pair::<GATHER>(b1, b1.add(32), s1[2], 2);
                acc0 = _mm512_add_epi32(acc0, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w02, q8_2), sv02));
                acc1 = _mm512_add_epi32(acc1, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w12, q8_2), sv12));

                let q8_3 = _mm512_loadu_si512(q8_ptr.add(192) as *const __m512i);
                let (w03, sv03) = iq1m_decode_pair::<GATHER>(b0, b0.add(32), s0[3], 3);
                let (w13, sv13) = iq1m_decode_pair::<GATHER>(b1, b1.add(32), s1[3], 3);
                acc0 = _mm512_add_epi32(acc0, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w03, q8_3), sv03));
                acc1 = _mm512_add_epi32(acc1, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w13, q8_3), sv13));
                let sc_v0 = iq1m_bias_sc_vec(s0[0], s0[1], s0[2], s0[3]);
                let sc_v1 = iq1m_bias_sc_vec(s1[0], s1[1], s1[2], s1[3]);
                let bs_v = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);
                let p0 = _mm256_madd_epi16(sc_v0, bs_v);
                let p1 = _mm256_madd_epi16(sc_v1, bs_v);
                let b0_256 = _mm256_add_epi32(p0, _mm256_slli_epi32(p0, 3));
                let b1_256 = _mm256_add_epi32(p1, _mm256_slli_epi32(p1, 3));
                let tot0 = hsum256_epi32(_mm256_sub_epi32(fold512_to_256(acc0), b0_256));
                let tot1 = hsum256_epi32(_mm256_sub_epi32(fold512_to_256(acc1), b1_256));
                sum0 += d0 * (tot0 as f32);
                sum1 += d1 * (tot1 as f32);
            }
            *out.add(r - row_start) = sum0;
            *out.add(r - row_start + 1) = sum1;
            r += 2;
        }
        while r < row_end {
            let row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
            *out.add(r - row_start) = dot_iq1_m_m1(row, y);
            r += 1;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,bmi2")]
    pub unsafe fn dot_iq1_m_mt(raw_w: &[u8], y_rows: &[&[BlockQ8K]], out: &mut [f32]) {
        let m_tok = y_rows.len();
        let nb = y_rows[0].len();
        let zero = _mm512_setzero_si512();
        let w_ptr = raw_w.as_ptr();
        let mut sumf = [0.0f32; 32];

        for i in 0..nb {
            let blk = w_ptr.add(i * 56);
            if i + 2 < nb {
                _mm_prefetch(w_ptr.add((i + 2) * 56) as *const i8, _MM_HINT_T0);
            }
            let sc_ptr = blk.add(48) as *const u16;
            let (sc0, sc1, sc2, sc3) = (sc_ptr.read_unaligned(), sc_ptr.add(1).read_unaligned(), sc_ptr.add(2).read_unaligned(), sc_ptr.add(3).read_unaligned());
            let scale_u16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
            let wd = f16_to_f32_hw(scale_u16) * IQ1M_DELTA;
            let qs = blk;
            let qh = blk.add(32);

            let (w0, s0) = iq1m_decode_pair::<false>(qs, qh, sc0, 0);
            let (w1, s1) = iq1m_decode_pair::<false>(qs, qh, sc1, 1);
            let (w2, s2) = iq1m_decode_pair::<false>(qs, qh, sc2, 2);
            let (w3, s3) = iq1m_decode_pair::<false>(qs, qh, sc3, 3);

            for t in 0..m_tok {
                let yb = y_rows.get_unchecked(t).get_unchecked(i);
                let q8_ptr = yb.qs.as_ptr();
                let dp0 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(q8_ptr as *const __m512i));
                let dp1 = _mm512_dpbusd_epi32(zero, w1, _mm512_loadu_si512(q8_ptr.add(64) as *const __m512i));
                let dp2 = _mm512_dpbusd_epi32(zero, w2, _mm512_loadu_si512(q8_ptr.add(128) as *const __m512i));
                let dp3 = _mm512_dpbusd_epi32(zero, w3, _mm512_loadu_si512(q8_ptr.add(192) as *const __m512i));
                let acc = _mm512_add_epi32(
                    _mm512_add_epi32(_mm512_mullo_epi32(dp0, s0), _mm512_mullo_epi32(dp1, s1)),
                    _mm512_add_epi32(_mm512_mullo_epi32(dp2, s2), _mm512_mullo_epi32(dp3, s3)),
                );
                let total = hsum_epi32(acc) - iq1m_bias_sum(sc0, sc1, sc2, sc3, &yb.bsums);
                sumf[t] += wd * yb.d * (total as f32);
            }
        }
        for t in 0..m_tok {
            *out.get_unchecked_mut(t) = sumf[t];
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,bmi2")]
    pub unsafe fn matmul_iq2_xxs_mt(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        y_rows: &[&[BlockQ8K]],
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        let m = y_rows.len();
        if m == 1 {
            matmul_iq2_xxs_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, *y_rows.get_unchecked(0), out_ptr.add(row_start));
            return;
        }
        let mut tmp = [0.0f32; 32];
        for r in row_start..row_end {
            let row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
            dot_iq2_xxs_mt(row, y_rows, &mut tmp[..m]);
            for t in 0..m {
                *out_ptr.add(t * out_stride + r) = tmp[t];
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,bmi2")]
    pub unsafe fn matmul_iq2_xs_mt(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        y_rows: &[&[BlockQ8K]],
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        let m = y_rows.len();
        if m == 1 {
            matmul_iq2_xs_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, *y_rows.get_unchecked(0), out_ptr.add(row_start));
            return;
        }
        let mut tmp = [0.0f32; 32];
        for r in row_start..row_end {
            let row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
            dot_iq2_xs_mt(row, y_rows, &mut tmp[..m]);
            for t in 0..m {
                *out_ptr.add(t * out_stride + r) = tmp[t];
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,bmi2")]
    pub unsafe fn matmul_iq1_m_mt(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        y_rows: &[&[BlockQ8K]],
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        let m = y_rows.len();
        if m == 1 {
            matmul_iq1_m_m1_2rows::<false>(mat_bytes, row_bytes, row_start, row_end, *y_rows.get_unchecked(0), out_ptr.add(row_start));
            return;
        }
        let mut tmp = [0.0f32; 32];
        for r in row_start..row_end {
            let row = &mat_bytes[r * row_bytes..(r + 1) * row_bytes];
            dot_iq1_m_mt(row, y_rows, &mut tmp[..m]);
            for t in 0..m {
                *out_ptr.add(t * out_stride + r) = tmp[t];
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,bmi2")]
    pub unsafe fn matmul_iq2_xxs_packed<const GATHER: bool>(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        packed: *const BlockQ8K,
        nb: usize,
        m_tok: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        let zero = _mm512_setzero_si512();
        let zero_ps = _mm256_setzero_ps();
        let mut sumf = [0.0f32; 32];
        for r in row_start..row_end {
            let w_ptr = mat_bytes.as_ptr().add(r * row_bytes);
            // Fixed-size YMM stores prevent LLVM from emitting `vzeroupper; call memset@GLIBC` or ZMM FP32!
            _mm256_storeu_ps(sumf.as_mut_ptr(), zero_ps);
            _mm256_storeu_ps(sumf.as_mut_ptr().add(8), zero_ps);
            _mm256_storeu_ps(sumf.as_mut_ptr().add(16), zero_ps);
            _mm256_storeu_ps(sumf.as_mut_ptr().add(24), zero_ps);
            for i in 0..nb {
                let blk = w_ptr.add(i * 66);
                if i + 4 < nb {
                    _mm_prefetch(w_ptr.add((i + 4) * 66) as *const i8, _MM_HINT_T0);
                }
                let wd = f16_to_f32_hw((blk as *const u16).read_unaligned()) * 0.125f32;
                let (w0, m0, s0) = decode_iq2_xxs_pair::<GATHER>(blk.add(2));
                let (w1, m1, s1) = decode_iq2_xxs_pair::<GATHER>(blk.add(18));
                let (w2, m2, s2) = decode_iq2_xxs_pair::<GATHER>(blk.add(34));
                let (w3, m3, s3) = decode_iq2_xxs_pair::<GATHER>(blk.add(50));

                let y_blk = packed.add(i * m_tok);
                let wd4 = _mm_set1_ps(wd);
                let mut t = 0usize;
                while t + 4 <= m_tok {
                    let eval1 = |yb: &BlockQ8K| -> __m256i {
                        let p0 = yb.qs.as_ptr();
                        let q0 = _mm512_loadu_si512(p0 as *const __m512i);
                        let q1 = _mm512_loadu_si512(p0.add(64) as *const __m512i);
                        let q2 = _mm512_loadu_si512(p0.add(128) as *const __m512i);
                        let q3 = _mm512_loadu_si512(p0.add(192) as *const __m512i);
                        let dp0 = _mm512_dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                        let dp1 = _mm512_dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                        let dp2 = _mm512_dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                        let dp3 = _mm512_dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                        let acc = _mm512_add_epi32(
                            _mm512_add_epi32(_mm512_mullo_epi32(dp0, s0), _mm512_mullo_epi32(dp1, s1)),
                            _mm512_add_epi32(_mm512_mullo_epi32(dp2, s2), _mm512_mullo_epi32(dp3, s3)),
                        );
                        fold512_to_256(acc)
                    };
                    let y0 = &*y_blk.add(t);
                    let y1 = &*y_blk.add(t + 1);
                    let y2 = &*y_blk.add(t + 2);
                    let y3 = &*y_blk.add(t + 3);
                    let a0 = eval1(y0);
                    let a1 = eval1(y1);
                    let a2 = eval1(y2);
                    let a3 = eval1(y3);
                    let s4 = hsum256_4x_epi32(a0, a1, a2, a3);
                    let d4 = _mm_set_ps(y3.d, y2.d, y1.d, y0.d);
                    let cur = _mm_loadu_ps(sumf.as_ptr().add(t));
                    let prod = _mm_mul_ps(_mm_mul_ps(wd4, d4), _mm_cvtepi32_ps(s4));
                    _mm_storeu_ps(sumf.as_mut_ptr().add(t), _mm_add_ps(cur, prod));
                    t += 4;
                }
                while t < m_tok {
                    let y0 = &*y_blk.add(t);
                    let p0 = y0.qs.as_ptr();
                    let q0 = _mm512_loadu_si512(p0 as *const __m512i);
                    let q1 = _mm512_loadu_si512(p0.add(64) as *const __m512i);
                    let q2 = _mm512_loadu_si512(p0.add(128) as *const __m512i);
                    let q3 = _mm512_loadu_si512(p0.add(192) as *const __m512i);
                    let dp0 = _mm512_dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                    let dp1 = _mm512_dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                    let dp2 = _mm512_dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                    let dp3 = _mm512_dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                    let acc = _mm512_add_epi32(
                        _mm512_add_epi32(_mm512_mullo_epi32(dp0, s0), _mm512_mullo_epi32(dp1, s1)),
                        _mm512_add_epi32(_mm512_mullo_epi32(dp2, s2), _mm512_mullo_epi32(dp3, s3)),
                    );
                    *sumf.get_unchecked_mut(t) += wd * y0.d * (hsum_epi32(acc) as f32);
                    t += 1;
                }
            }
            for t in 0..m_tok {
                *out_ptr.add(t * out_stride + r) = *sumf.get_unchecked(t);
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,bmi2")]
    pub unsafe fn matmul_iq2_xs_packed<const GATHER: bool>(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        packed: *const BlockQ8K,
        nb: usize,
        m_tok: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        let zero = _mm512_setzero_si512();
        let zero_ps = _mm256_setzero_ps();
        let mut sumf = [0.0f32; 32];
        for r in row_start..row_end {
            let w_ptr = mat_bytes.as_ptr().add(r * row_bytes);
            _mm256_storeu_ps(sumf.as_mut_ptr(), zero_ps);
            _mm256_storeu_ps(sumf.as_mut_ptr().add(8), zero_ps);
            _mm256_storeu_ps(sumf.as_mut_ptr().add(16), zero_ps);
            _mm256_storeu_ps(sumf.as_mut_ptr().add(24), zero_ps);
            for i in 0..nb {
                let blk = w_ptr.add(i * 74);
                if i + 4 < nb {
                    _mm_prefetch(w_ptr.add((i + 4) * 74) as *const i8, _MM_HINT_T0);
                }
                let wd = f16_to_f32_hw((blk as *const u16).read_unaligned()) * 0.125f32;
                let (w0, m0, s0) = decode_iq2_xs_pair::<GATHER>(blk.add(2) as *const u16, (blk.add(66) as *const u16).read_unaligned());
                let (w1, m1, s1) = decode_iq2_xs_pair::<GATHER>(blk.add(18) as *const u16, (blk.add(68) as *const u16).read_unaligned());
                let (w2, m2, s2) = decode_iq2_xs_pair::<GATHER>(blk.add(34) as *const u16, (blk.add(70) as *const u16).read_unaligned());
                let (w3, m3, s3) = decode_iq2_xs_pair::<GATHER>(blk.add(50) as *const u16, (blk.add(72) as *const u16).read_unaligned());

                let y_blk = packed.add(i * m_tok);
                let wd4 = _mm_set1_ps(wd);
                let mut t = 0usize;
                while t + 4 <= m_tok {
                    let eval1 = |yb: &BlockQ8K| -> __m256i {
                        let p0 = yb.qs.as_ptr();
                        let q0 = _mm512_loadu_si512(p0 as *const __m512i);
                        let q1 = _mm512_loadu_si512(p0.add(64) as *const __m512i);
                        let q2 = _mm512_loadu_si512(p0.add(128) as *const __m512i);
                        let q3 = _mm512_loadu_si512(p0.add(192) as *const __m512i);
                        let dp0 = _mm512_dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                        let dp1 = _mm512_dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                        let dp2 = _mm512_dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                        let dp3 = _mm512_dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                        let acc = _mm512_add_epi32(
                            _mm512_add_epi32(_mm512_mullo_epi32(dp0, s0), _mm512_mullo_epi32(dp1, s1)),
                            _mm512_add_epi32(_mm512_mullo_epi32(dp2, s2), _mm512_mullo_epi32(dp3, s3)),
                        );
                        fold512_to_256(acc)
                    };
                    let y0 = &*y_blk.add(t);
                    let y1 = &*y_blk.add(t + 1);
                    let y2 = &*y_blk.add(t + 2);
                    let y3 = &*y_blk.add(t + 3);
                    let a0 = eval1(y0);
                    let a1 = eval1(y1);
                    let a2 = eval1(y2);
                    let a3 = eval1(y3);
                    let s4 = hsum256_4x_epi32(a0, a1, a2, a3);
                    let d4 = _mm_set_ps(y3.d, y2.d, y1.d, y0.d);
                    let cur = _mm_loadu_ps(sumf.as_ptr().add(t));
                    let prod = _mm_mul_ps(_mm_mul_ps(wd4, d4), _mm_cvtepi32_ps(s4));
                    _mm_storeu_ps(sumf.as_mut_ptr().add(t), _mm_add_ps(cur, prod));
                    t += 4;
                }
                while t < m_tok {
                    let y0 = &*y_blk.add(t);
                    let p0 = y0.qs.as_ptr();
                    let q0 = _mm512_loadu_si512(p0 as *const __m512i);
                    let q1 = _mm512_loadu_si512(p0.add(64) as *const __m512i);
                    let q2 = _mm512_loadu_si512(p0.add(128) as *const __m512i);
                    let q3 = _mm512_loadu_si512(p0.add(192) as *const __m512i);
                    let dp0 = _mm512_dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                    let dp1 = _mm512_dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                    let dp2 = _mm512_dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                    let dp3 = _mm512_dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                    let acc = _mm512_add_epi32(
                        _mm512_add_epi32(_mm512_mullo_epi32(dp0, s0), _mm512_mullo_epi32(dp1, s1)),
                        _mm512_add_epi32(_mm512_mullo_epi32(dp2, s2), _mm512_mullo_epi32(dp3, s3)),
                    );
                    *sumf.get_unchecked_mut(t) += wd * y0.d * (hsum_epi32(acc) as f32);
                    t += 1;
                }
            }
            for t in 0..m_tok {
                *out_ptr.add(t * out_stride + r) = *sumf.get_unchecked(t);
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,bmi2")]
    pub unsafe fn matmul_iq1_m_packed<const GATHER: bool>(
        mat_bytes: &[u8],
        row_bytes: usize,
        row_start: usize,
        row_end: usize,
        packed: *const BlockQ8K,
        nb: usize,
        m_tok: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        let zero = _mm512_setzero_si512();
        let zero_ps = _mm256_setzero_ps();
        let mut sumf = [0.0f32; 32];
        for r in row_start..row_end {
            let w_ptr = mat_bytes.as_ptr().add(r * row_bytes);
            _mm256_storeu_ps(sumf.as_mut_ptr(), zero_ps);
            _mm256_storeu_ps(sumf.as_mut_ptr().add(8), zero_ps);
            _mm256_storeu_ps(sumf.as_mut_ptr().add(16), zero_ps);
            _mm256_storeu_ps(sumf.as_mut_ptr().add(24), zero_ps);
            for i in 0..nb {
                let blk = w_ptr.add(i * 56);
                if i + 4 < nb {
                    _mm_prefetch(w_ptr.add((i + 4) * 56) as *const i8, _MM_HINT_T0);
                }
                let sc_ptr = blk.add(48) as *const u16;
                let sc0 = sc_ptr.read_unaligned();
                let sc1 = sc_ptr.add(1).read_unaligned();
                let sc2 = sc_ptr.add(2).read_unaligned();
                let sc3 = sc_ptr.add(3).read_unaligned();
                let scale_u16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
                let wd = f16_to_f32_hw(scale_u16) * IQ1M_DELTA;
                let qs = blk;
                let qh = blk.add(32);

                let (w0, s0) = iq1m_decode_pair::<GATHER>(qs, qh, sc0, 0);
                let (w1, s1) = iq1m_decode_pair::<GATHER>(qs, qh, sc1, 1);
                let (w2, s2) = iq1m_decode_pair::<GATHER>(qs, qh, sc2, 2);
                let (w3, s3) = iq1m_decode_pair::<GATHER>(qs, qh, sc3, 3);
                let sc_v = iq1m_bias_sc_vec(sc0, sc1, sc2, sc3);

                let y_blk = packed.add(i * m_tok);
                let wd4 = _mm_set1_ps(wd);
                let mut t = 0usize;
                while t + 4 <= m_tok {
                    let eval1 = |yb: &BlockQ8K| -> __m256i {
                        let p0 = yb.qs.as_ptr();
                        let dp0 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(p0 as *const __m512i));
                        let dp1 = _mm512_dpbusd_epi32(zero, w1, _mm512_loadu_si512(p0.add(64) as *const __m512i));
                        let dp2 = _mm512_dpbusd_epi32(zero, w2, _mm512_loadu_si512(p0.add(128) as *const __m512i));
                        let dp3 = _mm512_dpbusd_epi32(zero, w3, _mm512_loadu_si512(p0.add(192) as *const __m512i));
                        let acc = _mm512_add_epi32(
                            _mm512_add_epi32(_mm512_mullo_epi32(dp0, s0), _mm512_mullo_epi32(dp1, s1)),
                            _mm512_add_epi32(_mm512_mullo_epi32(dp2, s2), _mm512_mullo_epi32(dp3, s3)),
                        );
                        _mm256_sub_epi32(fold512_to_256(acc), iq1m_bias_prod9_256(sc_v, &yb.bsums))
                    };
                    let y0 = &*y_blk.add(t);
                    let y1 = &*y_blk.add(t + 1);
                    let y2 = &*y_blk.add(t + 2);
                    let y3 = &*y_blk.add(t + 3);
                    let a0 = eval1(y0);
                    let a1 = eval1(y1);
                    let a2 = eval1(y2);
                    let a3 = eval1(y3);
                    let s4 = hsum256_4x_epi32(a0, a1, a2, a3);
                    let d4 = _mm_set_ps(y3.d, y2.d, y1.d, y0.d);
                    let cur = _mm_loadu_ps(sumf.as_ptr().add(t));
                    let prod = _mm_mul_ps(_mm_mul_ps(wd4, d4), _mm_cvtepi32_ps(s4));
                    _mm_storeu_ps(sumf.as_mut_ptr().add(t), _mm_add_ps(cur, prod));
                    t += 4;
                }
                while t < m_tok {
                    let y0 = &*y_blk.add(t);
                    let p0 = y0.qs.as_ptr();
                    let dp0 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(p0 as *const __m512i));
                    let dp1 = _mm512_dpbusd_epi32(zero, w1, _mm512_loadu_si512(p0.add(64) as *const __m512i));
                    let dp2 = _mm512_dpbusd_epi32(zero, w2, _mm512_loadu_si512(p0.add(128) as *const __m512i));
                    let dp3 = _mm512_dpbusd_epi32(zero, w3, _mm512_loadu_si512(p0.add(192) as *const __m512i));
                    let acc = _mm512_add_epi32(
                        _mm512_add_epi32(_mm512_mullo_epi32(dp0, s0), _mm512_mullo_epi32(dp1, s1)),
                        _mm512_add_epi32(_mm512_mullo_epi32(dp2, s2), _mm512_mullo_epi32(dp3, s3)),
                    );
                    let tot = hsum256_epi32(_mm256_sub_epi32(fold512_to_256(acc), iq1m_bias_prod9_256(sc_v, &y0.bsums)));
                    *sumf.get_unchecked_mut(t) += wd * y0.d * (tot as f32);
                    t += 1;
                }
            }
            for t in 0..m_tok {
                *out_ptr.add(t * out_stride + r) = *sumf.get_unchecked(t);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Compact `_R4` AVX-512 BW+VNNI Kernels (0 VBMI, 0 vpmulld, 0 ZMM FP32!)
    // -----------------------------------------------------------------------

    #[inline(always)]
    unsafe fn transpose4_ps(
        r0: __m128,
        r1: __m128,
        r2: __m128,
        r3: __m128,
    ) -> (__m128, __m128, __m128, __m128) {
        let t0 = _mm_unpacklo_ps(r0, r1);
        let t1 = _mm_unpackhi_ps(r0, r1);
        let t2 = _mm_unpacklo_ps(r2, r3);
        let t3 = _mm_unpackhi_ps(r2, r3);
        (
            _mm_movelh_ps(t0, t2),
            _mm_movehl_ps(t2, t0),
            _mm_movelh_ps(t1, t3),
            _mm_movehl_ps(t3, t1),
        )
    }

    #[inline(always)]
    unsafe fn store_r4_m1_slice(
        out: *mut f32,
        r_base: usize,
        row_start: usize,
        row_end: usize,
        v: __m128,
    ) {
        if r_base >= row_start && r_base + 4 <= row_end {
            _mm_storeu_ps(out.add(r_base - row_start), v);
        } else {
            // Explicit unrolled 4-lane stores avoid LLVM emitting `vzeroupper; call memcpy@GLIBC`!
            if r_base >= row_start && r_base < row_end {
                *out.add(r_base - row_start) = f32::from_bits(_mm_extract_ps::<0>(v) as u32);
            }
            if r_base + 1 >= row_start && r_base + 1 < row_end {
                *out.add(r_base + 1 - row_start) = f32::from_bits(_mm_extract_ps::<1>(v) as u32);
            }
            if r_base + 2 >= row_start && r_base + 2 < row_end {
                *out.add(r_base + 2 - row_start) = f32::from_bits(_mm_extract_ps::<2>(v) as u32);
            }
            if r_base + 3 >= row_start && r_base + 3 < row_end {
                *out.add(r_base + 3 - row_start) = f32::from_bits(_mm_extract_ps::<3>(v) as u32);
            }
        }
    }

    #[inline(always)]
    unsafe fn store_r4_row_group(
        out_ptr: *mut f32,
        out_stride: usize,
        t: usize,
        r_base: usize,
        row_start: usize,
        row_end: usize,
        v: __m128,
    ) {
        let base = out_ptr.add(t * out_stride);
        if r_base >= row_start && r_base + 4 <= row_end {
            _mm_storeu_ps(base.add(r_base), v);
        } else {
            if r_base >= row_start && r_base < row_end {
                *base.add(r_base) = f32::from_bits(_mm_extract_ps::<0>(v) as u32);
            }
            if r_base + 1 >= row_start && r_base + 1 < row_end {
                *base.add(r_base + 1) = f32::from_bits(_mm_extract_ps::<1>(v) as u32);
            }
            if r_base + 2 >= row_start && r_base + 2 < row_end {
                *base.add(r_base + 2) = f32::from_bits(_mm_extract_ps::<2>(v) as u32);
            }
            if r_base + 3 >= row_start && r_base + 3 < row_end {
                *base.add(r_base + 3) = f32::from_bits(_mm_extract_ps::<3>(v) as u32);
            }
        }
    }

    #[inline(always)]
    unsafe fn iq1m_r4_gather_pair<const GATHER: bool>(
        qs_p: *const u8,
        qh32: u32,
        qh_shuf: __m256i,
        sh_v: __m256i,
        m700: __m256i,
        add2: __m512i,
    ) -> __m512i {
        let w0 = if GATHER {
            let ql = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qs_p as *const __m128i));
            let hd = _mm256_shuffle_epi8(_mm256_set1_epi32(qh32 as i32), qh_shuf);
            let idx = _mm256_or_si256(ql, _mm256_and_si256(_mm256_sllv_epi32(hd, sh_v), m700));
            _mm512_i32gather_epi64::<8>(idx, IQ1S_GRID_8X8.as_ptr() as *const i64)
        } else {
            let q = (qs_p as *const u64).read_unaligned() as usize;
            let h0 = qh32 as usize;
            let h1 = (qh32 >> 8) as usize;
            let h2 = (qh32 >> 16) as usize;
            let h3 = (qh32 >> 24) as usize;
            _mm512_set_epi64(
                *IQ1S_GRID_8X8.get_unchecked(((q >> 56) & 0xff) | ((h3 << 4) & 0x700)) as i64,
                *IQ1S_GRID_8X8.get_unchecked(((q >> 48) & 0xff) | ((h3 << 8) & 0x700)) as i64,
                *IQ1S_GRID_8X8.get_unchecked(((q >> 40) & 0xff) | ((h2 << 4) & 0x700)) as i64,
                *IQ1S_GRID_8X8.get_unchecked(((q >> 32) & 0xff) | ((h2 << 8) & 0x700)) as i64,
                *IQ1S_GRID_8X8.get_unchecked(((q >> 24) & 0xff) | ((h1 << 4) & 0x700)) as i64,
                *IQ1S_GRID_8X8.get_unchecked(((q >> 16) & 0xff) | ((h1 << 8) & 0x700)) as i64,
                *IQ1S_GRID_8X8.get_unchecked(((q >> 8) & 0xff) | ((h0 << 4) & 0x700)) as i64,
                *IQ1S_GRID_8X8.get_unchecked((q & 0xff) | ((h0 << 8) & 0x700)) as i64,
            )
        };
        let pos_delta = (!_pext_u32(qh32, 0x8888_8888)) as u8;
        _mm512_mask_or_epi64(w0, pos_delta, w0, add2)
    }

    #[inline(always)]
    unsafe fn iq2xxs_r4_gather8<const GATHER: bool>(gidx_p: *const u8) -> __m512i {
        if GATHER {
            let idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64(gidx_p as *const __m128i));
            _mm512_i32gather_epi64::<8>(idx, IQ2XXS_GRID.as_ptr() as *const i64)
        } else {
            let g = (gidx_p as *const [u8; 8]).read_unaligned();
            _mm512_set_epi64(
                *IQ2XXS_GRID.get_unchecked(g[7] as usize) as i64,
                *IQ2XXS_GRID.get_unchecked(g[6] as usize) as i64,
                *IQ2XXS_GRID.get_unchecked(g[5] as usize) as i64,
                *IQ2XXS_GRID.get_unchecked(g[4] as usize) as i64,
                *IQ2XXS_GRID.get_unchecked(g[3] as usize) as i64,
                *IQ2XXS_GRID.get_unchecked(g[2] as usize) as i64,
                *IQ2XXS_GRID.get_unchecked(g[1] as usize) as i64,
                *IQ2XXS_GRID.get_unchecked(g[0] as usize) as i64,
            )
        }
    }

    #[inline(always)]
    unsafe fn iq2xs_r4_gather8<const GATHER: bool>(
        idx_lo_p: *const u8,
        hi_mask: u8,
        b256: __m256i,
    ) -> __m512i {
        if GATHER {
            let lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64(idx_lo_p as *const __m128i));
            let idx = _mm256_mask_or_epi32(lo, hi_mask, lo, b256);
            _mm512_i32gather_epi64::<8>(idx, IQ2XS_GRID.as_ptr() as *const i64)
        } else {
            let g = (idx_lo_p as *const [u8; 8]).read_unaligned();
            let hm = hi_mask as usize;
            _mm512_set_epi64(
                *IQ2XS_GRID.get_unchecked((g[7] as usize) | (((hm >> 7) & 1) << 8)) as i64,
                *IQ2XS_GRID.get_unchecked((g[6] as usize) | (((hm >> 6) & 1) << 8)) as i64,
                *IQ2XS_GRID.get_unchecked((g[5] as usize) | (((hm >> 5) & 1) << 8)) as i64,
                *IQ2XS_GRID.get_unchecked((g[4] as usize) | (((hm >> 4) & 1) << 8)) as i64,
                *IQ2XS_GRID.get_unchecked((g[3] as usize) | (((hm >> 3) & 1) << 8)) as i64,
                *IQ2XS_GRID.get_unchecked((g[2] as usize) | (((hm >> 2) & 1) << 8)) as i64,
                *IQ2XS_GRID.get_unchecked((g[1] as usize) | (((hm >> 1) & 1) << 8)) as i64,
                *IQ2XS_GRID.get_unchecked((g[0] as usize) | ((hm & 1) << 8)) as i64,
            )
        }
    }

    /// Compact `IQ1_M_R4` `M == 1` kernel (`232 B/4r`, `packs_epi32` + `vpmaddwd`, 0 `vpmulld`, 0 ZMM FP32).
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    pub unsafe fn matmul_iq1_m_r4_m1<const GATHER: bool>(
        mat: *const BlockIq1MR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        y: *const BlockQ8K,
        out_at_r0: *mut f32,
    ) {
        let zero = _mm512_setzero_si512();
        let add2 = _mm512_set1_epi64(0x0202_0202_0202_0202_i64);
        let m_lo4 = _mm_set1_epi8(0x0f);
        let shuf_sc = _mm256_setr_epi8(
            0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5,
            2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
        );
        let qh_shuf = _mm256_setr_epi8(
            0, -1, -1, -1, 0, -1, -1, -1, 1, -1, -1, -1, 1, -1, -1, -1,
            2, -1, -1, -1, 2, -1, -1, -1, 3, -1, -1, -1, 3, -1, -1, -1,
        );
        let sh_v = _mm256_setr_epi32(8, 4, 8, 4, 8, 4, 8, 4);
        let m700 = _mm256_set1_epi32(0x700);

        let rg_start = row_start / 4;
        let rg_end = (row_end + 3) / 4;
        for rg in rg_start..rg_end {
            let r_base = rg * 4;
            let g = mat.add(rg * nb);
            let mut sum4 = _mm_setzero_ps();
            for i in 0..nb {
                let b = &*g.add(i);
                if i + 3 < nb {
                    let pf = g.add(i + 3) as *const i8;
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf.add(64), _MM_HINT_T0);
                    _mm_prefetch(pf.add(128), _MM_HINT_T0);
                    _mm_prefetch(pf.add(192), _MM_HINT_T0);
                }
                let yb = &*y.add(i);
                let qp = yb.qs.as_ptr();
                let q0 = _mm512_loadu_si512(qp as *const __m512i);
                let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                let bs = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);

                let eval_k = |k: usize| -> __m256i {
                    let sc_raw = _mm_loadl_epi64(b.sc4[k].as_ptr() as *const __m128i);
                    let sc16_b = _mm_unpacklo_epi8(
                        _mm_and_si128(sc_raw, m_lo4),
                        _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                    );
                    let pr = _mm256_madd_epi16(_mm256_cvtepu8_epi16(sc16_b), bs);
                    let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
                    let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(sc16_b),
                        shuf_sc,
                    ));
                    let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                        shuf_sc,
                    ));

                    let qs_p = b.qs[k].as_ptr();
                    let qh_p = b.qh[k].as_ptr();
                    let w0 = iq1m_r4_gather_pair::<GATHER>(qs_p, (qh_p as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                    let dp0 = _mm512_dpbusd_epi32(zero, w0, q0);
                    let w1 = iq1m_r4_gather_pair::<GATHER>(qs_p.add(8), (qh_p.add(4) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                    let dp1 = _mm512_dpbusd_epi32(zero, w1, q1);
                    let w2 = iq1m_r4_gather_pair::<GATHER>(qs_p.add(16), (qh_p.add(8) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                    let dp2 = _mm512_dpbusd_epi32(zero, w2, q2);
                    let w3 = iq1m_r4_gather_pair::<GATHER>(qs_p.add(24), (qh_p.add(12) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                    let dp3 = _mm512_dpbusd_epi32(zero, w3, q3);

                    let az = _mm512_add_epi32(
                        _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                        _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                    );
                    _mm256_sub_epi32(fold512_to_256(az), bias)
                };
                let a0 = eval_k(0);
                let a1 = eval_k(1);
                let a2 = eval_k(2);
                let a3 = eval_k(3);
                let tot4 = hsum256_4x_epi32(a0, a1, a2, a3);
                let d4 = _mm_mul_ps(
                    _mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i)),
                    _mm_set1_ps(yb.d * IQ1M_DELTA),
                );
                sum4 = _mm_fmadd_ps(d4, _mm_cvtepi32_ps(tot4), sum4);
            }
            store_r4_m1_slice(out_at_r0, r_base, row_start, row_end, sum4);
        }
    }

    /// Compact `IQ1_M_R4` multi-token (`M = 2..=8`) 0-spill 4-token-transpose kernel:
    /// decodes each row `k` once for all `M` tokens, reduces 4 tokens at a time via `hsum256_4x`,
    /// and transposes 4×4 in XMM registers after the `nb` loop (fits in DSB uop cache, 0 ZMM spills!).
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    pub unsafe fn matmul_iq1_m_r4_mt<const M: usize, const GATHER: bool>(
        mat: *const BlockIq1MR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        yp: *const BlockQ8K,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        let zero = _mm512_setzero_si512();
        let zero256 = _mm256_setzero_si256();
        let add2 = _mm512_set1_epi64(0x0202_0202_0202_0202_i64);
        let m_lo4 = _mm_set1_epi8(0x0f);
        let shuf_sc = _mm256_setr_epi8(
            0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5,
            2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
        );
        let qh_shuf = _mm256_setr_epi8(
            0, -1, -1, -1, 0, -1, -1, -1, 1, -1, -1, -1, 1, -1, -1, -1,
            2, -1, -1, -1, 2, -1, -1, -1, 3, -1, -1, -1, 3, -1, -1, -1,
        );
        let sh_v = _mm256_setr_epi32(8, 4, 8, 4, 8, 4, 8, 4);
        let m700 = _mm256_set1_epi32(0x700);
        let v_delta = _mm_set1_ps(IQ1M_DELTA);

        let rg_start = row_start / 4;
        let rg_end = (row_end + 3) / 4;
        for rg in rg_start..rg_end {
            let r_base = rg * 4;
            let g = mat.add(rg * nb);
            let mut sum_lo = [_mm_setzero_ps(); 4];
            let mut sum_hi = [_mm_setzero_ps(); 4];
            for i in 0..nb {
                let b = &*g.add(i);
                if i + 3 < nb {
                    let pf = g.add(i + 3) as *const i8;
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf.add(64), _MM_HINT_T0);
                    _mm_prefetch(pf.add(128), _MM_HINT_T0);
                    _mm_prefetch(pf.add(192), _MM_HINT_T0);
                }
                let yb = yp.add(i * M);
                let d_lo = _mm_set_ps(
                    if M > 3 { (*yb.add(3)).d } else { 0.0 },
                    if M > 2 { (*yb.add(2)).d } else { 0.0 },
                    (*yb.add(1)).d,
                    (*yb).d,
                );
                let d_hi = if M > 4 {
                    _mm_set_ps(
                        if M > 7 { (*yb.add(7)).d } else { 0.0 },
                        if M > 6 { (*yb.add(6)).d } else { 0.0 },
                        if M > 5 { (*yb.add(5)).d } else { 0.0 },
                        (*yb.add(4)).d,
                    )
                } else {
                    _mm_setzero_ps()
                };
                let wd4 = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i)), v_delta);
                let wd_k_arr = [
                    _mm_shuffle_ps(wd4, wd4, 0x00),
                    _mm_shuffle_ps(wd4, wd4, 0x55),
                    _mm_shuffle_ps(wd4, wd4, 0xaa),
                    _mm_shuffle_ps(wd4, wd4, 0xff),
                ];

                for k in 0..4 {
                    // For M >= 3, keep `yb_k` anchored inside `for k in 0..4` so LLVM LICM does
                    // not hoist `M * 4` ZMM activation loads out of `k` and spill to the stack.
                    // For M == 2, `2 * 4` ZMMs fit cleanly in registers across `k = 0..4`.
                    let mut yb_k = yb;
                    if M >= 3 {
                        core::arch::asm!("/* {0} */", inout(reg) yb_k, options(nomem, nostack, preserves_flags));
                    }
                    let sc_raw = _mm_loadl_epi64(b.sc4[k].as_ptr() as *const __m128i);
                    let sc16_b = _mm_unpacklo_epi8(
                        _mm_and_si128(sc_raw, m_lo4),
                        _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                    );
                    let sc16_w = _mm256_cvtepu8_epi16(sc16_b);
                    let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(sc16_b),
                        shuf_sc,
                    ));
                    let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                        shuf_sc,
                    ));
                    let qs_p = b.qs[k].as_ptr();
                    let qh_p = b.qh[k].as_ptr();
                    let w0 = iq1m_r4_gather_pair::<GATHER>(qs_p, (qh_p as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                    let w1 = iq1m_r4_gather_pair::<GATHER>(qs_p.add(8), (qh_p.add(4) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                    let w2 = iq1m_r4_gather_pair::<GATHER>(qs_p.add(16), (qh_p.add(8) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                    let w3 = iq1m_r4_gather_pair::<GATHER>(qs_p.add(24), (qh_p.add(12) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);

                    let eval_t = |t: usize| -> __m256i {
                        let yt = &*yb_k.add(t);
                        let pr = _mm256_madd_epi16(sc16_w, _mm256_loadu_si256(yt.bsums.as_ptr() as *const __m256i));
                        let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
                        let qp = yt.qs.as_ptr();
                        let dp0 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(qp as *const __m512i));
                        let dp1 = _mm512_dpbusd_epi32(zero, w1, _mm512_loadu_si512(qp.add(64) as *const __m512i));
                        let dp2 = _mm512_dpbusd_epi32(zero, w2, _mm512_loadu_si512(qp.add(128) as *const __m512i));
                        let dp3 = _mm512_dpbusd_epi32(zero, w3, _mm512_loadu_si512(qp.add(192) as *const __m512i));
                        let az = _mm512_add_epi32(
                            _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                            _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                        );
                        _mm256_sub_epi32(fold512_to_256(az), bias)
                    };

                    let wd_k = wd_k_arr[k];
                    let t0 = eval_t(0);
                    let t1 = eval_t(1);
                    let t2 = if M > 2 { eval_t(2) } else { zero256 };
                    let t3 = if M > 3 { eval_t(3) } else { zero256 };
                    let tot_lo = hsum256_4x_epi32(t0, t1, t2, t3);
                    sum_lo[k] = _mm_fmadd_ps(_mm_mul_ps(wd_k, d_lo), _mm_cvtepi32_ps(tot_lo), sum_lo[k]);

                    if M > 4 {
                        let t4 = eval_t(4);
                        let t5 = if M > 5 { eval_t(5) } else { zero256 };
                        let t6 = if M > 6 { eval_t(6) } else { zero256 };
                        let t7 = if M > 7 { eval_t(7) } else { zero256 };
                        let tot_hi = hsum256_4x_epi32(t4, t5, t6, t7);
                        sum_hi[k] = _mm_fmadd_ps(_mm_mul_ps(wd_k, d_hi), _mm_cvtepi32_ps(tot_hi), sum_hi[k]);
                    }
                }
            }
            let (c0, c1, c2, c3) = transpose4_ps(sum_lo[0], sum_lo[1], sum_lo[2], sum_lo[3]);
            store_r4_row_group(out_ptr, out_stride, 0, r_base, row_start, row_end, c0);
            store_r4_row_group(out_ptr, out_stride, 1, r_base, row_start, row_end, c1);
            if M > 2 {
                store_r4_row_group(out_ptr, out_stride, 2, r_base, row_start, row_end, c2);
            }
            if M > 3 {
                store_r4_row_group(out_ptr, out_stride, 3, r_base, row_start, row_end, c3);
            }
            if M > 4 {
                let (c4, c5, c6, c7) = transpose4_ps(sum_hi[0], sum_hi[1], sum_hi[2], sum_hi[3]);
                store_r4_row_group(out_ptr, out_stride, 4, r_base, row_start, row_end, c4);
                if M > 5 {
                    store_r4_row_group(out_ptr, out_stride, 5, r_base, row_start, row_end, c5);
                }
                if M > 6 {
                    store_r4_row_group(out_ptr, out_stride, 6, r_base, row_start, row_end, c6);
                }
                if M > 7 {
                    store_r4_row_group(out_ptr, out_stride, 7, r_base, row_start, row_end, c7);
                }
            }
        }
    }

    /// Compact `IQ1_M_R4` general multi-token (`M = 9..=32`) kernel decoding weights once across all `M`.
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    pub unsafe fn matmul_iq1_m_r4_general<const GATHER: bool>(
        mat: *const BlockIq1MR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        yp: *const BlockQ8K,
        m_tok: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        let zero = _mm512_setzero_si512();
        let zero_ps = _mm256_setzero_ps();
        let add2 = _mm512_set1_epi64(0x0202_0202_0202_0202_i64);
        let m_lo4 = _mm_set1_epi8(0x0f);
        let shuf_sc = _mm256_setr_epi8(
            0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5,
            2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
        );
        let qh_shuf = _mm256_setr_epi8(
            0, -1, -1, -1, 0, -1, -1, -1, 1, -1, -1, -1, 1, -1, -1, -1,
            2, -1, -1, -1, 2, -1, -1, -1, 3, -1, -1, -1, 3, -1, -1, -1,
        );
        let sh_v = _mm256_setr_epi32(8, 4, 8, 4, 8, 4, 8, 4);
        let m700 = _mm256_set1_epi32(0x700);

        let rg_start = row_start / 4;
        let rg_end = (row_end + 3) / 4;
        let mut sum = [[0.0f32; 32]; 4];
        for rg in rg_start..rg_end {
            let r_base = rg * 4;
            let k0 = row_start.saturating_sub(r_base);
            let k1 = (row_end - r_base).min(4);
            let g = mat.add(rg * nb);
            for k in 0..4 {
                let p = sum[k].as_mut_ptr();
                _mm256_storeu_ps(p, zero_ps);
                _mm256_storeu_ps(p.add(8), zero_ps);
                _mm256_storeu_ps(p.add(16), zero_ps);
                _mm256_storeu_ps(p.add(24), zero_ps);
            }
            for i in 0..nb {
                let b = &*g.add(i);
                if i + 3 < nb {
                    let pf = g.add(i + 3) as *const i8;
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf.add(64), _MM_HINT_T0);
                    _mm_prefetch(pf.add(128), _MM_HINT_T0);
                    _mm_prefetch(pf.add(192), _MM_HINT_T0);
                }
                let yb = yp.add(i * m_tok);
                for k in k0..k1 {
                    let mut yb_k = yb;
                    core::arch::asm!("/* {0} */", inout(reg) yb_k, options(nomem, nostack, preserves_flags));
                    let wd = f16_to_f32_hw(b.d[k]) * IQ1M_DELTA;
                    let wd4 = _mm_set1_ps(wd);
                    let sc_raw = _mm_loadl_epi64(b.sc4[k].as_ptr() as *const __m128i);
                    let sc16_b = _mm_unpacklo_epi8(
                        _mm_and_si128(sc_raw, m_lo4),
                        _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                    );
                    let sc16_w = _mm256_cvtepu8_epi16(sc16_b);
                    let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(sc16_b),
                        shuf_sc,
                    ));
                    let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                        shuf_sc,
                    ));
                    let qs_p = b.qs[k].as_ptr();
                    let qh_p = b.qh[k].as_ptr();
                    let w0 = iq1m_r4_gather_pair::<GATHER>(qs_p, (qh_p as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                    let w1 = iq1m_r4_gather_pair::<GATHER>(qs_p.add(8), (qh_p.add(4) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                    let w2 = iq1m_r4_gather_pair::<GATHER>(qs_p.add(16), (qh_p.add(8) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);
                    let w3 = iq1m_r4_gather_pair::<GATHER>(qs_p.add(24), (qh_p.add(12) as *const u32).read_unaligned(), qh_shuf, sh_v, m700, add2);

                    let eval1 = |yt: &BlockQ8K| -> __m256i {
                        let pr = _mm256_madd_epi16(sc16_w, _mm256_loadu_si256(yt.bsums.as_ptr() as *const __m256i));
                        let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
                        let qp = yt.qs.as_ptr();
                        let dp0 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(qp as *const __m512i));
                        let dp1 = _mm512_dpbusd_epi32(zero, w1, _mm512_loadu_si512(qp.add(64) as *const __m512i));
                        let dp2 = _mm512_dpbusd_epi32(zero, w2, _mm512_loadu_si512(qp.add(128) as *const __m512i));
                        let dp3 = _mm512_dpbusd_epi32(zero, w3, _mm512_loadu_si512(qp.add(192) as *const __m512i));
                        let az = _mm512_add_epi32(
                            _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                            _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                        );
                        _mm256_sub_epi32(fold512_to_256(az), bias)
                    };

                    let mut t = 0usize;
                    while t + 4 <= m_tok {
                        let y0 = &*yb_k.add(t);
                        let y1 = &*yb_k.add(t + 1);
                        let y2 = &*yb_k.add(t + 2);
                        let y3 = &*yb_k.add(t + 3);
                        let tot4 = hsum256_4x_epi32(eval1(y0), eval1(y1), eval1(y2), eval1(y3));
                        let d4 = _mm_set_ps(y3.d, y2.d, y1.d, y0.d);
                        let cur = _mm_loadu_ps(sum[k].as_ptr().add(t));
                        _mm_storeu_ps(
                            sum[k].as_mut_ptr().add(t),
                            _mm_fmadd_ps(_mm_mul_ps(wd4, d4), _mm_cvtepi32_ps(tot4), cur),
                        );
                        t += 4;
                    }
                    while t < m_tok {
                        let y0 = &*yb_k.add(t);
                        let tot = hsum256_epi32(eval1(y0));
                        let cur = *sum[k].get_unchecked(t);
                        *sum[k].get_unchecked_mut(t) = (wd * y0.d).mul_add(tot as f32, cur);
                        t += 1;
                    }
                }
            }
            for t in 0..m_tok {
                for k in k0..k1 {
                    *out_ptr.add(t * out_stride + r_base + k) = *sum[k].get_unchecked(t);
                }
            }
        }
    }

    #[inline(always)]
    pub unsafe fn dispatch_iq1_m_r4<const GATHER: bool>(
        mat: *const BlockIq1MR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        packed: *const BlockQ8K,
        m: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        match m {
            1 => matmul_iq1_m_r4_m1::<GATHER>(mat, nb, row_start, row_end, packed, out_ptr.add(row_start)),
            2 => matmul_iq1_m_r4_mt::<2, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            3 => matmul_iq1_m_r4_mt::<3, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            4 => matmul_iq1_m_r4_mt::<4, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            5 => matmul_iq1_m_r4_mt::<5, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            6 => matmul_iq1_m_r4_mt::<6, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            7 => matmul_iq1_m_r4_mt::<7, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            8 => matmul_iq1_m_r4_mt::<8, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            _ => matmul_iq1_m_r4_general::<GATHER>(mat, nb, row_start, row_end, packed, m, out_ptr, out_stride),
        }
    }

    /// Zero-LUT `IQ1_M_R4_NOLUT` `M == 1` kernel (`312 B/4r`, 1 × 64B load -> 4 quarters,
    /// `packs_epi32` + `vpmaddwd`, 0 LUT, 0 gather, 0 VBMI, 0 `vpmulld`, 0 ZMM FP32).
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    pub unsafe fn matmul_iq1_m_r4_nolut_m1(
        mat: *const BlockIq1MR4Nolut,
        nb: usize,
        row_start: usize,
        row_end: usize,
        y: *const BlockQ8K,
        out_at_r0: *mut f32,
    ) {
        let zero = _mm512_setzero_si512();
        let m_18 = _mm512_set1_epi8(0x18);
        let add2 = _mm512_set1_epi64(0x0202_0202_0202_0202_i64);
        let m_lo4 = _mm_set1_epi8(0x0f);
        let shuf_sc = _mm256_setr_epi8(
            0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5,
            2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
        );

        let rg_start = row_start / 4;
        let rg_end = (row_end + 3) / 4;
        for rg in rg_start..rg_end {
            let r_base = rg * 4;
            let g = mat.add(rg * nb);
            let mut sum4 = _mm_setzero_ps();
            for i in 0..nb {
                let b = &*g.add(i);
                if i + 3 < nb {
                    let pf = g.add(i + 3) as *const i8;
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf.add(64), _MM_HINT_T0);
                    _mm_prefetch(pf.add(128), _MM_HINT_T0);
                    _mm_prefetch(pf.add(192), _MM_HINT_T0);
                    _mm_prefetch(pf.add(256), _MM_HINT_T0);
                }
                let yb = &*y.add(i);
                let qp = yb.qs.as_ptr();
                let q0 = _mm512_loadu_si512(qp as *const __m512i);
                let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                let bs = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);

                let eval_k = |k: usize| -> __m256i {
                    let sc_raw = _mm_loadl_epi64(b.sc4[k].as_ptr() as *const __m128i);
                    let sc16_b = _mm_unpacklo_epi8(
                        _mm_and_si128(sc_raw, m_lo4),
                        _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                    );
                    let pr = _mm256_madd_epi16(_mm256_cvtepu8_epi16(sc16_b), bs);
                    let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
                    let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(sc16_b),
                        shuf_sc,
                    ));
                    let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                        shuf_sc,
                    ));

                    let q_all = _mm512_loadu_si512(b.q2[k].as_ptr() as *const __m512i);
                    let pd = b.pos_delta[k];

                    let w0_b = _mm512_and_si512(_mm512_slli_epi16(q_all, 3), m_18);
                    let w0 = _mm512_mask_or_epi64(w0_b, pd[0], w0_b, add2);
                    let dp0 = _mm512_dpbusd_epi32(zero, w0, q0);

                    let w1_b = _mm512_and_si512(_mm512_slli_epi16(q_all, 1), m_18);
                    let w1 = _mm512_mask_or_epi64(w1_b, pd[1], w1_b, add2);
                    let dp1 = _mm512_dpbusd_epi32(zero, w1, q1);

                    let w2_b = _mm512_and_si512(_mm512_srli_epi16(q_all, 1), m_18);
                    let w2 = _mm512_mask_or_epi64(w2_b, pd[2], w2_b, add2);
                    let dp2 = _mm512_dpbusd_epi32(zero, w2, q2);

                    let w3_b = _mm512_and_si512(_mm512_srli_epi16(q_all, 3), m_18);
                    let w3 = _mm512_mask_or_epi64(w3_b, pd[3], w3_b, add2);
                    let dp3 = _mm512_dpbusd_epi32(zero, w3, q3);

                    let az = _mm512_add_epi32(
                        _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                        _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                    );
                    _mm256_sub_epi32(fold512_to_256(az), bias)
                };
                let a0 = eval_k(0);
                let a1 = eval_k(1);
                let a2 = eval_k(2);
                let a3 = eval_k(3);
                let tot4 = hsum256_4x_epi32(a0, a1, a2, a3);
                let d4 = _mm_mul_ps(
                    _mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i)),
                    _mm_set1_ps(yb.d * IQ1M_DELTA),
                );
                sum4 = _mm_fmadd_ps(d4, _mm_cvtepi32_ps(tot4), sum4);
            }
            store_r4_m1_slice(out_at_r0, r_base, row_start, row_end, sum4);
        }
    }

    /// Zero-LUT `IQ1_M_R4_NOLUT` multi-token (`M = 2..=8`) 0-spill 4-token-transpose kernel.
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    pub unsafe fn matmul_iq1_m_r4_nolut_mt<const M: usize>(
        mat: *const BlockIq1MR4Nolut,
        nb: usize,
        row_start: usize,
        row_end: usize,
        yp: *const BlockQ8K,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        let zero = _mm512_setzero_si512();
        let zero256 = _mm256_setzero_si256();
        let m_18 = _mm512_set1_epi8(0x18);
        let add2 = _mm512_set1_epi64(0x0202_0202_0202_0202_i64);
        let m_lo4 = _mm_set1_epi8(0x0f);
        let shuf_sc = _mm256_setr_epi8(
            0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5,
            2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
        );
        let v_delta = _mm_set1_ps(IQ1M_DELTA);

        let rg_start = row_start / 4;
        let rg_end = (row_end + 3) / 4;
        for rg in rg_start..rg_end {
            let r_base = rg * 4;
            let g = mat.add(rg * nb);
            let mut sum_lo = [_mm_setzero_ps(); 4];
            let mut sum_hi = [_mm_setzero_ps(); 4];
            for i in 0..nb {
                let b = &*g.add(i);
                if i + 3 < nb {
                    let pf = g.add(i + 3) as *const i8;
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf.add(64), _MM_HINT_T0);
                    _mm_prefetch(pf.add(128), _MM_HINT_T0);
                    _mm_prefetch(pf.add(192), _MM_HINT_T0);
                    _mm_prefetch(pf.add(256), _MM_HINT_T0);
                }
                let yb = yp.add(i * M);
                let d_lo = _mm_set_ps(
                    if M > 3 { (*yb.add(3)).d } else { 0.0 },
                    if M > 2 { (*yb.add(2)).d } else { 0.0 },
                    (*yb.add(1)).d,
                    (*yb).d,
                );
                let d_hi = if M > 4 {
                    _mm_set_ps(
                        if M > 7 { (*yb.add(7)).d } else { 0.0 },
                        if M > 6 { (*yb.add(6)).d } else { 0.0 },
                        if M > 5 { (*yb.add(5)).d } else { 0.0 },
                        (*yb.add(4)).d,
                    )
                } else {
                    _mm_setzero_ps()
                };
                let wd4 = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i)), v_delta);
                let wd_k_arr = [
                    _mm_shuffle_ps(wd4, wd4, 0x00),
                    _mm_shuffle_ps(wd4, wd4, 0x55),
                    _mm_shuffle_ps(wd4, wd4, 0xaa),
                    _mm_shuffle_ps(wd4, wd4, 0xff),
                ];

                for k in 0..4 {
                    let mut yb_k = yb;
                    if M >= 3 {
                        core::arch::asm!("/* {0} */", inout(reg) yb_k, options(nomem, nostack, preserves_flags));
                    }
                    let sc_raw = _mm_loadl_epi64(b.sc4[k].as_ptr() as *const __m128i);
                    let sc16_b = _mm_unpacklo_epi8(
                        _mm_and_si128(sc_raw, m_lo4),
                        _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                    );
                    let sc16_w = _mm256_cvtepu8_epi16(sc16_b);
                    let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(sc16_b),
                        shuf_sc,
                    ));
                    let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                        shuf_sc,
                    ));

                    let q_all = _mm512_loadu_si512(b.q2[k].as_ptr() as *const __m512i);
                    let pd = b.pos_delta[k];
                    let w0_b = _mm512_and_si512(_mm512_slli_epi16(q_all, 3), m_18);
                    let w0 = _mm512_mask_or_epi64(w0_b, pd[0], w0_b, add2);
                    let w1_b = _mm512_and_si512(_mm512_slli_epi16(q_all, 1), m_18);
                    let w1 = _mm512_mask_or_epi64(w1_b, pd[1], w1_b, add2);
                    let w2_b = _mm512_and_si512(_mm512_srli_epi16(q_all, 1), m_18);
                    let w2 = _mm512_mask_or_epi64(w2_b, pd[2], w2_b, add2);
                    let w3_b = _mm512_and_si512(_mm512_srli_epi16(q_all, 3), m_18);
                    let w3 = _mm512_mask_or_epi64(w3_b, pd[3], w3_b, add2);

                    let eval_t = |t: usize| -> __m256i {
                        let yt = &*yb_k.add(t);
                        let pr = _mm256_madd_epi16(sc16_w, _mm256_loadu_si256(yt.bsums.as_ptr() as *const __m256i));
                        let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
                        let qp = yt.qs.as_ptr();
                        let dp0 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(qp as *const __m512i));
                        let dp1 = _mm512_dpbusd_epi32(zero, w1, _mm512_loadu_si512(qp.add(64) as *const __m512i));
                        let dp2 = _mm512_dpbusd_epi32(zero, w2, _mm512_loadu_si512(qp.add(128) as *const __m512i));
                        let dp3 = _mm512_dpbusd_epi32(zero, w3, _mm512_loadu_si512(qp.add(192) as *const __m512i));
                        let az = _mm512_add_epi32(
                            _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                            _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                        );
                        _mm256_sub_epi32(fold512_to_256(az), bias)
                    };

                    let wd_k = wd_k_arr[k];
                    let t0 = eval_t(0);
                    let t1 = eval_t(1);
                    let t2 = if M > 2 { eval_t(2) } else { zero256 };
                    let t3 = if M > 3 { eval_t(3) } else { zero256 };
                    let tot_lo = hsum256_4x_epi32(t0, t1, t2, t3);
                    sum_lo[k] = _mm_fmadd_ps(_mm_mul_ps(wd_k, d_lo), _mm_cvtepi32_ps(tot_lo), sum_lo[k]);

                    if M > 4 {
                        let t4 = eval_t(4);
                        let t5 = if M > 5 { eval_t(5) } else { zero256 };
                        let t6 = if M > 6 { eval_t(6) } else { zero256 };
                        let t7 = if M > 7 { eval_t(7) } else { zero256 };
                        let tot_hi = hsum256_4x_epi32(t4, t5, t6, t7);
                        sum_hi[k] = _mm_fmadd_ps(_mm_mul_ps(wd_k, d_hi), _mm_cvtepi32_ps(tot_hi), sum_hi[k]);
                    }
                }
            }
            let (c0, c1, c2, c3) = transpose4_ps(sum_lo[0], sum_lo[1], sum_lo[2], sum_lo[3]);
            store_r4_row_group(out_ptr, out_stride, 0, r_base, row_start, row_end, c0);
            store_r4_row_group(out_ptr, out_stride, 1, r_base, row_start, row_end, c1);
            if M > 2 {
                store_r4_row_group(out_ptr, out_stride, 2, r_base, row_start, row_end, c2);
            }
            if M > 3 {
                store_r4_row_group(out_ptr, out_stride, 3, r_base, row_start, row_end, c3);
            }
            if M > 4 {
                let (c4, c5, c6, c7) = transpose4_ps(sum_hi[0], sum_hi[1], sum_hi[2], sum_hi[3]);
                store_r4_row_group(out_ptr, out_stride, 4, r_base, row_start, row_end, c4);
                if M > 5 {
                    store_r4_row_group(out_ptr, out_stride, 5, r_base, row_start, row_end, c5);
                }
                if M > 6 {
                    store_r4_row_group(out_ptr, out_stride, 6, r_base, row_start, row_end, c6);
                }
                if M > 7 {
                    store_r4_row_group(out_ptr, out_stride, 7, r_base, row_start, row_end, c7);
                }
            }
        }
    }

    /// Zero-LUT `IQ1_M_R4_NOLUT` general multi-token (`M = 9..=32`) kernel.
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    pub unsafe fn matmul_iq1_m_r4_nolut_general(
        mat: *const BlockIq1MR4Nolut,
        nb: usize,
        row_start: usize,
        row_end: usize,
        yp: *const BlockQ8K,
        m_tok: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        let zero = _mm512_setzero_si512();
        let zero_ps = _mm256_setzero_ps();
        let m_18 = _mm512_set1_epi8(0x18);
        let add2 = _mm512_set1_epi64(0x0202_0202_0202_0202_i64);
        let m_lo4 = _mm_set1_epi8(0x0f);
        let shuf_sc = _mm256_setr_epi8(
            0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5,
            2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
        );

        let rg_start = row_start / 4;
        let rg_end = (row_end + 3) / 4;
        let mut sum = [[0.0f32; 32]; 4];
        for rg in rg_start..rg_end {
            let r_base = rg * 4;
            let k0 = row_start.saturating_sub(r_base);
            let k1 = (row_end - r_base).min(4);
            let g = mat.add(rg * nb);
            for k in 0..4 {
                let p = sum[k].as_mut_ptr();
                _mm256_storeu_ps(p, zero_ps);
                _mm256_storeu_ps(p.add(8), zero_ps);
                _mm256_storeu_ps(p.add(16), zero_ps);
                _mm256_storeu_ps(p.add(24), zero_ps);
            }
            for i in 0..nb {
                let b = &*g.add(i);
                if i + 3 < nb {
                    let pf = g.add(i + 3) as *const i8;
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf.add(64), _MM_HINT_T0);
                    _mm_prefetch(pf.add(128), _MM_HINT_T0);
                    _mm_prefetch(pf.add(192), _MM_HINT_T0);
                    _mm_prefetch(pf.add(256), _MM_HINT_T0);
                }
                let yb = yp.add(i * m_tok);
                for k in k0..k1 {
                    let mut yb_k = yb;
                    core::arch::asm!("/* {0} */", inout(reg) yb_k, options(nomem, nostack, preserves_flags));
                    let wd = f16_to_f32_hw(b.d[k]) * IQ1M_DELTA;
                    let wd4 = _mm_set1_ps(wd);
                    let sc_raw = _mm_loadl_epi64(b.sc4[k].as_ptr() as *const __m128i);
                    let sc16_b = _mm_unpacklo_epi8(
                        _mm_and_si128(sc_raw, m_lo4),
                        _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                    );
                    let sc16_w = _mm256_cvtepu8_epi16(sc16_b);
                    let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(sc16_b),
                        shuf_sc,
                    ));
                    let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                        shuf_sc,
                    ));

                    let q_all = _mm512_loadu_si512(b.q2[k].as_ptr() as *const __m512i);
                    let pd = b.pos_delta[k];
                    let w0_b = _mm512_and_si512(_mm512_slli_epi16(q_all, 3), m_18);
                    let w0 = _mm512_mask_or_epi64(w0_b, pd[0], w0_b, add2);
                    let w1_b = _mm512_and_si512(_mm512_slli_epi16(q_all, 1), m_18);
                    let w1 = _mm512_mask_or_epi64(w1_b, pd[1], w1_b, add2);
                    let w2_b = _mm512_and_si512(_mm512_srli_epi16(q_all, 1), m_18);
                    let w2 = _mm512_mask_or_epi64(w2_b, pd[2], w2_b, add2);
                    let w3_b = _mm512_and_si512(_mm512_srli_epi16(q_all, 3), m_18);
                    let w3 = _mm512_mask_or_epi64(w3_b, pd[3], w3_b, add2);

                    let eval1 = |yt: &BlockQ8K| -> __m256i {
                        let pr = _mm256_madd_epi16(sc16_w, _mm256_loadu_si256(yt.bsums.as_ptr() as *const __m256i));
                        let bias = _mm256_add_epi32(pr, _mm256_slli_epi32(pr, 3));
                        let qp = yt.qs.as_ptr();
                        let dp0 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(qp as *const __m512i));
                        let dp1 = _mm512_dpbusd_epi32(zero, w1, _mm512_loadu_si512(qp.add(64) as *const __m512i));
                        let dp2 = _mm512_dpbusd_epi32(zero, w2, _mm512_loadu_si512(qp.add(128) as *const __m512i));
                        let dp3 = _mm512_dpbusd_epi32(zero, w3, _mm512_loadu_si512(qp.add(192) as *const __m512i));
                        let az = _mm512_add_epi32(
                            _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                            _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                        );
                        _mm256_sub_epi32(fold512_to_256(az), bias)
                    };

                    let mut t = 0usize;
                    while t + 4 <= m_tok {
                        let y0 = &*yb_k.add(t);
                        let y1 = &*yb_k.add(t + 1);
                        let y2 = &*yb_k.add(t + 2);
                        let y3 = &*yb_k.add(t + 3);
                        let tot4 = hsum256_4x_epi32(eval1(y0), eval1(y1), eval1(y2), eval1(y3));
                        let d4 = _mm_set_ps(y3.d, y2.d, y1.d, y0.d);
                        let cur = _mm_loadu_ps(sum[k].as_ptr().add(t));
                        _mm_storeu_ps(
                            sum[k].as_mut_ptr().add(t),
                            _mm_fmadd_ps(_mm_mul_ps(wd4, d4), _mm_cvtepi32_ps(tot4), cur),
                        );
                        t += 4;
                    }
                    while t < m_tok {
                        let y0 = &*yb_k.add(t);
                        let tot = hsum256_epi32(eval1(y0));
                        let cur = *sum[k].get_unchecked(t);
                        *sum[k].get_unchecked_mut(t) = (wd * y0.d).mul_add(tot as f32, cur);
                        t += 1;
                    }
                }
            }
            for t in 0..m_tok {
                for k in k0..k1 {
                    *out_ptr.add(t * out_stride + r_base + k) = *sum[k].get_unchecked(t);
                }
            }
        }
    }

    #[inline(always)]
    pub unsafe fn dispatch_iq1_m_r4_nolut(
        mat: *const BlockIq1MR4Nolut,
        nb: usize,
        row_start: usize,
        row_end: usize,
        packed: *const BlockQ8K,
        m: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        match m {
            1 => matmul_iq1_m_r4_nolut_m1(mat, nb, row_start, row_end, packed, out_ptr.add(row_start)),
            2 => matmul_iq1_m_r4_nolut_mt::<2>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            3 => matmul_iq1_m_r4_nolut_mt::<3>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            4 => matmul_iq1_m_r4_nolut_mt::<4>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            5 => matmul_iq1_m_r4_nolut_mt::<5>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            6 => matmul_iq1_m_r4_nolut_mt::<6>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            7 => matmul_iq1_m_r4_nolut_mt::<7>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            8 => matmul_iq1_m_r4_nolut_mt::<8>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            _ => matmul_iq1_m_r4_nolut_general(mat, nb, row_start, row_end, packed, m, out_ptr, out_stride),
        }
    }

    /// Compact `IQ2_XXS_R4` `M == 1` kernel (`280 B/4r`, pre-expanded signs, 0 `vpmulld`, 0 ZMM FP32).
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    pub unsafe fn matmul_iq2_xxs_r4_m1<const GATHER: bool>(
        mat: *const BlockIq2XxsR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        y: *const BlockQ8K,
        out_at_r0: *mut f32,
    ) {
        let zero = _mm512_setzero_si512();
        let m_lo4 = _mm_set1_epi8(0x0f);
        let one8 = _mm_set1_epi8(1);
        let shuf_s01 = _mm256_setr_epi8(
            0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 2,
            1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3,
        );
        let shuf_s23 = _mm256_setr_epi8(
            4, 4, 4, 4, 6, 6, 6, 6, 4, 4, 4, 4, 6, 6, 6, 6,
            5, 5, 5, 5, 7, 7, 7, 7, 5, 5, 5, 5, 7, 7, 7, 7,
        );

        let rg_start = row_start / 4;
        let rg_end = (row_end + 3) / 4;
        for rg in rg_start..rg_end {
            let r_base = rg * 4;
            let g = mat.add(rg * nb);
            let mut sum4 = _mm_setzero_ps();
            for i in 0..nb {
                let b = &*g.add(i);
                if i + 3 < nb {
                    let pf = g.add(i + 3) as *const i8;
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf.add(64), _MM_HINT_T0);
                    _mm_prefetch(pf.add(128), _MM_HINT_T0);
                    _mm_prefetch(pf.add(192), _MM_HINT_T0);
                    _mm_prefetch(pf.add(256), _MM_HINT_T0);
                }
                let yb = &*y.add(i);
                let qp = yb.qs.as_ptr();
                let q0 = _mm512_loadu_si512(qp as *const __m512i);
                let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);

                let eval_k = |k: usize| -> __m256i {
                    let sc32 = (b.sc4[k].as_ptr() as *const u32).read_unaligned();
                    let sr = _mm_cvtsi32_si128(sc32 as i32);
                    let s8 = _mm_unpacklo_epi8(
                        _mm_and_si128(sr, m_lo4),
                        _mm_and_si128(_mm_srli_epi16(sr, 4), m_lo4),
                    );
                    let scb = _mm256_broadcastsi128_si256(_mm_or_si128(_mm_add_epi8(s8, s8), one8));
                    let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(scb, shuf_s01));
                    let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(scb, shuf_s23));

                    let gp = b.gidx[k].as_ptr();
                    let sp = b.signs[k].as_ptr();
                    let w0 = iq2xxs_r4_gather8::<GATHER>(gp);
                    let w1 = iq2xxs_r4_gather8::<GATHER>(gp.add(8));
                    let w2 = iq2xxs_r4_gather8::<GATHER>(gp.add(16));
                    let w3 = iq2xxs_r4_gather8::<GATHER>(gp.add(24));
                    let m0 = (sp as *const u64).read_unaligned();
                    let m1 = (sp.add(8) as *const u64).read_unaligned();
                    let m2 = (sp.add(16) as *const u64).read_unaligned();
                    let m3 = (sp.add(24) as *const u64).read_unaligned();

                    let dp0 = _mm512_dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                    let dp1 = _mm512_dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                    let dp2 = _mm512_dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                    let dp3 = _mm512_dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                    let az = _mm512_add_epi32(
                        _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                        _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                    );
                    fold512_to_256(az)
                };
                let a0 = eval_k(0);
                let a1 = eval_k(1);
                let a2 = eval_k(2);
                let a3 = eval_k(3);
                let tot4 = hsum256_4x_epi32(a0, a1, a2, a3);
                let d4 = _mm_mul_ps(
                    _mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i)),
                    _mm_set1_ps(yb.d * 0.125f32),
                );
                sum4 = _mm_fmadd_ps(d4, _mm_cvtepi32_ps(tot4), sum4);
            }
            store_r4_m1_slice(out_at_r0, r_base, row_start, row_end, sum4);
        }
    }

    /// Compact `IQ2_XXS_R4` multi-token (`M = 2..=8`) 0-spill 4-token-transpose kernel.
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    pub unsafe fn matmul_iq2_xxs_r4_mt<const M: usize, const GATHER: bool>(
        mat: *const BlockIq2XxsR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        yp: *const BlockQ8K,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        let zero = _mm512_setzero_si512();
        let zero256 = _mm256_setzero_si256();
        let m_lo4 = _mm_set1_epi8(0x0f);
        let one8 = _mm_set1_epi8(1);
        let shuf_s01 = _mm256_setr_epi8(
            0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 2,
            1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3,
        );
        let shuf_s23 = _mm256_setr_epi8(
            4, 4, 4, 4, 6, 6, 6, 6, 4, 4, 4, 4, 6, 6, 6, 6,
            5, 5, 5, 5, 7, 7, 7, 7, 5, 5, 5, 5, 7, 7, 7, 7,
        );
        let v_eighth = _mm_set1_ps(0.125f32);

        let rg_start = row_start / 4;
        let rg_end = (row_end + 3) / 4;
        for rg in rg_start..rg_end {
            let r_base = rg * 4;
            let g = mat.add(rg * nb);
            let mut sum_lo = [_mm_setzero_ps(); 4];
            let mut sum_hi = [_mm_setzero_ps(); 4];
            for i in 0..nb {
                let b = &*g.add(i);
                if i + 3 < nb {
                    let pf = g.add(i + 3) as *const i8;
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf.add(64), _MM_HINT_T0);
                    _mm_prefetch(pf.add(128), _MM_HINT_T0);
                    _mm_prefetch(pf.add(192), _MM_HINT_T0);
                    _mm_prefetch(pf.add(256), _MM_HINT_T0);
                }
                let yb = yp.add(i * M);
                let d_lo = _mm_set_ps(
                    if M > 3 { (*yb.add(3)).d } else { 0.0 },
                    if M > 2 { (*yb.add(2)).d } else { 0.0 },
                    (*yb.add(1)).d,
                    (*yb).d,
                );
                let d_hi = if M > 4 {
                    _mm_set_ps(
                        if M > 7 { (*yb.add(7)).d } else { 0.0 },
                        if M > 6 { (*yb.add(6)).d } else { 0.0 },
                        if M > 5 { (*yb.add(5)).d } else { 0.0 },
                        (*yb.add(4)).d,
                    )
                } else {
                    _mm_setzero_ps()
                };
                let wd4 = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i)), v_eighth);
                let wd_k_arr = [
                    _mm_shuffle_ps(wd4, wd4, 0x00),
                    _mm_shuffle_ps(wd4, wd4, 0x55),
                    _mm_shuffle_ps(wd4, wd4, 0xaa),
                    _mm_shuffle_ps(wd4, wd4, 0xff),
                ];

                for k in 0..4 {
                    // For M >= 3, keep `yb_k` anchored inside `for k in 0..4` so LLVM LICM does
                    // not hoist `q` and `-q` out of `k` and spill 1.5-4 KiB of ZMMs per block.
                    // For M == 2, keeping `q` live across `k = 0..4` stays in registers (~10% faster).
                    let mut yb_k = yb;
                    if M >= 3 {
                        core::arch::asm!("/* {0} */", inout(reg) yb_k, options(nomem, nostack, preserves_flags));
                    }
                    let sc32 = (b.sc4[k].as_ptr() as *const u32).read_unaligned();
                    let sr = _mm_cvtsi32_si128(sc32 as i32);
                    let s8 = _mm_unpacklo_epi8(
                        _mm_and_si128(sr, m_lo4),
                        _mm_and_si128(_mm_srli_epi16(sr, 4), m_lo4),
                    );
                    let scb = _mm256_broadcastsi128_si256(_mm_or_si128(_mm_add_epi8(s8, s8), one8));
                    let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(scb, shuf_s01));
                    let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(scb, shuf_s23));

                    let gp = b.gidx[k].as_ptr();
                    let sp = b.signs[k].as_ptr();
                    let w0 = iq2xxs_r4_gather8::<GATHER>(gp);
                    let w1 = iq2xxs_r4_gather8::<GATHER>(gp.add(8));
                    let w2 = iq2xxs_r4_gather8::<GATHER>(gp.add(16));
                    let w3 = iq2xxs_r4_gather8::<GATHER>(gp.add(24));
                    let m0 = (sp as *const u64).read_unaligned();
                    let m1 = (sp.add(8) as *const u64).read_unaligned();
                    let m2 = (sp.add(16) as *const u64).read_unaligned();
                    let m3 = (sp.add(24) as *const u64).read_unaligned();

                    let eval_t = |t: usize| -> __m256i {
                        let qp = (*yb_k.add(t)).qs.as_ptr();
                        let q0 = _mm512_loadu_si512(qp as *const __m512i);
                        let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                        let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                        let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                        let dp0 = _mm512_dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                        let dp1 = _mm512_dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                        let dp2 = _mm512_dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                        let dp3 = _mm512_dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                        let az = _mm512_add_epi32(
                            _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                            _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                        );
                        fold512_to_256(az)
                    };

                    let wd_k = wd_k_arr[k];
                    let t0 = eval_t(0);
                    let t1 = eval_t(1);
                    let t2 = if M > 2 { eval_t(2) } else { zero256 };
                    let t3 = if M > 3 { eval_t(3) } else { zero256 };
                    let tot_lo = hsum256_4x_epi32(t0, t1, t2, t3);
                    sum_lo[k] = _mm_fmadd_ps(_mm_mul_ps(wd_k, d_lo), _mm_cvtepi32_ps(tot_lo), sum_lo[k]);

                    if M > 4 {
                        let t4 = eval_t(4);
                        let t5 = if M > 5 { eval_t(5) } else { zero256 };
                        let t6 = if M > 6 { eval_t(6) } else { zero256 };
                        let t7 = if M > 7 { eval_t(7) } else { zero256 };
                        let tot_hi = hsum256_4x_epi32(t4, t5, t6, t7);
                        sum_hi[k] = _mm_fmadd_ps(_mm_mul_ps(wd_k, d_hi), _mm_cvtepi32_ps(tot_hi), sum_hi[k]);
                    }
                }
            }
            let (c0, c1, c2, c3) = transpose4_ps(sum_lo[0], sum_lo[1], sum_lo[2], sum_lo[3]);
            store_r4_row_group(out_ptr, out_stride, 0, r_base, row_start, row_end, c0);
            store_r4_row_group(out_ptr, out_stride, 1, r_base, row_start, row_end, c1);
            if M > 2 {
                store_r4_row_group(out_ptr, out_stride, 2, r_base, row_start, row_end, c2);
            }
            if M > 3 {
                store_r4_row_group(out_ptr, out_stride, 3, r_base, row_start, row_end, c3);
            }
            if M > 4 {
                let (c4, c5, c6, c7) = transpose4_ps(sum_hi[0], sum_hi[1], sum_hi[2], sum_hi[3]);
                store_r4_row_group(out_ptr, out_stride, 4, r_base, row_start, row_end, c4);
                if M > 5 {
                    store_r4_row_group(out_ptr, out_stride, 5, r_base, row_start, row_end, c5);
                }
                if M > 6 {
                    store_r4_row_group(out_ptr, out_stride, 6, r_base, row_start, row_end, c6);
                }
                if M > 7 {
                    store_r4_row_group(out_ptr, out_stride, 7, r_base, row_start, row_end, c7);
                }
            }
        }
    }

    /// Compact `IQ2_XXS_R4` general multi-token (`M = 9..=32`) kernel.
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    pub unsafe fn matmul_iq2_xxs_r4_general<const GATHER: bool>(
        mat: *const BlockIq2XxsR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        yp: *const BlockQ8K,
        m_tok: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        let zero = _mm512_setzero_si512();
        let zero_ps = _mm256_setzero_ps();
        let m_lo4 = _mm_set1_epi8(0x0f);
        let one8 = _mm_set1_epi8(1);
        let shuf_s01 = _mm256_setr_epi8(
            0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 2,
            1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 3, 3,
        );
        let shuf_s23 = _mm256_setr_epi8(
            4, 4, 4, 4, 6, 6, 6, 6, 4, 4, 4, 4, 6, 6, 6, 6,
            5, 5, 5, 5, 7, 7, 7, 7, 5, 5, 5, 5, 7, 7, 7, 7,
        );

        let rg_start = row_start / 4;
        let rg_end = (row_end + 3) / 4;
        let mut sum = [[0.0f32; 32]; 4];
        for rg in rg_start..rg_end {
            let r_base = rg * 4;
            let k0 = row_start.saturating_sub(r_base);
            let k1 = (row_end - r_base).min(4);
            let g = mat.add(rg * nb);
            for k in 0..4 {
                let p = sum[k].as_mut_ptr();
                _mm256_storeu_ps(p, zero_ps);
                _mm256_storeu_ps(p.add(8), zero_ps);
                _mm256_storeu_ps(p.add(16), zero_ps);
                _mm256_storeu_ps(p.add(24), zero_ps);
            }
            for i in 0..nb {
                let b = &*g.add(i);
                if i + 3 < nb {
                    let pf = g.add(i + 3) as *const i8;
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf.add(64), _MM_HINT_T0);
                    _mm_prefetch(pf.add(128), _MM_HINT_T0);
                    _mm_prefetch(pf.add(192), _MM_HINT_T0);
                    _mm_prefetch(pf.add(256), _MM_HINT_T0);
                }
                let yb = yp.add(i * m_tok);
                for k in k0..k1 {
                    let mut yb_k = yb;
                    core::arch::asm!("/* {0} */", inout(reg) yb_k, options(nomem, nostack, preserves_flags));
                    let wd = f16_to_f32_hw(b.d[k]) * 0.125f32;
                    let wd4 = _mm_set1_ps(wd);
                    let sc32 = (b.sc4[k].as_ptr() as *const u32).read_unaligned();
                    let sr = _mm_cvtsi32_si128(sc32 as i32);
                    let s8 = _mm_unpacklo_epi8(
                        _mm_and_si128(sr, m_lo4),
                        _mm_and_si128(_mm_srli_epi16(sr, 4), m_lo4),
                    );
                    let scb = _mm256_broadcastsi128_si256(_mm_or_si128(_mm_add_epi8(s8, s8), one8));
                    let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(scb, shuf_s01));
                    let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(scb, shuf_s23));

                    let gp = b.gidx[k].as_ptr();
                    let sp = b.signs[k].as_ptr();
                    let w0 = iq2xxs_r4_gather8::<GATHER>(gp);
                    let w1 = iq2xxs_r4_gather8::<GATHER>(gp.add(8));
                    let w2 = iq2xxs_r4_gather8::<GATHER>(gp.add(16));
                    let w3 = iq2xxs_r4_gather8::<GATHER>(gp.add(24));
                    let m0 = (sp as *const u64).read_unaligned();
                    let m1 = (sp.add(8) as *const u64).read_unaligned();
                    let m2 = (sp.add(16) as *const u64).read_unaligned();
                    let m3 = (sp.add(24) as *const u64).read_unaligned();

                    let eval1 = |yt: &BlockQ8K| -> __m256i {
                        let qp = yt.qs.as_ptr();
                        let q0 = _mm512_loadu_si512(qp as *const __m512i);
                        let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                        let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                        let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                        let dp0 = _mm512_dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                        let dp1 = _mm512_dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                        let dp2 = _mm512_dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                        let dp3 = _mm512_dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                        let az = _mm512_add_epi32(
                            _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                            _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                        );
                        fold512_to_256(az)
                    };

                    let mut t = 0usize;
                    while t + 4 <= m_tok {
                        let y0 = &*yb_k.add(t);
                        let y1 = &*yb_k.add(t + 1);
                        let y2 = &*yb_k.add(t + 2);
                        let y3 = &*yb_k.add(t + 3);
                        let tot4 = hsum256_4x_epi32(eval1(y0), eval1(y1), eval1(y2), eval1(y3));
                        let d4 = _mm_set_ps(y3.d, y2.d, y1.d, y0.d);
                        let cur = _mm_loadu_ps(sum[k].as_ptr().add(t));
                        _mm_storeu_ps(
                            sum[k].as_mut_ptr().add(t),
                            _mm_fmadd_ps(_mm_mul_ps(wd4, d4), _mm_cvtepi32_ps(tot4), cur),
                        );
                        t += 4;
                    }
                    while t < m_tok {
                        let y0 = &*yb_k.add(t);
                        let tot = hsum256_epi32(eval1(y0));
                        let cur = *sum[k].get_unchecked(t);
                        *sum[k].get_unchecked_mut(t) = (wd * y0.d).mul_add(tot as f32, cur);
                        t += 1;
                    }
                }
            }
            for t in 0..m_tok {
                for k in k0..k1 {
                    *out_ptr.add(t * out_stride + r_base + k) = *sum[k].get_unchecked(t);
                }
            }
        }
    }

    #[inline(always)]
    pub unsafe fn dispatch_iq2_xxs_r4<const GATHER: bool>(
        mat: *const BlockIq2XxsR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        packed: *const BlockQ8K,
        m: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        match m {
            1 => matmul_iq2_xxs_r4_m1::<GATHER>(mat, nb, row_start, row_end, packed, out_ptr.add(row_start)),
            2 => matmul_iq2_xxs_r4_mt::<2, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            3 => matmul_iq2_xxs_r4_mt::<3, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            4 => matmul_iq2_xxs_r4_mt::<4, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            5 => matmul_iq2_xxs_r4_mt::<5, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            6 => matmul_iq2_xxs_r4_mt::<6, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            7 => matmul_iq2_xxs_r4_mt::<7, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            8 => matmul_iq2_xxs_r4_mt::<8, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            _ => matmul_iq2_xxs_r4_general::<GATHER>(mat, nb, row_start, row_end, packed, m, out_ptr, out_stride),
        }
    }

    /// Compact `IQ2_XS_R4` `M == 1` kernel (`312 B/4r`, pre-expanded signs, 0 `vpmulld`, 0 ZMM FP32).
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    pub unsafe fn matmul_iq2_xs_r4_m1<const GATHER: bool>(
        mat: *const BlockIq2XsR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        y: *const BlockQ8K,
        out_at_r0: *mut f32,
    ) {
        let zero = _mm512_setzero_si512();
        let m_lo4 = _mm_set1_epi8(0x0f);
        let one8 = _mm_set1_epi8(1);
        let shuf_sc = _mm256_setr_epi8(
            0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5,
            2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
        );
        let b256 = _mm256_set1_epi32(256);

        let rg_start = row_start / 4;
        let rg_end = (row_end + 3) / 4;
        for rg in rg_start..rg_end {
            let r_base = rg * 4;
            let g = mat.add(rg * nb);
            let mut sum4 = _mm_setzero_ps();
            for i in 0..nb {
                let b = &*g.add(i);
                if i + 3 < nb {
                    let pf = g.add(i + 3) as *const i8;
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf.add(64), _MM_HINT_T0);
                    _mm_prefetch(pf.add(128), _MM_HINT_T0);
                    _mm_prefetch(pf.add(192), _MM_HINT_T0);
                    _mm_prefetch(pf.add(256), _MM_HINT_T0);
                }
                let yb = &*y.add(i);
                let qp = yb.qs.as_ptr();
                let q0 = _mm512_loadu_si512(qp as *const __m512i);
                let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);

                let eval_k = |k: usize| -> __m256i {
                    let sc_raw = _mm_loadl_epi64(b.sc[k].as_ptr() as *const __m128i);
                    let s16 = _mm_unpacklo_epi8(
                        _mm_and_si128(sc_raw, m_lo4),
                        _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                    );
                    let sc16_b = _mm_or_si128(_mm_add_epi8(s16, s16), one8);
                    let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(sc16_b),
                        shuf_sc,
                    ));
                    let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                        shuf_sc,
                    ));

                    let lp = b.idx_lo[k].as_ptr();
                    let hi = b.idx_hi[k];
                    let sp = b.signs[k].as_ptr();
                    let w0 = iq2xs_r4_gather8::<GATHER>(lp, hi as u8, b256);
                    let w1 = iq2xs_r4_gather8::<GATHER>(lp.add(8), (hi >> 8) as u8, b256);
                    let w2 = iq2xs_r4_gather8::<GATHER>(lp.add(16), (hi >> 16) as u8, b256);
                    let w3 = iq2xs_r4_gather8::<GATHER>(lp.add(24), (hi >> 24) as u8, b256);
                    let m0 = (sp as *const u64).read_unaligned();
                    let m1 = (sp.add(8) as *const u64).read_unaligned();
                    let m2 = (sp.add(16) as *const u64).read_unaligned();
                    let m3 = (sp.add(24) as *const u64).read_unaligned();

                    let dp0 = _mm512_dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                    let dp1 = _mm512_dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                    let dp2 = _mm512_dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                    let dp3 = _mm512_dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                    let az = _mm512_add_epi32(
                        _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                        _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                    );
                    fold512_to_256(az)
                };
                let a0 = eval_k(0);
                let a1 = eval_k(1);
                let a2 = eval_k(2);
                let a3 = eval_k(3);
                let tot4 = hsum256_4x_epi32(a0, a1, a2, a3);
                let d4 = _mm_mul_ps(
                    _mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i)),
                    _mm_set1_ps(yb.d * 0.125f32),
                );
                sum4 = _mm_fmadd_ps(d4, _mm_cvtepi32_ps(tot4), sum4);
            }
            store_r4_m1_slice(out_at_r0, r_base, row_start, row_end, sum4);
        }
    }

    /// Compact `IQ2_XS_R4` multi-token (`M = 2..=8`) 0-spill 4-token-transpose kernel.
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    pub unsafe fn matmul_iq2_xs_r4_mt<const M: usize, const GATHER: bool>(
        mat: *const BlockIq2XsR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        yp: *const BlockQ8K,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        let zero = _mm512_setzero_si512();
        let zero256 = _mm256_setzero_si256();
        let m_lo4 = _mm_set1_epi8(0x0f);
        let one8 = _mm_set1_epi8(1);
        let shuf_sc = _mm256_setr_epi8(
            0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5,
            2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
        );
        let b256 = _mm256_set1_epi32(256);
        let v_eighth = _mm_set1_ps(0.125f32);

        let rg_start = row_start / 4;
        let rg_end = (row_end + 3) / 4;
        for rg in rg_start..rg_end {
            let r_base = rg * 4;
            let g = mat.add(rg * nb);
            let mut sum_lo = [_mm_setzero_ps(); 4];
            let mut sum_hi = [_mm_setzero_ps(); 4];
            for i in 0..nb {
                let b = &*g.add(i);
                if i + 3 < nb {
                    let pf = g.add(i + 3) as *const i8;
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf.add(64), _MM_HINT_T0);
                    _mm_prefetch(pf.add(128), _MM_HINT_T0);
                    _mm_prefetch(pf.add(192), _MM_HINT_T0);
                    _mm_prefetch(pf.add(256), _MM_HINT_T0);
                }
                let yb = yp.add(i * M);
                let d_lo = _mm_set_ps(
                    if M > 3 { (*yb.add(3)).d } else { 0.0 },
                    if M > 2 { (*yb.add(2)).d } else { 0.0 },
                    (*yb.add(1)).d,
                    (*yb).d,
                );
                let d_hi = if M > 4 {
                    _mm_set_ps(
                        if M > 7 { (*yb.add(7)).d } else { 0.0 },
                        if M > 6 { (*yb.add(6)).d } else { 0.0 },
                        if M > 5 { (*yb.add(5)).d } else { 0.0 },
                        (*yb.add(4)).d,
                    )
                } else {
                    _mm_setzero_ps()
                };
                let wd4 = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(b.d.as_ptr() as *const __m128i)), v_eighth);
                let wd_k_arr = [
                    _mm_shuffle_ps(wd4, wd4, 0x00),
                    _mm_shuffle_ps(wd4, wd4, 0x55),
                    _mm_shuffle_ps(wd4, wd4, 0xaa),
                    _mm_shuffle_ps(wd4, wd4, 0xff),
                ];

                for k in 0..4 {
                    // For M >= 3, keep `yb_k` anchored inside `for k in 0..4` so LLVM LICM does
                    // not hoist `q` and `-q` out of `k` and spill 1.5-4 KiB of ZMMs per block.
                    // For M == 2, keeping `q` live across `k = 0..4` stays in registers (~10% faster).
                    let mut yb_k = yb;
                    if M >= 3 {
                        core::arch::asm!("/* {0} */", inout(reg) yb_k, options(nomem, nostack, preserves_flags));
                    }
                    let sc_raw = _mm_loadl_epi64(b.sc[k].as_ptr() as *const __m128i);
                    let s16 = _mm_unpacklo_epi8(
                        _mm_and_si128(sc_raw, m_lo4),
                        _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                    );
                    let sc16_b = _mm_or_si128(_mm_add_epi8(s16, s16), one8);
                    let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(sc16_b),
                        shuf_sc,
                    ));
                    let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                        shuf_sc,
                    ));

                    let lp = b.idx_lo[k].as_ptr();
                    let hi = b.idx_hi[k];
                    let sp = b.signs[k].as_ptr();
                    let w0 = iq2xs_r4_gather8::<GATHER>(lp, hi as u8, b256);
                    let w1 = iq2xs_r4_gather8::<GATHER>(lp.add(8), (hi >> 8) as u8, b256);
                    let w2 = iq2xs_r4_gather8::<GATHER>(lp.add(16), (hi >> 16) as u8, b256);
                    let w3 = iq2xs_r4_gather8::<GATHER>(lp.add(24), (hi >> 24) as u8, b256);
                    let m0 = (sp as *const u64).read_unaligned();
                    let m1 = (sp.add(8) as *const u64).read_unaligned();
                    let m2 = (sp.add(16) as *const u64).read_unaligned();
                    let m3 = (sp.add(24) as *const u64).read_unaligned();

                    let eval_t = |t: usize| -> __m256i {
                        let qp = (*yb_k.add(t)).qs.as_ptr();
                        let q0 = _mm512_loadu_si512(qp as *const __m512i);
                        let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                        let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                        let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                        let dp0 = _mm512_dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                        let dp1 = _mm512_dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                        let dp2 = _mm512_dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                        let dp3 = _mm512_dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                        let az = _mm512_add_epi32(
                            _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                            _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                        );
                        fold512_to_256(az)
                    };

                    let wd_k = wd_k_arr[k];
                    let t0 = eval_t(0);
                    let t1 = eval_t(1);
                    let t2 = if M > 2 { eval_t(2) } else { zero256 };
                    let t3 = if M > 3 { eval_t(3) } else { zero256 };
                    let tot_lo = hsum256_4x_epi32(t0, t1, t2, t3);
                    sum_lo[k] = _mm_fmadd_ps(_mm_mul_ps(wd_k, d_lo), _mm_cvtepi32_ps(tot_lo), sum_lo[k]);

                    if M > 4 {
                        let t4 = eval_t(4);
                        let t5 = if M > 5 { eval_t(5) } else { zero256 };
                        let t6 = if M > 6 { eval_t(6) } else { zero256 };
                        let t7 = if M > 7 { eval_t(7) } else { zero256 };
                        let tot_hi = hsum256_4x_epi32(t4, t5, t6, t7);
                        sum_hi[k] = _mm_fmadd_ps(_mm_mul_ps(wd_k, d_hi), _mm_cvtepi32_ps(tot_hi), sum_hi[k]);
                    }
                }
            }
            let (c0, c1, c2, c3) = transpose4_ps(sum_lo[0], sum_lo[1], sum_lo[2], sum_lo[3]);
            store_r4_row_group(out_ptr, out_stride, 0, r_base, row_start, row_end, c0);
            store_r4_row_group(out_ptr, out_stride, 1, r_base, row_start, row_end, c1);
            if M > 2 {
                store_r4_row_group(out_ptr, out_stride, 2, r_base, row_start, row_end, c2);
            }
            if M > 3 {
                store_r4_row_group(out_ptr, out_stride, 3, r_base, row_start, row_end, c3);
            }
            if M > 4 {
                let (c4, c5, c6, c7) = transpose4_ps(sum_hi[0], sum_hi[1], sum_hi[2], sum_hi[3]);
                store_r4_row_group(out_ptr, out_stride, 4, r_base, row_start, row_end, c4);
                if M > 5 {
                    store_r4_row_group(out_ptr, out_stride, 5, r_base, row_start, row_end, c5);
                }
                if M > 6 {
                    store_r4_row_group(out_ptr, out_stride, 6, r_base, row_start, row_end, c6);
                }
                if M > 7 {
                    store_r4_row_group(out_ptr, out_stride, 7, r_base, row_start, row_end, c7);
                }
            }
        }
    }

    /// Compact `IQ2_XS_R4` general multi-token (`M = 9..=32`) kernel.
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c,bmi2")]
    pub unsafe fn matmul_iq2_xs_r4_general<const GATHER: bool>(
        mat: *const BlockIq2XsR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        yp: *const BlockQ8K,
        m_tok: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        let zero = _mm512_setzero_si512();
        let zero_ps = _mm256_setzero_ps();
        let m_lo4 = _mm_set1_epi8(0x0f);
        let one8 = _mm_set1_epi8(1);
        let shuf_sc = _mm256_setr_epi8(
            0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5,
            2, 2, 2, 2, 6, 6, 6, 6, 3, 3, 3, 3, 7, 7, 7, 7,
        );
        let b256 = _mm256_set1_epi32(256);

        let rg_start = row_start / 4;
        let rg_end = (row_end + 3) / 4;
        let mut sum = [[0.0f32; 32]; 4];
        for rg in rg_start..rg_end {
            let r_base = rg * 4;
            let k0 = row_start.saturating_sub(r_base);
            let k1 = (row_end - r_base).min(4);
            let g = mat.add(rg * nb);
            for k in 0..4 {
                let p = sum[k].as_mut_ptr();
                _mm256_storeu_ps(p, zero_ps);
                _mm256_storeu_ps(p.add(8), zero_ps);
                _mm256_storeu_ps(p.add(16), zero_ps);
                _mm256_storeu_ps(p.add(24), zero_ps);
            }
            for i in 0..nb {
                let b = &*g.add(i);
                if i + 3 < nb {
                    let pf = g.add(i + 3) as *const i8;
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf.add(64), _MM_HINT_T0);
                    _mm_prefetch(pf.add(128), _MM_HINT_T0);
                    _mm_prefetch(pf.add(192), _MM_HINT_T0);
                    _mm_prefetch(pf.add(256), _MM_HINT_T0);
                }
                let yb = yp.add(i * m_tok);
                for k in k0..k1 {
                    let mut yb_k = yb;
                    core::arch::asm!("/* {0} */", inout(reg) yb_k, options(nomem, nostack, preserves_flags));
                    let wd = f16_to_f32_hw(b.d[k]) * 0.125f32;
                    let wd4 = _mm_set1_ps(wd);
                    let sc_raw = _mm_loadl_epi64(b.sc[k].as_ptr() as *const __m128i);
                    let s16 = _mm_unpacklo_epi8(
                        _mm_and_si128(sc_raw, m_lo4),
                        _mm_and_si128(_mm_srli_epi16(sc_raw, 4), m_lo4),
                    );
                    let sc16_b = _mm_or_si128(_mm_add_epi8(s16, s16), one8);
                    let sc_z01 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(sc16_b),
                        shuf_sc,
                    ));
                    let sc_z23 = _mm512_cvtepu8_epi16(_mm256_shuffle_epi8(
                        _mm256_broadcastsi128_si256(_mm_srli_si128(sc16_b, 8)),
                        shuf_sc,
                    ));

                    let lp = b.idx_lo[k].as_ptr();
                    let hi = b.idx_hi[k];
                    let sp = b.signs[k].as_ptr();
                    let w0 = iq2xs_r4_gather8::<GATHER>(lp, hi as u8, b256);
                    let w1 = iq2xs_r4_gather8::<GATHER>(lp.add(8), (hi >> 8) as u8, b256);
                    let w2 = iq2xs_r4_gather8::<GATHER>(lp.add(16), (hi >> 16) as u8, b256);
                    let w3 = iq2xs_r4_gather8::<GATHER>(lp.add(24), (hi >> 24) as u8, b256);
                    let m0 = (sp as *const u64).read_unaligned();
                    let m1 = (sp.add(8) as *const u64).read_unaligned();
                    let m2 = (sp.add(16) as *const u64).read_unaligned();
                    let m3 = (sp.add(24) as *const u64).read_unaligned();

                    let eval1 = |yt: &BlockQ8K| -> __m256i {
                        let qp = yt.qs.as_ptr();
                        let q0 = _mm512_loadu_si512(qp as *const __m512i);
                        let q1 = _mm512_loadu_si512(qp.add(64) as *const __m512i);
                        let q2 = _mm512_loadu_si512(qp.add(128) as *const __m512i);
                        let q3 = _mm512_loadu_si512(qp.add(192) as *const __m512i);
                        let dp0 = _mm512_dpbusd_epi32(zero, w0, _mm512_mask_sub_epi8(q0, m0, zero, q0));
                        let dp1 = _mm512_dpbusd_epi32(zero, w1, _mm512_mask_sub_epi8(q1, m1, zero, q1));
                        let dp2 = _mm512_dpbusd_epi32(zero, w2, _mm512_mask_sub_epi8(q2, m2, zero, q2));
                        let dp3 = _mm512_dpbusd_epi32(zero, w3, _mm512_mask_sub_epi8(q3, m3, zero, q3));
                        let az = _mm512_add_epi32(
                            _mm512_madd_epi16(_mm512_packs_epi32(dp0, dp1), sc_z01),
                            _mm512_madd_epi16(_mm512_packs_epi32(dp2, dp3), sc_z23),
                        );
                        fold512_to_256(az)
                    };

                    let mut t = 0usize;
                    while t + 4 <= m_tok {
                        let y0 = &*yb_k.add(t);
                        let y1 = &*yb_k.add(t + 1);
                        let y2 = &*yb_k.add(t + 2);
                        let y3 = &*yb_k.add(t + 3);
                        let tot4 = hsum256_4x_epi32(eval1(y0), eval1(y1), eval1(y2), eval1(y3));
                        let d4 = _mm_set_ps(y3.d, y2.d, y1.d, y0.d);
                        let cur = _mm_loadu_ps(sum[k].as_ptr().add(t));
                        _mm_storeu_ps(
                            sum[k].as_mut_ptr().add(t),
                            _mm_fmadd_ps(_mm_mul_ps(wd4, d4), _mm_cvtepi32_ps(tot4), cur),
                        );
                        t += 4;
                    }
                    while t < m_tok {
                        let y0 = &*yb_k.add(t);
                        let tot = hsum256_epi32(eval1(y0));
                        let cur = *sum[k].get_unchecked(t);
                        *sum[k].get_unchecked_mut(t) = (wd * y0.d).mul_add(tot as f32, cur);
                        t += 1;
                    }
                }
            }
            for t in 0..m_tok {
                for k in k0..k1 {
                    *out_ptr.add(t * out_stride + r_base + k) = *sum[k].get_unchecked(t);
                }
            }
        }
    }

    #[inline(always)]
    pub unsafe fn dispatch_iq2_xs_r4<const GATHER: bool>(
        mat: *const BlockIq2XsR4,
        nb: usize,
        row_start: usize,
        row_end: usize,
        packed: *const BlockQ8K,
        m: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        match m {
            1 => matmul_iq2_xs_r4_m1::<GATHER>(mat, nb, row_start, row_end, packed, out_ptr.add(row_start)),
            2 => matmul_iq2_xs_r4_mt::<2, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            3 => matmul_iq2_xs_r4_mt::<3, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            4 => matmul_iq2_xs_r4_mt::<4, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            5 => matmul_iq2_xs_r4_mt::<5, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            6 => matmul_iq2_xs_r4_mt::<6, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            7 => matmul_iq2_xs_r4_mt::<7, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            8 => matmul_iq2_xs_r4_mt::<8, GATHER>(mat, nb, row_start, row_end, packed, out_ptr, out_stride),
            _ => matmul_iq2_xs_r4_general::<GATHER>(mat, nb, row_start, row_end, packed, m, out_ptr, out_stride),
        }
    }
}

/// Lock-free generation-counter worker pool with hybrid spin-then-park and background leader support.
#[cfg(target_os = "linux")]
unsafe fn pin_to_core(core_id: usize) {
    let mut set: [u64; 16] = [0; 16];
    let word = core_id / 64;
    let bit = core_id % 64;
    if word < set.len() {
        set[word] = 1u64 << bit;
        extern "C" {
            fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
        }
        let _ = sched_setaffinity(0, core::mem::size_of_val(&set), set.as_ptr());
    }
}

#[cfg(not(target_os = "linux"))]
unsafe fn pin_to_core(_core_id: usize) {}

#[repr(align(64))]
struct CachePadded<T>(T);

struct PoolShared {
    n_threads: usize,
    stop: AtomicBool,
    gen: AtomicU64,
    skip_leader: AtomicBool,
    total_items: AtomicUsize,
    task_fn: AtomicUsize,
    task_ctx: AtomicUsize,
    parked_workers: AtomicUsize,
    // Isolate hot 12-core contended atomics on dedicated 64B cache lines from read-mostly dispatch fields.
    next_item: CachePadded<AtomicUsize>,
    done: CachePadded<AtomicUsize>,
    mu: Mutex<()>,
    cv_work: Condvar,

    bg_gen: AtomicU64,
    bg_done: AtomicBool,
    bg_fn: AtomicUsize,
    bg_ctx: AtomicUsize,
    bg_mu: Mutex<()>,
    bg_cv: Condvar,
}

impl PoolShared {
    fn wake_workers_if_parked(&self) {
        if self.parked_workers.load(Ordering::SeqCst) > 0 {
            let _lk = self.mu.lock().unwrap();
            self.cv_work.notify_all();
        }
    }

    fn dispatch_range(&self, items: usize, ctx_addr: usize, invoke_addr: usize, workers_only: bool) {
        let workers = self.n_threads.saturating_sub(1);
        let expected_done = if workers_only {
            workers.saturating_sub(1)
        } else {
            workers
        };
        self.skip_leader.store(workers_only, Ordering::Release);
        self.done.0.store(0, Ordering::Relaxed);
        self.next_item.0.store(0, Ordering::Relaxed);
        self.total_items.store(items, Ordering::Relaxed);
        self.task_fn.store(invoke_addr, Ordering::Relaxed);
        self.task_ctx.store(ctx_addr, Ordering::Relaxed);
        if expected_done > 0 {
            self.gen.fetch_add(1, Ordering::SeqCst);
            self.wake_workers_if_parked();
        }

        let exec: fn(usize, usize) = unsafe { core::mem::transmute(invoke_addr) };
        loop {
            let idx = self.next_item.0.fetch_add(1, Ordering::Relaxed);
            if idx >= items {
                break;
            }
            exec(ctx_addr, idx);
        }
        while self.done.0.load(Ordering::Acquire) < expected_done {
            core::hint::spin_loop();
        }
    }
}

pub struct Dsv41CpuPool {
    sh: Arc<PoolShared>,
    handles: Vec<JoinHandle<()>>,
}

impl Dsv41CpuPool {
    pub fn global(n_threads: usize) -> &'static Self {
        static POOL: OnceLock<Dsv41CpuPool> = OnceLock::new();
        POOL.get_or_init(|| Self::new(n_threads))
    }

    pub fn new(n_threads: usize) -> Self {
        let n_threads = n_threads.max(1);
        let sh = Arc::new(PoolShared {
            n_threads,
            stop: AtomicBool::new(false),
            gen: AtomicU64::new(0),
            skip_leader: AtomicBool::new(false),
            total_items: AtomicUsize::new(0),
            task_fn: AtomicUsize::new(0),
            task_ctx: AtomicUsize::new(0),
            parked_workers: AtomicUsize::new(0),
            next_item: CachePadded(AtomicUsize::new(0)),
            done: CachePadded(AtomicUsize::new(0)),
            mu: Mutex::new(()),
            cv_work: Condvar::new(),
            bg_gen: AtomicU64::new(0),
            bg_done: AtomicBool::new(true),
            bg_fn: AtomicUsize::new(0),
            bg_ctx: AtomicUsize::new(0),
            bg_mu: Mutex::new(()),
            bg_cv: Condvar::new(),
        });
        let workers = n_threads.saturating_sub(1);
        let leader_tid = workers;
        let mut handles = Vec::with_capacity(workers);

        for tid in 1..=workers {
            let s = Arc::clone(&sh);
            let worker_pool = PoolRef { sh: Arc::clone(&sh) };
            handles.push(thread::spawn(move || {
                unsafe { pin_to_core(tid) };
                let mut seen_g = 0u64;
                let mut seen_bg = 0u64;
                let mut spins = 0u32;
                loop {
                    if s.stop.load(Ordering::Relaxed) {
                        return;
                    }
                    let g_ready = s.gen.load(Ordering::Acquire) != seen_g;
                    let bg_ready = tid == leader_tid && s.bg_gen.load(Ordering::Acquire) != seen_bg;
                    if !g_ready && !bg_ready {
                        // Execute at most ONE tiny 32-row (~12-18 us) async `_R4` repack chunk
                        // while idle between GPU layers (zero extra OS threads, zero contention
                        // during `moe_cpu_tail`, immediate yield back to `g_ready`/`bg_ready`).
                        if repack_r4::has_idle_repack_work()
                            && repack_r4::run_one_idle_repack_chunk()
                        {
                            spins = 0;
                            continue;
                        }
                        if spins < 262_144 {
                            spins += 1;
                            core::hint::spin_loop();
                            continue;
                        }
                        s.parked_workers.fetch_add(1, Ordering::SeqCst);
                        let mut lk = s.mu.lock().unwrap();
                        while !s.stop.load(Ordering::Acquire)
                            && s.gen.load(Ordering::Acquire) == seen_g
                            && (tid != leader_tid || s.bg_gen.load(Ordering::Acquire) == seen_bg)
                            && !repack_r4::has_idle_repack_work()
                        {
                            lk = s.cv_work.wait(lk).unwrap();
                        }
                        drop(lk);
                        s.parked_workers.fetch_sub(1, Ordering::SeqCst);
                        spins = 0;
                        continue;
                    }
                    spins = 0;

                    if tid == leader_tid {
                        let bg_now = s.bg_gen.load(Ordering::Acquire);
                        if bg_now != seen_bg {
                            seen_bg = bg_now;
                            let bf_addr = s.bg_fn.load(Ordering::Relaxed);
                            let bc_addr = s.bg_ctx.load(Ordering::Relaxed);
                            let bf: fn(&PoolRef, usize) = unsafe { core::mem::transmute(bf_addr) };
                            bf(&worker_pool, bc_addr);
                            seen_g = s.gen.load(Ordering::Acquire);
                            s.bg_done.store(true, Ordering::SeqCst);
                            {
                                let _lk = s.bg_mu.lock().unwrap();
                                s.bg_cv.notify_all();
                            }
                            continue;
                        }
                    }

                    let g_now = s.gen.load(Ordering::Acquire);
                    if g_now != seen_g {
                        seen_g = g_now;
                        if !(tid == leader_tid && s.skip_leader.load(Ordering::Acquire)) {
                            let f_addr = s.task_fn.load(Ordering::Relaxed);
                            let c_addr = s.task_ctx.load(Ordering::Relaxed);
                            let f: fn(usize, usize) = unsafe { core::mem::transmute(f_addr) };
                            let tot = s.total_items.load(Ordering::Relaxed);
                            loop {
                                let idx = s.next_item.0.fetch_add(1, Ordering::Relaxed);
                                if idx >= tot {
                                    break;
                                }
                                f(c_addr, idx);
                            }
                            s.done.0.fetch_add(1, Ordering::Release);
                        }
                    }
                }
            }));
        }
        unsafe { pin_to_core(0) };
        Self { sh, handles }
    }

    pub fn parallel_for<C: Sync>(&self, items: usize, ctx: &C, func: fn(&C, usize)) {
        if items == 0 {
            return;
        }
        if self.sh.n_threads <= 1 {
            for i in 0..items {
                func(ctx, i);
            }
            return;
        }
        struct Call<'a, C> {
            ctx: &'a C,
            func: fn(&C, usize),
        }
        fn invoke<C>(ca: usize, idx: usize) {
            let call = unsafe { &*(ca as *const Call<'_, C>) };
            (call.func)(call.ctx, idx);
        }
        let call = Call { ctx, func };
        self.sh.dispatch_range(
            items,
            (&call as *const Call<'_, C>) as usize,
            invoke::<C> as *const () as usize,
            false,
        );
    }

    /// Execute `func(PoolRef, ctx_addr)` asynchronously on worker cores (`1..n_threads-1`)
    /// so core `0` stays free to drive PCIe + GPU work. Caller must invoke [`wait_bg`] before
    /// reading outputs or scheduling another `parallel_for` / `spawn_bg`.
    ///
    /// # Safety
    /// `ctx_addr` must remain valid until [`wait_bg`] completes.
    pub unsafe fn spawn_bg(&self, func: fn(&PoolRef, usize), ctx_addr: usize) {
        if self.sh.n_threads <= 1 {
            let r = PoolRef {
                sh: Arc::clone(&self.sh),
            };
            self.sh.bg_done.store(false, Ordering::SeqCst);
            func(&r, ctx_addr);
            self.sh.bg_done.store(true, Ordering::SeqCst);
            return;
        }
        debug_assert!(self.sh.bg_done.load(Ordering::Acquire), "overlapping bg job");
        self.sh.bg_done.store(false, Ordering::SeqCst);
        self.sh.bg_fn.store(func as *const () as usize, Ordering::Relaxed);
        self.sh.bg_ctx.store(ctx_addr, Ordering::Relaxed);
        self.sh.bg_gen.fetch_add(1, Ordering::SeqCst);
        self.sh.wake_workers_if_parked();
    }

    pub fn wait_bg(&self) {
        let mut spins = 0u32;
        while !self.sh.bg_done.load(Ordering::Acquire) {
            if spins < 131_072 {
                spins += 1;
                core::hint::spin_loop();
            } else {
                let mut lk = self.sh.bg_mu.lock().unwrap();
                while !self.sh.bg_done.load(Ordering::Acquire) {
                    lk = self.sh.bg_cv.wait(lk).unwrap();
                }
                break;
            }
        }
    }

    #[inline]
    pub fn n_threads(&self) -> usize {
        self.sh.n_threads
    }

    #[inline]
    pub fn wake_idle_workers(&self) {
        self.sh.wake_workers_if_parked();
    }
}

#[derive(Clone)]
pub struct PoolRef {
    sh: Arc<PoolShared>,
}

impl PoolRef {
    #[inline]
    pub fn n_threads(&self) -> usize {
        self.sh.n_threads
    }

    #[inline]
    pub fn wake_idle_workers(&self) {
        self.sh.wake_workers_if_parked();
    }

    /// Execute `items` across worker cores (`1..=workers`, leaving core `0` untouched).
    pub fn parallel_for_workers<C: Sync>(&self, items: usize, ctx: &C, func: fn(&C, usize)) {
        if items == 0 {
            return;
        }
        if self.sh.n_threads <= 2 {
            for i in 0..items {
                func(ctx, i);
            }
            return;
        }
        struct Call<'a, C> {
            ctx: &'a C,
            func: fn(&C, usize),
        }
        fn invoke<C>(ca: usize, idx: usize) {
            let call = unsafe { &*(ca as *const Call<'_, C>) };
            (call.func)(call.ctx, idx);
        }
        let call = Call { ctx, func };
        self.sh.dispatch_range(
            items,
            (&call as *const Call<'_, C>) as usize,
            invoke::<C> as *const () as usize,
            true,
        );
    }
}

impl Drop for Dsv41CpuPool {
    fn drop(&mut self) {
        self.wait_bg();
        self.sh.stop.store(true, Ordering::SeqCst);
        {
            let _lk = self.sh.mu.lock().unwrap();
            self.sh.cv_work.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Evaluate one routed expert (`gate + up -> clamped SwiGLU -> down`) across `M=1..8` tokens
/// (`inputs[m]`: slice of `n_embd` f32s; `out[m]` accumulates `weights[m] * expert_out[m]`).
pub fn eval_routed_expert_mt(
    pool: &Dsv41CpuPool,
    n_embd: usize,
    n_ff: usize,
    gate_ty: GgmlType,
    gate_exp_bytes: &[u8],
    up_ty: GgmlType,
    up_exp_bytes: &[u8],
    down_ty: GgmlType,
    down_exp_bytes: &[u8],
    clamp_limit: f32,
    y_in: &[Vec<BlockQ8K>],
    out_down: &mut [f32],
) {
    let m = y_in.len();
    assert!(m >= 1 && m <= 8);
    assert_eq!(out_down.len(), m * n_embd);

    let nb_in = n_embd / QK_K;
    let nb_ff = n_ff / QK_K;
    let gate_rb = gate_ty.nbytes(n_embd).unwrap();
    let up_rb = up_ty.nbytes(n_embd).unwrap();
    let down_rb = down_ty.nbytes(n_ff).unwrap();
    let y_refs: Vec<&[BlockQ8K]> = y_in.iter().map(|v| v.as_slice()).collect();

    let mut hidden = vec![0.0f32; m * n_ff];
    const RB: usize = 64;
    let n_gu_chunks = (n_ff + RB - 1) / RB;

    struct GuCtx<'a> {
        n_ff: usize,
        gate_ty: GgmlType,
        gate_bytes: &'a [u8],
        gate_rb: usize,
        up_ty: GgmlType,
        up_bytes: &'a [u8],
        up_rb: usize,
        y_refs: &'a [&'a [BlockQ8K]],
        clamp: f32,
        hidden_ptr: usize,
    }
    let gu_ctx = GuCtx {
        n_ff,
        gate_ty,
        gate_bytes: gate_exp_bytes,
        gate_rb,
        up_ty,
        up_bytes: up_exp_bytes,
        up_rb,
        y_refs: &y_refs,
        clamp: clamp_limit,
        hidden_ptr: hidden.as_mut_ptr() as usize,
    };

    pool.parallel_for(n_gu_chunks, &gu_ctx, |ctx, chunk_idx| {
        let r0 = chunk_idx * RB;
        let r1 = (r0 + RB).min(ctx.n_ff);
        let m = ctx.y_refs.len();
        let mut g_buf = [0.0f32; 8 * RB];
        let mut u_buf = [0.0f32; 8 * RB];
        for (i, r) in (r0..r1).enumerate() {
            let mut g_tmp = [0.0f32; 8];
            let mut u_tmp = [0.0f32; 8];
            dot_row_mt(
                ctx.gate_ty,
                &ctx.gate_bytes[r * ctx.gate_rb..(r + 1) * ctx.gate_rb],
                ctx.y_refs,
                &mut g_tmp[..m],
            );
            dot_row_mt(
                ctx.up_ty,
                &ctx.up_bytes[r * ctx.up_rb..(r + 1) * ctx.up_rb],
                ctx.y_refs,
                &mut u_tmp[..m],
            );
            for t in 0..m {
                g_buf[t * RB + i] = g_tmp[t];
                u_buf[t * RB + i] = u_tmp[t];
            }
        }
        let hid_base = ctx.hidden_ptr as *mut f32;
        for t in 0..m {
            for (i, r) in (r0..r1).enumerate() {
                let gv = g_buf[t * RB + i];
                let uv = u_buf[t * RB + i].clamp(-ctx.clamp, ctx.clamp);
                let sig = 1.0f32 / (1.0f32 + (-gv).exp());
                let silu = (gv * sig).min(ctx.clamp);
                unsafe {
                    *hid_base.add(t * ctx.n_ff + r) = silu * uv;
                }
            }
        }
    });

    let mut q_hid = vec![vec![BlockQ8K::default(); nb_ff]; m];
    for t in 0..m {
        crate::quants::quantize_row_q8_k(&hidden[t * n_ff..(t + 1) * n_ff], &mut q_hid[t]);
    }
    let yh_refs: Vec<&[BlockQ8K]> = q_hid.iter().map(|v| v.as_slice()).collect();

    struct DownCtx<'a> {
        n_embd: usize,
        down_ty: GgmlType,
        down_bytes: &'a [u8],
        down_rb: usize,
        yh_refs: &'a [&'a [BlockQ8K]],
        out_ptr: usize,
    }
    let d_ctx = DownCtx {
        n_embd,
        down_ty,
        down_bytes: down_exp_bytes,
        down_rb,
        yh_refs: &yh_refs,
        out_ptr: out_down.as_mut_ptr() as usize,
    };
    let n_d_chunks = (n_embd + RB - 1) / RB;
    pool.parallel_for(n_d_chunks, &d_ctx, |ctx, chunk_idx| {
        let r0 = chunk_idx * RB;
        let r1 = (r0 + RB).min(ctx.n_embd);
        let m = ctx.yh_refs.len();
        let out_base = ctx.out_ptr as *mut f32;
        let mut tmp = [0.0f32; 8];
        for r in r0..r1 {
            dot_row_mt(
                ctx.down_ty,
                &ctx.down_bytes[r * ctx.down_rb..(r + 1) * ctx.down_rb],
                ctx.yh_refs,
                &mut tmp[..m],
            );
            for t in 0..m {
                unsafe {
                    *out_base.add(t * ctx.n_embd + r) = tmp[t];
                }
            }
        }
    });
    let _ = (nb_in, QK_K);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quants::quantize_row_q8_k;

    #[test]
    fn avx512_matches_scalar_if_available() {
        let nb = 4usize; // 1024 cols
        let n = nb * QK_K;
        let mut y_vecs = Vec::new();
        for t in 0..4 {
            let mut x = vec![0.0f32; n];
            for (i, v) in x.iter_mut().enumerate() {
                *v = (((i + t * 17) as f32) * 0.073).sin() * 1.3;
            }
            let mut q = vec![BlockQ8K::default(); nb];
            quantize_row_q8_k(&x, &mut q);
            y_vecs.push(q);
        }
        let y_refs: Vec<&[BlockQ8K]> = y_vecs.iter().map(|v| v.as_slice()).collect();

        // Test IQ2_XXS
        let mut w_xxs = vec![0u8; nb * 66];
        for i in 0..nb {
            w_xxs[i * 66..i * 66 + 2].copy_from_slice(&0x3a00u16.to_le_bytes());
            for k in 2..66 {
                w_xxs[i * 66 + k] = ((i * 19 + k * 41) & 0xff) as u8;
            }
        }
        let mut mt_out = [0.0f32; 4];
        dot_row_mt(GgmlType::IQ2_XXS, &w_xxs, &y_refs, &mut mt_out);
        for t in 0..4 {
            let sc = dot_iq2_xxs_q8_k_scalar(&w_xxs, y_refs[t]);
            assert!((mt_out[t] - sc).abs() < 1e-3, "iq2_xxs tok {t}: {} vs {sc}", mt_out[t]);
        }

        // Test IQ2_XS
        let mut w_xs = vec![0u8; nb * 74];
        for i in 0..nb {
            w_xs[i * 74..i * 74 + 2].copy_from_slice(&0x3b00u16.to_le_bytes());
            for k in 2..74 {
                w_xs[i * 74 + k] = ((i * 23 + k * 37) & 0xff) as u8;
            }
        }
        dot_row_mt(GgmlType::IQ2_XS, &w_xs, &y_refs, &mut mt_out);
        for t in 0..4 {
            let sc = dot_iq2_xs_q8_k_scalar(&w_xs, y_refs[t]);
            assert!((mt_out[t] - sc).abs() < 1e-3, "iq2_xs tok {t}: {} vs {sc}", mt_out[t]);
        }

        // Test IQ1_M
        let mut w_iq1 = vec![0u8; nb * 56];
        for i in 0..nb {
            for k in 0..56 {
                w_iq1[i * 56 + k] = ((i * 31 + k * 59) & 0xff) as u8;
            }
            for s in 0..4 {
                w_iq1[i * 56 + 48 + s * 2 + 1] = 0x3c;
            }
        }
        dot_row_mt(GgmlType::IQ1_M, &w_iq1, &y_refs, &mut mt_out);
        for t in 0..4 {
            let sc = dot_iq1_m_q8_k_scalar(&w_iq1, y_refs[t]);
            assert!((mt_out[t] - sc).abs() < 1e-3, "iq1_m tok {t}: {} vs {sc}", mt_out[t]);
        }

        // Verify block-major packed matmul across m=7 (exercises 4-token unrolled + 3-token tail)
        let m_pack = 7usize;
        let mut y_pvecs = Vec::new();
        for t in 0..m_pack {
            let mut x = vec![0.0f32; n];
            for (i, v) in x.iter_mut().enumerate() {
                *v = (((i + t * 23) as f32) * 0.061).cos() * 1.4;
            }
            let mut q = vec![BlockQ8K::default(); nb];
            quantize_row_q8_k(&x, &mut q);
            y_pvecs.push(q);
        }
        let mut packed = vec![BlockQ8K::default(); nb * m_pack];
        for i in 0..nb {
            for t in 0..m_pack {
                packed[i * m_pack + t] = y_pvecs[t][i];
            }
        }
        let y_prefs: Vec<&[BlockQ8K]> = y_pvecs.iter().map(|v| v.as_slice()).collect();
        for (ty, row_b) in [
            (GgmlType::IQ2_XXS, &w_xxs),
            (GgmlType::IQ2_XS, &w_xs),
            (GgmlType::IQ1_M, &w_iq1),
        ] {
            let mut mat = Vec::with_capacity(row_b.len() * 3);
            for _ in 0..3 {
                mat.extend_from_slice(row_b);
            }
            let mut out_ref = vec![0.0f32; m_pack * 3];
            let mut out_pack = vec![0.0f32; m_pack * 3];
            unsafe {
                matmul_rows_mt_ptr(ty, &mat, row_b.len(), 0, 3, &y_prefs, out_ref.as_mut_ptr(), 3);
                matmul_rows_packed_ptr(ty, &mat, row_b.len(), 0, 3, packed.as_ptr(), nb, m_pack, out_pack.as_mut_ptr(), 3);
            }
            for i in 0..out_ref.len() {
                assert!((out_ref[i] - out_pack[i]).abs() < 1e-4, "{ty:?} packed[{i}]: {} vs {}", out_pack[i], out_ref[i]);
            }
            // On x86_64 AVX-512, also explicitly verify GATHER=true matches GATHER=false bit-for-bit!
            #[cfg(target_arch = "x86_64")]
            if has_cascadelake_vnni() {
                let mut out_g1 = vec![0.0f32; 3];
                let mut out_s1 = vec![0.0f32; 3];
                let mut out_gp = vec![0.0f32; m_pack * 3];
                unsafe {
                    match ty {
                        GgmlType::IQ2_XXS => {
                            avx512::matmul_iq2_xxs_m1_2rows::<true>(&mat, row_b.len(), 0, 3, &y_pvecs[0], out_g1.as_mut_ptr());
                            avx512::matmul_iq2_xxs_m1_2rows::<false>(&mat, row_b.len(), 0, 3, &y_pvecs[0], out_s1.as_mut_ptr());
                            avx512::matmul_iq2_xxs_packed::<true>(&mat, row_b.len(), 0, 3, packed.as_ptr(), nb, m_pack, out_gp.as_mut_ptr(), 3);
                        }
                        GgmlType::IQ2_XS => {
                            avx512::matmul_iq2_xs_m1_2rows::<true>(&mat, row_b.len(), 0, 3, &y_pvecs[0], out_g1.as_mut_ptr());
                            avx512::matmul_iq2_xs_m1_2rows::<false>(&mat, row_b.len(), 0, 3, &y_pvecs[0], out_s1.as_mut_ptr());
                            avx512::matmul_iq2_xs_packed::<true>(&mat, row_b.len(), 0, 3, packed.as_ptr(), nb, m_pack, out_gp.as_mut_ptr(), 3);
                        }
                        GgmlType::IQ1_M => {
                            avx512::matmul_iq1_m_m1_2rows::<true>(&mat, row_b.len(), 0, 3, &y_pvecs[0], out_g1.as_mut_ptr());
                            avx512::matmul_iq1_m_m1_2rows::<false>(&mat, row_b.len(), 0, 3, &y_pvecs[0], out_s1.as_mut_ptr());
                            avx512::matmul_iq1_m_packed::<true>(&mat, row_b.len(), 0, 3, packed.as_ptr(), nb, m_pack, out_gp.as_mut_ptr(), 3);
                        }
                        _ => unreachable!(),
                    }
                }
                for r in 0..3 {
                    assert_eq!(out_g1[r].to_bits(), out_s1[r].to_bits(), "{ty:?} gather m1 bit mismatch row {r}");
                }
                for i in 0..out_ref.len() {
                    assert!((out_ref[i] - out_gp[i]).abs() < 1e-4, "{ty:?} gather packed[{i}]: {} vs {}", out_gp[i], out_ref[i]);
                }
            }
        }
    }

    #[test]
    fn cpu_pool_bg_workers_and_fg_parallel_for() {
        let pool = Dsv41CpuPool::new(4);
        let mut out = vec![0usize; 64];
        struct BgCtx {
            ptr: usize,
            len: usize,
        }
        fn bg_driver(pr: &PoolRef, ca: usize) {
            let c = unsafe { &*(ca as *const BgCtx) };
            pr.parallel_for_workers(c.len, c, |ctx, i| unsafe {
                *(ctx.ptr as *mut usize).add(i) = i * 3 + 7;
            });
        }
        let ctx = BgCtx {
            ptr: out.as_mut_ptr() as usize,
            len: out.len(),
        };
        unsafe {
            pool.spawn_bg(bg_driver, (&ctx as *const BgCtx) as usize);
        }
        pool.wait_bg();
        for (i, &v) in out.iter().enumerate() {
            assert_eq!(v, i * 3 + 7);
        }

        pool.parallel_for(out.len(), &ctx, |c, i| unsafe {
            *(c.ptr as *mut usize).add(i) += 1;
        });
        for (i, &v) in out.iter().enumerate() {
            assert_eq!(v, i * 3 + 8);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn swar_parity_signs_matches_ksigns_table() {
        use crate::tables::KSIGNS_IQ2XS;
        for base in (0..128usize).step_by(8) {
            let mut lo7 = 0u64;
            for j in 0..8 {
                lo7 |= ((base + j) as u64) << (j * 8);
            }
            let got = avx512::parity_signs_u64(lo7).to_le_bytes();
            for j in 0..8 {
                assert_eq!(got[j], KSIGNS_IQ2XS[base + j], "mismatch at idx={}", base + j);
            }
        }
    }

    fn make_raw_mat(ty: GgmlType, nrows: usize, nb: usize) -> (Vec<u8>, usize) {
        let rb = ty.nbytes(nb * QK_K).unwrap();
        let mut raw = vec![0u8; nrows * rb];
        let bsz = rb / nb;
        for r in 0..nrows {
            for i in 0..nb {
                let off = r * rb + i * bsz;
                match ty {
                    GgmlType::IQ2_XXS => {
                        // Realistic f16 super-scale (~0.015..0.03) matching DeepSeek-V4.1 weights
                        let d16 = 0x2200u16.wrapping_add(((r * 13 + i * 7) & 0x03ff) as u16);
                        raw[off..off + 2].copy_from_slice(&d16.to_le_bytes());
                        for k in 2..66 {
                            raw[off + k] = ((r * 41 + i * 19 + k * 29 + 7) & 0xff) as u8;
                        }
                    }
                    GgmlType::IQ2_XS => {
                        let d16 = 0x2200u16.wrapping_add(((r * 17 + i * 11) & 0x03ff) as u16);
                        raw[off..off + 2].copy_from_slice(&d16.to_le_bytes());
                        for k in 2..74 {
                            raw[off + k] = ((r * 53 + i * 23 + k * 37 + 11) & 0xff) as u8;
                        }
                    }
                    GgmlType::IQ1_M => {
                        for k in 0..56 {
                            raw[off + k] = ((r * 31 + i * 17 + k * 59 + 5) & 0xff) as u8;
                        }
                        // Realistic finite f16 super-scale across upper nibbles of sc[0..4] (0x2222)
                        for s in 0..4 {
                            raw[off + 48 + s * 2 + 1] = (raw[off + 48 + s * 2 + 1] & 0x0f) | 0x20;
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }
        (raw, rb)
    }

    #[test]
    fn r4_matches_scalar_across_formats_m1_to_m16_and_non_mult4_rows() {
        let nb = 4usize; // 1024 cols
        let n = nb * QK_K;
        let max_m = 16usize;
        let mut y_vecs = Vec::with_capacity(max_m);
        for t in 0..max_m {
            let mut x = vec![0.0f32; n];
            for (i, v) in x.iter_mut().enumerate() {
                *v = (((i * 7 + t * 23) as f32) * 0.057).sin() * 1.35;
            }
            let mut q = vec![BlockQ8K::default(); nb];
            quantize_row_q8_k(&x, &mut q);
            y_vecs.push(q);
        }

        // Test multiple non-multiple-of-4 row counts and multiple-of-4 row counts
        for ty in [GgmlType::IQ1_M, GgmlType::IQ2_XXS, GgmlType::IQ2_XS] {
            for nrows in [1usize, 3, 5, 13, 16] {
                let (raw, rb) = make_raw_mat(ty, nrows, nb);
                let r4 = repack_r4::AlignedR4Buf::from_raw(ty, &raw, nrows, nb);

                // Scalar reference on every (tok, row)
                let mut ref_all = vec![0.0f32; max_m * nrows];
                for t in 0..max_m {
                    for r in 0..nrows {
                        let row = &raw[r * rb..(r + 1) * rb];
                        ref_all[t * nrows + r] = match ty {
                            GgmlType::IQ1_M => dot_iq1_m_q8_k_scalar(row, &y_vecs[t]),
                            GgmlType::IQ2_XXS => dot_iq2_xxs_q8_k_scalar(row, &y_vecs[t]),
                            GgmlType::IQ2_XS => dot_iq2_xs_q8_k_scalar(row, &y_vecs[t]),
                            _ => unreachable!(),
                        };
                    }
                }

                // Verify matmul_r4_m1_slice on full range AND unaligned sub-slice
                let mut out_m1 = vec![99.0f32; nrows];
                let mut out_m1_sc = vec![0.0f32; nrows];
                unsafe {
                    matmul_r4_m1_slice(ty, r4.as_ptr(), nb, 0, nrows, &y_vecs[0], &mut out_m1);
                    match ty {
                        GgmlType::IQ1_M => repack_r4::matmul_iq1_m_r4_scalar(r4.as_ptr() as *const BlockIq1MR4, nb, 0, nrows, y_vecs[0].as_ptr(), 1, out_m1_sc.as_mut_ptr(), nrows),
                        GgmlType::IQ2_XXS => repack_r4::matmul_iq2_xxs_r4_scalar(r4.as_ptr() as *const BlockIq2XxsR4, nb, 0, nrows, y_vecs[0].as_ptr(), 1, out_m1_sc.as_mut_ptr(), nrows),
                        GgmlType::IQ2_XS => repack_r4::matmul_iq2_xs_r4_scalar(r4.as_ptr() as *const BlockIq2XsR4, nb, 0, nrows, y_vecs[0].as_ptr(), 1, out_m1_sc.as_mut_ptr(), nrows),
                        _ => unreachable!(),
                    }
                }
                for r in 0..nrows {
                    assert_eq!(
                        out_m1[r].to_bits(),
                        out_m1_sc[r].to_bits(),
                        "{ty:?} nrows={nrows} m1_slice r={r} bit mismatch vs R4 scalar: {} vs {}",
                        out_m1[r],
                        out_m1_sc[r]
                    );
                    let err = (out_m1[r] - ref_all[r]).abs();
                    let tol = 1e-5f32 * ref_all[r].abs().max(1.0);
                    assert!(
                        err < tol,
                        "{ty:?} nrows={nrows} m1_slice r={r}: got {} vs ref {} (err={err:.2e}, tol={tol:.2e})",
                        out_m1[r],
                        ref_all[r]
                    );
                }
                if nrows >= 5 {
                    let r0 = 1usize;
                    let r1 = nrows - 1;
                    let mut sub = vec![-77.0f32; r1 - r0];
                    unsafe {
                        matmul_r4_m1_slice(ty, r4.as_ptr(), nb, r0, r1, &y_vecs[0], &mut sub);
                    }
                    for r in r0..r1 {
                        assert_eq!(sub[r - r0].to_bits(), out_m1_sc[r].to_bits());
                        let err = (sub[r - r0] - ref_all[r]).abs();
                        let tol = 1e-5f32 * ref_all[r].abs().max(1.0);
                        assert!(
                            err < tol,
                            "{ty:?} nrows={nrows} sub_slice r={r}: got {} vs ref {} (err={err:.2e})",
                            sub[r - r0],
                            ref_all[r]
                        );
                    }
                }

                // Verify M = 1, 2, 3, 4, 6, 8 (and 5, 7, 9, 12, 16 on nrows=13)
                let ms: &[usize] = if nrows == 13 {
                    &[1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16]
                } else {
                    &[1, 2, 3, 4, 6, 8]
                };
                for &m in ms {
                    let mut packed = vec![BlockQ8K::default(); nb * m];
                    for i in 0..nb {
                        for t in 0..m {
                            packed[i * m + t] = y_vecs[t][i];
                        }
                    }
                    let mut out = vec![-123.0f32; m * nrows];
                    let mut out_sc = vec![0.0f32; m * nrows];
                    unsafe {
                        matmul_r4_packed_ptr(
                            ty,
                            r4.as_ptr(),
                            nb,
                            0,
                            nrows,
                            packed.as_ptr(),
                            m,
                            out.as_mut_ptr(),
                            nrows,
                        );
                        match ty {
                            GgmlType::IQ1_M => repack_r4::matmul_iq1_m_r4_scalar(r4.as_ptr() as *const BlockIq1MR4, nb, 0, nrows, packed.as_ptr(), m, out_sc.as_mut_ptr(), nrows),
                            GgmlType::IQ2_XXS => repack_r4::matmul_iq2_xxs_r4_scalar(r4.as_ptr() as *const BlockIq2XxsR4, nb, 0, nrows, packed.as_ptr(), m, out_sc.as_mut_ptr(), nrows),
                            GgmlType::IQ2_XS => repack_r4::matmul_iq2_xs_r4_scalar(r4.as_ptr() as *const BlockIq2XsR4, nb, 0, nrows, packed.as_ptr(), m, out_sc.as_mut_ptr(), nrows),
                            _ => unreachable!(),
                        }
                    }
                    for t in 0..m {
                        for r in 0..nrows {
                            let got = out[t * nrows + r];
                            let sc = out_sc[t * nrows + r];
                            let exp = ref_all[t * nrows + r];
                            // Bit-exact against block-int FMA R4 scalar across ALL M = 1..=16!
                            assert_eq!(
                                got.to_bits(),
                                sc.to_bits(),
                                "{ty:?} nrows={nrows} M={m} t={t} r={r}: bit mismatch {got} vs {sc}"
                            );
                            let err = (got - exp).abs();
                            let tol = 1e-5f32 * exp.abs().max(1.0);
                            assert!(
                                err < tol,
                                "{ty:?} nrows={nrows} M={m} t={t} r={r}: got {got} vs ref {exp} (err={err:.2e}, tol={tol:.2e})"
                            );
                        }
                    }

                    // Also test sub-range slicing (row_start not multiple of 4, row_end not multiple of 4)
                    if nrows == 13 && (m == 1 || m == 4 || m == 6 || m == 12) {
                        let mut out_sub = vec![-999.0f32; m * nrows];
                        unsafe {
                            matmul_r4_packed_ptr(
                                ty,
                                r4.as_ptr(),
                                nb,
                                3,
                                11,
                                packed.as_ptr(),
                                m,
                                out_sub.as_mut_ptr(),
                                nrows,
                            );
                        }
                        for t in 0..m {
                            for r in 0..nrows {
                                if (3..11).contains(&r) {
                                    let exp = ref_all[t * nrows + r];
                                    let err = (out_sub[t * nrows + r] - exp).abs();
                                    let tol = 1e-5f32 * exp.abs().max(1.0);
                                    assert!(err < tol, "{ty:?} sub M={m} t={t} r={r}: err={err:.2e}");
                                } else {
                                    assert_eq!(out_sub[t * nrows + r], -999.0, "out-of-range clobber at t={t} r={r}");
                                }
                            }
                        }
                    }

                    // On x86_64 Cascade Lake-SP, verify GATHER=true and GATHER=false are 100% bit-exact!
                    #[cfg(target_arch = "x86_64")]
                    if has_cascadelake_vnni() && nrows == 13 {
                        let mut out_g = vec![0.0f32; m * nrows];
                        let mut out_s = vec![0.0f32; m * nrows];
                        unsafe {
                            match ty {
                                GgmlType::IQ1_M => {
                                    avx512::dispatch_iq1_m_r4::<true>(r4.as_ptr() as *const BlockIq1MR4, nb, 0, nrows, packed.as_ptr(), m, out_g.as_mut_ptr(), nrows);
                                    avx512::dispatch_iq1_m_r4::<false>(r4.as_ptr() as *const BlockIq1MR4, nb, 0, nrows, packed.as_ptr(), m, out_s.as_mut_ptr(), nrows);
                                }
                                GgmlType::IQ2_XXS => {
                                    avx512::dispatch_iq2_xxs_r4::<true>(r4.as_ptr() as *const BlockIq2XxsR4, nb, 0, nrows, packed.as_ptr(), m, out_g.as_mut_ptr(), nrows);
                                    avx512::dispatch_iq2_xxs_r4::<false>(r4.as_ptr() as *const BlockIq2XxsR4, nb, 0, nrows, packed.as_ptr(), m, out_s.as_mut_ptr(), nrows);
                                }
                                GgmlType::IQ2_XS => {
                                    avx512::dispatch_iq2_xs_r4::<true>(r4.as_ptr() as *const BlockIq2XsR4, nb, 0, nrows, packed.as_ptr(), m, out_g.as_mut_ptr(), nrows);
                                    avx512::dispatch_iq2_xs_r4::<false>(r4.as_ptr() as *const BlockIq2XsR4, nb, 0, nrows, packed.as_ptr(), m, out_s.as_mut_ptr(), nrows);
                                }
                                _ => unreachable!(),
                            }
                        }
                        for i in 0..out_g.len() {
                            assert_eq!(
                                out_g[i].to_bits(),
                                out_s[i].to_bits(),
                                "{ty:?} M={m} idx={i}: gather={} vs scalar_lut={}",
                                out_g[i],
                                out_s[i]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn r4_expert_cache_lazy_concurrent_and_eager() {
        let d = 512usize;
        let ff = 256usize;
        let n_exp = 8usize;
        let nb_x = d / QK_K;
        let nb_ff = ff / QK_K;
        let (g_one, g_rb) = make_raw_mat(GgmlType::IQ1_M, ff, nb_x);
        let (u_one, u_rb) = make_raw_mat(GgmlType::IQ2_XXS, ff, nb_x);
        let (d_one, d_rb) = make_raw_mat(GgmlType::IQ2_XS, d, nb_ff);
        let mut g_all = Vec::with_capacity(n_exp * g_one.len());
        let mut u_all = Vec::with_capacity(n_exp * u_one.len());
        let mut d_all = Vec::with_capacity(n_exp * d_one.len());
        for _ in 0..n_exp {
            g_all.extend_from_slice(&g_one);
            u_all.extend_from_slice(&u_one);
            d_all.extend_from_slice(&d_one);
        }
        let desc = repack_r4::RawLayerDesc {
            gate_ptr: g_all.as_ptr(),
            gate_ty: GgmlType::IQ1_M,
            gate_mat_bytes: ff * g_rb,
            up_ptr: u_all.as_ptr(),
            up_ty: GgmlType::IQ2_XXS,
            up_mat_bytes: ff * u_rb,
            down_ptr: d_all.as_ptr(),
            down_ty: GgmlType::IQ2_XS,
            down_mat_bytes: d * d_rb,
        };

        // 1) Lazy concurrent race: 8 threads simultaneously requesting experts 0..4
        let cache = Arc::new(repack_r4::R4ExpertCache::new(1, n_exp, d, ff));
        assert_eq!(cache.arena_bytes(), 0);
        assert_eq!(cache.repacked_experts(), 0);

        let mut handles = Vec::new();
        for _ in 0..8 {
            let c = Arc::clone(&cache);
            handles.push(thread::spawn(move || {
                let mut ptrs = Vec::new();
                for eid in 0..4 {
                    let p = unsafe { c.get_or_repack(0, eid, desc) };
                    ptrs.push((p.gate_ptr as usize, p.up_ptr as usize, p.down_ptr as usize));
                }
                ptrs
            }));
        }
        let results: Vec<Vec<(usize, usize, usize)>> =
            handles.into_iter().map(|h| h.join().unwrap()).collect();
        for r in &results[1..] {
            assert_eq!(r, &results[0], "concurrent threads must see identical repacked pointers");
        }
        assert_eq!(cache.repacked_experts(), 4);
        assert!(cache.arena_bytes() > 0);
        for eid in 4..n_exp {
            assert!(!cache.is_ready(0, eid));
        }

        // 2) Eager full repack finishes remaining 4 experts
        unsafe { cache.repack_all_eager(&[desc]) };
        assert_eq!(cache.repacked_experts(), n_exp);
        for eid in 0..n_exp {
            assert!(cache.is_ready(0, eid));
        }

        // 3) Bounded concurrent race: 8 threads competing for 8 experts with budget for only 3
        let exp_bytes = cache.expert_r4_bytes(&desc).unwrap();
        let cap3 = exp_bytes * 3;
        let bounded = Arc::new(repack_r4::R4ExpertCache::with_limits(
            1, n_exp, d, ff, cap3, 1, 8,
        ));
        let mut b_handles = Vec::new();
        for tid in 0..8usize {
            let c = Arc::clone(&bounded);
            b_handles.push(thread::spawn(move || {
                for step in 0..n_exp {
                    let eid = (tid + step) % n_exp;
                    let _ = unsafe { c.try_get_or_repack(0, eid, desc) };
                }
            }));
        }
        for h in b_handles {
            h.join().unwrap();
        }
        assert_eq!(bounded.repacked_experts(), 3);
        assert!(bounded.arena_bytes() <= cap3);
    }

    #[test]
    fn r4_nolut_matches_compact_and_scalar_m1_to_m16() {
        assert_eq!(core::mem::size_of::<BlockIq1MR4Nolut>(), 312);
        let nb = 4usize;
        let mut q_toks = vec![vec![BlockQ8K::default(); nb]; 16];
        for t in 0..16 {
            let mut x = vec![0.0f32; nb * QK_K];
            for (j, v) in x.iter_mut().enumerate() {
                *v = (((j * 17 + t * 23) as f32) * 0.041).sin() * 1.3;
            }
            quantize_row_q8_k(&x, &mut q_toks[t]);
        }

        for nrows in [1usize, 3, 5, 13, 16] {
            let (raw, rb) = make_raw_mat(GgmlType::IQ1_M, nrows, nb);
            let r4_compact =
                repack_r4::AlignedR4Buf::from_raw_ext(GgmlType::IQ1_M, &raw, nrows, nb, false);
            let r4_nolut =
                repack_r4::AlignedR4Buf::from_raw_ext(GgmlType::IQ1_M, &raw, nrows, nb, true);

            for m in 1..=16 {
                let mut packed = vec![BlockQ8K::default(); nb * m];
                for i in 0..nb {
                    for t in 0..m {
                        packed[i * m + t] = q_toks[t][i];
                    }
                }
                let mut out_compact = vec![0.0f32; m * nrows];
                let mut out_nolut = vec![0.0f32; m * nrows];
                unsafe {
                    matmul_r4_packed_ptr_ext(
                        GgmlType::IQ1_M,
                        r4_compact.as_ptr(),
                        nb,
                        0,
                        nrows,
                        packed.as_ptr(),
                        m,
                        out_compact.as_mut_ptr(),
                        nrows,
                        false,
                    );
                    matmul_r4_packed_ptr_ext(
                        GgmlType::IQ1_M,
                        r4_nolut.as_ptr(),
                        nb,
                        0,
                        nrows,
                        packed.as_ptr(),
                        m,
                        out_nolut.as_mut_ptr(),
                        nrows,
                        true,
                    );
                }

                for t in 0..m {
                    for r in 0..nrows {
                        let exp = dot_iq1_m_q8_k_scalar(&raw[r * rb..(r + 1) * rb], &q_toks[t]);
                        let got = out_nolut[t * nrows + r];
                        let cmp = out_compact[t * nrows + r];
                        let tol = 1e-5f32 * exp.abs().max(1.0);
                        assert!(
                            (got - exp).abs() < tol,
                            "IQ1_M_R4_NOLUT nrows={nrows} M={m} t={t} r={r}: got={got} vs scalar={exp}"
                        );
                        assert_eq!(
                            got.to_bits(),
                            cmp.to_bits(),
                            "IQ1_M_R4_NOLUT must be bit-exact with COMPACT at nrows={nrows} M={m} t={t} r={r}: nolut={got} vs compact={cmp}"
                        );
                    }
                }

                if m == 1 {
                    let mut out_m1 = vec![0.0f32; nrows];
                    unsafe {
                        matmul_r4_m1_slice_ext(
                            GgmlType::IQ1_M,
                            r4_nolut.as_ptr(),
                            nb,
                            0,
                            nrows,
                            &q_toks[0],
                            &mut out_m1,
                            true,
                        );
                    }
                    for r in 0..nrows {
                        assert_eq!(
                            out_m1[r].to_bits(),
                            out_nolut[r].to_bits(),
                            "IQ1_M_R4_NOLUT m1_slice mismatch at nrows={nrows} r={r}"
                        );
                    }
                }

                if nrows == 13 {
                    let mut out_sub = vec![-999.0f32; m * nrows];
                    unsafe {
                        matmul_r4_packed_ptr_ext(
                            GgmlType::IQ1_M,
                            r4_nolut.as_ptr(),
                            nb,
                            3,
                            11,
                            packed.as_ptr(),
                            m,
                            out_sub.as_mut_ptr(),
                            nrows,
                            true,
                        );
                    }
                    for t in 0..m {
                        for r in 0..nrows {
                            if (3..11).contains(&r) {
                                assert_eq!(
                                    out_sub[t * nrows + r].to_bits(),
                                    out_nolut[t * nrows + r].to_bits(),
                                    "NOLUT subrange mismatch M={m} t={t} r={r}"
                                );
                            } else {
                                assert_eq!(
                                    out_sub[t * nrows + r],
                                    -999.0,
                                    "NOLUT out-of-range clobber M={m} t={t} r={r}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
