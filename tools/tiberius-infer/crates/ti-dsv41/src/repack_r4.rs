//! Compact `_R4` (4-row interleaved SoA) weight repacking, 2 MiB THP (`MADV_HUGEPAGE`) arena,
//! and lazy thread-safe per-expert cache for `DeepSeek-V4.1-Flash` routed MoE experts
//! (`IQ1_M`, `IQ2_XXS`, `IQ2_XS`).
//!
//! Layout footprints vs raw GGUF (4 rows × 256 weights):
//! - `BlockIq1MR4`:   232 B vs 224 B (`+3.57%`)
//! - `BlockIq2XxsR4`: 280 B vs 264 B (`+6.06%`)
//! - `BlockIq2XsR4`:  312 B vs 296 B (`+5.41%`)
//!
//! Across the full 40-layer × 384-expert `IQ2_XXS` model (`123.0 GiB` raw routed weights),
//! worst-case full `_R4` bloat is `+5.5 GiB`, while lazy per-expert repacking on first CPU
//! miss keeps startup overhead at `0.00s` and active decode RSS well inside DDR4 Zone-A
//! (`< 129 GiB` PA).

use std::cell::UnsafeCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use ti_format::gguf::GgmlType;

use crate::quants::{f16_to_f32, BlockQ8K, IQ1M_DELTA};
use crate::tables::{IQ1S_GRID, IQ2XS_GRID, IQ2XXS_GRID, KSIGNS_IQ2XS};

/// Default hard cap for anonymous `_R4` THP arena (`20 GiB`).
/// On `tiberius` (`156 GiB` usable Linux RAM, `~112–114 GiB` full raw GGUF page cache during 4K
/// prefill / multi-workload suites + `~16–17 GiB` OS/ZFS ARC), capping `_R4` at `20 GiB` keeps
/// even full multi-workload Suffix/Hybrid `Final SysRSS <= 135 GiB` cleanly inside Zone-A
/// headroom with zero reclaim pressure or ZFS disk faults while still holding all hot decode
/// experts (`c1` uses `~14.2 GiB` compact / `~16.9 GiB` NOLUT).
pub const DEFAULT_R4_MAX_MIB: usize = 20_480;

/// Default minimum decode token-routings before lazily repacking a CPU-missed expert.
/// With `hits += m_tok` (only counted when `nt <= max_repack_nt`):
/// - `M == 1` (`m_tok == 1`): 1-shot cold experts stay on raw AVX-512 (0 repack latency, 0 RAM);
///   repacks on the 2nd decode touch.
/// - `2 <= M <= 8` (`m_tok >= 2`): shared batch experts reach `hits >= 2` on their 1st touch and
///   repack immediately where `_R4` batch kernels pay off right away.
pub const DEFAULT_R4_MIN_HITS: u32 = 2;

/// Default maximum batch `nt` eligible to count decode hits and trigger lazy `_R4` repacking.
/// Prefill chunks (`nt > 8`) still reuse already-resident `_R4` experts for free, but never
/// repack cold experts or pollute decode warm-expert statistics.
pub const DEFAULT_R4_MAX_REPACK_NT: usize = 8;

/// Runtime toggle for `_R4` CPU MoE kernels (`TI_DSV41_CPU_R4=0` disables for A/B/A; default ON).
#[inline]
pub fn use_cpu_r4() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("TI_DSV41_CPU_R4").ok().as_deref(),
            Some("0") | Some("false") | Some("off")
        )
    })
}

/// Optional eager `_R4` repack at startup (`TI_DSV41_R4_EAGER=1`; default lazy, respects `TI_DSV41_R4_MAX_MIB`).
#[inline]
pub fn use_r4_eager() -> bool {
    static EAGER: OnceLock<bool> = OnceLock::new();
    *EAGER.get_or_init(|| {
        matches!(
            std::env::var("TI_DSV41_R4_EAGER").ok().as_deref(),
            Some("1") | Some("true") | Some("on")
        )
    })
}

/// Maximum anonymous `_R4` THP arena budget in bytes (`TI_DSV41_R4_MAX_MIB`, default `22528` MiB).
/// Setting `0` disables new repacks (clean raw AVX-512 fallback).
#[inline]
pub fn r4_max_bytes() -> usize {
    static MAX_BYTES: OnceLock<usize> = OnceLock::new();
    *MAX_BYTES.get_or_init(|| {
        let mib = std::env::var("TI_DSV41_R4_MAX_MIB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_R4_MAX_MIB);
        mib.saturating_mul(1024 * 1024)
    })
}

/// Minimum decode token-routings before repacking an expert (`TI_DSV41_R4_MIN_HITS`, default `2`).
#[inline]
pub fn r4_min_hits() -> u32 {
    static MIN_HITS: OnceLock<u32> = OnceLock::new();
    *MIN_HITS.get_or_init(|| {
        std::env::var("TI_DSV41_R4_MIN_HITS")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(DEFAULT_R4_MIN_HITS)
            .max(1)
    })
}

/// Maximum batch `nt` that counts hits / triggers lazy repacking (`TI_DSV41_R4_MAX_REPACK_NT`, default `8`).
#[inline]
pub fn r4_max_repack_nt() -> usize {
    static MAX_NT: OnceLock<usize> = OnceLock::new();
    *MAX_NT.get_or_init(|| {
        std::env::var("TI_DSV41_R4_MAX_REPACK_NT")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_R4_MAX_REPACK_NT)
    })
}

/// Optional stderr summary printed on `R4ExpertCache` drop (`TI_DSV41_R4_STATS=1`).
#[inline]
pub fn r4_stats_enabled() -> bool {
    static STATS: OnceLock<bool> = OnceLock::new();
    *STATS.get_or_init(|| {
        matches!(
            std::env::var("TI_DSV41_R4_STATS").ok().as_deref(),
            Some("1") | Some("true") | Some("on")
        )
    })
}

/// Enable zero-stall idle-time asynchronous `_R4` repacking on `Dsv41CpuPool` worker spin loops
/// (`TI_DSV41_R4_ASYNC=0` forces synchronous critical-path repacking; default ON).
#[inline]
pub fn use_r4_async() -> bool {
    static ASYNC_ON: OnceLock<bool> = OnceLock::new();
    *ASYNC_ON.get_or_init(|| {
        !matches!(
            std::env::var("TI_DSV41_R4_ASYNC").ok().as_deref(),
            Some("0") | Some("false") | Some("off")
        )
    })
}

/// Enable zero-LUT `IQ1_M_R4_NOLUT` (`312 B/4r` vs `232 B/4r` compact; eliminates all 32
/// `IQ1S_GRID` LUT gathers per 256 weights). Gated by `TI_DSV41_R4_IQ1M_NOLUT=1|0`.
#[inline]
pub fn use_r4_iq1m_nolut() -> bool {
    static NOLUT: OnceLock<bool> = OnceLock::new();
    *NOLUT.get_or_init(|| {
        matches!(
            std::env::var("TI_DSV41_R4_IQ1M_NOLUT").ok().as_deref(),
            Some("1") | Some("true") | Some("on")
        )
    })
}

/// Detect whether Linux NUMA emulation / multi-node topology exposes NUMA Node 1 (e.g., `tiberius`
/// `CONFIG_NUMA_EMU=y` splitting 4-ch Zone-A `<129 GiB` PA as Node 0 and 1-ch Zone-B as Node 1).
/// Automatically `false` on 1-node Linux systems, non-Linux hosts, or when `TI_DSV41_NUMA_NODE0=0`.
#[inline]
pub fn numa_zone_a_available() -> bool {
    #[cfg(target_os = "linux")]
    {
        static AVAIL: OnceLock<bool> = OnceLock::new();
        *AVAIL.get_or_init(|| {
            if matches!(
                std::env::var("TI_DSV41_NUMA_NODE0").ok().as_deref(),
                Some("0") | Some("false") | Some("off")
            ) {
                return false;
            }
            std::path::Path::new("/sys/devices/system/node/node1").exists()
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Bind anonymous memory `[ptr, ptr + len)` to NUMA Node 0 (4-channel Zone-A `<129 GiB` PA)
/// via direct `SYS_mbind` when `/sys/devices/system/node/node1` exists.
///
/// Uses `MPOL_BIND` (`mode = 2`, default) rather than `MPOL_PREFERRED` (`mode = 1`) for bounded
/// `ThpArena` slabs (`<= 25 GiB << 127.65 GiB` Node 0): with `vm.zone_reclaim_mode=0` and a warm
/// `127 GiB` GGUF page cache filling Node 0, `MPOL_PREFERRED` spills fresh slabs into Node 1
/// (1-channel Zone-B) instead of reclaiming clean page cache from Node 0, whereas `MPOL_BIND`
/// forces 100.0% Zone-A placement while letting the GGUF mmap (default policy) overflow cleanly
/// into Node 1 (`32 GiB`). Override with `TI_DSV41_NUMA_NODE0=preferred|bind|0`.
///
/// Zero external crate dependencies; graceful no-op on 1-node Linux, non-Linux, or if `mbind`
/// returns an error. Call immediately after `mmap` and BEFORE first touch.
#[inline]
pub fn mbind_prefer_node0(ptr: *mut u8, len: usize) -> bool {
    #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        if !numa_zone_a_available() || ptr.is_null() || len == 0 {
            return false;
        }
        #[cfg(target_arch = "x86_64")]
        const SYS_MBIND: isize = 237;
        #[cfg(target_arch = "aarch64")]
        const SYS_MBIND: isize = 235;
        const MPOL_PREFERRED: i32 = 1;
        const MPOL_BIND: i32 = 2;
        const PAGE_SIZE: usize = 4096;

        static MODE: OnceLock<i32> = OnceLock::new();
        let mode = *MODE.get_or_init(|| {
            match std::env::var("TI_DSV41_NUMA_NODE0")
                .ok()
                .as_deref()
                .map(str::trim)
            {
                Some("preferred") | Some("prefer") => MPOL_PREFERRED,
                _ => MPOL_BIND,
            }
        });

        extern "C" {
            fn syscall(num: isize, ...) -> isize;
        }

        let start = (ptr as usize) & !(PAGE_SIZE - 1);
        let Some(raw_end) = (ptr as usize).checked_add(len) else {
            return false;
        };
        let end = align_up(raw_end, PAGE_SIZE);
        if end <= start {
            return false;
        }
        let nodemask: usize = 1usize; // bit 0 = NUMA Node 0 (4-channel DDR4 Zone-A)
        let maxnode: usize = 64;
        let flags: u32 = 0;
        let rc = unsafe {
            syscall(
                SYS_MBIND,
                start as *mut std::ffi::c_void,
                end - start,
                mode,
                &nodemask as *const usize,
                maxnode,
                flags,
            )
        };
        if rc == 0 {
            true
        } else if mode == MPOL_BIND {
            // Graceful fallback to MPOL_PREFERRED if MPOL_BIND is disallowed by container policy.
            let rc2 = unsafe {
                syscall(
                    SYS_MBIND,
                    start as *mut std::ffi::c_void,
                    end - start,
                    MPOL_PREFERRED,
                    &nodemask as *const usize,
                    maxnode,
                    flags,
                )
            };
            rc2 == 0
        } else {
            false
        }
    }
    #[cfg(not(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        let _ = (ptr, len);
        false
    }
}

/// Issue `madvise(MADV_WILLNEED)` on page-aligned `[ptr, ptr + len)` (no-op on non-Linux).
#[inline]
pub fn madvise_willneed(ptr: *const u8, len: usize) {
    #[cfg(target_os = "linux")]
    unsafe {
        const PAGE: usize = 4096;
        const MADV_WILLNEED: i32 = 3;
        extern "C" {
            fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
        }
        if ptr.is_null() || len == 0 {
            return;
        }
        let start = (ptr as usize) & !(PAGE - 1);
        let Some(raw_end) = (ptr as usize).checked_add(len) else {
            return;
        };
        let end = align_up(raw_end, PAGE);
        if end > start {
            let _ = madvise(start as *mut std::ffi::c_void, end - start, MADV_WILLNEED);
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (ptr, len);
}

#[inline]
pub const fn r4_supported(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::IQ1_M | GgmlType::IQ2_XXS | GgmlType::IQ2_XS)
}

/// Compact 4-row interleaved `IQ1_M` superblock (`232 B` = `+3.57%` vs `4 × 56 = 224 B`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockIq1MR4 {
    pub qs: [[u8; 32]; 4],
    pub qh: [[u8; 16]; 4],
    /// 16 × 4-bit odd scales `2*s + 1` in `1..=15`, packed 2 per byte (`lo = l[2j]`, `hi = l[2j+1]`).
    pub sc4: [[u8; 8]; 4],
    /// Pre-extracted IEEE-754 f16 super-scales for the 4 rows.
    pub d: [u16; 4],
}

/// Zero-LUT 4-row interleaved `IQ1_M` superblock (`312 B` = `+39.29%` vs `4 × 56 = 224 B`).
///
/// Pre-expands `IQ1S_GRID` values `gv in {-1, 0, +1}` into 2-bit `(gv + 1) in {0, 1, 2}` packed
/// across 4 × 64-weight quarters so 1 single 64B ZMM load + 12 shift/mask/or instructions decode
/// all 256 weights with **0 LUT loads, 0 gathers, 0 VBMI, 0 `vpmulld`, 0 ZMM FP32**.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockIq1MR4Nolut {
    /// Quarter-striped 2-bit `(gv + 1) in {0, 1, 2}`: byte `j in 0..64` holds
    /// `0*64+j` (bits 1..0), `1*64+j` (bits 3..2), `2*64+j` (bits 5..4), `3*64+j` (bits 7..6).
    pub q2: [[u8; 64]; 4],
    /// 32 positive-delta bits per row (`pos_delta[k][p]` bit `g` is 1 iff 8-weight sub-group
    /// `p*8 + g` has `delta == +1`, i.e., raw `qh` delta bit == 0).
    pub pos_delta: [[u8; 4]; 4],
    /// 16 × 4-bit odd scales `2*s + 1` in `1..=15`, packed 2 per byte (`lo = l[2j]`, `hi = l[2j+1]`).
    pub sc4: [[u8; 8]; 4],
    /// Pre-extracted IEEE-754 f16 super-scales for the 4 rows.
    pub d: [u16; 4],
}

/// Compact 4-row interleaved `IQ2_XXS` superblock (`280 B` = `+6.06%` vs `4 × 66 = 264 B`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockIq2XxsR4 {
    /// 32 grid indices in `0..256` per row.
    pub gidx: [[u8; 32]; 4],
    /// 32 pre-expanded even-parity sign bytes (direct 64-bit `__mmask64` per 8 bytes).
    pub signs: [[u8; 32]; 4],
    /// 8 × 4-bit raw scale nibbles `s` in `0..=15` (`2*s + 1` computed in SIMD).
    pub sc4: [[u8; 4]; 4],
    /// IEEE-754 f16 super-scales for the 4 rows.
    pub d: [u16; 4],
}

/// Compact 4-row interleaved `IQ2_XS` superblock (`312 B` = `+5.41%` vs `4 × 74 = 296 B`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockIq2XsR4 {
    /// Low 8 bits of each 9-bit grid index (`0..512`).
    pub idx_lo: [[u8; 32]; 4],
    /// Bit `g` holds the 9th bit (`0x100`) of grid index `g` (`0..32`).
    pub idx_hi: [u32; 4],
    /// 32 pre-expanded even-parity sign bytes (direct 64-bit `__mmask64` per 8 bytes).
    pub signs: [[u8; 32]; 4],
    /// 16 × 4-bit raw scale nibbles `s` in `0..=15` (copied directly from raw `blk[66..74]`).
    pub sc: [[u8; 8]; 4],
    /// IEEE-754 f16 super-scales for the 4 rows.
    pub d: [u16; 4],
}

const _: () = assert!(core::mem::size_of::<BlockIq1MR4>() == 232);
const _: () = assert!(core::mem::size_of::<BlockIq1MR4Nolut>() == 312);
const _: () = assert!(core::mem::size_of::<BlockIq2XxsR4>() == 280);
const _: () = assert!(core::mem::size_of::<BlockIq2XsR4>() == 312);

impl Default for BlockIq1MR4 {
    fn default() -> Self {
        Self {
            qs: [[0; 32]; 4],
            qh: [[0; 16]; 4],
            sc4: [[0; 8]; 4],
            d: [0; 4],
        }
    }
}

impl Default for BlockIq1MR4Nolut {
    fn default() -> Self {
        Self {
            q2: [[0; 64]; 4],
            pos_delta: [[0; 4]; 4],
            sc4: [[0; 8]; 4],
            d: [0; 4],
        }
    }
}

impl Default for BlockIq2XxsR4 {
    fn default() -> Self {
        Self {
            gidx: [[0; 32]; 4],
            signs: [[0; 32]; 4],
            sc4: [[0; 4]; 4],
            d: [0; 4],
        }
    }
}

impl Default for BlockIq2XsR4 {
    fn default() -> Self {
        Self {
            idx_lo: [[0; 32]; 4],
            idx_hi: [0; 4],
            signs: [[0; 32]; 4],
            sc: [[0; 8]; 4],
            d: [0; 4],
        }
    }
}

#[inline]
pub const fn r4_block_bytes_ext(ty: GgmlType, iq1m_nolut: bool) -> Option<usize> {
    match ty {
        GgmlType::IQ1_M => {
            if iq1m_nolut {
                Some(core::mem::size_of::<BlockIq1MR4Nolut>())
            } else {
                Some(core::mem::size_of::<BlockIq1MR4>())
            }
        }
        GgmlType::IQ2_XXS => Some(core::mem::size_of::<BlockIq2XxsR4>()),
        GgmlType::IQ2_XS => Some(core::mem::size_of::<BlockIq2XsR4>()),
        _ => None,
    }
}

#[inline]
pub const fn r4_block_bytes(ty: GgmlType) -> Option<usize> {
    r4_block_bytes_ext(ty, false)
}

#[inline]
pub const fn r4_n_groups(nrows: usize) -> usize {
    (nrows + 3) / 4
}

#[inline]
pub const fn r4_matrix_bytes_ext(
    ty: GgmlType,
    nrows: usize,
    nb: usize,
    iq1m_nolut: bool,
) -> Option<usize> {
    let Some(bsz) = r4_block_bytes_ext(ty, iq1m_nolut) else {
        return None;
    };
    Some(r4_n_groups(nrows) * nb * bsz)
}

#[inline]
pub const fn r4_matrix_bytes(ty: GgmlType, nrows: usize, nb: usize) -> Option<usize> {
    r4_matrix_bytes_ext(ty, nrows, nb, false)
}

/// Repack 4-row groups `rg_start..rg_end` of a raw `IQ1_M` matrix (`nrows × (nb * 56)` bytes)
/// into `dst` (at least `r4_n_groups(nrows) * nb` blocks). Tail lanes `r >= nrows` are zero-padded.
///
/// # Safety
/// `dst` must point to at least `rg_end * nb` valid writable `BlockIq1MR4` slots, unaliased for
/// `rg_start * nb .. rg_end * nb`.
pub unsafe fn repack_iq1_m_r4_range(
    raw: &[u8],
    nrows: usize,
    nb: usize,
    dst: *mut BlockIq1MR4,
    rg_start: usize,
    rg_end: usize,
) {
    let row_bytes = nb * 56;
    debug_assert!(raw.len() >= nrows * row_bytes);
    let raw_ptr = raw.as_ptr();

    for rg in rg_start..rg_end {
        let r_base = rg * 4;
        let valid_k = nrows.saturating_sub(r_base).min(4);
        let group_dst = dst.add(rg * nb);
        for i in 0..nb {
            let mut b = BlockIq1MR4::default();
            for k in 0..valid_k {
                let p = raw_ptr.add((r_base + k) * row_bytes + i * 56);
                core::ptr::copy_nonoverlapping(p, b.qs[k].as_mut_ptr(), 32);
                core::ptr::copy_nonoverlapping(p.add(32), b.qh[k].as_mut_ptr(), 16);
                let sc0 = (p.add(48) as *const u16).read_unaligned();
                let sc1 = (p.add(50) as *const u16).read_unaligned();
                let sc2 = (p.add(52) as *const u16).read_unaligned();
                let sc3 = (p.add(54) as *const u16).read_unaligned();
                b.d[k] = (sc0 >> 12)
                    | ((sc1 >> 8) & 0x00f0)
                    | ((sc2 >> 4) & 0x0f00)
                    | (sc3 & 0xf000);
                let scs = [sc0, sc1, sc2, sc3];
                for p_idx in 0..4 {
                    let s = scs[p_idx];
                    let l0 = (2 * (s & 7) + 1) as u8;
                    let l1 = (2 * ((s >> 3) & 7) + 1) as u8;
                    let l2 = (2 * ((s >> 6) & 7) + 1) as u8;
                    let l3 = (2 * ((s >> 9) & 7) + 1) as u8;
                    b.sc4[k][p_idx * 2] = (l0 & 0x0f) | ((l1 & 0x0f) << 4);
                    b.sc4[k][p_idx * 2 + 1] = (l2 & 0x0f) | ((l3 & 0x0f) << 4);
                }
            }
            group_dst.add(i).write(b);
        }
    }
}

/// Repack 4-row groups `rg_start..rg_end` of a raw `IQ1_M` matrix (`nrows × (nb * 56)` bytes)
/// into zero-LUT `BlockIq1MR4Nolut` (`312 B/4r`) slots. Tail lanes `r >= nrows` are zero-padded.
///
/// # Safety
/// `dst` must point to at least `rg_end * nb` valid writable `BlockIq1MR4Nolut` slots, unaliased
/// for `rg_start * nb .. rg_end * nb`.
pub unsafe fn repack_iq1_m_r4_nolut_range(
    raw: &[u8],
    nrows: usize,
    nb: usize,
    dst: *mut BlockIq1MR4Nolut,
    rg_start: usize,
    rg_end: usize,
) {
    let row_bytes = nb * 56;
    debug_assert!(raw.len() >= nrows * row_bytes);
    let raw_ptr = raw.as_ptr();

    for rg in rg_start..rg_end {
        let r_base = rg * 4;
        let valid_k = nrows.saturating_sub(r_base).min(4);
        let group_dst = dst.add(rg * nb);
        for i in 0..nb {
            let mut b = BlockIq1MR4Nolut::default();
            for k in 0..valid_k {
                let p = raw_ptr.add((r_base + k) * row_bytes + i * 56);
                let sc0 = (p.add(48) as *const u16).read_unaligned();
                let sc1 = (p.add(50) as *const u16).read_unaligned();
                let sc2 = (p.add(52) as *const u16).read_unaligned();
                let sc3 = (p.add(54) as *const u16).read_unaligned();
                b.d[k] = (sc0 >> 12)
                    | ((sc1 >> 8) & 0x00f0)
                    | ((sc2 >> 4) & 0x0f00)
                    | (sc3 & 0xf000);
                let scs = [sc0, sc1, sc2, sc3];
                for p_idx in 0..4 {
                    let s = scs[p_idx];
                    let l0 = (2 * (s & 7) + 1) as u8;
                    let l1 = (2 * ((s >> 3) & 7) + 1) as u8;
                    let l2 = (2 * ((s >> 6) & 7) + 1) as u8;
                    let l3 = (2 * ((s >> 9) & 7) + 1) as u8;
                    b.sc4[k][p_idx * 2] = (l0 & 0x0f) | ((l1 & 0x0f) << 4);
                    b.sc4[k][p_idx * 2 + 1] = (l2 & 0x0f) | ((l3 & 0x0f) << 4);
                }
                for quarter in 0..4 {
                    let qh32 = (p.add(32 + quarter * 4) as *const u32).read_unaligned();
                    let shift = (quarter * 2) as u32;
                    let mut pd = 0u8;
                    for gg in 0..8 {
                        let q = *p.add(quarter * 8 + gg) as usize;
                        let h = ((qh32 >> ((gg >> 1) * 8)) & 0xff) as usize;
                        let odd = (gg & 1) != 0;
                        let idx = q | ((if odd { h << 4 } else { h << 8 }) & 0x700);
                        if (h & (if odd { 0x80 } else { 0x08 })) == 0 {
                            pd |= 1u8 << gg;
                        }
                        let gv = (*IQ1S_GRID.get_unchecked(idx)).to_le_bytes();
                        let dst_q2 = &mut b.q2[k][gg * 8..gg * 8 + 8];
                        for j in 0..8 {
                            let v2 = ((gv[j] as i8) + 1) as u8;
                            dst_q2[j] |= v2 << shift;
                        }
                    }
                    b.pos_delta[k][quarter] = pd;
                }
            }
            group_dst.add(i).write(b);
        }
    }
}

/// Repack 4-row groups `rg_start..rg_end` of a raw `IQ2_XXS` matrix (`nrows × (nb * 66)` bytes).
///
/// # Safety
/// `dst` must point to at least `rg_end * nb` valid writable `BlockIq2XxsR4` slots, unaliased for
/// `rg_start * nb .. rg_end * nb`.
pub unsafe fn repack_iq2_xxs_r4_range(
    raw: &[u8],
    nrows: usize,
    nb: usize,
    dst: *mut BlockIq2XxsR4,
    rg_start: usize,
    rg_end: usize,
) {
    let row_bytes = nb * 66;
    debug_assert!(raw.len() >= nrows * row_bytes);
    let raw_ptr = raw.as_ptr();

    for rg in rg_start..rg_end {
        let r_base = rg * 4;
        let valid_k = nrows.saturating_sub(r_base).min(4);
        let group_dst = dst.add(rg * nb);
        for i in 0..nb {
            let mut b = BlockIq2XxsR4::default();
            for k in 0..valid_k {
                let p = raw_ptr.add((r_base + k) * row_bytes + i * 66);
                b.d[k] = (p as *const u16).read_unaligned();
                let mut s8 = [0u8; 8];
                for ib in 0..8 {
                    let a0 = (p.add(2 + ib * 8) as *const u32).read_unaligned();
                    let a1 = (p.add(6 + ib * 8) as *const u32).read_unaligned();
                    s8[ib] = (a1 >> 28) as u8;
                    for l in 0..4 {
                        b.gidx[k][ib * 4 + l] = ((a0 >> (l * 8)) & 0xff) as u8;
                        let s7 = ((a1 >> (l * 7)) & 0x7f) as usize;
                        b.signs[k][ib * 4 + l] = *KSIGNS_IQ2XS.get_unchecked(s7);
                    }
                }
                for j in 0..4 {
                    b.sc4[k][j] = (s8[2 * j] & 0x0f) | ((s8[2 * j + 1] & 0x0f) << 4);
                }
            }
            group_dst.add(i).write(b);
        }
    }
}

/// Repack 4-row groups `rg_start..rg_end` of a raw `IQ2_XS` matrix (`nrows × (nb * 74)` bytes).
///
/// # Safety
/// `dst` must point to at least `rg_end * nb` valid writable `BlockIq2XsR4` slots, unaliased for
/// `rg_start * nb .. rg_end * nb`.
pub unsafe fn repack_iq2_xs_r4_range(
    raw: &[u8],
    nrows: usize,
    nb: usize,
    dst: *mut BlockIq2XsR4,
    rg_start: usize,
    rg_end: usize,
) {
    let row_bytes = nb * 74;
    debug_assert!(raw.len() >= nrows * row_bytes);
    let raw_ptr = raw.as_ptr();

    for rg in rg_start..rg_end {
        let r_base = rg * 4;
        let valid_k = nrows.saturating_sub(r_base).min(4);
        let group_dst = dst.add(rg * nb);
        for i in 0..nb {
            let mut b = BlockIq2XsR4::default();
            for k in 0..valid_k {
                let p = raw_ptr.add((r_base + k) * row_bytes + i * 74);
                b.d[k] = (p as *const u16).read_unaligned();
                core::ptr::copy_nonoverlapping(p.add(66), b.sc[k].as_mut_ptr(), 8);
                let mut hi = 0u32;
                for g in 0..32 {
                    let q = (p.add(2 + g * 2) as *const u16).read_unaligned();
                    b.idx_lo[k][g] = (q & 0xff) as u8;
                    if (q & 0x100) != 0 {
                        hi |= 1u32 << g;
                    }
                    let s7 = ((q >> 9) & 0x7f) as usize;
                    b.signs[k][g] = *KSIGNS_IQ2XS.get_unchecked(s7);
                }
                b.idx_hi[k] = hi;
            }
            group_dst.add(i).write(b);
        }
    }
}

/// Dispatch `_R4` repacking for row groups `rg_start..rg_end` into raw byte destination `dst_bytes`.
///
/// # Safety
/// `dst_bytes` must be properly aligned (>= 4 B) and large enough for
/// `r4_matrix_bytes_ext(ty, nrows, nb, iq1m_nolut)`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn repack_matrix_r4_range_ext(
    ty: GgmlType,
    raw: &[u8],
    nrows: usize,
    nb: usize,
    dst_bytes: *mut u8,
    rg_start: usize,
    rg_end: usize,
    iq1m_nolut: bool,
) {
    match ty {
        GgmlType::IQ1_M => {
            if iq1m_nolut {
                repack_iq1_m_r4_nolut_range(
                    raw,
                    nrows,
                    nb,
                    dst_bytes as *mut BlockIq1MR4Nolut,
                    rg_start,
                    rg_end,
                );
            } else {
                repack_iq1_m_r4_range(
                    raw,
                    nrows,
                    nb,
                    dst_bytes as *mut BlockIq1MR4,
                    rg_start,
                    rg_end,
                );
            }
        }
        GgmlType::IQ2_XXS => {
            repack_iq2_xxs_r4_range(
                raw,
                nrows,
                nb,
                dst_bytes as *mut BlockIq2XxsR4,
                rg_start,
                rg_end,
            );
        }
        GgmlType::IQ2_XS => {
            repack_iq2_xs_r4_range(
                raw,
                nrows,
                nb,
                dst_bytes as *mut BlockIq2XsR4,
                rg_start,
                rg_end,
            );
        }
        _ => panic!("repack_matrix_r4_range_ext: unsupported type {ty:?}"),
    }
}

/// Dispatch compact `_R4` repacking for row groups `rg_start..rg_end` into raw byte destination `dst_bytes`.
///
/// # Safety
/// `dst_bytes` must be properly aligned (>= 4 B) and large enough for `r4_matrix_bytes(ty, nrows, nb)`.
pub unsafe fn repack_matrix_r4_range(
    ty: GgmlType,
    raw: &[u8],
    nrows: usize,
    nb: usize,
    dst_bytes: *mut u8,
    rg_start: usize,
    rg_end: usize,
) {
    repack_matrix_r4_range_ext(ty, raw, nrows, nb, dst_bytes, rg_start, rg_end, false);
}

/// Safe convenience helper returning a freshly repacked 64-byte-aligned `_R4` buffer.
pub struct AlignedR4Buf {
    ptr: *mut u8,
    len: usize,
    layout: std::alloc::Layout,
}

unsafe impl Send for AlignedR4Buf {}
unsafe impl Sync for AlignedR4Buf {}

impl AlignedR4Buf {
    pub fn from_raw(ty: GgmlType, raw: &[u8], nrows: usize, nb: usize) -> Self {
        Self::from_raw_ext(ty, raw, nrows, nb, false)
    }

    pub fn from_raw_ext(
        ty: GgmlType,
        raw: &[u8],
        nrows: usize,
        nb: usize,
        iq1m_nolut: bool,
    ) -> Self {
        let len = r4_matrix_bytes_ext(ty, nrows, nb, iq1m_nolut).expect("unsupported _R4 quant type");
        let alloc_len = len.max(64);
        let layout = std::alloc::Layout::from_size_align(alloc_len, 64).unwrap();
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "AlignedR4Buf allocation failed ({alloc_len} bytes)");
        unsafe {
            repack_matrix_r4_range_ext(ty, raw, nrows, nb, ptr, 0, r4_n_groups(nrows), iq1m_nolut);
        }
        Self { ptr, len, layout }
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for AlignedR4Buf {
    fn drop(&mut self) {
        unsafe {
            std::alloc::dealloc(self.ptr, self.layout);
        }
    }
}

// ---------------------------------------------------------------------------
// 2 MiB THP (`MADV_HUGEPAGE`) Bump Arena
// ---------------------------------------------------------------------------

#[inline]
const fn align_up(v: usize, align: usize) -> usize {
    v.saturating_add(align - 1) & !(align - 1)
}

#[cfg(target_os = "linux")]
mod os_slab {
    use super::align_up;
    use std::ffi::c_void;

    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const MAP_PRIVATE: i32 = 0x02;
    const MAP_ANONYMOUS: i32 = 0x20;
    const MADV_HUGEPAGE: i32 = 14;
    pub const THP_SIZE: usize = 2 * 1024 * 1024;
    pub const MAX_SLAB_BYTES: usize = 64 * 1024 * 1024;

    extern "C" {
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: isize,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> i32;
        fn madvise(addr: *mut c_void, length: usize, advice: i32) -> i32;
    }

    pub struct Slab {
        raw_ptr: *mut c_void,
        raw_len: usize,
        pub base: *mut u8,
        pub cap: usize,
        pub used: usize,
    }

    unsafe impl Send for Slab {}

    impl Slab {
        pub fn new_bounded(min_bytes: usize, max_slab_budget: usize) -> Self {
            let max_cap = align_up(max_slab_budget.min(MAX_SLAB_BYTES).max(min_bytes), THP_SIZE);
            let target = (min_bytes.saturating_mul(8))
                .clamp(THP_SIZE, MAX_SLAB_BYTES)
                .min(max_cap)
                .max(min_bytes);
            let cap = align_up(target, THP_SIZE);
            // Over-allocate virtual address space by 2 MiB so `base` is strictly 2 MiB aligned
            // for transparent hugepages; untouched head/tail pages consume 0 physical RSS.
            let raw_len = cap + THP_SIZE;
            let raw_ptr = unsafe {
                mmap(
                    core::ptr::null_mut(),
                    raw_len,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            let map_failed = (!0usize) as *mut c_void;
            assert!(
                !raw_ptr.is_null() && raw_ptr != map_failed,
                "ThpArena mmap failed for {raw_len} bytes"
            );
            let base = align_up(raw_ptr as usize, THP_SIZE) as *mut u8;
            // Pin fresh anonymous slabs to NUMA Node 0 (4-channel Zone-A <129 GiB PA) BEFORE
            // first write whenever Linux exposes Node 1 (`CONFIG_NUMA_EMU=y`), eliminating the
            // 4.0x Zone-B bandwidth cliff with zero page-migration overhead (no-op on 1-node).
            let _ = super::mbind_prefer_node0(base, cap);
            // NOTE: Defer `MADV_HUGEPAGE` until after the slab is filled (`advise_hugepage`).
            // Under Linux `transparent_hugepage/defrag=defer+madvise`, setting `MADV_HUGEPAGE`
            // *before* first write triggers synchronous direct compaction (`compact_stall`) across
            // the 100 GiB GGUF page cache (~2-3 ms stall per expert). Advising after write keeps
            // first-write latency at 0 compaction stalls while allowing `khugepaged` to collapse
            // completed 2 MiB-aligned slabs asynchronously off the critical path.
            Self {
                raw_ptr,
                raw_len,
                base,
                cap,
                used: 0,
            }
        }

        pub fn advise_hugepage(&self) {
            unsafe {
                let _ = madvise(self.base as *mut c_void, self.cap, MADV_HUGEPAGE);
            }
        }
    }

    impl Drop for Slab {
        fn drop(&mut self) {
            unsafe {
                let _ = munmap(self.raw_ptr, self.raw_len);
            }
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod os_slab {
    use super::align_up;

    const MIN_SLAB_BYTES: usize = 256 * 1024;
    const MAX_SLAB_BYTES: usize = 16 * 1024 * 1024;

    pub struct Slab {
        layout: std::alloc::Layout,
        pub base: *mut u8,
        pub cap: usize,
        pub used: usize,
    }

    unsafe impl Send for Slab {}

    impl Slab {
        pub fn new_bounded(min_bytes: usize, max_slab_budget: usize) -> Self {
            let max_cap = align_up(max_slab_budget.min(MAX_SLAB_BYTES).max(min_bytes), 64);
            let target = (min_bytes.saturating_mul(4))
                .clamp(MIN_SLAB_BYTES, MAX_SLAB_BYTES)
                .min(max_cap)
                .max(min_bytes);
            let cap = align_up(target, 64);
            let layout = std::alloc::Layout::from_size_align(cap, 64).unwrap();
            let base = unsafe { std::alloc::alloc(layout) };
            assert!(!base.is_null(), "ThpArena alloc failed for {cap} bytes");
            Self {
                layout,
                base,
                cap,
                used: 0,
            }
        }

        pub fn advise_hugepage(&self) {}
    }

    impl Drop for Slab {
        fn drop(&mut self) {
            unsafe {
                std::alloc::dealloc(self.base, self.layout);
            }
        }
    }
}

/// Thread-safe bounded append-only bump arena backed by 2 MiB `MADV_HUGEPAGE` slabs on Linux.
/// Returned pointers remain valid for the entire lifetime of the arena.
pub struct ThpArena {
    slabs: Mutex<Vec<os_slab::Slab>>,
    allocated_bytes: AtomicUsize,
    max_bytes: usize,
}

unsafe impl Send for ThpArena {}
unsafe impl Sync for ThpArena {}

impl ThpArena {
    pub fn new() -> Self {
        Self::with_max_bytes(usize::MAX)
    }

    pub fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            slabs: Mutex::new(Vec::new()),
            allocated_bytes: AtomicUsize::new(0),
            max_bytes,
        }
    }

    /// Try to allocate `bytes` with 64-byte alignment without exceeding `self.max_bytes`.
    /// Returns `None` cleanly (with zero allocation) if the budget would be exceeded.
    pub fn try_alloc_aligned64(&self, bytes: usize) -> Option<*mut u8> {
        let req = align_up(bytes.max(64), 64);
        if self.allocated_bytes.load(Ordering::Relaxed).saturating_add(req) > self.max_bytes {
            return None;
        }
        let mut slabs = self.slabs.lock().unwrap();
        let used_total = self.allocated_bytes.load(Ordering::Relaxed);
        if used_total.saturating_add(req) > self.max_bytes {
            return None;
        }
        if let Some(last) = slabs.last_mut() {
            if last.used + req <= last.cap {
                let ptr = unsafe { last.base.add(last.used) };
                last.used += req;
                self.allocated_bytes.store(used_total + req, Ordering::Relaxed);
                return Some(ptr);
            }
            // Mark the completed slab for background `khugepaged` 2 MiB THP promotion (0 stall).
            last.advise_hugepage();
        }
        let remaining = self.max_bytes - used_total;
        let mut slab = os_slab::Slab::new_bounded(req, remaining);
        let ptr = slab.base;
        slab.used = req;
        slabs.push(slab);
        self.allocated_bytes.store(used_total + req, Ordering::Relaxed);
        Some(ptr)
    }

    /// Allocate `bytes` with 64-byte alignment, panicking if the arena budget is exhausted.
    pub fn alloc_aligned64(&self, bytes: usize) -> *mut u8 {
        self.try_alloc_aligned64(bytes)
            .expect("ThpArena budget exhausted")
    }

    #[inline]
    pub fn allocated_bytes(&self) -> usize {
        self.allocated_bytes.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn slab_count(&self) -> usize {
        self.slabs.lock().unwrap().len()
    }

    /// Advise `MADV_HUGEPAGE` on all slabs (including the active tail slab) after bulk filling.
    pub fn finalize_hugepages(&self) {
        let slabs = self.slabs.lock().unwrap();
        for slab in slabs.iter() {
            slab.advise_hugepage();
        }
    }
}

impl Default for ThpArena {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Lazy Thread-Safe Bounded Per-Expert `_R4` Cache
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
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

unsafe impl Send for RawLayerDesc {}
unsafe impl Sync for RawLayerDesc {}

#[derive(Clone, Copy, Debug)]
pub struct R4ExpertPtrs {
    pub gate_ptr: *const u8,
    pub up_ptr: *const u8,
    pub down_ptr: *const u8,
    pub gate_bytes: usize,
    pub up_bytes: usize,
    pub down_bytes: usize,
}

impl R4ExpertPtrs {
    #[inline]
    pub fn is_valid(&self) -> bool {
        !self.gate_ptr.is_null()
    }
}

unsafe impl Send for R4ExpertPtrs {}
unsafe impl Sync for R4ExpertPtrs {}

impl Default for R4ExpertPtrs {
    fn default() -> Self {
        Self {
            gate_ptr: core::ptr::null(),
            up_ptr: core::ptr::null(),
            down_ptr: core::ptr::null(),
            gate_bytes: 0,
            up_bytes: 0,
            down_bytes: 0,
        }
    }
}

const SLOT_EMPTY: u8 = 0;
const SLOT_BUILDING: u8 = 1;
const SLOT_READY: u8 = 2;

struct R4ExpertSlot {
    state: AtomicU8,
    hits: AtomicU32,
    ptrs: UnsafeCell<R4ExpertPtrs>,
}

unsafe impl Send for R4ExpertSlot {}
unsafe impl Sync for R4ExpertSlot {}

impl R4ExpertSlot {
    fn new() -> Self {
        Self {
            state: AtomicU8::new(SLOT_EMPTY),
            hits: AtomicU32::new(0),
            ptrs: UnsafeCell::new(R4ExpertPtrs::default()),
        }
    }
}

/// Chunked parallel repack plan for newly claimed `(il, eid)` experts.
/// Panic-safe: if dropped without [`R4ExpertCache::publish_batch`], all claimed slots revert to
/// `SLOT_EMPTY` and waiting threads are woken so deadlocks cannot occur.
pub struct R4RepackBatch<'a> {
    cache: &'a R4ExpertCache,
    il: usize,
    claimed: Vec<ClaimedExpert>,
    chunks: Vec<RepackChunk>,
    published: bool,
}

struct ClaimedExpert {
    eid: usize,
    ptrs: R4ExpertPtrs,
}

#[derive(Clone, Copy)]
struct RepackChunk {
    ty: GgmlType,
    iq1m_nolut: bool,
    raw_ptr: usize,
    raw_len: usize,
    nrows: usize,
    nb: usize,
    dst_ptr: usize,
    rg_start: usize,
    rg_end: usize,
}

unsafe impl Send for R4RepackBatch<'_> {}
unsafe impl Sync for R4RepackBatch<'_> {}

impl<'a> R4RepackBatch<'a> {
    #[inline]
    pub fn total_items(&self) -> usize {
        self.chunks.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.claimed.is_empty()
    }

    /// Execute one disjoint repack chunk (safe to invoke in parallel across worker threads).
    ///
    /// # Safety
    /// Each `item_idx` in `0..self.total_items()` must be executed at most once.
    pub unsafe fn run_item(&self, item_idx: usize) {
        let ch = self.chunks[item_idx];
        let raw = core::slice::from_raw_parts(ch.raw_ptr as *const u8, ch.raw_len);
        repack_matrix_r4_range_ext(
            ch.ty,
            raw,
            ch.nrows,
            ch.nb,
            ch.dst_ptr as *mut u8,
            ch.rg_start,
            ch.rg_end,
            ch.iq1m_nolut,
        );
    }

    /// Execute all chunks sequentially on the current thread.
    pub fn run_all_serial(&self) {
        for idx in 0..self.chunks.len() {
            unsafe { self.run_item(idx) };
        }
    }
}

impl Drop for R4RepackBatch<'_> {
    fn drop(&mut self) {
        if !self.published && !self.claimed.is_empty() {
            for c in &self.claimed {
                let slot = self.cache.slot(self.il, c.eid);
                slot.state.store(SLOT_EMPTY, Ordering::Release);
            }
            let _lk = self.cache.table.wait_mu.lock().unwrap();
            self.cache.table.wait_cv.notify_all();
        }
    }
}

/// Shared slot table held by `Arc` so idle-time background repack chunks remain 100% sound
/// even if `R4ExpertCache` is dropped while a chunk is in flight.
struct R4SlotTable {
    n_layers: usize,
    n_expert: usize,
    slots: Vec<R4ExpertSlot>,
    wait_mu: Mutex<()>,
    wait_cv: Condvar,
    repacked_experts: AtomicUsize,
}

unsafe impl Send for R4SlotTable {}
unsafe impl Sync for R4SlotTable {}

impl R4SlotTable {
    fn new(n_layers: usize, n_expert: usize) -> Self {
        let total = n_layers * n_expert;
        let mut slots = Vec::with_capacity(total);
        for _ in 0..total {
            slots.push(R4ExpertSlot::new());
        }
        Self {
            n_layers,
            n_expert,
            slots,
            wait_mu: Mutex::new(()),
            wait_cv: Condvar::new(),
            repacked_experts: AtomicUsize::new(0),
        }
    }

    #[inline]
    fn slot(&self, il: usize, eid: usize) -> &R4ExpertSlot {
        debug_assert!(il < self.n_layers && eid < self.n_expert);
        unsafe { self.slots.get_unchecked(il * self.n_expert + eid) }
    }
}

// ---------------------------------------------------------------------------
// Zero-Stall Idle-Time Async `_R4` Repack Queue (executed by idle `Dsv41CpuPool` workers)
// ---------------------------------------------------------------------------

const MAX_ASYNC_IN_FLIGHT: usize = 4;

#[derive(Clone, Copy)]
struct AsyncRepackChunk {
    ty: GgmlType,
    iq1m_nolut: bool,
    raw_off: usize,
    raw_len: usize,
    nrows: usize,
    nb: usize,
    dst_ptr: usize,
    rg_start: usize,
    rg_end: usize,
}

struct AsyncRepackJob {
    il: usize,
    eid: usize,
    ptrs: R4ExpertPtrs,
    raw_buf: UnsafeCell<Vec<u8>>,
    chunks: Vec<AsyncRepackChunk>,
    next_chunk: AtomicUsize,
    remaining_chunks: AtomicUsize,
    table: Arc<R4SlotTable>,
    _arena: Arc<ThpArena>,
    staging_pool: Arc<Mutex<Vec<Vec<u8>>>>,
    in_flight: Arc<AtomicUsize>,
}

unsafe impl Send for AsyncRepackJob {}
unsafe impl Sync for AsyncRepackJob {}

impl AsyncRepackJob {
    #[inline]
    unsafe fn run_chunk(&self, idx: usize) {
        let ch = self.chunks[idx];
        let buf = &*self.raw_buf.get();
        let raw = core::slice::from_raw_parts(buf.as_ptr().add(ch.raw_off), ch.raw_len);
        repack_matrix_r4_range_ext(
            ch.ty,
            raw,
            ch.nrows,
            ch.nb,
            ch.dst_ptr as *mut u8,
            ch.rg_start,
            ch.rg_end,
            ch.iq1m_nolut,
        );
    }

    fn finish_if_last(&self) {
        if self.remaining_chunks.fetch_sub(1, Ordering::AcqRel) == 1 {
            let slot = self.table.slot(self.il, self.eid);
            unsafe {
                *slot.ptrs.get() = self.ptrs;
            }
            slot.state.store(SLOT_READY, Ordering::Release);
            self.table.repacked_experts.fetch_add(1, Ordering::Relaxed);
            // Recycle the pre-faulted staging buffer back to the pool (exclusive access guaranteed
            // by the AcqRel release sequence of `remaining_chunks == 1`).
            let recycled = unsafe { core::mem::take(&mut *self.raw_buf.get()) };
            if !recycled.is_empty() {
                let mut pool = self.staging_pool.lock().unwrap();
                if pool.len() < MAX_ASYNC_IN_FLIGHT {
                    pool.push(recycled);
                }
            }
            self.in_flight.fetch_sub(1, Ordering::Release);
            let _lk = self.table.wait_mu.lock().unwrap();
            self.table.wait_cv.notify_all();
        }
    }
}

impl Drop for AsyncRepackJob {
    fn drop(&mut self) {
        if self.remaining_chunks.load(Ordering::Acquire) > 0 {
            let slot = self.table.slot(self.il, self.eid);
            if slot.state.load(Ordering::Acquire) == SLOT_BUILDING {
                slot.state.store(SLOT_EMPTY, Ordering::Release);
            }
            self.in_flight.fetch_sub(1, Ordering::Release);
            let _lk = self.table.wait_mu.lock().unwrap();
            self.table.wait_cv.notify_all();
        }
    }
}

static IDLE_PENDING_CHUNKS: AtomicUsize = AtomicUsize::new(0);

fn idle_queue() -> &'static Mutex<VecDeque<Arc<AsyncRepackJob>>> {
    static Q: OnceLock<Mutex<VecDeque<Arc<AsyncRepackJob>>>> = OnceLock::new();
    Q.get_or_init(|| Mutex::new(VecDeque::new()))
}

/// Fast lock-free check (`1 Relaxed load`) used inside `Dsv41CpuPool` worker idle spin loops.
#[inline]
pub fn has_idle_repack_work() -> bool {
    IDLE_PENDING_CHUNKS.load(Ordering::Relaxed) > 0
}

/// Execute at most ONE tiny 32-row (`~12-18 us`) async `_R4` repack chunk on an idle pool worker.
/// Returns `true` if a chunk was executed, `false` if the idle queue is empty.
pub fn run_one_idle_repack_chunk() -> bool {
    if IDLE_PENDING_CHUNKS.load(Ordering::Relaxed) == 0 {
        return false;
    }
    let (job, idx) = {
        let mut q = idle_queue().lock().unwrap();
        loop {
            let Some(front) = q.front() else {
                return false;
            };
            let idx = front.next_chunk.fetch_add(1, Ordering::Relaxed);
            if idx < front.chunks.len() {
                let job = Arc::clone(front);
                if idx + 1 >= front.chunks.len() {
                    q.pop_front();
                }
                break (job, idx);
            } else {
                q.pop_front();
            }
        }
    };
    IDLE_PENDING_CHUNKS.fetch_sub(1, Ordering::Relaxed);
    unsafe { job.run_chunk(idx) };
    job.finish_if_last();
    true
}

/// Parallel hot-L3 staging copy descriptor (`~40 us` across 12 cores) for one newly promoted expert.
pub struct AsyncStagePlan {
    job: Option<AsyncRepackJob>,
    gate_src: usize,
    gate_len: usize,
    up_src: usize,
    up_len: usize,
    down_src: usize,
    down_len: usize,
    copy_chunk_bytes: usize,
    n_copy_items: usize,
}

unsafe impl Send for AsyncStagePlan {}
unsafe impl Sync for AsyncStagePlan {}

impl AsyncStagePlan {
    #[inline]
    pub fn copy_items(&self) -> usize {
        self.n_copy_items
    }

    /// Copy one disjoint raw slice from hot L3 cache into the owned staging buffer.
    ///
    /// # Safety
    /// Source raw slices (`gate`, `up`, `down`) must remain valid during copy, and each `idx` in
    /// `0..self.copy_items()` must execute at most once.
    pub unsafe fn run_copy_item(&self, idx: usize) {
        let Some(ref job) = self.job else { return; };
        let dst_base = (*job.raw_buf.get()).as_mut_ptr();
        let total = self.gate_len + self.up_len + self.down_len;
        let off0 = idx * self.copy_chunk_bytes;
        let mut off = off0;
        let end = (off0 + self.copy_chunk_bytes).min(total);
        while off < end {
            if off < self.gate_len {
                let n = (self.gate_len - off).min(end - off);
                core::ptr::copy_nonoverlapping(
                    (self.gate_src as *const u8).add(off),
                    dst_base.add(off),
                    n,
                );
                off += n;
            } else if off < self.gate_len + self.up_len {
                let local = off - self.gate_len;
                let n = (self.up_len - local).min(end - off);
                core::ptr::copy_nonoverlapping(
                    (self.up_src as *const u8).add(local),
                    dst_base.add(off),
                    n,
                );
                off += n;
            } else {
                let local = off - self.gate_len - self.up_len;
                let n = (self.down_len - local).min(end - off);
                core::ptr::copy_nonoverlapping(
                    (self.down_src as *const u8).add(local),
                    dst_base.add(off),
                    n,
                );
                off += n;
            }
        }
    }

    /// Submit the owned staging job to the global idle-worker queue (`0` pointers to `mmap` remain).
    pub fn enqueue(mut self) {
        if let Some(job) = self.job.take() {
            let n_chunks = job.chunks.len();
            let job_arc = Arc::new(job);
            {
                let mut q = idle_queue().lock().unwrap();
                q.push_back(job_arc);
            }
            IDLE_PENDING_CHUNKS.fetch_add(n_chunks, Ordering::Release);
        }
    }
}

/// Lock-free hot-path lazy bounded per-expert `_R4` weight cache backed by [`ThpArena`].
pub struct R4ExpertCache {
    n_embd: usize,
    n_ff_exp: usize,
    min_hits: u32,
    max_repack_nt: usize,
    async_repack: bool,
    iq1m_nolut: bool,
    table: Arc<R4SlotTable>,
    arena: Arc<ThpArena>,
    staging_pool: Arc<Mutex<Vec<Vec<u8>>>>,
    async_in_flight: Arc<AtomicUsize>,
    r4_hits: AtomicUsize,
    raw_fallbacks_cold: AtomicUsize,
    raw_fallbacks_budget: AtomicUsize,
}

unsafe impl Send for R4ExpertCache {}
unsafe impl Sync for R4ExpertCache {}

impl Drop for R4ExpertCache {
    fn drop(&mut self) {
        if r4_stats_enabled() {
            let hits = self.r4_hits.load(Ordering::Relaxed);
            let cold = self.raw_fallbacks_cold.load(Ordering::Relaxed);
            let bud = self.raw_fallbacks_budget.load(Ordering::Relaxed);
            let tot = hits + cold + bud;
            let pct = if tot > 0 { (hits as f64) * 100.0 / (tot as f64) } else { 0.0 };
            let used_mib = (self.arena.allocated_bytes() as f64) / (1024.0 * 1024.0);
            let cap_mib = (self.arena.max_bytes() as f64) / (1024.0 * 1024.0);
            eprintln!(
                "[r4] repacked={} arena={used_mib:.1}/{cap_mib:.0} MiB (min_hits={} max_nt={} async={} iq1m_nolut={} numa0={}) | hits={hits} ({pct:.1}%) cold_raw={cold} budget_raw={bud}",
                self.repacked_experts(),
                self.min_hits,
                self.max_repack_nt,
                self.async_repack as u8,
                self.iq1m_nolut as u8,
                numa_zone_a_available() as u8,
            );
        }
    }
}

impl R4ExpertCache {
    pub fn new(n_layers: usize, n_expert: usize, n_embd: usize, n_ff_exp: usize) -> Self {
        Self::with_limits_mode_ext(
            n_layers,
            n_expert,
            n_embd,
            n_ff_exp,
            r4_max_bytes(),
            r4_min_hits(),
            r4_max_repack_nt(),
            use_r4_async(),
            use_r4_iq1m_nolut(),
        )
    }

    pub fn with_limits(
        n_layers: usize,
        n_expert: usize,
        n_embd: usize,
        n_ff_exp: usize,
        max_bytes: usize,
        min_hits: u32,
        max_repack_nt: usize,
    ) -> Self {
        Self::with_limits_mode_ext(
            n_layers,
            n_expert,
            n_embd,
            n_ff_exp,
            max_bytes,
            min_hits,
            max_repack_nt,
            false,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_limits_mode(
        n_layers: usize,
        n_expert: usize,
        n_embd: usize,
        n_ff_exp: usize,
        max_bytes: usize,
        min_hits: u32,
        max_repack_nt: usize,
        async_repack: bool,
    ) -> Self {
        Self::with_limits_mode_ext(
            n_layers,
            n_expert,
            n_embd,
            n_ff_exp,
            max_bytes,
            min_hits,
            max_repack_nt,
            async_repack,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_limits_mode_ext(
        n_layers: usize,
        n_expert: usize,
        n_embd: usize,
        n_ff_exp: usize,
        max_bytes: usize,
        min_hits: u32,
        max_repack_nt: usize,
        async_repack: bool,
        iq1m_nolut: bool,
    ) -> Self {
        Self {
            n_embd,
            n_ff_exp,
            min_hits: min_hits.max(1),
            max_repack_nt,
            async_repack,
            iq1m_nolut,
            table: Arc::new(R4SlotTable::new(n_layers, n_expert)),
            arena: Arc::new(ThpArena::with_max_bytes(max_bytes)),
            staging_pool: Arc::new(Mutex::new(Vec::with_capacity(MAX_ASYNC_IN_FLIGHT))),
            async_in_flight: Arc::new(AtomicUsize::new(0)),
            r4_hits: AtomicUsize::new(0),
            raw_fallbacks_cold: AtomicUsize::new(0),
            raw_fallbacks_budget: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub fn iq1m_nolut(&self) -> bool {
        self.iq1m_nolut
    }

    #[inline]
    fn slot(&self, il: usize, eid: usize) -> &R4ExpertSlot {
        self.table.slot(il, eid)
    }

    #[inline]
    pub fn is_async(&self) -> bool {
        self.async_repack
    }

    #[inline]
    pub fn async_in_flight(&self) -> usize {
        self.async_in_flight.load(Ordering::Acquire)
    }

    /// Lock-free hot-path lookup (`1 Acquire load`).
    #[inline]
    pub fn get_ready(&self, il: usize, eid: usize) -> Option<R4ExpertPtrs> {
        let slot = self.slot(il, eid);
        if slot.state.load(Ordering::Acquire) == SLOT_READY {
            Some(unsafe { *slot.ptrs.get() })
        } else {
            None
        }
    }

    #[inline]
    pub fn is_ready(&self, il: usize, eid: usize) -> bool {
        self.slot(il, eid).state.load(Ordering::Acquire) == SLOT_READY
    }

    #[inline]
    pub fn slot_hits(&self, il: usize, eid: usize) -> u32 {
        self.slot(il, eid).hits.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn repacked_experts(&self) -> usize {
        self.table.repacked_experts.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn arena_bytes(&self) -> usize {
        self.arena.allocated_bytes()
    }

    #[inline]
    pub fn budget_bytes(&self) -> usize {
        self.arena.max_bytes()
    }

    #[inline]
    pub fn min_hits(&self) -> u32 {
        self.min_hits
    }

    #[inline]
    pub fn max_repack_nt(&self) -> usize {
        self.max_repack_nt
    }

    #[inline]
    pub fn hit_stats(&self) -> (usize, usize, usize) {
        (
            self.r4_hits.load(Ordering::Relaxed),
            self.raw_fallbacks_cold.load(Ordering::Relaxed),
            self.raw_fallbacks_budget.load(Ordering::Relaxed),
        )
    }

    #[inline]
    pub fn record_stats(&self, hits: usize, cold_raw: usize, budget_raw: usize) {
        if hits > 0 {
            self.r4_hits.fetch_add(hits, Ordering::Relaxed);
        }
        if cold_raw > 0 {
            self.raw_fallbacks_cold.fetch_add(cold_raw, Ordering::Relaxed);
        }
        if budget_raw > 0 {
            self.raw_fallbacks_budget.fetch_add(budget_raw, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn n_expert(&self) -> usize {
        self.table.n_expert
    }

    /// Record decode hits (`+= m_tok`) for an un-repacked expert when `nt <= max_repack_nt` and
    /// return `true` if it is eligible for async staging (warm, `SLOT_EMPTY`, and within budget).
    #[inline]
    pub fn record_hit_and_check_async_eligible(
        &self,
        il: usize,
        eid: usize,
        m_tok: usize,
        need_bytes: usize,
    ) -> bool {
        let slot = self.slot(il, eid);
        let delta = m_tok.clamp(1, u32::MAX as usize) as u32;
        let prev = slot.hits.load(Ordering::Relaxed);
        let hits_now = if prev < self.min_hits {
            slot.hits.fetch_add(delta, Ordering::Relaxed).saturating_add(delta)
        } else {
            prev
        };
        if hits_now < self.min_hits {
            return false;
        }
        if slot.state.load(Ordering::Acquire) != SLOT_EMPTY {
            return false;
        }
        if self.async_in_flight.load(Ordering::Relaxed) >= MAX_ASYNC_IN_FLIGHT {
            return false;
        }
        self.arena.allocated_bytes().saturating_add(need_bytes) <= self.arena.max_bytes()
    }

    /// Claim `(il, eid)` and prepare a parallel hot-L3 staging copy into an owned pooled `Vec<u8>`.
    /// Returns `None` without blocking if the slot is already taken, staging slots are full, or
    /// the arena budget is exhausted.
    pub fn prepare_async_stage(&self, il: usize, eid: usize, lr: RawLayerDesc) -> Option<AsyncStagePlan> {
        let need_bytes = self.expert_r4_bytes(&lr)?;
        if self.arena.allocated_bytes().saturating_add(need_bytes) > self.arena.max_bytes() {
            return None;
        }
        // Atomically reserve an in-flight staging slot (cap = MAX_ASYNC_IN_FLIGHT).
        loop {
            let cur = self.async_in_flight.load(Ordering::Relaxed);
            if cur >= MAX_ASYNC_IN_FLIGHT {
                return None;
            }
            if self
                .async_in_flight
                .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                break;
            }
        }

        let slot = self.slot(il, eid);
        if slot
            .state
            .compare_exchange(
                SLOT_EMPTY,
                SLOT_BUILDING,
                Ordering::Acquire,
                Ordering::Acquire,
            )
            .is_err()
        {
            self.async_in_flight.fetch_sub(1, Ordering::Release);
            return None;
        }

        let Some(ptrs) = self.try_alloc_expert(&lr) else {
            slot.state.store(SLOT_EMPTY, Ordering::Release);
            self.async_in_flight.fetch_sub(1, Ordering::Release);
            let _lk = self.table.wait_mu.lock().unwrap();
            self.table.wait_cv.notify_all();
            return None;
        };

        let raw_total = lr.gate_mat_bytes + lr.up_mat_bytes + lr.down_mat_bytes;
        let mut raw_buf = {
            let mut pool = self.staging_pool.lock().unwrap();
            pool.pop().unwrap_or_else(|| Vec::with_capacity(raw_total))
        };
        if raw_buf.len() < raw_total {
            raw_buf.resize(raw_total, 0u8);
        }

        const ASYNC_RG_CHUNK: usize = 8; // 32 rows (~12-18 us/chunk) for sub-20us MoE wakeup!
        let nb_x = self.n_embd / 256;
        let nb_ff = self.n_ff_exp / 256;
        let ng_ff = r4_n_groups(self.n_ff_exp);
        let ng_d = r4_n_groups(self.n_embd);
        let mut chunks = Vec::with_capacity((ng_ff * 2 + ng_d) / ASYNC_RG_CHUNK + 4);
        let mats = [
            (lr.gate_ty, 0usize, lr.gate_mat_bytes, self.n_ff_exp, nb_x, ptrs.gate_ptr, ng_ff),
            (lr.up_ty, lr.gate_mat_bytes, lr.up_mat_bytes, self.n_ff_exp, nb_x, ptrs.up_ptr, ng_ff),
            (lr.down_ty, lr.gate_mat_bytes + lr.up_mat_bytes, lr.down_mat_bytes, self.n_embd, nb_ff, ptrs.down_ptr, ng_d),
        ];
        for (ty, raw_off, raw_len, nrows, nb, dst_p, ng) in mats {
            let mut rg = 0usize;
            while rg < ng {
                let rg_end = (rg + ASYNC_RG_CHUNK).min(ng);
                chunks.push(AsyncRepackChunk {
                    ty,
                    iq1m_nolut: self.iq1m_nolut,
                    raw_off,
                    raw_len,
                    nrows,
                    nb,
                    dst_ptr: dst_p as usize,
                    rg_start: rg,
                    rg_end,
                });
                rg = rg_end;
            }
        }
        let n_chunks = chunks.len();
        let copy_chunk_bytes = 256 * 1024usize;
        let n_copy_items = (raw_total + copy_chunk_bytes - 1) / copy_chunk_bytes;

        let job = AsyncRepackJob {
            il,
            eid,
            ptrs,
            raw_buf: UnsafeCell::new(raw_buf),
            chunks,
            next_chunk: AtomicUsize::new(0),
            remaining_chunks: AtomicUsize::new(n_chunks),
            table: Arc::clone(&self.table),
            _arena: Arc::clone(&self.arena),
            staging_pool: Arc::clone(&self.staging_pool),
            in_flight: Arc::clone(&self.async_in_flight),
        };
        Some(AsyncStagePlan {
            job: Some(job),
            gate_src: unsafe { lr.gate_ptr.add(eid * lr.gate_mat_bytes) as usize },
            gate_len: lr.gate_mat_bytes,
            up_src: unsafe { lr.up_ptr.add(eid * lr.up_mat_bytes) as usize },
            up_len: lr.up_mat_bytes,
            down_src: unsafe { lr.down_ptr.add(eid * lr.down_mat_bytes) as usize },
            down_len: lr.down_mat_bytes,
            copy_chunk_bytes,
            n_copy_items,
        })
    }

    /// Aligned arena byte footprint required for one `(gate, up, down)` expert in layer `lr`.
    #[inline]
    pub fn expert_r4_bytes(&self, lr: &RawLayerDesc) -> Option<usize> {
        let nb_x = self.n_embd / 256;
        let nb_ff = self.n_ff_exp / 256;
        let gate_bytes = r4_matrix_bytes_ext(lr.gate_ty, self.n_ff_exp, nb_x, self.iq1m_nolut)?;
        let up_bytes = r4_matrix_bytes_ext(lr.up_ty, self.n_ff_exp, nb_x, self.iq1m_nolut)?;
        let down_bytes = r4_matrix_bytes_ext(lr.down_ty, self.n_embd, nb_ff, self.iq1m_nolut)?;
        let gate_stride = align_up(gate_bytes, 64);
        let up_stride = align_up(up_bytes, 64);
        Some(gate_stride + up_stride + align_up(down_bytes, 64))
    }

    fn try_alloc_expert(&self, lr: &RawLayerDesc) -> Option<R4ExpertPtrs> {
        let nb_x = self.n_embd / 256;
        let nb_ff = self.n_ff_exp / 256;
        let gate_bytes = r4_matrix_bytes_ext(lr.gate_ty, self.n_ff_exp, nb_x, self.iq1m_nolut)?;
        let up_bytes = r4_matrix_bytes_ext(lr.up_ty, self.n_ff_exp, nb_x, self.iq1m_nolut)?;
        let down_bytes = r4_matrix_bytes_ext(lr.down_ty, self.n_embd, nb_ff, self.iq1m_nolut)?;

        // Pack gate + up + down contiguously (each 64-byte aligned) inside one arena allocation
        // for optimal THP spatial locality per expert.
        let gate_stride = align_up(gate_bytes, 64);
        let up_stride = align_up(up_bytes, 64);
        let total = gate_stride + up_stride + align_up(down_bytes, 64);
        let base = self.arena.try_alloc_aligned64(total)?;
        let gate_ptr = base as *const u8;
        let up_ptr = unsafe { base.add(gate_stride) as *const u8 };
        let down_ptr = unsafe { base.add(gate_stride + up_stride) as *const u8 };
        Some(R4ExpertPtrs {
            gate_ptr,
            up_ptr,
            down_ptr,
            gate_bytes,
            up_bytes,
            down_bytes,
        })
    }

    fn push_expert_chunks(&self, eid: usize, lr: &RawLayerDesc, ptrs: &R4ExpertPtrs, out: &mut Vec<RepackChunk>) {
        const RG_CHUNK: usize = 16; // 64 rows per repack chunk
        let nb_x = self.n_embd / 256;
        let nb_ff = self.n_ff_exp / 256;
        let ng_ff = r4_n_groups(self.n_ff_exp);
        let ng_d = r4_n_groups(self.n_embd);

        let mats = [
            (lr.gate_ty, unsafe { lr.gate_ptr.add(eid * lr.gate_mat_bytes) }, lr.gate_mat_bytes, self.n_ff_exp, nb_x, ptrs.gate_ptr, ng_ff),
            (lr.up_ty, unsafe { lr.up_ptr.add(eid * lr.up_mat_bytes) }, lr.up_mat_bytes, self.n_ff_exp, nb_x, ptrs.up_ptr, ng_ff),
            (lr.down_ty, unsafe { lr.down_ptr.add(eid * lr.down_mat_bytes) }, lr.down_mat_bytes, self.n_embd, nb_ff, ptrs.down_ptr, ng_d),
        ];
        for (ty, raw_p, raw_len, nrows, nb, dst_p, ng) in mats {
            let mut rg = 0usize;
            while rg < ng {
                let rg_end = (rg + RG_CHUNK).min(ng);
                out.push(RepackChunk {
                    ty,
                    iq1m_nolut: self.iq1m_nolut,
                    raw_ptr: raw_p as usize,
                    raw_len,
                    nrows,
                    nb,
                    dst_ptr: dst_p as usize,
                    rg_start: rg,
                    rg_end,
                });
                rg = rg_end;
            }
        }
    }

    /// Thread-safe single-expert get-or-repack respecting the arena budget (bypasses `min_hits`).
    /// Returns `None` if the arena budget is exhausted or the layer quant type is unsupported.
    ///
    /// # Safety
    /// Raw pointers in `lr` must stay valid for the duration of this call.
    pub unsafe fn try_get_or_repack(&self, il: usize, eid: usize, lr: RawLayerDesc) -> Option<R4ExpertPtrs> {
        if let Some(p) = self.get_ready(il, eid) {
            return Some(p);
        }
        let batch = self.claim_batch(il, &[eid], lr);
        if !batch.is_empty() {
            batch.run_all_serial();
            self.publish_batch(batch);
        }
        self.get_ready(il, eid)
    }

    /// Thread-safe single-expert get-or-repack (panics only if arena budget is exhausted).
    ///
    /// # Safety
    /// Raw pointers in `lr` must stay valid for the duration of this call.
    pub unsafe fn get_or_repack(&self, il: usize, eid: usize, lr: RawLayerDesc) -> R4ExpertPtrs {
        self.try_get_or_repack(il, eid, lr)
            .expect("expert ready after publish (check R4 budget)")
    }

    /// Unconditionally claim un-repacked experts in `eids` (respecting `self.arena.max_bytes()`).
    pub fn claim_batch(&self, il: usize, eids: &[usize], lr: RawLayerDesc) -> R4RepackBatch<'_> {
        let reqs: Vec<(usize, usize)> = eids.iter().map(|&eid| (eid, 1usize)).collect();
        self.claim_batch_inner(il, &reqs, lr, false)
    }

    /// Hit-gated and budget-bounded batch claim for `reqs: &[(eid, m_tok)]`:
    /// - Skips hit-counting and repacking entirely when `nt > self.max_repack_nt` (large prefill).
    /// - For `nt <= self.max_repack_nt`, adds `m_tok` to each un-repacked slot's hit counter and
    ///   only repacks experts reaching `hits >= self.min_hits` within `self.arena.max_bytes()`.
    pub fn claim_batch_gated(
        &self,
        il: usize,
        reqs: &[(usize, usize)],
        nt: usize,
        lr: RawLayerDesc,
    ) -> R4RepackBatch<'_> {
        if nt > self.max_repack_nt {
            return R4RepackBatch {
                cache: self,
                il,
                claimed: Vec::new(),
                chunks: Vec::new(),
                published: true,
            };
        }
        self.claim_batch_inner(il, reqs, lr, true)
    }

    fn claim_batch_inner(
        &self,
        il: usize,
        reqs: &[(usize, usize)],
        lr: RawLayerDesc,
        use_hit_gate: bool,
    ) -> R4RepackBatch<'_> {
        let mut claimed = Vec::new();
        let mut chunks = Vec::new();
        let mut wait_eids = Vec::new();
        let Some(need_bytes) = self.expert_r4_bytes(&lr) else {
            return R4RepackBatch {
                cache: self,
                il,
                claimed,
                chunks,
                published: true,
            };
        };

        for &(eid, m_tok) in reqs {
            let slot = self.slot(il, eid);
            let st = slot.state.load(Ordering::Acquire);
            if st == SLOT_READY {
                continue;
            }
            if claimed.iter().any(|c: &ClaimedExpert| c.eid == eid) {
                continue;
            }
            if use_hit_gate {
                let delta = m_tok.clamp(1, u32::MAX as usize) as u32;
                let prev = slot.hits.load(Ordering::Relaxed);
                let hits_now = if prev < self.min_hits {
                    slot.hits.fetch_add(delta, Ordering::Relaxed).saturating_add(delta)
                } else {
                    prev
                };
                if hits_now < self.min_hits {
                    continue;
                }
            }
            // Lock-free budget fast-check before competing for SLOT_BUILDING.
            if self.arena.allocated_bytes().saturating_add(need_bytes) > self.arena.max_bytes() {
                continue;
            }
            match slot.state.compare_exchange(
                SLOT_EMPTY,
                SLOT_BUILDING,
                Ordering::Acquire,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    if let Some(ptrs) = self.try_alloc_expert(&lr) {
                        self.push_expert_chunks(eid, &lr, &ptrs, &mut chunks);
                        claimed.push(ClaimedExpert { eid, ptrs });
                    } else {
                        // Lost final-slot budget race to another thread; release slot cleanly.
                        slot.state.store(SLOT_EMPTY, Ordering::Release);
                        let _lk = self.table.wait_mu.lock().unwrap();
                        self.table.wait_cv.notify_all();
                    }
                }
                Err(SLOT_READY) => {}
                Err(SLOT_BUILDING) => {
                    wait_eids.push(eid);
                }
                Err(_) => unreachable!(),
            }
        }

        // Wait for any peer thread that concurrently claimed one of our requested experts.
        if !wait_eids.is_empty() {
            let mut lk = self.table.wait_mu.lock().unwrap();
            loop {
                let mut still_waiting = false;
                for &eid in &wait_eids {
                    if claimed.iter().any(|c: &ClaimedExpert| c.eid == eid) {
                        continue;
                    }
                    let slot = self.slot(il, eid);
                    match slot.state.load(Ordering::Acquire) {
                        SLOT_READY => {}
                        SLOT_BUILDING => {
                            still_waiting = true;
                        }
                        SLOT_EMPTY => {
                            // Peer aborted or budget exhausted; only retry if budget still permits.
                            if self.arena.allocated_bytes().saturating_add(need_bytes)
                                > self.arena.max_bytes()
                            {
                                continue;
                            }
                            if slot
                                .state
                                .compare_exchange(
                                    SLOT_EMPTY,
                                    SLOT_BUILDING,
                                    Ordering::Acquire,
                                    Ordering::Acquire,
                                )
                                .is_ok()
                            {
                                if let Some(ptrs) = self.try_alloc_expert(&lr) {
                                    self.push_expert_chunks(eid, &lr, &ptrs, &mut chunks);
                                    claimed.push(ClaimedExpert { eid, ptrs });
                                } else {
                                    slot.state.store(SLOT_EMPTY, Ordering::Release);
                                    self.table.wait_cv.notify_all();
                                }
                            } else {
                                still_waiting = true;
                            }
                        }
                        _ => unreachable!(),
                    }
                }
                if !still_waiting {
                    break;
                }
                lk = self.table.wait_cv.wait(lk).unwrap();
            }
        }

        R4RepackBatch {
            cache: self,
            il,
            claimed,
            chunks,
            published: false,
        }
    }

    /// Publish all experts claimed in `batch` with `Release` visibility.
    pub fn publish_batch(&self, mut batch: R4RepackBatch<'_>) {
        if batch.claimed.is_empty() {
            batch.published = true;
            return;
        }
        let n = batch.claimed.len();
        for c in &batch.claimed {
            let slot = self.slot(batch.il, c.eid);
            unsafe {
                *slot.ptrs.get() = c.ptrs;
            }
            slot.state.store(SLOT_READY, Ordering::Release);
        }
        self.table.repacked_experts.fetch_add(n, Ordering::Relaxed);
        batch.published = true;
        let _lk = self.table.wait_mu.lock().unwrap();
        self.table.wait_cv.notify_all();
    }

    /// Eagerly repack experts across all layers up to `self.arena.max_bytes()` using a temporary
    /// scoped thread pool (does not touch `Dsv41CpuPool::global`).
    ///
    /// # Safety
    /// All pointers in `layers` must remain valid for the duration of this call.
    pub unsafe fn repack_all_eager(&self, layers: &[RawLayerDesc]) {
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 12))
            .unwrap_or(12);
        let all_eids: Vec<usize> = (0..self.table.n_expert).collect();
        for (il, &lr) in layers.iter().enumerate() {
            if !r4_supported(lr.gate_ty) || !r4_supported(lr.up_ty) || !r4_supported(lr.down_ty) {
                continue;
            }
            let batch = self.claim_batch(il, &all_eids, lr);
            if batch.is_empty() {
                continue;
            }
            let total = batch.total_items();
            let next = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..n_threads {
                    s.spawn(|| loop {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        if idx >= total {
                            break;
                        }
                        batch.run_item(idx);
                    });
                }
            });
            self.publish_batch(batch);
        }
    }
}

// ---------------------------------------------------------------------------
// Portable Scalar `_R4` Reference Evaluators (non-x86_64 fallback + parity check)
// ---------------------------------------------------------------------------

/// Evaluate `IQ1_M_R4` rows `row_start..row_end` for `m_tok` tokens in block-major `packed` layout
/// (`packed[i * m_tok + t]`), writing `out_ptr[t * out_stride + r]`.
///
/// # Safety
/// Caller must ensure `mat` has at least `r4_n_groups(row_end) * nb` blocks, `packed` has `nb * m_tok`
/// blocks, and `out_ptr` is writable at `t * out_stride + r` for `t in 0..m_tok`, `r in row_start..row_end`.
pub unsafe fn matmul_iq1_m_r4_scalar(
    mat: *const BlockIq1MR4,
    nb: usize,
    row_start: usize,
    row_end: usize,
    packed: *const BlockQ8K,
    m_tok: usize,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    if row_start >= row_end {
        return;
    }
    let rg_start = row_start / 4;
    let rg_end = (row_end + 3) / 4;

    for rg in rg_start..rg_end {
        let r_base = rg * 4;
        let k0 = row_start.saturating_sub(r_base);
        let k1 = (row_end - r_base).min(4);
        let g = mat.add(rg * nb);
        let mut sums = [[0.0f32; 4]; 32];

        for i in 0..nb {
            let b = &*g.add(i);
            let yb_base = packed.add(i * m_tok);
            let mut wd = [0.0f32; 4];
            let mut ls = [[0i32; 16]; 4];
            for k in k0..k1 {
                wd[k] = f16_to_f32(b.d[k]) * IQ1M_DELTA;
                for j in 0..8 {
                    ls[k][2 * j] = (b.sc4[k][j] & 0x0f) as i32;
                    ls[k][2 * j + 1] = (b.sc4[k][j] >> 4) as i32;
                }
            }
            for t in 0..m_tok {
                let yb = &*yb_base.add(t);
                for k in k0..k1 {
                    let mut acc = 0i32;
                    for p in 0..4 {
                        let qh32 = (b.qh[k].as_ptr().add(p * 4) as *const u32).read_unaligned();
                        for gg in 0..8 {
                            let q = b.qs[k][p * 8 + gg] as usize;
                            let h = ((qh32 >> ((gg / 2) * 8)) & 0xff) as usize;
                            let idx = q | (((if (gg & 1) != 0 { h << 4 } else { h << 8 })) & 0x700);
                            let delta = if (h & (if (gg & 1) != 0 { 0x80 } else { 0x08 })) != 0 {
                                -1i32
                            } else {
                                1i32
                            };
                            let gv = IQ1S_GRID[idx].to_le_bytes();
                            let scale = ls[k][p * 4 + gg / 2];
                            let mut lsum = 0i32;
                            for j in 0..8 {
                                let w = 8 * (gv[j] as i8 as i32) + delta;
                                lsum += w * (yb.qs[p * 64 + gg * 8 + j] as i32);
                            }
                            acc += scale * lsum;
                        }
                    }
                    sums[t][k] = (wd[k] * yb.d).mul_add(acc as f32, sums[t][k]);
                }
            }
        }
        for t in 0..m_tok {
            for k in k0..k1 {
                *out_ptr.add(t * out_stride + r_base + k) = sums[t][k];
            }
        }
    }
}

/// Portable scalar evaluator for zero-LUT `IQ1_M_R4_NOLUT` (`BlockIq1MR4Nolut`, bit-exact vs `IQ1_M_R4`).
///
/// # Safety
/// Same invariants as [`matmul_iq1_m_r4_scalar`].
pub unsafe fn matmul_iq1_m_r4_nolut_scalar(
    mat: *const BlockIq1MR4Nolut,
    nb: usize,
    row_start: usize,
    row_end: usize,
    packed: *const BlockQ8K,
    m_tok: usize,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    if row_start >= row_end {
        return;
    }
    let rg_start = row_start / 4;
    let rg_end = (row_end + 3) / 4;

    for rg in rg_start..rg_end {
        let r_base = rg * 4;
        let k0 = row_start.saturating_sub(r_base);
        let k1 = (row_end - r_base).min(4);
        let g = mat.add(rg * nb);
        let mut sums = [[0.0f32; 4]; 32];

        for i in 0..nb {
            let b = &*g.add(i);
            let yb_base = packed.add(i * m_tok);
            let mut wd = [0.0f32; 4];
            let mut ls = [[0i32; 16]; 4];
            for k in k0..k1 {
                wd[k] = f16_to_f32(b.d[k]) * IQ1M_DELTA;
                for j in 0..8 {
                    ls[k][2 * j] = (b.sc4[k][j] & 0x0f) as i32;
                    ls[k][2 * j + 1] = (b.sc4[k][j] >> 4) as i32;
                }
            }
            for t in 0..m_tok {
                let yb = &*yb_base.add(t);
                for k in k0..k1 {
                    let mut acc = 0i32;
                    for quarter in 0..4 {
                        let shift = (quarter * 2) as u32;
                        let pd = b.pos_delta[k][quarter];
                        for gg in 0..8 {
                            let delta = if ((pd >> gg) & 1) != 0 { 1i32 } else { -1i32 };
                            let scale = ls[k][quarter * 4 + gg / 2];
                            let mut lsum = 0i32;
                            for j in 0..8 {
                                let v2 = ((b.q2[k][gg * 8 + j] >> shift) & 3) as i32;
                                let gv = v2 - 1;
                                let w = 8 * gv + delta;
                                lsum += w * (yb.qs[quarter * 64 + gg * 8 + j] as i32);
                            }
                            acc += scale * lsum;
                        }
                    }
                    sums[t][k] = (wd[k] * yb.d).mul_add(acc as f32, sums[t][k]);
                }
            }
        }
        for t in 0..m_tok {
            for k in k0..k1 {
                *out_ptr.add(t * out_stride + r_base + k) = sums[t][k];
            }
        }
    }
}

/// Portable scalar evaluator for `IQ2_XXS_R4`.
///
/// # Safety
/// Same invariants as [`matmul_iq1_m_r4_scalar`].
pub unsafe fn matmul_iq2_xxs_r4_scalar(
    mat: *const BlockIq2XxsR4,
    nb: usize,
    row_start: usize,
    row_end: usize,
    packed: *const BlockQ8K,
    m_tok: usize,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    if row_start >= row_end {
        return;
    }
    let rg_start = row_start / 4;
    let rg_end = (row_end + 3) / 4;

    for rg in rg_start..rg_end {
        let r_base = rg * 4;
        let k0 = row_start.saturating_sub(r_base);
        let k1 = (row_end - r_base).min(4);
        let g = mat.add(rg * nb);
        let mut sums = [[0.0f32; 4]; 32];

        for i in 0..nb {
            let b = &*g.add(i);
            let yb_base = packed.add(i * m_tok);
            let mut wd = [0.0f32; 4];
            let mut ls = [[0i32; 8]; 4];
            for k in k0..k1 {
                wd[k] = f16_to_f32(b.d[k]) * 0.125f32;
                for j in 0..4 {
                    ls[k][2 * j] = 2 * ((b.sc4[k][j] & 0x0f) as i32) + 1;
                    ls[k][2 * j + 1] = 2 * ((b.sc4[k][j] >> 4) as i32) + 1;
                }
            }
            for t in 0..m_tok {
                let yb = &*yb_base.add(t);
                for k in k0..k1 {
                    let mut acc = 0i32;
                    for ib in 0..8 {
                        let scale = ls[k][ib];
                        let mut sumi = 0i32;
                        for l in 0..4 {
                            let gg = ib * 4 + l;
                            let gv = IQ2XXS_GRID[b.gidx[k][gg] as usize].to_le_bytes();
                            let sm = b.signs[k][gg];
                            for j in 0..8 {
                                let w = gv[j] as i32;
                                let q = yb.qs[gg * 8 + j] as i32;
                                sumi += if ((sm >> j) & 1) != 0 { -w * q } else { w * q };
                            }
                        }
                        acc += scale * sumi;
                    }
                    sums[t][k] = (wd[k] * yb.d).mul_add(acc as f32, sums[t][k]);
                }
            }
        }
        for t in 0..m_tok {
            for k in k0..k1 {
                *out_ptr.add(t * out_stride + r_base + k) = sums[t][k];
            }
        }
    }
}

/// Portable scalar evaluator for `IQ2_XS_R4`.
///
/// # Safety
/// Same invariants as [`matmul_iq1_m_r4_scalar`].
pub unsafe fn matmul_iq2_xs_r4_scalar(
    mat: *const BlockIq2XsR4,
    nb: usize,
    row_start: usize,
    row_end: usize,
    packed: *const BlockQ8K,
    m_tok: usize,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    if row_start >= row_end {
        return;
    }
    let rg_start = row_start / 4;
    let rg_end = (row_end + 3) / 4;

    for rg in rg_start..rg_end {
        let r_base = rg * 4;
        let k0 = row_start.saturating_sub(r_base);
        let k1 = (row_end - r_base).min(4);
        let g = mat.add(rg * nb);
        let mut sums = [[0.0f32; 4]; 32];

        for i in 0..nb {
            let b = &*g.add(i);
            let yb_base = packed.add(i * m_tok);
            let mut wd = [0.0f32; 4];
            let mut ls = [[0i32; 16]; 4];
            for k in k0..k1 {
                wd[k] = f16_to_f32(b.d[k]) * 0.125f32;
                for j in 0..8 {
                    ls[k][2 * j] = 2 * ((b.sc[k][j] & 0x0f) as i32) + 1;
                    ls[k][2 * j + 1] = 2 * ((b.sc[k][j] >> 4) as i32) + 1;
                }
            }
            for t in 0..m_tok {
                let yb = &*yb_base.add(t);
                for k in k0..k1 {
                    let hi = b.idx_hi[k];
                    let mut acc = 0i32;
                    for gg in 0..32 {
                        let idx = (b.idx_lo[k][gg] as usize) | ((((hi >> gg) & 1) as usize) << 8);
                        let gv = IQ2XS_GRID[idx].to_le_bytes();
                        let sm = b.signs[k][gg];
                        let scale = ls[k][gg / 2];
                        let mut sumi = 0i32;
                        for j in 0..8 {
                            let w = gv[j] as i32;
                            let q = yb.qs[gg * 8 + j] as i32;
                            sumi += if ((sm >> j) & 1) != 0 { -w * q } else { w * q };
                        }
                        acc += scale * sumi;
                    }
                    sums[t][k] = (wd[k] * yb.d).mul_add(acc as f32, sums[t][k]);
                }
            }
        }
        for t in 0..m_tok {
            for k in k0..k1 {
                *out_ptr.add(t * out_stride + r_base + k) = sums[t][k];
            }
        }
    }
}
