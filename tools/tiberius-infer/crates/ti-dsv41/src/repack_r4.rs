use std::cell::UnsafeCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use ti_format::gguf::GgmlType;

use crate::config::{BackingStoragePolicy, Dsv41RuntimeConfig};
#[cfg(target_os = "linux")]
use crate::config::NumaNode0Policy;
use crate::quants::{f16_to_f32, BlockQ8K, IQ1M_DELTA};
use crate::tables::{IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS};

pub const DEFAULT_R4_MAX_MIB: usize = 12_288;

pub const DEFAULT_R4_MIN_HITS: u32 = 2;

pub const DEFAULT_R4_MAX_REPACK_NT: usize = 8;

pub const DEFAULT_R4_DAX_CAP_MIB: usize = 112_640;

pub const DEFAULT_R4_ZONE_A_RESERVE_MIB: usize = 14_336;

pub const DEFAULT_R4_DSPARK_RESERVE_MIB: usize = 4_096;

pub const DEFAULT_DAX_R4_COLD_WINDOW_EPOCHS: u64 = 8_000;

pub const DEFAULT_DAX_R4_COLD_STEP_CAP: u32 = 1;

pub const LARGE_ARENA_SLAB_THRESHOLD: usize = 32usize << 30;

#[inline]
pub fn use_cpu_r4() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| Dsv41RuntimeConfig::from_env_or_default().cpu_r4)
}

#[inline]
pub fn use_r4_eager() -> bool {
    static EAGER: OnceLock<bool> = OnceLock::new();
    *EAGER.get_or_init(|| Dsv41RuntimeConfig::from_env_or_default().r4_eager)
}

#[inline]
pub fn r4_max_bytes() -> usize {
    static MAX_BYTES: OnceLock<usize> = OnceLock::new();
    *MAX_BYTES.get_or_init(|| {
        Dsv41RuntimeConfig::from_env_or_default()
            .r4_max_mib
            .saturating_mul(1024 * 1024)
    })
}

#[inline]
pub fn r4_min_hits() -> u32 {
    static MIN_HITS: OnceLock<u32> = OnceLock::new();
    *MIN_HITS.get_or_init(|| Dsv41RuntimeConfig::from_env_or_default().r4_min_hits.max(1))
}

#[inline]
pub fn r4_max_repack_nt() -> usize {
    static MAX_NT: OnceLock<usize> = OnceLock::new();
    *MAX_NT.get_or_init(|| Dsv41RuntimeConfig::from_env_or_default().r4_max_repack_nt)
}

#[inline]
pub fn r4_stats_enabled() -> bool {
    static STATS: OnceLock<bool> = OnceLock::new();
    *STATS.get_or_init(|| Dsv41RuntimeConfig::from_env_or_default().r4_stats)
}

#[inline]
pub fn use_r4_async() -> bool {
    static ASYNC_ON: OnceLock<bool> = OnceLock::new();
    *ASYNC_ON.get_or_init(|| Dsv41RuntimeConfig::from_env_or_default().r4_async)
}

#[inline]
pub fn use_r4_iq1m_nolut() -> bool {
    static NOLUT: OnceLock<bool> = OnceLock::new();
    *NOLUT.get_or_init(|| Dsv41RuntimeConfig::from_env_or_default().r4_iq1m_nolut)
}

#[inline]
pub fn numa_zone_a_available() -> bool {
    #[cfg(target_os = "linux")]
    {
        static AVAIL: OnceLock<bool> = OnceLock::new();
        *AVAIL.get_or_init(|| {
            if Dsv41RuntimeConfig::from_env_or_default().numa_node0 == NumaNode0Policy::Off {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumaBindOutcome {
    Unbound,
    BindOk,
    PreferredFallback,
}

#[inline]
pub fn mbind_prefer_node0_outcome(ptr: *mut u8, len: usize) -> NumaBindOutcome {
    #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        if !numa_zone_a_available() || ptr.is_null() || len == 0 {
            return NumaBindOutcome::Unbound;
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
            match Dsv41RuntimeConfig::from_env_or_default().numa_node0 {
                NumaNode0Policy::Preferred => MPOL_PREFERRED,
                _ => MPOL_BIND,
            }
        });

        extern "C" {
            fn syscall(num: isize, ...) -> isize;
        }

        let start = (ptr as usize) & !(PAGE_SIZE - 1);
        let Some(raw_end) = (ptr as usize).checked_add(len) else {
            return NumaBindOutcome::Unbound;
        };
        let end = align_up(raw_end, PAGE_SIZE);
        if end <= start {
            return NumaBindOutcome::Unbound;
        }
        let nodemask: usize = 1usize;
        let maxnode: usize = 64;
        let flags: u32 = 0;
        // SAFETY: start..end is a page-aligned valid anonymous mapping and nodemask points to a valid usize bitmask.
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
            if mode == MPOL_BIND {
                NumaBindOutcome::BindOk
            } else {
                NumaBindOutcome::PreferredFallback
            }
        } else if mode == MPOL_BIND {
            // SAFETY: start..end is a page-aligned valid anonymous mapping and nodemask points to a valid usize bitmask.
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
            if rc2 == 0 {
                NumaBindOutcome::PreferredFallback
            } else {
                NumaBindOutcome::Unbound
            }
        } else {
            NumaBindOutcome::Unbound
        }
    }
    #[cfg(not(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        let _ = (ptr, len);
        NumaBindOutcome::Unbound
    }
}

#[inline]
pub fn mbind_prefer_node0(ptr: *mut u8, len: usize) -> bool {
    mbind_prefer_node0_outcome(ptr, len) != NumaBindOutcome::Unbound
}

pub fn parse_node0_meminfo_bytes(text: &str) -> Option<(usize, usize)> {
    let mut mem_total = 0usize;
    let mut mem_free = 0usize;
    let mut active_file = 0usize;
    let mut inactive_file = 0usize;
    let mut file_pages = 0usize;
    let mut sreclaim = 0usize;
    let mut has_split_file = false;
    for line in text.lines() {
        let parse_kb = |rest: &str| -> Option<usize> {
            rest.split_whitespace()
                .next()?
                .parse::<usize>()
                .ok()
                .map(|v| v.saturating_mul(1024))
        };
        if let Some((_, rest)) = line.split_once("MemTotal:") {
            mem_total = parse_kb(rest).unwrap_or(0);
        } else if let Some((_, rest)) = line.split_once("MemFree:") {
            mem_free = parse_kb(rest).unwrap_or(0);
        } else if let Some((_, rest)) = line.split_once("Active(file):") {
            active_file = parse_kb(rest).unwrap_or(0);
            has_split_file = true;
        } else if let Some((_, rest)) = line.split_once("Inactive(file):") {
            inactive_file = parse_kb(rest).unwrap_or(0);
            has_split_file = true;
        } else if let Some((_, rest)) = line.split_once("FilePages:") {
            file_pages = parse_kb(rest).unwrap_or(0);
        } else if let Some((_, rest)) = line.split_once("SReclaimable:") {
            sreclaim = parse_kb(rest).unwrap_or(0);
        }
    }
    if mem_total == 0 {
        return None;
    }
    let reclaim_file = if has_split_file {
        active_file.saturating_add(inactive_file)
    } else {
        file_pages
    };
    let avail = mem_free
        .saturating_add(reclaim_file)
        .saturating_add(sreclaim)
        .min(mem_total);
    Some((mem_total, avail))
}

pub fn parse_proc_meminfo_avail_bytes(text: &str) -> Option<(usize, usize)> {
    let mut mem_total = 0usize;
    let mut mem_avail = None;
    let mut mem_free = 0usize;
    let mut buffers = 0usize;
    let mut cached = 0usize;
    let mut sreclaim = 0usize;
    for line in text.lines() {
        let parse_kb = |rest: &str| -> Option<usize> {
            rest.split_whitespace()
                .next()?
                .parse::<usize>()
                .ok()
                .map(|v| v.saturating_mul(1024))
        };
        if let Some((_, rest)) = line.split_once("MemTotal:") {
            mem_total = parse_kb(rest).unwrap_or(0);
        } else if let Some((_, rest)) = line.split_once("MemAvailable:") {
            mem_avail = parse_kb(rest);
        } else if let Some((_, rest)) = line.split_once("MemFree:") {
            mem_free = parse_kb(rest).unwrap_or(0);
        } else if let Some((_, rest)) = line.split_once("Buffers:") {
            buffers = parse_kb(rest).unwrap_or(0);
        } else if let Some((_, rest)) = line.split_once("Cached:") {
            cached = parse_kb(rest).unwrap_or(0);
        } else if let Some((_, rest)) = line.split_once("SReclaimable:") {
            sreclaim = parse_kb(rest).unwrap_or(0);
        }
    }
    if mem_total == 0 {
        return None;
    }
    let avail = mem_avail
        .unwrap_or_else(|| {
            mem_free
                .saturating_add(buffers)
                .saturating_add(cached)
                .saturating_add(sreclaim)
        })
        .min(mem_total);
    Some((mem_total, avail))
}

pub fn linux_zone_a_mem_bytes() -> Option<(usize, usize)> {
    #[cfg(target_os = "linux")]
    {
        if let Ok(s) = std::fs::read_to_string("/sys/devices/system/node/node0/meminfo") {
            if let Some(res) = parse_node0_meminfo_bytes(&s) {
                return Some(res);
            }
        }
        if let Ok(s) = std::fs::read_to_string("/proc/meminfo") {
            return parse_proc_meminfo_avail_bytes(&s);
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct R4BudgetInput {
    pub detected_dax: bool,
    pub dspark_active: bool,
    pub zone_a_avail_mib: Option<usize>,
    pub model_non_vram_r4_mib: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct R4BudgetPlan {
    pub effective_dax: bool,
    pub budget_mib: usize,
    pub cold_window_epochs: u64,
    pub cold_step_cap: u32,
    pub zone_a_capped: bool,
    pub dspark_reserved_mib: usize,
}

pub fn compute_r4_budget_plan(cfg: &Dsv41RuntimeConfig, input: R4BudgetInput) -> R4BudgetPlan {
    let effective_dax = match cfg.backing_storage {
        BackingStoragePolicy::Auto => input.detected_dax,
        BackingStoragePolicy::Dax => true,
        BackingStoragePolicy::PageCache => false,
    };
    let cold_window_epochs = cfg.r4_cold_window_epochs.unwrap_or(if effective_dax {
        DEFAULT_DAX_R4_COLD_WINDOW_EPOCHS
    } else {
        0
    });
    let cold_step_cap = cfg.r4_cold_step_cap.unwrap_or(if effective_dax {
        DEFAULT_DAX_R4_COLD_STEP_CAP
    } else {
        0
    });

    if !cfg.cpu_r4 {
        return R4BudgetPlan {
            effective_dax,
            budget_mib: 0,
            cold_window_epochs,
            cold_step_cap,
            zone_a_capped: false,
            dspark_reserved_mib: 0,
        };
    }

    if cfg.r4_eager || cfg.r4_max_mib_explicit {
        return R4BudgetPlan {
            effective_dax,
            budget_mib: cfg.r4_max_mib,
            cold_window_epochs,
            cold_step_cap,
            zone_a_capped: false,
            dspark_reserved_mib: 0,
        };
    }

    if !effective_dax {
        let budget_mib = if input.dspark_active && cfg.r4_max_mib == DEFAULT_R4_MAX_MIB {
            crate::dspark::DSPARK_HYBRID_TARGET_R4_MAX_MIB
        } else {
            cfg.r4_max_mib
        };
        return R4BudgetPlan {
            effective_dax: false,
            budget_mib,
            cold_window_epochs,
            cold_step_cap,
            zone_a_capped: false,
            dspark_reserved_mib: 0,
        };
    }

    let dspark_reserved_mib = if input.dspark_active {
        DEFAULT_R4_DSPARK_RESERVE_MIB
    } else {
        0
    };
    let total_reserve_mib = cfg
        .r4_zone_a_reserve_mib
        .saturating_add(dspark_reserved_mib);
    let (mut budget_mib, zone_a_capped) = match input.zone_a_avail_mib {
        Some(avail_mib) => {
            let headroom = avail_mib.saturating_sub(total_reserve_mib);
            (
                headroom.min(cfg.r4_dax_cap_mib),
                headroom <= cfg.r4_dax_cap_mib,
            )
        }
        None => (cfg.r4_max_mib.min(cfg.r4_dax_cap_mib), false),
    };
    if let Some(model_mib) = input.model_non_vram_r4_mib {
        if model_mib > 0 {
            budget_mib = budget_mib.min(model_mib);
        }
    }
    R4BudgetPlan {
        effective_dax: true,
        budget_mib,
        cold_window_epochs,
        cold_step_cap,
        zone_a_capped,
        dspark_reserved_mib,
    }
}

pub fn compute_post_dspark_r4_budget_plan(
    cfg: &Dsv41RuntimeConfig,
    current_r4_arena_mib: usize,
    dspark_already_allocated: bool,
    zone_a_avail_mib: Option<usize>,
    model_non_vram_r4_mib: Option<usize>,
) -> R4BudgetPlan {
    let adjusted_avail = zone_a_avail_mib.map(|avail| avail.saturating_add(current_r4_arena_mib));
    compute_r4_budget_plan(
        cfg,
        R4BudgetInput {
            detected_dax: true,
            dspark_active: !dspark_already_allocated,
            zone_a_avail_mib: adjusted_avail,
            model_non_vram_r4_mib,
        },
    )
}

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
    matches!(
        ty,
        GgmlType::IQ1_M
            | GgmlType::IQ2_XXS
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_S
            | GgmlType::IQ3_XXS
    )
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockIq1MR4 {
    pub qs: [[u8; 32]; 4],
    pub qh: [[u8; 16]; 4],
    pub sc4: [[u8; 8]; 4],
    pub d: [u16; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockIq1MR4Nolut {
    pub q2: [[u8; 64]; 4],
    pub pos_delta: [[u8; 4]; 4],
    pub sc4: [[u8; 8]; 4],
    pub d: [u16; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockIq2XxsR4 {
    pub gidx: [[u8; 32]; 4],
    pub signs: [[u8; 32]; 4],
    pub sc4: [[u8; 4]; 4],
    pub d: [u16; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockIq2XsR4 {
    pub idx_lo: [[u8; 32]; 4],
    pub idx_hi: [u32; 4],
    pub signs: [[u8; 32]; 4],
    pub sc: [[u8; 8]; 4],
    pub d: [u16; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockIq2SR4 {
    pub idx_lo: [[u8; 32]; 4],
    pub signs: [[u8; 32]; 4],
    pub qh: [[u8; 8]; 4],
    pub sc: [[u8; 8]; 4],
    pub d: [u16; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockIq3XxsR4 {
    pub gidx: [[u8; 64]; 4],
    pub signs: [[u8; 32]; 4],
    pub sc4: [[u8; 4]; 4],
    pub d: [u16; 4],
}

const _: () = assert!(core::mem::size_of::<BlockIq1MR4>() == 232);
const _: () = assert!(core::mem::size_of::<BlockIq1MR4Nolut>() == 312);
const _: () = assert!(core::mem::size_of::<BlockIq2XxsR4>() == 280);
const _: () = assert!(core::mem::size_of::<BlockIq2XsR4>() == 312);
const _: () = assert!(core::mem::size_of::<BlockIq2SR4>() == 328);
const _: () = assert!(core::mem::size_of::<BlockIq3XxsR4>() == 408);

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

impl Default for BlockIq2SR4 {
    fn default() -> Self {
        Self {
            idx_lo: [[0; 32]; 4],
            signs: [[0; 32]; 4],
            qh: [[0; 8]; 4],
            sc: [[0; 8]; 4],
            d: [0; 4],
        }
    }
}

impl Default for BlockIq3XxsR4 {
    fn default() -> Self {
        Self {
            gidx: [[0; 64]; 4],
            signs: [[0; 32]; 4],
            sc4: [[0; 4]; 4],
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
        GgmlType::IQ2_S => Some(core::mem::size_of::<BlockIq2SR4>()),
        GgmlType::IQ3_XXS => Some(core::mem::size_of::<BlockIq3XxsR4>()),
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

pub unsafe fn repack_iq2_s_r4_range(
    raw: &[u8],
    nrows: usize,
    nb: usize,
    dst: *mut BlockIq2SR4,
    rg_start: usize,
    rg_end: usize,
) {
    let row_bytes = nb * 82;
    debug_assert!(raw.len() >= nrows * row_bytes);
    let raw_ptr = raw.as_ptr();

    for rg in rg_start..rg_end {
        let r_base = rg * 4;
        let valid_k = nrows.saturating_sub(r_base).min(4);
        let group_dst = dst.add(rg * nb);
        for i in 0..nb {
            let mut b = BlockIq2SR4::default();
            for k in 0..valid_k {
                let p = raw_ptr.add((r_base + k) * row_bytes + i * 82);
                b.d[k] = (p as *const u16).read_unaligned();
                core::ptr::copy_nonoverlapping(p.add(2), b.idx_lo[k].as_mut_ptr(), 32);
                core::ptr::copy_nonoverlapping(p.add(34), b.signs[k].as_mut_ptr(), 32);
                core::ptr::copy_nonoverlapping(p.add(66), b.qh[k].as_mut_ptr(), 8);
                core::ptr::copy_nonoverlapping(p.add(74), b.sc[k].as_mut_ptr(), 8);
            }
            group_dst.add(i).write(b);
        }
    }
}

pub unsafe fn repack_iq3_xxs_r4_range(
    raw: &[u8],
    nrows: usize,
    nb: usize,
    dst: *mut BlockIq3XxsR4,
    rg_start: usize,
    rg_end: usize,
) {
    let row_bytes = nb * 98;
    debug_assert!(raw.len() >= nrows * row_bytes);
    let raw_ptr = raw.as_ptr();

    for rg in rg_start..rg_end {
        let r_base = rg * 4;
        let valid_k = nrows.saturating_sub(r_base).min(4);
        let group_dst = dst.add(rg * nb);
        for i in 0..nb {
            let mut b = BlockIq3XxsR4::default();
            for k in 0..valid_k {
                let p = raw_ptr.add((r_base + k) * row_bytes + i * 98);
                b.d[k] = (p as *const u16).read_unaligned();
                core::ptr::copy_nonoverlapping(p.add(2), b.gidx[k].as_mut_ptr(), 64);
                let mut s8 = [0u8; 8];
                for ib in 0..8 {
                    let aux = (p.add(66 + ib * 4) as *const u32).read_unaligned();
                    s8[ib] = (aux >> 28) as u8;
                    for l in 0..4 {
                        let s7 = ((aux >> (l * 7)) & 0x7f) as usize;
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
        GgmlType::IQ2_S => {
            repack_iq2_s_r4_range(
                raw,
                nrows,
                nb,
                dst_bytes as *mut BlockIq2SR4,
                rg_start,
                rg_end,
            );
        }
        GgmlType::IQ3_XXS => {
            repack_iq3_xxs_r4_range(
                raw,
                nrows,
                nb,
                dst_bytes as *mut BlockIq3XxsR4,
                rg_start,
                rg_end,
            );
        }
        _ => panic!("repack_matrix_r4_range_ext: unsupported type {ty:?}"),
    }
}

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
    pub const MAX_SLAB_BYTES_LARGE: usize = 256 * 1024 * 1024;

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
        pub numa_outcome: super::NumaBindOutcome,
    }

    unsafe impl Send for Slab {}

    impl Slab {
        pub fn new_bounded(
            min_bytes: usize,
            max_slab_budget: usize,
            arena_max_bytes: usize,
        ) -> Self {
            let max_slab = if arena_max_bytes >= super::LARGE_ARENA_SLAB_THRESHOLD {
                MAX_SLAB_BYTES_LARGE
            } else {
                MAX_SLAB_BYTES
            };
            let max_cap = align_up(max_slab_budget.min(max_slab).max(min_bytes), THP_SIZE);
            let target = (min_bytes.saturating_mul(8))
                .clamp(THP_SIZE, max_slab)
                .min(max_cap)
                .max(min_bytes);
            let cap = align_up(target, THP_SIZE);
            let raw_len = cap + THP_SIZE;
            // SAFETY: anonymous private mmap with kernel-chosen address and non-zero length.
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
            let numa_outcome = super::mbind_prefer_node0_outcome(base, cap);
            Self {
                raw_ptr,
                raw_len,
                base,
                cap,
                used: 0,
                numa_outcome,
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
        pub numa_outcome: super::NumaBindOutcome,
    }

    unsafe impl Send for Slab {}

    impl Slab {
        pub fn new_bounded(
            min_bytes: usize,
            max_slab_budget: usize,
            _arena_max_bytes: usize,
        ) -> Self {
            let max_cap = align_up(max_slab_budget.min(MAX_SLAB_BYTES).max(min_bytes), 64);
            let target = (min_bytes.saturating_mul(4))
                .clamp(MIN_SLAB_BYTES, MAX_SLAB_BYTES)
                .min(max_cap)
                .max(min_bytes);
            let cap = align_up(target, 64);
            let layout = std::alloc::Layout::from_size_align(cap, 64).unwrap();
            // SAFETY: layout has non-zero cap aligned to 64 bytes.
            let base = unsafe { std::alloc::alloc(layout) };
            assert!(!base.is_null(), "ThpArena alloc failed for {cap} bytes");
            Self {
                layout,
                base,
                cap,
                used: 0,
                numa_outcome: super::NumaBindOutcome::Unbound,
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

pub struct ThpArena {
    slabs: Mutex<Vec<os_slab::Slab>>,
    allocated_bytes: AtomicUsize,
    max_bytes: AtomicUsize,
    numa_bind_ok_slabs: AtomicUsize,
    numa_fallback_slabs: AtomicUsize,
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
            max_bytes: AtomicUsize::new(max_bytes),
            numa_bind_ok_slabs: AtomicUsize::new(0),
            numa_fallback_slabs: AtomicUsize::new(0),
        }
    }

    pub fn try_alloc_aligned64(&self, bytes: usize) -> Option<*mut u8> {
        let req = align_up(bytes.max(64), 64);
        let max_b = self.max_bytes.load(Ordering::Relaxed);
        if self.allocated_bytes.load(Ordering::Relaxed).saturating_add(req) > max_b {
            return None;
        }
        let mut slabs = self.slabs.lock().unwrap();
        let max_b = self.max_bytes.load(Ordering::Acquire);
        let used_total = self.allocated_bytes.load(Ordering::Relaxed);
        if used_total.saturating_add(req) > max_b {
            return None;
        }
        if let Some(last) = slabs.last_mut() {
            if last.used + req <= last.cap {
                let ptr = unsafe { last.base.add(last.used) };
                last.used += req;
                self.allocated_bytes.store(used_total + req, Ordering::Relaxed);
                return Some(ptr);
            }
            last.advise_hugepage();
        }
        let remaining = max_b - used_total;
        let mut slab = os_slab::Slab::new_bounded(req, remaining, max_b);
        match slab.numa_outcome {
            NumaBindOutcome::BindOk => {
                self.numa_bind_ok_slabs.fetch_add(1, Ordering::Relaxed);
            }
            NumaBindOutcome::PreferredFallback => {
                self.numa_fallback_slabs.fetch_add(1, Ordering::Relaxed);
            }
            NumaBindOutcome::Unbound => {}
        }
        let ptr = slab.base;
        slab.used = req;
        slabs.push(slab);
        self.allocated_bytes.store(used_total + req, Ordering::Relaxed);
        Some(ptr)
    }

    #[inline]
    pub fn numa_bind_stats(&self) -> (usize, usize) {
        (
            self.numa_bind_ok_slabs.load(Ordering::Relaxed),
            self.numa_fallback_slabs.load(Ordering::Relaxed),
        )
    }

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
        self.max_bytes.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn shrink_max_bytes(&self, new_max: usize) -> usize {
        self.max_bytes.fetch_min(new_max, Ordering::AcqRel)
    }

    pub fn slab_count(&self) -> usize {
        self.slabs.lock().unwrap().len()
    }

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

#[derive(Clone, Copy, Debug)]
pub struct RawLayerSlices<'a> {
    pub gate: &'a [u8],
    pub gate_ty: GgmlType,
    pub gate_mat_bytes: usize,
    pub up: &'a [u8],
    pub up_ty: GgmlType,
    pub up_mat_bytes: usize,
    pub down: &'a [u8],
    pub down_ty: GgmlType,
    pub down_mat_bytes: usize,
}

// SAFETY: RawLayerDesc points into read-only GGUF mmap or pinned immutable test buffers outliving repack calls.
unsafe impl Send for RawLayerDesc {}
// SAFETY: RawLayerDesc only exposes immutable raw weight pointers shared across read-only worker threads.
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
    last_use: AtomicU64,
    last_miss_epoch: AtomicU64,
    ptrs: UnsafeCell<R4ExpertPtrs>,
}

unsafe impl Send for R4ExpertSlot {}
unsafe impl Sync for R4ExpertSlot {}

impl R4ExpertSlot {
    fn new() -> Self {
        Self {
            state: AtomicU8::new(SLOT_EMPTY),
            hits: AtomicU32::new(0),
            last_use: AtomicU64::new(0),
            last_miss_epoch: AtomicU64::new(0),
            ptrs: UnsafeCell::new(R4ExpertPtrs::default()),
        }
    }
}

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

pub struct R4PrewarmBatch<'a> {
    cache: &'a R4ExpertCache,
    claimed: Vec<(usize, usize, R4ExpertPtrs, usize, usize)>,
    chunks: Vec<RepackChunk>,
    published: bool,
}

// SAFETY: R4PrewarmBatch holds immutable mmap pointers and disjoint ThpArena output chunks.
unsafe impl Send for R4PrewarmBatch<'_> {}
// SAFETY: R4PrewarmBatch chunks write to disjoint row-group ranges and can execute concurrently.
unsafe impl Sync for R4PrewarmBatch<'_> {}

impl R4PrewarmBatch<'_> {
    #[inline]
    pub fn total_items(&self) -> usize {
        self.chunks.len()
    }

    #[inline]
    pub fn claimed_len(&self) -> usize {
        self.claimed.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.claimed.is_empty()
    }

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
}

impl Drop for R4PrewarmBatch<'_> {
    fn drop(&mut self) {
        if !self.published && !self.claimed.is_empty() {
            let mut ev = self.cache.table.evict_mu.lock().unwrap();
            for &(il, eid, _, base_ptr, cap_bytes) in &self.claimed {
                let slot = self.cache.slot(il, eid);
                slot.state.store(SLOT_EMPTY, Ordering::Release);
                if base_ptr != 0 && cap_bytes > 0 {
                    ev.free_slots.push((base_ptr, cap_bytes));
                    self.cache.table.free_slot_count.fetch_add(1, Ordering::Relaxed);
                    self.cache.table.next_evict_epoch.store(0, Ordering::Relaxed);
                }
            }
            drop(ev);
            let _lk = self.cache.table.wait_mu.lock().unwrap();
            self.cache.table.wait_cv.notify_all();
        }
    }
}

pub const DEFAULT_R4_EVICT_MIN_AGE_EPOCHS: u64 = 40_000;
pub const DEFAULT_R4_EVICT_COOLDOWN_EPOCHS: u64 = 400;

#[derive(Clone, Copy)]
struct ResidentR4Entry {
    il: u16,
    eid: u16,
    base_ptr: usize,
    cap_bytes: usize,
}

#[derive(Default)]
struct R4EvictState {
    resident: Vec<ResidentR4Entry>,
    free_slots: Vec<(usize, usize)>,
}

struct R4SlotTable {
    n_layers: usize,
    n_expert: usize,
    slots: Vec<R4ExpertSlot>,
    wait_mu: Mutex<()>,
    wait_cv: Condvar,
    repacked_experts: AtomicUsize,
    layer_epoch: AtomicU64,
    next_evict_epoch: AtomicU64,
    evictions: AtomicUsize,
    free_slot_count: AtomicUsize,
    evict_mu: Mutex<R4EvictState>,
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
            layer_epoch: AtomicU64::new(0),
            next_evict_epoch: AtomicU64::new(0),
            evictions: AtomicUsize::new(0),
            free_slot_count: AtomicUsize::new(0),
            evict_mu: Mutex::new(R4EvictState::default()),
        }
    }

    #[inline]
    fn slot(&self, il: usize, eid: usize) -> &R4ExpertSlot {
        debug_assert!(il < self.n_layers && eid < self.n_expert);
        unsafe { self.slots.get_unchecked(il * self.n_expert + eid) }
    }
}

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
    base_ptr: usize,
    cap_bytes: usize,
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
            // SAFETY: slot is in SLOT_BUILDING and all chunks finished writing before publishing SLOT_READY.
            unsafe {
                *slot.ptrs.get() = self.ptrs;
            }
            slot.last_use
                .store(self.table.layer_epoch.load(Ordering::Relaxed), Ordering::Relaxed);
            slot.state.store(SLOT_READY, Ordering::Release);
            {
                let mut ev = self.table.evict_mu.lock().unwrap();
                ev.resident.push(ResidentR4Entry {
                    il: self.il as u16,
                    eid: self.eid as u16,
                    base_ptr: self.base_ptr,
                    cap_bytes: self.cap_bytes,
                });
            }
            self.table.repacked_experts.fetch_add(1, Ordering::Relaxed);
            // SAFETY: this thread completed the final chunk and uniquely owns raw_buf for recycling.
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
            if self.base_ptr != 0 && self.cap_bytes > 0 {
                let mut ev = self.table.evict_mu.lock().unwrap();
                ev.free_slots.push((self.base_ptr, self.cap_bytes));
                self.table.free_slot_count.fetch_add(1, Ordering::Relaxed);
                self.table.next_evict_epoch.store(0, Ordering::Relaxed);
            }
            self.in_flight.fetch_sub(1, Ordering::Release);
            let _lk = self.table.wait_mu.lock().unwrap();
            self.table.wait_cv.notify_all();
        }
    }
}

static IDLE_PENDING_CHUNKS: AtomicUsize = AtomicUsize::new(0);
static PROFILE_PREWARM_ACTIVE: AtomicUsize = AtomicUsize::new(0);
static IDLE_REPACK_PAUSED: AtomicUsize = AtomicUsize::new(0);

pub struct R4IdlePauseGuard;

impl R4IdlePauseGuard {
    #[inline]
    pub fn new() -> Self {
        IDLE_REPACK_PAUSED.fetch_add(1, Ordering::AcqRel);
        Self
    }
}

impl Default for R4IdlePauseGuard {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for R4IdlePauseGuard {
    #[inline]
    fn drop(&mut self) {
        IDLE_REPACK_PAUSED.fetch_sub(1, Ordering::Release);
    }
}

fn idle_queue() -> &'static Mutex<VecDeque<Arc<AsyncRepackJob>>> {
    static Q: OnceLock<Mutex<VecDeque<Arc<AsyncRepackJob>>>> = OnceLock::new();
    Q.get_or_init(|| Mutex::new(VecDeque::new()))
}

struct DirectPrewarmJob {
    il: usize,
    eid: usize,
    ptrs: R4ExpertPtrs,
    base_ptr: usize,
    cap_bytes: usize,
    chunks: Vec<RepackChunk>,
    next_chunk: AtomicUsize,
    remaining_chunks: AtomicUsize,
    table: Arc<R4SlotTable>,
    _arena: Arc<ThpArena>,
}

// SAFETY: DirectPrewarmJob holds immutable mmap pointers guarded by ProfilePrewarmState::cancel and active_workers.
unsafe impl Send for DirectPrewarmJob {}
// SAFETY: DirectPrewarmJob coordinates chunk execution with atomics and disjoint output ranges in ThpArena.
unsafe impl Sync for DirectPrewarmJob {}

impl DirectPrewarmJob {
    #[inline]
    unsafe fn run_chunk(&self, idx: usize) {
        let ch = self.chunks[idx];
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

    fn finish_if_last(&self) {
        if self.remaining_chunks.fetch_sub(1, Ordering::AcqRel) == 1 {
            let slot = self.table.slot(self.il, self.eid);
            // SAFETY: slot is in SLOT_BUILDING and this thread completed the final chunk before publishing SLOT_READY.
            unsafe {
                *slot.ptrs.get() = self.ptrs;
            }
            slot.state.store(SLOT_READY, Ordering::Release);
            {
                let mut ev = self.table.evict_mu.lock().unwrap();
                ev.resident.push(ResidentR4Entry {
                    il: self.il as u16,
                    eid: self.eid as u16,
                    base_ptr: self.base_ptr,
                    cap_bytes: self.cap_bytes,
                });
            }
            self.table.repacked_experts.fetch_add(1, Ordering::Relaxed);
            let _lk = self.table.wait_mu.lock().unwrap();
            self.table.wait_cv.notify_all();
        }
    }
}

impl Drop for DirectPrewarmJob {
    fn drop(&mut self) {
        if self.remaining_chunks.load(Ordering::Acquire) > 0 {
            let slot = self.table.slot(self.il, self.eid);
            if slot.state.load(Ordering::Acquire) == SLOT_BUILDING {
                slot.state.store(SLOT_EMPTY, Ordering::Release);
            }
            if self.base_ptr != 0 && self.cap_bytes > 0 {
                let mut ev = self.table.evict_mu.lock().unwrap();
                ev.free_slots.push((self.base_ptr, self.cap_bytes));
                self.table.free_slot_count.fetch_add(1, Ordering::Relaxed);
                self.table.next_evict_epoch.store(0, Ordering::Relaxed);
            }
            let _lk = self.table.wait_mu.lock().unwrap();
            self.table.wait_cv.notify_all();
        }
    }
}

struct ProfilePrewarmState {
    layers: Vec<RawLayerDesc>,
    pairs: Vec<(usize, usize)>,
    next_pair: AtomicUsize,
    max_arena_bytes: usize,
    n_embd: usize,
    n_ff_exp: usize,
    iq1m_nolut: bool,
    backing_is_dax: bool,
    table: Arc<R4SlotTable>,
    arena: Arc<ThpArena>,
    cancel: AtomicBool,
    active_workers: AtomicUsize,
    cur: Mutex<Option<Arc<DirectPrewarmJob>>>,
}

// SAFETY: ProfilePrewarmState is explicitly cancelled and drained via active_workers before backing mmaps drop.
unsafe impl Send for ProfilePrewarmState {}
// SAFETY: ProfilePrewarmState shares read-only layer descriptors and atomic/mutex-guarded state across workers.
unsafe impl Sync for ProfilePrewarmState {}

impl ProfilePrewarmState {
    fn clear_global_if_same(this: &Arc<Self>) {
        let mut slot = profile_prewarm_slot().lock().unwrap();
        if slot.as_ref().is_some_and(|s| Arc::ptr_eq(s, this)) {
            *slot = None;
            PROFILE_PREWARM_ACTIVE.store(0, Ordering::Release);
        }
    }

    fn alloc_expert(&self, lr: &RawLayerDesc) -> Option<(R4ExpertPtrs, usize, usize)> {
        let nb_x = self.n_embd / 256;
        let nb_ff = self.n_ff_exp / 256;
        let gate_bytes = r4_matrix_bytes_ext(lr.gate_ty, self.n_ff_exp, nb_x, self.iq1m_nolut)?;
        let up_bytes = r4_matrix_bytes_ext(lr.up_ty, self.n_ff_exp, nb_x, self.iq1m_nolut)?;
        let down_bytes = r4_matrix_bytes_ext(lr.down_ty, self.n_embd, nb_ff, self.iq1m_nolut)?;
        let gate_stride = align_up(gate_bytes, 64);
        let up_stride = align_up(up_bytes, 64);
        let total = gate_stride + up_stride + align_up(down_bytes, 64);
        if self.arena.allocated_bytes().saturating_add(total) > self.max_arena_bytes {
            return None;
        }
        let base = self.arena.try_alloc_aligned64(total)?;
        let gate_ptr = base as *const u8;
        // SAFETY: base holds total >= gate_stride + up_stride + down_bytes in ThpArena.
        let (up_ptr, down_ptr) = unsafe {
            (
                base.add(gate_stride) as *const u8,
                base.add(gate_stride + up_stride) as *const u8,
            )
        };
        Some((
            R4ExpertPtrs {
                gate_ptr,
                up_ptr,
                down_ptr,
                gate_bytes,
                up_bytes,
                down_bytes,
            },
            base as usize,
            total,
        ))
    }

    fn build_direct_job(
        &self,
        il: usize,
        eid: usize,
        lr: &RawLayerDesc,
        ptrs: R4ExpertPtrs,
        base_ptr: usize,
        cap_bytes: usize,
    ) -> DirectPrewarmJob {
        const BG_RG_CHUNK: usize = 2;
        let nb_x = self.n_embd / 256;
        let nb_ff = self.n_ff_exp / 256;
        let ng_ff = r4_n_groups(self.n_ff_exp);
        let ng_d = r4_n_groups(self.n_embd);
        let mut chunks = Vec::with_capacity((ng_ff * 2 + ng_d) / BG_RG_CHUNK + 4);
        // SAFETY: eid < n_expert and layer pointers span n_expert * mat_bytes in backing mmap.
        let (g_raw, u_raw, d_raw) = unsafe {
            (
                lr.gate_ptr.add(eid * lr.gate_mat_bytes),
                lr.up_ptr.add(eid * lr.up_mat_bytes),
                lr.down_ptr.add(eid * lr.down_mat_bytes),
            )
        };
        let mats = [
            (lr.gate_ty, g_raw, lr.gate_mat_bytes, self.n_ff_exp, nb_x, ptrs.gate_ptr, ng_ff),
            (lr.up_ty, u_raw, lr.up_mat_bytes, self.n_ff_exp, nb_x, ptrs.up_ptr, ng_ff),
            (lr.down_ty, d_raw, lr.down_mat_bytes, self.n_embd, nb_ff, ptrs.down_ptr, ng_d),
        ];
        for (ty, raw_p, raw_len, nrows, nb, dst_p, ng) in mats {
            let mut rg = 0usize;
            while rg < ng {
                let rg_end = (rg + BG_RG_CHUNK).min(ng);
                chunks.push(RepackChunk {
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
        let n_chunks = chunks.len();
        DirectPrewarmJob {
            il,
            eid,
            ptrs,
            base_ptr,
            cap_bytes,
            chunks,
            next_chunk: AtomicUsize::new(0),
            remaining_chunks: AtomicUsize::new(n_chunks),
            table: Arc::clone(&self.table),
            _arena: Arc::clone(&self.arena),
        }
    }

    fn prefetch_pair(&self, p_idx: usize) {
        if self.backing_is_dax {
            return;
        }
        if let Some(&(il, eid)) = self.pairs.get(p_idx) {
            if let Some(lr) = self.layers.get(il) {
                // SAFETY: eid < n_expert and layer pointers span n_expert * mat_bytes in backing mmap.
                unsafe {
                    madvise_willneed(lr.gate_ptr.add(eid * lr.gate_mat_bytes), lr.gate_mat_bytes);
                    madvise_willneed(lr.up_ptr.add(eid * lr.up_mat_bytes), lr.up_mat_bytes);
                    madvise_willneed(lr.down_ptr.add(eid * lr.down_mat_bytes), lr.down_mat_bytes);
                }
            }
        }
    }
}

fn profile_prewarm_slot() -> &'static Mutex<Option<Arc<ProfilePrewarmState>>> {
    static SLOT: OnceLock<Mutex<Option<Arc<ProfilePrewarmState>>>> = OnceLock::new();
    SLOT.get_or_init(|| Mutex::new(None))
}

pub struct R4BgPrewarmHandle {
    state: Arc<ProfilePrewarmState>,
}

impl R4BgPrewarmHandle {
    pub fn stop(&self) {
        self.state.cancel.store(true, Ordering::SeqCst);
        ProfilePrewarmState::clear_global_if_same(&self.state);
        while self.state.active_workers.load(Ordering::Acquire) > 0 {
            core::hint::spin_loop();
        }
        let _ = self.state.cur.lock().unwrap().take();
    }
}

impl Drop for R4BgPrewarmHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

struct ActiveWorkerGuard<'a>(&'a AtomicUsize);

impl Drop for ActiveWorkerGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

fn run_one_profile_prewarm_chunk() -> bool {
    if PROFILE_PREWARM_ACTIVE.load(Ordering::Acquire) == 0 {
        return false;
    }
    let Some(state) = ({
        let slot = profile_prewarm_slot().lock().unwrap();
        slot.as_ref().map(Arc::clone)
    }) else {
        PROFILE_PREWARM_ACTIVE.store(0, Ordering::Release);
        return false;
    };

    state.active_workers.fetch_add(1, Ordering::AcqRel);
    let _guard = ActiveWorkerGuard(&state.active_workers);
    if state.cancel.load(Ordering::Acquire) {
        return false;
    }

    let claimed = {
        let mut cur_lk = state.cur.lock().unwrap();
        loop {
            if state.cancel.load(Ordering::Acquire) {
                break None;
            }
            if let Some(ref job) = *cur_lk {
                let idx = job.next_chunk.fetch_add(1, Ordering::Relaxed);
                if idx < job.chunks.len() {
                    let j = Arc::clone(job);
                    if idx + 1 >= job.chunks.len() {
                        *cur_lk = None;
                    }
                    break Some((j, idx));
                }
                *cur_lk = None;
            }
            let p_idx = state.next_pair.fetch_add(1, Ordering::Relaxed);
            if p_idx >= state.pairs.len() {
                drop(cur_lk);
                state.arena.finalize_hugepages();
                ProfilePrewarmState::clear_global_if_same(&state);
                return false;
            }
            let (il, eid) = state.pairs[p_idx];
            if il >= state.layers.len() || eid >= state.table.n_expert {
                continue;
            }
            let lr = state.layers[il];
            let slot = state.table.slot(il, eid);
            if slot.state.load(Ordering::Acquire) != SLOT_EMPTY {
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
                .is_err()
            {
                continue;
            }
            let Some((ptrs, base_ptr, cap_bytes)) = state.alloc_expert(&lr) else {
                slot.state.store(SLOT_EMPTY, Ordering::Release);
                {
                    let _lk = state.table.wait_mu.lock().unwrap();
                    state.table.wait_cv.notify_all();
                }
                drop(cur_lk);
                state.arena.finalize_hugepages();
                ProfilePrewarmState::clear_global_if_same(&state);
                return false;
            };
            state.prefetch_pair(p_idx + 4);
            let job = Arc::new(state.build_direct_job(il, eid, &lr, ptrs, base_ptr, cap_bytes));
            *cur_lk = Some(job);
        }
    };

    let Some((job, idx)) = claimed else {
        return false;
    };
    if state.cancel.load(Ordering::Acquire) {
        return false;
    }
    // SAFETY: ActiveWorkerGuard keeps state live until run_chunk completes before backing mmap drops.
    unsafe { job.run_chunk(idx) };
    job.finish_if_last();
    true
}

#[inline]
pub fn has_idle_repack_work() -> bool {
    if IDLE_REPACK_PAUSED.load(Ordering::Relaxed) > 0 {
        return false;
    }
    IDLE_PENDING_CHUNKS.load(Ordering::Relaxed) > 0
        || PROFILE_PREWARM_ACTIVE.load(Ordering::Relaxed) > 0
}

pub fn run_one_idle_repack_chunk() -> bool {
    if IDLE_REPACK_PAUSED.load(Ordering::Relaxed) > 0 {
        return false;
    }
    if IDLE_PENDING_CHUNKS.load(Ordering::Relaxed) > 0 {
        let claimed = {
            let mut q = idle_queue().lock().unwrap();
            loop {
                let Some(front) = q.front() else {
                    break None;
                };
                let idx = front.next_chunk.fetch_add(1, Ordering::Relaxed);
                if idx < front.chunks.len() {
                    let job = Arc::clone(front);
                    if idx + 1 >= front.chunks.len() {
                        q.pop_front();
                    }
                    break Some((job, idx));
                } else {
                    q.pop_front();
                }
            }
        };
        if let Some((job, idx)) = claimed {
            IDLE_PENDING_CHUNKS.fetch_sub(1, Ordering::Relaxed);
            // SAFETY: AsyncRepackJob owns raw_buf and disjoint ThpArena slices for all chunks.
            unsafe { job.run_chunk(idx) };
            job.finish_if_last();
            return true;
        }
    }
    run_one_profile_prewarm_chunk()
}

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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct R4CacheSnapshot {
    pub hits: usize,
    pub cold_raw: usize,
    pub budget_raw: usize,
    pub cold_bypasses: usize,
    pub raw_repack_reads: usize,
    pub evictions: usize,
    pub repacked_experts: usize,
    pub arena_bytes: usize,
    pub budget_bytes: usize,
    pub numa_bind_ok_slabs: usize,
    pub numa_fallback_slabs: usize,
    pub backing_is_dax: bool,
    pub cold_window_epochs: u64,
    pub cold_step_cap: u32,
}

pub struct R4ExpertCache {
    n_embd: usize,
    n_ff_exp: usize,
    min_hits: u32,
    max_repack_nt: usize,
    async_repack: bool,
    iq1m_nolut: bool,
    evict_min_age_epochs: u64,
    evict_cooldown_epochs: u64,
    cold_hit_window_epochs: u64,
    cold_step_hit_cap: u32,
    backing_is_dax: bool,
    table: Arc<R4SlotTable>,
    arena: Arc<ThpArena>,
    staging_pool: Arc<Mutex<Vec<Vec<u8>>>>,
    async_in_flight: Arc<AtomicUsize>,
    r4_hits: AtomicUsize,
    raw_fallbacks_cold: AtomicUsize,
    raw_fallbacks_budget: AtomicUsize,
    raw_fallbacks_cold_bypass: AtomicUsize,
    raw_repack_reads: AtomicUsize,
}

unsafe impl Send for R4ExpertCache {}
unsafe impl Sync for R4ExpertCache {}

impl Drop for R4ExpertCache {
    fn drop(&mut self) {
        if r4_stats_enabled() {
            let hits = self.r4_hits.load(Ordering::Relaxed);
            let cold = self.raw_fallbacks_cold.load(Ordering::Relaxed);
            let bud = self.raw_fallbacks_budget.load(Ordering::Relaxed);
            let bypass = self.raw_fallbacks_cold_bypass.load(Ordering::Relaxed);
            let tot = hits + cold + bud;
            let pct = if tot > 0 { (hits as f64) * 100.0 / (tot as f64) } else { 0.0 };
            let used_mib = (self.arena.allocated_bytes() as f64) / (1024.0 * 1024.0);
            let cap_mib = (self.arena.max_bytes() as f64) / (1024.0 * 1024.0);
            let evicts = self.table.evictions.load(Ordering::Relaxed);
            let (numa_ok, numa_fb) = self.arena.numa_bind_stats();
            eprintln!(
                "[r4] repacked={} arena={used_mib:.1}/{cap_mib:.0} MiB (dax={} min_hits={} max_nt={} async={} iq1m_nolut={} cold_win={} step_cap={} numa0={} bind_ok={numa_ok} bind_fb={numa_fb}) | hits={hits} ({pct:.1}%) cold_raw={cold} cold_bypass={bypass} budget_raw={bud} evicts={evicts}",
                self.repacked_experts(),
                self.backing_is_dax as u8,
                self.min_hits,
                self.max_repack_nt,
                self.async_repack as u8,
                self.iq1m_nolut as u8,
                self.cold_hit_window_epochs,
                self.cold_step_hit_cap,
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
            evict_min_age_epochs: DEFAULT_R4_EVICT_MIN_AGE_EPOCHS,
            evict_cooldown_epochs: DEFAULT_R4_EVICT_COOLDOWN_EPOCHS,
            cold_hit_window_epochs: 0,
            cold_step_hit_cap: 0,
            backing_is_dax: false,
            table: Arc::new(R4SlotTable::new(n_layers, n_expert)),
            arena: Arc::new(ThpArena::with_max_bytes(max_bytes)),
            staging_pool: Arc::new(Mutex::new(Vec::with_capacity(MAX_ASYNC_IN_FLIGHT))),
            async_in_flight: Arc::new(AtomicUsize::new(0)),
            r4_hits: AtomicUsize::new(0),
            raw_fallbacks_cold: AtomicUsize::new(0),
            raw_fallbacks_budget: AtomicUsize::new(0),
            raw_fallbacks_cold_bypass: AtomicUsize::new(0),
            raw_repack_reads: AtomicUsize::new(0),
        }
    }

    pub fn with_evict_policy(mut self, min_age_epochs: u64, cooldown_epochs: u64) -> Self {
        self.evict_min_age_epochs = min_age_epochs.max(1);
        self.evict_cooldown_epochs = cooldown_epochs;
        self
    }

    pub fn set_evict_policy(&mut self, min_age_epochs: u64, cooldown_epochs: u64) {
        self.evict_min_age_epochs = min_age_epochs.max(1);
        self.evict_cooldown_epochs = cooldown_epochs;
    }

    pub fn with_cold_tail_policy(mut self, window_epochs: u64, step_hit_cap: u32) -> Self {
        self.cold_hit_window_epochs = window_epochs;
        self.cold_step_hit_cap = step_hit_cap;
        self
    }

    pub fn set_cold_tail_policy(&mut self, window_epochs: u64, step_hit_cap: u32) {
        self.cold_hit_window_epochs = window_epochs;
        self.cold_step_hit_cap = step_hit_cap;
    }

    #[inline]
    pub fn cold_hit_window_epochs(&self) -> u64 {
        self.cold_hit_window_epochs
    }

    #[inline]
    pub fn cold_step_hit_cap(&self) -> u32 {
        self.cold_step_hit_cap
    }

    #[inline]
    pub fn backing_is_dax(&self) -> bool {
        self.backing_is_dax
    }

    #[inline]
    pub fn set_backing_is_dax(&mut self, is_dax: bool) {
        self.backing_is_dax = is_dax;
    }

    #[inline]
    pub fn shrink_budget_bytes(&self, new_max_bytes: usize) -> bool {
        let prev = self.arena.shrink_max_bytes(new_max_bytes);
        new_max_bytes < prev
    }

    #[inline]
    pub fn has_free_slots(&self) -> bool {
        self.table.free_slot_count.load(Ordering::Relaxed) > 0
    }

    pub fn recycle_slot_if_ready(&self, il: usize, eid: usize) -> bool {
        if il >= self.table.n_layers || eid >= self.table.n_expert {
            return false;
        }
        let slot = self.slot(il, eid);
        if slot.state.load(Ordering::Acquire) != SLOT_READY {
            return false;
        }
        let mut ev = self.table.evict_mu.lock().unwrap();
        let Some(idx) = ev
            .resident
            .iter()
            .position(|e| e.il as usize == il && e.eid as usize == eid)
        else {
            return false;
        };
        if slot
            .state
            .compare_exchange(
                SLOT_READY,
                SLOT_EMPTY,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            return false;
        }
        let entry = ev.resident.swap_remove(idx);
        slot.hits.store(0, Ordering::Relaxed);
        slot.last_miss_epoch.store(0, Ordering::Relaxed);
        self.table.repacked_experts.fetch_sub(1, Ordering::Relaxed);
        if entry.base_ptr != 0 && entry.cap_bytes > 0 {
            ev.free_slots.push((entry.base_ptr, entry.cap_bytes));
            self.table.free_slot_count.fetch_add(1, Ordering::Relaxed);
            self.table.next_evict_epoch.store(0, Ordering::Relaxed);
        }
        true
    }

    #[inline]
    pub fn evict_min_age_epochs(&self) -> u64 {
        self.evict_min_age_epochs
    }

    #[inline]
    pub fn evict_cooldown_epochs(&self) -> u64 {
        self.evict_cooldown_epochs
    }

    #[inline]
    pub fn evict_min_hits(&self) -> u32 {
        self.min_hits.saturating_mul(2).max(4)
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

    #[inline]
    pub fn advance_epoch(&self) {
        self.table.layer_epoch.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn evictions(&self) -> usize {
        self.table.evictions.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn get_ready(&self, il: usize, eid: usize) -> Option<R4ExpertPtrs> {
        let slot = self.slot(il, eid);
        if slot.state.load(Ordering::Acquire) == SLOT_READY {
            slot.last_use
                .store(self.table.layer_epoch.load(Ordering::Relaxed), Ordering::Relaxed);
            // SAFETY: SLOT_READY guarantees slot.ptrs was initialized before Release store.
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
    pub fn record_cold_bypass(&self, count: usize) {
        if count > 0 {
            self.raw_fallbacks_cold_bypass
                .fetch_add(count, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn record_raw_repack_reads(&self, count: usize) {
        if count > 0 {
            self.raw_repack_reads.fetch_add(count, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn cold_bypasses(&self) -> usize {
        self.raw_fallbacks_cold_bypass.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn snapshot(&self) -> R4CacheSnapshot {
        let (numa_bind_ok_slabs, numa_fallback_slabs) = self.arena.numa_bind_stats();
        R4CacheSnapshot {
            hits: self.r4_hits.load(Ordering::Relaxed),
            cold_raw: self.raw_fallbacks_cold.load(Ordering::Relaxed),
            budget_raw: self.raw_fallbacks_budget.load(Ordering::Relaxed),
            cold_bypasses: self.raw_fallbacks_cold_bypass.load(Ordering::Relaxed),
            raw_repack_reads: self.raw_repack_reads.load(Ordering::Relaxed),
            evictions: self.table.evictions.load(Ordering::Relaxed),
            repacked_experts: self.table.repacked_experts.load(Ordering::Relaxed),
            arena_bytes: self.arena.allocated_bytes(),
            budget_bytes: self.arena.max_bytes(),
            numa_bind_ok_slabs,
            numa_fallback_slabs,
            backing_is_dax: self.backing_is_dax,
            cold_window_epochs: self.cold_hit_window_epochs,
            cold_step_cap: self.cold_step_hit_cap,
        }
    }

    #[inline]
    fn touch_miss_hits(&self, slot: &R4ExpertSlot, m_tok: usize, cap_target: u32) -> u32 {
        let raw_delta = m_tok.clamp(1, u32::MAX as usize) as u32;
        let delta = if self.cold_step_hit_cap > 0 {
            raw_delta.min(self.cold_step_hit_cap)
        } else {
            raw_delta
        };
        if self.cold_hit_window_epochs > 0 {
            let cur_ep = self.table.layer_epoch.load(Ordering::Relaxed);
            let prev_stamped = slot
                .last_miss_epoch
                .swap(cur_ep.saturating_add(1), Ordering::Relaxed);
            if prev_stamped != 0
                && cur_ep.saturating_sub(prev_stamped - 1) > self.cold_hit_window_epochs
            {
                slot.hits.store(delta, Ordering::Relaxed);
                return delta;
            }
        }
        let prev = slot.hits.load(Ordering::Relaxed);
        if prev < cap_target {
            slot.hits
                .fetch_add(delta, Ordering::Relaxed)
                .saturating_add(delta)
        } else {
            prev
        }
    }

    #[inline]
    pub fn n_expert(&self) -> usize {
        self.table.n_expert
    }

    #[inline]
    fn can_recycle_async_slot(&self) -> bool {
        let cur_ep = self.table.layer_epoch.load(Ordering::Relaxed);
        cur_ep >= self.evict_min_age_epochs
            && cur_ep >= self.table.next_evict_epoch.load(Ordering::Relaxed)
            && self.table.repacked_experts.load(Ordering::Relaxed) > 0
    }

    fn try_acquire_async_slot(&self, il: usize, lr: &RawLayerDesc) -> Option<(R4ExpertPtrs, usize, usize)> {
        let nb_x = self.n_embd / 256;
        let nb_ff = self.n_ff_exp / 256;
        let gate_bytes = r4_matrix_bytes_ext(lr.gate_ty, self.n_ff_exp, nb_x, self.iq1m_nolut)?;
        let up_bytes = r4_matrix_bytes_ext(lr.up_ty, self.n_ff_exp, nb_x, self.iq1m_nolut)?;
        let down_bytes = r4_matrix_bytes_ext(lr.down_ty, self.n_embd, nb_ff, self.iq1m_nolut)?;

        let gate_stride = align_up(gate_bytes, 64);
        let up_stride = align_up(up_bytes, 64);
        let total = gate_stride + up_stride + align_up(down_bytes, 64);
        let max_cap = total.saturating_add(total / 4);

        let acquired: Option<(usize, usize)> = {
            let mut ev = self.table.evict_mu.lock().unwrap();
            if let Some(pos) = ev
                .free_slots
                .iter()
                .position(|&(_, cap)| cap >= total && cap <= max_cap)
            {
                self.table.free_slot_count.fetch_sub(1, Ordering::Relaxed);
                Some(ev.free_slots.swap_remove(pos))
            } else if self.arena.allocated_bytes().saturating_add(total) <= self.arena.max_bytes() {
                drop(ev);
                self.arena
                    .try_alloc_aligned64(total)
                    .map(|p| (p as usize, total))
            } else {
                let cur_ep = self.table.layer_epoch.load(Ordering::Relaxed);
                if cur_ep < self.evict_min_age_epochs
                    || cur_ep < self.table.next_evict_epoch.load(Ordering::Relaxed)
                {
                    None
                } else {
                    let mut best: Option<(usize, u64)> = None;
                    let mut min_lu_all = u64::MAX;
                    for (idx, entry) in ev.resident.iter().enumerate() {
                        let vslot = self.slot(entry.il as usize, entry.eid as usize);
                        if vslot.state.load(Ordering::Acquire) != SLOT_READY {
                            continue;
                        }
                        let lu = vslot.last_use.load(Ordering::Relaxed);
                        if lu < min_lu_all {
                            min_lu_all = lu;
                        }
                        if entry.il as usize == il
                            || entry.cap_bytes < total
                            || entry.cap_bytes > max_cap
                        {
                            continue;
                        }
                        if cur_ep.saturating_sub(lu) < self.evict_min_age_epochs {
                            continue;
                        }
                        if best.map_or(true, |(_, min_lu)| lu < min_lu) {
                            best = Some((idx, lu));
                        }
                    }
                    if let Some((bidx, _)) = best {
                        let entry = ev.resident[bidx];
                        let vslot = self.slot(entry.il as usize, entry.eid as usize);
                        if vslot
                            .state
                            .compare_exchange(
                                SLOT_READY,
                                SLOT_EMPTY,
                                Ordering::AcqRel,
                                Ordering::Acquire,
                            )
                            .is_ok()
                        {
                            vslot.hits.store(0, Ordering::Relaxed);
                            vslot.last_miss_epoch.store(0, Ordering::Relaxed);
                            self.table.repacked_experts.fetch_sub(1, Ordering::Relaxed);
                            self.table.evictions.fetch_add(1, Ordering::Relaxed);
                            self.table.next_evict_epoch.store(
                                cur_ep.saturating_add(self.evict_cooldown_epochs),
                                Ordering::Relaxed,
                            );
                            ev.resident.swap_remove(bidx);
                            Some((entry.base_ptr, entry.cap_bytes))
                        } else {
                            None
                        }
                    } else {
                        if min_lu_all < u64::MAX
                            && cur_ep.saturating_sub(min_lu_all) < self.evict_min_age_epochs
                        {
                            let next_ok = min_lu_all
                                .saturating_add(self.evict_min_age_epochs)
                                .max(cur_ep.saturating_add(1));
                            self.table.next_evict_epoch.store(next_ok, Ordering::Relaxed);
                        }
                        None
                    }
                }
            }
        };

        let (base_ptr, cap_bytes) = acquired?;
        let base = base_ptr as *mut u8;
        let gate_ptr = base as *const u8;
        // SAFETY: base holds cap_bytes >= total >= gate_stride + up_stride + down_bytes in ThpArena.
        let (up_ptr, down_ptr) = unsafe {
            (
                base.add(gate_stride) as *const u8,
                base.add(gate_stride + up_stride) as *const u8,
            )
        };
        Some((
            R4ExpertPtrs {
                gate_ptr,
                up_ptr,
                down_ptr,
                gate_bytes,
                up_bytes,
                down_bytes,
            },
            base_ptr,
            cap_bytes,
        ))
    }

    #[inline]
    pub fn record_hit_and_check_async_eligible(
        &self,
        il: usize,
        eid: usize,
        m_tok: usize,
        need_bytes: usize,
    ) -> bool {
        let slot = self.slot(il, eid);
        let evict_req = self.evict_min_hits();
        let hits_now = self.touch_miss_hits(slot, m_tok, evict_req);
        if hits_now < self.min_hits {
            return false;
        }
        if slot.state.load(Ordering::Acquire) != SLOT_EMPTY {
            return false;
        }
        if self.async_in_flight.load(Ordering::Relaxed) >= MAX_ASYNC_IN_FLIGHT {
            return false;
        }
        if self.arena.allocated_bytes().saturating_add(need_bytes) <= self.arena.max_bytes()
            || self.has_free_slots()
        {
            true
        } else {
            hits_now >= evict_req && self.can_recycle_async_slot()
        }
    }

    pub fn prepare_async_stage(&self, il: usize, eid: usize, lr: RawLayerDesc) -> Option<AsyncStagePlan> {
        let need_bytes = self.expert_r4_bytes(&lr)?;
        if self.arena.allocated_bytes().saturating_add(need_bytes) > self.arena.max_bytes()
            && !self.has_free_slots()
            && !self.can_recycle_async_slot()
        {
            return None;
        }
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

        let Some((ptrs, base_ptr, cap_bytes)) = self.try_acquire_async_slot(il, &lr) else {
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

        const ASYNC_RG_CHUNK: usize = 4;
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
            base_ptr,
            cap_bytes,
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
            // SAFETY: eid < n_expert and layer pointers span n_expert * mat_bytes in backing mmap.
            gate_src: unsafe { lr.gate_ptr.add(eid * lr.gate_mat_bytes) as usize },
            gate_len: lr.gate_mat_bytes,
            // SAFETY: eid < n_expert and layer pointers span n_expert * mat_bytes in backing mmap.
            up_src: unsafe { lr.up_ptr.add(eid * lr.up_mat_bytes) as usize },
            up_len: lr.up_mat_bytes,
            // SAFETY: eid < n_expert and layer pointers span n_expert * mat_bytes in backing mmap.
            down_src: unsafe { lr.down_ptr.add(eid * lr.down_mat_bytes) as usize },
            down_len: lr.down_mat_bytes,
            copy_chunk_bytes,
            n_copy_items,
        })
    }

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

    fn try_alloc_expert_with_cap(&self, lr: &RawLayerDesc) -> Option<(R4ExpertPtrs, usize, usize)> {
        let nb_x = self.n_embd / 256;
        let nb_ff = self.n_ff_exp / 256;
        let gate_bytes = r4_matrix_bytes_ext(lr.gate_ty, self.n_ff_exp, nb_x, self.iq1m_nolut)?;
        let up_bytes = r4_matrix_bytes_ext(lr.up_ty, self.n_ff_exp, nb_x, self.iq1m_nolut)?;
        let down_bytes = r4_matrix_bytes_ext(lr.down_ty, self.n_embd, nb_ff, self.iq1m_nolut)?;

        let gate_stride = align_up(gate_bytes, 64);
        let up_stride = align_up(up_bytes, 64);
        let total = gate_stride + up_stride + align_up(down_bytes, 64);
        let base = self.arena.try_alloc_aligned64(total)?;
        let gate_ptr = base as *const u8;
        // SAFETY: base holds total >= gate_stride + up_stride + down_bytes in ThpArena.
        let (up_ptr, down_ptr) = unsafe {
            (
                base.add(gate_stride) as *const u8,
                base.add(gate_stride + up_stride) as *const u8,
            )
        };
        Some((
            R4ExpertPtrs {
                gate_ptr,
                up_ptr,
                down_ptr,
                gate_bytes,
                up_bytes,
                down_bytes,
            },
            base as usize,
            total,
        ))
    }

    fn try_alloc_expert(&self, lr: &RawLayerDesc) -> Option<R4ExpertPtrs> {
        self.try_alloc_expert_with_cap(lr).map(|(p, _, _)| p)
    }

    fn push_expert_chunks(&self, eid: usize, lr: &RawLayerDesc, ptrs: &R4ExpertPtrs, out: &mut Vec<RepackChunk>) {
        const RG_CHUNK: usize = 16;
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

    pub unsafe fn get_or_repack(&self, il: usize, eid: usize, lr: RawLayerDesc) -> R4ExpertPtrs {
        self.try_get_or_repack(il, eid, lr)
            .expect("expert ready after publish (check R4 budget)")
    }

    pub fn claim_batch(&self, il: usize, eids: &[usize], lr: RawLayerDesc) -> R4RepackBatch<'_> {
        let reqs: Vec<(usize, usize)> = eids.iter().map(|&eid| (eid, 1usize)).collect();
        self.claim_batch_inner(il, &reqs, lr, false)
    }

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
                let hits_now = self.touch_miss_hits(slot, m_tok, self.min_hits);
                if hits_now < self.min_hits {
                    continue;
                }
            }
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
        self.raw_repack_reads.fetch_add(n, Ordering::Relaxed);
        batch.published = true;
        let _lk = self.table.wait_mu.lock().unwrap();
        self.table.wait_cv.notify_all();
    }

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

    fn validate_layer_slices(&self, s: &RawLayerSlices<'_>) -> Result<RawLayerDesc, String> {
        let nb_x = self.n_embd / 256;
        let nb_ff = self.n_ff_exp / 256;
        if self.n_embd % 256 != 0 || self.n_ff_exp % 256 != 0 || nb_x == 0 || nb_ff == 0 {
            return Err(format!(
                "invalid R4 dims n_embd={} n_ff_exp={}",
                self.n_embd, self.n_ff_exp
            ));
        }
        let gate_rb = s.gate_ty.nbytes(self.n_embd).map_err(|e| e.to_string())?;
        let up_rb = s.up_ty.nbytes(self.n_embd).map_err(|e| e.to_string())?;
        let down_rb = s.down_ty.nbytes(self.n_ff_exp).map_err(|e| e.to_string())?;
        let min_gate_mat = self.n_ff_exp.checked_mul(gate_rb).ok_or("gate_mat overflow")?;
        let min_up_mat = self.n_ff_exp.checked_mul(up_rb).ok_or("up_mat overflow")?;
        let min_down_mat = self.n_embd.checked_mul(down_rb).ok_or("down_mat overflow")?;
        if s.gate_mat_bytes < min_gate_mat
            || s.up_mat_bytes < min_up_mat
            || s.down_mat_bytes < min_down_mat
        {
            return Err("RawLayerSlices mat_bytes smaller than matrix dimensions".to_string());
        }
        let n_exp = self.table.n_expert;
        let need_gate = n_exp.checked_mul(s.gate_mat_bytes).ok_or("gate slice overflow")?;
        let need_up = n_exp.checked_mul(s.up_mat_bytes).ok_or("up slice overflow")?;
        let need_down = n_exp.checked_mul(s.down_mat_bytes).ok_or("down slice overflow")?;
        if s.gate.len() < need_gate || s.up.len() < need_up || s.down.len() < need_down {
            return Err(format!(
                "RawLayerSlices buffer too small: gate={}/{} up={}/{} down={}/{}",
                s.gate.len(),
                need_gate,
                s.up.len(),
                need_up,
                s.down.len(),
                need_down
            ));
        }
        Ok(RawLayerDesc {
            gate_ptr: s.gate.as_ptr(),
            gate_ty: s.gate_ty,
            gate_mat_bytes: s.gate_mat_bytes,
            up_ptr: s.up.as_ptr(),
            up_ty: s.up_ty,
            up_mat_bytes: s.up_mat_bytes,
            down_ptr: s.down.as_ptr(),
            down_ty: s.down_ty,
            down_mat_bytes: s.down_mat_bytes,
        })
    }

    pub fn get_or_repack_checked(
        &self,
        il: usize,
        eid: usize,
        s: &RawLayerSlices<'_>,
    ) -> Result<(usize, usize, usize), String> {
        if il >= self.table.n_layers || eid >= self.table.n_expert {
            return Err(format!(
                "get_or_repack_checked index out of range: il={il}/{} eid={eid}/{}",
                self.table.n_layers, self.table.n_expert
            ));
        }
        let desc = self.validate_layer_slices(s)?;
        // SAFETY: validate_layer_slices verified slice lengths and desc stays valid for this synchronous call.
        let p = unsafe { self.try_get_or_repack(il, eid, desc) }
            .ok_or_else(|| "R4 arena budget exhausted or unsupported quant type".to_string())?;
        Ok((p.gate_ptr as usize, p.up_ptr as usize, p.down_ptr as usize))
    }

    pub fn try_get_or_repack_checked(
        &self,
        il: usize,
        eid: usize,
        s: &RawLayerSlices<'_>,
    ) -> Result<bool, String> {
        if il >= self.table.n_layers || eid >= self.table.n_expert {
            return Err(format!(
                "try_get_or_repack_checked index out of range: il={il}/{} eid={eid}/{}",
                self.table.n_layers, self.table.n_expert
            ));
        }
        let desc = self.validate_layer_slices(s)?;
        // SAFETY: validate_layer_slices verified slice lengths and desc stays valid for this synchronous call.
        Ok(unsafe { self.try_get_or_repack(il, eid, desc) }.is_some())
    }

    pub fn repack_all_eager_checked(&self, layers: &[RawLayerSlices<'_>]) -> Result<(), String> {
        if layers.len() > self.table.n_layers {
            return Err(format!(
                "repack_all_eager_checked layers len {} > {}",
                layers.len(),
                self.table.n_layers
            ));
        }
        let mut descs = Vec::with_capacity(layers.len());
        for s in layers {
            descs.push(self.validate_layer_slices(s)?);
        }
        // SAFETY: All layer slice bounds were validated and slices outlive repack_all_eager's scoped threads.
        unsafe { self.repack_all_eager(&descs) };
        Ok(())
    }

    pub fn finalize_hugepages(&self) {
        self.arena.finalize_hugepages();
    }

    pub fn claim_prewarm_pairs(
        &self,
        pairs: &[(usize, usize)],
        layers: &[RawLayerDesc],
        max_arena_bytes: usize,
    ) -> R4PrewarmBatch<'_> {
        let cap_bytes = max_arena_bytes.min(self.arena.max_bytes());
        let mut claimed = Vec::new();
        let mut chunks = Vec::new();
        for &(il, eid) in pairs {
            if il >= self.table.n_layers || il >= layers.len() || eid >= self.table.n_expert {
                continue;
            }
            let lr = layers[il];
            let Some(need_bytes) = self.expert_r4_bytes(&lr) else {
                continue;
            };
            if self.arena.allocated_bytes().saturating_add(need_bytes) > cap_bytes {
                break;
            }
            let slot = self.slot(il, eid);
            if slot.state.load(Ordering::Acquire) != SLOT_EMPTY {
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
                .is_err()
            {
                continue;
            }
            if let Some((ptrs, base_ptr, cap_bytes)) = self.try_alloc_expert_with_cap(&lr) {
                self.push_expert_chunks(eid, &lr, &ptrs, &mut chunks);
                claimed.push((il, eid, ptrs, base_ptr, cap_bytes));
            } else {
                slot.state.store(SLOT_EMPTY, Ordering::Release);
                let _lk = self.table.wait_mu.lock().unwrap();
                self.table.wait_cv.notify_all();
                break;
            }
        }
        R4PrewarmBatch {
            cache: self,
            claimed,
            chunks,
            published: false,
        }
    }

    pub fn publish_prewarm_batch(&self, mut batch: R4PrewarmBatch<'_>) {
        if batch.claimed.is_empty() {
            batch.published = true;
            return;
        }
        let n = batch.claimed.len();
        {
            let mut ev = self.table.evict_mu.lock().unwrap();
            for &(il, eid, ptrs, base_ptr, cap_bytes) in &batch.claimed {
                let slot = self.slot(il, eid);
                // SAFETY: slot is owned in SLOT_BUILDING and all chunks finished before publishing SLOT_READY.
                unsafe {
                    *slot.ptrs.get() = ptrs;
                }
                slot.state.store(SLOT_READY, Ordering::Release);
                ev.resident.push(ResidentR4Entry {
                    il: il as u16,
                    eid: eid as u16,
                    base_ptr,
                    cap_bytes,
                });
            }
        }
        self.table.repacked_experts.fetch_add(n, Ordering::Relaxed);
        self.raw_repack_reads.fetch_add(n, Ordering::Relaxed);
        batch.published = true;
        let _lk = self.table.wait_mu.lock().unwrap();
        self.table.wait_cv.notify_all();
    }

    pub unsafe fn start_bg_prewarm(
        &self,
        layers: Vec<RawLayerDesc>,
        pairs: Vec<(usize, usize)>,
        max_arena_bytes: usize,
    ) -> Option<R4BgPrewarmHandle> {
        self.start_bg_prewarm_ext(layers, pairs, max_arena_bytes, self.backing_is_dax)
    }

    pub unsafe fn start_bg_prewarm_ext(
        &self,
        layers: Vec<RawLayerDesc>,
        pairs: Vec<(usize, usize)>,
        max_arena_bytes: usize,
        backing_is_dax: bool,
    ) -> Option<R4BgPrewarmHandle> {
        let cap_bytes = max_arena_bytes.min(self.arena.max_bytes());
        if pairs.is_empty() || self.arena.allocated_bytes() >= cap_bytes {
            return None;
        }
        let state = Arc::new(ProfilePrewarmState {
            layers,
            pairs,
            next_pair: AtomicUsize::new(0),
            max_arena_bytes: cap_bytes,
            n_embd: self.n_embd,
            n_ff_exp: self.n_ff_exp,
            iq1m_nolut: self.iq1m_nolut,
            backing_is_dax,
            table: Arc::clone(&self.table),
            arena: Arc::clone(&self.arena),
            cancel: AtomicBool::new(false),
            active_workers: AtomicUsize::new(0),
            cur: Mutex::new(None),
        });
        for p in 0..4 {
            state.prefetch_pair(p);
        }
        {
            let mut slot = profile_prewarm_slot().lock().unwrap();
            *slot = Some(Arc::clone(&state));
            PROFILE_PREWARM_ACTIVE.store(1, Ordering::Release);
        }
        Some(R4BgPrewarmHandle { state })
    }

    pub fn expert_r4_bytes_checked(&self, s: &RawLayerSlices<'_>) -> Option<usize> {
        let desc = self.validate_layer_slices(s).ok()?;
        self.expert_r4_bytes(&desc)
    }

    pub fn prewarm_pairs_checked(
        &self,
        pairs: &[(usize, usize)],
        layers: &[RawLayerSlices<'_>],
        max_arena_bytes: usize,
    ) -> Result<usize, String> {
        if layers.len() > self.table.n_layers {
            return Err(format!(
                "prewarm_pairs_checked layers len {} > {}",
                layers.len(),
                self.table.n_layers
            ));
        }
        let mut descs = Vec::with_capacity(layers.len());
        for s in layers {
            descs.push(self.validate_layer_slices(s)?);
        }
        let batch = self.claim_prewarm_pairs(pairs, &descs, max_arena_bytes);
        let claimed = batch.claimed_len();
        for idx in 0..batch.total_items() {
            // SAFETY: validate_layer_slices verified slice bounds and batch chunks write disjoint ThpArena slices.
            unsafe { batch.run_item(idx) };
        }
        self.publish_prewarm_batch(batch);
        Ok(claimed)
    }
}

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

pub unsafe fn matmul_iq2_s_r4_scalar(
    mat: *const BlockIq2SR4,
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
                    let mut acc = 0i32;
                    for ib in 0..8 {
                        let qh_b = b.qh[k][ib] as usize;
                        for l in 0..4 {
                            let gg = ib * 4 + l;
                            let idx = (b.idx_lo[k][gg] as usize) | ((qh_b << (8 - 2 * l)) & 0x300);
                            let gv = IQ2S_GRID[idx].to_le_bytes();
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

pub unsafe fn matmul_iq3_xxs_r4_scalar(
    mat: *const BlockIq3XxsR4,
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
                wd[k] = f16_to_f32(b.d[k]) * 0.25f32;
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
                            let g1 = IQ3XXS_GRID[b.gidx[k][gg * 2] as usize].to_le_bytes();
                            let g2 = IQ3XXS_GRID[b.gidx[k][gg * 2 + 1] as usize].to_le_bytes();
                            let sm = b.signs[k][gg];
                            for j in 0..4 {
                                let w1 = g1[j] as i32;
                                let q1 = yb.qs[gg * 8 + j] as i32;
                                sumi += if ((sm >> j) & 1) != 0 { -w1 * q1 } else { w1 * q1 };
                                let w2 = g2[j] as i32;
                                let q2 = yb.qs[gg * 8 + j + 4] as i32;
                                sumi += if ((sm >> (j + 4)) & 1) != 0 { -w2 * q2 } else { w2 * q2 };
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
