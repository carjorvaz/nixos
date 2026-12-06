use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use ti_format::StrataFile;

use crate::q8_act::{
    quantize_dyn_act_row_scalar, quantize_q8_1_g64, residual_blocks_q8_1, store_block_scalar,
    ActPtrs, ActRow, ActSb, BlockQ8_1G64, DynActRow, ACT_SB_HI_STRIDE, HY4_D, HY4_NB,
};
use crate::sk_formats::{
    dot_sk_q8_1_row_scalar, dot_sk_r4_f64_oracle, dot_sk_r4_q8_1_row_scalar, fp16_to_fp32,
    repack_sk_matrix_row_to_r4_inplace, ExpertArenaLayout, SkCode,
};

pub const HY4_E: usize = 512;
pub const HY4_TOPK: usize = 16;
pub const HY4_RB: usize = 64;
pub const HY4_NUNIT: usize = HY4_D / HY4_RB;
pub const SWIGLU_LIMIT: f32 = 10.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuMoeIsa {
    Avx512BwVnniNoVbmi,
    ScalarPortable,
}

#[inline]
pub fn has_cascadelake_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512vnni")
            && std::is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
pub fn active_cpu_moe_isa() -> CpuMoeIsa {
    if has_cascadelake_vnni() {
        CpuMoeIsa::Avx512BwVnniNoVbmi
    } else {
        CpuMoeIsa::ScalarPortable
    }
}

#[inline]
pub fn store_act_block(a: &mut ActRow, b: usize, blk: &BlockQ8_1G64, blk2: Option<&BlockQ8_1G64>) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_cascadelake_vnni() {
            unsafe {
                if let Some(b2) = blk2 {
                    crate::avx512_sk::store_block_hi_avx512(a, b, blk, b2);
                } else {
                    crate::avx512_sk::store_block_avx512(a, b, blk);
                }
            }
            return;
        }
    }
    store_block_scalar(a, b, blk, blk2);
}

pub fn quantize_act_row(x: &[f32], hi: bool, out: &mut ActRow) {
    assert_eq!(x.len(), HY4_D);
    let mut q1 = [BlockQ8_1G64::default(); HY4_NB];
    quantize_q8_1_g64(x, &mut q1);
    if hi {
        let mut q2 = [BlockQ8_1G64::default(); HY4_NB];
        residual_blocks_q8_1(x, &q1, &mut q2);
        for b in 0..HY4_NB {
            store_act_block(out, b, &q1[b], Some(&q2[b]));
        }
    } else {
        for b in 0..HY4_NB {
            store_act_block(out, b, &q1[b], None);
        }
    }
}

fn unpack_act_row_blocks(a: &ActRow, hi: bool, q1: &mut [BlockQ8_1G64; HY4_NB], q2: &mut [BlockQ8_1G64; HY4_NB]) {
    for b in 0..HY4_NB {
        let sb = b >> 2;
        let l = b & 3;
        let src = &a.sb[sb];
        let mut s1 = 0i32;
        let mut s2 = 0i32;
        for k in 0..16 {
            for j in 0..4 {
                let v1 = src.xj[j][l * 16 + k];
                q1[b].qs[4 * k + j] = v1;
                s1 += v1 as i32;
                if hi {
                    let v2 = src.xjb[j][l * 16 + k];
                    q2[b].qs[4 * k + j] = v2;
                    s2 += v2 as i32;
                }
            }
        }
        q1[b].d = src.xd[l * 4];
        q1[b].s = q1[b].d * (s1 as f32);
        if hi {
            q2[b].d = src.xdb[l * 4];
            q2[b].s = q2[b].d * (s2 as f32);
        }
    }
}

pub fn parse_arena_layout_env() -> ExpertArenaLayout {
    match std::env::var("TI_HY4_ARENA_LAYOUT") {
        Ok(v) => ExpertArenaLayout::parse_env_value(&v).unwrap_or(ExpertArenaLayout::InterleavedR4),
        Err(_) => ExpertArenaLayout::InterleavedR4,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn rows_gemm_dispatch_layout(
    code: SkCode,
    layout: ExpertArenaLayout,
    w: &[u8],
    nrows: usize,
    xs: &[*const ActRow],
    out: &mut [f32],
    hi: bool,
    pf_rows: usize,
) {
    let eff_layout = code.effective_layout(layout);
    assert!(w.len() >= nrows * 6 * code.superblock_bytes());
    assert!(out.len() >= xs.len() * nrows);
    assert!(xs.iter().all(|p| !p.is_null()));
    #[cfg(target_arch = "x86_64")]
    {
        if has_cascadelake_vnni() {
            // SAFETY: has_cascadelake_vnni verified and input/output slice lengths checked above.
            unsafe {
                if eff_layout == ExpertArenaLayout::InterleavedR4 {
                    crate::avx512_sk::rows_gemm_r4_avx512(code, w, nrows, xs, out, hi, pf_rows);
                } else {
                    crate::avx512_sk::rows_gemm_avx512(code, w, nrows, xs, out, hi, pf_rows);
                }
            }
            return;
        }
    }
    let _ = pf_rows;
    let rbytes = 6 * code.superblock_bytes();
    let mut q1 = [BlockQ8_1G64::default(); HY4_NB];
    let mut q2 = [BlockQ8_1G64::default(); HY4_NB];
    for (ti, &xp) in xs.iter().enumerate() {
        // SAFETY: caller guarantees every non-null ActRow pointer in xs is valid for this call.
        let act = unsafe { &*xp };
        unpack_act_row_blocks(act, hi, &mut q1, &mut q2);
        for r in 0..nrows {
            out[ti * nrows + r] = if eff_layout == ExpertArenaLayout::InterleavedR4 {
                dot_sk_r4_q8_1_row_scalar(w, code, 6, r, &q1, if hi { Some(&q2) } else { None })
            } else {
                let row = &w[r * rbytes..(r + 1) * rbytes];
                dot_sk_q8_1_row_scalar(row, code, &q1, if hi { Some(&q2) } else { None })
            };
        }
    }
}

pub fn rows_gemm_dispatch(
    code: SkCode,
    w: &[u8],
    nrows: usize,
    xs: &[*const ActRow],
    out: &mut [f32],
    hi: bool,
    pf_rows: usize,
) {
    rows_gemm_dispatch_layout(
        code,
        ExpertArenaLayout::RowMajor,
        w,
        nrows,
        xs,
        out,
        hi,
        pf_rows,
    );
}

pub fn quantize_dyn_act_row(x: &[f32], hi: bool, out: &mut DynActRow) {
    quantize_dyn_act_row_scalar(x, hi, out);
}

fn unpack_dyn_act_blocks(
    a: &DynActRow,
    hi: bool,
    q1: &mut Vec<BlockQ8_1G64>,
    q2: &mut Vec<BlockQ8_1G64>,
) {
    let nb = a.n_sb * 4;
    q1.resize(nb, BlockQ8_1G64::default());
    if hi {
        q2.resize(nb, BlockQ8_1G64::default());
    }
    for b in 0..nb {
        let sb = b >> 2;
        let l = b & 3;
        let mut s1 = 0i32;
        let mut s2 = 0i32;
        for k in 0..16 {
            for j in 0..4 {
                let v1 = a.xj[sb].0[j][l * 16 + k];
                q1[b].qs[4 * k + j] = v1;
                s1 += v1 as i32;
                if hi {
                    let v2 = a.xjb[sb].0[j][l * 16 + k];
                    q2[b].qs[4 * k + j] = v2;
                    s2 += v2 as i32;
                }
            }
        }
        q1[b].d = a.xd[sb].0[l * 4];
        q1[b].s = q1[b].d * (s1 as f32);
        if hi {
            q2[b].d = a.xdb[sb].0[l * 4];
            q2[b].s = q2[b].d * (s2 as f32);
        }
    }
}

pub fn rows_gemm_dyn_dispatch(
    code: SkCode,
    n_sb: usize,
    w_rows: &[u8],
    nrows: usize,
    out_stride: usize,
    xs: &[DynActRow],
    out_from_r0: &mut [f32],
    hi: bool,
    pf_rows: usize,
) {
    if xs.is_empty() || nrows == 0 {
        return;
    }
    assert!(n_sb > 0);
    assert!(out_stride >= nrows);
    assert!(w_rows.len() >= nrows * n_sb * code.superblock_bytes());
    assert!(xs.iter().all(|a| a.n_sb == n_sb));
    assert!(out_from_r0.len() >= (xs.len() - 1) * out_stride + nrows);
    #[cfg(target_arch = "x86_64")]
    {
        if has_cascadelake_vnni() {
            let mut packed = vec![ActSb::default(); xs.len() * n_sb];
            for (ti, a) in xs.iter().enumerate() {
                a.pack_aos(hi, &mut packed[ti * n_sb..(ti + 1) * n_sb]);
            }
            let ptrs: Vec<ActPtrs> = (0..xs.len())
                .map(|ti| ActPtrs {
                    base: packed[ti * n_sb..].as_ptr() as *const u8,
                    sb_stride: ACT_SB_HI_STRIDE,
                })
                .collect();
            // SAFETY: has_cascadelake_vnni verified and packed lives for the full duration of the AVX-512 call.
            unsafe {
                crate::avx512_sk::rows_gemm_ptrs_avx512(
                    code,
                    n_sb,
                    w_rows,
                    nrows,
                    out_stride,
                    &ptrs,
                    out_from_r0,
                    hi,
                    pf_rows,
                );
            }
            return;
        }
    }
    let _ = pf_rows;
    let rbytes = n_sb * code.superblock_bytes();
    let mut q1 = Vec::new();
    let mut q2 = Vec::new();
    for (ti, act) in xs.iter().enumerate() {
        unpack_dyn_act_blocks(act, hi, &mut q1, &mut q2);
        for r in 0..nrows {
            let row = &w_rows[r * rbytes..(r + 1) * rbytes];
            out_from_r0[ti * out_stride + r] =
                dot_sk_q8_1_row_scalar(row, code, &q1, if hi { Some(&q2) } else { None });
        }
    }
}

const PROT_READ_WRITE: i32 = 0x1 | 0x2;
const MAP_PRIVATE_ANON: i32 = {
    #[cfg(target_os = "linux")]
    {
        0x02 | 0x20
    }
    #[cfg(target_os = "macos")]
    {
        0x0002 | 0x1000
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        0x02 | 0x20
    }
};
const MAP_FAILED: *mut c_void = !0usize as *mut c_void;
#[cfg(target_os = "linux")]
const PROT_NONE: i32 = 0x0;
#[cfg(target_os = "linux")]
const MREMAP_MAYMOVE: i32 = 1;
#[cfg(target_os = "linux")]
const MREMAP_FIXED: i32 = 2;

extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
    #[cfg(target_os = "linux")]
    fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
    #[cfg(target_os = "linux")]
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    #[cfg(target_os = "linux")]
    fn syscall(num: isize, ...) -> isize;
    #[cfg(target_os = "linux")]
    fn mremap(
        old_address: *mut c_void,
        old_size: usize,
        new_size: usize,
        flags: i32,
        ...
    ) -> *mut c_void;
}

#[derive(Clone, Copy, Debug)]
pub struct ExpertMeta {
    pub arena_off: usize,
    pub body_bytes: usize,
    pub dn_off: usize,
    pub gu_code: SkCode,
    pub dn_code: SkCode,
    pub resident: bool,
    pub slab_idx: u16,
}

struct ArenaSlab {
    base_ptr: *mut c_void,
    map_size: usize,
    data_ptr: *mut u8,
    len: usize,
    owned_mmap: bool,
}

unsafe impl Send for ArenaSlab {}
unsafe impl Sync for ArenaSlab {}

impl Drop for ArenaSlab {
    fn drop(&mut self) {
        if self.owned_mmap && !self.base_ptr.is_null() && self.map_size > 0 {
            unsafe {
                munmap(self.base_ptr, self.map_size);
            }
        }
    }
}

impl ArenaSlab {
    fn alloc_huge(bytes: usize) -> Result<Self, String> {
        let hp = 2usize << 20;
        let len = bytes.max(4096);
        let map_size = len + hp + 4096;
        let p = unsafe { mmap(core::ptr::null_mut(), map_size, PROT_READ_WRITE, MAP_PRIVATE_ANON, -1, 0) };
        if p == MAP_FAILED {
            return Err(format!("mmap failed for expert slab ({} MiB)", len >> 20));
        }
        let aligned = ((p as usize + hp - 1) & !(hp - 1)) as *mut u8;
        #[cfg(target_os = "linux")]
        unsafe {
            const MADV_HUGEPAGE: i32 = 14;
            let _ = madvise(aligned as *mut c_void, len, MADV_HUGEPAGE);
        }
        Ok(Self {
            base_ptr: p,
            map_size,
            data_ptr: aligned,
            len,
            owned_mmap: true,
        })
    }
}

#[cfg(target_os = "linux")]
fn linux_mem_available_bytes() -> Option<usize> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: usize = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn bench_2m_pages_gbps(pages: &[usize], cpus: &[usize]) -> f64 {
    if pages.is_empty() {
        return 0.0;
    }
    let n_thr = cpus.len().clamp(1, 12);
    let total_bytes = pages.len() * (2usize << 20);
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
                    pin_current_thread_linux(cpu);
                    bar_r.wait();
                    let t0 = Instant::now();
                    let mut acc = 0u64;
                    let n_u64 = (2usize << 20) / 8;
                    let per_thr = (n_u64 / n_thr) & !7usize;
                    let start_idx = tid * per_thr;
                    let end_idx = if tid + 1 == n_thr { n_u64 & !7usize } else { start_idx + per_thr };
                    let count = end_idx.saturating_sub(start_idx);
                    for &pg in pages {
                        if count == 0 {
                            continue;
                        }
                        let ptr = unsafe { (pg as *const u64).add(start_idx) };
                        let mut k = 0usize;
                        let (mut s0, mut s1, mut s2, mut s3) = (0u64, 0u64, 0u64, 0u64);
                        while k + 8 <= count {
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

#[cfg(target_os = "linux")]
fn linux_node0_avail_bytes() -> Option<(usize, usize)> {
    let s = std::fs::read_to_string("/sys/devices/system/node/node0/meminfo").ok()?;
    let mut mem_total = 0usize;
    let mut mem_free = 0usize;
    let mut active_file = 0usize;
    let mut inactive_file = 0usize;
    let mut file_pages = 0usize;
    let mut sreclaim = 0usize;
    let mut has_split_file = false;
    for line in s.lines() {
        let parse_kb = |rest: &str| -> Option<usize> {
            rest.split_whitespace().next()?.parse::<usize>().ok().map(|v| v * 1024)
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

#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
fn alloc_zone_a_numa0_arena(need_bytes: usize) -> Option<ArenaSlab> {
    const HP: usize = 2usize << 20;
    const MADV_HUGEPAGE: i32 = 14;
    const MPOL_PREFERRED: i32 = 1;
    const MPOL_BIND: i32 = 2;
    #[cfg(target_arch = "x86_64")]
    const SYS_MBIND: isize = 237;
    #[cfg(target_arch = "aarch64")]
    const SYS_MBIND: isize = 235;

    if need_bytes < (64usize << 20) || !Path::new("/sys/devices/system/node/node1").exists() {
        return None;
    }
    if let Ok(v) = std::env::var("TI_CPU_NUMA_NODE0") {
        let low = v.trim().to_ascii_lowercase();
        if low == "0" || low == "off" || low == "false" {
            return None;
        }
    }

    let need_2m = ((need_bytes + HP - 1) & !(HP - 1)).max(HP);
    let (node0_total, node0_avail) = linux_node0_avail_bytes().unwrap_or((0, 0));
    let want_bind = node0_avail >= need_2m.saturating_add(6usize << 30);
    let mut mode = if want_bind { MPOL_BIND } else { MPOL_PREFERRED };

    let map_size = need_2m + HP;
    // SAFETY: anonymous private mmap with valid length and protection flags.
    let p = unsafe { mmap(core::ptr::null_mut(), map_size, PROT_READ_WRITE, MAP_PRIVATE_ANON, -1, 0) };
    if p == MAP_FAILED {
        return None;
    }
    let aligned = ((p as usize + HP - 1) & !(HP - 1)) as *mut u8;
    let nodemask: usize = 1usize;
    // SAFETY: aligned..aligned+need_2m is a valid 2 MiB-aligned anonymous mapping.
    let mut rc = unsafe {
        syscall(
            SYS_MBIND,
            aligned as *mut c_void,
            need_2m,
            mode,
            &nodemask as *const usize,
            64usize,
            0u32,
        )
    };
    if rc != 0 && mode == MPOL_BIND {
        mode = MPOL_PREFERRED;
        // SAFETY: retry mbind with MPOL_PREFERRED on the same valid mapping.
        rc = unsafe {
            syscall(
                SYS_MBIND,
                aligned as *mut c_void,
                need_2m,
                mode,
                &nodemask as *const usize,
                64usize,
                0u32,
            )
        };
    }
    if rc != 0 {
        // SAFETY: p and map_size came directly from mmap above.
        unsafe {
            munmap(p, map_size);
        }
        return None;
    }
    // SAFETY: aligned..aligned+need_2m is valid and MADV_HUGEPAGE is advisory.
    unsafe {
        let _ = madvise(aligned as *mut c_void, need_2m, MADV_HUGEPAGE);
    }

    let t_fault = Instant::now();
    let n_pg = need_2m / HP;
    let cpus = detect_physical_cores();
    let n_thr = cpus.len().clamp(1, 4).min(n_pg.max(1));
    let base_addr = aligned as usize;
    thread::scope(|s| {
        let per = n_pg.div_ceil(n_thr);
        for tid in 0..n_thr {
            let start_pg = tid * per;
            let end_pg = (start_pg + per).min(n_pg);
            if start_pg >= end_pg {
                continue;
            }
            let pin_cpu = cpus.get(tid).copied();
            s.spawn(move || {
                if let Some(c) = pin_cpu {
                    pin_current_thread_linux(c);
                }
                for pg in start_pg..end_pg {
                    // SAFETY: pg < n_pg implies base_addr + pg * HP < aligned + need_2m.
                    unsafe {
                        core::ptr::write_volatile((base_addr + pg * HP) as *mut u8, 0u8);
                    }
                }
            });
        }
    });
    let fault_ms = t_fault.elapsed().as_secs_f64() * 1000.0;
    let mode_str = if mode == MPOL_BIND {
        "MPOL_BIND"
    } else {
        "MPOL_PREFERRED"
    };
    eprintln!(
        "[ti-cpu] zone-a node0 {mode_str} THP arena: {:.2} GiB (node0_total={:.1} GiB, node0_avail={:.1} GiB, fault={:.1} ms)",
        need_2m as f64 / (1024.0 * 1024.0 * 1024.0),
        node0_total as f64 / (1024.0 * 1024.0 * 1024.0),
        node0_avail as f64 / (1024.0 * 1024.0 * 1024.0),
        fault_ms
    );

    Some(ArenaSlab {
        base_ptr: p,
        map_size,
        data_ptr: aligned,
        len: need_2m,
        owned_mmap: true,
    })
}

#[cfg(target_os = "linux")]
fn alloc_fast_mremap_arena(need_bytes: usize) -> Result<ArenaSlab, String> {
    use std::collections::BTreeMap;
    use std::os::unix::fs::FileExt;

    const HP: usize = 2usize << 20;
    let need_2m = ((need_bytes + HP - 1) & !(HP - 1)).max(HP);
    if need_2m < (8usize << 30) {
        return ArenaSlab::alloc_huge(need_bytes);
    }

    let avail_2m = linux_mem_available_bytes()
        .map(|b| b.saturating_sub(12usize << 30) & !(HP - 1))
        .unwrap_or(128usize << 30);
    let cap_probe = avail_2m.min(128usize << 30).min(need_2m + (34usize << 30));
    if cap_probe <= need_2m + (4usize << 30) {
        return ArenaSlab::alloc_huge(need_bytes);
    }

    let Ok(pm) = File::open("/proc/self/pagemap") else {
        return ArenaSlab::alloc_huge(need_bytes);
    };

    let probe_slab = ArenaSlab::alloc_huge(cap_probe)?;
    let sp = probe_slab.data_ptr;
    let mut off = 0usize;
    while off < cap_probe {
        unsafe {
            core::ptr::write_volatile(sp.add(off), 1u8);
        }
        off += HP;
    }

    let n_pg = cap_probe / HP;
    let mut band_of_pg = vec![usize::MAX; n_pg];
    let mut band_samples: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut buf = [0u8; 8];
    let mut nonzero_pfns = 0usize;
    for i in 0..n_pg {
        let va = unsafe { sp.add(i * HP) } as usize;
        let pm_off = ((va / 4096) as u64) * 8;
        if pm.read_exact_at(&mut buf, pm_off).is_ok() {
            let entry = u64::from_le_bytes(buf);
            let present = (entry & (1u64 << 63)) != 0;
            let pfn = entry & ((1u64 << 55) - 1);
            if present && pfn != 0 {
                nonzero_pfns += 1;
                let pa = pfn * 4096;
                let band = (pa >> 34) as usize;
                band_of_pg[i] = band;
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
        return ArenaSlab::alloc_huge(need_bytes);
    }

    let cpus = detect_physical_cores();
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

    let dst_base = unsafe {
        mmap(
            core::ptr::null_mut(),
            need_2m + HP,
            PROT_NONE,
            MAP_PRIVATE_ANON,
            -1,
            0,
        )
    };
    if dst_base == MAP_FAILED {
        drop(probe_slab);
        return Err(format!("PROT_NONE mmap failed ({} MiB)", need_2m >> 20));
    }
    let dp = ((dst_base as usize + HP - 1) & !(HP - 1)) as *mut u8;
    let dst_slab = ArenaSlab {
        base_ptr: dst_base,
        map_size: need_2m + HP,
        data_ptr: dp,
        len: need_2m,
        owned_mmap: true,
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
            let old_va = unsafe { sp.add(i * HP) } as *mut c_void;
            let new_va = unsafe { dp.add(moved) } as *mut c_void;
            let r = unsafe { mremap(old_va, len, len, MREMAP_MAYMOVE | MREMAP_FIXED, new_va) };
            if r == MAP_FAILED {
                drop(dst_slab);
                drop(probe_slab);
                return Err(format!("mremap failed at moved={moved} len={len}"));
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

    eprintln!(
        "[ti-cpu] mremap fast-page arena: {:.2} GiB ({:.1}% fast >= {:.1} GB/s) in {} runs ({:.1} ms)",
        moved as f64 / (1024.0 * 1024.0 * 1024.0),
        100.0 * (fast_moved as f64) / (moved.max(1) as f64),
        thresh,
        n_runs,
        mr_ms
    );

    Ok(dst_slab)
}

pub fn repack_expert_body_row_to_r4_inplace(meta: &ExpertMeta, body: &mut [u8]) {
    let g_bytes = 2 * HY4_D * 6 * meta.gu_code.superblock_bytes();
    let d_bytes = HY4_D * 6 * meta.dn_code.superblock_bytes();
    assert!(3072 + g_bytes <= meta.dn_off && meta.dn_off + d_bytes <= body.len());
    if meta.gu_code.supports_r4() {
        repack_sk_matrix_row_to_r4_inplace(
            meta.gu_code,
            2 * HY4_D,
            6,
            &mut body[3072..3072 + g_bytes],
        );
    }
    if meta.dn_code.supports_r4() {
        repack_sk_matrix_row_to_r4_inplace(
            meta.dn_code,
            HY4_D,
            6,
            &mut body[meta.dn_off..meta.dn_off + d_bytes],
        );
    }
}

pub struct Hy4ExpertArena {
    slabs: Vec<ArenaSlab>,
    arena_bytes: usize,
    n_layers: usize,
    experts: Vec<ExpertMeta>,
    layout: ExpertArenaLayout,
    _mmap_file: Option<ti_format::MmapFile>,
}

unsafe impl Send for Hy4ExpertArena {}
unsafe impl Sync for Hy4ExpertArena {}

impl Hy4ExpertArena {

    pub fn from_synthetic(
        n_layers: usize,
        gu_code: SkCode,
        dn_code: SkCode,
        fill_seed: u64,
    ) -> Result<Self, String> {
        Self::from_synthetic_limit(n_layers, HY4_E, gu_code, dn_code, fill_seed)
    }

    pub fn from_synthetic_limit(
        n_layers: usize,
        populate_experts: usize,
        gu_code: SkCode,
        dn_code: SkCode,
        fill_seed: u64,
    ) -> Result<Self, String> {
        let gsb = gu_code.superblock_bytes();
        let dsb = dn_code.superblock_bytes();
        let dn_off = 3072 + 18432 * gsb;
        let body_bytes = dn_off + 9216 * dsb;
        let stride = (body_bytes + 4095) & !4095;
        let pop = populate_experts.min(HY4_E);
        let total = n_layers * pop.max(1) * stride;
        let slab = ArenaSlab::alloc_huge(total)?;
        let arena_ptr = slab.data_ptr;

        let mut experts = Vec::with_capacity(n_layers * HY4_E);
        let slice = unsafe { core::slice::from_raw_parts_mut(arena_ptr, total) };
        let mut prng = fill_seed;
        for layer in 0..n_layers {
            for eid in 0..HY4_E {
                if eid < pop {
                    let slot = layer * pop + eid;
                    let off = slot * stride;
                    let body = &mut slice[off..off + body_bytes];
                    for d in 0..HY4_D {
                        body[d * 2..d * 2 + 2].copy_from_slice(&0x3C00u16.to_le_bytes());
                    }
                    for (proj_off, rows, code, sb) in [
                        (3072usize, 2 * HY4_D, gu_code, gsb),
                        (dn_off, HY4_D, dn_code, dsb),
                    ] {
                        let rbytes = 6 * sb;
                        for r in 0..rows {
                            let row = &mut body[proj_off + r * rbytes..proj_off + (r + 1) * rbytes];
                            for s in 0..6 {
                                let blk = &mut row[s * sb..(s + 1) * sb];
                                blk[0..2].copy_from_slice(&0x3000u16.to_le_bytes());
                                blk[2..6].copy_from_slice(&[200, 210, 220, 230]);
                                for b in &mut blk[6..] {
                                    prng = prng.wrapping_mul(6364136223846793005).wrapping_add(1);
                                    *b = if code == SkCode::S1_5 {
                                        ((prng >> 32) as u8) % 243
                                    } else {
                                        (prng >> 32) as u8
                                    };
                                }
                            }
                        }
                    }
                    experts.push(ExpertMeta {
                        arena_off: off,
                        body_bytes,
                        dn_off,
                        gu_code,
                        dn_code,
                        resident: true,
                        slab_idx: 0,
                    });
                } else {
                    experts.push(ExpertMeta {
                        arena_off: 0,
                        body_bytes: 0,
                        dn_off,
                        gu_code,
                        dn_code,
                        resident: false,
                        slab_idx: 0,
                    });
                }
            }
        }

        Ok(Self {
            slabs: vec![slab],
            arena_bytes: total,
            n_layers,
            experts,
            layout: ExpertArenaLayout::RowMajor,
            _mmap_file: None,
        })
    }

    pub fn from_synthetic_limit_with_layout(
        n_layers: usize,
        populate_experts: usize,
        gu_code: SkCode,
        dn_code: SkCode,
        fill_seed: u64,
        layout: ExpertArenaLayout,
    ) -> Result<Self, String> {
        let mut arena =
            Self::from_synthetic_limit(n_layers, populate_experts, gu_code, dn_code, fill_seed)?;
        if layout == ExpertArenaLayout::InterleavedR4 {
            arena.repack_to_r4_inplace()?;
        }
        Ok(arena)
    }

    pub fn mmap_strata(path: &Path, max_layers: Option<usize>) -> Result<Self, String> {
        let sf = StrataFile::open(path)?;
        let dir = sf.experts();
        let s4_off = sf.header().sections[4].file_offset;
        let file_len = sf.file_len();
        if dir.is_empty() || dir.len() % HY4_E != 0 {
            return Err(format!(
                "expert directory len {} is not a non-zero multiple of {HY4_E}",
                dir.len()
            ));
        }
        let total_layers = dir.len() / HY4_E;
        let n_layers = max_layers.map_or(total_layers, |m| m.min(total_layers));
        let ndir = n_layers * HY4_E;

        let mut experts = vec![
            ExpertMeta {
                arena_off: 0,
                body_bytes: 0,
                dn_off: 0,
                gu_code: SkCode::S4K,
                dn_code: SkCode::S4K,
                resident: false,
                slab_idx: 0,
            };
            ndir
        ];

        let mut total_body_bytes = 0usize;
        for (i, e) in dir.iter().take(ndir).enumerate() {
            let layer = i / HY4_E;
            let eid = e.expert_id as usize;
            if eid >= HY4_E {
                return Err(format!("invalid expert_id {eid}"));
            }
            let gu = SkCode::from_u8(e.gu_code_id)?;
            let dn = SkCode::from_u8(e.dn_code_id)?;
            let gsb = gu.superblock_bytes();
            let dsb = dn.superblock_bytes();
            if e.dn_offset as usize != 3072 + 18432 * gsb
                || (e.dn_offset as usize) + 9216 * dsb > (e.body_bytes as usize)
            {
                return Err(format!(
                    "inconsistent expert body layout at layer={layer} expert={eid}"
                ));
            }
            let fo = (s4_off + e.body_offset) as usize;
            if fo.saturating_add(e.body_bytes as usize) > file_len {
                return Err(format!(
                    "expert body out of bounds at layer={layer} expert={eid}"
                ));
            }
            total_body_bytes += e.body_bytes as usize;
            experts[layer * HY4_E + eid] = ExpertMeta {
                arena_off: fo,
                body_bytes: e.body_bytes as usize,
                dn_off: e.dn_offset as usize,
                gu_code: gu,
                dn_code: dn,
                resident: true,
                slab_idx: 0,
            };
        }
        drop(sf);
        let mmap_file = ti_format::MmapFile::open(path)
            .map_err(|e| format!("failed mmaping {}: {e}", path.display()))?;
        let arena_ptr = mmap_file.as_ptr() as *mut u8;
        let slab = ArenaSlab {
            base_ptr: core::ptr::null_mut(),
            map_size: 0,
            data_ptr: arena_ptr,
            len: file_len,
            owned_mmap: false,
        };

        Ok(Self {
            slabs: vec![slab],
            arena_bytes: total_body_bytes,
            n_layers,
            experts,
            layout: ExpertArenaLayout::RowMajor,
            _mmap_file: Some(mmap_file),
        })
    }

    pub fn load_strata(path: &Path, max_layers: Option<usize>) -> Result<Self, String> {
        Self::load_strata_with_layout(path, max_layers, parse_arena_layout_env())
    }

    pub fn load_strata_with_layout(
        path: &Path,
        max_layers: Option<usize>,
        layout: ExpertArenaLayout,
    ) -> Result<Self, String> {
        let t_load = Instant::now();
        let sf = StrataFile::open(path)?;
        let dir = sf.experts();
        let s4_off = sf.header().sections[4].file_offset;
        if dir.is_empty() || dir.len() % HY4_E != 0 {
            return Err(format!(
                "expert directory len {} is not a non-zero multiple of {HY4_E}",
                dir.len()
            ));
        }
        let total_layers = dir.len() / HY4_E;
        let n_layers = max_layers.map_or(total_layers, |m| m.min(total_layers));
        let ndir = n_layers * HY4_E;

        let mut experts = vec![
            ExpertMeta {
                arena_off: 0,
                body_bytes: 0,
                dn_off: 0,
                gu_code: SkCode::S4K,
                dn_code: SkCode::S4K,
                resident: false,
                slab_idx: 0,
            };
            ndir
        ];

        let max_run_bytes = if layout == ExpertArenaLayout::InterleavedR4 {
            16usize << 20
        } else {
            128usize << 20
        };
        let mut cursor = 0usize;
        let mut expert_order: Vec<usize> = Vec::with_capacity(ndir);
        let mut runs: Vec<(u64, u16, usize, usize, usize, usize)> = Vec::new();
        for (i, e) in dir.iter().take(ndir).enumerate() {
            let layer = i / HY4_E;
            let eid = e.expert_id as usize;
            if eid >= HY4_E {
                return Err(format!("invalid expert_id {eid}"));
            }
            let gu = SkCode::from_u8(e.gu_code_id)?;
            let dn = SkCode::from_u8(e.dn_code_id)?;
            let gsb = gu.superblock_bytes();
            let dsb = dn.superblock_bytes();
            if e.dn_offset as usize != 3072 + 18432 * gsb
                || (e.dn_offset as usize) + 9216 * dsb > (e.body_bytes as usize)
            {
                return Err(format!(
                    "inconsistent expert body layout at layer={layer} expert={eid}"
                ));
            }
            let fo = s4_off + e.body_offset;
            let alen = ((e.body_bytes as usize) + 4095) & !4095;
            let slot_idx = layer * HY4_E + eid;
            experts[slot_idx] = ExpertMeta {
                arena_off: cursor,
                body_bytes: e.body_bytes as usize,
                dn_off: e.dn_offset as usize,
                gu_code: gu,
                dn_code: dn,
                resident: true,
                slab_idx: 0,
            };
            let ord_idx = expert_order.len();
            expert_order.push(slot_idx);
            if let Some(last) = runs.last_mut() {
                if last.0 + (last.3 as u64) == fo
                    && last.2 + last.3 == cursor
                    && last.3 + alen <= max_run_bytes
                {
                    last.3 += alen;
                    last.5 = ord_idx + 1;
                    cursor += alen;
                    continue;
                }
            }
            runs.push((fo, 0, cursor, alen, ord_idx, ord_idx + 1));
            cursor += alen;
        }
        drop(sf);

        #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
        let slab = if let Some(s) = alloc_zone_a_numa0_arena(cursor) {
            s
        } else {
            alloc_fast_mremap_arena(cursor)?
        };
        #[cfg(all(target_os = "linux", not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
        let slab = alloc_fast_mremap_arena(cursor)?;
        #[cfg(not(target_os = "linux"))]
        let slab = ArenaSlab::alloc_huge(cursor)?;
        let slabs = vec![slab];
        let total_bytes = cursor;

        let file_len = std::fs::metadata(path)
            .map_err(|e| format!("stat {}: {e}", path.display()))?
            .len();

        let next_run = AtomicUsize::new(0);
        let io_err: Mutex<Option<String>> = Mutex::new(None);
        let cpus = detect_physical_cores();
        let max_readers = if layout == ExpertArenaLayout::InterleavedR4 {
            cpus.len().clamp(1, 11)
        } else {
            8
        };
        let n_readers = runs.len().clamp(1, max_readers);
        let do_repack = layout == ExpertArenaLayout::InterleavedR4;
        thread::scope(|s| {
            for tid in 0..n_readers {
                let pin_cpu = cpus.get(tid).copied();
                let slabs_r = &slabs;
                let runs_r = &runs;
                let experts_r = &experts;
                let order_r = &expert_order;
                let next_r = &next_run;
                let err_r = &io_err;
                s.spawn(move || {
                    #[cfg(target_os = "linux")]
                    {
                        if let Some(c) = pin_cpu {
                            pin_current_thread_linux(c);
                        }
                    }
                    #[cfg(not(target_os = "linux"))]
                    let _ = pin_cpu;
                    #[cfg(target_os = "linux")]
                    use std::os::unix::io::AsRawFd;
                    let mut f = match File::open(path) {
                        Ok(f) => f,
                        Err(e) => {
                            *err_r.lock().unwrap() = Some(format!("open {}: {e}", path.display()));
                            return;
                        }
                    };
                    loop {
                        let k = next_r.fetch_add(1, Ordering::Relaxed);
                        if k >= runs_r.len() {
                            break;
                        }
                        let (fo, sidx, ao, len, exp_s, exp_e) = runs_r[k];
                        if f.seek(SeekFrom::Start(fo)).is_err() {
                            *err_r.lock().unwrap() = Some(format!("seek {fo} failed"));
                            return;
                        }
                        let max_avail = file_len.saturating_sub(fo) as usize;
                        let to_read = len.min(max_avail);
                        if to_read > 0 {
                            // SAFETY: each run claims a disjoint [ao..ao+to_read) slice within slabs[sidx].
                            let dst = unsafe {
                                core::slice::from_raw_parts_mut(
                                    slabs_r[sidx as usize].data_ptr.add(ao),
                                    to_read,
                                )
                            };
                            if let Err(e) = f.read_exact(dst) {
                                *err_r.lock().unwrap() = Some(format!("read_exact at {fo}: {e}"));
                                return;
                            }
                            #[cfg(target_os = "linux")]
                            // SAFETY: f is an open file descriptor and POSIX_FADV_DONTNEED is advisory.
                            unsafe {
                                const POSIX_FADV_DONTNEED: i32 = 4;
                                let _ = posix_fadvise(
                                    f.as_raw_fd(),
                                    fo as i64,
                                    to_read as i64,
                                    POSIX_FADV_DONTNEED,
                                );
                            }
                            if do_repack {
                                for &slot_idx in &order_r[exp_s..exp_e] {
                                    let m = &experts_r[slot_idx];
                                    // SAFETY: m.arena_off..+m.body_bytes lies strictly within this thread's exclusive run slice.
                                    let body = unsafe {
                                        core::slice::from_raw_parts_mut(
                                            slabs_r[m.slab_idx as usize].data_ptr.add(m.arena_off),
                                            m.body_bytes,
                                        )
                                    };
                                    repack_expert_body_row_to_r4_inplace(m, body);
                                }
                            }
                        }
                    }
                });
            }
        });
        if let Some(err) = io_err.into_inner().unwrap() {
            return Err(err);
        }
        eprintln!(
            "[ti-cpu] arena loaded: {:.2} GiB (layout={}, readers={}, {:.2} s)",
            total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            layout.name(),
            n_readers,
            t_load.elapsed().as_secs_f64()
        );

        Ok(Self {
            slabs,
            arena_bytes: total_bytes,
            n_layers,
            experts,
            layout,
            _mmap_file: None,
        })
    }

    pub fn repack_to_r4_inplace(&mut self) -> Result<(), String> {
        if self._mmap_file.is_some() {
            return Err("cannot repack read-only mmap_strata arena to S_K_R4".to_string());
        }
        if self.layout == ExpertArenaLayout::InterleavedR4 {
            return Ok(());
        }
        let resident_idxs: Vec<usize> = self
            .experts
            .iter()
            .enumerate()
            .filter_map(|(idx, m)| if m.resident { Some(idx) } else { None })
            .collect();
        if resident_idxs.len() >= 16 {
            let next_i = AtomicUsize::new(0);
            let cpus = detect_physical_cores();
            let n_thr = cpus.len().clamp(1, 11).min(resident_idxs.len());
            let slabs_r = &self.slabs;
            let experts_r = &self.experts;
            let idxs_r = &resident_idxs;
            thread::scope(|s| {
                for tid in 0..n_thr {
                    let pin_cpu = cpus.get(tid).copied();
                    let next_r = &next_i;
                    s.spawn(move || {
                        #[cfg(target_os = "linux")]
                        {
                            if let Some(c) = pin_cpu {
                                pin_current_thread_linux(c);
                            }
                        }
                        #[cfg(not(target_os = "linux"))]
                        let _ = pin_cpu;
                        loop {
                            let pos = next_r.fetch_add(1, Ordering::Relaxed);
                            if pos >= idxs_r.len() {
                                break;
                            }
                            let m = &experts_r[idxs_r[pos]];
                            // SAFETY: each resident expert owns a disjoint [arena_off..+body_bytes) slice.
                            let body = unsafe {
                                core::slice::from_raw_parts_mut(
                                    slabs_r[m.slab_idx as usize].data_ptr.add(m.arena_off),
                                    m.body_bytes,
                                )
                            };
                            repack_expert_body_row_to_r4_inplace(m, body);
                        }
                    });
                }
            });
        } else {
            for &idx in &resident_idxs {
                let m = &self.experts[idx];
                // SAFETY: exclusive &mut self guarantees unique access to each resident expert slice.
                let body = unsafe {
                    core::slice::from_raw_parts_mut(
                        self.slabs[m.slab_idx as usize].data_ptr.add(m.arena_off),
                        m.body_bytes,
                    )
                };
                repack_expert_body_row_to_r4_inplace(m, body);
            }
        }
        self.layout = ExpertArenaLayout::InterleavedR4;
        Ok(())
    }

    #[inline]
    pub fn layout(&self) -> ExpertArenaLayout {
        self.layout
    }

    #[inline]
    pub fn expert_layout(&self, code: SkCode) -> ExpertArenaLayout {
        code.effective_layout(self.layout)
    }

    #[inline]
    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    #[inline]
    pub fn arena_bytes(&self) -> usize {
        self.arena_bytes
    }

    #[inline]
    pub fn raw_arena_ranges(&self) -> Vec<(*mut u8, usize)> {
        if self.arena_bytes == 0 || self._mmap_file.is_some() {
            return Vec::new();
        }
        self.slabs
            .iter()
            .filter(|s| !s.data_ptr.is_null() && s.len > 0)
            .map(|s| (s.data_ptr, (s.len + 4095) & !4095))
            .collect()
    }

    #[inline]
    pub fn expert(&self, layer: usize, expert_id: usize) -> Option<(&ExpertMeta, &[u8])> {
        if layer >= self.n_layers || expert_id >= HY4_E {
            return None;
        }
        let m = &self.experts[layer * HY4_E + expert_id];
        if !m.resident {
            return None;
        }
        let bytes = unsafe {
            core::slice::from_raw_parts(
                self.slabs[m.slab_idx as usize].data_ptr.add(m.arena_off),
                m.body_bytes,
            )
        };
        Some((m, bytes))
    }

    pub fn release_layer_mmap_pages(&self, layer: usize, expert_ids: &[i32]) {
        #[cfg(target_os = "linux")]
        if self._mmap_file.is_some() && layer < self.n_layers {
            const MADV_DONTNEED: i32 = 4;
            for &eid_i in expert_ids {
                if eid_i < 0 || (eid_i as usize) >= HY4_E {
                    continue;
                }
                let m = &self.experts[layer * HY4_E + (eid_i as usize)];
                if !m.resident || m.body_bytes < 4096 {
                    continue;
                }
                let start = unsafe { self.slabs[m.slab_idx as usize].data_ptr.add(m.arena_off) } as usize;
                let end = start + m.body_bytes;
                let p_start = (start + 4095) & !4095;
                let p_end = end & !4095;
                if p_end > p_start {
                    unsafe {
                        let _ = madvise(p_start as *mut c_void, p_end - p_start, MADV_DONTNEED);
                    }
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (layer, expert_ids);
    }
}

pub fn parse_cpu_list(s: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for tok in s.trim().split(',') {
        let tok = tok.trim();
        if tok.is_empty() {
            continue;
        }
        if let Some((a_s, b_s)) = tok.split_once('-') {
            if let (Ok(a), Ok(b)) = (a_s.trim().parse::<usize>(), b_s.trim().parse::<usize>()) {
                if a <= b && a < 1024 {
                    let end = b.min(1023);
                    for c in a..=end {
                        out.push(c);
                    }
                }
            }
        } else if let Ok(c) = tok.parse::<usize>() {
            if c < 1024 {
                out.push(c);
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

pub fn effective_cpu_candidates(
    affinity: &[usize],
    online: &[usize],
    isolated: &[usize],
    cgroup_effective: Option<&[usize]>,
) -> Vec<usize> {
    let mut aff: Vec<usize> = affinity.iter().copied().filter(|&c| c < 1024).collect();
    aff.sort_unstable();
    aff.dedup();
    if aff.is_empty() || online.is_empty() || isolated.is_empty() {
        return aff;
    }
    let mut aff_mask = [false; 1024];
    for &c in &aff {
        aff_mask[c] = true;
    }
    let mut iso_mask = [false; 1024];
    for &c in isolated {
        if c < 1024 {
            iso_mask[c] = true;
        }
    }
    let mut cg_mask = [true; 1024];
    if let Some(cg) = cgroup_effective {
        if !cg.is_empty() {
            cg_mask = [false; 1024];
            for &c in cg {
                if c < 1024 {
                    cg_mask[c] = true;
                }
            }
        }
    }
    let mut expected_non_iso = 0usize;
    let mut all_expected_present = true;
    for &c in online {
        if c < 1024 && !iso_mask[c] && cg_mask[c] {
            expected_non_iso += 1;
            if !aff_mask[c] {
                all_expected_present = false;
                break;
            }
        }
    }
    if expected_non_iso > 0 && all_expected_present {
        for &c in online {
            if c < 1024 && iso_mask[c] && cg_mask[c] && !aff_mask[c] {
                aff_mask[c] = true;
                aff.push(c);
            }
        }
        aff.sort_unstable();
    }
    aff
}

pub fn partition_physical_and_smt<F>(
    cpus: &[usize],
    mut sibling_group_of: F,
) -> (Vec<usize>, Vec<usize>)
where
    F: FnMut(usize) -> usize,
{
    let mut seen_groups = std::collections::BTreeSet::new();
    let mut prim = Vec::new();
    let mut sec = Vec::new();
    for &c in cpus {
        let grp = sibling_group_of(c);
        if seen_groups.insert(grp) {
            prim.push(c);
        } else {
            sec.push(c);
        }
    }
    (prim, sec)
}

pub fn prefer_isolated_first(cpus: &[usize], isolated: &[usize]) -> Vec<usize> {
    if isolated.is_empty() {
        return cpus.to_vec();
    }
    let mut iso_mask = [false; 1024];
    for &c in isolated {
        if c < 1024 {
            iso_mask[c] = true;
        }
    }
    let mut out = Vec::with_capacity(cpus.len());
    for &c in cpus {
        if c < 1024 && iso_mask[c] {
            out.push(c);
        }
    }
    for &c in cpus {
        if c >= 1024 || !iso_mask[c] {
            out.push(c);
        }
    }
    out
}

pub fn select_free_physical_core_for_control<F>(
    prim: &[usize],
    worker_cpus: &[usize],
    isolated: &[usize],
    mut sibling_group_of: F,
) -> Option<usize>
where
    F: FnMut(usize) -> usize,
{
    let mut busy_groups = std::collections::BTreeSet::new();
    for &w in worker_cpus {
        busy_groups.insert(sibling_group_of(w));
    }
    let mut iso_mask = [false; 1024];
    for &c in isolated {
        if c < 1024 {
            iso_mask[c] = true;
        }
    }
    let mut free_non_iso: Option<usize> = None;
    let mut free_any: Option<usize> = None;
    for &c in prim {
        if busy_groups.contains(&sibling_group_of(c)) {
            continue;
        }
        if free_any.is_none() {
            free_any = Some(c);
        }
        if c >= 1024 || !iso_mask[c] {
            free_non_iso = Some(c);
            break;
        }
    }
    free_non_iso.or(free_any)
}

#[inline]
pub fn build_pinned_cpu_mask(cpus: &[usize]) -> [u64; 16] {
    let mut mask = [0u64; 16];
    for &c in cpus {
        if c < 1024 {
            mask[c / 64] |= 1u64 << (c % 64);
        }
    }
    mask
}

#[inline]
pub fn cpu_mask_contains(mask: &[u64; 16], cpu: usize) -> bool {
    cpu < 1024 && (mask[cpu / 64] & (1u64 << (cpu % 64))) != 0
}

#[inline]
pub fn current_cpu_in_mask(mask: &[u64; 16]) -> bool {
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn sched_getcpu() -> i32;
        }
        // SAFETY: sched_getcpu is a read-only Linux vDSO query with no pointer arguments.
        let c = unsafe { sched_getcpu() };
        c >= 0 && cpu_mask_contains(mask, c as usize)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = mask;
        false
    }
}

pub fn order_logical_cpus(prim: &[usize], sec: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(prim.len() + sec.len());
    out.extend_from_slice(prim);
    if sec.len() >= 3 {
        out.extend_from_slice(&sec[1..sec.len() - 1]);
        out.push(sec[sec.len() - 1]);
        out.push(sec[0]);
    } else if sec.len() == 2 {
        out.push(sec[1]);
        out.push(sec[0]);
    } else {
        out.extend_from_slice(sec);
    }
    out
}

#[cfg(target_os = "linux")]
fn read_cgroup_effective_cpus_linux() -> Option<Vec<usize>> {
    if let Ok(cg) = std::fs::read_to_string("/proc/self/cgroup") {
        for line in cg.lines() {
            let mut parts = line.splitn(3, ':');
            let _hier = parts.next();
            let ctrl = parts.next().unwrap_or("");
            let rel = parts.next().unwrap_or("");
            if ctrl.is_empty() {
                let mut cur = rel.trim().trim_start_matches('/').to_string();
                loop {
                    let path = if cur.is_empty() {
                        "/sys/fs/cgroup/cpuset.cpus.effective".to_string()
                    } else {
                        format!("/sys/fs/cgroup/{cur}/cpuset.cpus.effective")
                    };
                    if let Ok(raw) = std::fs::read_to_string(&path) {
                        let parsed = parse_cpu_list(&raw);
                        if !parsed.is_empty() {
                            return Some(parsed);
                        }
                    }
                    if cur.is_empty() {
                        break;
                    }
                    match cur.rfind('/') {
                        Some(pos) => cur.truncate(pos),
                        None => cur.clear(),
                    }
                }
            }
        }
    }
    for fallback in [
        "/sys/fs/cgroup/cpuset.cpus.effective",
        "/sys/fs/cgroup/cpuset/cpuset.effective_cpus",
    ] {
        if let Ok(raw) = std::fs::read_to_string(fallback) {
            let parsed = parse_cpu_list(&raw);
            if !parsed.is_empty() {
                return Some(parsed);
            }
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn detect_cpu_topology_linux() -> (Vec<usize>, Vec<usize>) {
    #[repr(C)]
    struct CpuSet([u64; 16]);
    extern "C" {
        fn sched_getaffinity(pid: i32, cpusetsize: usize, mask: *mut CpuSet) -> i32;
    }
    let mut set = CpuSet([0u64; 16]);
    // SAFETY: CpuSet matches Linux cpu_set_t layout for 1024 CPUs.
    let rc = unsafe { sched_getaffinity(0, core::mem::size_of::<CpuSet>(), &mut set) };
    if rc != 0 {
        return (Vec::new(), Vec::new());
    }
    let mut affinity = Vec::new();
    for c in 0..1024usize {
        if (set.0[c / 64] & (1u64 << (c % 64))) != 0 {
            affinity.push(c);
        }
    }
    let online = std::fs::read_to_string("/sys/devices/system/cpu/online")
        .map(|s| parse_cpu_list(&s))
        .unwrap_or_default();
    let isolated = std::fs::read_to_string("/sys/devices/system/cpu/isolated")
        .map(|s| parse_cpu_list(&s))
        .unwrap_or_default();
    let cgroup = read_cgroup_effective_cpus_linux();
    let candidates = effective_cpu_candidates(&affinity, &online, &isolated, cgroup.as_deref());
    let (prim_raw, sec) = partition_physical_and_smt(&candidates, |c| {
        let sib_path = format!("/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list");
        std::fs::read_to_string(&sib_path)
            .ok()
            .and_then(|s| parse_cpu_list(&s).first().copied())
            .unwrap_or(c)
    });
    let prim = prefer_isolated_first(&prim_raw, &isolated);
    (prim, sec)
}

#[cfg(target_os = "linux")]
static PRE_PIN_AFFINITY: OnceLock<[u64; 16]> = OnceLock::new();

#[cfg(target_os = "linux")]
pub fn pin_current_thread_to_free_physical_core(worker_cpus: &[usize]) -> Option<usize> {
    #[repr(C)]
    struct CpuSet([u64; 16]);
    extern "C" {
        fn sched_getaffinity(pid: i32, cpusetsize: usize, mask: *mut CpuSet) -> i32;
    }
    let (prim, _sec) = detect_cpu_topology_linux();
    if prim.is_empty() {
        return None;
    }
    let isolated = std::fs::read_to_string("/sys/devices/system/cpu/isolated")
        .map(|s| parse_cpu_list(&s))
        .unwrap_or_default();
    let target = select_free_physical_core_for_control(&prim, worker_cpus, &isolated, |c| {
        let sib_path = format!("/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list");
        std::fs::read_to_string(&sib_path)
            .ok()
            .and_then(|s| parse_cpu_list(&s).first().copied())
            .unwrap_or(c)
    })?;
    let mut prev = CpuSet([0u64; 16]);
    // SAFETY: CpuSet matches Linux cpu_set_t layout for 1024 CPUs.
    if unsafe { sched_getaffinity(0, core::mem::size_of::<CpuSet>(), &mut prev) } == 0 {
        let _ = PRE_PIN_AFFINITY.set(prev.0);
    }
    if pin_current_thread_linux_checked(target) {
        Some(target)
    } else {
        None
    }
}

#[cfg(not(target_os = "linux"))]
pub fn pin_current_thread_to_free_physical_core(_worker_cpus: &[usize]) -> Option<usize> {
    None
}

#[cfg(target_os = "linux")]
pub fn restore_pre_pin_affinity_for_helper_thread() {
    #[repr(C)]
    struct CpuSet([u64; 16]);
    extern "C" {
        fn pthread_self() -> usize;
        fn pthread_setaffinity_np(thread: usize, cpusetsize: usize, cpuset: *const CpuSet) -> i32;
    }
    if let Some(&mask) = PRE_PIN_AFFINITY.get() {
        let set = CpuSet(mask);
        // SAFETY: CpuSet matches Linux cpu_set_t layout and mask came from sched_getaffinity(0).
        unsafe {
            pthread_setaffinity_np(pthread_self(), core::mem::size_of::<CpuSet>(), &set);
        }
    }
}

#[cfg(not(target_os = "linux"))]
pub fn restore_pre_pin_affinity_for_helper_thread() {}

#[cfg(target_os = "linux")]
pub fn detect_physical_cores() -> Vec<usize> {
    detect_cpu_topology_linux().0
}

#[cfg(not(target_os = "linux"))]
pub fn detect_physical_cores() -> Vec<usize> {
    Vec::new()
}

#[cfg(target_os = "linux")]
pub fn detect_logical_cpus_ordered() -> Vec<usize> {
    let (prim, sec) = detect_cpu_topology_linux();
    order_logical_cpus(&prim, &sec)
}

#[cfg(not(target_os = "linux"))]
pub fn detect_logical_cpus_ordered() -> Vec<usize> {
    Vec::new()
}

#[cfg(target_os = "linux")]
fn pin_current_thread_linux_checked(cpu: usize) -> bool {
    #[repr(C)]
    struct CpuSet([u64; 16]);
    extern "C" {
        fn pthread_self() -> usize;
        fn pthread_setaffinity_np(thread: usize, cpusetsize: usize, cpuset: *const CpuSet) -> i32;
    }
    if cpu < 1024 {
        let mut set = CpuSet([0u64; 16]);
        set.0[cpu / 64] |= 1u64 << (cpu % 64);
        // SAFETY: CpuSet matches Linux cpu_set_t layout for 1024 CPUs and cpu < 1024.
        unsafe {
            return pthread_setaffinity_np(pthread_self(), core::mem::size_of::<CpuSet>(), &set)
                == 0;
        }
    }
    false
}

#[cfg(target_os = "linux")]
fn pin_current_thread_linux(cpu: usize) {
    let _ = pin_current_thread_linux_checked(cpu);
}

#[repr(align(64))]
struct PadCounter(AtomicUsize);

#[repr(align(64))]
struct SpinBarrier {
    count: AtomicUsize,
    sense: AtomicUsize,
    n: usize,
}

impl SpinBarrier {
    fn new(n: usize) -> Self {
        Self {
            count: AtomicUsize::new(0),
            sense: AtomicUsize::new(0),
            n: n.max(1),
        }
    }

    fn wait(&self, local_sense: &mut usize) {
        *local_sense ^= 1;
        if self.n <= 1 {
            return;
        }
        if self.count.fetch_add(1, Ordering::AcqRel) == self.n - 1 {
            self.count.store(0, Ordering::Relaxed);
            self.sense.store(*local_sense, Ordering::Release);
        } else {
            let mut spins = 0u32;
            while self.sense.load(Ordering::Acquire) != *local_sense {
                core::hint::spin_loop();
                spins = spins.wrapping_add(1);
                if (spins & 0xFFFF) == 0 {
                    thread::yield_now();
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct PoolJob {
    arena: *const Hy4ExpertArena,
    layer: usize,
    tokens: usize,
    z: *const f32,
    idx: *const i32,
    w: *const f32,
    z_out: *mut f32,
    hi: bool,
    pf_rows: usize,
}

unsafe impl Send for PoolJob {}
unsafe impl Sync for PoolJob {}

struct PoolShared {
    mu: Mutex<(u64, u64)>,
    cv_work: Condvar,
    cv_done: Condvar,
    submitted_gen: AtomicU64,
    gen: AtomicU64,
    done_gen: AtomicU64,
    sleeping_workers: AtomicUsize,
    main_sleeping: AtomicBool,
    spin_us: u64,
    stop: AtomicBool,
    n_threads: usize,
    pinned_mask: [u64; 16],
    bar: SpinBarrier,
    job: UnsafeCell<PoolJob>,
    plan_state: Mutex<PlanScratch>,
    plan_ptrs: UnsafeCell<PlanPtrs>,
    q_ctr: PadCounter,
    flow_ctr: PadCounter,
    gdone: Vec<PadCounter>,
    dn_cc: Vec<PadCounter>,
}

unsafe impl Send for PoolShared {}
unsafe impl Sync for PoolShared {}

#[derive(Clone, Copy)]
struct PlanPtrs {
    job: PoolJob,
    tok_used: *const bool,
    tok_act: *mut ActRow,
    h2_act: *mut ActRow,
    y_buf: *mut f32,
    nact: usize,
    act_e: *const usize,
    act_o: *const usize,
    act_n: *const usize,
    pair_tok: *const usize,
    pos_of: *const i32,
}

impl Default for PlanPtrs {
    fn default() -> Self {
        Self {
            job: PoolJob {
                arena: core::ptr::null(),
                layer: 0,
                tokens: 0,
                z: core::ptr::null(),
                idx: core::ptr::null(),
                w: core::ptr::null(),
                z_out: core::ptr::null_mut(),
                hi: false,
                pf_rows: 0,
            },
            tok_used: core::ptr::null(),
            tok_act: core::ptr::null_mut(),
            h2_act: core::ptr::null_mut(),
            y_buf: core::ptr::null_mut(),
            nact: 0,
            act_e: core::ptr::null(),
            act_o: core::ptr::null(),
            act_n: core::ptr::null(),
            pair_tok: core::ptr::null(),
            pos_of: core::ptr::null(),
        }
    }
}

struct PlanScratch {
    tok_used: Vec<bool>,
    tok_act: Vec<ActRow>,
    h2_act: Vec<ActRow>,
    y_buf: Vec<f32>,
    nact: usize,
    act_e: Vec<usize>,
    act_o: Vec<usize>,
    act_n: Vec<usize>,
    pair_tok: Vec<usize>,
    pos_of: Vec<i32>,
}

impl PlanScratch {
    fn new(max_tokens: usize) -> Self {
        let max_pairs = max_tokens * HY4_TOPK;
        Self {
            tok_used: vec![false; max_tokens],
            tok_act: vec![ActRow::default(); max_tokens],
            h2_act: vec![ActRow::default(); max_pairs],
            y_buf: vec![0.0; max_pairs * HY4_D],
            nact: 0,
            act_e: vec![0; HY4_E],
            act_o: vec![0; HY4_E],
            act_n: vec![0; HY4_E],
            pair_tok: vec![0; max_pairs],
            pos_of: vec![-1; max_pairs],
        }
    }

    fn ensure_tokens(&mut self, tokens: usize) {
        let max_pairs = tokens * HY4_TOPK;
        if self.tok_used.len() < tokens {
            self.tok_used.resize(tokens, false);
            self.tok_act.resize(tokens, ActRow::default());
        }
        if self.h2_act.len() < max_pairs {
            self.h2_act.resize(max_pairs, ActRow::default());
            self.y_buf.resize(max_pairs * HY4_D, 0.0);
            self.pair_tok.resize(max_pairs, 0);
            self.pos_of.resize(max_pairs, -1);
        }
    }
}

pub struct MoePool {
    shared: Arc<PoolShared>,
    threads: Vec<JoinHandle<()>>,
    pinned_cpus: Vec<usize>,
}

impl Drop for MoePool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        {
            let _lk = self.shared.mu.lock().unwrap();
            self.shared.cv_work.notify_all();
        }
        for h in self.threads.drain(..) {
            let _ = h.join();
        }
    }
}

impl MoePool {
    pub fn new(requested_threads: usize) -> Self {
        assert!(requested_threads <= 256, "requested_threads {requested_threads} exceeds 256");
        let phys = detect_physical_cores();
        let n_threads = requested_threads.max(1);
        let pinned_cpus: Vec<usize> = if !phys.is_empty() && n_threads <= phys.len() {
            phys.into_iter().take(n_threads).collect()
        } else {
            let logical = detect_logical_cpus_ordered();
            if !logical.is_empty() && n_threads <= logical.len() {
                logical.into_iter().take(n_threads).collect()
            } else {
                Vec::new()
            }
        };
        let spin_us = std::env::var("TI_CPU_SPIN_US")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(2500)
            .min(60_000_000);

        let mut gdone = Vec::with_capacity(HY4_E);
        for _ in 0..HY4_E {
            gdone.push(PadCounter(AtomicUsize::new(0)));
        }
        let mut dn_cc = Vec::with_capacity(HY4_NUNIT);
        for _ in 0..HY4_NUNIT {
            dn_cc.push(PadCounter(AtomicUsize::new(0)));
        }

        let pinned_mask = build_pinned_cpu_mask(&pinned_cpus);
        let shared = Arc::new(PoolShared {
            mu: Mutex::new((0, 0)),
            cv_work: Condvar::new(),
            cv_done: Condvar::new(),
            submitted_gen: AtomicU64::new(0),
            gen: AtomicU64::new(0),
            done_gen: AtomicU64::new(0),
            sleeping_workers: AtomicUsize::new(0),
            main_sleeping: AtomicBool::new(false),
            spin_us,
            stop: AtomicBool::new(false),
            n_threads,
            pinned_mask,
            bar: SpinBarrier::new(n_threads),
            job: UnsafeCell::new(PlanPtrs::default().job),
            plan_state: Mutex::new(PlanScratch::new(256)),
            plan_ptrs: UnsafeCell::new(PlanPtrs::default()),
            q_ctr: PadCounter(AtomicUsize::new(0)),
            flow_ctr: PadCounter(AtomicUsize::new(0)),
            gdone,
            dn_cc,
        });

        let mut threads = Vec::with_capacity(n_threads);
        for tid in 0..n_threads {
            let sh = Arc::clone(&shared);
            let pin_cpu = pinned_cpus.get(tid).copied();
            threads.push(thread::spawn(move || {
                #[cfg(target_os = "linux")]
                if let Some(c) = pin_cpu {
                    pin_current_thread_linux(c);
                }
                #[cfg(not(target_os = "linux"))]
                let _ = pin_cpu;
                worker_loop(tid, &sh);
            }));
        }

        Self {
            shared,
            threads,
            pinned_cpus,
        }
    }

    #[inline]
    pub fn n_threads(&self) -> usize {
        self.shared.n_threads
    }

    #[inline]
    pub fn pinned_cpus(&self) -> &[usize] {
        &self.pinned_cpus
    }

    pub fn submit_layer_async(
        &self,
        arena: &Hy4ExpertArena,
        layer: usize,
        tokens: usize,
        z: &[f32],
        expert_ids: &[i32],
        weights: &[f32],
        z_out: &mut [f32],
        hi: bool,
        pf_rows: usize,
    ) -> u64 {
        assert!(layer < arena.n_layers(), "layer {layer} >= arena.n_layers() ({})", arena.n_layers());
        assert!(tokens <= 4096, "tokens {tokens} exceeds 4096");
        assert_eq!(z.len(), tokens * HY4_D);
        assert_eq!(expert_ids.len(), tokens * HY4_TOPK);
        assert_eq!(weights.len(), tokens * HY4_TOPK);
        assert_eq!(z_out.len(), tokens * HY4_D);

        static PF_OVERRIDE: OnceLock<Option<usize>> = OnceLock::new();
        let pf_rows = (*PF_OVERRIDE.get_or_init(|| {
            std::env::var("TI_CPU_PF_ROWS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&v| v > 0)
        }))
        .unwrap_or(pf_rows);
        let cur = self.shared.submitted_gen.load(Ordering::Acquire);
        if self.shared.done_gen.load(Ordering::Acquire) < cur {
            self.wait_layer(cur);
        }
        unsafe {
            *self.shared.job.get() = PoolJob {
                arena: arena as *const Hy4ExpertArena,
                layer,
                tokens,
                z: z.as_ptr(),
                idx: expert_ids.as_ptr(),
                w: weights.as_ptr(),
                z_out: z_out.as_mut_ptr(),
                hi,
                pf_rows,
            };
        }
        let target_gen = cur + 1;
        self.shared.submitted_gen.store(target_gen, Ordering::Release);
        self.shared.gen.store(target_gen, Ordering::SeqCst);
        if self.shared.sleeping_workers.load(Ordering::SeqCst) > 0 {
            let _lk = self.shared.mu.lock().unwrap();
            self.shared.cv_work.notify_all();
        }
        target_gen
    }

    pub fn wait_layer(&self, target_gen: u64) {
        if self.shared.done_gen.load(Ordering::Acquire) >= target_gen {
            return;
        }
        if current_cpu_in_mask(&self.shared.pinned_mask) {
            self.wait_layer_sleep(target_gen);
            return;
        }
        let mut spin = 0u32;
        let t0 = Instant::now();
        while self.shared.done_gen.load(Ordering::Acquire) < target_gen {
            core::hint::spin_loop();
            spin = spin.wrapping_add(1);
            if (spin & 255) == 0 && current_cpu_in_mask(&self.shared.pinned_mask) {
                self.wait_layer_sleep(target_gen);
                return;
            }
            if (spin & 2047) == 0 && (t0.elapsed().as_micros() as u64) >= self.shared.spin_us {
                self.wait_layer_sleep(target_gen);
                break;
            }
        }
    }

    fn wait_layer_sleep(&self, target_gen: u64) {
        self.shared.main_sleeping.store(true, Ordering::SeqCst);
        let mut st = self.shared.mu.lock().unwrap();
        while self.shared.done_gen.load(Ordering::SeqCst) < target_gen {
            st = self.shared.cv_done.wait(st).unwrap();
        }
        self.shared.main_sleeping.store(false, Ordering::Release);
    }

    pub fn forward_layer(
        &self,
        arena: &Hy4ExpertArena,
        layer: usize,
        tokens: usize,
        z: &[f32],
        expert_ids: &[i32],
        weights: &[f32],
        z_out: &mut [f32],
        hi: bool,
        pf_rows: usize,
    ) {
        let target_gen =
            self.submit_layer_async(arena, layer, tokens, z, expert_ids, weights, z_out, hi, pf_rows);
        self.wait_layer(target_gen);
    }
}

fn worker_loop(tid: usize, sh: &PoolShared) {
    let mut seen = 0u64;
    let mut sense = 0usize;

    loop {
        let mut spin = 0u32;
        let t0 = Instant::now();
        while sh.gen.load(Ordering::Acquire) == seen && !sh.stop.load(Ordering::Acquire) {
            core::hint::spin_loop();
            spin = spin.wrapping_add(1);
            if (spin & 2047) == 0 && (t0.elapsed().as_micros() as u64) >= sh.spin_us {
                sh.sleeping_workers.fetch_add(1, Ordering::SeqCst);
                let mut lk = sh.mu.lock().unwrap();
                while sh.gen.load(Ordering::Acquire) == seen && !sh.stop.load(Ordering::Acquire) {
                    lk = sh.cv_work.wait(lk).unwrap();
                }
                drop(lk);
                sh.sleeping_workers.fetch_sub(1, Ordering::Release);
                break;
            }
        }
        if sh.stop.load(Ordering::Acquire) {
            return;
        }
        seen = sh.gen.load(Ordering::Acquire);

        run_job_on_worker(tid, sh, &mut sense);

        if tid == 0 {
            sh.done_gen.store(seen, Ordering::SeqCst);
            if sh.main_sleeping.load(Ordering::SeqCst) {
                let _lk = sh.mu.lock().unwrap();
                sh.cv_done.notify_all();
            }
        }
    }
}

#[inline]
fn swiglu_limit(g: f32, u: f32, sq: f32) -> f32 {
    let si = g / (1.0 + (-g).exp());
    let sc = si.min(SWIGLU_LIMIT);
    let uc = u.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT);
    (sc * uc) / sq
}

#[inline]
fn swiglu_limit_64(g: &[f32], u: &[f32], sq: &[f32; HY4_RB], out: &mut [f32; HY4_RB]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_cascadelake_vnni() {
            unsafe {
                let g_arr: &[f32; 64] = g[..64].try_into().unwrap();
                let u_arr: &[f32; 64] = u[..64].try_into().unwrap();
                crate::avx512_sk::swiglu_limit_64_avx512(g_arr, u_arr, sq, SWIGLU_LIMIT, out);
            }
            return;
        }
    }
    for d in 0..HY4_RB {
        out[d] = swiglu_limit(g[d], u[d], sq[d]);
    }
}

fn run_job_on_worker(tid: usize, sh: &PoolShared, sense: &mut usize) {
    if tid == 0 {
        let job = unsafe { *sh.job.get() };
        let arena = unsafe { &*job.arena };
        let tokens = job.tokens;
        let layer = job.layer;

        let mut ps = sh.plan_state.lock().unwrap();
        ps.ensure_tokens(tokens);
        ps.tok_used[..tokens].fill(false);
        let idx_slice = unsafe { core::slice::from_raw_parts(job.idx, tokens * HY4_TOPK) };
        let mut cnt = [0usize; HY4_E];
        for t in 0..tokens {
            for s in 0..HY4_TOPK {
                let e = idx_slice[t * HY4_TOPK + s];
                if e >= 0 && (e as usize) < HY4_E && arena.expert(layer, e as usize).is_some() {
                    cnt[e as usize] += 1;
                    ps.tok_used[t] = true;
                }
            }
        }
        let mut nact = 0usize;
        let mut off = 0usize;
        let mut aoff = [0usize; HY4_E + 1];
        for e in 0..HY4_E {
            aoff[e] = off;
            if cnt[e] > 0 {
                ps.act_e[nact] = e;
                ps.act_o[nact] = off;
                ps.act_n[nact] = cnt[e];
                nact += 1;
                off += cnt[e];
            }
        }
        aoff[HY4_E] = off;
        ps.nact = nact;
        let mut fill = aoff;
        ps.pos_of[..tokens * HY4_TOPK].fill(-1);
        for t in 0..tokens {
            for s in 0..HY4_TOPK {
                let q = t * HY4_TOPK + s;
                let e = idx_slice[q];
                if e >= 0 && (e as usize) < HY4_E && arena.expert(layer, e as usize).is_some() {
                    let p = fill[e as usize];
                    fill[e as usize] += 1;
                    ps.pair_tok[p] = t;
                    ps.pos_of[q] = p as i32;
                }
            }
        }
        sh.q_ctr.0.store(0, Ordering::Relaxed);
        sh.flow_ctr.0.store(0, Ordering::Relaxed);
        for a in 0..nact {
            sh.gdone[a].0.store(0, Ordering::Relaxed);
        }
        for c in 0..HY4_NUNIT {
            sh.dn_cc[c].0.store(0, Ordering::Relaxed);
        }
        unsafe {
            *sh.plan_ptrs.get() = PlanPtrs {
                job,
                tok_used: ps.tok_used.as_ptr(),
                tok_act: ps.tok_act.as_mut_ptr(),
                h2_act: ps.h2_act.as_mut_ptr(),
                y_buf: ps.y_buf.as_mut_ptr(),
                nact,
                act_e: ps.act_e.as_ptr(),
                act_o: ps.act_o.as_ptr(),
                act_n: ps.act_n.as_ptr(),
                pair_tok: ps.pair_tok.as_ptr(),
                pos_of: ps.pos_of.as_ptr(),
            };
        }
    }
    sh.bar.wait(sense);

    let ptrs = unsafe { *sh.plan_ptrs.get() };
    let job = ptrs.job;
    let arena = unsafe { &*job.arena };
    let tokens = job.tokens;
    let layer = job.layer;
    let hi = job.hi;
    let pf_rows = job.pf_rows;
    let (
        tok_used_ptr,
        tok_act_ptr,
        h2_act_ptr,
        y_ptr,
        nact,
        act_e_ptr,
        act_o_ptr,
        act_n_ptr,
        pair_tok_ptr,
        pos_of_ptr,
    ) = (
        ptrs.tok_used,
        ptrs.tok_act,
        ptrs.h2_act,
        ptrs.y_buf,
        ptrs.nact,
        ptrs.act_e,
        ptrs.act_o,
        ptrs.act_n,
        ptrs.pair_tok,
        ptrs.pos_of,
    );

    loop {
        let u = sh.q_ctr.0.fetch_add(1, Ordering::Relaxed);
        if u >= tokens * 3 {
            break;
        }
        let t = u / 3;
        let part = u % 3;
        if !unsafe { *tok_used_ptr.add(t) } {
            continue;
        }
        let zs = unsafe { core::slice::from_raw_parts(job.z.add(t * HY4_D + part * 512), 512) };
        let mut q1 = [BlockQ8_1G64::default(); 8];
        quantize_q8_1_g64(zs, &mut q1);
        let act = unsafe { &mut *tok_act_ptr.add(t) };
        if hi {
            let mut q2 = [BlockQ8_1G64::default(); 8];
            residual_blocks_q8_1(zs, &q1, &mut q2);
            for i in 0..8 {
                store_act_block(act, part * 8 + i, &q1[i], Some(&q2[i]));
            }
        } else {
            for i in 0..8 {
                store_act_block(act, part * 8 + i, &q1[i], None);
            }
        }
    }
    sh.bar.wait(sense);

    if nact == 0 {
        for c in (tid..HY4_NUNIT).step_by(sh.n_threads) {
            for tl in 0..tokens {
                unsafe {
                    core::slice::from_raw_parts_mut(
                        job.z_out.add(tl * HY4_D + c * HY4_RB),
                        HY4_RB,
                    )
                    .fill(0.0);
                }
            }
        }
        sh.bar.wait(sense);
        return;
    }

    let g_units = nact * HY4_NUNIT;
    let total_units = 2 * g_units;
    let mut tg = [0.0f32; 32 * HY4_RB];
    let mut tu = [0.0f32; 32 * HY4_RB];

    loop {
        let u = sh.flow_ctr.0.fetch_add(1, Ordering::Relaxed);
        if u >= total_units {
            break;
        }
        if u < g_units {
            let a = u / HY4_NUNIT;
            let b = u % HY4_NUNIT;
            let eid = unsafe { *act_e_ptr.add(a) };
            let p0 = unsafe { *act_o_ptr.add(a) };
            let m = unsafe { *act_n_ptr.add(a) };
            let (meta, body) = arena.expert(layer, eid).unwrap();
            let row_b = 6 * meta.gu_code.superblock_bytes();
            let wgu = &body[3072..];
            let wg = &wgu[b * HY4_RB * row_b..(b + 1) * HY4_RB * row_b];
            let wu = &wgu[(HY4_D + b * HY4_RB) * row_b..(HY4_D + (b + 1) * HY4_RB) * row_b];

            let mut sq = [0.0f32; HY4_RB];
            for i in 0..HY4_RB {
                let off = (b * HY4_RB + i) * 2;
                sq[i] = fp16_to_fp32(u16::from_le_bytes([body[off], body[off + 1]]));
            }

            let mut g0 = 0;
            while g0 < m {
                let mg = (m - g0).min(32);
                let mut xp = [core::ptr::null::<ActRow>(); 32];
                for i in 0..mg {
                    let pt = unsafe { *pair_tok_ptr.add(p0 + g0 + i) };
                    xp[i] = unsafe { tok_act_ptr.add(pt) as *const ActRow };
                }
                let gu_layout = arena.expert_layout(meta.gu_code);
                rows_gemm_dispatch_layout(
                    meta.gu_code,
                    gu_layout,
                    wg,
                    HY4_RB,
                    &xp[..mg],
                    &mut tg[..mg * HY4_RB],
                    hi,
                    pf_rows,
                );
                rows_gemm_dispatch_layout(
                    meta.gu_code,
                    gu_layout,
                    wu,
                    HY4_RB,
                    &xp[..mg],
                    &mut tu[..mg * HY4_RB],
                    hi,
                    pf_rows,
                );

                for i in 0..mg {
                    let mut h = [0.0f32; HY4_RB];
                    let g_sl = &tg[i * HY4_RB..(i + 1) * HY4_RB];
                    let u_sl = &tu[i * HY4_RB..(i + 1) * HY4_RB];
                    swiglu_limit_64(g_sl, u_sl, &sq, &mut h);
                    let mut blk = BlockQ8_1G64::default();
                    quantize_q8_1_g64(&h, core::slice::from_mut(&mut blk));
                    let h2 = unsafe { &mut *h2_act_ptr.add(p0 + g0 + i) };
                    if hi {
                        let mut blk2 = BlockQ8_1G64::default();
                        residual_blocks_q8_1(&h, core::slice::from_ref(&blk), core::slice::from_mut(&mut blk2));
                        store_act_block(h2, b, &blk, Some(&blk2));
                    } else {
                        store_act_block(h2, b, &blk, None);
                    }
                }
                g0 += mg;
            }
            sh.gdone[a].0.fetch_add(1, Ordering::Release);
        } else {
            let v = u - g_units;
            let a = v / HY4_NUNIT;
            let c = v % HY4_NUNIT;
            let mut spins = 0u32;
            while sh.gdone[a].0.load(Ordering::Acquire) < HY4_NUNIT {
                core::hint::spin_loop();
                spins = spins.wrapping_add(1);
                if (spins & 0xFFFF) == 0 {
                    thread::yield_now();
                }
            }
            let eid = unsafe { *act_e_ptr.add(a) };
            let p0 = unsafe { *act_o_ptr.add(a) };
            let m = unsafe { *act_n_ptr.add(a) };
            let (meta, body) = arena.expert(layer, eid).unwrap();
            let row_b = 6 * meta.dn_code.superblock_bytes();
            let wd = &body[meta.dn_off + c * HY4_RB * row_b..meta.dn_off + (c + 1) * HY4_RB * row_b];

            let mut g0 = 0;
            while g0 < m {
                let mg = (m - g0).min(32);
                let mut xp = [core::ptr::null::<ActRow>(); 32];
                for i in 0..mg {
                    xp[i] = unsafe { h2_act_ptr.add(p0 + g0 + i) as *const ActRow };
                }
                rows_gemm_dispatch_layout(
                    meta.dn_code,
                    arena.expert_layout(meta.dn_code),
                    wd,
                    HY4_RB,
                    &xp[..mg],
                    &mut tg[..mg * HY4_RB],
                    hi,
                    pf_rows,
                );
                for i in 0..mg {
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            tg.as_ptr().add(i * HY4_RB),
                            y_ptr.add((p0 + g0 + i) * HY4_D + c * HY4_RB),
                            HY4_RB,
                        );
                    }
                }
                g0 += mg;
            }

            if sh.dn_cc[c].0.fetch_add(1, Ordering::AcqRel) == nact - 1 {
                for tl in 0..tokens {
                    let mut acc = [0.0f32; HY4_RB];
                    for s in 0..HY4_TOPK {
                        let p = unsafe { *pos_of_ptr.add(tl * HY4_TOPK + s) };
                        if p < 0 {
                            continue;
                        }
                        let wt = unsafe { *job.w.add(tl * HY4_TOPK + s) };
                        let y_sl = unsafe {
                            core::slice::from_raw_parts(
                                y_ptr.add((p as usize) * HY4_D + c * HY4_RB),
                                HY4_RB,
                            )
                        };
                        for i in 0..HY4_RB {
                            acc[i] += wt * y_sl[i];
                        }
                    }
                    let zo = unsafe {
                        core::slice::from_raw_parts_mut(job.z_out.add(tl * HY4_D + c * HY4_RB), HY4_RB)
                    };
                    zo.copy_from_slice(&acc);
                }
            }
        }
    }
    sh.bar.wait(sense);
}

pub fn expert_forward_f64_oracle(
    body: &[u8],
    meta: &ExpertMeta,
    x_f32: &[f32],
) -> Vec<f32> {
    expert_forward_f64_oracle_layout(body, meta, ExpertArenaLayout::RowMajor, x_f32)
}

pub fn expert_forward_f64_oracle_layout(
    body: &[u8],
    meta: &ExpertMeta,
    layout: ExpertArenaLayout,
    x_f32: &[f32],
) -> Vec<f32> {
    assert_eq!(x_f32.len(), HY4_D);
    let g_row_b = 6 * meta.gu_code.superblock_bytes();
    let d_row_b = 6 * meta.dn_code.superblock_bytes();
    let gu_r4 = meta.gu_code.effective_layout(layout) == ExpertArenaLayout::InterleavedR4;
    let dn_r4 = meta.dn_code.effective_layout(layout) == ExpertArenaLayout::InterleavedR4;
    let wgu = &body[3072..];
    let wd = &body[meta.dn_off..];
    let mut h = vec![0.0f32; HY4_D];

    for d in 0..HY4_D {
        let g = if gu_r4 {
            dot_sk_r4_f64_oracle(wgu, meta.gu_code, d, x_f32) as f32
        } else {
            crate::sk_formats::dot_sk_f64_oracle(
                &wgu[d * g_row_b..(d + 1) * g_row_b],
                meta.gu_code,
                x_f32,
            ) as f32
        };
        let u = if gu_r4 {
            dot_sk_r4_f64_oracle(wgu, meta.gu_code, HY4_D + d, x_f32) as f32
        } else {
            crate::sk_formats::dot_sk_f64_oracle(
                &wgu[(HY4_D + d) * g_row_b..(HY4_D + d + 1) * g_row_b],
                meta.gu_code,
                x_f32,
            ) as f32
        };
        let sq = fp16_to_fp32(u16::from_le_bytes([body[d * 2], body[d * 2 + 1]]));
        h[d] = swiglu_limit(g, u, sq);
    }

    let mut out = vec![0.0f32; HY4_D];
    for c in 0..HY4_D {
        out[c] = if dn_r4 {
            dot_sk_r4_f64_oracle(wd, meta.dn_code, c, &h) as f32
        } else {
            crate::sk_formats::dot_sk_f64_oracle(
                &wd[c * d_row_b..(c + 1) * d_row_b],
                meta.dn_code,
                &h,
            ) as f32
        };
    }
    out
}
