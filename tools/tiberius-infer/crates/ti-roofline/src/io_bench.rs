//! Optane FSDAX `MAP_SHARED` `mmap` vs `O_DIRECT` `pread` random-4KiB / 100B-row gather benchmark.
//!
//! Directly measures why `ti-engram` replaces Strata's `hy4_engram.cpp` `O_DIRECT` `pread`
//! syscall path with direct `MAP_SHARED` `fsdax` `mmap` loads on `/optane-pool`.

use std::ffi::{c_int, c_void, CString};
use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

pub const PAGE_SIZE: usize = 4096;
pub const ENGRAM_ROW_BYTES: usize = 100;

#[cfg(target_os = "linux")]
const O_RDONLY: c_int = 0;
#[cfg(target_os = "linux")]
const O_DIRECT: c_int = 0o40000;

#[cfg(target_os = "macos")]
const O_RDONLY: c_int = 0;
#[cfg(target_os = "macos")]
const F_NOCACHE: c_int = 48;

const PROT_READ: c_int = 0x1;
const MAP_SHARED: c_int = 0x1;
const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

extern "C" {
    fn open(path: *const std::ffi::c_char, oflag: c_int, ...) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn pread(fd: c_int, buf: *mut c_void, count: usize, offset: i64) -> isize;
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> c_int;
    fn free(ptr: *mut c_void);
    #[cfg(target_os = "macos")]
    fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
}

struct AlignedBuf {
    ptr: *mut u8,
}

unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    fn new_page_aligned(len: usize) -> io::Result<Self> {
        let alloc_len = len.max(PAGE_SIZE);
        let mut raw: *mut c_void = core::ptr::null_mut();
        let rc = unsafe { posix_memalign(&mut raw, PAGE_SIZE, alloc_len) };
        if rc != 0 || raw.is_null() {
            return Err(io::Error::from_raw_os_error(rc));
        }
        unsafe { core::ptr::write_bytes(raw as *mut u8, 0, alloc_len) };
        Ok(Self {
            ptr: raw as *mut u8,
        })
    }

    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe { free(self.ptr as *mut c_void) };
    }
}

struct MappedRegion {
    ptr: *const u8,
    len: usize,
    fd: c_int,
}

unsafe impl Send for MappedRegion {}
unsafe impl Sync for MappedRegion {}

impl MappedRegion {
    fn open_read_shared(path: &Path, len: usize) -> io::Result<Self> {
        let c_path = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "interior NUL in path"))?;
        let fd = unsafe { open(c_path.as_ptr(), O_RDONLY) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let ptr = unsafe { mmap(core::ptr::null_mut(), len, PROT_READ, MAP_SHARED, fd, 0) };
        if ptr == MAP_FAILED {
            let err = io::Error::last_os_error();
            unsafe { close(fd) };
            return Err(err);
        }
        Ok(Self {
            ptr: ptr as *const u8,
            len,
            fd,
        })
    }
}

impl Drop for MappedRegion {
    fn drop(&mut self) {
        unsafe {
            munmap(self.ptr as *mut c_void, self.len);
            close(self.fd);
        }
    }
}

struct DirectFd(c_int);

impl DirectFd {
    fn open(path: &Path) -> io::Result<(Self, bool)> {
        let c_path = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "interior NUL in path"))?;
        #[cfg(target_os = "linux")]
        {
            let fd = unsafe { open(c_path.as_ptr(), O_RDONLY | O_DIRECT) };
            if fd >= 0 {
                return Ok((Self(fd), true));
            }
            let fd_fallback = unsafe { open(c_path.as_ptr(), O_RDONLY) };
            if fd_fallback < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok((Self(fd_fallback), false))
        }
        #[cfg(target_os = "macos")]
        {
            let fd = unsafe { open(c_path.as_ptr(), O_RDONLY) };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            let rc = unsafe { fcntl(fd, F_NOCACHE, 1) };
            Ok((Self(fd), rc == 0))
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            let fd = unsafe { open(c_path.as_ptr(), O_RDONLY) };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok((Self(fd), false))
        }
    }
}

impl Drop for DirectFd {
    fn drop(&mut self) {
        unsafe { close(self.0) };
    }
}

#[derive(Clone, Copy, Debug)]
pub struct IoBenchSummary {
    pub direct_enabled: bool,
    pub pages_per_rep: usize,
    pub threads: usize,
    pub o_direct_4k_median_ms: f64,
    pub o_direct_4k_gbps: f64,
    pub mmap_4k_median_ms: f64,
    pub mmap_4k_gbps: f64,
    pub mmap_100b_median_ms: f64,
    pub mmap_100b_miops: f64,
    pub checksum_xor: u64,
}

/// Deterministic page/row offset table (64-bit SplitMix64 PRNG).
pub fn make_random_page_indices(total_pages: usize, count: usize, seed: u64) -> Vec<(usize, usize)> {
    let mut s = seed;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let page = (z as usize) % total_pages;
        let row_in_page = ((z >> 32) as usize) % 40;
        out.push((page, row_in_page * ENGRAM_ROW_BYTES));
    }
    out
}

/// Create a deterministic test backing file if missing or smaller than `size_bytes`.
pub fn ensure_test_file(path: &Path, size_bytes: usize) -> io::Result<()> {
    if let Ok(meta) = std::fs::metadata(path) {
        if meta.len() as usize >= size_bytes {
            return Ok(());
        }
    }
    let mut f: File = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(path)?;
    // Write 1 MiB deterministic chunks so Optane / disk blocks are actually allocated (no sparse holes).
    let chunk_bytes = 1024 * 1024;
    let mut buf = vec![0u8; chunk_bytes];
    let mut written = 0usize;
    let mut page_idx = 0u64;
    while written < size_bytes {
        let todo = (size_bytes - written).min(chunk_bytes);
        for off in (0..todo).step_by(PAGE_SIZE) {
            let tag = page_idx.wrapping_mul(0x517C_C1B7_2722_0A95).to_le_bytes();
            buf[off..off + 8].copy_from_slice(&tag);
            buf[off + PAGE_SIZE - 8..off + PAGE_SIZE].copy_from_slice(&tag);
            page_idx += 1;
        }
        f.write_all(&buf[..todo])?;
        written += todo;
    }
    f.sync_all()?;
    Ok(())
}

fn median_f64(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn run_pread_4k(
    fd: c_int,
    indices: &[(usize, usize)],
    threads: usize,
) -> io::Result<(f64, u64)> {
    let idx_arc = Arc::new(indices.to_vec());
    let cursor = Arc::new(AtomicUsize::new(0));
    let t0 = Instant::now();
    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let idx = Arc::clone(&idx_arc);
        let cur = Arc::clone(&cursor);
        handles.push(thread::spawn(move || -> io::Result<u64> {
            let mut buf = AlignedBuf::new_page_aligned(PAGE_SIZE)?;
            let mut xsum = 0u64;
            loop {
                let start = cur.fetch_add(64, Ordering::Relaxed);
                if start >= idx.len() {
                    break;
                }
                let end = (start + 64).min(idx.len());
                for &(page, row_off) in &idx[start..end] {
                    let off = (page * PAGE_SIZE) as i64;
                    let got = unsafe {
                        pread(fd, buf.as_mut_ptr() as *mut c_void, PAGE_SIZE, off)
                    };
                    if got != PAGE_SIZE as isize {
                        return Err(io::Error::last_os_error());
                    }
                    let word = unsafe {
                        core::ptr::read_unaligned(buf.ptr.add(row_off) as *const u64)
                    };
                    xsum ^= word;
                }
            }
            Ok(xsum)
        }));
    }
    let mut total_xor = 0u64;
    for h in handles {
        total_xor ^= h.join().expect("pread worker panicked")?;
    }
    Ok((t0.elapsed().as_secs_f64() * 1000.0, total_xor))
}

fn run_mmap_gather(
    region: &MappedRegion,
    indices: &[(usize, usize)],
    threads: usize,
    copy_bytes: usize,
) -> (f64, u64) {
    let base_addr = region.ptr as usize;
    let total_len = region.len;
    let cursor = AtomicUsize::new(0);
    let t0 = Instant::now();
    let total_xor = thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            handles.push(s.spawn(|| -> u64 {
                let mut scratch = vec![0u8; copy_bytes];
                let mut xsum = 0u64;
                let base = base_addr as *const u8;
                loop {
                    let start = cursor.fetch_add(64, Ordering::Relaxed);
                    if start >= indices.len() {
                        break;
                    }
                    let end = (start + 64).min(indices.len());
                    for &(page, row_off) in &indices[start..end] {
                        let byte_off = if copy_bytes == PAGE_SIZE {
                            page * PAGE_SIZE
                        } else {
                            page * PAGE_SIZE + row_off
                        };
                        debug_assert!(byte_off + copy_bytes <= total_len);
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                base.add(byte_off),
                                scratch.as_mut_ptr(),
                                copy_bytes,
                            );
                        }
                        let probe_off = if copy_bytes == PAGE_SIZE { row_off } else { 0 };
                        let word = unsafe {
                            core::ptr::read_unaligned(scratch.as_ptr().add(probe_off) as *const u64)
                        };
                        xsum ^= word;
                    }
                }
                xsum
            }));
        }
        let mut agg = 0u64;
        for h in handles {
            agg ^= h.join().expect("mmap worker panicked");
        }
        agg
    });
    (t0.elapsed().as_secs_f64() * 1000.0, total_xor)
}

/// Run the full `O_DIRECT pread` vs `MAP_SHARED mmap` benchmark (median of `reps`, default >= 6).
pub fn benchmark_optane_paths(
    path: &Path,
    file_bytes: usize,
    pages_per_rep: usize,
    threads: usize,
    reps: usize,
) -> io::Result<IoBenchSummary> {
    let file_pages = file_bytes / PAGE_SIZE;
    assert!(file_pages > 0);
    let indices = make_random_page_indices(file_pages, pages_per_rep, 0xCAFE_BABE_1234_5678);

    let (direct_fd, direct_enabled) = DirectFd::open(path)?;
    let region = MappedRegion::open_read_shared(path, file_bytes)?;

    // Warmup + checksum parity verification across all 3 access modes.
    let (_, x_pread) = run_pread_4k(direct_fd.0, &indices, threads)?;
    let (_, x_mmap4k) = run_mmap_gather(&region, &indices, threads, PAGE_SIZE);
    let (_, x_mmap100) = run_mmap_gather(&region, &indices, threads, ENGRAM_ROW_BYTES);
    if x_pread != x_mmap4k || x_pread != x_mmap100 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "checksum mismatch across IO modes: pread={x_pread:#x} mmap4k={x_mmap4k:#x} mmap100={x_mmap100:#x}"
            ),
        ));
    }

    let mut pread_ms = Vec::with_capacity(reps);
    let mut mmap4k_ms = Vec::with_capacity(reps);
    let mut mmap100_ms = Vec::with_capacity(reps);

    // Interleave arms per inference-optimisation-skill methodology to cancel thermal/clock drift.
    for _ in 0..reps {
        pread_ms.push(run_pread_4k(direct_fd.0, &indices, threads)?.0);
        mmap4k_ms.push(run_mmap_gather(&region, &indices, threads, PAGE_SIZE).0);
        mmap100_ms.push(run_mmap_gather(&region, &indices, threads, ENGRAM_ROW_BYTES).0);
    }

    let med_pread = median_f64(pread_ms);
    let med_mmap4k = median_f64(mmap4k_ms);
    let med_mmap100 = median_f64(mmap100_ms);
    let bytes_4k = (pages_per_rep * PAGE_SIZE) as f64;

    Ok(IoBenchSummary {
        direct_enabled,
        pages_per_rep,
        threads,
        o_direct_4k_median_ms: med_pread,
        o_direct_4k_gbps: (bytes_4k / 1e9) / (med_pread * 1e-3),
        mmap_4k_median_ms: med_mmap4k,
        mmap_4k_gbps: (bytes_4k / 1e9) / (med_mmap4k * 1e-3),
        mmap_100b_median_ms: med_mmap100,
        mmap_100b_miops: (pages_per_rep as f64 / 1e6) / (med_mmap100 * 1e-3),
        checksum_xor: x_pread,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mmap_and_direct_pread_match_checksums_on_temp_file() {
        let mut path = std::env::temp_dir();
        path.push(format!("ti_roofline_io_test_{}.bin", std::process::id()));
        let size = 4 * 1024 * 1024; // 4 MiB smoke test
        ensure_test_file(&path, size).expect("create temp test file");
        let res = benchmark_optane_paths(&path, size, 256, 2, 3);
        let _ = std::fs::remove_file(&path);
        let summary = res.expect("io benchmark should succeed");
        assert_eq!(summary.pages_per_rep, 256);
        assert!(summary.o_direct_4k_gbps > 0.0);
        assert!(summary.mmap_4k_gbps > 0.0);
        assert!(summary.mmap_100b_miops > 0.0);
    }
}
