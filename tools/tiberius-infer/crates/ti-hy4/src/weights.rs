//! Zero-copy `.strata` Section-1 trunk tensor loader, `RowPool`, and `F32`/`Q8_ROW`/`S_K` GEMM.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use ti_cpu::{
    dequant_sk_row, detect_physical_cores, quantize_dyn_act_row, rows_gemm_dyn_dispatch,
    DynActRow, Hy4ExpertArena, SkCode,
};
use ti_format::{Hy4Manifest, StrataFile, TrunkTensor, WeightFormat};

/// Wrapper allowing disjoint row slices of `&mut [f32]` to be written safely across `RowPool` workers.
#[derive(Clone, Copy)]
struct MutF32Ptr(*mut f32);
unsafe impl Send for MutF32Ptr {}
unsafe impl Sync for MutF32Ptr {}

trait RowTask: Sync {
    fn run(&self, r0: usize, r1: usize);
}

impl<F: Fn(usize, usize) + Sync> RowTask for F {
    fn run(&self, r0: usize, r1: usize) {
        self(r0, r1);
    }
}

struct RowPoolShared {
    mu: Mutex<()>,
    cv_work: Condvar,
    cv_done: Condvar,
    gen: AtomicU64,
    stop: AtomicBool,
    task_ptr: AtomicPtr<()>,
    task_vtable: AtomicPtr<()>,
    nrows: AtomicUsize,
    active_workers: AtomicUsize,
    done_workers: AtomicUsize,
    n_threads: usize,
}

/// Persistent physical-core pinned fork-join pool for trunk matrix row parallelism.
pub struct RowPool {
    shared: Arc<RowPoolShared>,
    threads: Vec<JoinHandle<()>>,
    exec_mu: Mutex<()>,
}

impl Drop for RowPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        {
            let _lk = self.shared.mu.lock().unwrap();
            self.shared.cv_work.notify_all();
        }
        for h in self.threads.drain(..) {
            let _ = h.join();
        }
    }
}

impl RowPool {
    pub fn new(requested_threads: usize) -> Self {
        let n_threads = requested_threads.max(1);
        let phys = detect_physical_cores();
        let shared = Arc::new(RowPoolShared {
            mu: Mutex::new(()),
            cv_work: Condvar::new(),
            cv_done: Condvar::new(),
            gen: AtomicU64::new(0),
            stop: AtomicBool::new(false),
            task_ptr: AtomicPtr::new(core::ptr::null_mut()),
            task_vtable: AtomicPtr::new(core::ptr::null_mut()),
            nrows: AtomicUsize::new(0),
            active_workers: AtomicUsize::new(0),
            done_workers: AtomicUsize::new(0),
            n_threads,
        });

        let mut threads = Vec::new();
        if n_threads > 1 {
            for tid in 0..n_threads {
                let sh = Arc::clone(&shared);
                let pin_cpu = phys.get(tid).copied();
                threads.push(thread::spawn(move || {
                    #[cfg(target_os = "linux")]
                    if let Some(cpu) = pin_cpu {
                        pin_thread_linux(cpu);
                    }
                    #[cfg(not(target_os = "linux"))]
                    let _ = pin_cpu;
                    row_worker_loop(tid, &sh);
                }));
            }
        }
        Self {
            shared,
            threads,
            exec_mu: Mutex::new(()),
        }
    }

    pub fn n_threads(&self) -> usize {
        self.shared.n_threads
    }

    /// Execute `f(r0, r1)` partitioned cleanly across `0..nrows`.
    pub fn par_rows<F: Fn(usize, usize) + Sync>(&self, nrows: usize, f: F) {
        if nrows == 0 {
            return;
        }
        let nt = self.shared.n_threads.min(nrows);
        if nt <= 1 || self.threads.is_empty() {
            f(0, nrows);
            return;
        }
        let _exec_guard = self.exec_mu.lock().unwrap();
        let trait_obj: &dyn RowTask = &f;
        let (data_ptr, vtable_ptr): (*mut (), *mut ()) = unsafe { core::mem::transmute(trait_obj) };

        let sh = &self.shared;
        sh.task_ptr.store(data_ptr, Ordering::Relaxed);
        sh.task_vtable.store(vtable_ptr, Ordering::Relaxed);
        sh.nrows.store(nrows, Ordering::Relaxed);
        sh.active_workers.store(nt, Ordering::Relaxed);
        sh.done_workers.store(0, Ordering::Release);

        let next_gen = sh.gen.load(Ordering::Relaxed) + 1;
        {
            let _lk = sh.mu.lock().unwrap();
            sh.gen.store(next_gen, Ordering::Release);
            sh.cv_work.notify_all();
        }

        let mut spins = 0u32;
        while sh.done_workers.load(Ordering::Acquire) < sh.n_threads {
            core::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if spins >= 16_384 {
                let mut lk = sh.mu.lock().unwrap();
                while sh.done_workers.load(Ordering::Acquire) < sh.n_threads {
                    lk = sh.cv_done.wait(lk).unwrap();
                }
                break;
            }
        }
    }
}

fn row_worker_loop(tid: usize, sh: &RowPoolShared) {
    let mut seen = 0u64;
    loop {
        let mut spins = 0u32;
        while sh.gen.load(Ordering::Acquire) == seen && !sh.stop.load(Ordering::Acquire) {
            core::hint::spin_loop();
            spins += 1;
            if spins >= 8192 {
                let mut lk = sh.mu.lock().unwrap();
                while sh.gen.load(Ordering::Acquire) == seen && !sh.stop.load(Ordering::Acquire) {
                    lk = sh.cv_work.wait(lk).unwrap();
                }
                break;
            }
        }
        if sh.stop.load(Ordering::Acquire) {
            return;
        }
        seen = sh.gen.load(Ordering::Acquire);

        let nt = sh.active_workers.load(Ordering::Acquire);
        let nrows = sh.nrows.load(Ordering::Acquire);
        if tid < nt && nrows > 0 {
            let r0 = (nrows * tid) / nt;
            let r1 = (nrows * (tid + 1)) / nt;
            if r0 < r1 {
                let d = sh.task_ptr.load(Ordering::Acquire);
                let vt = sh.task_vtable.load(Ordering::Acquire);
                let trait_obj: &dyn RowTask = unsafe { core::mem::transmute((d, vt)) };
                trait_obj.run(r0, r1);
            }
        }
        if sh.done_workers.fetch_add(1, Ordering::AcqRel) == sh.n_threads - 1 {
            let _lk = sh.mu.lock().unwrap();
            sh.cv_done.notify_all();
        }
    }
}

#[cfg(target_os = "linux")]
fn pin_thread_linux(cpu: usize) {
    #[repr(C)]
    struct CpuSet([u64; 16]);
    extern "C" {
        fn pthread_self() -> usize;
        fn pthread_setaffinity_np(thread: usize, cpusetsize: usize, cpuset: *const CpuSet) -> i32;
    }
    if cpu < 1024 {
        let mut set = CpuSet([0u64; 16]);
        set.0[cpu / 64] |= 1u64 << (cpu % 64);
        unsafe {
            pthread_setaffinity_np(pthread_self(), core::mem::size_of::<CpuSet>(), &set);
        }
    }
}

/// Trunk + MoE weights loaded from `Hy4-Flash-SQ-*.strata`.
pub struct Hy4Weights {
    pub sf: StrataFile,
    pub manifest: Hy4Manifest,
    pub arena: Hy4ExpertArena,
    pub pool: RowPool,
    s1_off: u64,
}

impl Hy4Weights {
    pub fn open(
        strata_path: &Path,
        mmap_experts: bool,
        max_layers: Option<usize>,
        threads: usize,
    ) -> Result<Self, String> {
        let sf = StrataFile::open(strata_path)?;
        let manifest = sf.parse_hy4_manifest(false)?;
        let s1_off = sf.header().sections[1].file_offset;
        let arena = if mmap_experts {
            Hy4ExpertArena::mmap_strata(strata_path, max_layers)?
        } else {
            Hy4ExpertArena::load_strata(strata_path, max_layers)?
        };
        let pool = RowPool::new(threads);
        Ok(Self {
            sf,
            manifest,
            arena,
            pool,
            s1_off,
        })
    }

    #[inline]
    pub fn cfg(&self) -> &ti_format::Hy4Config {
        &self.manifest.config
    }

    #[inline]
    pub fn trunk_tensor(&self, name: &str) -> Result<(&TrunkTensor, &[u8]), String> {
        let tt = self
            .manifest
            .trunk_tensors
            .get(name)
            .ok_or_else(|| format!("missing trunk tensor '{name}'"))?;
        let slice = self.sf.mmap().slice(self.s1_off + tt.offset, tt.bytes as usize)?;
        Ok((tt, slice))
    }

    pub fn read_f32_vec(&self, name: &str) -> Result<Vec<f32>, String> {
        let (tt, raw) = self.trunk_tensor(name)?;
        if tt.format != WeightFormat::F32 {
            return Err(format!("tensor '{name}' is {:?}, expected F32", tt.format));
        }
        let n = raw.len() / 4;
        let mut out = Vec::with_capacity(n);
        for c in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Ok(out)
    }

    pub fn embed_tokens(&self, tokens: &[i32], out_4stream: &mut [f32]) -> Result<(), String> {
        let cfg = self.cfg();
        let hid = cfg.hidden;
        let nhc = cfg.hc_mult;
        assert_eq!(out_4stream.len(), tokens.len() * nhc * hid);
        let (tt, raw) = self.trunk_tensor("model.embed_tokens.weight")?;
        let code = weight_fmt_to_sk(tt.format)?;
        let row_bytes = (hid / 256) * code.superblock_bytes();
        let mut row_buf = vec![0.0f32; hid];
        for (t, &tok) in tokens.iter().enumerate() {
            if tok < 0 || (tok as usize) >= cfg.vocab {
                return Err(format!("token id {tok} out of vocab range 0..{}", cfg.vocab));
            }
            let r = tok as usize;
            let src = &raw[r * row_bytes..(r + 1) * row_bytes];
            dequant_sk_row(src, code, &mut row_buf);
            for h in 0..nhc {
                let dst_off = (t * nhc + h) * hid;
                out_4stream[dst_off..dst_off + hid].copy_from_slice(&row_buf);
            }
        }
        Ok(())
    }

    /// Quantize `[M, K]` float32 activations once for reuse across multiple projections with the same input.
    pub fn prepare_dyn_act(&self, x: &[f32], t: usize, k: usize, hi: bool) -> Vec<DynActRow> {
        assert_eq!(x.len(), t * k);
        let mut out = Vec::with_capacity(t);
        for ti in 0..t {
            let mut row = DynActRow::new(k);
            quantize_dyn_act_row(&x[ti * k..(ti + 1) * k], hi, &mut row);
            out.push(row);
        }
        out
    }

    /// Dequantize an `S_K` or `F32` matrix `[N, K]` into `f32` (used for `kv_b_proj` head absorption).
    pub fn dequant_matrix_f32(&self, name: &str) -> Result<(usize, usize, Vec<f32>), String> {
        let (tt, raw) = self.trunk_tensor(name)?;
        if tt.shape.len() != 2 {
            return Err(format!("expected 2D shape for '{name}', got {:?}", tt.shape));
        }
        let n = tt.shape[0] as usize;
        let k = tt.shape[1] as usize;
        if tt.format == WeightFormat::F32 {
            return Ok((n, k, self.read_f32_vec(name)?));
        }
        let code = weight_fmt_to_sk(tt.format)?;
        let rbytes = (k / 256) * code.superblock_bytes();
        let mut out = vec![0.0f32; n * k];
        for r in 0..n {
            dequant_sk_row(&raw[r * rbytes..(r + 1) * rbytes], code, &mut out[r * k..(r + 1) * k]);
        }
        Ok((n, k, out))
    }

    /// Compute `Y[M, N] = X[M, K] @ W[N, K]^T` supporting `S_K`, `F32`, and `Q8_ROW`.
    pub fn linear(
        &self,
        name: &str,
        x_f32: &[f32],
        x_dyn: Option<&[DynActRow]>,
        t: usize,
        out: &mut [f32],
        hi: bool,
    ) -> Result<(), String> {
        let (tt, raw) = self.trunk_tensor(name)?;
        if tt.shape.len() != 2 {
            return Err(format!("expected 2D tensor '{name}', got {:?}", tt.shape));
        }
        let n = tt.shape[0] as usize;
        let k = tt.shape[1] as usize;
        assert_eq!(x_f32.len(), t * k, "input shape mismatch on '{name}'");
        assert_eq!(out.len(), t * n, "output shape mismatch on '{name}'");
        if t == 0 || n == 0 {
            return Ok(());
        }
        let out_ptr = MutF32Ptr(out.as_mut_ptr());

        match tt.format {
            WeightFormat::F32 => {
                self.pool.par_rows(n, |r0, r1| {
                    let out_p = out_ptr;
                    for ti in 0..t {
                        let xr = &x_f32[ti * k..(ti + 1) * k];
                        for r in r0..r1 {
                            let row_bytes = &raw[r * k * 4..(r + 1) * k * 4];
                            let v = dot_f32_le_bytes(row_bytes, xr);
                            unsafe { *out_p.0.add(ti * n + r) = v };
                        }
                    }
                });
            }
            WeightFormat::Q8Row => {
                // Q8_ROW layout: [N * f32 scales] at 0..4*N, followed by [N * K * i8] at 4*N..4*N + N*K
                let scales_bytes = n * 4;
                if raw.len() < scales_bytes + n * k {
                    return Err(format!("Q8_ROW '{name}' truncated: {}", raw.len()));
                }
                self.pool.par_rows(n, |r0, r1| {
                    let out_p = out_ptr;
                    for ti in 0..t {
                        let xr = &x_f32[ti * k..(ti + 1) * k];
                        for r in r0..r1 {
                            let sc = f32::from_le_bytes([
                                raw[r * 4],
                                raw[r * 4 + 1],
                                raw[r * 4 + 2],
                                raw[r * 4 + 3],
                            ]);
                            let qs = &raw[scales_bytes + r * k..scales_bytes + (r + 1) * k];
                            let mut acc = 0.0f32;
                            for (&q, &xv) in qs.iter().zip(xr.iter()) {
                                acc += ((q as i8) as f32) * xv;
                            }
                            unsafe { *out_p.0.add(ti * n + r) = acc * sc };
                        }
                    }
                });
            }
            other => {
                let code = weight_fmt_to_sk(other)?;
                assert_eq!(k % 256, 0, "S_K tensor '{name}' width {k} not multiple of 256");
                let n_sb = k / 256;
                let rbytes = n_sb * code.superblock_bytes();
                let owned_dyn;
                let xs: &[DynActRow] = if let Some(d) = x_dyn {
                    assert_eq!(d.len(), t);
                    assert_eq!(d[0].n_sb, n_sb);
                    d
                } else {
                    owned_dyn = self.prepare_dyn_act(x_f32, t, k, hi);
                    &owned_dyn
                };
                self.pool.par_rows(n, |r0, r1| {
                    let out_p = out_ptr;
                    let nrows = r1 - r0;
                    let w_slice = &raw[r0 * rbytes..r1 * rbytes];
                    let out_slice = unsafe {
                        core::slice::from_raw_parts_mut(out_p.0.add(r0), (t - 1) * n + nrows)
                    };
                    rows_gemm_dyn_dispatch(code, n_sb, w_slice, nrows, n, xs, out_slice, hi, 2);
                });
            }
        }
        Ok(())
    }
}

#[inline]
pub fn weight_fmt_to_sk(fmt: WeightFormat) -> Result<SkCode, String> {
    match fmt {
        WeightFormat::S1_25 => Ok(SkCode::S1_25),
        WeightFormat::S1_5 => Ok(SkCode::S1_5),
        WeightFormat::S2K => Ok(SkCode::S2K),
        WeightFormat::S3K => Ok(SkCode::S3K),
        WeightFormat::S4K => Ok(SkCode::S4K),
        WeightFormat::S5K => Ok(SkCode::S5K),
        WeightFormat::S6K => Ok(SkCode::S6K),
        WeightFormat::S8K => Ok(SkCode::S8K),
        other => Err(format!("weight format {:?} is not S_K", other)),
    }
}

#[inline]
fn dot_f32_le_bytes(w_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if ti_cpu::has_cascadelake_vnni() {
            return unsafe { dot_f32_bytes_avx512(w_bytes, x) };
        }
    }
    let mut acc = 0.0f32;
    for (c, &xv) in w_bytes.chunks_exact(4).zip(x.iter()) {
        let wv = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        acc += wv * xv;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_f32_bytes_avx512(w_bytes: &[u8], x: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    let n = x.len();
    let wp = w_bytes.as_ptr();
    let xp = x.as_ptr();
    let mut acc = _mm512_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        let wv = _mm512_loadu_ps(wp.add(i * 4) as *const f32);
        let xv = _mm512_loadu_ps(xp.add(i));
        acc = _mm512_fmadd_ps(wv, xv, acc);
        i += 16;
    }
    let mut sum = _mm512_reduce_add_ps(acc);
    while i < n {
        let c = core::slice::from_raw_parts(wp.add(i * 4), 4);
        let wv = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        sum += wv * *xp.add(i);
        i += 1;
    }
    sum
}
