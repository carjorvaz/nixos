//! CPU micro-benchmark & real-shard parity verifier for `DeepSeek-V4.1-Flash IQ2_XXS`
//! (`IQ1_M`, `IQ2_XXS`, `IQ2_XS` raw & compact `_R4`, 12-thread pool, and `fsdax` Optane Engram gather).

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use ti_dsv41::config::Dsv41Config;
#[cfg(target_os = "linux")]
use ti_dsv41::cpu_iq::repack_r4::mbind_prefer_node0;
use ti_dsv41::cpu_iq::repack_r4::{
    r4_matrix_bytes, r4_matrix_bytes_ext, r4_n_groups, repack_matrix_r4_range,
    repack_matrix_r4_range_ext, AlignedR4Buf,
};
use ti_dsv41::cpu_iq::{
    active_isa_label, matmul_r4_packed_ptr, matmul_r4_packed_ptr_ext, matmul_rows_mt,
    matmul_rows_mt_ptr, matmul_rows_packed_ptr, Dsv41CpuPool,
};
use ti_dsv41::engram::{engram_hash_sequence, gather_engram_rows_f32};
use ti_dsv41::moe::CpuMoeExperts;
use ti_dsv41::quants::{
    dequantize_row_iq1_m, dequantize_row_iq2_xs, dequantize_row_iq2_xxs, dequantize_row_iq4_nl,
    dequantize_row_q5_k, dequantize_row_q8_0, dot_iq1_m_q8_k_scalar, dot_iq2_xs_q8_k_scalar,
    dot_iq2_xxs_q8_k_scalar, quantize_row_q8_k, BlockQ8K, QK4_NL, QK8_0, QK_K,
};
use ti_format::gguf::{GgmlType, GgufModel};

/// Zone-A (`<128 GiB` PA) 2 MiB THP slab allocator for noise-free cold DDR4 benchmarking on `tiberius`.
struct ZoneABuf {
    #[cfg(target_os = "linux")]
    raw_ptr: *mut u8,
    #[cfg(target_os = "linux")]
    raw_len: usize,
    ptr: *mut u8,
    #[cfg(not(target_os = "linux"))]
    layout: std::alloc::Layout,
    pub zone_b_pct: f64,
}

unsafe impl Send for ZoneABuf {}
unsafe impl Sync for ZoneABuf {}

impl ZoneABuf {
    #[cfg(target_os = "linux")]
    fn alloc(len: usize) -> Self {
        use std::ffi::c_void;
        const PROT_READ: i32 = 1;
        const PROT_WRITE: i32 = 2;
        const MAP_PRIVATE: i32 = 0x02;
        const MAP_ANONYMOUS: i32 = 0x20;
        const MADV_HUGEPAGE: i32 = 14;
        const PAGE: usize = 4096;
        const THP: usize = 2 * 1024 * 1024;

        extern "C" {
            fn mmap(addr: *mut c_void, length: usize, prot: i32, flags: i32, fd: i32, off: isize) -> *mut c_void;
            fn munmap(addr: *mut c_void, length: usize) -> i32;
            fn madvise(addr: *mut c_void, length: usize, advice: i32) -> i32;
        }

        fn pct_gt128(ptr: *const u8, sz: usize) -> f64 {
            use std::os::unix::fs::FileExt;
            let Ok(f) = std::fs::File::open("/proc/self/pagemap") else {
                return 0.0;
            };
            let np = sz / PAGE;
            let step = if np > 2048 { np / 2048 } else { 1 };
            let vb = (ptr as usize) / PAGE;
            let mut cnt = 0usize;
            let mut gt = 0usize;
            let mut buf = [0u8; 8];
            let mut i = 0usize;
            while i < np {
                if f.read_exact_at(&mut buf, ((vb + i) * 8) as u64).is_ok() {
                    let e = u64::from_le_bytes(buf);
                    if (e & (1u64 << 63)) != 0 {
                        let pa = (e & ((1u64 << 55) - 1)) * (PAGE as u64);
                        if pa >= (128u64 << 30) {
                            gt += 1;
                        }
                        cnt += 1;
                    }
                }
                i += step;
            }
            if cnt == 0 { 0.0 } else { 100.0 * (gt as f64) / (cnt as f64) }
        }

        let aligned_len = (len + THP - 1) & !(THP - 1);
        let raw_len = aligned_len + THP;
        let map_failed = (!0usize) as *mut c_void;
        let mut decoys: Vec<*mut c_void> = Vec::new();
        let mut best: Option<(*mut c_void, *mut u8, f64)> = None;

        for _ in 0..48 {
            let p = unsafe {
                mmap(
                    core::ptr::null_mut(),
                    raw_len,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if p.is_null() || p == map_failed {
                break;
            }
            let aligned = (((p as usize) + THP - 1) & !(THP - 1)) as *mut u8;
            unsafe {
                let _ = madvise(aligned as *mut c_void, aligned_len, MADV_HUGEPAGE);
                let _ = mbind_prefer_node0(aligned, aligned_len);
                core::ptr::write_bytes(aligned, 0x35, aligned_len);
            }
            let pct = pct_gt128(aligned, aligned_len);
            if pct < 2.0 {
                best = Some((p, aligned, pct));
                break;
            }
            if best.map_or(true, |(_, _, bp)| pct < bp) {
                if let Some((old, _, _)) = best.replace((p, aligned, pct)) {
                    decoys.push(old);
                }
            } else {
                decoys.push(p);
            }
        }
        for d in decoys {
            unsafe {
                let _ = munmap(d, raw_len);
            }
        }
        let (raw_ptr, ptr, zone_b_pct) = best.expect("ZoneABuf mmap failed");
        Self {
            raw_ptr: raw_ptr as *mut u8,
            raw_len,
            ptr,
            zone_b_pct,
        }
    }

    #[cfg(not(target_os = "linux"))]
    fn alloc(len: usize) -> Self {
        let alloc_len = len.max(64);
        let layout = std::alloc::Layout::from_size_align(alloc_len, 64).unwrap();
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null());
        Self {
            ptr,
            layout,
            zone_b_pct: 0.0,
        }
    }

    #[inline]
    fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }
}

impl Drop for ZoneABuf {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        unsafe {
            extern "C" {
                fn munmap(addr: *mut std::ffi::c_void, length: usize) -> i32;
            }
            let _ = munmap(self.raw_ptr as *mut std::ffi::c_void, self.raw_len);
        }
        #[cfg(not(target_os = "linux"))]
        unsafe {
            std::alloc::dealloc(self.ptr, self.layout);
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let r4_only = args.iter().any(|a| a == "--r4-only");
    let model_path = args
        .iter()
        .skip(1)
        .find(|a| !a.starts_with("--"))
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(
                "/data/models/dsv41-iq2xxs/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf",
            )
        });
    let dump_path = args
        .windows(2)
        .find(|w| w[0] == "--dump-dequant")
        .map(|w| PathBuf::from(&w[1]));
    let t0 = Instant::now();
    let m = GgufModel::open(&model_path)?;
    let cfg = Dsv41Config::from_gguf(&m)?;
    println!(
        "Loaded {} ({} shards, {} tensors) in {:.2}s; isa={}",
        model_path.display(),
        m.shards.len(),
        m.tensors.len(),
        t0.elapsed().as_secs_f64(),
        active_isa_label()
    );

    // Find one layer for each quant format among routed experts.
    let mut pick: [(GgmlType, Option<(usize, String)>); 3] = [
        (GgmlType::IQ1_M, None),
        (GgmlType::IQ2_XXS, None),
        (GgmlType::IQ2_XS, None),
    ];
    for il in 0..cfg.block_count {
        let name = format!("blk.{il}.ffn_gate_exps.weight");
        let info = m.tensor_info(&name).unwrap();
        for p in &mut pick {
            if p.0 == info.ggml_type && p.1.is_none() {
                p.1 = Some((il, name.clone()));
            }
        }
    }

    let pool = Dsv41CpuPool::global(12);
    // Spin up all 12 physical cores and wake CPU P-states before first micro-benchmark.
    pool.parallel_for(12, &0usize, |_, _| {
        let mut x = 1.0f64;
        for _ in 0..200_000 {
            x = std::hint::black_box(x * 1.000001 + 0.000001);
        }
    });
    let n_embd = cfg.n_embd;
    let n_ff = cfg.n_ff_exp;
    let nb = n_embd / QK_K;

    let mut q_toks = vec![vec![BlockQ8K::default(); nb]; 16];
    for t in 0..16 {
        let mut x = vec![0.0f32; n_embd];
        for (i, v) in x.iter_mut().enumerate() {
            *v = (((i * 13 + t * 7) as f32) * 0.031).sin() * 1.1;
        }
        quantize_row_q8_k(&x, &mut q_toks[t]);
    }

    if !r4_only {
        for (ty, found) in &pick {
            let Some((il, name)) = found else { continue };
            let exp_bytes = m.tensor_bytes(name).unwrap();
            let rb = ty.nbytes(n_embd)?;
            let mat_bytes_len = n_ff * rb;
            // Take expert 17
            let src = &exp_bytes[17 * mat_bytes_len..18 * mat_bytes_len];
            // Materialize in anonymous RAM once to benchmark pure DDR4 bandwidth (avoiding cold file fault noise).
            let mat = src.to_vec();

            // Verify parity against scalar reference on first 16 rows
            let mut check_out = vec![0.0f32; n_ff];
            let y1 = [q_toks[0].as_slice()];
            matmul_rows_mt(*ty, &mat, rb, 0, 16, &y1, &mut check_out, n_ff);
            let mut max_err = 0.0f32;
            for r in 0..16 {
                let row = &mat[r * rb..(r + 1) * rb];
                let s = match ty {
                    GgmlType::IQ1_M => dot_iq1_m_q8_k_scalar(row, y1[0]),
                    GgmlType::IQ2_XXS => dot_iq2_xxs_q8_k_scalar(row, y1[0]),
                    GgmlType::IQ2_XS => dot_iq2_xs_q8_k_scalar(row, y1[0]),
                    _ => unreachable!(),
                };
                max_err = max_err.max((check_out[r] - s).abs());
            }
            assert!(max_err < 1e-3, "parity mismatch on {ty:?}: {max_err}");

            for m_tok in [1usize, 2, 4, 8] {
                let ys: Vec<&[BlockQ8K]> = q_toks[..m_tok].iter().map(|v| v.as_slice()).collect();
                let mut out = vec![0.0f32; m_tok * n_ff];
                const RB: usize = 64;
                let n_chunks = (n_ff + RB - 1) / RB;
                struct Ctx<'a> {
                    ty: GgmlType,
                    mat: &'a [u8],
                    rb: usize,
                    n_ff: usize,
                    ys: &'a [&'a [BlockQ8K]],
                    out_ptr: usize,
                }
                let ctx = Ctx {
                    ty: *ty,
                    mat: &mat,
                    rb,
                    n_ff,
                    ys: &ys,
                    out_ptr: out.as_mut_ptr() as usize,
                };
                let run_once = || {
                    pool.parallel_for(n_chunks, &ctx, |c, ci| {
                        let r0 = ci * RB;
                        let r1 = (r0 + RB).min(c.n_ff);
                        unsafe {
                            matmul_rows_mt_ptr(
                                c.ty,
                                c.mat,
                                c.rb,
                                r0,
                                r1,
                                c.ys,
                                c.out_ptr as *mut f32,
                                c.n_ff,
                            );
                        }
                    });
                };
                for _ in 0..40 {
                    run_once();
                }
                let reps = 80;
                let st = Instant::now();
                for _ in 0..reps {
                    run_once();
                }
                let dt = st.elapsed().as_secs_f64();
                let us_per_mat = (dt * 1e6) / (reps as f64);
                let gbps = ((mat.len() as f64) * (reps as f64)) / dt / 1e9;
                let est_expert_us = us_per_mat * 3.16;
                println!(
                    "layer={il:2} {ty:?} M={m_tok}: max_err={max_err:.2e} mat_us={us_per_mat:6.1} bw={gbps:5.2} GB/s est_full_exp={est_expert_us:6.1} us"
                );
            }
        }
    }

    // =========================================================================
    // Compact `_R4` Real-Shard Parity Verification + Cold DDR4 Zone-A M=1..8 A/B
    // =========================================================================
    println!("\n=== COMPACT `_R4` REAL-SHARD PARITY & COLD DDR4 ZONE-A BENCHMARK (48 exps >> L3, 12C) ===");
    for (ty, found) in [
        (GgmlType::IQ1_M, "blk.0.ffn_gate_exps.weight"),
        (GgmlType::IQ2_XXS, "blk.10.ffn_gate_exps.weight"),
        (GgmlType::IQ2_XS, "blk.17.ffn_gate_exps.weight"),
    ] {
        let exp_bytes = m.tensor_bytes(found).unwrap();
        let rb = ty.nbytes(n_embd)?;
        let raw_mat_len = n_ff * rb;
        let r4_mat_len = r4_matrix_bytes(ty, n_ff, nb).unwrap();

        // 1) Real-shard parity on expert 17 across M = 1, 2, 3, 4, 6, 8 and non-multiple-of-4 slices
        let src_e17 = &exp_bytes[17 * raw_mat_len..18 * raw_mat_len];
        let r4_e17 = AlignedR4Buf::from_raw(ty, src_e17, n_ff, nb);
        let mut worst_err = 0.0f32;
        for m_tok in [1usize, 2, 3, 4, 6, 8] {
            let mut packed = vec![BlockQ8K::default(); nb * m_tok];
            for i in 0..nb {
                for t in 0..m_tok {
                    packed[i * m_tok + t] = q_toks[t][i];
                }
            }
            let mut out_r4 = vec![0.0f32; m_tok * n_ff];
            unsafe {
                matmul_r4_packed_ptr(
                    ty,
                    r4_e17.as_ptr(),
                    nb,
                    0,
                    29, // non-multiple-of-4 row range
                    packed.as_ptr(),
                    m_tok,
                    out_r4.as_mut_ptr(),
                    n_ff,
                );
            }
            for t in 0..m_tok {
                for r in 0..29 {
                    let row = &src_e17[r * rb..(r + 1) * rb];
                    let sc = match ty {
                        GgmlType::IQ1_M => dot_iq1_m_q8_k_scalar(row, &q_toks[t]),
                        GgmlType::IQ2_XXS => dot_iq2_xxs_q8_k_scalar(row, &q_toks[t]),
                        GgmlType::IQ2_XS => dot_iq2_xs_q8_k_scalar(row, &q_toks[t]),
                        _ => unreachable!(),
                    };
                    let err = (out_r4[t * n_ff + r] - sc).abs();
                    worst_err = worst_err.max(err);
                    assert!(
                        err < 1e-4,
                        "real-shard _R4 parity mismatch on {ty:?} M={m_tok} t={t} r={r}: got {} vs scalar {sc} (err={err:.2e})",
                        out_r4[t * n_ff + r]
                    );
                }
            }
        }
        let bloat_pct = 100.0 * ((r4_mat_len as f64) / (raw_mat_len as f64) - 1.0);
        println!(
            "\n[{ty:?}] {found} parity PASS across M=1,2,3,4,6,8 (non-mult4 29r): max_err={worst_err:.2e}  size={raw_mat_len} -> {r4_mat_len} B ({bloat_pct:+.2}%)"
        );

        // 2) Cold DDR4 Zone-A A/B slab (`48` experts ~ 125-172 MiB >> 24.75 MiB L3)
        let n_exps = 48usize;
        let mut raw_za = ZoneABuf::alloc(n_exps * raw_mat_len);
        let mut r4_za = ZoneABuf::alloc(n_exps * r4_mat_len);
        unsafe {
            core::ptr::copy_nonoverlapping(
                exp_bytes.as_ptr(),
                raw_za.as_mut_ptr(),
                n_exps * raw_mat_len,
            );
        }
        // Time parallel repack of 1 expert across 12C, then repack all 48 experts into r4_za
        let ng_ff = r4_n_groups(n_ff);
        let t_rp = Instant::now();
        {
            struct RpCtx {
                ty: GgmlType,
                raw_ptr: usize,
                raw_len: usize,
                r4_ptr: usize,
                n_ff: usize,
                nb: usize,
                ng: usize,
            }
            let rctx = RpCtx {
                ty,
                raw_ptr: raw_za.as_ptr() as usize,
                raw_len: raw_mat_len,
                r4_ptr: r4_za.as_mut_ptr() as usize,
                n_ff,
                nb,
                ng: ng_ff,
            };
            const RG_STEP: usize = 16;
            let n_rg_chunks = (ng_ff + RG_STEP - 1) / RG_STEP;
            pool.parallel_for(n_rg_chunks, &rctx, |c, ci| unsafe {
                let rg0 = ci * RG_STEP;
                let rg1 = (rg0 + RG_STEP).min(c.ng);
                let raw = core::slice::from_raw_parts(c.raw_ptr as *const u8, c.raw_len);
                repack_matrix_r4_range(c.ty, raw, c.n_ff, c.nb, c.r4_ptr as *mut u8, rg0, rg1);
            });
        }
        let rp_one_us = t_rp.elapsed().as_secs_f64() * 1e6;
        // Repack remaining 47 experts in parallel
        {
            struct RpAllCtx {
                ty: GgmlType,
                raw_base: usize,
                r4_base: usize,
                raw_len: usize,
                r4_len: usize,
                n_ff: usize,
                nb: usize,
                ng: usize,
            }
            let actx = RpAllCtx {
                ty,
                raw_base: raw_za.as_ptr() as usize,
                r4_base: r4_za.as_mut_ptr() as usize,
                raw_len: raw_mat_len,
                r4_len: r4_mat_len,
                n_ff,
                nb,
                ng: ng_ff,
            };
            pool.parallel_for(n_exps - 1, &actx, |c, idx| unsafe {
                let e = idx + 1;
                let raw = core::slice::from_raw_parts(
                    (c.raw_base as *const u8).add(e * c.raw_len),
                    c.raw_len,
                );
                let dst = (c.r4_base as *mut u8).add(e * c.r4_len);
                repack_matrix_r4_range(c.ty, raw, c.n_ff, c.nb, dst, 0, c.ng);
            });
        }
        println!(
            "  Zone-A slabs: raw={} MiB (zoneB={:.1}%), r4={} MiB (zoneB={:.1}%), 12C repack_1mat={:.0} us",
            (n_exps * raw_mat_len) >> 20,
            raw_za.zone_b_pct,
            (n_exps * r4_mat_len) >> 20,
            r4_za.zone_b_pct,
            rp_one_us
        );

        let n_threads = pool.n_threads();
        for m_tok in [1usize, 2, 3, 4, 6, 8] {
            let mut packed = vec![BlockQ8K::default(); nb * m_tok];
            for i in 0..nb {
                for t in 0..m_tok {
                    packed[i * m_tok + t] = q_toks[t][i];
                }
            }
            let mut out = vec![0.0f32; m_tok * n_ff];
            let reps = if m_tok <= 2 { 3usize } else { 2usize };

            // BEFORE: Raw GGUF packed kernel sweeping all 48 cold experts (1 barrier/48 exps)
            struct RawColdCtx {
                ty: GgmlType,
                slab_ptr: usize,
                raw_mat_len: usize,
                n_exps: usize,
                rb: usize,
                n_ff: usize,
                n_threads: usize,
                packed_ptr: usize,
                nb: usize,
                m_tok: usize,
                out_ptr: usize,
            }
            let raw_ctx = RawColdCtx {
                ty,
                slab_ptr: raw_za.as_ptr() as usize,
                raw_mat_len,
                n_exps,
                rb,
                n_ff,
                n_threads,
                packed_ptr: packed.as_ptr() as usize,
                nb,
                m_tok,
                out_ptr: out.as_mut_ptr() as usize,
            };
            let run_raw_pass = || {
                pool.parallel_for(n_threads, &raw_ctx, |c, tid| {
                    let r0 = ((tid * c.n_ff) / c.n_threads) & !3;
                    let r1 = if tid + 1 == c.n_threads {
                        c.n_ff
                    } else {
                        (((tid + 1) * c.n_ff) / c.n_threads) & !3
                    };
                    unsafe {
                        let base = c.slab_ptr as *const u8;
                        for e in 0..c.n_exps {
                            let mat = core::slice::from_raw_parts(
                                base.add(e * c.raw_mat_len),
                                c.raw_mat_len,
                            );
                            matmul_rows_packed_ptr(
                                c.ty,
                                mat,
                                c.rb,
                                r0,
                                r1,
                                c.packed_ptr as *const BlockQ8K,
                                c.nb,
                                c.m_tok,
                                c.out_ptr as *mut f32,
                                c.n_ff,
                            );
                        }
                    }
                });
            };
            run_raw_pass();
            let mut best_raw = f64::MAX;
            for _ in 0..reps {
                let st = Instant::now();
                run_raw_pass();
                best_raw = best_raw.min(st.elapsed().as_secs_f64());
            }
            let raw_us = (best_raw * 1e6) / (n_exps as f64);
            let raw_gbps = ((raw_mat_len * n_exps) as f64) / best_raw / 1e9;

            // AFTER: Compact `_R4` kernel sweeping all 48 cold experts (1 barrier/48 exps)
            struct R4ColdCtx {
                ty: GgmlType,
                slab_ptr: usize,
                r4_mat_len: usize,
                n_exps: usize,
                nb: usize,
                n_ff: usize,
                n_threads: usize,
                packed_ptr: usize,
                m_tok: usize,
                out_ptr: usize,
            }
            let r4_ctx = R4ColdCtx {
                ty,
                slab_ptr: r4_za.as_ptr() as usize,
                r4_mat_len,
                n_exps,
                nb,
                n_ff,
                n_threads,
                packed_ptr: packed.as_ptr() as usize,
                m_tok,
                out_ptr: out.as_mut_ptr() as usize,
            };
            let run_r4_pass = || {
                pool.parallel_for(n_threads, &r4_ctx, |c, tid| {
                    let r0 = ((tid * c.n_ff) / c.n_threads) & !3;
                    let r1 = if tid + 1 == c.n_threads {
                        c.n_ff
                    } else {
                        (((tid + 1) * c.n_ff) / c.n_threads) & !3
                    };
                    unsafe {
                        let base = c.slab_ptr as *const u8;
                        for e in 0..c.n_exps {
                            matmul_r4_packed_ptr(
                                c.ty,
                                base.add(e * c.r4_mat_len),
                                c.nb,
                                r0,
                                r1,
                                c.packed_ptr as *const BlockQ8K,
                                c.m_tok,
                                c.out_ptr as *mut f32,
                                c.n_ff,
                            );
                        }
                    }
                });
            };
            run_r4_pass();
            let mut best_r4 = f64::MAX;
            for _ in 0..reps {
                let st = Instant::now();
                run_r4_pass();
                best_r4 = best_r4.min(st.elapsed().as_secs_f64());
            }
            let r4_us = (best_r4 * 1e6) / (n_exps as f64);
            let r4_phys_gbps = ((r4_mat_len * n_exps) as f64) / best_r4 / 1e9;
            let r4_equiv_gbps = ((raw_mat_len * n_exps) as f64) / best_r4 / 1e9;
            let speedup = raw_us / r4_us;
            println!(
                "  {ty:?} M={m_tok}: RAW={raw_us:6.1} us ({raw_gbps:5.2} GB/s) -> R4={r4_us:5.1} us (full={:5.1} us, phys={r4_phys_gbps:5.2}, equiv={r4_equiv_gbps:5.2} GB/s)  speedup={speedup:.2}x",
                r4_us * 3.16
            );
        }

        // 3) For IQ1_M, also run Cold DDR4 Zone-A A/B of `IQ1_M_R4_NOLUT (312B)` vs COMPACT (232B)
        if ty == GgmlType::IQ1_M {
            let nolut_mat_len = r4_matrix_bytes_ext(ty, n_ff, nb, true).unwrap();
            let r4_nolut_e17 = AlignedR4Buf::from_raw_ext(ty, src_e17, n_ff, nb, true);
            let mut worst_nolut_err = 0.0f32;
            for m_tok in [1usize, 2, 3, 4, 6, 8] {
                let mut packed = vec![BlockQ8K::default(); nb * m_tok];
                for i in 0..nb {
                    for t in 0..m_tok {
                        packed[i * m_tok + t] = q_toks[t][i];
                    }
                }
                let mut out_nolut = vec![0.0f32; m_tok * n_ff];
                unsafe {
                    matmul_r4_packed_ptr_ext(
                        ty,
                        r4_nolut_e17.as_ptr(),
                        nb,
                        0,
                        29,
                        packed.as_ptr(),
                        m_tok,
                        out_nolut.as_mut_ptr(),
                        n_ff,
                        true,
                    );
                }
                for t in 0..m_tok {
                    for r in 0..29 {
                        let sc = dot_iq1_m_q8_k_scalar(&src_e17[r * rb..(r + 1) * rb], &q_toks[t]);
                        let err = (out_nolut[t * n_ff + r] - sc).abs();
                        worst_nolut_err = worst_nolut_err.max(err);
                        assert!(
                            err < 1e-4,
                            "real-shard IQ1_M_R4_NOLUT parity mismatch M={m_tok} t={t} r={r}: got {} vs {sc}",
                            out_nolut[t * n_ff + r]
                        );
                    }
                }
            }
            let nolut_bloat = 100.0 * ((nolut_mat_len as f64) / (raw_mat_len as f64) - 1.0);
            let mut nolut_za = ZoneABuf::alloc(n_exps * nolut_mat_len);
            let t_rp_nl = Instant::now();
            {
                struct RpNlCtx {
                    raw_ptr: usize,
                    raw_len: usize,
                    r4_ptr: usize,
                    n_ff: usize,
                    nb: usize,
                    ng: usize,
                }
                let rctx = RpNlCtx {
                    raw_ptr: raw_za.as_ptr() as usize,
                    raw_len: raw_mat_len,
                    r4_ptr: nolut_za.as_mut_ptr() as usize,
                    n_ff,
                    nb,
                    ng: ng_ff,
                };
                const RG_STEP: usize = 16;
                let n_rg_chunks = (ng_ff + RG_STEP - 1) / RG_STEP;
                pool.parallel_for(n_rg_chunks, &rctx, |c, ci| unsafe {
                    let rg0 = ci * RG_STEP;
                    let rg1 = (rg0 + RG_STEP).min(c.ng);
                    let raw = core::slice::from_raw_parts(c.raw_ptr as *const u8, c.raw_len);
                    repack_matrix_r4_range_ext(
                        GgmlType::IQ1_M,
                        raw,
                        c.n_ff,
                        c.nb,
                        c.r4_ptr as *mut u8,
                        rg0,
                        rg1,
                        true,
                    );
                });
            }
            let rp_nl_one_us = t_rp_nl.elapsed().as_secs_f64() * 1e6;
            {
                struct RpAllNlCtx {
                    raw_base: usize,
                    r4_base: usize,
                    raw_len: usize,
                    r4_len: usize,
                    n_ff: usize,
                    nb: usize,
                    ng: usize,
                }
                let actx = RpAllNlCtx {
                    raw_base: raw_za.as_ptr() as usize,
                    r4_base: nolut_za.as_mut_ptr() as usize,
                    raw_len: raw_mat_len,
                    r4_len: nolut_mat_len,
                    n_ff,
                    nb,
                    ng: ng_ff,
                };
                pool.parallel_for(n_exps - 1, &actx, |c, idx| unsafe {
                    let e = idx + 1;
                    let raw = core::slice::from_raw_parts(
                        (c.raw_base as *const u8).add(e * c.raw_len),
                        c.raw_len,
                    );
                    let dst = (c.r4_base as *mut u8).add(e * c.r4_len);
                    repack_matrix_r4_range_ext(
                        GgmlType::IQ1_M,
                        raw,
                        c.n_ff,
                        c.nb,
                        dst,
                        0,
                        c.ng,
                        true,
                    );
                });
            }
            println!(
                "\n[IQ1_M_R4_NOLUT] {found} parity PASS (max_err={worst_nolut_err:.2e})  size={raw_mat_len} -> {nolut_mat_len} B ({nolut_bloat:+.2}%)  slab={} MiB (zoneB={:.1}%)  12C repack_1mat={rp_nl_one_us:.0} us",
                (n_exps * nolut_mat_len) >> 20,
                nolut_za.zone_b_pct
            );

            for m_tok in [1usize, 2, 3, 4, 6, 8] {
                let mut packed = vec![BlockQ8K::default(); nb * m_tok];
                for i in 0..nb {
                    for t in 0..m_tok {
                        packed[i * m_tok + t] = q_toks[t][i];
                    }
                }
                let mut out = vec![0.0f32; m_tok * n_ff];
                let reps = if m_tok <= 2 { 3usize } else { 2usize };

                struct NlColdCtx {
                    slab_ptr: usize,
                    mat_len: usize,
                    n_exps: usize,
                    nb: usize,
                    n_ff: usize,
                    n_threads: usize,
                    packed_ptr: usize,
                    m_tok: usize,
                    out_ptr: usize,
                    nolut: bool,
                }
                let mut run_sweep = |slab_ptr: usize, mat_len: usize, nolut: bool| -> f64 {
                    let ctx = NlColdCtx {
                        slab_ptr,
                        mat_len,
                        n_exps,
                        nb,
                        n_ff,
                        n_threads,
                        packed_ptr: packed.as_ptr() as usize,
                        m_tok,
                        out_ptr: out.as_mut_ptr() as usize,
                        nolut,
                    };
                    let pass = || {
                        pool.parallel_for(n_threads, &ctx, |c, tid| {
                            let r0 = ((tid * c.n_ff) / c.n_threads) & !3;
                            let r1 = if tid + 1 == c.n_threads {
                                c.n_ff
                            } else {
                                (((tid + 1) * c.n_ff) / c.n_threads) & !3
                            };
                            unsafe {
                                let base = c.slab_ptr as *const u8;
                                for e in 0..c.n_exps {
                                    matmul_r4_packed_ptr_ext(
                                        GgmlType::IQ1_M,
                                        base.add(e * c.mat_len),
                                        c.nb,
                                        r0,
                                        r1,
                                        c.packed_ptr as *const BlockQ8K,
                                        c.m_tok,
                                        c.out_ptr as *mut f32,
                                        c.n_ff,
                                        c.nolut,
                                    );
                                }
                            }
                        });
                    };
                    pass();
                    let mut best = f64::MAX;
                    for _ in 0..reps {
                        let st = Instant::now();
                        pass();
                        best = best.min(st.elapsed().as_secs_f64());
                    }
                    best
                };

                let best_cmp = run_sweep(r4_za.as_ptr() as usize, r4_mat_len, false);
                let best_nl = run_sweep(nolut_za.as_ptr() as usize, nolut_mat_len, true);
                let cmp_us = (best_cmp * 1e6) / (n_exps as f64);
                let nl_us = (best_nl * 1e6) / (n_exps as f64);
                let nl_phys_gbps = ((nolut_mat_len * n_exps) as f64) / best_nl / 1e9;
                let nl_equiv_gbps = ((raw_mat_len * n_exps) as f64) / best_nl / 1e9;
                let vs_cmp = cmp_us / nl_us;
                println!(
                    "  IQ1_M M={m_tok}: COMPACT={cmp_us:5.1} us -> NOLUT={nl_us:5.1} us (full={:5.1} us, phys={nl_phys_gbps:5.2}, equiv={nl_equiv_gbps:5.2} GB/s)  vs_COMPACT={vs_cmp:.3}x ({:+.1}%)",
                    nl_us * 3.16,
                    100.0 * (nl_us / cmp_us - 1.0)
                );
            }
        }
    }

    // End-to-end CpuMoeExperts A/B parity & latency check (lazy repack + inline Q8_K for n_cpu=1,2,4 and M=4)
    {
        println!("\n=== CpuMoeExperts END-TO-END PARITY & SPEEDUP (Layer 0 IQ1_M, 12C) ===");
        let mut moe = CpuMoeExperts::from_gguf(&m, &cfg, 8)?;
        let default_budget_mib = moe.r4_budget_bytes() / (1024 * 1024);
        // Use min_hits=1 here so the first call measures lazy repack latency directly.
        moe.set_r4_limits(moe.r4_budget_bytes().max(64 * 1024 * 1024), 1, 8);
        let cur_m4: Vec<f32> = (0..4 * n_embd)
            .map(|i| ((i as f32) * 0.043).sin() * 1.1)
            .collect();
        let clamp = cfg.swiglu_clamp_exp[0];

        for n_cpu in [1usize, 2, 4] {
            let jobs: Vec<(usize, Vec<(usize, f32)>)> = (0..n_cpu)
                .map(|j| (10 + j, vec![(0usize, 0.25 + 0.05 * (j as f32))]))
                .collect();
            let mut out_raw = vec![0.0f32; n_embd];
            let mut out_r4 = vec![0.0f32; n_embd];

            moe.set_use_r4(false);
            moe.eval_cpu_jobs(0, &cur_m4[..n_embd], 1, &jobs, clamp, &mut out_raw, pool);
            let st_raw = Instant::now();
            for _ in 0..20 {
                moe.eval_cpu_jobs(0, &cur_m4[..n_embd], 1, &jobs, clamp, &mut out_raw, pool);
            }
            let us_raw = st_raw.elapsed().as_secs_f64() * 1e6 / 20.0;

            moe.set_use_r4(true);
            let t_lazy = Instant::now();
            moe.eval_cpu_jobs(0, &cur_m4[..n_embd], 1, &jobs, clamp, &mut out_r4, pool);
            let us_first = t_lazy.elapsed().as_secs_f64() * 1e6;
            let st_r4 = Instant::now();
            for _ in 0..20 {
                moe.eval_cpu_jobs(0, &cur_m4[..n_embd], 1, &jobs, clamp, &mut out_r4, pool);
            }
            let us_r4 = st_r4.elapsed().as_secs_f64() * 1e6 / 20.0;

            let max_err = out_raw
                .iter()
                .zip(out_r4.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-3, "CpuMoeExperts M=1 n_cpu={n_cpu} mismatch: {max_err}");
            println!(
                "  M=1 n_cpu={n_cpu}: raw={us_raw:6.1} us -> r4={us_r4:5.1} us ({:.2}x)  first_lazy={us_first:6.1} us  max_err={max_err:.2e}  repacked={}",
                us_raw / us_r4,
                moe.r4_repacked_experts()
            );
        }

        // M=4 batch check
        let jobs_m4: Vec<(usize, Vec<(usize, f32)>)> = (0..4usize)
            .map(|j| {
                (
                    10 + j,
                    (0..4usize).map(|t| (t, 0.2 + 0.05 * (t as f32))).collect(),
                )
            })
            .collect();
        let mut out_raw_m4 = vec![0.0f32; 4 * n_embd];
        let mut out_r4_m4 = vec![0.0f32; 4 * n_embd];
        moe.set_use_r4(false);
        moe.eval_cpu_jobs(0, &cur_m4, 4, &jobs_m4, clamp, &mut out_raw_m4, pool);
        let st_raw = Instant::now();
        for _ in 0..10 {
            moe.eval_cpu_jobs(0, &cur_m4, 4, &jobs_m4, clamp, &mut out_raw_m4, pool);
        }
        let us_raw = st_raw.elapsed().as_secs_f64() * 1e6 / 10.0;

        moe.set_use_r4(true);
        moe.eval_cpu_jobs(0, &cur_m4, 4, &jobs_m4, clamp, &mut out_r4_m4, pool);
        let st_r4 = Instant::now();
        for _ in 0..10 {
            moe.eval_cpu_jobs(0, &cur_m4, 4, &jobs_m4, clamp, &mut out_r4_m4, pool);
        }
        let us_r4 = st_r4.elapsed().as_secs_f64() * 1e6 / 10.0;
        let max_err = out_raw_m4
            .iter()
            .zip(out_r4_m4.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-3, "CpuMoeExperts M=4 mismatch: {max_err}");
        println!(
            "  M=4 n_cpu=4: raw={us_raw:6.1} us -> r4={us_r4:5.1} us ({:.2}x)  max_err={max_err:.2e}  arena={:.1} MiB (default_cap={default_budget_mib} MiB)",
            us_raw / us_r4,
            (moe.r4_arena_bytes() as f64) / (1024.0 * 1024.0)
        );

        // NOLUT vs COMPACT end-to-end CpuMoeExperts check on Layer 0 (IQ1_M)
        moe.set_r4_limits_mode_ext(moe.r4_budget_bytes().max(64 * 1024 * 1024), 1, 8, false, true);
        let mut out_nl_m1 = vec![0.0f32; n_embd];
        let jobs_m1_2: Vec<(usize, Vec<(usize, f32)>)> = (0..2usize)
            .map(|j| (10 + j, vec![(0usize, 0.25 + 0.05 * (j as f32))]))
            .collect();
        moe.eval_cpu_jobs(0, &cur_m4[..n_embd], 1, &jobs_m1_2, clamp, &mut out_nl_m1, pool);
        let st_nl1 = Instant::now();
        for _ in 0..20 {
            moe.eval_cpu_jobs(0, &cur_m4[..n_embd], 1, &jobs_m1_2, clamp, &mut out_nl_m1, pool);
        }
        let us_nl1 = st_nl1.elapsed().as_secs_f64() * 1e6 / 20.0;

        let mut out_nl_m4 = vec![0.0f32; 4 * n_embd];
        moe.eval_cpu_jobs(0, &cur_m4, 4, &jobs_m4, clamp, &mut out_nl_m4, pool);
        let st_nl4 = Instant::now();
        for _ in 0..10 {
            moe.eval_cpu_jobs(0, &cur_m4, 4, &jobs_m4, clamp, &mut out_nl_m4, pool);
        }
        let us_nl4 = st_nl4.elapsed().as_secs_f64() * 1e6 / 10.0;
        let max_err_nl4 = out_raw_m4
            .iter()
            .zip(out_nl_m4.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_nl4 < 1e-3, "CpuMoeExperts NOLUT M=4 mismatch: {max_err_nl4}");
        println!(
            "  NOLUT Layer 0 (IQ1_M): M=1 n_cpu=2={us_nl1:5.1} us, M=4 n_cpu=4={us_nl4:5.1} us (vs COMPACT={us_r4:5.1} us, {:.3}x)  max_err={max_err_nl4:.2e}  arena={:.1} MiB",
            us_r4 / us_nl4,
            (moe.r4_arena_bytes() as f64) / (1024.0 * 1024.0)
        );
    }

    // Benchmark fsdax Optane Engram gather + hash
    if !r4_only {
        if let Some(tbl) = m.tensor_bytes("per_layer_token_embd.weight") {
            let tokens: Vec<i32> = (0..128).map(|i| 100 + (i * 97) % 50000).collect();
            let mut ids = vec![0u32; cfg.ple_n_heads];
            let mut out = vec![0.0f32; cfg.ple_n_heads * cfg.ple_head_dim];
            for p in 1..64 {
                engram_hash_sequence(&cfg, 0, &tokens[..p], p - 1, &mut ids);
                gather_engram_rows_f32(tbl, cfg.ple_head_dim, &ids, &mut out);
            }
            let st = Instant::now();
            let reps = 200;
            for rep in 0..reps {
                let pos = 10 + (rep % 100);
                for e in 0..cfg.ple_layers.len() {
                    engram_hash_sequence(&cfg, e, &tokens[..pos + 1], pos, &mut ids);
                    gather_engram_rows_f32(tbl, cfg.ple_head_dim, &ids, &mut out);
                }
            }
            let us_per_tok = (st.elapsed().as_secs_f64() * 1e6) / (reps as f64);
            println!(
                "engram fsdax ({} layers × {} heads IQ4_NL): {:.1} us/tok (sum={:.4})",
                cfg.ple_layers.len(),
                cfg.ple_n_heads,
                us_per_tok,
                out.iter().take(16).sum::<f32>()
            );
        }
    }

    if let Some(out_bin) = dump_path {
        let mut f = std::fs::File::create(&out_bin)?;
        let samples: &[(&str, GgmlType, usize)] = &[
            ("blk.0.ffn_gate_shexp.weight", GgmlType::Q5_K, QK_K),
            ("blk.0.attn_q_a.weight", GgmlType::Q8_0, QK8_0),
            ("per_layer_token_embd.weight", GgmlType::IQ4_NL, QK4_NL),
            ("blk.0.ffn_gate_exps.weight", GgmlType::IQ1_M, QK_K),
            ("blk.10.ffn_gate_exps.weight", GgmlType::IQ2_XXS, QK_K),
            ("blk.17.ffn_gate_exps.weight", GgmlType::IQ2_XS, QK_K),
        ];
        f.write_all(&(samples.len() as u32).to_le_bytes())?;
        for &(tname, expected_ty, nelems) in samples {
            let info = m.tensor_info(tname).unwrap();
            assert_eq!(info.ggml_type, expected_ty, "unexpected type for {tname}");
            let bsz = expected_ty.block_info().1;
            let raw = &m.tensor_bytes(tname).unwrap()[123 * bsz..124 * bsz];
            let mut vals = vec![0.0f32; nelems];
            match expected_ty {
                GgmlType::Q5_K => dequantize_row_q5_k(raw, &mut vals),
                GgmlType::Q8_0 => dequantize_row_q8_0(raw, &mut vals),
                GgmlType::IQ4_NL => dequantize_row_iq4_nl(raw, &mut vals),
                GgmlType::IQ1_M => dequantize_row_iq1_m(raw, &mut vals),
                GgmlType::IQ2_XXS => dequantize_row_iq2_xxs(raw, &mut vals),
                GgmlType::IQ2_XS => dequantize_row_iq2_xs(raw, &mut vals),
                _ => unreachable!(),
            }
            f.write_all(&(expected_ty as u32).to_le_bytes())?;
            f.write_all(&(nelems as u32).to_le_bytes())?;
            f.write_all(&(bsz as u32).to_le_bytes())?;
            f.write_all(raw)?;
            for v in vals {
                f.write_all(&v.to_le_bytes())?;
            }
        }
        println!("Dumped 6 real-block dequant samples to {}", out_bin.display());
    }

    Ok(())
}
