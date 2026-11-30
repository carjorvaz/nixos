use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::process::Command;

use ti_cpu::{dot_sk_f64_oracle, SkCode};
use ti_cuda::CudaContext;

fn find_nvcc() -> PathBuf {
    if let Ok(p) = std::env::var("CUDA_NVCC") {
        if !p.is_empty() && Path::new(&p).exists() {
            return PathBuf::from(p);
        }
    }
    for var in ["CUDA_HOME", "CUDA_PATH", "TI_CUDA_HOME"] {
        if let Ok(home) = std::env::var(var) {
            if !home.is_empty() {
                let p = Path::new(&home).join("bin/nvcc");
                if p.exists() {
                    return p;
                }
            }
        }
    }
    PathBuf::from("nvcc")
}

fn compile_and_audit_ptx(cu_path: &Path) -> Result<Vec<u8>, String> {
    let stem = cu_path.file_stem().and_then(|s| s.to_str()).unwrap_or("k");
    let out_ptx = std::env::temp_dir().join(format!("ti_cuda_trunk_{stem}_{}.ptx", std::process::id()));
    let nvcc = find_nvcc();
    let status = Command::new(&nvcc)
        .args(["-O3", "-arch=sm_75", "--use_fast_math", "-ptx"])
        .arg(cu_path)
        .arg("-o")
        .arg(&out_ptx)
        .status()
        .map_err(|e| {
            let _ = std::fs::remove_file(&out_ptx);
            format!("failed spawning nvcc ({}): {e}", nvcc.display())
        })?;
    if !status.success() {
        let _ = std::fs::remove_file(&out_ptx);
        return Err(format!("nvcc -arch=sm_75 -ptx exited with {status}"));
    }
    let bytes = std::fs::read(&out_ptx).map_err(|e| {
        let _ = std::fs::remove_file(&out_ptx);
        format!("read ptx: {e}")
    })?;
    let _ = std::fs::remove_file(&out_ptx);
    let txt = String::from_utf8_lossy(&bytes);
    for forbidden in ["m16n8k16", "cp.async", ".bf16"] {
        if txt.contains(forbidden) {
            return Err(format!("forbidden sm_80+ PTX opcode '{forbidden}' in {}", cu_path.display()));
        }
    }
    Ok(bytes)
}

fn fill_sk_matrix(code: SkCode, n: usize, k: usize, seed: u64) -> Vec<u8> {
    let n_sb = k / 256;
    let sb = code.superblock_bytes();
    let mut w = vec![0u8; n * n_sb * sb];
    let mut prng = seed;
    for r in 0..n {
        for s in 0..n_sb {
            let blk = &mut w[(r * n_sb + s) * sb..(r * n_sb + s + 1) * sb];
            blk[0..2].copy_from_slice(&0x3000u16.to_le_bytes());
            blk[2..6].copy_from_slice(&[200, 215, 230, 245]);
            for b in &mut blk[6..] {
                prng = prng.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = (prng >> 32) as u8;
            }
        }
    }
    w
}

fn rel_l2_f64(got: &[f32], reference: &[f64]) -> (f64, f64) {
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    let mut max_abs = 0.0f64;
    for (&g, &r) in got.iter().zip(reference.iter()) {
        let d = (g as f64) - r;
        diff_sq += d * d;
        ref_sq += r * r;
        max_abs = max_abs.max(d.abs());
    }
    ((diff_sq / (ref_sq + 1e-18)).sqrt(), max_abs)
}

fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn main() {
    if let Err(e) = run() {
        eprintln!("ti-cuda-trunk-bench error: {e}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let mut ptx_dir: Option<PathBuf> = None;
    let mut reps = 10usize;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ptx-dir" => {
                ptx_dir = Some(PathBuf::from(next_arg(&args, &mut i, "--ptx-dir")?));
            }
            "--reps" => {
                let raw = next_arg(&args, &mut i, "--reps")?;
                reps = raw.parse().map_err(|_| format!("invalid --reps: {raw}"))?;
            }
            "-h" | "--help" => {
                println!("Usage: ti-cuda-trunk-bench [--ptx-dir DIR] [--reps 10]");
                return Ok(());
            }
            other => {
                return Err(format!("unknown arg: {other}"));
            }
        }
        i += 1;
    }

    let k_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let ptx_sk = if let Some(ref d) = ptx_dir {
        let p = d.join("sm75_sk_gemv.ptx");
        std::fs::read(&p).map_err(|e| format!("read {}: {e}", p.display()))?
    } else {
        compile_and_audit_ptx(&k_dir.join("sm75_sk_gemv.cu"))?
    };
    let ptx_mhc = if let Some(ref d) = ptx_dir {
        let p = d.join("sm75_mhc_attn.ptx");
        std::fs::read(&p).map_err(|e| format!("read {}: {e}", p.display()))?
    } else {
        compile_and_audit_ptx(&k_dir.join("sm75_mhc_attn.cu"))?
    };

    let ctx = CudaContext::new(0)?;
    let info = ctx.device_info(0)?;
    println!(
        "ti-cuda-trunk-bench: {} (sm_{}{}, {} SMs, driver={}) | PTX sm_75 audit: 0 forbidden sm_80+ ops",
        info.name, info.cc_major, info.cc_minor, info.sms, info.driver_version
    );
    assert_eq!((info.cc_major, info.cc_minor), (7, 5));

    let mod_sk = ctx.load_ptx(&ptx_sk).expect("load sm75_sk_gemv.ptx");
    let mod_mhc = ctx.load_ptx(&ptx_mhc).expect("load sm75_mhc_attn.ptx");
    let stream = ctx.new_stream().expect("create stream");

    let k_quant = mod_sk.function("k_quantize_q8_1_g64").unwrap();
    let k_s4k = mod_sk.function("k_gemv_s4k_dp4a").unwrap();
    let k_s6k = mod_sk.function("k_gemv_s6k_dp4a").unwrap();
    let k_s8k = mod_sk.function("k_gemv_s8k_dp4a").unwrap();
    let k_q8row = mod_sk.function("k_gemv_q8row_dp4a").unwrap();

    let k_hc_pre = mod_mhc.function("k_hc_pre_mix_norm_f32").unwrap();
    let k_hc_post = mod_mhc.function("k_add_rms_post_f32").unwrap();
    let k_swiglu = mod_mhc.function("k_swiglu_clamp_f32").unwrap();
    let k_mla = mod_mhc.function("k_mla_online_sink_f32").unwrap();

    for (label, code, func) in [
        ("S4_K", SkCode::S4K, &k_s4k),
        ("S6_K", SkCode::S6K, &k_s6k),
        ("S8_K", SkCode::S8K, &k_s8k),
    ] {
        let (m, n, k) = (2usize, 128usize, 3072usize);
        let w_host = fill_sk_matrix(code, n, k, 0xA1B2_C3D4 + code as u64);
        let x_host: Vec<f32> = (0..m * k).map(|j| ((j as f32) * 0.017).sin() * 1.1).collect();

        let d_w = ctx.alloc_bytes(w_host.len()).unwrap();
        let d_x = ctx.alloc_bytes(x_host.len() * 4).unwrap();
        let d_qs1 = ctx.alloc_bytes(m * (k / 4) * 4).unwrap();
        let d_d1 = ctx.alloc_bytes(m * (k / 64) * 4).unwrap();
        let d_s1 = ctx.alloc_bytes(m * (k / 64) * 4).unwrap();
        let d_qs2 = ctx.alloc_bytes(m * (k / 4) * 4).unwrap();
        let d_d2 = ctx.alloc_bytes(m * (k / 64) * 4).unwrap();
        let d_s2 = ctx.alloc_bytes(m * (k / 64) * 4).unwrap();
        let d_y = ctx.alloc_bytes(m * n * 4).unwrap();
        d_w.upload_async(&w_host, &stream).unwrap();
        d_x.upload_async(&x_host, &stream).unwrap();

        let (mut k_i, mut m_i, mut n_i, mut hi_i) = (k as i32, m as i32, n as i32, 1i32);
        let (mut p_x, mut p_w, mut p_y) = (d_x.as_device_ptr(), d_w.as_device_ptr(), d_y.as_device_ptr());
        let (mut p_q1, mut p_d1, mut p_s1) = (d_qs1.as_device_ptr(), d_d1.as_device_ptr(), d_s1.as_device_ptr());
        let (mut p_q2, mut p_d2, mut p_s2) = (d_qs2.as_device_ptr(), d_d2.as_device_ptr(), d_s2.as_device_ptr());

        unsafe {
            let mut qp: [*mut c_void; 10] = [
                &mut p_x as *mut _ as *mut c_void, &mut p_q1 as *mut _ as *mut c_void,
                &mut p_d1 as *mut _ as *mut c_void, &mut p_s1 as *mut _ as *mut c_void,
                &mut p_q2 as *mut _ as *mut c_void, &mut p_d2 as *mut _ as *mut c_void,
                &mut p_s2 as *mut _ as *mut c_void, &mut k_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void, &mut hi_i as *mut _ as *mut c_void,
            ];
            k_quant.launch(((k / 64) as u32, m as u32, 1), (32, 1, 1), 0, &stream, &mut qp).unwrap();

            let mut gp: [*mut c_void; 12] = [
                &mut p_w as *mut _ as *mut c_void, &mut p_q1 as *mut _ as *mut c_void,
                &mut p_d1 as *mut _ as *mut c_void, &mut p_s1 as *mut _ as *mut c_void,
                &mut p_q2 as *mut _ as *mut c_void, &mut p_d2 as *mut _ as *mut c_void,
                &mut p_s2 as *mut _ as *mut c_void, &mut p_y as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void, &mut k_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void, &mut hi_i as *mut _ as *mut c_void,
            ];
            func.launch((((n + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, &stream, &mut gp).unwrap();
        }
        let mut y_got = vec![0.0f32; m * n];
        d_y.download_async(&mut y_got, &stream).unwrap();
        stream.synchronize().unwrap();

        let rbytes = (k / 256) * code.superblock_bytes();
        let mut y_ref = vec![0.0f64; m * n];
        for ti in 0..m {
            for r in 0..n {
                y_ref[ti * n + r] = dot_sk_f64_oracle(
                    &w_host[r * rbytes..(r + 1) * rbytes],
                    code,
                    &x_host[ti * k..(ti + 1) * k],
                );
            }
        }
        let (rel, max_a) = rel_l2_f64(&y_got, &y_ref);
        println!("  [parity {label} M={m} {n}x{k}] rel_l2={rel:.3e} max_abs={max_a:.3e}");
        assert!(rel < 1e-4, "{label} rel_l2={rel} >= 1e-4");
    }

    {
        let (m, n, k) = (2usize, 128usize, 128usize);
        let mut w_host = vec![0u8; n * 4 + n * k];
        let mut prng = 0x5566_7788_1122_3344u64;
        for r in 0..n {
            let sc = 0.02f32 + (r as f32) * 0.0005;
            w_host[r * 4..(r + 1) * 4].copy_from_slice(&sc.to_le_bytes());
            for c in 0..k {
                prng = prng.wrapping_mul(6364136223846793005).wrapping_add(1);
                w_host[n * 4 + r * k + c] = (((prng >> 32) as i32 % 253) - 126) as i8 as u8;
            }
        }
        let x_host: Vec<f32> = (0..m * k).map(|j| ((j as f32) * 0.029).cos() * 0.9).collect();
        let d_w = ctx.alloc_bytes(w_host.len()).unwrap();
        let d_x = ctx.alloc_bytes(x_host.len() * 4).unwrap();
        let d_qs1 = ctx.alloc_bytes(m * (k / 4) * 4).unwrap();
        let d_d1 = ctx.alloc_bytes(m * (k / 64) * 4).unwrap();
        let d_s1 = ctx.alloc_bytes(m * (k / 64) * 4).unwrap();
        let d_qs2 = ctx.alloc_bytes(m * (k / 4) * 4).unwrap();
        let d_d2 = ctx.alloc_bytes(m * (k / 64) * 4).unwrap();
        let d_s2 = ctx.alloc_bytes(m * (k / 64) * 4).unwrap();
        let d_y = ctx.alloc_bytes(m * n * 4).unwrap();
        d_w.upload_async(&w_host, &stream).unwrap();
        d_x.upload_async(&x_host, &stream).unwrap();

        let (mut k_i, mut m_i, mut n_i, mut hi_i) = (k as i32, m as i32, n as i32, 1i32);
        let (mut p_x, mut p_w, mut p_y) = (d_x.as_device_ptr(), d_w.as_device_ptr(), d_y.as_device_ptr());
        let (mut p_q1, mut p_d1, mut p_s1) = (d_qs1.as_device_ptr(), d_d1.as_device_ptr(), d_s1.as_device_ptr());
        let (mut p_q2, mut p_d2, mut p_s2) = (d_qs2.as_device_ptr(), d_d2.as_device_ptr(), d_s2.as_device_ptr());
        unsafe {
            let mut qp: [*mut c_void; 10] = [
                &mut p_x as *mut _ as *mut c_void, &mut p_q1 as *mut _ as *mut c_void,
                &mut p_d1 as *mut _ as *mut c_void, &mut p_s1 as *mut _ as *mut c_void,
                &mut p_q2 as *mut _ as *mut c_void, &mut p_d2 as *mut _ as *mut c_void,
                &mut p_s2 as *mut _ as *mut c_void, &mut k_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void, &mut hi_i as *mut _ as *mut c_void,
            ];
            k_quant.launch(((k / 64) as u32, m as u32, 1), (32, 1, 1), 0, &stream, &mut qp).unwrap();

            let mut gp: [*mut c_void; 10] = [
                &mut p_w as *mut _ as *mut c_void, &mut p_q1 as *mut _ as *mut c_void,
                &mut p_d1 as *mut _ as *mut c_void, &mut p_q2 as *mut _ as *mut c_void,
                &mut p_d2 as *mut _ as *mut c_void, &mut p_y as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void, &mut k_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void, &mut hi_i as *mut _ as *mut c_void,
            ];
            k_q8row.launch((((n + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, &stream, &mut gp).unwrap();
        }
        let mut y_got = vec![0.0f32; m * n];
        d_y.download_async(&mut y_got, &stream).unwrap();
        stream.synchronize().unwrap();
        let mut y_ref = vec![0.0f64; m * n];
        for ti in 0..m {
            for r in 0..n {
                let sc = f32::from_le_bytes(w_host[r * 4..(r + 1) * 4].try_into().unwrap()) as f64;
                let mut acc = 0.0f64;
                for c in 0..k {
                    acc += ((w_host[n * 4 + r * k + c] as i8) as f64) * (x_host[ti * k + c] as f64);
                }
                y_ref[ti * n + r] = acc * sc;
            }
        }
        let (rel, max_a) = rel_l2_f64(&y_got, &y_ref);
        println!("  [parity Q8_ROW M={m} {n}x{k}] rel_l2={rel:.3e} max_abs={max_a:.3e}");
        assert!(rel < 1e-4, "Q8_ROW rel_l2={rel}");
    }

    {
        let (t, hid) = (2usize, 3072usize);
        let x_h: Vec<f32> = (0..t * 4 * hid).map(|i| ((i as f32) * 0.011).sin()).collect();
        let fn_h: Vec<f32> = (0..8 * 4 * hid).map(|i| ((i as f32) * 0.019).cos() * 0.05).collect();
        let sc_h = [1.1f32, 0.9f32];
        let bs_h = [0.1f32, -0.1, 0.2, -0.2, 0.05, -0.05, 0.15, -0.15];
        let nw_h: Vec<f32> = (0..hid).map(|i| 0.9 + (i as f32) * 0.0001).collect();
        let d_x = ctx.alloc_bytes(x_h.len() * 4).unwrap();
        let d_fn = ctx.alloc_bytes(fn_h.len() * 4).unwrap();
        let d_sc = ctx.alloc_bytes(8).unwrap();
        let d_bs = ctx.alloc_bytes(32).unwrap();
        let d_nw = ctx.alloc_bytes(hid * 4).unwrap();
        let d_cur = ctx.alloc_bytes(t * hid * 4).unwrap();
        let d_post = ctx.alloc_bytes(t * 4 * 4).unwrap();
        d_x.upload_async(&x_h, &stream).unwrap();
        d_fn.upload_async(&fn_h, &stream).unwrap();
        d_sc.upload_async(&sc_h, &stream).unwrap();
        d_bs.upload_async(&bs_h, &stream).unwrap();
        d_nw.upload_async(&nw_h, &stream).unwrap();

        let (mut px, mut pfn, mut psc, mut pbs) = (d_x.as_device_ptr(), d_fn.as_device_ptr(), d_sc.as_device_ptr(), d_bs.as_device_ptr());
        let (mut pnw, mut pcur, mut ppost) = (d_nw.as_device_ptr(), d_cur.as_device_ptr(), d_post.as_device_ptr());
        let (mut hid_i, mut nout_i) = (hid as i32, 8i32);
        let (mut re, mut he, mut hm) = (1e-5f32, 1e-6f32, 2.0f32);
        unsafe {
            let mut args: [*mut c_void; 12] = [
                &mut px as *mut _ as *mut c_void, &mut pfn as *mut _ as *mut c_void,
                &mut psc as *mut _ as *mut c_void, &mut pbs as *mut _ as *mut c_void,
                &mut pnw as *mut _ as *mut c_void, &mut pcur as *mut _ as *mut c_void,
                &mut ppost as *mut _ as *mut c_void, &mut hid_i as *mut _ as *mut c_void,
                &mut nout_i as *mut _ as *mut c_void, &mut re as *mut _ as *mut c_void,
                &mut he as *mut _ as *mut c_void, &mut hm as *mut _ as *mut c_void,
            ];
            k_hc_pre.launch((t as u32, 1, 1), (256, 1, 1), 0, &stream, &mut args).unwrap();
        }
        let mut cur_got = vec![0.0f32; t * hid];
        d_cur.download_async(&mut cur_got, &stream).unwrap();
        stream.synchronize().unwrap();
        let mut cur_ref = vec![0.0f64; t * hid];
        for tok in 0..t {
            let k = 4 * hid;
            let xt = &x_h[tok * k..(tok + 1) * k];
            let ss: f64 = xt.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let inv = 1.0 / (ss / (k as f64) + 1e-5).sqrt();
            let mut pre = [0.0f64; 4];
            for h in 0..4 {
                let dot: f64 = (0..k).map(|j| (xt[j] as f64) * (fn_h[h * k + j] as f64)).sum();
                pre[h] = 1.0 / (1.0 + (-(dot * inv * (sc_h[0] as f64) + bs_h[h] as f64)).exp()) + 1e-6;
            }
            let mut css = 0.0f64;
            for d in 0..hid {
                let c = (0..4).map(|h| pre[h] * (xt[h * hid + d] as f64)).sum::<f64>();
                cur_ref[tok * hid + d] = c;
                css += c * c;
            }
            let cinv = 1.0 / (css / (hid as f64) + 1e-5).sqrt();
            for d in 0..hid {
                cur_ref[tok * hid + d] *= cinv * (nw_h[d] as f64);
            }
        }
        let (rel_hc, max_hc) = rel_l2_f64(&cur_got, &cur_ref);
        println!("  [parity mHC pre+RMSNorm T={t}] rel_l2={rel_hc:.3e} max_abs={max_hc:.3e}");
        assert!(max_hc < 1e-5, "mHC max_abs={max_hc}");

        let mut null_ptr = 0u64;
        unsafe {
            let mut a2: [*mut c_void; 7] = [
                &mut pcur as *mut _ as *mut c_void, &mut null_ptr as *mut _ as *mut c_void,
                &mut pnw as *mut _ as *mut c_void, &mut px as *mut _ as *mut c_void,
                &mut ppost as *mut _ as *mut c_void, &mut hid_i as *mut _ as *mut c_void,
                &mut re as *mut _ as *mut c_void,
            ];
            k_hc_post.launch((t as u32, 1, 1), (256, 1, 1), 0, &stream, &mut a2).unwrap();
            let (mut sw_n, mut d_mod, mut lim, mut cl) = ((t * hid) as i32, hid as i32, 10.0f32, 1i32);
            let mut a3: [*mut c_void; 8] = [
                &mut pcur as *mut _ as *mut c_void, &mut pcur as *mut _ as *mut c_void,
                &mut null_ptr as *mut _ as *mut c_void, &mut pcur as *mut _ as *mut c_void,
                &mut sw_n as *mut _ as *mut c_void, &mut d_mod as *mut _ as *mut c_void,
                &mut lim as *mut _ as *mut c_void, &mut cl as *mut _ as *mut c_void,
            ];
            k_swiglu.launch((((t * hid + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &stream, &mut a3).unwrap();
        }
        stream.synchronize().unwrap();

        let (nh, nk) = (32usize, 64usize);
        let qa_h: Vec<f32> = (0..nh * 576).map(|j| ((j as f32) * 0.013).sin() * 0.5).collect();
        let cache_h: Vec<f32> = (0..nk * 576).map(|j| ((j as f32) * 0.021).cos() * 0.5).collect();
        let sinks_h: Vec<f32> = (0..nh).map(|h| -1.5 + (h as f32) * 0.1).collect();
        let d_qa = ctx.alloc_bytes(qa_h.len() * 4).unwrap();
        let d_cache = ctx.alloc_bytes(cache_h.len() * 4).unwrap();
        let d_sinks = ctx.alloc_bytes(sinks_h.len() * 4).unwrap();
        let d_ctx = ctx.alloc_bytes(nh * 512 * 4).unwrap();
        d_qa.upload_async(&qa_h, &stream).unwrap();
        d_cache.upload_async(&cache_h, &stream).unwrap();
        d_sinks.upload_async(&sinks_h, &stream).unwrap();
        let (mut pqa, mut pca, mut psi, mut pctx) = (
            d_qa.as_device_ptr(), d_cache.as_device_ptr(), d_sinks.as_device_ptr(), d_ctx.as_device_ptr(),
        );
        let (mut nh_i, mut nk_i, mut sc_attn) = (nh as i32, nk as i32, 0.0625f32);
        unsafe {
            let mut args: [*mut c_void; 7] = [
                &mut pqa as *mut _ as *mut c_void, &mut pca as *mut _ as *mut c_void,
                &mut psi as *mut _ as *mut c_void, &mut pctx as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void, &mut nk_i as *mut _ as *mut c_void,
                &mut sc_attn as *mut _ as *mut c_void,
            ];
            k_mla.launch((nh as u32, 1, 1), (256, 1, 1), 0, &stream, &mut args).unwrap();
        }
        let mut ctx_got = vec![0.0f32; nh * 512];
        d_ctx.download_async(&mut ctx_got, &stream).unwrap();
        stream.synchronize().unwrap();
        let mut ctx_ref = vec![0.0f64; nh * 512];
        for h in 0..nh {
            let qr = &qa_h[h * 576..(h + 1) * 576];
            let mut sc = vec![0.0f64; nk];
            let mut mx = sinks_h[h] as f64;
            for kp in 0..nk {
                let kr = &cache_h[kp * 576..(kp + 1) * 576];
                let d: f64 = (0..576).map(|j| (qr[j] as f64) * (kr[j] as f64)).sum();
                sc[kp] = d * 0.0625;
                if sc[kp] > mx { mx = sc[kp]; }
            }
            let mut l = (sinks_h[h] as f64 - mx).exp();
            for kp in 0..nk {
                let w = (sc[kp] - mx).exp();
                l += w;
                for d in 0..512 {
                    ctx_ref[h * 512 + d] += w * (cache_h[kp * 576 + d] as f64);
                }
            }
            for d in 0..512 { ctx_ref[h * 512 + d] /= l; }
        }
        let (rel_mla, max_mla) = rel_l2_f64(&ctx_got, &ctx_ref);
        println!("  [parity MLA online-sink NH={nh} NK={nk}] rel_l2={rel_mla:.3e} max_abs={max_mla:.3e}");
        assert!(max_mla < 1e-5, "MLA max_abs={max_mla}");
    }

    println!("\nBenchmarking Hy4-Flash trunk shapes (reps={reps}):");
    let mut sum_3072_s8_ms = [0.0f64; 3];
    let mut sum_1536_s8_ms = [0.0f64; 3];
    let mut sum_16384_s8_ms = [0.0f64; 3];
    let mut lm_head_ms = [0.0f64; 3];
    for &(shape_idx, label, code, func, n, k) in &[
        (0usize, "3072x3072 S8_K", SkCode::S8K, &k_s8k, 3072usize, 3072usize),
        (1usize, "3072x3072 S4_K", SkCode::S4K, &k_s4k, 3072usize, 3072usize),
        (2usize, "1536x3072 S8_K", SkCode::S8K, &k_s8k, 1536usize, 3072usize),
        (3usize, "3072x16384 S8_K", SkCode::S8K, &k_s8k, 3072usize, 16384usize),
        (4usize, "120832x3072 S8_K (lm_head)", SkCode::S8K, &k_s8k, 120832usize, 3072usize),
    ] {
        let w_host = fill_sk_matrix(code, n, k, 0xCAFE_BEEF + n as u64);
        let d_w = ctx.alloc_bytes(w_host.len()).unwrap();
        d_w.upload_async(&w_host, &stream).unwrap();

        let max_m = 8usize;
        let d_x = ctx.alloc_bytes(max_m * k * 4).unwrap();
        let d_qs1 = ctx.alloc_bytes(max_m * (k / 4) * 4).unwrap();
        let d_d1 = ctx.alloc_bytes(max_m * (k / 64) * 4).unwrap();
        let d_s1 = ctx.alloc_bytes(max_m * (k / 64) * 4).unwrap();
        let d_qs2 = ctx.alloc_bytes(max_m * (k / 4) * 4).unwrap();
        let d_d2 = ctx.alloc_bytes(max_m * (k / 64) * 4).unwrap();
        let d_s2 = ctx.alloc_bytes(max_m * (k / 64) * 4).unwrap();
        let d_y = ctx.alloc_bytes(max_m * n * 4).unwrap();
        let x_init = vec![0.25f32; max_m * k];
        d_x.upload_async(&x_init, &stream).unwrap();
        stream.synchronize().unwrap();

        for (mi, &m) in [1usize, 4usize, 8usize].iter().enumerate() {
            let (mut k_i, mut m_i, mut n_i, mut hi_i) = (k as i32, m as i32, n as i32, 0i32);
            let (mut p_x, mut p_w, mut p_y) = (d_x.as_device_ptr(), d_w.as_device_ptr(), d_y.as_device_ptr());
            let (mut p_q1, mut p_d1, mut p_s1) = (d_qs1.as_device_ptr(), d_d1.as_device_ptr(), d_s1.as_device_ptr());
            let (mut p_q2, mut p_d2, mut p_s2) = (d_qs2.as_device_ptr(), d_d2.as_device_ptr(), d_s2.as_device_ptr());
            let mut gp: [*mut c_void; 12] = [
                &mut p_w as *mut _ as *mut c_void, &mut p_q1 as *mut _ as *mut c_void,
                &mut p_d1 as *mut _ as *mut c_void, &mut p_s1 as *mut _ as *mut c_void,
                &mut p_q2 as *mut _ as *mut c_void, &mut p_d2 as *mut _ as *mut c_void,
                &mut p_s2 as *mut _ as *mut c_void, &mut p_y as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void, &mut k_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void, &mut hi_i as *mut _ as *mut c_void,
            ];
            let mut qp: [*mut c_void; 10] = [
                &mut p_x as *mut _ as *mut c_void, &mut p_q1 as *mut _ as *mut c_void,
                &mut p_d1 as *mut _ as *mut c_void, &mut p_s1 as *mut _ as *mut c_void,
                &mut p_q2 as *mut _ as *mut c_void, &mut p_d2 as *mut _ as *mut c_void,
                &mut p_s2 as *mut _ as *mut c_void, &mut k_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void, &mut hi_i as *mut _ as *mut c_void,
            ];

            stream.begin_capture().unwrap();
            unsafe {
                k_quant.launch(((k / 64) as u32, m as u32, 1), (32, 1, 1), 0, &stream, &mut qp).unwrap();
                func.launch((((n + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, &stream, &mut gp).unwrap();
            }
            let gexec = stream.end_capture_instantiate().unwrap();
            for _ in 0..3 { gexec.launch(&stream).unwrap(); }
            stream.synchronize().unwrap();

            let mut times_ms = Vec::with_capacity(reps);
            for _ in 0..reps {
                let ev0 = ctx.new_event().unwrap();
                let ev1 = ctx.new_event().unwrap();
                ev0.record(&stream).unwrap();
                gexec.launch(&stream).unwrap();
                ev1.record(&stream).unwrap();
                ev1.synchronize().unwrap();
                times_ms.push(ev1.elapsed_ms_since(&ev0).unwrap() as f64);
            }
            times_ms.sort_by(|a, b| a.total_cmp(b));
            let med = times_ms[times_ms.len() / 2];
            let gbps = (w_host.len() as f64 / 1e9) / (med * 1e-3);
            println!("  [{label}] M={m}: {med:.3} ms ({gbps:.1} GB/s, {:.2} MB weights)", w_host.len() as f64 / 1e6);
            match shape_idx {
                0 => sum_3072_s8_ms[mi] = med,
                2 => sum_1536_s8_ms[mi] = med,
                3 => sum_16384_s8_ms[mi] = med,
                4 => lm_head_ms[mi] = med,
                _ => {}
            }
        }
    }
    println!("\nProjected 42-layer Hy4-Flash GPU trunk GEMV-only time (CUDA Graph, S8_K upper bound):");
    for (mi, &m) in [1usize, 4usize, 8usize].iter().enumerate() {
        let proj_ms = 36.0 * sum_16384_s8_ms[mi]
            + 205.0 * sum_1536_s8_ms[mi]
            + 82.0 * sum_3072_s8_ms[mi]
            + lm_head_ms[mi];
        let tok_s = (m as f64) / (proj_ms * 1e-3);
        println!("  [M={m}] projected GPU trunk GEMV: {proj_ms:.2} ms -> {tok_s:.1} agg tok/s (trunk ceiling)");
    }
    Ok(())
}
