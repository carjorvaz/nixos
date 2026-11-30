use std::ffi::c_void;
use std::path::PathBuf;
use std::process::Command;
use ti_cuda::CudaContext;

fn find_nvcc() -> PathBuf {
    if let Ok(p) = std::env::var("CUDA_NVCC") {
        if !p.is_empty() && std::path::Path::new(&p).exists() {
            return PathBuf::from(p);
        }
    }
    for var in ["CUDA_HOME", "CUDA_PATH", "TI_CUDA_HOME"] {
        if let Ok(home) = std::env::var(var) {
            if !home.is_empty() {
                let p = std::path::Path::new(&home).join("bin/nvcc");
                if p.exists() {
                    return p;
                }
            }
        }
    }
    PathBuf::from("nvcc")
}

fn compile_ptx_via_nvcc(cu_path: &std::path::Path) -> Result<Vec<u8>, String> {
    let out_ptx = std::env::temp_dir().join(format!("ti_cuda_smoke_{}.ptx", std::process::id()));
    let nvcc = find_nvcc();
    let status = Command::new(&nvcc)
        .args(["-O3", "-arch=sm_75", "-ptx"])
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
    Ok(bytes)
}

fn rmsnorm_f64_oracle(x: &[f32], w: &[f32], dim: usize, eps: f32) -> Vec<f32> {
    let rows = x.len() / dim;
    let mut y = vec![0.0f32; x.len()];
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let mut s = 0.0f64;
        for &v in xr {
            let vd = v as f64;
            s += vd * vd;
        }
        let inv = 1.0f64 / (s / (dim as f64) + (eps as f64)).sqrt();
        for c in 0..dim {
            y[r * dim + c] = ((xr[c] as f64) * inv * (w[c] as f64)) as f32;
        }
    }
    y
}

fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn main() {
    if let Err(e) = run() {
        eprintln!("ti-cuda-smoke error: {e}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let mut ptx_path: Option<PathBuf> = None;
    let mut cu_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("kernels/sm75_rmsnorm_rope.cu");

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ptx" => {
                ptx_path = Some(PathBuf::from(next_arg(&args, &mut i, "--ptx")?));
            }
            "--cu" => {
                cu_path = PathBuf::from(next_arg(&args, &mut i, "--cu")?);
            }
            "-h" | "--help" => {
                println!("Usage: ti-cuda-smoke [--ptx PATH] [--cu PATH]");
                return Ok(());
            }
            other => {
                return Err(format!("unknown arg: {other}"));
            }
        }
        i += 1;
    }

    let ctx = CudaContext::new(0)?;
    let info = ctx.device_info(0)?;
    println!(
        "CUDA Device 0: {} (sm_{}{}, SMs={}, SMEM/SM={} B, driver={})",
        info.name, info.cc_major, info.cc_minor, info.sms, info.smem_per_sm, info.driver_version
    );

    let ptx = if let Some(p) = ptx_path {
        std::fs::read(&p).map_err(|e| format!("read --ptx {}: {e}", p.display()))?
    } else {
        compile_ptx_via_nvcc(&cu_path)?
    };
    let module = ctx.load_ptx(&ptx)?;
    let k_rms = module.function("k_rmsnorm_f32")?;
    let k_rope = module.function("k_rope_neox_f32")?;

    let rows = 16usize;
    let dim = 3072usize;
    let eps = 1e-5f32;
    let mut h_x = vec![0.0f32; rows * dim];
    let mut h_w = vec![0.0f32; dim];
    for (idx, v) in h_x.iter_mut().enumerate() {
        *v = ((idx as f32) * 0.013).sin() * 2.5;
    }
    for (idx, v) in h_w.iter_mut().enumerate() {
        *v = 0.8 + 0.4 * ((idx as f32) * 0.007).cos();
    }
    let oracle = rmsnorm_f64_oracle(&h_x, &h_w, dim, eps);

    let d_x = ctx.alloc_bytes(rows * dim * 4).unwrap();
    let d_w = ctx.alloc_bytes(dim * 4).unwrap();
    let d_y = ctx.alloc_bytes(rows * dim * 4).unwrap();
    let d_pos = ctx.alloc_bytes(rows * 4).unwrap();
    let stream = ctx.new_stream().unwrap();

    d_x.upload_async(&h_x, &stream).unwrap();
    d_w.upload_async(&h_w, &stream).unwrap();
    let h_pos: Vec<i32> = (0..rows as i32).collect();
    d_pos.upload_async(&h_pos, &stream).unwrap();

    let mut d_x_p = d_x.as_device_ptr();
    let mut d_w_p = d_w.as_device_ptr();
    let mut d_y_p = d_y.as_device_ptr();
    let mut d_pos_p = d_pos.as_device_ptr();
    let mut dim_i = dim as i32;
    let mut eps_f = eps;

    let mut rms_params: [*mut c_void; 5] = [
        &mut d_x_p as *mut _ as *mut c_void,
        &mut d_w_p as *mut _ as *mut c_void,
        &mut d_y_p as *mut _ as *mut c_void,
        &mut dim_i as *mut _ as *mut c_void,
        &mut eps_f as *mut _ as *mut c_void,
    ];
    unsafe {
        k_rms
            .launch((rows as u32, 1, 1), (256, 1, 1), 0, &stream, &mut rms_params)
            .unwrap();
    }
    let mut got_eager = vec![0.0f32; rows * dim];
    d_y.download_async(&mut got_eager, &stream).unwrap();
    stream.synchronize().unwrap();

    let mut max_abs = 0.0f32;
    for (g, r) in got_eager.iter().zip(oracle.iter()) {
        max_abs = max_abs.max((g - r).abs());
    }
    println!("RMSNorm sm_75 vs f64 oracle (rows={rows}, dim={dim}): max_abs_err={max_abs:.3e}");
    assert!(max_abs < 1e-5, "RMSNorm max_abs_err {max_abs} >= 1e-5");

    let mut n_tok_i = rows as i32;
    let mut n_heads_i = 48i32;
    let mut head_dim_i = 64i32;
    let mut rot_dim_i = 64i32;
    let mut theta_f = 10000.0f32;
    let rope_total = (rows * 48 * 32) as u32;
    let rope_blocks = rope_total.div_ceil(256);
    let mut rope_params: [*mut c_void; 7] = [
        &mut d_y_p as *mut _ as *mut c_void,
        &mut n_tok_i as *mut _ as *mut c_void,
        &mut n_heads_i as *mut _ as *mut c_void,
        &mut head_dim_i as *mut _ as *mut c_void,
        &mut rot_dim_i as *mut _ as *mut c_void,
        &mut d_pos_p as *mut _ as *mut c_void,
        &mut theta_f as *mut _ as *mut c_void,
    ];

    unsafe {
        k_rms
            .launch((rows as u32, 1, 1), (256, 1, 1), 0, &stream, &mut rms_params)
            .unwrap();
        k_rope
            .launch((rope_blocks, 1, 1), (256, 1, 1), 0, &stream, &mut rope_params)
            .unwrap();
    }
    let mut eager_both = vec![0.0f32; rows * dim];
    d_y.download_async(&mut eager_both, &stream).unwrap();
    stream.synchronize().unwrap();

    stream.begin_capture().unwrap();
    unsafe {
        k_rms
            .launch((rows as u32, 1, 1), (256, 1, 1), 0, &stream, &mut rms_params)
            .unwrap();
        k_rope
            .launch((rope_blocks, 1, 1), (256, 1, 1), 0, &stream, &mut rope_params)
            .unwrap();
    }
    let graph = stream.end_capture_instantiate().unwrap();

    let ev0 = ctx.new_event().unwrap();
    let ev1 = ctx.new_event().unwrap();
    ev0.record(&stream).unwrap();
    for _ in 0..100 {
        graph.launch(&stream).unwrap();
    }
    ev1.record(&stream).unwrap();
    ev1.synchronize().unwrap();
    let elapsed_ms = ev1.elapsed_ms_since(&ev0).unwrap();

    let mut graph_both = vec![0.0f32; rows * dim];
    d_y.download_async(&mut graph_both, &stream).unwrap();
    stream.synchronize().unwrap();

    assert_eq!(
        eager_both, graph_both,
        "CUDA Graph output must be bit-identical to eager replay"
    );
    println!(
        "CUDA Graph [RMSNorm -> RoPE] 100x replay: {:.2} us/step (bit-exact vs eager)",
        (elapsed_ms * 1000.0) / 100.0
    );
    Ok(())
}
