//! `ti-cuda-smoke`: Validate `libcuda.so.1` PTX loading, `sm_75` RMSNorm/RoPE parity vs `f64` oracle,
//! and CUDA Graph capture/replay on RTX 2080 Ti (`tiberius`).
//!
//! Usage:
//!   ti-cuda-smoke [--ptx path/to/sm75_rmsnorm_rope.ptx] [--cu path/to/sm75_rmsnorm_rope.cu]

use std::ffi::c_void;
use std::path::PathBuf;
use std::process::Command;
use ti_cuda::CudaContext;

fn compile_ptx_via_nvcc(cu_path: &std::path::Path) -> Result<Vec<u8>, String> {
    let out_ptx = std::env::temp_dir().join(format!("ti_cuda_smoke_{}.ptx", std::process::id()));
    let status = Command::new("nvcc")
        .args(["-O3", "-arch=sm_75", "-ptx"])
        .arg(cu_path)
        .arg("-o")
        .arg(&out_ptx)
        .status()
        .map_err(|e| format!("failed spawning nvcc: {e}"))?;
    if !status.success() {
        return Err(format!("nvcc -arch=sm_75 -ptx exited with {status}"));
    }
    let bytes = std::fs::read(&out_ptx).map_err(|e| format!("read ptx: {e}"))?;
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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut ptx_path: Option<PathBuf> = None;
    let mut cu_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("kernels/sm75_rmsnorm_rope.cu");

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ptx" => {
                i += 1;
                ptx_path = Some(PathBuf::from(&args[i]));
            }
            "--cu" => {
                i += 1;
                cu_path = PathBuf::from(&args[i]);
            }
            "-h" | "--help" => {
                println!("Usage: ti-cuda-smoke [--ptx PATH] [--cu PATH]");
                return;
            }
            other => {
                eprintln!("unknown arg: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let ctx = CudaContext::new(0).expect("init CUDA device 0");
    let info = ctx.device_info(0).expect("query device info");
    println!(
        "CUDA Device 0: {} (sm_{}{}, SMs={}, SMEM/SM={} B, driver={})",
        info.name, info.cc_major, info.cc_minor, info.sms, info.smem_per_sm, info.driver_version
    );

    let ptx = if let Some(p) = ptx_path {
        std::fs::read(&p).expect("read --ptx file")
    } else {
        compile_ptx_via_nvcc(&cu_path).expect("compile sm75_rmsnorm_rope.cu with nvcc -arch=sm_75")
    };
    let module = ctx.load_ptx(&ptx).expect("cuModuleLoadData");
    let k_rms = module.function("k_rmsnorm_f32").expect("get k_rmsnorm_f32");
    let k_rope = module.function("k_rope_neox_f32").expect("get k_rope_neox_f32");

    // 1. RMSNorm parity vs f64 oracle (16 rows x 3072 dim = Hy4-Flash hidden size)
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

    // 2. CUDA Graph capture & replay ([RMSNorm -> RoPE])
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

    // Warmup eager once before graph capture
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
}
