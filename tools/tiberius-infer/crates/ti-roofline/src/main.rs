use std::path::PathBuf;
use std::time::Instant;
use ti_roofline::{
    active_cpu_tier, dot_q8_1_int4, dot_q8_1_int4_scalar, dot_q8_1_int8, dot_q8_1_int8_scalar,
    io_bench::{benchmark_optane_paths, ensure_test_file},
    quantize_q4_g64, quantize_q8_1_g64, quantize_q8_g64, BlockQ4G64, BlockQ8G64, BlockQ8_1G64,
};

fn median_f64(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn run_cpu_bench(reps: usize) {
    let rows = 1536usize;
    let cols = 1536usize;
    let nb = cols / 64;

    let mut x_f32 = vec![0.0f32; cols];
    for (i, v) in x_f32.iter_mut().enumerate() {
        *v = ((i as f32) * 0.017).sin();
    }
    let mut x_q8 = vec![
        BlockQ8_1G64 {
            qs: [0; 64],
            d: 0.0,
            s: 0.0,
        };
        nb
    ];
    quantize_q8_1_g64(&x_f32, &mut x_q8);

    let mut w_f32 = vec![0.0f32; rows * cols];
    for (i, v) in w_f32.iter_mut().enumerate() {
        *v = ((i as f32) * 0.0031).cos() * 0.5;
    }
    let mut w_q4 = vec![
        BlockQ4G64 {
            d: 0.0,
            qs: [0; 32],
        };
        rows * nb
    ];
    let mut w_q8 = vec![
        BlockQ8G64 {
            d: 0.0,
            qs: [0; 64],
        };
        rows * nb
    ];
    quantize_q4_g64(&w_f32, &mut w_q4);
    quantize_q8_g64(&w_f32, &mut w_q8);

    let r4_fast = dot_q8_1_int4(&w_q4[..nb], &x_q8);
    let r4_ref = dot_q8_1_int4_scalar(&w_q4[..nb], &x_q8);
    let r8_fast = dot_q8_1_int8(&w_q8[..nb], &x_q8);
    let r8_ref = dot_q8_1_int8_scalar(&w_q8[..nb], &x_q8);
    assert!((r4_fast - r4_ref).abs() / (r4_ref.abs() + 1e-6) < 1e-5);
    assert!((r8_fast - r8_ref).abs() / (r8_ref.abs() + 1e-6) < 1e-5);

    println!("CPU kernel tier: {:?}", active_cpu_tier());

    let iters = 64usize;
    let mut q4_ms = Vec::with_capacity(reps);
    let mut q8_ms = Vec::with_capacity(reps);
    let mut sink = 0.0f32;

    for _ in 0..reps {
        let t0 = Instant::now();
        for _ in 0..iters {
            for r in 0..rows {
                sink += dot_q8_1_int4(&w_q4[r * nb..(r + 1) * nb], &x_q8);
            }
        }
        q4_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

        let t1 = Instant::now();
        for _ in 0..iters {
            for r in 0..rows {
                sink += dot_q8_1_int8(&w_q8[r * nb..(r + 1) * nb], &x_q8);
            }
        }
        q8_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
    }

    let med4 = median_f64(q4_ms);
    let med8 = median_f64(q8_ms);
    let bytes4 = (iters * rows * nb * core::mem::size_of::<BlockQ4G64>()) as f64;
    let bytes8 = (iters * rows * nb * core::mem::size_of::<BlockQ8G64>()) as f64;
    let gbps4 = (bytes4 / 1e9) / (med4 * 1e-3);
    let gbps8 = (bytes8 / 1e9) / (med8 * 1e-3);
    let gops4 = (2.0 * (iters * rows * cols) as f64 / 1e9) / (med4 * 1e-3);
    let gops8 = (2.0 * (iters * rows * cols) as f64 / 1e9) / (med8 * 1e-3);

    println!(
        "  [1-thread] Q8_1 x INT4 ({}x{} x{}): {:.2} ms -> {:.1} GB/s weight, {:.1} GOPS (sink={:.2e})",
        rows, cols, iters, med4, gbps4, gops4, sink
    );
    println!(
        "  [1-thread] Q8_1 x INT8 ({}x{} x{}): {:.2} ms -> {:.1} GB/s weight, {:.1} GOPS",
        rows, cols, iters, med8, gbps8, gops8
    );
}

fn req_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("{flag} requires a value"))
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let mut do_cpu = false;
    let mut do_io = false;
    let mut file_path = PathBuf::from("/tmp/ti-roofline-io.bin");
    let mut size_mib = 128usize;
    let mut pages = 32_768usize;
    let mut reps = 7usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--cpu" => do_cpu = true,
            "--io" => do_io = true,
            "--all" => {
                do_cpu = true;
                do_io = true;
            }
            "--file" => {
                file_path = PathBuf::from(req_arg(&args, &mut i, "--file")?);
            }
            "--size-mib" => {
                let s = req_arg(&args, &mut i, "--size-mib")?;
                size_mib = s.parse().map_err(|_| format!("invalid --size-mib: {s}"))?;
            }
            "--pages" => {
                let s = req_arg(&args, &mut i, "--pages")?;
                pages = s.parse().map_err(|_| format!("invalid --pages: {s}"))?;
            }
            "--reps" => {
                let s = req_arg(&args, &mut i, "--reps")?;
                reps = s.parse().map_err(|_| format!("invalid --reps: {s}"))?;
            }
            "-h" | "--help" => {
                println!(
                    "ti-roofline [--cpu] [--io] [--all] [--file PATH] [--size-mib N] [--pages N] [--reps N]"
                );
                return Ok(());
            }
            other => return Err(format!("unknown arg: {other}")),
        }
        i += 1;
    }

    if size_mib == 0 || pages == 0 || reps == 0 {
        return Err("--size-mib, --pages, and --reps must be >= 1".to_string());
    }

    if !do_cpu && !do_io {
        do_cpu = true;
    }

    if do_cpu {
        run_cpu_bench(reps);
    }

    if do_io {
        let size_bytes = size_mib
            .checked_mul(1024 * 1024)
            .ok_or_else(|| "size_mib overflow".to_string())?;
        ensure_test_file(&file_path, size_bytes)
            .map_err(|e| format!("prepare benchmark file: {e}"))?;
        for &threads in &[1usize, 8usize] {
            let s = benchmark_optane_paths(&file_path, size_bytes, pages, threads, reps)
                .map_err(|e| format!("benchmark_optane_paths failed: {e}"))?;
            println!(
                "  [IO {}T, direct={}] O_DIRECT 4K: {:.2} ms ({:.2} GB/s) | mmap 4K: {:.2} ms ({:.2} GB/s) | mmap 100B: {:.2} ms ({:.2} M row/s)",
                s.threads,
                s.direct_enabled,
                s.o_direct_4k_median_ms,
                s.o_direct_4k_gbps,
                s.mmap_4k_median_ms,
                s.mmap_4k_gbps,
                s.mmap_100b_median_ms,
                s.mmap_100b_miops,
            );
        }
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(2);
    }
}
