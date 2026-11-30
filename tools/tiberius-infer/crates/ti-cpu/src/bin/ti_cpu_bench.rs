use std::path::PathBuf;
use std::time::Instant;
use ti_cpu::{
    active_cpu_moe_isa, expert_forward_f64_oracle, Hy4ExpertArena, MoePool, SkCode, HY4_D, HY4_E,
    HY4_TOPK,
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

fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn main() {
    if let Err(e) = run() {
        eprintln!("ti-cpu-bench error: {e}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let mut strata_path: Option<PathBuf> = None;
    let mut max_layers: Option<usize> = None;
    let mut threads = 12usize;
    let mut reps = 7usize;
    let mut hi = false;
    let mut synthetic = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--strata" => {
                strata_path = Some(PathBuf::from(next_arg(&args, &mut i, "--strata")?));
            }
            "--layers" => {
                let raw = next_arg(&args, &mut i, "--layers")?;
                max_layers = Some(raw.parse().map_err(|_| format!("invalid --layers: {raw}"))?);
            }
            "--threads" => {
                let raw = next_arg(&args, &mut i, "--threads")?;
                threads = raw.parse().map_err(|_| format!("invalid --threads: {raw}"))?;
            }
            "--reps" => {
                let raw = next_arg(&args, &mut i, "--reps")?;
                reps = raw.parse().map_err(|_| format!("invalid --reps: {raw}"))?;
            }
            "--hi" => hi = true,
            "--synthetic" => synthetic = true,
            "-h" | "--help" => {
                println!(
                    "Usage: ti-cpu-bench (--strata SQ128.strata | --synthetic) [--layers N] [--threads 12] [--reps 7] [--hi]"
                );
                return Ok(());
            }
            other => {
                return Err(format!("unknown arg: {other}"));
            }
        }
        i += 1;
    }

    let t_load0 = Instant::now();
    let arena = if synthetic {
        Hy4ExpertArena::from_synthetic(max_layers.unwrap_or(2), SkCode::S4K, SkCode::S4K, 0xABCD_1234)?
    } else {
        let p = strata_path.ok_or_else(|| "--strata is required (or pass --synthetic)".to_string())?;
        Hy4ExpertArena::load_strata(&p, max_layers)?
    };
    let load_s = t_load0.elapsed().as_secs_f64();

    let pool = MoePool::new(threads);
    println!(
        "ti-cpu-bench: ISA={:?}, threads={} (pinned={:?}), layers={}, arena={:.2} GiB (loaded in {:.2} s, {:.2} GB/s), act={}",
        active_cpu_moe_isa(),
        pool.n_threads(),
        pool.pinned_cpus(),
        arena.n_layers(),
        arena.arena_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        load_s,
        (arena.arena_bytes() as f64 / 1e9) / load_s.max(1e-6),
        if hi { "hi(2xQ8_1)" } else { "q8" }
    );

    let mut z1 = vec![0.0f32; HY4_D];
    for (idx, v) in z1.iter_mut().enumerate() {
        *v = ((idx as f32) * 0.017).sin() * 0.9;
    }
    let eids1: Vec<i32> = (0..HY4_TOPK as i32).collect();
    let w1 = vec![1.0f32 / (HY4_TOPK as f32); HY4_TOPK];
    let mut zout1 = vec![0.0f32; HY4_D];
    pool.forward_layer(&arena, 0, 1, &z1, &eids1, &w1, &mut zout1, true, 2);

    let mut ref_out = vec![0.0f64; HY4_D];
    for &eid in &eids1 {
        let (meta, body) = arena.expert(0, eid as usize).unwrap();
        let e_ref = expert_forward_f64_oracle(body, meta, &z1);
        for d in 0..HY4_D {
            ref_out[d] += (w1[0] as f64) * (e_ref[d] as f64);
        }
    }
    let mut err_l2 = 0.0f64;
    let mut ref_l2 = 0.0f64;
    for d in 0..HY4_D {
        let diff = (zout1[d] as f64) - ref_out[d];
        err_l2 += diff * diff;
        ref_l2 += ref_out[d] * ref_out[d];
    }
    let rel_l2 = (err_l2 / (ref_l2 + 1e-12)).sqrt();
    println!("Oracle parity (layer 0, M=1, hi=2xQ8_1 vs f64): rel_l2={rel_l2:.3e}");

    let bench_layers = arena.n_layers();
    for &m in &[1usize, 4usize, 8usize] {
        let z = vec![0.25f32; m * HY4_D];
        let mut z_out = vec![0.0f32; m * HY4_D];
        let w = vec![1.0f32 / (HY4_TOPK as f32); m * HY4_TOPK];
        let mut layer_eids = Vec::with_capacity(bench_layers);
        let mut layer_bytes = Vec::with_capacity(bench_layers);
        let mut prng = 0x517C_C1B7_2722_0A95u64 ^ (m as u64);
        for l in 0..bench_layers {
            let mut le = vec![0i32; m * HY4_TOPK];
            let mut seen = [false; HY4_E];
            let mut bytes = 0usize;
            for t in 0..m {
                for s in 0..HY4_TOPK {
                    prng = prng.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let e = ((prng >> 32) as usize) % HY4_E;
                    le[t * HY4_TOPK + s] = e as i32;
                    if !seen[e] {
                        seen[e] = true;
                        if let Some((meta, _)) = arena.expert(l, e) {
                            bytes += meta.body_bytes;
                        }
                    }
                }
            }
            layer_eids.push(le);
            layer_bytes.push(bytes);
        }
        let total_bytes: usize = layer_bytes.iter().sum();

        for l in 0..bench_layers {
            pool.forward_layer(&arena, l, m, &z, &layer_eids[l], &w, &mut z_out, hi, 2);
        }

        let mut ms_samples = Vec::with_capacity(reps);
        for _ in 0..reps {
            let t0 = Instant::now();
            for l in 0..bench_layers {
                pool.forward_layer(&arena, l, m, &z, &layer_eids[l], &w, &mut z_out, hi, 2);
            }
            ms_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let med_ms = median_f64(ms_samples);
        let gbps = (total_bytes as f64 / 1e9) / (med_ms * 1e-3);
        let scale_41 = 41.0 / (bench_layers as f64);
        let proj_41_ms = med_ms * scale_41;
        let agg_tok_s = (m as f64) / (proj_41_ms * 1e-3);
        println!(
            "  [M={m}] {bench_layers} layers ({:.2} GB unique weights): {:.2} ms -> {:.2} GB/s | 41-layer MoE-only: {:.2} ms ({:.2} agg tok/s)",
            total_bytes as f64 / 1e9,
            med_ms,
            gbps,
            proj_41_ms,
            agg_tok_s
        );
    }
    Ok(())
}
