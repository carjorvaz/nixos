use ti_cuda::cublas::{
    LibCublas, CUBLAS_COMPUTE_32F, CUBLAS_OP_N, CUBLAS_OP_T, CUDA_R_16F, CUDA_R_32F,
};
use ti_cuda::{MoeJobDesc, NVCC_SM75_FLAGS, TIBERIUS_SM75};
use ti_roofline::io_bench::{benchmark_optane_paths, ensure_test_file};
use ti_roofline::{
    dot_q8_1_int4, dot_q8_1_int4_portable, dot_q8_1_int4_raw_i32_scalar,
    dot_q8_1_int4_raw_i32_vnni, dot_q8_1_int4_scalar, dot_q8_1_int8, dot_q8_1_int8_portable,
    dot_q8_1_int8_biased_raw_i32_scalar, dot_q8_1_int8_biased_raw_i32_vnni, dot_q8_1_int8_scalar,
    quantize_q4_g64, quantize_q8_1_g64, quantize_q8_g64, BlockQ4G64, BlockQ8G64, BlockQ8_1G64,
};

use crate::harness::{
    check_close_f64, check_invariant, SimConfig, SimFailure, SimReport, SimRng, TempFileGuard,
};

const SUITE: &str = "diff_roofline_cuda";

const REGRESSION_SEEDS: [u64; 3] = [
    0x51a0_0000_0000_0192,
    0x51a0_0000_0000_1510,
    0x51a0_0000_0000_086f,
];

fn independent_dot_q8_1_int4_f64(w: &[BlockQ4G64], x: &[BlockQ8_1G64]) -> (f64, i64) {
    let mut sum_f64 = 0.0f64;
    let mut raw_i64 = 0i64;
    for (wb, xb) in w.iter().zip(x.iter()) {
        let mut bsum = 0i64;
        for j in 0..32 {
            let byte = wb.qs[j];
            let lo = (byte & 0x0F) as i64;
            let hi = (byte >> 4) as i64;
            bsum += lo * (xb.qs[2 * j] as i64) + hi * (xb.qs[2 * j + 1] as i64);
        }
        raw_i64 += bsum;
        sum_f64 += (wb.d as f64) * ((xb.d as f64) * (bsum as f64) - 8.0 * (xb.s as f64));
    }
    (sum_f64, raw_i64)
}

fn independent_dot_q8_1_int8_f64(w: &[BlockQ8G64], x: &[BlockQ8_1G64]) -> (f64, i64) {
    let mut sum_f64 = 0.0f64;
    let mut raw_biased_i64 = 0i64;
    for (wb, xb) in w.iter().zip(x.iter()) {
        let mut bsum = 0i64;
        for j in 0..64 {
            let w_u = ((wb.qs[j] as i32) + 128) as i64;
            bsum += w_u * (xb.qs[j] as i64);
        }
        raw_biased_i64 += bsum;
        sum_f64 += (wb.d as f64) * ((xb.d as f64) * (bsum as f64) - 128.0 * (xb.s as f64));
    }
    (sum_f64, raw_biased_i64)
}

fn run_roofline_vnni_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "q8_1_int4_int8_vs_f64_oracle";
    let mut rng = SimRng::new(seed ^ 0x700F_0001);
    let nb = rng.range_usize(2, 24);
    let dim = nb * 64;

    let x_f32: Vec<f32> = (0..dim).map(|_| rng.signed_f32(3.5)).collect();
    let w4_f32: Vec<f32> = (0..dim).map(|_| rng.signed_f32(0.75)).collect();
    let w8_f32: Vec<f32> = (0..dim).map(|_| rng.signed_f32(0.75)).collect();

    let mut x_q8 = vec![BlockQ8_1G64 { qs: [0; 64], d: 0.0, s: 0.0 }; nb];
    let mut w_q4 = vec![BlockQ4G64 { d: 0.0, qs: [0; 32] }; nb];
    let mut w_q8 = vec![BlockQ8G64 { d: 0.0, qs: [0; 64] }; nb];
    quantize_q8_1_g64(&x_f32, &mut x_q8);
    quantize_q4_g64(&w4_f32, &mut w_q4);
    quantize_q8_g64(&w8_f32, &mut w_q8);

    let (ind_q4, ind_raw4) = independent_dot_q8_1_int4_f64(&w_q4, &x_q8);
    let (ind_q8, ind_raw8) = independent_dot_q8_1_int8_f64(&w_q8, &x_q8);

    let fast_q4 = dot_q8_1_int4(&w_q4, &x_q8);
    let port_q4 = dot_q8_1_int4_portable(&w_q4, &x_q8);
    let scalar_q4 = dot_q8_1_int4_scalar(&w_q4, &x_q8);
    let raw4_sc = dot_q8_1_int4_raw_i32_scalar(&w_q4, &x_q8);

    check_close_f64(
        SUITE,
        scenario,
        seed,
        0,
        "dot_q8_1_int4 vs scalar",
        fast_q4 as f64,
        scalar_q4 as f64,
        1e-5,
        1e-5,
    )?;
    check_close_f64(
        SUITE,
        scenario,
        seed,
        10,
        "dot_q8_1_int4_portable vs scalar",
        port_q4 as f64,
        scalar_q4 as f64,
        1e-5,
        1e-5,
    )?;
    check_close_f64(
        SUITE,
        scenario,
        seed,
        1,
        "dot_q8_1_int4 vs independent f64 oracle",
        fast_q4 as f64,
        ind_q4,
        1e-4,
        1e-5,
    )?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        raw4_sc as i64 == ind_raw4,
        "INT4 raw i32 sum matches independent i64 oracle",
        || format!("scalar={raw4_sc} ind={ind_raw4}"),
    )?;

    let fast_q8 = dot_q8_1_int8(&w_q8, &x_q8);
    let port_q8 = dot_q8_1_int8_portable(&w_q8, &x_q8);
    let scalar_q8 = dot_q8_1_int8_scalar(&w_q8, &x_q8);
    let raw8_sc = dot_q8_1_int8_biased_raw_i32_scalar(&w_q8, &x_q8);
    check_close_f64(
        SUITE,
        scenario,
        seed,
        3,
        "dot_q8_1_int8 vs scalar",
        fast_q8 as f64,
        scalar_q8 as f64,
        1e-5,
        1e-5,
    )?;
    check_close_f64(
        SUITE,
        scenario,
        seed,
        11,
        "dot_q8_1_int8_portable vs scalar",
        port_q8 as f64,
        scalar_q8 as f64,
        1e-5,
        1e-5,
    )?;
    check_close_f64(
        SUITE,
        scenario,
        seed,
        4,
        "dot_q8_1_int8 vs independent f64 oracle",
        fast_q8 as f64,
        ind_q8,
        1e-4,
        1e-5,
    )?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        raw8_sc as i64 == ind_raw8,
        "INT8 biased raw i32 sum matches independent i64 oracle",
        || format!("scalar={raw8_sc} ind={ind_raw8}"),
    )?;

    if let Some(raw4_simd) = dot_q8_1_int4_raw_i32_vnni(&w_q4, &x_q8) {
        check_invariant(
            SUITE,
            scenario,
            seed,
            6,
            raw4_simd == raw4_sc,
            "AVX-512 VNNI INT4 raw sum is bit-exact with scalar",
            || format!("simd={raw4_simd} scalar={raw4_sc}"),
        )?;
    }
    if let Some(raw8_simd) = dot_q8_1_int8_biased_raw_i32_vnni(&w_q8, &x_q8) {
        check_invariant(
            SUITE,
            scenario,
            seed,
            7,
            raw8_simd == raw8_sc,
            "AVX-512 VNNI INT8 biased raw sum is bit-exact with scalar",
            || format!("simd={raw8_simd} scalar={raw8_sc}"),
        )?;
    }

    let z_f32 = vec![0.0f32; 128];
    let mut z_q8 = vec![BlockQ8_1G64 { qs: [0; 64], d: 0.0, s: 0.0 }; 2];
    quantize_q8_1_g64(&z_f32, &mut z_q8);
    let w_ext = vec![BlockQ4G64 { d: 1.5, qs: [0xF0; 32] }; 2];
    check_invariant(
        SUITE,
        scenario,
        seed,
        8,
        dot_q8_1_int4(&w_ext, &z_q8) == 0.0 && dot_q8_1_int4_raw_i32_scalar(&w_ext, &z_q8) == 0,
        "zero activations yield exact 0.0 dot product",
        || "non-zero dot on zero input".to_string(),
    )?;

    let x_const = vec![1.0f32; 64];
    quantize_q8_1_g64(&x_const, &mut z_q8[..1]);
    let w_const = vec![BlockQ4G64 { d: 0.25, qs: [0xF0; 32] }];
    check_close_f64(
        SUITE,
        scenario,
        seed,
        9,
        "extreme -8/+7 nibbles dot product",
        dot_q8_1_int4(&w_const, &z_q8[..1]) as f64,
        dot_q8_1_int4_scalar(&w_const, &z_q8[..1]) as f64,
        1e-5,
        1e-5,
    )?;

    Ok(12)
}

fn independent_signed_dot_q8_1_int4_f64(w: &[BlockQ4G64], x: &[BlockQ8_1G64]) -> f64 {
    let mut sum_f64 = 0.0f64;
    for (wb, xb) in w.iter().zip(x.iter()) {
        let mut bsum = 0i64;
        for j in 0..32 {
            let byte = wb.qs[j];
            let lo = ((byte & 0x0F) as i64) - 8;
            let hi = ((byte >> 4) as i64) - 8;
            bsum += lo * (xb.qs[2 * j] as i64) + hi * (xb.qs[2 * j + 1] as i64);
        }
        sum_f64 += (wb.d as f64) * (xb.d as f64) * (bsum as f64);
    }
    sum_f64
}

fn independent_signed_dot_q8_1_int8_f64(w: &[BlockQ8G64], x: &[BlockQ8_1G64]) -> f64 {
    let mut sum_f64 = 0.0f64;
    for (wb, xb) in w.iter().zip(x.iter()) {
        let mut bsum = 0i64;
        for j in 0..64 {
            bsum += (wb.qs[j] as i64) * (xb.qs[j] as i64);
        }
        sum_f64 += (wb.d as f64) * (xb.d as f64) * (bsum as f64);
    }
    sum_f64
}

fn run_roofline_pos_silu_dim5120_stress(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "q8_1_nonneg_post_silu_dim5120_cancellation_stress";
    let mut rng = SimRng::new(seed ^ 0x700F_5120);
    let nb = 80usize;
    let dim = nb * 64;

    let x_f32: Vec<f32> = (0..dim)
        .map(|_| {
            let u = rng.next_f32() * 3.6;
            (u / (1.0 + (-u).exp())).clamp(0.0, 3.5)
        })
        .collect();
    let sum_x: f64 = x_f32.iter().map(|&v| v as f64).sum();

    let mut w4_f32: Vec<f32> = (0..dim).map(|_| rng.signed_f32(0.75)).collect();
    let dot4: f64 = w4_f32
        .iter()
        .zip(&x_f32)
        .map(|(&w, &x)| (w as f64) * (x as f64))
        .sum();
    let shift4 = (dot4 / sum_x.max(1e-6)) as f32;
    for w in &mut w4_f32 {
        *w -= shift4;
    }

    let mut w8_f32: Vec<f32> = (0..dim).map(|_| rng.signed_f32(0.75)).collect();
    let dot8: f64 = w8_f32
        .iter()
        .zip(&x_f32)
        .map(|(&w, &x)| (w as f64) * (x as f64))
        .sum();
    let shift8 = (dot8 / sum_x.max(1e-6)) as f32;
    for w in &mut w8_f32 {
        *w -= shift8;
    }

    let mut x_q8 = vec![BlockQ8_1G64 { qs: [0; 64], d: 0.0, s: 0.0 }; nb];
    let mut w_q4 = vec![BlockQ4G64 { d: 0.0, qs: [0; 32] }; nb];
    let mut w_q8 = vec![BlockQ8G64 { d: 0.0, qs: [0; 64] }; nb];
    quantize_q8_1_g64(&x_f32, &mut x_q8);
    quantize_q4_g64(&w4_f32, &mut w_q4);
    quantize_q8_g64(&w8_f32, &mut w_q8);

    let oracle_q4 = independent_signed_dot_q8_1_int4_f64(&w_q4, &x_q8);
    let oracle_q8 = independent_signed_dot_q8_1_int8_f64(&w_q8, &x_q8);
    let fast_q4 = dot_q8_1_int4(&w_q4, &x_q8);
    let port_q4 = dot_q8_1_int4_portable(&w_q4, &x_q8);
    let scalar_q4 = dot_q8_1_int4_scalar(&w_q4, &x_q8);
    let fast_q8 = dot_q8_1_int8(&w_q8, &x_q8);
    let port_q8 = dot_q8_1_int8_portable(&w_q8, &x_q8);
    let scalar_q8 = dot_q8_1_int8_scalar(&w_q8, &x_q8);

    check_close_f64(
        SUITE,
        scenario,
        seed,
        0,
        "dim=5120 post-SiLU dot_q8_1_int4 vs signed f64 oracle",
        fast_q4 as f64,
        oracle_q4,
        1e-4,
        0.0,
    )?;
    check_close_f64(
        SUITE,
        scenario,
        seed,
        1,
        "dim=5120 post-SiLU dot_q8_1_int4_portable vs signed f64 oracle",
        port_q4 as f64,
        oracle_q4,
        1e-4,
        0.0,
    )?;
    check_close_f64(
        SUITE,
        scenario,
        seed,
        2,
        "dim=5120 post-SiLU dot_q8_1_int4 vs scalar",
        fast_q4 as f64,
        scalar_q4 as f64,
        1e-4,
        0.0,
    )?;
    check_close_f64(
        SUITE,
        scenario,
        seed,
        3,
        "dim=5120 post-SiLU dot_q8_1_int8 vs signed f64 oracle",
        fast_q8 as f64,
        oracle_q8,
        1e-4,
        0.0,
    )?;
    check_close_f64(
        SUITE,
        scenario,
        seed,
        4,
        "dim=5120 post-SiLU dot_q8_1_int8_portable vs signed f64 oracle",
        port_q8 as f64,
        oracle_q8,
        1e-4,
        0.0,
    )?;
    check_close_f64(
        SUITE,
        scenario,
        seed,
        5,
        "dim=5120 post-SiLU dot_q8_1_int8 vs scalar",
        fast_q8 as f64,
        scalar_q8 as f64,
        1e-4,
        0.0,
    )?;

    Ok(6)
}

fn run_roofline_io_checksum_parity(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "optane_mmap_vs_direct_pread_checksum";
    let guard = TempFileGuard::new("roofline_io", seed, "bin");
    let size = 4 * 1024 * 1024;
    ensure_test_file(guard.path(), size).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "ensure_test_file", e.to_string())
    })?;
    let summary = benchmark_optane_paths(guard.path(), size, 256, 1, 2).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 1, "benchmark_optane_paths", e.to_string())
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        summary.pages_per_rep == 256
            && summary.o_direct_4k_gbps > 0.0
            && summary.mmap_4k_gbps > 0.0
            && summary.mmap_100b_miops > 0.0,
        "mmap and O_DIRECT pread checksums match with positive throughput",
        || format!("{summary:?}"),
    )?;
    Ok(1)
}

fn run_cuda_abi_and_target_invariants(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "cuda_sm75_abi_and_cublas_constants";
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        CUBLAS_OP_N == 0
            && CUBLAS_OP_T == 1
            && CUDA_R_32F == 0
            && CUDA_R_16F == 2
            && CUBLAS_COMPUTE_32F == 68,
        "cuBLAS C ABI enum constants exact",
        || "cuBLAS constant mismatch".to_string(),
    )?;
    let _ = LibCublas::load();
    let ctas_per_sm = TIBERIUS_SM75.shared_mem_per_sm_bytes / TIBERIUS_SM75.dp4a_tile_smem_bytes;
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        ctas_per_sm >= 3,
        "sm_75 occupancy fits >= 3 CTAs per SM in 64 KB",
        || format!("ctas_per_sm={ctas_per_sm}"),
    )?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        core::mem::size_of::<MoeJobDesc>() == 16 && core::mem::align_of::<MoeJobDesc>() == 4,
        "MoeJobDesc C-ABI size==16 align==4",
        || format!("size={} align={}", core::mem::size_of::<MoeJobDesc>(), core::mem::align_of::<MoeJobDesc>()),
    )?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        NVCC_SM75_FLAGS.contains(&"-arch=sm_75")
            && !NVCC_SM75_FLAGS.iter().any(|f| f.contains("sm_80")),
        "NVCC flags target sm_75 strictly without sm_80",
        || format!("flags={NVCC_SM75_FLAGS:?}"),
    )?;
    Ok(4)
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);

    for &reg_seed in &REGRESSION_SEEDS {
        report.checks_passed += run_roofline_vnni_diff(reg_seed)?;
        report.ticks_total += 12;
    }
    report.checks_passed += run_roofline_pos_silu_dim5120_stress(REGRESSION_SEEDS[0])?;
    report.ticks_total += 6;

    for (idx, &seed) in cfg.seeds.iter().enumerate() {
        let mut checks = 0u64;
        checks += run_roofline_vnni_diff(seed)?;
        checks += run_roofline_pos_silu_dim5120_stress(seed)?;
        checks += run_cuda_abi_and_target_invariants(seed)?;
        if idx == 0 {
            checks += run_roofline_io_checksum_parity(seed)?;
        }
        report.seeds_run += 1;
        report.ticks_total += 18;
        report.checks_passed += checks;
    }

    Ok(report)
}
