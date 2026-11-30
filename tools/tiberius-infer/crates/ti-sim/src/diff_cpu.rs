use ti_cpu::{
    dot_sk_q8_1_row_scalar, expert_forward_f64_oracle, quantize_act_row, quantize_q8_1_g64,
    quantize_q8_1_g64_scalar, residual_blocks_q8_1, rows_gemm_dispatch, ActRow, BlockQ8_1G64,
    Hy4ExpertArena, MoePool, SkCode, HY4_D, HY4_NB, HY4_TOPK,
};
use ti_cpu::sk_formats::{S125_CODEBOOK, SUB_G};

use crate::harness::{check_close_f64, check_invariant, SimConfig, SimFailure, SimReport, SimRng};

const SUITE: &str = "diff_cpu";

const ALL_SK_CODES: [SkCode; 8] = [
    SkCode::S1_25,
    SkCode::S1_5,
    SkCode::S2K,
    SkCode::S3K,
    SkCode::S4K,
    SkCode::S5K,
    SkCode::S6K,
    SkCode::S8K,
];

fn oracle_fp16_bits_to_f64(bits: u16) -> f64 {
    let sign = if (bits & 0x8000) != 0 { -1.0f64 } else { 1.0f64 };
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            sign * 0.0
        } else {
            sign * (frac as f64) * 2.0f64.powi(-24)
        }
    } else if exp == 31 {
        if frac == 0 {
            sign * f64::INFINITY
        } else {
            f64::NAN
        }
    } else {
        sign * (1.0 + (frac as f64) / 1024.0) * 2.0f64.powi(exp - 15)
    }
}

pub fn independent_dequant_sk_row_f64(raw: &[u8], code: SkCode, ncols: usize) -> Vec<f64> {
    assert_eq!(ncols % 256, 0);
    let n_sb = ncols / 256;
    let sb_b = code.superblock_bytes();
    let mut out = vec![0.0f64; ncols];
    for s in 0..n_sb {
        let blk = &raw[s * sb_b..(s + 1) * sb_b];
        let d = oracle_fp16_bits_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
        let u = &blk[2..6];
        let pl = &blk[6..];
        let dst = &mut out[s * 256..(s + 1) * 256];
        match code {
            SkCode::S8K => {
                for g in 0..4 {
                    let eff = d * ((u[g] as f64) / 255.0);
                    for i in 0..64 {
                        dst[g * 64 + i] = ((pl[g * 64 + i] as i8) as f64) * eff;
                    }
                }
            }
            SkCode::S1_5 => {
                let mut q = [0i8; 256];
                for i in 0..51 {
                    let mut x = pl[i] as usize;
                    for j in 0..5 {
                        q[5 * i + j] = ((x % 3) as i8) - 1;
                        x /= 3;
                    }
                }
                q[255] = ((pl[51] as usize % 3) as i8) - 1;
                for g in 0..4 {
                    let eff = d * ((u[g] as f64) / 255.0);
                    for i in 0..64 {
                        dst[g * 64 + i] = (q[g * 64 + i] as f64) * eff;
                    }
                }
            }
            SkCode::S1_25 => {
                let mut q = [0i8; 256];
                for g in 0..8 {
                    let p = &pl[g * 5..g * 5 + 5];
                    let bits40 = (p[0] as u64)
                        | ((p[1] as u64) << 8)
                        | ((p[2] as u64) << 16)
                        | ((p[3] as u64) << 24)
                        | ((p[4] as u64) << 32);
                    for j in 0..8 {
                        let idx = ((bits40 >> (5 * j)) & 0x1F) as usize;
                        let base = (g * 8 + j) * 4;
                        q[base..base + 4].copy_from_slice(&S125_CODEBOOK[idx]);
                    }
                }
                let fine = [
                    0.5 + ((pl[40] & 0x0F) as f64) / 15.0,
                    0.5 + (((pl[40] >> 4) & 0x0F) as f64) / 15.0,
                    0.5 + ((pl[41] & 0x0F) as f64) / 15.0,
                    0.5 + (((pl[41] >> 4) & 0x0F) as f64) / 15.0,
                ];
                for g in 0..4 {
                    let eff = d * ((u[g] as f64) / 255.0) * fine[g];
                    for i in 0..64 {
                        dst[g * 64 + i] = (q[g * 64 + i] as f64) * eff;
                    }
                }
            }
            SkCode::S2K | SkCode::S3K | SkCode::S4K | SkCode::S5K | SkCode::S6K => {
                let mut q = [0u8; 256];
                match code {
                    SkCode::S2K => {
                        for i in 0..64 {
                            let b = pl[i];
                            q[4 * i] = b & 3;
                            q[4 * i + 1] = (b >> 2) & 3;
                            q[4 * i + 2] = (b >> 4) & 3;
                            q[4 * i + 3] = (b >> 6) & 3;
                        }
                    }
                    SkCode::S3K => {
                        for i in 0..64 {
                            let b = pl[i];
                            q[4 * i] = b & 3;
                            q[4 * i + 1] = (b >> 2) & 3;
                            q[4 * i + 2] = (b >> 4) & 3;
                            q[4 * i + 3] = (b >> 6) & 3;
                        }
                        for (i, &h) in pl[64..96].iter().enumerate() {
                            for b in 0..8 {
                                q[8 * i + b] |= ((h >> b) & 1) << 2;
                            }
                        }
                    }
                    SkCode::S4K => {
                        for i in 0..128 {
                            q[2 * i] = pl[i] & 0x0F;
                            q[2 * i + 1] = (pl[i] >> 4) & 0x0F;
                        }
                    }
                    SkCode::S5K => {
                        for i in 0..128 {
                            q[2 * i] = pl[i] & 0x0F;
                            q[2 * i + 1] = (pl[i] >> 4) & 0x0F;
                        }
                        for (i, &h) in pl[128..160].iter().enumerate() {
                            for b in 0..8 {
                                q[8 * i + b] |= ((h >> b) & 1) << 4;
                            }
                        }
                    }
                    SkCode::S6K => {
                        for i in 0..128 {
                            q[2 * i] = pl[i] & 0x0F;
                            q[2 * i + 1] = (pl[i] >> 4) & 0x0F;
                        }
                        for (i, &h) in pl[128..192].iter().enumerate() {
                            q[4 * i] |= (h & 3) << 4;
                            q[4 * i + 1] |= ((h >> 2) & 3) << 4;
                            q[4 * i + 2] |= ((h >> 4) & 3) << 4;
                            q[4 * i + 3] |= ((h >> 6) & 3) << 4;
                        }
                    }
                    _ => unreachable!(),
                }
                let half = code.half_bias() as f64;
                for g in 0..4 {
                    let eff = d * ((u[g] as f64) / 255.0);
                    for i in 0..64 {
                        dst[g * 64 + i] = ((q[g * 64 + i] as f64) - half) * eff;
                    }
                }
            }
        }
    }
    out
}

pub fn independent_dot_and_l1_sk_f64(raw: &[u8], code: SkCode, x_f32: &[f32]) -> (f64, f64) {
    let w = independent_dequant_sk_row_f64(raw, code, x_f32.len());
    let mut acc = 0.0f64;
    let mut l1 = 0.0f64;
    for (&wi, &xi) in w.iter().zip(x_f32.iter()) {
        let p = wi * (xi as f64);
        acc += p;
        l1 += p.abs();
    }
    (acc, l1)
}

pub fn independent_dot_sk_f64(raw: &[u8], code: SkCode, x_f32: &[f32]) -> f64 {
    independent_dot_and_l1_sk_f64(raw, code, x_f32).0
}

fn make_random_sk_row(code: SkCode, n_sb: usize, rng: &mut SimRng) -> Vec<u8> {
    let sb = code.superblock_bytes();
    let mut row = vec![0u8; n_sb * sb];
    let scale_pool: [u16; 6] = [0x2C00, 0x3000, 0x3400, 0x3800, 0x3A00, 0x3C00];
    for s in 0..n_sb {
        let blk = &mut row[s * sb..(s + 1) * sb];
        let d_bits = scale_pool[rng.next_usize(scale_pool.len())];
        blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
        for g in 0..4 {
            blk[2 + g] = rng.range_usize(128, 255) as u8;
        }
        for b in &mut blk[6..] {
            let v = rng.next_u8();
            *b = if code == SkCode::S1_5 { v % 243 } else { v };
        }
    }
    row
}

fn run_sk_formats_diff(seed: u64, all_codes: bool) -> Result<u64, SimFailure> {
    let scenario = "sk_formats_gemm_vs_f64_oracle";
    let mut rng = SimRng::new(seed ^ 0xC901_0001);
    let mut checks = 0u64;

    let mut x_f32 = vec![0.0f32; HY4_D];
    let scale = 0.5 + rng.next_f32() * 2.5;
    for v in &mut x_f32 {
        *v = rng.signed_f32(scale);
    }
    let mut act_q8 = ActRow::default();
    quantize_act_row(&x_f32, false, &mut act_q8);
    let mut act_hi = ActRow::default();
    quantize_act_row(&x_f32, true, &mut act_hi);

    let mut q1 = [BlockQ8_1G64::default(); HY4_NB];
    let mut q2 = [BlockQ8_1G64::default(); HY4_NB];
    quantize_q8_1_g64(&x_f32, &mut q1);
    residual_blocks_q8_1(&x_f32, &q1, &mut q2);

    let codes_slice: &[SkCode] = if all_codes {
        &ALL_SK_CODES
    } else {
        let idx = rng.next_usize(ALL_SK_CODES.len());
        &ALL_SK_CODES[idx..idx + 1]
    };

    for &code in codes_slice {
        let nrows = if all_codes { 9 } else { rng.range_usize(1, 9) };
        let n_tok = rng.range_usize(1, 3);
        let row_b = 6 * code.superblock_bytes();
        let mut w = Vec::with_capacity(nrows * row_b);
        for _ in 0..nrows {
            w.extend_from_slice(&make_random_sk_row(code, 6, &mut rng));
        }

        let xs_q8: Vec<*const ActRow> = (0..n_tok).map(|_| &act_q8 as *const ActRow).collect();
        let xs_hi: Vec<*const ActRow> = (0..n_tok).map(|_| &act_hi as *const ActRow).collect();
        let mut out_q8 = vec![0.0f32; n_tok * nrows];
        let mut out_hi = vec![0.0f32; n_tok * nrows];
        rows_gemm_dispatch(code, &w, nrows, &xs_q8, &mut out_q8, false, 2);
        rows_gemm_dispatch(code, &w, nrows, &xs_hi, &mut out_hi, true, 2);

        for r in 0..nrows {
            let row = &w[r * row_b..(r + 1) * row_b];
            let ref_q8 = dot_sk_q8_1_row_scalar(row, code, &q1, None);
            let ref_hi = dot_sk_q8_1_row_scalar(row, code, &q1, Some(&q2));
            let (ref_f64, l1_energy) = independent_dot_and_l1_sk_f64(row, code, &x_f32);
            let atol_scalar = 1e-4 + 1e-5 * l1_energy;
            let atol_f64 = 5e-2 + 5e-4 * l1_energy;

            for t in 0..n_tok {
                let got_q8 = out_q8[t * nrows + r];
                let got_hi = out_hi[t * nrows + r];
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    r as u64,
                    &format!("{:?} q8 vs scalar", code),
                    got_q8 as f64,
                    ref_q8 as f64,
                    atol_scalar,
                    1e-5,
                )?;
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    r as u64,
                    &format!("{:?} hi vs scalar", code),
                    got_hi as f64,
                    ref_hi as f64,
                    atol_scalar,
                    1e-5,
                )?;
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    r as u64,
                    &format!("{:?} hi vs independent f64 oracle", code),
                    got_hi as f64,
                    ref_f64,
                    atol_f64,
                    5e-3,
                )?;
                checks += 3;
            }
        }
    }

    Ok(checks)
}

fn run_q8_quantize_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "q8_1_g64_quantize_vs_scalar_oracle";
    let mut rng = SimRng::new(seed ^ 0xC901_0002);
    let scale = 0.25 + rng.next_f32() * 5.0;
    let mut vals: Vec<f32> = (0..HY4_D).map(|_| rng.signed_f32(scale)).collect();
    for v in &mut vals[0..SUB_G] {
        *v = 0.0;
    }
    let mut q_disp = [BlockQ8_1G64::default(); HY4_NB];
    let mut q_ref = [BlockQ8_1G64::default(); HY4_NB];
    quantize_q8_1_g64(&vals, &mut q_disp);
    quantize_q8_1_g64_scalar(&vals, &mut q_ref);

    for (b, (a, r)) in q_disp.iter().zip(q_ref.iter()).enumerate() {
        check_invariant(
            SUITE,
            scenario,
            seed,
            b as u64,
            a.qs == r.qs,
            "Q8_1 quantized lanes match scalar bit-for-bit",
            || format!("block={b} qs mismatch"),
        )?;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            b as u64,
            "Q8_1 block scale d",
            a.d as f64,
            r.d as f64,
            1e-7,
            1e-6,
        )?;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            b as u64,
            "Q8_1 block sum s",
            a.s as f64,
            r.s as f64,
            1e-4,
            1e-5,
        )?;
    }
    Ok(HY4_NB as u64 * 3)
}

fn run_moe_pool_swiglu_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "moe_pool_batched_swiglu_vs_f64_oracle";
    let mut rng = SimRng::new(seed ^ 0xC901_0003);
    let n_exp = 32usize;
    let arena = Hy4ExpertArena::from_synthetic_limit(
        1,
        n_exp,
        SkCode::S4K,
        SkCode::S4K,
        seed ^ 0x1122_3344_5566_7788,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "create synthetic Hy4ExpertArena", e))?;
    let pool = MoePool::new(2);

    let tokens = 4usize;
    let z: Vec<f32> = (0..tokens * HY4_D).map(|_| rng.signed_f32(0.8)).collect();
    let mut expert_ids = vec![0i32; tokens * HY4_TOPK];
    let mut weights = vec![0.0f32; tokens * HY4_TOPK];
    for t in 0..tokens {
        for s in 0..HY4_TOPK {
            expert_ids[t * HY4_TOPK + s] = ((s * 3 + (t & 1)) % n_exp) as i32;
            weights[t * HY4_TOPK + s] = 1.0 / (HY4_TOPK as f32);
        }
    }
    let mut z_out = vec![0.0f32; tokens * HY4_D];
    pool.forward_layer(&arena, 0, tokens, &z, &expert_ids, &weights, &mut z_out, true, 2);

    for t in 0..tokens {
        let mut ref_t = vec![0.0f64; HY4_D];
        for s in 0..HY4_TOPK {
            let eid = expert_ids[t * HY4_TOPK + s] as usize;
            let wt = weights[t * HY4_TOPK + s] as f64;
            let (meta, body) = arena.expert(0, eid).ok_or_else(|| {
                SimFailure::new(SUITE, scenario, seed, t as u64, "arena expert present", format!("eid={eid}"))
            })?;
            let y_e = expert_forward_f64_oracle(body, meta, &z[t * HY4_D..(t + 1) * HY4_D]);
            for d in 0..HY4_D {
                ref_t[d] += wt * (y_e[d] as f64);
            }
        }
        let mut diff_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for d in 0..HY4_D {
            let diff = (z_out[t * HY4_D + d] as f64) - ref_t[d];
            diff_sq += diff * diff;
            ref_sq += ref_t[d] * ref_t[d];
        }
        let rel_l2 = (diff_sq / (ref_sq + 1e-12)).sqrt();
        check_invariant(
            SUITE,
            scenario,
            seed,
            t as u64,
            rel_l2 < 5e-4,
            "batched MoePool SwiGLU matches f64 oracle within rel_l2 < 5e-4",
            || format!("token={t} rel_l2={rel_l2:.3e}"),
        )?;
    }

    Ok(tokens as u64)
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);

    for (idx, &seed) in cfg.seeds.iter().enumerate() {
        let is_heavy = idx < cfg.heavy_seeds().len();
        let mut checks = 0u64;
        checks += run_sk_formats_diff(seed, is_heavy)?;
        checks += run_q8_quantize_diff(seed)?;
        if is_heavy {
            checks += run_moe_pool_swiglu_diff(seed)?;
        }
        report.seeds_run += 1;
        report.ticks_total += 16;
        report.checks_passed += checks;
    }

    Ok(report)
}
