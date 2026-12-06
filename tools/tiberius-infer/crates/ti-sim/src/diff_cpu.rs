use std::collections::BTreeSet;

use ti_cpu::q8_act::store_block_scalar;
use ti_cpu::sk_formats::{S125_CODEBOOK, SUB_G};
use ti_cpu::{
    build_pinned_cpu_mask, cpu_mask_contains, dequant_sk_r4_row, dequant_sk_row,
    detect_logical_cpus_ordered, detect_physical_cores, dot_sk_f64_oracle,
    dot_sk_q8_1_row_scalar, dot_sk_r4_f64_oracle, dot_sk_r4_q8_1_row_scalar,
    effective_cpu_candidates, expert_forward_f64_oracle, expert_forward_f64_oracle_layout,
    extract_sk_r4_row, order_logical_cpus, parse_cpu_list, partition_physical_and_smt,
    prefer_isolated_first, quantize_act_row, quantize_dyn_act_row, quantize_q8_1_g64,
    quantize_q8_1_g64_scalar, repack_sk_matrix_r4_to_row_inplace,
    repack_sk_matrix_row_to_r4_inplace, repack_sk_r4_to_row, repack_sk_row_to_r4,
    residual_blocks_q8_1, rows_gemm_dispatch, rows_gemm_dispatch_layout,
    select_free_physical_core_for_control, ActRow, ActSb, BlockQ8_1G64, DynActRow,
    ExpertArenaLayout, Hy4ExpertArena, MoePool, SkCode, ACT_SB_HI_STRIDE, ACT_SB_LO_STRIDE,
    ACT_SB_XDB_OFF, ACT_SB_XD_OFF, ACT_SB_XJB_OFF, ACT_SB_XJ_OFF, ACT_SB_XS4_OFF, HY4_D, HY4_NB,
    HY4_TOPK,
};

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

fn run_wave8a_aos_sk_and_swiglu_diff(seed: u64, exhaustive: bool) -> Result<u64, SimFailure> {
    let scenario = "wave8a_aos_act_sb_sk_m1_8_and_swiglu_f64_diff";
    let mut rng = SimRng::new(seed ^ 0xC908_A051);
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        ACT_SB_HI_STRIDE == 704
            && ACT_SB_LO_STRIDE == 384
            && ACT_SB_XJ_OFF == 0
            && ACT_SB_XD_OFF == 256
            && ACT_SB_XS4_OFF == 320
            && ACT_SB_XJB_OFF == 384
            && ACT_SB_XDB_OFF == 640
            && core::mem::size_of::<ActSb>() == 704
            && core::mem::align_of::<ActSb>() == 64,
        "ActSb/ActSbLo AoS L1D strides and offsets match compile-time contract",
        || {
            format!(
                "hi={} lo={} sz={} align={}",
                ACT_SB_HI_STRIDE,
                ACT_SB_LO_STRIDE,
                core::mem::size_of::<ActSb>(),
                core::mem::align_of::<ActSb>()
            )
        },
    )?;
    checks += 1;

    let max_m = 8usize;
    let mut xs_f32: Vec<Vec<f32>> = Vec::with_capacity(max_m);
    let mut acts_lo = vec![ActRow::default(); max_m];
    let mut acts_hi = vec![ActRow::default(); max_m];
    let mut q1s = vec![[BlockQ8_1G64::default(); HY4_NB]; max_m];
    let mut q2s = vec![[BlockQ8_1G64::default(); HY4_NB]; max_m];
    for t in 0..max_m {
        let sc = 0.4 + rng.next_f32() * 2.2;
        let x: Vec<f32> = (0..HY4_D).map(|_| rng.signed_f32(sc)).collect();
        quantize_act_row(&x, false, &mut acts_lo[t]);
        quantize_act_row(&x, true, &mut acts_hi[t]);
        quantize_q8_1_g64_scalar(&x, &mut q1s[t]);
        residual_blocks_q8_1(&x, &q1s[t], &mut q2s[t]);

        let mut ref_lo = ActRow::default();
        let mut ref_hi = ActRow::default();
        for b in 0..HY4_NB {
            store_block_scalar(&mut ref_lo, b, &q1s[t][b], None);
            store_block_scalar(&mut ref_hi, b, &q1s[t][b], Some(&q2s[t][b]));
        }
        let mut dyn_hi = DynActRow::new(HY4_D);
        quantize_dyn_act_row(&x, true, &mut dyn_hi);
        let mut aos_hi = [ActSb::default(); 6];
        dyn_hi.pack_aos(true, &mut aos_hi);

        for s in 0..6usize {
            let lo_eq = acts_lo[t].sb[s].xj == ref_lo.sb[s].xj
                && acts_lo[t].sb[s]
                    .xd
                    .iter()
                    .zip(ref_lo.sb[s].xd.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
                && acts_lo[t].sb[s]
                    .xs4
                    .iter()
                    .zip(ref_lo.sb[s].xs4.iter())
                    .all(|(a, b)| (a - b).abs() <= 1e-4 + 1e-5 * b.abs());
            let hi_eq = acts_hi[t].sb[s].xj == ref_hi.sb[s].xj
                && acts_hi[t].sb[s].xjb == ref_hi.sb[s].xjb
                && acts_hi[t].sb[s]
                    .xd
                    .iter()
                    .zip(ref_hi.sb[s].xd.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
                && acts_hi[t].sb[s]
                    .xdb
                    .iter()
                    .zip(ref_hi.sb[s].xdb.iter())
                    .all(|(a, b)| (a - b).abs() <= 1e-6 + 1e-5 * b.abs())
                && acts_hi[t].sb[s]
                    .xs4
                    .iter()
                    .zip(ref_hi.sb[s].xs4.iter())
                    .all(|(a, b)| (a - b).abs() <= 1e-4 + 1e-5 * b.abs());
            let pack_eq = aos_hi[s].xj == acts_hi[t].sb[s].xj
                && aos_hi[s].xjb == acts_hi[t].sb[s].xjb
                && aos_hi[s]
                    .xd
                    .iter()
                    .zip(acts_hi[t].sb[s].xd.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
                && aos_hi[s]
                    .xdb
                    .iter()
                    .zip(acts_hi[t].sb[s].xdb.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
                && aos_hi[s]
                    .xs4
                    .iter()
                    .zip(acts_hi[t].sb[s].xs4.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits());
            check_invariant(
                SUITE,
                scenario,
                seed,
                (10 + t * 6 + s) as u64,
                lo_eq && hi_eq && pack_eq,
                "128b XMM store_block_avx512 and DynActRow::pack_aos match store_block_scalar",
                || format!("t={t} s={s} lo={lo_eq} hi={hi_eq} pack={pack_eq}"),
            )?;
        }
        xs_f32.push(x);
    }
    checks += 2;

    let codes: Vec<SkCode> = if exhaustive {
        ALL_SK_CODES.to_vec()
    } else {
        vec![
            SkCode::S1_5,
            SkCode::S8K,
            ALL_SK_CODES[(seed as usize) % ALL_SK_CODES.len()],
        ]
    };
    let nrows_list: &[usize] = if exhaustive {
        &[1, 2, 3, 4, 6, 8, 64, 128]
    } else {
        &[1, 3, 6, 8, 64]
    };
    let m_list: &[usize] = if exhaustive {
        &[1, 2, 3, 4, 5, 6, 7, 8]
    } else {
        &[1, 3, 5, 7, 8]
    };

    for &code in &codes {
        let row_b = 6 * code.superblock_bytes();
        let max_rows = *nrows_list.iter().max().unwrap();
        let mut w_full = Vec::with_capacity(max_rows * row_b);
        for _ in 0..max_rows {
            w_full.extend_from_slice(&make_random_sk_row(code, 6, &mut rng));
        }
        let mut ref_lo = vec![0.0f32; max_m * max_rows];
        let mut ref_hi = vec![0.0f32; max_m * max_rows];
        let mut ref_f64 = vec![(0.0f64, 0.0f64); max_m * max_rows];
        for r in 0..max_rows {
            let row = &w_full[r * row_b..(r + 1) * row_b];
            for t in 0..max_m {
                ref_lo[t * max_rows + r] = dot_sk_q8_1_row_scalar(row, code, &q1s[t], None);
                ref_hi[t * max_rows + r] = dot_sk_q8_1_row_scalar(row, code, &q1s[t], Some(&q2s[t]));
                ref_f64[t * max_rows + r] = independent_dot_and_l1_sk_f64(row, code, &xs_f32[t]);
            }
        }
        for &nrows in nrows_list {
            let w_sub = &w_full[..nrows * row_b];
            for &m in m_list {
                let ptrs_lo: Vec<*const ActRow> =
                    (0..m).map(|t| &acts_lo[t] as *const ActRow).collect();
                let ptrs_hi: Vec<*const ActRow> =
                    (0..m).map(|t| &acts_hi[t] as *const ActRow).collect();
                let mut out_lo = vec![0.0f32; m * nrows];
                let mut out_hi = vec![0.0f32; m * nrows];
                rows_gemm_dispatch(code, w_sub, nrows, &ptrs_lo, &mut out_lo, false, 2);
                rows_gemm_dispatch(code, w_sub, nrows, &ptrs_hi, &mut out_hi, true, 2);
                let mut diff_lo_sq = 0.0f64;
                let mut ref_lo_sq = 0.0f64;
                let mut diff_hi_sq = 0.0f64;
                let mut ref_hi_sq = 0.0f64;
                for t in 0..m {
                    for r in 0..nrows {
                        let gl = out_lo[t * nrows + r] as f64;
                        let rl = ref_lo[t * max_rows + r] as f64;
                        let gh = out_hi[t * nrows + r] as f64;
                        let rh = ref_hi[t * max_rows + r] as f64;
                        diff_lo_sq += (gl - rl) * (gl - rl);
                        ref_lo_sq += rl * rl;
                        diff_hi_sq += (gh - rh) * (gh - rh);
                        ref_hi_sq += rh * rh;
                        if nrows <= 8 {
                            let (rf64, l1) = ref_f64[t * max_rows + r];
                            let atol_sc = 1e-4 + 1e-5 * l1;
                            let atol_f64 = 5e-2 + 5e-4 * l1;
                            check_close_f64(
                                SUITE,
                                scenario,
                                seed,
                                ((m << 10) | (nrows << 4) | r) as u64,
                                &format!("w8a {code:?} m={m} nr={nrows} lo vs scalar"),
                                gl,
                                rl,
                                atol_sc,
                                1e-5,
                            )?;
                            check_close_f64(
                                SUITE,
                                scenario,
                                seed,
                                ((m << 10) | (nrows << 4) | r) as u64,
                                &format!("w8a {code:?} m={m} nr={nrows} hi vs f64"),
                                gh,
                                rf64,
                                atol_f64,
                                5e-3,
                            )?;
                        }
                    }
                }
                let rel_lo = (diff_lo_sq / (ref_lo_sq + 1e-12)).sqrt();
                let rel_hi = (diff_hi_sq / (ref_hi_sq + 1e-12)).sqrt();
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    ((m << 8) | nrows) as u64,
                    rel_lo <= 1e-4 && rel_hi <= 1e-4,
                    "rows_gemm_dispatch AoS 4r/2r/1r matches scalar across m=1..8 and nrows=1..128",
                    || format!("{code:?} m={m} nr={nrows} rel_lo={rel_lo:.3e} rel_hi={rel_hi:.3e}"),
                )?;
            }
        }
        checks += 2;
    }

    let pool = MoePool::new(4);
    let arena = Hy4ExpertArena::from_synthetic_limit(
        1,
        16,
        SkCode::S8K,
        SkCode::S8K,
        seed ^ 0x8888_4444_1111_2222,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 900, "S8K arena", e))?;
    for &m in &[1usize, 5, 7, 8] {
        let z: Vec<f32> = (0..m * HY4_D).map(|_| rng.signed_f32(1.4)).collect();
        let mut eids = vec![-1i32; m * HY4_TOPK];
        let mut ew = vec![0.0f32; m * HY4_TOPK];
        for t in 0..m {
            for s in 0..HY4_TOPK {
                eids[t * HY4_TOPK + s] = ((s + t * 2) % 16) as i32;
                ew[t * HY4_TOPK + s] = 0.05 + 0.01 * (s as f32);
            }
        }
        let mut out_hi = vec![0.0f32; m * HY4_D];
        pool.forward_layer(&arena, 0, m, &z, &eids, &ew, &mut out_hi, true, 2);
        let mut diff_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for t in 0..m {
            let mut ref_t = vec![0.0f64; HY4_D];
            for s in 0..HY4_TOPK {
                let eid = eids[t * HY4_TOPK + s] as usize;
                let wt = ew[t * HY4_TOPK + s] as f64;
                let (meta, body) = arena.expert(0, eid).unwrap();
                let y = expert_forward_f64_oracle(body, meta, &z[t * HY4_D..(t + 1) * HY4_D]);
                for d in 0..HY4_D {
                    ref_t[d] += wt * (y[d] as f64);
                }
            }
            for d in 0..HY4_D {
                let diff = (out_hi[t * HY4_D + d] as f64) - ref_t[d];
                diff_sq += diff * diff;
                ref_sq += ref_t[d] * ref_t[d];
            }
        }
        let rel = (diff_sq / (ref_sq + 1e-12)).sqrt();
        check_invariant(
            SUITE,
            scenario,
            seed,
            910 + m as u64,
            out_hi.iter().all(|v| v.is_finite()) && rel < 5e-4,
            "MoePool S8K/S8K rcp14_nr1_ps SwiGLU matches pure-f64 oracle across m={1,5,7,8}",
            || format!("m={m} rel_l2={rel:.3e}"),
        )?;
        checks += 1;
    }

    Ok(checks)
}

fn run_wave9a_cpu_topology_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "wave9a_cpu_topology_order_logical_cpus_diff";
    let mut rng = SimRng::new(seed ^ 0x4350_5509);
    let mut checks = 0u64;

    let prim12: Vec<usize> = (0..12).collect();
    let sec12: Vec<usize> = (12..24).collect();
    let got12 = order_logical_cpus(&prim12, &sec12);
    let mut exp12: Vec<usize> = (0..12).collect();
    exp12.extend(13..23);
    exp12.push(23);
    exp12.push(12);
    let edge0 = order_logical_cpus(&[0, 1], &[]);
    let edge1 = order_logical_cpus(&[0, 1], &[2]);
    let edge2 = order_logical_cpus(&[0, 1], &[2, 3]);
    let edge3 = order_logical_cpus(&[0, 1], &[2, 3, 4]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        got12 == exp12
            && edge0 == vec![0, 1]
            && edge1 == vec![0, 1, 2]
            && edge2 == vec![0, 1, 3, 2]
            && edge3 == vec![0, 1, 3, 4, 2],
        "order_logical_cpus places primary cores first and defers Core-0 SMT sibling sec[0] to last",
        || format!("got12={got12:?} e0={edge0:?} e1={edge1:?} e2={edge2:?} e3={edge3:?}"),
    )?;
    checks += 1;

    for case_i in 0..8u64 {
        let np = rng.range_usize(1, 16);
        let ns = rng.range_usize(0, 16);
        let prim: Vec<usize> = (0..np).map(|i| i * 2).collect();
        let sec: Vec<usize> = (0..ns).map(|i| i * 2 + 1).collect();
        let ord = order_logical_cpus(&prim, &sec);
        let orig_set: BTreeSet<usize> = prim.iter().chain(sec.iter()).copied().collect();
        let ord_set: BTreeSet<usize> = ord.iter().copied().collect();
        let sec_order_ok = if ns >= 3 {
            ord[ord.len() - 1] == sec[0] && ord[ord.len() - 2] == sec[ns - 1]
        } else if ns == 2 {
            ord[ord.len() - 1] == sec[0] && ord[ord.len() - 2] == sec[1]
        } else {
            true
        };
        check_invariant(
            SUITE,
            scenario,
            seed,
            1 + case_i,
            ord.len() == np + ns
                && ord.starts_with(&prim)
                && ord_set == orig_set
                && sec_order_ok,
            "order_logical_cpus is a bijection with prim prefix and sec[0] deferred last",
            || format!("np={np} ns={ns} ord={ord:?}"),
        )?;
    }
    checks += 1;

    let phys = detect_physical_cores();
    let logical = detect_logical_cpus_ordered();
    let unique_logical: BTreeSet<usize> = logical.iter().copied().collect();
    check_invariant(
        SUITE,
        scenario,
        seed,
        20,
        logical.len() >= phys.len()
            && logical.starts_with(&phys)
            && unique_logical.len() == logical.len(),
        "detect_physical_cores is an exact prefix of unique detect_logical_cpus_ordered",
        || format!("phys={} logical={}", phys.len(), logical.len()),
    )?;
    checks += 1;

    check_invariant(
        SUITE,
        scenario,
        seed,
        21,
        parse_cpu_list("0,12-23\n")
            == [0, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
            && parse_cpu_list("1-11") == (1..=11).collect::<Vec<_>>()
            && parse_cpu_list(" 3 , 1-2 , 2-4 , 1024, 9999 , 5-3 , foo ") == [1, 2, 3, 4]
            && parse_cpu_list("").is_empty(),
        "parse_cpu_list handles Linux cpulist syntax and bounds < 1024",
        || format!("got={:?}", parse_cpu_list("0,12-23\n")),
    )?;
    checks += 1;

    let online_24: Vec<usize> = (0..24).collect();
    let iso_1_11: Vec<usize> = (1..=11).collect();
    let aff_tiberius: Vec<usize> = parse_cpu_list("0,12-23");
    let exp_tib = effective_cpu_candidates(&aff_tiberius, &online_24, &iso_1_11, Some(&online_24));
    let (tib_prim, tib_sec) = partition_physical_and_smt(&exp_tib, |c| c % 12);
    check_invariant(
        SUITE,
        scenario,
        seed,
        22,
        exp_tib == online_24
            && tib_prim == (0..12).collect::<Vec<_>>()
            && tib_sec == (12..24).collect::<Vec<_>>(),
        "tiberius isolcpus=1-11 un-taskset expands to all 24 CPUs with 12 physical cores in prim",
        || format!("exp={exp_tib:?} prim={tib_prim:?} sec={tib_sec:?}"),
    )?;
    checks += 1;

    let cg_sub = parse_cpu_list("0-3,12-15");
    let aff_cg_sub = parse_cpu_list("0,12-15");
    let exp_cg = effective_cpu_candidates(&aff_cg_sub, &online_24, &iso_1_11, Some(&cg_sub));
    let aff_taskset_0_11: Vec<usize> = (0..12).collect();
    let exp_ts_0_11 =
        effective_cpu_candidates(&aff_taskset_0_11, &online_24, &iso_1_11, Some(&online_24));
    let aff_taskset_sub = parse_cpu_list("0,13-15");
    let exp_ts_sub =
        effective_cpu_candidates(&aff_taskset_sub, &online_24, &iso_1_11, Some(&online_24));
    let (part_unexp_prim, part_unexp_sec) =
        partition_physical_and_smt(&aff_tiberius, |c| c % 12);
    check_invariant(
        SUITE,
        scenario,
        seed,
        23,
        exp_cg == cg_sub
            && exp_ts_0_11 == aff_taskset_0_11
            && exp_ts_sub == aff_taskset_sub
            && part_unexp_prim == [0, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
            && part_unexp_sec == [12],
        "effective_cpu_candidates respects cgroup/taskset and partition_physical_and_smt dedups by sibling group",
        || {
            format!(
                "cg={exp_cg:?} ts011={exp_ts_0_11:?} tssub={exp_ts_sub:?} prim={part_unexp_prim:?} sec={part_unexp_sec:?}"
            )
        },
    )?;
    checks += 1;

    for case_i in 0..8u64 {
        let n_cores = rng.range_usize(2, 17);
        let online: Vec<usize> = (0..(n_cores * 2)).collect();
        let mut isolated = Vec::new();
        for c in 1..n_cores {
            if rng.next_f64() < 0.55 {
                isolated.push(c);
            }
        }
        let iso_set: BTreeSet<usize> = isolated.iter().copied().collect();
        let mut cgroup = Vec::new();
        for &c in &online {
            if rng.next_f64() < 0.85 {
                cgroup.push(c);
            }
        }
        let cg_set: BTreeSet<usize> = if cgroup.is_empty() {
            online.iter().copied().collect()
        } else {
            cgroup.iter().copied().collect()
        };
        let cg_opt = if cgroup.is_empty() {
            None
        } else {
            Some(cgroup.as_slice())
        };
        let non_iso_in_cg: Vec<usize> = online
            .iter()
            .copied()
            .filter(|c| !iso_set.contains(c) && cg_set.contains(c))
            .collect();
        let full_non_iso = (case_i & 1) == 0 && !non_iso_in_cg.is_empty();
        let affinity: Vec<usize> = if full_non_iso {
            non_iso_in_cg.clone()
        } else {
            online
                .iter()
                .copied()
                .filter(|_| rng.next_f64() < 0.45)
                .collect()
        };
        let got = effective_cpu_candidates(&affinity, &online, &isolated, cg_opt);
        let mut oracle_set: BTreeSet<usize> = affinity.iter().copied().collect();
        if !affinity.is_empty()
            && !isolated.is_empty()
            && !non_iso_in_cg.is_empty()
            && non_iso_in_cg.iter().all(|c| oracle_set.contains(c))
        {
            for &c in &online {
                if iso_set.contains(&c) && cg_set.contains(&c) {
                    oracle_set.insert(c);
                }
            }
        }
        let oracle: Vec<usize> = oracle_set.iter().copied().collect();
        let (p, s) = partition_physical_and_smt(&got, |c| c % n_cores);
        let expected_groups: BTreeSet<usize> = got.iter().map(|&c| c % n_cores).collect();
        let mask = build_pinned_cpu_mask(&p);
        let p_set: BTreeSet<usize> = p.iter().copied().collect();
        let mask_ok = (0..(n_cores * 2 + 4)).all(|c| cpu_mask_contains(&mask, c) == p_set.contains(&c))
            && !cpu_mask_contains(&mask, 1024)
            && !cpu_mask_contains(&mask, usize::MAX);
        check_invariant(
            SUITE,
            scenario,
            seed,
            30 + case_i,
            got == oracle
                && p.len() == expected_groups.len()
                && p.len() + s.len() == got.len()
                && mask_ok,
            "seeded topology candidates, sibling partition, and pinned bitmask match pure set oracle",
            || {
                format!(
                    "case={case_i} got={got:?} oracle={oracle:?} p={p:?} s={s:?} mask_ok={mask_ok}"
                )
            },
        )?;
    }
    checks += 1;

    let tib_prim_iso = prefer_isolated_first(&tib_prim, &iso_1_11);
    let ctrl_11 = select_free_physical_core_for_control(
        &tib_prim_iso,
        &iso_1_11,
        &iso_1_11,
        |c| c % 12,
    );
    let ctrl_12 = select_free_physical_core_for_control(
        &tib_prim_iso,
        &tib_prim_iso,
        &iso_1_11,
        |c| c % 12,
    );
    let ctrl_smt0 =
        select_free_physical_core_for_control(&tib_prim_iso, &[12], &iso_1_11, |c| c % 12);
    check_invariant(
        SUITE,
        scenario,
        seed,
        40,
        tib_prim_iso == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0]
            && ctrl_11 == Some(0)
            && ctrl_12.is_none()
            && ctrl_smt0.is_some_and(|c| c != 0 && (c % 12) != 0),
        "prefer_isolated_first orders isolcpus 1..11 before CPU 0 and control-core selector avoids busy sibling groups",
        || format!("iso={tib_prim_iso:?} c11={ctrl_11:?} c12={ctrl_12:?} smt0={ctrl_smt0:?}"),
    )?;
    checks += 1;

    Ok(checks)
}

fn run_wave10a_sk_r4_bijection_and_oracle_diff(
    seed: u64,
    is_heavy: bool,
    exhaustive: bool,
) -> Result<u64, SimFailure> {
    let scenario = "wave10a_sk_r4_bijection_oracle_and_moe_pool_diff";
    let mut rng = SimRng::new(seed ^ 0xC910_0404);
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        !SkCode::S1_25.supports_r4()
            && !SkCode::S1_5.supports_r4()
            && SkCode::S2K.supports_r4()
            && SkCode::S3K.supports_r4()
            && SkCode::S4K.supports_r4()
            && SkCode::S5K.supports_r4()
            && SkCode::S6K.supports_r4()
            && SkCode::S8K.supports_r4()
            && SkCode::S2K.r4_quad_bytes() == 280
            && SkCode::S3K.r4_quad_bytes() == 408
            && SkCode::S4K.r4_quad_bytes() == 536
            && SkCode::S5K.r4_quad_bytes() == 664
            && SkCode::S6K.r4_quad_bytes() == 792
            && SkCode::S8K.r4_quad_bytes() == 1048
            && SkCode::S8K.r4_sb8_bytes() == 2096
            && SkCode::S1_5.effective_layout(ExpertArenaLayout::InterleavedR4)
                == ExpertArenaLayout::RowMajor
            && SkCode::S4K.effective_layout(ExpertArenaLayout::InterleavedR4)
                == ExpertArenaLayout::InterleavedR4
            && ExpertArenaLayout::RowMajor.name() == "row"
            && ExpertArenaLayout::InterleavedR4.name() == "r4"
            && ExpertArenaLayout::parse_env_value("row") == Some(ExpertArenaLayout::RowMajor)
            && ExpertArenaLayout::parse_env_value("r4") == Some(ExpertArenaLayout::InterleavedR4)
            && ExpertArenaLayout::parse_env_value("interleaved_r4")
                == Some(ExpertArenaLayout::InterleavedR4)
            && ExpertArenaLayout::parse_env_value("unknown").is_none(),
        "S_K_R4 code metadata, quad/sb8 byte strides, and ExpertArenaLayout parsing match contract",
        || "S_K_R4 metadata mismatch".to_string(),
    )?;
    checks += 1;

    const R4_CODES: [SkCode; 6] = [
        SkCode::S2K,
        SkCode::S3K,
        SkCode::S4K,
        SkCode::S5K,
        SkCode::S6K,
        SkCode::S8K,
    ];
    let codes_to_check: Vec<SkCode> = if is_heavy {
        ALL_SK_CODES.to_vec()
    } else {
        vec![
            ALL_SK_CODES[(seed as usize) % ALL_SK_CODES.len()],
            R4_CODES[(seed as usize) % R4_CODES.len()],
        ]
    };

    let n_sb = 6usize;
    let ncols = n_sb * 256;
    let x_f32: Vec<f32> = (0..ncols).map(|_| rng.signed_f32(1.4)).collect();
    let mut q1 = [BlockQ8_1G64::default(); HY4_NB];
    let mut q2 = [BlockQ8_1G64::default(); HY4_NB];
    quantize_q8_1_g64_scalar(&x_f32, &mut q1);
    residual_blocks_q8_1(&x_f32, &q1, &mut q2);

    for (ci, &code) in codes_to_check.iter().enumerate() {
        let nrows = if is_heavy { 16usize } else { 8usize };
        let sb_b = code.superblock_bytes();
        let row_b = n_sb * sb_b;
        let total = nrows * row_b;
        let mut raw = Vec::with_capacity(total);
        for _ in 0..nrows {
            raw.extend_from_slice(&make_random_sk_row(code, n_sb, &mut rng));
        }

        let mut r4 = vec![0xAAu8; total];
        let mut back = vec![0x55u8; total];
        repack_sk_row_to_r4(code, nrows, n_sb, &raw, &mut r4);
        repack_sk_r4_to_row(code, nrows, n_sb, &r4, &mut back);

        let mut inplace = raw.clone();
        repack_sk_matrix_row_to_r4_inplace(code, nrows, n_sb, &mut inplace);
        let inplace_eq_r4 = inplace == r4;
        repack_sk_matrix_r4_to_row_inplace(code, nrows, n_sb, &mut inplace);
        let inplace_roundtrip = inplace == raw;

        let mut layout_ok = true;
        if code.supports_r4() {
            let quad_b = code.r4_quad_bytes();
            let sb8_b = code.r4_sb8_bytes();
            for tile in 0..(nrows / 8) {
                let tile_off = tile * n_sb * sb8_b;
                for s in 0..n_sb {
                    for q in 0..2usize {
                        let q_off = tile_off + s * sb8_b + q * quad_b;
                        for k in 0..4usize {
                            let r = tile * 8 + q * 4 + k;
                            let blk = &raw[r * row_b + s * sb_b..r * row_b + (s + 1) * sb_b];
                            if r4[q_off + 2 * k] != blk[0] || r4[q_off + 2 * k + 1] != blk[1] {
                                layout_ok = false;
                            }
                            for g in 0..4usize {
                                if r4[q_off + 8 + g * 4 + k] != blk[2 + g] {
                                    layout_ok = false;
                                }
                            }
                            if code == SkCode::S8K {
                                for j in 0..4usize {
                                    let p_off = q_off + 24 + (j * 4 + k) * 64;
                                    for m in 0..64usize {
                                        if r4[p_off + m] != (blk[6 + 4 * m + j] ^ 0x80) {
                                            layout_ok = false;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
            layout_ok = r4 == raw;
        }

        let mut ext_row = vec![0u8; row_b];
        let mut dq_r4 = vec![0.0f32; ncols];
        let mut dq_raw = vec![0.0f32; ncols];
        let mut extract_ok = true;
        let mut dequant_ok = true;
        let mut dot_oracle_ok = true;
        let mut dot_scalar_ok = true;
        for r in 0..nrows {
            let orig_row = &raw[r * row_b..(r + 1) * row_b];
            extract_sk_r4_row(&r4, code, n_sb, r, &mut ext_row);
            if ext_row != orig_row {
                extract_ok = false;
            }
            dequant_sk_r4_row(&r4, code, r, &mut dq_r4);
            dequant_sk_row(orig_row, code, &mut dq_raw);
            let dq_f64 = independent_dequant_sk_row_f64(orig_row, code, ncols);
            if dq_r4
                .iter()
                .zip(dq_raw.iter())
                .any(|(a, b)| a.to_bits() != b.to_bits())
                || dq_r4
                    .iter()
                    .zip(dq_f64.iter())
                    .any(|(&a, &b)| (a as f64 - b).abs() > 1e-6 + 1e-6 * b.abs())
            {
                dequant_ok = false;
            }
            let d_r4 = dot_sk_r4_f64_oracle(&r4, code, r, &x_f32);
            let d_raw = dot_sk_f64_oracle(orig_row, code, &x_f32);
            let (d_ind, l1) = independent_dot_and_l1_sk_f64(orig_row, code, &x_f32);
            if d_r4.to_bits() != d_raw.to_bits() || (d_r4 - d_ind).abs() > 1e-5 + 1e-6 * l1 {
                dot_oracle_ok = false;
            }
            let s_r4_lo = dot_sk_r4_q8_1_row_scalar(&r4, code, n_sb, r, &q1, None);
            let s_raw_lo = dot_sk_q8_1_row_scalar(orig_row, code, &q1, None);
            let s_r4_hi = dot_sk_r4_q8_1_row_scalar(&r4, code, n_sb, r, &q1, Some(&q2));
            let s_raw_hi = dot_sk_q8_1_row_scalar(orig_row, code, &q1, Some(&q2));
            if s_r4_lo.to_bits() != s_raw_lo.to_bits() || s_r4_hi.to_bits() != s_raw_hi.to_bits() {
                dot_scalar_ok = false;
            }
        }

        let mut r4_corrupt = r4.clone();
        let flip_idx = rng.next_usize(total);
        r4_corrupt[flip_idx] ^= 1u8;
        let mut back_corrupt = vec![0u8; total];
        repack_sk_r4_to_row(code, nrows, n_sb, &r4_corrupt, &mut back_corrupt);
        let neg_detected = back_corrupt != raw;

        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + ci as u64,
            back == raw
                && inplace_eq_r4
                && inplace_roundtrip
                && layout_ok
                && extract_ok
                && dequant_ok
                && dot_oracle_ok
                && dot_scalar_ok
                && neg_detected,
            "S_K_R4 repack bijection, [tile8][s][q] layout, extract/dequant/dot oracles, and 1-bit flip detection pass bit-exactly",
            || {
                format!(
                    "code={code:?} back={} inp=({inplace_eq_r4},{inplace_roundtrip}) lay={layout_ok} ext={extract_ok} dq={dequant_ok} dor={dot_oracle_ok} dsc={dot_scalar_ok} neg={neg_detected}",
                    back == raw
                )
            },
        )?;
        checks += 1;
    }

    if is_heavy {
        let max_m = 8usize;
        let mut acts_lo = vec![ActRow::default(); max_m];
        let mut acts_hi = vec![ActRow::default(); max_m];
        for t in 0..max_m {
            let x: Vec<f32> = (0..HY4_D).map(|_| rng.signed_f32(1.2)).collect();
            quantize_act_row(&x, false, &mut acts_lo[t]);
            quantize_act_row(&x, true, &mut acts_hi[t]);
        }
        let nrows_list: &[usize] = if exhaustive { &[8, 16, 64] } else { &[8, 64] };
        let m_list: &[usize] = if exhaustive {
            &[1, 2, 3, 4, 5, 6, 7, 8]
        } else {
            &[1, 2, 3, 4, 6, 8]
        };
        let max_rows = *nrows_list.iter().max().unwrap();
        for &code in &ALL_SK_CODES {
            let row_b = n_sb * code.superblock_bytes();
            let mut w_row = Vec::with_capacity(max_rows * row_b);
            for _ in 0..max_rows {
                w_row.extend_from_slice(&make_random_sk_row(code, n_sb, &mut rng));
            }
            let mut w_r4 = vec![0u8; max_rows * row_b];
            repack_sk_row_to_r4(code, max_rows, n_sb, &w_row, &mut w_r4);
            for &nrows in nrows_list {
                let wr = &w_row[..nrows * row_b];
                let w4 = &w_r4[..nrows * row_b];
                for &m in m_list {
                    let ptrs_lo: Vec<*const ActRow> =
                        (0..m).map(|t| &acts_lo[t] as *const ActRow).collect();
                    let ptrs_hi: Vec<*const ActRow> =
                        (0..m).map(|t| &acts_hi[t] as *const ActRow).collect();
                    let mut out_row_lo = vec![0.0f32; m * nrows];
                    let mut out_r4_lo = vec![0.0f32; m * nrows];
                    let mut out_row_hi = vec![0.0f32; m * nrows];
                    let mut out_r4_hi = vec![0.0f32; m * nrows];
                    rows_gemm_dispatch_layout(
                        code,
                        ExpertArenaLayout::RowMajor,
                        wr,
                        nrows,
                        &ptrs_lo,
                        &mut out_row_lo,
                        false,
                        2,
                    );
                    rows_gemm_dispatch_layout(
                        code,
                        ExpertArenaLayout::InterleavedR4,
                        w4,
                        nrows,
                        &ptrs_lo,
                        &mut out_r4_lo,
                        false,
                        2,
                    );
                    rows_gemm_dispatch_layout(
                        code,
                        ExpertArenaLayout::RowMajor,
                        wr,
                        nrows,
                        &ptrs_hi,
                        &mut out_row_hi,
                        true,
                        2,
                    );
                    rows_gemm_dispatch_layout(
                        code,
                        ExpertArenaLayout::InterleavedR4,
                        w4,
                        nrows,
                        &ptrs_hi,
                        &mut out_r4_hi,
                        true,
                        2,
                    );
                    let lo_bit_eq = out_row_lo
                        .iter()
                        .zip(out_r4_lo.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                    let hi_bit_eq = out_row_hi
                        .iter()
                        .zip(out_r4_hi.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        ((code as u64) << 12) | ((nrows as u64) << 4) | (m as u64),
                        lo_bit_eq && hi_bit_eq,
                        "rows_gemm_dispatch_layout InterleavedR4 matches RowMajor 0-bit exact across m=1..8 and hi={false,true}",
                        || format!("code={code:?} nr={nrows} m={m} lo={lo_bit_eq} hi={hi_bit_eq}"),
                    )?;
                }
            }
            checks += 1;
        }

        let combos: &[(SkCode, SkCode)] = if exhaustive {
            &[
                (SkCode::S2K, SkCode::S3K),
                (SkCode::S4K, SkCode::S5K),
                (SkCode::S6K, SkCode::S8K),
                (SkCode::S1_5, SkCode::S4K),
            ]
        } else {
            &[(SkCode::S4K, SkCode::S6K), (SkCode::S1_5, SkCode::S8K)]
        };
        let pool = MoePool::new(4);
        for (ci, &(gu, dn)) in combos.iter().enumerate() {
            let pop = 16usize;
            let a_row = Hy4ExpertArena::from_synthetic_limit_with_layout(
                1,
                pop,
                gu,
                dn,
                seed ^ (0x5100 + ci as u64),
                ExpertArenaLayout::RowMajor,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 200 + ci as u64, "row arena", e))?;
            let a_r4 = Hy4ExpertArena::from_synthetic_limit_with_layout(
                1,
                pop,
                gu,
                dn,
                seed ^ (0x5100 + ci as u64),
                ExpertArenaLayout::InterleavedR4,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 210 + ci as u64, "r4 arena", e))?;
            let (m_row, b_row) = a_row.expert(0, 0).unwrap();
            let (m_r4, b_r4) = a_r4.expert(0, 0).unwrap();
            let y_row = expert_forward_f64_oracle(b_row, m_row, &x_f32);
            let y_r4 =
                expert_forward_f64_oracle_layout(b_r4, m_r4, ExpertArenaLayout::InterleavedR4, &x_f32);
            let oracle_bit_eq = y_row
                .iter()
                .zip(y_r4.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits());
            check_invariant(
                SUITE,
                scenario,
                seed,
                220 + ci as u64,
                a_row.layout() == ExpertArenaLayout::RowMajor
                    && a_r4.layout() == ExpertArenaLayout::InterleavedR4
                    && a_row.arena_bytes() == a_r4.arena_bytes()
                    && a_r4.expert_layout(gu) == gu.effective_layout(ExpertArenaLayout::InterleavedR4)
                    && a_r4.expert_layout(dn) == dn.effective_layout(ExpertArenaLayout::InterleavedR4)
                    && oracle_bit_eq,
                "Hy4ExpertArena R4 zero-bloat arena layout and expert_forward_f64_oracle_layout match RowMajor 0-bit exact",
                || format!("gu={gu:?} dn={dn:?} bytes=({},{}) eq={oracle_bit_eq}", a_row.arena_bytes(), a_r4.arena_bytes()),
            )?;

            for &m in &[1usize, 3, 6] {
                let z: Vec<f32> = (0..m * HY4_D).map(|_| rng.signed_f32(1.0)).collect();
                let mut eids = vec![-1i32; m * HY4_TOPK];
                let mut ew = vec![0.0f32; m * HY4_TOPK];
                for t in 0..m {
                    for s in 0..HY4_TOPK {
                        eids[t * HY4_TOPK + s] = ((t * 5 + s * 3 + ci) % pop) as i32;
                        ew[t * HY4_TOPK + s] = 0.06 + 0.01 * (s as f32);
                    }
                }
                for &hi in &[true, false] {
                    let mut o_row = vec![0.0f32; m * HY4_D];
                    let mut o_r4 = vec![0.0f32; m * HY4_D];
                    pool.forward_layer(&a_row, 0, m, &z, &eids, &ew, &mut o_row, hi, 2);
                    pool.forward_layer(&a_r4, 0, m, &z, &eids, &ew, &mut o_r4, hi, 2);
                    let pool_bit_eq = o_row
                        .iter()
                        .zip(o_r4.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        300 + ((ci << 6) | (m << 1) | usize::from(hi)) as u64,
                        pool_bit_eq,
                        "MoePool InterleavedR4 matches RowMajor 0-bit exact",
                        || format!("gu={gu:?} dn={dn:?} m={m} hi={hi}"),
                    )?;
                }
            }
            checks += 2;
        }
    }

    Ok(checks)
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);

    for (idx, &seed) in cfg.seeds.iter().enumerate() {
        let is_heavy = idx < cfg.heavy_seeds().len();
        let mut checks = 0u64;
        checks += run_sk_formats_diff(seed, is_heavy)?;
        checks += run_q8_quantize_diff(seed)?;
        checks += run_wave9a_cpu_topology_diff(seed)?;
        checks += run_wave10a_sk_r4_bijection_and_oracle_diff(seed, is_heavy, idx == 0)?;
        if is_heavy {
            checks += run_moe_pool_swiglu_diff(seed)?;
            checks += run_wave8a_aos_sk_and_swiglu_diff(seed, idx == 0)?;
        }
        report.seeds_run += 1;
        report.ticks_total += 16;
        report.checks_passed += checks;
    }

    Ok(report)
}
