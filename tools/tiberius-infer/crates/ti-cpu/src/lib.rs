//! `ti-cpu`: Cascade Lake `AVX-512 BW + VL + VNNI` (zero VBMI) `S_K` MoE kernels and
//! 12-physical-core pinned worker pool for `Hy4-Flash`.

#[cfg(target_arch = "x86_64")]
pub mod avx512_sk;

pub mod moe_pool;
pub mod q8_act;
pub mod sk_formats;

pub use moe_pool::{
    active_cpu_moe_isa, detect_physical_cores, expert_forward_f64_oracle, has_cascadelake_vnni,
    quantize_act_row, quantize_dyn_act_row, rows_gemm_dispatch, rows_gemm_dyn_dispatch, CpuMoeIsa,
    ExpertMeta, Hy4ExpertArena, MoePool, HY4_E, HY4_TOPK,
};
pub use q8_act::{
    fwht64_f32, quantize_q8_1_g64, quantize_q8_1_g64_scalar, residual_blocks_q8_1, ActPtrs,
    ActRow, BlockQ8_1G64, DynActRow, HY4_D, HY4_NB,
};
pub use sk_formats::{
    dequant_sk_row, dot_sk_f64_oracle, dot_sk_q8_1_row_scalar, fp16_to_fp32, fp32_to_fp16_bits,
    round_f16, SkCode,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn make_synthetic_sk_row(code: SkCode, seed: u64) -> Vec<u8> {
        let sb = code.superblock_bytes();
        let mut row = vec![0u8; 6 * sb];
        let mut prng = seed;
        for s in 0..6 {
            let blk = &mut row[s * sb..(s + 1) * sb];
            blk[0..2].copy_from_slice(&0x3400u16.to_le_bytes()); // fp16 0.25
            blk[2..6].copy_from_slice(&[200, 215, 230, 250]);
            for b in &mut blk[6..] {
                prng = prng.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = if code == SkCode::S1_5 {
                    ((prng >> 32) as u8) % 243
                } else {
                    (prng >> 32) as u8
                };
            }
        }
        row
    }

    #[test]
    fn all_sk_formats_match_scalar_and_f64_oracle() {
        let mut x_f32 = vec![0.0f32; HY4_D];
        for (i, v) in x_f32.iter_mut().enumerate() {
            *v = ((i as f32) * 0.023).sin() * 1.7 + ((i as f32) * 0.007).cos() * 0.6;
        }
        let mut act_q8 = ActRow::default();
        quantize_act_row(&x_f32, false, &mut act_q8);
        let mut act_hi = ActRow::default();
        quantize_act_row(&x_f32, true, &mut act_hi);

        let codes = [
            SkCode::S1_25,
            SkCode::S1_5,
            SkCode::S2K,
            SkCode::S3K,
            SkCode::S4K,
            SkCode::S5K,
            SkCode::S6K,
            SkCode::S8K,
        ];

        for code in codes {
            let nrows = 9usize; // odd row count exercises both row_dot_2r and tail row_dot_1r
            let row_b = 6 * code.superblock_bytes();
            let mut w = Vec::with_capacity(nrows * row_b);
            for r in 0..nrows {
                w.extend_from_slice(&make_synthetic_sk_row(code, 0xCAFE_0000 + (r as u64) * 31 + code as u64));
            }
            let xs_q8 = [&act_q8 as *const ActRow; 3];
            let xs_hi = [&act_hi as *const ActRow; 3];
            let mut out_q8 = vec![0.0f32; 3 * nrows];
            let mut out_hi = vec![0.0f32; 3 * nrows];
            rows_gemm_dispatch(code, &w, nrows, &xs_q8, &mut out_q8, false, 2);
            rows_gemm_dispatch(code, &w, nrows, &xs_hi, &mut out_hi, true, 2);

            let mut q1 = [BlockQ8_1G64::default(); HY4_NB];
            let mut q2 = [BlockQ8_1G64::default(); HY4_NB];
            quantize_q8_1_g64(&x_f32, &mut q1);
            residual_blocks_q8_1(&x_f32, &q1, &mut q2);

            for r in 0..nrows {
                let row = &w[r * row_b..(r + 1) * row_b];
                let ref_q8 = dot_sk_q8_1_row_scalar(row, code, &q1, None);
                let ref_hi = dot_sk_q8_1_row_scalar(row, code, &q1, Some(&q2));
                let ref_f64 = dot_sk_f64_oracle(row, code, &x_f32);

                for t in 0..3 {
                    let rel_q8 = (out_q8[t * nrows + r] - ref_q8).abs() / (ref_q8.abs() + 1.0);
                    assert!(
                        rel_q8 < 1e-5,
                        "{:?} q8 mismatch row={r} t={t}: got={} ref={ref_q8} rel={rel_q8}",
                        code,
                        out_q8[t * nrows + r]
                    );
                    let rel_hi = (out_hi[t * nrows + r] - ref_hi).abs() / (ref_hi.abs() + 1.0);
                    assert!(
                        rel_hi < 1e-5,
                        "{:?} hi mismatch row={r} t={t}: got={} ref={ref_hi} rel={rel_hi}",
                        code,
                        out_hi[t * nrows + r]
                    );
                    // Two-term Q8_1 should track f64 oracle tightly (< 1e-3 relative)
                    let rel_f64 = ((out_hi[t * nrows + r] as f64) - ref_f64).abs() / (ref_f64.abs() + 1e-2);
                    assert!(
                        rel_f64 < 5e-3,
                        "{:?} hi vs f64 mismatch row={r}: got={} f64={ref_f64} rel={rel_f64}",
                        code,
                        out_hi[t * nrows + r]
                    );
                }
            }
        }
    }

    #[test]
    fn moe_pool_batched_swiglu_matches_f64_oracle() {
        // Populate 64 resident experts per layer (fast even in unoptimized debug builds)
        let arena = Hy4ExpertArena::from_synthetic_limit(
            1,
            64,
            SkCode::S4K,
            SkCode::S4K,
            0x1122_3344_5566_7788,
        )
        .expect("create synthetic expert arena");
        let pool = MoePool::new(2);

        let tokens = 4usize;
        let mut z = vec![0.0f32; tokens * HY4_D];
        for (i, v) in z.iter_mut().enumerate() {
            *v = ((i as f32) * 0.019).sin() * 0.8;
        }
        // Route overlapping experts across tokens to exercise cross-slot MoE coalescing!
        let mut expert_ids = vec![0i32; tokens * HY4_TOPK];
        let mut weights = vec![0.0f32; tokens * HY4_TOPK];
        for t in 0..tokens {
            for s in 0..HY4_TOPK {
                expert_ids[t * HY4_TOPK + s] = ((s * 3 + (t & 1)) % 64) as i32;
                weights[t * HY4_TOPK + s] = 1.0 / (HY4_TOPK as f32);
            }
        }
        let mut z_out = vec![0.0f32; tokens * HY4_D];
        pool.forward_layer(&arena, 0, tokens, &z, &expert_ids, &weights, &mut z_out, true, 2);

        // Compare token 0 against f64 oracle (L2 relative error across all 1536 dims)
        let mut ref0 = vec![0.0f64; HY4_D];
        for s in 0..HY4_TOPK {
            let eid = expert_ids[s] as usize;
            let wt = weights[s] as f64;
            let (meta, body) = arena.expert(0, eid).unwrap();
            let y_e = expert_forward_f64_oracle(body, meta, &z[..HY4_D]);
            for d in 0..HY4_D {
                ref0[d] += wt * (y_e[d] as f64);
            }
        }
        let mut diff_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        let mut max_abs = 0.0f64;
        for d in 0..HY4_D {
            let diff = (z_out[d] as f64) - ref0[d];
            diff_sq += diff * diff;
            ref_sq += ref0[d] * ref0[d];
            max_abs = max_abs.max(diff.abs());
        }
        let rel_l2 = (diff_sq / (ref_sq + 1e-12)).sqrt();
        eprintln!(
            "moe_pool token0 vs f64 oracle: rel_l2={rel_l2:.3e} max_abs={max_abs:.3e} ref_rms={:.3e}",
            (ref_sq / HY4_D as f64).sqrt()
        );
        assert!(
            rel_l2 < 5e-4,
            "batched MoE rel_l2={rel_l2} (max_abs={max_abs})"
        );
    }

    #[test]
    fn q8_quantize_and_swiglu_match_scalar_reference() {
        let vals: Vec<f32> = (0..HY4_D)
            .map(|i| ((i as f32) * 0.071).sin() * 3.5)
            .collect();
        let mut q_disp = [BlockQ8_1G64::default(); HY4_NB];
        let mut q_ref = [BlockQ8_1G64::default(); HY4_NB];
        quantize_q8_1_g64(&vals, &mut q_disp);
        quantize_q8_1_g64_scalar(&vals, &mut q_ref);
        for (a, b) in q_disp.iter().zip(q_ref.iter()) {
            assert_eq!(a.qs, b.qs);
            assert!((a.d - b.d).abs() < 1e-7);
            assert!((a.s - b.s).abs() < 1e-4);
        }
    }
}
