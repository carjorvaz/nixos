//! `ti-hy4`: 42-layer `Hy4-Flash` CPU+CascadeLake parity engine and oracle verification.

pub mod attn;
pub mod dfly2;
pub mod engram_layer;
pub mod gpu_runtime;
pub mod mhc;
pub mod model;
pub mod moe_layer;
pub mod npy;
pub mod profile;
pub mod vcache;
pub mod weights;

pub use gpu_runtime::{BatchTokenStep, Hy4GpuRuntime};
pub use model::Hy4Runtime;
pub use npy::{argmax_f32, compare_f32, parse_npy_f32, read_npy_f32, ErrorStats, NpyTensor};
pub use profile::{load_expert_profile, rank_experts_by_profile, save_expert_profile, StepProfile};
pub use weights::{Hy4Weights, RowPool};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attn::rope64_interleaved;
    use crate::mhc::{add_rms_post, hc_pre_mix_norm};
    use crate::moe_layer::route_topk;
    use ti_cpu::{dot_sk_f64_oracle, quantize_dyn_act_row, rows_gemm_dyn_dispatch, DynActRow, SkCode};
    use ti_format::Hy4Config;

    fn test_hy4_cfg(hidden: usize) -> Hy4Config {
        Hy4Config {
            n_layers: 2,
            hidden,
            hc_mult: 4,
            vocab: 64,
            rms_eps: 1e-5,
            hc_eps: 1e-6,
            hc_mag: 2.0,
            q_lora: 1024,
            kv_lora: 512,
            qk_nope: 192,
            qk_rope: 64,
            qk_head: 256,
            v_head: 256,
            window: 512,
            kpool: 4,
            index_topk: 2048,
            n_idx_head: 16,
            idx_dim: 128,
            swiglu_limit: 10.0,
            routed_scale: 3.998,
            n_experts: 512,
            top_k: 16,
            heads_sparse: 32,
            heads_swa: 64,
            theta_sparse: 1e7,
            theta_swa: 1e4,
            is_swa: vec![false, true],
            bos: 1,
            eos: 2,
        }
    }

    #[test]
    fn mhc_pre_and_post_match_f64_oracle() {
        let hid = 64;
        let cfg = test_hy4_cfg(hid);
        let k = 4 * hid;
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.031).sin()).collect();
        let fn_w: Vec<f32> = (0..8 * k).map(|i| ((i as f32) * 0.017).cos() * 0.1).collect();
        let scale = [1.2f32, 0.8f32];
        let base = [0.1, -0.2, 0.3, -0.4, 0.05, -0.05, 0.15, -0.15];
        let nw: Vec<f32> = (0..hid).map(|i| 1.0 + (i as f32) * 0.01).collect();

        let mut cur = vec![0.0f32; hid];
        let mut post = vec![0.0f32; 4];
        hc_pre_mix_norm(&x, &fn_w, &scale, &base, Some(&nw), 8, 1, &cfg, &mut cur, Some(&mut post));

        // f64 oracle
        let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv = 1.0 / (ss / (k as f64) + 1e-5).sqrt();
        let mut pre = [0.0f64; 4];
        let mut post_ref = [0.0f64; 4];
        for h in 0..4 {
            let dot: f64 = (0..k).map(|i| (x[i] as f64) * (fn_w[h * k + i] as f64)).sum();
            let m = dot * inv;
            pre[h] = 1.0 / (1.0 + (-(m * 1.2 + base[h] as f64)).exp()) + 1e-6;
            assert!((post[h] as f64 - {
                let d2: f64 = (0..k).map(|i| (x[i] as f64) * (fn_w[(4 + h) * k + i] as f64)).sum();
                let m2 = d2 * inv;
                2.0 / (1.0 + (-(m2 * 0.8 + base[4 + h] as f64)).exp()) + 1e-6
            }).abs() < 1e-6);
            post_ref[h] = post[h] as f64;
        }
        let mut c_ref = vec![0.0f64; hid];
        let mut css = 0.0f64;
        for d in 0..hid {
            let c = (0..4).map(|h| pre[h] * (x[h * hid + d] as f64)).sum::<f64>();
            c_ref[d] = c;
            css += c * c;
        }
        let cinv = 1.0 / (css / (hid as f64) + 1e-5).sqrt();
        for d in 0..hid {
            let exp_v = c_ref[d] * cinv * (nw[d] as f64);
            assert!((cur[d] as f64 - exp_v).abs() < 1e-5);
        }

        let mut x2 = x.clone();
        let a: Vec<f32> = (0..hid).map(|i| ((i as f32) * 0.05).sin()).collect();
        let b: Vec<f32> = (0..hid).map(|i| ((i as f32) * 0.07).cos()).collect();
        add_rms_post(&a, Some(&b), &nw, &mut x2, &post, 1, hid, 4, 1e-5);
        let ab: Vec<f64> = a.iter().zip(b.iter()).map(|(&u, &v)| u as f64 + v as f64).collect();
        let ab_inv = 1.0 / (ab.iter().map(|v| v * v).sum::<f64>() / (hid as f64) + 1e-5).sqrt();
        for h in 0..4 {
            for d in 0..hid {
                let exp_x = x[h * hid + d] as f64 + ab[d] * ab_inv * (nw[d] as f64) * post_ref[h];
                assert!((x2[h * hid + d] as f64 - exp_x).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn router_topk_tiebreak_and_scale() {
        let mut logits = vec![-5.0f32; 512];
        let bias = vec![0.0f32; 512];
        for e in 0..20 {
            logits[e] = 0.0; // sigmoid = 0.5 tie across 0..20
        }
        let (idx, w) = route_topk(&logits, &bias, 1, 512, 16, 3.998);
        assert_eq!(idx, (0..16).collect::<Vec<i32>>());
        let wsum: f32 = w.iter().sum();
        assert!((wsum - 3.998).abs() < 1e-5);
    }

    #[test]
    fn rope64_preserves_norm_and_rotates_interleaved_pairs() {
        let mut v: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.13).cos()).collect();
        let norm_before: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
        let orig0 = v[0];
        let orig1 = v[1];
        rope64_interleaved(&mut v, 7, 1e4);
        let norm_after: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
        assert!((norm_before - norm_after).abs() < 1e-5);
        let ang = 7.0f64;
        assert!(((v[0] as f64) - ((orig0 as f64) * ang.cos() - (orig1 as f64) * ang.sin())).abs() < 1e-5);
        assert!(((v[1] as f64) - ((orig0 as f64) * ang.sin() + (orig1 as f64) * ang.cos())).abs() < 1e-5);
    }

    #[test]
    fn fp16_roundtrip_edge_cases() {
        use ti_cpu::{fp32_to_fp16_bits, round_f16};
        assert_eq!(fp32_to_fp16_bits(0.0), 0x0000);
        assert_eq!(fp32_to_fp16_bits(-0.0), 0x8000);
        assert_eq!(fp32_to_fp16_bits(1.0), 0x3C00);
        assert_eq!(fp32_to_fp16_bits(-1.5), 0xBE00);
        assert_eq!(fp32_to_fp16_bits(65504.0), 0x7BFF);
        assert_eq!(fp32_to_fp16_bits(100000.0), 0x7C00);
        assert_eq!(round_f16(0.125), 0.125);
        assert!((round_f16(1.2345) - 1.234375).abs() < 1e-6);
        // Subnormals and underflow
        assert_eq!(fp32_to_fp16_bits(2.0f32.powi(-25)), 0x0000);
        assert!((round_f16(1e-5) - 1e-5).abs() < 6e-8);
        assert!((round_f16(-3e-5) + 3e-5).abs() < 6e-8);
        assert!(round_f16(1e-5) < 6.11e-5 && round_f16(1e-5) > 0.0);
        assert_eq!(fp32_to_fp16_bits(2.0f32.powi(-24)), 0x0001);
        assert_eq!(fp32_to_fp16_bits(-2.0f32.powi(-24)), 0x8001);
    }

    #[test]
    fn dyn_act_sk_and_row_pool_match_f64_oracle() {
        let pool = RowPool::new(3);
        for &k in &[512usize, 1024usize, 3072usize] {
            for &code in &[SkCode::S4K, SkCode::S6K, SkCode::S8K] {
                let n_sb = k / 256;
                let rbytes = n_sb * code.superblock_bytes();
                let nrows = 12usize;
                let mut w = vec![0u8; nrows * rbytes];
                let mut prng = 0x9E37_79B9_7F4A_7C15u64 ^ (k as u64);
                for r in 0..nrows {
                    for s in 0..n_sb {
                        let blk = &mut w[r * rbytes + s * code.superblock_bytes()
                            ..r * rbytes + (s + 1) * code.superblock_bytes()];
                        blk[0..2].copy_from_slice(&0x3400u16.to_le_bytes()); // fp16 0.25
                        blk[2..6].copy_from_slice(&[200, 215, 230, 245]);
                        for b in &mut blk[6..] {
                            prng = prng.wrapping_mul(6364136223846793005).wrapping_add(1);
                            *b = (prng >> 32) as u8;
                        }
                    }
                }
                let t = 2usize;
                let x: Vec<f32> = (0..t * k).map(|i| ((i as f32) * 0.017).sin() * 1.4).collect();
                let mut xs = Vec::with_capacity(t);
                for ti in 0..t {
                    let mut d = DynActRow::new(k);
                    quantize_dyn_act_row(&x[ti * k..(ti + 1) * k], true, &mut d);
                    xs.push(d);
                }

                let mut out = vec![0.0f32; t * nrows];
                struct Ptr(*mut f32);
                unsafe impl Send for Ptr {}
                unsafe impl Sync for Ptr {}
                let op = Ptr(out.as_mut_ptr());
                let op_ref = &op;
                pool.par_rows(nrows, |r0, r1| {
                    let p = op_ref;
                    let nr = r1 - r0;
                    let w_sl = &w[r0 * rbytes..r1 * rbytes];
                    let out_sl = unsafe { core::slice::from_raw_parts_mut(p.0.add(r0), (t - 1) * nrows + nr) };
                    rows_gemm_dyn_dispatch(code, n_sb, w_sl, nr, nrows, &xs, out_sl, true, 2);
                });

                for ti in 0..t {
                    let mut diff_sq = 0.0f64;
                    let mut ref_sq = 0.0f64;
                    for r in 0..nrows {
                        let ref_v = dot_sk_f64_oracle(&w[r * rbytes..(r + 1) * rbytes], code, &x[ti * k..(ti + 1) * k]);
                        let d = (out[ti * nrows + r] as f64) - ref_v;
                        diff_sq += d * d;
                        ref_sq += ref_v * ref_v;
                    }
                    let rel_l2 = (diff_sq / (ref_sq + 1e-12)).sqrt();
                    assert!(rel_l2 < 1e-4, "k={k} {code:?} ti={ti}: rel_l2={rel_l2}");
                }
            }
        }
    }
}
