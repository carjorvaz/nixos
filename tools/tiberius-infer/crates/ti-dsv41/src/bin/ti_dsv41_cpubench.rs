//! CPU micro-benchmark & real-shard parity verifier for `DeepSeek-V4.1-Flash IQ2_XXS`
//! (`IQ1_M`, `IQ2_XXS`, `IQ2_XS`, 12-thread pool, and `fsdax` Optane Engram gather).

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use ti_dsv41::config::Dsv41Config;
use ti_dsv41::cpu_iq::{active_isa_label, matmul_rows_mt, matmul_rows_mt_ptr, matmul_rows_packed_ptr, Dsv41CpuPool};
use ti_dsv41::engram::{engram_hash_sequence, gather_engram_rows_f32};
use ti_dsv41::quants::{
    dequantize_row_iq1_m, dequantize_row_iq2_xs, dequantize_row_iq2_xxs, dequantize_row_iq4_nl,
    dequantize_row_q5_k, dequantize_row_q8_0, dot_iq1_m_q8_k_scalar, dot_iq2_xs_q8_k_scalar,
    dot_iq2_xxs_q8_k_scalar, quantize_row_q8_k, BlockQ8K, QK4_NL, QK8_0, QK_K,
};
use ti_format::gguf::{GgmlType, GgufModel};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let model_path = args
        .iter()
        .skip(1)
        .find(|a| !a.starts_with("--"))
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(
                "/data/models/dsv41-iq2xxs/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf",
            )
        });
    let dump_path = args
        .windows(2)
        .find(|w| w[0] == "--dump-dequant")
        .map(|w| PathBuf::from(&w[1]));
    let t0 = Instant::now();
    let m = GgufModel::open(&model_path)?;
    let cfg = Dsv41Config::from_gguf(&m)?;
    println!(
        "Loaded {} ({} shards, {} tensors) in {:.2}s; isa={}",
        model_path.display(),
        m.shards.len(),
        m.tensors.len(),
        t0.elapsed().as_secs_f64(),
        active_isa_label()
    );

    // Find one layer for each quant format among routed experts.
    let mut pick: [(GgmlType, Option<(usize, String)>); 3] = [
        (GgmlType::IQ1_M, None),
        (GgmlType::IQ2_XXS, None),
        (GgmlType::IQ2_XS, None),
    ];
    for il in 0..cfg.block_count {
        let name = format!("blk.{il}.ffn_gate_exps.weight");
        let info = m.tensor_info(&name).unwrap();
        for p in &mut pick {
            if p.0 == info.ggml_type && p.1.is_none() {
                p.1 = Some((il, name.clone()));
            }
        }
    }

    let pool = Dsv41CpuPool::global(12);
    // Spin up all 12 physical cores and wake CPU P-states before first micro-benchmark.
    pool.parallel_for(12, &0usize, |_, _| {
        let mut x = 1.0f64;
        for _ in 0..200_000 {
            x = std::hint::black_box(x * 1.000001 + 0.000001);
        }
    });
    let n_embd = cfg.n_embd;
    let n_ff = cfg.n_ff_exp;
    let nb = n_embd / QK_K;

    let mut q_toks = vec![vec![BlockQ8K::default(); nb]; 16];
    for t in 0..16 {
        let mut x = vec![0.0f32; n_embd];
        for (i, v) in x.iter_mut().enumerate() {
            *v = (((i * 13 + t * 7) as f32) * 0.031).sin() * 1.1;
        }
        quantize_row_q8_k(&x, &mut q_toks[t]);
    }

    for (ty, found) in pick {
        let Some((il, name)) = found else { continue };
        let exp_bytes = m.tensor_bytes(&name).unwrap();
        let rb = ty.nbytes(n_embd)?;
        let mat_bytes_len = n_ff * rb;
        // Take expert 17
        let src = &exp_bytes[17 * mat_bytes_len..18 * mat_bytes_len];
        // Materialize in anonymous RAM once to benchmark pure DDR4 bandwidth (avoiding cold file fault noise).
        let mat = src.to_vec();

        // Verify parity against scalar reference on first 16 rows
        let mut check_out = vec![0.0f32; n_ff];
        let y1 = [q_toks[0].as_slice()];
        matmul_rows_mt(ty, &mat, rb, 0, 16, &y1, &mut check_out, n_ff);
        let mut max_err = 0.0f32;
        for r in 0..16 {
            let row = &mat[r * rb..(r + 1) * rb];
            let s = match ty {
                GgmlType::IQ1_M => dot_iq1_m_q8_k_scalar(row, y1[0]),
                GgmlType::IQ2_XXS => dot_iq2_xxs_q8_k_scalar(row, y1[0]),
                GgmlType::IQ2_XS => dot_iq2_xs_q8_k_scalar(row, y1[0]),
                _ => unreachable!(),
            };
            max_err = max_err.max((check_out[r] - s).abs());
        }
        assert!(max_err < 1e-3, "parity mismatch on {ty:?}: {max_err}");

        for m_tok in [1usize, 2, 4, 8] {
            let ys: Vec<&[BlockQ8K]> = q_toks[..m_tok].iter().map(|v| v.as_slice()).collect();
            let mut out = vec![0.0f32; m_tok * n_ff];
            // Warmup + timed passes across n_ff=2304 rows (chunked across 12 threads)
            const RB: usize = 64;
            let n_chunks = (n_ff + RB - 1) / RB;
            struct Ctx<'a> {
                ty: GgmlType,
                mat: &'a [u8],
                rb: usize,
                n_ff: usize,
                ys: &'a [&'a [BlockQ8K]],
                out_ptr: usize,
            }
            let ctx = Ctx {
                ty,
                mat: &mat,
                rb,
                n_ff,
                ys: &ys,
                out_ptr: out.as_mut_ptr() as usize,
            };
            let run_once = || {
                pool.parallel_for(n_chunks, &ctx, |c, ci| {
                    let r0 = ci * RB;
                    let r1 = (r0 + RB).min(c.n_ff);
                    unsafe {
                        matmul_rows_mt_ptr(
                            c.ty,
                            c.mat,
                            c.rb,
                            r0,
                            r1,
                            c.ys,
                            c.out_ptr as *mut f32,
                            c.n_ff,
                        );
                    }
                });
            };
            for _ in 0..40 {
                run_once();
            }
            let reps = 80;
            let st = Instant::now();
            for _ in 0..reps {
                run_once();
            }
            let dt = st.elapsed().as_secs_f64();
            let us_per_mat = (dt * 1e6) / (reps as f64);
            let gbps = ((mat.len() as f64) * (reps as f64)) / dt / 1e9;
            // Full expert = gate + up + down ~= 3.16x single gate mat
            let est_expert_us = us_per_mat * 3.16;
            println!(
                "layer={il:2} {ty:?} M={m_tok}: max_err={max_err:.2e} mat_us={us_per_mat:6.1} bw={gbps:5.2} GB/s est_full_exp={est_expert_us:6.1} us"
            );
        }
    }

    // Benchmark cold DDR4 multi-expert pass (> 80 MiB total, exceeding 24.75 MiB L3 cache).
    for (ty, found) in [
        (GgmlType::IQ1_M, "blk.0.ffn_gate_exps.weight"),
        (GgmlType::IQ2_XXS, "blk.10.ffn_gate_exps.weight"),
        (GgmlType::IQ2_XS, "blk.17.ffn_gate_exps.weight"),
    ] {
        let exp_bytes = m.tensor_bytes(found).unwrap();
        let rb = ty.nbytes(n_embd)?;
        let mat_len = n_ff * rb;
        let n_exps = 36usize; // ~93-122 MiB > 24.75 MiB L3
        let slab = exp_bytes[..n_exps * mat_len].to_vec();
        const RB: usize = 64;
        let n_chunks = (n_ff + RB - 1) / RB;
        for m_tok in [1usize, 4usize, 16usize] {
            let mut packed = vec![BlockQ8K::default(); nb * m_tok];
            for i in 0..nb {
                for t in 0..m_tok {
                    packed[i * m_tok + t] = q_toks[t][i];
                }
            }
            let mut out = vec![0.0f32; m_tok * n_ff];
            // Warmup once across slab
            struct ColdCtx<'a> {
                ty: GgmlType,
                mat: &'a [u8],
                rb: usize,
                n_ff: usize,
                packed_ptr: usize,
                nb: usize,
                m_tok: usize,
                out_ptr: usize,
            }
            for e in 0..n_exps {
                let ctx = ColdCtx {
                    ty,
                    mat: &slab[e * mat_len..(e + 1) * mat_len],
                    rb,
                    n_ff,
                    packed_ptr: packed.as_ptr() as usize,
                    nb,
                    m_tok,
                    out_ptr: out.as_mut_ptr() as usize,
                };
                pool.parallel_for(n_chunks, &ctx, |c, ci| {
                    let r0 = ci * RB;
                    let r1 = (r0 + RB).min(c.n_ff);
                    unsafe {
                        matmul_rows_packed_ptr(c.ty, c.mat, c.rb, r0, r1, c.packed_ptr as *const BlockQ8K, c.nb, c.m_tok, c.out_ptr as *mut f32, c.n_ff);
                    }
                });
            }
            let st = Instant::now();
            for e in 0..n_exps {
                let ctx = ColdCtx {
                    ty,
                    mat: &slab[e * mat_len..(e + 1) * mat_len],
                    rb,
                    n_ff,
                    packed_ptr: packed.as_ptr() as usize,
                    nb,
                    m_tok,
                    out_ptr: out.as_mut_ptr() as usize,
                };
                pool.parallel_for(n_chunks, &ctx, |c, ci| {
                    let r0 = ci * RB;
                    let r1 = (r0 + RB).min(c.n_ff);
                    unsafe {
                        matmul_rows_packed_ptr(c.ty, c.mat, c.rb, r0, r1, c.packed_ptr as *const BlockQ8K, c.nb, c.m_tok, c.out_ptr as *mut f32, c.n_ff);
                    }
                });
            }
            let dt = st.elapsed().as_secs_f64();
            let us_per_mat = (dt * 1e6) / (n_exps as f64);
            let gbps = ((mat_len * n_exps) as f64) / dt / 1e9;
            println!(
                "ddr4-cold-packed ({} MiB) {ty:?} M={m_tok:2}: mat_us={us_per_mat:6.1} bw={gbps:5.2} GB/s est_full_exp={:6.1} us",
                (mat_len * n_exps) >> 20,
                us_per_mat * 3.16
            );
        }
    }

    // Benchmark fsdax Optane Engram gather + hash
    if let Some(tbl) = m.tensor_bytes("per_layer_token_embd.weight") {
        let tokens: Vec<i32> = (0..128).map(|i| 100 + (i * 97) % 50000).collect();
        let mut ids = vec![0u32; cfg.ple_n_heads];
        let mut out = vec![0.0f32; cfg.ple_n_heads * cfg.ple_head_dim];
        // Warmup
        for p in 1..64 {
            engram_hash_sequence(&cfg, 0, &tokens[..p], p - 1, &mut ids);
            gather_engram_rows_f32(tbl, cfg.ple_head_dim, &ids, &mut out);
        }
        let st = Instant::now();
        let reps = 200;
        for rep in 0..reps {
            let pos = 10 + (rep % 100);
            for e in 0..cfg.ple_layers.len() {
                engram_hash_sequence(&cfg, e, &tokens[..pos + 1], pos, &mut ids);
                gather_engram_rows_f32(tbl, cfg.ple_head_dim, &ids, &mut out);
            }
        }
        let us_per_tok = (st.elapsed().as_secs_f64() * 1e6) / (reps as f64);
        println!(
            "engram fsdax ({} layers × {} heads IQ4_NL): {:.1} us/tok (sum={:.4})",
            cfg.ple_layers.len(),
            cfg.ple_n_heads,
            us_per_tok,
            out.iter().take(16).sum::<f32>()
        );
    }

    if let Some(out_bin) = dump_path {
        let mut f = std::fs::File::create(&out_bin)?;
        let samples: &[(&str, GgmlType, usize)] = &[
            ("blk.0.ffn_gate_shexp.weight", GgmlType::Q5_K, QK_K),
            ("blk.0.attn_q_a.weight", GgmlType::Q8_0, QK8_0),
            ("per_layer_token_embd.weight", GgmlType::IQ4_NL, QK4_NL),
            ("blk.0.ffn_gate_exps.weight", GgmlType::IQ1_M, QK_K),
            ("blk.10.ffn_gate_exps.weight", GgmlType::IQ2_XXS, QK_K),
            ("blk.17.ffn_gate_exps.weight", GgmlType::IQ2_XS, QK_K),
        ];
        f.write_all(&(samples.len() as u32).to_le_bytes())?;
        for &(tname, expected_ty, nelems) in samples {
            let info = m.tensor_info(tname).unwrap();
            assert_eq!(info.ggml_type, expected_ty, "unexpected type for {tname}");
            let bsz = expected_ty.block_info().1;
            let raw = &m.tensor_bytes(tname).unwrap()[123 * bsz..124 * bsz];
            let mut vals = vec![0.0f32; nelems];
            match expected_ty {
                GgmlType::Q5_K => dequantize_row_q5_k(raw, &mut vals),
                GgmlType::Q8_0 => dequantize_row_q8_0(raw, &mut vals),
                GgmlType::IQ4_NL => dequantize_row_iq4_nl(raw, &mut vals),
                GgmlType::IQ1_M => dequantize_row_iq1_m(raw, &mut vals),
                GgmlType::IQ2_XXS => dequantize_row_iq2_xxs(raw, &mut vals),
                GgmlType::IQ2_XS => dequantize_row_iq2_xs(raw, &mut vals),
                _ => unreachable!(),
            }
            f.write_all(&(expected_ty as u32).to_le_bytes())?;
            f.write_all(&(nelems as u32).to_le_bytes())?;
            f.write_all(&(bsz as u32).to_le_bytes())?;
            f.write_all(raw)?;
            for v in vals {
                f.write_all(&v.to_le_bytes())?;
            }
        }
        println!("Dumped 6 real-block dequant samples to {}", out_bin.display());
    }

    Ok(())
}
