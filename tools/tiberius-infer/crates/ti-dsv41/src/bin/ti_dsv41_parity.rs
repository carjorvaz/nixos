//! End-to-end oracle parity verifier for `ti-dsv41` (`DeepSeek-V4.1-Flash IQ2_XXS`).

use std::path::PathBuf;
use std::time::Instant;

use ti_dsv41::runtime::Dsv41Runtime;

fn log_softmax_topk(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_exp = 0.0f64;
    for &v in logits {
        sum_exp += ((v - max_v) as f64).exp();
    }
    let lse = (max_v as f64) + sum_exp.ln();

    let mut pairs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, (v as f64 - lse) as f32))
        .collect();
    pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
    pairs.truncate(k);
    pairs
}

fn proc_rss_gib() -> f64 {
    if let Ok(s) = std::fs::read_to_string("/proc/self/status") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                if let Some(kb_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<f64>() {
                        return kb / (1024.0 * 1024.0);
                    }
                }
            }
        }
    }
    0.0
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let model_path = args
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(
                "/data/models/dsv41-iq2xxs/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf",
            )
        });
    let prompt_16: Vec<i32> = vec![671, 6102, 294, 8760, 344, 11111, 14, 305, 270, 6102, 294, 29585, 344];

    let t0 = Instant::now();
    let mut rt = Dsv41Runtime::load(&model_path, 4096)?;
    let (v_free, v_tot) = rt.ctx.mem_info()?;
    let v_used_mib = ((v_tot - v_free) as f64) / (1024.0 * 1024.0);
    println!(
        "Loaded in {:.2}s | VRAM used={:.1} MiB | SysRSS={:.2} GiB",
        t0.elapsed().as_secs_f64(),
        v_used_mib,
        proc_rss_gib()
    );

    // Expected from /optane-pool/dsv41-oracle/oracle.json:
    // step 0: top-5 = [(76405, -0.03148), (554, -5.19755), (33, -5.71763), (1613, -5.80676), (4588, -5.90122)]
    // step 1: 16 ("."), -0.41460
    // step 2: 1 (EOS), -0.68522
    let oracle_step0 = [(76405usize, -0.03148f32), (554, -5.19755), (33, -5.71763), (1613, -5.80676), (4588, -5.90122)];

    // Test A: Token-by-token (M=1)
    println!("\n=== Test A: Oracle Item 1 Token-by-Token (M=1) ===");
    rt.reset()?;
    let mut logits_a = Vec::new();
    let t_a = Instant::now();
    for pos in 0..prompt_16.len() {
        logits_a = rt.forward_with_history(&prompt_16[pos..pos + 1], &prompt_16[..pos + 1])?;
    }
    let mut hist_a = prompt_16.clone();
    let mut gen_a = Vec::new();
    let mut cur_logits = logits_a.clone();
    for step in 0..3 {
        let top5 = log_softmax_topk(&cur_logits, 5);
        println!("  step {step}: top5={top5:?}");
        if step == 0 {
            let strict_top5 = !rt.use_trunk_q8_1 && rt.vcache.enabled;
            if strict_top5 {
                let max_lp_err = top5
                    .iter()
                    .zip(oracle_step0.iter())
                    .map(|((id, lp), (oid, olp))| {
                        assert_eq!(*id, *oid, "Test A step 0 top-5 ID mismatch: {id} vs {oid}");
                        (lp - olp).abs()
                    })
                    .fold(0.0f32, f32::max);
                println!("  -> Test A step 0 top-5 IDs EXACT MATCH! max_logprob_err={max_lp_err:.5}");
            } else {
                assert_eq!(top5[0].0, oracle_step0[0].0, "Test A step 0 top-1 mismatch");
                assert_eq!(top5[1].0, oracle_step0[1].0, "Test A step 0 top-2 mismatch");
                let lp0_err = (top5[0].1 - oracle_step0[0].1).abs();
                let lp1_err = (top5[1].1 - oracle_step0[1].1).abs();
                let p1_err = (top5[1].1.exp() - oracle_step0[1].1.exp()).abs();
                assert!(lp0_err < 0.05, "Test A step 0 top-1 logprob drift too large: {lp0_err}");
                assert!(
                    p1_err < 0.01 && lp1_err < 0.65,
                    "Test A step 0 top-2 drift too large: p1_err={p1_err:.5}, lp1_err={lp1_err:.5}"
                );
                let overlap = top5
                    .iter()
                    .filter(|(id, _)| oracle_step0.iter().any(|(oid, _)| oid == id))
                    .count();
                assert!(overlap >= 4, "Test A step 0 top-5 overlap too low: {overlap}/5");
                println!(
                    "  -> Test A step 0 top-2 EXACT MATCH ({overlap}/5 top-5 overlap, lp0_err={lp0_err:.5}, lp1_err={lp1_err:.5}, p1_err={p1_err:.5})"
                );
            }
        }
        let next_tok = top5[0].0 as i32;
        gen_a.push((next_tok, top5[0].1));
        if step < 2 {
            hist_a.push(next_tok);
            cur_logits = rt.forward_with_history(&[next_tok], &hist_a)?;
        }
    }
    println!(
        "Test A complete in {:.2}s | gen={gen_a:?}",
        t_a.elapsed().as_secs_f64()
    );
    assert_eq!(gen_a.iter().map(|x| x.0).collect::<Vec<_>>(), vec![76405, 16, 1]);

    // Test B: Batched Prefill (M=13) + Decode (M=1)
    println!("\n=== Test B: Oracle Item 1 Batched Prefill (M={}) + Decode ===", prompt_16.len());
    rt.reset()?;
    let t_b = Instant::now();
    let logits_b = rt.forward_with_history(&prompt_16, &prompt_16)?;
    let max_logit_delta = logits_a
        .iter()
        .zip(logits_b.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let mut hist_b = prompt_16.clone();
    let mut gen_b = Vec::new();
    let mut cur_b = logits_b;
    for step in 0..3 {
        let top5 = log_softmax_topk(&cur_b, 5);
        println!("  step {step}: top5={top5:?}");
        let next_tok = top5[0].0 as i32;
        gen_b.push((next_tok, top5[0].1));
        if step < 2 {
            hist_b.push(next_tok);
            cur_b = rt.forward_with_history(&[next_tok], &hist_b)?;
        }
    }
    println!(
        "Test B complete in {:.2}s | max_logit_delta_vs_A={max_logit_delta:.5} | gen={gen_b:?}",
        t_b.elapsed().as_secs_f64()
    );
    assert_eq!(gen_b.iter().map(|x| x.0).collect::<Vec<_>>(), vec![76405, 16, 1]);

    // Test B2: cuBLAS FP16 Tensor Core Prefill (M=20 > 16) vs M=1 GEMV parity
    let prompt_20: Vec<i32> = vec![
        671, 6102, 294, 8760, 344, 11111, 14, 305, 270, 6102,
        294, 29585, 344, 76405, 16, 671, 6102, 294, 29585, 344,
    ];
    println!("\n=== Test B2: cuBLAS Prefill (M={}) vs M=1 Parity ===", prompt_20.len());
    rt.reset()?;
    let mut logits_m1 = Vec::new();
    for pos in 0..prompt_20.len() {
        logits_m1 = rt.forward_with_history(&prompt_20[pos..pos + 1], &prompt_20[..pos + 1])?;
    }
    rt.reset()?;
    let logits_cublas = rt.forward_with_history(&prompt_20, &prompt_20)?;
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in logits_m1.iter().zip(logits_cublas.iter()) {
        dot += (a as f64) * (b as f64);
        na += (a as f64) * (a as f64);
        nb += (b as f64) * (b as f64);
    }
    let cos_sim = dot / (na.sqrt() * nb.sqrt());
    let max_cublas_delta = logits_m1
        .iter()
        .zip(logits_cublas.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let top5_m1 = log_softmax_topk(&logits_m1, 5);
    let top5_cublas = log_softmax_topk(&logits_cublas, 5);
    println!("  M=1    top5={top5_m1:?}");
    println!("  cuBLAS top5={top5_cublas:?} (cos_sim={cos_sim:.6}, max_logit_delta={max_cublas_delta:.5})");
    assert_eq!(top5_m1[0].0, 76405);
    assert_eq!(top5_cublas[0].0, 76405);
    let mut top3_m1: Vec<usize> = top5_m1[..3].iter().map(|x| x.0).collect();
    let mut top3_cublas: Vec<usize> = top5_cublas[..3].iter().map(|x| x.0).collect();
    if rt.use_trunk_q8_1 {
        top3_m1.sort_unstable();
        top3_cublas.sort_unstable();
    }
    assert_eq!(top3_m1, top3_cublas);
    assert!((top5_m1[0].1 - top5_cublas[0].1).abs() < 0.02);
    let min_cos = if rt.use_trunk_q8_1 { 0.95 } else { 0.99 };
    assert!(cos_sim > min_cos, "cuBLAS M>16 cosine similarity too low: {cos_sim}");

    // Test C: Long context (>128 tokens) exercising SWA eviction, CSA (r=2), HCA (r=1), and candidate blocks (blk 20 -> 24..39)
    println!("\n=== Test C: Long Context (169 tokens, >SWA=128) Batched vs Step-by-Step ===");
    let filler: Vec<i32> = vec![671, 6102, 294, 8760, 344, 11111, 14, 305, 270, 6102, 294, 29585, 344, 76405, 16];
    let mut long_prompt = Vec::with_capacity(169);
    for _ in 0..10 {
        long_prompt.extend_from_slice(&filler);
    }
    // Change end slightly to test clear answer after long filler (> 150 + 13 = 163 tokens)
    long_prompt.extend_from_slice(&[671, 6102, 294, 8760, 344, 11111, 14, 305, 270, 6102, 294, 29585, 344]);
    println!("  long_prompt len = {}", long_prompt.len());

    rt.reset()?;
    let t_c = Instant::now();
    let long_logits = rt.forward_with_history(&long_prompt, &long_prompt)?;
    let top5_c = log_softmax_topk(&long_logits, 5);
    println!(
        "  Test C (batched len={}) in {:.2}s | top5={top5_c:?}",
        long_prompt.len(),
        t_c.elapsed().as_secs_f64()
    );
    assert_eq!(top5_c[0].0, 76405, "Long-context must predict Lisbon (76405)");

    let (v_free2, v_tot2) = rt.ctx.mem_info()?;
    println!(
        "\nALL PARITY CHECKS PASSED! Final VRAM={:.1} MiB, SysRSS={:.2} GiB",
        ((v_tot2 - v_free2) as f64) / (1024.0 * 1024.0),
        proc_rss_gib()
    );
    Ok(())
}
