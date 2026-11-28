//! Phase 2.4b kernel accuracy, radix top-k, vcache parity, decode (`c1`), and prefill (`1K/4K`) benchmark for `ti-dsv41`.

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

fn argmax_f32(logits: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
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

fn mem_avail_gib() -> f64 {
    if let Ok(s) = std::fs::read_to_string("/proc/meminfo") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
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

fn run_c1_decode(rt: &mut Dsv41Runtime, label: &str, warmup: usize, n_dec: usize) -> Result<(), Box<dyn std::error::Error>> {
    rt.reset()?;
    let seed_prompt: Vec<i32> = (0..64).map(|i| (100 + ((i * 73) % 20000)) as i32).collect();
    let mut d_hist = seed_prompt.clone();
    let mut next = argmax_f32(&rt.forward_with_history(&seed_prompt, &d_hist)?) as i32;
    for _ in 0..warmup {
        d_hist.push(next);
        let l = rt.forward_with_history(&[next], &d_hist)?;
        next = argmax_f32(&l) as i32;
    }

    rt.reset_stats();
    let t_dec = Instant::now();
    for _ in 0..n_dec {
        d_hist.push(next);
        let l = rt.forward_with_history(&[next], &d_hist)?;
        next = argmax_f32(&l) as i32;
    }
    let dt_dec = t_dec.elapsed().as_secs_f64();
    let ms_tok = (dt_dec * 1000.0) / (n_dec as f64);
    println!(
        "{label} ({n_dec} tok): {:.2} tok/s ({ms_tok:.2} ms/tok) | hit_rate={:.2}% (swaps={}) | SysRSS={:.2} GiB | MemAvail={:.2} GiB",
        (n_dec as f64) / dt_dec,
        rt.vcache.hit_rate_pct(),
        rt.vcache.swaps,
        proc_rss_gib(),
        mem_avail_gib()
    );
    println!(
        "  breakdown ms/tok: trunk={:.2} attn={:.2} moe_total={:.2} (router_sync={:.2} cpu_moe={:.2}) engram={:.2}",
        (rt.stats.trunk_us as f64) / 1000.0 / (n_dec as f64),
        (rt.stats.attn_us as f64) / 1000.0 / (n_dec as f64),
        (rt.stats.moe_us as f64) / 1000.0 / (n_dec as f64),
        (rt.stats.router_sync_us as f64) / 1000.0 / (n_dec as f64),
        (rt.stats.cpu_moe_us as f64) / 1000.0 / (n_dec as f64),
        (rt.stats.engram_us as f64) / 1000.0 / (n_dec as f64),
    );
    if let Some(s) = rt.gpu_breakdown_summary() {
        println!("  gpu_events ms/tok: {s}");
    }
    Ok(())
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

    let max_ctx = std::env::var("TI_DSV41_MAX_CTX")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(8192);
    let t0 = Instant::now();
    let mut rt = Dsv41Runtime::load_with_options(&model_path, max_ctx, None)?;
    rt.profile_phases = true;
    let load_s = t0.elapsed().as_secs_f64();
    let (v_free, v_tot) = rt.ctx.mem_info()?;
    let v_used_mib = ((v_tot - v_free) as f64) / (1024.0 * 1024.0);
    println!(
        "Startup={load_s:.2}s | max_ctx={max_ctx} | VRAM={v_used_mib:.1} MiB | resident_exps={} | SysRSS={:.2} GiB | MemAvail={:.2} GiB",
        rt.vcache.resident_experts,
        proc_rss_gib(),
        mem_avail_gib()
    );
    assert!(v_used_mib <= 21504.0, "VRAM limit exceeded: {v_used_mib}");

    if std::env::var("TI_DSV41_BENCH_EXTRA").ok().as_deref() == Some("1") {
        // 1. Coherent prompt c1 decode (extended prompt_16, natural language distribution)
        let base_p: Vec<i32> = vec![671, 6102, 294, 8760, 344, 11111, 14, 305, 270, 6102, 294, 29585, 344, 76405, 16];
        let mut coh_prompt = Vec::with_capacity(64);
        while coh_prompt.len() < 64 {
            coh_prompt.extend_from_slice(&base_p);
        }
        coh_prompt.truncate(64);
        rt.reset()?;
        let mut hist = coh_prompt.clone();
        let mut next = argmax_f32(&rt.forward_with_history(&coh_prompt, &hist)?) as i32;
        for _ in 0..64 {
            hist.push(next);
            next = argmax_f32(&rt.forward_with_history(&[next], &hist)?) as i32;
        }
        rt.reset_stats();
        let t_coh = Instant::now();
        for _ in 0..128 {
            hist.push(next);
            next = argmax_f32(&rt.forward_with_history(&[next], &hist)?) as i32;
        }
        let dt_coh = t_coh.elapsed().as_secs_f64();
        println!(
            "c1 coherent (128 tok): {:.2} tok/s ({:.2} ms/tok) | hit_rate={:.2}% (swaps={}) | SysRSS={:.2} GiB",
            128.0 / dt_coh,
            dt_coh * 1000.0 / 128.0,
            rt.vcache.hit_rate_pct(),
            rt.vcache.swaps,
            proc_rss_gib()
        );
        if let Some(s) = rt.gpu_breakdown_summary() {
            println!("  gpu_events ms/tok: {s}");
        }

        // 2. Batched M=4 decode throughput (c4 aggregate equivalent: 32 steps x 4 tokens = 128 tokens)
        rt.reset()?;
        let mut b_hist: Vec<i32> = (0..128).map(|i| base_p[i % base_p.len()]).collect();
        let _ = rt.forward_with_history(&b_hist, &b_hist)?;
        for s in 0..16 {
            let step_toks = [base_p[s % base_p.len()], base_p[(s + 1) % base_p.len()], base_p[(s + 2) % base_p.len()], base_p[(s + 3) % base_p.len()]];
            b_hist.extend_from_slice(&step_toks);
            let _ = rt.forward_with_history(&step_toks, &b_hist)?;
        }
        rt.reset_stats();
        let t_c4 = Instant::now();
        for s in 0..32 {
            let step_toks = [base_p[s % base_p.len()], base_p[(s + 1) % base_p.len()], base_p[(s + 2) % base_p.len()], base_p[(s + 3) % base_p.len()]];
            b_hist.extend_from_slice(&step_toks);
            let _ = rt.forward_with_history(&step_toks, &b_hist)?;
        }
        let dt_c4 = t_c4.elapsed().as_secs_f64();
        println!(
            "c4 batched M=4 (128 tok): {:.2} tok/s agg ({:.2} ms/step) | hit_rate={:.2}% (swaps={}) | SysRSS={:.2} GiB",
            128.0 / dt_c4,
            dt_c4 * 1000.0 / 32.0,
            rt.vcache.hit_rate_pct(),
            rt.vcache.swaps,
            proc_rss_gib()
        );

        // 3. Long prefill (32K when max_ctx >= 32768)
        if max_ctx >= 32768 {
            rt.reset()?;
            rt.reset_stats();
            let toks: Vec<i32> = (0..32768).map(|i| (500 + ((i * 131) % 30000)) as i32).collect();
            let tp = Instant::now();
            let _ = rt.forward_with_history(&toks, &toks)?;
            let dt_p = tp.elapsed().as_secs_f64();
            let (vf, vt) = rt.ctx.mem_info()?;
            println!(
                "prefill 32768: {:.1} tok/s ({dt_p:.2}s) | hit_rate={:.2}% | trunk={:.2}s attn={:.2}s moe={:.2}s (cpu={:.2}s) | VRAM={:.1} MiB | SysRSS={:.2} GiB",
                32768.0 / dt_p,
                rt.vcache.hit_rate_pct(),
                (rt.stats.trunk_us as f64) / 1e6,
                (rt.stats.attn_us as f64) / 1e6,
                (rt.stats.moe_us as f64) / 1e6,
                (rt.stats.cpu_moe_us as f64) / 1e6,
                ((vt - vf) as f64) / (1024.0 * 1024.0),
                proc_rss_gib(),
            );
        }
        return Ok(());
    }

    if std::env::var("TI_DSV41_KERNEL_PROFILE").ok().as_deref() == Some("1") {
        println!("\n=== M=1 Per-Kernel Roofline Profile (40 layers) ===");
        rt.profile_decode_kernels()?;
        return Ok(());
    }

    let decode_only = std::env::var("TI_DSV41_BENCH_DECODE_ONLY").ok().as_deref() == Some("1");
    if decode_only {
        println!("\n=== Decode Throughput Benchmark ONLY (c1 cold/warmup) ===");
        run_c1_decode(&mut rt, "c1 decode (post-load)", 128, 128)?;
        return Ok(());
    }

    println!("\n=== 1. GPU __dp4a, Fused moe6 & Radix Top-K Verification ===");
    rt.verify_dp4a_kernels()?;
    rt.verify_indexer_topk()?;

    println!("\n=== 2. Oracle Parity With Adaptive ~14 GiB vcache ===");
    let prompt_16 = vec![671, 6102, 294, 8760, 344, 11111, 14, 305, 270, 6102, 294, 29585, 344];
    rt.reset()?;
    let mut logits = rt.forward_with_history(&prompt_16, &prompt_16)?;
    let mut hist = prompt_16.clone();
    let mut gen = Vec::new();
    for step in 0..3 {
        let top5 = log_softmax_topk(&logits, 5);
        println!("  step {step}: top5={top5:?}");
        if step == 0 {
            let expected = [76405usize, 554, 33, 1613, 4588];
            let got: Vec<usize> = top5.iter().map(|x| x.0).collect();
            assert_eq!(got, expected, "vcache step-0 top5 mismatch");
        }
        let next_tok = top5[0].0 as i32;
        gen.push(next_tok);
        if step < 2 {
            hist.push(next_tok);
            logits = rt.forward_with_history(&[next_tok], &hist)?;
        }
    }
    assert_eq!(gen, vec![76405, 16, 1]);
    println!("  Oracle parity PASSED with vcache enabled! hit_rate={:.2}%", rt.vcache.hit_rate_pct());

    println!("\n=== 3. Decode Throughput Benchmark (c1 cold/warmup) ===");
    run_c1_decode(&mut rt, "c1 decode (post-load)", 128, 128)?;

    println!("\n=== 4. Batched Prefill Benchmark (1K / 4K) ===");
    for plen in [1024usize, 4096usize] {
        rt.reset()?;
        rt.reset_stats();
        let toks: Vec<i32> = (0..plen).map(|i| (500 + ((i * 131) % 30000)) as i32).collect();
        let tp = Instant::now();
        let _ = rt.forward_with_history(&toks, &toks)?;
        let dt_p = tp.elapsed().as_secs_f64();
        println!(
            "prefill {plen}: {:.1} tok/s ({dt_p:.2}s) | hit_rate={:.2}% | trunk={:.2}s attn={:.2}s moe={:.2}s (cpu={:.2}s) | SysRSS={:.2} GiB",
            (plen as f64) / dt_p,
            rt.vcache.hit_rate_pct(),
            (rt.stats.trunk_us as f64) / 1e6,
            (rt.stats.attn_us as f64) / 1e6,
            (rt.stats.moe_us as f64) / 1e6,
            (rt.stats.cpu_moe_us as f64) / 1e6,
            proc_rss_gib(),
        );
    }

    println!("\n=== 5. Decode Throughput Benchmark (c1 warm post-4K) ===");
    run_c1_decode(&mut rt, "c1 decode (warm)", 64, 128)?;

    let (v_free2, v_tot2) = rt.ctx.mem_info()?;
    let final_vram = ((v_tot2 - v_free2) as f64) / (1024.0 * 1024.0);
    let final_rss = proc_rss_gib();
    println!(
        "\nFinal VRAM={final_vram:.1} MiB | Final SysRSS={final_rss:.2} GiB | MemAvail={:.2} GiB",
        mem_avail_gib()
    );
    assert!(final_vram <= 21504.0, "VRAM limit exceeded: {final_vram:.1}");
    assert!(final_rss <= 145.0, "SysRSS limit exceeded: {final_rss:.2} GiB");
    Ok(())
}
