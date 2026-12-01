use std::path::PathBuf;
use std::time::Instant;

use ti_cpu::{
    expert_forward_f64_oracle, fp16_to_fp32, fp32_to_fp16_bits, Hy4ExpertArena, MoePool, SkCode,
    HY4_D, HY4_TOPK,
};
use ti_hy4::attn::AttnPrecision;
use ti_hy4::dfly2::{DraftMode, DFLY_DEFAULT_MAX_K, DFLY_KMAX};
use ti_hy4::fast_moe::{has_fast_avx512, FastMoePool};
use ti_hy4::gpu_runtime::{GpuRuntimeOptions, DEFAULT_PREFILL_CHUNK};
use ti_hy4::{argmax_f32, compare_f32, read_npy_f32, BatchTokenStep, Hy4GpuRuntime, Hy4Runtime};
use ti_kv::KvDtype;
use ti_sched::SamplingParams;

fn parse_ids_file(path: &std::path::Path) -> Result<Vec<i32>, String> {
    let txt = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut out = Vec::new();
    for tok in txt.split(|c: char| c.is_whitespace() || c == ',' || c == '[' || c == ']') {
        if tok.is_empty() {
            continue;
        }
        let id = tok
            .parse::<i32>()
            .map_err(|e| format!("bad token id '{tok}' in {}: {e}", path.display()))?;
        out.push(id);
    }
    Ok(out)
}

fn read_rss_mib() -> f64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(s) = std::fs::read_to_string("/proc/self/status") {
            for line in s.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    if let Some(kb_str) = rest.split_whitespace().next() {
                        if let Ok(kb) = kb_str.parse::<f64>() {
                            return kb / 1024.0;
                        }
                    }
                }
            }
        }
    }
    0.0
}

fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_arg<T: std::str::FromStr>(args: &[String], i: &mut usize, flag: &str) -> Result<T, String> {
    let raw = next_arg(args, i, flag)?;
    raw.parse::<T>()
        .map_err(|_| format!("invalid {flag}: {raw}"))
}

fn main() {
    if let Err(e) = run() {
        eprintln!("ti-hy4-parity error: {e}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let mut strata: Option<PathBuf> = None;
    let mut engram: Option<PathBuf> = None;
    let mut oracle: Option<PathBuf> = None;
    let mut mmap_experts = false;
    let mut kv_q8 = false;
    let mut fp16_act = false;
    let mut use_gpu = false;
    let mut use_cuda_graphs = true;
    let mut prefill_chunk = DEFAULT_PREFILL_CHUNK;
    let mut prefill_cpu_frac = 0.75f32;
    let mut vcache_frac = 0.35f32;
    let mut vcache_decay = 0.992f64;
    let mut vcache_max_swaps = 4usize;
    let mut pcie_miss_frac = -1.0f32;
    let mut moe_hi = true;
    let mut draft_mode = DraftMode::Off;
    let mut dfly_max_k = DFLY_DEFAULT_MAX_K;
    let mut dfly_conf = 0.30f32;
    let mut expert_profile: Option<PathBuf> = None;
    let mut record_expert_profile: Option<PathBuf> = None;
    let mut vram_experts_mib = 0usize;
    let mut max_kv_tokens = 8192usize;
    let mut gen_steps = 8usize;
    let mut threads = 12usize;
    let mut swa_wrap_check = false;
    let mut self_test_fast_moe = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--strata" => {
                strata = Some(PathBuf::from(next_arg(&args, &mut i, "--strata")?));
            }
            "--engram" => {
                engram = Some(PathBuf::from(next_arg(&args, &mut i, "--engram")?));
            }
            "--oracle" => {
                oracle = Some(PathBuf::from(next_arg(&args, &mut i, "--oracle")?));
            }
            "--mmap-experts" => mmap_experts = true,
            "--kv-q8" => kv_q8 = true,
            "--fp16-act" => fp16_act = true,
            "--gpu" => use_gpu = true,
            "--no-cuda-graphs" => use_cuda_graphs = false,
            "--cuda-graphs" => use_cuda_graphs = true,
            "--prefill-chunk" => {
                prefill_chunk = parse_arg(&args, &mut i, "--prefill-chunk")?;
            }
            "--prefill-cpu-frac" => {
                prefill_cpu_frac = parse_arg::<f32>(&args, &mut i, "--prefill-cpu-frac")?.clamp(0.0, 1.0);
            }
            "--vcache-frac" => {
                vcache_frac = parse_arg::<f32>(&args, &mut i, "--vcache-frac")?.clamp(0.0, 0.8);
            }
            "--vcache-decay" => {
                vcache_decay = parse_arg(&args, &mut i, "--vcache-decay")?;
            }
            "--vcache-max-swaps" => {
                vcache_max_swaps = parse_arg(&args, &mut i, "--vcache-max-swaps")?;
            }
            "--pcie-miss-frac" => {
                pcie_miss_frac = parse_arg(&args, &mut i, "--pcie-miss-frac")?;
            }
            "--moe-act" => {
                match next_arg(&args, &mut i, "--moe-act")? {
                    "q8" | "Q8" => moe_hi = false,
                    "hi" | "HI" => moe_hi = true,
                    other => {
                        return Err(format!("unknown --moe-act: {other}"));
                    }
                }
            }
            "--dfly-max-k" => {
                dfly_max_k = parse_arg::<usize>(&args, &mut i, "--dfly-max-k")?.clamp(1, DFLY_KMAX);
            }
            "--draft" => {
                draft_mode = DraftMode::parse(next_arg(&args, &mut i, "--draft")?)?;
            }
            "--dfly-conf" => {
                dfly_conf = parse_arg(&args, &mut i, "--dfly-conf")?;
            }
            "--expert-profile" => {
                expert_profile = Some(PathBuf::from(next_arg(&args, &mut i, "--expert-profile")?));
            }
            "--record-expert-profile" => {
                record_expert_profile =
                    Some(PathBuf::from(next_arg(&args, &mut i, "--record-expert-profile")?));
            }
            "--vram-experts-mib" => {
                vram_experts_mib = parse_arg(&args, &mut i, "--vram-experts-mib")?;
            }
            "--max-kv-tokens" => {
                max_kv_tokens = parse_arg(&args, &mut i, "--max-kv-tokens")?;
            }
            "--gen" => {
                gen_steps = parse_arg(&args, &mut i, "--gen")?;
            }
            "--threads" => {
                threads = parse_arg(&args, &mut i, "--threads")?;
            }
            "--swa-wrap-check" => swa_wrap_check = true,
            "--self-test-fast-moe" => self_test_fast_moe = true,
            "-h" | "--help" => {
                println!(
                    "Usage: ti-hy4-parity --strata PATH --engram PATH --oracle DIR [--gpu] [--no-cuda-graphs] [--prefill-chunk 256] [--prefill-cpu-frac 0.70] [--vcache-frac 0.35] [--moe-act hi|q8] [--draft off|dfly2] [--dfly-max-k 3] [--dfly-conf 0.30] [--expert-profile PATH] [--record-expert-profile PATH] [--vram-experts-mib 0] [--max-kv-tokens 8192] [--mmap-experts] [--kv-q8] [--fp16-act] [--gen 8] [--threads 12]"
                );
                return Ok(());
            }
            other => {
                return Err(format!("unknown arg: {other}"));
            }
        }
        i += 1;
    }

    if self_test_fast_moe {
        return run_fast_moe_self_test(threads);
    }

    let strata_path = strata.ok_or_else(|| "--strata is required".to_string())?;
    let oracle_dir = oracle.ok_or_else(|| "--oracle is required".to_string())?;
    let prompt_ids = parse_ids_file(&oracle_dir.join("prompt_ids.txt"))?;
    let ref_gen_ids = parse_ids_file(&oracle_dir.join("gen_ids.txt"))
        .unwrap_or_default();

    let t_load = Instant::now();
    if use_gpu {
        let kv_dtype = if kv_q8 { KvDtype::Q8 } else { KvDtype::Fp16 };
        let mut gpu = Hy4GpuRuntime::load_with_options(
            &strata_path,
            engram.as_deref(),
            GpuRuntimeOptions {
                mmap_experts,
                threads,
                vram_experts_mib,
                max_kv_tokens,
                kv_dtype,
                max_swa_slots: 2,
                use_cuda_graphs,
                prefill_chunk,
                prefill_cpu_frac,
                vcache_frac,
                vcache_decay,
                vcache_max_swaps,
                pcie_miss_frac,
                moe_hi,
                draft_mode,
                dfly_max_k,
                dfly_conf_threshold: dfly_conf,
                expert_profile_path: expert_profile,
                record_profile_path: record_expert_profile,
            },
        )?;
        gpu.set_precision(AttnPrecision { kv_q8, fp16_act });
        if swa_wrap_check {
            let synth: Vec<i32> = (0..600)
                .map(|idx| prompt_ids[idx % prompt_ids.len()])
                .collect();
            let vocab = gpu.cfg().vocab;
            let orig_chunk = gpu.prefill_chunk;

            gpu.prefill_chunk = 256;
            let (mut s_256, _) = gpu.kv_pool.allocate_seq(&[]).expect("alloc ref256 seq");
            let mut h_256 = Vec::new();
            let log_256 = gpu
                .forward_sequence_parity(&synth, &mut s_256, &mut h_256)
                .expect("swa wrap chunk=256 ref");
            gpu.kv_pool.free_seq(s_256);

            gpu.prefill_chunk = orig_chunk.max(600).min(gpu.max_chunk);
            let (mut s_test, _) = gpu.kv_pool.allocate_seq(&[]).expect("alloc test seq");
            let mut h_test = Vec::new();
            let t_w = Instant::now();
            let log_test = gpu
                .forward_sequence_parity(&synth, &mut s_test, &mut h_test)
                .expect("swa wrap chunked test");
            let dt = t_w.elapsed().as_secs_f64();
            gpu.kv_pool.free_seq(s_test);

            let ref_last = &log_256[log_256.len() - vocab..];
            let test_last = &log_test[log_test.len() - vocab..];
            let st = compare_f32(test_last, ref_last);
            let (g1, gv1) = argmax_f32(test_last);
            let (r1, rv1) = argmax_f32(ref_last);
            println!(
                "SWA wrap parity (len=600, chunk={} vs 256, {dt:.2}s): rel_l2={:.3e} cos={:.6} top1: got={g1} ({gv1:.4}) vs ref={r1} ({rv1:.4})",
                gpu.prefill_chunk, st.rel_l2, st.cosine
            );
            let min_cos = if vram_experts_mib == 0 && prefill_cpu_frac >= 1.0 {
                0.999
            } else {
                0.99
            };
            if st.cosine < min_cos || g1 != r1 {
                eprintln!("FAILED SWA wrap parity check (cos {:.6} < {min_cos:.3} or top1 mismatch)!", st.cosine);
                std::process::exit(1);
            }
            return Ok(());
        }
        let (free_b, total_b) = gpu.ctx.mem_info().unwrap_or((0, 0));
        let used_mib = (total_b.saturating_sub(free_b)) as f64 / (1024.0 * 1024.0);
        println!(
            "Loaded Hy4GpuRuntime in {:.2} s (VRAM={:.1} MiB used, budget_est={:.2} GiB, vram_experts={}, cublas={}, cuda_graphs={}, prefill_chunk={}, mmap_experts={}, kv_q8={}, fp16_act={}, VmRSS={:.1} MiB)",
            t_load.elapsed().as_secs_f64(),
            used_mib,
            gpu.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            gpu.vram_experts_loaded,
            gpu.has_cublas,
            gpu.use_cuda_graphs,
            gpu.prefill_chunk,
            mmap_experts,
            kv_q8,
            fp16_act,
            read_rss_mib(),
        );
        let (mut seq_state, _) = gpu.kv_pool.allocate_seq(&[]).expect("alloc seq");
        let mut hist = Vec::new();
        let t_pf = Instant::now();
        let logits_last = gpu
            .forward_sequence_parity(&prompt_ids, &mut seq_state, &mut hist)
            .expect("gpu prefill");
        let t_pf_s = t_pf.elapsed().as_secs_f64();
        let vocab = gpu.cfg().vocab;
        let last_row = &logits_last[logits_last.len() - vocab..];

        let ref_logits_path = if oracle_dir.join("tensors/logits.npy").is_file() {
            oracle_dir.join("tensors/logits.npy")
        } else {
            oracle_dir.join("logits.npy")
        };
        if ref_logits_path.is_file() {
            let ref_logits = read_npy_f32(&ref_logits_path).expect("read logits.npy");
            let pos15_off = (prompt_ids.len() - 1) * vocab;
            let st_p15 = compare_f32(last_row, &ref_logits.data[pos15_off..pos15_off + vocab]);
            let (got_top1, got_v1) = argmax_f32(last_row);
            let (ref_top1, ref_v1) = argmax_f32(&ref_logits.data[pos15_off..pos15_off + vocab]);
            println!(
                "  [GPU logits pos-last] rel_l2={:.3e} cos={:.6} top1: got={got_top1} ({got_v1:.4}) vs ref={ref_top1} ({ref_v1:.4}) | prefill={t_pf_s:.2} s",
                st_p15.rel_l2, st_p15.cosine
            );
        }

        let mut next_tok = argmax_f32(last_row).0 as i32;
        let mut gen_ids = Vec::with_capacity(gen_steps);
        let t_dec = Instant::now();
        let mut spec_drafted = 0usize;
        let mut spec_accepted = 0usize;
        let mut spec_steps = 0usize;
        if draft_mode == DraftMode::Dfly2 && gpu.dfly.is_some() {
            while gen_ids.len() < gen_steps {
                gen_ids.push(next_tok);
                if gen_ids.len() >= gen_steps {
                    break;
                }
                let a = hist.len();
                let rem = gen_steps - gen_ids.len();
                let win = gpu.kv_pool.window.max(1);
                let room = win - (a % win);
                let max_d = 7.min(rem.saturating_sub(1)).min(room.saturating_sub(1));
                let greedy_sp = SamplingParams::default();
                let mut spec_rng = 1u64;
                let drafted = if max_d > 0 {
                    gpu.dfly_draft_tokens(next_tok, a, &seq_state, max_d, &greedy_sp, &mut spec_rng)
                        .expect("dfly draft")
                } else {
                    Vec::new()
                };
                if drafted.is_empty() {
                    let sl = gpu
                        .forward_sequence_parity(&[next_tok], &mut seq_state, &mut hist)
                        .expect("gpu decode step");
                    next_tok = argmax_f32(&sl).0 as i32;
                    continue;
                }
                let m = drafted.len();
                let slots = gpu
                    .kv_pool
                    .reserve_positions(&mut seq_state, 1 + m)
                    .expect("reserve verify slots");
                let swa_slots: Vec<usize> = slots[1..].iter().map(|s| s.1).collect();
                gpu.snapshot_swa_for_spec(&swa_slots).expect("snapshot swa");

                let mut v_toks = Vec::with_capacity(1 + m);
                let mut v_pos = Vec::with_capacity(1 + m);
                let mut v_hists = Vec::with_capacity(1 + m);
                hist.push(next_tok);
                v_toks.push(next_tok);
                v_pos.push(a as i32);
                v_hists.push(hist.clone());
                for (k, dc) in drafted.iter().enumerate() {
                    hist.push(dc.token_id);
                    v_toks.push(dc.token_id);
                    v_pos.push((a + 1 + k) as i32);
                    v_hists.push(hist.clone());
                }
                let hrefs: Vec<&[i32]> = v_hists.iter().map(|v| v.as_slice()).collect();
                let srefs = vec![&seq_state; 1 + m];
                let lrows: Vec<usize> = (0..=m).collect();
                let logits = gpu
                    .step_batch(&BatchTokenStep {
                        tokens: &v_toks,
                        positions: &v_pos,
                        tok_histories: &hrefs,
                        seq_states: &srefs,
                        phys_slots: &slots,
                        logit_rows: &lrows,
                    })
                    .expect("spec verify batch");

                let mut acc = 0usize;
                let mut bonus = 0i32;
                for k in 0..=m {
                    let row = &logits[k * vocab..(k + 1) * vocab];
                    let t_k = argmax_f32(row).0 as i32;
                    if k < m && t_k == drafted[k].token_id {
                        acc += 1;
                    } else {
                        bonus = t_k;
                        break;
                    }
                }
                spec_drafted += m;
                spec_accepted += acc;
                spec_steps += 1;
                let new_len = a + 1 + acc;
                hist.truncate(new_len);
                gpu.finish_spec_verify(&mut seq_state, new_len, acc, &swa_slots, acc)
                    .expect("spec rollback");
                for dc in &drafted[..acc] {
                    if gen_ids.len() < gen_steps {
                        gen_ids.push(dc.token_id);
                    }
                }
                next_tok = bonus;
            }
        } else {
            for step in 0..gen_steps {
                gen_ids.push(next_tok);
                if step + 1 < gen_steps {
                    let sl = gpu
                        .forward_sequence_parity(&[next_tok], &mut seq_state, &mut hist)
                        .expect("gpu decode step");
                    next_tok = argmax_f32(&sl).0 as i32;
                }
            }
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        let matches: usize = gen_ids
            .iter()
            .zip(ref_gen_ids.iter())
            .filter(|(a, b)| a == b)
            .count();
        println!(
            "GPU Greedy gen ({gen_steps} tok in {dec_s:.2} s, {:.2} tok/s, draft={}, spec={spec_accepted}/{spec_drafted} over {spec_steps} steps, VmRSS={:.1} MiB): got={gen_ids:?} | ref={ref_gen_ids:?} | match={matches}/{}",
            (gen_steps.saturating_sub(1) as f64) / dec_s.max(1e-6),
            draft_mode.as_str(),
            read_rss_mib(),
            ref_gen_ids.len().min(gen_ids.len())
        );
        let tp = &gpu.total_profile;
        println!(
            "  [GPU profile] engram={:.2}ms attn_router={:.2}ms cpu_moe={:.2}ms gpu_moe={:.2}ms up_post={:.2}ms head={:.2}ms vram_hits={} cpu_misses={} hit_ratio={:.3}",
            tp.engram_us as f64 / 1000.0,
            tp.attn_router_us as f64 / 1000.0,
            tp.cpu_moe_us as f64 / 1000.0,
            tp.gpu_moe_us as f64 / 1000.0,
            tp.up_post_us as f64 / 1000.0,
            tp.head_us as f64 / 1000.0,
            tp.vram_hits,
            tp.cpu_misses,
            tp.vram_hit_ratio(),
        );
        let _ = gpu.flush_expert_profile();
        gpu.kv_pool.free_seq(seq_state);
        if !ref_gen_ids.is_empty() && matches != ref_gen_ids.len().min(gen_ids.len()) {
            std::process::exit(1);
        }
        return Ok(());
    }

    let mut rt = Hy4Runtime::load(
        &strata_path,
        engram.as_deref(),
        mmap_experts,
        threads,
    )?;
    rt.set_precision(AttnPrecision { kv_q8, fp16_act });
    println!(
        "Loaded Hy4Runtime in {:.2} s (mmap_experts={}, kv_q8={}, fp16_act={}, threads={}, ISA={:?}, VmRSS={:.1} MiB, prompt_len={})",
        t_load.elapsed().as_secs_f64(),
        mmap_experts,
        kv_q8,
        fp16_act,
        threads,
        ti_cpu::active_cpu_moe_isa(),
        read_rss_mib(),
        prompt_ids.len()
    );

    let tensors_dir = oracle_dir.join("tensors");
    let check_dir = if tensors_dir.is_dir() {
        tensors_dir
    } else {
        oracle_dir.clone()
    };

    let t_pf = Instant::now();
    let mut checked_layers = 0usize;
    let mut max_rel_l2 = 0.0f64;
    let x_final = rt
        .forward_chunk(&prompt_ids, |name, val| {
            let npy_path = check_dir.join(format!("{name}.npy"));
            if npy_path.is_file() {
                let ref_npy = read_npy_f32(&npy_path).expect("read ref npy");
                let st = compare_f32(val, &ref_npy.data);
                if st.rel_l2 > max_rel_l2 {
                    max_rel_l2 = st.rel_l2;
                }
                checked_layers += 1;
                let print_it = name.starts_with("x_L0_")
                    || name.starts_with("x_L1_")
                    || name.starts_with("x_L11_")
                    || name.starts_with("x_L21_")
                    || name.starts_with("x_L31_")
                    || name.starts_with("x_L41_")
                    || st.rel_l2 > 5e-3;
                if print_it {
                    println!(
                        "  [hook {name}] rel_l2={:.3e} max_abs={:.3e} cos={:.6} rms={:.3}",
                        st.rel_l2, st.max_abs, st.cosine, st.rms_ref
                    );
                }
            }
        })
        .expect("forward_chunk prompt");

    let t_prefill_s = t_pf.elapsed().as_secs_f64();
    let logits = rt
        .head_logits(&x_final, prompt_ids.len(), 0)
        .expect("head_logits");
    let vocab = rt.weights.cfg().vocab;

    let ref_logits_path = if check_dir.join("logits.npy").is_file() {
        check_dir.join("logits.npy")
    } else {
        oracle_dir.join("logits.npy")
    };
    if ref_logits_path.is_file() {
        let ref_logits = read_npy_f32(&ref_logits_path).expect("read logits.npy");
        let st = compare_f32(&logits, &ref_logits.data);
        let pos15_off = (prompt_ids.len() - 1) * vocab;
        let st_p15 = compare_f32(
            &logits[pos15_off..pos15_off + vocab],
            &ref_logits.data[pos15_off..pos15_off + vocab],
        );
        let (got_top1, got_v1) = argmax_f32(&logits[pos15_off..pos15_off + vocab]);
        let (ref_top1, ref_v1) = argmax_f32(&ref_logits.data[pos15_off..pos15_off + vocab]);
        println!(
            "  [logits.npy] all rel_l2={:.3e} cos={:.6} | pos-last rel_l2={:.3e} cos={:.6} top1: got={got_top1} ({got_v1:.4}) vs ref={ref_top1} ({ref_v1:.4})",
            st.rel_l2, st.cosine, st_p15.rel_l2, st_p15.cosine
        );
    }

    println!(
        "Prefill parity summary: {checked_layers} hooks checked, max_rel_l2={max_rel_l2:.3e}, time={t_prefill_s:.2} s, VmRSS={:.1} MiB",
        read_rss_mib()
    );

    let mut next_tok = {
        let (id, _) = Hy4Runtime::argmax_last(&logits, vocab);
        id
    };
    let mut gen_ids = Vec::with_capacity(gen_steps);
    let t_dec = Instant::now();
    for step in 0..gen_steps {
        gen_ids.push(next_tok);
        if step + 1 < gen_steps {
            let x_step = rt.forward_chunk(&[next_tok], |_, _| {}).expect("decode step");
            let step_logits = rt.head_logits(&x_step, 1, 0).expect("step head_logits");
            next_tok = Hy4Runtime::argmax_last(&step_logits, vocab).0;
        }
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    let matches: usize = gen_ids
        .iter()
        .zip(ref_gen_ids.iter())
        .filter(|(a, b)| a == b)
        .count();
    println!(
        "Greedy gen ({gen_steps} tok in {dec_s:.2} s, VmRSS={:.1} MiB): got={gen_ids:?} | ref={ref_gen_ids:?} | match={matches}/{}",
        read_rss_mib(),
        ref_gen_ids.len().min(gen_ids.len())
    );
    if !ref_gen_ids.is_empty() && matches != ref_gen_ids.len().min(gen_ids.len()) {
        std::process::exit(1);
    }
    Ok(())
}

fn rel_l2(got: &[f32], expected: &[f32]) -> f64 {
    assert_eq!(got.len(), expected.len());
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&a, &b) in got.iter().zip(expected.iter()) {
        let d = (a as f64) - (b as f64);
        diff_sq += d * d;
        ref_sq += (b as f64) * (b as f64);
    }
    (diff_sq / (ref_sq + 1e-12)).sqrt()
}

fn run_fast_moe_self_test(threads: usize) -> Result<(), String> {
    println!(
        "FastMoePool self-test: threads={} avx512={}",
        threads.max(1),
        has_fast_avx512()
    );

    let combos = [
        (SkCode::S1_25, SkCode::S1_5),
        (SkCode::S2K, SkCode::S3K),
        (SkCode::S3K, SkCode::S4K),
        (SkCode::S4K, SkCode::S5K),
        (SkCode::S5K, SkCode::S6K),
        (SkCode::S6K, SkCode::S8K),
        (SkCode::S8K, SkCode::S8K),
    ];

    let mut prng = 0x5EED_CAFE_1234_5678u64;
    let mut next_f32 = |scale: f32| -> f32 {
        prng = prng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((prng >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    };

    {
        let fast_pool = FastMoePool::new(threads);
        let ref_pool = MoePool::new(threads);
        for (ci, &(gu, dn)) in combos.iter().enumerate() {
            let pop = 24usize;
            let arena = Hy4ExpertArena::from_synthetic_limit(1, pop, gu, dn, 0x1000 + ci as u64)?;
            for &m in &[1usize, 4, 8, 16, 48, 300] {
                let hi = m <= 256;
                let mut z = vec![0.0f32; m * HY4_D];
                for v in &mut z {
                    *v = next_f32(1.2);
                }
                let z_f16: Vec<u16> = z.iter().map(|&v| fp32_to_fp16_bits(v)).collect();
                let mut eids = vec![-1i32; m * HY4_TOPK];
                let mut ew = vec![0.0f32; m * HY4_TOPK];
                for t in 0..m {
                    for s in 0..HY4_TOPK {
                        let e = if m == 16 || m == 48 {
                            ((t + s * 2 + ci) % pop) as i32
                        } else {
                            ((t * 5 + s * 3 + ci) % (pop + 4)) as i32
                        };
                        eids[t * HY4_TOPK + s] = if (e as usize) < pop { e } else { -1 };
                        ew[t * HY4_TOPK + s] = 0.05 + (s as f32) * 0.02;
                    }
                }
                let mut out_fast = vec![0.0f32; m * HY4_D];
                let mut out_fast2 = vec![0.0f32; m * HY4_D];
                let mut out_ref = vec![0.0f32; m * HY4_D];

                fast_pool.forward_layer_f32(&arena, 0, m, &z, &eids, &ew, &mut out_fast, hi, 2);
                fast_pool.forward_layer_f32(&arena, 0, m, &z, &eids, &ew, &mut out_fast2, hi, 2);
                ref_pool.forward_layer(&arena, 0, m, &z, &eids, &ew, &mut out_ref, hi, 2);

                let diff_ref = rel_l2(&out_fast, &out_ref);
                let tol_ref = if hi { 1e-6 } else { 5e-4 };
                if diff_ref > tol_ref {
                    return Err(format!(
                        "FastMoePool vs MoePool mismatch {gu:?}/{dn:?} m={m} hi={hi}: rel_l2={diff_ref:.3e} > {tol_ref:.3e}"
                    ));
                }
                if m <= 256 && out_fast != out_fast2 {
                    return Err(format!(
                        "FastMoePool decode not bit-deterministic for {gu:?}/{dn:?} m={m}"
                    ));
                }
                if m <= 256 && has_fast_avx512() && out_fast != out_ref {
                    return Err(format!(
                        "FastMoePool decode not bit-identical to MoePool for {gu:?}/{dn:?} m={m} rel_l2={diff_ref:.3e}"
                    ));
                }

                if m == 1 {
                    let mut oracle_sum = vec![0.0f32; HY4_D];
                    for s in 0..HY4_TOPK {
                        let e = eids[s];
                        if e >= 0 {
                            let (meta, body) = arena.expert(0, e as usize).unwrap();
                            let y = expert_forward_f64_oracle(body, meta, &z);
                            for d in 0..HY4_D {
                                oracle_sum[d] += ew[s] * y[d];
                            }
                        }
                    }
                    let diff_oracle = rel_l2(&out_fast, &oracle_sum);
                    if diff_oracle > 1e-3 {
                        return Err(format!(
                            "FastMoePool vs f64 oracle mismatch {gu:?}/{dn:?} m=1: rel_l2={diff_oracle:.3e}"
                        ));
                    }
                }

                if m > 256 {
                    let mut out_f16 = vec![0.0f32; m * HY4_D];
                    fast_pool.forward_layer_f16(
                        &arena,
                        0,
                        m,
                        &z_f16,
                        &eids,
                        &ew,
                        &mut out_f16,
                        false,
                        2,
                    );
                    let diff_f16 = rel_l2(&out_f16, &out_ref);
                    if diff_f16 > 1.5e-2 {
                        return Err(format!(
                            "FastMoePool f16 vs MoePool mismatch {gu:?}/{dn:?} m={m}: rel_l2={diff_f16:.3e}"
                        ));
                    }
                } else if m == 16 || m == 48 {
                    let z_f16_dec: Vec<f32> = z_f16.iter().map(|&h| fp16_to_fp32(h)).collect();
                    let mut eids_masked = eids.clone();
                    for t in 0..m {
                        if t % 5 == 0 {
                            for s in 0..HY4_TOPK {
                                eids_masked[t * HY4_TOPK + s] = -1;
                            }
                        } else {
                            for s in 0..HY4_TOPK {
                                if (t + s) % 3 == 0 {
                                    eids_masked[t * HY4_TOPK + s] = -1;
                                }
                            }
                        }
                    }
                    for &hi_m in &[false, true] {
                        let mut of = vec![99.0f32; m * HY4_D];
                        let mut or = vec![-99.0f32; m * HY4_D];
                        fast_pool.forward_layer_f16(
                            &arena,
                            0,
                            m,
                            &z_f16,
                            &eids_masked,
                            &ew,
                            &mut of,
                            hi_m,
                            2,
                        );
                        ref_pool.forward_layer(
                            &arena,
                            0,
                            m,
                            &z_f16_dec,
                            &eids_masked,
                            &ew,
                            &mut or,
                            hi_m,
                            2,
                        );
                        if has_fast_avx512() && of != or {
                            return Err(format!(
                                "FastMoePool masked f16 mismatch {gu:?}/{dn:?} m={m} hi={hi_m}"
                            ));
                        }
                    }
                }
            }
            println!("  PASS {gu:?}/{dn:?} (m=1,4,8,16,48,300 bit-exact decode + masked/hi=false/f16 + oracle)");
        }
    }

    for &code in &[SkCode::S2K, SkCode::S5K] {
        let bench_arena =
            Hy4ExpertArena::from_synthetic_limit(1, 32, code, code, 0xBEEF)?;
        let cases = [
            (1usize, 120usize, true),
            (4, 60, true),
            (8, 35, true),
            (16, 20, true),
            (48, 12, true),
            (300, 6, false),
        ];
        let mut inputs = Vec::with_capacity(cases.len());
        for &(m, iters, hi) in &cases {
            let mut z = vec![0.0f32; m * HY4_D];
            for v in &mut z {
                *v = next_f32(1.0);
            }
            let z_f16: Vec<u16> = z.iter().map(|&v| fp32_to_fp16_bits(v)).collect();
            let mut eids = vec![-1i32; m * HY4_TOPK];
            let mut ew = vec![0.1f32; m * HY4_TOPK];
            for t in 0..m {
                for s in 0..HY4_TOPK {
                    eids[t * HY4_TOPK + s] = ((t * 7 + s) % 32) as i32;
                    ew[t * HY4_TOPK + s] = 0.25;
                }
            }
            inputs.push((m, iters, hi, z, z_f16, eids, ew));
        }

        let mut ref_times = Vec::with_capacity(cases.len());
        {
            let ref_pool = MoePool::new(threads);
            for (m, iters, _hi, z, _z_f16, eids, ew) in &inputs {
                let mut out = vec![0.0f32; m * HY4_D];
                ref_pool.forward_layer(&bench_arena, 0, *m, z, eids, ew, &mut out, true, 2);
                let t_ref = Instant::now();
                for _ in 0..*iters {
                    ref_pool.forward_layer(&bench_arena, 0, *m, z, eids, ew, &mut out, true, 2);
                }
                ref_times.push(t_ref.elapsed().as_secs_f64() * 1000.0 / (*iters as f64));
            }
        }

        let mut fast_times = Vec::with_capacity(cases.len());
        {
            let fast_pool = FastMoePool::new(threads);
            for (m, iters, hi, z, z_f16, eids, ew) in &inputs {
                let mut out = vec![0.0f32; m * HY4_D];
                if *m > 256 {
                    fast_pool.forward_layer_f16(&bench_arena, 0, *m, z_f16, eids, ew, &mut out, *hi, 2);
                } else {
                    fast_pool.forward_layer_f32(&bench_arena, 0, *m, z, eids, ew, &mut out, *hi, 2);
                }
                let t_fast = Instant::now();
                for _ in 0..*iters {
                    if *m > 256 {
                        fast_pool.forward_layer_f16(&bench_arena, 0, *m, z_f16, eids, ew, &mut out, *hi, 2);
                    } else {
                        fast_pool.forward_layer_f32(&bench_arena, 0, *m, z, eids, ew, &mut out, *hi, 2);
                    }
                }
                fast_times.push(t_fast.elapsed().as_secs_f64() * 1000.0 / (*iters as f64));
            }
        }

        for (idx, (m, _iters, hi, _, _, _, _)) in inputs.iter().enumerate() {
            let ref_ms = ref_times[idx];
            let fast_ms = fast_times[idx];
            println!(
                "  BENCH {code:?} m={m:>3} (ref hi=true vs fast hi={hi}): ref={ref_ms:.3}ms fast={fast_ms:.3}ms speedup={:.2}x",
                ref_ms / fast_ms.max(1e-6)
            );
        }
    }
    println!("FAST_MOE_SELF_TEST_OK");
    Ok(())
}
