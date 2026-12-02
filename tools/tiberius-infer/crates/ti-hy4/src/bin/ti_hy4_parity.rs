use std::ffi::c_void;
use std::path::PathBuf;
use std::time::Instant;

use ti_cpu::{
    dot_sk_f64_oracle, expert_forward_f64_oracle, fp16_to_fp32, fp32_to_fp16_bits,
    Hy4ExpertArena, MoePool, SkCode, HY4_D, HY4_E, HY4_TOPK,
};
use ti_cuda::CudaContext;
use ti_hy4::attn::AttnPrecision;
use ti_hy4::dfly2::{DraftMode, DFLY_DEFAULT_MAX_K, DFLY_KMAX};
use ti_hy4::fast_moe::{has_fast_avx512, FastMoePool};
use ti_hy4::gpu_runtime::{
    load_or_compile_ptx, GpuMoeTask, GpuRuntimeOptions, DEFAULT_PREFILL_CHUNK, HC_PRE_SPLITS,
};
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
    let mut self_test_gpu_kernels = false;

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
            "--self-test-gpu-kernels" => self_test_gpu_kernels = true,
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
    if self_test_gpu_kernels {
        return run_gpu_kernels_self_test();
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

fn run_gpu_kernels_self_test() -> Result<(), String> {
    let ctx = CudaContext::new(0)?;
    let info = ctx.device_info(0)?;
    let stream = ctx.new_stream()?;
    let ptx_sk = load_or_compile_ptx("sm75_sk_gemv")?;
    let ptx_ops = load_or_compile_ptx("sm75_hy4_ops")?;
    let ptx_mhc = load_or_compile_ptx("sm75_mhc_attn")?;
    let mod_sk = ctx.load_ptx(&ptx_sk)?;
    let mod_ops = ctx.load_ptx(&ptx_ops)?;
    let mod_mhc = ctx.load_ptx(&ptx_mhc)?;
    println!(
        "GPU kernels self-test on {} (sm_{}{}, {} SMs)",
        info.name, info.cc_major, info.cc_minor, info.sms
    );

    struct LocalRng(u64);
    impl LocalRng {
        fn next_u64(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn next_f32(&mut self, scale: f32) -> f32 {
            let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        }
    }
    let mut rng = LocalRng(0x1234_5678_9ABC_DEF0);
    let rel_l2 = |a: &[f32], b: &[f32]| -> f64 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = (x as f64) - (y as f64);
            num += d * d;
            den += (y as f64) * (y as f64);
        }
        (num / den.max(1e-30)).sqrt()
    };

    let k_quant = mod_sk.function("k_quantize_q8_1_g64_p")?;
    let sk_cases: [(SkCode, &str, &str, &str, &str, &str, &str); 5] = [
        (
            SkCode::S3K,
            "k_gemv_s3k_p_dp4a",
            "k_gemv_s3k_p_4w_dp4a",
            "k_gemv_s3k_p_r2_dp4a",
            "k_gemv_s3k_p_r4_dp4a",
            "k_gemv_s3k_p_4w_r2_dp4a",
            "k_gemv_s3k_p_4w_r4_dp4a",
        ),
        (
            SkCode::S4K,
            "k_gemv_s4k_p_dp4a",
            "k_gemv_s4k_p_4w_dp4a",
            "k_gemv_s4k_p_r2_dp4a",
            "k_gemv_s4k_p_r4_dp4a",
            "k_gemv_s4k_p_4w_r2_dp4a",
            "k_gemv_s4k_p_4w_r4_dp4a",
        ),
        (
            SkCode::S5K,
            "k_gemv_s5k_p_dp4a",
            "k_gemv_s5k_p_4w_dp4a",
            "k_gemv_s5k_p_r2_dp4a",
            "k_gemv_s5k_p_r4_dp4a",
            "k_gemv_s5k_p_4w_r2_dp4a",
            "k_gemv_s5k_p_4w_r4_dp4a",
        ),
        (
            SkCode::S6K,
            "k_gemv_s6k_p_dp4a",
            "k_gemv_s6k_p_4w_dp4a",
            "k_gemv_s6k_p_r2_dp4a",
            "k_gemv_s6k_p_r4_dp4a",
            "k_gemv_s6k_p_4w_r2_dp4a",
            "k_gemv_s6k_p_4w_r4_dp4a",
        ),
        (
            SkCode::S8K,
            "k_gemv_s8k_p_dp4a",
            "k_gemv_s8k_p_4w_dp4a",
            "k_gemv_s8k_p_r2_dp4a",
            "k_gemv_s8k_p_r4_dp4a",
            "k_gemv_s8k_p_4w_r2_dp4a",
            "k_gemv_s8k_p_4w_r4_dp4a",
        ),
    ];
    let n_gemv = 256usize;
    let k_gemv = 2048usize;
    let m_max = 8usize;
    let mut x_host = vec![0.0f32; m_max * k_gemv];
    for v in &mut x_host {
        *v = rng.next_f32(1.5);
    }
    let d_q12 = ctx.alloc_bytes(m_max * k_gemv * 2)?;
    let d_ds4 = ctx.alloc_bytes(m_max * (k_gemv / 64) * 16)?;
    let d_y1 = ctx.alloc_bytes(m_max * n_gemv * 4)?;
    let d_y4 = ctx.alloc_bytes(m_max * n_gemv * 4)?;
    let d_yr2 = ctx.alloc_bytes(m_max * n_gemv * 4)?;
    let d_yr4 = ctx.alloc_bytes(m_max * n_gemv * 4)?;
    let d_y4r2 = ctx.alloc_bytes(m_max * n_gemv * 4)?;
    let d_y4r4 = ctx.alloc_bytes(m_max * n_gemv * 4)?;

    for &(k_test, n_test, label) in &[(k_gemv, n_gemv, "even_nsb"), (1792usize, 64usize, "odd_nsb")] {
        let n_sb = k_test / 256;
        let mut x_cur = vec![0.0f32; m_max * k_test];
        for m in 0..m_max {
            x_cur[m * k_test..(m + 1) * k_test]
                .copy_from_slice(&x_host[m * k_gemv..m * k_gemv + k_test]);
        }
        let d_xc = ctx.alloc_bytes(x_cur.len() * 4)?;
        d_xc.upload_async(&x_cur, &stream)?;
        for &(code, fn_1w, fn_4w, fn_r2, fn_r4, fn_4w_r2, fn_4w_r4) in &sk_cases {
            let sb_bytes = code.superblock_bytes();
            let row_bytes = n_sb * sb_bytes;
            let mut w_host = vec![0u8; n_test * row_bytes];
            for r in 0..n_test {
                for s in 0..n_sb {
                    let off = r * row_bytes + s * sb_bytes;
                    let dh = fp32_to_fp16_bits(0.10 + (rng.next_u64() % 100) as f32 * 0.005);
                    w_host[off..off + 2].copy_from_slice(&dh.to_le_bytes());
                    for g in 0..4 {
                        w_host[off + 2 + g] = 64 + (rng.next_u64() % 180) as u8;
                    }
                    for b in 6..sb_bytes {
                        w_host[off + b] = (rng.next_u64() & 0xFF) as u8;
                    }
                }
            }
            let d_w = ctx.alloc_bytes(w_host.len())?;
            d_w.upload_async(&w_host, &stream)?;
            let f1 = mod_sk.function(fn_1w)?;
            let f4 = mod_sk.function(fn_4w)?;
            let fr2 = mod_sk.function(fn_r2)?;
            let fr4 = mod_sk.function(fn_r4)?;
            let f4r2 = mod_sk.function(fn_4w_r2)?;
            let f4r4 = mod_sk.function(fn_4w_r4)?;

            let mut oracle = vec![0.0f32; m_max * n_test];
            for m in 0..m_max {
                let xm = &x_cur[m * k_test..(m + 1) * k_test];
                for r in 0..n_test {
                    let wr = &w_host[r * row_bytes..(r + 1) * row_bytes];
                    oracle[m * n_test + r] = dot_sk_f64_oracle(wr, code, xm) as f32;
                }
            }

            let hi_list: &[i32] = if k_test == k_gemv { &[0, 1] } else { &[1] };
            let mc_list: &[usize] = if k_test == k_gemv {
                &[1, 2, 3, 4, 5, 8]
            } else {
                &[1, 4, 8]
            };
            for &hi in hi_list {
                for &mc in mc_list {
                    let mut px = d_xc.as_device_ptr();
                    let mut pq12 = d_q12.as_device_ptr();
                    let mut pds4 = d_ds4.as_device_ptr();
                    let (mut k_i, mut m_i, mut hi_i) = (k_test as i32, mc as i32, hi);
                    // SAFETY: d_xc, d_q12, and d_ds4 hold mc rows of k_test elements.
                    unsafe {
                        let mut qa: [*mut c_void; 6] = [
                            &mut px as *mut _ as *mut c_void,
                            &mut pq12 as *mut _ as *mut c_void,
                            &mut pds4 as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut hi_i as *mut _ as *mut c_void,
                        ];
                        k_quant.launch(
                            ((((k_test / 64) + 3) / 4) as u32, mc as u32, 1),
                            (128, 1, 1),
                            0,
                            &stream,
                            &mut qa,
                        )?;
                    }
                    let mut pw = d_w.as_device_ptr();
                    let mut py1 = d_y1.as_device_ptr();
                    let mut py4 = d_y4.as_device_ptr();
                    let mut pyr2 = d_yr2.as_device_ptr();
                    let mut pyr4 = d_yr4.as_device_ptr();
                    let mut py4r2 = d_y4r2.as_device_ptr();
                    let mut py4r4 = d_y4r4.as_device_ptr();
                    let mut n_i = n_test as i32;
                    // SAFETY: d_w, d_q12, d_ds4, and d_y* cover mc x n_test GEMV outputs.
                    unsafe {
                        let mut a1: [*mut c_void; 8] = [
                            &mut pw as *mut _ as *mut c_void,
                            &mut pq12 as *mut _ as *mut c_void,
                            &mut pds4 as *mut _ as *mut c_void,
                            &mut py1 as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut hi_i as *mut _ as *mut c_void,
                        ];
                        f1.launch((((n_test + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, &stream, &mut a1)?;
                        let mut a4: [*mut c_void; 8] = [
                            &mut pw as *mut _ as *mut c_void,
                            &mut pq12 as *mut _ as *mut c_void,
                            &mut pds4 as *mut _ as *mut c_void,
                            &mut py4 as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut hi_i as *mut _ as *mut c_void,
                        ];
                        f4.launch((n_test as u32, 1, 1), (128, 1, 1), 0, &stream, &mut a4)?;
                        let mut ar2: [*mut c_void; 8] = [
                            &mut pw as *mut _ as *mut c_void,
                            &mut pq12 as *mut _ as *mut c_void,
                            &mut pds4 as *mut _ as *mut c_void,
                            &mut pyr2 as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut hi_i as *mut _ as *mut c_void,
                        ];
                        fr2.launch(((n_test / 8) as u32, 1, 1), (128, 1, 1), 0, &stream, &mut ar2)?;
                        let mut ar4: [*mut c_void; 8] = [
                            &mut pw as *mut _ as *mut c_void,
                            &mut pq12 as *mut _ as *mut c_void,
                            &mut pds4 as *mut _ as *mut c_void,
                            &mut pyr4 as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut hi_i as *mut _ as *mut c_void,
                        ];
                        fr4.launch(((n_test / 16) as u32, 1, 1), (128, 1, 1), 0, &stream, &mut ar4)?;
                        let mut a4r2: [*mut c_void; 8] = [
                            &mut pw as *mut _ as *mut c_void,
                            &mut pq12 as *mut _ as *mut c_void,
                            &mut pds4 as *mut _ as *mut c_void,
                            &mut py4r2 as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut hi_i as *mut _ as *mut c_void,
                        ];
                        f4r2.launch(((n_test / 2) as u32, 1, 1), (128, 1, 1), 0, &stream, &mut a4r2)?;
                        let mut a4r4: [*mut c_void; 8] = [
                            &mut pw as *mut _ as *mut c_void,
                            &mut pq12 as *mut _ as *mut c_void,
                            &mut pds4 as *mut _ as *mut c_void,
                            &mut py4r4 as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut hi_i as *mut _ as *mut c_void,
                        ];
                        f4r4.launch(((n_test / 4) as u32, 1, 1), (128, 1, 1), 0, &stream, &mut a4r4)?;
                    }
                    let mut y1 = vec![0.0f32; mc * n_test];
                    let mut y4 = vec![0.0f32; mc * n_test];
                    let mut yr2 = vec![0.0f32; mc * n_test];
                    let mut yr4 = vec![0.0f32; mc * n_test];
                    let mut y4r2 = vec![0.0f32; mc * n_test];
                    let mut y4r4 = vec![0.0f32; mc * n_test];
                    d_y1.download_async(&mut y1, &stream)?;
                    d_y4.download_async(&mut y4, &stream)?;
                    d_yr2.download_async(&mut yr2, &stream)?;
                    d_yr4.download_async(&mut yr4, &stream)?;
                    d_y4r2.download_async(&mut y4r2, &stream)?;
                    d_y4r4.download_async(&mut y4r4, &stream)?;
                    stream.synchronize()?;

                    let ref_sl = &oracle[..mc * n_test];
                    let e1 = rel_l2(&y1, ref_sl);
                    let e4 = rel_l2(&y4, ref_sl);
                    let e14 = rel_l2(&y1, &y4);
                    let er2 = rel_l2(&yr2, &y1);
                    let er4 = rel_l2(&yr4, &y1);
                    let e4r2 = rel_l2(&y4r2, &y4);
                    let e4r4 = rel_l2(&y4r4, &y4);
                    let tol = if hi == 1 { 2.0e-4 } else { 3.0e-2 };
                    if e1 > tol
                        || e4 > tol
                        || e14 > 1.0e-5
                        || er2 > 1.0e-6
                        || er4 > 1.0e-6
                        || e4r2 > 1.0e-6
                        || e4r4 > 1.0e-6
                    {
                        return Err(format!(
                            "packed GEMV {code:?} {label} hi={hi} M={mc} failed: e1={e1:.3e} e4={e4:.3e} e14={e14:.3e} er2={er2:.3e} er4={er4:.3e} e4r2={e4r2:.3e} e4r4={e4r4:.3e}"
                        ));
                    }
                }
            }
            println!(
                "  PASS packed GEMV {code:?} {label} (1w + 4w + r2 + r4 + 4w_r2 + 4w_r4)"
            );
        }
    }

    {
        let n_q = 128usize;
        let k_q = HY4_D;
        let mut w_q8 = vec![0u8; n_q * 4 + n_q * k_q];
        let mut scales = vec![0.0f32; n_q];
        for r in 0..n_q {
            scales[r] = 0.01 + (rng.next_u64() % 50) as f32 * 0.002;
            w_q8[r * 4..(r + 1) * 4].copy_from_slice(&scales[r].to_le_bytes());
        }
        for b in &mut w_q8[n_q * 4..] {
            *b = ((rng.next_u64() % 251) as i32 - 125) as i8 as u8;
        }
        let d_wq = ctx.alloc_bytes(w_q8.len())?;
        d_wq.upload_async(&w_q8, &stream)?;
        let f_q8 = mod_sk.function("k_gemv_q8row_p_dp4a")?;
        let x_q: Vec<f32> = x_host[..m_max * k_q].to_vec();
        let d_xq = ctx.alloc_bytes(x_q.len() * 4)?;
        d_xq.upload_async(&x_q, &stream)?;
        let mut oracle_q = vec![0.0f32; m_max * n_q];
        for m in 0..m_max {
            for r in 0..n_q {
                let mut acc = 0.0f64;
                for c in 0..k_q {
                    let wi = w_q8[n_q * 4 + r * k_q + c] as i8 as f64;
                    acc += wi * (x_q[m * k_q + c] as f64);
                }
                oracle_q[m * n_q + r] = (acc * scales[r] as f64) as f32;
            }
        }
        for &mc in &[1usize, 4, 8] {
            let mut px = d_xq.as_device_ptr();
            let mut pq12 = d_q12.as_device_ptr();
            let mut pds4 = d_ds4.as_device_ptr();
            let (mut k_i, mut m_i, mut hi_i) = (k_q as i32, mc as i32, 1i32);
            // SAFETY: d_xq, d_q12, and d_ds4 cover mc rows of k_q elements.
            unsafe {
                let mut qa: [*mut c_void; 6] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pq12 as *mut _ as *mut c_void,
                    &mut pds4 as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut hi_i as *mut _ as *mut c_void,
                ];
                k_quant.launch(
                    ((((k_q / 64) + 3) / 4) as u32, mc as u32, 1),
                    (128, 1, 1),
                    0,
                    &stream,
                    &mut qa,
                )?;
            }
            let mut pw = d_wq.as_device_ptr();
            let mut py = d_y1.as_device_ptr();
            let mut n_i = n_q as i32;
            // SAFETY: d_wq, d_q12, d_ds4, and d_y1 cover mc x n_q output.
            unsafe {
                let mut a: [*mut c_void; 8] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut pq12 as *mut _ as *mut c_void,
                    &mut pds4 as *mut _ as *mut c_void,
                    &mut py as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut hi_i as *mut _ as *mut c_void,
                ];
                f_q8.launch((((n_q + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, &stream, &mut a)?;
            }
            let mut y = vec![0.0f32; mc * n_q];
            d_y1.download_async(&mut y, &stream)?;
            stream.synchronize()?;
            let err = rel_l2(&y, &oracle_q[..mc * n_q]);
            if err > 2.0e-4 {
                return Err(format!("k_gemv_q8row_p_dp4a M={mc} failed: rel_l2={err:.3e}"));
            }
        }
        println!("  PASS k_gemv_q8row_p_dp4a (hi=1, M=1,4,8)");
    }

    {
        let n_f = 128usize;
        let k_f = HY4_D;
        let mut w_f = vec![0.0f32; n_f * k_f];
        for v in &mut w_f {
            *v = rng.next_f32(0.5);
        }
        let x_f: Vec<f32> = x_host[..m_max * k_f].to_vec();
        let d_wf = ctx.alloc_bytes(w_f.len() * 4)?;
        let d_xf = ctx.alloc_bytes(x_f.len() * 4)?;
        d_wf.upload_async(&w_f, &stream)?;
        d_xf.upload_async(&x_f, &stream)?;
        let f_1 = mod_sk.function("k_gemv_f32_row")?;
        let f_4 = mod_sk.function("k_gemv_f32_row_4w")?;
        let f_4r2 = mod_sk.function("k_gemv_f32_row_4w_r2")?;
        let mut oracle_f = vec![0.0f32; m_max * n_f];
        for m in 0..m_max {
            for r in 0..n_f {
                let mut acc = 0.0f64;
                for c in 0..k_f {
                    acc += (w_f[r * k_f + c] as f64) * (x_f[m * k_f + c] as f64);
                }
                oracle_f[m * n_f + r] = acc as f32;
            }
        }
        for &mc in &[1usize, 2, 3, 4, 5, 8] {
            let mut pw = d_wf.as_device_ptr();
            let mut px = d_xf.as_device_ptr();
            let mut py1 = d_y1.as_device_ptr();
            let mut py4 = d_y4.as_device_ptr();
            let mut py4r2 = d_y4r2.as_device_ptr();
            let (mut n_i, mut k_i, mut m_i) = (n_f as i32, k_f as i32, mc as i32);
            // SAFETY: d_wf, d_xf, d_y1, d_y4, and d_y4r2 cover mc x n_f F32 GEMV output.
            unsafe {
                let mut a1: [*mut c_void; 6] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut px as *mut _ as *mut c_void,
                    &mut py1 as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                ];
                f_1.launch((((n_f + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, &stream, &mut a1)?;
                let mut a4: [*mut c_void; 6] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut px as *mut _ as *mut c_void,
                    &mut py4 as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                ];
                f_4.launch((n_f as u32, 1, 1), (128, 1, 1), 0, &stream, &mut a4)?;
                let mut a4r2: [*mut c_void; 6] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut px as *mut _ as *mut c_void,
                    &mut py4r2 as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                ];
                f_4r2.launch(((n_f / 2) as u32, 1, 1), (128, 1, 1), 0, &stream, &mut a4r2)?;
            }
            let mut y1 = vec![0.0f32; mc * n_f];
            let mut y4 = vec![0.0f32; mc * n_f];
            let mut y4r2 = vec![0.0f32; mc * n_f];
            d_y1.download_async(&mut y1, &stream)?;
            d_y4.download_async(&mut y4, &stream)?;
            d_y4r2.download_async(&mut y4r2, &stream)?;
            stream.synchronize()?;
            let e1 = rel_l2(&y1, &oracle_f[..mc * n_f]);
            let e4 = rel_l2(&y4, &oracle_f[..mc * n_f]);
            let e14 = rel_l2(&y1, &y4);
            let e4r2 = rel_l2(&y4r2, &y4);
            if e1 > 1.0e-5 || e4 > 1.0e-5 || e14 > 1.0e-5 || e4r2 > 1.0e-6 {
                return Err(format!(
                    "F32 4w GEMV M={mc} failed: e1={e1:.3e} e4={e4:.3e} e14={e14:.3e} e4r2={e4r2:.3e}"
                ));
            }
        }
        println!("  PASS k_gemv_f32_row + k_gemv_f32_row_4w + k_gemv_f32_row_4w_r2 (M=1,2,3,4,5,8)");
    }

    {
        let code_pairs: [(SkCode, SkCode, i32, i32, usize); 6] = [
            (SkCode::S4K, SkCode::S5K, 4, 5, 8),
            (SkCode::S5K, SkCode::S6K, 5, 6, 5),
            (SkCode::S3K, SkCode::S4K, 3, 4, 4),
            (SkCode::S6K, SkCode::S8K, 6, 8, 3),
            (SkCode::S8K, SkCode::S8K, 8, 8, 2),
            (SkCode::S4K, SkCode::S4K, 4, 4, 1),
        ];
        let mut z_in = vec![0.0f32; 8 * HY4_D];
        for v in &mut z_in {
            *v = rng.next_f32(1.0);
        }
        let mut exp_buf = Vec::<u8>::new();
        let mut tasks = Vec::<GpuMoeTask>::new();
        let mut pt_host = Vec::<i32>::new();
        let mut expected = Vec::<f32>::new();
        let mut p_off = 0usize;
        for (ti, &(gc, dc, gid, did, mg)) in code_pairs.iter().enumerate() {
            let arena = Hy4ExpertArena::from_synthetic_limit(1, 1, gc, dc, 0xCAFE + ti as u64)?;
            let (meta, body) = arena.expert(0, 0).unwrap();
            let dev_off = (exp_buf.len() + 255) & !255;
            exp_buf.resize(dev_off, 0);
            exp_buf.extend_from_slice(body);
            let mut tok_lo = 0u32;
            let mut tok_hi = 0u32;
            for j in 0..mg {
                let tok = ((ti * 3 + j * 5) % 8) as u32;
                if j < 4 {
                    tok_lo |= tok << (j * 8);
                } else {
                    tok_hi |= tok << ((j - 4) * 8);
                }
                pt_host.push(ti as i32);
                let xm = &z_in[(tok as usize) * HY4_D..(tok as usize + 1) * HY4_D];
                let y_ref = expert_forward_f64_oracle(body, meta, xm);
                expected.extend_from_slice(&y_ref);
            }
            tasks.push(GpuMoeTask {
                w_gu: (dev_off + 3072) as u64,
                w_dn: (dev_off + meta.dn_off) as u64,
                sq_fp16: dev_off as u64,
                gu_code: gid,
                dn_code: did,
                mg: mg as i32,
                p_off: p_off as i32,
                tok_lo,
                tok_hi,
            });
            p_off += mg;
        }
        let total_pairs = p_off;
        let d_exp = ctx.alloc_bytes(exp_buf.len())?;
        d_exp.upload_async(&exp_buf, &stream)?;
        let base = d_exp.as_device_ptr();
        for t in &mut tasks {
            t.w_gu += base;
            t.w_dn += base;
            t.sq_fp16 += base;
        }
        let d_tasks = ctx.alloc_bytes(tasks.len() * core::mem::size_of::<GpuMoeTask>())?;
        let d_pt = ctx.alloc_bytes(pt_host.len() * 4)?;
        let d_zin = ctx.alloc_bytes(z_in.len() * 4)?;
        let d_mq12 = ctx.alloc_bytes(total_pairs.max(8) * HY4_D * 2)?;
        let d_mds4 = ctx.alloc_bytes(total_pairs.max(8) * (HY4_D / 64) * 16)?;
        let d_ygu = ctx.alloc_bytes(total_pairs * 2 * HY4_D * 4)?;
        let d_yp = ctx.alloc_bytes(total_pairs * HY4_D * 4)?;
        d_tasks.upload_async(&tasks, &stream)?;
        d_pt.upload_async(&pt_host, &stream)?;
        d_zin.upload_async(&z_in, &stream)?;

        let f_gu = mod_sk.function("k_moe_batched_gu_p")?;
        let f_sw = mod_sk.function("k_moe_batched_swiglu_q8_p")?;
        let f_dn = mod_sk.function("k_moe_batched_dn_p")?;

        let mut pzin = d_zin.as_device_ptr();
        let mut pq12 = d_mq12.as_device_ptr();
        let mut pds4 = d_mds4.as_device_ptr();
        let mut ptasks = d_tasks.as_device_ptr();
        let mut ppt = d_pt.as_device_ptr();
        let mut pygu = d_ygu.as_device_ptr();
        let mut pyp = d_yp.as_device_ptr();
        let (mut d_i, mut m8_i, mut nt_i, mut tp_i, mut hi_i, mut lim) = (
            HY4_D as i32,
            8i32,
            tasks.len() as i32,
            total_pairs as i32,
            1i32,
            10.0f32,
        );
        // SAFETY: all MoE test device buffers cover 8 input rows, tasks.len() tasks, and total_pairs pairs.
        unsafe {
            let mut qa: [*mut c_void; 6] = [
                &mut pzin as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut m8_i as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            k_quant.launch(((((HY4_D / 64) + 3) / 4) as u32, 8, 1), (128, 1, 1), 0, &stream, &mut qa)?;
            let mut agu: [*mut c_void; 7] = [
                &mut ptasks as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut pygu as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut nt_i as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            f_gu.launch(
                (((2 * HY4_D + 3) / 4) as u32, tasks.len() as u32, 1),
                (128, 1, 1),
                0,
                &stream,
                &mut agu,
            )?;
            let mut asw: [*mut c_void; 9] = [
                &mut pygu as *mut _ as *mut c_void,
                &mut ppt as *mut _ as *mut c_void,
                &mut ptasks as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut tp_i as *mut _ as *mut c_void,
                &mut lim as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            f_sw.launch(
                ((((HY4_D / 64) + 3) / 4) as u32, total_pairs as u32, 1),
                (128, 1, 1),
                0,
                &stream,
                &mut asw,
            )?;
            let mut adn: [*mut c_void; 7] = [
                &mut ptasks as *mut _ as *mut c_void,
                &mut pq12 as *mut _ as *mut c_void,
                &mut pds4 as *mut _ as *mut c_void,
                &mut pyp as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut nt_i as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            f_dn.launch(
                (((HY4_D + 3) / 4) as u32, tasks.len() as u32, 1),
                (128, 1, 1),
                0,
                &stream,
                &mut adn,
            )?;
        }
        let mut got = vec![0.0f32; total_pairs * HY4_D];
        d_yp.download_async(&mut got, &stream)?;
        stream.synchronize()?;
        let mut max_err = 0.0f64;
        for p in 0..total_pairs {
            let e = rel_l2(
                &got[p * HY4_D..(p + 1) * HY4_D],
                &expected[p * HY4_D..(p + 1) * HY4_D],
            );
            if e > max_err {
                max_err = e;
            }
            if e > 6.0e-4 {
                return Err(format!("packed GPU MoE pair {p} failed vs f64 oracle: rel_l2={e:.3e}"));
            }
        }
        println!("  PASS packed GPU MoE pipeline (S3K..S8K, mg=1,2,3,4,5,8, max_rel_l2={max_err:.3e})");
    }

    {
        let n_el = 4096usize;
        let mut src = vec![0.0f32; n_el];
        for v in &mut src {
            *v = rng.next_f32(50.0);
        }
        src[0] = 0.0;
        src[1] = -0.0;
        src[2] = 65504.0;
        src[3] = -1e-4;
        let d_src = ctx.alloc_bytes(n_el * 4)?;
        let d_dst = ctx.alloc_bytes(n_el * 2)?;
        d_src.upload_async(&src, &stream)?;
        let f_v4 = mod_ops.function("k_f32_to_f16_v4")?;
        let mut ps = d_src.as_device_ptr();
        let mut pd = d_dst.as_device_ptr();
        let mut n4 = (n_el / 4) as i32;
        // SAFETY: d_src and d_dst are 256-byte aligned and hold n_el elements.
        unsafe {
            let mut a: [*mut c_void; 3] = [
                &mut ps as *mut _ as *mut c_void,
                &mut pd as *mut _ as *mut c_void,
                &mut n4 as *mut _ as *mut c_void,
            ];
            f_v4.launch((((n_el / 4 + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &stream, &mut a)?;
        }
        let mut dst = vec![0u16; n_el];
        d_dst.download_async(&mut dst, &stream)?;
        stream.synchronize()?;
        for i in 0..n_el {
            let ref_bits = fp32_to_fp16_bits(src[i]);
            if dst[i] != ref_bits {
                return Err(format!("k_f32_to_f16_v4 mismatch at {i}: got={:#x} ref={:#x}", dst[i], ref_bits));
            }
        }
        println!("  PASS k_f32_to_f16_v4 (4096 elements bit-exact)");
    }

    {
        let m_r = 4usize;
        let e_r = HY4_E;
        let k_r = HY4_TOPK;
        let scale = 2.5f32;
        let mut logits = vec![0.0f32; m_r * e_r];
        let mut bias = vec![0.0f32; e_r];
        for v in &mut logits {
            *v = rng.next_f32(3.0);
        }
        for v in &mut bias {
            *v = rng.next_f32(0.5);
        }
        for e in [10usize, 42, 128, 300] {
            logits[e] = 2.0;
            bias[e] = 0.25;
        }
        let d_lg = ctx.alloc_bytes(logits.len() * 4)?;
        let d_b = ctx.alloc_bytes(bias.len() * 4)?;
        let d_idx = ctx.alloc_bytes(m_r * k_r * 4)?;
        let d_w = ctx.alloc_bytes(m_r * k_r * 4)?;
        d_lg.upload_async(&logits, &stream)?;
        d_b.upload_async(&bias, &stream)?;
        let f_rt = mod_ops.function("k_router_topk16_f32")?;
        let (mut plg, mut pb, mut pidx, mut pw) = (
            d_lg.as_device_ptr(),
            d_b.as_device_ptr(),
            d_idx.as_device_ptr(),
            d_w.as_device_ptr(),
        );
        let (mut e_i, mut k_i, mut sc, mut m_i) = (e_r as i32, k_r as i32, scale, m_r as i32);
        // SAFETY: router buffers hold m_r x e_r logits and m_r x k_r outputs.
        unsafe {
            let mut a: [*mut c_void; 8] = [
                &mut plg as *mut _ as *mut c_void,
                &mut pb as *mut _ as *mut c_void,
                &mut pidx as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut e_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut sc as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
            ];
            f_rt.launch((m_r as u32, 1, 1), (256, 1, 1), 0, &stream, &mut a)?;
        }
        let mut idx_got = vec![0i32; m_r * k_r];
        let mut w_got = vec![0.0f32; m_r * k_r];
        d_idx.download_async(&mut idx_got, &stream)?;
        d_w.download_async(&mut w_got, &stream)?;
        stream.synchronize()?;
        for m in 0..m_r {
            let mut chosen = [false; HY4_E];
            let mut sum_s = 0.0f64;
            let mut ref_idx = [0i32; HY4_TOPK];
            let mut ref_sig = [0.0f64; HY4_TOPK];
            for s in 0..k_r {
                let mut best_v = f32::NEG_INFINITY;
                let mut best_i = 0usize;
                for e in 0..e_r {
                    if chosen[e] {
                        continue;
                    }
                    let sig = 1.0f32 / (1.0f32 + (-logits[m * e_r + e]).exp());
                    let sc_e = sig + bias[e];
                    if sc_e > best_v {
                        best_v = sc_e;
                        best_i = e;
                    }
                }
                chosen[best_i] = true;
                ref_idx[s] = best_i as i32;
                let sig = 1.0f64 / (1.0f64 + (-(logits[m * e_r + best_i] as f64)).exp());
                ref_sig[s] = sig;
                sum_s += sig;
            }
            for s in 0..k_r {
                let rw = ((ref_sig[s] / sum_s.max(1e-20)) * scale as f64) as f32;
                if idx_got[m * k_r + s] != ref_idx[s] || (w_got[m * k_r + s] - rw).abs() > 1e-5 {
                    return Err(format!(
                        "k_router_topk16_f32 mismatch m={m} s={s}: got=({}, {}) ref=({}, {})",
                        idx_got[m * k_r + s],
                        w_got[m * k_r + s],
                        ref_idx[s],
                        rw
                    ));
                }
            }
        }
        println!("  PASS k_router_topk16_f32 (M=4, E=512, K=16 incl. exact tie-break)");
    }

    {
        let m_e = 2usize;
        let hid = 3072usize;
        let mut x_e = vec![0.0f32; m_e * 4 * hid];
        let mut kv_e = vec![0.0f32; 5 * m_e * hid];
        let mut kvb_e = vec![0.0f32; 5 * hid];
        let mut eg_e = vec![0.0f32; 4 * hid];
        let mut pg_e = vec![0.0f32; hid];
        let mut hcs_e = vec![0.0f32; 4 * hid];
        for v in &mut x_e { *v = rng.next_f32(1.0); }
        for v in &mut kv_e { *v = rng.next_f32(0.8); }
        for v in &mut kvb_e { *v = rng.next_f32(0.2); }
        for v in &mut eg_e { *v = rng.next_f32(0.5); }
        for v in &mut pg_e { *v = rng.next_f32(1.0); }
        for v in &mut hcs_e { *v = rng.next_f32(0.3); }
        let mut valid = vec![0u8; m_e * 16];
        valid[16 + 3] = 1;
        let x_orig = x_e.clone();

        let d_xe = ctx.alloc_bytes(x_e.len() * 4)?;
        let d_kve = ctx.alloc_bytes(kv_e.len() * 4)?;
        let d_kvbe = ctx.alloc_bytes(kvb_e.len() * 4)?;
        let d_ege = ctx.alloc_bytes(eg_e.len() * 4)?;
        let d_pge = ctx.alloc_bytes(pg_e.len() * 4)?;
        let d_hcse = ctx.alloc_bytes(hcs_e.len() * 4)?;
        let d_val = ctx.alloc_bytes(valid.len())?;
        d_xe.upload_async(&x_e, &stream)?;
        d_kve.upload_async(&kv_e, &stream)?;
        d_kvbe.upload_async(&kvb_e, &stream)?;
        d_ege.upload_async(&eg_e, &stream)?;
        d_pge.upload_async(&pg_e, &stream)?;
        d_hcse.upload_async(&hcs_e, &stream)?;
        d_val.upload_async(&valid, &stream)?;

        let f_eng = mod_ops.function("k_engram_apply_f32")?;
        let (mut px, mut pkv, mut pkvb, mut peg, mut ppg, mut phc, mut pval) = (
            d_xe.as_device_ptr(),
            d_kve.as_device_ptr(),
            d_kvbe.as_device_ptr(),
            d_ege.as_device_ptr(),
            d_pge.as_device_ptr(),
            d_hcse.as_device_ptr(),
            d_val.as_device_ptr(),
        );
        let (mut m_i, mut hid_i) = (m_e as i32, hid as i32);
        // SAFETY: engram test device buffers match M=2, HID=3072 layout.
        unsafe {
            let mut a: [*mut c_void; 9] = [
                &mut px as *mut _ as *mut c_void,
                &mut pkv as *mut _ as *mut c_void,
                &mut pkvb as *mut _ as *mut c_void,
                &mut peg as *mut _ as *mut c_void,
                &mut ppg as *mut _ as *mut c_void,
                &mut phc as *mut _ as *mut c_void,
                &mut pval as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut hid_i as *mut _ as *mut c_void,
            ];
            f_eng.launch((m_e as u32, 4, 1), (256, 1, 1), 0, &stream, &mut a)?;
        }
        d_xe.download_async(&mut x_e, &stream)?;
        stream.synchronize()?;

        if x_e[..4 * hid] != x_orig[..4 * hid] {
            return Err("k_engram_apply_f32 modified invalid row m=0".to_string());
        }
        let mut x_ref = x_orig.clone();
        let eps = 1.1920929e-7f64;
        for j in 0..4 {
            let mut sx = 0.0f64;
            let mut sk = 0.0f64;
            let mut sv = 0.0f64;
            let mut rdot = 0.0f64;
            for d in 0..hid {
                let a = x_orig[(4 + j) * hid + d] as f64;
                let k = kv_e[(j * m_e + 1) * hid + d] as f64 + kvb_e[j * hid + d] as f64;
                let v = kv_e[(4 * m_e + 1) * hid + d] as f64 + kvb_e[4 * hid + d] as f64;
                let eg = eg_e[j * hid + d] as f64;
                sx += a * a;
                sk += k * k;
                sv += v * v;
                rdot += a * k * eg;
            }
            let xi = 1.0 / (sx / hid as f64 + eps).sqrt();
            let ki = 1.0 / (sk / hid as f64 + eps).sqrt();
            let vi = 1.0 / (sv / hid as f64 + eps).sqrt();
            let dot = (rdot * xi * ki) / (hid as f64).sqrt();
            let mag = dot.abs().max(1e-6).sqrt();
            let sd = if dot < 0.0 { -mag } else { mag };
            let gate = 1.0 / (1.0 + (-sd).exp());
            for d in 0..hid {
                let v = kv_e[(4 * m_e + 1) * hid + d] as f64 + kvb_e[4 * hid + d] as f64;
                let add = (v * vi * pg_e[d] as f64) * (gate + hcs_e[j * hid + d] as f64);
                x_ref[(4 + j) * hid + d] = (x_orig[(4 + j) * hid + d] as f64 + add) as f32;
            }
        }
        let err = rel_l2(&x_e[4 * hid..], &x_ref[4 * hid..]);
        if err > 2.0e-5 {
            return Err(format!("k_engram_apply_f32 m=1 failed: rel_l2={err:.3e}"));
        }
        println!("  PASS k_engram_apply_f32 (m=0 early-exit bit-exact, m=1 HID=3072 rel_l2={err:.3e})");
    }

    {
        let hid = 3072usize;
        let k_hc = 4 * hid;
        let m_hc = 16usize;
        let mut x_hc = vec![0.0f32; m_hc * k_hc];
        let mut fn_hc = vec![0.0f32; 8 * k_hc];
        let sc_hc = [0.25f32, 0.35f32];
        let mut bs_hc = vec![0.0f32; 8];
        let mut nw_hc = vec![0.0f32; hid];
        for v in &mut x_hc { *v = rng.next_f32(1.2); }
        for v in &mut fn_hc { *v = rng.next_f32(0.4); }
        for v in &mut bs_hc { *v = rng.next_f32(0.5); }
        for v in &mut nw_hc { *v = 0.5 + rng.next_f32(0.4); }
        let d_xhc = ctx.alloc_bytes(x_hc.len() * 4)?;
        let d_fnhc = ctx.alloc_bytes(fn_hc.len() * 4)?;
        let d_schc = ctx.alloc_bytes(sc_hc.len() * 4)?;
        let d_bshc = ctx.alloc_bytes(bs_hc.len() * 4)?;
        let d_nwhc = ctx.alloc_bytes(nw_hc.len() * 4)?;
        let d_part = ctx.alloc_bytes(m_hc * HC_PRE_SPLITS * 9 * 4)?;
        let d_cur_ref = ctx.alloc_bytes(m_hc * hid * 4)?;
        let d_post_ref = ctx.alloc_bytes(m_hc * 4 * 4)?;
        let d_cur_sp = ctx.alloc_bytes(m_hc * hid * 4)?;
        let d_post_sp = ctx.alloc_bytes(m_hc * 4 * 4)?;
        d_xhc.upload_async(&x_hc, &stream)?;
        d_fnhc.upload_async(&fn_hc, &stream)?;
        d_schc.upload_async(&sc_hc, &stream)?;
        d_bshc.upload_async(&bs_hc, &stream)?;
        d_nwhc.upload_async(&nw_hc, &stream)?;
        let f_ref = mod_mhc.function("k_hc_pre_mix_norm_f32")?;
        let f_dot = mod_mhc.function("k_hc_pre_dot_split")?;
        let f_fin = mod_mhc.function("k_hc_pre_finish")?;
        for &nout in &[4usize, 8usize] {
            for &mc in &[1usize, 4, 8, 16] {
                let (mut px, mut pfn, mut psc, mut pbs, mut pnw) = (
                    d_xhc.as_device_ptr(),
                    d_fnhc.as_device_ptr(),
                    d_schc.as_device_ptr(),
                    d_bshc.as_device_ptr(),
                    d_nwhc.as_device_ptr(),
                );
                let (mut pcr, mut ppr, mut pcs, mut pps, mut ppart) = (
                    d_cur_ref.as_device_ptr(),
                    d_post_ref.as_device_ptr(),
                    d_cur_sp.as_device_ptr(),
                    d_post_sp.as_device_ptr(),
                    d_part.as_device_ptr(),
                );
                let (mut hid_i, mut nout_i, mut sp_i) =
                    (hid as i32, nout as i32, HC_PRE_SPLITS as i32);
                let (mut re, mut he, mut hm) = (1e-6f32, 1e-4f32, 2.0f32);
                // SAFETY: HC test buffers match HID=3072, nout=4|8, HC_PRE_SPLITS=12, mc<=16.
                unsafe {
                    let mut ar: [*mut c_void; 12] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pfn as *mut _ as *mut c_void,
                        &mut psc as *mut _ as *mut c_void,
                        &mut pbs as *mut _ as *mut c_void,
                        &mut pnw as *mut _ as *mut c_void,
                        &mut pcr as *mut _ as *mut c_void,
                        &mut ppr as *mut _ as *mut c_void,
                        &mut hid_i as *mut _ as *mut c_void,
                        &mut nout_i as *mut _ as *mut c_void,
                        &mut re as *mut _ as *mut c_void,
                        &mut he as *mut _ as *mut c_void,
                        &mut hm as *mut _ as *mut c_void,
                    ];
                    f_ref.launch((mc as u32, 1, 1), (256, 1, 1), 0, &stream, &mut ar)?;
                    let mut ad: [*mut c_void; 6] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pfn as *mut _ as *mut c_void,
                        &mut ppart as *mut _ as *mut c_void,
                        &mut hid_i as *mut _ as *mut c_void,
                        &mut nout_i as *mut _ as *mut c_void,
                        &mut sp_i as *mut _ as *mut c_void,
                    ];
                    f_dot.launch(
                        (HC_PRE_SPLITS as u32, mc as u32, 1),
                        (256, 1, 1),
                        0,
                        &stream,
                        &mut ad,
                    )?;
                    let mut af: [*mut c_void; 13] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut ppart as *mut _ as *mut c_void,
                        &mut psc as *mut _ as *mut c_void,
                        &mut pbs as *mut _ as *mut c_void,
                        &mut pnw as *mut _ as *mut c_void,
                        &mut pcs as *mut _ as *mut c_void,
                        &mut pps as *mut _ as *mut c_void,
                        &mut hid_i as *mut _ as *mut c_void,
                        &mut nout_i as *mut _ as *mut c_void,
                        &mut sp_i as *mut _ as *mut c_void,
                        &mut re as *mut _ as *mut c_void,
                        &mut he as *mut _ as *mut c_void,
                        &mut hm as *mut _ as *mut c_void,
                    ];
                    f_fin.launch((mc as u32, 1, 1), (256, 1, 1), 0, &stream, &mut af)?;
                }
                let mut cur_r = vec![0.0f32; mc * hid];
                let mut cur_s = vec![0.0f32; mc * hid];
                d_cur_ref.download_async(&mut cur_r, &stream)?;
                d_cur_sp.download_async(&mut cur_s, &stream)?;
                let mut post_r = vec![0.0f32; mc * 4];
                let mut post_s = vec![0.0f32; mc * 4];
                if nout == 8 {
                    d_post_ref.download_async(&mut post_r, &stream)?;
                    d_post_sp.download_async(&mut post_s, &stream)?;
                }
                stream.synchronize()?;
                let ec = rel_l2(&cur_s, &cur_r);
                let ep = if nout == 8 { rel_l2(&post_s, &post_r) } else { 0.0 };
                if ec > 1.0e-6 || ep > 1.0e-6 {
                    return Err(format!(
                        "k_hc_pre_dot_split nout={nout} M={mc} failed: ec={ec:.3e} ep={ep:.3e}"
                    ));
                }
            }
        }
        println!("  PASS k_hc_pre_dot_split + k_hc_pre_finish (splits={HC_PRE_SPLITS}, nout=4/8, M=1,4,8,16)");
    }

    {
        let nh = 4usize;
        let m_v = 8usize;
        let mut ctx_h = vec![0.0f32; m_v * nh * 512];
        let mut gate_h = vec![0.0f32; m_v * nh * 256];
        for v in &mut ctx_h { *v = rng.next_f32(1.0); }
        for v in &mut gate_h { *v = rng.next_f32(2.0); }
        let d_ctx_v = ctx.alloc_bytes(ctx_h.len() * 4)?;
        let d_gate_v = ctx.alloc_bytes(gate_h.len() * 4)?;
        let d_out_v = ctx.alloc_bytes(gate_h.len() * 4)?;
        d_ctx_v.upload_async(&ctx_h, &stream)?;
        d_gate_v.upload_async(&gate_h, &stream)?;
        let f_vup = mod_ops.function("k_mla_vup_gate_sk")?;

        let vup_cases: [(i32, Option<SkCode>); 6] = [
            (0, None),
            (3, Some(SkCode::S3K)),
            (4, Some(SkCode::S4K)),
            (5, Some(SkCode::S5K)),
            (6, Some(SkCode::S6K)),
            (8, Some(SkCode::S8K)),
        ];
        for &(cid, sk_opt) in &vup_cases {
            let mut oracle_v = vec![0.0f32; m_v * nh * 256];
            let d_kvb = if let Some(code) = sk_opt {
                let sb_bytes = code.superblock_bytes();
                let row_bytes = 2 * sb_bytes;
                let mut kvb_raw = vec![0u8; nh * 448 * row_bytes];
                for r in 0..(nh * 448) {
                    for s in 0..2 {
                        let off = r * row_bytes + s * sb_bytes;
                        let dh = fp32_to_fp16_bits(0.10 + (rng.next_u64() % 80) as f32 * 0.005);
                        kvb_raw[off..off + 2].copy_from_slice(&dh.to_le_bytes());
                        for g in 0..4 {
                            kvb_raw[off + 2 + g] = 64 + (rng.next_u64() % 180) as u8;
                        }
                        for b in 6..sb_bytes {
                            kvb_raw[off + b] = (rng.next_u64() & 0xFF) as u8;
                        }
                    }
                }
                for m in 0..m_v {
                    for h in 0..nh {
                        let cm = &ctx_h[(m * nh + h) * 512..(m * nh + h + 1) * 512];
                        for j in 0..256 {
                            let r = h * 448 + 192 + j;
                            let wr = &kvb_raw[r * row_bytes..(r + 1) * row_bytes];
                            let gi = (m * nh + h) * 256 + j;
                            let sig = 1.0f64 / (1.0f64 + (-(gate_h[gi] as f64)).exp());
                            oracle_v[gi] = (dot_sk_f64_oracle(wr, code, cm) * sig) as f32;
                        }
                    }
                }
                let buf = ctx.alloc_bytes(kvb_raw.len())?;
                buf.upload_async(&kvb_raw, &stream)?;
                buf
            } else {
                let mut kvb_f32 = vec![0.0f32; nh * 448 * 512];
                for v in &mut kvb_f32 { *v = rng.next_f32(0.5); }
                for m in 0..m_v {
                    for h in 0..nh {
                        let cm = &ctx_h[(m * nh + h) * 512..(m * nh + h + 1) * 512];
                        for j in 0..256 {
                            let r = h * 448 + 192 + j;
                            let wr = &kvb_f32[r * 512..(r + 1) * 512];
                            let mut acc = 0.0f64;
                            for d in 0..512 {
                                acc += (wr[d] as f64) * (cm[d] as f64);
                            }
                            let gi = (m * nh + h) * 256 + j;
                            let sig = 1.0f64 / (1.0f64 + (-(gate_h[gi] as f64)).exp());
                            oracle_v[gi] = (acc * sig) as f32;
                        }
                    }
                }
                let buf = ctx.alloc_bytes(kvb_f32.len() * 4)?;
                buf.upload_async(&kvb_f32, &stream)?;
                buf
            };
            for &mc in &[1usize, 4, 8] {
                for &fp16_r in &[0i32, 1i32] {
                    let (mut pctx, mut pkvb, mut pgate, mut pout) = (
                        d_ctx_v.as_device_ptr(),
                        d_kvb.as_device_ptr(),
                        d_gate_v.as_device_ptr(),
                        d_out_v.as_device_ptr(),
                    );
                    let (mut nh_i, mut m_i, mut fr_i, mut cid_i) =
                        (nh as i32, mc as i32, fp16_r, cid);
                    // SAFETY: d_ctx_v, d_kvb, d_gate_v, and d_out_v match NH=4, mc<=8 layout.
                    unsafe {
                        let mut a: [*mut c_void; 8] = [
                            &mut pctx as *mut _ as *mut c_void,
                            &mut pkvb as *mut _ as *mut c_void,
                            &mut pgate as *mut _ as *mut c_void,
                            &mut pout as *mut _ as *mut c_void,
                            &mut nh_i as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut fr_i as *mut _ as *mut c_void,
                            &mut cid_i as *mut _ as *mut c_void,
                        ];
                        f_vup.launch(
                            (16, nh as u32, 1),
                            (128, 1, 1),
                            (mc * 512 * 4) as u32,
                            &stream,
                            &mut a,
                        )?;
                    }
                    let mut got = vec![0.0f32; mc * nh * 256];
                    d_out_v.download_async(&mut got, &stream)?;
                    stream.synchronize()?;
                    let expected: Vec<f32> = if fp16_r == 1 {
                        oracle_v[..mc * nh * 256]
                            .iter()
                            .map(|&v| fp16_to_fp32(fp32_to_fp16_bits(v)))
                            .collect()
                    } else {
                        oracle_v[..mc * nh * 256].to_vec()
                    };
                    let err = rel_l2(&got, &expected);
                    let tol = if fp16_r == 1 { 5.0e-4 } else { 1.0e-5 };
                    if err > tol {
                        return Err(format!(
                            "k_mla_vup_gate_sk cid={cid} M={mc} fp16={fp16_r} failed: rel_l2={err:.3e}"
                        ));
                    }
                }
            }
        }
        println!("  PASS k_mla_vup_gate_sk (cid=0,3,4,5,6,8, M=1,4,8, fp16=0/1)");
    }

    println!("GPU_KERNELS_SELF_TEST_OK");
    Ok(())
}
