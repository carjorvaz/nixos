use std::ffi::c_void;
use std::path::PathBuf;
use std::time::Instant;

use ti_cpu::{
    dequant_sk_row, dot_sk_f64_oracle, expert_forward_f64_oracle, fp16_to_fp32, fp32_to_fp16_bits,
    Hy4ExpertArena, MoePool, SkCode, HY4_D, HY4_E, HY4_TOPK,
};
use ti_cuda::{CudaContext, CudaModule, CudaStream};
use ti_hy4::attn::AttnPrecision;
use ti_hy4::dfly2::{DraftMode, DFLY_DEFAULT_MAX_K, DFLY_KMAX};
use ti_hy4::fast_moe::{has_fast_avx512, verify_r4_vs_row_parity, FastMoePool};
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
                vcache_frac = parse_arg::<f32>(&args, &mut i, "--vcache-frac")?.clamp(0.0, 0.98);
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
                dsa_kv_host: false,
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

    let r4_msg = verify_r4_vs_row_parity(threads)?;
    println!("  {r4_msg}");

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

    let mut w8a_rng = ParityRng(rng.next_u64() ^ 0xA5A5_5A5A_1357_2468);
    self_test_w8a_soa8_repack_gemv_dequant(&ctx, &stream, &mod_sk, &mod_ops, &mut w8a_rng)?;
    self_test_w8a_moe_soa8_and_accum_q8(&ctx, &stream, &mod_sk, &mut w8a_rng)?;
    self_test_w8a_hc_rmsnorm_shared_q8(&ctx, &stream, &mod_sk, &mod_mhc, &mod_ops, &mut w8a_rng)?;
    self_test_w8a_mla_kvb_and_vup_dp4a(&ctx, &stream, &mod_sk, &mod_ops, &mut w8a_rng)?;
    self_test_w8a_mla_tc_attn_and_fa2(&ctx, &stream, &mod_ops, &mut w8a_rng)?;
    self_test_w8a_dfly_topn_cand_and_compact(&ctx, &stream, &mod_sk, &mod_ops, &mut w8a_rng)?;
    self_test_w9a_gpu_kernels(&ctx, &stream, &mod_sk, &mod_ops, &mut w8a_rng)?;
    drop(mod_mhc);
    drop(mod_ops);
    drop(mod_sk);
    drop(stream);
    drop(ctx);
    ti_hy4::gpu_runtime::run_wave10_gpu_kernel_self_tests()?;

    println!("GPU_KERNELS_SELF_TEST_OK");
    Ok(())
}

struct ParityRng(u64);

impl ParityRng {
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

fn rel_l2_f32(a: &[f32], b: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x as f64) - (y as f64);
        num += d * d;
        den += (y as f64) * (y as f64);
    }
    (num / den.max(1e-30)).sqrt()
}

fn sk_code_id(code: SkCode) -> i32 {
    match code {
        SkCode::S3K => 3,
        SkCode::S4K => 4,
        SkCode::S5K => 5,
        SkCode::S6K => 6,
        SkCode::S8K => 8,
        _ => unreachable!(),
    }
}

fn f32_to_ord_host(v: f32) -> u32 {
    let mut u = v.to_bits();
    if (u & 0x7F80_0000u32) == 0x7F80_0000u32 && (u & 0x007F_FFFFu32) != 0 {
        u = 0xFF7F_FFFFu32;
    }
    let mask = if (u & 0x8000_0000u32) != 0 {
        0xFFFF_FFFFu32
    } else {
        0x8000_0000u32
    };
    u ^ mask
}

fn fill_synthetic_sk_matrix(rng: &mut ParityRng, code: SkCode, n: usize, k: usize) -> Vec<u8> {
    let n_sb = k / 256;
    let sb_bytes = code.superblock_bytes();
    let row_bytes = n_sb * sb_bytes;
    let mut raw = vec![0u8; n * row_bytes];
    for r in 0..n {
        for s in 0..n_sb {
            let off = r * row_bytes + s * sb_bytes;
            let dh = fp32_to_fp16_bits(0.10 + (rng.next_u64() % 80) as f32 * 0.005);
            raw[off..off + 2].copy_from_slice(&dh.to_le_bytes());
            for g in 0..4 {
                raw[off + 2 + g] = 64 + (rng.next_u64() % 180) as u8;
            }
            for b in 6..sb_bytes {
                raw[off + b] = (rng.next_u64() & 0xFF) as u8;
            }
        }
    }
    raw
}

fn dequant_q8_1_p_and_check_sum(
    q12: &[u8],
    ds4: &[f32],
    m: usize,
    k: usize,
    hi: i32,
) -> Result<Vec<f32>, String> {
    let nb = k / 64;
    let k8 = k / 8;
    let mut out = vec![0.0f32; m * k];
    for row in 0..m {
        for b in 0..nb {
            let d_idx = (row * nb + b) * 4;
            let d = ds4[d_idx];
            let dr = ds4[d_idx + 1];
            let s_tot = ds4[d_idx + 2];
            let mut sum_q1 = 0i32;
            let mut sum_q2 = 0i32;
            for l in 0..8 {
                let q_off = (row * k8 + b * 8 + l) * 16;
                for j in 0..8 {
                    let q1 = q12[q_off + j] as i8;
                    let q2 = if hi != 0 { q12[q_off + 8 + j] as i8 } else { 0i8 };
                    sum_q1 += q1 as i32;
                    sum_q2 += q2 as i32;
                    let val = (d as f64) * (q1 as f64)
                        + if hi != 0 { (dr as f64) * (q2 as f64) } else { 0.0 };
                    out[row * k + b * 64 + l * 8 + j] = val as f32;
                }
            }
            let expected_s = (d as f64) * (sum_q1 as f64)
                + if hi != 0 { (dr as f64) * (sum_q2 as f64) } else { 0.0 };
            let diff = (s_tot as f64 - expected_s).abs();
            let tol = 1e-4 * expected_s.abs().max(1.0);
            if !s_tot.is_finite() || diff > tol {
                return Err(format!(
                    "q8_1_p ds4.z mismatch row={row} b={b} hi={hi}: got={s_tot:.6e} ref={expected_s:.6e}"
                ));
            }
        }
    }
    Ok(out)
}

fn oracle_mla_attn_row_f64(q_row: &[f32], kv_rows: &[&[f64]], sink: f32) -> [f64; 512] {
    let mut max_s = sink as f64;
    let mut scores = Vec::with_capacity(kv_rows.len());
    for kr in kv_rows {
        let mut dot = 0.0f64;
        for d in 0..576 {
            dot += (q_row[d] as f64) * kr[d];
        }
        let s = dot * 0.0625f64;
        if s > max_s {
            max_s = s;
        }
        scores.push(s);
    }
    let mut l_sum = (sink as f64 - max_s).exp();
    let mut acc = [0.0f64; 512];
    for (kr, &s) in kv_rows.iter().zip(scores.iter()) {
        let w = (s - max_s).exp();
        l_sum += w;
        for d in 0..512 {
            acc[d] += w * kr[d];
        }
    }
    let inv_l = 1.0f64 / l_sum;
    for v in &mut acc {
        *v *= inv_l;
    }
    acc
}

fn self_test_w8a_soa8_repack_gemv_dequant(
    ctx: &CudaContext,
    stream: &CudaStream,
    mod_sk: &CudaModule,
    mod_ops: &CudaModule,
    rng: &mut ParityRng,
) -> Result<(), String> {
    let k_quant = mod_sk.function("k_quantize_q8_1_g64_p")?;
    let f_oop = mod_sk.function("k_repack_sk_soa8_oop")?;
    let f_inp = mod_sk.function("k_repack_sk_soa8_inplace")?;
    let f_dq_v4 = mod_ops.function("k_dequant_sk_matrix_f16_v4")?;
    let f_dq_soa8 = mod_ops.function("k_dequant_sk_soa8_f16")?;
    let soa8_cases: [(SkCode, &str, &str, &str, &str); 5] = [
        (
            SkCode::S3K,
            "k_gemv_s3k_soa8_r4",
            "k_gemv_s3k_soa8_r2",
            "k_gemv_s3k_soa8_m1_sk3",
            "k_gemv_s3k_soa8_sk4",
        ),
        (
            SkCode::S4K,
            "k_gemv_s4k_soa8_r4",
            "k_gemv_s4k_soa8_r2",
            "k_gemv_s4k_soa8_m1_sk3",
            "k_gemv_s4k_soa8_sk4",
        ),
        (
            SkCode::S5K,
            "k_gemv_s5k_soa8_r4",
            "k_gemv_s5k_soa8_r2",
            "k_gemv_s5k_soa8_m1_sk3",
            "k_gemv_s5k_soa8_sk4",
        ),
        (
            SkCode::S6K,
            "k_gemv_s6k_soa8_r4",
            "k_gemv_s6k_soa8_r2",
            "k_gemv_s6k_soa8_m1_sk3",
            "k_gemv_s6k_soa8_sk4",
        ),
        (
            SkCode::S8K,
            "k_gemv_s8k_soa8_r4",
            "k_gemv_s8k_soa8_r2",
            "k_gemv_s8k_soa8_m1_sk3",
            "k_gemv_s8k_soa8_sk4",
        ),
    ];

    let m_max = 8usize;
    let shapes: [(usize, usize, bool, &str); 3] = [
        (64, 1280, true, "nsb5_inp"),
        (64, 1536, true, "nsb6_inp"),
        (64, 1792, false, "nsb7_oop"),
    ];
    for &(n_t, k_t, test_inplace, label) in &shapes {
        let n_sb = k_t / 256;
        let mut x_host = vec![0.0f32; m_max * k_t];
        for v in &mut x_host {
            *v = rng.next_f32(1.4);
        }
        let d_x = ctx.alloc_bytes(x_host.len() * 4)?;
        let d_q12 = ctx.alloc_bytes(m_max * k_t * 2)?;
        let d_ds4 = ctx.alloc_bytes(m_max * (k_t / 64) * 16)?;
        let d_yr4 = ctx.alloc_bytes(m_max * n_t * 4)?;
        let d_yr2 = ctx.alloc_bytes(m_max * n_t * 4)?;
        let d_ysk3 = ctx.alloc_bytes(n_t * 4)?;
        let d_ysk4 = ctx.alloc_bytes(m_max * n_t * 4)?;
        let d_f16_v4 = ctx.alloc_bytes(n_t * k_t * 2)?;
        let d_f16_soa8 = ctx.alloc_bytes(n_t * k_t * 2)?;
        d_x.upload_async(&x_host, stream)?;

        for &(code, fn_r4, fn_r2, fn_sk3, fn_sk4) in &soa8_cases {
            let cid = sk_code_id(code);
            let sb_bytes = code.superblock_bytes();
            let row_bytes = n_sb * sb_bytes;
            let w_raw = fill_synthetic_sk_matrix(rng, code, n_t, k_t);
            let d_raw = ctx.alloc_bytes(w_raw.len())?;
            let d_soa8 = ctx.alloc_bytes(w_raw.len())?;
            d_raw.upload_async(&w_raw, stream)?;

            let mut psrc = d_raw.as_device_ptr();
            let mut pdst = d_soa8.as_device_ptr();
            let (mut n_i, mut k_i, mut cid_i) = (n_t as i32, k_t as i32, cid);
            // SAFETY: d_raw and d_soa8 hold n_t x k_t packed SK superblocks with n_t % 8 == 0.
            unsafe {
                let mut a_oop: [*mut c_void; 5] = [
                    &mut psrc as *mut _ as *mut c_void,
                    &mut pdst as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut cid_i as *mut _ as *mut c_void,
                ];
                f_oop.launch(((n_t / 8) as u32, n_sb as u32, 1), (64, 1, 1), 0, stream, &mut a_oop)?;
            }

            if test_inplace {
                let d_inp = ctx.alloc_bytes(w_raw.len())?;
                d_inp.upload_async(&w_raw, stream)?;
                let mut pinp = d_inp.as_device_ptr();
                // SAFETY: d_inp holds n_t x k_t SK matrix with n_sb <= 6 and 16-byte aligned tiles.
                unsafe {
                    let mut a_inp: [*mut c_void; 4] = [
                        &mut pinp as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut cid_i as *mut _ as *mut c_void,
                    ];
                    f_inp.launch(((n_t / 8) as u32, 1, 1), (128, 1, 1), 0, stream, &mut a_inp)?;
                }
                let mut b_oop = vec![0u8; w_raw.len()];
                let mut b_inp = vec![0u8; w_raw.len()];
                d_soa8.download_async(&mut b_oop, stream)?;
                d_inp.download_async(&mut b_inp, stream)?;
                stream.synchronize()?;
                if b_oop != b_inp {
                    return Err(format!(
                        "k_repack_sk_soa8_inplace != k_repack_sk_soa8_oop for {code:?} {label}"
                    ));
                }
            }

            let mut pf16_v4 = d_f16_v4.as_device_ptr();
            let mut pf16_soa = d_f16_soa8.as_device_ptr();
            // SAFETY: d_raw, d_soa8, d_f16_v4, and d_f16_soa8 match n_t x k_t dimensions.
            unsafe {
                let mut av4: [*mut c_void; 5] = [
                    &mut psrc as *mut _ as *mut c_void,
                    &mut pf16_v4 as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut cid_i as *mut _ as *mut c_void,
                ];
                f_dq_v4.launch((((n_t * n_sb + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, stream, &mut av4)?;
                let mut asoa: [*mut c_void; 5] = [
                    &mut pdst as *mut _ as *mut c_void,
                    &mut pf16_soa as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut cid_i as *mut _ as *mut c_void,
                ];
                f_dq_soa8.launch((((n_t / 8) * n_sb) as u32, 1, 1), (256, 1, 1), 0, stream, &mut asoa)?;
            }
            let mut h_v4 = vec![0u16; n_t * k_t];
            let mut h_soa = vec![0u16; n_t * k_t];
            d_f16_v4.download_async(&mut h_v4, stream)?;
            d_f16_soa8.download_async(&mut h_soa, stream)?;
            stream.synchronize()?;
            if h_v4 != h_soa {
                return Err(format!(
                    "k_dequant_sk_soa8_f16 != k_dequant_sk_matrix_f16_v4 for {code:?} {label}"
                ));
            }
            let mut dq_ref = vec![0.0f32; n_t * k_t];
            for r in 0..n_t {
                dequant_sk_row(
                    &w_raw[r * row_bytes..(r + 1) * row_bytes],
                    code,
                    &mut dq_ref[r * k_t..(r + 1) * k_t],
                );
            }
            let h_v4_f32: Vec<f32> = h_v4.iter().map(|&b| fp16_to_fp32(b)).collect();
            let err_dq = rel_l2_f32(&h_v4_f32, &dq_ref);
            if err_dq > 4.0e-4 {
                return Err(format!(
                    "k_dequant_sk_{{matrix_f16_v4,soa8_f16}} {code:?} {label} failed: rel_l2={err_dq:.3e}"
                ));
            }

            let mut oracle = vec![0.0f32; m_max * n_t];
            for m in 0..m_max {
                let xm = &x_host[m * k_t..(m + 1) * k_t];
                for r in 0..n_t {
                    oracle[m * n_t + r] =
                        dot_sk_f64_oracle(&w_raw[r * row_bytes..(r + 1) * row_bytes], code, xm) as f32;
                }
            }

            let f_r4 = mod_sk.function(fn_r4)?;
            let f_r2 = mod_sk.function(fn_r2)?;
            let f_sk3 = mod_sk.function(fn_sk3)?;
            let f_sk4 = mod_sk.function(fn_sk4)?;

            for &hi in &[1i32, 0i32] {
                let mut px = d_x.as_device_ptr();
                let mut pq12 = d_q12.as_device_ptr();
                let mut pds4 = d_ds4.as_device_ptr();
                let (mut m_all, mut hi_i) = (m_max as i32, hi);
                // SAFETY: d_x, d_q12, and d_ds4 cover m_max rows of k_t elements.
                unsafe {
                    let mut aq: [*mut c_void; 6] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pq12 as *mut _ as *mut c_void,
                        &mut pds4 as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut m_all as *mut _ as *mut c_void,
                        &mut hi_i as *mut _ as *mut c_void,
                    ];
                    k_quant.launch(
                        ((((k_t / 64) + 3) / 4) as u32, m_max as u32, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        &mut aq,
                    )?;
                }

                let tol = if hi == 1 { 2.0e-4 } else { 3.0e-2 };
                for mc in 1..=m_max {
                    let mut m_i = mc as i32;
                    let mut pyr2 = d_yr2.as_device_ptr();
                    // SAFETY: d_soa8, d_q12, d_ds4, and d_yr2 cover mc x n_t output.
                    unsafe {
                        let mut ar2: [*mut c_void; 8] = [
                            &mut pdst as *mut _ as *mut c_void,
                            &mut pq12 as *mut _ as *mut c_void,
                            &mut pds4 as *mut _ as *mut c_void,
                            &mut pyr2 as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut hi_i as *mut _ as *mut c_void,
                        ];
                        f_r2.launch(((n_t / 8) as u32, 1, 1), (128, 1, 1), 0, stream, &mut ar2)?;
                    }
                    let mut yr2 = vec![0.0f32; mc * n_t];
                    d_yr2.download_async(&mut yr2, stream)?;

                    let mut yr4 = Vec::new();
                    let mut ysk4 = Vec::new();
                    let mut ysk3 = Vec::new();
                    if mc <= 4 {
                        let mut pyr4 = d_yr4.as_device_ptr();
                        let mut pysk4 = d_ysk4.as_device_ptr();
                        // SAFETY: d_soa8, d_q12, d_ds4, d_yr4, and d_ysk4 cover mc <= 4 rows.
                        unsafe {
                            let mut ar4: [*mut c_void; 8] = [
                                &mut pdst as *mut _ as *mut c_void,
                                &mut pq12 as *mut _ as *mut c_void,
                                &mut pds4 as *mut _ as *mut c_void,
                                &mut pyr4 as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                                &mut hi_i as *mut _ as *mut c_void,
                            ];
                            f_r4.launch(((n_t / 16) as u32, 1, 1), (128, 1, 1), 0, stream, &mut ar4)?;
                            let mut ask4: [*mut c_void; 8] = [
                                &mut pdst as *mut _ as *mut c_void,
                                &mut pq12 as *mut _ as *mut c_void,
                                &mut pds4 as *mut _ as *mut c_void,
                                &mut pysk4 as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                                &mut hi_i as *mut _ as *mut c_void,
                            ];
                            f_sk4.launch(((n_t / 4) as u32, 1, 1), (128, 1, 1), 0, stream, &mut ask4)?;
                        }
                        yr4.resize(mc * n_t, 0.0);
                        ysk4.resize(mc * n_t, 0.0);
                        d_yr4.download_async(&mut yr4, stream)?;
                        d_ysk4.download_async(&mut ysk4, stream)?;
                    }
                    if mc == 1 {
                        let mut pysk3 = d_ysk3.as_device_ptr();
                        // SAFETY: d_soa8, d_q12, d_ds4, and d_ysk3 cover M=1 x n_t output.
                        unsafe {
                            let mut ask3: [*mut c_void; 7] = [
                                &mut pdst as *mut _ as *mut c_void,
                                &mut pq12 as *mut _ as *mut c_void,
                                &mut pds4 as *mut _ as *mut c_void,
                                &mut pysk3 as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                                &mut hi_i as *mut _ as *mut c_void,
                            ];
                            f_sk3.launch(((n_t / 8) as u32, 1, 1), (192, 1, 1), 0, stream, &mut ask3)?;
                        }
                        ysk3.resize(n_t, 0.0);
                        d_ysk3.download_async(&mut ysk3, stream)?;
                    }
                    stream.synchronize()?;

                    let ref_sl = &oracle[..mc * n_t];
                    let er2 = rel_l2_f32(&yr2, ref_sl);
                    if er2 > tol {
                        return Err(format!(
                            "SoA8 GEMV r2 {code:?} {label} hi={hi} M={mc} failed: rel_l2={er2:.3e}"
                        ));
                    }
                    if mc <= 4 {
                        let er4 = rel_l2_f32(&yr4, ref_sl);
                        let esk4 = rel_l2_f32(&ysk4, ref_sl);
                        let d_r4_r2 = rel_l2_f32(&yr4, &yr2);
                        let d_sk4_r4 = rel_l2_f32(&ysk4, &yr4);
                        if er4 > tol || esk4 > tol || d_r4_r2 > 1.0e-5 || d_sk4_r4 > 1.0e-5 {
                            return Err(format!(
                                "SoA8 GEMV r4/sk4 {code:?} {label} hi={hi} M={mc} failed: er4={er4:.3e} esk4={esk4:.3e} d_r4_r2={d_r4_r2:.3e} d_sk4_r4={d_sk4_r4:.3e}"
                            ));
                        }
                    }
                    if mc == 1 {
                        let esk3 = rel_l2_f32(&ysk3, ref_sl);
                        let d_sk3_r4 = rel_l2_f32(&ysk3, &yr4);
                        if esk3 > tol || d_sk3_r4 > 1.0e-5 {
                            return Err(format!(
                                "SoA8 GEMV m1_sk3 {code:?} {label} hi={hi} failed: esk3={esk3:.3e} d_sk3_r4={d_sk3_r4:.3e}"
                            ));
                        }
                    }
                }
            }
        }
    }
    println!(
        "  PASS Wave-8A SoA8 repack (oop+inplace bit-exact) + GEMV (r4/r2/m1_sk3/sk4, S3K..S8K, M=1..8, hi=0/1, nsb=5..7) + dequant_sk_{{v4,soa8}}_f16"
    );
    Ok(())
}

fn self_test_w8a_moe_soa8_and_accum_q8(
    ctx: &CudaContext,
    stream: &CudaStream,
    mod_sk: &CudaModule,
    rng: &mut ParityRng,
) -> Result<(), String> {
    let k_quant = mod_sk.function("k_quantize_q8_1_g64_p")?;
    let f_inp = mod_sk.function("k_repack_sk_soa8_inplace")?;
    let f_gu_sw = mod_sk.function("k_moe_batched_gu_swiglu_q8_soa8")?;
    let f_dn = mod_sk.function("k_moe_batched_dn_soa8")?;
    let f_acc = mod_sk.function("k_expert_accum_q8")?;

    let code_pairs: [(SkCode, SkCode, usize); 8] = [
        (SkCode::S4K, SkCode::S5K, 8),
        (SkCode::S5K, SkCode::S6K, 7),
        (SkCode::S6K, SkCode::S8K, 6),
        (SkCode::S3K, SkCode::S4K, 5),
        (SkCode::S8K, SkCode::S3K, 4),
        (SkCode::S4K, SkCode::S6K, 3),
        (SkCode::S8K, SkCode::S8K, 2),
        (SkCode::S3K, SkCode::S5K, 1),
    ];
    let mut z_in = vec![0.0f32; 8 * HY4_D];
    for v in &mut z_in {
        *v = rng.next_f32(1.0);
    }
    let mut exp_buf = Vec::<u8>::new();
    let mut tasks = Vec::<GpuMoeTask>::new();
    let mut expected = Vec::<f32>::new();
    let mut p_off = 0usize;
    for (ti, &(gc, dc, mg)) in code_pairs.iter().enumerate() {
        let arena = Hy4ExpertArena::from_synthetic_limit(1, 1, gc, dc, 0xB00C + ti as u64)?;
        let (meta, body) = arena.expert(0, 0).unwrap();
        let dev_off = (exp_buf.len() + 255) & !255;
        exp_buf.resize(dev_off, 0);
        exp_buf.extend_from_slice(body);
        let mut tok_lo = 0u32;
        let mut tok_hi = 0u32;
        for j in 0..mg {
            let tok = ((ti * 5 + j * 3) % 8) as u32;
            if j < 4 {
                tok_lo |= tok << (j * 8);
            } else {
                tok_hi |= tok << ((j - 4) * 8);
            }
            let xm = &z_in[(tok as usize) * HY4_D..(tok as usize + 1) * HY4_D];
            let y_ref = expert_forward_f64_oracle(body, meta, xm);
            expected.extend_from_slice(&y_ref);
        }
        tasks.push(GpuMoeTask {
            w_gu: (dev_off + 3072) as u64,
            w_dn: (dev_off + meta.dn_off) as u64,
            sq_fp16: dev_off as u64,
            gu_code: sk_code_id(gc),
            dn_code: sk_code_id(dc),
            mg: mg as i32,
            p_off: p_off as i32,
            tok_lo,
            tok_hi,
        });
        p_off += mg;
    }
    let total_pairs = p_off;
    let d_exp = ctx.alloc_bytes(exp_buf.len())?;
    d_exp.upload_async(&exp_buf, stream)?;
    let base = d_exp.as_device_ptr();
    for t in &mut tasks {
        t.w_gu += base;
        t.w_dn += base;
        t.sq_fp16 += base;
        let mut pgu = t.w_gu;
        let mut pdn = t.w_dn;
        let (mut n_gu, mut n_dn, mut k_d) = ((2 * HY4_D) as i32, HY4_D as i32, HY4_D as i32);
        let (mut gc_i, mut dc_i) = (t.gu_code, t.dn_code);
        // SAFETY: w_gu (3072x1536) and w_dn (1536x1536) are 16-byte aligned inside d_exp with n_sb=6.
        unsafe {
            let mut agu: [*mut c_void; 4] = [
                &mut pgu as *mut _ as *mut c_void,
                &mut n_gu as *mut _ as *mut c_void,
                &mut k_d as *mut _ as *mut c_void,
                &mut gc_i as *mut _ as *mut c_void,
            ];
            f_inp.launch((((2 * HY4_D) / 8) as u32, 1, 1), (128, 1, 1), 0, stream, &mut agu)?;
            let mut adn: [*mut c_void; 4] = [
                &mut pdn as *mut _ as *mut c_void,
                &mut n_dn as *mut _ as *mut c_void,
                &mut k_d as *mut _ as *mut c_void,
                &mut dc_i as *mut _ as *mut c_void,
            ];
            f_inp.launch(((HY4_D / 8) as u32, 1, 1), (128, 1, 1), 0, stream, &mut adn)?;
        }
    }

    let d_tasks = ctx.alloc_bytes(tasks.len() * core::mem::size_of::<GpuMoeTask>())?;
    let d_zin = ctx.alloc_bytes(z_in.len() * 4)?;
    let d_q12_in = ctx.alloc_bytes(8 * HY4_D * 2)?;
    let d_ds4_in = ctx.alloc_bytes(8 * (HY4_D / 64) * 16)?;
    let d_q12_mid = ctx.alloc_bytes(total_pairs * HY4_D * 2)?;
    let d_ds4_mid = ctx.alloc_bytes(total_pairs * (HY4_D / 64) * 16)?;
    let d_yp = ctx.alloc_bytes(total_pairs * HY4_D * 4)?;
    d_tasks.upload_async(&tasks, stream)?;
    d_zin.upload_async(&z_in, stream)?;

    let mut max_hi_err = 0.0f64;
    let mut max_lo_err = 0.0f64;
    for &hi in &[1i32, 0i32] {
        let mut pzin = d_zin.as_device_ptr();
        let mut pq_in = d_q12_in.as_device_ptr();
        let mut pd_in = d_ds4_in.as_device_ptr();
        let mut pq_mid = d_q12_mid.as_device_ptr();
        let mut pd_mid = d_ds4_mid.as_device_ptr();
        let mut ptasks = d_tasks.as_device_ptr();
        let mut pyp = d_yp.as_device_ptr();
        let (mut d_i, mut m8_i, mut nt_i, mut hi_i, mut lim) =
            (HY4_D as i32, 8i32, tasks.len() as i32, hi, 10.0f32);
        // SAFETY: all SoA8 MoE buffers cover 8 input rows, tasks.len() tasks, and total_pairs outputs.
        unsafe {
            let mut aq: [*mut c_void; 6] = [
                &mut pzin as *mut _ as *mut c_void,
                &mut pq_in as *mut _ as *mut c_void,
                &mut pd_in as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut m8_i as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            k_quant.launch(((((HY4_D / 64) + 3) / 4) as u32, 8, 1), (128, 1, 1), 0, stream, &mut aq)?;
            let mut agu: [*mut c_void; 9] = [
                &mut ptasks as *mut _ as *mut c_void,
                &mut pq_in as *mut _ as *mut c_void,
                &mut pd_in as *mut _ as *mut c_void,
                &mut pq_mid as *mut _ as *mut c_void,
                &mut pd_mid as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut nt_i as *mut _ as *mut c_void,
                &mut lim as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            f_gu_sw.launch(((HY4_D / 64) as u32, tasks.len() as u32, 1), (256, 1, 1), 0, stream, &mut agu)?;
            let mut adn: [*mut c_void; 7] = [
                &mut ptasks as *mut _ as *mut c_void,
                &mut pq_mid as *mut _ as *mut c_void,
                &mut pd_mid as *mut _ as *mut c_void,
                &mut pyp as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut nt_i as *mut _ as *mut c_void,
                &mut hi_i as *mut _ as *mut c_void,
            ];
            f_dn.launch((((HY4_D + 15) / 16) as u32, tasks.len() as u32, 1), (128, 1, 1), 0, stream, &mut adn)?;
        }
        let mut got = vec![0.0f32; total_pairs * HY4_D];
        d_yp.download_async(&mut got, stream)?;
        stream.synchronize()?;
        let tol = if hi == 1 { 6.0e-4 } else { 5.0e-2 };
        for p in 0..total_pairs {
            let e = rel_l2_f32(
                &got[p * HY4_D..(p + 1) * HY4_D],
                &expected[p * HY4_D..(p + 1) * HY4_D],
            );
            if hi == 1 && e > max_hi_err {
                max_hi_err = e;
            }
            if hi == 0 && e > max_lo_err {
                max_lo_err = e;
            }
            if e > tol {
                return Err(format!(
                    "SoA8 MoE pair {p} hi={hi} failed vs f64 oracle: rel_l2={e:.3e}"
                ));
            }
        }
    }
    println!(
        "  PASS k_moe_batched_{{gu_swiglu_q8,dn}}_soa8 (mg=1..8, S3K..S8K, hi=1 max={max_hi_err:.3e}, hi=0 max={max_lo_err:.3e})"
    );

    let m_a = 4usize;
    let top_k = HY4_TOPK;
    let n_pairs = 24usize;
    let mut yp_host = vec![0.0f32; n_pairs * HY4_D];
    for v in &mut yp_host {
        *v = rng.next_f32(1.2);
    }
    let mut cpu_add = vec![0.0f32; m_a * HY4_D];
    for v in &mut cpu_add {
        *v = rng.next_f32(0.9);
    }
    let mut pos_of = vec![-1i32; m_a * top_k];
    let mut w_host = vec![0.0f32; m_a * top_k];
    for m in 0..m_a {
        for s in 0..top_k {
            if (m + s) % 3 == 0 {
                pos_of[m * top_k + s] = -1;
            } else {
                pos_of[m * top_k + s] = ((m * 7 + s * 5) % n_pairs) as i32;
            }
            w_host[m * top_k + s] = 0.05 + (rng.next_u64() % 40) as f32 * 0.01;
        }
    }
    let d_yp_a = ctx.alloc_bytes(yp_host.len() * 4)?;
    let d_pos = ctx.alloc_bytes(pos_of.len() * 4)?;
    let d_w = ctx.alloc_bytes(w_host.len() * 4)?;
    let d_cpu = ctx.alloc_bytes(cpu_add.len() * 4)?;
    let d_flag0 = ctx.alloc_bytes(4)?;
    let d_flag1 = ctx.alloc_bytes(4)?;
    let d_z = ctx.alloc_bytes(m_a * HY4_D * 4)?;
    let d_q12_a = ctx.alloc_bytes(m_a * HY4_D * 2)?;
    let d_ds4_a = ctx.alloc_bytes(m_a * (HY4_D / 64) * 16)?;
    let d_q12_ref = ctx.alloc_bytes(m_a * HY4_D * 2)?;
    let d_ds4_ref = ctx.alloc_bytes(m_a * (HY4_D / 64) * 16)?;
    d_yp_a.upload_async(&yp_host, stream)?;
    d_pos.upload_async(&pos_of, stream)?;
    d_w.upload_async(&w_host, stream)?;
    d_cpu.upload_async(&cpu_add, stream)?;
    d_flag0.upload_async(&[0i32], stream)?;
    d_flag1.upload_async(&[1i32], stream)?;

    for &(mode_label, cpu_ptr, flag_ptr, expect_cpu) in &[
        ("no_cpu", 0u64, 0u64, false),
        ("flag0", d_cpu.as_device_ptr(), d_flag0.as_device_ptr(), false),
        ("flag1", d_cpu.as_device_ptr(), d_flag1.as_device_ptr(), true),
    ] {
        let mut z_ref = vec![0.0f32; m_a * HY4_D];
        for m in 0..m_a {
            for d in 0..HY4_D {
                let mut acc = if expect_cpu { cpu_add[m * HY4_D + d] as f64 } else { 0.0 };
                for s in 0..top_k {
                    let p = pos_of[m * top_k + s];
                    if p >= 0 {
                        acc += (w_host[m * top_k + s] as f64)
                            * (yp_host[(p as usize) * HY4_D + d] as f64);
                    }
                }
                z_ref[m * HY4_D + d] = acc as f32;
            }
        }
        for &hi in &[1i32, 0i32] {
            for &write_z in &[true, false] {
                let mut pyp = d_yp_a.as_device_ptr();
                let mut ppos = d_pos.as_device_ptr();
                let mut pw = d_w.as_device_ptr();
                let mut pcpu = cpu_ptr;
                let mut pflag = flag_ptr;
                let mut pz = if write_z { d_z.as_device_ptr() } else { 0u64 };
                let mut pq = d_q12_a.as_device_ptr();
                let mut pd = d_ds4_a.as_device_ptr();
                let (mut m_i, mut k_i, mut d_i, mut hi_i) =
                    (m_a as i32, top_k as i32, HY4_D as i32, hi);
                // SAFETY: expert accum buffers match M=4, top_k=16, D=HY4_D layout.
                unsafe {
                    let mut a: [*mut c_void; 12] = [
                        &mut pyp as *mut _ as *mut c_void,
                        &mut ppos as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut pcpu as *mut _ as *mut c_void,
                        &mut pflag as *mut _ as *mut c_void,
                        &mut pz as *mut _ as *mut c_void,
                        &mut pq as *mut _ as *mut c_void,
                        &mut pd as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                        &mut hi_i as *mut _ as *mut c_void,
                    ];
                    f_acc.launch(
                        ((((HY4_D / 64) + 3) / 4) as u32, m_a as u32, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        &mut a,
                    )?;
                }
                let mut q_got = vec![0u8; m_a * HY4_D * 2];
                let mut d_got = vec![0.0f32; m_a * (HY4_D / 64) * 4];
                d_q12_a.download_async(&mut q_got, stream)?;
                d_ds4_a.download_async(&mut d_got, stream)?;
                if write_z {
                    let mut z_got = vec![0.0f32; m_a * HY4_D];
                    d_z.download_async(&mut z_got, stream)?;
                    let mut pz_src = d_z.as_device_ptr();
                    let mut pq_ref = d_q12_ref.as_device_ptr();
                    let mut pd_ref = d_ds4_ref.as_device_ptr();
                    // SAFETY: d_z, d_q12_ref, and d_ds4_ref match M=4 x HY4_D quantization.
                    unsafe {
                        let mut aq: [*mut c_void; 6] = [
                            &mut pz_src as *mut _ as *mut c_void,
                            &mut pq_ref as *mut _ as *mut c_void,
                            &mut pd_ref as *mut _ as *mut c_void,
                            &mut d_i as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut hi_i as *mut _ as *mut c_void,
                        ];
                        k_quant.launch(
                            ((((HY4_D / 64) + 3) / 4) as u32, m_a as u32, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            &mut aq,
                        )?;
                    }
                    let mut q_ref = vec![0u8; m_a * HY4_D * 2];
                    let mut d_ref = vec![0.0f32; m_a * (HY4_D / 64) * 4];
                    d_q12_ref.download_async(&mut q_ref, stream)?;
                    d_ds4_ref.download_async(&mut d_ref, stream)?;
                    stream.synchronize()?;
                    let ez = rel_l2_f32(&z_got, &z_ref);
                    if ez > 1.0e-6 {
                        return Err(format!(
                            "k_expert_accum_q8 {mode_label} hi={hi} z_out failed: rel_l2={ez:.3e}"
                        ));
                    }
                    if q_got != q_ref || d_got != d_ref {
                        return Err(format!(
                            "k_expert_accum_q8 {mode_label} hi={hi} q12/ds4 != k_quantize_q8_1_g64_p"
                        ));
                    }
                } else {
                    stream.synchronize()?;
                }
                let dq = dequant_q8_1_p_and_check_sum(&q_got, &d_got, m_a, HY4_D, hi)?;
                let edq = rel_l2_f32(&dq, &z_ref);
                let tol_dq = if hi == 1 { 2.0e-4 } else { 2.0e-2 };
                if edq > tol_dq {
                    return Err(format!(
                        "k_expert_accum_q8 {mode_label} hi={hi} write_z={write_z} dequant failed: rel_l2={edq:.3e}"
                    ));
                }
            }
        }
    }
    println!("  PASS k_expert_accum_q8 (no_cpu/flag0/flag1, z_out_opt non-null/null, hi=0/1 bit-exact Q8)");
    Ok(())
}

fn self_test_w8a_hc_rmsnorm_shared_q8(
    ctx: &CudaContext,
    stream: &CudaStream,
    mod_sk: &CudaModule,
    mod_mhc: &CudaModule,
    mod_ops: &CudaModule,
    rng: &mut ParityRng,
) -> Result<(), String> {
    let k_quant = mod_sk.function("k_quantize_q8_1_g64_p")?;
    let f_dot = mod_mhc.function("k_hc_pre_dot_split")?;
    let f_fin_q8 = mod_mhc.function("k_hc_pre_finish_q8")?;
    let f_rms_q8 = mod_ops.function("k_rmsnorm_q8")?;
    let f_oop = mod_sk.function("k_repack_sk_soa8_oop")?;
    let f_sh = mod_sk.function("k_sh_gate_up_swiglu_q8_soa8")?;

    for &hid in &[3072usize, 512usize] {
        let k_hc = 4 * hid;
        let m_hc = 8usize;
        let mut x_hc = vec![0.0f32; m_hc * k_hc];
        let mut fn_hc = vec![0.0f32; 8 * k_hc];
        let sc_hc = [0.25f32, 0.35f32];
        let mut bs_hc = vec![0.0f32; 8];
        let mut nw_hc = vec![0.0f32; hid];
        for v in &mut x_hc { *v = rng.next_f32(1.2); }
        for v in &mut fn_hc { *v = rng.next_f32(0.4); }
        for v in &mut bs_hc { *v = rng.next_f32(0.5); }
        for v in &mut nw_hc { *v = 0.5 + rng.next_f32(0.4); }

        let d_x = ctx.alloc_bytes(x_hc.len() * 4)?;
        let d_fn = ctx.alloc_bytes(fn_hc.len() * 4)?;
        let d_sc = ctx.alloc_bytes(sc_hc.len() * 4)?;
        let d_bs = ctx.alloc_bytes(bs_hc.len() * 4)?;
        let d_nw = ctx.alloc_bytes(nw_hc.len() * 4)?;
        let d_part = ctx.alloc_bytes(m_hc * HC_PRE_SPLITS * 9 * 4)?;
        let d_cur = ctx.alloc_bytes(m_hc * hid * 4)?;
        let d_post = ctx.alloc_bytes(m_hc * 4 * 4)?;
        let d_q12 = ctx.alloc_bytes(m_hc * hid * 2)?;
        let d_ds4 = ctx.alloc_bytes(m_hc * (hid / 64) * 16)?;
        d_x.upload_async(&x_hc, stream)?;
        d_fn.upload_async(&fn_hc, stream)?;
        d_sc.upload_async(&sc_hc, stream)?;
        d_bs.upload_async(&bs_hc, stream)?;
        d_nw.upload_async(&nw_hc, stream)?;

        let (rms_eps, hc_eps, hc_mag) = (1e-6f32, 1e-4f32, 2.0f32);
        for &nout in &[4usize, 8usize] {
            for &use_nw in &[true, false] {
                let mut cur_ref = vec![0.0f32; m_hc * hid];
                let mut post_ref = vec![0.0f32; m_hc * 4];
                for t in 0..m_hc {
                    let xt = &x_hc[t * k_hc..(t + 1) * k_hc];
                    let ss: f64 = xt.iter().map(|&v| (v as f64) * (v as f64)).sum();
                    let inv = 1.0 / (ss / (k_hc as f64) + rms_eps as f64).sqrt();
                    let mut pre = [0.0f64; 4];
                    for r in 0..4 {
                        let dot: f64 = (0..k_hc)
                            .map(|k| (xt[k] as f64) * (fn_hc[r * k_hc + k] as f64))
                            .sum();
                        let z = dot * inv * (sc_hc[0] as f64) + (bs_hc[r] as f64);
                        pre[r] = 1.0 / (1.0 + (-z).exp()) + hc_eps as f64;
                    }
                    if nout == 8 {
                        for r in 0..4 {
                            let dot: f64 = (0..k_hc)
                                .map(|k| (xt[k] as f64) * (fn_hc[(4 + r) * k_hc + k] as f64))
                                .sum();
                            let z = dot * inv * (sc_hc[1] as f64) + (bs_hc[4 + r] as f64);
                            post_ref[t * 4 + r] =
                                ((hc_mag as f64) / (1.0 + (-z).exp()) + hc_eps as f64) as f32;
                        }
                    }
                    let mut c = vec![0.0f64; hid];
                    let mut css = 0.0f64;
                    for d in 0..hid {
                        let v = (xt[d] as f64) * pre[0]
                            + (xt[hid + d] as f64) * pre[1]
                            + (xt[2 * hid + d] as f64) * pre[2]
                            + (xt[3 * hid + d] as f64) * pre[3];
                        c[d] = v;
                        css += v * v;
                    }
                    let cinv = 1.0 / (css / (hid as f64) + rms_eps as f64).sqrt();
                    for d in 0..hid {
                        let w = if use_nw { nw_hc[d] as f64 } else { 1.0 };
                        cur_ref[t * hid + d] = (c[d] * cinv * w) as f32;
                    }
                }

                for &mc in &[1usize, 4, 8] {
                    for &hi in &[1i32, 0i32] {
                        let (mut px, mut pfn, mut psc, mut pbs) = (
                            d_x.as_device_ptr(),
                            d_fn.as_device_ptr(),
                            d_sc.as_device_ptr(),
                            d_bs.as_device_ptr(),
                        );
                        let mut pnw = if use_nw { d_nw.as_device_ptr() } else { 0u64 };
                        let mut ppart = d_part.as_device_ptr();
                        let mut pcur = if hi == 1 { d_cur.as_device_ptr() } else { 0u64 };
                        let mut ppost = if nout == 8 { d_post.as_device_ptr() } else { 0u64 };
                        let mut pq = d_q12.as_device_ptr();
                        let mut pd = d_ds4.as_device_ptr();
                        let (mut hid_i, mut nout_i, mut sp_i, mut hi_i) =
                            (hid as i32, nout as i32, HC_PRE_SPLITS as i32, hi);
                        let (mut re, mut he, mut hm) = (rms_eps, hc_eps, hc_mag);
                        // SAFETY: HC buffers match hid, nout, HC_PRE_SPLITS, and mc rows.
                        unsafe {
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
                                stream,
                                &mut ad,
                            )?;
                            let mut af: [*mut c_void; 16] = [
                                &mut px as *mut _ as *mut c_void,
                                &mut ppart as *mut _ as *mut c_void,
                                &mut psc as *mut _ as *mut c_void,
                                &mut pbs as *mut _ as *mut c_void,
                                &mut pnw as *mut _ as *mut c_void,
                                &mut pcur as *mut _ as *mut c_void,
                                &mut ppost as *mut _ as *mut c_void,
                                &mut pq as *mut _ as *mut c_void,
                                &mut pd as *mut _ as *mut c_void,
                                &mut hid_i as *mut _ as *mut c_void,
                                &mut nout_i as *mut _ as *mut c_void,
                                &mut sp_i as *mut _ as *mut c_void,
                                &mut re as *mut _ as *mut c_void,
                                &mut he as *mut _ as *mut c_void,
                                &mut hm as *mut _ as *mut c_void,
                                &mut hi_i as *mut _ as *mut c_void,
                            ];
                            f_fin_q8.launch((mc as u32, 1, 1), (256, 1, 1), 0, stream, &mut af)?;
                        }
                        let mut q_got = vec![0u8; mc * hid * 2];
                        let mut d_got = vec![0.0f32; mc * (hid / 64) * 4];
                        d_q12.download_async(&mut q_got, stream)?;
                        d_ds4.download_async(&mut d_got, stream)?;
                        let mut cur_got = vec![0.0f32; mc * hid];
                        let mut post_got = vec![0.0f32; mc * 4];
                        if hi == 1 {
                            d_cur.download_async(&mut cur_got, stream)?;
                        }
                        if nout == 8 {
                            d_post.download_async(&mut post_got, stream)?;
                        }
                        stream.synchronize()?;
                        if hi == 1 {
                            let ec = rel_l2_f32(&cur_got, &cur_ref[..mc * hid]);
                            if ec > 1.0e-5 {
                                return Err(format!(
                                    "k_hc_pre_finish_q8 hid={hid} nout={nout} nw={use_nw} M={mc} cur_out failed: rel_l2={ec:.3e}"
                                ));
                            }
                        }
                        if nout == 8 {
                            let ep = rel_l2_f32(&post_got, &post_ref[..mc * 4]);
                            if ep > 1.0e-5 {
                                return Err(format!(
                                    "k_hc_pre_finish_q8 hid={hid} nout={nout} M={mc} post_out failed: rel_l2={ep:.3e}"
                                ));
                            }
                        }
                        let dq = dequant_q8_1_p_and_check_sum(&q_got, &d_got, mc, hid, hi)?;
                        let edq = rel_l2_f32(&dq, &cur_ref[..mc * hid]);
                        let tol = if hi == 1 { 2.0e-4 } else { 2.0e-2 };
                        if edq > tol {
                            return Err(format!(
                                "k_hc_pre_finish_q8 hid={hid} nout={nout} nw={use_nw} M={mc} hi={hi} q8 failed: rel_l2={edq:.3e}"
                            ));
                        }
                    }
                }
            }
        }
    }
    println!("  PASS k_hc_pre_finish_q8 (HID=3072+512, nout=4/8, nw=0/1, cur_opt=0/1, M=1,4,8, hi=0/1)");

    for &dim in &[HY4_D, 3072usize] {
        let m_r = 8usize;
        let mut x_r = vec![0.0f32; m_r * dim];
        let mut w_r = vec![0.0f32; dim];
        for v in &mut x_r { *v = rng.next_f32(1.5); }
        for v in &mut w_r { *v = 0.6 + rng.next_f32(0.5); }
        let d_xr = ctx.alloc_bytes(x_r.len() * 4)?;
        let d_wr = ctx.alloc_bytes(w_r.len() * 4)?;
        let d_yr = ctx.alloc_bytes(x_r.len() * 4)?;
        let d_q12_r = ctx.alloc_bytes(m_r * dim * 2)?;
        let d_ds4_r = ctx.alloc_bytes(m_r * (dim / 64) * 16)?;
        d_xr.upload_async(&x_r, stream)?;
        d_wr.upload_async(&w_r, stream)?;
        let eps = 1e-6f32;
        for &use_w in &[true, false] {
            for &fp16_r in &[0i32, 1i32] {
                let mut ref_r = vec![0.0f32; m_r * dim];
                for m in 0..m_r {
                    let row = &x_r[m * dim..(m + 1) * dim];
                    let ss: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
                    let inv = 1.0 / (ss / (dim as f64) + eps as f64).sqrt();
                    for d in 0..dim {
                        let wv = if use_w { w_r[d] as f64 } else { 1.0 };
                        let mut v = (row[d] as f64 * inv * wv) as f32;
                        if fp16_r == 1 {
                            v = fp16_to_fp32(fp32_to_fp16_bits(v));
                        }
                        ref_r[m * dim + d] = v;
                    }
                }
                for &hi in &[1i32, 0i32] {
                    let mut px = d_xr.as_device_ptr();
                    let mut pw = if use_w { d_wr.as_device_ptr() } else { 0u64 };
                    let mut py = if hi == 1 { d_yr.as_device_ptr() } else { 0u64 };
                    let mut pq = d_q12_r.as_device_ptr();
                    let mut pd = d_ds4_r.as_device_ptr();
                    let (mut d_i, mut m_i, mut eps_f, mut fp_i, mut hi_i) =
                        (dim as i32, m_r as i32, eps, fp16_r, hi);
                    // SAFETY: RMSNorm Q8 buffers cover m_r rows of dim elements.
                    unsafe {
                        let mut a: [*mut c_void; 10] = [
                            &mut px as *mut _ as *mut c_void,
                            &mut pw as *mut _ as *mut c_void,
                            &mut py as *mut _ as *mut c_void,
                            &mut pq as *mut _ as *mut c_void,
                            &mut pd as *mut _ as *mut c_void,
                            &mut d_i as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut eps_f as *mut _ as *mut c_void,
                            &mut fp_i as *mut _ as *mut c_void,
                            &mut hi_i as *mut _ as *mut c_void,
                        ];
                        f_rms_q8.launch((m_r as u32, 1, 1), (256, 1, 1), 0, stream, &mut a)?;
                    }
                    let mut q_got = vec![0u8; m_r * dim * 2];
                    let mut d_got = vec![0.0f32; m_r * (dim / 64) * 4];
                    d_q12_r.download_async(&mut q_got, stream)?;
                    d_ds4_r.download_async(&mut d_got, stream)?;
                    let mut y_got = vec![0.0f32; m_r * dim];
                    if hi == 1 {
                        d_yr.download_async(&mut y_got, stream)?;
                    }
                    stream.synchronize()?;
                    if hi == 1 {
                        let ey = rel_l2_f32(&y_got, &ref_r);
                        let tol_y = if fp16_r == 1 { 5.0e-4 } else { 1.0e-5 };
                        if ey > tol_y {
                            return Err(format!(
                                "k_rmsnorm_q8 D={dim} w={use_w} fp16={fp16_r} y_out failed: rel_l2={ey:.3e}"
                            ));
                        }
                    }
                    let dq = dequant_q8_1_p_and_check_sum(&q_got, &d_got, m_r, dim, hi)?;
                    let edq = rel_l2_f32(&dq, &ref_r);
                    let tol_dq = if hi == 1 {
                        if fp16_r == 1 { 6.0e-4 } else { 2.0e-4 }
                    } else {
                        2.0e-2
                    };
                    if edq > tol_dq {
                        return Err(format!(
                            "k_rmsnorm_q8 D={dim} w={use_w} fp16={fp16_r} hi={hi} q8 failed: rel_l2={edq:.3e}"
                        ));
                    }
                }
            }
        }
    }
    println!("  PASS k_rmsnorm_q8 (D=1536+3072, w=0/1, fp16=0/1, out_opt=0/1, hi=0/1)");

    let n_sh = 256usize;
    let k_sh = HY4_D;
    let n_sb_sh = k_sh / 256;
    let m_sh_max = 8usize;
    let mut x_sh = vec![0.0f32; m_sh_max * k_sh];
    for v in &mut x_sh { *v = rng.next_f32(1.0); }
    let d_xsh = ctx.alloc_bytes(x_sh.len() * 4)?;
    let d_q12_in = ctx.alloc_bytes(m_sh_max * k_sh * 2)?;
    let d_ds4_in = ctx.alloc_bytes(m_sh_max * (k_sh / 64) * 16)?;
    let d_q12_out = ctx.alloc_bytes(m_sh_max * n_sh * 2)?;
    let d_ds4_out = ctx.alloc_bytes(m_sh_max * (n_sh / 64) * 16)?;
    d_xsh.upload_async(&x_sh, stream)?;

    for &(gc, uc) in &[
        (SkCode::S4K, SkCode::S5K),
        (SkCode::S3K, SkCode::S6K),
        (SkCode::S8K, SkCode::S4K),
    ] {
        let wg_raw = fill_synthetic_sk_matrix(rng, gc, n_sh, k_sh);
        let wu_raw = fill_synthetic_sk_matrix(rng, uc, n_sh, k_sh);
        let d_wg_raw = ctx.alloc_bytes(wg_raw.len())?;
        let d_wu_raw = ctx.alloc_bytes(wu_raw.len())?;
        let d_wg = ctx.alloc_bytes(wg_raw.len())?;
        let d_wu = ctx.alloc_bytes(wu_raw.len())?;
        d_wg_raw.upload_async(&wg_raw, stream)?;
        d_wu_raw.upload_async(&wu_raw, stream)?;

        let (mut pgr, mut pg, mut pur, mut pu) = (
            d_wg_raw.as_device_ptr(),
            d_wg.as_device_ptr(),
            d_wu_raw.as_device_ptr(),
            d_wu.as_device_ptr(),
        );
        let (mut n_i, mut k_i, mut gcid, mut ucid) =
            (n_sh as i32, k_sh as i32, sk_code_id(gc), sk_code_id(uc));
        // SAFETY: d_wg_raw/d_wg and d_wu_raw/d_wu match n_sh x k_sh SK matrices.
        unsafe {
            let mut ag: [*mut c_void; 5] = [
                &mut pgr as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut gcid as *mut _ as *mut c_void,
            ];
            f_oop.launch(((n_sh / 8) as u32, n_sb_sh as u32, 1), (64, 1, 1), 0, stream, &mut ag)?;
            let mut au: [*mut c_void; 5] = [
                &mut pur as *mut _ as *mut c_void,
                &mut pu as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut ucid as *mut _ as *mut c_void,
            ];
            f_oop.launch(((n_sh / 8) as u32, n_sb_sh as u32, 1), (64, 1, 1), 0, stream, &mut au)?;
        }

        let g_row_b = n_sb_sh * gc.superblock_bytes();
        let u_row_b = n_sb_sh * uc.superblock_bytes();
        let mut sh_ref = vec![0.0f32; m_sh_max * n_sh];
        for m in 0..m_sh_max {
            let xm = &x_sh[m * k_sh..(m + 1) * k_sh];
            for r in 0..n_sh {
                let gv = dot_sk_f64_oracle(&wg_raw[r * g_row_b..(r + 1) * g_row_b], gc, xm);
                let uv = dot_sk_f64_oracle(&wu_raw[r * u_row_b..(r + 1) * u_row_b], uc, xm);
                sh_ref[m * n_sh + r] = ((gv / (1.0 + (-gv).exp())) * uv) as f32;
            }
        }

        for &hi in &[1i32, 0i32] {
            let mut px = d_xsh.as_device_ptr();
            let mut pq_in = d_q12_in.as_device_ptr();
            let mut pd_in = d_ds4_in.as_device_ptr();
            let (mut m_all, mut hi_i) = (m_sh_max as i32, hi);
            // SAFETY: d_xsh, d_q12_in, and d_ds4_in cover m_sh_max rows of k_sh elements.
            unsafe {
                let mut aq: [*mut c_void; 6] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pq_in as *mut _ as *mut c_void,
                    &mut pd_in as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut m_all as *mut _ as *mut c_void,
                    &mut hi_i as *mut _ as *mut c_void,
                ];
                k_quant.launch(
                    ((((k_sh / 64) + 3) / 4) as u32, m_sh_max as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut aq,
                )?;
            }
            for &mc in &[1usize, 4, 5, 8] {
                let mut pq_out = d_q12_out.as_device_ptr();
                let mut pd_out = d_ds4_out.as_device_ptr();
                let mut m_i = mc as i32;
                // SAFETY: shared MLP SoA8 buffers match N=n_sh, K=k_sh, M=mc.
                unsafe {
                    let mut ash: [*mut c_void; 12] = [
                        &mut pg as *mut _ as *mut c_void,
                        &mut pu as *mut _ as *mut c_void,
                        &mut pq_in as *mut _ as *mut c_void,
                        &mut pd_in as *mut _ as *mut c_void,
                        &mut pq_out as *mut _ as *mut c_void,
                        &mut pd_out as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut gcid as *mut _ as *mut c_void,
                        &mut ucid as *mut _ as *mut c_void,
                        &mut hi_i as *mut _ as *mut c_void,
                    ];
                    f_sh.launch(((n_sh / 64) as u32, 1, 1), (256, 1, 1), 0, stream, &mut ash)?;
                }
                let mut q_got = vec![0u8; mc * n_sh * 2];
                let mut d_got = vec![0.0f32; mc * (n_sh / 64) * 4];
                d_q12_out.download_async(&mut q_got, stream)?;
                d_ds4_out.download_async(&mut d_got, stream)?;
                stream.synchronize()?;
                let dq = dequant_q8_1_p_and_check_sum(&q_got, &d_got, mc, n_sh, hi)?;
                let err = rel_l2_f32(&dq, &sh_ref[..mc * n_sh]);
                let tol = if hi == 1 { 5.0e-4 } else { 5.0e-2 };
                if err > tol {
                    return Err(format!(
                        "k_sh_gate_up_swiglu_q8_soa8 ({gc:?},{uc:?}) M={mc} hi={hi} failed: rel_l2={err:.3e}"
                    ));
                }
            }
        }
    }
    println!("  PASS k_sh_gate_up_swiglu_q8_soa8 (S3K..S8K mixed pairs, M=1,4,5,8, hi=0/1)");
    Ok(())
}

fn self_test_w8a_mla_kvb_and_vup_dp4a(
    ctx: &CudaContext,
    stream: &CudaStream,
    mod_sk: &CudaModule,
    mod_ops: &CudaModule,
    rng: &mut ParityRng,
) -> Result<(), String> {
    let _ = mod_sk;
    let f_repack = mod_ops.function("k_repack_kvb_repacked_oop")?;
    let f_dq_rep = mod_ops.function("k_dequant_kvb_repacked_f16")?;
    let f_dq_v4 = mod_ops.function("k_dequant_sk_matrix_f16_v4")?;
    let f_prep_v2 = mod_ops.function("k_mla_prep_q_sk_v2")?;
    let f_vup_dp4a = mod_ops.function("k_mla_vup_gate_sk_dp4a")?;

    let nh = 4usize;
    let m_max = 8usize;
    let theta = 10_000.0f32;
    let pos_arr: [i32; 8] = [0, 7, 19, 42, 100, 255, 513, 1024];

    let mut q_b = vec![0.0f32; m_max * nh * 256];
    let mut ctx_h = vec![0.0f32; m_max * nh * 512];
    let mut gate_h = vec![0.0f32; m_max * nh * 256];
    for v in &mut q_b { *v = rng.next_f32(1.0); }
    for v in &mut ctx_h { *v = rng.next_f32(1.0); }
    for v in &mut gate_h { *v = rng.next_f32(2.0); }

    let d_qb = ctx.alloc_bytes(q_b.len() * 4)?;
    let d_pos = ctx.alloc_bytes(pos_arr.len() * 4)?;
    let d_qa = ctx.alloc_bytes(m_max * nh * 576 * 4)?;
    let d_ctx = ctx.alloc_bytes(ctx_h.len() * 4)?;
    let d_gate = ctx.alloc_bytes(gate_h.len() * 4)?;
    let d_out = ctx.alloc_bytes(gate_h.len() * 4)?;
    let d_q12 = ctx.alloc_bytes(m_max * nh * 256 * 2)?;
    let d_ds4 = ctx.alloc_bytes(m_max * ((nh * 256) / 64) * 16)?;
    let d_f16_rep = ctx.alloc_bytes(nh * 448 * 512 * 2)?;
    let d_f16_v4 = ctx.alloc_bytes(nh * 448 * 512 * 2)?;
    d_qb.upload_async(&q_b, stream)?;
    d_pos.upload_async(&pos_arr, stream)?;
    d_ctx.upload_async(&ctx_h, stream)?;
    d_gate.upload_async(&gate_h, stream)?;

    for &code in &[SkCode::S3K, SkCode::S4K, SkCode::S5K, SkCode::S6K, SkCode::S8K] {
        let cid = sk_code_id(code);
        let row_bytes = 2 * code.superblock_bytes();
        let kvb_raw = fill_synthetic_sk_matrix(rng, code, nh * 448, 512);
        let d_raw = ctx.alloc_bytes(kvb_raw.len())?;
        let d_rep = ctx.alloc_bytes(kvb_raw.len())?;
        d_raw.upload_async(&kvb_raw, stream)?;

        let (mut praw, mut prep, mut pf16_rep, mut pf16_v4) = (
            d_raw.as_device_ptr(),
            d_rep.as_device_ptr(),
            d_f16_rep.as_device_ptr(),
            d_f16_v4.as_device_ptr(),
        );
        let (mut nh_i, mut cid_i, mut n_kvb, mut k_kvb) =
            (nh as i32, cid, (nh * 448) as i32, 512i32);
        // SAFETY: d_raw, d_rep, d_f16_rep, and d_f16_v4 cover NH x 448 x 512 kv_b tensor.
        unsafe {
            let mut ar: [*mut c_void; 4] = [
                &mut praw as *mut _ as *mut c_void,
                &mut prep as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void,
                &mut cid_i as *mut _ as *mut c_void,
            ];
            f_repack.launch((nh as u32, 34, 1), (256, 1, 1), 0, stream, &mut ar)?;
            let mut adq: [*mut c_void; 4] = [
                &mut prep as *mut _ as *mut c_void,
                &mut pf16_rep as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void,
                &mut cid_i as *mut _ as *mut c_void,
            ];
            f_dq_rep.launch((nh as u32, 88, 1), (256, 1, 1), 0, stream, &mut adq)?;
            let mut av4: [*mut c_void; 5] = [
                &mut praw as *mut _ as *mut c_void,
                &mut pf16_v4 as *mut _ as *mut c_void,
                &mut n_kvb as *mut _ as *mut c_void,
                &mut k_kvb as *mut _ as *mut c_void,
                &mut cid_i as *mut _ as *mut c_void,
            ];
            f_dq_v4.launch((((nh * 448 * 2 + 7) / 8) as u32, 1, 1), (256, 1, 1), 0, stream, &mut av4)?;
        }
        let mut h_rep = vec![0u16; nh * 448 * 512];
        let mut h_v4 = vec![0u16; nh * 448 * 512];
        d_f16_rep.download_async(&mut h_rep, stream)?;
        d_f16_v4.download_async(&mut h_v4, stream)?;
        stream.synchronize()?;
        if h_rep != h_v4 {
            return Err(format!(
                "k_dequant_kvb_repacked_f16 != k_dequant_sk_matrix_f16_v4 for {code:?}"
            ));
        }

        let mut kvb_f32 = vec![0.0f32; nh * 448 * 512];
        for r in 0..(nh * 448) {
            dequant_sk_row(
                &kvb_raw[r * row_bytes..(r + 1) * row_bytes],
                code,
                &mut kvb_f32[r * 512..(r + 1) * 512],
            );
        }

        let mut qa_oracle = vec![0.0f32; m_max * nh * 576];
        for m in 0..m_max {
            for h in 0..nh {
                let qbh = &q_b[(m * nh + h) * 256..(m * nh + h + 1) * 256];
                let qah = &mut qa_oracle[(m * nh + h) * 576..(m * nh + h + 1) * 576];
                for c in 0..512 {
                    let mut acc = 0.0f64;
                    for i in 0..192 {
                        let wi = kvb_f32[(h * 448 + i) * 512 + c] as f64;
                        acc += (qbh[i] as f64) * wi;
                    }
                    qah[c] = acc as f32;
                }
                for i in 0..32 {
                    let freq = 1.0f64 / (theta as f64).powf((2 * i) as f64 / 64.0);
                    let ang = (pos_arr[m] as f64) * freq;
                    let (sn, cs) = ang.sin_cos();
                    let x0 = qbh[192 + 2 * i] as f64;
                    let x1 = qbh[192 + 2 * i + 1] as f64;
                    qah[512 + 2 * i] = (x0 * cs - x1 * sn) as f32;
                    qah[512 + 2 * i + 1] = (x0 * sn + x1 * cs) as f32;
                }
            }
        }

        for &mc in &[1usize, 3, 4, 5, 8] {
            for &fp16_r in &[0i32, 1i32] {
                let (mut pqb, mut ppos, mut pqa) =
                    (d_qb.as_device_ptr(), d_pos.as_device_ptr(), d_qa.as_device_ptr());
                let (mut m_i, mut th, mut fp_i) = (mc as i32, theta, fp16_r);
                // SAFETY: d_qb, d_rep, d_pos, and d_qa cover mc <= 8 x NH=4 MLA prep_q output.
                unsafe {
                    let mut a: [*mut c_void; 9] = [
                        &mut pqb as *mut _ as *mut c_void,
                        &mut prep as *mut _ as *mut c_void,
                        &mut ppos as *mut _ as *mut c_void,
                        &mut pqa as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut th as *mut _ as *mut c_void,
                        &mut fp_i as *mut _ as *mut c_void,
                        &mut cid_i as *mut _ as *mut c_void,
                    ];
                    f_prep_v2.launch((nh as u32, 8, 1), (256, 1, 1), 0, stream, &mut a)?;
                }
                let mut got = vec![0.0f32; mc * nh * 576];
                d_qa.download_async(&mut got, stream)?;
                stream.synchronize()?;
                let expected: Vec<f32> = if fp16_r == 1 {
                    qa_oracle[..mc * nh * 576]
                        .iter()
                        .map(|&v| fp16_to_fp32(fp32_to_fp16_bits(v)))
                        .collect()
                } else {
                    qa_oracle[..mc * nh * 576].to_vec()
                };
                let err = rel_l2_f32(&got, &expected);
                let tol = if fp16_r == 1 { 5.0e-4 } else { 2.0e-5 };
                if err > tol {
                    return Err(format!(
                        "k_mla_prep_q_sk_v2 {code:?} M={mc} fp16={fp16_r} failed: rel_l2={err:.3e}"
                    ));
                }
            }
        }

        let mut vup_oracle = vec![0.0f32; m_max * nh * 256];
        for m in 0..m_max {
            for h in 0..nh {
                let cm = &ctx_h[(m * nh + h) * 512..(m * nh + h + 1) * 512];
                for j in 0..256 {
                    let r = h * 448 + 192 + j;
                    let gi = (m * nh + h) * 256 + j;
                    let sig = 1.0f64 / (1.0f64 + (-(gate_h[gi] as f64)).exp());
                    vup_oracle[gi] =
                        (dot_sk_f64_oracle(&kvb_raw[r * row_bytes..(r + 1) * row_bytes], code, cm) * sig)
                            as f32;
                }
            }
        }

        for &(is_soa8, pkvb_ptr) in &[(0i32, d_raw.as_device_ptr()), (1i32, d_rep.as_device_ptr())] {
            for &mc in &[1usize, 4, 8] {
                for &hi_in in &[1i32, 0i32] {
                    for &fp16_r in &[0i32, 1i32] {
                        let (mut pctx, mut pkvb, mut pgate) =
                            (d_ctx.as_device_ptr(), pkvb_ptr, d_gate.as_device_ptr());
                        let mut pout = if hi_in == 1 { d_out.as_device_ptr() } else { 0u64 };
                        let mut pq = d_q12.as_device_ptr();
                        let mut pd = d_ds4.as_device_ptr();
                        let (mut m_i, mut fp_i, mut soa_i, mut hi_in_i, mut hi_out_i) =
                            (mc as i32, fp16_r, is_soa8, hi_in, 1i32);
                        // SAFETY: MLA vup_gate dp4a buffers cover NH=4, mc<=8, and fused Q8 output.
                        unsafe {
                            let mut a: [*mut c_void; 13] = [
                                &mut pctx as *mut _ as *mut c_void,
                                &mut pkvb as *mut _ as *mut c_void,
                                &mut pgate as *mut _ as *mut c_void,
                                &mut pout as *mut _ as *mut c_void,
                                &mut pq as *mut _ as *mut c_void,
                                &mut pd as *mut _ as *mut c_void,
                                &mut nh_i as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                                &mut fp_i as *mut _ as *mut c_void,
                                &mut cid_i as *mut _ as *mut c_void,
                                &mut soa_i as *mut _ as *mut c_void,
                                &mut hi_in_i as *mut _ as *mut c_void,
                                &mut hi_out_i as *mut _ as *mut c_void,
                            ];
                            f_vup_dp4a.launch((4, nh as u32, 1), (256, 1, 1), 0, stream, &mut a)?;
                        }
                        let mut q_got = vec![0u8; mc * nh * 256 * 2];
                        let mut d_got = vec![0.0f32; mc * ((nh * 256) / 64) * 4];
                        d_q12.download_async(&mut q_got, stream)?;
                        d_ds4.download_async(&mut d_got, stream)?;
                        let mut o_got = vec![0.0f32; mc * nh * 256];
                        if hi_in == 1 {
                            d_out.download_async(&mut o_got, stream)?;
                        }
                        stream.synchronize()?;
                        let expected: Vec<f32> = if fp16_r == 1 {
                            vup_oracle[..mc * nh * 256]
                                .iter()
                                .map(|&v| fp16_to_fp32(fp32_to_fp16_bits(v)))
                                .collect()
                        } else {
                            vup_oracle[..mc * nh * 256].to_vec()
                        };
                        let tol = if hi_in == 1 {
                            if fp16_r == 1 { 8.0e-4 } else { 4.0e-4 }
                        } else {
                            4.0e-2
                        };
                        if hi_in == 1 {
                            let eo = rel_l2_f32(&o_got, &expected);
                            if eo > tol {
                                return Err(format!(
                                    "k_mla_vup_gate_sk_dp4a {code:?} soa8={is_soa8} M={mc} fp16={fp16_r} o_out failed: rel_l2={eo:.3e}"
                                ));
                            }
                        }
                        let dq = dequant_q8_1_p_and_check_sum(&q_got, &d_got, mc, nh * 256, 1)?;
                        let edq = rel_l2_f32(&dq, &expected);
                        if edq > tol + 2.0e-4 {
                            return Err(format!(
                                "k_mla_vup_gate_sk_dp4a {code:?} soa8={is_soa8} M={mc} hi_in={hi_in} fp16={fp16_r} q8 failed: rel_l2={edq:.3e}"
                            ));
                        }
                    }
                }
            }
        }
    }

    {
        let mut kvb_f32 = vec![0.0f32; nh * 448 * 512];
        for v in &mut kvb_f32 { *v = rng.next_f32(0.5); }
        let d_kvb_f32 = ctx.alloc_bytes(kvb_f32.len() * 4)?;
        d_kvb_f32.upload_async(&kvb_f32, stream)?;
        let mut vup_ref = vec![0.0f32; 4 * nh * 256];
        for m in 0..4 {
            for h in 0..nh {
                let cm = &ctx_h[(m * nh + h) * 512..(m * nh + h + 1) * 512];
                for j in 0..256 {
                    let wr = &kvb_f32[(h * 448 + 192 + j) * 512..(h * 448 + 192 + j + 1) * 512];
                    let acc: f64 = wr.iter().zip(cm.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
                    let gi = (m * nh + h) * 256 + j;
                    vup_ref[gi] = (acc / (1.0 + (-(gate_h[gi] as f64)).exp())) as f32;
                }
            }
        }
        let (mut pctx, mut pkvb, mut pgate, mut pout, mut pq, mut pd) = (
            d_ctx.as_device_ptr(),
            d_kvb_f32.as_device_ptr(),
            d_gate.as_device_ptr(),
            d_out.as_device_ptr(),
            d_q12.as_device_ptr(),
            d_ds4.as_device_ptr(),
        );
        let (mut nh_i, mut m_i, mut fp_i, mut cid_i, mut soa_i, mut hi_in_i, mut hi_out_i) =
            (nh as i32, 4i32, 0i32, 0i32, 0i32, 1i32, 1i32);
        // SAFETY: FP32 kv_b buffer matches NH=4, M=4 layout for code_id=0 path.
        unsafe {
            let mut a: [*mut c_void; 13] = [
                &mut pctx as *mut _ as *mut c_void,
                &mut pkvb as *mut _ as *mut c_void,
                &mut pgate as *mut _ as *mut c_void,
                &mut pout as *mut _ as *mut c_void,
                &mut pq as *mut _ as *mut c_void,
                &mut pd as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut fp_i as *mut _ as *mut c_void,
                &mut cid_i as *mut _ as *mut c_void,
                &mut soa_i as *mut _ as *mut c_void,
                &mut hi_in_i as *mut _ as *mut c_void,
                &mut hi_out_i as *mut _ as *mut c_void,
            ];
            f_vup_dp4a.launch((4, nh as u32, 1), (256, 1, 1), 0, stream, &mut a)?;
        }
        let mut o_got = vec![0.0f32; 4 * nh * 256];
        d_out.download_async(&mut o_got, stream)?;
        stream.synchronize()?;
        let err = rel_l2_f32(&o_got, &vup_ref);
        if err > 2.0e-5 {
            return Err(format!("k_mla_vup_gate_sk_dp4a cid=0 failed: rel_l2={err:.3e}"));
        }
    }

    println!(
        "  PASS k_repack_kvb_repacked_oop + k_dequant_kvb_repacked_f16 (bit-exact) + k_mla_prep_q_sk_v2 + k_mla_vup_gate_sk_dp4a (cid=0,3..8, AoS+SoA8, fused Q8)"
    );
    Ok(())
}

fn self_test_w8a_mla_tc_attn_and_fa2(
    ctx: &CudaContext,
    stream: &CudaStream,
    mod_ops: &CudaModule,
    rng: &mut ParityRng,
) -> Result<(), String> {
    let f_split = mod_ops.function("k_mla_paged_attn_tc_split")?;
    let f_red = mod_ops.function("k_mla_paged_attn_tc_reduce")?;
    let f_dfly = mod_ops.function("k_dfly_paged_attn_tc_split")?;
    let f_fa2 = mod_ops.function("k_mla_prefill_fa2_tc")?;

    let nh = 20usize;
    let block_size = 16usize;
    let n_phys_blocks = 12usize;
    let total_slots = n_phys_blocks * block_size;

    let mut sinks = vec![0.0f32; nh];
    for v in &mut sinks { *v = rng.next_f32(1.5); }
    let d_sinks = ctx.alloc_bytes(sinks.len() * 4)?;
    d_sinks.upload_async(&sinks, stream)?;

    let mut kv_f16_bytes = vec![0u8; total_slots * 1152];
    let mut kv_q8_bytes = vec![0u8; total_slots * 656];
    let mut kv_f16_ref = vec![vec![0.0f64; 576]; total_slots];
    let mut kv_q8_ref = vec![vec![0.0f64; 576]; total_slots];
    for slot in 0..total_slots {
        let f16_sl = &mut kv_f16_bytes[slot * 1152..(slot + 1) * 1152];
        let q8_sl = &mut kv_q8_bytes[slot * 656..(slot + 1) * 656];
        for g in 0..8 {
            let sc_bits = fp32_to_fp16_bits(0.01 + (rng.next_u64() % 30) as f32 * 0.002);
            let sc = fp16_to_fp32(sc_bits) as f64;
            q8_sl[512 + g * 2..512 + g * 2 + 2].copy_from_slice(&sc_bits.to_le_bytes());
            for j in 0..64 {
                let d = g * 64 + j;
                let vf = rng.next_f32(1.2);
                let hb = fp32_to_fp16_bits(vf);
                f16_sl[d * 2..d * 2 + 2].copy_from_slice(&hb.to_le_bytes());
                kv_f16_ref[slot][d] = fp16_to_fp32(hb) as f64;

                let qi = ((rng.next_u64() % 241) as i32 - 120) as i8;
                q8_sl[d] = qi as u8;
                kv_q8_ref[slot][d] = (qi as f64) * sc;
            }
        }
        for j in 0..64 {
            let hb = fp32_to_fp16_bits(rng.next_f32(1.0));
            let fv = fp16_to_fp32(hb) as f64;
            f16_sl[1024 + j * 2..1024 + j * 2 + 2].copy_from_slice(&hb.to_le_bytes());
            q8_sl[528 + j * 2..528 + j * 2 + 2].copy_from_slice(&hb.to_le_bytes());
            kv_f16_ref[slot][512 + j] = fv;
            kv_q8_ref[slot][512 + j] = fv;
        }
    }
    let d_kv_f16 = ctx.alloc_bytes(kv_f16_bytes.len())?;
    let d_kv_q8 = ctx.alloc_bytes(kv_q8_bytes.len())?;
    d_kv_f16.upload_async(&kv_f16_bytes, stream)?;
    d_kv_q8.upload_async(&kv_q8_bytes, stream)?;

    let m_dec = 3usize;
    let max_blocks = 4usize;
    let bt_paged: [i32; 12] = [
        7, 2, 10, 4,
        11, 5, 1, 8,
        9, 0, 6, 3,
    ];
    let seq_lens_paged: [i32; 3] = [1, 13, 45];
    let mut qa_dec = vec![0.0f32; m_dec * nh * 576];
    for v in &mut qa_dec { *v = rng.next_f32(1.0); }
    let d_qa_dec = ctx.alloc_bytes(qa_dec.len() * 4)?;
    let d_bt_paged = ctx.alloc_bytes(bt_paged.len() * 4)?;
    let d_sl_paged = ctx.alloc_bytes(seq_lens_paged.len() * 4)?;
    let d_out_dec = ctx.alloc_bytes(m_dec * nh * 512 * 4)?;
    let max_splits = 4usize;
    let d_pacc = ctx.alloc_bytes(m_dec * nh * max_splits * 512 * 4)?;
    let d_pm = ctx.alloc_bytes(m_dec * nh * max_splits * 4)?;
    let d_pl = ctx.alloc_bytes(m_dec * nh * max_splits * 4)?;
    d_qa_dec.upload_async(&qa_dec, stream)?;
    d_bt_paged.upload_async(&bt_paged, stream)?;
    d_sl_paged.upload_async(&seq_lens_paged, stream)?;

    for &(kv_q8, cache_ptr, kv_ref) in &[
        (0i32, d_kv_f16.as_device_ptr(), &kv_f16_ref),
        (1i32, d_kv_q8.as_device_ptr(), &kv_q8_ref),
    ] {
        let mut oracle_dec = vec![0.0f32; m_dec * nh * 512];
        for m in 0..m_dec {
            let slen = seq_lens_paged[m] as usize;
            let mut rows: Vec<&[f64]> = Vec::with_capacity(slen);
            for kp in 0..slen {
                let blk = bt_paged[m * max_blocks + kp / block_size] as usize;
                let slot = blk * block_size + (kp % block_size);
                rows.push(&kv_ref[slot]);
            }
            for h in 0..nh {
                let qrow = &qa_dec[(m * nh + h) * 576..(m * nh + h + 1) * 576];
                let o = oracle_mla_attn_row_f64(qrow, &rows, sinks[h]);
                for d in 0..512 {
                    oracle_dec[(m * nh + h) * 512 + d] = o[d] as f32;
                }
            }
        }
        for &split_kv in &[1usize, 4usize] {
            for &fp16_r in &[0i32, 1i32] {
                let (mut pqa, mut pcache, mut psinks, mut pout) = (
                    d_qa_dec.as_device_ptr(),
                    cache_ptr,
                    d_sinks.as_device_ptr(),
                    d_out_dec.as_device_ptr(),
                );
                let (mut ppacc, mut ppm, mut ppl) = if split_kv > 1 {
                    (d_pacc.as_device_ptr(), d_pm.as_device_ptr(), d_pl.as_device_ptr())
                } else {
                    (0u64, 0u64, 0u64)
                };
                let (mut pbt, mut psl) = (d_bt_paged.as_device_ptr(), d_sl_paged.as_device_ptr());
                let (mut mb_i, mut bs_i, mut is_swa_i, mut win_i, mut q8_i, mut fp_i, mut nh_i, mut m_i, mut skv_i) = (
                    max_blocks as i32,
                    block_size as i32,
                    0i32,
                    0i32,
                    kv_q8,
                    fp16_r,
                    nh as i32,
                    m_dec as i32,
                    split_kv as i32,
                );
                // SAFETY: paged MLA TC split/reduce buffers match NH=20, M=3, split_kv<=4.
                unsafe {
                    let mut a_sp: [*mut c_void; 18] = [
                        &mut pqa as *mut _ as *mut c_void,
                        &mut pcache as *mut _ as *mut c_void,
                        &mut psinks as *mut _ as *mut c_void,
                        &mut pout as *mut _ as *mut c_void,
                        &mut ppacc as *mut _ as *mut c_void,
                        &mut ppm as *mut _ as *mut c_void,
                        &mut ppl as *mut _ as *mut c_void,
                        &mut pbt as *mut _ as *mut c_void,
                        &mut psl as *mut _ as *mut c_void,
                        &mut mb_i as *mut _ as *mut c_void,
                        &mut bs_i as *mut _ as *mut c_void,
                        &mut is_swa_i as *mut _ as *mut c_void,
                        &mut win_i as *mut _ as *mut c_void,
                        &mut q8_i as *mut _ as *mut c_void,
                        &mut fp_i as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut skv_i as *mut _ as *mut c_void,
                    ];
                    f_split.launch(
                        (((nh + 15) / 16) as u32, split_kv as u32, m_dec as u32),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut a_sp,
                    )?;
                    if split_kv > 1 {
                        let mut a_rd: [*mut c_void; 8] = [
                            &mut ppacc as *mut _ as *mut c_void,
                            &mut ppm as *mut _ as *mut c_void,
                            &mut ppl as *mut _ as *mut c_void,
                            &mut pout as *mut _ as *mut c_void,
                            &mut nh_i as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut skv_i as *mut _ as *mut c_void,
                            &mut fp_i as *mut _ as *mut c_void,
                        ];
                        f_red.launch((nh as u32, m_dec as u32, 1), (256, 1, 1), 0, stream, &mut a_rd)?;
                    }
                }
                let mut got = vec![0.0f32; m_dec * nh * 512];
                d_out_dec.download_async(&mut got, stream)?;
                stream.synchronize()?;
                let err = rel_l2_f32(&got, &oracle_dec);
                if err > 3.0e-3 {
                    return Err(format!(
                        "k_mla_paged_attn_tc (paged) kv_q8={kv_q8} split={split_kv} fp16={fp16_r} failed: rel_l2={err:.3e}"
                    ));
                }
            }
        }

        let window = 16usize;
        let bt_swa: [i32; 12] = [1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0];
        let sl_swa: [i32; 3] = [5, 16, 29];
        let d_bt_swa = ctx.alloc_bytes(bt_swa.len() * 4)?;
        let d_sl_swa = ctx.alloc_bytes(sl_swa.len() * 4)?;
        d_bt_swa.upload_async(&bt_swa, stream)?;
        d_sl_swa.upload_async(&sl_swa, stream)?;
        let mut oracle_swa = vec![0.0f32; m_dec * nh * 512];
        for m in 0..m_dec {
            let pos = (sl_swa[m] - 1) as usize;
            let lo = (pos + 1).saturating_sub(window);
            let ring = bt_swa[m * max_blocks] as usize;
            let mut rows: Vec<&[f64]> = Vec::new();
            for kp in lo..=pos {
                rows.push(&kv_ref[ring * window + (kp % window)]);
            }
            for h in 0..nh {
                let qrow = &qa_dec[(m * nh + h) * 576..(m * nh + h + 1) * 576];
                let o = oracle_mla_attn_row_f64(qrow, &rows, sinks[h]);
                for d in 0..512 {
                    oracle_swa[(m * nh + h) * 512 + d] = o[d] as f32;
                }
            }
        }
        for &split_kv in &[1usize, 2usize] {
            let (mut pqa, mut pcache, mut psinks, mut pout) = (
                d_qa_dec.as_device_ptr(),
                cache_ptr,
                d_sinks.as_device_ptr(),
                d_out_dec.as_device_ptr(),
            );
            let (mut ppacc, mut ppm, mut ppl) = if split_kv > 1 {
                (d_pacc.as_device_ptr(), d_pm.as_device_ptr(), d_pl.as_device_ptr())
            } else {
                (0u64, 0u64, 0u64)
            };
            let (mut pbt, mut psl) = (d_bt_swa.as_device_ptr(), d_sl_swa.as_device_ptr());
            let (mut mb_i, mut bs_i, mut is_swa_i, mut win_i, mut q8_i, mut fp_i, mut nh_i, mut m_i, mut skv_i) = (
                max_blocks as i32,
                block_size as i32,
                1i32,
                window as i32,
                kv_q8,
                0i32,
                nh as i32,
                m_dec as i32,
                split_kv as i32,
            );
            // SAFETY: SWA MLA TC split/reduce buffers match NH=20, M=3, window=16.
            unsafe {
                let mut a_sp: [*mut c_void; 18] = [
                    &mut pqa as *mut _ as *mut c_void,
                    &mut pcache as *mut _ as *mut c_void,
                    &mut psinks as *mut _ as *mut c_void,
                    &mut pout as *mut _ as *mut c_void,
                    &mut ppacc as *mut _ as *mut c_void,
                    &mut ppm as *mut _ as *mut c_void,
                    &mut ppl as *mut _ as *mut c_void,
                    &mut pbt as *mut _ as *mut c_void,
                    &mut psl as *mut _ as *mut c_void,
                    &mut mb_i as *mut _ as *mut c_void,
                    &mut bs_i as *mut _ as *mut c_void,
                    &mut is_swa_i as *mut _ as *mut c_void,
                    &mut win_i as *mut _ as *mut c_void,
                    &mut q8_i as *mut _ as *mut c_void,
                    &mut fp_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut skv_i as *mut _ as *mut c_void,
                ];
                f_split.launch(
                    (((nh + 15) / 16) as u32, split_kv as u32, m_dec as u32),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut a_sp,
                )?;
                if split_kv > 1 {
                    let mut a_rd: [*mut c_void; 8] = [
                        &mut ppacc as *mut _ as *mut c_void,
                        &mut ppm as *mut _ as *mut c_void,
                        &mut ppl as *mut _ as *mut c_void,
                        &mut pout as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut skv_i as *mut _ as *mut c_void,
                        &mut fp_i as *mut _ as *mut c_void,
                    ];
                    f_red.launch((nh as u32, m_dec as u32, 1), (256, 1, 1), 0, stream, &mut a_rd)?;
                }
            }
            let mut got = vec![0.0f32; m_dec * nh * 512];
            d_out_dec.download_async(&mut got, stream)?;
            stream.synchronize()?;
            let err = rel_l2_f32(&got, &oracle_swa);
            if err > 3.0e-3 {
                return Err(format!(
                    "k_mla_paged_attn_tc (SWA ring) kv_q8={kv_q8} split={split_kv} failed: rel_l2={err:.3e}"
                ));
            }
        }
    }
    println!("  PASS k_mla_paged_attn_tc_{{split,reduce}} (paged + SWA ring, NH=20, split=1/2/4 incl. empty splits, kv_q8=0/1)");

    {
        let b_dfly = 4usize;
        let anchor_pos = 19usize;
        let bt_dfly: [i32; 4] = [6, 1, 9, 4];
        let mut qa_dfly = vec![0.0f32; b_dfly * nh * 576];
        for v in &mut qa_dfly { *v = rng.next_f32(1.0); }
        let d_qa_dfly = ctx.alloc_bytes(qa_dfly.len() * 4)?;
        let d_bt_dfly = ctx.alloc_bytes(bt_dfly.len() * 4)?;
        let d_anchor = ctx.alloc_bytes(4)?;
        let d_out_dfly = ctx.alloc_bytes(b_dfly * nh * 512 * 4)?;
        let d_pacc_d = ctx.alloc_bytes(b_dfly * nh * max_splits * 512 * 4)?;
        let d_pm_d = ctx.alloc_bytes(b_dfly * nh * max_splits * 4)?;
        let d_pl_d = ctx.alloc_bytes(b_dfly * nh * max_splits * 4)?;
        d_qa_dfly.upload_async(&qa_dfly, stream)?;
        d_bt_dfly.upload_async(&bt_dfly, stream)?;
        d_anchor.upload_async(&[anchor_pos as i32], stream)?;

        let draft_slot_base = 11 * block_size;
        for &(kv_q8, cache_ptr, slot_b, kv_ref) in &[
            (0i32, d_kv_f16.as_device_ptr(), 1152usize, &kv_f16_ref),
            (1i32, d_kv_q8.as_device_ptr(), 656usize, &kv_q8_ref),
        ] {
            let mut oracle_d = vec![0.0f32; b_dfly * nh * 512];
            for m in 0..b_dfly {
                let pos = anchor_pos + m;
                let mut rows: Vec<&[f64]> = Vec::with_capacity(pos + 1);
                for kp in 0..=pos {
                    let slot = if kp < anchor_pos {
                        (bt_dfly[kp / block_size] as usize) * block_size + (kp % block_size)
                    } else {
                        draft_slot_base + (kp - anchor_pos)
                    };
                    rows.push(&kv_ref[slot]);
                }
                for h in 0..nh {
                    let qrow = &qa_dfly[(m * nh + h) * 576..(m * nh + h + 1) * 576];
                    let o = oracle_mla_attn_row_f64(qrow, &rows, sinks[h]);
                    for d in 0..512 {
                        oracle_d[(m * nh + h) * 512 + d] = o[d] as f32;
                    }
                }
            }
            for &split_kv in &[1usize, 4usize] {
                let mut pqa = d_qa_dfly.as_device_ptr();
                let mut ptgt = cache_ptr;
                let mut pdft = cache_ptr + (draft_slot_base * slot_b) as u64;
                let mut psinks = d_sinks.as_device_ptr();
                let mut pout = d_out_dfly.as_device_ptr();
                let (mut ppacc, mut ppm, mut ppl) = if split_kv > 1 {
                    (d_pacc_d.as_device_ptr(), d_pm_d.as_device_ptr(), d_pl_d.as_device_ptr())
                } else {
                    (0u64, 0u64, 0u64)
                };
                let (mut pbt, mut panc) = (d_bt_dfly.as_device_ptr(), d_anchor.as_device_ptr());
                let (mut bs_i, mut q8_i, mut fp_i, mut nh_i, mut b_i, mut skv_i) =
                    (block_size as i32, kv_q8, 0i32, nh as i32, b_dfly as i32, split_kv as i32);
                // SAFETY: dfly TC split/reduce buffers match target paged + draft linear layout.
                unsafe {
                    let mut a_sp: [*mut c_void; 16] = [
                        &mut pqa as *mut _ as *mut c_void,
                        &mut ptgt as *mut _ as *mut c_void,
                        &mut pdft as *mut _ as *mut c_void,
                        &mut psinks as *mut _ as *mut c_void,
                        &mut pout as *mut _ as *mut c_void,
                        &mut ppacc as *mut _ as *mut c_void,
                        &mut ppm as *mut _ as *mut c_void,
                        &mut ppl as *mut _ as *mut c_void,
                        &mut pbt as *mut _ as *mut c_void,
                        &mut bs_i as *mut _ as *mut c_void,
                        &mut panc as *mut _ as *mut c_void,
                        &mut q8_i as *mut _ as *mut c_void,
                        &mut fp_i as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut b_i as *mut _ as *mut c_void,
                        &mut skv_i as *mut _ as *mut c_void,
                    ];
                    f_dfly.launch(
                        (((nh + 15) / 16) as u32, split_kv as u32, b_dfly as u32),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut a_sp,
                    )?;
                    if split_kv > 1 {
                        let mut a_rd: [*mut c_void; 8] = [
                            &mut ppacc as *mut _ as *mut c_void,
                            &mut ppm as *mut _ as *mut c_void,
                            &mut ppl as *mut _ as *mut c_void,
                            &mut pout as *mut _ as *mut c_void,
                            &mut nh_i as *mut _ as *mut c_void,
                            &mut b_i as *mut _ as *mut c_void,
                            &mut skv_i as *mut _ as *mut c_void,
                            &mut fp_i as *mut _ as *mut c_void,
                        ];
                        f_red.launch((nh as u32, b_dfly as u32, 1), (256, 1, 1), 0, stream, &mut a_rd)?;
                    }
                }
                let mut got = vec![0.0f32; b_dfly * nh * 512];
                d_out_dfly.download_async(&mut got, stream)?;
                stream.synchronize()?;
                let err = rel_l2_f32(&got, &oracle_d);
                if err > 3.0e-3 {
                    return Err(format!(
                        "k_dfly_paged_attn_tc_split kv_q8={kv_q8} split={split_kv} failed: rel_l2={err:.3e}"
                    ));
                }
            }
        }
        println!("  PASS k_dfly_paged_attn_tc_split (NH=20, B=4, anchor=19, split=1/4, kv_q8=0/1)");
    }

    {
        let m_fa = 9usize;
        let mut q_hm_f32 = vec![0.0f32; nh * m_fa * 576];
        let mut q_hm_f16 = vec![0u16; nh * m_fa * 576];
        for i in 0..q_hm_f32.len() {
            let hb = fp32_to_fp16_bits(rng.next_f32(1.0));
            q_hm_f16[i] = hb;
            q_hm_f32[i] = fp16_to_fp32(hb);
        }
        let d_q_hm = ctx.alloc_bytes(q_hm_f16.len() * 2)?;
        let d_ctx_fa = ctx.alloc_bytes(m_fa * nh * 512 * 2)?;
        d_q_hm.upload_async(&q_hm_f16, stream)?;
        let bt_fa: [i32; 4] = [8, 3, 10, 5];
        let d_bt_fa = ctx.alloc_bytes(bt_fa.len() * 4)?;
        d_bt_fa.upload_async(&bt_fa, stream)?;

        let stage_slot_base = 9 * block_size;
        for &(kv_q8, cache_ptr, slot_b, kv_ref) in &[
            (0i32, d_kv_f16.as_device_ptr(), 1152usize, &kv_f16_ref),
            (1i32, d_kv_q8.as_device_ptr(), 656usize, &kv_q8_ref),
        ] {
            let p0_paged = 10usize;
            let mut oracle_p = vec![0.0f32; m_fa * nh * 512];
            for m in 0..m_fa {
                let pos = p0_paged + m;
                let mut rows: Vec<&[f64]> = Vec::with_capacity(pos + 1);
                for kp in 0..=pos {
                    let slot = (bt_fa[kp / block_size] as usize) * block_size + (kp % block_size);
                    rows.push(&kv_ref[slot]);
                }
                for h in 0..nh {
                    let qrow = &q_hm_f32[(h * m_fa + m) * 576..(h * m_fa + m + 1) * 576];
                    let o = oracle_mla_attn_row_f64(qrow, &rows, sinks[h]);
                    for d in 0..512 {
                        oracle_p[(m * nh + h) * 512 + d] = o[d] as f32;
                    }
                }
            }
            let (mut pq, mut pcache, mut pstage, mut psinks, mut pout, mut pbt) = (
                d_q_hm.as_device_ptr(),
                cache_ptr,
                0u64,
                d_sinks.as_device_ptr(),
                d_ctx_fa.as_device_ptr(),
                d_bt_fa.as_device_ptr(),
            );
            let (mut p0_i, mut sp0_i, mut ring_i, mut bs_i, mut swa_i, mut win_i, mut q8_i, mut fp_i, mut nh_i, mut m_i) = (
                p0_paged as i32,
                0i32,
                0i32,
                block_size as i32,
                0i32,
                0i32,
                kv_q8,
                1i32,
                nh as i32,
                m_fa as i32,
            );
            // SAFETY: FA2 TC paged buffers cover [NH, M, 576] q_f16_hm and [M, NH, 512] ctx_f16_out.
            unsafe {
                let mut a: [*mut c_void; 16] = [
                    &mut pq as *mut _ as *mut c_void,
                    &mut pcache as *mut _ as *mut c_void,
                    &mut pstage as *mut _ as *mut c_void,
                    &mut psinks as *mut _ as *mut c_void,
                    &mut pout as *mut _ as *mut c_void,
                    &mut pbt as *mut _ as *mut c_void,
                    &mut p0_i as *mut _ as *mut c_void,
                    &mut sp0_i as *mut _ as *mut c_void,
                    &mut ring_i as *mut _ as *mut c_void,
                    &mut bs_i as *mut _ as *mut c_void,
                    &mut swa_i as *mut _ as *mut c_void,
                    &mut win_i as *mut _ as *mut c_void,
                    &mut q8_i as *mut _ as *mut c_void,
                    &mut fp_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                ];
                f_fa2.launch((((nh + 15) / 16) as u32, m_fa as u32, 1), (256, 1, 1), 0, stream, &mut a)?;
            }
            let mut got_u16 = vec![0u16; m_fa * nh * 512];
            d_ctx_fa.download_async(&mut got_u16, stream)?;
            stream.synchronize()?;
            let got_f32: Vec<f32> = got_u16.iter().map(|&b| fp16_to_fp32(b)).collect();
            let err_p = rel_l2_f32(&got_f32, &oracle_p);
            if err_p > 3.0e-3 {
                return Err(format!(
                    "k_mla_prefill_fa2_tc (paged) kv_q8={kv_q8} failed: rel_l2={err_p:.3e}"
                ));
            }

            let window = 16usize;
            let swa_ring = 1usize;
            let p0_swa = 18usize;
            let mut oracle_s = vec![0.0f32; m_fa * nh * 512];
            for m in 0..m_fa {
                let pos = p0_swa + m;
                let lo = (pos + 1).saturating_sub(window);
                let mut rows: Vec<&[f64]> = Vec::new();
                for kp in lo..=pos {
                    let slot = if kp >= p0_swa {
                        stage_slot_base + (kp - p0_swa)
                    } else {
                        swa_ring * window + (kp % window)
                    };
                    rows.push(&kv_ref[slot]);
                }
                for h in 0..nh {
                    let qrow = &q_hm_f32[(h * m_fa + m) * 576..(h * m_fa + m + 1) * 576];
                    let o = oracle_mla_attn_row_f64(qrow, &rows, sinks[h]);
                    for d in 0..512 {
                        oracle_s[(m * nh + h) * 512 + d] = o[d] as f32;
                    }
                }
            }
            pstage = cache_ptr + (stage_slot_base * slot_b) as u64;
            p0_i = p0_swa as i32;
            sp0_i = p0_swa as i32;
            ring_i = swa_ring as i32;
            swa_i = 1i32;
            win_i = window as i32;
            // SAFETY: FA2 TC SWA staged buffers cover ring cache + stage_opt[0..m_fa].
            unsafe {
                let mut a: [*mut c_void; 16] = [
                    &mut pq as *mut _ as *mut c_void,
                    &mut pcache as *mut _ as *mut c_void,
                    &mut pstage as *mut _ as *mut c_void,
                    &mut psinks as *mut _ as *mut c_void,
                    &mut pout as *mut _ as *mut c_void,
                    &mut pbt as *mut _ as *mut c_void,
                    &mut p0_i as *mut _ as *mut c_void,
                    &mut sp0_i as *mut _ as *mut c_void,
                    &mut ring_i as *mut _ as *mut c_void,
                    &mut bs_i as *mut _ as *mut c_void,
                    &mut swa_i as *mut _ as *mut c_void,
                    &mut win_i as *mut _ as *mut c_void,
                    &mut q8_i as *mut _ as *mut c_void,
                    &mut fp_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                ];
                f_fa2.launch((((nh + 15) / 16) as u32, m_fa as u32, 1), (256, 1, 1), 0, stream, &mut a)?;
            }
            d_ctx_fa.download_async(&mut got_u16, stream)?;
            stream.synchronize()?;
            let got_f32_s: Vec<f32> = got_u16.iter().map(|&b| fp16_to_fp32(b)).collect();
            let err_s = rel_l2_f32(&got_f32_s, &oracle_s);
            if err_s > 3.0e-3 {
                return Err(format!(
                    "k_mla_prefill_fa2_tc (SWA staged ring-wrap) kv_q8={kv_q8} failed: rel_l2={err_s:.3e}"
                ));
            }
        }
        println!("  PASS k_mla_prefill_fa2_tc (paged + SWA staged ring-wrap, NH=20, M=9, kv_q8=0/1)");
    }
    Ok(())
}

fn self_test_w8a_dfly_topn_cand_and_compact(
    ctx: &CudaContext,
    stream: &CudaStream,
    mod_sk: &CudaModule,
    mod_ops: &CudaModule,
    rng: &mut ParityRng,
) -> Result<(), String> {
    let f_hist = mod_ops.function("k_dfly_topn_v2_hist")?;
    let f_pref = mod_ops.function("k_dfly_topn_v2_prefix")?;
    let f_gath = mod_ops.function("k_dfly_topn_v2_gather")?;
    let f_fin = mod_ops.function("k_dfly_topn_v2_finish")?;
    let f_cand = mod_ops.function("k_dfly_cand_score_dp4a")?;
    let f_oop = mod_sk.function("k_repack_sk_soa8_oop")?;
    let f_max_p = mod_ops.function("k_hy4_logits_max_part")?;
    let f_max_f = mod_ops.function("k_hy4_logits_max_finish")?;
    let f_filt = mod_ops.function("k_hy4_logits_compact_filter")?;

    let topn_cases: [(usize, usize, usize, usize, usize, &str); 3] = [
        (16384, 3, 256, 16, 4096, "v4_normal"),
        (4099, 2, 128, 12, 1024, "scalar_odd_v"),
        (8192, 2, 200, 16, 32, "eq_overflow_ties_nan"),
    ];
    for &(v_len, k_rows, n_top, n_parts, eq_cap, label) in &topn_cases {
        let mut logits = vec![0.0f32; k_rows * v_len];
        for r in 0..k_rows {
            for i in 0..v_len {
                logits[r * v_len + i] = rng.next_f32(8.0);
            }
            if label == "eq_overflow_ties_nan" {
                for i in 0..400 {
                    logits[r * v_len + i * 17 % v_len] = 10.0 + (i % 5) as f32 * 1e-4;
                }
                logits[r * v_len + 3] = f32::NAN;
                logits[r * v_len + 11] = f32::NEG_INFINITY;
                logits[r * v_len + 19] = 12.0;
            } else if r == 1 {
                for i in 0..n_top {
                    logits[r * v_len + (i * 13) % v_len] = 20.0 + (i as f32) * 0.01;
                }
            }
        }
        let d_lg = ctx.alloc_bytes(logits.len() * 4)?;
        let d_hist = ctx.alloc_bytes(k_rows * 2048 * 4)?;
        let d_meta = ctx.alloc_bytes(k_rows * 4 * 4)?;
        let d_ids = ctx.alloc_bytes(k_rows * n_top * 4)?;
        let d_eq_o = ctx.alloc_bytes(k_rows * eq_cap * 4)?;
        let d_eq_i = ctx.alloc_bytes(k_rows * eq_cap * 4)?;
        d_lg.upload_async(&logits, stream)?;
        d_hist.upload_async(&vec![0u32; k_rows * 2048], stream)?;

        let (mut plg, mut phist, mut pmeta, mut pids, mut peqo, mut peqi) = (
            d_lg.as_device_ptr(),
            d_hist.as_device_ptr(),
            d_meta.as_device_ptr(),
            d_ids.as_device_ptr(),
            d_eq_o.as_device_ptr(),
            d_eq_i.as_device_ptr(),
        );
        let (mut v_i, mut k_i, mut n_i, mut np_i, mut cap_i) = (
            v_len as i32,
            k_rows as i32,
            n_top as i32,
            n_parts as i32,
            eq_cap as i32,
        );
        // SAFETY: topn_v2 buffers match k_rows x v_len logits, 2048-bin hist, and eq_cap scratch.
        unsafe {
            let mut ah: [*mut c_void; 5] = [
                &mut plg as *mut _ as *mut c_void,
                &mut phist as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
            ];
            f_hist.launch((n_parts as u32, k_rows as u32, 1), (256, 1, 1), 0, stream, &mut ah)?;
            let mut ap: [*mut c_void; 5] = [
                &mut phist as *mut _ as *mut c_void,
                &mut pmeta as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
            ];
            f_pref.launch((k_rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut ap)?;
            let mut ag: [*mut c_void; 10] = [
                &mut plg as *mut _ as *mut c_void,
                &mut pmeta as *mut _ as *mut c_void,
                &mut pids as *mut _ as *mut c_void,
                &mut peqo as *mut _ as *mut c_void,
                &mut peqi as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
                &mut cap_i as *mut _ as *mut c_void,
            ];
            f_gath.launch((n_parts as u32, k_rows as u32, 1), (256, 1, 1), 0, stream, &mut ag)?;
            let mut af: [*mut c_void; 9] = [
                &mut plg as *mut _ as *mut c_void,
                &mut pmeta as *mut _ as *mut c_void,
                &mut pids as *mut _ as *mut c_void,
                &mut peqo as *mut _ as *mut c_void,
                &mut peqi as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut cap_i as *mut _ as *mut c_void,
            ];
            f_fin.launch((k_rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut af)?;
        }
        let mut out_ids = vec![0i32; k_rows * n_top];
        let mut hist_after = vec![1u32; k_rows * 2048];
        d_ids.download_async(&mut out_ids, stream)?;
        d_hist.download_async(&mut hist_after, stream)?;
        stream.synchronize()?;
        if hist_after.iter().any(|&c| c != 0) {
            return Err(format!("k_dfly_topn_v2_prefix failed to re-zero g_hist ({label})"));
        }
        for r in 0..k_rows {
            let row = &logits[r * v_len..(r + 1) * v_len];
            let mut ords: Vec<u32> = row.iter().map(|&v| f32_to_ord_host(v)).collect();
            ords.sort_unstable_by(|a, b| b.cmp(a));
            let nth_ord = ords[n_top - 1];
            let mut seen = vec![false; v_len];
            for &id in &out_ids[r * n_top..(r + 1) * n_top] {
                if id < 0 || (id as usize) >= v_len {
                    return Err(format!("k_dfly_topn_v2 {label} row={r} OOB id={id}"));
                }
                let iu = id as usize;
                if seen[iu] {
                    return Err(format!("k_dfly_topn_v2 {label} row={r} duplicate id={id}"));
                }
                seen[iu] = true;
                let o = f32_to_ord_host(row[iu]);
                if o < nth_ord {
                    return Err(format!(
                        "k_dfly_topn_v2 {label} row={r} id={id} ord={o:#x} < nth_ord={nth_ord:#x}"
                    ));
                }
            }
            for i in 0..v_len {
                if f32_to_ord_host(row[i]) > nth_ord && !seen[i] {
                    return Err(format!(
                        "k_dfly_topn_v2 {label} row={r} missed strictly greater id={i}"
                    ));
                }
            }
        }
    }
    println!("  PASS k_dfly_topn_v2_{{hist,prefix,gather,finish}} (v4 + odd V + eq_cap overflow + ties/NaN + hist re-zero)");

    {
        let v_c = 64usize;
        let n_c = 17usize;
        let cand_ids: Vec<i32> = (0..n_c).map(|i| ((i * 11 + 3) % v_c) as i32).collect();
        let d_cids = ctx.alloc_bytes(cand_ids.len() * 4)?;
        let d_scores = ctx.alloc_bytes(n_c * 4)?;
        d_cids.upload_async(&cand_ids, stream)?;

        for &hid in &[3072usize, 1536usize] {
            let n_sb = hid / 256;
            let mut x_c = vec![0.0f32; hid];
            for v in &mut x_c { *v = rng.next_f32(1.2); }
            let d_xc = ctx.alloc_bytes(x_c.len() * 4)?;
            d_xc.upload_async(&x_c, stream)?;

            for &(cid, sk_opt) in &[
                (0i32, None),
                (3, Some(SkCode::S3K)),
                (4, Some(SkCode::S4K)),
                (5, Some(SkCode::S5K)),
                (6, Some(SkCode::S6K)),
                (8, Some(SkCode::S8K)),
            ] {
                if let Some(code) = sk_opt {
                    let row_b = n_sb * code.superblock_bytes();
                    let w_raw = fill_synthetic_sk_matrix(rng, code, v_c, hid);
                    let d_raw = ctx.alloc_bytes(w_raw.len())?;
                    let d_soa8 = ctx.alloc_bytes(w_raw.len())?;
                    d_raw.upload_async(&w_raw, stream)?;
                    let (mut psrc, mut pdst) = (d_raw.as_device_ptr(), d_soa8.as_device_ptr());
                    let (mut vc_i, mut hid_i, mut cid_i) = (v_c as i32, hid as i32, cid);
                    // SAFETY: d_raw and d_soa8 cover v_c x hid SK candidate table.
                    unsafe {
                        let mut a_r: [*mut c_void; 5] = [
                            &mut psrc as *mut _ as *mut c_void,
                            &mut pdst as *mut _ as *mut c_void,
                            &mut vc_i as *mut _ as *mut c_void,
                            &mut hid_i as *mut _ as *mut c_void,
                            &mut cid_i as *mut _ as *mut c_void,
                        ];
                        f_oop.launch(((v_c / 8) as u32, n_sb as u32, 1), (64, 1, 1), 0, stream, &mut a_r)?;
                    }
                    let mut ref_sc = vec![0.0f32; n_c];
                    for (ci, &tok) in cand_ids.iter().enumerate() {
                        let tu = tok as usize;
                        ref_sc[ci] =
                            dot_sk_f64_oracle(&w_raw[tu * row_b..(tu + 1) * row_b], code, &x_c) as f32;
                    }
                    for &(is_soa8, w_ptr) in &[(0i32, psrc), (1i32, pdst)] {
                        for &hi in &[1i32, 0i32] {
                            let (mut pw, mut pc, mut px, mut po) = (
                                w_ptr,
                                d_cids.as_device_ptr(),
                                d_xc.as_device_ptr(),
                                d_scores.as_device_ptr(),
                            );
                            let (mut n_i, mut soa_i, mut hi_i) = (n_c as i32, is_soa8, hi);
                            // SAFETY: cand_score_dp4a buffers cover N=17 candidates with HID<=3072.
                            unsafe {
                                let mut a: [*mut c_void; 9] = [
                                    &mut pw as *mut _ as *mut c_void,
                                    &mut pc as *mut _ as *mut c_void,
                                    &mut px as *mut _ as *mut c_void,
                                    &mut po as *mut _ as *mut c_void,
                                    &mut n_i as *mut _ as *mut c_void,
                                    &mut hid_i as *mut _ as *mut c_void,
                                    &mut cid_i as *mut _ as *mut c_void,
                                    &mut soa_i as *mut _ as *mut c_void,
                                    &mut hi_i as *mut _ as *mut c_void,
                                ];
                                f_cand.launch((((n_c + 1) / 2) as u32, 1, 1), (256, 1, 1), 0, stream, &mut a)?;
                            }
                            let mut got = vec![0.0f32; n_c];
                            d_scores.download_async(&mut got, stream)?;
                            stream.synchronize()?;
                            let err = rel_l2_f32(&got, &ref_sc);
                            let tol = if hi == 1 { 3.0e-4 } else { 3.0e-2 };
                            if err > tol {
                                return Err(format!(
                                    "k_dfly_cand_score_dp4a {code:?} HID={hid} soa8={is_soa8} hi={hi} failed: rel_l2={err:.3e}"
                                ));
                            }
                        }
                    }
                } else {
                    let mut wf = vec![0.0f32; v_c * hid];
                    for v in &mut wf { *v = rng.next_f32(0.6); }
                    let d_wf = ctx.alloc_bytes(wf.len() * 4)?;
                    d_wf.upload_async(&wf, stream)?;
                    let mut ref_sc = vec![0.0f32; n_c];
                    for (ci, &tok) in cand_ids.iter().enumerate() {
                        let tu = tok as usize;
                        let acc: f64 = wf[tu * hid..(tu + 1) * hid]
                            .iter()
                            .zip(x_c.iter())
                            .map(|(&a, &b)| (a as f64) * (b as f64))
                            .sum();
                        ref_sc[ci] = acc as f32;
                    }
                    let (mut pw, mut pc, mut px, mut po) = (
                        d_wf.as_device_ptr(),
                        d_cids.as_device_ptr(),
                        d_xc.as_device_ptr(),
                        d_scores.as_device_ptr(),
                    );
                    let (mut n_i, mut hid_i, mut cid_i, mut soa_i, mut hi_i) =
                        (n_c as i32, hid as i32, 0i32, 0i32, 1i32);
                    // SAFETY: FP32 cand_score_dp4a buffers cover N=17 candidates.
                    unsafe {
                        let mut a: [*mut c_void; 9] = [
                            &mut pw as *mut _ as *mut c_void,
                            &mut pc as *mut _ as *mut c_void,
                            &mut px as *mut _ as *mut c_void,
                            &mut po as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut hid_i as *mut _ as *mut c_void,
                            &mut cid_i as *mut _ as *mut c_void,
                            &mut soa_i as *mut _ as *mut c_void,
                            &mut hi_i as *mut _ as *mut c_void,
                        ];
                        f_cand.launch((((n_c + 1) / 2) as u32, 1, 1), (256, 1, 1), 0, stream, &mut a)?;
                    }
                    let mut got = vec![0.0f32; n_c];
                    d_scores.download_async(&mut got, stream)?;
                    stream.synchronize()?;
                    let err = rel_l2_f32(&got, &ref_sc);
                    if err > 1.0e-5 {
                        return Err(format!(
                            "k_dfly_cand_score_dp4a cid=0 HID={hid} failed: rel_l2={err:.3e}"
                        ));
                    }
                }
            }
        }
        println!("  PASS k_dfly_cand_score_dp4a (HID=3072+1536, N=17 odd, cid=0,3..8, AoS+SoA8, hi=0/1)");
    }

    let compact_cases: [(usize, usize, usize, f32, usize, &str); 3] = [
        (16384, 4, 16, 0.35f32, 2048, "v4_normal"),
        (4099, 3, 16, 0.50f32, 1024, "scalar_odd_v"),
        (8192, 2, 16, 5.0f32, 64, "cap_overflow"),
    ];
    for &(v_len, m_rows, n_parts, margin, cap, label) in &compact_cases {
        let mut logits = vec![0.0f32; m_rows * v_len];
        for m in 0..m_rows {
            for i in 0..v_len {
                logits[m * v_len + i] = rng.next_f32(10.0);
            }
            logits[m * v_len + (m * 97 + 13) % v_len] = 12.5 + (m as f32) * 0.25;
        }
        let d_lg = ctx.alloc_bytes(logits.len() * 4)?;
        let d_pm = ctx.alloc_bytes(m_rows * n_parts * 4)?;
        let d_om = ctx.alloc_bytes(m_rows * 4)?;
        let d_oc = ctx.alloc_bytes(m_rows * 4)?;
        let d_oi = ctx.alloc_bytes(m_rows * cap * 4)?;
        let d_ov = ctx.alloc_bytes(m_rows * cap * 4)?;
        d_lg.upload_async(&logits, stream)?;

        let (mut plg, mut ppm, mut pom, mut poc, mut poi, mut pov) = (
            d_lg.as_device_ptr(),
            d_pm.as_device_ptr(),
            d_om.as_device_ptr(),
            d_oc.as_device_ptr(),
            d_oi.as_device_ptr(),
            d_ov.as_device_ptr(),
        );
        let (mut v_i, mut m_i, mut np_i, mut cap_i, mut mar_f) =
            (v_len as i32, m_rows as i32, n_parts as i32, cap as i32, margin);
        // SAFETY: logits compact_filter buffers match m_rows x v_len and m_rows x cap outputs.
        unsafe {
            let mut amp: [*mut c_void; 5] = [
                &mut plg as *mut _ as *mut c_void,
                &mut ppm as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
            ];
            f_max_p.launch((n_parts as u32, m_rows as u32, 1), (256, 1, 1), 0, stream, &mut amp)?;
            let mut amf: [*mut c_void; 5] = [
                &mut ppm as *mut _ as *mut c_void,
                &mut pom as *mut _ as *mut c_void,
                &mut poc as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
            ];
            f_max_f.launch((m_rows as u32, 1, 1), (32, 1, 1), 0, stream, &mut amf)?;
            let mut af: [*mut c_void; 10] = [
                &mut plg as *mut _ as *mut c_void,
                &mut pom as *mut _ as *mut c_void,
                &mut poi as *mut _ as *mut c_void,
                &mut pov as *mut _ as *mut c_void,
                &mut poc as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut mar_f as *mut _ as *mut c_void,
                &mut cap_i as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
            ];
            f_filt.launch((n_parts as u32, m_rows as u32, 1), (256, 1, 1), 0, stream, &mut af)?;
        }
        let mut got_max = vec![0.0f32; m_rows];
        let mut got_cnt = vec![0u32; m_rows];
        let mut got_ids = vec![0i32; m_rows * cap];
        let mut got_vals = vec![0.0f32; m_rows * cap];
        d_om.download_async(&mut got_max, stream)?;
        d_oc.download_async(&mut got_cnt, stream)?;
        d_oi.download_async(&mut got_ids, stream)?;
        d_ov.download_async(&mut got_vals, stream)?;
        stream.synchronize()?;

        for m in 0..m_rows {
            let row = &logits[m * v_len..(m + 1) * v_len];
            let mut ref_max = f32::NEG_INFINITY;
            for &v in row {
                if v > ref_max {
                    ref_max = v;
                }
            }
            if got_max[m].to_bits() != ref_max.to_bits() {
                return Err(format!(
                    "k_hy4_logits_max {label} m={m} mismatch: got={} ref={}",
                    got_max[m], ref_max
                ));
            }
            let cutoff = ref_max - margin;
            let mut ref_pairs: Vec<(i32, u32)> = Vec::new();
            for (i, &v) in row.iter().enumerate() {
                if v >= cutoff {
                    ref_pairs.push((i as i32, v.to_bits()));
                }
            }
            if got_cnt[m] as usize != ref_pairs.len() {
                return Err(format!(
                    "k_hy4_logits_compact_filter {label} m={m} count mismatch: got={} ref={}",
                    got_cnt[m],
                    ref_pairs.len()
                ));
            }
            let n_written = (got_cnt[m] as usize).min(cap);
            let mut got_pairs: Vec<(i32, u32)> = Vec::with_capacity(n_written);
            for j in 0..n_written {
                let id = got_ids[m * cap + j];
                let val = got_vals[m * cap + j];
                if id < 0 || (id as usize) >= v_len || val.to_bits() != row[id as usize].to_bits() || val < cutoff {
                    return Err(format!(
                        "k_hy4_logits_compact_filter {label} m={m} j={j} bad entry id={id} val={val}"
                    ));
                }
                got_pairs.push((id, val.to_bits()));
            }
            got_pairs.sort_unstable();
            for w in got_pairs.windows(2) {
                if w[0].0 == w[1].0 {
                    return Err(format!(
                        "k_hy4_logits_compact_filter {label} m={m} duplicate id={}",
                        w[0].0
                    ));
                }
            }
            if ref_pairs.len() <= cap && got_pairs != ref_pairs {
                return Err(format!(
                    "k_hy4_logits_compact_filter {label} m={m} set mismatch vs CPU oracle"
                ));
            }
        }
    }
    println!("  PASS k_hy4_logits_{{max_part,max_finish,compact_filter}} (v4 + odd V + cap overflow, bit-exact)");
    Ok(())
}

fn self_test_w9a_gpu_kernels(
    ctx: &CudaContext,
    stream: &CudaStream,
    mod_sk: &CudaModule,
    mod_ops: &CudaModule,
    rng: &mut ParityRng,
) -> Result<(), String> {
    let f_oop = mod_sk.function("k_repack_sk_soa8_oop")?;
    let f_quant = mod_sk.function("k_quantize_q8_1_g64_p")?;
    let f_qkvg_m4 = mod_sk.function("k_attn_qkvg_soa8_m4")?;
    let f_qkvg_m8 = mod_sk.function("k_attn_qkvg_soa8_m8")?;
    let f_rgrd_m4 = mod_sk.function("k_mlp_rg_rd_soa8_m4")?;
    let f_rgrd_m8 = mod_sk.function("k_mlp_rg_rd_soa8_m8")?;
    let f_sh_part = mod_sk.function("k_sh_gate_up_sk4_part_soa8")?;
    let f_sh_fin = mod_sk.function("k_sh_gate_up_sk4_finish_q8")?;
    let f_repack_exp = mod_sk.function("k_repack_expert_soa8_inplace")?;
    let f_add_f16 = mod_ops.function("k_add_vec_f16_to_f32")?;
    let f_dfly_bk1 = mod_ops.function("k_dfly_batch_k1_attn_tc_split")?;
    let f_mla_red = mod_ops.function("k_mla_paged_attn_tc_reduce")?;
    let f_mtp_prep = mod_ops.function("k_dfly_mtp_prep_q8_batched")?;
    let f_mtp_add = mod_ops.function("k_dfly_mtp_add_batched")?;
    let f_hc_prep = mod_ops.function("k_dfly_hc_prep_q8")?;
    let f_hcorr = mod_ops.function("k_dfly_hcorr_conf")?;
    let f_fa2_q16 = mod_ops.function("k_mla_prefill_fa2_tc_q16")?;

    let repack_soa8 = |raw: &[u8], n: usize, k: usize, code: SkCode| -> Result<ti_cuda::CudaBuffer, String> {
        let d_raw = ctx.alloc_bytes(raw.len())?;
        let d_soa = ctx.alloc_bytes(raw.len())?;
        d_raw.upload_async(raw, stream)?;
        let (mut pr, mut ps) = (d_raw.as_device_ptr(), d_soa.as_device_ptr());
        let (mut ni, mut ki, mut cid) = (n as i32, k as i32, sk_code_id(code));
        // SAFETY: d_raw and d_soa match n x k SK matrix byte size for code.
        unsafe {
            let mut a: [*mut c_void; 5] = [
                &mut pr as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut ni as *mut _ as *mut c_void,
                &mut ki as *mut _ as *mut c_void,
                &mut cid as *mut _ as *mut c_void,
            ];
            f_oop.launch(((n / 8) as u32, (k / 256) as u32, 1), (64, 1, 1), 0, stream, &mut a)?;
        }
        Ok(d_soa)
    };

    let quant_q8 = |x: &[f32], m: usize, k: usize, hi: i32| -> Result<(ti_cuda::CudaBuffer, ti_cuda::CudaBuffer), String> {
        let d_x = ctx.alloc_bytes(x.len() * 4)?;
        let d_q = ctx.alloc_bytes(m * k * 2)?;
        let d_d = ctx.alloc_bytes(m * (k / 64) * 16)?;
        d_x.upload_async(x, stream)?;
        let (mut px, mut pq, mut pd) = (d_x.as_device_ptr(), d_q.as_device_ptr(), d_d.as_device_ptr());
        let (mut ki, mut mi, mut hii) = (k as i32, m as i32, hi);
        // SAFETY: d_x, d_q, and d_d cover m rows of k elements for Q8_1_P quantization.
        unsafe {
            let mut a: [*mut c_void; 6] = [
                &mut px as *mut _ as *mut c_void,
                &mut pq as *mut _ as *mut c_void,
                &mut pd as *mut _ as *mut c_void,
                &mut ki as *mut _ as *mut c_void,
                &mut mi as *mut _ as *mut c_void,
                &mut hii as *mut _ as *mut c_void,
            ];
            f_quant.launch(((((k / 64) + 3) / 4) as u32, m as u32, 1), (128, 1, 1), 0, stream, &mut a)?;
        }
        Ok((d_q, d_d))
    };

    {
        let n = 64usize;
        let k = 1536usize;
        let n_sb = k / 256;
        let m_max = 8usize;
        let mut x = vec![0.0f32; m_max * k];
        for v in &mut x { *v = rng.next_f32(1.0); }
        let d_y_sk4_r2 = ctx.alloc_bytes(m_max * n * 4)?;
        let d_y_sk4_ref = ctx.alloc_bytes(m_max * n * 4)?;
        let d_y_r2 = ctx.alloc_bytes(m_max * n * 4)?;
        let d_y_r4_ref = ctx.alloc_bytes(m_max * n * 4)?;

        for &(code, tag) in &[
            (SkCode::S3K, "s3k"),
            (SkCode::S4K, "s4k"),
            (SkCode::S5K, "s5k"),
            (SkCode::S6K, "s6k"),
            (SkCode::S8K, "s8k"),
        ] {
            let f_sk4 = mod_sk.function(&format!("k_gemv_{tag}_soa8_sk4"))?;
            let f_sk4_r2 = mod_sk.function(&format!("k_gemv_{tag}_soa8_sk4_r2"))?;
            let f_r4 = mod_sk.function(&format!("k_gemv_{tag}_soa8_r4"))?;
            let f_r2 = mod_sk.function(&format!("k_gemv_{tag}_soa8_r2"))?;
            let raw = fill_synthetic_sk_matrix(rng, code, n, k);
            let d_w = repack_soa8(&raw, n, k, code)?;
            let row_b = n_sb * code.superblock_bytes();
            let mut oracle = vec![0.0f32; m_max * n];
            for m in 0..m_max {
                for r in 0..n {
                    oracle[m * n + r] =
                        dot_sk_f64_oracle(&raw[r * row_b..(r + 1) * row_b], code, &x[m * k..(m + 1) * k]) as f32;
                }
            }
            for &hi in &[1i32, 0i32] {
                let (d_q, d_d) = quant_q8(&x, m_max, k, hi)?;
                let q_row_b = (k * 2) as u64;
                let d_row_b = ((k / 64) * 16) as u64;
                for &mc in &[5usize, 6, 7, 8] {
                    let (mut pw, mut pq, mut pd, mut py) = (
                        d_w.as_device_ptr(),
                        d_q.as_device_ptr(),
                        d_d.as_device_ptr(),
                        d_y_sk4_r2.as_device_ptr(),
                    );
                    let (mut ni, mut ki, mut mi, mut hii) = (n as i32, k as i32, mc as i32, hi);
                    // SAFETY: SoA8 GEMV buffers cover n x k weights and mc rows.
                    unsafe {
                        let mut a: [*mut c_void; 8] = [
                            &mut pw as *mut _ as *mut c_void,
                            &mut pq as *mut _ as *mut c_void,
                            &mut pd as *mut _ as *mut c_void,
                            &mut py as *mut _ as *mut c_void,
                            &mut ni as *mut _ as *mut c_void,
                            &mut ki as *mut _ as *mut c_void,
                            &mut mi as *mut _ as *mut c_void,
                            &mut hii as *mut _ as *mut c_void,
                        ];
                        f_sk4_r2.launch(((n / 2) as u32, 1, 1), (128, 1, 1), 0, stream, &mut a)?;

                        let mut py2 = d_y_r2.as_device_ptr();
                        a[3] = &mut py2 as *mut _ as *mut c_void;
                        f_r2.launch(((n / 8) as u32, 1, 1), (128, 1, 1), 0, stream, &mut a)?;

                        let mut m4 = 4i32;
                        let mut py_ref = d_y_sk4_ref.as_device_ptr();
                        a[3] = &mut py_ref as *mut _ as *mut c_void;
                        a[6] = &mut m4 as *mut _ as *mut c_void;
                        f_sk4.launch(((n / 4) as u32, 1, 1), (128, 1, 1), 0, stream, &mut a)?;

                        let mut py_r4 = d_y_r4_ref.as_device_ptr();
                        a[3] = &mut py_r4 as *mut _ as *mut c_void;
                        f_r4.launch(((n / 16) as u32, 1, 1), (128, 1, 1), 0, stream, &mut a)?;

                        let rem = (mc - 4) as i32;
                        let mut pq_hi = d_q.as_device_ptr() + 4 * q_row_b;
                        let mut pd_hi = d_d.as_device_ptr() + 4 * d_row_b;
                        let mut py_ref_hi = d_y_sk4_ref.as_device_ptr() + (4 * n * 4) as u64;
                        let mut py_r4_hi = d_y_r4_ref.as_device_ptr() + (4 * n * 4) as u64;
                        let mut m_rem = rem;
                        a[1] = &mut pq_hi as *mut _ as *mut c_void;
                        a[2] = &mut pd_hi as *mut _ as *mut c_void;
                        a[3] = &mut py_ref_hi as *mut _ as *mut c_void;
                        a[6] = &mut m_rem as *mut _ as *mut c_void;
                        f_sk4.launch(((n / 4) as u32, 1, 1), (128, 1, 1), 0, stream, &mut a)?;
                        a[3] = &mut py_r4_hi as *mut _ as *mut c_void;
                        f_r4.launch(((n / 16) as u32, 1, 1), (128, 1, 1), 0, stream, &mut a)?;
                    }
                    let mut got_sk4_r2 = vec![0.0f32; mc * n];
                    let mut ref_sk4 = vec![0.0f32; mc * n];
                    let mut got_r2 = vec![0.0f32; mc * n];
                    let mut ref_r4 = vec![0.0f32; mc * n];
                    d_y_sk4_r2.download_async(&mut got_sk4_r2, stream)?;
                    d_y_sk4_ref.download_async(&mut ref_sk4, stream)?;
                    d_y_r2.download_async(&mut got_r2, stream)?;
                    d_y_r4_ref.download_async(&mut ref_r4, stream)?;
                    stream.synchronize()?;

                    let sk4_exact = got_sk4_r2.iter().zip(&ref_sk4).all(|(a, b)| a.to_bits() == b.to_bits());
                    let r2_exact = got_r2.iter().zip(&ref_r4).all(|(a, b)| a.to_bits() == b.to_bits());
                    let err_sk4 = rel_l2_f32(&got_sk4_r2, &oracle[..mc * n]);
                    let tol = if hi == 1 { 5.0e-4 } else { 5.0e-2 };
                    if !sk4_exact || !r2_exact || err_sk4 > tol {
                        return Err(format!(
                            "k_gemv_{tag}_soa8_sk4_r2/r2 M={mc} hi={hi} failed: sk4_exact={sk4_exact} r2_exact={r2_exact} rel_l2={err_sk4:.3e}"
                        ));
                    }
                }
            }
        }
        println!("  PASS k_gemv_s{{3,4,5,6,8}}k_soa8_{{sk4_r2,r2}} (M=5,6,7,8 bit-exact vs sk4/r4 & f64 oracle, hi=0/1)");
    }

    {
        let k = 1536usize;
        let n_sb = k / 256;
        let (n_qa, n_kva, n_g) = (64usize, 32usize, 48usize);
        let (c_qa, c_kva, c_g) = (SkCode::S4K, SkCode::S6K, SkCode::S3K);
        let raw_qa = fill_synthetic_sk_matrix(rng, c_qa, n_qa, k);
        let raw_kva = fill_synthetic_sk_matrix(rng, c_kva, n_kva, k);
        let raw_g = fill_synthetic_sk_matrix(rng, c_g, n_g, k);
        let d_wqa = repack_soa8(&raw_qa, n_qa, k, c_qa)?;
        let d_wkva = repack_soa8(&raw_kva, n_kva, k, c_kva)?;
        let d_wg = repack_soa8(&raw_g, n_g, k, c_g)?;

        let m_max = 8usize;
        let mut x = vec![0.0f32; m_max * k];
        for v in &mut x { *v = rng.next_f32(1.0); }
        let d_yqa = ctx.alloc_bytes(m_max * n_qa * 4)?;
        let d_ykva = ctx.alloc_bytes(m_max * n_kva * 4)?;
        let d_yg = ctx.alloc_bytes(m_max * n_g * 4)?;
        let d_yqa_ref = ctx.alloc_bytes(m_max * n_qa * 4)?;
        let d_ykva_ref = ctx.alloc_bytes(m_max * n_kva * 4)?;
        let d_yg_ref = ctx.alloc_bytes(m_max * n_g * 4)?;
        let f_s4_sk4 = mod_sk.function("k_gemv_s4k_soa8_sk4")?;
        let f_s4_sk4_r2 = mod_sk.function("k_gemv_s4k_soa8_sk4_r2")?;
        let f_s6_sk4 = mod_sk.function("k_gemv_s6k_soa8_sk4")?;
        let f_s6_sk4_r2 = mod_sk.function("k_gemv_s6k_soa8_sk4_r2")?;
        let f_s3_r4 = mod_sk.function("k_gemv_s3k_soa8_r4")?;
        let f_s3_r2 = mod_sk.function("k_gemv_s3k_soa8_r2")?;

        let mut or_qa = vec![0.0f32; m_max * n_qa];
        let mut or_kva = vec![0.0f32; m_max * n_kva];
        let mut or_g = vec![0.0f32; m_max * n_g];
        let rb_qa = n_sb * c_qa.superblock_bytes();
        let rb_kva = n_sb * c_kva.superblock_bytes();
        let rb_g = n_sb * c_g.superblock_bytes();
        for m in 0..m_max {
            let xm = &x[m * k..(m + 1) * k];
            for r in 0..n_qa { or_qa[m * n_qa + r] = dot_sk_f64_oracle(&raw_qa[r * rb_qa..(r + 1) * rb_qa], c_qa, xm) as f32; }
            for r in 0..n_kva { or_kva[m * n_kva + r] = dot_sk_f64_oracle(&raw_kva[r * rb_kva..(r + 1) * rb_kva], c_kva, xm) as f32; }
            for r in 0..n_g { or_g[m * n_g + r] = dot_sk_f64_oracle(&raw_g[r * rb_g..(r + 1) * rb_g], c_g, xm) as f32; }
        }

        for &hi in &[1i32, 0i32] {
            let (d_q, d_d) = quant_q8(&x, m_max, k, hi)?;
            let mut row0_qa_m1 = Vec::new();
            for &mc in &[1usize, 4, 5, 6, 7, 8] {
                let (mut pw_qa, mut py_qa, mut nqa_i, mut cqa_i) = (d_wqa.as_device_ptr(), d_yqa.as_device_ptr(), n_qa as i32, sk_code_id(c_qa));
                let (mut pw_kva, mut py_kva, mut nkva_i, mut ckva_i) = (d_wkva.as_device_ptr(), d_ykva.as_device_ptr(), n_kva as i32, sk_code_id(c_kva));
                let (mut pw_g, mut py_g, mut ng_i, mut cg_i) = (d_wg.as_device_ptr(), d_yg.as_device_ptr(), n_g as i32, sk_code_id(c_g));
                let (mut pq, mut pd, mut ki, mut mi, mut hii, mut zero_i) = (
                    d_q.as_device_ptr(), d_d.as_device_ptr(), k as i32, mc as i32, hi, 0i32,
                );
                let (func, gx) = if mc <= 4 {
                    (&f_qkvg_m4, (n_qa / 4 + n_kva / 4 + n_g / 16) as u32)
                } else {
                    (&f_qkvg_m8, (n_qa / 2 + n_kva / 2 + n_g / 8) as u32)
                };
                // SAFETY: fused qkvg buffers cover all three SoA8 matrices and mc rows.
                unsafe {
                    let mut a: [*mut c_void; 17] = [
                        &mut pw_qa as *mut _ as *mut c_void,
                        &mut py_qa as *mut _ as *mut c_void,
                        &mut nqa_i as *mut _ as *mut c_void,
                        &mut cqa_i as *mut _ as *mut c_void,
                        &mut pw_kva as *mut _ as *mut c_void,
                        &mut py_kva as *mut _ as *mut c_void,
                        &mut nkva_i as *mut _ as *mut c_void,
                        &mut ckva_i as *mut _ as *mut c_void,
                        &mut pw_g as *mut _ as *mut c_void,
                        &mut py_g as *mut _ as *mut c_void,
                        &mut ng_i as *mut _ as *mut c_void,
                        &mut cg_i as *mut _ as *mut c_void,
                        &mut pq as *mut _ as *mut c_void,
                        &mut pd as *mut _ as *mut c_void,
                        &mut ki as *mut _ as *mut c_void,
                        &mut mi as *mut _ as *mut c_void,
                        &mut hii as *mut _ as *mut c_void,
                    ];
                    func.launch((gx, 1, 1), (128, 1, 1), 0, stream, &mut a)?;

                    let mut py_qa_r = d_yqa_ref.as_device_ptr();
                    let mut py_kva_r = d_ykva_ref.as_device_ptr();
                    let mut py_g_r = d_yg_ref.as_device_ptr();
                    let mut a_qa: [*mut c_void; 8] = [
                        &mut pw_qa as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void,
                        &mut pd as *mut _ as *mut c_void, &mut py_qa_r as *mut _ as *mut c_void,
                        &mut nqa_i as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
                        &mut mi as *mut _ as *mut c_void, &mut hii as *mut _ as *mut c_void,
                    ];
                    let mut a_kva: [*mut c_void; 8] = [
                        &mut pw_kva as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void,
                        &mut pd as *mut _ as *mut c_void, &mut py_kva_r as *mut _ as *mut c_void,
                        &mut nkva_i as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
                        &mut mi as *mut _ as *mut c_void, &mut hii as *mut _ as *mut c_void,
                    ];
                    let mut a_g: [*mut c_void; 8] = [
                        &mut pw_g as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void,
                        &mut pd as *mut _ as *mut c_void, &mut py_g_r as *mut _ as *mut c_void,
                        &mut ng_i as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
                        &mut mi as *mut _ as *mut c_void, &mut zero_i as *mut _ as *mut c_void,
                    ];
                    if mc <= 4 {
                        f_s4_sk4.launch(((n_qa / 4) as u32, 1, 1), (128, 1, 1), 0, stream, &mut a_qa)?;
                        f_s6_sk4.launch(((n_kva / 4) as u32, 1, 1), (128, 1, 1), 0, stream, &mut a_kva)?;
                        f_s3_r4.launch(((n_g / 16) as u32, 1, 1), (128, 1, 1), 0, stream, &mut a_g)?;
                    } else {
                        f_s4_sk4_r2.launch(((n_qa / 2) as u32, 1, 1), (128, 1, 1), 0, stream, &mut a_qa)?;
                        f_s6_sk4_r2.launch(((n_kva / 2) as u32, 1, 1), (128, 1, 1), 0, stream, &mut a_kva)?;
                        f_s3_r2.launch(((n_g / 8) as u32, 1, 1), (128, 1, 1), 0, stream, &mut a_g)?;
                    }
                }
                let (mut g_qa, mut r_qa) = (vec![0.0f32; mc * n_qa], vec![0.0f32; mc * n_qa]);
                let (mut g_kva, mut r_kva) = (vec![0.0f32; mc * n_kva], vec![0.0f32; mc * n_kva]);
                let (mut g_g, mut r_g) = (vec![0.0f32; mc * n_g], vec![0.0f32; mc * n_g]);
                d_yqa.download_async(&mut g_qa, stream)?;
                d_yqa_ref.download_async(&mut r_qa, stream)?;
                d_ykva.download_async(&mut g_kva, stream)?;
                d_ykva_ref.download_async(&mut r_kva, stream)?;
                d_yg.download_async(&mut g_g, stream)?;
                d_yg_ref.download_async(&mut r_g, stream)?;
                stream.synchronize()?;

                if mc == 1 {
                    row0_qa_m1 = g_qa.clone();
                }
                let exact_qa = g_qa.iter().zip(&r_qa).all(|(a, b)| a.to_bits() == b.to_bits());
                let exact_kva = g_kva.iter().zip(&r_kva).all(|(a, b)| a.to_bits() == b.to_bits());
                let exact_g = g_g.iter().zip(&r_g).all(|(a, b)| a.to_bits() == b.to_bits());
                let inv_row0 = g_qa[..n_qa].iter().zip(&row0_qa_m1).all(|(a, b)| a.to_bits() == b.to_bits());
                let tol_qkv = if hi == 1 { 5.0e-4 } else { 5.0e-2 };
                let e_qa = rel_l2_f32(&g_qa, &or_qa[..mc * n_qa]);
                let e_kva = rel_l2_f32(&g_kva, &or_kva[..mc * n_kva]);
                let e_g = rel_l2_f32(&g_g, &or_g[..mc * n_g]);
                if !exact_qa || !exact_kva || !exact_g || !inv_row0 || e_qa > tol_qkv || e_kva > tol_qkv || e_g > 5.0e-2 {
                    return Err(format!(
                        "k_attn_qkvg_soa8 M={mc} hi={hi} failed: eq=({exact_qa},{exact_kva},{exact_g}) inv0={inv_row0} err=({e_qa:.3e},{e_kva:.3e},{e_g:.3e})"
                    ));
                }
            }
        }
        println!("  PASS k_attn_qkvg_soa8_{{m4,m8}} (S4K+S6K+S3K, M=1,4,5,6,7,8, hi=0/1 bit-exact vs standalone & mc-invariant)");
    }

    {
        let k = 1536usize;
        let n_sb = k / 256;
        let (n_rg, n_rd) = (64usize, 48usize);
        let (c_rg, c_rd) = (SkCode::S5K, SkCode::S8K);
        let raw_rg = fill_synthetic_sk_matrix(rng, c_rg, n_rg, k);
        let raw_rd = fill_synthetic_sk_matrix(rng, c_rd, n_rd, k);
        let d_wrg = repack_soa8(&raw_rg, n_rg, k, c_rg)?;
        let d_wrd = repack_soa8(&raw_rd, n_rd, k, c_rd)?;

        let m_max = 8usize;
        let mut x = vec![0.0f32; m_max * k];
        for v in &mut x { *v = rng.next_f32(1.0); }
        let d_yrg = ctx.alloc_bytes(m_max * n_rg * 4)?;
        let d_yrd = ctx.alloc_bytes(m_max * n_rd * 4)?;
        let d_yrg_ref = ctx.alloc_bytes(m_max * n_rg * 4)?;
        let d_yrd_ref = ctx.alloc_bytes(m_max * n_rd * 4)?;
        let f_s5_sk4 = mod_sk.function("k_gemv_s5k_soa8_sk4")?;
        let f_s5_sk4_r2 = mod_sk.function("k_gemv_s5k_soa8_sk4_r2")?;
        let f_s8_sk4 = mod_sk.function("k_gemv_s8k_soa8_sk4")?;
        let f_s8_sk4_r2 = mod_sk.function("k_gemv_s8k_soa8_sk4_r2")?;

        let mut or_rg = vec![0.0f32; m_max * n_rg];
        let mut or_rd = vec![0.0f32; m_max * n_rd];
        let rb_rg = n_sb * c_rg.superblock_bytes();
        let rb_rd = n_sb * c_rd.superblock_bytes();
        for m in 0..m_max {
            let xm = &x[m * k..(m + 1) * k];
            for r in 0..n_rg { or_rg[m * n_rg + r] = dot_sk_f64_oracle(&raw_rg[r * rb_rg..(r + 1) * rb_rg], c_rg, xm) as f32; }
            for r in 0..n_rd { or_rd[m * n_rd + r] = dot_sk_f64_oracle(&raw_rd[r * rb_rd..(r + 1) * rb_rd], c_rd, xm) as f32; }
        }

        for &hi in &[1i32, 0i32] {
            let (d_q, d_d) = quant_q8(&x, m_max, k, hi)?;
            for &mc in &[1usize, 4, 5, 6, 7, 8] {
                let (mut pw_rg, mut py_rg, mut nrg_i, mut crg_i) = (d_wrg.as_device_ptr(), d_yrg.as_device_ptr(), n_rg as i32, sk_code_id(c_rg));
                let (mut pw_rd, mut py_rd, mut nrd_i, mut crd_i) = (d_wrd.as_device_ptr(), d_yrd.as_device_ptr(), n_rd as i32, sk_code_id(c_rd));
                let (mut pq, mut pd, mut ki, mut mi, mut hii) = (d_q.as_device_ptr(), d_d.as_device_ptr(), k as i32, mc as i32, hi);
                let (func, gx) = if mc <= 4 {
                    (&f_rgrd_m4, (n_rg / 4 + n_rd / 4) as u32)
                } else {
                    (&f_rgrd_m8, (n_rg / 2 + n_rd / 2) as u32)
                };
                // SAFETY: fused rg+rd buffers cover both SoA8 matrices and mc rows.
                unsafe {
                    let mut a: [*mut c_void; 13] = [
                        &mut pw_rg as *mut _ as *mut c_void,
                        &mut py_rg as *mut _ as *mut c_void,
                        &mut nrg_i as *mut _ as *mut c_void,
                        &mut crg_i as *mut _ as *mut c_void,
                        &mut pw_rd as *mut _ as *mut c_void,
                        &mut py_rd as *mut _ as *mut c_void,
                        &mut nrd_i as *mut _ as *mut c_void,
                        &mut crd_i as *mut _ as *mut c_void,
                        &mut pq as *mut _ as *mut c_void,
                        &mut pd as *mut _ as *mut c_void,
                        &mut ki as *mut _ as *mut c_void,
                        &mut mi as *mut _ as *mut c_void,
                        &mut hii as *mut _ as *mut c_void,
                    ];
                    func.launch((gx, 1, 1), (128, 1, 1), 0, stream, &mut a)?;

                    let mut py_rg_r = d_yrg_ref.as_device_ptr();
                    let mut py_rd_r = d_yrd_ref.as_device_ptr();
                    let mut a_rg: [*mut c_void; 8] = [
                        &mut pw_rg as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void,
                        &mut pd as *mut _ as *mut c_void, &mut py_rg_r as *mut _ as *mut c_void,
                        &mut nrg_i as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
                        &mut mi as *mut _ as *mut c_void, &mut hii as *mut _ as *mut c_void,
                    ];
                    let mut a_rd: [*mut c_void; 8] = [
                        &mut pw_rd as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void,
                        &mut pd as *mut _ as *mut c_void, &mut py_rd_r as *mut _ as *mut c_void,
                        &mut nrd_i as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
                        &mut mi as *mut _ as *mut c_void, &mut hii as *mut _ as *mut c_void,
                    ];
                    if mc <= 4 {
                        f_s5_sk4.launch(((n_rg / 4) as u32, 1, 1), (128, 1, 1), 0, stream, &mut a_rg)?;
                        f_s8_sk4.launch(((n_rd / 4) as u32, 1, 1), (128, 1, 1), 0, stream, &mut a_rd)?;
                    } else {
                        f_s5_sk4_r2.launch(((n_rg / 2) as u32, 1, 1), (128, 1, 1), 0, stream, &mut a_rg)?;
                        f_s8_sk4_r2.launch(((n_rd / 2) as u32, 1, 1), (128, 1, 1), 0, stream, &mut a_rd)?;
                    }
                }
                let (mut g_rg, mut r_rg) = (vec![0.0f32; mc * n_rg], vec![0.0f32; mc * n_rg]);
                let (mut g_rd, mut r_rd) = (vec![0.0f32; mc * n_rd], vec![0.0f32; mc * n_rd]);
                d_yrg.download_async(&mut g_rg, stream)?;
                d_yrg_ref.download_async(&mut r_rg, stream)?;
                d_yrd.download_async(&mut g_rd, stream)?;
                d_yrd_ref.download_async(&mut r_rd, stream)?;
                stream.synchronize()?;

                let eq_rg = g_rg.iter().zip(&r_rg).all(|(a, b)| a.to_bits() == b.to_bits());
                let eq_rd = g_rd.iter().zip(&r_rd).all(|(a, b)| a.to_bits() == b.to_bits());
                let tol = if hi == 1 { 5.0e-4 } else { 5.0e-2 };
                let e_rg = rel_l2_f32(&g_rg, &or_rg[..mc * n_rg]);
                let e_rd = rel_l2_f32(&g_rd, &or_rd[..mc * n_rd]);
                if !eq_rg || !eq_rd || e_rg > tol || e_rd > tol {
                    return Err(format!(
                        "k_mlp_rg_rd_soa8 M={mc} hi={hi} failed: eq=({eq_rg},{eq_rd}) err=({e_rg:.3e},{e_rd:.3e})"
                    ));
                }
            }
        }
        println!("  PASS k_mlp_rg_rd_soa8_{{m4,m8}} (S5K+S8K, M=1,4,5,6,7,8, hi=0/1 bit-exact vs standalone & f64 oracle)");
    }

    {
        let (n_sh, k_sh, m_max) = (128usize, 1024usize, 8usize);
        let n_sb = k_sh / 256;
        let mut x = vec![0.0f32; m_max * k_sh];
        for v in &mut x { *v = rng.next_f32(1.0); }
        let d_part = ctx.alloc_bytes(8 * m_max * n_sh * 4)?;
        let d_qo = ctx.alloc_bytes(m_max * n_sh * 2)?;
        let d_do = ctx.alloc_bytes(m_max * (n_sh / 64) * 16)?;
        for &(gc, uc) in &[(SkCode::S4K, SkCode::S5K), (SkCode::S3K, SkCode::S8K)] {
            let wg_raw = fill_synthetic_sk_matrix(rng, gc, n_sh, k_sh);
            let wu_raw = fill_synthetic_sk_matrix(rng, uc, n_sh, k_sh);
            let d_wg = repack_soa8(&wg_raw, n_sh, k_sh, gc)?;
            let d_wu = repack_soa8(&wu_raw, n_sh, k_sh, uc)?;
            let gb = n_sb * gc.superblock_bytes();
            let ub = n_sb * uc.superblock_bytes();
            let mut sh_ref = vec![0.0f32; m_max * n_sh];
            for m in 0..m_max {
                let xm = &x[m * k_sh..(m + 1) * k_sh];
                for r in 0..n_sh {
                    let gv = dot_sk_f64_oracle(&wg_raw[r * gb..(r + 1) * gb], gc, xm);
                    let uv = dot_sk_f64_oracle(&wu_raw[r * ub..(r + 1) * ub], uc, xm);
                    sh_ref[m * n_sh + r] = ((gv / (1.0 + (-gv).exp())) * uv) as f32;
                }
            }
            for &hi in &[1i32, 0i32] {
                let (d_qi, d_di) = quant_q8(&x, m_max, k_sh, hi)?;
                let mut q0_ref = Vec::new();
                let mut d0_ref = Vec::new();
                for &mc in &[1usize, 4, 5, 8] {
                    let (mut pwg, mut pwu, mut pqi, mut pdi, mut ppart, mut pqo, mut pdo) = (
                        d_wg.as_device_ptr(), d_wu.as_device_ptr(), d_qi.as_device_ptr(),
                        d_di.as_device_ptr(), d_part.as_device_ptr(), d_qo.as_device_ptr(),
                        d_do.as_device_ptr(),
                    );
                    let (mut ni, mut ki, mut mi, mut gcid, mut ucid, mut hii) = (
                        n_sh as i32, k_sh as i32, mc as i32, sk_code_id(gc), sk_code_id(uc), hi,
                    );
                    // SAFETY: sh_gate_up split-K4 buffers hold 8 * mc * n_sh partials and Q8 outputs.
                    unsafe {
                        let mut ap: [*mut c_void; 11] = [
                            &mut pwg as *mut _ as *mut c_void, &mut pwu as *mut _ as *mut c_void,
                            &mut pqi as *mut _ as *mut c_void, &mut pdi as *mut _ as *mut c_void,
                            &mut ppart as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void,
                            &mut ki as *mut _ as *mut c_void, &mut mi as *mut _ as *mut c_void,
                            &mut gcid as *mut _ as *mut c_void, &mut ucid as *mut _ as *mut c_void,
                            &mut hii as *mut _ as *mut c_void,
                        ];
                        f_sh_part.launch(((n_sh / 64) as u32, 4, 1), (256, 1, 1), 0, stream, &mut ap)?;
                        let mut af: [*mut c_void; 6] = [
                            &mut ppart as *mut _ as *mut c_void, &mut pqo as *mut _ as *mut c_void,
                            &mut pdo as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void,
                            &mut mi as *mut _ as *mut c_void, &mut hii as *mut _ as *mut c_void,
                        ];
                        f_sh_fin.launch(((n_sh / 64) as u32, mc as u32, 1), (32, 1, 1), 0, stream, &mut af)?;
                    }
                    let mut q_got = vec![0u8; mc * n_sh * 2];
                    let mut d_got = vec![0.0f32; mc * (n_sh / 64) * 4];
                    d_qo.download_async(&mut q_got, stream)?;
                    d_do.download_async(&mut d_got, stream)?;
                    stream.synchronize()?;
                    if mc == 1 {
                        q0_ref = q_got.clone();
                        d0_ref = d_got.clone();
                    }
                    let inv0 = q_got[..n_sh * 2] == q0_ref
                        && d_got[..(n_sh / 64) * 4].iter().zip(&d0_ref).all(|(a, b)| a.to_bits() == b.to_bits());
                    let dq = dequant_q8_1_p_and_check_sum(&q_got, &d_got, mc, n_sh, hi)?;
                    let err = rel_l2_f32(&dq, &sh_ref[..mc * n_sh]);
                    let tol = if hi == 1 { 5.0e-4 } else { 5.0e-2 };
                    if !inv0 || err > tol {
                        return Err(format!(
                            "k_sh_gate_up_sk4 ({gc:?},{uc:?}) M={mc} hi={hi} failed: inv0={inv0} rel_l2={err:.3e}"
                        ));
                    }
                }
            }
        }
        println!("  PASS k_sh_gate_up_sk4_{{part_soa8,finish_q8}} (S3K..S8K, M=1,4,5,8, hi=0/1 mc-invariant & f64 oracle)");
    }

    {
        let d_exp = HY4_D;
        for &(gc, dc) in &[(SkCode::S3K, SkCode::S4K), (SkCode::S6K, SkCode::S8K)] {
            let raw_gu = fill_synthetic_sk_matrix(rng, gc, 2 * d_exp, d_exp);
            let raw_dn = fill_synthetic_sk_matrix(rng, dc, d_exp, d_exp);
            let d_ref_gu = repack_soa8(&raw_gu, 2 * d_exp, d_exp, gc)?;
            let d_ref_dn = repack_soa8(&raw_dn, d_exp, d_exp, dc)?;
            let d_in_gu = ctx.alloc_bytes(raw_gu.len())?;
            let d_in_dn = ctx.alloc_bytes(raw_dn.len())?;
            d_in_gu.upload_async(&raw_gu, stream)?;
            d_in_dn.upload_async(&raw_dn, stream)?;
            let (mut pgu, mut pdn) = (d_in_gu.as_device_ptr(), d_in_dn.as_device_ptr());
            let (mut di, mut gcid, mut dcid) = (d_exp as i32, sk_code_id(gc), sk_code_id(dc));
            let smem = (8 * (d_exp >> 8) * gc.superblock_bytes().max(dc.superblock_bytes())) as u32;
            let gx = (((2 * d_exp) >> 3) + (d_exp >> 3)) as u32;
            // SAFETY: d_in_gu and d_in_dn hold 2*D x D and D x D raw SK matrices repacked in-place.
            unsafe {
                let mut a: [*mut c_void; 5] = [
                    &mut pgu as *mut _ as *mut c_void,
                    &mut pdn as *mut _ as *mut c_void,
                    &mut di as *mut _ as *mut c_void,
                    &mut gcid as *mut _ as *mut c_void,
                    &mut dcid as *mut _ as *mut c_void,
                ];
                f_repack_exp.launch((gx, 1, 1), (128, 1, 1), smem, stream, &mut a)?;
            }
            let (mut got_gu, mut exp_gu) = (vec![0u8; raw_gu.len()], vec![0u8; raw_gu.len()]);
            let (mut got_dn, mut exp_dn) = (vec![0u8; raw_dn.len()], vec![0u8; raw_dn.len()]);
            d_in_gu.download_async(&mut got_gu, stream)?;
            d_ref_gu.download_async(&mut exp_gu, stream)?;
            d_in_dn.download_async(&mut got_dn, stream)?;
            d_ref_dn.download_async(&mut exp_dn, stream)?;
            stream.synchronize()?;
            if got_gu != exp_gu || got_dn != exp_dn {
                return Err(format!("k_repack_expert_soa8_inplace ({gc:?},{dc:?}) byte mismatch vs oop"));
            }
        }
        println!("  PASS k_repack_expert_soa8_inplace (S3K+S4K, S6K+S8K dynamic SMEM bit-exact vs oop)");
    }

    {
        let n_el = 4099usize;
        let mut dst = vec![0.0f32; n_el];
        let mut src_f16 = vec![0u16; n_el];
        for i in 0..n_el {
            dst[i] = rng.next_f32(10.0);
            src_f16[i] = fp32_to_fp16_bits(rng.next_f32(10.0));
        }
        src_f16[0] = fp32_to_fp16_bits(0.0);
        src_f16[1] = fp32_to_fp16_bits(-0.0);
        src_f16[2] = fp32_to_fp16_bits(65504.0);
        src_f16[n_el - 1] = fp32_to_fp16_bits(-1e-4);
        let expected: Vec<f32> = dst.iter().zip(&src_f16).map(|(&a, &b)| a + fp16_to_fp32(b)).collect();
        let d_dst = ctx.alloc_bytes(n_el * 4)?;
        let d_src = ctx.alloc_bytes(n_el * 2)?;
        d_dst.upload_async(&dst, stream)?;
        d_src.upload_async(&src_f16, stream)?;
        let (mut pd, mut ps, mut ni) = (d_dst.as_device_ptr(), d_src.as_device_ptr(), n_el as i32);
        // SAFETY: d_dst (n_el f32) and d_src (n_el f16) cover all n_el elements.
        unsafe {
            let mut a: [*mut c_void; 3] = [
                &mut pd as *mut _ as *mut c_void,
                &mut ps as *mut _ as *mut c_void,
                &mut ni as *mut _ as *mut c_void,
            ];
            f_add_f16.launch((((n_el + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut a)?;
        }
        let mut got = vec![0.0f32; n_el];
        d_dst.download_async(&mut got, stream)?;
        stream.synchronize()?;
        for i in 0..n_el {
            if got[i].to_bits() != expected[i].to_bits() {
                return Err(format!("k_add_vec_f16_to_f32 mismatch at {i}: got={} exp={}", got[i], expected[i]));
            }
        }
        println!("  PASS k_add_vec_f16_to_f32 (n=4099 odd bit-exact)");
    }

    {
        let nh = 20usize;
        let block_size = 16usize;
        let n_phys_blocks = 16usize;
        let total_slots = n_phys_blocks * block_size;
        let mut sinks = vec![0.0f32; nh];
        for v in &mut sinks { *v = rng.next_f32(1.5); }
        let d_sinks = ctx.alloc_bytes(sinks.len() * 4)?;
        d_sinks.upload_async(&sinks, stream)?;

        let mut kv_f16_bytes = vec![0u8; total_slots * 1152];
        let mut kv_q8_bytes = vec![0u8; total_slots * 656];
        let mut kv_f16_ref = vec![vec![0.0f64; 576]; total_slots];
        let mut kv_q8_ref = vec![vec![0.0f64; 576]; total_slots];
        for slot in 0..total_slots {
            let f16_sl = &mut kv_f16_bytes[slot * 1152..(slot + 1) * 1152];
            let q8_sl = &mut kv_q8_bytes[slot * 656..(slot + 1) * 656];
            for g in 0..8 {
                let sc_bits = fp32_to_fp16_bits(0.01 + (rng.next_u64() % 30) as f32 * 0.002);
                let sc = fp16_to_fp32(sc_bits) as f64;
                q8_sl[512 + g * 2..512 + g * 2 + 2].copy_from_slice(&sc_bits.to_le_bytes());
                for j in 0..64 {
                    let d = g * 64 + j;
                    let hb = fp32_to_fp16_bits(rng.next_f32(1.2));
                    f16_sl[d * 2..d * 2 + 2].copy_from_slice(&hb.to_le_bytes());
                    kv_f16_ref[slot][d] = fp16_to_fp32(hb) as f64;
                    let qi = ((rng.next_u64() % 241) as i32 - 120) as i8;
                    q8_sl[d] = qi as u8;
                    kv_q8_ref[slot][d] = (qi as f64) * sc;
                }
            }
            for j in 0..64 {
                let hb = fp32_to_fp16_bits(rng.next_f32(1.0));
                let fv = fp16_to_fp32(hb) as f64;
                f16_sl[1024 + j * 2..1024 + j * 2 + 2].copy_from_slice(&hb.to_le_bytes());
                q8_sl[528 + j * 2..528 + j * 2 + 2].copy_from_slice(&hb.to_le_bytes());
                kv_f16_ref[slot][512 + j] = fv;
                kv_q8_ref[slot][512 + j] = fv;
            }
        }
        let d_kv_f16 = ctx.alloc_bytes(kv_f16_bytes.len())?;
        let d_kv_q8 = ctx.alloc_bytes(kv_q8_bytes.len())?;
        d_kv_f16.upload_async(&kv_f16_bytes, stream)?;
        d_kv_q8.upload_async(&kv_q8_bytes, stream)?;

        let n_req = 4usize;
        let b_tot = 2 * n_req;
        let max_blocks = 4usize;
        let bt_arr: [i32; 16] = [
            0, 4, 8, 12,
            1, 5, 9, 13,
            2, 6, 10, 14,
            3, 7, 11, 14,
        ];
        let anchors: [i32; 4] = [7, 19, 31, 43];
        let draft_slot_base = 15 * block_size;
        let mut qa_b = vec![0.0f32; b_tot * nh * 576];
        for v in &mut qa_b { *v = rng.next_f32(1.0); }
        let d_qa_b = ctx.alloc_bytes(qa_b.len() * 4)?;
        let d_bt_b = ctx.alloc_bytes(bt_arr.len() * 4)?;
        let d_anc_b = ctx.alloc_bytes(anchors.len() * 4)?;
        let d_out_b = ctx.alloc_bytes(b_tot * nh * 512 * 4)?;
        let max_splits = 4usize;
        let d_pacc = ctx.alloc_bytes(b_tot * nh * max_splits * 512 * 4)?;
        let d_pm = ctx.alloc_bytes(b_tot * nh * max_splits * 4)?;
        let d_pl = ctx.alloc_bytes(b_tot * nh * max_splits * 4)?;
        d_qa_b.upload_async(&qa_b, stream)?;
        d_bt_b.upload_async(&bt_arr, stream)?;
        d_anc_b.upload_async(&anchors, stream)?;

        for &(kv_q8, cache_ptr, slot_b, kv_ref) in &[
            (0i32, d_kv_f16.as_device_ptr(), 1152usize, &kv_f16_ref),
            (1i32, d_kv_q8.as_device_ptr(), 656usize, &kv_q8_ref),
        ] {
            let mut oracle_b = vec![0.0f32; b_tot * nh * 512];
            for m in 0..b_tot {
                let ri = m >> 1;
                let anc = anchors[ri] as usize;
                let pos = anc + (m & 1);
                let mut rows: Vec<&[f64]> = Vec::with_capacity(pos + 1);
                for kp in 0..=pos {
                    let slot = if kp < anc {
                        (bt_arr[ri * max_blocks + kp / block_size] as usize) * block_size + (kp % block_size)
                    } else {
                        draft_slot_base + (ri << 1) + (kp - anc)
                    };
                    rows.push(&kv_ref[slot]);
                }
                for h in 0..nh {
                    let o = oracle_mla_attn_row_f64(&qa_b[(m * nh + h) * 576..(m * nh + h + 1) * 576], &rows, sinks[h]);
                    for d in 0..512 {
                        oracle_b[(m * nh + h) * 512 + d] = o[d] as f32;
                    }
                }
            }
            for &split_kv in &[1usize, 4usize] {
                let (mut pqa, mut ptgt, mut pdft, mut psinks, mut pout) = (
                    d_qa_b.as_device_ptr(),
                    cache_ptr,
                    cache_ptr + (draft_slot_base * slot_b) as u64,
                    d_sinks.as_device_ptr(),
                    d_out_b.as_device_ptr(),
                );
                let (mut ppacc, mut ppm, mut ppl) = if split_kv > 1 {
                    (d_pacc.as_device_ptr(), d_pm.as_device_ptr(), d_pl.as_device_ptr())
                } else {
                    (0u64, 0u64, 0u64)
                };
                let (mut pbt, mut mb_i, mut bs_i, mut panc) = (
                    d_bt_b.as_device_ptr(), max_blocks as i32, block_size as i32, d_anc_b.as_device_ptr(),
                );
                let (mut q8_i, mut fp_i, mut nh_i, mut b_i, mut skv_i) = (
                    kv_q8, 0i32, nh as i32, b_tot as i32, split_kv as i32,
                );
                // SAFETY: batched dfly k=1 TC split/reduce buffers match B=8, NH=20, max_blocks=4.
                unsafe {
                    let mut a_sp: [*mut c_void; 17] = [
                        &mut pqa as *mut _ as *mut c_void, &mut ptgt as *mut _ as *mut c_void,
                        &mut pdft as *mut _ as *mut c_void, &mut psinks as *mut _ as *mut c_void,
                        &mut pout as *mut _ as *mut c_void, &mut ppacc as *mut _ as *mut c_void,
                        &mut ppm as *mut _ as *mut c_void, &mut ppl as *mut _ as *mut c_void,
                        &mut pbt as *mut _ as *mut c_void, &mut mb_i as *mut _ as *mut c_void,
                        &mut bs_i as *mut _ as *mut c_void, &mut panc as *mut _ as *mut c_void,
                        &mut q8_i as *mut _ as *mut c_void, &mut fp_i as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void, &mut b_i as *mut _ as *mut c_void,
                        &mut skv_i as *mut _ as *mut c_void,
                    ];
                    f_dfly_bk1.launch(
                        (((nh + 15) / 16) as u32, split_kv as u32, b_tot as u32),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut a_sp,
                    )?;
                    if split_kv > 1 {
                        let mut a_rd: [*mut c_void; 8] = [
                            &mut ppacc as *mut _ as *mut c_void, &mut ppm as *mut _ as *mut c_void,
                            &mut ppl as *mut _ as *mut c_void, &mut pout as *mut _ as *mut c_void,
                            &mut nh_i as *mut _ as *mut c_void, &mut b_i as *mut _ as *mut c_void,
                            &mut skv_i as *mut _ as *mut c_void, &mut fp_i as *mut _ as *mut c_void,
                        ];
                        f_mla_red.launch((nh as u32, b_tot as u32, 1), (256, 1, 1), 0, stream, &mut a_rd)?;
                    }
                }
                let mut got = vec![0.0f32; b_tot * nh * 512];
                d_out_b.download_async(&mut got, stream)?;
                stream.synchronize()?;
                let err = rel_l2_f32(&got, &oracle_b);
                if err > 3.0e-3 {
                    return Err(format!(
                        "k_dfly_batch_k1_attn_tc_split kv_q8={kv_q8} split={split_kv} failed: rel_l2={err:.3e}"
                    ));
                }
            }
        }
        println!("  PASS k_dfly_batch_k1_attn_tc_split (NH=20, n_req=4, B=8, split=1/4, kv_q8=0/1)");

        let stage_slot_base = 12 * block_size;
        let bt_fa: [i32; 4] = [8, 3, 10, 5];
        let d_bt_fa = ctx.alloc_bytes(bt_fa.len() * 4)?;
        d_bt_fa.upload_async(&bt_fa, stream)?;
        for &m_fa in &[16usize, 25usize] {
            let mut q_hm_f32 = vec![0.0f32; nh * m_fa * 576];
            let mut q_hm_f16 = vec![0u16; nh * m_fa * 576];
            for i in 0..q_hm_f32.len() {
                let hb = fp32_to_fp16_bits(rng.next_f32(1.0));
                q_hm_f16[i] = hb;
                q_hm_f32[i] = fp16_to_fp32(hb);
            }
            let d_q_hm = ctx.alloc_bytes(q_hm_f16.len() * 2)?;
            let d_ctx_fa = ctx.alloc_bytes(m_fa * nh * 512 * 2)?;
            d_q_hm.upload_async(&q_hm_f16, stream)?;

            for &(kv_q8, cache_ptr, slot_b, kv_ref) in &[
                (0i32, d_kv_f16.as_device_ptr(), 1152usize, &kv_f16_ref),
                (1i32, d_kv_q8.as_device_ptr(), 656usize, &kv_q8_ref),
            ] {
                let p0_paged = 10usize;
                let mut oracle_p = vec![0.0f32; m_fa * nh * 512];
                for m in 0..m_fa {
                    let pos = p0_paged + m;
                    let mut rows: Vec<&[f64]> = Vec::with_capacity(pos + 1);
                    for kp in 0..=pos {
                        let slot = (bt_fa[kp / block_size] as usize) * block_size + (kp % block_size);
                        rows.push(&kv_ref[slot]);
                    }
                    for h in 0..nh {
                        let o = oracle_mla_attn_row_f64(&q_hm_f32[(h * m_fa + m) * 576..(h * m_fa + m + 1) * 576], &rows, sinks[h]);
                        for d in 0..512 { oracle_p[(m * nh + h) * 512 + d] = o[d] as f32; }
                    }
                }
                let (mut pq, mut pcache, mut pstage, mut psinks, mut pout, mut pbt) = (
                    d_q_hm.as_device_ptr(), cache_ptr, 0u64, d_sinks.as_device_ptr(),
                    d_ctx_fa.as_device_ptr(), d_bt_fa.as_device_ptr(),
                );
                let (mut p0_i, mut sp0_i, mut ring_i, mut bs_i, mut swa_i, mut win_i, mut q8_i, mut fp_i, mut nh_i, mut m_i) = (
                    p0_paged as i32, 0i32, 0i32, block_size as i32, 0i32, 0i32, kv_q8, 1i32, nh as i32, m_fa as i32,
                );
                // SAFETY: FA2 Q16 paged buffers cover [NH, m_fa, 576] and [m_fa, NH, 512].
                unsafe {
                    let mut a: [*mut c_void; 16] = [
                        &mut pq as *mut _ as *mut c_void, &mut pcache as *mut _ as *mut c_void,
                        &mut pstage as *mut _ as *mut c_void, &mut psinks as *mut _ as *mut c_void,
                        &mut pout as *mut _ as *mut c_void, &mut pbt as *mut _ as *mut c_void,
                        &mut p0_i as *mut _ as *mut c_void, &mut sp0_i as *mut _ as *mut c_void,
                        &mut ring_i as *mut _ as *mut c_void, &mut bs_i as *mut _ as *mut c_void,
                        &mut swa_i as *mut _ as *mut c_void, &mut win_i as *mut _ as *mut c_void,
                        &mut q8_i as *mut _ as *mut c_void, &mut fp_i as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void, &mut m_i as *mut _ as *mut c_void,
                    ];
                    f_fa2_q16.launch((nh as u32, ((m_fa + 15) / 16) as u32, 1), (256, 1, 1), 0, stream, &mut a)?;
                }
                let mut got_u16 = vec![0u16; m_fa * nh * 512];
                d_ctx_fa.download_async(&mut got_u16, stream)?;
                stream.synchronize()?;
                let got_f32: Vec<f32> = got_u16.iter().map(|&b| fp16_to_fp32(b)).collect();
                let err_p = rel_l2_f32(&got_f32, &oracle_p);
                if err_p > 3.0e-3 {
                    return Err(format!("k_mla_prefill_fa2_tc_q16 (paged) M={m_fa} kv_q8={kv_q8} failed: rel_l2={err_p:.3e}"));
                }

                let (window, swa_ring, p0_swa) = (16usize, 1usize, 18usize);
                let mut oracle_s = vec![0.0f32; m_fa * nh * 512];
                for m in 0..m_fa {
                    let pos = p0_swa + m;
                    let lo = (pos + 1).saturating_sub(window);
                    let mut rows: Vec<&[f64]> = Vec::new();
                    for kp in lo..=pos {
                        let slot = if kp >= p0_swa {
                            stage_slot_base + (kp - p0_swa)
                        } else {
                            swa_ring * window + (kp % window)
                        };
                        rows.push(&kv_ref[slot]);
                    }
                    for h in 0..nh {
                        let o = oracle_mla_attn_row_f64(&q_hm_f32[(h * m_fa + m) * 576..(h * m_fa + m + 1) * 576], &rows, sinks[h]);
                        for d in 0..512 { oracle_s[(m * nh + h) * 512 + d] = o[d] as f32; }
                    }
                }
                pstage = cache_ptr + (stage_slot_base * slot_b) as u64;
                p0_i = p0_swa as i32;
                sp0_i = p0_swa as i32;
                ring_i = swa_ring as i32;
                swa_i = 1i32;
                win_i = window as i32;
                // SAFETY: FA2 Q16 SWA staged ring-wrap buffers cover ring + stage_opt[0..m_fa].
                unsafe {
                    let mut a: [*mut c_void; 16] = [
                        &mut pq as *mut _ as *mut c_void, &mut pcache as *mut _ as *mut c_void,
                        &mut pstage as *mut _ as *mut c_void, &mut psinks as *mut _ as *mut c_void,
                        &mut pout as *mut _ as *mut c_void, &mut pbt as *mut _ as *mut c_void,
                        &mut p0_i as *mut _ as *mut c_void, &mut sp0_i as *mut _ as *mut c_void,
                        &mut ring_i as *mut _ as *mut c_void, &mut bs_i as *mut _ as *mut c_void,
                        &mut swa_i as *mut _ as *mut c_void, &mut win_i as *mut _ as *mut c_void,
                        &mut q8_i as *mut _ as *mut c_void, &mut fp_i as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void, &mut m_i as *mut _ as *mut c_void,
                    ];
                    f_fa2_q16.launch((nh as u32, ((m_fa + 15) / 16) as u32, 1), (256, 1, 1), 0, stream, &mut a)?;
                }
                d_ctx_fa.download_async(&mut got_u16, stream)?;
                stream.synchronize()?;
                let got_f32_s: Vec<f32> = got_u16.iter().map(|&b| fp16_to_fp32(b)).collect();
                let err_s = rel_l2_f32(&got_f32_s, &oracle_s);
                if err_s > 3.0e-3 {
                    return Err(format!("k_mla_prefill_fa2_tc_q16 (SWA) M={m_fa} kv_q8={kv_q8} failed: rel_l2={err_s:.3e}"));
                }
            }
        }
        println!("  PASS k_mla_prefill_fa2_tc_q16 (paged + SWA staged ring-wrap, NH=20, M=16,25, kv_q8=0/1)");
    }

    {
        let d_dim = HY4_D;
        let n_req = 4usize;
        let h_stride = 2usize;
        let n_rings = 6usize;
        let eps = 1e-6f32;
        let ring_ids: [i32; 4] = [3, 1, 5, 2];
        let mut h_buf = vec![0.0f32; n_req * h_stride * d_dim];
        let mut h_slots = vec![0.0f32; n_rings * d_dim];
        let mut enorm = vec![0.0f32; d_dim];
        let mut hnorm = vec![0.0f32; d_dim];
        let mut gate = vec![0.0f32; d_dim];
        let mut delta = vec![0.0f32; n_req * d_dim];
        for v in &mut h_buf { *v = rng.next_f32(1.0); }
        for v in &mut h_slots { *v = rng.next_f32(1.0); }
        for v in &mut enorm { *v = 0.5 + rng.next_f32(0.4); }
        for v in &mut hnorm { *v = 0.5 + rng.next_f32(0.4); }
        for v in &mut gate { *v = rng.next_f32(0.5); }
        for v in &mut delta { *v = rng.next_f32(0.8); }

        let d_h = ctx.alloc_bytes(h_buf.len() * 4)?;
        let d_hs = ctx.alloc_bytes(h_slots.len() * 4)?;
        let d_rids = ctx.alloc_bytes(ring_ids.len() * 4)?;
        let d_en = ctx.alloc_bytes(enorm.len() * 4)?;
        let d_hn = ctx.alloc_bytes(hnorm.len() * 4)?;
        let d_hcin = ctx.alloc_bytes(n_req * 2 * d_dim * 4)?;
        let d_q = ctx.alloc_bytes(n_req * 2 * d_dim * 2)?;
        let d_d = ctx.alloc_bytes(n_req * ((2 * d_dim) / 64) * 16)?;
        let d_gate = ctx.alloc_bytes(gate.len() * 4)?;
        let d_del = ctx.alloc_bytes(delta.len() * 4)?;
        d_h.upload_async(&h_buf, stream)?;
        d_hs.upload_async(&h_slots, stream)?;
        d_rids.upload_async(&ring_ids, stream)?;
        d_en.upload_async(&enorm, stream)?;
        d_hn.upload_async(&hnorm, stream)?;
        d_gate.upload_async(&gate, stream)?;
        d_del.upload_async(&delta, stream)?;

        for &fp16_r in &[0i32, 1i32] {
            let mut ref_hcin = vec![0.0f32; n_req * 2 * d_dim];
            for ri in 0..n_req {
                let er = &h_buf[(ri * h_stride) * d_dim..(ri * h_stride + 1) * d_dim];
                let hr = &h_slots[(ring_ids[ri] as usize) * d_dim..(ring_ids[ri] as usize + 1) * d_dim];
                let se: f64 = er.iter().map(|&v| (v as f64) * (v as f64)).sum();
                let sh: f64 = hr.iter().map(|&v| (v as f64) * (v as f64)).sum();
                let ie = 1.0 / (se / d_dim as f64 + eps as f64).sqrt();
                let ih = 1.0 / (sh / d_dim as f64 + eps as f64).sqrt();
                for j in 0..d_dim {
                    let mut ve = ((er[j] as f64) * ie * (enorm[j] as f64)) as f32;
                    let mut vh = ((hr[j] as f64) * ih * (hnorm[j] as f64)) as f32;
                    if fp16_r != 0 {
                        ve = fp16_to_fp32(fp32_to_fp16_bits(ve));
                        vh = fp16_to_fp32(fp32_to_fp16_bits(vh));
                    }
                    ref_hcin[ri * 2 * d_dim + j] = ve;
                    ref_hcin[ri * 2 * d_dim + d_dim + j] = vh;
                }
            }
            for &hi in &[1i32, 0i32] {
                let (mut ph, mut phs, mut prid, mut pen, mut phn, mut phc, mut pq, mut pd) = (
                    d_h.as_device_ptr(), d_hs.as_device_ptr(), d_rids.as_device_ptr(),
                    d_en.as_device_ptr(), d_hn.as_device_ptr(), d_hcin.as_device_ptr(),
                    d_q.as_device_ptr(), d_d.as_device_ptr(),
                );
                let (mut di, mut sti, mut nri, mut eps_f, mut fr, mut hii) = (
                    d_dim as i32, h_stride as i32, n_req as i32, eps, fp16_r, hi,
                );
                // SAFETY: batched mtp prep buffers match n_req=4, D=1536, h_stride=2.
                unsafe {
                    let mut a: [*mut c_void; 14] = [
                        &mut ph as *mut _ as *mut c_void, &mut phs as *mut _ as *mut c_void,
                        &mut prid as *mut _ as *mut c_void, &mut pen as *mut _ as *mut c_void,
                        &mut phn as *mut _ as *mut c_void, &mut phc as *mut _ as *mut c_void,
                        &mut pq as *mut _ as *mut c_void, &mut pd as *mut _ as *mut c_void,
                        &mut di as *mut _ as *mut c_void, &mut sti as *mut _ as *mut c_void,
                        &mut nri as *mut _ as *mut c_void, &mut eps_f as *mut _ as *mut c_void,
                        &mut fr as *mut _ as *mut c_void, &mut hii as *mut _ as *mut c_void,
                    ];
                    f_mtp_prep.launch((n_req as u32, 1, 1), (256, 1, 1), 0, stream, &mut a)?;
                }
                let mut got_hc = vec![0.0f32; n_req * 2 * d_dim];
                let mut got_q = vec![0u8; n_req * 2 * d_dim * 2];
                let mut got_d = vec![0.0f32; n_req * ((2 * d_dim) / 64) * 4];
                d_hcin.download_async(&mut got_hc, stream)?;
                d_q.download_async(&mut got_q, stream)?;
                d_d.download_async(&mut got_d, stream)?;
                stream.synchronize()?;
                let dq = dequant_q8_1_p_and_check_sum(&got_q, &got_d, n_req, 2 * d_dim, hi)?;
                let e_hc = rel_l2_f32(&got_hc, &ref_hcin);
                let e_q = rel_l2_f32(&dq, &ref_hcin);
                let tol_q = if hi == 1 { 5.0e-4 } else { 5.0e-2 };
                if e_hc > 2.0e-5 || e_q > tol_q {
                    return Err(format!(
                        "k_dfly_mtp_prep_q8_batched fp16={fp16_r} hi={hi} failed: hc={e_hc:.3e} q8={e_q:.3e}"
                    ));
                }
            }
        }

        let mut h_exp = h_buf.clone();
        for ri in 0..n_req {
            for j in 0..d_dim {
                h_exp[(ri * h_stride) * d_dim + j] += gate[j] * delta[ri * d_dim + j];
            }
        }
        let (mut ph, mut pg, mut pdel) = (d_h.as_device_ptr(), d_gate.as_device_ptr(), d_del.as_device_ptr());
        let (mut di, mut sti, mut nri) = (d_dim as i32, h_stride as i32, n_req as i32);
        // SAFETY: batched mtp add buffers match n_req=4, D=1536, h_stride=2.
        unsafe {
            let mut a: [*mut c_void; 6] = [
                &mut ph as *mut _ as *mut c_void, &mut pg as *mut _ as *mut c_void,
                &mut pdel as *mut _ as *mut c_void, &mut di as *mut _ as *mut c_void,
                &mut sti as *mut _ as *mut c_void, &mut nri as *mut _ as *mut c_void,
            ];
            f_mtp_add.launch((((d_dim + 255) / 256) as u32, n_req as u32, 1), (256, 1, 1), 0, stream, &mut a)?;
        }
        let mut h_got = vec![0.0f32; h_buf.len()];
        d_h.download_async(&mut h_got, stream)?;
        stream.synchronize()?;
        let mut odd_untouched = true;
        for ri in 0..n_req {
            let off = (ri * h_stride + 1) * d_dim;
            if h_got[off..off + d_dim].iter().zip(&h_buf[off..off + d_dim]).any(|(a, b)| a.to_bits() != b.to_bits()) {
                odd_untouched = false;
            }
        }
        let e_add = rel_l2_f32(&h_got, &h_exp);
        if !odd_untouched || e_add > 1.0e-6 {
            return Err(format!("k_dfly_mtp_add_batched failed: odd_untouched={odd_untouched} rel_l2={e_add:.3e}"));
        }
        println!("  PASS k_dfly_mtp_{{prep_q8,add}}_batched (n_req=4, stride=2, fp16=0/1, hi=0/1)");
    }

    {
        let d_dim = HY4_D;
        let m_hc = 4usize;
        let hf_stride = 2usize;
        let hf_off = 1usize;
        let vocab = 8usize;
        let eps = 1e-6f32;
        let ids: [i32; 4] = [5, 1, 7, 2];
        let embed_raw = fill_synthetic_sk_matrix(rng, SkCode::S8K, vocab, d_dim);
        let mut hf_base = vec![0.0f32; m_hc * hf_stride * d_dim];
        let mut h_norm = vec![0.0f32; d_dim];
        let mut e_norm = vec![0.0f32; d_dim];
        let mut delta = vec![0.0f32; m_hc * d_dim];
        let mut conf_w = vec![0.0f32; d_dim];
        let conf_b = [0.15f32];
        for v in &mut hf_base { *v = rng.next_f32(1.0); }
        for v in &mut h_norm { *v = 0.5 + rng.next_f32(0.4); }
        for v in &mut e_norm { *v = 0.5 + rng.next_f32(0.4); }
        for v in &mut delta { *v = rng.next_f32(0.8); }
        for v in &mut conf_w { *v = rng.next_f32(0.05); }

        let d_emb = ctx.alloc_bytes(embed_raw.len())?;
        let d_ids = ctx.alloc_bytes(ids.len() * 4)?;
        let d_hf = ctx.alloc_bytes(hf_base.len() * 4)?;
        let d_hn = ctx.alloc_bytes(h_norm.len() * 4)?;
        let d_en = ctx.alloc_bytes(e_norm.len() * 4)?;
        let d_hcin = ctx.alloc_bytes(m_hc * 2 * d_dim * 4)?;
        let d_q = ctx.alloc_bytes(m_hc * 2 * d_dim * 2)?;
        let d_d = ctx.alloc_bytes(m_hc * ((2 * d_dim) / 64) * 16)?;
        let d_del = ctx.alloc_bytes(delta.len() * 4)?;
        let d_cw = ctx.alloc_bytes(conf_w.len() * 4)?;
        let d_cb = ctx.alloc_bytes(4)?;
        let d_hcorr = ctx.alloc_bytes(m_hc * d_dim * 4)?;
        let d_conf = ctx.alloc_bytes(m_hc * 4)?;
        d_emb.upload_async(&embed_raw, stream)?;
        d_ids.upload_async(&ids, stream)?;
        d_hf.upload_async(&hf_base, stream)?;
        d_hn.upload_async(&h_norm, stream)?;
        d_en.upload_async(&e_norm, stream)?;
        d_del.upload_async(&delta, stream)?;
        d_cw.upload_async(&conf_w, stream)?;
        d_cb.upload_async(&conf_b, stream)?;

        let row_b = (d_dim / 256) * SkCode::S8K.superblock_bytes();
        let decode_s8k_row = |tok: usize| -> Vec<f64> {
            let row = &embed_raw[tok * row_b..(tok + 1) * row_b];
            let mut out = vec![0.0f64; d_dim];
            for sb in 0..(d_dim / 256) {
                let blk = &row[sb * 262..(sb + 1) * 262];
                let d_f = fp16_to_fp32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
                for g in 0..4 {
                    let eff = d_f * (blk[2 + g] as f64 / 255.0);
                    for j in 0..64 {
                        let q = blk[6 + g * 64 + j] as i8;
                        out[sb * 256 + g * 64 + j] = (q as f64) * eff;
                    }
                }
            }
            out
        };

        for &fp16_r in &[0i32, 1i32] {
            let mut ref_hcin = vec![0.0f32; m_hc * 2 * d_dim];
            for m in 0..m_hc {
                let hr = &hf_base[(m * hf_stride + hf_off) * d_dim..(m * hf_stride + hf_off + 1) * d_dim];
                let er = decode_s8k_row(ids[m] as usize);
                let sh: f64 = hr.iter().map(|&v| (v as f64) * (v as f64)).sum();
                let se: f64 = er.iter().map(|&v| v * v).sum();
                let ih = 1.0 / (sh / d_dim as f64 + eps as f64).sqrt();
                let ie = 1.0 / (se / d_dim as f64 + eps as f64).sqrt();
                for j in 0..d_dim {
                    let mut vh = ((hr[j] as f64) * ih * (h_norm[j] as f64)) as f32;
                    let mut ve = (er[j] * ie * (e_norm[j] as f64)) as f32;
                    if fp16_r != 0 {
                        vh = fp16_to_fp32(fp32_to_fp16_bits(vh));
                        ve = fp16_to_fp32(fp32_to_fp16_bits(ve));
                    }
                    ref_hcin[m * 2 * d_dim + j] = vh;
                    ref_hcin[m * 2 * d_dim + d_dim + j] = ve;
                }
            }
            for &hi in &[1i32, 0i32] {
                let (mut pe, mut pids, mut phf, mut phn, mut pen, mut phc, mut pq, mut pd) = (
                    d_emb.as_device_ptr(), d_ids.as_device_ptr(), d_hf.as_device_ptr(),
                    d_hn.as_device_ptr(), d_en.as_device_ptr(), d_hcin.as_device_ptr(),
                    d_q.as_device_ptr(), d_d.as_device_ptr(),
                );
                let (mut sti, mut offi, mut di, mut mi, mut eps_f, mut fr, mut hii) = (
                    hf_stride as i32, hf_off as i32, d_dim as i32, m_hc as i32, eps, fp16_r, hi,
                );
                // SAFETY: hc_prep_q8 buffers match S8K embed table, M=4, D=1536, stride=2, off=1.
                unsafe {
                    let mut a: [*mut c_void; 15] = [
                        &mut pe as *mut _ as *mut c_void, &mut pids as *mut _ as *mut c_void,
                        &mut phf as *mut _ as *mut c_void, &mut sti as *mut _ as *mut c_void,
                        &mut offi as *mut _ as *mut c_void, &mut phn as *mut _ as *mut c_void,
                        &mut pen as *mut _ as *mut c_void, &mut phc as *mut _ as *mut c_void,
                        &mut pq as *mut _ as *mut c_void, &mut pd as *mut _ as *mut c_void,
                        &mut di as *mut _ as *mut c_void, &mut mi as *mut _ as *mut c_void,
                        &mut eps_f as *mut _ as *mut c_void, &mut fr as *mut _ as *mut c_void,
                        &mut hii as *mut _ as *mut c_void,
                    ];
                    f_hc_prep.launch((m_hc as u32, 1, 1), (256, 1, 1), 0, stream, &mut a)?;
                }
                let mut got_hc = vec![0.0f32; m_hc * 2 * d_dim];
                let mut got_q = vec![0u8; m_hc * 2 * d_dim * 2];
                let mut got_d = vec![0.0f32; m_hc * ((2 * d_dim) / 64) * 4];
                d_hcin.download_async(&mut got_hc, stream)?;
                d_q.download_async(&mut got_q, stream)?;
                d_d.download_async(&mut got_d, stream)?;
                stream.synchronize()?;
                let dq = dequant_q8_1_p_and_check_sum(&got_q, &got_d, m_hc, 2 * d_dim, hi)?;
                let e_hc = rel_l2_f32(&got_hc, &ref_hcin);
                let e_q = rel_l2_f32(&dq, &ref_hcin);
                let tol_q = if hi == 1 { 5.0e-4 } else { 5.0e-2 };
                if e_hc > 2.0e-5 || e_q > tol_q {
                    return Err(format!(
                        "k_dfly_hc_prep_q8 fp16={fp16_r} hi={hi} failed: hc={e_hc:.3e} q8={e_q:.3e}"
                    ));
                }
            }
        }

        let sentinel = [7.25f32; 4];
        d_conf.upload_async(&sentinel, stream)?;
        let mut ref_hcorr = vec![0.0f32; m_hc * d_dim];
        let mut ref_conf = [0.0f32; 4];
        for m in 0..m_hc {
            let hr = &hf_base[(m * hf_stride + hf_off) * d_dim..(m * hf_stride + hf_off + 1) * d_dim];
            let mut dot = 0.0f64;
            for j in 0..d_dim {
                let v = hr[j] + delta[m * d_dim + j];
                ref_hcorr[m * d_dim + j] = v;
                dot += (v as f64) * (conf_w[j] as f64);
            }
            ref_conf[m] = (1.0 / (1.0 + (-(dot + conf_b[0] as f64)).exp())) as f32;
        }
        for &cc in &[0i32, 1i32] {
            let (mut phf, mut pdel, mut pcw, mut pcb, mut phcr, mut pco) = (
                d_hf.as_device_ptr(), d_del.as_device_ptr(), d_cw.as_device_ptr(),
                d_cb.as_device_ptr(), d_hcorr.as_device_ptr(), d_conf.as_device_ptr(),
            );
            let (mut sti, mut offi, mut di, mut mi, mut cci) = (
                hf_stride as i32, hf_off as i32, d_dim as i32, m_hc as i32, cc,
            );
            // SAFETY: hcorr_conf buffers match M=4, D=1536, stride=2, off=1.
            unsafe {
                let mut a: [*mut c_void; 11] = [
                    &mut phf as *mut _ as *mut c_void, &mut sti as *mut _ as *mut c_void,
                    &mut offi as *mut _ as *mut c_void, &mut pdel as *mut _ as *mut c_void,
                    &mut pcw as *mut _ as *mut c_void, &mut pcb as *mut _ as *mut c_void,
                    &mut phcr as *mut _ as *mut c_void, &mut pco as *mut _ as *mut c_void,
                    &mut di as *mut _ as *mut c_void, &mut mi as *mut _ as *mut c_void,
                    &mut cci as *mut _ as *mut c_void,
                ];
                f_hcorr.launch((m_hc as u32, 1, 1), (256, 1, 1), 0, stream, &mut a)?;
            }
            let mut got_hcorr = vec![0.0f32; m_hc * d_dim];
            let mut got_conf = [0.0f32; 4];
            d_hcorr.download_async(&mut got_hcorr, stream)?;
            d_conf.download_async(&mut got_conf, stream)?;
            stream.synchronize()?;
            let e_h = rel_l2_f32(&got_hcorr, &ref_hcorr);
            if cc == 0 {
                if e_h > 1.0e-6 || got_conf != sentinel {
                    return Err(format!("k_dfly_hcorr_conf cc=0 failed: e_h={e_h:.3e} conf={got_conf:?}"));
                }
            } else {
                let max_c = got_conf.iter().zip(&ref_conf).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                if e_h > 1.0e-6 || max_c > 1.0e-5 {
                    return Err(format!("k_dfly_hcorr_conf cc=1 failed: e_h={e_h:.3e} max_conf={max_c:.3e}"));
                }
            }
        }
        println!("  PASS k_dfly_hc_prep_q8 + k_dfly_hcorr_conf (S8K embed, M=4, stride=2/off=1, fp16=0/1, hi=0/1, cc=0/1)");
    }

    Ok(())
}
