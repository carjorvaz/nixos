//! `ti-hy4-parity`: Run 42-layer `Hy4-Flash` CPU parity against `/optane-pool/hy4-oracle/`
//! (`--mmap-experts` supported so RSS stays <= 12 GiB while live `IQ3_S + DFlash2` runs).

use std::path::PathBuf;
use std::time::Instant;

use ti_hy4::attn::AttnPrecision;
use ti_hy4::dfly2::{DraftMode, DFLY_DEFAULT_MAX_K, DFLY_KMAX};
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

fn main() {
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

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--strata" => {
                i += 1;
                strata = Some(PathBuf::from(&args[i]));
            }
            "--engram" => {
                i += 1;
                engram = Some(PathBuf::from(&args[i]));
            }
            "--oracle" => {
                i += 1;
                oracle = Some(PathBuf::from(&args[i]));
            }
            "--mmap-experts" => mmap_experts = true,
            "--kv-q8" => kv_q8 = true,
            "--fp16-act" => fp16_act = true,
            "--gpu" => use_gpu = true,
            "--no-cuda-graphs" => use_cuda_graphs = false,
            "--cuda-graphs" => use_cuda_graphs = true,
            "--prefill-chunk" => {
                i += 1;
                prefill_chunk = args[i].parse().expect("valid --prefill-chunk");
            }
            "--prefill-cpu-frac" => {
                i += 1;
                prefill_cpu_frac = args[i].parse::<f32>().expect("valid --prefill-cpu-frac").clamp(0.0, 1.0);
            }
            "--vcache-frac" => {
                i += 1;
                vcache_frac = args[i].parse::<f32>().expect("valid --vcache-frac").clamp(0.0, 0.8);
            }
            "--vcache-decay" => {
                i += 1;
                vcache_decay = args[i].parse::<f64>().expect("valid --vcache-decay");
            }
            "--vcache-max-swaps" => {
                i += 1;
                vcache_max_swaps = args[i].parse::<usize>().expect("valid --vcache-max-swaps");
            }
            "--pcie-miss-frac" => {
                i += 1;
                pcie_miss_frac = args[i].parse::<f32>().expect("valid --pcie-miss-frac");
            }
            "--moe-act" => {
                i += 1;
                match args[i].as_str() {
                    "q8" | "Q8" => moe_hi = false,
                    "hi" | "HI" => moe_hi = true,
                    other => {
                        eprintln!("unknown --moe-act: {other}");
                        std::process::exit(2);
                    }
                }
            }
            "--dfly-max-k" => {
                i += 1;
                dfly_max_k = args[i].parse::<usize>().expect("valid --dfly-max-k").clamp(1, DFLY_KMAX);
            }
            "--draft" => {
                i += 1;
                draft_mode = DraftMode::parse(&args[i]).expect("valid --draft off|dfly2");
            }
            "--dfly-conf" => {
                i += 1;
                dfly_conf = args[i].parse().expect("valid --dfly-conf");
            }
            "--expert-profile" => {
                i += 1;
                expert_profile = Some(PathBuf::from(&args[i]));
            }
            "--record-expert-profile" => {
                i += 1;
                record_expert_profile = Some(PathBuf::from(&args[i]));
            }
            "--vram-experts-mib" => {
                i += 1;
                vram_experts_mib = args[i].parse().expect("valid --vram-experts-mib");
            }
            "--max-kv-tokens" => {
                i += 1;
                max_kv_tokens = args[i].parse().expect("valid --max-kv-tokens");
            }
            "--gen" => {
                i += 1;
                gen_steps = args[i].parse().expect("valid --gen");
            }
            "--threads" => {
                i += 1;
                threads = args[i].parse().expect("valid --threads");
            }
            "--swa-wrap-check" => swa_wrap_check = true,
            "-h" | "--help" => {
                println!(
                    "Usage: ti-hy4-parity --strata PATH --engram PATH --oracle DIR [--gpu] [--no-cuda-graphs] [--prefill-chunk 256] [--prefill-cpu-frac 0.70] [--vcache-frac 0.35] [--moe-act hi|q8] [--draft off|dfly2] [--dfly-max-k 3] [--dfly-conf 0.30] [--expert-profile PATH] [--record-expert-profile PATH] [--vram-experts-mib 0] [--max-kv-tokens 8192] [--mmap-experts] [--kv-q8] [--fp16-act] [--gen 8] [--threads 12]"
                );
                return;
            }
            other => {
                eprintln!("unknown arg: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let strata_path = strata.expect("--strata is required");
    let oracle_dir = oracle.expect("--oracle is required");
    let prompt_ids = parse_ids_file(&oracle_dir.join("prompt_ids.txt"))
        .expect("parse prompt_ids.txt");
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
        )
        .expect("load Hy4GpuRuntime");
        gpu.set_precision(AttnPrecision { kv_q8, fp16_act });
        if swa_wrap_check {
            let synth: Vec<i32> = (0..600)
                .map(|idx| prompt_ids[idx % prompt_ids.len()])
                .collect();
            let vocab = gpu.cfg().vocab;
            let orig_chunk = gpu.prefill_chunk;

            // Compare chunk >= 600 (crosses pos=512 inside 1 step) vs chunk = 128 (never crosses pos=512, same cuBLAS path)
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
            return;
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
        return;
    }

    let mut rt = Hy4Runtime::load(
        &strata_path,
        engram.as_deref(),
        mmap_experts,
        threads,
    )
    .expect("load Hy4Runtime");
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

    // Greedy decode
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
}
