use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use ti_format::gguf::GgmlType;
use ti_format::json::{parse_json, JVal};
use ti_qwen4::config::{Qwen4KvQuant, Qwen4RuntimeConfig};
use ti_qwen4::cpu_iq::{active_isa_label, Qwen4CpuPool};
use ti_qwen4::moe::OwnedCpuMoe;
use ti_qwen4::quants::f32_to_f16;
use ti_qwen4::runtime::telemetry::verify_qwen4_sm75_kernels;
use ti_qwen4::runtime::Qwen4Runtime;

const QWEN_EOS_IM_END: i32 = 248_046;
const QWEN_EOS_EOT: i32 = 248_044;

struct CliArgs {
    gguf: Option<String>,
    ple_gguf: Option<String>,
    ref_json: Option<String>,
    case_filter: Option<String>,
    kernel_self_test: bool,
    cpu_self_test: bool,
    qsa_kv_host: bool,
    deterministic: bool,
    no_graphs: bool,
    max_context: Option<usize>,
    bench_decode: Option<usize>,
    kv_quant: Option<Qwen4KvQuant>,
    hc_q8: Option<bool>,
    kv_rot: Option<bool>,
    kv_grow: Option<bool>,
    decode_pcie_auto: Option<bool>,
    vcache_max_swaps: Option<usize>,
    mtp_draft_len: Option<usize>,
    dflash2: Option<PathBuf>,
    dflash2_max_k: Option<usize>,
    device_id: i32,
}

fn print_usage() {
    println!("Usage: ti_qwen4_parity [OPTIONS]");
    println!("  --gguf <path>            Path to Qwen4/QFN GGUF (or shard 00001-of-N)");
    println!("  --ple-gguf <path>        Optional explicit PLE GGUF path check");
    println!("  --ref-json <path>        Path to strata/llama.cpp reference JSON");
    println!("  --case <id>              Run only the named reference case ID");
    println!("  --kernel-self-test       Run live sm_75 CUDA kernel parity self-test");
    println!("  --cpu-self-test          Run offline CPU MoE R4 + async bg parity test");
    println!("  --qsa-kv-host            Place QSA KV + indexer pool in Zone-B Host-UVA");
    println!("  --max-context <N>        Override maximum context length");
    println!("  --kv-quant <q>           KV quant: int8 | q8_0 | f16 (>= 8-bit)");
    println!("  --hc-q8 / --no-hc-q8     Quantize BF16 hyper-connection weights to Q8_0 (default: off)");
    println!("  --kv-rot / --no-kv-rot   Lossless FWHT-256 QSA KV rotation before >=8-bit quant (default: off)");
    println!("  --kv-grow / --no-kv-grow Elastic VMM KV growth from 16K so spare VRAM feeds vcache (default: on)");
    println!("  --decode-pcie-auto       Auto-balance decode miss PCIe vs CPU split (default: on)");
    println!("  --no-decode-pcie-auto    Disable decode miss PCIe auto-balancing");
    println!("  --vcache-max-swaps <N>   Max vcache swaps per layer per step (0..=512)");
    println!("  --mtp-draft-len <N>      Override MTP draft length");
    println!("  --dflash2 <path>         Path to QFN DFlash2 DF2P .pack drafter");
    println!("  --dflash2-max-k <N>      Override DFlash2 max draft depth (0..=7)");
    println!("  --bench-decode <N>       Run N steady-state greedy decode tokens");
    println!("  --deterministic          Disable dynamic vcache swaps during run");
    println!("  --no-graphs              Disable CUDA graph capture");
    println!("  --device <id>            CUDA device index (default: 0)");
    println!("  -h, --help               Show this help");
}

fn parse_args() -> Result<Option<CliArgs>, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut out = CliArgs {
        gguf: None,
        ple_gguf: None,
        ref_json: None,
        case_filter: None,
        kernel_self_test: false,
        cpu_self_test: false,
        qsa_kv_host: false,
        deterministic: false,
        no_graphs: false,
        max_context: None,
        bench_decode: None,
        kv_quant: None,
        hc_q8: None,
        kv_rot: None,
        kv_grow: None,
        decode_pcie_auto: None,
        vcache_max_swaps: None,
        mtp_draft_len: None,
        dflash2: None,
        dflash2_max_k: None,
        device_id: 0,
    };

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(None);
            }
            "--gguf" => {
                let v = args.get(i + 1).ok_or("--gguf requires a path")?;
                out.gguf = Some(v.clone());
                i += 2;
            }
            "--ple-gguf" => {
                let v = args.get(i + 1).ok_or("--ple-gguf requires a path")?;
                out.ple_gguf = Some(v.clone());
                i += 2;
            }
            "--ref-json" => {
                let v = args.get(i + 1).ok_or("--ref-json requires a path")?;
                out.ref_json = Some(v.clone());
                i += 2;
            }
            "--case" => {
                let v = args.get(i + 1).ok_or("--case requires an id")?;
                out.case_filter = Some(v.clone());
                i += 2;
            }
            "--kernel-self-test" => {
                out.kernel_self_test = true;
                i += 1;
            }
            "--cpu-self-test" => {
                out.cpu_self_test = true;
                i += 1;
            }
            "--qsa-kv-host" => {
                out.qsa_kv_host = true;
                i += 1;
            }
            "--deterministic" => {
                out.deterministic = true;
                i += 1;
            }
            "--no-graphs" => {
                out.no_graphs = true;
                i += 1;
            }
            "--max-context" => {
                let v = args.get(i + 1).ok_or("--max-context requires an integer")?;
                let n = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --max-context {v:?}: {e}"))?;
                out.max_context = Some(n);
                i += 2;
            }
            "--bench-decode" => {
                let v = args.get(i + 1).ok_or("--bench-decode requires an integer")?;
                let n = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --bench-decode {v:?}: {e}"))?;
                out.bench_decode = Some(n);
                i += 2;
            }
            "--kv-quant" => {
                let v = args.get(i + 1).ok_or("--kv-quant requires a value")?;
                let q = Qwen4KvQuant::parse(v)
                    .ok_or_else(|| format!("invalid --kv-quant {v:?} (expected int8|q8_0|f16)"))?;
                out.kv_quant = Some(q);
                i += 2;
            }
            "--hc-q8" => {
                out.hc_q8 = Some(true);
                i += 1;
            }
            "--no-hc-q8" => {
                out.hc_q8 = Some(false);
                i += 1;
            }
            "--kv-rot" => {
                out.kv_rot = Some(true);
                i += 1;
            }
            "--no-kv-rot" => {
                out.kv_rot = Some(false);
                i += 1;
            }
            "--kv-grow" => {
                out.kv_grow = Some(true);
                i += 1;
            }
            "--no-kv-grow" => {
                out.kv_grow = Some(false);
                i += 1;
            }
            "--decode-pcie-auto" => {
                out.decode_pcie_auto = Some(true);
                i += 1;
            }
            "--no-decode-pcie-auto" => {
                out.decode_pcie_auto = Some(false);
                i += 1;
            }
            "--vcache-max-swaps" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--vcache-max-swaps requires an integer")?;
                let n = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --vcache-max-swaps {v:?}: {e}"))?;
                out.vcache_max_swaps = Some(n);
                i += 2;
            }
            "--mtp-draft-len" => {
                let v = args.get(i + 1).ok_or("--mtp-draft-len requires an integer")?;
                let n = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --mtp-draft-len {v:?}: {e}"))?;
                out.mtp_draft_len = Some(n);
                i += 2;
            }
            "--dflash2" => {
                let v = args.get(i + 1).ok_or("--dflash2 requires a path")?;
                out.dflash2 = Some(PathBuf::from(v));
                i += 2;
            }
            "--dflash2-max-k" => {
                let v = args.get(i + 1).ok_or("--dflash2-max-k requires an integer")?;
                let n = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --dflash2-max-k {v:?}: {e}"))?;
                out.dflash2_max_k = Some(n);
                i += 2;
            }
            "--device" => {
                let v = args.get(i + 1).ok_or("--device requires an integer")?;
                let d = v
                    .parse::<i32>()
                    .map_err(|e| format!("invalid --device {v:?}: {e}"))?;
                out.device_id = d;
                i += 2;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    if !out.kernel_self_test && !out.cpu_self_test && out.gguf.is_none() {
        return Err("provide --gguf <path>, --kernel-self-test, or --cpu-self-test".to_string());
    }
    Ok(Some(out))
}

fn fill_synth_quant(seed: u64, ty: GgmlType, n_rows: usize, k_cols: usize) -> Vec<u8> {
    let rb = ty.nbytes(k_cols).expect("valid quant row bytes");
    let mut buf = vec![0u8; n_rows * rb];
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    for b in &mut buf {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *b = (s & 0xff) as u8;
    }
    let scale = f32_to_f16(0.25).to_le_bytes();
    for row in buf.chunks_exact_mut(rb) {
        let blk_sz = match ty {
            GgmlType::Q2_0 | GgmlType::IQ4_NL => 18,
            GgmlType::IQ2_S => 82,
            GgmlType::IQ3_XXS => 98,
            GgmlType::IQ3_S => 110,
            GgmlType::IQ4_XS => 136,
            _ => continue,
        };
        for blk in row.chunks_exact_mut(blk_sz) {
            blk[0..2].copy_from_slice(&scale);
        }
    }
    buf
}

fn run_cpu_moe_bg_self_test() -> Result<(), String> {
    let pool = Qwen4CpuPool::global(4);
    let specs = [
        (512usize, 640usize, GgmlType::IQ2_S, GgmlType::IQ3_S, GgmlType::Q2_0),
        (512, 640, GgmlType::IQ3_XXS, GgmlType::IQ4_XS, GgmlType::IQ4_NL),
        (512, 512, GgmlType::IQ3_S, GgmlType::IQ3_S, GgmlType::IQ3_S),
    ];
    let mut cases = 0usize;
    let mut max_diff = 0.0f32;
    for (si, &(d, ff, g_ty, u_ty, d_ty)) in specs.iter().enumerate() {
        let n_exp = 4usize;
        let g_buf = fill_synth_quant(0x100 + si as u64, g_ty, n_exp * ff, d);
        let u_buf = fill_synth_quant(0x200 + si as u64, u_ty, n_exp * ff, d);
        let d_buf = fill_synth_quant(0x300 + si as u64, d_ty, n_exp * d, ff);
        let mut moe = OwnedCpuMoe::new_synthetic_layer(
            d, ff, n_exp, 2, g_ty, g_buf, u_ty, u_buf, d_ty, d_buf, true,
        )?;
        for &m in &[1usize, 2, 4, 8] {
            let x: Vec<f32> = (0..m * d)
                .map(|i| (((i * 29 + si * 7 + m * 13) % 89) as f32 - 44.0) * 0.015)
                .collect();
            let mut jobs = Vec::with_capacity(m * 2);
            for t in 0..m {
                jobs.push((t, t % n_exp, 0.6));
                jobs.push((t, (t + 1) % n_exp, 0.4));
            }
            let mut out_fg = vec![0.0f32; m * d];
            let mut out_bg = vec![0.0f32; m * d];
            moe.dispatch.eval_layer_batch(pool, 0, &x, m, &jobs, &mut out_fg);
            // SAFETY: x, jobs, and out_bg stay pinned on stack until finish_bg completes immediately below.
            unsafe {
                moe.dispatch
                    .launch_layer_batch_bg(pool, 0, &x, m, &jobs, &mut out_bg);
            }
            moe.dispatch.finish_bg(pool);
            for (i, (&a, &b)) in out_fg.iter().zip(out_bg.iter()).enumerate() {
                let diff = (a - b).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
                if a.to_bits() != b.to_bits() {
                    return Err(format!(
                        "CPU MoE bg vs fg mismatch spec={si} m={m} i={i} fg={a} bg={b}"
                    ));
                }
            }
            cases += 1;
        }
    }
    println!(
        "QWEN4_CPU_MOE_BG_OK cases={cases} max_abs_diff={max_diff:.6e} isa={}",
        active_isa_label()
    );
    Ok(())
}

struct Top1Stats {
    token_id: i32,
    logprob: f64,
    margin: f64,
}

fn analyze_logits_top1(logits: &[f32]) -> Top1Stats {
    if logits.is_empty() {
        return Top1Stats {
            token_id: 0,
            logprob: f64::NEG_INFINITY,
            margin: 0.0,
        };
    }
    let mut best_i = 0usize;
    let mut best_v = f64::NEG_INFINITY;
    let mut second_v = f64::NEG_INFINITY;
    for (i, &val) in logits.iter().enumerate() {
        let v = val as f64;
        if v > best_v {
            second_v = best_v;
            best_v = v;
            best_i = i;
        } else if v > second_v {
            second_v = v;
        }
    }
    let mut sum_exp = 0.0f64;
    for &val in logits {
        let d = (val as f64) - best_v;
        if d > -60.0 {
            sum_exp += d.exp();
        }
    }
    let logprob = -sum_exp.ln();
    let margin = if second_v.is_finite() {
        best_v - second_v
    } else {
        0.0
    };
    Top1Stats {
        token_id: best_i as i32,
        logprob,
        margin,
    }
}

fn parse_i32_arr(v: &JVal) -> Result<Vec<i32>, String> {
    let arr = v.as_arr()?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(item.as_i64()? as i32);
    }
    Ok(out)
}

fn parse_opt_i32_arr(v: &JVal) -> Vec<Option<i32>> {
    let Ok(arr) = v.as_arr() else {
        return Vec::new();
    };
    arr.iter()
        .map(|item| match item {
            JVal::Null => None,
            _ => item.as_i64().ok().map(|x| x as i32),
        })
        .collect()
}

fn parse_ref_logprobs(v: &JVal) -> Vec<Option<f64>> {
    let Ok(arr) = v.as_arr() else {
        return Vec::new();
    };
    arr.iter()
        .map(|item| item.get("logprob").and_then(|lp| lp.as_f64().ok()))
        .collect()
}

fn run_ref_json_parity(
    rt: &mut Qwen4Runtime,
    ref_path: &str,
    case_filter: Option<&str>,
) -> Result<(), String> {
    let bytes = std::fs::read(ref_path)
        .map_err(|e| format!("failed reading ref-json {ref_path}: {e}"))?;
    let root = parse_json(&bytes, false)?;
    let cases = root.req("cases")?.as_arr()?;

    let mut total_cases = 0usize;
    let mut exact_cases = 0usize;
    let mut total_ref_tokens = 0usize;
    let mut total_matched_tokens = 0usize;
    let mut sum_pf_tps = 0.0f64;
    let mut sum_dec_tps = 0.0f64;
    let mut dec_tps_cases = 0usize;

    for case in cases {
        let id = case.req("id")?.as_str()?;
        if let Some(filt) = case_filter {
            if id != filt {
                continue;
            }
        }
        let prompt_ids = parse_i32_arr(case.req("prompt_ids")?)?;
        let max_tokens = case
            .get("max_tokens")
            .and_then(|v| v.as_u64().ok())
            .unwrap_or(32) as usize;
        let retok = case
            .get("output_ids_retok")
            .and_then(|v| parse_i32_arr(v).ok())
            .unwrap_or_default();
        let from_lp = case
            .get("output_ids_from_logprobs")
            .map(parse_opt_i32_arr)
            .unwrap_or_default();
        let ref_lps = case
            .get("logprobs")
            .map(parse_ref_logprobs)
            .unwrap_or_default();

        let ref_ids: Vec<Option<i32>> = if !retok.is_empty() {
            retok.iter().map(|&t| Some(t)).collect()
        } else if !from_lp.is_empty() {
            from_lp
        } else {
            Vec::new()
        };
        let target_steps = if !ref_ids.is_empty() {
            ref_ids.len()
        } else {
            max_tokens.max(1)
        };

        rt.reset_slot(0)?;
        let t_pf = Instant::now();
        let mut logits = rt.forward_chunk_for_slot(0, &prompt_ids)?;
        let pf_s = t_pf.elapsed().as_secs_f64().max(1e-9);
        let pf_tps = (prompt_ids.len() as f64) / pf_s;

        let mut gen_ids = Vec::with_capacity(target_steps);
        let mut gen_lps = Vec::with_capacity(target_steps);
        let mut gen_margins = Vec::with_capacity(target_steps);
        let t_dec = Instant::now();
        let mut dec_steps = 0usize;

        for step in 0..target_steps {
            let st = analyze_logits_top1(&logits);
            gen_ids.push(st.token_id);
            gen_lps.push(st.logprob);
            gen_margins.push(st.margin);
            let is_eos = st.token_id == QWEN_EOS_IM_END || st.token_id == QWEN_EOS_EOT;
            if is_eos && ref_ids.is_empty() {
                break;
            }
            if step + 1 < target_steps {
                logits = rt.forward_token_slot(0, st.token_id)?;
                dec_steps += 1;
            }
        }
        let dec_s = t_dec.elapsed().as_secs_f64().max(1e-9);
        let dec_tps = if dec_steps > 0 {
            (dec_steps as f64) / dec_s
        } else {
            0.0
        };

        let mut comparable = 0usize;
        let mut matched = 0usize;
        let mut prefix_match = 0usize;
        let mut prefix_open = true;
        let mut first_div: Option<(usize, i32, i32, f64, f64)> = None;
        let mut max_lp_err = 0.0f64;

        for (step, &ref_opt) in ref_ids.iter().enumerate() {
            let Some(ref_tok) = ref_opt else {
                continue;
            };
            comparable += 1;
            let got_tok = gen_ids.get(step).copied().unwrap_or(-1);
            let got_lp = gen_lps.get(step).copied().unwrap_or(f64::NAN);
            let got_margin = gen_margins.get(step).copied().unwrap_or(0.0);
            if got_tok == ref_tok {
                matched += 1;
                if prefix_open {
                    prefix_match += 1;
                }
                if let Some(Some(rlp)) = ref_lps.get(step) {
                    let e = (got_lp - *rlp).abs();
                    if e > max_lp_err {
                        max_lp_err = e;
                    }
                }
            } else {
                prefix_open = false;
                if first_div.is_none() {
                    first_div = Some((step, got_tok, ref_tok, got_lp, got_margin));
                }
            }
        }

        total_cases += 1;
        total_ref_tokens += comparable;
        total_matched_tokens += matched;
        if comparable == 0 || matched == comparable {
            exact_cases += 1;
        }
        sum_pf_tps += pf_tps;
        if dec_steps > 0 {
            sum_dec_tps += dec_tps;
            dec_tps_cases += 1;
        }

        let div_str = match first_div {
            None => "none".to_string(),
            Some((s, g, r, lp, mg)) => {
                format!("step={s}(got={g},ref={r},lp={lp:.4},margin={mg:.4})")
            }
        };
        println!(
            "CASE id={id} prompt={} gen={} ref={} match={matched}/{comparable} prefix={prefix_match} first_div={div_str} max_lp_err={max_lp_err:.4} prefill_tps={pf_tps:.1} decode_tps={dec_tps:.2}",
            prompt_ids.len(),
            gen_ids.len(),
            comparable
        );
        if first_div.is_some() || comparable == 0 {
            let show = gen_ids.len().min(12);
            println!("  gen_head={:?}", &gen_ids[..show]);
            if !ref_ids.is_empty() {
                let rshow = ref_ids.len().min(12);
                println!("  ref_head={:?}", &ref_ids[..rshow]);
            }
        }
    }

    let avg_pf = if total_cases > 0 {
        sum_pf_tps / (total_cases as f64)
    } else {
        0.0
    };
    let avg_dec = if dec_tps_cases > 0 {
        sum_dec_tps / (dec_tps_cases as f64)
    } else {
        0.0
    };
    let tel = rt.phase_telemetry();
    println!(
        "QWEN4_PARITY_SUMMARY cases={total_cases} matched_tokens={total_matched_tokens}/{total_ref_tokens} exact_cases={exact_cases}/{total_cases} avg_prefill_tps={avg_pf:.1} avg_decode_tps={avg_dec:.2} vram_mib={} vcache_hits={} vcache_misses={} vcache_swaps={}",
        tel.vram_bytes >> 20,
        tel.vcache_hits,
        tel.vcache_misses,
        tel.vcache_swaps
    );
    Ok(())
}

fn run_bench_decode(rt: &mut Qwen4Runtime, n_tokens: usize) -> Result<(), String> {
    if n_tokens == 0 {
        return Ok(());
    }
    rt.reset_slot(0)?;
    let seed_prompt = [151_644i32, 872, 198, 3838, 374, 220, 17, 489, 17, 30, 151_645, 198];
    let safe_prompt: Vec<i32> = seed_prompt
        .iter()
        .map(|&t| if (t as usize) < rt.vocab_size { t } else { 1 })
        .collect();
    let mut logits = rt.forward_chunk_for_slot(0, &safe_prompt)?;
    let t0 = Instant::now();
    let mut last_tok = analyze_logits_top1(&logits).token_id;
    for _ in 0..n_tokens {
        logits = rt.forward_token_slot(0, last_tok)?;
        last_tok = analyze_logits_top1(&logits).token_id;
    }
    let elapsed = t0.elapsed();
    let tps = (n_tokens as f64) / elapsed.as_secs_f64().max(1e-9);
    let tel = rt.phase_telemetry();
    println!(
        "QWEN4_BENCH_DECODE tokens={n_tokens} elapsed_ms={:.2} decode_tps={tps:.2} vram_mib={} ple_us={} gdn_us={} qsa_us={} moe_gpu_us={} moe_cpu_us={} trunk_us={} vcache_hits={} vcache_misses={} vcache_swaps={} graph_launches={}",
        elapsed.as_secs_f64() * 1000.0,
        tel.vram_bytes >> 20,
        tel.ple_us,
        tel.gdn_us,
        tel.qsa_us,
        tel.moe_gpu_us,
        tel.moe_cpu_us,
        tel.trunk_us,
        tel.vcache_hits,
        tel.vcache_misses,
        tel.vcache_swaps,
        tel.graph_launches
    );
    Ok(())
}

fn run_main() -> Result<(), String> {
    let Some(cli) = parse_args()? else {
        return Ok(());
    };

    if cli.cpu_self_test {
        run_cpu_moe_bg_self_test()?;
    }

    if cli.kernel_self_test {
        let rep = verify_qwen4_sm75_kernels(cli.device_id)?;
        println!(
            "QWEN4_GPU_KERNELS_OK checked_quants={} max_gemv_rel_err={:.6e} max_soa16_rel_err={:.6e} max_gdn_wy_err={:.6e}",
            rep.checked_quants, rep.max_gemv_rel_err, rep.max_soa16_rel_err, rep.max_gdn_wy_err
        );
    }

    if let Some(gguf_path) = &cli.gguf {
        if let Some(ple_path) = &cli.ple_gguf {
            if !Path::new(ple_path).is_file() {
                return Err(format!("--ple-gguf not found: {ple_path}"));
            }
            println!("QWEN4_PLE_GGUF_VERIFIED path={ple_path}");
        }
        let mut rt_cfg = Qwen4RuntimeConfig::from_env()?;
        if cli.qsa_kv_host {
            rt_cfg.qsa_kv_host = true;
        }
        if cli.deterministic {
            rt_cfg.deterministic = true;
        }
        if cli.no_graphs {
            rt_cfg.use_cuda_graphs = false;
        }
        if let Some(mc) = cli.max_context {
            rt_cfg.max_context = Some(mc);
        }
        if let Some(kq) = cli.kv_quant {
            rt_cfg.kv_quant = kq;
        }
        if let Some(hc_q8) = cli.hc_q8 {
            rt_cfg.hc_q8 = hc_q8;
        }
        if let Some(kv_rot) = cli.kv_rot {
            rt_cfg.kv_rot = kv_rot;
        }
        if let Some(kv_grow) = cli.kv_grow {
            rt_cfg.kv_grow = kv_grow;
        }
        if let Some(pcie_auto) = cli.decode_pcie_auto {
            rt_cfg.decode_pcie_auto = pcie_auto;
        }
        if let Some(swaps) = cli.vcache_max_swaps {
            rt_cfg.vcache_max_swaps = swaps;
        }
        if let Some(ml) = cli.mtp_draft_len {
            rt_cfg.mtp_draft_len = ml;
        }
        if let Some(df_path) = &cli.dflash2 {
            rt_cfg.dflash2_path = Some(df_path.clone());
        }
        if let Some(df_k) = cli.dflash2_max_k {
            rt_cfg.dflash2_max_k = df_k;
        }
        rt_cfg.validate()?;

        let t_load = Instant::now();
        let mut rt = Qwen4Runtime::load_with_config(Path::new(gguf_path), cli.device_id, rt_cfg)?;
        let load_s = t_load.elapsed().as_secs_f64();
        println!(
            "QWEN4_LOADED variant={:?} layers={} vocab={} max_ctx={} vram_mib={} full_resident={} vcache_slots={} ple={} mtp={} dflash2={} dflash2_max_k={} qsa_kv_host={} hc_q8={} kv_rot={} kv_grow={} pcie_auto={} swaps={} load_s={load_s:.2}",
            rt.variant,
            rt.cfg.n_layer,
            rt.vocab_size,
            rt.max_ctx,
            rt.vram_bytes() >> 20,
            rt.vcache.full_resident,
            rt.vcache.total_slots,
            rt.ple_table.is_some(),
            rt.cfg.has_mtp(),
            rt.has_dflash2(),
            rt.rt_cfg.dflash2_max_k,
            rt.rt_cfg.qsa_kv_host,
            rt.rt_cfg.hc_q8,
            rt.rt_cfg.kv_rot,
            rt.rt_cfg.kv_grow,
            rt.rt_cfg.decode_pcie_auto,
            rt.rt_cfg.vcache_max_swaps
        );

        if let Some(ref_json) = &cli.ref_json {
            run_ref_json_parity(&mut rt, ref_json, cli.case_filter.as_deref())?;
        }
        if let Some(n_bench) = cli.bench_decode {
            run_bench_decode(&mut rt, n_bench)?;
        }
    }

    Ok(())
}

fn main() -> ExitCode {
    match run_main() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("QWEN4_PARITY_ERROR: {e}");
            ExitCode::FAILURE
        }
    }
}
