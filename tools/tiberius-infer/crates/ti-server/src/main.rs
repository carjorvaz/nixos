use std::net::TcpListener;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use ti_dsv41::kv::DSV41_MAX_SPEC_M;
use ti_dsv41::runtime::{Dsv41Runtime, Dsv41RuntimeOptions};
use ti_format::gguf::GgufModel;
use ti_format::StrataFile;
use ti_hy4::dfly2::{DraftMode, DFLY_DEFAULT_MAX_K, DFLY_KMAX};
use ti_hy4::gpu_runtime::{GpuRuntimeOptions, DEFAULT_PREFILL_CHUNK};
use ti_hy4::Hy4GpuRuntime;
use ti_kv::KvDtype;
use ti_sched::{MockModelRunner, SchedulerConfig};
use ti_server::dsv41_runner::Dsv41ModelRunner;
use ti_server::http::{serve, EngineHandle, ServerConfig, MAX_ENGINE_QUEUE};
use ti_server::tokenizer::{Hy4Tokenizer, HY4_EOS_ID, HY4_THINK_CLOSE_ID};

static STOP_SIGNAL: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_sig(_sig: i32) {
    STOP_SIGNAL.store(true, Ordering::SeqCst);
}

fn install_signal_handlers() {
    extern "C" {
        fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    }
    const SIGINT: i32 = 2;
    const SIGTERM: i32 = 15;
    // SAFETY: handle_sig is async-signal-safe and only writes an AtomicBool.
    unsafe {
        signal(SIGINT, handle_sig);
        signal(SIGTERM, handle_sig);
    }
}

fn print_help() {
    println!(
        "ti-server — Zero-dependency inference server (sm_75 + AVX-512 VNNI + fsdax)\n\
         \n\
         USAGE:\n\
           ti-server --strata <PATH> [OPTIONS]\n\
           ti-server --gguf <PATH> [OPTIONS]\n\
           ti-server --mock [--host 127.0.0.1] [--port 8080]\n\
           ti-server (--strata <PATH> | --gguf <PATH>) --verify-tokenizer <TEXT>\n\
           ti-server --gguf <PATH> --record-profile-corpus <TXT> --record-expert-profile <OUT>\n\
         \n\
         OPTIONS:\n\
           --strata <PATH>             Path to Hy4-Flash .strata v1.0 container\n\
           --gguf <PATH>               Path to DeepSeek-V4.1-Flash GGUF (shard 1)\n\
           --engram <PATH>             Optional Optane fsdax Engram shard path (Hy4)\n\
           --model-id <NAME>           Served model id (default: hy4-flash / deepseek-v4.1-flash)\n\
           --host <ADDR>               Bind host (default: 127.0.0.1)\n\
           --port <PORT>               Bind port (default: 8080)\n\
           --vram-experts-mib <MIB>    Hot MoE experts pinned in VRAM (Hy4 default: 11264, GGUF: auto)\n\
           --max-kv-tokens <N>         KV capacity (default: 32768)\n\
           --max-slots <N>             Max concurrent continuous-batch slots (Hy4 default: 16; GGUF: 1)\n\
           --kv-q8                     Use Q8_0 KV cache (Hy4 default: on)\n\
           --kv-fp16                   Use Fp16 KV cache (Hy4)\n\
           --fp16-act                  Use quantized FP16 activation GEMV path (Hy4 default: on)\n\
           --fp32-act                  Disable FP16 activation GEMV (Hy4)\n\
           --mmap-experts              Stream experts via mmap instead of preloading (Hy4 default: on)\n\
           --preload-experts           Preload all MoE experts into DDR4 (Hy4)\n\
           --threads <N>               Cascade Lake MoE worker threads (default: 12)\n\
           --prefill-chunk <N>         Max batched prefill chunk size (Hy4: 2048, GGUF: 4096)\n\
           --prefill-cpu-frac <F32>    Fraction of prefill misses kept on CPU (Hy4 default: 0.75)\n\
           --prefill-pcie-frac <F32>   Fraction of prefill misses streamed over PCIe (GGUF default: 0.40)\n\
           --no-cuda-graphs            Disable decode CUDA Graph capture\n\
           --vcache-frac <F32>         Fraction of VRAM expert budget used as adaptive vcache (Hy4: 0.35)\n\
           --vcache-decay <F64>        Vcache EMA decay per step (Hy4 default: 0.992)\n\
           --vcache-max-swaps <N>      Max vcache swaps per layer per step (Hy4 default: 2)\n\
           --pcie-miss-frac <F32>      Fraction of decode misses computed over PCIe (Hy4)\n\
           --moe-act <q8|hi>           MoE activation precision: q8 (1-term) or hi (2-term, Hy4 default)\n\
           --draft <off|dfly2>         Speculative decoder mode (Hy4 default: off)\n\
           --dfly-max-k <N>            Max DFly2 draft depth 1..=7 (default: 3)\n\
           --dfly-conf <F32>           DFly2 early-stop confidence threshold (default: 0.30)\n\
           --expert-profile <PATH>     Load TIEXPROF histogram to rank VRAM experts\n\
           --record-expert-profile <P> Save TIEXPROF routing histogram during serving / corpus pass\n\
           --record-profile-corpus <F> Tokenize UTF-8 corpus file with GGUF, profile experts, save & exit\n\
           --verify-tokenizer <TEXT>   Print BPE encode/decode self-check and exit\n\
           --mock                      Run mock CPU scheduler (for tests without GPU/model)\n\
           -h, --help                  Show this help"
    );
}

fn req_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("{flag} requires a value"))
}

fn parse_arg<T: FromStr>(args: &[String], i: &mut usize, flag: &str) -> Result<T, String> {
    let raw = req_arg(args, i, flag)?;
    raw.parse::<T>()
        .map_err(|_| format!("invalid {flag}: '{raw}'"))
}

fn parse_finite_f32(args: &[String], i: &mut usize, flag: &str) -> Result<f32, String> {
    let v: f32 = parse_arg(args, i, flag)?;
    if !v.is_finite() {
        return Err(format!("{flag} must be finite"));
    }
    Ok(v)
}

fn parse_finite_f64(args: &[String], i: &mut usize, flag: &str) -> Result<f64, String> {
    let v: f64 = parse_arg(args, i, flag)?;
    if !v.is_finite() {
        return Err(format!("{flag} must be finite"));
    }
    Ok(v)
}

fn run() -> Result<(), (i32, String)> {
    let args: Vec<String> = std::env::args().collect();
    let mut strata_path: Option<PathBuf> = None;
    let mut gguf_path: Option<PathBuf> = None;
    let mut engram_path: Option<PathBuf> = None;
    let mut model_id_override: Option<String> = None;
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut vram_experts_mib: Option<usize> = None;
    let mut max_kv_tokens: usize = 32768;
    let mut max_slots: Option<usize> = None;
    let mut kv_dtype = KvDtype::Q8;
    let mut fp16_act = true;
    let mut mmap_experts = true;
    let mut threads: usize = 12;
    let mut prefill_chunk: Option<usize> = None;
    let mut prefill_cpu_frac: f32 = 0.75;
    let mut prefill_pcie_frac: Option<f32> = None;
    let mut use_cuda_graphs: bool = true;
    let mut vcache_frac: f32 = 0.35;
    let mut vcache_decay: f64 = 0.992;
    let mut vcache_max_swaps: usize = 2;
    let mut pcie_miss_frac: f32 = -1.0;
    let mut moe_hi: bool = true;
    let mut draft_mode = DraftMode::Off;
    let mut dfly_max_k: usize = DFLY_DEFAULT_MAX_K;
    let mut dfly_conf: f32 = 0.30;
    let mut expert_profile: Option<PathBuf> = None;
    let mut record_expert_profile: Option<PathBuf> = None;
    let mut record_profile_corpus: Option<PathBuf> = None;
    let mut mock = false;
    let mut verify_tok: Option<String> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            "--strata" => {
                strata_path = Some(PathBuf::from(
                    req_arg(&args, &mut i, "--strata").map_err(|e| (2, e))?,
                ));
            }
            "--gguf" => {
                gguf_path = Some(PathBuf::from(
                    req_arg(&args, &mut i, "--gguf").map_err(|e| (2, e))?,
                ));
            }
            "--engram" => {
                engram_path = Some(PathBuf::from(
                    req_arg(&args, &mut i, "--engram").map_err(|e| (2, e))?,
                ));
            }
            "--model-id" => {
                model_id_override = Some(
                    req_arg(&args, &mut i, "--model-id")
                        .map_err(|e| (2, e))?
                        .to_string(),
                );
            }
            "--host" => {
                host = req_arg(&args, &mut i, "--host")
                    .map_err(|e| (2, e))?
                    .to_string();
            }
            "--port" => {
                port = parse_arg(&args, &mut i, "--port").map_err(|e| (2, e))?;
            }
            "--vram-experts-mib" => {
                vram_experts_mib = Some(
                    parse_arg(&args, &mut i, "--vram-experts-mib").map_err(|e| (2, e))?,
                );
            }
            "--max-kv-tokens" => {
                max_kv_tokens =
                    parse_arg(&args, &mut i, "--max-kv-tokens").map_err(|e| (2, e))?;
            }
            "--max-slots" => {
                max_slots = Some(parse_arg(&args, &mut i, "--max-slots").map_err(|e| (2, e))?);
            }
            "--kv-q8" => kv_dtype = KvDtype::Q8,
            "--kv-fp16" => kv_dtype = KvDtype::Fp16,
            "--fp16-act" => fp16_act = true,
            "--fp32-act" => fp16_act = false,
            "--mmap-experts" => mmap_experts = true,
            "--preload-experts" => mmap_experts = false,
            "--threads" => {
                threads = parse_arg(&args, &mut i, "--threads").map_err(|e| (2, e))?;
            }
            "--prefill-chunk" => {
                prefill_chunk = Some(
                    parse_arg(&args, &mut i, "--prefill-chunk").map_err(|e| (2, e))?,
                );
            }
            "--prefill-cpu-frac" => {
                prefill_cpu_frac = parse_finite_f32(&args, &mut i, "--prefill-cpu-frac")
                    .map_err(|e| (2, e))?
                    .clamp(0.0, 1.0);
            }
            "--prefill-pcie-frac" => {
                prefill_pcie_frac = Some(
                    parse_finite_f32(&args, &mut i, "--prefill-pcie-frac")
                        .map_err(|e| (2, e))?
                        .clamp(0.0, 1.0),
                );
            }
            "--no-cuda-graphs" => use_cuda_graphs = false,
            "--cuda-graphs" => use_cuda_graphs = true,
            "--vcache-frac" => {
                vcache_frac = parse_finite_f32(&args, &mut i, "--vcache-frac")
                    .map_err(|e| (2, e))?
                    .clamp(0.0, 0.8);
            }
            "--vcache-decay" => {
                vcache_decay =
                    parse_finite_f64(&args, &mut i, "--vcache-decay").map_err(|e| (2, e))?;
            }
            "--vcache-max-swaps" => {
                vcache_max_swaps =
                    parse_arg(&args, &mut i, "--vcache-max-swaps").map_err(|e| (2, e))?;
            }
            "--pcie-miss-frac" => {
                pcie_miss_frac =
                    parse_finite_f32(&args, &mut i, "--pcie-miss-frac").map_err(|e| (2, e))?;
            }
            "--moe-act" => {
                let raw = req_arg(&args, &mut i, "--moe-act").map_err(|e| (2, e))?;
                match raw {
                    "q8" | "Q8" => moe_hi = false,
                    "hi" | "HI" => moe_hi = true,
                    other => {
                        return Err((
                            2,
                            format!("unknown --moe-act '{other}' (expected q8|hi)"),
                        ));
                    }
                }
            }
            "--dfly-max-k" => {
                dfly_max_k = parse_arg::<usize>(&args, &mut i, "--dfly-max-k")
                    .map_err(|e| (2, e))?
                    .clamp(1, DFLY_KMAX);
            }
            "--draft" => {
                let raw = req_arg(&args, &mut i, "--draft").map_err(|e| (2, e))?;
                draft_mode = DraftMode::parse(raw).map_err(|e| (2, e))?;
            }
            "--dfly-conf" => {
                dfly_conf = parse_finite_f32(&args, &mut i, "--dfly-conf").map_err(|e| (2, e))?;
            }
            "--expert-profile" => {
                expert_profile = Some(PathBuf::from(
                    req_arg(&args, &mut i, "--expert-profile").map_err(|e| (2, e))?,
                ));
            }
            "--record-expert-profile" => {
                record_expert_profile = Some(PathBuf::from(
                    req_arg(&args, &mut i, "--record-expert-profile").map_err(|e| (2, e))?,
                ));
            }
            "--record-profile-corpus" => {
                record_profile_corpus = Some(PathBuf::from(
                    req_arg(&args, &mut i, "--record-profile-corpus").map_err(|e| (2, e))?,
                ));
            }
            "--mock" => mock = true,
            "--verify-tokenizer" => {
                verify_tok = Some(
                    req_arg(&args, &mut i, "--verify-tokenizer")
                        .map_err(|e| (2, e))?
                        .to_string(),
                );
            }
            other => {
                return Err((2, format!("unknown argument: {other}")));
            }
        }
        i += 1;
    }

    if max_kv_tokens == 0 {
        return Err((2, "--max-kv-tokens must be >= 1".to_string()));
    }
    if threads == 0 {
        return Err((2, "--threads must be >= 1".to_string()));
    }
    if let Some(0) = max_slots {
        return Err((2, "--max-slots must be >= 1".to_string()));
    }

    if let Some(text) = verify_tok {
        if let Some(gp) = gguf_path.as_deref() {
            let gm = GgufModel::open_with_mmap_limit(gp, 0)
                .map_err(|e| (1, format!("open GGUF headers: {e}")))?;
            let tok =
                Hy4Tokenizer::from_gguf(&gm).map_err(|e| (1, format!("load GGUF tokenizer: {e}")))?;
            let ids = tok.encode(&text, false);
            let ids_bos = tok.encode(&text, true);
            let dec = tok.decode(&ids, false);
            println!("dialect={:?}", tok.dialect);
            println!("vocab_size={}", tok.vocab_size());
            println!(
                "bos={:?} eos={} think={:?}/{:?} stops={:?}",
                tok.bos_id, tok.eos_id, tok.think_open_id, tok.think_close_id, tok.stop_tokens
            );
            println!("encode_ids={ids:?}");
            println!("encode_ids_bos={ids_bos:?}");
            println!("roundtrip={dec:?}");
            return Ok(());
        }
        let sp = strata_path.ok_or_else(|| {
            (
                2,
                "--verify-tokenizer requires --strata <PATH> or --gguf <PATH>".to_string(),
            )
        })?;
        let sf = StrataFile::open(&sp).map_err(|e| (1, format!("open strata: {e}")))?;
        let tok = Hy4Tokenizer::from_strata(&sf)
            .map_err(|e| (1, format!("load Section-0 tokenizer: {e}")))?;
        let ids = tok.encode(&text, false);
        let dec = tok.decode(&ids, false);
        let oracle_gen8 = [120029, 3354, 298, 2643, 688, 737, 8933, 10784];
        let dec8 = tok.decode(&oracle_gen8, false);
        println!("vocab_size={}", tok.vocab_size());
        println!("encode_ids={ids:?}");
        println!("roundtrip={dec:?}");
        println!("oracle_gen8_decode={dec8:?}");
        return Ok(());
    }

    if let Some(corpus_path) = record_profile_corpus {
        let gp = gguf_path
            .ok_or_else(|| (2, "--record-profile-corpus requires --gguf <PATH>".to_string()))?;
        let out_profile = record_expert_profile.ok_or_else(|| {
            (
                2,
                "--record-profile-corpus requires --record-expert-profile <OUT>".to_string(),
            )
        })?;
        let corpus_text = std::fs::read_to_string(&corpus_path)
            .map_err(|e| (1, format!("read corpus {}: {e}", corpus_path.display())))?;
        let t0 = Instant::now();
        let mut rt = Dsv41Runtime::load_with_config(
            &gp,
            Dsv41RuntimeOptions {
                max_ctx: max_kv_tokens.min(8192),
                max_slots: 1,
                vram_cache_mib: vram_experts_mib,
                prefill_pcie_frac,
                expert_profile_path: expert_profile,
                record_profile_path: Some(out_profile.clone()),
            },
        )
        .map_err(|e| (1, format!("Dsv41Runtime::load failed: {e}")))?;
        let tok = Hy4Tokenizer::from_gguf(&rt.model)
            .map_err(|e| (1, format!("load GGUF tokenizer: {e}")))?;
        let tokens = tok.encode(&corpus_text, true);
        let total_toks = tokens.len();
        eprintln!(
            "[ti-server] profiling {} tokens from {} in chunks of 2048 -> {}",
            total_toks,
            corpus_path.display(),
            out_profile.display()
        );
        let chunk_sz = prefill_chunk
            .unwrap_or(2048)
            .clamp(64, rt.max_chunk.min(rt.max_ctx));
        let mut off = 0usize;
        let t_run = Instant::now();
        while off < tokens.len() {
            let take = (tokens.len() - off).min(chunk_sz);
            if rt.kv.seq_len + take > rt.max_ctx {
                rt.reset()
                    .map_err(|e| (1, format!("reset kv between corpus windows: {e}")))?;
            }
            let pos0 = rt.kv.seq_len;
            let hist_start = off - pos0;
            let hist = &tokens[hist_start..off + take];
            rt.forward_chunk(&tokens[off..off + take], hist, pos0, false)
                .map_err(|e| (1, format!("corpus forward_chunk failed at off={off}: {e}")))?;
            off += take;
            eprintln!(
                "  [profile] {off}/{total_toks} tokens ({:.1} tok/s, vcache_hit={:.2}%)",
                off as f64 / t_run.elapsed().as_secs_f64().max(1e-6),
                if rt.vcache.accesses > 0 {
                    100.0 * rt.vcache.hits as f64 / rt.vcache.accesses as f64
                } else {
                    0.0
                }
            );
        }
        rt.flush_expert_profile()
            .map_err(|e| (1, format!("flush_expert_profile failed: {e}")))?;
        eprintln!(
            "[ti-server] corpus profiling complete in {:.2}s (total {:.2}s)",
            t_run.elapsed().as_secs_f64(),
            t0.elapsed().as_secs_f64()
        );
        return Ok(());
    }

    if strata_path.is_some() && gguf_path.is_some() {
        return Err((2, "--strata and --gguf are mutually exclusive".to_string()));
    }

    let gguf_slots = max_slots.unwrap_or(1);
    if gguf_path.is_some() && (gguf_slots == 0 || gguf_slots > DSV41_MAX_SPEC_M) {
        return Err((
            2,
            format!("--gguf supports --max-slots 1..={DSV41_MAX_SPEC_M} (got {gguf_slots})"),
        ));
    }

    install_signal_handlers();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_poll = Arc::clone(&stop);
    let _ = std::thread::Builder::new()
        .name("ti-sig-poll".to_string())
        .spawn(move || {
            while !stop_poll.load(Ordering::Relaxed) {
                if STOP_SIGNAL.load(Ordering::Relaxed) {
                    stop_poll.store(true, Ordering::SeqCst);
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
        });

    let addr = format!("{host}:{port}");
    let listener =
        TcpListener::bind(&addr).map_err(|e| (1, format!("failed binding {addr}: {e}")))?;

    if mock {
        let hy4_slots = max_slots.unwrap_or(16);
        let chunk = prefill_chunk.unwrap_or(DEFAULT_PREFILL_CHUNK).max(16);
        let sched_cfg = SchedulerConfig {
            max_slots: hy4_slots,
            max_batch_tokens: chunk,
            prefill_chunk_size: chunk,
            interactive_batch_prefill_cap: 16,
        };
        let tok = Hy4Tokenizer::mock_tokenizer();
        let reply = vec![
            b'o' as i32,
            b'k' as i32,
            HY4_THINK_CLOSE_ID,
            b'h' as i32,
            b'e' as i32,
            b'l' as i32,
            b'l' as i32,
            b'o' as i32,
        ];
        let runner = MockModelRunner::new(tok.vocab_size(), reply, HY4_EOS_ID);
        let engine = EngineHandle::try_spawn(
            runner,
            sched_cfg,
            tok,
            ServerConfig {
                model_id: model_id_override.unwrap_or_else(|| "hy4-flash".to_string()),
                max_context: max_kv_tokens,
                vram_experts_loaded: 0,
                total_vram_bytes: 0,
            },
        )
        .map_err(|e| (1, e))?;
        eprintln!("[ti-server] listening in --mock mode | queue={MAX_ENGINE_QUEUE} | http://{addr}");
        let res = serve(listener, engine, Arc::clone(&stop));
        stop.store(true, Ordering::SeqCst);
        res.map_err(|e| (1, format!("[ti-server] error: {e}")))?;
        return Ok(());
    }

    if let Some(gp) = gguf_path {
        let mut rt = Dsv41Runtime::load_with_config(
            &gp,
            Dsv41RuntimeOptions {
                max_ctx: max_kv_tokens,
                max_slots: gguf_slots,
                vram_cache_mib: vram_experts_mib,
                prefill_pcie_frac,
                expert_profile_path: expert_profile,
                record_profile_path: record_expert_profile,
            },
        )
        .map_err(|e| (1, format!("Dsv41Runtime::load failed: {e}")))?;
        rt.use_cuda_graphs = use_cuda_graphs;
        let tok = Hy4Tokenizer::from_gguf(&rt.model)
            .map_err(|e| (1, format!("load GGUF tokenizer: {e}")))?;
        let total_vram_bytes = rt.total_vram_bytes();
        let vram_experts_loaded = rt.vcache.resident_experts;
        let chunk = prefill_chunk
            .unwrap_or(rt.max_chunk)
            .clamp(16, rt.max_chunk);
        let model_id = model_id_override.unwrap_or_else(|| "deepseek-v4.1-flash".to_string());
        eprintln!(
            "[ti-server] loaded GGUF {} | model={} | vram={:.2} GiB | vcache_experts={} | slots={} | pcie_frac={:.2} | graphs={} | chunk={} | max_ctx={} | queue={} | http://{}",
            gp.display(),
            model_id,
            total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            vram_experts_loaded,
            gguf_slots,
            rt.prefill_pcie_frac,
            rt.use_cuda_graphs,
            chunk,
            rt.max_ctx,
            MAX_ENGINE_QUEUE,
            addr
        );
        let sched_cfg = SchedulerConfig {
            max_slots: gguf_slots,
            max_batch_tokens: chunk,
            prefill_chunk_size: chunk,
            interactive_batch_prefill_cap: 16,
        };
        let runner = Dsv41ModelRunner::new(rt);
        let engine = EngineHandle::try_spawn(
            runner,
            sched_cfg,
            tok,
            ServerConfig {
                model_id,
                max_context: max_kv_tokens,
                vram_experts_loaded,
                total_vram_bytes,
            },
        )
        .map_err(|e| (1, e))?;
        let res = serve(listener, engine, Arc::clone(&stop));
        stop.store(true, Ordering::SeqCst);
        res.map_err(|e| (1, format!("[ti-server] error: {e}")))?;
        return Ok(());
    }

    let hy4_slots = max_slots.unwrap_or(16);
    let chunk = prefill_chunk.unwrap_or(DEFAULT_PREFILL_CHUNK);
    let sched_cfg = SchedulerConfig {
        max_slots: hy4_slots,
        max_batch_tokens: chunk.max(16),
        prefill_chunk_size: chunk.max(16),
        interactive_batch_prefill_cap: 16,
    };

    let sp = strata_path.ok_or_else(|| {
        (
            2,
            "--strata <PATH> or --gguf <PATH> is required (or pass --mock)".to_string(),
        )
    })?;
    let tok = {
        let sf = StrataFile::open(&sp)
            .map_err(|e| (1, format!("open strata {}: {e}", sp.display())))?;
        Hy4Tokenizer::from_strata(&sf)
            .map_err(|e| (1, format!("load Section-0 tokenizer: {e}")))?
    };
    let mut rt = Hy4GpuRuntime::load_with_options(
        &sp,
        engram_path.as_deref(),
        GpuRuntimeOptions {
            mmap_experts,
            threads,
            vram_experts_mib: vram_experts_mib.unwrap_or(11264),
            max_kv_tokens,
            kv_dtype,
            max_swa_slots: hy4_slots,
            use_cuda_graphs,
            prefill_chunk: chunk,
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
    .map_err(|e| (1, format!("Hy4GpuRuntime::load failed: {e}")))?;
    rt.prec.fp16_act = fp16_act;
    let total_vram_bytes = rt.total_vram_bytes;
    let vram_experts_loaded = rt.vram_experts_loaded;
    let model_id = model_id_override.unwrap_or_else(|| "hy4-flash".to_string());
    eprintln!(
        "[ti-server] loaded {} | model={} | vram={:.2} GiB | vram_experts={} (vcache={}) | moe_act={} | draft={} (k={}) | cublas={} | graphs={} | chunk={} | max_kv={} | slots={} | queue={} | http://{}",
        sp.display(),
        model_id,
        total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        vram_experts_loaded,
        rt.vcache.n_slots,
        if moe_hi { "hi" } else { "q8" },
        draft_mode.as_str(),
        dfly_max_k,
        rt.has_cublas,
        rt.use_cuda_graphs,
        rt.prefill_chunk,
        max_kv_tokens,
        hy4_slots,
        MAX_ENGINE_QUEUE,
        addr
    );

    let engine = EngineHandle::try_spawn(
        rt,
        sched_cfg,
        tok,
        ServerConfig {
            model_id,
            max_context: max_kv_tokens,
            vram_experts_loaded,
            total_vram_bytes,
        },
    )
    .map_err(|e| (1, e))?;
    let res = serve(listener, engine, Arc::clone(&stop));
    stop.store(true, Ordering::SeqCst);
    res.map_err(|e| (1, format!("[ti-server] error: {e}")))?;
    Ok(())
}

fn main() {
    if let Err((code, msg)) = run() {
        eprintln!("{msg}");
        std::process::exit(code);
    }
}
