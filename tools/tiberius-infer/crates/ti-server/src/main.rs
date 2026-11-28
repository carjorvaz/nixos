//! `ti-server`: Zero-dependency OpenAI + Anthropic HTTP/1.1 + SSE inference server
//! supporting both `Hy4-Flash` (`.strata`) and `DeepSeek-V4.1-Flash` (`.gguf`).

mod dsv41_runner;
mod http;
mod tokenizer;

use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use ti_dsv41::runtime::{Dsv41Runtime, Dsv41RuntimeOptions};
use ti_format::gguf::GgufModel;
use ti_format::StrataFile;
use ti_hy4::dfly2::{DraftMode, DFLY_DEFAULT_MAX_K, DFLY_KMAX};
use ti_hy4::gpu_runtime::{GpuRuntimeOptions, DEFAULT_PREFILL_CHUNK};
use ti_hy4::Hy4GpuRuntime;
use ti_kv::KvDtype;
use ti_sched::{MockModelRunner, SchedulerConfig};

use crate::dsv41_runner::Dsv41ModelRunner;
use crate::http::{serve, EngineHandle, ServerConfig};
use crate::tokenizer::{Hy4Tokenizer, HY4_EOS_ID, HY4_THINK_CLOSE_ID};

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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut strata_path: Option<PathBuf> = None;
    let mut gguf_path: Option<PathBuf> = None;
    let mut engram_path: Option<PathBuf> = None;
    let mut model_id_override: Option<String> = None;
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut vram_experts_mib: Option<usize> = None;
    let mut max_kv_tokens: usize = 32768;
    let mut max_slots: usize = 16;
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
                return;
            }
            "--strata" => {
                i += 1;
                strata_path = Some(PathBuf::from(args.get(i).expect("--strata requires path")));
            }
            "--gguf" => {
                i += 1;
                gguf_path = Some(PathBuf::from(args.get(i).expect("--gguf requires path")));
            }
            "--engram" => {
                i += 1;
                engram_path = Some(PathBuf::from(args.get(i).expect("--engram requires path")));
            }
            "--model-id" => {
                i += 1;
                model_id_override = Some(args.get(i).expect("--model-id requires value").clone());
            }
            "--host" => {
                i += 1;
                host = args.get(i).expect("--host requires value").clone();
            }
            "--port" => {
                i += 1;
                port = args
                    .get(i)
                    .expect("--port requires value")
                    .parse()
                    .expect("invalid --port");
            }
            "--vram-experts-mib" => {
                i += 1;
                vram_experts_mib = Some(
                    args.get(i)
                        .expect("--vram-experts-mib requires value")
                        .parse()
                        .expect("invalid --vram-experts-mib"),
                );
            }
            "--max-kv-tokens" => {
                i += 1;
                max_kv_tokens = args
                    .get(i)
                    .expect("--max-kv-tokens requires value")
                    .parse()
                    .expect("invalid --max-kv-tokens");
            }
            "--max-slots" => {
                i += 1;
                max_slots = args
                    .get(i)
                    .expect("--max-slots requires value")
                    .parse()
                    .expect("invalid --max-slots");
            }
            "--kv-q8" => kv_dtype = KvDtype::Q8,
            "--kv-fp16" => kv_dtype = KvDtype::Fp16,
            "--fp16-act" => fp16_act = true,
            "--fp32-act" => fp16_act = false,
            "--mmap-experts" => mmap_experts = true,
            "--preload-experts" => mmap_experts = false,
            "--threads" => {
                i += 1;
                threads = args
                    .get(i)
                    .expect("--threads requires value")
                    .parse()
                    .expect("invalid --threads");
            }
            "--prefill-chunk" => {
                i += 1;
                prefill_chunk = Some(
                    args.get(i)
                        .expect("--prefill-chunk requires value")
                        .parse()
                        .expect("invalid --prefill-chunk"),
                );
            }
            "--prefill-cpu-frac" => {
                i += 1;
                prefill_cpu_frac = args
                    .get(i)
                    .expect("--prefill-cpu-frac requires float")
                    .parse::<f32>()
                    .expect("invalid --prefill-cpu-frac")
                    .clamp(0.0, 1.0);
            }
            "--prefill-pcie-frac" => {
                i += 1;
                prefill_pcie_frac = Some(
                    args.get(i)
                        .expect("--prefill-pcie-frac requires float")
                        .parse::<f32>()
                        .expect("invalid --prefill-pcie-frac")
                        .clamp(0.0, 1.0),
                );
            }
            "--no-cuda-graphs" => use_cuda_graphs = false,
            "--cuda-graphs" => use_cuda_graphs = true,
            "--vcache-frac" => {
                i += 1;
                vcache_frac = args
                    .get(i)
                    .expect("--vcache-frac requires float")
                    .parse::<f32>()
                    .expect("invalid --vcache-frac")
                    .clamp(0.0, 0.8);
            }
            "--vcache-decay" => {
                i += 1;
                vcache_decay = args
                    .get(i)
                    .expect("--vcache-decay requires float")
                    .parse::<f64>()
                    .expect("invalid --vcache-decay");
            }
            "--vcache-max-swaps" => {
                i += 1;
                vcache_max_swaps = args
                    .get(i)
                    .expect("--vcache-max-swaps requires integer")
                    .parse::<usize>()
                    .expect("invalid --vcache-max-swaps");
            }
            "--pcie-miss-frac" => {
                i += 1;
                pcie_miss_frac = args
                    .get(i)
                    .expect("--pcie-miss-frac requires float")
                    .parse::<f32>()
                    .expect("invalid --pcie-miss-frac");
            }
            "--moe-act" => {
                i += 1;
                match args.get(i).expect("--moe-act requires q8|hi").as_str() {
                    "q8" | "Q8" => moe_hi = false,
                    "hi" | "HI" => moe_hi = true,
                    other => {
                        eprintln!("unknown --moe-act '{other}' (expected q8|hi)");
                        std::process::exit(2);
                    }
                }
            }
            "--dfly-max-k" => {
                i += 1;
                dfly_max_k = args
                    .get(i)
                    .expect("--dfly-max-k requires integer")
                    .parse::<usize>()
                    .expect("invalid --dfly-max-k")
                    .clamp(1, DFLY_KMAX);
            }
            "--draft" => {
                i += 1;
                draft_mode = DraftMode::parse(
                    args.get(i).expect("--draft requires off|dfly2"),
                )
                .unwrap_or_else(|e| {
                    eprintln!("{e}");
                    std::process::exit(2);
                });
            }
            "--dfly-conf" => {
                i += 1;
                dfly_conf = args
                    .get(i)
                    .expect("--dfly-conf requires float")
                    .parse()
                    .expect("invalid --dfly-conf");
            }
            "--expert-profile" => {
                i += 1;
                expert_profile = Some(PathBuf::from(
                    args.get(i).expect("--expert-profile requires path"),
                ));
            }
            "--record-expert-profile" => {
                i += 1;
                record_expert_profile = Some(PathBuf::from(
                    args.get(i).expect("--record-expert-profile requires path"),
                ));
            }
            "--record-profile-corpus" => {
                i += 1;
                record_profile_corpus = Some(PathBuf::from(
                    args.get(i).expect("--record-profile-corpus requires path"),
                ));
            }
            "--mock" => mock = true,
            "--verify-tokenizer" => {
                i += 1;
                verify_tok = Some(
                    args.get(i)
                        .expect("--verify-tokenizer requires text")
                        .clone(),
                );
            }
            other => {
                eprintln!("unknown argument: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    if let Some(text) = verify_tok {
        if let Some(gp) = gguf_path.as_deref() {
            let gm = GgufModel::open_with_mmap_limit(gp, 0).expect("open GGUF headers");
            let tok = Hy4Tokenizer::from_gguf(&gm).expect("load GGUF tokenizer");
            let ids = tok.encode(&text, false);
            let ids_bos = tok.encode(&text, true);
            let dec = tok.decode(&ids, false);
            println!("dialect={:?}", tok.dialect);
            println!("vocab_size={}", tok.vocab_size());
            println!("bos={:?} eos={} think={:?}/{:?} stops={:?}", tok.bos_id, tok.eos_id, tok.think_open_id, tok.think_close_id, tok.stop_tokens);
            println!("encode_ids={ids:?}");
            println!("encode_ids_bos={ids_bos:?}");
            println!("roundtrip={dec:?}");
            return;
        }
        let sp = strata_path.expect("--verify-tokenizer requires --strata <PATH> or --gguf <PATH>");
        let sf = StrataFile::open(&sp).expect("open strata");
        let tok = Hy4Tokenizer::from_strata(&sf).expect("load Section-0 tokenizer");
        let ids = tok.encode(&text, false);
        let dec = tok.decode(&ids, false);
        let oracle_gen8 = [120029, 3354, 298, 2643, 688, 737, 8933, 10784];
        let dec8 = tok.decode(&oracle_gen8, false);
        println!("vocab_size={}", tok.vocab_size());
        println!("encode_ids={ids:?}");
        println!("roundtrip={dec:?}");
        println!("oracle_gen8_decode={dec8:?}");
        return;
    }

    // Offline corpus profiler for DeepSeek-V4.1 GGUF -> TIEXPROF
    if let Some(corpus_path) = record_profile_corpus {
        let gp = gguf_path.unwrap_or_else(|| {
            eprintln!("--record-profile-corpus requires --gguf <PATH>");
            std::process::exit(2);
        });
        let out_profile = record_expert_profile.unwrap_or_else(|| {
            eprintln!("--record-profile-corpus requires --record-expert-profile <OUT>");
            std::process::exit(2);
        });
        let corpus_text = std::fs::read_to_string(&corpus_path).unwrap_or_else(|e| {
            eprintln!("read corpus {}: {e}", corpus_path.display());
            std::process::exit(1);
        });
        let t0 = Instant::now();
        let mut rt = Dsv41Runtime::load_with_config(
            &gp,
            Dsv41RuntimeOptions {
                max_ctx: max_kv_tokens.min(8192),
                vram_cache_mib: vram_experts_mib,
                prefill_pcie_frac,
                expert_profile_path: expert_profile,
                record_profile_path: Some(out_profile.clone()),
            },
        )
        .unwrap_or_else(|e| {
            eprintln!("Dsv41Runtime::load failed: {e}");
            std::process::exit(1);
        });
        let tok = Hy4Tokenizer::from_gguf(&rt.model).unwrap_or_else(|e| {
            eprintln!("load GGUF tokenizer: {e}");
            std::process::exit(1);
        });
        let tokens = tok.encode(&corpus_text, true);
        let total_toks = tokens.len();
        eprintln!(
            "[ti-server] profiling {} tokens from {} in chunks of 2048 -> {}",
            total_toks,
            corpus_path.display(),
            out_profile.display()
        );
        let chunk_sz = prefill_chunk.unwrap_or(2048).clamp(64, rt.max_chunk.min(rt.max_ctx));
        let mut off = 0usize;
        let t_run = Instant::now();
        while off < tokens.len() {
            let take = (tokens.len() - off).min(chunk_sz);
            if rt.kv.seq_len + take > rt.max_ctx {
                rt.reset().expect("reset kv between corpus windows");
            }
            let pos0 = rt.kv.seq_len;
            let hist_start = off - pos0;
            let hist = &tokens[hist_start..off + take];
            rt.forward_chunk(&tokens[off..off + take], hist, pos0, false)
                .unwrap_or_else(|e| {
                    eprintln!("corpus forward_chunk failed at off={off}: {e}");
                    std::process::exit(1);
                });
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
        rt.flush_expert_profile().unwrap_or_else(|e| {
            eprintln!("flush_expert_profile failed: {e}");
            std::process::exit(1);
        });
        eprintln!(
            "[ti-server] corpus profiling complete in {:.2}s (total {:.2}s)",
            t_run.elapsed().as_secs_f64(),
            t0.elapsed().as_secs_f64()
        );
        return;
    }

    if strata_path.is_some() && gguf_path.is_some() {
        eprintln!("--strata and --gguf are mutually exclusive");
        std::process::exit(2);
    }

    install_signal_handlers();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_poll = Arc::clone(&stop);
    std::thread::spawn(move || {
        while !stop_poll.load(Ordering::Relaxed) {
            if STOP_SIGNAL.load(Ordering::Relaxed) {
                stop_poll.store(true, Ordering::SeqCst);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    });

    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr).unwrap_or_else(|e| {
        eprintln!("failed binding {addr}: {e}");
        std::process::exit(1);
    });

    if mock {
        let chunk = prefill_chunk.unwrap_or(DEFAULT_PREFILL_CHUNK).max(16);
        let sched_cfg = SchedulerConfig {
            max_slots,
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
        let engine = EngineHandle::spawn(
            runner,
            sched_cfg,
            tok,
            ServerConfig {
                model_id: model_id_override.unwrap_or_else(|| "hy4-flash".to_string()),
                max_context: max_kv_tokens,
                vram_experts_loaded: 0,
                total_vram_bytes: 0,
            },
        );
        eprintln!("[ti-server] listening in --mock mode on http://{addr}");
        if let Err(e) = serve(listener, engine, stop) {
            eprintln!("[ti-server] error: {e}");
            std::process::exit(1);
        }
        return;
    }

    if let Some(gp) = gguf_path {
        let mut rt = Dsv41Runtime::load_with_config(
            &gp,
            Dsv41RuntimeOptions {
                max_ctx: max_kv_tokens,
                vram_cache_mib: vram_experts_mib,
                prefill_pcie_frac,
                expert_profile_path: expert_profile,
                record_profile_path: record_expert_profile,
            },
        )
        .unwrap_or_else(|e| {
            eprintln!("Dsv41Runtime::load failed: {e}");
            std::process::exit(1);
        });
        rt.use_cuda_graphs = use_cuda_graphs;
        let tok = Hy4Tokenizer::from_gguf(&rt.model).unwrap_or_else(|e| {
            eprintln!("load GGUF tokenizer: {e}");
            std::process::exit(1);
        });
        let total_vram_bytes = rt.total_vram_bytes();
        let vram_experts_loaded = rt.vcache.resident_experts;
        let chunk = prefill_chunk
            .unwrap_or(rt.max_chunk)
            .clamp(16, rt.max_chunk);
        let model_id = model_id_override.unwrap_or_else(|| "deepseek-v4.1-flash".to_string());
        eprintln!(
            "[ti-server] loaded GGUF {} | model={} | vram={:.2} GiB | vcache_experts={} | pcie_frac={:.2} | graphs={} | chunk={} | max_ctx={} | http://{}",
            gp.display(),
            model_id,
            total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            vram_experts_loaded,
            rt.prefill_pcie_frac,
            rt.use_cuda_graphs,
            chunk,
            rt.max_ctx,
            addr
        );
        let sched_cfg = SchedulerConfig {
            max_slots: 1,
            max_batch_tokens: chunk,
            prefill_chunk_size: chunk,
            interactive_batch_prefill_cap: 16,
        };
        let runner = Dsv41ModelRunner::new(rt);
        let engine = EngineHandle::spawn(
            runner,
            sched_cfg,
            tok,
            ServerConfig {
                model_id,
                max_context: max_kv_tokens,
                vram_experts_loaded,
                total_vram_bytes,
            },
        );
        if let Err(e) = serve(listener, engine, stop) {
            eprintln!("[ti-server] error: {e}");
            std::process::exit(1);
        }
        return;
    }

    let chunk = prefill_chunk.unwrap_or(DEFAULT_PREFILL_CHUNK);
    let sched_cfg = SchedulerConfig {
        max_slots,
        max_batch_tokens: chunk.max(16),
        prefill_chunk_size: chunk.max(16),
        interactive_batch_prefill_cap: 16,
    };

    let sp = strata_path.unwrap_or_else(|| {
        eprintln!("--strata <PATH> or --gguf <PATH> is required (or pass --mock)");
        std::process::exit(2);
    });
    let tok = {
        let sf = StrataFile::open(&sp).unwrap_or_else(|e| {
            eprintln!("open strata {}: {e}", sp.display());
            std::process::exit(1);
        });
        Hy4Tokenizer::from_strata(&sf).unwrap_or_else(|e| {
            eprintln!("load Section-0 tokenizer: {e}");
            std::process::exit(1);
        })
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
            max_swa_slots: max_slots,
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
    .unwrap_or_else(|e| {
        eprintln!("Hy4GpuRuntime::load failed: {e}");
        std::process::exit(1);
    });
    rt.prec.fp16_act = fp16_act;
    let total_vram_bytes = rt.total_vram_bytes;
    let vram_experts_loaded = rt.vram_experts_loaded;
    let model_id = model_id_override.unwrap_or_else(|| "hy4-flash".to_string());
    eprintln!(
        "[ti-server] loaded {} | model={} | vram={:.2} GiB | vram_experts={} (vcache={}) | moe_act={} | draft={} (k={}) | cublas={} | graphs={} | chunk={} | max_kv={} | slots={} | http://{}",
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
        max_slots,
        addr
    );

    let engine = EngineHandle::spawn(
        rt,
        sched_cfg,
        tok,
        ServerConfig {
            model_id,
            max_context: max_kv_tokens,
            vram_experts_loaded,
            total_vram_bytes,
        },
    );
    if let Err(e) = serve(listener, engine, stop) {
        eprintln!("[ti-server] error: {e}");
        std::process::exit(1);
    }
}
