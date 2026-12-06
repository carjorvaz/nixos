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
use ti_qwen4::config::{Qwen4KvQuant, Qwen4RuntimeConfig, MAX_DFLASH2_K};
use ti_qwen4::runtime::{Qwen4Engine, DECODE_BATCH_MAX, PREFILL_CHUNK_MAX};
use ti_sched::{MockModelRunner, SchedulerConfig, DEFAULT_THINK_WRAP_FRAC};
use ti_server::dsv41_runner::Dsv41ModelRunner;
use ti_server::http::{serve, EngineHandle, ServerConfig, MAX_ENGINE_QUEUE};
use ti_server::qwen4_runner::Qwen4ModelRunner;
use ti_server::tokenizer::{ChatDialect, Hy4Tokenizer, HY4_EOS_ID, HY4_THINK_CLOSE_ID};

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
           ti-server --qwen4-gguf <PATH> [OPTIONS]\n\
           ti-server --mock [--host 127.0.0.1] [--port 8080]\n\
           ti-server (--strata <PATH> | --gguf <PATH> | --qwen4-gguf <PATH>) --verify-tokenizer <TEXT>\n\
           ti-server --gguf <PATH> --record-profile-corpus <TXT> --record-expert-profile <OUT>\n\
         \n\
         OPTIONS:\n\
           --strata <PATH>             Path to Hy4-Flash .strata v1.0 container\n\
           --gguf <PATH>               Path to GGUF (auto-detects DeepSeek-V4.1 vs qwen4exp)\n\
           --qwen4-gguf <PATH>         Path to Qwen3.8 / Qwen4 (qwen4exp) GGUF shard 1\n\
           --engram <PATH>             Optional Optane fsdax Engram shard path (Hy4)\n\
           --model-id <NAME>           Served model id (default: hy4-flash / deepseek-v4.1-flash / qwen3.8-flash-next / qwen4-35b-a3b)\n\
           --host <ADDR>               Bind host (default: 127.0.0.1)\n\
           --port <PORT>               Bind port (default: 8080)\n\
           --vram-experts-mib <MIB>    Hot MoE experts pinned in VRAM (Hy4 default: 11264, GGUF: auto)\n\
           --max-kv-tokens <N>         KV capacity (default: 32768)\n\
           --max-context <N>           Max context length (Qwen4/QFN override, e.g. 262144 or 524288)\n\
           --max-slots <N>             Max concurrent continuous-batch slots (Hy4: 16; GGUF: 1)\n\
           --kv-q8                     Use Q8_0 KV cache (Hy4 default: on)\n\
           --kv-fp16                   Use Fp16 KV cache (Hy4/Qwen4)\n\
           --kv-quant <int8|q8_0|f16>  Qwen4/QFN QSA KV quantization (>= 8-bit required)\n\
           --kv-rot / --no-kv-rot      Lossless FWHT-256 Qwen4/QFN KV rotation before >=8-bit quant (default: off)\n\
           --kv-grow / --no-kv-grow    Elastic VMM Qwen4/QFN KV growth from 16K so spare VRAM feeds vcache (default: on)\n\
           --hc-q8 / --no-hc-q8        Quantize Qwen4/QFN BF16 hyper-connection weights to Q8_0 (default: off)\n\
           --decode-pcie-auto          Auto-balance Qwen4/QFN decode miss PCIe vs CPU split (default: on)\n\
           --no-decode-pcie-auto       Disable Qwen4/QFN decode miss PCIe auto-balancing\n\
           --dsa-kv-host               Keep Hy4 DSA KV in Zone-B host-mapped UVA RAM (saves VRAM at >=256K)\n\
           --qsa-kv-host               Keep Qwen4/QFN QSA KV in Zone-B host-mapped UVA RAM (384K-1M zero-YaRN)\n\
           --mtp-draft-len <N>         Qwen4 MTP / suffix spec draft depth 0..=7 (default: 3; 0 disables)\n\
           --dflash2 <PATH>            Path to Qwen4/QFN DFlash2 drafter pack directory/file\n\
           --dflash2-max-k <N>         Max Qwen4/QFN DFlash2 draft depth 0..=7 (default: 7)\n\
           --fp16-act                  Use quantized FP16 activation GEMV path (Hy4 default: on)\n\
           --fp32-act                  Disable FP16 activation GEMV (Hy4)\n\
           --mmap-experts              Stream experts via mmap instead of preloading (Hy4 default: on)\n\
           --preload-experts           Preload all MoE experts into DDR4 (Hy4)\n\
           --threads <N>               Cascade Lake MoE worker threads (default: 12)\n\
           --prefill-chunk <N>         Max batched prefill chunk size (Hy4: 2048, GGUF: 4096)\n\
           --prefill-cpu-frac <F32>    Fraction of prefill misses kept on CPU (Hy4 default: 0.75)\n\
           --prefill-pcie-frac <F32>   Fraction of prefill misses streamed over PCIe (GGUF default: 0.40)\n\
           --no-cuda-graphs            Disable decode CUDA Graph capture\n\
           --vcache-frac <F32>         Fraction of VRAM expert budget used as adaptive vcache (Hy4: 0.35, 0.0..=0.98)\n\
           --vcache-decay <F64>        Vcache EMA decay per step (Hy4 default: 0.992)\n\
           --vcache-max-swaps <N>      Max vcache swaps per layer per step (default: 2, range 0..=512)\n\
           --pcie-miss-frac <F32>      Fraction of decode misses computed over PCIe (Hy4)\n\
           --moe-act <q8|hi>           MoE activation precision: q8 (1-term) or hi (2-term, Hy4 default)\n\
           --draft <off|dfly2>         Speculative decoder mode (Hy4 default: off)\n\
           --dfly-max-k <N>            Max DFly2 draft depth 1..=7 (default: 3)\n\
           --dfly-conf <F32>           DFly2 early-stop confidence threshold (default: 0.30)\n\
           --think-wrap-frac <F32>     Near-cap soft </think> budget fraction (default: 0.80; 0.0 disables)\n\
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
    let mut qwen4_gguf_path: Option<PathBuf> = None;
    let mut engram_path: Option<PathBuf> = None;
    let mut model_id_override: Option<String> = None;
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut vram_experts_mib: Option<usize> = None;
    let mut max_kv_tokens: usize = 32768;
    let mut max_kv_tokens_explicit = false;
    let mut max_context_override: Option<usize> = None;
    let mut max_slots: Option<usize> = None;
    let mut kv_dtype = KvDtype::Q8;
    let mut kv_quant_override: Option<Qwen4KvQuant> = None;
    let mut hc_q8_override: Option<bool> = None;
    let mut kv_rot_override: Option<bool> = None;
    let mut kv_grow_override: Option<bool> = None;
    let mut decode_pcie_auto_override: Option<bool> = None;
    let mut dsa_kv_host = false;
    let mut qsa_kv_host: Option<bool> = None;
    let mut mtp_draft_len: Option<usize> = None;
    let mut dflash2_path: Option<PathBuf> = None;
    let mut dflash2_max_k: Option<usize> = None;
    let mut fp16_act = true;
    let mut mmap_experts = true;
    let mut threads: usize = 12;
    let mut threads_explicit: Option<usize> = None;
    let mut prefill_chunk: Option<usize> = None;
    let mut prefill_cpu_frac: f32 = 0.75;
    let mut prefill_pcie_frac: Option<f32> = None;
    let mut use_cuda_graphs: bool = true;
    let mut cuda_graphs_explicit: Option<bool> = None;
    let mut vcache_frac: f32 = 0.35;
    let mut vcache_decay: f64 = 0.992;
    let mut vcache_max_swaps: usize = 2;
    let mut vcache_max_swaps_explicit: Option<usize> = None;
    let mut pcie_miss_frac: f32 = -1.0;
    let mut moe_hi: bool = true;
    let mut draft_mode = DraftMode::Off;
    let mut dfly_max_k: usize = DFLY_DEFAULT_MAX_K;
    let mut dfly_conf: f32 = 0.30;
    let mut think_wrap_frac: f32 = DEFAULT_THINK_WRAP_FRAC;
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
            "--qwen4-gguf" => {
                qwen4_gguf_path = Some(PathBuf::from(
                    req_arg(&args, &mut i, "--qwen4-gguf").map_err(|e| (2, e))?,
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
                max_kv_tokens_explicit = true;
            }
            "--max-context" => {
                max_context_override =
                    Some(parse_arg(&args, &mut i, "--max-context").map_err(|e| (2, e))?);
            }
            "--max-slots" => {
                max_slots = Some(parse_arg(&args, &mut i, "--max-slots").map_err(|e| (2, e))?);
            }
            "--kv-q8" => kv_dtype = KvDtype::Q8,
            "--kv-fp16" => {
                kv_dtype = KvDtype::Fp16;
                kv_quant_override = Some(Qwen4KvQuant::F16);
            }
            "--kv-quant" => {
                let raw = req_arg(&args, &mut i, "--kv-quant").map_err(|e| (2, e))?;
                let parsed = Qwen4KvQuant::parse(raw).ok_or_else(|| {
                    (
                        2,
                        format!(
                            "invalid --kv-quant '{raw}' (expected int8|q8_0|f16; >= 8-bit required)"
                        ),
                    )
                })?;
                kv_quant_override = Some(parsed);
            }
            "--hc-q8" => hc_q8_override = Some(true),
            "--no-hc-q8" => hc_q8_override = Some(false),
            "--kv-rot" => kv_rot_override = Some(true),
            "--no-kv-rot" => kv_rot_override = Some(false),
            "--kv-grow" => kv_grow_override = Some(true),
            "--no-kv-grow" => kv_grow_override = Some(false),
            "--decode-pcie-auto" => decode_pcie_auto_override = Some(true),
            "--no-decode-pcie-auto" => decode_pcie_auto_override = Some(false),
            "--dsa-kv-host" => dsa_kv_host = true,
            "--dsa-kv-vram" => dsa_kv_host = false,
            "--qsa-kv-host" => qsa_kv_host = Some(true),
            "--qsa-kv-vram" => qsa_kv_host = Some(false),
            "--mtp-draft-len" => {
                let k = parse_arg::<usize>(&args, &mut i, "--mtp-draft-len").map_err(|e| (2, e))?;
                if k >= DECODE_BATCH_MAX {
                    return Err((
                        2,
                        format!(
                            "--mtp-draft-len must be in 0..={} (got {k})",
                            DECODE_BATCH_MAX - 1
                        ),
                    ));
                }
                mtp_draft_len = Some(k);
            }
            "--dflash2" => {
                dflash2_path = Some(PathBuf::from(
                    req_arg(&args, &mut i, "--dflash2").map_err(|e| (2, e))?,
                ));
            }
            "--dflash2-max-k" => {
                let k =
                    parse_arg::<usize>(&args, &mut i, "--dflash2-max-k").map_err(|e| (2, e))?;
                if k > MAX_DFLASH2_K {
                    return Err((
                        2,
                        format!("--dflash2-max-k must be in 0..={MAX_DFLASH2_K} (got {k})"),
                    ));
                }
                dflash2_max_k = Some(k);
            }
            "--fp16-act" => fp16_act = true,
            "--fp32-act" => fp16_act = false,
            "--mmap-experts" => mmap_experts = true,
            "--preload-experts" => mmap_experts = false,
            "--threads" => {
                threads = parse_arg(&args, &mut i, "--threads").map_err(|e| (2, e))?;
                threads_explicit = Some(threads);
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
            "--no-cuda-graphs" => {
                use_cuda_graphs = false;
                cuda_graphs_explicit = Some(false);
            }
            "--cuda-graphs" => {
                use_cuda_graphs = true;
                cuda_graphs_explicit = Some(true);
            }
            "--vcache-frac" => {
                vcache_frac = parse_finite_f32(&args, &mut i, "--vcache-frac")
                    .map_err(|e| (2, e))?
                    .clamp(0.0, 0.98);
            }
            "--vcache-decay" => {
                vcache_decay =
                    parse_finite_f64(&args, &mut i, "--vcache-decay").map_err(|e| (2, e))?;
            }
            "--vcache-max-swaps" => {
                let swaps = parse_arg::<usize>(&args, &mut i, "--vcache-max-swaps")
                    .map_err(|e| (2, e))?;
                if swaps > 512 {
                    return Err((
                        2,
                        format!("--vcache-max-swaps must be in 0..=512 (got {swaps})"),
                    ));
                }
                vcache_max_swaps = swaps;
                vcache_max_swaps_explicit = Some(swaps);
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
            "--think-wrap-frac" => {
                think_wrap_frac = parse_finite_f32(&args, &mut i, "--think-wrap-frac")
                    .map_err(|e| (2, e))?
                    .clamp(0.0, 0.98);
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
    if let Some(0) = max_context_override {
        return Err((2, "--max-context must be >= 1".to_string()));
    }
    if threads == 0 {
        return Err((2, "--threads must be >= 1".to_string()));
    }
    if let Some(0) = max_slots {
        return Err((2, "--max-slots must be >= 1".to_string()));
    }

    if let Some(text) = verify_tok {
        if let Some(gp) = qwen4_gguf_path.as_deref().or(gguf_path.as_deref()) {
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

    let model_flag_count = usize::from(strata_path.is_some())
        + usize::from(gguf_path.is_some())
        + usize::from(qwen4_gguf_path.is_some());
    if model_flag_count > 1 {
        return Err((
            2,
            "--strata, --gguf, and --qwen4-gguf are mutually exclusive".to_string(),
        ));
    }

    let mut qwen4_selected_path = qwen4_gguf_path;
    let mut dsv41_gguf_path = gguf_path;
    if qwen4_selected_path.is_none() {
        if let Some(gp) = dsv41_gguf_path.as_deref() {
            let hdr = GgufModel::open_with_mmap_limit(gp, 0)
                .map_err(|e| (1, format!("open GGUF headers {}: {e}", gp.display())))?;
            if hdr.meta("general.architecture").and_then(|v| v.as_str()) == Some("qwen4exp") {
                qwen4_selected_path = dsv41_gguf_path.take();
            }
        }
    }

    let gguf_slots = max_slots.unwrap_or(1);
    if dsv41_gguf_path.is_some() && (gguf_slots == 0 || gguf_slots > DSV41_MAX_SPEC_M) {
        return Err((
            2,
            format!("--gguf supports --max-slots 1..={DSV41_MAX_SPEC_M} (got {gguf_slots})"),
        ));
    }
    if qwen4_selected_path.is_some() && (gguf_slots == 0 || gguf_slots > DECODE_BATCH_MAX) {
        return Err((
            2,
            format!(
                "qwen4exp GGUF supports --max-slots 1..={DECODE_BATCH_MAX} (got {gguf_slots})"
            ),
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
        let engine = EngineHandle::try_spawn_with_think_wrap_frac(
            runner,
            sched_cfg,
            tok,
            ServerConfig {
                model_id: model_id_override.unwrap_or_else(|| "hy4-flash".to_string()),
                max_context: max_kv_tokens,
                vram_experts_loaded: 0,
                total_vram_bytes: 0,
            },
            think_wrap_frac,
        )
        .map_err(|e| (1, e))?;
        eprintln!(
            "[ti-server] listening in --mock mode | think_wrap={think_wrap_frac:.2} | queue={MAX_ENGINE_QUEUE} | http://{addr}"
        );
        let res = serve(listener, engine, Arc::clone(&stop));
        stop.store(true, Ordering::SeqCst);
        res.map_err(|e| (1, format!("[ti-server] error: {e}")))?;
        return Ok(());
    }

    if let Some(gp) = qwen4_selected_path {
        let mut rt_cfg = Qwen4RuntimeConfig::from_env().map_err(|e| (2, e))?;
        if let Some(t) = threads_explicit {
            rt_cfg.cpu_threads = t;
        }
        rt_cfg.max_slots = gguf_slots;
        if let Some(mc) = max_context_override {
            rt_cfg.max_context = Some(mc);
        } else if max_kv_tokens_explicit {
            rt_cfg.max_context = Some(max_kv_tokens);
        }
        if let Some(kq) = kv_quant_override {
            rt_cfg.kv_quant = kq;
        }
        if let Some(v) = hc_q8_override {
            rt_cfg.hc_q8 = v;
        }
        if let Some(v) = kv_rot_override {
            rt_cfg.kv_rot = v;
        }
        if let Some(v) = kv_grow_override {
            rt_cfg.kv_grow = v;
        }
        if let Some(v) = decode_pcie_auto_override {
            rt_cfg.decode_pcie_auto = v;
        }
        if let Some(sw) = vcache_max_swaps_explicit {
            rt_cfg.vcache_max_swaps = sw;
        }
        if let Some(host_kv) = qsa_kv_host {
            rt_cfg.qsa_kv_host = host_kv;
        }
        if let Some(k) = mtp_draft_len {
            rt_cfg.mtp_draft_len = k;
        }
        if let Some(dp) = dflash2_path {
            rt_cfg.dflash2_path = Some(dp);
        }
        if let Some(dk) = dflash2_max_k {
            rt_cfg.dflash2_max_k = dk;
        }
        if let Some(vc) = vram_experts_mib {
            rt_cfg.vram_cache_mib = Some(vc);
        }
        if let Some(pf) = prefill_pcie_frac {
            rt_cfg.prefill_pcie_frac = pf;
        }
        if let Some(cg) = cuda_graphs_explicit {
            rt_cfg.use_cuda_graphs = cg;
        }
        if let Some(ep) = expert_profile.or(record_expert_profile) {
            rt_cfg.expert_profile_path = Some(ep);
        }
        rt_cfg.validate().map_err(|e| (2, e))?;
        let rt = Qwen4Engine::load_with_config(&gp, 0, rt_cfg)
            .map_err(|e| (1, format!("Qwen4Engine::load failed: {e}")))?;
        let tok = Arc::new(
            Hy4Tokenizer::from_gguf(&rt._gguf)
                .map_err(|e| (1, format!("load Qwen4 GGUF tokenizer: {e}")))?,
        );
        let total_vram_bytes = rt.vram_bytes();
        let vram_experts_loaded = rt.vcache.resident_experts;
        let qwen4_max_ctx = rt.max_ctx;
        let chunk = prefill_chunk
            .unwrap_or(PREFILL_CHUNK_MAX)
            .clamp(16, PREFILL_CHUNK_MAX);
        let default_model_id = if tok.dialect == ChatDialect::Qwen4 {
            "qwen4-35b-a3b"
        } else {
            "qwen3.8-flash-next"
        };
        let model_id = model_id_override.unwrap_or_else(|| default_model_id.to_string());
        let runner = Qwen4ModelRunner::new(rt).with_tokenizer(Arc::clone(&tok));
        let dflash2_label = runner
            .rt
            .rt_cfg
            .dflash2_path
            .as_ref()
            .map(|p| format!("{} (k={})", p.display(), runner.rt.rt_cfg.dflash2_max_k))
            .unwrap_or_else(|| "off".to_string());
        eprintln!(
            "[ti-server] loaded Qwen4 GGUF {} | model={} | dialect={:?} | variant={:?} | vram={:.2} GiB | vcache_experts={} (full={}, swaps={}) | kv_quant={:?} (rot={}, grow={}) | hc_q8={} | pcie_auto={} | qsa_kv={} | slots={} | chunk={} | max_ctx={} | mtp_k={} | dflash2={} | spec={:?} | think_wrap={:.2} | queue={} | http://{}",
            gp.display(),
            model_id,
            tok.dialect,
            runner.rt.variant,
            total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            vram_experts_loaded,
            runner.rt.vcache.full_resident,
            runner.rt.rt_cfg.vcache_max_swaps,
            runner.rt.rt_cfg.kv_quant,
            runner.rt.rt_cfg.kv_rot,
            runner.rt.rt_cfg.kv_grow,
            runner.rt.rt_cfg.hc_q8,
            runner.rt.rt_cfg.decode_pcie_auto,
            if runner.rt.rt_cfg.qsa_kv_host {
                "host-uva"
            } else {
                "vram"
            },
            gguf_slots,
            chunk,
            qwen4_max_ctx,
            runner.rt.rt_cfg.mtp_draft_len,
            dflash2_label,
            runner.spec_mode,
            think_wrap_frac,
            MAX_ENGINE_QUEUE,
            addr
        );
        let sched_cfg = SchedulerConfig {
            max_slots: gguf_slots,
            max_batch_tokens: chunk,
            prefill_chunk_size: chunk,
            interactive_batch_prefill_cap: 16,
        };
        let engine = EngineHandle::try_spawn_with_shared_tokenizer(
            runner,
            sched_cfg,
            tok,
            ServerConfig {
                model_id,
                max_context: qwen4_max_ctx,
                vram_experts_loaded,
                total_vram_bytes,
            },
            MAX_ENGINE_QUEUE,
            think_wrap_frac,
        )
        .map_err(|e| (1, e))?;
        let res = serve(listener, engine, Arc::clone(&stop));
        stop.store(true, Ordering::SeqCst);
        res.map_err(|e| (1, format!("[ti-server] error: {e}")))?;
        return Ok(());
    }

    if let Some(gp) = dsv41_gguf_path {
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
            "[ti-server] loaded GGUF {} | model={} | vram={:.2} GiB | vcache_experts={} | slots={} | pcie_frac={:.2} | graphs={} | chunk={} | max_ctx={} | think_wrap={:.2} | queue={} | http://{}",
            gp.display(),
            model_id,
            total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            vram_experts_loaded,
            gguf_slots,
            rt.prefill_pcie_frac,
            rt.use_cuda_graphs,
            chunk,
            rt.max_ctx,
            think_wrap_frac,
            MAX_ENGINE_QUEUE,
            addr
        );
        let sched_cfg = SchedulerConfig {
            max_slots: gguf_slots,
            max_batch_tokens: chunk,
            prefill_chunk_size: chunk,
            interactive_batch_prefill_cap: 16,
        };
        let dsv41_max_ctx = rt.max_ctx;
        let runner = Dsv41ModelRunner::new(rt);
        let engine = EngineHandle::try_spawn_with_think_wrap_frac(
            runner,
            sched_cfg,
            tok,
            ServerConfig {
                model_id,
                max_context: dsv41_max_ctx,
                vram_experts_loaded,
                total_vram_bytes,
            },
            think_wrap_frac,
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
            dsa_kv_host,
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
        "[ti-server] loaded {} | model={} | vram={:.2} GiB | vram_experts={} (vcache={}) | moe_act={} | draft={} (k={}) | cublas={} | graphs={} | chunk={} | max_kv={} | dsa_kv={} | slots={} | think_wrap={:.2} | queue={} | http://{}",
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
        if dsa_kv_host { "host-uva" } else { "vram" },
        hy4_slots,
        think_wrap_frac,
        MAX_ENGINE_QUEUE,
        addr
    );

    let engine = EngineHandle::try_spawn_with_think_wrap_frac(
        rt,
        sched_cfg,
        tok,
        ServerConfig {
            model_id,
            max_context: max_kv_tokens,
            vram_experts_loaded,
            total_vram_bytes,
        },
        think_wrap_frac,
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
