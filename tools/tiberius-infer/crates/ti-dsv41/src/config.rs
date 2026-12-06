use std::io;
use std::path::PathBuf;
use ti_format::gguf::{GgufArray, GgufModel, GgufValue};

use crate::cpu_iq::repack_r4::{
    DEFAULT_R4_DAX_CAP_MIB, DEFAULT_R4_MAX_MIB, DEFAULT_R4_MAX_REPACK_NT, DEFAULT_R4_MIN_HITS,
    DEFAULT_R4_ZONE_A_RESERVE_MIB,
};
use crate::vcache::{VcacheMode, DEFAULT_MIN_SLOTS_PER_LAYER};

#[derive(Clone, Debug)]
pub struct Dsv41Config {
    pub block_count: usize,
    pub n_embd: usize,
    pub context_length: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub n_embd_head_k: usize,
    pub n_embd_head_v: usize,
    pub n_rot: usize,
    pub n_lora_q: usize,
    pub o_lora_rank: usize,
    pub o_group_count: usize,
    pub sliding_window: usize,

    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_expert_shared: usize,
    pub n_ff_exp: usize,
    pub expert_gating_func: u32,
    pub expert_weights_scale: f32,
    pub expert_weights_norm: bool,
    pub swiglu_clamp_exp: Vec<f32>,
    pub swiglu_clamp_shexp: Vec<f32>,

    pub rope_freq_base: f32,
    pub rope_freq_scale: f32,
    pub rope_orig_ctx: usize,
    pub yarn_beta_fast: f32,
    pub yarn_beta_slow: f32,
    pub rms_eps: f32,

    pub indexer_head_count: usize,
    pub indexer_key_length: usize,
    pub indexer_top_k: usize,
    pub compress_ratios: Vec<u32>,
    pub compress_rope_freq_base: f32,
    pub kv_src: Vec<i32>,
    pub topk_src: Vec<i32>,
    pub cand_src: i32,
    pub cand_topk_blocks: usize,
    pub cand_block_size: usize,

    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,

    pub ple_layers: Vec<usize>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_head_dim: usize,
    pub ple_n_heads: usize,
    pub ple_layer_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u32>,
    pub ple_head_vocab_sizes: Vec<u32>,
    pub engram_pad_token_id: usize,
    pub engram_token_map: Vec<i32>,
}

fn req<'a>(m: &'a GgufModel, k: &str) -> io::Result<&'a GgufValue> {
    m.meta(k).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, format!("missing GGUF KV {k}"))
    })
}

fn req_usize(m: &GgufModel, k: &str) -> io::Result<usize> {
    req(m, k)?
        .as_u64()
        .map(|v| v as usize)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("bad int KV {k}")))
}

fn req_f32(m: &GgufModel, k: &str) -> io::Result<f32> {
    req(m, k)?
        .as_f32()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("bad f32 KV {k}")))
}

fn val_u32_vec(v: &GgufValue) -> Option<Vec<u32>> {
    match v {
        GgufValue::Array(GgufArray::U32(a)) => Some(a.clone()),
        GgufValue::Array(GgufArray::I32(a)) => Some(a.iter().map(|&x| x as u32).collect()),
        GgufValue::Array(GgufArray::U64(a)) => Some(a.iter().map(|&x| x as u32).collect()),
        GgufValue::Array(GgufArray::I64(a)) => Some(a.iter().map(|&x| x as u32).collect()),
        _ => None,
    }
}

fn val_u64_vec(v: &GgufValue) -> Option<Vec<u64>> {
    match v {
        GgufValue::Array(GgufArray::U64(a)) => Some(a.clone()),
        GgufValue::Array(GgufArray::I64(a)) => Some(a.iter().map(|&x| x as u64).collect()),
        GgufValue::Array(GgufArray::U32(a)) => Some(a.iter().map(|&x| x as u64).collect()),
        GgufValue::Array(GgufArray::I32(a)) => Some(a.iter().map(|&x| x as u64).collect()),
        _ => None,
    }
}

fn val_i32_vec(v: &GgufValue) -> Option<Vec<i32>> {
    match v {
        GgufValue::Array(GgufArray::I32(a)) => Some(a.clone()),
        GgufValue::Array(GgufArray::U32(a)) => Some(a.iter().map(|&x| x as i32).collect()),
        GgufValue::Array(GgufArray::I64(a)) => Some(a.iter().map(|&x| x as i32).collect()),
        _ => None,
    }
}

impl Dsv41Config {
    pub fn from_gguf(m: &GgufModel) -> io::Result<Self> {
        let arch = req(m, "general.architecture")?
            .as_str()
            .unwrap_or_default();
        if arch != "deepseek41" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("expected general.architecture=deepseek41, got {arch}"),
            ));
        }

        let block_count = req_usize(m, "deepseek41.block_count")?;
        if block_count == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "deepseek41.block_count must be > 0",
            ));
        }
        let rope_orig_ctx = req_usize(m, "deepseek41.rope.scaling.original_context_length")?;
        let context_length = req_usize(m, "deepseek41.context_length")?;
        let rope_factor = req_f32(m, "deepseek41.rope.scaling.factor")?;
        let rope_freq_scale = if rope_factor > 0.0 { 1.0 / rope_factor } else { 1.0 };

        let compress_ratios = val_u32_vec(req(m, "deepseek41.attention.compress_ratios")?)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "bad compress_ratios"))?;
        if compress_ratios.len() < block_count {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "compress_ratios len {} < block_count {block_count}",
                    compress_ratios.len()
                ),
            ));
        }
        let kv_src_arr = val_u32_vec(req(m, "deepseek41.attention.kv_source_layers")?)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "bad kv_source_layers"))?;
        let idx_src_arr = val_u32_vec(req(m, "deepseek41.attention.indexer.source_layers")?)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "bad indexer.source_layers"))?;

        let mut kv_src = vec![-1i32; block_count];
        let mut topk_src = vec![-1i32; block_count];
        let mut last_kv = -1i32;
        let mut last_idx = -1i32;
        for il in 0..block_count {
            let ratio = compress_ratios[il];
            if kv_src_arr.contains(&(il as u32)) {
                last_kv = il as i32;
            }
            if idx_src_arr.contains(&(il as u32)) {
                last_idx = il as i32;
            }
            if ratio == 0 {
                continue;
            }
            if ratio > 2
                || last_kv < 0
                || last_idx < last_kv
                || compress_ratios[last_kv as usize] != ratio
                || compress_ratios[last_idx as usize] != ratio
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid dsv41 kv/indexer source mapping at layer {il}"),
                ));
            }
            kv_src[il] = last_kv;
            topk_src[il] = last_idx;
        }

        let ple_layers: Vec<usize> = m
            .meta("deepseek41.ple.layers")
            .and_then(val_u32_vec)
            .unwrap_or_default()
            .into_iter()
            .map(|x| x as usize)
            .collect();
        let ple_ngram_size = m
            .meta("deepseek41.ple.ngram_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let ple_heads_per_ngram = m
            .meta("deepseek41.ple.heads_per_ngram")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let ple_head_dim = m
            .meta("deepseek41.embedding_length_per_layer_input")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let ple_n_heads = if ple_ngram_size > 1 {
            (ple_ngram_size - 1) * ple_heads_per_ngram
        } else {
            0
        };

        let ple_layer_multipliers = m
            .meta("deepseek41.ple.layer_multipliers")
            .and_then(val_u64_vec)
            .unwrap_or_default();
        let ple_head_offsets = m
            .meta("deepseek41.ple.head_offsets")
            .and_then(val_u32_vec)
            .unwrap_or_default();
        let ple_head_vocab_sizes = m
            .meta("deepseek41.ple.head_vocab_sizes")
            .and_then(val_u32_vec)
            .unwrap_or_default();
        let engram_pad_token_id = m
            .meta("deepseek41.engram.pad_token_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let engram_token_map = m
            .meta("deepseek41.engram.token_map")
            .and_then(val_i32_vec)
            .unwrap_or_default();

        let n_embd = req_usize(m, "deepseek41.embedding_length")?;
        let n_expert = req_usize(m, "deepseek41.expert_count")?;
        let n_expert_used = req_usize(m, "deepseek41.expert_used_count")?;
        if n_embd == 0 || n_expert == 0 || n_expert_used == 0 || n_expert_used > n_expert {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "invalid dsv41 dimensions: n_embd={n_embd} n_expert={n_expert} n_expert_used={n_expert_used}"
                ),
            ));
        }

        Ok(Self {
            block_count,
            n_embd,
            context_length,
            n_head: req_usize(m, "deepseek41.attention.head_count")?,
            n_head_kv: req_usize(m, "deepseek41.attention.head_count_kv")?,
            n_embd_head_k: req_usize(m, "deepseek41.attention.key_length")?,
            n_embd_head_v: req_usize(m, "deepseek41.attention.value_length")?,
            n_rot: req_usize(m, "deepseek41.rope.dimension_count")?,
            n_lora_q: req_usize(m, "deepseek41.attention.q_lora_rank")?,
            o_lora_rank: req_usize(m, "deepseek41.attention.output_lora_rank")?,
            o_group_count: req_usize(m, "deepseek41.attention.output_group_count")?,
            sliding_window: req_usize(m, "deepseek41.attention.sliding_window")?,

            n_expert,
            n_expert_used,
            n_expert_shared: req_usize(m, "deepseek41.expert_shared_count")?,
            n_ff_exp: req_usize(m, "deepseek41.expert_feed_forward_length")?,
            expert_gating_func: req(m, "deepseek41.expert_gating_func")?
                .as_u32()
                .unwrap_or(4),
            expert_weights_scale: req_f32(m, "deepseek41.expert_weights_scale")?,
            expert_weights_norm: req(m, "deepseek41.expert_weights_norm")?
                .as_bool()
                .unwrap_or(true),
            swiglu_clamp_exp: req(m, "deepseek41.swiglu_clamp_exp")?
                .as_f32_slice()
                .unwrap_or(&[])
                .to_vec(),
            swiglu_clamp_shexp: req(m, "deepseek41.swiglu_clamp_shexp")?
                .as_f32_slice()
                .unwrap_or(&[])
                .to_vec(),

            rope_freq_base: req_f32(m, "deepseek41.rope.freq_base")?,
            rope_freq_scale,
            rope_orig_ctx,
            yarn_beta_fast: req_f32(m, "deepseek41.rope.scaling.yarn_beta_fast")?,
            yarn_beta_slow: req_f32(m, "deepseek41.rope.scaling.yarn_beta_slow")?,
            rms_eps: req_f32(m, "deepseek41.attention.layer_norm_rms_epsilon")?,

            indexer_head_count: req_usize(m, "deepseek41.attention.indexer.head_count")?,
            indexer_key_length: req_usize(m, "deepseek41.attention.indexer.key_length")?,
            indexer_top_k: req_usize(m, "deepseek41.attention.indexer.top_k")?,
            compress_ratios,
            compress_rope_freq_base: req_f32(m, "deepseek41.attention.compress_rope_freq_base")?,
            kv_src,
            topk_src,
            cand_src: m
                .meta("deepseek41.attention.indexer.candidate_source_layer")
                .and_then(|v| v.as_i32())
                .unwrap_or(-1),
            cand_topk_blocks: m
                .meta("deepseek41.attention.indexer.candidate_top_k_blocks")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize,
            cand_block_size: m
                .meta("deepseek41.attention.indexer.candidate_block_size")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize,

            hc_mult: req_usize(m, "deepseek41.hyper_connection.count")?,
            hc_sinkhorn_iters: req_usize(m, "deepseek41.hyper_connection.sinkhorn_iterations")?,
            hc_eps: req_f32(m, "deepseek41.hyper_connection.epsilon")?,

            ple_layers,
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_head_dim,
            ple_n_heads,
            ple_layer_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
            engram_pad_token_id,
            engram_token_map,
        })
    }

    #[inline]
    pub fn engram_index(&self, layer: usize) -> Option<usize> {
        self.ple_layers.iter().position(|&l| l == layer)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumaNode0Policy {
    Off,
    Preferred,
    Bind,
}

impl NumaNode0Policy {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "false" | "off" => Some(Self::Off),
            "preferred" | "prefer" => Some(Self::Preferred),
            "1" | "true" | "on" | "bind" => Some(Self::Bind),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Preferred => "preferred",
            Self::Bind => "bind",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackingStoragePolicy {
    Auto,
    Dax,
    PageCache,
}

impl BackingStoragePolicy {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "dax" | "fsdax" | "optane" => Some(Self::Dax),
            "page_cache" | "pagecache" | "zfs" | "data" => Some(Self::PageCache),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Dax => "dax",
            Self::PageCache => "page_cache",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Dsv41RuntimeConfig {
    pub deterministic: bool,
    pub cpu_threads: usize,
    pub dspark_cpu_threads: usize,
    pub vram_cache_mib: Option<usize>,
    pub expert_profile_path: Option<PathBuf>,
    pub record_profile_path: Option<PathBuf>,
    pub profile_phases: bool,
    pub gpu_breakdown: bool,
    pub debug_stats: bool,
    pub prefill_profile: bool,
    pub use_cuda_graphs: bool,
    pub use_trunk_q8_1: bool,
    pub use_f32_splitk: bool,
    pub prefill_pcie_frac: f32,
    pub decode_pcie_min: usize,
    pub decode_mt_pcie_frac: f32,
    pub opt_moe6: u8,
    pub opt_mt: bool,
    pub opt_trunk: bool,
    pub opt_attn: bool,
    pub opt_engram: bool,
    pub opt_r2_moe6: bool,
    pub opt_r2_q5k: bool,
    pub opt_r2_hc: bool,
    pub opt_r2_attn: u8,
    pub opt_r2_q80: bool,
    pub opt_gpu_soa: bool,
    pub fused_cpu_m1: bool,
    pub cpu_gather: Option<bool>,
    pub backing_storage: BackingStoragePolicy,
    pub cpu_r4: bool,
    pub r4_eager: bool,
    pub r4_max_mib: usize,
    pub r4_max_mib_explicit: bool,
    pub r4_dax_cap_mib: usize,
    pub r4_zone_a_reserve_mib: usize,
    pub r4_min_hits: u32,
    pub r4_max_repack_nt: usize,
    pub r4_stats: bool,
    pub r4_async: bool,
    pub r4_iq1m_nolut: bool,
    pub r4_prewarm_mib: usize,
    pub r4_prewarm_ms: u64,
    pub r4_bg_prewarm_mib: usize,
    pub r4_evict_min_age_epochs: u64,
    pub r4_evict_cooldown_epochs: u64,
    pub r4_cold_window_epochs: Option<u64>,
    pub r4_cold_step_cap: Option<u32>,
    pub numa_node0: NumaNode0Policy,
    pub vcache_mode: VcacheMode,
    pub vcache_floor: usize,
    pub vcache_max_swaps: usize,
    pub vcache_admit_min_score: f32,
    pub vcache_ema_decay_override: Option<f32>,
    pub vcache_pin_dma: bool,
    pub vcache_pin_mib: Option<usize>,
    pub dspark_gguf: Option<PathBuf>,
    pub dspark_prune_vocab: usize,
    pub dspark_q2k_r4: bool,
    pub dspark_q8_soa: bool,
    pub dspark_graphs: bool,
    pub dspark_profile: bool,
    pub dspark_prefault: bool,
    pub dspark_woa_f16: bool,
    pub dspark_lazy_head_thresh: f32,
}

impl Default for Dsv41RuntimeConfig {
    fn default() -> Self {
        Self {
            deterministic: false,
            cpu_threads: 12,
            dspark_cpu_threads: 12,
            vram_cache_mib: None,
            expert_profile_path: None,
            record_profile_path: None,
            profile_phases: false,
            gpu_breakdown: false,
            debug_stats: false,
            prefill_profile: false,
            use_cuda_graphs: true,
            use_trunk_q8_1: true,
            use_f32_splitk: true,
            prefill_pcie_frac: 0.40,
            decode_pcie_min: usize::MAX,
            decode_mt_pcie_frac: 0.0,
            opt_moe6: 1,
            opt_mt: true,
            opt_trunk: true,
            opt_attn: true,
            opt_engram: true,
            opt_r2_moe6: true,
            opt_r2_q5k: true,
            opt_r2_hc: true,
            opt_r2_attn: 2,
            opt_r2_q80: true,
            opt_gpu_soa: true,
            fused_cpu_m1: true,
            cpu_gather: None,
            backing_storage: BackingStoragePolicy::Auto,
            cpu_r4: true,
            r4_eager: false,
            r4_max_mib: DEFAULT_R4_MAX_MIB,
            r4_max_mib_explicit: false,
            r4_dax_cap_mib: DEFAULT_R4_DAX_CAP_MIB,
            r4_zone_a_reserve_mib: DEFAULT_R4_ZONE_A_RESERVE_MIB,
            r4_min_hits: DEFAULT_R4_MIN_HITS,
            r4_max_repack_nt: DEFAULT_R4_MAX_REPACK_NT,
            r4_stats: false,
            r4_async: true,
            r4_iq1m_nolut: false,
            r4_prewarm_mib: 0,
            r4_prewarm_ms: 2000,
            r4_bg_prewarm_mib: 0,
            r4_evict_min_age_epochs: 16_000,
            r4_evict_cooldown_epochs: 200,
            r4_cold_window_epochs: None,
            r4_cold_step_cap: None,
            numa_node0: NumaNode0Policy::Bind,
            vcache_mode: VcacheMode::Global,
            vcache_floor: DEFAULT_MIN_SLOTS_PER_LAYER,
            vcache_max_swaps: 2,
            vcache_admit_min_score: 1.5,
            vcache_ema_decay_override: None,
            vcache_pin_dma: false,
            vcache_pin_mib: None,
            dspark_gguf: None,
            dspark_prune_vocab: 0,
            dspark_q2k_r4: true,
            dspark_q8_soa: true,
            dspark_graphs: true,
            dspark_profile: false,
            dspark_prefault: true,
            dspark_woa_f16: false,
            dspark_lazy_head_thresh: 0.42,
        }
    }
}

fn parse_env_bool(name: &str, raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Ok(true),
        "0" | "false" | "off" | "no" => Ok(false),
        other => Err(format!("invalid boolean for {name}: {other:?}")),
    }
}

fn parse_env_usize(name: &str, raw: &str) -> Result<usize, String> {
    raw.trim()
        .parse::<usize>()
        .map_err(|e| format!("invalid usize for {name}: {raw:?} ({e})"))
}

fn parse_env_u32(name: &str, raw: &str) -> Result<u32, String> {
    raw.trim()
        .parse::<u32>()
        .map_err(|e| format!("invalid u32 for {name}: {raw:?} ({e})"))
}

fn parse_env_u64(name: &str, raw: &str) -> Result<u64, String> {
    raw.trim()
        .parse::<u64>()
        .map_err(|e| format!("invalid u64 for {name}: {raw:?} ({e})"))
}

fn parse_env_u8(name: &str, raw: &str) -> Result<u8, String> {
    raw.trim()
        .parse::<u8>()
        .map_err(|e| format!("invalid u8 for {name}: {raw:?} ({e})"))
}

fn parse_env_f32(name: &str, raw: &str) -> Result<f32, String> {
    let v = raw
        .trim()
        .parse::<f32>()
        .map_err(|e| format!("invalid f32 for {name}: {raw:?} ({e})"))?;
    if !v.is_finite() {
        return Err(format!("non-finite f32 for {name}: {raw:?}"));
    }
    Ok(v)
}

impl Dsv41RuntimeConfig {
    pub fn from_env() -> Result<Self, String> {
        Self::parse_from(|k| std::env::var(k).ok())
    }

    pub fn from_env_or_default() -> Self {
        Self::from_env().unwrap_or_default()
    }

    pub fn parse_from<F>(mut get: F) -> Result<Self, String>
    where
        F: FnMut(&str) -> Option<String>,
    {
        let mut get_ne = |k: &str| -> Option<String> {
            get(k).and_then(|v| {
                let t = v.trim();
                if t.is_empty() {
                    None
                } else {
                    Some(t.to_string())
                }
            })
        };

        let mut cfg = Self::default();

        if let Some(v) = get_ne("TI_DSV41_DETERMINISTIC") {
            cfg.deterministic = parse_env_bool("TI_DSV41_DETERMINISTIC", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_THREADS") {
            cfg.cpu_threads = parse_env_usize("TI_DSV41_THREADS", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_CPU_THREADS") {
            cfg.dspark_cpu_threads = parse_env_usize("TI_DSV41_CPU_THREADS", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_VCACHE_MIB") {
            cfg.vram_cache_mib = Some(parse_env_usize("TI_DSV41_VCACHE_MIB", &v)?);
        }
        if let Some(v) = get_ne("TI_DSV41_EXPERT_PROFILE") {
            cfg.expert_profile_path = Some(PathBuf::from(v));
        }
        if let Some(v) = get_ne("TI_DSV41_RECORD_EXPERT_PROFILE") {
            cfg.record_profile_path = Some(PathBuf::from(v));
        }
        if let Some(v) = get_ne("TI_DSV41_PROFILE") {
            cfg.profile_phases = parse_env_bool("TI_DSV41_PROFILE", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_GPU_BREAKDOWN") {
            cfg.gpu_breakdown = parse_env_bool("TI_DSV41_GPU_BREAKDOWN", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_DEBUG_STATS") {
            cfg.debug_stats = parse_env_bool("TI_DSV41_DEBUG_STATS", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_PREFILL_PROFILE") {
            cfg.prefill_profile = parse_env_bool("TI_DSV41_PREFILL_PROFILE", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_CUDA_GRAPHS") {
            cfg.use_cuda_graphs = parse_env_bool("TI_DSV41_CUDA_GRAPHS", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_TRUNK_Q8_1") {
            cfg.use_trunk_q8_1 = parse_env_bool("TI_DSV41_TRUNK_Q8_1", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_F32_SPLITK") {
            cfg.use_f32_splitk = parse_env_bool("TI_DSV41_F32_SPLITK", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_PREFILL_PCIE_FRAC") {
            cfg.prefill_pcie_frac = parse_env_f32("TI_DSV41_PREFILL_PCIE_FRAC", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_DECODE_PCIE_MIN") {
            cfg.decode_pcie_min = parse_env_usize("TI_DSV41_DECODE_PCIE_MIN", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_DECODE_MT_PCIE_FRAC") {
            cfg.decode_mt_pcie_frac = parse_env_f32("TI_DSV41_DECODE_MT_PCIE_FRAC", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_OPT_MOE6") {
            cfg.opt_moe6 = parse_env_u8("TI_DSV41_OPT_MOE6", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_OPT_MT") {
            cfg.opt_mt = parse_env_bool("TI_DSV41_OPT_MT", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_OPT_TRUNK") {
            cfg.opt_trunk = parse_env_bool("TI_DSV41_OPT_TRUNK", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_OPT_ATTN") {
            cfg.opt_attn = parse_env_bool("TI_DSV41_OPT_ATTN", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_OPT_ENGRAM") {
            cfg.opt_engram = parse_env_bool("TI_DSV41_OPT_ENGRAM", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R2_MOE6") {
            cfg.opt_r2_moe6 = parse_env_bool("TI_DSV41_R2_MOE6", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R2_Q5K") {
            cfg.opt_r2_q5k = parse_env_bool("TI_DSV41_R2_Q5K", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R2_HC") {
            cfg.opt_r2_hc = parse_env_bool("TI_DSV41_R2_HC", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R2_ATTN") {
            cfg.opt_r2_attn = parse_env_u8("TI_DSV41_R2_ATTN", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R2_Q80") {
            cfg.opt_r2_q80 = parse_env_bool("TI_DSV41_R2_Q80", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_OPT_GPU_SOA") {
            cfg.opt_gpu_soa = parse_env_bool("TI_DSV41_OPT_GPU_SOA", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_FUSED_CPU_M1") {
            cfg.fused_cpu_m1 = parse_env_bool("TI_DSV41_FUSED_CPU_M1", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_CPU_GATHER") {
            cfg.cpu_gather = Some(parse_env_bool("TI_DSV41_CPU_GATHER", &v)?);
        }
        if let Some(v) = get_ne("TI_DSV41_BACKING_STORAGE") {
            cfg.backing_storage = BackingStoragePolicy::parse(&v)
                .ok_or_else(|| format!("invalid TI_DSV41_BACKING_STORAGE: {v:?}"))?;
        }
        if let Some(v) = get_ne("TI_DSV41_CPU_R4") {
            cfg.cpu_r4 = parse_env_bool("TI_DSV41_CPU_R4", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R4_EAGER") {
            cfg.r4_eager = parse_env_bool("TI_DSV41_R4_EAGER", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R4_MAX_MIB") {
            if v.eq_ignore_ascii_case("auto") {
                cfg.r4_max_mib = DEFAULT_R4_MAX_MIB;
                cfg.r4_max_mib_explicit = false;
            } else {
                cfg.r4_max_mib = parse_env_usize("TI_DSV41_R4_MAX_MIB", &v)?;
                cfg.r4_max_mib_explicit = true;
            }
        }
        if let Some(v) = get_ne("TI_DSV41_R4_DAX_CAP_MIB") {
            cfg.r4_dax_cap_mib = parse_env_usize("TI_DSV41_R4_DAX_CAP_MIB", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R4_ZONE_A_RESERVE_MIB") {
            cfg.r4_zone_a_reserve_mib = parse_env_usize("TI_DSV41_R4_ZONE_A_RESERVE_MIB", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R4_MIN_HITS") {
            cfg.r4_min_hits = parse_env_u32("TI_DSV41_R4_MIN_HITS", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R4_MAX_REPACK_NT") {
            cfg.r4_max_repack_nt = parse_env_usize("TI_DSV41_R4_MAX_REPACK_NT", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R4_STATS") {
            cfg.r4_stats = parse_env_bool("TI_DSV41_R4_STATS", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R4_ASYNC") {
            cfg.r4_async = parse_env_bool("TI_DSV41_R4_ASYNC", &v)?;
        } else {
            cfg.r4_async = !cfg.deterministic;
        }
        if let Some(v) = get_ne("TI_DSV41_R4_IQ1M_NOLUT") {
            cfg.r4_iq1m_nolut = parse_env_bool("TI_DSV41_R4_IQ1M_NOLUT", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R4_PREWARM_MIB") {
            cfg.r4_prewarm_mib = parse_env_usize("TI_DSV41_R4_PREWARM_MIB", &v)?;
        } else if cfg.deterministic {
            cfg.r4_prewarm_mib = 0;
        }
        if let Some(v) = get_ne("TI_DSV41_R4_PREWARM_MS") {
            cfg.r4_prewarm_ms = parse_env_u64("TI_DSV41_R4_PREWARM_MS", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R4_BG_PREWARM_MIB") {
            cfg.r4_bg_prewarm_mib = parse_env_usize("TI_DSV41_R4_BG_PREWARM_MIB", &v)?;
        } else if cfg.deterministic {
            cfg.r4_bg_prewarm_mib = 0;
        }
        if let Some(v) = get_ne("TI_DSV41_R4_EVICT_AGE") {
            cfg.r4_evict_min_age_epochs = parse_env_u64("TI_DSV41_R4_EVICT_AGE", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R4_EVICT_COOLDOWN") {
            cfg.r4_evict_cooldown_epochs = parse_env_u64("TI_DSV41_R4_EVICT_COOLDOWN", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_R4_COLD_WINDOW") {
            if v.eq_ignore_ascii_case("auto") {
                cfg.r4_cold_window_epochs = None;
            } else {
                cfg.r4_cold_window_epochs = Some(parse_env_u64("TI_DSV41_R4_COLD_WINDOW", &v)?);
            }
        }
        if let Some(v) = get_ne("TI_DSV41_R4_COLD_STEP_CAP") {
            if v.eq_ignore_ascii_case("auto") {
                cfg.r4_cold_step_cap = None;
            } else {
                cfg.r4_cold_step_cap = Some(parse_env_u32("TI_DSV41_R4_COLD_STEP_CAP", &v)?);
            }
        }
        if let Some(v) = get_ne("TI_DSV41_NUMA_NODE0") {
            cfg.numa_node0 = NumaNode0Policy::parse(&v)
                .ok_or_else(|| format!("invalid TI_DSV41_NUMA_NODE0: {v:?}"))?;
        }
        if let Some(v) = get_ne("TI_DSV41_VCACHE_MODE") {
            cfg.vcache_mode = VcacheMode::parse(&v)
                .ok_or_else(|| format!("invalid TI_DSV41_VCACHE_MODE: {v:?}"))?;
        }
        if let Some(v) = get_ne("TI_DSV41_VCACHE_FLOOR") {
            cfg.vcache_floor = parse_env_usize("TI_DSV41_VCACHE_FLOOR", &v)?;
        }
        cfg.vcache_max_swaps = match get_ne("TI_DSV41_VCACHE_MAX_SWAPS") {
            Some(v) => parse_env_usize("TI_DSV41_VCACHE_MAX_SWAPS", &v)?,
            None => match cfg.vcache_mode {
                VcacheMode::Global => 2,
                VcacheMode::Uniform => 1,
            },
        };
        cfg.vcache_admit_min_score = match get_ne("TI_DSV41_VCACHE_ADMIT_MIN") {
            Some(v) => parse_env_f32("TI_DSV41_VCACHE_ADMIT_MIN", &v)?,
            None => match cfg.vcache_mode {
                VcacheMode::Global => 1.5,
                VcacheMode::Uniform => 0.0,
            },
        };
        if let Some(v) = get_ne("TI_DSV41_VCACHE_EMA_DECAY") {
            cfg.vcache_ema_decay_override = Some(parse_env_f32("TI_DSV41_VCACHE_EMA_DECAY", &v)?);
        }
        if let Some(v) = get_ne("TI_DSV41_VCACHE_PIN_DMA") {
            cfg.vcache_pin_dma = parse_env_bool("TI_DSV41_VCACHE_PIN_DMA", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_VCACHE_PIN_MIB") {
            cfg.vcache_pin_mib = Some(parse_env_usize("TI_DSV41_VCACHE_PIN_MIB", &v)?);
        }
        if let Some(v) = get_ne("TI_DSV41_DSPARK_GGUF") {
            cfg.dspark_gguf = Some(PathBuf::from(v));
        }
        if let Some(v) = get_ne("TI_DSV41_DSPARK_PRUNE_VOCAB") {
            cfg.dspark_prune_vocab = parse_env_usize("TI_DSV41_DSPARK_PRUNE_VOCAB", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_DSPARK_Q2K_R4") {
            cfg.dspark_q2k_r4 = parse_env_bool("TI_DSV41_DSPARK_Q2K_R4", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_DSPARK_Q8_SOA") {
            cfg.dspark_q8_soa = parse_env_bool("TI_DSV41_DSPARK_Q8_SOA", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_DSPARK_GRAPHS") {
            cfg.dspark_graphs = parse_env_bool("TI_DSV41_DSPARK_GRAPHS", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_DSPARK_PROFILE") {
            cfg.dspark_profile = parse_env_bool("TI_DSV41_DSPARK_PROFILE", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_DSPARK_PREFAULT") {
            cfg.dspark_prefault = parse_env_bool("TI_DSV41_DSPARK_PREFAULT", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_DSPARK_WOA_F16") {
            cfg.dspark_woa_f16 = parse_env_bool("TI_DSV41_DSPARK_WOA_F16", &v)?;
        }
        if let Some(v) = get_ne("TI_DSV41_DSPARK_LAZY_HEAD_THRESH") {
            cfg.dspark_lazy_head_thresh = parse_env_f32("TI_DSV41_DSPARK_LAZY_HEAD_THRESH", &v)?;
        }

        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.cpu_threads == 0 || self.cpu_threads > 64 {
            return Err(format!(
                "TI_DSV41_THREADS ({}) must be in 1..=64",
                self.cpu_threads
            ));
        }
        if self.dspark_cpu_threads == 0 || self.dspark_cpu_threads > 64 {
            return Err(format!(
                "TI_DSV41_CPU_THREADS ({}) must be in 1..=64",
                self.dspark_cpu_threads
            ));
        }
        if !self.prefill_pcie_frac.is_finite() || !(0.0..=1.0).contains(&self.prefill_pcie_frac) {
            return Err(format!(
                "TI_DSV41_PREFILL_PCIE_FRAC ({}) must be in 0.0..=1.0",
                self.prefill_pcie_frac
            ));
        }
        if !self.decode_mt_pcie_frac.is_finite() || !(0.0..=1.0).contains(&self.decode_mt_pcie_frac) {
            return Err(format!(
                "TI_DSV41_DECODE_MT_PCIE_FRAC ({}) must be in 0.0..=1.0",
                self.decode_mt_pcie_frac
            ));
        }
        if self.r4_dax_cap_mib > 256 * 1024 {
            return Err(format!(
                "TI_DSV41_R4_DAX_CAP_MIB ({}) must be <= 262144",
                self.r4_dax_cap_mib
            ));
        }
        if self.r4_zone_a_reserve_mib < 1024 || self.r4_zone_a_reserve_mib > 128 * 1024 {
            return Err(format!(
                "TI_DSV41_R4_ZONE_A_RESERVE_MIB ({}) must be in 1024..=131072",
                self.r4_zone_a_reserve_mib
            ));
        }
        if self.r4_min_hits == 0 {
            return Err("TI_DSV41_R4_MIN_HITS must be >= 1".to_string());
        }
        if self.r4_evict_min_age_epochs == 0 {
            return Err("TI_DSV41_R4_EVICT_AGE must be >= 1".to_string());
        }
        if let Some(cap) = self.r4_cold_step_cap {
            if cap > 64 {
                return Err(format!(
                    "TI_DSV41_R4_COLD_STEP_CAP ({cap}) must be <= 64"
                ));
            }
        }
        if self.vcache_max_swaps == 0 || self.vcache_max_swaps > 6 {
            return Err(format!(
                "TI_DSV41_VCACHE_MAX_SWAPS ({}) must be in 1..=6",
                self.vcache_max_swaps
            ));
        }
        if !self.vcache_admit_min_score.is_finite() || self.vcache_admit_min_score < 0.0 {
            return Err(format!(
                "TI_DSV41_VCACHE_ADMIT_MIN ({}) must be finite and >= 0.0",
                self.vcache_admit_min_score
            ));
        }
        if let Some(d) = self.vcache_ema_decay_override {
            if !d.is_finite() || d <= 0.5 || d > 0.9999 {
                return Err(format!(
                    "TI_DSV41_VCACHE_EMA_DECAY ({d}) must be in (0.5, 0.9999]"
                ));
            }
        }
        if !self.dspark_lazy_head_thresh.is_finite()
            || !(0.0..=2.0).contains(&self.dspark_lazy_head_thresh)
        {
            return Err(format!(
                "TI_DSV41_DSPARK_LAZY_HEAD_THRESH ({}) must be in 0.0..=2.0",
                self.dspark_lazy_head_thresh
            ));
        }
        Ok(())
    }

    pub fn effective_vcache_pin_mib(&self) -> Option<usize> {
        self.vcache_pin_mib.or(if self.vcache_pin_dma {
            Some(64 * 1024)
        } else {
            None
        })
    }
}
