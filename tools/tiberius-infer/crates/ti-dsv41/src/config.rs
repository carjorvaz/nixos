//! `deepseek41` GGUF configuration parser matching `llama_model_deepseek41::load_arch_hparams`.

use std::io;
use ti_format::gguf::{GgufArray, GgufModel, GgufValue};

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
        let rope_orig_ctx = req_usize(m, "deepseek41.rope.scaling.original_context_length")?;
        let context_length = req_usize(m, "deepseek41.context_length")?;
        let rope_factor = req_f32(m, "deepseek41.rope.scaling.factor")?;
        let rope_freq_scale = if rope_factor > 0.0 { 1.0 / rope_factor } else { 1.0 };

        let compress_ratios = val_u32_vec(req(m, "deepseek41.attention.compress_ratios")?)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "bad compress_ratios"))?;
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

        Ok(Self {
            block_count,
            n_embd: req_usize(m, "deepseek41.embedding_length")?,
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

            n_expert: req_usize(m, "deepseek41.expert_count")?,
            n_expert_used: req_usize(m, "deepseek41.expert_used_count")?,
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
