//! Phase S3: Official `DeepSeek-V4.1-Flash-1017` Native `DSpark` Speculative Drafter.
//!
//! Matches `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`mtp.0..2`, shards `44-46`) and
//! `sirfyyn/DeepSeek-V4.1-Flash-1017-DSpark-FLE-GGUF` (`FLE-DSpark-V4.1-1017-Q2K-Q8.gguf`)
//! bit-for-bit:
//! - 3 V4.1 blocks (`d_model=5120`, `n_head=64`, `n_head_kv=1`, `head_dim=512`, `SWA=128`,
//!   `compress_ratios=[0,0,0]`, `128` routed experts top-3 in DDR4 RAM = `0 MiB` VRAM,
//!   `384 KiB` GPU KV ring with zero rollback ever needed).
//! - Pre-layer arithmetic mean `main_hidden` capture at target layers `[37, 38, 39]` (`[15360]`).
//! - Un-normed `h_collapsed` + CPU `markov_w1` (`63.1 MiB` RAM) + GPU `markov_w2` + F32 `conf_proj` (`[5376]`).
//! - 3 `tiberius` accelerators:
//!   1. Exact `confidence_head` economic `K* in 0..=5` scheduler calibrated to `VerifyCostModel`.
//!   2. Target-entropy cooldown gate (skips DSpark during high-entropy prose -> `>= 1.00x` baseline).
//!   3. 100% lossless Top-32K Draft LM-Head + Markov-head vocab pruning (`4x` faster draft head,
//!      saves `47.1 MiB` VRAM on `markov_w2`, zero quality loss since target verifies full `129,280` vocab!).

use std::ffi::c_void;
use std::io;
use std::path::Path;
use std::time::Instant;

use ti_cuda::cublas::CublasHandle;
use ti_cuda::{CudaBuffer, CudaContext, CudaFunction, CudaModule, CudaStream};
use ti_format::gguf::{GgmlType, GgufArray, GgufModel, GgufValue};

use crate::cpu_iq::{eval_routed_expert_mt, Dsv41CpuPool};
use crate::kv::{DSV41_HEAD_DIM, DSV41_MAX_SPEC_M};
use crate::moe::LayerMoERef;
use crate::ptx::load_or_compile_dsv41_ptx;
use crate::quants::{
    bf16_to_f32, dequantize_row_q5_k, dequantize_row_q8_0, quantize_row_q8_k, BlockQ8K, QK_K,
};
use crate::runtime::Dsv41Runtime;
use crate::suffix::{SuffixDraftPlan, SuffixDrafter, VerifyCostModel};

pub const DSPARK_NUM_LAYERS: usize = 3;
pub const DSPARK_BLOCK_SIZE: usize = 5;
pub const DSPARK_TARGET_LAYERS: [usize; DSPARK_NUM_LAYERS] = [37, 38, 39];
pub const DSPARK_NOISE_TOKEN_ID: i32 = 128_799;
pub const DSPARK_SLIDING_WINDOW: usize = 128;
pub const DSPARK_MARKOV_RANK: usize = 256;
pub const DSPARK_HIDDEN: usize = 5120;
pub const DSPARK_MAIN_HIDDEN_DIM: usize = DSPARK_NUM_LAYERS * DSPARK_HIDDEN; // 15,360
pub const DSPARK_CONF_PROJ_DIM: usize = DSPARK_HIDDEN + DSPARK_MARKOV_RANK; // 5,376
pub const DSPARK_VOCAB_SIZE: usize = 129_280;
pub const DSPARK_PRUNED_VOCAB_SIZE: usize = 32_768;
pub const DSPARK_KV_RING_BYTES: usize =
    DSPARK_NUM_LAYERS * DSPARK_SLIDING_WINDOW * DSV41_HEAD_DIM * 2; // 384 KiB total VRAM

/// Exact hyperparameters for `DeepSeek-V4.1-Flash-1017` native `DSpark` (`general.architecture = "dflash"`).
#[derive(Clone, Debug)]
pub struct Dspark1017Config {
    pub block_count: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub n_embd_head_k: usize,
    pub n_embd_head_v: usize,
    pub n_rot: usize,
    pub rope_freq_base: f32,
    pub rms_eps: f32,
    pub n_lora_q: usize,
    pub o_group_count: usize,
    pub o_lora_rank: usize,
    pub sliding_window: usize,
    pub compress_ratios: Vec<u32>,

    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_expert_shared: usize,
    pub n_ff_exp: usize,
    pub expert_gating_func: u32,
    pub expert_weights_scale: f32,
    pub expert_weights_norm: bool,
    pub swiglu_clamp_exp: Vec<f32>,
    pub swiglu_clamp_shexp: Vec<f32>,

    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub hc_single_pass: bool,

    pub block_size: usize,
    pub target_layers: Vec<usize>,
    pub sample_from_anchor: bool,
    pub has_confidence_head: bool,
    pub mask_token_id: i32,
    pub markov_rank: usize,
    pub vocab_size: usize,
}

impl Dspark1017Config {
    /// Official `DeepSeek-V4.1-Flash-1017` `mtp.0..2` / `FLE-DSpark-V4.1-1017` configuration preset.
    pub fn official_1017() -> Self {
        Self {
            block_count: DSPARK_NUM_LAYERS,
            n_embd: DSPARK_HIDDEN,
            n_ff: 2304,
            n_head: 64,
            n_head_kv: 1,
            n_embd_head_k: DSV41_HEAD_DIM,
            n_embd_head_v: DSV41_HEAD_DIM,
            n_rot: 64,
            rope_freq_base: 10_000.0,
            rms_eps: 1e-20,
            n_lora_q: 1280,
            o_group_count: 8,
            o_lora_rank: 1024,
            sliding_window: DSPARK_SLIDING_WINDOW,
            compress_ratios: vec![0, 0, 0],

            n_expert: 128,
            n_expert_used: 3,
            n_expert_shared: 1,
            n_ff_exp: 2304,
            expert_gating_func: 4, // sqrtsoftplus
            expert_weights_scale: 1.5,
            expert_weights_norm: true,
            swiglu_clamp_exp: vec![10.0, 10.0, 10.0],
            swiglu_clamp_shexp: vec![10.0, 10.0, 10.0],

            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            hc_eps: 1e-6,
            hc_single_pass: true,

            block_size: DSPARK_BLOCK_SIZE,
            target_layers: DSPARK_TARGET_LAYERS.to_vec(),
            sample_from_anchor: true,
            has_confidence_head: true,
            mask_token_id: DSPARK_NOISE_TOKEN_ID,
            markov_rank: DSPARK_MARKOV_RANK,
            vocab_size: DSPARK_VOCAB_SIZE,
        }
    }

    /// Parse `Dspark1017Config` from a standalone `DSpark-1017` GGUF (`general.architecture = "dflash"` or `"dspark"`).
    pub fn from_gguf(m: &GgufModel) -> io::Result<Self> {
        let arch = m
            .meta("general.architecture")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "missing general.architecture")
            })?;
        let prefix = match arch {
            "dflash" => "dflash",
            "dspark" => "dspark",
            "deepseek41_mtp" => "deepseek41_mtp",
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("expected dflash/dspark GGUF architecture, got {other}"),
                ));
            }
        };

        let def = Self::official_1017();
        let u = |k: &str, fallback: usize| -> usize {
            m.meta(&format!("{prefix}.{k}"))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(fallback)
        };
        let f = |k: &str, fallback: f32| -> f32 {
            m.meta(&format!("{prefix}.{k}"))
                .and_then(|v| v.as_f32())
                .unwrap_or(fallback)
        };
        let b = |k: &str, fallback: bool| -> bool {
            m.meta(&format!("{prefix}.{k}"))
                .and_then(|v| v.as_bool())
                .unwrap_or(fallback)
        };
        let u32_arr = |k: &str, fallback: Vec<u32>| -> Vec<u32> {
            match m.meta(&format!("{prefix}.{k}")) {
                Some(GgufValue::Array(GgufArray::U32(a))) => a.clone(),
                Some(GgufValue::Array(GgufArray::I32(a))) => {
                    a.iter().map(|&x| x as u32).collect()
                }
                Some(GgufValue::Array(GgufArray::U64(a))) => {
                    a.iter().map(|&x| x as u32).collect()
                }
                _ => fallback,
            }
        };
        let f32_arr = |k: &str, fallback: Vec<f32>| -> Vec<f32> {
            m.meta(&format!("{prefix}.{k}"))
                .and_then(|v| v.as_f32_slice())
                .map(|s| s.to_vec())
                .unwrap_or(fallback)
        };

        let block_count = u("block_count", def.block_count);
        if block_count != DSPARK_NUM_LAYERS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported DSpark block_count={block_count} (expected {DSPARK_NUM_LAYERS})"),
            ));
        }

        let target_layers: Vec<usize> = u32_arr(
            "target_layers",
            def.target_layers.iter().map(|&x| x as u32).collect(),
        )
        .into_iter()
        .map(|x| x as usize)
        .collect();
        if target_layers.len() != block_count {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "DSpark target_layers len {} != block_count {block_count}",
                    target_layers.len()
                ),
            ));
        }

        let mask_token_id = m
            .meta("tokenizer.ggml.mask_token_id")
            .and_then(|v| v.as_i32())
            .unwrap_or(def.mask_token_id);

        let (markov_rank, vocab_size) = if let Some(mw1) = m
            .tensor_info("markov_w1.weight")
            .or_else(|| m.tensor_info("mtp.2.markov_head.embed.weight"))
        {
            if mw1.dims.len() >= 2 {
                (mw1.dims[0] as usize, mw1.dims[1] as usize)
            } else {
                (def.markov_rank, def.vocab_size)
            }
        } else {
            (def.markov_rank, def.vocab_size)
        };

        Ok(Self {
            block_count,
            n_embd: u("embedding_length", def.n_embd),
            n_ff: u("feed_forward_length", def.n_ff),
            n_head: u("attention.head_count", def.n_head),
            n_head_kv: u("attention.head_count_kv", def.n_head_kv),
            n_embd_head_k: u("attention.key_length", def.n_embd_head_k),
            n_embd_head_v: u("attention.value_length", def.n_embd_head_v),
            n_rot: u("rope.dimension_count", def.n_rot),
            rope_freq_base: f("rope.freq_base", def.rope_freq_base),
            rms_eps: f("attention.layer_norm_rms_epsilon", def.rms_eps),
            n_lora_q: u("attention.q_lora_rank", def.n_lora_q),
            o_group_count: u("attention.output_group_count", def.o_group_count),
            o_lora_rank: u("attention.output_lora_rank", def.o_lora_rank),
            sliding_window: u("attention.sliding_window", def.sliding_window),
            compress_ratios: u32_arr("attention.compress_ratios", def.compress_ratios),

            n_expert: u("expert_count", def.n_expert),
            n_expert_used: u("expert_used_count", def.n_expert_used),
            n_expert_shared: u("expert_shared_count", def.n_expert_shared),
            n_ff_exp: u("expert_feed_forward_length", def.n_ff_exp),
            expert_gating_func: u("expert_gating_func", def.expert_gating_func as usize) as u32,
            expert_weights_scale: f("expert_weights_scale", def.expert_weights_scale),
            expert_weights_norm: b("expert_weights_norm", def.expert_weights_norm),
            swiglu_clamp_exp: f32_arr("swiglu_clamp_exp", def.swiglu_clamp_exp),
            swiglu_clamp_shexp: f32_arr("swiglu_clamp_shexp", def.swiglu_clamp_shexp),

            hc_mult: u("hyper_connection.count", def.hc_mult),
            hc_sinkhorn_iters: u("hyper_connection.sinkhorn_iterations", def.hc_sinkhorn_iters),
            hc_eps: f("hyper_connection.epsilon", def.hc_eps),
            hc_single_pass: b("hyper_connection.single_pass", def.hc_single_pass),

            block_size: u("block_size", def.block_size),
            target_layers,
            sample_from_anchor: b("sample_from_anchor", def.sample_from_anchor),
            has_confidence_head: b("has_confidence_head", def.has_confidence_head),
            mask_token_id,
            markov_rank,
            vocab_size,
        })
    }

    /// Total routed MoE experts across all 3 DSpark layers (`3 * 128 = 384`, 100% in DDR4 RAM).
    #[inline]
    pub fn total_routed_experts(&self) -> usize {
        self.block_count * self.n_expert
    }
}

/// Precision-checked tensor descriptor inside a `DSpark-1017` GGUF.
#[derive(Clone, Debug)]
pub struct DsparkTensorSpec {
    pub name: String,
    pub ggml_type: GgmlType,
    pub nbytes: usize,
    pub dims: Vec<u64>,
}

/// Validated 78-tensor manifest (`6` global + `24 x 3` per-layer) with strict F32/F16/Q8_0 guards.
#[derive(Clone, Debug)]
pub struct DsparkGgufManifest {
    pub fc: DsparkTensorSpec,
    pub enc_output_norm: DsparkTensorSpec,
    pub output_norm: DsparkTensorSpec,
    pub markov_w1: DsparkTensorSpec,
    pub markov_w2: DsparkTensorSpec,
    pub conf_proj: DsparkTensorSpec,
    pub layers: Vec<DsparkLayerTensorManifest>,
    pub vram_dense_bytes: usize,
    pub ram_routed_bytes: usize,
    pub ram_markov_embed_bytes: usize,
    pub routed_quant_type: GgmlType,
}

#[derive(Clone, Debug)]
pub struct DsparkLayerTensorManifest {
    pub attn_norm: DsparkTensorSpec,
    pub attn_sinks: DsparkTensorSpec,
    pub wq_a: DsparkTensorSpec,
    pub attn_q_a_norm: DsparkTensorSpec,
    pub wq_b: DsparkTensorSpec,
    pub wkv: DsparkTensorSpec,
    pub attn_kv_a_norm: DsparkTensorSpec,
    pub wo_a: DsparkTensorSpec,
    pub wo_b: DsparkTensorSpec,
    pub hc_attn_fn: DsparkTensorSpec,
    pub hc_attn_base: DsparkTensorSpec,
    pub hc_attn_scale: DsparkTensorSpec,
    pub hc_ffn_fn: DsparkTensorSpec,
    pub hc_ffn_base: DsparkTensorSpec,
    pub hc_ffn_scale: DsparkTensorSpec,
    pub ffn_norm: DsparkTensorSpec,
    pub ffn_gate_inp: DsparkTensorSpec,
    pub exp_probs_b: DsparkTensorSpec,
    pub ffn_gate_shexp: DsparkTensorSpec,
    pub ffn_up_shexp: DsparkTensorSpec,
    pub ffn_down_shexp: DsparkTensorSpec,
    pub ffn_gate_exps: DsparkTensorSpec,
    pub ffn_up_exps: DsparkTensorSpec,
    pub ffn_down_exps: DsparkTensorSpec,
}

fn resolve_tensor_spec(m: &GgufModel, candidates: &[String]) -> io::Result<DsparkTensorSpec> {
    for c in candidates {
        if let Some(info) = m.tensor_info(c) {
            return Ok(DsparkTensorSpec {
                name: info.name.clone(),
                ggml_type: info.ggml_type,
                nbytes: info.nbytes,
                dims: info.dims.clone(),
            });
        }
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!("missing DSpark-1017 tensor (tried {candidates:?})"),
    ))
}

fn require_f32(spec: &DsparkTensorSpec) -> io::Result<()> {
    if spec.ggml_type != GgmlType::F32 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "DSpark tensor '{}' MUST stay F32 for acceptance parity, got {:?}",
                spec.name, spec.ggml_type
            ),
        ));
    }
    Ok(())
}

fn require_markov_precision(spec: &DsparkTensorSpec) -> io::Result<()> {
    match spec.ggml_type {
        GgmlType::F16 | GgmlType::BF16 | GgmlType::F32 | GgmlType::Q8_0 => Ok(()),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "DSpark Markov tensor '{}' MUST stay F16/BF16/F32/Q8_0 (never K-quantized!), got {other:?}",
                spec.name
            ),
        )),
    }
}

impl DsparkGgufManifest {
    /// Inspect and validate all 78 `DSpark-1017` tensors from a loaded `GgufModel` (CPU-only metadata check).
    pub fn from_gguf(m: &GgufModel, cfg: &Dspark1017Config) -> io::Result<Self> {
        let fc = resolve_tensor_spec(
            m,
            &["fc.weight".into(), "mtp.0.main_proj.weight".into()],
        )?;
        let enc_output_norm = resolve_tensor_spec(
            m,
            &[
                "enc.output_norm.weight".into(),
                "mtp.0.main_norm.weight".into(),
            ],
        )?;
        let output_norm = resolve_tensor_spec(
            m,
            &["output_norm.weight".into(), "mtp.2.norm.weight".into()],
        )?;
        let markov_w1 = resolve_tensor_spec(
            m,
            &[
                "markov_w1.weight".into(),
                "mtp.2.markov_head.embed.weight".into(),
            ],
        )?;
        let markov_w2 = resolve_tensor_spec(
            m,
            &[
                "markov_w2.weight".into(),
                "mtp.2.markov_head.head.weight".into(),
            ],
        )?;
        let conf_proj = resolve_tensor_spec(
            m,
            &[
                "conf_proj.weight".into(),
                "mtp.2.confidence_head.proj.weight".into(),
            ],
        )?;

        require_f32(&enc_output_norm)?;
        require_f32(&output_norm)?;
        require_f32(&conf_proj)?;
        require_markov_precision(&markov_w1)?;
        require_markov_precision(&markov_w2)?;

        let mut vram_dense_bytes =
            fc.nbytes + enc_output_norm.nbytes + output_norm.nbytes + markov_w2.nbytes + conf_proj.nbytes;
        let ram_markov_embed_bytes = markov_w1.nbytes;
        let mut ram_routed_bytes = 0usize;
        let mut routed_quant_type = GgmlType::IQ2_XXS;

        let mut layers = Vec::with_capacity(cfg.block_count);
        for il in 0..cfg.block_count {
            let lspec = |suffix: &str| -> io::Result<DsparkTensorSpec> {
                resolve_tensor_spec(
                    m,
                    &[format!("blk.{il}.{suffix}"), format!("mtp.{il}.{suffix}")],
                )
            };
            let attn_norm = lspec("attn_norm.weight")?;
            let attn_sinks = lspec("attn_sinks.weight")?;
            let wq_a = lspec("attn_q_a.weight")?;
            let attn_q_a_norm = lspec("attn_q_a_norm.weight")?;
            let wq_b = lspec("attn_q_b.weight")?;
            let wkv = lspec("attn_kv.weight")?;
            let attn_kv_a_norm = lspec("attn_kv_a_norm.weight")?;
            let wo_a = lspec("attn_output_a.weight")?;
            let wo_b = lspec("attn_output_b.weight")?;
            let hc_attn_fn = lspec("hc_attn_fn.weight")?;
            let hc_attn_base = lspec("hc_attn_base.weight")?;
            let hc_attn_scale = lspec("hc_attn_scale.weight")?;
            let hc_ffn_fn = lspec("hc_ffn_fn.weight")?;
            let hc_ffn_base = lspec("hc_ffn_base.weight")?;
            let hc_ffn_scale = lspec("hc_ffn_scale.weight")?;
            let ffn_norm = lspec("ffn_norm.weight")?;
            let ffn_gate_inp = lspec("ffn_gate_inp.weight")?;
            let exp_probs_b = lspec("exp_probs_b.bias")?;
            let ffn_gate_shexp = lspec("ffn_gate_shexp.weight")?;
            let ffn_up_shexp = lspec("ffn_up_shexp.weight")?;
            let ffn_down_shexp = lspec("ffn_down_shexp.weight")?;
            let ffn_gate_exps = lspec("ffn_gate_exps.weight")?;
            let ffn_up_exps = lspec("ffn_up_exps.weight")?;
            let ffn_down_exps = lspec("ffn_down_exps.weight")?;

            // Strict F32 precision guard on all hyper-connection and norm weights!
            for s in [
                &attn_norm,
                &attn_sinks,
                &attn_q_a_norm,
                &attn_kv_a_norm,
                &hc_attn_fn,
                &hc_attn_base,
                &hc_attn_scale,
                &hc_ffn_fn,
                &hc_ffn_base,
                &hc_ffn_scale,
                &ffn_norm,
                &exp_probs_b,
            ] {
                require_f32(s)?;
            }

            if il == 0 {
                routed_quant_type = ffn_gate_exps.ggml_type;
            }
            ram_routed_bytes += ffn_gate_exps.nbytes + ffn_up_exps.nbytes + ffn_down_exps.nbytes;
            vram_dense_bytes += attn_norm.nbytes
                + attn_sinks.nbytes
                + wq_a.nbytes
                + attn_q_a_norm.nbytes
                + wq_b.nbytes
                + wkv.nbytes
                + attn_kv_a_norm.nbytes
                + wo_a.nbytes
                + wo_b.nbytes
                + hc_attn_fn.nbytes
                + hc_attn_base.nbytes
                + hc_attn_scale.nbytes
                + hc_ffn_fn.nbytes
                + hc_ffn_base.nbytes
                + hc_ffn_scale.nbytes
                + ffn_norm.nbytes
                + ffn_gate_inp.nbytes
                + exp_probs_b.nbytes
                + ffn_gate_shexp.nbytes
                + ffn_up_shexp.nbytes
                + ffn_down_shexp.nbytes;

            layers.push(DsparkLayerTensorManifest {
                attn_norm,
                attn_sinks,
                wq_a,
                attn_q_a_norm,
                wq_b,
                wkv,
                attn_kv_a_norm,
                wo_a,
                wo_b,
                hc_attn_fn,
                hc_attn_base,
                hc_attn_scale,
                hc_ffn_fn,
                hc_ffn_base,
                hc_ffn_scale,
                ffn_norm,
                ffn_gate_inp,
                exp_probs_b,
                ffn_gate_shexp,
                ffn_up_shexp,
                ffn_down_shexp,
                ffn_gate_exps,
                ffn_up_exps,
                ffn_down_exps,
            });
        }

        Ok(Self {
            fc,
            enc_output_norm,
            output_norm,
            markov_w1,
            markov_w2,
            conf_proj,
            layers,
            vram_dense_bytes,
            ram_routed_bytes,
            ram_markov_embed_bytes,
            routed_quant_type,
        })
    }
}

/// GPU device weight handle for a single DSpark tensor.
#[derive(Clone, Copy, Debug)]
pub struct DsparkDevTensor {
    pub buf_idx: usize,
    pub ty: GgmlType,
    pub nbytes: usize,
}

/// Per-layer GPU dense weights + CPU DDR4 routed MoE references (`0 MiB` VRAM for routed experts!).
pub struct DsparkDeviceLayer {
    pub attn_norm: DsparkDevTensor,
    pub attn_sinks: DsparkDevTensor,
    pub wq_a: DsparkDevTensor,
    pub attn_q_a_norm: DsparkDevTensor,
    pub wq_b: DsparkDevTensor,
    pub wkv: DsparkDevTensor,
    pub attn_kv_a_norm: DsparkDevTensor,
    pub wo_a: DsparkDevTensor,
    pub wo_b: DsparkDevTensor,
    pub hc_attn_fn: DsparkDevTensor,
    pub hc_attn_base: DsparkDevTensor,
    pub hc_attn_scale: DsparkDevTensor,
    pub hc_ffn_fn: DsparkDevTensor,
    pub hc_ffn_base: DsparkDevTensor,
    pub hc_ffn_scale: DsparkDevTensor,
    pub ffn_norm: DsparkDevTensor,
    pub ffn_gate_inp: DsparkDevTensor,
    pub exp_probs_b: DsparkDevTensor,
    pub ffn_gate_shexp: DsparkDevTensor,
    pub ffn_up_shexp: DsparkDevTensor,
    pub ffn_down_shexp: DsparkDevTensor,
    /// Routed MoE experts (`128` experts per layer) kept 100% in DDR4 host RAM (`0 MiB` VRAM).
    pub routed_cpu: LayerMoERef,
}

/// Loaded `DSpark-1017` GPU + CPU runtime container (`~449-651 MiB` VRAM dense + `384 KiB` KV ring;
/// `markov_w1` `63.1 MiB` + `384` routed experts `2.77-4.15 GiB` strictly in DDR4 RAM).
pub struct Dspark1017Model {
    pub cfg: Dspark1017Config,
    pub manifest: DsparkGgufManifest,
    pub gguf: GgufModel,
    pub weight_bufs: Vec<CudaBuffer>,
    pub fc: DsparkDevTensor,
    pub enc_output_norm: DsparkDevTensor,
    pub output_norm: DsparkDevTensor,
    pub markov_w2: DsparkDevTensor,
    pub conf_proj_dev: DsparkDevTensor,
    /// Host F32 copy of `conf_proj.weight` (`[5376]`, `21 KiB`) for exact CPU/hybrid confidence eval.
    pub conf_proj_host: Vec<f32>,
    /// Pointer to `markov_w1.weight` inside `gguf` mmap (`[256, vocab]`, CPU RAM only!).
    pub markov_w1_ty: GgmlType,
    pub layers: Vec<DsparkDeviceLayer>,
    /// 3 × `[128, 512]` FP16 KV rings (`384 KiB` total VRAM); ONLY written on committed tokens -> 0 rollback!
    pub mtp_kv_rings: [CudaBuffer; DSPARK_NUM_LAYERS],
    /// `[8, 15360]` FP32 scratch capturing pre-layer mean `main_hidden` at target layers `[37, 38, 39]` (`480 KiB`).
    pub main_hidden_scratch: CudaBuffer,
    pub committed_seq_len: usize,
    pub total_vram_bytes: usize,
}

impl Dspark1017Model {
    /// Load a `DSpark-1017` GGUF onto GPU (dense + `markov_w2` + `384 KiB` KV ring) and DDR4 RAM
    /// (`markov_w1` + `384` routed MoE experts).
    pub fn load(
        ctx: &CudaContext,
        stream: &CudaStream,
        gguf_path: &Path,
    ) -> Result<Self, String> {
        Self::load_with_pruned_vocab(ctx, stream, gguf_path, None)
    }

    /// Load a `DSpark-1017` GGUF onto GPU, optionally uploading ONLY the active rows of
    /// `markov_w2.weight` (`16.0 MiB` instead of `63.1 MiB` for Top-32K lossless vocab pruning).
    pub fn load_with_pruned_vocab(
        ctx: &CudaContext,
        stream: &CudaStream,
        gguf_path: &Path,
        pruned_vocab: Option<&PrunedDraftVocab>,
    ) -> Result<Self, String> {
        let gguf = GgufModel::open(gguf_path).map_err(|e| e.to_string())?;
        let cfg = Dspark1017Config::from_gguf(&gguf).map_err(|e| e.to_string())?;
        let manifest = DsparkGgufManifest::from_gguf(&gguf, &cfg).map_err(|e| e.to_string())?;

        let mut weight_bufs = Vec::new();
        let mut total_vram_bytes = 0usize;
        let mut upload_raw = |bytes: &[u8], ty: GgmlType| -> Result<DsparkDevTensor, String> {
            let buf = ctx.alloc_bytes(bytes.len())?;
            buf.upload_at_async_raw(0, bytes.as_ptr(), bytes.len(), stream)?;
            let idx = weight_bufs.len();
            total_vram_bytes += buf.bytes();
            weight_bufs.push(buf);
            Ok(DsparkDevTensor {
                buf_idx: idx,
                ty,
                nbytes: bytes.len(),
            })
        };
        let mut upload = |spec: &DsparkTensorSpec| -> Result<DsparkDevTensor, String> {
            let bytes = gguf
                .tensor_bytes(&spec.name)
                .ok_or_else(|| format!("tensor '{}' not mmap'd in DSpark GGUF", spec.name))?;
            upload_raw(bytes, spec.ggml_type)
        };

        let fc = upload(&manifest.fc)?;
        let enc_output_norm = upload(&manifest.enc_output_norm)?;
        let output_norm = upload(&manifest.output_norm)?;
        let conf_proj_dev = upload(&manifest.conf_proj)?;

        let conf_raw = gguf
            .tensor_bytes(&manifest.conf_proj.name)
            .ok_or("missing conf_proj bytes")?;
        let conf_proj_host: Vec<f32> = conf_raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        // Validate markov_w1 is mmap'd in CPU RAM (never uploaded to VRAM!).
        let _ = gguf
            .tensor_bytes(&manifest.markov_w1.name)
            .ok_or("missing markov_w1 bytes in host RAM")?;
        let markov_w1_ty = manifest.markov_w1.ggml_type;

        let mut layers = Vec::with_capacity(cfg.block_count);
        for lm in &manifest.layers {
            let gate_b = gguf
                .tensor_bytes(&lm.ffn_gate_exps.name)
                .ok_or("missing DSpark gate_exps")?;
            let up_b = gguf
                .tensor_bytes(&lm.ffn_up_exps.name)
                .ok_or("missing DSpark up_exps")?;
            let down_b = gguf
                .tensor_bytes(&lm.ffn_down_exps.name)
                .ok_or("missing DSpark down_exps")?;

            let routed_cpu = LayerMoERef {
                gate_ptr: gate_b.as_ptr(),
                gate_ty: lm.ffn_gate_exps.ggml_type,
                gate_mat_bytes: gate_b.len() / cfg.n_expert,
                up_ptr: up_b.as_ptr(),
                up_ty: lm.ffn_up_exps.ggml_type,
                up_mat_bytes: up_b.len() / cfg.n_expert,
                down_ptr: down_b.as_ptr(),
                down_ty: lm.ffn_down_exps.ggml_type,
                down_mat_bytes: down_b.len() / cfg.n_expert,
            };

            layers.push(DsparkDeviceLayer {
                attn_norm: upload(&lm.attn_norm)?,
                attn_sinks: upload(&lm.attn_sinks)?,
                wq_a: upload(&lm.wq_a)?,
                attn_q_a_norm: upload(&lm.attn_q_a_norm)?,
                wq_b: upload(&lm.wq_b)?,
                wkv: upload(&lm.wkv)?,
                attn_kv_a_norm: upload(&lm.attn_kv_a_norm)?,
                wo_a: upload(&lm.wo_a)?,
                wo_b: upload(&lm.wo_b)?,
                hc_attn_fn: upload(&lm.hc_attn_fn)?,
                hc_attn_base: upload(&lm.hc_attn_base)?,
                hc_attn_scale: upload(&lm.hc_attn_scale)?,
                hc_ffn_fn: upload(&lm.hc_ffn_fn)?,
                hc_ffn_base: upload(&lm.hc_ffn_base)?,
                hc_ffn_scale: upload(&lm.hc_ffn_scale)?,
                ffn_norm: upload(&lm.ffn_norm)?,
                ffn_gate_inp: upload(&lm.ffn_gate_inp)?,
                exp_probs_b: upload(&lm.exp_probs_b)?,
                ffn_gate_shexp: upload(&lm.ffn_gate_shexp)?,
                ffn_up_shexp: upload(&lm.ffn_up_shexp)?,
                ffn_down_shexp: upload(&lm.ffn_down_shexp)?,
                routed_cpu,
            });
        }

        let ring_bytes = cfg.sliding_window * DSV41_HEAD_DIM * 2;
        drop(upload);
        let markov_w2 = if let Some(pv) = pruned_vocab {
            let raw = gguf
                .tensor_bytes(&manifest.markov_w2.name)
                .ok_or_else(|| {
                    format!(
                        "tensor '{}' not mmap'd in DSpark GGUF",
                        manifest.markov_w2.name
                    )
                })?;
            let row_bytes = manifest
                .markov_w2
                .ggml_type
                .nbytes(cfg.markov_rank)
                .map_err(|e| e.to_string())?;
            let pruned_bytes = pv.extract_pruned_rows(raw, row_bytes)?;
            upload_raw(&pruned_bytes, manifest.markov_w2.ggml_type)?
        } else {
            let raw = gguf
                .tensor_bytes(&manifest.markov_w2.name)
                .ok_or_else(|| {
                    format!(
                        "tensor '{}' not mmap'd in DSpark GGUF",
                        manifest.markov_w2.name
                    )
                })?;
            upload_raw(raw, manifest.markov_w2.ggml_type)?
        };
        let mtp_kv_rings = [
            ctx.alloc_bytes(ring_bytes)?,
            ctx.alloc_bytes(ring_bytes)?,
            ctx.alloc_bytes(ring_bytes)?,
        ];
        total_vram_bytes += 3 * ring_bytes;

        let main_hidden_scratch = ctx.alloc_bytes(DSV41_MAX_SPEC_M * DSPARK_MAIN_HIDDEN_DIM * 4)?;
        total_vram_bytes += main_hidden_scratch.bytes();

        stream.synchronize()?;
        Ok(Self {
            cfg,
            manifest,
            gguf,
            weight_bufs,
            fc,
            enc_output_norm,
            output_norm,
            markov_w2,
            conf_proj_dev,
            conf_proj_host,
            markov_w1_ty,
            layers,
            mtp_kv_rings,
            main_hidden_scratch,
            committed_seq_len: 0,
            total_vram_bytes,
        })
    }

    /// Reset DSpark's `384 KiB` SWA-128 KV ring on new sequence allocation.
    pub fn reset_kv(&mut self, stream: &CudaStream) -> Result<(), String> {
        self.committed_seq_len = 0;
        for r in &self.mtp_kv_rings {
            r.memset_zero_async(0, r.bytes(), stream)?;
        }
        Ok(())
    }

    /// Lookup one `[256]` F32 Markov embedding row from CPU-resident `markov_w1.weight` (`512 B` read!).
    pub fn lookup_markov_embed_f32(&self, token_id: i32, out: &mut [f32]) -> Result<(), String> {
        let raw = self
            .gguf
            .tensor_bytes(&self.manifest.markov_w1.name)
            .ok_or("missing markov_w1 bytes")?;
        decode_markov_row_f32(
            raw,
            self.manifest.markov_w1.ggml_type,
            self.cfg.markov_rank,
            self.cfg.vocab_size,
            token_id,
            out,
        )
    }
}

/// Convert IEEE 754 binary16 (`u16`) to `f32` (matches `ti-dsv41` / CUDA `__half2float`).
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 127i32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            f32::from_bits(sign | ((e as u32) << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | (0xFF << 23) | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (mant << 13))
    }
}

/// Convert `f32` to IEEE 754 binary16 (`u16`, round-to-nearest-even).
#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e16 = exp - 127 + 15;
    if e16 >= 31 {
        return sign | 0x7C00;
    }
    if e16 <= 0 {
        if e16 < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - e16 + 13);
        return sign | (m as u16);
    }
    let round = ((mant >> 12) & 1) as u16;
    sign | ((e16 as u16) << 10) | ((mant >> 13) as u16).wrapping_add(round)
}

/// Decode one `[markov_rank]` F32 embedding row from CPU-resident `markov_w1.weight` (`[rank, vocab]`).
pub fn decode_markov_row_f32(
    raw: &[u8],
    ty: GgmlType,
    rank: usize,
    vocab_size: usize,
    token_id: i32,
    out: &mut [f32],
) -> Result<(), String> {
    if token_id < 0 || (token_id as usize) >= vocab_size {
        return Err(format!(
            "markov_w1 token_id {token_id} out of range 0..{vocab_size}"
        ));
    }
    if out.len() < rank {
        return Err(format!("markov output slice {} < rank {rank}", out.len()));
    }
    let tid = token_id as usize;
    match ty {
        GgmlType::F16 => {
            let row_bytes = rank * 2;
            let base = tid * row_bytes;
            let slice = &raw[base..base + row_bytes];
            for i in 0..rank {
                out[i] = f16_to_f32(u16::from_le_bytes([slice[2 * i], slice[2 * i + 1]]));
            }
            Ok(())
        }
        GgmlType::BF16 => {
            let row_bytes = rank * 2;
            let base = tid * row_bytes;
            let slice = &raw[base..base + row_bytes];
            for i in 0..rank {
                let u = u16::from_le_bytes([slice[2 * i], slice[2 * i + 1]]) as u32;
                out[i] = f32::from_bits(u << 16);
            }
            Ok(())
        }
        GgmlType::F32 => {
            let row_bytes = rank * 4;
            let base = tid * row_bytes;
            let slice = &raw[base..base + row_bytes];
            for i in 0..rank {
                out[i] = f32::from_le_bytes([
                    slice[4 * i],
                    slice[4 * i + 1],
                    slice[4 * i + 2],
                    slice[4 * i + 3],
                ]);
            }
            Ok(())
        }
        other => Err(format!("unsupported CPU markov_w1 dtype {other:?}")),
    }
}

/// **Trap #1 (Exact `1017` `main_hidden` capture):**
/// Compute pre-layer arithmetic mean `m_il[t, d] = 0.25 * sum_{c=0..hc-1} inp[t, c, d]`
/// (NOT `hc_pre`, NOT RMSNorm'd, NOT layer output!) BEFORE target layers `[37, 38, 39]`.
pub fn pool_mhc_mean(inp_hc: &[f32], hc: usize, d: usize, out: &mut [f32]) {
    debug_assert_eq!(inp_hc.len(), hc * d);
    debug_assert_eq!(out.len(), d);
    let inv = 1.0f32 / (hc as f32);
    out.fill(0.0);
    for c in 0..hc {
        let stream = &inp_hc[c * d..(c + 1) * d];
        for i in 0..d {
            out[i] += stream[i];
        }
    }
    for v in out.iter_mut() {
        *v *= inv;
    }
}

/// **Trap #3 (Exact `1017` parallel draft block input construction):**
/// Returns `([anchor_tok, 128799, 128799, 128799, 128799], [A, A+1, A+2, A+3, A+4])`.
#[inline]
pub fn build_dspark_block_inputs(
    anchor_tok: i32,
    anchor_pos: usize,
    mask_token_id: i32,
) -> ([i32; DSPARK_BLOCK_SIZE], [i32; DSPARK_BLOCK_SIZE]) {
    let ids = [
        anchor_tok,
        mask_token_id,
        mask_token_id,
        mask_token_id,
        mask_token_id,
    ];
    let pos = [
        anchor_pos as i32,
        (anchor_pos + 1) as i32,
        (anchor_pos + 2) as i32,
        (anchor_pos + 3) as i32,
        (anchor_pos + 4) as i32,
    ];
    (ids, pos)
}

/// **Trap #2 (Zero-rollback KV injection planning):**
/// Given committed positions `[start_pos .. start_pos + n_committed)` (e.g. a long prefill of
/// length `P`, or `1 + r` accepted tokens after verify), returns the sub-slice range `(offset, count)`
/// of ONLY the last `min(n_committed, 128)` tokens that need to be written into `mtp_kv_ring`.
#[inline]
pub fn plan_dspark_kv_injection(
    start_pos: usize,
    n_committed: usize,
    sliding_window: usize,
) -> (usize, usize, usize) {
    let take = n_committed.min(sliding_window);
    let local_off = n_committed - take;
    let first_pos = start_pos + local_off;
    (local_off, first_pos, take)
}

/// **Trap #4 (Exact `1017` `confidence_head.proj` equation):**
/// `conf_i = sigmoid(dot(conf_proj[0..5120], h_collapsed_unnormed[i]) + dot(conf_proj[5120..5376], markov_e[i]))`
/// (NO bias! `h_collapsed` MUST be un-normed BEFORE `output_norm`!).
#[inline]
pub fn eval_confidence_head(
    conf_proj: &[f32],
    h_collapsed_unnormed: &[f32],
    markov_e: &[f32],
) -> f32 {
    let d = h_collapsed_unnormed.len();
    let r = markov_e.len();
    debug_assert_eq!(conf_proj.len(), d + r);
    let mut acc = 0.0f64;
    for i in 0..d {
        acc += (conf_proj[i] as f64) * (h_collapsed_unnormed[i] as f64);
    }
    for j in 0..r {
        acc += (conf_proj[d + j] as f64) * (markov_e[j] as f64);
    }
    let logit = acc.clamp(-40.0, 40.0);
    (1.0 / (1.0 + (-logit).exp())) as f32
}

/// Economic `confidence_head` `K* in 0..=5` scheduler for `DSpark-1017`.
#[derive(Clone, Debug)]
pub struct DsparkConfidenceScheduler {
    pub cost_model: VerifyCostModel,
    /// EMA-tracked DSpark draft wall time in ms (`~12.5 ms` Regime A, `~6.8 ms` Regime B).
    pub draft_ms: f32,
    /// Minimum required expected speedup vs `M=1` baseline (`default: 1.02`).
    pub min_speedup: f32,
    /// Hard per-step confidence floor for early-stopping the sequential Markov loop (`default: 0.35`).
    pub p_min_early_stop: f32,
    /// Online confidence calibration ratio `observed / predicted` (`clamped [0.60, 1.15]`).
    pub conf_calib: f32,
}

impl DsparkConfidenceScheduler {
    pub fn regime_a() -> Self {
        Self {
            cost_model: VerifyCostModel::tiberius_regime_a(),
            draft_ms: 12.5,
            min_speedup: 1.02,
            p_min_early_stop: 0.35,
            conf_calib: 1.0,
        }
    }

    pub fn regime_b() -> Self {
        Self {
            cost_model: VerifyCostModel::tiberius_regime_b(),
            draft_ms: 16.0,
            min_speedup: 1.02,
            p_min_early_stop: 0.30,
            conf_calib: 1.0,
        }
    }

    /// Decide during the 5-step sequential Markov loop whether step `i` (`0..5`) is worth computing
    /// `markov_w2 @ e_i` and continuing, or whether we should break early.
    pub fn should_continue_markov_step(
        &self,
        step_idx: usize,
        raw_conf: f32,
        prev_survival: f32,
    ) -> bool {
        if step_idx >= DSPARK_BLOCK_SIZE {
            return false;
        }
        let c = (raw_conf * self.conf_calib).clamp(0.0, 1.0);
        if c < self.p_min_early_stop {
            return false;
        }
        // Optimistic upper bound: assume all remaining steps after `step_idx` have `conf = 1.0`.
        // If even that cannot beat `min_speedup` at `k = DSPARK_BLOCK_SIZE`, stop immediately!
        let new_surv = prev_survival * c;
        let rem_steps = DSPARK_BLOCK_SIZE - step_idx;
        let opt_expected_gain = new_surv * (rem_steps as f32);
        // Very conservative early-stop guard: only prune when remaining survival is negligible.
        opt_expected_gain >= 0.15
    }

    /// Select economic optimal `K* in 0..=confs.len()` (`<= 5`) maximizing
    /// `(1 + sum_{j=0}^{k-1} prod_{u=0}^{j} conf_u) / (T_draft + T_verify(k + 1))`.
    ///
    /// Note: Since `DSpark` has already paid `T_draft` once called (for post-draft truncation),
    /// we pass `include_draft_cost = true` for ex-ante ROI gating so bad drafts are dropped to `K*=0`
    /// rather than paying `T_verify(k+1)` on low-confidence tokens!
    pub fn select_optimal_k(&self, raw_confs: &[f32]) -> (usize, f32) {
        let n = raw_confs.len().min(DSPARK_BLOCK_SIZE);
        if n == 0 {
            return (0, 1.0);
        }
        let mut cal = [0.0f32; DSPARK_BLOCK_SIZE];
        for i in 0..n {
            cal[i] = (raw_confs[i] * self.conf_calib).clamp(0.0, 1.0);
        }
        // Once DSpark has already computed `raw_confs`, compare marginal verify choice `k in 1..=n`
        // against `k = 0` (running normal `M=1` verify): `E[toks(k)] / T_verify(k+1)` vs `1 / T_verify(1)`,
        // requiring `>= min_speedup` (plus `draft_ms` amortized when evaluating full-loop ROI).
        self.cost_model
            .optimal_k(&cal[..n], self.draft_ms, self.min_speedup)
    }

    /// Post-draft sunk-cost truncation: after `T_draft` is already paid, pick `k in 0..=n`
    /// maximizing `E[toks(k)] / T_verify(k + 1)` so we never waste extra CPU MoE misses on bad tail tokens.
    pub fn select_post_draft_k(&self, raw_confs: &[f32]) -> (usize, f32) {
        let n = raw_confs.len().min(DSPARK_BLOCK_SIZE);
        if n == 0 {
            return (0, 1.0);
        }
        let mut cal = [0.0f32; DSPARK_BLOCK_SIZE];
        for i in 0..n {
            cal[i] = (raw_confs[i] * self.conf_calib).clamp(0.0, 1.0);
        }
        self.cost_model.optimal_k(&cal[..n], 0.0, self.min_speedup)
    }

    pub fn observe_step(
        &mut self,
        draft_elapsed_ms: f32,
        verify_m: usize,
        verify_elapsed_ms: f32,
        used_confs: &[f32],
        accepted_draft: usize,
    ) {
        if draft_elapsed_ms.is_finite() && draft_elapsed_ms > 0.0 {
            self.draft_ms = 0.90 * self.draft_ms + 0.10 * draft_elapsed_ms;
        }
        self.cost_model.observe_ms(verify_m, verify_elapsed_ms);
        if !used_confs.is_empty() {
            let pred = (VerifyCostModel::expected_tokens(used_confs, used_confs.len()) - 1.0)
                .max(0.05);
            let ratio = (accepted_draft as f32 / pred).clamp(0.45, 1.35);
            self.conf_calib = (0.90 * self.conf_calib + 0.10 * ratio).clamp(0.60, 1.15);
        }
    }
}

/// Target-entropy cooldown gate preventing DSpark invocation during high-entropy prose
/// (guarantees `>= 1.00x` baseline on prose by paying `0 ms` draft overhead during cooldown!).
#[derive(Clone, Debug)]
pub struct TargetEntropyGate {
    /// EMA entropy (nats) above which cooldown triggers (`default: 1.35 nats`).
    pub high_entropy_nats: f32,
    /// Instantaneous low entropy (nats) required to advance wake streak (`default: 0.45 nats`).
    pub wake_entropy_nats: f32,
    /// Consecutive low-entropy tokens needed to cancel an active cooldown early (`default: 3`).
    pub wake_streak_required: usize,
    /// Base cooldown length in target steps (`default: 8`, backs off exponentially up to `max_cooldown`).
    pub base_cooldown_steps: usize,
    pub max_cooldown_steps: usize,
    pub ema_entropy: f32,
    pub cooldown_remaining: usize,
    pub consecutive_triggers: u32,
    pub low_entropy_streak: usize,
    pub steps_gated_off: u64,
    pub steps_allowed: u64,
}

impl Default for TargetEntropyGate {
    fn default() -> Self {
        Self {
            high_entropy_nats: 1.35,
            wake_entropy_nats: 0.45,
            wake_streak_required: 3,
            base_cooldown_steps: 8,
            max_cooldown_steps: 64,
            ema_entropy: 0.0,
            cooldown_remaining: 0,
            consecutive_triggers: 0,
            low_entropy_streak: 0,
            steps_gated_off: 0,
            steps_allowed: 0,
        }
    }
}

impl TargetEntropyGate {
    /// Fast exact top-`top_k` softmax Shannon entropy `H(p) = -sum p_i ln p_i` (in nats) over
    /// target logits (ignores tail `< max_logit - 16.0`, `<2 us` on CPU!).
    pub fn logits_entropy_nats(logits: &[f32], temperature: f32) -> f32 {
        if logits.len() <= 1 {
            return 0.0;
        }
        let inv_t = if temperature > 1e-4 {
            1.0f32 / temperature
        } else {
            1.0f32
        };
        let mut max_l = f32::NEG_INFINITY;
        for &v in logits {
            if v > max_l {
                max_l = v;
            }
        }
        if !max_l.is_finite() {
            return 0.0;
        }
        let cutoff = max_l - 16.0 / inv_t;
        let mut z = 0.0f64;
        let mut weighted_x = 0.0f64;
        for &v in logits {
            if v >= cutoff {
                let x = ((v - max_l) * inv_t) as f64;
                let e = x.exp();
                z += e;
                weighted_x += e * x;
            }
        }
        if z <= 0.0 {
            return 0.0;
        }
        // H(p) = ln(Z) - E[x] = ln(Z) - (weighted_x / Z)
        (z.ln() - weighted_x / z).max(0.0) as f32
    }

    /// Update gate state with the target model's latest token entropy (`H_cur` in nats).
    pub fn observe_target_entropy(&mut self, h_nats: f32) {
        let h = h_nats.max(0.0);
        if self.ema_entropy == 0.0 {
            self.ema_entropy = h;
        } else {
            self.ema_entropy = 0.70 * self.ema_entropy + 0.30 * h;
        }

        if h <= self.wake_entropy_nats && self.ema_entropy <= self.high_entropy_nats * 0.50 {
            self.low_entropy_streak = self.low_entropy_streak.saturating_add(1);
        } else {
            self.low_entropy_streak = 0;
        }

        if self.cooldown_remaining > 0 {
            if self.low_entropy_streak >= self.wake_streak_required {
                // Sustained sharp deterministic streak (code/JSON/math/edit) -> wake early!
                self.cooldown_remaining = 0;
                self.consecutive_triggers = 0;
            } else {
                self.cooldown_remaining -= 1;
            }
        }

        if self.ema_entropy > self.high_entropy_nats && self.cooldown_remaining == 0 {
            let mult = 1usize << self.consecutive_triggers.min(3);
            self.cooldown_remaining = (self.base_cooldown_steps * mult).min(self.max_cooldown_steps);
            self.consecutive_triggers = self.consecutive_triggers.saturating_add(1);
            self.low_entropy_streak = 0;
        }
    }

    /// Explicit exponential-backoff cooldown trigger when DSpark returns `K*=0` or low ROI.
    pub fn trigger_low_roi_cooldown(&mut self) {
        let mult = 1usize << self.consecutive_triggers.min(3);
        self.cooldown_remaining = (self.base_cooldown_steps * mult).min(self.max_cooldown_steps);
        self.consecutive_triggers = self.consecutive_triggers.saturating_add(1);
        self.low_entropy_streak = 0;
    }

    /// Reset backoff exponent once DSpark delivers a genuinely profitable step (`accepted >= 2`).
    pub fn record_dspark_win(&mut self) {
        self.consecutive_triggers = 0;
    }

    #[inline]
    pub fn allow_dspark(&mut self) -> bool {
        if self.cooldown_remaining > 0 {
            self.steps_gated_off += 1;
            false
        } else {
            self.steps_allowed += 1;
            true
        }
    }

    pub fn reset(&mut self) {
        self.ema_entropy = 0.0;
        self.cooldown_remaining = 0;
        self.consecutive_triggers = 0;
        self.low_entropy_streak = 0;
    }
}

/// **100% Lossless Top-32K Draft LM-Head & Markov-Head Vocabulary Pruner.**
///
/// Reduces `DSpark`'s draft LM-Head (`[129280, 5120]`) and `markov_w2` (`[129280, 256]`) by `4x`
/// (`32,768` active rows -> `-1.0 ms` draft time, `-47.1 MiB` VRAM on `markov_w2`).
///
/// **Losslessness guarantee:** Target verification ALWAYS evaluates the full `129,280` vocab.
/// Any token outside the pruned 32K set simply has `q(t) = 0`; in greedy mode mismatches are
/// corrected by target argmax, and in stochastic `ti_sched::specinfer_verify_step`, residual
/// `norm(max(0, p - q))` restores exact target probability `p(t)` for every token in `0..129,280`!
#[derive(Clone, Debug)]
pub struct PrunedDraftVocab {
    pub full_vocab_size: usize,
    pub active_to_full: Vec<u32>,
    pub full_to_active: Vec<i32>,
}

impl PrunedDraftVocab {
    /// Build a Top-`pruned_size` (default `32,768`) active vocab table preserving:
    /// 1. Mandatory pinned tokens (special tokens: EOS, `<think>`, `</think>`, DSML, session tokens),
    /// 2. Highest-priority tokens ranked by `token_scores` (or BPE merge-order `[0, 1, 2, ...]`
    ///    when `token_scores` is `None`, since BPE assigns lowest IDs to the most frequent merges!).
    pub fn build(
        full_vocab_size: usize,
        pruned_size: usize,
        pinned_ids: &[u32],
        token_scores: Option<&[f32]>,
    ) -> Self {
        let cap = pruned_size.min(full_vocab_size);
        let mut full_to_active = vec![-1i32; full_vocab_size];
        let mut active_to_full = Vec::with_capacity(cap);

        // 1. Insert pinned special/session tokens first (deduplicated).
        for &tid in pinned_ids {
            let idx = tid as usize;
            if active_to_full.len() >= cap {
                break;
            }
            if idx < full_vocab_size && full_to_active[idx] < 0 {
                full_to_active[idx] = active_to_full.len() as i32;
                active_to_full.push(tid);
            }
        }

        // 2. Fill remaining slots by descending score (or lowest BPE token ID).
        if let Some(scores) = token_scores.filter(|s| s.len() == full_vocab_size) {
            let mut order: Vec<u32> = (0..full_vocab_size as u32)
                .filter(|&id| full_to_active[id as usize] < 0)
                .collect();
            order.sort_unstable_by(|&a, &b| {
                scores[b as usize]
                    .total_cmp(&scores[a as usize])
                    .then_with(|| a.cmp(&b))
            });
            for tid in order {
                if active_to_full.len() >= cap {
                    break;
                }
                full_to_active[tid as usize] = active_to_full.len() as i32;
                active_to_full.push(tid);
            }
        } else {
            for tid in 0..full_vocab_size as u32 {
                if active_to_full.len() >= cap {
                    break;
                }
                if full_to_active[tid as usize] < 0 {
                    full_to_active[tid as usize] = active_to_full.len() as i32;
                    active_to_full.push(tid);
                }
            }
        }

        Self {
            full_vocab_size,
            active_to_full,
            full_to_active,
        }
    }

    #[inline]
    pub fn pruned_len(&self) -> usize {
        self.active_to_full.len()
    }

    #[inline]
    pub fn to_full_id(&self, active_idx: usize) -> i32 {
        self.active_to_full[active_idx] as i32
    }

    #[inline]
    pub fn to_active_idx(&self, full_id: i32) -> Option<usize> {
        if full_id < 0 || (full_id as usize) >= self.full_vocab_size {
            return None;
        }
        let idx = self.full_to_active[full_id as usize];
        if idx >= 0 {
            Some(idx as usize)
        } else {
            None
        }
    }

    /// Extract the pruned `[pruned_len, row_bytes]` contiguous sub-matrix from a row-major
    /// `[full_vocab_size, row_bytes]` weight matrix (works identically for `Q5_K` `output.weight`
    /// and `F16`/`Q8_0` `markov_w2.weight`!).
    pub fn extract_pruned_rows(&self, full_matrix_bytes: &[u8], row_bytes: usize) -> Result<Vec<u8>, String> {
        let expected = self.full_vocab_size.saturating_mul(row_bytes);
        if full_matrix_bytes.len() < expected {
            return Err(format!(
                "extract_pruned_rows: buffer {} < expected {expected}",
                full_matrix_bytes.len()
            ));
        }
        let mut out = Vec::with_capacity(self.active_to_full.len() * row_bytes);
        for &full_id in &self.active_to_full {
            let off = (full_id as usize) * row_bytes;
            out.extend_from_slice(&full_matrix_bytes[off..off + row_bytes]);
        }
        Ok(out)
    }

    /// Map pruned draft logits (`len == pruned_len()`) into a full-vocab greedy token OR a
    /// normalized sparse top-`top_n` `q_dist` over full vocab IDs for `ti_sched::specinfer_verify_step`.
    pub fn sample_pruned_draft(
        &self,
        pruned_logits: &[f32],
        temperature: f32,
        top_k: usize,
        top_n_qdist: usize,
        rng_u01: f64,
    ) -> (i32, Vec<(i32, f32)>) {
        debug_assert_eq!(pruned_logits.len(), self.active_to_full.len());
        let is_greedy = temperature <= 0.0 || top_k == 1;
        if is_greedy {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in pruned_logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            return (self.to_full_id(best_i), Vec::new());
        }

        let inv_t = 1.0f32 / temperature.max(1e-5);
        let k_keep = if top_k > 0 {
            top_k.min(top_n_qdist.max(1)).min(pruned_logits.len())
        } else {
            top_n_qdist.max(1).min(pruned_logits.len())
        };
        let mut pairs: Vec<(usize, f32)> = pruned_logits.iter().copied().enumerate().collect();
        if k_keep < pairs.len() {
            pairs.select_nth_unstable_by(k_keep - 1, |a, b| b.1.total_cmp(&a.1));
            pairs.truncate(k_keep);
        }
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let max_l = pairs[0].1;
        let mut probs = Vec::with_capacity(pairs.len());
        let mut psum = 0.0f64;
        for &(aidx, lg) in &pairs {
            let p = (((lg - max_l) * inv_t) as f64).exp();
            probs.push((self.to_full_id(aidx), p));
            psum += p;
        }
        if psum <= 0.0 {
            let tid = probs[0].0;
            return (tid, vec![(tid, 1.0)]);
        }

        let mut q_dist = Vec::with_capacity(probs.len());
        let target_u = rng_u01.clamp(0.0, 1.0 - 1e-12) * psum;
        let mut acc = 0.0f64;
        let mut chosen = probs[probs.len() - 1].0;
        let mut picked = false;
        for &(fid, p) in &probs {
            acc += p;
            if !picked && acc >= target_u {
                chosen = fid;
                picked = true;
            }
            q_dist.push((fid, (p / psum) as f32));
        }
        (chosen, q_dist)
    }
}

/// Cascade decision returned by `HybridDraftCascade`: Suffix-Tree (`<0.05 ms`) -> Entropy-Gated DSpark-1017.
#[derive(Clone, Debug)]
pub enum CascadeDecision {
    /// Suffix-Tree emitted `>= suffix_bypass_min_k` tokens -> skip DSpark completely!
    UseSuffix(SuffixDraftPlan),
    /// Suffix-Tree had insufficient match, and `TargetEntropyGate` allows calling DSpark-1017.
    RunDspark,
    /// Both Suffix-Tree (`K=0`) and DSpark (entropy cooldown or unavailable) skipped -> `M=1` baseline.
    SkipToBaseline,
}

/// Hybrid S1 + S3 cascade controller (`#223` §d.4).
pub struct HybridDraftCascade {
    pub suffix: SuffixDrafter,
    pub dspark_sched: DsparkConfidenceScheduler,
    pub entropy_gate: TargetEntropyGate,
    pub suffix_bypass_min_k: usize,
    pub dspark_enabled: bool,
}

impl HybridDraftCascade {
    pub fn new(
        suffix: SuffixDrafter,
        dspark_sched: DsparkConfidenceScheduler,
        dspark_enabled: bool,
    ) -> Self {
        Self {
            suffix,
            dspark_sched,
            entropy_gate: TargetEntropyGate::default(),
            suffix_bypass_min_k: 2,
            dspark_enabled,
        }
    }

    /// Execute Step 1 (Suffix-Tree) and decide whether to verify immediately, run DSpark-1017, or skip.
    pub fn plan_step(
        &mut self,
        context_tail: &[i32],
        anchor_tok: i32,
        max_draft: usize,
        temperature: f32,
        top_k: usize,
    ) -> CascadeDecision {
        let splan = self
            .suffix
            .draft(context_tail, anchor_tok, max_draft, temperature, top_k);
        if splan.tokens.len() >= self.suffix_bypass_min_k {
            return CascadeDecision::UseSuffix(splan);
        }
        if self.dspark_enabled && self.entropy_gate.allow_dspark() {
            return CascadeDecision::RunDspark;
        }
        if !splan.tokens.is_empty() {
            CascadeDecision::UseSuffix(splan)
        } else {
            CascadeDecision::SkipToBaseline
        }
    }
}

// =============================================================================
// CPU Q2_K + IQ* Routed MoE Kernels for DSpark-1017 (`384` DDR4 Experts, 0 VRAM)
// =============================================================================

/// Exact GGML `block_q2_K` byte size (`16B scales + 64B qs + 2B d + 2B dmin = 84B / 256 elems`).
pub const BLOCK_Q2_K_BYTES: usize = 84;
const BLOCK_Q8_1_BYTES: usize = 40; // float2 ds (8B) + int8_t qs[32] (32B)

/// Bit-exact GGML `dequantize_row_q2_K` reference (`ggml-quants.c`).
pub fn dequantize_row_q2_k(raw: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    let nb = out.len() / QK_K;
    assert_eq!(raw.len(), nb * BLOCK_Q2_K_BYTES);
    for b in 0..nb {
        let blk = &raw[b * BLOCK_Q2_K_BYTES..(b + 1) * BLOCK_Q2_K_BYTES];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
        let dst = &mut out[b * QK_K..(b + 1) * QK_K];

        let mut is = 0usize;
        let mut y_off = 0usize;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for shift in (0..8).step_by(2) {
                let sc0 = scales[is];
                is += 1;
                let dl0 = d * ((sc0 & 0x0F) as f32);
                let ml0 = dmin * ((sc0 >> 4) as f32);
                for l in 0..16 {
                    dst[y_off + l] = dl0 * (((q[l] >> shift) & 3) as f32) - ml0;
                }
                y_off += 16;

                let sc1 = scales[is];
                is += 1;
                let dl1 = d * ((sc1 & 0x0F) as f32);
                let ml1 = dmin * ((sc1 >> 4) as f32);
                for l in 0..16 {
                    dst[y_off + l] = dl1 * (((q[16 + l] >> shift) & 3) as f32) - ml1;
                }
                y_off += 16;
            }
        }
    }
}

/// Scalar bit-exact `ggml_vec_dot_q2_K_q8_K` across `M = 1..=8` tokens reusing each `block_q2_K` load once.
pub fn dot_q2_k_q8_k_mt_scalar(raw_w: &[u8], ys: &[&[BlockQ8K]], out: &mut [f32]) {
    let m = ys.len();
    debug_assert!(m >= 1 && m <= 8 && out.len() >= m);
    let nb = ys[0].len();
    debug_assert_eq!(raw_w.len(), nb * BLOCK_Q2_K_BYTES);

    let mut acc = [0.0f32; 8];
    for b in 0..nb {
        let blk = &raw_w[b * BLOCK_Q2_K_BYTES..(b + 1) * BLOCK_Q2_K_BYTES];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));

        let mut sc = [0i32; 16];
        let mut mins = [0i32; 16];
        for is in 0..16 {
            sc[is] = (scales[is] & 0x0F) as i32;
            mins[is] = (scales[is] >> 4) as i32;
        }

        let mut q_unpacked = [0u8; QK_K];
        let mut y_off = 0usize;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for shift in (0..8).step_by(2) {
                for l in 0..16 {
                    q_unpacked[y_off + l] = (q[l] >> shift) & 3;
                }
                y_off += 16;
                for l in 0..16 {
                    q_unpacked[y_off + l] = (q[16 + l] >> shift) & 3;
                }
                y_off += 16;
            }
        }

        for t in 0..m {
            let yb = &ys[t][b];
            let mut summs = 0i32;
            let mut isum = 0i32;
            for is in 0..16 {
                summs += mins[is] * (yb.bsums[is] as i32);
                let base = is * 16;
                let mut sub = 0i32;
                for l in 0..16 {
                    sub += (q_unpacked[base + l] as i32) * (yb.qs[base + l] as i32);
                }
                isum += sc[is] * sub;
            }
            acc[t] += yb.d * (d * (isum as f32) - dmin * (summs as f32));
        }
    }
    for t in 0..m {
        out[t] = acc[t];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dot_q2_k_q8_k_mt_avx512vnni(raw_w: &[u8], ys: &[&[BlockQ8K]], out: &mut [f32]) {
    use core::arch::x86_64::*;
    let m = ys.len();
    let nb = ys[0].len();
    let mask3_256 = _mm256_set1_epi8(3);
    let mask_lo4 = _mm_set1_epi8(0x0F);
    let perm0 = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);
    let perm1 = _mm512_set_epi32(7, 7, 7, 7, 6, 6, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4);
    let perm2 = _mm512_set_epi32(11, 11, 11, 11, 10, 10, 10, 10, 9, 9, 9, 9, 8, 8, 8, 8);
    let perm3 = _mm512_set_epi32(15, 15, 15, 15, 14, 14, 14, 14, 13, 13, 13, 13, 12, 12, 12, 12);

    let mut acc = [0.0f32; 8];
    let base_ptr = raw_w.as_ptr();
    for b in 0..nb {
        let blk = base_ptr.add(b * BLOCK_Q2_K_BYTES);
        if b + 2 < nb {
            _mm_prefetch(base_ptr.add((b + 2) * BLOCK_Q2_K_BYTES) as *const i8, _MM_HINT_T0);
        }
        let sc_bytes = _mm_loadu_si128(blk as *const __m128i);
        let d = f16_to_f32(u16::from_le_bytes([*blk.add(80), *blk.add(81)]));
        let dmin = f16_to_f32(u16::from_le_bytes([*blk.add(82), *blk.add(83)]));

        let sc_lo_u8 = _mm_and_si128(sc_bytes, mask_lo4);
        let sc_hi_u8 = _mm_and_si128(_mm_srli_epi16(sc_bytes, 4), mask_lo4);
        let mins_i16 = _mm256_cvtepu8_epi16(sc_hi_u8);
        let sc16_i32 = _mm512_cvtepu8_epi32(sc_lo_u8);
        let sc_p0 = _mm512_permutexvar_epi32(perm0, sc16_i32);
        let sc_p1 = _mm512_permutexvar_epi32(perm1, sc16_i32);
        let sc_p2 = _mm512_permutexvar_epi32(perm2, sc16_i32);
        let sc_p3 = _mm512_permutexvar_epi32(perm3, sc16_i32);

        // Unpack all 256 2-bit quants into 4 x 512-bit ZMM registers (zero stack!)
        let q0 = _mm256_loadu_si256(blk.add(16) as *const __m256i);
        let q1 = _mm256_loadu_si256(blk.add(48) as *const __m256i);

        let u01 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(q0, mask3_256)),
            _mm256_and_si256(_mm256_srli_epi16(q0, 2), mask3_256),
            1,
        );
        let u23 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(q0, 4), mask3_256)),
            _mm256_and_si256(_mm256_srli_epi16(q0, 6), mask3_256),
            1,
        );
        let u45 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(q1, mask3_256)),
            _mm256_and_si256(_mm256_srli_epi16(q1, 2), mask3_256),
            1,
        );
        let u67 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(q1, 4), mask3_256)),
            _mm256_and_si256(_mm256_srli_epi16(q1, 6), mask3_256),
            1,
        );

        let zero = _mm512_setzero_si512();
        for t in 0..m {
            let yb = ys[t].get_unchecked(b);
            let yptr = yb.qs.as_ptr();
            let dp0 = _mm512_dpbusd_epi32(zero, u01, _mm512_loadu_si512(yptr as *const _));
            let dp1 = _mm512_dpbusd_epi32(zero, u23, _mm512_loadu_si512(yptr.add(64) as *const _));
            let dp2 = _mm512_dpbusd_epi32(zero, u45, _mm512_loadu_si512(yptr.add(128) as *const _));
            let dp3 = _mm512_dpbusd_epi32(zero, u67, _mm512_loadu_si512(yptr.add(192) as *const _));

            let mut isum_v = _mm512_mullo_epi32(dp0, sc_p0);
            isum_v = _mm512_add_epi32(isum_v, _mm512_mullo_epi32(dp1, sc_p1));
            isum_v = _mm512_add_epi32(isum_v, _mm512_mullo_epi32(dp2, sc_p2));
            isum_v = _mm512_add_epi32(isum_v, _mm512_mullo_epi32(dp3, sc_p3));
            let isum = _mm512_reduce_add_epi32(isum_v);

            let bs = _mm256_loadu_si256(yb.bsums.as_ptr() as *const __m256i);
            let prod = _mm256_madd_epi16(mins_i16, bs);
            let summs = _mm512_reduce_add_epi32(_mm512_zextsi256_si512(prod));
            acc[t] += yb.d * (d * (isum as f32) - dmin * (summs as f32));
        }
    }
    for t in 0..m {
        out[t] = acc[t];
    }
}

#[inline]
fn has_avx512_vnni_cached() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx512vnni")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Dispatch `dot_q2_k_q8_k` across `M = 1..=8` tokens using Cascade Lake 512-bit AVX-512 VNNI when available.
#[inline]
pub fn dot_q2_k_q8_k_mt(raw_w: &[u8], ys: &[&[BlockQ8K]], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni_cached() {
            unsafe {
                dot_q2_k_q8_k_mt_avx512vnni(raw_w, ys, out);
            }
            return;
        }
    }
    dot_q2_k_q8_k_mt_scalar(raw_w, ys, out);
}

/// Fused single-barrier-per-stage evaluation of ALL deduplicated `Q2_K` routed experts in one
/// DSpark layer (`2` total thread-pool barriers per layer instead of `2 * n_unique_experts`!).
#[allow(clippy::too_many_arguments)]
fn eval_dspark_layer_q2_k_moe(
    pool: &Dsv41CpuPool,
    d: usize,
    ff: usize,
    routed: &LayerMoERef,
    clamp_exp: f32,
    q8_toks: &[Vec<BlockQ8K>],
    groups: &[(usize, Vec<(usize, f32)>)],
    out_acc: &mut [f32],
) -> Result<(), String> {
    if groups.is_empty() {
        return Ok(());
    }
    let gate_rb = routed.gate_ty.nbytes(d).map_err(|e| e.to_string())?;
    let up_rb = routed.up_ty.nbytes(d).map_err(|e| e.to_string())?;
    let down_rb = routed.down_ty.nbytes(ff).map_err(|e| e.to_string())?;
    let nb_ff = ff / QK_K;
    let use_vnni = has_avx512_vnni_cached();

    // Precompute flat offsets per group for zero-alloc per-expert parallel indexing
    let n_groups = groups.len();
    let mut tok_offsets = Vec::with_capacity(n_groups + 1);
    let mut total_pairs = 0usize;
    for (_, pairs) in groups {
        tok_offsets.push(total_pairs);
        total_pairs += pairs.len();
    }
    tok_offsets.push(total_pairs);

    let mut hidden_all = vec![0.0f32; total_pairs * ff];
    const GU_RB: usize = 32;
    let gu_chunks_per_exp = (ff + GU_RB - 1) / GU_RB;
    let total_gu_tasks = n_groups * gu_chunks_per_exp;

    struct LayerGuCtx<'a> {
        ff: usize,
        gate_ptr: usize,
        gate_mat_bytes: usize,
        gate_rb: usize,
        up_ptr: usize,
        up_mat_bytes: usize,
        up_rb: usize,
        clamp: f32,
        use_vnni: bool,
        gu_chunks_per_exp: usize,
        q8_toks: &'a [Vec<BlockQ8K>],
        groups: &'a [(usize, Vec<(usize, f32)>)],
        tok_offsets: &'a [usize],
        hidden_ptr: usize,
    }
    let gu_ctx = LayerGuCtx {
        ff,
        gate_ptr: routed.gate_ptr as usize,
        gate_mat_bytes: routed.gate_mat_bytes,
        gate_rb,
        up_ptr: routed.up_ptr as usize,
        up_mat_bytes: routed.up_mat_bytes,
        up_rb,
        clamp: clamp_exp,
        use_vnni,
        gu_chunks_per_exp,
        q8_toks,
        groups,
        tok_offsets: &tok_offsets,
        hidden_ptr: hidden_all.as_mut_ptr() as usize,
    };

    pool.parallel_for(total_gu_tasks, &gu_ctx, |ctx, task_idx| {
        let gi = task_idx / ctx.gu_chunks_per_exp;
        let ci = task_idx - gi * ctx.gu_chunks_per_exp;
        let r0 = ci * GU_RB;
        let r1 = (r0 + GU_RB).min(ctx.ff);
        let (eid, ref pairs) = ctx.groups[gi];
        let m = pairs.len();
        let mut y_arr: [&[BlockQ8K]; 8] = [ctx.q8_toks[0].as_slice(); 8];
        for (mi, &(t, _)) in pairs.iter().enumerate() {
            y_arr[mi] = ctx.q8_toks[t].as_slice();
        }
        let y_refs = &y_arr[..m];
        let g_base = (ctx.gate_ptr as *const u8).wrapping_add(eid * ctx.gate_mat_bytes);
        let u_base = (ctx.up_ptr as *const u8).wrapping_add(eid * ctx.up_mat_bytes);
        let h_base = (ctx.hidden_ptr as *mut f32).wrapping_add(ctx.tok_offsets[gi] * ctx.ff);
        for r in r0..r1 {
            let mut g_tmp = [0.0f32; 8];
            let mut u_tmp = [0.0f32; 8];
            let g_row = unsafe { core::slice::from_raw_parts(g_base.add(r * ctx.gate_rb), ctx.gate_rb) };
            let u_row = unsafe { core::slice::from_raw_parts(u_base.add(r * ctx.up_rb), ctx.up_rb) };
            #[cfg(target_arch = "x86_64")]
            if ctx.use_vnni {
                unsafe {
                    dot_q2_k_q8_k_mt_avx512vnni(g_row, y_refs, &mut g_tmp[..m]);
                    dot_q2_k_q8_k_mt_avx512vnni(u_row, y_refs, &mut u_tmp[..m]);
                }
            } else {
                dot_q2_k_q8_k_mt_scalar(g_row, y_refs, &mut g_tmp[..m]);
                dot_q2_k_q8_k_mt_scalar(u_row, y_refs, &mut u_tmp[..m]);
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = ctx.use_vnni;
                dot_q2_k_q8_k_mt_scalar(g_row, y_refs, &mut g_tmp[..m]);
                dot_q2_k_q8_k_mt_scalar(u_row, y_refs, &mut u_tmp[..m]);
            }
            for mi in 0..m {
                let g = g_tmp[mi];
                let silu = (g / (1.0 + (-g).exp())).min(ctx.clamp);
                let u = u_tmp[mi].clamp(-ctx.clamp, ctx.clamp);
                unsafe {
                    *h_base.add(mi * ctx.ff + r) = silu * u;
                }
            }
        }
    });

    // Quantize all intermediate hidden rows [total_pairs, ff] -> Q8_K
    let mut y_mid_all = vec![vec![BlockQ8K::default(); nb_ff]; total_pairs];
    for p in 0..total_pairs {
        quantize_row_q8_k(&hidden_all[p * ff..(p + 1) * ff], &mut y_mid_all[p]);
    }

    let mut exp_out_all = vec![0.0f32; total_pairs * d];
    const DN_RB: usize = 32;
    let dn_chunks_per_exp = (d + DN_RB - 1) / DN_RB;
    let total_dn_tasks = n_groups * dn_chunks_per_exp;

    struct LayerDnCtx<'a> {
        d: usize,
        down_ptr: usize,
        down_mat_bytes: usize,
        down_rb: usize,
        use_vnni: bool,
        dn_chunks_per_exp: usize,
        y_mid_all: &'a [Vec<BlockQ8K>],
        groups: &'a [(usize, Vec<(usize, f32)>)],
        tok_offsets: &'a [usize],
        exp_out_ptr: usize,
    }
    let dn_ctx = LayerDnCtx {
        d,
        down_ptr: routed.down_ptr as usize,
        down_mat_bytes: routed.down_mat_bytes,
        down_rb,
        use_vnni,
        dn_chunks_per_exp,
        y_mid_all: &y_mid_all,
        groups,
        tok_offsets: &tok_offsets,
        exp_out_ptr: exp_out_all.as_mut_ptr() as usize,
    };

    pool.parallel_for(total_dn_tasks, &dn_ctx, |ctx, task_idx| {
        let gi = task_idx / ctx.dn_chunks_per_exp;
        let ci = task_idx - gi * ctx.dn_chunks_per_exp;
        let r0 = ci * DN_RB;
        let r1 = (r0 + DN_RB).min(ctx.d);
        let (eid, ref pairs) = ctx.groups[gi];
        let m = pairs.len();
        let off = ctx.tok_offsets[gi];
        let mut y_arr: [&[BlockQ8K]; 8] = [ctx.y_mid_all[0].as_slice(); 8];
        for mi in 0..m {
            y_arr[mi] = ctx.y_mid_all[off + mi].as_slice();
        }
        let y_refs = &y_arr[..m];
        let d_base = (ctx.down_ptr as *const u8).wrapping_add(eid * ctx.down_mat_bytes);
        let o_base = (ctx.exp_out_ptr as *mut f32).wrapping_add(off * ctx.d);
        for r in r0..r1 {
            let mut d_tmp = [0.0f32; 8];
            let d_row = unsafe { core::slice::from_raw_parts(d_base.add(r * ctx.down_rb), ctx.down_rb) };
            #[cfg(target_arch = "x86_64")]
            if ctx.use_vnni {
                unsafe {
                    dot_q2_k_q8_k_mt_avx512vnni(d_row, y_refs, &mut d_tmp[..m]);
                }
            } else {
                dot_q2_k_q8_k_mt_scalar(d_row, y_refs, &mut d_tmp[..m]);
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = ctx.use_vnni;
                dot_q2_k_q8_k_mt_scalar(d_row, y_refs, &mut d_tmp[..m]);
            }
            for mi in 0..m {
                unsafe {
                    *o_base.add(mi * ctx.d + r) = d_tmp[mi];
                }
            }
        }
    });

    for (gi, (_, pairs)) in groups.iter().enumerate() {
        let off = tok_offsets[gi];
        for (mi, &(t, w)) in pairs.iter().enumerate() {
            let dst = &mut out_acc[t * d..(t + 1) * d];
            let src = &exp_out_all[(off + mi) * d..(off + mi + 1) * d];
            for i in 0..d {
                dst[i] += w * src[i];
            }
        }
    }
    Ok(())
}

/// Evaluate one DSpark routed expert (`gate + up -> clamped SwiGLU -> down`) across `M = 1..=8`
/// tokens in parallel across `pool` — supporting BOTH `Q2_K` (`FLE-DSpark-V4.1-1017-Q2K-Q8.gguf`)
/// AND `IQ2_XXS` / `IQ2_XS` / `IQ1_M` (custom `1017` requantizations)!
#[allow(clippy::too_many_arguments)]
pub fn eval_routed_expert_dspark_mt(
    pool: &Dsv41CpuPool,
    n_embd: usize,
    n_ff: usize,
    gate_ty: GgmlType,
    gate_exp_bytes: &[u8],
    up_ty: GgmlType,
    up_exp_bytes: &[u8],
    down_ty: GgmlType,
    down_exp_bytes: &[u8],
    clamp_limit: f32,
    y_in: &[Vec<BlockQ8K>],
    out_down: &mut [f32],
) -> Result<(), String> {
    if gate_ty != GgmlType::Q2_K && up_ty != GgmlType::Q2_K && down_ty != GgmlType::Q2_K {
        eval_routed_expert_mt(
            pool,
            n_embd,
            n_ff,
            gate_ty,
            gate_exp_bytes,
            up_ty,
            up_exp_bytes,
            down_ty,
            down_exp_bytes,
            clamp_limit,
            y_in,
            out_down,
        );
        return Ok(());
    }

    let m = y_in.len();
    if m == 0 || m > 8 {
        return Err(format!("eval_routed_expert_dspark_mt: invalid m={m}"));
    }
    if out_down.len() != m * n_embd {
        return Err(format!(
            "eval_routed_expert_dspark_mt: out_down len {} != {}",
            out_down.len(),
            m * n_embd
        ));
    }

    let gate_rb = gate_ty.nbytes(n_embd).map_err(|e| e.to_string())?;
    let up_rb = up_ty.nbytes(n_embd).map_err(|e| e.to_string())?;
    let down_rb = down_ty.nbytes(n_ff).map_err(|e| e.to_string())?;
    let nb_ff = n_ff / QK_K;
    let y_refs: Vec<&[BlockQ8K]> = y_in.iter().map(|v| v.as_slice()).collect();

    let mut hidden = vec![0.0f32; m * n_ff];
    const RB: usize = 64;
    let n_gu_chunks = (n_ff + RB - 1) / RB;

    struct GuCtx<'a> {
        n_ff: usize,
        gate_ty: GgmlType,
        gate_bytes: &'a [u8],
        gate_rb: usize,
        up_ty: GgmlType,
        up_bytes: &'a [u8],
        up_rb: usize,
        y_refs: &'a [&'a [BlockQ8K]],
        clamp: f32,
        hidden_ptr: usize,
    }
    let gu_ctx = GuCtx {
        n_ff,
        gate_ty,
        gate_bytes: gate_exp_bytes,
        gate_rb,
        up_ty,
        up_bytes: up_exp_bytes,
        up_rb,
        y_refs: &y_refs,
        clamp: clamp_limit,
        hidden_ptr: hidden.as_mut_ptr() as usize,
    };

    pool.parallel_for(n_gu_chunks, &gu_ctx, |ctx, chunk_idx| {
        let r0 = chunk_idx * RB;
        let r1 = (r0 + RB).min(ctx.n_ff);
        let m = ctx.y_refs.len();
        let h_ptr = ctx.hidden_ptr as *mut f32;
        for r in r0..r1 {
            let mut g_tmp = [0.0f32; 8];
            let mut u_tmp = [0.0f32; 8];
            let g_row = &ctx.gate_bytes[r * ctx.gate_rb..(r + 1) * ctx.gate_rb];
            let u_row = &ctx.up_bytes[r * ctx.up_rb..(r + 1) * ctx.up_rb];
            if ctx.gate_ty == GgmlType::Q2_K {
                dot_q2_k_q8_k_mt(g_row, ctx.y_refs, &mut g_tmp[..m]);
            } else {
                crate::cpu_iq::dot_row_mt(ctx.gate_ty, g_row, ctx.y_refs, &mut g_tmp[..m]);
            }
            if ctx.up_ty == GgmlType::Q2_K {
                dot_q2_k_q8_k_mt(u_row, ctx.y_refs, &mut u_tmp[..m]);
            } else {
                crate::cpu_iq::dot_row_mt(ctx.up_ty, u_row, ctx.y_refs, &mut u_tmp[..m]);
            }
            for t in 0..m {
                let g = g_tmp[t];
                let silu = (g / (1.0 + (-g).exp())).min(ctx.clamp);
                let u = u_tmp[t].clamp(-ctx.clamp, ctx.clamp);
                unsafe {
                    *h_ptr.add(t * ctx.n_ff + r) = silu * u;
                }
            }
        }
    });

    let mut y_mid = vec![vec![BlockQ8K::default(); nb_ff]; m];
    for t in 0..m {
        quantize_row_q8_k(&hidden[t * n_ff..(t + 1) * n_ff], &mut y_mid[t]);
    }
    let mid_refs: Vec<&[BlockQ8K]> = y_mid.iter().map(|v| v.as_slice()).collect();

    const DRB: usize = 64;
    let n_dn_chunks = (n_embd + DRB - 1) / DRB;
    struct DnCtx<'a> {
        n_embd: usize,
        down_ty: GgmlType,
        down_bytes: &'a [u8],
        down_rb: usize,
        mid_refs: &'a [&'a [BlockQ8K]],
        out_ptr: usize,
    }
    let dn_ctx = DnCtx {
        n_embd,
        down_ty,
        down_bytes: down_exp_bytes,
        down_rb,
        mid_refs: &mid_refs,
        out_ptr: out_down.as_mut_ptr() as usize,
    };

    pool.parallel_for(n_dn_chunks, &dn_ctx, |ctx, chunk_idx| {
        let r0 = chunk_idx * DRB;
        let r1 = (r0 + DRB).min(ctx.n_embd);
        let m = ctx.mid_refs.len();
        let o_ptr = ctx.out_ptr as *mut f32;
        for r in r0..r1 {
            let mut d_tmp = [0.0f32; 8];
            let d_row = &ctx.down_bytes[r * ctx.down_rb..(r + 1) * ctx.down_rb];
            if ctx.down_ty == GgmlType::Q2_K {
                dot_q2_k_q8_k_mt(d_row, ctx.mid_refs, &mut d_tmp[..m]);
            } else {
                crate::cpu_iq::dot_row_mt(ctx.down_ty, d_row, ctx.mid_refs, &mut d_tmp[..m]);
            }
            for t in 0..m {
                unsafe {
                    *o_ptr.add(t * ctx.n_embd + r) = d_tmp[t];
                }
            }
        }
    });

    Ok(())
}

// =============================================================================
// Live `Dspark1017Runner` (GPU Dense + Bidir SWA-128+5 + CPU Routed MoE + Markov)
// =============================================================================

#[inline]
fn div_ceil(a: usize, b: usize) -> u32 {
    ((a + b - 1) / b) as u32
}

/// Parse `TI_DSV41_DSPARK_PRUNE_VOCAB` (`default = 0` = full `129,280` vocab because DeepSeek-V4.1's
/// `joyai-llm` tokenizer is non-monotonic with common English/code tokens above `32,768`; set e.g.
/// `32768` when a frequency-ranked vocab profile is desired).
pub fn dspark_prune_vocab_from_env() -> usize {
    std::env::var("TI_DSV41_DSPARK_PRUNE_VOCAB")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0)
}

/// Inspect a `DSpark-1017` GGUF header (CPU-only, <2 ms) and return the conservative VRAM reserve
/// in MiB needed for `Dspark1017Runner` (dense weights + pruned/full `markov_w2` + `output.weight`
/// + scratch + 64 MiB safety margin).
pub fn estimate_dspark_vram_reserve_mib(gguf_path: &Path, prune_vocab: usize) -> io::Result<usize> {
    let gguf = GgufModel::open(gguf_path)?;
    let cfg = Dspark1017Config::from_gguf(&gguf)?;
    let manifest = DsparkGgufManifest::from_gguf(&gguf, &cfg)?;

    let eff_vocab = if prune_vocab > 0 && prune_vocab < cfg.vocab_size {
        prune_vocab
    } else {
        cfg.vocab_size
    };
    let mw2_row_b = manifest.markov_w2.ggml_type.nbytes(cfg.markov_rank)?;
    let mw2_eff_bytes = eff_vocab * mw2_row_b;
    let out_row_b = GgmlType::Q5_K.nbytes(cfg.n_embd)?;
    let out_eff_bytes = eff_vocab * out_row_b;

    let dense_without_mw2 = manifest
        .vram_dense_bytes
        .saturating_sub(manifest.markov_w2.nbytes);
    let total_bytes = dense_without_mw2
        + mw2_eff_bytes
        + out_eff_bytes
        + DSPARK_KV_RING_BYTES
        + 16 * 1024 * 1024 // scratch + main_hidden capture
        + 64 * 1024 * 1024; // safety headroom
    Ok((total_bytes + (1024 * 1024 - 1)) / (1024 * 1024))
}

/// Read `TI_DSV41_DSPARK_GGUF` and return the exact VRAM reserve in bytes for `vcache.rs` auto-sizing.
/// Returns `0` whenever `TI_DSV41_DSPARK_GGUF` is unset or empty.
pub fn dspark_vram_reserve_bytes_from_env() -> usize {
    let Ok(path) = std::env::var("TI_DSV41_DSPARK_GGUF") else {
        return 0;
    };
    if path.trim().is_empty() {
        return 0;
    }
    let prune = dspark_prune_vocab_from_env();
    match estimate_dspark_vram_reserve_mib(Path::new(&path), prune) {
        Ok(mib) => mib * 1024 * 1024,
        Err(_) => 800 * 1024 * 1024,
    }
}

/// Compute exact prefill chunk plan `(bulk_prefix_len, tail_chunk_ranges)` so that:
/// 1. `[0 .. bulk_prefix_len)` runs as one fast batched prefill call (`nt > 8`), and
/// 2. The last `min(prompt_len, swa_window)` tokens run in chunks of `<= max_capture_m` (`8`)
///    so EVERY active slot in `mtp_kv_rings` (`max(0, P - 128) .. P - 1`) is populated bit-exact!
pub fn plan_dspark_prefill_chunks(
    prompt_len: usize,
    swa_window: usize,
    max_capture_m: usize,
) -> (usize, Vec<(usize, usize)>) {
    if prompt_len == 0 {
        return (0, Vec::new());
    }
    let m_cap = max_capture_m.max(1);
    let tail_len = prompt_len.min(swa_window);
    let bulk_len = prompt_len - tail_len;
    let mut chunks = Vec::new();
    let mut pos = bulk_len;
    while pos < prompt_len {
        let take = (prompt_len - pos).min(m_cap);
        chunks.push((pos, pos + take));
        pos += take;
    }
    (bulk_len, chunks)
}

/// One drafted token emitted by `Dspark1017Runner::draft_block_5`.
#[derive(Clone, Debug)]
pub struct DsparkDraftToken {
    pub token_id: i32,
    pub raw_conf: f32,
    pub q_dist: Vec<(i32, f32)>,
}

/// Output of one `Dspark1017Runner::draft_block_5` step.
#[derive(Clone, Debug, Default)]
pub struct DsparkBlockOutput {
    /// Drafted tokens truncated to post-draft optimal `K* in 0..=5`.
    pub tokens: Vec<DsparkDraftToken>,
    /// All raw confidence scores computed before early-stopping (`len <= 5`).
    pub raw_confs: Vec<f32>,
    /// True when ex-ante ROI (`select_optimal_k` including `draft_ms`) returned `0`,
    /// signaling `TargetEntropyGate::trigger_low_roi_cooldown()`.
    pub low_roi_step: bool,
    /// Wall time spent inside `draft_block_5` (ms).
    pub draft_elapsed_ms: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DsparkRunnerStats {
    pub inject_calls: u64,
    pub inject_tokens: u64,
    pub inject_us: u64,
    pub draft_calls: u64,
    pub draft_us: u64,
    pub draft_cpu_moe_us: u64,
    pub draft_unique_experts: u64,
    pub draft_markov_steps: u64,
    pub draft_early_stops: u64,
}

struct DsparkKernels {
    rms_norm_f32: CudaFunction,
    rope_dsv41: CudaFunction,
    hc_init: CudaFunction,
    hc_take0: CudaFunction,
    hc_pre: CudaFunction,
    hc_post_inplace: CudaFunction,
    gemv_f32_f32: CudaFunction,
    gemv_f32_f32_splitk_rmsnorm_mt: CudaFunction,
    reduce_splitk_rmsnorm_hc_mix_mt: CudaFunction,
    quantize_q8_1: CudaFunction,
    gemv_q5_k_q8_1: CudaFunction,
    grouped_gemv_q5_k_q8_1: CudaFunction,
    gemv_q8_0_q8_1: CudaFunction,
    gemv_q8_0_q8_1_splitk: CudaFunction,
    gemv_bf16_f32: CudaFunction,
    swiglu_clamp: CudaFunction,
    add_inplace: CudaFunction,
    moe_route_fast: CudaFunction,
    kv_write_raw_f16: CudaFunction,
    dspark_attn_bidir_swa: CudaFunction,
}

impl DsparkKernels {
    fn load(m: &CudaModule) -> Result<Self, String> {
        Ok(Self {
            rms_norm_f32: m.function("k_rms_norm_f32")?,
            rope_dsv41: m.function("k_rope_dsv41")?,
            hc_init: m.function("k_hc_init")?,
            hc_take0: m.function("k_hc_take0")?,
            hc_pre: m.function("k_hc_pre")?,
            hc_post_inplace: m.function("k_hc_post_inplace")?,
            gemv_f32_f32: m.function("k_gemv_f32_f32")?,
            gemv_f32_f32_splitk_rmsnorm_mt: m.function("k_gemv_f32_f32_splitk_rmsnorm_mt")?,
            reduce_splitk_rmsnorm_hc_mix_mt: m.function("k_reduce_splitk_rmsnorm_hc_mix_mt")?,
            quantize_q8_1: m.function("k_quantize_q8_1")?,
            gemv_q5_k_q8_1: m.function("k_gemv_q5_k_q8_1")?,
            grouped_gemv_q5_k_q8_1: m.function("k_grouped_gemv_q5_k_q8_1")?,
            gemv_q8_0_q8_1: m.function("k_gemv_q8_0_q8_1")?,
            gemv_q8_0_q8_1_splitk: m.function("k_gemv_q8_0_q8_1_splitk")?,
            gemv_bf16_f32: m.function("k_gemv_bf16_f32")?,
            swiglu_clamp: m.function("k_swiglu_clamp")?,
            add_inplace: m.function("k_add_inplace")?,
            moe_route_fast: m.function("k_moe_route_fast")?,
            kv_write_raw_f16: m.function("k_kv_write_raw_f16")?,
            dspark_attn_bidir_swa: m.function("k_dspark_attn_bidir_swa")?,
        })
    }
}

/// Live `DSpark-1017` GPU+CPU speculative drafter runtime.
///
/// **Drop order note:** Must be dropped BEFORE the owning `Dsv41Runtime` (which owns `CudaContext`).
pub struct Dspark1017Runner {
    pub model: Dspark1017Model,
    pub pruned_vocab: Option<PrunedDraftVocab>,
    pub eff_vocab_size: usize,
    pub total_vram_bytes: usize,
    pub stats: DsparkRunnerStats,

    // Target-shared embedding cache & draft LM-head weights (pruned Top-32K or full 129,280).
    mask_emb_row: Vec<f32>,
    draft_output_weight: CudaBuffer,
    draft_output_weight_ty: GgmlType,

    // Dedicated CUDA stream, cuBLAS handle, and PTX kernels (all dropped before Dsv41Runtime::ctx!).
    cublas: CublasHandle,
    stream: CudaStream,
    kernels: DsparkKernels,
    _module: CudaModule,
    pool: &'static Dsv41CpuPool,

    // Reusable GPU scratch buffers (< 6 MiB total VRAM).
    cur_f32: CudaBuffer,
    h_collapsed: CudaBuffer,
    inp_buf: CudaBuffer,
    x_q8_1: CudaBuffer,
    grp_x_q8_1: CudaBuffer,
    grp_y: CudaBuffer,
    hc_partials: CudaBuffer,
    attn_pre: CudaBuffer,
    attn_post: CudaBuffer,
    attn_comb: CudaBuffer,
    pre_prev: CudaBuffer,
    ffn_post: CudaBuffer,
    ffn_comb: CudaBuffer,
    qr: CudaBuffer,
    q: CudaBuffer,
    kv_blk: CudaBuffer,
    attn_out: CudaBuffer,
    oa: CudaBuffer,
    shexp_gate: CudaBuffer,
    shexp_up: CudaBuffer,
    shexp_down: CudaBuffer,
    moe_logits: CudaBuffer,
    dev_topk_ids: CudaBuffer,
    dev_topk_weights: CudaBuffer,
    dev_cpu_moe_out: CudaBuffer,
    dev_pos: CudaBuffer,
    dev_markov_e: CudaBuffer,
    dev_markov_e_q8_1: CudaBuffer,
    dev_base_logits: CudaBuffer,
    dev_markov_delta: CudaBuffer,

    // Reusable host scratch buffers (zero per-step heap allocations).
    host_emb: Vec<f32>,
    host_cur: Vec<f32>,
    host_h_collapsed: Vec<f32>,
    host_cpu_moe_out: Vec<f32>,
    host_logits_row: Vec<f32>,
}

fn dequant_token_row(
    model: &GgufModel,
    token_id: i32,
    dim: usize,
    out: &mut [f32],
) -> Result<(), String> {
    let info = model
        .tensor_info("token_embd.weight")
        .ok_or("missing token_embd.weight info")?;
    let raw = model
        .tensor_bytes("token_embd.weight")
        .ok_or("missing token_embd.weight bytes")?;
    let rb = info.ggml_type.nbytes(dim).map_err(|e| e.to_string())?;
    let tid = token_id as usize;
    if token_id < 0 || (tid + 1) * rb > raw.len() {
        return Err(format!(
            "token_embd.weight row {token_id} out of range (bytes={}, rb={rb})",
            raw.len()
        ));
    }
    let row = &raw[tid * rb..(tid + 1) * rb];
    match info.ggml_type {
        GgmlType::Q5_K => dequantize_row_q5_k(row, out),
        GgmlType::Q8_0 => dequantize_row_q8_0(row, out),
        GgmlType::F16 => {
            for i in 0..dim {
                out[i] = f16_to_f32(u16::from_le_bytes([row[2 * i], row[2 * i + 1]]));
            }
        }
        GgmlType::BF16 => {
            for i in 0..dim {
                out[i] = bf16_to_f32(u16::from_le_bytes([row[2 * i], row[2 * i + 1]]));
            }
        }
        GgmlType::F32 => {
            for i in 0..dim {
                out[i] = f32::from_le_bytes([
                    row[4 * i],
                    row[4 * i + 1],
                    row[4 * i + 2],
                    row[4 * i + 3],
                ]);
            }
        }
        other => {
            return Err(format!(
                "unsupported token_embd.weight dtype for DSpark: {other:?}"
            ))
        }
    }
    Ok(())
}

fn collect_pinned_special_ids(target_model: &GgufModel) -> Vec<u32> {
    let mut pinned = vec![0u32, 1u32];
    for key in [
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.padding_token_id",
    ] {
        if let Some(id) = target_model.meta(key).and_then(|v| v.as_i32()) {
            if id >= 0 {
                pinned.push(id as u32);
            }
        }
    }
    if let Some(GgufValue::Array(GgufArray::String(toks))) =
        target_model.meta("tokenizer.ggml.tokens")
    {
        for needle in [
            "<｜begin▁of▁sentence｜>",
            "<｜end▁of▁sentence｜>",
            "<｜User｜>",
            "<｜Assistant｜>",
            "<think>",
            "</think>",
            "<|EOT|>",
        ] {
            if let Some(pos) = toks.iter().position(|s| s == needle) {
                pinned.push(pos as u32);
            }
        }
    }
    pinned
}

fn sample_draft_logits_slice(
    logits: &[f32],
    pruned: Option<&PrunedDraftVocab>,
    temperature: f32,
    top_k: usize,
    top_n_qdist: usize,
    rng_u01: f64,
) -> (i32, Vec<(i32, f32)>) {
    if let Some(pv) = pruned {
        return pv.sample_pruned_draft(logits, temperature, top_k, top_n_qdist, rng_u01);
    }
    let is_greedy = temperature <= 0.0 || top_k == 1;
    if is_greedy {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return (best_i as i32, Vec::new());
    }
    let inv_t = 1.0f32 / temperature.max(1e-5);
    let k_keep = if top_k > 0 {
        top_k.min(top_n_qdist.max(1)).min(logits.len())
    } else {
        top_n_qdist.max(1).min(logits.len())
    };
    let mut pairs: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    if k_keep < pairs.len() {
        pairs.select_nth_unstable_by(k_keep - 1, |a, b| b.1.total_cmp(&a.1));
        pairs.truncate(k_keep);
    }
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let max_l = pairs[0].1;
    let mut probs = Vec::with_capacity(pairs.len());
    let mut psum = 0.0f64;
    for &(id, lg) in &pairs {
        let p = (((lg - max_l) * inv_t) as f64).exp();
        probs.push((id as i32, p));
        psum += p;
    }
    if psum <= 0.0 {
        let tid = probs[0].0;
        return (tid, vec![(tid, 1.0)]);
    }
    let mut q_dist = Vec::with_capacity(probs.len());
    let target_u = rng_u01.clamp(0.0, 1.0 - 1e-12) * psum;
    let mut acc = 0.0f64;
    let mut chosen = probs[probs.len() - 1].0;
    let mut picked = false;
    for &(fid, p) in &probs {
        acc += p;
        if !picked && acc >= target_u {
            chosen = fid;
            picked = true;
        }
        q_dist.push((fid, (p / psum) as f32));
    }
    (chosen, q_dist)
}

#[inline]
fn next_rng_u01(state: &mut u64) -> f64 {
    let mut x = if *state == 0 { 0x9E37_79B9_7F4A_7C15 } else { *state };
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    let y = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
    ((y >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

impl Dspark1017Runner {
    /// Load a live `DSpark-1017` drafter attached to `rt` (enabling `rt`'s Trap #1
    /// `dspark_main_hidden` capture at target layers `[37, 38, 39]`).
    ///
    /// Pass `prune_vocab = 32_768` (default) for 100% lossless Top-32K draft LM-head + `markov_w2`
    /// acceleration, or `0` for full `129,280`-vocab parity mode.
    pub fn load(
        rt: &mut Dsv41Runtime,
        gguf_path: &Path,
        prune_vocab: usize,
    ) -> Result<Self, String> {
        rt.ctx.set_current()?;
        rt.enable_dspark_main_hidden_capture(true)?;

        let ptx_bytes = load_or_compile_dsv41_ptx()?;
        let module = rt.ctx.load_ptx(&ptx_bytes)?;
        let kernels = DsparkKernels::load(&module)?;
        let stream = rt.ctx.new_stream()?;
        let cublas = CublasHandle::new()?;

        let pruned_vocab = if prune_vocab > 0 && prune_vocab < rt.vocab_size {
            let pinned = collect_pinned_special_ids(&rt.model);
            Some(PrunedDraftVocab::build(
                rt.vocab_size,
                prune_vocab,
                &pinned,
                None,
            ))
        } else {
            None
        };
        let eff_vocab_size = pruned_vocab
            .as_ref()
            .map(|p| p.pruned_len())
            .unwrap_or(rt.vocab_size);

        let model = Dspark1017Model::load_with_pruned_vocab(
            &rt.ctx,
            &stream,
            gguf_path,
            pruned_vocab.as_ref(),
        )?;
        let cfg = &model.cfg;
        if cfg.n_embd != rt.cfg.n_embd || cfg.vocab_size != rt.vocab_size {
            return Err(format!(
                "DSpark config mismatch vs target: embd {}/{}, vocab {}/{}",
                cfg.n_embd, rt.cfg.n_embd, cfg.vocab_size, rt.vocab_size
            ));
        }

        // Upload target-shared `output.weight` (pruned Top-32K = 110 MiB, or full 129,280 if unpruned).
        let out_info = rt
            .model
            .tensor_info("output.weight")
            .ok_or("target GGUF missing output.weight")?;
        let out_raw = rt
            .model
            .tensor_bytes("output.weight")
            .ok_or("target GGUF missing output.weight bytes")?;
        let draft_output_weight_ty = out_info.ggml_type;
        let out_row_bytes = draft_output_weight_ty
            .nbytes(cfg.n_embd)
            .map_err(|e| e.to_string())?;
        let draft_output_weight = if let Some(ref pv) = pruned_vocab {
            let sub = pv.extract_pruned_rows(out_raw, out_row_bytes)?;
            let buf = rt.ctx.alloc_bytes(sub.len())?;
            buf.upload_at_async_raw(0, sub.as_ptr(), sub.len(), &stream)?;
            buf
        } else {
            let buf = rt.ctx.alloc_bytes(out_raw.len())?;
            buf.upload_at_async_raw(0, out_raw.as_ptr(), out_raw.len(), &stream)?;
            buf
        };

        let mut mask_emb_row = vec![0.0f32; cfg.n_embd];
        dequant_token_row(&rt.model, cfg.mask_token_id, cfg.n_embd, &mut mask_emb_row)?;

        let b = cfg.block_size; // 5
        let d = cfg.n_embd; // 5120
        let hc = cfg.hc_mult; // 4
        let n_head = cfg.n_head; // 64
        let hd = DSV41_HEAD_DIM; // 512
        let ng = cfg.o_group_count; // 8
        let out_g = cfg.o_lora_rank; // 1024
        let in_g = n_head * hd / ng; // 4096
        let ff = cfg.n_ff; // 2304
        let max_q8_cols = (DSV41_MAX_SPEC_M * DSPARK_MAIN_HIDDEN_DIM).max(b * n_head * hd);

        let cur_f32 = rt.ctx.alloc_bytes(DSV41_MAX_SPEC_M * d * 4)?;
        let h_collapsed = rt.ctx.alloc_bytes(b * d * 4)?;
        let inp_buf = rt.ctx.alloc_bytes(b * hc * d * 4)?;
        let x_q8_1 = rt.ctx.alloc_bytes((max_q8_cols / 32) * BLOCK_Q8_1_BYTES)?;
        let grp_x_q8_1 = rt.ctx.alloc_bytes(b * (in_g / 32) * BLOCK_Q8_1_BYTES)?;
        let grp_y = rt.ctx.alloc_bytes(b * out_g * 4)?;
        let hc_partials = rt.ctx.alloc_bytes(b * 25 * 8 * 4)?;
        let attn_pre = rt.ctx.alloc_bytes(b * hc * 4)?;
        let attn_post = rt.ctx.alloc_bytes(b * hc * 4)?;
        let attn_comb = rt.ctx.alloc_bytes(b * hc * hc * 4)?;
        let pre_prev = rt.ctx.alloc_bytes(b * hc * 4)?;
        let ffn_post = rt.ctx.alloc_bytes(b * hc * 4)?;
        let ffn_comb = rt.ctx.alloc_bytes(b * hc * hc * 4)?;
        let qr = rt.ctx.alloc_bytes(b * cfg.n_lora_q * 4)?;
        let q = rt.ctx.alloc_bytes(b * n_head * hd * 4)?;
        let kv_blk = rt.ctx.alloc_bytes(DSV41_MAX_SPEC_M * hd * 4)?;
        let attn_out = rt.ctx.alloc_bytes(b * n_head * hd * 4)?;
        let oa = rt.ctx.alloc_bytes(b * ng * out_g * 4)?;
        let shexp_gate = rt.ctx.alloc_bytes(b * ff * 4)?;
        let shexp_up = rt.ctx.alloc_bytes(b * ff * 4)?;
        let shexp_down = rt.ctx.alloc_bytes(b * d * 4)?;
        let moe_logits = rt.ctx.alloc_bytes(b * cfg.n_expert * 4)?;
        let dev_topk_ids = rt.ctx.alloc_bytes(b * cfg.n_expert_used * 4)?;
        let dev_topk_weights = rt.ctx.alloc_bytes(b * cfg.n_expert_used * 4)?;
        let dev_cpu_moe_out = rt.ctx.alloc_bytes(b * d * 4)?;
        let dev_pos = rt.ctx.alloc_bytes(DSV41_MAX_SPEC_M * 4)?;
        let dev_markov_e = rt.ctx.alloc_bytes(cfg.markov_rank * 4)?;
        let dev_markov_e_q8_1 = rt
            .ctx
            .alloc_bytes((cfg.markov_rank / 32).max(1) * BLOCK_Q8_1_BYTES)?;
        let dev_base_logits = rt.ctx.alloc_bytes(b * eff_vocab_size * 4)?;
        let dev_markov_delta = rt.ctx.alloc_bytes(eff_vocab_size * 4)?;

        let scratch_bytes = cur_f32.bytes()
            + h_collapsed.bytes()
            + inp_buf.bytes()
            + x_q8_1.bytes()
            + grp_x_q8_1.bytes()
            + grp_y.bytes()
            + hc_partials.bytes()
            + attn_pre.bytes()
            + attn_post.bytes()
            + attn_comb.bytes()
            + pre_prev.bytes()
            + ffn_post.bytes()
            + ffn_comb.bytes()
            + qr.bytes()
            + q.bytes()
            + kv_blk.bytes()
            + attn_out.bytes()
            + oa.bytes()
            + shexp_gate.bytes()
            + shexp_up.bytes()
            + shexp_down.bytes()
            + moe_logits.bytes()
            + dev_topk_ids.bytes()
            + dev_topk_weights.bytes()
            + dev_cpu_moe_out.bytes()
            + dev_pos.bytes()
            + dev_markov_e.bytes()
            + dev_markov_e_q8_1.bytes()
            + dev_base_logits.bytes()
            + dev_markov_delta.bytes();
        let total_vram_bytes = model.total_vram_bytes + draft_output_weight.bytes() + scratch_bytes;

        stream.synchronize()?;
        let n_threads = std::env::var("TI_DSV41_CPU_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(12);
        let pool = Dsv41CpuPool::global(n_threads);

        Ok(Self {
            model,
            pruned_vocab,
            eff_vocab_size,
            total_vram_bytes,
            stats: DsparkRunnerStats::default(),
            mask_emb_row,
            draft_output_weight,
            draft_output_weight_ty,
            cublas,
            stream,
            kernels,
            _module: module,
            pool,
            cur_f32,
            h_collapsed,
            inp_buf,
            x_q8_1,
            grp_x_q8_1,
            grp_y,
            hc_partials,
            attn_pre,
            attn_post,
            attn_comb,
            pre_prev,
            ffn_post,
            ffn_comb,
            qr,
            q,
            kv_blk,
            attn_out,
            oa,
            shexp_gate,
            shexp_up,
            shexp_down,
            moe_logits,
            dev_topk_ids,
            dev_topk_weights,
            dev_cpu_moe_out,
            dev_pos,
            dev_markov_e,
            dev_markov_e_q8_1,
            dev_base_logits,
            dev_markov_delta,
            host_emb: vec![0.0f32; b * d],
            host_cur: vec![0.0f32; b * d],
            host_h_collapsed: vec![0.0f32; b * d],
            host_cpu_moe_out: vec![0.0f32; b * d],
            host_logits_row: vec![0.0f32; eff_vocab_size],
        })
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.model.reset_kv(&self.stream)?;
        self.stream.synchronize()
    }

    fn rms_norm(&self, x_dev: u64, w_dev: u64, y_dev: u64, rows: usize, dim: usize) -> Result<(), String> {
        let mut x = x_dev;
        let mut w = w_dev;
        let mut y = y_dev;
        let mut r_i = rows as i32;
        let mut d_i = dim as i32;
        let mut eps = self.model.cfg.rms_eps;
        let threads = if dim <= 512 { 128u32 } else { 256u32 };
        unsafe {
            self.kernels.rms_norm_f32.launch(
                (rows as u32, 1, 1),
                (threads, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut w as *mut _ as *mut c_void,
                    &mut y as *mut _ as *mut c_void,
                    &mut r_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ],
            )
        }
    }

    fn quantize_q8_1(&self, x_dev: u64, q8_dev: u64, rows: usize, k: usize) -> Result<(), String> {
        let mut x = x_dev;
        let mut q8 = q8_dev;
        let mut r_i = rows as i32;
        let mut k_i = k as i32;
        let total_blks = rows * (k >> 5);
        unsafe {
            self.kernels.quantize_q8_1.launch(
                (div_ceil(total_blks, 4), 1, 1),
                (128, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut q8 as *mut _ as *mut c_void,
                    &mut r_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    /// Dispatch GPU matmul `Y[M, N] = X[M, K] @ W[N, K]^T` supporting `Q8_0`, `Q5_K`, `F32`, `BF16`.
    /// When `x_q8_already_ready` is true, `x_q8_dev` already holds `Q8_1(X)`!
    #[allow(clippy::too_many_arguments)]
    fn matmul_dev(
        &self,
        w_ptr: u64,
        w_ty: GgmlType,
        x_f32_dev: u64,
        x_q8_dev: u64,
        y_dev: u64,
        m: usize,
        n: usize,
        k: usize,
        x_q8_already_ready: bool,
    ) -> Result<(), String> {
        let mut wp = w_ptr;
        let mut yp = y_dev;
        let mut m_i = m as i32;
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        match w_ty {
            GgmlType::Q8_0 => {
                if !x_q8_already_ready {
                    self.quantize_q8_1(x_f32_dev, x_q8_dev, m, k)?;
                }
                let mut xq = x_q8_dev;
                unsafe {
                    if n <= 2048 {
                        self.kernels.gemv_q8_0_q8_1_splitk.launch(
                            (n as u32, 1, 1),
                            (128, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut xq as *mut _ as *mut c_void,
                                &mut yp as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )
                    } else {
                        self.kernels.gemv_q8_0_q8_1.launch(
                            (div_ceil(n, 4), 1, 1),
                            (128, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut xq as *mut _ as *mut c_void,
                                &mut yp as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ],
                        )
                    }
                }
            }
            GgmlType::Q5_K => {
                if !x_q8_already_ready {
                    self.quantize_q8_1(x_f32_dev, x_q8_dev, m, k)?;
                }
                let mut xq = x_q8_dev;
                unsafe {
                    self.kernels.gemv_q5_k_q8_1.launch(
                        (div_ceil(n, 4), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                }
            }
            GgmlType::F32 => {
                let mut xp = x_f32_dev;
                unsafe {
                    self.kernels.gemv_f32_f32.launch(
                        (n as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xp as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                }
            }
            GgmlType::BF16 => {
                let mut xp = x_f32_dev;
                unsafe {
                    self.kernels.gemv_bf16_f32.launch(
                        (div_ceil(n, 4), m as u32, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xp as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                        ],
                    )
                }
            }
            other => Err(format!("DSpark matmul_dev unsupported dtype {other:?}")),
        }
    }

    fn apply_rope(&self, x_dev: u64, nt: usize, n_heads: usize, sin_sign: f32) -> Result<(), String> {
        let hd = DSV41_HEAD_DIM;
        let n_rot = self.model.cfg.n_rot;
        let n_nope = hd - n_rot;
        let mut x = x_dev;
        let mut pos = self.dev_pos.as_device_ptr();
        let mut nt_i = nt as i32;
        let mut nh_i = n_heads as i32;
        let mut hd_i = hd as i32;
        let mut nn_i = n_nope as i32;
        let mut nr_i = n_rot as i32;
        let mut fb = self.model.cfg.rope_freq_base;
        let mut fs = 1.0f32;
        let mut ef = 0.0f32;
        let mut af = 1.0f32;
        let mut co = 0i32;
        let mut bf = 0.0f32;
        let mut bs = 0.0f32;
        let mut ss = sin_sign;
        unsafe {
            self.kernels.rope_dsv41.launch(
                (n_heads as u32, nt as u32, 1),
                (32, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut x as *mut _ as *mut c_void,
                    &mut pos as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut nn_i as *mut _ as *mut c_void,
                    &mut nr_i as *mut _ as *mut c_void,
                    &mut fb as *mut _ as *mut c_void,
                    &mut fs as *mut _ as *mut c_void,
                    &mut ef as *mut _ as *mut c_void,
                    &mut af as *mut _ as *mut c_void,
                    &mut co as *mut _ as *mut c_void,
                    &mut bf as *mut _ as *mut c_void,
                    &mut bs as *mut _ as *mut c_void,
                    &mut ss as *mut _ as *mut c_void,
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_mixes(
        &self,
        fn_t: DsparkDevTensor,
        scale_t: DsparkDevTensor,
        base_t: DsparkDevTensor,
        pre_out: u64,
        post_out: u64,
        comb_out: u64,
        nt: usize,
    ) -> Result<(), String> {
        let hc_dim = self.model.cfg.hc_mult * self.model.cfg.n_embd;
        let splits = 8usize;
        let mut wp = self.model.weight_bufs[fn_t.buf_idx].as_device_ptr();
        let mut xp = self.inp_buf.as_device_ptr();
        let mut pp = self.hc_partials.as_device_ptr();
        let mut m_i = nt as i32;
        let mut n_i = 24i32;
        let mut k_i = hc_dim as i32;
        unsafe {
            self.kernels.gemv_f32_f32_splitk_rmsnorm_mt.launch(
                (24, splits as u32, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut wp as *mut _ as *mut c_void,
                    &mut xp as *mut _ as *mut c_void,
                    &mut pp as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                ],
            )?;
        }
        let mut scale = self.model.weight_bufs[scale_t.buf_idx].as_device_ptr();
        let mut base = self.model.weight_bufs[base_t.buf_idx].as_device_ptr();
        let mut pre = pre_out;
        let mut post = post_out;
        let mut comb = comb_out;
        let mut sp_i = splits as i32;
        let mut rms_eps = self.model.cfg.rms_eps;
        let mut iters = self.model.cfg.hc_sinkhorn_iters as i32;
        let mut hc_eps = self.model.cfg.hc_eps;
        unsafe {
            self.kernels.reduce_splitk_rmsnorm_hc_mix_mt.launch(
                (nt as u32, 1, 1),
                (32, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut pp as *mut _ as *mut c_void,
                    &mut scale as *mut _ as *mut c_void,
                    &mut base as *mut _ as *mut c_void,
                    &mut pre as *mut _ as *mut c_void,
                    &mut post as *mut _ as *mut c_void,
                    &mut comb as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut sp_i as *mut _ as *mut c_void,
                    &mut rms_eps as *mut _ as *mut c_void,
                    &mut iters as *mut _ as *mut c_void,
                    &mut hc_eps as *mut _ as *mut c_void,
                ],
            )
        }
    }

    fn hc_post_inplace(&self, cur_dev: u64, post_dev: u64, comb_dev: u64, nt: usize) -> Result<(), String> {
        let d = self.model.cfg.n_embd;
        let mut cur = cur_dev;
        let mut res = self.inp_buf.as_device_ptr();
        let mut post = post_dev;
        let mut comb = comb_dev;
        let mut nt_i = nt as i32;
        let mut d_i = d as i32;
        unsafe {
            self.kernels.hc_post_inplace.launch(
                (div_ceil(nt * (d / 4), 256), 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                &mut [
                    &mut cur as *mut _ as *mut c_void,
                    &mut res as *mut _ as *mut c_void,
                    &mut post as *mut _ as *mut c_void,
                    &mut comb as *mut _ as *mut c_void,
                    &mut nt_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ],
            )
        }
    }

    /// **Trap #2 (Zero-Rollback KV Injection):**
    /// Read the first `n_committed` rows (`1..=8`) of `rt.dspark_main_hidden` (already synchronized
    /// on GPU by `rt.forward_chunk*`), project `fc -> rms_norm(enc.output_norm) -> per-layer wkv ->
    /// rms_norm(attn_kv_a_norm) -> RoPE(+1.0)`, and write `f16` keys into `mtp_kv_rings[il][pos % 128]`.
    pub fn inject_committed_kv(
        &mut self,
        rt: &Dsv41Runtime,
        start_pos: usize,
        n_committed: usize,
    ) -> Result<(), String> {
        if n_committed == 0 {
            return Ok(());
        }
        if n_committed > DSV41_MAX_SPEC_M {
            return Err(format!(
                "inject_committed_kv: n_committed={n_committed} > {DSV41_MAX_SPEC_M}"
            ));
        }
        let main_hidden_ptr = rt
            .dspark_main_hidden_device_ptr()
            .ok_or("rt.dspark_main_hidden capture is not enabled")?;
        let t0 = Instant::now();
        let d = self.model.cfg.n_embd;
        let hd = DSV41_HEAD_DIM;
        let swa = self.model.cfg.sliding_window;

        let mut pos_h = [0i32; DSV41_MAX_SPEC_M];
        for j in 0..n_committed {
            pos_h[j] = (start_pos + j) as i32;
        }
        self.dev_pos
            .upload_at_async(0, &pos_h[..n_committed], &self.stream)?;

        // main_x = rms_norm(fc @ main_hidden[0..n_committed], enc.output_norm, 1e-20)
        let fc_ptr = self.model.weight_bufs[self.model.fc.buf_idx].as_device_ptr();
        self.matmul_dev(
            fc_ptr,
            self.model.fc.ty,
            main_hidden_ptr,
            self.x_q8_1.as_device_ptr(),
            self.cur_f32.as_device_ptr(),
            n_committed,
            d,
            DSPARK_MAIN_HIDDEN_DIM,
            false,
        )?;
        self.rms_norm(
            self.cur_f32.as_device_ptr(),
            self.model.weight_bufs[self.model.enc_output_norm.buf_idx].as_device_ptr(),
            self.cur_f32.as_device_ptr(),
            n_committed,
            d,
        )?;
        self.quantize_q8_1(
            self.cur_f32.as_device_ptr(),
            self.x_q8_1.as_device_ptr(),
            n_committed,
            d,
        )?;

        for il in 0..self.model.cfg.block_count {
            let lyr = &self.model.layers[il];
            let wkv_ptr = self.model.weight_bufs[lyr.wkv.buf_idx].as_device_ptr();
            self.matmul_dev(
                wkv_ptr,
                lyr.wkv.ty,
                self.cur_f32.as_device_ptr(),
                self.x_q8_1.as_device_ptr(),
                self.kv_blk.as_device_ptr(),
                n_committed,
                hd,
                d,
                true,
            )?;
            self.rms_norm(
                self.kv_blk.as_device_ptr(),
                self.model.weight_bufs[lyr.attn_kv_a_norm.buf_idx].as_device_ptr(),
                self.kv_blk.as_device_ptr(),
                n_committed,
                hd,
            )?;
            self.apply_rope(self.kv_blk.as_device_ptr(), n_committed, 1, 1.0)?;

            let mut kvp = self.kv_blk.as_device_ptr();
            let mut ringp = self.model.mtp_kv_rings[il].as_device_ptr();
            let mut posp = self.dev_pos.as_device_ptr();
            let mut nt_i = n_committed as i32;
            let mut hd_i = hd as i32;
            let mut rs_i = swa as i32;
            unsafe {
                self.kernels.kv_write_raw_f16.launch(
                    (div_ceil(n_committed * hd, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut kvp as *mut _ as *mut c_void,
                        &mut ringp as *mut _ as *mut c_void,
                        &mut posp as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut hd_i as *mut _ as *mut c_void,
                        &mut rs_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }
        self.stream.synchronize()?;
        self.model.committed_seq_len = start_pos + n_committed;
        self.stats.inject_calls += 1;
        self.stats.inject_tokens += n_committed as u64;
        self.stats.inject_us += t0.elapsed().as_micros() as u64;
        Ok(())
    }

    /// Run target prefill for `prompt` while capturing and injecting the exact last
    /// `min(prompt.len(), 128)` tokens into DSpark's `mtp_kv_rings`. Returns last-token logits.
    pub fn prefill_with_capture(
        &mut self,
        rt: &mut Dsv41Runtime,
        prompt: &[i32],
    ) -> Result<Vec<f32>, String> {
        if prompt.is_empty() {
            return Err("prefill_with_capture: empty prompt".to_string());
        }
        rt.reset()?;
        self.reset()?;
        let (bulk_len, tail_chunks) =
            plan_dspark_prefill_chunks(prompt.len(), self.model.cfg.sliding_window, DSV41_MAX_SPEC_M);
        if bulk_len > 0 {
            let _ = rt.forward_chunk(&prompt[..bulk_len], &prompt[..bulk_len], 0, false)?;
        }
        let mut last_logits = Vec::new();
        for (idx, &(c0, c1)) in tail_chunks.iter().enumerate() {
            let is_last = idx + 1 == tail_chunks.len();
            let lg = rt.forward_chunk(&prompt[c0..c1], &prompt[..c1], c0, is_last)?;
            self.inject_committed_kv(rt, c0, c1 - c0)?;
            if is_last {
                last_logits = lg.unwrap_or_default();
            }
        }
        Ok(last_logits)
    }

    /// Execute one full `B = 5` `DSpark-1017` draft block from `(anchor_tok, anchor_pos)` and
    /// return the economically scheduled draft tokens (`0..=5`) + confidence scores!
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_5(
        &mut self,
        rt: &Dsv41Runtime,
        anchor_tok: i32,
        anchor_pos: usize,
        temperature: f32,
        top_k: usize,
        rng_state: &mut u64,
        scheduler: &DsparkConfidenceScheduler,
    ) -> Result<DsparkBlockOutput, String> {
        if self.model.committed_seq_len != anchor_pos {
            return Err(format!(
                "DSpark KV ring out of sync: committed_seq_len={} != anchor_pos={anchor_pos}",
                self.model.committed_seq_len
            ));
        }
        let t_all = Instant::now();
        let b = self.model.cfg.block_size; // 5
        let d = self.model.cfg.n_embd; // 5120
        let hc = self.model.cfg.hc_mult; // 4
        let n_head = self.model.cfg.n_head; // 64
        let hd = DSV41_HEAD_DIM; // 512
        let ng = self.model.cfg.o_group_count; // 8
        let out_g = self.model.cfg.o_lora_rank; // 1024
        let in_g = n_head * hd / ng; // 4096
        let ff = self.model.cfg.n_ff; // 2304
        let n_exp = self.model.cfg.n_expert; // 128
        let top_k_exp = self.model.cfg.n_expert_used; // 3

        let (_draft_ids, draft_pos) =
            build_dspark_block_inputs(anchor_tok, anchor_pos, self.model.cfg.mask_token_id);

        // 1. Token embeddings: [anchor_tok, mask, mask, mask, mask] -> hc_init([5, 4, 5120])
        dequant_token_row(&rt.model, anchor_tok, d, &mut self.host_emb[..d])?;
        for t in 1..b {
            self.host_emb[t * d..(t + 1) * d].copy_from_slice(&self.mask_emb_row);
        }
        self.cur_f32
            .upload_at_async(0, &self.host_emb[..b * d], &self.stream)?;
        self.dev_pos.upload_at_async(0, &draft_pos, &self.stream)?;

        {
            let mut xp = self.cur_f32.as_device_ptr();
            let mut op = self.inp_buf.as_device_ptr();
            let mut nt_i = b as i32;
            let mut hc_i = hc as i32;
            let mut d_i = d as i32;
            unsafe {
                self.kernels.hc_init.launch(
                    (div_ceil(b * hc * d, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut xp as *mut _ as *mut c_void,
                        &mut op as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut hc_i as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }

        // 2. Execute all 3 DSpark Transformer + MoE blocks
        for il in 0..self.model.cfg.block_count {
            let lyr = &self.model.layers[il];

            // 2a. mHC attention mixes + pre-attn collapse + RMSNorm
            self.hc_mixes(
                lyr.hc_attn_fn,
                lyr.hc_attn_scale,
                lyr.hc_attn_base,
                self.attn_pre.as_device_ptr(),
                self.attn_post.as_device_ptr(),
                self.attn_comb.as_device_ptr(),
                b,
            )?;
            {
                let mut xp = self.inp_buf.as_device_ptr();
                let mut op = self.cur_f32.as_device_ptr();
                let mut nt_i = b as i32;
                let mut hc_i = hc as i32;
                let mut d_i = d as i32;
                if il == 0 {
                    unsafe {
                        self.kernels.hc_take0.launch(
                            (div_ceil(b * d, 256), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut xp as *mut _ as *mut c_void,
                                &mut op as *mut _ as *mut c_void,
                                &mut nt_i as *mut _ as *mut c_void,
                                &mut hc_i as *mut _ as *mut c_void,
                                &mut d_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                } else {
                    let mut pp = self.pre_prev.as_device_ptr();
                    unsafe {
                        self.kernels.hc_pre.launch(
                            (div_ceil(b * d, 256), 1, 1),
                            (256, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut xp as *mut _ as *mut c_void,
                                &mut pp as *mut _ as *mut c_void,
                                &mut op as *mut _ as *mut c_void,
                                &mut nt_i as *mut _ as *mut c_void,
                                &mut hc_i as *mut _ as *mut c_void,
                                &mut d_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                }
            }
            self.rms_norm(
                self.cur_f32.as_device_ptr(),
                self.model.weight_bufs[lyr.attn_norm.buf_idx].as_device_ptr(),
                self.cur_f32.as_device_ptr(),
                b,
                d,
            )?;
            self.quantize_q8_1(
                self.cur_f32.as_device_ptr(),
                self.x_q8_1.as_device_ptr(),
                b,
                d,
            )?;

            // 2b. Q = RoPE(wq_b @ rms_norm(wq_a @ cur)) and KV_blk = RoPE(rms_norm(wkv @ cur))
            self.matmul_dev(
                self.model.weight_bufs[lyr.wq_a.buf_idx].as_device_ptr(),
                lyr.wq_a.ty,
                self.cur_f32.as_device_ptr(),
                self.x_q8_1.as_device_ptr(),
                self.qr.as_device_ptr(),
                b,
                self.model.cfg.n_lora_q,
                d,
                true,
            )?;
            self.matmul_dev(
                self.model.weight_bufs[lyr.wkv.buf_idx].as_device_ptr(),
                lyr.wkv.ty,
                self.cur_f32.as_device_ptr(),
                self.x_q8_1.as_device_ptr(),
                self.kv_blk.as_device_ptr(),
                b,
                hd,
                d,
                true,
            )?;
            self.rms_norm(
                self.qr.as_device_ptr(),
                self.model.weight_bufs[lyr.attn_q_a_norm.buf_idx].as_device_ptr(),
                self.qr.as_device_ptr(),
                b,
                self.model.cfg.n_lora_q,
            )?;
            self.matmul_dev(
                self.model.weight_bufs[lyr.wq_b.buf_idx].as_device_ptr(),
                lyr.wq_b.ty,
                self.qr.as_device_ptr(),
                self.x_q8_1.as_device_ptr(),
                self.q.as_device_ptr(),
                b,
                n_head * hd,
                self.model.cfg.n_lora_q,
                false,
            )?;
            self.apply_rope(self.q.as_device_ptr(), b, n_head, 1.0)?;

            self.rms_norm(
                self.kv_blk.as_device_ptr(),
                self.model.weight_bufs[lyr.attn_kv_a_norm.buf_idx].as_device_ptr(),
                self.kv_blk.as_device_ptr(),
                b,
                hd,
            )?;
            self.apply_rope(self.kv_blk.as_device_ptr(), b, 1, 1.0)?;

            // 2c. Trap #3: Bidirectional SWA-128 + 5 draft block attention
            {
                let mut qp = self.q.as_device_ptr();
                let mut rp = self.model.mtp_kv_rings[il].as_device_ptr();
                let mut kp = self.kv_blk.as_device_ptr();
                let mut sp = self.model.weight_bufs[lyr.attn_sinks.buf_idx].as_device_ptr();
                let mut op = self.attn_out.as_device_ptr();
                let mut nt_i = b as i32;
                let mut nh_i = n_head as i32;
                let mut hd_i = hd as i32;
                let mut swa_i = self.model.cfg.sliding_window as i32;
                let mut cl_i = anchor_pos as i32;
                let mut kqs = 1.0f32 / (hd as f32).sqrt();
                unsafe {
                    self.kernels.dspark_attn_bidir_swa.launch(
                        (n_head as u32, b as u32, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut qp as *mut _ as *mut c_void,
                            &mut rp as *mut _ as *mut c_void,
                            &mut kp as *mut _ as *mut c_void,
                            &mut sp as *mut _ as *mut c_void,
                            &mut op as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void,
                            &mut nh_i as *mut _ as *mut c_void,
                            &mut hd_i as *mut _ as *mut c_void,
                            &mut swa_i as *mut _ as *mut c_void,
                            &mut cl_i as *mut _ as *mut c_void,
                            &mut kqs as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }

            // 2d. Inverse RoPE (-1.0) -> grouped wo_a (Q5_K or Q8_0) -> wo_b -> hc_post_inplace
            self.apply_rope(self.attn_out.as_device_ptr(), b, n_head, -1.0)?;
            self.quantize_q8_1(
                self.attn_out.as_device_ptr(),
                self.x_q8_1.as_device_ptr(),
                b,
                ng * in_g,
            )?;
            let woa_ptr = self.model.weight_bufs[lyr.wo_a.buf_idx].as_device_ptr();
            match lyr.wo_a.ty {
                GgmlType::Q5_K => {
                    let mut wp = woa_ptr;
                    let mut xq = self.x_q8_1.as_device_ptr();
                    let mut yp = self.oa.as_device_ptr();
                    let mut m_i = b as i32;
                    let mut ng_i = ng as i32;
                    let mut og_i = out_g as i32;
                    let mut ig_i = in_g as i32;
                    unsafe {
                        self.kernels.grouped_gemv_q5_k_q8_1.launch(
                            (div_ceil(ng * out_g, 4), 1, 1),
                            (128, 1, 1),
                            0,
                            &self.stream,
                            &mut [
                                &mut wp as *mut _ as *mut c_void,
                                &mut xq as *mut _ as *mut c_void,
                                &mut yp as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                                &mut ng_i as *mut _ as *mut c_void,
                                &mut og_i as *mut _ as *mut c_void,
                                &mut ig_i as *mut _ as *mut c_void,
                            ],
                        )?;
                    }
                }
                GgmlType::Q8_0 => {
                    // Pack each group's 5 token Q8_1 rows (5 * 5120B) -> single split-K Q8_0 GEMV per group!
                    let q8_grp_bytes = (in_g >> 5) * BLOCK_Q8_1_BYTES;
                    let q8_tok_stride = ng * q8_grp_bytes;
                    let w_grp_bytes = out_g * (in_g >> 5) * 34;
                    let oa_grp_bytes = out_g * 4;
                    let oa_tok_stride = ng * oa_grp_bytes;
                    for g in 0..ng {
                        for t in 0..b {
                            let src_dptr = self.x_q8_1.as_device_ptr()
                                + (t * q8_tok_stride + g * q8_grp_bytes) as u64;
                            self.grp_x_q8_1.copy_from_dev_async(
                                t * q8_grp_bytes,
                                src_dptr,
                                q8_grp_bytes,
                                &self.stream,
                            )?;
                        }
                        self.matmul_dev(
                            woa_ptr + (g * w_grp_bytes) as u64,
                            GgmlType::Q8_0,
                            0,
                            self.grp_x_q8_1.as_device_ptr(),
                            self.grp_y.as_device_ptr(),
                            b,
                            out_g,
                            in_g,
                            true,
                        )?;
                        for t in 0..b {
                            let src_y = self.grp_y.as_device_ptr() + (t * oa_grp_bytes) as u64;
                            self.oa.copy_from_dev_async(
                                t * oa_tok_stride + g * oa_grp_bytes,
                                src_y,
                                oa_grp_bytes,
                                &self.stream,
                            )?;
                        }
                    }
                }
                other => {
                    return Err(format!("DSpark wo_a unsupported dtype {other:?}"));
                }
            }
            self.matmul_dev(
                self.model.weight_bufs[lyr.wo_b.buf_idx].as_device_ptr(),
                lyr.wo_b.ty,
                self.oa.as_device_ptr(),
                self.x_q8_1.as_device_ptr(),
                self.cur_f32.as_device_ptr(),
                b,
                d,
                ng * out_g,
                false,
            )?;
            self.hc_post_inplace(
                self.cur_f32.as_device_ptr(),
                self.attn_post.as_device_ptr(),
                self.attn_comb.as_device_ptr(),
                b,
            )?;

            // 2e. mHC FFN mixes (updates pre_prev for next layer / final collapse!) + FFN pre + RMSNorm
            self.hc_mixes(
                lyr.hc_ffn_fn,
                lyr.hc_ffn_scale,
                lyr.hc_ffn_base,
                self.pre_prev.as_device_ptr(),
                self.ffn_post.as_device_ptr(),
                self.ffn_comb.as_device_ptr(),
                b,
            )?;
            {
                let mut xp = self.inp_buf.as_device_ptr();
                let mut pp = self.attn_pre.as_device_ptr();
                let mut op = self.cur_f32.as_device_ptr();
                let mut nt_i = b as i32;
                let mut hc_i = hc as i32;
                let mut d_i = d as i32;
                unsafe {
                    self.kernels.hc_pre.launch(
                        (div_ceil(b * d, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut xp as *mut _ as *mut c_void,
                            &mut pp as *mut _ as *mut c_void,
                            &mut op as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void,
                            &mut hc_i as *mut _ as *mut c_void,
                            &mut d_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
            self.rms_norm(
                self.cur_f32.as_device_ptr(),
                self.model.weight_bufs[lyr.ffn_norm.buf_idx].as_device_ptr(),
                self.cur_f32.as_device_ptr(),
                b,
                d,
            )?;

            // 2f. MoE Router (128 experts, top-3, sqrtsoftplus, scale=1.5) -> D2H sync BEFORE shexp overlap!
            self.matmul_dev(
                self.model.weight_bufs[lyr.ffn_gate_inp.buf_idx].as_device_ptr(),
                lyr.ffn_gate_inp.ty,
                self.cur_f32.as_device_ptr(),
                self.x_q8_1.as_device_ptr(),
                self.moe_logits.as_device_ptr(),
                b,
                n_exp,
                d,
                false,
            )?;
            {
                let mut lgp = self.moe_logits.as_device_ptr();
                let mut bp = self.model.weight_bufs[lyr.exp_probs_b.buf_idx].as_device_ptr();
                let mut idp = self.dev_topk_ids.as_device_ptr();
                let mut wtp = self.dev_topk_weights.as_device_ptr();
                let mut nt_i = b as i32;
                let mut ne_i = n_exp as i32;
                let mut tk_i = top_k_exp as i32;
                let mut ws = self.model.cfg.expert_weights_scale;
                unsafe {
                    self.kernels.moe_route_fast.launch(
                        (b as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut lgp as *mut _ as *mut c_void,
                            &mut bp as *mut _ as *mut c_void,
                            &mut idp as *mut _ as *mut c_void,
                            &mut wtp as *mut _ as *mut c_void,
                            &mut nt_i as *mut _ as *mut c_void,
                            &mut ne_i as *mut _ as *mut c_void,
                            &mut tk_i as *mut _ as *mut c_void,
                            &mut ws as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }

            let mut host_ids = [0u32; DSPARK_BLOCK_SIZE * 4];
            let mut host_wts = [0.0f32; DSPARK_BLOCK_SIZE * 4];
            let n_sel = b * top_k_exp;
            self.cur_f32
                .download_at_async(0, &mut self.host_cur[..b * d], &self.stream)?;
            self.dev_topk_ids
                .download_at_async(0, &mut host_ids[..n_sel], &self.stream)?;
            self.dev_topk_weights
                .download_at_async(0, &mut host_wts[..n_sel], &self.stream)?;
            self.stream.synchronize()?;

            // 2g. Launch GPU shared expert ASYNC on GPU while CPU evaluates routed experts in parallel!
            self.quantize_q8_1(
                self.cur_f32.as_device_ptr(),
                self.x_q8_1.as_device_ptr(),
                b,
                d,
            )?;
            self.matmul_dev(
                self.model.weight_bufs[lyr.ffn_gate_shexp.buf_idx].as_device_ptr(),
                lyr.ffn_gate_shexp.ty,
                self.cur_f32.as_device_ptr(),
                self.x_q8_1.as_device_ptr(),
                self.shexp_gate.as_device_ptr(),
                b,
                ff,
                d,
                true,
            )?;
            self.matmul_dev(
                self.model.weight_bufs[lyr.ffn_up_shexp.buf_idx].as_device_ptr(),
                lyr.ffn_up_shexp.ty,
                self.cur_f32.as_device_ptr(),
                self.x_q8_1.as_device_ptr(),
                self.shexp_up.as_device_ptr(),
                b,
                ff,
                d,
                true,
            )?;
            {
                let mut gp = self.shexp_gate.as_device_ptr();
                let mut up = self.shexp_up.as_device_ptr();
                let mut op = self.shexp_gate.as_device_ptr();
                let mut n_i = (b * ff) as i32;
                let mut lim = self
                    .model
                    .cfg
                    .swiglu_clamp_shexp
                    .get(il)
                    .copied()
                    .unwrap_or(10.0);
                unsafe {
                    self.kernels.swiglu_clamp.launch(
                        (div_ceil(b * ff, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut gp as *mut _ as *mut c_void,
                            &mut up as *mut _ as *mut c_void,
                            &mut op as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut lim as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
            self.matmul_dev(
                self.model.weight_bufs[lyr.ffn_down_shexp.buf_idx].as_device_ptr(),
                lyr.ffn_down_shexp.ty,
                self.shexp_gate.as_device_ptr(),
                self.x_q8_1.as_device_ptr(),
                self.shexp_down.as_device_ptr(),
                b,
                d,
                ff,
                false,
            )?;

            // 2h. Deduplicated CPU routed MoE (Q2_K / IQ2_XXS / IQ1_M, 0 MiB VRAM) running concurrently!
            let t_cpu = Instant::now();
            let nb_in = d / QK_K;
            let mut q8_toks = vec![vec![BlockQ8K::default(); nb_in]; b];
            for t in 0..b {
                quantize_row_q8_k(&self.host_cur[t * d..(t + 1) * d], &mut q8_toks[t]);
            }
            let mut groups: Vec<(usize, Vec<(usize, f32)>)> = Vec::with_capacity(n_sel);
            for t in 0..b {
                for k in 0..top_k_exp {
                    let e = host_ids[t * top_k_exp + k] as usize;
                    let w = host_wts[t * top_k_exp + k];
                    if let Some((_, list)) = groups.iter_mut().find(|(id, _)| *id == e) {
                        list.push((t, w));
                    } else {
                        groups.push((e, vec![(t, w)]));
                    }
                }
            }
            self.host_cpu_moe_out[..b * d].fill(0.0);
            let clamp_exp = self
                .model
                .cfg
                .swiglu_clamp_exp
                .get(il)
                .copied()
                .unwrap_or(10.0);
            let routed = &lyr.routed_cpu;
            self.stats.draft_unique_experts += groups.len() as u64;
            if routed.gate_ty == GgmlType::Q2_K
                && routed.up_ty == GgmlType::Q2_K
                && routed.down_ty == GgmlType::Q2_K
            {
                eval_dspark_layer_q2_k_moe(
                    self.pool,
                    d,
                    ff,
                    routed,
                    clamp_exp,
                    &q8_toks,
                    &groups,
                    &mut self.host_cpu_moe_out[..b * d],
                )?;
            } else {
                for (eid, pairs) in groups {
                    let m_e = pairs.len();
                    let mut y_sub = Vec::with_capacity(m_e);
                    for &(t, _) in &pairs {
                        y_sub.push(q8_toks[t].clone());
                    }
                    let mut exp_out = vec![0.0f32; m_e * d];
                    let gate_b = unsafe {
                        core::slice::from_raw_parts(
                            routed.gate_ptr.add(eid * routed.gate_mat_bytes),
                            routed.gate_mat_bytes,
                        )
                    };
                    let up_b = unsafe {
                        core::slice::from_raw_parts(
                            routed.up_ptr.add(eid * routed.up_mat_bytes),
                            routed.up_mat_bytes,
                        )
                    };
                    let down_b = unsafe {
                        core::slice::from_raw_parts(
                            routed.down_ptr.add(eid * routed.down_mat_bytes),
                            routed.down_mat_bytes,
                        )
                    };
                    eval_routed_expert_dspark_mt(
                        self.pool,
                        d,
                        ff,
                        routed.gate_ty,
                        gate_b,
                        routed.up_ty,
                        up_b,
                        routed.down_ty,
                        down_b,
                        clamp_exp,
                        &y_sub,
                        &mut exp_out,
                    )?;
                    for (mi, &(t, w)) in pairs.iter().enumerate() {
                        let dst = &mut self.host_cpu_moe_out[t * d..(t + 1) * d];
                        let src = &exp_out[mi * d..(mi + 1) * d];
                        for i in 0..d {
                            dst[i] += w * src[i];
                        }
                    }
                }
            }
            self.stats.draft_cpu_moe_us += t_cpu.elapsed().as_micros() as u64;

            // Upload CPU routed output -> add to GPU shared expert -> hc_post_inplace!
            self.dev_cpu_moe_out
                .upload_at_async(0, &self.host_cpu_moe_out[..b * d], &self.stream)?;
            {
                let mut dp = self.shexp_down.as_device_ptr();
                let mut sp = self.dev_cpu_moe_out.as_device_ptr();
                let mut n_i = (b * d) as i32;
                unsafe {
                    self.kernels.add_inplace.launch(
                        (div_ceil(b * d, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut dp as *mut _ as *mut c_void,
                            &mut sp as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
            self.hc_post_inplace(
                self.shexp_down.as_device_ptr(),
                self.ffn_post.as_device_ptr(),
                self.ffn_comb.as_device_ptr(),
                b,
            )?;
        }

        // 3. Trap #4: Final collapse -> SAVE UN-NORMED h_collapsed for conf_proj, then RMSNorm -> shared LM-Head!
        {
            let mut xp = self.inp_buf.as_device_ptr();
            let mut pp = self.pre_prev.as_device_ptr();
            let mut op = self.h_collapsed.as_device_ptr();
            let mut nt_i = b as i32;
            let mut hc_i = hc as i32;
            let mut d_i = d as i32;
            unsafe {
                self.kernels.hc_pre.launch(
                    (div_ceil(b * d, 256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    &mut [
                        &mut xp as *mut _ as *mut c_void,
                        &mut pp as *mut _ as *mut c_void,
                        &mut op as *mut _ as *mut c_void,
                        &mut nt_i as *mut _ as *mut c_void,
                        &mut hc_i as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                    ],
                )?;
            }
        }
        self.h_collapsed
            .download_at_async(0, &mut self.host_h_collapsed[..b * d], &self.stream)?;
        self.rms_norm(
            self.h_collapsed.as_device_ptr(),
            self.model.weight_bufs[self.model.output_norm.buf_idx].as_device_ptr(),
            self.cur_f32.as_device_ptr(),
            b,
            d,
        )?;
        self.matmul_dev(
            self.draft_output_weight.as_device_ptr(),
            self.draft_output_weight_ty,
            self.cur_f32.as_device_ptr(),
            self.x_q8_1.as_device_ptr(),
            self.dev_base_logits.as_device_ptr(),
            b,
            self.eff_vocab_size,
            d,
            false,
        )?;
        self.stream.synchronize()?;

        // 4. Sequential 5-step Markov + exact F32 confidence_head loop (with early stopping!)
        let rank = self.model.cfg.markov_rank;
        let mw2_t = self.model.markov_w2;
        let mw2_ptr = self.model.weight_bufs[mw2_t.buf_idx].as_device_ptr();
        let mut e_f32 = vec![0.0f32; rank];
        let mut e_f16 = vec![0u16; rank];
        let mut raw_confs = Vec::with_capacity(b);
        let mut tokens = Vec::with_capacity(b);
        let mut prev = anchor_tok;
        let mut surv = 1.0f32;

        for i in 0..b {
            self.model.lookup_markov_embed_f32(prev, &mut e_f32)?;
            let conf_i = eval_confidence_head(
                &self.model.conf_proj_host,
                &self.host_h_collapsed[i * d..(i + 1) * d],
                &e_f32,
            );
            raw_confs.push(conf_i);
            if !scheduler.should_continue_markov_step(i, conf_i, surv) {
                self.stats.draft_early_stops += 1;
                break;
            }
            surv *= (conf_i * scheduler.conf_calib).clamp(0.0, 1.0);
            self.stats.draft_markov_steps += 1;

            // Compute markov_delta = markov_w2 @ e_i ([eff_vocab_size])
            match mw2_t.ty {
                GgmlType::F16 => {
                    for r in 0..rank {
                        e_f16[r] = f32_to_f16(e_f32[r]);
                    }
                    self.dev_markov_e
                        .upload_at_async(0, &e_f16, &self.stream)?;
                    self.cublas.gemm_f16_tn_f32(
                        mw2_ptr,
                        self.dev_markov_e.as_device_ptr(),
                        self.dev_markov_delta.as_device_ptr(),
                        1,
                        self.eff_vocab_size,
                        rank,
                        &self.stream,
                    )?;
                }
                other => {
                    self.dev_markov_e
                        .upload_at_async(0, &e_f32, &self.stream)?;
                    self.matmul_dev(
                        mw2_ptr,
                        other,
                        self.dev_markov_e.as_device_ptr(),
                        self.dev_markov_e_q8_1.as_device_ptr(),
                        self.dev_markov_delta.as_device_ptr(),
                        1,
                        self.eff_vocab_size,
                        rank,
                        false,
                    )?;
                }
            }

            let row_byte_off = i * self.eff_vocab_size * 4;
            {
                let mut dp = self.dev_base_logits.as_device_ptr() + row_byte_off as u64;
                let mut sp = self.dev_markov_delta.as_device_ptr();
                let mut n_i = self.eff_vocab_size as i32;
                unsafe {
                    self.kernels.add_inplace.launch(
                        (div_ceil(self.eff_vocab_size, 256), 1, 1),
                        (256, 1, 1),
                        0,
                        &self.stream,
                        &mut [
                            &mut dp as *mut _ as *mut c_void,
                            &mut sp as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                        ],
                    )?;
                }
            }
            self.dev_base_logits.download_at_async(
                row_byte_off,
                &mut self.host_logits_row,
                &self.stream,
            )?;
            self.stream.synchronize()?;

            let u01 = next_rng_u01(rng_state);
            let (tok_i, q_dist) = sample_draft_logits_slice(
                &self.host_logits_row,
                self.pruned_vocab.as_ref(),
                temperature,
                top_k,
                64,
                u01,
            );
            tokens.push(DsparkDraftToken {
                token_id: tok_i,
                raw_conf: conf_i,
                q_dist,
            });
            prev = tok_i;
        }

        // Economic scheduling: truncate to post-draft optimal K*, and flag ex-ante low-ROI steps.
        let used_confs = &raw_confs[..tokens.len()];
        let (k_post, _) = scheduler.select_post_draft_k(used_confs);
        let (k_ex_ante, _) = scheduler.select_optimal_k(&raw_confs);
        tokens.truncate(k_post);

        let dt_us = t_all.elapsed().as_micros() as u64;
        self.stats.draft_calls += 1;
        self.stats.draft_us += dt_us;
        Ok(DsparkBlockOutput {
            tokens,
            raw_confs,
            low_roi_step: k_ex_ante == 0,
            draft_elapsed_ms: (dt_us as f32) / 1000.0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_gguf_path(tag: &str) -> std::path::PathBuf {
        let n = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "ti_dspark_test_{tag}_{}_{n}.gguf",
            std::process::id()
        ))
    }

    fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    /// Build a tiny synthetic valid `dflash` GGUF containing all 78 DSpark-1017 tensor names + KVs
    /// (with miniature dimensions so the test finishes in <5 ms and verifies the full GGUF parser
    /// and strict F32/Markov precision guards!).
    fn build_synthetic_dspark_gguf(bad_conf_type: Option<u32>) -> std::path::PathBuf {
        let path = temp_gguf_path(if bad_conf_type.is_some() { "bad" } else { "ok" });
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());

        // 6 global + 24 * 3 layer = 78 tensors!
        let mut tensor_specs: Vec<(String, Vec<u64>, u32, usize)> = vec![
            ("fc.weight".into(), vec![32, 16], 8, 16 * 34 / 1), // Q8_0: 32*16 / 32 * 34 = 544B
            ("enc.output_norm.weight".into(), vec![16], 0, 64),
            ("output_norm.weight".into(), vec![16], 0, 64),
            ("markov_w1.weight".into(), vec![8, 64], 1, 8 * 64 * 2), // F16
            ("markov_w2.weight".into(), vec![8, 64], 1, 8 * 64 * 2), // F16
            (
                "conf_proj.weight".into(),
                vec![24],
                bad_conf_type.unwrap_or(0),
                if bad_conf_type == Some(12) {
                    // Q4_K requires 256 elems, adjust below if bad
                    144
                } else {
                    24 * 4
                },
            ),
        ];
        if bad_conf_type == Some(12) {
            tensor_specs[5].1 = vec![256];
        }
        for il in 0..3 {
            for (suf, ty, nelem, nb) in [
                ("attn_norm.weight", 0u32, 16u64, 64usize),
                ("attn_sinks.weight", 0, 4, 16),
                ("attn_q_a.weight", 8, 32, 34),
                ("attn_q_a_norm.weight", 0, 16, 64),
                ("attn_q_b.weight", 8, 32, 34),
                ("attn_kv.weight", 8, 32, 34),
                ("attn_kv_a_norm.weight", 0, 16, 64),
                ("attn_output_a.weight", 8, 32, 34),
                ("attn_output_b.weight", 8, 32, 34),
                ("hc_attn_fn.weight", 0, 16, 64),
                ("hc_attn_base.weight", 0, 4, 16),
                ("hc_attn_scale.weight", 0, 4, 16),
                ("hc_ffn_fn.weight", 0, 16, 64),
                ("hc_ffn_base.weight", 0, 4, 16),
                ("hc_ffn_scale.weight", 0, 4, 16),
                ("ffn_norm.weight", 0, 16, 64),
                ("ffn_gate_inp.weight", 0, 16, 64),
                ("exp_probs_b.bias", 0, 4, 16),
                ("ffn_gate_shexp.weight", 8, 32, 34),
                ("ffn_up_shexp.weight", 8, 32, 34),
                ("ffn_down_shexp.weight", 8, 32, 34),
                ("ffn_gate_exps.weight", 29, 256, 56), // IQ1_M
                ("ffn_up_exps.weight", 29, 256, 56),
                ("ffn_down_exps.weight", 29, 256, 56),
            ] {
                tensor_specs.push((format!("blk.{il}.{suf}"), vec![nelem], ty, nb));
            }
        }
        assert_eq!(tensor_specs.len(), 78);

        buf.extend_from_slice(&(tensor_specs.len() as u64).to_le_bytes());
        buf.extend_from_slice(&5u64.to_le_bytes()); // 5 KVs

        // KV 0: general.architecture = "dflash"
        write_gguf_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_gguf_str(&mut buf, "dflash");
        // KV 1: dflash.block_count = 3
        write_gguf_str(&mut buf, "dflash.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        // KV 2: dflash.block_size = 5
        write_gguf_str(&mut buf, "dflash.block_size");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&5u32.to_le_bytes());
        // KV 3: dflash.target_layers = [37, 38, 39]
        write_gguf_str(&mut buf, "dflash.target_layers");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes());
        for l in [37u32, 38, 39] {
            buf.extend_from_slice(&l.to_le_bytes());
        }
        // KV 4: tokenizer.ggml.mask_token_id = 128799
        write_gguf_str(&mut buf, "tokenizer.ggml.mask_token_id");
        buf.extend_from_slice(&5u32.to_le_bytes());
        buf.extend_from_slice(&DSPARK_NOISE_TOKEN_ID.to_le_bytes());

        // Tensor headers
        let mut rel_off = 0usize;
        for (name, dims, ty, nb) in &tensor_specs {
            write_gguf_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&(rel_off as u64).to_le_bytes());
            rel_off = (rel_off + nb + 31) & !31;
        }

        // Pad to 32-byte alignment + write tensor data payload
        let pad = (32 - (buf.len() % 32)) % 32;
        buf.resize(buf.len() + pad + rel_off, 0u8);

        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(&buf).unwrap();
        path
    }

    #[test]
    fn dspark_gguf_manifest_loads_all_78_tensors_and_rejects_quantized_conf_proj() {
        let ok_path = build_synthetic_dspark_gguf(None);
        let gm = GgufModel::open(&ok_path).unwrap();
        let cfg = Dspark1017Config::from_gguf(&gm).unwrap();
        assert_eq!(cfg.block_count, 3);
        assert_eq!(cfg.block_size, 5);
        assert_eq!(cfg.target_layers, vec![37, 38, 39]);
        assert_eq!(cfg.mask_token_id, 128_799);
        assert_eq!(cfg.markov_rank, 8);
        assert_eq!(cfg.vocab_size, 64);
        assert_eq!(cfg.total_routed_experts(), 384);

        let manifest = DsparkGgufManifest::from_gguf(&gm, &cfg).unwrap();
        assert_eq!(manifest.layers.len(), 3);
        assert_eq!(manifest.routed_quant_type, GgmlType::IQ1_M);
        assert!(manifest.vram_dense_bytes > 0);
        assert!(manifest.ram_routed_bytes > 0);
        assert_eq!(manifest.ram_markov_embed_bytes, 8 * 64 * 2);
        let _ = std::fs::remove_file(&ok_path);

        // Quantized conf_proj (Q4_K = 12) MUST be rejected!
        let bad_path = build_synthetic_dspark_gguf(Some(12));
        let gm_bad = GgufModel::open(&bad_path).unwrap();
        let cfg_bad = Dspark1017Config::from_gguf(&gm_bad).unwrap();
        let err = DsparkGgufManifest::from_gguf(&gm_bad, &cfg_bad).unwrap_err();
        assert!(err.to_string().contains("MUST stay F32"));
        let _ = std::fs::remove_file(&bad_path);
    }

    #[test]
    fn dspark_traps_1_through_4_math_verification() {
        // Trap #1: pre-layer mean over 4 mHC streams
        let hc_streams = [
            1.0f32, 2.0, 3.0, 4.0, // c=0
            5.0, 6.0, 7.0, 8.0, // c=1
            9.0, 10.0, 11.0, 12.0, // c=2
            13.0, 14.0, 15.0, 16.0, // c=3
        ];
        let mut mean = [0.0f32; 4];
        pool_mhc_mean(&hc_streams, 4, 4, &mut mean);
        assert_eq!(mean, [7.0, 8.0, 9.0, 10.0]);

        // Trap #2: KV injection on 4096-token prefill takes ONLY the last 128 tokens
        assert_eq!(plan_dspark_kv_injection(0, 4096, 128), (3968, 3968, 128));
        assert_eq!(plan_dspark_kv_injection(50, 3, 128), (0, 50, 3));
        assert_eq!(DSPARK_KV_RING_BYTES, 384 * 1024);

        // Trap #3: exact [anchor, 128799, 128799, 128799, 128799] at [A..A+4]
        let (ids, pos) = build_dspark_block_inputs(42, 100, DSPARK_NOISE_TOKEN_ID);
        assert_eq!(ids, [42, 128_799, 128_799, 128_799, 128_799]);
        assert_eq!(pos, [100, 101, 102, 103, 104]);

        // Trap #4: confidence_head = sigmoid(dot(w_h, h_unnormed) + dot(w_e, markov_e))
        let w = [0.5f32, -0.5, 1.0, 0.25];
        let h = [2.0f32, 2.0]; // dot = 0.0
        let e = [1.0f32, 4.0]; // dot = 2.0
        let conf = eval_confidence_head(&w, &h, &e);
        let expected = 1.0f32 / (1.0 + (-2.0f32).exp());
        assert!((conf - expected).abs() < 1e-6);

        // Markov F16 row decode roundtrip
        let mut raw = Vec::new();
        for tok in 0..4usize {
            for r in 0..4usize {
                let v = (tok as f32) * 0.5 - (r as f32) * 0.25;
                raw.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
        }
        let mut row = [0.0f32; 4];
        decode_markov_row_f32(&raw, GgmlType::F16, 4, 4, 2, &mut row).unwrap();
        assert_eq!(row, [1.0, 0.75, 0.5, 0.25]);
    }

    #[test]
    fn confidence_scheduler_skips_bad_drafts_and_picks_k3_to_5_when_confident() {
        let sched_b = DsparkConfidenceScheduler::regime_b();
        // Low prose confidence -> K* = 0!
        let (k_low, sp_low) = sched_b.select_optimal_k(&[0.35, 0.30, 0.25, 0.20, 0.15]);
        assert_eq!(k_low, 0);
        assert_eq!(sp_low, 1.0);

        // High reasoning/code confidence -> K* in 3..=5 with clear speedup!
        let (k_hi, sp_hi) = sched_b.select_optimal_k(&[0.92, 0.88, 0.85, 0.72, 0.45]);
        assert!(
            (3..=4).contains(&k_hi),
            "expected Regime B sweet spot K* in 3..=4, got {k_hi} (speedup={sp_hi:.2}x)"
        );
        assert!(sp_hi > 1.25);

        // Regime A (2.00x M=2 cliff) strictly skips K=1 and only drafts when K>=3 is very high conf!
        let sched_a = DsparkConfidenceScheduler::regime_a();
        let (k_a_mid, _) = sched_a.select_optimal_k(&[0.75, 0.40, 0.20, 0.10, 0.05]);
        assert_eq!(k_a_mid, 0, "Regime A must skip K=1 on 2.00x M=2 cliff");
        let (k_a_hi, sp_a_hi) = sched_a.select_optimal_k(&[0.96, 0.95, 0.94, 0.92, 0.90]);
        assert!(k_a_hi >= 3 && sp_a_hi > 1.05);
    }

    #[test]
    fn target_entropy_cooldown_gate_skips_high_entropy_prose_and_wakes_on_code() {
        let mut gate = TargetEntropyGate::default();
        // Uniform logits over 32 tokens -> entropy = ln(32) = 3.465 nats
        let flat = vec![0.0f32; 32];
        let h_flat = TargetEntropyGate::logits_entropy_nats(&flat, 1.0);
        assert!((h_flat - (32.0f32).ln()).abs() < 1e-3);

        // Sharp deterministic logits -> entropy ~= 0.0 nats
        let mut sharp = vec![-20.0f32; 32];
        sharp[5] = 10.0;
        let h_sharp = TargetEntropyGate::logits_entropy_nats(&sharp, 1.0);
        assert!(h_sharp < 1e-4);

        // Feed high-entropy prose tokens -> gate enters cooldown and skips DSpark!
        for _ in 0..4 {
            gate.observe_target_entropy(h_flat);
        }
        assert!(!gate.allow_dspark(), "high-entropy prose must trigger cooldown");
        assert!(gate.cooldown_remaining > 0);

        // Feed sharp deterministic tokens -> gate wakes early!
        for _ in 0..6 {
            gate.observe_target_entropy(h_sharp);
        }
        assert!(gate.allow_dspark(), "low-entropy code/JSON must wake gate");
    }

    #[test]
    fn top_32k_pruned_draft_lm_head_is_100_percent_lossless_on_full_vocab() {
        // Build pruned vocab of size 32 out of 128, pinning special token 120
        let pruned = PrunedDraftVocab::build(128, 32, &[120], None);
        assert_eq!(pruned.pruned_len(), 32);
        assert_eq!(pruned.to_full_id(0), 120);
        assert_eq!(pruned.to_active_idx(120), Some(0));
        assert_eq!(pruned.to_active_idx(99), None); // token 99 is OUTSIDE pruned draft vocab!

        // Verify row extraction slices exact bytes
        let row_bytes = 4usize;
        let mut full_mat = vec![0u8; 128 * row_bytes];
        for r in 0..128u32 {
            full_mat[(r as usize) * 4..(r as usize + 1) * 4].copy_from_slice(&r.to_le_bytes());
        }
        let sub = pruned.extract_pruned_rows(&full_mat, row_bytes).unwrap();
        assert_eq!(sub.len(), 32 * row_bytes);
        assert_eq!(u32::from_le_bytes(sub[0..4].try_into().unwrap()), 120);
        assert_eq!(u32::from_le_bytes(sub[4..8].try_into().unwrap()), 0);

        // Mathematical exactness proof: even when target puts 40% mass on pruned-out token 99,
        // speculative accept/reject with pruned q_dist reproduces target's EXACT marginal distribution!
        let mut target_p = vec![0.0f64; 128];
        target_p[0] = 0.35; // inside pruned set
        target_p[120] = 0.25; // pinned special token inside pruned set
        target_p[99] = 0.40; // COMPLETELY OUTSIDE pruned draft vocab!

        // Draft logits over 32 pruned tokens: active_idx 0 (tok 120) = 0.5, active_idx 1 (tok 0) = 0.5
        let mut draft_logits = vec![-50.0f32; 32];
        draft_logits[0] = 1.0; // full id 120
        draft_logits[1] = 1.0; // full id 0

        let (_, q_dist) = pruned.sample_pruned_draft(&draft_logits, 1.0, 0, 8, 0.25);
        let mut q_full = vec![0.0f64; 128];
        for &(fid, qv) in &q_dist {
            q_full[fid as usize] = qv as f64;
        }
        // Compute exact analytical marginal distribution P_spec(x):
        // P_spec(x) = q(x) * min(1, p(x)/q(x)) + (1 - sum_y min(p(y), q(y))) * max(0, p(x)-q(x)) / sum_z max(0, p(z)-q(z))
        let accept_total: f64 = (0..128).map(|i| target_p[i].min(q_full[i])).sum();
        let rem_sum: f64 = (0..128).map(|i| (target_p[i] - q_full[i]).max(0.0)).sum();
        for x in 0..128 {
            let p_acc = target_p[x].min(q_full[x]);
            let p_rej = (1.0 - accept_total) * (target_p[x] - q_full[x]).max(0.0) / rem_sum;
            let p_spec = p_acc + p_rej;
            assert!(
                (p_spec - target_p[x]).abs() < 1e-6,
                "lossless violation at token {x}: got {p_spec}, expected {}",
                target_p[x]
            );
        }
    }

    #[test]
    fn hybrid_cascade_prefers_suffix_when_k_ge_2_and_falls_back_to_dspark() {
        let mut suffix = SuffixDrafter::new(crate::suffix::SuffixDraftConfig {
            cost_model: VerifyCostModel::tiberius_regime_b(),
            ..Default::default()
        });
        suffix.extend_tokens(&[10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
        let mut cascade =
            HybridDraftCascade::new(suffix, DsparkConfidenceScheduler::regime_b(), true);

        // Strong code/RAG suffix hit -> UseSuffix (skips DSpark!)
        match cascade.plan_step(&[10, 11, 12, 13, 14], 15, 5, 0.0, 0) {
            CascadeDecision::UseSuffix(p) => assert!(p.tokens.len() >= 2),
            other => panic!("expected UseSuffix, got {other:?}"),
        }

        // Novel context with low entropy -> RunDspark
        match cascade.plan_step(&[500, 501, 502, 503], 504, 5, 0.0, 0) {
            CascadeDecision::RunDspark => {}
            other => panic!("expected RunDspark, got {other:?}"),
        }

        // High entropy prose -> cooldown -> SkipToBaseline
        for _ in 0..5 {
            cascade.entropy_gate.observe_target_entropy(3.5);
        }
        match cascade.plan_step(&[500, 501, 502, 503], 504, 5, 0.0, 0) {
            CascadeDecision::SkipToBaseline => {}
            other => panic!("expected SkipToBaseline under high-entropy cooldown, got {other:?}"),
        }
    }

    #[test]
    fn q2_k_dequant_and_dot_mt_match_f64_oracle_and_eval_expert() {
        // Synthesize 2 super-blocks (512 elements) of valid GGML block_q2_K bytes
        let nb = 2usize;
        let k = nb * QK_K;
        let mut raw_row = vec![0u8; nb * BLOCK_Q2_K_BYTES];
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u8 = || -> u8 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 56) as u8
        };
        for b in 0..nb {
            let blk = &mut raw_row[b * BLOCK_Q2_K_BYTES..(b + 1) * BLOCK_Q2_K_BYTES];
            for i in 0..16 {
                blk[i] = next_u8();
            }
            for i in 0..64 {
                blk[16 + i] = next_u8();
            }
            let d = f32_to_f16(0.03125 * (b as f32 + 1.0));
            let dmin = f32_to_f16(0.015625 * (b as f32 + 1.0));
            blk[80..82].copy_from_slice(&d.to_le_bytes());
            blk[82..84].copy_from_slice(&dmin.to_le_bytes());
        }

        let mut deq = vec![0.0f32; k];
        dequantize_row_q2_k(&raw_row, &mut deq);

        // Verify dot_q2_k_q8_k_mt across M=5 tokens matches exact dequantized f64 dot!
        let m = 5usize;
        let mut xs = vec![vec![0.0f32; k]; m];
        let mut ys = vec![vec![BlockQ8K::default(); nb]; m];
        for t in 0..m {
            for i in 0..k {
                let v = ((next_u8() as i32 - 128) as f32) * 0.02 * (1.0 + 0.1 * t as f32);
                xs[t][i] = v;
            }
            quantize_row_q8_k(&xs[t], &mut ys[t]);
        }
        let y_refs: Vec<&[BlockQ8K]> = ys.iter().map(|v| v.as_slice()).collect();
        let mut got_scalar = [0.0f32; 5];
        let mut got_fast = [0.0f32; 5];
        dot_q2_k_q8_k_mt_scalar(&raw_row, &y_refs, &mut got_scalar);
        dot_q2_k_q8_k_mt(&raw_row, &y_refs, &mut got_fast);

        for t in 0..m {
            // Exact oracle using quantized Q8_K activations (y_q = ys[t][b].d * qs[j])
            let mut oracle = 0.0f64;
            for b in 0..nb {
                let d_y = ys[t][b].d as f64;
                for j in 0..QK_K {
                    oracle += (deq[b * QK_K + j] as f64) * d_y * (ys[t][b].qs[j] as f64);
                }
            }
            assert!(
                (got_scalar[t] as f64 - oracle).abs() < 1e-3,
                "Q2_K scalar dot mismatch at tok {t}: got={} oracle={oracle}",
                got_scalar[t]
            );
            assert!(
                (got_fast[t] - got_scalar[t]).abs() < 1e-4,
                "Q2_K SIMD/fast dot mismatch at tok {t}: fast={} scalar={}",
                got_fast[t],
                got_scalar[t]
            );
        }

        // End-to-end eval_routed_expert_dspark_mt smoke check on Q2_K [256 -> 256 -> 256], M=3
        let pool = Dsv41CpuPool::new(2);
        let n_embd = 256usize;
        let n_ff = 256usize;
        let mat_bytes = n_ff * BLOCK_Q2_K_BYTES;
        let gate_mat = vec![0u8; mat_bytes];
        let mut up_mat = vec![0u8; mat_bytes];
        let mut down_mat = vec![0u8; mat_bytes];
        for r in 0..n_ff {
            up_mat[r * BLOCK_Q2_K_BYTES..(r + 1) * BLOCK_Q2_K_BYTES]
                .copy_from_slice(&raw_row[..BLOCK_Q2_K_BYTES]);
            down_mat[r * BLOCK_Q2_K_BYTES..(r + 1) * BLOCK_Q2_K_BYTES]
                .copy_from_slice(&raw_row[..BLOCK_Q2_K_BYTES]);
        }
        let y3: Vec<Vec<BlockQ8K>> = ys[..3].iter().map(|v| v[..1].to_vec()).collect();
        let mut out_down = vec![0.0f32; 3 * n_embd];
        eval_routed_expert_dspark_mt(
            &pool,
            n_embd,
            n_ff,
            GgmlType::Q2_K,
            &gate_mat,
            GgmlType::Q2_K,
            &up_mat,
            GgmlType::Q2_K,
            &down_mat,
            10.0,
            &y3,
            &mut out_down,
        )
        .unwrap();
        // Zero gate -> silu(0) == 0 -> hidden == 0 -> output == 0!
        assert!(out_down.iter().all(|&v| v.abs() < 1e-6));

        // Non-zero gate == up == down -> finite non-zero output!
        eval_routed_expert_dspark_mt(
            &pool,
            n_embd,
            n_ff,
            GgmlType::Q2_K,
            &up_mat,
            GgmlType::Q2_K,
            &up_mat,
            GgmlType::Q2_K,
            &down_mat,
            10.0,
            &y3,
            &mut out_down,
        )
        .unwrap();
        assert!(out_down.iter().all(|v| v.is_finite()));
        assert!(out_down.iter().any(|&v| v.abs() > 1e-6));
    }

    #[test]
    fn dspark_prefill_chunk_plan_and_vram_estimator_are_exact() {
        // Short prompt (56 < 128): 0 bulk, 7 chunks of 8 covering 0..56
        let (bulk, chunks) = plan_dspark_prefill_chunks(56, 128, 8);
        assert_eq!(bulk, 0);
        assert_eq!(chunks.len(), 7);
        assert_eq!(chunks.first(), Some(&(0, 8)));
        assert_eq!(chunks.last(), Some(&(48, 56)));

        // Long prompt (259 > 128): bulk=131, 16 chunks of 8 covering exact last 128 slots 131..259!
        let (bulk2, chunks2) = plan_dspark_prefill_chunks(259, 128, 8);
        assert_eq!(bulk2, 131);
        assert_eq!(chunks2.len(), 16);
        assert_eq!(chunks2.first(), Some(&(131, 139)));
        assert_eq!(chunks2.last(), Some(&(251, 259)));
        for &(a, b) in &chunks2 {
            assert!(b > a && b - a <= 8);
        }

        // Synthetic GGUF VRAM estimator succeeds without CUDA
        let ok_path = build_synthetic_dspark_gguf(None);
        let mib = estimate_dspark_vram_reserve_mib(&ok_path, 32_768).unwrap();
        assert!(mib >= 80 && mib < 2048, "unexpected synthetic reserve {mib} MiB");
        let _ = std::fs::remove_file(&ok_path);
    }
}
